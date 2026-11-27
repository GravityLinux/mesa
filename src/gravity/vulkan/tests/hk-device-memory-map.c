/* SPDX-License-Identifier: MIT
 * Exercise hk_MapMemory2KHR / hk_UnmapMemory2KHR / hk_FreeMemory cached
 * non-placed mappings, bounded LRU eviction, placed-map overlap eviction,
 * unmap-reserve, oversized BO sizing, and shared/shareable BOs.
 */
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../hk_device.h"
#include "../hk_device_memory.h"
#include "../hk_entrypoints.h"
#include "../hk_instance.h"
#include "../hk_physical_device.h"
#include "vk_alloc.h"

#define CHECK(c)                                                               \
   do {                                                                        \
      if (!(c)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #c);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static unsigned bo_mmap_calls;
static void *last_fixed_addr;
static size_t last_map_size;
static int fail_bo_mmap_count;

static void *
fake_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
             size_t size)
{
   (void)dev;
   (void)bo;
   bo_mmap_calls++;
   last_fixed_addr = fixed_addr;
   last_map_size = size;
   if (fail_bo_mmap_count > 0) {
      fail_bo_mmap_count--;
      return NULL;
   }

   int flags = MAP_PRIVATE | MAP_ANONYMOUS | (fixed_addr ? MAP_FIXED : 0);
   void *p = mmap(fixed_addr, size, PROT_READ | PROT_WRITE, flags, -1, 0);
   if (p == MAP_FAILED)
      return NULL;
   agx_bo_mapping_dontfork(p, size);
   return p;
}

static bool
vma_is_mapped(void *addr, size_t len)
{
   errno = 0;
   int r = msync(addr, len, MS_ASYNC);
   return !(r == -1 && errno == ENOMEM);
}

static bool
vma_has_perms(void *addr, const char *want)
{
   FILE *fp = fopen("/proc/self/maps", "r");
   if (!fp)
      return false;
   uintptr_t target = (uintptr_t)addr;
   char line[512];
   bool found = false;
   while (fgets(line, sizeof(line), fp)) {
      unsigned long long lo = 0, hi = 0;
      char perms[8] = {0};
      if (sscanf(line, "%llx-%llx %4s", &lo, &hi, perms) == 3) {
         if (target >= (uintptr_t)lo && target < (uintptr_t)hi) {
            found = (strcmp(perms, want) == 0);
            break;
         }
      }
   }
   fclose(fp);
   return found;
}

static void
init_mem(struct hk_device_memory *mem, struct agx_bo *bo, VkDeviceSize size)
{
   memset(mem, 0, sizeof(*mem));
   mem->vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem->vk.size = size;
   mem->bo = bo;
}

static void
cleanup_cached_bo(struct agx_bo *bo)
{
   if (bo->api_map) {
      void *addr = bo->api_map;
      size_t sz = bo->api_map_size;
      CHECK(agx_bo_api_map_evict_range(addr, sz));
      /* Eviction leaves [addr, addr + sz) mapped (no hole) for MAP_FIXED. */
      CHECK(vma_is_mapped(addr, sz));
      CHECK(munmap(addr, sz) == 0);
   }
   CHECK(bo->api_map == NULL && !bo->api_map_in_lru);
}

int
main(void)
{
   const size_t page = (size_t)sysconf(_SC_PAGESIZE);
   const bool expect_cached = sizeof(void *) > 4;
   CHECK(page >= 4096);

   struct hk_instance *inst = calloc(1, sizeof(*inst));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(inst && pdev && dev);

   inst->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   inst->vk.base.client_visible = true;
   list_inithead(&inst->vk.debug_utils.callbacks);
   mtx_init(&inst->vk.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&inst->vk.debug_report.callbacks);
   mtx_init(&inst->vk.debug_report.callbacks_mutex, mtx_plain);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &inst->vk;
   pdev->vk.properties.minMemoryMapAlignment = page;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->dev.ops.bo_mmap = fake_bo_mmap;

   VkDevice device = hk_device_to_handle(dev);

   /* 1. Private BO: non-placed map/unmap/remap caches exact map_size on
    *    bo->api_map (no oversized tail) and survives BO reuse across handles.
    */
   struct agx_bo bo = {
      .dev = &dev->dev,
      .size = 2 * page,
      .flags = 0,
      .refcnt = 1,
   };
   struct hk_device_memory mem1, mem2, mem_big;
   init_mem(&mem1, &bo, page);
   init_mem(&mem2, &bo, page);
   init_mem(&mem_big, &bo, 2 * page);

   void *ptr1 = NULL, *ptr2 = NULL;
   VkMemoryMapInfoKHR mi = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR,
      .memory = hk_device_memory_to_handle(&mem1),
      .offset = 64,
      .size = page - 64,
   };
   CHECK(hk_MapMemory2KHR(device, &mi, &ptr1) == VK_SUCCESS);
   CHECK(bo_mmap_calls == 1);
   CHECK(last_fixed_addr == NULL && last_map_size == page);
   CHECK(mem1.map_cached == expect_cached);
   if (expect_cached) {
      CHECK(mem1.map == bo.api_map && bo.api_map_size == page && !bo.api_map_in_lru);
      CHECK(ptr1 == (uint8_t *)bo.api_map + 64);
   }
   *(uint32_t *)ptr1 = 0xdeadbeef;

   /* Double-map while mapped must still fail cleanly. */
   void *dup_ptr = NULL;
   CHECK(hk_MapMemory2KHR(device, &mi, &dup_ptr) == VK_ERROR_MEMORY_MAP_FAILED);

   VkMemoryUnmapInfoKHR ui = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR,
      .memory = hk_device_memory_to_handle(&mem1),
   };
   CHECK(hk_UnmapMemory2KHR(device, &ui) == VK_SUCCESS);
   CHECK(mem1.map == NULL && !mem1.map_cached);
   if (expect_cached) {
      CHECK(bo.api_map != NULL && bo.api_map_in_lru &&
            vma_is_mapped(bo.api_map, page));
   }

   /* Re-map on a new VkDeviceMemory handle reusing the same cached BO. */
   mi.memory = hk_device_memory_to_handle(&mem2);
   mi.offset = 0;
   mi.size = VK_WHOLE_SIZE;
   CHECK(hk_MapMemory2KHR(device, &mi, &ptr2) == VK_SUCCESS);
   if (expect_cached) {
      CHECK(bo_mmap_calls == 1); /* Zero extra mmap! */
      CHECK(ptr2 == bo.api_map && mem2.map_cached && !bo.api_map_in_lru);
      CHECK(*(uint32_t *)((uint8_t *)ptr2 + 64) == 0xdeadbeef);
   }

   /* Growing to 2*page replaces the cached map; shrinking back trims tail. */
   ui.memory = hk_device_memory_to_handle(&mem2);
   CHECK(hk_UnmapMemory2KHR(device, &ui) == VK_SUCCESS);
   mi.memory = hk_device_memory_to_handle(&mem_big);
   void *ptr_big = NULL;
   CHECK(hk_MapMemory2KHR(device, &mi, &ptr_big) == VK_SUCCESS);
   if (expect_cached) {
      CHECK(bo.api_map == ptr_big && bo.api_map_size == 2 * page);
      CHECK(vma_is_mapped(ptr_big, 2 * page));
   }
   ui.memory = hk_device_memory_to_handle(&mem_big);
   CHECK(hk_UnmapMemory2KHR(device, &ui) == VK_SUCCESS);

   mi.memory = hk_device_memory_to_handle(&mem2);
   CHECK(hk_MapMemory2KHR(device, &mi, &ptr2) == VK_SUCCESS);
   if (expect_cached) {
      CHECK(bo.api_map == ptr2 && bo.api_map_size == page);
      CHECK(vma_is_mapped(ptr2, page));
      CHECK(!vma_is_mapped((uint8_t *)ptr2 + page, page));
   }

   /* 2. Driver-internal bo->_map stays untouched when VK_MEMORY_UNMAP_RESERVE
    *    replaces mem2's mapping with PROT_NONE (verified via /proc/self/maps).
    */
   bo._map = fake_bo_mmap(&dev->dev, &bo, NULL, bo.size);
   CHECK(bo._map != NULL);
   *(uint32_t *)bo._map = 0x12345678;

   void *saved_api = mem2.map;
   ui.memory = hk_device_memory_to_handle(&mem2);
   ui.flags = VK_MEMORY_UNMAP_RESERVE_BIT_EXT;
   CHECK(hk_UnmapMemory2KHR(device, &ui) == VK_SUCCESS);
   CHECK(mem2.map == NULL && !mem2.map_cached);
   CHECK(bo.api_map == NULL && !bo.api_map_in_lru);
   CHECK(vma_has_perms(saved_api, "---p"));
   CHECK(*(uint32_t *)bo._map == 0x12345678);

   /* 3. Placed mapping at the reserved address must NOT populate bo->api_map
    *    and must map exact map_size (1 page).
    */
   VkMemoryMapPlacedInfoEXT placed = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT,
      .pPlacedAddress = saved_api,
   };
   mi.pNext = &placed;
   mi.flags = VK_MEMORY_MAP_PLACED_BIT_EXT;
   mi.memory = hk_device_memory_to_handle(&mem2);
   mi.offset = 0;
   mi.size = VK_WHOLE_SIZE;
   unsigned before_placed = bo_mmap_calls;
   CHECK(hk_MapMemory2KHR(device, &mi, &ptr2) == VK_SUCCESS);
   CHECK(bo_mmap_calls == before_placed + 1);
   CHECK(last_fixed_addr == saved_api && last_map_size == page);
   CHECK(ptr2 == saved_api && !mem2.map_cached && bo.api_map == NULL);
   CHECK(vma_has_perms(saved_api, "rw-p"));
   *(uint32_t *)ptr2 = 0xcafebabe;

   ui.flags = 0;
   CHECK(hk_UnmapMemory2KHR(device, &ui) == VK_SUCCESS);
   CHECK(!vma_is_mapped(saved_api, page));
   CHECK(bo.api_map == NULL);

   CHECK(munmap(bo._map, bo.size) == 0);
   bo._map = NULL;

   /* 4. Placed-map overlap eviction: map A -> unmap A normally (A in LRU) ->
    *    placed map B at A's saved address P must evict A's cached api_map so
    *    subsequent maps/cleanup of A never alias or unmap B.
    */
   struct agx_bo bo_a = {.dev = &dev->dev, .size = page, .refcnt = 1};
   struct agx_bo bo_b = {.dev = &dev->dev, .size = page, .refcnt = 1};
   struct hk_device_memory mem_a, mem_b;
   init_mem(&mem_a, &bo_a, page);
   init_mem(&mem_b, &bo_b, page);

   mi.pNext = NULL;
   mi.flags = 0;
   mi.memory = hk_device_memory_to_handle(&mem_a);
   void *ptr_a = NULL;
   CHECK(hk_MapMemory2KHR(device, &mi, &ptr_a) == VK_SUCCESS);
   *(uint32_t *)ptr_a = 0xaaaaaaaa;
   ui.memory = hk_device_memory_to_handle(&mem_a);
   ui.flags = 0;
   CHECK(hk_UnmapMemory2KHR(device, &ui) == VK_SUCCESS);

   placed.pPlacedAddress = ptr_a;
   mi.pNext = &placed;
   mi.flags = VK_MEMORY_MAP_PLACED_BIT_EXT;
   mi.memory = hk_device_memory_to_handle(&mem_b);
   void *ptr_b = NULL;
   CHECK(hk_MapMemory2KHR(device, &mi, &ptr_b) == VK_SUCCESS);
   CHECK(ptr_b == ptr_a);
   CHECK(bo_a.api_map == NULL && !bo_a.api_map_in_lru);
   *(uint32_t *)ptr_b = 0xbbbbbbbb;

   /* Next ordinary map of A must NOT return B's address or clobber B. */
   mi.pNext = NULL;
   mi.flags = 0;
   mi.memory = hk_device_memory_to_handle(&mem_a);
   void *ptr_a2 = NULL;
   CHECK(hk_MapMemory2KHR(device, &mi, &ptr_a2) == VK_SUCCESS);
   CHECK(ptr_a2 != ptr_b);
   CHECK(*(uint32_t *)ptr_b == 0xbbbbbbbb);

   ui.memory = hk_device_memory_to_handle(&mem_a);
   CHECK(hk_UnmapMemory2KHR(device, &ui) == VK_SUCCESS);
   cleanup_cached_bo(&bo_a);
   CHECK(vma_is_mapped(ptr_b, page) && *(uint32_t *)ptr_b == 0xbbbbbbbb);
   ui.memory = hk_device_memory_to_handle(&mem_b);
   CHECK(hk_UnmapMemory2KHR(device, &ui) == VK_SUCCESS);

   /* 5. Bounded LRU eviction & pressure retry on mmap failure. */
   if (expect_cached) {
      enum { N_BOS = 280 };
      struct agx_bo *bos = calloc(N_BOS, sizeof(*bos));
      struct hk_device_memory *mems = calloc(N_BOS, sizeof(*mems));
      void **saved = calloc(N_BOS, sizeof(*saved));
      CHECK(bos && mems && saved);

      for (unsigned i = 0; i < N_BOS; i++) {
         bos[i].dev = &dev->dev;
         bos[i].size = page;
         bos[i].refcnt = 1;
         init_mem(&mems[i], &bos[i], page);
         mi.memory = hk_device_memory_to_handle(&mems[i]);
         CHECK(hk_MapMemory2KHR(device, &mi, &saved[i]) == VK_SUCCESS);
         ui.memory = hk_device_memory_to_handle(&mems[i]);
         CHECK(hk_UnmapMemory2KHR(device, &ui) == VK_SUCCESS);
      }

      unsigned still_cached = 0;
      for (unsigned i = 0; i < N_BOS; i++) {
         if (bos[i].api_map)
            still_cached++;
      }
      CHECK(still_cached <= 256);
      CHECK(bos[0].api_map == NULL && !bos[0].api_map_in_lru);

      /* Pressure retry: fail first mmap, verify cache trims and retry wins. */
      fail_bo_mmap_count = 1;
      mi.memory = hk_device_memory_to_handle(&mems[0]);
      void *retry_ptr = NULL;
      CHECK(hk_MapMemory2KHR(device, &mi, &retry_ptr) == VK_SUCCESS);
      CHECK(retry_ptr != NULL && bos[0].api_map == retry_ptr);
      /* All previously idle cached BOs should have been trimmed on retry. */
      CHECK(bos[N_BOS - 1].api_map == NULL && !bos[N_BOS - 1].api_map_in_lru);
      ui.memory = hk_device_memory_to_handle(&mems[0]);
      CHECK(hk_UnmapMemory2KHR(device, &ui) == VK_SUCCESS);
      cleanup_cached_bo(&bos[0]);

      for (unsigned i = 0; i < N_BOS; i++)
         CHECK(bos[i].api_map == NULL && !bos[i].api_map_in_lru);
      free(saved);
      free(mems);
      free(bos);
   }

   /* 6. Shared / shareable BOs must bypass bo->api_map and unmap on Unmap. */
   for (unsigned k = 0; k < 2; k++) {
      struct agx_bo sbo = {
         .dev = &dev->dev,
         .size = page,
         .flags = k == 0 ? AGX_BO_SHARED : AGX_BO_SHAREABLE,
         .refcnt = 1,
      };
      struct hk_device_memory smem;
      init_mem(&smem, &sbo, page);

      mi.pNext = NULL;
      mi.flags = 0;
      mi.memory = hk_device_memory_to_handle(&smem);
      mi.offset = 0;
      mi.size = VK_WHOLE_SIZE;
      void *sptr = NULL;
      CHECK(hk_MapMemory2KHR(device, &mi, &sptr) == VK_SUCCESS);
      CHECK(!smem.map_cached && sbo.api_map == NULL && sptr != NULL);
      CHECK(vma_is_mapped(sptr, page));

      ui.memory = hk_device_memory_to_handle(&smem);
      ui.flags = 0;
      CHECK(hk_UnmapMemory2KHR(device, &ui) == VK_SUCCESS);
      CHECK(!vma_is_mapped(sptr, page));
      CHECK(sbo.api_map == NULL);
   }

   /* 7. Hard map failure (even after retry) does not leave stale state. */
   fail_bo_mmap_count = 2;
   mi.pNext = NULL;
   mi.flags = 0;
   mi.memory = hk_device_memory_to_handle(&mem1);
   void *fail_ptr = (void *)0x1;
   CHECK(hk_MapMemory2KHR(device, &mi, &fail_ptr) == VK_ERROR_MEMORY_MAP_FAILED);
   CHECK(mem1.map == NULL && !mem1.map_cached && bo.api_map == NULL);
   fail_bo_mmap_count = 0;

   /* 8. hk_FreeMemory implicit unmap: cached mapping moves to LRU for reuse,
    *    while non-cached (shared) mapping is unmapped immediately.
    */
   dev->vk.alloc = *vk_default_allocator();
   pdev->mem_type_count = 1;
   pdev->mem_types[0].heapIndex = 0;
   pdev->mem_heaps[0].used = 4 * page;

   struct agx_bo fbo_priv = {
      .dev = &dev->dev,
      .size = 2 * page,
      .flags = 0,
      .refcnt = 2,
   };
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = page,
      .memoryTypeIndex = 0,
   };
   struct hk_device_memory *fmem_priv =
      vk_device_memory_create(&dev->vk, &ai, NULL, sizeof(*fmem_priv));
   CHECK(fmem_priv);
   simple_mtx_init(&fmem_priv->index_va_lock, mtx_plain);
   fmem_priv->bo = &fbo_priv;
   mi.memory = hk_device_memory_to_handle(fmem_priv);
   void *fptr = NULL;
   CHECK(hk_MapMemory2KHR(device, &mi, &fptr) == VK_SUCCESS);
   hk_FreeMemory(device, hk_device_memory_to_handle(fmem_priv), NULL);
   CHECK(fbo_priv.refcnt == 1);
   if (expect_cached) {
      CHECK(fbo_priv.api_map == fptr && fbo_priv.api_map_in_lru &&
            vma_is_mapped(fbo_priv.api_map, page));
      cleanup_cached_bo(&fbo_priv);
   } else {
      CHECK(!vma_is_mapped(fptr, page));
   }

   struct agx_bo fbo_shared = {
      .dev = &dev->dev,
      .size = page,
      .flags = AGX_BO_SHARED,
      .refcnt = 2,
   };
   struct hk_device_memory *fmem_shared =
      vk_device_memory_create(&dev->vk, &ai, NULL, sizeof(*fmem_shared));
   CHECK(fmem_shared);
   simple_mtx_init(&fmem_shared->index_va_lock, mtx_plain);
   fmem_shared->bo = &fbo_shared;
   mi.memory = hk_device_memory_to_handle(fmem_shared);
   fptr = NULL;
   CHECK(hk_MapMemory2KHR(device, &mi, &fptr) == VK_SUCCESS);
   CHECK(!fmem_shared->map_cached && fbo_shared.api_map == NULL && fptr != NULL);
   CHECK(vma_is_mapped(fptr, page));
   hk_FreeMemory(device, hk_device_memory_to_handle(fmem_shared), NULL);
   CHECK(fbo_shared.refcnt == 1);
   CHECK(!vma_is_mapped(fptr, page));

   mtx_destroy(&inst->vk.debug_report.callbacks_mutex);
   mtx_destroy(&inst->vk.debug_utils.callbacks_mutex);
   free(dev);
   free(pdev);
   free(inst);
   puts("PASS hk-device-memory-map: cached, resize, reserve, placed-evict, lru, pressure, shared, free");
   return 0;
}
