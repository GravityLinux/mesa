/*
 * Copyright 2026 The Gravity Linux Contributors
 * SPDX-License-Identifier: MIT
 *
 * Exercise live non-cached BO usage accounting, bo_cache reuse monotonicity,
 * fork() counter reset, and vk_physical_device_heap_budget_from_system()
 * through hk_GetPhysicalDeviceMemoryProperties2().
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "gravity/lib/agx_bo.h"
#include "gravity/lib/agx_device.h"
#include "../hk_entrypoints.h"
#include "../hk_instance.h"
#include "../hk_physical_device.h"

#define CHECK(c)                                                               \
   do {                                                                        \
      if (!(c)) {                                                              \
         fprintf(stderr, "%s:%u: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
         abort();                                                              \
      }                                                                        \
   } while (0)

int __wrap_drmIoctl(int fd, unsigned long request, void *arg);
int
__wrap_drmIoctl(int fd, unsigned long request, void *arg)
{
   (void)fd;
   (void)request;
   (void)arg;
   return 0;
}

static uint32_t next_handle = 1;

static int
mock_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
             uint32_t count)
{
   (void)dev;
   (void)ops;
   (void)count;
   return 0;
}

static struct agx_bo *
mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
              enum agx_bo_flags flags, enum agx_va_flags va_flags,
              uint64_t fixed_va)
{
   uint32_t handle = p_atomic_inc_return(&next_handle);

   pthread_mutex_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, handle);
   dev->max_handle = MAX2(dev->max_handle, handle);
   pthread_mutex_unlock(&dev->bo_map_lock);

   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   bo->va = agx_va_alloc(dev, size, align, va_flags, fixed_va);
   CHECK(bo->va != NULL);
   agx_bo_account_alloc(bo);
   return bo;
}

static void
init_mock_agx_device(struct agx_device *dev, size_t cache_max_size)
{
   memset(dev, 0, sizeof(*dev));
   dev->fd = -1;
   pthread_mutex_init(&dev->bo_map_lock, NULL);
   util_sparse_array_init(&dev->bo_map, sizeof(struct agx_bo), 64);
   simple_mtx_init(&dev->vma_lock, mtx_plain);
   util_vma_heap_init(&dev->main_heap, 0x1000000000ull, 1ull << 28);
   util_vma_heap_init(&dev->usc_heap, 0x2000000000ull, 1ull << 28);
   agx_va_quarantine_init(dev, 1ull << 28, 1ull << 28, 0);
   dev->guard_size = AIL_PAGESIZE;
   dev->ops.bo_alloc = mock_bo_alloc;
   dev->ops.bo_bind = mock_bo_bind;
   agx_bo_cache_init(dev);
   if (cache_max_size)
      dev->bo_cache.max_size = cache_max_size;
   CHECK(agx_bo_cache_start(dev));
}

static void
finish_mock_agx_device(struct agx_device *dev)
{
   agx_bo_cache_finish(dev);
   util_sparse_array_finish(&dev->bo_map);
   agx_va_quarantine_finish(dev);
   util_vma_heap_finish(&dev->main_heap);
   util_vma_heap_finish(&dev->usc_heap);
   simple_mtx_destroy(&dev->vma_lock);
   pthread_mutex_destroy(&dev->bo_map_lock);
}

static VkPhysicalDeviceMemoryBudgetPropertiesEXT
query_budget(struct hk_physical_device *pdev)
{
   VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
   };
   VkPhysicalDeviceMemoryProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
      .pNext = &budget,
   };
   hk_GetPhysicalDeviceMemoryProperties2(hk_physical_device_to_handle(pdev),
                                         &props);
   return budget;
}

int
main(void)
{
   const uint64_t KiB = 1024ull;
   const uint64_t heap_size = 8ull * 1024 * 1024 * 1024;

   struct hk_instance instance = {0};
   instance.vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance.drirc.misc.heap_memory_percent = 0.5f;

   struct hk_physical_device pdev = {0};
   pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev.vk.instance = &instance.vk;
   pdev.mem_heap_count = 1;
   pdev.mem_heaps[0] = (struct hk_memory_heap){
      .size = heap_size,
      .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
   };
   pdev.mem_type_count = 1;
   pdev.mem_types[0] = (VkMemoryType){
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
      .heapIndex = 0,
   };

   struct agx_device dev;
   init_mock_agx_device(&dev, 128 * KiB);

   /* 1. Initial state: zero usage, valid system-derived budget, zero unused slots. */
   VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(&pdev);
   CHECK(b.heapUsage[0] == 0);
   CHECK(b.heapBudget[0] > 0 && b.heapBudget[0] <= heap_size);
   for (unsigned i = 1; i < VK_MAX_MEMORY_HEAPS; i++) {
      CHECK(b.heapUsage[i] == 0);
      CHECK(b.heapBudget[i] == 0);
   }

   /* 2. Live internal BO allocation increases heapUsage by exact BO size. */
   struct agx_bo *bo1 = agx_bo_create(&dev, 64 * KiB, AIL_PAGESIZE, 0, "test1");
   CHECK(bo1 && bo1->size == 64 * KiB);
   CHECK(agx_bo_process_allocated_bytes() == 64 * KiB);
   CHECK(agx_bo_process_cache_bytes() == 0);
   b = query_budget(&pdev);
   CHECK(b.heapUsage[0] == 64 * KiB);

   /* 3. Freeing to bo_cache excludes reclaimable cache bytes from live usage. */
   agx_bo_unreference(&dev, bo1);
   CHECK(agx_bo_process_allocated_bytes() == 64 * KiB);
   CHECK(agx_bo_process_cache_bytes() == 64 * KiB);
   b = query_budget(&pdev);
   CHECK(b.heapUsage[0] == 0);

   /* 4. Reusing cached BO for vkAllocateMemory strictly increases heapUsage
    * by exact BO size (monotonic for CTS multi-instance budget tests). */
   struct agx_bo *reused =
      agx_bo_create(&dev, 64 * KiB, AIL_PAGESIZE, 0, "explicit");
   CHECK(reused == bo1);
   hk_process_heap_account(0, (int64_t)reused->size, dev.bo_cache.forked);
   CHECK(agx_bo_process_cache_bytes() == 0);
   b = query_budget(&pdev);
   CHECK(b.heapUsage[0] == 64 * KiB);

   /* 5. Live internal BO alongside explicit allocation is included too. */
   struct agx_bo *internal =
      agx_bo_create(&dev, 32 * KiB, AIL_PAGESIZE, 0, "internal");
   CHECK(internal && internal->size == 32 * KiB);
   b = query_budget(&pdev);
   CHECK(b.heapUsage[0] == 96 * KiB);

   /* Free explicit BO back to cache -> only live internal BO remains counted. */
   hk_process_heap_account(0, -(int64_t)reused->size, dev.bo_cache.forked);
   agx_bo_unreference(&dev, reused);
   b = query_budget(&pdev);
   CHECK(b.heapUsage[0] == 32 * KiB);

   /* 6. Uncached direct free drops live usage immediately (no reaper race). */
   struct agx_bo *shared =
      agx_bo_create(&dev, 64 * KiB, AIL_PAGESIZE, AGX_BO_SHARED, "shared");
   CHECK(shared);
   b = query_budget(&pdev);
   CHECK(b.heapUsage[0] == 96 * KiB);
   agx_bo_unreference(&dev, shared);
   b = query_budget(&pdev);
   CHECK(b.heapUsage[0] == 32 * KiB);

   /* Cache cap eviction (max_size = 128 KiB): caching two more 64 KiB BOs
    * evicts the oldest cached BO without causing an upward spike in usage. */
   struct agx_bo *c1 = agx_bo_create(&dev, 64 * KiB, AIL_PAGESIZE, 0, "c1");
   struct agx_bo *c2 = agx_bo_create(&dev, 64 * KiB, AIL_PAGESIZE, 0, "c2");
   agx_bo_unreference(&dev, c1);
   agx_bo_unreference(&dev, c2);
   b = query_budget(&pdev);
   CHECK(b.heapUsage[0] == 32 * KiB);
   CHECK(agx_bo_process_cache_bytes() == 128 * KiB);

   /* 7. fork() resets process BO and explicit heap counters in child cleanly
    * without underflow when inherited objects are released. */
   hk_process_heap_account(0, (int64_t)internal->size, dev.bo_cache.forked);
   pid_t child = fork();
   CHECK(child >= 0);
   if (child == 0) {
      alarm(5);
      CHECK(agx_bo_process_allocated_bytes() == 0);
      CHECK(agx_bo_process_cache_bytes() == 0);
      b = query_budget(&pdev);
      CHECK(b.heapUsage[0] == 0);

      /* Tearing down inherited allocations must not underflow counters. */
      hk_process_heap_account(0, -(int64_t)internal->size, dev.bo_cache.forked);
      agx_bo_unreference(&dev, internal);
      finish_mock_agx_device(&dev);

      /* A fresh device opened in the child accounts accurately from 0. */
      struct agx_device child_dev;
      init_mock_agx_device(&child_dev, 128 * KiB);
      struct agx_bo *cbo =
         agx_bo_create(&child_dev, 32 * KiB, AIL_PAGESIZE, 0, "child");
      CHECK(cbo);
      b = query_budget(&pdev);
      CHECK(b.heapUsage[0] == 32 * KiB);
      agx_bo_unreference(&child_dev, cbo);
      finish_mock_agx_device(&child_dev);
      CHECK(agx_bo_process_allocated_bytes() == 0);
      CHECK(agx_bo_process_cache_bytes() == 0);
      _exit(0);
   }

   int status = 0;
   CHECK(waitpid(child, &status, 0) == child);
   CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);

   /* Parent accounting remains intact and returns cleanly to 0 on destroy. */
   hk_process_heap_account(0, -(int64_t)internal->size, dev.bo_cache.forked);
   agx_bo_unreference(&dev, internal);
   agx_bo_cache_evict_all(&dev);
   agx_bo_cache_wait(&dev);
   CHECK(agx_bo_process_allocated_bytes() == 0);
   CHECK(agx_bo_process_cache_bytes() == 0);
   b = query_budget(&pdev);
   CHECK(b.heapUsage[0] == 0);

   finish_mock_agx_device(&dev);
   puts("PASS memory budget live BO accounting, cache reuse monotonicity, and fork reset");
   return 0;
}
