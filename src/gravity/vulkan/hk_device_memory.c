/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "gravity/debug.h"
#include "hk_device_memory.h"

#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_physical_device.h"

#include "gravity/lib/agx_bo.h"
#include "wsi_common.h"
#include "util/hash_table.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"

#include <inttypes.h>
#include <sys/mman.h>

/* Supports opaque fd only */
const VkExternalMemoryProperties hk_opaque_fd_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
   .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
};

/* Supports opaque fd and dma_buf. */
const VkExternalMemoryProperties hk_dma_buf_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
};

static enum agx_bo_flags
hk_memory_type_flags(const VkMemoryType *type,
                     VkExternalMemoryHandleTypeFlagBits handle_types)
{
   unsigned flags = 0;

   if (handle_types)
      flags |= AGX_BO_SHARED | AGX_BO_SHAREABLE;

   return flags;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetMemoryFdPropertiesKHR(VkDevice device,
                            VkExternalMemoryHandleTypeFlagBits handleType,
                            int fd,
                            VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct agx_bo *bo;

   switch (handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT:
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
      bo = agx_bo_import(&dev->dev, fd);
      if (bo == NULL)
         return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      break;
   default:
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   uint32_t type_bits = 0;
   for (unsigned t = 0; t < pdev->mem_type_count; t++) {
      const unsigned flags =
         hk_memory_type_flags(&pdev->mem_types[t], handleType);
      if (!(flags & ~bo->flags))
         type_bits |= (1 << t);
   }

   pMemoryFdProperties->memoryTypeBits = type_bits & hk_general_memory_types(pdev);

   agx_bo_unreference(&dev->dev, bo);

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_AllocateMemory(VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
                  const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMem)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_device_memory *mem;
   VkResult result = VK_SUCCESS;

   const VkImportMemoryFdInfoKHR *fd_info =
      vk_find_struct_const(pAllocateInfo->pNext, IMPORT_MEMORY_FD_INFO_KHR);
   const VkExportMemoryAllocateInfo *export_info =
      vk_find_struct_const(pAllocateInfo->pNext, EXPORT_MEMORY_ALLOCATE_INFO);
   const VkMemoryType *type = &pdev->mem_types[pAllocateInfo->memoryTypeIndex];

   VkExternalMemoryHandleTypeFlagBits handle_types = 0;
   if (export_info != NULL)
      handle_types |= export_info->handleTypes;
   if (fd_info != NULL)
      handle_types |= fd_info->handleType;

   const unsigned flags = hk_memory_type_flags(type, handle_types);

   uint32_t alignment = 16384; /* Apple page size */

   struct hk_memory_heap *heap = &pdev->mem_heaps[type->heapIndex];
   if (p_atomic_read(&heap->used) > heap->size)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   const uint64_t aligned_size =
      align64(pAllocateInfo->allocationSize, alignment);

   mem = vk_device_memory_create(&dev->vk, pAllocateInfo, pAllocator,
                                 sizeof(*mem));
   if (!mem)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   simple_mtx_init(&mem->index_va_lock, mtx_plain);
   mem->index_va = NULL;
   mem->map = NULL;
   mem->map_size = 0;
   mem->map_cached = false;
   if (fd_info && fd_info->handleType) {
      assert(
         fd_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
         fd_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);

      mem->bo = agx_bo_import(&dev->dev, fd_info->fd);
      if (mem->bo == NULL) {
         result = vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
         goto fail_alloc;
      }
      assert(!(flags & ~mem->bo->flags));
   } else {
      enum agx_bo_flags flags = 0;
      if (handle_types)
         flags |= AGX_BO_SHAREABLE;
      if (type->propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
         flags |= AGX_BO_WRITEBACK;
      if (pAllocateInfo->memoryTypeIndex == pdev->apple9_descriptor_mem_type)
         flags |= AGX_BO_LOW_VA;

      /* D3D12 places resources in heaps at 64-KiB granularity and
       * guarantees the alignment of their GPU addresses. Translation layers
       * derive those addresses from the memory's, so align large ones.
       */
      unsigned va_align = aligned_size >= 65536 ? 65536 : 0;

      /* Capture-replay memory lives in the replay range, at its captured
       * address on replay. Buffers and images bound to it get their captured
       * addresses with it, and so do descriptors that embed them.
       */
      enum agx_va_flags va_flags = 0;
      uint64_t replay_addr = 0;
      if (mem->vk.alloc_flags &
          VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) {
         const VkMemoryOpaqueCaptureAddressAllocateInfo *replay_info =
            vk_find_struct_const(pAllocateInfo->pNext,
                                 MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO);
         if (replay_info)
            replay_addr = replay_info->opaqueCaptureAddress;

         va_flags = AGX_VA_REPLAY | (replay_addr ? AGX_VA_FIXED : 0);
      }

      mem->bo = agx_bo_create_va(&dev->dev, aligned_size, va_align, flags,
                                 va_flags, replay_addr, "App memory");
      if (!mem->bo) {
         result = replay_addr
                     ? vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                                 "Replay address 0x%" PRIx64 " unavailable",
                                 replay_addr)
                     : vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto fail_alloc;
      }
   }

   /* Sparse buffers only use the read-only shadow VA when soft faults are
    * disabled (hk_buffer_address_ro falls back to the primary VA under soft
    * faults). Skip the redundant VM_BIND on soft-fault devices.
    */
   if (pdev->vk.supported_features.sparseResidencyBuffer &&
       !agx_has_soft_fault(&dev->dev) &&
       !(mem->bo->flags & AGX_BO_LOW_VA)) {
      int ret = agx_bo_bind(&dev->dev, mem->bo,
                         agx_rw_addr_to_ro(&dev->dev, mem->bo->va->addr),
                         mem->bo->size, 0, DRM_ASAHI_BIND_READ);
      if (ret) {
         agx_bo_unreference(&dev->dev, mem->bo);
         result = vk_error(dev, VK_ERROR_UNKNOWN);
         goto fail_alloc;
      }
   }

   if (agx_apple9_debug_enabled(AGX_A9_DBG_REPLAY)) {
      const VkMemoryAllocateFlagsInfo *flags_info =
         vk_find_struct_const(pAllocateInfo->pNext, MEMORY_ALLOCATE_FLAGS_INFO);
      const VkMemoryOpaqueCaptureAddressAllocateInfo *opaque_info =
         vk_find_struct_const(pAllocateInfo->pNext,
                              MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO);
      fprintf(stderr,
              "hk-replay: memory size=0x%" PRIx64 " type=%u flags=0x%x "
              "requested=0x%" PRIx64 " got=0x%" PRIx64 "\n",
              (uint64_t)pAllocateInfo->allocationSize,
              pAllocateInfo->memoryTypeIndex,
              flags_info ? flags_info->flags : 0,
              opaque_info ? opaque_info->opaqueCaptureAddress : 0,
              mem->bo->va ? mem->bo->va->addr : 0);
   }

   if (!hk_memory_init_va_tracking(dev, mem)) {
      agx_bo_unreference(&dev->dev, mem->bo);
      result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail_alloc;
   }

   uint64_t heap_used = p_atomic_add_return(&heap->used, mem->bo->size);
   hk_process_heap_account(type->heapIndex, (int64_t)mem->bo->size,
                           dev->dev.bo_cache.forked);
   if (heap_used > heap->size) {
      hk_FreeMemory(device, hk_device_memory_to_handle(mem), pAllocator);
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Out of heap memory");
   }

   if (fd_info && fd_info->handleType) {
      /* From the Vulkan spec:
       *
       *    "Importing memory from a file descriptor transfers ownership of
       *    the file descriptor from the application to the Vulkan
       *    implementation. The application must not perform any operations on
       *    the file descriptor after a successful import."
       *
       * If the import fails, we leave the file descriptor open.
       */
      close(fd_info->fd);
   }

   *pMem = hk_device_memory_to_handle(mem);

   return VK_SUCCESS;

fail_alloc:
   simple_mtx_destroy(&mem->index_va_lock);
   vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
hk_FreeMemory(VkDevice device, VkDeviceMemory _mem,
              const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_device_memory, mem, _mem);
   struct hk_physical_device *pdev = hk_device_physical(dev);

   if (!mem)
      return;

   const VkMemoryType *type = &pdev->mem_types[mem->vk.memory_type_index];
   struct hk_memory_heap *heap = &pdev->mem_heaps[type->heapIndex];
   p_atomic_add(&heap->used, -((int64_t)mem->bo->size));
   hk_process_heap_account(type->heapIndex, -((int64_t)mem->bo->size),
                           dev->dev.bo_cache.forked);

   /* Freeing mapped memory implicitly unmaps it. Cached API mappings are
    * returned to the bounded API-map LRU for BO cache reuse and unmapped on
    * eviction or in agx_bo_close().
    */
   if (mem->map) {
      if (mem->map_cached)
         agx_bo_api_map_release(mem->bo);
      else
         munmap(mem->map, mem->map_size);
   }

   hk_memory_finish_va_tracking(dev, mem);
   hk_memory_free_index_va(dev, mem);
   simple_mtx_destroy(&mem->index_va_lock);
   agx_bo_unreference(&dev->dev, mem->bo);

   vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
}

uint64_t
hk_memory_index_address(struct hk_device *dev, struct hk_device_memory *mem)
{
   if (mem->bo->va->flags & AGX_VA_USC)
      return mem->bo->va->addr;

   if (mem->vk.size > HK_INDEX_ALIAS_ALLOCATION_MAX)
      return 0;

   simple_mtx_lock(&mem->index_va_lock);
   if (!mem->index_va) {
      uint64_t size = align64(mem->vk.size, AIL_PAGESIZE);
      uint64_t charge = size + dev->dev.guard_size;
      uint64_t used = p_atomic_read(&dev->apple9_index_alias_bytes);
      for (;;) {
         if (charge > HK_INDEX_ALIAS_BUDGET ||
             used > HK_INDEX_ALIAS_BUDGET - charge) {
            simple_mtx_unlock(&mem->index_va_lock);
            return 0;
         }
         uint64_t previous = p_atomic_cmpxchg(&dev->apple9_index_alias_bytes,
                                             used, used + charge);
         if (previous == used)
            break;
         used = previous;
      }
      struct agx_va *va =
         agx_va_alloc(&dev->dev, size, AIL_PAGESIZE, AGX_VA_USC, 0);
      if (va) {
         if (agx_bo_bind(&dev->dev, mem->bo, va->addr, size, 0,
                         DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE) == 0)
            mem->index_va = va;
         else
            agx_va_free(&dev->dev, va, true);
      }
      if (!mem->index_va)
         p_atomic_add(&dev->apple9_index_alias_bytes, -((int64_t)charge));
   }
   uint64_t addr = mem->index_va ? mem->index_va->addr : 0;
   simple_mtx_unlock(&mem->index_va_lock);

   /* The caller uses a buffer-sized alias when sharing is unavailable. */
   return addr;
}

void
hk_memory_free_index_va(struct hk_device *dev, struct hk_device_memory *mem)
{
   if (!mem->index_va)
      return;

   uint64_t charge = mem->index_va->size_B;
   agx_va_free(&dev->dev, mem->index_va, true);
   p_atomic_add(&dev->apple9_index_alias_bytes, -((int64_t)charge));
   mem->index_va = NULL;
}

/* Cap uncoalesced sparse fragments per BO to keep sparse tile tracking O(1)
 * bounded; exceeding it conservatively falls back to full CDM flushes.
 */
#define HK_VA_MAX_SPARSE_RANGES 256

static uint64_t
hk_va_bo_key(const struct agx_bo *bo)
{
   if (bo->handle)
      return (uint64_t)bo->handle;
   /* Fallback for synthetic unit-test BOs without a GEM handle. */
   return (uint64_t)(uintptr_t)bo | (1ull << 63);
}

static void
hk_va_bo_destroy(struct hk_device *dev, struct hk_va_bo *va_bo)
{
   util_dynarray_fini(&va_bo->primary_ranges);
   util_dynarray_fini(&va_bo->other_ranges);
   if (va_bo->aliased)
      p_atomic_dec(&dev->va_alias_count);
   if (va_bo->sparse_aliased)
      p_atomic_dec(&dev->sparse_cdm_full_flush_count);
   simple_mtx_destroy(&va_bo->lock);
   free(va_bo);
}

bool
hk_memory_init_va_tracking(struct hk_device *dev, struct hk_device_memory *mem)
{
   if (!mem->bo) {
      mem->va_bo = NULL;
      return true;
   }

   const uint64_t key = hk_va_bo_key(mem->bo);
   simple_mtx_lock(&dev->va_alias_lock);
   struct hk_va_bo *va_bo =
      dev->va_alias_bos ? _mesa_hash_table_u64_search(dev->va_alias_bos, key)
                        : NULL;
   if (va_bo) {
      va_bo->mem_refcnt++;
      va_bo->obj_refcnt++;
      mem->va_bo = va_bo;
      simple_mtx_unlock(&dev->va_alias_lock);
      return true;
   }

   va_bo = calloc(1, sizeof(*va_bo));
   if (!va_bo) {
      simple_mtx_unlock(&dev->va_alias_lock);
      return false;
   }
   va_bo->key = key;
   va_bo->primary_base = mem->bo->va ? mem->bo->va->addr : 0;
   simple_mtx_init(&va_bo->lock, mtx_plain);
   va_bo->primary_ranges = UTIL_DYNARRAY_INIT;
   va_bo->other_ranges = UTIL_DYNARRAY_INIT;
   va_bo->mem_refcnt = 1;
   va_bo->obj_refcnt = 1;
   if (dev->va_alias_bos)
      _mesa_hash_table_u64_insert(dev->va_alias_bos, key, va_bo);
   mem->va_bo = va_bo;
   simple_mtx_unlock(&dev->va_alias_lock);
   return true;
}

void
hk_memory_finish_va_tracking(struct hk_device *dev,
                             struct hk_device_memory *mem)
{
   struct hk_va_bo *va_bo = mem->va_bo;
   if (!va_bo)
      return;
   mem->va_bo = NULL;

   simple_mtx_lock(&dev->va_alias_lock);
   assert(va_bo->mem_refcnt > 0 && va_bo->obj_refcnt > 0);
   if (--va_bo->mem_refcnt == 0 && dev->va_alias_bos)
      _mesa_hash_table_u64_remove(dev->va_alias_bos, va_bo->key);
   bool destroy = (--va_bo->obj_refcnt == 0);
   simple_mtx_unlock(&dev->va_alias_lock);

   if (destroy)
      hk_va_bo_destroy(dev, va_bo);
}

static bool
hk_va_ranges_overlap_other(struct util_dynarray *ranges, uint64_t start,
                           uint64_t end, uint64_t va_base)
{
   util_dynarray_foreach(ranges, struct hk_va_range, r) {
      if (r->start < end && start < r->end &&
          (r->va_base_mixed || r->va_base != va_base))
         return true;
   }
   return false;
}

static bool
hk_va_ranges_remove_id(struct util_dynarray *ranges, uint64_t bind_id)
{
   unsigned n = util_dynarray_num_elements(ranges, struct hk_va_range);
   struct hk_va_range *arr = ranges->data;
   for (unsigned i = n; i-- > 0;) {
      if (arr[i].bind_id == bind_id) {
         arr[i] = arr[n - 1];
         ranges->size -= sizeof(*arr);
         return true;
      }
   }
   return false;
}

static void
hk_va_bo_mark_aliased(struct hk_device *dev, struct hk_va_bo *va_bo, bool sparse)
{
   if (!va_bo->aliased) {
      va_bo->aliased = true;
      p_atomic_inc(&dev->va_alias_count);
   }
   if ((sparse || va_bo->has_sparse_bind) && !va_bo->sparse_aliased) {
      va_bo->sparse_aliased = true;
      p_atomic_inc(&dev->sparse_cdm_full_flush_count);
   }
   util_dynarray_fini(&va_bo->primary_ranges);
   util_dynarray_fini(&va_bo->other_ranges);
}

void
hk_memory_record_va_bind(struct hk_device *dev, struct hk_device_memory *mem,
                         uint64_t mem_offset, uint64_t size, uint64_t gpu_addr,
                         uint64_t *out_bo_key, uint64_t *out_bind_id)
{
   struct hk_va_bo *va_bo = mem->va_bo;
   if (size == 0 || !va_bo)
      return;

   /* Align outward to 128-byte cache-line granularity so two distinct GPU VAs
    * sharing a cache line in Apple9's virtually-tagged shader cache are caught
    * as aliases, while disjoint 16 KiB-aligned sub-allocations stay distinct.
    */
   const uint64_t start = mem_offset & ~127ull;
   const uint64_t end = align64(mem_offset + size, 128);
   const uint64_t va_base = gpu_addr - mem_offset;
   const bool sparse_bind = (out_bind_id == NULL);

   simple_mtx_lock(&va_bo->lock);
   if (sparse_bind)
      va_bo->has_sparse_bind = true;
   if (va_bo->aliased) {
      if (sparse_bind && !va_bo->sparse_aliased) {
         va_bo->sparse_aliased = true;
         p_atomic_inc(&dev->sparse_cdm_full_flush_count);
      }
      simple_mtx_unlock(&va_bo->lock);
      return;
   }

   if (va_bo->primary_base == 0 && mem->bo && mem->bo->va)
      va_bo->primary_base = mem->bo->va->addr;

   const bool is_primary = (va_base == va_bo->primary_base);
   bool aliased =
      hk_va_ranges_overlap_other(&va_bo->other_ranges, start, end, va_base);
   if (!aliased && !is_primary)
      aliased = hk_va_ranges_overlap_other(&va_bo->primary_ranges, start, end,
                                           va_base);

   if (aliased) {
      hk_va_bo_mark_aliased(dev, va_bo, sparse_bind);
      simple_mtx_unlock(&va_bo->lock);
      return;
   }

   struct util_dynarray *target =
      is_primary ? &va_bo->primary_ranges : &va_bo->other_ranges;
   if (!out_bind_id) {
      /* Sparse bind (no per-resource destroy hook): coalesce overlapping
       * same-VA ranges and strictly adjacent disjoint sparse ranges (bridging
       * gaps so twiddled sparse image tile binds stay O(1) bounded).
       */
      unsigned n = util_dynarray_num_elements(target, struct hk_va_range);
      struct hk_va_range *arr = target->data;
      unsigned merged_idx = UINT32_MAX;
      for (unsigned i = 0; i < n;) {
         if (arr[i].bind_id == 0 &&
             arr[i].start <= end && start <= arr[i].end) {
            if (merged_idx == UINT32_MAX) {
               if (arr[i].va_base != va_base)
                  arr[i].va_base_mixed = true;
               arr[i].start = MIN2(arr[i].start, start);
               arr[i].end = MAX2(arr[i].end, end);
               merged_idx = i;
               i++;
            } else {
               if (arr[i].va_base_mixed ||
                   arr[i].va_base != arr[merged_idx].va_base)
                  arr[merged_idx].va_base_mixed = true;
               arr[merged_idx].start = MIN2(arr[merged_idx].start, arr[i].start);
               arr[merged_idx].end = MAX2(arr[merged_idx].end, arr[i].end);
               arr[i] = arr[--n];
               target->size -= sizeof(*arr);
            }
         } else {
            i++;
         }
      }
      if (merged_idx == UINT32_MAX) {
         if (n >= HK_VA_MAX_SPARSE_RANGES) {
            hk_va_bo_mark_aliased(dev, va_bo, true);
            simple_mtx_unlock(&va_bo->lock);
            return;
         }
         struct hk_va_range range = {
            .start = start,
            .end = end,
            .va_base = va_base,
            .bind_id = 0,
            .va_base_mixed = false,
         };
         util_dynarray_append(target, range);
      }
   } else {
      uint64_t bind_id = p_atomic_inc_return(&dev->next_va_bind_id);
      struct hk_va_range range = {
         .start = start,
         .end = end,
         .va_base = va_base,
         .bind_id = bind_id,
         .va_base_mixed = false,
      };
      util_dynarray_append(target, range);
      if (out_bo_key)
         *out_bo_key = va_bo->key;
      *out_bind_id = bind_id;
   }
   simple_mtx_unlock(&va_bo->lock);
}

void
hk_memory_remove_va_bind(struct hk_device *dev, uint64_t bo_key,
                         uint64_t bind_id)
{
   if (!bo_key || !bind_id)
      return;

   simple_mtx_lock(&dev->va_alias_lock);
   struct hk_va_bo *va_bo =
      dev->va_alias_bos ? _mesa_hash_table_u64_search(dev->va_alias_bos, bo_key)
                        : NULL;
   if (va_bo)
      va_bo->obj_refcnt++;
   simple_mtx_unlock(&dev->va_alias_lock);

   if (!va_bo)
      return;

   simple_mtx_lock(&va_bo->lock);
   if (!va_bo->aliased) {
      if (!hk_va_ranges_remove_id(&va_bo->other_ranges, bind_id))
         hk_va_ranges_remove_id(&va_bo->primary_ranges, bind_id);
   }
   simple_mtx_unlock(&va_bo->lock);

   simple_mtx_lock(&dev->va_alias_lock);
   bool destroy = (--va_bo->obj_refcnt == 0);
   simple_mtx_unlock(&dev->va_alias_lock);

   if (destroy)
      hk_va_bo_destroy(dev, va_bo);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_MapMemory2KHR(VkDevice device, const VkMemoryMapInfoKHR *pMemoryMapInfo,
                 void **ppData)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_device_memory, mem, pMemoryMapInfo->memory);

   if (mem == NULL) {
      *ppData = NULL;
      return VK_SUCCESS;
   }

   const VkDeviceSize offset = pMemoryMapInfo->offset;
   const VkDeviceSize size = vk_device_memory_range(
      &mem->vk, pMemoryMapInfo->offset, pMemoryMapInfo->size);

   void *fixed_addr = NULL;
   if (pMemoryMapInfo->flags & VK_MEMORY_MAP_PLACED_BIT_EXT) {
      const VkMemoryMapPlacedInfoEXT *placed_info = vk_find_struct_const(
         pMemoryMapInfo->pNext, MEMORY_MAP_PLACED_INFO_EXT);
      fixed_addr = placed_info->pPlacedAddress;
   }

   /* From the Vulkan spec version 1.0.32 docs for MapMemory:
    *
    *  * If size is not equal to VK_WHOLE_SIZE, size must be greater than 0
    *    assert(size != 0);
    *  * If size is not equal to VK_WHOLE_SIZE, size must be less than or
    *    equal to the size of the memory minus offset
    */
   assert(size > 0);
   assert(offset + size <= mem->bo->size);

   if (size != (size_t)size) {
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                       "requested size 0x%" PRIx64 " does not fit in %u bits",
                       size, (unsigned)(sizeof(size_t) * 8));
   }

   /* From the Vulkan 1.2.194 spec:
    *
    *    "memory must not be currently host mapped"
    */
   if (mem->map != NULL) {
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                       "Memory object already mapped.");
   }

   /* Map the allocation, not the BO, which is larger when it came from the BO
    * cache: a placed mapping must leave the pages after the allocation alone.
    * Non-placed mappings of private BOs on 64-bit reuse a bounded cached
    * mapping of exact map_size via agx_bo_api_map_acquire() to avoid repeated
    * mmap/munmap + page-fault churn on recycled BOs.
    */
   struct hk_physical_device *pdev = hk_device_physical(dev);
   size_t map_size =
      align64(mem->vk.size, pdev->vk.properties.minMemoryMapAlignment);
   assert(map_size <= mem->bo->size);

   const bool use_cached =
      fixed_addr == NULL && sizeof(void *) > 4 &&
      !(mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE));
   void *map;
   if (use_cached) {
      map = agx_bo_api_map_acquire(mem->bo, map_size);
   } else {
      bool evicted = fixed_addr ? agx_bo_api_map_evict_range(fixed_addr, map_size)
                                : false;
      map = agx_bo_map_range(mem->bo, fixed_addr, map_size);
      if (map == NULL && evicted) {
         /* Release detached GEM VMA without punching a hole in fixed_addr. */
         (void)mmap(fixed_addr, map_size, PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
      }
   }
   if (map == NULL)
      return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);

   assert(!fixed_addr || map == fixed_addr);
   mem->map = map;
   mem->map_size = map_size;
   mem->map_cached = use_cached;
   *ppData = (uint8_t *)mem->map + offset;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_UnmapMemory2KHR(VkDevice device,
                   const VkMemoryUnmapInfoKHR *pMemoryUnmapInfo)
{
   VK_FROM_HANDLE(hk_device_memory, mem, pMemoryUnmapInfo->memory);

   if (mem == NULL)
      return VK_SUCCESS;

   if (mem->map == NULL)
      return VK_SUCCESS;

   if (pMemoryUnmapInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT) {
      VK_FROM_HANDLE(hk_device, dev, device);

      void *err = mmap(mem->map, mem->map_size, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
      if (err == MAP_FAILED) {
         return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                          "Failed to map over original mapping");
      }
      if (mem->map_cached)
         agx_bo_api_map_detach(mem->bo);
   } else if (mem->map_cached) {
      agx_bo_api_map_release(mem->bo);
   } else {
      munmap(mem->map, mem->map_size);
   }

   mem->map = NULL;
   mem->map_size = 0;
   mem->map_cached = false;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_FlushMappedMemoryRanges(VkDevice device, uint32_t memoryRangeCount,
                           const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_InvalidateMappedMemoryRanges(VkDevice device, uint32_t memoryRangeCount,
                                const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDeviceMemoryCommitment(VkDevice device, VkDeviceMemory _mem,
                             VkDeviceSize *pCommittedMemoryInBytes)
{
   VK_FROM_HANDLE(hk_device_memory, mem, _mem);

   *pCommittedMemoryInBytes = mem->bo->size;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetMemoryFdKHR(VkDevice device, const VkMemoryGetFdInfoKHR *pGetFdInfo,
                  int *pFD)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_device_memory, memory, pGetFdInfo->memory);

   switch (pGetFdInfo->handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT:
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT: {
      int fd = agx_bo_export(&dev->dev, memory->bo);
      if (fd < 0)
         return vk_error(dev, VK_ERROR_TOO_MANY_OBJECTS);
      *pFD = fd;
      return VK_SUCCESS;
   }
   default:
      assert(!"unsupported handle type");
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
   }
}

VKAPI_ATTR uint64_t VKAPI_CALL
hk_GetDeviceMemoryOpaqueCaptureAddress(
   UNUSED VkDevice device,
   const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   VK_FROM_HANDLE(hk_device_memory, mem, pInfo->memory);

   /* Only capture-replay memory can be placed at a given address again. */
   if (!(mem->bo->va->flags & AGX_VA_REPLAY))
      return 0;

   return mem->bo->va->addr;
}

/* Device memory is never paged out, so priorities have no effect. */
VKAPI_ATTR void VKAPI_CALL
hk_SetDeviceMemoryPriorityEXT(VkDevice device, VkDeviceMemory memory,
                              float priority)
{
}
