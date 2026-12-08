/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_device.h"
#include "hk_apple9_mesh.h"
#include "agx_timeline.h"
#include "vk_util.h"
#include "wsi_common_entrypoints.h"

#include "agx_libagx.h"
#include "agx_apple9.h"
#include "agx_helpers.h"
#include "hk_cmd_buffer.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

#include "gravity/lib/agx_bo.h"
#include "gravity/lib/agx_device.h"
#include "gravity/lib/agx_hw.h"
#include "compiler/nir/nir_builder.h"
#include "poly/geometry.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"
#include "vulkan/vulkan_core.h"
#include "vulkan/wsi/wsi_common.h"
#include "layout.h"
#include "vk_cmd_enqueue_entrypoints.h"
#include "vk_common_entrypoints.h"
#include "vk_debug_utils.h"
#include "vk_device.h"
#include "vk_pipeline_cache.h"
#include "vk_shader.h"
#include "hk_queue.h"
#include "util/u_debug.h"
#include <xf86drm.h>

#include <fcntl.h>
#include <xf86drm.h>

/* clang-format off */
static const struct debug_named_value hk_perf_options[] = {
   {"nobarrier", HK_PERF_NOBARRIER,"Ignore pipeline barriers"},
   {"norobust",  HK_PERF_NOROBUST, "Disable robustness"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

/*
 * We preupload some constants so we can cheaply reference later without extra
 * allocation and copying.
 *
 * TODO: This is small, don't waste a whole BO.
 */
static VkResult
hk_upload_rodata(struct hk_device *dev)
{
   dev->rodata.bo = agx_bo_create(&dev->dev, 2 * sizeof(struct poly_heap), 0, 0,
                                  "Read only data");

   if (!dev->rodata.bo)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   uint32_t offs = 0;

   /* The heap descriptor isn't strictly readonly data, but we only have a
    * single instance of it device-wide and -- after initializing at heap
    * allocate time -- it is read-only from the CPU perspective. The GPU uses it
    * for scratch, but is required to reset it after use to ensure resubmitting
    * the same command buffer works.
    *
    * So, we allocate it here for convenience.
    */
   dev->rodata.heap = dev->rodata.bo->va->addr + offs;
   offs += sizeof(struct poly_heap);
   dev->rodata.mesh_heap = dev->rodata.bo->va->addr + offs;
   offs += sizeof(struct poly_heap);

   return VK_SUCCESS;
}

static uint32_t
internal_key_hash(const void *key_)
{
   const struct hk_internal_key *key = key_;

   return _mesa_hash_data(key, sizeof(struct hk_internal_key) + key->key_size);
}

static bool
internal_key_equal(const void *a_, const void *b_)
{
   const struct hk_internal_key *a = a_;
   const struct hk_internal_key *b = b_;

   return a->builder == b->builder && a->key_size == b->key_size &&
          memcmp(a->key, b->key, a->key_size) == 0;
}

static VkResult
hk_init_internal_shaders(struct hk_internal_shaders *s)
{
   s->ht = _mesa_hash_table_create(NULL, internal_key_hash, internal_key_equal);
   if (!s->ht)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   simple_mtx_init(&s->lock, mtx_plain);
   return VK_SUCCESS;
}

static void
hk_destroy_internal_shaders(struct hk_device *dev,
                            struct hk_internal_shaders *s)
{
   hash_table_foreach(s->ht, ent) {
      struct hk_api_shader *obj = ent->data;
      hk_api_shader_destroy(&dev->vk, &obj->vk, NULL);
   }

   _mesa_hash_table_destroy(s->ht, NULL);
   simple_mtx_destroy(&s->lock);
}

/* Immutable state shares device-owned USC slabs. Each shader or view owns
 * its allocation; addresses stay fixed for the lifetime of that object. */
static bool
hk_usc_slab_create(void *data, uint64_t size, uint64_t reserve,
                   struct hk_descriptor_backing *out)
{
   struct hk_device *dev = data;
   assert(!reserve);
   struct agx_bo *bo = agx_bo_create(
      &dev->dev, size, 0, AGX_BO_LOW_VA | AGX_BO_READONLY | AGX_BO_WRITEBACK,
      "Immutable USC state");
   if (!bo)
      return false;
   void *map = agx_bo_map(bo);
   if (!map) {
      agx_bo_unreference(&dev->dev, bo);
      return false;
   }
   *out = (struct hk_descriptor_backing){
      .bo = bo, .addr = bo->va->addr, .map = map, .size = bo->size,
   };
   return true;
}

static void
hk_usc_slab_destroy(void *data, struct hk_descriptor_backing *backing)
{
   struct hk_device *dev = data;
   agx_bo_unreference(&dev->dev, backing->bo);
}

static const struct hk_descriptor_memory_ops hk_usc_ops = {
   .create = hk_usc_slab_create,
   .destroy = hk_usc_slab_destroy,
};

void
hk_device_init_usc_heap(struct hk_device *dev)
{
   simple_mtx_init(&dev->usc_heap_lock, mtx_plain);
   hk_usc_heap_init(&dev->usc_heap, &hk_usc_ops, dev);
}

void
hk_device_finish_usc_heap(struct hk_device *dev)
{
   hk_usc_heap_finish(&dev->usc_heap);
   simple_mtx_destroy(&dev->usc_heap_lock);
}

/* 2^16 entries: the G17G image-store PBE index window (see hk_device.h). */
#define HK_G17G_PBE_ENTRIES 65536u

static uint32_t
hk_g17g_pbe_hash(const void *key)
{
   return _mesa_hash_data(key, AGX_APPLE9_TEXTURE_TABLE_STRIDE);
}

static bool
hk_g17g_pbe_equal(const void *a, const void *b)
{
   return !memcmp(a, b, AGX_APPLE9_TEXTURE_TABLE_STRIDE);
}

VkResult
hk_g17g_pbe_init(struct hk_device *dev)
{
   if (!agx_is_apple10(&dev->dev))
      return VK_SUCCESS;
   const size_t size =
      (size_t)HK_G17G_PBE_ENTRIES * AGX_APPLE9_TEXTURE_TABLE_STRIDE;
   dev->g17g_pbe.bo = agx_bo_create(&dev->dev, size, 0, 0, "G17G storage PBEs");
   if (!dev->g17g_pbe.bo)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   uint8_t *map = agx_bo_map(dev->g17g_pbe.bo);
   if (!map) {
      agx_bo_unreference(&dev->dev, dev->g17g_pbe.bo);
      dev->g17g_pbe.bo = NULL;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   memset(map, 0, size);
   agx_apple9_set_null_pbe(map);
   dev->g17g_pbe.shared =
      _mesa_hash_table_create(NULL, hk_g17g_pbe_hash, hk_g17g_pbe_equal);
   if (!dev->g17g_pbe.shared) {
      agx_bo_unreference(&dev->dev, dev->g17g_pbe.bo);
      dev->g17g_pbe.bo = NULL;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   simple_mtx_init(&dev->g17g_pbe.lock, mtx_plain);
   /* Offsets are indices times the stride; entry 0 stays the null PBE (and
    * the VMA heap cannot return offset 0 anyway). */
   util_vma_heap_init(&dev->g17g_pbe.vma, AGX_APPLE9_TEXTURE_TABLE_STRIDE,
                      (uint64_t)(HK_G17G_PBE_ENTRIES - 1) *
                         AGX_APPLE9_TEXTURE_TABLE_STRIDE);
   dev->g17g_pbe.vma.alloc_high = false;
   dev->dev.g17g_pbe_base = dev->g17g_pbe.bo->va->addr;
   return VK_SUCCESS;
}

void
hk_g17g_pbe_finish(struct hk_device *dev)
{
   if (!dev->g17g_pbe.bo)
      return;
   _mesa_hash_table_destroy(dev->g17g_pbe.shared, NULL);
   util_vma_heap_finish(&dev->g17g_pbe.vma);
   simple_mtx_destroy(&dev->g17g_pbe.lock);
   agx_bo_unreference(&dev->dev, dev->g17g_pbe.bo);
   dev->g17g_pbe.bo = NULL;
   dev->dev.g17g_pbe_base = 0;
}

static uint32_t
hk_g17g_pbe_alloc_locked(struct hk_device *dev, const uint8_t *pbe,
                         unsigned count)
{
   const uint64_t size = (uint64_t)count * AGX_APPLE9_TEXTURE_TABLE_STRIDE;
   uint64_t offset = count ? util_vma_heap_alloc(&dev->g17g_pbe.vma, size,
                                                 AGX_APPLE9_TEXTURE_TABLE_STRIDE)
                           : 0;
   if (!offset) {
      if (!dev->g17g_pbe.warned)
         mesa_logw("hk: G17G storage PBE heap exhausted (%u entries); "
                   "image stores through new views are dropped",
                   HK_G17G_PBE_ENTRIES);
      dev->g17g_pbe.warned = true;
      return 0;
   }
   memcpy((uint8_t *)agx_bo_map(dev->g17g_pbe.bo) + offset, pbe, size);
   return (uint32_t)(offset / AGX_APPLE9_TEXTURE_TABLE_STRIDE);
}

/* Copy a packed PBE into the heap; returns its index, 0 (the null PBE) when
 * the heap is unused or full. */
uint32_t
hk_g17g_pbe_alloc(struct hk_device *dev, const uint8_t *pbe)
{
   if (!dev->g17g_pbe.bo)
      return 0;
   simple_mtx_lock(&dev->g17g_pbe.lock);
   uint32_t index = hk_g17g_pbe_alloc_locked(dev, pbe, 1);
   simple_mtx_unlock(&dev->g17g_pbe.lock);
   return index;
}

/* count consecutive entries (PBE i at index + i), 0 on failure. */
uint32_t
hk_g17g_pbe_alloc_n(struct hk_device *dev, const uint8_t *pbes, unsigned count)
{
   if (!dev->g17g_pbe.bo)
      return 0;
   simple_mtx_lock(&dev->g17g_pbe.lock);
   uint32_t index = hk_g17g_pbe_alloc_locked(dev, pbes, count);
   simple_mtx_unlock(&dev->g17g_pbe.lock);
   return index;
}

uint32_t
hk_g17g_pbe_get_shared(struct hk_device *dev, const uint8_t *pbe)
{
   if (!dev->g17g_pbe.bo)
      return 0;
   simple_mtx_lock(&dev->g17g_pbe.lock);
   uint32_t index = 0;
   struct hash_entry *he = _mesa_hash_table_search(dev->g17g_pbe.shared, pbe);
   if (he) {
      index = (uint32_t)(uintptr_t)he->data;
   } else {
      void *key = ralloc_memdup(dev->g17g_pbe.shared, pbe,
                                AGX_APPLE9_TEXTURE_TABLE_STRIDE);
      index = key ? hk_g17g_pbe_alloc_locked(dev, pbe, 1) : 0;
      if (index)
         _mesa_hash_table_insert(dev->g17g_pbe.shared, key,
                                 (void *)(uintptr_t)index);
   }
   simple_mtx_unlock(&dev->g17g_pbe.lock);
   return index;
}

void
hk_g17g_pbe_free_n(struct hk_device *dev, uint32_t index, unsigned count)
{
   if (!index || !count || !dev->g17g_pbe.bo)
      return;
   simple_mtx_lock(&dev->g17g_pbe.lock);
   util_vma_heap_free(&dev->g17g_pbe.vma,
                      (uint64_t)index * AGX_APPLE9_TEXTURE_TABLE_STRIDE,
                      (uint64_t)count * AGX_APPLE9_TEXTURE_TABLE_STRIDE);
   simple_mtx_unlock(&dev->g17g_pbe.lock);
}

void
hk_g17g_pbe_free(struct hk_device *dev, uint32_t index)
{
   hk_g17g_pbe_free_n(dev, index, 1);
}

static VkResult
hk_check_status(struct vk_device *device)
{
   struct hk_device *dev = container_of(device, struct hk_device, vk);

   /* A GPU fault or timeout completes the affected fences with an error, so
    * waits succeed. Without this check the application would read garbage
    * instead of seeing VK_ERROR_DEVICE_LOST. Guest fences under virtio carry
    * no error; there only failed submissions report device loss.
    */
   vk_foreach_queue(vk_queue, &dev->vk) {
      struct hk_queue *queue = container_of(vk_queue, struct hk_queue, vk);
      int status = queue->completion_initialized
                      ? hk_queue_completion_status(&queue->completion) : 1;
      if (status < 0) {
         return vk_device_set_lost(&dev->vk, "GPU work failed: %s",
                                   strerror(-status));
      }
   }

   return vk_check_printf_status(&dev->vk, &dev->dev.printf);
}

static VkResult
hk_get_timestamp(struct vk_device *device, uint64_t *timestamp)
{
   struct hk_device *dev = container_of(device, struct hk_device, vk);
   *timestamp = agx_get_gpu_timestamp(&dev->dev);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateDevice(VkPhysicalDevice physicalDevice,
                const VkDeviceCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);
   VkResult result = VK_ERROR_OUT_OF_HOST_MEMORY;
   struct hk_device *dev;
   struct hk_instance *instance = (struct hk_instance *)pdev->vk.instance;

   dev = vk_zalloc2(&instance->vk.alloc, pAllocator, sizeof(*dev), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!dev)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_device_dispatch_table dispatch_table;

   /* For secondary command buffer support, overwrite any command entrypoints
    * in the main device-level dispatch table with
    * vk_cmd_enqueue_unless_primary_Cmd*.
    */
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &vk_cmd_enqueue_unless_primary_device_entrypoints, true);

   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &hk_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &wsi_device_entrypoints, false);

   /* Populate primary cmd_dispatch table */
   vk_device_dispatch_table_from_entrypoints(&dev->cmd_dispatch,
                                             &hk_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(&dev->cmd_dispatch,
                                             &wsi_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(
      &dev->cmd_dispatch, &vk_common_device_entrypoints, false);

   result = vk_device_init(&dev->vk, &pdev->vk, &dispatch_table, pCreateInfo,
                           pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.command_dispatch_table = &dev->cmd_dispatch;
   hk_cpu_timing_install(&dev->vk.dispatch_table);

   drmDevicePtr drm_device = NULL;
   int ret = drmGetDeviceFromDevId(pdev->render_dev, 0, &drm_device);
   if (ret != 0) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to get DRM device: %m");
      goto fail_init;
   }

   const char *path = drm_device->nodes[DRM_NODE_RENDER];
   dev->dev.fd = open(path, O_RDWR | O_CLOEXEC);
   if (dev->dev.fd < 0) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                         "failed to open device %s", path);
      drmFreeDevice(&drm_device);
      goto fail_init;
   }

   dev->perftest = debug_get_flags_option("HK_PERFTEST", hk_perf_options, 0);

   if (HK_PERF(dev, NOROBUST)) {
      dev->vk.enabled_features.robustBufferAccess = false;
      dev->vk.enabled_features.robustBufferAccess2 = false;
      dev->vk.enabled_features.robustImageAccess = false;
      dev->vk.enabled_features.robustImageAccess2 = false;
      dev->vk.enabled_features.pipelineRobustness = false;
   }

   /* Reserve the capture-replay VA ranges only for devices that capture or
    * replay; other devices keep their heaps whole. */
   dev->dev.capture_replay =
      dev->vk.enabled_features.bufferDeviceAddressCaptureReplay ||
      dev->vk.enabled_features.bufferDeviceAddressCaptureReplayEXT ||
      dev->vk.enabled_features.descriptorBufferCaptureReplay;

   bool succ = agx_open_device(NULL, &dev->dev);
   drmFreeDevice(&drm_device);
   if (!succ) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to get DRM device: %m");
      goto fail_fd;
   }

   hk_device_init_usc_heap(dev);

   agx_apple9_initialize_entries(&dev->dev);

   vk_device_set_drm_fd(&dev->vk, dev->dev.fd);
   dev->vk.command_buffer_ops = &hk_cmd_buffer_ops;
   dev->vk.check_status = hk_check_status;
   dev->vk.get_timestamp = hk_get_timestamp;

   /* This holds for current platforms. We do not currently implement
    * timestamp scaling, this would require changes in the query copy kernel
    * as well. Calibrated timestamps depends on this.
    */
   assert(dev->dev.user_timestamp_to_ns.num ==
             dev->dev.user_timestamp_to_ns.den &&
          "user timestamps are in ns");

   dev->apple9_fetch_sampler =
      agx_bo_create(&dev->dev, 64 + AGX_APPLE9_SAMPLER_TABLE_STRIDE, 0,
                    AGX_BO_LOW_VA, "Apple9 immutable samplers");
   if (!dev->apple9_fetch_sampler) {
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      goto fail_samplers;
   }
   uint8_t *samplers = agx_bo_map(dev->apple9_fetch_sampler);
   if (!samplers) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_samplers;
   }
   memset(samplers, 0, 64 + AGX_APPLE9_SAMPLER_TABLE_STRIDE);
   agx_apple9_pack_fetch_sampler(samplers);
   agx_apple9_pack_reload_sampler(samplers + 64);
   dev->apple9_reload_sampler = dev->apple9_fetch_sampler->va->addr + 64;

   dev->apple9_compute_sysvals =
      agx_bo_create(&dev->dev, AGX_APPLE9_RUNTIME_SYSVAL_SIZE, 0, 0,
                    "Apple9 compute sysvals");
   if (!dev->apple9_compute_sysvals) {
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      goto fail_samplers;
   }
   void *sysvals_map = agx_bo_map(dev->apple9_compute_sysvals);
   if (!sysvals_map) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_samplers;
   }
   hk_apple9_compute_sysvals(dev, sysvals_map);

   result = hk_g17g_pbe_init(dev);
   if (result != VK_SUCCESS)
      goto fail_samplers;

   result = hk_upload_rodata(dev);
   if (result != VK_SUCCESS)
      goto fail_samplers;

   /* XXX: error handling, and should this even go on the device? */
   agx_libagx_init(&dev->precomp, &dev->dev);
   if (!dev->precomp.mem_ctx) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_rodata;
   }

   result = hk_init_internal_shaders(&dev->kernels);
   if (result != VK_SUCCESS)
      goto fail_precomp;

   for (unsigned i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      for (unsigned q = 0; q < pCreateInfo->pQueueCreateInfos[i].queueCount;
           q++) {
         result = hk_queue_init(dev, &pCreateInfo->pQueueCreateInfos[i], q);
         if (result != VK_SUCCESS)
            goto fail_queues;
      }
   }

   if (hk_apple9_native_mesh_available(pdev) !=
       hk_apple9_native_mesh_available_device(dev)) {
      /* A logical device whose native-mesh policy disagrees with the physical
       * device must not pollute or read the shared physical disk cache, while
       * preserving public VK_EXT_shader_object binary compatibility. */
      dev->vk.disable_internal_cache = true;
   }

   struct vk_pipeline_cache_create_info cache_info = {
      .weak_ref = true,
      .skip_disk_cache = dev->vk.disable_internal_cache,
   };
   dev->vk.mem_cache = vk_pipeline_cache_create(&dev->vk, &cache_info, NULL);
   if (dev->vk.mem_cache == NULL) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_queues;
   }

   simple_mtx_init(&dev->heap_lock, mtx_plain);
   simple_mtx_init(&dev->apple9_bodies.lock, mtx_plain);
   list_inithead(&dev->apple9_bodies.slabs);
   dev->dev.apple9_pin_entry = hk_apple9_pin_entry;
   simple_mtx_init(&dev->apple9_tile_helpers.lock, mtx_plain);
   simple_mtx_init(&dev->sparse_buffers.lock, mtx_plain);
   list_inithead(&dev->sparse_buffers.list);
   hk_apple9_shader_caches_init(dev);
   simple_mtx_init(&dev->va_alias_lock, mtx_plain);
   dev->va_alias_bos = _mesa_hash_table_u64_create(NULL);
   if (!dev->va_alias_bos) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_mem_cache;
   }
   result = hk_device_init_meta(dev);
   if (result != VK_SUCCESS)
      goto fail_mem_cache;

   result = hk_device_init_rt(dev);
   if (result != VK_SUCCESS)
      goto fail_meta;

   /* Precompile empty fragment shaders for API-level null fragment shaders. */
   result = hk_apple9_create_null_fs(dev, pAllocator, true, &dev->null_fs);
   if (result != VK_SUCCESS)
      goto fail_meta;
   result = hk_apple9_create_null_fs(dev, pAllocator, false,
                                     &dev->null_fs_trivial);
   if (result != VK_SUCCESS)
      goto fail_null_fs;

   *pDevice = hk_device_to_handle(dev);

   simple_mtx_init(&dev->events.lock, mtx_plain);
   list_inithead(&dev->events.available);

   return VK_SUCCESS;

fail_null_fs:
   hk_api_shader_destroy(&dev->vk, &dev->null_fs->vk, pAllocator);
fail_meta:
   hk_device_finish_meta(dev);
fail_mem_cache:
   vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);
   hk_cmd_bo_cache_finish(dev);
   hk_apple9_shader_caches_finish(dev);
   hk_apple9_tile_helpers_finish(dev);
   hk_apple9_bodies_finish(dev);
   assert(list_is_empty(&dev->apple9_bodies.slabs));
   hk_apple9_shader_caches_destroy_locks(dev);
   simple_mtx_destroy(&dev->apple9_bodies.lock);
   simple_mtx_destroy(&dev->apple9_tile_helpers.lock);
   simple_mtx_destroy(&dev->sparse_buffers.lock);
   if (dev->va_alias_bos)
      _mesa_hash_table_u64_destroy(dev->va_alias_bos);
   simple_mtx_destroy(&dev->va_alias_lock);
fail_queues:
   vk_foreach_queue_safe(iter, &dev->vk) {
      struct hk_queue *queue = container_of(iter, struct hk_queue, vk);
      hk_queue_finish(dev, queue);
   }
   hk_destroy_internal_shaders(dev, &dev->kernels);
fail_precomp:
   agx_libagx_cleanup(&dev->precomp);
fail_rodata:
   agx_bo_unreference(&dev->dev, dev->rodata.bo);
fail_samplers:
   hk_g17g_pbe_finish(dev);
   if (dev->apple9_fetch_sampler)
      agx_bo_unreference(&dev->dev, dev->apple9_fetch_sampler);
   if (dev->apple9_compute_sysvals)
      agx_bo_unreference(&dev->dev, dev->apple9_compute_sysvals);
   hk_device_finish_usc_heap(dev);
   agx_close_device(&dev->dev);
fail_fd:
   close(dev->dev.fd);
fail_init:
   vk_device_finish(&dev->vk);
fail_alloc:
   vk_free(&dev->vk.alloc, dev);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, _device);

   if (!dev)
      return;

   hk_device_finish_rt(dev);
   hk_device_finish_meta(dev);
   hk_apple9_shader_caches_finish(dev);
   hk_apple9_tile_helpers_finish(dev);
   hk_apple9_bodies_finish(dev);
   hk_destroy_internal_shaders(dev, &dev->kernels);

   vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);

   vk_foreach_queue_safe(iter, &dev->vk) {
      struct hk_queue *queue = container_of(iter, struct hk_queue, vk);
      hk_queue_finish(dev, queue);
   }

   vk_device_finish(&dev->vk);

   assert(list_is_empty(&dev->events.available));
   simple_mtx_destroy(&dev->events.lock);

   if (dev->null_fs) {
      hk_api_shader_destroy(&dev->vk, &dev->null_fs->vk, pAllocator);
   }
   if (dev->null_fs_trivial)
      hk_api_shader_destroy(&dev->vk, &dev->null_fs_trivial->vk, pAllocator);
   hk_apple9_shader_caches_destroy_locks(dev);
   assert(list_is_empty(&dev->apple9_bodies.slabs));
   simple_mtx_destroy(&dev->apple9_bodies.lock);
   simple_mtx_destroy(&dev->apple9_tile_helpers.lock);
   simple_mtx_destroy(&dev->sparse_buffers.lock);

   hk_g17g_pbe_finish(dev);
   if (dev->apple9_fetch_sampler)
      agx_bo_unreference(&dev->dev, dev->apple9_fetch_sampler);
   if (dev->apple9_compute_sysvals)
      agx_bo_unreference(&dev->dev, dev->apple9_compute_sysvals);
   hk_cmd_bo_cache_finish(dev);
   agx_bo_unreference(&dev->dev, dev->rodata.bo);
   if (dev->heap_va) {
      if (dev->heap_overflows) {
         mesa_logw("hk: geometry heap overflowed %u times, up to %" PRIu64
                   " MiB", dev->heap_overflows, dev->heap_reported_B >> 20);
      }
      agx_va_free(&dev->dev, dev->heap_va, true);
   }
   agx_bo_unreference(&dev->dev, dev->heap);
   simple_mtx_destroy(&dev->heap_lock);
   if (dev->va_alias_bos)
      _mesa_hash_table_u64_destroy(dev->va_alias_bos);
   simple_mtx_destroy(&dev->va_alias_lock);
   agx_bo_unreference(&dev->dev, dev->mesh_heap);
   agx_libagx_cleanup(&dev->precomp);
   hk_device_finish_usc_heap(dev);
   agx_close_device(&dev->dev);
   vk_free(&dev->vk.alloc, dev);
}

/* HK_TIMELINE_FILE: present records (flag 100 is the presentation API scope;
 * f is the dynamic present mode, or UINT32_MAX when not given). */
VKAPI_ATTR VkResult VKAPI_CALL
hk_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *info)
{
   const VkSwapchainPresentModeInfoKHR *mode_info =
      vk_find_struct_const(info->pNext, SWAPCHAIN_PRESENT_MODE_INFO_KHR);
   uint64_t mode = UINT32_MAX;
   if (mode_info && info->swapchainCount == 1 && mode_info->swapchainCount == 1)
      mode = mode_info->pPresentModes[0];
   struct agx_timeline_scope trace = agx_timeline_scope_begin(
      100, (uintptr_t)queue, info->swapchainCount, 0, 0, mode);
   VK_FROM_HANDLE(hk_queue, hk_q, queue);
   struct hk_queue *prev_wsi_queue = hk_queue_wsi_present_begin(hk_q);
   VkResult result = wsi_QueuePresentKHR(queue, info);
   hk_queue_wsi_present_end(prev_wsi_queue);
   if (vk_device_is_lost(hk_q->vk.base.device))
      result = VK_ERROR_DEVICE_LOST;
   agx_timeline_scope_end(&trace, result);
   if (result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR)
      agx_timeline_presented();
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                        const VkGraphicsPipelineCreateInfo *infos,
                        const VkAllocationCallbacks *alloc, VkPipeline *pipelines)
{
   struct agx_timeline_scope trace = agx_timeline_scope_begin(
      101, (uintptr_t)device, count, 0, 0, 0);
   VkResult result = vk_common_CreateGraphicsPipelines(device, cache, count,
                                                   infos, alloc, pipelines);
   agx_timeline_scope_end(&trace, result);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                        const VkComputePipelineCreateInfo *infos,
                        const VkAllocationCallbacks *alloc, VkPipeline *pipelines)
{
   struct agx_timeline_scope trace = agx_timeline_scope_begin(
      102, (uintptr_t)device, count, 0, 0, 0);
   VkResult result = vk_common_CreateComputePipelines(device, cache, count,
                                                   infos, alloc, pipelines);
   agx_timeline_scope_end(&trace, result);
   return result;
}
