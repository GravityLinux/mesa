/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "gravity/debug.h"
#include "hk_cmd_buffer.h"
#include <inttypes.h>
#include "util/simple_mtx.h"
#include "gravity/lib/agx_apple9.h"

#include "agx_abi.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "agx_tilebuffer.h"
#include "hk_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_feedback.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

#include "libagx_dgc.h"
#include "shader_enums.h"
#include "vk_pipeline_layout.h"
#include "vk_synchronization.h"

#include "util/list.h"
#include "util/hash_table.h"
#include "util/u_debug.h"
#include "util/ralloc.h"
#include "util/macros.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

static void
hk_descriptor_state_fini(struct hk_cmd_buffer *cmd,
                         struct hk_descriptor_state *desc)
{
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);

   for (unsigned i = 0; i < HK_MAX_SETS; i++) {
      vk_free(&pool->vk.alloc, desc->push[i]);
      desc->push[i] = NULL;
   }
}

static void
hk_fini_cmd_buffer_storage(struct hk_cmd_buffer *cmd)
{
   struct util_dynarray *arrays[] = {
      &cmd->large_bos, &cmd->query_adds,
      &cmd->query_writes, &cmd->occlusion_accum, &cmd->sync_events,
      &cmd->sync_remap, &cmd->sync_first_event, &cmd->empty_barriers,
      &cmd->deferred_rt_barriers, &cmd->pending_meta_inits,
      &cmd->pending_clears, &cmd->feedback_raw, &cmd->cdm_narrow_barriers,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(arrays); ++i)
      util_dynarray_fini(arrays[i]);
   for (unsigned i = 0; i < HK_TESS_BATCH_LANES; ++i)
      util_dynarray_fini(&cmd->tess_batch.lane[i]);
   util_dynarray_fini(&cmd->tess_batch.fold);
   _mesa_set_destroy(cmd->apple9_pinned, NULL);
   cmd->apple9_pinned = NULL;
   free(cmd->merge_empty_render);
   cmd->merge_empty_render = NULL;
}

/* Called only after reset, or when trimming an already initial buffer. GPU
 * storage has been released; discard CPU high-water marks on explicit trim. */
void
hk_trim_cmd_buffer(struct hk_cmd_buffer *cmd)
{
   assert(cmd->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   hk_fini_cmd_buffer_storage(cmd);
}

static void
hk_free_resettable_cmd_buffer(struct hk_cmd_buffer *cmd, bool release)
{
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);
   struct hk_device *dev = hk_cmd_pool_device(pool);

   for (unsigned i = 0; i < HK_UPLOAD_LAST_COUNT; ++i)
      cmd->upload_last[i].gpu = 0;
   cmd->apple9_prev_cs = NULL;
   cmd->apple9_draw_state.valid = false;
   cmd->apple9_linked_id[0] = cmd->apple9_linked_id[1] = 0;
   cmd->apple9_null_fs_vertex_id = 0;
   hk_descriptor_state_fini(cmd, &cmd->state.gfx.descriptors);
   hk_descriptor_state_fini(cmd, &cmd->state.cs.descriptors);

   for (unsigned i = 0; i < HK_CMD_POOL_COUNT; ++i)
      hk_cmd_pool_free_bo_list(pool, i, &cmd->uploader[i].bos, release);

   list_for_each_entry_safe(struct hk_cs, it, &cmd->control_streams, node) {
      list_del(&it->node);
      hk_cs_destroy(it);
   }

   util_dynarray_foreach(&cmd->large_bos, struct agx_bo *, bo) {
      agx_bo_unreference(&dev->dev, *bo);
   }

   hk_apple9_unpin_entries(cmd);

   util_dynarray_clear(&cmd->large_bos);
   util_dynarray_clear(&cmd->query_adds);
   util_dynarray_clear(&cmd->query_writes);
   util_dynarray_clear(&cmd->occlusion_accum);
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->empty_barriers);
   util_dynarray_clear(&cmd->deferred_rt_barriers);
   util_dynarray_clear(&cmd->pending_meta_inits);
   util_dynarray_clear(&cmd->pending_clears);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   util_dynarray_clear(&cmd->feedback_raw);
   util_dynarray_clear(&cmd->cdm_narrow_barriers);
   if (release)
      hk_trim_cmd_buffer(cmd);
}

void
hk_apple9_unpin_entries(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (cmd->apple9_pinned) {
      simple_mtx_lock(&dev->dev.apple9_entry_lock);
      set_foreach(cmd->apple9_pinned, entry) {
         struct agx_shader_body *body = (void *)entry->key;
         assert(body->entry_pins > 0);
         body->entry_pins--;
      }
      simple_mtx_unlock(&dev->dev.apple9_entry_lock);
      set_foreach(cmd->apple9_pinned, entry)
         agx_shader_body_unreference(&dev->dev, (void *)entry->key);
      _mesa_set_clear(cmd->apple9_pinned, NULL);
   }
   cmd->apple9_last_pin[0] = cmd->apple9_last_pin[1] = NULL;
}

/* agx_device::apple9_pin_entry. Every Apple9 entry is requested while
 * recording a command buffer, which passes itself as the allocator. */
bool
hk_apple9_pin_entry(void *allocator, struct agx_shader_body *body)
{
   struct hk_cmd_buffer *cmd = allocator;
   if (cmd->apple9_last_pin[0] == body || cmd->apple9_last_pin[1] == body)
      return true;

   if (!cmd->apple9_pinned) {
      cmd->apple9_pinned = _mesa_pointer_set_create(NULL);
      if (!cmd->apple9_pinned)
         return false;
   }
   bool found;
   if (!_mesa_set_search_or_add(cmd->apple9_pinned, body, &found))
      return false;
   if (!found) {
      agx_shader_body_reference(body);
      body->entry_pins++;
   }
   cmd->apple9_last_pin[1] = cmd->apple9_last_pin[0];
   cmd->apple9_last_pin[0] = body;
   return true;
}

static void
hk_destroy_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer)
{
   struct hk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct hk_cmd_buffer, vk);
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);

   hk_free_resettable_cmd_buffer(cmd, false);
   hk_fini_cmd_buffer_storage(cmd);
   vk_command_buffer_finish(&cmd->vk);
   vk_free(&pool->vk.alloc, cmd);
}

static VkResult
hk_create_cmd_buffer(struct vk_command_pool *vk_pool,
                     VkCommandBufferLevel level,
                     struct vk_command_buffer **cmd_buffer_out)
{
   struct hk_cmd_pool *pool = container_of(vk_pool, struct hk_cmd_pool, vk);
   struct hk_device *dev = hk_cmd_pool_device(pool);
   struct hk_cmd_buffer *cmd;
   VkResult result;

   cmd = vk_zalloc(&pool->vk.alloc, sizeof(*cmd), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (cmd == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = vk_command_buffer_init_with_params(&cmd->vk,
                                               &(struct vk_command_buffer_init_params) {
                                                  .pool = &pool->vk,
                                                  .ops = &hk_cmd_buffer_ops,
                                                  .level = level,
                                                  .needs_cmd_queue = level == VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                               });
   if (result != VK_SUCCESS) {
      vk_free(&pool->vk.alloc, cmd);
      return result;
   }

   cmd->large_bos = UTIL_DYNARRAY_INIT;
   cmd->query_adds = UTIL_DYNARRAY_INIT;
   cmd->query_writes = UTIL_DYNARRAY_INIT;
   cmd->occlusion_accum = UTIL_DYNARRAY_INIT;
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->empty_barriers = UTIL_DYNARRAY_INIT;
   cmd->deferred_rt_barriers = UTIL_DYNARRAY_INIT;
   cmd->pending_meta_inits = UTIL_DYNARRAY_INIT;
   cmd->pending_clears = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   cmd->feedback_raw = UTIL_DYNARRAY_INIT;
   cmd->cdm_narrow_barriers = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < HK_TESS_BATCH_LANES; ++i)
      cmd->tess_batch.lane[i] = UTIL_DYNARRAY_INIT;
   cmd->tess_batch.fold = UTIL_DYNARRAY_INIT;

   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;

   for (unsigned i = 0; i < HK_CMD_POOL_COUNT; ++i)
      list_inithead(&cmd->uploader[i].bos);
   list_inithead(&cmd->control_streams);

   *cmd_buffer_out = &cmd->vk;

   return VK_SUCCESS;
}

static void
hk_reset_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer,
                    VkCommandBufferResetFlags flags)
{
   struct hk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct hk_cmd_buffer, vk);

   vk_command_buffer_reset(&cmd->vk);
   hk_free_resettable_cmd_buffer(
      cmd, flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT);

   for (unsigned i = 0; i < HK_CMD_POOL_COUNT; ++i) {
      memset(cmd->uploader[i].chunks, 0, sizeof(cmd->uploader[i].chunks));
   }

   cmd->current_cs.gfx = NULL;
   cmd->end_hint = HK_CS_END_UNKNOWN;
   cmd->simultaneous_use = false;
   cmd->submit_count = 0;
   cmd->merge_cs = NULL;
   cmd->merge_pre_cs = NULL;
   cmd->merge_reach = 0;
   cmd->merge_move_stage = 0;
   cmd->current_cs.cs = NULL;
   cmd->current_cs.post_gfx = NULL;
   cmd->current_cs.pre_gfx = NULL;

   for (unsigned i = 0; i < HK_TESS_BATCH_LANES; ++i)
      util_dynarray_clear(&cmd->tess_batch.lane[i]);
   util_dynarray_clear(&cmd->tess_batch.fold);
   util_dynarray_clear(&cmd->cdm_narrow_barriers);
   cmd->cdm_narrow_upgraded = 0;
   cmd->tess_batch.capture = NULL;
   cmd->tess_batch.draws = 0;

   assert(!cmd->in_meta);
   cmd->geom_index_buffer = 0;
   cmd->geom_index_count = 0;
   cmd->geom_instance_count = 0;
   cmd->uses_heap = false;
   cmd->heap_renders = 0;
   cmd->heap_min_B = 0;
   cmd->uses_mesh_heap = false;
   cmd->sync_fallback = false;
   cmd->render_host_flush_required = false;
   cmd->sync_next_group = 0;
   cmd->sync_scope = 0;
   cmd->sync_render_stages = 0;
   cmd->sync_render_continuation = false;
   cmd->api_dispatch = false;
   memset(&cmd->feedback_stats, 0, sizeof(cmd->feedback_stats));
   cmd->rendering = false;

   memset(&cmd->state, 0, sizeof(cmd->state));
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_ResetCommandBuffer(VkCommandBuffer commandBuffer,
                       VkCommandBufferResetFlags flags)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (cmd->vk.state != MESA_VK_COMMAND_BUFFER_STATE_INITIAL)
      hk_reset_cmd_buffer(&cmd->vk, flags);
   else if (flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT)
      hk_trim_cmd_buffer(cmd);

   return VK_SUCCESS;
}

const struct vk_command_buffer_ops hk_cmd_buffer_ops = {
   .create = hk_create_cmd_buffer,
   .reset = hk_reset_cmd_buffer,
   .destroy = hk_destroy_cmd_buffer,
};

static VkResult
hk_cmd_buffer_alloc_bo(struct hk_cmd_buffer *cmd, enum hk_cmd_pool_kind kind,
                       struct hk_cmd_bo **bo_out)
{
   VkResult result = hk_cmd_pool_alloc_bo(hk_cmd_buffer_pool(cmd), kind, bo_out);
   if (result != VK_SUCCESS)
      return result;

   list_addtail(&(*bo_out)->link, &cmd->uploader[kind].bos);

   return VK_SUCCESS;
}

struct agx_ptr
hk_pool_alloc_tail(struct hk_cmd_buffer *cmd, uint32_t size,
                   uint32_t alignment, enum hk_cmd_pool_kind kind,
                   uint32_t tail)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_uploader *uploader = &cmd->uploader[kind];
   assert(tail < HK_CMD_BO_SIZE);
   const uint32_t usable = HK_CMD_BO_SIZE - tail;

   /* Specially handle large allocations owned by the command buffer, e.g. used
    * for statically allocated vertex output buffers with geometry shaders.
    */
   if (size > usable) {
      struct agx_bo *bo =
         agx_bo_create(&dev->dev, size + tail, alignment,
                       hk_cmd_pool_bo_flags(dev, kind), "Large pool allocation");
      if (!bo) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return (struct agx_ptr){0};
      }

      void *map = agx_bo_map(bo);
      if (!map) {
         agx_bo_unreference(&dev->dev, bo);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return (struct agx_ptr){0};
      }

      struct agx_bo **slot = util_dynarray_grow(&cmd->large_bos, struct agx_bo *, 1);
      if (!slot) {
         agx_bo_unreference(&dev->dev, bo);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return (struct agx_ptr){0};
      }
      *slot = bo;
      return (struct agx_ptr){
         .gpu = bo->va->addr,
         .cpu = map,
      };
   }

   assert(size <= usable);
   assert(alignment > 0);

   struct hk_upload_chunk *chunk =
      hk_upload_find_chunk(uploader->chunks, usable, size, alignment);
   if (chunk) {
      uint32_t offset = align(chunk->offset, alignment);
      chunk->offset = offset + size;

      return (struct agx_ptr){
         .gpu = chunk->base + offset,
         .cpu = chunk->map + offset,
      };
   }

   struct hk_cmd_bo *bo;
   VkResult result = hk_cmd_buffer_alloc_bo(cmd, kind, &bo);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return (struct agx_ptr){0};
   }

   hk_upload_keep_chunk(uploader->chunks, (struct hk_upload_chunk){
      .map = bo->map,
      .base = bo->bo->va->addr,
      .offset = size,
   });

   return (struct agx_ptr){
      .gpu = bo->bo->va->addr,
      .cpu = bo->map,
   };
}

struct agx_ptr
hk_pool_alloc_internal(struct hk_cmd_buffer *cmd, uint32_t size,
                       uint32_t alignment, enum hk_cmd_pool_kind kind)
{
   return hk_pool_alloc_tail(cmd, size, alignment, kind, 0);
}

/* Upload a per-draw table, reusing the previous upload of the same kind when
 * the contents are unchanged. Unlike the content cache this keeps one entry
 * per kind: these tables carry the root address, so they rarely repeat
 * except consecutively, and hashing each into a growing table costs more
 * than it saves. */
uint64_t
hk_pool_upload_last(struct hk_cmd_buffer *cmd, enum hk_upload_last slot,
                    const void *data, uint32_t size, uint32_t alignment)
{
   struct hk_upload_last_entry *last = &cmd->upload_last[slot];
   assert(size <= sizeof(last->data));
   if (last->gpu && last->size == size && !memcmp(last->data, data, size))
      return last->gpu;

   struct agx_ptr ptr = hk_pool_alloc(cmd, size, alignment);
   if (!ptr.cpu)
      return 0;
   memcpy(ptr.cpu, data, size);
   memcpy(last->data, data, size);
   last->size = size;
   last->gpu = ptr.gpu;
   return ptr.gpu;
}

uint64_t
hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data, uint32_t size,
               uint32_t alignment)
{
   if (unlikely(size == 0))
      return 0;

   struct agx_ptr T = hk_pool_alloc(cmd, size, alignment);
   if (unlikely(T.cpu == NULL))
      return 0;

   memcpy(T.cpu, data, size);
   return T.gpu;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                      const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   cmd->simultaneous_use =
      !!(pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);
   cmd->submit_count = 0;

   perf_debug(cmd, "Begin command buffer");
   /* Secondary command buffers only enqueue commands into vk.cmd_queue via
    * vk_cmd_enqueue_unless_primary and replay into the primary command buffer
    * during vkCmdExecuteCommands. Running primary graphics/render setup here
    * would allocate unused streams and, for compressed feedback attachments,
    * dispatch vk_meta_blit_image() through the device dispatch table into
    * vk.cmd_queue, replaying a nested render pass inside the primary subpass.
    */
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY)
      return VK_SUCCESS;

   hk_cmd_buffer_begin_graphics(cmd, pBeginInfo);

   return VK_SUCCESS;
}

void
hk_cmd_record_narrow_cdm_barrier(struct hk_cmd_buffer *cmd, uint32_t *word)
{
   uint32_t **slot = util_dynarray_grow(&cmd->cdm_narrow_barriers, uint32_t *, 1);
   if (!slot) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   *slot = word;
}

void
hk_cmd_upgrade_narrow_cdm_barriers(struct hk_cmd_buffer *cmd,
                                   const struct hk_device *dev)
{
   /* Monotonic upgrade levels derived from a single atomic decision:
    *   0 = 0x60000160 (same-VA compute barrier)
    *   1 = 0x60000170 (G16G fixed-mapping VA-alias drain)
    *   2 = full agx_cdm_barrier (sparse page rebinds, RO shadow, non-G16G) */
   const bool use_0x170 = hk_apple9_va_alias_uses_0x170(dev);
   const uint32_t target_level = use_0x170 ? 1u : 2u;
   if (!cmd->cdm_narrow_barriers.size ||
       __atomic_load_n(&cmd->cdm_narrow_upgraded, __ATOMIC_ACQUIRE) >= target_level)
      return;

   uint32_t alias_barrier = 0x60000170u;
   if (!use_0x170)
      agx_cdm_barrier(&alias_barrier, dev->dev.chip);
   util_dynarray_foreach(&cmd->cdm_narrow_barriers, uint32_t *, word) {
      __atomic_store_n(*word, alias_barrier, __ATOMIC_RELAXED);
   }
   __atomic_store_n(&cmd->cdm_narrow_upgraded, target_level, __ATOMIC_RELEASE);
}

/*
 * Merge adjacent compute control streams. Except for reading timestamps, there
 * is no reason to submit two CDM streams back-to-back in the same command
 * buffer. However, it is challenging to avoid constructing such sequences due
 * to the gymnastics required to reorder compute around graphics. Merging at
 * EndCommandBuffer is cheap O(# of control streams) and lets us get away with
 * the sloppiness.
 */
static void
merge_control_streams(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *last = NULL;

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM && last && last->type == HK_CS_CDM &&
          !last->timestamp.end.handle &&
          last->end_reason != HK_CS_END_PASS_SPLIT &&
          (last->sync_stages == HK_SYNC_QUERY) ==
             (cs->sync_stages == HK_SYNC_QUERY)) {

         hk_cs_merge_cdm(last, cs, hk_cmd_buffer_device(cmd));
         last->sync_stages |= cs->sync_stages;
         if (!last->pass_code && cs->pass_code) {
            last->pass_code = cs->pass_code;
            memcpy(last->pass_grid, cs->pass_grid, sizeof(last->pass_grid));
         }
         last->pass_count += cs->pass_count;
         last->feedback_decompression |= cs->feedback_decompression;
         last->end_reason = cs->end_reason;
         last->meta |= cs->meta;
         *util_dynarray_element(&cmd->sync_remap, uint32_t, cs->sync_id) =
            last->sync_id;
         hk_sync_remap_first_event(cmd->sync_first_event.data, cs->sync_id,
                                   last->sync_id);
         list_del(&cs->node);
         hk_cs_destroy(cs);
      } else {
         last = cs;
      }
   }
}

DEBUG_GET_ONCE_BOOL_OPTION(hk_render_availability, "HK_RENDER_AVAILABILITY", true)

static void
hk_make_render_writes_available(struct hk_cmd_buffer *cmd)
{
   if (!cmd->render_host_flush_required ||
       !debug_get_option_hk_render_availability())
      return;

   /* Render retirement can precede visibility of fragment/transfer stores to
    * the host, including writes recorded in an earlier command buffer in
    * submission order on the same queue. Use the existing query-availability
    * sequence: a full CDM cache flush followed by a real private write. A
    * cache-only stream has no normal compute-completion timestamp. Keep the
    * private write ordered after all preceding work, without changing earlier
    * stream dependencies.
    */
   /* Reserve sync-array capacity upfront (synthetic barrier + marker work
    * event + new CDM stream registration) so host OOM sets the command-buffer
    * error cleanly before mutating control streams.
    */
   if (cmd->sync_events.size > UINT_MAX - 2 * sizeof(struct hk_sync_event) ||
       cmd->sync_remap.size > UINT_MAX - sizeof(uint32_t) ||
       cmd->sync_first_event.size > UINT_MAX - sizeof(uint32_t) ||
       !util_dynarray_ensure_cap(&cmd->sync_events,
                                 cmd->sync_events.size +
                                    2 * sizeof(struct hk_sync_event)) ||
       !util_dynarray_ensure_cap(&cmd->sync_remap,
                                 cmd->sync_remap.size + sizeof(uint32_t)) ||
       !util_dynarray_ensure_cap(&cmd->sync_first_event,
                                 cmd->sync_first_event.size + sizeof(uint32_t))) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   struct agx_ptr marker = hk_pool_alloc(cmd, 4, 4);
   if (!marker.gpu)
      return;

   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;
   hk_queue_write(cmd, marker.gpu, 0, false, true);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   /* Failed meta recording can leave a partial stream. Report the original
    * recording error without trying to finish or merge that stream. */
   if (vk_command_buffer_has_error(&cmd->vk))
      return vk_command_buffer_end(&cmd->vk);

   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      assert(list_is_empty(&cmd->control_streams) &&
             "secondary command buffers only enqueue commands");
      return vk_command_buffer_end(&cmd->vk);
   }


   hk_cmd_render_merge_flush(cmd);
   hk_cmd_flush_all_pending_clears(cmd, 0);
   hk_cmd_flush_all_meta_inits(cmd, 0);
   assert(cmd->current_cs.gfx == NULL && cmd->current_cs.pre_gfx == NULL &&
          "must end rendering before ending the command buffer");

   perf_debug(cmd, "End command buffer");
   hk_flush_query_writes(cmd);
   if (vk_command_buffer_has_error(&cmd->vk))
      return vk_command_buffer_end(&cmd->vk);
   hk_make_render_writes_available(cmd);
   hk_cs_end_hint(cmd, HK_CS_END_CMDBUF);
   hk_cmd_buffer_end_compute(cmd);
   hk_cs_end_hint(cmd, HK_CS_END_CMDBUF);
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
   cmd->end_hint = HK_CS_END_UNKNOWN;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (likely(!(dev->dev.debug & AGX_DBG_NOMERGE))) {
      merge_control_streams(cmd);
   }

   /* We cannot terminate CDM control streams until after merging, since merging
    * needs to append stream links late. Now that we've merged, insert all the
    * missing stream terminates.
    */
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM) {
         cs->current = agx_cdm_terminate(cs->current);
      }
   }

   return vk_command_buffer_end(&cmd->vk);
}

void
hk_cmd_sync_work(struct hk_cmd_buffer *cmd, struct hk_cs *cs, unsigned stages)
{
   if (cs->type == HK_CS_VDM && !cs->sync_stages &&
       cmd->sync_render_continuation) {
      /* Resuming a split render pass loads the preceding stream's attachment
       * stores. This dependency is implicit in Vulkan, including splits caused
       * by changes to state that is immutable within a hardware render. Only
       * the fragment stage loads attachments.
       */
      struct hk_sync_event *cont =
         util_dynarray_grow(&cmd->sync_events, struct hk_sync_event, 1);
      if (!cont) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      *cont = (struct hk_sync_event){
         .stream = HK_SYNC_NONE,
         .src = cmd->sync_render_stages,
         .dst = (stages & HK_SYNC_FRAGMENT) ? HK_SYNC_FRAGMENT : stages,
      };
      cmd->sync_render_continuation = false;
   }
   cs->sync_stages |= stages;

   /* A stream can contain many draws. Coalesce repeated scope declarations
    * until a barrier or another stream intervenes.
    */
   if (cmd->sync_events.size) {
      struct hk_sync_event *last =
         util_dynarray_top_ptr(&cmd->sync_events, struct hk_sync_event);
      if (last->stream == cs->sync_id && last->dst == stages)
         return;
   }

   unsigned event_idx =
      util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event);
   struct hk_sync_event *slot =
      util_dynarray_grow(&cmd->sync_events, struct hk_sync_event, 1);
   if (!slot) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   hk_sync_index_event(cmd->sync_first_event.data, cs->sync_id, event_idx);
   *slot = (struct hk_sync_event){.stream = cs->sync_id, .dst = stages};
}

/* A pre-graphics stream executes before every draw in its render, even when
 * the first draw needing it was recorded later. Put its event at that physical
 * boundary, before the render's first event. Stable stream IDs survive kept
 * barriers and render continuation; saved array offsets do not.
 *
 * Retain full ordering at this boundary. In particular, the shared geometry
 * heap must not be reset or overwritten until earlier renders have consumed
 * it. HK_SYNC_ALL also makes the following render wait for the helper output.
 * Subsequent helper calls belong to this same physical stream and must not add
 * events after their consumer. Other unrepresentable cases retain fallback.
 */
bool
hk_cmd_sync_before_gfx(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_cs *gfx = cmd->current_cs.gfx;
   if (!gfx || !gfx->sync_stages || cmd->merge_pre_cs)
      return false;

   struct util_dynarray *events = &cmd->sync_events;
   unsigned count = util_dynarray_num_elements(events, struct hk_sync_event);
   struct hk_sync_event *ev = events->data;
   uint32_t *first_event = cmd->sync_first_event.data;
   const unsigned pos = first_event[gfx->sync_id];
   if (pos == HK_SYNC_NONE)
      return false;
   assert(pos < count && ev[pos].stream == gfx->sync_id);

   if (!util_dynarray_grow(events, struct hk_sync_event, 1)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }
   ev = events->data;
   memmove(&ev[pos + 1], &ev[pos], (count - pos) * sizeof(*ev));
   ev[pos] = (struct hk_sync_event){
      .stream = cs->sync_id,
      .dst = HK_SYNC_ALL,
   };
   if (cmd->merge_event >= pos)
      cmd->merge_event++;
   /* Every stream whose first event moved shifts by one; the helper's
    * stream starts at the inserted event. */
   first_event = cmd->sync_first_event.data;
   hk_sync_reindex_events(first_event, ev, pos, count + 1);
   hk_sync_index_event(first_event, cs->sync_id, pos);

   cs->sync_stages = HK_SYNC_ALL;
   cs->sync_before_gfx = true;
   return true;
}

/* HK_APPLE9_MERGE_TRACE (diagnostic): counts what ends renders kept open
 * for merging, printed to stderr every 5000 events as MERGE_TRACE lines. */
void
hk_render_merge_trace(const char *why, uint64_t a, uint64_t b)
{
   if (!agx_apple9_debug_enabled(AGX_A9_DBG_MERGE))
      return;
   static simple_mtx_t lock = SIMPLE_MTX_INITIALIZER;
   static struct { const char *why; uint64_t a, b, n; } table[64];
   static unsigned events;
   simple_mtx_lock(&lock);
   unsigned i = 0;
   while (i < ARRAY_SIZE(table) && table[i].why &&
          (table[i].why != why || table[i].a != a || table[i].b != b))
      ++i;
   if (i < ARRAY_SIZE(table)) {
      table[i].why = why;
      table[i].a = a;
      table[i].b = b;
      ++table[i].n;
   }
   if (++events % 5000 == 0) {
      for (unsigned j = 0; j < ARRAY_SIZE(table) && table[j].why; ++j)
         fprintf(stderr, "MERGE_TRACE events=%u why=%s a=0x%" PRIx64 " b=0x%" PRIx64 " n=%" PRIu64 "\n",
                 events, table[j].why, table[j].a, table[j].b, table[j].n);
   }
   simple_mtx_unlock(&lock);
}

void
hk_cmd_render_merge_flush_why(struct hk_cmd_buffer *cmd, const char *why)
{
   if (!cmd->merge_cs)
      return;
   if (why)
      hk_render_merge_trace(why, 0, 0);

   assert(cmd->current_cs.gfx == cmd->merge_cs);
   hk_cs_end_hint(cmd, HK_CS_END_RENDER_PASS);
   hk_cmd_buffer_end_graphics(cmd);
   assert(!cmd->merge_cs);
}

/* Whether a barrier's destination scope includes input attachment reads,
 * which hk lowers to image reads: they never see tile contents.
 */
static bool
hk_reads_input_attachments(VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access)
{
   return vk_filter_dst_access_flags2(dst, dst_access) &
          VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;
}

/* Whether a barrier between two render passes only orders attachment access,
 * which a single hardware render already orders in each tile.
 */
static bool
hk_render_merge_barrier(VkPipelineStageFlags2 src, VkPipelineStageFlags2 dst,
                        VkAccessFlags2 src_access, VkAccessFlags2 dst_access)
{
   const VkPipelineStageFlags2 attachment =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
   const VkAccessFlags2 attachment_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

   if (!src || !dst || (src & ~attachment) ||
       (dst & ~(attachment | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT)))
      return false;

   return !(src_access & ~attachment_access) &&
          !(dst_access & ~attachment_access);
}

/* Place the sync events recorded from index first onwards ahead of the open
 * render's events, after earlier ones placed there. */
static void
hk_render_merge_place_events(struct hk_cmd_buffer *cmd, unsigned first)
{
   unsigned count =
      util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event);
   unsigned n = count - first;
   if (!n || first == cmd->merge_event)
      goto done;
   struct hk_sync_event *events = cmd->sync_events.data;
   struct hk_sync_event moved[8];
   assert(n <= ARRAY_SIZE(moved));
   memcpy(moved, &events[first], n * sizeof(*events));
   memmove(&events[cmd->merge_event + n], &events[cmd->merge_event],
           (first - cmd->merge_event) * sizeof(*events));
   memcpy(&events[cmd->merge_event], moved, n * sizeof(*events));
   hk_sync_reindex_events(cmd->sync_first_event.data, events, cmd->merge_event,
                          count);
done:
   cmd->merge_event += n;
}

/* The compute stream for work moved ahead of the open render. */
struct hk_cs *
hk_render_merge_pre_cs(struct hk_cmd_buffer *cmd, unsigned stages)
{
   unsigned first =
      util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event);
   bool created = !cmd->merge_pre_cs;
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->merge_pre_cs, true, stages);
   if (created && cs) {
      perf_debug(cmd, "Moving compute ahead of the open render");
      hk_render_merge_trace("moved ahead", cmd->merge_move_stage, cmd->merge_reach);
   }
   hk_render_merge_place_events(cmd, first);
   return cs;
}

/* Pipeline stages in a barrier scope, with the shorthand stages expanded:
 * TOP_OF_PIPE as a source and BOTTOM_OF_PIPE as a destination name none;
 * BOTTOM_OF_PIPE as a source and TOP_OF_PIPE as a destination mean all. */
static VkPipelineStageFlags2
hk_merge_expand_stages(VkPipelineStageFlags2 stages, bool source)
{
   const VkPipelineStageFlags2 all = ~(VkPipelineStageFlags2)0;
   if (stages & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                 (source ? VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT
                         : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)))
      return all;
   if (stages & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT)
      stages |= hk_merge_graphics_stages();
   if (stages & VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)
      stages |= VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT |
                VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT;
   return stages & ~(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                     VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
}

static bool
hk_image_overlaps(const struct hk_image *a, const struct hk_image *b)
{
   for (unsigned p = 0; p < a->plane_count; ++p) {
      for (unsigned q = 0; q < b->plane_count; ++q) {
         uint64_t a0 = a->planes[p].addr, a1 = a0 + a->planes[p].layout.size_B;
         uint64_t b0 = b->planes[q].addr, b1 = b0 + b->planes[q].layout.size_B;
         if (a0 < b1 && b0 < a1)
            return true;
      }
   }
   return false;
}

/* Whether the image barrier being recorded may leave the open render R open.
 * Its image is none of R's attachments nor shares memory with them, and R's
 * stream has not written memory from a shader, so every write to the image
 * precedes R in recording order: placing the barrier ahead of R orders those
 * writes before R, and reads after the barrier in R see them. Later draws in R
 * that write memory end it first (hk_apple9_prepare_draw). A barrier from R's
 * shader stages also orders R's reads before later writes, so it ends R
 * instead. */
static bool
hk_render_merge_image_barrier(struct hk_cmd_buffer *cmd, VkPipelineStageFlags2 src,
                              VkPipelineStageFlags2 dst,
                              VkAccessFlags2 dst_access)
{
   const struct hk_image *image = cmd->barrier_image;
   if (!image || cmd->barrier_qfot || cmd->in_meta ||
       cmd->merge_cs->merge_writes || image->planes[0].sparse_map)
      return false;
   const VkPipelineStageFlags2 xsrc = hk_merge_expand_stages(src, true);
   const VkPipelineStageFlags2 xdst = hk_merge_expand_stages(dst, false);
   /* Read-only depth/stencil is immutable for this render, whether it is
    * read through tests or texture instructions. Its final stores are omitted
    * on G16. Keep both directions of a read-only test/texture transition ahead
    * of the render, but never move writes, other stages, aliases or a writable
    * aspect of the same image. Later shader writes end a hoisted render.
    */
   const VkPipelineStageFlags2 ds_read_stages =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   const VkAccessFlags2 ds_read_access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   bool read_only_ds = false;
   for (unsigned i = 0; i < 2; ++i) {
      if (cmd->merge_key.image[HK_MAX_RTS + i] == &image->vk) {
         if (!(cmd->merge_key.ds_read_only & BITFIELD_BIT(i)))
            return false;
         read_only_ds = true;
      }
   }
   if (read_only_ds && src && !(src & ~ds_read_stages) &&
       xdst && !(xdst & ~ds_read_stages) && dst_access &&
       !(dst_access & ~ds_read_access) &&
       !(cmd->merge_feedback && (src & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT)))
      return true;

   /* The barrier's execution scope covers all earlier work in its source
    * stages, not only accesses to its image. When the render's attachments
    * are in layouts that allow shader access, its passes may have read them
    * as textures; a source in shader stages may order those reads before a
    * later pass's attachment writes, which other tiles of the merged render
    * could perform first. */
   const VkPipelineStageFlags2 attachment_output =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   if (cmd->merge_feedback && (src & ~attachment_output))
      return false;
   /* A source in the render's shader stages covers its own texture reads,
    * which may include the image: a later write to it must wait for the
    * render (write-after-read), and a barrier ahead of the render orders
    * nothing of it. Piglit arb_copy_image-formats --samples=4 re-uploads a
    * texture its previous upload draw sampled. A finer check could keep R
    * open when R does not sample the image, should this show in a profile. */
   const VkPipelineStageFlags2 shaders =
      hk_merge_graphics_stages() &
      ~(attachment_output | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
        VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
        VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
        VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
        VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT);
   if (xsrc & shaders)
      return false;
   /* Attachment-output and test source scopes logically include earlier
    * graphics shader stages under Vulkan execution-dependency rules. When
    * the source scope intersects merge_reach, hoisting is safe only for
    * read-only graphics shader destinations (never clears, transfers, compute,
    * or writes), and the render preserves the trailing dependency on close. */
   const VkAccessFlags2 shader_read_access =
      VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_UNIFORM_READ_BIT;
   if ((xsrc & cmd->merge_reach) &&
       (!xdst || (xdst & ~shaders) || !dst_access ||
        (dst_access & ~shader_read_access)))
      return false;
   for (unsigned i = 0; i < HK_MAX_RTS + 2; ++i) {
      const struct vk_image *target = cmd->merge_key.image[i];
      if (!target)
         continue;
      const struct hk_image *t = container_of(target, struct hk_image, vk);
      if (t == image || t->planes[0].sparse_map || hk_image_overlaps(t, image))
         return false;
   }
   return true;
}

void
hk_cmd_sync_barrier_group(struct hk_cmd_buffer *cmd,
                          VkPipelineStageFlags2 src, VkPipelineStageFlags2 dst,
                          VkAccessFlags2 src_access, VkAccessFlags2 dst_access,
                          uint32_t group)
{
   /* Fences order completion, but a HOST_READ memory dependency must also
    * make render stores visible to the CPU. Ending VDM alone does not flush
    * those stores on Apple9. Coalesce that availability work at command end;
    * ordinary render/present command buffers need no extra dispatch.
    */
   if ((dst & VK_PIPELINE_STAGE_2_HOST_BIT) &&
       (vk_filter_dst_access_flags2(dst, dst_access) & VK_ACCESS_2_HOST_READ_BIT) &&
       (hk_sync_stage_mask(src, true) & (HK_SYNC_GRAPHICS | HK_SYNC_TRANSFER)) &&
       (vk_filter_src_access_flags2(src, src_access) & ~VK_ACCESS_2_HOST_WRITE_BIT))
      cmd->render_host_flush_required = true;

   /* No synchronization may come between a suspended render pass and the
    * one resuming it; if any does, end the render as before. */
   if (cmd->merge_cs && cmd->merge_suspended)
      hk_cmd_render_merge_flush(cmd);
   if (cmd->merge_cs) {
      const VkPipelineStageFlags2 xsrc = hk_merge_expand_stages(src, true);
      const VkPipelineStageFlags2 xdst = hk_merge_expand_stages(dst, false);
      bool image_barrier = false, unrelated = false;
      /* Input attachments are not read from the tilebuffer: hk lowers them
       * to image reads. They need the preceding render's stored image, not
       * an in-tile order, for colour as well as depth/stencil.
       */
      bool input_read = hk_reads_input_attachments(dst, dst_access);
      if (!input_read && ((!cmd->in_meta &&
           hk_render_merge_barrier(src, dst, src_access, dst_access)) ||
          (image_barrier = hk_render_merge_image_barrier(cmd, src, dst, dst_access)) ||
          (unrelated = !cmd->in_meta && !(xsrc & cmd->merge_reach)))) {
         cmd->merge_cs->merge_hoisted |= image_barrier;
         if (!image_barrier && !unrelated) {
            assert(hk_sync_stage_mask(src, true) ==
                   hk_sync_stage_mask(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, true));
            assert(hk_sync_stage_mask(dst, false) == HK_SYNC_FRAGMENT);
            cmd->merge_cs->merge_attachment_barrier = true;
            cmd->merge_cs->merge_attachment_non_att |=
               !!(dst & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
         }
         if (image_barrier) {
            perf_debug(cmd, "Hoisting an image barrier ahead of the open render");
            if (xsrc & cmd->merge_reach)
               cmd->merge_cs->merge_hoisted_dst |= hk_sync_stage_mask(dst, false);
         }
         /* Whenever a kept barrier's source scope intersects merge_reach,
          * propagate its destination scope so subsequent commands/barriers
          * that depend on it cannot move ahead of the open render. */
         if (!unrelated && (!image_barrier || (xsrc & cmd->merge_reach)))
            cmd->merge_reach |= xdst;
         /* Work moved ahead of the render after this barrier must follow it
          * in its own stream. */
         if (unrelated && cmd->merge_pre_cs)
            hk_cmd_buffer_end_compute_internal(cmd, &cmd->merge_pre_cs);
         if (cmd->current_cs.cs) {
            unsigned b_src = hk_sync_stage_mask(src, true);
            unsigned b_dst = hk_sync_stage_mask(dst, false);
            unsigned b_ordered = hk_sync_ordered_stages(
               b_src, b_dst,
               vk_filter_src_access_flags2(src, src_access),
               vk_filter_dst_access_flags2(dst, dst_access));
            if ((cmd->current_cs.cs->sync_stages & b_ordered) ||
                (hk_cs_is_behind_other(cmd, cmd->current_cs.cs) && b_ordered)) {
               hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
               hk_cmd_buffer_end_compute(cmd);
            }
         }
         /* The next render pass may continue the open render, where the tile
          * order satisfies this barrier. Earlier work it orders must still
          * precede the whole render: place it before the render's first
          * event. Later streams order after the render by its own scope.
          */
         struct hk_sync_event event = {
            .stream = HK_SYNC_NONE,
            .src = hk_sync_stage_mask(src, true),
            .dst = hk_sync_stage_mask(dst, false),
            .barrier_group = group,
            .att_only = !cmd->in_meta && !input_read && !image_barrier &&
                        !unrelated &&
                        !(dst & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT),
         };
         unsigned count =
            util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event);
         assert(cmd->merge_event < count);
         if (!util_dynarray_grow(&cmd->sync_events, struct hk_sync_event, 1)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return;
         }
         struct hk_sync_event *events = cmd->sync_events.data;
         memmove(&events[cmd->merge_event + 1], &events[cmd->merge_event],
                 (count - cmd->merge_event) * sizeof(*events));
         events[cmd->merge_event] = event;
         hk_sync_reindex_events(cmd->sync_first_event.data, events,
                                cmd->merge_event, count + 1);
         cmd->merge_event++;
         hk_cmd_propagate_meta_init_barrier(cmd, event.src, event.dst);
         hk_cmd_propagate_pending_clear_barrier(cmd, event.src, event.dst);
         hk_render_merge_trace("barrier kept", src, dst);
         return;
      }

      hk_render_merge_trace(cmd->in_meta ? "meta barrier" : "barrier",
                            src | (uint64_t)!!src_access << 63,
                            dst | (uint64_t)!!dst_access << 63);
      hk_cmd_render_merge_flush_why(cmd, NULL);
   }

   unsigned src_stages = hk_sync_stage_mask(src, true);
   unsigned dst_stages = hk_sync_stage_mask(dst, false);
   /* vk_meta barriers name implementation stages. Its operations are tracked
    * in the API command's logical scope, so retain full internal dependencies.
    */
   if (cmd->in_meta) {
      src_stages = src_stages ? HK_SYNC_ALL : 0;
      dst_stages = dst_stages ? HK_SYNC_ALL : 0;
   }

   const VkAccessFlags2 raw_src_access = src_access;
   const VkAccessFlags2 raw_dst_access = dst_access;

   /* Access scopes govern availability/visibility, not execution ordering:
    * even zero-access WAR barriers must split ordered streams. Stream endings
    * currently provide full cache maintenance, covering the filtered access
    * scopes as well as implicit attachment stores.
    */
   src_access = vk_filter_src_access_flags2(src, src_access);
   dst_access = vk_filter_dst_access_flags2(dst, dst_access);

   unsigned ordered = hk_sync_ordered_stages(src_stages, dst_stages,
                                             src_access, dst_access);
   const unsigned compute = HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT;
   struct hk_cs *cs = cmd->current_cs.cs;
   bool cs_behind_other = hk_cs_is_behind_other(cmd, cs);
   if (!cmd->sync_fallback && cs && !cs_behind_other && ordered &&
       !(ordered & ~compute) && !(cs->sync_stages & ~compute)) {
      /* The cache barrier is also an execution barrier. Keep compute-only
       * dependencies in one CDM stream; no firmware command boundary is needed.
       * Same-VA shader-to-shader dependencies take the compute-only barrier on
       * G16; indirect grids, host-read visibility, and cross-VA memory aliases
       * need the full flush.
       */
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (!hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH))
         return;
      if (!(dst_stages & HK_SYNC_DISPATCH_INDIRECT) &&
          !(dst & VK_PIPELINE_STAGE_2_HOST_BIT))
         hk_cdm_compute_barrier(dev, cs);
      else
         hk_cdm_cache_flush(dev, cs);
   } else if (cmd->sync_fallback ||
              (cs && ((cs->sync_stages & ordered) ||
                      (cs_behind_other && ordered)))) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_compute(cmd);
   }

   /* Inside an active render pass, two barrier classes are already satisfied
    * within one Apple9 TBDR hardware render without splitting the VDM stream:
    *  - Attachment-only barriers (no input-attachment/shader reads; per-tile
    *    execution order orders colour/depth/stencil attachment accesses).
    *  - Execution-only / WAR pre-rasterization -> fragment barriers (all
    *    tiling completes strictly before any fragment shading begins).
    */
   bool keep_in_pass_gfx = false;
   if (!cmd->sync_fallback && !cmd->in_meta && cmd->current_cs.gfx) {
      bool in_pass_attachment =
         !hk_reads_input_attachments(dst, raw_dst_access) &&
         hk_render_merge_barrier(src, dst, raw_src_access, raw_dst_access) &&
         (!(dst & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) ||
          (!cmd->state.gfx.render.feedback && raw_dst_access != 0));
      bool in_pass_prerast_to_frag =
         src_access == 0 && src_stages != 0 &&
         !(src_stages & ~HK_SYNC_TILING) && dst_stages == HK_SYNC_FRAGMENT;
      keep_in_pass_gfx = in_pass_attachment || in_pass_prerast_to_frag;
   }

   if (cmd->sync_fallback ||
       (!keep_in_pass_gfx && cmd->current_cs.gfx &&
        (cmd->current_cs.gfx->sync_stages & ordered))) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_graphics(cmd);
   }

   struct hk_sync_event *slot =
      util_dynarray_grow(&cmd->sync_events, struct hk_sync_event, 1);
   if (!slot) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   *slot = (struct hk_sync_event){
      .stream = HK_SYNC_NONE,
      .src = src_stages,
      .dst = dst_stages,
      .barrier_group = group,
      .att_only = !cmd->in_meta &&
                  !hk_reads_input_attachments(dst, raw_dst_access) &&
                  hk_render_merge_barrier(src, dst, raw_src_access,
                                          raw_dst_access) &&
                  !(dst & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT),
   };
   hk_cmd_propagate_meta_init_barrier(cmd, src_stages, dst_stages);
   hk_cmd_propagate_pending_clear_barrier(cmd, src_stages, dst_stages);
}

void
hk_cmd_sync_barrier(struct hk_cmd_buffer *cmd,
                    VkPipelineStageFlags2 src, VkPipelineStageFlags2 dst,
                    VkAccessFlags2 src_access, VkAccessFlags2 dst_access)
{
   hk_cmd_sync_barrier_group(cmd, src, dst, src_access, dst_access, 0);
}

void
hk_cmd_sync_internal_barrier(struct hk_cmd_buffer *cmd,
                             unsigned src_stages, unsigned dst_stages)
{
   hk_cmd_render_merge_flush(cmd);

   unsigned ordered = src_stages | dst_stages;
   struct hk_cs *cs = cmd->current_cs.cs;
   bool cs_behind_other = hk_cs_is_behind_other(cmd, cs);
   if (cmd->sync_fallback ||
       (cs && ((cs->sync_stages & ordered) ||
               (cs_behind_other && ordered) ||
               (dst_stages == HK_SYNC_QUERY &&
                cs->sync_stages != HK_SYNC_QUERY)))) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_compute(cmd);
   }

   if (cmd->sync_fallback ||
       (cmd->current_cs.gfx && (cmd->current_cs.gfx->sync_stages & ordered))) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_graphics(cmd);
   }

   struct hk_sync_event event = {
      .stream = HK_SYNC_NONE,
      .src = src_stages,
      .dst = dst_stages,
      .barrier_group = 0,
   };
   (void)hk_cmd_sync_append_event(cmd, event);
}

/* Nothing between the empty pass and its successor has accessed memory. If
 * the successor consumes its clears in tiles, place the retained barriers
 * before that render to preserve dependencies from older work. Otherwise the
 * empty-render conversion has emitted the clears and these barriers follow
 * them, just as they would without deferral.
 */
void
hk_cmd_empty_barriers_flush(struct hk_cmd_buffer *cmd, bool merge)
{
   if (!cmd->empty_barriers.size)
      return;
   struct util_dynarray pending = cmd->empty_barriers;
   cmd->empty_barriers = UTIL_DYNARRAY_INIT;
   struct hk_cs *saved = NULL;
   if (merge) {
      assert(cmd->merge_empty && cmd->merge_cs == cmd->current_cs.gfx);
      saved = cmd->merge_cs;
      cmd->merge_cs = cmd->current_cs.gfx = NULL;
   }
   util_dynarray_foreach(&pending, struct hk_empty_barrier, b) {
      unsigned first = util_dynarray_num_elements(&cmd->sync_events,
                                                  struct hk_sync_event);
      hk_cmd_sync_barrier_group(cmd, b->src, b->dst, b->src_access,
                                b->dst_access, b->group);
      if (merge)
         hk_render_merge_place_events(cmd, first);
   }
   if (merge) {
      cmd->merge_cs = cmd->current_cs.gfx = saved;
      /* Future work cannot move ahead of the consumed clears across any of
       * the deferred dependencies. */
      cmd->merge_reach = ~(VkPipelineStageFlags2)0;
   }
   util_dynarray_fini(&pending);
}

static bool
hk_defer_empty_barriers(struct hk_cmd_buffer *cmd, const VkDependencyInfo *info)
{
   /* The successor would consume the clears in tiles, where an input
    * attachment read (an image read) cannot see them. */
#define READS_INPUT(b) hk_reads_input_attachments((b).dstStageMask, (b).dstAccessMask)
   for (unsigned i = 0; i < info->memoryBarrierCount; ++i)
      if (READS_INPUT(info->pMemoryBarriers[i]))
         return false;
   for (unsigned i = 0; i < info->bufferMemoryBarrierCount; ++i)
      if (READS_INPUT(info->pBufferMemoryBarriers[i]))
         return false;
   for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i)
      if (READS_INPUT(info->pImageMemoryBarriers[i]))
         return false;
#undef READS_INPUT

   if (!cmd->merge_cs || !cmd->merge_empty ||
       cmd->merge_suspended || cmd->merge_feedback || cmd->merge_pre_cs ||
       cmd->in_meta || cmd->sync_fallback || cmd->pending_meta_inits.size ||
       cmd->pending_clears.size || cmd->deferred_rt_barriers.size ||
       (info->dependencyFlags & ~VK_DEPENDENCY_BY_REGION_BIT))
      return false;
   /* The clear must not be visible through a distinct, consistently
    * interpreted alias in the consuming pass. Optimal, private images
    * without ALIAS cannot expose their cleared contents that way. */
   for (unsigned i = 0; i < HK_MAX_RTS + 2; ++i) {
      const struct vk_image *image = cmd->merge_key.image[i];
      if (image && (image->tiling != VK_IMAGE_TILING_OPTIMAL ||
                    image->external_handle_types ||
                    (image->create_flags & (VK_IMAGE_CREATE_ALIAS_BIT |
                                            VK_IMAGE_CREATE_SPARSE_BINDING_BIT))))
         return false;
   }
   for (unsigned i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex)
         return false;
   }
   for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED)
         return false;
   }
   uint32_t group = ++cmd->sync_next_group;
   assert(group != 0);
#define DEFER(b) do {                                                         \
      struct hk_empty_barrier pending = {                                    \
         .src = (b).srcStageMask, .dst = (b).dstStageMask,                      \
         .src_access = (b).srcAccessMask, .dst_access = (b).dstAccessMask,       \
         .group = group,                                                     \
      };                                                                     \
      util_dynarray_append(&cmd->empty_barriers, pending);                    \
   } while (0)
   for (unsigned i = 0; i < info->memoryBarrierCount; ++i)
      DEFER(info->pMemoryBarriers[i]);
   for (unsigned i = 0; i < info->bufferMemoryBarrierCount; ++i)
      DEFER(info->pBufferMemoryBarriers[i]);
   for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i)
      DEFER(info->pImageMemoryBarriers[i]);
#undef DEFER
   return true;
}

void
hk_cmd_deferred_rt_barriers_flush(struct hk_cmd_buffer *cmd)
{
   if (!cmd->deferred_rt_barriers.size)
      return;
   struct util_dynarray pending = cmd->deferred_rt_barriers;
   cmd->deferred_rt_barriers = UTIL_DYNARRAY_INIT;
   assert(!cmd->merge_cs);
   util_dynarray_foreach(&pending, struct hk_deferred_rt_barrier, b) {
      cmd->barrier_image = b->image;
      cmd->barrier_qfot = false;
      hk_cmd_sync_barrier_group(cmd, b->src, b->dst, b->src_access,
                                b->dst_access, b->group);
   }
   cmd->barrier_image = NULL;
   util_dynarray_fini(&pending);
}

static bool
hk_rt_barrier_old_layout_is_strict_attachment(VkImageLayout layout,
                                              VkImageAspectFlags aspects)
{
   if (!aspects)
      return false;
   u_foreach_bit(bit, aspects) {
      VkImageAspectFlagBits a = BITFIELD_BIT(bit);
      switch (layout) {
      case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_COLOR_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_DEPTH_BIT && a != VK_IMAGE_ASPECT_STENCIL_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
      case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_DEPTH_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
      case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_STENCIL_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_COLOR_BIT && a != VK_IMAGE_ASPECT_DEPTH_BIT &&
             a != VK_IMAGE_ASPECT_STENCIL_BIT)
            return false;
         break;
      default:
         return false;
      }
   }
   return true;
}

static bool
hk_rt_barrier_new_layout_is_srv(VkImageLayout layout,
                                VkImageAspectFlags aspects)
{
   if (!aspects)
      return false;
   u_foreach_bit(bit, aspects) {
      VkImageAspectFlagBits a = BITFIELD_BIT(bit);
      switch (layout) {
      case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
      case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_COLOR_BIT && a != VK_IMAGE_ASPECT_DEPTH_BIT &&
             a != VK_IMAGE_ASPECT_STENCIL_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_DEPTH_BIT && a != VK_IMAGE_ASPECT_STENCIL_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
      case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_DEPTH_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
      case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_STENCIL_BIT)
            return false;
         break;
      default:
         return false;
      }
   }
   return true;
}

static bool
hk_deferred_rt_image_matches_merge(const struct hk_cmd_buffer *cmd,
                                   const struct hk_image *image,
                                   VkImageAspectFlags aspects)
{
   if (!image || image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       image->vk.external_handle_types || image->has_unsafe_alias ||
       image->planes[0].sparse_map ||
       (image->vk.create_flags &
        (VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)))
      return false;

   bool matched_att = false;
   for (unsigned i = 0; i < HK_MAX_RTS + 2; ++i) {
      const struct vk_image *target = cmd->merge_key.image[i];
      if (!target)
         continue;
      const struct hk_image *t = container_of(target, struct hk_image, vk);
      if (t != image) {
         if (t->planes[0].sparse_map || hk_image_overlaps(t, image))
            return false;
         continue;
      }
      if (i < cmd->merge_key.color_count) {
         if (aspects & VK_IMAGE_ASPECT_COLOR_BIT)
            matched_att = true;
      } else if (i == HK_MAX_RTS) {
         if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
            if (cmd->merge_key.ds_read_only & BITFIELD_BIT(0))
               return false;
            matched_att = true;
         }
      } else if (i == HK_MAX_RTS + 1) {
         if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
            if (cmd->merge_key.ds_read_only & BITFIELD_BIT(1))
               return false;
            matched_att = true;
         }
      }
   }
   return matched_att;
}

static void
hk_hoist_sync_event_before_merge(struct hk_cmd_buffer *cmd,
                                 VkPipelineStageFlags2 src,
                                 VkPipelineStageFlags2 dst,
                                 VkAccessFlags2 src_access,
                                 VkAccessFlags2 dst_access, uint32_t group)
{
   unsigned b_src = hk_sync_stage_mask(src, true);
   unsigned b_dst = hk_sync_stage_mask(dst, false);
   if (cmd->current_cs.cs) {
      unsigned b_ordered = hk_sync_ordered_stages(
         b_src, b_dst, vk_filter_src_access_flags2(src, src_access),
         vk_filter_dst_access_flags2(dst, dst_access));
      if ((cmd->current_cs.cs->sync_stages & b_ordered) ||
          (hk_cs_is_behind_other(cmd, cmd->current_cs.cs) && b_ordered)) {
         hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
         hk_cmd_buffer_end_compute(cmd);
      }
   }

   struct hk_sync_event event = {
      .stream = HK_SYNC_NONE,
      .src = b_src,
      .dst = b_dst,
      .barrier_group = group,
   };
   unsigned count =
      util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event);
   assert(cmd->merge_event < count);
   if (!util_dynarray_grow(&cmd->sync_events, struct hk_sync_event, 1)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   struct hk_sync_event *events = cmd->sync_events.data;
   memmove(&events[cmd->merge_event + 1], &events[cmd->merge_event],
           (count - cmd->merge_event) * sizeof(*events));
   events[cmd->merge_event] = event;
   hk_sync_reindex_events(cmd->sync_first_event.data, events, cmd->merge_event,
                          count + 1);
   cmd->merge_event++;
   hk_cmd_propagate_meta_init_barrier(cmd, event.src, event.dst);
   hk_cmd_propagate_pending_clear_barrier(cmd, event.src, event.dst);
}

enum hk_deferred_rt_action {
   HK_DEFERRED_RT_KEEP = 0,
   HK_DEFERRED_RT_DEFER = 1,
   HK_DEFERRED_RT_CANCEL = 2,
};

static VkPipelineStageFlags2
hk_merge_expand_dst_reach(VkPipelineStageFlags2 dst)
{
   VkPipelineStageFlags2 xdst = hk_merge_expand_stages(dst, false);
   /* DRAW_INDIRECT_BIT also governs vkCmdDispatchIndirect -> COMPUTE_SHADER. */
   if (dst & VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT)
      xdst |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   return xdst;
}

/* Defer ceremonial RT -> SRV barriers on an open merge_cs and cancel/hoist
 * them when transitioned straight back SRV -> RT with zero intervening GPU
 * work. Under bindless descriptors (VK_EXT_descriptor_buffer), any draw,
 * dispatch, transfer, event, query, or non-matching barrier flushes merge_cs
 * and replays all uncancelled deferred barriers before executing.
 */
static bool
hk_try_handle_deferred_rt_barriers(struct hk_cmd_buffer *cmd,
                                   const VkDependencyInfo *info)
{
   enum { MAX_BATCH = 32 };
   if (!cmd->merge_cs || cmd->merge_suspended || cmd->merge_empty ||
       cmd->merge_feedback || cmd->merge_cs->merge_writes ||
       cmd->merge_pre_cs || cmd->in_meta || cmd->sync_fallback ||
       cmd->empty_barriers.size ||
       (info->dependencyFlags & ~VK_DEPENDENCY_BY_REGION_BIT) ||
       info->memoryBarrierCount || info->bufferMemoryBarrierCount ||
       info->imageMemoryBarrierCount == 0 ||
       info->imageMemoryBarrierCount > MAX_BATCH)
      return false;

   const unsigned deferred_count = util_dynarray_num_elements(
      &cmd->deferred_rt_barriers, struct hk_deferred_rt_barrier);
   if (deferred_count > MAX_BATCH)
      return false;
   const struct hk_deferred_rt_barrier *deferred =
      cmd->deferred_rt_barriers.data;

   const VkPipelineStageFlags2 att_stages =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
   const VkAccessFlags2 att_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   const VkAccessFlags2 srv_read_access =
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT;

   uint8_t action[MAX_BATCH] = {0};
   uint32_t level_counts[MAX_BATCH] = {0};
   uint32_t layer_counts[MAX_BATCH] = {0};
   bool matched[MAX_BATCH] = {0};
   unsigned cancel_count = 0, defer_count = 0, keep_count = 0;
   VkPipelineStageFlags2 cancel_xdst = 0;

   for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
          (b->srcStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) ||
          (b->dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) ||
          hk_reads_input_attachments(b->dstStageMask, b->dstAccessMask) ||
          !b->subresourceRange.aspectMask)
         return false;

      VK_FROM_HANDLE(hk_image, image, b->image);
      const uint32_t lc =
         vk_image_subresource_level_count(&image->vk, &b->subresourceRange);
      const uint32_t ac =
         vk_image_subresource_layer_count(&image->vk, &b->subresourceRange);
      if (!lc || !ac)
         return false;
      level_counts[i] = lc;
      layer_counts[i] = ac;

      /* Check raw API access masks (not vk_filter_*, which strips write
       * accesses from dst and read accesses from src). */
      const VkAccessFlags2 raw_src = b->srcAccessMask;
      const VkAccessFlags2 raw_dst = b->dstAccessMask;

      bool found_cancel = false;
      for (unsigned j = 0; j < deferred_count; ++j) {
         const struct hk_deferred_rt_barrier *e = &deferred[j];
         if (e->image == image) {
            if (!matched[j] && e->aspects == b->subresourceRange.aspectMask &&
                e->base_level == b->subresourceRange.baseMipLevel &&
                e->level_count == lc &&
                e->base_layer == b->subresourceRange.baseArrayLayer &&
                e->layer_count == ac && b->oldLayout == e->new_layout &&
                b->newLayout == e->old_layout && !(raw_src & ~srv_read_access) &&
                b->dstStageMask != 0 &&
                !(b->dstStageMask & ~hk_merge_graphics_stages()) &&
                !(raw_dst & ~att_access)) {
               matched[j] = true;
               action[i] = HK_DEFERRED_RT_CANCEL;
               cancel_count++;
               cancel_xdst |= hk_merge_expand_dst_reach(e->dst) |
                              hk_merge_expand_dst_reach(b->dstStageMask);
               found_cancel = true;
               break;
            }
            return false;
         } else if (hk_image_overlaps(e->image, image)) {
            return false;
         }
      }
      if (found_cancel)
         continue;

      if (b->oldLayout != b->newLayout &&
          hk_rt_barrier_old_layout_is_strict_attachment(
             b->oldLayout, b->subresourceRange.aspectMask) &&
          hk_rt_barrier_new_layout_is_srv(b->newLayout,
                                          b->subresourceRange.aspectMask) &&
          hk_deferred_rt_image_matches_merge(cmd, image,
                                             b->subresourceRange.aspectMask) &&
          b->srcStageMask != 0 &&
          !(b->srcStageMask &
            ~(att_stages | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)) &&
          !(raw_src & ~att_access) && b->dstStageMask != 0 &&
          !(raw_dst & ~srv_read_access)) {
         action[i] = HK_DEFERRED_RT_DEFER;
         defer_count++;
      } else {
         action[i] = HK_DEFERRED_RT_KEEP;
         keep_count++;
      }
   }

   if (!cancel_count && !defer_count)
      return false;
   /* Never hoist KEEP barriers ahead of pre-existing uncancelled deferred
    * barriers from earlier calls, which could break transitive execution
    * dependency chains (V1 --B1--> stage --B_keep--> later_stage). Barriers
    * in the same VkDependencyInfo do not chain with each other, so KEEP
    * alongside DEFER/CANCEL when all pre-existing deferred entries are
    * cancelled is sound as long as hoisted KEEP/CANCEL entries use a distinct
    * barrier_group from newly deferred entries. */
   if (keep_count && deferred_count > cancel_count)
      return false;
   if (deferred_count - cancel_count + defer_count > MAX_BATCH)
      return false;

   /* Reject intra-call conflicts involving deferred/cancelled images. */
   for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i) {
      VK_FROM_HANDLE(hk_image, img_i, info->pImageMemoryBarriers[i].image);
      for (unsigned j = i + 1; j < info->imageMemoryBarrierCount; ++j) {
         if (action[i] == HK_DEFERRED_RT_KEEP &&
             action[j] == HK_DEFERRED_RT_KEEP)
            continue;
         VK_FROM_HANDLE(hk_image, img_j, info->pImageMemoryBarriers[j].image);
         if (img_i == img_j || hk_image_overlaps(img_i, img_j))
            return false;
      }
   }

   /* Verify every non-deferred/non-cancelled barrier in this batch is safely
    * keepable on merge_cs without flushing it, using the exact post-cancel
    * merge_reach that Pass 2 will observe. */
   const VkPipelineStageFlags2 saved_reach = cmd->merge_reach;
   cmd->merge_reach |= cancel_xdst;
   bool keep_ok = true;
   for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i) {
      if (action[i] != HK_DEFERRED_RT_KEEP)
         continue;
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(hk_image, image, b->image);
      const VkPipelineStageFlags2 xsrc =
         hk_merge_expand_stages(b->srcStageMask, true);
      const VkPipelineStageFlags2 xdst =
         hk_merge_expand_stages(b->dstStageMask, false);
      bool att_bar = hk_render_merge_barrier(b->srcStageMask, b->dstStageMask,
                                             b->srcAccessMask, b->dstAccessMask);
      bool img_bar = false;
      if (!att_bar) {
         cmd->barrier_image = image;
         cmd->barrier_qfot = false;
         img_bar = hk_render_merge_image_barrier(
            cmd, b->srcStageMask, b->dstStageMask, b->dstAccessMask);
         cmd->barrier_image = NULL;
      }
      bool unrelated = !att_bar && !img_bar && !(xsrc & cmd->merge_reach);
      if (!att_bar && !img_bar && !unrelated) {
         keep_ok = false;
         break;
      }
      if (!unrelated && (!img_bar || (xsrc & cmd->merge_reach)))
         cmd->merge_reach |= xdst;
   }
   cmd->merge_reach = saved_reach;
   if (!keep_ok)
      return false;

   const unsigned sync_needed = 2 * cancel_count + keep_count;
   if (sync_needed &&
       (cmd->sync_events.size >
           UINT_MAX - sync_needed * sizeof(struct hk_sync_event) ||
        !util_dynarray_ensure_cap(
           &cmd->sync_events,
           cmd->sync_events.size + sync_needed * sizeof(struct hk_sync_event)))) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return true;
   }
   if (defer_count &&
       !util_dynarray_ensure_cap(
          &cmd->deferred_rt_barriers,
          cmd->deferred_rt_barriers.size +
             defer_count * sizeof(struct hk_deferred_rt_barrier))) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return true;
   }
   /* util_dynarray_ensure_cap() above may realloc cmd->deferred_rt_barriers. */
   deferred = cmd->deferred_rt_barriers.data;

   uint32_t group = 0;
   if (cancel_count || keep_count) {
      group = ++cmd->sync_next_group;
      assert(group != 0);
   }
   uint32_t defer_group = 0;
   if (defer_count) {
      defer_group = ++cmd->sync_next_group;
      assert(defer_group != 0);
   }

   if (cancel_count) {
      /* Hoist all cancelled B1 entries first (preserving their original order
       * and barrier groups), then all cancelling B2 entries in group. */
      for (unsigned j = 0; j < deferred_count; ++j) {
         if (!matched[j])
            continue;
         const struct hk_deferred_rt_barrier *e = &deferred[j];
         hk_hoist_sync_event_before_merge(cmd, e->src, e->dst, e->src_access,
                                          e->dst_access, e->group);
         cmd->merge_cs->merge_hoisted = true;
         cmd->merge_cs->merge_hoisted_dst |= hk_sync_stage_mask(e->dst, false);
         cmd->merge_reach |= hk_merge_expand_dst_reach(e->dst);
      }
      for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i) {
         if (action[i] != HK_DEFERRED_RT_CANCEL)
            continue;
         const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
         hk_hoist_sync_event_before_merge(cmd, b->srcStageMask, b->dstStageMask,
                                          b->srcAccessMask, b->dstAccessMask,
                                          group);
         cmd->merge_cs->merge_hoisted = true;
         cmd->merge_cs->merge_hoisted_dst |=
            hk_sync_stage_mask(b->dstStageMask, false);
         cmd->merge_reach |= hk_merge_expand_dst_reach(b->dstStageMask);
      }

      struct hk_deferred_rt_barrier *entries = cmd->deferred_rt_barriers.data;
      unsigned kept = 0;
      for (unsigned j = 0; j < deferred_count; ++j) {
         if (!matched[j]) {
            if (kept != j)
               entries[kept] = entries[j];
            kept++;
         }
      }
      cmd->deferred_rt_barriers.size =
         kept * sizeof(struct hk_deferred_rt_barrier);
      hk_render_merge_trace("rt->srv->rt cancelled", cancel_count, kept);
   }

   for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i) {
      if (action[i] != HK_DEFERRED_RT_DEFER)
         continue;
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      struct hk_deferred_rt_barrier entry = {
         .image = hk_image_from_handle(b->image),
         .aspects = b->subresourceRange.aspectMask,
         .base_level = b->subresourceRange.baseMipLevel,
         .level_count = level_counts[i],
         .base_layer = b->subresourceRange.baseArrayLayer,
         .layer_count = layer_counts[i],
         .old_layout = b->oldLayout,
         .new_layout = b->newLayout,
         .src = b->srcStageMask,
         .dst = b->dstStageMask,
         .src_access = b->srcAccessMask,
         .dst_access = b->dstAccessMask,
         .group = defer_group,
      };
      util_dynarray_append(&cmd->deferred_rt_barriers, entry);
      hk_render_merge_trace("rt->srv deferred", b->srcStageMask,
                            b->dstStageMask);
   }

   for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i) {
      if (action[i] != HK_DEFERRED_RT_KEEP)
         continue;
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      cmd->barrier_image = hk_image_from_handle(b->image);
      cmd->barrier_qfot = false;
      hk_cmd_sync_barrier_group(cmd, b->srcStageMask, b->dstStageMask,
                                b->srcAccessMask, b->dstAccessMask, group);
      assert(cmd->merge_cs != NULL);
   }
   cmd->barrier_image = NULL;
   return true;
}

/* No API ordering operation (barrier, event, timestamp) may be hoisted
 * through a batched native render: end it first. */
void
hk_apple9_end_native_batch(struct hk_cmd_buffer *cmd)
{
   if (cmd->current_cs.gfx && cmd->current_cs.gfx->apple9_native_dispatches &&
       hk_apple9_native_blocks_enabled(hk_cmd_buffer_device(cmd))) {
      hk_cs_end_hint(cmd, HK_CS_END_RENDER_SPLIT);
      hk_cmd_buffer_end_graphics(cmd);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   hk_apple9_end_native_batch(cmd);

   if (!cmd->in_meta && unlikely(cmd->pending_clears.size))
      hk_cmd_handle_pending_clear_dependency(cmd, pDependencyInfo);

   /* Transitioning from UNDEFINED may repurpose aliased memory whose
    * compression metadata is no longer uncompressed. Invalidate before any
    * early return or barrier deferral. Flush aliasable (ALIAS_BIT / sparse /
    * external) pending metadata inits ahead of memory/buffer barriers so later
    * writes through an aliased VkBuffer cannot be clobbered at command-buffer
    * end.
    */
   if (!cmd->in_meta && unlikely(cmd->pending_meta_inits.size) &&
       (pDependencyInfo->memoryBarrierCount ||
        pDependencyInfo->bufferMemoryBarrierCount)) {
      hk_cmd_flush_meta_inits_aliasable(cmd, 0);
   }

   for (unsigned i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &pDependencyInfo->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(hk_image, image, b->image);
      if (b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
         const VkImageSubresourceRange *r = &b->subresourceRange;
         hk_feedback_invalidate_range(
            cmd, image, r->aspectMask, r->baseMipLevel,
            vk_image_subresource_level_count(&image->vk, r),
            r->baseArrayLayer,
            vk_image_subresource_layer_count(&image->vk, r));
         if (!cmd->in_meta && unlikely(cmd->pending_meta_inits.size))
            hk_cmd_flush_meta_inits_for_image_aliases(cmd, image, 0);
      } else if (!cmd->in_meta && unlikely(cmd->pending_meta_inits.size)) {
         hk_cmd_flush_meta_inits_for_image(cmd, image, 0);
      }
   }

   if (HK_PERF(dev, NOBARRIER))
      return;

   if (hk_defer_empty_barriers(cmd, pDependencyInfo))
      return;
   if (cmd->empty_barriers.size)
      hk_cmd_render_merge_flush(cmd);

   if (hk_try_handle_deferred_rt_barriers(cmd, pDependencyInfo))
      return;
   if (unlikely(cmd->deferred_rt_barriers.size))
      hk_cmd_render_merge_flush(cmd);

   perf_debug(cmd, "Pipeline barrier");

   /* Preserve individual pairs rather than creating a cross product of all
    * source and destination scopes. Resource ranges cannot narrow execution
    * scopes without alias analysis.
    */
   uint32_t group = ++cmd->sync_next_group;
   assert(group != 0);
#define BARRIER(b)                                                             \
   hk_cmd_sync_barrier_group(cmd, (b).srcStageMask, (b).dstStageMask,          \
                             (b).srcAccessMask, (b).dstAccessMask, group)
   for (unsigned i = 0; i < pDependencyInfo->memoryBarrierCount; ++i)
      BARRIER(pDependencyInfo->pMemoryBarriers[i]);
   for (unsigned i = 0; i < pDependencyInfo->bufferMemoryBarrierCount; ++i)
      BARRIER(pDependencyInfo->pBufferMemoryBarriers[i]);
   for (unsigned i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &pDependencyInfo->pImageMemoryBarriers[i];
      cmd->barrier_image = hk_image_from_handle(b->image);
      cmd->barrier_qfot = b->srcQueueFamilyIndex != b->dstQueueFamilyIndex;
      BARRIER(*b);
   }
   cmd->barrier_image = NULL;
#undef BARRIER

   for (unsigned i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &pDependencyInfo->pImageMemoryBarriers[i];
      if (b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED)
         hk_cmd_record_undefined_meta_init(cmd, b);
   }
}

void
hk_cmd_bind_shaders(struct vk_command_buffer *vk_cmd, uint32_t stage_count,
                    const mesa_shader_stage *stages,
                    struct vk_shader **const shaders)
{
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);

   for (uint32_t i = 0; i < stage_count; i++) {
      struct hk_api_shader *shader =
         container_of(shaders[i], struct hk_api_shader, vk);

      if (stages[i] == MESA_SHADER_COMPUTE || stages[i] == MESA_SHADER_KERNEL) {
         hk_cmd_bind_compute_shader(cmd, shader);
      } else {
         hk_cmd_bind_graphics_shader(cmd, stages[i], shaders[i] ? shader : NULL);
      }
   }
}

/* Graphics bind points, including mesh pipelines */
#define HK_GRAPHICS_STAGES                                                     \
   (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_TASK_BIT_EXT |              \
    VK_SHADER_STAGE_MESH_BIT_EXT)

static void
hk_bind_descriptor_sets(UNUSED struct hk_cmd_buffer *cmd,
                        struct hk_descriptor_state *desc,
                        const VkBindDescriptorSetsInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   /* Fro the Vulkan 1.3.275 spec:
    *
    *    "When binding a descriptor set (see Descriptor Set Binding) to
    *    set number N...
    *
    *    If, additionally, the previously bound descriptor set for set
    *    N was bound using a pipeline layout not compatible for set N,
    *    then all bindings in sets numbered greater than N are
    *    disturbed."
    *
    * This means that, if some earlier set gets bound in such a way that
    * it changes set_dynamic_buffer_start[s], this binding is implicitly
    * invalidated.
    */
   uint8_t dyn_buffer_start =
      pipeline_layout->dynamic_descriptor_offset[info->firstSet];

   uint32_t next_dyn_offset = 0;
   for (uint32_t i = 0; i < info->descriptorSetCount; ++i) {
      unsigned s = i + info->firstSet;
      VK_FROM_HANDLE(hk_descriptor_set, set, info->pDescriptorSets[i]);

      if (desc->sets[s] != set) {
         if (set != NULL) {
            desc->root.sets[s] = hk_descriptor_set_addr(set);
            desc->set_sizes[s] = set->size;
         } else {
            desc->root.sets[s] = 0;
            desc->set_sizes[s] = 0;
         }
         desc->sets[s] = set;
         desc->descriptor_buffer_sets &= ~BITFIELD_BIT(s);

         /* Binding descriptors invalidates push descriptors */
         desc->push_dirty &= ~BITFIELD_BIT(s);
         desc->push_bound_sets &= ~BITFIELD_BIT(s);
      }

      desc->root.set_dynamic_buffer_start[s] = dyn_buffer_start;

      if (pipeline_layout->set_layouts[s] != NULL) {
         const struct hk_descriptor_set_layout *set_layout =
            vk_to_hk_descriptor_set_layout(pipeline_layout->set_layouts[s]);

         if (set != NULL && set_layout->vk.dynamic_descriptor_count > 0) {
            for (uint32_t j = 0; j < set_layout->vk.dynamic_descriptor_count; j++) {
               struct hk_buffer_address addr = set->dynamic_buffers[j];
               addr.base_addr += info->pDynamicOffsets[next_dyn_offset + j];
               desc->root.dynamic_buffers[dyn_buffer_start + j] = addr;
            }
            next_dyn_offset += set->layout->vk.dynamic_descriptor_count;
         }

         dyn_buffer_start += set_layout->vk.dynamic_descriptor_count;
      } else {
         assert(set == NULL);
      }
   }
   assert(dyn_buffer_start <= HK_MAX_DYNAMIC_BUFFERS);
   assert(next_dyn_offset <= info->dynamicOffsetCount);
   desc->root_dynamic_count = MAX2(desc->root_dynamic_count, dyn_buffer_start);

   desc->root_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindDescriptorSets2KHR(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (pBindDescriptorSetsInfo->stageFlags & HK_GRAPHICS_STAGES) {
      hk_bind_descriptor_sets(cmd, &cmd->state.gfx.descriptors,
                              pBindDescriptorSetsInfo);
   }

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      hk_bind_descriptor_sets(cmd, &cmd->state.cs.descriptors,
                              pBindDescriptorSetsInfo);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindDescriptorBuffersEXT(VkCommandBuffer commandBuffer,
                               uint32_t bufferCount,
                               const VkDescriptorBufferBindingInfoEXT *pBindingInfos)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   assert(bufferCount <= HK_MAX_SETS);
   for (uint32_t i = 0; i < bufferCount; ++i) {
      cmd->state.gfx.descriptors.descriptor_buffers[i] = pBindingInfos[i].address;
      cmd->state.cs.descriptors.descriptor_buffers[i] = pBindingInfos[i].address;
   }
}

/* Point set s at descriptor memory without a VkDescriptorSet object. */
static void
hk_bind_descriptor_memory(struct hk_descriptor_state *desc, unsigned s,
                          uint64_t addr)
{
   desc->root.sets[s] = addr;
   desc->set_sizes[s] = HK_MAX_DESCRIPTOR_SET_SIZE;
   desc->sets[s] = NULL;
   desc->descriptor_buffer_sets |= BITFIELD_BIT(s);
   /* Binding descriptors invalidates push descriptors */
   desc->push_dirty &= ~BITFIELD_BIT(s);
   desc->push_bound_sets &= ~BITFIELD_BIT(s);
   desc->root_dirty = true;
}

static void
hk_set_descriptor_buffer_offsets(struct hk_descriptor_state *desc,
                                 const VkSetDescriptorBufferOffsetsInfoEXT *info)
{
   for (uint32_t i = 0; i < info->setCount; ++i) {
      hk_bind_descriptor_memory(
         desc, info->firstSet + i,
         desc->descriptor_buffers[info->pBufferIndices[i]] + info->pOffsets[i]);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdSetDescriptorBufferOffsets2EXT(
   VkCommandBuffer commandBuffer,
   const VkSetDescriptorBufferOffsetsInfoEXT *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (pInfo->stageFlags & HK_GRAPHICS_STAGES)
      hk_set_descriptor_buffer_offsets(&cmd->state.gfx.descriptors, pInfo);
   if (pInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      hk_set_descriptor_buffer_offsets(&cmd->state.cs.descriptors, pInfo);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorBufferEmbeddedSamplersInfoEXT *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, pInfo->layout);
   const struct hk_descriptor_set_layout *set_layout =
      vk_to_hk_descriptor_set_layout(pipeline_layout->set_layouts[pInfo->set]);
   assert(set_layout->embedded_samplers);
   uint64_t addr = set_layout->embedded_samplers->va->addr;
   if (pInfo->stageFlags & HK_GRAPHICS_STAGES)
      hk_bind_descriptor_memory(&cmd->state.gfx.descriptors, pInfo->set, addr);
   if (pInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      hk_bind_descriptor_memory(&cmd->state.cs.descriptors, pInfo->set, addr);
}

static void
hk_push_constants(UNUSED struct hk_cmd_buffer *cmd,
                  struct hk_descriptor_state *desc,
                  const VkPushConstantsInfoKHR *info)
{
   memcpy(desc->root.push + info->offset, info->pValues, info->size);
   desc->root_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                        const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (pPushConstantsInfo->stageFlags & HK_GRAPHICS_STAGES)
      hk_push_constants(cmd, &cmd->state.gfx.descriptors, pPushConstantsInfo);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      hk_push_constants(cmd, &cmd->state.cs.descriptors, pPushConstantsInfo);
}

static struct hk_push_descriptor_set *
hk_cmd_push_descriptors(struct hk_cmd_buffer *cmd,
                        struct hk_descriptor_state *desc, uint32_t set)
{
   assert(set < HK_MAX_SETS);
   if (unlikely(desc->push[set] == NULL)) {
      desc->push[set] =
         vk_zalloc(&cmd->vk.pool->alloc, sizeof(*desc->push[set]), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (unlikely(desc->push[set] == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
   }

   /* Pushing descriptors replaces whatever sets are bound */
   desc->sets[set] = NULL;
   desc->descriptor_buffer_sets &= ~BITFIELD_BIT(set);
   desc->push_dirty |= BITFIELD_BIT(set);
   desc->push_bound_sets |= BITFIELD_BIT(set);

   return desc->push[set];
}

static void
hk_push_descriptor_set(struct hk_cmd_buffer *cmd,
                       struct hk_descriptor_state *desc,
                       const VkPushDescriptorSetInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   struct hk_push_descriptor_set *push_set =
      hk_cmd_push_descriptors(cmd, desc, info->set);
   if (unlikely(push_set == NULL))
      return;

   struct hk_descriptor_set_layout *set_layout =
      vk_to_hk_descriptor_set_layout(pipeline_layout->set_layouts[info->set]);

   hk_push_descriptor_set_update(push_set, set_layout,
                                 info->descriptorWriteCount,
                                 info->pDescriptorWrites);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPushDescriptorSet2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (pPushDescriptorSetInfo->stageFlags & HK_GRAPHICS_STAGES) {
      hk_push_descriptor_set(cmd, &cmd->state.gfx.descriptors,
                             pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      hk_push_descriptor_set(cmd, &cmd->state.cs.descriptors,
                             pPushDescriptorSetInfo);
   }
}

void
hk_cmd_buffer_flush_push_descriptors(struct hk_cmd_buffer *cmd,
                                     struct hk_descriptor_state *desc)
{
   u_foreach_bit(set_idx, desc->push_dirty) {
      struct hk_push_descriptor_set *push_set = desc->push[set_idx];
      const uint32_t size = push_set->size;
      assert(size <= sizeof(push_set->data));
      /* Shaders address image descriptors within the USC aperture. */
      uint64_t push_set_addr = 0;
      if (size) {
         struct agx_ptr t =
            hk_pool_usc_alloc(cmd, size, HK_MIN_UBO_ALIGNMENT);
         if (t.cpu)
            memcpy(t.cpu, push_set->data, size);
         push_set_addr = t.gpu;
      }
      if (size && !push_set_addr)
         return;

      if (desc->root.sets[set_idx] != push_set_addr ||
          desc->set_sizes[set_idx] != size)
         desc->root_dirty = true;
      desc->root.sets[set_idx] = push_set_addr;
      desc->set_sizes[set_idx] = size;
      desc->push_dirty &= ~BITFIELD_BIT(set_idx);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPushDescriptorSetWithTemplate2KHR(
   VkCommandBuffer commandBuffer, const VkPushDescriptorSetWithTemplateInfoKHR
                                     *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout,
                  pPushDescriptorSetWithTemplateInfo->layout);

   struct hk_descriptor_state *desc =
      hk_get_descriptors_state(cmd, template->bind_point);
   struct hk_push_descriptor_set *push_set = hk_cmd_push_descriptors(
      cmd, desc, pPushDescriptorSetWithTemplateInfo->set);
   if (unlikely(push_set == NULL))
      return;

   struct hk_descriptor_set_layout *set_layout = vk_to_hk_descriptor_set_layout(
      pipeline_layout->set_layouts[pPushDescriptorSetWithTemplateInfo->set]);

   hk_push_descriptor_set_update_template(
      push_set, set_layout, template,
      pPushDescriptorSetWithTemplateInfo->pData);
}

/* Push constants occupy a fixed region so shader instructions keep their
 * offsets. The root prefix and any descriptor/constant-data tail stay live;
 * only the API push region is filtered by the bound stages' read masks. */
static uint64_t
hk_cmd_push_constant_mask(const struct hk_cmd_buffer *cmd,
                          VkPipelineBindPoint bind_point)
{
   if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
      const struct hk_api_shader *shader = cmd->state.cs.shader;
      return shader ? shader->push_constant_mask : UINT64_MAX;
   }

   uint64_t mask = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(cmd->state.gfx.shaders); ++i) {
      const struct hk_api_shader *shader = cmd->state.gfx.shaders[i];
      if (shader)
         mask |= shader->push_constant_mask;
   }
   return mask;
}

static bool
hk_root_equal(const struct hk_root_descriptor_table *a,
               const struct hk_root_descriptor_table *b,
               size_t size, uint64_t push_mask)
{
   const unsigned prefix = hk_root_descriptor_offset(push);
   const unsigned tail = hk_root_descriptor_offset(set_dynamic_buffer_start);
   if (memcmp(a, b, prefix) ||
       (size > tail && memcmp((const char *)a + tail,
                              (const char *)b + tail, size - tail)))
      return false;

   while (push_mask) {
      int start, count;
      u_bit_scan_consecutive_range64(&push_mask, &start, &count);
      if (memcmp(a->push + start * 4, b->push + start * 4, count * 4))
         return false;
   }
   return true;
}

static void
hk_root_copy(struct hk_root_descriptor_table *dst,
              const struct hk_root_descriptor_table *src,
              size_t size, uint64_t push_mask)
{
   const unsigned prefix = hk_root_descriptor_offset(push);
   const unsigned tail = hk_root_descriptor_offset(set_dynamic_buffer_start);
   memcpy(dst, src, prefix);
   if (size > tail)
      memcpy((char *)dst + tail, (const char *)src + tail, size - tail);
   while (push_mask) {
      int start, count;
      u_bit_scan_consecutive_range64(&push_mask, &start, &count);
      memcpy(dst->push + start * 4, src->push + start * 4, count * 4);
   }
}

uint64_t
hk_cmd_buffer_upload_root(struct hk_cmd_buffer *cmd,
                          VkPipelineBindPoint bind_point)
{
   struct hk_descriptor_state *desc = hk_get_descriptors_state(cmd, bind_point);
   struct hk_root_descriptor_table *root = &desc->root;

   root->root_desc_addr = 0;
   uint64_t push_mask = hk_cmd_push_constant_mask(cmd, bind_point);
   size_t size = hk_descriptor_root_size(desc);
   if (!desc->root_constant_stages && !desc->root_dynamic_count) {
      size = hk_root_descriptor_offset(push) +
             util_last_bit64(push_mask) * sizeof(uint32_t);
   }
   /* A shader bind may expose a previously unread range. Reuse requires
    * that the old allocation actually contains every newly read word. */
   if (desc->root_last_valid && desc->root_last_size == size &&
       !(push_mask & ~desc->root_last_push_mask) &&
       hk_root_equal(root, &desc->root_last, size, push_mask)) {
      root->root_desc_addr = desc->root_last_gpu;
      return desc->root_last_gpu;
   }
   struct agx_ptr root_ptr = hk_pool_alloc(cmd, size, 8);
   if (root_ptr.gpu) {
      hk_root_copy(&desc->root_last, root, size, push_mask);
      desc->root_last_size = size;
      desc->root_last_push_mask = push_mask;
      desc->root_last_gpu = root_ptr.gpu;
      desc->root_last_valid = true;
   }
   if (!root_ptr.gpu)
      return 0;

   root->root_desc_addr = root_ptr.gpu;
   hk_root_copy(root_ptr.cpu, root, size, push_mask);
   return root_ptr.gpu;
}

void
hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                    enum agx_barrier barrier, enum libagx_program idx,
                    void *data, size_t data_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct agx_precompiled_shader *prog = agx_get_precompiled(&dev->precomp, idx);
   /* Apple9 internal programs are uploaded on first use and can fail when
    * the USC aperture is full. */
   if (!prog) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   struct hk_cs **target = (barrier & AGX_POSTGFX)  ? &cmd->current_cs.post_gfx
                           : (barrier & AGX_PREGFX) ? &cmd->current_cs.pre_gfx
                                                    : &cmd->current_cs.cs;

   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(
      cmd, target, true, cmd->sync_scope ?: HK_SYNC_ALL);
   if (!cs)
      return;

   uint64_t args = hk_pool_upload(cmd, data, data_size, 8);
   hk_apple9_dispatch(cmd, cs, &prog->bo->apple9_body, &prog->apple9_profile,
                      grid, args, NULL, NULL);
}

void
hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   cs->tib = render->tilebuffer;
   cs->feedback_color = render->feedback;
   /* Segment slots are per control stream; active queries continue in a new
    * segment here. */
   cs->occlusion_base = 0;
   cs->occlusion_segments = 0;
   if (cmd->state.gfx.occlusion.active_count)
      cmd->state.gfx.occlusion.segment_dirty = true;

   /* Assume this is not the first control stream of the render pass, so
    * initially use the partial background/EOT program and ZLS control.
    * hk_BeginRendering/hk_EndRendering will override.
    */
   const struct hk_image_view *c0 = render->color_att[0].iview;
   const struct hk_image_view *zs = render->depth_att.iview ?: render->stencil_att.iview;
   cs->diag.color0 = c0 ? (uintptr_t)c0->vk.image : 0;
   cs->diag.depth = zs ? (uintptr_t)zs->vk.image : 0;
   cs->diag.area = MIN2(render->area.extent.width, 0xffff) |
                   (MIN2(render->area.extent.height, 0xffff) << 16);
   const struct hk_image_view *v = c0 ?: zs;
   cs->diag.view = v ? (MIN2(v->vk.base_mip_level, 0xff) |
                        (MIN2(v->vk.base_array_layer, 0xfff) << 8) |
                        (MIN2(render->layer_count, 0xfff) << 20)) : 0;
   cs->diag.color0_format = render->color_att[0].vk_format;
   cs->diag.depth_format = render->depth_att.vk_format;
   cs->diag.color_count = render->color_att_count;
   cs->diag.samples = render->tilebuffer.nr_samples;
   /* clears: colour-0 cleared, depth cleared, colour-0 compressed, colour-0
    * storage usage, depth compressed. */
   const struct hk_image *c0i = c0 ? container_of(c0->vk.image, struct hk_image, vk) : NULL;
   const struct hk_image *zsi = zs ? container_of(zs->vk.image, struct hk_image, vk) : NULL;
   cs->diag.clears = render->color_att[0].clear | (render->depth_att.clear << 1) |
                     ((c0i && c0i->planes[0].layout.compressed) << 2) |
                     ((c0i && (c0i->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT)) << 3) |
                     ((zsi && zsi->planes[0].layout.compressed) << 4);

   cs->cr = render->cr;
   cs->cr.bg.main = render->cr.bg.partial;
   cs->cr.eot.main = render->cr.eot.partial;
   cs->cr.zls_control = render->cr.zls_control_partial;

   cs->scissor = UTIL_DYNARRAY_INIT;
   cs->depth_bias = UTIL_DYNARRAY_INIT;
   cs->ppp_index_patches = UTIL_DYNARRAY_INIT;
   cs->ppp_multisamplectl = hk_default_sample_positions(cs->tib.nr_samples);

   /* All graphics state must be reemited in each control stream */
   hk_cmd_buffer_dirty_all(cmd);
}

bool
hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       size_t space)
{
   bool vdm = cs->type == HK_CS_VDM;

   size_t link_length =
      vdm ? AGX_VDM_STREAM_LINK_LENGTH : AGX_CDM_STREAM_LINK_LENGTH;
   /* Always leave room for a link tag or finalization (CDM appends a cache
    * flush before its terminate or merge link). Hardware VDM/CDM prefetch
    * tail (HK_CS_PREFETCH_TAIL) is reserved once at the end of each command
    * BO by hk_pool_cs_alloc(), so every chunk is followed by mapped memory
    * without cutting 0x800 out of each chunk.
    */
   size_t tail_reserve = vdm ? HK_VDM_TAIL_RESERVE : HK_CDM_TAIL_RESERVE;

   /* Assert that we have space for a link tag */
   assert((cs->current + link_length) <= cs->end && "Encoder overflowed");

   space += tail_reserve;

   /* If there is room in the command buffer, we're done */
   if (likely((cs->end - cs->current) >= space))
      return true;

   /* Otherwise, we need to allocate a new command buffer. We use memory owned
    * by the batch to simplify lifetime management for the BO.
    */
   size_t size = 65536;
   struct agx_ptr T = hk_pool_cs_alloc(cmd, size, 256, !vdm);
   if (!T.cpu)
      return false;

   /* Native VDM continuation pointers are relative to the render context. */
   uint64_t target = T.gpu;
   if (vdm) {
      assert(target >= AGX_APPLE9_RENDER_CONTEXT_BASE &&
             target - AGX_APPLE9_RENDER_CONTEXT_BASE <= UINT32_MAX);
      target -= AGX_APPLE9_RENDER_CONTEXT_BASE;
   }
   agx_cs_jump(cs->current, target, vdm);

   /* Swap out the control stream */
   cs->current = T.cpu;
   cs->end = cs->current + size;
   cs->chunk = T;
   cs->stream_linked = true;
   return true;
}

static void
clear_attachment_as_image(struct hk_cmd_buffer *cmd,
                          struct hk_rendering_state *render,
                          struct hk_attachment *att, unsigned aspect)
{
   struct hk_image_view *view = att->iview;
   if (!att->clear || !view || !(view->vk.aspects & aspect))
      return;

   VkImageSubresourceRange range = {
      .layerCount = render->layer_count,
      .levelCount = 1,
      .baseArrayLayer = view->vk.base_array_layer,
      .baseMipLevel = view->vk.base_mip_level,
      .aspectMask = view->vk.aspects & aspect,
   };

   assert(util_bitcount(range.aspectMask) == 1);
   VkFormat format = att->vk_format;

   if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      format = vk_format_depth_only(format);
   } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      format = vk_format_stencil_only(format);
   }

   struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
   if (render->view_mask) {
      uint32_t remaining = render->view_mask;
      while (remaining) {
         unsigned start = ffs(remaining) - 1;
         unsigned count = 0;
         while (start + count < 32 &&
                (remaining & BITFIELD_BIT(start + count))) {
            remaining &= ~BITFIELD_BIT(start + count);
            count++;
         }
         range.baseArrayLayer = view->vk.base_array_layer + start;
         range.layerCount = count;
         hk_clear_image(cmd, image, vk_format_to_pipe_format(format),
                        att->clear_colour, &range, false /* partially clear 3D */);
      }
      return;
   }

   hk_clear_image(cmd, image, vk_format_to_pipe_format(format),
                  att->clear_colour, &range, false /* partially clear 3D */);
}

void
hk_optimize_empty_vdm(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = cmd->current_cs.gfx;
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   if (hk_cmd_try_defer_empty_vdm(cmd, cs, render))
      goto destroy_cs;

   /* Empty-render loadOp clears execute in the closing render's own
    * attachment/fragment scope (or the enclosing meta scope), never a later
    * command's cmd->sync_scope that forced a deferred merge_cs flush.
    *
    * Replacing a drawless VDM render pass with CDM clears moves attachment
    * work off the VDM subqueue onto CDM. Back-to-back render passes without an
    * explicit pipeline barrier still rely on attachment/render-engine FIFO
    * ordering, so bracket the lowered clears with clear_scope -> clear_scope
    * sync boundaries (closing current_cs.cs before each boundary) to order
    * VDM -> CDM clear -> VDM without stalling the following pass's tiling or
    * breaking adjacent CDM clear merging.
    */
   unsigned saved_scope = cmd->sync_scope;
   VkPipelineStageFlags2 saved_move = cmd->merge_move_stage;
   const unsigned clear_scope = cs->render_sync_scope ?: HK_SYNC_FRAGMENT;
   const bool has_clear = hk_render_has_clear(render);
   cmd->sync_scope = clear_scope;
   cmd->merge_move_stage = 0;

   if (has_clear) {
      if (cmd->current_cs.cs) {
         hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
         hk_cmd_buffer_end_compute(cmd);
      }
      struct hk_sync_event pre = {
         .stream = HK_SYNC_NONE,
         .src = clear_scope,
         .dst = clear_scope,
      };
      (void)hk_cmd_sync_append_event(cmd, pre);
   }

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      clear_attachment_as_image(cmd, render, &render->color_att[i], ~0);
   }

   clear_attachment_as_image(cmd, render, &render->depth_att,
                             VK_IMAGE_ASPECT_DEPTH_BIT);

   clear_attachment_as_image(cmd, render, &render->stencil_att,
                             VK_IMAGE_ASPECT_STENCIL_BIT);

   if (has_clear) {
      if (cmd->current_cs.cs) {
         hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
         hk_cmd_buffer_end_compute(cmd);
      }
      struct hk_sync_event post = {
         .stream = HK_SYNC_NONE,
         .src = clear_scope,
         .dst = clear_scope,
      };
      (void)hk_cmd_sync_append_event(cmd, post);
   }

   cmd->merge_move_stage = saved_move;
   cmd->sync_scope = saved_scope;

   /* If the drawless render pass had an end timestamp, transfer it to a
    * compute control stream so the firmware still writes it (even if there
    * were no clears to convert).
    */
   if (cs->timestamp.end.handle) {
      if (cmd->current_cs.cs && cmd->current_cs.cs->timestamp.end.handle) {
         cmd->current_cs.cs->end_reason = HK_CS_END_QUERY;
         hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.cs);
      }

      struct hk_cs *ts_cs = hk_cmd_buffer_get_cs_general(
         cmd, &cmd->current_cs.cs, true, HK_SYNC_ALL);
      if (ts_cs) {
         ts_cs->timestamp.end = cs->timestamp.end;
         if (ts_cs->stats.cmds == 0)
            hk_emit_timestamp_nop(cmd, HK_SYNC_ALL);

         /* If a post-graphics stream exists (e.g., a second timestamp write
          * inside this render pass copying from cs->timestamp.end), place
          * ts_cs ahead of post_gfx. Both carry HK_SYNC_ALL events (post_gfx's
          * event is emitted when the render closes), so post_gfx waits on ts_cs.
          */
         if (cmd->current_cs.post_gfx) {
            list_del(&ts_cs->node);
            list_addtail(&ts_cs->node, &cmd->current_cs.post_gfx->node);
         }

         /* Flush and close ts_cs immediately so the firmware receives the
          * required end-of-stream cache drain and later compute work cannot
          * merge onto or delay the timestamp write.
          */
         ts_cs->end_reason = HK_CS_END_QUERY;
         hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.cs);
      }
   }

destroy_cs:
   /* Remove the VDM control stream from the command buffer, now that it is
    * replaced by equivalent other operations.
    */
   list_del(&cs->node);
   *util_dynarray_element(&cmd->sync_remap, uint32_t, cs->sync_id) = HK_SYNC_NONE;
   hk_sync_remap_first_event(cmd->sync_first_event.data, cs->sync_id,
                             HK_SYNC_NONE);
   hk_cs_destroy(cs);
}
