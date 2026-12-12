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
#include "hk_image_hazard.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_rt_pipeline.h"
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
      &cmd->sync_remap, &cmd->ops, &cmd->rp_ops,
      &cmd->feedback_raw, &cmd->cdm_narrow_barriers,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(arrays); ++i)
      util_dynarray_fini(arrays[i]);
   for (unsigned i = 0; i < HK_TESS_BATCH_LANES; ++i)
      util_dynarray_fini(&cmd->tess_batch.lane[i]);
   util_dynarray_fini(&cmd->tess_batch.fold);
   _mesa_set_destroy(cmd->apple9_pinned, NULL);
   cmd->apple9_pinned = NULL;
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
   hk_descriptor_state_fini(cmd, &cmd->state.rt.descriptors);

   hk_cmd_free_ops(cmd);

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
   util_dynarray_clear(&cmd->sync_remap);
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
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->ops = UTIL_DYNARRAY_INIT;
   cmd->rp_ops = UTIL_DYNARRAY_INIT;
   cmd->current_cdm_op_idx = UINT32_MAX;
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
   cmd->current_cdm_op_idx = UINT32_MAX;
   cmd->cdm_move_stage = 0;
   cmd->emitting = false;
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

struct hk_cdm_caps
hk_cdm_caps_for_chip(enum agx_chip chip)
{
   static const struct hk_cdm_caps caps[] = {
      [AGX_CHIP_G16G] = {
         .narrow_junction = true,
         .fixed_alias_drain = true,
      },
   };

   return (unsigned)chip < ARRAY_SIZE(caps) ? caps[chip] : (struct hk_cdm_caps){0};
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
    *   0 = same-VA compute barrier
    *   1 = fixed-mapping VA-alias drain
    *   2 = full agx_cdm_barrier (sparse page rebinds, RO shadow, non-G16G) */
   const bool drain_aliases = hk_cdm_can_drain_aliases(dev);
   const uint32_t target_level = drain_aliases ? 1u : 2u;
   if (!cmd->cdm_narrow_barriers.size ||
       __atomic_load_n(&cmd->cdm_narrow_upgraded, __ATOMIC_ACQUIRE) >= target_level)
      return;

   uint32_t alias_barrier = agx_apple9_compute_barrier_word(true);
   if (!drain_aliases)
      agx_cdm_barrier(&alias_barrier, dev->dev.chip);
   util_dynarray_foreach(&cmd->cdm_narrow_barriers, uint32_t *, word) {
      __atomic_store_n(*word, alias_barrier, __ATOMIC_RELAXED);
   }
   __atomic_store_n(&cmd->cdm_narrow_upgraded, target_level, __ATOMIC_RELEASE);
}

bool
hk_cdm_junction_barrier(const struct hk_device *dev, const struct hk_cs *a,
                        const struct hk_cs *b, const void *end, uint32_t *word)
{
   /* The compute-only barrier orders every same-VA shader-to-shader
    * dependency and makes its writes visible, so a junction followed by
    * compute in the same firmware command needs no drain. Consumers outside
    * it run in later commands, behind the merged stream's own final flush, so
    * b must end in one: a stream with nothing to flush (e.g. holding only a
    * compute timestamp) would leave the narrowed junction as the last flush,
    * and without the drain the end timestamp never lands. The CDM fetches
    * indirect grids itself, and cross-VA aliases of the same physical memory
    * need the bit-4 cache drain on G16G fixed-mapping aliases (or full flush
    * for sparse page rebinds / RO shadow / other chips) because Apple9's
    * shader cache is virtually tagged.
    */
   if (!a->end_flush || !b->end_flush ||
       (const uint8_t *)a->end_flush + AGX_CDM_BARRIER_LENGTH != end ||
       b->head_indirect || a->meta || b->meta || a->uses_rt || b->uses_rt ||
       !hk_cdm_caps_for_chip(dev->dev.chip).narrow_junction)
      return false;

   const bool alias = hk_device_has_va_alias(dev);
   if (alias && !hk_cdm_can_drain_aliases(dev))
      return false;

   *word = agx_apple9_compute_barrier_word(alias);
   return true;
}

void
hk_cs_merge_cdm(struct hk_cs *a, const struct hk_cs *b,
                const struct hk_device *dev)
{
   assert(a->type == HK_CS_CDM && b->type == HK_CS_CDM);
   assert(a->cmd == b->cmd);
   assert(!a->timestamp.end.handle);

   if (hk_cdm_junction_barrier(dev, a, b, a->current, a->end_flush))
      hk_cmd_record_narrow_cdm_barrier(a->cmd, a->end_flush);

   /* Prefer inline copy when b is single-chunk and fits in a's remaining tail:
    * avoids a GPU stream-link jump and keeps !a->stream_linked so the merged
    * CDM can still inter-CB merge cleanly without mutating CB BOs. */
   const uint8_t *b_start = b->start;
   const uint8_t *b_cur = b->current;
   const size_t b_len = (size_t)(b_cur - b_start);
   if (!b->stream_linked &&
       (size_t)((uint8_t *)a->end - (uint8_t *)a->current) >=
          b_len + HK_CDM_TAIL_RESERVE) {
      uint8_t *dst = a->current;
      memcpy(dst, b_start, b_len);
      util_dynarray_foreach(&a->cmd->cdm_narrow_barriers, uint32_t *, p) {
         if ((uint8_t *)*p >= b_start && (uint8_t *)*p < b_cur)
            *p = (uint32_t *)(dst + ((uint8_t *)*p - b_start));
      }
      if (b->end_flush && (uint8_t *)b->end_flush >= b_start &&
          (uint8_t *)b->end_flush < b_cur)
         a->end_flush =
            (uint32_t *)(dst + ((uint8_t *)b->end_flush - b_start));
      else
         a->end_flush = b->end_flush;
      a->current = dst + b_len;
      if (!a->stream_linked)
         a->root_size = (uint8_t *)a->current - (uint8_t *)a->start;
   } else {
      agx_cdm_jump(a->current, b->addr);
      a->chunk = b->chunk;
      a->current = b->current;
      a->end = b->end;
      a->stream_linked = true;
      a->end_flush = b->end_flush;
   }

   a->timestamp = b->timestamp;
   a->uses_neural |= b->uses_neural;
   a->uses_rt |= b->uses_rt;
   a->rt_instanced |= b->rt_instanced;

   a->stats.calls += b->stats.calls;
   a->stats.cmds += b->stats.cmds;
   a->stats.flushes += b->stats.flushes;
   a->stats.merged++;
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
   if (cmd->sync_events.size > UINT_MAX - 2 * sizeof(struct hk_sync_event) ||
       cmd->sync_remap.size > UINT_MAX - sizeof(uint32_t) ||
       !util_dynarray_ensure_cap(&cmd->sync_events,
                                 cmd->sync_events.size +
                                    2 * sizeof(struct hk_sync_event)) ||
       !util_dynarray_ensure_cap(&cmd->sync_remap,
                                 cmd->sync_remap.size + sizeof(uint32_t))) {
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

   assert(cmd->current_cs.gfx == NULL && cmd->current_cs.pre_gfx == NULL &&
          "must end rendering before ending the command buffer");

   perf_debug(cmd, "End command buffer");
   hk_cmd_optimize_and_emit(cmd);
   if (vk_command_buffer_has_error(&cmd->vk)) {
      cmd->emitting = false;
      return vk_command_buffer_end(&cmd->vk);
   }

   cmd->emitting = true;
   hk_flush_query_writes(cmd);
   if (vk_command_buffer_has_error(&cmd->vk)) {
      cmd->emitting = false;
      return vk_command_buffer_end(&cmd->vk);
   }
   hk_make_render_writes_available(cmd);
   hk_cs_end_hint(cmd, HK_CS_END_CMDBUF);
   hk_cmd_buffer_end_compute(cmd);
   hk_cs_end_hint(cmd, HK_CS_END_CMDBUF);
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
   cmd->emitting = false;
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

   struct hk_sync_event *slot =
      util_dynarray_grow(&cmd->sync_events, struct hk_sync_event, 1);
   if (!slot) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   *slot = (struct hk_sync_event){.stream = cs->sync_id, .dst = stages};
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
hk_cmd_sync_barrier_group(struct hk_cmd_buffer *cmd,
                          VkPipelineStageFlags2 src, VkPipelineStageFlags2 dst,
                          VkAccessFlags2 src_access, VkAccessFlags2 dst_access,
                          uint32_t group)
{
   if (!cmd->emitting) {
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = src,
         .srcAccessMask = src_access,
         .dstStageMask = dst,
         .dstAccessMask = dst_access,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      hk_cmd_record_dependency(cmd, &dep);
      return;
   }

   unsigned src_stages = hk_sync_stage_mask(src, true);
   unsigned dst_stages = hk_sync_stage_mask(dst, false);
   if (cmd->in_meta) {
      src_stages = src_stages ? HK_SYNC_ALL : 0;
      dst_stages = dst_stages ? HK_SYNC_ALL : 0;
   }

   if (cmd->current_cs.cs) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_compute(cmd);
   }

   struct hk_sync_event event = {
      .stream = HK_SYNC_NONE,
      .src = src_stages,
      .dst = dst_stages,
      .barrier_group = group,
      .att_only = !cmd->in_meta &&
                  !hk_reads_input_attachments(dst, dst_access) &&
                  hk_barrier_is_attachment_only(src, dst, src_access,
                                                dst_access) &&
                  !(dst & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT),
   };
   (void)hk_cmd_sync_append_event(cmd, event);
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
   if (cmd->current_cs.cs) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_compute(cmd);
   }

   if (!cmd->emitting) {
      unsigned ordered = src_stages | dst_stages;
      if (cmd->sync_fallback ||
          (cmd->current_cs.gfx && (cmd->current_cs.gfx->sync_stages & ordered))) {
         hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
         hk_cmd_finish_render_chunk(cmd, false);
      }
      struct hk_cmd_op *slot = util_dynarray_grow(&cmd->ops, struct hk_cmd_op, 1);
      if (!slot) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      *slot = (struct hk_cmd_op){
         .type = HK_OP_BARRIER,
         .barrier = {
            .kind = HK_BARRIER_INTERNAL,
            .internal_src = src_stages,
            .internal_dst = dst_stages,
         },
      };
      return;
   }

   struct hk_sync_event event = {
      .stream = HK_SYNC_NONE,
      .src = src_stages,
      .dst = dst_stages,
      .barrier_group = 0,
   };
   (void)hk_cmd_sync_append_event(cmd, event);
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

   hk_apple9_end_native_batch(cmd);
   perf_debug(cmd, "Pipeline barrier");
   hk_cmd_record_dependency(cmd, pDependencyInfo);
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

   if (pBindDescriptorSetsInfo->stageFlags & HK_RT_STAGES) {
      hk_bind_descriptor_sets(cmd, &cmd->state.rt.descriptors,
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
      cmd->state.rt.descriptors.descriptor_buffers[i] = pBindingInfos[i].address;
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
   if (pInfo->stageFlags & HK_RT_STAGES)
      hk_set_descriptor_buffer_offsets(&cmd->state.rt.descriptors, pInfo);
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
   assert(set_layout->embedded_samplers.size);
   uint64_t addr = set_layout->embedded_samplers.addr;
   if (pInfo->stageFlags & HK_GRAPHICS_STAGES)
      hk_bind_descriptor_memory(&cmd->state.gfx.descriptors, pInfo->set, addr);
   if (pInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      hk_bind_descriptor_memory(&cmd->state.cs.descriptors, pInfo->set, addr);
   if (pInfo->stageFlags & HK_RT_STAGES)
      hk_bind_descriptor_memory(&cmd->state.rt.descriptors, pInfo->set, addr);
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

   if (pPushConstantsInfo->stageFlags & HK_RT_STAGES)
      hk_push_constants(cmd, &cmd->state.rt.descriptors, pPushConstantsInfo);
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

   if (pPushDescriptorSetInfo->stageFlags & HK_RT_STAGES) {
      hk_push_descriptor_set(cmd, &cmd->state.rt.descriptors,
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

   if (bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
      const struct hk_api_shader *shader =
         cmd->state.rt.pipeline ? cmd->state.rt.pipeline->shader : NULL;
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

   if (agx_is_indirect(grid) && agx_is_apple10(&dev->dev) && !cs->stats.cmds) {
      libagx_compute_boundary(cmd, agx_1d(1), barrier, 0);
      cs = hk_cmd_buffer_get_cs_general(
         cmd, target, true, cmd->sync_scope ?: HK_SYNC_ALL);
      if (!cs)
         return;
   }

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

   if (agx_is_apple10(&hk_cmd_buffer_device(cmd)->dev)) {
      struct agx_ptr state =
         hk_pool_context_alloc(cmd, AGX_APPLE9_G17G_PREFIX_STATE_SIZE, 64);
      if (state.cpu && state.gpu >= AGX_APPLE9_RENDER_CONTEXT_BASE &&
          state.gpu - AGX_APPLE9_RENDER_CONTEXT_BASE <= UINT32_MAX &&
          hk_ensure_cs_has_space(cmd, cs, AGX_APPLE9_G17G_PREFIX_BYTES)) {
         cs->current = agx_apple9_emit_g17g_stream_prefix(
            cs->current, state.cpu,
            (uint32_t)(state.gpu - AGX_APPLE9_RENDER_CONTEXT_BASE));
      } else {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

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
