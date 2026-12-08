/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_query_pool.h"

#include "agx_compile.h"
#include "agx_hw.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_shader.h"

#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "vk_common_entrypoints.h"

#include "gravity/lib/agx_bo.h"
#include "gravity/libcl/libagx.h"
#include "gravity/libcl/query.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#include "drm-uapi/asahi_drm.h"
#include "util/os_time.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

struct hk_query_report {
   uint64_t value;
};

static inline bool
hk_has_available(const struct hk_query_pool *pool)
{
   return pool->has_available;
}

static uint32_t
hk_reports_per_query(struct hk_query_pool *pool)
{
   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION:
   case VK_QUERY_TYPE_TIMESTAMP:
   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT:
   case VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR:
      return 1;
   case VK_QUERY_TYPE_PIPELINE_STATISTICS:
      return util_bitcount(pool->vk.pipeline_statistics);
   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
      // Primitives succeeded and primitives needed
      return 2;
   default:
      UNREACHABLE("Unsupported query type");
   }
}

static void
hk_flush_if_timestamp(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool)
{
   /* Only end streams that have a pending timestamp write targeting this pool
    * (or graphics post_gfx timestamp copies), avoiding splits on unrelated
    * open compute or graphics streams.
    */
   if (pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP) {
      if (cmd->current_cs.gfx &&
          (cmd->current_cs.gfx->timestamp.end.handle == pool->handle ||
           cmd->current_cs.post_gfx != NULL)) {
         perf_debug(cmd, "Flushing gfx for timestamp copy");
         hk_cs_end_hint(cmd, HK_CS_END_QUERY);
         hk_cmd_buffer_end_graphics(cmd);
      }
      if (cmd->current_cs.cs &&
          cmd->current_cs.cs->timestamp.end.handle == pool->handle) {
         perf_debug(cmd, "Flushing compute for timestamp copy");
         hk_cs_end_hint(cmd, HK_CS_END_QUERY);
         hk_cmd_buffer_end_compute(cmd);
      }
   }
}

static uint64_t
hk_query_available_addr(struct hk_query_pool *pool, uint32_t query)
{
   assert(hk_has_available(pool));
   assert(query < pool->vk.query_count);
   return pool->bo->va->addr + query * sizeof(uint32_t);
}

static uint32_t *
hk_query_available_map(struct hk_query_pool *pool, uint32_t query)
{
   assert(hk_has_available(pool));
   assert(query < pool->vk.query_count);
   return (uint32_t *)agx_bo_map(pool->bo) + query;
}

static uint64_t
hk_query_offset(struct hk_query_pool *pool, uint32_t query)
{
   assert(query < pool->vk.query_count);
   return pool->query_start + (uint64_t)query * pool->query_stride;
}

static uint64_t
hk_query_report_addr(struct hk_query_pool *pool,
                     uint32_t query)
{
   return pool->bo->va->addr + hk_query_offset(pool, query);
}

void
hk_query_pool_get_addrs(struct hk_query_pool *pool, uint32_t query,
                        uint64_t *report, uint64_t *avail)
{
   *report = hk_query_report_addr(pool, query);
   *avail = hk_query_available_addr(pool, query);
}

static struct hk_query_report *
hk_query_report_map(struct hk_query_pool *pool,
                    uint32_t query)
{
   return (void *)((char *)agx_bo_map(pool->bo) +
                   hk_query_offset(pool, query));
}

void
hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   /* As soon as we mark a query available, it needs to be available system
    * wide, otherwise a CPU-side get result can query. As such, we cache flush
    * before and then let coherency works its magic. Without this barrier, we
    * get flakes in
    *
    * dEQP-VK.query_pool.occlusion_query.get_results_conservative_size_64_wait_query_without_availability_draw_triangles_discard
    */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH))
      return;
   hk_cdm_cache_flush(dev, cs);

   perf_debug(cmd, "Queued writes");

   uint64_t params =
      hk_pool_upload(cmd, cs->imm_writes.data, cs->imm_writes.size, 16);

   uint32_t count =
      util_dynarray_num_elements(&cs->imm_writes, struct libagx_imm_write);
   assert(count > 0);

   libagx_write_u32s(cmd, agx_1d(count), AGX_BARRIER_ALL | AGX_POSTGFX, params);
}

void
hk_queue_write(struct hk_cmd_buffer *cmd, uint64_t address, uint32_t value,
               bool after_gfx, bool flush)
{
   unsigned scope = cmd->sync_scope ?: HK_SYNC_ALL;
   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(
      cmd, after_gfx ? &cmd->current_cs.post_gfx : &cmd->current_cs.cs, true,
      scope);
   if (!cs)
      return;

   /* TODO: Generalize this mechanism suitably */
   if (after_gfx) {
      struct libagx_imm_write imm = {.address = address, .value = value};

      if (!cs->imm_writes.data) {
         cs->imm_writes = UTIL_DYNARRAY_INIT;
      }

      util_dynarray_append(&cs->imm_writes, imm);
      return;
   }

   /* As soon as we mark a query available or signal a host-visible event,
    * prior GPU writes need to be visible system wide. Resetting an event does
    * not publish GPU memory writes to host and skips this flush.
    */
   if (flush) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (!hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH))
         return;
      hk_cdm_cache_flush(dev, cs);
   }

   perf_debug(cmd, "Queued write");
   libagx_write_u32(cmd, agx_1d(1), AGX_BARRIER_ALL, address, value);
}

/* Apply queued query counter increments, then mark their queries available.
 * Called outside rendering wherever queries can next be observed: resets,
 * copies and the end of the command buffer.
 */
void
hk_flush_query_writes(struct hk_cmd_buffer *cmd)
{
   unsigned accums = util_dynarray_num_elements(&cmd->occlusion_accum,
                                                struct libagx_occlusion_accum);
   unsigned adds =
      util_dynarray_num_elements(&cmd->query_adds, struct libagx_imm_write);
   unsigned writes =
      util_dynarray_num_elements(&cmd->query_writes, struct libagx_imm_write);

   if (!accums && !adds && !writes)
      return;

   /* Deferred query results and availability come from graphics work and write
    * exclusively to private hk_query_pool::bo allocations. Order them after
    * prior graphics in the private HK_SYNC_QUERY domain so unrelated compute
    * is not stalled and later VDM renders are not serialized behind an earlier
    * frame's query-availability flush via public ALL_COMMANDS/TRANSFER
    * barriers. Host waits/queries are covered by queue->drm.syncobj /
    * cdm_unwaited, and GPU query copy/reset commands run in FIFO order on CDM.
    */
   hk_cmd_sync_internal_barrier(cmd, HK_SYNC_GRAPHICS, HK_SYNC_QUERY);

   unsigned saved_scope = cmd->sync_scope;
   cmd->sync_scope = HK_SYNC_QUERY;

   if (accums) {
      struct hk_cs *cs = hk_cmd_buffer_get_cs_general(
         cmd, &cmd->current_cs.cs, true, HK_SYNC_QUERY);
      if (cs && hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH)) {
         /* The segments were written by rendering that has to complete. */
         hk_cdm_cache_flush(hk_cmd_buffer_device(cmd), cs);
         uint64_t params = hk_pool_upload(cmd, cmd->occlusion_accum.data,
                                          cmd->occlusion_accum.size, 16);
         libagx_accumulate_occlusion(cmd, agx_1d(1), AGX_BARRIER_ALL, params,
                                     accums);
      }
   }

   if (adds) {
      uint64_t params = hk_pool_upload(cmd, cmd->query_adds.data,
                                       cmd->query_adds.size, 16);
      libagx_add_u32s(cmd, agx_1d(1), AGX_BARRIER_ALL, params, adds);
   }

   if (writes) {
      struct hk_cs *cs = hk_cmd_buffer_get_cs_general(
         cmd, &cmd->current_cs.cs, true, HK_SYNC_QUERY);
      if (cs && hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH)) {
         /* Results must be visible system-wide once marked available, as in
          * hk_dispatch_imm_writes. */
         hk_cdm_cache_flush(hk_cmd_buffer_device(cmd), cs);
         uint64_t params = hk_pool_upload(cmd, cmd->query_writes.data,
                                          cmd->query_writes.size, 16);
         libagx_write_u32s(cmd, agx_1d(writes), AGX_BARRIER_ALL, params);
      }
   }

   cmd->sync_scope = saved_scope;

   util_dynarray_clear(&cmd->occlusion_accum);
   util_dynarray_clear(&cmd->query_adds);
   util_dynarray_clear(&cmd->query_writes);
}

/* Select the visibility slot for the next draw. Each control stream counts
 * into its own segment slots; a segment is added into every occlusion query
 * that was active while it counted when the queries are next observed. A
 * counting segment also serves non-precise queries, which only need a nonzero
 * result. Returns the control stream, which changes if this one ran out of
 * segment slots.
 */
struct hk_cs *
hk_occlusion_prepare_draw(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   if (gfx->occlusion.segment_dirty) {
      gfx->occlusion.segment_dirty = false;
      gfx->occlusion.segment_mode = AGX_VISIBILITY_MODE_NONE;

      if (gfx->occlusion.active_count) {
         if (cs->occlusion_segments == HK_OCCLUSION_SEGMENTS) {
            perf_debug(cmd, "Splitting control stream for occlusion segments");
            hk_cs_end_hint(cmd, HK_CS_END_QUERY);
            hk_cmd_buffer_end_graphics(cmd);
            cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
            if (!cs)
               return NULL;
            gfx->occlusion.segment_dirty = false;
         }

         if (!cs->occlusion_base) {
            size_t size = HK_OCCLUSION_SEGMENTS * sizeof(uint64_t);
            struct agx_ptr slots = hk_pool_alloc(cmd, size, 64);
            if (!slots.cpu)
               return cs;
            if (agx_is_apple10(&hk_cmd_buffer_device(cmd)->dev)) {
               /* Visibility adds to the destination. Clear the slots at
                * execution so resubmitting the buffer starts at zero. */
               libagx_fill(cmd, agx_1d(size / sizeof(uint32_t)),
                           AGX_BARRIER_ALL | AGX_PREGFX, slots.gpu, 0);
            } else {
               memset(slots.cpu, 0, size);
            }
            cs->occlusion_base = slots.gpu;
         }

         unsigned segment = cs->occlusion_segments++;
         bool precise = false;
         for (unsigned i = 0; i < gfx->occlusion.active_count; ++i) {
            struct libagx_occlusion_accum accum = {
               .src = cs->occlusion_base + segment * sizeof(uint64_t),
               .dst = gfx->occlusion.active[i].report,
            };
            util_dynarray_append(&cmd->occlusion_accum, accum);
            precise |= gfx->occlusion.active[i].precise;
         }

         gfx->occlusion.index = segment;
         gfx->occlusion.segment_mode = precise ? AGX_VISIBILITY_MODE_COUNTING
                                               : AGX_VISIBILITY_MODE_BOOLEAN;
         gfx->dirty |= HK_DIRTY_OCCLUSION;
      }
   }

   enum agx_visibility_mode mode =
      gfx->occlusion.paused ? AGX_VISIBILITY_MODE_NONE
                            : gfx->occlusion.segment_mode;
   if (mode != gfx->occlusion.mode) {
      gfx->occlusion.mode = mode;
      gfx->dirty |= HK_DIRTY_OCCLUSION;
   }
   return cs;
}

static void
emit_zero_queries(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                  uint32_t first_index, uint32_t num_queries,
                  bool set_available)
{
   perf_debug(cmd, "Query pool zero");

   struct libagx_reset_query_args info = {
      .availability = hk_has_available(pool) ? pool->bo->va->addr : 0,
      .results = pool->bo->va->addr + pool->query_start,

      .first_query = first_index,
      .reports_per_query = hk_reports_per_query(pool),
      .set_available = set_available,
   };

   libagx_reset_query_struct(cmd, agx_1d(num_queries), AGX_BARRIER_ALL, info);
}

static void
host_zero_queries(struct hk_device *dev, struct hk_query_pool *pool,
                  uint32_t first_index, uint32_t num_queries,
                  bool set_available)
{
   for (uint32_t i = 0; i < num_queries; i++) {
      struct hk_query_report *reports =
         hk_query_report_map(pool, first_index + i);

      uint64_t value = 0;
      if (hk_has_available(pool)) {
         uint32_t *available = hk_query_available_map(pool, first_index + i);
         *available = set_available;
      } else {
         value = set_available ? 0 : LIBAGX_QUERY_UNAVAILABLE;
      }

      for (unsigned j = 0; j < hk_reports_per_query(pool); ++j) {
         reports[j].value = value;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateQueryPool(VkDevice device, const VkQueryPoolCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_query_pool *pool;

   bool timestamp = pCreateInfo->queryType == VK_QUERY_TYPE_TIMESTAMP;

   pool =
      vk_query_pool_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*pool));
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   pool->has_available = !timestamp || agx_is_apple10(&dev->dev);

   /* We place the availability first and then data. Occlusion queries are
    * accumulated into pool->bo by compute (ISP writes cs->occlusion_base), so
    * pool->bo needs neither page alignment nor an uncached CPU mapping. */
   pool->query_start = 0;
   if (hk_has_available(pool)) {
      pool->query_start = align64((uint64_t)pool->vk.query_count * sizeof(uint32_t),
                                  sizeof(struct hk_query_report));
   }

   uint32_t reports_per_query = hk_reports_per_query(pool);
   pool->query_stride = reports_per_query * sizeof(struct hk_query_report);

   if (pool->vk.query_count > 0) {
      uint64_t bo_size = pool->query_start +
                         (uint64_t)pool->query_stride * pool->vk.query_count;

      enum agx_bo_flags flags = AGX_BO_WRITEBACK;
      /* The kernel requires that timestamp buffers are SHARED. */
      if (timestamp)
         flags |= AGX_BO_SHARED;

      /* G16 firmware writes timestamps through an uncached mapping, which
       * does not snoop CPU caches. Keep the CPU view uncached too, so reset
       * values cannot linger in a cache line over the firmware's write.
       */
      if (timestamp)
         flags &= ~AGX_BO_WRITEBACK;

      pool->bo = agx_bo_create(&dev->dev, bo_size, 0, flags, "Query pool");
      if (!pool->bo) {
         hk_DestroyQueryPool(device, hk_query_pool_to_handle(pool), pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      /* Timestamp buffers must be explicitly bound as such before we can use
       * them.
       */
      if (timestamp) {
         int ret = agx_bind_timestamps(&dev->dev, pool->bo, &pool->handle);
         if (ret) {
            hk_DestroyQueryPool(device, hk_query_pool_to_handle(pool),
                                pAllocator);
            return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }

         assert(pool->handle && "handles are nonzero");
      }
   }

   if (pCreateInfo->flags & VK_QUERY_POOL_CREATE_RESET_BIT_KHR)
      host_zero_queries(dev, pool, 0, pool->vk.query_count, false);

   *pQueryPool = hk_query_pool_to_handle(pool);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyQueryPool(VkDevice device, VkQueryPool queryPool,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   if (!pool)
      return;

   if (pool->handle)
      dev->dev.ops.bo_unbind_object(&dev->dev, pool->handle);

   agx_bo_unreference(&dev->dev, pool->bo);
   vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
hk_ResetQueryPool(VkDevice device, VkQueryPool queryPool, uint32_t firstQuery,
                  uint32_t queryCount)
{
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   VK_FROM_HANDLE(hk_device, dev, device);

   host_zero_queries(dev, pool, firstQuery, queryCount, false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                     uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_cmd_note_use(cmd, HK_USE_MERGE_FENCE, NULL, NULL, NULL, NULL);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   hk_flush_if_timestamp(cmd, pool);
   hk_flush_query_writes(cmd);

   /* Vulkan guarantees an implicit execution dependency from
    * vkCmdResetQueryPool to subsequent queries/timestamps on either engine
    * without an API barrier, so keep emit_zero_queries() in HK_SYNC_ALL.
    */
   perf_debug(cmd, "Reset query pool");
   emit_zero_queries(cmd, pool, firstQuery, queryCount, false);
}

void
hk_emit_timestamp_nop(struct hk_cmd_buffer *cmd, unsigned scope)
{
   unsigned saved_scope = cmd->sync_scope;
   cmd->sync_scope = scope;
   libagx_timestamp_nop(cmd, agx_1d(1), 0, 0);
   cmd->sync_scope = saved_scope;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdWriteTimestamp2(VkCommandBuffer commandBuffer,
                      VkPipelineStageFlags2 stage, VkQueryPool queryPool,
                      uint32_t query)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_apple9_end_native_batch(cmd);
   unsigned stage_mask = hk_sync_stage_mask(stage, true);
   if (!cmd->rendering)
      hk_cmd_note_timestamp_use(cmd, stage_mask);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   uint64_t report_addr = hk_query_report_addr(pool, query);
   bool after_gfx = cmd->current_cs.gfx != NULL;
   const bool g17g = agx_is_apple10(&hk_cmd_buffer_device(cmd)->dev);

   /* A G17G render has one firmware end stamp, written asynchronously as the
    * render completes; later work in the same submission is not ordered after
    * that write. Split the render into a new control stream for additional
    * timestamps rather than copying an earlier stamp in post-graphics compute.
    */
   if (g17g && after_gfx && cmd->current_cs.gfx->timestamp.end.addr) {
      perf_debug(cmd, "Splitting render for timestamp");
      hk_cs_end_hint(cmd, HK_CS_END_RENDER_SPLIT);
      hk_cmd_buffer_end_graphics(cmd);
      if (!hk_cmd_buffer_get_cs(cmd, false /* compute */))
         return;
   }

   /* When writing timestamps for compute, we split the control stream at each
    * write. This ensures we never need to copy compute timestamps, which would
    * require an extra control stream anyway. Unlike graphics, splitting compute
    * control streams is inexpensive so there's not a strong performance reason
    * to do otherwise. Finally, batching multiple timestamp writes (like we do
    * for graphics) would destroy the ability to profile individual compute
    * dispatches. While that's allowed by the Vulkan spec, it's pretty mean to
    * apps. So.. don't do that.
    */
   if (!after_gfx && cmd->current_cs.cs &&
       cmd->current_cs.cs->timestamp.end.addr) {

      perf_debug(cmd, "Splitting for compute timestamp");
      hk_cs_end_hint(cmd, HK_CS_END_QUERY);
      hk_cmd_buffer_end_compute(cmd);
   }

   unsigned ts_scope = HK_SYNC_ALL;
   if (after_gfx) {
      if (stage_mask && !(stage_mask & ~(HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT)))
         ts_scope = HK_SYNC_GRAPHICS;
      else if (stage_mask == HK_SYNC_ALL || (stage_mask & HK_SYNC_TRANSFER))
         /* An in-render ALL_COMMANDS / BOTTOM_OF_PIPE / TRANSFER timestamp
          * executes on VDM and must also wait on private HK_SYNC_QUERY CDM
          * flushes so it cannot become visible before earlier queries complete.
          */
         ts_scope = HK_SYNC_ALL_DOMAINS;
      cmd->state.gfx.render.ts_stages |= stage_mask;
      cmd->state.gfx.render.ts_scope |= ts_scope;
   } else {
      const unsigned compute = HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT;
      if (stage_mask && !(stage_mask & ~compute)) {
         /* Preserve vkCmdWriteTimestamp2's implicit execution dependency on
          * earlier compute work even when the producer stream was already
          * closed (e.g., split for a prior timestamp).
          */
         hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, 0);
         ts_scope = HK_SYNC_COMPUTE;
      } else if (stage_mask == HK_SYNC_TRANSFER) {
         hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_ACCESS_2_TRANSFER_READ_BIT);
         ts_scope = HK_SYNC_TRANSFER;
      }
   }

   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(
      cmd, after_gfx ? &cmd->current_cs.gfx : &cmd->current_cs.cs, !after_gfx,
      ts_scope);
   if (!cs)
      return;

   if (cs->timestamp.end.addr) {
      assert(after_gfx && !g17g && "handled above");

      libagx_copy_timestamp(cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_POSTGFX,
                            report_addr, cs->timestamp.end.addr);
   } else {
      cs->timestamp.end = (struct agx_timestamp_req){
         .addr = report_addr,
         .handle = pool->handle,
         .offset_B = hk_query_offset(pool, query),
      };
   }

   if (!after_gfx) {
      /* On Apple9/10 firmware, a CDM control stream with zero compute launches
       * (only a barrier + terminate) does not write timestamp_end unless an
       * earlier launch already ran in the same submission. Emit a minimal
       * 1-thread launch when the stream has no prior dispatches.
       */
      if (cs->stats.cmds == 0) {
         if (g17g) {
            unsigned saved_scope = cmd->sync_scope;
            cmd->sync_scope = ts_scope;
            libagx_compute_boundary(cmd, agx_1d(1), AGX_BARRIER_ALL, 0);
            cmd->sync_scope = saved_scope;
         } else {
            hk_emit_timestamp_nop(cmd, ts_scope);
         }
      }

      /* Close the compute stream right after attaching its end timestamp so
       * subsequent dispatches start in a fresh stream instead of running
       * before this timestamp is written.
       */
      perf_debug(cmd, "Closing compute stream after timestamp");
      hk_cs_end_hint(cmd, HK_CS_END_QUERY);
      hk_cmd_buffer_end_compute(cmd);

      if (g17g) {
         /* Publish the separate availability word in a following stream once
          * firmware has written the timestamp. */
         hk_queue_write(cmd, hk_query_available_addr(pool, query), 1, false,
                        true);
      }

      /* Order later work in the same stage scope after this timestamp stream
       * so paired timestamps around a dispatch serialize cleanly.
       */
      if (ts_scope == HK_SYNC_COMPUTE) {
         hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, 0);
      } else if (ts_scope == HK_SYNC_TRANSFER) {
         hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, 0, 0);
      }
   } else if (g17g) {
      hk_queue_write(cmd, hk_query_available_addr(pool, query), 1, true, true);
   }

   /* From the Vulkan spec:
    *
    *   "If vkCmdWriteTimestamp2 is called while executing a render pass
    *    instance that has multiview enabled, the timestamp uses N consecutive
    *    query indices in the query pool (starting at query) where N is the
    *    number of bits set in the view mask of the subpass the command is
    *    executed in. The resulting query values are determined by an
    *    implementation-dependent choice of one of the following behaviors:"
    *
    * In our case, only the first query is used, so we emit zeros for the
    * remaining queries, as described in the first behavior listed in the
    * Vulkan spec:
    *
    *   "The first query is a timestamp value and (if more than one bit is set
    *   in the view mask) zero is written to the remaining queries."
    */
   if (cmd->state.gfx.render.view_mask != 0) {
      const uint32_t num_queries =
         util_bitcount(cmd->state.gfx.render.view_mask);
      if (num_queries > 1)
         emit_zero_queries(cmd, pool, query + 1, num_queries - 1, true);
   }
}

static void
hk_cmd_begin_end_query(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                       uint32_t query, uint32_t index,
                       VkQueryControlFlags flags, bool end)
{
   bool graphics = false;

   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION: {
      assert(query < pool->vk.query_count);
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      uint64_t report = hk_query_report_addr(pool, query);

      if (end) {
         for (unsigned i = 0; i < gfx->occlusion.active_count; ++i) {
            if (gfx->occlusion.active[i].report == report) {
               gfx->occlusion.active[i] =
                  gfx->occlusion.active[--gfx->occlusion.active_count];
               break;
            }
         }
      } else {
         assert(gfx->occlusion.active_count < HK_MAX_ACTIVE_OCCLUSION_QUERIES);
         if (gfx->occlusion.active_count < HK_MAX_ACTIVE_OCCLUSION_QUERIES) {
            unsigned i = gfx->occlusion.active_count++;
            gfx->occlusion.active[i].report = report;
            gfx->occlusion.active[i].precise =
               flags & VK_QUERY_CONTROL_PRECISE_BIT;
         }
      }

      /* Draws after this count into a new segment of the active set. */
      gfx->occlusion.segment_dirty = true;
      graphics = true;
      break;
   }

   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT: {
      uint64_t addr = hk_query_report_addr(pool, query);
      cmd->state.gfx.xfb_query[index] = end ? 0 : addr;
      break;
   }

   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT: {
      uint64_t addr = hk_query_report_addr(pool, query);
      cmd->state.gfx.pg_query[index] = end ? 0 : addr;
      /* Counting needs a geometry stage; reconsider the passthrough. */
      cmd->state.gfx.shaders_dirty |= BITFIELD_BIT(MESA_SHADER_VERTEX);
      graphics = true;
      break;
   }

   case VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT:
      cmd->state.gfx.mesh_pg_query = end ? 0 : hk_query_report_addr(pool, query);
      graphics = true;
      break;

   case VK_QUERY_TYPE_PIPELINE_STATISTICS: {
      /* Direct draws' input assembly counts belong to the ending query. */
      hk_flush_ia_stats(cmd);
      struct hk_root_descriptor_table *root = &cmd->state.gfx.descriptors.root;
      cmd->state.gfx.descriptors.root_dirty = true;

      /* Later draws must neither change the ended query nor pay for its
       * counters: every enabled statistic costs work per draw or fragment. */
      root->draw.pipeline_stats =
         end ? AGX_SCRATCH_PAGE_ADDRESS : hk_query_report_addr(pool, query);
      root->draw.pipeline_stats_flags = end ? 0 : pool->vk.pipeline_statistics;

      /* XXX: I don't think is correct... when does the query become available
       * exactly?
       */
      graphics = pool->vk.pipeline_statistics &
                 ~VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
      break;
   }

   default:
      UNREACHABLE("Unsupported query type");
   }

   /* We need to set available=1 after the graphics work finishes. Defer that
    * until the query can be observed, so that a query ending in each render
    * pass does not add a compute dispatch between render passes. */
   if (end) {
      perf_debug(cmd, "Query ending, type %u", pool->vk.query_type);
      uint64_t available = hk_query_available_addr(pool, query);
      if (graphics) {
         struct libagx_imm_write write = {.address = available, .value = 1};
         util_dynarray_append(&cmd->query_writes, write);
      } else if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
         /* Order the availability write after any preceding compute counter
          * updates (libagx_increment_cs_invocations), even if the compute
          * stream was closed between dispatch and vkCmdEndQuery.
          */
         hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_ACCESS_2_SHADER_WRITE_BIT,
                             VK_ACCESS_2_SHADER_WRITE_BIT);
         unsigned saved_scope = cmd->sync_scope;
         cmd->sync_scope = HK_SYNC_COMPUTE;
         hk_queue_write(cmd, available, 1, false, true);
         cmd->sync_scope = saved_scope;
      } else {
         hk_queue_write(cmd, available, 1, false, true);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                           uint32_t query, VkQueryControlFlags flags,
                           uint32_t index)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_cmd_note_use(cmd, HK_USE_MERGE_FENCE, NULL, NULL, NULL, NULL);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   hk_cmd_begin_end_query(cmd, pool, query, index, flags, false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                         uint32_t query, uint32_t index)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_cmd_note_use(cmd, HK_USE_MERGE_FENCE, NULL, NULL, NULL, NULL);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   hk_cmd_begin_end_query(cmd, pool, query, index, 0, true);

   /* From the Vulkan spec:
    *
    *   "If queries are used while executing a render pass instance that has
    *    multiview enabled, the query uses N consecutive query indices in
    *    the query pool (starting at query) where N is the number of bits set
    *    in the view mask in the subpass the query is used in. How the
    *    numerical results of the query are distributed among the queries is
    *    implementation-dependent."
    *
    * In our case, only the first query is used, so we emit zeros for the
    * remaining queries.
    */
   if (cmd->state.gfx.render.view_mask != 0) {
      const uint32_t num_queries =
         util_bitcount(cmd->state.gfx.render.view_mask);
      if (num_queries > 1) {
         perf_debug(cmd, "Multiview query zeroing");
         emit_zero_queries(cmd, pool, query + 1, num_queries - 1, true);
      }
   }
}

static bool
hk_query_is_available(struct hk_device *dev, struct hk_query_pool *pool,
                      uint32_t query)
{
   if (hk_has_available(pool)) {
      uint32_t *available = hk_query_available_map(pool, query);
      return p_atomic_read(available) != 0;
   } else {
      const struct hk_query_report *report =
         hk_query_report_map(pool, query);

      return p_atomic_read(&report->value) != LIBAGX_QUERY_UNAVAILABLE;
   }
}

static VkResult
hk_query_wait_for_available(struct hk_device *dev, struct hk_query_pool *pool,
                            uint32_t query)
{
   /* Spin briefly for fast queries, then back off to avoid burning CPU while
    * waiting on long-running or semaphore-delayed work. Poll device status so
    * native GPU faults exit immediately, and keep a generous 30s upper bound
    * so virtio guests (whose fences carry no fault status) still terminate in
    * finite time on device loss. */
   const int64_t abs_timeout_ns =
      os_time_get_absolute_timeout(30ULL * 1000000000ULL);
   unsigned spins = 0;
   int64_t sleep_us = 10;

   for (;;) {
      if (hk_query_is_available(dev, pool, query))
         return VK_SUCCESS;

      VkResult status = vk_device_check_status(&dev->vk);
      if (status != VK_SUCCESS)
         return status;

      if (os_time_get_nano() >= abs_timeout_ns)
         return vk_device_set_lost(&dev->vk, "Query timed out");

      if (spins < 64) {
         spins++;
      } else {
         os_time_sleep(sleep_us);
         if (sleep_us < 1000)
            sleep_us = MIN2(sleep_us * 2, 1000);
      }
   }
}

static void
cpu_write_query_result(void *dst, uint32_t idx, VkQueryResultFlags flags,
                       uint64_t result)
{
   if (flags & VK_QUERY_RESULT_64_BIT) {
      uint64_t *dst64 = dst;
      dst64[idx] = result;
   } else {
      uint32_t *dst32 = dst;
      dst32[idx] = result;
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetQueryPoolResults(VkDevice device, VkQueryPool queryPool,
                       uint32_t firstQuery, uint32_t queryCount,
                       size_t dataSize, void *pData, VkDeviceSize stride,
                       VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   VkResult status = VK_SUCCESS;
   for (uint32_t i = 0; i < queryCount; i++) {
      const uint32_t query = firstQuery + i;

      bool available = hk_query_is_available(dev, pool, query);

      if (!available && (flags & VK_QUERY_RESULT_WAIT_BIT)) {
         status = hk_query_wait_for_available(dev, pool, query);
         if (status != VK_SUCCESS)
            return status;

         available = true;
      }

      bool write_results = available || (flags & VK_QUERY_RESULT_PARTIAL_BIT);

      const struct hk_query_report *src = hk_query_report_map(pool, query);
      assert(i * stride < dataSize);
      void *dst = (char *)pData + i * stride;

      uint32_t reports = hk_reports_per_query(pool);
      if (write_results) {
         for (uint32_t j = 0; j < reports; j++) {
            cpu_write_query_result(dst, j, flags, src[j].value);
         }
      }

      if (!write_results)
         status = VK_NOT_READY;

      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
         cpu_write_query_result(dst, reports, flags, available);
   }

   return status;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                           uint32_t firstQuery, uint32_t queryCount,
                           VkBuffer dstBuffer, VkDeviceSize dstOffset,
                           VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   VK_FROM_HANDLE(hk_buffer, dst_buffer, dstBuffer);

   hk_flush_if_timestamp(cmd, pool);
   hk_flush_query_writes(cmd);

   /* Keep private HK_SYNC_QUERY flushes separate from public HK_SYNC_TRANSFER
    * copies; CDM FIFO order serializes the copy after the flush.
    */
   if (cmd->current_cs.cs && (cmd->current_cs.cs->sync_stages & HK_SYNC_QUERY)) {
      hk_cs_end_hint(cmd, HK_CS_END_QUERY);
      hk_cmd_buffer_end_compute(cmd);
   }

   hk_cmd_note_use(cmd, HK_USE_MERGE_FENCE, NULL, NULL, dst_buffer, NULL);

   /* Query copies may read timestamps or query results without an API barrier
    * (e.g. VK_QUERY_RESULT_WAIT_BIT). Wait on all prior producers before the
    * copy, while tagging the copy itself with HK_SYNC_TRANSFER so unrelated
    * work after the copy is not serialized by HK_SYNC_ALL.
    */
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT,
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_ACCESS_2_TRANSFER_READ_BIT);

   perf_debug(cmd, "Query pool copy");

   struct libagx_copy_query_args info = {
      .availability = hk_has_available(pool) ? pool->bo->va->addr : 0,
      .results = pool->bo->va->addr + pool->query_start,

      .first_query = firstQuery,
      .dst_addr = hk_buffer_address_rw(dst_buffer, dstOffset),
      .dst_stride = stride,
      .reports_per_query = hk_reports_per_query(pool),
      .flags = flags,
   };

   unsigned saved_scope = cmd->sync_scope;
   cmd->sync_scope = HK_SYNC_TRANSFER;
   libagx_copy_query_struct(cmd, agx_1d(queryCount), AGX_BARRIER_ALL, info);
   cmd->sync_scope = saved_scope;
}
