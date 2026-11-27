/* SPDX-License-Identifier: MIT */
#include "../hk_buffer.h"
#include "../hk_cmd_buffer.h"
#include "../hk_cmd_draw_priv.h"
#include "../hk_descriptor_set_layout.h"
#include "../hk_device.h"
#include "../hk_event.h"
#include "../hk_feedback.h"
#include "../hk_gpu_busy.h"
#include "../hk_image.h"
#include "../hk_image_view.h"
#include "../hk_query_pool.h"
#include "../hk_queue.h"
#include "hk-test-tile-helpers.h"
#include "hk_entrypoints.h"
#include "libagx_shaders.h"
#include "nir_builder.h"
#include "query.h"
#include "vk_drm_syncobj.h"

#define CHECK(c)                                                               \
   do {                                                                        \
      if (!(c)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #c);               \
         return 1;                                                             \
      }                                                                        \
   } while (0)

static unsigned precomp_calls;
static enum libagx_program precomp_last_idx;
static enum agx_barrier precomp_last_barrier;
static unsigned precomp_last_scope;
static unsigned precomp_scopes[8];
static VkPipelineStageFlags2 precomp_last_move_stage;
static uint8_t precomp_last_data[128];
static size_t precomp_last_data_size;

static unsigned clear_attachments_calls;

VKAPI_ATTR void VKAPI_CALL
__wrap_hk_CmdClearAttachments(VkCommandBuffer commandBuffer,
                              uint32_t attachmentCount,
                              const VkClearAttachment *pAttachments,
                              uint32_t rectCount, const VkClearRect *pRects);
VKAPI_ATTR void VKAPI_CALL
__wrap_hk_CmdClearAttachments(VkCommandBuffer commandBuffer,
                              uint32_t attachmentCount,
                              const VkClearAttachment *pAttachments,
                              uint32_t rectCount, const VkClearRect *pRects)
{
   (void)attachmentCount;
   (void)pAttachments;
   (void)rectCount;
   (void)pRects;
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   clear_attachments_calls++;
   if (cmd->current_cs.gfx)
      cmd->current_cs.gfx->stats.cmds++;
}

void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   unsigned call_idx = precomp_calls++;
   precomp_last_idx = idx;
   precomp_last_barrier = barrier;
   precomp_last_scope = cmd->sync_scope ?: HK_SYNC_ALL;
   if (call_idx < ARRAY_SIZE(precomp_scopes))
      precomp_scopes[call_idx] = precomp_last_scope;
   precomp_last_move_stage = cmd->merge_move_stage;
   precomp_last_data_size = MIN2(data_size, sizeof(precomp_last_data));
   if (data && precomp_last_data_size)
      memcpy(precomp_last_data, data, precomp_last_data_size);

   struct hk_cs **target = (barrier & AGX_POSTGFX)  ? &cmd->current_cs.post_gfx
                           : (barrier & AGX_PREGFX) ? &cmd->current_cs.pre_gfx
                                                    : &cmd->current_cs.cs;
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, target, true, precomp_last_scope);
   if (cs)
      cs->stats.cmds++;
}

struct recorded_cmd {
   uint16_t cmd_type;
   uint16_t vdm_barrier;
   uint16_t cdm_barrier;
   uint64_t render_flags;
};

struct recorded_slice {
   uint32_t in_sync_count;
   uint32_t out_sync_count;
   uint32_t in_handle;
   uint64_t in_timeline_value;
   uint32_t last_in_handle;
   uint64_t last_in_timeline_value;
   uint32_t out_handle;
   uint64_t out_timeline_value;
   unsigned cmd_count;
   struct recorded_cmd cmds[64];
};

static struct recorded_slice mock_slices[32];
static unsigned mock_slice_count;

struct recorded_transfer {
   uint32_t dst_handle;
   uint64_t dst_point;
   uint32_t src_handle;
   uint64_t src_point;
   unsigned slice_count_before;
};

static struct recorded_transfer mock_transfers[32];
static unsigned mock_transfer_count;

static int mock_transfer_fail_on = -1;
static unsigned mock_transfer_attempts = 0;

static int
mock_syncobj_transfer(struct agx_device *dev, uint32_t dst_handle,
                      uint64_t dst_point, uint32_t src_handle,
                      uint64_t src_point, uint32_t flags)
{
   (void)dev;
   (void)flags;
   unsigned attempt = mock_transfer_attempts++;
   if (mock_transfer_fail_on >= 0 && (int)attempt == mock_transfer_fail_on) {
      errno = EIO;
      return -1;
   }
   if (mock_transfer_count < ARRAY_SIZE(mock_transfers)) {
      mock_transfers[mock_transfer_count] = (struct recorded_transfer){
         .dst_handle = dst_handle,
         .dst_point = dst_point,
         .src_handle = src_handle,
         .src_point = src_point,
         .slice_count_before = mock_slice_count,
      };
   }
   mock_transfer_count++;
   return 0;
}

static int
mock_submit(struct agx_device *dev, struct drm_asahi_submit *submit)
{
   assert(mock_slice_count < ARRAY_SIZE(mock_slices));
   struct recorded_slice *s = &mock_slices[mock_slice_count++];
   memset(s, 0, sizeof(*s));
   s->in_sync_count = submit->in_sync_count;
   s->out_sync_count = submit->out_sync_count;
   const struct drm_asahi_sync *syncs =
      (const struct drm_asahi_sync *)(uintptr_t)submit->syncs;
   if (s->in_sync_count) {
      s->in_handle = syncs[0].handle;
      s->in_timeline_value = syncs[0].timeline_value;
      s->last_in_handle = syncs[s->in_sync_count - 1].handle;
      s->last_in_timeline_value = syncs[s->in_sync_count - 1].timeline_value;
   }
   if (s->out_sync_count) {
      s->out_handle = syncs[s->in_sync_count].handle;
      s->out_timeline_value = syncs[s->in_sync_count].timeline_value;
   }

   const uint8_t *buf = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   uint32_t offs = 0;
   while (offs < submit->cmdbuf_size) {
      const struct drm_asahi_cmd_header *hdr = (const void *)(buf + offs);
      assert(s->cmd_count < ARRAY_SIZE(s->cmds));
      uint64_t render_flags = 0;
      if (hdr->cmd_type == DRM_ASAHI_CMD_RENDER &&
          hdr->size >= sizeof(struct drm_asahi_cmd_render)) {
         const struct drm_asahi_cmd_render *r = (const void *)(hdr + 1);
         render_flags = r->flags;
      }
      s->cmds[s->cmd_count++] = (struct recorded_cmd){
         .cmd_type = hdr->cmd_type,
         .vdm_barrier = hdr->vdm_barrier,
         .cdm_barrier = hdr->cdm_barrier,
         .render_flags = render_flags,
      };
      offs += sizeof(*hdr) + hdr->size;
   }
   assert(offs == submit->cmdbuf_size);
   return 0;
}

static int
mock_submit_fail(struct agx_device *dev, struct drm_asahi_submit *submit)
{
   (void)dev;
   (void)submit;
   errno = EIO;
   return -1;
}

static struct hk_cs *
add_test_cs(struct hk_cmd_buffer *cmd, enum hk_cs_type type, unsigned stages,
            uint8_t *buf, size_t size)
{
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   assert(cs);
   cs->cmd = cmd;
   cs->type = type;
   cs->start = cs->current = buf;
   cs->end = buf + size;
   cs->addr = 0x1000000;
   cs->stats.cmds = 1;
   cs->cr.width = 64;
   cs->cr.height = 64;
   cs->cr.zls_width = 64;
   cs->cr.zls_height = 64;
   cs->cr.layers = 1;
   cs->tib.nr_samples = 1;
   cs->sync_id = util_dynarray_num_elements(&cmd->sync_remap, uint32_t);
   util_dynarray_append(&cmd->sync_remap, cs->sync_id);
   util_dynarray_append(&cmd->sync_first_event, (uint32_t)HK_SYNC_NONE);
   list_addtail(&cs->node, &cmd->control_streams);
   hk_cmd_sync_work(cmd, cs, stages);
   return cs;
}

/* Commit 1A: Hoisted barriers in hk_CmdPipelineBarrier2 must tag barrier_group
 * on the hoisted event(s) at events[merge_event - 1], not on the render event
 * at top_ptr. Two unrelated hoisted barriers in one VkDependencyInfo must not
 * transitively chain.
 */
static int
test_hoisted_barrier_group_tagging(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(dev && cmd);
   dev->dev.chip = AGX_CHIP_G16G;
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   list_inithead(&cmd->control_streams);

   uint8_t buf[256] = {0};
   struct hk_cs *comp = add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   struct hk_cs *gfx = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   cmd->current_cs.gfx = cmd->merge_cs = gfx;
   cmd->merge_event = 1;
   cmd->merge_reach = hk_merge_graphics_stages();

   /* Two barriers in ONE VkDependencyInfo, both unrelated to gfx (hoisted):
    *   B0: COMPUTE -> TRANSFER
    *   B1: TRANSFER -> COMPUTE
    * They must share barrier_group == 1 on events[1] and events[2], leaving
    * gfx's work event at events[3] with barrier_group == 0, and must NOT
    * transitively chain COMPUTE -> COMPUTE through TRANSFER.
    */
   VkMemoryBarrier2 mem_barriers[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      },
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 2,
      .pMemoryBarriers = mem_barriers,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);

   CHECK(cmd->merge_cs == gfx);
   CHECK(cmd->merge_event == 3);
   CHECK(util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event) == 4);

   const struct hk_sync_event *ev = cmd->sync_events.data;
   CHECK(ev[0].stream == comp->sync_id && ev[0].barrier_group == 0);
   CHECK(ev[1].stream == HK_SYNC_NONE && ev[1].barrier_group == 1);
   CHECK(ev[2].stream == HK_SYNC_NONE && ev[2].barrier_group == 1);
   CHECK(ev[3].stream == gfx->sync_id && ev[3].barrier_group == 0);

   /* Verify hk_sync_resolve does not chain B0 -> B1 onto a subsequent compute
    * stream (no transfer producer existed before B1).
    */
   struct hk_cs *comp2 = add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   struct hk_sync_state state;
   hk_sync_init(&state);
   struct hk_sync_stream streams[3] = {
      {.engine = HK_SYNC_CDM, .index = 1, .before = {0, 0}},
      {.engine = HK_SYNC_RENDER, .index = 1, .before = {0, 1}},
      {.engine = HK_SYNC_CDM, .index = 2, .before = {1, 1}},
   };
   for (unsigned i = 0; i < 3; ++i)
      streams[i].wait = streams[i].wait_tiling = hk_sync_empty();

   CHECK(hk_sync_resolve(&state, cmd->sync_events.data,
                         util_dynarray_num_elements(&cmd->sync_events,
                                                    struct hk_sync_event),
                         cmd->sync_remap.data, streams, 3, false));
   CHECK(streams[comp2->sync_id].wait.engine[HK_SYNC_CDM] == HK_SYNC_NONE);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   vk_object_base_finish(&cmd->vk.base);
   free(cmd);
   free(dev);
   return 0;
}

/* Commit 1C: Multi-slice mixed-engine submit must attach in_syncs on the first
 * slice touching VDM AND the first slice touching CDM so an independent
 * command on the second engine cannot start before wait semaphores signal.
 */
static int
test_mixed_engine_multislice_in_syncs(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_queue *queue = calloc(1, sizeof(*queue));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(dev && queue && cmd);

   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.ops.submit = mock_submit;
   /* Force slice_limit = 1 so [VDM_0, VDM_1, CDM_0, CDM_1] becomes 4 slices. */
   dev->dev.params.max_commands_per_submission = 1;

   vk_object_base_init(&dev->vk, &queue->vk.base, VK_OBJECT_TYPE_QUEUE);
   hk_gpu_busy_init(queue);
   hk_sync_init(&queue->sync);
   queue->drm.id = 1;
   queue->drm.syncobj = 99;

   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   list_inithead(&cmd->control_streams);

   uint8_t buf[256] = {0};
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));

   struct vk_sync_type syncobj_type = {.finish = vk_drm_syncobj_finish};
   struct vk_drm_syncobj wait_syncobj = {
      .base = {.type = &syncobj_type},
      .syncobj = 42,
   };
   struct vk_drm_syncobj signal_syncobj = {
      .base = {.type = &syncobj_type},
      .syncobj = 77,
   };
   struct vk_sync_wait wait = {
      .sync = &wait_syncobj.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   struct vk_sync_signal signal = {
      .sync = &signal_syncobj.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   struct vk_command_buffer *cbs[] = {&cmd->vk};
   struct vk_queue_submit submit = {
      .wait_count = 1,
      .waits = &wait,
      .command_buffer_count = 1,
      .command_buffers = cbs,
      .signal_count = 1,
      .signals = &signal,
   };

   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 4);

   /* Slice 0: first VDM -> MUST have in_syncs, no out_syncs. */
   CHECK(mock_slices[0].cmd_count == 1);
   CHECK(mock_slices[0].cmds[0].cmd_type == DRM_ASAHI_CMD_RENDER);
   CHECK(mock_slices[0].in_sync_count == 1 && mock_slices[0].in_handle == 42);
   CHECK(mock_slices[0].out_sync_count == 0);

   /* Slice 1: second VDM -> VDM already waited in slice 0, no in_syncs needed. */
   CHECK(mock_slices[1].cmd_count == 1);
   CHECK(mock_slices[1].cmds[0].cmd_type == DRM_ASAHI_CMD_RENDER);
   CHECK(mock_slices[1].in_sync_count == 0);
   CHECK(mock_slices[1].out_sync_count == 0);

   /* Slice 2: first CDM (independent of VDM!) -> MUST have in_syncs! */
   CHECK(mock_slices[2].cmd_count == 1);
   CHECK(mock_slices[2].cmds[0].cmd_type == DRM_ASAHI_CMD_COMPUTE);
   CHECK(mock_slices[2].cmds[0].vdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[2].in_sync_count == 1 && mock_slices[2].in_handle == 42);
   CHECK(mock_slices[2].out_sync_count == 0);

   /* Slice 3: second CDM (last slice) -> no in_syncs, has out_syncs (signal + queue). */
   CHECK(mock_slices[3].cmd_count == 1);
   CHECK(mock_slices[3].cmds[0].cmd_type == DRM_ASAHI_CMD_COMPUTE);
   CHECK(mock_slices[3].in_sync_count == 0);
   CHECK(mock_slices[3].out_sync_count == 2 && mock_slices[3].out_handle == 77);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   vk_object_base_finish(&cmd->vk.base);
   hk_gpu_busy_finish(queue);
   vk_object_base_finish(&queue->vk.base);
   free(cmd);
   free(queue);
   free(dev);
   return 0;
}

/* Commit 1B: Query flush paths must ensure CDM control stream space before
 * emitting hk_cdm_cache_flush(), chaining a new chunk when near the end.
 */
static int
test_query_flush_space_check(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   uint8_t *pool = calloc(1, HK_CMD_BO_SIZE);
   CHECK(dev && cmd && pool);

   dev->dev.chip = AGX_CHIP_G16G;
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   cmd->occlusion_accum = UTIL_DYNARRAY_INIT;
   cmd->query_adds = UTIL_DYNARRAY_INIT;
   cmd->query_writes = UTIL_DYNARRAY_INIT;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
   list_inithead(&cmd->control_streams);

   uint8_t small_chunk[64] = {0};
   struct hk_cs *pub_cs = add_test_cs(cmd, HK_CS_CDM, HK_SYNC_TRANSFER,
                                      small_chunk, sizeof(small_chunk));
   cmd->current_cs.cs = pub_cs;

   struct libagx_imm_write write = {.address = 0x1000, .value = 1};
   util_dynarray_append(&cmd->query_writes, write);
   hk_flush_query_writes(cmd);

   /* Private HK_SYNC_QUERY flush must close any open public CDM stream so it
    * never mixes into public HK_SYNC_TRANSFER/COMPUTE work. */
   CHECK(cmd->current_cs.cs != NULL && cmd->current_cs.cs != pub_cs);
   CHECK(cmd->current_cs.cs->sync_stages == HK_SYNC_QUERY);
   CHECK(cmd->current_cs.cs->stats.flushes == 1);

   /* Verify hk_ensure_cs_has_space when a tight HK_SYNC_QUERY stream links
    * before hk_cdm_cache_flush (e.g. via hk_dispatch_imm_writes). */
   struct hk_cs *tight = add_test_cs(cmd, HK_CS_CDM, HK_SYNC_QUERY,
                                     small_chunk, sizeof(small_chunk));
   tight->current = tight->end - AGX_CDM_STREAM_LINK_LENGTH;
   tight->imm_writes = UTIL_DYNARRAY_INIT;
   util_dynarray_append(&tight->imm_writes, write);
   hk_dispatch_imm_writes(cmd, tight);
   CHECK(tight->stream_linked);
   CHECK(tight->stats.flushes == 1);
   CHECK(tight->current <= tight->end);

   list_for_each_entry_safe(struct hk_cs, iter, &cmd->control_streams, node) {
      list_del(&iter->node);
      hk_cs_destroy(iter);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   util_dynarray_fini(&cmd->occlusion_accum);
   util_dynarray_fini(&cmd->query_adds);
   util_dynarray_fini(&cmd->query_writes);
   vk_object_base_finish(&cmd->vk.base);
   free(pool);
   free(cmd);
   free(dev);
   return 0;
}

/* Commit 2: Multi-command submit batching enabled unconditionally up to the
 * kernel limit, preserving exact intra-submit barrier indices, avoiding
 * unnecessary cross-engine joins, and slicing cleanly with rebasing +
 * mixed-engine in_syncs.
 */
static int
test_batched_submit_and_intra_barriers(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_queue *queue = calloc(1, sizeof(*queue));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(dev && queue && cmd);

   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.ops.submit = mock_submit;
   dev->dev.params.max_commands_per_submission = 64;

   vk_object_base_init(&dev->vk, &queue->vk.base, VK_OBJECT_TYPE_QUEUE);
   hk_gpu_busy_init(queue);
   hk_sync_init(&queue->sync);
   queue->drm.id = 1;
   queue->drm.syncobj = 99;

   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   list_inithead(&cmd->control_streams);

   uint8_t buf[256] = {0};
   /* Case A: Single-render mixed-engine batch
    * [CDM_1, VDM_1 (waits CDM_1), CDM_2 (waits VDM_1), CDM_3 (indep)]
    * executes in one ioctl with exact intra-submit barriers and no forced join.
    */
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_TRANSFER, buf, sizeof(buf));

   struct vk_sync_type syncobj_type = {.finish = vk_drm_syncobj_finish};
   struct vk_drm_syncobj wait_syncobj = {
      .base = {.type = &syncobj_type},
      .syncobj = 42,
   };
   struct vk_drm_syncobj signal_syncobj = {
      .base = {.type = &syncobj_type},
      .syncobj = 77,
   };
   struct vk_sync_wait wait = {
      .sync = &wait_syncobj.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   struct vk_sync_signal signal = {
      .sync = &signal_syncobj.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   struct vk_command_buffer *cbs[] = {&cmd->vk};
   struct vk_queue_submit submit = {
      .wait_count = 1,
      .waits = &wait,
      .command_buffer_count = 1,
      .command_buffers = cbs,
      .signal_count = 1,
      .signals = &signal,
   };

   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1);
   CHECK(mock_slices[0].cmd_count == 4);
   CHECK(mock_slices[0].in_sync_count == 1 && mock_slices[0].out_sync_count == 2);
   /* CDM_1: no waits. */
   CHECK(mock_slices[0].cmds[0].cmd_type == DRM_ASAHI_CMD_COMPUTE);
   CHECK(mock_slices[0].cmds[0].vdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[0].cmds[0].cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   /* VDM_1: waits on intra-submit CDM #1. */
   CHECK(mock_slices[0].cmds[1].cmd_type == DRM_ASAHI_CMD_RENDER);
   CHECK(mock_slices[0].cmds[1].vdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[0].cmds[1].cdm_barrier == 1);
   /* CDM_2: waits on intra-submit VDM #1 (and transitively CDM #1). */
   CHECK(mock_slices[0].cmds[2].cmd_type == DRM_ASAHI_CMD_COMPUTE);
   CHECK(mock_slices[0].cmds[2].vdm_barrier == 1);
   CHECK(mock_slices[0].cmds[2].cdm_barrier == 1);
   /* CDM_3: independent, no forced cross-engine join since both engines present. */
   CHECK(mock_slices[0].cmds[3].cmd_type == DRM_ASAHI_CMD_COMPUTE);
   CHECK(mock_slices[0].cmds[3].vdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[0].cmds[3].cdm_barrier == DRM_ASAHI_BARRIER_NONE);

   /* Case B: Multi-render mixed-engine batch
    * [VDM_1, CDM_1 (waits VDM_1), VDM_2 (waits CDM_1), CDM_2 (indep)]
    * batches all 4 commands into a single ioctl slice with intra-submit
    * barrier indices.
    */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_sync_init(&queue->sync);

   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_TRANSFER, buf, sizeof(buf));

   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1);
   CHECK(mock_slices[0].cmd_count == 4);
   CHECK(mock_slices[0].in_sync_count == 1 && mock_slices[0].out_sync_count == 2);
   CHECK(mock_slices[0].cmds[0].cmd_type == DRM_ASAHI_CMD_RENDER);
   CHECK(mock_slices[0].cmds[0].vdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[0].cmds[0].cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[0].cmds[1].cmd_type == DRM_ASAHI_CMD_COMPUTE);
   CHECK(mock_slices[0].cmds[1].vdm_barrier == 1);
   CHECK(mock_slices[0].cmds[1].cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[0].cmds[2].cmd_type == DRM_ASAHI_CMD_RENDER);
   CHECK(mock_slices[0].cmds[2].vdm_barrier == 1);
   CHECK(mock_slices[0].cmds[2].cdm_barrier == 1);
   CHECK(mock_slices[0].cmds[3].cmd_type == DRM_ASAHI_CMD_COMPUTE);
   CHECK(mock_slices[0].cmds[3].vdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[0].cmds[3].cdm_barrier == DRM_ASAHI_BARRIER_NONE);

   /* Case C: Kernel limit 0 safely clamps to 1 command per ioctl slice. */
   hk_sync_init(&queue->sync);
   dev->dev.params.max_commands_per_submission = 0;
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 4);
   CHECK(mock_slices[0].in_sync_count == 1);
   CHECK(mock_slices[1].in_sync_count == 1); /* first CDM slice */
   CHECK(mock_slices[2].in_sync_count == 0);
   CHECK(mock_slices[3].in_sync_count == 0);
   CHECK(mock_slices[3].out_sync_count == 2);
   dev->dev.params.max_commands_per_submission = 64;

   /* Case D: Multi-slice batch (limit=2) with
    * [VDM_1, VDM_2, CDM_1 (waits VDM_2), CDM_2 (waits CDM_1),
    *  CDM_3 (waits CDM_2), CDM_4 (indep)].
    * [VDM_1, VDM_2] batch in slice 0; [CDM_1, CDM_2] share slice 1 (receiving
    * in_syncs as the first CDM slice); [CDM_3, CDM_4] share slice 2 with
    * rebased cross-slice barriers and no redundant VDM join on CDM_4.
    */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_sync_init(&queue->sync);
   dev->dev.params.max_commands_per_submission = 2;

   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_TRANSFER, buf, sizeof(buf));

   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 3);
   /* Slice 0: [VDM_1, VDM_2] batched together with in_syncs. */
   CHECK(mock_slices[0].cmd_count == 2);
   CHECK(mock_slices[0].in_sync_count == 1 && mock_slices[0].out_sync_count == 0);
   CHECK(mock_slices[0].cmds[0].cmd_type == DRM_ASAHI_CMD_RENDER);
   CHECK(mock_slices[0].cmds[1].cmd_type == DRM_ASAHI_CMD_RENDER);
   /* Slice 1: [CDM_1, CDM_2] receives in_syncs (first CDM slice); CDM_1
    * rebases VDM wait to 0; CDM_2 gets intra-slice cdm_barrier=1 pointing to
    * CDM_1.
    */
   CHECK(mock_slices[1].cmd_count == 2);
   CHECK(mock_slices[1].in_sync_count == 1 && mock_slices[1].out_sync_count == 0);
   CHECK(mock_slices[1].cmds[0].cmd_type == DRM_ASAHI_CMD_COMPUTE);
   CHECK(mock_slices[1].cmds[0].vdm_barrier == 0);
   CHECK(mock_slices[1].cmds[0].cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[1].cmds[1].cmd_type == DRM_ASAHI_CMD_COMPUTE);
   CHECK(mock_slices[1].cmds[1].vdm_barrier == 0);
   CHECK(mock_slices[1].cmds[1].cdm_barrier == 1);
   /* Slice 2: [CDM_3, CDM_4] gets out_syncs only. CDM_3 rebases VDM and CDM
    * waits to 0; CDM_4 does NOT need a redundant vdm_barrier=0 since CDM_3
    * already waited on 0 in this slice.
    */
   CHECK(mock_slices[2].cmd_count == 2);
   CHECK(mock_slices[2].in_sync_count == 0 && mock_slices[2].out_sync_count == 2);
   CHECK(mock_slices[2].cmds[0].vdm_barrier == 0);
   CHECK(mock_slices[2].cmds[0].cdm_barrier == 0);
   CHECK(mock_slices[2].cmds[1].vdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[2].cmds[1].cdm_barrier == DRM_ASAHI_BARRIER_NONE);

   /* Case E: Single-engine multi-command final slice [CDM_1, CDM_2] with no
    * VDM barrier joins VDM only on the LAST command (CDM_2), not CDM_1.
    */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_sync_init(&queue->sync);
   dev->dev.params.max_commands_per_submission = 64;

   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_TRANSFER, buf, sizeof(buf));
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 2);
   CHECK(mock_slices[0].cmds[0].vdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[0].cmds[1].vdm_barrier == 0);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   vk_object_base_finish(&cmd->vk.base);
   hk_gpu_busy_finish(queue);
   vk_object_base_finish(&queue->vk.base);
   free(cmd);
   free(queue);
   free(dev);
   return 0;
}

/* Commit 3A: 2nd timestamp inside a render pass (post_gfx) must not poison
 * cmd->sync_fallback, and graphics-stage in-pass timestamps must not widen
 * the render to HK_SYNC_ALL.
 */
static int
test_sync_fallback_non_poisoning(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   uint8_t *pool = calloc(1, HK_CMD_BO_SIZE);
   CHECK(dev && cmd && pool);

   dev->dev.chip = AGX_CHIP_G16G;
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
   list_inithead(&cmd->control_streams);

   struct agx_va va = {.addr = 0x1000000};
   struct agx_bo bo = {.va = &va};
   struct hk_query_pool qp = {
      .bo = &bo,
      .query_start = 0,
      .query_stride = sizeof(uint64_t),
      .handle = 5,
   };
   vk_object_base_init(&dev->vk, &qp.vk.base, VK_OBJECT_TYPE_QUERY_POOL);
   qp.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   qp.vk.query_count = 4;

   uint8_t gfx_buf[256] = {0};
   struct hk_cs *gfx = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   cmd->current_cs.gfx = gfx;

   /* 1st in-pass timestamp with graphics-only stage: must NOT tag HK_SYNC_ALL. */
   hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                         hk_query_pool_to_handle(&qp), 0);
   CHECK(gfx->timestamp.end.handle == 5);
   CHECK(gfx->sync_stages == HK_SYNC_GRAPHICS);
   CHECK(!cmd->sync_fallback);

   /* 2nd in-pass timestamp spawns post_gfx via libagx_copy_timestamp: must NOT
    * poison cmd->sync_fallback, and later draws in gfx must not trigger fallback.
    */
   precomp_calls = 0;
   hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                         hk_query_pool_to_handle(&qp), 1);
   CHECK(precomp_calls == 1 && precomp_last_idx == LIBAGX_COPY_TIMESTAMP);
   CHECK(cmd->current_cs.post_gfx != NULL);
   CHECK(cmd->current_cs.post_gfx->sync_after_gfx);
   CHECK(!cmd->sync_fallback);

   /* Simulate a subsequent draw in the same render pass. */
   hk_cmd_sync_work(cmd, gfx, HK_SYNC_GRAPHICS);
   struct hk_cs *post = cmd->current_cs.post_gfx;

   hk_cmd_buffer_end_graphics(cmd);
   CHECK(!cmd->sync_fallback);
   CHECK(cmd->current_cs.gfx == NULL && cmd->current_cs.post_gfx == NULL);
   CHECK(list_length(&cmd->control_streams) == 2);
   CHECK(list_first_entry(&cmd->control_streams, struct hk_cs, node) == gfx);
   CHECK(list_last_entry(&cmd->control_streams, struct hk_cs, node) == post);

   /* Resolve sync precisely (no fallback): post_gfx waits on gfx. */
   struct hk_sync_state state;
   hk_sync_init(&state);
   struct hk_sync_stream streams[2] = {
      {.engine = HK_SYNC_RENDER, .index = 1, .before = {0, 0}},
      {.engine = HK_SYNC_CDM, .index = 1, .before = {1, 0}},
   };
   streams[0].wait = streams[0].wait_tiling = hk_sync_empty();
   streams[1].wait = streams[1].wait_tiling = hk_sync_empty();
   CHECK(hk_sync_resolve(&state, cmd->sync_events.data,
                         util_dynarray_num_elements(&cmd->sync_events,
                                                    struct hk_sync_event),
                         cmd->sync_remap.data, streams, 2, cmd->sync_fallback));
   CHECK(streams[post->sync_id].wait.engine[HK_SYNC_RENDER] == 1);

   /* Subsequent pure compute-only barrier still stays intra-CS (not poisoned). */
   uint8_t cdm_buf[4096] = {0};
   struct hk_cs *cs = add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, cdm_buf, sizeof(cdm_buf));
   cs->cdm_dirty = true;
   cmd->current_cs.cs = cs;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   CHECK(cmd->current_cs.cs == cs);
   CHECK(*(uint32_t *)cdm_buf == 0x60000160);

   list_for_each_entry_safe(struct hk_cs, iter, &cmd->control_streams, node) {
      list_del(&iter->node);
      hk_cs_destroy(iter);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   vk_object_base_finish(&qp.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   free(pool);
   free(cmd);
   free(dev);
   return 0;
}

static VKAPI_ATTR VkDeviceAddress VKAPI_CALL
mock_get_buffer_device_address(VkDevice device,
                               const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(hk_buffer, buf, pInfo->buffer);
   return buf->vk.device_address;
}

/* Commit 3B: Narrowed HK_SYNC_ALL leaks (clears, copies, query copy, empty VDM,
 * HOST_BIT) and merge_move_stage preserving kept-open merge renders.
 */
static int
test_narrowed_scopes_and_merge_move(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   uint8_t *pool = calloc(1, HK_CMD_BO_SIZE);
   CHECK(dev && cmd && pool);

   dev->dev.chip = AGX_CHIP_G16G;
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   cmd->empty_barriers = UTIL_DYNARRAY_INIT;
   cmd->occlusion_accum = UTIL_DYNARRAY_INIT;
   cmd->query_adds = UTIL_DYNARRAY_INIT;
   cmd->query_writes = UTIL_DYNARRAY_INIT;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
   list_inithead(&cmd->control_streams);

   /* Set up a kept-open merge render to test merge_move_stage on buffer ops
    * and image clears. */
   uint8_t gfx_buf[256] = {0};
   struct hk_cs *gfx = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   cmd->current_cs.gfx = cmd->merge_cs = gfx;
   cmd->merge_event = 0;
   cmd->merge_reach = hk_merge_graphics_stages();

   struct agx_va buf_va = {.addr = 0x3000000, .size_B = 256};
   struct hk_buffer buf_obj = {.va = &buf_va};
   vk_object_base_init(&dev->vk, &buf_obj.vk.base, VK_OBJECT_TYPE_BUFFER);
   buf_obj.vk.size = 256;
   buf_obj.vk.device_address = 0x3000000;
   dev->vk.dispatch_table.GetBufferDeviceAddress =
      mock_get_buffer_device_address;

   /* vkCmdCopyBuffer2: HK_SYNC_TRANSFER + merge_move_stage keeps merge_cs open! */
   VkBufferCopy2 region = {.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .size = 64};
   VkCopyBufferInfo2 copy_info = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
      .srcBuffer = hk_buffer_to_handle(&buf_obj),
      .dstBuffer = hk_buffer_to_handle(&buf_obj),
      .regionCount = 1,
      .pRegions = &region,
   };
   precomp_calls = 0;
   hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(cmd), &copy_info);
   CHECK(precomp_calls == 1 && precomp_last_scope == HK_SYNC_TRANSFER);
   CHECK(precomp_last_move_stage & VK_PIPELINE_STAGE_2_COPY_BIT);
   CHECK(cmd->merge_cs == gfx && cmd->merge_pre_cs != NULL);

   /* vkCmdFillBuffer: HK_SYNC_TRANSFER + merge_move_stage keeps merge_cs open! */
   precomp_calls = 0;
   hk_CmdFillBuffer(hk_cmd_buffer_to_handle(cmd), hk_buffer_to_handle(&buf_obj),
                    0, 64, 0x12345678);
   CHECK(precomp_calls == 1 && precomp_last_scope == HK_SYNC_TRANSFER);
   CHECK(precomp_last_move_stage & VK_PIPELINE_STAGE_2_CLEAR_BIT);
   CHECK(cmd->merge_cs == gfx);

   /* vkCmdUpdateBuffer: HK_SYNC_TRANSFER + merge_move_stage keeps merge_cs open! */
   uint32_t data[4] = {1, 2, 3, 4};
   precomp_calls = 0;
   hk_CmdUpdateBuffer(hk_cmd_buffer_to_handle(cmd), hk_buffer_to_handle(&buf_obj),
                      0, sizeof(data), data);
   CHECK(precomp_calls == 1 && precomp_last_scope == HK_SYNC_TRANSFER);
   CHECK(precomp_last_move_stage & VK_PIPELINE_STAGE_2_COPY_BIT);
   CHECK(cmd->merge_cs == gfx);

   /* vkCmdClearColorImage: HK_SYNC_TRANSFER + merge_move_stage keeps merge_cs open! */
   struct hk_image img = {0};
   vk_object_base_init(&dev->vk, &img.vk.base, VK_OBJECT_TYPE_IMAGE);
   img.vk.image_type = VK_IMAGE_TYPE_2D;
   img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img.vk.extent = (VkExtent3D){16, 16, 1};
   img.vk.mip_levels = 1;
   img.vk.array_layers = 1;
   img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img.plane_count = 1;
   img.planes[0].addr = 0x4000000;
   img.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   img.planes[0].layout.levels = 1;
   img.planes[0].layout.depth_px = 1;
   img.planes[0].layout.layer_stride_B = 1024;
   img.planes[0].layout.size_B = 1024;
   img.planes[0].layout.level_offsets_B[0] = 0;
   img.planes[0].layout.level_offsets_B[1] = 1024;

   VkClearColorValue clear_color = {.float32 = {1, 0, 0, 1}};
   VkImageSubresourceRange range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .levelCount = 1,
      .layerCount = 1,
   };
   precomp_calls = 0;
   hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd), hk_image_to_handle(&img),
                         VK_IMAGE_LAYOUT_GENERAL, &clear_color, 1, &range);
   CHECK(precomp_calls == 1 && precomp_last_scope == HK_SYNC_TRANSFER);
   CHECK(precomp_last_move_stage & VK_PIPELINE_STAGE_2_CLEAR_BIT);
   CHECK(cmd->merge_cs == gfx);

   /* Flush merge render before testing vkCmdCopyQueryPoolResults. */
   hk_cmd_render_merge_flush(cmd);
   CHECK(cmd->merge_cs == NULL);

   /* vkCmdCopyQueryPoolResults: waits on timestamp/query producers (incoming
    * ALL -> TRANSFER barrier), while the copy itself is HK_SYNC_TRANSFER (not
    * HK_SYNC_ALL) so later independent graphics is not stalled.
    */
   struct agx_va qp_va = {.addr = 0x5000000};
   struct agx_bo qp_bo = {.va = &qp_va};
   struct hk_query_pool qp = {
      .bo = &qp_bo,
      .query_start = 0,
      .query_stride = sizeof(uint64_t),
      .handle = 11,
   };
   vk_object_base_init(&dev->vk, &qp.vk.base, VK_OBJECT_TYPE_QUERY_POOL);
   qp.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   qp.vk.query_count = 2;

   precomp_calls = 0;
   hk_CmdCopyQueryPoolResults(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&qp), 0, 1,
                              hk_buffer_to_handle(&buf_obj), 0, 8,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   CHECK(precomp_calls == 1 && precomp_last_idx == LIBAGX_COPY_QUERY);
   CHECK(precomp_last_scope == HK_SYNC_TRANSFER);
   /* Event before the copy dispatch is the incoming ALL -> TRANSFER barrier. */
   unsigned ev_count =
      util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event);
   CHECK(ev_count >= 2);
   const struct hk_sync_event *events = cmd->sync_events.data;
   CHECK(events[ev_count - 2].stream == HK_SYNC_NONE);
   CHECK(events[ev_count - 2].src == HK_SYNC_ALL);
   CHECK(events[ev_count - 2].dst == HK_SYNC_TRANSFER);
   CHECK(events[ev_count - 1].stream != HK_SYNC_NONE);
   CHECK(events[ev_count - 1].dst == HK_SYNC_TRANSFER);
   hk_cmd_buffer_end_compute(cmd);

   /* COMPUTE -> HOST_BIT write barrier emits full 0x600fffff flush (for host
    * visibility) without splitting CDM or stalling subsequent renders.
    */
   uint8_t cdm_buf[4096] = {0};
   struct hk_cs *cs = add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, cdm_buf, sizeof(cdm_buf));
   cs->cdm_dirty = true;
   cmd->current_cs.cs = cs;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_HOST_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_ACCESS_2_HOST_READ_BIT);
   CHECK(cmd->current_cs.cs == cs);
   CHECK(!cs->cdm_dirty && !cs->cdm_compute_barrier);
   CHECK(*(uint32_t *)cdm_buf != 0x60000160 && *(uint32_t *)cdm_buf != 0);
   const struct hk_sync_event *host_ev =
      util_dynarray_top_ptr(&cmd->sync_events, struct hk_sync_event);
   CHECK(host_ev->stream == HK_SYNC_NONE && host_ev->dst == 0);

   list_for_each_entry_safe(struct hk_cs, iter, &cmd->control_streams, node) {
      list_del(&iter->node);
      hk_cs_destroy(iter);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   util_dynarray_fini(&cmd->empty_barriers);
   util_dynarray_fini(&cmd->occlusion_accum);
   util_dynarray_fini(&cmd->query_adds);
   util_dynarray_fini(&cmd->query_writes);
   vk_object_base_finish(&qp.vk.base);
   vk_object_base_finish(&img.vk.base);
   vk_object_base_finish(&buf_obj.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   free(pool);
   free(cmd);
   free(dev);
   return 0;
}

/* Commit 3C: In-pass barriers (attachment-only and execution-only/WAR
 * PRE_RASTER -> FRAGMENT keep gfx open; VS write, input attachment, or
 * feedback loop still split) + compute CS preserved across independent
 * renders while guarded against cross-engine dependencies.
 */
static int
test_in_pass_barriers_and_compute_preservation(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   uint8_t *pool = calloc(1, HK_CMD_BO_SIZE);
   CHECK(dev && cmd && pool);

   dev->dev.chip = AGX_CHIP_G16G;
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
   list_inithead(&cmd->control_streams);

   uint8_t gfx_buf[256] = {0}, cdm_buf[4096] = {0};
   struct hk_cs *gfx = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   cmd->current_cs.gfx = gfx;

   /* 1. In-pass attachment-only barrier keeps gfx open. */
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   CHECK(cmd->current_cs.gfx == gfx);

   /* 2. In-pass execution-only/WAR PRE_RASTER -> FRAGMENT keeps gfx open. */
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   CHECK(cmd->current_cs.gfx == gfx);

   /* 3. In-pass PRE_RASTER -> FRAGMENT with VS write access MUST split gfx. */
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   CHECK(cmd->current_cs.gfx == NULL);

   /* 4. In-pass COLOR_ATTACHMENT -> FRAGMENT with feedback loop MUST split. */
   gfx = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   cmd->current_cs.gfx = gfx;
   cmd->state.gfx.render.feedback = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, 0);
   CHECK(cmd->current_cs.gfx == NULL);
   cmd->state.gfx.render.feedback = false;

   /* 5. Compute stream at tail vs preceding a render in control_streams:
    *    - Tail cs on pure COMPUTE -> COMPUTE barrier stays open with 0x60000160.
    *    - Behind-other cs closes on COMPUTE -> COMPUTE and GRAPHICS -> COMPUTE
    *      barriers so later compute work cannot be reordered ahead of newer
    *      streams.
    */
   struct hk_cs *cs = add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, cdm_buf, sizeof(cdm_buf));
   cs->cdm_dirty = true;
   cmd->current_cs.cs = cs;
   CHECK(!hk_cs_is_behind_other(cmd, cs));

   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, 0);
   CHECK(cmd->current_cs.cs == cs);
   CHECK(*(uint32_t *)cdm_buf == 0x60000160);

   /* Once a render follows cs in control_streams, any ordered barrier closes cs. */
   gfx = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   CHECK(hk_cs_is_behind_other(cmd, cs));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, 0);
   CHECK(cmd->current_cs.cs == NULL);

   /* Also verify GRAPHICS -> COMPUTE closes a behind-other TRANSFER stream. */
   cs = add_test_cs(cmd, HK_CS_CDM, HK_SYNC_TRANSFER, cdm_buf, sizeof(cdm_buf));
   cmd->current_cs.cs = cs;
   gfx = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   CHECK(hk_cs_is_behind_other(cmd, cs));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   CHECK(cmd->current_cs.cs == NULL);

   list_for_each_entry_safe(struct hk_cs, iter, &cmd->control_streams, node) {
      list_del(&iter->node);
      hk_cs_destroy(iter);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   vk_object_base_finish(&cmd->vk.base);
   free(pool);
   free(cmd);
   free(dev);
   return 0;
}

/* Commit 3D: Narrowed VkEvent handling (DEVICE_ONLY skips CDM write + merge
 * flush; host-visible SetEvent2 respects stage mask; WaitEvents2 replays
 * VkDependencyInfo without forcing ALL_COMMANDS).
 */
static int
test_narrowed_events(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   uint8_t *pool = calloc(1, HK_CMD_BO_SIZE);
   CHECK(dev && cmd && pool);

   dev->dev.chip = AGX_CHIP_G16G;
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   cmd->empty_barriers = UTIL_DYNARRAY_INIT;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
   list_inithead(&cmd->control_streams);

   uint8_t gfx_buf[256] = {0}, cdm_buf[4096] = {0};
   struct hk_cs *gfx = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   cmd->current_cs.gfx = cmd->merge_cs = gfx;
   cmd->merge_event = 0;
   cmd->merge_reach = hk_merge_graphics_stages();

   struct hk_event dev_ev = {.device_only = true};
   vk_object_base_init(&dev->vk, &dev_ev.base, VK_OBJECT_TYPE_EVENT);

   VkMemoryBarrier2 comp_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &comp_barrier,
   };

   /* DEVICE_ONLY SetEvent2 / ResetEvent2: 0 dispatches, merge_cs stays open! */
   precomp_calls = 0;
   hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&dev_ev), &dep);
   hk_CmdResetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&dev_ev),
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   CHECK(precomp_calls == 0);
   CHECK(cmd->merge_cs == gfx);

   /* WaitEvents2 with COMPUTE -> COMPUTE: keeps CDM unsplit with 0x60000160
    * and does not flush unrelated open gfx!
    */
   cmd->merge_cs = NULL;
   struct hk_cs *cs = add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, cdm_buf, sizeof(cdm_buf));
   cs->cdm_dirty = true;
   cmd->current_cs.cs = cs;
   VkEvent ev_handle = hk_event_to_handle(&dev_ev);
   hk_CmdWaitEvents2(hk_cmd_buffer_to_handle(cmd), 1, &ev_handle, &dep);
   CHECK(cmd->current_cs.cs == cs);
   CHECK(cmd->current_cs.gfx == gfx);
   CHECK(*(uint32_t *)cdm_buf == 0x60000160);

   /* Host-visible SetEvent2(COMPUTE): uses HK_SYNC_COMPUTE, not HK_SYNC_ALL. */
   VkResult host_status = VK_EVENT_RESET;
   struct hk_event host_ev = {
      .device_only = false,
      .addr = 0x6000000,
      .status = &host_status,
   };
   vk_object_base_init(&dev->vk, &host_ev.base, VK_OBJECT_TYPE_EVENT);
   precomp_calls = 0;
   hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&host_ev), &dep);
   CHECK(precomp_calls == 1 && precomp_last_idx == LIBAGX_WRITE_U32);
   CHECK(precomp_last_scope == HK_SYNC_COMPUTE);
   CHECK(cmd->current_cs.gfx == gfx);

   list_for_each_entry_safe(struct hk_cs, iter, &cmd->control_streams, node) {
      list_del(&iter->node);
      hk_cs_destroy(iter);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   util_dynarray_fini(&cmd->empty_barriers);
   vk_object_base_finish(&host_ev.base);
   vk_object_base_finish(&dev_ev.base);
   vk_object_base_finish(&cmd->vk.base);
   free(pool);
   free(cmd);
   free(dev);
   return 0;
}

/* Sync-ordering edge-case regression tests:
 *  - Open CS1 + merge_pre_cs (D1 -> R open -> D2(MPC) -> D3(indirect) ->
 *    COMPUTE->COMPUTE barrier -> D4) must close CS1 when MPC is created so
 *    D3/D4 run strictly after MPC in list and sync order; behind-other
 *    COMPUTE->COMPUTE barriers and graphics-scoped CDM clears also close CS1.
 *  - Consecutive compute timestamps D1 -> TS1(COMPUTE) -> D2 -> TS2(COMPUTE)
 *    must preserve the implicit execution dependency CS2 -> CS1.
 *  - Compute-only PIPELINE_STATISTICS EndQuery must order its availability
 *    write after an already-closed compute producer stream.
 *  - In-pass TOP_OF_PIPE / NONE timestamps (stage_mask == 0) must retain
 *    HK_SYNC_ALL instead of narrowing to HK_SYNC_GRAPHICS.
 */
static int
test_sync_ordering_edge_cases(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   uint8_t *pool = calloc(1, HK_CMD_BO_SIZE);
   CHECK(dev && cmd && pool);

   dev->dev.chip = AGX_CHIP_G16G;
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   cmd->empty_barriers = UTIL_DYNARRAY_INIT;
   cmd->occlusion_accum = UTIL_DYNARRAY_INIT;
   cmd->query_adds = UTIL_DYNARRAY_INIT;
   cmd->query_writes = UTIL_DYNARRAY_INIT;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
   list_inithead(&cmd->control_streams);

   /* --- B1: D1 -> CS1; R open for merge; D2 -> MPC; D3 flushes merge;
    *         COMPUTE->COMPUTE barrier; D4 must be listed AFTER MPC!
    */
   struct hk_cs *cs1 = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true, HK_SYNC_COMPUTE);
   CHECK(cs1 != NULL);

   uint8_t gfx_buf[256] = {0};
   struct hk_cs *r = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   cmd->current_cs.gfx = r;
   cmd->merge_cs = r;
   cmd->merge_event = 1;
   cmd->merge_reach = 0;

   /* D2 (movable compute) routes to merge_pre_cs and MUST close CS1. */
   cmd->merge_move_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   struct hk_cs *mpc = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true, HK_SYNC_COMPUTE);
   cmd->merge_move_stage = 0;
   CHECK(mpc != NULL && mpc == cmd->merge_pre_cs && mpc != cs1);
   CHECK(cmd->current_cs.cs == NULL);

   /* D3 (non-movable, e.g. DispatchIndirect) flushes the merge (R + MPC close)
    * and opens a fresh CS2 at the tail after R.
    */
   struct hk_cs *cs2 = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true, HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT);
   CHECK(cs2 != NULL && cs2 != cs1 && cs2 != mpc);
   CHECK(cmd->merge_cs == NULL && cmd->merge_pre_cs == NULL);

   /* COMPUTE_WRITE -> COMPUTE_READ barrier + D4 stay in CS2, strictly AFTER MPC. */
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   struct hk_cs *d4_cs = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true, HK_SYNC_COMPUTE);
   CHECK(d4_cs == cs2);

   /* Verify physical list order is [CS1, MPC, R, CS2] (D4 strictly after D2!). */
   struct hk_cs *order[4] = {0};
   unsigned n = 0;
   list_for_each_entry(struct hk_cs, iter, &cmd->control_streams, node) {
      CHECK(n < 4);
      order[n++] = iter;
   }
   CHECK(n == 4 && order[0] == cs1 && order[1] == mpc && order[2] == r &&
         order[3] == cs2);

   /* Verify hk_sync_resolve succeeds with no fallback and orders CS2 after MPC. */
   struct hk_sync_state st;
   hk_sync_init(&st);
   struct hk_sync_stream b1_streams[4] = {0};
   b1_streams[cs1->sync_id] = (struct hk_sync_stream){
      .engine = HK_SYNC_CDM, .index = 1, .before = {0, 0},
      .wait = hk_sync_empty(), .wait_tiling = hk_sync_empty(),
   };
   b1_streams[mpc->sync_id] = (struct hk_sync_stream){
      .engine = HK_SYNC_CDM, .index = 2, .before = {0, 1},
      .wait = hk_sync_empty(), .wait_tiling = hk_sync_empty(),
   };
   b1_streams[r->sync_id] = (struct hk_sync_stream){
      .engine = HK_SYNC_RENDER, .index = 1, .before = {0, 2},
      .wait = hk_sync_empty(), .wait_tiling = hk_sync_empty(),
   };
   b1_streams[cs2->sync_id] = (struct hk_sync_stream){
      .engine = HK_SYNC_CDM, .index = 3, .before = {1, 2},
      .wait = hk_sync_empty(), .wait_tiling = hk_sync_empty(),
   };
   /* Verify hk_sync_resolve succeeds with no fallback (no backward wait).
    * MPC (CDM #2) was closed and flushed before CS2 (CDM #3) in FIFO CDM
    * subqueue order, and the COMPUTE->COMPUTE barrier after D3 is satisfied
    * intra-stream inside CS2 (so CS2 does not wait on itself).
    */
   CHECK(hk_sync_resolve(&st, cmd->sync_events.data,
                         util_dynarray_num_elements(&cmd->sync_events,
                                                    struct hk_sync_event),
                         cmd->sync_remap.data, b1_streams, 4, false));
   CHECK(b1_streams[cs2->sync_id].wait.engine[HK_SYNC_CDM] == HK_SYNC_NONE);

   /* --- B1b + L3: CS1 behind R closes on COMPUTE->COMPUTE barrier AND on
    *               graphics-scoped CDM work (HK_SYNC_FRAGMENT).
    */
   list_for_each_entry_safe(struct hk_cs, iter, &cmd->control_streams, node) {
      list_del(&iter->node);
      hk_cs_destroy(iter);
   }
   cmd->current_cs.cs = cmd->current_cs.gfx = NULL;
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);

   struct hk_cs *behind = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true, HK_SYNC_COMPUTE);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   CHECK(hk_cs_is_behind_other(cmd, behind));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   CHECK(cmd->current_cs.cs == NULL);

   /* L3: graphics-scoped CDM clear closes CS1 sitting behind a render. */
   struct hk_cs *behind2 = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true, HK_SYNC_COMPUTE);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   CHECK(hk_cs_is_behind_other(cmd, behind2));
   struct hk_cs *frag_cdm = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true, HK_SYNC_FRAGMENT);
   CHECK(frag_cdm != NULL && frag_cdm != behind2);
   CHECK(list_last_entry(&cmd->control_streams, struct hk_cs, node) == frag_cdm);

   /* --- H1: D1 -> TS1(COMPUTE) -> D2 -> TS2(COMPUTE) orders CS2 after CS1. */
   list_for_each_entry_safe(struct hk_cs, iter, &cmd->control_streams, node) {
      list_del(&iter->node);
      hk_cs_destroy(iter);
   }
   cmd->current_cs.cs = cmd->current_cs.gfx = NULL;
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);

   struct agx_va qp_va = {.addr = 0x5000000};
   struct agx_bo qp_bo = {.va = &qp_va};
   struct hk_query_pool ts_qp = {
      .bo = &qp_bo,
      .query_start = 0,
      .query_stride = sizeof(uint64_t),
      .handle = 11,
   };
   vk_object_base_init(&dev->vk, &ts_qp.vk.base, VK_OBJECT_TYPE_QUERY_POOL);
   ts_qp.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   ts_qp.vk.query_count = 4;

   struct hk_cs *ts_cs1 = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true, HK_SYNC_COMPUTE);
   ts_cs1->stats.cmds = 1;
   precomp_calls = 0;
   hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         hk_query_pool_to_handle(&ts_qp), 0);
   CHECK(precomp_calls == 0);
   CHECK(cmd->current_cs.cs == NULL && ts_cs1->timestamp.end.handle == 11);
   /* D2 starts in a fresh stream after TS1, then TS2 attaches to ts_cs2 and
    * closes it cleanly without dragging D2 before TS1.
    */
   struct hk_cs *ts_cs2 = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true, HK_SYNC_COMPUTE);
   CHECK(ts_cs2 != NULL && ts_cs2 != ts_cs1 && ts_cs2->timestamp.end.handle == 0);
   ts_cs2->stats.cmds = 1;
   hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         hk_query_pool_to_handle(&ts_qp), 1);
   CHECK(precomp_calls == 0);
   CHECK(cmd->current_cs.cs == NULL && ts_cs2->timestamp.end.handle == 11);
   CHECK(ts_cs2->sync_stages == HK_SYNC_COMPUTE);

   hk_sync_init(&st);
   struct hk_sync_stream h1_streams[2] = {
      {.engine = HK_SYNC_CDM, .index = 1, .before = {0, 0},
       .wait = hk_sync_empty(), .wait_tiling = hk_sync_empty()},
      {.engine = HK_SYNC_CDM, .index = 2, .before = {0, 1},
       .wait = hk_sync_empty(), .wait_tiling = hk_sync_empty()},
   };
   CHECK(hk_sync_resolve(&st, cmd->sync_events.data,
                         util_dynarray_num_elements(&cmd->sync_events,
                                                    struct hk_sync_event),
                         cmd->sync_remap.data, h1_streams, 2, false));
   CHECK(h1_streams[ts_cs2->sync_id].wait.engine[HK_SYNC_CDM] == 1);

   /* --- H2: TS0(TOP_OF_PIPE) -> Dispatch -> TS1(BOTTOM_OF_PIPE) in one CB
    *         brackets the dispatch cleanly in a separate stream, and emits a
    *         1-thread NOP only on the otherwise-empty TS0 stream.
    */
   list_for_each_entry_safe(struct hk_cs, iter, &cmd->control_streams, node) {
      list_del(&iter->node);
      hk_cs_destroy(iter);
   }
   cmd->current_cs.cs = cmd->current_cs.gfx = NULL;
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);

   precomp_calls = 0;
   hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                         VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                         hk_query_pool_to_handle(&ts_qp), 0);
   CHECK(precomp_calls == 1 && precomp_last_idx == LIBAGX_TIMESTAMP_NOP);
   CHECK(cmd->current_cs.cs == NULL);
   struct hk_cs *h2_cs0 = list_last_entry(&cmd->control_streams, struct hk_cs, node);
   CHECK(h2_cs0->timestamp.end.handle == 11 && h2_cs0->timestamp.end.offset_B == 0);

   struct hk_cs *h2_cs1 = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true, HK_SYNC_COMPUTE);
   CHECK(h2_cs1 != NULL && h2_cs1 != h2_cs0 && h2_cs1->timestamp.end.handle == 0);
   h2_cs1->stats.cmds = 1;

   precomp_calls = 0;
   hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                         VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                         hk_query_pool_to_handle(&ts_qp), 1);
   CHECK(precomp_calls == 0);
   CHECK(cmd->current_cs.cs == NULL);
   CHECK(h2_cs1->timestamp.end.handle == 11 && h2_cs1->timestamp.end.offset_B == 8);
   CHECK(list_length(&cmd->control_streams) == 2);

   hk_sync_init(&st);
   struct hk_sync_stream h2_streams[2] = {
      {.engine = HK_SYNC_CDM, .index = 1, .before = {0, 0},
       .wait = hk_sync_empty(), .wait_tiling = hk_sync_empty()},
      {.engine = HK_SYNC_CDM, .index = 2, .before = {0, 1},
       .wait = hk_sync_empty(), .wait_tiling = hk_sync_empty()},
   };
   CHECK(hk_sync_resolve(&st, cmd->sync_events.data,
                         util_dynarray_num_elements(&cmd->sync_events,
                                                    struct hk_sync_event),
                         cmd->sync_remap.data, h2_streams, 2, false));
   CHECK(h2_streams[h2_cs1->sync_id].wait.engine[HK_SYNC_CDM] == 1);

   /* --- M1: Compute-only PIPELINE_STATISTICS EndQuery orders availability
    *         write after an already-closed compute producer stream.
    */
   list_for_each_entry_safe(struct hk_cs, iter, &cmd->control_streams, node) {
      list_del(&iter->node);
      hk_cs_destroy(iter);
   }
   cmd->current_cs.cs = cmd->current_cs.gfx = NULL;
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);

   struct hk_query_pool stat_qp = {
      .bo = &qp_bo,
      .query_start = 64,
      .query_stride = 64,
      .handle = 12,
   };
   vk_object_base_init(&dev->vk, &stat_qp.vk.base, VK_OBJECT_TYPE_QUERY_POOL);
   stat_qp.vk.query_type = VK_QUERY_TYPE_PIPELINE_STATISTICS;
   stat_qp.vk.pipeline_statistics =
      VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
   stat_qp.vk.query_count = 2;

   struct hk_cs *stat_prod = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true,
      HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT);
   /* Close producer stream before EndQuery. */
   hk_cmd_buffer_end_compute(cmd);
   CHECK(cmd->current_cs.cs == NULL);

   hk_CmdEndQueryIndexedEXT(hk_cmd_buffer_to_handle(cmd),
                            hk_query_pool_to_handle(&stat_qp), 0, 0);
   struct hk_cs *stat_avail = cmd->current_cs.cs;
   CHECK(stat_avail != NULL && stat_avail != stat_prod);
   CHECK(stat_avail->sync_stages == HK_SYNC_COMPUTE);

   hk_sync_init(&st);
   struct hk_sync_stream m1_streams[2] = {
      {.engine = HK_SYNC_CDM, .index = 1, .before = {0, 0},
       .wait = hk_sync_empty(), .wait_tiling = hk_sync_empty()},
      {.engine = HK_SYNC_CDM, .index = 2, .before = {0, 1},
       .wait = hk_sync_empty(), .wait_tiling = hk_sync_empty()},
   };
   CHECK(hk_sync_resolve(&st, cmd->sync_events.data,
                         util_dynarray_num_elements(&cmd->sync_events,
                                                    struct hk_sync_event),
                         cmd->sync_remap.data, m1_streams, 2, false));
   CHECK(m1_streams[stat_avail->sync_id].wait.engine[HK_SYNC_CDM] == 1);

   /* --- L2: In-pass TOP_OF_PIPE / NONE timestamp keeps HK_SYNC_ALL. */
   list_for_each_entry_safe(struct hk_cs, iter, &cmd->control_streams, node) {
      list_del(&iter->node);
      hk_cs_destroy(iter);
   }
   cmd->current_cs.cs = cmd->current_cs.gfx = NULL;
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);

   struct hk_cs *top_gfx = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   cmd->current_cs.gfx = top_gfx;
   hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                         VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                         hk_query_pool_to_handle(&ts_qp), 0);
   CHECK(top_gfx->sync_stages == HK_SYNC_ALL);

   struct hk_cs *none_gfx = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   cmd->current_cs.gfx = none_gfx;
   hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                         VK_PIPELINE_STAGE_2_NONE,
                         hk_query_pool_to_handle(&ts_qp), 1);
   CHECK(none_gfx->sync_stages == HK_SYNC_ALL);

   list_for_each_entry_safe(struct hk_cs, iter, &cmd->control_streams, node) {
      list_del(&iter->node);
      hk_cs_destroy(iter);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   util_dynarray_fini(&cmd->empty_barriers);
   util_dynarray_fini(&cmd->occlusion_accum);
   util_dynarray_fini(&cmd->query_adds);
   util_dynarray_fini(&cmd->query_writes);
   vk_object_base_finish(&stat_qp.vk.base);
   vk_object_base_finish(&ts_qp.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   free(pool);
   free(cmd);
   free(dev);
   return 0;
}

static int
test_cross_submit_overlap_and_image_writer_tracking(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_queue *queue = calloc(1, sizeof(*queue));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(dev && queue && cmd);

   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.params.max_commands_per_submission = 64;
   dev->dev.params.features = DRM_ASAHI_FEATURE_FRAGMENT_BARRIER;
   dev->dev.ops.submit = mock_submit;
   dev->dev.ops.syncobj_transfer = mock_syncobj_transfer;
   vk_object_base_init(&dev->vk, &queue->vk.base, VK_OBJECT_TYPE_QUEUE);
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   list_inithead(&cmd->control_streams);
   hk_sync_init(&queue->sync);
   queue->drm.syncobj = 99;

   struct vk_sync_type syncobj_type = {.finish = vk_drm_syncobj_finish};
   struct vk_drm_syncobj signal_syncobj = {
      .base = {.type = &syncobj_type},
      .syncobj = 77,
   };
   struct vk_drm_syncobj wait_syncobj = {
      .base = {.type = &syncobj_type},
      .syncobj = 55,
   };
   struct vk_sync_signal sig = {
      .sync = &signal_syncobj.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .signal_value = 0,
   };
   struct vk_sync_wait wt = {
      .sync = &wait_syncobj.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .wait_value = 0,
   };

   uint8_t buf[256] = {0};
   /* Submit 1: CDM #1 -> GRAPHICS barrier -> VDM #1 -> VDM #2 (redundant
    * cdm_barrier elided) -> TRANSFER CDM #2 (e.g. query copy). */
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_FRAGMENT, buf, sizeof(buf));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_MEMORY_READ_BIT);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT,
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_ACCESS_2_TRANSFER_READ_BIT);
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_TRANSFER, buf, sizeof(buf));

   struct vk_command_buffer *cbs[] = {&cmd->vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
   };

   mock_slice_count = 0;
   mock_transfer_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 4);
   /* VDM #1 waits on CDM #1; VDM #2 elides redundant cdm_barrier! */
   CHECK(mock_slices[0].cmds[1].cdm_barrier == 1);
   CHECK(mock_slices[0].cmds[2].cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(queue->sync.cdm_unwaited);

   /* Submit 2 (VDM-only with signal semaphore, e.g. present-blit): must NOT
    * fabricate cdm_barrier=0 on Submit 1's query copy, must defer vdm_barrier
    * to fragment, and must transfer queue->drm.syncobj to signal_syncobj! */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);

   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   struct vk_queue_submit submit_sig = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
      .signal_count = 1,
      .signals = &sig,
   };
   mock_slice_count = 0;
   mock_transfer_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit_sig) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 1);
   CHECK(mock_slices[0].cmds[0].cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[0].cmds[0].render_flags &
         DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT);
   CHECK(mock_slices[0].out_sync_count == 1 && mock_slices[0].out_handle == 99);
   CHECK(mock_transfer_count == 1);
   CHECK(mock_transfers[0].dst_handle == 77 && mock_transfers[0].dst_point == 0);
   CHECK(mock_transfers[0].src_handle == 99 &&
         mock_transfers[0].src_point == queue->drm.timeline_value);

   /* Empty wait at VK_PIPELINE_STAGE_2_NONE has empty execution scope and must
    * NOT import into queue->drm.syncobj (so neither signal-only submits nor
    * transfer_out_signals can deadlock on it). */
   struct vk_sync_wait wt_none = {
      .sync = &wait_syncobj.base,
      .stage_mask = VK_PIPELINE_STAGE_2_NONE,
      .wait_value = 0,
   };
   struct vk_queue_submit empty_none_wait = {
      .wait_count = 1,
      .waits = &wt_none,
   };
   mock_transfer_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &empty_none_wait) == VK_SUCCESS);
   CHECK(mock_transfer_count == 0);
   CHECK(queue->empty_wait_timeline == 0);

   /* Empty wait with a real stage scope (e.g. COMPUTE_SHADER) imports into
    * queue->drm.syncobj and sets queue->empty_wait_timeline so a subsequent
    * VDM-only submit with older unwaited CDM does NOT copy queue->drm.syncobj
    * to its out-signal, falling back to join->cdm_barrier=0 + direct out_syncs. */
   struct vk_sync_wait wt_empty_comp = {
      .sync = &wait_syncobj.base,
      .stage_mask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .wait_value = 0,
   };
   struct vk_queue_submit empty_comp_wait = {
      .wait_count = 1,
      .waits = &wt_empty_comp,
   };
   mock_transfer_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &empty_comp_wait) == VK_SUCCESS);
   CHECK(mock_transfer_count == 1 && mock_transfers[0].dst_handle == 99);
   CHECK(queue->empty_wait_timeline == queue->drm.timeline_value);

   mock_slice_count = 0;
   mock_transfer_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit_sig) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 1);
   CHECK(mock_slices[0].cmds[0].cdm_barrier == 0);
   CHECK(mock_slices[0].out_sync_count == 2);
   CHECK(mock_transfer_count == 0);
   queue->empty_wait_timeline = 0;
   queue->empty_wait_engines = 0;

   /* CDM-only submit waiting on semaphore S at ALL_COMMANDS sets
    * cdm_has_unjoined_wait so the first VDM command of the next VDM-only
    * submit joins CDM with cdm_barrier=0 (preserving wait ordering), and then
    * clears cdm_has_unjoined_wait. */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_sync_init(&queue->sync);
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   struct vk_queue_submit submit_wait = {
      .wait_count = 1,
      .waits = &wt,
      .command_buffer_count = 1,
      .command_buffers = cbs,
   };
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit_wait) == VK_SUCCESS);
   CHECK(queue->cdm_has_unjoined_wait);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 2);
   CHECK(mock_slices[0].cmds[0].cdm_barrier == 0);
   CHECK(mock_slices[0].cmds[1].cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(!queue->cdm_has_unjoined_wait);

   /* CDM-only submit waiting ONLY at COMPUTE_SHADER (disjoint from VDM) does
    * NOT set cdm_has_unjoined_wait, so a subsequent signal-less VDM-only
    * submit stays unblocked (cdm_barrier=NONE). */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_sync_init(&queue->sync);
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   struct vk_sync_wait wt_comp = {
      .sync = &wait_syncobj.base,
      .stage_mask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .wait_value = 0,
   };
   struct vk_queue_submit submit_comp_wait = {
      .wait_count = 1,
      .waits = &wt_comp,
      .command_buffer_count = 1,
      .command_buffers = cbs,
   };
   CHECK(hk_queue_submit(&queue->vk, &submit_comp_wait) == VK_SUCCESS);
   CHECK(!queue->cdm_has_unjoined_wait);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 1);
   CHECK(mock_slices[0].cmds[0].cdm_barrier == DRM_ASAHI_BARRIER_NONE);

   /* Image-writer & pre_raster_writes tracking for tiling deferral:
    * - R1 (image_store=false) -> ALL_GRAPHICS -> R2 (HK_READS_IMAGES, image_store=true):
    *   R2 defers because no prior render wrote a readable image.
    * - R2 -> ALL_GRAPHICS -> R3 (HK_READS_IMAGES, image_store=false):
    *   R3 does NOT defer because R2 wrote a readable image (RAW hazard).
    * - R3 -> ALL_GRAPHICS -> R4 (HK_READS_IMAGES, image_store=false):
    *   R4 defers again because R3 waited for R2 and wrote no readable image.
    * - R4 -> FRAGMENT->PRE_RASTER -> R5 (pre_raster_writes=true):
    *   R5 does NOT defer (fragment-read -> pre-raster-write WAR hazard).
    */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_sync_init(&queue->sync);
   queue->render_writer_pending = false;
   queue->render_image_writer_pending = false;

   struct hk_cs *r1 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   r1->image_store = false;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   struct hk_cs *r2 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   r2->pre_raster_reads = HK_READS_IMAGES;
   r2->image_store = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   struct hk_cs *r3 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   r3->pre_raster_reads = HK_READS_IMAGES;
   r3->image_store = false;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   struct hk_cs *r4 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   r4->pre_raster_reads = HK_READS_IMAGES;
   r4->image_store = false;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT);
   struct hk_cs *r5 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   r5->pre_raster_reads = HK_READS_IMAGES;
   r5->pre_raster_writes = true;

   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 5);
   CHECK(mock_slices[0].cmds[1].render_flags &
         DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT);
   CHECK(!(mock_slices[0].cmds[2].render_flags &
           DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));
   CHECK(mock_slices[0].cmds[3].render_flags &
         DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT);
   CHECK(!(mock_slices[0].cmds[4].render_flags &
           DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   vk_object_base_finish(&cmd->vk.base);
   hk_gpu_busy_finish(queue);
   vk_object_base_finish(&queue->vk.base);
   free(cmd);
   free(queue);
   free(dev);
   return 0;
}

static int
test_query_stats_overlap_and_tiling_watermark(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_queue *queue = calloc(1, sizeof(*queue));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   uint8_t *upload_mem = calloc(1, HK_CMD_BO_SIZE);
   CHECK(dev && queue && cmd && upload_mem);

   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.ops.submit = mock_submit;
   dev->dev.ops.syncobj_transfer = mock_syncobj_transfer;
   dev->dev.params.features = DRM_ASAHI_FEATURE_FRAGMENT_BARRIER;
   dev->dev.params.max_commands_per_submission = 64;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   vk_object_base_init(&dev->vk, &queue->vk.base, VK_OBJECT_TYPE_QUEUE);
   hk_gpu_busy_init(queue);
   hk_sync_init(&queue->sync);
   queue->drm.id = 1;
   queue->drm.syncobj = 99;

   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   cmd->occlusion_accum = UTIL_DYNARRAY_INIT;
   cmd->query_adds = UTIL_DYNARRAY_INIT;
   cmd->query_writes = UTIL_DYNARRAY_INIT;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = upload_mem;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
   list_inithead(&cmd->control_streams);

   struct agx_va pool_va = {.addr = 0x3000000000ull, .size_B = 4096};
   struct agx_bo pool_bo = {.va = &pool_va};
   struct hk_query_pool qpool = {
      .vk = {
         .query_type = VK_QUERY_TYPE_PIPELINE_STATISTICS,
         .query_count = 4,
         .pipeline_statistics =
            VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
            VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT |
            VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
            VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT,
      },
      .bo = &pool_bo,
      .query_start = 64,
      .query_stride = 32,
   };
   vk_object_base_init(&dev->vk, &qpool.vk.base, VK_OBJECT_TYPE_QUERY_POOL);

   struct hk_buffer dst_buf = {
      .vk = {
         .device_address = 0x4000000000ull,
         .size = 4096,
      },
   };
   vk_object_base_init(&dev->vk, &dst_buf.vk.base, VK_OBJECT_TYPE_BUFFER);

   struct vk_command_buffer *cbs[1] = {&cmd->vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
   };
   uint8_t buf[256] = {0};

   /* Part 1: Real query lifecycle (BeginQuery -> renders -> EndQuery ->
    * CopyQueryPoolResults) + render-split watermark across a slice boundary:
    * Force max_commands_per_submission = 3 so Q3 (idx 3, non-deferred, waits
    * on Q2) ends slice 0 and Q4 (idx 4, split continuation with wait=3,
    * wait_tiling=2, HK_READS_IMAGES) opens slice 1. */
   dev->dev.params.max_commands_per_submission = 3;
   hk_CmdBeginQueryIndexedEXT(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&qpool), 0, 0, 0);
   CHECK(cmd->state.gfx.descriptors.root.draw.pipeline_stats_flags ==
         qpool.vk.pipeline_statistics);

   struct hk_cs *q1 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   q1->writes_query_stats = true;
   q1->pre_raster_writes_query_stats = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   struct hk_cs *q2 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   q2->pre_raster_reads = HK_READS_BUFFERS | HK_READS_IMAGES;
   q2->writes_query_stats = true;
   q2->pre_raster_writes_query_stats = true;
   q2->image_store = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   struct hk_cs *q3 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   q3->pre_raster_reads = HK_READS_IMAGES;
   q3->image_store = true;
   /* Render split continuation: only fragment depends on q3; wait_tiling stays 2. */
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
   struct hk_cs *q4 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   q4->pre_raster_reads = HK_READS_IMAGES;
   q4->image_store = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   struct hk_cs *q5 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   q5->pre_raster_reads = HK_READS_IMAGES;
   q5->writes_query_stats = true;

   /* Real EndQuery + CopyQueryPoolResults must flush query availability and
    * emit a CDM stream waiting on Q5 (no manual barrier needed). */
   hk_CmdEndQueryIndexedEXT(hk_cmd_buffer_to_handle(cmd),
                            hk_query_pool_to_handle(&qpool), 0, 0);
   CHECK(cmd->state.gfx.descriptors.root.draw.pipeline_stats_flags == 0);
   hk_CmdCopyQueryPoolResults(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&qpool), 0, 1,
                              hk_buffer_to_handle(&dst_buf), 0, 64,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   hk_cmd_buffer_end_compute(cmd);
   /* Trailing independent compute CS so CopyQueryPoolResults is not the last
    * command in the final slice (queue join cannot supply its vdm_barrier). */
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));

   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   /* 5 VDM + 3 CDM (flush + copy + trailing compute) = 8 cmds across 3 slices:
    * [3, 3, 2]. */
   CHECK(mock_slice_count == 3);
   CHECK(mock_slices[0].cmd_count == 3 && mock_slices[1].cmd_count == 3 &&
         mock_slices[2].cmd_count == 2);
   /* Slice 0: Q1, Q2 (deferred, waits on Q1), Q3 (non-deferred, waits on Q2). */
   CHECK(mock_slices[0].cmds[1].vdm_barrier == 1 &&
         (mock_slices[0].cmds[1].render_flags &
          DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));
   CHECK(mock_slices[0].cmds[2].vdm_barrier == 2 &&
         !(mock_slices[0].cmds[2].render_flags &
           DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));
   /* Slice 1: Q4 crosses slice boundary; watermark=2 satisfies wait_tiling=2,
    * while retaining its rebased fragment wait (0 = all of slice 0 incl. Q3). */
   CHECK(mock_slices[1].cmds[0].vdm_barrier == 0 &&
         (mock_slices[1].cmds[0].render_flags &
          DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));
   /* Q5 has wait_tiling=4 > watermark=2 and Q4 wrote image_store -> non-deferred. */
   CHECK(mock_slices[1].cmds[1].vdm_barrier == 1 &&
         !(mock_slices[1].cmds[1].render_flags &
           DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));
   /* hk_flush_query_writes CDM waits on Q5 (local index 2 in slice 1). */
   CHECK(mock_slices[1].cmds[2].cmd_type == DRM_ASAHI_CMD_COMPUTE &&
         mock_slices[1].cmds[2].vdm_barrier == 2);
   /* Slice 2: CopyQueryPoolResults CDM is cmds[0] (not join) and waits on Q5
    * (rebased to 0 = prior slice); trailing compute cmds[1] gets no join wait
    * because cmds[0] already set slice_waits_vdm. */
   CHECK(mock_slices[2].cmds[0].cmd_type == DRM_ASAHI_CMD_COMPUTE &&
         mock_slices[2].cmds[0].vdm_barrier == 0);
   CHECK(mock_slices[2].cmds[1].cmd_type == DRM_ASAHI_CMD_COMPUTE &&
         mock_slices[2].cmds[1].vdm_barrier == DRM_ASAHI_BARRIER_NONE);

   /* Part 2: Cross-submit watermark reset + cross-submit ResetQueryPool:
    * Submit 2 has a render with image_store=true followed by Submit 3 with a
    * render reading images (wait_tiling=0) -> Submit 3 must NOT inherit Submit 1
    * or Submit 2's watermark; then Submit 4 calls real hk_CmdResetQueryPool ->
    * CDM waits on Submit 3's render (vdm_barrier=0). */
   dev->dev.params.max_commands_per_submission = 64;
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   struct hk_cs *s2_r = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   s2_r->image_store = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   struct hk_cs *s3_r = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   s3_r->pre_raster_reads = HK_READS_IMAGES;
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 1);
   CHECK(mock_slices[0].cmds[0].vdm_barrier == 0 &&
         !(mock_slices[0].cmds[0].render_flags &
           DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_CmdResetQueryPool(hk_cmd_buffer_to_handle(cmd),
                        hk_query_pool_to_handle(&qpool), 0, 1);
   hk_cmd_buffer_end_compute(cmd);
   /* Trailing VDM render so ResetQueryPool is not the last command (queue join
    * cannot supply its vdm_barrier) and to verify Reset's HK_SYNC_ALL blocks
    * subsequent VDM tiling via cdm_barrier=1. */
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 2);
   CHECK(mock_slices[0].cmds[0].cmd_type == DRM_ASAHI_CMD_COMPUTE &&
         mock_slices[0].cmds[0].vdm_barrier == 0);
   CHECK(mock_slices[0].cmds[1].cmd_type == DRM_ASAHI_CMD_RENDER &&
         mock_slices[0].cmds[1].cdm_barrier == 1);

   /* Part 3: hk_track_render_writes() retirement using s->wait (not wait_tiling):
    * W1 (merge_writes=true, image_store=true) -> ALL_GRAPHICS -> W2 (no reads,
    * defers on W1, merge_writes=true, image_store=true) -> ALL_GRAPHICS->FRAGMENT
    * -> W3 (HK_READS_BUFFERS | HK_READS_IMAGES, wait=2 (W2), wait_tiling=1 (W1)).
    * W3 does NOT defer, waiting on W2 (immediate predecessor), so BOTH
    * render_writer_pending and render_image_writer_pending MUST clear. */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_sync_init(&queue->sync);
   queue->render_writer_pending = false;
   queue->render_image_writer_pending = false;

   struct hk_cs *w1 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   w1->merge_writes = true;
   w1->image_store = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   struct hk_cs *w2 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   w2->pre_raster_reads = 0;
   w2->merge_writes = true;
   w2->image_store = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   struct hk_cs *w3 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   w3->pre_raster_reads = HK_READS_BUFFERS | HK_READS_IMAGES;

   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 3);
   CHECK(mock_slices[0].cmds[1].vdm_barrier == 1 &&
         (mock_slices[0].cmds[1].render_flags &
          DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));
   CHECK(mock_slices[0].cmds[2].vdm_barrier == 2 &&
         !(mock_slices[0].cmds[2].render_flags &
           DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));
   CHECK(!queue->render_writer_pending);
   CHECK(!queue->render_image_writer_pending);

   /* Also verify Q4 in-slice exact barrier index (wait=3, wait_tiling=2). */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_sync_init(&queue->sync);
   queue->render_writer_pending = false;
   queue->render_image_writer_pending = false;

   struct hk_cs *s1 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   s1->image_store = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   struct hk_cs *s2 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   s2->pre_raster_reads = HK_READS_IMAGES;
   s2->image_store = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
   struct hk_cs *s3 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   s3->pre_raster_reads = HK_READS_IMAGES;

   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 3);
   CHECK(mock_slices[0].cmds[1].vdm_barrier == 1 &&
         !(mock_slices[0].cmds[1].render_flags &
           DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));
   CHECK(mock_slices[0].cmds[2].vdm_barrier == 2 &&
         (mock_slices[0].cmds[2].render_flags &
          DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));

   /* Part 4: Private HK_SYNC_QUERY flush at Frame N end must NOT stall Frame
    * N+1's VDM clear / shadow render with cdm_barrier=0 across ALL_COMMANDS /
    * TRANSFER barriers, while preserving out-sync coverage (transfer_out_signals)
    * and keeping explicit CopyQueryPoolResults (HK_SYNC_TRANSFER) -> VERTEX
    * barriers synchronized. */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_sync_init(&queue->sync);
   queue->render_writer_pending = false;
   queue->render_image_writer_pending = false;

   /* Submit A (Frame N): VDM render -> EndQuery -> hk_flush_query_writes CDM. */
   hk_CmdBeginQueryIndexedEXT(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&qpool), 0, 0, 0);
   struct hk_cs *fn_r = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   fn_r->writes_query_stats = true;
   hk_CmdEndQueryIndexedEXT(hk_cmd_buffer_to_handle(cmd),
                            hk_query_pool_to_handle(&qpool), 0, 0);
   hk_flush_query_writes(cmd);
   hk_cmd_buffer_end_compute(cmd);
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 2);
   CHECK(mock_slices[0].cmds[1].cmd_type == DRM_ASAHI_CMD_COMPUTE &&
         mock_slices[0].cmds[1].vdm_barrier == 1);
   CHECK(queue->sync.cdm_unwaited);

   /* Submit B (Present blit, VDM-only with signal): must transfer out-sync
    * from queue->drm.syncobj without setting cdm_barrier=0. */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   struct vk_sync_type syncobj_type = {.finish = vk_drm_syncobj_finish};
   struct vk_drm_syncobj out_sync = {
      .base = {.type = &syncobj_type},
      .syncobj = 777,
   };
   struct vk_sync_signal out_sig = {
      .sync = &out_sync.base,
      .signal_value = 0,
   };
   struct vk_queue_submit sig_submit = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
      .signal_count = 1,
      .signals = &out_sig,
   };
   mock_slice_count = 0;
   mock_transfer_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &sig_submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 1);
   CHECK(mock_slices[0].cmds[0].cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_transfer_count == 1 && mock_transfers[0].dst_handle == 777 &&
         mock_transfers[0].src_handle == queue->drm.syncobj);

   /* Submit C (Frame N+1): ALL_COMMANDS -> CLEAR VDM clear + shadow VDM must
    * both stay unblocked by Frame N's private query flush CDM. */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_TRANSFER, buf, sizeof(buf));
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 2);
   CHECK(mock_slices[0].cmds[0].cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_slices[0].cmds[1].cdm_barrier == DRM_ASAHI_BARRIER_NONE);

   /* Submit C2: In-render ALL_COMMANDS timestamp MUST wait on Submit A's
    * private HK_SYNC_QUERY flush (cdm_barrier == 0) so the timestamp cannot
    * become visible before earlier queries complete. */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   struct hk_query_pool ts_pool = {
      .vk = {
         .query_type = VK_QUERY_TYPE_TIMESTAMP,
         .query_count = 2,
      },
      .bo = &pool_bo,
      .handle = 5,
      .query_start = 0,
      .query_stride = 8,
   };
   vk_object_base_init(&dev->vk, &ts_pool.vk.base, VK_OBJECT_TYPE_QUERY_POOL);
   struct hk_cs *ts_r = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   cmd->current_cs.gfx = ts_r;
   hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         hk_query_pool_to_handle(&ts_pool), 0);
   cmd->current_cs.gfx = NULL;
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 1);
   CHECK(mock_slices[0].cmds[0].cdm_barrier == 0);
   vk_object_base_finish(&ts_pool.vk.base);

   /* Submit D -> E: Explicit CopyQueryPoolResults (public HK_SYNC_TRANSFER)
    * followed by COPY -> VERTEX_SHADER barrier MUST still wait via cdm_barrier=0. */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_CmdCopyQueryPoolResults(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&qpool), 0, 1,
                              hk_buffer_to_handle(&dst_buf), 0, 64,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   hk_cmd_buffer_end_compute(cmd);
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 1);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT,
                       VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 1);
   CHECK(mock_slices[0].cmds[0].cdm_barrier == 0);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   util_dynarray_fini(&cmd->occlusion_accum);
   util_dynarray_fini(&cmd->query_adds);
   util_dynarray_fini(&cmd->query_writes);
   vk_object_base_finish(&dst_buf.vk.base);
   vk_object_base_finish(&qpool.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   hk_gpu_busy_finish(queue);
   vk_object_base_finish(&queue->vk.base);
   free(upload_mem);
   free(cmd);
   free(queue);
   free(dev);
   return 0;
}

static int
test_per_image_tiling_deferral(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_queue *queue = calloc(1, sizeof(*queue));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(dev && queue && cmd);

   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.fd = -1;
   dev->dev.ops.submit = mock_submit;
   dev->dev.ops.syncobj_transfer = mock_syncobj_transfer;
   dev->dev.params.features = DRM_ASAHI_FEATURE_FRAGMENT_BARRIER;
   dev->dev.params.max_commands_per_submission = 64;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   vk_object_base_init(&dev->vk, &queue->vk.base, VK_OBJECT_TYPE_QUEUE);
   hk_gpu_busy_init(queue);
   hk_sync_init(&queue->sync);
   queue->drm.id = 1;
   queue->drm.syncobj = 99;

   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   list_inithead(&cmd->control_streams);

   struct vk_command_buffer *cbs[1] = {&cmd->vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
   };
   uint8_t buf[256] = {0};

   /* Part 1: Exact VkImage sync_id matching in hk_defer_render_wait:
    * - R1 writes RT 10 -> ALL_GRAPHICS -> R2 reads private heightmap 42:
    *   DEFERRED (disjoint non-alias images).
    * - R2 writes RT 20 -> ALL_GRAPHICS -> R3 reads RT 10 (still pending!):
    *   NOT DEFERRED (true render-to-VS/TES dependency).
    * - R3 writes swapchain/external 200 (alias=true) -> ALL_GRAPHICS ->
    *   R4 reads private heightmap 42 (alias=false): DEFERRED!
    * - R4 writes nothing -> ALL_GRAPHICS -> R5 reads aliased 201 (alias=true):
    *   NOT DEFERRED (both pending writer 200 and reader 201 are alias-capable).
    * - R5 writes RT 30 + merge_writes=true -> ALL_GRAPHICS ->
    *   R6 reads private heightmap 42: NOT DEFERRED (FS storage write). */
   struct hk_cs *r1 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   r1->image_store = true;
   r1->written_image_ids[0] = 10;
   r1->written_image_count = 1;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);

   struct hk_cs *r2 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   r2->pre_raster_reads = HK_READS_IMAGES;
   r2->pre_raster_images_tracked = true;
   r2->pre_raster_image_ids[0] = 42;
   r2->pre_raster_image_count = 1;
   r2->image_store = true;
   r2->written_image_ids[0] = 20;
   r2->written_image_count = 1;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);

   struct hk_cs *r3 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   r3->pre_raster_reads = HK_READS_IMAGES;
   r3->pre_raster_images_tracked = true;
   r3->pre_raster_image_ids[0] = 10;
   r3->pre_raster_image_count = 1;
   r3->image_store = true;
   r3->written_image_ids[0] = 200;
   r3->written_image_count = 1;
   r3->written_image_alias = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);

   struct hk_cs *r4 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   r4->pre_raster_reads = HK_READS_IMAGES;
   r4->pre_raster_images_tracked = true;
   r4->pre_raster_image_ids[0] = 42;
   r4->pre_raster_image_count = 1;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);

   struct hk_cs *r5 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   r5->pre_raster_reads = HK_READS_IMAGES;
   r5->pre_raster_images_tracked = true;
   r5->pre_raster_image_ids[0] = 201;
   r5->pre_raster_image_count = 1;
   r5->pre_raster_reads_alias_image = true;
   r5->image_store = true;
   r5->written_image_ids[0] = 30;
   r5->written_image_count = 1;
   r5->merge_writes = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT);

   struct hk_cs *r6 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   r6->pre_raster_reads = HK_READS_IMAGES;
   r6->pre_raster_images_tracked = true;
   r6->pre_raster_image_ids[0] = 42;
   r6->pre_raster_image_count = 1;

   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 6);
   /* R2 defers (42 != 10). */
   CHECK(mock_slices[0].cmds[1].render_flags &
         DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT);
   /* R3 waits non-deferred (10 in {10, 20}). */
   CHECK(!(mock_slices[0].cmds[2].render_flags &
           DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));
   /* R4 defers (42 is private, 200 is external/alias). */
   CHECK(mock_slices[0].cmds[3].render_flags &
         DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT);
   /* R5 waits non-deferred (both 200 and 201 are alias-capable). */
   CHECK(!(mock_slices[0].cmds[4].render_flags &
           DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));
   /* R6 waits non-deferred (R5 had merge_writes=true). */
   CHECK(!(mock_slices[0].cmds[5].render_flags &
           DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT));

   /* Part 2: End-to-end NIR binding extraction + descriptor set & push
    * descriptor tracking + hk_apple9_prepare_draw_ex:
    * Shared descriptor set 0 has binding 0 (TES heightmap, id=42), binding 1
    * (FS shadow map, id=10), binding 2 (UAB binding). */
   struct {
      struct hk_descriptor_set_layout base;
      struct hk_descriptor_set_binding_layout extra[3];
   } layout_storage = {0};
   struct hk_descriptor_set_layout *layout = &layout_storage.base;
   vk_object_base_init(&dev->vk, &layout->vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   layout->binding_count = 3;
   layout->image_track_count = 2;
   layout->non_variable_descriptor_buffer_size = 3 * sizeof(struct hk_apple9_image_part);
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .array_size = 1,
      .offset = 0,
      .stride = sizeof(struct hk_apple9_image_part),
      .image_track_idx = 0,
   };
   layout->binding[1] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .array_size = 1,
      .offset = sizeof(struct hk_apple9_image_part),
      .stride = sizeof(struct hk_apple9_image_part),
      .image_track_idx = 1,
   };
   layout->binding[2] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .array_size = 1,
      .offset = 2 * sizeof(struct hk_apple9_image_part),
      .stride = sizeof(struct hk_apple9_image_part),
      .image_track_idx = UINT16_MAX,
   };

   /* Build a minimal NIR shader sampling ONLY binding 0 in set 0. */
   const nir_shader_compiler_options nir_opts = {0};
   nir_builder nb = nir_builder_init_simple_shader(MESA_SHADER_TESS_EVAL,
                                                   &nir_opts, "tes_heightmap");
   nir_def *handle0 =
      nir_bindless_image_agx(&nb, nir_imm_int(&nb, 0), .desc_set = 0);
   nir_tex_instr *tex = nir_tex_instr_create(nb.shader, 2);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&nb, 0.5f, 0.5f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle0);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&nb, &tex->instr);

   struct vk_descriptor_set_layout *set_layouts[1] = {&layout->vk};
   struct hk_api_shader tes_sh = {0};
   tes_sh.pre_raster_reads = hk_nir_pre_raster_reads(nb.shader);
   hk_nir_pre_raster_image_bindings(nb.shader, 1, set_layouts,
                                    &tes_sh.pre_raster_images);
   CHECK(tes_sh.pre_raster_reads == HK_READS_IMAGES);
   CHECK(!tes_sh.pre_raster_images.overflow);
   CHECK(tes_sh.pre_raster_images.bindings[0] == BITFIELD64_BIT(0));
   ralloc_free(nb.shader);

   struct hk_image img_rt = {.sync_id = 10, .has_unsafe_alias = false};
   struct hk_image img_hmap = {.sync_id = 42, .has_unsafe_alias = false};
   struct hk_image_view view_rt = {.vk = {.image = &img_rt.vk}, .plane_count = 1};
   struct hk_image_view view_hmap = {.vk = {.image = &img_hmap.vk}, .plane_count = 1};
   vk_object_base_init(&dev->vk, &view_rt.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   vk_object_base_init(&dev->vk, &view_hmap.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);

   uint8_t set_mem[3 * sizeof(struct hk_apple9_image_part)] = {0};
   uint64_t set_track[2] = {0, 0};
   struct hk_descriptor_set dset = {
      .layout = layout,
      .mapped_ptr = set_mem,
      .size = sizeof(set_mem),
      .image_sync_ids = set_track,
   };
   vk_object_base_init(&dev->vk, &dset.base, VK_OBJECT_TYPE_DESCRIPTOR_SET);

   /* Write heightmap (42) to binding 0 and RT (10) to binding 1. */
   const VkDescriptorImageInfo info_hmap = {
      .imageView = hk_image_view_to_handle(&view_hmap),
   };
   const VkDescriptorImageInfo info_rt = {
      .imageView = hk_image_view_to_handle(&view_rt),
   };
   const VkWriteDescriptorSet writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&dset),
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &info_hmap,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&dset),
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &info_rt,
      },
   };
   hk_UpdateDescriptorSets(hk_device_to_handle(dev), 2, writes, 0, NULL);
   CHECK(set_track[0] == 42 && set_track[1] == 10);

   /* Draw using dset: only binding 0 (42) is read by TES, NOT binding 1 (10)! */
   struct hk_cs *draw_cs = calloc(1, sizeof(*draw_cs));
   CHECK(draw_cs);
   draw_cs->type = HK_CS_VDM;
   cmd->current_cs.gfx = draw_cs;
   cmd->state.gfx.shaders[MESA_SHADER_TESS_EVAL] = &tes_sh;
   cmd->state.gfx.descriptors.sets[0] = &dset;
   cmd->state.gfx.descriptors.descriptor_buffer_sets = 0;
   cmd->state.gfx.descriptors.push_bound_sets = 0;
   CHECK(hk_apple9_prepare_draw_ex(cmd, false, true, true));
   CHECK(draw_cs->pre_raster_images_tracked);
   CHECK(!draw_cs->pre_raster_image_wildcard);
   CHECK(draw_cs->pre_raster_image_count == 1 &&
         draw_cs->pre_raster_image_ids[0] == 42);
   hk_cs_destroy(draw_cs);

   /* Overwrite binding 0 with RT (10) -> single-element overwrite updates slot! */
   const VkWriteDescriptorSet write_rt0 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&dset),
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &info_rt,
   };
   hk_UpdateDescriptorSets(hk_device_to_handle(dev), 1, &write_rt0, 0, NULL);
   CHECK(set_track[0] == 10);

   draw_cs = calloc(1, sizeof(*draw_cs));
   CHECK(draw_cs);
   draw_cs->type = HK_CS_VDM;
   cmd->current_cs.gfx = draw_cs;
   CHECK(hk_apple9_prepare_draw_ex(cmd, false, true, true));
   CHECK(draw_cs->pre_raster_images_tracked && !draw_cs->pre_raster_image_wildcard);
   CHECK(draw_cs->pre_raster_image_count == 1 &&
         draw_cs->pre_raster_image_ids[0] == 10);
   hk_cs_destroy(draw_cs);

   /* Push descriptor set: heightmap (42) in binding 0, RT (10) in binding 1. */
   struct hk_push_descriptor_set *push = calloc(1, sizeof(*push));
   CHECK(push);
   const VkWriteDescriptorSet push_writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &info_hmap,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &info_rt,
      },
   };
   hk_push_descriptor_set_update(push, layout, 2, push_writes);
   cmd->state.gfx.descriptors.sets[0] = NULL;
   cmd->state.gfx.descriptors.push[0] = push;
   cmd->state.gfx.descriptors.push_bound_sets = BITFIELD_BIT(0);
   draw_cs = calloc(1, sizeof(*draw_cs));
   CHECK(draw_cs);
   draw_cs->type = HK_CS_VDM;
   cmd->current_cs.gfx = draw_cs;
   CHECK(hk_apple9_prepare_draw_ex(cmd, false, true, true));
   CHECK(draw_cs->pre_raster_images_tracked && !draw_cs->pre_raster_image_wildcard);
   CHECK(draw_cs->pre_raster_image_count == 1 &&
         draw_cs->pre_raster_image_ids[0] == 42);
   hk_cs_destroy(draw_cs);

   /* UAB binding (binding 2) -> conservative wildcard. */
   tes_sh.pre_raster_images.bindings[0] = BITFIELD64_BIT(2);
   cmd->state.gfx.descriptors.sets[0] = &dset;
   cmd->state.gfx.descriptors.push_bound_sets = 0;
   draw_cs = calloc(1, sizeof(*draw_cs));
   CHECK(draw_cs);
   draw_cs->type = HK_CS_VDM;
   cmd->current_cs.gfx = draw_cs;
   CHECK(hk_apple9_prepare_draw_ex(cmd, false, true, true));
   CHECK(draw_cs->pre_raster_image_wildcard);
   hk_cs_destroy(draw_cs);

   /* Descriptor buffer -> conservative wildcard. */
   tes_sh.pre_raster_images.bindings[0] = BITFIELD64_BIT(0);
   cmd->state.gfx.descriptors.sets[0] = NULL;
   cmd->state.gfx.descriptors.descriptor_buffer_sets = BITFIELD_BIT(0);
   draw_cs = calloc(1, sizeof(*draw_cs));
   CHECK(draw_cs);
   draw_cs->type = HK_CS_VDM;
   cmd->current_cs.gfx = draw_cs;
   CHECK(hk_apple9_prepare_draw_ex(cmd, false, true, true));
   CHECK(draw_cs->pre_raster_image_wildcard);
   hk_cs_destroy(draw_cs);

   /* vkCopyDescriptorSets propagates tracked image sync tokens, and array
    * bindings (array_size > 1) merge distinct images to wildcard. */
   struct {
      struct hk_descriptor_set_layout base;
      struct hk_descriptor_set_binding_layout extra[2];
   } arr_layout_storage = {0};
   struct hk_descriptor_set_layout *arr_layout = &arr_layout_storage.base;
   vk_object_base_init(&dev->vk, &arr_layout->vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   arr_layout->binding_count = 2;
   arr_layout->image_track_count = 2;
   arr_layout->non_variable_descriptor_buffer_size =
      3 * sizeof(struct hk_apple9_image_part);
   arr_layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .array_size = 1,
      .offset = 0,
      .stride = sizeof(struct hk_apple9_image_part),
      .image_track_idx = 0,
   };
   arr_layout->binding[1] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .array_size = 2,
      .offset = sizeof(struct hk_apple9_image_part),
      .stride = sizeof(struct hk_apple9_image_part),
      .image_track_idx = 1,
   };
   uint8_t arr_mem[3 * sizeof(struct hk_apple9_image_part)] = {0};
   uint64_t arr_track[2] = {0, 0};
   struct hk_descriptor_set arr_set = {
      .layout = arr_layout,
      .mapped_ptr = arr_mem,
      .size = sizeof(arr_mem),
      .image_sync_ids = arr_track,
   };
   vk_object_base_init(&dev->vk, &arr_set.base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   const VkCopyDescriptorSet copy_desc = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&dset),
      .srcBinding = 0,
      .dstSet = hk_descriptor_set_to_handle(&arr_set),
      .dstBinding = 0,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(hk_device_to_handle(dev), 0, NULL, 1, &copy_desc);
   CHECK(arr_track[0] == 10);

   /* Array binding: writing two distinct images merges to wildcard. */
   const VkDescriptorImageInfo arr_infos[2] = {info_hmap, info_rt};
   const VkWriteDescriptorSet arr_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&arr_set),
      .dstBinding = 1,
      .descriptorCount = 2,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = arr_infos,
   };
   hk_UpdateDescriptorSets(hk_device_to_handle(dev), 1, &arr_write, 0, NULL);
   CHECK(arr_track[1] == HK_IMAGE_SYNC_WILDCARD);
   vk_object_base_finish(&arr_set.base);
   vk_object_base_finish(&arr_layout->vk.base);

   /* Part 3: Verify pending-ID saturation (> HK_QUEUE_MAX_PENDING_IMAGES) sets
    * overflow and failed submit rolls back queue rw state. */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   hk_sync_init(&queue->sync);
   queue->render_writer_pending = false;
   queue->render_image_writer_pending = false;
   queue->pending_image_count = 0;
   queue->pending_image_overflow = false;

   /* Populate 128 distinct pending images via 16 renders x 8 images each, then
    * add a 129th -> pending_image_overflow must become true. */
   for (unsigned r = 0; r < 16; ++r) {
      struct hk_cs *w = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
      w->image_store = true;
      w->written_image_count = 8;
      for (unsigned k = 0; k < 8; ++k)
         w->written_image_ids[k] = 1000 + r * 8 + k;
   }
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(queue->pending_image_count == HK_QUEUE_MAX_PENDING_IMAGES);
   CHECK(!queue->pending_image_overflow);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   struct hk_cs *w129 = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   w129->image_store = true;
   w129->written_image_count = 1;
   w129->written_image_ids[0] = 9999;
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
   CHECK(queue->pending_image_overflow);

   /* Failed submit must NOT mutate queue->pending_image_overflow or count. */
   queue->pending_image_overflow = false;
   queue->pending_image_count = 1;
   queue->pending_images[0] = (struct hk_pending_image){.sync_id = 10, .timeline = 1};
   queue->render_image_writer_pending = true;
   dev->dev.ops.submit = mock_submit_fail;
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &submit) == VK_ERROR_DEVICE_LOST);
   CHECK(queue->pending_image_count == 1 && queue->pending_images[0].sync_id == 10);
   CHECK(!queue->pending_image_overflow);
   dev->dev.ops.submit = mock_submit;

   cmd->current_cs.gfx = NULL;
   free(push);
   vk_object_base_finish(&dset.base);
   vk_object_base_finish(&view_hmap.vk.base);
   vk_object_base_finish(&view_rt.vk.base);
   vk_object_base_finish(&layout->vk.base);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   vk_object_base_finish(&cmd->vk.base);
   hk_gpu_busy_finish(queue);
   vk_object_base_finish(&queue->vk.base);
   free(cmd);
   free(queue);
   free(dev);
   return 0;
}

static int
test_wsi_present_syncobj_ordering(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_queue *queue = calloc(1, sizeof(*queue));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(dev && queue && cmd);

   dev->dev.fd = -1;
   dev->dev.params.max_commands_per_submission = 64;
   dev->dev.params.features = DRM_ASAHI_FEATURE_FRAGMENT_BARRIER;
   dev->dev.ops.submit = mock_submit;
   dev->dev.ops.syncobj_transfer = mock_syncobj_transfer;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   vk_object_base_init(&dev->vk, &queue->vk.base, VK_OBJECT_TYPE_QUEUE);
   queue->drm.id = 1;
   queue->drm.syncobj = 99;
   queue->drm.timeline_value = 1;
   queue->drm.present_syncobj = 100;
   queue->drm.present_timeline_value = 1;
   queue->drm.present_joined_value = 1;
   hk_sync_init(&queue->sync);

   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   list_inithead(&cmd->control_streams);

   struct vk_sync_type syncobj_type = { .finish = vk_drm_syncobj_finish };
   struct vk_drm_syncobj wait_a = {
      .base = { .type = &syncobj_type },
      .syncobj = 201,
   };
   struct vk_drm_syncobj fence_a = {
      .base = { .type = &syncobj_type },
      .syncobj = 202,
   };
   struct vk_drm_syncobj fence_b = {
      .base = { .type = &syncobj_type },
      .syncobj = 203,
   };
   struct vk_drm_syncobj app_sig = {
      .base = { .type = &syncobj_type },
      .syncobj = 204,
   };

   uint8_t buf[64] = {0};
   struct vk_command_buffer *cbs[1] = { &cmd->vk };

   /* Seed an unwaited CDM (e.g. end-of-frame query flush) on the queue. */
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   add_test_cs(cmd, HK_CS_CDM, HK_SYNC_QUERY, buf, sizeof(buf));
   struct vk_queue_submit frame_n = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
   };
   mock_slice_count = 0;
   mock_transfer_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &frame_n) == VK_SUCCESS);
   CHECK(queue->drm.timeline_value == 2);
   CHECK(queue->sync.cdm_unwaited);

   /* 1. WSI Present A waits on wait_a and signals fence_a: imports wait_a onto
    *    queue->drm.present_syncobj (100), signals fence_a from 100@2, leaves
    *    queue->drm.syncobj (99) and queue->empty_wait_timeline untouched! */
   struct vk_sync_wait wt_a = {
      .sync = &wait_a.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .wait_value = 0,
   };
   struct vk_sync_signal sig_a = {
      .sync = &fence_a.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .signal_value = 0,
   };
   struct vk_queue_submit present_a = {
      .wait_count = 1,
      .waits = &wt_a,
      .signal_count = 1,
      .signals = &sig_a,
   };
   mock_transfer_count = 0;
   struct hk_queue *prev = hk_queue_wsi_present_begin(queue);
   CHECK(hk_queue_submit(&queue->vk, &present_a) == VK_SUCCESS);
   hk_queue_wsi_present_end(prev);
   CHECK(mock_transfer_count == 2);
   CHECK(mock_transfers[0].dst_handle == 100 && mock_transfers[0].dst_point == 2);
   CHECK(mock_transfers[0].src_handle == 201);
   CHECK(mock_transfers[1].dst_handle == 202);
   CHECK(mock_transfers[1].src_handle == 100 && mock_transfers[1].src_point == 2);
   CHECK(queue->drm.timeline_value == 2);
   CHECK(queue->drm.present_timeline_value == 2);
   CHECK(queue->empty_wait_timeline == 0);

   /* 2. WSI Present B (0 waits, signals fence_b): inherits present_syncobj@2
    *    so fence_b cannot signal ahead of fence_a! */
   struct vk_sync_signal sig_b = {
      .sync = &fence_b.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .signal_value = 0,
   };
   struct vk_queue_submit present_b = {
      .signal_count = 1,
      .signals = &sig_b,
   };
   mock_transfer_count = 0;
   prev = hk_queue_wsi_present_begin(queue);
   CHECK(hk_queue_submit(&queue->vk, &present_b) == VK_SUCCESS);
   hk_queue_wsi_present_end(prev);
   CHECK(mock_transfer_count == 1);
   CHECK(mock_transfers[0].dst_handle == 203);
   CHECK(mock_transfers[0].src_handle == 100 && mock_transfers[0].src_point == 2);
   CHECK(queue->empty_wait_timeline == 0);

   /* 3. Frame N+1 (VDM-only with signal app_sig): NOT stalled by WSI present's
    *    wait — zero in_syncs, cdm_barrier=NONE, transfer_out_signals active! */
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, buf, sizeof(buf));
   struct vk_sync_signal sig_app = {
      .sync = &app_sig.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .signal_value = 0,
   };
   struct vk_queue_submit frame_n1 = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
      .signal_count = 1,
      .signals = &sig_app,
   };
   mock_slice_count = 0;
   mock_transfer_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &frame_n1) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].cmd_count == 1);
   CHECK(mock_slices[0].in_sync_count == 0);
   CHECK(mock_slices[0].cmds[0].cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(mock_transfer_count == 1 && mock_transfers[0].dst_handle == 204 &&
         mock_transfers[0].src_handle == 99);

   /* 4. Earlier non-WSI empty wait sets empty_wait_timeline and survives a
    *    subsequent WSI present until consumed by the next real submit. */
   struct vk_queue_submit app_empty = {
      .wait_count = 1,
      .waits = &wt_a,
   };
   mock_transfer_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &app_empty) == VK_SUCCESS);
   CHECK(queue->empty_wait_timeline == queue->drm.timeline_value);
   CHECK(queue->empty_wait_engines ==
         (BITFIELD_BIT(HK_SYNC_RENDER) | BITFIELD_BIT(HK_SYNC_CDM)));
   uint64_t saved_empty = queue->empty_wait_timeline;

   prev = hk_queue_wsi_present_begin(queue);
   CHECK(hk_queue_submit(&queue->vk, &present_a) == VK_SUCCESS);
   hk_queue_wsi_present_end(prev);
   CHECK(queue->empty_wait_timeline == saved_empty);

   mock_slice_count = 0;
   mock_transfer_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &frame_n1) == VK_SUCCESS);
   CHECK(mock_slices[0].in_sync_count == 1 &&
         mock_slices[0].in_handle == 99 &&
         mock_slices[0].in_timeline_value == saved_empty);
   /* VDM-only inherited the wait, but CDM has not yet. */
   CHECK(queue->empty_wait_timeline == saved_empty);
   CHECK(queue->empty_wait_engines == BITFIELD_BIT(HK_SYNC_CDM));

   /* Subsequent CDM-only batch inherits saved_empty and retires it cleanly. */
   struct hk_cmd_buffer *cdm_cb = calloc(1, sizeof(*cdm_cb));
   CHECK(cdm_cb);
   vk_object_base_init(&dev->vk, &cdm_cb->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cdm_cb->sync_events = UTIL_DYNARRAY_INIT;
   cdm_cb->sync_remap = UTIL_DYNARRAY_INIT;
   cdm_cb->sync_first_event = UTIL_DYNARRAY_INIT;
   list_inithead(&cdm_cb->control_streams);
   add_test_cs(cdm_cb, HK_CS_CDM, HK_SYNC_COMPUTE, buf, sizeof(buf));
   struct vk_command_buffer *cdm_cbs[1] = {&cdm_cb->vk};
   struct vk_queue_submit cdm_submit = {
      .command_buffer_count = 1,
      .command_buffers = cdm_cbs,
   };
   mock_slice_count = 0;
   mock_transfer_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &cdm_submit) == VK_SUCCESS);
   CHECK(mock_slices[0].in_sync_count == 1 &&
         mock_slices[0].in_handle == 99 &&
         mock_slices[0].in_timeline_value == saved_empty);
   CHECK(queue->empty_wait_timeline == 0 && queue->empty_wait_engines == 0);
   list_for_each_entry_safe(struct hk_cs, cs, &cdm_cb->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cdm_cb->sync_events);
   util_dynarray_fini(&cdm_cb->sync_remap);
   util_dynarray_fini(&cdm_cb->sync_first_event);
   vk_object_base_finish(&cdm_cb->vk.base);
   free(cdm_cb);

   /* 5. Blit present (command_count > 0 inside WSI present) waits on earlier
    *    present_syncobj and mirrors queue->drm.syncobj into present_syncobj. */
   uint64_t pt_before = queue->drm.present_timeline_value;
   mock_slice_count = 0;
   mock_transfer_count = 0;
   prev = hk_queue_wsi_present_begin(queue);
   CHECK(hk_queue_submit(&queue->vk, &frame_n1) == VK_SUCCESS);
   hk_queue_wsi_present_end(prev);
   CHECK(mock_slices[0].in_sync_count == 1 &&
         mock_slices[0].in_handle == 100 &&
         mock_slices[0].in_timeline_value == pt_before);
   CHECK(queue->drm.present_timeline_value == pt_before + 1);
   CHECK(mock_transfer_count >= 1);
   CHECK(mock_transfers[mock_transfer_count - 1].dst_handle == 100 &&
         mock_transfers[mock_transfer_count - 1].dst_point == pt_before + 1 &&
         mock_transfers[mock_transfer_count - 1].src_handle == 99);

   /* 6. Immediate -> threaded transition joins present_syncobj onto
    *    queue->drm.syncobj once on an empty submit (even with STAGE_2_NONE
    *    wait / import_count == 0) AND sets empty_wait_timeline so a subsequent
    *    command-bearing threaded submit (e.g. present with timing CB) still
    *    waits on the earlier immediate present. */
   queue->vk.submit.mode = VK_QUEUE_SUBMIT_MODE_THREADED;
   struct vk_sync_wait wt_none = {
      .sync = &wait_a.base,
      .stage_mask = VK_PIPELINE_STAGE_2_NONE,
   };
   struct vk_queue_submit threaded_none_empty = {
      .wait_count = 1,
      .waits = &wt_none,
      .signal_count = 1,
      .signals = &sig_b,
   };
   mock_transfer_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &threaded_none_empty) == VK_SUCCESS);
   CHECK(mock_transfer_count == 2);
   CHECK(mock_transfers[0].dst_handle == 99 &&
         mock_transfers[0].src_handle == 100 &&
         mock_transfers[0].src_point == queue->drm.present_timeline_value);
   CHECK(mock_transfers[1].dst_handle == 203 &&
         mock_transfers[1].src_handle == 99);
   CHECK(queue->drm.present_joined_value == queue->drm.present_timeline_value);
   CHECK(queue->empty_wait_timeline == queue->drm.timeline_value);
   CHECK(queue->empty_wait_engines ==
         (BITFIELD_BIT(HK_SYNC_RENDER) | BITFIELD_BIT(HK_SYNC_CDM)));
   uint64_t join_tl = queue->empty_wait_timeline;

   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &frame_n1) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].in_sync_count == 1 &&
         mock_slices[0].in_handle == 99 &&
         mock_slices[0].in_timeline_value == join_tl);
   queue->empty_wait_timeline = 0;
   queue->empty_wait_engines = 0;

   /* 6b. Command-bearing threaded submit after a new immediate present waits
    *     on present_syncobj via in_syncs and advances present_joined_value. */
   queue->vk.submit.mode = VK_QUEUE_SUBMIT_MODE_IMMEDIATE;
   prev = hk_queue_wsi_present_begin(queue);
   CHECK(hk_queue_submit(&queue->vk, &present_a) == VK_SUCCESS);
   hk_queue_wsi_present_end(prev);
   CHECK(queue->drm.present_timeline_value > queue->drm.present_joined_value);

   queue->vk.submit.mode = VK_QUEUE_SUBMIT_MODE_THREADED;
   mock_slice_count = 0;
   CHECK(hk_queue_submit(&queue->vk, &frame_n1) == VK_SUCCESS);
   CHECK(mock_slice_count == 1 && mock_slices[0].in_sync_count == 1 &&
         mock_slices[0].in_handle == 100 &&
         mock_slices[0].in_timeline_value == queue->drm.present_timeline_value);
   CHECK(queue->drm.present_joined_value == queue->drm.present_timeline_value);
   queue->vk.submit.mode = VK_QUEUE_SUBMIT_MODE_IMMEDIATE;

   /* 7. Transfer failure after first output succeeds stops remaining output
    *    attempts and returns VK_ERROR_DEVICE_LOST. */
   struct vk_sync_signal three_sigs[3] = { sig_a, sig_b, sig_app };
   struct vk_queue_submit present_three = {
      .wait_count = 1,
      .waits = &wt_a,
      .signal_count = 3,
      .signals = three_sigs,
   };
   mock_transfer_count = 0;
   mock_transfer_attempts = 0;
   mock_transfer_fail_on = 2; /* 0: wait ok, 1: sig_a ok, 2: sig_b fails */
   prev = hk_queue_wsi_present_begin(queue);
   CHECK(hk_queue_submit(&queue->vk, &present_three) == VK_ERROR_DEVICE_LOST);
   hk_queue_wsi_present_end(prev);
   mock_transfer_fail_on = -1;
   CHECK(mock_transfer_count == 2);    /* wait + sig_a succeeded */
   CHECK(mock_transfer_attempts == 3); /* sig_app was NOT attempted */

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   vk_object_base_finish(&cmd->vk.base);
   hk_gpu_busy_finish(queue);
   vk_object_base_finish(&queue->vk.base);
   free(cmd);
   free(queue);
   free(dev);
   return 0;
}

static int
test_drawless_clears_lower_to_cdm_with_fragment_barrier(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   uint8_t *pool = calloc(1, HK_CMD_BO_SIZE);
   CHECK(dev && cmd && pool);

   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.ops.submit = mock_submit;
   dev->dev.params.features = DRM_ASAHI_FEATURE_FRAGMENT_BARRIER;
   dev->dev.params.max_commands_per_submission = 64;
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   cmd->empty_barriers = UTIL_DYNARRAY_INIT;
   cmd->occlusion_accum = UTIL_DYNARRAY_INIT;
   cmd->query_adds = UTIL_DYNARRAY_INIT;
   cmd->query_writes = UTIL_DYNARRAY_INIT;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
   list_inithead(&cmd->control_streams);

   /* 1. Renderable twiddled 2D single-mip single-layer color & depth-stencil
    * clears stay on CDM (HK_SYNC_TRANSFER) and preserve an open merge_cs even
    * when DRM_ASAHI_FEATURE_FRAGMENT_BARRIER is supported. Verify nonzero
    * stencil clear packing as well.
    */
   uint8_t gfx_buf[256] = {0};
   struct hk_cs *gfx = add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, gfx_buf, sizeof(gfx_buf));
   gfx->stats.cmds = 1;
   cmd->current_cs.gfx = cmd->merge_cs = gfx;
   cmd->merge_event = 0;
   cmd->merge_reach = hk_merge_graphics_stages();

   struct hk_image c_img = {0};
   vk_object_base_init(&dev->vk, &c_img.vk.base, VK_OBJECT_TYPE_IMAGE);
   c_img.vk.image_type = VK_IMAGE_TYPE_2D;
   c_img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   c_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   c_img.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   c_img.vk.extent = (VkExtent3D){64, 64, 1};
   c_img.vk.mip_levels = 1;
   c_img.vk.array_layers = 1;
   c_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   c_img.plane_count = 1;
   c_img.planes[0].addr = 0x4000000;
   c_img.planes[0].layout.width_px = 64;
   c_img.planes[0].layout.height_px = 64;
   c_img.planes[0].layout.depth_px = 1;
   c_img.planes[0].layout.sample_count_sa = 1;
   c_img.planes[0].layout.levels = 1;
   c_img.planes[0].layout.tiling = AIL_TILING_TWIDDLED;
   c_img.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   c_img.planes[0].layout.layer_stride_B = 16384;
   c_img.planes[0].layout.size_B = 16384;
   c_img.planes[0].layout.level_offsets_B[0] = 0;
   c_img.planes[0].layout.level_offsets_B[1] = 16384;

   VkClearColorValue clear_c = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}};
   VkImageSubresourceRange c_range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .levelCount = 1,
      .layerCount = 1,
   };
   precomp_calls = 0;
   hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd), hk_image_to_handle(&c_img),
                         VK_IMAGE_LAYOUT_GENERAL, &clear_c, 1, &c_range);
   CHECK(precomp_calls == 1 && precomp_last_scope == HK_SYNC_TRANSFER);
   CHECK(precomp_last_idx == LIBAGX_FILL_UINT4);
   CHECK(cmd->merge_cs == gfx);

   struct hk_image d_img = {0};
   vk_object_base_init(&dev->vk, &d_img.vk.base, VK_OBJECT_TYPE_IMAGE);
   d_img.vk.image_type = VK_IMAGE_TYPE_2D;
   d_img.vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   d_img.vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   d_img.vk.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   d_img.vk.extent = (VkExtent3D){64, 64, 1};
   d_img.vk.mip_levels = 1;
   d_img.vk.array_layers = 1;
   d_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   d_img.plane_count = 2;
   d_img.planes[0].addr = 0x5000000;
   d_img.planes[0].layout.width_px = 64;
   d_img.planes[0].layout.height_px = 64;
   d_img.planes[0].layout.depth_px = 1;
   d_img.planes[0].layout.sample_count_sa = 1;
   d_img.planes[0].layout.levels = 1;
   d_img.planes[0].layout.tiling = AIL_TILING_TWIDDLED;
   d_img.planes[0].layout.format = PIPE_FORMAT_Z32_FLOAT;
   d_img.planes[0].layout.layer_stride_B = 16384;
   d_img.planes[0].layout.size_B = 16384;
   d_img.planes[0].layout.level_offsets_B[0] = 0;
   d_img.planes[0].layout.level_offsets_B[1] = 16384;
   d_img.planes[1].addr = 0x5100000;
   d_img.planes[1].layout.width_px = 64;
   d_img.planes[1].layout.height_px = 64;
   d_img.planes[1].layout.depth_px = 1;
   d_img.planes[1].layout.sample_count_sa = 1;
   d_img.planes[1].layout.levels = 1;
   d_img.planes[1].layout.tiling = AIL_TILING_TWIDDLED;
   d_img.planes[1].layout.format = PIPE_FORMAT_S8_UINT;
   d_img.planes[1].layout.layer_stride_B = 4096;
   d_img.planes[1].layout.size_B = 4096;
   d_img.planes[1].layout.level_offsets_B[0] = 0;
   d_img.planes[1].layout.level_offsets_B[1] = 4096;

   VkClearDepthStencilValue clear_d = {.depth = 1.0f, .stencil = 0x1a5};
   VkImageSubresourceRange d_range = {
      .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
      .levelCount = 1,
      .layerCount = 1,
   };
   precomp_calls = 0;
   hk_CmdClearDepthStencilImage(hk_cmd_buffer_to_handle(cmd), hk_image_to_handle(&d_img),
                                VK_IMAGE_LAYOUT_GENERAL, &clear_d, 1, &d_range);
   CHECK(precomp_calls == 2 && precomp_last_scope == HK_SYNC_TRANSFER);
   CHECK(precomp_last_idx == LIBAGX_FILL_UINT4);
   CHECK(precomp_last_data_size == sizeof(struct libagx_fill_uint4_args));
   struct libagx_fill_uint4_args stencil_args;
   memcpy(&stencil_args, precomp_last_data, sizeof(stencil_args));
   CHECK(stencil_args.address == d_img.planes[1].addr);
   CHECK(stencil_args.a == 0xa5a5a5a5u && stencil_args.b == 0xa5a5a5a5u &&
         stencil_args.c == 0xa5a5a5a5u && stencil_args.d == 0xa5a5a5a5u);
   CHECK(cmd->merge_cs == gfx);

   /* 1b. Integer color clears narrow out-of-range clear channels to their
    * destination bit width (low bits) rather than clamping to the format max. */
   {
      struct {
         VkFormat vk_fmt;
         enum pipe_format pipe_fmt;
         uint32_t clear[4];
         uint32_t expected_word;
      } int_cases[] = {
         {VK_FORMAT_R8_UINT, PIPE_FORMAT_R8_UINT, {256u, 0, 0, 0}, 0x00000000u},
         {VK_FORMAT_R8_UINT, PIPE_FORMAT_R8_UINT, {0x1a5u, 0, 0, 0}, 0xa5a5a5a5u},
         {VK_FORMAT_R16_UINT, PIPE_FORMAT_R16_UINT, {0x12345u, 0, 0, 0}, 0x23452345u},
         {VK_FORMAT_A2B10G10R10_UINT_PACK32, PIPE_FORMAT_R10G10B10A2_UINT,
          {0x405u, 0x7ffu, 0x801u, 0x6u},
          (0x5u << 0) | (0x3ffu << 10) | (0x1u << 20) | (0x2u << 30)},
         {VK_FORMAT_R8_SINT, PIPE_FORMAT_R8_SINT, {0x180u, 0, 0, 0}, 0x80808080u},
         {VK_FORMAT_R8_SINT, PIPE_FORMAT_R8_SINT, {(uint32_t)(int32_t)-129, 0, 0, 0},
          0x7f7f7f7fu},
         {VK_FORMAT_R8_SINT, PIPE_FORMAT_R8_SINT, {(uint32_t)(int32_t)-5, 0, 0, 0},
          0xfbfbfbfbu},
      };
      for (unsigned ci = 0; ci < ARRAY_SIZE(int_cases); ++ci) {
         struct hk_image i_img = c_img;
         i_img.vk.format = int_cases[ci].vk_fmt;
         i_img.planes[0].layout.format = int_cases[ci].pipe_fmt;
         VkClearColorValue cv;
         memcpy(cv.uint32, int_cases[ci].clear, sizeof(cv.uint32));
         precomp_calls = 0;
         hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                               hk_image_to_handle(&i_img),
                               VK_IMAGE_LAYOUT_GENERAL, &cv, 1, &c_range);
         CHECK(precomp_calls == 1 && precomp_last_idx == LIBAGX_FILL_UINT4);
         CHECK(precomp_last_data_size == sizeof(struct libagx_fill_uint4_args));
         struct libagx_fill_uint4_args i_args;
         memcpy(&i_args, precomp_last_data, sizeof(i_args));
         uint32_t exp = int_cases[ci].expected_word;
         CHECK(i_args.a == exp && i_args.b == exp &&
               i_args.c == exp && i_args.d == exp);
      }
   }

   /* Flush gfx before testing drawless empty render pass lowering. */
   hk_cmd_render_merge_flush(cmd);
   CHECK(cmd->merge_cs == NULL);

   /* 2. A drawless full-tile LOAD_OP_CLEAR render pass without raw/resolve
    * requirements lowers to CDM via hk_optimize_empty_vdm() even when
    * DRM_ASAHI_FEATURE_FRAGMENT_BARRIER is supported.
    */
   struct hk_image_view c_view = {0};
   vk_object_base_init(&dev->vk, &c_view.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   c_view.vk.image = &c_img.vk;
   c_view.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   c_view.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   c_view.vk.base_mip_level = 0;
   c_view.vk.level_count = 1;
   c_view.vk.base_array_layer = 0;
   c_view.vk.layer_count = 1;

   uint8_t empty_buf[256] = {0};
   struct hk_cs *empty_cs =
      add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, empty_buf, sizeof(empty_buf));
   empty_cs->stats.cmds = 0;
   empty_cs->cr.process_empty_tiles = true;
   cmd->current_cs.gfx = empty_cs;
   cmd->state.gfx.render = (struct hk_rendering_state){
      .color_att_count = 1,
      .layer_count = 1,
      .color_att = {
         [0] = {
            .iview = &c_view,
            .clear = true,
            .clear_colour = {0, 0, 0, 0x3f800000},
         },
      },
   };
   precomp_calls = 0;
   hk_cmd_buffer_end_graphics(cmd);
   CHECK(cmd->current_cs.gfx == NULL);
   CHECK(precomp_calls == 1 && precomp_last_scope == HK_SYNC_FRAGMENT);
   unsigned vdm_count = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         vdm_count++;
   }
   /* Only the original non-empty gfx stream remains; empty_cs was lowered. */
   CHECK(vdm_count == 1);

   /* 3. A drawless pass requiring raw storage (feedback loop) MUST remain on
    * VDM so raw PBE stores execute as expected.
    */
   uint8_t raw_buf[256] = {0};
   struct hk_cs *raw_cs =
      add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, raw_buf, sizeof(raw_buf));
   raw_cs->stats.cmds = 0;
   raw_cs->cr.process_empty_tiles = true;
   cmd->current_cs.gfx = raw_cs;
   cmd->state.gfx.render.raw_color_mask = 1;
   precomp_calls = 0;
   hk_cmd_buffer_end_graphics(cmd);
   CHECK(cmd->current_cs.gfx == NULL);
   CHECK(precomp_calls == 0);
   vdm_count = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         vdm_count++;
   }
   CHECK(vdm_count == 2);

   /* 4. Regression test for image-barrier hoisting WAR hazard:
    * Draw into attachment B while sampling non-attachment A, end rendering
    * (leaving merge_cs open), emit a COLOR_ATTACHMENT_OUTPUT -> CLEAR image
    * barrier on A (both with TRANSFER_WRITE and execution-only dstAccess=0),
    * then vkCmdClearColorImage(A). Because COLOR_ATTACHMENT_OUTPUT logically
    * includes earlier fragment-shader reads, the barrier MUST close merge_cs
    * rather than hoist ahead of the render, and hk_queue_submit() MUST emit
    * an explicit VDM-to-CDM wait before the CDM clear.
    */
   struct hk_image b_img = c_img;
   b_img.planes[0].addr = 0x3000000;
   for (unsigned pass = 0; pass < 2; ++pass) {
      struct hk_queue *queue = calloc(1, sizeof(*queue));
      struct hk_cmd_buffer *war_cmd = calloc(1, sizeof(*war_cmd));
      CHECK(queue && war_cmd);
      vk_object_base_init(&dev->vk, &queue->vk.base, VK_OBJECT_TYPE_QUEUE);
      hk_gpu_busy_init(queue);
      hk_sync_init(&queue->sync);
      queue->drm.id = 1;
      queue->drm.syncobj = 99;
      vk_object_base_init(&dev->vk, &war_cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
      war_cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      war_cmd->sync_events = UTIL_DYNARRAY_INIT;
      war_cmd->sync_remap = UTIL_DYNARRAY_INIT;
      war_cmd->sync_first_event = UTIL_DYNARRAY_INIT;
      war_cmd->empty_barriers = UTIL_DYNARRAY_INIT;
      war_cmd->occlusion_accum = UTIL_DYNARRAY_INIT;
      war_cmd->query_adds = UTIL_DYNARRAY_INIT;
      war_cmd->query_writes = UTIL_DYNARRAY_INIT;
      war_cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
      war_cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
      list_inithead(&war_cmd->control_streams);

      uint8_t war_gfx_buf[256] = {0};
      struct hk_cs *war_gfx =
         add_test_cs(war_cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, war_gfx_buf, sizeof(war_gfx_buf));
      war_gfx->stats.cmds = 1;
      war_cmd->current_cs.gfx = war_cmd->merge_cs = war_gfx;
      war_cmd->merge_event = 0;
      war_cmd->merge_reach = hk_merge_graphics_stages();
      war_cmd->merge_key.image[0] = &b_img.vk;

      war_cmd->barrier_image = &c_img;
      hk_cmd_sync_barrier(war_cmd,
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                          VK_PIPELINE_STAGE_2_CLEAR_BIT,
                          0,
                          pass == 0 ? VK_ACCESS_2_TRANSFER_WRITE_BIT : 0);
      war_cmd->barrier_image = NULL;
      CHECK(war_cmd->merge_cs == NULL && war_cmd->current_cs.gfx == NULL);

      precomp_calls = 0;
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(war_cmd),
                            hk_image_to_handle(&c_img),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            &clear_c, 1, &c_range);
      CHECK(precomp_calls == 1 && precomp_last_scope == HK_SYNC_TRANSFER);
      hk_cmd_buffer_end_compute(war_cmd);

      struct vk_command_buffer *cbs[] = {&war_cmd->vk};
      struct vk_queue_submit submit = {
         .command_buffer_count = 1,
         .command_buffers = cbs,
      };
      mock_slice_count = 0;
      CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
      CHECK(mock_slice_count == 1);
      CHECK(mock_slices[0].cmd_count == 2);
      const struct recorded_cmd *seq = mock_slices[0].cmds;
      CHECK(seq[0].cmd_type == DRM_ASAHI_CMD_RENDER);
      CHECK(seq[0].vdm_barrier == DRM_ASAHI_BARRIER_NONE);
      CHECK(seq[1].cmd_type == DRM_ASAHI_CMD_COMPUTE);
      /* CDM clear MUST wait for VDM command #1 in this slice (vdm_barrier == 1,
       * not DRM_ASAHI_BARRIER_NONE). */
      CHECK(seq[1].vdm_barrier == 1);

      list_for_each_entry_safe(struct hk_cs, cs, &war_cmd->control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      util_dynarray_fini(&war_cmd->sync_events);
      util_dynarray_fini(&war_cmd->sync_remap);
      util_dynarray_fini(&war_cmd->sync_first_event);
      util_dynarray_fini(&war_cmd->empty_barriers);
      util_dynarray_fini(&war_cmd->occlusion_accum);
      util_dynarray_fini(&war_cmd->query_adds);
      util_dynarray_fini(&war_cmd->query_writes);
      vk_object_base_finish(&war_cmd->vk.base);
      hk_gpu_busy_finish(queue);
      vk_object_base_finish(&queue->vk.base);
      free(war_cmd);
      free(queue);
   }

   /* 5. Positive check: a read-only COLOR_ATTACHMENT_OUTPUT -> FRAGMENT_SHADER
    * or VERTEX_SHADER image barrier on a distinct image still hoists to keep
    * merge_cs open, and preserves its trailing dependency when the render ends.
    */
   for (unsigned pass = 0; pass < 2; ++pass) {
      uint8_t hoist_buf[256] = {0};
      struct hk_cs *hoist_gfx =
         add_test_cs(cmd, HK_CS_VDM, HK_SYNC_GRAPHICS, hoist_buf, sizeof(hoist_buf));
      hoist_gfx->stats.cmds = 1;
      cmd->current_cs.gfx = cmd->merge_cs = hoist_gfx;
      cmd->merge_event =
         util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event) - 1;
      cmd->merge_reach = hk_merge_graphics_stages();
      memset(&cmd->merge_key, 0, sizeof(cmd->merge_key));
      cmd->merge_key.image[0] = &b_img.vk;
      cmd->barrier_image = &c_img;
      const VkPipelineStageFlags2 dst_stage =
         pass == 0 ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                   : VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
      hk_cmd_sync_barrier(cmd,
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                          dst_stage,
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                          VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      cmd->barrier_image = NULL;
      CHECK(cmd->merge_cs == hoist_gfx);
      hk_cmd_buffer_end_graphics(cmd);
      const struct hk_sync_event *last =
         util_dynarray_top_ptr(&cmd->sync_events, struct hk_sync_event);
      CHECK(last->stream == HK_SYNC_NONE);
      CHECK(last->src == hk_sync_stage_mask(
               VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, true));
      CHECK(last->dst == hk_sync_stage_mask(dst_stage, false));
   }

   /* 6. Regression test: when a deferred merge_cs flush lowers an open
    * drawless LOAD_OP_CLEAR render while an explicit vkCmdClearColorImage(B)
    * has cmd->sync_scope == HK_SYNC_TRANSFER (e.g. after consuming a deferred
    * empty-clear barrier that set merge_reach = ~0), the lowered clear for A
    * MUST keep exact HK_SYNC_FRAGMENT scope (not HK_SYNC_TRANSFER and not
    * HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT). Verify both:
    *   pass 0: COLOR_ATTACHMENT_OUTPUT -> FRAGMENT_SHADER orders the fresh
    *           consumer render after the CDM clear (cdm_barrier == 1).
    *   pass 1: VERTEX_SHADER -> FRAGMENT_SHADER does NOT falsely stall the
    *           fresh consumer render on the lowered fragment-scoped clear
    *           (cdm_barrier == DRM_ASAHI_BARRIER_NONE).
    */
   for (unsigned pass = 0; pass < 2; ++pass) {
      struct hk_queue *queue = calloc(1, sizeof(*queue));
      struct hk_cmd_buffer *m_cmd = calloc(1, sizeof(*m_cmd));
      CHECK(queue && m_cmd);
      vk_object_base_init(&dev->vk, &queue->vk.base, VK_OBJECT_TYPE_QUEUE);
      hk_gpu_busy_init(queue);
      hk_sync_init(&queue->sync);
      queue->drm.id = 1;
      queue->drm.syncobj = 99;
      vk_object_base_init(&dev->vk, &m_cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
      m_cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      m_cmd->sync_events = UTIL_DYNARRAY_INIT;
      m_cmd->sync_remap = UTIL_DYNARRAY_INIT;
      m_cmd->sync_first_event = UTIL_DYNARRAY_INIT;
      m_cmd->empty_barriers = UTIL_DYNARRAY_INIT;
      m_cmd->occlusion_accum = UTIL_DYNARRAY_INIT;
      m_cmd->query_adds = UTIL_DYNARRAY_INIT;
      m_cmd->query_writes = UTIL_DYNARRAY_INIT;
      m_cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
      m_cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
      list_inithead(&m_cmd->control_streams);

      /* Production ordinary VDM streams carry HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT
       * with render_sync_scope == 0. */
      uint8_t empty_m_buf[256] = {0};
      struct hk_cs *empty_m = add_test_cs(
         m_cmd, HK_CS_VDM, HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT,
         empty_m_buf, sizeof(empty_m_buf));
      empty_m->stats.cmds = 0;
      empty_m->cr.process_empty_tiles = true;
      m_cmd->current_cs.gfx = m_cmd->merge_cs = empty_m;
      m_cmd->merge_event = 0;
      m_cmd->merge_empty = true;
      m_cmd->merge_reach = ~(VkPipelineStageFlags2)0;
      m_cmd->merge_empty_render = calloc(1, sizeof(*m_cmd->merge_empty_render));
      CHECK(m_cmd->merge_empty_render);
      *m_cmd->merge_empty_render = (struct hk_rendering_state){
         .color_att_count = 1,
         .layer_count = 1,
         .color_att = {
            [0] = {
               .iview = &c_view,
               .clear = true,
               .clear_colour = {0, 0, 0, 0x3f800000},
            },
         },
      };

      /* Explicit clear of unrelated B enters hk_dispatch_precomp first under
       * HK_SYNC_TRANSFER, then hk_cmd_buffer_get_cs_general() flushes merge_cs
       * and lowers A's empty render inside hk_optimize_empty_vdm() under exact
       * HK_SYNC_FRAGMENT scope. */
      precomp_calls = 0;
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(m_cmd),
                            hk_image_to_handle(&b_img),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            &clear_c, 1, &c_range);
      CHECK(m_cmd->merge_cs == NULL);
      CHECK(precomp_calls == 2);
      CHECK(precomp_scopes[0] == HK_SYNC_TRANSFER);
      CHECK(precomp_scopes[1] == HK_SYNC_FRAGMENT);
      CHECK(m_cmd->current_cs.cs != NULL);
      CHECK(m_cmd->current_cs.cs->sync_stages ==
            (HK_SYNC_FRAGMENT | HK_SYNC_TRANSFER));

      hk_cmd_sync_barrier(
         m_cmd,
         pass == 0 ? VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
                   : VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         pass == 0 ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT : 0,
         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

      /* Fresh vkCmdBeginRendering clears sync_render_continuation so any wait
       * on the lowered CDM clear must come solely from the explicit barrier. */
      m_cmd->sync_render_continuation = false;
      uint8_t sample_buf[256] = {0};
      struct hk_cs *sample_cs = add_test_cs(
         m_cmd, HK_CS_VDM, HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT,
         sample_buf, sizeof(sample_buf));
      sample_cs->stats.cmds = 1;
      hk_cmd_buffer_end_compute(m_cmd);

      struct vk_command_buffer *cbs[] = {&m_cmd->vk};
      struct vk_queue_submit submit = {
         .command_buffer_count = 1,
         .command_buffers = cbs,
      };
      mock_slice_count = 0;
      CHECK(hk_queue_submit(&queue->vk, &submit) == VK_SUCCESS);
      CHECK(mock_slice_count == 1);
      CHECK(mock_slices[0].cmd_count == 2);
      CHECK(mock_slices[0].cmds[0].cmd_type == DRM_ASAHI_CMD_COMPUTE);
      CHECK(mock_slices[0].cmds[1].cmd_type == DRM_ASAHI_CMD_RENDER);
      CHECK(mock_slices[0].cmds[1].cdm_barrier ==
            (pass == 0 ? 1 : DRM_ASAHI_BARRIER_NONE));

      list_for_each_entry_safe(struct hk_cs, cs, &m_cmd->control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      free(m_cmd->merge_empty_render);
      util_dynarray_fini(&m_cmd->sync_events);
      util_dynarray_fini(&m_cmd->sync_remap);
      util_dynarray_fini(&m_cmd->sync_first_event);
      util_dynarray_fini(&m_cmd->empty_barriers);
      util_dynarray_fini(&m_cmd->occlusion_accum);
      util_dynarray_fini(&m_cmd->query_adds);
      util_dynarray_fini(&m_cmd->query_writes);
      vk_object_base_finish(&m_cmd->vk.base);
      hk_gpu_busy_finish(queue);
      vk_object_base_finish(&queue->vk.base);
      free(m_cmd);
      free(queue);
   }

   /* 7. Multi-planar drawless color attachment clear (e.g. PLANE_1_BIT view of
    * a 3-plane YCbCr image) MUST clear plane 1's address rather than plane 0.
    */
   {
      struct hk_image ycbcr = c_img;
      ycbcr.vk.format = VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM;
      ycbcr.vk.aspects = VK_IMAGE_ASPECT_PLANE_0_BIT |
                         VK_IMAGE_ASPECT_PLANE_1_BIT |
                         VK_IMAGE_ASPECT_PLANE_2_BIT;
      ycbcr.plane_count = 3;
      for (unsigned p = 0; p < 3; ++p) {
         ycbcr.planes[p] = c_img.planes[0];
         ycbcr.planes[p].addr = 0x6000000 + p * 0x100000;
         ycbcr.planes[p].layout.format = PIPE_FORMAT_R8_UNORM;
         ycbcr.planes[p].layout.layer_stride_B = 4096;
         ycbcr.planes[p].layout.size_B = 4096;
         ycbcr.planes[p].layout.level_offsets_B[1] = 4096;
      }
      struct hk_image_view p1_view = {0};
      vk_object_base_init(&dev->vk, &p1_view.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
      p1_view.vk.image = &ycbcr.vk;
      p1_view.vk.format = VK_FORMAT_R8_UNORM;
      p1_view.vk.aspects = VK_IMAGE_ASPECT_PLANE_1_BIT;
      p1_view.vk.level_count = 1;
      p1_view.vk.layer_count = 1;

      uint8_t p1_buf[256] = {0};
      struct hk_cs *p1_cs = add_test_cs(
         cmd, HK_CS_VDM, HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT,
         p1_buf, sizeof(p1_buf));
      p1_cs->stats.cmds = 0;
      p1_cs->cr.process_empty_tiles = true;
      cmd->current_cs.gfx = p1_cs;
      cmd->state.gfx.render = (struct hk_rendering_state){
         .color_att_count = 1,
         .layer_count = 1,
         .color_att = {
            [0] = {
               .iview = &p1_view,
               .vk_format = VK_FORMAT_R8_UNORM,
               .clear = true,
               .clear_colour = {0x3f000000, 0, 0, 0},
            },
         },
      };
      precomp_calls = 0;
      hk_cmd_buffer_end_graphics(cmd);
      CHECK(precomp_calls == 1 && precomp_last_scope == HK_SYNC_FRAGMENT);
      CHECK(precomp_last_idx == LIBAGX_FILL_UINT4);
      struct libagx_fill_uint4_args p1_args;
      memcpy(&p1_args, precomp_last_data, sizeof(p1_args));
      CHECK(p1_args.address == ycbcr.planes[1].addr);
   }

   /* 8. Production stream creation via hk_cmd_buffer_get_cs() captures an
    * active meta cmd->sync_scope into cs->render_sync_scope so lowering an
    * empty meta render preserves that exact meta scope.
    */
   {
      uint8_t *ctx_pool = calloc(1, HK_CMD_BO_SIZE);
      CHECK(ctx_pool);
      cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].map = ctx_pool;
      cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].base = 0x2100000000ull;

      cmd->sync_scope = HK_SYNC_TRANSFER;
      struct hk_cs *meta_cs = hk_cmd_buffer_get_cs(cmd, false);
      CHECK(meta_cs != NULL);
      CHECK(meta_cs->render_sync_scope == HK_SYNC_TRANSFER);
      meta_cs->stats.cmds = 0;
      meta_cs->cr.process_empty_tiles = true;
      cmd->sync_scope = 0;
      cmd->state.gfx.render = (struct hk_rendering_state){
         .color_att_count = 1,
         .layer_count = 1,
         .color_att = {
            [0] = {
               .iview = &c_view,
               .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
               .clear = true,
               .clear_colour = {0, 0, 0, 0x3f800000},
            },
         },
      };
      precomp_calls = 0;
      hk_cmd_buffer_end_graphics(cmd);
      CHECK(precomp_calls == 1 && precomp_last_scope == HK_SYNC_TRANSFER);
      free(ctx_pool);
   }

   /* 9. Regression test for feedback raw-cache hit racing a lowered CDM clear:
    * Attachment 0 is a compressed feedback attachment already in the raw cache
    * (GENERAL + LOAD/STORE, initially deferred no-store) and Attachment 1 uses
    * CLEAR/STORE. The first write to Attachment 0 splits the drawless render
    * pass, lowering Attachment 1's clear to CDM, then hits the raw cache with
    * no decompression dispatch or barrier. sync_render_continuation MUST stay
    * set so the resumed VDM stream waits on the lowered CDM clear.
    */
   {
      struct hk_device *fb_dev = calloc(1, sizeof(*fb_dev));
      struct hk_queue *fb_queue = calloc(1, sizeof(*fb_queue));
      struct hk_cmd_buffer *fb_cmd = calloc(1, sizeof(*fb_cmd));
      uint8_t *fb_pool = calloc(1, HK_CMD_BO_SIZE);
      uint8_t *fb_ctx = calloc(1, HK_CMD_BO_SIZE);
      uint8_t *fb_usc = calloc(1, HK_CMD_BO_SIZE);
      CHECK(fb_dev && fb_queue && fb_cmd && fb_pool && fb_ctx && fb_usc);

      fb_dev->dev.chip = AGX_CHIP_G16G;
      fb_dev->dev.ops.submit = mock_submit;
      fb_dev->dev.params.features = DRM_ASAHI_FEATURE_FRAGMENT_BARRIER;
      fb_dev->dev.params.max_commands_per_submission = 64;
      vk_object_base_init(&fb_dev->vk, &fb_dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      CHECK(hk_test_tile_helpers_init(fb_dev));

      struct agx_va dummy_va = {.addr = 0x80000000, .size_B = 4096};
      struct agx_bo dummy_bo = {.va = &dummy_va, .size = 4096};
      dummy_bo.apple9_body.entry_offset = 0x2000;
      list_addtail(&dummy_bo.apple9_body.entry_link, &fb_dev->dev.apple9_entry_lru);
      struct hk_test_tile_helper helpers[9];
      const struct hk_test_tile_helper_spec specs[9] = {
         {.count = 2, .store = false, .mask = 3, .clear_mask = 2, .texture_mask = 1},
         {.count = 2, .store = false, .mask = 3, .clear_mask = 1, .texture_mask = 2},
         {.count = 2, .store = false, .mask = 3, .texture_mask = 3},
         {.count = 2, .store = true,  .mask = 0},
         {.count = 2, .store = true,  .mask = 2, .image_mask = 2},
         {.count = 2, .store = true,  .mask = 3, .image_mask = 3},
         {.count = 1, .store = false, .mask = 1, .texture_mask = 1},
         {.count = 1, .store = true,  .mask = 0},
         {.count = 1, .store = true,  .mask = 1, .image_mask = 1},
      };
      CHECK(hk_test_tile_helpers_seed(fb_dev, helpers, specs, ARRAY_SIZE(specs),
                                      &dummy_bo));

      vk_object_base_init(&fb_dev->vk, &fb_queue->vk.base, VK_OBJECT_TYPE_QUEUE);
      hk_gpu_busy_init(fb_queue);
      hk_sync_init(&fb_queue->sync);
      fb_queue->drm.id = 1;
      fb_queue->drm.syncobj = 99;

      vk_object_base_init(&fb_dev->vk, &fb_cmd->vk.base,
                          VK_OBJECT_TYPE_COMMAND_BUFFER);
      fb_cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      fb_cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
      fb_cmd->sync_events = UTIL_DYNARRAY_INIT;
      fb_cmd->sync_remap = UTIL_DYNARRAY_INIT;
      fb_cmd->sync_first_event = UTIL_DYNARRAY_INIT;
      fb_cmd->empty_barriers = UTIL_DYNARRAY_INIT;
      fb_cmd->occlusion_accum = UTIL_DYNARRAY_INIT;
      fb_cmd->query_adds = UTIL_DYNARRAY_INIT;
      fb_cmd->query_writes = UTIL_DYNARRAY_INIT;
      fb_cmd->feedback_raw = UTIL_DYNARRAY_INIT;
      fb_cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = fb_pool;
      fb_cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
      fb_cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].map = fb_ctx;
      fb_cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].base = 0x2100000000ull;
      fb_cmd->uploader[HK_CMD_POOL_USC].chunks[0].map = fb_usc;
      fb_cmd->uploader[HK_CMD_POOL_USC].chunks[0].base = 0x1000;
      list_inithead(&fb_cmd->control_streams);

      struct hk_image fb_img = {0};
      vk_object_base_init(&fb_dev->vk, &fb_img.vk.base, VK_OBJECT_TYPE_IMAGE);
      fb_img.vk.image_type = VK_IMAGE_TYPE_2D;
      fb_img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      fb_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      fb_img.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_SAMPLED_BIT;
      fb_img.vk.extent = (VkExtent3D){64, 64, 1};
      fb_img.vk.mip_levels = 1;
      fb_img.vk.array_layers = 1;
      fb_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
      fb_img.plane_count = 1;
      fb_img.planes[0].addr = 0x7000000;
      fb_img.planes[0].layout = (struct ail_layout){
         .compressed = true,
         .tiling = AIL_TILING_GPU,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width_px = 64, .height_px = 64, .depth_px = 1, .levels = 1,
         .sample_count_sa = 1,
         .layer_stride_B = 16384, .size_B = 16384,
         .compression_layer_stride_B = 256,
         .level_offsets_B = {0, 16384},
      };
      fb_img.planes[0].layout.tilesize_el[0] = (struct ail_tile){16, 16};

      struct hk_image clr_img = fb_img;
      clr_img.planes[0].addr = 0x8000000;
      clr_img.planes[0].layout.compressed = false;

      struct hk_image_view fb_view = {0}, clr_view = {0};
      vk_object_base_init(&fb_dev->vk, &fb_view.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
      fb_view.vk.image = &fb_img.vk;
      fb_view.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
      fb_view.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      fb_view.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      fb_view.vk.level_count = 1;
      fb_view.vk.layer_count = 1;
      fb_view.plane_count = 1;
      fb_view.planes[0].image_plane = 0;
      fb_view.apple9_render[0].store_valid = true;
      fb_view.apple9_render[0].texture_valid = true;

      vk_object_base_init(&fb_dev->vk, &clr_view.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
      clr_view.vk.image = &clr_img.vk;
      clr_view.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
      clr_view.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      clr_view.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      clr_view.vk.level_count = 1;
      clr_view.vk.layer_count = 1;
      clr_view.plane_count = 1;
      clr_view.planes[0].image_plane = 0;
      clr_view.apple9_render[0].store_valid = true;
      clr_view.apple9_render[0].texture_valid = true;

      /* Seed Attachment 0 as already raw in the command-buffer feedback cache. */
      CHECK(hk_feedback_mark_raw(fb_cmd, &fb_img, 0, 0, 0));

      const VkRenderingAttachmentInfo atts[2] = {
         [0] = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&fb_view),
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
         [1] = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&clr_view),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = {.color = {.float32 = {0.f, 0.f, 0.f, 1.f}}},
         },
      };
      const VkRenderingInfo rinfo = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = atts,
      };
      fb_cmd->vk.dynamic_graphics_state.feedback_loops = VK_IMAGE_ASPECT_COLOR_BIT;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(fb_cmd), &rinfo);
      CHECK(fb_cmd->state.gfx.render.no_store_color_mask == 1);
      CHECK(fb_cmd->state.gfx.render.raw_color_mask == 0);
      CHECK(fb_cmd->current_cs.gfx != NULL &&
            fb_cmd->current_cs.gfx->stats.cmds == 0 &&
            fb_cmd->current_cs.gfx->cr.process_empty_tiles);

      /* First draw writes to Attachment 0: splits the drawless pass (lowering
       * Attachment 1's CLEAR to CDM) and hits the raw cache with zero
       * decompression dispatch or barrier.
       */
      precomp_calls = 0;
      fb_cmd->vk.dynamic_graphics_state.cb.color_write_enables = 3;
      fb_cmd->vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0xf;
      fb_cmd->vk.dynamic_graphics_state.cb.attachments[1].write_mask = 0xf;
      CHECK(hk_feedback_prepare_draw(fb_cmd));
      CHECK(precomp_calls == 1 && precomp_last_scope == HK_SYNC_FRAGMENT);
      CHECK(fb_cmd->state.gfx.render.raw_color_mask == 1);
      CHECK(fb_cmd->current_cs.gfx == NULL);
      CHECK(fb_cmd->sync_render_continuation);

      /* Emit the resumed draw's VDM stream and submit: the VDM stream MUST
       * wait on the lowered CDM clear (cdm_barrier == 1).
       */
      struct hk_cs *resumed = hk_cmd_buffer_get_cs(fb_cmd, false);
      CHECK(resumed != NULL && !resumed->is_first_cs);
      resumed->stats.cmds = 1;
      hk_cmd_buffer_end_graphics(fb_cmd);
      hk_cmd_buffer_end_compute(fb_cmd);

      struct vk_command_buffer *cbs[] = {&fb_cmd->vk};
      struct vk_queue_submit submit = {
         .command_buffer_count = 1,
         .command_buffers = cbs,
      };
      mock_slice_count = 0;
      CHECK(hk_queue_submit(&fb_queue->vk, &submit) == VK_SUCCESS);
      CHECK(mock_slice_count == 1);
      CHECK(mock_slices[0].cmd_count == 2);
      CHECK(mock_slices[0].cmds[0].cmd_type == DRM_ASAHI_CMD_COMPUTE);
      CHECK(mock_slices[0].cmds[1].cmd_type == DRM_ASAHI_CMD_RENDER);
      CHECK(mock_slices[0].cmds[1].cdm_barrier == 1);

      /* Regression: raw compressed D32 LOAD_OP_CLEAR + STORE_OP_DONT_CARE
       * alongside a deferred color feedback attachment. A feedback split
       * before the first draw MUST keep the raw depth clear on VDM with
       * process_empty_tiles=true (never lowering it to a compressed CDM fast
       * clear), leave resumed->is_first_cs false so EndRendering selects
       * zls_partial_last even if malloc reuses the freed hk_cs address, and
       * clear depth.clear.
       */
      list_for_each_entry_safe(struct hk_cs, cs, &fb_cmd->control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      util_dynarray_clear(&fb_cmd->feedback_raw);
      util_dynarray_clear(&fb_cmd->sync_events);
      util_dynarray_clear(&fb_cmd->sync_remap);
      util_dynarray_clear(&fb_cmd->sync_first_event);
      util_dynarray_clear(&fb_cmd->empty_barriers);
      fb_cmd->current_cs.gfx = NULL;
      fb_cmd->current_cs.cs = NULL;
      fb_cmd->sync_render_continuation = false;
      fb_cmd->rendering = false;

      struct hk_image raw_z_img = {0};
      vk_object_base_init(&fb_dev->vk, &raw_z_img.vk.base, VK_OBJECT_TYPE_IMAGE);
      raw_z_img.vk.image_type = VK_IMAGE_TYPE_2D;
      raw_z_img.vk.format = VK_FORMAT_D32_SFLOAT;
      raw_z_img.vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
      raw_z_img.vk.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_SAMPLED_BIT;
      raw_z_img.vk.extent = (VkExtent3D){64, 64, 1};
      raw_z_img.vk.mip_levels = 1;
      raw_z_img.vk.array_layers = 1;
      raw_z_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
      raw_z_img.plane_count = 1;
      raw_z_img.planes[0].addr = 0x9000000;
      raw_z_img.planes[0].layout = (struct ail_layout){
         .compressed = true,
         .tiling = AIL_TILING_GPU,
         .format = PIPE_FORMAT_Z32_FLOAT,
         .width_px = 64, .height_px = 64, .depth_px = 1, .levels = 1,
         .sample_count_sa = 1,
         .layer_stride_B = 16384, .size_B = 16384,
         .compression_layer_stride_B = 256,
         .level_offsets_B = {0, 16384},
      };
      raw_z_img.planes[0].layout.tilesize_el[0] = (struct ail_tile){16, 16};

      struct hk_image_view raw_z_view = {0};
      vk_object_base_init(&fb_dev->vk, &raw_z_view.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
      raw_z_view.vk.image = &raw_z_img.vk;
      raw_z_view.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
      raw_z_view.vk.format = VK_FORMAT_D32_SFLOAT;
      raw_z_view.vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
      raw_z_view.vk.level_count = 1;
      raw_z_view.vk.layer_count = 1;
      raw_z_view.plane_count = 1;
      raw_z_view.planes[0].image_plane = 0;

      CHECK(hk_feedback_mark_raw(fb_cmd, &fb_img, 0, 0, 0));
      CHECK(hk_feedback_mark_raw(fb_cmd, &raw_z_img, 0, 0, 0));

      const VkRenderingAttachmentInfo raw_z_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&raw_z_view),
         .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .clearValue = {.depthStencil = {.depth = 1.0f}},
      };
      const VkRenderingInfo raw_z_info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &atts[0],
         .pDepthAttachment = &raw_z_att,
      };
      fb_cmd->vk.dynamic_graphics_state.feedback_loops =
         VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(fb_cmd), &raw_z_info);
      CHECK(fb_cmd->state.gfx.render.no_store_color_mask == 1);
      CHECK(fb_cmd->state.gfx.render.raw_ds_mask == 1);
      CHECK(fb_cmd->state.gfx.render.depth_att.clear);
      CHECK(fb_cmd->current_cs.gfx != NULL &&
            !fb_cmd->current_cs.gfx->cr.process_empty_tiles);

      precomp_calls = 0;
      fb_cmd->vk.dynamic_graphics_state.cb.color_write_enables = 1;
      fb_cmd->vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0xf;
      CHECK(hk_feedback_prepare_draw(fb_cmd));
      CHECK(precomp_calls == 0);
      CHECK(list_length(&fb_cmd->control_streams) == 1);
      struct hk_cs *raw_clear_cs =
         list_first_entry(&fb_cmd->control_streams, struct hk_cs, node);
      CHECK(raw_clear_cs->type == HK_CS_VDM);
      CHECK(raw_clear_cs->is_first_cs);
      CHECK(raw_clear_cs->cr.process_empty_tiles);
      CHECK(fb_cmd->current_cs.gfx == NULL);
      CHECK(!fb_cmd->state.gfx.render.depth_att.clear);

      struct hk_cs *raw_resumed = hk_cmd_buffer_get_cs(fb_cmd, false);
      CHECK(raw_resumed != NULL && !raw_resumed->is_first_cs);
      raw_resumed->stats.cmds = 1;
      struct agx_zls_control_packed expected_zls_partial_last =
         fb_cmd->state.gfx.render.zls_partial_last;
      struct agx_zls_control_packed zls_first_last =
         fb_cmd->state.gfx.render.zls_last;
      CHECK(memcmp(&expected_zls_partial_last, &zls_first_last,
                   sizeof(zls_first_last)) != 0);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(fb_cmd), NULL);
      CHECK(memcmp(&raw_resumed->cr.zls_control, &expected_zls_partial_last,
                   sizeof(expected_zls_partial_last)) == 0);

      /* Regression: split AFTER an initial partial-framebuffer draw
       * (stats.cmds > 0) while a LOAD_OP_CLEAR + STORE_OP_DONT_CARE attachment
       * is active. The closing stream MUST force process_empty_tiles=true so
       * untouched tiles write back their clear before the continuation reloads
       * them, and a later second split must NOT re-force process_empty_tiles.
       */
      list_for_each_entry_safe(struct hk_cs, cs, &fb_cmd->control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      util_dynarray_clear(&fb_cmd->feedback_raw);
      util_dynarray_clear(&fb_cmd->sync_events);
      util_dynarray_clear(&fb_cmd->sync_remap);
      util_dynarray_clear(&fb_cmd->sync_first_event);
      util_dynarray_clear(&fb_cmd->empty_barriers);
      fb_cmd->current_cs.gfx = NULL;
      fb_cmd->current_cs.cs = NULL;
      fb_cmd->sync_render_continuation = false;
      fb_cmd->rendering = false;

      CHECK(hk_feedback_mark_raw(fb_cmd, &fb_img, 0, 0, 0));
      CHECK(hk_feedback_mark_raw(fb_cmd, &raw_z_img, 0, 0, 0));
      fb_cmd->vk.dynamic_graphics_state.feedback_loops =
         VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(fb_cmd), &raw_z_info);
      struct hk_cs *first_drawn = fb_cmd->current_cs.gfx;
      CHECK(first_drawn != NULL && !first_drawn->cr.process_empty_tiles);
      first_drawn->stats.cmds = 1; /* first draw touches a subset of tiles */

      fb_cmd->vk.dynamic_graphics_state.cb.color_write_enables = 1;
      fb_cmd->vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0xf;
      CHECK(hk_feedback_prepare_draw(fb_cmd));
      CHECK(first_drawn->is_first_cs);
      CHECK(first_drawn->cr.process_empty_tiles);
      CHECK(fb_cmd->current_cs.gfx == NULL);
      CHECK(!fb_cmd->state.gfx.render.depth_att.clear);

      struct hk_cs *second_drawn = hk_cmd_buffer_get_cs(fb_cmd, false);
      CHECK(second_drawn != NULL && !second_drawn->is_first_cs &&
            !second_drawn->cr.process_empty_tiles);
      second_drawn->stats.cmds = 1;
      hk_cs_end_hint(fb_cmd, HK_CS_END_RENDER_SPLIT);
      hk_cmd_buffer_end_graphics(fb_cmd);
      CHECK(!second_drawn->cr.process_empty_tiles);

      struct hk_cs *third_drawn = hk_cmd_buffer_get_cs(fb_cmd, false);
      CHECK(third_drawn != NULL);
      third_drawn->stats.cmds = 1;
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(fb_cmd), NULL);
      CHECK(memcmp(&third_drawn->cr.zls_control, &expected_zls_partial_last,
                   sizeof(expected_zls_partial_last)) == 0);

      /* Regression: tile-aligned restricted renderArea (32x64 on a 64x64
       * attachment) with LOAD_OP_CLEAR + STORE_OP_DONT_CARE emits a scissored
       * hk_CmdClearAttachments draw and leaves att.clear false. A subsequent
       * mid-pass split MUST keep process_empty_tiles false so tiles outside
       * renderArea are never cleared or written back.
       */
      list_for_each_entry_safe(struct hk_cs, cs, &fb_cmd->control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      util_dynarray_clear(&fb_cmd->feedback_raw);
      util_dynarray_clear(&fb_cmd->sync_events);
      util_dynarray_clear(&fb_cmd->sync_remap);
      util_dynarray_clear(&fb_cmd->sync_first_event);
      util_dynarray_clear(&fb_cmd->empty_barriers);
      fb_cmd->current_cs.gfx = NULL;
      fb_cmd->current_cs.cs = NULL;
      fb_cmd->sync_render_continuation = false;
      fb_cmd->rendering = false;

      CHECK(hk_feedback_mark_raw(fb_cmd, &fb_img, 0, 0, 0));
      CHECK(hk_feedback_mark_raw(fb_cmd, &raw_z_img, 0, 0, 0));
      VkRenderingInfo subrect_info = raw_z_info;
      subrect_info.renderArea = (VkRect2D){{0, 0}, {32, 64}};
      clear_attachments_calls = 0;
      fb_cmd->vk.dynamic_graphics_state.feedback_loops =
         VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(fb_cmd), &subrect_info);
      struct hk_cs *subrect_cs = fb_cmd->current_cs.gfx;
      CHECK(clear_attachments_calls == 1);
      CHECK(subrect_cs != NULL && subrect_cs->stats.cmds == 1);
      CHECK(!subrect_cs->cr.process_empty_tiles);
      CHECK(!fb_cmd->state.gfx.render.depth_att.clear);

      fb_cmd->vk.dynamic_graphics_state.cb.color_write_enables = 1;
      fb_cmd->vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0xf;
      CHECK(hk_feedback_prepare_draw(fb_cmd));
      CHECK(subrect_cs->is_first_cs);
      CHECK(!subrect_cs->cr.process_empty_tiles);
      CHECK(fb_cmd->current_cs.gfx == NULL);

      struct hk_cs *subrect_resumed = hk_cmd_buffer_get_cs(fb_cmd, false);
      CHECK(subrect_resumed != NULL && !subrect_resumed->is_first_cs &&
            !subrect_resumed->cr.process_empty_tiles);
      subrect_resumed->stats.cmds = 1;
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(fb_cmd), NULL);

      /* Regression (P1): open drawless merge with two prefer_raw attachments
       * where att0 has CLEAR + DONT_CARE (process_empty_tiles=false, raw hit)
       * and att1 was invalidated before the next compatible BeginRendering
       * (raw miss). BeginRendering MUST flush the open merge BEFORE consuming
       * att0's raw hit so empty-VDM lowering of att0's clear invalidates att0
       * first and both att0 and att1 are decompressed before the new pass.
       */
      list_for_each_entry_safe(struct hk_cs, cs, &fb_cmd->control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      util_dynarray_clear(&fb_cmd->feedback_raw);
      util_dynarray_clear(&fb_cmd->sync_events);
      util_dynarray_clear(&fb_cmd->sync_remap);
      util_dynarray_clear(&fb_cmd->sync_first_event);
      util_dynarray_clear(&fb_cmd->empty_barriers);
      fb_cmd->current_cs.gfx = NULL;
      fb_cmd->current_cs.cs = NULL;
      fb_cmd->merge_cs = NULL;
      fb_cmd->merge_empty = false;
      fb_cmd->sync_render_continuation = false;
      fb_cmd->rendering = false;
      fb_cmd->vk.dynamic_graphics_state.feedback_loops = 0;

      clr_img.planes[0].layout.compressed = true;
      fb_img.feedback_prefer_raw[0] = true;
      clr_img.feedback_prefer_raw[0] = true;
      CHECK(hk_feedback_mark_raw(fb_cmd, &fb_img, 0, 0, 0));
      CHECK(hk_feedback_mark_raw(fb_cmd, &clr_img, 0, 0, 0));

      const VkRenderingAttachmentInfo p1_atts[2] = {
         [0] = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&fb_view),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         },
         [1] = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&clr_view),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         },
      };
      const VkRenderingInfo p1_info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = p1_atts,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(fb_cmd), &p1_info);
      CHECK(fb_cmd->state.gfx.render.raw_color_mask == 3);
      CHECK(fb_cmd->current_cs.gfx != NULL &&
            !fb_cmd->current_cs.gfx->cr.process_empty_tiles);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(fb_cmd), NULL);
      CHECK(fb_cmd->merge_cs != NULL && fb_cmd->merge_empty &&
            fb_cmd->merge_raw_color_mask == 3);

      /* Simulate an image barrier transitioning only att1 from UNDEFINED. */
      hk_feedback_invalidate_view(fb_cmd, &clr_view, VK_IMAGE_ASPECT_COLOR_BIT);
      CHECK(hk_feedback_is_raw(fb_cmd, &fb_img, 0, 0, 0));
      CHECK(!hk_feedback_is_raw(fb_cmd, &clr_img, 0, 0, 0));

      const VkRenderingAttachmentInfo p2_atts[2] = {
         [0] = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&fb_view),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
         [1] = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&clr_view),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      const VkRenderingInfo p2_info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = p2_atts,
      };
      precomp_calls = 0;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(fb_cmd), &p2_info);
      /* 1 CDM clear from flushing pass 1 + 2 LIBAGX_DECOMPRESS (att0 + att1). */
      CHECK(precomp_calls == 3);
      CHECK(precomp_last_idx == LIBAGX_DECOMPRESS);
      CHECK(fb_cmd->merge_cs == NULL);
      CHECK(fb_cmd->current_cs.gfx != NULL &&
            fb_cmd->current_cs.gfx->is_first_cs);
      CHECK(fb_cmd->state.gfx.render.raw_color_mask == 3);
      CHECK(hk_feedback_is_raw(fb_cmd, &fb_img, 0, 0, 0));
      CHECK(hk_feedback_is_raw(fb_cmd, &clr_img, 0, 0, 0));
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(fb_cmd), NULL);

      fb_img.feedback_prefer_raw[0] = false;
      clr_img.feedback_prefer_raw[0] = false;
      clr_img.planes[0].layout.compressed = false;
      free(fb_cmd->merge_empty_render);
      fb_cmd->merge_empty_render = NULL;

      vk_object_base_finish(&raw_z_view.vk.base);
      vk_object_base_finish(&raw_z_img.vk.base);

      list_for_each_entry_safe(struct hk_cs, cs, &fb_cmd->control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      util_dynarray_fini(&fb_cmd->feedback_raw);
      util_dynarray_fini(&fb_cmd->sync_events);
      util_dynarray_fini(&fb_cmd->sync_remap);
      util_dynarray_fini(&fb_cmd->sync_first_event);
      util_dynarray_fini(&fb_cmd->empty_barriers);
      util_dynarray_fini(&fb_cmd->occlusion_accum);
      util_dynarray_fini(&fb_cmd->query_adds);
      util_dynarray_fini(&fb_cmd->query_writes);
      vk_object_base_finish(&clr_view.vk.base);
      vk_object_base_finish(&fb_view.vk.base);
      vk_object_base_finish(&clr_img.vk.base);
      vk_object_base_finish(&fb_img.vk.base);
      vk_object_base_finish(&fb_cmd->vk.base);
      hk_gpu_busy_finish(fb_queue);
      vk_object_base_finish(&fb_queue->vk.base);
      hk_test_tile_helpers_finish(fb_dev);
      vk_object_base_finish(&fb_dev->vk.base);
      free(fb_usc);
      free(fb_ctx);
      free(fb_pool);
      free(fb_cmd);
      free(fb_queue);
      free(fb_dev);
   }

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   util_dynarray_fini(&cmd->empty_barriers);
   util_dynarray_fini(&cmd->occlusion_accum);
   util_dynarray_fini(&cmd->query_adds);
   util_dynarray_fini(&cmd->query_writes);
   vk_object_base_finish(&c_view.vk.base);
   vk_object_base_finish(&d_img.vk.base);
   vk_object_base_finish(&c_img.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&dev->vk.base);
   free(pool);
   free(cmd);
   free(dev);
   return 0;
}

int
main(void)
{
   if (test_hoisted_barrier_group_tagging())
      return 1;
   if (test_query_flush_space_check())
      return 1;
   if (test_mixed_engine_multislice_in_syncs())
      return 1;
   if (test_batched_submit_and_intra_barriers())
      return 1;
   if (test_sync_fallback_non_poisoning())
      return 1;
   if (test_narrowed_scopes_and_merge_move())
      return 1;
   if (test_in_pass_barriers_and_compute_preservation())
      return 1;
   if (test_narrowed_events())
      return 1;
   if (test_sync_ordering_edge_cases())
      return 1;
   if (test_cross_submit_overlap_and_image_writer_tracking())
      return 1;
   if (test_query_stats_overlap_and_tiling_watermark())
      return 1;
   if (test_per_image_tiling_deferral())
      return 1;
   if (test_wsi_present_syncobj_ordering())
      return 1;
   if (test_drawless_clears_lower_to_cdm_with_fragment_barrier())
      return 1;
   puts("PASS barrier-vk Commits 1-3: all barrier, batching, sync_fallback, scope, in-pass, event, and sync-review checks");
   return 0;
}
