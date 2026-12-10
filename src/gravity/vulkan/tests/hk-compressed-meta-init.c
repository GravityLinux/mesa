/* SPDX-License-Identifier: MIT */
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_event.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_sync.h"
#include "libagx_shaders.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c)                                                               \
   do {                                                                        \
      if (!(c)) {                                                              \
         fprintf(stderr, "%u: %s\n", __LINE__, #c);                            \
         failures++;                                                           \
      }                                                                        \
   } while (0)

struct dispatch_rec {
   enum libagx_program idx;
   struct agx_grid grid;
   unsigned sync_scope;
   struct libagx_fast_clear_args fc;
};

static unsigned failures;
static struct dispatch_rec dispatches[16];
static unsigned dispatch_count;

void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t size);
struct hk_bg_eot __wrap_hk_apple9_build_bg_eot(
   struct hk_cmd_buffer *cmd, struct hk_rendering_state *render, bool store,
   bool partial, bool incomplete);
struct hk_bg_eot
__wrap_hk_apple9_build_bg_eot(struct hk_cmd_buffer *cmd,
                              struct hk_rendering_state *render, bool store,
                              bool partial, bool incomplete)
{
   (void)cmd;
   (void)render;
   (void)store;
   (void)partial;
   (void)incomplete;
   return (struct hk_bg_eot){0};
}
void __wrap_hk_CmdClearAttachments(VkCommandBuffer commandBuffer,
                                   uint32_t attachmentCount,
                                   const VkClearAttachment *pAttachments,
                                   uint32_t rectCount,
                                   const VkClearRect *pRects);
void
__wrap_hk_CmdClearAttachments(VkCommandBuffer commandBuffer,
                              uint32_t attachmentCount,
                              const VkClearAttachment *pAttachments,
                              uint32_t rectCount, const VkClearRect *pRects)
{
   (void)attachmentCount;
   (void)pAttachments;
   (void)rectCount;
   (void)pRects;
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(commandBuffer);
   if (cmd->current_cs.gfx)
      cmd->current_cs.gfx->stats.cmds++;
}
void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t size)
{
   (void)barrier;
   if (dispatch_count < ARRAY_SIZE(dispatches)) {
      struct dispatch_rec *r = &dispatches[dispatch_count];
      memset(r, 0, sizeof(*r));
      r->idx = idx;
      r->grid = grid;
      r->sync_scope = cmd->sync_scope;
      if (size == sizeof(r->fc))
         memcpy(&r->fc, data, sizeof(r->fc));
   }
   dispatch_count++;

   /* Record a real CDM work event so hk_sync_resolve tests exercise the exact
    * barrier sequence emitted by the optimizer and command buffer. */
   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true, cmd->sync_scope ?: HK_SYNC_ALL);
   if (cs)
      cs->stats.cmds++;
}

static void
reset_cmd(struct hk_cmd_buffer *cmd)
{
   hk_cmd_free_ops(cmd);
   list_for_each_entry_safe(struct hk_cs, it, &cmd->control_streams, node) {
      list_del(&it->node);
      hk_cs_destroy(it);
   }
   cmd->current_cs.gfx = NULL;
   cmd->current_cs.cs = NULL;
   cmd->current_cs.pre_gfx = NULL;
   cmd->current_cs.post_gfx = NULL;
   memset(&cmd->state.gfx.render, 0, sizeof(cmd->state.gfx.render));
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   cmd->vk.record_result = VK_SUCCESS;
   cmd->rendering = false;
   cmd->in_meta = false;
   cmd->emitting = false;
   cmd->sync_fallback = false;
   cmd->sync_scope = 0;
   cmd->cdm_move_stage = 0;
   cmd->current_cdm_op_idx = UINT32_MAX;
   cmd->sync_next_group = 0;
   cmd->render_host_flush_required = false;
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->feedback_raw);
   for (unsigned i = 0; i < HK_CMD_POOL_COUNT; ++i)
      cmd->uploader[i].chunks[0].offset = 0;
   dispatch_count = 0;
}

static void
end_cb(struct hk_cmd_buffer *cmd)
{
   CHECK(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd)) == VK_SUCCESS);
}

static void
run_render_pass(struct hk_cmd_buffer *cmd, const VkRenderingInfo *ri,
                bool has_draw)
{
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), ri);
   if (has_draw && cmd->current_cs.gfx)
      cmd->current_cs.gfx->stats.cmds++;
   hk_cs_end_hint(cmd, HK_CS_END_RENDER_PASS);
   hk_cmd_finish_render_chunk(cmd, true);
   memset(&cmd->state.gfx.render, 0, sizeof(cmd->state.gfx.render));
   cmd->rendering = false;
}

static void
init_test_image(struct hk_image *img, struct hk_image_view *view,
                VkFormat vk_format, uint32_t width, uint32_t height,
                bool compressed, uint64_t addr, struct agx_bo *bo)
{
   memset(img, 0, sizeof(*img));
   memset(view, 0, sizeof(*view));

   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = vk_format;
   img->vk.extent = (VkExtent3D){width, height, 1};
   img->vk.mip_levels = 1;
   img->vk.array_layers = 1;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.aspects = vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT
                        ? (VK_IMAGE_ASPECT_DEPTH_BIT |
                           VK_IMAGE_ASPECT_STENCIL_BIT)
                        : VK_IMAGE_ASPECT_COLOR_BIT;

   if (vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      img->plane_count = 2;
      enum pipe_format pfs[2] = {PIPE_FORMAT_Z32_FLOAT, PIPE_FORMAT_S8_UINT};
      uint64_t cur = addr;
      for (unsigned p = 0; p < 2; ++p) {
         img->planes[p].layout = (struct ail_layout){
            .tiling = AIL_TILING_GPU,
            .compressed = compressed,
            .format = pfs[p],
            .width_px = width,
            .height_px = height,
            .depth_px = 1,
            .levels = 1,
            .sample_count_sa = 1,
            .writeable_image = !compressed,
            .renderable = true,
         };
         ail_make_miptree(&img->planes[p].layout);
         img->planes[p].addr = cur;
         img->planes[p].bo = bo;
         img->planes[p].offset_B = cur - addr;
         cur = align64(cur + img->planes[p].layout.size_B, 128);
      }
   } else {
      img->plane_count = 1;
      img->planes[0].layout = (struct ail_layout){
         .tiling = AIL_TILING_GPU,
         .compressed = compressed,
         .format = hk_format_to_pipe_format(vk_format),
         .width_px = width,
         .height_px = height,
         .depth_px = 1,
         .levels = 1,
         .sample_count_sa = 1,
         .writeable_image = !compressed,
         .renderable = true,
      };
      ail_make_miptree(&img->planes[0].layout);
      img->planes[0].addr = addr;
      img->planes[0].bo = bo;
      img->planes[0].offset_B = 0;
   }

   view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view->vk.image = &img->vk;
   view->vk.format = vk_format;
   view->vk.aspects = img->vk.aspects;
   view->vk.base_mip_level = 0;
   view->vk.level_count = 1;
   view->vk.base_array_layer = 0;
   view->vk.layer_count = 1;
}

static void
emit_img_barrier_aspects(struct hk_cmd_buffer *cmd, struct hk_image *img,
                         VkImageAspectFlags aspects, VkImageLayout old_layout,
                         VkImageLayout new_layout,
                         VkPipelineStageFlags2 src_stage,
                         VkPipelineStageFlags2 dst_stage)
{
   VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .dstStageMask = dst_stage,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .image = hk_image_to_handle(img),
      .subresourceRange = {
         .aspectMask = aspects,
         .baseMipLevel = 0,
         .levelCount = VK_REMAINING_MIP_LEVELS,
         .baseArrayLayer = 0,
         .layerCount = VK_REMAINING_ARRAY_LAYERS,
      },
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
}

static void
emit_img_barrier(struct hk_cmd_buffer *cmd, struct hk_image *img,
                 VkImageLayout old_layout, VkImageLayout new_layout,
                 VkPipelineStageFlags2 src_stage,
                 VkPipelineStageFlags2 dst_stage)
{
   emit_img_barrier_aspects(cmd, img, img->vk.aspects, old_layout, new_layout,
                            src_stage, dst_stage);
}

static bool
resolve_cb_sync(struct hk_cmd_buffer *cmd, struct hk_sync_stream **ss_out,
                uint32_t next_idx[2])
{
   unsigned n_streams = util_dynarray_num_elements(&cmd->sync_remap, uint32_t);
   struct hk_sync_stream *ss = calloc(MAX2(n_streams, 1), sizeof(*ss));
   CHECK(ss != NULL);
   next_idx[0] = next_idx[1] = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      enum hk_sync_engine eng =
         cs->type == HK_CS_VDM ? HK_SYNC_RENDER : HK_SYNC_CDM;
      struct hk_sync_stream *s = &ss[cs->sync_id];
      s->wait = hk_sync_empty();
      s->wait_tiling = hk_sync_empty();
      s->before[0] = next_idx[0];
      s->before[1] = next_idx[1];
      s->engine = eng;
      s->index = ++next_idx[eng];
   }
   struct hk_sync_state st;
   hk_sync_init(&st);
   bool ok = hk_sync_resolve(
      &st, cmd->sync_events.data,
      util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event),
      cmd->sync_remap.data, ss, n_streams, false);
   *ss_out = ss;
   return ok;
}

int
main(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   uint8_t *pool = calloc(1, HK_CMD_BO_SIZE);
   uint8_t *ctx_pool = calloc(1, HK_CMD_BO_SIZE);
   if (!dev || !cmd || !pool || !ctx_pool)
      return 1;

   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.shader_base = 0x1000000000ull;
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->ops = UTIL_DYNARRAY_INIT;
   cmd->rp_ops = UTIL_DYNARRAY_INIT;
   cmd->current_cdm_op_idx = UINT32_MAX;
   cmd->feedback_raw = UTIL_DYNARRAY_INIT;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x1000000000ull;
   cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].map = ctx_pool;
   cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].base =
      AGX_APPLE9_RENDER_CONTEXT_BASE + 0x100000;
   list_inithead(&cmd->control_streams);

   struct agx_bo bo_a = {.size = 64 * 1024 * 1024};
   struct agx_bo bo_b = {.size = 64 * 1024 * 1024};
   struct agx_bo bo_ds = {.size = 64 * 1024 * 1024};
   struct agx_bo bo_raw = {.size = 64 * 1024 * 1024};

   struct hk_image img_unorm, img_b, img_ds, img_uncomp;
   struct hk_image_view view_unorm, view_b, view_ds, view_uncomp;
   init_test_image(&img_unorm, &view_unorm, VK_FORMAT_R16G16B16A16_UNORM,
                   960, 540, true, 0x200000000ull, &bo_a);
   init_test_image(&img_b, &view_b, VK_FORMAT_R8G8B8A8_UNORM,
                   960, 540, true, 0x210000000ull, &bo_b);
   init_test_image(&img_ds, &view_ds, VK_FORMAT_D32_SFLOAT_S8_UINT,
                   960, 540, true, 0x220000000ull, &bo_ds);
   init_test_image(&img_uncomp, &view_uncomp, VK_FORMAT_R16G16B16A16_UNORM,
                   960, 540, false, 0x230000000ull, &bo_raw);

   /* 1. Full-screen LOAD_OP_CLEAR + STORE_OP_STORE cancels deferred init
    *    for both COLOR_ATTACHMENT_OPTIMAL and GENERAL (unified layouts). */
   for (unsigned k = 0; k < 2; ++k) {
      reset_cmd(cmd);
      VkImageLayout dst_layout = k == 0
                                    ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                    : VK_IMAGE_LAYOUT_GENERAL;
      emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED, dst_layout,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
      CHECK(dispatch_count == 0);

      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_unorm),
         .imageLayout = dst_layout,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      run_render_pass(cmd, &ri, true);
      end_cb(cmd);
      CHECK(dispatch_count == 0);
   }

   /* 1b. Transient LOAD_OP_CLEAR + STORE_OP_DONT_CARE + full-screen resolve:
    *     cancels resolveImageView (img_b), and keeps img_unorm's metadata
    *     init live when followed by a partial pass in the same layout (and
    *     cancels it if followed by another UNDEFINED transition). */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   emit_img_barrier(cmd, &img_b, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   {
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_unorm),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
         .resolveImageView = hk_image_view_to_handle(&view_b),
         .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      cmd->current_cs.gfx->stats.cmds++;
      /* In-pass self-dependency barrier stays inside the pass. */
      emit_img_barrier(cmd, &img_unorm,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
      hk_cs_end_hint(cmd, HK_CS_END_RENDER_PASS);
      hk_cmd_finish_render_chunk(cmd, true);
      memset(&cmd->state.gfx.render, 0, sizeof(cmd->state.gfx.render));
      cmd->rendering = false;

      /* Subsequent partial pass in the same layout needs img_unorm metadata
       * initialized (img_b was elided by resolve). */
      VkRenderingAttachmentInfo att2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_unorm),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {643, 361}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att2,
      };
      run_render_pass(cmd, &ri2, true);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
      CHECK(dispatches[0].fc.meta ==
            img_unorm.planes[0].addr +
               img_unorm.planes[0].layout.metadata_offset_B);
   }

   /* 2. Partial unaligned (0,0,643,361) and partial aligned (0,0,640,352)
    *    renderArea on 960x540 R16G16B16A16_UNORM must emit libagx_fast_clear
    *    with solid-zero metadata (0x07070707) across the full 60x34 tile grid. */
   const VkExtent2D partial_extents[2] = {{643, 361}, {640, 352}};
   for (unsigned k = 0; k < 2; ++k) {
      reset_cmd(cmd);
      emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_unorm),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, partial_extents[k]},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      run_render_pass(cmd, &ri, true);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
      CHECK(dispatches[0].sync_scope == HK_SYNC_TRANSFER);
      CHECK(dispatches[0].grid.count[0] == 60u &&
            dispatches[0].grid.count[1] == 34u &&
            dispatches[0].grid.count[2] == 1u);
      CHECK(dispatches[0].fc.meta ==
            img_unorm.planes[0].addr + img_unorm.planes[0].layout.metadata_offset_B);
      CHECK(dispatches[0].fc.body == img_unorm.planes[0].addr);
      CHECK(dispatches[0].fc.a == 0 && dispatches[0].fc.b == 0 &&
            dispatches[0].fc.c == 0 && dispatches[0].fc.d == 0);
      CHECK(dispatches[0].fc.solid_mode == 0x07070707u);
   }

   /* 3. Batched UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL across two targets:
    *    Pass 1 full-clears A, Pass 2 full-clears B -> 0 meta-init dispatches. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   emit_img_barrier(cmd, &img_b, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   {
      VkRenderingAttachmentInfo att_a = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_unorm),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri_a = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att_a,
      };
      run_render_pass(cmd, &ri_a, true);

      VkRenderingAttachmentInfo att_b = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_b),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri_b = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att_b,
      };
      run_render_pass(cmd, &ri_b, true);
      end_cb(cmd);
      CHECK(dispatch_count == 0);
   }

   /* 4. D32S8 aspect-wise cancellation: clearing depth only emits stencil
    *    alone; clearing both cancels both. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_ds, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT);
   {
      VkRenderingAttachmentInfo z_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_ds),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingAttachmentInfo s_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_ds),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .pDepthAttachment = &z_att,
         .pStencilAttachment = &s_att,
      };
      run_render_pass(cmd, &ri, true);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
      CHECK(dispatches[0].fc.solid_mode == 0x60606060u);
      CHECK(dispatches[0].fc.meta ==
            img_ds.planes[1].addr + img_ds.planes[1].layout.metadata_offset_B);
   }

   /* 5. Full vkCmdClearColorImage absorbs deferred init; end-of-CB emits only
    *    the API clear (1 dispatch total, not 2). */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_CLEAR_BIT);
   {
      VkClearColorValue cv = {.uint32 = {1, 2, 3, 4}};
      VkImageSubresourceRange rng = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 0,
         .levelCount = 1,
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&img_unorm),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &rng);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
   }

   /* 6. Non-UNDEFINED barrier prevents elision, and uncompressed images never
    *    emit metadata init. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_uncomp, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   end_cb(cmd);
   CHECK(dispatch_count == 0);

   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
   end_cb(cmd);
   CHECK(dispatch_count == 1);

   /* 7. Transitive VkMemoryBarrier2(TRANSFER -> COMPUTE) orders emitted meta
    *    init ahead of a following compute stream. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT);
   {
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      /* Record a compute stream after the barrier. */
      struct hk_cs *cs = hk_cmd_buffer_get_cs_general(
         cmd, &cmd->current_cs.cs, true, HK_SYNC_COMPUTE);
      CHECK(cs != NULL);
      cs->stats.cmds = 1;
      end_cb(cmd);
      CHECK(dispatch_count == 1);
      CHECK(dispatches[0].sync_scope == HK_SYNC_TRANSFER);
   }

   /* 8. hk_sync_resolve verifies VDM #1 -> CDM meta init -> VDM #2 without
    *    fallback and without stalling VDM #2's tiling stage. */
   reset_cmd(cmd);
   {
      VkRenderingAttachmentInfo att1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_b),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att1,
      };
      run_render_pass(cmd, &ri1, true);

      emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);

      VkRenderingAttachmentInfo att2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_unorm),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {643, 361}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att2,
      };
      run_render_pass(cmd, &ri2, true);
      end_cb(cmd);

      struct hk_sync_stream *sync_streams = NULL;
      uint32_t next_idx[2];
      CHECK(resolve_cb_sync(cmd, &sync_streams, next_idx));
      CHECK(next_idx[HK_SYNC_RENDER] == 2u && next_idx[HK_SYNC_CDM] == 1u);
      struct hk_cs *r1 =
         list_first_entry(&cmd->control_streams, struct hk_cs, node);
      struct hk_cs *cdm_cs = list_entry(r1->node.next, struct hk_cs, node);
      struct hk_cs *r2 = list_entry(cdm_cs->node.next, struct hk_cs, node);
      CHECK(r1->type == HK_CS_VDM && cdm_cs->type == HK_CS_CDM &&
            r2->type == HK_CS_VDM);
      CHECK(sync_streams[cdm_cs->sync_id].wait.engine[HK_SYNC_RENDER] == 1u);
      CHECK(sync_streams[r2->sync_id].wait.engine[HK_SYNC_CDM] == 1u);
      CHECK(sync_streams[r2->sync_id].wait_tiling.engine[HK_SYNC_CDM] ==
            HK_SYNC_NONE);
      free(sync_streams);
   }

   /* 9. Null imageView ignores resolveMode/resolveImageView (including stale
    *    poison handles and valid pending views) on color and depth/stencil. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_b, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   emit_img_barrier(cmd, &img_ds, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT);
   {
      VkRenderingAttachmentInfo color_atts[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = VK_NULL_HANDLE,
            .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
            .resolveImageView = hk_image_view_to_handle(&view_b),
         },
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = VK_NULL_HANDLE,
            .resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
            .resolveImageView = (VkImageView)(uintptr_t)0xdeadbeefu,
         },
      };
      VkRenderingAttachmentInfo ds_null = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = VK_NULL_HANDLE,
         .resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
         .resolveImageView = hk_image_view_to_handle(&view_ds),
      };
      VkRenderingAttachmentInfo s_poison = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = VK_NULL_HANDLE,
         .resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
         .resolveImageView = (VkImageView)(uintptr_t)0xdeadbeefu,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = color_atts,
         .pDepthAttachment = &ds_null,
         .pStencilAttachment = &s_poison,
      };
      run_render_pass(cmd, &ri, false);
      end_cb(cmd);
      /* Neither img_b nor img_ds was cleared: 3 dispatches (img_b + D + S). */
      CHECK(dispatch_count == 3);
   }

   /* 11. VK_IMAGE_CREATE_ALIAS_BIT + aliased VkBuffer clobber prevention:
    *     (a) Immediate full-screen clear still elides ALIAS_BIT with 0 dispatches.
    *     (b) Memory/buffer barriers & buffer fill emit ALIAS_BIT before write.
    *     (c) Non-ALIAS_BIT image elides across disjoint buffer write, emits on
    *         overlapping VA buffer write.
    *     (d) Distinct aliased image UNDEFINED transition emits earlier alias. */
   struct hk_image img_alias, img_alias_peer;
   struct hk_image_view view_alias, view_alias_peer;
   init_test_image(&img_alias, &view_alias, VK_FORMAT_R16G16B16A16_UNORM, 960,
                   540, true, 0x240000000ull, &bo_a);
   img_alias.vk.create_flags |= VK_IMAGE_CREATE_ALIAS_BIT;
   init_test_image(&img_alias_peer, &view_alias_peer,
                   VK_FORMAT_R8G8B8A8_UNORM, 960, 540, true, 0x240000000ull,
                   &bo_a);
   img_alias_peer.vk.create_flags |= VK_IMAGE_CREATE_ALIAS_BIT;

   /* 11a: Immediate full-screen clear elides ALIAS_BIT. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_alias, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   {
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_alias),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      run_render_pass(cmd, &ri, true);
      end_cb(cmd);
      CHECK(dispatch_count == 0);
   }

   /* 11b: VkMemoryBarrier2 and VkBufferMemoryBarrier2 block elision of ALIAS_BIT. */
   for (unsigned k = 0; k < 2; ++k) {
      reset_cmd(cmd);
      emit_img_barrier(cmd, &img_alias, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      };
      VkBufferMemoryBarrier2 bb = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = k == 0 ? 1 : 0,
         .pMemoryBarriers = k == 0 ? &mb : NULL,
         .bufferMemoryBarrierCount = k == 1 ? 1 : 0,
         .pBufferMemoryBarriers = k == 1 ? &bb : NULL,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      /* Even with a later full-screen clear, ALIAS_BIT could not cross barrier. */
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_alias),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      run_render_pass(cmd, &ri, true);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
   }

   /* 11c: Buffer fill emits ALIAS_BIT metadata init ahead of buffer write. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_alias, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   {
      struct hk_buffer buf = {
         .vk.base.type = VK_OBJECT_TYPE_BUFFER,
         .vk.base.device = &dev->vk,
         .vk.size = 4096,
         .vk.device_address = 0x240000000ull,
      };
      hk_CmdFillBuffer(hk_cmd_buffer_to_handle(cmd), hk_buffer_to_handle(&buf),
                       0, 4096, 0x12345678u);
      end_cb(cmd);
      /* Note: CmdFillBuffer records CDM op before end_cb emits meta-init, so
       * dispatches[0] is the fill recorded eagerly and dispatches[1] is meta
       * init emitted at op position 0 (before the fill in control_streams!). */
      CHECK(dispatch_count == 2);
      struct hk_cs *first =
         list_first_entry(&cmd->control_streams, struct hk_cs, node);
      CHECK(first->type == HK_CS_CDM);
   }

   /* 11d: Non-ALIAS_BIT image elides across disjoint buffer write, emits on
    *      overlapping VA buffer write. */
   for (unsigned k = 0; k < 2; ++k) {
      reset_cmd(cmd);
      emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
      struct hk_buffer buf = {
         .vk.base.type = VK_OBJECT_TYPE_BUFFER,
         .vk.base.device = &dev->vk,
         .vk.size = 4096,
         .vk.device_address =
            k == 0 ? 0x500000000ull : (img_unorm.planes[0].addr + 256),
      };
      hk_cmd_note_use(cmd, 0, NULL, NULL, &buf, NULL);
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_unorm),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      run_render_pass(cmd, &ri, true);
      end_cb(cmd);
      CHECK(dispatch_count == k);
   }

   /* 11e: Distinct aliased image UNDEFINED transition blocks elision of earlier alias. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_alias, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   emit_img_barrier(cmd, &img_alias_peer, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   {
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_alias),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      run_render_pass(cmd, &ri, true);
      end_cb(cmd);
      /* Both img_alias (stopped by img_alias_peer) and img_alias_peer emit. */
      CHECK(dispatch_count == 2);
   }

   /* 12. Host-visible hk_CmdSetEvent2 orders meta init BEFORE VK_EVENT_SET;
    *     device-only events allow elision by a subsequent full-screen clear. */
   for (unsigned host = 0; host < 2; ++host) {
      reset_cmd(cmd);
      emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
      struct hk_event ev = {
         .base.type = VK_OBJECT_TYPE_EVENT,
         .base.device = &dev->vk,
         .addr = 0x300000000ull + host * 0x100,
         .device_only = !host,
      };
      VkDependencyInfo empty_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      };
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&ev),
                      &empty_dep);
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_unorm),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      run_render_pass(cmd, &ri, true);
      end_cb(cmd);
      if (!host) {
         CHECK(dispatch_count == 0);
      } else {
         /* Host event emits meta init (TRANSFER) + event write (COMPUTE). */
         CHECK(dispatch_count == 2);
         struct hk_sync_stream *ss = NULL;
         uint32_t next_idx[2];
         CHECK(resolve_cb_sync(cmd, &ss, next_idx));
         /* Meta init precedes event write in control_streams. */
         CHECK(next_idx[HK_SYNC_CDM] >= 1u);
         free(ss);
      }
   }

   /* 14. Meta graphics ops do not block elision of unrelated allow_read images,
    *     while non-meta graphics passes DO stop elision of allow_read images. */
   for (unsigned in_meta = 0; in_meta < 2; ++in_meta) {
      reset_cmd(cmd);
      emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
      };
      cmd->in_meta = in_meta != 0;
      run_render_pass(cmd, &ri, true);
      cmd->in_meta = false;

      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_unorm),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri_clear = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      run_render_pass(cmd, &ri_clear, true);
      end_cb(cmd);
      CHECK(dispatch_count == (in_meta ? 0u : 1u));
   }

   /* 15. D32S8 aspect-aware elision: depth-only clear cancels depth without
    *     blocking stencil; later stencil-only clear cancels stencil -> 0 dispatches. */
   for (unsigned k = 0; k < 2; ++k) {
      reset_cmd(cmd);
      emit_img_barrier(cmd, &img_ds, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT);
      VkRenderingAttachmentInfo z_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_ds),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingAttachmentInfo s_null = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = VK_NULL_HANDLE,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri_z = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .pDepthAttachment = &z_att,
         .pStencilAttachment = k == 0 ? NULL : &s_null,
      };
      run_render_pass(cmd, &ri_z, true);

      VkRenderingAttachmentInfo s_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_ds),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri_s = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .pStencilAttachment = &s_att,
      };
      run_render_pass(cmd, &ri_s, true);
      end_cb(cmd);
      CHECK(dispatch_count == 0);
   }

   /* 15b. D32S8 in GENERAL (allow_read = true): depth-only clear cancels depth
    *      and still emits stencil alone since shaders may sample stencil. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_ds, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT);
   {
      VkRenderingAttachmentInfo z_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_ds),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri_z = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {960, 540}},
         .layerCount = 1,
         .pDepthAttachment = &z_att,
      };
      run_render_pass(cmd, &ri_z, true);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
      CHECK(dispatches[0].fc.solid_mode == 0x60606060u);
      CHECK(dispatches[0].fc.meta ==
            img_ds.planes[1].addr + img_ds.planes[1].layout.metadata_offset_B);
   }

   /* 16. VK_KHR_maintenance9 3D 2D_ARRAY_COMPATIBLE sliced barriers &
    *     read-only UNDEFINED transitions:
    *     (a) UNDEFINED -> TRANSFER_DST on slice 3 of a compressed 3D image
    *         with maintenance9 enabled only initializes slice 3 (z=1).
    *     (b) UNDEFINED -> SHADER_READ_ONLY_OPTIMAL (strict read-only layout)
    *         does not emit destructive fast-clear dispatches. */
   {
      struct hk_image img_3d;
      struct hk_image_view view_3d;
      struct agx_bo bo_3d = {.handle = 20};
      memset(&img_3d, 0, sizeof(img_3d));
      memset(&view_3d, 0, sizeof(view_3d));
      img_3d.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_3d.vk.base.device = &dev->vk;
      img_3d.vk.image_type = VK_IMAGE_TYPE_3D;
      img_3d.vk.create_flags = VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
      img_3d.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img_3d.vk.extent = (VkExtent3D){32, 32, 8};
      img_3d.vk.mip_levels = 1;
      img_3d.vk.array_layers = 1;
      img_3d.vk.samples = VK_SAMPLE_COUNT_1_BIT;
      img_3d.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_3d.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      img_3d.plane_count = 1;
      img_3d.planes[0].layout = (struct ail_layout){
         .width_px = 32,
         .height_px = 32,
         .depth_px = 8,
         .levels = 1,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      ail_make_miptree(&img_3d.planes[0].layout);
      img_3d.planes[0].addr = 0x240000000ull;
      img_3d.planes[0].bo = &bo_3d;

      dev->vk.enabled_features.maintenance9 = true;
      reset_cmd(cmd);
      VkImageMemoryBarrier2 b = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .image = hk_image_to_handle(&img_3d),
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 3,
            .layerCount = 1,
         },
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
      CHECK(dispatches[0].grid.count[2] == 1);
      CHECK(dispatches[0].fc.meta ==
            img_3d.planes[0].addr + img_3d.planes[0].layout.metadata_offset_B +
               3ull * img_3d.planes[0].layout.compression_layer_stride_B);

      reset_cmd(cmd);
      b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      end_cb(cmd);
      CHECK(dispatch_count == 0);
      dev->vk.enabled_features.maintenance9 = false;
   }

   reset_cmd(cmd);
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->ops);
   util_dynarray_fini(&cmd->rp_ops);
   util_dynarray_fini(&cmd->feedback_raw);
   free(ctx_pool);
   free(pool);
   free(cmd);
   free(dev);
   return failures != 0;
}
