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
struct hk_bg_eot __wrap_hk_apple9_build_bg_eot(struct hk_cmd_buffer *cmd,
                                               const VkRenderingInfo *info,
                                               bool store, bool partial,
                                               bool incomplete);
struct hk_bg_eot
__wrap_hk_apple9_build_bg_eot(struct hk_cmd_buffer *cmd,
                              const VkRenderingInfo *info, bool store,
                              bool partial, bool incomplete)
{
   (void)cmd;
   (void)info;
   (void)store;
   (void)partial;
   (void)incomplete;
   return (struct hk_bg_eot){0};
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

   /* Record a real CDM work event in sync_events so hk_sync_resolve tests
    * exercise the exact barrier sequence emitted by hk_cmd_clear.c. */
   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.cs, true, cmd->sync_scope ?: HK_SYNC_ALL);
   if (cs)
      cs->stats.cmds++;
}

static void
reset_cmd(struct hk_cmd_buffer *cmd)
{
   list_for_each_entry_safe(struct hk_cs, it, &cmd->control_streams, node) {
      list_del(&it->node);
      hk_cs_destroy(it);
   }
   cmd->current_cs.gfx = NULL;
   cmd->current_cs.cs = NULL;
   cmd->current_cs.pre_gfx = NULL;
   cmd->current_cs.post_gfx = NULL;
   cmd->merge_cs = NULL;
   cmd->merge_empty = false;
   cmd->merge_suspended = false;
   cmd->merge_feedback = false;
   cmd->merge_reach = 0;
   cmd->merge_event = 0;
   memset(&cmd->merge_key, 0, sizeof(cmd->merge_key));
   memset(&cmd->state.gfx.render, 0, sizeof(cmd->state.gfx.render));
   cmd->vk.record_result = VK_SUCCESS;
   cmd->rendering = false;
   cmd->in_meta = false;
   cmd->sync_fallback = false;
   cmd->sync_scope = 0;
   cmd->merge_move_stage = 0;
   cmd->sync_next_group = 0;
   util_dynarray_clear(&cmd->sync_events);
   util_dynarray_clear(&cmd->sync_remap);
   util_dynarray_clear(&cmd->sync_first_event);
   util_dynarray_clear(&cmd->empty_barriers);
   util_dynarray_clear(&cmd->deferred_rt_barriers);
   util_dynarray_clear(&cmd->pending_meta_inits);
   util_dynarray_clear(&cmd->pending_clears);
   util_dynarray_clear(&cmd->feedback_raw);
   for (unsigned i = 0; i < HK_CMD_POOL_COUNT; ++i)
      cmd->uploader[i].chunks[0].offset = 0;
   dispatch_count = 0;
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

int
main(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   uint8_t *pool = calloc(1, HK_CMD_BO_SIZE);
   if (!dev || !cmd || !pool)
      return 1;

   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.shader_base = 0x1000000000ull;
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   cmd->empty_barriers = UTIL_DYNARRAY_INIT;
   cmd->deferred_rt_barriers = UTIL_DYNARRAY_INIT;
   cmd->pending_meta_inits = UTIL_DYNARRAY_INIT;
   cmd->pending_clears = UTIL_DYNARRAY_INIT;
   cmd->feedback_raw = UTIL_DYNARRAY_INIT;
   uint8_t *ctx_pool = calloc(1, HK_CMD_BO_SIZE);
   if (!ctx_pool)
      return 1;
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
      CHECK(cmd->pending_meta_inits.size > 0);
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
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_meta_inits.size == 0);
   }

   /* 1b. Transient LOAD_OP_CLEAR + STORE_OP_DONT_CARE + full-screen resolve:
    *     cancels resolveImageView (which stores to RAM), skips flushing the
    *     DONT_CARE attachment before this pass, and keeps it pending with
    *     src_stages |= HK_SYNC_FRAGMENT so any later reuse in the same layout
    *     (or vkEndCommandBuffer) initializes RAM metadata after this VDM. */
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
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                       struct hk_pending_meta_init) == 1);
      struct hk_pending_meta_init *e = cmd->pending_meta_inits.data;
      CHECK(e->image == &img_unorm);
      CHECK((e->src_stages & HK_SYNC_FRAGMENT) != 0);

      /* Simulate the pass running on VDM, including an in-pass self-dependency
       * barrier that must not clobber the active attachment mid-pass. */
      struct hk_cs *pass1 = hk_cmd_buffer_get_cs_general(
         cmd, &cmd->current_cs.gfx, false, HK_SYNC_GRAPHICS);
      CHECK(pass1 != NULL);
      pass1->stats.cmds = 1;
      cmd->rendering = true;
      cmd->state.gfx.render.color_att_count = 1;
      cmd->state.gfx.render.color_att[0].iview = &view_unorm;
      emit_img_barrier(cmd, &img_unorm,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                       struct hk_pending_meta_init) == 1);
      cmd->rendering = false;
      cmd->current_cs.gfx = NULL;

      /* Subsequent partial pass in the same layout (no UNDEFINED transition)
       * must flush img_unorm after pass1's VDM. */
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
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri2);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_meta_inits.size == 0);

      unsigned n_streams =
         util_dynarray_num_elements(&cmd->sync_remap, uint32_t);
      struct hk_sync_stream *ss = calloc(n_streams, sizeof(*ss));
      CHECK(ss != NULL);
      uint32_t next_idx[2] = {0, 0};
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
      CHECK(hk_sync_resolve(
         &st, cmd->sync_events.data,
         util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event),
         cmd->sync_remap.data, ss, n_streams, false));
      struct hk_cs *cdm_cs = list_entry(pass1->node.next, struct hk_cs, node);
      CHECK(cdm_cs->type == HK_CS_CDM);
      CHECK(ss[cdm_cs->sync_id].wait.engine[HK_SYNC_RENDER] == 1u);
      free(ss);
   }

   /* 2. Partial unaligned (0,0,643,361) and partial aligned (0,0,640,352)
    *    renderArea on 960x540 R16G16B16A16_UNORM must flush libagx_fast_clear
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
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_meta_inits.size == 0);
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
    *    Pass 1 full-clears A while B stays deferred; Pass 2 full-clears B. */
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
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri_a);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                       struct hk_pending_meta_init) == 1);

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
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri_b);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_meta_inits.size == 0);
   }

   /* 4. D32S8 aspect-wise cancellation: clearing depth only flushes stencil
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
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri);
      CHECK(dispatch_count == 1);
      CHECK(dispatches[0].fc.solid_mode == 0x60606060u);
      CHECK(dispatches[0].fc.meta ==
            img_ds.planes[1].addr + img_ds.planes[1].layout.metadata_offset_B);
   }

   /* 5. Full vkCmdClearColorImage absorbs deferred init and defers the API
    *    clear; flushing emits only the API clear (1 dispatch total, not 2). */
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
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_meta_inits.size == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      hk_cmd_flush_all_pending_clears(cmd, 0);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_meta_inits.size == 0);
      CHECK(cmd->pending_clears.size == 0);
   }

   /* 6. Non-UNDEFINED barrier flushes pending init ahead of transition, and
    *    uncompressed images never queue metadata init. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_uncomp, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   CHECK(cmd->pending_meta_inits.size == 0);

   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
   CHECK(dispatch_count == 1);
   CHECK(cmd->pending_meta_inits.size == 0);

   /* 7. Transitive VkMemoryBarrier2 propagates dst_stages to pending init. */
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
      CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                       struct hk_pending_meta_init) == 1);
      struct hk_pending_meta_init *e = cmd->pending_meta_inits.data;
      CHECK((e->dst_stages & (HK_SYNC_TRANSFER | HK_SYNC_COMPUTE)) ==
            (HK_SYNC_TRANSFER | HK_SYNC_COMPUTE));
      hk_cmd_flush_meta_inits_readable(cmd, HK_SYNC_COMPUTE);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_meta_inits.size == 0);
   }

   /* 8. hk_sync_resolve verifies VDM #1 -> CDM meta init -> VDM #2 without
    *    fallback and without stalling VDM #2's tiling stage. */
   reset_cmd(cmd);
   struct hk_cs *r1 = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.gfx, false, HK_SYNC_GRAPHICS);
   CHECK(r1 != NULL);
   r1->stats.cmds = 1;
   cmd->current_cs.gfx = NULL;

   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   {
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_unorm),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {643, 361}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri);
   }
   struct hk_cs *r2 = hk_cmd_buffer_get_cs_general(
      cmd, &cmd->current_cs.gfx, false, HK_SYNC_GRAPHICS);
   CHECK(r2 != NULL);
   r2->stats.cmds = 1;
   cmd->current_cs.gfx = NULL;

   unsigned n_streams = util_dynarray_num_elements(&cmd->sync_remap, uint32_t);
   struct hk_sync_stream *sync_streams = calloc(n_streams, sizeof(*sync_streams));
   CHECK(sync_streams != NULL);
   uint32_t next_idx[2] = {0, 0};
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      enum hk_sync_engine eng =
         cs->type == HK_CS_VDM ? HK_SYNC_RENDER : HK_SYNC_CDM;
      struct hk_sync_stream *s = &sync_streams[cs->sync_id];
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
      cmd->sync_remap.data, sync_streams, n_streams, false);
   CHECK(ok);
   CHECK(next_idx[HK_SYNC_RENDER] == 2u && next_idx[HK_SYNC_CDM] == 1u);
   /* CDM init waits on VDM #1; VDM #2 waits on CDM #1 at fragment only. */
   struct hk_cs *cdm_cs = list_entry(r1->node.next, struct hk_cs, node);
   CHECK(cdm_cs->type == HK_CS_CDM);
   CHECK(sync_streams[cdm_cs->sync_id].wait.engine[HK_SYNC_RENDER] == 1u);
   CHECK(sync_streams[r2->sync_id].wait.engine[HK_SYNC_CDM] == 1u);
   CHECK(sync_streams[r2->sync_id].wait_tiling.engine[HK_SYNC_CDM] ==
         HK_SYNC_NONE);
   free(sync_streams);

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
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                       struct hk_pending_meta_init) == 2);
   }

   /* 10. Hoisted barrier ahead of cmd->merge_cs propagates dst_stages into
    *     pending meta inits without flushing the open mergeable render. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT);
   {
      struct hk_cs *open_gfx = hk_cmd_buffer_get_cs_general(
         cmd, &cmd->current_cs.gfx, false, HK_SYNC_GRAPHICS);
      CHECK(open_gfx != NULL);
      open_gfx->stats.cmds = 1;
      cmd->merge_cs = open_gfx;
      cmd->merge_key.image[0] = &img_b.vk;
      cmd->merge_reach = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
      cmd->merge_event = *util_dynarray_element(&cmd->sync_first_event,
                                                uint32_t, open_gfx->sync_id);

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
      /* Barrier took the hoisted-barrier early return (merge_cs stayed open). */
      CHECK(cmd->merge_cs == open_gfx);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                       struct hk_pending_meta_init) == 1);
      struct hk_pending_meta_init *e = cmd->pending_meta_inits.data;
      CHECK((e->dst_stages & (HK_SYNC_TRANSFER | HK_SYNC_COMPUTE)) ==
            (HK_SYNC_TRANSFER | HK_SYNC_COMPUTE));
      cmd->merge_cs = NULL;
      cmd->current_cs.gfx = NULL;
   }

   /* 11. VK_IMAGE_CREATE_ALIAS_BIT + aliased VkBuffer clobber prevention:
    *     (a) Immediate full-screen clear still elides ALIAS_BIT with 0 dispatches.
    *     (b) Memory/buffer barriers, buffer writes, and compute dispatches flush
    *         pending ALIAS_BIT entries ahead of aliased buffer writes.
    *     (c) Non-ALIAS_BIT images flush on overlapping VkBuffer writes and stay
    *         deferred across disjoint VkBuffer writes.
    *     (d) An UNDEFINED barrier on a distinct aliased image flushes the prior
    *         aliased pending entry. */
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
   CHECK(cmd->pending_meta_inits.size > 0);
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
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_meta_inits.size == 0);
   }

   /* 11b: VkMemoryBarrier2 and VkBufferMemoryBarrier2 flush ALIAS_BIT. */
   for (unsigned k = 0; k < 2; ++k) {
      reset_cmd(cmd);
      emit_img_barrier(cmd, &img_alias, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
      CHECK(cmd->pending_meta_inits.size > 0);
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
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_meta_inits.size == 0);
   }

   /* 11c: Buffer fill/copy and compute dispatch flush ALIAS_BIT ahead of write. */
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
      CHECK(dispatch_count == 2);
      CHECK(dispatches[0].sync_scope == HK_SYNC_TRANSFER);
      CHECK(dispatches[0].fc.meta ==
            img_alias.planes[0].addr +
               img_alias.planes[0].layout.metadata_offset_B);
      CHECK(cmd->pending_meta_inits.size == 0);
   }

   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_alias, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   hk_cmd_flush_meta_inits_readable(cmd,
                                    HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT);
   CHECK(dispatch_count == 1);
   CHECK(cmd->pending_meta_inits.size == 0);

   /* 11d: Non-ALIAS_BIT image stays deferred on disjoint buffer write, flushes
    *      on overlapping VA buffer write. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   {
      struct hk_buffer disjoint_buf = {
         .vk.base.type = VK_OBJECT_TYPE_BUFFER,
         .vk.base.device = &dev->vk,
         .vk.size = 4096,
         .vk.device_address = 0x500000000ull,
      };
      struct hk_buffer overlap_buf = {
         .vk.base.type = VK_OBJECT_TYPE_BUFFER,
         .vk.base.device = &dev->vk,
         .vk.size = 4096,
         .vk.device_address = img_unorm.planes[0].addr + 256,
      };
      hk_cmd_flush_meta_inits_for_buffer(cmd, &disjoint_buf, HK_SYNC_TRANSFER);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_meta_inits.size > 0);
      hk_cmd_flush_meta_inits_for_buffer(cmd, &overlap_buf, HK_SYNC_TRANSFER);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_meta_inits.size == 0);
   }

   /* 11e: Distinct aliased image UNDEFINED transition flushes earlier alias. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_alias, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   emit_img_barrier(cmd, &img_alias_peer, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   CHECK(dispatch_count == 1);
   CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                    struct hk_pending_meta_init) == 1);
   CHECK(((struct hk_pending_meta_init *)cmd->pending_meta_inits.data)->image ==
         &img_alias_peer);

   /* 12. Host-visible hk_CmdSetEvent2 flushes pending meta inits BEFORE
    *     writing VK_EVENT_SET; device-only events keep them deferred. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   {
      struct hk_event ev_dev = {
         .base.type = VK_OBJECT_TYPE_EVENT,
         .base.device = &dev->vk,
         .addr = 0x300000000ull,
         .device_only = true,
      };
      struct hk_event ev_host = {
         .base.type = VK_OBJECT_TYPE_EVENT,
         .base.device = &dev->vk,
         .addr = 0x300000100ull,
         .device_only = false,
      };
      VkDependencyInfo empty_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      };
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&ev_dev),
                      &empty_dep);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_meta_inits.size > 0);

      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd),
                      hk_event_to_handle(&ev_host), &empty_dep);
      CHECK(dispatch_count == 2);
      CHECK(cmd->pending_meta_inits.size == 0);
      CHECK(dispatches[0].sync_scope == HK_SYNC_TRANSFER);
      CHECK(dispatches[1].sync_scope == HK_SYNC_COMPUTE);
      if (cmd->current_cs.cs)
         hk_cmd_buffer_end_compute(cmd);

      unsigned n_streams =
         util_dynarray_num_elements(&cmd->sync_remap, uint32_t);
      struct hk_sync_stream *ss = calloc(n_streams, sizeof(*ss));
      CHECK(ss != NULL);
      uint32_t next_idx[2] = {0, 0};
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
      CHECK(hk_sync_resolve(
         &st, cmd->sync_events.data,
         util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event),
         cmd->sync_remap.data, ss, n_streams, false));
      CHECK(next_idx[HK_SYNC_CDM] == 2u);
      struct hk_cs *fc_cs =
         list_first_entry(&cmd->control_streams, struct hk_cs, node);
      struct hk_cs *ev_cs = list_entry(fc_cs->node.next, struct hk_cs, node);
      CHECK(ss[ev_cs->sync_id].wait.engine[HK_SYNC_CDM] == 1u);
      free(ss);
   }

   /* 13. dst_stages == 0 (BOTTOM_OF_PIPE/NONE) is normalized to HK_SYNC_ALL at
    *     record time so merging a duplicate UNDEFINED barrier never drops it. */
   reset_cmd(cmd);
   emit_img_barrier_aspects(cmd, &img_ds, VK_IMAGE_ASPECT_DEPTH_BIT,
                            VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
   CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                    struct hk_pending_meta_init) == 1);
   CHECK(((struct hk_pending_meta_init *)cmd->pending_meta_inits.data)
            ->dst_stages == HK_SYNC_ALL);
   emit_img_barrier_aspects(cmd, &img_ds, VK_IMAGE_ASPECT_STENCIL_BIT,
                            VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT);
   CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                    struct hk_pending_meta_init) == 1);
   {
      struct hk_pending_meta_init *e = cmd->pending_meta_inits.data;
      CHECK(e->aspects ==
            (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
      CHECK(e->dst_stages == HK_SYNC_ALL);
   }

   /* 14. hk_CmdBeginRendering skips hk_cmd_prepare_rendering_meta_inits when
    *     cmd->in_meta is true, avoiding spurious flushes of unrelated
    *     allow_read images during meta graphics ops. */
   reset_cmd(cmd);
   emit_img_barrier(cmd, &img_unorm, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
   CHECK(cmd->pending_meta_inits.size > 0);
   {
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
      };
      cmd->in_meta = true;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_meta_inits.size > 0);

      /* Same render outside meta DOES flush the allow_read image. */
      cmd->rendering = false;
      cmd->current_cs.gfx = NULL;
      cmd->in_meta = false;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_meta_inits.size == 0);
   }

   /* 15. D32S8 aspect-aware rendering flush: depth-only clear (stencil NULL or
    *     VK_NULL_HANDLE) cancels depth without flushing the untouched stencil
    *     plane; a later stencil-only clear cancels stencil with 0 dispatches. */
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
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri_z);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                       struct hk_pending_meta_init) == 1);
      CHECK(((struct hk_pending_meta_init *)cmd->pending_meta_inits.data)
               ->aspects == VK_IMAGE_ASPECT_STENCIL_BIT);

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
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri_s);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_meta_inits.size == 0);
   }

   /* 15b. D32S8 in GENERAL (allow_read = true): depth-only clear cancels depth
    *      and still flushes stencil alone since shaders may sample stencil. */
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
      hk_cmd_prepare_rendering_meta_inits(cmd, &ri_z);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_meta_inits.size == 0);
      CHECK(dispatches[0].fc.solid_mode == 0x60606060u);
      CHECK(dispatches[0].fc.meta ==
            img_ds.planes[1].addr + img_ds.planes[1].layout.metadata_offset_B);
   }

   reset_cmd(cmd);
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   util_dynarray_fini(&cmd->empty_barriers);
   util_dynarray_fini(&cmd->deferred_rt_barriers);
   util_dynarray_fini(&cmd->pending_meta_inits);
   util_dynarray_fini(&cmd->pending_clears);
   util_dynarray_fini(&cmd->feedback_raw);
   free(ctx_pool);
   free(pool);
   free(cmd);
   free(dev);
   return failures != 0;
}
