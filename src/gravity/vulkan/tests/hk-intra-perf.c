/* SPDX-License-Identifier: MIT */
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_event.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_query_pool.h"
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

struct bg_rec {
   bool store;
   bool partial;
   bool incomplete;
   uint32_t color_count;
   VkAttachmentLoadOp color_load[HK_MAX_RTS];
   uint32_t color_clear[HK_MAX_RTS][4];
   bool has_depth;
   VkAttachmentLoadOp depth_load;
   float depth_clear;
   bool has_stencil;
   VkAttachmentLoadOp stencil_load;
   uint32_t stencil_clear;
};

static unsigned failures;
static struct dispatch_rec dispatches[32];
static unsigned dispatch_count;
static struct bg_rec last_bg;
static unsigned bg_call_count;

void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t size);
struct hk_bg_eot __wrap_hk_apple9_build_bg_eot(
   struct hk_cmd_buffer *cmd, struct hk_rendering_state *render, bool store,
   bool partial, bool incomplete);
void __wrap_hk_CmdClearAttachments(VkCommandBuffer commandBuffer,
                                   uint32_t attachmentCount,
                                   const VkClearAttachment *pAttachments,
                                   uint32_t rectCount,
                                   const VkClearRect *pRects);

struct hk_bg_eot
__wrap_hk_apple9_build_bg_eot(struct hk_cmd_buffer *cmd,
                              struct hk_rendering_state *render, bool store,
                              bool partial, bool incomplete)
{
   (void)cmd;
   if (!store && !partial) {
      memset(&last_bg, 0, sizeof(last_bg));
      last_bg.store = store;
      last_bg.partial = partial;
      last_bg.incomplete = incomplete;
      last_bg.color_count = MIN2(render->color_att_count, HK_MAX_RTS);
      for (uint32_t i = 0; i < last_bg.color_count; ++i) {
         last_bg.color_load[i] = render->color_att[i].load_op;
         memcpy(last_bg.color_clear[i], render->color_att[i].clear_colour, 16);
      }
      if (render->depth_att.iview) {
         last_bg.has_depth = true;
         last_bg.depth_load = render->depth_att.load_op;
         last_bg.depth_clear = uif(render->depth_att.clear_colour[0]);
      }
      if (render->stencil_att.iview) {
         last_bg.has_stencil = true;
         last_bg.stencil_load = render->stencil_att.load_op;
         last_bg.stencil_clear = render->stencil_att.clear_colour[1];
      }
      bg_call_count++;
   }
   return (struct hk_bg_eot){0};
}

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
   cmd->vk.dynamic_graphics_state.feedback_loops = 0;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   cmd->vk.record_result = VK_SUCCESS;
   cmd->rendering = false;
   cmd->in_meta = false;
   cmd->emitting = false;
   cmd->sync_fallback = false;
   cmd->sync_scope = 0;
   cmd->end_hint = HK_CS_END_UNKNOWN;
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
   bg_call_count = 0;
   memset(&last_bg, 0, sizeof(last_bg));
}

static void
end_cb(struct hk_cmd_buffer *cmd)
{
   CHECK(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd)) == VK_SUCCESS);
}

static unsigned
count_streams(const struct hk_cmd_buffer *cmd, enum hk_cs_type type)
{
   unsigned n = 0;
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == type)
         n++;
   }
   return n;
}

static bool
resolve_cmd_sync(const struct hk_cmd_buffer *cmd, struct hk_sync_state *st,
                 struct hk_sync_stream *streams, unsigned max_streams,
                 unsigned *out_count)
{
   unsigned n = util_dynarray_num_elements(&cmd->sync_remap, uint32_t);
   CHECK(n <= max_streams);
   if (n > max_streams)
      return false;
   memset(streams, 0, n * sizeof(*streams));
   uint32_t counts[HK_SYNC_ENGINE_COUNT] = {0, 0};
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      enum hk_sync_engine eng =
         cs->type == HK_CS_VDM ? HK_SYNC_RENDER : HK_SYNC_CDM;
      struct hk_sync_stream *s = &streams[cs->sync_id];
      s->engine = eng;
      s->before[0] = counts[0];
      s->before[1] = counts[1];
      s->index = ++counts[eng];
      s->wait = hk_sync_empty();
      s->wait_tiling = hk_sync_empty();
   }
   if (out_count)
      *out_count = n;
   return hk_sync_resolve(
      st, cmd->sync_events.data,
      util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event),
      cmd->sync_remap.data, streams, n, cmd->sync_fallback);
}

static void
init_test_image(struct hk_image *img, struct hk_image_view *view,
                VkFormat vk_format, uint32_t width, uint32_t height,
                uint32_t levels, uint32_t layers, bool compressed,
                uint64_t addr, struct agx_bo *bo)
{
   memset(img, 0, sizeof(*img));
   memset(view, 0, sizeof(*view));

   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = vk_format;
   img->vk.extent = (VkExtent3D){width, height, 1};
   img->vk.mip_levels = levels;
   img->vk.array_layers = layers;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.aspects = vk_format_aspects(vk_format);
   img->vk.usage =
      (img->vk.aspects & VK_IMAGE_ASPECT_COLOR_BIT)
         ? (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT)
         : (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

   if (vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      img->plane_count = 2;
      enum pipe_format pfmts[2] = {PIPE_FORMAT_Z32_FLOAT, PIPE_FORMAT_S8_UINT};
      for (unsigned p = 0; p < 2; ++p) {
         struct ail_layout *l = &img->planes[p].layout;
         *l = (struct ail_layout){
            .width_px = width,
            .height_px = height,
            .depth_px = layers,
            .sample_count_sa = 1,
            .levels = levels,
            .tiling = AIL_TILING_GPU,
            .compressed = compressed,
            .format = pfmts[p],
            .writeable_image = !compressed,
            .renderable = true,
         };
         ail_make_miptree(l);
         img->planes[p].addr = addr + (uint64_t)p * 0x2000000ull;
         img->planes[p].bo = bo;
      }
   } else {
      img->plane_count = 1;
      struct ail_layout *l = &img->planes[0].layout;
      *l = (struct ail_layout){
         .width_px = width,
         .height_px = height,
         .depth_px = layers,
         .sample_count_sa = 1,
         .levels = levels,
         .tiling = AIL_TILING_GPU,
         .compressed = compressed,
         .format = hk_format_to_pipe_format(vk_format),
         .writeable_image = !compressed,
         .renderable = true,
      };
      ail_make_miptree(l);
      img->planes[0].addr = addr;
      img->planes[0].bo = bo;
   }

   view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view->vk.image = &img->vk;
   view->vk.format = vk_format;
   view->vk.aspects = img->vk.aspects;
   view->vk.base_mip_level = 0;
   view->vk.level_count = 1;
   view->vk.base_array_layer = 0;
   view->vk.layer_count = layers;
   view->plane_count = img->plane_count;
   for (unsigned p = 0; p < img->plane_count; ++p)
      view->planes[p].image_plane = p;
}

static void
emit_img_barrier(struct hk_cmd_buffer *cmd, struct hk_image *img,
                 VkImageLayout old_layout, VkImageLayout new_layout,
                 VkPipelineStageFlags2 src_stage,
                 VkPipelineStageFlags2 dst_stage,
                 VkAccessFlags2 src_access, VkAccessFlags2 dst_access)
{
   VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(img),
      .subresourceRange =
         {
            .aspectMask = img->vk.aspects,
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
simulate_draw(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false);
   if (cs)
      cs->stats.cmds++;
}

static void
simulate_compute(struct hk_cmd_buffer *cmd)
{
   unsigned saved = cmd->sync_scope;
   cmd->sync_scope = HK_SYNC_COMPUTE;
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
   if (cs)
      cs->stats.cmds++;
   cmd->sync_scope = saved;
}

static void
simulate_transfer(struct hk_cmd_buffer *cmd)
{
   unsigned saved = cmd->sync_scope;
   cmd->sync_scope = HK_SYNC_TRANSFER;
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
   if (cs)
      cs->stats.cmds++;
   cmd->sync_scope = saved;
}

static void
run_color_pass(struct hk_cmd_buffer *cmd, struct hk_image_view *view,
               VkImageLayout layout, VkAttachmentLoadOp load_op,
               VkAttachmentStoreOp store_op, VkRect2D area,
               const VkClearColorValue *cv, bool draw, uint64_t written_bits,
               uint64_t may_sample_bits, bool merge_writes)
{
   VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(view),
      .imageLayout = layout,
      .loadOp = load_op,
      .storeOp = store_op,
   };
   if (cv)
      att.clearValue.color = *cv;
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = area,
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
   if (draw) {
      simulate_draw(cmd);
      if (cmd->current_cs.gfx) {
         cmd->current_cs.gfx->inter_att_written |= written_bits;
         cmd->current_cs.gfx->inter_att_may_sample |= may_sample_bits;
         cmd->current_cs.gfx->merge_writes |= merge_writes;
      }
   }
   hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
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

   struct agx_bo bo_rt0 = {.size = 64 * 1024 * 1024};
   struct agx_bo bo_rt1 = {.size = 64 * 1024 * 1024};
   struct agx_bo bo_ds = {.size = 64 * 1024 * 1024};
   struct agx_bo bo_res = {.size = 64 * 1024 * 1024};
   struct agx_bo bo_arr = {.size = 64 * 1024 * 1024};
   struct agx_bo bo_mip = {.size = 64 * 1024 * 1024};
   struct agx_bo bo_alias = {.size = 64 * 1024 * 1024};

   struct hk_image rt0, rt1, ds, res, arr, mip2, alias_img;
   struct hk_image_view rt0_v, rt1_v, ds_v, res_v, arr_v, mip2_v, alias_v;
   init_test_image(&rt0, &rt0_v, VK_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, 1, true,
                   0x100000000ull, &bo_rt0);
   init_test_image(&rt1, &rt1_v, VK_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, 1, true,
                   0x200000000ull, &bo_rt1);
   init_test_image(&ds, &ds_v, VK_FORMAT_D32_SFLOAT_S8_UINT, 256, 256, 1, 1,
                   true, 0x300000000ull, &bo_ds);
   init_test_image(&res, &res_v, VK_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, 1,
                   false, 0x400000000ull, &bo_res);
   init_test_image(&arr, &arr_v, VK_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, 2, true,
                   0x500000000ull, &bo_arr);
   init_test_image(&mip2, &mip2_v, VK_FORMAT_R8G8B8A8_UNORM, 256, 256, 2, 1,
                   true, 0x600000000ull, &bo_mip);
   init_test_image(&alias_img, &alias_v, VK_FORMAT_R8G8B8A8_UNORM, 256, 256, 1,
                   1, true, 0x700000000ull, &bo_alias);
   alias_img.vk.create_flags |= VK_IMAGE_CREATE_ALIAS_BIT;

   const VkRect2D full_area = {{0, 0}, {256, 256}};
   const VkRect2D partial_area = {{0, 0}, {128, 128}};
   const VkImageSubresourceRange full_color_rng = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };

   /* 1. vkCmdClearColorImage -> TRANSFER_DST -> COLOR_ATT -> full-screen
    *    LOAD_OP_LOAD render pass folds directly into tile LOAD_OP_CLEAR with
    *    0 CDM dispatches, and preserves transitive ordering from prior work. */
   reset_cmd(cmd);
   {
      simulate_compute(cmd);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_GENERAL,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT);

      VkClearColorValue cv = {.uint32 = {0x11223344u, 0x55667788u, 0x99aabbccu, 0xddeeff00u}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);

      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      end_cb(cmd);

      CHECK(dispatch_count == 0);
      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
      CHECK(count_streams(cmd, HK_CS_CDM) == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(memcmp(last_bg.color_clear[0], cv.uint32, 16) == 0);

      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream ss[8];
      unsigned n_s = 0;
      CHECK(resolve_cmd_sync(cmd, &st, ss, ARRAY_SIZE(ss), &n_s));
      struct hk_cs *c0 =
         list_first_entry(&cmd->control_streams, struct hk_cs, node);
      struct hk_cs *v0 = list_entry(c0->node.next, struct hk_cs, node);
      CHECK(c0->type == HK_CS_CDM && v0->type == HK_CS_VDM);
      CHECK(ss[v0->sync_id].wait.engine[HK_SYNC_CDM] == 1u);
   }

   /* 2. D3D12 multi-RT clear pattern: 3 separate drawless clear-only render
    *    passes (RT0, RT1, DS) fold into a single subsequent MRT render pass
    *    with 0 CDM dispatches and 1 VDM stream. */
   reset_cmd(cmd);
   {
      VkClearColorValue cv0 = {.uint32 = {1, 2, 3, 4}};
      VkClearColorValue cv1 = {.uint32 = {5, 6, 7, 8}};
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, &cv0, false, 0, 0, false);
      run_color_pass(cmd, &rt1_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, &cv1, false, 0, 0, false);

      VkRenderingAttachmentInfo z_clr = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&ds_v),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue.depthStencil = {.depth = 0.75f, .stencil = 0x2au},
      };
      VkRenderingInfo ri_ds = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = full_area,
         .layerCount = 1,
         .pDepthAttachment = &z_clr,
         .pStencilAttachment = &z_clr,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri_ds);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      VkRenderingAttachmentInfo mrt[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&rt0_v),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&rt1_v),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      VkRenderingAttachmentInfo ds_ld = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&ds_v),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri_mrt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = full_area,
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = mrt,
         .pDepthAttachment = &ds_ld,
         .pStencilAttachment = &ds_ld,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri_mrt);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      end_cb(cmd);

      CHECK(dispatch_count == 0);
      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
      CHECK(count_streams(cmd, HK_CS_CDM) == 0);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(last_bg.color_load[1] == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(memcmp(last_bg.color_clear[0], cv0.uint32, 16) == 0);
      CHECK(memcmp(last_bg.color_clear[1], cv1.uint32, 16) == 0);
      CHECK(last_bg.depth_load == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(last_bg.depth_clear == 0.75f);
      CHECK(last_bg.stencil_load == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(last_bg.stencil_clear == 0x2au);
   }

   /* 3. Separate depth & stencil vkCmdClearDepthStencilImage on D32S8 both fold
    *    into a single render pass with 0 CDM dispatches. */
   reset_cmd(cmd);
   {
      VkClearDepthStencilValue zd = {.depth = 0.25f, .stencil = 0};
      VkClearDepthStencilValue sd = {.depth = 0.0f, .stencil = 0x55u};
      VkImageSubresourceRange zr = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
      VkImageSubresourceRange sr = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
      hk_CmdClearDepthStencilImage(hk_cmd_buffer_to_handle(cmd),
                                   hk_image_to_handle(&ds),
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zd, 1,
                                   &zr);
      hk_CmdClearDepthStencilImage(hk_cmd_buffer_to_handle(cmd),
                                   hk_image_to_handle(&ds),
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &sd, 1,
                                   &sr);
      emit_img_barrier(cmd, &ds, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

      VkRenderingAttachmentInfo ds_ld = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&ds_v),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = full_area,
         .layerCount = 1,
         .pDepthAttachment = &ds_ld,
         .pStencilAttachment = &ds_ld,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      end_cb(cmd);

      CHECK(dispatch_count == 0);
      CHECK(last_bg.depth_load == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(last_bg.depth_clear == 0.25f);
      CHECK(last_bg.stencil_load == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(last_bg.stencil_clear == 0x55u);
   }

   /* 4a. Compressed UNDEFINED -> ClearColorImage -> TRANSFER_DST->COLOR_ATT ->
    *     full-screen LOAD_OP_LOAD + STORE_OP_STORE: both meta init & clear
    *     are eliminated/folded -> 0 CDM dispatches! */
   reset_cmd(cmd);
   {
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT, 0,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT);
      VkClearColorValue cv = {.uint32 = {10, 20, 30, 40}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      end_cb(cmd);
      CHECK(dispatch_count == 0);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_CLEAR);
   }

   /* 4b. Compressed UNDEFINED -> ClearColorImage -> LOAD_OP_LOAD +
    *     STORE_OP_DONT_CARE: clear folds into tile, meta init still runs so
    *     RAM metadata is valid. */
   reset_cmd(cmd);
   {
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT, 0,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT);
      VkClearColorValue cv = {.uint32 = {1, 1, 1, 1}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD,
                     VK_ATTACHMENT_STORE_OP_DONT_CARE, full_area, NULL, true, 0,
                     0, false);
      end_cb(cmd);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(dispatch_count == 1);
   }

   /* 4d. Compressed UNDEFINED -> empty Pass 1 (CLEAR+STORE) -> Pass 2
    *     (LOAD+STORE) -> 0 CDM dispatches, 1 VDM stream. */
   reset_cmd(cmd);
   {
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      VkClearColorValue cv = {.uint32 = {7, 8, 9, 10}};
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, &cv, false, 0, 0, false);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      end_cb(cmd);
      CHECK(dispatch_count == 0);
      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(memcmp(last_bg.color_clear[0], cv.uint32, 16) == 0);
   }

   /* 5. Dead-clear elimination: overwritten by LOAD_OP_CLEAR, LOAD_OP_DONT_CARE,
    *    UNDEFINED transition, or later vkCmdClearColorImage -> 0 dispatches. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      reset_cmd(cmd);
      VkClearColorValue cv = {.uint32 = {1, 2, 3, 4}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      if (mode == 0) {
         emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                          VK_PIPELINE_STAGE_2_CLEAR_BIT,
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                          VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         VkClearColorValue cv2 = {.uint32 = {9, 9, 9, 9}};
         run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        VK_ATTACHMENT_LOAD_OP_CLEAR,
                        VK_ATTACHMENT_STORE_OP_STORE, full_area, &cv2, true, 0,
                        0, false);
      } else if (mode == 1) {
         emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                          VK_PIPELINE_STAGE_2_CLEAR_BIT,
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                          VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                        VK_ATTACHMENT_STORE_OP_STORE, full_area, NULL, true, 0,
                        0, false);
      } else if (mode == 2) {
         emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_UNDEFINED,
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                          VK_PIPELINE_STAGE_2_CLEAR_BIT,
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        VK_ATTACHMENT_LOAD_OP_CLEAR,
                        VK_ATTACHMENT_STORE_OP_STORE, full_area, &cv, true, 0,
                        0, false);
      } else {
         /* Overwritten by second ClearColorImage -> only 1 dispatch total. */
         VkClearColorValue cv2 = {.uint32 = {5, 5, 5, 5}};
         hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                               hk_image_to_handle(&rt0),
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv2, 1,
                               &full_color_rng);
      }
      end_cb(cmd);
      CHECK(dispatch_count == (mode == 3 ? 1u : 0u));
   }

   /* 6a. Partial renderArea MUST NOT fold (emits CDM clear ordered before VDM). */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.uint32 = {1, 2, 3, 4}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     partial_area, NULL, true, 0, 0, false);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
   }

   /* 6b. Hazards that MUST NOT fold: STORE_OP_NONE, ALIAS_BIT, input attachment,
    *     host SetEvent, WriteTimestamp, unconsumed clear at EndCB. */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.uint32 = {1, 2, 3, 4}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                     full_area, NULL, true, 0, 0, false);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
   }

   /* ALIAS_BIT image must NOT fold. */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.uint32 = {1, 2, 3, 4}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&alias_img),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      emit_img_barrier(cmd, &alias_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      run_color_pass(cmd, &alias_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
   }

   /* GENERAL layout + compute dispatch MUST NOT fold/cancel. */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.uint32 = {1, 2, 3, 4}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0), VK_IMAGE_LAYOUT_GENERAL,
                            &cv, 1, &full_color_rng);
      simulate_compute(cmd);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, &cv, true, 0, 0, false);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
   }

   /* Host-visible SetEvent2 + ResetEvent2 prevent folding across event. */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.uint32 = {1, 2, 3, 4}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      struct hk_event ev = {
         .base.type = VK_OBJECT_TYPE_EVENT,
         .base.device = &dev->vk,
         .addr = 0x300000000ull,
         .device_only = false,
      };
      VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&ev),
                      &dep);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      end_cb(cmd);
      /* 1 clear + 1 event write = 2 dispatches; clear did NOT fold. */
      CHECK(dispatch_count == 2);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
   }

   /* Unconsumed empty-VDM clear emits CDM clear at EndCommandBuffer. */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.uint32 = {1, 2, 3, 4}};
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, &cv, false, 0, 0, false);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
      CHECK(count_streams(cmd, HK_CS_VDM) == 0);
      CHECK(count_streams(cmd, HK_CS_CDM) == 1);
   }

   /* 6q: Global VkMemoryBarrier2 with non-attachment dst prevents folding. */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.uint32 = {1, 2, 3, 4}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      end_cb(cmd);
      CHECK(dispatch_count == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
   }

   /* 7. Ceremonial RT -> SRV -> RT barrier cancellation:
    *    Pass 1 -> RT->SRV -> SRV->RT -> Pass 2 merges into 1 VDM stream! */
   reset_cmd(cmd);
   {
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, HK_ATT_COLOR_MASK(0, 0xfu), 0,
                     false);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, HK_ATT_COLOR_MASK(0, 0xfu), 0,
                     false);
      end_cb(cmd);
      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
      CHECK(count_streams(cmd, HK_CS_CDM) == 0);
   }

   /* 8. Multi-RT + depth/stencil batch + mixed unrelated image barrier in one
    *    VkDependencyInfo merges cleanly into 1 VDM stream. */
   reset_cmd(cmd);
   {
      VkRenderingAttachmentInfo mrt[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&rt0_v),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&rt1_v),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      VkRenderingAttachmentInfo ds_a = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&ds_v),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = full_area,
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = mrt,
         .pDepthAttachment = &ds_a,
         .pStencilAttachment = &ds_a,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      VkImageMemoryBarrier2 b1[3] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image = hk_image_to_handle(&rt0),
            .subresourceRange = full_color_rng,
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            .image = hk_image_to_handle(&ds),
            .subresourceRange = {ds.vk.aspects, 0, 1, 0, 1},
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image = hk_image_to_handle(&res),
            .subresourceRange = full_color_rng,
         },
      };
      VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 3,
         .pImageMemoryBarriers = b1,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep1);

      VkImageMemoryBarrier2 b2[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = hk_image_to_handle(&rt0),
            .subresourceRange = full_color_rng,
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
            .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .image = hk_image_to_handle(&ds),
            .subresourceRange = {ds.vk.aspects, 0, 1, 0, 1},
         },
      };
      VkDependencyInfo dep2 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 2,
         .pImageMemoryBarriers = b2,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep2);

      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      end_cb(cmd);
      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
   }

   /* 9. Bindless hazard: uncancelled RT -> SRV (no matching SRV -> RT before
    *    Pass 2) MUST NOT merge! */
   reset_cmd(cmd);
   {
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      end_cb(cmd);
      CHECK(count_streams(cmd, HK_CS_VDM) == 2);
   }

   /* 10. Intervening compute/transfer between RT->SRV and SRV->RT MUST NOT merge. */
   for (unsigned kind = 0; kind < 2; ++kind) {
      reset_cmd(cmd);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      if (kind == 0)
         simulate_compute(cmd);
      else
         simulate_transfer(cmd);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      end_cb(cmd);
      CHECK(count_streams(cmd, HK_CS_VDM) == 2);
   }

   /* 11. Ineligible RT->SRV->RT cases MUST NOT merge: ALIAS_BIT, shader writes
    *     in Pass 1, or input attachment read. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      reset_cmd(cmd);
      struct hk_image *im = mode == 0 ? &alias_img : &rt0;
      struct hk_image_view *iv = mode == 0 ? &alias_v : &rt0_v;
      run_color_pass(cmd, iv, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, mode == 1);
      emit_img_barrier(cmd, im, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       mode == 2 ? VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT
                                 : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      emit_img_barrier(cmd, im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      run_color_pass(cmd, iv, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      end_cb(cmd);
      CHECK(count_streams(cmd, HK_CS_VDM) == 2);
   }

   /* 12. Combined Package C-Intra: ClearColorImage -> folded Pass 1 ->
    *     RT->SRV -> SRV->RT -> Pass 2 => 0 CDM dispatches, 1 merged VDM! */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.uint32 = {0xaa, 0xbb, 0xcc, 0xdd}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      end_cb(cmd);
      CHECK(dispatch_count == 0);
      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
      CHECK(count_streams(cmd, HK_CS_CDM) == 0);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(memcmp(last_bg.color_clear[0], cv.uint32, 16) == 0);
   }

   /* 14. Transitive execution-dependency chains across cancelled RT->SRV->RT:
    *     CDM #1 -> merged VDM(Pass1+Pass2) -> CDM #2 must preserve waits on
    *     both sides via hoisted B1/B2 and trailing barrier! */
   reset_cmd(cmd);
   {
      simulate_compute(cmd);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, 0, 0, false);
      simulate_compute(cmd);
      end_cb(cmd);

      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
      CHECK(count_streams(cmd, HK_CS_CDM) == 2);
      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream ss[8];
      unsigned n_s = 0;
      CHECK(resolve_cmd_sync(cmd, &st, ss, ARRAY_SIZE(ss), &n_s));
      struct hk_cs *c1 =
         list_first_entry(&cmd->control_streams, struct hk_cs, node);
      struct hk_cs *v1 = list_entry(c1->node.next, struct hk_cs, node);
      struct hk_cs *c2 = list_entry(v1->node.next, struct hk_cs, node);
      CHECK(c1->type == HK_CS_CDM && v1->type == HK_CS_VDM &&
            c2->type == HK_CS_CDM);
      CHECK(ss[v1->sync_id].wait.engine[HK_SYNC_CDM] == 1u);
      CHECK(ss[c2->sync_id].wait.engine[HK_SYNC_RENDER] == 1u);
   }

   /* 15. VK_KHR_unified_image_layouts (GENERAL -> GENERAL) ceremonial
    *     RT -> SRV -> RT cancellation:
    *     (a) Write-only Pass 1 + write-only Pass 2 merge into 1 VDM stream!
    *     (b) Pass 2 that may sample RT0 MUST NOT merge (2 VDM streams)! */
   for (unsigned pass2_samples = 0; pass2_samples < 2; ++pass2_samples) {
      reset_cmd(cmd);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, HK_ATT_COLOR_MASK(0, 0xfu), 0,
                     false);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_GENERAL,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_GENERAL,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      run_color_pass(cmd, &rt0_v, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     full_area, NULL, true, HK_ATT_COLOR_MASK(0, 0xfu),
                     pass2_samples ? HK_ATT_COLOR_MASK(0, 0xfu) : 0, false);
      end_cb(cmd);
      CHECK(count_streams(cmd, HK_CS_VDM) == (pass2_samples ? 2u : 1u));
   }

   /* 16. Pre-gfx compute work (e.g. emulated mesh/task shaders when VDM draw
    *     is skipped for attachmentless passes or rasterizer discard) must be
    *     preserved when VDM is either empty (has_draws == false) or NULL. */
   for (unsigned have_vdm = 0; have_vdm < 2; ++have_vdm) {
      reset_cmd(cmd);
      if (have_vdm) {
         struct hk_cs *vdm = hk_cmd_buffer_get_cs(cmd, false);
         CHECK(vdm != NULL);
      }
      struct hk_cs *pre = hk_cmd_buffer_get_cs_general(
         cmd, &cmd->current_cs.pre_gfx, true, HK_SYNC_ALL);
      CHECK(pre != NULL);
      pre->stats.cmds = 1;
      hk_cs_end_hint(cmd, HK_CS_END_RENDER_PASS);
      hk_cmd_finish_render_chunk(cmd, true);
      end_cb(cmd);
      CHECK(count_streams(cmd, HK_CS_CDM) == 1u);
      CHECK(count_streams(cmd, HK_CS_VDM) == 0u);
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
   if (failures) {
      fprintf(stderr, "FAIL hk-intra-perf: %u failures\n", failures);
      return 1;
   }
   puts("PASS hk-intra-perf: unified CB op-list clear folding, meta-init elision & RT->SRV->RT (incl. GENERAL) checks");
   return 0;
}
