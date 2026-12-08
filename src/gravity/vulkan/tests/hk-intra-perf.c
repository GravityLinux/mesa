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
   VkClearColorValue color_clear[HK_MAX_RTS];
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
   if (!store && !partial) {
      memset(&last_bg, 0, sizeof(last_bg));
      last_bg.store = store;
      last_bg.partial = partial;
      last_bg.incomplete = incomplete;
      last_bg.color_count = MIN2(info->colorAttachmentCount, HK_MAX_RTS);
      for (uint32_t i = 0; i < last_bg.color_count; ++i) {
         last_bg.color_load[i] = info->pColorAttachments[i].loadOp;
         last_bg.color_clear[i] = info->pColorAttachments[i].clearValue.color;
      }
      if (info->pDepthAttachment &&
          info->pDepthAttachment->imageView != VK_NULL_HANDLE) {
         last_bg.has_depth = true;
         last_bg.depth_load = info->pDepthAttachment->loadOp;
         last_bg.depth_clear =
            info->pDepthAttachment->clearValue.depthStencil.depth;
      }
      if (info->pStencilAttachment &&
          info->pStencilAttachment->imageView != VK_NULL_HANDLE) {
         last_bg.has_stencil = true;
         last_bg.stencil_load = info->pStencilAttachment->loadOp;
         last_bg.stencil_clear =
            info->pStencilAttachment->clearValue.depthStencil.stencil;
      }
      bg_call_count++;
   }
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
   cmd->merge_pre_cs = NULL;
   cmd->merge_empty = false;
   cmd->merge_suspended = false;
   cmd->merge_feedback = false;
   cmd->merge_reach = 0;
   cmd->merge_event = 0;
   memset(&cmd->merge_key, 0, sizeof(cmd->merge_key));
   memset(&cmd->state.gfx.render, 0, sizeof(cmd->state.gfx.render));
   cmd->vk.dynamic_graphics_state.feedback_loops = 0;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   cmd->vk.record_result = VK_SUCCESS;
   cmd->rendering = false;
   cmd->in_meta = false;
   cmd->sync_fallback = false;
   cmd->sync_scope = 0;
   cmd->end_hint = HK_CS_END_UNKNOWN;
   cmd->merge_move_stage = 0;
   cmd->sync_next_group = 0;
   cmd->render_host_flush_required = false;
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
   bg_call_count = 0;
   memset(&last_bg, 0, sizeof(last_bg));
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
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   cmd->empty_barriers = UTIL_DYNARRAY_INIT;
   cmd->deferred_rt_barriers = UTIL_DYNARRAY_INIT;
   cmd->pending_meta_inits = UTIL_DYNARRAY_INIT;
   cmd->pending_clears = UTIL_DYNARRAY_INIT;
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

      VkClearColorValue cv = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);

      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      CHECK(dispatch_count == 0);

      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_clears.size == 0);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(last_bg.color_clear[0].float32[0] == 0.25f &&
            last_bg.color_clear[0].float32[2] == 0.75f);
      CHECK(cmd->state.gfx.render.color_att[0].clear);
      CHECK(cmd->current_cs.gfx && cmd->current_cs.gfx->cr.process_empty_tiles);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));

      CHECK(dispatch_count == 0);
      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
      CHECK(count_streams(cmd, HK_CS_CDM) == 1);

      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream streams[8];
      unsigned sc = 0;
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      /* The folded VDM pass must still wait on the prior compute stream (CDM 1)
       * across the chained COMPUTE -> TRANSFER -> FRAGMENT barriers. */
      struct hk_cs *vdm = NULL;
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         if (cs->type == HK_CS_VDM)
            vdm = cs;
      }
      CHECK(vdm && streams[vdm->sync_id].wait.engine[HK_SYNC_CDM] == 1);
   }

   /* 2. D3D12 multi-RT clear pattern: 3 separate drawless clear-only render
    *    passes (RT0, RT1, D32S8) all fold into one subsequent LOAD_OP_LOAD
    *    render pass with 0 CDM dispatches and 1 VDM stream total. */
   reset_cmd(cmd);
   {
      VkRenderingAttachmentInfo c0 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.color = {.float32 = {1.0f, 0.0f, 0.0f, 1.0f}}},
      };
      VkRenderingAttachmentInfo c1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt1_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.color = {.float32 = {0.0f, 1.0f, 0.0f, 1.0f}}},
      };
      VkRenderingAttachmentInfo dsa = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&ds_v),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.depthStencil = {0.25f, 0x5au}},
      };

      VkRenderingInfo p0 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &c0,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &p0);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      VkRenderingInfo p1 = p0;
      p1.pColorAttachments = &c1;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &p1);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      VkRenderingInfo p2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .pDepthAttachment = &dsa,
         .pStencilAttachment = &dsa,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &p2);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      CHECK(dispatch_count == 0);
      CHECK(count_streams(cmd, HK_CS_VDM) == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 4);

      VkRenderingAttachmentInfo load_c[2] = {c0, c1};
      load_c[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      load_c[0].clearValue = (VkClearValue){0};
      load_c[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      load_c[1].clearValue = (VkClearValue){0};
      VkRenderingAttachmentInfo load_ds = dsa;
      load_ds.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      load_ds.clearValue = (VkClearValue){0};

      VkRenderingInfo draw_pass = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = load_c,
         .pDepthAttachment = &load_ds,
         .pStencilAttachment = &load_ds,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &draw_pass);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_clears.size == 0);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_CLEAR &&
            last_bg.color_clear[0].float32[0] == 1.0f);
      CHECK(last_bg.color_load[1] == VK_ATTACHMENT_LOAD_OP_CLEAR &&
            last_bg.color_clear[1].float32[1] == 1.0f);
      CHECK(last_bg.depth_load == VK_ATTACHMENT_LOAD_OP_CLEAR &&
            last_bg.depth_clear == 0.25f);
      CHECK(last_bg.stencil_load == VK_ATTACHMENT_LOAD_OP_CLEAR &&
            last_bg.stencil_clear == 0x5au);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));

      CHECK(dispatch_count == 0);
      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
      CHECK(count_streams(cmd, HK_CS_CDM) == 0);
   }

   /* 3. Separate depth & stencil vkCmdClearDepthStencilImage on D32S8 both stay
    *    deferred, and aliased pDepthAttachment == pStencilAttachment folds only
    *    the aspect that has a pending clear. */
   reset_cmd(cmd);
   {
      VkClearDepthStencilValue dsv_z = {.depth = 0.5f, .stencil = 0x11};
      VkClearDepthStencilValue dsv_s = {.depth = 0.9f, .stencil = 0x77};
      VkImageSubresourceRange rng_z = {
         .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
         .levelCount = 1,
         .layerCount = 1,
      };
      VkImageSubresourceRange rng_s = {
         .aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT,
         .levelCount = 1,
         .layerCount = 1,
      };
      hk_CmdClearDepthStencilImage(hk_cmd_buffer_to_handle(cmd),
                                   hk_image_to_handle(&ds),
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dsv_z,
                                   1, &rng_z);
      hk_CmdClearDepthStencilImage(hk_cmd_buffer_to_handle(cmd),
                                   hk_image_to_handle(&ds),
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dsv_s,
                                   1, &rng_s);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 2);

      VkRenderingAttachmentInfo dsa = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&ds_v),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .pDepthAttachment = &dsa,
         .pStencilAttachment = &dsa,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 0);
      CHECK(last_bg.depth_load == VK_ATTACHMENT_LOAD_OP_CLEAR &&
            last_bg.depth_clear == 0.5f);
      CHECK(last_bg.stencil_load == VK_ATTACHMENT_LOAD_OP_CLEAR &&
            last_bg.stencil_clear == 0x77u);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      /* Depth-only clear with aliased pDepthAttachment == pStencilAttachment:
       * depth folds while stencil remains LOAD_OP_LOAD. */
      reset_cmd(cmd);
      hk_CmdClearDepthStencilImage(hk_cmd_buffer_to_handle(cmd),
                                   hk_image_to_handle(&ds),
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dsv_z,
                                   1, &rng_z);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 0);
      CHECK(last_bg.depth_load == VK_ATTACHMENT_LOAD_OP_CLEAR &&
            last_bg.depth_clear == 0.5f);
      CHECK(last_bg.stencil_load == VK_ATTACHMENT_LOAD_OP_LOAD);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
   }

   /* 4a. Compressed UNDEFINED -> ClearColorImage -> TRANSFER_DST->COLOR_ATT ->
    *     LOAD_OP_LOAD + STORE_OP_STORE: 0 CDM dispatches total! */
   reset_cmd(cmd);
   {
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT, 0,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT);
      CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                       struct hk_pending_meta_init) == 1);

      VkClearColorValue cv = {.float32 = {0.1f, 0.2f, 0.3f, 1.0f}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_meta_inits.size == 0);
      CHECK(((struct hk_pending_clear *)cmd->pending_clears.data)
               ->needs_meta_init);

      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      CHECK(dispatch_count == 0);

      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_meta_inits.size == 0);
      CHECK(cmd->pending_clears.size == 0);
   }

   /* 4b. Compressed UNDEFINED -> ClearColorImage -> LOAD_OP_LOAD +
    *     STORE_OP_DONT_CARE: folds into LOAD_OP_CLEAR with 0 pre-render CDM,
    *     restores pending_meta_init with HK_SYNC_FRAGMENT, flushes at EndCB. */
   reset_cmd(cmd);
   {
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT, 0,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT);
      VkClearColorValue cv = {.float32 = {0.5f, 0.5f, 0.5f, 1.0f}};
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

      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 0);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_CLEAR);
      CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                       struct hk_pending_meta_init) == 1);
      CHECK(((struct hk_pending_meta_init *)cmd->pending_meta_inits.data)
               ->src_stages &
            HK_SYNC_FRAGMENT);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      CHECK(dispatch_count == 1);
      CHECK(dispatches[0].fc.a == 0);
   }

   /* 4c. Compressed UNDEFINED(mips 0..1) -> ClearColorImage(mip 0): meta-init
    *     conflict flushes mips 0..1 to 0 BEFORE deferring mip 0 clear so
    *     EndCommandBuffer flushes mip 0 clear AFTER the zero-init. */
   reset_cmd(cmd);
   {
      emit_img_barrier(cmd, &mip2, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT, 0,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT);
      CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                       struct hk_pending_meta_init) == 1);

      VkClearColorValue cv = {.float32 = {1.0f, 0.0f, 0.0f, 1.0f}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&mip2),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      /* Mips 0..1 zero-init flushed ahead of deferring mip 0 clear. */
      CHECK(dispatch_count >= 1);
      CHECK(cmd->pending_meta_inits.size == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      unsigned after_init = dispatch_count;
      CHECK(dispatches[0].fc.a == 0);

      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      CHECK(dispatch_count == after_init + 1);
      CHECK(dispatches[after_init].fc.a != 0);
   }

   /* 4d. Compressed UNDEFINED -> empty Pass 1 (CLEAR+STORE, deferred) ->
    *     Pass 2 (LOAD_OP_DONT_CARE+STORE): cancelling deferred clear restores
    *     pending_meta_init and flushes libagx_fast_clear(0) before Pass 2. */
   reset_cmd(cmd);
   {
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.color = {.float32 = {1.0f, 0.0f, 0.0f, 1.0f}}},
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_meta_inits.size == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      CHECK(((struct hk_pending_clear *)cmd->pending_clears.data)
               ->needs_meta_init);

      ca.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 1);
      CHECK(dispatches[0].fc.a == 0);
      CHECK(cmd->pending_clears.size == 0);
      CHECK(cmd->pending_meta_inits.size == 0);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
   }

   /* 5. Dead-clear elimination: overwritten by LOAD_OP_CLEAR, LOAD_OP_DONT_CARE,
    *    UNDEFINED, second ClearColorImage, or full-screen resolve target. */
   reset_cmd(cmd);
   {
      VkClearColorValue cv1 = {.float32 = {1.0f, 0.0f, 0.0f, 1.0f}};
      VkClearColorValue cv2 = {.float32 = {0.0f, 0.0f, 1.0f, 1.0f}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&res),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv1, 1,
                            &full_color_rng);
      /* Overwritten by second clear */
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&res),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv2, 1,
                            &full_color_rng);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      /* Overwritten by UNDEFINED */
      emit_img_barrier(cmd, &res, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_clears.size == 0);

      /* Overwritten by LOAD_OP_DONT_CARE + STORE */
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&res),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv1, 1,
                            &full_color_rng);
      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&res_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_clears.size == 0);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      /* Overwritten by full-screen resolveImageView */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&res),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv1, 1,
                            &full_color_rng);
      VkRenderingAttachmentInfo ca_res = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
         .resolveImageView = hk_image_view_to_handle(&res_v),
         .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      };
      ri.pColorAttachments = &ca_res;
      VkRenderingInfo folded;
      VkRenderingAttachmentInfo fc[HK_MAX_RTS], fd, fs;
      hk_cmd_prepare_rendering_pending_clears(cmd, &ri, &folded, fc, &fd, &fs,
                                              NULL);
      CHECK(dispatch_count == 0);
      CHECK(cmd->pending_clears.size == 0);
   }

   /* 6a. Partial renderArea MUST flush (not fold), with exact sync ordering
    *     Pass 0 (VDM 1) -> Clear (CDM 1) -> Pass 1 (VDM 2). */
   reset_cmd(cmd);
   {
      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT);
      VkClearColorValue cv = {.float32 = {0.2f, 0.4f, 0.6f, 1.0f}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      CHECK(dispatch_count == 0);

      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

      ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      ri.renderArea = (VkRect2D){{0, 0}, {128, 128}};
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));

      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream streams[16];
      unsigned sc = 0;
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      /* Order: VDM1 -> CDM1 -> VDM2 */
      struct hk_cs *cs_list[4] = {0};
      unsigned ci = 0;
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         if (ci < 4)
            cs_list[ci++] = cs;
      }
      CHECK(ci == 3);
      CHECK(cs_list[0]->type == HK_CS_VDM && cs_list[1]->type == HK_CS_CDM &&
            cs_list[2]->type == HK_CS_VDM);
      CHECK(streams[cs_list[1]->sync_id].wait.engine[HK_SYNC_RENDER] == 1);
      CHECK(streams[cs_list[2]->sync_id].wait.engine[HK_SYNC_CDM] == 1);
   }

   /* 6b-6j. Hazards that MUST flush and NOT fold/cancel: STORE_OP_NONE,
    *        read-only depth, ALIAS_BIT, format mismatch, layer mismatch,
    *        multiview, SUSPENDING, GENERAL+SAMPLED vs GENERAL-no-read,
    *        feedback loop. */
   {
      VkClearColorValue cv = {.float32 = {0.3f, 0.3f, 0.3f, 1.0f}};

      /* 6b: STORE_OP_NONE with LOAD_OP_LOAD and with LOAD_OP_CLEAR */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      ca.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 1);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      /* 6c: Read-only depth layout */
      reset_cmd(cmd);
      VkClearDepthStencilValue dsv = {1.0f, 0};
      VkImageSubresourceRange rng_z = {
         .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
         .levelCount = 1,
         .layerCount = 1,
      };
      hk_CmdClearDepthStencilImage(hk_cmd_buffer_to_handle(cmd),
                                   hk_image_to_handle(&ds),
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dsv,
                                   1, &rng_z);
      VkRenderingAttachmentInfo da_ro = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&ds_v),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri_ro = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .pDepthAttachment = &da_ro,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri_ro);
      CHECK(dispatch_count == 1);
      CHECK(last_bg.depth_load == VK_ATTACHMENT_LOAD_OP_LOAD);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      /* 6d: ALIAS_BIT never defers */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&alias_img),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_clears.size == 0);

      /* 6e: View format mismatch (UNORM cleared, SRGB rendered) */
      reset_cmd(cmd);
      struct hk_image_view srgb_v = rt0_v;
      srgb_v.vk.format = VK_FORMAT_R8G8B8A8_SRGB;
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      ca.imageView = hk_image_view_to_handle(&srgb_v);
      ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      /* 6f: Layer count mismatch (2 layers cleared, 1 rendered) */
      reset_cmd(cmd);
      VkImageSubresourceRange arr_rng = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .levelCount = 1,
         .layerCount = 2,
      };
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&arr),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &arr_rng);
      ca.imageView = hk_image_view_to_handle(&arr_v);
      ri.layerCount = 1;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      /* 6g: Multiview (viewMask != 0) */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&arr),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &arr_rng);
      ri.viewMask = 0x3;
      ri.layerCount = 0;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      /* 6h: SUSPENDING */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      ca.imageView = hk_image_view_to_handle(&rt0_v);
      ri.viewMask = 0;
      ri.layerCount = 1;
      ri.flags = VK_RENDERING_SUSPENDING_BIT;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 1);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      /* 6i: GENERAL with SAMPLED_BIT flushes; GENERAL without read usages folds */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
      ri.flags = 0;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      reset_cmd(cmd);
      struct hk_image rt_noread = rt0;
      struct hk_image_view rt_noread_v = rt0_v;
      rt_noread.vk.usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      rt_noread_v.vk.image = &rt_noread.vk;
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt_noread),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      ca.imageView = hk_image_view_to_handle(&rt_noread_v);
      ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 0);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_CLEAR);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      /* 6j: Feedback loop */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      ca.imageView = hk_image_view_to_handle(&rt0_v);
      ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      cmd->vk.dynamic_graphics_state.feedback_loops = VK_IMAGE_ASPECT_COLOR_BIT;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 1);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
   }

   /* 6k. Transitive barrier flush: ClearColorImage -> TRANSFER->FRAGMENT
    *     (stays deferred) -> FRAGMENT->COMPUTE + SHADER_READ_ONLY (flushes!)
    *     -> compute dispatch waits on CDM clear! */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.float32 = {0.9f, 0.1f, 0.2f, 1.0f}};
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
      CHECK(dispatch_count == 0);

      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_clears.size == 0);

      simulate_compute(cmd);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));

      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream streams[8];
      unsigned sc = 0;
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      /* Compute (in CB2 or later) sees CDM 1 in pending[COMPUTE]. */
      CHECK(st.pending[util_logbase2(HK_SYNC_COMPUTE)].engine[HK_SYNC_CDM] ==
            1);
   }

   /* 6l-6o. Readable flush, host SetEvent2, WriteTimestamp2, EndCB fallback. */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.float32 = {0.4f, 0.5f, 0.6f, 1.0f}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt1), VK_IMAGE_LAYOUT_GENERAL,
                            &cv, 1, &full_color_rng);
      hk_cmd_flush_pending_clears_readable(cmd, HK_SYNC_COMPUTE);
      /* Only rt1 (GENERAL -> allow_read=true) flushes; rt0 stays deferred! */
      CHECK(dispatch_count == 1);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      CHECK(((struct hk_pending_clear *)cmd->pending_clears.data)->image ==
            &rt0);

      /* Host-visible SetEvent2 flushes remaining rt0 clear. */
      struct hk_event ev = {
         .base = {.type = VK_OBJECT_TYPE_EVENT},
         .addr = 0x900000000ull,
         .device_only = false,
      };
      VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&ev),
                      &dep);
      /* 0: rt1 clear, 1: rt0 clear flushed before event, 2: event write */
      CHECK(dispatch_count == 3);
      CHECK(dispatches[1].idx == dispatches[0].idx);
      CHECK(dispatches[1].fc.body == rt0.planes[0].addr);
      CHECK(dispatches[2].idx != dispatches[0].idx);
      CHECK(cmd->pending_clears.size == 0);
   }

   /* 6n: WriteTimestamp2 outside rendering flushes pending clears. */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.float32 = {0.4f, 0.5f, 0.6f, 1.0f}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      struct hk_query_pool qp = {
         .vk = {.base = {.type = VK_OBJECT_TYPE_QUERY_POOL},
                .query_type = VK_QUERY_TYPE_TIMESTAMP,
                .query_count = 2},
      };
      struct agx_bo qp_bo = {.va = &(struct agx_va){.addr = 0x910000000ull}};
      qp.bo = &qp_bo;
      hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                            hk_query_pool_to_handle(&qp), 0);
      CHECK(dispatch_count >= 1);
      CHECK(cmd->pending_clears.size == 0);
   }

   /* 6o: Unconsumed empty-VDM clear flushes cleanly at vkEndCommandBuffer with
    *     FRAGMENT -> FRAGMENT ordering preserved for CB2. */
   reset_cmd(cmd);
   {
      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.color = {.float32 = {0.7f, 0.8f, 0.9f, 1.0f}}},
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);

      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_clears.size == 0);
      CHECK(count_streams(cmd, HK_CS_VDM) == 0);
      CHECK(count_streams(cmd, HK_CS_CDM) == 1);

      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream streams[8];
      unsigned sc = 0;
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      CHECK(st.cross_pending[util_logbase2(HK_SYNC_FRAGMENT)]
               .engine[HK_SYNC_CDM] == 1);
   }

   /* 6p: ClearColorImage on unrelated image keeps cmd->merge_cs open;
    *     ClearColorImage on merge_cs's own image flushes merge_cs first. */
   reset_cmd(cmd);
   {
      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      CHECK(cmd->merge_cs != NULL);

      VkClearColorValue cv = {.float32 = {1.0f, 1.0f, 1.0f, 1.0f}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt1),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      /* Unrelated image: merge_cs stays open! */
      CHECK(cmd->merge_cs != NULL);
      CHECK(dispatch_count == 0);

      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      /* Same image as merge_cs: merge_cs MUST flush first! */
      CHECK(cmd->merge_cs == NULL);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 2);
   }

   /* 6q: Global VkMemoryBarrier2 (non-attachment writes, monotonic WAW with
    *     srcAccessMask != 0 regardless of dstAccessMask, and chained WAW after
    *     a prior availability barrier) flushes stage-matching pending clears
    *     ahead of non-attachment dstStages, while unrelated srcStageMask,
    *     attachment-only dstStageMask (COLOR_ATTACHMENT_OUTPUT), and
    *     execution-only barriers without prior availability stay deferred. */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.float32 = {0.2f, 0.3f, 0.4f, 1.0f}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);

      /* Unrelated srcStageMask (COMPUTE -> COMPUTE) stays deferred. */
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      CHECK(!((struct hk_pending_clear *)cmd->pending_clears.data)
                ->made_available);

      /* Execution-only barrier without prior availability (CLEAR, 0 ->
       * COMPUTE, 0) stays deferred. */
      mb.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
      mb.srcAccessMask = 0;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb.dstAccessMask = 0;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      CHECK(!((struct hk_pending_clear *)cmd->pending_clears.data)
                ->made_available);

      /* Attachment-only dstStageMask (CLEAR, TRANSFER_WRITE ->
       * COLOR_ATTACHMENT_OUTPUT, COLOR_ATTACHMENT_READ) stays deferred and
       * records made_available = true. */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      mb.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
      mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      mb.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      CHECK(((struct hk_pending_clear *)cmd->pending_clears.data)
               ->made_available);

      /* Chained attachment-only barrier stays deferred. */
      mb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      mb.srcAccessMask = 0;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      mb.dstAccessMask = 0;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);

      /* Chained execution-only WAW barrier (COLOR_ATTACHMENT_OUTPUT, 0 ->
       * COMPUTE_SHADER, 0) after prior availability MUST flush! */
      mb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      mb.srcAccessMask = 0;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb.dstAccessMask = 0;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_clears.size == 0);

      simulate_compute(cmd);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream streams[8];
      unsigned sc = 0;
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      CHECK(st.pending[util_logbase2(HK_SYNC_COMPUTE)].engine[HK_SYNC_CDM] == 1);

      /* Monotonicity: TRANSFER_WRITE -> SHADER_SAMPLED_READ to FRAGMENT_SHADER
       * and COMPUTE_SHADER MUST flush (adding a read bit makes a WAW barrier
       * stronger, never weaker). */
      const VkPipelineStageFlags2 non_att_stages[2] = {
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      };
      for (unsigned s = 0; s < ARRAY_SIZE(non_att_stages); ++s) {
         reset_cmd(cmd);
         hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                               hk_image_to_handle(&rt0),
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                               &full_color_rng);
         mb.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
         mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
         mb.dstStageMask = non_att_stages[s];
         mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
         hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
         CHECK(dispatch_count == 1);
         CHECK(cmd->pending_clears.size == 0);
      }

      /* Global SHADER_WRITE memory barrier intersecting dep_stages flushes! */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      mb.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
      mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb.dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_clears.size == 0);

      simulate_compute(cmd);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      hk_sync_init(&st);
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      CHECK(st.pending[util_logbase2(HK_SYNC_COMPUTE)].engine[HK_SYNC_CDM] == 1);

      /* Availability-only WAW memory barrier (TRANSFER_WRITE -> 0, COMPUTE)
       * also flushes ahead of aliased buffer writes. */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      mb.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
      mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb.dstAccessMask = 0;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_clears.size == 0);

      /* Chained WAW after image-barrier availability (ImageBarrier
       * TRANSFER_DST -> COLOR_ATT with TRANSFER_WRITE, then execution-only
       * MemoryBarrier COLOR_ATT -> COMPUTE) also flushes. */
      reset_cmd(cmd);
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
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      CHECK(((struct hk_pending_clear *)cmd->pending_clears.data)
               ->made_available);
      mb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      mb.srcAccessMask = 0;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb.dstAccessMask = 0;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_clears.size == 0);

      /* Empty-VDM clear flushed by global MEMORY_WRITE / XFB_WRITE barrier. */
      reset_cmd(cmd);
      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.color = cv},
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      mb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT;
      mb.dstAccessMask = VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_clears.size == 0);
   }

   /* 6r: allow_read == true pending clears (GENERAL layout) MUST NOT be
    *     cancelled on resolveImageView or LOAD_OP_CLEAR/DONT_CARE attachment;
    *     they flush ahead of the pass so shaders can sample them. */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.float32 = {0.25f, 0.75f, 0.5f, 1.0f}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&res), VK_IMAGE_LAYOUT_GENERAL,
                            &cv, 1, &full_color_rng);
      CHECK(dispatch_count == 0);
      CHECK(((struct hk_pending_clear *)cmd->pending_clears.data)->allow_read);

      /* Use srcAccessMask = 0 so the clear stays deferred into
       * hk_cmd_prepare_rendering_pending_clears() and exercises the
       * allow_read cancel-skip path on resolveImageView. */
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      CHECK(((struct hk_pending_clear *)cmd->pending_clears.data)->allow_read);

      VkRenderingAttachmentInfo ca_res = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
         .resolveImageView = hk_image_view_to_handle(&res_v),
         .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca_res,
      };
      VkRenderingInfo folded;
      VkRenderingAttachmentInfo fc[HK_MAX_RTS], fd, fs;
      hk_cmd_prepare_rendering_pending_clears(cmd, &ri, &folded, fc, &fd, &fs,
                                              NULL);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_clears.size == 0);

      /* Sampleable GENERAL attachment with LOAD_OP_CLEAR also flushes (not cancelled). */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0), VK_IMAGE_LAYOUT_GENERAL,
                            &cv, 1, &full_color_rng);
      VkRenderingAttachmentInfo ca_gen = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      ri.pColorAttachments = &ca_gen;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(dispatch_count == 1);
      CHECK(cmd->pending_clears.size == 0);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream streams[8];
      unsigned sc = 0;
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      struct hk_cs *vdm = NULL;
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         if (cs->type == HK_CS_VDM)
            vdm = cs;
      }
      CHECK(vdm && streams[vdm->sync_id].wait.engine[HK_SYNC_CDM] == 1);
   }

   /* 6s: Host-visible vkCmdResetEvent2 and in-render vkCmdWriteTimestamp2 flush
    *     matching deferred clears cleanly without crashes or reentrancy. */
   {
      VkClearColorValue cv = {.float32 = {0.4f, 0.5f, 0.6f, 1.0f}};

      /* 6s-1: Host-visible ResetEvent2 flushes pending clears before event write. */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      struct hk_event ev = {
         .base = {.type = VK_OBJECT_TYPE_EVENT},
         .addr = 0x900000000ull,
         .device_only = false,
      };
      hk_CmdResetEvent2(hk_cmd_buffer_to_handle(cmd), hk_event_to_handle(&ev),
                        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);
      CHECK(dispatch_count == 2);
      CHECK(dispatches[0].fc.body == rt0.planes[0].addr);
      CHECK(dispatches[1].idx != dispatches[0].idx);
      CHECK(cmd->pending_clears.size == 0);

      /* 6s-2: In-render WriteTimestamp2(ALL_COMMANDS) flushes pending
       *       ClearColorImage(rt1) and splits/continues rendering cleanly. */
      struct hk_query_pool qp = {
         .vk = {.base = {.type = VK_OBJECT_TYPE_QUERY_POOL},
                .query_type = VK_QUERY_TYPE_TIMESTAMP,
                .query_count = 4},
         .handle = 1,
         .query_stride = 8,
      };
      struct agx_bo qp_bo = {.va = &(struct agx_va){.addr = 0x910000000ull}};
      qp.bo = &qp_bo;
      VkRenderingAttachmentInfo ca0 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri0 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca0,
      };

      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt1),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri0);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      simulate_draw(cmd);
      hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            hk_query_pool_to_handle(&qp), 0);
      CHECK(dispatch_count >= 1);
      CHECK(dispatches[0].fc.body == rt1.planes[0].addr);
      CHECK(cmd->pending_clears.size == 0);
      CHECK(cmd->current_cs.gfx == NULL);
      /* Continuation draw after mid-pass timestamp split succeeds cleanly. */
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));

      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream streams[16];
      unsigned sc = 0;
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      struct hk_cs *cs_list[4] = {0};
      unsigned ci = 0;
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         if (ci < 4)
            cs_list[ci++] = cs;
      }
      /* VDM1 -> CDM (rt1 clear + timestamp) -> VDM2 */
      CHECK(ci == 3);
      CHECK(cs_list[0]->type == HK_CS_VDM && cs_list[1]->type == HK_CS_CDM &&
            cs_list[2]->type == HK_CS_VDM);
      CHECK(cs_list[1]->timestamp.end.handle == qp.handle);
      CHECK(streams[cs_list[1]->sync_id].wait.engine[HK_SYNC_RENDER] == 1);
      CHECK(streams[cs_list[2]->sync_id].wait.engine[HK_SYNC_CDM] == 1);

      /* 6s-3: In-render WriteTimestamp2(ALL_TRANSFER) flushes pending
       *       ClearColorImage(rt1) before timestamp CDM stream. */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt1),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri0);
      simulate_draw(cmd);
      hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                            hk_query_pool_to_handle(&qp), 1);
      CHECK(dispatch_count >= 1);
      CHECK(dispatches[0].fc.body == rt1.planes[0].addr);
      CHECK(cmd->pending_clears.size == 0);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      hk_sync_init(&st);
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));

      /* 6s-4: Pure graphics in-render WriteTimestamp2(COLOR_ATTACHMENT_OUTPUT)
       *       keeps unrelated TRANSFER-only rt1 clear deferred, but DOES flush
       *       a deferred empty-VDM clear on rt1 (HK_SYNC_FRAGMENT). */
      reset_cmd(cmd);
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt1),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri0);
      simulate_draw(cmd);
      hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                            hk_query_pool_to_handle(&qp), 2);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      CHECK(dispatch_count == 1);

      reset_cmd(cmd);
      VkRenderingAttachmentInfo ca1 = ca0;
      ca1.imageView = hk_image_view_to_handle(&rt1_v);
      VkRenderingInfo ri1 = ri0;
      ri1.pColorAttachments = &ca1;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri1);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      CHECK(dispatch_count == 0);
      CHECK(util_dynarray_num_elements(&cmd->pending_clears,
                                       struct hk_pending_clear) == 1);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri0);
      simulate_draw(cmd);
      hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                            hk_query_pool_to_handle(&qp), 3);
      CHECK(dispatch_count >= 1);
      CHECK(cmd->pending_clears.size == 0);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      hk_sync_init(&st);
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
   }

   /* 6t: hk_pending_clear_restore_meta_init() normalizes dst_stages =
    *     post_dst ?: HK_SYNC_ALL when restored before any post-clear barrier. */
   reset_cmd(cmd);
   {
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_2_CLEAR_BIT, 0,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT);
      VkClearColorValue cv = {.float32 = {0.5f, 0.5f, 0.5f, 1.0f}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt0),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      CHECK(cmd->pending_meta_inits.size == 0);
      CHECK(((struct hk_pending_clear *)cmd->pending_clears.data)->post_dst ==
            0);

      /* Fold directly into LOAD_OP_LOAD + STORE_OP_DONT_CARE with no
       * intervening post-clear barrier -> restored meta init must have
       * dst_stages == HK_SYNC_ALL, not 0. */
      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(util_dynarray_num_elements(&cmd->pending_meta_inits,
                                       struct hk_pending_meta_init) == 1);
      CHECK(((struct hk_pending_meta_init *)cmd->pending_meta_inits.data)
               ->dst_stages == HK_SYNC_ALL);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
   }

   /* 7. Ceremonial RT -> SRV -> RT barrier deferral:
    *    Pass 1 (RT0) -> RT0: COLOR_ATT -> SRV (FRAG|COMPUTE) ->
    *    RT0: SRV -> COLOR_ATT -> Pass 2 (RT0, LOAD) merges into 1 VDM stream
    *    while preserving both prior producer waits and trailing COMPUTE waits. */
   reset_cmd(cmd);
   {
      simulate_compute(cmd);
      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      CHECK(cmd->merge_cs != NULL);

      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs != NULL);
      CHECK(util_dynarray_num_elements(&cmd->deferred_rt_barriers,
                                       struct hk_deferred_rt_barrier) == 1);

      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      CHECK(cmd->merge_cs != NULL);
      CHECK(cmd->deferred_rt_barriers.size == 0);
      CHECK(cmd->merge_cs->merge_hoisted);
      CHECK((cmd->merge_cs->merge_hoisted_dst &
             (HK_SYNC_FRAGMENT | HK_SYNC_COMPUTE)) ==
            (HK_SYNC_FRAGMENT | HK_SYNC_COMPUTE));

      ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      /* Trailing compute dispatch with NO extra barrier still waits on the
       * merged VDM via merge_hoisted_dst, and the merged VDM waits on the
       * prior compute dispatch via hoisted B2 (COMPUTE -> COLOR_ATT). */
      simulate_compute(cmd);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));

      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
      CHECK(count_streams(cmd, HK_CS_CDM) == 2);
      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream streams[8];
      unsigned sc = 0;
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      struct hk_cs *cs_list[4] = {0};
      unsigned ci = 0;
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         if (ci < 4)
            cs_list[ci++] = cs;
      }
      CHECK(ci == 3);
      CHECK(cs_list[0]->type == HK_CS_CDM && cs_list[1]->type == HK_CS_VDM &&
            cs_list[2]->type == HK_CS_CDM);
      CHECK(streams[cs_list[1]->sync_id].wait.engine[HK_SYNC_CDM] == 1);
      CHECK(streams[cs_list[2]->sync_id].wait.engine[HK_SYNC_RENDER] == 1);
   }

   /* 8. Multi-RT + depth/stencil batch + mixed unrelated image barrier in one
    *    vkCmdPipelineBarrier2 cancels cleanly and merges Pass 1 + Pass 2. */
   reset_cmd(cmd);
   {
      VkRenderingAttachmentInfo ca[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&rt0_v),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&rt1_v),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      VkRenderingAttachmentInfo dsa = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&ds_v),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = ca,
         .pDepthAttachment = &dsa,
         .pStencilAttachment = &dsa,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      CHECK(cmd->merge_cs != NULL);

      VkImageMemoryBarrier2 b1[4] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&rt0),
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&rt1),
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&ds),
            .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT |
                                    VK_IMAGE_ASPECT_STENCIL_BIT,
                                 0, 1, 0, 1},
         },
         /* Unrelated hoistable texture barrier in the same VkDependencyInfo */
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&res),
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         },
      };
      VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 4,
         .pImageMemoryBarriers = b1,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep1);
      CHECK(cmd->merge_cs != NULL);
      CHECK(util_dynarray_num_elements(&cmd->deferred_rt_barriers,
                                       struct hk_deferred_rt_barrier) == 3);

      VkImageMemoryBarrier2 b2[3] = {b1[0], b1[1], b1[2]};
      for (unsigned i = 0; i < 3; ++i) {
         VkImageLayout tmp = b2[i].oldLayout;
         b2[i].oldLayout = b2[i].newLayout;
         b2[i].newLayout = tmp;
         b2[i].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
         b2[i].srcAccessMask = 0;
         b2[i].dstStageMask = i == 2
                                 ? VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                                 : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
         b2[i].dstAccessMask =
            i == 2 ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                   : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
      }
      VkDependencyInfo dep2 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 3,
         .pImageMemoryBarriers = b2,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep2);
      CHECK(cmd->merge_cs != NULL);
      CHECK(cmd->deferred_rt_barriers.size == 0);

      ca[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      ca[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      dsa.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
   }

   /* 9. Bindless hazard: uncancelled RT -> SRV MUST flush merge_cs and replay
    *    B1 BEFORE Pass 2 even when Pass 2 renders to a completely different RT
    *    (and also on partial cancel of a 2-RT batch). */
   reset_cmd(cmd);
   {
      VkRenderingAttachmentInfo ca0 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingAttachmentInfo ca1 = ca0;
      ca1.imageView = hk_image_view_to_handle(&rt1_v);
      VkRenderingInfo ri0 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca0,
      };
      VkRenderingInfo ri1 = ri0;
      ri1.pColorAttachments = &ca1;

      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri0);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs != NULL);
      CHECK(cmd->deferred_rt_barriers.size > 0);

      /* Pass 2 on RT1 (bindless shader may sample RT0!) MUST flush & replay B1. */
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri1);
      CHECK(cmd->deferred_rt_barriers.size == 0);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));

      CHECK(count_streams(cmd, HK_CS_VDM) == 2);
      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream streams[8];
      unsigned sc = 0;
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      struct hk_cs *vdm2 = NULL;
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         if (cs->type == HK_CS_VDM)
            vdm2 = cs;
      }
      CHECK(vdm2 && streams[vdm2->sync_id].wait.engine[HK_SYNC_RENDER] == 1);

      /* Partial cancel: B1 defers [rt0, rt1], B2 cancels only rt0 -> Pass 2
       * MUST flush because rt1 is still in SRV layout. */
      reset_cmd(cmd);
      VkRenderingAttachmentInfo ca01[2] = {ca0, ca1};
      VkRenderingInfo ri01 = ri0;
      ri01.colorAttachmentCount = 2;
      ri01.pColorAttachments = ca01;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri01);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      emit_img_barrier(cmd, &rt1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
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
      CHECK(util_dynarray_num_elements(&cmd->deferred_rt_barriers,
                                       struct hk_deferred_rt_barrier) == 1);
      ca01[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      ca01[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri01);
      CHECK(cmd->deferred_rt_barriers.size == 0);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      CHECK(count_streams(cmd, HK_CS_VDM) == 2);
   }

   /* 10. Intervening GPU/sync commands flush uncancelled deferred RT -> SRV:
    *     FillBuffer (no merge_pre_cs bypass), ClearColorImage, device_only
    *     SetEvent2/ResetEvent2/WaitEvents2, WriteTimestamp2, MemoryBarrier2,
    *     and vkEndCommandBuffer. */
   {
      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      struct hk_event dev_ev = {
         .base = {.type = VK_OBJECT_TYPE_EVENT},
         .device_only = true,
      };
      VkDependencyInfo empty_dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};

#define SETUP_DEFERRED_RT()                                                    \
   do {                                                                        \
      reset_cmd(cmd);                                                          \
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);                 \
      simulate_draw(cmd);                                                      \
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);              \
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,    \
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,               \
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,        \
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,                 \
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,                 \
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);                   \
      CHECK(cmd->merge_cs != NULL && cmd->deferred_rt_barriers.size > 0);      \
   } while (0)

      /* 10a: ClearColorImage on unrelated image flushes deferred RT barrier */
      SETUP_DEFERRED_RT();
      VkClearColorValue cv = {.float32 = {0.5f, 0.5f, 0.5f, 1.0f}};
      hk_CmdClearColorImage(hk_cmd_buffer_to_handle(cmd),
                            hk_image_to_handle(&rt1),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                            &full_color_rng);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      /* 10b: device_only SetEvent2, ResetEvent2, WaitEvents2 all flush */
      SETUP_DEFERRED_RT();
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(cmd),
                      hk_event_to_handle(&dev_ev), &empty_dep);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      SETUP_DEFERRED_RT();
      hk_CmdResetEvent2(hk_cmd_buffer_to_handle(cmd),
                        hk_event_to_handle(&dev_ev),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      SETUP_DEFERRED_RT();
      VkEvent ev_h = hk_event_to_handle(&dev_ev);
      hk_CmdWaitEvents2(hk_cmd_buffer_to_handle(cmd), 1, &ev_h, &empty_dep);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      /* 10c: WriteTimestamp2 flushes */
      SETUP_DEFERRED_RT();
      struct hk_query_pool qp = {
         .vk = {.base = {.type = VK_OBJECT_TYPE_QUERY_POOL},
                .query_type = VK_QUERY_TYPE_TIMESTAMP,
                .query_count = 2},
      };
      struct agx_bo qp_bo = {.va = &(struct agx_va){.addr = 0x910000000ull}};
      qp.bo = &qp_bo;
      hk_CmdWriteTimestamp2(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            hk_query_pool_to_handle(&qp), 0);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      /* 10d: VkMemoryBarrier2 flushes */
      SETUP_DEFERRED_RT();
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      };
      VkDependencyInfo mdep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &mdep);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      /* 10e: vkEndCommandBuffer flushes & replays B1 for CB2 */
      SETUP_DEFERRED_RT();
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);
      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream streams[8];
      unsigned sc = 0;
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      CHECK(st.cross_pending[util_logbase2(HK_SYNC_COMPUTE)]
               .engine[HK_SYNC_RENDER] == 1);

#undef SETUP_DEFERRED_RT
   }

   /* 11. Ineligible transitions MUST NOT defer / MUST flush:
    *     GENERAL -> GENERAL, ALIAS_BIT, merge_writes, merge_feedback,
    *     partial subresource B2, HOST_BIT, QFOT, INPUT_ATTACHMENT_READ,
    *     ds_read_only, non-attachment srcAccess, write dstAccess. */
   {
      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };

      /* 11a: GENERAL -> GENERAL never defers */
      reset_cmd(cmd);
      ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_GENERAL,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);
      ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

      /* 11b: ALIAS_BIT never defers */
      reset_cmd(cmd);
      ca.imageView = hk_image_view_to_handle(&alias_v);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &alias_img,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);
      ca.imageView = hk_image_view_to_handle(&rt0_v);

      /* 11c: merge_writes == true never defers */
      reset_cmd(cmd);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      cmd->current_cs.gfx->merge_writes = true;
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      /* 11d: merge_feedback == true never defers */
      reset_cmd(cmd);
      cmd->vk.dynamic_graphics_state.feedback_loops = VK_IMAGE_ASPECT_COLOR_BIT;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      /* 11e: Partial subresource mismatch on B2 MUST flush */
      reset_cmd(cmd);
      ca.imageView = hk_image_view_to_handle(&mip2_v);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      /* B1 transitions mips 0..1 */
      emit_img_barrier(cmd, &mip2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs != NULL && cmd->deferred_rt_barriers.size > 0);
      /* B2 transitions ONLY mip 0 (does not match mips 0..1!) -> MUST flush! */
      VkImageMemoryBarrier2 b_mip0 = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&mip2),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      VkDependencyInfo dep_mip0 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_mip0,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep_mip0);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);
      ca.imageView = hk_image_view_to_handle(&rt0_v);

      /* 11f: HOST_BIT never defers */
      reset_cmd(cmd);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_HOST_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                          VK_ACCESS_2_HOST_READ_BIT);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      /* 11g: QFOT never defers */
      reset_cmd(cmd);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      VkImageMemoryBarrier2 b_qfot = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = 0,
         .dstQueueFamilyIndex = 1,
         .image = hk_image_to_handle(&rt0),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      VkDependencyInfo dep_qfot = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_qfot,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep_qfot);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      /* 11h: INPUT_ATTACHMENT_READ_BIT never defers */
      reset_cmd(cmd);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      /* 11i: Write dstAccessMask on B1 never defers */
      reset_cmd(cmd);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      /* 11j: Non-attachment srcStageMask/srcAccessMask on B1 never defers */
      reset_cmd(cmd);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      reset_cmd(cmd);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);

      /* 11k: Write srcAccessMask or non-attachment dstAccessMask on B2 flushes */
      reset_cmd(cmd);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs != NULL && cmd->deferred_rt_barriers.size > 0);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);
   }

   /* 12. Combined Package C-Intra: ClearColorImage -> folded Pass 1 ->
    *     ceremonial RT -> SRV -> RT -> merged Pass 2 yields 0 CDM dispatches
    *     and 1 VDM stream total! */
   reset_cmd(cmd);
   {
      VkClearColorValue cv = {.float32 = {0.125f, 0.25f, 0.375f, 1.0f}};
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

      VkRenderingAttachmentInfo ca = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rt0_v),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &ca,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      CHECK(last_bg.color_load[0] == VK_ATTACHMENT_LOAD_OP_CLEAR);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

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
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));

      CHECK(dispatch_count == 0);
      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
      CHECK(count_streams(cmd, HK_CS_CDM) == 0);
   }

   /* 13. Simultaneous cancel + defer triggering util_dynarray realloc() on
    *     cmd->deferred_rt_barriers MUST reload the data pointer (no UAF) and
    *     preserve the cancelled entry's stage/group metadata. */
   reset_cmd(cmd);
   {
      util_dynarray_fini(&cmd->deferred_rt_barriers);
      cmd->deferred_rt_barriers = UTIL_DYNARRAY_INIT;

      struct agx_bo rt_bos[HK_MAX_RTS] = {0};
      struct hk_image rts[HK_MAX_RTS];
      struct hk_image_view rtvs[HK_MAX_RTS];
      VkRenderingAttachmentInfo cas[HK_MAX_RTS] = {0};
      for (unsigned i = 0; i < HK_MAX_RTS; ++i) {
         rt_bos[i].size = 64 * 1024 * 1024;
         init_test_image(&rts[i], &rtvs[i], VK_FORMAT_R8G8B8A8_UNORM, 256, 256,
                         1, 1, true, 0xa00000000ull + (uint64_t)i * 0x10000000ull,
                         &rt_bos[i]);
         cas[i] = (VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&rtvs[i]),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
      }
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = HK_MAX_RTS,
         .pColorAttachments = cas,
      };
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      CHECK(cmd->merge_cs != NULL);

      /* Defer rt[0] (allocates initial small dynarray capacity). */
      emit_img_barrier(cmd, &rts[0], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs != NULL);
      CHECK(util_dynarray_num_elements(&cmd->deferred_rt_barriers,
                                       struct hk_deferred_rt_barrier) == 1);
      const unsigned cap_before = cmd->deferred_rt_barriers.capacity;

      /* One VkDependencyInfo cancels rt[0] AND defers rt[1..7], forcing
       * util_dynarray_ensure_cap() to realloc() before the cancel loop! */
      VkImageMemoryBarrier2 batch[HK_MAX_RTS] = {0};
      batch[0] = (VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&rts[0]),
         .subresourceRange = full_color_rng,
      };
      for (unsigned i = 1; i < HK_MAX_RTS; ++i) {
         batch[i] = (VkImageMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&rts[i]),
            .subresourceRange = full_color_rng,
         };
      }
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = HK_MAX_RTS,
         .pImageMemoryBarriers = batch,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep);
      CHECK(cmd->merge_cs != NULL);
      CHECK(cmd->deferred_rt_barriers.capacity > cap_before);
      CHECK(util_dynarray_num_elements(&cmd->deferred_rt_barriers,
                                       struct hk_deferred_rt_barrier) ==
            HK_MAX_RTS - 1);
      CHECK((cmd->merge_cs->merge_hoisted_dst & HK_SYNC_COMPUTE) != 0);

      /* Cancel rt[1..7] and verify Pass 2 still merges cleanly. */
      VkImageMemoryBarrier2 cancel_rest[HK_MAX_RTS - 1] = {0};
      for (unsigned i = 1; i < HK_MAX_RTS; ++i) {
         cancel_rest[i - 1] = (VkImageMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .srcAccessMask = 0,
            .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&rts[i]),
            .subresourceRange = full_color_rng,
         };
         cas[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      }
      cas[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      VkDependencyInfo dep_cancel = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = HK_MAX_RTS - 1,
         .pImageMemoryBarriers = cancel_rest,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep_cancel);
      CHECK(cmd->merge_cs != NULL && cmd->deferred_rt_barriers.size == 0);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      CHECK(count_streams(cmd, HK_CS_VDM) == 1);
   }

   /* 14. Transitive execution-dependency chains across deferred RT barriers
    *     MUST NOT be broken by hoisting KEEP barriers ahead of uncancelled
    *     deferred entries (pure-KEEP, mixed DEFER+KEEP, or CANCEL+KEEP
    *     chaining through COMPUTE / DRAW_INDIRECT), and mixed Call 1 KEEP +
    *     DEFER must use distinct barrier groups. */
   {
      VkRenderingAttachmentInfo ca[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&rt0_v),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&rt1_v),
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = ca,
      };

      /* 14a: Pure-KEEP Call 2 (COMPUTE -> COPY) after deferred B1
       *      (COLOR_ATT -> COMPUTE) MUST flush merge_cs and replay B1 first so
       *      subsequent TRANSFER work waits on V1. */
      reset_cmd(cmd);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs != NULL && cmd->deferred_rt_barriers.size > 0);
      emit_img_barrier(cmd, &res, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, 0, 0);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);
      simulate_transfer(cmd);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));

      struct hk_sync_state st;
      hk_sync_init(&st);
      struct hk_sync_stream streams[8];
      unsigned sc = 0;
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      struct hk_cs *cdm = NULL;
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         if (cs->type == HK_CS_CDM)
            cdm = cs;
      }
      CHECK(cdm && streams[cdm->sync_id].wait.engine[HK_SYNC_RENDER] == 1);

      /* 14b: Mixed Call 2 (DEFER rt1 + KEEP res: COMPUTE -> COPY) while B1
       *      (rt0: COLOR_ATT -> COMPUTE) stays uncancelled MUST flush! */
      reset_cmd(cmd);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK(cmd->merge_cs != NULL && cmd->deferred_rt_barriers.size > 0);
      VkImageMemoryBarrier2 mixed2[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&rt1),
            .subresourceRange = full_color_rng,
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = 0,
            .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
            .dstAccessMask = 0,
            .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&res),
            .subresourceRange = full_color_rng,
         },
      };
      VkDependencyInfo dep_mixed2 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 2,
         .pImageMemoryBarriers = mixed2,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep_mixed2);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);
      simulate_transfer(cmd);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      hk_sync_init(&st);
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      cdm = NULL;
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         if (cs->type == HK_CS_CDM)
            cdm = cs;
      }
      CHECK(cdm && streams[cdm->sync_id].wait.engine[HK_SYNC_RENDER] == 1);

      /* 14c: Mixed Call 2 cancelling B1 (COLOR_ATT -> DRAW_INDIRECT) alongside
       *      KEEP res (COMPUTE -> COPY) MUST flush (DRAW_INDIRECT chains into
       *      COMPUTE for dispatch indirect). */
      reset_cmd(cmd);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      emit_img_barrier(cmd, &rt0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, 0);
      CHECK(cmd->merge_cs != NULL && cmd->deferred_rt_barriers.size > 0);
      mixed2[0] = (VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&rt0),
         .subresourceRange = full_color_rng,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep_mixed2);
      CHECK(cmd->merge_cs == NULL && cmd->deferred_rt_barriers.size == 0);
      simulate_transfer(cmd);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));
      hk_sync_init(&st);
      CHECK(resolve_cmd_sync(cmd, &st, streams, ARRAY_SIZE(streams), &sc));
      cdm = NULL;
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         if (cs->type == HK_CS_CDM)
            cdm = cs;
      }
      CHECK(cdm && streams[cdm->sync_id].wait.engine[HK_SYNC_RENDER] == 1);

      /* 14d: Mixed Call 1 (DEFER rt0 + KEEP res: COPY -> FRAG) assigns
       *      distinct non-zero barrier_group IDs to hoisted KEEP and replayed
       *      DEFER entries. */
      reset_cmd(cmd);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ri);
      simulate_draw(cmd);
      hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
      VkImageMemoryBarrier2 mixed1[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&rt0),
            .subresourceRange = full_color_rng,
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&res),
            .subresourceRange = full_color_rng,
         },
      };
      VkDependencyInfo dep_mixed1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 2,
         .pImageMemoryBarriers = mixed1,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd), &dep_mixed1);
      CHECK(cmd->merge_cs != NULL);
      CHECK(util_dynarray_num_elements(&cmd->deferred_rt_barriers,
                                       struct hk_deferred_rt_barrier) == 1);
      hk_EndCommandBuffer(hk_cmd_buffer_to_handle(cmd));

      uint32_t keep_grp = 0, defer_grp = 0;
      util_dynarray_foreach(&cmd->sync_events, struct hk_sync_event, ev) {
         if (ev->stream == HK_SYNC_NONE && ev->src == HK_SYNC_TRANSFER &&
             ev->dst == HK_SYNC_FRAGMENT)
            keep_grp = ev->barrier_group;
         if (ev->stream == HK_SYNC_NONE && ev->dst == HK_SYNC_COMPUTE)
            defer_grp = ev->barrier_group;
      }
      CHECK(keep_grp != 0 && defer_grp != 0 && keep_grp != defer_grp);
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
