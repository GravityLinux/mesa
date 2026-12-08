/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include "agx_abi.h"
#include "agx_bo.h"
#include "agx_compile.h"
#include "agx_device.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "gravity/lib/agx_apple9.h"
#include "agx_tilebuffer.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_apple9_polygon_points.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_feedback.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_private.h"
#include "hk_shader.h"

#include "gravity/lib/agx_hw.h"
#include "gravity/libcl/libagx.h"
#include "gravity/libcl/mesh.h"
#include "gravity/libcl/query.h"
#include "gravity/libcl/tessellator.h"
#include "poly/geometry.h"
#include "util/u_debug.h"
#include "util/blend.h"
#include "util/format/format_utils.h"
#include "util/format/u_formats.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "compiler/shader_enums.h"
#include "vulkan/vulkan_core.h"
#include "layout.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_intrinsics.h"
#include "nir_lower_blend.h"
#include "nir_xfb_info.h"
#include "shader_enums.h"
#include "vk_blend.h"
#include "vk_enum_to_str.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_pipeline.h"
#include "vk_render_pass.h"
#include "vk_shader.h"
#include "vk_standard_sample_locations.h"
#include "vk_util.h"

#include "hk_cmd_draw_priv.h"

static void
hk_cmd_buffer_dirty_render_pass(struct hk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   /* These depend on color attachment count */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_ENABLES);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_WRITE_MASKS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED);

   /* These depend on the depth/stencil format */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS);

   /* This may depend on render targets for ESO */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);

   /* This may depend on render targets */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP);
}

void
hk_cmd_buffer_begin_graphics(struct hk_cmd_buffer *cmd,
                             UNUSED const VkCommandBufferBeginInfo *pBeginInfo)
{
   assert(cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   hk_cmd_buffer_dirty_all(cmd);

   /* If multiview is disabled, always read 0. If multiview is enabled,
    * hk_set_view_index will dirty the root each draw.
    */
   cmd->state.gfx.descriptors.root.draw.view_index = 0;
   cmd->state.gfx.descriptors.root_dirty = true;
}

static void
hk_attachment_init(struct hk_attachment *att,
                   const VkRenderingAttachmentInfo *info)
{
   if (info == NULL || info->imageView == VK_NULL_HANDLE) {
      *att = (struct hk_attachment){
         .iview = NULL,
      };
      return;
   }

   VK_FROM_HANDLE(hk_image_view, iview, info->imageView);
   const VkAttachmentFeedbackLoopInfoEXT *loop =
      vk_find_struct_const(info->pNext, ATTACHMENT_FEEDBACK_LOOP_INFO_EXT);
   *att = (struct hk_attachment){
      .vk_format = iview->vk.format,
      .iview = iview,
      .image_layout = info->imageLayout,
      .load_op = info->loadOp,
      .store_op = info->storeOp,
      .feedback_loop_enable = loop && loop->feedbackLoopEnable,
   };

   if (info->resolveMode != VK_RESOLVE_MODE_NONE) {
      VK_FROM_HANDLE(hk_image_view, res_iview, info->resolveImageView);
      att->resolve_mode = info->resolveMode;
      att->resolve_iview = res_iview;
   }

   const VkRenderingAttachmentFlagsInfoKHR *flags =
      vk_find_struct_const(info->pNext, RENDERING_ATTACHMENT_FLAGS_INFO_KHR);
   if (flags)
      att->flags = flags->flags;
}

VKAPI_ATTR void VKAPI_CALL
hk_GetRenderingAreaGranularityKHR(
   VkDevice device, const VkRenderingAreaInfoKHR *pRenderingAreaInfo,
   VkExtent2D *pGranularity)
{
   /* 32x32 matches ISP tiles, color utiles, ZLS tiles, and compression blocks. */
   *pGranularity = (VkExtent2D){.width = 32, .height = 32};
}

bool
hk_render_area_unaligned(const struct hk_rendering_state *render)
{
   const uint32_t align = 32;
   if (render->area.offset.x < 0 || render->area.offset.y < 0)
      return true;
   const uint32_t x = (uint32_t)render->area.offset.x;
   const uint32_t y = (uint32_t)render->area.offset.y;
   const uint32_t end_x = x + render->area.extent.width;
   const uint32_t end_y = y + render->area.extent.height;
   return (x % align) != 0 || (y % align) != 0 ||
          (end_x < render->cr.width && (end_x % align) != 0) ||
          (end_y < render->cr.height && (end_y % align) != 0);
}

static bool
is_attachment_stored(const VkRenderingAttachmentInfo *att)
{
   /* When resolving, we store the intermediate multisampled image as the
    * resolve is a separate control stream. This could be optimized.
    */
   return att->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
          att->resolveMode != VK_RESOLVE_MODE_NONE;
}

static struct hk_bg_eot
hk_build_bg_eot(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                bool store, bool partial_render, bool incomplete_render_area)
{
   return hk_apple9_build_bg_eot(cmd, info, store, partial_render,
                                 incomplete_render_area);
}

static void
hk_merge_render_iview(struct hk_rendering_state *render,
                      struct hk_image_view *iview, bool zls)
{
   if (iview) {
      unsigned samples = iview->vk.image->samples;
      /* TODO: is this right for ycbcr? */
      unsigned level = iview->vk.base_mip_level;
      unsigned width = u_minify(iview->vk.image->extent.width, level);
      unsigned height = u_minify(iview->vk.image->extent.height, level);

      assert(render->tilebuffer.nr_samples == 0 ||
             render->tilebuffer.nr_samples == samples);
      render->tilebuffer.nr_samples = samples;

      /* TODO: Is this merging logic sound? Not sure how this is supposed to
       * work conceptually.
       */
      render->cr.width = MAX2(render->cr.width, width);
      render->cr.height = MAX2(render->cr.height, height);

      if (zls) {
         render->cr.zls_width = width;
         render->cr.zls_height = height;
      }
   }
}

/* A continued control stream loads what the previous one stored. Only the
 * last control stream of a render pass may drop stores, and only Apple9
 * honours that: its firmware preserves depth/stencil across partial renders
 * independently of these stores.
 */
static void
hk_pack_zls_control(struct agx_zls_control_packed *packed,
                    struct ail_layout *z_layout, struct ail_layout *s_layout,
                    const VkRenderingAttachmentInfo *z,
                    const VkRenderingAttachmentInfo *s,
                    bool incomplete_render_area, bool partial_render, bool last,
                    const bool *chain_load, uint8_t no_store_ds_mask)
{
   struct agx_zls zls = {0};

   if (z) {
      zls.z_store = z->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
                    z->resolveMode != VK_RESOLVE_MODE_NONE || !last;
      if ((no_store_ds_mask & BITFIELD_BIT(0)) ||
          (z->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
           z->resolveMode == VK_RESOLVE_MODE_NONE &&
           z->imageLayout != VK_IMAGE_LAYOUT_UNDEFINED &&
           vk_image_layout_is_read_only(z->imageLayout,
                                        VK_IMAGE_ASPECT_DEPTH_BIT)))
         zls.z_store = false;

      zls.z_load = z->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || partial_render ||
                   incomplete_render_area;
   }

   if (s) {
      zls.s_store = s->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
                    s->resolveMode != VK_RESOLVE_MODE_NONE || !last;
      if ((no_store_ds_mask & BITFIELD_BIT(1)) ||
          (s->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
           s->resolveMode == VK_RESOLVE_MODE_NONE &&
           s->imageLayout != VK_IMAGE_LAYOUT_UNDEFINED &&
           vk_image_layout_is_read_only(s->imageLayout,
                                        VK_IMAGE_ASPECT_STENCIL_BIT)))
         zls.s_store = false;

      zls.s_load = s->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || partial_render ||
                   incomplete_render_area;
   }

   /* A merged or suspend/resume chain loads as its first render pass did. */
   if (chain_load && !partial_render) {
      zls.z_load = z && chain_load[0];
      zls.s_load = s && chain_load[1];
   }

   agx_pack_zls_control(packed, z_layout, s_layout, &zls);
}

/* Raw depth/stencil planes keep their compressed layout and metadata, which
 * marks every tile uncompressed, but ZLS must neither decode nor re-encode
 * them while the render may sample them.
 */
static void
hk_zls_control_make_raw(struct agx_zls_control_packed *packed,
                        uint8_t raw_ds_mask)
{
   uint64_t val, mask = 0;
   if (raw_ds_mask & BITFIELD_BIT(0))
      mask |= AGX_ZLS_CONTROL_Z_COMPRESS_MASK;
   if (raw_ds_mask & BITFIELD_BIT(1))
      mask |= AGX_ZLS_CONTROL_S_COMPRESS_MASK;
   memcpy(&val, packed, sizeof(val));
   val &= ~mask;
   memcpy(packed, &val, sizeof(val));
}

/* Render-pass merging: continue the hardware render of a render pass in the
 * next render pass when nothing but attachment barriers separates them and
 * both use the same colour attachments. The render covers the whole
 * attachment whatever the render area, and tiles keep their contents between
 * the passes, which satisfies the second pass's load. Depth/stencil views and
 * render areas must also match. As with suspend/resume, keep the first pass's
 * ZLS loads and the final pass's stores.
 */
/* Whether the render pass's draws may read this attachment other than as an
 * attachment (render->feedback). A written attachment may be read so only
 * when feedback loop is enabled for it: the feedback loop layout, or
 * VkAttachmentFeedbackLoopInfoEXT under unified image layouts (as RADV
 * reads it). An attachment nothing has written yet, with LOAD_OP_NONE, may
 * also be sampled in GENERAL. GENERAL alone is not a feedback loop, so
 * renders in GENERAL keep barrier hoisting.
 */
/* Whether an attachment's image layout allows sampling that aspect as a
 * texture during the render pass. Attachment-only optimal layouts cannot be
 * sampled even when dynamic/pipeline feedback loop state is enabled for the
 * aspect (e.g. an unrelated MRT alongside a feedback target).
 */
static bool
hk_layout_allows_sampling(VkImageLayout layout, VkImageAspectFlagBits aspect)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_GENERAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT:
   case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR:
   case VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ:
      return true;
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
      return aspect == VK_IMAGE_ASPECT_DEPTH_BIT ||
             aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
      return aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
   case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
      return aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   default:
      return false;
   }
}

static bool
hk_attachment_is_clear(const VkRenderingInfo *info,
                       const VkRenderingAttachmentInfo *att)
{
   return !(info->flags & VK_RENDERING_RESUMING_BIT) &&
          att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
}

static bool
hk_attachment_is_read_only_layout(const VkRenderingInfo *info,
                                  const VkRenderingAttachmentInfo *att,
                                  VkImageAspectFlagBits aspect)
{
   return att && att->imageView &&
          !hk_attachment_is_clear(info, att) &&
          att->resolveMode == VK_RESOLVE_MODE_NONE &&
          att->imageLayout != VK_IMAGE_LAYOUT_UNDEFINED &&
          vk_image_layout_is_read_only(att->imageLayout, aspect);
}

static bool
hk_attachment_is_deferred_store_none(const VkRenderingInfo *info,
                                     const VkRenderingAttachmentInfo *att)
{
   /* Secondary command buffers replay into the primary command buffer via
    * vk_cmd_enqueue, so their draws and CmdClearAttachments promote deferred
    * attachments on demand just like primary draws. On SUSPENDING passes
    * Vulkan ignores storeOp (the final resuming pass decides whether it is
    * STORE_OP_NONE), so defer non-cleared attachments until actually written;
    * if unwritten, leaving memory untouched preserves the prior contents for
    * the resuming pass without emitting compressed suspend/partial stores.
    */
   return att && att->imageView &&
          !hk_attachment_is_clear(info, att) &&
          att->resolveMode == VK_RESOLVE_MODE_NONE &&
          (att->storeOp == VK_ATTACHMENT_STORE_OP_NONE ||
           (info->flags & VK_RENDERING_SUSPENDING_BIT));
}

static bool
hk_attachment_may_be_sampled(const VkRenderingAttachmentInfo *att)
{
   if (!att || !att->imageView)
      return false;
   if (att->imageLayout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT)
      return true;
   const VkAttachmentFeedbackLoopInfoEXT *loop =
      vk_find_struct_const(att->pNext, ATTACHMENT_FEEDBACK_LOOP_INFO_EXT);
   if (loop && loop->feedbackLoopEnable)
      return true;
   return att->imageLayout == VK_IMAGE_LAYOUT_GENERAL &&
          att->loadOp == VK_ATTACHMENT_LOAD_OP_NONE;
}

static bool
hk_attachment_is_compressed_feedback(const struct agx_device *dev,
                                     const VkRenderingAttachmentInfo *att,
                                     VkImageAspectFlagBits aspect)
{
   if (!att || !att->imageView)
      return false;
   const struct hk_image_view *view = hk_image_view_from_handle(att->imageView);
   const struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
   if (!hk_feedback_can_compress(dev, image->vk.image_type, image->vk.format,
                                 image->vk.samples))
      return false;
   unsigned plane = aspect == VK_IMAGE_ASPECT_COLOR_BIT
                       ? view->planes[0].image_plane
                       : hk_image_aspects_to_plane(image, aspect);
   return ail_is_level_logically_compressed(&image->planes[plane].layout,
                                            view->vk.base_mip_level);
}

static bool
hk_attachment_is_deferred_feedback(const struct hk_cmd_buffer *cmd,
                                   const VkRenderingInfo *info,
                                   const VkRenderingAttachmentInfo *att,
                                   VkImageAspectFlagBits aspect,
                                   bool merged_stored)
{
   if (merged_stored || !att || !att->imageView ||
       hk_attachment_is_clear(info, att) ||
       att->resolveMode != VK_RESOLVE_MODE_NONE ||
       !hk_layout_allows_sampling(att->imageLayout, aspect))
      return false;
   const struct hk_device *dev = hk_cmd_buffer_device((struct hk_cmd_buffer *)cmd);
   return hk_attachment_is_compressed_feedback(&dev->dev, att, aspect);
}

static bool
hk_render_merge_enabled(const struct hk_cmd_buffer *cmd)
{
   return cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && !cmd->in_meta;
}

/* Key a render pass that may merge, from its attachment views, or return false.
 * The caller checks load and store operations.
 */
bool
hk_render_merge_key_init(struct hk_render_merge_key *key, VkRenderingFlags flags,
                    uint32_t layer_count, uint32_t view_mask,
                    uint32_t color_count, struct hk_image_view *const *views,
                    struct hk_image_view *depth, struct hk_image_view *stencil,
                    uint8_t ds_read_only, VkRect2D area)
{
   if ((flags & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT |
                 VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT)) ||
       color_count > HK_MAX_RTS)
      return false;
   /* A depth/stencil-only pass has the same fixed framebuffer and ZLS state
    * as one with colour attachments. The depth/stencil key, loads, stores
    * and barriers below already constrain its continuation. Attachmentless
    * passes still have no sample count until draw time, so keep them out.
    */
   if (!color_count && !depth && !stencil)
      return false;
   /* Merged multiview renders fail multiview.readback_implicit_clear 8_1_1_8
    * (cause not understood yet); keep multiview renders separate. */
   if (view_mask)
      return false;

   memset(key, 0, sizeof(*key));
   key->color_count = color_count;
   key->layer_count = layer_count;
   key->view_mask = view_mask;
   key->ds_read_only = ds_read_only;
   if (depth || stencil)
      key->ds_area = area;
   for (unsigned i = 0; i < HK_MAX_RTS + 2; ++i) {
      const struct hk_image_view *view = i == HK_MAX_RTS ? depth :
         i == HK_MAX_RTS + 1 ? stencil : i < color_count ? views[i] : NULL;
      if (view) {
         key->image[i] = view->vk.image;
         key->level[i] = view->vk.base_mip_level;
         key->layer[i] = view->vk.base_array_layer;
         key->format[i] = view->vk.format;
      }
   }
   return true;
}

static bool
hk_render_merge_compatible(const struct hk_cmd_buffer *cmd,
                           const VkRenderingInfo *info)
{
   if (cmd->merge_feedback || !hk_render_merge_enabled(cmd))
      return false;
   struct hk_image_view *views[HK_MAX_RTS] = {NULL};
   struct hk_render_merge_key key;
   bool empty = cmd->empty_barriers.size != 0;
   if (empty && memcmp(&info->renderArea, &cmd->merge_empty_render->area,
                       sizeof(info->renderArea)))
      return false;
   if (cmd->merge_elided_partial_load &&
       memcmp(&info->renderArea, &cmd->merge_area, sizeof(info->renderArea)))
      return false;
   const VkRenderingAttachmentInfo *ds[2] = {
      info->pDepthAttachment, info->pStencilAttachment};
   struct hk_image_view *ds_views[2] = {NULL};
   uint8_t ds_read_only = 0, ds_store_mask = 0;
   for (unsigned i = 0; i < 2; ++i) {
      if (!ds[i] || !ds[i]->imageView)
         continue;
      VkImageAspectFlagBits aspect =
         i ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
      if (ds[i]->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
          ds[i]->resolveMode != VK_RESOLVE_MODE_NONE ||
          hk_attachment_may_be_sampled(ds[i]) ||
          (cmd->vk.dynamic_graphics_state.feedback_loops & aspect))
         return false;
      if (empty && (ds[i]->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD ||
                    (ds[i]->imageLayout != VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL &&
                     ds[i]->imageLayout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL &&
                     ds[i]->imageLayout != (i ? VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL :
                                               VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL)) ||
                    hk_attachment_may_be_sampled(ds[i])))
         return false;
      ds_views[i] = hk_image_view_from_handle(ds[i]->imageView);
      if (vk_image_layout_is_read_only(ds[i]->imageLayout, aspect))
         ds_read_only |= BITFIELD_BIT(i);
      if (!hk_attachment_is_read_only_layout(info, ds[i], aspect) &&
          is_attachment_stored(ds[i]))
         ds_store_mask |= BITFIELD_BIT(i);
   }
   if (cmd->merge_ds_store_mask & ~ds_store_mask)
      return false;

   uint32_t store_mask = 0;
   for (unsigned i = 0; i < MIN2(info->colorAttachmentCount, HK_MAX_RTS); ++i) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
      views[i] = hk_image_view_from_handle(att->imageView);
      if (empty && att->imageView &&
          (att->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD ||
           (att->imageLayout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
            att->imageLayout != VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL) ||
           hk_attachment_may_be_sampled(att)))
         return false;
      /* Clears would need an in-pass clear over the render area. */
      if (att->imageView &&
          (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
           hk_attachment_may_be_sampled(att) ||
           (cmd->vk.dynamic_graphics_state.feedback_loops & VK_IMAGE_ASPECT_COLOR_BIT)))
         return false;
      if (att->imageView &&
          !hk_attachment_is_read_only_layout(info, att,
                                             VK_IMAGE_ASPECT_COLOR_BIT) &&
          is_attachment_stored(att))
         store_mask |= BITFIELD_BIT(i);
   }
   if (cmd->merge_store_mask & ~store_mask)
      return false;

   return hk_render_merge_key_init(
             &key, info->flags & ~(empty ? VK_RENDERING_SUSPENDING_BIT : 0),
             info->layerCount, info->viewMask, info->colorAttachmentCount,
             views, ds_views[0], ds_views[1], ds_read_only, info->renderArea) &&
          !memcmp(&key, &cmd->merge_key, sizeof(key));
}

static void
hk_compute_no_store_masks(const struct hk_cmd_buffer *cmd,
                          const VkRenderingInfo *info,
                          uint8_t *no_store_color_out,
                          uint8_t *store_none_color_out,
                          uint8_t *no_store_ds_out,
                          uint8_t *store_none_ds_out)
{
   uint8_t no_store_c = 0, store_none_c = 0;
   uint8_t no_store_ds = 0, store_none_ds = 0;
   const VkImageAspectFlags fb_loops =
      cmd->vk.dynamic_graphics_state.feedback_loops;
   const bool merge_compatible =
      cmd->merge_cs && !cmd->in_meta &&
      (cmd->merge_suspended
          ? (info->flags & VK_RENDERING_RESUMING_BIT) != 0
          : hk_render_merge_compatible(cmd, info));

   for (unsigned i = 0; i < MIN2(info->colorAttachmentCount, HK_MAX_RTS); ++i) {
      const VkRenderingAttachmentInfo *a = &info->pColorAttachments[i];
      if (!a->imageView)
         continue;
      bool merged_stored =
         merge_compatible && !hk_attachment_may_be_sampled(a) &&
         !(fb_loops & VK_IMAGE_ASPECT_COLOR_BIT) &&
         (cmd->merge_suspended
             ? !(cmd->merge_no_store_color_mask & BITFIELD_BIT(i)) &&
                  a->storeOp == VK_ATTACHMENT_STORE_OP_STORE
             : (cmd->merge_store_mask & BITFIELD_BIT(i)) != 0);
      if (hk_attachment_is_read_only_layout(info, a,
                                            VK_IMAGE_ASPECT_COLOR_BIT)) {
         no_store_c |= BITFIELD_BIT(i);
      } else if (hk_attachment_is_deferred_store_none(info, a) ||
                 hk_attachment_is_deferred_feedback(
                    cmd, info, a, VK_IMAGE_ASPECT_COLOR_BIT, merged_stored)) {
         no_store_c |= BITFIELD_BIT(i);
         store_none_c |= BITFIELD_BIT(i);
      }
   }

   const VkRenderingAttachmentInfo *ds[2] = {info->pDepthAttachment,
                                             info->pStencilAttachment};
   for (unsigned i = 0; i < 2; ++i) {
      if (!ds[i] || !ds[i]->imageView)
         continue;
      VkImageAspectFlagBits aspect =
         i ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
      bool merged_stored =
         merge_compatible && !hk_attachment_may_be_sampled(ds[i]) &&
         !(fb_loops & aspect) &&
         (cmd->merge_suspended
             ? !(cmd->merge_no_store_ds_mask & BITFIELD_BIT(i)) &&
                  ds[i]->storeOp == VK_ATTACHMENT_STORE_OP_STORE
             : (cmd->merge_ds_store_mask & BITFIELD_BIT(i)) != 0);
      if (hk_attachment_is_read_only_layout(info, ds[i], aspect)) {
         no_store_ds |= BITFIELD_BIT(i);
      } else if (hk_attachment_is_deferred_store_none(info, ds[i]) ||
                 hk_attachment_is_deferred_feedback(
                    cmd, info, ds[i], aspect, merged_stored)) {
         no_store_ds |= BITFIELD_BIT(i);
         store_none_ds |= BITFIELD_BIT(i);
      }
   }

   *no_store_color_out = no_store_c;
   *store_none_color_out = store_none_c;
   *no_store_ds_out = no_store_ds;
   *store_none_ds_out = store_none_ds;
}

static bool
hk_render_merge_begin(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                      uint8_t raw_mask, uint8_t raw_ds_mask,
                      uint8_t no_store_color_mask, uint8_t store_none_color_mask,
                      uint8_t no_store_ds_mask, uint8_t store_none_ds_mask)
{
   if (!hk_render_merge_compatible(cmd, info))
      return false;

   const VkRenderingAttachmentInfo *ds[2] = {
      info->pDepthAttachment, info->pStencilAttachment};
   uint8_t ds_store_mask = 0;
   for (unsigned i = 0; i < 2; ++i) {
      if (ds[i] && ds[i]->imageView &&
          !(no_store_ds_mask & BITFIELD_BIT(i)) && is_attachment_stored(ds[i]))
         ds_store_mask |= BITFIELD_BIT(i);
   }
   if (cmd->merge_ds_store_mask & ~ds_store_mask)
      return false;

   uint32_t store_mask = 0;
   for (unsigned i = 0; i < MIN2(info->colorAttachmentCount, HK_MAX_RTS); ++i) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
      if (att->imageView && !(no_store_color_mask & BITFIELD_BIT(i)) &&
          is_attachment_stored(att))
         store_mask |= BITFIELD_BIT(i);
   }
   /* The merged render ends with this pass's store operations. An attachment
    * an earlier pass stored but this one does not would lose the earlier
    * pass's results outside this pass's render area. */
   if (cmd->merge_store_mask & ~store_mask) {
      hk_render_merge_trace("begin: store", cmd->merge_store_mask, store_mask);
      return false;
   }

   return raw_mask == cmd->merge_raw_color_mask &&
          raw_ds_mask == cmd->merge_raw_ds_mask &&
          no_store_color_mask == cmd->merge_no_store_color_mask &&
          store_none_color_mask == cmd->merge_store_none_color_mask &&
          no_store_ds_mask == cmd->merge_no_store_ds_mask &&
          store_none_ds_mask == cmd->merge_store_none_ds_mask;
}

/* A suspended render pass keeps its render open for the resuming one. Only
 * state commands may come between them, so the resuming pass continues the
 * same render pass instance in one hardware render: loads from the first
 * pass, stores from the last. */
static bool
hk_render_suspend_keeps_open(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   return cs && !render->feedback &&
          (render->flags & VK_RENDERING_SUSPENDING_BIT) &&
          cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && !cmd->in_meta &&
          !cmd->sync_fallback && !cmd->current_cs.pre_gfx &&
          !cmd->current_cs.post_gfx && !cmd->tess_batch.draws;
}

/* At the end of a render pass, whether its render can stay open. */
static bool
hk_render_merge_end(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_image_view *views[HK_MAX_RTS] = {NULL};

   if (!cs || cs->timestamp.end.handle || render->feedback ||
       render->hw_resolve_mask ||
       !hk_render_merge_enabled(cmd) ||
       cmd->sync_fallback || cmd->current_cs.pre_gfx ||
       cmd->current_cs.post_gfx || cmd->tess_batch.draws ||
       cmd->state.gfx.occlusion.active_count)
      return false;

   for (unsigned i = 0; i < MIN2(render->color_att_count, HK_MAX_RTS); ++i) {
      if (render->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE)
         return false;
      views[i] = render->color_att[i].iview;
   }

   if (render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE ||
       render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE)
      return false;

   /* A render pass that resumed in its render ends it like any other. */
   return hk_render_merge_key_init(
      &cmd->merge_key,
      render->flags & ~(render->resumed ? VK_RENDERING_RESUMING_BIT : 0),
      render->layer_count, render->view_mask,
      render->color_att_count, views,
      render->depth_att.iview, render->stencil_att.iview,
      render->ds_read_only, render->area);
}

/* A merged empty chain can still end without any draws. Retain the first
 * pass's clear values so empty-render conversion does not lose them when a
 * later LOAD pass, including suspend/resume, supplies the final render state.
 */
static void
hk_render_inherit_empty_clears(struct hk_cmd_buffer *cmd)
{
   if (!cmd->merge_empty)
      return;
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   const struct hk_rendering_state *first = cmd->merge_empty_render;
   for (unsigned i = 0; i < HK_MAX_RTS + 2; ++i) {
      struct hk_attachment *att = i == HK_MAX_RTS ? &render->depth_att :
         i == HK_MAX_RTS + 1 ? &render->stencil_att : &render->color_att[i];
      const struct hk_attachment *old = i == HK_MAX_RTS ? &first->depth_att :
         i == HK_MAX_RTS + 1 ? &first->stencil_att : &first->color_att[i];
      att->clear = old->clear;
      memcpy(att->clear_colour, old->clear_colour, sizeof(att->clear_colour));
   }
}

/* A compressed attachment must use raw stores as soon as feedback is possible,
 * or once the image latched prefer_raw to avoid compressed <-> raw thrashing.
 * Attachments in no_store_color_mask emit neither main nor partial EOT stores
 * and therefore cannot race compressed writeback with texture sampling.
 * Attachment-only optimal layouts cannot be sampled even when dynamic color
 * feedback is enabled for another MRT.
 */
static uint8_t
hk_feedback_color_mask(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                       uint8_t no_store_color_mask)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (cmd->in_meta)
      return 0;
   uint8_t mask = 0;
   for (unsigned i = 0; i < MIN2(info->colorAttachmentCount, HK_MAX_RTS); i++) {
      const VkRenderingAttachmentInfo *a = &info->pColorAttachments[i];
      if (!a->imageView || (no_store_color_mask & BITFIELD_BIT(i)))
         continue;
      const struct hk_image_view *view = hk_image_view_from_handle(a->imageView);
      const struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
      unsigned plane = view->planes[0].image_plane;
      const struct ail_layout *layout = &image->planes[plane].layout;
      if (!hk_feedback_can_compress(&dev->dev, image->vk.image_type,
                                    image->vk.format, image->vk.samples) ||
          !ail_is_level_logically_compressed(layout, view->vk.base_mip_level))
         continue;
      const VkImageAspectFlags fb_loops =
         cmd->vk.dynamic_graphics_state.feedback_loops |
         (cmd->rendering ? cmd->state.gfx.render.feedback_read_aspects : 0);
      bool dyn_fb =
         (fb_loops & VK_IMAGE_ASPECT_COLOR_BIT) &&
         hk_layout_allows_sampling(a->imageLayout, VK_IMAGE_ASPECT_COLOR_BIT);
      if (hk_attachment_may_be_sampled(a) || dyn_fb ||
          hk_feedback_image_prefers_raw(image, plane))
         mask |= BITFIELD_BIT(i);
   }
   return mask;
}

/* Depth (bit 0) / stencil (bit 1) aspects whose compressed plane must be raw
 * in this render. Read-only / unwritten deferred aspects (no_store_ds_mask)
 * emit neither main nor partial ZLS stores and cannot race compressed
 * writeback. Each aspect of D32S8 is tracked independently.
 */
static uint8_t
hk_feedback_ds_mask(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                    uint8_t no_store_ds_mask)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   /* Meta renders inherit the application's dynamic feedback state. */
   if (cmd->in_meta)
      return 0;
   const VkRenderingAttachmentInfo *ds[2] = {info->pDepthAttachment,
                                             info->pStencilAttachment};
   uint8_t mask = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(ds); ++i) {
      if (!ds[i] || !ds[i]->imageView || (no_store_ds_mask & BITFIELD_BIT(i)))
         continue;
      VkImageAspectFlagBits aspect =
         i ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
      if (!hk_attachment_is_compressed_feedback(&dev->dev, ds[i], aspect))
         continue;
      const struct hk_image_view *view =
         hk_image_view_from_handle(ds[i]->imageView);
      const struct hk_image *image =
         container_of(view->vk.image, struct hk_image, vk);
      unsigned plane = hk_image_aspects_to_plane(image, aspect);
      const VkImageAspectFlags fb_loops =
         cmd->vk.dynamic_graphics_state.feedback_loops |
         (cmd->rendering ? cmd->state.gfx.render.feedback_read_aspects : 0);
      bool dyn_fb =
         (fb_loops & aspect) &&
         hk_layout_allows_sampling(ds[i]->imageLayout, aspect);
      if (hk_attachment_may_be_sampled(ds[i]) || dyn_fb ||
          hk_feedback_image_prefers_raw(image, plane))
         mask |= BITFIELD_BIT(i);
   }
   return mask;
}

static bool
hk_feedback_area_covers_level(const VkRenderingInfo *info,
                              const struct hk_image *image, unsigned level)
{
   return info->renderArea.offset.x == 0 && info->renderArea.offset.y == 0 &&
          info->renderArea.extent.width ==
             u_minify(image->vk.extent.width, level) &&
          info->renderArea.extent.height ==
             u_minify(image->vk.extent.height, level);
}

static bool
hk_feedback_load_discards(VkAttachmentLoadOp op)
{
   return op == VK_ATTACHMENT_LOAD_OP_CLEAR ||
          op == VK_ATTACHMENT_LOAD_OP_DONT_CARE;
}

static bool
hk_feedback_color_discards(const VkRenderingInfo *info,
                           const VkRenderingAttachmentInfo *a,
                           const struct hk_image_view *view,
                           bool allow_discard)
{
   if (!allow_discard || (info->flags & VK_RENDERING_RESUMING_BIT))
      return false;
   if (!hk_feedback_load_discards(a->loadOp))
      return false;
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   return hk_feedback_area_covers_level(info, image, view->vk.base_mip_level);
}

static bool
hk_feedback_ds_discards(const VkRenderingInfo *info,
                        const VkRenderingAttachmentInfo *a,
                        const struct hk_image_view *view,
                        bool allow_discard)
{
   if (!allow_discard || (info->flags & VK_RENDERING_RESUMING_BIT))
      return false;
   if (!a || !a->imageView || !hk_feedback_load_discards(a->loadOp))
      return false;
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   return hk_feedback_area_covers_level(info, image, view->vk.base_mip_level);
}

static bool
hk_feedback_view_all_raw(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                         const struct hk_image_view *view,
                         VkImageAspectFlagBits aspect)
{
   const struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
   unsigned plane = aspect == VK_IMAGE_ASPECT_COLOR_BIT
                       ? view->planes[0].image_plane
                       : hk_image_aspects_to_plane(image, aspect);
   unsigned level = view->vk.base_mip_level;
   if (info->viewMask) {
      u_foreach_bit(v, info->viewMask) {
         if (!hk_feedback_is_raw(cmd, image, plane, level,
                                 view->vk.base_array_layer + v))
            return false;
      }
   } else {
      for (unsigned v = 0; v < info->layerCount; v++) {
         if (!hk_feedback_is_raw(cmd, image, plane, level,
                                 view->vk.base_array_layer + v))
            return false;
      }
   }
   return true;
}

static bool
hk_feedback_all_raw(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                    uint8_t mask, uint8_t ds_mask)
{
   u_foreach_bit(i, mask) {
      const struct hk_image_view *view =
         hk_image_view_from_handle(info->pColorAttachments[i].imageView);
      if (!hk_feedback_view_all_raw(cmd, info, view, VK_IMAGE_ASPECT_COLOR_BIT))
         return false;
   }
   const VkRenderingAttachmentInfo *ds[2] = {info->pDepthAttachment,
                                             info->pStencilAttachment};
   u_foreach_bit(i, ds_mask) {
      const struct hk_image_view *view =
         hk_image_view_from_handle(ds[i]->imageView);
      VkImageAspectFlagBits aspect =
         i ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
      if (!hk_feedback_view_all_raw(cmd, info, view, aspect))
         return false;
   }
   return true;
}

static void
hk_recompute_standalone_masks(const struct hk_cmd_buffer *cmd,
                              const VkRenderingInfo *info,
                              uint8_t *no_store_color_mask,
                              uint8_t *store_none_color_mask,
                              uint8_t *no_store_ds_mask,
                              uint8_t *store_none_ds_mask, uint8_t *raw_mask,
                              uint8_t *raw_ds_mask)
{
   if (cmd->in_meta)
      return;
   assert(!cmd->merge_cs);
   hk_compute_no_store_masks(cmd, info, no_store_color_mask,
                             store_none_color_mask, no_store_ds_mask,
                             store_none_ds_mask);
   *raw_mask &= ~*no_store_color_mask;
   *raw_ds_mask &= ~*no_store_ds_mask;
}

static enum hk_feedback_decompress_result
hk_feedback_decompress_layers(struct hk_cmd_buffer *cmd,
                              const VkRenderingInfo *info,
                              const struct hk_image_view *view,
                              VkImageAspectFlagBits aspect,
                              bool discard_contents)
{
   enum hk_feedback_decompress_result res = HK_FEEDBACK_HIT;
   if (info->viewMask) {
      u_foreach_bit(v, info->viewMask) {
         enum hk_feedback_decompress_result r = hk_meta_decompress_view(
            cmd, view, aspect, view->vk.base_array_layer + v, discard_contents);
         if (r == HK_FEEDBACK_ERR)
            return HK_FEEDBACK_ERR;
         if (r == HK_FEEDBACK_DECOMPRESSED)
            res = HK_FEEDBACK_DECOMPRESSED;
      }
   } else {
      for (unsigned v = 0; v < info->layerCount; v++) {
         enum hk_feedback_decompress_result r = hk_meta_decompress_view(
            cmd, view, aspect, view->vk.base_array_layer + v, discard_contents);
         if (r == HK_FEEDBACK_ERR)
            return HK_FEEDBACK_ERR;
         if (r == HK_FEEDBACK_DECOMPRESSED)
            res = HK_FEEDBACK_DECOMPRESSED;
      }
   }
   return res;
}

static enum hk_feedback_decompress_result
hk_feedback_decompress(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                       uint8_t mask, uint8_t ds_mask, bool allow_discard)
{
   enum hk_feedback_decompress_result res = HK_FEEDBACK_HIT;
   u_foreach_bit(i, mask) {
      const VkRenderingAttachmentInfo *a = &info->pColorAttachments[i];
      const struct hk_image_view *view =
         hk_image_view_from_handle(a->imageView);
      bool discard = hk_feedback_color_discards(info, a, view, allow_discard);
      enum hk_feedback_decompress_result r = hk_feedback_decompress_layers(
         cmd, info, view, VK_IMAGE_ASPECT_COLOR_BIT, discard);
      if (r == HK_FEEDBACK_ERR)
         return HK_FEEDBACK_ERR;
      if (r == HK_FEEDBACK_DECOMPRESSED)
         res = HK_FEEDBACK_DECOMPRESSED;
   }
   const VkRenderingAttachmentInfo *ds[2] = {info->pDepthAttachment,
                                             info->pStencilAttachment};
   u_foreach_bit(i, ds_mask) {
      const struct hk_image_view *view =
         hk_image_view_from_handle(ds[i]->imageView);
      VkImageAspectFlagBits aspect =
         i ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
      bool discard = hk_feedback_ds_discards(info, ds[i], view, allow_discard);
      enum hk_feedback_decompress_result r =
         hk_feedback_decompress_layers(cmd, info, view, aspect, discard);
      if (r == HK_FEEDBACK_ERR)
         return HK_FEEDBACK_ERR;
      if (r == HK_FEEDBACK_DECOMPRESSED)
         res = HK_FEEDBACK_DECOMPRESSED;
   }
   return res;
}

static void
hk_feedback_make_zs_raw(struct hk_rendering_state *render, uint8_t raw_ds_mask)
{
   render->raw_ds_mask |= raw_ds_mask;
   hk_zls_control_make_raw(&render->cr.zls_control, render->raw_ds_mask);
   hk_zls_control_make_raw(&render->cr.zls_control_partial, render->raw_ds_mask);
   hk_zls_control_make_raw(&render->zls_last, render->raw_ds_mask);
   hk_zls_control_make_raw(&render->zls_partial_last, render->raw_ds_mask);
}

static void
hk_feedback_rebuild_zls(struct hk_rendering_state *render,
                        const VkRenderingInfo *info,
                        bool incomplete_render_area)
{
   struct ail_layout *z_layout = NULL, *s_layout = NULL;
   if (render->depth_att.iview) {
      struct hk_image *image =
         container_of(render->depth_att.iview->vk.image, struct hk_image, vk);
      z_layout = &image->planes[0].layout;
   }
   if (render->stencil_att.iview) {
      struct hk_image *image =
         container_of(render->stencil_att.iview->vk.image, struct hk_image, vk);
      s_layout = &image->planes[image->plane_count - 1].layout;
   }
   const VkRenderingAttachmentInfo *attach_z =
      render->depth_att.iview ? info->pDepthAttachment : NULL;
   const VkRenderingAttachmentInfo *attach_s =
      render->stencil_att.iview ? info->pStencilAttachment : NULL;
   const bool drop_stores = !(render->flags & VK_RENDERING_SUSPENDING_BIT);
   const bool chained = render->resumed || render->merge_reach != 0;

   hk_pack_zls_control(&render->cr.zls_control, z_layout, s_layout, attach_z,
                       attach_s, incomplete_render_area, false, false,
                       chained ? render->chain_load : NULL,
                       render->no_store_ds_mask);
   hk_pack_zls_control(&render->cr.zls_control_partial, z_layout, s_layout,
                       attach_z, attach_s, incomplete_render_area, true, false,
                       NULL, render->no_store_ds_mask);
   hk_pack_zls_control(&render->zls_last, z_layout, s_layout, attach_z,
                       attach_s, incomplete_render_area, false, drop_stores,
                       chained ? render->chain_load : NULL,
                       render->no_store_ds_mask);
   hk_pack_zls_control(&render->zls_partial_last, z_layout, s_layout, attach_z,
                       attach_s, incomplete_render_area, true, drop_stores,
                       chained ? render->chain_load : NULL,
                       render->no_store_ds_mask);
}

/* Reconstruct the active render pass's VkRenderingInfo from saved real
 * per-attachment layouts, loadOps, storeOps, and feedback-loop enables, then:
 * 1) Promote any deferred STORE_OP_NONE attachments that this draw/clear
 *    actually writes (rebuilding partial EOT/ZLS stores and invalidating raw
 *    state if not kept raw).
 * 2) Split and decompress only attachments that are genuinely writable and
 *    sampleable under dynamic/pipeline feedback loops (or prefer_raw after
 *    promotion).
 */
static bool
hk_image_view_may_be_read_as_image(const struct hk_image_view *view,
                                   VkImageAspectFlags aspects)
{
   if (!view)
      return false;
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   const VkImageUsageFlags2KHR usage = vk_image_usage(&image->vk, aspects);
   return (usage & (VK_IMAGE_USAGE_SAMPLED_BIT |
                    VK_IMAGE_USAGE_STORAGE_BIT |
                    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) != 0 ||
          image->has_unsafe_alias ||
          (image->vk.create_flags & (VK_IMAGE_CREATE_ALIAS_BIT |
                                     VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) != 0 ||
          image->vk.external_handle_types != 0 ||
          image->vk.tiling == VK_IMAGE_TILING_LINEAR ||
          image->planes[view->planes[0].image_plane].layout.tiling ==
             AIL_TILING_LINEAR;
}

static void
hk_render_note_image_store(struct hk_rendering_state *render,
                           struct hk_cs *cs,
                           const struct hk_image_view *view)
{
   render->image_store = true;
   const struct hk_image *image =
      view && view->vk.image ? container_of(view->vk.image, struct hk_image, vk)
                             : NULL;
   uint64_t token = hk_image_sync_token(image);
   hk_add_image_sync_token(render->written_image_ids,
                           &render->written_image_count,
                           HK_CS_MAX_WRITTEN_IMAGES,
                           &render->written_image_alias,
                           &render->written_image_wildcard, token);
   if (cs) {
      cs->image_store = true;
      hk_add_image_sync_token(cs->written_image_ids, &cs->written_image_count,
                              HK_CS_MAX_WRITTEN_IMAGES,
                              &cs->written_image_alias,
                              &cs->written_image_wildcard, token);
   }
}

static bool
hk_feedback_apply_promotions(struct hk_cmd_buffer *cmd,
                             struct hk_rendering_state *render,
                             struct hk_cs *cs,
                             const VkRenderingAttachmentInfo *attachments,
                             const VkRenderingAttachmentInfo zs[2],
                             uint8_t promote_c, uint8_t promote_ds)
{
   bool rebuild_eot_main = false;
   u_foreach_bit(i, promote_c) {
      if (is_attachment_stored(&attachments[i])) {
         render->store_mask |= BITFIELD_BIT(i);
         rebuild_eot_main = true;
      }
      struct hk_image_view *view = render->color_att[i].iview;
      if (view) {
         struct hk_image *image =
            container_of(view->vk.image, struct hk_image, vk);
         if (image->planes[view->planes[0].image_plane].layout.tiling ==
             AIL_TILING_LINEAR) {
            render->linear_store = true;
            if (cs)
               cs->linear_store = true;
         }
         if (hk_image_view_may_be_read_as_image(view, view->vk.aspects))
            hk_render_note_image_store(render, cs, view);
      }
      if (!(render->raw_color_mask & BITFIELD_BIT(i)))
         hk_feedback_invalidate_view(cmd, view, VK_IMAGE_ASPECT_COLOR_BIT);
   }
   u_foreach_bit(i, promote_ds) {
      if (is_attachment_stored(&zs[i]))
         render->ds_store_mask |= BITFIELD_BIT(i);
      struct hk_image_view *view =
         i == 0 ? render->depth_att.iview : render->stencil_att.iview;
      VkImageAspectFlagBits aspect =
         i == 0 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_STENCIL_BIT;
      if (hk_image_view_may_be_read_as_image(view, aspect))
         hk_render_note_image_store(render, cs, view);
      if (!(render->raw_ds_mask & BITFIELD_BIT(i)))
         hk_feedback_invalidate_view(cmd, view, aspect);
   }
   return rebuild_eot_main;
}

static bool
hk_feedback_prepare_write(struct hk_cmd_buffer *cmd, uint8_t write_color_mask,
                          uint8_t write_ds_mask, VkImageAspectFlags fb_loops)
{
   if (vk_command_buffer_has_error(&cmd->vk))
      return false;

   struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (!cmd->rendering || cmd->in_meta)
      return true;

   const uint8_t promote_c = render->store_none_color_mask & write_color_mask;
   const uint8_t promote_ds = render->store_none_ds_mask & write_ds_mask;
   const bool dyn_fb = fb_loops != 0;
   if (!dyn_fb && !promote_c && !promote_ds)
      return true;

   VkRenderingAttachmentInfo attachments[HK_MAX_RTS];
   VkAttachmentFeedbackLoopInfoEXT color_loop[HK_MAX_RTS];
   for (unsigned i = 0; i < render->color_att_count; i++) {
      color_loop[i] = (VkAttachmentFeedbackLoopInfoEXT){
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_FEEDBACK_LOOP_INFO_EXT,
         .feedbackLoopEnable = render->color_att[i].feedback_loop_enable,
      };
      attachments[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .pNext = render->color_att[i].feedback_loop_enable ? &color_loop[i] : NULL,
         .imageView = hk_image_view_to_handle(render->color_att[i].iview),
         .imageLayout = render->color_att[i].image_layout,
         .resolveMode = render->color_att[i].resolve_mode,
         .resolveImageView =
            hk_image_view_to_handle(render->color_att[i].resolve_iview),
         .loadOp = render->color_att[i].load_op,
         .storeOp = render->color_att[i].store_op,
      };
   }
   VkRenderingAttachmentInfo zs[2];
   VkAttachmentFeedbackLoopInfoEXT zs_loop[2];
   for (unsigned i = 0; i < 2; i++) {
      const struct hk_attachment *att =
         i ? &render->stencil_att : &render->depth_att;
      zs_loop[i] = (VkAttachmentFeedbackLoopInfoEXT){
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_FEEDBACK_LOOP_INFO_EXT,
         .feedbackLoopEnable = att->feedback_loop_enable,
      };
      zs[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .pNext = att->feedback_loop_enable ? &zs_loop[i] : NULL,
         .imageView = hk_image_view_to_handle(att->iview),
         .imageLayout = att->image_layout,
         .resolveMode = att->resolve_mode,
         .resolveImageView = hk_image_view_to_handle(att->resolve_iview),
         .loadOp = att->load_op,
         .storeOp = att->store_op,
      };
   }
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = render->flags,
      .renderArea = render->area,
      .layerCount = render->layer_count,
      .viewMask = render->view_mask,
      .colorAttachmentCount = render->color_att_count,
      .pColorAttachments = attachments,
      .pDepthAttachment = &zs[0],
      .pStencilAttachment = &zs[1],
   };

   const uint8_t next_no_store_c = render->no_store_color_mask & ~promote_c;
   const uint8_t next_no_store_ds = render->no_store_ds_mask & ~promote_ds;
   uint8_t mask = hk_feedback_color_mask(cmd, &info, next_no_store_c) &
                  ~render->raw_color_mask;
   uint8_t ds_mask = hk_feedback_ds_mask(cmd, &info, next_no_store_ds) &
                     ~render->raw_ds_mask;

   if (dyn_fb)
      render->feedback = true;

   const bool unaligned_render_area = hk_render_area_unaligned(render);

   if (!mask && !ds_mask) {
      if (!promote_c && !promote_ds)
         return true;
      render->no_store_color_mask = next_no_store_c;
      render->store_none_color_mask &= ~promote_c;
      render->no_store_ds_mask = next_no_store_ds;
      render->store_none_ds_mask &= ~promote_ds;

      struct hk_cs *cs = cmd->current_cs.gfx;
      bool rebuild_eot_main = hk_feedback_apply_promotions(
         cmd, render, cs, attachments, zs, promote_c, promote_ds);
      if (promote_c) {
         if (rebuild_eot_main)
            render->cr.eot.main =
               hk_build_bg_eot(cmd, &info, true, false, unaligned_render_area);
         render->cr.eot.partial =
            hk_build_bg_eot(cmd, &info, true, true, unaligned_render_area);
         if (cs) {
            cs->cr.eot.partial = render->cr.eot.partial;
            cs->cr.eot.main = render->cr.eot.partial;
         }
      }
      if (promote_ds) {
         hk_feedback_rebuild_zls(render, &info, unaligned_render_area);
         if (render->raw_ds_mask)
            hk_feedback_make_zs_raw(render, render->raw_ds_mask);
         if (cs) {
            cs->cr.zls_control_partial = render->cr.zls_control_partial;
            cs->cr.zls_control = cs->is_first_cs
                                    ? render->cr.zls_control
                                    : render->cr.zls_control_partial;
         }
      }
      return !vk_command_buffer_has_error(&cmd->vk);
   }

   hk_cs_end_hint(cmd, HK_CS_END_RENDER_SPLIT);
   hk_cmd_buffer_end_graphics(cmd);
   hk_cmd_buffer_end_compute(cmd);
   assert(!hk_render_has_clear(render));
   struct hk_rendering_state saved = *render;
   enum hk_feedback_decompress_result decomp = hk_feedback_decompress(
      cmd, &info, mask, ds_mask, false /* allow_discard */);
   if (decomp == HK_FEEDBACK_ERR)
      return false;
   *render = saved;
   cmd->rendering = true;
   if (dyn_fb)
      render->feedback = true;
   render->feedback_read_aspects |= fb_loops;
   render->no_store_color_mask = next_no_store_c;
   render->store_none_color_mask &= ~promote_c;
   render->no_store_ds_mask = next_no_store_ds;
   render->store_none_ds_mask &= ~promote_ds;
   render->raw_color_mask |= mask;
   render->raw_ds_mask |= ds_mask;
   hk_feedback_apply_promotions(cmd, render, NULL, attachments, zs, promote_c,
                                promote_ds);
   if (promote_ds)
      hk_feedback_rebuild_zls(render, &info, unaligned_render_area);
   if (render->raw_ds_mask)
      hk_feedback_make_zs_raw(render, render->raw_ds_mask);
   render->cr.bg.main = render->cr.bg.partial;
   render->cr.eot.main =
      hk_build_bg_eot(cmd, &info, true, false, unaligned_render_area);
   render->cr.eot.partial =
      hk_build_bg_eot(cmd, &info, true, true, unaligned_render_area);
   /* Only clear sync_render_continuation when decompression actually ran and
    * emitted its ALL_COMMANDS -> COMPUTE -> ALL_GRAPHICS barriers. On an
    * all-cache-hit split no barrier was emitted, so the resumed VDM stream
    * still needs the continuation wait on the preceding render or lowered CDM
    * load-op clear.
    */
   if (decomp == HK_FEEDBACK_DECOMPRESSED)
      cmd->sync_render_continuation = false;
   cmd->state.gfx.render_gen++;
   hk_cmd_buffer_dirty_all(cmd);
   return !vk_command_buffer_has_error(&cmd->vk);
}

static uint8_t
hk_feedback_draw_ds_writes(const struct hk_rendering_state *render,
                           const struct vk_depth_stencil_state *ds)
{
   VkImageAspectFlags present =
      (render->depth_att.iview ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
      (render->stencil_att.iview ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
   if (!present)
      return 0;
   struct vk_depth_stencil_state opt = *ds;
   opt.stencil.write_enable = true;
   vk_optimize_depth_stencil_state(&opt, present, true);
   return (opt.depth.write_enable ? BITFIELD_BIT(0) : 0) |
          (opt.stencil.write_enable ? BITFIELD_BIT(1) : 0);
}

bool
hk_feedback_prepare_draw(struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (!cmd->rendering || cmd->in_meta)
      return true;

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const VkImageAspectFlags fb_loops = hk_cmd_feedback_loops(cmd);
   if (fb_loops)
      render->feedback_read_aspects |= fb_loops;
   if (!fb_loops && !render->store_none_color_mask &&
       !render->store_none_ds_mask)
      return true;

   uint8_t write_c = 0, write_ds = 0;
   if (!dyn->rs.rasterizer_discard_enable) {
      u_foreach_bit(i, render->store_none_color_mask) {
         if ((dyn->cb.color_write_enables & BITFIELD_BIT(i)) &&
             dyn->cb.attachments[i].write_mask != 0)
            write_c |= BITFIELD_BIT(i);
      }
      if (render->store_none_ds_mask)
         write_ds = render->store_none_ds_mask &
                    hk_feedback_draw_ds_writes(render, &dyn->ds);
   }
   return hk_feedback_prepare_write(cmd, write_c, write_ds, fb_loops);
}

static uint8_t
hk_format_color_component_mask(VkFormat vk_format)
{
   enum pipe_format pf = hk_format_to_pipe_format(vk_format);
   if (pf == PIPE_FORMAT_NONE)
      return 0xfu;
   const struct util_format_description *desc = util_format_description(pf);
   uint8_t mask = 0;
   for (unsigned c = 0; c < 4; ++c) {
      if (desc->swizzle[c] <= PIPE_SWIZZLE_W)
         mask |= BITFIELD_BIT(c);
   }
   return mask ?: 0xfu;
}

bool
hk_feedback_prepare_clear_attachments(struct hk_cmd_buffer *cmd,
                                      uint32_t attachment_count,
                                      const VkClearAttachment *attachments)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (!cmd->rendering || cmd->in_meta)
      return true;

   uint64_t clear_bits = 0;
   uint8_t write_c = 0, write_ds = 0;
   for (uint32_t i = 0; i < attachment_count; ++i) {
      VkImageAspectFlags aspects = attachments[i].aspectMask;
      if ((aspects & VK_IMAGE_ASPECT_COLOR_BIT) &&
          attachments[i].colorAttachment < HK_MAX_RTS) {
         unsigned c = attachments[i].colorAttachment;
         write_c |= BITFIELD_BIT(c);
         if (render->color_att[c].iview) {
            clear_bits |= HK_ATT_COLOR_MASK(
               c, hk_format_color_component_mask(render->color_att[c].vk_format));
         }
      }
      if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
         write_ds |= BITFIELD_BIT(0);
         if (render->depth_att.iview)
            clear_bits |= HK_ATT_DEPTH_BIT;
      }
      if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
         write_ds |= BITFIELD_BIT(1);
         if (render->stencil_att.iview)
            clear_bits |= HK_ATT_STENCIL_BIT;
      }
   }
   render->att_written_init |= clear_bits;
   if (cmd->current_cs.gfx)
      cmd->current_cs.gfx->inter_att_written |= clear_bits;

   if (!render->store_none_color_mask && !render->store_none_ds_mask &&
       !cmd->vk.dynamic_graphics_state.feedback_loops)
      return true;

   return hk_feedback_prepare_write(cmd, write_c, write_ds,
                                    cmd->vk.dynamic_graphics_state.feedback_loops);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdSetAttachmentFeedbackLoopEnableEXT(VkCommandBuffer commandBuffer,
                                          VkImageAspectFlags aspectMask)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   if (!BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE) ||
       dyn->feedback_loops != aspectMask) {
      dyn->feedback_loops = aspectMask;
      BITSET_SET(dyn->set, MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE);
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE);
   }
   if (cmd->rendering && aspectMask)
      cmd->state.gfx.render.feedback = true;
}

static bool
hk_image_view_has_att_alias(const struct hk_image_view *view,
                            VkImageAspectFlagBits aspect)
{
   const struct vk_image *img = view->vk.image;
   const struct hk_image *hk_img = container_of(img, struct hk_image, vk);
   unsigned plane = aspect == VK_IMAGE_ASPECT_COLOR_BIT
                       ? view->planes[0].image_plane
                       : hk_image_aspects_to_plane(hk_img, aspect);
   return hk_img->has_unsafe_alias ||
          img->tiling != VK_IMAGE_TILING_OPTIMAL ||
          img->external_handle_types != 0 ||
          (img->create_flags & (VK_IMAGE_CREATE_ALIAS_BIT |
                                VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) != 0 ||
          (plane < hk_img->plane_count &&
           hk_img->planes[plane].layout.tiling == AIL_TILING_LINEAR);
}

static void
hk_classify_inter_merge_att(const VkRenderingInfo *pRenderingInfo,
                            const VkRenderingAttachmentInfo *a,
                            VkImageAspectFlagBits aspect, uint64_t att_bits,
                            struct hk_inter_att_classify *out)
{
   if (!a || !a->imageView)
      return;
   if (hk_attachment_is_read_only_layout(pRenderingInfo, a, aspect))
      return;

   const struct hk_image_view *view = hk_image_view_from_handle(a->imageView);
   if (hk_image_view_has_att_alias(view, aspect))
      out->att_aliased = true;

   const bool resuming = (pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT) != 0;
   if (!resuming && a->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
      out->initial_written_any |= att_bits;
      out->initial_written_full |= att_bits;
   } else if ((!resuming && a->loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE) ||
              a->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE) {
      out->initial_written_any |= att_bits;
   }

   const VkImageUsageFlags2KHR usage = vk_image_usage(view->vk.image, aspect);
   const VkImageUsageFlags2KHR shader_read_usage =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   if (!(usage & shader_read_usage))
      return;
   if (!hk_layout_allows_sampling(a->imageLayout, aspect))
      return;

   out->has_sampleable_layout = true;
   if (a->imageLayout != VK_IMAGE_LAYOUT_GENERAL ||
       hk_attachment_may_be_sampled(a)) {
      out->always_sample_mask |= att_bits;
   } else {
      out->general_sample_mask |= att_bits;
      if (usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)
         out->general_input_mask |= att_bits;
   }
}

void
hk_render_classify_inter_merge_attachments(
   const VkRenderingInfo *pRenderingInfo, struct hk_inter_att_classify *out)
{
   memset(out, 0, sizeof(*out));
   for (uint32_t i = 0; i < MIN2(pRenderingInfo->colorAttachmentCount, HK_MAX_RTS); i++) {
      const VkRenderingAttachmentInfo *a = &pRenderingInfo->pColorAttachments[i];
      if (!a->imageView)
         continue;
      const struct hk_image_view *view = hk_image_view_from_handle(a->imageView);
      const uint64_t att_bits =
         HK_ATT_COLOR_MASK(i, hk_format_color_component_mask(view->vk.format));
      hk_classify_inter_merge_att(pRenderingInfo, a, VK_IMAGE_ASPECT_COLOR_BIT,
                                  att_bits, out);
   }
   hk_classify_inter_merge_att(pRenderingInfo, pRenderingInfo->pDepthAttachment,
                               VK_IMAGE_ASPECT_DEPTH_BIT, HK_ATT_DEPTH_BIT, out);
   hk_classify_inter_merge_att(pRenderingInfo, pRenderingInfo->pStencilAttachment,
                               VK_IMAGE_ASPECT_STENCIL_BIT, HK_ATT_STENCIL_BIT,
                               out);
}

static bool
hk_draw_is_polygon_topology(const struct hk_graphics_state *gfx,
                            const struct vk_dynamic_graphics_state *dyn)
{
   if (gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_MESH])
      return false;

   switch (dyn->ia.primitive_topology) {
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      return true;
   default:
      return false;
   }
}

static bool
hk_stencil_face_writes_unconditionally(
   const struct vk_stencil_test_face_state *face,
   bool depth_can_fail, bool depth_can_pass)
{
   if (face->write_mask == 0)
      return false;

   const bool stencil_can_fail = face->op.compare != VK_COMPARE_OP_ALWAYS;
   const bool stencil_can_pass = face->op.compare != VK_COMPARE_OP_NEVER;

   if (stencil_can_fail && face->op.fail == VK_STENCIL_OP_KEEP)
      return false;
   if (stencil_can_pass && depth_can_fail &&
       face->op.depth_fail == VK_STENCIL_OP_KEEP)
      return false;
   if (stencil_can_pass && depth_can_pass &&
       face->op.pass == VK_STENCIL_OP_KEEP)
      return false;

   return true;
}

/* Track per-component attachment writes and legally sampleable GENERAL
 * attachment components for a draw so inter-CB VDM merging can distinguish
 * write-only GENERAL render passes (vkd3d-proton unified layouts) from legal
 * Vulkan fragment-shader WAR/RAW hazards (read-only colorWriteMask=0 /
 * depthWriteEnable=false / partial component masks / unused attachments /
 * depth-or-stencil-suppressed writes / dynamic rendering local read /
 * feedback loops).
 */
void
hk_render_track_draw_inter_merge(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_rendering_state *render = &gfx->render;
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   cs->inter_att_may_sample |= render->always_sample_mask;
   cs->inter_att_written |= render->att_written_init;
   cs->inter_att_sampleable_layout |= render->has_sampleable_layout;
   cs->inter_area_mixed |= render->unaligned_sampleable;
   cs->inter_att_aliased |= render->att_aliased;

   if (cmd->in_meta)
      return;

   const struct hk_api_shader *fs = gfx->shaders[MESA_SHADER_FRAGMENT];
   const VkImageAspectFlags fb_loops = hk_cmd_feedback_loops(cmd);
   if (fb_loops) {
      render->feedback = true;
      cs->feedback_color = true;
   }

   if (dyn->rs.rasterizer_discard_enable)
      return;

   const unsigned samples =
      MAX2(render->tilebuffer.nr_samples ?: dyn->ms.rasterization_samples, 1);
   const bool full_sample_mask =
      (dyn->ms.sample_mask & BITFIELD_MASK(samples)) == BITFIELD_MASK(samples);

   /* Points and lines are never face-culled and always use front-face stencil
    * state; back-face culling always eliminates back-facing polygons. */
   const bool polygon_only = hk_draw_is_polygon_topology(gfx, dyn);
   const bool front_reachable =
      !(dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT) || !polygon_only;
   const bool back_reachable = !(dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT);
   const bool any_face_reachable = front_reachable || back_reachable;

   const bool has_depth = render->depth_att.iview != NULL;
   const bool has_stencil = render->stencil_att.iview != NULL;
   const bool depth_test_active = has_depth && dyn->ds.depth.test_enable;
   const bool depth_bounds_active = has_depth && dyn->ds.depth.bounds_test.enable;
   const bool stencil_test_active = has_stencil && dyn->ds.stencil.test_enable;
   const bool depth_always_passes =
      !depth_test_active || dyn->ds.depth.compare_op == VK_COMPARE_OP_ALWAYS;
   const bool depth_never_passes =
      depth_test_active && dyn->ds.depth.compare_op == VK_COMPARE_OP_NEVER;
   const bool front_stencil_always =
      !front_reachable ||
      dyn->ds.stencil.front.op.compare == VK_COMPARE_OP_ALWAYS;
   const bool back_stencil_always =
      !back_reachable ||
      dyn->ds.stencil.back.op.compare == VK_COMPARE_OP_ALWAYS;
   const bool stencil_always_passes =
      !stencil_test_active ||
      (any_face_reachable && front_stencil_always && back_stencil_always);

   const bool color_unconditional =
      any_face_reachable && full_sample_mask &&
      !depth_bounds_active && depth_always_passes && stencil_always_passes &&
      !(dyn->cb.logic_op_enable && dyn->cb.logic_op == VK_LOGIC_OP_NO_OP);

   uint64_t draw_written_any = 0;
   uint64_t draw_written_full = 0;

   for (unsigned i = 0; i < MIN2(render->color_att_count, HK_MAX_RTS); ++i) {
      if (!render->color_att[i].iview ||
          (render->no_store_color_mask & BITFIELD_BIT(i)))
         continue;
      const uint8_t loc = dyn->cal.color_map[i];
      if (loc == MESA_VK_ATTACHMENT_UNUSED)
         continue;
      const uint8_t cmask =
         (dyn->cb.color_write_enables & BITFIELD_BIT(i))
            ? (dyn->cb.attachments[i].write_mask & 0xfu)
            : 0;
      if (!cmask)
         continue;

      const uint8_t full_cmask =
         hk_format_color_component_mask(render->color_att[i].vk_format);
      const uint8_t eff_cmask = cmask & full_cmask;
      if (!eff_cmask)
         continue;

      draw_written_any |= HK_ATT_COLOR_MASK(i, eff_cmask);

      const bool rp_color_present =
         !BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_RP_ATTACHMENTS) ||
         dyn->rp.attachments == MESA_VK_RP_ATTACHMENT_INFO_INVALID ||
         (dyn->rp.attachments & MESA_VK_RP_ATTACHMENT_COLOR_BIT(i)) != 0;

      if (color_unconditional && rp_color_present && fs && fs->compiled &&
          loc < HK_MAX_RTS &&
          (fs->fs_color_outputs & BITFIELD_BIT(loc)) &&
          !(fs->fs_undefined_colors & BITFIELD_BIT(i)) &&
          !(fs->variants[0].info.apple9_undefined_colors & BITFIELD_BIT(i))) {
         draw_written_full |= HK_ATT_COLOR_MASK(i, eff_cmask);
      }
   }

   const uint8_t ds_writes = hk_feedback_draw_ds_writes(render, &dyn->ds);
   if (render->depth_att.iview &&
       !(render->no_store_ds_mask & BITFIELD_BIT(0)) &&
       (ds_writes & BITFIELD_BIT(0))) {
      draw_written_any |= HK_ATT_DEPTH_BIT;
      if (any_face_reachable && full_sample_mask &&
          !depth_bounds_active && stencil_always_passes && depth_always_passes)
         draw_written_full |= HK_ATT_DEPTH_BIT;
   }
   if (render->stencil_att.iview &&
       !(render->no_store_ds_mask & BITFIELD_BIT(1)) &&
       (ds_writes & BITFIELD_BIT(1))) {
      draw_written_any |= HK_ATT_STENCIL_BIT;
      if (any_face_reachable && full_sample_mask &&
          stencil_test_active && !depth_bounds_active &&
          (!front_reachable ||
           hk_stencil_face_writes_unconditionally(&dyn->ds.stencil.front,
                                                  !depth_always_passes,
                                                  !depth_never_passes)) &&
          (!back_reachable ||
           hk_stencil_face_writes_unconditionally(&dyn->ds.stencil.back,
                                                  !depth_always_passes,
                                                  !depth_never_passes)))
         draw_written_full |= HK_ATT_STENCIL_BIT;
   }

   cs->inter_att_written |= draw_written_any;

   if (!render->general_sample_mask || !fs)
      return;

   const bool fs_reads_images =
      !fs->compiled ||
      (fs->pre_raster_reads & (HK_READS_IMAGES | HK_READS_UNKNOWN));
   if (!fs_reads_images)
      return;

   /* Under Vulkan 1.3/1.4 (VUID-vkCmdDraw-None-10795/10796/10797 and
    * <<renderpass-feedbackloop>>), without a feedback loop enabled and without
    * SubpassData local reads, a draw cannot legally read via a non-attachment
    * descriptor any component written by LOAD_OP_CLEAR or by this draw itself
    * within the renderArea. Remaining (unwritten / masked-out) components of
    * GENERAL attachments remain conservatively marked may_sample. */
   const uint64_t written_this_draw =
      render->clear_written_full_mask | draw_written_full;
   uint64_t may_sample = render->general_sample_mask & ~written_this_draw;

   if (!fs->compiled || (fs->pre_raster_reads & HK_READS_INPUT_ATTACHMENT))
      may_sample |= render->general_input_mask;

   if (fb_loops & VK_IMAGE_ASPECT_COLOR_BIT)
      may_sample |= render->general_sample_mask & HK_ATT_COLOR_ALL_BITS;
   if (fb_loops & VK_IMAGE_ASPECT_DEPTH_BIT)
      may_sample |= render->general_sample_mask & HK_ATT_DEPTH_BIT;
   if (fb_loops & VK_IMAGE_ASPECT_STENCIL_BIT)
      may_sample |= render->general_sample_mask & HK_ATT_STENCIL_BIT;

   cs->inter_att_may_sample |= may_sample;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginRendering(VkCommandBuffer commandBuffer,
                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   assert(cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   /* Any uncancelled RT -> SRV barrier must flush merge_cs and replay before
    * the next render pass starts, since any shader (including bindless
    * descriptors) could sample that image as an SRV. */
   if (unlikely(cmd->deferred_rt_barriers.size))
      hk_cmd_render_merge_flush(cmd);

   VkRenderingInfo folded_info;
   VkRenderingAttachmentInfo folded_color[HK_MAX_RTS];
   VkRenderingAttachmentInfo folded_depth, folded_stencil;
   uint16_t meta_init_cancelled_mask = 0;

   if (!cmd->in_meta && unlikely(cmd->pending_clears.size)) {
      pRenderingInfo = hk_cmd_prepare_rendering_pending_clears(
         cmd, pRenderingInfo, &folded_info, folded_color, &folded_depth,
         &folded_stencil, &meta_init_cancelled_mask);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
   }

   if (!cmd->in_meta && unlikely(cmd->pending_meta_inits.size)) {
      hk_cmd_prepare_rendering_meta_inits_ex(cmd, pRenderingInfo,
                                             &meta_init_cancelled_mask);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
   }

   uint8_t no_store_color_mask = 0, store_none_color_mask = 0;
   uint8_t no_store_ds_mask = 0, store_none_ds_mask = 0;
   if (!cmd->in_meta) {
      hk_compute_no_store_masks(cmd, pRenderingInfo, &no_store_color_mask,
                                &store_none_color_mask, &no_store_ds_mask,
                                &store_none_ds_mask);
   }

   uint8_t raw_mask =
      hk_feedback_color_mask(cmd, pRenderingInfo, no_store_color_mask);
   uint8_t raw_ds_mask =
      hk_feedback_ds_mask(cmd, pRenderingInfo, no_store_ds_mask);

   bool merge = false;
   /* The resuming render pass of a suspended one continues its render. */
   bool resume = false;
   if (cmd->merge_cs) {
      if (cmd->merge_suspended) {
         resume = (pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT) &&
                  !cmd->in_meta && raw_mask == cmd->merge_raw_color_mask &&
                  raw_ds_mask == cmd->merge_raw_ds_mask &&
                  no_store_color_mask == cmd->merge_no_store_color_mask &&
                  store_none_color_mask == cmd->merge_store_none_color_mask &&
                  no_store_ds_mask == cmd->merge_no_store_ds_mask &&
                  store_none_ds_mask == cmd->merge_store_none_ds_mask;
         if (!resume)
            hk_cmd_render_merge_flush(cmd);
      } else {
         merge = hk_render_merge_begin(cmd, pRenderingInfo, raw_mask,
                                       raw_ds_mask, no_store_color_mask,
                                       store_none_color_mask, no_store_ds_mask,
                                       store_none_ds_mask);
         if (!merge) {
            hk_render_merge_trace(
               cmd->in_meta ? "begin: meta" : "begin: mismatch",
               pRenderingInfo->colorAttachmentCount,
               pRenderingInfo->colorAttachmentCount
                  ? pRenderingInfo->pColorAttachments[0].loadOp
                  : ~0ull);
            hk_cmd_render_merge_flush_why(cmd, NULL);
         }
      }
      /* If a surviving merge/resume still needs any decompression miss, flush
       * it BEFORE walking attachments so empty-VDM lowering invalidations take
       * effect before any hit is consumed and standalone deferred no-store
       * masks can skip unnecessary decompression.
       */
      if ((merge || resume) && (raw_mask || raw_ds_mask) &&
          !hk_feedback_all_raw(cmd, pRenderingInfo, raw_mask, raw_ds_mask)) {
         hk_cmd_render_merge_flush(cmd);
         merge = false;
         resume = false;
      }
      if (!merge && !resume) {
         /* Flushing an open merge makes this a standalone render pass:
          * recompute deferred no-store masks before decompression so deferred
          * prefer_raw attachments skip unnecessary decompression.
          */
         hk_recompute_standalone_masks(
            cmd, pRenderingInfo, &no_store_color_mask, &store_none_color_mask,
            &no_store_ds_mask, &store_none_ds_mask, &raw_mask, &raw_ds_mask);
      }
   }

   enum hk_feedback_decompress_result decomp = HK_FEEDBACK_HIT;
   if (raw_mask || raw_ds_mask) {
      decomp = hk_feedback_decompress(
         cmd, pRenderingInfo, raw_mask, raw_ds_mask,
         !(pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT));
      if (decomp == HK_FEEDBACK_ERR)
         return;
   }
   if (merge)
      hk_cmd_empty_barriers_flush(cmd, true);

   /* A continued render needs no dependency on itself, and a decompression
    * dispatch already emitted ALL_COMMANDS -> COMPUTE -> ALL_GRAPHICS.
    */
   cmd->sync_render_continuation =
      (pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT) != 0 && !resume &&
      decomp != HK_FEEDBACK_DECOMPRESSED;
   cmd->sync_render_stages = cmd->sync_scope ?: HK_SYNC_GRAPHICS;
   cmd->state.gfx.render_gen++;
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   memset(render, 0, sizeof(*render));
   cmd->rendering = true;
   render->meta_init_cancelled_mask = meta_init_cancelled_mask;
   render->raw_color_mask = raw_mask;
   render->no_store_color_mask = no_store_color_mask;
   render->store_none_color_mask = store_none_color_mask;
   render->no_store_ds_mask = no_store_ds_mask;
   render->store_none_ds_mask = store_none_ds_mask;
   render->feedback = cmd->vk.dynamic_graphics_state.feedback_loops != 0;

   render->flags = pRenderingInfo->flags;
   render->area = pRenderingInfo->renderArea;
   for (uint32_t i = 0; i < MIN2(pRenderingInfo->colorAttachmentCount, 32); i++) {
      if (pRenderingInfo->pColorAttachments[i].imageView &&
          !(no_store_color_mask & BITFIELD_BIT(i)) &&
          is_attachment_stored(&pRenderingInfo->pColorAttachments[i]))
         render->store_mask |= BITFIELD_BIT(i);
   }
   const VkRenderingAttachmentInfo *ds[2] = {
      pRenderingInfo->pDepthAttachment, pRenderingInfo->pStencilAttachment};
   for (unsigned i = 0; i < 2; ++i) {
      if (ds[i] && ds[i]->imageView) {
         if (!(no_store_ds_mask & BITFIELD_BIT(i)) &&
             is_attachment_stored(ds[i]))
            render->ds_store_mask |= BITFIELD_BIT(i);
         if (vk_image_layout_is_read_only(ds[i]->imageLayout,
               i ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT))
            render->ds_read_only |= BITFIELD_BIT(i);
      }
   }
   struct hk_inter_att_classify inter_classify;
   hk_render_classify_inter_merge_attachments(pRenderingInfo, &inter_classify);
   render->always_sample_mask = inter_classify.always_sample_mask;
   render->general_sample_mask = inter_classify.general_sample_mask;
   render->general_input_mask = inter_classify.general_input_mask;
   render->att_written_init = inter_classify.initial_written_any;
   render->clear_written_full_mask = inter_classify.initial_written_full;
   render->has_sampleable_layout = inter_classify.has_sampleable_layout;
   render->att_aliased = inter_classify.att_aliased;
   const VkRenderingAttachmentInfo *feedback_att[HK_MAX_RTS + 2] = {
      pRenderingInfo->pDepthAttachment, pRenderingInfo->pStencilAttachment};
   for (uint32_t i = 0; i < MIN2(pRenderingInfo->colorAttachmentCount, HK_MAX_RTS); i++)
      feedback_att[2 + i] = &pRenderingInfo->pColorAttachments[i];
   for (unsigned i = 0; i < ARRAY_SIZE(feedback_att); ++i) {
      if (hk_attachment_may_be_sampled(feedback_att[i]))
         render->feedback = true;
   }
   for (unsigned i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      if (!(raw_mask & BITFIELD_BIT(i)) &&
          !(no_store_color_mask & BITFIELD_BIT(i)))
         hk_feedback_invalidate_view(
            cmd,
            hk_image_view_from_handle(pRenderingInfo->pColorAttachments[i].imageView),
            VK_IMAGE_ASPECT_COLOR_BIT);
   }
   /* Compressed ZLS stores re-encode that aspect's tiles. */
   for (unsigned i = 0; i < 2; i++) {
      if (ds[i] && ds[i]->imageView &&
          !(raw_ds_mask & BITFIELD_BIT(i)) &&
          !(no_store_ds_mask & BITFIELD_BIT(i)))
         hk_feedback_invalidate_view(
            cmd, hk_image_view_from_handle(ds[i]->imageView),
            i ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT);
   }
   render->view_mask = pRenderingInfo->viewMask;
   render->layer_count = pRenderingInfo->layerCount;
   render->tilebuffer.nr_samples = 0;

   const uint32_t layer_count = render->view_mask
                                   ? util_last_bit(render->view_mask)
                                   : render->layer_count;

   render->color_att_count = pRenderingInfo->colorAttachmentCount;
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      hk_attachment_init(&render->color_att[i],
                         &pRenderingInfo->pColorAttachments[i]);
   }

   hk_attachment_init(&render->depth_att, pRenderingInfo->pDepthAttachment);
   hk_attachment_init(&render->stencil_att, pRenderingInfo->pStencilAttachment);

   for (uint32_t i = 0; i < render->color_att_count; i++) {
      hk_merge_render_iview(render, render->color_att[i].iview, false);
   }

   /* Track every attachment that may be written by either main or partial
    * EOT/ZLS stores (split or suspended renders also store DONT_CARE
    * attachments unless masked in no_store_*_mask). */
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      struct hk_image_view *view = render->color_att[i].iview;
      if (!view || (render->no_store_color_mask & BITFIELD_BIT(i)))
         continue;
      struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
      if (image->planes[view->planes[0].image_plane].layout.tiling ==
          AIL_TILING_LINEAR)
         render->linear_store = true;
      if (hk_image_view_may_be_read_as_image(view, view->vk.aspects))
         hk_render_note_image_store(render, NULL, view);
   }
   if (render->depth_att.iview &&
       !(render->no_store_ds_mask & BITFIELD_BIT(0)) &&
       hk_image_view_may_be_read_as_image(render->depth_att.iview,
                                          VK_IMAGE_ASPECT_DEPTH_BIT))
      hk_render_note_image_store(render, NULL, render->depth_att.iview);
   if (render->stencil_att.iview &&
       !(render->no_store_ds_mask & BITFIELD_BIT(1)) &&
       hk_image_view_may_be_read_as_image(render->stencil_att.iview,
                                          VK_IMAGE_ASPECT_STENCIL_BIT))
      hk_render_note_image_store(render, NULL, render->stencil_att.iview);

   hk_merge_render_iview(
      render, render->depth_att.iview ?: render->stencil_att.iview, true);

   /* Infer for attachmentless. samples is inferred at draw-time. */
   render->cr.width =
      MAX2(render->cr.width, render->area.offset.x + render->area.extent.width);

   render->cr.height = MAX2(render->cr.height,
                            render->area.offset.y + render->area.extent.height);

   if (!render->cr.zls_width) {
      render->cr.zls_width = render->cr.width;
      render->cr.zls_height = render->cr.height;
   }

   render->cr.layers = layer_count;

   /* Choose a tilebuffer layout given the framebuffer key */
   enum pipe_format formats[HK_MAX_RTS] = {0};
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      formats[i] = hk_format_to_pipe_format(render->color_att[i].vk_format);
   }

   render->tilebuffer = agx_build_tilebuffer_layout(
      formats, render->color_att_count, render->tilebuffer.nr_samples);

   const VkRenderingAttachmentLocationInfoKHR ral_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
      .colorAttachmentCount = pRenderingInfo->colorAttachmentCount,
   };
   vk_cmd_set_rendering_attachment_locations(&cmd->vk, &ral_info);

   hk_cmd_buffer_dirty_render_pass(cmd);

   /* incomplete_render_area gates process_empty_tiles (fast-clear must not
    * touch tiles outside renderArea or unset view_mask layers).
    * unaligned_render_area gates BG/ZLS RAM loads: when renderArea is aligned
    * to 32x32 tiles, no tile straddles the boundary, so LOAD_OP_CLEAR and
    * LOAD_OP_DONT_CARE do not need to reload prior contents from RAM.
    */
   const bool incomplete_render_area =
      render->area.offset.x > 0 || render->area.offset.y > 0 ||
      render->area.extent.width < render->cr.width ||
      render->area.extent.height < render->cr.height ||
      (render->view_mask &&
       render->view_mask != BITFIELD64_MASK(render->cr.layers));
   const bool unaligned_render_area = hk_render_area_unaligned(render);
   render->elided_partial_load =
      incomplete_render_area && !unaligned_render_area;
   render->unaligned_sampleable =
      render->has_sampleable_layout && unaligned_render_area;
   if (incomplete_render_area && hk_cond_render_applies(cmd))
      render->clear_written_full_mask = 0;

   perf_debug(cmd, "Rendering %ux%ux%u@%u %s%s%s", render->cr.width,
              render->cr.height, render->cr.layers,
              render->tilebuffer.nr_samples,
              render->view_mask ? " multiview" : "",
              incomplete_render_area ? " incomplete" : "",
              unaligned_render_area ? " unaligned" : "");

   if (!merge && !resume) {
      hk_apple9_prepare_hw_resolve(cmd, pRenderingInfo, incomplete_render_area);
      u_foreach_bit(i, render->hw_resolve_mask) {
         struct hk_image_view *rview = render->color_att[i].resolve_iview;
         const struct hk_image *rimg =
            container_of(rview->vk.image, struct hk_image, vk);
         if (rimg->planes[rview->planes[0].image_plane].layout.tiling ==
             AIL_TILING_LINEAR)
            render->linear_store = true;
         if (hk_image_view_may_be_read_as_image(rview, rview->vk.aspects))
            hk_render_note_image_store(render, NULL, rview);
         hk_feedback_invalidate_view(cmd, rview, VK_IMAGE_ASPECT_COLOR_BIT);
      }
   }

   render->cr.bg.main = hk_build_bg_eot(cmd, pRenderingInfo, false, false,
                                        unaligned_render_area);
   render->cr.bg.partial =
      hk_build_bg_eot(cmd, pRenderingInfo, false, true, unaligned_render_area);

   render->cr.eot.main =
      hk_build_bg_eot(cmd, pRenderingInfo, true, false, unaligned_render_area);
   render->cr.eot.partial =
      hk_build_bg_eot(cmd, pRenderingInfo, true, true, unaligned_render_area);

   render->cr.isp_bgobjvals = 0x300;

   const VkRenderingAttachmentInfo *attach_z = pRenderingInfo->pDepthAttachment;
   const VkRenderingAttachmentInfo *attach_s =
      pRenderingInfo->pStencilAttachment;

   struct ail_layout *z_layout = NULL, *s_layout = NULL;

   if (attach_z != NULL && attach_z != VK_NULL_HANDLE && attach_z->imageView) {
      struct hk_image_view *view = render->depth_att.iview;
      struct hk_image *image =
         container_of(view->vk.image, struct hk_image, vk);

      z_layout = &image->planes[0].layout;

      unsigned level = view->vk.base_mip_level;
      unsigned first_layer = view->vk.base_array_layer;

      const struct util_format_description *desc =
         util_format_description(hk_format_to_pipe_format(view->vk.format));

      assert(desc->format == PIPE_FORMAT_Z32_FLOAT ||
             desc->format == PIPE_FORMAT_Z16_UNORM ||
             desc->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT);

      render->cr.depth.buffer =
         hk_image_base_address(image, 0) +
         ail_get_layer_level_B(z_layout, first_layer, level);

      /* Main stride in pages */
      assert((z_layout->depth_px == 1 ||
              util_is_aligned(z_layout->layer_stride_B, AIL_PAGESIZE)) &&
             "Page aligned Z layers");

      unsigned stride_pages = z_layout->layer_stride_B / AIL_PAGESIZE;
      render->cr.depth.stride = ((stride_pages - 1) << 14) | 1;

      assert(z_layout->tiling != AIL_TILING_LINEAR && "must tile");

      if (z_layout->compressed) {
         render->cr.depth.meta =
            hk_image_base_address(image, 0) + z_layout->metadata_offset_B +
            (first_layer * z_layout->compression_layer_stride_B) +
            z_layout->level_offsets_compressed_B[level];

         /* Meta stride in cache lines */
         assert(util_is_aligned(z_layout->compression_layer_stride_B,
                                AIL_CACHELINE) &&
                "Cacheline aligned Z meta layers");

         unsigned stride_lines =
            z_layout->compression_layer_stride_B / AIL_CACHELINE;
         render->cr.depth.meta_stride = (stride_lines - 1) << 14;
      }

      float clear_depth = attach_z->clearValue.depthStencil.depth;

      if (z_layout->format == PIPE_FORMAT_Z16_UNORM) {
         render->cr.isp_bgobjdepth = _mesa_float_to_unorm(clear_depth, 16);
      } else {
         render->cr.isp_bgobjdepth = fui(clear_depth);
      }
   }

   if (attach_s != NULL && attach_s != VK_NULL_HANDLE && attach_s->imageView) {
      struct hk_image_view *view = render->stencil_att.iview;
      struct hk_image *image =
         container_of(view->vk.image, struct hk_image, vk);

      /* Stencil is always the last plane (possibly the only plane) */
      unsigned plane = image->plane_count - 1;
      s_layout = &image->planes[plane].layout;
      assert(s_layout->format == PIPE_FORMAT_S8_UINT);

      unsigned level = view->vk.base_mip_level;
      unsigned first_layer = view->vk.base_array_layer;

      render->cr.stencil.buffer =
         hk_image_base_address(image, plane) +
         ail_get_layer_level_B(s_layout, first_layer, level);

      /* Main stride in pages */
      assert((s_layout->depth_px == 1 ||
              util_is_aligned(s_layout->layer_stride_B, AIL_PAGESIZE)) &&
             "Page aligned S layers");
      unsigned stride_pages = s_layout->layer_stride_B / AIL_PAGESIZE;
      render->cr.stencil.stride = ((stride_pages - 1) << 14) | 1;

      if (s_layout->compressed) {
         render->cr.stencil.meta =
            hk_image_base_address(image, plane) + s_layout->metadata_offset_B +
            (first_layer * s_layout->compression_layer_stride_B) +
            s_layout->level_offsets_compressed_B[level];

         /* Meta stride in cache lines */
         assert(util_is_aligned(s_layout->compression_layer_stride_B,
                                AIL_CACHELINE) &&
                "Cacheline aligned S meta layers");

         unsigned stride_lines =
            s_layout->compression_layer_stride_B / AIL_CACHELINE;

         render->cr.stencil.meta_stride = (stride_lines - 1) << 14;
      }

      render->cr.isp_bgobjvals |= attach_s->clearValue.depthStencil.stencil & 0xff;
   }

   hk_pack_zls_control(&render->cr.zls_control, z_layout, s_layout, attach_z,
                       attach_s, unaligned_render_area, false, false, NULL,
                       no_store_ds_mask);

   hk_pack_zls_control(&render->cr.zls_control_partial, z_layout, s_layout,
                       attach_z, attach_s, unaligned_render_area, true, false,
                       NULL, no_store_ds_mask);

   const bool drop_stores = !(render->flags & VK_RENDERING_SUSPENDING_BIT);
   /* The first render pass of a chain decides its loads. */
   if (!resume && !merge) {
      render->chain_load[0] =
         attach_z && attach_z->imageView &&
         (attach_z->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || unaligned_render_area);
      render->chain_load[1] =
         attach_s && attach_s->imageView &&
         (attach_s->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || unaligned_render_area);
   } else {
      memcpy(render->chain_load, cmd->merge_chain_load, sizeof(render->chain_load));
   }
   hk_pack_zls_control(&render->zls_last, z_layout, s_layout, attach_z,
                       attach_s, unaligned_render_area, false, drop_stores,
                       (resume || merge) ? render->chain_load : NULL,
                       no_store_ds_mask);
   hk_pack_zls_control(&render->zls_partial_last, z_layout, s_layout, attach_z,
                       attach_s, unaligned_render_area, true, drop_stores,
                       (resume || merge) ? render->chain_load : NULL,
                       no_store_ds_mask);
   if (raw_ds_mask)
      hk_feedback_make_zs_raw(render, raw_ds_mask);

   /* If multiview is disabled, always read 0. If multiview is enabled,
    * hk_set_view_index will dirty the root each draw.
    */
   cmd->state.gfx.descriptors.root.draw.view_index = 0;
   cmd->state.gfx.descriptors.root_dirty = true;

   if (resume) {
      /* Same render pass instance: keep the open render's background and
       * load configuration; this pass's store operations apply at its end. */
      perf_debug(cmd, "Resuming the suspended render pass in its render");
      render->feedback |= cmd->merge_feedback;
      render->feedback_read_aspects |= cmd->merge_feedback_read_aspects;
      render->resumed = true;
      cmd->merge_cs->linear_store |= render->linear_store;
      cmd->merge_cs->inter_att_may_sample |= inter_classify.always_sample_mask;
      cmd->merge_cs->inter_att_written |= inter_classify.initial_written_any;
      cmd->merge_cs->inter_att_sampleable_layout |=
         inter_classify.has_sampleable_layout;
      cmd->merge_cs->inter_att_aliased |= inter_classify.att_aliased;
      if (memcmp(&render->area, &cmd->merge_area, sizeof(render->area)) != 0 ||
          render->unaligned_sampleable)
         cmd->merge_cs->inter_area_mixed = true;
      hk_cs_merge_written_images(cmd->merge_cs, render);
      hk_render_inherit_empty_clears(cmd);
      cmd->merge_cs = NULL;
      cmd->merge_empty = false;
      cmd->merge_suspended = false;
      hk_cmd_buffer_dirty_all(cmd);
      return;
   }

   if (render->flags & VK_RENDERING_RESUMING_BIT)
      return;

   if (merge) {
      /* Continue the open render. Its background program, made for the
       * first pass, loads or clears every tile it processes. */
      perf_debug(cmd, "Merging render pass into the previous render");
      /* The render's earlier passes may have read their attachments too. */
      render->feedback |= cmd->merge_feedback;
      render->merge_reach = cmd->merge_reach;
      cmd->merge_cs->linear_store |= render->linear_store;
      cmd->merge_cs->inter_att_may_sample |= inter_classify.always_sample_mask;
      cmd->merge_cs->inter_att_written |= inter_classify.initial_written_any;
      cmd->merge_cs->inter_att_sampleable_layout |=
         inter_classify.has_sampleable_layout;
      cmd->merge_cs->inter_att_aliased |= inter_classify.att_aliased;
      if (memcmp(&render->area, &cmd->merge_area, sizeof(render->area)) != 0 ||
          render->unaligned_sampleable)
         cmd->merge_cs->inter_area_mixed = true;
      hk_cs_merge_written_images(cmd->merge_cs, render);
      hk_render_inherit_empty_clears(cmd);
      cmd->merge_cs = NULL;
      cmd->merge_empty = false;
      hk_cmd_buffer_dirty_all(cmd);
      return;
   }

   /* The first control stream of the render pass is special since it gets
    * the clears. Create it and swap in the clear.
    */
   assert(!cmd->current_cs.gfx && "not already in a render pass");
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
   if (!cs)
      return;

   cs->cr.bg.main = render->cr.bg.main;
   cs->cr.zls_control = render->cr.zls_control;
   cs->linear_store = render->linear_store;
   cs->inter_att_may_sample = inter_classify.always_sample_mask;
   cs->inter_att_written = inter_classify.initial_written_any;
   cs->inter_att_sampleable_layout = inter_classify.has_sampleable_layout;
   cs->inter_area_mixed = render->unaligned_sampleable;
   cs->inter_att_aliased = inter_classify.att_aliased;
   hk_cs_merge_written_images(cs, render);
   cs->is_first_cs = true;

   /* Reordering barrier for post-gfx, in case we had any. */
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);

   /* hk_sync orders compute <-> graphics dependencies across streams via
    * explicit barriers. Only end an open compute stream here when fallback
    * sync is active or the stream carries a timestamp / HK_SYNC_ALL work
    * that this render must not delay or overtake.
    */
   if (cmd->sync_fallback ||
       (cmd->current_cs.cs &&
        (cmd->current_cs.cs->timestamp.end.handle ||
         cmd->current_cs.cs->sync_stages == HK_SYNC_ALL))) {
      hk_cs_end_hint(cmd, HK_CS_END_BEGIN_RENDER);
      hk_cmd_buffer_end_compute(cmd);
   }

   uint32_t clear_count = 0;
   VkClearAttachment clear_att[HK_MAX_RTS + 1];
   bool resolved_clear = false;
   const bool suspending = (render->flags & VK_RENDERING_SUSPENDING_BIT) != 0;

   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      const VkRenderingAttachmentInfo *att_info =
         &pRenderingInfo->pColorAttachments[i];
      if (att_info->imageView == VK_NULL_HANDLE ||
          att_info->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR)
         continue;

      clear_att[clear_count++] = (VkClearAttachment){
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = i,
         .clearValue = att_info->clearValue,
      };

      render->color_att[i].clear = !incomplete_render_area;

      static_assert(sizeof(render->color_att[i].clear_colour) ==
                    sizeof(att_info->clearValue));
      memcpy(render->color_att[i].clear_colour, &att_info->clearValue,
             sizeof(att_info->clearValue));

      resolved_clear |= suspending || is_attachment_stored(att_info);
   }

   clear_att[clear_count] = (VkClearAttachment){
      .aspectMask = 0,
   };

   if (attach_z && attach_z->imageView != VK_NULL_HANDLE &&
       attach_z->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_att[clear_count].aspectMask |= VK_IMAGE_ASPECT_DEPTH_BIT;
      clear_att[clear_count].clearValue.depthStencil.depth =
         attach_z->clearValue.depthStencil.depth;

      render->depth_att.clear = !incomplete_render_area;
      render->depth_att.clear_colour[0] =
         fui(attach_z->clearValue.depthStencil.depth);

      resolved_clear |= suspending || is_attachment_stored(attach_z);
   }

   if (attach_s != NULL && attach_s->imageView != VK_NULL_HANDLE &&
       attach_s->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_att[clear_count].aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
      clear_att[clear_count].clearValue.depthStencil.stencil =
         attach_s->clearValue.depthStencil.stencil;

      render->stencil_att.clear = !incomplete_render_area;
      render->stencil_att.clear_colour[1] =
         attach_s->clearValue.depthStencil.stencil;

      resolved_clear |= suspending || is_attachment_stored(attach_s);
   }

   if (clear_att[clear_count].aspectMask != 0)
      clear_count++;
   cs->inter_merge_no_clear = (clear_count == 0);

   if (clear_count > 0 && incomplete_render_area) {
      const VkClearRect clear_rect = {
         .rect = render->area,
         .baseArrayLayer = 0,
         .layerCount = render->view_mask ? 1 : render->layer_count,
      };

      hk_CmdClearAttachments(hk_cmd_buffer_to_handle(cmd), clear_count,
                             clear_att, 1, &clear_rect);
   } else {
      /* If a tile is empty, we do not want to process it, as the redundant
       * roundtrip of memory-->tilebuffer-->memory wastes a tremendous amount of
       * memory bandwidth. Any draw marks a tile as non-empty, so we only need
       * to process empty tiles if the background+EOT programs have a side
       * effect: a fast clear being stored, or a hardware EOT MSAA resolve.
       */
      cs->cr.process_empty_tiles =
         resolved_clear || render->hw_resolve_mask != 0;
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndRendering2KHR(VkCommandBuffer commandBuffer,
                       const VkRenderingEndInfoKHR *pRenderingEndInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   struct hk_rendering_state *render = &cmd->state.gfx.render;

   /* The last control stream of the render pass is special since it gets its
    * stores dropped (and runs any hardware EOT MSAA resolves). Swap it in.
    */
   struct hk_cs *cs = cmd->current_cs.gfx;
   if (render->hw_resolve_mask) {
      if (!cs)
         cs = hk_cmd_buffer_get_cs(cmd, false);
      if (cs) {
         cs->cr.process_empty_tiles = true;
         cs->linear_store |= render->linear_store;
         hk_cs_merge_written_images(cs, render);
      }
      u_foreach_bit(rt, render->hw_resolve_mask) {
         render->color_att[rt].resolve_mode = VK_RESOLVE_MODE_NONE;
      }
   }
   if (cs) {
      cs->feedback_color |= render->feedback;
      cs->inter_merge_end_ok = false;
      cs->cr.eot.main = (render->flags & VK_RENDERING_SUSPENDING_BIT)
                           ? render->cr.eot.partial : render->cr.eot.main;
      /* zls_last already preserves suspended stores. Its first-stream
       * loads must retain CLEAR; the partial control would force a load. */
      cs->cr.zls_control = cs->is_first_cs ? render->zls_last
                                           : render->zls_partial_last;
   }

   perf_debug(cmd, "End rendering");
   const bool suspend = hk_render_suspend_keeps_open(cmd, cs);
   const bool defer_empty =
      !suspend && hk_cmd_can_defer_empty_render(cmd, cs, render);
   if (!defer_empty && (suspend || hk_render_merge_end(cmd, cs))) {
      if (!suspend && cs) {
         cs->inter_merge_end_ok = true;
         cs->inter_elided_partial_load = render->elided_partial_load;
         cs->inter_store_mask = render->store_mask;
         cs->inter_ds_store_mask = render->ds_store_mask;
         cs->inter_raw_color_mask = render->raw_color_mask;
         cs->inter_raw_ds_mask = render->raw_ds_mask;
         cs->inter_no_store_color_mask = render->no_store_color_mask;
         cs->inter_no_store_ds_mask = render->no_store_ds_mask;
         cs->inter_area = render->area;
         cs->inter_key = cmd->merge_key;
      }
      cmd->merge_suspended = suspend;
      memcpy(cmd->merge_chain_load, render->chain_load,
             sizeof(cmd->merge_chain_load));
      /* Keep the render open for a following render pass to continue. */
      /* A continuing pass stores at least what the passes before it did, so
       * its mask covers the whole open render. */
      cmd->merge_store_mask = render->store_mask;
      cmd->merge_ds_store_mask = render->ds_store_mask;
      cmd->merge_raw_color_mask = render->raw_color_mask;
      cmd->merge_raw_ds_mask = render->raw_ds_mask;
      cmd->merge_no_store_color_mask = render->no_store_color_mask;
      cmd->merge_store_none_color_mask = render->store_none_color_mask;
      cmd->merge_no_store_ds_mask = render->no_store_ds_mask;
      cmd->merge_store_none_ds_mask = render->store_none_ds_mask;
      cmd->merge_feedback = render->feedback;
      cmd->merge_feedback_read_aspects = render->feedback_read_aspects;
      cmd->merge_elided_partial_load = render->elided_partial_load;
      cmd->merge_area = render->area;
      cmd->merge_reach = hk_merge_graphics_stages() | render->merge_reach;
      cmd->merge_cs = cs;
      /* A render without draws yet: keep its state for the empty-render
       * optimization in case nothing continues it. */
      cmd->merge_empty = !cs->stats.cmds;
      if (cmd->merge_empty) {
         if (!cmd->merge_empty_render)
            cmd->merge_empty_render = malloc(sizeof(*render));
         if (cmd->merge_empty_render) {
            memcpy(cmd->merge_empty_render, render, sizeof(*render));
         } else {
            cmd->merge_cs = NULL;
            cmd->merge_empty = false;
            hk_cs_end_hint(cmd, HK_CS_END_RENDER_PASS);
            hk_cmd_buffer_end_graphics(cmd);
         }
      }
      if (cmd->merge_cs) {
         /* Barriers before the next pass go ahead of the stream's first event. */
         cmd->merge_event = *util_dynarray_element(&cmd->sync_first_event, uint32_t,
                                                   cs->sync_id);
         assert(cmd->merge_event != HK_SYNC_NONE &&
                "a stream with draws has a sync event");
      }
   } else {
      if (cs) {
         /* Why this render is not kept open (diagnostic). */
         bool resolve = false;
         for (unsigned i = 0; i < render->color_att_count; ++i)
            resolve |= render->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE;
         hk_render_merge_trace(
            "end: ineligible",
            (render->depth_att.iview || render->stencil_att.iview) |
               resolve << 1 | cmd->sync_fallback << 2 |
               (cmd->current_cs.pre_gfx || cmd->current_cs.post_gfx) << 3 |
               !!cmd->tess_batch.draws << 4 |
               !!cmd->state.gfx.occlusion.active_count << 5 | cmd->in_meta << 6 |
               (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY) << 7 |
               !cs->stats.cmds << 8 | !render->color_att_count << 9,
            render->flags);
      }
      if (cs && !cs->end_reason)
         cs->end_reason = HK_CS_END_RENDER_PASS;
      hk_cs_end_hint(cmd, HK_CS_END_RENDER_PASS);
      hk_cmd_buffer_end_graphics(cmd);
   }

   bool need_resolve = false;

   /* Translate render state back to VK for meta */
   VkRenderingAttachmentInfo vk_color_att[HK_MAX_RTS];
   VkRenderingAttachmentFlagsInfoKHR vk_color_flags[HK_MAX_RTS];
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      if (render->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE)
         need_resolve = true;

      vk_color_flags[i] = (VkRenderingAttachmentFlagsInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
         .flags = render->color_att[i].flags,
      };
      vk_color_att[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .pNext = &vk_color_flags[i],
         .imageView = hk_image_view_to_handle(render->color_att[i].iview),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .resolveMode = render->color_att[i].resolve_mode,
         .resolveImageView =
            hk_image_view_to_handle(render->color_att[i].resolve_iview),
         .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
   }

   const VkRenderingAttachmentFlagsInfoKHR vk_depth_flags = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
      .flags = render->depth_att.flags,
   };
   const VkRenderingAttachmentInfo vk_depth_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = &vk_depth_flags,
      .imageView = hk_image_view_to_handle(render->depth_att.iview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = render->depth_att.resolve_mode,
      .resolveImageView =
         hk_image_view_to_handle(render->depth_att.resolve_iview),
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   if (render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE)
      need_resolve = true;

   const VkRenderingAttachmentFlagsInfoKHR vk_stencil_flags = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
      .flags = render->stencil_att.flags,
   };
   const VkRenderingAttachmentInfo vk_stencil_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = &vk_stencil_flags,
      .imageView = hk_image_view_to_handle(render->stencil_att.iview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = render->stencil_att.resolve_mode,
      .resolveImageView =
         hk_image_view_to_handle(render->stencil_att.resolve_iview),
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   if (render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE)
      need_resolve = true;

   const VkRenderingInfo vk_render = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = render->area,
      .layerCount = render->layer_count,
      .viewMask = render->view_mask,
      .colorAttachmentCount = render->color_att_count,
      .pColorAttachments = vk_color_att,
      .pDepthAttachment = &vk_depth_att,
      .pStencilAttachment = &vk_stencil_att,
   };

   if (render->flags & VK_RENDERING_SUSPENDING_BIT)
      need_resolve = false;

   memset(render, 0, sizeof(*render));
   cmd->rendering = false;

   if (need_resolve) {
      perf_debug(cmd, "Resolving render pass, colour store op %u",
                 vk_color_att[0].storeOp);

      hk_meta_resolve_rendering(cmd, &vk_render);
   }
}
