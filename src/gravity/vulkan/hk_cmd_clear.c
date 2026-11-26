/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "util/format/u_formats.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vulkan/vulkan_core.h"
#include "hk_cmd_buffer.h"
#include "layout.h"

#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_feedback.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "vk_format.h"
#include "vk_meta.h"

#include "libagx_dgc.h"
#include "libagx_shaders.h"

void
hk_clear_image(struct hk_cmd_buffer *cmd, struct hk_image *image,
               enum pipe_format view_format, const uint32_t *clear_value,
               const VkImageSubresourceRange *range, bool whole_3d)
{
   const uint32_t level_count =
      vk_image_subresource_level_count(&image->vk, range);

   /* Empty-render optimization also calls here directly, without meta_begin.
    * A fast clear writes solid compression metadata, so it ends raw storage.
    */
   hk_feedback_invalidate_range(cmd, image, range->baseMipLevel, level_count,
      range->baseArrayLayer, vk_image_subresource_layer_count(&image->vk, range));

   bool z = (range->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT);
   bool s = (range->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT);

   unsigned first_plane = (s && !z) ? 1 : 0;
   unsigned last_plane = s ? 1 : 0;

   if (image->plane_count == 1) {
      first_plane = 0;
      last_plane = 0;
   }

   for (unsigned plane = first_plane; plane <= last_plane; ++plane) {
      struct ail_layout *layout = &image->planes[plane].layout;
      perf_debug(cmd, "Image clear (%scompressed)",
                 layout->compressed ? "" : "un");

      for (uint32_t l = 0; l < level_count; l++) {
         const uint32_t level = range->baseMipLevel + l;

         const VkExtent3D level_extent =
            vk_image_mip_level_extent(&image->vk, level);

         uint32_t base_array_layer, layer_count;
         if (image->vk.image_type == VK_IMAGE_TYPE_3D && whole_3d) {
            base_array_layer = 0;
            layer_count = level_extent.depth;
         } else {
            base_array_layer = range->baseArrayLayer;
            layer_count = vk_image_subresource_layer_count(&image->vk, range);
         }

         enum pipe_format format = view_format ? view_format : layout->format;
         bool stencil = format == PIPE_FORMAT_S8_UINT;

         if (stencil) {
            format = PIPE_FORMAT_R8_UINT;
         } else if (format == PIPE_FORMAT_Z16_UNORM) {
            format = PIPE_FORMAT_R16_UNORM;
         } else if (format == PIPE_FORMAT_Z32_FLOAT) {
            format = PIPE_FORMAT_R32_FLOAT;
         }

         uint32_t c[4];
         uint32_t stencil_val[4] = {clear_value[1] & 0xff, 0, 0, 0};
         util_format_pack_rgba(format, c, stencil ? stencil_val : clear_value, 1);

         unsigned blocksize_B = util_format_get_blocksize(format);
         assert(util_is_power_of_two_nonzero(blocksize_B) && blocksize_B <= 16);

         /* Splat out to 128-bit */
         uint8_t *bytes = (uint8_t *)c;
         for (unsigned i = 1; i < 16; ++i) {
            bytes[i] = bytes[i % blocksize_B];
         }

         uint64_t address =
            image->planes[plane].addr +
            ail_get_layer_level_B(layout, base_array_layer, level);

         uint32_t size = ail_get_level_size_B(layout, level);

         assert((layout->layer_stride_B % 16) == 0 && "aligned");
         uint32_t layer_stride_uint4 = layout->layer_stride_B / 16;

         if (ail_is_level_logically_compressed(layout, level)) {
            assert((layout->compression_layer_stride_B % 16) == 0 && "aligned");
            uint32_t meta_layer_stride_tl =
               layout->compression_layer_stride_B / 8;

            uint64_t meta_addr =
               image->planes[plane].addr + layout->metadata_offset_B +
               (base_array_layer * layout->compression_layer_stride_B) +
               layout->level_offsets_compressed_B[level];

            uint32_t word = (uint32_t)ail_tile_mode_solid(format);

            struct agx_grid grid =
               agx_3d(ail_metadata_width_tl(layout, level),
                      ail_metadata_height_tl(layout, level), layer_count);

            struct ail_tile tilesize = layout->tilesize_el[level];

            libagx_fast_clear(cmd, grid, AGX_BARRIER_ALL, meta_addr, address,
                              grid.count[0], grid.count[1], tilesize.width_el,
                              tilesize.height_el, meta_layer_stride_tl,
                              layer_stride_uint4, util_logbase2(blocksize_B),
                              util_logbase2(layout->sample_count_sa), c[0],
                              c[1], c[2], c[3], word);
         } else {
            libagx_fill_uint4(cmd, agx_2d(DIV_ROUND_UP(size, 16), layer_count),
                              AGX_BARRIER_ALL, address, layer_stride_uint4,
                              c[0], c[1], c[2], c[3]);
         }
      }
   }
}

/* On devices with fragment-barrier deferral, execute renderable 2D single-mip
 * single-layer image clears on VDM rather than CDM so they do not erect a
 * VDM -> CDM -> VDM fence that blocks pre-rasterization overlap.
 */
static bool
hk_try_clear_image_vdm(struct hk_cmd_buffer *cmd, struct hk_image *image,
                       const VkImageSubresourceRange *range,
                       const VkClearValue *clear_value, bool is_depth_stencil)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!(dev->dev.params.features & DRM_ASAHI_FEATURE_FRAGMENT_BARRIER))
      return false;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || cmd->rendering)
      return false;
   if (image->vk.image_type != VK_IMAGE_TYPE_2D)
      return false;
   if (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                 VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT |
                                 VK_IMAGE_CREATE_EXTENDED_USAGE_BIT))
      return false;

   const uint32_t level_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   if (level_count != 1 || layer_count != 1)
      return false;

   const VkExtent3D extent =
      vk_image_mip_level_extent(&image->vk, range->baseMipLevel);
   if (extent.width == 0 || extent.height == 0 ||
       extent.width > 16384 || extent.height > 16384)
      return false;

   VkFormatFeatureFlags2 feats = hk_get_image_format_features(
      hk_device_physical(dev), image->vk.format, image->vk.tiling);
   const VkImageAspectFlags aspects = range->aspectMask & image->vk.aspects;
   if (!aspects)
      return false;

   if (is_depth_stencil) {
      if (!(image->vk.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
          !(feats & VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT) ||
          !vk_format_is_depth_or_stencil(image->vk.format))
         return false;
      /* ZLS enables compression from the whole-image flag; keep small mips
       * without allocated compression metadata on the per-level CDM path. */
      if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
         const struct ail_layout *z = &image->planes[0].layout;
         if (z->compressed &&
             !ail_is_level_logically_compressed(z, range->baseMipLevel))
            return false;
      }
      if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
         const struct ail_layout *s = &image->planes[image->plane_count - 1].layout;
         if (s->compressed &&
             !ail_is_level_logically_compressed(s, range->baseMipLevel))
            return false;
      }
   } else {
      if (image->plane_count != 1 ||
          aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
          !(image->vk.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
          !(feats & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT))
         return false;
      const struct ail_layout *c = &image->planes[0].layout;
      if (c->tiling == AIL_TILING_LINEAR)
         return false;
      if (c->compressed &&
          !ail_is_level_logically_compressed(c, range->baseMipLevel))
         return false;
   }

   const VkImageViewUsageCreateInfo view_usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
      .usage = is_depth_stencil ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &view_usage,
      .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
      .image = hk_image_to_handle(image),
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = image->vk.format,
      .subresourceRange = {
         .aspectMask = aspects,
         .baseMipLevel = range->baseMipLevel,
         .levelCount = 1,
         .baseArrayLayer = range->baseArrayLayer,
         .layerCount = 1,
      },
   };
   VkImageView view = VK_NULL_HANDLE;
   if (vk_meta_create_image_view(&cmd->vk, &dev->meta, &view_info, &view) !=
       VK_SUCCESS)
      return false;

   /* Verify the image view actually has a valid Apple9 render store descriptor
    * (e.g. rejects linear images whose row pitch exceeds the PBE limit) so we
    * fall back cleanly to CDM instead of recording an error in BeginRendering. */
   if (!is_depth_stencil) {
      VK_FROM_HANDLE(hk_image_view, iview, view);
      if (!iview->apple9_render[0].store_valid)
         return false;
   }

   VkRenderingAttachmentInfo color_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue = *clear_value,
   };
   VkRenderingAttachmentInfo ds_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue = *clear_value,
   };
   VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {
         .offset = {0, 0},
         .extent = {extent.width, extent.height},
      },
      .layerCount = 1,
      .colorAttachmentCount = is_depth_stencil ? 0 : 1,
      .pColorAttachments = is_depth_stencil ? NULL : &color_att,
      .pDepthAttachment =
         (is_depth_stencil && (aspects & VK_IMAGE_ASPECT_DEPTH_BIT)) ? &ds_att : NULL,
      .pStencilAttachment =
         (is_depth_stencil && (aspects & VK_IMAGE_ASPECT_STENCIL_BIT)) ? &ds_att : NULL,
   };

   const bool saved_in_meta = cmd->in_meta;
   const VkImageAspectFlags saved_feedback =
      cmd->vk.dynamic_graphics_state.feedback_loops;
   cmd->in_meta = true;
   cmd->vk.dynamic_graphics_state.feedback_loops = 0;

   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &rendering);
   hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);

   cmd->vk.dynamic_graphics_state.feedback_loops = saved_feedback;
   cmd->in_meta = saved_in_meta;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdClearColorImage(VkCommandBuffer commandBuffer, VkImage _image,
                      VkImageLayout imageLayout,
                      const VkClearColorValue *pColor, uint32_t rangeCount,
                      const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_cmd_flush_empty_clears(cmd);
   VK_FROM_HANDLE(hk_image, image, _image);

   unsigned saved_scope = cmd->sync_scope;
   VkPipelineStageFlags2 saved_move = cmd->merge_move_stage;
   cmd->sync_scope = HK_SYNC_TRANSFER;
   cmd->merge_move_stage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_2_CLEAR_BIT;

   VkClearValue clear_value = {.color = *pColor};
   for (uint32_t r = 0; r < rangeCount; r++) {
      if (hk_try_clear_image_vdm(cmd, image, &pRanges[r], &clear_value, false))
         continue;
      hk_clear_image(cmd, image, PIPE_FORMAT_NONE, pColor->uint32, &pRanges[r],
                     true /* whole 3D */);
   }

   cmd->merge_move_stage = saved_move;
   cmd->sync_scope = saved_scope;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdClearDepthStencilImage(VkCommandBuffer commandBuffer, VkImage _image,
                             VkImageLayout imageLayout,
                             const VkClearDepthStencilValue *pDepthStencil,
                             uint32_t rangeCount,
                             const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_cmd_flush_empty_clears(cmd);
   VK_FROM_HANDLE(hk_image, image, _image);

   unsigned saved_scope = cmd->sync_scope;
   VkPipelineStageFlags2 saved_move = cmd->merge_move_stage;
   cmd->sync_scope = HK_SYNC_TRANSFER;
   cmd->merge_move_stage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_2_CLEAR_BIT;

   VkClearValue clear_value = {.depthStencil = *pDepthStencil};
   for (uint32_t r = 0; r < rangeCount; r++) {
      if (hk_try_clear_image_vdm(cmd, image, &pRanges[r], &clear_value, true))
         continue;
      uint32_t colour[4] = {fui(pDepthStencil->depth), pDepthStencil->stencil};
      hk_clear_image(cmd, image, PIPE_FORMAT_NONE, colour, &pRanges[r],
                     true /* whole 3D */);
   }

   cmd->merge_move_stage = saved_move;
   cmd->sync_scope = saved_scope;
}
