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

#include "hk_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_feedback.h"

#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "vk_format.h"
#include "vk_synchronization.h"
#include "vk_util.h"

static bool hk_cmd_try_defer_clear_image(struct hk_cmd_buffer *cmd,
                                         struct hk_image *image,
                                         VkImageLayout image_layout,
                                         const VkClearValue *clear_value,
                                         VkImageAspectFlags allowed_aspects,
                                         uint32_t range_count,
                                         const VkImageSubresourceRange *ranges);
static void hk_cmd_cancel_pending_clear_range(struct hk_cmd_buffer *cmd,
                                              const struct hk_image *image,
                                              const VkImageSubresourceRange *range,
                                              bool restore_meta_init);
static void hk_cmd_flush_pending_clears_for_image_aspects(
   struct hk_cmd_buffer *cmd, const struct hk_image *image,
   VkImageAspectFlags aspects, unsigned extra_dst_stages);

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
   hk_feedback_invalidate_range(cmd, image, range->aspectMask,
      range->baseMipLevel, level_count, range->baseArrayLayer,
      vk_image_subresource_layer_count(&image->vk, range));

   unsigned first_plane, last_plane;
   if (range->aspectMask ==
       (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
      first_plane = 0;
      last_plane = image->plane_count - 1;
   } else {
      first_plane = last_plane =
         hk_image_aspects_to_plane(image, range->aspectMask);
   }
   assert(last_plane < image->plane_count);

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
         uint32_t masked_val[4];
         const uint32_t *pack_src = clear_value;
         if (stencil) {
            masked_val[0] = clear_value[1] & 0xff;
            masked_val[1] = masked_val[2] = masked_val[3] = 0;
            pack_src = masked_val;
         } else if (util_format_is_pure_integer(format)) {
            /* Vulkan mandates low-bit truncation for UINT clears and leaves
             * out-of-range SINT values unspecified; narrow both rather than
             * letting util_format_pack_rgba() saturate (preserving all
             * representable SINT values and wrapping overflow consistently). */
            const struct util_format_description *desc =
               util_format_description(format);
            assert(desc->layout == UTIL_FORMAT_LAYOUT_PLAIN);
            for (unsigned i = 0; i < 4; ++i) {
               unsigned swz = desc->swizzle[i];
               uint32_t val = clear_value[i];
               if (swz < desc->nr_channels) {
                  const struct util_format_channel_description *ch =
                     &desc->channel[swz];
                  if (ch->size > 0 && ch->size < 32) {
                     if (ch->type == UTIL_FORMAT_TYPE_SIGNED)
                        val = (uint32_t)(int32_t)util_mask_sign_extend(val, ch->size);
                     else if (ch->type == UTIL_FORMAT_TYPE_UNSIGNED)
                        val &= BITFIELD_MASK(ch->size);
                  }
               }
               masked_val[i] = val;
            }
            pack_src = masked_val;
         }
         util_format_pack_rgba(format, c, pack_src, 1);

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

VKAPI_ATTR void VKAPI_CALL
hk_CmdClearColorImage(VkCommandBuffer commandBuffer, VkImage _image,
                      VkImageLayout imageLayout,
                      const VkClearColorValue *pColor, uint32_t rangeCount,
                      const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_cmd_flush_empty_clears(cmd);
   VK_FROM_HANDLE(hk_image, image, _image);

   if (unlikely(cmd->pending_clears.size)) {
      VkImageAspectFlags aspects = 0;
      for (uint32_t r = 0; r < rangeCount; r++) {
         aspects |= pRanges[r].aspectMask;
         hk_cmd_cancel_pending_clear_range(cmd, image, &pRanges[r], true);
      }
      hk_cmd_flush_pending_clears_for_image_aspects(cmd, image, aspects,
                                                    HK_SYNC_TRANSFER);
   }

   VkClearValue clear_value = {0};
   clear_value.color = *pColor;
   if (hk_cmd_try_defer_clear_image(cmd, image, imageLayout, &clear_value,
                                    VK_IMAGE_ASPECT_COLOR_BIT, rangeCount,
                                    pRanges))
      return;

   if (unlikely(cmd->pending_meta_inits.size)) {
      for (uint32_t r = 0; r < rangeCount; r++)
         hk_cmd_cancel_meta_init_range(cmd, image, &pRanges[r]);
      hk_cmd_flush_meta_inits_for_image(cmd, image, HK_SYNC_TRANSFER);
   }

   unsigned saved_scope = cmd->sync_scope;
   VkPipelineStageFlags2 saved_move = cmd->merge_move_stage;
   cmd->sync_scope = HK_SYNC_TRANSFER;
   cmd->merge_move_stage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_2_CLEAR_BIT;

   for (uint32_t r = 0; r < rangeCount; r++) {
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

   if (unlikely(cmd->pending_clears.size)) {
      VkImageAspectFlags aspects = 0;
      for (uint32_t r = 0; r < rangeCount; r++) {
         aspects |= pRanges[r].aspectMask;
         hk_cmd_cancel_pending_clear_range(cmd, image, &pRanges[r], true);
      }
      hk_cmd_flush_pending_clears_for_image_aspects(cmd, image, aspects,
                                                    HK_SYNC_TRANSFER);
   }

   VkClearValue clear_value = {0};
   clear_value.depthStencil = *pDepthStencil;
   if (hk_cmd_try_defer_clear_image(cmd, image, imageLayout, &clear_value,
                                    VK_IMAGE_ASPECT_DEPTH_BIT |
                                       VK_IMAGE_ASPECT_STENCIL_BIT,
                                    rangeCount, pRanges))
      return;

   if (unlikely(cmd->pending_meta_inits.size)) {
      for (uint32_t r = 0; r < rangeCount; r++)
         hk_cmd_cancel_meta_init_range(cmd, image, &pRanges[r]);
      hk_cmd_flush_meta_inits_for_image(cmd, image, HK_SYNC_TRANSFER);
   }

   unsigned saved_scope = cmd->sync_scope;
   VkPipelineStageFlags2 saved_move = cmd->merge_move_stage;
   cmd->sync_scope = HK_SYNC_TRANSFER;
   cmd->merge_move_stage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_2_CLEAR_BIT;

   for (uint32_t r = 0; r < rangeCount; r++) {
      uint32_t colour[4] = {fui(pDepthStencil->depth), pDepthStencil->stencil};
      hk_clear_image(cmd, image, PIPE_FORMAT_NONE, colour, &pRanges[r],
                     true /* whole 3D */);
   }

   cmd->merge_move_stage = saved_move;
   cmd->sync_scope = saved_scope;
}

/* Apple AGX lossless compression metadata does not treat all-zero (0x00) bytes
 * as uncompressed or solid for any format (valid uncompressed modes are
 * 0x1f/0x3f/0x7f/0xff and solid modes are 0x60/0x01/0x03/0x07), and aliased or
 * reused VkDeviceMemory may contain stale metadata from a prior image.
 *
 * When a compressed image transitions from VK_IMAGE_LAYOUT_UNDEFINED and is
 * only partially written (e.g., an unaligned or partial renderArea where
 * background nir_txf reloads boundary tiles, or linear sampling across a
 * subrect edge), untouched tiles decode invalid 0x00/stale metadata as garbage
 * (such as bright magenta on R16G16B16A16_UNORM).
 *
 * Record compressed UNDEFINED transitions lazily and cancel them with zero GPU
 * work when a full-image write (full-screen LOAD_OP_CLEAR + STORE_OP_STORE,
 * full-screen resolve target, or vkCmdClear*Image) overwrites every tile in
 * RAM. Full-screen LOAD_OP_CLEAR + STORE_OP_DONT_CARE skips flushing before
 * that pass (every tile is cleared in tile memory without reading RAM) while
 * keeping the pending entry intact so any later reuse or vkEndCommandBuffer()
 * still initializes RAM metadata. Aliasable images (ALIAS_BIT, sparse,
 * external) may alias VkBuffers in the same VkDeviceMemory, so they are
 * flushed before memory/buffer barriers, buffer writes, and compute dispatches
 * (and immediately marked readable if their UNDEFINED barrier grants
 * shader/memory write access) while still eliding an immediately following
 * full-screen clear. Otherwise flush with libagx_fast_clear(0) so both
 * metadata (solid mode) and the 8 solid-color slots per 16x16 tile decode
 * cleanly to zero even across frame-to-frame UNDEFINED reuse of previously
 * compressed bodies or aliased memory.
 */
static bool
hk_image_is_aliasable(const struct hk_image *image)
{
   return (image->vk.create_flags & (VK_IMAGE_CREATE_ALIAS_BIT |
                                     VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                     VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) != 0 ||
          image->has_unsafe_alias || image->vk.external_handle_types != 0;
}

static uint8_t
hk_image_aspect_plane_mask(const struct hk_image *image,
                           VkImageAspectFlags aspects)
{
   if (image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      return ((aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? BITFIELD_BIT(0) : 0) |
             ((aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? BITFIELD_BIT(1) : 0);
   }
   if (aspects & (VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT |
                  VK_IMAGE_ASPECT_PLANE_2_BIT)) {
      uint8_t mask = 0;
      if (aspects & VK_IMAGE_ASPECT_PLANE_0_BIT)
         mask |= BITFIELD_BIT(0);
      if (aspects & VK_IMAGE_ASPECT_PLANE_1_BIT)
         mask |= BITFIELD_BIT(1);
      if (aspects & VK_IMAGE_ASPECT_PLANE_2_BIT)
         mask |= BITFIELD_BIT(2);
      return mask & BITFIELD_MASK(image->plane_count);
   }
   return BITFIELD_MASK(image->plane_count);
}

static bool
hk_image_range_has_compressed_level(const struct hk_image *image,
                                    VkImageAspectFlags aspects,
                                    uint32_t base_level, uint32_t level_count)
{
   uint8_t plane_mask = hk_image_aspect_plane_mask(image, aspects);
   u_foreach_bit(plane, plane_mask) {
      const struct ail_layout *layout = &image->planes[plane].layout;
      if (!layout->compressed || !image->planes[plane].addr)
         continue;
      for (uint32_t l = 0; l < level_count; ++l) {
         if (ail_is_level_logically_compressed(layout, base_level + l))
            return true;
      }
   }
   return false;
}

static bool
hk_layout_is_write_only(VkImageLayout layout)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      return true;
   default:
      return false;
   }
}

void
hk_cmd_record_undefined_meta_init(struct hk_cmd_buffer *cmd,
                                  const VkImageMemoryBarrier2 *b)
{
   if (cmd->rendering || cmd->in_meta ||
       b->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED ||
       b->newLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
       b->newLayout == VK_IMAGE_LAYOUT_PREINITIALIZED)
      return;

   VK_FROM_HANDLE(hk_image, image, b->image);
   const VkImageSubresourceRange *r = &b->subresourceRange;
   const uint32_t level_count =
      vk_image_subresource_level_count(&image->vk, r);
   if (!level_count ||
       !hk_image_range_has_compressed_level(image, r->aspectMask,
                                            r->baseMipLevel, level_count))
      return;

   const uint32_t base_layer =
      image->vk.image_type == VK_IMAGE_TYPE_3D ? 0 : r->baseArrayLayer;
   const uint32_t layer_count =
      image->vk.image_type == VK_IMAGE_TYPE_3D
         ? image->vk.extent.depth
         : vk_image_subresource_layer_count(&image->vk, r);
   if (!layer_count)
      return;

   const unsigned src_stages = hk_sync_stage_mask(b->srcStageMask, true);
   const unsigned dst_stages =
      hk_sync_stage_mask(b->dstStageMask, false) ?: HK_SYNC_ALL;
   const bool allow_read =
      !hk_layout_is_write_only(b->newLayout) ||
      (hk_image_is_aliasable(image) &&
       (b->dstAccessMask & (VK_ACCESS_2_SHADER_WRITE_BIT |
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                            VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0);

   util_dynarray_foreach(&cmd->pending_meta_inits, struct hk_pending_meta_init, e) {
      if (e->image == image && e->base_level == r->baseMipLevel &&
          e->level_count == level_count && e->base_layer == base_layer &&
          e->layer_count == layer_count) {
         e->aspects |= r->aspectMask;
         e->src_stages |= src_stages;
         e->dst_stages |= dst_stages;
         e->allow_read |= allow_read;
         return;
      }
   }

   struct hk_pending_meta_init *slot = util_dynarray_grow(
      &cmd->pending_meta_inits, struct hk_pending_meta_init, 1);
   if (!slot) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   *slot = (struct hk_pending_meta_init){
      .image = image,
      .aspects = r->aspectMask,
      .base_level = r->baseMipLevel,
      .level_count = level_count,
      .base_layer = base_layer,
      .layer_count = layer_count,
      .src_stages = src_stages,
      .dst_stages = dst_stages,
      .allow_read = allow_read,
   };
}

void
hk_cmd_propagate_meta_init_barrier(struct hk_cmd_buffer *cmd,
                                   unsigned src_stages, unsigned dst_stages)
{
   if (!cmd->pending_meta_inits.size || !src_stages || !dst_stages)
      return;

   util_dynarray_foreach(&cmd->pending_meta_inits, struct hk_pending_meta_init, e) {
      if (e->dst_stages & src_stages)
         e->dst_stages |= dst_stages;
   }
}

static void
hk_emit_compressed_meta_init(struct hk_cmd_buffer *cmd,
                             const struct hk_pending_meta_init *e)
{
   struct hk_image *image = e->image;
   uint8_t plane_mask = hk_image_aspect_plane_mask(image, e->aspects);
   u_foreach_bit(plane, plane_mask) {
      struct ail_layout *layout = &image->planes[plane].layout;
      if (!layout->compressed || !image->planes[plane].addr)
         continue;

      unsigned blocksize_B = util_format_get_blocksize(layout->format);
      assert(util_is_power_of_two_nonzero(blocksize_B) && blocksize_B <= 16);
      assert((layout->layer_stride_B % 16) == 0 && "aligned");
      assert((layout->compression_layer_stride_B % 16) == 0 && "aligned");

      uint32_t layer_stride_uint4 = layout->layer_stride_B / 16;
      uint32_t meta_layer_stride_tl = layout->compression_layer_stride_B / 8;
      uint32_t word = (uint32_t)ail_tile_mode_solid(layout->format);

      for (uint32_t l = 0; l < e->level_count; ++l) {
         uint32_t level = e->base_level + l;
         if (!ail_is_level_logically_compressed(layout, level))
            continue;

         uint32_t base_layer =
            image->vk.image_type == VK_IMAGE_TYPE_3D ? 0 : e->base_layer;
         uint32_t layer_count = image->vk.image_type == VK_IMAGE_TYPE_3D
                                   ? u_minify(layout->depth_px, level)
                                   : e->layer_count;

         uint64_t address =
            image->planes[plane].addr +
            ail_get_layer_level_B(layout, base_layer, level);
         uint64_t meta_addr =
            image->planes[plane].addr + layout->metadata_offset_B +
            (uint64_t)base_layer * layout->compression_layer_stride_B +
            layout->level_offsets_compressed_B[level];

         struct agx_grid grid =
            agx_3d(ail_metadata_width_tl(layout, level),
                   ail_metadata_height_tl(layout, level), layer_count);
         struct ail_tile tilesize = layout->tilesize_el[level];

         libagx_fast_clear(cmd, grid, AGX_BARRIER_ALL, meta_addr, address,
                           grid.count[0], grid.count[1], tilesize.width_el,
                           tilesize.height_el, meta_layer_stride_tl,
                           layer_stride_uint4, util_logbase2(blocksize_B),
                           util_logbase2(layout->sample_count_sa), 0, 0, 0, 0,
                           word);
      }
   }
}

static bool
hk_meta_init_matches_image_aspect(const struct hk_pending_meta_init *e,
                                  const struct hk_image *image,
                                  VkImageAspectFlags aspect)
{
   if (e->image == image) {
      return (hk_image_aspect_plane_mask(image, e->aspects) &
              hk_image_aspect_plane_mask(image, aspect)) != 0;
   }
   return hk_feedback_images_alias(e->image, image);
}

static bool
hk_meta_init_is_active_attachment(const struct hk_cmd_buffer *cmd,
                                  const struct hk_pending_meta_init *e)
{
   if (!cmd->rendering)
      return false;

   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   for (uint32_t i = 0; i < render->color_att_count; ++i) {
      if (render->color_att[i].iview &&
          hk_meta_init_matches_image_aspect(
             e, container_of(render->color_att[i].iview->vk.image,
                             struct hk_image, vk),
             VK_IMAGE_ASPECT_COLOR_BIT))
         return true;
   }
   if (render->depth_att.iview &&
       hk_meta_init_matches_image_aspect(
          e, container_of(render->depth_att.iview->vk.image,
                          struct hk_image, vk),
          VK_IMAGE_ASPECT_DEPTH_BIT))
      return true;
   if (render->stencil_att.iview &&
       hk_meta_init_matches_image_aspect(
          e, container_of(render->stencil_att.iview->vk.image,
                          struct hk_image, vk),
          VK_IMAGE_ASPECT_STENCIL_BIT))
      return true;
   return false;
}

typedef bool (*hk_meta_init_match_fn)(const struct hk_pending_meta_init *e,
                                      const void *ctx);

static void
hk_flush_meta_inits_filtered(struct hk_cmd_buffer *cmd,
                             hk_meta_init_match_fn match, const void *ctx,
                             unsigned extra_dst_stages)
{
   if (!cmd->pending_meta_inits.size)
      return;

   if (unlikely(cmd->deferred_rt_barriers.size)) {
      bool any_match = false;
      util_dynarray_foreach(&cmd->pending_meta_inits,
                            struct hk_pending_meta_init, e) {
         if (!(cmd->rendering && hk_meta_init_is_active_attachment(cmd, e)) &&
             match(e, ctx)) {
            any_match = true;
            break;
         }
      }
      if (!any_match)
         return;
      hk_cmd_render_merge_flush(cmd);
   }

   struct util_dynarray to_flush = UTIL_DYNARRAY_INIT;
   struct hk_pending_meta_init *entries = cmd->pending_meta_inits.data;
   unsigned count = util_dynarray_num_elements(&cmd->pending_meta_inits,
                                               struct hk_pending_meta_init);
   unsigned kept = 0;
   for (unsigned i = 0; i < count; ++i) {
      /* Never clobber an active render-pass attachment (e.g. a full-screen
       * LOAD_OP_CLEAR + STORE_OP_DONT_CARE attachment kept pending across the
       * pass) on an in-pass barrier.
       */
      if (!(cmd->rendering &&
            hk_meta_init_is_active_attachment(cmd, &entries[i])) &&
          match(&entries[i], ctx)) {
         struct hk_pending_meta_init *dst =
            util_dynarray_grow(&to_flush, struct hk_pending_meta_init, 1);
         if (!dst) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            entries[kept++] = entries[i];
            continue;
         }
         *dst = entries[i];
      } else {
         if (kept != i)
            entries[kept] = entries[i];
         kept++;
      }
   }
   cmd->pending_meta_inits.size = kept * sizeof(struct hk_pending_meta_init);

   if (!to_flush.size) {
      util_dynarray_fini(&to_flush);
      return;
   }

   unsigned pre_src = 0;
   unsigned post_dst = extra_dst_stages;
   util_dynarray_foreach(&to_flush, struct hk_pending_meta_init, e) {
      pre_src |= e->src_stages;
      post_dst |= e->dst_stages ?: HK_SYNC_ALL;
   }

   hk_cmd_render_merge_flush(cmd);
   if (cmd->current_cs.cs) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_compute(cmd);
   }
   if (pre_src)
      hk_cmd_sync_internal_barrier(cmd, pre_src, HK_SYNC_TRANSFER);

   unsigned saved_scope = cmd->sync_scope;
   VkPipelineStageFlags2 saved_move = cmd->merge_move_stage;
   cmd->sync_scope = HK_SYNC_TRANSFER;
   cmd->merge_move_stage = 0;

   util_dynarray_foreach(&to_flush, struct hk_pending_meta_init, e) {
      hk_emit_compressed_meta_init(cmd, e);
   }

   cmd->merge_move_stage = saved_move;
   cmd->sync_scope = saved_scope;

   if (cmd->current_cs.cs) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_compute(cmd);
   }
   hk_cmd_sync_internal_barrier(cmd, HK_SYNC_TRANSFER, post_dst);

   util_dynarray_fini(&to_flush);
}

static bool
hk_meta_init_matches_image(const struct hk_pending_meta_init *e,
                           const void *ctx)
{
   const struct hk_image *image = ctx;
   return e->image == image || hk_feedback_images_alias(e->image, image);
}

static bool
hk_meta_init_matches_image_alias(const struct hk_pending_meta_init *e,
                                 const void *ctx)
{
   const struct hk_image *image = ctx;
   return hk_feedback_images_alias(e->image, image);
}

static bool
hk_meta_init_matches_aliasable(const struct hk_pending_meta_init *e,
                               const void *ctx)
{
   (void)ctx;
   return hk_image_is_aliasable(e->image);
}

static bool
hk_meta_init_matches_buffer(const struct hk_pending_meta_init *e,
                            const void *ctx)
{
   if (hk_image_is_aliasable(e->image))
      return true;

   const struct hk_buffer *buf = ctx;
   if (!buf)
      return false;
   if (buf->va && !buf->apple9_index_va)
      return true;

   unsigned p_count = MAX2(e->image->plane_count, 1u);
   if (buf->apple9_index_va) {
      if (!buf->va_bind_bo_key)
         return false;
      for (unsigned p = 0; p < p_count; ++p) {
         if (e->image->planes[p].va_bind_bo_key == buf->va_bind_bo_key)
            return true;
      }
      return false;
   }

   const uint64_t b0 = buf->vk.device_address;
   if (!b0 || !buf->vk.size)
      return false;
   const uint64_t b1 =
      buf->vk.size > UINT64_MAX - b0 ? UINT64_MAX : b0 + buf->vk.size;
   for (unsigned p = 0; p < p_count; ++p) {
      const struct hk_image_plane *pl = &e->image->planes[p];
      if (!pl->addr)
         continue;
      uint64_t a0 = pl->addr;
      uint64_t a1 = pl->layout.size_B > UINT64_MAX - a0
                       ? UINT64_MAX
                       : a0 + pl->layout.size_B;
      if (pl->layout.size_B == 0 || (a0 < b1 && b0 < a1))
         return true;
   }
   return false;
}

static bool
hk_meta_init_matches_readable(const struct hk_pending_meta_init *e,
                              const void *ctx)
{
   (void)ctx;
   return e->allow_read || hk_image_is_aliasable(e->image);
}

static bool
hk_meta_init_matches_all(const struct hk_pending_meta_init *e, const void *ctx)
{
   (void)e;
   (void)ctx;
   return true;
}

void
hk_cmd_flush_meta_inits_for_image(struct hk_cmd_buffer *cmd,
                                  const struct hk_image *image,
                                  unsigned extra_dst_stages)
{
   if (unlikely(cmd->pending_meta_inits.size) && image)
      hk_flush_meta_inits_filtered(cmd, hk_meta_init_matches_image, image,
                                   extra_dst_stages);
}

void
hk_cmd_flush_meta_inits_for_image_aliases(struct hk_cmd_buffer *cmd,
                                          const struct hk_image *image,
                                          unsigned extra_dst_stages)
{
   if (unlikely(cmd->pending_meta_inits.size) && image)
      hk_flush_meta_inits_filtered(cmd, hk_meta_init_matches_image_alias, image,
                                   extra_dst_stages);
}

void
hk_cmd_flush_meta_inits_aliasable(struct hk_cmd_buffer *cmd,
                                  unsigned extra_dst_stages)
{
   if (unlikely(cmd->pending_meta_inits.size))
      hk_flush_meta_inits_filtered(cmd, hk_meta_init_matches_aliasable, NULL,
                                   extra_dst_stages);
}

void
hk_cmd_flush_meta_inits_for_buffer(struct hk_cmd_buffer *cmd,
                                   const struct hk_buffer *buffer,
                                   unsigned extra_dst_stages)
{
   if (unlikely(cmd->pending_meta_inits.size))
      hk_flush_meta_inits_filtered(cmd, hk_meta_init_matches_buffer, buffer,
                                   extra_dst_stages);
}

void
hk_cmd_flush_meta_inits_readable(struct hk_cmd_buffer *cmd,
                                 unsigned extra_dst_stages)
{
   if (unlikely(cmd->pending_meta_inits.size))
      hk_flush_meta_inits_filtered(cmd, hk_meta_init_matches_readable, NULL,
                                   extra_dst_stages);
}

void
hk_cmd_flush_all_meta_inits(struct hk_cmd_buffer *cmd,
                            unsigned extra_dst_stages)
{
   if (unlikely(cmd->pending_meta_inits.size))
      hk_flush_meta_inits_filtered(cmd, hk_meta_init_matches_all, NULL,
                                   extra_dst_stages);
}

static void
hk_compact_pending_meta_inits(struct hk_cmd_buffer *cmd)
{
   struct hk_pending_meta_init *entries = cmd->pending_meta_inits.data;
   unsigned count = util_dynarray_num_elements(&cmd->pending_meta_inits,
                                               struct hk_pending_meta_init);
   unsigned kept = 0;
   for (unsigned i = 0; i < count; ++i) {
      if (entries[i].aspects &&
          hk_image_range_has_compressed_level(entries[i].image,
                                              entries[i].aspects,
                                              entries[i].base_level,
                                              entries[i].level_count)) {
         if (kept != i)
            entries[kept] = entries[i];
         kept++;
      }
   }
   cmd->pending_meta_inits.size = kept * sizeof(struct hk_pending_meta_init);
}

void
hk_cmd_cancel_meta_init_range(struct hk_cmd_buffer *cmd,
                              const struct hk_image *image,
                              const VkImageSubresourceRange *range)
{
   if (!cmd->pending_meta_inits.size)
      return;

   const uint32_t level_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t base_layer =
      image->vk.image_type == VK_IMAGE_TYPE_3D ? 0 : range->baseArrayLayer;
   const uint32_t layer_count =
      image->vk.image_type == VK_IMAGE_TYPE_3D
         ? image->vk.extent.depth
         : vk_image_subresource_layer_count(&image->vk, range);

   util_dynarray_foreach(&cmd->pending_meta_inits, struct hk_pending_meta_init, e) {
      if (e->image != image)
         continue;
      if (range->baseMipLevel > e->base_level ||
          range->baseMipLevel + level_count < e->base_level + e->level_count)
         continue;
      if (image->vk.image_type != VK_IMAGE_TYPE_3D &&
          (base_layer > e->base_layer ||
           base_layer + layer_count < e->base_layer + e->layer_count))
         continue;
      e->aspects &= ~range->aspectMask;
   }
   hk_compact_pending_meta_inits(cmd);
}

static bool
hk_cancel_rendering_view_meta_init(struct hk_cmd_buffer *cmd,
                                   const VkRenderingInfo *info,
                                   VkImageView iview_handle,
                                   VkImageAspectFlags aspect,
                                   uint32_t layer_count)
{
   if (iview_handle == VK_NULL_HANDLE)
      return false;

   VK_FROM_HANDLE(hk_image_view, view, iview_handle);
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   if (aspect == VK_IMAGE_ASPECT_COLOR_BIT && image->plane_count > 1)
      return false;

   const uint32_t level = view->vk.base_mip_level;
   const VkExtent3D ext = vk_image_mip_level_extent(&image->vk, level);
   if (info->renderArea.offset.x != 0 || info->renderArea.offset.y != 0 ||
       info->renderArea.extent.width < ext.width ||
       info->renderArea.extent.height < ext.height)
      return false;

   bool cancelled = false;
   util_dynarray_foreach(&cmd->pending_meta_inits, struct hk_pending_meta_init, e) {
      if (e->image != image || e->level_count != 1 || e->base_level != level)
         continue;
      if (image->vk.image_type == VK_IMAGE_TYPE_3D) {
         if (info->viewMask || view->vk.base_array_layer != 0 ||
             layer_count < ext.depth)
            continue;
      } else if (info->viewMask) {
         if (e->layer_count > 32 ||
             view->vk.base_array_layer != e->base_layer ||
             info->viewMask != BITFIELD_MASK(e->layer_count))
            continue;
      } else {
         if (view->vk.base_array_layer > e->base_layer ||
             view->vk.base_array_layer + layer_count <
                e->base_layer + e->layer_count)
            continue;
      }
      if (e->aspects & aspect) {
         e->aspects &= ~aspect;
         cancelled = true;
      }
   }
   return cancelled;
}

static bool
hk_cancel_rendering_att_meta_init(struct hk_cmd_buffer *cmd,
                                  const VkRenderingInfo *info,
                                  const VkRenderingAttachmentInfo *att,
                                  VkImageAspectFlags aspect,
                                  uint32_t layer_count)
{
   if (!att || att->imageView == VK_NULL_HANDLE)
      return false;

   /* On a full-screen renderArea, LOAD_OP_CLEAR + STORE_OP_STORE never reloads
    * prior RAM contents and writes every tile to RAM (process_empty_tiles is
    * set). STORE_OP_DONT_CARE drops EOT/ZLS stores (including MSAA sources
    * with HW EOT resolve), leaving RAM metadata uninitialized; keep those
    * entries pending (skipping the flush before this pass) so any later reuse
    * or vkEndCommandBuffer() still initializes RAM metadata cleanly.
    * A full-screen resolve writes every tile of resolveImageView to RAM.
    */
   bool cancelled = false;
   if (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
       att->storeOp == VK_ATTACHMENT_STORE_OP_STORE) {
      cancelled = hk_cancel_rendering_view_meta_init(cmd, info, att->imageView,
                                                     aspect, layer_count);
   }
   if (att->resolveMode != VK_RESOLVE_MODE_NONE &&
       att->resolveImageView != VK_NULL_HANDLE) {
      hk_cancel_rendering_view_meta_init(cmd, info, att->resolveImageView,
                                         aspect, layer_count);
   }
   return cancelled;
}

struct hk_rendering_meta_init_ctx {
   const VkRenderingInfo *info;
   bool full_screen;
};

static bool
hk_att_skips_pre_render_meta_init(const struct hk_pending_meta_init *e,
                                  const VkRenderingAttachmentInfo *att,
                                  const struct hk_image *img,
                                  VkImageAspectFlags aspect, bool full_screen)
{
   return e->image == img && full_screen &&
          att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
          att->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
          (hk_image_aspect_plane_mask(img, e->aspects) &
           hk_image_aspect_plane_mask(img, aspect)) != 0;
}

static bool
hk_meta_init_matches_att(const struct hk_pending_meta_init *e,
                         const VkRenderingAttachmentInfo *att,
                         VkImageAspectFlags aspect, bool full_screen)
{
   if (!att || att->imageView == VK_NULL_HANDLE)
      return false;

   VK_FROM_HANDLE(hk_image_view, v, att->imageView);
   const struct hk_image *img = container_of(v->vk.image, struct hk_image, vk);
   if (hk_meta_init_matches_image_aspect(e, img, aspect) &&
       !hk_att_skips_pre_render_meta_init(e, att, img, aspect, full_screen))
      return true;

   if (att->resolveMode != VK_RESOLVE_MODE_NONE &&
       att->resolveImageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image_view, rv, att->resolveImageView);
      const struct hk_image *rimg =
         container_of(rv->vk.image, struct hk_image, vk);
      if (hk_meta_init_matches_image_aspect(e, rimg, aspect))
         return true;
   }
   return false;
}

static bool
hk_meta_init_matches_rendering(const struct hk_pending_meta_init *e,
                               const void *ctx)
{
   if (e->allow_read)
      return true;

   const struct hk_rendering_meta_init_ctx *rctx = ctx;
   const VkRenderingInfo *info = rctx->info;
   for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
      if (hk_meta_init_matches_att(e, &info->pColorAttachments[i],
                                   VK_IMAGE_ASPECT_COLOR_BIT,
                                   rctx->full_screen))
         return true;
   }
   if (hk_meta_init_matches_att(e, info->pDepthAttachment,
                                VK_IMAGE_ASPECT_DEPTH_BIT, rctx->full_screen))
      return true;
   if (hk_meta_init_matches_att(e, info->pStencilAttachment,
                                VK_IMAGE_ASPECT_STENCIL_BIT, rctx->full_screen))
      return true;
   return false;
}

static void
hk_mark_skipped_rendering_att_meta_init(struct hk_cmd_buffer *cmd,
                                        const VkRenderingAttachmentInfo *att,
                                        VkImageAspectFlags aspect)
{
   if (!att || att->imageView == VK_NULL_HANDLE ||
       att->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR ||
       att->storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE)
      return;

   VK_FROM_HANDLE(hk_image_view, v, att->imageView);
   const struct hk_image *img = container_of(v->vk.image, struct hk_image, vk);
   util_dynarray_foreach(&cmd->pending_meta_inits, struct hk_pending_meta_init,
                         e) {
      if (hk_att_skips_pre_render_meta_init(e, att, img, aspect, true))
         e->src_stages |= HK_SYNC_FRAGMENT;
   }
}

void
hk_cmd_prepare_rendering_meta_inits_ex(struct hk_cmd_buffer *cmd,
                                       const VkRenderingInfo *info,
                                       uint16_t *cancelled_mask_out)
{
   if (!cmd->pending_meta_inits.size)
      return;

   uint32_t cr_width = info->renderArea.offset.x + info->renderArea.extent.width;
   uint32_t cr_height =
      info->renderArea.offset.y + info->renderArea.extent.height;
   const uint32_t layer_count =
      info->viewMask ? util_last_bit(info->viewMask) : info->layerCount;

   for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
      VkImageView iv = info->pColorAttachments[i].imageView;
      if (iv == VK_NULL_HANDLE)
         continue;
      VK_FROM_HANDLE(hk_image_view, v, iv);
      cr_width = MAX2(cr_width, u_minify(v->vk.image->extent.width,
                                         v->vk.base_mip_level));
      cr_height = MAX2(cr_height, u_minify(v->vk.image->extent.height,
                                           v->vk.base_mip_level));
   }
   const VkRenderingAttachmentInfo *ds[2] = {info->pDepthAttachment,
                                             info->pStencilAttachment};
   for (unsigned i = 0; i < 2; ++i) {
      if (!ds[i] || ds[i]->imageView == VK_NULL_HANDLE)
         continue;
      VK_FROM_HANDLE(hk_image_view, v, ds[i]->imageView);
      cr_width = MAX2(cr_width, u_minify(v->vk.image->extent.width,
                                         v->vk.base_mip_level));
      cr_height = MAX2(cr_height, u_minify(v->vk.image->extent.height,
                                           v->vk.base_mip_level));
   }

   const bool incomplete_render_area =
      info->renderArea.offset.x > 0 || info->renderArea.offset.y > 0 ||
      info->renderArea.extent.width < cr_width ||
      info->renderArea.extent.height < cr_height ||
      (info->viewMask && info->viewMask != BITFIELD64_MASK(layer_count));
   const bool full_screen =
      !(info->flags &
        (VK_RENDERING_RESUMING_BIT | VK_RENDERING_SUSPENDING_BIT)) &&
      !incomplete_render_area;

   if (full_screen) {
      uint16_t mask = 0;
      for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
         if (hk_cancel_rendering_att_meta_init(cmd, info,
                                               &info->pColorAttachments[i],
                                               VK_IMAGE_ASPECT_COLOR_BIT,
                                               layer_count) &&
             i < HK_MAX_RTS)
            mask |= BITFIELD_BIT(i);
      }
      if (hk_cancel_rendering_att_meta_init(cmd, info, info->pDepthAttachment,
                                            VK_IMAGE_ASPECT_DEPTH_BIT,
                                            layer_count))
         mask |= BITFIELD_BIT(HK_MAX_RTS);
      if (hk_cancel_rendering_att_meta_init(cmd, info, info->pStencilAttachment,
                                            VK_IMAGE_ASPECT_STENCIL_BIT,
                                            layer_count))
         mask |= BITFIELD_BIT(HK_MAX_RTS + 1);
      if (cancelled_mask_out)
         *cancelled_mask_out |= mask;
      hk_compact_pending_meta_inits(cmd);
   }

   const struct hk_rendering_meta_init_ctx rctx = {
      .info = info,
      .full_screen = full_screen,
   };
   hk_flush_meta_inits_filtered(cmd, hk_meta_init_matches_rendering, &rctx,
                                HK_SYNC_FRAGMENT);

   /* Any entry kept pending across a full-screen LOAD_OP_CLEAR +
    * STORE_OP_DONT_CARE pass must wait on this pass's fragment/attachment work
    * (e.g. mid-pass partial stores or SW resolve reads) before a later flush
    * writes its metadata/body via CDM.
    */
   if (full_screen && cmd->pending_meta_inits.size) {
      for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
         hk_mark_skipped_rendering_att_meta_init(cmd, &info->pColorAttachments[i],
                                                 VK_IMAGE_ASPECT_COLOR_BIT);
      }
      hk_mark_skipped_rendering_att_meta_init(cmd, info->pDepthAttachment,
                                              VK_IMAGE_ASPECT_DEPTH_BIT);
      hk_mark_skipped_rendering_att_meta_init(cmd, info->pStencilAttachment,
                                              VK_IMAGE_ASPECT_STENCIL_BIT);
   }
}

void
hk_cmd_prepare_rendering_meta_inits(struct hk_cmd_buffer *cmd,
                                    const VkRenderingInfo *info)
{
   hk_cmd_prepare_rendering_meta_inits_ex(cmd, info, NULL);
}

/* Intra-command-buffer pending clears: defer standalone full-subresource
 * vkCmdClear*Image and drawless clear-only render passes so a subsequent
 * full-screen render pass on the same subresource can fold them directly into
 * tile LOAD_OP_CLEAR (avoiding both a standalone CDM fast-clear dispatch and
 * the cross-engine CDM <-> VDM barrier), or cancel them outright if overwritten
 * or discarded. Any unconsumed clear is flushed via CDM before conflicting
 * reads/writes, partial renders, non-attachment transitions, events,
 * timestamps, or command-buffer end.
 */
static_assert(offsetof(VkClearDepthStencilValue, depth) == 0 &&
                 offsetof(VkClearDepthStencilValue, stencil) == 4 &&
                 sizeof(VkClearValue) == 16,
              "VkClearValue matches hk_clear_image clear_value layout");

static bool
hk_layout_is_strict_attachment(VkImageLayout layout,
                               VkImageAspectFlagBits aspect)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      return aspect == VK_IMAGE_ASPECT_COLOR_BIT;
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
      return aspect == VK_IMAGE_ASPECT_DEPTH_BIT ||
             aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
      return aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
      return aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
      return aspect == VK_IMAGE_ASPECT_COLOR_BIT ||
             aspect == VK_IMAGE_ASPECT_DEPTH_BIT ||
             aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   default:
      return false;
   }
}

static bool
hk_layout_is_strict_attachment_or_transfer_dst(VkImageLayout layout,
                                               VkImageAspectFlagBits aspect)
{
   return layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ||
          hk_layout_is_strict_attachment(layout, aspect);
}

static bool
hk_pending_clear_image_eligible(const struct hk_image *image,
                                VkImageAspectFlagBits aspect)
{
   if (!image || hk_image_is_aliasable(image) ||
       image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       image->vk.image_type == VK_IMAGE_TYPE_3D)
      return false;
   if (aspect == VK_IMAGE_ASPECT_COLOR_BIT && image->plane_count > 1)
      return false;

   unsigned plane = hk_image_aspects_to_plane(image, aspect);
   if (plane >= image->plane_count)
      return false;
   const struct hk_image_plane *pl = &image->planes[plane];
   return pl->addr != 0 && pl->layout.tiling != AIL_TILING_LINEAR;
}

static bool
hk_pending_clear_images_overlap(const struct hk_image *a,
                                const struct hk_image *b)
{
   if (a == b || hk_feedback_images_alias(a, b))
      return true;
   unsigned pa_count = MAX2(a->plane_count, 1u);
   unsigned pb_count = MAX2(b->plane_count, 1u);
   for (unsigned p = 0; p < pa_count; ++p) {
      uint64_t a0 = a->planes[p].addr;
      uint64_t a_sz = a->planes[p].layout.size_B;
      if (!a0 || !a_sz)
         continue;
      uint64_t a1 = a_sz > UINT64_MAX - a0 ? UINT64_MAX : a0 + a_sz;
      for (unsigned q = 0; q < pb_count; ++q) {
         uint64_t b0 = b->planes[q].addr;
         uint64_t b_sz = b->planes[q].layout.size_B;
         if (!b0 || !b_sz)
            continue;
         uint64_t b1 = b_sz > UINT64_MAX - b0 ? UINT64_MAX : b0 + b_sz;
         if (a0 < b1 && b0 < a1)
            return true;
      }
   }
   return false;
}

static bool
hk_pending_clear_overlaps_merge_cs(const struct hk_cmd_buffer *cmd,
                                   const struct hk_image *image)
{
   if (!cmd->merge_cs)
      return false;
   for (unsigned i = 0; i < HK_MAX_RTS + 2; ++i) {
      const struct vk_image *target = cmd->merge_key.image[i];
      if (!target)
         continue;
      const struct hk_image *t = container_of(target, struct hk_image, vk);
      if (hk_pending_clear_images_overlap(t, image))
         return true;
   }
   return false;
}

/* Any pending UNDEFINED metadata init on this image/aspect that is NOT
 * completely covered by this single pending clear (or that aliases image, or
 * leaves another aspect on the same physical plane pending) must be flushed
 * before deferring the clear so a later meta-init flush cannot overwrite the
 * cleared pixels with zero.
 */
static bool
hk_pending_clear_has_meta_init_conflict(const struct hk_cmd_buffer *cmd,
                                        const struct hk_image *image,
                                        VkImageAspectFlagBits aspect,
                                        VkImageAspectFlags rng_aspects,
                                        uint32_t level, uint32_t base_layer,
                                        uint32_t layer_count)
{
   if (!cmd->pending_meta_inits.size)
      return false;

   uint8_t clear_planes = hk_image_aspect_plane_mask(image, aspect);
   util_dynarray_foreach(&cmd->pending_meta_inits, struct hk_pending_meta_init,
                         e) {
      if (hk_feedback_images_alias(e->image, image))
         return true;
      if (e->image != image)
         continue;
      if (!(hk_image_aspect_plane_mask(image, e->aspects) & clear_planes))
         continue;
      VkImageAspectFlags remaining = e->aspects & ~rng_aspects;
      if (remaining &&
          (hk_image_aspect_plane_mask(image, remaining) & clear_planes))
         return true;
      if (e->level_count != 1 || e->base_level != level ||
          e->base_layer < base_layer ||
          e->base_layer + e->layer_count > base_layer + layer_count)
         return true;
   }
   return false;
}

static bool
hk_pending_clear_absorb_meta_init(struct hk_cmd_buffer *cmd,
                                  const struct hk_image *image,
                                  VkImageAspectFlagBits aspect, uint32_t level,
                                  uint32_t base_layer, uint32_t layer_count,
                                  unsigned *src_stages_out)
{
   if (!cmd->pending_meta_inits.size)
      return false;

   bool absorbed = false;
   unsigned src_stages = 0;
   util_dynarray_foreach(&cmd->pending_meta_inits, struct hk_pending_meta_init,
                         e) {
      if (e->image != image || !(e->aspects & aspect) || e->level_count != 1 ||
          e->base_level != level || e->base_layer < base_layer ||
          e->base_layer + e->layer_count > base_layer + layer_count)
         continue;
      e->aspects &= ~aspect;
      src_stages |= e->src_stages;
      absorbed = true;
   }
   if (absorbed) {
      hk_compact_pending_meta_inits(cmd);
      *src_stages_out |= src_stages;
   }
   return absorbed &&
          hk_image_range_has_compressed_level(image, aspect, level, 1);
}

static void
hk_pending_clear_restore_meta_init(struct hk_cmd_buffer *cmd,
                                   const struct hk_pending_clear *e)
{
   if (!e->needs_meta_init ||
       !hk_image_range_has_compressed_level(e->image, e->aspect, e->level, 1))
      return;

   struct hk_pending_meta_init *slot =
      util_dynarray_grow(&cmd->pending_meta_inits,
                         struct hk_pending_meta_init, 1);
   if (!slot) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   *slot = (struct hk_pending_meta_init){
      .image = e->image,
      .aspects = e->aspect,
      .base_level = e->level,
      .level_count = 1,
      .base_layer = e->base_layer,
      .layer_count = e->layer_count,
      .src_stages = e->meta_init_src | e->clear_scope,
      .dst_stages = e->post_dst ?: HK_SYNC_ALL,
      .allow_read = e->allow_read,
   };
}

static bool
hk_pending_clear_overlaps_range(const struct hk_pending_clear *e,
                                const struct hk_image *image,
                                const VkImageSubresourceRange *range)
{
   if (e->image != image || !(range->aspectMask & e->aspect))
      return false;
   uint32_t level_count = vk_image_subresource_level_count(&image->vk, range);
   if (e->level < range->baseMipLevel ||
       e->level >= range->baseMipLevel + level_count)
      return false;
   uint32_t layer_count = vk_image_subresource_layer_count(&image->vk, range);
   return e->base_layer < range->baseArrayLayer + layer_count &&
          range->baseArrayLayer < e->base_layer + e->layer_count;
}

static bool
hk_pending_clear_covered_by_range(const struct hk_pending_clear *e,
                                  const struct hk_image *image,
                                  const VkImageSubresourceRange *range)
{
   if (e->image != image || !(range->aspectMask & e->aspect))
      return false;
   uint32_t level_count = vk_image_subresource_level_count(&image->vk, range);
   if (e->level < range->baseMipLevel ||
       e->level >= range->baseMipLevel + level_count)
      return false;
   uint32_t layer_count = vk_image_subresource_layer_count(&image->vk, range);
   return range->baseArrayLayer <= e->base_layer &&
          range->baseArrayLayer + layer_count >= e->base_layer + e->layer_count;
}

static void
hk_cmd_cancel_pending_clear_range(struct hk_cmd_buffer *cmd,
                                  const struct hk_image *image,
                                  const VkImageSubresourceRange *range,
                                  bool restore_meta_init)
{
   if (!cmd->pending_clears.size)
      return;

   struct hk_pending_clear *entries = cmd->pending_clears.data;
   unsigned count = util_dynarray_num_elements(&cmd->pending_clears,
                                               struct hk_pending_clear);
   unsigned kept = 0;
   for (unsigned i = 0; i < count; ++i) {
      if (!hk_pending_clear_covered_by_range(&entries[i], image, range)) {
         if (kept != i)
            entries[kept] = entries[i];
         kept++;
      } else if (restore_meta_init) {
         hk_pending_clear_restore_meta_init(cmd, &entries[i]);
      }
   }
   cmd->pending_clears.size = kept * sizeof(struct hk_pending_clear);
}

typedef bool (*hk_pending_clear_match_fn)(const struct hk_pending_clear *e,
                                          const void *ctx);

static void
hk_flush_pending_clears_filtered(struct hk_cmd_buffer *cmd,
                                 hk_pending_clear_match_fn match,
                                 const void *ctx, unsigned extra_dst_stages)
{
   if (!cmd->pending_clears.size)
      return;

   if (unlikely(cmd->deferred_rt_barriers.size)) {
      bool any_match = false;
      util_dynarray_foreach(&cmd->pending_clears, struct hk_pending_clear, e) {
         if (match(e, ctx)) {
            any_match = true;
            break;
         }
      }
      if (!any_match)
         return;
      hk_cmd_render_merge_flush(cmd);
   }

   struct util_dynarray to_flush = UTIL_DYNARRAY_INIT;
   struct hk_pending_clear *entries = cmd->pending_clears.data;
   unsigned count = util_dynarray_num_elements(&cmd->pending_clears,
                                               struct hk_pending_clear);
   unsigned kept = 0;
   for (unsigned i = 0; i < count; ++i) {
      if (match(&entries[i], ctx)) {
         struct hk_pending_clear *dst =
            util_dynarray_grow(&to_flush, struct hk_pending_clear, 1);
         if (!dst) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            entries[kept++] = entries[i];
            continue;
         }
         *dst = entries[i];
      } else {
         if (kept != i)
            entries[kept] = entries[i];
         kept++;
      }
   }
   cmd->pending_clears.size = kept * sizeof(struct hk_pending_clear);

   if (!to_flush.size) {
      util_dynarray_fini(&to_flush);
      return;
   }

   unsigned work_scope = 0;
   unsigned pre_src = 0;
   unsigned post_dst = extra_dst_stages;
   util_dynarray_foreach(&to_flush, struct hk_pending_clear, e) {
      work_scope |= e->clear_scope;
      if (e->from_empty_vdm)
         pre_src |= e->clear_scope;
      post_dst |= e->post_dst;
   }

   hk_cmd_render_merge_flush(cmd);
   if (cmd->current_cs.cs &&
       (pre_src || cmd->current_cs.cs->sync_stages != work_scope ||
        hk_cs_is_behind_other(cmd, cmd->current_cs.cs))) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_compute(cmd);
   }
   if (pre_src)
      hk_cmd_sync_internal_barrier(cmd, pre_src, work_scope);

   unsigned saved_scope = cmd->sync_scope;
   VkPipelineStageFlags2 saved_move = cmd->merge_move_stage;
   cmd->sync_scope = work_scope;
   cmd->merge_move_stage = 0;

   util_dynarray_foreach(&to_flush, struct hk_pending_clear, e) {
      VkImageSubresourceRange range = {
         .aspectMask = e->aspect,
         .baseMipLevel = e->level,
         .levelCount = 1,
         .baseArrayLayer = e->base_layer,
         .layerCount = e->layer_count,
      };
      hk_cmd_cancel_meta_init_range(cmd, e->image, &range);

      enum pipe_format view_format = PIPE_FORMAT_NONE;
      if (e->from_empty_vdm) {
         VkFormat fmt = e->format;
         if (e->aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
            fmt = vk_format_depth_only(fmt);
         else if (e->aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
            fmt = vk_format_stencil_only(fmt);
         view_format = vk_format_to_pipe_format(fmt);
      }

      hk_clear_image(cmd, e->image, view_format, e->clear_value.color.uint32,
                     &range, false);
   }

   cmd->merge_move_stage = saved_move;
   cmd->sync_scope = saved_scope;

   if (post_dst) {
      if (cmd->current_cs.cs) {
         hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
         hk_cmd_buffer_end_compute(cmd);
      }
      hk_cmd_sync_internal_barrier(cmd, work_scope, post_dst);
   }

   util_dynarray_fini(&to_flush);
}

struct hk_pending_clear_image_aspect_ctx {
   const struct hk_image *image;
   VkImageAspectFlags aspects;
};

static bool
hk_pending_clear_matches_image_aspects(const struct hk_pending_clear *e,
                                       const void *ctx)
{
   const struct hk_pending_clear_image_aspect_ctx *ictx = ctx;
   if (hk_feedback_images_alias(e->image, ictx->image))
      return true;
   if (e->image != ictx->image)
      return false;
   return (hk_image_aspect_plane_mask(ictx->image, e->aspect) &
           hk_image_aspect_plane_mask(ictx->image, ictx->aspects)) != 0;
}

static void
hk_cmd_flush_pending_clears_for_image_aspects(struct hk_cmd_buffer *cmd,
                                              const struct hk_image *image,
                                              VkImageAspectFlags aspects,
                                              unsigned extra_dst_stages)
{
   if (unlikely(cmd->pending_clears.size) && image && aspects) {
      const struct hk_pending_clear_image_aspect_ctx ictx = {
         .image = image,
         .aspects = aspects,
      };
      hk_flush_pending_clears_filtered(
         cmd, hk_pending_clear_matches_image_aspects, &ictx, extra_dst_stages);
   }
}

static bool
hk_pending_clear_matches_image(const struct hk_pending_clear *e,
                               const void *ctx)
{
   const struct hk_image *image = ctx;
   return e->image == image || hk_feedback_images_alias(e->image, image);
}

static bool
hk_pending_clear_matches_buffer(const struct hk_pending_clear *e,
                                const void *ctx)
{
   const struct hk_buffer *buf = ctx;
   if (!buf)
      return false;
   if (buf->va && !buf->apple9_index_va)
      return true;

   unsigned p_count = MAX2(e->image->plane_count, 1u);
   if (buf->apple9_index_va) {
      if (!buf->va_bind_bo_key)
         return false;
      for (unsigned p = 0; p < p_count; ++p) {
         if (e->image->planes[p].va_bind_bo_key == buf->va_bind_bo_key)
            return true;
      }
      return false;
   }

   const uint64_t b0 = buf->vk.device_address;
   if (!b0 || !buf->vk.size)
      return false;
   const uint64_t b1 =
      buf->vk.size > UINT64_MAX - b0 ? UINT64_MAX : b0 + buf->vk.size;
   for (unsigned p = 0; p < p_count; ++p) {
      const struct hk_image_plane *pl = &e->image->planes[p];
      if (!pl->addr)
         continue;
      uint64_t a0 = pl->addr;
      uint64_t a1 = pl->layout.size_B > UINT64_MAX - a0
                       ? UINT64_MAX
                       : a0 + pl->layout.size_B;
      if (pl->layout.size_B == 0 || (a0 < b1 && b0 < a1))
         return true;
   }
   return false;
}

static bool
hk_pending_clear_matches_readable(const struct hk_pending_clear *e,
                                  const void *ctx)
{
   (void)ctx;
   return e->allow_read;
}

static bool
hk_pending_clear_matches_dep_stages(const struct hk_pending_clear *e,
                                    const void *ctx)
{
   const unsigned stages = *(const unsigned *)ctx;
   return (e->dep_stages & stages) != 0;
}

static bool
hk_pending_clear_matches_all(const struct hk_pending_clear *e, const void *ctx)
{
   (void)e;
   (void)ctx;
   return true;
}

void
hk_cmd_flush_pending_clears_for_image(struct hk_cmd_buffer *cmd,
                                      const struct hk_image *image,
                                      unsigned extra_dst_stages)
{
   if (unlikely(cmd->pending_clears.size) && image)
      hk_flush_pending_clears_filtered(cmd, hk_pending_clear_matches_image,
                                       image, extra_dst_stages);
}

void
hk_cmd_flush_pending_clears_for_buffer(struct hk_cmd_buffer *cmd,
                                       const struct hk_buffer *buffer,
                                       unsigned extra_dst_stages)
{
   if (unlikely(cmd->pending_clears.size))
      hk_flush_pending_clears_filtered(cmd, hk_pending_clear_matches_buffer,
                                       buffer, extra_dst_stages);
}

void
hk_cmd_flush_pending_clears_readable(struct hk_cmd_buffer *cmd,
                                     unsigned extra_dst_stages)
{
   if (unlikely(cmd->pending_clears.size))
      hk_flush_pending_clears_filtered(cmd, hk_pending_clear_matches_readable,
                                       NULL, extra_dst_stages);
}

bool
hk_cmd_has_pending_clears_for_stages(const struct hk_cmd_buffer *cmd,
                                     unsigned stage_mask)
{
   if (!stage_mask || !cmd->pending_clears.size)
      return false;

   util_dynarray_foreach(&cmd->pending_clears, struct hk_pending_clear, e) {
      if (e->dep_stages & stage_mask)
         return true;
   }
   return false;
}

void
hk_cmd_flush_pending_clears_for_stages(struct hk_cmd_buffer *cmd,
                                       unsigned stage_mask,
                                       unsigned extra_dst_stages)
{
   if (unlikely(cmd->pending_clears.size) && stage_mask)
      hk_flush_pending_clears_filtered(cmd, hk_pending_clear_matches_dep_stages,
                                       &stage_mask, extra_dst_stages);
}

void
hk_cmd_flush_all_pending_clears(struct hk_cmd_buffer *cmd,
                                unsigned extra_dst_stages)
{
   if (unlikely(cmd->pending_clears.size))
      hk_flush_pending_clears_filtered(cmd, hk_pending_clear_matches_all, NULL,
                                       extra_dst_stages);
}

void
hk_cmd_propagate_pending_clear_barrier(struct hk_cmd_buffer *cmd,
                                       unsigned src_stages, unsigned dst_stages)
{
   if (!cmd->pending_clears.size || !src_stages || !dst_stages)
      return;

   util_dynarray_foreach(&cmd->pending_clears, struct hk_pending_clear, e) {
      if (e->dep_stages & src_stages) {
         e->dep_stages |= dst_stages;
         e->post_dst |= dst_stages;
      }
   }
}

struct hk_pending_clear_barrier_ctx {
   const struct hk_image *image;
   const VkImageMemoryBarrier2 *b;
   bool force_flush;
};

static bool
hk_pending_clear_matches_image_barrier(const struct hk_pending_clear *e,
                                       const void *ctx)
{
   const struct hk_pending_clear_barrier_ctx *bctx = ctx;
   if (hk_feedback_images_alias(e->image, bctx->image))
      return true;
   if (!hk_pending_clear_overlaps_range(e, bctx->image,
                                        &bctx->b->subresourceRange))
      return false;
   if (bctx->force_flush)
      return true;
   return !hk_layout_is_strict_attachment_or_transfer_dst(bctx->b->newLayout,
                                                          e->aspect);
}

static void
hk_cmd_handle_pending_clear_image_barrier(struct hk_cmd_buffer *cmd,
                                          const VkImageMemoryBarrier2 *b)
{
   if (!cmd->pending_clears.size)
      return;

   VK_FROM_HANDLE(hk_image, image, b->image);
   if (b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
      hk_cmd_cancel_pending_clear_range(cmd, image, &b->subresourceRange,
                                        false);
      if (!cmd->pending_clears.size)
         return;
      const struct hk_pending_clear_barrier_ctx bctx = {
         .image = image,
         .b = b,
         .force_flush = true,
      };
      hk_flush_pending_clears_filtered(
         cmd, hk_pending_clear_matches_image_barrier, &bctx, 0);
      return;
   }

   const bool reads_input =
      (vk_filter_dst_access_flags2(b->dstStageMask, b->dstAccessMask) &
       VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT) != 0;
   const bool force_flush = b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
                            (b->dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) != 0 ||
                            reads_input;
   const struct hk_pending_clear_barrier_ctx bctx = {
      .image = image,
      .b = b,
      .force_flush = force_flush,
   };
   hk_flush_pending_clears_filtered(cmd, hk_pending_clear_matches_image_barrier,
                                    &bctx, 0);

   if (!force_flush && cmd->pending_clears.size) {
      const unsigned src_stages =
         b->srcAccessMask ? hk_sync_stage_mask(b->srcStageMask, true) : 0;
      util_dynarray_foreach(&cmd->pending_clears, struct hk_pending_clear, e) {
         if (e->allow_read &&
             hk_pending_clear_covered_by_range(e, image,
                                               &b->subresourceRange) &&
             hk_layout_is_strict_attachment_or_transfer_dst(b->newLayout,
                                                            e->aspect)) {
            e->allow_read = false;
         }
         if (src_stages && (e->dep_stages & src_stages) &&
             hk_pending_clear_overlaps_range(e, image, &b->subresourceRange)) {
            e->made_available = true;
         }
      }
   }
}

struct hk_pending_clear_mem_barrier_ctx {
   unsigned flush_src_stages;
   unsigned avail_flush_src_stages;
};

static bool
hk_pending_clear_matches_mem_barrier(const struct hk_pending_clear *e,
                                     const void *ctx)
{
   const struct hk_pending_clear_mem_barrier_ctx *mctx = ctx;
   if (e->dep_stages & mctx->flush_src_stages)
      return true;
   return e->made_available && (e->dep_stages & mctx->avail_flush_src_stages);
}

void
hk_cmd_handle_pending_clear_dependency(struct hk_cmd_buffer *cmd,
                                       const VkDependencyInfo *info)
{
   if (cmd->in_meta || cmd->rendering || !cmd->pending_clears.size)
      return;

   /* Non-ALIAS_BIT optimal VkImages and VkBuffers may legally alias the same
    * VkDeviceMemory in disjoint lifetimes separated by a global
    * VkMemoryBarrier2 (including BDA/SSBO/XFB/transfer writes, monotonic
    * single-barrier WAW with any srcAccessMask != 0, or chained WAW where an
    * earlier availability barrier preceded an execution-only barrier to a
    * non-attachment stage). Flush matching pending clears ahead of
    * non-attachment dstStages so EndCommandBuffer cannot clobber the aliased
    * buffer.
    */
   const VkAccessFlags2 non_att_writes =
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT |
      VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
      VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
   const VkPipelineStageFlags2 att_only_dst_stages =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;

   bool flush_all = false;
   struct hk_pending_clear_mem_barrier_ctx mctx = {0};
   unsigned avail_src_stages = 0;
   for (unsigned i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *m = &info->pMemoryBarriers[i];
      if ((m->dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) ||
          (vk_filter_dst_access_flags2(m->dstStageMask, m->dstAccessMask) &
           VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT)) {
         flush_all = true;
         break;
      }
      const unsigned src_stages = hk_sync_stage_mask(m->srcStageMask, true);
      const bool non_att_dst = (m->dstStageMask & ~att_only_dst_stages) != 0;
      if ((m->dstAccessMask & non_att_writes) ||
          (m->srcAccessMask != 0 && non_att_dst)) {
         mctx.flush_src_stages |= src_stages;
      } else if (non_att_dst) {
         mctx.avail_flush_src_stages |= src_stages;
      }
      if (m->srcAccessMask != 0)
         avail_src_stages |= src_stages;
   }
   for (unsigned i = 0; !flush_all && i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if ((b->dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) ||
          (vk_filter_dst_access_flags2(b->dstStageMask, b->dstAccessMask) &
           VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT)) {
         flush_all = true;
      }
   }
   if (flush_all) {
      hk_cmd_flush_all_pending_clears(cmd, 0);
      return;
   }
   if (avail_src_stages) {
      util_dynarray_foreach(&cmd->pending_clears, struct hk_pending_clear, e) {
         if (e->dep_stages & avail_src_stages)
            e->made_available = true;
      }
   }
   if (mctx.flush_src_stages || mctx.avail_flush_src_stages) {
      hk_flush_pending_clears_filtered(
         cmd, hk_pending_clear_matches_mem_barrier, &mctx, 0);
   }
   for (unsigned i = 0;
        i < info->bufferMemoryBarrierCount && cmd->pending_clears.size; ++i) {
      hk_cmd_flush_pending_clears_for_buffer(
         cmd, hk_buffer_from_handle(info->pBufferMemoryBarriers[i].buffer), 0);
   }

   for (unsigned i = 0;
        i < info->imageMemoryBarrierCount && cmd->pending_clears.size; ++i) {
      hk_cmd_handle_pending_clear_image_barrier(
         cmd, &info->pImageMemoryBarriers[i]);
   }
}

static bool
hk_cmd_try_defer_clear_image(struct hk_cmd_buffer *cmd, struct hk_image *image,
                             VkImageLayout image_layout,
                             const VkClearValue *clear_value,
                             VkImageAspectFlags allowed_aspects,
                             uint32_t range_count,
                             const VkImageSubresourceRange *ranges)
{
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || cmd->in_meta ||
       cmd->sync_fallback || cmd->rendering || range_count == 0)
      return false;

   unsigned entry_count = 0;
   for (uint32_t r = 0; r < range_count; ++r) {
      const VkImageSubresourceRange *rng = &ranges[r];
      if (!rng->aspectMask || (rng->aspectMask & ~allowed_aspects) ||
          (rng->aspectMask & image->vk.aspects) != rng->aspectMask)
         return false;
      uint32_t level_count = vk_image_subresource_level_count(&image->vk, rng);
      uint32_t layer_count = vk_image_subresource_layer_count(&image->vk, rng);
      if (level_count != 1 || layer_count == 0)
         return false;
      u_foreach_bit(bit, rng->aspectMask) {
         if (!hk_pending_clear_image_eligible(image, BITFIELD_BIT(bit)))
            return false;
         entry_count++;
      }
      /* Avoid duplicate/overlapping entries from multi-range calls. */
      for (uint32_t p = 0; p < r; ++p) {
         const VkImageSubresourceRange *prev = &ranges[p];
         if ((prev->aspectMask & rng->aspectMask) &&
             prev->baseMipLevel == rng->baseMipLevel) {
            uint32_t prev_layers =
               vk_image_subresource_layer_count(&image->vk, prev);
            if (prev->baseArrayLayer < rng->baseArrayLayer + layer_count &&
                rng->baseArrayLayer < prev->baseArrayLayer + prev_layers)
               return false;
         }
      }
   }

   if (hk_pending_clear_overlaps_merge_cs(cmd, image))
      hk_cmd_render_merge_flush(cmd);

   if (unlikely(cmd->pending_meta_inits.size)) {
      bool meta_conflict = false;
      for (uint32_t r = 0; r < range_count && !meta_conflict; ++r) {
         const VkImageSubresourceRange *rng = &ranges[r];
         uint32_t layer_count =
            vk_image_subresource_layer_count(&image->vk, rng);
         u_foreach_bit(bit, rng->aspectMask) {
            if (hk_pending_clear_has_meta_init_conflict(
                   cmd, image, BITFIELD_BIT(bit), rng->aspectMask,
                   rng->baseMipLevel, rng->baseArrayLayer, layer_count)) {
               meta_conflict = true;
               break;
            }
         }
      }
      if (meta_conflict)
         hk_cmd_flush_meta_inits_for_image(cmd, image, HK_SYNC_TRANSFER);
   }

   if (!util_dynarray_ensure_cap(
          &cmd->pending_clears,
          cmd->pending_clears.size +
             entry_count * sizeof(struct hk_pending_clear))) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return true;
   }

   const bool allow_read =
      image_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   for (uint32_t r = 0; r < range_count; ++r) {
      const VkImageSubresourceRange *rng = &ranges[r];
      uint32_t layer_count = vk_image_subresource_layer_count(&image->vk, rng);
      hk_feedback_invalidate_range(cmd, image, rng->aspectMask,
                                   rng->baseMipLevel, 1, rng->baseArrayLayer,
                                   layer_count);
      u_foreach_bit(bit, rng->aspectMask) {
         VkImageAspectFlagBits aspect = BITFIELD_BIT(bit);
         unsigned meta_init_src = 0;
         bool needs_meta_init = hk_pending_clear_absorb_meta_init(
            cmd, image, aspect, rng->baseMipLevel, rng->baseArrayLayer,
            layer_count, &meta_init_src);
         struct hk_pending_clear entry = {
            .image = image,
            .aspect = aspect,
            .format = image->vk.format,
            .level = rng->baseMipLevel,
            .base_layer = rng->baseArrayLayer,
            .layer_count = layer_count,
            .clear_value = *clear_value,
            .clear_scope = HK_SYNC_TRANSFER,
            .dep_stages = HK_SYNC_TRANSFER,
            .post_dst = 0,
            .meta_init_src = meta_init_src,
            .from_empty_vdm = false,
            .allow_read = allow_read,
            .needs_meta_init = needs_meta_init,
            .made_available = false,
         };
         util_dynarray_append(&cmd->pending_clears, entry);
      }
   }
   return true;
}

static bool
hk_empty_att_defer_eligible(const struct hk_cmd_buffer *cmd,
                            const struct hk_rendering_state *render,
                            const struct hk_attachment *att,
                            VkImageAspectFlagBits aspect)
{
   if (att->resolve_mode != VK_RESOLVE_MODE_NONE)
      return false;
   if (!att->clear)
      return true;
   if (!att->iview || !(att->iview->vk.aspects & aspect))
      return false;
   if (att->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE)
      return true;
   if (att->store_op != VK_ATTACHMENT_STORE_OP_STORE)
      return false;

   const struct hk_image *image =
      container_of(att->iview->vk.image, struct hk_image, vk);
   if (!hk_pending_clear_image_eligible(image, aspect))
      return false;
   if (render->layer_count == 0)
      return false;

   const uint32_t level = att->iview->vk.base_mip_level;
   const VkExtent3D ext = vk_image_mip_level_extent(&image->vk, level);
   if (render->area.offset.x != 0 || render->area.offset.y != 0 ||
       render->area.extent.width < ext.width ||
       render->area.extent.height < ext.height)
      return false;

   if (hk_pending_clear_has_meta_init_conflict(cmd, image, aspect, aspect,
                                               level,
                                               att->iview->vk.base_array_layer,
                                               render->layer_count))
      return false;

   return true;
}

bool
hk_cmd_can_defer_empty_render(const struct hk_cmd_buffer *cmd,
                              const struct hk_cs *cs,
                              const struct hk_rendering_state *render)
{
   if (!cs || !cs->is_first_cs || cs->stats.cmds != 0 ||
       cs->timestamp.end.handle ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || cmd->in_meta ||
       cmd->sync_fallback || cmd->empty_barriers.size ||
       cmd->current_cs.pre_gfx || cmd->current_cs.post_gfx ||
       cmd->tess_batch.draws || cmd->state.gfx.occlusion.active_count ||
       render->feedback || render->hw_resolve_mask || render->raw_color_mask ||
       render->raw_ds_mask || render->view_mask ||
       (render->flags &
        (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) ||
       render->color_att_count > HK_MAX_RTS || !hk_render_has_clear(render))
      return false;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      if (!hk_empty_att_defer_eligible(cmd, render, &render->color_att[i],
                                       VK_IMAGE_ASPECT_COLOR_BIT))
         return false;
   }
   if (!hk_empty_att_defer_eligible(cmd, render, &render->depth_att,
                                    VK_IMAGE_ASPECT_DEPTH_BIT))
      return false;
   if (!hk_empty_att_defer_eligible(cmd, render, &render->stencil_att,
                                    VK_IMAGE_ASPECT_STENCIL_BIT))
      return false;

   return true;
}

static void
hk_defer_empty_att(struct hk_cmd_buffer *cmd,
                   const struct hk_rendering_state *render,
                   const struct hk_attachment *att,
                   VkImageAspectFlagBits aspect, unsigned clear_scope,
                   bool needs_meta_init)
{
   if (!att->clear || att->store_op != VK_ATTACHMENT_STORE_OP_STORE ||
       !att->iview || !(att->iview->vk.aspects & aspect))
      return;

   struct hk_image *image =
      container_of(att->iview->vk.image, struct hk_image, vk);
   VkClearValue cv = {0};
   if (aspect == VK_IMAGE_ASPECT_COLOR_BIT) {
      memcpy(&cv.color, att->clear_colour, sizeof(cv.color));
   } else if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      memcpy(&cv.depthStencil.depth, &att->clear_colour[0], sizeof(float));
   } else {
      cv.depthStencil.stencil = att->clear_colour[1];
   }

   hk_feedback_invalidate_range(cmd, image, aspect,
                                att->iview->vk.base_mip_level, 1,
                                att->iview->vk.base_array_layer,
                                render->layer_count);

   struct hk_pending_clear entry = {
      .image = image,
      .aspect = aspect,
      .format = att->vk_format,
      .level = att->iview->vk.base_mip_level,
      .base_layer = att->iview->vk.base_array_layer,
      .layer_count = render->layer_count,
      .clear_value = cv,
      .clear_scope = clear_scope,
      .dep_stages = clear_scope,
      .post_dst = clear_scope,
      .meta_init_src = needs_meta_init ? clear_scope : 0,
      .from_empty_vdm = true,
      .allow_read = !hk_layout_is_strict_attachment_or_transfer_dst(
         att->image_layout, aspect),
      .needs_meta_init =
         needs_meta_init &&
         hk_image_range_has_compressed_level(image, aspect,
                                             att->iview->vk.base_mip_level, 1),
      .made_available = false,
   };
   util_dynarray_append(&cmd->pending_clears, entry);
}

bool
hk_cmd_try_defer_empty_vdm(struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                           const struct hk_rendering_state *render)
{
   if (cs->end_reason != HK_CS_END_RENDER_PASS ||
       !hk_cmd_can_defer_empty_render(cmd, cs, render))
      return false;

   unsigned entry_count = 0;
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      if (render->color_att[i].clear &&
          render->color_att[i].store_op == VK_ATTACHMENT_STORE_OP_STORE)
         entry_count++;
   }
   if (render->depth_att.clear &&
       render->depth_att.store_op == VK_ATTACHMENT_STORE_OP_STORE)
      entry_count++;
   if (render->stencil_att.clear &&
       render->stencil_att.store_op == VK_ATTACHMENT_STORE_OP_STORE)
      entry_count++;

   if (entry_count &&
       !util_dynarray_ensure_cap(
          &cmd->pending_clears,
          cmd->pending_clears.size +
             entry_count * sizeof(struct hk_pending_clear))) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return true;
   }

   const unsigned clear_scope = cs->render_sync_scope ?: HK_SYNC_FRAGMENT;
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      hk_defer_empty_att(
         cmd, render, &render->color_att[i], VK_IMAGE_ASPECT_COLOR_BIT,
         clear_scope,
         (render->meta_init_cancelled_mask & BITFIELD_BIT(i)) != 0);
   }
   hk_defer_empty_att(
      cmd, render, &render->depth_att, VK_IMAGE_ASPECT_DEPTH_BIT, clear_scope,
      (render->meta_init_cancelled_mask & BITFIELD_BIT(HK_MAX_RTS)) != 0);
   hk_defer_empty_att(
      cmd, render, &render->stencil_att, VK_IMAGE_ASPECT_STENCIL_BIT,
      clear_scope,
      (render->meta_init_cancelled_mask & BITFIELD_BIT(HK_MAX_RTS + 1)) != 0);
   return true;
}

static bool
hk_pending_clear_att_may_be_sampled(const VkRenderingAttachmentInfo *att)
{
   if (!att || att->imageView == VK_NULL_HANDLE)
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
hk_pending_clear_att_allows_fold(const struct hk_cmd_buffer *cmd,
                                 const VkRenderingAttachmentInfo *att,
                                 const struct hk_image *image,
                                 VkImageAspectFlagBits aspect)
{
   if (att->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD)
      return false;
   if (att->storeOp != VK_ATTACHMENT_STORE_OP_STORE &&
       att->storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE)
      return false;
   if (hk_pending_clear_att_may_be_sampled(att) ||
       (cmd->vk.dynamic_graphics_state.feedback_loops & aspect))
      return false;
   if (hk_layout_is_strict_attachment(att->imageLayout, aspect))
      return true;
   return att->imageLayout == VK_IMAGE_LAYOUT_GENERAL &&
          !(vk_image_usage(&image->vk, aspect) &
            (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
             VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT));
}

static bool
hk_cancel_rendering_view_pending_clears(struct hk_cmd_buffer *cmd,
                                        const VkRenderingInfo *info,
                                        VkImageView iview_handle,
                                        VkImageAspectFlagBits aspect,
                                        uint32_t layer_count,
                                        bool restore_meta_init)
{
   if (iview_handle == VK_NULL_HANDLE || !cmd->pending_clears.size)
      return false;

   VK_FROM_HANDLE(hk_image_view, view, iview_handle);
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   const uint32_t level = view->vk.base_mip_level;
   const VkExtent3D ext = vk_image_mip_level_extent(&image->vk, level);
   if (info->renderArea.offset.x != 0 || info->renderArea.offset.y != 0 ||
       info->renderArea.extent.width < ext.width ||
       info->renderArea.extent.height < ext.height)
      return false;

   struct hk_pending_clear *entries = cmd->pending_clears.data;
   unsigned count = util_dynarray_num_elements(&cmd->pending_clears,
                                               struct hk_pending_clear);
   unsigned kept = 0;
   bool had_meta_init = false;
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_pending_clear *e = &entries[i];
      /* Never cancel a readable (GENERAL) pending clear: shaders in this pass
       * may sample the image (e.g. a resolveImageView written only at
       * vkCmdEndRendering or a sampleable GENERAL attachment), so leave it
       * for hk_cmd_prepare_rendering_pending_clears() to flush ahead of the
       * pass. */
      bool covered = !e->allow_read && e->image == image &&
                     e->aspect == aspect && e->level == level &&
                     view->vk.base_array_layer <= e->base_layer &&
                     view->vk.base_array_layer + layer_count >=
                        e->base_layer + e->layer_count;
      if (!covered) {
         if (kept != i)
            entries[kept] = entries[i];
         kept++;
      } else {
         had_meta_init |= e->needs_meta_init;
         if (restore_meta_init)
            hk_pending_clear_restore_meta_init(cmd, e);
      }
   }
   cmd->pending_clears.size = kept * sizeof(struct hk_pending_clear);
   return had_meta_init;
}

static bool
hk_try_fold_rendering_att_pending_clear(struct hk_cmd_buffer *cmd,
                                        const VkRenderingInfo *info,
                                        VkRenderingAttachmentInfo *att,
                                        VkImageAspectFlagBits aspect,
                                        uint32_t layer_count,
                                        bool *meta_init_satisfied_out)
{
   if (!att || att->imageView == VK_NULL_HANDLE || !cmd->pending_clears.size)
      return false;

   if (att->resolveMode != VK_RESOLVE_MODE_NONE &&
       att->resolveImageView != VK_NULL_HANDLE) {
      hk_cancel_rendering_view_pending_clears(
         cmd, info, att->resolveImageView, aspect, layer_count, false);
   }

   if (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
       att->loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
      /* STORE_OP_NONE preserves prior RAM contents when no draw writes the
       * attachment; only STORE or DONT_CARE makes a preceding clear dead. */
      if (att->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
          att->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE) {
         const bool ram_written =
            att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
            att->storeOp == VK_ATTACHMENT_STORE_OP_STORE;
         bool had_meta = hk_cancel_rendering_view_pending_clears(
            cmd, info, att->imageView, aspect, layer_count, !ram_written);
         if (ram_written && had_meta && meta_init_satisfied_out)
            *meta_init_satisfied_out = true;
      }
      return false;
   }

   VK_FROM_HANDLE(hk_image_view, view, att->imageView);
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   if (!hk_pending_clear_att_allows_fold(cmd, att, image, aspect))
      return false;

   const uint32_t level = view->vk.base_mip_level;
   const VkExtent3D ext = vk_image_mip_level_extent(&image->vk, level);
   if (info->renderArea.offset.x != 0 || info->renderArea.offset.y != 0 ||
       info->renderArea.extent.width < ext.width ||
       info->renderArea.extent.height < ext.height)
      return false;

   struct hk_pending_clear *entries = cmd->pending_clears.data;
   unsigned count = util_dynarray_num_elements(&cmd->pending_clears,
                                               struct hk_pending_clear);
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_pending_clear e = entries[i];
      if (e.image == image && e.aspect == aspect &&
          e.format == view->vk.format && e.level == level &&
          e.base_layer == view->vk.base_array_layer &&
          e.layer_count == layer_count) {
         att->loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
         if (aspect == VK_IMAGE_ASPECT_COLOR_BIT) {
            att->clearValue.color = e.clear_value.color;
         } else if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
            att->clearValue.depthStencil.depth =
               e.clear_value.depthStencil.depth;
         } else {
            att->clearValue.depthStencil.stencil =
               e.clear_value.depthStencil.stencil;
         }
         if (i + 1 < count) {
            memmove(&entries[i], &entries[i + 1],
                    (count - i - 1) * sizeof(*entries));
         }
         cmd->pending_clears.size = (count - 1) * sizeof(*entries);
         if (e.needs_meta_init) {
            if (att->storeOp == VK_ATTACHMENT_STORE_OP_STORE) {
               if (meta_init_satisfied_out)
                  *meta_init_satisfied_out = true;
            } else {
               hk_pending_clear_restore_meta_init(cmd, &e);
            }
         }
         return true;
      }
   }
   return false;
}

static bool
hk_pending_clear_matches_att(const struct hk_pending_clear *e,
                             const VkRenderingAttachmentInfo *att,
                             VkImageAspectFlagBits aspect)
{
   if (!att || att->imageView == VK_NULL_HANDLE)
      return false;

   VK_FROM_HANDLE(hk_image_view, v, att->imageView);
   const struct hk_image *img = container_of(v->vk.image, struct hk_image, vk);
   if ((e->image == img &&
        (hk_image_aspect_plane_mask(img, e->aspect) &
         hk_image_aspect_plane_mask(img, aspect)) != 0) ||
       hk_feedback_images_alias(e->image, img))
      return true;

   if (att->resolveMode != VK_RESOLVE_MODE_NONE &&
       att->resolveImageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image_view, rv, att->resolveImageView);
      const struct hk_image *rimg =
         container_of(rv->vk.image, struct hk_image, vk);
      if ((e->image == rimg &&
           (hk_image_aspect_plane_mask(rimg, e->aspect) &
            hk_image_aspect_plane_mask(rimg, aspect)) != 0) ||
          hk_feedback_images_alias(e->image, rimg))
         return true;
   }
   return false;
}

static bool
hk_pending_clear_matches_rendering(const struct hk_pending_clear *e,
                                   const void *ctx)
{
   if (e->allow_read)
      return true;

   const VkRenderingInfo *info = ctx;
   for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
      if (hk_pending_clear_matches_att(e, &info->pColorAttachments[i],
                                       VK_IMAGE_ASPECT_COLOR_BIT))
         return true;
   }
   if (hk_pending_clear_matches_att(e, info->pDepthAttachment,
                                    VK_IMAGE_ASPECT_DEPTH_BIT))
      return true;
   if (hk_pending_clear_matches_att(e, info->pStencilAttachment,
                                    VK_IMAGE_ASPECT_STENCIL_BIT))
      return true;
   return false;
}

const VkRenderingInfo *
hk_cmd_prepare_rendering_pending_clears(
   struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
   VkRenderingInfo *folded_info,
   VkRenderingAttachmentInfo folded_color[HK_MAX_RTS],
   VkRenderingAttachmentInfo *folded_depth,
   VkRenderingAttachmentInfo *folded_stencil,
   uint16_t *meta_init_cancelled_mask_out)
{
   if (!cmd->pending_clears.size)
      return info;

   uint32_t cr_width = info->renderArea.offset.x + info->renderArea.extent.width;
   uint32_t cr_height =
      info->renderArea.offset.y + info->renderArea.extent.height;
   const uint32_t layer_count =
      info->viewMask ? util_last_bit(info->viewMask) : info->layerCount;

   for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
      VkImageView iv = info->pColorAttachments[i].imageView;
      if (iv == VK_NULL_HANDLE)
         continue;
      VK_FROM_HANDLE(hk_image_view, v, iv);
      cr_width = MAX2(cr_width, u_minify(v->vk.image->extent.width,
                                         v->vk.base_mip_level));
      cr_height = MAX2(cr_height, u_minify(v->vk.image->extent.height,
                                           v->vk.base_mip_level));
   }
   const VkRenderingAttachmentInfo *ds[2] = {info->pDepthAttachment,
                                             info->pStencilAttachment};
   for (unsigned i = 0; i < 2; ++i) {
      if (!ds[i] || ds[i]->imageView == VK_NULL_HANDLE)
         continue;
      VK_FROM_HANDLE(hk_image_view, v, ds[i]->imageView);
      cr_width = MAX2(cr_width, u_minify(v->vk.image->extent.width,
                                         v->vk.base_mip_level));
      cr_height = MAX2(cr_height, u_minify(v->vk.image->extent.height,
                                           v->vk.base_mip_level));
   }

   const bool incomplete_render_area =
      info->renderArea.offset.x > 0 || info->renderArea.offset.y > 0 ||
      info->renderArea.extent.width < cr_width ||
      info->renderArea.extent.height < cr_height ||
      (info->viewMask && info->viewMask != BITFIELD64_MASK(layer_count));
   const bool full_screen =
      !(info->flags &
        (VK_RENDERING_RESUMING_BIT | VK_RENDERING_SUSPENDING_BIT)) &&
      !info->viewMask && !incomplete_render_area &&
      info->colorAttachmentCount <= HK_MAX_RTS;

   bool folded = false;
   if (full_screen) {
      *folded_info = *info;
      if (info->colorAttachmentCount) {
         memcpy(folded_color, info->pColorAttachments,
                info->colorAttachmentCount * sizeof(*folded_color));
         folded_info->pColorAttachments = folded_color;
      }
      if (info->pDepthAttachment) {
         *folded_depth = *info->pDepthAttachment;
         folded_info->pDepthAttachment = folded_depth;
      }
      if (info->pStencilAttachment) {
         *folded_stencil = *info->pStencilAttachment;
         folded_info->pStencilAttachment = folded_stencil;
      }

      uint16_t meta_mask = 0;
      for (uint32_t i = 0; i < folded_info->colorAttachmentCount; ++i) {
         bool sat = false;
         folded |= hk_try_fold_rendering_att_pending_clear(
            cmd, folded_info, &folded_color[i], VK_IMAGE_ASPECT_COLOR_BIT,
            layer_count, &sat);
         if (sat)
            meta_mask |= BITFIELD_BIT(i);
      }
      if (folded_info->pDepthAttachment) {
         bool sat = false;
         folded |= hk_try_fold_rendering_att_pending_clear(
            cmd, folded_info, folded_depth, VK_IMAGE_ASPECT_DEPTH_BIT,
            layer_count, &sat);
         if (sat)
            meta_mask |= BITFIELD_BIT(HK_MAX_RTS);
      }
      if (folded_info->pStencilAttachment) {
         bool sat = false;
         folded |= hk_try_fold_rendering_att_pending_clear(
            cmd, folded_info, folded_stencil, VK_IMAGE_ASPECT_STENCIL_BIT,
            layer_count, &sat);
         if (sat)
            meta_mask |= BITFIELD_BIT(HK_MAX_RTS + 1);
      }
      if (meta_init_cancelled_mask_out)
         *meta_init_cancelled_mask_out |= meta_mask;
   }

   const VkRenderingInfo *out = folded ? folded_info : info;
   hk_flush_pending_clears_filtered(cmd, hk_pending_clear_matches_rendering,
                                    out, HK_SYNC_FRAGMENT);
   return out;
}
