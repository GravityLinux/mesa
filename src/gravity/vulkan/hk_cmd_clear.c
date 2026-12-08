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

static void
hk_cancel_rendering_view_meta_init(struct hk_cmd_buffer *cmd,
                                   const VkRenderingInfo *info,
                                   VkImageView iview_handle,
                                   VkImageAspectFlags aspect,
                                   uint32_t layer_count)
{
   if (iview_handle == VK_NULL_HANDLE)
      return;

   VK_FROM_HANDLE(hk_image_view, view, iview_handle);
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   if (aspect == VK_IMAGE_ASPECT_COLOR_BIT && image->plane_count > 1)
      return;

   const uint32_t level = view->vk.base_mip_level;
   const VkExtent3D ext = vk_image_mip_level_extent(&image->vk, level);
   if (info->renderArea.offset.x != 0 || info->renderArea.offset.y != 0 ||
       info->renderArea.extent.width < ext.width ||
       info->renderArea.extent.height < ext.height)
      return;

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
      e->aspects &= ~aspect;
   }
}

static void
hk_cancel_rendering_att_meta_init(struct hk_cmd_buffer *cmd,
                                  const VkRenderingInfo *info,
                                  const VkRenderingAttachmentInfo *att,
                                  VkImageAspectFlags aspect,
                                  uint32_t layer_count)
{
   if (!att || att->imageView == VK_NULL_HANDLE)
      return;

   /* On a full-screen renderArea, LOAD_OP_CLEAR + STORE_OP_STORE never reloads
    * prior RAM contents and writes every tile to RAM (process_empty_tiles is
    * set). STORE_OP_DONT_CARE drops EOT/ZLS stores (including MSAA sources
    * with HW EOT resolve), leaving RAM metadata uninitialized; keep those
    * entries pending (skipping the flush before this pass) so any later reuse
    * or vkEndCommandBuffer() still initializes RAM metadata cleanly.
    * A full-screen resolve writes every tile of resolveImageView to RAM.
    */
   if (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
       att->storeOp == VK_ATTACHMENT_STORE_OP_STORE) {
      hk_cancel_rendering_view_meta_init(cmd, info, att->imageView, aspect,
                                         layer_count);
   }
   if (att->resolveMode != VK_RESOLVE_MODE_NONE &&
       att->resolveImageView != VK_NULL_HANDLE) {
      hk_cancel_rendering_view_meta_init(cmd, info, att->resolveImageView,
                                         aspect, layer_count);
   }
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
hk_cmd_prepare_rendering_meta_inits(struct hk_cmd_buffer *cmd,
                                    const VkRenderingInfo *info)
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
      for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
         hk_cancel_rendering_att_meta_init(cmd, info, &info->pColorAttachments[i],
                                           VK_IMAGE_ASPECT_COLOR_BIT,
                                           layer_count);
      }
      hk_cancel_rendering_att_meta_init(cmd, info, info->pDepthAttachment,
                                        VK_IMAGE_ASPECT_DEPTH_BIT, layer_count);
      hk_cancel_rendering_att_meta_init(cmd, info, info->pStencilAttachment,
                                        VK_IMAGE_ASPECT_STENCIL_BIT,
                                        layer_count);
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
