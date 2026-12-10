/*
 * Copyright 2026 Gravity Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_buffer.h"
#include "hk_feedback.h"
#include "hk_image.h"
#include "hk_image_view.h"

#include "vk_synchronization.h"
#include "vk_util.h"

/*
 * Unified image aliasability, subresource overlap, layout readability, and
 * attachment-vs-shader-read barrier hazard classification.
 *
 * Single source of truth shared by command-buffer optimization (clear folding,
 * UNDEFINED metadata init elision, intra-CB render merging) and queue-submit
 * inter-CB VDM merging, including VK_KHR_unified_image_layouts
 * (VK_IMAGE_LAYOUT_GENERAL -> VK_IMAGE_LAYOUT_GENERAL) transitions.
 */

struct hk_subresource_range {
   VkImageAspectFlags aspects;
   uint32_t base_level;
   uint32_t level_count;
   uint32_t base_layer;
   uint32_t layer_count;
};

static inline bool
hk_image_3d_barrier_is_sliced(const struct hk_image *image)
{
   return image->vk.image_type == VK_IMAGE_TYPE_3D &&
          (image->vk.create_flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) &&
          image->vk.base.device != NULL &&
          image->vk.base.device->enabled_features.maintenance9;
}

static inline struct hk_subresource_range
hk_subresource_range_from_vk_ex(const struct hk_image *image,
                                const VkImageSubresourceRange *r,
                                bool allow_3d_slices)
{
   const uint32_t level_count =
      vk_image_subresource_level_count(&image->vk, r);
   uint32_t base_layer, layer_count;
   if (image->vk.image_type == VK_IMAGE_TYPE_3D) {
      const uint32_t depth = u_minify(image->vk.extent.depth, r->baseMipLevel);
      if (allow_3d_slices && hk_image_3d_barrier_is_sliced(image)) {
         base_layer = r->baseArrayLayer;
         layer_count =
            r->layerCount == VK_REMAINING_ARRAY_LAYERS
               ? (depth > base_layer ? depth - base_layer : 0)
               : r->layerCount;
      } else {
         base_layer = 0;
         layer_count = depth;
      }
   } else {
      base_layer = r->baseArrayLayer;
      layer_count = vk_image_subresource_layer_count(&image->vk, r);
   }
   return (struct hk_subresource_range){
      .aspects = r->aspectMask,
      .base_level = r->baseMipLevel,
      .level_count = level_count,
      .base_layer = base_layer,
      .layer_count = layer_count,
   };
}

static inline struct hk_subresource_range
hk_subresource_range_from_vk(const struct hk_image *image,
                             const VkImageSubresourceRange *r)
{
   return hk_subresource_range_from_vk_ex(image, r, false);
}

static inline struct hk_subresource_range
hk_barrier_subresource_range_from_vk(const struct hk_image *image,
                                     const VkImageSubresourceRange *r)
{
   return hk_subresource_range_from_vk_ex(image, r, true);
}

static inline bool
hk_subresource_ranges_overlap(const struct hk_subresource_range *a,
                              const struct hk_subresource_range *b)
{
   if (!(a->aspects & b->aspects) || !a->level_count || !b->level_count ||
       !a->layer_count || !b->layer_count)
      return false;
   return a->base_level < b->base_level + b->level_count &&
          b->base_level < a->base_level + a->level_count &&
          a->base_layer < b->base_layer + b->layer_count &&
          b->base_layer < a->base_layer + a->layer_count;
}

static inline bool
hk_subresource_range_covers(const struct hk_subresource_range *outer,
                            const struct hk_subresource_range *inner)
{
   if ((outer->aspects & inner->aspects) != inner->aspects)
      return false;
   return outer->base_level <= inner->base_level &&
          outer->base_level + outer->level_count >=
             inner->base_level + inner->level_count &&
          outer->base_layer <= inner->base_layer &&
          outer->base_layer + outer->layer_count >=
             inner->base_layer + inner->layer_count;
}

static inline bool
hk_subresource_ranges_equal(const struct hk_subresource_range *a,
                            const struct hk_subresource_range *b)
{
   return a->aspects == b->aspects && a->base_level == b->base_level &&
          a->level_count == b->level_count && a->base_layer == b->base_layer &&
          a->layer_count == b->layer_count;
}

static inline bool
hk_image_is_aliasable(const struct hk_image *image)
{
   if (!image)
      return true;
   return image->has_unsafe_alias || image->vk.external_handle_types != 0 ||
          image->planes[0].sparse_map != NULL ||
          (image->vk.create_flags &
           (VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
            VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
            VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) != 0;
}

static inline bool
hk_image_is_non_aliasable_optimal(const struct hk_image *image)
{
   return !hk_image_is_aliasable(image) &&
          image->vk.tiling == VK_IMAGE_TILING_OPTIMAL;
}

static inline uint8_t
hk_image_aspect_plane_mask(const struct hk_image *image,
                           VkImageAspectFlags aspects)
{
   if (!aspects)
      return BITFIELD_MASK(MAX2(image->plane_count, 1u));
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
   return BITFIELD_MASK(MAX2(image->plane_count, 1u));
}

static inline bool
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

static inline bool
hk_images_overlap_va(const struct hk_image *a, const struct hk_image *b)
{
   const unsigned pa_count = MAX2(a->plane_count, 1u);
   const unsigned pb_count = MAX2(b->plane_count, 1u);
   for (unsigned p = 0; p < pa_count; ++p) {
      const uint64_t a0 = a->planes[p].addr;
      const uint64_t a_sz = a->planes[p].layout.size_B;
      if (!a0 || !a_sz)
         continue;
      const uint64_t a1 = a_sz > UINT64_MAX - a0 ? UINT64_MAX : a0 + a_sz;
      for (unsigned q = 0; q < pb_count; ++q) {
         const uint64_t b0 = b->planes[q].addr;
         const uint64_t b_sz = b->planes[q].layout.size_B;
         if (!b0 || !b_sz)
            continue;
         const uint64_t b1 = b_sz > UINT64_MAX - b0 ? UINT64_MAX : b0 + b_sz;
         if (a0 < b1 && b0 < a1)
            return true;
      }
   }
   return false;
}

static inline bool
hk_images_alias_or_overlap(const struct hk_image *a, const struct hk_image *b)
{
   return a == b || hk_feedback_images_alias(a, b) || hk_images_overlap_va(a, b);
}

static inline bool
hk_image_overlaps_buffer(const struct hk_image *image,
                         const struct hk_buffer *buf)
{
   if (!buf)
      return false;
   if (buf->va && !buf->apple9_index_va)
      return true;

   const unsigned p_count = MAX2(image->plane_count, 1u);
   if (buf->apple9_index_va) {
      if (!buf->va_bind_bo_key)
         return false;
      for (unsigned p = 0; p < p_count; ++p) {
         if (image->planes[p].va_bind_bo_key == buf->va_bind_bo_key)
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
      const struct hk_image_plane *pl = &image->planes[p];
      if (!pl->addr)
         continue;
      const uint64_t a0 = pl->addr;
      const uint64_t a1 =
         pl->layout.size_B > UINT64_MAX - a0 ? UINT64_MAX : a0 + pl->layout.size_B;
      if (pl->layout.size_B == 0 || (a0 < b1 && b0 < a1))
         return true;
   }
   return false;
}

static inline bool
hk_image_view_has_att_alias(const struct hk_image_view *view,
                            VkImageAspectFlagBits aspect)
{
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   const unsigned plane = aspect == VK_IMAGE_ASPECT_COLOR_BIT
                             ? view->planes[0].image_plane
                             : hk_image_aspects_to_plane(image, aspect);
   return !hk_image_is_non_aliasable_optimal(image) ||
          (plane < image->plane_count &&
           image->planes[plane].layout.tiling == AIL_TILING_LINEAR);
}

static inline bool
hk_image_view_may_be_read_as_image(const struct hk_image_view *view,
                                   VkImageAspectFlags aspects)
{
   if (!view)
      return false;
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   const VkImageUsageFlags2KHR usage = vk_image_usage(&image->vk, aspects);
   return (usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) != 0 ||
          !hk_image_is_non_aliasable_optimal(image) ||
          image->planes[view->planes[0].image_plane].layout.tiling ==
             AIL_TILING_LINEAR;
}

/* Layout classification helpers */

static inline bool
hk_layout_is_strict_attachment(VkImageLayout layout, VkImageAspectFlags aspects)
{
   if (!aspects)
      return false;
   u_foreach_bit(bit, aspects) {
      VkImageAspectFlagBits a = BITFIELD_BIT(bit);
      switch (layout) {
      case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_COLOR_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_DEPTH_BIT && a != VK_IMAGE_ASPECT_STENCIL_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
      case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_DEPTH_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
      case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_STENCIL_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_COLOR_BIT && a != VK_IMAGE_ASPECT_DEPTH_BIT &&
             a != VK_IMAGE_ASPECT_STENCIL_BIT)
            return false;
         break;
      default:
         return false;
      }
   }
   return true;
}

static inline bool
hk_layout_is_strict_attachment_or_transfer_dst(VkImageLayout layout,
                                               VkImageAspectFlags aspects)
{
   return layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ||
          hk_layout_is_strict_attachment(layout, aspects);
}

static inline bool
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

static inline bool
hk_layout_is_read_only(VkImageLayout layout)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
   case VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR:
      return true;
   default:
      return false;
   }
}

static inline bool
hk_layout_is_srv_read_only(VkImageLayout layout, VkImageAspectFlags aspects)
{
   if (!aspects)
      return false;
   u_foreach_bit(bit, aspects) {
      VkImageAspectFlagBits a = BITFIELD_BIT(bit);
      switch (layout) {
      case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
      case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_COLOR_BIT && a != VK_IMAGE_ASPECT_DEPTH_BIT &&
             a != VK_IMAGE_ASPECT_STENCIL_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_DEPTH_BIT && a != VK_IMAGE_ASPECT_STENCIL_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
      case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_DEPTH_BIT)
            return false;
         break;
      case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
      case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
         if (a != VK_IMAGE_ASPECT_STENCIL_BIT)
            return false;
         break;
      default:
         return false;
      }
   }
   return true;
}

static inline bool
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

static inline bool
hk_attachment_may_be_sampled(const VkRenderingAttachmentInfo *att)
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

/* Barrier hazard classification */

#define HK_ATT_BARRIER_STAGES                                                  \
   (VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |                          \
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |                             \
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)

#define HK_ATT_BARRIER_ACCESS                                                  \
   (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |                                    \
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |                                   \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |                            \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)

#define HK_SRV_READ_ACCESS                                                     \
   (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |        \
    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT)

static inline bool
hk_reads_input_attachments(VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access)
{
   return (vk_filter_dst_access_flags2(dst, dst_access) &
           VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT) != 0;
}

static inline bool
hk_barrier_is_attachment_only(VkPipelineStageFlags2 src,
                              VkPipelineStageFlags2 dst,
                              VkAccessFlags2 src_access,
                              VkAccessFlags2 dst_access)
{
   if (!src || !dst || (src & ~HK_ATT_BARRIER_STAGES) ||
       (dst & ~(HK_ATT_BARRIER_STAGES | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT)))
      return false;
   return !(src_access & ~HK_ATT_BARRIER_ACCESS) &&
          !(dst_access & ~HK_ATT_BARRIER_ACCESS);
}

enum hk_image_barrier_class {
   HK_IMG_BARRIER_OTHER = 0,
   HK_IMG_BARRIER_FROM_UNDEFINED,
   HK_IMG_BARRIER_ATT_ONLY,
   /* Strict layout transitions: attachment-only <-> read-only SRV */
   HK_IMG_BARRIER_RT_TO_SRV,
   HK_IMG_BARRIER_SRV_TO_RT,
   /* VK_KHR_unified_image_layouts (GENERAL -> GENERAL) attachment <-> SRV */
   HK_IMG_BARRIER_GENERAL_RT_TO_SRV,
   HK_IMG_BARRIER_GENERAL_SRV_TO_RT,
};

static inline enum hk_image_barrier_class
hk_classify_image_barrier(VkImageLayout old_layout, VkImageLayout new_layout,
                          VkImageAspectFlags aspects,
                          VkPipelineStageFlags2 src, VkPipelineStageFlags2 dst,
                          VkAccessFlags2 src_access, VkAccessFlags2 dst_access,
                          VkPipelineStageFlags2 graphics_stages, bool qfot)
{
   if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED)
      return HK_IMG_BARRIER_FROM_UNDEFINED;
   if (qfot || !aspects || (src & VK_PIPELINE_STAGE_2_HOST_BIT) ||
       (dst & VK_PIPELINE_STAGE_2_HOST_BIT) ||
       hk_reads_input_attachments(dst, dst_access))
      return HK_IMG_BARRIER_OTHER;

   const bool att_src =
      src != 0 &&
      !(src & ~(HK_ATT_BARRIER_STAGES | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)) &&
      !(src_access & ~HK_ATT_BARRIER_ACCESS);
   const bool srv_dst = dst != 0 && !(dst_access & ~HK_SRV_READ_ACCESS);
   const bool srv_src = !(src_access & ~HK_SRV_READ_ACCESS);
   const bool att_dst = dst != 0 && !(dst & ~graphics_stages) &&
                        !(dst_access & ~HK_ATT_BARRIER_ACCESS);

   if (old_layout != new_layout) {
      if (hk_layout_is_strict_attachment(old_layout, aspects) &&
          hk_layout_is_srv_read_only(new_layout, aspects) && att_src && srv_dst)
         return HK_IMG_BARRIER_RT_TO_SRV;
      if (hk_layout_is_srv_read_only(old_layout, aspects) &&
          hk_layout_is_strict_attachment(new_layout, aspects) && srv_src &&
          att_dst)
         return HK_IMG_BARRIER_SRV_TO_RT;
   } else if (old_layout == VK_IMAGE_LAYOUT_GENERAL) {
      if (att_src && srv_dst &&
          (dst_access != 0 || !(dst & HK_ATT_BARRIER_STAGES)))
         return HK_IMG_BARRIER_GENERAL_RT_TO_SRV;
      if (srv_src && att_dst &&
          (src_access != 0 || !(src & HK_ATT_BARRIER_STAGES)))
         return HK_IMG_BARRIER_GENERAL_SRV_TO_RT;
   }

   if (hk_barrier_is_attachment_only(src, dst, src_access, dst_access))
      return HK_IMG_BARRIER_ATT_ONLY;

   return HK_IMG_BARRIER_OTHER;
}
