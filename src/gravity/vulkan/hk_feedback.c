/* SPDX-License-Identifier: MIT */
#include "hk_feedback.h"
#include "gravity/lib/agx_apple9.h"
#include "util/u_atomic.h"
#include "util/format/u_format.h"
#include "hk_cmd_buffer.h"
#include "hk_image.h"
#include "hk_image_view.h"

/* Repartitioning compressed channels is not a bitcast. Keep the compression
 * class as well as the texel size. Packed minifloats have no integer view and
 * retain the feedback compression ban rather than canonicalizing their NaNs.
 */
VkFormat
hk_feedback_raw_format(VkFormat format)
{
   enum pipe_format pf = hk_format_to_pipe_format(format);
   if (!ail_is_valid_pixel_format(pf) || util_format_is_depth_or_stencil(pf) ||
       util_format_is_compressed(pf))
      return VK_FORMAT_UNDEFINED;
   switch (ail_pixel_format[pf].channels) {
   case AGX_CHANNELS_R8:
      return VK_FORMAT_R8_UINT;
   case AGX_CHANNELS_R16:
      return VK_FORMAT_R16_UINT;
   case AGX_CHANNELS_R8G8:
      return VK_FORMAT_R8G8_UINT;
   case AGX_CHANNELS_R32:
      return VK_FORMAT_R32_UINT;
   case AGX_CHANNELS_R16G16:
      return VK_FORMAT_R16G16_UINT;
   case AGX_CHANNELS_R8G8B8A8:
      return VK_FORMAT_R8G8B8A8_UINT;
   case AGX_CHANNELS_R10G10B10A2:
      return VK_FORMAT_A2B10G10R10_UINT_PACK32;
   case AGX_CHANNELS_R32G32:
      return VK_FORMAT_R32G32_UINT;
   case AGX_CHANNELS_R16G16B16A16:
      return VK_FORMAT_R16G16B16A16_UINT;
   case AGX_CHANNELS_R32G32B32A32:
      return VK_FORMAT_R32G32B32A32_UINT;
   default:
      return VK_FORMAT_UNDEFINED;
   }
}

/* Depth and stencil planes compress with the colour scheme of their integer
 * alias (Z32F as R32, S8 as R8). They decompress through raw colour stores of
 * those aliases like colour, and feedback renders keep their ZLS stores raw.
 *
 * D16 keeps the feedback allocation ban: with a feedback loop enabled only by
 * the pipeline (GENERAL layout), compressed D16 failed the
 * attachment_feedback_loop_layout depth_read_write_different_areas cases on
 * G16 while D32 and D32S8 passed.
 */
bool
hk_feedback_is_zs_format(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_D32_SFLOAT:
   case VK_FORMAT_S8_UINT:
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return true;
   default:
      return false;
   }
}

bool
hk_feedback_can_compress(const struct agx_device *dev, VkImageType type,
                         VkFormat format, unsigned samples)
{
   (void)dev;
   return type == VK_IMAGE_TYPE_2D && samples == 1 &&
          (hk_feedback_is_zs_format(format) ||
           hk_feedback_raw_format(format) != VK_FORMAT_UNDEFINED);
}

enum pipe_format
hk_feedback_plane_raw_format(const struct hk_image *image, unsigned plane)
{
   if (plane >= image->plane_count)
      return PIPE_FORMAT_NONE;
   if (image->vk.aspects & VK_IMAGE_ASPECT_COLOR_BIT) {
      VkFormat raw = hk_feedback_raw_format(image->vk.format);
      return raw != VK_FORMAT_UNDEFINED ? hk_format_to_pipe_format(raw)
                                        : PIPE_FORMAT_NONE;
   }
   switch (image->planes[plane].layout.format) {
   case PIPE_FORMAT_Z32_FLOAT:
      return PIPE_FORMAT_R32_UINT;
   case PIPE_FORMAT_S8_UINT:
      return PIPE_FORMAT_R8_UINT;
   default:
      return PIPE_FORMAT_NONE;
   }
}

bool
hk_feedback_image_prefers_raw(const struct hk_image *image, unsigned plane)
{
   if (plane >= ARRAY_SIZE(image->feedback_prefer_raw))
      return false;
   return p_atomic_read(&image->feedback_prefer_raw[plane]);
}

void
hk_feedback_note_decompress(struct hk_image *image, unsigned plane)
{
   if (plane >= ARRAY_SIZE(image->feedback_decompress_count))
      return;
   if (image->vk.external_handle_types != 0 ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                  VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)))
      return;
   if (hk_feedback_image_prefers_raw(image, plane))
      return;
   if (p_atomic_inc_return(&image->feedback_decompress_count[plane]) >=
       HK_FEEDBACK_PREFER_RAW_THRESHOLD)
      p_atomic_set(&image->feedback_prefer_raw[plane], true);
}

/* True if two distinct images overlap in backing BO memory. Disjoint
 * suballocations inside a shared VkDeviceMemory pool do not alias. When a
 * plane's layout size is 0 (synthetic unit-test images), stay conservative.
 */
bool
hk_feedback_images_alias(const struct hk_image *a, const struct hk_image *b)
{
   if (a == b)
      return false;
   unsigned pa_count = MAX2(a->plane_count, 1u);
   unsigned pb_count = MAX2(b->plane_count, 1u);
   for (unsigned p = 0; p < pa_count; ++p) {
      const struct hk_image_plane *pa = &a->planes[p];
      if (!pa->bo)
         continue;
      for (unsigned q = 0; q < pb_count; ++q) {
         const struct hk_image_plane *pb = &b->planes[q];
         if (pa->bo != pb->bo)
            continue;
         if (pa->layout.size_B == 0 || pb->layout.size_B == 0)
            return true;
         uint64_t a0 = pa->offset_B;
         uint64_t a1 = a0 + pa->layout.size_B;
         uint64_t b0 = pb->offset_B;
         uint64_t b1 = b0 + pb->layout.size_B;
         if (a0 < b1 && b0 < a1)
            return true;
      }
   }
   return false;
}

static uint8_t
hk_feedback_plane_mask(const struct hk_image *image, VkImageAspectFlags aspects)
{
   if (!aspects)
      return BITFIELD_MASK(MAX2(image->plane_count, 1u));
   if (image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      return ((aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? BITFIELD_BIT(0) : 0) |
             ((aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? BITFIELD_BIT(1) : 0);
   }
   return BITFIELD_BIT(0);
}

struct hk_feedback_raw {
   const struct hk_image *image;
   unsigned plane, level, layer;
   bool raw;
};

bool
hk_feedback_is_raw(struct hk_cmd_buffer *cmd, const struct hk_image *image,
                   unsigned plane, unsigned level, unsigned layer)
{
   util_dynarray_foreach(&cmd->feedback_raw, struct hk_feedback_raw, entry) {
      if (entry->image == image && entry->plane == plane &&
          entry->level == level && entry->layer == layer)
         return entry->raw;
   }
   return false;
}

bool
hk_feedback_mark_raw(struct hk_cmd_buffer *cmd, const struct hk_image *image,
                     unsigned plane, unsigned level, unsigned layer)
{
   /* A raw store through another image alias can overwrite this image's
    * differently partitioned compression metadata. Do not reuse its state.
    */
   util_dynarray_foreach(&cmd->feedback_raw, struct hk_feedback_raw, entry) {
      if (hk_feedback_images_alias(entry->image, image))
         entry->raw = false;
   }
   util_dynarray_foreach(&cmd->feedback_raw, struct hk_feedback_raw, entry) {
      if (entry->image == image && entry->plane == plane &&
          entry->level == level && entry->layer == layer) {
         entry->raw = true;
         return true;
      }
   }
   struct hk_feedback_raw *entry =
      util_dynarray_grow(&cmd->feedback_raw, struct hk_feedback_raw, 1);
   if (!entry) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }
   *entry = (struct hk_feedback_raw){image, plane, level, layer, true};
   return true;
}

uint64_t
hk_feedback_decompress_bytes(const struct hk_image *image, unsigned plane,
                             unsigned level, bool discard_contents)
{
   if (plane >= image->plane_count)
      return 0;
   const struct ail_layout *layout = &image->planes[plane].layout;
   if (discard_contents) {
      if (!ail_is_level_logically_compressed(layout, level))
         return 0;
      uint64_t start = layout->level_offsets_compressed_B[level];
      uint64_t end = level + 1 < layout->levels &&
                       ail_is_level_allocated_compressed(layout, level + 1)
                        ? layout->level_offsets_compressed_B[level + 1]
                        : layout->compression_layer_stride_B;
      return end > start ? end - start : 0;
   }
   return (uint64_t)u_minify(image->vk.extent.width, level) *
          u_minify(image->vk.extent.height, level) *
          util_format_get_blocksize(layout->format);
}

/* Cache only commands before the current recording point, never global image
 * state. Each CB starts unknown.
 */
void
hk_feedback_invalidate(struct hk_cmd_buffer *cmd)
{
   util_dynarray_clear(&cmd->feedback_raw);
}

void
hk_feedback_invalidate_range(struct hk_cmd_buffer *cmd,
                             const struct hk_image *image,
                             VkImageAspectFlags aspects, unsigned first_level,
                             unsigned levels, unsigned first_layer,
                             unsigned layers)
{
   const uint8_t plane_mask = hk_feedback_plane_mask(image, aspects);
   util_dynarray_foreach(&cmd->feedback_raw, struct hk_feedback_raw, entry) {
      if (entry->image == image) {
         if ((plane_mask & BITFIELD_BIT(entry->plane)) &&
             entry->level >= first_level &&
             entry->level - first_level < levels &&
             entry->layer >= first_layer && entry->layer - first_layer < layers)
            entry->raw = false;
      } else if (hk_feedback_images_alias(entry->image, image)) {
         /* Image aliases can have different mip/layer partitions. */
         entry->raw = false;
      }
   }
}

void
hk_feedback_invalidate_view(struct hk_cmd_buffer *cmd,
                            const struct hk_image_view *view,
                            VkImageAspectFlags aspects)
{
   if (!view)
      return;
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   hk_feedback_invalidate_range(cmd, image, aspects, view->vk.base_mip_level, 1,
                                view->vk.base_array_layer,
                                view->vk.layer_count);
}
