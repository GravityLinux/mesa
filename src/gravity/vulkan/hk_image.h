/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "gravity/layout/layout.h"
#include "util/list.h"
#include "vulkan/vulkan_core.h"

#include "hk_private.h"

#include "vk_format.h"
#include "vk_image.h"

/* Because small images can end up with a layer stride that is not aligned to
 * the 64 KiB sparse block size, we advertise SINGLE_MIPTAIL_BIT so the client
 * binds one logical miptail region and the queue fans it out across layers.
 *
 * When mip_tail_first_lod is strictly between 0 and the image's requested
 * mip_levels (not AIL's expanded hardware level count), we append a logical
 * miptail alias region of size hk_layout_miptail_size_B(layout) right after
 * align64(layout->size_B, HK_SPARSE_ALIGN_B) in VkMemoryRequirements and set
 * imageMipTailOffset to that aligned base size. That keeps
 * imageMipTailOffset + imageMipTailSize <= VkMemoryRequirements::size per
 * VUID-VkSparseMemoryBind-resourceOffset-01099 while letting opaque binds at
 * resourceOffset >= base_size fan out cleanly into each layer's hardware
 * miptail.
 */
#define HK_SPARSE_ALIGN_B 65536

static inline bool
hk_layout_has_miptail_alias(const struct ail_layout *layout,
                            uint32_t mip_levels)
{
   return layout->mip_tail_first_lod > 0 &&
          layout->mip_tail_first_lod < mip_levels;
}

static inline uint64_t
hk_layout_miptail_size_B(const struct ail_layout *layout)
{
   return align64((uint64_t)layout->mip_tail_stride * layout->depth_px,
                  HK_SPARSE_ALIGN_B);
}

struct hk_device_memory;
struct hk_physical_device;

bool hk_apple9_storage_format_supported(VkFormat format);

static VkFormatFeatureFlags2
hk_get_image_plane_format_features(struct hk_physical_device *pdev,
                                   VkFormat vk_format, VkImageTiling tiling);

VkFormatFeatureFlags2
hk_get_image_format_features(struct hk_physical_device *pdevice,
                             VkFormat format, VkImageTiling tiling);

struct hk_image_plane {
   struct ail_layout layout;
   uint64_t addr;
   struct agx_va *va;

   /* Host image copy. On 32-bit, binding records the backing storage but
    * leaves CPU VA available until an individual copy needs a mapping.
    * The BO is owned by the bound VkDeviceMemory.
    */
   struct agx_bo *bo;
   uint64_t offset_B;
   void *map;

   /* With an explicit DRM format modifier layout, the plane sits at this
    * offset within its memory binding. Otherwise planes are consecutive.
    */
   bool has_explicit_offset;
   uint64_t explicit_offset_B;

   /* If the image has sparse residency, its residency is tracked in this
    * secondary page table. Otherwise, this map is NULL.
    */
   struct agx_bo *sparse_map;

   /* Tracking for hk_device_memory VA-alias detection. */
   uint64_t va_bind_bo_key;
   uint64_t va_bind_id;
};

struct hk_image {
   struct vk_image vk;

   /** True if the planes are bound separately
    *
    * This is set based on VK_IMAGE_CREATE_DISJOINT_BIT
    */
   bool disjoint;

   uint8_t plane_count;
   struct hk_image_plane planes[3];

   /* Sticky recording-time hint set atomically once repeated feedback
    * decompressions execute on this image, so later normal render passes also
    * store raw (with a submit-time-elidable decompression) rather than
    * re-compressing and thrashing. Correctness never relies on this alone.
    */
   uint32_t feedback_prefer_raw;

   /* True when cross-submit raw-state tracking is safe (internal, optimal,
    * non-external, non-swapchain, non-sparse compressed image).
    */
   bool feedback_track_cross_submit;

   /* Submit-time execution-order raw subresource tracking, protected by the
    * feedback tracker mutex in hk_feedback.c.
    */
   uint32_t feedback_gpu_decompressions;
   uint64_t feedback_submitted_raw_mask;
   struct list_head feedback_raw_link;

   /* Immutable per-device ID assigned in hk_CreateImage (0 -> conservative
    * wildcard) and whether this image may alias another VkImage's memory
    * (ALIAS_BIT, SPARSE_BINDING_BIT, external/swapchain, or linear). */
   uint64_t sync_id;
   bool has_unsafe_alias;
};

#define HK_IMAGE_SYNC_ALIAS_FLAG (1ull << 63)
#define HK_IMAGE_SYNC_WILDCARD   UINT64_MAX
#define HK_IMAGE_SYNC_ID_MASK    BITFIELD64_MASK(62)

static inline uint64_t
hk_image_sync_token(const struct hk_image *image)
{
   if (!image || !image->sync_id)
      return HK_IMAGE_SYNC_WILDCARD;
   return (image->sync_id & HK_IMAGE_SYNC_ID_MASK) |
          (image->has_unsafe_alias ? HK_IMAGE_SYNC_ALIAS_FLAG : 0);
}

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_image, vk.base, VkImage, VK_OBJECT_TYPE_IMAGE)

/* Opaque capture data of an image: the addresses of each sparse plane and of
 * its residency table, which descriptors embed. Zero where not replayable. */
struct hk_image_plane_capture_data {
   uint64_t va, residency;
};

struct hk_image_capture_data {
   struct hk_image_plane_capture_data planes[3];
};

/* Image views have no capture data of their own. */
#define HK_IMAGE_VIEW_CAPTURE_DATA_SIZE 4

static inline uint64_t
hk_image_plane_base_address(const struct hk_image_plane *plane)
{
   return plane->addr;
}

static inline uint64_t
hk_image_base_address(const struct hk_image *image, uint8_t plane)
{
   return hk_image_plane_base_address(&image->planes[plane]);
}

static inline enum pipe_format
hk_format_to_pipe_format(VkFormat vkformat)
{
   switch (vkformat) {
   case VK_FORMAT_R10X6_UNORM_PACK16:
   case VK_FORMAT_R12X4_UNORM_PACK16:
      return PIPE_FORMAT_R16_UNORM;
   case VK_FORMAT_R10X6G10X6_UNORM_2PACK16:
   case VK_FORMAT_R12X4G12X4_UNORM_2PACK16:
      return PIPE_FORMAT_R16G16_UNORM;
   default:
      return vk_format_to_pipe_format(vkformat);
   }
}

static inline uint8_t
hk_image_aspects_to_plane(const struct hk_image *image,
                          VkImageAspectFlags aspectMask)
{
   /* Must only be one aspect unless it's depth/stencil */
   assert(aspectMask ==
             (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) ||
          util_bitcount(aspectMask) == 1);

   switch (aspectMask) {
   default:
      assert(aspectMask != VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT);
      return 0;

   case VK_IMAGE_ASPECT_STENCIL_BIT:
      return image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT;

   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return 1;

   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return 2;
   }
}

struct agx_device;
bool hk_can_compress_format(const struct agx_device *dev, VkFormat format);

struct hk_cmd_buffer;
void hk_clear_image(struct hk_cmd_buffer *cmd, struct hk_image *image,
                    enum pipe_format view_format, const uint32_t *clear_value,
                    const VkImageSubresourceRange *range, bool whole_3d);
