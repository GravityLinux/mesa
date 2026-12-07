/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "gravity/lib/agx_apple9.h"
#include "hk_image_view.h"
#include "util/format/u_format.h"
#include "util/half_float.h"
#include "vulkan/vulkan_core.h"

#include "agx_helpers.h"
#include "agx_hw.h"
#include "agx_nir_texture.h"
#include "hk_device.h"
#include "hk_descriptor_set.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_physical_device.h"

#include "layout.h"
#include "vk_format.h"
#include "vk_meta.h"

enum hk_desc_usage {
   HK_DESC_USAGE_SAMPLED,
   HK_DESC_USAGE_STORAGE,
   HK_DESC_USAGE_INPUT,
   HK_DESC_USAGE_BG_EOT,
   HK_DESC_USAGE_LAYERED_BG_EOT,
};

static bool
hk_image_view_type_is_array(VkImageViewType view_type)
{
   switch (view_type) {
   case VK_IMAGE_VIEW_TYPE_1D:
   case VK_IMAGE_VIEW_TYPE_2D:
   case VK_IMAGE_VIEW_TYPE_3D:
   case VK_IMAGE_VIEW_TYPE_CUBE:
      return false;

   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      return true;

   default:
      UNREACHABLE("Invalid image view type");
   }
}

static enum agx_texture_dimension
translate_image_view_type(VkImageViewType view_type, bool msaa, bool layered,
                          enum hk_desc_usage usage)
{
   if (usage == HK_DESC_USAGE_INPUT ||
       (usage == HK_DESC_USAGE_LAYERED_BG_EOT && layered)) {
      return msaa ? AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED
                  : AGX_TEXTURE_DIMENSION_2D_ARRAY;
   }

   /* For background/EOT, we ignore the application-provided view type */
   if (usage == HK_DESC_USAGE_BG_EOT || usage == HK_DESC_USAGE_LAYERED_BG_EOT) {
      return msaa ? AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED
                  : AGX_TEXTURE_DIMENSION_2D;
   }

   bool cubes_to_2d = usage != HK_DESC_USAGE_SAMPLED;

   switch (view_type) {
   case VK_IMAGE_VIEW_TYPE_1D:
   case VK_IMAGE_VIEW_TYPE_2D:
      return msaa ? AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED
                  : AGX_TEXTURE_DIMENSION_2D;

   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
      return msaa ? AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED
                  : AGX_TEXTURE_DIMENSION_2D_ARRAY;

   case VK_IMAGE_VIEW_TYPE_3D:
      assert(!msaa);
      return AGX_TEXTURE_DIMENSION_3D;

   case VK_IMAGE_VIEW_TYPE_CUBE:
      assert(!msaa);
      return cubes_to_2d ? AGX_TEXTURE_DIMENSION_2D_ARRAY
                         : AGX_TEXTURE_DIMENSION_CUBE;

   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      assert(!msaa);
      return cubes_to_2d ? AGX_TEXTURE_DIMENSION_2D_ARRAY
                         : AGX_TEXTURE_DIMENSION_CUBE_ARRAY;

   default:
      UNREACHABLE("Invalid image view type");
   }
}

static enum pipe_swizzle
vk_swizzle_to_pipe(VkComponentSwizzle swizzle)
{
   switch (swizzle) {
   case VK_COMPONENT_SWIZZLE_R:
      return PIPE_SWIZZLE_X;
   case VK_COMPONENT_SWIZZLE_G:
      return PIPE_SWIZZLE_Y;
   case VK_COMPONENT_SWIZZLE_B:
      return PIPE_SWIZZLE_Z;
   case VK_COMPONENT_SWIZZLE_A:
      return PIPE_SWIZZLE_W;
   case VK_COMPONENT_SWIZZLE_ONE:
      return PIPE_SWIZZLE_1;
   case VK_COMPONENT_SWIZZLE_ZERO:
      return PIPE_SWIZZLE_0;
   default:
      UNREACHABLE("Invalid component swizzle");
   }
}

static enum pipe_format
get_stencil_format(enum pipe_format format)
{
   /* Note: R8 is not a stencil format, but our copy code will internally cast
    * between R8 and S8. It's simplest to handle here.
    */
   switch (format) {
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_S8_UINT:
      return PIPE_FORMAT_S8_UINT;
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
      return PIPE_FORMAT_X24S8_UINT;
   case PIPE_FORMAT_S8_UINT_Z24_UNORM:
      return PIPE_FORMAT_S8X24_UINT;
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
      return PIPE_FORMAT_X32_S8X24_UINT;
   default:
      UNREACHABLE("Unsupported depth/stencil format");
   }
}

struct hk_3d {
   unsigned x, y, z;
};

static struct hk_3d
view_denominator(struct hk_image_view *view)
{
   enum pipe_format view_format = hk_format_to_pipe_format(view->vk.format);
   enum pipe_format img_format =
      hk_format_to_pipe_format(view->vk.image->format);

   if (util_format_is_compressed(view_format)) {
      /*
       * We can do an uncompressed view of a compressed image but not the other
       * way around.
       */
      assert(util_format_is_compressed(img_format));
      assert(util_format_get_blockwidth(img_format) ==
             util_format_get_blockwidth(view_format));
      assert(util_format_get_blockheight(img_format) ==
             util_format_get_blockheight(view_format));
      assert(util_format_get_blockdepth(img_format) ==
             util_format_get_blockdepth(view_format));

      return (struct hk_3d){1, 1, 1};
   }

   if (!util_format_is_compressed(img_format)) {
      /* Both formats uncompressed */
      return (struct hk_3d){1, 1, 1};
   }

   /* Else, img is compressed but view is not */
   return (struct hk_3d){
      util_format_get_blockwidth(img_format),
      util_format_get_blockheight(img_format),
      util_format_get_blockdepth(img_format),
   };
}

/* Width in blocks of an uncompressed alias of one level of a block-compressed
 * image. The hardware tiles the alias from its width, so a level of the large
 * miptree that is padded on the left needs its padded block stride: otherwise
 * every tile row after the first lands one tile early. The descriptor has no
 * separate stride for tiled layouts, so the alias is that much wider.
 *
 * Driver-internal views (copies, blits, clears) address texels explicitly and
 * use the padded width everywhere. Application views use it for everything
 * but sampling: storage, attachments and their reloads then agree with the
 * image's tiling, and storage size queries read the logical width kept in
 * alias_width_el. Sampled descriptors of application views keep the logical
 * width, so normalized coordinates and size queries stay exact, but texels
 * after the first tile row of a padded level come from the wrong place.
 * Correcting that would cost every sample of every non-constant descriptor,
 * so dEQP texel_view_compatible ...texture.astc_8x* stay expected failures
 * (src/asahi/ci/asahi-agx2-fails.txt).
 */
static void
hk_apple9_block_alias_extent(const struct ail_layout *layout, unsigned level,
                             unsigned *out_w, unsigned *out_h)
{
   if (level >= layout->mip_tail_first_lod) {
      *out_w = u_minify(util_next_power_of_two(
         util_format_get_nblocksx(layout->format, layout->width_px)), level);
      *out_h = u_minify(util_next_power_of_two(
         util_format_get_nblocksy(layout->format, layout->height_px)), level);
   } else {
      *out_w = MAX2(util_format_get_nblocksx(layout->format,
                                             u_minify(layout->width_px, level)),
                    layout->stride_el[level]);
      *out_h = util_format_get_nblocksy(layout->format,
                                        u_minify(layout->height_px, level));
   }
}

static unsigned
alias_width_el(struct hk_image_view *view, unsigned view_plane,
               enum hk_desc_usage usage, const struct ail_layout *layout,
               unsigned level, unsigned denom_x)
{
   unsigned width_el = DIV_ROUND_UP(u_minify(layout->width_px, level), denom_x);
   bool internal =
      view->vk.create_flags & VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA;

   if (layout->tiling != AIL_TILING_GPU ||
       (usage == HK_DESC_USAGE_SAMPLED && !internal))
      return width_el;

   unsigned padded_el = MAX2(width_el, layout->stride_el[level]);
   view->planes[view_plane].alias_width_el =
      padded_el != width_el ? width_el : 0;
   return padded_el;
}

static enum pipe_format
format_for_plane(const struct hk_image_view *view, unsigned view_plane)
{
   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(view->vk.format);

   assert(ycbcr_info || view_plane == 0);
   VkFormat plane_format =
      ycbcr_info ? ycbcr_info->planes[view_plane].format : view->vk.format;

   enum pipe_format p_format = hk_format_to_pipe_format(plane_format);
   if (view->vk.aspects == VK_IMAGE_ASPECT_STENCIL_BIT)
      p_format = get_stencil_format(p_format);

   return p_format;
}

static void
fill_texture_desc(struct hk_image_view *view, unsigned view_plane,
                  enum hk_desc_usage usage,
                  struct agx_apple9_texture_desc *out)
{
   struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
   const uint8_t image_plane = view->planes[view_plane].image_plane;
   struct hk_image_plane *plane = &image->planes[image_plane];
   struct ail_layout *layout = &plane->layout;
   uint64_t base_addr = hk_image_base_address(image, image_plane);

   bool cubes_to_2d = usage != HK_DESC_USAGE_SAMPLED;

   unsigned level = view->vk.base_mip_level;
   unsigned layer = view->vk.base_array_layer;

   /* AIL stores each Z slice as a complete XY miptree. Storage slicing
    * shifts the base without changing that miptree's physical geometry.
    * Other descriptor uses must ignore VkImageViewSlicedCreateInfoEXT.
    */
   if (usage == HK_DESC_USAGE_STORAGE &&
       view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D)
      layer = view->vk.storage.z_slice_offset;

   enum pipe_format p_format = format_for_plane(view, view_plane);
   const struct util_format_description *desc =
      util_format_description(p_format);

   struct hk_3d denom = view_denominator(view);

   uint8_t format_swizzle[4] = {
      desc->swizzle[0],
      desc->swizzle[1],
      desc->swizzle[2],
      desc->swizzle[3],
   };

   /* Different APIs have different depth/stencil swizzle rules. Vulkan expects
    * R001 behaviour, override here because Mesa's format table is not that.
    */
   if (util_format_is_depth_or_stencil(p_format)) {
      format_swizzle[0] = PIPE_SWIZZLE_X;
      format_swizzle[1] = PIPE_SWIZZLE_0;
      format_swizzle[2] = PIPE_SWIZZLE_0;
      format_swizzle[3] = PIPE_SWIZZLE_1;
   }

   /* We only have a single swizzle for the user swizzle and the format
    * fixup, so compose them now.
    */
   uint8_t out_swizzle[4];
   uint8_t view_swizzle[4] = {
      vk_swizzle_to_pipe(view->vk.swizzle.r),
      vk_swizzle_to_pipe(view->vk.swizzle.g),
      vk_swizzle_to_pipe(view->vk.swizzle.b),
      vk_swizzle_to_pipe(view->vk.swizzle.a),
   };

   unsigned layers = view->vk.layer_count;
   if (view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D) {
      layers = DIV_ROUND_UP(layout->depth_px, denom.z);
   } else if (!cubes_to_2d &&
              (view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
               view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)) {
      layers /= 6;
   }

   util_format_compose_swizzles(format_swizzle, view_swizzle, out_swizzle);

   *out = (struct agx_apple9_texture_desc){0};
   out->dimension = translate_image_view_type(
      view->vk.view_type, view->vk.image->samples > 1, layers > 1, usage);
   /* Apple9 texture instructions must match the descriptor's arrayness:
    * a mismatch drops the layer and level coordinates. D3D12 binds 2D
    * views to array declarations and the reverse, so with the
    * hk_apple9_arrayed_2d_views driconf option sampled 1D/2D views are
    * one-layer arrays, and hk_apple9_lower_tex_2d_as_array samples every
    * 2D texture as one. */
   struct hk_device *dev =
      container_of(view->vk.base.device, struct hk_device, vk);
   if (hk_device_physical(dev)->apple9_layered_2d &&
       usage == HK_DESC_USAGE_SAMPLED) {
      if (out->dimension == AGX_TEXTURE_DIMENSION_2D)
         out->dimension = AGX_TEXTURE_DIMENSION_2D_ARRAY;
      else if (out->dimension == AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED)
         out->dimension = AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED;
   }
   out->layout = agx_translate_layout(layout->tiling);
   out->channels = ail_pixel_format[p_format].channels;
   out->type = ail_pixel_format[p_format].type;
   for (unsigned c = 0; c < 4; ++c)
      out->swizzle[c] = agx_channel_from_pipe(out_swizzle[c]);

   if (denom.x > 1) {
      assert(view->vk.level_count == 1);
      assert(view->vk.layer_count == 1);

      out->address = base_addr + ail_get_layer_level_B(layout, layer, level);
      if (usage == HK_DESC_USAGE_STORAGE && layout->tiling == AIL_TILING_GPU) {
         hk_apple9_block_alias_extent(layout, level, &out->width, &out->height);
         out->first_level = 0;
         out->last_level = 0;
      } else {
         out->width =
            alias_width_el(view, view_plane, usage, layout, level, denom.x);
         out->height =
            DIV_ROUND_UP(u_minify(layout->height_px, level), denom.y);
         out->first_level = 0;
         out->last_level = 1;
      }
   } else {
      out->address = base_addr + ail_get_layer_offset_B(layout, layer);
      out->width = layout->width_px;
      out->height = layout->height_px;
      out->first_level = level;
      out->last_level = level + view->vk.level_count - 1;
   }

   /* Sparse resident textures point at a userspace secondary page table
    * (folio-aligned at page 0 of the target layer for non-aliased views).
    * Internal block-aliased transfer views offset into a single mip level and
    * read through the RO shadow VA instead. */
   if (plane->sparse_map) {
      if (denom.x == 1) {
         out->mode = AGX_IMAGE_MODE_SPARSE;
         out->address = plane->sparse_map->va->addr +
                        ail_page_to_sparse_index_el(layout, layer, 0) *
                           AIL_SPARSE_ELSIZE_B;
      } else if (hk_va_has_ro_shadow(dev, base_addr)) {
         out->address = agx_rw_addr_to_ro(&dev->dev, out->address);
      }
   }

   out->srgb = (desc->colorspace == UTIL_FORMAT_COLORSPACE_SRGB);
   out->srgb_2_channel = out->srgb && util_format_colormask(desc) == 0x3;
   out->unk_mipmapped =
      (denom.x > 1 && usage == HK_DESC_USAGE_STORAGE) ? false : layout->levels > 1;

   if (layout->compressed) {
      out->compressed = true;
      out->acceleration_buffer = base_addr + layout->metadata_offset_B +
                                 (layer * layout->compression_layer_stride_B);
   }

   assert((layout->tiling != AIL_TILING_LINEAR) ||
          hk_image_view_type_is_array(view->vk.view_type) || (layers == 1));
   out->depth = layers;
   out->samples = view->vk.image->samples;

   if (layout->tiling == AIL_TILING_LINEAR) {
      out->linear_stride_B = ail_get_linear_stride_B(layout, 0);
   } else {
      out->page_aligned_layers = layout->page_aligned_layers;
   }
}

/* Per-view texture metadata read by shader queries and bounds checks. */
static void
fill_texture_info(uint32_t *data, const struct agx_apple9_texture_desc *desc)
{
   memset(data, 0, AGX_APPLE9_TEXTURE_INFO_STRIDE);
   data[0] = u_minify(desc->width, desc->first_level);
   data[1] = u_minify(desc->height, desc->first_level);
   data[2] = desc->dimension == AGX_TEXTURE_DIMENSION_3D
                ? u_minify(desc->depth, desc->first_level)
                : desc->depth;
   data[3] = desc->address == AGX_ZERO_PAGE_ADDRESS
                ? 0
                : desc->last_level - desc->first_level + 1;
   data[4] = (desc->dimension == AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED ||
              desc->dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED)
                ? desc->samples
                : 1;
   for (unsigned c = 0; c < 4; ++c) {
      unsigned swizzle = desc->swizzle[c] == AGX_CHANNEL_0   ? PIPE_SWIZZLE_0
                         : desc->swizzle[c] == AGX_CHANNEL_1 ? PIPE_SWIZZLE_1
                                                             : desc->swizzle[c];
      data[7] |= swizzle << (3 * c);
   }
}

/* Populate the 24-byte software addressing sideband for storage image atomics
 * and MSAA storage sample addressing. */
static void
fill_storage_addr_info(struct hk_image_view *view,
                       struct agx_image_addr_info *out)
{
   struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
   const uint8_t image_plane = view->planes[0].image_plane;
   const struct ail_layout *layout = &image->planes[image_plane].layout;
   uint64_t base_addr = hk_image_base_address(image, image_plane);
   unsigned level = view->vk.base_mip_level;
   unsigned layer = view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D
                       ? view->vk.storage.z_slice_offset
                       : view->vk.base_array_layer;
   bool msaa = image->vk.samples > 1;
   struct hk_3d denom = view_denominator(view);

   *out = (struct agx_image_addr_info){
      .base = base_addr + ail_get_layer_level_B(layout, layer, level),
      .layer_stride_B = layout->layer_stride_B,
   };

   if (!msaa && layout->tiling == AIL_TILING_LINEAR) {
      out->is_linear = 1;
      out->stride_B = ail_get_linear_stride_B(layout, level);
      return;
   }

   if (!layout->compressed && layout->writeable_image) {
      struct ail_tile ts = layout->tilesize_el[level];
      unsigned w_px;
      if (msaa) {
         assert(denom.x == 1 && "no MSAA of block-compressed");
         w_px = u_minify(layout->width_px, level);
         out->samples_log2 = util_logbase2(image->vk.samples);
      } else if (denom.x > 1) {
         if (layout->tiling == AIL_TILING_GPU) {
            unsigned h_px;
            hk_apple9_block_alias_extent(layout, level, &w_px, &h_px);
         } else {
            w_px = alias_width_el(view, 0, HK_DESC_USAGE_STORAGE, layout, level,
                                  denom.x);
         }
      } else {
         w_px = u_minify(layout->width_px, level);
      }
      out->stride_B = align(w_px, ts.width_el);
      out->tile_w_px = ts.width_el;
      out->tile_h_px = ts.height_el;
   }
}

/* Image views own the immutable native descriptor bytes. The writer adds
 * residency and the PBE allocation, whose lifetimes are separate from this
 * initialization (internal views do not allocate native storage PBEs).
 */
static VkResult
hk_apple9_init_view_descriptors(struct hk_device *dev,
                                struct hk_image_view *view)
{
   float min_lod = MAX2(view->vk.min_lod - view->vk.base_mip_level, 0.0);
   for (unsigned p = 0; p < view->plane_count; ++p) {
      for (unsigned input = 0; input < 2; ++input) {
         struct hk_apple9_image_part *part = input ? &view->planes[p].apple9_ia
                                                   : &view->planes[p].apple9_sampled;
         struct agx_apple9_texture_desc desc;
         fill_texture_desc(view, p,
                           input ? HK_DESC_USAGE_INPUT : HK_DESC_USAGE_SAMPLED,
                           &desc);
         part->min_lod_fp16 = _mesa_float_to_half(min_lod);
         part->min_lod_uint16 = min_lod;
         if (!agx_apple9_pack_texture(part->texture, dev->dev.chip, &desc)) {
            agx_apple9_set_null_texture(part->texture);
            VkImageUsageFlags req = input ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT
                                          : VK_IMAGE_USAGE_SAMPLED_BIT;
            if (view->vk.usage & req)
               return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         fill_texture_info(part->texture_info, &desc);
      }
   }

   if (view->plane_count != 1)
      return VK_SUCCESS;

   struct agx_apple9_texture_desc ro_storage;
   fill_texture_desc(view, 0, HK_DESC_USAGE_STORAGE, &ro_storage);

   struct hk_apple9_storage_descriptor *storage = &view->apple9_storage;
   *storage = (struct hk_apple9_storage_descriptor){0};
   fill_storage_addr_info(view, &storage->addr);
   enum pipe_format format = vk_format_to_pipe_format(view->vk.format);
   storage->size_B = util_format_get_blocksize(format);

   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   unsigned image_plane = view->planes[0].image_plane;
   const struct ail_layout *layout = &image->planes[image_plane].layout;
   struct hk_3d denom = view_denominator(view);
   unsigned w = DIV_ROUND_UP(u_minify(layout->width_px, view->vk.base_mip_level),
                             denom.x);
   unsigned h = DIV_ROUND_UP(u_minify(layout->height_px, view->vk.base_mip_level),
                             denom.y);
   unsigned d = view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D
                   ? view->vk.storage.z_slice_count
                   : view->vk.layer_count;
   storage->extent[0] = w;
   storage->extent[1] = view->vk.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY ? d : h;
   storage->extent[2] = d;
   storage->extent[3] = image->vk.samples;

   const bool block_view = util_format_is_compressed(layout->format);
   const bool alias_3d = view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D &&
                         block_view && !vk_format_is_compressed(view->vk.format);
   const bool allow_sparse_alias =
      image->planes[image_plane].sparse_map == NULL ||
      (view->vk.create_flags & VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA);
   const bool linear_2d_3d = alias_3d && d > 1 &&
                             layout->tiling == AIL_TILING_GPU &&
                             allow_sparse_alias;
   enum pipe_format pbe_fmt = format_for_plane(view, 0);
   if (pbe_fmt == PIPE_FORMAT_S8_UINT)
      pbe_fmt = PIPE_FORMAT_R8_UINT;

   if (linear_2d_3d) {
      unsigned bs = util_format_get_blocksize(pbe_fmt);
      uint64_t plane_base = hk_image_base_address(image, image_plane);
      uint64_t base = plane_base +
         ail_get_layer_level_B(layout, view->vk.storage.z_slice_offset,
                               view->vk.base_mip_level);
      uint64_t ro_base =
         (image->planes[image_plane].sparse_map != NULL &&
          hk_va_has_ro_shadow(dev, plane_base))
            ? agx_rw_addr_to_ro(&dev->dev, base)
            : base;
      uint64_t size_el = DIV_ROUND_UP(
         (uint64_t)(d - 1) * layout->layer_stride_B +
            ail_get_level_size_B(layout, view->vk.base_mip_level),
         bs);
      uint64_t rows = DIV_ROUND_UP(size_el, AGX_TEXTURE_BUFFER_WIDTH);

      ro_storage.dimension = AGX_TEXTURE_DIMENSION_2D;
      ro_storage.layout = AGX_LAYOUT_LINEAR;
      ro_storage.width = AGX_TEXTURE_BUFFER_WIDTH;
      ro_storage.height = MAX2(rows, 1);
      ro_storage.depth = 1;
      ro_storage.first_level = 0;
      ro_storage.last_level = 0;
      ro_storage.unk_mipmapped = false;
      ro_storage.mode = AGX_IMAGE_MODE_NORMAL;
      ro_storage.address = ro_base;
      ro_storage.linear_stride_B = AGX_TEXTURE_BUFFER_WIDTH * bs;
      if (rows <= AGX_TEXTURE_BUFFER_MAX_HEIGHT &&
          agx_apple9_pack_texture(storage->texture, dev->dev.chip, &ro_storage)) {
         storage->native_ok |= HK_APPLE9_STORAGE_LINEAR_2D_INDEX;
         unsigned phys_w, phys_h;
         hk_apple9_block_alias_extent(layout, view->vk.base_mip_level,
                                      &phys_w, &phys_h);
         struct ail_tile ts = layout->tilesize_el[view->vk.base_mip_level];
         storage->alias_3d.layer_stride_el = layout->layer_stride_B / bs;
         storage->alias_3d.aligned_width_el = align(phys_w, ts.width_el);
         storage->alias_3d.tile_w_el = ts.width_el;
         storage->alias_3d.tile_h_el = ts.height_el;
      } else {
         agx_apple9_set_null_texture(storage->texture);
      }
   } else {
      if (!agx_apple9_pack_texture(storage->texture, dev->dev.chip, &ro_storage))
         agx_apple9_set_null_texture(storage->texture);
      if (image->planes[image_plane].sparse_map != NULL)
         storage->native_ok |= HK_APPLE9_STORAGE_SPARSE;
   }

   /* Pack the inline native Apple9 PBE descriptor directly into the 128-byte
    * storage descriptor (slot 2, offset 64). Layered views (1D/2D arrays,
    * cubes, cube arrays, and 3D views whose depth slices share AIL's array
    * layer stride) use a single 2D-array PBE addressed via IMAGE_WRITE_LAYERED;
    * MSAA views and multi-slice 3D block-texel aliases use a 16384-wide linear
    * 2D-buffer PBE addressed via tiled sample/block coordinates. */
   agx_apple9_set_null_pbe(storage->pbe);
   if ((view->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
       hk_apple9_native_store_format(pbe_fmt) &&
       hk_apple9_native_store_image(image, image_plane)) {
      bool ok = false;
      if (image->vk.samples > 1) {
         unsigned bs = util_format_get_blocksize(pbe_fmt);
         uint64_t size_sa = ((uint64_t)view->vk.layer_count *
                             layout->layer_stride_B) / bs;
         uint64_t rows = DIV_ROUND_UP(size_sa, AGX_TEXTURE_BUFFER_WIDTH);
         uint64_t base = hk_image_base_address(image, image_plane) +
            ail_get_layer_level_B(layout, view->vk.base_array_layer,
                                  view->vk.base_mip_level);
         if (rows <= AGX_TEXTURE_BUFFER_MAX_HEIGHT) {
            struct ail_layout ms_pbe = {
               .width_px = AGX_TEXTURE_BUFFER_WIDTH,
               .height_px = MAX2(rows, 1),
               .depth_px = 1, .sample_count_sa = 1, .levels = 1,
               .tiling = AIL_TILING_LINEAR, .format = pbe_fmt,
               .linear_stride_B = AGX_TEXTURE_BUFFER_WIDTH * bs,
            };
            ok = agx_apple9_pack_pbe(storage->pbe, dev->dev.chip, pbe_fmt,
                                     &ms_pbe, base, 0, 0, 1, false,
                                     AGX_TEXTURE_DIMENSION_2D);
         }
      } else if (linear_2d_3d) {
         unsigned bs = util_format_get_blocksize(pbe_fmt);
         uint64_t size_el = DIV_ROUND_UP(
            (uint64_t)(d - 1) * layout->layer_stride_B +
               ail_get_level_size_B(layout, view->vk.base_mip_level),
            bs);
         uint64_t rows = DIV_ROUND_UP(size_el, AGX_TEXTURE_BUFFER_WIDTH);
         uint64_t base = hk_image_base_address(image, image_plane) +
            ail_get_layer_level_B(layout, view->vk.storage.z_slice_offset,
                                  view->vk.base_mip_level);
         if (rows <= AGX_TEXTURE_BUFFER_MAX_HEIGHT) {
            struct ail_layout alias_pbe = {
               .width_px = AGX_TEXTURE_BUFFER_WIDTH,
               .height_px = MAX2(rows, 1),
               .depth_px = 1, .sample_count_sa = 1, .levels = 1,
               .tiling = AIL_TILING_LINEAR, .format = pbe_fmt,
               .linear_stride_B = AGX_TEXTURE_BUFFER_WIDTH * bs,
            };
            ok = agx_apple9_pack_pbe(storage->pbe, dev->dev.chip, pbe_fmt,
                                     &alias_pbe, base, 0, 0, 1, false,
                                     AGX_TEXTURE_DIMENSION_2D);
         }
      } else {
         struct ail_layout pbe_layout;
         unsigned pbe_level;
         if (hk_apple9_native_store_view_layout(layout, pbe_fmt,
                                                view->vk.base_mip_level,
                                                &pbe_layout, &pbe_level)) {
            VkImageViewType type = view->vk.view_type;
            bool slices = type == VK_IMAGE_VIEW_TYPE_3D;
            bool layered = type != VK_IMAGE_VIEW_TYPE_2D &&
                           type != VK_IMAGE_VIEW_TYPE_1D;
            unsigned first = slices ? view->vk.storage.z_slice_offset
                                    : view->vk.base_array_layer;
            unsigned count = slices ? view->vk.storage.z_slice_count
                             : layered ? view->vk.layer_count : 1;
            const unsigned base_level = block_view ? view->vk.base_mip_level : 0;
            uint64_t base = hk_image_base_address(image, image_plane) +
               ail_get_layer_level_B(layout, first, base_level);
            ok = agx_apple9_pack_pbe(
               storage->pbe, dev->dev.chip, pbe_fmt, &pbe_layout, base, 0,
               pbe_level, count, layered,
               layered ? AGX_TEXTURE_DIMENSION_2D_ARRAY
                       : AGX_TEXTURE_DIMENSION_2D);
            if (ok && layered && dev->g17g_pbe.bo) {
               /* G17G layered PBEs drop the layer (every layer of a 2D-array
                * store lands in layer 0 on M5), so give each layer or 3D
                * slice its own 2D PBE, indexed pbe_index + layer, as the
                * silicon-verified old driver did. */
               uint8_t *pbes = malloc((size_t)count * AGX_APPLE9_TEXTURE_TABLE_STRIDE);
               ok = pbes != NULL;
               for (unsigned i = 0; ok && i < count; ++i) {
                  uint64_t layer_base = hk_image_base_address(image, image_plane) +
                     ail_get_layer_level_B(layout, first + i, base_level);
                  ok = agx_apple9_pack_pbe(
                     pbes + i * AGX_APPLE9_TEXTURE_TABLE_STRIDE, dev->dev.chip,
                     pbe_fmt, &pbe_layout, layer_base, 0, pbe_level, 1, false,
                     AGX_TEXTURE_DIMENSION_2D);
               }
               if (ok) {
                  storage->pbe_index = hk_g17g_pbe_alloc_n(dev, pbes, count);
                  view->g17g_pbe_count = storage->pbe_index ? count : 0;
               }
               free(pbes);
               goto pbe_done;
            }
         }
      }
      if (!ok) {
         agx_apple9_set_null_pbe(storage->pbe);
      } else {
         storage->pbe_index = hk_g17g_pbe_alloc(dev, storage->pbe);
         view->g17g_pbe_count = storage->pbe_index ? 1 : 0;
      }
   }
pbe_done:
   return VK_SUCCESS;
}

static void
hk_apple9_init_render_view(struct hk_image_view *view)
{
   const struct hk_device *dev =
      container_of(view->vk.base.device, struct hk_device, vk);
   for (unsigned layered = 0; layered < 2; ++layered) {
      struct hk_apple9_render_view *out = &view->apple9_render[layered];
      struct agx_apple9_texture_desc desc;
      fill_texture_desc(view, 0,
                        layered ? HK_DESC_USAGE_LAYERED_BG_EOT
                                : HK_DESC_USAGE_BG_EOT,
                        &desc);
      out->array =
         desc.dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY ||
         desc.dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED;
      out->dimensions[0] = u_minify(desc.width, desc.first_level);
      out->dimensions[1] = u_minify(desc.height, desc.first_level);
      out->dimensions[2] = desc.depth;
      out->dimensions[3] = desc.last_level - desc.first_level + 1;
      /* Tile words retain encoded sRGB. Hardware reloads must not decode it. */
      desc.srgb = desc.srgb_2_channel = false;
      out->texture_valid =
         agx_apple9_pack_texture(out->texture, dev->dev.chip, &desc);
      out->store_valid = hk_apple9_image_view_eot(view, layered, false, out->store);
   }
}

static VkResult
hk_image_view_init(struct hk_device *dev, struct hk_image_view *view,
                   const VkImageViewCreateInfo *pCreateInfo)
{
   VK_FROM_HANDLE(hk_image, image, pCreateInfo->image);
   memset(view, 0, sizeof(*view));

   vk_image_view_init(&dev->vk, &view->vk, pCreateInfo);

   /* First, figure out which image planes we need. For depth/stencil, we only
    * have one aspect viewed at a time.
    */
   if (image->vk.aspects &
       (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {

      view->plane_count = 1;
      view->planes[0].image_plane =
         hk_image_aspects_to_plane(image, view->vk.aspects);
   } else {
      /* For other formats, retrieve the plane count from the aspect mask
       * and then walk through the aspect mask to map each image plane
       * to its corresponding view plane
       */
      assert(util_bitcount(view->vk.aspects) ==
             vk_format_get_plane_count(view->vk.format));
      view->plane_count = 0;
      u_foreach_bit(aspect_bit, view->vk.aspects) {
         view->planes[view->plane_count++].image_plane =
            hk_image_aspects_to_plane(image, 1u << aspect_bit);
      }
   }

   VkResult result = hk_apple9_init_view_descriptors(dev, view);
   if (result != VK_SUCCESS)
      return result;
   if (view->plane_count == 1 &&
       ((view->vk.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        (view->vk.create_flags & VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA))) {
      hk_apple9_init_render_view(view);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyImageView(VkDevice _device, VkImageView imageView,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   VK_FROM_HANDLE(hk_image_view, view, imageView);

   if (!view)
      return;

   hk_g17g_pbe_free_n(dev, view->apple9_storage.pbe_index, view->g17g_pbe_count);
   vk_image_view_finish(&view->vk);
   vk_free2(&dev->vk.alloc, pAllocator, view);
}

bool
hk_apple9_native_store_image(const struct hk_image *image, unsigned plane)
{
   /* Sparse images write natively too: their primary VA maps scratch_bo
    * read-write on unbound pages, so PBE writes to unbound tiles discard
    * cleanly without faulting while hardware sparse_map serves reads. */
   return !image->planes[plane].layout.compressed;
}

bool
hk_apple9_native_store_view_layout(const struct ail_layout *layout,
                                   enum pipe_format view_format, unsigned level,
                                   struct ail_layout *out, unsigned *out_level)
{
   if (util_format_get_blocksize(layout->format) !=
       util_format_get_blocksize(view_format))
      return false;
   if (!util_format_is_compressed(layout->format)) {
      *out = *layout;
      *out_level = level;
      return true;
   }
   /* A block-texel view of a block-compressed image
    * (VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) writes the level's
    * blocks as texels of an uncompressed single-level image. Its extent is
    * the padded block count (see alias_width_el), except in the power-of-two
    * tail, where compressed levels are allocated at their rounded-then-
    * minified extent. ail then places every texel where the compressed
    * layout keeps the block: all levels of BC1/3/6/7, BC4, ETC2 and ASTC
    * 4x4/8x8/10x5/12x12 images of 1..1100 texels per side agree. */
   if (layout->tiling != AIL_TILING_GPU || level >= layout->levels)
      return false;
   unsigned w, h;
   hk_apple9_block_alias_extent(layout, level, &w, &h);
   *out = (struct ail_layout){
      .width_px = w, .height_px = h, .depth_px = 1, .sample_count_sa = 1,
      .levels = 1, .tiling = AIL_TILING_GPU, .format = view_format,
      .writeable_image = true,
   };
   ail_make_miptree(out);
   *out_level = 0;
   return true;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateImageView(VkDevice _device, const VkImageViewCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator, VkImageView *pView)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   struct hk_image_view *view;
   VkResult result;

   view = vk_alloc2(&dev->vk.alloc, pAllocator, sizeof(*view), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = hk_image_view_init(dev, view, pCreateInfo);
   if (result != VK_SUCCESS) {
      hk_DestroyImageView(_device, hk_image_view_to_handle(view), pAllocator);
      return result;
   }

   *pView = hk_image_view_to_handle(view);

   return VK_SUCCESS;
}

bool
hk_apple9_image_view_eot(const struct hk_image_view *view, bool layered, bool raw, void *out)
{
   if (view->plane_count != 1)
      return false;
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   unsigned plane = view->planes[0].image_plane;
   const struct ail_layout *layout = &image->planes[plane].layout;
   uint64_t base_addr = hk_image_base_address(image, plane);
   uint64_t base =
      base_addr + ail_get_layer_level_B(layout, view->vk.base_array_layer, 0);
   /* A 3D view has one array layer but spans all depth slices. The native
    * descriptor stores the base-level depth. */
   unsigned layers = view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D
                        ? image->vk.extent.depth : view->vk.layer_count;
   enum agx_texture_dimension dimension = translate_image_view_type(
      view->vk.view_type, view->vk.image->samples > 1, layers > 1,
      layered ? HK_DESC_USAGE_LAYERED_BG_EOT : HK_DESC_USAGE_BG_EOT);
   struct ail_layout store_layout = *layout;
   store_layout.compressed &= !raw;
   uint64_t metadata_base =
      store_layout.compressed
         ? base_addr + layout->metadata_offset_B +
              (view->vk.base_array_layer * layout->compression_layer_stride_B)
         : 0;
   const struct hk_device *dev =
      container_of(view->vk.base.device, struct hk_device, vk);
   return agx_apple9_pack_pbe(out, dev->dev.chip, format_for_plane(view, 0),
                              &store_layout, base, metadata_base,
                              view->vk.base_mip_level, layered ? layers : 1,
                              layered, dimension);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetImageViewOpaqueCaptureDescriptorDataEXT(
   UNUSED VkDevice device,
   UNUSED const VkImageViewCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   /* Capture/replay views do not allocate layer PBE caches; their descriptor
    * addresses remain image-owned. */
   memset(pData, 0, HK_IMAGE_VIEW_CAPTURE_DATA_SIZE);
   return VK_SUCCESS;
}
