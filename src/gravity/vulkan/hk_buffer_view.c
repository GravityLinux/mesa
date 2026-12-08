/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_buffer_view.h"
#include "gravity/lib/agx_apple9.h"
#include "gravity/layout/layout.h"
#include "gravity/lib/agx_nir_lower_vbo.h"
#include "util/bitscan.h"
#include "util/format/u_format.h"
#include "util/format/u_formats.h"

#include "agx_helpers.h"
#include "agx_hw.h"
#include "agx_nir_texture.h"
#include "hk_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_physical_device.h"
#include "vk_acceleration_structure.h"

VkFormatFeatureFlags2
hk_get_buffer_format_features(struct hk_physical_device *pdev,
                              VkFormat vk_format)
{
   VkFormatFeatureFlags2 features = 0;
   enum pipe_format p_format = hk_format_to_pipe_format(vk_format);

   if (p_format == PIPE_FORMAT_NONE)
      return 0;

   if (agx_vbo_supports_format(p_format))
      features |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;

   if (pdev->vk.supported_extensions.KHR_acceleration_structure &&
       vk_acceleration_struct_vtx_format_supported(vk_format))
      features |= VK_FORMAT_FEATURE_2_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR;

   if (ail_pixel_format[p_format].texturable &&
       !util_format_is_depth_or_stencil(p_format)) {

      features |= VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT;

      /* RGB32 specially supported for uniform texel buffers only. */
      if (util_is_power_of_two_nonzero(util_format_get_blocksize(p_format))) {
         features |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT |
                     VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
      }

      if (p_format == PIPE_FORMAT_R32_UINT || p_format == PIPE_FORMAT_R32_SINT)
         features |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
   }

   /* Storage descriptors carry the texel layout for access without a
    * shader format. */
   if (features & VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT)
      features |= VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT;
   /* Texel buffer atomics address device memory, which has FP32
    * addition. */
   if (p_format == PIPE_FORMAT_R32_FLOAT)
      features |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
   if (!hk_apple9_storage_format_supported(vk_format))
      features &= ~(VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT |
                    VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT |
                    VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                    VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT);

   return features;
}

/* Native texel-buffer state for elements of format at the given addresses
 * (read-only and read-write views of the same memory, any texel alignment),
 * shared by buffer views and descriptor-buffer descriptors. */
void
hk_pack_texel_buffer(struct hk_device *dev, enum pipe_format format,
                     uint64_t ro_addr, uint64_t rw_addr, uint32_t elements,
                     uint64_t residency, struct hk_apple9_texel_metadata *m,
                     uint8_t *apple9_texture, uint8_t *apple9_pbe,
                     uint32_t *apple9_store)
{
   const struct util_format_description *desc = util_format_description(format);

   uint8_t format_swizzle[4] = {
      desc->swizzle[0],
      desc->swizzle[1],
      desc->swizzle[2],
      desc->swizzle[3],
   };

   if (util_format_is_depth_or_stencil(format)) {
      assert(!util_format_is_depth_and_stencil(format) &&
             "separate stencil always used");

      /* Broadcast depth and stencil */
      format_swizzle[0] = 0;
      format_swizzle[1] = 0;
      format_swizzle[2] = 0;
      format_swizzle[3] = 0;
   }

   unsigned bs = util_format_get_blocksize(format);
   if (bs == 12) {
      /* RGB32 uniform texel buffers have no native hardware format and are
       * read directly via 3x32-bit global loads using metadata.{base,elements,size_B},
       * so any 4-byte-aligned offset (including non-multiple-of-12 sub-16B tails)
       * is valid without packing a native 2D texture or PBE descriptor. */
      agx_apple9_set_null_texture(apple9_texture);
      if (apple9_pbe) {
         agx_apple9_set_null_pbe(apple9_pbe);
         *apple9_store = 0;
      }
      m->base = rw_addr;
      m->elements = elements;
      m->size_B = bs;
      m->residency = residency;
      return;
   }

   /* Decompose the offset into a multiple of 16-bytes (which we can include in
    * the address) and an extra texel-aligned tail offset of up to 15 bytes.
    */
   uint64_t rw_base = rw_addr & ~0xfull;
   uint64_t ro_base = ro_addr & ~0xfull;
   uint32_t tail_offset_B = rw_addr & 0xf;
   assert((ro_addr & 0xf) == tail_offset_B);
   uint32_t tail_offset_el = tail_offset_B / bs;
   assert(tail_offset_el * bs == tail_offset_B && "must be texel aligned");

   uint64_t rows =
      DIV_ROUND_UP((uint64_t)elements + tail_offset_el, AGX_TEXTURE_BUFFER_WIDTH);
   bool srgb = desc->colorspace == UTIL_FORMAT_COLORSPACE_SRGB;

   struct agx_apple9_texture_desc tex_desc = {
      .dimension = AGX_TEXTURE_DIMENSION_2D,
      .layout = AGX_LAYOUT_LINEAR,
      .channels = ail_pixel_format[format].channels,
      .type = ail_pixel_format[format].type,
      .swizzle =
         {
            agx_channel_from_pipe(format_swizzle[0]),
            agx_channel_from_pipe(format_swizzle[1]),
            agx_channel_from_pipe(format_swizzle[2]),
            agx_channel_from_pipe(format_swizzle[3]),
         },
      .width = AGX_TEXTURE_BUFFER_WIDTH,
      .height = MAX2(rows, 1),
      .depth = 1,
      .samples = 1,
      .address = ro_base,
      .linear_stride_B = AGX_TEXTURE_BUFFER_WIDTH * bs,
      .srgb = srgb,
      .srgb_2_channel = srgb && util_format_colormask(desc) == 0x3,
   };

   bool packed = agx_apple9_pack_texture(apple9_texture, dev->dev.chip, &tex_desc);
   assert(packed);
   (void)packed;

   m->base = rw_addr;
   m->elements = elements;
   m->size_B = bs;
   m->residency = residency;

   /* Native storage writes see the buffer as a linear 2D image 16384 texels
    * wide from the 16-byte aligned base, element e + tail at
    * ((e + tail) % 16384, (e + tail) / 16384). */
   if (apple9_pbe) {
      bool ok = hk_apple9_native_store_format(format) &&
                rows <= AGX_TEXTURE_BUFFER_MAX_HEIGHT;
      if (ok) {
         struct ail_layout layout = {
            .width_px = AGX_TEXTURE_BUFFER_WIDTH,
            .height_px = MAX2(rows, 1),
            .depth_px = 1, .sample_count_sa = 1, .levels = 1,
            .tiling = AIL_TILING_LINEAR, .format = format,
            .linear_stride_B = AGX_TEXTURE_BUFFER_WIDTH * bs,
         };
         ok = agx_apple9_pack_pbe(apple9_pbe, dev->dev.chip, format, &layout,
                                  rw_base, 0, 0, 1, false,
                                  AGX_TEXTURE_DIMENSION_2D);
      }
      if (!ok)
         agx_apple9_set_null_pbe(apple9_pbe);
      *apple9_store = tail_offset_el << HK_APPLE9_STORAGE_TAIL_SHIFT;
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateBufferView(VkDevice _device, const VkBufferViewCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkBufferView *pBufferView)
{
   VK_FROM_HANDLE(hk_device, device, _device);
   VK_FROM_HANDLE(hk_buffer, buffer, pCreateInfo->buffer);
   struct hk_buffer_view *view;

   view = vk_buffer_view_create(&device->vk, pCreateInfo, pAllocator,
                                sizeof(*view));
   if (!view)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   hk_pack_texel_buffer(device, hk_format_to_pipe_format(view->vk.format),
                        hk_buffer_address_ro(buffer, view->vk.offset),
                        hk_buffer_address_rw(buffer, view->vk.offset),
                        view->vk.elements, hk_buffer_apple9_residency(buffer),
                        &view->apple9, view->apple9_texture, view->apple9_pbe,
                        &view->apple9_store);
   if (buffer->vk.usage & VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT)
      view->apple9_pbe_index = hk_g17g_pbe_alloc(device, view->apple9_pbe);

   *pBufferView = hk_buffer_view_to_handle(view);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyBufferView(VkDevice _device, VkBufferView bufferView,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, device, _device);
   VK_FROM_HANDLE(hk_buffer_view, view, bufferView);

   if (!view)
      return;

   hk_g17g_pbe_free(device, view->apple9_pbe_index);
   vk_buffer_view_destroy(&device->vk, pAllocator, &view->vk);
}
