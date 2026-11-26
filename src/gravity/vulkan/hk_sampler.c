/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_sampler.h"

#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"

#include "gallium/include/pipe/p_defines.h"
#include "util/half_float.h"
#include "vk_format.h"
#include "vk_sampler.h"

#include "gravity/lib/agx_apple9.h"
#include "gravity/lib/agx_helpers.h"
#include "gravity/lib/agx_hw.h"

static inline enum agx_wrap
translate_address_mode(VkSamplerAddressMode addr_mode)
{
#define MODE(VK, AGX_) [VK_SAMPLER_ADDRESS_MODE_##VK] = AGX_WRAP_##AGX_
   static const uint8_t translate[] = {
      MODE(REPEAT, REPEAT),
      MODE(MIRRORED_REPEAT, MIRRORED_REPEAT),
      MODE(CLAMP_TO_EDGE, CLAMP_TO_EDGE),
      MODE(CLAMP_TO_BORDER, CLAMP_TO_BORDER),
      MODE(MIRROR_CLAMP_TO_EDGE, MIRRORED_CLAMP_TO_EDGE),
   };
#undef MODE

   assert(addr_mode < ARRAY_SIZE(translate));
   return translate[addr_mode];
}

static inline uint32_t
translate_runtime_wrap(VkSamplerAddressMode addr_mode)
{
   switch (addr_mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return PIPE_TEX_WRAP_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      return PIPE_TEX_WRAP_MIRROR_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
      return PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      return PIPE_TEX_WRAP_CLAMP_TO_BORDER;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
      return PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE;
   default:
      UNREACHABLE("Invalid address mode");
   }
}

static enum agx_compare_func
translate_texsamp_compare_op(VkCompareOp op)
{
#define OP(VK, AGX_) [VK_COMPARE_OP_##VK] = AGX_COMPARE_FUNC_##AGX_
   static const uint8_t translate[] = {
      OP(NEVER, NEVER),
      OP(LESS, LESS),
      OP(EQUAL, EQUAL),
      OP(LESS_OR_EQUAL, LEQUAL),
      OP(GREATER, GREATER),
      OP(NOT_EQUAL, NOT_EQUAL),
      OP(GREATER_OR_EQUAL, GEQUAL),
      OP(ALWAYS, ALWAYS),
   };
#undef OP

   assert(op < ARRAY_SIZE(translate));
   return translate[op];
}

static enum agx_filter
translate_filter(VkFilter filter)
{
   static_assert((enum agx_filter)VK_FILTER_NEAREST == AGX_FILTER_NEAREST);
   static_assert((enum agx_filter)VK_FILTER_LINEAR == AGX_FILTER_LINEAR);

   return (enum agx_filter)filter;
}

static enum agx_mip_filter
translate_mipfilter(VkSamplerMipmapMode mode)
{
   switch (mode) {
   case VK_SAMPLER_MIPMAP_MODE_NEAREST:
      return AGX_MIP_FILTER_NEAREST;

   case VK_SAMPLER_MIPMAP_MODE_LINEAR:
      return AGX_MIP_FILTER_LINEAR;

   default:
      UNREACHABLE("Invalid filter");
   }
}

static bool
uses_border(const VkSamplerCreateInfo *info)
{
   return info->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
          info->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
          info->addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
}

static bool
is_border_color_custom(VkBorderColor color)
{
   return color == VK_BORDER_COLOR_INT_CUSTOM_EXT ||
          color == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
}

/* Translate an American VkBorderColor into a Canadian agx_border_colour */
static enum agx_border_colour
translate_border_color(VkBorderColor color, bool custom_to_1)
{
   if (is_border_color_custom(color)) {
      return custom_to_1 ? AGX_BORDER_COLOUR_OPAQUE_WHITE
                         : AGX_BORDER_COLOUR_TRANSPARENT_BLACK;
   }

   switch (color) {
   case VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK:
   case VK_BORDER_COLOR_INT_TRANSPARENT_BLACK:
      return AGX_BORDER_COLOUR_TRANSPARENT_BLACK;

   case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
      return AGX_BORDER_COLOUR_OPAQUE_BLACK;

   case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
   case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
      return AGX_BORDER_COLOUR_OPAQUE_WHITE;

   default:
      UNREACHABLE("invalid");
   }
}

static void
pack_sampler_part(const VkSamplerCreateInfo *info, bool custom_to_1,
                  bool native_custom, const uint32_t border[4],
                  uint16_t lod_bias_fp16, uint16_t txl_nudge_fp16,
                  struct hk_apple9_sampler_part *part)
{
   /* A positive minimum LOD always minifies, but the 4.6 fixed-point field
    * truncates small minimums to zero, where the hardware would magnify.
    * Selecting the minification filter keeps the API result. */
   enum agx_filter mag =
      translate_filter(info->minLod > 0.0f ? info->minFilter : info->magFilter);
   enum agx_filter min = translate_filter(info->minFilter);
   enum agx_mip_filter mip = translate_mipfilter(info->mipmapMode);
   unsigned max_anisotropy =
      info->anisotropyEnable
         ? util_next_power_of_two(CLAMP((unsigned)MAX2(info->maxAnisotropy, 1.0f),
                                        1u, 16u))
         : 1;
   enum agx_border_colour border_colour = AGX_BORDER_COLOUR_TRANSPARENT_BLACK;
   if (uses_border(info)) {
      border_colour =
         native_custom ? AGX_BORDER_COLOUR_CUSTOM
                       : translate_border_color(info->borderColor, custom_to_1);
   }

   const struct agx_apple9_sampler_desc desc = {
      .minify = min,
      .magnify = mag,
      .mip_filter = mip,
      .wrap_s = translate_address_mode(info->addressModeU),
      .wrap_t = translate_address_mode(info->addressModeV),
      .wrap_r = translate_address_mode(info->addressModeW),
      .border_colour = border_colour,
      .compare_func = info->compareEnable
                         ? translate_texsamp_compare_op(info->compareOp)
                         : AGX_COMPARE_FUNC_LEQUAL,
      .compare_enable = info->compareEnable,
      .seamful_cube_maps =
         (info->flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT) != 0,
      .min_lod = info->minLod,
      .max_lod = info->maxLod,
      .max_anisotropy = max_anisotropy,
   };
   bool ok = agx_apple9_pack_sampler(part->sampler, &desc, border);
   assert(ok);
   (void)ok;

   /* Runtime sampler state read by software sampling / LOD query paths. */
   uint32_t *rt = part->runtime_sampler;
   memset(rt, 0, AGX_APPLE9_RUNTIME_SAMPLER_STRIDE);
   rt[AGX_APPLE9_SAMP_WRAP_S] = translate_runtime_wrap(info->addressModeU);
   rt[AGX_APPLE9_SAMP_WRAP_T] = translate_runtime_wrap(info->addressModeV);
   rt[AGX_APPLE9_SAMP_WRAP_R] = translate_runtime_wrap(info->addressModeW);
   rt[AGX_APPLE9_SAMP_MIN] =
      min == AGX_FILTER_LINEAR ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
   rt[AGX_APPLE9_SAMP_MAG] =
      mag == AGX_FILTER_LINEAR ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
   rt[AGX_APPLE9_SAMP_MIP] = mip == AGX_MIP_FILTER_LINEAR
                                ? PIPE_TEX_MIPFILTER_LINEAR
                                : PIPE_TEX_MIPFILTER_NEAREST;
   static_assert((int)VK_COMPARE_OP_NEVER == (int)PIPE_FUNC_NEVER &&
                 (int)VK_COMPARE_OP_ALWAYS == (int)PIPE_FUNC_ALWAYS);
   rt[AGX_APPLE9_SAMP_COMPARE] =
      info->compareEnable ? (uint32_t)info->compareOp : PIPE_FUNC_LEQUAL;
   rt[AGX_APPLE9_SAMP_MIN_LOD] = fui(agx_unpack_lod(agx_pack_lod(info->minLod)));
   rt[AGX_APPLE9_SAMP_MAX_LOD] = fui(agx_unpack_lod(agx_pack_lod(info->maxLod)));
   rt[AGX_APPLE9_SAMP_BIAS] = 0;
   rt[AGX_APPLE9_SAMP_BORDER] = border_colour;
   rt[AGX_APPLE9_SAMP_PIXEL_COORDS] = info->unnormalizedCoordinates ? 1 : 0;
   rt[AGX_APPLE9_SAMP_MAX_ANISOTROPY] = fui((float)max_anisotropy);

   part->lod_bias_fp16 = lod_bias_fp16;
   part->txl_nudge_fp16 = txl_nudge_fp16;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateSampler(VkDevice device,
                 const VkSamplerCreateInfo *info /* pCreateInfo */,
                 const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_sampler *sampler;

   sampler = vk_sampler_create(&dev->vk, info, pAllocator, sizeof(*sampler));
   if (!sampler)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Apple9 samples custom border colours natively, with the border format the
    * application provides (customBorderColorWithoutFormat is not exposed). */
   bool custom_border =
      uses_border(info) && is_border_color_custom(info->borderColor);
   bool native_custom =
      custom_border && sampler->vk.format != VK_FORMAT_UNDEFINED;

   if (native_custom) {
      /* The hardware applies the image view's swizzle to the native border
       * colour itself, so the border colour component mapping hint must not
       * be applied again here. */
      VkClearColorValue bc = sampler->vk.border_color_value;
      static_assert(sizeof(sampler->apple9_border) ==
                       sizeof(struct agx_border_packed),
                    "border layout");
      agx_pack_border((struct agx_border_packed *)sampler->apple9_border,
                      bc.uint32, vk_format_to_pipe_format(sampler->vk.format));
   }

   /* LOD bias passed in the descriptor set */
   sampler->lod_bias_fp16 = _mesa_float_to_half(info->mipLodBias);

   /* Vulkan rounds a NEAREST mip selection exactly halfway between levels
    * down, D3D up. The sampler resolves the LOD in 1/64 steps, so one step
    * added to explicit LODs rounds exact halves up, see
    * hk_lower_d3d_txl_rounding. Computed LODs are left alone: the hardware's
    * estimate is not exact to a step, and a step there moves real results.
    */
   if (pdev->apple9_d3d_mip_rounding &&
       info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST)
      sampler->txl_nudge_fp16 = _mesa_float_to_half(1.0f / 64.0f);

   sampler->plane_count = 1;
   pack_sampler_part(info, true, native_custom, sampler->apple9_border,
                     sampler->lod_bias_fp16, sampler->txl_nudge_fp16,
                     &sampler->planes[0].apple9);

   if (sampler->vk.ycbcr_conversion) {
      assert(!uses_border(info) &&
             "consequence of VUID-VkSamplerCreateInfo-addressModeU-01646");

      const VkFilter chroma_filter =
         sampler->vk.ycbcr_conversion->state.chroma_filter;
      if (info->magFilter != chroma_filter ||
          info->minFilter != chroma_filter) {
         VkSamplerCreateInfo plane2_info = *info;
         plane2_info.magFilter = chroma_filter;
         plane2_info.minFilter = chroma_filter;

         pack_sampler_part(&plane2_info, false, false, sampler->apple9_border,
                           sampler->lod_bias_fp16, sampler->txl_nudge_fp16,
                           &sampler->planes[1].apple9);
         sampler->plane_count = 2;
      }
   }

   *pSampler = hk_sampler_to_handle(sampler);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroySampler(VkDevice device, VkSampler _sampler,
                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_sampler, sampler, _sampler);

   if (!sampler)
      return;

   vk_sampler_destroy(&dev->vk, pAllocator, &sampler->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetSamplerOpaqueCaptureDescriptorDataEXT(
   UNUSED VkDevice device, UNUSED const VkSamplerCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   memset(pData, 0, sizeof(struct hk_sampler_capture_data));
   return VK_SUCCESS;
}
