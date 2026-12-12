/*
 * Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "drm-uapi/drm_fourcc.h"
#include "gravity/compiler/agx_nir_texture.h"
#include "gravity/layout/layout.h"
#include "gravity/lib/agx_apple9.h"
#include "gravity/lib/agx_border.h"
#include "gravity/lib/agx_helpers.h"
#include "gravity/libcl/libagx_dgc.h"
#include "hk_buffer.h"
#include "hk_buffer_view.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_format.h"
#include "vk_instance.h"
#include "vk_ycbcr_conversion.h"

#define CHECK(c)                                                               \
   do {                                                                        \
      if (!(c)) {                                                              \
         fprintf(stderr, "%s:%u: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
         abort();                                                              \
      }                                                                        \
   } while (0)

static unsigned g_fail_bo_alloc_calls;

static struct agx_bo *
fail_bo_alloc(struct agx_device *dev, size_t size, size_t align,
              enum agx_bo_flags flags, enum agx_va_flags va_flags,
              uint64_t fixed_va)
{
   (void)dev;
   (void)size;
   (void)align;
   (void)flags;
   (void)va_flags;
   (void)fixed_va;
   g_fail_bo_alloc_calls++;
   return NULL;
}

/* FNV-1a 64-bit hash + per-record verification so any 1-bit drift pinpoints
 * the exact test case and byte offset. */
static uint64_t
fnv1a(const void *data, size_t len)
{
   const uint8_t *p = data;
   uint64_t h = UINT64_C(0xcbf29ce484222325);
   for (size_t i = 0; i < len; ++i) {
      h ^= p[i];
      h *= UINT64_C(0x100000001b3);
   }
   return h;
}

static bool g_dump = false;
static unsigned g_idx = 0;

struct golden_entry {
   const char *name;
   uint64_t hash;
};

static const struct golden_entry g_golden[] = {
   {"iv.1d_linear.sampled", UINT64_C(0x0dad1380051ba3ca)},
   {"iv.1d_linear.ia", UINT64_C(0xc56192d8bdb79f03)},
   {"iv.1d_linear.storage.meta_native", UINT64_C(0x4a32aaaab6ae4beb)},
   {"iv.1d_linear.render", UINT64_C(0x9665c0c07d6a2da5)},
   {"iv.1da_gpu.sampled", UINT64_C(0x2729a296d08f65ab)},
   {"iv.1da_gpu.ia", UINT64_C(0x2729a296d08f65ab)},
   {"iv.1da_gpu.storage.meta_native", UINT64_C(0x437ddfa7bd4dc489)},
   {"iv.1da_gpu.render", UINT64_C(0x797f8744fbfaf4f9)},
   {"iv.2d_linear.sampled", UINT64_C(0x906ce527081cc86b)},
   {"iv.2d_linear.ia", UINT64_C(0xeaeaa6e778b36abe)},
   {"iv.2d_linear.storage.meta_native", UINT64_C(0xf6809bef9e8d14e3)},
   {"iv.2d_linear.render", UINT64_C(0xc664fdce126ea1cd)},
   {"iv.2da_linear_1layer.sampled", UINT64_C(0x0530f6ba5991df05)},
   {"iv.2da_linear_1layer.ia", UINT64_C(0x0530f6ba5991df05)},
   {"iv.2da_linear_1layer.storage.meta_native", UINT64_C(0x1b8cc4bf8b7476ab)},
   {"iv.2da_linear_1layer.render", UINT64_C(0x53b5d7cbfa470165)},
   {"iv.2d_gpu_mip_srgb.sampled", UINT64_C(0x5a1ab3b8f16cbf9d)},
   {"iv.2d_gpu_mip_srgb.ia", UINT64_C(0x1d4ad9c13d59a6fc)},
   {"iv.2d_gpu_mip_srgb.storage.meta_native", UINT64_C(0xa030c5bbceab851f)},
   {"iv.2d_gpu_mip_srgb.render", UINT64_C(0x3d4fcb4922e4930d)},
   {"iv.2d_layered2d_flag.sampled", UINT64_C(0xe742e593726b583a)},
   {"iv.2d_layered2d_flag.ia", UINT64_C(0xe742e593726b583a)},
   {"iv.2d_layered2d_flag.storage.meta_native", UINT64_C(0x31bf315388f83c42)},
   {"iv.2d_layered2d_flag.render", UINT64_C(0xa403472a2761783d)},
   {"iv.2d_packed_r5g6b5.sampled", UINT64_C(0x1156de0162cc0fd5)},
   {"iv.2d_packed_r5g6b5.ia", UINT64_C(0x60f4a63f2434be80)},
   {"iv.2d_packed_r5g6b5.storage.meta_native", UINT64_C(0xd427b50e04d43dac)},
   {"iv.2d_packed_r5g6b5.render", UINT64_C(0x0835233e02c72779)},
   {"iv.2d_packed_rgb10a2.sampled", UINT64_C(0x29f5c48dea1119a4)},
   {"iv.2d_packed_rgb10a2.ia", UINT64_C(0x1b1ab9231c3e02f5)},
   {"iv.2d_packed_rgb10a2.storage.meta_native", UINT64_C(0xa29a13bd89196e17)},
   {"iv.2d_packed_rgb10a2.render", UINT64_C(0xba5e9cb89ab1d4e1)},
   {"iv.2d_packed_r11g11b10f.sampled", UINT64_C(0x97fdb2a5030d6670)},
   {"iv.2d_packed_r11g11b10f.ia", UINT64_C(0xe22a712a8ceac5d5)},
   {"iv.2d_packed_r11g11b10f.storage.meta_native", UINT64_C(0x51f120ff006aad82)},
   {"iv.2d_packed_r11g11b10f.render", UINT64_C(0x209fedda370c1a59)},
   {"iv.2da_compressed.sampled", UINT64_C(0x6f78489500727d6a)},
   {"iv.2da_compressed.ia", UINT64_C(0x6f78489500727d6a)},
   {"iv.2da_compressed.storage.meta_native", UINT64_C(0x61bd8293deba7871)},
   {"iv.2da_compressed.render", UINT64_C(0x0994659e38e300e8)},
   {"iv.2da_compressed.eot_raw", UINT64_C(0x524c9e69ba79c004)},
   {"iv.2d_ms2.sampled", UINT64_C(0xd4b0568c2286380b)},
   {"iv.2d_ms2.ia", UINT64_C(0x2602cdf50de7e377)},
   {"iv.2d_ms2.storage.meta_native", UINT64_C(0x7815886562930449)},
   {"iv.2d_ms2.render", UINT64_C(0xe043c01e7ae6cd71)},
   {"iv.2d_ms4_layered2d.sampled", UINT64_C(0x57d78605e07c4e55)},
   {"iv.2d_ms4_layered2d.ia", UINT64_C(0x57d78605e07c4e55)},
   {"iv.2d_ms4_layered2d.storage.meta_native", UINT64_C(0x4148a843d020cc10)},
   {"iv.2d_ms4_layered2d.render", UINT64_C(0x4c3dca1cb64a2e89)},
   {"iv.2d_ms4_layered2d.eot_raw", UINT64_C(0x17436507c155a391)},
   {"iv.2da_ms4.sampled", UINT64_C(0xcf4c5695b15e1e9d)},
   {"iv.2da_ms4.ia", UINT64_C(0xcf4c5695b15e1e9d)},
   {"iv.2da_ms4.storage.meta_native", UINT64_C(0x97c4db3b08885ff3)},
   {"iv.2da_ms4.render", UINT64_C(0xdb54c990c8679f98)},
   {"iv.3d_full.sampled", UINT64_C(0x9c595a3c1d3733e3)},
   {"iv.3d_full.ia", UINT64_C(0x8d7ee784046f3b7d)},
   {"iv.3d_full.storage.meta_native", UINT64_C(0xbbc03366fa5c37e1)},
   {"iv.3d_full.render", UINT64_C(0x9787b7cdc531ef63)},
   {"iv.3d_sliced.sampled", UINT64_C(0xbfcce288d7985801)},
   {"iv.3d_sliced.ia", UINT64_C(0xf58ae6f0b0c0691b)},
   {"iv.3d_sliced.storage.meta_native", UINT64_C(0x634fb1a921603e72)},
   {"iv.3d_sliced.render", UINT64_C(0x9d676cd23aafdc43)},
   {"iv.cube.sampled", UINT64_C(0xd1d84c6549f3b87d)},
   {"iv.cube.ia", UINT64_C(0xeb9248ce7a959316)},
   {"iv.cube.storage.meta_native", UINT64_C(0xe245eff391a263cb)},
   {"iv.cube.render", UINT64_C(0x6cd69d3b892743d9)},
   {"iv.cube_array.sampled", UINT64_C(0x0fe222c13dff8457)},
   {"iv.cube_array.ia", UINT64_C(0x43c04c910b42033b)},
   {"iv.cube_array.storage.meta_native", UINT64_C(0x9559d3f1403f6b7a)},
   {"iv.cube_array.render", UINT64_C(0xedebc030b85218e2)},
   {"iv.d32s8_depth.sampled", UINT64_C(0xdc9a9c9e7a62c2d6)},
   {"iv.d32s8_depth.ia", UINT64_C(0xea3752a6e96d8353)},
   {"iv.d32s8_depth.storage.meta_native", UINT64_C(0x5205a03da3f50f2c)},
   {"iv.d32s8_stencil.sampled", UINT64_C(0x91c13b76c2d36130)},
   {"iv.d32s8_stencil.ia", UINT64_C(0xf17b7c8b52de2539)},
   {"iv.d32s8_stencil.storage.meta_native", UINT64_C(0xf8ce8268c6d1c775)},
   {"iv.sparse_2da.sampled", UINT64_C(0xeb2f6b571cc9c6d0)},
   {"iv.sparse_2da.ia", UINT64_C(0xeb2f6b571cc9c6d0)},
   {"iv.sparse_2da.storage.meta_native", UINT64_C(0xe76d96d9d4ea53d0)},
   {"iv.sparse_2da.render", UINT64_C(0xe33eb81c8b4158e0)},
   {"iv.bc3_normal.sampled", UINT64_C(0x07d17bb9663f33a0)},
   {"iv.bc3_normal.ia", UINT64_C(0xa434ad2a2313f079)},
   {"iv.bc3_normal.storage.meta_native", UINT64_C(0x77764081473010bd)},
   {"iv.astc8x8_alias_2d_padded.sampled", UINT64_C(0xb04e361abbbd3304)},
   {"iv.astc8x8_alias_2d_padded.ia", UINT64_C(0xba164f5b90d2b5d1)},
   {"iv.astc8x8_alias_2d_padded.storage.meta_native", UINT64_C(0x59b769b6aef94945)},
   {"iv.astc8x8_alias_2d_padded.render", UINT64_C(0xdb34b7a7bf5073c1)},
   {"iv.astc8x8_alias_2d_tail_internal.sampled", UINT64_C(0x289efe3adee5f930)},
   {"iv.astc8x8_alias_2d_tail_internal.ia", UINT64_C(0xdcfd64f45ec1346d)},
   {"iv.astc8x8_alias_2d_tail_internal.storage.meta_native", UINT64_C(0x90ceae7c5d677d1f)},
   {"iv.astc8x8_alias_2d_tail_internal.render", UINT64_C(0xbeb125e83712349d)},
   {"iv.bc3_alias_3d_multislice.sampled", UINT64_C(0x23ddf239ad37f518)},
   {"iv.bc3_alias_3d_multislice.ia", UINT64_C(0x9c278c0e0f215cda)},
   {"iv.bc3_alias_3d_multislice.storage.meta_native", UINT64_C(0xbb2a2aa362937ce1)},
   {"iv.bc3_alias_3d_multislice.render", UINT64_C(0x905c46996fb26d60)},
   {"iv.bc3_alias_3d_1slice.sampled", UINT64_C(0x23ddf239ad37f518)},
   {"iv.bc3_alias_3d_1slice.ia", UINT64_C(0x9c278c0e0f215cda)},
   {"iv.bc3_alias_3d_1slice.storage.meta_native", UINT64_C(0x447fb68eb47cd206)},
   {"iv.bc3_alias_3d_1slice.render", UINT64_C(0x905c46996fb26d60)},
   {"samp.basic_aniso.p0", UINT64_C(0xcfe42e599cd0194c)},
   {"samp.tiny_minlod_border_white.p0", UINT64_C(0xe6e466fa87fcebcf)},
   {"samp.min_gt_max_unnorm.p0", UINT64_C(0x6b59e12803e7af4b)},
   {"samp.compare_0.p0", UINT64_C(0x64308623972b4f9d)},
   {"samp.compare_1.p0", UINT64_C(0x0b7529da9a9ed5ca)},
   {"samp.compare_2.p0", UINT64_C(0xc909be7a03faa719)},
   {"samp.compare_3.p0", UINT64_C(0x0e9cd839f6e09727)},
   {"samp.compare_4.p0", UINT64_C(0x5636998a43837fdb)},
   {"samp.compare_5.p0", UINT64_C(0xc97ea1054ea34060)},
   {"samp.compare_6.p0", UINT64_C(0xb79a88d77e534d2a)},
   {"samp.compare_7.p0", UINT64_C(0x0e2f3ec567d31870)},
   {"samp.border_tblack.p0", UINT64_C(0x32556764742c5119)},
   {"samp.border_oblack.p0", UINT64_C(0x150716c15b9de918)},
   {"samp.custom_rgba8.p0", UINT64_C(0x22960e13ff414b72)},
   {"samp.custom_srgb.p0", UINT64_C(0xf0745d0acbeb41dd)},
   {"samp.custom_b4g4r4a4.p0", UINT64_C(0xf51833b954913540)},
   {"samp.custom_s8.p0", UINT64_C(0xe119e1b4e9e3bf2f)},
   {"samp.custom_astc4x4.p0", UINT64_C(0xe160e33abeb2b5ae)},
   {"samp.custom_no_fmt.p0", UINT64_C(0x4b96b64b9afe081f)},
   {"samp.ycbcr_2plane_d3d.p0", UINT64_C(0x8a0f6c2ed7323480)},
   {"samp.fetch", UINT64_C(0xbb0d86bca535f3c5)},
   {"tbuf.r8_off0", UINT64_C(0x2095d6d652ea65c4)},
   {"tbuf.r8_off15_max", UINT64_C(0x88151e6f88a98a13)},
   {"tbuf.r8g8_srgb_off6", UINT64_C(0xb70bebf2d71d2a78)},
   {"tbuf.bgra8_off4", UINT64_C(0x67b6e53bc9f73416)},
   {"tbuf.rgba16f_off8", UINT64_C(0x65071aa9dc294856)},
   {"tbuf.rgb32f_off24", UINT64_C(0x7017d7564a5e68a5)},
   {"tbuf.rgba32f_off0", UINT64_C(0x4d36aa202eae21bb)},
   {"null.texture", UINT64_C(0x5e7964a106e34e01)},
   {"null.pbe", UINT64_C(0xf0eba465a0a6861b)},
   {"hw.zls_z16_s8", UINT64_C(0xdbdbbbaecf7d2ea9)},
   {"hw.cdm_barrier", UINT64_C(0x98abdf653d9ed76c)},
   {"hw.cdm_terminate", UINT64_C(0xd480c2d17bf4d285)},
   {"hw.vdm_terminate", UINT64_C(0x0e8debc5515794e5)},
   {"hw.cdm_jump", UINT64_C(0xe5d860e710fc664f)},
   {"hw.vdm_jump", UINT64_C(0xa96ab9baeedbe343)},
   {"hw.scissor", UINT64_C(0xd59cc4299c2e18bf)},
   {"hw.depth_bias", UINT64_C(0xddd38544194b409f)},
   {"hw.stencil", UINT64_C(0x1e01486bfb2042af)},
   {"hw.cull", UINT64_C(0xe7e87379acdccdba)},
   {"hw.cr_ppp_control", UINT64_C(0x9e6dc49054098a6d)},
   {"hw.cr_isp_zls_pixels", UINT64_C(0xec0f2d36ea754256)},
   {"hw.sparse_block", UINT64_C(0xe87d558900af17cf)},
};

static void
verify_bytes(const char *name, const void *data, size_t len)
{
   uint64_t h = fnv1a(data, len);
   if (g_dump) {
      printf("   {\"%s\", UINT64_C(0x%016" PRIx64 ")},\n", name, h);
      ++g_idx;
      return;
   }
   if (g_idx >= ARRAY_SIZE(g_golden)) {
      fprintf(stderr, "Extra test case #%u (%s)\n", g_idx, name);
      abort();
   }
   if (strcmp(g_golden[g_idx].name, name) != 0 || g_golden[g_idx].hash != h) {
      fprintf(stderr,
              "MISMATCH #%u %s (expected %s): got 0x%016" PRIx64
              " expected 0x%016" PRIx64 " (len=%zu)\n  bytes:",
              g_idx, name, g_golden[g_idx].name, h, g_golden[g_idx].hash, len);
      const uint8_t *p = data;
      for (size_t i = 0; i < len; ++i)
         fprintf(stderr, "%s%02x", (i % 4 == 0) ? " " : "", p[i]);
      fprintf(stderr, "\n");
      abort();
   }
   ++g_idx;
}

static void
test_image_view_case(struct hk_device *dev, struct hk_physical_device *pdev,
                     const char *tag, VkImageType img_type,
                     VkImageViewType view_type, VkFormat img_fmt,
                     VkFormat view_fmt, VkExtent3D extent, unsigned levels,
                     unsigned layers, unsigned samples, enum ail_tiling tiling,
                     bool compressed, bool sparse, bool layered_2d,
                     unsigned base_mip, unsigned level_count,
                     unsigned base_layer, unsigned layer_count,
                     VkImageAspectFlags aspect, VkComponentMapping swizzle,
                     VkImageViewCreateFlags view_flags, float min_lod,
                     uint64_t base_addr, unsigned slice_offset,
                     unsigned slice_count)
{
   pdev->apple9_layered_2d = layered_2d;

   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags =
         (img_fmt != view_fmt ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0) |
         (vk_format_is_compressed(img_fmt) && !vk_format_is_compressed(view_fmt)
             ? (VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)
             : 0) |
         (sparse ? (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)
                 : 0) |
         ((view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
           view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)
             ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT
             : 0),
      .imageType = img_type,
      .format = img_fmt,
      .extent = extent,
      .mipLevels = levels,
      .arrayLayers = layers,
      .samples = (VkSampleCountFlagBits)samples,
      .tiling = tiling == AIL_TILING_LINEAR ? VK_IMAGE_TILING_LINEAR
                                            : VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
               (!vk_format_is_compressed(view_fmt) &&
                      !vk_format_is_depth_or_stencil(view_fmt)
                   ? (VK_IMAGE_USAGE_STORAGE_BIT |
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)
                   : 0),
   };

   struct hk_image image = {0};
   vk_image_init(&dev->vk, &image.vk, &ci);
   image.plane_count = 1;
   image.planes[0].addr = base_addr;

   enum pipe_format pfmt = vk_format_to_pipe_format(img_fmt);
   if (img_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      image.plane_count = 2;
      image.planes[0].addr = base_addr;
      image.planes[1].addr = base_addr + 0x100000;
      image.planes[0].layout = (struct ail_layout){
         .width_px = extent.width,
         .height_px = extent.height,
         .depth_px = layers,
         .levels = levels,
         .sample_count_sa = samples,
         .format = PIPE_FORMAT_Z32_FLOAT,
         .tiling = tiling,
         .compressed = compressed,
         .renderable = true,
      };
      ail_make_miptree(&image.planes[0].layout);
      image.planes[1].layout = (struct ail_layout){
         .width_px = extent.width,
         .height_px = extent.height,
         .depth_px = layers,
         .levels = levels,
         .sample_count_sa = samples,
         .format = PIPE_FORMAT_S8_UINT,
         .tiling = tiling,
         .compressed = compressed,
         .renderable = true,
      };
      ail_make_miptree(&image.planes[1].layout);
   } else {
      image.planes[0].layout = (struct ail_layout){
         .width_px = extent.width,
         .height_px = extent.height,
         .depth_px = img_type == VK_IMAGE_TYPE_3D ? extent.depth : layers,
         .levels = levels,
         .mipmapped_z = img_type == VK_IMAGE_TYPE_3D,
         .sample_count_sa = samples,
         .format = pfmt,
         .tiling = tiling,
         .compressed = compressed,
         .writeable_image = !compressed && !vk_format_is_depth_or_stencil(img_fmt),
         .renderable = !vk_format_is_compressed(img_fmt),
      };
      ail_make_miptree(&image.planes[0].layout);
   }

   struct agx_va sparse_va = {.addr = UINT64_C(0x3800000000), .size_B = 0x100000};
   struct agx_bo sparse_bo = {.va = &sparse_va};
   if (sparse)
      image.planes[0].sparse_map = &sparse_bo;

   VkImageViewMinLodCreateInfoEXT min_lod_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
      .minLod = min_lod,
   };
   VkImageViewSlicedCreateInfoEXT slice_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT,
      .sliceOffset = slice_offset,
      .sliceCount = slice_count,
   };
   const void *pnext = NULL;
   if (min_lod > 0.0f) {
      min_lod_info.pNext = pnext;
      pnext = &min_lod_info;
   }
   if (slice_count > 0) {
      slice_info.pNext = pnext;
      pnext = &slice_info;
   }

   VkImageViewCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = pnext,
      .flags = view_flags,
      .image = hk_image_to_handle(&image),
      .viewType = view_type,
      .format = view_fmt,
      .components = swizzle,
      .subresourceRange =
         {
            .aspectMask = aspect,
            .baseMipLevel = base_mip,
            .levelCount = level_count,
            .baseArrayLayer = base_layer,
            .layerCount = layer_count,
         },
   };

   VkImageView handle;
   CHECK(hk_CreateImageView(hk_device_to_handle(dev), &vi, NULL, &handle) ==
         VK_SUCCESS);
   struct hk_image_view *v = hk_image_view_from_handle(handle);

   char buf[128];
   snprintf(buf, sizeof(buf), "iv.%s.sampled", tag);
   verify_bytes(buf, &v->planes[0].apple9_sampled,
                sizeof(v->planes[0].apple9_sampled));
   snprintf(buf, sizeof(buf), "iv.%s.ia", tag);
   verify_bytes(buf, &v->planes[0].apple9_ia, sizeof(v->planes[0].apple9_ia));

   /* Storage native descriptors (skip bytes 0..23 pbe_sw which changes layout) */
   snprintf(buf, sizeof(buf), "iv.%s.storage.meta_native", tag);
   verify_bytes(buf, (const uint8_t *)&v->apple9_storage + 24,
                sizeof(v->apple9_storage) - 24);

   if ((v->vk.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
       (v->vk.create_flags & VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA)) {
      snprintf(buf, sizeof(buf), "iv.%s.render", tag);
      verify_bytes(buf, v->apple9_render, sizeof(v->apple9_render));
      if (compressed) {
         uint8_t raw_eot[2][AGX_APPLE9_TEXTURE_TABLE_STRIDE] = {{0}};
         bool ok0 = hk_apple9_image_view_eot(v, false, true, raw_eot[0]);
         bool ok1 = hk_apple9_image_view_eot(v, true, true, raw_eot[1]);
         CHECK(ok0 && ok1);
         snprintf(buf, sizeof(buf), "iv.%s.eot_raw", tag);
         verify_bytes(buf, raw_eot, sizeof(raw_eot));
      }
   }

   hk_DestroyImageView(hk_device_to_handle(dev), handle, NULL);
   vk_image_finish(&image.vk);
   pdev->apple9_layered_2d = false;
}

static void
test_sampler_case(struct hk_device *dev, const char *tag,
                  const VkSamplerCreateInfo *ci)
{
   VkSampler handle;
   CHECK(hk_CreateSampler(hk_device_to_handle(dev), ci, NULL, &handle) ==
         VK_SUCCESS);
   struct hk_sampler *s = hk_sampler_from_handle(handle);
   char buf[128];
   for (unsigned p = 0; p < s->plane_count; ++p) {
      const uint32_t *rt = s->planes[p].apple9.runtime_sampler;
      CHECK(rt[AGX_APPLE9_SAMP_MIP] == AGX_MIP_FILTER_NEAREST ||
            rt[AGX_APPLE9_SAMP_MIP] == AGX_MIP_FILTER_LINEAR);
      CHECK(rt[AGX_APPLE9_SAMP_MIN] == AGX_FILTER_NEAREST ||
            rt[AGX_APPLE9_SAMP_MIN] == AGX_FILTER_LINEAR);
      CHECK(rt[AGX_APPLE9_SAMP_COMPARE] <= AGX_COMPARE_FUNC_NEVER);
      snprintf(buf, sizeof(buf), "samp.%s.p%u", tag, p);
      verify_bytes(buf, &s->planes[p].apple9, sizeof(s->planes[p].apple9));
   }
   hk_DestroySampler(hk_device_to_handle(dev), handle, NULL);
}

static void
test_texel_buffer_case(struct hk_device *dev, const char *tag,
                       enum pipe_format fmt, uint64_t ro_addr, uint64_t rw_addr,
                       uint32_t elements, uint64_t residency)
{
   struct hk_apple9_texel_metadata meta = {0};
   uint8_t a9_tex[AGX_APPLE9_TEXTURE_TABLE_STRIDE] = {0};
   uint8_t a9_pbe[AGX_APPLE9_TEXTURE_TABLE_STRIDE] = {0};
   uint32_t a9_store = 0;

   hk_pack_texel_buffer(dev, fmt, ro_addr, rw_addr, elements, residency, &meta,
                        a9_tex, a9_pbe, &a9_store);

   struct {
      struct hk_apple9_texel_metadata meta;
      uint8_t tex[AGX_APPLE9_TEXTURE_TABLE_STRIDE];
      uint8_t pbe[AGX_APPLE9_TEXTURE_TABLE_STRIDE];
      uint32_t store;
   } snap = {0};
   snap.meta = meta;
   memcpy(snap.tex, a9_tex, sizeof(a9_tex));
   memcpy(snap.pbe, a9_pbe, sizeof(a9_pbe));
   snap.store = a9_store;

   char buf[128];
   snprintf(buf, sizeof(buf), "tbuf.%s", tag);
   verify_bytes(buf, &snap, sizeof(snap));
}

int
main(int argc, char **argv)
{
   if (argc > 1 && strcmp(argv[1], "--dump") == 0)
      g_dump = true;

   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_physical_device pdev = {0};
   CHECK(dev);
   pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev.vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = pdev.dev.chip = AGX_CHIP_G16G;

   const VkComponentMapping id_swz = {
      VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
      VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A,
   };
   const VkComponentMapping custom_swz = {
      VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_ZERO,
      VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_ONE,
   };

   const uint64_t hi_addr = UINT64_C(0x2ffff00000);
   const uint64_t hi48_addr = UINT64_C(0xef12345000);

   /* 1. Image views across all dimensions, tilings, formats, features */
   test_image_view_case(dev, &pdev, "1d_linear", VK_IMAGE_TYPE_1D,
                        VK_IMAGE_VIEW_TYPE_1D, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_FORMAT_R8G8B8A8_UNORM, (VkExtent3D){256, 1, 1}, 1, 1,
                        1, AIL_TILING_LINEAR, false, false, false, 0, 1, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "1da_gpu", VK_IMAGE_TYPE_1D,
                        VK_IMAGE_VIEW_TYPE_1D_ARRAY, VK_FORMAT_R16G16_SFLOAT,
                        VK_FORMAT_R16G16_SFLOAT, (VkExtent3D){128, 1, 1}, 4, 8,
                        1, AIL_TILING_GPU, false, false, false, 1, 2, 2, 5,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "2d_linear", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_B8G8R8A8_UNORM,
                        VK_FORMAT_B8G8R8A8_UNORM, (VkExtent3D){313, 127, 1}, 1, 1,
                        1, AIL_TILING_LINEAR, false, false, false, 0, 1, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, custom_swz, 0, 0.0f, hi48_addr, 0, 0);
   test_image_view_case(dev, &pdev, "2da_linear_1layer", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_FORMAT_R8G8B8A8_UNORM, (VkExtent3D){64, 32, 1}, 1, 1,
                        1, AIL_TILING_LINEAR, false, false, false, 0, 1, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "2d_gpu_mip_srgb", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_SRGB,
                        VK_FORMAT_R8G8B8A8_SRGB, (VkExtent3D){512, 256, 1}, 6, 1,
                        1, AIL_TILING_GPU, false, false, false, 1, 4, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 1.75f, hi48_addr, 0, 0);
   test_image_view_case(dev, &pdev, "2d_layered2d_flag", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8_SRGB,
                        VK_FORMAT_R8G8_SRGB, (VkExtent3D){64, 64, 1}, 4, 1,
                        1, AIL_TILING_GPU, false, false, true, 0, 4, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "2d_packed_r5g6b5", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R5G6B5_UNORM_PACK16,
                        VK_FORMAT_R5G6B5_UNORM_PACK16, (VkExtent3D){100, 80, 1}, 1, 1,
                        1, AIL_TILING_GPU, false, false, false, 0, 1, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "2d_packed_rgb10a2", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                        VK_FORMAT_A2B10G10R10_UNORM_PACK32, (VkExtent3D){96, 96, 1}, 3, 1,
                        1, AIL_TILING_GPU, false, false, false, 1, 2, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "2d_packed_r11g11b10f", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                        VK_FORMAT_B10G11R11_UFLOAT_PACK32, (VkExtent3D){64, 64, 1}, 1, 1,
                        1, AIL_TILING_TWIDDLED, false, false, false, 0, 1, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "2da_compressed", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_FORMAT_R8G8B8A8_UNORM, (VkExtent3D){256, 256, 1}, 5, 6,
                        1, AIL_TILING_GPU, true, false, false, 1, 3, 2, 4,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi48_addr, 0, 0);
   test_image_view_case(dev, &pdev, "2d_ms2", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_FORMAT_R8G8B8A8_UNORM, (VkExtent3D){128, 128, 1}, 1, 1,
                        2, AIL_TILING_GPU, false, false, false, 0, 1, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "2d_ms4_layered2d", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
                        VK_FORMAT_R16G16B16A16_SFLOAT, (VkExtent3D){64, 64, 1}, 1, 1,
                        4, AIL_TILING_GPU, true, false, true, 0, 1, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "2da_ms4", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_FORMAT_R8G8B8A8_UNORM, (VkExtent3D){64, 64, 1}, 1, 4,
                        4, AIL_TILING_GPU, false, false, false, 0, 1, 1, 3,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "3d_full", VK_IMAGE_TYPE_3D,
                        VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_R32_UINT,
                        VK_FORMAT_R32_UINT, (VkExtent3D){64, 32, 16}, 4, 1,
                        1, AIL_TILING_GPU, false, false, false, 1, 2, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "3d_sliced", VK_IMAGE_TYPE_3D,
                        VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_R16G16B16A16_SFLOAT,
                        VK_FORMAT_R16G16B16A16_SFLOAT, (VkExtent3D){64, 32, 16}, 4, 1,
                        1, AIL_TILING_GPU, false, false, false, 1, 1, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 2, 5);
   test_image_view_case(dev, &pdev, "cube", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_CUBE, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_FORMAT_R8G8B8A8_UNORM, (VkExtent3D){64, 64, 1}, 4, 6,
                        1, AIL_TILING_GPU, false, false, false, 0, 4, 0, 6,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "cube_array", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_FORMAT_R8G8B8A8_UNORM, (VkExtent3D){32, 32, 1}, 3, 18,
                        1, AIL_TILING_GPU, false, false, false, 0, 3, 6, 12,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "d32s8_depth", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT_S8_UINT,
                        VK_FORMAT_D32_SFLOAT_S8_UINT, (VkExtent3D){128, 128, 1}, 1, 1,
                        1, AIL_TILING_GPU, true, false, false, 0, 1, 0, 1,
                        VK_IMAGE_ASPECT_DEPTH_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "d32s8_stencil", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT_S8_UINT,
                        VK_FORMAT_D32_SFLOAT_S8_UINT, (VkExtent3D){128, 128, 1}, 1, 1,
                        1, AIL_TILING_GPU, false, false, false, 0, 1, 0, 1,
                        VK_IMAGE_ASPECT_STENCIL_BIT, custom_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "sparse_2da", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_FORMAT_R8G8B8A8_UNORM, (VkExtent3D){256, 256, 1}, 5, 4,
                        1, AIL_TILING_GPU, false, true, false, 1, 3, 1, 2,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "bc3_normal", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_BC3_UNORM_BLOCK,
                        VK_FORMAT_BC3_UNORM_BLOCK, (VkExtent3D){256, 128, 1}, 5, 1,
                        1, AIL_TILING_GPU, false, false, false, 0, 5, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "astc8x8_alias_2d_padded", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_ASTC_8x8_UNORM_BLOCK,
                        VK_FORMAT_R32G32B32A32_UINT, (VkExtent3D){768, 512, 1}, 10, 1,
                        1, AIL_TILING_GPU, false, false, false, 1, 1, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "astc8x8_alias_2d_tail_internal", VK_IMAGE_TYPE_2D,
                        VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_ASTC_8x8_UNORM_BLOCK,
                        VK_FORMAT_R32G32B32A32_UINT, (VkExtent3D){768, 512, 1}, 10, 1,
                        1, AIL_TILING_GPU, false, false, false, 8, 1, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz,
                        VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA, 0.0f,
                        hi_addr, 0, 0);
   test_image_view_case(dev, &pdev, "bc3_alias_3d_multislice", VK_IMAGE_TYPE_3D,
                        VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_BC3_UNORM_BLOCK,
                        VK_FORMAT_R32G32B32A32_UINT, (VkExtent3D){513, 257, 129}, 8, 1,
                        1, AIL_TILING_GPU, false, false, false, 2, 1, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 1, 3);
   test_image_view_case(dev, &pdev, "bc3_alias_3d_1slice", VK_IMAGE_TYPE_3D,
                        VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_BC3_UNORM_BLOCK,
                        VK_FORMAT_R32G32B32A32_UINT, (VkExtent3D){513, 257, 129}, 8, 1,
                        1, AIL_TILING_GPU, false, false, false, 2, 1, 0, 1,
                        VK_IMAGE_ASPECT_COLOR_BIT, id_swz, 0, 0.0f, hi_addr, 1, 1);

   /* 2. Samplers across all modes, filters, LOD edge cases, borders, YCbCr */
   {
      VkSamplerCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = VK_FILTER_LINEAR,
         .minFilter = VK_FILTER_NEAREST,
         .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
         .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
         .addressModeV = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
         .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .mipLodBias = -0.5f,
         .anisotropyEnable = VK_TRUE,
         .maxAnisotropy = 12.0f,
         .minLod = 0.0f,
         .maxLod = 14.0f,
      };
      test_sampler_case(dev, "basic_aniso", &ci);

      /* Tiny positive minLod forces mag = minFilter */
      ci.minLod = 0.001f;
      ci.maxLod = 2.15f;
      ci.anisotropyEnable = VK_FALSE;
      ci.flags = VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
      ci.addressModeU = VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
      ci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
      ci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
      test_sampler_case(dev, "tiny_minlod_border_white", &ci);

      /* minLod > maxLod, out-of-range clamps, unnormalized coords */
      ci.flags = 0;
      ci.minLod = 8.5f;
      ci.maxLod = 3.25f;
      ci.unnormalizedCoordinates = VK_TRUE;
      ci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      test_sampler_case(dev, "min_gt_max_unnorm", &ci);

      ci.unnormalizedCoordinates = VK_FALSE;
      ci.minLod = -2.0f;
      ci.maxLod = 1000.0f;
      ci.compareEnable = VK_TRUE;
      for (unsigned op = 0; op <= VK_COMPARE_OP_ALWAYS; ++op) {
         ci.compareOp = (VkCompareOp)op;
         char tag[32];
         snprintf(tag, sizeof(tag), "compare_%u", op);
         test_sampler_case(dev, tag, &ci);
      }
      ci.compareEnable = VK_FALSE;

      /* Predefined borders */
      ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
      ci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
      test_sampler_case(dev, "border_tblack", &ci);
      ci.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
      test_sampler_case(dev, "border_oblack", &ci);

      /* Custom borders with various formats */
      const struct {
         const char *name;
         VkBorderColor bc;
         VkFormat fmt;
         uint32_t rgba[4];
      } custom_cases[] = {
         {"rgba8", VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, VK_FORMAT_R8G8B8A8_UNORM,
          {fui(0.25f), fui(0.5f), fui(0.75f), fui(1.0f)}},
         {"srgb", VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, VK_FORMAT_R8G8B8A8_SRGB,
          {fui(0.1f), fui(0.4f), fui(0.8f), fui(0.9f)}},
         {"b4g4r4a4", VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
          VK_FORMAT_B4G4R4A4_UNORM_PACK16,
          {fui(1.0f / 15.0f), fui(4.0f / 15.0f), fui(9.0f / 15.0f),
           fui(14.0f / 15.0f)}},
         {"s8", VK_BORDER_COLOR_INT_CUSTOM_EXT, VK_FORMAT_S8_UINT,
          {173, 0, 0, 1}},
         {"astc4x4", VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
          VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
          {fui(0.125f), fui(0.25f), fui(0.5f), fui(1.0f)}},
         {"no_fmt", VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, VK_FORMAT_UNDEFINED,
          {fui(0.5f), fui(0.5f), fui(0.5f), fui(1.0f)}},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(custom_cases); ++i) {
         VkSamplerCustomBorderColorCreateInfoEXT cbc = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
            .format = custom_cases[i].fmt,
         };
         memcpy(cbc.customBorderColor.uint32, custom_cases[i].rgba,
                sizeof(custom_cases[i].rgba));
         VkSamplerCreateInfo cci = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .pNext = &cbc,
            .magFilter = VK_FILTER_NEAREST,
            .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .borderColor = custom_cases[i].bc,
            .minLod = 0.0f,
            .maxLod = 10.0f,
         };
         char tag[64];
         snprintf(tag, sizeof(tag), "custom_%s", custom_cases[i].name);
         test_sampler_case(dev, tag, &cci);
      }

      /* YCbCr 2-plane sampler (luma NEAREST, chroma LINEAR) */
      struct vk_ycbcr_conversion ycbcr = {0};
      vk_object_base_init(&dev->vk, &ycbcr.base,
                          VK_OBJECT_TYPE_SAMPLER_YCBCR_CONVERSION);
      ycbcr.state.chroma_filter = VK_FILTER_LINEAR;
      VkSamplerYcbcrConversionInfo yinfo = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO,
         .conversion = vk_ycbcr_conversion_to_handle(&ycbcr),
      };
      VkSamplerCreateInfo yci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .pNext = &yinfo,
         .magFilter = VK_FILTER_NEAREST,
         .minFilter = VK_FILTER_NEAREST,
         .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
         .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .minLod = 0.0f,
         .maxLod = 0.0f,
      };
      pdev.apple9_d3d_mip_rounding = true;
      test_sampler_case(dev, "ycbcr_2plane_d3d", &yci);
      pdev.apple9_d3d_mip_rounding = false;
      vk_object_base_finish(&ycbcr.base);

      /* Immutable fetch & reload samplers */
      uint8_t fetch_samp[AGX_APPLE9_SAMPLER_TABLE_STRIDE] = {0};
      agx_apple9_pack_fetch_sampler(fetch_samp);
      verify_bytes("samp.fetch", fetch_samp, sizeof(fetch_samp));
   }

   /* 3. Buffer views / texel buffers */
   test_texel_buffer_case(dev, "r8_off0", PIPE_FORMAT_R8_UINT, hi_addr, hi_addr,
                          1000, 0);
   test_texel_buffer_case(dev, "r8_off15_max", PIPE_FORMAT_R8_UINT,
                          hi48_addr + 15, hi48_addr + 15,
                          AGX_TEXTURE_BUFFER_MAX_SIZE - 16,
                          UINT64_C(0x4000000000));
   test_texel_buffer_case(dev, "r8g8_srgb_off6", PIPE_FORMAT_R8G8_SRGB,
                          hi_addr + 6, hi_addr + 6, 4096, 0);
   test_texel_buffer_case(dev, "bgra8_off4", PIPE_FORMAT_B8G8R8A8_UNORM,
                          hi_addr + 4, hi_addr + 4, 20000, 0);
   test_texel_buffer_case(dev, "rgba16f_off8", PIPE_FORMAT_R16G16B16A16_FLOAT,
                          hi_addr + 8, hi_addr + 8, 12345, 0);
   test_texel_buffer_case(dev, "rgb32f_off24", PIPE_FORMAT_R32G32B32_FLOAT,
                          hi_addr + 24, hi_addr + 24, 64, 0);
   test_texel_buffer_case(dev, "rgba32f_off0", PIPE_FORMAT_R32G32B32A32_FLOAT,
                          hi48_addr, hi48_addr, 50000, 0);

   /* 4. Null descriptors */
   {
      uint8_t null_tex[AGX_APPLE9_TEXTURE_TABLE_STRIDE] = {0};
      uint8_t null_pbe[AGX_APPLE9_TEXTURE_TABLE_STRIDE] = {0};
      agx_apple9_set_null_texture(null_tex);
      agx_apple9_set_null_pbe(null_pbe);
      verify_bytes("null.texture", null_tex, sizeof(null_tex));
      verify_bytes("null.pbe", null_pbe, sizeof(null_pbe));
   }

   /* 5. Small hardware packets (ZLS, Scissor, DepthBias, Stencil, Cull, PPP,
    *    ISP_ZLS_PIXELS, SparseBlock, CDM/VDM stream ops) */
   {
      struct ail_layout z16 = {.format = PIPE_FORMAT_Z16_UNORM,
                               .tiling = AIL_TILING_GPU,
                               .compressed = true};
      struct ail_layout s8 = {.format = PIPE_FORMAT_S8_UINT,
                              .tiling = AIL_TILING_TWIDDLED,
                              .compressed = false};
      struct agx_zls args = {.z_load = true, .z_store = true,
                             .s_load = false, .s_store = true};
      struct agx_zls_control_packed zls = {0};
      agx_pack_zls_control(&zls, &z16, &s8, &args);
      verify_bytes("hw.zls_z16_s8", &zls, sizeof(zls));

      uint32_t cdm_bar[1] = {0};
      agx_cdm_barrier(cdm_bar, AGX_CHIP_G16G);
      verify_bytes("hw.cdm_barrier", cdm_bar, sizeof(cdm_bar));

      uint32_t cdm_term[2] = {0};
      agx_cdm_terminate(cdm_term);
      verify_bytes("hw.cdm_terminate", cdm_term, sizeof(cdm_term));

      uint32_t vdm_term[8] = {0};
      agx_vdm_terminate(vdm_term);
      verify_bytes("hw.vdm_terminate", vdm_term, sizeof(vdm_term));

      uint32_t cdm_jmp[2] = {0};
      agx_cdm_jump(cdm_jmp, UINT64_C(0x2a12345678));
      verify_bytes("hw.cdm_jump", cdm_jmp, sizeof(cdm_jmp));

      uint32_t vdm_jmp[2] = {0};
      agx_vdm_jump(vdm_jmp, UINT64_C(0x1f87654320));
      verify_bytes("hw.vdm_jump", vdm_jmp, sizeof(vdm_jmp));

      struct agx_scissor_packed sc = {0};
      agx_pack_scissor(&sc, 13, 1920, 29, 1080, 0.125f, 0.875f);
      verify_bytes("hw.scissor", &sc, sizeof(sc));

      struct agx_depth_bias_packed db = {0};
      agx_pack_depth_bias(&db, -1.5f, 2.25f, 0.0625f);
      verify_bytes("hw.depth_bias", &db, sizeof(db));

      uint32_t st = agx_pack_fragment_stencil(
         0x5a, 0xa5, AGX_STENCIL_OP_INCR_SAT, AGX_STENCIL_OP_DECR_WRAP,
         AGX_STENCIL_OP_REPLACE, AGX_ZS_FUNC_GEQUAL);
      verify_bytes("hw.stencil", &st, sizeof(st));

      uint32_t cull = agx_pack_cull(true, false, AGX_PPP_VERTEX_1, true, false,
                                    true, true, false);
      verify_bytes("hw.cull", &cull, sizeof(cull));

      uint32_t ppp = agx_pack_cr_ppp_control(false, true, false, 1);
      verify_bytes("hw.cr_ppp_control", &ppp, sizeof(ppp));

      uint32_t zlsp = agx_pack_cr_isp_zls_pixels(1920, 1080);
      verify_bytes("hw.cr_isp_zls_pixels", &zlsp, sizeof(zlsp));

      uint32_t sb = agx_pack_sparse_block(UINT64_C(0x5432104000), true, true);
      verify_bytes("hw.sparse_block", &sb, sizeof(sb));
   }

   if (!g_dump) {
      CHECK(g_idx == ARRAY_SIZE(g_golden));
      /* Verify 48-bit addresses (> 40-bit G13 limit) pack cleanly directly. */
      const uint64_t va48 = UINT64_C(0xabcde1234000);
      struct hk_apple9_texel_metadata m = {0};
      uint8_t tex48[AGX_APPLE9_TEXTURE_TABLE_STRIDE] = {0};
      uint8_t pbe48[AGX_APPLE9_TEXTURE_TABLE_STRIDE] = {0};
      uint32_t store48 = 0;
      hk_pack_texel_buffer(dev, PIPE_FORMAT_R32_UINT, va48, va48, 256, 0, &m,
                           tex48, pbe48, &store48);
      uint64_t tex_addr, pbe_addr;
      memcpy(&tex_addr, tex48 + 8, sizeof(tex_addr));
      memcpy(&pbe_addr, pbe48 + 8, sizeof(pbe_addr));
      CHECK(((tex_addr & ((UINT64_C(1) << 44) - 1)) << 4) == va48);
      CHECK(((pbe_addr & ((UINT64_C(1) << 44) - 1)) << 4) == va48);

      /* Verify oversized linear strides are rejected before touching out and
       * fail sampled view creation rather than publishing a zero-VA prefix. */
      struct agx_apple9_texture_desc bad_stride = {
         .dimension = AGX_TEXTURE_DIMENSION_2D,
         .layout = AGX_LAYOUT_LINEAR,
         .mode = AGX_IMAGE_MODE_NORMAL,
         .width = 64, .height = 2, .depth = 1,
         .address = va48,
         .linear_stride_B = AGX_APPLE9_MAX_TEXTURE_LINEAR_STRIDE + 16,
      };
      uint8_t sentinel[AGX_APPLE9_TEXTURE_TABLE_STRIDE];
      uint8_t expected[AGX_APPLE9_TEXTURE_TABLE_STRIDE];
      memset(sentinel, 0xa5, sizeof(sentinel));
      memset(expected, 0xa5, sizeof(expected));
      CHECK(!agx_apple9_pack_texture(sentinel, dev->dev.chip, &bad_stride));
      CHECK(!memcmp(sentinel, expected, sizeof(sentinel)));
      bad_stride.linear_stride_B = AGX_APPLE9_MAX_TEXTURE_LINEAR_STRIDE;
      CHECK(agx_apple9_pack_texture(sentinel, dev->dev.chip, &bad_stride));

      const VkImageCreateInfo bad_img_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8_UNORM,
         .extent = {64, 2, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_LINEAR,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      struct hk_image bad_img = {0};
      vk_image_init(&dev->vk, &bad_img.vk, &bad_img_ci);
      bad_img.plane_count = 1;
      bad_img.planes[0].addr = va48;
      bad_img.planes[0].layout = (struct ail_layout){
         .width_px = 64, .height_px = 2, .depth_px = 1,
         .levels = 1, .sample_count_sa = 1,
         .tiling = AIL_TILING_LINEAR, .format = PIPE_FORMAT_R8_UNORM,
         .linear_stride_B = AGX_APPLE9_MAX_TEXTURE_LINEAR_STRIDE + 16,
      };
      ail_make_miptree(&bad_img.planes[0].layout);
      VkImageViewCreateInfo bad_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = hk_image_to_handle(&bad_img),
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R8_UNORM,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      VkImageView bad_view = VK_NULL_HANDLE;
      CHECK(hk_CreateImageView(hk_device_to_handle(dev), &bad_ci, NULL,
                               &bad_view) != VK_SUCCESS);
      CHECK(bad_view == VK_NULL_HANDLE);
      vk_image_finish(&bad_img.vk);

      /* Also verify hk_CreateImage rejects unencodable explicit linear pitches
       * (too small, misaligned, > 1 MiB for PBE usages, > 4 MiB or > 4 GiB). */
      const struct {
         uint64_t pitch;
         VkImageUsageFlags usage;
         bool expect_ok;
      } pitch_cases[] = {
         {0, VK_IMAGE_USAGE_SAMPLED_BIT, false},
         {16, VK_IMAGE_USAGE_SAMPLED_BIT, false}, /* < 64-byte row */
         {72, VK_IMAGE_USAGE_SAMPLED_BIT, false}, /* unaligned to 16B */
         {AGX_APPLE9_MAX_LINEAR_STRIDE + 16, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false},
         {AGX_APPLE9_MAX_LINEAR_STRIDE + 16, VK_IMAGE_USAGE_STORAGE_BIT, false},
         {AGX_APPLE9_MAX_LINEAR_STRIDE + 16, VK_IMAGE_USAGE_SAMPLED_BIT, true},
         {AGX_APPLE9_MAX_TEXTURE_LINEAR_STRIDE + 16, VK_IMAGE_USAGE_SAMPLED_BIT, false},
         {(UINT64_C(1) << 32) + 64, VK_IMAGE_USAGE_SAMPLED_BIT, false},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(pitch_cases); ++i) {
         const VkSubresourceLayout plane_layout = {
            .offset = 0,
            .rowPitch = pitch_cases[i].pitch,
         };
         const VkImageDrmFormatModifierExplicitCreateInfoEXT mod_ci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
            .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
            .drmFormatModifierPlaneCount = 1,
            .pPlaneLayouts = &plane_layout,
         };
         const VkImageCreateInfo img_ci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = &mod_ci,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8_UNORM,
            .extent = {64, 2, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            .usage = pitch_cases[i].usage,
         };
         VkImage img_handle = VK_NULL_HANDLE;
         VkResult res = hk_CreateImage(hk_device_to_handle(dev), &img_ci, NULL,
                                       &img_handle);
         if (pitch_cases[i].expect_ok) {
            CHECK(res == VK_SUCCESS && img_handle != VK_NULL_HANDLE);
            hk_DestroyImage(hk_device_to_handle(dev), img_handle, NULL);
         } else {
            CHECK(res == VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
            CHECK(img_handle == VK_NULL_HANDLE);
         }
      }

      /* Verify DRM_FORMAT_MOD_LINEAR format query enforces 1 layer / 1 mip and
       * layered linear sampled views are rejected. */
      const VkPhysicalDeviceImageDrmFormatModifierInfoEXT lin_mod_q = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
         .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      const VkPhysicalDeviceImageFormatInfo2 lin_fmt_q = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
         .pNext = &lin_mod_q,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .type = VK_IMAGE_TYPE_2D,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      VkImageFormatProperties2 lin_fmt_props = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      };
      CHECK(hk_GetPhysicalDeviceImageFormatProperties2(
               hk_physical_device_to_handle(&pdev), &lin_fmt_q,
               &lin_fmt_props) == VK_SUCCESS);
      CHECK(lin_fmt_props.imageFormatProperties.maxArrayLayers == 1);
      CHECK(lin_fmt_props.imageFormatProperties.maxMipLevels == 1);

      const VkImageCreateInfo lin_arr_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = {64, 32, 1},
         .mipLevels = 1,
         .arrayLayers = 2,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_LINEAR,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      struct hk_image lin_arr_img = {0};
      vk_image_init(&dev->vk, &lin_arr_img.vk, &lin_arr_ci);
      lin_arr_img.plane_count = 1;
      lin_arr_img.planes[0].addr = va48;
      lin_arr_img.planes[0].layout = (struct ail_layout){
         .width_px = 64, .height_px = 32, .depth_px = 2,
         .levels = 1, .sample_count_sa = 1,
         .tiling = AIL_TILING_LINEAR, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      ail_make_miptree(&lin_arr_img.planes[0].layout);
      const VkImageViewCreateInfo lin_arr_vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = hk_image_to_handle(&lin_arr_img),
         .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2},
      };
      VkImageView lin_arr_view = VK_NULL_HANDLE;
      CHECK(hk_CreateImageView(hk_device_to_handle(dev), &lin_arr_vi, NULL,
                               &lin_arr_view) != VK_SUCCESS);
      CHECK(lin_arr_view == VK_NULL_HANDLE);
      vk_image_finish(&lin_arr_img.vk);

      /* Verify graphics/transfer-to-HOST_READ barrier tracking across Apple9
       * chips without touching ordinary present, read-only, or compute-only
       * dependencies. */
      const struct {
         VkPipelineStageFlags2 src, dst;
         VkAccessFlags2 writes, reads;
         bool flush;
      } host_cases[] = {
         {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
          VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT, true},
         {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT, true},
         {VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
          VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT, true},
         {VK_PIPELINE_STAGE_2_BLIT_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
          VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT, true},
         {VK_PIPELINE_STAGE_2_HOST_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
          VK_ACCESS_2_HOST_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT, false},
         {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
          VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT, false},
         {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
          VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_ACCESS_2_HOST_READ_BIT, false},
         {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
          VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, false},
         {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
          VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_HOST_WRITE_BIT, false},
         {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
          VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, 0, false},
      };
      const enum agx_chip host_chips[] = {
         AGX_CHIP_G16G, AGX_CHIP_G16C, AGX_CHIP_G17P, AGX_CHIP_G17G,
      };
      const enum agx_chip saved_chip = dev->dev.chip;
      for (unsigned c = 0; c < ARRAY_SIZE(host_chips); ++c) {
         dev->dev.chip = host_chips[c];
         struct hk_cmd_buffer *hcmd = calloc(1, sizeof(*hcmd));
         CHECK(hcmd);
         hcmd->vk.base.device = &dev->vk;
         hcmd->sync_events = UTIL_DYNARRAY_INIT;
         hcmd->ops = UTIL_DYNARRAY_INIT;
         hcmd->rp_ops = UTIL_DYNARRAY_INIT;
         hcmd->current_cdm_op_idx = UINT32_MAX;
         for (unsigned i = 0; i < ARRAY_SIZE(host_cases); ++i) {
            hcmd->render_host_flush_required = false;
            hk_cmd_sync_barrier(hcmd, host_cases[i].src, host_cases[i].dst,
                                host_cases[i].writes, host_cases[i].reads);
            CHECK(hcmd->render_host_flush_required == host_cases[i].flush);
         }
         util_dynarray_fini(&hcmd->sync_events);
         util_dynarray_fini(&hcmd->sync_remap);
         util_dynarray_fini(&hcmd->ops);
         util_dynarray_fini(&hcmd->rp_ops);
         free(hcmd);
      }

      /* Verify a barrier-only CB (no local VDM stream) still enters
       * hk_make_render_writes_available() on EndCommandBuffer (covering
       * graphics/transfer writes from earlier CBs in submission order) and
       * handles marker BO allocation OOM cleanly, while a non-HOST_READ
       * barrier-only CB performs no marker allocation. */
      dev->dev.chip = AGX_CHIP_G16G;
      struct vk_instance hinst = {0};
      hinst.base.type = VK_OBJECT_TYPE_INSTANCE;
      hinst.base.client_visible = true;
      list_inithead(&hinst.debug_utils.callbacks);
      mtx_init(&hinst.debug_utils.callbacks_mutex, mtx_plain);
      list_inithead(&hinst.debug_report.callbacks);
      mtx_init(&hinst.debug_report.callbacks_mutex, mtx_plain);
      pdev.vk.instance = &hinst;
      simple_mtx_init(&dev->cmd_bos.lock, mtx_plain);
      pthread_mutex_init(&dev->dev.bo_cache.lock, NULL);
      list_inithead(&dev->dev.bo_cache.lru);
      list_inithead(&dev->dev.bo_cache.retired);
      for (unsigned b = 0; b < ARRAY_SIZE(dev->dev.bo_cache.buckets); ++b)
         list_inithead(&dev->dev.bo_cache.buckets[b]);
      dev->dev.ops.bo_alloc = fail_bo_alloc;
      struct hk_cmd_pool hpool = {0};
      hpool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
      hpool.vk.base.device = &dev->vk;
      hpool.vk.alloc = dev->vk.alloc;

      for (unsigned mode = 0; mode < 3; ++mode) {
         struct hk_cmd_buffer *hcmd = calloc(1, sizeof(*hcmd));
         CHECK(hcmd);
         hcmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
         hcmd->vk.base.device = &dev->vk;
         hcmd->vk.pool = &hpool.vk;
         hcmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
         hcmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
         list_inithead(&hcmd->control_streams);
         hcmd->sync_events = UTIL_DYNARRAY_INIT;
         hcmd->ops = UTIL_DYNARRAY_INIT;
         hcmd->rp_ops = UTIL_DYNARRAY_INIT;
         hcmd->current_cdm_op_idx = UINT32_MAX;
         if (mode == 0 || mode == 2) {
            hk_cmd_sync_barrier(hcmd, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                VK_PIPELINE_STAGE_2_HOST_BIT,
                                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                VK_ACCESS_2_HOST_READ_BIT);
         } else {
            hk_cmd_sync_barrier(hcmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_2_HOST_BIT,
                                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                VK_ACCESS_2_HOST_READ_BIT);
         }
         if (mode == 2) {
            /* Force sync_events capacity reservation failure to verify OOM
             * returns VK_ERROR_OUT_OF_HOST_MEMORY cleanly without allocating
             * a marker BO or dereferencing NULL. */
            hcmd->sync_events.size = UINT_MAX - sizeof(struct hk_sync_event) + 1;
            hcmd->sync_events.capacity = hcmd->sync_events.size;
         }
         g_fail_bo_alloc_calls = 0;
         VkResult end_res = hk_EndCommandBuffer(hk_cmd_buffer_to_handle(hcmd));
         if (mode == 0) {
            CHECK(g_fail_bo_alloc_calls >= 1);
            CHECK(end_res != VK_SUCCESS);
         } else if (mode == 1) {
            CHECK(g_fail_bo_alloc_calls == 0);
            CHECK(end_res == VK_SUCCESS);
         } else {
            CHECK(g_fail_bo_alloc_calls == 0);
            CHECK(end_res == VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         util_dynarray_fini(&hcmd->sync_events);
         util_dynarray_fini(&hcmd->sync_remap);
         util_dynarray_fini(&hcmd->ops);
         util_dynarray_fini(&hcmd->rp_ops);
         free(hcmd);
      }
      pthread_mutex_destroy(&dev->dev.bo_cache.lock);
      simple_mtx_destroy(&dev->cmd_bos.lock);
      pdev.vk.instance = NULL;
      mtx_destroy(&hinst.debug_report.callbacks_mutex);
      mtx_destroy(&hinst.debug_utils.callbacks_mutex);
      dev->dev.chip = saved_chip;

      /* Verify CDM entry cache flush is emitted on G17P and G17G (and not
       * duplicated on re-lookup), while G13G/G16G/G16C start without one. */
      const enum agx_chip cdm_chips[] = {
         AGX_CHIP_G13G, AGX_CHIP_G16G, AGX_CHIP_G16C, AGX_CHIP_G17P,
         AGX_CHIP_G17G,
      };
      static uint8_t cdm_pool[4096];
      for (unsigned c = 0; c < ARRAY_SIZE(cdm_chips); ++c) {
         struct hk_cmd_buffer *ccmd = calloc(1, sizeof(*ccmd));
         CHECK(ccmd);
         dev->dev.chip = cdm_chips[c];
         ccmd->vk.base.device = &dev->vk;
         ccmd->sync_events = UTIL_DYNARRAY_INIT;
         ccmd->sync_remap = UTIL_DYNARRAY_INIT;
         list_inithead(&ccmd->control_streams);
         ccmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = cdm_pool;
         ccmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
         struct hk_cs *cs = hk_cmd_buffer_get_cs(ccmd, true);
         CHECK(cs);
         if (cdm_chips[c] == AGX_CHIP_G17P || cdm_chips[c] == AGX_CHIP_G17G) {
            uint32_t expected;
            agx_cdm_barrier(&expected, cdm_chips[c]);
            CHECK(cs->current == cs->start + AGX_CDM_BARRIER_LENGTH);
            CHECK(*(uint32_t *)cs->start == expected);
            CHECK(cs->stats.flushes == 1 && !cs->cdm_dirty);
         } else {
            CHECK(cs->current == cs->start && cs->stats.flushes == 0);
         }
         uint8_t *cur = cs->current;
         CHECK(hk_cmd_buffer_get_cs(ccmd, true) == cs);
         CHECK(cs->current == cur);
         list_del(&cs->node);
         free(cs);
         util_dynarray_fini(&ccmd->sync_events);
         util_dynarray_fini(&ccmd->sync_remap);
         free(ccmd);
      }

      CHECK(hk_apple9_compile_failure_code(AGX_COMPILE_OOM) ==
            VK_ERROR_OUT_OF_HOST_MEMORY);
      CHECK(hk_apple9_compile_failure_code(AGX_COMPILE_REGISTER_PRESSURE) ==
            VK_ERROR_FEATURE_NOT_PRESENT);
      CHECK(hk_apple9_compile_failure_code(AGX_COMPILE_UNSUPPORTED) ==
            VK_ERROR_FEATURE_NOT_PRESENT);

      char *env[] = {"AGX_APPLE9_RCACHE_DIST=1", "HK_APPLE9_COOPMAT2_STAGE=0",
                     "HK_G17G_HW_RESOLVE_S0=0", "HK_NO_HW_RT=0", NULL};
      char *changed[] = {"AGX_APPLE9_RCACHE_DIST=2", "HK_APPLE9_COOPMAT2_STAGE=1",
                         "HK_G17G_HW_RESOLVE_S0=1", "HK_NO_HW_RT=1"};
      uint64_t key = hk_compiler_env_hash(env);
      for (unsigned i = 0; i < ARRAY_SIZE(changed); ++i) {
         char *saved = env[i];
         env[i] = changed[i];
         CHECK(hk_compiler_env_hash(env) != key);
         env[i] = saved;
      }
      char *reordered[] = {env[3], env[2], env[1], env[0],
                           "HK_APPLE9_MESH_ROUTE_LOG=1", NULL};
      CHECK(hk_compiler_env_hash(reordered) == key);

      /* Verify G17G compiler cache key is distinct from G16G/G17P and does not
       * collide with native_mesh (bit 57). */
      pdev.dev.chip = AGX_CHIP_G16G;
      pdev.dev.params.features = 0;
      uint64_t f_g16 = hk_physical_device_compiler_flags(&pdev);
      pdev.dev.params.features = DRM_ASAHI_FEATURE_NATIVE_MESH;
      uint64_t f_g16_mesh = hk_physical_device_compiler_flags(&pdev);
      pdev.dev.chip = AGX_CHIP_G17G;
      pdev.dev.params.features = 0;
      uint64_t f_g17g = hk_physical_device_compiler_flags(&pdev);
      CHECK(f_g17g != f_g16);
      CHECK(f_g17g != f_g16_mesh);
      CHECK((f_g17g ^ f_g16) == (UINT64_C(1) << 56));
      pdev.dev.chip = saved_chip;
      pdev.dev.params.features = 0;
      dev->dev.chip = saved_chip;

      printf("hk-apple9-descriptors: %u/%zu bit-exact golden checks + 48-bit VA + oversized stride + G17G CDM/cache-key pass\n",
             g_idx, ARRAY_SIZE(g_golden));
   }
   free(dev);
   return 0;
}
