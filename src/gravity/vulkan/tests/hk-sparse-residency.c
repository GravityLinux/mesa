/* Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

/* Apple9 images use hardware sparse texture ops directly, so
 * hk_apple9_lower_sparse_residency leaves non-buffer sparse textures intact
 * while lowering sparse texel buffers and residency code intrinsics.
 */
#include <stdio.h>

#include "gravity/compiler/agx_nir.h"
#include "gravity/compiler/agx_nir_texture.h"
#include "compiler/nir/nir_builder.h"
#include "vk_alloc.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

static const nir_shader_compiler_options options = {0};

static bool
check_image(nir_texop op, bool array)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "sparse");
   bool fetch = op == nir_texop_txf;
   nir_def *handle = nir_imm_int(&b, 0x1000);
   nir_def *coord = fetch ? nir_imm_ivec3(&b, 64, 64, 0)
                          : nir_imm_vec3(&b, 0.125, 0.125, 0.0);
   coord = nir_trim_vector(&b, coord, array ? 3 : 2);
   nir_def *grad = nir_imm_vec2(&b, 0.01, 0.01);
   nir_def *value = nir_build_tex(
      &b, op, .coord = coord, .texture_handle = handle,
      .sampler_handle = nir_imm_int(&b, 0x2000),
      .lod = op == nir_texop_txl ? nir_imm_float(&b, 0.0)
             : fetch ? nir_imm_int(&b, 0) : NULL,
      .dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32,
      .is_array = array, .is_sparse = true);
   nir_tex_instr *sample = nir_def_as_tex(value);
   if (op == nir_texop_txd) {
      nir_tex_instr_add_src(sample, nir_tex_src_ddx, grad);
      nir_tex_instr_add_src(sample, nir_tex_src_ddy, grad);
   }
   nir_def *res = nir_is_sparse_texels_resident(&b, 1, nir_channel(&b, value, 4));
   nir_store_global(&b, nir_vec4(&b, nir_channel(&b, value, 0),
                                 nir_channel(&b, value, 1),
                                 nir_channel(&b, value, 2),
                                 nir_b2i32(&b, res)),
                    nir_imm_int64(&b, 0), .align_mul = 4, .write_mask = 0xf);

   hk_apple9_lower_sparse_residency(b.shader);
   nir_validate_shader(b.shader, "after sparse residency lowering");

   bool ok = sample->is_sparse && sample->def.num_components == 5;
   if (!ok)
      fprintf(stderr, "sparse image op %u array %u was stripped instead of staying hw sparse\n",
              op, array);
   ralloc_free(b.shader);
   return ok;
}

static bool
check_buffer(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "sparse_buf");
   nir_def *handle = nir_imm_int(&b, 0x1000);
   nir_def *value = nir_build_tex(
      &b, nir_texop_txf, .coord = nir_imm_int(&b, 7),
      .texture_handle = handle, .dim = GLSL_SAMPLER_DIM_BUF,
      .dest_type = nir_type_float32, .is_sparse = true);
   nir_tex_instr *sample = nir_def_as_tex(value);
   nir_store_global(&b, value, nir_imm_int64(&b, 0), .align_mul = 4,
                    .write_mask = 0x1f);

   hk_apple9_lower_sparse_residency(b.shader);
   nir_validate_shader(b.shader, "after sparse buffer lowering");

   bool ok = !sample->is_sparse && sample->def.num_components == 4;
   if (!ok)
      fprintf(stderr, "sparse texel buffer was not lowered to software residency\n");
   ralloc_free(b.shader);
   return ok;
}

static bool
check_sparse_format_props(void)
{
   struct hk_instance inst = {0};
   vk_object_base_init(NULL, &inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   inst.vk.base.client_visible = true;
   list_inithead(&inst.vk.debug_utils.callbacks);
   mtx_init(&inst.vk.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&inst.vk.debug_report.callbacks);
   mtx_init(&inst.vk.debug_report.callbacks_mutex, mtx_plain);
   struct hk_physical_device pdev = {0};
   vk_object_base_init(NULL, &pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev.vk.instance = &inst.vk;
   pdev.dev.chip = AGX_CHIP_G16G;
   pdev.vk.supported_features.sparseBinding = true;
   pdev.vk.supported_features.sparseResidencyImage2D = true;
   pdev.vk.supported_features.sparseResidencyImage3D = true;
   pdev.vk.supported_features.sparseResidency4Samples = true;
   VkPhysicalDevice pd = hk_physical_device_to_handle(&pdev);

   /* 4x MSAA R8G8B8A8_UNORM must report standard 64x64x1 block shape. */
   VkPhysicalDeviceSparseImageFormatInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SPARSE_IMAGE_FORMAT_INFO_2,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .type = VK_IMAGE_TYPE_2D,
      .samples = VK_SAMPLE_COUNT_4_BIT,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
   };
   uint32_t count = 1;
   VkSparseImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_SPARSE_IMAGE_FORMAT_PROPERTIES_2,
   };
   hk_GetPhysicalDeviceSparseImageFormatProperties2(pd, &info, &count, &props);
   if (count != 1 ||
       props.properties.imageGranularity.width != 64 ||
       props.properties.imageGranularity.height != 64 ||
       props.properties.imageGranularity.depth != 1 ||
       (props.properties.flags & VK_SPARSE_IMAGE_FORMAT_NONSTANDARD_BLOCK_SIZE_BIT)) {
      fprintf(stderr, "4x MSAA sparse format props mismatch (count=%u %ux%ux%u flags=0x%x)\n",
              count, props.properties.imageGranularity.width,
              props.properties.imageGranularity.height,
              props.properties.imageGranularity.depth, props.properties.flags);
      return false;
   }

   /* 2x MSAA must report 0 sparse format properties (unsupported). */
   info.samples = VK_SAMPLE_COUNT_2_BIT;
   count = 1;
   hk_GetPhysicalDeviceSparseImageFormatProperties2(pd, &info, &count, &props);
   if (count != 0) {
      fprintf(stderr, "2x MSAA sparse format unexpectedly reported count=%u\n", count);
      return false;
   }

   /* 3D R8G8B8A8_UNORM must report 128x128x1 with NONSTANDARD_BLOCK_SIZE_BIT. */
   info.type = VK_IMAGE_TYPE_3D;
   info.samples = VK_SAMPLE_COUNT_1_BIT;
   info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   count = 1;
   hk_GetPhysicalDeviceSparseImageFormatProperties2(pd, &info, &count, &props);
   if (count != 1 ||
       props.properties.imageGranularity.width != 128 ||
       props.properties.imageGranularity.height != 128 ||
       props.properties.imageGranularity.depth != 1 ||
       !(props.properties.flags & VK_SPARSE_IMAGE_FORMAT_NONSTANDARD_BLOCK_SIZE_BIT)) {
      fprintf(stderr, "3D sparse format props mismatch (count=%u %ux%ux%u flags=0x%x)\n",
              count, props.properties.imageGranularity.width,
              props.properties.imageGranularity.height,
              props.properties.imageGranularity.depth, props.properties.flags);
      return false;
   }

   /* Depth/stencil sparse residency remains unsupported (count=0). */
   info.type = VK_IMAGE_TYPE_2D;
   info.format = VK_FORMAT_D32_SFLOAT;
   info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   count = 1;
   hk_GetPhysicalDeviceSparseImageFormatProperties2(pd, &info, &count, &props);
   if (count != 0) {
      fprintf(stderr, "D32 sparse format unexpectedly reported count=%u\n", count);
      return false;
   }

   /* BLOCK_TEXEL_VIEW_COMPATIBLE_BIT + SPARSE_RESIDENCY_BIT must be rejected
    * so uncompressed views of block-compressed images never bypass sparse_map. */
   const VkImageType block_types[] = {VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D};
   for (unsigned i = 0; i < ARRAY_SIZE(block_types); ++i) {
      VkPhysicalDeviceImageFormatInfo2 btv_info = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
         .format = VK_FORMAT_BC7_UNORM_BLOCK,
         .type = block_types[i],
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
         .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                  VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                  VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
      };
      VkImageFormatProperties2 btv_props = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      };
      if (hk_GetPhysicalDeviceImageFormatProperties2(pd, &btv_info, &btv_props) !=
          VK_ERROR_FORMAT_NOT_SUPPORTED) {
         fprintf(stderr,
                 "BLOCK_TEXEL_VIEW_COMPATIBLE + SPARSE_RESIDENCY unexpectedly supported for type=%u\n",
                 block_types[i]);
         return false;
      }
   }

   /* Verify 3D mipmapped sparse miptail offset stays within VkMemoryRequirements
    * (VUID-VkSparseMemoryBind-resourceOffset-01099) and oversized >4 GiB images
    * fail cleanly with VK_ERROR_OUT_OF_DEVICE_MEMORY. */
   struct hk_device dev = {0};
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   dev.dev.chip = AGX_CHIP_G16G;
   VkDevice vk_dev = hk_device_to_handle(&dev);

   VkImageCreateInfo ci3d = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
               VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
      .imageType = VK_IMAGE_TYPE_3D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {256, 256, 8},
      .mipLevels = 5,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkDeviceImageMemoryRequirements req_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
      .pCreateInfo = &ci3d,
   };
   VkMemoryRequirements2 mem_reqs = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
   };
   hk_GetDeviceImageMemoryRequirements(vk_dev, &req_info, &mem_reqs);

   uint32_t sp_count = 1;
   VkSparseImageMemoryRequirements2 sp_reqs = {
      .sType = VK_STRUCTURE_TYPE_SPARSE_IMAGE_MEMORY_REQUIREMENTS_2,
   };
   hk_GetDeviceImageSparseMemoryRequirements(vk_dev, &req_info, &sp_count,
                                             &sp_reqs);
   const VkSparseImageMemoryRequirements *sr = &sp_reqs.memoryRequirements;
   if (sp_count != 1 || sr->imageMipTailFirstLod == 0 ||
       sr->imageMipTailFirstLod >= 5 || sr->imageMipTailSize == 0 ||
       (sr->imageMipTailOffset % mem_reqs.memoryRequirements.alignment) != 0 ||
       (sr->imageMipTailSize % mem_reqs.memoryRequirements.alignment) != 0 ||
       sr->imageMipTailOffset + sr->imageMipTailSize >
          mem_reqs.memoryRequirements.size) {
      fprintf(stderr,
              "3D miptail out of bounds: lod=%u off=0x%llx sz=0x%llx mem=0x%llx align=0x%llx\n",
              sr->imageMipTailFirstLod,
              (unsigned long long)sr->imageMipTailOffset,
              (unsigned long long)sr->imageMipTailSize,
              (unsigned long long)mem_reqs.memoryRequirements.size,
              (unsigned long long)mem_reqs.memoryRequirements.alignment);
      return false;
   }

   /* Truncated sparse 3D mip chain (512x512x8 RGBA8, mipLevels=2): AIL expands
    * hardware levels internally, so Vulkan must clamp imageMipTailFirstLod to
    * mipLevels (2) with zero mip tail size/offset and no unused alias in size. */
   VkImageCreateInfo ci3d_trunc = ci3d;
   ci3d_trunc.extent = (VkExtent3D){512, 512, 8};
   ci3d_trunc.mipLevels = 2;
   req_info.pCreateInfo = &ci3d_trunc;
   hk_GetDeviceImageMemoryRequirements(vk_dev, &req_info, &mem_reqs);
   sp_count = 1;
   hk_GetDeviceImageSparseMemoryRequirements(vk_dev, &req_info, &sp_count,
                                             &sp_reqs);
   if (sp_count != 1 || sr->imageMipTailFirstLod != 2 ||
       sr->imageMipTailSize != 0 || sr->imageMipTailOffset != 0) {
      fprintf(stderr,
              "truncated 3D sparse miptail mismatch: lod=%u off=0x%llx sz=0x%llx\n",
              sr->imageMipTailFirstLod,
              (unsigned long long)sr->imageMipTailOffset,
              (unsigned long long)sr->imageMipTailSize);
      return false;
   }
   VkImageCreateInfo ci3d_trunc_nonres = ci3d_trunc;
   ci3d_trunc_nonres.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
   req_info.pCreateInfo = &ci3d_trunc_nonres;
   VkMemoryRequirements2 mem_reqs_nonres = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
   };
   hk_GetDeviceImageMemoryRequirements(vk_dev, &req_info, &mem_reqs_nonres);
   if (mem_reqs.memoryRequirements.size !=
       mem_reqs_nonres.memoryRequirements.size) {
      fprintf(stderr,
              "truncated 3D sparse image added unused miptail alias: 0x%llx vs 0x%llx\n",
              (unsigned long long)mem_reqs.memoryRequirements.size,
              (unsigned long long)mem_reqs_nonres.memoryRequirements.size);
      return false;
   }

   /* Oversized 4x MSAA (16384x16384 RGBA8 = 4 GiB) and 3D (1024x1024x1025 > 4 GiB):
    * vkGetDeviceImageMemoryRequirements must report exact 64-bit sizes without
    * aborting, while vkCreateImage fails cleanly with VK_ERROR_OUT_OF_DEVICE_MEMORY. */
   VkImageCreateInfo big_ms4 = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
               VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {16384, 16384, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_4_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   req_info.pCreateInfo = &big_ms4;
   hk_GetDeviceImageMemoryRequirements(vk_dev, &req_info, &mem_reqs);
   if (mem_reqs.memoryRequirements.size != UINT64_C(0x100000000)) {
      fprintf(stderr, "16384x16384 4x MSAA RGBA8 req size=0x%llx != 4 GiB\n",
              (unsigned long long)mem_reqs.memoryRequirements.size);
      return false;
   }
   sp_count = 1;
   hk_GetDeviceImageSparseMemoryRequirements(vk_dev, &req_info, &sp_count,
                                             &sp_reqs);
   if (sp_count != 1 || sp_reqs.memoryRequirements.imageMipTailFirstLod != 1) {
      fprintf(stderr, "16384x16384 4x MSAA sparse reqs failed\n");
      return false;
   }
   VkImage img = VK_NULL_HANDLE;
   if (hk_CreateImage(vk_dev, &big_ms4, NULL, &img) !=
       VK_ERROR_OUT_OF_DEVICE_MEMORY) {
      fprintf(stderr, "16384x16384 4x MSAA RGBA8 unexpectedly succeeded\n");
      return false;
   }

   /* Uncompressed 12288x15360 RGBA32 mipmapped (~3.75 GiB <= UINT32_MAX) must
    * succeed (not rejected by a coarse base-level precheck). */
   VkImageCreateInfo ok_mip = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32G32B32A32_SFLOAT,
      .extent = {12288, 15360, 1},
      .mipLevels = 14,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   if (hk_CreateImage(vk_dev, &ok_mip, NULL, &img) != VK_SUCCESS) {
      fprintf(stderr, "12288x15360 RGBA32 mipmapped unexpectedly failed\n");
      return false;
   }
   hk_DestroyImage(vk_dev, img, NULL);
   img = VK_NULL_HANDLE;

   VkImageCreateInfo big_3d = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_3D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {1024, 1024, 1025},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   req_info.pCreateInfo = &big_3d;
   hk_GetDeviceImageMemoryRequirements(vk_dev, &req_info, &mem_reqs);
   if (mem_reqs.memoryRequirements.size <= UINT32_MAX) {
      fprintf(stderr, "1024x1024x1025 3D RGBA8 req size wrapped: 0x%llx\n",
              (unsigned long long)mem_reqs.memoryRequirements.size);
      return false;
   }
   if (hk_CreateImage(vk_dev, &big_3d, NULL, &img) !=
       VK_ERROR_OUT_OF_DEVICE_MEMORY) {
      fprintf(stderr, "1024x1024x1025 3D RGBA8 unexpectedly succeeded\n");
      return false;
   }

   /* Driver-internal uncompressed block-texel views of mip 1 of a 257x257x4
    * sparse BC3 image (mip 0 = 9 pages -> 36-byte sparse-table offset, not
    * 16-byte aligned). Per-slice 2D_ARRAY views (used by
    * hk_meta_copy_image_to_buffer2 / hk_meta_copy_image2) must stay in normal
    * mode through the RO shadow VA and step across Z slices by the full
    * miptree layer_stride_B; internal multi-slice 3D views must retain
    * HK_APPLE9_STORAGE_LINEAR_2D_INDEX with exact layer_stride_el. */
   dev.dev.sparse_ro_offset = UINT64_C(0x4000000000);
   VkImageCreateInfo bc3_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
               VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
      .imageType = VK_IMAGE_TYPE_3D,
      .format = VK_FORMAT_BC3_UNORM_BLOCK,
      .extent = {257, 257, 4},
      .mipLevels = 4,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   struct hk_image bc3_img = {0};
   vk_image_init(&dev.vk, &bc3_img.vk, &bc3_ci);
   bc3_img.plane_count = 1;
   bc3_img.planes[0].addr = UINT64_C(0x2000000000);
   bc3_img.planes[0].layout = (struct ail_layout){
      .width_px = 257, .height_px = 257, .depth_px = 4, .levels = 4,
      .sample_count_sa = 1, .format = PIPE_FORMAT_DXT5_RGBA,
      .tiling = AIL_TILING_GPU, .mipmapped_z = true, .writeable_image = true,
   };
   ail_make_miptree(&bc3_img.planes[0].layout);
   if ((ail_bytes_to_pages(bc3_img.planes[0].layout.level_offsets_B[1]) % 4) == 0) {
      fprintf(stderr, "expected mip 1 page offset to be non-multiple of 4\n");
      vk_image_finish(&bc3_img.vk);
      return false;
   }
   struct agx_va sparse_va = {.addr = UINT64_C(0x3000000000)};
   struct agx_bo sparse_map_bo = {.va = &sparse_va};
   bc3_img.planes[0].sparse_map = &sparse_map_bo;

   uint64_t slice_addrs[2] = {0, 0};
   for (unsigned z = 0; z < 2; ++z) {
      VkImageViewUsageCreateInfo usage_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT,
      };
      VkImageViewCreateInfo bc3_vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .pNext = &usage_info,
         .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
         .image = hk_image_to_handle(&bc3_img),
         .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
         .format = VK_FORMAT_R32G32B32A32_UINT,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, z, 1},
      };
      VkImageView bc3_view = VK_NULL_HANDLE;
      if (hk_CreateImageView(vk_dev, &bc3_vi, NULL, &bc3_view) != VK_SUCCESS) {
         fprintf(stderr, "internal sparse 3D BC3 mip-1 z=%u view failed\n", z);
         vk_image_finish(&bc3_img.vk);
         return false;
      }
      struct hk_image_view *v = hk_image_view_from_handle(bc3_view);
      uint64_t addr_word = 0;
      memcpy(&addr_word, v->apple9_storage.texture + 8, sizeof(addr_word));
      slice_addrs[z] = (addr_word & ((UINT64_C(1) << 40) - 1)) << 4;
      uint64_t expected = agx_rw_addr_to_ro(
         &dev.dev, bc3_img.planes[0].addr +
                      ail_get_layer_level_B(&bc3_img.planes[0].layout, z, 1));
      if (slice_addrs[z] != expected) {
         fprintf(stderr,
                 "sparse 3D BC3 mip-1 z=%u addr=0x%llx != expected 0x%llx\n",
                 z, (unsigned long long)slice_addrs[z],
                 (unsigned long long)expected);
         hk_DestroyImageView(vk_dev, bc3_view, NULL);
         vk_image_finish(&bc3_img.vk);
         return false;
      }
      hk_DestroyImageView(vk_dev, bc3_view, NULL);
   }
   if (slice_addrs[1] - slice_addrs[0] !=
       bc3_img.planes[0].layout.layer_stride_B) {
      fprintf(stderr, "sparse 3D BC3 Z stride mismatch: 0x%llx != 0x%llx\n",
              (unsigned long long)(slice_addrs[1] - slice_addrs[0]),
              (unsigned long long)bc3_img.planes[0].layout.layer_stride_B);
      vk_image_finish(&bc3_img.vk);
      return false;
   }

   VkImageViewUsageCreateInfo dst3d_usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT,
   };
   VkImageViewCreateInfo dst3d_vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &dst3d_usage,
      .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
      .image = hk_image_to_handle(&bc3_img),
      .viewType = VK_IMAGE_VIEW_TYPE_3D,
      .format = VK_FORMAT_R32G32B32A32_UINT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 0, 1},
   };
   VkImageView dst3d_view = VK_NULL_HANDLE;
   if (hk_CreateImageView(vk_dev, &dst3d_vi, NULL, &dst3d_view) != VK_SUCCESS) {
      fprintf(stderr, "internal sparse 3D BC3 multi-slice storage view failed\n");
      vk_image_finish(&bc3_img.vk);
      return false;
   }
   struct hk_image_view *v3d = hk_image_view_from_handle(dst3d_view);
   if (!(v3d->apple9_storage.native_ok & HK_APPLE9_STORAGE_LINEAR_2D_INDEX) ||
       v3d->apple9_storage.alias_3d.layer_stride_el !=
          bc3_img.planes[0].layout.layer_stride_B / 16) {
      fprintf(stderr,
              "internal sparse 3D BC3 storage view lost linear_2d_3d stride\n");
      hk_DestroyImageView(vk_dev, dst3d_view, NULL);
      vk_image_finish(&bc3_img.vk);
      return false;
   }
   hk_DestroyImageView(vk_dev, dst3d_view, NULL);
   vk_image_finish(&bc3_img.vk);

   return true;
}

int
main(void)
{
   const nir_texop ops[] = {nir_texop_txl, nir_texop_tex, nir_texop_txd,
                            nir_texop_tg4, nir_texop_txf};
   bool ok = true;
   for (unsigned i = 0; i < ARRAY_SIZE(ops); ++i) {
      ok &= check_image(ops[i], false);
      ok &= check_image(ops[i], true);
   }
   ok &= check_buffer();
   ok &= check_sparse_format_props();
   return ok ? 0 : 1;
}
