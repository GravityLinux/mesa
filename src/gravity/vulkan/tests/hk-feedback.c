/* SPDX-License-Identifier: MIT */
#include <stdio.h>
#include "../hk_cmd_buffer.h"
#include "../hk_cmd_draw_priv.h"
#include "../hk_device.h"
#include "../hk_entrypoints.h"
#include "../hk_feedback.h"
#include "../hk_image.h"
#include "../hk_image_view.h"
#include "vk_framebuffer.h"
#include "vk_render_pass.h"
#include "gravity/lib/agx_tilebuffer.h"
#include "libagx_shaders.h"

static unsigned precomp_dispatches;
static enum libagx_program last_precomp_idx;
static struct agx_grid last_precomp_grid;
static uint8_t last_precomp_data[64];
static size_t last_precomp_size;

void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data, size_t size);
void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier,
                           enum libagx_program idx, void *data, size_t size)
{
   precomp_dispatches++;
   last_precomp_idx = idx;
   last_precomp_grid = grid;
   last_precomp_size = MIN2(size, sizeof(last_precomp_data));
   if (data && last_precomp_size)
      memcpy(last_precomp_data, data, last_precomp_size);
   (void)hk_cmd_buffer_get_cs(cmd, true);
}
#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%u: %s\n", __LINE__, #x);                            \
         return 1;                                                             \
      }                                                                        \
   } while (0)
int
main(void)
{
   const VkFormat formats[] = {VK_FORMAT_R8_UINT, VK_FORMAT_R16_UINT,
                               VK_FORMAT_R8G8_UINT, VK_FORMAT_R32_UINT,
                               VK_FORMAT_R16G16_UINT, VK_FORMAT_R32G32_UINT,
                               VK_FORMAT_R8G8B8A8_SRGB,
                               VK_FORMAT_R8G8B8A8_SNORM,
                               VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                               VK_FORMAT_R16_SFLOAT,
                               VK_FORMAT_R16G16B16A16_SFLOAT,
                               VK_FORMAT_R32G32B32A32_SFLOAT};
   struct agx_device dev = {.chip = AGX_CHIP_G16G};
   for (unsigned i = 0; i < ARRAY_SIZE(formats); ++i) {
      VkFormat raw = hk_feedback_raw_format(formats[i]);
      CHECK(vk_format_is_uint(raw));
      CHECK(vk_format_get_blocksize(raw) ==
            vk_format_get_blocksize(formats[i]));
      CHECK(ail_pixel_format[hk_format_to_pipe_format(raw)].channels ==
            ail_pixel_format[hk_format_to_pipe_format(formats[i])].channels);
      CHECK(hk_feedback_can_compress(&dev, VK_IMAGE_TYPE_2D, formats[i], 1));
      enum pipe_format pf = hk_format_to_pipe_format(raw);
      struct agx_tilebuffer_layout tib = agx_build_tilebuffer_layout(&pf, 1, 1);
      struct drm_asahi_cmd_render render = {0};
      agx_tilebuffer_set_drm_cmd(&render, &tib);
      CHECK(render.utile_width_px % 16 == 0);
      CHECK(render.utile_height_px % 16 == 0);
      CHECK(!hk_feedback_can_compress(&dev, VK_IMAGE_TYPE_3D, formats[i], 1));
      CHECK(!hk_feedback_can_compress(&dev, VK_IMAGE_TYPE_2D, formats[i], 4));
   }
   CHECK(hk_feedback_raw_format(VK_FORMAT_B10G11R11_UFLOAT_PACK32) ==
         VK_FORMAT_UNDEFINED);
   const VkFormat zs_formats[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_S8_UINT,
                                  VK_FORMAT_D32_SFLOAT_S8_UINT};
   for (unsigned i = 0; i < ARRAY_SIZE(zs_formats); ++i) {
      /* Depth/stencil planes decompress through copies, not raw blits. */
      CHECK(hk_feedback_raw_format(zs_formats[i]) == VK_FORMAT_UNDEFINED);
      CHECK(hk_feedback_can_compress(&dev, VK_IMAGE_TYPE_2D, zs_formats[i], 1));
      CHECK(!hk_feedback_can_compress(&dev, VK_IMAGE_TYPE_2D, zs_formats[i], 4));
   }
   CHECK(!hk_feedback_can_compress(&dev, VK_IMAGE_TYPE_2D, VK_FORMAT_D16_UNORM, 1));
   CHECK(!hk_feedback_can_compress(&dev, VK_IMAGE_TYPE_2D,
                                   VK_FORMAT_D16_UNORM_S8_UINT, 1));

   struct hk_cmd_buffer cmd = {0}, other = {0};
   struct hk_image a = {0}, b = {0};
   a.planes[0].bo = b.planes[0].bo = (void *)0x1000;
   struct hk_image_view view = {.vk = {.image = &a.vk,
                                       .base_mip_level = 2,
                                       .base_array_layer = 3,
                                       .layer_count = 1}};
   CHECK(hk_feedback_mark_raw(&cmd, &a, 0, 2, 3));
   CHECK(hk_feedback_mark_raw(&cmd, &a, 0, 2, 4));
   CHECK(hk_feedback_mark_raw(&cmd, &a, 0, 1, 3));
   CHECK(hk_feedback_mark_raw(&cmd, &b, 0, 2, 3));
   CHECK(!hk_feedback_is_raw(&cmd, &a, 0, 2, 3));
   CHECK(hk_feedback_mark_raw(&cmd, &a, 0, 2, 3));
   CHECK(!hk_feedback_is_raw(&cmd, &b, 0, 2, 3));
   CHECK(hk_feedback_mark_raw(&cmd, &a, 0, 2, 4));
   CHECK(hk_feedback_mark_raw(&cmd, &a, 0, 1, 3));
   CHECK(hk_feedback_is_raw(&cmd, &a, 0, 2, 3));
   CHECK(!hk_feedback_is_raw(&other, &a, 0, 2, 3));
   hk_feedback_invalidate_view(&cmd, &view, VK_IMAGE_ASPECT_COLOR_BIT);
   CHECK(!hk_feedback_is_raw(&cmd, &a, 0, 2, 3));
   CHECK(hk_feedback_is_raw(&cmd, &a, 0, 2, 4));
   CHECK(hk_feedback_is_raw(&cmd, &a, 0, 1, 3));
   CHECK(!hk_feedback_is_raw(&cmd, &b, 0, 2, 3));
   CHECK(hk_feedback_mark_raw(&cmd, &a, 0, 2, 3));
   hk_feedback_invalidate_range(&cmd, &a, VK_IMAGE_ASPECT_COLOR_BIT, 2, 1, 3, 1);
   CHECK(!hk_feedback_is_raw(&cmd, &a, 0, 2, 3));
   CHECK(hk_feedback_is_raw(&cmd, &a, 0, 2, 4));
   CHECK(hk_feedback_is_raw(&cmd, &a, 0, 1, 3));
   CHECK(hk_feedback_mark_raw(&cmd, &a, 0, 2, 3));
   hk_feedback_invalidate(&cmd);
   CHECK(!hk_feedback_is_raw(&cmd, &a, 0, 2, 3));

   /* D32S8 depth (plane 0) and stencil (plane 1) raw tracking are independent. */
   struct hk_image d32s8 = {.vk = {.format = VK_FORMAT_D32_SFLOAT_S8_UINT},
                            .plane_count = 2};
   CHECK(hk_feedback_mark_raw(&cmd, &d32s8, 0, 0, 0));
   CHECK(hk_feedback_mark_raw(&cmd, &d32s8, 1, 0, 0));
   hk_feedback_invalidate_range(&cmd, &d32s8, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1);
   CHECK(!hk_feedback_is_raw(&cmd, &d32s8, 0, 0, 0));
   CHECK(hk_feedback_is_raw(&cmd, &d32s8, 1, 0, 0));
   CHECK(hk_feedback_mark_raw(&cmd, &d32s8, 0, 0, 0));
   hk_feedback_invalidate_range(&cmd, &d32s8, VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1);
   CHECK(hk_feedback_is_raw(&cmd, &d32s8, 0, 0, 0));
   CHECK(!hk_feedback_is_raw(&cmd, &d32s8, 1, 0, 0));
   util_dynarray_fini(&cmd.feedback_raw);

   /* Disjoint suballocations inside a shared BO pool must not alias, while
    * overlapping ranges (including multi-plane images) must alias.
    */
   struct hk_image pool_a = {.plane_count = 1};
   struct hk_image pool_b = {.plane_count = 1};
   struct hk_image pool_overlap = {.plane_count = 2};
   pool_a.planes[0].bo = pool_b.planes[0].bo = pool_overlap.planes[1].bo =
      (void *)0x2000;
   pool_a.planes[0].offset_B = 0;
   pool_a.planes[0].layout.size_B = 65536;
   pool_b.planes[0].offset_B = 65536;
   pool_b.planes[0].layout.size_B = 65536;
   pool_overlap.planes[0].bo = (void *)0x3000;
   pool_overlap.planes[0].offset_B = 0;
   pool_overlap.planes[0].layout.size_B = 4096;
   pool_overlap.planes[1].offset_B = 32768;
   pool_overlap.planes[1].layout.size_B = 4096;
   CHECK(!hk_feedback_images_alias(&pool_a, &pool_b));
   CHECK(hk_feedback_images_alias(&pool_a, &pool_overlap));
   CHECK(!hk_feedback_images_alias(&pool_b, &pool_overlap));

   /* Discard-contents (metadata-only) decompress records a CDM-only fill_uint4
    * stream without a graphics self-blit and marks the subresource raw.
    */
   struct hk_device dev_a = {.vk = {.base = {.type = VK_OBJECT_TYPE_DEVICE}}};
   struct agx_va meta_va = {.addr = 0x40000000, .size_B = 65536};
   struct agx_bo meta_bo = {.va = &meta_va, .size = 65536};
   struct hk_image img_meta = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE, .device = &dev_a.vk},
             .image_type = VK_IMAGE_TYPE_2D,
             .format = VK_FORMAT_R8G8B8A8_UNORM,
             .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
             .extent = {64, 64, 1},
             .mip_levels = 1,
             .array_layers = 1,
             .samples = 1},
      .plane_count = 1,
   };
   img_meta.planes[0].bo = &meta_bo;
   img_meta.planes[0].addr = meta_va.addr;
   img_meta.planes[0].layout.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   img_meta.planes[0].layout.tiling = AIL_TILING_GPU;
   img_meta.planes[0].layout.size_B = 65536;
   img_meta.planes[0].layout.compressed = true;
   img_meta.planes[0].layout.levels = 1;
   img_meta.planes[0].layout.sample_count_sa = 1;
   img_meta.planes[0].layout.level_offsets_compressed_B[0] = 0;
   img_meta.planes[0].layout.compression_layer_stride_B = 256;
   img_meta.planes[0].layout.metadata_offset_B = 4096;
   img_meta.planes[0].layout.width_px = 64;
   img_meta.planes[0].layout.height_px = 64;
   img_meta.planes[0].layout.depth_px = 1;
   img_meta.planes[0].layout.tilesize_el[0] = (struct ail_tile){16, 16};
   CHECK(hk_feedback_decompress_bytes(&img_meta, 0, 0, false) == 64 * 64 * 4);
   CHECK(hk_feedback_decompress_bytes(&img_meta, 0, 0, true) == 256);

   struct hk_image_view iv_img = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE_VIEW, .device = &dev_a.vk},
             .image = &img_meta.vk,
             .format = VK_FORMAT_R8G8B8A8_UNORM,
             .base_mip_level = 0,
             .base_array_layer = 0,
             .layer_count = 1},
   };

   uint8_t *meta_pool = calloc(1, HK_CMD_BO_SIZE);
   uint8_t *usc_pool = calloc(1, HK_CMD_BO_SIZE);
   CHECK(meta_pool && usc_pool);
   dev_a.dev.shader_base = 0x10000000;
   struct hk_cmd_buffer cb_meta = {0};
   vk_object_base_init(&dev_a.vk, &cb_meta.vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   list_inithead(&cb_meta.control_streams);
   cb_meta.uploader[HK_CMD_POOL_MAIN].chunks[0].map = meta_pool;
   cb_meta.uploader[HK_CMD_POOL_MAIN].chunks[0].base = (uintptr_t)meta_pool;
   cb_meta.uploader[HK_CMD_POOL_USC].chunks[0].map = usc_pool;
   cb_meta.uploader[HK_CMD_POOL_USC].chunks[0].base = dev_a.dev.shader_base + 0x1000;
   unsigned precomp_before = precomp_dispatches;
   CHECK(hk_meta_decompress_view(&cb_meta, &iv_img, VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                 true) == HK_FEEDBACK_DECOMPRESSED);
   CHECK(precomp_dispatches == precomp_before + 1);
   CHECK(last_precomp_idx == LIBAGX_FILL_UINT4);
   CHECK(hk_feedback_is_raw(&cb_meta, &img_meta, 0, 0, 0));
   CHECK(!hk_feedback_image_prefers_raw(&img_meta, 0));
   /* Second decompress of same subresource in same CB is a cache hit and does
    * NOT bump the sticky prefer_raw counter. */
   CHECK(hk_meta_decompress_view(&cb_meta, &iv_img, VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                 true) == HK_FEEDBACK_HIT);
   CHECK(precomp_dispatches == precomp_before + 1);
   CHECK(!hk_feedback_image_prefers_raw(&img_meta, 0));

   /* Preserving decompress (discard_contents=false) in a fresh CB dispatches
    * single-pass CDM libagx_decompress with 1x 32-lane workgroup per 16x16
    * tile (zero VDM streams!), packs compressed texture + raw PBE descriptors,
    * and latches sticky feedback_prefer_raw after 2 executed decompresses.
    */
   struct hk_cmd_buffer cb_decomp = {0};
   vk_object_base_init(&dev_a.vk, &cb_decomp.vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   list_inithead(&cb_decomp.control_streams);
   cb_decomp.uploader[HK_CMD_POOL_MAIN].chunks[0].map = meta_pool;
   cb_decomp.uploader[HK_CMD_POOL_MAIN].chunks[0].base = (uintptr_t)meta_pool;
   cb_decomp.uploader[HK_CMD_POOL_USC].chunks[0].map = usc_pool;
   cb_decomp.uploader[HK_CMD_POOL_USC].chunks[0].base = dev_a.dev.shader_base + 0x2000;
   precomp_before = precomp_dispatches;
   CHECK(hk_meta_decompress_view(&cb_decomp, &iv_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                 0, false) == HK_FEEDBACK_DECOMPRESSED);
   CHECK(precomp_dispatches == precomp_before + 1);
   CHECK(last_precomp_idx == LIBAGX_DECOMPRESS);
   CHECK(last_precomp_grid.count[0] == 4 * 32 &&
         last_precomp_grid.count[1] == 4 && last_precomp_grid.count[2] == 1);
   struct libagx_decompress_args dargs;
   CHECK(last_precomp_size == sizeof(dargs));
   memcpy(&dargs, last_precomp_data, sizeof(dargs));
   CHECK(dargs.metadata == meta_va.addr + 4096);
   CHECK(dargs.tile_uncompressed ==
         ail_tile_mode_uncompressed(PIPE_FORMAT_R8G8B8A8_UNORM));
   CHECK(dargs.tex_index == 0x2000 / AGX_APPLE9_TEXTURE_TABLE_STRIDE);
   CHECK(dargs.pbe_index == dargs.tex_index + 1);
   CHECK(dargs.metadata_width_tl == 4 && dargs.metadata_height_tl == 4);
   CHECK(dargs.width_px == 64 && dargs.height_px == 64);
   CHECK(hk_feedback_image_prefers_raw(&img_meta, 0));
   /* Every control stream emitted by libagx_decompress is CDM (zero VDM!). */
   list_for_each_entry(struct hk_cs, cs, &cb_decomp.control_streams, node)
      CHECK(cs->type == HK_CS_CDM);

   /* Odd-sized nonzero mip (65x37, level 1 -> 32x18) and nonzero array layer
    * (layer 2 of 4): verifies exact minified width_px/height_px, tile grid,
    * layer+mip metadata address, and packed texture/PBE level fields.
    */
   struct hk_image img_odd = {
      .vk = {.format = VK_FORMAT_R8G8B8A8_UNORM,
             .image_type = VK_IMAGE_TYPE_2D,
             .extent = {65, 37, 1},
             .mip_levels = 3,
             .array_layers = 4,
             .samples = VK_SAMPLE_COUNT_1_BIT,
             .aspects = VK_IMAGE_ASPECT_COLOR_BIT},
      .plane_count = 1,
      .planes = {{.bo = &meta_bo,
                  .addr = meta_va.addr,
                  .layout = {.width_px = 65,
                             .height_px = 37,
                             .depth_px = 4,
                             .levels = 3,
                             .sample_count_sa = 1,
                             .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                             .tiling = AIL_TILING_GPU,
                             .compressed = true,
                             .metadata_offset_B = 0x10000,
                             .layer_stride_B = 0x4000,
                             .compression_layer_stride_B = 0x400,
                             .level_offsets_compressed_B = {0, 0x200, 0x300}}}},
   };
   struct hk_image_view iv_odd = {
      .vk = {.image = &img_odd.vk,
             .view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
             .format = VK_FORMAT_R8G8B8A8_UNORM,
             .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
             .base_mip_level = 1,
             .level_count = 1,
             .base_array_layer = 2,
             .layer_count = 1,
             .extent = {32, 18, 1}},
      .plane_count = 1,
      .planes = {{.image_plane = 0}},
   };
   struct hk_cmd_buffer cb_odd = {0};
   vk_object_base_init(&dev_a.vk, &cb_odd.vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   list_inithead(&cb_odd.control_streams);
   cb_odd.uploader[HK_CMD_POOL_MAIN].chunks[0].map = meta_pool;
   cb_odd.uploader[HK_CMD_POOL_MAIN].chunks[0].base = (uintptr_t)meta_pool;
   cb_odd.uploader[HK_CMD_POOL_USC].chunks[0].map = usc_pool;
   cb_odd.uploader[HK_CMD_POOL_USC].chunks[0].base = dev_a.dev.shader_base + 0x4000;
   precomp_before = precomp_dispatches;
   CHECK(hk_meta_decompress_view(&cb_odd, &iv_odd, VK_IMAGE_ASPECT_COLOR_BIT, 2,
                                 false) == HK_FEEDBACK_DECOMPRESSED);
   CHECK(precomp_dispatches == precomp_before + 1);
   CHECK(last_precomp_idx == LIBAGX_DECOMPRESS);
   /* 32x18 -> 2x2 tiles (16x16), so grid is (2 * 32, 2, 1). */
   CHECK(last_precomp_grid.count[0] == 2 * 32 &&
         last_precomp_grid.count[1] == 2 && last_precomp_grid.count[2] == 1);
   CHECK(last_precomp_size == sizeof(dargs));
   memcpy(&dargs, last_precomp_data, sizeof(dargs));
   CHECK(dargs.metadata == meta_va.addr + 0x10000 + 2 * 0x400 + 0x200);
   CHECK(dargs.metadata_width_tl == 2 && dargs.metadata_height_tl == 2);
   CHECK(dargs.width_px == 32 && dargs.height_px == 18);
   /* PBE descriptor sits right after texture descriptor in usc_pool; verify
    * level=1 and last_level=2 were packed into PBE bytes 21..22.
    */
   const uint8_t *pbe_desc = usc_pool + AGX_APPLE9_TEXTURE_TABLE_STRIDE;
   CHECK((pbe_desc[21] >> 4) == 1 && pbe_desc[22] == 2);

   /* Reusable / out-of-order CB safety: a third independent CB recording a
    * preserving decompress on the same prefer_raw image STILL emits its own
    * libagx_decompress (which early-exits in hardware on metadata).
    */
   struct hk_cmd_buffer cb_reuse = {0};
   vk_object_base_init(&dev_a.vk, &cb_reuse.vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   list_inithead(&cb_reuse.control_streams);
   cb_reuse.uploader[HK_CMD_POOL_MAIN].chunks[0].map = meta_pool;
   cb_reuse.uploader[HK_CMD_POOL_MAIN].chunks[0].base = (uintptr_t)meta_pool;
   cb_reuse.uploader[HK_CMD_POOL_USC].chunks[0].map = usc_pool;
   cb_reuse.uploader[HK_CMD_POOL_USC].chunks[0].base = dev_a.dev.shader_base + 0x3000;
   precomp_before = precomp_dispatches;
   CHECK(hk_meta_decompress_view(&cb_reuse, &iv_img, VK_IMAGE_ASPECT_COLOR_BIT,
                                 0, false) == HK_FEEDBACK_DECOMPRESSED);
   CHECK(precomp_dispatches == precomp_before + 1);
   CHECK(last_precomp_idx == LIBAGX_DECOMPRESS);

   /* External and sparse images opt out of sticky feedback_prefer_raw; D32S8
    * planes latch independently.
    */
   struct hk_image img_ext = img_meta;
   img_ext.feedback_decompress_count[0] = 0;
   img_ext.feedback_prefer_raw[0] = false;
   img_ext.vk.external_handle_types = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
   hk_feedback_note_decompress(&img_ext, 0);
   hk_feedback_note_decompress(&img_ext, 0);
   CHECK(!hk_feedback_image_prefers_raw(&img_ext, 0));

   struct hk_image img_sparse = img_meta;
   img_sparse.feedback_decompress_count[0] = 0;
   img_sparse.feedback_prefer_raw[0] = false;
   img_sparse.vk.create_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
   hk_feedback_note_decompress(&img_sparse, 0);
   hk_feedback_note_decompress(&img_sparse, 0);
   CHECK(!hk_feedback_image_prefers_raw(&img_sparse, 0));

   struct hk_image img_d32s8 = {
      .vk = {.format = VK_FORMAT_D32_SFLOAT_S8_UINT,
             .aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT},
      .plane_count = 2,
   };
   img_d32s8.planes[0].layout.format = PIPE_FORMAT_Z32_FLOAT;
   img_d32s8.planes[1].layout.format = PIPE_FORMAT_S8_UINT;
   CHECK(hk_feedback_plane_raw_format(&img_d32s8, 0) == PIPE_FORMAT_R32_UINT);
   CHECK(hk_feedback_plane_raw_format(&img_d32s8, 1) == PIPE_FORMAT_R8_UINT);
   hk_feedback_note_decompress(&img_d32s8, 1);
   hk_feedback_note_decompress(&img_d32s8, 1);
   CHECK(!hk_feedback_image_prefers_raw(&img_d32s8, 0));
   CHECK(hk_feedback_image_prefers_raw(&img_d32s8, 1));

   /* Non-writing draw on a STORE_OP_NONE attachment with feedback_loops set
    * must NOT split, decompress, or promote store_none_color_mask.
    */
   struct hk_cmd_buffer cb_ro = {0};
   vk_object_base_init(&dev_a.vk, &cb_ro.vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   list_inithead(&cb_ro.control_streams);
   cb_ro.rendering = true;
   cb_ro.state.gfx.render.color_att_count = 1;
   cb_ro.state.gfx.render.color_att[0] = (struct hk_attachment){
      .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
      .iview = &iv_img,
      .image_layout = VK_IMAGE_LAYOUT_GENERAL,
      .load_op = VK_ATTACHMENT_LOAD_OP_NONE,
      .store_op = VK_ATTACHMENT_STORE_OP_NONE,
   };
   cb_ro.state.gfx.render.no_store_color_mask = 1;
   cb_ro.state.gfx.render.store_none_color_mask = 1;
   cb_ro.vk.dynamic_graphics_state.feedback_loops = VK_IMAGE_ASPECT_COLOR_BIT;
   cb_ro.vk.dynamic_graphics_state.cb.color_write_enables = 1;
   cb_ro.vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0;
   CHECK(hk_feedback_prepare_draw(&cb_ro));
   CHECK(cb_ro.state.gfx.render.store_none_color_mask == 1);
   CHECK(cb_ro.state.gfx.render.no_store_color_mask == 1);

   /* Secondary command buffers inherit a render-pass subpass via
    * VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT and record exclusively
    * into vk.cmd_queue. Beginning/ending a secondary CB with a compressed
    * feedback-loop attachment must NOT invoke hk_CmdBeginRendering(), enqueue
    * meta self-blit commands, or emit control streams.
    */
   struct vk_render_pass_attachment sec_rp_att = {
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
   };
   struct vk_subpass_attachment sec_sp_att = {
      .attachment = 0,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .layout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
   };
   struct vk_subpass sec_sp = {
      .color_count = 1,
      .color_attachments = &sec_sp_att,
      .view_mask = 1,
   };
   struct vk_render_pass sec_rp = {
      .view_mask = 1,
      .attachment_count = 1,
      .attachments = &sec_rp_att,
      .subpass_count = 1,
      .subpasses = &sec_sp,
   };
   vk_object_base_init(&dev_a.vk, &sec_rp.base, VK_OBJECT_TYPE_RENDER_PASS);
   struct {
      struct vk_framebuffer fb;
      VkImageView att[1];
   } sec_fb_wrap = {
      .fb = {
         .width = 64,
         .height = 64,
         .layers = 1,
         .attachment_count = 1,
      },
      .att = { hk_image_view_to_handle(&iv_img) },
   };
   vk_object_base_init(&dev_a.vk, &sec_fb_wrap.fb.base,
                       VK_OBJECT_TYPE_FRAMEBUFFER);
   const VkCommandBufferInheritanceInfo sec_inh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .renderPass = vk_render_pass_to_handle(&sec_rp),
      .subpass = 0,
      .framebuffer = vk_framebuffer_to_handle(&sec_fb_wrap.fb),
   };
   const VkCommandBufferBeginInfo sec_begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
      .pInheritanceInfo = &sec_inh,
   };
   char sec_gcbiar[VK_GCBIARR_DATA_SIZE(HK_MAX_RTS)];
   const VkRenderingInfo *sec_resume =
      vk_get_command_buffer_inheritance_as_rendering_resume(
         VK_COMMAND_BUFFER_LEVEL_SECONDARY, &sec_begin, sec_gcbiar);
   CHECK(sec_resume && sec_resume->colorAttachmentCount == 1);
   CHECK(sec_resume->pColorAttachments[0].imageLayout ==
         VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT);

   struct hk_cmd_buffer cb_sec = {0};
   vk_object_base_init(&dev_a.vk, &cb_sec.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   cb_sec.vk.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   cb_sec.vk.state = MESA_VK_COMMAND_BUFFER_STATE_INITIAL;
   list_inithead(&cb_sec.vk.cmd_queue.cmds);
   list_inithead(&cb_sec.control_streams);
   unsigned precomp_before_sec = precomp_dispatches;
   CHECK(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(&cb_sec), &sec_begin) ==
         VK_SUCCESS);
   CHECK(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&cb_sec)) == VK_SUCCESS);
   CHECK(list_is_empty(&cb_sec.vk.cmd_queue.cmds));
   CHECK(list_is_empty(&cb_sec.control_streams));
   CHECK(cb_sec.feedback_raw.size == 0);
   CHECK(!cb_sec.rendering);
   CHECK(precomp_dispatches == precomp_before_sec);

   struct hk_cmd_buffer *cleanup_cbs[] = {&cb_meta, &cb_decomp, &cb_odd, &cb_reuse};
   for (unsigned i = 0; i < ARRAY_SIZE(cleanup_cbs); ++i) {
      list_for_each_entry_safe(struct hk_cs, cs, &cleanup_cbs[i]->control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      util_dynarray_fini(&cleanup_cbs[i]->feedback_raw);
      util_dynarray_fini(&cleanup_cbs[i]->sync_events);
      util_dynarray_fini(&cleanup_cbs[i]->sync_remap);
      util_dynarray_fini(&cleanup_cbs[i]->sync_first_event);
   }
   free(usc_pool);
   free(meta_pool);
   puts("Integer compression classes and per-CB feedback tracking: PASS");
   return 0;
}
