/* SPDX-License-Identifier: MIT
 * Exercise actual render/view ownership with host-backed command BOs. */
#include "../hk_cmd_apple9.c"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#define CHECK(c)                                                               \
   do {                                                                        \
      if (!(c)) {                                                              \
         fprintf(stderr, "%u: %s\n", __LINE__, #c);                            \
         abort();                                                              \
      }                                                                        \
   } while (0)

static struct agx_bo *bos[128];
static unsigned allocations, live_bos, view_cases;
static bool fail_alloc;
static bool fail_compile_oom;
#ifndef main
bool __real_agx_compile_apple9_fragment_mrt(
   nir_shader *, const struct agx_apple9_varying_layout *,
   const struct agx_apple9_blend *, unsigned, struct agx_shader_part *,
   const char **);
bool __wrap_agx_compile_apple9_fragment_mrt(
   nir_shader *, const struct agx_apple9_varying_layout *,
   const struct agx_apple9_blend *, unsigned, struct agx_shader_part *,
   const char **);
bool
__wrap_agx_compile_apple9_fragment_mrt(
   nir_shader *nir, const struct agx_apple9_varying_layout *varyings,
   const struct agx_apple9_blend *blend, unsigned count,
   struct agx_shader_part *out, const char **reason)
{
   if (fail_compile_oom) {
      if (reason)
         *reason = "out of memory emitting Apple9 machine code";
      return false;
   }
   return __real_agx_compile_apple9_fragment_mrt(nir, varyings, blend, count,
                                                 out, reason);
}
#endif
VkResult __wrap___vk_errorf(const void *, VkResult, const char *, int,
                            const char *, ...);
VkResult
__wrap___vk_errorf(const void *obj, VkResult error, const char *file, int line,
                   const char *format, ...)
{
   CHECK(fail_alloc || fail_compile_oom);
   return error;
}
struct agx_bo *__wrap_agx_bo_create(struct agx_device *, size_t, unsigned,
                                    enum agx_bo_flags, const char *);
void __wrap_agx_bo_unreference(struct agx_device *, struct agx_bo *);
void __wrap_agx_bo_cache_evict_all(struct agx_device *);
struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned alignment,
                     enum agx_bo_flags flags, const char *label)
{
   if (fail_alloc)
      return NULL;
   CHECK(allocations + 1 < ARRAY_SIZE(bos));
   struct agx_bo *bo = calloc(1, sizeof(*bo));
   CHECK(bo);
   bo->va = calloc(1, sizeof(*bo->va));
   bo->_map = calloc(1, size);
   CHECK(bo->va && bo->_map);
   bo->dev = dev;
   bo->size = size;
   bo->refcnt = 1;
   bo->va->addr = (++allocations) * (uint64_t)HK_CMD_BO_SIZE;
   bos[allocations] = bo;
   ++live_bos;
   return bo;
}
void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   if (!bo)
      return;
   CHECK(bo->refcnt > 0);
   if (--bo->refcnt)
      return;
   bos[bo->va->addr / HK_CMD_BO_SIZE] = NULL;
   free(bo->_map);
   free(bo->va);
   free(bo);
   --live_bos;
}
void
__wrap_agx_bo_cache_evict_all(struct agx_device *dev)
{
}
static void *
mapped(uint64_t gpu)
{
   for (unsigned i = 1; i <= allocations; ++i)
      if (bos[i] && gpu >= bos[i]->va->addr &&
          gpu < bos[i]->va->addr + bos[i]->size)
         return (uint8_t *)bos[i]->_map + gpu - bos[i]->va->addr;
   CHECK(false);
   return NULL;
}

static void
check_view(struct hk_device *dev, VkFormat format, unsigned samples,
           unsigned level, unsigned layers, bool linear, bool compressed)
{
   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {127, 65, 1},
      .mipLevels = samples > 1 || linear ? 1 : 4,
      .arrayLayers = layers + 1,
      .samples = samples,
      .tiling = linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               ((linear && layers > 1) ? 0 : VK_IMAGE_USAGE_SAMPLED_BIT),
   };
   struct hk_image image = {0};
   vk_image_init(&dev->vk, &image.vk, &ci);
   image.plane_count = 1;
   image.planes[0].addr = UINT64_C(0x2000000000);
   struct ail_layout *layout = &image.planes[0].layout;
   *layout = (struct ail_layout){
      .width_px = ci.extent.width,
      .height_px = ci.extent.height,
      .depth_px = ci.arrayLayers,
      .levels = ci.mipLevels,
      .sample_count_sa = samples,
      .format = vk_format_to_pipe_format(format),
      .tiling = linear ? AIL_TILING_LINEAR : AIL_TILING_GPU,
      .renderable = true,
      .compressed = compressed,
   };
   ail_make_miptree(layout);
   VkImageViewCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = hk_image_to_handle(&image),
      .viewType =
         layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, 1, layers},
   };
   VkImageView handle;
   CHECK(hk_CreateImageView(hk_device_to_handle(dev), &vi, NULL, &handle) ==
         VK_SUCCESS);
   struct hk_image_view *view = hk_image_view_from_handle(handle);
   for (unsigned layered = 0; layered < 2; ++layered) {
      const struct hk_apple9_render_view *owned = &view->apple9_render[layered];
      CHECK(owned->dimensions[0] == u_minify(image.vk.extent.width, level));
      CHECK(owned->dimensions[1] == u_minify(image.vk.extent.height, level));
      CHECK(owned->dimensions[2] == layers);
      CHECK(owned->dimensions[3] == 1);
      CHECK(owned->array == (layered != 0 && layers > 1));
      CHECK(owned->texture_valid == !(linear && layers > 1));
      uint8_t expected[AGX_APPLE9_TEXTURE_TABLE_STRIDE] = {0};
      bool valid = hk_apple9_image_view_eot(view, layered, false, expected);
      CHECK(owned->store_valid == valid);
      if (valid)
         CHECK(!memcmp(owned->store, expected, sizeof(expected)));
   }
   hk_DestroyImageView(hk_device_to_handle(dev), handle, NULL);
   vk_image_finish(&image.vk);
   ++view_cases;
}

static void
init_test_image_view(struct hk_device *dev, struct hk_image *image,
                     VkImageView *handle_out, VkFormat format,
                     unsigned samples, unsigned width, unsigned height,
                     unsigned layers, bool compressed, uint64_t base_addr)
{
   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {width, height, 1},
      .mipLevels = 1,
      .arrayLayers = layers,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   memset(image, 0, sizeof(*image));
   vk_image_init(&dev->vk, &image->vk, &ci);
   image->plane_count = 1;
   image->planes[0].addr = base_addr;
   struct ail_layout *layout = &image->planes[0].layout;
   *layout = (struct ail_layout){
      .width_px = width,
      .height_px = height,
      .depth_px = layers,
      .levels = 1,
      .sample_count_sa = samples,
      .format = vk_format_to_pipe_format(format),
      .tiling = AIL_TILING_GPU,
      .renderable = true,
      .compressed = compressed,
   };
   ail_make_miptree(layout);
   VkImageViewCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = hk_image_to_handle(image),
      .viewType =
         layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers},
   };
   CHECK(hk_CreateImageView(hk_device_to_handle(dev), &vi, NULL, handle_out) ==
         VK_SUCCESS);
}

static void
check_hw_eot_resolve(struct hk_device *dev, struct hk_cmd_buffer *cmd)
{
   VkDevice device = hk_device_to_handle(dev);
   struct hk_image ms_srgb, r_srgb, ms_f32, r_f32;
   VkImageView ms_srgb_h, r_srgb_h, ms_f32_h, r_f32_h;
   const uint64_t addr_ms_srgb = UINT64_C(0x2000000000);
   const uint64_t addr_r_srgb  = UINT64_C(0x2010000000);
   const uint64_t addr_ms_f32  = UINT64_C(0x2020000000);
   const uint64_t addr_r_f32   = UINT64_C(0x2030000000);
   init_test_image_view(dev, &ms_srgb, &ms_srgb_h, VK_FORMAT_R8G8B8A8_SRGB, 4,
                        128, 64, 1, false, addr_ms_srgb);
   init_test_image_view(dev, &r_srgb, &r_srgb_h, VK_FORMAT_R8G8B8A8_SRGB, 1,
                        128, 64, 1, true, addr_r_srgb);
   init_test_image_view(dev, &ms_f32, &ms_f32_h, VK_FORMAT_R32_SFLOAT, 4,
                        128, 64, 1, false, addr_ms_f32);
   init_test_image_view(dev, &r_f32, &r_f32_h, VK_FORMAT_R32_SFLOAT, 1,
                        128, 64, 1, false, addr_r_f32);

   struct hk_rendering_state *render = &cmd->state.gfx.render;
   VkRenderingAttachmentInfo att[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ms_srgb_h,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
         .resolveImageView = r_srgb_h,
         .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ms_f32_h,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
         .resolveImageView = r_f32_h,
         .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      },
   };
   VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {128, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 2,
      .pColorAttachments = att,
   };

   memset(render, 0, sizeof(*render));
   render->color_att_count = 2;
   render->color_att[0].iview = hk_image_view_from_handle(ms_srgb_h);
   render->color_att[0].resolve_iview = hk_image_view_from_handle(r_srgb_h);
   render->color_att[1].iview = hk_image_view_from_handle(ms_f32_h);
   render->color_att[1].resolve_iview = hk_image_view_from_handle(r_f32_h);
   render->tilebuffer.nr_samples = 4;
   render->cr.width = 128;
   render->cr.height = 64;
   render->cr.layers = 1;

   /* Incomplete render area must fall back to meta. */
   hk_apple9_prepare_hw_resolve(cmd, &info, true);
   CHECK(render->hw_resolve_mask == 0);

   /* RT0 (SRGB AVERAGE) qualifies; RT1 (F32 AVERAGE) falls back to meta. */
   hk_apple9_prepare_hw_resolve(cmd, &info, false);
   CHECK(render->hw_resolve_mask == 0x1);
   CHECK(render->hw_resolve_sample0_mask == 0x0);

   /* RT1 (F32 SAMPLE_ZERO) qualifies with sample0 bit set; MIN/MAX fall back. */
   att[1].resolveMode = VK_RESOLVE_MODE_MIN_BIT;
   render->hw_resolve_mask = render->hw_resolve_sample0_mask = 0;
   hk_apple9_prepare_hw_resolve(cmd, &info, false);
   CHECK(render->hw_resolve_mask == 0x1);

   att[1].resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   render->hw_resolve_mask = render->hw_resolve_sample0_mask = 0;
   hk_apple9_prepare_hw_resolve(cmd, &info, false);
   CHECK(render->hw_resolve_mask == 0x3);
   CHECK(render->hw_resolve_sample0_mask == 0x2);

   /* Verify EOT PBE bit 125 (AGX_APPLE9_PBE_ADDR_SRGB) for sRGB AVERAGE,
    * SKIP_TRANSFER_FUNCTION_BIT_KHR, and sRGB SAMPLE_ZERO, plus exact target
    * addresses in dual-export slot packing (slot 0 = RT0 MSAA, slot 1 = RT0 1x,
    * slot 2 = RT1 1x). */
   const uint64_t addr_mask = BITFIELD64_MASK(44);
   CHECK(hk_apple9_render_inputs(cmd, &info));
   for (unsigned mode = 0; mode < 3; ++mode) {
      render->color_att[0].flags =
         mode == 1 ? VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR
                   : 0;
      render->hw_resolve_sample0_mask = (mode == 2 ? 0x1 : 0x0) | 0x2;
      struct hk_upload_chunk *chunk = &cmd->uploader[HK_CMD_POOL_MAIN].chunks[0];
      uint32_t before = chunk->offset;
      struct hk_bg_eot eot = hk_apple9_build_bg_eot(cmd, &info, true, false, false);
      CHECK(eot.usc != 0);
      uint8_t *table = (uint8_t *)chunk->map + ALIGN_POT(before, 64);
      uint64_t addr0 = 0, addr1 = 0, addr2 = 0;
      memcpy(&addr0, table + 0 * AGX_APPLE9_TEXTURE_TABLE_STRIDE + 8, 8);
      memcpy(&addr1, table + 1 * AGX_APPLE9_TEXTURE_TABLE_STRIDE + 8, 8);
      memcpy(&addr2, table + 2 * AGX_APPLE9_TEXTURE_TABLE_STRIDE + 8, 8);
      CHECK((addr0 & addr_mask) == (addr_ms_srgb >> 4));
      CHECK((addr1 & addr_mask) == (addr_r_srgb >> 4));
      CHECK((addr2 & addr_mask) == (addr_r_f32 >> 4));
      CHECK((addr0 & AGX_APPLE9_PBE_ADDR_SRGB) == 0);
      CHECK(((addr1 & AGX_APPLE9_PBE_ADDR_SRGB) != 0) == (mode == 0));
      CHECK((addr2 & AGX_APPLE9_PBE_ADDR_SRGB) == 0);
   }
   /* EOT ignores clear_mask: LOAD_OP_CLEAR and LOAD_OP_LOAD must reuse the
    * same cached EOT helper rather than compiling duplicate BOs. */
   {
      VkAttachmentLoadOp orig_load = att[0].loadOp;
      att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      struct hk_bg_eot eot_clear =
         hk_apple9_build_bg_eot(cmd, &info, true, false, false);
      CHECK(eot_clear.usc != 0);
      unsigned cached_after_clear = dev->apple9_tile_helpers.ht->entries;
      att[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      struct hk_bg_eot eot_load =
         hk_apple9_build_bg_eot(cmd, &info, true, false, false);
      CHECK(eot_load.usc != 0);
      CHECK(dev->apple9_tile_helpers.ht->entries == cached_after_clear);
      att[0].loadOp = orig_load;
   }

   /* Verify 8-RT dual-export packs all 16 PBE descriptors (slots 0..7 = MSAA,
    * slots 8..15 = 1x resolves) to their distinct image addresses. */
   struct hk_image ms8[8], r8[8];
   VkImageView ms8_h[8], r8_h[8];
   VkRenderingAttachmentInfo att8[8] = {0};
   memset(render, 0, sizeof(*render));
   render->color_att_count = 8;
   render->tilebuffer.nr_samples = 4;
   render->cr.width = 64;
   render->cr.height = 64;
   render->cr.layers = 1;
   for (unsigned rt = 0; rt < 8; ++rt) {
      VkFormat fmt = (rt & 1) ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R8G8B8A8_SRGB;
      init_test_image_view(dev, &ms8[rt], &ms8_h[rt], fmt, 4, 64, 64, 1, false,
                           UINT64_C(0x2100000000) + rt * UINT64_C(0x10000000));
      init_test_image_view(dev, &r8[rt], &r8_h[rt], fmt, 1, 64, 64, 1, false,
                           UINT64_C(0x2200000000) + rt * UINT64_C(0x10000000));
      render->color_att[rt].iview = hk_image_view_from_handle(ms8_h[rt]);
      render->color_att[rt].resolve_iview = hk_image_view_from_handle(r8_h[rt]);
      att8[rt] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ms8_h[rt],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .resolveMode = (rt == 6) ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                                  : VK_RESOLVE_MODE_AVERAGE_BIT,
         .resolveImageView = r8_h[rt],
         .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   VkRenderingInfo info8 = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 8,
      .pColorAttachments = att8,
   };
   hk_apple9_prepare_hw_resolve(cmd, &info8, false);
   CHECK(render->hw_resolve_mask == 0xff);
   CHECK(render->hw_resolve_sample0_mask == BITFIELD_BIT(6));
   CHECK(hk_apple9_render_inputs(cmd, &info8));
   struct hk_upload_chunk *chunk = &cmd->uploader[HK_CMD_POOL_MAIN].chunks[0];
   uint32_t before = chunk->offset;
   struct hk_bg_eot eot8 = hk_apple9_build_bg_eot(cmd, &info8, true, false, false);
   CHECK(eot8.usc != 0);
   uint8_t *table8 = (uint8_t *)chunk->map + ALIGN_POT(before, 64);
   for (unsigned rt = 0; rt < 8; ++rt) {
      uint64_t ms_addr = 0, r_addr = 0;
      memcpy(&ms_addr, table8 + rt * AGX_APPLE9_TEXTURE_TABLE_STRIDE + 8, 8);
      memcpy(&r_addr, table8 + (8 + rt) * AGX_APPLE9_TEXTURE_TABLE_STRIDE + 8, 8);
      CHECK((ms_addr & addr_mask) ==
            ((UINT64_C(0x2100000000) + rt * UINT64_C(0x10000000)) >> 4));
      CHECK((r_addr & addr_mask) ==
            ((UINT64_C(0x2200000000) + rt * UINT64_C(0x10000000)) >> 4));
      CHECK((ms_addr & AGX_APPLE9_PBE_ADDR_SRGB) == 0);
      bool expect_srgb = ((rt & 1) == 0) && rt != 6;
      CHECK(((r_addr & AGX_APPLE9_PBE_ADDR_SRGB) != 0) == expect_srgb);
   }

   /* Cold-cache tile helper BO allocation OOM must record DEVICE_MEMORY OOM,
    * and compiler host OOM must record HOST_MEMORY OOM (not FEATURE_NOT_PRESENT). */
   att8[0].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   fail_alloc = true;
   struct hk_bg_eot oom_eot =
      hk_apple9_build_bg_eot(cmd, &info8, true, false, false);
   fail_alloc = false;
   CHECK(oom_eot.usc == 0);
   CHECK(cmd->vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   cmd->vk.record_result = VK_SUCCESS;

   fail_compile_oom = true;
   oom_eot = hk_apple9_build_bg_eot(cmd, &info8, true, false, false);
   fail_compile_oom = false;
   CHECK(oom_eot.usc == 0);
   CHECK(cmd->vk.record_result == VK_ERROR_OUT_OF_HOST_MEMORY);
   cmd->vk.record_result = VK_SUCCESS;

   /* Command-level layered compressed sRGB HW EOT resolve with nonzero
    * baseArrayLayer: verify layer fields, compression metadata offset, and
    * PBE bit 125 together via both hk_apple9_build_bg_eot and
    * hk_CmdBeginRendering/hk_CmdEndRendering2KHR (including 0-draw VDM,
    * process_empty_tiles, layer count, and dst sync_id write tracking). */
   {
      struct hk_image ms_lay, r_lay;
      VkImageView ms_lay_h, r_lay_h;
      const uint64_t addr_ms_lay = UINT64_C(0x2300000000);
      const uint64_t addr_r_lay = UINT64_C(0x2310000000);
      const unsigned total_layers = 6;
      const unsigned base_layer = 2;
      const unsigned resolve_layers = 3;
      const VkImageCreateInfo ms_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_SRGB,
         .extent = {128, 64, 1},
         .mipLevels = 1,
         .arrayLayers = total_layers,
         .samples = 4,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      };
      const VkImageCreateInfo r_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_SRGB,
         .extent = {128, 64, 1},
         .mipLevels = 1,
         .arrayLayers = total_layers,
         .samples = 1,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      memset(&ms_lay, 0, sizeof(ms_lay));
      memset(&r_lay, 0, sizeof(r_lay));
      vk_image_init(&dev->vk, &ms_lay.vk, &ms_ci);
      vk_image_init(&dev->vk, &r_lay.vk, &r_ci);
      ms_lay.plane_count = r_lay.plane_count = 1;
      ms_lay.planes[0].addr = addr_ms_lay;
      r_lay.planes[0].addr = addr_r_lay;
      ms_lay.sync_id = 301;
      r_lay.sync_id = 303;
      ms_lay.planes[0].layout = (struct ail_layout){
         .width_px = 128, .height_px = 64, .depth_px = total_layers,
         .levels = 1, .sample_count_sa = 4,
         .format = PIPE_FORMAT_R8G8B8A8_SRGB,
         .tiling = AIL_TILING_GPU, .renderable = true, .compressed = true,
      };
      r_lay.planes[0].layout = (struct ail_layout){
         .width_px = 128, .height_px = 64, .depth_px = total_layers,
         .levels = 1, .sample_count_sa = 1,
         .format = PIPE_FORMAT_R8G8B8A8_SRGB,
         .tiling = AIL_TILING_GPU, .renderable = true, .compressed = true,
      };
      ail_make_miptree(&ms_lay.planes[0].layout);
      ail_make_miptree(&r_lay.planes[0].layout);
      const VkImageViewCreateInfo ms_vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = hk_image_to_handle(&ms_lay),
         .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
         .format = VK_FORMAT_R8G8B8A8_SRGB,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, base_layer,
                              resolve_layers},
      };
      const VkImageViewCreateInfo r_vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = hk_image_to_handle(&r_lay),
         .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
         .format = VK_FORMAT_R8G8B8A8_SRGB,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, base_layer,
                              resolve_layers},
      };
      CHECK(hk_CreateImageView(device, &ms_vi, NULL, &ms_lay_h) == VK_SUCCESS);
      CHECK(hk_CreateImageView(device, &r_vi, NULL, &r_lay_h) == VK_SUCCESS);

      VkRenderingAttachmentInfo lay_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ms_lay_h,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
         .resolveImageView = r_lay_h,
         .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      };
      VkRenderingInfo lay_info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {128, 64}},
         .layerCount = resolve_layers,
         .colorAttachmentCount = 1,
         .pColorAttachments = &lay_att,
      };
      memset(render, 0, sizeof(*render));
      render->color_att_count = 1;
      render->color_att[0].iview = hk_image_view_from_handle(ms_lay_h);
      render->color_att[0].resolve_iview = hk_image_view_from_handle(r_lay_h);
      render->tilebuffer.nr_samples = 4;
      render->cr.width = 128;
      render->cr.height = 64;
      render->cr.layers = resolve_layers;
      hk_apple9_prepare_hw_resolve(cmd, &lay_info, false);
      CHECK(render->hw_resolve_mask == 0x1);
      CHECK(render->hw_resolve_sample0_mask == 0x0);
      CHECK(hk_apple9_render_inputs(cmd, &lay_info));

      struct hk_upload_chunk *lchunk = &cmd->uploader[HK_CMD_POOL_MAIN].chunks[0];
      uint32_t lbefore = lchunk->offset;
      struct hk_bg_eot lay_eot =
         hk_apple9_build_bg_eot(cmd, &lay_info, true, false, false);
      CHECK(lay_eot.usc != 0);
      uint8_t *ltable = (uint8_t *)lchunk->map + ALIGN_POT(lbefore, 64);
      uint32_t hdr[2] = {0};
      uint64_t pbe_addr = 0, pbe_meta = 0;
      memcpy(hdr, ltable, sizeof(hdr));
      memcpy(&pbe_addr, ltable + 8, sizeof(pbe_addr));
      memcpy(&pbe_meta, ltable + 16, sizeof(pbe_meta));
      const struct ail_layout *rl = &r_lay.planes[0].layout;
      uint64_t exp_base = addr_r_lay + ail_get_layer_level_B(rl, base_layer, 0);
      uint64_t exp_meta = addr_r_lay + rl->metadata_offset_B +
                          base_layer * rl->compression_layer_stride_B;
      CHECK((hdr[0] & 0xfu) == AGX_TEXTURE_DIMENSION_2D_ARRAY);
      CHECK((hdr[1] & (1u << 27)) != 0);
      CHECK((pbe_addr & addr_mask) == (exp_base >> 4));
      CHECK(((pbe_addr >> 44) & 0xffffu) == (resolve_layers - 1));
      CHECK(((pbe_addr >> 60) & 1u) == (rl->page_aligned_layers ? 1u : 0u));
      CHECK((pbe_addr & AGX_APPLE9_PBE_ADDR_SRGB) != 0);
      CHECK((pbe_addr & (UINT64_C(1) << 63)) != 0);
      CHECK((pbe_meta & addr_mask) == (exp_meta >> 4));

      /* Command-level dynamic rendering with layered compressed sRGB HW EOT
       * resolve: verify 0-draw VDM stream, process_empty_tiles, layer count,
       * and dst sync_id write tracking. */
      VkCommandBuffer cb_h = hk_cmd_buffer_to_handle(cmd);
      cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
      CHECK(hk_ResetCommandBuffer(cb_h, 0) == VK_SUCCESS);
      cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      hk_CmdBeginRendering(cb_h, &lay_info);
      uint32_t expected_main_eot = cmd->state.gfx.render.cr.eot.main.usc;
      uint32_t partial_eot = cmd->state.gfx.render.cr.eot.partial.usc;
      CHECK(expected_main_eot != 0 && expected_main_eot != partial_eot);
      hk_CmdEndRendering2KHR(cb_h, NULL);
      CHECK(cmd->vk.record_result == VK_SUCCESS);
      CHECK(!list_is_empty(&cmd->control_streams));
      struct hk_cs *res_cs =
         list_last_entry(&cmd->control_streams, struct hk_cs, node);
      CHECK(res_cs->type == HK_CS_VDM);
      CHECK(res_cs->stats.cmds == 0);
      CHECK(res_cs->cr.eot.main.usc == expected_main_eot);
      CHECK(res_cs->cr.process_empty_tiles);
      CHECK(res_cs->cr.layers == resolve_layers);
      CHECK(res_cs->image_store);
      bool saw_dst_sync = false;
      for (unsigned i = 0; i < res_cs->written_image_count; ++i) {
         if ((res_cs->written_image_ids[i] & ~HK_IMAGE_SYNC_ALIAS_FLAG) ==
             r_lay.sync_id)
            saw_dst_sync = true;
      }
      CHECK(saw_dst_sync);
      cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
      CHECK(hk_ResetCommandBuffer(cb_h, VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) ==
            VK_SUCCESS);

      hk_DestroyImageView(device, ms_lay_h, NULL);
      hk_DestroyImageView(device, r_lay_h, NULL);
      vk_image_finish(&ms_lay.vk);
      vk_image_finish(&r_lay.vk);
   }

   for (unsigned rt = 0; rt < 8; ++rt) {
      hk_DestroyImageView(device, ms8_h[rt], NULL);
      hk_DestroyImageView(device, r8_h[rt], NULL);
      vk_image_finish(&ms8[rt].vk);
      vk_image_finish(&r8[rt].vk);
   }
   hk_DestroyImageView(device, ms_srgb_h, NULL);
   hk_DestroyImageView(device, r_srgb_h, NULL);
   hk_DestroyImageView(device, ms_f32_h, NULL);
   hk_DestroyImageView(device, r_f32_h, NULL);
   vk_image_finish(&ms_srgb.vk);
   vk_image_finish(&r_srgb.vk);
   vk_image_finish(&ms_f32.vk);
   vk_image_finish(&r_f32.vk);
}

int
main(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   CHECK(dev && pdev);
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.physical = &pdev->vk;
   dev->vk.command_buffer_ops = &hk_cmd_buffer_ops;
   dev->vk.dispatch_table.AllocateCommandBuffers =
      vk_common_AllocateCommandBuffers;
   dev->vk.dispatch_table.ResetCommandBuffer = hk_ResetCommandBuffer;
   dev->vk.dispatch_table.CreateImageView = hk_CreateImageView;
   dev->vk.dispatch_table.DestroyImageView = hk_DestroyImageView;
   dev->dev.chip = AGX_CHIP_G16G;
   simple_mtx_init(&dev->usc_heap_lock, mtx_plain);
   simple_mtx_init(&dev->apple9_tile_helpers.lock, mtx_plain);
   simple_mtx_init(&dev->dev.apple9_entry_lock, mtx_plain);
   list_inithead(&dev->dev.apple9_entry_lru);
   util_vma_heap_init(&dev->dev.apple9_entry_heap, AGX_APPLE9_ENTRY_HEADER_SIZE,
                      AGX_APPLE9_ENTRY_CHUNK_SIZE - AGX_APPLE9_ENTRY_HEADER_SIZE);
   dev->dev.apple9_entry_heap.alloc_high = false;
   struct agx_bo entry_chunk = {.size = AGX_APPLE9_ENTRY_CHUNK_SIZE,
                                ._map = calloc(1, 65536)};
   CHECK(entry_chunk._map);
   dev->dev.apple9_entry_chunks[0] = &entry_chunk;
   hk_device_init_usc_heap(dev);
   const VkFormat formats[] = {
      VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_R32G32B32A32_UINT};
   for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
      for (unsigned layers = 1; layers <= 3; layers += 2) {
         for (unsigned samples = 1; samples <= 4; samples *= 2) {
            unsigned levels = samples == 1 ? 4 : 1;
            for (unsigned l = 0; l < levels; ++l)
               check_view(dev, formats[f], samples, l, layers, false, false);
         }
         check_view(dev, formats[f], 1, 0, layers, true, false);
      }
   }
   for (unsigned samples = 1; samples <= 4; samples *= 2)
      check_view(dev, VK_FORMAT_R8G8B8A8_UNORM, samples, 0, 3, false, true);

   VkDevice device = hk_device_to_handle(dev);
   const VkCommandPoolCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   VkCommandPool pool;
   CHECK(hk_CreateCommandPool(device, &ci, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cb;
   const VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .commandBufferCount = 1,
   };
   CHECK(vk_common_AllocateCommandBuffers(device, &ai, &cb) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_image_view view = {0};
   uint32_t dimensions[4] = {127, 65, 3, 1};
   memcpy(view.apple9_render[1].dimensions, dimensions, sizeof(dimensions));
   VkRenderingAttachmentInfo att[3] = {0};
   att[0].clearValue.color = (VkClearColorValue){.uint32 = {1, 2, 3, 4}};
   att[2].clearValue.color = (VkClearColorValue){.uint32 = {5, 6, 7, 8}};
   VkRenderingInfo info = {.colorAttachmentCount = 3, .pColorAttachments = att};
   render->color_att_count = 3;
   render->color_att[0].iview = render->color_att[2].iview = &view;
   render->tilebuffer.nr_samples = 4;
   render->cr.layers = 3;
   CHECK(hk_apple9_render_inputs(cmd, &info));
   uint64_t params = render->apple9_arguments, sysvals = render->apple9_sysvals;
   uint32_t *values = mapped(params);
   CHECK(!memcmp(values + 16, &att[0].clearValue.color, 16));
   CHECK(!memcmp(values + 24, &att[2].clearValue.color, 16));
   CHECK(values[20] == 0);
   uint8_t *metadata = mapped(sysvals);
   for (unsigned rt = 0; rt < 3; ++rt) {
      uint32_t expected[5] = {127, 65, 3, 1, 4};
      if (rt == 1)
         memset(expected, 0, sizeof(expected));
      CHECK(!memcmp(metadata + AGX_APPLE9_TEXTURE_INFO_OFFSET +
                       rt * AGX_APPLE9_TEXTURE_INFO_STRIDE,
                    expected, sizeof(expected)));
   }
   struct hk_upload_chunk saved[HK_UPLOAD_CHUNKS];
   memcpy(saved, cmd->uploader[HK_CMD_POOL_MAIN].chunks, sizeof(saved));
   for (unsigned i = 0; i < 12; ++i) {
      CHECK(hk_apple9_render_inputs(cmd, &info));
      CHECK(render->apple9_arguments == params &&
            render->apple9_sysvals == sysvals);
      CHECK(
         !memcmp(saved, cmd->uploader[HK_CMD_POOL_MAIN].chunks, sizeof(saved)));
   }
   /* A later render with identical inputs shares both immutable uploads. */
   render->apple9_arguments = render->apple9_sysvals = 0;
   CHECK(hk_apple9_render_inputs(cmd, &info));
   CHECK(render->apple9_arguments == params && render->apple9_sysvals == sysvals);
   CHECK(!memcmp(saved, cmd->uploader[HK_CMD_POOL_MAIN].chunks, sizeof(saved)));
   /* A clear-value change only replaces the arguments. */
   render->apple9_arguments = render->apple9_sysvals = 0;
   att[0].clearValue.color.uint32[0] = 99;
   CHECK(hk_apple9_render_inputs(cmd, &info));
   CHECK(render->apple9_arguments != params &&
         render->apple9_sysvals == sysvals);
   CHECK(((uint32_t *)mapped(params))[16] == 1);
   CHECK(((uint32_t *)mapped(render->apple9_arguments))[16] == 99);
   params = render->apple9_arguments;
   render->apple9_arguments = render->apple9_sysvals = 0;
   render->tilebuffer.nr_samples = 2;
   CHECK(hk_apple9_render_inputs(cmd, &info));
   CHECK(render->apple9_arguments == params && render->apple9_sysvals != sysvals);
   CHECK(((uint32_t *)(metadata + AGX_APPLE9_TEXTURE_INFO_OFFSET))[4] == 4);
   sysvals = render->apple9_sysvals;
   render->apple9_arguments = render->apple9_sysvals = 0;
   render->color_att[2].iview = NULL;
   CHECK(hk_apple9_render_inputs(cmd, &info));
   CHECK(render->apple9_sysvals != sysvals);
   metadata = mapped(render->apple9_sysvals);
   uint32_t zero[5] = {0};
   CHECK(!memcmp(metadata + AGX_APPLE9_TEXTURE_INFO_OFFSET +
                    2 * AGX_APPLE9_TEXTURE_INFO_STRIDE, zero, sizeof(zero)));
   /* A failed metadata allocation leaves the old key/address intact. */
   sysvals = cmd->state.gfx.apple9_render_sysvals;
   uint32_t old_dimensions[HK_MAX_RTS][5];
   memcpy(old_dimensions, cmd->state.gfx.apple9_render_dimensions,
          sizeof(old_dimensions));
   render->apple9_arguments = render->apple9_sysvals = 0;
   render->tilebuffer.nr_samples = 1;
   for (unsigned i = 0; i < HK_UPLOAD_CHUNKS; ++i)
      cmd->uploader[HK_CMD_POOL_MAIN].chunks[i].offset = HK_CMD_BO_SIZE;
   fail_alloc = true;
   CHECK(!hk_apple9_render_inputs(cmd, &info));
   CHECK(cmd->state.gfx.apple9_render_sysvals == sysvals);
   CHECK(!memcmp(old_dimensions, cmd->state.gfx.apple9_render_dimensions,
                 sizeof(old_dimensions)));
   CHECK(!render->apple9_arguments && !render->apple9_sysvals);
   fail_alloc = false;
   CHECK(hk_apple9_render_inputs(cmd, &info));
   CHECK(render->apple9_sysvals != sysvals);
   /* Reset releases the pool and invalidates both command-lifetime caches. */
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   CHECK(hk_ResetCommandBuffer(cb, VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS);
   CHECK(!cmd->state.gfx.apple9_render_sysvals);
   CHECK(!cmd->upload_last[HK_UPLOAD_LAST_RENDER_PARAMS].gpu);
   check_hw_eot_resolve(dev, cmd);
   hk_apple9_tile_helpers_finish(dev);
   hk_DestroyCommandPool(device, pool, NULL);
   hk_cmd_bo_cache_finish(dev);
   hk_device_finish_usc_heap(dev);
   util_vma_heap_finish(&dev->dev.apple9_entry_heap);
   free(entry_chunk._map);
   simple_mtx_destroy(&dev->dev.apple9_entry_lock);
   simple_mtx_destroy(&dev->apple9_tile_helpers.lock);
   simple_mtx_destroy(&dev->usc_heap_lock);
   CHECK(live_bos == 0);
   free(pdev);
   free(dev);
   printf(
      "PASS %u render view cases; cross-render metadata/argument reuse, changed inputs and reset lifetime\n",
      view_cases);
   return 0;
}
