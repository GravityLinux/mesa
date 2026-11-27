/* SPDX-License-Identifier: MIT */
/* Exercise the real BeginRendering/draw/end paths after a decompression
 * allocation failure. No GPU or live Vulkan device is needed. */
#include "../hk_cmd_draw.c"
#include "../hk_feedback.h"
#include "gravity/lib/agx_apple9.h"
#include "gravity/lib/agx_nir_apple9_tilebuffer.h"

struct test_apple9_tile_helper {
   struct agx_apple9_tilebuffer_key key;
   struct agx_bo *bo;
   struct agx_shader_info info;
};

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%u: %s\n", __LINE__, #c); abort(); } } while (0)
static unsigned attempts;
static bool fail_decompress = true;
static unsigned fail_after_calls;
static bool clear_rendering_on_preserve;
struct decomp_call {
   const struct hk_image_view *view;
   VkImageAspectFlagBits aspect;
   unsigned layer;
   bool discard_contents;
};
static struct decomp_call calls[8];
static unsigned call_count;

bool __wrap_hk_meta_decompress_view(struct hk_cmd_buffer *,
                                    const struct hk_image_view *,
                                    VkImageAspectFlagBits, unsigned, bool);
bool
__wrap_hk_meta_decompress_view(struct hk_cmd_buffer *cmd,
                               const struct hk_image_view *view,
                               VkImageAspectFlagBits aspect, unsigned layer,
                               bool discard_contents)
{
   attempts++;
   if (call_count < ARRAY_SIZE(calls))
      calls[call_count++] = (struct decomp_call){view, aspect, layer, discard_contents};
   if (clear_rendering_on_preserve && !discard_contents)
      cmd->rendering = false;
   if (fail_decompress || (fail_after_calls && attempts >= fail_after_calls)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   return true;
}

VkResult __wrap___vk_errorf(const void *, VkResult, const char *, int, const char *, ...);
VkResult
__wrap___vk_errorf(const void *obj, VkResult error, const char *file, int line,
                   const char *format, ...)
{
   return error;
}

static struct hk_cmd_buffer *
new_cmd(struct hk_device *dev, uint8_t *pool, uint8_t *usc_pool)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(cmd);
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   if (pool) {
      cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
      cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = (uintptr_t)pool;
      cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].map = pool + HK_CMD_BO_SIZE / 2;
      cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].base = (uintptr_t)(pool + HK_CMD_BO_SIZE / 2);
   }
   if (usc_pool) {
      cmd->uploader[HK_CMD_POOL_USC].chunks[0].map = usc_pool;
      cmd->uploader[HK_CMD_POOL_USC].chunks[0].base = 0x1000;
   }
   list_inithead(&cmd->control_streams);
   return cmd;
}

static void
free_cmd(struct hk_cmd_buffer *cmd)
{
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->feedback_raw);
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   free(cmd);
}

static uint32_t
tile_helper_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct agx_apple9_tilebuffer_key));
}

static bool
tile_helper_key_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct agx_apple9_tilebuffer_key)) == 0;
}

int
main(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   uint8_t *pool = calloc(1, HK_CMD_BO_SIZE);
   uint8_t *usc_pool = calloc(1, HK_CMD_BO_SIZE);
   CHECK(dev && pool && usc_pool);
   dev->dev.chip = AGX_CHIP_G16G;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   simple_mtx_init(&dev->dev.apple9_entry_lock, mtx_plain);
   list_inithead(&dev->dev.apple9_entry_lru);
   simple_mtx_init(&dev->apple9_tile_helpers.lock, mtx_plain);
   dev->apple9_tile_helpers.ht = _mesa_hash_table_create(
      NULL, tile_helper_key_hash, tile_helper_key_equal);
   CHECK(dev->apple9_tile_helpers.ht);

   /* Seed two dummy tile helpers (mask=0 no-store vs mask=1 store) so we can
    * verify hk_apple9_build_bg_eot honors no_store_color_mask even when
    * storeOp == VK_ATTACHMENT_STORE_OP_STORE, without needing a live GPU/BO.
    */
   struct agx_va dummy_va = {.addr = 0x80000000, .size_B = 4096};
   struct agx_bo dummy_bo = {.va = &dummy_va, .size = 4096};
   struct agx_bo store_bo = {.va = &dummy_va, .size = 4096};
   dummy_bo.apple9_body.entry_offset = 0x2000;
   store_bo.apple9_body.entry_offset = 0x2200;
   list_addtail(&dummy_bo.apple9_body.entry_link, &dev->dev.apple9_entry_lru);
   list_addtail(&store_bo.apple9_body.entry_link, &dev->dev.apple9_entry_lru);
   struct test_apple9_tile_helper h_nostore = {0}, h_store = {0},
                                  h_bg_load = {0},
                                  h_empty_bg = {0}, h_empty_eot = {0};
   h_nostore.key.count = h_store.key.count = h_bg_load.key.count = 1;
   h_nostore.key.samples = h_store.key.samples = h_bg_load.key.samples = 1;
   h_nostore.key.store = h_store.key.store = true;
   h_bg_load.key.store = false;
   h_nostore.key.formats[0] = h_store.key.formats[0] = h_bg_load.key.formats[0] =
      PIPE_FORMAT_R8G8B8A8_UNORM;
   h_nostore.key.mask = 0;
   h_store.key.mask = 1;
   h_bg_load.key.mask = 1;
   h_empty_bg.key.samples = h_empty_eot.key.samples = 1;
   h_empty_bg.key.store = false;
   h_empty_eot.key.store = true;
   h_nostore.bo = h_bg_load.bo = h_empty_bg.bo = h_empty_eot.bo = &dummy_bo;
   h_store.bo = &store_bo;
   h_nostore.info.binary_size = h_store.info.binary_size =
      h_bg_load.info.binary_size = 16;
   h_empty_bg.info.binary_size = h_empty_eot.info.binary_size = 16;
   h_nostore.info.apple9_image_mask = 0;
   h_store.info.apple9_image_mask = 1;
   h_bg_load.info.apple9_texture_mask = 1;
   _mesa_hash_table_insert(dev->apple9_tile_helpers.ht, &h_nostore.key, &h_nostore);
   _mesa_hash_table_insert(dev->apple9_tile_helpers.ht, &h_store.key, &h_store);
   _mesa_hash_table_insert(dev->apple9_tile_helpers.ht, &h_bg_load.key, &h_bg_load);
   _mesa_hash_table_insert(dev->apple9_tile_helpers.ht, &h_empty_bg.key, &h_empty_bg);
   _mesa_hash_table_insert(dev->apple9_tile_helpers.ht, &h_empty_eot.key, &h_empty_eot);

   struct hk_image image = {.vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE,
                                            .device = &dev->vk},
                                   .format = VK_FORMAT_R8G8B8A8_UNORM,
                                   .image_type = VK_IMAGE_TYPE_2D,
                                   .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
                                   .extent = {64, 64, 1},
                                   .mip_levels = 1,
                                   .array_layers = 1,
                                   .samples = 1}};
   image.plane_count = 1;
   image.planes[0].layout = (struct ail_layout){.compressed = true,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width_px = 64, .height_px = 64, .depth_px = 1, .levels = 1,
      .sample_count_sa = 1, .compression_layer_stride_B = 256};
   image.planes[0].layout.tilesize_el[0] = (struct ail_tile){16, 16};

   struct hk_image image2 = image;

   struct hk_image zs_image = {.vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE,
                                               .device = &dev->vk},
                                      .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
                                      .image_type = VK_IMAGE_TYPE_2D,
                                      .aspects = VK_IMAGE_ASPECT_DEPTH_BIT |
                                                 VK_IMAGE_ASPECT_STENCIL_BIT,
                                      .extent = {64, 64, 1},
                                      .mip_levels = 1,
                                      .array_layers = 1,
                                      .samples = 1}};
   zs_image.plane_count = 2;
   zs_image.planes[0].layout = (struct ail_layout){.compressed = true,
      .tiling = AIL_TILING_TWIDDLED,
      .format = PIPE_FORMAT_Z32_FLOAT,
      .width_px = 64, .height_px = 64, .depth_px = 1, .levels = 1,
      .sample_count_sa = 1, .layer_stride_B = AIL_PAGESIZE,
      .compression_layer_stride_B = 256};
   zs_image.planes[0].layout.tilesize_el[0] = (struct ail_tile){16, 16};
   zs_image.planes[1].layout = (struct ail_layout){.compressed = true,
      .tiling = AIL_TILING_TWIDDLED,
      .format = PIPE_FORMAT_S8_UINT,
      .width_px = 64, .height_px = 64, .depth_px = 1, .levels = 1,
      .sample_count_sa = 1, .layer_stride_B = AIL_PAGESIZE,
      .compression_layer_stride_B = 128};
   zs_image.planes[1].layout.tilesize_el[0] = (struct ail_tile){16, 16};

   struct hk_image_view view = {.vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE_VIEW,
                                                .device = &dev->vk},
                                       .image = &image.vk,
                                       .view_type = VK_IMAGE_VIEW_TYPE_2D,
                                       .format = VK_FORMAT_R8G8B8A8_UNORM,
                                       .layer_count = 1},
                                .plane_count = 1};
   view.apple9_render[0].store_valid = true;
   view.apple9_render[0].texture_valid = true;
   struct hk_image_view view2 = {.vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE_VIEW,
                                                 .device = &dev->vk},
                                        .image = &image2.vk,
                                        .format = VK_FORMAT_R8G8B8A8_UNORM,
                                        .layer_count = 1}};
   struct hk_image_view zs_view = {.vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE_VIEW,
                                                   .device = &dev->vk},
                                          .image = &zs_image.vk,
                                          .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
                                          .layer_count = 1}};

   /* 1. OOM on preserving (discard_contents=false) path at BeginRendering
    * (partial-area CLEAR cannot be deferred and cannot discard outside area).
    */
   struct hk_cmd_buffer *cmd = new_cmd(dev, NULL, NULL);
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&view),
      .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {32, 64}}, .layerCount = 1,
      .colorAttachmentCount = 1, .pColorAttachments = &att};
   VkCommandBuffer handle = hk_cmd_buffer_to_handle(cmd);
   hk_CmdBeginRendering(handle, &info);
   CHECK(attempts == 1 && call_count == 1 &&
         calls[0].aspect == VK_IMAGE_ASPECT_COLOR_BIT &&
         !calls[0].discard_contents);
   CHECK(vk_command_buffer_has_error(&cmd->vk));
   CHECK(!cmd->rendering && !cmd->current_cs.gfx);

   /* Draw entry points must not inspect absent shaders/render state or try
    * decompression again once recording has failed, including native mesh. */
   cmd->current_cs.gfx = (void *)(uintptr_t)1;
   hk_CmdDraw(handle, 3, 1, 0, 0);
   hk_CmdDrawIndexed(handle, 3, 1, 0, 0, 0);
   hk_CmdDrawMeshTasksEXT(handle, 1, 1, 1);
   hk_CmdEndRendering2KHR(handle, NULL);
   hk_CmdBeginRendering(handle, &info);
   CHECK(attempts == 1 && cmd->current_cs.gfx == (void *)(uintptr_t)1);
   CHECK(hk_EndCommandBuffer(handle) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   cmd->current_cs.gfx = NULL;
   free_cmd(cmd);

   /* 2. OOM on metadata-only (discard_contents=true) path (full-area CLEAR). */
   cmd = new_cmd(dev, NULL, NULL);
   handle = hk_cmd_buffer_to_handle(cmd);
   attempts = call_count = 0;
   const VkRenderingAttachmentInfo att_clear = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&view),
      .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info_clear = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}}, .layerCount = 1,
      .colorAttachmentCount = 1, .pColorAttachments = &att_clear};
   hk_CmdBeginRendering(handle, &info_clear);
   CHECK(attempts == 1 && call_count == 1 && calls[0].discard_contents);
   CHECK(vk_command_buffer_has_error(&cmd->vk));
   CHECK(!cmd->rendering && !cmd->current_cs.gfx);
   CHECK(hk_EndCommandBuffer(handle) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   free_cmd(cmd);

   /* 3. Mid-render split across 2 MRTs + D32S8 (all full-area CLEAR) must pass
    * discard_contents=false for EVERY attachment even when the first preserving
    * meta self-copy clears cmd->rendering = false!
    */
   cmd = new_cmd(dev, NULL, NULL);
   fail_decompress = false;
   fail_after_calls = 3; /* fail on 3rd (ZS) after checking its discard flag */
   clear_rendering_on_preserve = true;
   attempts = call_count = 0;
   cmd->rendering = true;
   cmd->state.gfx.render.area = (VkRect2D){{0, 0}, {64, 64}};
   cmd->state.gfx.render.cr.width = 64;
   cmd->state.gfx.render.cr.height = 64;
   cmd->state.gfx.render.cr.layers = 1;
   cmd->state.gfx.render.layer_count = 1;
   cmd->state.gfx.render.color_att_count = 2;
   cmd->state.gfx.render.color_att[0] = (struct hk_attachment){
      .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
      .iview = &view,
      .image_layout = VK_IMAGE_LAYOUT_GENERAL,
      .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
   };
   cmd->state.gfx.render.color_att[1] = (struct hk_attachment){
      .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
      .iview = &view2,
      .image_layout = VK_IMAGE_LAYOUT_GENERAL,
      .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
   };
   cmd->state.gfx.render.depth_att = (struct hk_attachment){
      .vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT,
      .iview = &zs_view,
      .image_layout = VK_IMAGE_LAYOUT_GENERAL,
      .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
   };
   cmd->state.gfx.render.stencil_att = cmd->state.gfx.render.depth_att;
   cmd->vk.dynamic_graphics_state.feedback_loops =
      VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT |
      VK_IMAGE_ASPECT_STENCIL_BIT;
   CHECK(!hk_feedback_prepare_draw(cmd));
   CHECK(call_count == 3);
   CHECK(calls[0].view == &view && !calls[0].discard_contents);
   CHECK(calls[1].view == &view2 && !calls[1].discard_contents);
   CHECK(calls[2].view == &zs_view && !calls[2].discard_contents);
   clear_rendering_on_preserve = false;
   fail_after_calls = 0;
   fail_decompress = true;
   free_cmd(cmd);

   /* 4. D32S8 decoupled aspect discard & deferral via hk_CmdBeginRendering:
    * - Single-aspect CLEAR (depth=CLEAR, stencil=LOAD) -> only depth
    *   decompresses at BeginRendering with discard_contents=true; stencil
    *   is deferred until written!
    * - Both-aspect CLEAR, full area -> both aspects decompress with
    *   discard_contents=true
    * - Both-aspect CLEAR, partial area -> both decompress with
    *   discard_contents=false
    * - Both-aspect CLEAR, RESUMING -> loadOp ignored so both are deferred!
    */
   const VkRenderingAttachmentInfo ds_clear = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zs_view),
      .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingAttachmentInfo ds_load = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zs_view),
      .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo ds_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .pDepthAttachment = &ds_clear,
      .pStencilAttachment = &ds_load,
   };
   cmd = new_cmd(dev, pool, usc_pool);
   fail_decompress = false;
   attempts = call_count = 0;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ds_info);
   CHECK(call_count == 1 && calls[0].aspect == VK_IMAGE_ASPECT_DEPTH_BIT &&
         calls[0].discard_contents);
   CHECK(cmd->state.gfx.render.raw_ds_mask == 1);
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 2);
   CHECK(cmd->state.gfx.render.store_none_ds_mask == 2);
   /* Depth compress bits cleared, stencil compress bits still intact! */
   uint64_t zls_val = 0;
   memcpy(&zls_val, &cmd->state.gfx.render.cr.zls_control, sizeof(zls_val));
   CHECK((zls_val & AGX_ZLS_CONTROL_Z_COMPRESS_MASK) == 0);
   CHECK((zls_val & AGX_ZLS_CONTROL_S_COMPRESS_MASK) ==
         AGX_ZLS_CONTROL_S_COMPRESS_MASK);
   free_cmd(cmd);

   ds_info.pStencilAttachment = &ds_clear;
   cmd = new_cmd(dev, pool, usc_pool);
   attempts = call_count = 0;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ds_info);
   CHECK(call_count == 2 && calls[0].aspect == VK_IMAGE_ASPECT_DEPTH_BIT &&
         calls[0].discard_contents &&
         calls[1].aspect == VK_IMAGE_ASPECT_STENCIL_BIT &&
         calls[1].discard_contents);
   free_cmd(cmd);

   ds_info.renderArea.extent.width = 32;
   cmd = new_cmd(dev, pool, usc_pool);
   fail_after_calls = 2; /* stop before incomplete-area vk_meta_clear_attachments */
   attempts = call_count = 0;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ds_info);
   CHECK(call_count == 2 && !calls[0].discard_contents &&
         !calls[1].discard_contents);
   fail_after_calls = 0;
   free_cmd(cmd);

   ds_info.renderArea.extent.width = 64;
   ds_info.flags = VK_RENDERING_RESUMING_BIT;
   cmd = new_cmd(dev, pool, usc_pool);
   attempts = call_count = 0;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ds_info);
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 3);
   CHECK(cmd->state.gfx.render.store_none_ds_mask == 3);
   fail_decompress = true;
   free_cmd(cmd);

   /* 5. READ_ONLY_OPTIMAL + STORE_OP_STORE: hk_apple9_build_bg_eot MUST select
    * the mask=0 (no-store) helper for both main and partial EOT, while clearing
    * no_store_color_mask selects the mask=1 (store) helper.
    */
   cmd = new_cmd(dev, pool, usc_pool);
   const VkRenderingAttachmentInfo ro_color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&view),
      .imageLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingAttachmentInfo ro_ds = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zs_view),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo ro_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &ro_color,
      .pDepthAttachment = &ro_ds,
      .pStencilAttachment = &ro_ds,
   };
   cmd->state.gfx.render.color_att_count = 1;
   cmd->state.gfx.render.color_att[0].iview = &view;
   cmd->state.gfx.render.tilebuffer.nr_samples = 1;
   cmd->state.gfx.render.cr.layers = 1;
   cmd->state.gfx.render.no_store_color_mask = 1;
   struct hk_bg_eot eot_main_ro =
      hk_apple9_build_bg_eot(cmd, &ro_info, true, false, false);
   struct hk_bg_eot eot_part_ro =
      hk_apple9_build_bg_eot(cmd, &ro_info, true, true, false);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(eot_main_ro.usc != 0 && eot_part_ro.usc != 0);
   CHECK(dummy_bo.apple9_body.entry_fixed && !store_bo.apple9_body.entry_fixed);
   cmd->state.gfx.render.no_store_color_mask = 0;
   struct hk_bg_eot eot_main_wr =
      hk_apple9_build_bg_eot(cmd, &ro_info, true, false, false);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(eot_main_wr.usc != 0 && store_bo.apple9_body.entry_fixed);
   free_cmd(cmd);

   /* 6. Secondary CBs and suspend/resume retain deferred no-store masks on
    * BeginRendering (skipping decompression and ZLS/EOT stores while unwritten).
    */
   const VkRenderingAttachmentInfo gen_none_ds = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zs_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
   };
   VkRenderingInfo sec_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .pDepthAttachment = &gen_none_ds,
   };
   cmd = new_cmd(dev, pool, usc_pool);
   attempts = call_count = 0;
   cmd->vk.dynamic_graphics_state.feedback_loops = VK_IMAGE_ASPECT_DEPTH_BIT;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &sec_info);
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 1);
   CHECK(cmd->state.gfx.render.store_none_ds_mask == 1);
   CHECK(cmd->state.gfx.render.ds_store_mask == 0);
   struct agx_zls_control_packed zls_no_store =
      cmd->state.gfx.render.cr.zls_control_partial;
   free_cmd(cmd);

   /* Suspending pass ignores storeOp: non-cleared depth in GENERAL with
    * STORE_OP_STORE is still deferred so unwritten suspending passes emit no
    * compressed store, while LOAD_OP_CLEAR is not deferred.
    */
   VkRenderingAttachmentInfo susp_ds_load = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zs_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo susp_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = VK_RENDERING_SUSPENDING_BIT,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .pDepthAttachment = &susp_ds_load,
   };
   cmd = new_cmd(dev, pool, usc_pool);
   attempts = call_count = 0;
   cmd->vk.dynamic_graphics_state.feedback_loops = VK_IMAGE_ASPECT_DEPTH_BIT;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &susp_info);
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 1);
   CHECK(cmd->state.gfx.render.store_none_ds_mask == 1);
   free_cmd(cmd);

   /* Resuming pass ignores loadOp: LOAD_OP_CLEAR + STORE_OP_NONE is deferred. */
   VkRenderingAttachmentInfo res_clear_none = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zs_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
   };
   VkRenderingInfo res_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = VK_RENDERING_RESUMING_BIT,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .pDepthAttachment = &res_clear_none,
   };
   cmd = new_cmd(dev, pool, usc_pool);
   attempts = call_count = 0;
   cmd->vk.dynamic_graphics_state.feedback_loops = VK_IMAGE_ASPECT_DEPTH_BIT;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &res_info);
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 1);
   CHECK(cmd->state.gfx.render.store_none_ds_mask == 1);
   free_cmd(cmd);

   /* 7. Suspending pass with LOAD_OP_CLEAR + STORE_OP_NONE MUST set
    * process_empty_tiles=true so untouched tiles are cleared and stored before
    * stream closure for the resuming pass.
    */
   VkRenderingAttachmentInfo susp_ds_clear_none = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zs_view),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
   };
   VkRenderingInfo susp_clear_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = VK_RENDERING_SUSPENDING_BIT,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .pDepthAttachment = &susp_ds_clear_none,
   };
   cmd = new_cmd(dev, pool, usc_pool);
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &susp_clear_info);
   CHECK(cmd->current_cs.gfx && cmd->current_cs.gfx->cr.process_empty_tiles);
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 0);
   free_cmd(cmd);

   /* 8. Positive draw promotion on a merged/chained render pass with a live
    * first_cs: pass 1 loaded depth (chain_load[0]=true), pass 2 merged with
    * DONT_CARE + STORE_OP_NONE and promoted depth on draw. Promotion MUST
    * preserve z_load=true on cs->cr.zls_control (matching chain_load[0]) while
    * enabling z_store=true.
    */
   cmd = new_cmd(dev, pool, usc_pool);
   VkRenderingAttachmentInfo ds_dontcare_none = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zs_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
   };
   VkRenderingInfo dc_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .pDepthAttachment = &ds_dontcare_none,
   };
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &dc_info);
   CHECK(cmd->current_cs.gfx && cmd->current_cs.gfx == cmd->state.gfx.render.first_cs);
   /* Simulate a merged pass whose first pass loaded depth (chain_load[0]=true). */
   cmd->state.gfx.render.merge_reach = 1;
   cmd->state.gfx.render.chain_load[0] = true;
   cmd->vk.dynamic_graphics_state.ds.depth.test_enable = true;
   cmd->vk.dynamic_graphics_state.ds.depth.write_enable = true;
   CHECK(hk_feedback_prepare_draw(cmd));
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 0);
   CHECK(cmd->state.gfx.render.store_none_ds_mask == 0);
   /* First stream's rebuilt zls_control must match a LOAD+store ZLS (identical
    * to partial ZLS here since partial also forces load+store), NOT DONT_CARE.
    */
   CHECK(memcmp(&cmd->current_cs.gfx->cr.zls_control,
                &cmd->state.gfx.render.cr.zls_control_partial,
                sizeof(zls_no_store)) == 0);
   CHECK(memcmp(&cmd->current_cs.gfx->cr.zls_control, &zls_no_store,
                sizeof(zls_no_store)) != 0);
   free_cmd(cmd);

   cmd = new_cmd(dev, NULL, NULL);
   fail_decompress = true;
   attempts = call_count = 0;
   cmd->rendering = true;
   cmd->state.gfx.render.area = (VkRect2D){{0, 0}, {64, 64}};
   cmd->state.gfx.render.cr.width = 64;
   cmd->state.gfx.render.cr.height = 64;
   cmd->state.gfx.render.cr.layers = 1;
   cmd->state.gfx.render.layer_count = 1;
   cmd->state.gfx.render.color_att_count = 1;
   cmd->state.gfx.render.color_att[0] = (struct hk_attachment){
      .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
      .iview = &view,
      .image_layout = VK_IMAGE_LAYOUT_GENERAL,
      .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .store_op = VK_ATTACHMENT_STORE_OP_NONE,
   };
   cmd->state.gfx.render.no_store_color_mask = 1;
   cmd->state.gfx.render.store_none_color_mask = 1;
   cmd->vk.dynamic_graphics_state.feedback_loops = VK_IMAGE_ASPECT_COLOR_BIT;
   const VkClearAttachment clear_c0 = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                       .colorAttachment = 0};
   CHECK(!hk_feedback_prepare_clear_attachments(cmd, 1, &clear_c0));
   CHECK(call_count == 1 && calls[0].view == &view && !calls[0].discard_contents);
   CHECK(vk_command_buffer_has_error(&cmd->vk));
   free_cmd(cmd);

   /* Split HW EOT MSAA resolve pass where the final stream is drawless (created
    * at hk_CmdEndRendering2KHR after a mid-pass split): must stay on VDM with
    * process_empty_tiles=true, swap in eot.main, propagate linear_store, and
    * record the 1x resolve target's sync_id in written_image_ids. */
   struct hk_image ms_img = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .image_type = VK_IMAGE_TYPE_2D,
             .format = VK_FORMAT_R8G8B8A8_UNORM,
             .extent = {64, 64, 1},
             .mip_levels = 1,
             .array_layers = 1,
             .samples = VK_SAMPLE_COUNT_4_BIT,
             .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
             .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT},
      .plane_count = 1,
      .sync_id = 101,
      .planes = {{.layout = {.width_px = 64, .height_px = 64, .depth_px = 1,
                             .levels = 1, .sample_count_sa = 4,
                             .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                             .tiling = AIL_TILING_GPU}}},
   };
   struct hk_image res_img = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .image_type = VK_IMAGE_TYPE_2D,
             .format = VK_FORMAT_R8G8B8A8_UNORM,
             .extent = {64, 64, 1},
             .mip_levels = 1,
             .array_layers = 1,
             .samples = VK_SAMPLE_COUNT_1_BIT,
             .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
             .tiling = VK_IMAGE_TILING_LINEAR,
             .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_SAMPLED_BIT},
      .plane_count = 1,
      .sync_id = 202,
      .planes = {{.layout = {.width_px = 64, .height_px = 64, .depth_px = 1,
                             .levels = 1, .sample_count_sa = 1,
                             .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                             .tiling = AIL_TILING_LINEAR}}},
   };
   struct hk_image_view ms_view = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE_VIEW},
             .image = &ms_img.vk, .view_type = VK_IMAGE_VIEW_TYPE_2D,
             .format = VK_FORMAT_R8G8B8A8_UNORM,
             .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
             .base_mip_level = 0, .level_count = 1,
             .base_array_layer = 0, .layer_count = 1,
             .extent = {64, 64, 1}},
      .plane_count = 1,
      .apple9_render = {{.dimensions = {64, 64, 1, 1}, .store_valid = true}},
   };
   struct hk_image_view res_view = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE_VIEW},
             .image = &res_img.vk, .view_type = VK_IMAGE_VIEW_TYPE_2D,
             .format = VK_FORMAT_R8G8B8A8_UNORM,
             .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
             .base_mip_level = 0, .level_count = 1,
             .base_array_layer = 0, .layer_count = 1,
             .extent = {64, 64, 1}},
      .plane_count = 1,
      .apple9_render = {{.dimensions = {64, 64, 1, 1}, .store_valid = true}},
   };
   struct test_apple9_tile_helper h_ms_bg_clear = {0}, h_ms_bg_load = {0},
                                  h_ms_eot_res = {0}, h_ms_eot_partial = {0};
   struct test_apple9_tile_helper *ms_helpers[] = {
      &h_ms_bg_clear, &h_ms_bg_load, &h_ms_eot_res, &h_ms_eot_partial,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(ms_helpers); ++i) {
      ms_helpers[i]->key.count = 1;
      ms_helpers[i]->key.samples = 4;
      ms_helpers[i]->key.formats[0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      ms_helpers[i]->bo = &dummy_bo;
      ms_helpers[i]->info.binary_size = 16;
   }
   h_ms_bg_clear.key.store = false;
   h_ms_bg_clear.key.mask = 1;
   h_ms_bg_clear.key.clear_mask = 1;
   h_ms_bg_load.key.store = false;
   h_ms_bg_load.key.mask = 1;
   h_ms_eot_res.key.store = true;
   h_ms_eot_res.key.mask = 0;
   h_ms_eot_res.key.resolve_1x_mask = 1;
   h_ms_eot_res.info.apple9_image_mask = 1u << 8;
   h_ms_eot_partial.key.store = true;
   h_ms_eot_partial.key.mask = 1;
   h_ms_eot_partial.info.apple9_image_mask = 1u << 0;
   for (unsigned i = 0; i < ARRAY_SIZE(ms_helpers); ++i)
      _mesa_hash_table_insert(dev->apple9_tile_helpers.ht, &ms_helpers[i]->key,
                              ms_helpers[i]);
   cmd = new_cmd(dev, pool, usc_pool);
   fail_decompress = false;
   VkRenderingAttachmentInfo hw_res_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&ms_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
      .resolveImageView = hk_image_view_to_handle(&res_view),
      .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
   };
   VkRenderingInfo hw_res_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &hw_res_att,
   };
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &hw_res_info);
   CHECK(cmd->state.gfx.render.hw_resolve_mask == 0x1);
   CHECK(cmd->current_cs.gfx && cmd->current_cs.gfx->cr.process_empty_tiles);
   uint32_t expected_eot = cmd->state.gfx.render.cr.eot.main.usc;
   /* Simulate a mid-pass split leaving current_cs.gfx == NULL at EndRendering. */
   cmd->current_cs.gfx->stats.cmds = 1;
   hk_cmd_buffer_end_graphics(cmd);
   CHECK(cmd->current_cs.gfx == NULL);
   hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(cmd), NULL);
   struct hk_cs *final_cs =
      list_last_entry(&cmd->control_streams, struct hk_cs, node);
   CHECK(final_cs->type == HK_CS_VDM);
   CHECK(final_cs->stats.cmds == 0);
   CHECK(final_cs->cr.process_empty_tiles);
   CHECK(final_cs->cr.eot.main.usc == expected_eot);
   CHECK(final_cs->linear_store);
   CHECK(final_cs->image_store);
   bool saw_res_sync = false;
   for (unsigned i = 0; i < final_cs->written_image_count; ++i) {
      if ((final_cs->written_image_ids[i] & ~HK_IMAGE_SYNC_ALIAS_FLAG) == 202)
         saw_res_sync = true;
   }
   CHECK(saw_res_sync);
   free_cmd(cmd);

   /* 9. Read-only GENERAL + STORE_OP_STORE draws defer decompression until a
    * draw actually enables writes (dynamic colorWriteMask, depthWriteEnable,
    * stencilWriteMask, or vkCmdClearAttachments). Also verify D32S8 stencil
    * write while sampling read-only depth never decompresses depth, and
    * non-split promotion of deferred GENERAL + STORE color updates eot.main.
    */
   cmd = new_cmd(dev, pool, usc_pool);
   fail_decompress = false;
   attempts = call_count = 0;
   const VkRenderingAttachmentInfo gen_store_color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingAttachmentInfo gen_store_ds = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zs_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo ro_gen_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &gen_store_color,
      .pDepthAttachment = &gen_store_ds,
      .pStencilAttachment = &gen_store_ds,
   };
   cmd->vk.dynamic_graphics_state.feedback_loops =
      VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ro_gen_info);
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_color_mask == 1);
   CHECK(cmd->state.gfx.render.store_none_color_mask == 1);
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 3);
   CHECK(cmd->state.gfx.render.store_none_ds_mask == 3);

   /* Read-only draw (colorWriteMask=0, depthWriteEnable=false, stencil off):
    * zero decompresses, masks stay deferred.
    */
   cmd->vk.dynamic_graphics_state.cb.color_write_enables = 1;
   cmd->vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0;
   cmd->vk.dynamic_graphics_state.ds.depth.test_enable = true;
   cmd->vk.dynamic_graphics_state.ds.depth.write_enable = false;
   cmd->vk.dynamic_graphics_state.ds.stencil.test_enable = false;
   CHECK(hk_feedback_prepare_draw(cmd));
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_color_mask == 1);
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 3);

   /* Dynamic stencil write enabled while sampling depth (feedback_loops has
    * DEPTH_BIT, NOT STENCIL_BIT): first with depth.compare_op=NEVER and
    * stencil.depth_fail=REPLACE (proving depth_fail isn't dropped when depth
    * attachment is present!) -> promotes ONLY stencil (bit 1), keeps depth
    * deferred, emits ZERO decompressions!
    */
   cmd->vk.dynamic_graphics_state.ds.depth.compare_op = VK_COMPARE_OP_NEVER;
   cmd->vk.dynamic_graphics_state.ds.stencil.test_enable = true;
   cmd->vk.dynamic_graphics_state.ds.stencil.front.write_mask = 0xff;
   cmd->vk.dynamic_graphics_state.ds.stencil.front.op.compare = VK_COMPARE_OP_ALWAYS;
   cmd->vk.dynamic_graphics_state.ds.stencil.front.op.pass = VK_STENCIL_OP_KEEP;
   cmd->vk.dynamic_graphics_state.ds.stencil.front.op.fail = VK_STENCIL_OP_KEEP;
   cmd->vk.dynamic_graphics_state.ds.stencil.front.op.depth_fail = VK_STENCIL_OP_REPLACE;
   CHECK(hk_feedback_prepare_draw(cmd));
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 1);
   CHECK(cmd->state.gfx.render.store_none_ds_mask == 1);
   CHECK(cmd->state.gfx.render.ds_store_mask == 2);
   CHECK(cmd->state.gfx.render.raw_ds_mask == 0);
   cmd->vk.dynamic_graphics_state.ds.depth.compare_op = VK_COMPARE_OP_LESS;

   /* Now enable dynamic colorWriteMask on color 0 -> promotes & decompresses
    * ONLY color 0, depth still deferred and uncompressed!
    */
   cmd->vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0xf;
   CHECK(hk_feedback_prepare_draw(cmd));
   CHECK(call_count == 1 && calls[0].view == &view &&
         calls[0].aspect == VK_IMAGE_ASPECT_COLOR_BIT &&
         !calls[0].discard_contents);
   CHECK(cmd->state.gfx.render.raw_color_mask == 1);
   CHECK(cmd->state.gfx.render.no_store_color_mask == 0);
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 1);
   CHECK(cmd->state.gfx.render.raw_ds_mask == 0);

   /* Now enable dynamic depthWriteEnable -> decompresses ONLY depth (bit 0);
    * stencil ZLS compress bits stay intact while depth ZLS compress bits clear!
    */
   cmd->vk.dynamic_graphics_state.ds.depth.write_enable = true;
   CHECK(hk_feedback_prepare_draw(cmd));
   CHECK(call_count == 2 && calls[1].view == &zs_view &&
         calls[1].aspect == VK_IMAGE_ASPECT_DEPTH_BIT &&
         !calls[1].discard_contents);
   CHECK(cmd->state.gfx.render.raw_ds_mask == 1);
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 0);
   memcpy(&zls_val, &cmd->state.gfx.render.zls_last, sizeof(zls_val));
   CHECK((zls_val & AGX_ZLS_CONTROL_Z_COMPRESS_MASK) == 0);
   CHECK((zls_val & AGX_ZLS_CONTROL_S_COMPRESS_MASK) ==
         AGX_ZLS_CONTROL_S_COMPRESS_MASK);
   free_cmd(cmd);

   /* 10. Non-split promotion of deferred GENERAL + STORE color attachment
    * (feedback_loops=0) MUST rebuild render->cr.eot.main to the storing helper
    * (store_bo), not leave it at the no-store helper (dummy_bo)!
    */
   cmd = new_cmd(dev, pool, usc_pool);
   attempts = call_count = 0;
   const VkRenderingInfo nonfb_gen_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &gen_store_color,
   };
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &nonfb_gen_info);
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_color_mask == 1);
   uint64_t eot_main_before = cmd->state.gfx.render.cr.eot.main.usc;
   cmd->vk.dynamic_graphics_state.cb.color_write_enables = 1;
   cmd->vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0xf;
   CHECK(hk_feedback_prepare_draw(cmd));
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_color_mask == 0);
   CHECK(cmd->state.gfx.render.store_mask == 1);
   CHECK(cmd->state.gfx.render.cr.eot.main.usc != eot_main_before);
   free_cmd(cmd);

   /* 11. vkCmdClearAttachments on deferred GENERAL + STORE depth promotes and
    * decompresses ONLY depth (leaving stencil deferred & compressed).
    */
   cmd = new_cmd(dev, pool, usc_pool);
   attempts = call_count = 0;
   cmd->vk.dynamic_graphics_state.feedback_loops =
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &ro_gen_info);
   CHECK(call_count == 0);
   const VkClearAttachment clear_depth = {.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT};
   CHECK(hk_feedback_prepare_clear_attachments(cmd, 1, &clear_depth));
   CHECK(call_count == 1 && calls[0].view == &zs_view &&
         calls[0].aspect == VK_IMAGE_ASPECT_DEPTH_BIT &&
         !calls[0].discard_contents);
   CHECK(cmd->state.gfx.render.raw_ds_mask == 1);
   CHECK(cmd->state.gfx.render.no_store_ds_mask == 2);
   free_cmd(cmd);

   /* 12. Pending open render that stored slot 0 on image A must NOT suppress
    * deferred feedback on an unrelated compressed image B in slot 0 of the
    * next GENERAL + LOAD + STORE pass.
    */
   struct hk_image other_image = image;
   struct hk_image_view other_view = view;
   other_view.vk.image = &other_image.vk;
   cmd = new_cmd(dev, pool, usc_pool);
   attempts = call_count = 0;
   struct hk_cs *pending_cs = hk_cmd_buffer_get_cs(cmd, false);
   CHECK(pending_cs != NULL);
   cmd->merge_cs = pending_cs;
   cmd->merge_store_mask = 1;
   struct hk_image_view *key_views[1] = {&view};
   CHECK(hk_render_merge_key_init(&cmd->merge_key, 0, 1, 0, 1, key_views, NULL,
                                  NULL, 0, (VkRect2D){{0, 0}, {64, 64}}));
   const VkRenderingAttachmentInfo other_gen_store = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&other_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo other_gen_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &other_gen_store,
   };
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &other_gen_info);
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_color_mask == 1);
   CHECK(cmd->state.gfx.render.store_none_color_mask == 1);
   /* Enabling dynamic feedback + read-only draw (write_mask=0) must NOT
    * decompress the unrelated image.
    */
   cmd->vk.dynamic_graphics_state.feedback_loops = VK_IMAGE_ASPECT_COLOR_BIT;
   cmd->vk.dynamic_graphics_state.cb.color_write_enables = 1;
   cmd->vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0;
   CHECK(hk_feedback_prepare_draw(cmd));
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_color_mask == 1);
   /* Now disable dynamic feedback and enable color writes on the same pass:
    * because the earlier draw ran with color feedback enabled, promotion MUST
    * split and decompress rather than installing compressed stores in the same
    * render.
    */
   cmd->vk.dynamic_graphics_state.feedback_loops = 0;
   cmd->vk.dynamic_graphics_state.cb.attachments[0].write_mask = 0xf;
   CHECK(hk_feedback_prepare_draw(cmd));
   CHECK(call_count == 1 && calls[0].view == &other_view &&
         calls[0].aspect == VK_IMAGE_ASPECT_COLOR_BIT &&
         !calls[0].discard_contents);
   CHECK(cmd->state.gfx.render.raw_color_mask == 1);
   CHECK(cmd->state.gfx.render.no_store_color_mask == 0);
   free_cmd(cmd);

   /* 12b. Matching merge key where a previously stored attachment (depth) drops
    * to STORE_OP_NONE rejects the merge; color slot 0 in GENERAL + LOAD + STORE
    * must STILL defer instead of inheriting merged_stored from the rejected
    * merge chain.
    */
   cmd = new_cmd(dev, pool, usc_pool);
   attempts = call_count = 0;
   pending_cs = hk_cmd_buffer_get_cs(cmd, false);
   CHECK(pending_cs != NULL);
   cmd->merge_cs = pending_cs;
   cmd->merge_store_mask = 1;
   cmd->merge_ds_store_mask = 1;
   CHECK(hk_render_merge_key_init(&cmd->merge_key, 0, 1, 0, 1, key_views,
                                  &zs_view, NULL, 0,
                                  (VkRect2D){{0, 0}, {64, 64}}));
   const VkRenderingAttachmentInfo depth_none = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zs_view),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
   };
   const VkRenderingInfo partial_store_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &gen_store_color,
      .pDepthAttachment = &depth_none,
   };
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &partial_store_info);
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_color_mask == 1);
   CHECK(cmd->state.gfx.render.store_none_color_mask == 1);
   free_cmd(cmd);

   /* 12c. Internal meta BeginRendering (cmd->in_meta = true) to a compressed
    * GENERAL + LOAD + STORE destination must NEVER defer stores, even when no
    * merge was pending.
    */
   cmd = new_cmd(dev, pool, usc_pool);
   attempts = call_count = 0;
   cmd->in_meta = true;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &nonfb_gen_info);
   CHECK(call_count == 0);
   CHECK(cmd->state.gfx.render.no_store_color_mask == 0);
   CHECK(cmd->state.gfx.render.store_none_color_mask == 0);
   CHECK(cmd->state.gfx.render.store_mask == 1);
   free_cmd(cmd);

   /* 13. Once image->feedback_prefer_raw[0] latches, a normal non-feedback
    * COLOR_ATTACHMENT_OPTIMAL pass stores raw (raw_color_mask == 1) while
    * keeping render->feedback == false so render-pass merging stays enabled.
    */
   image.feedback_prefer_raw[0] = true;
   cmd = new_cmd(dev, pool, usc_pool);
   attempts = call_count = 0;
   const VkRenderingAttachmentInfo opt_color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo opt_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &opt_color,
   };
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &opt_info);
   CHECK(call_count == 1 && calls[0].view == &view && !calls[0].discard_contents);
   CHECK(cmd->state.gfx.render.raw_color_mask == 1);
   CHECK(!cmd->state.gfx.render.feedback);
   free_cmd(cmd);
   image.feedback_prefer_raw[0] = false;

   /* 13b. Rejected merge with a mixed raw attachment (both depth and color
    * prefer_raw) recomputes standalone deferral BEFORE dispatching
    * decompression, so only depth is decompressed and the deferred GENERAL +
    * LOAD + STORE color attachment skips decompression.
    */
   image.feedback_prefer_raw[0] = true;
   zs_image.feedback_prefer_raw[0] = true;
   cmd = new_cmd(dev, pool, usc_pool);
   attempts = call_count = 0;
   pending_cs = hk_cmd_buffer_get_cs(cmd, false);
   CHECK(pending_cs != NULL);
   cmd->merge_cs = pending_cs;
   cmd->merge_store_mask = 1;
   cmd->merge_ds_store_mask = 1;
   CHECK(hk_render_merge_key_init(&cmd->merge_key, 0, 1, 0, 1, key_views,
                                  &zs_view, NULL, 0,
                                  (VkRect2D){{0, 0}, {64, 64}}));
   const VkRenderingAttachmentInfo depth_store = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zs_view),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo mixed_raw_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &gen_store_color,
      .pDepthAttachment = &depth_store,
   };
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &mixed_raw_info);
   CHECK(call_count == 1 && calls[0].view == &zs_view);
   CHECK(cmd->state.gfx.render.raw_ds_mask == 1);
   CHECK(cmd->state.gfx.render.raw_color_mask == 0);
   CHECK(cmd->state.gfx.render.no_store_color_mask == 1);
   CHECK(cmd->state.gfx.render.store_none_color_mask == 1);
   free_cmd(cmd);
   image.feedback_prefer_raw[0] = false;
   zs_image.feedback_prefer_raw[0] = false;
   puts("failed feedback BeginRendering, discard safety, and deferred store-none promotion: PASS");
   _mesa_hash_table_destroy(dev->apple9_tile_helpers.ht, NULL);
   free(usc_pool);
   free(pool);
   free(dev);
   return 0;
}
