/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "gravity/compiler/agx_nir_texture.h"
#include "util/format/u_format.h"
#include "util/format/u_formats.h"
#include "util/u_math.h"
#include "vulkan/vulkan_core.h"
#include "agx_hw.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_feedback.h"
#include "agx_helpers.h"
#include "gravity/lib/agx_apple9.h"
#include "hk_physical_device.h"

#include "layout.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "nir_builder.h"
#include "nir_builder_opcodes.h"
#include "nir_format_convert.h"
#include "shader_enums.h"
#include "vk_enum_to_str.h"
#include "vk_format.h"
#include "vk_meta.h"
#include "vk_pipeline.h"

/* For block based blit kernels, we hardcode the maximum tile size which we can
 * always achieve. This simplifies our life.
 */
#define TILE_WIDTH  32
#define TILE_HEIGHT 32

static VkResult
hk_cmd_bind_map_buffer(struct vk_command_buffer *vk_cmd,
                       struct vk_meta_device *meta, VkBuffer _buffer,
                       void **map_out)
{
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);

   assert(buffer->vk.size < UINT_MAX);
   struct agx_ptr T = hk_pool_alloc(cmd, buffer->vk.size, 16);
   if (unlikely(T.cpu == NULL))
      return VK_ERROR_OUT_OF_POOL_MEMORY;

   assert(buffer->vk.device_address == 0);
   buffer->vk.device_address = T.gpu;
   *map_out = T.cpu;
   return VK_SUCCESS;
}

VkResult
hk_device_init_meta(struct hk_device *dev)
{
   VkResult result = vk_meta_device_init(&dev->vk, &dev->meta);
   if (result != VK_SUCCESS)
      return result;

   dev->meta.use_gs_for_layer = false;
   dev->meta.use_stencil_export = true;
   dev->meta.use_rect_list_pipeline = true;
   dev->meta.cmd_bind_map_buffer = hk_cmd_bind_map_buffer;
   dev->meta.max_bind_map_buffer_size_B = 64 * 1024;

   for (unsigned i = 0; i < VK_META_BUFFER_CHUNK_SIZE_COUNT; ++i) {
      dev->meta.buffer_access.optimal_wg_size[i] = 64;
   }

   return VK_SUCCESS;
}

void
hk_device_finish_meta(struct hk_device *dev)
{
   vk_meta_device_finish(&dev->vk, &dev->meta);
}

struct hk_meta_save {
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
   struct vk_dynamic_graphics_state dynamic;
   struct hk_api_shader *shaders[MESA_SHADER_MESH + 1];
   struct hk_addr_range vb0;
   struct hk_descriptor_set *desc0;
   /* Set 0's address and size, for descriptor-buffer bindings, which have
    * neither a set object nor push descriptors. */
   uint64_t root_set0;
   uint32_t set0_size;
   bool descriptor_buffer0;
   bool push_bound0;
   bool has_push_desc0;
   bool occlusion;
   struct hk_push_descriptor_set push_desc0;
   VkQueryPipelineStatisticFlags pipeline_stats_flags;
   uint8_t push[HK_MAX_PUSH_SIZE];
};

static void
hk_meta_begin(struct hk_cmd_buffer *cmd, struct hk_meta_save *save,
              VkPipelineBindPoint bind_point)
{
   hk_cmd_flush_empty_clears(cmd);
   struct hk_descriptor_state *desc = hk_get_descriptors_state(cmd, bind_point);

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      save->dynamic = cmd->vk.dynamic_graphics_state;
      save->_dynamic_vi = cmd->state.gfx._dynamic_vi;
      save->_dynamic_sl = cmd->state.gfx._dynamic_sl;

      static_assert(sizeof(cmd->state.gfx.shaders) == sizeof(save->shaders));
      memcpy(save->shaders, cmd->state.gfx.shaders, sizeof(save->shaders));

      /* Pause queries */
      save->occlusion = cmd->state.gfx.occlusion.paused;
      cmd->state.gfx.occlusion.paused = true;

      save->pipeline_stats_flags = desc->root.draw.pipeline_stats_flags;
      desc->root.draw.pipeline_stats_flags = 0;
      desc->root_dirty = true;
   } else {
      save->shaders[MESA_SHADER_COMPUTE] = cmd->state.cs.shader;
   }

   save->vb0 = cmd->state.gfx.vb[0];

   save->desc0 = desc->sets[0];
   save->root_set0 = desc->root.sets[0];
   save->set0_size = desc->set_sizes[0];
   save->descriptor_buffer0 = desc->descriptor_buffer_sets & BITFIELD_BIT(0);
   save->push_bound0 = desc->push_bound_sets & BITFIELD_BIT(0);
   save->has_push_desc0 = desc->push[0];
   if (save->has_push_desc0)
      save->push_desc0 = *desc->push[0];

   static_assert(sizeof(save->push) == sizeof(desc->root.push));
   memcpy(save->push, desc->root.push, sizeof(save->push));

   /* Meta operations write attachments with compressed stores and clear
    * metadata; invalidate the per-CB raw cache.
    */
   hk_feedback_invalidate(cmd);
   cmd->in_meta = true;
   cmd->sync_scope = HK_SYNC_TRANSFER;
   /* Its compute work may run ahead of a render kept open for merging. */
   cmd->merge_move_stage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_2_COPY_BIT |
                           VK_PIPELINE_STAGE_2_BLIT_BIT |
                           VK_PIPELINE_STAGE_2_RESOLVE_BIT |
                           VK_PIPELINE_STAGE_2_CLEAR_BIT;
}

static void
hk_meta_init_render(struct hk_cmd_buffer *cmd,
                    struct vk_meta_rendering_info *info)
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;

   *info = (struct vk_meta_rendering_info){
      .samples = MAX2(render->tilebuffer.nr_samples, 1),
      .view_mask = render->view_mask,
      .color_attachment_count = render->color_att_count,
      .depth_attachment_format = render->depth_att.vk_format,
      .stencil_attachment_format = render->stencil_att.vk_format,
   };
   for (uint32_t a = 0; a < render->color_att_count; a++) {
      info->color_attachment_formats[a] = render->color_att[a].vk_format;
      info->color_attachment_write_masks[a] =
         VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
   }
}

static void
hk_meta_end(struct hk_cmd_buffer *cmd, struct hk_meta_save *save,
            VkPipelineBindPoint bind_point)
{
   struct hk_descriptor_state *desc = hk_get_descriptors_state(cmd, bind_point);
   desc->root_dirty = true;

   if (save->descriptor_buffer0) {
      /* Descriptor memory (VK_EXT_descriptor_buffer): a stale push set 0 from
       * an earlier meta operation must not replace it. */
      desc->sets[0] = NULL;
      desc->root.sets[0] = save->root_set0;
      desc->set_sizes[0] = save->set0_size;
      desc->descriptor_buffer_sets |= BITFIELD_BIT(0);
      desc->push_dirty &= ~BITFIELD_BIT(0);
      desc->push_bound_sets &= ~BITFIELD_BIT(0);
   } else if (save->desc0) {
      desc->sets[0] = save->desc0;
      desc->root.sets[0] = hk_descriptor_set_addr(save->desc0);
      desc->push_dirty &= ~BITFIELD_BIT(0);
      desc->push_bound_sets &= ~BITFIELD_BIT(0);
   } else if (save->has_push_desc0) {
      *desc->push[0] = save->push_desc0;
      desc->push_dirty |= BITFIELD_BIT(0);
      if (save->push_bound0)
         desc->push_bound_sets |= BITFIELD_BIT(0);
      else
         desc->push_bound_sets &= ~BITFIELD_BIT(0);
   } else {
      /* Nothing bound: restore the address meta displaced. */
      desc->sets[0] = NULL;
      desc->root.sets[0] = save->root_set0;
      desc->set_sizes[0] = save->set0_size;
      desc->push_dirty &= ~BITFIELD_BIT(0);
      desc->push_bound_sets &= ~BITFIELD_BIT(0);
   }

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      /* Restore the dynamic state */
      assert(save->dynamic.vi == &cmd->state.gfx._dynamic_vi);
      assert(save->dynamic.ms.sample_locations == &cmd->state.gfx._dynamic_sl);
      cmd->vk.dynamic_graphics_state = save->dynamic;
      cmd->state.gfx._dynamic_vi = save->_dynamic_vi;
      cmd->state.gfx._dynamic_sl = save->_dynamic_sl;
      memcpy(cmd->vk.dynamic_graphics_state.dirty,
             cmd->vk.dynamic_graphics_state.set,
             sizeof(cmd->vk.dynamic_graphics_state.set));

      for (uint32_t stage = 0; stage < ARRAY_SIZE(save->shaders); stage++) {
         hk_cmd_bind_graphics_shader(cmd, stage, save->shaders[stage]);
      }

      hk_cmd_bind_vertex_buffer(cmd, 0, save->vb0);

      /* Restore queries */
      cmd->state.gfx.occlusion.paused = save->occlusion;

      desc->root.draw.pipeline_stats_flags = save->pipeline_stats_flags;
      desc->root_dirty = true;
   } else {
      hk_cmd_bind_compute_shader(cmd, save->shaders[MESA_SHADER_COMPUTE]);
   }

   memcpy(desc->root.push, save->push, sizeof(save->push));
   cmd->in_meta = false;
   cmd->sync_scope = 0;
   cmd->merge_move_stage = 0;
}

static inline struct vk_meta_copy_image_properties
hk_meta_copy_get_image_properties(struct hk_image *img);

static bool
hk_meta_decompress_hit(struct hk_cmd_buffer *cmd, const struct hk_image *image,
                       unsigned plane, unsigned level, unsigned layer,
                       UNUSED bool discard_contents)
{
   bool hit = hk_feedback_is_raw(cmd, image, plane, level, layer);
   if (unlikely(hk_cpu_level)) {
      cmd->feedback_stats.calls++;
      if (hit) {
         cmd->feedback_stats.hits++;
      } else {
         cmd->feedback_stats.misses++;
         cmd->feedback_stats.bytes +=
            hk_feedback_decompress_bytes(image, plane, level, discard_contents);
      }
   }
   return hit;
}

/* Decompress a single-sample 2D compressed plane in place with a single CDM
 * dispatch. When discard_contents is true (complete-area LOAD_OP_CLEAR or
 * DONT_CARE), skip pixel traffic and reset only the compression metadata.
 * Otherwise dispatch libagx_decompress, which loads the 8-byte tile metadata
 * word first and early-exits on already-uncompressed tiles with zero pixel
 * reads or writes. Integer channel aliases avoid sRGB/SNORM/float conversion
 * and cover depth (R32_UINT) and stencil (R8_UINT) planes uniformly.
 */
static enum hk_feedback_decompress_result
hk_meta_decompress(struct hk_cmd_buffer *cmd, struct hk_image *image,
                   unsigned plane, unsigned level, unsigned layer,
                   bool discard_contents)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct ail_layout *layout = &image->planes[plane].layout;
   if (!ail_is_level_logically_compressed(layout, level))
      return hk_feedback_mark_raw(cmd, image, plane, level, layer)
                ? HK_FEEDBACK_HIT
                : HK_FEEDBACK_ERR;

   hk_cmd_render_merge_flush(cmd);
   hk_cmd_buffer_end_compute(cmd);
   hk_cmd_sync_barrier(
      cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
      discard_contents
         ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
         : (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT));

   uint64_t base_addr = hk_image_base_address(image, plane);
   uint64_t start = layout->level_offsets_compressed_B[level];
   uint64_t mode = ail_tile_mode_uncompressed(layout->format);
   uint64_t meta_addr = base_addr + layout->metadata_offset_B +
                        layer * layout->compression_layer_stride_B + start;

   if (discard_contents) {
      uint64_t end = level + 1 < layout->levels &&
                       ail_is_level_allocated_compressed(layout, level + 1)
                        ? layout->level_offsets_compressed_B[level + 1]
                        : layout->compression_layer_stride_B;
      assert(end >= start && (end - start) % 16 == 0);
      assert(meta_addr % 16 == 0);
      libagx_fill_uint4(cmd, agx_1d((end - start) / 16), AGX_BARRIER_ALL,
                        meta_addr, 0, mode, mode >> 32, mode, mode >> 32);
   } else {
      enum pipe_format raw_pf = hk_feedback_plane_raw_format(image, plane);
      assert(raw_pf != PIPE_FORMAT_NONE);
      struct agx_ptr descs =
         hk_pool_usc_alloc(cmd, 2 * AGX_APPLE9_TEXTURE_TABLE_STRIDE, 64);
      if (!descs.cpu)
         return HK_FEEDBACK_ERR;

      uint64_t layer_base = base_addr + ail_get_layer_offset_B(layout, layer);
      const struct util_format_description *fdesc =
         util_format_description(raw_pf);
      struct agx_apple9_texture_desc tdesc = {
         .dimension = AGX_TEXTURE_DIMENSION_2D,
         .layout = agx_translate_layout(layout->tiling),
         .channels = ail_pixel_format[raw_pf].channels,
         .type = ail_pixel_format[raw_pf].type,
         .address = layer_base,
         .width = layout->width_px,
         .height = layout->height_px,
         .depth = 1,
         .samples = 1,
         .first_level = level,
         .last_level = layout->levels - 1,
         .unk_mipmapped = layout->levels > 1,
         .compressed = true,
         .acceleration_buffer = base_addr + layout->metadata_offset_B +
                                layer * layout->compression_layer_stride_B,
         .page_aligned_layers = layout->page_aligned_layers,
      };
      for (unsigned c = 0; c < 4; ++c)
         tdesc.swizzle[c] = agx_channel_from_pipe(fdesc->swizzle[c]);

      struct ail_layout store_layout = *layout;
      store_layout.compressed = false;
      if (!agx_apple9_pack_texture(descs.cpu, &tdesc) ||
          !agx_apple9_pack_pbe((uint8_t *)descs.cpu +
                                  AGX_APPLE9_TEXTURE_TABLE_STRIDE,
                               raw_pf, &store_layout, layer_base, 0, level, 1,
                               false, AGX_TEXTURE_DIMENSION_2D)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return HK_FEEDBACK_ERR;
      }

      uint32_t tex_index =
         (uint32_t)((descs.gpu - dev->dev.shader_base) /
                    AGX_APPLE9_TEXTURE_TABLE_STRIDE);
      uint32_t pbe_index = tex_index + 1;
      uint16_t width_tl = ail_metadata_width_tl(layout, level);
      uint16_t height_tl = ail_metadata_height_tl(layout, level);
      uint16_t width_px = u_minify(layout->width_px, level);
      uint16_t height_px = u_minify(layout->height_px, level);
      uint32_t meta_layer_stride_tl = layout->compression_layer_stride_B / 8;

      libagx_decompress(cmd, agx_3d(width_tl * 32, height_tl, 1),
                        AGX_BARRIER_ALL, meta_addr, mode, tex_index, pbe_index,
                        meta_layer_stride_tl, width_tl, height_tl, width_px,
                        height_px);
   }
   if (cmd->current_cs.cs)
      cmd->current_cs.cs->feedback_decompression = true;
   hk_cmd_buffer_end_compute(cmd);
   hk_cmd_sync_barrier(
      cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
   if (vk_command_buffer_has_error(&cmd->vk))
      return HK_FEEDBACK_ERR;
   hk_feedback_note_decompress(image, plane);
   return hk_feedback_mark_raw(cmd, image, plane, level, layer)
             ? HK_FEEDBACK_DECOMPRESSED
             : HK_FEEDBACK_ERR;
}

enum hk_feedback_decompress_result
hk_meta_decompress_view(struct hk_cmd_buffer *cmd,
                        const struct hk_image_view *view,
                        VkImageAspectFlagBits aspect, unsigned layer,
                        bool discard_contents)
{
   struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
   unsigned plane = aspect == VK_IMAGE_ASPECT_COLOR_BIT
                       ? view->planes[0].image_plane
                       : hk_image_aspects_to_plane(image, aspect);
   unsigned level = view->vk.base_mip_level;
   if (hk_meta_decompress_hit(cmd, image, plane, level, layer, discard_contents))
      return HK_FEEDBACK_HIT;
   return hk_meta_decompress(cmd, image, plane, level, layer, discard_contents);
}

#define BINDING_OUTPUT 0
#define BINDING_INPUT  1

static VkFormat
aspect_format(VkFormat fmt, VkImageAspectFlags aspect)
{
   bool depth = (aspect & VK_IMAGE_ASPECT_DEPTH_BIT);
   bool stencil = (aspect & VK_IMAGE_ASPECT_STENCIL_BIT);

   assert(!(depth && stencil));

   switch (fmt) {
   case VK_FORMAT_D32_SFLOAT:
      return VK_FORMAT_R32_SFLOAT;
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return stencil ? VK_FORMAT_R8_UINT : VK_FORMAT_R32_SFLOAT;
   case VK_FORMAT_D16_UNORM:
      return VK_FORMAT_R16_UNORM;
   case VK_FORMAT_S8_UINT:
      return VK_FORMAT_R8_UINT;
   case VK_FORMAT_D16_UNORM_S8_UINT:
      return stencil ? VK_FORMAT_R8_UINT : VK_FORMAT_R16_UNORM;
   default:
      break;
   }

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(fmt);

   if (ycbcr_info) {
      switch (aspect) {
      case VK_IMAGE_ASPECT_PLANE_0_BIT:
         return ycbcr_info->planes[0].format;
      case VK_IMAGE_ASPECT_PLANE_1_BIT:
         return ycbcr_info->planes[1].format;
      case VK_IMAGE_ASPECT_PLANE_2_BIT:
         return ycbcr_info->planes[2].format;
      default:
         UNREACHABLE("invalid ycbcr aspect");
      }
   }

   return fmt;
}

/*
 * Canonicalize formats to simplify the copies. The returned format must in the
 * same compression class, and should roundtrip lossless (minifloat formats are
 * the unfortunate exception).
 */
static enum pipe_format
canonical_format_pipe(enum pipe_format fmt)
{
   assert(ail_is_valid_pixel_format(fmt));

   if (util_format_is_compressed(fmt)) {
      unsigned size_B = util_format_get_blocksize(fmt);
      assert(size_B == 8 || size_B == 16);

      return size_B == 16 ? PIPE_FORMAT_R32G32B32A32_UINT
                          : PIPE_FORMAT_R32G32_UINT;
   }

#define CASE(x, y) [AGX_CHANNELS_##x] = PIPE_FORMAT_##y
   /* clang-format off */
   static enum pipe_format map[] = {
      CASE(R8,           R8_UINT),
      CASE(R16,          R16_UNORM /* XXX: Hack for Z16 copies */),
      CASE(R8G8,         R8G8_UINT),
      CASE(R5G6B5,       R5G6B5_UNORM),
      CASE(R4G4B4A4,     R4G4B4A4_UNORM),
      CASE(A1R5G5B5,     A1R5G5B5_UNORM),
      CASE(R5G5B5A1,     B5G5R5A1_UNORM),
      CASE(R32,          R32_UINT),
      CASE(R16G16,       R16G16_UINT),
      CASE(R11G11B10,    R11G11B10_FLOAT),
      CASE(R10G10B10A2,  R10G10B10A2_UNORM),
      CASE(R9G9B9E5,     R32_UINT),
      CASE(R8G8B8A8,     R8G8B8A8_UINT),
      CASE(R32G32,       R32G32_UINT),
      CASE(R16G16B16A16, R16G16B16A16_UINT),
      CASE(R32G32B32A32, R32G32B32A32_UINT),
   };
   /* clang-format on */
#undef CASE

   enum agx_channels channels = ail_pixel_format[fmt].channels;
   assert(channels < ARRAY_SIZE(map) && "all valid channels handled");
   assert(map[channels] != PIPE_FORMAT_NONE && "all valid channels handled");
   return map[channels];
}

static VkFormat
canonical_format(VkFormat fmt)
{
   return vk_format_from_pipe_format(
      canonical_format_pipe(hk_format_to_pipe_format(fmt)));
}

enum copy_type {
   BUF2IMG,
   IMG2BUF,
   IMG2IMG,
};

struct vk_meta_push_data {
   uint64_t buffer;

   uint64_t row_extent;
   uint64_t slice_or_layer_extent;

   int32_t src_offset_el[4];
   int32_t dst_offset_el[4];
   uint32_t grid_el[3];
} PACKED;

#define get_push(b, name)                                                      \
   nir_load_push_constant(                                                     \
      b, 1, sizeof(((struct vk_meta_push_data *)0)->name) * 8,                 \
      nir_imm_int(b, offsetof(struct vk_meta_push_data, name)))

struct vk_meta_image_copy_key {
   enum vk_meta_object_key_type key_type;
   enum copy_type type;
   enum pipe_format src_format, dst_format;
   unsigned block_size;
   unsigned nr_samples;
   bool src_linear, dst_linear;
};

static nir_def *
linearize_coords(nir_builder *b, nir_def *coord,
                 const struct vk_meta_image_copy_key *key)
{
   assert(key->nr_samples == 1 && "buffer<-->image copies not multisampled");

   nir_def *row_extent = get_push(b, row_extent);
   nir_def *slice_or_layer_extent = get_push(b, slice_or_layer_extent);
   nir_def *x = nir_u2u64(b, nir_channel(b, coord, 0));
   nir_def *y = nir_u2u64(b, nir_channel(b, coord, 1));
   nir_def *z_or_layer = nir_u2u64(b, nir_channel(b, coord, 2));

   nir_def *v = nir_imul_imm(b, x, key->block_size);

   v = nir_iadd(b, v, nir_imul(b, y, row_extent));
   v = nir_iadd(b, v, nir_imul(b, z_or_layer, slice_or_layer_extent));

   return v;
}

static nir_def *
load_store_formatted(nir_builder *b, nir_def *base, nir_def *byte_offset,
                     nir_def *value, enum pipe_format format)
{
   if (util_format_is_depth_or_stencil(format))
      format = canonical_format_pipe(format);

   unsigned blocksize_B = util_format_get_blocksize(format);
   nir_def *addr = nir_iadd(b, base, byte_offset);

   if (value) {
      nir_def *raw = nir_format_pack_rgba(b, format, value);

      if (blocksize_B <= 4) {
         assert(raw->num_components == 1);
         raw = nir_u2uN(b, raw, blocksize_B * 8);
      } else {
         assert(raw->bit_size == 32);
         raw = nir_trim_vector(b, raw, blocksize_B / 4);
      }

      nir_store_global(b, raw, addr, .align_mul = blocksize_B);
      return NULL;
   } else {
      nir_def *raw = nir_load_global(b, DIV_ROUND_UP(blocksize_B, 4),
                                     MIN2(32, blocksize_B * 8), addr,
                                     .align_mul = blocksize_B);

      return nir_format_unpack_rgba(b, raw, format);
   }
}

static nir_shader *
build_image_copy_shader(const struct vk_meta_image_copy_key *key)
{
   nir_builder build =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "hk-meta-copy");

   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = TILE_WIDTH;
   b->shader->info.workgroup_size[1] = TILE_HEIGHT;

   bool src_is_buf = key->type == BUF2IMG;
   bool dst_is_buf = key->type == IMG2BUF;

   bool msaa = key->nr_samples > 1;
   enum glsl_sampler_dim dim_2d =
      msaa ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D;
   enum glsl_sampler_dim dim_src = src_is_buf ? GLSL_SAMPLER_DIM_BUF : dim_2d;
   enum glsl_sampler_dim dim_dst = dst_is_buf ? GLSL_SAMPLER_DIM_BUF : dim_2d;
   bool src_array = !src_is_buf && !key->src_linear;
   bool dst_array = !dst_is_buf && !key->dst_linear;

   const struct glsl_type *texture_type =
      glsl_image_type(dim_src, src_array, GLSL_TYPE_UINT);

   const struct glsl_type *image_type =
      glsl_image_type(dim_dst, dst_array, GLSL_TYPE_UINT);

   nir_variable *texture =
      nir_variable_create(b->shader, nir_var_image, texture_type, "source");
   nir_variable *image =
      nir_variable_create(b->shader, nir_var_image, image_type, "dest");

   image->data.descriptor_set = 0;
   image->data.binding = BINDING_OUTPUT;
   image->data.access = ACCESS_NON_READABLE;
   image->data.image.format = key->dst_format;

   texture->data.descriptor_set = 0;
   texture->data.binding = BINDING_INPUT;
   texture->data.image.format = key->src_format;
   texture->data.access = ACCESS_NON_WRITEABLE;

   /* Grab the offset vectors */
   nir_def *src_offset_el = nir_load_push_constant(
      b, 3, 32,
      nir_imm_int(b, offsetof(struct vk_meta_push_data, src_offset_el)));

   nir_def *dst_offset_el = nir_load_push_constant(
      b, 3, 32,
      nir_imm_int(b, offsetof(struct vk_meta_push_data, dst_offset_el)));

   nir_def *grid_2d_el = nir_load_push_constant(
      b, 2, 32, nir_imm_int(b, offsetof(struct vk_meta_push_data, grid_el)));

   /* We're done setting up variables, do the copy */
   nir_def *coord = nir_load_global_invocation_id(b, 32);

   nir_def *src_coord = src_is_buf ? coord : nir_iadd(b, coord, src_offset_el);
   nir_def *dst_coord = dst_is_buf ? coord : nir_iadd(b, coord, dst_offset_el);

   nir_def *image_deref = &nir_build_deref_var(b, image)->def;

   nir_def *coord_2d_el = nir_trim_vector(b, coord, 2);
   nir_def *in_bounds = nir_ult(b, coord_2d_el, grid_2d_el);

   /* Special case handle buffer indexing */
   if (dst_is_buf) {
      dst_coord = linearize_coords(b, dst_coord, key);
   } else if (src_is_buf) {
      src_coord = linearize_coords(b, src_coord, key);
   }

   for (unsigned s = 0; s < key->nr_samples; ++s) {
      nir_def *ms_index = nir_imm_int(b, s);

      nir_push_if(b, nir_ball(b, in_bounds));
      {
         nir_deref_instr *deref = nir_build_deref_var(b, texture);
         nir_def *value1;

         if (src_is_buf) {
            value1 = load_store_formatted(b, get_push(b, buffer), src_coord,
                                          NULL, key->dst_format);
         } else {
            nir_alu_type src_type = util_format_is_pure_uint(key->src_format)
               ? nir_type_uint32 : nir_type_float32;
            value1 = nir_image_deref_load(
               b, 4, 32, &deref->def, nir_pad_vec4(b, src_coord), ms_index,
               nir_imm_int(b, 0), .image_dim = dim_src,
               .image_array = src_array, .format = key->src_format,
               .access = ACCESS_NON_WRITEABLE, .dest_type = src_type);

            /* Munge according to the implicit conversions so we get a bit copy */
            if (key->src_format != key->dst_format) {
               nir_def *packed =
                  nir_format_pack_rgba(b, key->src_format, value1);

               value1 = nir_format_unpack_rgba(b, packed, key->dst_format);
            }
         }

         if (dst_is_buf) {
            load_store_formatted(b, get_push(b, buffer), dst_coord, value1,
                                 key->dst_format);
         } else {
            nir_alu_type dst_type = util_format_is_pure_uint(key->dst_format)
               ? nir_type_uint32 : nir_type_float32;
            nir_image_deref_store(b, image_deref, nir_pad_vec4(b, dst_coord),
                                  ms_index, value1, nir_imm_int(b, 0),
                                  .image_dim = dim_dst,
                                  .image_array = dst_array,
                                  .format = key->dst_format,
                                  .src_type = dst_type);
         }
      }
      nir_pop_if(b, NULL);
   }

   return b->shader;
}

static VkResult
get_image_copy_descriptor_set_layout(struct vk_device *device,
                                     struct vk_meta_device *meta,
                                     VkDescriptorSetLayout *layout_out,
                                     enum copy_type type)
{
   const char *keys[] = {
      [IMG2BUF] = "vk-meta-copy-image-to-buffer-descriptor-set-layout",
      [BUF2IMG] = "vk-meta-copy-buffer-to-image-descriptor-set-layout",
      [IMG2IMG] = "vk-meta-copy-image-to-image-descriptor-set-layout",
   };

   VkDescriptorSetLayout from_cache = vk_meta_lookup_descriptor_set_layout(
      meta, keys[type], strlen(keys[type]));
   if (from_cache != VK_NULL_HANDLE) {
      *layout_out = from_cache;
      return VK_SUCCESS;
   }

   const VkDescriptorSetLayoutBinding bindings[] = {
      {
         .binding = BINDING_OUTPUT,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = BINDING_INPUT,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };

   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };

   return vk_meta_create_descriptor_set_layout(device, meta, &info, keys[type],
                                               strlen(keys[type]), layout_out);
}

static VkResult
get_image_copy_pipeline_layout(struct vk_device *device,
                               struct vk_meta_device *meta,
                               struct vk_meta_image_copy_key *key,
                               VkDescriptorSetLayout set_layout,
                               VkPipelineLayout *layout_out,
                               enum copy_type type)
{
   /* Software image addressing only needs the texel byte size. Copy raw
    * integer bits to preserve noncanonical shared-exponent encodings and
    * floating-point NaN payloads through all transfer directions. */
   enum pipe_format raw;
   switch (key->block_size) {
   case 1: raw = PIPE_FORMAT_R8_UINT; break;
   case 2: raw = PIPE_FORMAT_R16_UINT; break;
   case 4: raw = PIPE_FORMAT_R32_UINT; break;
   case 8: raw = PIPE_FORMAT_R32G32_UINT; break;
   case 16: raw = PIPE_FORMAT_R32G32B32A32_UINT; break;
   default: raw = PIPE_FORMAT_NONE; break;
   }
   if (raw != PIPE_FORMAT_NONE)
      key->src_format = key->dst_format = raw;

   const char *keys[] = {
      [IMG2BUF] = "vk-meta-copy-image-to-buffer-pipeline-layout",
      [BUF2IMG] = "vk-meta-copy-buffer-to-image-pipeline-layout",
      [IMG2IMG] = "vk-meta-copy-image-to-image-pipeline-layout",
   };

   VkPipelineLayout from_cache =
      vk_meta_lookup_pipeline_layout(meta, keys[type], strlen(keys[type]));
   if (from_cache != VK_NULL_HANDLE) {
      *layout_out = from_cache;
      return VK_SUCCESS;
   }

   VkPipelineLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };

   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = sizeof(struct vk_meta_push_data),
   };

   info.pushConstantRangeCount = 1;
   info.pPushConstantRanges = &push_range;

   return vk_meta_create_pipeline_layout(device, meta, &info, keys[type],
                                         strlen(keys[type]), layout_out);
}

static VkResult
get_image_copy_pipeline(struct vk_device *device, struct vk_meta_device *meta,
                        const struct vk_meta_image_copy_key *key,
                        VkPipelineLayout layout, VkPipeline *pipeline_out)
{
   VkPipeline from_cache = vk_meta_lookup_pipeline(meta, key, sizeof(*key));
   if (from_cache != VK_NULL_HANDLE) {
      *pipeline_out = from_cache;
      return VK_SUCCESS;
   }

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_image_copy_shader(key),
   };
   const VkPipelineShaderStageCreateInfo cs_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &nir_info,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .pName = "main",
   };

   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = cs_info,
      .layout = layout,
   };

   VkResult result = vk_meta_create_compute_pipeline(
      device, meta, &info, key, sizeof(*key), pipeline_out);
   ralloc_free(nir_info.nir);

   return result;
}

static void
hk_meta_copy_image_to_buffer2(struct vk_command_buffer *cmd,
                              struct vk_meta_device *meta,
                              const VkCopyImageToBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(vk_image, image, pCopyBufferInfo->srcImage);
   VK_FROM_HANDLE(vk_image, src_image, pCopyBufferInfo->srcImage);
   VK_FROM_HANDLE(hk_buffer, buffer, pCopyBufferInfo->dstBuffer);

   struct vk_device *device = cmd->base.device;
   const struct vk_device_dispatch_table *disp = &device->dispatch_table;

   VkResult result;

   VkDescriptorSetLayout set_layout;
   result =
      get_image_copy_descriptor_set_layout(device, meta, &set_layout, IMG2BUF);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(cmd, result);
      return;
   }

   bool per_layer =
      util_format_is_compressed(hk_format_to_pipe_format(image->format));

   for (unsigned i = 0; i < pCopyBufferInfo->regionCount; ++i) {
      const VkBufferImageCopy2 *region = &pCopyBufferInfo->pRegions[i];

      unsigned layers = MAX2(region->imageExtent.depth,
                             vk_image_subresource_layer_count(
                                src_image, &region->imageSubresource));
      unsigned layer_iters = per_layer ? layers : 1;

      for (unsigned layer_offs = 0; layer_offs < layer_iters; ++layer_offs) {

         VkImageAspectFlags aspect = region->imageSubresource.aspectMask;
         VkFormat aspect_fmt = aspect_format(image->format, aspect);
         VkFormat canonical = canonical_format(aspect_fmt);

         uint32_t blocksize_B =
            util_format_get_blocksize(hk_format_to_pipe_format(canonical));

         enum pipe_format p_format = hk_format_to_pipe_format(image->format);

         uint64_t row_extent =
            (uint64_t)util_format_get_nblocksx(
               p_format,
               MAX2(region->bufferRowLength, region->imageExtent.width)) *
            blocksize_B;
         uint64_t slice_extent =
            (uint64_t)util_format_get_nblocksy(
               p_format,
               MAX2(region->bufferImageHeight, region->imageExtent.height)) *
            row_extent;
         uint64_t layer_extent =
            (uint64_t)util_format_get_nblocksz(p_format,
                                               region->imageExtent.depth) *
            slice_extent;

         bool is_3d = region->imageExtent.depth > 1;

         struct hk_image *hk_img = container_of(image, struct hk_image, vk);
         uint8_t src_plane = hk_image_aspects_to_plane(hk_img, aspect);
         bool src_linear =
            hk_img->planes[src_plane].layout.tiling == AIL_TILING_LINEAR &&
            image->image_type != VK_IMAGE_TYPE_3D;
         struct vk_meta_image_copy_key key = {
            .key_type = VK_META_OBJECT_KEY_COPY_IMAGE_TO_BUFFER,
            .type = IMG2BUF,
            .block_size = blocksize_B,
            .nr_samples = image->samples,
            .src_format = hk_format_to_pipe_format(canonical),
            .dst_format = hk_format_to_pipe_format(canonical),
            .src_linear = src_linear,
         };

         VkPipelineLayout pipeline_layout;
         result = get_image_copy_pipeline_layout(device, meta, &key, set_layout,
                                                 &pipeline_layout, IMG2BUF);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(cmd, result);
            return;
         }

         VkImageView src_view;
         const VkImageViewUsageCreateInfo src_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         };
         const VkImageViewCreateInfo src_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &src_view_usage,
            .image = pCopyBufferInfo->srcImage,
            .viewType = src_linear ? VK_IMAGE_VIEW_TYPE_2D
                                   : VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            .format = vk_format_from_pipe_format(key.src_format),
            .subresourceRange =
               {
                  .aspectMask = region->imageSubresource.aspectMask,
                  .baseMipLevel = region->imageSubresource.mipLevel,
                  .baseArrayLayer =
                     MAX2(region->imageOffset.z,
                          region->imageSubresource.baseArrayLayer) +
                     layer_offs,
                  .layerCount = per_layer ? 1 : layers,
                  .levelCount = 1,
               },
         };

         result =
            vk_meta_create_image_view(cmd, meta, &src_view_info, &src_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(cmd, result);
            return;
         }

         VkDescriptorImageInfo src_info = {
            .imageLayout = pCopyBufferInfo->srcImageLayout,
            .imageView = src_view,
         };

         VkWriteDescriptorSet desc_write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = 0,
            .dstBinding = BINDING_INPUT,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1,
            .pImageInfo = &src_info,
         };

         disp->CmdPushDescriptorSetKHR(vk_command_buffer_to_handle(cmd),
                                       VK_PIPELINE_BIND_POINT_COMPUTE,
                                       pipeline_layout, 0, 1, &desc_write);

         VkPipeline pipeline;
         result = get_image_copy_pipeline(device, meta, &key, pipeline_layout,
                                          &pipeline);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(cmd, result);
            return;
         }

         disp->CmdBindPipeline(vk_command_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

         enum pipe_format p_src_fmt =
            hk_format_to_pipe_format(src_image->format);

         struct vk_meta_push_data push = {
            .buffer = hk_buffer_address_rw(buffer, region->bufferOffset),
            .row_extent = row_extent,
            .slice_or_layer_extent = is_3d ? slice_extent : layer_extent,

            .src_offset_el[0] =
               util_format_get_nblocksx(p_src_fmt, region->imageOffset.x),
            .src_offset_el[1] =
               util_format_get_nblocksy(p_src_fmt, region->imageOffset.y),

            .grid_el[0] =
               util_format_get_nblocksx(p_format, region->imageExtent.width),
            .grid_el[1] =
               util_format_get_nblocksy(p_format, region->imageExtent.height),
            .grid_el[2] = per_layer ? 1 : layers,
         };

         push.buffer += push.slice_or_layer_extent * layer_offs;

         disp->CmdPushConstants(vk_command_buffer_to_handle(cmd),
                                pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                sizeof(push), &push);

         disp->CmdDispatch(vk_command_buffer_to_handle(cmd),
                           DIV_ROUND_UP(push.grid_el[0], 32),
                           DIV_ROUND_UP(push.grid_el[1], 32), push.grid_el[2]);
      }
   }
}

static void
hk_meta_dispatch_to_image(struct vk_command_buffer *cmd,
                          const struct vk_device_dispatch_table *disp,
                          VkPipelineLayout pipeline_layout,
                          struct vk_meta_push_data *push, VkOffset3D offset,
                          VkExtent3D extent, bool per_layer, unsigned layers,
                          enum pipe_format p_dst_fmt, enum pipe_format p_format)
{
   push->dst_offset_el[0] = util_format_get_nblocksx(p_dst_fmt, offset.x);
   push->dst_offset_el[1] = util_format_get_nblocksy(p_dst_fmt, offset.y);
   push->dst_offset_el[2] = 0;

   push->grid_el[0] = util_format_get_nblocksx(p_format, extent.width);
   push->grid_el[1] = util_format_get_nblocksy(p_format, extent.height);
   push->grid_el[2] = per_layer ? 1 : layers;

   unsigned w_el = util_format_get_nblocksx(p_format, extent.width);
   unsigned h_el = util_format_get_nblocksy(p_format, extent.height);

   /* Expand the grid so destinations are in tiles */
   unsigned expanded_x0 = push->dst_offset_el[0] & ~(TILE_WIDTH - 1);
   unsigned expanded_y0 = push->dst_offset_el[1] & ~(TILE_HEIGHT - 1);
   unsigned expanded_x1 = align(push->dst_offset_el[0] + w_el, TILE_WIDTH);
   unsigned expanded_y1 = align(push->dst_offset_el[1] + h_el, TILE_HEIGHT);

   /* TODO: clamp to the destination size to save some redundant threads? */

   disp->CmdPushConstants(vk_command_buffer_to_handle(cmd), pipeline_layout,
                          VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(*push), push);

   disp->CmdDispatch(vk_command_buffer_to_handle(cmd),
                     (expanded_x1 - expanded_x0) / TILE_WIDTH,
                     (expanded_y1 - expanded_y0) / TILE_HEIGHT,
                     push->grid_el[2]);
}

static void
hk_meta_copy_buffer_to_image2(struct vk_command_buffer *cmd,
                              struct vk_meta_device *meta,
                              const struct VkCopyBufferToImageInfo2 *info)
{
   VK_FROM_HANDLE(vk_image, image, info->dstImage);
   VK_FROM_HANDLE(hk_buffer, buffer, info->srcBuffer);

   struct vk_device *device = cmd->base.device;
   const struct vk_device_dispatch_table *disp = &device->dispatch_table;

   VkDescriptorSetLayout set_layout;
   VkResult result =
      get_image_copy_descriptor_set_layout(device, meta, &set_layout, BUF2IMG);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(cmd, result);
      return;
   }

   bool per_layer =
      util_format_is_compressed(hk_format_to_pipe_format(image->format));

   for (unsigned r = 0; r < info->regionCount; ++r) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];

      unsigned layers = MAX2(
         region->imageExtent.depth,
         vk_image_subresource_layer_count(image, &region->imageSubresource));
      unsigned layer_iters = per_layer ? layers : 1;

      for (unsigned layer_offs = 0; layer_offs < layer_iters; ++layer_offs) {
         VkImageAspectFlags aspect = region->imageSubresource.aspectMask;
         VkFormat aspect_fmt = aspect_format(image->format, aspect);
         VkFormat canonical = canonical_format(aspect_fmt);
         enum pipe_format p_format = hk_format_to_pipe_format(aspect_fmt);
         uint32_t blocksize_B = util_format_get_blocksize(p_format);
         bool is_3d = region->imageExtent.depth > 1;

         struct hk_image *hk_img = container_of(image, struct hk_image, vk);
         uint8_t dst_plane = hk_image_aspects_to_plane(hk_img, aspect);
         bool dst_linear =
            hk_img->planes[dst_plane].layout.tiling == AIL_TILING_LINEAR &&
            image->image_type != VK_IMAGE_TYPE_3D;
         struct vk_meta_image_copy_key key = {
            .key_type = VK_META_OBJECT_KEY_COPY_IMAGE_TO_BUFFER,
            .type = BUF2IMG,
            .block_size = blocksize_B,
            .nr_samples = image->samples,
            .src_format = hk_format_to_pipe_format(canonical),
            .dst_format = canonical_format_pipe(
               hk_format_to_pipe_format(aspect_format(image->format, aspect))),
            .dst_linear = dst_linear,
         };

         VkPipelineLayout pipeline_layout;
         result = get_image_copy_pipeline_layout(device, meta, &key, set_layout,
                                                 &pipeline_layout, BUF2IMG);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(cmd, result);
            return;
         }

         uint64_t row_extent =
            (uint64_t)util_format_get_nblocksx(
               p_format,
               MAX2(region->bufferRowLength, region->imageExtent.width)) *
            blocksize_B;
         uint64_t slice_extent =
            (uint64_t)util_format_get_nblocksy(
               p_format,
               MAX2(region->bufferImageHeight, region->imageExtent.height)) *
            row_extent;
         uint64_t layer_extent =
            (uint64_t)util_format_get_nblocksz(p_format,
                                               region->imageExtent.depth) *
            slice_extent;

         VkImageView dst_view;
         const VkImageViewUsageCreateInfo dst_view_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         };
         const VkImageViewCreateInfo dst_view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .pNext = &dst_view_usage,
            .image = info->dstImage,
            .viewType = dst_linear ? VK_IMAGE_VIEW_TYPE_2D
                                   : VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            .format = vk_format_from_pipe_format(key.dst_format),
            .subresourceRange =
               {
                  .aspectMask = region->imageSubresource.aspectMask,
                  .baseMipLevel = region->imageSubresource.mipLevel,
                  .baseArrayLayer =
                     MAX2(region->imageOffset.z,
                          region->imageSubresource.baseArrayLayer) +
                     layer_offs,
                  .layerCount = per_layer ? 1 : layers,
                  .levelCount = 1,
               },
         };

         result =
            vk_meta_create_image_view(cmd, meta, &dst_view_info, &dst_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(cmd, result);
            return;
         }

         const VkDescriptorImageInfo dst_info = {
            .imageView = dst_view,
            .imageLayout = info->dstImageLayout,
         };

         VkWriteDescriptorSet desc_write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = 0,
            .dstBinding = BINDING_OUTPUT,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1,
            .pImageInfo = &dst_info,
         };

         disp->CmdPushDescriptorSetKHR(vk_command_buffer_to_handle(cmd),
                                       VK_PIPELINE_BIND_POINT_COMPUTE,
                                       pipeline_layout, 0, 1, &desc_write);

         VkPipeline pipeline;
         result = get_image_copy_pipeline(device, meta, &key, pipeline_layout,
                                          &pipeline);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(cmd, result);
            return;
         }

         disp->CmdBindPipeline(vk_command_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

         struct vk_meta_push_data push = {
            .buffer = hk_buffer_address_ro(buffer, region->bufferOffset),
            .row_extent = row_extent,
            .slice_or_layer_extent = is_3d ? slice_extent : layer_extent,
         };

         push.buffer += push.slice_or_layer_extent * layer_offs;

         hk_meta_dispatch_to_image(cmd, disp, pipeline_layout, &push,
                                   region->imageOffset, region->imageExtent,
                                   per_layer, layers, p_format, p_format);
      }
   }
}

static void
hk_meta_copy_image2(struct vk_command_buffer *cmd, struct vk_meta_device *meta,
                    const struct VkCopyImageInfo2 *info)
{
   VK_FROM_HANDLE(vk_image, src_image, info->srcImage);
   VK_FROM_HANDLE(vk_image, dst_image, info->dstImage);

   struct vk_device *device = cmd->base.device;
   const struct vk_device_dispatch_table *disp = &device->dispatch_table;

   VkDescriptorSetLayout set_layout;
   VkResult result =
      get_image_copy_descriptor_set_layout(device, meta, &set_layout, IMG2IMG);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(cmd, result);
      return;
   }

   bool per_layer =
      util_format_is_compressed(hk_format_to_pipe_format(src_image->format)) ||
      util_format_is_compressed(hk_format_to_pipe_format(dst_image->format));

   for (unsigned r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];

      unsigned layers = MAX2(
         vk_image_subresource_layer_count(src_image, &region->srcSubresource),
         region->extent.depth);
      unsigned layer_iters = per_layer ? layers : 1;

      for (unsigned layer_offs = 0; layer_offs < layer_iters; ++layer_offs) {
         u_foreach_bit(aspect, region->srcSubresource.aspectMask) {
            /* We use the source format throughout for consistent scaling with
             * compressed<-->uncompressed copies, where the extents are defined
             * to follow the source.
             */
            VkFormat aspect_fmt = aspect_format(src_image->format, 1 << aspect);
            VkFormat canonical = canonical_format(aspect_fmt);
            uint32_t blocksize_B =
               util_format_get_blocksize(hk_format_to_pipe_format(canonical));

            bool use_dst_aspect_mask =
               vk_format_get_ycbcr_info(dst_image->format) ||
               vk_format_get_ycbcr_info(src_image->format) ||
               (vk_format_is_depth_or_stencil(dst_image->format) &&
                !vk_format_is_depth_or_stencil(src_image->format));

            VkImageAspectFlagBits dst_aspect_mask =
               use_dst_aspect_mask ? region->dstSubresource.aspectMask
                                   : (1 << aspect);

            struct hk_image *hk_src = container_of(src_image, struct hk_image, vk);
            struct hk_image *hk_dst = container_of(dst_image, struct hk_image, vk);
            uint8_t src_plane = hk_image_aspects_to_plane(
               hk_src, region->srcSubresource.aspectMask & (1 << aspect));
            uint8_t dst_plane = hk_image_aspects_to_plane(hk_dst, dst_aspect_mask);
            bool src_linear =
               hk_src->planes[src_plane].layout.tiling == AIL_TILING_LINEAR &&
               src_image->image_type != VK_IMAGE_TYPE_3D;
            bool dst_linear =
               hk_dst->planes[dst_plane].layout.tiling == AIL_TILING_LINEAR &&
               dst_image->image_type != VK_IMAGE_TYPE_3D;
            struct vk_meta_image_copy_key key = {
               .key_type = VK_META_OBJECT_KEY_COPY_IMAGE_TO_BUFFER,
               .type = IMG2IMG,
               .block_size = blocksize_B,
               .nr_samples = dst_image->samples,
               .src_format = hk_format_to_pipe_format(canonical),
               .dst_format = canonical_format_pipe(hk_format_to_pipe_format(
                  aspect_format(dst_image->format, dst_aspect_mask))),
               .src_linear = src_linear,
               .dst_linear = dst_linear,
            };

            assert(key.nr_samples == src_image->samples);

            VkPipelineLayout pipeline_layout;
            result = get_image_copy_pipeline_layout(
               device, meta, &key, set_layout, &pipeline_layout, IMG2IMG);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(cmd, result);
               return;
            }

            VkWriteDescriptorSet desc_writes[2];

            VkImageView src_view;
            const VkImageViewUsageCreateInfo src_view_usage = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
               .usage = VK_IMAGE_USAGE_STORAGE_BIT,
            };
            const VkImageViewCreateInfo src_view_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
               .pNext = &src_view_usage,
               .image = info->srcImage,
               .viewType = src_linear ? VK_IMAGE_VIEW_TYPE_2D
                                      : VK_IMAGE_VIEW_TYPE_2D_ARRAY,
               .format = vk_format_from_pipe_format(key.src_format),
               .subresourceRange =
                  {
                     .aspectMask =
                        region->srcSubresource.aspectMask & (1 << aspect),
                     .baseMipLevel = region->srcSubresource.mipLevel,
                     .baseArrayLayer =
                        MAX2(region->srcOffset.z,
                             region->srcSubresource.baseArrayLayer) +
                        layer_offs,
                     .layerCount = per_layer ? 1 : layers,
                     .levelCount = 1,
                  },
            };

            result =
               vk_meta_create_image_view(cmd, meta, &src_view_info, &src_view);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(cmd, result);
               return;
            }

            VkDescriptorImageInfo src_info = {
               .imageLayout = info->srcImageLayout,
               .imageView = src_view,
            };

            VkImageView dst_view;
            const VkImageViewUsageCreateInfo dst_view_usage = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
               .usage = VK_IMAGE_USAGE_STORAGE_BIT,
            };
            const VkImageViewCreateInfo dst_view_info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
               .pNext = &dst_view_usage,
               .image = info->dstImage,
               .viewType = dst_linear ? VK_IMAGE_VIEW_TYPE_2D
                                      : VK_IMAGE_VIEW_TYPE_2D_ARRAY,
               .format = vk_format_from_pipe_format(key.dst_format),
               .subresourceRange =
                  {
                     .aspectMask = dst_aspect_mask,
                     .baseMipLevel = region->dstSubresource.mipLevel,
                     .baseArrayLayer =
                        MAX2(region->dstOffset.z,
                             region->dstSubresource.baseArrayLayer) +
                        layer_offs,
                     .layerCount = per_layer ? 1 : layers,
                     .levelCount = 1,
                  },
            };

            result =
               vk_meta_create_image_view(cmd, meta, &dst_view_info, &dst_view);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(cmd, result);
               return;
            }

            const VkDescriptorImageInfo dst_info = {
               .imageView = dst_view,
               .imageLayout = info->dstImageLayout,
            };

            desc_writes[0] = (VkWriteDescriptorSet){
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = 0,
               .dstBinding = BINDING_OUTPUT,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &dst_info,
            };

            desc_writes[1] = (VkWriteDescriptorSet){
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = 0,
               .dstBinding = BINDING_INPUT,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .descriptorCount = 1,
               .pImageInfo = &src_info,
            };

            disp->CmdPushDescriptorSetKHR(
               vk_command_buffer_to_handle(cmd), VK_PIPELINE_BIND_POINT_COMPUTE,
               pipeline_layout, 0, ARRAY_SIZE(desc_writes), desc_writes);

            VkPipeline pipeline;
            result = get_image_copy_pipeline(device, meta, &key,
                                             pipeline_layout, &pipeline);
            if (unlikely(result != VK_SUCCESS)) {
               vk_command_buffer_set_error(cmd, result);
               return;
            }

            disp->CmdBindPipeline(vk_command_buffer_to_handle(cmd),
                                  VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

            enum pipe_format p_src_fmt =
               hk_format_to_pipe_format(src_image->format);
            enum pipe_format p_dst_fmt =
               hk_format_to_pipe_format(dst_image->format);
            enum pipe_format p_format = hk_format_to_pipe_format(aspect_fmt);

            struct vk_meta_push_data push = {
               .src_offset_el[0] =
                  util_format_get_nblocksx(p_src_fmt, region->srcOffset.x),
               .src_offset_el[1] =
                  util_format_get_nblocksy(p_src_fmt, region->srcOffset.y),
            };

            hk_meta_dispatch_to_image(cmd, disp, pipeline_layout, &push,
                                      region->dstOffset, region->extent,
                                      per_layer, layers, p_dst_fmt, p_format);
         }
      }
   }
}

/* Reinterpret one physical plane, never a multi-planar container format.
 * Compressed planes must retain their channel partition; raw planes may use
 * integer views of the same byte size for bit-preserving copies.
 */
static VkFormat
hk_meta_copy_plane_format(struct hk_image *img, unsigned plane)
{
   const struct ail_layout *layout = &img->planes[plane].layout;
   if (!layout->compressed) {
      switch (util_format_get_blocksize(layout->format)) {
      case 1: return VK_FORMAT_R8_UINT;
      case 2: return VK_FORMAT_R16_UINT;
      case 4: return VK_FORMAT_R32_UINT;
      case 8: return VK_FORMAT_R32G32_UINT;
      case 16: return VK_FORMAT_R32G32B32A32_UINT;
      default: UNREACHABLE("Invalid copy plane size");
      }
   }

   return vk_format_from_pipe_format(canonical_format_pipe(layout->format));
}

static inline struct vk_meta_copy_image_properties
hk_meta_copy_get_image_properties(struct hk_image *img)
{
   struct vk_meta_copy_image_properties props = {.tile_size = {16, 16, 1}};

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(img->vk.format);
   if (ycbcr_info) {
      for (unsigned p = 0; p < img->plane_count; ++p) {
         props.plane[p].view_format = hk_meta_copy_plane_format(img, p);
      }
   } else if (!vk_format_is_depth_or_stencil(img->vk.format)) {
      props.color.view_format = hk_meta_copy_plane_format(img, 0);
   } else {
      switch (img->vk.format) {
      case VK_FORMAT_S8_UINT:
         props.stencil.view_format = VK_FORMAT_R8_UINT;
         props.stencil.component_mask = BITFIELD_MASK(1);
         break;
      case VK_FORMAT_D32_SFLOAT_S8_UINT:
         /* Depth and stencil live in separate R32 and R8 planes, each
          * exposing its data through component zero.  An interleaved RG32
          * view also selects the wrong compression class for either plane.
          */
         props.depth.view_format = VK_FORMAT_R32_UINT;
         props.depth.view_aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
         props.depth.component_mask = BITFIELD_BIT(0);
         props.stencil.view_format = VK_FORMAT_R8_UINT;
         props.stencil.view_aspects = VK_IMAGE_ASPECT_STENCIL_BIT;
         props.stencil.component_mask = BITFIELD_BIT(0);
         break;
      case VK_FORMAT_D16_UNORM:
         props.depth.view_format = VK_FORMAT_R16_UINT;
         props.depth.component_mask = BITFIELD_BIT(0);
         break;
      case VK_FORMAT_D32_SFLOAT:
         props.depth.view_format = VK_FORMAT_R32_UINT;
         props.depth.component_mask = BITFIELD_BIT(0);
         break;
      default:
         UNREACHABLE("Invalid ZS format");
      }
   }

   return props;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBlitImage2(VkCommandBuffer commandBuffer,
                 const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   perf_debug(cmd, "Blit image");

   if (unlikely(cmd->pending_clears.size)) {
      hk_cmd_flush_pending_clears_for_image(
         cmd, hk_image_from_handle(pBlitImageInfo->srcImage), HK_SYNC_ALL);
      hk_cmd_flush_pending_clears_for_image(
         cmd, hk_image_from_handle(pBlitImageInfo->dstImage), HK_SYNC_ALL);
   }
   if (unlikely(cmd->pending_meta_inits.size)) {
      hk_cmd_flush_meta_inits_for_image(
         cmd, hk_image_from_handle(pBlitImageInfo->srcImage), HK_SYNC_ALL);
      hk_cmd_flush_meta_inits_for_image(
         cmd, hk_image_from_handle(pBlitImageInfo->dstImage), HK_SYNC_ALL);
   }

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   vk_meta_blit_image2(&cmd->vk, &dev->meta, pBlitImageInfo);
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdResolveImage2(VkCommandBuffer commandBuffer,
                    const VkResolveImageInfo2 *pResolveImageInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   perf_debug(cmd, "Resolve");

   if (unlikely(cmd->pending_clears.size)) {
      hk_cmd_flush_pending_clears_for_image(
         cmd, hk_image_from_handle(pResolveImageInfo->srcImage), HK_SYNC_ALL);
      hk_cmd_flush_pending_clears_for_image(
         cmd, hk_image_from_handle(pResolveImageInfo->dstImage), HK_SYNC_ALL);
   }
   if (unlikely(cmd->pending_meta_inits.size)) {
      hk_cmd_flush_meta_inits_for_image(
         cmd, hk_image_from_handle(pResolveImageInfo->srcImage), HK_SYNC_ALL);
      hk_cmd_flush_meta_inits_for_image(
         cmd, hk_image_from_handle(pResolveImageInfo->dstImage), HK_SYNC_ALL);
   }

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   vk_meta_resolve_image2(&cmd->vk, &dev->meta, pResolveImageInfo);
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

void
hk_meta_resolve_rendering(struct hk_cmd_buffer *cmd,
                          const VkRenderingInfo *pRenderingInfo)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Attachment resolves consume the MSAA stores emitted by the render pass
    * that just ended (including any converted empty-render clears), and write
    * resolved attachments in COLOR_ATTACHMENT_OUTPUT / LATE_FRAGMENT_TESTS.
    * Order explicitly against the fragment/attachment scope instead of using
    * HK_SYNC_ALL so unrelated compute work is not stalled.
    */
   hk_cmd_sync_barrier(cmd,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                          VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                          VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   cmd->sync_scope = HK_SYNC_FRAGMENT;
   vk_meta_resolve_rendering(&cmd->vk, &dev->meta, pRenderingInfo);
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

static void
hk_cmd_copy(struct hk_cmd_buffer *cmd, uint64_t dst, uint64_t src, size_t size)
{
   unsigned saved_scope = cmd->sync_scope;
   VkPipelineStageFlags2 saved_move = cmd->merge_move_stage;
   cmd->sync_scope = HK_SYNC_TRANSFER;
   cmd->merge_move_stage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_2_COPY_BIT;
   /* Use vectorized copies for as much of the buffer as possible. This requires
    * that dst, src, and size are all properly aligned. Failing to check for
    * alignment on the buffers causes subtle and hard-to-debug issues!
    * Chunk large copies so 32-bit compute thread counts never overflow.
    */
   if (size >= 16 && (dst & 0xf) == 0 && (src & 0xf) == 0) {
      const uint64_t max_uint4s = 1ull << 26; /* 1 GiB per dispatch */
      uint64_t uint4s = size / 16;
      while (uint4s > 0) {
         uint32_t chunk = (uint32_t)MIN2(uint4s, max_uint4s);
         uint64_t bytes = (uint64_t)chunk * 16;

         libagx_copy_uint4(cmd, agx_1d(chunk), AGX_BARRIER_ALL, dst, src);

         dst += bytes;
         src += bytes;
         size -= bytes;
         uint4s -= chunk;
      }
   }

   const uint64_t max_bytes = 1ull << 28; /* 256 MiB per dispatch */
   while (size > 0) {
      uint32_t chunk = (uint32_t)MIN2(size, max_bytes);
      libagx_copy_uchar(cmd, agx_1d(chunk), AGX_BARRIER_ALL, dst, src);
      dst += chunk;
      src += chunk;
      size -= chunk;
   }
   cmd->merge_move_stage = saved_move;
   cmd->sync_scope = saved_scope;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyBuffer2(VkCommandBuffer commandBuffer, const VkCopyBufferInfo2 *info)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_cmd_flush_empty_clears(cmd);
   /* Buffer destinations may alias image storage or its compression metadata. */
   if (!cmd->in_meta && unlikely(cmd->pending_clears.size)) {
      hk_cmd_flush_pending_clears_for_buffer(
         cmd, hk_buffer_from_handle(info->srcBuffer), HK_SYNC_TRANSFER);
      hk_cmd_flush_pending_clears_for_buffer(
         cmd, hk_buffer_from_handle(info->dstBuffer), HK_SYNC_TRANSFER);
   }
   if (!cmd->in_meta && unlikely(cmd->pending_meta_inits.size)) {
      hk_cmd_flush_meta_inits_for_buffer(
         cmd, hk_buffer_from_handle(info->dstBuffer), HK_SYNC_TRANSFER);
   }
   hk_feedback_invalidate(cmd);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   for (unsigned i = 0; i < info->regionCount; i++) {
      const VkBufferCopy2 *region = &info->pRegions[i];
      VK_FROM_HANDLE(hk_buffer, src_buffer, info->srcBuffer);
      uint64_t src = hk_buffer_address_ro(src_buffer, region->srcOffset);
      uint64_t dst = vk_meta_buffer_address(&dev->vk, info->dstBuffer,
                                            region->dstOffset, region->size);
      hk_cmd_copy(cmd, dst, src, region->size);
   }
}

static bool
hk_copy_requires_gfx(struct hk_image *img)
{
   return img->planes[0].layout.compressed;
}

static VkPipelineBindPoint
hk_bind_point(bool gfx)
{
   return gfx ? VK_PIPELINE_BIND_POINT_GRAPHICS
              : VK_PIPELINE_BIND_POINT_COMPUTE;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                         const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_image, dst_image, pCopyBufferToImageInfo->dstImage);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (unlikely(cmd->pending_clears.size)) {
      hk_cmd_flush_pending_clears_for_buffer(
         cmd, hk_buffer_from_handle(pCopyBufferToImageInfo->srcBuffer),
         HK_SYNC_ALL);
      hk_cmd_flush_pending_clears_for_image(cmd, dst_image, HK_SYNC_ALL);
   }
   if (unlikely(cmd->pending_meta_inits.size))
      hk_cmd_flush_meta_inits_for_image(cmd, dst_image, HK_SYNC_ALL);

   bool gfx = hk_copy_requires_gfx(dst_image);
   VkPipelineBindPoint bind_point = hk_bind_point(gfx);

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, bind_point);

   if (gfx) {
      struct vk_meta_copy_image_properties dst_props =
         hk_meta_copy_get_image_properties(dst_image);

      vk_meta_copy_buffer_to_image(&cmd->vk, &dev->meta, pCopyBufferToImageInfo,
                                   &dst_props, bind_point);
   } else {
      hk_meta_copy_buffer_to_image2(&cmd->vk, &dev->meta,
                                    pCopyBufferToImageInfo);
   }

   hk_meta_end(cmd, &save, bind_point);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                         const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   VK_FROM_HANDLE(hk_image, src_image, pCopyImageToBufferInfo->srcImage);

   if (unlikely(cmd->pending_clears.size)) {
      hk_cmd_flush_pending_clears_for_image(cmd, src_image, HK_SYNC_ALL);
      hk_cmd_flush_pending_clears_for_buffer(
         cmd, hk_buffer_from_handle(pCopyImageToBufferInfo->dstBuffer),
         HK_SYNC_ALL);
   }
   if (unlikely(cmd->pending_meta_inits.size)) {
      hk_cmd_flush_meta_inits_for_image(cmd, src_image, HK_SYNC_ALL);
      hk_cmd_flush_meta_inits_for_buffer(
         cmd, hk_buffer_from_handle(pCopyImageToBufferInfo->dstBuffer),
         HK_SYNC_ALL);
   }

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   /* Block-compressed sparse images must use hk_meta_copy_image_to_buffer2(),
    * which iterates per slice so 3D mipmapped copies address each Z slice via
    * the full miptree layer stride instead of a single-level 3D alias view.
    */
   bool block_src =
      util_format_is_compressed(src_image->planes[0].layout.format);
   if (src_image->planes[0].layout.compressed ||
       (src_image->planes[0].sparse_map != NULL && !block_src)) {
      struct vk_meta_copy_image_properties props =
         hk_meta_copy_get_image_properties(src_image);
      vk_meta_copy_image_to_buffer(&cmd->vk, &dev->meta,
                                   pCopyImageToBufferInfo, &props);
   } else {
      hk_meta_copy_image_to_buffer2(&cmd->vk, &dev->meta, pCopyImageToBufferInfo);
   }
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
}

struct hk_meta_copy_3d_block_gfx_key {
   enum vk_meta_object_key_type key_type;
   VkFormat src_format;
   VkFormat dst_format;
};

static nir_shader *
build_copy_3d_block_gfx_fs(const struct hk_meta_copy_3d_block_gfx_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "hk-meta-copy-3d-block-gfx");
   nir_builder *b = &build;

   enum pipe_format p_src = hk_format_to_pipe_format(key->src_format);
   enum pipe_format p_dst = hk_format_to_pipe_format(key->dst_format);

   nir_variable *src_var = nir_variable_create(
      b->shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, true, GLSL_TYPE_UINT), "source");
   src_var->data.descriptor_set = 0;
   src_var->data.binding = 0;
   src_var->data.image.format = p_src;
   src_var->data.access = ACCESS_NON_WRITEABLE;

   nir_variable *out_var = nir_variable_create(
      b->shader, nir_var_shader_out, glsl_vector_type(GLSL_TYPE_UINT, 4),
      "color");
   out_var->data.location = FRAG_RESULT_DATA0;

   nir_def *offset = nir_load_push_constant(b, 2, 32, nir_imm_int(b, 0));
   nir_def *frag_xy =
      nir_f2i32(b, nir_trim_vector(b, nir_load_frag_coord(b), 2));
   nir_def *src_xy = nir_iadd(b, frag_xy, offset);
   nir_def *src_coord = nir_vec4(b, nir_channel(b, src_xy, 0),
                                 nir_channel(b, src_xy, 1), nir_imm_int(b, 0),
                                 nir_imm_int(b, 0));

   nir_deref_instr *src_deref = nir_build_deref_var(b, src_var);
   nir_def *val = nir_image_deref_load(
      b, 4, 32, &src_deref->def, src_coord, nir_imm_int(b, 0),
      nir_imm_int(b, 0), .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = true,
      .format = p_src, .access = ACCESS_NON_WRITEABLE,
      .dest_type = nir_type_uint32);

   if (p_src != p_dst) {
      nir_def *packed = nir_format_pack_rgba(b, p_src, val);
      val = nir_format_unpack_rgba(b, packed, p_dst);
   }

   nir_store_var(b, out_var, val, 0xf);
   return b->shader;
}

/* Copy from a 3D block-compressed image into a losslessly compressed target
 * via per-slice 2D_ARRAY storage views so each Z slice addresses the source's
 * full miptree layer stride instead of a single-level 3D alias view.
 */
static void
hk_meta_copy_3d_block_to_gfx(struct vk_command_buffer *cmd,
                             struct vk_meta_device *meta,
                             const VkCopyImageInfo2 *info)
{
   VK_FROM_HANDLE(hk_image, src_image, info->srcImage);
   VK_FROM_HANDLE(hk_image, dst_image, info->dstImage);
   struct vk_device *device = cmd->base.device;
   const struct vk_device_dispatch_table *disp = &device->dispatch_table;
   VkCommandBuffer vk_cmd = vk_command_buffer_to_handle(cmd);

   const char *pl_key = "hk-meta-copy-3d-block-gfx-pl";
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo dsl_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .offset = 0,
      .size = 2 * sizeof(int32_t),
   };
   VkPipelineLayout pipeline_layout;
   VkResult result = vk_meta_get_pipeline_layout(
      device, meta, &dsl_info, &push_range, pl_key, strlen(pl_key),
      &pipeline_layout);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(cmd, result);
      return;
   }

   VkFormat src_fmt = hk_meta_copy_plane_format(src_image, 0);
   VkFormat dst_fmt = hk_meta_copy_plane_format(dst_image, 0);
   struct hk_meta_copy_3d_block_gfx_key key = {0};
   key.key_type = VK_META_OBJECT_KEY_DRIVER_OFFSET + 1;
   key.src_format = src_fmt;
   key.dst_format = dst_fmt;

   VkPipeline pipeline = vk_meta_lookup_pipeline(meta, &key, sizeof(key));
   if (pipeline == VK_NULL_HANDLE) {
      VkPipelineShaderStageNirCreateInfoMESA fs_nir_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
         .nir = build_copy_3d_block_gfx_fs(&key),
      };
      const VkPipelineShaderStageCreateInfo fs_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &fs_nir_info,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .pName = "main",
      };
      const VkPipelineDepthStencilStateCreateInfo ds_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      };
      const VkPipelineDynamicStateCreateInfo dyn_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      };
      const struct vk_meta_rendering_info render = {
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .color_attachment_count = 1,
         .color_attachment_formats = {dst_fmt},
         .color_attachment_write_masks = {
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
         },
      };
      const VkGraphicsPipelineCreateInfo pipe_info = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .stageCount = 1,
         .pStages = &fs_info,
         .pDepthStencilState = &ds_info,
         .pDynamicState = &dyn_info,
         .layout = pipeline_layout,
      };
      result = vk_meta_create_graphics_pipeline(
         device, meta, &pipe_info, &render, &key, sizeof(key), &pipeline);
      ralloc_free(fs_nir_info.nir);
      if (unlikely(result != VK_SUCCESS)) {
         vk_command_buffer_set_error(cmd, result);
         return;
      }
   }

   disp->CmdBindPipeline(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

   enum pipe_format p_src_img_fmt = src_image->planes[0].layout.format;
   for (unsigned r = 0; r < info->regionCount; ++r) {
      const VkImageCopy2 *region = &info->pRegions[r];
      uint32_t copy_w =
         util_format_get_nblocksx(p_src_img_fmt, region->extent.width);
      uint32_t copy_h =
         util_format_get_nblocksy(p_src_img_fmt, region->extent.height);
      int32_t src_x =
         util_format_get_nblocksx(p_src_img_fmt, region->srcOffset.x);
      int32_t src_y =
         util_format_get_nblocksy(p_src_img_fmt, region->srcOffset.y);
      int32_t dst_x = region->dstOffset.x;
      int32_t dst_y = region->dstOffset.y;
      int32_t offset[2] = {src_x - dst_x, src_y - dst_y};
      struct vk_meta_rect rect = {
         .x0 = dst_x,
         .x1 = dst_x + copy_w,
         .y0 = dst_y,
         .y1 = dst_y + copy_h,
      };
      uint32_t dst_base_z = dst_image->vk.image_type == VK_IMAGE_TYPE_3D
                               ? region->dstOffset.z
                               : region->dstSubresource.baseArrayLayer;

      disp->CmdPushConstants(vk_cmd, pipeline_layout,
                             VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(offset),
                             offset);

      for (uint32_t z_offs = 0; z_offs < region->extent.depth; ++z_offs) {
         const VkImageViewUsageCreateInfo src_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         };
         const VkImageViewCreateInfo src_vi = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = &src_usage,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .image = info->srcImage,
            .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            .format = src_fmt,
            .subresourceRange = {
               .aspectMask = region->srcSubresource.aspectMask,
               .baseMipLevel = region->srcSubresource.mipLevel,
               .levelCount = 1,
               .baseArrayLayer = region->srcOffset.z + z_offs,
               .layerCount = 1,
            },
         };
         VkImageView src_view;
         result = vk_meta_create_image_view(cmd, meta, &src_vi, &src_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(cmd, result);
            return;
         }

         const VkImageViewUsageCreateInfo dst_usage = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
         };
         const VkImageViewCreateInfo dst_vi = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = &dst_usage,
            .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
            .image = info->dstImage,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = dst_fmt,
            .subresourceRange = {
               .aspectMask = region->dstSubresource.aspectMask,
               .baseMipLevel = region->dstSubresource.mipLevel,
               .levelCount = 1,
               .baseArrayLayer = dst_base_z + z_offs,
               .layerCount = 1,
            },
         };
         VkImageView dst_view;
         result = vk_meta_create_image_view(cmd, meta, &dst_vi, &dst_view);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(cmd, result);
            return;
         }

         const VkDescriptorImageInfo src_desc = {
            .imageView = src_view,
            .imageLayout = info->srcImageLayout,
         };
         const VkWriteDescriptorSet desc_write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = 0,
            .dstBinding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1,
            .pImageInfo = &src_desc,
         };
         disp->CmdPushDescriptorSetKHR(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                       pipeline_layout, 0, 1, &desc_write);

         const VkRenderingAttachmentInfo color_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = dst_view,
            .imageLayout = info->dstImageLayout,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo vk_render = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {
               .offset = {dst_x, dst_y},
               .extent = {copy_w, copy_h},
            },
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &color_att,
         };
         disp->CmdBeginRendering(vk_cmd, &vk_render);
         meta->cmd_draw_volume(cmd, meta, &rect, 1);
         disp->CmdEndRendering(vk_cmd);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyImage2(VkCommandBuffer commandBuffer,
                 const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_image, src_image, pCopyImageInfo->srcImage);
   VK_FROM_HANDLE(hk_image, dst_image, pCopyImageInfo->dstImage);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (unlikely(cmd->pending_clears.size)) {
      hk_cmd_flush_pending_clears_for_image(cmd, src_image, HK_SYNC_ALL);
      hk_cmd_flush_pending_clears_for_image(cmd, dst_image, HK_SYNC_ALL);
   }
   if (unlikely(cmd->pending_meta_inits.size)) {
      hk_cmd_flush_meta_inits_for_image(cmd, src_image, HK_SYNC_ALL);
      hk_cmd_flush_meta_inits_for_image(cmd, dst_image, HK_SYNC_ALL);
   }
   bool gfx = hk_copy_requires_gfx(dst_image);
   bool block_copy =
      util_format_is_compressed(src_image->planes[0].layout.format) ||
      util_format_is_compressed(dst_image->planes[0].layout.format);
   bool sampled_copy = src_image->planes[0].layout.compressed ||
                       (src_image->planes[0].sparse_map != NULL && !block_copy);
   VkPipelineBindPoint bind_point = hk_bind_point(gfx);

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, bind_point);

   if (gfx && src_image->vk.image_type == VK_IMAGE_TYPE_3D &&
       util_format_is_compressed(src_image->planes[0].layout.format)) {
      hk_meta_copy_3d_block_to_gfx(&cmd->vk, &dev->meta, pCopyImageInfo);
   } else if (gfx || sampled_copy) {
      struct vk_meta_copy_image_properties src_props =
         hk_meta_copy_get_image_properties(src_image);
      struct vk_meta_copy_image_properties dst_props =
         hk_meta_copy_get_image_properties(dst_image);

      vk_meta_copy_image(&cmd->vk, &dev->meta, pCopyImageInfo, &src_props,
                         &dst_props, bind_point);
   } else {
      hk_meta_copy_image2(&cmd->vk, &dev->meta, pCopyImageInfo);
   }

   hk_meta_end(cmd, &save, bind_point);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                 VkDeviceSize dstOffset, VkDeviceSize dstRange, uint32_t data)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_cmd_flush_empty_clears(cmd);
   /* Buffer destinations may alias image storage or its compression metadata. */
   hk_feedback_invalidate(cmd);
   VK_FROM_HANDLE(hk_buffer, buffer, dstBuffer);
   if (!cmd->in_meta && unlikely(cmd->pending_clears.size))
      hk_cmd_flush_pending_clears_for_buffer(cmd, buffer, HK_SYNC_TRANSFER);
   if (!cmd->in_meta && unlikely(cmd->pending_meta_inits.size))
      hk_cmd_flush_meta_inits_for_buffer(cmd, buffer, HK_SYNC_TRANSFER);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   size_t range = vk_buffer_range(&buffer->vk, dstOffset, dstRange);
   uint64_t addr =
      vk_meta_buffer_address(&dev->vk, dstBuffer, dstOffset, dstRange);

   unsigned saved_scope = cmd->sync_scope;
   VkPipelineStageFlags2 saved_move = cmd->merge_move_stage;
   cmd->sync_scope = HK_SYNC_TRANSFER;
   cmd->merge_move_stage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                           VK_PIPELINE_STAGE_2_CLEAR_BIT |
                           VK_PIPELINE_STAGE_2_COPY_BIT;

   if (util_is_aligned(addr, 16) && util_is_aligned(range, 16)) {
      const uint64_t max_uint4s = 1ull << 26; /* 1 GiB per dispatch */
      uint64_t uint4s = range / 16;
      while (uint4s > 0) {
         uint32_t chunk = (uint32_t)MIN2(uint4s, max_uint4s);
         libagx_fill_uint4(cmd, agx_2d(chunk, 1), AGX_BARRIER_ALL,
                           addr, 0, data, data, data, data);
         addr += (uint64_t)chunk * 16;
         uint4s -= chunk;
      }
   } else {
      const uint64_t max_u32s = 1ull << 28; /* 1 GiB per dispatch */
      uint64_t u32s = range / 4;
      while (u32s > 0) {
         uint32_t chunk = (uint32_t)MIN2(u32s, max_u32s);
         libagx_fill(cmd, agx_1d(chunk), AGX_BARRIER_ALL, addr, data);
         addr += (uint64_t)chunk * 4;
         u32s -= chunk;
      }
   }
   cmd->merge_move_stage = saved_move;
   cmd->sync_scope = saved_scope;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                   VkDeviceSize dstOffset, VkDeviceSize dstRange,
                   const void *pData)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_cmd_flush_empty_clears(cmd);
   /* Buffer destinations may alias image storage or its compression metadata. */
   hk_feedback_invalidate(cmd);
   VK_FROM_HANDLE(hk_buffer, buffer, dstBuffer);
   if (!cmd->in_meta && unlikely(cmd->pending_clears.size))
      hk_cmd_flush_pending_clears_for_buffer(cmd, buffer, HK_SYNC_TRANSFER);
   if (!cmd->in_meta && unlikely(cmd->pending_meta_inits.size))
      hk_cmd_flush_meta_inits_for_buffer(cmd, buffer, HK_SYNC_TRANSFER);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   size_t range = vk_buffer_range(&buffer->vk, dstOffset, dstRange);

   hk_cmd_copy(cmd,
               vk_meta_buffer_address(&dev->vk, dstBuffer, dstOffset, dstRange),
               hk_pool_upload(cmd, pData, range, 4), range);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdClearAttachments(VkCommandBuffer commandBuffer, uint32_t attachmentCount,
                       const VkClearAttachment *pAttachments,
                       uint32_t rectCount, const VkClearRect *pRects)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (!cmd->in_meta &&
       !hk_feedback_prepare_clear_attachments(cmd, attachmentCount, pAttachments))
      return;

   struct vk_meta_rendering_info render_info;
   hk_meta_init_render(cmd, &render_info);

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   /* Attachment clears are subject to conditional rendering. */
   cmd->sync_scope = HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT;
   cmd->state.cond_render.meta = true;
   vk_meta_clear_attachments(&cmd->vk, &dev->meta, &render_info,
                             attachmentCount, pAttachments, rectCount, pRects);
   cmd->state.cond_render.meta = false;
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}
