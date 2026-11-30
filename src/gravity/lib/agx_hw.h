/*
 * Copyright 2021-2025 Alyssa Rosenzweig
 * Copyright 2023-2025 Valve Corporation
 * Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "compiler/libcl/libcl.h"

#ifndef __OPENCL_VERSION__
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include "util/macros.h"
#include "util/u_math.h"
#endif

enum agx_chip {
   AGX_CHIP_G13G,
   AGX_CHIP_G13X,
   AGX_CHIP_G14G,
   AGX_CHIP_G14X,
   AGX_CHIP_G16G,
   AGX_CHIP_G17P,
   /* Append to retain existing chip values in precompiled inputs. */
   AGX_CHIP_G16C,
   AGX_CHIP_G17G,
};

enum agx_channel {
   AGX_CHANNEL_R = 0,
   AGX_CHANNEL_G = 1,
   AGX_CHANNEL_B = 2,
   AGX_CHANNEL_A = 3,
   AGX_CHANNEL_1 = 4,
   AGX_CHANNEL_0 = 5,
};

enum agx_zs_func {
   AGX_ZS_FUNC_NEVER = 0,
   AGX_ZS_FUNC_LESS = 1,
   AGX_ZS_FUNC_EQUAL = 2,
   AGX_ZS_FUNC_LEQUAL = 3,
   AGX_ZS_FUNC_GREATER = 4,
   AGX_ZS_FUNC_NOT_EQUAL = 5,
   AGX_ZS_FUNC_GEQUAL = 6,
   AGX_ZS_FUNC_ALWAYS = 7,
};

enum agx_compare_func {
   AGX_COMPARE_FUNC_LEQUAL = 0,
   AGX_COMPARE_FUNC_GEQUAL = 1,
   AGX_COMPARE_FUNC_LESS = 2,
   AGX_COMPARE_FUNC_GREATER = 3,
   AGX_COMPARE_FUNC_EQUAL = 4,
   AGX_COMPARE_FUNC_NOT_EQUAL = 5,
   AGX_COMPARE_FUNC_ALWAYS = 6,
   AGX_COMPARE_FUNC_NEVER = 7,
};

enum agx_stencil_op {
   AGX_STENCIL_OP_KEEP = 0,
   AGX_STENCIL_OP_ZERO = 1,
   AGX_STENCIL_OP_REPLACE = 2,
   AGX_STENCIL_OP_INCR_SAT = 3,
   AGX_STENCIL_OP_DECR_SAT = 4,
   AGX_STENCIL_OP_INVERT = 5,
   AGX_STENCIL_OP_INCR_WRAP = 6,
   AGX_STENCIL_OP_DECR_WRAP = 7,
};

enum agx_visibility_mode {
   AGX_VISIBILITY_MODE_NONE = 0,
   AGX_VISIBILITY_MODE_COUNTING = 2,
   AGX_VISIBILITY_MODE_BOOLEAN = 3,
};

enum agx_polygon_mode {
   AGX_POLYGON_MODE_FILL = 0,
   AGX_POLYGON_MODE_LINE = 1,
   AGX_POLYGON_MODE_POINT = 2,
};

enum agx_primitive {
   AGX_PRIMITIVE_POINTS = 0,
   AGX_PRIMITIVE_LINES = 1,
   AGX_PRIMITIVE_LINE_STRIP = 3,
   AGX_PRIMITIVE_LINE_LOOP = 5,
   AGX_PRIMITIVE_TRIANGLES = 6,
   AGX_PRIMITIVE_TRIANGLE_STRIP = 9,
   AGX_PRIMITIVE_TRIANGLE_FAN = 11,
   AGX_PRIMITIVE_QUADS = 14,
   AGX_PRIMITIVE_QUAD_STRIP = 15,
};

enum agx_object_type {
   AGX_OBJECT_TYPE_TRIANGLE = 0,
   AGX_OBJECT_TYPE_LINE = 1,
   AGX_OBJECT_TYPE_POINT_SPRITE_UV10 = 2,
   AGX_OBJECT_TYPE_POINT_SPRITE_UV01 = 4,
   AGX_OBJECT_TYPE_LINE_FILLED_TRIANGLE = 5,
   AGX_OBJECT_TYPE_POINT_FILLED_TRIANGLE = 6,
};

enum agx_layout {
   AGX_LAYOUT_LINEAR = 0,
   AGX_LAYOUT_TWIDDLED = 1,
   AGX_LAYOUT_GPU = 2,
   AGX_LAYOUT_INTERCHANGE = 3,
};

enum agx_channels {
   AGX_CHANNELS_R8 = 0x00,
   AGX_CHANNELS_R16 = 0x09,
   AGX_CHANNELS_R8G8 = 0x0A,
   AGX_CHANNELS_R5G6B5 = 0x0B,
   AGX_CHANNELS_R4G4B4A4 = 0x0C,
   AGX_CHANNELS_A1R5G5B5 = 0x0D,
   AGX_CHANNELS_R5G5B5A1 = 0x0E,
   AGX_CHANNELS_R32 = 0x21,
   AGX_CHANNELS_R16G16 = 0x23,
   AGX_CHANNELS_R11G11B10 = 0x25,
   AGX_CHANNELS_R10G10B10A2 = 0x26,
   AGX_CHANNELS_R9G9B9E5 = 0x27,
   AGX_CHANNELS_R8G8B8A8 = 0x28,
   AGX_CHANNELS_R32G32 = 0x31,
   AGX_CHANNELS_R16G16B16A16 = 0x32,
   AGX_CHANNELS_R32G32B32_EMULATED = 0x36,
   AGX_CHANNELS_R32G32B32A32 = 0x38,
   AGX_CHANNELS_GBGR_422 = 0x40,
   AGX_CHANNELS_BGRG_422 = 0x41,
   AGX_CHANNELS_PVRTC_2BPP = 0x50,
   AGX_CHANNELS_PVRTC_4BPP = 0x51,
   AGX_CHANNELS_ETC2_RGB8 = 0x58,
   AGX_CHANNELS_ETC2_RGBA8 = 0x59,
   AGX_CHANNELS_ETC2_RGB8A1 = 0x5A,
   AGX_CHANNELS_EAC_R11 = 0x5B,
   AGX_CHANNELS_EAC_RG11 = 0x5C,
   AGX_CHANNELS_ASTC_4X4 = 0x60,
   AGX_CHANNELS_ASTC_5X4 = 0x61,
   AGX_CHANNELS_ASTC_5X5 = 0x62,
   AGX_CHANNELS_ASTC_6X5 = 0x63,
   AGX_CHANNELS_ASTC_6X6 = 0x64,
   AGX_CHANNELS_ASTC_8X5 = 0x65,
   AGX_CHANNELS_ASTC_8X6 = 0x66,
   AGX_CHANNELS_ASTC_8X8 = 0x67,
   AGX_CHANNELS_ASTC_10X5 = 0x68,
   AGX_CHANNELS_ASTC_10X6 = 0x69,
   AGX_CHANNELS_ASTC_10X8 = 0x6A,
   AGX_CHANNELS_ASTC_10X10 = 0x6B,
   AGX_CHANNELS_ASTC_12X10 = 0x6C,
   AGX_CHANNELS_ASTC_12X12 = 0x6D,
   AGX_CHANNELS_BC1 = 0x74,
   AGX_CHANNELS_BC2 = 0x75,
   AGX_CHANNELS_BC3 = 0x76,
   AGX_CHANNELS_BC4 = 0x77,
   AGX_CHANNELS_BC5 = 0x78,
   AGX_CHANNELS_BC6H = 0x79,
   AGX_CHANNELS_BC6H_UFLOAT = 0x7A,
   AGX_CHANNELS_BC7 = 0x7B,
};

enum agx_texture_type {
   AGX_TEXTURE_TYPE_UNORM = 0,
   AGX_TEXTURE_TYPE_SNORM = 1,
   AGX_TEXTURE_TYPE_UINT = 2,
   AGX_TEXTURE_TYPE_SINT = 3,
   AGX_TEXTURE_TYPE_FLOAT = 4,
   AGX_TEXTURE_TYPE_XR = 5,
};

enum agx_shade_model {
   AGX_SHADE_MODEL_FLAT_VERTEX_0 = 0,
   AGX_SHADE_MODEL_FLAT_VERTEX_2 = 2,
   AGX_SHADE_MODEL_LINEAR = 3,
   AGX_SHADE_MODEL_FLAT_VERTEX_1 = 6,
   AGX_SHADE_MODEL_PERSPECTIVE = 7,
};

enum agx_texture_dimension {
   AGX_TEXTURE_DIMENSION_1D = 0,
   AGX_TEXTURE_DIMENSION_1D_ARRAY = 1,
   AGX_TEXTURE_DIMENSION_2D = 2,
   AGX_TEXTURE_DIMENSION_2D_ARRAY = 3,
   AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED = 4,
   AGX_TEXTURE_DIMENSION_3D = 5,
   AGX_TEXTURE_DIMENSION_CUBE = 6,
   AGX_TEXTURE_DIMENSION_CUBE_ARRAY = 7,
   AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED = 8,
};

enum agx_sample_count {
   AGX_SAMPLE_COUNT_2 = 0,
   AGX_SAMPLE_COUNT_4 = 1,
};

enum agx_image_mode {
   AGX_IMAGE_MODE_NORMAL = 0,
   AGX_IMAGE_MODE_SPARSE = 3,
};

enum agx_wrap {
   AGX_WRAP_CLAMP_TO_EDGE = 0,
   AGX_WRAP_REPEAT = 1,
   AGX_WRAP_MIRRORED_REPEAT = 2,
   AGX_WRAP_CLAMP_TO_BORDER = 3,
   AGX_WRAP_CLAMP_GL = 4,
   AGX_WRAP_MIRRORED_CLAMP_TO_EDGE = 5,
};

enum agx_mip_filter {
   AGX_MIP_FILTER_NONE = 0,
   AGX_MIP_FILTER_NEAREST = 1,
   AGX_MIP_FILTER_LINEAR = 2,
};

enum agx_border_colour {
   AGX_BORDER_COLOUR_TRANSPARENT_BLACK = 0,
   AGX_BORDER_COLOUR_OPAQUE_BLACK = 1,
   AGX_BORDER_COLOUR_OPAQUE_WHITE = 2,
   AGX_BORDER_COLOUR_CUSTOM = 3,
};

enum agx_filter {
   AGX_FILTER_NEAREST = 0,
   AGX_FILTER_LINEAR = 1,
   AGX_FILTER_BICUBIC = 2,
};

enum agx_ppp_vertex {
   AGX_PPP_VERTEX_0 = 1,
   AGX_PPP_VERTEX_1 = 2,
   AGX_PPP_VERTEX_2 = 3,
};

enum agx_index_size {
   AGX_INDEX_SIZE_U8 = 0,
   AGX_INDEX_SIZE_U16 = 1,
   AGX_INDEX_SIZE_U32 = 2,
};

enum agx_cdm_mode {
   AGX_CDM_MODE_DIRECT = 0,
   AGX_CDM_MODE_INDIRECT_GLOBAL = 1,
   AGX_CDM_MODE_INDIRECT_LOCAL = 2,
};

enum agx_zls_format {
   AGX_ZLS_FORMAT_32F = 0,
   AGX_ZLS_FORMAT_16 = 2,
};

enum agx_zls_tiling {
   AGX_ZLS_TILING_GPU = 0,
   AGX_ZLS_TILING_TWIDDLED = 1,
};

/* Software image addressing sideband at offset 0 of
 * hk_apple9_storage_descriptor, read by libagx_image_texel_address() for
 * storage image atomics and MSAA storage sample addressing. */
struct agx_image_addr_info {
   uint64_t base;           /* VA of view's base layer and base mip level */
   uint32_t layer_stride_B; /* byte stride between array layers / 3D slices */
   uint32_t stride_B;       /* linear byte row stride OR tiled aligned_width_px */
   uint16_t tile_w_px;      /* Morton tile width in elements (tiled) */
   uint16_t tile_h_px;      /* Morton tile height in elements (tiled) */
   uint8_t samples_log2;    /* log2(sample count): 0, 1, or 2 */
   uint8_t is_linear;       /* 1 for non-MSAA linear, 0 for tiled / MSAA */
   uint16_t pad;
};
#ifndef __OPENCL_VERSION__
static_assert(sizeof(struct agx_image_addr_info) == 24,
              "storage address info must be 24 bytes");
#endif

#define AGX_SCISSOR_LENGTH              16
#define AGX_DEPTH_BIAS_LENGTH           12
#define AGX_CDM_BARRIER_LENGTH          4
#define AGX_CDM_STREAM_LINK_LENGTH      8
#define AGX_CDM_STREAM_TERMINATE_LENGTH 8
#define AGX_VDM_STREAM_LINK_LENGTH      8
#define AGX_VDM_STREAM_TERMINATE_LENGTH 32

#ifndef __OPENCL_VERSION__

struct agx_apple9_texture_desc {
   enum agx_texture_dimension dimension;
   enum agx_layout layout;
   enum agx_channels channels;
   enum agx_texture_type type;
   enum agx_channel swizzle[4];
   uint32_t width;
   uint32_t height;
   uint32_t depth; /* layers, cubes, or 3D depth */
   uint8_t first_level;
   uint8_t last_level;
   uint8_t samples; /* 1, 2, or 4 */
   enum agx_image_mode mode;
   uint64_t address;
   uint64_t acceleration_buffer;
   uint32_t linear_stride_B; /* byte row stride (0 encodes 0) */
   bool compressed;
   bool unk_mipmapped;
   bool srgb;
   bool srgb_2_channel;
   bool page_aligned_layers;
};

struct agx_apple9_sampler_desc {
   enum agx_filter minify;
   enum agx_filter magnify;
   enum agx_mip_filter mip_filter;
   enum agx_wrap wrap_s;
   enum agx_wrap wrap_t;
   enum agx_wrap wrap_r;
   enum agx_border_colour border_colour;
   enum agx_compare_func compare_func;
   bool compare_enable;
   bool seamful_cube_maps;
   float min_lod;
   float max_lod;
   unsigned max_anisotropy;
};

struct agx_border_packed {
   uint32_t opaque[4];
};

struct agx_scissor_packed {
   uint32_t opaque[4];
};

struct agx_depth_bias_packed {
   uint32_t opaque[3];
};

struct agx_zls_control_packed {
   uint32_t opaque[2];
};

#define AGX_ZLS_CONTROL_Z_COMPRESS_MASK \
   ((UINT64_C(1) << 2) | (UINT64_C(1) << 6))
#define AGX_ZLS_CONTROL_S_COMPRESS_MASK \
   ((UINT64_C(1) << 4) | (UINT64_C(1) << 8))
#define AGX_ZLS_CONTROL_COMPRESS_MASK \
   (AGX_ZLS_CONTROL_Z_COMPRESS_MASK | AGX_ZLS_CONTROL_S_COMPRESS_MASK)

/* 4:6 unsigned fixed-point LOD clamp [0.0, 14.0] (truncating to 1/64 steps). */
static inline uint32_t
agx_pack_lod(float f)
{
   return (uint32_t)CLAMP(f * 64.0f, 0.0f, 896.0f);
}

static inline float
agx_unpack_lod(uint32_t fixed)
{
   return (float)fixed / 64.0f;
}

static inline void
agx_pack_scissor(struct agx_scissor_packed *out, uint16_t min_x, uint16_t max_x,
                 uint16_t min_y, uint16_t max_y, float min_z, float max_z)
{
   out->opaque[0] = (uint32_t)max_x | ((uint32_t)min_x << 16);
   out->opaque[1] = (uint32_t)max_y | ((uint32_t)min_y << 16);
   out->opaque[2] = fui(min_z);
   out->opaque[3] = fui(max_z);
}

static inline void
agx_pack_depth_bias(struct agx_depth_bias_packed *out, float depth_bias,
                    float slope_scale, float clamp)
{
   out->opaque[0] = fui(depth_bias);
   out->opaque[1] = fui(slope_scale);
   out->opaque[2] = fui(clamp);
}

static inline uint32_t
agx_pack_fragment_stencil(uint8_t write_mask, uint8_t read_mask,
                          enum agx_stencil_op depth_pass,
                          enum agx_stencil_op depth_fail,
                          enum agx_stencil_op stencil_fail,
                          enum agx_zs_func compare)
{
   return (uint32_t)write_mask | ((uint32_t)read_mask << 8) |
          (((uint32_t)depth_pass & 0x7u) << 16) |
          (((uint32_t)depth_fail & 0x7u) << 19) |
          (((uint32_t)stencil_fail & 0x7u) << 22) |
          (((uint32_t)compare & 0x7u) << 25);
}

static inline uint32_t
agx_pack_cull(bool cull_front, bool cull_back,
              enum agx_ppp_vertex flat_shading_vertex, bool depth_clip,
              bool depth_clamp, bool primitive_msaa, bool front_face_ccw,
              bool rasterizer_discard)
{
   return ((uint32_t)cull_front << 0) | ((uint32_t)cull_back << 1) |
          (((uint32_t)flat_shading_vertex & 0x3u) << 7) |
          ((uint32_t)depth_clip << 10) | ((uint32_t)depth_clamp << 11) |
          ((uint32_t)primitive_msaa << 15) | ((uint32_t)front_face_ccw << 16) |
          ((uint32_t)rasterizer_discard << 17);
}

static inline uint32_t
agx_pack_cr_ppp_control(bool opengl, bool enable_w_clamp,
                        bool default_point_size, uint32_t fixed_point_format)
{
   return ((uint32_t)opengl << 0) | ((uint32_t)enable_w_clamp << 1) |
          ((uint32_t)default_point_size << 8) |
          ((fixed_point_format & 1u) << 9);
}

static inline uint32_t
agx_pack_cr_isp_zls_pixels(uint32_t x, uint32_t y)
{
   assert(x >= 1 && x <= (1u << 15));
   assert(y >= 1 && y <= (1u << 15));
   return ((x - 1u) & 0x7fffu) | (((y - 1u) & 0x7fffu) << 15);
}

static inline uint32_t
agx_pack_cr_isp_zls_pixels_g17g(uint32_t x, uint32_t y)
{
   assert(x >= 1 && x <= (1u << 16));
   assert(y >= 1 && y <= (1u << 16));
   return ((x - 1u) & 0xffffu) | (((y - 1u) & 0xffffu) << 16);
}

static inline uint32_t
agx_pack_sparse_block(uint64_t address, bool unknown, bool enabled)
{
   assert((address & ((1u << 14) - 1)) == 0);
   assert((address >> (14 + 29)) == 0);
   return ((uint32_t)(address >> 14) & 0x1fffffffu) |
          ((uint32_t)unknown << 30) | ((uint32_t)enabled << 31);
}

#endif /* !__OPENCL_VERSION__ */
