/*
 * Copyright 2026 Gravity Linux contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Apple G17 (M5) ray-tracing acceleration-structure format, shared between
 * the host driver and the libagx build/query/traversal kernels (rt.cl).
 *
 * Clean-room: derived only from black-box observation of acceleration
 * structure data produced by our own Metal programs, and validated by having
 * the GPU traverse structures written by our own encoder.
 *
 * Layout of an acceleration structure (offsets from its base VA, which is
 * also the VA a TLAS instance and vkGetAccelerationStructureDeviceAddress
 * refer to):
 *
 *   0x000  root B node (64 B), traversal starts here
 *   0x040  header (struct agx_rt_header, 128 B); traversal reads only
 *          the root AABB
 *   0x0c0  TLAS only: forward transform table (48 B / instance) and
 *          instance index table (16 B / instance), padded to 64 B
 *   ...    node blocks. Each B node points (H5:H6, 64 B units) at a block
 *          laid out as [A nodes][inner B nodes][leaf records].
 */

#pragma once

#include "compiler/libcl/libcl.h"

#define AGX_RT_NODE_SIZE     64
#define AGX_RT_HEADER_OFFSET 0x40
#define AGX_RT_TABLES_OFFSET 0xc0
#define AGX_RT_QUAD_SIZE     64
#define AGX_RT_BOX_SIZE      48
#define AGX_RT_INST_SIZE     128
#define AGX_RT_XFORM_SIZE    48
#define AGX_RT_INDEX_SIZE    16

/* Leaf flag byte: low byte of each leaf first word and H7[15:8]. */
#define AGX_RT_LEAF_OPAQUE    0x08
#define AGX_RT_LEAF_NONOPAQUE 0x10
#define AGX_RT_LEAF_QUAD      0x40
#define AGX_RT_LEAF_BOX       0x18
#define AGX_RT_LEAF_INSTANCE  0x1a
#define AGX_RT_LEAF_MIXED     0x1f

/* H0[7:0] leaf kind for nodes with leaves (all bits are checked by HW). */
#define AGX_RT_KIND_QUADS     0xa0 /* | quads_per_a_node << 1 */
#define AGX_RT_KIND_BOXES     0x80
#define AGX_RT_KIND_INSTANCES 0xe1

/* Quad primitive-ID words: [29:0] primitive index, [31:30] rotation of the
 * application vertex order relative to the canonical quad vertices.
 */
#define AGX_RT_PRIM_ROT_SHIFT 30

/* TLAS hardware-RT capability flags stored in agx_rt_header.pad0[0]. */
#define AGX_RT_TLAS_HW_INST_FLAGS (1u << 0) /* any instance has Vk flags != 0 */
#define AGX_RT_TLAS_HW_DUP_XFORM  (1u << 1) /* duplicate (blas_va, world_to_object) */
#define AGX_RT_TLAS_HW_MANY_INST  (1u << 2) /* > 64 instances */
#define AGX_RT_TLAS_HW_EMPTY      (1u << 3) /* empty TLAS */
#define AGX_RT_TLAS_HW_UNALIGNED  (1u << 4) /* TLAS or BLAS VA not 1024B aligned */

enum agx_rt_kind {
   AGX_RT_TRIANGLES = 0,
   AGX_RT_AABBS = 1,
   AGX_RT_INSTANCES = 2,
};

/* Driver header at +0x40. Only root_min/root_max are read by traversal
 * (a NaN there makes every ray miss, which is how empty ASes are encoded).
 */
struct agx_rt_header {
   uint32_t flags;          /* 0x40: 0x0300f032 | 0x20000000 quads | 0x80000000 TLAS */
   uint32_t flags2;         /* 0x44: 0x08000000 */
   uint32_t size;           /* 0x48: bytes in use (compacted size) */
   uint32_t kind;           /* 0x4c: enum agx_rt_kind */
   float root_min[3];       /* 0x50 */
   float root_max[3];       /* 0x5c */
   uint32_t table_off[6];   /* 0x68: trailer/table offsets */
   uint32_t instance_count; /* 0x80: TLAS instance count */
   uint32_t index_table;    /* 0x84 */
   uint32_t xform_table;    /* 0x88 */
   uint32_t first_block;    /* 0x8c: 64 B units */
   uint64_t self_va;        /* 0x90: VA of this AS, patched by copies */
   uint64_t root_flags;     /* 0x98: vk BVH root flags (opacity summary) */
   uint32_t one;            /* 0xa0: 1 */
   uint32_t pad0[3];        /* 0xa4 */
   uint32_t levels;         /* 0xb0: 1 BLAS, 3 TLAS */
   uint32_t pad1;           /* 0xb4 */
   float sah_cost;          /* 0xb8 */
   uint32_t magic;          /* 0xbc: 0x01000000 */
};
static_assert(sizeof(struct agx_rt_header) == 0x80, "AS header size");

/* Instance record, 128 B. */
struct agx_rt_instance {
   uint32_t flags;             /* 0x00: AGX_RT_LEAF_INSTANCE */
   uint32_t blas_id;           /* 0x04: resource ID (not read by traversal) */
   uint32_t options_sbt;       /* 0x08: [3:0] Vk instance flags, [31:4] SBT offset */
   uint32_t mask;              /* 0x0c: 8-bit cull mask */
   float world_to_object[12];  /* 0x10: column-major 4 columns of 3 */
   float blas_min[3];          /* 0x40 */
   float blas_max[3];          /* 0x4c */
   uint64_t blas_va;           /* 0x58 */
   uint32_t instance_id;       /* 0x60 */
   uint32_t custom_index;      /* 0x64 */
   int64_t xform_offset;       /* 0x68: signed byte offset from this record to its forward transform */
   uint32_t pad[4];            /* 0x70 */
};
static_assert(sizeof(struct agx_rt_instance) == AGX_RT_INST_SIZE, "instance size");

/* Quad leaf, 64 B. Triangle A = (v0 v1 v2), B = (v2 v1 v3). */
struct agx_rt_quad {
   uint32_t flags;       /* AGX_RT_LEAF_QUAD | opacity | geometry << 8 */
   float x[4], y[4], z[4];
   uint32_t geometry;
   uint32_t prim[2];
};
static_assert(sizeof(struct agx_rt_quad) == AGX_RT_QUAD_SIZE, "quad size");

/* Procedural box leaf, 48 B. */
struct agx_rt_box {
   uint32_t flags;       /* AGX_RT_LEAF_BOX | geometry << 8 */
   float min[3], max[3];
   uint32_t geometry;    /* [31] opaque, [29:0] geometry index */
   uint32_t prim;
   uint32_t pad[3];
};
static_assert(sizeof(struct agx_rt_box) == AGX_RT_BOX_SIZE, "box size");

/* Mirrors of the common Vulkan BVH IR (src/vulkan/runtime/bvh/
 * vk_bvh_defines.h). The host asserts the offsets match.
 */
#define AGX_IR_TRIANGLE       0
#define AGX_IR_INTERNAL       1
#define AGX_IR_INSTANCE       2
#define AGX_IR_AABB           3
#define AGX_IR_INVALID        0xffffffffu
#define AGX_IR_UNKNOWN_OFFSET 0xffffffffu
#define AGX_IR_NULL_OFFSET    0xfffffffeu
#define AGX_IR_GEOMETRY_OPAQUE (1u << 31)
#define AGX_IR_QUAD_UNUSED    0xffffffffu

struct agx_ir_aabb {
   float min[3], max[3];
};

struct agx_ir_box_node {
   struct agx_ir_aabb aabb;
   uint32_t children[2];
   uint32_t bvh_offset;
   uint32_t flags;
};
static_assert(sizeof(struct agx_ir_box_node) == 40, "IR box node");

struct agx_ir_triangle_node {
   struct agx_ir_aabb aabb;
   float coords[3][3];
   uint32_t triangle_id;
   uint32_t geometry_id_and_flags;
};
static_assert(sizeof(struct agx_ir_triangle_node) == 68, "IR triangle node");

struct agx_ir_triangle_quad {
   uint32_t triangle_id; /* [27:0] id1, [29:28] tri0 shared edge, [31:30] tri1 shared edge */
   float coords[3];
};

struct agx_ir_aabb_node {
   struct agx_ir_aabb aabb;
   uint32_t primitive_id;
   uint32_t geometry_id_and_flags;
};

struct agx_ir_instance_node {
   struct agx_ir_aabb aabb;
   uint64_t base_ptr;
   uint32_t custom_instance_and_mask;
   uint32_t sbt_offset_and_flags;
   float otw[3][4]; /* row-major VkTransformMatrixKHR */
   uint32_t instance_id;
   uint32_t root_flags;
};
static_assert(sizeof(struct agx_ir_instance_node) == 96, "IR instance node");

/* The fields of vk_ir_header the encoder uses (offsets asserted on the host). */
#define AGX_IR_HEADER_ACTIVE_LEAVES  24
#define AGX_IR_HEADER_INTERNAL_COUNT 32
#define AGX_IR_HEADER_DST_NODE       76

struct agx_rt_encode_args {
   DEVICE(uint8_t) ir;          /* IR base: node ids are offsets from here */
   DEVICE(uint8_t) ir_header;   /* struct vk_ir_header */
   DEVICE(uint8_t) out;         /* destination AS */
   DEVICE(uint32_t) work_queue; /* [head, tail, in_flight_m1, done, (ir_off|1, dst_off)...] */
   uint32_t internal_offset;    /* byte offset of the internal nodes from ir */
   uint32_t leaf_count;         /* IR leaves (upper bound) */
   uint32_t kind;               /* enum agx_rt_kind */
   uint32_t ir_leaf_size;       /* sizeof IR leaf incl. quad extension */
   uint32_t has_quads;
   uint32_t first_block;        /* 64 B units */
   uint32_t xform_table;        /* TLAS: byte offsets of the tables */
   uint32_t index_table;
};

struct agx_rt_header_args {
   DEVICE(uint8_t) ir_header;
   DEVICE(uint8_t) out;
   uint64_t self_va;
   uint32_t kind;
   uint32_t first_block;
   uint32_t leaf_count;
   uint32_t xform_table;
   uint32_t index_table;
   uint32_t pad;
};

enum agx_rt_copy_mode {
   AGX_RT_COPY_CLONE = 0,       /* also compaction: copies header.size bytes */
   AGX_RT_COPY_SERIALIZE = 1,
   AGX_RT_COPY_DESERIALIZE = 2,
};

struct agx_rt_copy_args {
   DEVICE(uint8_t) src;
   DEVICE(uint8_t) dst;
   uint8_t driver_uuid[16];
   uint8_t compat_uuid[16];
   uint32_t mode;
   uint32_t pad;
};

enum agx_rt_query_kind {
   AGX_RT_QUERY_COMPACTED_SIZE = 0,
   AGX_RT_QUERY_SERIALIZATION_SIZE = 1,
   AGX_RT_QUERY_SERIALIZATION_BLAS_PTRS = 2,
   AGX_RT_QUERY_SIZE = 3,
};

struct agx_rt_query_args {
   DEVICE(uint8_t) as;
   DEVICE(uint64_t) report;
   DEVICE(uint32_t) avail;
   uint32_t kind;
   uint32_t pad;
};

/* Size of the Vulkan serialization header before the AS bytes. */
#define AGX_RT_SERIAL_HEADER 56

/* ---- packing helpers (C and CL) ---------------------------------------- */

static inline uint32_t
agx_rt_f2u(float f)
{
#ifdef __OPENCL_VERSION__
   return as_uint(f);
#else
   union { float f; uint32_t u; } x = {f};
   return x.u;
#endif
}

static inline float
agx_rt_u2f(uint32_t u)
{
#ifdef __OPENCL_VERSION__
   return as_float(u);
#else
   union { uint32_t u; float f; } x = {u};
   return x.f;
#endif
}

/* bf16 rounded toward -inf, so a node origin never exceeds the true min. */
static inline uint32_t
agx_rt_bf16_floor(float f)
{
   uint32_t u = agx_rt_f2u(f);
   uint32_t h = u >> 16;
   if ((u & 0xffff) && (u & 0x80000000u))
      h++;
   return h;
}

/* Count code in H7[5:0]: leaf children follow the inner children. */
static inline uint32_t
agx_rt_count_code(uint32_t nleaf, uint32_t ninner)
{
   if (nleaf == 8)
      return 0x3f;
   if (ninner == 8)
      return 0x00;
   return (nleaf << 3) | ninner;
}

/* Packed B-node child: 6-bit ref and 7-bit quantized box. */
static inline uint64_t
agx_rt_bchild(uint32_t ref, uint32_t lx, uint32_t ly, uint32_t lz, uint32_t hx,
              uint32_t hy, uint32_t hz)
{
   return (uint64_t)(ref & 0x3f) | ((uint64_t)(hz & 0x7f) << 6) |
          ((uint64_t)(hy & 0x7f) << 13) | ((uint64_t)(hx & 0x7f) << 20) |
          ((uint64_t)(lz & 0x7f) << 27) | ((uint64_t)(ly & 0x7f) << 34) |
          ((uint64_t)(lx & 0x7f) << 41);
}
