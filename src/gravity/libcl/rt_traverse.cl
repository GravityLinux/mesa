/*
 * Copyright 2026 Gravity Linux contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Apple G17 (M5) 8-wide BVH traversal and intersection helpers, inlined into
 * Vulkan shaders via libagx (vtn_bindgen2) for VK_KHR_ray_query and
 * VK_KHR_ray_tracing_pipeline.
 */
#include "agx_rt.h"

/* SPIR-V SpvRayFlagsMask bits (match spirv.h). */
#define HK_RAY_FLAG_OPAQUE                  0x001u
#define HK_RAY_FLAG_NO_OPAQUE               0x002u
#define HK_RAY_FLAG_TERMINATE_ON_FIRST_HIT  0x004u
#define HK_RAY_FLAG_SKIP_CLOSEST_HIT        0x008u
#define HK_RAY_FLAG_CULL_BACK_FACING        0x010u
#define HK_RAY_FLAG_CULL_FRONT_FACING       0x020u
#define HK_RAY_FLAG_CULL_OPAQUE             0x040u
#define HK_RAY_FLAG_CULL_NO_OPAQUE          0x080u
#define HK_RAY_FLAG_SKIP_TRIANGLES          0x100u
#define HK_RAY_FLAG_SKIP_AABBS              0x200u

/* VkGeometryInstanceFlagBitsKHR in agx_rt_instance.options_sbt[3:0]. */
#define HK_INST_FLAG_CULL_DISABLE           0x1u
#define HK_INST_FLAG_FLIP_FACING            0x2u
#define HK_INST_FLAG_FORCE_OPAQUE           0x4u
#define HK_INST_FLAG_FORCE_NO_OPAQUE        0x8u

static inline bool
rt_slab_intersect(float3 bmin, float3 bmax, float3 orig, float3 dir,
                  float tmin, float tmax, float *tnear_out)
{
   float tlo = tmin;
   float thi = tmax;

   for (int c = 0; c < 3; ++c) {
      float d = c == 0 ? dir.x : (c == 1 ? dir.y : dir.z);
      float o = c == 0 ? orig.x : (c == 1 ? orig.y : orig.z);
      float lo_b = c == 0 ? bmin.x : (c == 1 ? bmin.y : bmin.z);
      float hi_b = c == 0 ? bmax.x : (c == 1 ? bmax.y : bmax.z);

      if (d == 0.0f) {
         if (o < lo_b || o > hi_b)
            return false;
      } else {
         float inv_d = 1.0f / d;
         float t0 = (lo_b - o) * inv_d;
         float t1 = (hi_b - o) * inv_d;
         float mn = fmin(t0, t1);
         /* Conservative robust slab padding (Ize 2013, 1 + 2*gamma(3)) so
          * rounding on 1/d never falsely culls a ray grazing a flat/edge AABB. */
         float mx = fmax(t0, t1) * 1.00000048f;
         tlo = fmax(tlo, mn);
         thi = fmin(thi, mx);
      }
   }

   if (tlo > thi)
      return false;
   *tnear_out = tlo;
   return true;
}

static inline bool
rt_effective_opaque(bool geom_opaque, uint32_t inst_options_sbt,
                    uint32_t ray_flags)
{
   bool opaque = geom_opaque;
   if (inst_options_sbt & HK_INST_FLAG_FORCE_OPAQUE)
      opaque = true;
   else if (inst_options_sbt & HK_INST_FLAG_FORCE_NO_OPAQUE)
      opaque = false;

   if (ray_flags & HK_RAY_FLAG_OPAQUE)
      opaque = true;
   else if (ray_flags & HK_RAY_FLAG_NO_OPAQUE)
      opaque = false;

   return opaque;
}

/* Check an AS root header and AABB. Returns 0 on null/empty/NaN/miss, or
 * (kind + 1) on hit: 1 = TRIANGLES, 2 = AABBS, 3 = INSTANCES.
 */
uint32_t
libagx_rt_check_root(uint64_t as_va, float3 orig, float3 dir, float tmin,
                     float tmax)
{
   if (as_va == 0)
      return 0;
   if (!(tmin <= tmax))
      return 0;
   if (isnan(orig.x) || isnan(orig.y) || isnan(orig.z) ||
       isnan(dir.x) || isnan(dir.y) || isnan(dir.z))
      return 0;

   global const struct agx_rt_header *h =
      (global const struct agx_rt_header *)(as_va + AGX_RT_HEADER_OFFSET);
   float3 bmin = (float3)(h->root_min[0], h->root_min[1], h->root_min[2]);
   float3 bmax = (float3)(h->root_max[0], h->root_max[1], h->root_max[2]);
   if (isnan(bmin.x) || isnan(bmin.y) || isnan(bmin.z) ||
       isnan(bmax.x) || isnan(bmax.y) || isnan(bmax.z))
      return 0;

   float tnear;
   if (!rt_slab_intersect(bmin, bmax, orig, dir, tmin, tmax, &tnear))
      return 0;

   return h->kind + 1u;
}

/* Evaluate an 8-wide B-node, testing all child quantized AABBs and sorting
 * hit slots farthest-to-nearest (so the caller pushes farthest first and pops
 * nearest first).
 *
 * Returns uint4:
 *   .x: hit slot indices packed into 4-bit nibbles (low nibble pushed first)
 *   .y: hit_count | (ninner << 8)
 *   .z: block + numa (64-byte block offset of inner B-node 0)
 *   .w: (block + numa + ninner) * 4 (16-byte unit offset of leaf record 0)
 */
uint4
libagx_rt_eval_bnode(uint64_t bvh_base, uint32_t node_off, uint32_t bvh_kind,
                     float3 orig, float3 dir, float tmin, float tmax,
                     uint32_t ray_flags)
{
   global const uint32_t *w =
      (global const uint32_t *)(bvh_base + ((uint64_t)node_off << 6));

   uint32_t H0 = w[0] & 0xffffu;
   uint32_t H1 = w[2] & 0xffffu;
   uint32_t H2 = w[4] & 0xffffu;
   uint32_t H3 = w[6] & 0xffffu;
   uint32_t H4 = w[8] & 0xffffu;
   uint32_t H5 = w[10] & 0xffffu;
   uint32_t H6 = w[12] & 0xffffu;
   uint32_t H7 = w[14] & 0xffffu;

   float3 node_orig = (float3)(agx_rt_u2f(H1 << 16),
                               agx_rt_u2f(H2 << 16),
                               agx_rt_u2f(H3 << 16));
   float3 scale = (float3)(agx_rt_u2f((H0 >> 8) << 23),
                           agx_rt_u2f((H4 >> 8) << 23),
                           agx_rt_u2f((H4 & 0xffu) << 23));

   uint32_t block = (H5 << 16) | H6;
   uint32_t cc = H7 & 0x3fu;
   uint32_t ninner, nleaf_slots;
   if (cc == 0x3fu) {
      ninner = 0;
      nleaf_slots = 8;
   } else if (cc == 0x00u) {
      ninner = 8;
      nleaf_slots = 0;
   } else {
      ninner = cc & 7u;
      nleaf_slots = cc >> 3;
   }
   uint32_t nslots = ninner + nleaf_slots;
   if (nslots == 0 || nslots > 8)
      return (uint4)(0, 0, 0, 0);

   uint32_t numa = 0;
   if (bvh_kind == AGX_RT_TRIANGLES && nleaf_slots > 0) {
      uint32_t last_k = nslots - 1;
      uint32_t ref_last = (w[2 * last_k] >> 16) & 0x3fu;
      uint32_t nlv = (ref_last & 15u) + (ref_last >> 4);
      numa = (nlv + 3u) >> 2;
   }

   bool skip_leaves =
      (bvh_kind == AGX_RT_TRIANGLES && (ray_flags & HK_RAY_FLAG_SKIP_TRIANGLES)) ||
      (bvh_kind == AGX_RT_AABBS && (ray_flags & HK_RAY_FLAG_SKIP_AABBS));
   uint32_t test_slots = skip_leaves ? ninner : nslots;

   float t0 = -INFINITY, t1 = -INFINITY, t2 = -INFINITY, t3 = -INFINITY;
   float t4 = -INFINITY, t5 = -INFINITY, t6 = -INFINITY, t7 = -INFINITY;
   uint32_t s0 = 0xfu, s1 = 0xfu, s2 = 0xfu, s3 = 0xfu;
   uint32_t s4 = 0xfu, s5 = 0xfu, s6 = 0xfu, s7 = 0xfu;
   uint32_t nhits = 0;

#define RT_TEST_SLOT(K) do { \
      if ((K) < test_slots) { \
         uint64_t C = ((uint64_t)(w[2 * (K)] >> 16)) | ((uint64_t)w[2 * (K) + 1] << 16); \
         uint32_t hz = (uint32_t)((C >> 6) & 0x7fu); \
         uint32_t hy = (uint32_t)((C >> 13) & 0x7fu); \
         uint32_t hx = (uint32_t)((C >> 20) & 0x7fu); \
         uint32_t lz = (uint32_t)((C >> 27) & 0x7fu); \
         uint32_t ly = (uint32_t)((C >> 34) & 0x7fu); \
         uint32_t lx = (uint32_t)((C >> 41) & 0x7fu); \
         float3 bmin = node_orig + (float3)((float)lx, (float)ly, (float)lz) * scale; \
         float3 bmax = node_orig + (float3)((float)hx, (float)hy, (float)hz) * scale; \
         float tn; \
         if (rt_slab_intersect(bmin, bmax, orig, dir, tmin, tmax, &tn)) { \
            t##K = tn; \
            s##K = (K); \
            ++nhits; \
         } \
      } \
   } while (0)

   RT_TEST_SLOT(0);
   RT_TEST_SLOT(1);
   RT_TEST_SLOT(2);
   RT_TEST_SLOT(3);
   RT_TEST_SLOT(4);
   RT_TEST_SLOT(5);
   RT_TEST_SLOT(6);
   RT_TEST_SLOT(7);
#undef RT_TEST_SLOT

   /* Branchless 19-pair sorting network: descending by tnear, hits before misses
    * (so farthest hit is in s0 and pushed first, nearest hit is popped first).
    */
#define RT_CSWAP(A, B) do { \
      bool sw = (s##A == 0xfu && s##B != 0xfu) || \
                (s##A != 0xfu && s##B != 0xfu && t##A < t##B); \
      float ft = sw ? t##B : t##A; \
      t##B = sw ? t##A : t##B; \
      t##A = ft; \
      uint32_t st = sw ? s##B : s##A; \
      s##B = sw ? s##A : s##B; \
      s##A = st; \
   } while (0)

   RT_CSWAP(0, 1); RT_CSWAP(2, 3); RT_CSWAP(4, 5); RT_CSWAP(6, 7);
   RT_CSWAP(0, 2); RT_CSWAP(1, 3); RT_CSWAP(4, 6); RT_CSWAP(5, 7);
   RT_CSWAP(1, 2); RT_CSWAP(5, 6);
   RT_CSWAP(0, 4); RT_CSWAP(1, 5); RT_CSWAP(2, 6); RT_CSWAP(3, 7);
   RT_CSWAP(2, 4); RT_CSWAP(3, 5);
   RT_CSWAP(1, 2); RT_CSWAP(3, 4); RT_CSWAP(5, 6);
#undef RT_CSWAP

   uint32_t packed = s0 | (s1 << 4) | (s2 << 8) | (s3 << 12) |
                     (s4 << 16) | (s5 << 20) | (s6 << 24) | (s7 << 28);

   uint32_t block_numa = block + numa;
   uint32_t lbase_16 = (block_numa + ninner) * 4u;
   return (uint4)(packed, nhits | (ninner << 8), block_numa, lbase_16);
}

static inline float
rt_edge_det(float x0, float y0, float x1, float y1)
{
   bool swap = (x0 > x1) || (x0 == x1 && y0 > y1);
   float px = swap ? x1 : x0;
   float py = swap ? y1 : y0;
   float qx = swap ? x0 : x1;
   float qy = swap ? y0 : y1;
   float d = px * qy - py * qx;
   return swap ? -d : d;
}

static inline bool
rt_edge_tiebreak(float v0x, float v0y, float v1x, float v1y, bool flip)
{
   float tx = flip ? (v0x - v1x) : (v1x - v0x);
   if (tx == 0.0f)
      return (flip ? (v0y - v1y) : (v1y - v0y)) < 0.0f;
   return tx < 0.0f;
}

static inline bool
rt_vertex_tiebreak(float v0x, float v1x, float v2x, bool flip)
{
   float a = flip ? (v2x - v0x) : (v1x - v0x);
   float b = flip ? (v1x - v0x) : (v2x - v0x);
   return a <= 0.0f && b > 0.0f;
}

/* Watertight Woop ray-triangle intersection against triangle tri_idx (0 or 1)
 * of a G17G quad leaf. Un-rotates barycentrics to original application order.
 *
 * Returns uint4:
 *   .x: as_uint(t)
 *   .y: as_uint(bary_u)
 *   .z: as_uint(bary_v)
 *   .w: bit 0 = hit, bit 1 = opaque, bit 2 = frontface, bit 3 = paired
 */
#pragma OPENCL FP_CONTRACT OFF
uint4
libagx_rt_intersect_quad(uint64_t quad_va, uint32_t tri_idx, float3 orig,
                         float3 dir, float tmin, float tmax, uint32_t ray_flags,
                         uint32_t inst_options_sbt)
{
   global const struct agx_rt_quad *q =
      (global const struct agx_rt_quad *)quad_va;
   uint32_t p0_word = q->prim[0];
   uint32_t p1_word = q->prim[1];
   bool paired = (p0_word != p1_word);
   uint32_t base_flags = paired ? 8u : 0u;

   if (ray_flags & HK_RAY_FLAG_SKIP_TRIANGLES)
      return (uint4)(0, 0, 0, base_flags);

   bool geom_opaque = (q->flags & AGX_RT_LEAF_OPAQUE) != 0;
   bool opaque = rt_effective_opaque(geom_opaque, inst_options_sbt, ray_flags);
   if ((opaque && (ray_flags & HK_RAY_FLAG_CULL_OPAQUE)) ||
       (!opaque && (ray_flags & HK_RAY_FLAG_CULL_NO_OPAQUE)))
      return (uint4)(0, 0, 0, base_flags);

   float3 p0, p1, p2;
   uint32_t rot;
   if (tri_idx == 0) {
      p0 = (float3)(q->x[0], q->y[0], q->z[0]);
      p1 = (float3)(q->x[1], q->y[1], q->z[1]);
      p2 = (float3)(q->x[2], q->y[2], q->z[2]);
      rot = p0_word >> AGX_RT_PRIM_ROT_SHIFT;
   } else {
      p0 = (float3)(q->x[2], q->y[2], q->z[2]);
      p1 = (float3)(q->x[1], q->y[1], q->z[1]);
      p2 = (float3)(q->x[3], q->y[3], q->z[3]);
      rot = p1_word >> AGX_RT_PRIM_ROT_SHIFT;
   }

   /* Choose dominant axis kz and shear axes kx, ky preserving handedness. */
   float ax_d = fabs(dir.x), ay_d = fabs(dir.y), az_d = fabs(dir.z);
   int kz;
   if (ax_d >= ay_d && ax_d >= az_d)
      kz = 0;
   else if (ay_d >= az_d)
      kz = 1;
   else
      kz = 2;

   float dz = kz == 0 ? dir.x : (kz == 1 ? dir.y : dir.z);
   if (dz == 0.0f)
      return (uint4)(0, 0, 0, base_flags);

   int kx = (kz + 1) % 3;
   int ky = (kx + 1) % 3;
   if (dz < 0.0f) {
      int tmp = kx;
      kx = ky;
      ky = tmp;
   }

   float dx = kx == 0 ? dir.x : (kx == 1 ? dir.y : dir.z);
   float dy = ky == 0 ? dir.x : (ky == 1 ? dir.y : dir.z);
   float sz = 1.0f / dz;
   float sx = dx * sz;
   float sy = dy * sz;

   float3 va = p0 - orig;
   float3 vb = p1 - orig;
   float3 vc = p2 - orig;

   float vax = kx == 0 ? va.x : (kx == 1 ? va.y : va.z);
   float vay = ky == 0 ? va.x : (ky == 1 ? va.y : va.z);
   float vaz = kz == 0 ? va.x : (kz == 1 ? va.y : va.z);
   float vbx = kx == 0 ? vb.x : (kx == 1 ? vb.y : vb.z);
   float vby = ky == 0 ? vb.x : (ky == 1 ? vb.y : vb.z);
   float vbz = kz == 0 ? vb.x : (kz == 1 ? vb.y : vb.z);
   float vcx = kx == 0 ? vc.x : (kx == 1 ? vc.y : vc.z);
   float vcy = ky == 0 ? vc.x : (ky == 1 ? vc.y : vc.z);
   float vcz = kz == 0 ? vc.x : (kz == 1 ? vc.y : vc.z);

   float ax = vax - sx * vaz;
   float ay = vay - sy * vaz;
   float bx = vbx - sx * vbz;
   float by = vby - sy * vbz;
   float cx = vcx - sx * vcz;
   float cy = vcy - sy * vcz;

   float u = rt_edge_det(cx, cy, bx, by);
   float v = rt_edge_det(ax, ay, cx, cy);
   float w = rt_edge_det(bx, by, ax, ay);

   bool cond_back = (u < 0.0f) || (v < 0.0f) || (w < 0.0f);
   bool cond_front = (u > 0.0f) || (v > 0.0f) || (w > 0.0f);
   if (cond_back && cond_front)
      return (uint4)(0, 0, 0, base_flags);

   float det = u + v + w;
   if (det == 0.0f)
      return (uint4)(0, 0, 0, base_flags);

   /* Watertight shared-edge and closed-fan shared-vertex tie-breaking.
    * Canonicalize to CCW orientation in sheared 2D space (flip = det < 0) so
    * adjacent triangles with opposite winding (e.g. back-facing or paired quad
    * triangles) still traverse their shared edge in opposite directions. */
   bool flip = (det < 0.0f);
   bool ea = (u == 0.0f), eb = (v == 0.0f), ec = (w == 0.0f);
   if (ea || eb || ec) {
      bool edge_ok = (ea && rt_edge_tiebreak(bx, by, cx, cy, flip)) ||
                     (eb && rt_edge_tiebreak(cx, cy, ax, ay, flip)) ||
                     (ec && rt_edge_tiebreak(ax, ay, bx, by, flip));
      if (!edge_ok)
         return (uint4)(0, 0, 0, base_flags);

      bool is_va = eb && ec;
      bool is_vb = ea && ec;
      bool is_vc = ea && eb;
      if (is_va || is_vb || is_vc) {
         bool vert_ok = (is_va && rt_vertex_tiebreak(ax, bx, cx, flip)) ||
                        (is_vb && rt_vertex_tiebreak(bx, cx, ax, flip)) ||
                        (is_vc && rt_vertex_tiebreak(cx, ax, bx, flip));
         if (!vert_ok)
            return (uint4)(0, 0, 0, base_flags);
      }
   }

   float az = sz * vaz;
   float bz = sz * vbz;
   float cz = sz * vcz;
   float T = u * az + v * bz + w * cz;
   float inv_det = 1.0f / det;
   float t = T * inv_det;
   if (!(t >= tmin && t <= tmax))
      return (uint4)(0, 0, 0, base_flags);

   bool frontface = (det > 0.0f);
   if (inst_options_sbt & HK_INST_FLAG_FLIP_FACING)
      frontface = !frontface;

   if (!(inst_options_sbt & HK_INST_FLAG_CULL_DISABLE)) {
      if ((frontface && (ray_flags & HK_RAY_FLAG_CULL_FRONT_FACING)) ||
          (!frontface && (ray_flags & HK_RAY_FLAG_CULL_BACK_FACING)))
         return (uint4)(0, 0, 0, base_flags);
   }

   /* Canonical weights (w0, w1, w2) for (p0, p1, p2) -> un-rotate to app order. */
   float w0 = u * inv_det;
   float w1 = v * inv_det;
   float w2 = w * inv_det;
   float bu, bv;
   if (rot == 0u) {
      bu = w1;
      bv = w2;
   } else if (rot == 1u) {
      bu = w0;
      bv = w1;
   } else {
      bu = w2;
      bv = w0;
   }

   uint32_t out_flags = base_flags | 1u | (opaque ? 2u : 0u) |
                        (frontface ? 4u : 0u);
   return (uint4)(as_uint(t), as_uint(bu), as_uint(bv), out_flags);
}

#pragma OPENCL FP_CONTRACT ON

/* Test a procedural AABB box leaf.
 * Returns uint4: (hit, opaque, prim_id, geometry_id).
 */
uint4
libagx_rt_intersect_box(uint64_t box_va, float3 orig, float3 dir, float tmin,
                        float tmax, uint32_t ray_flags,
                        uint32_t inst_options_sbt)
{
   if (ray_flags & HK_RAY_FLAG_SKIP_AABBS)
      return (uint4)(0, 0, 0, 0);

   global const struct agx_rt_box *b =
      (global const struct agx_rt_box *)box_va;
   bool geom_opaque = (b->geometry & 0x80000000u) != 0;
   bool opaque = rt_effective_opaque(geom_opaque, inst_options_sbt, ray_flags);
   if ((opaque && (ray_flags & HK_RAY_FLAG_CULL_OPAQUE)) ||
       (!opaque && (ray_flags & HK_RAY_FLAG_CULL_NO_OPAQUE)))
      return (uint4)(0, 0, 0, 0);

   float3 bmin = (float3)(b->min[0], b->min[1], b->min[2]);
   float3 bmax = (float3)(b->max[0], b->max[1], b->max[2]);
   float tnear;
   if (!rt_slab_intersect(bmin, bmax, orig, dir, tmin, tmax, &tnear))
      return (uint4)(0, 0, 0, 0);

   return (uint4)(1u, opaque ? 1u : 0u, b->prim, b->geometry & 0x00ffffffu);
}

/* Transform a world-space point (is_point=1) or direction (is_point=0) into
 * object space using the instance's column-major 3x4 world_to_object matrix.
 */
float4
libagx_rt_xform_ray(uint64_t inst_va, float3 vec, uint32_t is_point)
{
   global const struct agx_rt_instance *inst =
      (global const struct agx_rt_instance *)inst_va;
   float3 c0 = (float3)(inst->world_to_object[0], inst->world_to_object[1],
                        inst->world_to_object[2]);
   float3 c1 = (float3)(inst->world_to_object[3], inst->world_to_object[4],
                        inst->world_to_object[5]);
   float3 c2 = (float3)(inst->world_to_object[6], inst->world_to_object[7],
                        inst->world_to_object[8]);
   float3 r = c0 * vec.x + c1 * vec.y + c2 * vec.z;
   if (is_point) {
      float3 c3 = (float3)(inst->world_to_object[9], inst->world_to_object[10],
                           inst->world_to_object[11]);
      r += c3;
   }
   return (float4)(r.x, r.y, r.z, 0.0f);
}

/* Load column `col` (0..3) of the instance's object-to-world (is_otw=1) or
 * world-to-object (is_otw=0) 4x3 column-major matrix.
 */
float4
libagx_rt_load_matrix_col(uint64_t inst_va, uint32_t is_otw, uint32_t col)
{
   global const struct agx_rt_instance *inst =
      (global const struct agx_rt_instance *)inst_va;
   global const float *m;
   if (is_otw) {
      m = (global const float *)((uint64_t)((int64_t)inst_va + inst->xform_offset));
   } else {
      m = inst->world_to_object;
   }
   uint32_t base = col * 3u;
   return (float4)(m[base], m[base + 1u], m[base + 2u], 0.0f);
}

/* Load un-rotated application vertex `vert_idx` (0..2) of triangle `tri_idx`
 * (0 or 1) from a quad leaf (for VK_KHR_ray_tracing_position_fetch).
 */
float4
libagx_rt_quad_vertex(uint64_t quad_va, uint32_t tri_idx, uint32_t vert_idx)
{
   global const struct agx_rt_quad *q =
      (global const struct agx_rt_quad *)quad_va;
   uint32_t rot = q->prim[tri_idx] >> AGX_RT_PRIM_ROT_SHIFT;
   uint32_t cidx = (vert_idx + 3u - rot) % 3u;
   uint32_t vi;
   if (tri_idx == 0) {
      vi = cidx;
   } else {
      vi = (cidx == 0) ? 2u : ((cidx == 1) ? 1u : 3u);
   }
   return (float4)(q->x[vi], q->y[vi], q->z[vi], 0.0f);
}

/* Check whether a top-level acceleration structure is eligible for native
 * Apple10 (M5 / G17G) hardware BVH8 traversal.
 */
uint32_t
libagx_rt_tlas_hw_ok(uint64_t as_va, uint32_t need_inst_lookup)
{
   if (as_va == 0u || (as_va & 0x3fful) != 0ul)
      return 0u;
   global const struct agx_rt_header *h =
      (global const struct agx_rt_header *)(as_va + AGX_RT_HEADER_OFFSET);
   if (h->kind != AGX_RT_INSTANCES)
      return 0u;
   uint32_t fl = h->pad0[0];
   uint32_t forbid = AGX_RT_TLAS_HW_INST_FLAGS | AGX_RT_TLAS_HW_EMPTY |
                     AGX_RT_TLAS_HW_UNALIGNED;
   if (need_inst_lookup)
      forbid |= AGX_RT_TLAS_HW_DUP_XFORM | AGX_RT_TLAS_HW_MANY_INST;
   return (fl & forbid) == 0u ? 1u : 0u;
}

/* Resolve the TLAS instance record VA that produced a hardware BLAS leaf hit. */
uint64_t
libagx_rt_find_instance(uint64_t tlas_va, uint64_t leaf_va, float3 w_orig,
                        float3 w_dir, float3 obj_orig, float3 obj_dir,
                        uint32_t cull_mask, uint32_t check_full_dir)
{
   if (tlas_va == 0u || leaf_va == 0u)
      return 0u;
   global const struct agx_rt_header *h =
      (global const struct agx_rt_header *)(tlas_va + AGX_RT_HEADER_OFFSET);
   uint32_t ninst = h->instance_count;
   uint32_t size = h->size;
   uint32_t idx_off = h->index_table;

   uint64_t best_va = 0u;
   float best_err = INFINITY;

   for (uint32_t i = 0; i < ninst; ++i) {
      uint32_t ent = *(global const uint32_t *)(tlas_va + idx_off +
                                                i * AGX_RT_INDEX_SIZE);
      if (ent < 4u || ent - 4u + AGX_RT_INST_SIZE > size)
         continue;
      uint64_t inst_va = tlas_va + (uint64_t)(ent - 4u);
      global const struct agx_rt_instance *inst =
         (global const struct agx_rt_instance *)inst_va;
      if ((inst->mask & cull_mask) == 0u)
         continue;
      uint64_t bva = inst->blas_va;
      if (bva == 0u || leaf_va < bva)
         continue;
      global const struct agx_rt_header *bh =
         (global const struct agx_rt_header *)(bva + AGX_RT_HEADER_OFFSET);
      if (leaf_va >= bva + (uint64_t)bh->size)
         continue;

      float3 c0 = (float3)(inst->world_to_object[0], inst->world_to_object[1],
                           inst->world_to_object[2]);
      float3 c1 = (float3)(inst->world_to_object[3], inst->world_to_object[4],
                           inst->world_to_object[5]);
      float3 c2 = (float3)(inst->world_to_object[6], inst->world_to_object[7],
                           inst->world_to_object[8]);
      float3 c3 = (float3)(inst->world_to_object[9], inst->world_to_object[10],
                           inst->world_to_object[11]);
      float3 oo = c0 * w_orig.x + c1 * w_orig.y + c2 * w_orig.z + c3;
      float3 od = c0 * w_dir.x + c1 * w_dir.y + c2 * w_dir.z;
      float err = fabs(oo.x - obj_orig.x) + fabs(oo.y - obj_orig.y) +
                  fabs(oo.z - obj_orig.z) + fabs(od.x - obj_dir.x);
      if (check_full_dir)
         err += fabs(od.y - obj_dir.y) + fabs(od.z - obj_dir.z);
      if (best_va == 0u || err < best_err) {
         best_err = err;
         best_va = inst_va;
      }
   }
   return best_va;
}
