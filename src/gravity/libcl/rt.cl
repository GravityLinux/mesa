/*
 * Copyright 2026 Gravity Linux contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Acceleration-structure encoder, copy/serialize, and query kernels for G17:
 * converts the common Vulkan binary BVH IR (src/vulkan/runtime/bvh) into the
 * hardware 8-wide format described in agx_rt.h.
 */
#include "agx_rt.h"

#define IR_TYPE(id)   ((id) & 3u)
#define IR_OFFSET(id) ((id) & ~3u)

static inline global uint32_t *
hdr_u32(global uint8_t *h, uint32_t off)
{
   return (global uint32_t *)(h + off);
}

static inline float
ir_area(struct agx_ir_aabb b)
{
   float dx = fmax(b.max[0] - b.min[0], 0.0f);
   float dy = fmax(b.max[1] - b.min[1], 0.0f);
   float dz = fmax(b.max[2] - b.min[2], 0.0f);
   return dx * dy + dy * dz + dz * dx;
}

static inline struct agx_ir_aabb
ir_node_aabb(global uint8_t *ir, uint32_t id)
{
   return *(global struct agx_ir_aabb *)(ir + IR_OFFSET(id));
}

static inline void
publish(global uint32_t *p, uint32_t v)
{
   atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release,
                          memory_scope_device);
   atomic_store_explicit((volatile global atomic_uint *)p, v,
                         memory_order_release, memory_scope_device);
}

static inline uint32_t
observe(global uint32_t *p)
{
   return atomic_load_explicit((volatile global atomic_uint *)p,
                               memory_order_acquire, memory_scope_device);
}

/* 2^(e - 127) for a biased exponent 1..254 */
static inline float
pow2_biased(uint32_t e)
{
   return agx_rt_u2f(e << 23);
}

/* Smallest biased exponent e with qmax * 2^(e - 127) >= hi - origin. */
static uint32_t
pick_exp(float origin, float hi, float qmax)
{
   float ext = (hi - origin) * (1.0f + 0x1p-20f);
   if (!(ext > 0.0f))
      return 1;
   int e = (int)((agx_rt_f2u(ext / qmax) >> 23) & 0xff);
   e = clamp(e, 1, 254);
   for (int i = 0; i < 4 && e < 254 && qmax * pow2_biased(e) < ext; ++i)
      e++;
   for (int i = 0; i < 4 && e > 1 && qmax * pow2_biased(e - 1) >= ext; ++i)
      e--;
   return (uint32_t)e;
}

struct frame {
   float o[3];
   float s[3];
   uint32_t ob[3]; /* bf16 origins */
   uint32_t e[3];
};

static struct frame
make_frame(struct agx_ir_aabb b, float qmax)
{
   struct frame f;
   for (int k = 0; k < 3; ++k) {
      f.ob[k] = agx_rt_bf16_floor(b.min[k]);
      f.o[k] = agx_rt_u2f(f.ob[k] << 16);
      f.e[k] = pick_exp(f.o[k], b.max[k], qmax);
      f.s[k] = pow2_biased(f.e[k]);
   }
   return f;
}

/* floor/ceil of (v - o) / s with an exactness correction so the decoded
 * value o + q * s never crosses v in the wrong direction.
 */
static uint32_t
q_floor(struct frame *f, int k, float v, float qmax)
{
   float q = floor((v - f->o[k]) / f->s[k]);
   if ((q * f->s[k] + f->o[k]) > v)
      q -= 1.0f;
   return (uint32_t)clamp(q, 0.0f, qmax);
}

static uint32_t
q_ceil(struct frame *f, int k, float v, float qmax)
{
   float q = ceil((v - f->o[k]) / f->s[k]);
   if ((q * f->s[k] + f->o[k]) < v)
      q += 1.0f;
   return (uint32_t)clamp(q, 0.0f, qmax);
}

/* Collapse the binary IR below `src` into up to 8 children. Collapsed IR
 * nodes are marked so their invocations exit.
 */
static uint32_t
collapse(global uint8_t *ir, global struct agx_ir_box_node *src,
         uint32_t children[8])
{
   uint32_t n = 0;
   for (int i = 0; i < 2; ++i) {
      if (src->children[i] != AGX_IR_INVALID)
         children[n++] = src->children[i];
   }

   while (n < 8) {
      int best = -1;
      float best_area = -INFINITY;
      for (uint32_t i = 0; i < n; ++i) {
         if (IR_TYPE(children[i]) != AGX_IR_INTERNAL)
            continue;
         float a = ir_area(ir_node_aabb(ir, children[i]));
         if (a > best_area) {
            best_area = a;
            best = (int)i;
         }
      }
      if (best < 0)
         break;

      global struct agx_ir_box_node *c =
         (global struct agx_ir_box_node *)(ir + IR_OFFSET(children[best]));
      uint32_t g0 = c->children[0], g1 = c->children[1];

      if (g0 == AGX_IR_INVALID) {
         g0 = g1;
         g1 = AGX_IR_INVALID;
      }
      if (g0 == AGX_IR_INVALID) {
         children[best] = children[--n];
      } else {
         children[best] = g0;
         if (g1 != AGX_IR_INVALID)
            children[n++] = g1;
      }
   }
   return n;
}

/* Canonical quad from an IR triangle (+ optional pair). */
static void
encode_quad(global struct agx_rt_quad *dst, global uint8_t *ir, uint32_t id,
            uint32_t has_quads, uint32_t *flags_out)
{
   global struct agx_ir_triangle_node *t =
      (global struct agx_ir_triangle_node *)(ir + IR_OFFSET(id));
   uint32_t geom = t->geometry_id_and_flags & 0x00ffffffu;
   bool opaque = (t->geometry_id_and_flags & AGX_IR_GEOMETRY_OPAQUE) != 0;
   float v[4][3];
   uint32_t prim_a = t->triangle_id, prim_b = t->triangle_id;
   uint32_t rot_a = 0, rot_b = 0;
   bool paired = false;

   if (has_quads) {
      global struct agx_ir_triangle_quad *q =
         (global struct agx_ir_triangle_quad *)((global uint8_t *)t +
                                                sizeof(struct agx_ir_triangle_node));
      if (q->triangle_id != AGX_IR_QUAD_UNUSED) {
         uint32_t e0 = (q->triangle_id >> 28) & 3; /* tri0 edge e0 -> e0+1 */
         uint32_t e1 = (q->triangle_id >> 30) & 3; /* tri1 edge, opposite way */
         rot_a = (e0 + 2) % 3;
         rot_b = e1;
         for (int k = 0; k < 3; ++k)
            for (int c = 0; c < 3; ++c)
               v[k][c] = t->coords[(k + rot_a) % 3][c];
         for (int c = 0; c < 3; ++c)
            v[3][c] = q->coords[c];
         prim_b = q->triangle_id & 0x0fffffffu;
         paired = true;
      }
   }
   if (!paired) {
      for (int k = 0; k < 3; ++k)
         for (int c = 0; c < 3; ++c)
            v[k][c] = t->coords[k][c];
      for (int c = 0; c < 3; ++c)
         v[3][c] = t->coords[2][c];
   }

   uint32_t flags = AGX_RT_LEAF_QUAD |
                    (opaque ? AGX_RT_LEAF_OPAQUE : AGX_RT_LEAF_NONOPAQUE) |
                    (geom << 8);
   dst->flags = flags;
   for (int k = 0; k < 4; ++k) {
      dst->x[k] = v[k][0];
      dst->y[k] = v[k][1];
      dst->z[k] = v[k][2];
   }
   dst->geometry = geom;
   dst->prim[0] = prim_a | (rot_a << AGX_RT_PRIM_ROT_SHIFT);
   dst->prim[1] = prim_b | (rot_b << AGX_RT_PRIM_ROT_SHIFT);
   *flags_out = flags;
}

static void
encode_box(global struct agx_rt_box *dst, global uint8_t *ir, uint32_t id,
           uint32_t *flags_out)
{
   global struct agx_ir_aabb_node *a =
      (global struct agx_ir_aabb_node *)(ir + IR_OFFSET(id));
   uint32_t geom = a->geometry_id_and_flags & 0x00ffffffu;
   bool opaque = (a->geometry_id_and_flags & AGX_IR_GEOMETRY_OPAQUE) != 0;
   uint32_t flags = AGX_RT_LEAF_BOX | (geom << 8);
   dst->flags = flags;
   for (int c = 0; c < 3; ++c) {
      dst->min[c] = a->aabb.min[c];
      dst->max[c] = a->aabb.max[c];
   }
   dst->geometry = (opaque ? 0x80000000u : 0u) | geom;
   dst->prim = a->primitive_id;
   dst->pad[0] = dst->pad[1] = dst->pad[2] = 0;
   *flags_out = flags;
}

static void
encode_instance(constant struct agx_rt_encode_args *a, uint32_t rec_off,
                uint32_t id, uint32_t *flags_out)
{
   global uint8_t *out = a->out, *ir = a->ir;
   global struct agx_ir_instance_node *s =
      (global struct agx_ir_instance_node *)(ir + IR_OFFSET(id));
   global struct agx_rt_instance *d = (global struct agx_rt_instance *)(out + rec_off);

   /* inverse of the 3x4 affine (row-major rows r: m[r][0..2] | t[r]) */
   float a00 = s->otw[0][0], a01 = s->otw[0][1], a02 = s->otw[0][2];
   float a10 = s->otw[1][0], a11 = s->otw[1][1], a12 = s->otw[1][2];
   float a20 = s->otw[2][0], a21 = s->otw[2][1], a22 = s->otw[2][2];
   float c00 = a11 * a22 - a12 * a21, c01 = a02 * a21 - a01 * a22, c02 = a01 * a12 - a02 * a11;
   float c10 = a12 * a20 - a10 * a22, c11 = a00 * a22 - a02 * a20, c12 = a02 * a10 - a00 * a12;
   float c20 = a10 * a21 - a11 * a20, c21 = a01 * a20 - a00 * a21, c22 = a00 * a11 - a01 * a10;
   float det = a00 * c00 + a01 * c10 + a02 * c20;
   float id_ = det != 0.0f ? 1.0f / det : 0.0f;
   float inv[3][3] = {{c00 * id_, c01 * id_, c02 * id_},
                      {c10 * id_, c11 * id_, c12 * id_},
                      {c20 * id_, c21 * id_, c22 * id_}};
   float t[3];
   for (int r = 0; r < 3; ++r)
      t[r] = -(inv[r][0] * s->otw[0][3] + inv[r][1] * s->otw[1][3] +
               inv[r][2] * s->otw[2][3]);

   d->flags = AGX_RT_LEAF_INSTANCE;
   d->blas_id = 0;
   d->options_sbt = ((s->sbt_offset_and_flags >> 24) & 0xf) |
                    ((s->sbt_offset_and_flags & 0x00ffffffu) << 4);
   d->mask = s->custom_instance_and_mask >> 24;
   for (int col = 0; col < 3; ++col)
      for (int r = 0; r < 3; ++r)
         d->world_to_object[col * 3 + r] = inv[r][col];
   for (int r = 0; r < 3; ++r)
      d->world_to_object[9 + r] = t[r];

   global struct agx_rt_header *bh =
      (global struct agx_rt_header *)(s->base_ptr + AGX_RT_HEADER_OFFSET);
   d->blas_id = (bh->size >> 4) << 1;
   for (int c = 0; c < 3; ++c) {
      d->blas_min[c] = bh->root_min[c];
      d->blas_max[c] = bh->root_max[c];
   }
   d->blas_va = s->base_ptr;
   d->instance_id = s->instance_id;
   d->custom_index = s->custom_instance_and_mask & 0x00ffffffu;
   uint32_t xf = a->xform_table + s->instance_id * AGX_RT_XFORM_SIZE;
   d->xform_offset = (int64_t)xf - (int64_t)rec_off;
   for (int i = 0; i < 4; ++i)
      d->pad[i] = 0;

   /* forward transform (column-major) and index table entry */
   global float *f = (global float *)(out + xf);
   for (int col = 0; col < 4; ++col)
      for (int r = 0; r < 3; ++r)
         f[col * 3 + r] = s->otw[r][col];
   global uint32_t *ix = (global uint32_t *)(out + a->index_table +
                                             s->instance_id * AGX_RT_INDEX_SIZE);
   ix[0] = rec_off + 4;
   ix[1] = 0;
   ix[2] = 2;
   ix[3] = 0;

   *flags_out = AGX_RT_LEAF_INSTANCE;
}

static inline struct agx_ir_aabb
aabb_union(struct agx_ir_aabb x, struct agx_ir_aabb y)
{
   for (int c = 0; c < 3; ++c) {
      x.min[c] = fmin(x.min[c], y.min[c]);
      x.max[c] = fmax(x.max[c], y.max[c]);
   }
   return x;
}

static inline struct agx_ir_aabb
aabb_empty(void)
{
   struct agx_ir_aabb b;
   for (int c = 0; c < 3; ++c) {
      b.min[c] = INFINITY;
      b.max[c] = -INFINITY;
   }
   return b;
}

static struct agx_ir_aabb
leaf_bounds(constant struct agx_rt_encode_args *a, uint32_t off, uint32_t id)
{
   struct agx_ir_aabb b;
   if (a->kind == AGX_RT_TRIANGLES) {
      global struct agx_rt_quad *q = (global struct agx_rt_quad *)(a->out + off);
      b.min[0] = fmin(fmin(q->x[0], q->x[1]), fmin(q->x[2], q->x[3]));
      b.min[1] = fmin(fmin(q->y[0], q->y[1]), fmin(q->y[2], q->y[3]));
      b.min[2] = fmin(fmin(q->z[0], q->z[1]), fmin(q->z[2], q->z[3]));
      b.max[0] = fmax(fmax(q->x[0], q->x[1]), fmax(q->x[2], q->x[3]));
      b.max[1] = fmax(fmax(q->y[0], q->y[1]), fmax(q->y[2], q->y[3]));
      b.max[2] = fmax(fmax(q->z[0], q->z[1]), fmax(q->z[2], q->z[3]));
   } else {
      b = ir_node_aabb(a->ir, id);
   }
   return b;
}

static uint32_t
encode_node_step(constant struct agx_rt_encode_args *a,
                 global struct agx_ir_box_node **cur_ptr,
                 uint32_t node_off, bool single_node)
{
   global struct agx_ir_box_node *src = *cur_ptr;
   global uint8_t *ir = a->ir, *out = a->out;
   uint32_t ch[8];
   uint32_t n = collapse(ir, src, ch);

   uint32_t inner[8], ninner = 0;
   uint32_t lv[16], nlv = 0;
   uint32_t slot_ref[8], nls = 0;
   uint32_t twin_mask = 0;
   for (uint32_t i = 0; i < n; ++i) {
      if (IR_TYPE(ch[i]) != AGX_IR_INTERNAL)
         continue;
      global struct agx_ir_box_node *c =
         (global struct agx_ir_box_node *)(ir + IR_OFFSET(ch[i]));
      uint32_t g0 = c->children[0], g1 = c->children[1];
      if (a->kind == AGX_RT_TRIANGLES && g0 != AGX_IR_INVALID &&
          g1 != AGX_IR_INVALID && IR_TYPE(g0) != AGX_IR_INTERNAL &&
          IR_TYPE(g1) != AGX_IR_INTERNAL) {
         twin_mask |= 1u << i;
      } else {
         inner[ninner++] = ch[i];
      }
   }
   for (uint32_t i = 0; i < n; ++i) {
      bool twin = twin_mask & (1u << i);
      if (IR_TYPE(ch[i]) == AGX_IR_INTERNAL && !twin)
         continue;
      if (twin) {
         global struct agx_ir_box_node *c =
            (global struct agx_ir_box_node *)(ir + IR_OFFSET(ch[i]));
         slot_ref[nls++] = (2u << 4) | nlv;
         lv[nlv++] = c->children[0];
         lv[nlv++] = c->children[1];
      } else {
         slot_ref[nls++] = (1u << 4) | nlv;
         lv[nlv++] = ch[i];
      }
   }

   uint32_t lsz = a->kind == AGX_RT_TRIANGLES ? AGX_RT_QUAD_SIZE
                  : a->kind == AGX_RT_AABBS   ? AGX_RT_BOX_SIZE
                                              : AGX_RT_INST_SIZE;
   uint32_t qpa = 0, numa = 0;
   if (a->kind == AGX_RT_TRIANGLES && nlv) {
      numa = (nlv + 3) / 4;
      qpa = (nlv + numa - 1) / numa;
   }
   uint32_t bytes = (numa + ninner) * 64 + nlv * lsz;
   uint32_t units = (bytes + 63) / 64;
   uint32_t block = units ? atomic_fetch_add(
                               (volatile global atomic_uint *)hdr_u32(a->ir_header, AGX_IR_HEADER_DST_NODE),
                               units)
                          : 0;

   global struct agx_ir_box_node *next_node = NULL;
   uint32_t next_off = AGX_IR_NULL_OFFSET;
   global uint32_t *q_ctrl = a->work_queue;
   global uint32_t *q_entries = a->work_queue + 4;
   if (ninner > 0) {
      next_node = (global struct agx_ir_box_node *)(ir + IR_OFFSET(inner[0]));
      next_off = block + numa;
      if (ninner > 1) {
         uint32_t extra = ninner - 1;
         atomic_fetch_add_explicit((volatile global atomic_uint *)&q_ctrl[2],
                                   extra, memory_order_acq_rel,
                                   memory_scope_device);
         uint32_t slot = atomic_fetch_add_explicit(
            (volatile global atomic_uint *)&q_ctrl[1], extra,
            memory_order_acq_rel, memory_scope_device);
         for (uint32_t k = 1; k < ninner; ++k) {
            uint32_t s = slot + k - 1;
            atomic_store_explicit(
               (volatile global atomic_uint *)&q_entries[2 * s + 1],
               block + numa + k, memory_order_relaxed, memory_scope_device);
            publish(&q_entries[2 * s], IR_OFFSET(inner[k]) | 1u);
         }
      }
   } else if (!single_node) {
      uint32_t prev = atomic_fetch_sub_explicit(
         (volatile global atomic_uint *)&q_ctrl[2], 1u, memory_order_acq_rel,
         memory_scope_device);
      if (prev == 0)
         publish(&q_ctrl[3], 1u);
   }

   /* leaf records */
   uint32_t fl0 = 0;
   bool mixed = false, has_tris = a->kind == AGX_RT_TRIANGLES;
   uint32_t lbase = block * 64 + (numa + ninner) * 64;
   for (uint32_t j = 0; j < nlv; ++j) {
      uint32_t fl = 0, off = lbase + j * lsz;
      if (a->kind == AGX_RT_TRIANGLES)
         encode_quad((global struct agx_rt_quad *)(out + off), ir, lv[j], a->has_quads, &fl);
      else if (a->kind == AGX_RT_AABBS)
         encode_box((global struct agx_rt_box *)(out + off), ir, lv[j], &fl);
      else
         encode_instance(a, off, lv[j], &fl);
      if (j == 0)
         fl0 = fl;
      else if ((fl & 0xffu) != (fl0 & 0xffu))
         mixed = true;
   }

   /* A nodes: 8-bit quantized quad vertices, floored */
   for (uint32_t an = 0; an < numa; ++an) {
      uint32_t j0 = an * qpa, j1 = min(j0 + qpa, nlv);
      struct agx_ir_aabb ab = aabb_empty();
      for (uint32_t j = j0; j < j1; ++j)
         ab = aabb_union(ab, leaf_bounds(a, lbase + j * lsz, lv[j]));
      struct frame f = make_frame(ab, 255.0f);
      global uint8_t *A = out + block * 64 + an * 64;
      A[0] = 0x06;
      A[1] = (uint8_t)f.e[2];
      for (int c = 0; c < 3; ++c) {
         A[2 + 2 * c] = (uint8_t)(f.ob[c] & 0xff);
         A[3 + 2 * c] = (uint8_t)(f.ob[c] >> 8);
      }
      A[8] = (uint8_t)f.e[0];
      A[9] = (uint8_t)f.e[1];
      for (int i = 10; i < 16; ++i)
         A[i] = 0;
      for (uint32_t s = 0; s < 4; ++s) {
         global uint8_t *chd = A + 16 + s * 12;
         uint32_t j = j0 + s;
         if (j >= j1) {
            for (int i = 0; i < 12; ++i)
               chd[i] = (i & 3) == 0 ? 0x11 : 0;
            continue;
         }
         global struct agx_rt_quad *qd = (global struct agx_rt_quad *)(out + lbase + j * lsz);
         for (int vv = 0; vv < 4; ++vv) {
            chd[(3 - vv) * 3 + 2] = (uint8_t)q_floor(&f, 0, qd->x[vv], 255.0f);
            chd[(3 - vv) * 3 + 1] = (uint8_t)q_floor(&f, 1, qd->y[vv], 255.0f);
            chd[(3 - vv) * 3 + 0] = (uint8_t)q_floor(&f, 2, qd->z[vv], 255.0f);
         }
      }
   }

   /* slot k bounds */
   uint32_t nslots = ninner + nls;
   struct agx_ir_aabb nb = aabb_empty();
   for (uint32_t k = 0; k < nslots; ++k) {
      if (k < ninner) {
         nb = aabb_union(nb, ir_node_aabb(ir, inner[k]));
      } else {
         uint32_t r = slot_ref[k - ninner], j0 = r & 15, cnt = r >> 4;
         for (uint32_t j = j0; j < j0 + cnt; ++j)
            nb = aabb_union(nb, leaf_bounds(a, lbase + j * lsz, lv[j]));
      }
   }
   struct frame f = make_frame(nb, 127.0f);

   uint32_t kind0 = a->kind == AGX_RT_TRIANGLES ? (AGX_RT_KIND_QUADS | (qpa << 1))
                    : a->kind == AGX_RT_AABBS   ? AGX_RT_KIND_BOXES
                                                : AGX_RT_KIND_INSTANCES;
   uint32_t leafbyte = nlv == 0 ? AGX_RT_LEAF_MIXED
                       : mixed  ? ((fl0 & AGX_RT_LEAF_QUAD) | AGX_RT_LEAF_MIXED)
                                : (fl0 & 0xff);
   uint32_t cc = agx_rt_count_code(nls, ninner);
   if (has_tris && nlv)
      cc |= 0x40;
   uint32_t H[8] = {
      (f.e[0] << 8) | kind0, f.ob[0], f.ob[1], f.ob[2],
      (f.e[1] << 8) | f.e[2], block >> 16, block & 0xffff, (leafbyte << 8) | cc,
   };

   global uint32_t *w = (global uint32_t *)(out + node_off * 64);
   for (uint32_t k = 0; k < 8; ++k) {
      uint64_t C = 0;
      if (k < nslots) {
         struct agx_ir_aabb b;
         uint32_t ref = 0;
         if (k < ninner) {
            b = ir_node_aabb(ir, inner[k]);
         } else {
            ref = slot_ref[k - ninner];
            uint32_t j0 = ref & 15, cnt = ref >> 4;
            b = leaf_bounds(a, lbase + j0 * lsz, lv[j0]);
            if (cnt == 2)
               b = aabb_union(b, leaf_bounds(a, lbase + (j0 + 1) * lsz, lv[j0 + 1]));
         }
         C = agx_rt_bchild(ref, q_floor(&f, 0, b.min[0], 127.0f),
                           q_floor(&f, 1, b.min[1], 127.0f),
                           q_floor(&f, 2, b.min[2], 127.0f),
                           q_ceil(&f, 0, b.max[0], 127.0f),
                           q_ceil(&f, 1, b.max[1], 127.0f),
                           q_ceil(&f, 2, b.max[2], 127.0f));
      }
      w[2 * k] = (H[k] & 0xffff) | (uint32_t)((C & 0xffff) << 16);
      w[2 * k + 1] = (uint32_t)(C >> 16);
   }
   *cur_ptr = next_node;
   return next_off;
}

KERNEL(64)
libagx_rt_encode(constant struct agx_rt_encode_args *a)
{
   uint32_t gid = cl_global_id.x;
   uint32_t count = *hdr_u32(a->ir_header, AGX_IR_HEADER_INTERNAL_COUNT);
   if (count == 0 || gid >= count)
      return;

   global struct agx_ir_box_node *nodes =
      (global struct agx_ir_box_node *)(a->ir + a->internal_offset);
   if (count == 1) {
      if (gid == 0) {
         *hdr_u32(a->ir_header, AGX_IR_HEADER_DST_NODE) = a->first_block;
         global struct agx_ir_box_node *root = &nodes[0];
         encode_node_step(a, &root, 0, true);
      }
      return;
   }
   global uint32_t *q_ctrl = a->work_queue;
   global uint32_t *q_entries = a->work_queue + 4;

   global struct agx_ir_box_node *cur = NULL;
   uint32_t off = AGX_IR_NULL_OFFSET;
   uint32_t state = 0; /* 0 = idle, 1 = waiting for slot entry, 2 = has node */
   uint32_t slot = 0;

   if (gid == 0) {
      publish(hdr_u32(a->ir_header, AGX_IR_HEADER_DST_NODE), a->first_block);
      atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release,
                             memory_scope_device);
      cur = &nodes[count - 1];
      off = 0;
      state = 2;
   }

   while (true) {
      if (state == 0) {
         if (observe(&q_ctrl[3]) != 0)
            break;
         uint32_t h = observe(&q_ctrl[0]);
         uint32_t t = observe(&q_ctrl[1]);
         if (h < t) {
            slot = atomic_fetch_add_explicit(
               (volatile global atomic_uint *)&q_ctrl[0], 1u,
               memory_order_acq_rel, memory_scope_device);
            if (slot >= count)
               break;
            state = 1;
         }
      }
      if (state == 1) {
         uint32_t v = observe(&q_entries[2 * slot]);
         if (v != 0) {
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire,
                                   memory_scope_device);
            cur = (global struct agx_ir_box_node *)(a->ir + (v & ~1u));
            off = atomic_load_explicit(
               (volatile global atomic_uint *)&q_entries[2 * slot + 1],
               memory_order_relaxed, memory_scope_device);
            state = 2;
         } else if (observe(&q_ctrl[3]) != 0) {
            break;
         }
      }
      if (state == 2) {
         off = encode_node_step(a, &cur, off, false);
         if (off == AGX_IR_NULL_OFFSET)
            state = 0;
      }
   }
}

KERNEL(1)
libagx_rt_header(constant struct agx_rt_header_args *a)
{
   global struct agx_rt_header *h = (global struct agx_rt_header *)(a->out + AGX_RT_HEADER_OFFSET);
   uint32_t active = *hdr_u32(a->ir_header, AGX_IR_HEADER_ACTIVE_LEAVES);
   uint32_t used = *hdr_u32(a->ir_header, AGX_IR_HEADER_DST_NODE);
   if (active == 0)
      used = a->first_block;

   h->flags = 0x0300f032u | (a->kind == AGX_RT_TRIANGLES ? 0x20000000u : 0) |
              (a->kind == AGX_RT_INSTANCES ? 0x80000000u : 0);
   h->flags2 = 0x08000000u;
   h->size = used * 64;
   h->kind = a->kind;
   if (active == 0) {
      for (int c = 0; c < 3; ++c) {
         h->root_min[c] = NAN;
         h->root_max[c] = NAN;
      }
      global uint32_t *root = (global uint32_t *)a->out;
      for (int i = 0; i < 16; ++i)
         root[i] = 0;
   } else {
      global int32_t *mn = (global int32_t *)a->ir_header;
      for (int c = 0; c < 3; ++c) {
         int32_t lo = mn[c], hi = mn[3 + c];
         h->root_min[c] = agx_rt_u2f(lo < 0 ? 0x80000000u - (uint32_t)lo : (uint32_t)lo);
         h->root_max[c] = agx_rt_u2f(hi < 0 ? 0x80000000u - (uint32_t)hi : (uint32_t)hi);
      }
   }
   for (int i = 0; i < 6; ++i)
      h->table_off[i] = h->size;
   h->self_va = a->self_va;
   h->instance_count = a->kind == AGX_RT_INSTANCES ? a->leaf_count : 0;
   h->index_table = a->index_table;
   h->xform_table = a->xform_table;
   h->first_block = a->first_block;
   h->one = 1;
   uint32_t hw_flags = 0;
   if (a->kind == AGX_RT_INSTANCES) {
      if ((a->self_va & 0x3fful) != 0ul)
         hw_flags |= AGX_RT_TLAS_HW_UNALIGNED;
      if (active == 0) {
         hw_flags |= AGX_RT_TLAS_HW_EMPTY;
      } else {
         uint32_t ninst = a->leaf_count;
         if (ninst > 64u)
            hw_flags |= AGX_RT_TLAS_HW_MANY_INST;
         for (uint32_t i = 0; i < ninst; ++i) {
            uint32_t ei = *(global const uint32_t *)(a->out + a->index_table +
                                                     i * AGX_RT_INDEX_SIZE);
            if (ei < 4u || ei - 4u + AGX_RT_INST_SIZE > h->size)
               continue;
            global const struct agx_rt_instance *ii =
               (global const struct agx_rt_instance *)(a->out + (ei - 4u));
            if ((ii->blas_va & 0x3fful) != 0ul)
               hw_flags |= AGX_RT_TLAS_HW_UNALIGNED;
            if ((ii->options_sbt & 0xfu) != 0u || (ii->options_sbt >> 4) >= 31000u)
               hw_flags |= AGX_RT_TLAS_HW_INST_FLAGS;
            if ((hw_flags & AGX_RT_TLAS_HW_MANY_INST) == 0u &&
                ii->blas_va != 0u) {
               bool dup_blas = false;
               for (uint32_t j = 0u; j < ninst; ++j) {
                  if (j == i)
                     continue;
                  uint32_t ej = *(global const uint32_t *)(a->out + a->index_table +
                                                           j * AGX_RT_INDEX_SIZE);
                  if (ej < 4u || ej - 4u + AGX_RT_INST_SIZE > h->size)
                     continue;
                  global const struct agx_rt_instance *ij =
                     (global const struct agx_rt_instance *)(a->out + (ej - 4u));
                  if (ij->blas_va != ii->blas_va)
                     continue;
                  dup_blas = true;
                  if (j > i && (hw_flags & AGX_RT_TLAS_HW_DUP_XFORM) == 0u) {
                     bool same = true;
                     for (int k = 0; k < 12; ++k) {
                        if (as_uint(ii->world_to_object[k]) != as_uint(ij->world_to_object[k])) {
                           same = false;
                           break;
                        }
                     }
                     if (same)
                        hw_flags |= AGX_RT_TLAS_HW_DUP_XFORM;
                  }
               }
               global struct agx_rt_instance *iout =
                  (global struct agx_rt_instance *)(a->out + (ei - 4u));
               iout->blas_id = (iout->blas_id & ~1u) | (dup_blas ? 0u : 1u);
            }
         }
      }
   }
   h->pad0[0] = hw_flags;
   h->pad0[1] = 0;
   h->pad0[2] = 0;
   h->levels = a->kind == AGX_RT_INSTANCES ? 3 : 1;
   h->magic = 0x01000000u;
}

static void
copy_layout(constant struct agx_rt_copy_args *a, uint32_t *skip_src,
            uint32_t *skip_dst, global struct agx_rt_header **sh)
{
   *skip_src = 0;
   *skip_dst = 0;
   if (a->mode == AGX_RT_COPY_DESERIALIZE) {
      global uint64_t *ser = (global uint64_t *)a->src;
      *skip_src = AGX_RT_SERIAL_HEADER + (uint32_t)ser[6] * 8;
   }
   *sh = (global struct agx_rt_header *)(a->src + *skip_src + AGX_RT_HEADER_OFFSET);
   if (a->mode == AGX_RT_COPY_SERIALIZE) {
      uint32_t ninst = (*sh)->kind == AGX_RT_INSTANCES ? (*sh)->instance_count : 0;
      *skip_dst = AGX_RT_SERIAL_HEADER + ninst * 8;
   }
}

KERNEL(64)
libagx_rt_copy(constant struct agx_rt_copy_args *a)
{
   uint32_t skip_src, skip_dst;
   global struct agx_rt_header *sh;
   copy_layout(a, &skip_src, &skip_dst, &sh);

   uint32_t o = cl_global_id.x * 8;
   if (o < sh->size)
      *(global uint2 *)(a->dst + skip_dst + o) = *(global uint2 *)(a->src + skip_src + o);
}

KERNEL(64)
libagx_rt_copy_fixup(constant struct agx_rt_copy_args *a)
{
   uint32_t gid = cl_global_id.x;
   uint32_t skip_src, skip_dst;
   global struct agx_rt_header *sh;
   copy_layout(a, &skip_src, &skip_dst, &sh);
   global uint8_t *src = a->src, *dst = a->dst;
   uint32_t size = sh->size;
   uint32_t ninst = sh->kind == AGX_RT_INSTANCES ? sh->instance_count : 0;

   if (gid == 0) {
      if (a->mode == AGX_RT_COPY_SERIALIZE) {
         for (int i = 0; i < 16; ++i) {
            dst[i] = a->driver_uuid[i];
            dst[16 + i] = a->compat_uuid[i];
         }
         global uint64_t *ser = (global uint64_t *)dst;
         ser[4] = (uint64_t)(skip_dst + size); /* serialized size */
         ser[5] = (uint64_t)size;              /* deserialized size */
         ser[6] = (uint64_t)ninst;
      } else {
         global struct agx_rt_header *dh =
            (global struct agx_rt_header *)(dst + AGX_RT_HEADER_OFFSET);
         dh->self_va = (uint64_t)dst;
      }
   }

   if (gid >= ninst)
      return;

   uint32_t ent = *(global uint32_t *)(src + skip_src + sh->index_table + gid * AGX_RT_INDEX_SIZE);
   bool valid = ent >= 4 && ent - 4 + AGX_RT_INST_SIZE <= size;
   uint32_t rec = ent - 4;

   if (a->mode == AGX_RT_COPY_SERIALIZE) {
      uint64_t va = valid ? ((global struct agx_rt_instance *)(src + rec))->blas_va : 0;
      ((global uint64_t *)(dst + AGX_RT_SERIAL_HEADER))[gid] = va;
   } else if (a->mode == AGX_RT_COPY_DESERIALIZE && valid) {
      uint64_t new_va = ((global uint64_t *)(src + AGX_RT_SERIAL_HEADER))[gid];
      ((global struct agx_rt_instance *)(dst + rec))->blas_va = new_va;
      if ((new_va & 0x3fful) != 0ul) {
         global struct agx_rt_header *dh =
            (global struct agx_rt_header *)(dst + AGX_RT_HEADER_OFFSET);
         atomic_fetch_or_explicit((volatile global atomic_uint *)&dh->pad0[0],
                                  AGX_RT_TLAS_HW_UNALIGNED,
                                  memory_order_relaxed, memory_scope_device);
      }
   }
}

KERNEL(1)
libagx_rt_query(constant struct agx_rt_query_args *a)
{
   global struct agx_rt_header *h =
      (global struct agx_rt_header *)(a->as + AGX_RT_HEADER_OFFSET);
   uint64_t ninst = h->kind == AGX_RT_INSTANCES ? (uint64_t)h->instance_count : 0;
   uint64_t val = 0;
   if (a->kind == AGX_RT_QUERY_COMPACTED_SIZE || a->kind == AGX_RT_QUERY_SIZE)
      val = (uint64_t)h->size;
   else if (a->kind == AGX_RT_QUERY_SERIALIZATION_SIZE)
      val = (uint64_t)AGX_RT_SERIAL_HEADER + ninst * 8 + (uint64_t)h->size;
   else if (a->kind == AGX_RT_QUERY_SERIALIZATION_BLAS_PTRS)
      val = ninst;

   *a->report = val;
   *a->avail = 1;
}

KERNEL(32)
libagx_copy_uint(global uint32_t *dest, global uint32_t *src)
{
   dest[cl_global_id.x] = src[cl_global_id.x];
}
