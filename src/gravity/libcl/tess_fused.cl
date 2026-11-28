/*
 * Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl.h"

/* Closed-form parallel tessellator math for fused OBJECT(VS+TCS) -> MESH(TES)
 * hardware-mesh tessellation. All 16.16 fixed-point coordinates, strip
 * stitching, ring indexing, and triangle winding match src/poly/cl/tessellator.h
 * bit-for-bit to satisfy Vulkan tessellation invariance rules 2, 3, 4, and 8.
 */

#define TESS_SPACING_EQUAL_ID     0u
#define TESS_SPACING_FRAC_ODD_ID  1u
#define TESS_SPACING_FRAC_EVEN_ID 2u

#define TESS_FXP_ONE        65536u
#define TESS_FXP_ONE_HALF   32768u
#define TESS_FXP_ONE_THIRD  0x00005555u
#define TESS_FXP_TWO_THIRDS 0x0000aaaau

#define TESS_ODD_MIN_PLUS_EPS      (1.0f + 1.0f / 65536.0f)
#define TESS_ODD_MIN_PLUS_HALF_EPS (1.0f + 0.5f / 65536.0f)

#define TESS_FLAG_ALL_ONES (1u << 1)

static inline float
tess_fxp_to_f32(uint fxp)
{
   return (float)fxp * (1.0f / 65536.0f);
}

static inline uint
tess_float_to_fxp(float val)
{
   return (uint)mad(val, 65536.0f, 0.5f);
}

static inline uint
tess_remove_msb(uint val)
{
   uint msb = 31u - clz(val);
   return val == 0u ? 0u : (val & ~(1u << msb));
}

static inline uint
tess_eval_1d_equal_k(uint n, uint num_half, bool odd, uint inv_n, uint k)
{
   bool flip = k >= num_half;
   uint j = flip ? (n - k) : k;
   bool is_mid = !odd & (j == num_half);
   uint q = j * inv_n;
   uint res = flip ? (TESS_FXP_ONE - q) : q;
   return is_mid ? TESS_FXP_ONE_HALF : res;
}

static inline uint
tess_eval_1d_frac_k(bool odd, uint ceil_int, uint split, uint inv_floor,
                    uint inv_ceil, uint frac, uint inv_frac, uint k)
{
   bool flip = k >= ceil_int;
   uint mirrored = (ceil_int << 1) - k - (odd ? 1u : 0u);
   uint j = flip ? mirrored : k;
   bool is_mid = (j == ceil_int);

   uint idx_floor = (split < j) ? (j - 1u) : j;
   uint loc_floor = idx_floor * inv_floor;
   uint loc_ceil = j * inv_ceil;
   uint lerp = loc_floor * inv_frac + loc_ceil * frac;
   uint q = (lerp + TESS_FXP_ONE_HALF) >> 16;
   uint res = flip ? (TESS_FXP_ONE - q) : q;
   return is_mid ? TESS_FXP_ONE_HALF : res;
}

/* Evaluates two 1D coordinates sharing one (spacing, n, f) factor context so
 * callers (e.g. Triangle UV evaluation) compute reciprocals and split points
 * once instead of duplicating factor setup per axis/edge branch. */
static inline uint2
tess_eval_1d_fxp_pair(uint spacing, uint n, float f, uint k0, uint k1)
{
   if (spacing == TESS_SPACING_EQUAL_ID) {
      bool odd = (n & 1u) != 0u;
      uint num_half = (n + 1u) >> 1;
      uint inv_n = tess_float_to_fxp(1.0f / (float)n);
      return (uint2)(tess_eval_1d_equal_k(n, num_half, odd, inv_n, k0),
                     tess_eval_1d_equal_k(n, num_half, odd, inv_n, k1));
   }

   bool odd = (spacing == TESS_SPACING_FRAC_ODD_ID);
   uint fxp_tess = tess_float_to_fxp(f);
   uint fxp_half = (fxp_tess + 1u) >> 1;
   if (odd)
      fxp_half += TESS_FXP_ONE_HALF;
   else
      fxp_half = (fxp_half == TESS_FXP_ONE_HALF) ? TESS_FXP_ONE : fxp_half;

   uint floor_int = fxp_half >> 16;
   uint ceil_int = (fxp_half + (TESS_FXP_ONE - 1u)) >> 16;
   uint fxp_floor = floor_int << 16;
   uint fxp_ceil = ceil_int << 16;
   uint frac = fxp_half - fxp_floor;

   uint split_raw;
   if (odd) {
      uint rm = tess_remove_msb(sub_sat(floor_int, 1u));
      split_raw = (floor_int == 1u) ? 0u : ((rm << 1) + 1u);
   } else {
      uint rm = tess_remove_msb(floor_int);
      split_raw = (rm << 1) + 1u;
   }
   uint split = (fxp_ceil == fxp_floor) ? (ceil_int + 1u) : split_raw;

   uint floor_segs = max(sub_sat(floor_int << 1, odd ? 1u : 0u), 1u);
   uint ceil_segs = max(sub_sat(ceil_int << 1, odd ? 1u : 0u), 1u);
   uint inv_floor = tess_float_to_fxp(1.0f / (float)floor_segs);
   uint inv_ceil = tess_float_to_fxp(1.0f / (float)ceil_segs);
   uint inv_frac = TESS_FXP_ONE - frac;

   return (uint2)(
      tess_eval_1d_frac_k(odd, ceil_int, split, inv_floor, inv_ceil, frac,
                          inv_frac, k0),
      tess_eval_1d_frac_k(odd, ceil_int, split, inv_floor, inv_ceil, frac,
                          inv_frac, k1));
}

static inline uint
tess_eval_1d_fxp(uint spacing, uint n, float f, uint k)
{
   return tess_eval_1d_fxp_pair(spacing, n, f, k, k).x;
}

static inline float
tess_eval_1d(uint spacing, uint n, float f, uint k)
{
   return tess_fxp_to_f32(tess_eval_1d_fxp(spacing, n, f, k));
}

/* Exact bitmask of positions in finalPointPositionTable(2..32) with bound < H
 * (H in [0..32]). Matches tessellator.h::StitchTransition bit-for-bit. */
static inline uint
tess_stitch_mask(uint h)
{
   uint k = sub_sat(h, 1u);
   uint b_msb = 31u - clz(k);
   uint r = k - (1u << b_msb);
   uint base = (b_msb == 0u) ? 0x00000000u :
               (b_msb == 1u) ? 0x00008000u :
               (b_msb == 2u) ? 0x00808080u :
               (b_msb == 3u) ? 0x08888888u : 0x2aaaaaaau;
   uint lvl  = (b_msb == 0u) ? 0x00008000u :
               (b_msb == 1u) ? 0x00800080u :
               (b_msb == 2u) ? 0x08080808u :
               (b_msb == 3u) ? 0x22222222u : 0x55555555u;
   uint stride = 32u >> b_msb;
   uint bits = (r + 1u) * stride;
   uint cut = (bits >= 32u) ? 0xffffffffu : ((1u << bits) - 1u);
   return (k == 0u) ? 0u : (base | (lvl & cut));
}

/* Single-pass strip stitcher with closed-form regular interior fast path
 * (n_out == n_in_seg + 2) and compact 5-step binary search fallback. */
static inline uint
tess_stitch_i_and_step(uint n_out, uint n_in_seg, uint t, bool need_step,
                       uint *out_step_i)
{
   if (n_out == n_in_seg + 2u) {
      uint n_in_p1 = n_in_seg + 1u;
      uint ii = (t - (n_in_p1 < t ? 1u : 0u)) >> 1;
      if (need_step) {
         uint ii_next = ((t + 1u) - (t >= n_in_p1 ? 1u : 0u)) >> 1;
         *out_step_i = (ii_next != ii) ? 1u : 0u;
      }
      return ii;
   }

   uint total = n_out + n_in_seg;
   uint h_o = n_out >> 1;
   uint k = n_in_seg >> 1;
   uint h_i = k + 1u;
   uint half_t = h_o + k;
   bool in_first, in_second;
   uint t_q;
   if (need_step) {
      in_first = t < half_t;
      uint rt_m1 = sub_sat(sub_sat(total, 1u), t);
      in_second = rt_m1 < half_t;
      t_q = in_first ? t : rt_m1;
   } else {
      in_first = half_t >= t;
      uint rt = sub_sat(total, t);
      in_second = half_t >= rt;
      t_q = in_first ? t : rt;
   }

   uint m_o = tess_stitch_mask(h_o);
   uint m_i = tess_stitch_mask(h_i);
   uint o_init = (h_o != 0u) ? 1u : 0u;
   uint rem = sub_sat(t_q, o_init);

   /* Prevent vtn_bindgen2 (whose OpenCL unstructured CFG path drops
    * OpLoopMerge DontUnroll) from unrolling this 5-step binary search into
    * 5x duplicated popcounts that blow the 16 KiB Apple9 L1I cache. */
   uint pos = 0u;
   __attribute__((opencl_unroll_hint(1)))
   for (uint step = (n_out > 64u) ? 32u : 16u; step != 0u; step >>= 1) {
      uint cand = pos + step;
      uint lo = (1u << cand) - 1u;
      uint c = popcount(m_i & lo) + popcount(m_o & lo);
      pos = (rem >= c) ? cand : pos;
   }

   uint lo = (1u << pos) - 1u;
   uint ci = popcount(m_i & lo);
   uint co = popcount(m_o & lo);
   uint sum = ci + co;
   uint bit_i = (m_i >> pos) & 1u;
   uint extra = (sum < rem) ? bit_i : 0u;
   uint q = (o_init >= t_q) ? 0u : (ci + extra);

   if (need_step) {
      bool st_half = (t_q >= o_init) & (sum == rem) & (bit_i != 0u);
      bool is_first_mid = (t == half_t);
      uint mid_i = is_first_mid ? k : (k + 1u);
      bool mid_st = is_first_mid & ((n_in_seg & 1u) != 0u);
      *out_step_i = (in_first | in_second) ? (st_half ? 1u : 0u)
                                           : (mid_st ? 1u : 0u);
      return in_first ? q
                      : (in_second ? (n_in_seg - (q + (st_half ? 1u : 0u)))
                                   : mid_i);
   }
   return in_first ? q : (in_second ? (n_in_seg - q) : (k + 1u));
}

static inline float
tess_clamp_factor(float raw, uint spacing, float lo_override,
                  bool has_lo_override)
{
   float lo = (spacing == TESS_SPACING_FRAC_EVEN_ID) ? 2.0f : 1.0f;
   if (has_lo_override)
      lo = fmax(lo, lo_override);
   float hi = (spacing == TESS_SPACING_FRAC_ODD_ID) ? 63.0f : 64.0f;
   /* !(raw >= lo) catches both NaN and < lo deterministically. */
   float hi_clamped = fmin(raw, hi);
   float clamped = (raw >= lo) ? hi_clamped : lo;
   if (spacing == TESS_SPACING_EQUAL_ID)
      clamped = ceil(clamped);
   return clamped;
}

static inline uint
tess_seg_count_from_factor(float clamped, uint spacing)
{
   if (spacing == TESS_SPACING_EQUAL_ID)
      return (uint)clamped;
   bool odd = (spacing == TESS_SPACING_FRAC_ODD_ID);
   uint fxp = tess_float_to_fxp(clamped);
   uint f = fxp + (odd ? (TESS_FXP_ONE + 1u) : 1u);
   uint half_ceil = ((f >> 1) + (TESS_FXP_ONE - 1u)) >> 16;
   uint r = half_ceil << 1;
   return odd ? (r - 1u) : r;
}

/* Exact ceil(num / div) for bounded tessellation counts (num + div - 1 <= 8192,
 * div in [1..64]): constant-folds to 2-instruction multiply-shift. */
static inline uint
tess_div_round_up_const(uint num, uint div)
{
   if (div == 1u)
      return num;
   uint x = num + (div - 1u);
   if ((div & (div - 1u)) == 0u)
      return x >> ctz(div);
   uint magic = ((1u << 19) + div - 1u) / div;
   return (x * magic) >> 19;
}

/* =========================================================================
 * OBJECT Stage: Factor Clamping, Segment Counts & Child WG Classification
 * ========================================================================= */

float4
libagx_tess_clamp_outer(bool is_quad, uint spacing, float4 raw_out)
{
   float f0 = tess_clamp_factor(raw_out.x, spacing, 0.0f, false);
   float f1 = tess_clamp_factor(raw_out.y, spacing, 0.0f, false);
   float f2 = tess_clamp_factor(raw_out.z, spacing, 0.0f, false);
   float f3 = is_quad ? tess_clamp_factor(raw_out.w, spacing, 0.0f, false) : 1.0f;
   return (float4)(f0, f1, f2, f3);
}

float2
libagx_tess_clamp_inner(bool is_quad, uint spacing, float4 f_out, float2 raw_in)
{
   float maxf = fmax(fmax(f_out.x, f_out.y), f_out.z);
   if (is_quad)
      maxf = fmax(maxf, f_out.w);
   float m0 = fmax(maxf, raw_in.x);
   maxf = (raw_in.x >= 0.0f) ? m0 : maxf;
   if (is_quad) {
      float m1 = fmax(maxf, raw_in.y);
      maxf = (raw_in.y >= 0.0f) ? m1 : maxf;
   }

   bool has_lo = (spacing == TESS_SPACING_FRAC_ODD_ID);
   float in_lo = (TESS_ODD_MIN_PLUS_HALF_EPS < maxf) ? TESS_ODD_MIN_PLUS_EPS : 1.0f;

   float fi0 = tess_clamp_factor(raw_in.x, spacing, in_lo, has_lo);
   float fi1 = is_quad ? tess_clamp_factor(raw_in.y, spacing, in_lo, has_lo) : 1.0f;
   return (float2)(fi0, fi1);
}

/* Returns:
 *   .x = packed_n_out (n0 | n1<<8 | n2<<16 | n3<<24)
 *   .y = packed_n_in_flags (ni0 | ni1<<8 | flags<<16)
 *   .z = v_patch | (p_patch << 16)
 *   .w = (w_prefix & 0x7fff) | ((child_wgs & 0xffff) << 15) | (is_small << 31)
 */
uint4
libagx_tess_patch_counts(bool is_quad, uint spacing, float4 f_out, float2 f_in,
                         uint4 shape_info)
{
   uint max_v = shape_info.x;
   uint max_p = shape_info.y;
   uint p_strip = shape_info.z;
   uint chunk_sz = shape_info.w;

   uint n0 = tess_seg_count_from_factor(f_out.x, spacing);
   uint n1 = tess_seg_count_from_factor(f_out.y, spacing);
   uint n2 = tess_seg_count_from_factor(f_out.z, spacing);
   uint n3 = is_quad ? tess_seg_count_from_factor(f_out.w, spacing) : 1u;
   uint ni0 = tess_seg_count_from_factor(f_in.x, spacing);
   uint ni1 = is_quad ? tess_seg_count_from_factor(f_in.y, spacing) : 1u;

   bool all_ones = (spacing != TESS_SPACING_FRAC_EVEN_ID) &
                   (n0 == 1u) & (n1 == 1u) & (n2 == 1u) & (n3 == 1u) &
                   (ni0 == 1u) & (ni1 == 1u);

   uint min_in_seg = (spacing == TESS_SPACING_FRAC_ODD_ID) ? 3u : 2u;
   ni0 = all_ones ? 1u : max(ni0, min_in_seg);
   if (is_quad)
      ni1 = all_ones ? 1u : max(ni1, min_in_seg);

   uint v_patch_val, p_patch_val, w_prefix, child_wgs, whole_patch;

   if (is_quad) {
      uint outer_sum = (n0 + n1) + (n2 + n3);
      uint qu = sub_sat(ni0, 2u);
      uint qv = sub_sat(ni1, 2u);
      uint t_outer = outer_sum + ((qu + qv) << 1);
      uint v_patch = outer_sum + sub_sat(ni0, 1u) * sub_sat(ni1, 1u);
      uint p_patch = t_outer + ((qu * qv) << 1);
      v_patch_val = all_ones ? 4u : v_patch;
      p_patch_val = all_ones ? 2u : p_patch;
      whole_patch = (!all_ones & (v_patch <= max_v) & (p_patch <= max_p)) ? 1u : 0u;
      uint w_outer = tess_div_round_up_const(t_outer, p_strip);
      uint w_int = tess_div_round_up_const(qu * qv, chunk_sz);
      w_prefix = w_outer;
      child_wgs = (all_ones | (whole_patch != 0u)) ? 1u : (w_outer + w_int);
   } else {
      uint outer_sum = (n0 + n1) + n2;
      uint nim2 = sub_sat(ni0, 2u);
      uint p_int = ((nim2 * nim2) * 3u) >> 1;
      uint p_patch = (outer_sum + nim2 * 3u) + p_int;
      uint m = sub_sat(ni0, 1u) >> 1;
      uint even = (ni0 & 1u) ^ 1u;
      uint v_int = (m * (m + even)) * 3u + even;
      uint v_patch = outer_sum + v_int;
      v_patch_val = all_ones ? 3u : v_patch;
      p_patch_val = all_ones ? 1u : p_patch;
      whole_patch = (!all_ones & (v_patch <= max_v) & (p_patch <= max_p)) ? 1u : 0u;
      uint w_multi = tess_div_round_up_const(p_patch, chunk_sz);
      w_prefix = 0u;
      child_wgs = (all_ones | (whole_patch != 0u)) ? 1u : w_multi;
   }

   bool is_small = all_ones | (whole_patch != 0u);
   uint packed_n_out = n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
   uint flags = all_ones ? TESS_FLAG_ALL_ONES : 0u;
   uint packed_n_in_flags = ni0 | (ni1 << 8) | (flags << 16);
   uint vp_pk = v_patch_val | (p_patch_val << 16);
   uint wg_pk = (w_prefix & 0x7fffu) | ((child_wgs & 0xffffu) << 15) |
                (is_small ? (1u << 31) : 0u);
   return (uint4)(packed_n_out, packed_n_in_flags, vp_pk, wg_pk);
}

/* =========================================================================
 * MESH Stage: Shared Ring / Stitching Topology Helpers
 * ========================================================================= */

static inline uint
tess_ring_arc_local_idx(uint vbase, uint pos, uint start, uint ring_sz)
{
   uint off = (pos >= start) ? (pos - start) : ((pos + ring_sz) - start);
   return vbase + off;
}

static inline uint2
tess_ring_wrap_pair(uint lin, uint rs, bool check_ctr)
{
   uint next = lin + 1u;
   bool w0 = lin >= rs;
   bool w1 = next >= rs;
   if (check_ctr) {
      bool is_ctr = (rs == 1u);
      w0 = w0 | is_ctr;
      w1 = w1 | is_ctr;
   }
   return (uint2)(w0 ? 0u : lin, w1 ? 0u : next);
}

static inline uint3
tess_stitch_prim_tuple(bool is_r0, uint s_o, uint s_i, uint t_e, uint ov0,
                       uint ov1, uint iv0, uint iv1, bool step_i)
{
   uint mid_r0 = (s_o >> 1) + ((s_i + 1u) >> 1);
   bool rot_out_r0 = ((s_o & 1u) != 0u) & (t_e == mid_r0);

   uint mid_end = (s_i + 1u) & ~1u;
   bool rot_in_reg = mid_end >= t_e;
   uint last_t = sub_sat(s_o + s_i, 1u);
   bool rot_out_reg = (mid_end < t_e) & (t_e < last_t);

   bool rot_in = is_r0 ? false : rot_in_reg;
   bool rot_out = is_r0 ? rot_out_r0 : rot_out_reg;

   uint in_a = rot_in ? ov0 : iv0;
   uint in_b = rot_in ? iv1 : ov0;
   uint in_c = rot_in ? iv0 : iv1;

   uint out_a = rot_out ? iv0 : ov0;
   uint out_b = rot_out ? ov0 : ov1;
   uint out_c = rot_out ? ov1 : iv0;

   return step_i ? (uint3)(in_a, in_b, in_c) : (uint3)(out_a, out_b, out_c);
}

/* =========================================================================
 * MESH Stage: Quad Domain Topology & UV Evaluation
 * ========================================================================= */

static inline uint2
tess_quad_inner_perim_ij(uint pos, uint n_in_u, uint n_in_v)
{
   uint qu = sub_sat(n_in_u, 2u);
   uint qv = sub_sat(n_in_v, 2u);
   uint p1 = qv;
   uint p2 = p1 + qu;
   uint p3 = p2 + qv;
   uint um1 = n_in_u - 1u;
   uint vm1 = n_in_v - 1u;
   bool is_ctr = (qu == 0u) & (qv == 0u);

   uint iu = (pos < p1) ? 1u :
             (pos < p2) ? ((pos - p1) + 1u) :
             (pos < p3) ? um1 : sub_sat(um1, pos - p3);
   uint iv = (pos < p1) ? sub_sat(vm1, pos) :
             (pos < p2) ? 1u :
             (pos < p3) ? ((pos - p2) + 1u) : vm1;
   return is_ctr ? (uint2)(1u, 1u) : (uint2)(iu, iv);
}

static inline uint
tess_quad_outer_pos_core(uint t, uint pk_nout, uint qu, uint qv, bool for_prim,
                         bool need_step, uint *out_i_lin, uint *out_step_i,
                         uint *out_n_o, uint *out_n_is, uint *out_t_e)
{
   uint n0 = pk_nout & 0xffu;
   uint n1 = (pk_nout >> 8) & 0xffu;
   uint n2 = (pk_nout >> 16) & 0xffu;
   uint n3 = (pk_nout >> 24) & 0xffu;

   uint ep0 = n0 + qv;
   uint ep1 = ep0 + (n1 + qu);
   uint ep2 = ep1 + (n2 + qv);
   bool in0 = for_prim ? (t < ep0) : (ep0 >= t);
   bool in1 = for_prim ? (t < ep1) : (ep1 >= t);
   bool in2 = for_prim ? (t < ep2) : (ep2 >= t);
   uint e = in0 ? 0u : (in1 ? 1u : (in2 ? 2u : 3u));
   uint ep_prev = (e == 0u) ? 0u : ((e == 1u) ? ep0 : ((e == 2u) ? ep1 : ep2));
   uint t_e = sub_sat(t, ep_prev);
   uint n_o = (e == 0u) ? n0 : ((e == 1u) ? n1 : ((e == 2u) ? n2 : n3));
   uint n_is = ((e & 1u) != 0u) ? qu : qv;
   uint s0 = n0;
   uint s1 = s0 + n1;
   uint s2 = s1 + n2;
   uint ob = (e == 0u) ? 0u : ((e == 1u) ? s0 : ((e == 2u) ? s1 : s2));
   uint i1 = qv;
   uint i2 = qv + qu;
   uint i3 = i2 + qv;
   uint ib = (e == 0u) ? 0u : ((e == 1u) ? i1 : ((e == 2u) ? i2 : i3));

   uint ii = tess_stitch_i_and_step(n_o, n_is, t_e, need_step, out_step_i);
   uint oi = t_e - ii;
   *out_i_lin = ib + ii;
   if (need_step) {
      *out_n_o = n_o;
      *out_n_is = n_is;
      *out_t_e = t_e;
   }
   return ob + oi;
}

uint2
libagx_tess_quad_outer_pos(uint t, uint pk_nout, uint qu, uint qv)
{
   uint i_lin = 0u, dummy_step = 0u, dummy_no = 0u, dummy_nis = 0u, dummy_te = 0u;
   uint o_lin = tess_quad_outer_pos_core(t, pk_nout, qu, qv, false, false,
                                         &i_lin, &dummy_step, &dummy_no,
                                         &dummy_nis, &dummy_te);
   return (uint2)(o_lin, i_lin);
}

/* Unified single-site Quad primitive index emitter (all-ones, outer stitched
 * border ring, and interior radial-diagonal grid). Returns (i0, i1, i2). */
uint3
libagx_tess_quad_prim_indices(bool is_packed, bool ao, bool is_outer, uint tq,
                              uint tri, uint voff, uint pk_nout, uint pk_nin,
                              uint mwg_s1, uint mwg_s2)
{
   if (ao) {
      bool is_p1 = (tri != 0u);
      return (uint3)(voff + (is_p1 ? 1u : 0u), voff + (is_p1 ? 2u : 1u),
                     voff + 3u);
   }

   uint n0 = pk_nout & 0xffu;
   uint n1 = (pk_nout >> 8) & 0xffu;
   uint n2 = (pk_nout >> 16) & 0xffu;
   uint n3 = (pk_nout >> 24) & 0xffu;
   uint ni_u = pk_nin & 0xffu;
   uint ni_v = (pk_nin >> 8) & 0xffu;
   uint outer_sum = (n0 + n1) + (n2 + n3);
   uint qu = sub_sat(ni_u, 2u);
   uint qv = sub_sat(ni_v, 2u);
   uint iw = sub_sat(ni_u, 1u);

   if (is_outer) {
      uint i_lin = 0u, step_i = 0u, n_o = 0u, n_is = 0u, t_e = 0u;
      uint o_lin = tess_quad_outer_pos_core(tq, pk_nout, qu, qv, true, true,
                                            &i_lin, &step_i, &n_o, &n_is, &t_e);
      uint inner_rs = max((qu + qv) << 1, 1u);
      uint2 ov = tess_ring_wrap_pair(o_lin, outer_sum, false);
      uint2 iv_raw = tess_ring_wrap_pair(i_lin, inner_rs, true);
      uint mwg_ost = mwg_s1 & 0xffu;
      uint mwg_ist = (mwg_s1 >> 8) & 0xffu;
      uint mwg_no = (mwg_s1 >> 16) & 0xffu;
      uint o_st = is_packed ? 0u : mwg_ost;
      uint ov0_l = tess_ring_arc_local_idx(voff, ov.x, o_st, outer_sum);
      uint ov1_l = tess_ring_arc_local_idx(voff, ov.y, o_st, outer_sum);
      uint iv0_l, iv1_l;
      if (is_packed) {
         uint gbase = voff + outer_sum;
         uint2 p0 = tess_quad_inner_perim_ij(iv_raw.x, ni_u, ni_v);
         uint2 p1 = tess_quad_inner_perim_ij(iv_raw.y, ni_u, ni_v);
         iv0_l = gbase + (p0.y - 1u) * iw + (p0.x - 1u);
         iv1_l = gbase + (p1.y - 1u) * iw + (p1.x - 1u);
      } else {
         iv0_l = tess_ring_arc_local_idx(mwg_no, iv_raw.x, mwg_ist, inner_rs);
         iv1_l = tess_ring_arc_local_idx(mwg_no, iv_raw.y, mwg_ist, inner_rs);
      }
      return tess_stitch_prim_tuple(true, n_o, n_is, t_e, ov0_l, ov1_l, iv0_l,
                                    iv1_l, step_i != 0u);
   }

   uint qu_safe = max(qu, 1u);
   uint gy = tq / qu_safe;
   uint gx = tq - gy * qu_safe;
   uint g00 = gy * iw + gx;
   uint g10 = g00 + 1u;
   uint g01 = g00 + iw;
   uint g11 = g01 + 1u;

   uint cell_base = is_packed ? (voff + outer_sum) : 0u;
   uint g_first = is_packed ? 0u : (mwg_s1 & 0xffffu);
   uint g_bot = g_first + iw;
   uint gap = is_packed ? 0u : mwg_s2;

   uint v00 = cell_base + ((g00 - g_first) - (g00 >= g_bot ? gap : 0u));
   uint v10 = cell_base + ((g10 - g_first) - (g10 >= g_bot ? gap : 0u));
   uint v01 = cell_base + ((g01 - g_first) - (g01 >= g_bot ? gap : 0u));
   uint v11 = cell_base + ((g11 - g_first) - (g11 >= g_bot ? gap : 0u));

   bool is_t1 = (tri != 0u);
   uint gx2p1 = (gx << 1) + 1u;
   uint gy2p1 = (gy << 1) + 1u;
   bool diag_00_11 = ((gx2p1 < qu) & (gy2p1 < qv)) |
                     ((qu < gx2p1) & (qv < gy2p1)) |
                     ((gx2p1 == qu) & (gy2p1 != qv));
   uint a = diag_00_11 ? v00 : v01;
   uint b = is_t1 ? (diag_00_11 ? v11 : v10) : (diag_00_11 ? v10 : v00);
   uint c = is_t1 ? (diag_00_11 ? v01 : v11) : (diag_00_11 ? v11 : v10);
   return (uint3)(a, b, c);
}

/* Unified single-site Quad (u, v) evaluator across packed & multi-WG paths:
 * calls tess_eval_1d at most once for u and once for v. */
float2
libagx_tess_quad_vertex_uv(uint spacing, bool is_packed, bool ao, uint lv,
                           uint lane, uint pk_nout, uint pk_nin, float4 f_out,
                           float2 f_in, uint mwg_s0, uint mwg_s1, uint mwg_s2)
{
   uint n0 = pk_nout & 0xffu;
   uint n1 = (pk_nout >> 8) & 0xffu;
   uint n2 = (pk_nout >> 16) & 0xffu;
   uint n3 = (pk_nout >> 24) & 0xffu;
   uint ni_u = pk_nin & 0xffu;
   uint ni_v = (pk_nin >> 8) & 0xffu;
   uint outer_sum = (n0 + n1) + (n2 + n3);

   bool mwg_is_outer = (mwg_s0 >> 31) != 0u;
   uint mwg_ost = mwg_s1 & 0xffu;
   uint mwg_ist = (mwg_s1 >> 8) & 0xffu;
   uint mwg_no = (mwg_s1 >> 16) & 0xffu;
   uint mwg_g_first = mwg_s1 & 0xffffu;
   uint mwg_len = mwg_s1 >> 16;
   uint mwg_gap = mwg_s2;

   bool is_outer_v = is_packed ? (lv < outer_sum)
                               : (mwg_is_outer & (lane < mwg_no));
   bool is_grid_v = is_packed ? (lv >= outer_sum) : !mwg_is_outer;

   uint u_is_const, v_is_const;
   float u_const = 0.0f, v_const = 0.0f;
   uint nu = 1u, nv = 1u, ku = 0u, kv = 0u;
   float fu = 1.0f, fv = 1.0f;

   if (ao) {
      u_is_const = 1u;
      v_is_const = 1u;
      u_const = ((lv == 1u) | (lv == 2u)) ? 1.0f : 0.0f;
      v_const = (lv >= 2u) ? 1.0f : 0.0f;
   } else if (is_outer_v) {
      uint raw = is_packed ? lv : (mwg_ost + lane);
      uint pos = (raw >= outer_sum) ? (raw - outer_sum) : raw;
      uint s0 = n0;
      uint s1 = s0 + n1;
      uint s2 = s1 + n2;
      uint e = (pos < s0) ? 0u : ((pos < s1) ? 1u : ((pos < s2) ? 2u : 3u));
      uint ebase = (e == 0u) ? 0u : ((e == 1u) ? s0 : ((e == 2u) ? s1 : s2));
      uint k = pos - ebase;
      uint n_e = (e == 0u) ? n0 : ((e == 1u) ? n1 : ((e == 2u) ? n2 : n3));
      float f_e = (e == 0u) ? f_out.x :
                  (e == 1u) ? f_out.y :
                  (e == 2u) ? f_out.z : f_out.w;
      bool rev = (e == 0u) | (e == 3u);
      uint q = rev ? sub_sat(n_e, k) : k;
      uint is_odd = e & 1u;
      u_is_const = is_odd ^ 1u;
      u_const = (e == 2u) ? 1.0f : 0.0f;
      nu = n_e;
      fu = f_e;
      ku = q;
      v_is_const = is_odd;
      v_const = (e == 3u) ? 1.0f : 0.0f;
      nv = n_e;
      fv = f_e;
      kv = q;
   } else {
      u_is_const = 0u;
      v_is_const = 0u;
      nu = ni_u;
      fu = f_in.x;
      nv = ni_v;
      fv = f_in.y;
      if (is_grid_v) {
         uint g_mwg = (mwg_g_first + lane) + ((lane >= mwg_len) ? mwg_gap : 0u);
         uint g = is_packed ? (lv - outer_sum) : g_mwg;
         uint iw_safe = max(sub_sat(ni_u, 1u), 1u);
         uint gy = g / iw_safe;
         uint gx = g - gy * iw_safe;
         ku = gx + 1u;
         kv = gy + 1u;
      } else {
         uint qu = sub_sat(ni_u, 2u);
         uint qv = sub_sat(ni_v, 2u);
         uint inner_rs = max((qu + qv) << 1, 1u);
         uint raw = mwg_ist + (lane - mwg_no);
         uint pos = (raw >= inner_rs) ? (raw - inner_rs) : raw;
         uint2 ij = tess_quad_inner_perim_ij(pos, ni_u, ni_v);
         ku = ij.x;
         kv = ij.y;
      }
   }

   float u = (u_is_const != 0u) ? u_const : tess_eval_1d(spacing, nu, fu, ku);
   float v = (v_is_const != 0u) ? v_const : tess_eval_1d(spacing, nv, fv, kv);
   return (float2)(u, v);
}

/* =========================================================================
 * MESH Stage: Triangle Domain Topology & UV Evaluation
 * ========================================================================= */

static inline uint
tess_tri_ring_rs(uint r, uint outer_sum, uint ni)
{
   uint s_r = sub_sat(ni, r << 1);
   uint inner_rs = (s_r == 0u) ? 1u : (s_r * 3u);
   return (r == 0u) ? outer_sum : inner_rs;
}

static inline uint
tess_tri_ring_pbase(uint r, uint t0_ring, uint ni, uint rings, uint p_total)
{
   uint rm1 = sub_sat(r, 1u);
   uint ni_sub = sub_sat(ni, r + 1u);
   uint int_base = t0_ring + (rm1 * ni_sub) * 6u;
   return (r == 0u) ? 0u : ((rings >= r) ? int_base : p_total);
}

static inline uint2
tess_tri_locate_prim_ring_core(uint gp, uint t0_ring, uint ni, uint rings)
{
   if (gp < t0_ring)
      return (uint2)(0u, gp);

   uint rem = gp - t0_ring;
   uint r = 1u;
   __attribute__((opencl_unroll_hint(1)))
   for (uint step = (ni > 64u) ? 32u : 16u; step != 0u; step >>= 1) {
      uint cand = r + step;
      uint cum = (cand - 1u) * sub_sat(ni, cand + 1u) * 6u;
      bool take = (rings >= cand) & (rem >= cum);
      r = take ? cand : r;
   }
   uint base = sub_sat(r, 1u) * sub_sat(ni, r + 1u) * 6u;
   return (uint2)(r, sub_sat(rem, base));
}

static inline uint
tess_tri_ring_pos_core(uint r, uint t_in_ring, uint pk_nout, uint ni,
                       bool for_prim, bool need_step, uint *out_i_lin,
                       uint *out_step_i, uint *out_s_o, uint *out_s_i,
                       uint *out_t_e)
{
   uint n0 = pk_nout & 0xffu;
   uint n1 = (pk_nout >> 8) & 0xffu;
   uint n2 = (pk_nout >> 16) & 0xffu;

   bool is_r0 = (r == 0u);
   uint nim2 = sub_sat(ni, 2u);
   uint e0_r0 = n0 + nim2;
   uint e1_r0 = e0_r0 + (n1 + nim2);
   bool in0 = for_prim ? (t_in_ring < e0_r0) : (e0_r0 >= t_in_ring);
   bool in1 = for_prim ? (t_in_ring < e1_r0) : (e1_r0 >= t_in_ring);
   uint e_r0 = in0 ? 0u : (in1 ? 1u : 2u);
   uint t_r0 = (e_r0 == 0u) ? t_in_ring :
               (e_r0 == 1u) ? sub_sat(t_in_ring, e0_r0) :
                              sub_sat(t_in_ring, e1_r0);
   uint so_r0 = (e_r0 == 0u) ? n0 : ((e_r0 == 1u) ? n1 : n2);
   uint ob_r0 = (e_r0 == 0u) ? 0u : ((e_r0 == 1u) ? n0 : (n0 + n1));
   uint ib_r0 = e_r0 * nim2;

   uint so_in = sub_sat(ni, r << 1);
   uint si_in = sub_sat(so_in, 2u);
   uint t_edge = max(so_in + si_in, 1u);
   uint t_edge2 = t_edge << 1;
   bool ge1 = t_in_ring >= t_edge;
   bool ge2 = t_in_ring >= t_edge2;
   uint e_in = ge2 ? 2u : (ge1 ? 1u : 0u);
   uint t_in = ge2 ? (t_in_ring - t_edge2) :
               ge1 ? (t_in_ring - t_edge) : t_in_ring;
   uint ob_in = e_in * so_in;
   uint ib_in = e_in * si_in;

   uint s_o = is_r0 ? so_r0 : so_in;
   uint s_i = is_r0 ? nim2 : si_in;
   uint t_e = is_r0 ? t_r0 : t_in;
   uint ob = is_r0 ? ob_r0 : ob_in;
   uint ib = is_r0 ? ib_r0 : ib_in;

   uint ii = tess_stitch_i_and_step(s_o, s_i, t_e, need_step, out_step_i);
   uint oi = t_e - ii;
   *out_i_lin = ib + ii;
   if (need_step) {
      *out_s_o = s_o;
      *out_s_i = s_i;
      *out_t_e = t_e;
   }
   return ob + oi;
}

/* Lane 0/1 endpoint query for multi-WG Triangle setup: returns (r_q, o_q, i_q). */
uint3
libagx_tess_tri_mwg_query(uint p_q, bool is_l1, uint pk_nout, uint ni)
{
   uint n0 = pk_nout & 0xffu;
   uint n1 = (pk_nout >> 8) & 0xffu;
   uint n2 = (pk_nout >> 16) & 0xffu;
   uint outer_sum = (n0 + n1) + n2;
   uint nim2 = sub_sat(ni, 2u);
   uint t0_ring = outer_sum + nim2 * 3u;
   uint rings = ni >> 1;

   uint2 rt = tess_tri_locate_prim_ring_core(p_q, t0_ring, ni, rings);
   uint t_pos_q = is_l1 ? (rt.y + 1u) : rt.y;
   uint i_q = 0u, d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
   uint o_q = tess_tri_ring_pos_core(rt.x, t_pos_q, pk_nout, ni, false, false,
                                     &i_q, &d0, &d1, &d2, &d3);
   return (uint3)(rt.x, o_q, i_q);
}

/* Completes multi-WG Triangle arc packing from broadcast lane 0/1 endpoints.
 * r01_o01 = (r0, r1, o_start, o_end), i01 = (i_start, i_end).
 * Returns (v_live, rst_pk, vb_pk). */
uint3
libagx_tess_tri_mwg_finish(uint p_live, uint pk_nout, uint ni, uint4 r01_o01,
                           uint2 i01)
{
   uint n0 = pk_nout & 0xffu;
   uint n1 = (pk_nout >> 8) & 0xffu;
   uint n2 = (pk_nout >> 16) & 0xffu;
   uint outer_sum = (n0 + n1) + n2;
   uint rings = ni >> 1;

   uint r0 = r01_o01.x;
   uint r1 = r01_o01.y;
   uint o_start = r01_o01.z;
   uint o_end = r01_o01.w;
   uint i_start = i01.x;
   uint i_end = i01.y;

   uint rs0 = tess_tri_ring_rs(r0, outer_sum, ni);
   uint rs1 = tess_tri_ring_rs(r0 + 1u, outer_sum, ni);
   uint rs2 = tess_tri_ring_rs(r0 + 2u, outer_sum, ni);
   uint rs3 = tess_tri_ring_rs(r0 + 3u, outer_sum, ni);

   bool r0_is_ctr = (r0 == rings);
   bool r1_is_ctr = (r1 == rings);
   bool same_ring = (r0 == r1);
   uint r_last_v = r1_is_ctr ? r1 : (r1 + 1u);

   uint c0_raw = same_ring ? ((o_end - o_start) + 1u)
                           : (sub_sat(rs0, o_start) + 1u);
   bool full0 = c0_raw >= rs0;
   uint arc_cnt0 = r0_is_ctr ? 3u : (full0 ? rs0 : c0_raw);
   uint arc_st0 = (r0_is_ctr | full0 | (o_start >= rs0)) ? 0u : o_start;

   uint c1_raw = same_ring ? ((i_end - i_start) + 1u)
                           : ((sub_sat(rs1, i_start) + o_end) + 1u);
   bool full1 = ((r0 + 1u) < r1) | r1_is_ctr | (c1_raw >= rs1);
   uint arc_cnt1 = r0_is_ctr ? 0u : (full1 ? rs1 : c1_raw);
   uint arc_st1 = (r0_is_ctr | full1 | (i_start >= rs1)) ? 0u : i_start;

   uint ie_p1 = i_end + 1u;
   uint r2 = r0 + 2u;
   bool full2 = (r1 >= r2) | (ie_p1 >= rs2);
   uint arc_cnt2 = (r_last_v >= r2) ? (full2 ? rs2 : ie_p1) : 0u;

   uint r3 = r0 + 3u;
   bool full3 = (r1 >= r3) | (ie_p1 >= rs3);
   uint arc_cnt3 = (r_last_v >= r3) ? (full3 ? rs3 : ie_p1) : 0u;

   uint vb1 = arc_cnt0;
   uint vb2 = vb1 + arc_cnt1;
   uint vb3 = vb2 + arc_cnt2;
   uint v_live = (p_live == 0u) ? 0u : (vb3 + arc_cnt3);

   uint rst_pk = r0 | (arc_st0 << 8) | (arc_st1 << 16);
   uint vb_pk = vb1 | (vb2 << 10) | (vb3 << 20);
   return (uint3)(v_live, rst_pk, vb_pk);
}

/* Branch 1 (packed whole-patch) triangle primitive location:
 * returns (r, t_in_ring, vb_o, vb_i). */
uint4
libagx_tess_tri_wp_prim_loc(bool is_ao, uint lp, uint voff, uint pk_nout,
                            uint ni)
{
   if (is_ao)
      return (uint4)(0u, 0u, voff, voff);

   uint n0 = pk_nout & 0xffu;
   uint n1 = (pk_nout >> 8) & 0xffu;
   uint n2 = (pk_nout >> 16) & 0xffu;
   uint outer_sum = (n0 + n1) + n2;
   uint nim2 = sub_sat(ni, 2u);
   uint t0_ring = outer_sum + nim2 * 3u;
   uint rings = ni >> 1;

   uint2 rt = tess_tri_locate_prim_ring_core(lp, t0_ring, ni, rings);
   uint r = rt.x;
   uint ob = (r == 0u) ? 0u : (outer_sum + ((r - 1u) * sub_sat(ni, r)) * 3u);
   uint ors = tess_tri_ring_rs(r, outer_sum, ni);
   uint vbo = voff + ob;
   return (uint4)(r, rt.y, vbo, vbo + ors);
}

/* Branch 2 (multi-WG) triangle primitive location:
 * returns (r, t_in_ring, vbo | (vbi << 16), sto | (sti << 16)). */
uint4
libagx_tess_tri_mwg_prim_loc(uint p, uint p0, uint pk_nout, uint ni,
                             uint mwg_s1, uint mwg_s2)
{
   uint n0 = pk_nout & 0xffu;
   uint n1 = (pk_nout >> 8) & 0xffu;
   uint n2 = (pk_nout >> 16) & 0xffu;
   uint outer_sum = (n0 + n1) + n2;
   uint nim2 = sub_sat(ni, 2u);
   uint t0_ring = outer_sum + nim2 * 3u;
   uint p_int = ((nim2 * nim2) * 3u) >> 1;
   uint p_total = t0_ring + p_int;
   uint rings = ni >> 1;

   uint r0 = mwg_s1 & 0xffu;
   uint st0 = (mwg_s1 >> 8) & 0xffu;
   uint st1 = mwg_s1 >> 16;
   uint vb1 = mwg_s2 & 0x3ffu;
   uint vb2 = (mwg_s2 >> 10) & 0x3ffu;
   uint vb3 = mwg_s2 >> 20;

   uint pb0 = tess_tri_ring_pbase(r0, t0_ring, ni, rings, p_total);
   uint pb1 = tess_tri_ring_pbase(r0 + 1u, t0_ring, ni, rings, p_total);
   uint pb2 = tess_tri_ring_pbase(r0 + 2u, t0_ring, ni, rings, p_total);

   uint gp = p0 + p;
   bool in0 = gp < pb1;
   bool in1 = gp < pb2;
   uint k = in0 ? 0u : (in1 ? 1u : 2u);
   uint r = r0 + k;
   uint pbase = in0 ? pb0 : (in1 ? pb1 : pb2);
   uint t = gp - pbase;
   uint vbo = in0 ? 0u : (in1 ? vb1 : vb2);
   uint vbi = in0 ? vb1 : (in1 ? vb2 : vb3);
   uint sto = in0 ? st0 : (in1 ? st1 : 0u);
   uint sti = in0 ? st1 : 0u;
   return (uint4)(r, t, vbo | (vbi << 16), sto | (sti << 16));
}

/* Unified single-site Triangle primitive index emitter.
 * vb_st = (vb_o, vb_i, st_o, st_i). Returns (i0, i1, i2). */
uint3
libagx_tess_tri_prim_indices(bool is_ao, uint r, uint t_in_ring, uint pk_nout,
                             uint ni, uint4 vb_st)
{
   uint rings = ni >> 1;
   if (is_ao | (r == rings))
      return (uint3)(vb_st.x, vb_st.x + 1u, vb_st.x + 2u);

   uint n0 = pk_nout & 0xffu;
   uint n1 = (pk_nout >> 8) & 0xffu;
   uint n2 = (pk_nout >> 16) & 0xffu;
   uint outer_sum = (n0 + n1) + n2;
   uint o_rs = tess_tri_ring_rs(r, outer_sum, ni);
   uint i_rs = tess_tri_ring_rs(r + 1u, outer_sum, ni);

   uint i_lin = 0u, step_i = 0u, s_o = 0u, s_i = 0u, t_e = 0u;
   uint o_lin = tess_tri_ring_pos_core(r, t_in_ring, pk_nout, ni, true, true,
                                       &i_lin, &step_i, &s_o, &s_i, &t_e);

   uint2 ov = tess_ring_wrap_pair(o_lin, o_rs, false);
   uint2 iv = tess_ring_wrap_pair(i_lin, i_rs, true);
   uint ov0_l = tess_ring_arc_local_idx(vb_st.x, ov.x, vb_st.z, o_rs);
   uint ov1_l = tess_ring_arc_local_idx(vb_st.x, ov.y, vb_st.z, o_rs);
   uint iv0_l = tess_ring_arc_local_idx(vb_st.y, iv.x, vb_st.w, i_rs);
   uint iv1_l = tess_ring_arc_local_idx(vb_st.y, iv.y, vb_st.w, i_rs);

   return tess_stitch_prim_tuple(r == 0u, s_o, s_i, t_e, ov0_l, ov1_l, iv0_l,
                                 iv1_l, step_i != 0u);
}

/* Locate (r, e, k) for packed whole-patch Triangle vertex lv. */
uint3
libagx_tess_tri_wp_vertex_loc(uint lv, uint pk_nout, uint ni)
{
   uint n0 = pk_nout & 0xffu;
   uint n1 = (pk_nout >> 8) & 0xffu;
   uint n2 = (pk_nout >> 16) & 0xffu;
   uint s01 = n0 + n1;
   uint outer_sum = s01 + n2;

   uint rem = lv;
   uint r = 0u;
   uint e = 0u;
   uint k = 0u;
   while (true) {
      bool is_r0 = (r == 0u);
      uint s_r = sub_sat(ni, r << 1);
      bool is_ctr = !is_r0 & (s_r == 0u);
      uint rs = is_r0 ? outer_sum : (is_ctr ? 1u : (s_r * 3u));
      if (rem < rs) {
         uint e_r0 = (rem < n0) ? 0u : ((rem < s01) ? 1u : 2u);
         uint k_r0 = (e_r0 == 0u) ? rem : ((e_r0 == 1u) ? (rem - n0) : (rem - s01));
         uint s_safe = max(s_r, 1u);
         uint s_safe2 = s_safe << 1;
         bool ge1 = rem >= s_safe;
         bool ge2 = rem >= s_safe2;
         uint e_in = ge2 ? 2u : (ge1 ? 1u : 0u);
         uint k_in = ge2 ? (rem - s_safe2) : (ge1 ? (rem - s_safe) : rem);
         e = is_r0 ? e_r0 : e_in;
         k = is_r0 ? k_r0 : k_in;
         break;
      }
      rem -= rs;
      r += 1u;
   }
   return (uint3)(r, e, k);
}

/* Locate (r, e, k) for multi-WG Triangle vertex lane. */
uint3
libagx_tess_tri_mwg_vertex_loc(uint lane, uint pk_nout, uint ni, uint mwg_s1,
                               uint mwg_s2)
{
   uint n0 = pk_nout & 0xffu;
   uint n1 = (pk_nout >> 8) & 0xffu;
   uint n2 = (pk_nout >> 16) & 0xffu;
   uint s01 = n0 + n1;
   uint outer_sum = s01 + n2;

   uint r0 = mwg_s1 & 0xffu;
   uint st0 = (mwg_s1 >> 8) & 0xffu;
   uint st1 = mwg_s1 >> 16;
   uint vb1 = mwg_s2 & 0x3ffu;
   uint vb2 = (mwg_s2 >> 10) & 0x3ffu;
   uint vb3 = mwg_s2 >> 20;

   uint rs0 = tess_tri_ring_rs(r0, outer_sum, ni);
   uint rs1 = tess_tri_ring_rs(r0 + 1u, outer_sum, ni);
   uint rs2 = tess_tri_ring_rs(r0 + 2u, outer_sum, ni);
   uint rs3 = tess_tri_ring_rs(r0 + 3u, outer_sum, ni);

   bool in0 = lane < vb1;
   bool in1 = lane < vb2;
   bool in2 = lane < vb3;
   uint k_ring = in0 ? 0u : (in1 ? 1u : (in2 ? 2u : 3u));
   uint r = r0 + k_ring;
   uint vb_v = in0 ? 0u : (in1 ? vb1 : (in2 ? vb2 : vb3));
   uint st_v = in0 ? st0 : (in1 ? st1 : 0u);
   uint rs_v = in0 ? rs0 : (in1 ? rs1 : (in2 ? rs2 : rs3));
   uint raw = st_v + (lane - vb_v);
   uint pos = (raw >= rs_v) ? (raw - rs_v) : raw;

   uint e_r0 = (pos < n0) ? 0u : ((pos < s01) ? 1u : 2u);
   uint k_r0 = (e_r0 == 0u) ? pos : ((e_r0 == 1u) ? (pos - n0) : (pos - s01));
   uint s_r = max(sub_sat(ni, r << 1), 1u);
   uint s_r2 = s_r << 1;
   bool ge1 = pos >= s_r;
   bool ge2 = pos >= s_r2;
   uint e_in = ge2 ? 2u : (ge1 ? 1u : 0u);
   uint k_in = ge2 ? (pos - s_r2) : (ge1 ? (pos - s_r) : pos);
   bool is_r0 = (r == 0u);
   return (uint3)(r, is_r0 ? e_r0 : e_in, is_r0 ? k_r0 : k_in);
}

/* Unified single-site Triangle (u, v) evaluator in exact 16.16 fixed-point. */
float2
libagx_tess_tri_vertex_uv(uint spacing, bool is_ao, uint lv, uint3 rek,
                          uint pk_nout, float4 f_out, uint ni, float fi)
{
   if (is_ao)
      return (float2)(lv == 2u ? 1.0f : 0.0f, lv == 0u ? 1.0f : 0.0f);

   uint r = rek.x;
   uint e = rek.y;
   uint k = rek.z;
   bool is_r0 = (r == 0u);

   uint n0 = pk_nout & 0xffu;
   uint n1 = (pk_nout >> 8) & 0xffu;
   uint n2 = (pk_nout >> 16) & 0xffu;
   uint n_e = (e == 0u) ? n0 : ((e == 1u) ? n1 : n2);
   float f_e = (e == 0u) ? f_out.x : ((e == 1u) ? f_out.y : f_out.z);
   uint q_r0 = (e == 1u) ? k : sub_sat(n_e, k);

   uint r2 = r << 1;
   bool is_center = (r2 == ni);
   uint s_r = sub_sat(ni, r2);
   bool at_end = (k == s_r);
   uint e_c = at_end ? ((e == 2u) ? 0u : (e + 1u)) : e;
   uint k_c = at_end ? 0u : k;
   uint q_in = (e_c == 1u) ? (r + k_c) : sub_sat(sub_sat(ni, r), k_c);

   /* Share a single 1D factor setup across both r == 0 (1 coord) and r > 0
    * (2 coords: param at q_in and perp at r), eliminating duplicate factor
    * reciprocals and split calculations in Triangle MESH. */
   uint eval_n = is_r0 ? n_e : ni;
   float eval_f = is_r0 ? f_e : fi;
   uint eval_k0 = is_r0 ? q_r0 : q_in;
   uint2 fxp_pair = tess_eval_1d_fxp_pair(spacing, eval_n, eval_f, eval_k0, r);

   uint t_fxp = fxp_pair.x;
   uint u_r0 = (e == 0u) ? 0u : t_fxp;
   uint v_r0 = (e == 0u) ? t_fxp : ((e == 1u) ? 0u : (TESS_FXP_ONE - t_fxp));

   uint perp_fxp = (fxp_pair.y * TESS_FXP_TWO_THIRDS + TESS_FXP_ONE_HALF) >> 16;
   uint half_perp = (perp_fxp + 1u) >> 1;
   uint tmp_fxp = sub_sat(fxp_pair.x, half_perp);
   uint u_gen = (e_c == 0u) ? perp_fxp : tmp_fxp;
   uint v_gen = (e_c == 0u) ? tmp_fxp :
                (e_c == 1u) ? perp_fxp :
                              sub_sat(TESS_FXP_ONE, tmp_fxp + perp_fxp);
   uint u_in = is_center ? TESS_FXP_ONE_THIRD : u_gen;
   uint v_in = is_center ? TESS_FXP_ONE_THIRD : v_gen;

   uint u_fxp = is_r0 ? u_r0 : u_in;
   uint v_fxp = is_r0 ? v_r0 : v_in;
   return (float2)(tess_fxp_to_f32(u_fxp), tess_fxp_to_f32(v_fxp));
}
