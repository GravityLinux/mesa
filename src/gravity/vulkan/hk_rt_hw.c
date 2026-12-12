/*
 * Copyright 2026 Gravity Linux contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Apple10 (M5 / G17G) native hardware ray-tracing runtime, callback dispatch
 * table, clean-room clique callbacks, and NIR emission helpers.
 */

#include "util/log.h"
#include "hk_rt_hw.h"

#include "agx_apple9_encoding.h"
#include "agx_apple9_ir.h"
#include "agx_bo.h"
#include "agx_compile_apple9.h"
#include "agx_rt.h"
#include "hk_device.h"
#include "hk_physical_device.h"
#include "libagx.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/spirv.h"
#include "util/u_debug.h"
#include "util/u_math.h"

#include <stdio.h>
#include <string.h>

/* Pack helpers for nir_intrinsic_rt_{write,read}_agx indices. */
static inline uint32_t
rt_pack_ds(uint8_t sp, uint8_t gb, uint8_t s_unif, uint8_t b4_flags)
{
   return (uint32_t)sp | ((uint32_t)gb << 8) | ((uint32_t)s_unif << 16) |
          ((uint32_t)b4_flags << 24);
}

static inline uint32_t
rt_pack_fl(uint8_t b5_flags, uint8_t rt_flags, uint16_t ext_le)
{
   return (uint32_t)b5_flags | ((uint32_t)rt_flags << 8) |
          ((uint32_t)ext_le << 16);
}

/* Convenience wrappers for sp=2 RT local RAM reads/writes. */
static void
rt_wr_unif(nir_builder *b, nir_def *data, uint8_t s_unif, nir_def *x,
           uint8_t off)
{
   nir_rt_write_agx(
      b, data, x, nir_imm_int(b, 0),
      .base = off,
      .desc_set = rt_pack_ds(2, 0x02, s_unif, 0x22),
      .flags = rt_pack_fl(0, AGX_APPLE10_RT_FLAG_S_UNIF | AGX_APPLE10_RT_FLAG_X_EN, 0));
}

static nir_def *
rt_rd_unif(nir_builder *b, unsigned comps, uint8_t s_unif, nir_def *x,
           uint8_t off)
{
   return nir_rt_read_agx(
      b, comps, x, nir_imm_int(b, 0),
      .base = off,
      .desc_set = rt_pack_ds(2, 0x02, s_unif, 0x22),
      .flags = rt_pack_fl(0, AGX_APPLE10_RT_FLAG_S_UNIF | AGX_APPLE10_RT_FLAG_X_EN, 0));
}

static void
rt_wr_gpr(nir_builder *b, nir_def *data, nir_def *s_addr, uint8_t off)
{
   nir_rt_write_agx(
      b, data, nir_imm_int(b, 0), s_addr,
      .base = off,
      .desc_set = rt_pack_ds(2, 0x02, 0, 0x22),
      .flags = rt_pack_fl(0, AGX_APPLE10_RT_FLAG_X_EN, 0));
}

static nir_def *
rt_rd_gpr(nir_builder *b, unsigned comps, nir_def *s_addr, uint8_t off)
{
   return nir_rt_read_agx(
      b, comps, nir_imm_int(b, 0), s_addr,
      .base = off,
      .desc_set = rt_pack_ds(2, 0x02, 0, 0x22),
      .flags = rt_pack_fl(0, AGX_APPLE10_RT_FLAG_X_EN, 0));
}

/* =========================================================================
 * Clean-room Clique Callback NIR Builders (compiled by Mesa Apple10 backend)
 *
 * Callback stub uniforms:
 *   u0 = HK_RT_HW_RAY_BASE  (0x00008000)
 *   u1 = HK_RT_HW_HIT_BASE  (0x00614000)
 *   u2 = HK_RT_HW_CAND_BASE (0x00644000)
 * ========================================================================= */

static void
emit_clique_epilogue(nir_builder *b, nir_def *clique_base, nir_def *e9,
                     nir_def *lane)
{
   /* Apple10 clique completion protocol:
    *   r_fa = RT.a8(S=clique_base, X=lane, sp=2, off=1, gb=0x08, b4=0x26, b13=4)
    *   RT.a8.wr(D=sr[0xe9] | (1<<13), X=lane-r_fa, S=clique_base, sp=2, off=0x40, b4=0xa6, x_en=0)
    *   sync 0x09
    * Notifies the RTU that all clique lanes completed and enables TLAS pop-back. */
   nir_def *r_fa = nir_rt_read_agx(
      b, 1, lane, clique_base,
      .base = 1,
      .desc_set = rt_pack_ds(2, 0x08, 0, 0x26),
      .flags = rt_pack_fl(0, AGX_APPLE10_RT_FLAG_X_EN | AGX_APPLE10_RT_FLAG_B13_04 |
                             AGX_APPLE10_RT_FLAG_WAIT_SLOT7, 0));
   nir_def *val = nir_ior_imm(b, e9, 1u << 13);
   nir_def *x_wr = nir_isub(b, lane, r_fa);
   nir_rt_write_agx(
      b, val, x_wr, clique_base,
      .base = 0x40,
      .desc_set = rt_pack_ds(2, 0x02, 0, 0xa6),
      .flags = rt_pack_fl(0, 0, 0));
   nir_rt_sync_agx(b, .base = 0x09);
}

static void
emit_clique_append_cand(nir_builder *b, nir_def *hit_base, nir_def *ray_slot,
                        nir_def *cand_type, nir_def *cand_t,
                        nir_def *bary_u, nir_def *bary_v,
                        nir_def *leaf_lo, nir_def *leaf_hi,
                        nir_def *orig, nir_def *dir)
{
   nir_def *cnt = rt_rd_gpr(b, 1, hit_base, HK_RT_HW_HIT_CAND_CNT);
   nir_push_if(b, nir_ult_imm(b, cnt, HK_RT_HW_MAX_CANDS));
   {
      nir_def *cbase = nir_iadd(
         b,
         nir_iadd(b, nir_imm_int(b, HK_RT_HW_CAND_BASE),
                  nir_ishl_imm(b, ray_slot, 8)),
         nir_ishl_imm(b, cnt, 6));
      rt_wr_gpr(b, nir_vec4(b, cand_type, cand_t, bary_u, bary_v),
                cbase, HK_RT_HW_CAND_TYPE);
      rt_wr_gpr(b, nir_vec4(b, leaf_lo, leaf_hi,
                            nir_channel(b, orig, 0), nir_channel(b, orig, 1)),
                cbase, HK_RT_HW_CAND_LEAF_LO);
      rt_wr_gpr(b, nir_vec4(b, nir_channel(b, orig, 2),
                            nir_channel(b, dir, 0), nir_channel(b, dir, 1),
                            nir_channel(b, dir, 2)),
                cbase, HK_RT_HW_CAND_OBJ_OZ);
      rt_wr_gpr(b, nir_iadd_imm(b, cnt, 1), hit_base, HK_RT_HW_HIT_CAND_CNT);
   }
   nir_push_else(b, NULL);
   {
      nir_def *st = rt_rd_gpr(b, 1, hit_base, HK_RT_HW_HIT_STATUS);
      rt_wr_gpr(b, nir_ior_imm(b, st, HK_RT_HW_STATUS_OVERFLOW),
                hit_base, HK_RT_HW_HIT_STATUS);
   }
   nir_pop_if(b, NULL);
}

static nir_shader *
create_cb_nir(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.io_lowered = true;
   return b.shader;
}

static nir_shader *
build_cb_noop_nir(void)
{
   nir_shader *nir = create_cb_nir("hk_rt_hw_cb_noop");
   nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(nir)));
   nir_def *e8 = nir_rt_get_sr_agx(&b, .base = 0xe8);
   nir_def *e9 = nir_rt_get_sr_agx(&b, .base = 0xe9);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   emit_clique_epilogue(&b, nir_ishl_imm(&b, e8, 9), e9, lane);
   return nir;
}

static void
emit_clique_read_ray(nir_builder *b, nir_def *x_ray, nir_def *inst_depth,
                     nir_def **orig_out, nir_def **dir_out, nir_def **tmax_out)
{
   *tmax_out = rt_rd_unif(b, 1, 0, x_ray, 24);

   nir_variable *v_orig = nir_local_variable_create(
      b->impl, glsl_vec_type(3), "ray_orig");
   nir_variable *v_dir = nir_local_variable_create(
      b->impl, glsl_vec_type(3), "ray_dir");

   nir_push_if(b, nir_ine_imm(b, inst_depth, 0));
   {
      /* INST=1: hardware placed transformed object-space ray at +36..+56.
       * +40 and +48 are 8-byte aligned (x_ray is 64-byte aligned). */
      nir_def *o0 = rt_rd_unif(b, 1, 0, x_ray, 36);
      nir_def *d0_o1 = rt_rd_unif(b, 2, 0, x_ray, 40);
      nir_def *d1_o2 = rt_rd_unif(b, 2, 0, x_ray, 48);
      nir_def *d2 = rt_rd_unif(b, 1, 0, x_ray, 56);
      nir_store_var(b, v_orig, nir_vec3(b, o0, nir_channel(b, d0_o1, 1),
                                        nir_channel(b, d1_o2, 1)), 0x7);
      nir_store_var(b, v_dir, nir_vec3(b, nir_channel(b, d0_o1, 0),
                                       nir_channel(b, d1_o2, 0), d2), 0x7);
   }
   nir_push_else(b, NULL);
   {
      nir_def *w01 = rt_rd_unif(b, 2, 0, x_ray, 0);
      nir_def *w23 = rt_rd_unif(b, 2, 0, x_ray, 8);
      nir_def *w45 = rt_rd_unif(b, 2, 0, x_ray, 16);
      nir_store_var(b, v_orig, nir_vec3(b, nir_channel(b, w01, 0),
                                        nir_channel(b, w23, 0),
                                        nir_channel(b, w45, 0)), 0x7);
      nir_store_var(b, v_dir, nir_vec3(b, nir_channel(b, w01, 1),
                                       nir_channel(b, w23, 1),
                                       nir_channel(b, w45, 1)), 0x7);
   }
   nir_pop_if(b, NULL);

   *orig_out = nir_load_var(b, v_orig);
   *dir_out = nir_load_var(b, v_dir);
}

static nir_shader *
build_cb_tri_nir(void)
{
   nir_shader *nir = create_cb_nir("hk_rt_hw_cb_tri");
   nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(nir)));

   nir_def *e8 = nir_rt_get_sr_agx(&b, .base = 0xe8);
   nir_def *e9 = nir_rt_get_sr_agx(&b, .base = 0xe9);
   /* Inside a clique callback, lane index within the 32-lane clique is ALWAYS
    * sr[0x82] (subgroup_invocation), NOT sr[0xea] (per-core thread slot). */
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *lock_base = nir_pack_64_2x32_split(
      &b, nir_rt_load_uniform_agx(&b, .base = 3),
      nir_rt_load_uniform_agx(&b, .base = 4));

   nir_def *clique_base = nir_ishl_imm(&b, e8, 9);
   /* Fetch per-lane 64-bit leaf VA from sp=3 (X is scaled by 4 in hardware). */
   nir_def *leaf_lo = nir_rt_read_agx(
      &b, 1, lane, clique_base, .base = 0,
      .desc_set = rt_pack_ds(3, 0x02, 0, 0x26),
      .flags = rt_pack_fl(0, AGX_APPLE10_RT_FLAG_X_EN |
                             AGX_APPLE10_RT_FLAG_WAIT_SLOT7, 0));
   nir_def *lh2 = nir_rt_read_agx(
      &b, 2, clique_base, nir_imm_int(&b, 0), .base = 4,
      .desc_set = rt_pack_ds(3, 0x02, 0, 0x22),
      .flags = rt_pack_fl(0, AGX_APPLE10_RT_FLAG_X_EN |
                             AGX_APPLE10_RT_FLAG_SP3_HDR64 |
                             AGX_APPLE10_RT_FLAG_WAIT_SLOT7, 0));
   nir_def *leaf_hi = nir_channel(&b, lh2, 0);
   nir_def *leaf_va = nir_pack_64_2x32_split(&b, leaf_lo, leaf_hi);

   nir_push_if(&b, nir_ine_imm(&b, leaf_lo, 0));
   {
      nir_def *ray_slot = nir_iand_imm(&b, e9, 0xfffu);
      nir_def *x_ray = nir_ishl_imm(&b, ray_slot, 6);
      nir_def *hit_base = nir_iadd(&b, nir_imm_int(&b, HK_RT_HW_HIT_BASE), x_ray);
      nir_def *lock_va = nir_iadd(&b, lock_base, nir_u2u64(&b, nir_ishl_imm(&b, ray_slot, 2)));

      nir_def *tmin = rt_rd_gpr(&b, 1, hit_base, HK_RT_HW_HIT_TMIN);
      nir_def *raw_vk_flags = rt_rd_gpr(&b, 1, hit_base, HK_RT_HW_HIT_VK_FLAGS);
      nir_def *inst_depth = nir_ushr_imm(&b, raw_vk_flags, 31);
      nir_def *vk_flags = nir_iand_imm(&b, raw_vk_flags, HK_RT_HW_VK_FLAGS_MASK);

      nir_def *orig, *dir, *tmax;
      emit_clique_read_ray(&b, x_ray, inst_depth, &orig, &dir, &tmax);

      nir_def *leaf_hdr = nir_build_load_global(&b, 1, 32, leaf_va, .align_mul = 4);
      nir_def *is_box_leaf = nir_ieq_imm(&b, nir_iand_imm(&b, leaf_hdr, 0x1fu),
                                         AGX_RT_LEAF_BOX);

      nir_push_if(&b, is_box_leaf);
      {
         nir_def *skip_box = nir_ine_imm(
            &b, nir_iand_imm(&b, vk_flags, SpvRayFlagsSkipAABBsKHRMask), 0);
         nir_push_if(&b, nir_inot(&b, skip_box));
         {
            nir_def *bmin = nir_build_load_global(&b, 3, 32, nir_iadd_imm(&b, leaf_va, 4));
            nir_def *bmax = nir_build_load_global(&b, 3, 32, nir_iadd_imm(&b, leaf_va, 16));
            nir_def *geom = nir_build_load_global(&b, 1, 32, nir_iadd_imm(&b, leaf_va, 28));

            nir_def *tlo = tmin;
            nir_def *thi = tmax;
            nir_def *ok = nir_imm_true(&b);
            for (unsigned c = 0; c < 3; ++c) {
               nir_def *o = nir_channel(&b, orig, c);
               nir_def *d = nir_channel(&b, dir, c);
               nir_def *lo = nir_channel(&b, bmin, c);
               nir_def *hi = nir_channel(&b, bmax, c);
               nir_def *d_zero = nir_feq_imm(&b, d, 0.0f);
               nir_def *in_slab = nir_iand(&b, nir_fge(&b, o, lo), nir_fge(&b, hi, o));
               nir_def *inv_d = nir_frcp(&b, d);
               nir_def *t0 = nir_fmul(&b, nir_fsub(&b, lo, o), inv_d);
               nir_def *t1 = nir_fmul(&b, nir_fsub(&b, hi, o), inv_d);
               nir_def *mn = nir_fmin(&b, t0, t1);
               nir_def *mx = nir_fmul_imm(&b, nir_fmax(&b, t0, t1), 1.00000048f);
               ok = nir_iand(&b, ok, nir_bcsel(&b, d_zero, in_slab, nir_imm_true(&b)));
               tlo = nir_bcsel(&b, d_zero, tlo, nir_fmax(&b, tlo, mn));
               thi = nir_bcsel(&b, d_zero, thi, nir_fmin(&b, thi, mx));
            }
            ok = nir_iand(&b, ok, nir_fge(&b, thi, tlo));

            nir_def *g_opaque = nir_ine_imm(&b, nir_iand_imm(&b, geom, 0x80000000u), 0);
            nir_def *f_op = nir_ine_imm(&b, nir_iand_imm(&b, vk_flags, SpvRayFlagsOpaqueKHRMask), 0);
            nir_def *f_nop = nir_ine_imm(&b, nir_iand_imm(&b, vk_flags, SpvRayFlagsNoOpaqueKHRMask), 0);
            nir_def *eff_opaque = nir_bcsel(&b, f_op, nir_imm_true(&b),
                                            nir_bcsel(&b, f_nop, nir_imm_false(&b), g_opaque));
            nir_def *cull_op = nir_ine_imm(&b, nir_iand_imm(&b, vk_flags, SpvRayFlagsCullOpaqueKHRMask), 0);
            nir_def *cull_nop = nir_ine_imm(&b, nir_iand_imm(&b, vk_flags, SpvRayFlagsCullNoOpaqueKHRMask), 0);
            nir_def *culled = nir_ior(&b, nir_iand(&b, eff_opaque, cull_op),
                                      nir_iand(&b, nir_inot(&b, eff_opaque), cull_nop));
            ok = nir_iand(&b, ok, nir_inot(&b, culled));

            nir_push_if(&b, ok);
            {
               nir_def *ctype = nir_ior(
                  &b, nir_imm_int(&b, 1u),
                  nir_bcsel(&b, eff_opaque, nir_imm_int(&b, HK_RT_HW_STATUS_OPAQUE),
                            nir_imm_int(&b, 0)));
               nir_push_loop(&b);
               {
                  nir_def *prev = nir_global_atomic_swap(
                     &b, 32, lock_va, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                     .atomic_op = nir_atomic_op_cmpxchg);
                  nir_push_if(&b, nir_ieq_imm(&b, prev, 0));
                  {
                     emit_clique_append_cand(&b, hit_base, ray_slot,
                                             ctype, tlo,
                                             nir_imm_float(&b, 0.0f),
                                             nir_imm_float(&b, 0.0f),
                                             leaf_lo, leaf_hi, orig, dir);
                     nir_rt_sync_agx(&b, .base = 0x09);
                     nir_global_atomic(&b, 32, lock_va, nir_imm_int(&b, 0),
                                       .atomic_op = nir_atomic_op_xchg);
                     nir_jump(&b, nir_jump_break);
                  }
                  nir_pop_if(&b, NULL);
               }
               nir_pop_loop(&b, NULL);
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
      }
      nir_push_else(&b, NULL);
      {
         /* Single-copy loop over Triangle 0 and (if paired) Triangle 1 of the
          * G17G quad leaf. Keeps cb_tri compact (<4 KiB, low GPRs) for maximum
          * hardware clique occupancy. */
         nir_variable *v_cur_tmax =
            nir_local_variable_create(b.impl, glsl_float_type(), "cur_tmax");
         nir_variable *v_tri =
            nir_local_variable_create(b.impl, glsl_uint_type(), "tri_idx");
         nir_store_var(&b, v_cur_tmax, tmax, 1);
         nir_store_var(&b, v_tri, nir_imm_int(&b, 0), 1);

         nir_push_loop(&b);
         {
            nir_def *tri = nir_load_var(&b, v_tri);
            nir_def *hit = libagx_rt_intersect_quad(
               &b, leaf_va, tri, orig, dir, tmin, nir_load_var(&b, v_cur_tmax),
               vk_flags, nir_imm_int(&b, 0));
            nir_def *h_t = nir_channel(&b, hit, 0);
            nir_def *h_u = nir_channel(&b, hit, 1);
            nir_def *h_v = nir_channel(&b, hit, 2);
            nir_def *h_f = nir_channel(&b, hit, 3);

            nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, h_f, 1), 0));
            {
               nir_def *is_opaque = nir_ine_imm(&b, nir_iand_imm(&b, h_f, 2), 0);
               nir_def *is_front = nir_ine_imm(&b, nir_iand_imm(&b, h_f, 4), 0);
               nir_def *st_bits = nir_ior(
                  &b,
                  nir_ior(&b, nir_imm_int(&b, HK_RT_HW_STATUS_HIT_TRI),
                          nir_bcsel(&b, nir_ine_imm(&b, tri, 0),
                                    nir_imm_int(&b, HK_RT_HW_STATUS_TRI_B),
                                    nir_imm_int(&b, 0))),
                  nir_bcsel(&b, is_front, nir_imm_int(&b, HK_RT_HW_STATUS_FRONT),
                            nir_imm_int(&b, 0)));

               /* Lock-free pre-reject for occluded opaque hits (huge speedup on
                * deep overlapping geometry like level_primitives_4096). */
               nir_def *pre_tmax = rt_rd_unif(&b, 1, 0, x_ray, 24);
               nir_def *need_commit = nir_ior(&b, nir_inot(&b, is_opaque),
                                              nir_fge(&b, pre_tmax, h_t));
               nir_push_if(&b, need_commit);
               {
                  /* SIMT-safe, multi-clique-safe hardware spinlock per ray_slot. */
                  nir_push_loop(&b);
                  {
                     nir_def *prev = nir_global_atomic_swap(
                        &b, 32, lock_va, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                        .atomic_op = nir_atomic_op_cmpxchg);
                     nir_push_if(&b, nir_ieq_imm(&b, prev, 0));
                     {
                        nir_push_if(&b, is_opaque);
                        {
                           nir_def *live_tmax = rt_rd_unif(&b, 1, 0, x_ray, 24);
                           nir_push_if(&b, nir_fge(&b, live_tmax, h_t));
                           {
                              nir_store_var(&b, v_cur_tmax, h_t, 1);
                              nir_def *term = nir_ine_imm(
                                 &b, nir_iand_imm(&b, vk_flags,
                                                  SpvRayFlagsTerminateOnFirstHitKHRMask),
                                 0);
                              nir_def *hw_tmax =
                                 nir_bcsel(&b, term, nir_imm_float(&b, -1.0f), h_t);
                              rt_wr_unif(&b, hw_tmax, 0, x_ray, 24);

                              nir_def *prev_st = rt_rd_gpr(&b, 1, hit_base, HK_RT_HW_HIT_STATUS);
                              nir_def *new_st = nir_ior(
                                 &b, nir_iand_imm(&b, prev_st, HK_RT_HW_STATUS_OVERFLOW),
                                 nir_ior_imm(&b, st_bits, HK_RT_HW_STATUS_OPAQUE));
                              rt_wr_gpr(&b, nir_vec2(&b, new_st, h_t),
                                        hit_base, HK_RT_HW_HIT_STATUS);
                              nir_def *status_only = nir_ine_imm(
                                 &b, nir_iand_imm(&b, raw_vk_flags,
                                                  HK_RT_HW_VK_FLAG_STATUS_ONLY), 0);
                              nir_push_if(&b, nir_inot(&b, status_only));
                              {
                                 rt_wr_gpr(&b, nir_vec2(&b, h_u, h_v),
                                           hit_base, HK_RT_HW_HIT_BARY_U);
                                 rt_wr_gpr(&b, nir_vec2(&b, leaf_lo, leaf_hi),
                                           hit_base, HK_RT_HW_HIT_LEAF_LO);
                                 nir_def *need_obj = nir_ine_imm(
                                    &b, nir_iand_imm(&b, raw_vk_flags,
                                                     HK_RT_HW_VK_FLAG_NEED_OBJ_RAY), 0);
                                 nir_push_if(&b, need_obj);
                                 {
                                    rt_wr_gpr(&b, nir_vec2(&b, nir_channel(&b, orig, 0),
                                                           nir_channel(&b, dir, 0)),
                                              hit_base, HK_RT_HW_HIT_OBJ_OX);
                                    rt_wr_gpr(&b, nir_vec2(&b, nir_channel(&b, orig, 1),
                                                           nir_channel(&b, dir, 1)),
                                              hit_base, HK_RT_HW_HIT_OBJ_OY);
                                    rt_wr_gpr(&b, nir_vec2(&b, nir_channel(&b, orig, 2),
                                                           nir_channel(&b, dir, 2)),
                                              hit_base, HK_RT_HW_HIT_OBJ_OZ);
                                 }
                                 nir_pop_if(&b, NULL);
                              }
                              nir_pop_if(&b, NULL);
                           }
                           nir_pop_if(&b, NULL);
                        }
                        nir_push_else(&b, NULL);
                        {
                           nir_def *ctype = nir_iand_imm(&b, st_bits, ~HK_RT_HW_STATUS_HIT_TRI);
                           emit_clique_append_cand(&b, hit_base, ray_slot,
                                                   ctype, h_t, h_u, h_v,
                                                   leaf_lo, leaf_hi, orig, dir);
                        }
                        nir_pop_if(&b, NULL);
                        nir_rt_sync_agx(&b, .base = 0x09);
                        nir_global_atomic(&b, 32, lock_va, nir_imm_int(&b, 0),
                                          .atomic_op = nir_atomic_op_xchg);
                        nir_jump(&b, nir_jump_break);
                     }
                     nir_pop_if(&b, NULL);
                  }
                  nir_pop_loop(&b, NULL);
               }
               nir_pop_if(&b, NULL);
            }
            nir_pop_if(&b, NULL);

            nir_def *cont = nir_iand(&b, nir_ieq_imm(&b, tri, 0),
                                     nir_ine_imm(&b, nir_iand_imm(&b, h_f, 8), 0));
            nir_push_if(&b, nir_inot(&b, cont));
            {
               nir_jump(&b, nir_jump_break);
            }
            nir_pop_if(&b, NULL);
            nir_store_var(&b, v_tri, nir_imm_int(&b, 1), 1);
         }
         nir_pop_loop(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   emit_clique_epilogue(&b, clique_base, e9, lane);
   return nir;
}

static bool
compile_cb_nir(nir_shader *nir, struct agx_shader_part *out,
               struct agx_apple9_compute_profile *prof_out)
{
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_algebraic);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_opt_algebraic_late);
   NIR_PASS(_, nir, nir_opt_dce);

   memset(prof_out, 0, sizeof(*prof_out));
   const char *reason = NULL;
   bool ok = agx_compile_apple9_tiny_arch(nir, AGX_ARCH_APPLE10, out,
                                          prof_out, &reason);
   if (!ok) {
      fprintf(stderr, "hk_rt_hw: failed to compile clique callback %s: %s\n",
              nir->info.name ? nir->info.name : "?",
              reason ? reason : "unknown");
   }
   ralloc_free(nir);
   return ok;
}

static void
build_cb_launch_stub(uint8_t *dst, uint64_t body_va,
                     const struct agx_apple9_compute_profile *prof,
                     uint64_t lock_va)
{
   memset(dst, 0, 256);
   size_t at = 0;
   /* alloc (8 B): compact compute, 0 shared units */
   dst[at + 0] = 0x07;
   dst[at + 3] = 0x0c;
   at += 8;
   /* target (10 B): 48-bit 64B-aligned VA + control 0x0e58 */
   uint16_t t0 = (uint16_t)(body_va & 0xffffu) | 7u;
   dst[at + 0] = (uint8_t)(t0 & 0xffu);
   dst[at + 1] = (uint8_t)(t0 >> 8);
   dst[at + 2] = 0x58;
   dst[at + 3] = 0x0e;
   dst[at + 6] = (uint8_t)((body_va >> 16) & 0xffu);
   dst[at + 7] = (uint8_t)((body_va >> 24) & 0xffu);
   dst[at + 8] = (uint8_t)((body_va >> 32) & 0xffu);
   dst[at + 9] = (uint8_t)((body_va >> 40) & 0xffu);
   at += 10;
   /* frame (10 B): publication pairs + per-thread scratch extents */
   uint32_t pub = MAX2(prof->publication_count, 2u);
   uint16_t f0 = (uint16_t)(0x0007u | (((pub + 1u) / 2u) << 7));
   uint32_t ext_a = MAX2(prof->scratch_size, prof->atomic_frame_size);
   uint16_t ea_w = (uint16_t)MIN2(DIV_ROUND_UP(ext_a, 4u), 0xffffu);
   uint16_t eb_w = (uint16_t)MIN2(DIV_ROUND_UP(prof->scratch_size, 16u), 0xffffu);
   dst[at + 0] = (uint8_t)(f0 & 0xffu);
   dst[at + 1] = (uint8_t)(f0 >> 8);
   dst[at + 2] = 0x00;
   dst[at + 3] = 0x0d;
   dst[at + 6] = (uint8_t)(ea_w & 0xffu);
   dst[at + 7] = (uint8_t)(ea_w >> 8);
   dst[at + 8] = (uint8_t)(eb_w & 0xffu);
   dst[at + 9] = (uint8_t)(eb_w >> 8);
   at += 10;
   /* Uniforms: u0 = RAY_BASE, u1 = HIT_BASE, u2 = CAND_BASE,
    *           u3:u4 = 64-bit VA of per-ray_slot hardware spinlock array */
   const uint32_t uvals[5] = { HK_RT_HW_RAY_BASE, HK_RT_HW_HIT_BASE,
                               HK_RT_HW_CAND_BASE,
                               (uint32_t)lock_va, (uint32_t)(lock_va >> 32) };
   for (unsigned i = 0; i < 5; ++i) {
      agx_apple9_encode_literal32(dst + at, 10, uvals[i]);
      at += 8;
      agx_apple9_encode_argument_word(dst + at, i, 10, false);
      at += 4;
   }
   /* STOP */
   dst[at + 0] = 0x0e;
}

bool
hk_rt_hw_supported(const struct agx_device *agx_dev)
{
   if (!agx_dev || !agx_is_apple10(agx_dev))
      return false;
   if (!(agx_dev->params.features & DRM_ASAHI_FEATURE_HW_RT))
      return false;
   if (debug_get_bool_option("HK_NO_HW_RT", false))
      return false;
   return true;
}

bool
hk_rt_hw_available(const struct hk_device *dev)
{
   return dev && dev->rt_hw.enabled;
}

VkResult
hk_rt_hw_init(struct hk_device *dev)
{
   memset(&dev->rt_hw, 0, sizeof(dev->rt_hw));

   if (!hk_rt_hw_supported(&dev->dev))
      return VK_SUCCESS;

   struct agx_shader_part cb_noop = {0}, cb_tri = {0};
   struct agx_apple9_compute_profile p_noop = {0}, p_tri = {0};
   if (!compile_cb_nir(build_cb_noop_nir(), &cb_noop, &p_noop) ||
       !compile_cb_nir(build_cb_tri_nir(), &cb_tri, &p_tri)) {
      mesa_logw_once("HW RT callback compilation failed, using software RT");
      free(cb_noop.binary);
      free(cb_tri.binary);
      return VK_SUCCESS; /* Gracefully fall back to SW RT if compile fails */
   }

   struct agx_bo *tables_bo =
      agx_bo_create(&dev->dev, 0x40000, 0, AGX_BO_WRITEBACK, "G17G HW RT tables");
   struct agx_bo *code_bo =
      agx_bo_create(&dev->dev, 0x10000, 0, AGX_BO_EXEC | AGX_BO_LOW_VA, "G17G HW RT cliques");
   if (!tables_bo || !code_bo) {
      if (tables_bo) agx_bo_unreference(&dev->dev, tables_bo);
      if (code_bo) agx_bo_unreference(&dev->dev, code_bo);
      free(cb_noop.binary);
      free(cb_tri.binary);
      return VK_SUCCESS;
   }

   uint8_t *tbl_cpu = agx_bo_map(tables_bo);
   uint8_t *code_cpu = agx_bo_map(code_bo);
   if (!tbl_cpu || !code_cpu) {
      agx_bo_unreference(&dev->dev, tables_bo);
      agx_bo_unreference(&dev->dev, code_bo);
      free(cb_noop.binary);
      free(cb_tri.binary);
      return VK_SUCCESS;
   }

   memset(tbl_cpu, 0, 0x40000);
   memset(code_cpu, 0, 0x10000);

   /* Place clique launch stubs and compiled bodies at 64B-aligned offsets. */
   const uint64_t code_va = code_bo->va->addr;
   const uint64_t stub_noop_va = code_va + 0;
   const uint64_t stub_tri_va = code_va + 256;
   size_t off = 512;

   const uint64_t body_noop_va = code_va + off;
   memcpy(code_cpu + off, cb_noop.binary, cb_noop.info.binary_size);
   off = ALIGN_POT(off + cb_noop.info.binary_size, 64);

   const uint64_t body_tri_va = code_va + off;
   memcpy(code_cpu + off, cb_tri.binary, cb_tri.info.binary_size);
   off = ALIGN_POT(off + cb_tri.info.binary_size, 64);

   assert(off <= 0x10000);

   const uint64_t tbl_va = tables_bo->va->addr;
   const uint64_t lock_va = tbl_va + 0x18000u; /* 4096 x 4B = 16 KiB zero-init */
   build_cb_launch_stub(code_cpu + 0, body_noop_va, &p_noop, lock_va);
   build_cb_launch_stub(code_cpu + 256, body_tri_va, &p_tri, lock_va);

   free(cb_noop.binary);
   free(cb_tri.binary);

   /* Populate Apple10 RT hardware internal control tables (TA, TB, TD, TG, TH0, TH1). */
   const uint64_t z0_va = tbl_va + 0x10000u;
   const uint64_t z1_va = tbl_va + 0x11000u;
   const uint64_t th0_va = tbl_va + HK_RT_HW_OFF_TH0;
   const uint64_t th1_va = tbl_va + HK_RT_HW_OFF_TH1;
   *(uint32_t *)(tbl_cpu + HK_RT_HW_OFF_TA + 0x00) = 0x0b6d0019u;
   *(uint64_t *)(tbl_cpu + HK_RT_HW_OFF_TA + 0x08) = z0_va >> 4;
   *(uint32_t *)(tbl_cpu + HK_RT_HW_OFF_TB + 0x00) = 0x00000019u;
   *(uint32_t *)(tbl_cpu + HK_RT_HW_OFF_TB + 0x04) = 0x10000000u;
   *(uint32_t *)(tbl_cpu + HK_RT_HW_OFF_TB + 0x08) = 0x073c7774u;
   *(uint32_t *)(tbl_cpu + HK_RT_HW_OFF_TB + 0x0c) = 0x80000000u;
   memcpy(tbl_cpu + HK_RT_HW_OFF_TB + 0x14, &z1_va, 8);
   *(uint32_t *)(tbl_cpu + HK_RT_HW_OFF_TD + 0x20) = 0x60000000u;
   *(uint32_t *)(tbl_cpu + HK_RT_HW_OFF_TD + 0x24) = 0x0000075bu;
   *(uint64_t *)(tbl_cpu + HK_RT_HW_OFF_TG + 0x00) = th0_va;
   *(uint64_t *)(tbl_cpu + HK_RT_HW_OFF_TG + 0x08) = th1_va;
   *(uint32_t *)(tbl_cpu + HK_RT_HW_OFF_TH0 + 0x00) = 0x01ab0400u;
   *(uint32_t *)(tbl_cpu + HK_RT_HW_OFF_TH1 + 0x00) = 0x01ab0300u;

   /* Populate IFT object at tables_bo + HK_RT_HW_OFF_IFT_OBJ:
    * All 32,000 slots route to prefix row 0 (0x80000000u | 0). */
   const uint64_t ift_obj_va = tbl_va + HK_RT_HW_OFF_IFT_OBJ;
   *(uint64_t *)(tbl_cpu + HK_RT_HW_OFF_IFT_OBJ + 0x130) = ift_obj_va;
   *(uint32_t *)(tbl_cpu + HK_RT_HW_OFF_IFT_OBJ + 0x138) = 32000u;
   uint32_t *ift_slots = (uint32_t *)(tbl_cpu + HK_RT_HW_OFF_IFT_SLOTS);
   for (unsigned i = 0; i < 32000; ++i)
      ift_slots[i] = 0x80000000u;

   /* Populate 0x1a059 callback dispatch table (prefix row 0 + library blocks). */
   uint64_t *cb_tbl = (uint64_t *)(tbl_cpu + HK_RT_HW_OFF_CB_TABLE);
   const uint64_t attr_hi = (0x80000000ull | 0x3d0ull) << 32;

   for (unsigned c = 0; c < 8; ++c) {
      cb_tbl[c * 2 + 0] = (c < 6u) ? stub_tri_va : stub_noop_va;
      cb_tbl[c * 2 + 1] = attr_hi;
   }
   uint64_t *lib_tbl = cb_tbl + 16; /* +0x80 */
   for (unsigned idx = 0; idx < 14 * 64; ++idx) {
      lib_tbl[idx * 2 + 0] = stub_tri_va;
      lib_tbl[idx * 2 + 1] = attr_hi;
   }

   dev->rt_hw.tables_bo = tables_bo;
   dev->rt_hw.code_bo = code_bo;
   dev->rt_hw.tables_va = tbl_va;
   dev->rt_hw.ift_slots_va = tbl_va + HK_RT_HW_OFF_IFT_SLOTS;
   dev->rt_hw.cb_table_va = tbl_va + HK_RT_HW_OFF_CB_TABLE;
   dev->rt_hw.cb_lib_va = dev->rt_hw.cb_table_va + 0x80;
   dev->rt_hw.default_stub_va = stub_noop_va;
   dev->rt_hw.enabled = true;
   dev->dev.g17g_rt_tables_va = tbl_va;
   return VK_SUCCESS;
}

void
hk_rt_hw_finish(struct hk_device *dev)
{
   if (dev->rt_hw.tables_bo) {
      agx_bo_unreference(&dev->dev, dev->rt_hw.tables_bo);
      dev->rt_hw.tables_bo = NULL;
   }
   if (dev->rt_hw.code_bo) {
      agx_bo_unreference(&dev->dev, dev->rt_hw.code_bo);
      dev->rt_hw.code_bo = NULL;
   }
   dev->rt_hw.enabled = false;
   dev->dev.g17g_rt_tables_va = 0;
}

void
hk_rt_hw_fill_drm_rt(const struct hk_device *dev, bool instanced,
                     struct drm_asahi_compute_rt *out)
{
   const uint32_t R = instanced ? HK_RT_HW_R_INST : HK_RT_HW_R_NONINST;
   const uint32_t total = instanced ? HK_RT_HW_TOTAL_INST : HK_RT_HW_TOTAL_NONINST;
   *out = (struct drm_asahi_compute_rt){
      .table_base = dev->rt_hw.cb_table_va,
      .table_lib_base = dev->rt_hw.cb_lib_va,
      .default_stub = dev->rt_hw.default_stub_va,
      .table_prefix_ctrl = 2,
      .table_lib_ctrl = 0xc0003800u,
      .default_attr = 0x160u,
      .ray_record_param = R,
      .rt_mem_bytes = total,
      .rt_mem_pages_ctrl = (1u << 18) | (total / 4096u + 1u),
      .rt_slots_param = 0x60u,
      .rt_mem_ctrl = 0x0eu,
   };
}

/* =========================================================================
 * User-Shader NIR Emission Helpers
 * ========================================================================= */

void
hk_nir_emit_rt_hw_config(nir_builder *b, bool instanced)
{
   /* RT sp=0 & sp=1 config is emitted once per dispatch in the Apple10 compute
    * launch program (agx_apple9_launch.c), eliminating per-workgroup races. */
   (void)b;
   (void)instanced;
}

nir_def *
hk_nir_rt_hw_claim_te(nir_builder *b, nir_def *as_va, nir_variable *claimed_as)
{
   /* Per-dispatch zero-initialized 64 B TE buffer at u[16:17]:
    *   +0..+7   : uint64_t te[0] (AS VA read by RT hardware)
    *   +32..+35 : uint32_t state (0=empty, 1=claiming, 2=ready)
    * Once state==2, te[0] is immutable for the entire dispatch, so caching
    * the claimed AS VA in a per-thread variable eliminates coherent loads on
    * all subsequent rays. */
   nir_variable *v_ok = nir_local_variable_create(b->impl, glsl_bool_type(), "rt_te_ok");

   if (claimed_as) {
      nir_def *cached = nir_iand(b, nir_ine_imm(b, as_va, 0),
                                 nir_ieq(b, nir_load_var(b, claimed_as), as_va));
      nir_store_var(b, v_ok, cached, 1);
      nir_push_if(b, nir_inot(b, cached));
   } else {
      nir_store_var(b, v_ok, nir_imm_false(b), 1);
   }

   nir_def *te_lo = nir_rt_load_uniform_agx(b, .base = 16);
   nir_def *te_hi = nir_rt_load_uniform_agx(b, .base = 17);
   nir_def *te_va = nir_pack_64_2x32_split(b, te_lo, te_hi);
   nir_def *st_va = nir_iadd_imm(b, te_va, 32);

   nir_def *cur = nir_build_load_global(b, 1, 64, te_va,
                                        .access = ACCESS_COHERENT, .align_mul = 8);
   nir_def *st = nir_build_load_global(b, 1, 32, st_va,
                                       .access = ACCESS_COHERENT, .align_mul = 4);
   nir_def *fast_ok = nir_iand(b, nir_ieq_imm(b, st, 2u), nir_ieq(b, cur, as_va));
   nir_store_var(b, v_ok, fast_ok, 1);

   nir_push_if(b, nir_inot(b, fast_ok));
   {
      nir_push_if(b, nir_ieq_imm(b, st, 0u));
      {
         nir_def *prev = nir_global_atomic_swap(b, 32, st_va,
                                                nir_imm_int(b, 0u),
                                                nir_imm_int(b, 1u),
                                                .atomic_op = nir_atomic_op_cmpxchg);
         nir_push_if(b, nir_ieq_imm(b, prev, 0u));
         {
            /* Publish te[0] through the SLC/L2 atomic unit so the Apple10 RTU
             * is guaranteed to observe as_va rather than stale zeroed DRAM. */
            nir_def *as_lo = nir_unpack_64_2x32_split_x(b, as_va);
            nir_def *as_hi = nir_unpack_64_2x32_split_y(b, as_va);
            nir_global_atomic(b, 32, te_va, as_lo, .atomic_op = nir_atomic_op_xchg);
            nir_global_atomic(b, 32, nir_iadd_imm(b, te_va, 4), as_hi,
                              .atomic_op = nir_atomic_op_xchg);
            nir_barrier(b, .execution_scope = SCOPE_SUBGROUP,
                        .memory_scope = SCOPE_DEVICE,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_global);
            /* Refresh sp=0 +48 (TE, TF) once from the sole claiming thread
             * using the exact encode_rt_cfg_write format before releasing
             * waiting warps via st_va = 2. */
            nir_def *tlo = nir_rt_load_uniform_agx(b, .base = 14);
            nir_def *thi = nir_rt_load_uniform_agx(b, .base = 15);
            nir_def *tva = nir_pack_64_2x32_split(b, tlo, thi);
            nir_def *tf = nir_iadd_imm(b, tva, HK_RT_HW_OFF_TF);
            nir_def *zero = nir_imm_int(b, 0);
            nir_rt_write_agx(b, nir_vec4(b, te_lo, te_hi,
                                         nir_unpack_64_2x32_split_x(b, tf),
                                         nir_unpack_64_2x32_split_y(b, tf)),
                             zero, zero, .base = 48,
                             .desc_set = rt_pack_ds(0, 0x22, 46, 0x22),
                             .flags = rt_pack_fl(0x04, AGX_APPLE10_RT_FLAG_S_UNIF |
                                                       AGX_APPLE10_RT_FLAG_B12_02, 0));
            nir_rt_sync_agx(b, .base = 0x11);
            nir_global_atomic(b, 32, st_va, nir_imm_int(b, 2u),
                              .atomic_op = nir_atomic_op_xchg);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);

      /* Spin briefly while winner transitions state 1 -> 2. */
      nir_push_loop(b);
      {
         nir_def *st2 = nir_build_load_global(b, 1, 32, st_va,
                                              .access = ACCESS_COHERENT, .align_mul = 4);
         nir_push_if(b, nir_ine_imm(b, st2, 1u));
         {
            nir_def *cur2 = nir_build_load_global(b, 1, 64, te_va,
                                                  .access = ACCESS_COHERENT, .align_mul = 8);
            nir_store_var(b, v_ok,
                          nir_iand(b, nir_ieq_imm(b, st2, 2u), nir_ieq(b, cur2, as_va)), 1);
            nir_jump(b, nir_jump_break);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);
   }
   nir_pop_if(b, NULL);

   if (claimed_as) {
      nir_push_if(b, nir_load_var(b, v_ok));
      {
         nir_store_var(b, claimed_as, as_va, 1);
      }
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
   }

   return nir_load_var(b, v_ok);
}

struct hk_rt_hw_trace_result
hk_nir_emit_rt_hw_trace(nir_builder *b, bool instanced,
                        nir_def *vk_ray_flags,
                        nir_def *cull_mask, nir_def *orig,
                        nir_def *tmin, nir_def *dir,
                        nir_def *tmax, bool use_ift,
                        uint32_t read_mask)
{
   /* 1. Compute hardware ray slot & on-chip hit bank base. */
   nir_def *sr_ea = nir_rt_get_sr_agx(b, .base = 0xea);
   nir_def *ray_slot = nir_iand_imm(b, sr_ea, 0xfffu);
   nir_def *x_ray = nir_ishl_imm(b, ray_slot, 6);
   nir_def *hit_base = nir_iadd(b, nir_imm_int(b, HK_RT_HW_HIT_BASE), x_ray);

   /* 2. Clear hit_status & cand_cnt, store tmin & vk_ray_flags in hit bank. */
   rt_wr_gpr(b, nir_vec2(b, nir_imm_int(b, 0), tmax), hit_base, HK_RT_HW_HIT_STATUS);
   rt_wr_gpr(b, nir_vec2(b, nir_imm_int(b, 0), tmin), hit_base, HK_RT_HW_HIT_CAND_CNT);
   const uint32_t extra_bits =
      (instanced ? HK_RT_HW_VK_FLAG_INSTANCED : 0u) |
      ((instanced && (read_mask & HK_RT_HW_READ_OBJ_RAY)) ? HK_RT_HW_VK_FLAG_NEED_OBJ_RAY : 0u) |
      (!(read_mask & HK_RT_HW_READ_T_BARY_LEAF) ? HK_RT_HW_VK_FLAG_STATUS_ONLY : 0u);
   nir_def *stored_vk_flags = nir_ior_imm(
      b, nir_iand_imm(b, vk_ray_flags, HK_RT_HW_VK_FLAGS_MASK), extra_bits);
   rt_wr_gpr(b, stored_vk_flags, hit_base, HK_RT_HW_HIT_VK_FLAGS);

   /* 3. Build hardware ray flags word (+28):
    *    [1:0]  forced opacity (1=opaque, 2=non-opaque)
    *    [11]   terminate on first hit
    *    [14]   no force opacity
    *    [25:18] 8-bit cull mask */
   nir_def *f_op = nir_ine_imm(
      b, nir_iand_imm(b, vk_ray_flags, SpvRayFlagsOpaqueKHRMask), 0);
   nir_def *f_nop = nir_ine_imm(
      b, nir_iand_imm(b, vk_ray_flags, SpvRayFlagsNoOpaqueKHRMask), 0);
   nir_def *f_term = nir_ine_imm(
      b, nir_iand_imm(b, vk_ray_flags, SpvRayFlagsTerminateOnFirstHitKHRMask), 0);
   nir_def *hw_op = nir_bcsel(b, f_op, nir_imm_int(b, 1u),
                              nir_bcsel(b, f_nop, nir_imm_int(b, 2u),
                                        nir_imm_int(b, 0x4000u)));
   nir_def *hw_flags = nir_ior(
      b,
      nir_ior(b, hw_op,
              nir_bcsel(b, f_term, nir_imm_int(b, 0x800u), nir_imm_int(b, 0))),
      nir_ishl_imm(b, nir_iand_imm(b, cull_mask, 0xffu), 18));

   /* 4. Write primary ray record to sp=2 @ u19 (0x8000) + x_ray. */
   rt_wr_unif(b, nir_vec4(b, nir_channel(b, orig, 0), nir_channel(b, dir, 0),
                          nir_channel(b, orig, 1), nir_channel(b, dir, 1)),
              19, x_ray, 0);
   rt_wr_unif(b, nir_vec3(b, nir_channel(b, orig, 2), nir_channel(b, dir, 2), tmax),
              19, x_ray, 16);
   rt_wr_unif(b, nir_vec4(b, nir_imm_int(b, instanced ? 0u : 0x100u),
                          instanced ? nir_imm_int(b, 0u) : tmin,
                          nir_imm_int(b, 0), nir_imm_int(b, 0)),
              19, x_ray, 36);
   rt_wr_unif(b, nir_vec3(b, nir_imm_int(b, 0), nir_imm_int(b, 0), nir_imm_int(b, 0)),
              19, x_ray, 52);
   rt_wr_unif(b, nir_vec2(b, hw_flags, nir_imm_int(b, 0)), 19, x_ray, 28);

   /* 5. Launch hardware BVH8 traversal! */
   nir_def *ift_va;
   if (use_ift) {
      nir_def *tbl_lo = nir_rt_load_uniform_agx(b, .base = 14);
      nir_def *tbl_hi = nir_rt_load_uniform_agx(b, .base = 15);
      nir_def *tbl_va = nir_pack_64_2x32_split(b, tbl_lo, tbl_hi);
      nir_def *iva = nir_iadd_imm(b, tbl_va, HK_RT_HW_OFF_IFT_SLOTS);
      ift_va = nir_vec2(b, nir_unpack_64_2x32_split_x(b, iva),
                        nir_unpack_64_2x32_split_y(b, iva));
   } else {
      ift_va = nir_vec2(b, nir_imm_int(b, 0), nir_imm_int(b, 0));
   }

   nir_def *x2_s = NULL, *x2_x = NULL;
   if (instanced) {
      /* Per-warp SoA instanced X2 slot:
       *   x2_s = (ray_slot & 0xfe0) * U_INST (72) + BASE_INST (0x5d8000)
       *   x2_x = ray_slot & 31
       * b10_6=0 addresses x2_s + (x2_x << 3), b10_6=1 adds +0x100. */
      nir_def *warp_base = nir_iand_imm(b, ray_slot, 0xfe0u);
      x2_s = nir_iadd_imm(b, nir_imul_imm(b, warp_base, HK_RT_HW_U_INST),
                          HK_RT_HW_BASE_INST);
      x2_x = nir_iand_imm(b, ray_slot, 31u);
      nir_def *z2 = nir_vec2(b, nir_imm_int(b, 0), nir_imm_int(b, 0));
      nir_def *x2_f2_tmin = nir_vec2(b, nir_imm_int(b, 0x100u), tmin);
      nir_rt_write_agx(b, x2_f2_tmin, x2_x, x2_s,
                       .base = 0,
                       .desc_set = rt_pack_ds(2, 0x02, 0, 0x22),
                       .flags = rt_pack_fl(0x08, AGX_APPLE10_RT_FLAG_X_EN |
                                                 AGX_APPLE10_RT_FLAG_B13_04, 0));
      nir_rt_write_agx(b, z2, x2_x, x2_s,
                       .base = 0,
                       .desc_set = rt_pack_ds(2, 0x02, 0, 0x22),
                       .flags = rt_pack_fl(0x08, AGX_APPLE10_RT_FLAG_X_EN |
                                                 AGX_APPLE10_RT_FLAG_B10_6 |
                                                 AGX_APPLE10_RT_FLAG_B13_04, 0));
   }

   nir_rt_pub_agx(b, nir_imm_int(b, 0), .base = 1, .flags = 1);
   nir_rt_pub_agx(b, sr_ea, .base = 2, .flags = 1);
   nir_rt_sync_agx(b, .base = 0x11);
   nir_rt_vote_ae_agx(b, ift_va, .base = 46,
                      .flags = 0xa0u | (instanced ? 0x100u : 0u));

   /* 6. Launch read + hardware step-join loop while bit 6 (64) is set. */
   nir_def *launch_ctrl;
   if (instanced) {
      launch_ctrl = nir_rt_read_agx(
         b, 1, x2_x, x2_s,
         .base = 0x07,
         .desc_set = rt_pack_ds(2, 0x08, 0, 0x02),
         .flags = rt_pack_fl(0x08, AGX_APPLE10_RT_FLAG_X_EN |
                                   AGX_APPLE10_RT_FLAG_B10_6 |
                                   AGX_APPLE10_RT_FLAG_B13_04 |
                                   AGX_APPLE10_RT_FLAG_WAIT_SLOT7, 0));
   } else {
      launch_ctrl = nir_rt_read_agx(
         b, 1, x_ray, nir_imm_int(b, 0),
         .base = 0x33,
         .desc_set = rt_pack_ds(2, 0x08, 19, 0x22),
         .flags = rt_pack_fl(0, AGX_APPLE10_RT_FLAG_S_UNIF | AGX_APPLE10_RT_FLAG_X_EN |
                                AGX_APPLE10_RT_FLAG_WAIT_SLOT7, 0));
   }
   nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, launch_ctrl, 64u), 0));
   {
      nir_def *step_addr = instanced
         ? nir_iadd_imm(b, nir_iadd(b, x2_s, nir_ishl_imm(b, x2_x, 3)), 0x100u)
         : nir_iadd_imm(b, nir_iadd(b, nir_imm_int(b, HK_RT_HW_RAY_BASE), x_ray), 44u);
      nir_def *zero = nir_imm_int(b, 0);
      nir_push_loop(b);
      {
         nir_def *ctrl = nir_rt_step_read_agx(b, step_addr);
         nir_def *ack = nir_iand_imm(b, ctrl, ~64u);
         nir_rt_pub_agx(b, sr_ea, .base = 4, .flags = 1);
         nir_rt_write_agx(b, ack, zero, step_addr,
                          .base = 7,
                          .desc_set = rt_pack_ds(0, 0x08, 0, 0x22),
                          .flags = rt_pack_fl(0, AGX_APPLE10_RT_FLAG_B13_04, 0));
         nir_rt_sync_agx(b, .base = 0x09);
         nir_rt_vote_af_agx(b);
         nir_def *after = nir_rt_read_agx(
            b, 1, zero, step_addr,
            .base = 7,
            .desc_set = rt_pack_ds(0, 0x08, 0, 0x22),
            .flags = rt_pack_fl(0, AGX_APPLE10_RT_FLAG_B13_04 |
                                   AGX_APPLE10_RT_FLAG_WAIT_SLOT7, 0));
         nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, after, 64u), 0));
         {
            nir_jump(b, nir_jump_break);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);
   }
   nir_pop_if(b, NULL);

   /* 7. Read back on-chip hit results from HK_RT_HW_HIT_BASE + x_ray. */
   const bool need_tbl = !!(read_mask & HK_RT_HW_READ_T_BARY_LEAF);
   const bool need_cand = !!(read_mask & HK_RT_HW_READ_CAND_CNT);
   const bool need_obj_ray = !!(read_mask & HK_RT_HW_READ_OBJ_RAY);
   struct hk_rt_hw_trace_result res;
   if (need_tbl) {
      nir_def *st_t = rt_rd_gpr(b, 2, hit_base, HK_RT_HW_HIT_STATUS);
      nir_def *uv = rt_rd_gpr(b, 2, hit_base, HK_RT_HW_HIT_BARY_U);
      nir_def *lf = rt_rd_gpr(b, 2, hit_base, HK_RT_HW_HIT_LEAF_LO);
      res.status = nir_channel(b, st_t, 0);
      res.hit_t = nir_channel(b, st_t, 1);
      res.bary_u = nir_channel(b, uv, 0);
      res.bary_v = nir_channel(b, uv, 1);
      res.leaf_va = nir_pack_64_2x32_split(b, nir_channel(b, lf, 0),
                                           nir_channel(b, lf, 1));
   } else {
      res.status = rt_rd_gpr(b, 1, hit_base, HK_RT_HW_HIT_STATUS);
      res.hit_t = tmax;
      res.bary_u = nir_imm_float(b, 0.0f);
      res.bary_v = nir_imm_float(b, 0.0f);
      res.leaf_va = nir_imm_int64(b, 0);
   }
   res.cand_cnt = need_cand ? rt_rd_gpr(b, 1, hit_base, HK_RT_HW_HIT_CAND_CNT)
                            : nir_imm_int(b, 0);
   if (instanced && need_obj_ray) {
      nir_def *ox_dx = rt_rd_gpr(b, 2, hit_base, HK_RT_HW_HIT_OBJ_OX);
      nir_def *oy_dy = rt_rd_gpr(b, 2, hit_base, HK_RT_HW_HIT_OBJ_OY);
      nir_def *oz_dz = rt_rd_gpr(b, 2, hit_base, HK_RT_HW_HIT_OBJ_OZ);
      res.obj_orig = nir_vec3(b, nir_channel(b, ox_dx, 0),
                              nir_channel(b, oy_dy, 0),
                              nir_channel(b, oz_dz, 0));
      res.obj_dir = nir_vec3(b, nir_channel(b, ox_dx, 1),
                             nir_channel(b, oy_dy, 1),
                             nir_channel(b, oz_dz, 1));
   } else {
      res.obj_orig = orig;
      res.obj_dir = dir;
   }
   res.ray_slot = ray_slot;
   return res;
}

void
hk_nir_read_rt_hw_cand(nir_builder *b, nir_def *ray_slot, nir_def *cand_idx,
                       nir_def **out_type, nir_def **out_t,
                       nir_def **out_bary_u, nir_def **out_bary_v,
                       nir_def **out_leaf_va,
                       nir_def **out_obj_orig, nir_def **out_obj_dir)
{
   nir_def *cbase = nir_iadd(
      b,
      nir_iadd(b, nir_imm_int(b, HK_RT_HW_CAND_BASE),
               nir_ishl_imm(b, ray_slot, 8)),
      nir_ishl_imm(b, cand_idx, 6));
   nir_def *w01 = rt_rd_gpr(b, 2, cbase, HK_RT_HW_CAND_TYPE);
   nir_def *w23 = rt_rd_gpr(b, 2, cbase, HK_RT_HW_CAND_BARY_U);
   nir_def *w45 = rt_rd_gpr(b, 2, cbase, HK_RT_HW_CAND_LEAF_LO);
   nir_def *w67 = rt_rd_gpr(b, 2, cbase, HK_RT_HW_CAND_OBJ_OX);
   nir_def *w89 = rt_rd_gpr(b, 2, cbase, HK_RT_HW_CAND_OBJ_OZ);
   nir_def *wab = rt_rd_gpr(b, 2, cbase, HK_RT_HW_CAND_OBJ_DY);
   *out_type = nir_channel(b, w01, 0);
   *out_t = nir_channel(b, w01, 1);
   *out_bary_u = nir_channel(b, w23, 0);
   *out_bary_v = nir_channel(b, w23, 1);
   *out_leaf_va = nir_pack_64_2x32_split(b, nir_channel(b, w45, 0),
                                         nir_channel(b, w45, 1));
   *out_obj_orig = nir_vec3(b, nir_channel(b, w67, 0),
                            nir_channel(b, w67, 1),
                            nir_channel(b, w89, 0));
   *out_obj_dir = nir_vec3(b, nir_channel(b, w89, 1),
                           nir_channel(b, wab, 0),
                           nir_channel(b, wab, 1));
}
