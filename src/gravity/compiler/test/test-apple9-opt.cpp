/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "test-apple9-helpers.h"
#include "apple9_ra_assign.h"
#include "apple9_ra_sched.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_compile_apple9_priv.h"
}
#include "agx_compile_apple9.h"

#include <gtest/gtest.h>

namespace {

class Apple9Optimization : public ::testing::Test {
 protected:
   agx_apple9_vir_program p;
   void SetUp() override { agx_apple9_vir_init(&p); }
   void TearDown() override { agx_apple9_vir_finish(&p); }

   uint32_t imm(uint32_t v)
   {
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, v);
   }
   uint32_t add(uint32_t a, uint32_t b)
   {
      return a9_alu2(&p, AGX_APPLE9_VIR_IADD, a, b, 0);
   }
   uint32_t uni(unsigned idx)
   {
      uint32_t z = imm(0);
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &z, 1, idx);
   }
   bool opt(const agx_apple9_uniform_constants *c = nullptr)
   {
      return agx_apple9_optimize_vir_with_constants(&p, c);
   }
};

} /* anonymous namespace */

TEST_F(Apple9Optimization, FoldsWrappingArithmeticAndRegisterShifts)
{
   auto sum = add(imm(0xffffffffu), imm(2u));
   auto neg = imm(0x80000001u);
   auto sh = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ISHR, &neg, 1, 31);
   auto res = add(sum, sh);

   auto input = imm(0x81234567u);
   uint32_t s1[] = {input, imm(33)};
   auto log_sh = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_USHR, s1, 2, 0);
   auto arith_sh = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ISHR, s1, 2, 0);
   uint32_t s2[] = {input, imm(0x10004u)};
   auto low_sh = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_USHR, s2, 2, 0);

   ASSERT_TRUE(opt());
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_definition(&p, sum)->immediate, 1u);
   EXPECT_EQ(agx_apple9_definition(&p, sh)->immediate, 0xffffffffu);
   EXPECT_EQ(agx_apple9_definition(&p, res)->op, AGX_APPLE9_VIR_IMM);
   EXPECT_EQ(agx_apple9_definition(&p, res)->immediate, 0u);
   EXPECT_EQ(agx_apple9_definition(&p, log_sh)->immediate, 0u);
   EXPECT_EQ(agx_apple9_definition(&p, arith_sh)->immediate, 0xffffffffu);
   EXPECT_EQ(agx_apple9_definition(&p, low_sh)->immediate, 0x08123456u);
}

TEST_F(Apple9Optimization, UniformAndImmediateInlining)
{
   /* FADD + FMA inline uniform & minifloat immediate, leaving only GPR uses. */
   auto u63 = uni(63);
   auto u255 = uni(255);
   auto in = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a0);
   auto fsum = a9_alu2(&p, AGX_APPLE9_VIR_FADD, in, u63, 0);
   auto fma = a9_alu3(&p, AGX_APPLE9_VIR_FMA, u63, in, imm(0xbe800000u), 0);
   auto x255 = a9_alu2(&p, AGX_APPLE9_VIR_IXOR, u255, in, 0);

   /* SELECT with 4 uniforms keeps all 4 inline; distinct u243 vs u255 stay distinct. */
   uint32_t sel_s[4] = {uni(240), uni(241), uni(242), uni(243)};
   auto sel0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, sel_s, 4,
                                   AGX_APPLE9_SELECT_ULT);
   sel_s[3] = uni(255);
   auto sel1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, sel_s, 4,
                                   AGX_APPLE9_SELECT_ULT);

   /* PREDICATE_COMPARE and variable USHR inline uniform source 1; FRCP refuses. */
   auto u240 = uni(240);
   uint32_t ps[] = {in, u240};
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_PREDICATE_COMPARE, ps, 2, AGX_APPLE9_PREDICATE_ULT));
   auto *pred = agx_apple9_last_instr(&p);
   auto sh_u = a9_alu2(&p, AGX_APPLE9_VIR_USHR, in, u240, 0);
   auto rcp = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRCP, &u240, 1, 2);

   a9_test_set_output(&p, add(add(add(fsum, fma), add(sel0, sel1)),
                              add(add(x255, sh_u), rcp)));
   ASSERT_TRUE(opt());
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));

   const auto *A = agx_apple9_definition(&p, fsum);
   EXPECT_EQ(A->srcs[0].kind, A9_LOC_SSA);
   EXPECT_EQ(A->srcs[1].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(A->srcs[1].value, 63u);

   const auto *F = agx_apple9_definition(&p, fma);
   EXPECT_EQ(F->srcs[1].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(F->srcs[2].kind, A9_LOC_IMM);
   EXPECT_EQ(F->srcs[2].value, 0xbe800000u);
   EXPECT_EQ(agx_apple9_uses(&p, u63), nullptr);

   const auto *X = agx_apple9_definition(&p, x255);
   EXPECT_EQ(X->srcs[0].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(X->srcs[0].value, 255u);

   const auto *S0 = agx_apple9_definition(&p, sel0);
   const auto *S1 = agx_apple9_definition(&p, sel1);
   for (unsigned s = 0; s < 4; ++s) {
      EXPECT_EQ(S0->srcs[s].kind, A9_LOC_UNIFORM);
      EXPECT_EQ(S1->srcs[s].kind, A9_LOC_UNIFORM);
   }
   EXPECT_EQ(S0->srcs[3].value, 243u);
   EXPECT_EQ(S1->srcs[3].value, 255u);

   EXPECT_EQ(pred->srcs[1].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(pred->srcs[1].value, 240u);
   EXPECT_EQ(agx_apple9_definition(&p, sh_u)->srcs[1].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(agx_apple9_definition(&p, rcp)->srcs[0].kind, A9_LOC_SSA);
}

TEST_F(Apple9Optimization, UniformMutationBarriersAndCrossBlockScope)
{
   /* 1. STORE_UNIFORM blocks folding prior reads & blocks CSE across write. */
   {
      auto in = agx_apple9_vir_emit_entry_reg(&p, 4);
      auto first = uni(48);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_STORE_UNIFORM, &in, 1, 48));
      auto old_sum = a9_alu2(&p, AGX_APPLE9_VIR_FADD, first, in, 0);
      auto second = uni(48);
      auto new_sum = a9_alu2(&p, AGX_APPLE9_VIR_FADD, second, in, 0);
      a9_test_set_output(&p, new_sum);
      ASSERT_TRUE(opt());
      EXPECT_EQ(agx_apple9_definition(&p, old_sum)->srcs[0].kind, A9_LOC_SSA);
      EXPECT_EQ(agx_apple9_definition(&p, new_sum)->srcs[0].kind, A9_LOC_UNIFORM);
      EXPECT_NE(a9_test_output(&p), old_sum);
   }

   /* 2. Immutable uniform folds across EXEC_MASK_ELSE & blocks; mutable window does not. */
   for (bool is_mutable : {false, true}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto u = uni(240);
      auto in = agx_apple9_vir_emit_entry_reg(&p, 4);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_EXEC_MASK_ELSE, nullptr, 0, 0));
      auto after_mask = add(in, u);
      agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
      auto after_blk = add(in, u);
      a9_test_set_output(&p, add(after_mask, after_blk));
      if (is_mutable) {
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
            &p, AGX_APPLE9_VIR_STORE_UNIFORM, &in, 1, 240));
      }
      ASSERT_TRUE(opt());
      auto expected = is_mutable ? A9_LOC_SSA : A9_LOC_UNIFORM;
      EXPECT_EQ(agx_apple9_definition(&p, after_blk)->srcs[1].kind, expected);
      if (!is_mutable) {
         EXPECT_EQ(agx_apple9_definition(&p, after_mask)->srcs[1].kind, expected);
      }
   }

   /* 3. fold_saturate must not relocate FADD(v, u7) across STORE_UNIFORM u7. */
   agx_apple9_vir_finish(&p);
   agx_apple9_vir_init(&p);
   auto v = agx_apple9_vir_emit_entry_reg(&p, 0);
   auto nv = agx_apple9_vir_emit_entry_reg(&p, 1);
   auto u7 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, nullptr, 0, 7);
   auto x = a9_alu2(&p, AGX_APPLE9_VIR_FADD, v, u7, 0);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_STORE_UNIFORM, &nv, 1, 7));
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSAT, &x, 1, 0));
   ASSERT_TRUE(opt());
   const auto *out = agx_apple9_definition(&p, a9_test_output(&p));
   EXPECT_EQ(out->op, AGX_APPLE9_VIR_FADD_IMM);
   EXPECT_TRUE(out->saturate);
}

TEST_F(Apple9Optimization, FloatModifierCompositionAndCanonicalization)
{
   auto a = agx_apple9_vir_emit_entry_reg(&p, 4);
   auto b = agx_apple9_vir_emit_entry_reg(&p, 5);
   auto c = agx_apple9_vir_emit_entry_reg(&p, 6);
   auto d = agx_apple9_vir_emit_entry_reg(&p, 7);

   /* 1. SFU ops compose abs then neg. */
   auto abs_a = a9_alu2(&p, AGX_APPLE9_VIR_IAND, a, imm(0x7fffffffu), 0);
   auto neg_abs = a9_alu2(&p, AGX_APPLE9_VIR_IXOR, abs_a, imm(0x80000000u), 0);
   uint32_t sfus[6];
   unsigned n = 0;
   for (auto op : {AGX_APPLE9_VIR_FRCP, AGX_APPLE9_VIR_FRSQ, AGX_APPLE9_VIR_FEXP2,
                   AGX_APPLE9_VIR_FLOG2, AGX_APPLE9_VIR_FFLOOR, AGX_APPLE9_VIR_FROUND_EVEN})
      sfus[n++] = agx_apple9_vir_emit(&p, op, &neg_abs, 1, 3);

   /* 2. FSUB composes modifiers and keeps -abs(a)-b distinct from abs(a)-b. */
   auto neg_a = a9_alu2(&p, AGX_APPLE9_VIR_IXOR, a, imm(0x80000000u), 0);
   auto abs_na = a9_alu2(&p, AGX_APPLE9_VIR_IAND, neg_a, imm(0x7fffffffu), 0);
   auto neg_abs_na = a9_alu2(&p, AGX_APPLE9_VIR_IXOR, abs_na, imm(0x80000000u), 0);
   auto x = a9_alu2(&p, AGX_APPLE9_VIR_FSUB, neg_abs_na, b, 0);
   auto y = a9_alu2(&p, AGX_APPLE9_VIR_FSUB, abs_na, b, 0);
   auto xy = add(x, y);

   /* 3. FMIN folds only supported neg on src1 (not abs). */
   auto fmin_v = a9_alu2(&p, AGX_APPLE9_VIR_FMIN, a, neg_abs, 0);

   ASSERT_TRUE(opt());
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   for (unsigned i = 0; i < n; ++i) {
      const auto *I = agx_apple9_definition(&p, sfus[i]);
      EXPECT_EQ(agx_apple9_vir_src(I, 0), a);
      EXPECT_TRUE(I->srcs[0].abs && I->srcs[0].neg);
   }
   const auto *X = agx_apple9_definition(&p, x);
   const auto *Y = agx_apple9_definition(&p, y);
   EXPECT_EQ(X->op, AGX_APPLE9_VIR_FADD);
   EXPECT_TRUE(X->srcs[0].abs && X->srcs[0].neg && X->srcs[1].neg);
   EXPECT_FALSE(Y->srcs[0].neg);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, xy), 1), y);

   const auto *M = agx_apple9_definition(&p, fmin_v);
   EXPECT_EQ(agx_apple9_vir_src(M, 1), abs_a);
   EXPECT_TRUE(M->srcs[1].neg);
   EXPECT_FALSE(M->srcs[1].abs);

   /* 4. Float SELECT canonicalizes negated comparisons (reverses FGT<->FLT when both). */
   for (auto cond : {AGX_APPLE9_SELECT_FEQ, AGX_APPLE9_SELECT_FGT, AGX_APPLE9_SELECT_FLT}) {
      for (bool both : {false, true}) {
         agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
         auto na = a9_alu2(&p, AGX_APPLE9_VIR_IXOR, a, imm(0x80000000u), 0);
         auto nb = a9_alu2(&p, AGX_APPLE9_VIR_IXOR, b, imm(0x80000000u), 0);
         uint32_t ss[] = {na, both ? nb : b, c, d};
         a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, ss, 4, cond));
         ASSERT_TRUE(opt());
         const auto *S = agx_apple9_definition(&p, a9_test_output(&p));
         EXPECT_EQ(agx_apple9_vir_src(S, 0), a);
         EXPECT_EQ(agx_apple9_vir_src(S, 1), b);
         EXPECT_EQ(S->srcs[0].neg, both ? 0u : 1u);
         auto rev = cond == AGX_APPLE9_SELECT_FGT ? AGX_APPLE9_SELECT_FLT
                  : cond == AGX_APPLE9_SELECT_FLT ? AGX_APPLE9_SELECT_FGT : cond;
         EXPECT_EQ(S->immediate, both ? rev : cond);
      }
   }
}

TEST_F(Apple9Optimization, SaturationFusionScopeAndIdentity)
{
   struct {
      agx_apple9_vir_opcode op;
      unsigned nr_srcs, imm;
      bool fused;
   } cases[] = {
      {AGX_APPLE9_VIR_FADD, 2, 0, true},
      {AGX_APPLE9_VIR_FMUL, 2, 0, true},
      {AGX_APPLE9_VIR_FMA, 3, 0, true},
      {AGX_APPLE9_VIR_FRCP, 1, 3, true},
      {AGX_APPLE9_VIR_DERIVATIVE, 1, 0, true},
      {AGX_APPLE9_VIR_FMIN, 2, 0, false},
      {AGX_APPLE9_VIR_FFLOOR, 1, 3, false},
   };
   uint32_t src[] = {agx_apple9_vir_emit_entry_reg(&p, 4),
                     agx_apple9_vir_emit_entry_reg(&p, 5),
                     agx_apple9_vir_emit_entry_reg(&p, 6)};
   for (auto tc : cases) {
      agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
      auto v = agx_apple9_vir_emit(&p, tc.op, src, tc.nr_srcs, tc.imm);
      auto cl = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSAT, &v, 1, 0);
      a9_test_set_output(&p, cl);
      ASSERT_TRUE(opt());
      const auto *I = agx_apple9_definition(&p, cl);
      EXPECT_EQ(I->op, tc.fused ? tc.op : AGX_APPLE9_VIR_FADD_IMM);
      EXPECT_TRUE(I->saturate);
      EXPECT_EQ(agx_apple9_vir_src(I, 0), tc.fused ? src[0] : v);
   }

   /* Multi-use producer or EXEC_MASK_ELSE transition blocks saturation fusion. */
   for (bool mask_edge : {false, true}) {
      agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
      auto v = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRCP, &src[0], 1, 3);
      if (mask_edge) {
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_ELSE, nullptr, 0, 0));
      }
      auto cl = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSAT, &v, 1, 0);
      a9_test_set_output(&p, mask_edge ? cl : add(cl, v));
      ASSERT_TRUE(opt());
      EXPECT_EQ(agx_apple9_definition(&p, cl)->op, AGX_APPLE9_VIR_FADD_IMM);
      EXPECT_FALSE(agx_apple9_definition(&p, v)->saturate);
   }

   /* Saturation participates in CSE expression identity. */
   agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
   auto plain = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRCP, &src[0], 1, 3);
   auto clamped = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRCP, &src[0], 1, 3);
   agx_apple9_last_instr(&p)->saturate = true;
   a9_test_set_output(&p, add(plain, clamped));
   ASSERT_TRUE(opt());
   const auto *S = agx_apple9_definition(&p, a9_test_output(&p));
   EXPECT_EQ(agx_apple9_vir_src(S, 0), plain);
   EXPECT_EQ(agx_apple9_vir_src(S, 1), clamped);
}

TEST_F(Apple9Optimization, CseRespectsSignednessControlFlowAndMemory)
{
   auto x = agx_apple9_vir_emit_entry_reg(&p, 0);
   auto y = agx_apple9_vir_emit_entry_reg(&p, 1);
   auto z = agx_apple9_vir_emit_entry_reg(&p, 2);
   uint32_t xy[] = {x, y}, xyz[] = {x, y, z};

   /* IMUL_WIDE rewrites both product words but distinguishes signed vs unsigned. */
   auto u0 = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, xy, 2, false);
   auto u1 = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, xy, 2, false);
   auto s0 = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, xy, 2, true);
   auto lo = add(u0, u1);
   auto hi = add(u1 + 1, s0 + 1);

   /* ITER & CUBE deduplicate in-block, never across EXEC_MASK_PUSH/ELSE/block. */
   auto it0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ITER, nullptr, 0, 0);
   auto it1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ITER, nullptr, 0, 0);
   auto c0a = a9_tuple(&p, AGX_APPLE9_VIR_CUBE, 2, xyz, 3, 0);
   auto c0b = a9_tuple(&p, AGX_APPLE9_VIR_CUBE, 2, xyz, 3, 0);
   auto sum_it = a9_alu2(&p, AGX_APPLE9_VIR_FADD, it0, it1, 0);
   auto sum_c0 = a9_alu2(&p, AGX_APPLE9_VIR_FADD, c0a + 1, c0b + 1, 0);

   /* Memory reads never CSE. */
   auto idx = imm(0);
   auto ld0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_DEVICE_LOAD, &idx, 1, 0);
   auto ld1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_DEVICE_LOAD, &idx, 1, 0);
   auto sum_ld = add(ld0, ld1);

   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_EXEC_MASK_PUSH, nullptr, 0, AGX_APPLE9_EXEC_MASK_SOURCE(0)));
   auto it_after = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ITER, nullptr, 0, 0);
   auto before_blk = add(x, imm(7));
   agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
   auto after_blk = add(x, imm(7));
   auto sum_cf = add(before_blk, after_blk);

   auto add_it_after = add(sum_ld, it_after);
   a9_test_set_output(&p, add(add(add(lo, hi), add(sum_it, sum_c0)),
                              add(add_it_after, sum_cf)));
   ASSERT_TRUE(opt());
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, lo), 1), u0);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, hi), 0), u0 + 1);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, hi), 1), s0 + 1);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum_it), 1), it0);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum_c0), 1), c0a + 1);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum_ld), 0), ld0);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum_ld), 1), ld1);
   EXPECT_NE(agx_apple9_vir_src(agx_apple9_definition(&p, sum_cf), 0),
             agx_apple9_vir_src(agx_apple9_definition(&p, sum_cf), 1));
   const auto *def_add_it_after = agx_apple9_definition(&p, add_it_after);
   ASSERT_NE(def_add_it_after, nullptr);
   EXPECT_EQ(agx_apple9_vir_src(def_add_it_after, 1), it_after);
   EXPECT_NE(agx_apple9_definition(&p, it_after), nullptr);
   EXPECT_NE(agx_apple9_definition(&p, it_after), agx_apple9_definition(&p, it0));
}

TEST_F(Apple9Optimization, HalfAndHiMaskGuards)
{
   /* 1. FP32 sign fold must not corrupt half source after UNPACK_HALF fold. */
   {
      auto raw = agx_apple9_vir_emit_entry_reg(&p, 0);
      auto other = agx_apple9_vir_emit_entry_reg(&p, 1);
      auto flipped = a9_alu2(&p, AGX_APPLE9_VIR_IXOR, raw, imm(0x80000000u), 0);
      auto unp = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UNPACK_HALF, &flipped, 1, 0);
      a9_test_set_output(&p, a9_alu2(&p, AGX_APPLE9_VIR_FADD, unp, other, 0));
      agx_apple9_uniform_constants c = {.base = 4, .count = 1, .values = {0x3f800000u}};
      ASSERT_TRUE(opt(&c));
      const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
      EXPECT_TRUE(I->srcs[0].half);
      EXPECT_FALSE(I->srcs[0].neg);
      EXPECT_EQ(agx_apple9_vir_src(I, 0), flipped);
   }

   /* 2. Constant uniform table must never inline a uniform into a half-selected slot. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto other = agx_apple9_vir_emit_entry_reg(&p, 0);
      auto packed = imm(0x3c003c00u);
      auto unp = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UNPACK_HALF, &packed, 1, 0);
      a9_test_set_output(&p, a9_alu2(&p, AGX_APPLE9_VIR_FADD, unp, other, 0));
      agx_apple9_uniform_constants c = {.base = 4, .count = 1, .values = {0x3c003c00u}};
      ASSERT_TRUE(opt(&c));
      const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
      for (unsigned s = 0; s < I->nr_srcs; ++s)
         EXPECT_FALSE(I->srcs[s].kind == A9_LOC_UNIFORM && I->srcs[s].half);
   }

   /* 3. fold_uniform_stores rejects integer ALU with half/hi modifiers. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto a = agx_apple9_vir_emit_entry_reg(&p, 0);
      auto b = agx_apple9_vir_emit_entry_reg(&p, 1);
      auto sum = add(a, b);
      auto *add_ins = agx_apple9_last_instr(&p);
      add_ins->srcs[0].half = 1;
      add_ins->srcs[0].hi = 1;
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_STORE_UNIFORM, &sum, 1, 4));
      auto *store = agx_apple9_last_instr(&p);
      ASSERT_TRUE(opt());
      EXPECT_EQ(store->u.uni.op, 0u);
      EXPECT_EQ(store->nr_srcs, 1u);
   }

   /* 4. Mixed FMA folds all 3 UNPACK_HALF high-half sources directly. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      uint32_t u[3];
      for (unsigned i = 0; i < 3; ++i) {
         uint32_t e = agx_apple9_vir_emit_entry_reg(&p, i);
         u[i] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UNPACK_HALF, &e, 1, 1);
      }
      auto out = a9_alu3(&p, AGX_APPLE9_VIR_FMA, u[0], u[1], u[2], 0);
      a9_test_set_output(&p, out);
      ASSERT_TRUE(opt());
      const auto *fma = agx_apple9_definition(&p, out);
      for (unsigned s = 0; s < 3; ++s)
         EXPECT_TRUE(fma->srcs[s].half && fma->srcs[s].hi);
   }

   /* 5. Cascaded USHR(x, 16) -> UNPACK_HALF(..., imm=0) -> FMA preserves .hi. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      uint32_t raw = agx_apple9_vir_emit_entry_reg(&p, 0);
      uint32_t b = agx_apple9_vir_emit_entry_reg(&p, 1);
      uint32_t c = agx_apple9_vir_emit_entry_reg(&p, 2);
      uint32_t hi16 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_USHR, &raw, 1, 16);
      uint32_t unp = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UNPACK_HALF, &hi16, 1, 0);
      auto out = a9_alu3(&p, AGX_APPLE9_VIR_FMA, unp, b, c, 0);
      a9_test_set_output(&p, out);
      ASSERT_TRUE(opt());
      const auto *fma = agx_apple9_definition(&p, out);
      ASSERT_NE(fma, nullptr);
      EXPECT_EQ(agx_apple9_vir_src(fma, 0), raw);
      EXPECT_TRUE(fma->srcs[0].half);
      EXPECT_TRUE(fma->srcs[0].hi);
   }
}

TEST_F(Apple9Optimization, MinifloatFmaCommuteAndCompareLiterals)
{
   /* 1. Single-pass prefers minifloat over constant-table uniform & commutes FMA. */
   {
      auto acc = agx_apple9_vir_emit_entry_reg(&p, 0);
      auto out = a9_alu3(&p, AGX_APPLE9_VIR_FMA, imm(0x3f800000u),
                         imm(0x40490fdbu), acc, 0);
      a9_test_set_output(&p, out);
      agx_apple9_uniform_constants c = {
         .base = 12, .count = 2, .values = {0x3f800000u, 0x40490fdbu}};
      ASSERT_TRUE(opt(&c));
      const auto *fma = agx_apple9_definition(&p, out);
      EXPECT_EQ(fma->srcs[0].kind, A9_LOC_UNIFORM);
      EXPECT_EQ(fma->srcs[0].value, 13u);
      EXPECT_EQ(fma->srcs[1].kind, A9_LOC_IMM);
      EXPECT_EQ(fma->srcs[1].value, 0x3f800000u);
      EXPECT_EQ(fma->srcs[2].kind, A9_LOC_SSA);
   }

   /* 2. Single-pass sign mask in constant table still folds IXOR -> FADD neg. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto x = agx_apple9_vir_emit_entry_reg(&p, 0);
      auto y = agx_apple9_vir_emit_entry_reg(&p, 1);
      auto nx = a9_alu2(&p, AGX_APPLE9_VIR_IXOR, x, imm(0x80000000u), 0);
      auto out = a9_alu2(&p, AGX_APPLE9_VIR_FADD, nx, y, 0);
      a9_test_set_output(&p, out);
      agx_apple9_uniform_constants c = {.base = 10, .count = 1, .values = {0x80000000u}};
      ASSERT_TRUE(opt(&c));
      const auto *I = agx_apple9_definition(&p, out);
      EXPECT_TRUE(I->srcs[0].neg);
      EXPECT_EQ(agx_apple9_vir_src(I, 0), x);
   }

   /* 3. FMUL_IMM selects only exact float immediates. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto a = agx_apple9_vir_emit_entry_reg(&p, 4);
      for (uint32_t v : {0u, 0x80000000u, 0x3fa00000u, 0xbfa00000u,
                         0x3f800001u, 0x7f800000u, 0x7fc00000u}) {
         auto r = a9_alu2(&p, AGX_APPLE9_VIR_FMUL, a, imm(v), 0);
         ASSERT_TRUE(opt());
         bool exact = (v & 0x7fffffffu) == 0 || (v & 0x7fffffffu) == 0x3fa00000u;
         EXPECT_EQ(agx_apple9_definition(&p, r)->op,
                   exact ? AGX_APPLE9_VIR_FMUL_IMM : AGX_APPLE9_VIR_FMUL);
      }
   }

   /* 4. FMAX commutes only non-zero literals into src1 (preserves signed-zero tie). */
   for (uint32_t lit : {0x00000000u, 0x80000000u, 0x3f800000u}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto in = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a0);
      a9_test_set_output(&p, a9_alu2(&p, AGX_APPLE9_VIR_FMAX, imm(lit), in, 0));
      ASSERT_TRUE(opt());
      const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
      EXPECT_EQ(I->srcs[1].kind, (lit & 0x7fffffffu) ? A9_LOC_IMM : A9_LOC_SSA);
   }

   /* 5. Compare literal keeps equality selects symmetric without commuting ordered. */
   for (uint32_t cond : {(uint32_t)(AGX_APPLE9_SELECT_ILT | AGX_APPLE9_SELECT_EQUALITY),
                         (uint32_t)(AGX_APPLE9_SELECT_FGT | AGX_APPLE9_SELECT_EQUALITY)}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto a = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a0);
      auto b = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a1);
      uint32_t ss[] = {imm(5), a, a, b};
      a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, ss, 4, cond));
      ASSERT_TRUE(opt());
      const auto *S = agx_apple9_definition(&p, a9_test_output(&p));
      EXPECT_EQ(S->immediate, cond);
      EXPECT_EQ(S->srcs[1].kind == A9_LOC_IMM, (cond & 0xff) == AGX_APPLE9_SELECT_ILT);
   }
}

TEST_F(Apple9Optimization, SelectXorAndUniformBindlessTexFolding)
{
   /* 1. SelectXor swaps complementary arms (preserving other uses) and ignores non-comp. */
   for (bool comp : {true, false}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto in = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a0);
      uint32_t ss[] = {in, uni(241), imm(comp ? 1u : 0u), imm(comp ? 0u : 3u)};
      auto orig = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, ss, 4,
                                      AGX_APPLE9_SELECT_ULT);
      auto inv = a9_alu2(&p, AGX_APPLE9_VIR_IXOR, orig, imm(1u), 0);
      a9_test_set_output(&p, comp ? add(orig, inv) : inv);
      ASSERT_TRUE(opt());
      const auto *R = agx_apple9_definition(&p, inv);
      EXPECT_EQ(R->op, comp ? AGX_APPLE9_VIR_SELECT : AGX_APPLE9_VIR_IXOR);
      if (comp) {
         EXPECT_EQ(R->srcs[1].kind, A9_LOC_UNIFORM);
         EXPECT_EQ(R->srcs[2].value, 0u);
         EXPECT_EQ(R->srcs[3].value, 1u);
      }
   }

   /* 2. Uniform bindless texture & sampler handles fold directly onto TEXTURE_SAMPLE. */
   agx_apple9_vir_finish(&p);
   agx_apple9_vir_init(&p);
   auto c = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a0);
   auto tu = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, nullptr, 0, 14);
   auto su = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, nullptr, 0, 15);
   uint32_t coords[2] = {c, c};
   auto tex = a9_tex_2d(&p, coords, true, 0, 0, 0);
   auto *sample = agx_apple9_last_instr(&p);
   sample->u.tex.texture_bindless = true;
   sample->u.tex.sampler_bindless = true;
   ASSERT_TRUE(agx_apple9_vir_push_src(sample, a9_ssa(tu)));
   ASSERT_TRUE(agx_apple9_vir_push_src(sample, a9_ssa(su)));
   a9_test_set_output(&p, tex);
   ASSERT_TRUE(opt());
   EXPECT_TRUE(sample->u.tex.texture_uniform_bindless);
   EXPECT_TRUE(sample->u.tex.sampler_uniform_bindless);
   EXPECT_EQ(sample->u.tex.texture_index, 14u);
   EXPECT_EQ(sample->u.tex.sampler_index, 15u);
   EXPECT_EQ(sample->nr_srcs, 2u);
}

TEST_F(Apple9Optimization, ZeroHi16FoldAndLo16Elimination)
{
   /* 1. Constant fold ZERO_HI16(IMM). */
   {
      auto c = imm(0x12345678u);
      auto z = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ZERO_HI16, &c, 1, 0);
      a9_test_set_output(&p, z);
      ASSERT_TRUE(opt());
      const auto *D = agx_apple9_definition(&p, z);
      ASSERT_EQ(D->op, AGX_APPLE9_VIR_IMM);
      EXPECT_EQ(D->immediate, 0x5678u);
   }

   /* 2. Drop ZERO_HI16 when consumers read only bits [15:0] (BF2_PART / ISHL 16 / INT_HALF IADD). */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto sr = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa4);
      auto z = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ZERO_HI16, &sr, 1, 0);
      auto other = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa5);
      auto bf = a9_alu2(&p, AGX_APPLE9_VIR_BF2_PART, z, other, AGX_APPLE9_BF2_ADD);
      auto sh = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ISHL, &z, 1, 16);
      auto sum = add(z, other);
      auto out = add(add(bf, sh), sum);
      a9_test_set_output(&p, out);
      ASSERT_TRUE(opt());
      EXPECT_EQ(agx_apple9_definition(&p, bf)->srcs[0].value, sr);
      EXPECT_FALSE(agx_apple9_definition(&p, bf)->srcs[0].half);
      EXPECT_EQ(agx_apple9_definition(&p, sh)->srcs[0].value, sr);
      EXPECT_EQ(agx_apple9_definition(&p, sum)->srcs[0].value, sr);
      EXPECT_TRUE(agx_apple9_definition(&p, sum)->srcs[0].half);
   }

   /* 3. Keep ZERO_HI16 when a full 32-bit consumer reads it. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto sr = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa4);
      auto z = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ZERO_HI16, &sr, 1, 0);
      auto other = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa5);
      auto xr = a9_alu2(&p, AGX_APPLE9_VIR_IXOR, z, other, 0);
      a9_test_set_output(&p, xr);
      ASSERT_TRUE(opt());
      EXPECT_EQ(agx_apple9_definition(&p, xr)->srcs[0].value, z);
   }

   /* 4. Drop ZERO_HI16 for native 16-bit consumers: PROP_HALF_OP, HMUL_MIXED
    *    slot 1, FSAT/SELECT/PRED_CMP(half_op), U16_2F16, SUBGROUP_REDUCE(16B),
    *    and scalar 16-bit stores. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto sr = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa4);
      auto z = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ZERO_HI16, &sr, 1, 0);
      auto other = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa5);
      auto ha = a9_alu2(&p, AGX_APPLE9_VIR_HADD, z, other, 0);
      auto hm = a9_alu2(&p, AGX_APPLE9_VIR_HMUL_MIXED, other, z, 0);
      auto fs = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSAT, &z, 1, 0);
      agx_apple9_last_instr(&p)->half_op = 1;
      uint32_t sel_s[4] = {z, other, imm(1), imm(0)};
      auto sel = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, sel_s, 4,
                                     AGX_APPLE9_SELECT_FGT);
      agx_apple9_last_instr(&p)->half_op = 1;
      uint32_t pc_s[2] = {z, other};
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_PREDICATE_COMPARE, pc_s, 2,
         AGX_APPLE9_PREDICATE_FGT));
      auto *pc_ins = agx_apple9_last_instr(&p);
      pc_ins->half_op = 1;
      auto cvt = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_U16_2F16, &z, 1, 0);
      auto red = agx_apple9_vir_emit(
         &p, AGX_APPLE9_VIR_SUBGROUP_REDUCE, &z, 1,
         AGX_APPLE9_SUBGROUP_REDUCE_IADD | AGX_APPLE9_SUBGROUP_REDUCE_16BIT);
      uint32_t st_s[2] = {z, other};
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_DEVICE_STORE, st_s, 2, 0));
      auto *st_ins = agx_apple9_last_instr(&p);
      st_ins->u.mem.bits = 16;
      st_ins->u.mem.components = 1;
      auto out = add(add(add(ha, hm), add(fs, sel)), add(cvt, red));
      a9_test_set_output(&p, out);
      ASSERT_TRUE(opt());
      EXPECT_EQ(agx_apple9_definition(&p, ha)->srcs[0].value, sr);
      EXPECT_EQ(agx_apple9_definition(&p, hm)->srcs[1].value, sr);
      EXPECT_EQ(agx_apple9_definition(&p, fs)->srcs[0].value, sr);
      EXPECT_EQ(agx_apple9_definition(&p, sel)->srcs[0].value, sr);
      EXPECT_EQ(pc_ins->srcs[0].value, sr);
      EXPECT_EQ(agx_apple9_definition(&p, cvt)->srcs[0].value, sr);
      EXPECT_EQ(agx_apple9_definition(&p, red)->srcs[0].value, sr);
      EXPECT_EQ(st_ins->srcs[0].value, sr);
   }

   /* 5. Negative guards: keep ZERO_HI16 for HMUL_MIXED slot 0 (FP32),
    *    SELECT(half_op) arm slot 2 (32-bit), and vec2 16-bit DEVICE_STORE. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto sr = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa4);
      auto z = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ZERO_HI16, &sr, 1, 0);
      auto other = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa5);
      if (mode == 0) {
         auto hm = a9_alu2(&p, AGX_APPLE9_VIR_HMUL_MIXED, z, other, 0);
         a9_test_set_output(&p, hm);
         ASSERT_TRUE(opt());
         EXPECT_EQ(agx_apple9_definition(&p, hm)->srcs[0].value, z);
      } else if (mode == 1) {
         uint32_t sel_s[4] = {other, other, z, other};
         auto sel = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, sel_s, 4,
                                        AGX_APPLE9_SELECT_FGT);
         agx_apple9_last_instr(&p)->half_op = 1;
         a9_test_set_output(&p, sel);
         ASSERT_TRUE(opt());
         EXPECT_EQ(agx_apple9_definition(&p, sel)->srcs[2].value, z);
      } else {
         uint32_t st_s[2] = {z, other};
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
            &p, AGX_APPLE9_VIR_DEVICE_STORE, st_s, 2, 0));
         auto *st_ins = agx_apple9_last_instr(&p);
         st_ins->u.mem.bits = 16;
         st_ins->u.mem.components = 2;
         ASSERT_TRUE(opt());
         EXPECT_EQ(st_ins->srcs[0].value, z);
      }
   }

   /* 6. Negative guards: keep ZERO_HI16 when a consumer reads the upper half
    *    (.hi) even on opcodes whose un-modified operand reads lo16. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto sr = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa4);
      auto z = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ZERO_HI16, &sr, 1, 0);
      auto other = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa5);
      if (mode == 0) {
         auto ha = a9_alu2(&p, AGX_APPLE9_VIR_HADD, z, other, 0);
         auto *ins = agx_apple9_last_instr(&p);
         ins->srcs[0].half = 1;
         ins->srcs[0].hi = 1;
         a9_test_set_output(&p, ha);
         ASSERT_TRUE(opt());
         EXPECT_EQ(agx_apple9_definition(&p, ha)->srcs[0].value, z);
      } else if (mode == 1) {
         auto hm = a9_alu2(&p, AGX_APPLE9_VIR_HMUL_MIXED, other, z, 0);
         auto *ins = agx_apple9_last_instr(&p);
         ins->srcs[1].half = 1;
         ins->srcs[1].hi = 1;
         a9_test_set_output(&p, hm);
         ASSERT_TRUE(opt());
         EXPECT_EQ(agx_apple9_definition(&p, hm)->srcs[1].value, z);
      } else {
         uint32_t sel_s[4] = {z, other, imm(1), imm(0)};
         auto sel = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, sel_s, 4,
                                        AGX_APPLE9_SELECT_FGT);
         auto *ins = agx_apple9_last_instr(&p);
         ins->half_op = 1;
         ins->srcs[0].half = 1;
         ins->srcs[0].hi = 1;
         a9_test_set_output(&p, sel);
         ASSERT_TRUE(opt());
         EXPECT_EQ(agx_apple9_definition(&p, sel)->srcs[0].value, z);
      }
   }
}

TEST(Apple9OccupancyPreamble, G16GOccupancyShelvesAndCliffBoundaries)
{
   auto occ = [](unsigned gprs) {
      return agx_occupancy_for_register_count(2u * gprs).max_threads;
   };

   /* Verify every G16G <45 GPR occupancy cliff and the flat 45..96 shelf. */
   EXPECT_EQ(occ(1), 2048u);
   EXPECT_EQ(occ(18), 2048u);
   EXPECT_EQ(occ(19), 1664u);
   EXPECT_EQ(occ(24), 1664u);
   EXPECT_EQ(occ(25), 1536u);
   EXPECT_EQ(occ(28), 1536u);
   EXPECT_EQ(occ(29), 1280u);
   EXPECT_EQ(occ(32), 1280u);
   EXPECT_EQ(occ(33), 1152u);
   EXPECT_EQ(occ(36), 1152u);
   EXPECT_EQ(occ(37), 960u);
   EXPECT_EQ(occ(40), 960u);
   EXPECT_EQ(occ(41), 896u);
   EXPECT_EQ(occ(44), 896u);
   EXPECT_EQ(occ(45), 832u);
   EXPECT_EQ(occ(52), 832u);
   EXPECT_EQ(occ(64), 832u);
   EXPECT_EQ(occ(96), 832u);
   EXPECT_EQ(occ(120), 832u);
}

TEST(Apple9OccupancyPreamble, LoopPreambleHoistAndSpillPriorityPreserved)
{
   glsl_type_singleton_init_or_ref();

   auto count_frcp = [](const uint8_t *code, unsigned size) {
      unsigned n = 0;
      for (unsigned i = 0; i + 10 <= size; i += 2) {
         if (code[i] == 0xafu && code[i + 1] == 0x00u &&
             (code[i + 2] & 0xf8u) == 0x50u)
            ++n;
      }
      return n;
   };

   /* 1. Loop-nested uniform SFU inside control flow stays hoisted to preamble:
    *    loop-weighted instruction cost keeps valuable loop hoisting intact. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "occ_loop_hoist");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_def *u = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), .align_mul = 8, .range = 8);
      nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_variable *acc = nir_local_variable_create(impl, glsl_float_type(), "acc");
      nir_variable *idx = nir_local_variable_create(impl, glsl_uint_type(), "i");
      nir_store_var(&b, acc, nir_imm_float(&b, 0.0f), 1);
      nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, idx);
         nir_break_if(&b, nir_uge(&b, i, id));
         nir_push_if(&b, nir_ine_imm(&b, i, 3));
         nir_def *inv = nir_frcp(&b, nir_fadd(&b, nir_channel(&b, u, 0),
                                              nir_channel(&b, u, 1)));
         nir_store_var(&b, acc, nir_fadd(&b, nir_load_var(&b, acc), inv), 1);
         nir_pop_if(&b, nullptr);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, nullptr);
      nir_store_ssbo(&b, nir_load_var(&b, acc), nir_imm_int(&b, 1),
                     nir_ishl_imm(&b, id, 2), .align_mul = 4);
      nir_lower_vars_to_ssa(b.shader);
      nir_validate_shader(b.shader, "occ_loop_hoist");

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");
      ASSERT_GT(part.info.apple9_preamble_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 18u);
      const auto *bin = static_cast<const uint8_t *>(part.binary);
      EXPECT_EQ(count_frcp(bin, part.info.main_size), 0u);
      EXPECT_GE(count_frcp(bin + part.info.apple9_preamble_offset,
                           part.info.apple9_preamble_size), 1u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. High-pressure flat-shelf (>45 GPR) and spilling (>96 GPR) compute
    *    shaders still compile cleanly with preambles and zero regressions. */
   for (unsigned live_n : {54u, 102u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "occ_high_pressure");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *u = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), .align_mul = 8, .range = 8);
      std::vector<nir_def *> vals;
      vals.reserve(live_n);
      for (unsigned i = 0; i < live_n; ++i) {
         nir_def *off = nir_ishl_imm(&b, nir_iadd_imm(&b, id, i * 17u), 2);
         vals.push_back(nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), off,
                                      .align_mul = 4));
      }
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *sum = nir_imm_int(&b, 0);
      nir_push_if(&b, nir_ine_imm(&b, id, 0xffffffffu));
      nir_def *u_sum = nir_iadd(&b, nir_channel(&b, u, 0),
                                nir_channel(&b, u, 1));
      nir_def *inner = u_sum;
      for (unsigned i = 0; i < live_n; ++i)
         inner = nir_iadd(&b, inner, vals[i]);
      nir_store_ssbo(&b, inner, nir_imm_int(&b, 1), nir_ishl_imm(&b, id, 2),
                     .align_mul = 4);
      nir_pop_if(&b, nullptr);
      (void)sum;
      nir_validate_shader(b.shader, "occ_high_pressure");

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << "live_n=" << live_n << ": " << (reason ?: "");
      EXPECT_GT(part.info.apple9_preamble_size, 0u);
      if (live_n <= 60u) {
         EXPECT_EQ(part.info.scratch_size, 0u);
         EXPECT_GE(part.info.nr_gprs, 45u);
      } else {
         EXPECT_GT(part.info.scratch_size, 0u);
      }
      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

TEST(Apple9OccupancyPreamble, PreambleOccupancyCliffAvoidsColdEviction)
{
   glsl_type_singleton_init_or_ref();

   /* 60 long-span vec4 entry UBOs + 1 short-span vec4 victim UBO occupy 244 of
    * the 248 compute preamble uniform words. A cold branch after live[] retires
    * holds 4 speculatable scalar UBO+SFU chains whose high cost/word evicts
    * victim into 4 main GPRs across live[0..12] when hoisted, crossing the
    * 18-GPR cliff (2048 -> 1664 thr/core) for modest cold-branch ALU savings.
    * Occupancy-aware preamble retry must select the unhoisted preamble and
    * stay <= 18 GPRs (2048 thr/core). */
   for (unsigned live_k : {13u, 14u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "occ_preamble_budget_cliff");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *idf = nir_u2f32(&b, id);

      std::vector<nir_def *> entry_u;
      entry_u.reserve(60);
      for (unsigned i = 0; i < 60; ++i) {
         entry_u.push_back(nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                        nir_imm_int(&b, i * 16u),
                                        .align_mul = 16, .range = 16));
      }
      nir_def *acc = idf;
      for (unsigned i = 0; i < 60; ++i) {
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *el = nir_channel(&b, entry_u[i], c);
            acc = nir_fmax(&b, nir_ffma(&b, acc, el, idf), el);
         }
      }
      nir_def *victim = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                     nir_imm_int(&b, 60u * 16u),
                                     .align_mul = 16, .range = 16);
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *el = nir_channel(&b, victim, c);
         acc = nir_fmax(&b, nir_ffma(&b, acc, el, idf), el);
      }
      std::vector<nir_def *> live;
      live.reserve(live_k);
      for (unsigned k = 0; k < live_k; ++k) {
         nir_def *off = nir_ishl_imm(&b, nir_iadd_imm(&b, id, k * 7u), 2);
         live.push_back(nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1), off,
                                      .align_mul = 4));
      }
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *el = nir_channel(&b, victim, c);
         acc = nir_fmax(&b, nir_ffma(&b, acc, el, idf), el);
      }
      nir_def *ia = nir_f2u32(&b, acc);
      for (unsigned k = 0; k < live_k; ++k)
         ia = nir_iadd(&b, ia, live[k]);
      nir_store_ssbo(&b, ia, nir_imm_int(&b, 2), nir_ishl_imm(&b, id, 2),
                     .align_mul = 4);

      nir_push_if(&b, nir_ieq_imm(&b, id, 0x7fffffffu));
      {
         nir_def *cold = nir_imm_float(&b, 0.0f);
         for (unsigned j = 0; j < 4; ++j) {
            nir_def *cu = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                       nir_imm_int(&b, (64u * 16u) + j * 16u),
                                       .access = ACCESS_CAN_SPECULATE,
                                       .align_mul = 4, .range = 4);
            nir_def *s = cu;
            for (unsigned r = 0; r < 3; ++r)
               s = nir_flog2(&b, nir_fexp2(&b, nir_frcp(&b, nir_frsq(&b, s))));
            cold = nir_fmax(&b, nir_ffma(&b, cold, s, idf), s);
         }
         nir_store_ssbo(&b, cold, nir_imm_int(&b, 2), nir_imm_int(&b, 4),
                        .align_mul = 4);
      }
      nir_pop_if(&b, nullptr);

      nir_def *tail = nir_u2f32(&b, ia);
      for (unsigned i = 0; i < 60; ++i)
         tail = nir_fadd(&b, tail, nir_channel(&b, entry_u[i], 0));
      nir_store_ssbo(&b, tail, nir_imm_int(&b, 2), nir_imm_int(&b, 8),
                     .align_mul = 4);
      nir_validate_shader(b.shader, "occ_preamble_budget_cliff");

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << "live_k=" << live_k << ": " << (reason ?: "");
      EXPECT_GT(part.info.apple9_preamble_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 18u) << "live_k=" << live_k;
      EXPECT_EQ(agx_occupancy_for_register_count(2u * part.info.nr_gprs).max_threads,
                2048u)
         << "live_k=" << live_k;
      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

TEST(Apple9OccupancyPreamble, DagBodySampleHoistCliffAvoids832Floor)
{
   glsl_type_singleton_init_or_ref();

   /* Anchors hold register pressure right below the G16G <45 GPR occupancy
    * cliff (44 -> 45 GPRs: 896 -> 832 thr/core). Inside the conditional block,
    * four store-separated waves issue reorderable read-only SSBO loads padded
    * with independent ALU. Aggressive NIR load hoisting crosses the stores and
    * spikes GPRs onto the 832-thread floor without reducing immediate stalls.
    * apple9_compile_dag_body() must detect the cliff crossing and adopt the
    * higher-occupancy unhoisted schedule. */
   for (unsigned anchor_count : {37u, 38u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "occ_hoist_cliff");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      std::vector<nir_def *> anchors;
      anchors.reserve(anchor_count);
      for (unsigned i = 0; i < anchor_count; ++i) {
         nir_def *off = nir_ishl_imm(&b, nir_iadd_imm(&b, id, i * 7u), 2);
         anchors.push_back(nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), off,
                                         .align_mul = 4));
      }
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_push_if(&b, nir_ine_imm(&b, id, 0xffffffffu));
      {
         nir_def *acc = nir_imm_int(&b, 0);
         for (unsigned w = 0; w < 4; ++w) {
            nir_def *dyn = nir_ixor(&b, nir_imul_imm(&b, id, 3u + 2u * w),
                                    nir_imm_int(&b, 0x12345u + w * 97u));
            nir_def *off = nir_ishl_imm(&b, dyn, 2);
            nir_def *v = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), off,
                                       .access = (gl_access_qualifier)(
                                          ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE),
                                       .align_mul = 4);
            nir_def *pad = nir_ixor(&b, dyn, nir_imm_int(&b, 0x5555u + w));
            for (unsigned k = 0; k < 4; ++k)
               pad = nir_ixor(&b, nir_iadd(&b, pad, id), nir_ishr_imm(&b, pad, 3));
            acc = nir_iadd(&b, acc, nir_iadd(&b, v, pad));
            nir_store_ssbo(&b, acc, nir_imm_int(&b, 1),
                           nir_ishl_imm(&b, nir_iadd_imm(&b, id, w * 31u), 2),
                           .align_mul = 4);
         }
      }
      nir_pop_if(&b, nullptr);
      nir_def *out_acc = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < anchor_count; ++i)
         out_acc = nir_iadd(&b, out_acc, anchors[i]);
      nir_store_ssbo(&b, out_acc, nir_imm_int(&b, 1), nir_ishl_imm(&b, id, 2),
                     .align_mul = 4);
      nir_validate_shader(b.shader, "occ_hoist_cliff");

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << "anchors=" << anchor_count << ": " << (reason ?: "");
      nir_validate_shader(b.shader, "post_occ_hoist_cliff");
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 44u) << "anchors=" << anchor_count;
      EXPECT_GE(agx_occupancy_for_register_count(2u * part.info.nr_gprs).max_threads,
                896u)
         << "anchors=" << anchor_count;
      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

TEST_F(Apple9Optimization, FoldHalfSourcesDropsIandMaskBeforeIshl16)
{
   /* IAND(x, 0xffff) feeding only ISHL 16 is redundant because bits [31:16]
    * are shifted out; fold_half_sources must drop the mask. */
   {
      auto sr = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa4);
      auto mask = imm(0xffffu);
      auto masked = a9_alu2(&p, AGX_APPLE9_VIR_IAND, sr, mask, 0);
      auto shifted = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ISHL, &masked, 1, 16);
      a9_test_set_output(&p, shifted);
      ASSERT_TRUE(opt());
      const auto *shl = agx_apple9_definition(&p, shifted);
      ASSERT_NE(shl, nullptr);
      EXPECT_EQ(shl->srcs[0].value, sr);
      EXPECT_FALSE(shl->srcs[0].half);
   }

   /* Keep IAND(x, 0xffff) when a consumer reads full 32-bit bits [31:16]. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto sr0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa4);
      auto sr1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa5);
      auto mask = imm(0xffffu);
      auto masked = a9_alu2(&p, AGX_APPLE9_VIR_IAND, sr0, mask, 0);
      auto combined = a9_alu2(&p, AGX_APPLE9_VIR_IOR, masked, sr1, 0);
      a9_test_set_output(&p, combined);
      ASSERT_TRUE(opt());
      const auto *ior = agx_apple9_definition(&p, combined);
      ASSERT_NE(ior, nullptr);
      EXPECT_EQ(ior->srcs[0].value, masked);
   }
}

static unsigned
count_nir_intrinsics(const nir_shader *nir, nir_intrinsic_op op,
                     unsigned bit_size_filter = 0)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != op)
               continue;
            if (bit_size_filter && intr->def.bit_size != bit_size_filter)
               continue;
            n++;
         }
      }
   }
   return n;
}

TEST(Apple9SharedDedup, ScalarSharedLoadsDeduplicateAcrossCmatMuladd)
{
   glsl_type_singleton_init_or_ref();

   /* 1. Four cmat_muladd_agx instructions reuse the same two scalar 16-bit
    *    shared loads (matching column-major B reuse) and one scalar 32-bit
    *    shared load. apple9_prepare_dag must deduplicate the identical scalar
    *    loads (8 -> 2 16-bit, 4 -> 1 32-bit) and CSE the redundant packing. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "shared_dedup_cmat");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 512;
      b.shader->info.cs.has_cooperative_matrix = true;

      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *off_lo = nir_imul_imm(&b, lane, 2);
      nir_def *off_hi = nir_iadd_imm(&b, off_lo, 64);
      nir_def *off_a_shared = nir_imul_imm(&b, lane, 4);

      nir_def *acc = nir_imm_int(&b, 0);
      uint32_t mma_flags = agx_apple9_mma_flags(AGX_APPLE9_MMA_F16,
                                                AGX_APPLE9_MMA_F16,
                                                AGX_APPLE9_MMA_F16,
                                                AGX_APPLE9_MMA_F16, true);
      for (unsigned m = 0; m < 4; ++m) {
         nir_def *a = nir_load_shared(&b, 1, 32, off_a_shared, .base = 256,
                                      .align_mul = 4);
         nir_def *b0 = nir_load_shared(&b, 1, 16, off_lo, .base = 0,
                                       .align_mul = 2);
         nir_def *b1 = nir_load_shared(&b, 1, 16, off_hi, .base = 0,
                                       .align_mul = 2);
         nir_def *b_packed = nir_pack_32_2x16_split(&b, b0, b1);
         acc = nir_cmat_muladd_agx(&b, 1, a, b_packed, acc, .flags = mma_flags);
      }
      nir_store_ssbo(&b, acc, nir_imm_int(&b, 0), nir_ishl_imm(&b, lane, 2),
                     .align_mul = 4);

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");
      EXPECT_EQ(count_nir_intrinsics(b.shader, nir_intrinsic_cmat_muladd_agx), 4u);
      EXPECT_EQ(count_nir_intrinsics(b.shader, nir_intrinsic_load_shared, 16), 2u);
      EXPECT_EQ(count_nir_intrinsics(b.shader, nir_intrinsic_load_shared, 32), 1u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. Memory safety: aliasing store_shared, workgroup barrier, and volatile
    *    access must each prevent deduplication of identical scalar loads. */
   for (unsigned guard = 0; guard < 3; ++guard) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options,
         guard == 0 ? "shared_guard_store" :
         guard == 1 ? "shared_guard_barrier" : "shared_guard_volatile");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 256;

      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *off = nir_imul_imm(&b, lane, 2);
      gl_access_qualifier acc =
         guard == 2 ? ACCESS_VOLATILE : (gl_access_qualifier)0;
      nir_def *v0 = nir_load_shared(&b, 1, 16, off, .base = 0,
                                    .access = acc, .align_mul = 2);
      if (guard == 0) {
         nir_def *dyn_off = nir_iand_imm(&b, nir_ixor(&b, lane, nir_imm_int(&b, 1)), 31);
         nir_store_shared(&b, v0, nir_imul_imm(&b, dyn_off, 2), .base = 0,
                          .align_mul = 2);
      } else if (guard == 1) {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      }
      nir_def *v1 = nir_load_shared(&b, 1, 16, off, .base = 0,
                                    .access = acc, .align_mul = 2);
      nir_def *sum = nir_iadd(&b, nir_u2u32(&b, v0), nir_u2u32(&b, v1));
      nir_store_ssbo(&b, sum, nir_imm_int(&b, 0), nir_ishl_imm(&b, lane, 2),
                     .align_mul = 4);

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << "guard=" << guard << ": " << (reason ?: "");
      EXPECT_EQ(count_nir_intrinsics(b.shader, nir_intrinsic_load_shared, 16), 2u)
         << "guard=" << guard;
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 3. Subgroup safety: cmat_muladd_agx must NOT carry CAN_REORDER and must
    *    never be hoisted, sunk, or collapsed across divergent control flow. */
   {
      EXPECT_EQ(nir_intrinsic_infos[nir_intrinsic_cmat_muladd_agx].flags &
                   NIR_INTRINSIC_CAN_REORDER,
                0u);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cmat_divergent_cf");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 256;
      b.shader->info.cs.has_cooperative_matrix = true;

      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *off = nir_imul_imm(&b, lane, 4);
      nir_def *a = nir_load_shared(&b, 1, 32, off, .base = 0, .align_mul = 4);
      nir_def *b_mat = nir_load_shared(&b, 1, 32, off, .base = 128, .align_mul = 4);
      nir_def *c = nir_imm_int(&b, 0);
      uint32_t mma_flags = agx_apple9_mma_flags(AGX_APPLE9_MMA_F16,
                                                AGX_APPLE9_MMA_F16,
                                                AGX_APPLE9_MMA_F16,
                                                AGX_APPLE9_MMA_F16, true);
      nir_def *res_then = nullptr;
      nir_def *res_else = nullptr;
      nir_push_if(&b, nir_ult_imm(&b, lane, 16));
      {
         res_then = nir_cmat_muladd_agx(&b, 1, a, b_mat, c, .flags = mma_flags);
      }
      nir_push_else(&b, nullptr);
      {
         res_else = nir_cmat_muladd_agx(&b, 1, a, b_mat, c, .flags = mma_flags);
      }
      nir_pop_if(&b, nullptr);
      nir_def *merged = nir_if_phi(&b, res_then, res_else);
      nir_store_ssbo(&b, merged, nir_imm_int(&b, 0), off, .align_mul = 4);

      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");
      /* Both cmat_muladd_agx must remain inside their separate branches. */
      EXPECT_EQ(count_nir_intrinsics(b.shader, nir_intrinsic_cmat_muladd_agx), 2u);
      unsigned cmat_in_if = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            bool inside_if = false;
            for (nir_cf_node *cf = block->cf_node.parent; cf; cf = cf->parent) {
               if (cf->type == nir_cf_node_if) {
                  inside_if = true;
                  break;
               }
            }
            if (!inside_if)
               continue;
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_cmat_muladd_agx)
                  cmat_in_if++;
            }
         }
      }
      EXPECT_EQ(cmat_in_if, 2u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

TEST(Apple9Opt, HalfRegisterPackUnpackSplitEndToEnd)
{
   glsl_type_singleton_init_or_ref();

   /* 1. VIR opt pass: USHR(x, 16) feeding native 16-bit consumers (HADD,
    *    PACK_2X16, SELECT.half) must fold directly into .hi=1 so USHR dies. */
   {
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t gid = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa0);
      agx_apple9_device_load_contract dlc = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
      };
      uint32_t w0 = a9_emit_device_load(&p, 0, gid, 1, 32, &dlc);
      uint32_t w1 = a9_emit_device_load(&p, 1, gid, 1, 32, &dlc);
      ASSERT_NE(w0, AGX_APPLE9_VREG_INVALID);
      ASSERT_NE(w1, AGX_APPLE9_VREG_INVALID);
      uint32_t hi0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_USHR, &w0, 1, 16);
      uint32_t hi1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_USHR, &w1, 1, 16);
      uint32_t s_add[2] = {hi0, hi1};
      uint32_t sum_hi = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s_add, 2, 0);
      uint32_t s_lo[2] = {w0, w1};
      uint32_t sum_lo = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HMUL, s_lo, 2, 0);
      uint32_t s_pack[2] = {sum_lo, sum_hi};
      uint32_t packed = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_PACK_2X16, s_pack, 2, 0);
      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 2, gid, &packed, 1, 32));
      a9_test_cfg_init(&p, {b0});

      ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, nullptr));
      ASSERT_TRUE(apple9_ra_dce(&p));

      unsigned ushr_cnt = 0, hi_src_cnt = 0;
      agx_apple9_foreach_instr_global(&p, _blk, ins) {
         if (ins->op == AGX_APPLE9_VIR_USHR)
            ushr_cnt++;
         if (ins->op == AGX_APPLE9_VIR_HADD) {
            EXPECT_TRUE(ins->srcs[0].hi);
            EXPECT_TRUE(ins->srcs[1].hi);
            hi_src_cnt += 2;
         }
      }
      EXPECT_EQ(ushr_cnt, 0u);
      EXPECT_EQ(hi_src_cnt, 2u);

      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");
      agx_apple9_foreach_instr_global(&p, _blk, ins) {
         agx_apple9_packed_instruction packed_ins;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(ins, &packed_ins, &reason))
            << (reason ?: "");
      }
      agx_apple9_vir_finish(&p);
   }

   /* 2. End-to-end NIR compute shader: unpack_32_2x16_split_{x,y} -> FP16 ALU
    *    + 16-bit bcsel -> pack_32_2x16_split compiles, validates, and packs
    *    compactly without USHR/ISHL/EXTR repack overhead. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "half_pack_unpack_split");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *off = nir_ishl_imm(&b, gid, 2);
      nir_def *w0 = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), off, .align_mul = 4);
      nir_def *w1 = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1), off, .align_mul = 4);

      nir_def *a0 = nir_unpack_32_2x16_split_x(&b, w0);
      nir_def *a1 = nir_unpack_32_2x16_split_y(&b, w0);
      nir_def *b0 = nir_unpack_32_2x16_split_x(&b, w1);
      nir_def *b1 = nir_unpack_32_2x16_split_y(&b, w1);

      nir_def *sum_lo = nir_fadd(&b, a0, b0);
      nir_def *sum_hi = nir_fmul(&b, a1, b1);
      nir_def *sel_hi = nir_bcsel(&b, nir_flt(&b, a0, b0), sum_hi, sum_lo);
      nir_def *packed = nir_pack_32_2x16_split(&b, sum_lo, sel_hi);

      nir_store_ssbo(&b, packed, nir_imm_int(&b, 2), off, .align_mul = 4);

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 8u); /* 8-GPR hardware allocation quantum */
      /* Compact binary: no USHR (12B) + no EXTR/ISHL/IOR (34B) repack! */
      EXPECT_LE(part.info.main_size, 112u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 3. FP16-heavy compute shader with 24 simultaneously live FP16 accumulators
    *    packs 2-per-GPR (well under 24 GPRs, zero spills). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "fp16_many_accum");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *off = nir_ishl_imm(&b, gid, 2);
      nir_def *w = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), off, .align_mul = 4);
      nir_def *x = nir_unpack_32_2x16_split_x(&b, w);
      nir_def *y = nir_unpack_32_2x16_split_y(&b, w);

      constexpr unsigned kAcc = 24;
      nir_def *acc[kAcc];
      for (unsigned i = 0; i < kAcc; ++i) {
         nir_def *c = nir_imm_float16(&b, 1.0f + 0.0625f * i);
         acc[i] = nir_ffma(&b, x, c, y);
      }
      for (unsigned i = 0; i < kAcc; ++i)
         acc[i] = nir_ffma(&b, acc[i], y, acc[(i + 1) % kAcc]);

      nir_def *sum = acc[0];
      for (unsigned i = 1; i < kAcc; ++i)
         sum = nir_fadd(&b, sum, acc[i]);
      nir_def *out = nir_pack_32_2x16_split(&b, sum, acc[kAcc - 1]);
      nir_store_ssbo(&b, out, nir_imm_int(&b, 1), off, .align_mul = 4);

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 20u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

TEST(Apple9Pack2x16, Pack32_2x16SplitLowersToSingleUnsignedHalfImad)
{
   glsl_type_singleton_init_or_ref();

   /* 1. Two dynamic 16-bit shared loads packed via pack_32_2x16_split must
    *    stay as pack_32_2x16_split through NIR prep and lower to a single
    *    IMAD(hi.h, 0x10000, lo.h) rather than IAND + ISHL + IOR. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "pack_2x16_imad");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 512;

      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *off_lo = nir_imul_imm(&b, lane, 2);
      nir_def *off_hi = nir_iadd_imm(&b, off_lo, 64);
      nir_def *lo0 = nir_load_shared(&b, 1, 16, off_lo, .base = 0, .align_mul = 2);
      nir_def *hi0 = nir_load_shared(&b, 1, 16, off_hi, .base = 0, .align_mul = 2);
      nir_def *lo1 = nir_load_shared(&b, 1, 16, off_lo, .base = 128, .align_mul = 2);
      nir_def *hi1 = nir_load_shared(&b, 1, 16, off_hi, .base = 128, .align_mul = 2);
      nir_def *p0 = nir_pack_32_2x16_split(&b, lo0, hi0);
      nir_def *p1 = nir_pack_32_2x16_split(&b, lo1, hi1);
      nir_def *out_off = nir_ishl_imm(&b, lane, 2);
      nir_store_ssbo(&b, p0, nir_imm_int(&b, 0), out_off, .align_mul = 4);
      nir_store_ssbo(&b, p1, nir_imm_int(&b, 0), nir_iadd_imm(&b, out_off, 128),
                     .align_mul = 4);

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");

      unsigned packs = 0, iors = 0, iands = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_op op = nir_instr_as_alu(instr)->op;
               if (op == nir_op_pack_32_2x16_split) packs++;
               if (op == nir_op_ior) iors++;
               if (op == nir_op_iand) iands++;
            }
         }
      }
      EXPECT_EQ(packs, 2u);
      EXPECT_EQ(iors, 0u);
      EXPECT_EQ(iands, 0u);
      EXPECT_GT(part.info.binary_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. Packing IMAD(hi.half, u_0x10000, lo.half) clears src0/src2 width bits
    *    (bits 70 & 72 = 0 for 16-bit) and keeps sext bit 82 = 0 (unsigned
    *    zero-extension, preserving bit-15-set values like FP16 -1.0 = 0xBC00). */
   {
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_IMAD;
      ins.dst = a9_dst_gpr(0, 1);
      ins.nr_srcs = 3;
      ins.srcs[0] = a9_gpr(2);
      ins.srcs[0].half = 1u;
      ins.srcs[1] = a9_uni(4);
      ins.srcs[2] = a9_gpr(1);
      ins.srcs[2].half = 1u;
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 12u);
      EXPECT_EQ(packed.bytes[0], 0x9fu);
      EXPECT_EQ(packed.bytes[1], 0x00u);
      /* Bit 70 (b8[6]) = src0 width (0 = 16-bit), bit 71 (b8[7]) = src1 width (1 = 32-bit). */
      EXPECT_EQ((packed.bytes[8] >> 6) & 1u, 0u);
      EXPECT_EQ((packed.bytes[8] >> 7) & 1u, 1u);
      /* Bit 72 (b9[0]) = src2 width (0 = 16-bit). */
      EXPECT_EQ(packed.bytes[9] & 1u, 0u);
      /* Bit 82 (b10[2]) = src0 sext (0 = unsigned zero-extend). */
      EXPECT_EQ((packed.bytes[10] >> 2) & 1u, 0u);
   }

   /* 3. VIR optimization preserves bit-15-set constant (0xBC00 = FP16 -1.0)
    *    in IMAD half source without mis-inlining as an 8-bit immediate. */
   {
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      auto *blk = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, blk);
      uint32_t hi = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa4);
      uint32_t scale = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, 0x10000u);
      uint32_t neg_one_f16 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, 0xbc00u);
      uint32_t srcs[3] = {hi, scale, neg_one_f16};
      uint32_t packed_v = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMAD, srcs, 3, 0);
      auto *imad = agx_apple9_block_last_instr(blk);
      imad->srcs[0].half = 1u;
      imad->srcs[2].half = 1u;
      a9_test_set_output(&p, packed_v);
      agx_apple9_uniform_constants c = {.base = 4, .count = 1, .values = {0x10000u}};
      ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, &c));
      const auto *opt_imad = agx_apple9_definition(&p, packed_v);
      ASSERT_NE(opt_imad, nullptr);
      EXPECT_EQ(opt_imad->op, AGX_APPLE9_VIR_IMAD);
      EXPECT_TRUE(opt_imad->srcs[0].half);
      EXPECT_EQ(opt_imad->srcs[1].kind, A9_LOC_UNIFORM);
      EXPECT_EQ(opt_imad->srcs[1].value, 4u);
      EXPECT_EQ(opt_imad->srcs[2].kind, A9_LOC_SSA);
      EXPECT_TRUE(opt_imad->srcs[2].half);
      agx_apple9_vir_finish(&p);
   }

   glsl_type_singleton_decref();
}

TEST(Apple9ComputeResidency, CoherentSpinLoopWithBarrierReservesMaxShared)
{
   glsl_type_singleton_init_or_ref();

   auto compile_case = [](bool with_coherent_loop,
                          agx_apple9_compute_profile *out_profile,
                          agx_shader_part *out_part) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options,
         with_coherent_loop ? "spin_loop" : "no_spin_loop");
      b.shader->info.workgroup_size[0] = 512;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 8192;

      nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      /* Pin enough live values across the barrier to exceed the 24-GPR
       * residency tier, matching persistent multi-workgroup BVH kernels. */
      std::vector<nir_def *> anchors;
      for (unsigned i = 0; i < 28; ++i) {
         nir_def *off = nir_ishl_imm(&b, nir_iadd_imm(&b, id, i * 11u), 2);
         anchors.push_back(nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), off,
                                         .align_mul = 4));
      }

      if (with_coherent_loop) {
         nir_variable *acc_var =
            nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
         nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);
         nir_push_loop(&b);
         {
            nir_def *v = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                       nir_imm_int(&b, 0),
                                       .access = (gl_access_qualifier)ACCESS_COHERENT,
                                       .align_mul = 4);
            nir_store_var(&b, acc_var,
                          nir_iadd(&b, nir_load_var(&b, acc_var), v), 1);
            nir_push_if(&b, nir_uge_imm(&b, v, 32));
            {
               nir_jump(&b, nir_jump_break);
            }
            nir_pop_if(&b, nullptr);
         }
         nir_pop_loop(&b, nullptr);
         anchors[0] = nir_iadd(&b, anchors[0], nir_load_var(&b, acc_var));
      }

      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      nir_def *sum = nir_imm_int(&b, 0);
      for (nir_def *a : anchors)
         sum = nir_iadd(&b, sum, a);
      nir_store_ssbo(&b, sum, nir_imm_int(&b, 1), nir_ishl_imm(&b, id, 2),
                     .align_mul = 4);

      nir_lower_vars_to_ssa(b.shader);
      nir_opt_constant_folding(b.shader);
      nir_validate_shader(b.shader, "residency_cap");

      const char *reason = nullptr;
      bool ok = agx_compile_apple9_tiny(b.shader, out_part, out_profile, &reason);
      EXPECT_TRUE(ok) << (reason ?: "");
      ralloc_free(b.shader);
   };

   agx_apple9_compute_profile spin_prof = {}, plain_prof = {};
   agx_shader_part spin_part = {}, plain_part = {};
   compile_case(true, &spin_prof, &spin_part);
   compile_case(false, &plain_prof, &plain_part);

   EXPECT_GT(spin_part.info.nr_gprs, 24u);
   EXPECT_EQ(spin_prof.required_threadgroup_memory_bytes,
             (uint32_t)AGX_APPLE9_MAX_SHARED_BYTES);
   EXPECT_EQ(plain_prof.required_threadgroup_memory_bytes, 8192u);

   free(spin_part.binary);
   free(plain_part.binary);
   glsl_type_singleton_decref();
}

TEST(Apple9Opt, UnalignedU16VecGlobalLoadStoreAndAffineSharedBaseFold)
{
   glsl_type_singleton_init_or_ref();

   /* 1. 2-byte-aligned 16-bit vec4/vec2 global loads & stores must stay
    *    vectorized (not scalarized to 16-bit ops) and compile cleanly. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "u16_unaligned_bda");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *in_ptr = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                     nir_imm_int(&b, 0), .align_mul = 8,
                                     .range = 64);
      nir_def *out_ptr = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                      nir_imm_int(&b, 8), .align_mul = 8,
                                      .range = 64);
      nir_def *off = nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, gid, 12), 2));
      nir_def *v4 = nir_load_global(&b, 4, 16, nir_iadd(&b, in_ptr, off),
                                    .align_mul = 2, .align_offset = 0);
      nir_def *v2 = nir_load_global(&b, 2, 16,
                                    nir_iadd(&b, in_ptr, nir_iadd_imm(&b, off, 8)),
                                    .align_mul = 2, .align_offset = 0);
      nir_store_global(&b, v4, nir_iadd(&b, out_ptr, off),
                       .write_mask = 0xf, .align_mul = 2, .align_offset = 0);
      nir_store_global(&b, v2, nir_iadd(&b, out_ptr, nir_iadd_imm(&b, off, 8)),
                       .write_mask = 0x3, .align_mul = 2, .align_offset = 0);

      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");

      unsigned gload_vec4 = 0, gload_vec2 = 0, gload_scalar16 = 0;
      unsigned gstore_vec4 = 0, gstore_vec2 = 0, gstore_scalar16 = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if ((intr->intrinsic == nir_intrinsic_load_global ||
                    intr->intrinsic == nir_intrinsic_load_global_2x32) &&
                   intr->def.bit_size == 16) {
                  gload_vec4 += (intr->def.num_components == 4);
                  gload_vec2 += (intr->def.num_components == 2);
                  gload_scalar16 += (intr->def.num_components == 1);
               } else if ((intr->intrinsic == nir_intrinsic_store_global ||
                           intr->intrinsic == nir_intrinsic_store_global_2x32) &&
                          intr->src[0].ssa->bit_size == 16) {
                  gstore_vec4 += (intr->src[0].ssa->num_components == 4);
                  gstore_vec2 += (intr->src[0].ssa->num_components == 2);
                  gstore_scalar16 += (intr->src[0].ssa->num_components == 1);
               }
            }
         }
      }
      EXPECT_EQ(gload_vec4, 1u);
      EXPECT_EQ(gload_vec2, 1u);
      EXPECT_EQ(gload_scalar16, 0u);
      EXPECT_EQ(gstore_vec4, 1u);
      EXPECT_EQ(gstore_vec2, 1u);
      EXPECT_EQ(gstore_scalar16, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. Affine constant byte offsets in shared memory (including bases >= 8192
    *    requiring an 8 KiB chunk split in apple9_shared_address) fold into
    *    nir_intrinsic_base and pack cleanly. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "shared_affine_fold");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 16384;
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *row = nir_ushr_imm(&b, lid, 2);
      nir_def *col = nir_iand_imm(&b, lid, 3);
      /* ((row + 3) * 40 + col * 2) * 2 + 10240 -> const offset = 3*80 + 10240 = 10480. */
      nir_def *elem = nir_iadd(&b, nir_imul_imm(&b, nir_iadd_imm(&b, row, 3), 40),
                               nir_ishl_imm(&b, col, 1));
      nir_def *addr = nir_iadd_imm(&b, nir_ishl_imm(&b, elem, 1), 10240);
      nir_store_shared(&b, lid, addr, .base = 0, .write_mask = 1,
                       .align_mul = 4, .align_offset = 0);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *val = nir_load_shared(&b, 1, 32, addr, .base = 0,
                                     .align_mul = 4, .align_offset = 0);
      nir_store_ssbo(&b, val, nir_imm_int(&b, 0), nir_ishl_imm(&b, lid, 2),
                     .align_mul = 4);

      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");

      unsigned folded_loads = 0, folded_stores = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_shared &&
                   nir_intrinsic_base(intr) == 10480u)
                  folded_loads++;
               if (intr->intrinsic == nir_intrinsic_store_shared &&
                   nir_intrinsic_base(intr) == 10480u)
                  folded_stores++;
            }
         }
      }
      EXPECT_EQ(folded_loads, 1u);
      EXPECT_EQ(folded_stores, 1u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}
