/* Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include "agx_apple9_ir.h"
#include "agx_apple9_ir_test_support.h"
#include "agx_apple9_builder.h"
#include "agx_compile_apple9.h"
#include "compiler/nir/nir_builder.h"
#include <gtest/gtest.h>
#include <vector>

class Apple9Optimization : public ::testing::Test {
protected:
   agx_apple9_vir_program p;
   void SetUp() override { agx_apple9_vir_init(&p); }
   void TearDown() override { agx_apple9_vir_finish(&p); }
   uint32_t imm(uint32_t n) {
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, n);
   }
   uint32_t add(uint32_t a, uint32_t b) {
      uint32_t src[] = {a, b};
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD, src, 2, 0);
   }
};

TEST(Apple9Compiler, TextureChannelSelectionReachesPackedNativeResults)
{
   /* Independently compiled T8132 read/sample shaders for the complete mask
    * set. These are only the channel bits, excluding resources and LOD. */
   const uint8_t channel3[] = {0,0xa0,0xa8,0xa8,0xb0,0xa0,0xa8,0xb0,
                              0xb8,0xa0,0xb0,0xa8,0xb8,0xa0,0xb0,0xb8};
   const uint8_t channel4[] = {0,0x90,0x90,0xb0,0x90,0x90,0x90,0xb0,
                              0x90,0xb0,0x90,0xb0,0x90,0xb0,0xb0,0xb0};
   const unsigned channel10 = BITFIELD_BIT(5) | BITFIELD_BIT(6) |
      BITFIELD_BIT(10) | BITFIELD_BIT(11) | BITFIELD_BIT(12) |
      BITFIELD_BIT(13) | BITFIELD_BIT(14);
   for (unsigned mask = 1; mask < 16; ++mask) {
      SCOPED_TRACE(mask);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &apple9_nir_options, "packed_texture_%u", mask);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = 3;
      tex->sampler_index = 5;
      tex->src[0].src_type = nir_tex_src_coord;
      tex->src[0].src = nir_src_for_ssa(nir_imm_vec2(&b, .375, .625));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_def *result = nullptr;
      for (unsigned c = 0; c < 4; ++c) {
         if (!(mask & BITFIELD_BIT(c)))
            continue;
         auto component = nir_fmul_imm(&b, nir_channel(&b, &tex->def, c), 1 << c);
         result = result ? nir_fadd(&b, result, component) : component;
      }
      nir_store_output(&b, nir_vec4(&b, result, result, result, nir_imm_float(&b, 1)),
         nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, nullptr, 1,
                                                  &compiled, &reason))
         << (reason ?: "");
      const auto *code = static_cast<const uint8_t *>(compiled.binary);
      unsigned samples = 0;
      for (unsigned i = 0; i + 14 <= compiled.info.binary_size; i += 2) {
         if ((code[i] & 7) != 5 || !(code[i + 1] & 0x80) ||
             code[i + 2] != 0x0c || code[i + 12] != 1)
            continue;
         EXPECT_EQ(code[i + 3], channel3[mask]);
         EXPECT_EQ(code[i + 4], channel4[mask]);
         EXPECT_EQ(bool(code[i + 10] & 0x40), bool(channel10 & BITFIELD_BIT(mask)));
         EXPECT_LE((code[i] >> 3) + util_bitcount(mask), 32u);
         ++samples;
      }
      EXPECT_EQ(samples, 1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

/* Source rewrites keep a valid use analysis equal to a rebuild: chains stay
 * in (position, source) order, including when a use moves between sources of
 * one instruction. */
TEST_F(Apple9Optimization, SetSourceMatchesRebuiltUses)
{
   auto a = imm(1), b = imm(2), c = imm(3);
   auto x = add(a, b), y = add(b, a), z = add(a, a);
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   auto ins = [&](uint32_t v) {
      return const_cast<agx_apple9_vir_instr *>(agx_apple9_definition(&p, v));
   };
   auto X = ins(x), Y = ins(y), Z = ins(z);
   auto chains = [&]() {
      std::vector<std::vector<std::pair<const void *, unsigned>>> out;
      for (uint32_t v = 0; v < p.value_count; ++v) {
         out.emplace_back();
         for (auto *u = agx_apple9_uses(&p, v); u; u = u->next)
            out.back().emplace_back(u->instruction, u->source);
      }
      return out;
   };
   agx_apple9_vir_set_source(&p, Z, 1, c);
   agx_apple9_vir_set_source(&p, X, 0, c);
   /* A commutative swap, as fold_half_sources performs it. */
   agx_apple9_vir_set_source(&p, Y, 0, agx_apple9_vir_src(Y, 1));
   agx_apple9_vir_set_source(&p, Y, 1, b);
   agx_apple9_vir_set_source(&p, X, 1, a);
   auto incremental = chains();
   agx_apple9_invalidate_uses(&p);
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(incremental, chains());
   EXPECT_EQ(agx_apple9_vir_src(Y, 0), a);
   EXPECT_EQ(agx_apple9_vir_src(Y, 1), b);
}

/* A clone has the original's key, owns its instructions and blocks, and
 * redirects internal pointers into itself; a changed field changes the key. */
TEST_F(Apple9Optimization, CloneKeepsKeyAndOwnsPointers)
{
   auto a = imm(1), b = imm(2);
   auto x = add(a, b);
   auto *second = agx_apple9_block_create(&p);
   ASSERT_TRUE(a9_branch(&p, AGX_APPLE9_VIR_JMP_EXEC_NONE, second));
   agx_apple9_block_begin(&p, second);
   auto y = add(x, a);
   a9_test_set_output(&p, y);

   agx_apple9_vir_program c;
   ASSERT_TRUE(agx_apple9_vir_clone(&c, &p));
   struct util_dynarray kp, kc;
   util_dynarray_init(&kp, NULL);
   util_dynarray_init(&kc, NULL);
   ASSERT_TRUE(agx_apple9_vir_key(&p, &kp));
   ASSERT_TRUE(agx_apple9_vir_key(&c, &kc));
   EXPECT_EQ(kp.size, kc.size);
   EXPECT_EQ(memcmp(kp.data, kc.data, kp.size), 0);

   ASSERT_EQ(c.instruction_count, p.instruction_count);
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      EXPECT_NE(a9_test_instr(&c, i), a9_test_instr(&p, i));
      EXPECT_EQ(agx_apple9_instr_block(a9_test_instr(&c, i))->program, &c);
   }
   EXPECT_EQ(a9_test_instr(&c, 3)->u.cf.branch_target, c.last_block);
   EXPECT_EQ(c.blocks->next, c.last_block);
   EXPECT_EQ(agx_apple9_instr_block(a9_test_instr(&c, 4)), c.last_block);

   a9_test_instr(&c, 4)->immediate ^= 1;
   util_dynarray_clear(&kc);
   ASSERT_TRUE(agx_apple9_vir_key(&c, &kc));
   EXPECT_TRUE(kp.size != kc.size || memcmp(kp.data, kc.data, kp.size));
   util_dynarray_fini(&kp);
   util_dynarray_fini(&kc);
   agx_apple9_vir_finish(&c);
}

TEST_F(Apple9Optimization, FoldsWrappingArithmeticAndArithmeticRightShift)
{
   auto sum = add(imm(0xffffffff), imm(2));
   auto negative = imm(0x80000001);
   auto shift = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ISHR, &negative, 1, 31);
   auto result = add(sum, shift);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_definition(&p, sum)->immediate, 1u);
   EXPECT_EQ(agx_apple9_definition(&p, shift)->immediate, 0xffffffffu);
   EXPECT_EQ(agx_apple9_definition(&p, result)->op, AGX_APPLE9_VIR_IMM);
   EXPECT_EQ(agx_apple9_definition(&p, result)->immediate, 0u);
}

TEST_F(Apple9Optimization, RepeatedOperandSelectionKeepsUniformAddends)
{
   /* dEQP-VK.glsl.switch.switch_in_switch_uniform_*: the second operand
    * selection pass saw iadd(uniform, -1) with a single constant register
    * source and folded it to -1, dropping the uniform addend. */
   auto zero = imm(0);
   auto uniform = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 4);
   a9_test_set_output(&p, add(uniform, imm(0xffffffff)));
   struct agx_apple9_uniform_constants constants = {};
   constants.base = 10;
   constants.count = 1;
   constants.values[0] = 2;
   ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, &constants));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   /* The -1 addend is subtracted as a literal. */
   const auto *A = agx_apple9_definition(&p, a9_test_output(&p));
   EXPECT_EQ(A->op, AGX_APPLE9_VIR_ISUB);
   EXPECT_EQ(A->nr_srcs, 2u);
   EXPECT_EQ(A->srcs[0].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(A->srcs[0].value, 4u);
   EXPECT_EQ(A->srcs[1].kind, A9_LOC_IMM);
   EXPECT_EQ(A->srcs[1].value, 1u);
}

TEST_F(Apple9Optimization, UniformAndImmediateOperandsLeaveOnlyGprUses)
{
   auto zero = imm(0);
   auto uniform = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 63);
   auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a0);
   uint32_t add_src[] = {input, uniform};
   auto sum = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, add_src, 2, 0);
   uint32_t fma_src[] = {uniform, input, imm(0xbe800000)};
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMA, fma_src, 3, 0));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *A = agx_apple9_definition(&p, sum);
   EXPECT_EQ(A->nr_srcs, 2u);
   EXPECT_EQ(A->srcs[0].kind, A9_LOC_SSA);
   EXPECT_EQ(A->srcs[0].value, input);
   EXPECT_EQ(A->srcs[1].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(A->srcs[1].value, 63u);
   const auto *F = agx_apple9_definition(&p, a9_test_output(&p));
   EXPECT_EQ(F->nr_srcs, 3u);
   EXPECT_EQ(F->srcs[0].kind, A9_LOC_SSA);
   EXPECT_EQ(F->srcs[0].value, input);
   EXPECT_EQ(F->srcs[1].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(F->srcs[1].value, 63u);
   EXPECT_EQ(F->srcs[2].kind, A9_LOC_IMM);
   EXPECT_EQ(F->srcs[2].value, 0xbe800000u);
   EXPECT_EQ(agx_apple9_uses(&p, uniform), nullptr);
   const char *reason = nullptr;
   nir_builder nir = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "inline_sources");
   ASSERT_TRUE(agx_apple9_allocate_publications(&p, &reason)) << reason;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << reason;
   ASSERT_TRUE(agx_apple9_validate_vir_allocation(&p, &reason)) << reason;
   ralloc_free(nir.shader);
}

TEST(Apple9Packer, SelectFourUniformOperandsMatchT8132Probe)
{
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_SELECT;
   I.dst = a9_dst_gpr(40, 1);
   I.nr_srcs = 4;
   I.immediate = AGX_APPLE9_SELECT_ULT;
   for (unsigned s = 0; s < 4; ++s)
      I.srcs[s] = a9_uni(240 + s);
   const uint8_t expected[] = {0x82,0x61,0x9f,0x63,0xe2,0x64,0x85,0x07,0xe0,0x66};
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
   ASSERT_EQ(packed.length, sizeof(expected));
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);
   I.srcs[3] = a9_uni(256);
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, &packed, &reason));
}

TEST_F(Apple9Optimization, SelectUniformOperandsDoNotOccupyGprs)
{
   auto zero = imm(0);
   uint32_t src[4];
   for (unsigned s = 0; s < 4; ++s)
      src[s] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 240 + s);
   auto first = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, src, 4, AGX_APPLE9_SELECT_ULT);
   src[3] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 255);
   auto second = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, src, 4, AGX_APPLE9_SELECT_ULT);
   a9_test_set_output(&p, add(first, second));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *A = agx_apple9_definition(&p, first);
   const auto *B = agx_apple9_definition(&p, second);
   ASSERT_NE(A, nullptr);
   ASSERT_NE(B, nullptr);
   EXPECT_EQ(A->nr_srcs, 4u);
   EXPECT_EQ(B->nr_srcs, 4u);
   for (unsigned s = 0; s < 4; ++s) {
      EXPECT_EQ(A->srcs[s].kind, A9_LOC_UNIFORM);
      EXPECT_EQ(B->srcs[s].kind, A9_LOC_UNIFORM);
   }
   EXPECT_EQ(A->srcs[3].value, 243u);
   EXPECT_EQ(B->srcs[3].value, 255u);
   /* Source 3 participates in expression identity as well as packing. */
   EXPECT_NE(agx_apple9_vir_src(agx_apple9_definition(&p, a9_test_output(&p)), 0),
             agx_apple9_vir_src(agx_apple9_definition(&p, a9_test_output(&p)), 1));
   const char *reason = nullptr;
   nir_builder nir = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "select_uniform_sources");
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << reason;
   ASSERT_TRUE(agx_apple9_validate_vir_allocation(&p, &reason)) << reason;
   ralloc_free(nir.shader);
}

TEST_F(Apple9Optimization, UniformWritesBlockReadFoldingAndExpressionReuse)
{
   auto zero = imm(0);
   auto input = agx_apple9_vir_emit_entry_reg(&p, 4);
   auto first = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 48);
   agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_STORE_UNIFORM, &input, 1, 48);
   uint32_t old_src[] = {first, input};
   auto old_sum = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, old_src, 2, 0);
   auto second = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 48);
   uint32_t new_src[] = {second, input};
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, new_src, 2, 0));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *old_ins = agx_apple9_definition(&p, old_sum);
   EXPECT_EQ(old_ins->nr_srcs, 2u);
   EXPECT_EQ(old_ins->srcs[0].kind, A9_LOC_SSA);
   EXPECT_EQ(old_ins->srcs[1].kind, A9_LOC_SSA);
   const auto *new_ins = agx_apple9_definition(&p, a9_test_output(&p));
   EXPECT_EQ(new_ins->nr_srcs, 2u);
   EXPECT_EQ(new_ins->srcs[0].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(new_ins->srcs[1].kind, A9_LOC_SSA);
   EXPECT_NE(a9_test_output(&p), old_sum);
}

TEST_F(Apple9Optimization, SpecialFunctionsComposeAbsoluteThenNegation)
{
   auto input = agx_apple9_vir_emit_entry_reg(&p, 83);
   uint32_t abs_src[] = {input, imm(0x7fffffff)};
   auto absolute = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IAND, abs_src, 2, 0);
   uint32_t neg_src[] = {absolute, imm(0x80000000)};
   auto negative = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR, neg_src, 2, 0);
   uint32_t outputs[10]; unsigned count = 0;
   for (auto op : {AGX_APPLE9_VIR_FRCP, AGX_APPLE9_VIR_FRSQ,
         AGX_APPLE9_VIR_FSQRT_FACTOR, AGX_APPLE9_VIR_FSIN_FACTOR,
         AGX_APPLE9_VIR_FEXP2, AGX_APPLE9_VIR_FLOG2,
         AGX_APPLE9_VIR_FFLOOR, AGX_APPLE9_VIR_FCEIL,
         AGX_APPLE9_VIR_FTRUNC, AGX_APPLE9_VIR_FROUND_EVEN})
      outputs[count++] = agx_apple9_vir_emit(&p, op, &negative, 1, 3);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   for (auto output : outputs) {
      const auto *I = agx_apple9_definition(&p, output);
      EXPECT_EQ(agx_apple9_vir_src(I, 0), input);
      EXPECT_TRUE(I->srcs[0].abs);
      EXPECT_TRUE(I->srcs[0].neg);
   }
}

TEST_F(Apple9Optimization, FloatSelectCanonicalizesNegatedComparisons)
{
   auto a = agx_apple9_vir_emit_entry_reg(&p, 4);
   auto b = agx_apple9_vir_emit_entry_reg(&p, 5);
   auto c = agx_apple9_vir_emit_entry_reg(&p, 6);
   auto d = agx_apple9_vir_emit_entry_reg(&p, 7);
   for (auto condition : {AGX_APPLE9_SELECT_FEQ, AGX_APPLE9_SELECT_FGT,
                          AGX_APPLE9_SELECT_FLT}) {
      for (bool both : {false, true}) {
         agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
         uint32_t neg_a_src[] = {a, imm(0x80000000)};
         auto neg_a = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR, neg_a_src, 2, 0);
         uint32_t neg_b_src[] = {b, imm(0x80000000)};
         auto neg_b = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR, neg_b_src, 2, 0);
         uint32_t src[] = {neg_a, both ? neg_b : b, c, d};
         a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, src, 4, condition));
         ASSERT_TRUE(agx_apple9_optimize_vir(&p));
         ASSERT_TRUE(agx_apple9_analyze_uses(&p));
         const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
         EXPECT_EQ(agx_apple9_vir_src(I, 0), a);
         EXPECT_EQ(agx_apple9_vir_src(I, 1), b);
         EXPECT_EQ(agx_apple9_vir_src(I, 2), c);
         EXPECT_EQ(agx_apple9_vir_src(I, 3), d);
         EXPECT_EQ(I->srcs[0].neg, both ? 0u : 1u);
         EXPECT_FALSE(I->srcs[1].neg);
         EXPECT_FALSE(I->srcs[2].neg);
         EXPECT_FALSE(I->srcs[3].neg);
         auto reversed = condition == AGX_APPLE9_SELECT_FGT ? AGX_APPLE9_SELECT_FLT
            : condition == AGX_APPLE9_SELECT_FLT ? AGX_APPLE9_SELECT_FGT
            : AGX_APPLE9_SELECT_FEQ;
         EXPECT_EQ(I->immediate, both ? reversed : condition);
      }
   }
}

TEST_F(Apple9Optimization, MinmaxFoldsOnlyTheSupportedNegatedSecondOperand)
{
   auto a = agx_apple9_vir_emit_entry_reg(&p, 4);
   auto b = agx_apple9_vir_emit_entry_reg(&p, 5);
   uint32_t abs_src[] = {b, imm(0x7fffffff)};
   auto absolute = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IAND, abs_src, 2, 0);
   uint32_t neg_src[] = {absolute, imm(0x80000000)};
   auto negative = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR, neg_src, 2, 0);
   uint32_t src[] = {a, negative};
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMIN, src, 2, 0));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
   EXPECT_EQ(agx_apple9_vir_src(I, 0), a);
   EXPECT_EQ(agx_apple9_vir_src(I, 1), absolute);
   EXPECT_FALSE(I->srcs[0].neg);
   EXPECT_TRUE(I->srcs[1].neg);
   EXPECT_FALSE(I->srcs[0].abs);
   EXPECT_FALSE(I->srcs[1].abs);
}

TEST_F(Apple9Optimization, SaturationFusesOnlySupportedSoleUseProducers)
{
   struct {
      agx_apple9_vir_opcode op;
      unsigned sources, immediate;
      bool fused;
   } cases[] = {
      {AGX_APPLE9_VIR_FADD, 2, 0, true},
      {AGX_APPLE9_VIR_FMUL, 2, 0, true},
      {AGX_APPLE9_VIR_FMA, 3, 0, true},
      {AGX_APPLE9_VIR_FRCP, 1, 3, true},
      {AGX_APPLE9_VIR_FRSQ, 1, 3, true},
      {AGX_APPLE9_VIR_FSQRT_FACTOR, 1, 3, true},
      {AGX_APPLE9_VIR_FSIN_FACTOR, 1, 3, true},
      {AGX_APPLE9_VIR_FEXP2, 1, 3, true},
      {AGX_APPLE9_VIR_FLOG2, 1, 3, true},
      {AGX_APPLE9_VIR_DERIVATIVE, 1, 0, true},
      {AGX_APPLE9_VIR_FMIN, 2, 0, false},
      {AGX_APPLE9_VIR_FMAX, 2, 0, false},
      {AGX_APPLE9_VIR_FFLOOR, 1, 3, false},
   };
   uint32_t src[] = {agx_apple9_vir_emit_entry_reg(&p, 4), agx_apple9_vir_emit_entry_reg(&p, 5),
                     agx_apple9_vir_emit_entry_reg(&p, 6)};
   for (auto test : cases) {
      SCOPED_TRACE(test.op);
      agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
      uint32_t value = agx_apple9_vir_emit(&p, test.op,
         src, test.sources, test.immediate);
      uint32_t clamp = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSAT, &value, 1, 0);
      a9_test_set_output(&p, clamp);
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      ASSERT_TRUE(agx_apple9_analyze_uses(&p));
      const auto *I = agx_apple9_definition(&p, clamp);
      EXPECT_EQ(I->op, test.fused ? test.op : AGX_APPLE9_VIR_FADD_IMM);
      EXPECT_TRUE(I->saturate);
      EXPECT_EQ(agx_apple9_vir_src(I, 0), test.fused ? src[0] : value);
   }
}

TEST_F(Apple9Optimization, SaturationKeepsUnclampedUsersAndActiveLaneScope)
{
   auto input = agx_apple9_vir_emit_entry_reg(&p, 4);
   for (bool mask_transition : {false, true}) {
      agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
      uint32_t value = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRCP, &input, 1, 3);
      if (mask_transition) {
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p,
            AGX_APPLE9_VIR_EXEC_MASK_ELSE,
            nullptr, 0, 0));
      }
      uint32_t clamp = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSAT, &value, 1, 0);
      a9_test_set_output(&p, mask_transition ? clamp : add(clamp, value));
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      ASSERT_TRUE(agx_apple9_analyze_uses(&p));
      const auto *I = agx_apple9_definition(&p, clamp);
      EXPECT_EQ(I->op, AGX_APPLE9_VIR_FADD_IMM);
      EXPECT_TRUE(I->saturate);
      EXPECT_FALSE(agx_apple9_definition(&p, value)->saturate);
   }
}

TEST_F(Apple9Optimization, SaturationIsPartOfTheExpressionIdentity)
{
   auto input = agx_apple9_vir_emit_entry_reg(&p, 4);
   uint32_t plain = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRCP, &input, 1, 3);
   uint32_t clamped = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRCP, &input, 1, 3);
   agx_apple9_last_instr(&p)->saturate = true;
   a9_test_set_output(&p, add(plain, clamped));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
   EXPECT_EQ(agx_apple9_vir_src(I, 0), plain);
   EXPECT_EQ(agx_apple9_vir_src(I, 1), clamped);
}

TEST_F(Apple9Optimization, RewritesBothProductWordsButKeepsSignedness)
{
   uint32_t src[] = {agx_apple9_vir_emit_entry_reg(&p, 4), agx_apple9_vir_emit_entry_reg(&p, 5)};
   auto first = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, src, 2, false);
   auto same = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, src, 2, false);
   auto signed_product = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, src, 2, true);
   auto low = add(first, same);
   auto high = add(same + 1, signed_product + 1);
   a9_test_set_output(&p, same + 1);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, low), 0), first);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, low), 1), first);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, high), 0), first + 1);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, high), 1), signed_product + 1);
   EXPECT_EQ(a9_test_output(&p), first + 1);
}

TEST_F(Apple9Optimization, ActiveLaneTransitionsAndBlocksEndCseScope)
{
   auto input = agx_apple9_vir_emit_entry_reg(&p, 4);
   auto constant = imm(7);
   auto before = add(input, constant);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_ELSE, nullptr, 0, 0));
   auto after_mask = add(input, constant);
   agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
   auto after_block = add(input, constant);
   auto result = add(after_mask, after_block);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, result), 0), after_mask);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, result), 1), after_block);
   EXPECT_NE(agx_apple9_vir_src(agx_apple9_definition(&p, result), 0), before);
}

TEST_F(Apple9Optimization, MemoryReadsAreNeverPureExpressionCse)
{
   auto index = imm(0);
   auto a = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_DEVICE_LOAD, &index, 1, 0);
   auto b = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_DEVICE_LOAD, &index, 1, 0);
   auto sum = add(a, b);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum), 0), a);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum), 1), b);
}

TEST(Apple9Packer, NativeHalfPairDefinesBothHalvesAndRetainsRepeatedInput)
{
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_PACK_HALF_2X16;
   I.dst = a9_dst_gpr(95, 1);
   I.srcs[0] = I.srcs[1] = a9_kill(a9_gpr(64));
   I.nr_srcs = 2;
   uint8_t bytes[32];
   unsigned len = 0, ninstrs = 0;
   const char *reason = nullptr;
   ASSERT_TRUE(a9_test_expand_and_pack(&I, bytes, sizeof(bytes), &len, &ninstrs, &reason)) << reason;
   const uint8_t expected[] = {0xf1,0x81,0x54,0x81,0x00,0x13,
                               0xf1,0x01,0x5c,0x81,0x04,0x13};
   ASSERT_EQ(ninstrs, 2u);
   ASSERT_EQ(len, sizeof(expected));
   EXPECT_EQ(memcmp(bytes, expected, sizeof(expected)), 0);
   I.srcs[0] = I.srcs[1] = a9_kill(a9_gpr(95));
   EXPECT_FALSE(a9_test_expand_and_pack(&I, bytes, sizeof(bytes), &len, &ninstrs, &reason));
}

TEST(Apple9Packer, NativeBFloatConversionAndPairEncoding)
{
   const char *reason = nullptr;
   uint8_t bytes[32];
   unsigned len = 0, ninstrs = 0;

   /* Single f2bf zext: r2l.bfloat = fadd(r0, -0.0), wait slot 6, then mov r2h, 0. */
   {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_F2BF;
      I.dst = a9_dst_gpr(2, 1);
      I.srcs[0] = a9_kill(a9_gpr(0));
      I.nr_srcs = 1;
      I.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
      ASSERT_TRUE(a9_test_expand_and_pack(&I, bytes, sizeof(bytes), &len, &ninstrs, &reason)) << reason;
      const uint8_t expected[] = {0x21, 0x01, 0x1c, 0x81, 0x01, 0x02, 0x40, 0x80,
                                  0x23, 0x00, 0x00, 0x01};
      ASSERT_EQ(ninstrs, 2u);
      ASSERT_EQ(len, sizeof(expected));
      EXPECT_EQ(memcmp(bytes, expected, sizeof(expected)), 0);
   }

   /* Paired pack_bfloat_2x16: r2l = f2bf(r0), r2h = f2bf(r1). */
   {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_PACK_BFLOAT_2X16;
      I.dst = a9_dst_gpr(2, 1);
      I.srcs[0] = a9_kill(a9_gpr(0));
      I.srcs[1] = a9_kill(a9_gpr(1));
      I.nr_srcs = 2;
      ASSERT_TRUE(a9_test_expand_and_pack(&I, bytes, sizeof(bytes), &len, &ninstrs, &reason)) << reason;
      const uint8_t expected[] = {0x21, 0x01, 0x1c, 0x81, 0x01, 0x02, 0x40, 0x00,
                                  0x21, 0x03, 0x1c, 0x81, 0x05, 0x02, 0x40, 0x00};
      ASSERT_EQ(ninstrs, 2u);
      ASSERT_EQ(len, sizeof(expected));
      EXPECT_EQ(memcmp(bytes, expected, sizeof(expected)), 0);
      I.srcs[0] = a9_kill(a9_gpr(2));
      EXPECT_FALSE(a9_test_expand_and_pack(&I, bytes, sizeof(bytes), &len, &ninstrs, &reason));
   }
}

TEST(Apple9Compiler, NativeBFloatPairAndRoundtripReachOrdinaryNir)
{
   /* Exercise NIR -> VIR -> RA -> machine packing for packed f2bf pairs
    * (with the high-half input coming from an async SSBO load so scoreboard
    * wait folding and split_result RA are covered) plus standalone f2bf/bf2f. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
      &apple9_nir_options, "native_bfloat_pair");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 2;
   auto lo = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0)), 1.5);
   auto hi = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                           nir_imm_int(&b, 0), .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
   auto lo_bf = nir_f2bf(&b, lo);
   auto hi_bf = nir_f2bf(&b, hi);
   auto packed = nir_ior(&b, nir_u2u32(&b, lo_bf),
                         nir_ishl_imm(&b, nir_u2u32(&b, hi_bf), 16));
   auto rt = nir_bf2f(&b, hi_bf);
   nir_store_ssbo(&b, nir_vec2(&b, packed, rt), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), .align_mul = 8);
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
      << (reason ?: "");
   /* Expect two 8B fadd.bfloat instructions (byte 3 == 0x81, byte 6 == 0x40). */
   const auto *code = static_cast<const uint8_t *>(compiled.binary);
   unsigned bfloat_ops = 0;
   for (unsigned i = 0; i + 8 <= compiled.info.main_size; i += 2) {
      if ((code[i] & 0x0f) == 0x01 && code[i + 3] == 0x81 &&
          (code[i + 4] & 0x01) == 0x01 && code[i + 6] == 0x40)
         ++bfloat_ops;
   }
   EXPECT_GE(bfloat_ops, 2u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Packer, NativeBFloat16AluEncodingsAndIsel)
{
   /* Exact G16G encodings for BF2_PART (fadd/fsub/fmul .bfloat) and BFFMA_PART. */
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* fadd r0l.bf, r3l.bf.c, r4l.bf.c, wait slot 6 -> 01 86 04 88 01 00 c0 81 */
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_BF2_PART;
   I.immediate = AGX_APPLE9_BF2_ADD;
   I.dst = a9_dst_gpr(0, 1);
   I.nr_srcs = 2;
   I.srcs[0] = a9_gpr(3);
   I.srcs[1] = a9_gpr(4);
   I.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << (reason ?: "");
   const uint8_t exp_add[] = {0x01, 0x86, 0x04, 0x88, 0x01, 0x00, 0xc0, 0x81};
   ASSERT_EQ(packed.length, sizeof(exp_add));
   EXPECT_EQ(memcmp(packed.bytes, exp_add, sizeof(exp_add)), 0);

   /* fsub r0l.bf, r4l.bf.d, r3l.bf.d -> subop 4, neg1@43=1 (b5=0x08). */
   I.immediate = AGX_APPLE9_BF2_SUB;
   I.srcs[0] = a9_kill(a9_gpr(4));
   I.srcs[1] = a9_kill(a9_gpr(3));
   I.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << (reason ?: "");
   const uint8_t exp_sub[] = {0x01, 0x08, 0x1c, 0x06, 0x01, 0x08, 0xc0, 0x01};
   ASSERT_EQ(packed.length, sizeof(exp_sub));
   EXPECT_EQ(memcmp(packed.bytes, exp_sub, sizeof(exp_sub)), 0);

   /* fmul r80l.bf, r75l.bf.d, r74l.bf.d -> 01 16 5d 14 01 15 c0 01 */
   I.immediate = AGX_APPLE9_BF2_MUL;
   I.dst = a9_dst_gpr(80, 1);
   I.srcs[0] = a9_kill(a9_gpr(75));
   I.srcs[1] = a9_kill(a9_gpr(74));
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << (reason ?: "");
   const uint8_t exp_mul[] = {0x01, 0x16, 0x5d, 0x14, 0x01, 0x15, 0xc0, 0x01};
   ASSERT_EQ(packed.length, sizeof(exp_mul));
   EXPECT_EQ(memcmp(packed.bytes, exp_mul, sizeof(exp_mul)), 0);

   /* ffma r1l.bf, r2l.bf.d, r1l.bf.d, r1l.bf.d -> 11 04 1e 02 86 02 00 00 c0 01 */
   agx_apple9_vir_instr F = {};
   F.op = AGX_APPLE9_VIR_BFFMA_PART;
   F.dst = a9_dst_gpr(1, 1);
   F.nr_srcs = 3;
   F.srcs[0] = a9_kill(a9_gpr(2));
   F.srcs[1] = a9_kill(a9_gpr(1));
   F.srcs[2] = a9_kill(a9_gpr(1));
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&F, &packed, &reason)) << (reason ?: "");
   const uint8_t exp_fma[] = {0x11, 0x04, 0x1e, 0x02, 0x86, 0x02, 0x00, 0x00, 0xc0, 0x01};
   ASSERT_EQ(packed.length, sizeof(exp_fma));
   EXPECT_EQ(memcmp(packed.bytes, exp_fma, sizeof(exp_fma)), 0);

   /* End-to-end NIR compile of f2bf(fadd/fsub/fmul/ffma(bf2f(...))) emits
    * native BF16 ALU instructions (trailing c0 01) without FP32 shl widening. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
      &apple9_nir_options, "native_bf16_alu");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 2;
   auto raw = nir_load_ssbo(&b, 3, 16, nir_imm_int(&b, 1),
                            nir_imm_int(&b, 0), .access = ACCESS_NON_WRITEABLE, .align_mul = 2);
   auto x = nir_channel(&b, raw, 0);
   auto y = nir_channel(&b, raw, 1);
   auto z = nir_channel(&b, raw, 2);
   auto r_add = nir_f2bf(&b, nir_fadd(&b, nir_bf2f(&b, x), nir_bf2f(&b, y)));
   auto r_sub = nir_f2bf(&b, nir_fsub(&b, nir_bf2f(&b, x), nir_bf2f(&b, y)));
   auto r_mul = nir_f2bf(&b, nir_fmul(&b, nir_bf2f(&b, x), nir_bf2f(&b, y)));
   auto r_fma = nir_f2bf(&b, nir_ffma(&b, nir_bf2f(&b, x), nir_bf2f(&b, y), nir_bf2f(&b, z)));
   nir_store_ssbo(&b, nir_vec4(&b, r_add, r_sub, r_mul, r_fma),
                  nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 8);
   agx_shader_part compiled = {};
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
      << (reason ?: "");
   const auto *code = static_cast<const uint8_t *>(compiled.binary);
   unsigned bf_alu_ops = 0;
   for (unsigned i = 0; i + 2 <= compiled.info.main_size; i += 2) {
      if (code[i] == 0xc0 && (code[i + 1] & 0x1f) == 0x01)
         ++bf_alu_ops;
   }
   EXPECT_GE(bf_alu_ops, 4u);
   free(compiled.binary);
   ralloc_free(b.shader);

   /* DenormPreserve shaders must NOT select native FTZ BF16 ALU or hardware
    * F2BF (both flush subnormals). Verify that bfmul, bffma (including
    * Inf * 0 + subnormal -> NaN), and direct f2bf lower away from hardware
    * BF16 ops and preserve exact subnormal/RTE/NaN bits under both
    * DenormPreserveFloat16 and DenormPreserveFloat32. */
   for (uint32_t mode : {FLOAT_CONTROLS_DENORM_PRESERVE_FP16,
                         FLOAT_CONTROLS_DENORM_PRESERVE_FP32}) {
      SCOPED_TRACE(mode);
      /* 1. Bit-exact numerical verification of subnormal inputs & outputs. */
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "bf16_preserve_bits");
      nb.shader->info.float_controls_execution_mode = mode;
      nb.fp_math_ctrl = nir_fp_preserve_signed_zero;
      auto r0 = nir_bfmul(&nb, nir_imm_intN_t(&nb, 0x0080, 16),
                          nir_imm_intN_t(&nb, 0x3f00, 16));
      auto r1 = nir_bfmul(&nb, nir_imm_intN_t(&nb, 0x0040, 16),
                          nir_imm_intN_t(&nb, 0x4000, 16));
      auto r2 = nir_bffma(&nb, nir_imm_intN_t(&nb, 0x0080, 16),
                          nir_imm_intN_t(&nb, 0x3f00, 16),
                          nir_imm_intN_t(&nb, 0x0020, 16));
      auto r3 = nir_bffma(&nb, nir_imm_intN_t(&nb, 0x7f80, 16),
                          nir_imm_intN_t(&nb, 0x0000, 16),
                          nir_imm_intN_t(&nb, 0x0001, 16));
      auto r4 = nir_bffma(&nb, nir_imm_intN_t(&nb, 0x0001, 16),
                          nir_imm_intN_t(&nb, 0x8000, 16),
                          nir_imm_intN_t(&nb, 0x8000, 16));
      auto r5 = nir_bffma(&nb, nir_imm_intN_t(&nb, 0x0001, 16),
                          nir_imm_intN_t(&nb, 0x0000, 16),
                          nir_imm_intN_t(&nb, 0x8000, 16));
      auto r6 = nir_f2bf(&nb, nir_imm_int(&nb, 0x00408000u));
      auto r7 = nir_f2bf(&nb, nir_imm_int(&nb, 0x00418000u));
      auto r8 = nir_f2bf(&nb, nir_imm_int(&nb, 0x7f800001u));
      auto r9 = nir_f2bf(&nb, nir_imm_int(&nb, 0x7f800000u));
      auto r10 = nir_f2bf(&nb, nir_imm_int(&nb, 0x80000000u));
      nir_def *vals[] = {r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10};
      const uint16_t expected[] = {
         0x0040, 0x0080, 0x0060, 0x7fc0, 0x8000, 0x0000,
         0x0040, 0x0042, 0x7fc0, 0x7f80, 0x8000,
      };
      nir_intrinsic_instr *stores[ARRAY_SIZE(vals)];
      for (unsigned k = 0; k < ARRAY_SIZE(vals); ++k) {
         stores[k] = nir_store_ssbo(&nb, vals[k], nir_imm_int(&nb, 0),
                                    nir_imm_int(&nb, k * 2), .align_mul = 2);
      }
      ASSERT_TRUE(agx_nir_lower_apple9_denorm_preserve(nb.shader));
      nir_foreach_function_impl(impl, nb.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_op op = nir_instr_as_alu(instr)->op;
               EXPECT_NE(op, nir_op_bfmul);
               EXPECT_NE(op, nir_op_bffma);
               EXPECT_NE(op, nir_op_f2bf);
            }
         }
      }
      bool p;
      do {
         p = nir_opt_constant_folding(nb.shader);
         p |= nir_opt_copy_prop(nb.shader);
         p |= nir_opt_dead_cf(nb.shader);
         p |= nir_opt_dce(nb.shader);
      } while (p);
      for (unsigned k = 0; k < ARRAY_SIZE(vals); ++k) {
         ASSERT_TRUE(nir_src_is_const(stores[k]->src[0])) << "case=" << k;
         EXPECT_EQ(nir_src_as_uint(stores[k]->src[0]), expected[k]) << "case=" << k;
      }
      ralloc_free(nb.shader);

      /* 2. Dynamic SSBO compile of bfmul, bffma, wrapped fmul, and wrapped fadd. */
      nir_builder db = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "bf16_denorm_preserve");
      db.shader->info.workgroup_size[0] = 32;
      db.shader->info.workgroup_size[1] = db.shader->info.workgroup_size[2] = 1;
      db.shader->info.num_ssbos = 2;
      db.shader->info.float_controls_execution_mode = mode;
      auto in = nir_load_ssbo(&db, 3, 16, nir_imm_int(&db, 1),
                              nir_imm_int(&db, 0),
                              .access = ACCESS_NON_WRITEABLE, .align_mul = 2);
      auto a = nir_channel(&db, in, 0);
      auto y = nir_channel(&db, in, 1);
      auto c = nir_channel(&db, in, 2);
      auto m = nir_bfmul(&db, a, y);
      auto f = nir_bffma(&db, a, y, c);
      auto wm = nir_f2bf(&db, nir_fmul(&db, nir_bf2f(&db, m), nir_bf2f(&db, f)));
      auto wa = nir_f2bf(&db, nir_fadd(&db, nir_bf2f(&db, wm), nir_bf2f(&db, c)));
      nir_store_ssbo(&db, wa, nir_imm_int(&db, 0), nir_imm_int(&db, 0),
                     .align_mul = 2);
      agx_shader_part dcomp = {};
      ASSERT_TRUE(agx_compile_apple9_tiny(db.shader, &dcomp, nullptr, &reason))
         << (reason ?: "");
      free(dcomp.binary);
      ralloc_free(db.shader);
   }

   /* 3. Dynamic FP32 producer guard behavior: DenormPreserveFloat32 wraps an
    *    FP32 fmul feeding f2bf in a slow-path branch, whereas
    *    DenormPreserveFloat16 | DenormFlushToZeroFloat32 must NOT wrap the
    *    FP32 fmul (explicit FP32 FTZ remains in force for all FP32 uses). */
   for (bool ftz32 : {false, true}) {
      SCOPED_TRACE(ftz32);
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "bf16_fp32_ftz_coexist");
      fb.shader->info.float_controls_execution_mode =
         ftz32 ? (FLOAT_CONTROLS_DENORM_PRESERVE_FP16 |
                  FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32)
               : FLOAT_CONTROLS_DENORM_PRESERVE_FP32;
      auto in = nir_load_ssbo(&fb, 2, 32, nir_imm_int(&fb, 1),
                              nir_imm_int(&fb, 0),
                              .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
      auto prod = nir_fmul(&fb, nir_channel(&fb, in, 0), nir_channel(&fb, in, 1));
      nir_store_ssbo(&fb, prod, nir_imm_int(&fb, 0), nir_imm_int(&fb, 0),
                     .align_mul = 4);
      nir_store_ssbo(&fb, nir_f2bf(&fb, prod), nir_imm_int(&fb, 0),
                     nir_imm_int(&fb, 4), .align_mul = 2);
      bool changed = agx_nir_lower_apple9_denorm_preserve(fb.shader);
      EXPECT_EQ(changed, !ftz32);
      unsigned ifs = 0;
      nir_foreach_function_impl(impl, fb.shader) {
         foreach_list_typed(nir_cf_node, node, node, &impl->body) {
            if (node->type == nir_cf_node_if)
               ++ifs;
         }
      }
      EXPECT_EQ(ifs, ftz32 ? 0u : 1u);
      ralloc_free(fb.shader);
   }

   /* 4. Under DenormPreserveFloat16 | DenormFlushToZeroFloat32, constant BF16
    *    subnormal operands of bfmul must survive nir_opt_constant_folding. */
   {
      nir_builder cb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "bf16_const_subnorm_ftz32");
      cb.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_PRESERVE_FP16 |
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      auto res = nir_bfmul(&cb, nir_imm_intN_t(&cb, 0x0040, 16),
                           nir_imm_intN_t(&cb, 0x4000, 16));
      auto store = nir_store_ssbo(&cb, res, nir_imm_int(&cb, 0),
                                  nir_imm_int(&cb, 0), .align_mul = 2);
      ASSERT_TRUE(agx_nir_lower_apple9_denorm_preserve(cb.shader));
      bool p;
      do {
         p = nir_opt_constant_folding(cb.shader);
         p |= nir_opt_copy_prop(cb.shader);
         p |= nir_opt_dead_cf(cb.shader);
         p |= nir_opt_dce(cb.shader);
      } while (p);
      ASSERT_TRUE(nir_src_is_const(store->src[0]));
      EXPECT_EQ(nir_src_as_uint(store->src[0]), 0x0080u);
      ralloc_free(cb.shader);
   }
}

TEST(Apple9Packer, MixedFmaAllThreeHalfSourcesWithHiBits)
{
   /* Mixed FP32 FMA with all 3 sources as FP16 high halves:
    * ffma r5, r0h.d, r1h.c, r2h.c -> src0_hi@51, src1_hi@52, src2_hi@40. */
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_FMA;
   I.dst = a9_dst_gpr(5, 1);
   I.nr_srcs = 3;
   I.srcs[0] = a9_kill(a9_gpr(0));
   I.srcs[0].half = true; I.srcs[0].hi = true;
   I.srcs[1] = a9_gpr(1);
   I.srcs[1].half = true; I.srcs[1].hi = true;
   I.srcs[2] = a9_gpr(2);
   I.srcs[2].half = true; I.srcs[2].hi = true;

   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << (reason ?: "");
   ASSERT_EQ(packed.length, 8u);
   EXPECT_EQ(packed.bytes[0], 0x59u);
   EXPECT_EQ(packed.bytes[1] & 0x01u, 0u);  /* w0 = 0 (f16) */
   EXPECT_EQ(packed.bytes[3] & 0x01u, 0u);  /* w1 = 0 (f16) */
   EXPECT_EQ(packed.bytes[5] & 0x01u, 1u);  /* src2_hi@40 = 1 */
   EXPECT_EQ(packed.bytes[6] & 0x1au, 0x18u); /* w2@49=0, src0_hi@51=1, src1_hi@52=1 */

   /* VIR optimizer folds all 3 UNPACK_HALF high-half sources directly into FMA. */
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);
   uint32_t e0 = agx_apple9_vir_emit_entry_reg(&p, 0);
   uint32_t e1 = agx_apple9_vir_emit_entry_reg(&p, 1);
   uint32_t e2 = agx_apple9_vir_emit_entry_reg(&p, 2);
   uint32_t u0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UNPACK_HALF, &e0, 1, 1);
   uint32_t u1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UNPACK_HALF, &e1, 1, 1);
   uint32_t u2 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UNPACK_HALF, &e2, 1, 1);
   uint32_t fs[3] = {u0, u1, u2};
   uint32_t out = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMA, fs, 3, 0);
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, out, 0));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *fma = agx_apple9_definition(&p, out);
   ASSERT_NE(fma, nullptr);
   EXPECT_EQ(fma->op, AGX_APPLE9_VIR_FMA);
   for (unsigned s = 0; s < 3; ++s) {
      EXPECT_TRUE(fma->srcs[s].half) << "s=" << s;
      EXPECT_TRUE(fma->srcs[s].hi) << "s=" << s;
   }
   EXPECT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");
   agx_apple9_vir_finish(&p);
}

TEST(Apple9Packer, WideMultiplyRequiresAlignedAdjacentProductWords)
{
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_IMUL_WIDE;
   I.dst = a9_dst_gpr(94, 2);
   I.srcs[0] = a9_kill(a9_gpr(64));
   I.srcs[1] = a9_kill(a9_gpr(80));
   I.nr_srcs = 2; I.immediate = 1;
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
   const uint8_t expected[] = {0x9f,0x00,0x54,0xbc,0x02,0x00,0x81,0x02,0xe0,0x26,0x1e,0x00};
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);
   I.dst = a9_dst_gpr(93, 2);
   EXPECT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason));
   I.dst = a9_dst_gpr(95, 2);
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, &packed, &reason));
}

TEST(Apple9Packer, UnormPackingDefinesBothHalvesWithIndependentSources)
{
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_PACK_UNORM_4X8;
   I.dst = a9_dst_gpr(95, 1);
   I.nr_srcs = 4;
   I.srcs[0] = a9_kill(a9_gpr(64));
   I.srcs[1] = a9_kill(a9_gpr(31));
   I.srcs[2] = a9_kill(a9_gpr(80));
   I.srcs[3] = a9_kill(a9_gpr(0));
   uint8_t bytes[32];
   unsigned len = 0, ninstrs = 0;
   const char *reason = nullptr;
   ASSERT_TRUE(a9_test_expand_and_pack(&I, bytes, sizeof(bytes), &len, &ninstrs, &reason)) << reason;
   const uint8_t expected[] = {
      0x97,0x04,0x54,0xbe,0x02,0x00,0xf9,0x50,0x44,0xc2,
      0x97,0x04,0x54,0xbf,0x02,0x40,0x01,0x50,0x44,0xc2};
   ASSERT_EQ(ninstrs, 2u);
   ASSERT_EQ(len, sizeof(expected));
   EXPECT_EQ(memcmp(bytes, expected, sizeof(expected)), 0);
   /* The second pair must not read a value overwritten by the first. */
   I.srcs[2] = a9_kill(a9_gpr(95));
   EXPECT_FALSE(a9_test_expand_and_pack(&I, bytes, sizeof(bytes), &len, &ninstrs, &reason));
   I.srcs[2] = a9_kill(a9_gpr(96));
   EXPECT_FALSE(a9_test_expand_and_pack(&I, bytes, sizeof(bytes), &len, &ninstrs, &reason));
}

TEST(Apple9Compiler, NativeUnormPackingSurvivesOrdinaryNirLowering)
{
   for (unsigned channels : {2u, 4u}) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
         &apple9_nir_options, "native_unorm_%u", channels);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.num_ssbos = 2;
      auto input = nir_load_ssbo(&b, channels, 32, nir_imm_int(&b, 1),
         nir_imm_int(&b, 0), .access = ACCESS_NON_WRITEABLE, .align_mul = 16);
      auto value = channels == 4 ? nir_pack_unorm_4x8(&b, input)
                                  : nir_pack_unorm_2x16(&b, input);
      nir_store_ssbo(&b, value, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 4);
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << channels << ": " << (reason ?: "");
      unsigned native = 0;
      auto *code = static_cast<const uint8_t *>(compiled.binary);
      for (unsigned i = 0; i + 9 < compiled.info.main_size; ++i)
         native += code[i] == 0x97 && code[i + 1] == 0x04 &&
                   code[i + 9] == (channels == 4 ? 0xc2 : 0x82);
      EXPECT_EQ(native, channels / 2);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, NativeHalfPackingAndHighMultiplyReachOrdinaryNir)
{
   for (unsigned operation = 0; operation < 8; ++operation) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
         &apple9_nir_options, "native_convert_%u", operation);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.num_ssbos = 2;
      auto input = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 1),
         nir_imm_int(&b, 0), .access = ACCESS_NON_WRITEABLE, .align_mul = 8);
      auto a = nir_channel(&b, input, 0), c = nir_channel(&b, input, 1);
      nir_def *result = operation == 0 ? nir_pack_half_2x16_split(&b, a, c)
         : operation == 1 ? nir_unpack_half_2x16(&b, a)
         : operation == 2 ? nir_u2u32(&b, nir_f2f16(&b, a))
         : operation == 3 ? nir_f2f32(&b, nir_u2u16(&b, a))
         : operation == 4 ? nir_umul_high(&b, a, c) : nir_imul_high(&b, a, c);
      if (operation >= 6) {
         auto product = operation == 6 ? nir_umul_2x32_64(&b, a, c)
                                       : nir_imul_2x32_64(&b, a, c);
         result = nir_vec2(&b, nir_unpack_64_2x32_split_x(&b, product),
                               nir_unpack_64_2x32_split_y(&b, product));
      }
      nir_store_ssbo(&b, result, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 8);
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << operation << ": " << (reason ?: "");
      /* These all fit one short native operation plus the buffer interface.
       * The old software half conversions/high product exceeded this bound. */
      EXPECT_LT(compiled.info.main_size, 180u) << operation;
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Packer, RegisterShiftsHaveIndependentSourceReleaseFlags)
{
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_ISHR;
   I.dst = a9_dst_gpr(80, 1);
   I.srcs[0] = a9_gpr(95);
   I.srcs[1] = a9_gpr(64);
   I.nr_srcs = 2;
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
   const uint8_t arithmetic[] = {0xa7,0x01,0x54,0xa0,0x02,0x7c,0x01,0x1a,0xe2,0x00};
   ASSERT_EQ(packed.length, sizeof(arithmetic));
   EXPECT_EQ(memcmp(packed.bytes, arithmetic, sizeof(arithmetic)), 0);
   I.op = AGX_APPLE9_VIR_USHR;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
   const uint8_t logical[] = {0xa7,0x00,0x54,0xa0,0x02,0x7c,0x01,0x02,0xf0,0x10,0x05,0x00};
   ASSERT_EQ(packed.length, sizeof(logical));
   EXPECT_EQ(memcmp(packed.bytes, logical, sizeof(logical)), 0);
   I.nr_srcs = 1; I.immediate = 32;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, &packed, &reason));
}

TEST_F(Apple9Optimization, ConstantRegisterShiftFollowsNativeAmountContract)
{
   auto input = imm(0x81234567);
   uint32_t src[] = {input, imm(33)};
   auto logical = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_USHR, src, 2, 0);
   auto arithmetic = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ISHR, src, 2, 0);
   src[1] = imm(0x10004);
   auto low_half = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_USHR, src, 2, 0);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_definition(&p, logical)->immediate, 0u);
   EXPECT_EQ(agx_apple9_definition(&p, arithmetic)->immediate, 0xffffffffu);
   EXPECT_EQ(agx_apple9_definition(&p, low_half)->immediate, 0x08123456u);
}

TEST_F(Apple9Optimization, ComposesFloatModifiersAndKeepsDifferentSignsDistinct)
{
   auto a = agx_apple9_vir_emit_entry_reg(&p, 4);
   auto b = agx_apple9_vir_emit_entry_reg(&p, 5);
   auto bits = [&](agx_apple9_vir_opcode op, uint32_t x, uint32_t mask) {
      uint32_t src[] = {x, imm(mask)};
      return agx_apple9_vir_emit(&p, op, src, 2, 0);
   };
   auto negate = bits(AGX_APPLE9_VIR_IXOR, a, 0x80000000u);
   auto absolute = bits(AGX_APPLE9_VIR_IAND, negate, 0x7fffffffu);
   auto negative_absolute = bits(AGX_APPLE9_VIR_IXOR, absolute, 0x80000000u);
   uint32_t src[] = {negative_absolute, b};
   auto x = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSUB, src, 2, 0);
   src[0] = absolute;
   auto y = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSUB, src, 2, 0);
   auto sum = add(x, y);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *first = agx_apple9_definition(&p, x);
   EXPECT_EQ(first->op, AGX_APPLE9_VIR_FADD);
   EXPECT_EQ(agx_apple9_vir_src(first, 0), a);
   EXPECT_TRUE(first->srcs[0].abs);
   EXPECT_FALSE(first->srcs[1].abs);
   EXPECT_TRUE(first->srcs[0].neg);
   EXPECT_TRUE(first->srcs[1].neg);
   const auto *second = agx_apple9_definition(&p, y);
   EXPECT_FALSE(second->srcs[0].neg);
   EXPECT_TRUE(second->srcs[1].neg);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum), 1), y);
}

TEST_F(Apple9Optimization, SelectsOnlyExactlyRepresentableFloatImmediates)
{
   auto a = agx_apple9_vir_emit_entry_reg(&p, 4);
   for (uint32_t value : {0u, 0x80000000u, 0x3fa00000u, 0xbfa00000u,
                          0x3f800001u, 0x7f800000u, 0x7fc00000u}) {
      uint32_t src[] = {a, imm(value)};
      auto result = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMUL, src, 2, 0);
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      ASSERT_TRUE(agx_apple9_analyze_uses(&p));
      const auto *I = agx_apple9_definition(&p, result);
      bool exact = (value & 0x7fffffffu) == 0 ||
                   (value & 0x7fffffffu) == 0x3fa00000u;
      EXPECT_EQ(I->op, exact ? AGX_APPLE9_VIR_FMUL_IMM : AGX_APPLE9_VIR_FMUL);
      if (exact) {
         EXPECT_EQ(I->immediate, value);
      }
   }
}

TEST(Apple9Packer, FloatAbsoluteMultiplyAndAddHaveDifferentLengths)
{
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_FADD;
   I.dst = a9_dst_gpr(95, 1);
   I.srcs[0] = a9_neg(a9_abs(a9_gpr(80)));
   I.srcs[1] = a9_neg(a9_abs(a9_gpr(64)));
   I.nr_srcs = 2;
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
   const uint8_t add[] = {0xf9,0xa1,0x64,0x81,0x02,0x1d,0x02,0x00,0x03,0x00};
   ASSERT_EQ(packed.length, sizeof(add));
   EXPECT_EQ(memcmp(packed.bytes, add, sizeof(add)), 0);
   I.op = AGX_APPLE9_VIR_FMUL;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
   const uint8_t mul[] = {0xf9,0xa1,0x65,0x81,0x02,0x1d,0x02,0x00,0x03,0x00,0x00,0x00};
   ASSERT_EQ(packed.length, sizeof(mul));
   EXPECT_EQ(memcmp(packed.bytes, mul, sizeof(mul)), 0);
   I.op = AGX_APPLE9_VIR_FMA;
   I.srcs[1] = a9_abs(a9_gpr(64));
   I.srcs[2] = a9_neg(a9_abs(a9_gpr(32)));
   I.nr_srcs = 3;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
   const uint8_t fma[] = {0xf9,0xa1,0x66,0x81,0x1b,0xc0,0x02,0x1d,0x00,0x00,0x03,0x00};
   ASSERT_EQ(packed.length, sizeof(fma));
   EXPECT_EQ(memcmp(packed.bytes, fma, sizeof(fma)), 0);
}

TEST(Apple9Packer, FloatSelectModifierFieldsAreIndependent)
{
   for (unsigned abs = 0; abs < 16; ++abs) {
      for (unsigned neg = 0; neg < 16; neg += 2) {
         agx_apple9_vir_instr I = {};
         I.op = AGX_APPLE9_VIR_SELECT;
         I.dst = a9_dst_gpr(95, 1);
         I.nr_srcs = 4;
         for (unsigned s = 0; s < 4; ++s) {
            I.srcs[s] = a9_kill(a9_gpr(64 + s));
            I.srcs[s].abs = !!(abs & (1u << s));
            I.srcs[s].neg = !!(neg & (1u << s));
         }
         I.immediate = AGX_APPLE9_SELECT_FLT;
         agx_apple9_packed_instruction packed;
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
         EXPECT_EQ((packed.bytes[4] >> 3) & 3, ((abs >> 2) & 1) | (neg & 4 ? 2 : 0));
         EXPECT_EQ((packed.bytes[8] >> 3) & 3, ((abs >> 3) & 1) | (neg & 8 ? 2 : 0));
         EXPECT_EQ(bool(packed.bytes[7] & 8), bool(neg & 2));
         if (abs & 3) {
            EXPECT_EQ(packed.bytes[12] & 3, abs & 3);
         }
      }
   }
}

TEST(Apple9Packer, ExtendedSelectWaitSkipsTheFourthSourceDescriptor)
{
   const uint8_t low[] = {0, 1, 2, 4, 0, 0, 0};
   const uint8_t high[] = {0, 0, 0, 0, 1, 2, 4};
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_SELECT;
   I.dst = a9_dst_gpr(95, 1);
   I.nr_srcs = 4;
   I.srcs[0] = a9_abs(a9_gpr(64));
   for (unsigned s = 1; s < 4; ++s)
      I.srcs[s] = a9_neg(a9_abs(a9_gpr(64 + s)));
   I.immediate = AGX_APPLE9_SELECT_FLT;
   for (unsigned slot = 0; slot <= 6; ++slot) {
      I.scoreboard_slot = (agx_apple9_scoreboard_slot)slot;
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
      EXPECT_EQ(packed.bytes[7] >> 5, low[slot]);
      EXPECT_EQ(packed.bytes[11] >> 5, high[slot]);
      EXPECT_EQ(packed.bytes[9], 0x86);
      EXPECT_EQ(packed.bytes[12], 3);
   }
}

TEST(Apple9Packer, ExtendedFloatDependenciesAreSplitMasks)
{
   /* A distinct pending load on each of the six slots, with stale GPR and
    * destination canaries, distinguishes these masks from the compact
    * forms' three-bit slot index. Saturation and source modifiers survive. */
   const uint8_t low[] = {0, 1, 2, 4, 0, 0, 0};
   const uint8_t high[] = {0, 0, 0, 0, 1, 2, 4};
   const struct {
      const char *name;
      agx_apple9_vir_opcode op;
      uint8_t nr_srcs, src_abs_mask, src_neg_mask;
   } cases[] = {
      {"fadd_imm_ext", AGX_APPLE9_VIR_FADD_IMM, 1, 0, 0},
      {"fadd_neg_ext", AGX_APPLE9_VIR_FADD, 2, 0, 1},
      {"fadd_abs_ext", AGX_APPLE9_VIR_FADD, 2, 1, 0},
      {"fmul_abs_ext", AGX_APPLE9_VIR_FMUL, 2, 1, 0},
      {"fma_sat_ext", AGX_APPLE9_VIR_FMA, 3, 0, 0},
      {"fma_abs_ext", AGX_APPLE9_VIR_FMA, 3, 1, 0},
   };
   const uint8_t src_gprs[] = {64, 80, 32};
   for (const auto &c : cases) {
      bool fma = c.op == AGX_APPLE9_VIR_FMA;
      agx_apple9_vir_instr I = {};
      I.op = c.op;
      I.nr_srcs = c.nr_srcs;
      I.dst = a9_dst_gpr(95, 1);
      for (unsigned s = 0; s < c.nr_srcs; ++s) {
         I.srcs[s] = a9_kill(a9_gpr(src_gprs[s]));
         I.srcs[s].abs = !!(c.src_abs_mask & (1u << s));
         I.srcs[s].neg = !!(c.src_neg_mask & (1u << s));
      }
      I.saturate = true;
      for (unsigned slot = 0; slot <= 6; ++slot) {
         SCOPED_TRACE(c.name);
         SCOPED_TRACE(slot);
         I.scoreboard_slot = (agx_apple9_scoreboard_slot)slot;
         agx_apple9_packed_instruction packed;
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
         unsigned first = fma ? 7 : 5;
         EXPECT_EQ(packed.bytes[first] >> 5, low[slot]);
         EXPECT_EQ(packed.bytes[first + 2] >> 5, high[slot]);
         EXPECT_TRUE(packed.bytes[first + 2] & 2);
      }
   }
}

TEST_F(Apple9Optimization, UniformWritesEndUniformReadCseScope)
{
   auto zero = imm(0), value = agx_apple9_vir_emit_entry_reg(&p, 4);
   auto before = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, AGX_APPLE9_GRAPHICS_ROOT_WORDS);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_STORE_UNIFORM, &value, 1, AGX_APPLE9_GRAPHICS_ROOT_WORDS));
   auto after = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, AGX_APPLE9_GRAPHICS_ROOT_WORDS);
   auto result = add(before, after);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *def = agx_apple9_definition(&p, result);
   ASSERT_NE(def, nullptr);
   /* STORE_UNIFORM cleared uniform facts and CSE scope: `before` stays SSA
    * (not inlined or reused), while `after` inlines the post-store uniform. */
   EXPECT_EQ(a9_src_at(def, 0).kind, A9_LOC_SSA);
   EXPECT_EQ(a9_src_at(def, 0).value, before);
   EXPECT_EQ(a9_src_at(def, 1).kind, A9_LOC_UNIFORM);
   EXPECT_EQ(a9_src_at(def, 1).value, AGX_APPLE9_GRAPHICS_ROOT_WORDS);
}

TEST(Apple9Compiler, OversizePreambleFallsBackToOrdinaryMain)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
      &apple9_nir_options, "large_uniform_expression");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   auto u = nir_load_ubo(&b, 3, 32, nir_imm_int(&b, 7), nir_imm_int(&b, 0),
      .align_mul = 16, .range = 16);
   auto x = nir_channel(&b, u, 0), y = nir_channel(&b, u, 1), z = nir_channel(&b, u, 2);
   for (unsigned i = 0; i < AGX_APPLE9_MAX_COMPUTE_PREAMBLE_BYTES / 4 + 1; ++i)
      x = nir_ffma(&b, x, y, z);
   auto gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_store_ssbo(&b, nir_ixor(&b, x, gid), nir_imm_int(&b, 0),
                  nir_imul_imm(&b, gid, 4), .align_mul = 4);
   agx_shader_part compiled = {};
   agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason)) << reason;
   EXPECT_EQ(compiled.info.apple9_preamble_size, 0u);
   EXPECT_EQ(profile.preamble_size, 0u);
   EXPECT_GT(compiled.info.main_size, AGX_APPLE9_MAX_COMPUTE_PREAMBLE_BYTES);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST_F(Apple9Optimization, Uniform255SurvivesTrackingAndIntegerSourceFolding)
{
   auto zero = imm(0);
   auto uniform = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 255);
   auto input = agx_apple9_vir_emit_entry_reg(&p, 64);
   uint32_t src[] = {uniform, input};
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR, src, 2, 0));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
   EXPECT_EQ(I->nr_srcs, 2u);
   EXPECT_EQ(I->srcs[0].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(I->srcs[0].value, 255u);
   EXPECT_EQ(I->srcs[1].kind, A9_LOC_SSA);
   EXPECT_EQ(I->srcs[1].value, input);
   EXPECT_EQ(agx_apple9_uses(&p, uniform), nullptr);
}

TEST(Apple9Compiler, IntegerPreambleStoresFuseWithoutAllocatingUniformGprs)
{
   for (auto op : {AGX_APPLE9_VIR_IADD, AGX_APPLE9_VIR_ISUB,
                   AGX_APPLE9_VIR_IMAD, AGX_APPLE9_VIR_IMUL_WIDE}) {
      SCOPED_TRACE(op);
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      uint32_t src[3];
      for (unsigned i = 0; i < 3; ++i)
         src[i] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a0 + (i));
      bool wide = op == AGX_APPLE9_VIR_IMUL_WIDE;
      auto value = wide ? a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, src, 2, true)
         : agx_apple9_vir_emit(&p, op,
              src, op == AGX_APPLE9_VIR_IMAD ? 3 : 2, 0);
      for (unsigned c = 0; c < (wide ? 2u : 1u); ++c) {
         uint32_t v = value + c;
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_STORE_UNIFORM, &v, 1, (wide ? 254 : 255) + c));
      }
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      unsigned stores = 0;
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         auto *I = a9_test_instr(&p, i);
         if (I->op != AGX_APPLE9_VIR_STORE_UNIFORM) continue;
         ++stores;
         EXPECT_EQ(I->u.uni.op, op);
         EXPECT_EQ(I->u.uni.is_signed, wide);
         EXPECT_FALSE(a9_dst_valid(I->dst));
         EXPECT_EQ(I->nr_srcs, op == AGX_APPLE9_VIR_IMAD ? 3 : 2);
         EXPECT_EQ(I->immediate, wide ? 254u : 255u);
      }
      EXPECT_EQ(stores, 1u);
      auto b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
         &apple9_nir_options, "uniform_destination");
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         auto *I = a9_test_instr(&p, i);
         if (I->op != AGX_APPLE9_VIR_STORE_UNIFORM) continue;
         agx_apple9_packed_instruction packed;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(I, &packed, &reason)) << (reason ?: "");
         EXPECT_EQ(packed.bytes[4] & 3, 1);
         EXPECT_EQ((packed.bytes[3] >> 1) | ((packed.bytes[4] & 1) << 7), wide ? 254 : 255);
      }
      ralloc_free(b.shader);
      agx_apple9_vir_finish(&p);
   }
}

TEST(Apple9Packer, UniformPredicateSourcesMatchT8132Probes)
{
   for (bool extended : {false, true}) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_PREDICATE_COMPARE;
      I.u.pred.form = extended ? AGX_APPLE9_PREDICATE_FORM_EXTENDED
                               : AGX_APPLE9_PREDICATE_FORM_SHORT;
      I.dst = a9_dst_none();
      I.nr_srcs = 2;
      I.srcs[0] = a9_kill(a9_gpr(45));
      I.srcs[1] = a9_uni(240);
      I.immediate = extended ? unsigned(AGX_APPLE9_PREDICATE_EXT_FEQ)
                             : unsigned(AGX_APPLE9_PREDICATE_ULT);
      const uint8_t short_bytes[] = {0x0a,0x5b,0x3a,0x61,0x05,0x06};
      const uint8_t long_bytes[] = {0x0a,0x5b,0x3b,0x61,0x06,0,0,0x06,0,0};
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, extended ? 10u : 6u);
      EXPECT_EQ(memcmp(packed.bytes, extended ? long_bytes : short_bytes, packed.length), 0);
   }
}

TEST_F(Apple9Optimization, PredicateUniformSourcesFoldWithoutAResult)
{
   auto zero = imm(0);
   auto u = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 240);
   auto input = agx_apple9_vir_emit_entry_reg(&p, 45);
   uint32_t src[] = {input, u};
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_PREDICATE_COMPARE, src, 2, AGX_APPLE9_PREDICATE_ULT));
   auto *predicate = agx_apple9_last_instr(&p);
   a9_test_set_output(&p, zero);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   EXPECT_EQ(predicate->nr_srcs, 2u);
   EXPECT_EQ(predicate->srcs[0].kind, A9_LOC_SSA);
   EXPECT_EQ(predicate->srcs[0].value, input);
   EXPECT_EQ(predicate->srcs[1].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(predicate->srcs[1].value, 240u);
}

TEST(Apple9Packer, UniformShiftsMatchT8132Probes)
{
   const struct {
      agx_apple9_vir_opcode op;
      unsigned slot, variable, gpr;
      uint8_t bytes[12];
      unsigned size;
   } cases[] = {
      {AGX_APPLE9_VIR_ISHR, 0, 0, 42, {0xa7,0x01,0x54,0x50,0x02,0xc0,0x17,0x78,0x42,0x00}, 10},
      {AGX_APPLE9_VIR_ISHR, 0, 1, 42, {0xa7,0x01,0x54,0x50,0x02,0xc0,0x53,0xd9,0xc2,0x00}, 10},
      {AGX_APPLE9_VIR_ISHR, 1, 1, 45, {0xa7,0x01,0x54,0x50,0x02,0xb4,0x80,0xdf,0x62,0x00}, 10},
      {AGX_APPLE9_VIR_USHR, 0, 0, 42, {0xa7,0x00,0x54,0x50,0x02,0xc0,0x17,0x00,0xf0,0x11,0x00,0x00}, 12},
      {AGX_APPLE9_VIR_USHR, 0, 1, 42, {0xa7,0x00,0x54,0x50,0x02,0xc0,0x53,0x01,0xf0,0x13,0x04,0x00}, 12},
      {AGX_APPLE9_VIR_USHR, 1, 1, 45, {0xa7,0x00,0x54,0x50,0x02,0xb4,0x80,0x07,0xf0,0x13,0x01,0x00}, 12},
      {AGX_APPLE9_VIR_ISHL, 0, 0, 42, {0x27,0x00,0x54,0x50,0x02,0xc0,0x17,0x00,0xf0,0x11,0x00,0x00}, 12},
      {AGX_APPLE9_VIR_ISHL, 0, 1, 42, {0x27,0x00,0x54,0x50,0x02,0xc0,0x53,0x01,0xf0,0x13,0x04,0x00}, 12},
      {AGX_APPLE9_VIR_ISHL, 1, 1, 45, {0x27,0x00,0x54,0x50,0x02,0xb4,0x80,0x07,0xf0,0x13,0x01,0x00}, 12},
   };
   for (const auto &c : cases) {
      agx_apple9_vir_instr I = {};
      I.op = c.op;
      I.dst = a9_dst_gpr(40, 1);
      I.nr_srcs = c.variable ? 2 : 1;
      I.immediate = c.variable ? 0 : 5;
      if (c.variable) {
         I.srcs[c.slot] = a9_uni(240);
         I.srcs[c.slot ^ 1] = a9_kill(a9_gpr(c.gpr));
      } else {
         I.srcs[0] = a9_uni(240);
      }
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, c.size);
      EXPECT_EQ(memcmp(packed.bytes, c.bytes, c.size), 0);
   }
}

TEST_F(Apple9Optimization, UniformShiftAmountPreservesRegisterForm)
{
   auto zero = imm(0);
   auto amount = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 240);
   auto input = agx_apple9_vir_emit_entry_reg(&p, 45);
   uint32_t src[] = {input, amount};
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_USHR, src, 2, 0));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(I, nullptr);
   EXPECT_EQ(I->nr_srcs, 2u);
   EXPECT_EQ(I->srcs[0].kind, A9_LOC_SSA);
   EXPECT_EQ(I->srcs[1].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(I->srcs[1].value, 240u);
   EXPECT_EQ(I->op, AGX_APPLE9_VIR_USHR);
}

TEST(Apple9Packer, UniformConversionsMatchT8132Probes)
{
   const struct {
      agx_apple9_vir_opcode op;
      uint8_t bytes[10];
      unsigned size;
   } cases[] = {
      {AGX_APPLE9_VIR_I2F32, {0xa7,0x07,0x54,0x50,0x03,0xc0,0xaf,0x40}, 8},
      {AGX_APPLE9_VIR_U2F32, {0xa7,0x07,0x54,0x50,0x03,0xc0,0xaf,0x00}, 8},
      {AGX_APPLE9_VIR_F2I32, {0x27,0x07,0x54,0x50,0x03,0xc0,0xb7,0x40,0x03,0x00}, 10},
      {AGX_APPLE9_VIR_F2U32, {0x27,0x07,0x54,0x50,0x03,0xc0,0xb7,0x00,0x02,0x00}, 10},
   };
   for (const auto &c : cases) {
      agx_apple9_vir_instr I = {};
      I.op = c.op;
      I.dst = a9_dst_gpr(40, 1);
      I.nr_srcs = 1;
      I.srcs[0] = a9_uni(240);
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, c.size);
      EXPECT_EQ(memcmp(packed.bytes, c.bytes, c.size), 0);
      I.srcs[0] = a9_uni(256);
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, &packed, &reason));
   }
}

TEST_F(Apple9Optimization, UniformConversionRemovesGprImport)
{
   auto zero = imm(0);
   auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 240);
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_U2F32, &input, 1, 0));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(I, nullptr);
   EXPECT_EQ(I->nr_srcs, 1u);
   EXPECT_EQ(I->srcs[0].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(I->srcs[0].value, 240u);
}
TEST(Apple9Packer, UniformBitUnaryMatchT8132Probes)
{
   const struct {
      agx_apple9_vir_opcode op;
      uint8_t bytes[10];
      unsigned size;
   } cases[] = {
      {AGX_APPLE9_VIR_BIT_COUNT, {0x27,0x05,0x54,0x50,0x03,0xc0,0xdf,0x00}, 8},
      {AGX_APPLE9_VIR_BIT_REVERSE, {0xa7,0x04,0x54,0x50,0x02,0xc0,0x5f,0x00}, 8},
      {AGX_APPLE9_VIR_UFIND_MSB, {0xa7,0x05,0x54,0x50,0x02,0xc0,0x5f,0x00}, 8},
   };
   for (const auto &c : cases) {
      agx_apple9_vir_instr I = {};
      I.op = c.op;
      I.dst = a9_dst_gpr(40, 1);
      I.nr_srcs = 1;
      I.srcs[0] = a9_uni(240);
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, c.size);
      EXPECT_EQ(memcmp(packed.bytes, c.bytes, c.size), 0);
      I.srcs[0] = a9_uni(256);
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, &packed, &reason));
   }
}

TEST_F(Apple9Optimization, UniformBitUnaryRemovesGprImport)
{
   auto zero = imm(0);
   auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 240);
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_BIT_REVERSE, &input, 1, 0));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(I, nullptr);
   EXPECT_EQ(I->nr_srcs, 1u);
   EXPECT_EQ(I->srcs[0].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(I->srcs[0].value, 240u);
}
TEST(Apple9Packer, UniformFloatSpecialMatchT8132Probes)
{
   const struct {
      agx_apple9_vir_opcode op;
      uint8_t bytes[10];
      unsigned size;
   } cases[] = {
      {AGX_APPLE9_VIR_FFLOOR, {0x2f,0x00,0x54,0x50,0x02,0xc0,0xb3,0x00,0x02,0x00}, 10},
      {AGX_APPLE9_VIR_FCEIL, {0x2f,0x00,0x54,0x50,0x02,0xc0,0xb3,0x00,0x04,0x00}, 10},
      {AGX_APPLE9_VIR_FTRUNC, {0x2f,0x00,0x54,0x50,0x02,0xc0,0xb3,0x00,0x06,0x00}, 10},
      {AGX_APPLE9_VIR_FROUND_EVEN, {0x2f,0x00,0x54,0x50,0x02,0xc0,0xb3,0x00,0x00,0x00}, 10},
      {AGX_APPLE9_VIR_FRSQ, {0xaf,0x01,0x54,0x50,0x02,0xc0,0xb3,0x00,0x00,0x00}, 10},
      {AGX_APPLE9_VIR_FEXP2, {0xaf,0x02,0x54,0x50,0x02,0xc0,0xb3,0x00,0x00,0x00}, 10},
      {AGX_APPLE9_VIR_FLOG2, {0x2f,0x02,0x54,0x50,0x02,0xc0,0xb3,0x00,0x00,0x00}, 10},
   };
   for (const auto &c : cases) {
      agx_apple9_vir_instr I = {};
      I.op = c.op;
      I.dst = a9_dst_gpr(40, 1);
      I.nr_srcs = 1;
      I.immediate = 2;
      I.srcs[0] = a9_uni(240);
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, c.size);
      EXPECT_EQ(memcmp(packed.bytes, c.bytes, c.size), 0);
      I.srcs[0] = a9_uni(256);
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, &packed, &reason));
   }
}

TEST_F(Apple9Optimization, UniformFloatSpecialRemovesGprImport)
{
   auto zero = imm(0);
   auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 240);
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FLOG2, &input, 1, 2));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(I, nullptr);
   EXPECT_EQ(I->nr_srcs, 1u);
   EXPECT_EQ(I->srcs[0].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(I->srcs[0].value, 240u);
   agx_apple9_vir_instr phys_I = *I;
   phys_I.dst = a9_dst_gpr(0, 1);
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&phys_I, &packed, &reason)) << (reason ?: "");
   EXPECT_EQ(packed.length, 10u);
}

TEST_F(Apple9Optimization, ReciprocalDoesNotFoldUnvalidatedUniformSource)
{
   auto zero = imm(0);
   auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 240);
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRCP, &input, 1, 2));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(I, nullptr);
   EXPECT_EQ(I->nr_srcs, 1u);
   EXPECT_EQ(I->srcs[0].kind, A9_LOC_SSA);
   EXPECT_EQ(I->op, AGX_APPLE9_VIR_FRCP);

   agx_apple9_vir_instr invalid = *I;
   invalid.dst = a9_dst_gpr(40, 1);
   invalid.nr_srcs = 1;
   invalid.srcs[0] = a9_uni(240);
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&invalid, &packed, &reason));
}


TEST_F(Apple9Optimization, ImmutableUniformImportsFoldAcrossBlocksAndMasks)
{
   auto zero = imm(0);
   auto uniform = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 240);
   auto input = agx_apple9_vir_emit_entry_reg(&p, 4);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_ELSE, nullptr, 0, 0));
   auto after_mask = add(input, uniform);
   agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
   auto after_block = add(input, uniform);
   a9_test_set_output(&p, add(after_mask, after_block));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   for (auto value : {after_mask, after_block}) {
      const auto *I = agx_apple9_definition(&p, value);
      ASSERT_NE(I, nullptr);
      EXPECT_EQ(I->nr_srcs, 2u);
      EXPECT_EQ(I->srcs[0].kind, A9_LOC_SSA);
      EXPECT_EQ(I->srcs[1].kind, A9_LOC_UNIFORM);
      EXPECT_EQ(I->srcs[1].value, 240u);
   }
   /* Register expressions remain scoped to their original active lanes. */
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, a9_test_output(&p)), 0), after_mask);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, a9_test_output(&p)), 1), after_block);
}

TEST_F(Apple9Optimization, MutableUniformWindowKeepsCrossBlockImportsInGprs)
{
   auto zero = imm(0);
   auto uniform = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, &zero, 1, 240);
   auto input = agx_apple9_vir_emit_entry_reg(&p, 4);
   agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
   a9_test_set_output(&p, add(input, uniform));
   /* A later write can reach earlier blocks through a loop backedge. */
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_STORE_UNIFORM, &input, 1, 240));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(I, nullptr);
   EXPECT_EQ(I->nr_srcs, 2u);
   EXPECT_EQ(I->srcs[0].kind, A9_LOC_SSA);
   EXPECT_EQ(I->srcs[1].kind, A9_LOC_SSA);
}

TEST_F(Apple9Optimization, SelectXorSwapsComplementaryArmsAndKeepsOtherUses)
{
   for (uint32_t mask : {1u, 0xffffffffu}) {
      for (bool uniform_compare : {false, true}) {
         agx_apple9_vir_finish(&p);
         agx_apple9_vir_init(&p);
         auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a0);
         auto zero = imm(0), one = imm(mask);
         auto compare = uniform_compare ? agx_apple9_vir_emit(&p,
            AGX_APPLE9_VIR_IOR_UNIFORM,
            &zero, 1, 241) : imm(17);
         uint32_t selected[] = {input, compare, one, zero};
         auto original = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, selected, 4, AGX_APPLE9_SELECT_ULT);
         uint32_t inverted[] = {one, original};
         auto result = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR, inverted, 2, 0);
         a9_test_set_output(&p, add(original, result));
         ASSERT_TRUE(agx_apple9_optimize_vir(&p));
         ASSERT_TRUE(agx_apple9_analyze_uses(&p));
         auto S = agx_apple9_definition(&p, original);
         auto R = agx_apple9_definition(&p, result);
         ASSERT_EQ(S->op, AGX_APPLE9_VIR_SELECT);
         ASSERT_EQ(R->op, AGX_APPLE9_VIR_SELECT);
         EXPECT_EQ(R->nr_srcs, 4u);
         if (uniform_compare) {
            EXPECT_EQ(R->srcs[1].kind, A9_LOC_UNIFORM);
            EXPECT_EQ(R->srcs[1].value, 241u);
         } else {
            EXPECT_NE(R->srcs[1].kind, A9_LOC_UNIFORM);
         }
         EXPECT_EQ(agx_apple9_vir_src(R, 0), input);
         /* An arm is an 8-bit literal or an SSA source at its logical slot. */
         auto arm = [&](const agx_apple9_vir_instr *I, unsigned k) {
            const struct a9_src s = I->srcs[2 + k];
            if (s.kind == A9_LOC_IMM)
               return s.value;
            EXPECT_EQ(s.kind, A9_LOC_SSA);
            auto D = agx_apple9_definition(&p, s.value);
            EXPECT_EQ(D->op, AGX_APPLE9_VIR_IMM);
            return D->immediate;
         };
         for (unsigned x : {0u, 16u, 17u, 18u, 0xffffffffu}) {
            unsigned branch = x < 17 ? 0 : 1;
            EXPECT_EQ(arm(R, branch), arm(S, branch) ^ mask);
            EXPECT_EQ(arm(S, branch), branch ? 0u : mask);
         }
      }
   }
}

TEST_F(Apple9Optimization, MinMaxCommutesOnlyNonzeroLiteralsIntoOperandB)
{
   /* G16 min/max returns operand B for zeros of opposite sign, so a zero
    * literal written as operand A must not move to B (hardware probe:
    * max(+0, -0) is -0). Other literals tie only with equal bits. */
   for (uint32_t literal : {0x00000000u, 0x80000000u, 0x3f800000u}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a0);
      uint32_t sources[] = {imm(literal), input};
      a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMAX, sources, 2, 0));
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      const auto *I = agx_apple9_definition(&p, a9_test_output(&p));
      ASSERT_EQ(I->op, AGX_APPLE9_VIR_FMAX);
      ASSERT_EQ(I->nr_srcs, 2u);
      if (literal & 0x7fffffffu) {
         EXPECT_EQ(I->srcs[0].kind, A9_LOC_SSA);
         EXPECT_EQ(I->srcs[0].value, input);
         EXPECT_EQ(I->srcs[1].kind, A9_LOC_IMM);
         EXPECT_EQ(I->srcs[1].value, literal);
      } else {
         EXPECT_EQ(I->srcs[0].kind, A9_LOC_SSA);
         EXPECT_EQ(I->srcs[1].kind, A9_LOC_SSA);
         EXPECT_EQ(I->srcs[1].value, input);
      }
   }
}

TEST_F(Apple9Optimization, CompareLiteralKeepsEqualitySelectsSymmetric)
{
   /* Integer equality is ILT with the equality bit; IGT with the bit is not
    * equality. A constant operand A of an equality select moves to B with
    * the condition unchanged (dEQP-VK.subgroups.builtin_mask_var.
    * framebuffer.subgroupeqmask_geometry failed when it became IGT). An
    * ordered relation with the bit does not commute. */
   for (uint32_t condition : {(uint32_t)(AGX_APPLE9_SELECT_ILT | AGX_APPLE9_SELECT_EQUALITY),
                              (uint32_t)(AGX_APPLE9_SELECT_FGT | AGX_APPLE9_SELECT_EQUALITY)}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a0);
      auto other = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a0 + (1));
      uint32_t sources[] = {imm(5), input, input, other};
      a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, sources, 4, condition));
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      const auto *S = agx_apple9_definition(&p, a9_test_output(&p));
      ASSERT_EQ(S->op, AGX_APPLE9_VIR_SELECT);
      ASSERT_EQ(S->nr_srcs, 4u);
      if ((condition & 0xff) == AGX_APPLE9_SELECT_ILT) {
         EXPECT_EQ(S->immediate, condition);
         EXPECT_EQ(S->srcs[0].kind, A9_LOC_SSA);
         EXPECT_EQ(S->srcs[0].value, input);
         EXPECT_EQ(S->srcs[1].kind, A9_LOC_IMM);
         EXPECT_EQ(S->srcs[1].value, 5u);
      } else {
         EXPECT_EQ(S->immediate, condition);
         EXPECT_NE(S->srcs[0].kind, A9_LOC_IMM);
         EXPECT_NE(S->srcs[1].kind, A9_LOC_IMM);
      }
   }
}

TEST_F(Apple9Optimization, SelectXorKeepsNoncomplementaryArms)
{
   auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10a0);
   uint32_t selected[] = {input, imm(17), imm(0), imm(3)};
   auto original = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT, selected, 4, AGX_APPLE9_SELECT_ULT);
   uint32_t inverted[] = {original, imm(1)};
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR, inverted, 2, 0));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_definition(&p, a9_test_output(&p))->op, AGX_APPLE9_VIR_IXOR);
}

TEST_F(Apple9Optimization, CseDeduplicatesIterAndCubeRespectingControlFlow)
{
   auto x = agx_apple9_vir_emit_entry_reg(&p, 0);
   auto y = agx_apple9_vir_emit_entry_reg(&p, 1);
   auto z = agx_apple9_vir_emit_entry_reg(&p, 2);
   uint32_t xyz[] = {x, y, z};

   /* Duplicate VIR_ITER in the same block CSEs; across EXEC_MASK_PUSH it does not. */
   auto it0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ITER,
                                  nullptr, 0, 0);
   auto it1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ITER,
                                  nullptr, 0, 0);
   /* Duplicate VIR_CUBE (both 2-comp imm=0 and 1-comp imm=1) CSE in-block. */
   auto c0a = a9_tuple(&p, AGX_APPLE9_VIR_CUBE, 2, xyz, 3, 0);
   auto c0b = a9_tuple(&p, AGX_APPLE9_VIR_CUBE, 2, xyz, 3, 0);
   auto c1a = a9_alu3(&p, AGX_APPLE9_VIR_CUBE, xyz[0], xyz[1], xyz[2], 1);
   auto c1b = a9_alu3(&p, AGX_APPLE9_VIR_CUBE, xyz[0], xyz[1], xyz[2], 1);

   uint32_t s_it[] = {it0, it1};
   auto sum_it = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, s_it, 2, 0);
   uint32_t s_c0[] = {c0a + 1, c0b + 1};
   auto sum_c0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, s_c0, 2, 0);
   uint32_t s_c1[] = {c1a, c1b};
   auto sum_c1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, s_c1, 2, 0);

   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_PUSH, nullptr, 0, AGX_APPLE9_EXEC_MASK_SOURCE(0)));
   auto it_after = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ITER, nullptr, 0, 0);
   auto c1_after = a9_alu3(&p, AGX_APPLE9_VIR_CUBE, xyz[0], xyz[1], xyz[2], 1);
   uint32_t s_cf[] = {it_after, c1_after};
   auto sum_cf = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, s_cf, 2, 0);
   uint32_t s_all0[] = {sum_it, sum_c0};
   auto t0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, s_all0, 2, 0);
   uint32_t s_all1[] = {sum_c1, sum_cf};
   auto t1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, s_all1, 2, 0);
   uint32_t s_out[] = {t0, t1};
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, s_out, 2, 0));

   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum_it), 0), it0);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum_it), 1), it0);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum_c0), 0), c0a + 1);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum_c0), 1), c0a + 1);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum_c1), 0), c1a);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum_c1), 1), c1a);
   /* Across EXEC_MASK_PUSH, CSE must NOT reuse pre-mask definitions. */
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum_cf), 0), it_after);
   EXPECT_EQ(agx_apple9_vir_src(agx_apple9_definition(&p, sum_cf), 1), c1_after);
}

TEST_F(Apple9Optimization, FoldSaturateDoesNotCrossStoreUniform)
{
   /* P0-C2: x = FADD(v, u7); STORE_UNIFORM u7 = new; y = FSAT(x).
    * fold_saturate must NOT move FADD past STORE_UNIFORM u7. */
   auto v = agx_apple9_vir_emit_entry_reg(&p, 0);
   auto new_u = agx_apple9_vir_emit_entry_reg(&p, 1);
   auto u7 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, nullptr, 0, 7);
   uint32_t add_srcs[] = {v, u7};
   auto x = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, add_srcs, 2, 0);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_STORE_UNIFORM, &new_u, 1,
      7));
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSAT, &x,
                                  1, 0));

   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *out_ins = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(out_ins, nullptr);
   /* Output must stay a separate clamping FADD_IMM(x, 0) rather than relocating
    * FADD(v, u7) after STORE_UNIFORM u7! */
   EXPECT_EQ(out_ins->op, AGX_APPLE9_VIR_FADD_IMM);
   EXPECT_TRUE(out_ins->saturate);
   EXPECT_FALSE(a9_instr_has_inline_srcs(out_ins));
}

TEST_F(Apple9Optimization, Fp32SignFoldDoesNotCorruptHalfSource)
{
   /* P0-C3: After pass 1 folds UNPACK_HALF into FADD (srcs[0].half = 1),
    * pass 2 (triggered by constants) must NOT fold IXOR 0x80000000 on the
    * packed 32-bit word into srcs[0].neg on the low FP16 half. */
   auto raw = agx_apple9_vir_emit_entry_reg(&p, 0);
   auto other = agx_apple9_vir_emit_entry_reg(&p, 1);
   auto sign_mask = imm(0x80000000u);
   uint32_t xor_srcs[] = {raw, sign_mask};
   auto flipped = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR, xor_srcs,
                                      2, 0);
   auto unpacked = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UNPACK_HALF, &flipped,
                                       1, 0);
   uint32_t add_srcs[] = {unpacked, other};
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, add_srcs, 2,
                                  0));

   agx_apple9_uniform_constants constants = {};
   constants.base = 4;
   constants.count = 1;
   constants.values[0] = 0x3f800000u;
   ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, &constants));

   const auto *add = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(add, nullptr);
   EXPECT_EQ(add->op, AGX_APPLE9_VIR_FADD);
   EXPECT_TRUE(add->srcs[0].half);
   EXPECT_FALSE(add->srcs[1].half);
   EXPECT_FALSE(add->srcs[0].neg);
   EXPECT_FALSE(add->srcs[1].neg);
   EXPECT_EQ(agx_apple9_vir_src(add, 0), flipped);
}

TEST_F(Apple9Optimization, UniformInliningSkipsHalfSelectedSource)
{
   /* P0-C4: Constant uniform table must NOT inline a uniform into a slot that
    * already has half set (uniform + half is illegal). */
   auto other = agx_apple9_vir_emit_entry_reg(&p, 0);
   auto packed_half = imm(0x3c003c00u);
   auto unpacked = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UNPACK_HALF,
                                       &packed_half, 1, 0);
   uint32_t add_srcs[] = {unpacked, other};
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, add_srcs, 2,
                                  0));

   agx_apple9_uniform_constants constants = {};
   constants.base = 4;
   constants.count = 1;
   constants.values[0] = 0x3c003c00u;
   ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, &constants));

   const auto *add = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(add, nullptr);
   for (unsigned s = 0; s < add->nr_srcs; ++s) {
      EXPECT_FALSE(add->srcs[s].kind == A9_LOC_UNIFORM && add->srcs[s].half);
   }
   /* Also verify the resulting instruction actually packs cleanly. */
   const char *reason = nullptr;
   agx_apple9_packed_instruction packed = {};
   agx_apple9_vir_instr phys_add = *add;
   if (a9_dst_is_ssa(phys_add.dst)) {
      phys_add.dst.kind = A9_LOC_GPR;
      phys_add.dst.value %= 32;
   }
   for (unsigned s = 0; s < phys_add.nr_srcs; ++s) {
      if (a9_src_is_ssa(phys_add.srcs[s])) {
         phys_add.srcs[s].kind = A9_LOC_GPR;
         phys_add.srcs[s].value %= 32;
      }
   }
   EXPECT_TRUE(agx_apple9_pack_vir_instruction(&phys_add, &packed, &reason))
      << (reason ?: "");
}

TEST_F(Apple9Optimization, FoldUniformStoresRejectsHalfAndHiMasks)
{
   /* P0-C5: fold_uniform_stores must NOT drop half / hi modifiers when
    * fusing an integer ALU into STORE_UNIFORM. */
   auto a = agx_apple9_vir_emit_entry_reg(&p, 0);
   auto b = agx_apple9_vir_emit_entry_reg(&p, 1);
   uint32_t srcs[] = {a, b};
   auto sum = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD, srcs, 2, 0);
   auto *add = agx_apple9_last_instr(&p);
   add->srcs[0].half = 1;
   add->srcs[0].hi = 1;
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_STORE_UNIFORM, &sum, 1,
      4));
   auto *store = agx_apple9_last_instr(&p);

   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   EXPECT_EQ(store->op, AGX_APPLE9_VIR_STORE_UNIFORM);
   EXPECT_EQ(store->u.uni.op, 0u);
   EXPECT_EQ(store->nr_srcs, 1u);
}

TEST_F(Apple9Optimization, SinglePassConstantsPreferMinifloatAndCommuteFma)
{
   /* P1-6: single-pass agx_apple9_optimize_vir_with_constants prefers
    * encodable minifloat literals over constant-table uniforms and commutes
    * FMA(minifloat_imm, uniform_const, acc) -> FMA(uniform_const, minifloat_imm, acc). */
   auto acc = agx_apple9_vir_emit_entry_reg(&p, 0);
   auto lit_one = imm(0x3f800000u);      /* 1.0f: encodable minifloat */
   auto non_lit = imm(0x40490fdbu);      /* pi: only in constant table */
   uint32_t srcs[] = {lit_one, non_lit, acc};
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMA, srcs, 3, 0));

   struct agx_apple9_uniform_constants constants = {};
   constants.base = 12;
   constants.count = 2;
   constants.values[0] = 0x3f800000u; /* 1.0f also present in constant table */
   constants.values[1] = 0x40490fdbu; /* pi in u13 */
   ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, &constants));

   const auto *fma = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(fma, nullptr);
   /* Slot 0 gets u13 (pi), slot 1 gets immediate 1.0f, slot 2 stays GPR acc. */
   EXPECT_EQ(fma->nr_srcs, 3u);
   EXPECT_EQ(fma->srcs[0].kind, A9_LOC_UNIFORM);
   EXPECT_EQ(fma->srcs[0].value, 13u);
   EXPECT_EQ(fma->srcs[1].kind, A9_LOC_IMM);
   EXPECT_EQ(fma->srcs[1].value, 0x3f800000u);
   EXPECT_EQ(fma->srcs[2].kind, A9_LOC_SSA);
   EXPECT_EQ(fma->srcs[2].value, acc);
}

TEST_F(Apple9Optimization, SinglePassUniformSignMaskStillFoldsToNegate)
{
   /* When 0x80000000 is in the constant table, single-pass optimization turns
    * IXOR(x, 0x80000000) into a 1-src uniform IXOR before visiting FADD;
    * select_float_sources must still fold it into FADD's negate modifier. */
   auto x = agx_apple9_vir_emit_entry_reg(&p, 0);
   auto y = agx_apple9_vir_emit_entry_reg(&p, 1);
   auto sign_bit = imm(0x80000000u);
   uint32_t xor_srcs[] = {x, sign_bit};
   auto neg_x = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR, xor_srcs, 2, 0);
   uint32_t add_srcs[] = {neg_x, y};
   a9_test_set_output(&p, agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, add_srcs, 2, 0));

   struct agx_apple9_uniform_constants constants = {};
   constants.base = 10;
   constants.count = 1;
   constants.values[0] = 0x80000000u;
   ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, &constants));

   const auto *fadd = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(fadd, nullptr);
   EXPECT_TRUE(fadd->srcs[0].neg);
   EXPECT_FALSE(fadd->srcs[1].neg);
   EXPECT_EQ(fadd->nr_srcs, 2u);
   EXPECT_EQ(agx_apple9_vir_src(fadd, 0), x);
   EXPECT_EQ(agx_apple9_vir_src(fadd, 1), y);
}

TEST_F(Apple9Optimization, VirInstrTaggedUnionContract)
{
   EXPECT_EQ(sizeof(struct a9_src), 8u);
   EXPECT_EQ(sizeof(struct a9_dst), 8u);
   EXPECT_EQ(sizeof(union agx_apple9_vir_extra), 16u);
   EXPECT_EQ(sizeof(struct agx_apple9_vir_instr), 80u);

   /* Inline ALU operands and half-source modifiers live in struct a9_src, so
    * ALU opcodes leave union agx_apple9_vir_extra unused except PREDICATE_COMPARE. */
   const unsigned n = agx_apple9_vir_opcode_count();
   for (unsigned i = 0; i < n; ++i) {
      const auto op = (enum agx_apple9_vir_opcode)i;
      const struct agx_apple9_vir_opcode_info *info =
         agx_apple9_vir_opcode_info(op);
      ASSERT_NE(info, nullptr);
      const enum agx_apple9_vir_extra_kind kind = agx_apple9_vir_extra_kind(op);
      if (info->inline_uniform_mask || info->inline_immediate_mask ||
          info->half_src_mask) {
         EXPECT_EQ(kind, op == AGX_APPLE9_VIR_PREDICATE_COMPARE
                            ? AGX_APPLE9_VIR_EXTRA_PRED
                            : AGX_APPLE9_VIR_EXTRA_NONE) << info->name;
      }
   }

   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_PREDICATE_COMPARE),
             AGX_APPLE9_VIR_EXTRA_PRED);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_IMAGE_STORE),
             AGX_APPLE9_VIR_EXTRA_TEX);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_BLOCK_IMAGE_STORE),
             AGX_APPLE9_VIR_EXTRA_TEX);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_TEXTURE_SAMPLE),
             AGX_APPLE9_VIR_EXTRA_TEX);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_DEVICE_LOAD),
             AGX_APPLE9_VIR_EXTRA_MEM);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_MESH_CONTROL),
             AGX_APPLE9_VIR_EXTRA_NONE);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_PHI),
             AGX_APPLE9_VIR_EXTRA_NONE);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_JMP_EXEC_NONE),
             AGX_APPLE9_VIR_EXTRA_CF);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_OBJECT_CALL),
             AGX_APPLE9_VIR_EXTRA_CF);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_STORE_UNIFORM),
             AGX_APPLE9_VIR_EXTRA_UNI);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_PUBLICATION_TUPLE),
             AGX_APPLE9_VIR_EXTRA_PUB);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_GET_SR),
             AGX_APPLE9_VIR_EXTRA_SR);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_DEVICE_FENCE),
             AGX_APPLE9_VIR_EXTRA_FENCE);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_TILE_FENCE),
             AGX_APPLE9_VIR_EXTRA_FENCE);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_IMM),
             AGX_APPLE9_VIR_EXTRA_NONE);

   /* Folding an ALU instruction in-place to VIR_IMM must leave u zeroed,
    * even when prior payload bytes were non-zero. */
   auto a = imm(7u), b = imm(9u);
   auto sum = add(a, b);
   auto *sum_ins = agx_apple9_block_last_instr(p.current_block);
   ASSERT_NE(sum_ins, nullptr);
   ASSERT_EQ(sum_ins->dst.value, sum);
   memset(&sum_ins->u, 0xa5, sizeof(sum_ins->u));
   a9_test_set_output(&p, sum);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *def = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(def, nullptr);
   EXPECT_EQ(def->op, AGX_APPLE9_VIR_IMM);
   EXPECT_EQ(def->immediate, 16u);
   const union agx_apple9_vir_extra zero = {};
   EXPECT_EQ(memcmp(&def->u, &zero, sizeof(zero)), 0);

   /* Out-of-range pred.form must not silently truncate before packing. */
   agx_apple9_vir_instr bad_pred = {};
   bad_pred.op = AGX_APPLE9_VIR_PREDICATE_COMPARE;
   bad_pred.dst = a9_dst_none();
   bad_pred.nr_srcs = 2;
   bad_pred.srcs[0] = a9_gpr(0);
   bad_pred.srcs[1] = a9_gpr(1);
   bad_pred.u.pred.form = 4u;
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   EXPECT_EQ(bad_pred.u.pred.form, 4u);
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad_pred, &packed, &reason));

   /* Inactive union tail bytes must not affect agx_apple9_vir_key(). */
   agx_apple9_vir_program k1, k2;
   agx_apple9_vir_init(&k1);
   agx_apple9_vir_init(&k2);
   agx_apple9_vir_emit(&k1, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0);
   agx_apple9_vir_emit(&k2, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0);
   auto *sr1 = agx_apple9_block_last_instr(k1.current_block);
   auto *sr2 = agx_apple9_block_last_instr(k2.current_block);
   ASSERT_NE(sr1, nullptr);
   ASSERT_NE(sr2, nullptr);
   sr1->u.sr.is_16bit = true;
   sr2->u.sr.is_16bit = true;
   uint8_t *raw_u = reinterpret_cast<uint8_t *>(&sr2->u);
   raw_u[sizeof(sr2->u) - 1] = 0xa5u;
   struct util_dynarray d1 = UTIL_DYNARRAY_INIT, d2 = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx_apple9_vir_key(&k1, &d1));
   ASSERT_TRUE(agx_apple9_vir_key(&k2, &d2));
   ASSERT_EQ(d1.size, d2.size);
   EXPECT_EQ(memcmp(d1.data, d2.data, d1.size), 0);
   util_dynarray_fini(&d1);
   util_dynarray_fini(&d2);
   agx_apple9_vir_finish(&k1);
   agx_apple9_vir_finish(&k2);
}

TEST(Apple9Packer, PackerRejectsMismatchedRegisterFile)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* GPR-only instructions must reject A9_LOC_PUB operands. */
   {
      agx_apple9_vir_instr sr = {};
      sr.op = AGX_APPLE9_VIR_GET_SR;
      sr.dst = a9_dst_pub(0, 1);
      sr.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
      sr.immediate = 0x10;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&sr, &packed, &reason));
      sr.dst = a9_dst_gpr(0, 1);
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&sr, &packed, &reason)) << (reason ?: "");
   }
   {
      agx_apple9_vir_instr fma = {};
      fma.op = AGX_APPLE9_VIR_FMA;
      fma.dst = a9_dst_gpr(0, 1);
      fma.nr_srcs = 3;
      fma.srcs[0] = a9_pub(1);
      fma.srcs[1] = a9_gpr(2);
      fma.srcs[2] = a9_gpr(3);
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&fma, &packed, &reason));
      fma.srcs[0] = a9_gpr(1);
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&fma, &packed, &reason)) << (reason ?: "");
      fma.dst = a9_dst_pub(0, 1);
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&fma, &packed, &reason));
   }
   {
      agx_apple9_vir_instr fadd_imm = {};
      fadd_imm.op = AGX_APPLE9_VIR_FADD_IMM;
      fadd_imm.dst = a9_dst_gpr(0, 1);
      fadd_imm.nr_srcs = 1;
      fadd_imm.srcs[0] = a9_pub(1);
      fadd_imm.immediate = 0x3f800000u;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&fadd_imm, &packed, &reason));
      fadd_imm.srcs[0] = a9_gpr(1);
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&fadd_imm, &packed, &reason)) << (reason ?: "");
      fadd_imm.dst = a9_dst_pub(0, 1);
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&fadd_imm, &packed, &reason));
   }
   {
      agx_apple9_vir_instr fmul_imm = {};
      fmul_imm.op = AGX_APPLE9_VIR_FMUL_IMM;
      fmul_imm.dst = a9_dst_pub(0, 1);
      fmul_imm.nr_srcs = 1;
      fmul_imm.srcs[0] = a9_gpr(1);
      fmul_imm.immediate = 0x40000000u;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&fmul_imm, &packed, &reason));
      fmul_imm.dst = a9_dst_gpr(0, 1);
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&fmul_imm, &packed, &reason)) << (reason ?: "");
   }
   {
      agx_apple9_vir_instr su = {};
      su.op = AGX_APPLE9_VIR_STORE_UNIFORM;
      su.dst = a9_dst_none();
      su.nr_srcs = 1;
      su.srcs[0] = a9_pub(2);
      su.immediate = 0;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&su, &packed, &reason));
      su.srcs[0] = a9_gpr(2);
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&su, &packed, &reason)) << (reason ?: "");
   }
   /* PUB-only destinations/sources must reject A9_LOC_GPR operands. */
   {
      agx_apple9_vir_instr pm = {};
      pm.op = AGX_APPLE9_VIR_PUB_MOV;
      pm.dst = a9_dst_gpr(0, 1);
      pm.nr_srcs = 1;
      pm.srcs[0] = a9_gpr(1);
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&pm, &packed, &reason));
      pm.dst = a9_dst_pub(0, 1);
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&pm, &packed, &reason)) << (reason ?: "");
   }
   {
      agx_apple9_vir_instr vs = {};
      vs.op = AGX_APPLE9_VIR_VARY_STORE;
      vs.dst = a9_dst_none();
      vs.nr_srcs = 1;
      vs.srcs[0] = a9_gpr(0);
      vs.immediate = 0;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&vs, &packed, &reason));
      vs.srcs[0] = a9_pub(0);
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&vs, &packed, &reason)) << (reason ?: "");
      /* Side-effect ops must reject fabricated destinations and producer slots. */
      vs.dst = a9_dst_gpr(0, 1);
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&vs, &packed, &reason));
   }
   /* Scalar ops must reject multi-register dst tuples (e.g. FADD_IMM r95, comps=2). */
   {
      agx_apple9_vir_instr fadd_imm = {};
      fadd_imm.op = AGX_APPLE9_VIR_FADD_IMM;
      fadd_imm.dst = a9_dst_gpr(95, 2);
      fadd_imm.nr_srcs = 1;
      fadd_imm.srcs[0] = a9_gpr(1);
      fadd_imm.immediate = 0x3f800000u;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&fadd_imm, &packed, &reason));
      fadd_imm.dst = a9_dst_gpr(0, 2);
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&fadd_imm, &packed, &reason));
   }
   /* Non-producing fixed-byte ops (e.g. HALT) must reject producer_scoreboard_slot. */
   {
      agx_apple9_vir_instr halt = {};
      halt.op = AGX_APPLE9_VIR_HALT;
      halt.dst = a9_dst_none();
      halt.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&halt, &packed, &reason));
      halt.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&halt, &packed, &reason)) << (reason ?: "");
   }
   /* Validator contracts: zero-source indexed DEVICE_LOAD returns false without
    * aborting, and GET_SR_ZEXT16 rejects a non-NONE scoreboard_slot pre-expansion. */
   {
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_DEVICE_LOAD, nullptr, 0, 0));
      auto *dl = agx_apple9_last_instr(&p);
      ASSERT_NE(dl, nullptr);
      dl->dst = a9_dst_gpr(0, 1);
      dl->u.mem.bits = 32;
      dl->u.mem.components = 1;
      dl->u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
      dl->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
      p.dependencies_finalized = true;
      EXPECT_FALSE(agx_apple9_validate_vir_allocation(&p, &reason));
      agx_apple9_vir_finish(&p);
   }
   {
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa4));
      auto *sr = agx_apple9_last_instr(&p);
      ASSERT_NE(sr, nullptr);
      sr->u.sr.is_16bit = true;
      sr->u.sr.zext16 = true;
      sr->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
      sr->dst = a9_dst_gpr(1, 1);
      sr->scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
      p.dependencies_finalized = true;
      EXPECT_FALSE(agx_apple9_validate_vir_allocation(&p, &reason));
      sr->scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
      EXPECT_TRUE(agx_apple9_validate_vir_allocation(&p, &reason)) << (reason ?: "");
      agx_apple9_vir_finish(&p);
   }
   /* Destination bounds check must not wrap on UINT32_MAX (e.g. ENTRY_REG). */
   {
      agx_apple9_vir_instr entry = {};
      entry.op = AGX_APPLE9_VIR_ENTRY_REG;
      entry.dst = a9_dst_gpr(UINT32_MAX, 1);
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&entry, &packed, &reason));
      entry.dst = a9_dst_gpr(0, 1);
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&entry, &packed, &reason)) << (reason ?: "");
   }
   /* Returning DEVICE_ATOMIC must require producer_scoreboard_slot in 1..6. */
   {
      agx_apple9_vir_instr atomic = {};
      atomic.op = AGX_APPLE9_VIR_DEVICE_ATOMIC;
      atomic.dst = a9_dst_gpr(2, 1);
      atomic.nr_srcs = 2;
      atomic.srcs[0] = a9_gpr(0);
      atomic.srcs[1] = a9_gpr(1);
      atomic.u.mem.bits = 32;
      atomic.u.mem.components = 1;
      atomic.u.mem.atomic_op = AGX_APPLE9_ATOMIC_ADD;
      atomic.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&atomic, &packed, &reason));
      atomic.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&atomic, &packed, &reason)) << (reason ?: "");
   }
   /* Pre-fixup OBJECT_CALL must require immediate == 0 and a placed target. */
   {
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      auto *b1 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_OBJECT_CALL, nullptr, 0, 2));
      auto *call = agx_apple9_last_instr(&p);
      ASSERT_NE(call, nullptr);
      call->u.cf.branch_target = b1;
      agx_apple9_block_begin(&p, b1);
      p.dependencies_finalized = true;
      EXPECT_FALSE(agx_apple9_validate_vir_allocation(&p, &reason));
      call->immediate = 0;
      EXPECT_TRUE(agx_apple9_validate_vir_allocation(&p, &reason)) << (reason ?: "");
      agx_apple9_vir_finish(&p);
   }
}
