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
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
         AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, n);
   }
   uint32_t add(uint32_t a, uint32_t b) {
      uint32_t src[] = {a, b};
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD,
         AGX_APPLE9_ENC_INT_ADD_EXTENDED, src, 2, 0);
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
   agx_apple9_vir_set_source(&p, Y, 0, Y->src[1]);
   agx_apple9_vir_set_source(&p, Y, 1, b);
   agx_apple9_vir_set_source(&p, X, 1, a);
   auto incremental = chains();
   agx_apple9_invalidate_uses(&p);
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(incremental, chains());
   EXPECT_EQ(Y->src[0], a);
   EXPECT_EQ(Y->src[1], b);
}

/* A clone has the original's key, owns its instructions and blocks, and
 * redirects internal pointers into itself; a changed field changes the key. */
TEST_F(Apple9Optimization, CloneKeepsKeyAndOwnsPointers)
{
   auto a = imm(1), b = imm(2);
   auto x = add(a, b);
   auto *second = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, second);
   auto y = add(x, a);
   p.output = y;
   a9_test_instr(&p, 2)->completion_consumer = a9_test_instr(&p, 3);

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
   EXPECT_EQ(a9_test_instr(&c, 2)->completion_consumer, a9_test_instr(&c, 3));
   EXPECT_EQ(c.blocks->next, c.last_block);
   EXPECT_EQ(agx_apple9_instr_block(a9_test_instr(&c, 3)), c.last_block);

   a9_test_instr(&c, 3)->immediate ^= 1;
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
   auto shift = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ISHR,
      AGX_APPLE9_ENC_SHIFT_EXTENDED, &negative, 1, 31);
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
   auto uniform = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 4);
   p.output = add(uniform, imm(0xffffffff));
   struct agx_apple9_uniform_constants constants = {};
   constants.base = 10;
   constants.count = 1;
   constants.values[0] = 2;
   ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, &constants));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   /* The -1 addend is subtracted as a literal. */
   const auto *A = agx_apple9_definition(&p, p.output);
   EXPECT_EQ(A->op, AGX_APPLE9_VIR_ISUB);
   EXPECT_EQ(A->alu_src_uniform_mask, 1);
   EXPECT_EQ(A->alu_src_value[0], 4u);
   EXPECT_EQ(A->alu_src_immediate_mask, 2);
   EXPECT_EQ(A->alu_src_value[1], 1u);
   EXPECT_EQ(A->nr_srcs, 0);
}

TEST_F(Apple9Optimization, UniformAndImmediateOperandsLeaveOnlyGprUses)
{
   auto zero = imm(0);
   auto uniform = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 63);
   auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, AGX_APPLE9_ENC_GET_SR, nullptr, 0, 0x10a0);
   uint32_t add_src[] = {input, uniform};
   auto sum = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
      AGX_APPLE9_ENC_FLOAT2_COMPACT, add_src, 2, 0);
   uint32_t fma_src[] = {uniform, input, imm(0xbe800000)};
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMA,
      AGX_APPLE9_ENC_FLOAT3_EXTENDED, fma_src, 3, 0);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *A = agx_apple9_definition(&p, sum);
   EXPECT_EQ(A->nr_srcs, 1);
   EXPECT_EQ(A->src[0], input);
   EXPECT_EQ(A->alu_src_uniform_mask, 2);
   EXPECT_EQ(A->alu_src_value[1], 63u);
   const auto *F = agx_apple9_definition(&p, p.output);
   EXPECT_EQ(F->nr_srcs, 1);
   EXPECT_EQ(F->src[0], input);
   EXPECT_EQ(F->alu_src_uniform_mask, 2);
   EXPECT_EQ(F->alu_src_immediate_mask, 4);
   EXPECT_EQ(F->alu_src_value[1], 63u);
   EXPECT_EQ(F->alu_src_value[2], 0xbe800000u);
   EXPECT_EQ(agx_apple9_uses(&p, uniform), nullptr);
   const char *reason = nullptr;
   nir_builder nir = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "inline_sources");
   ASSERT_TRUE(agx_apple9_allocate_publications(&p, &reason)) << reason;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, nir.shader, &reason)) << reason;
   ASSERT_TRUE(agx_apple9_validate_vir_allocation(&p, &reason)) << reason;
   ralloc_free(nir.shader);
}

TEST(Apple9Packer, SelectFourUniformOperandsMatchT8132Probe)
{
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_SELECT;
   I.encoding = AGX_APPLE9_ENC_SELECT_GPR_WIDE;
   I.dest = 0;
   I.dest_components = 1;
   I.immediate = AGX_APPLE9_SELECT_ULT;
   I.alu_src_uniform_mask = 15;
   for (unsigned s = 0; s < 4; ++s)
      I.alu_src_value[s] = 240 + s;
   const uint8_t phys[] = {40};
   const uint8_t expected[] = {0x82,0x61,0x9f,0x63,0xe2,0x64,0x85,0x07,0xe0,0x66};
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
   ASSERT_EQ(packed.length, sizeof(expected));
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);
   I.alu_src_value[3] = 256;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
}

TEST_F(Apple9Optimization, SelectUniformOperandsDoNotOccupyGprs)
{
   auto zero = imm(0);
   uint32_t src[4];
   for (unsigned s = 0; s < 4; ++s)
      src[s] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
         AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 240 + s);
   auto first = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT,
      AGX_APPLE9_ENC_SELECT_GPR_WIDE, src, 4, AGX_APPLE9_SELECT_ULT);
   src[3] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 255);
   auto second = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT,
      AGX_APPLE9_ENC_SELECT_GPR_WIDE, src, 4, AGX_APPLE9_SELECT_ULT);
   p.output = add(first, second);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *A = agx_apple9_definition(&p, first);
   const auto *B = agx_apple9_definition(&p, second);
   ASSERT_NE(A, nullptr);
   ASSERT_NE(B, nullptr);
   EXPECT_EQ(A->nr_srcs, 0u);
   EXPECT_EQ(B->nr_srcs, 0u);
   EXPECT_EQ(A->alu_src_uniform_mask, 15u);
   EXPECT_EQ(B->alu_src_uniform_mask, 15u);
   EXPECT_EQ(A->alu_src_value[3], 243u);
   EXPECT_EQ(B->alu_src_value[3], 255u);
   /* Source 3 participates in expression identity as well as packing. */
   EXPECT_NE(agx_apple9_definition(&p, p.output)->src[0],
             agx_apple9_definition(&p, p.output)->src[1]);
   const char *reason = nullptr;
   nir_builder nir = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "select_uniform_sources");
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, nir.shader, &reason)) << reason;
   ASSERT_TRUE(agx_apple9_validate_vir_allocation(&p, &reason)) << reason;
   ralloc_free(nir.shader);
}

TEST_F(Apple9Optimization, UniformWritesBlockReadFoldingAndExpressionReuse)
{
   auto zero = imm(0);
   auto input = agx_apple9_vir_input(&p, 4);
   auto first = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 48);
   agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_STORE_UNIFORM,
      AGX_APPLE9_ENC_STORE_UNIFORM, &input, 1, 48);
   uint32_t old_src[] = {first, input};
   auto old_sum = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
      AGX_APPLE9_ENC_FLOAT2_COMPACT, old_src, 2, 0);
   auto second = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 48);
   uint32_t new_src[] = {second, input};
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
      AGX_APPLE9_ENC_FLOAT2_COMPACT, new_src, 2, 0);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_definition(&p, old_sum)->nr_srcs, 2);
   EXPECT_EQ(agx_apple9_definition(&p, old_sum)->alu_src_uniform_mask, 0);
   EXPECT_EQ(agx_apple9_definition(&p, p.output)->nr_srcs, 1);
   EXPECT_EQ(agx_apple9_definition(&p, p.output)->alu_src_uniform_mask, 1);
   EXPECT_NE(p.output, old_sum);
}

TEST_F(Apple9Optimization, SpecialFunctionsComposeAbsoluteThenNegation)
{
   auto input = agx_apple9_vir_input(&p, 83);
   uint32_t abs_src[] = {input, imm(0x7fffffff)};
   auto absolute = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IAND,
      AGX_APPLE9_ENC_LOGIC_EXTENDED, abs_src, 2, 0);
   uint32_t neg_src[] = {absolute, imm(0x80000000)};
   auto negative = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR,
      AGX_APPLE9_ENC_LOGIC_EXTENDED, neg_src, 2, 0);
   uint32_t outputs[10]; unsigned count = 0;
   for (auto op : {AGX_APPLE9_VIR_FRCP, AGX_APPLE9_VIR_FRSQ,
         AGX_APPLE9_VIR_FSQRT_FACTOR, AGX_APPLE9_VIR_FSIN_FACTOR,
         AGX_APPLE9_VIR_FEXP2, AGX_APPLE9_VIR_FLOG2,
         AGX_APPLE9_VIR_FFLOOR, AGX_APPLE9_VIR_FCEIL,
         AGX_APPLE9_VIR_FTRUNC, AGX_APPLE9_VIR_FROUND_EVEN})
      outputs[count++] = agx_apple9_vir_emit(&p, op,
         AGX_APPLE9_ENC_FLOAT_SPECIAL, &negative, 1, 3);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   for (auto output : outputs) {
      const auto *I = agx_apple9_definition(&p, output);
      EXPECT_EQ(I->src[0], input);
      EXPECT_EQ(I->src_abs_mask, 1);
      EXPECT_EQ(I->src_neg_mask, 1);
   }
}

TEST_F(Apple9Optimization, FloatSelectCanonicalizesNegatedComparisons)
{
   auto a = agx_apple9_vir_input(&p, 4);
   auto b = agx_apple9_vir_input(&p, 5);
   auto c = agx_apple9_vir_input(&p, 6);
   auto d = agx_apple9_vir_input(&p, 7);
   for (auto condition : {AGX_APPLE9_SELECT_FEQ, AGX_APPLE9_SELECT_FGT,
                          AGX_APPLE9_SELECT_FLT}) {
      for (bool both : {false, true}) {
         agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
         uint32_t neg_a_src[] = {a, imm(0x80000000)};
         auto neg_a = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR,
            AGX_APPLE9_ENC_LOGIC_EXTENDED, neg_a_src, 2, 0);
         uint32_t neg_b_src[] = {b, imm(0x80000000)};
         auto neg_b = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR,
            AGX_APPLE9_ENC_LOGIC_EXTENDED, neg_b_src, 2, 0);
         uint32_t src[] = {neg_a, both ? neg_b : b, c, d};
         p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT,
            AGX_APPLE9_ENC_SELECT_GPR_WIDE, src, 4, condition);
         ASSERT_TRUE(agx_apple9_optimize_vir(&p));
         ASSERT_TRUE(agx_apple9_analyze_uses(&p));
         const auto *I = agx_apple9_definition(&p, p.output);
         EXPECT_EQ(I->src[0], a);
         EXPECT_EQ(I->src[1], b);
         EXPECT_EQ(I->src[2], c);
         EXPECT_EQ(I->src[3], d);
         EXPECT_EQ(I->src_neg_mask, both ? 0 : 1);
         auto reversed = condition == AGX_APPLE9_SELECT_FGT ? AGX_APPLE9_SELECT_FLT
            : condition == AGX_APPLE9_SELECT_FLT ? AGX_APPLE9_SELECT_FGT
            : AGX_APPLE9_SELECT_FEQ;
         EXPECT_EQ(I->immediate, both ? reversed : condition);
      }
   }
}

TEST_F(Apple9Optimization, MinmaxFoldsOnlyTheSupportedNegatedSecondOperand)
{
   auto a = agx_apple9_vir_input(&p, 4);
   auto b = agx_apple9_vir_input(&p, 5);
   uint32_t abs_src[] = {b, imm(0x7fffffff)};
   auto absolute = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IAND,
      AGX_APPLE9_ENC_LOGIC_EXTENDED, abs_src, 2, 0);
   uint32_t neg_src[] = {absolute, imm(0x80000000)};
   auto negative = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR,
      AGX_APPLE9_ENC_LOGIC_EXTENDED, neg_src, 2, 0);
   uint32_t src[] = {a, negative};
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMIN,
      AGX_APPLE9_ENC_MINMAX_COMPACT, src, 2, 0);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *I = agx_apple9_definition(&p, p.output);
   EXPECT_EQ(I->src[0], a);
   EXPECT_EQ(I->src[1], absolute);
   EXPECT_EQ(I->src_neg_mask, 2);
   EXPECT_EQ(I->src_abs_mask, 0);
}

TEST_F(Apple9Optimization, SaturationFusesOnlySupportedSoleUseProducers)
{
   struct {
      agx_apple9_vir_opcode op;
      agx_apple9_encoding encoding;
      unsigned sources, immediate;
      bool fused;
   } cases[] = {
      {AGX_APPLE9_VIR_FADD, AGX_APPLE9_ENC_FLOAT2_COMPACT, 2, 0, true},
      {AGX_APPLE9_VIR_FMUL, AGX_APPLE9_ENC_FLOAT2_COMPACT, 2, 0, true},
      {AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 3, 0, true},
      {AGX_APPLE9_VIR_FRCP, AGX_APPLE9_ENC_FLOAT_SPECIAL, 1, 3, true},
      {AGX_APPLE9_VIR_FRSQ, AGX_APPLE9_ENC_FLOAT_SPECIAL, 1, 3, true},
      {AGX_APPLE9_VIR_FSQRT_FACTOR, AGX_APPLE9_ENC_FLOAT_SPECIAL, 1, 3, true},
      {AGX_APPLE9_VIR_FSIN_FACTOR, AGX_APPLE9_ENC_FLOAT_SPECIAL, 1, 3, true},
      {AGX_APPLE9_VIR_FEXP2, AGX_APPLE9_ENC_FLOAT_SPECIAL, 1, 3, true},
      {AGX_APPLE9_VIR_FLOG2, AGX_APPLE9_ENC_FLOAT_SPECIAL, 1, 3, true},
      {AGX_APPLE9_VIR_DERIVATIVE, AGX_APPLE9_ENC_DERIVATIVE, 1, 0, true},
      {AGX_APPLE9_VIR_FMIN, AGX_APPLE9_ENC_MINMAX_COMPACT, 2, 0, false},
      {AGX_APPLE9_VIR_FMAX, AGX_APPLE9_ENC_MINMAX_COMPACT, 2, 0, false},
      {AGX_APPLE9_VIR_FFLOOR, AGX_APPLE9_ENC_FLOAT_SPECIAL, 1, 3, false},
   };
   uint32_t src[] = {agx_apple9_vir_input(&p, 4), agx_apple9_vir_input(&p, 5),
                     agx_apple9_vir_input(&p, 6)};
   for (auto test : cases) {
      SCOPED_TRACE(test.op);
      agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
      uint32_t value = agx_apple9_vir_emit(&p, test.op, test.encoding,
         src, test.sources, test.immediate);
      uint32_t clamp = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSAT,
         AGX_APPLE9_ENC_FLOAT2_IMMEDIATE_EXTENDED, &value, 1, 0);
      p.output = clamp;
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      ASSERT_TRUE(agx_apple9_analyze_uses(&p));
      const auto *I = agx_apple9_definition(&p, clamp);
      EXPECT_EQ(I->op, test.fused ? test.op : AGX_APPLE9_VIR_FADD_IMM);
      EXPECT_TRUE(I->saturate);
      EXPECT_EQ(I->src[0], test.fused ? src[0] : value);
   }
}

TEST_F(Apple9Optimization, SaturationKeepsUnclampedUsersAndActiveLaneScope)
{
   auto input = agx_apple9_vir_input(&p, 4);
   for (bool mask_transition : {false, true}) {
      agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
      uint32_t value = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRCP,
         AGX_APPLE9_ENC_FLOAT_SPECIAL, &input, 1, 3);
      if (mask_transition) {
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p,
            AGX_APPLE9_VIR_EXEC_MASK_ELSE, AGX_APPLE9_ENC_EXEC_MASK_ELSE,
            nullptr, 0, 0));
      }
      uint32_t clamp = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSAT,
         AGX_APPLE9_ENC_FLOAT2_IMMEDIATE_EXTENDED, &value, 1, 0);
      p.output = mask_transition ? clamp : add(clamp, value);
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
   auto input = agx_apple9_vir_input(&p, 4);
   uint32_t plain = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRCP,
      AGX_APPLE9_ENC_FLOAT_SPECIAL, &input, 1, 3);
   uint32_t clamped = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRCP,
      AGX_APPLE9_ENC_FLOAT_SPECIAL, &input, 1, 3);
   agx_apple9_last_instr(&p)->saturate = true;
   p.output = add(plain, clamped);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *I = agx_apple9_definition(&p, p.output);
   EXPECT_EQ(I->src[0], plain);
   EXPECT_EQ(I->src[1], clamped);
}

TEST_F(Apple9Optimization, RewritesBothProductWordsButKeepsSignedness)
{
   uint32_t src[] = {agx_apple9_vir_input(&p, 4), agx_apple9_vir_input(&p, 5)};
   auto first = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, AGX_APPLE9_ENC_INT_MUL_WIDE, 2, src, 2, false);
   auto same = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, AGX_APPLE9_ENC_INT_MUL_WIDE, 2, src, 2, false);
   auto signed_product = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, AGX_APPLE9_ENC_INT_MUL_WIDE, 2, src, 2, true);
   auto low = add(first, same);
   auto high = add(same + 1, signed_product + 1);
   p.output = same + 1;
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_definition(&p, low)->src[0], first);
   EXPECT_EQ(agx_apple9_definition(&p, low)->src[1], first);
   EXPECT_EQ(agx_apple9_definition(&p, high)->src[0], first + 1);
   EXPECT_EQ(agx_apple9_definition(&p, high)->src[1], signed_product + 1);
   EXPECT_EQ(p.output, first + 1);
}

TEST_F(Apple9Optimization, ActiveLaneTransitionsAndBlocksEndCseScope)
{
   auto input = agx_apple9_vir_input(&p, 4);
   auto constant = imm(7);
   auto before = add(input, constant);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_ELSE,
      AGX_APPLE9_ENC_EXEC_MASK_ELSE, nullptr, 0, 0));
   auto after_mask = add(input, constant);
   agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
   auto after_block = add(input, constant);
   auto result = add(after_mask, after_block);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_definition(&p, result)->src[0], after_mask);
   EXPECT_EQ(agx_apple9_definition(&p, result)->src[1], after_block);
   EXPECT_NE(agx_apple9_definition(&p, result)->src[0], before);
}

TEST_F(Apple9Optimization, MemoryReadsAreNeverPureExpressionCse)
{
   auto index = imm(0);
   auto a = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_DEVICE_LOAD,
      AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, 0);
   auto b = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_DEVICE_LOAD,
      AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, 0);
   auto sum = add(a, b);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_definition(&p, sum)->src[0], a);
   EXPECT_EQ(agx_apple9_definition(&p, sum)->src[1], b);
}

TEST(Apple9Packer, NativeHalfPairDefinesBothHalvesAndRetainsRepeatedInput)
{
   uint8_t phys[] = {95, 64};
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_PACK_HALF_2X16;
   I.encoding = AGX_APPLE9_ENC_PACK_HALF_2X16;
   I.dest = 0; I.src[0] = I.src[1] = 1; I.nr_srcs = 2;
   uint8_t bytes[32];
   unsigned len = 0, ninstrs = 0;
   const char *reason = nullptr;
   ASSERT_TRUE(a9_test_expand_and_pack(&I, phys, ARRAY_SIZE(phys),
                                       bytes, sizeof(bytes), &len, &ninstrs, &reason)) << reason;
   const uint8_t expected[] = {0xf1,0x81,0x54,0x81,0x00,0x13,
                               0xf1,0x01,0x5c,0x81,0x04,0x13};
   ASSERT_EQ(ninstrs, 2u);
   ASSERT_EQ(len, sizeof(expected));
   EXPECT_EQ(memcmp(bytes, expected, sizeof(expected)), 0);
   phys[1] = 95;
   EXPECT_FALSE(a9_test_expand_and_pack(&I, phys, ARRAY_SIZE(phys),
                                        bytes, sizeof(bytes), &len, &ninstrs, &reason));
}

TEST(Apple9Packer, NativeBFloatConversionAndPairEncoding)
{
   const char *reason = nullptr;
   uint8_t bytes[32];
   unsigned len = 0, ninstrs = 0;

   /* Single f2bf zext: r2l.bfloat = fadd(r0, -0.0), wait slot 6, then mov r2h, 0. */
   {
      uint8_t phys[] = {2, 0};
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_F2BF;
      I.encoding = AGX_APPLE9_ENC_FLOAT_TO_BFLOAT_ZEXT;
      I.dest = 0; I.src[0] = 1; I.nr_srcs = 1;
      I.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
      ASSERT_TRUE(a9_test_expand_and_pack(&I, phys, ARRAY_SIZE(phys),
                                          bytes, sizeof(bytes), &len, &ninstrs, &reason)) << reason;
      const uint8_t expected[] = {0x21, 0x01, 0x1c, 0x81, 0x01, 0x02, 0x40, 0x80,
                                  0x23, 0x00, 0x00, 0x01};
      ASSERT_EQ(ninstrs, 2u);
      ASSERT_EQ(len, sizeof(expected));
      EXPECT_EQ(memcmp(bytes, expected, sizeof(expected)), 0);
   }

   /* Paired pack_bfloat_2x16: r2l = f2bf(r0), r2h = f2bf(r1). */
   {
      uint8_t phys[] = {2, 0, 1};
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_PACK_BFLOAT_2X16;
      I.encoding = AGX_APPLE9_ENC_PACK_BFLOAT_2X16;
      I.dest = 0; I.src[0] = 1; I.src[1] = 2; I.nr_srcs = 2;
      ASSERT_TRUE(a9_test_expand_and_pack(&I, phys, ARRAY_SIZE(phys),
                                          bytes, sizeof(bytes), &len, &ninstrs, &reason)) << reason;
      const uint8_t expected[] = {0x21, 0x01, 0x1c, 0x81, 0x01, 0x02, 0x40, 0x00,
                                  0x21, 0x03, 0x1c, 0x81, 0x05, 0x02, 0x40, 0x00};
      ASSERT_EQ(ninstrs, 2u);
      ASSERT_EQ(len, sizeof(expected));
      EXPECT_EQ(memcmp(bytes, expected, sizeof(expected)), 0);
      phys[1] = 2;
      EXPECT_FALSE(a9_test_expand_and_pack(&I, phys, ARRAY_SIZE(phys),
                                           bytes, sizeof(bytes), &len, &ninstrs, &reason));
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

TEST(Apple9Packer, WideMultiplyRequiresAlignedAdjacentProductWords)
{
   uint8_t phys[] = {94,95,64,80};
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_IMUL_WIDE;
   I.encoding = AGX_APPLE9_ENC_INT_MUL_WIDE;
   I.dest = 0; I.dest_components = 2;
   I.src[0] = 2; I.src[1] = 3; I.nr_srcs = 2; I.immediate = 1;
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
   const uint8_t expected[] = {0x9f,0x00,0x54,0xbc,0x02,0x00,0x81,0x02,0xe0,0x26,0x1e,0x00};
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);
   phys[1] = 93;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
   phys[0] = 93; phys[1] = 94;
   EXPECT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
   phys[0] = 95; phys[1] = 96;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
}

TEST(Apple9Packer, UnormPackingDefinesBothHalvesWithIndependentSources)
{
   uint8_t phys[] = {95, 64, 31, 80, 0};
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_PACK_UNORM_4X8;
   I.encoding = AGX_APPLE9_ENC_PACK_UNORM_4X8;
   I.dest = 0;
   I.nr_srcs = 4;
   for (unsigned s = 0; s < 4; ++s)
      I.src[s] = s + 1;
   uint8_t bytes[32];
   unsigned len = 0, ninstrs = 0;
   const char *reason = nullptr;
   ASSERT_TRUE(a9_test_expand_and_pack(&I, phys, ARRAY_SIZE(phys),
                                       bytes, sizeof(bytes), &len, &ninstrs, &reason)) << reason;
   const uint8_t expected[] = {
      0x97,0x04,0x54,0xbe,0x02,0x00,0xf9,0x50,0x44,0xc2,
      0x97,0x04,0x54,0xbf,0x02,0x40,0x01,0x50,0x44,0xc2};
   ASSERT_EQ(ninstrs, 2u);
   ASSERT_EQ(len, sizeof(expected));
   EXPECT_EQ(memcmp(bytes, expected, sizeof(expected)), 0);
   /* The second pair must not read a value overwritten by the first. */
   phys[3] = 95;
   EXPECT_FALSE(a9_test_expand_and_pack(&I, phys, ARRAY_SIZE(phys),
                                        bytes, sizeof(bytes), &len, &ninstrs, &reason));
   phys[3] = 96;
   EXPECT_FALSE(a9_test_expand_and_pack(&I, phys, ARRAY_SIZE(phys),
                                        bytes, sizeof(bytes), &len, &ninstrs, &reason));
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
   uint8_t phys[] = {80,95,64};
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_ISHR;
   I.encoding = AGX_APPLE9_ENC_SHIFT_ARITH_REGISTER;
   I.dest = 0; I.src[0] = 1; I.src[1] = 2; I.nr_srcs = 2;
   I.live_after_mask = 3;
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
   const uint8_t arithmetic[] = {0xa7,0x01,0x54,0xa0,0x02,0x7c,0x01,0x1a,0xe2,0x00};
   ASSERT_EQ(packed.length, sizeof(arithmetic));
   EXPECT_EQ(memcmp(packed.bytes, arithmetic, sizeof(arithmetic)), 0);
   I.op = AGX_APPLE9_VIR_USHR;
   I.encoding = AGX_APPLE9_ENC_SHIFT_LOGICAL_REGISTER;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
   const uint8_t logical[] = {0xa7,0x00,0x54,0xa0,0x02,0x7c,0x01,0x02,0xf0,0x10,0x05,0x00};
   ASSERT_EQ(packed.length, sizeof(logical));
   EXPECT_EQ(memcmp(packed.bytes, logical, sizeof(logical)), 0);
   I.nr_srcs = 1; I.immediate = 32;
   I.encoding = AGX_APPLE9_ENC_SHIFT_LOGICAL_IMMEDIATE;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
}

TEST_F(Apple9Optimization, ConstantRegisterShiftFollowsNativeAmountContract)
{
   auto input = imm(0x81234567);
   uint32_t src[] = {input, imm(33)};
   auto logical = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_USHR,
      AGX_APPLE9_ENC_SHIFT_LOGICAL_REGISTER, src, 2, 0);
   auto arithmetic = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ISHR,
      AGX_APPLE9_ENC_SHIFT_ARITH_REGISTER, src, 2, 0);
   src[1] = imm(0x10004);
   auto low_half = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_USHR,
      AGX_APPLE9_ENC_SHIFT_LOGICAL_REGISTER, src, 2, 0);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_definition(&p, logical)->immediate, 0u);
   EXPECT_EQ(agx_apple9_definition(&p, arithmetic)->immediate, 0xffffffffu);
   EXPECT_EQ(agx_apple9_definition(&p, low_half)->immediate, 0x08123456u);
}

TEST_F(Apple9Optimization, ComposesFloatModifiersAndKeepsDifferentSignsDistinct)
{
   auto a = agx_apple9_vir_input(&p, 4);
   auto b = agx_apple9_vir_input(&p, 5);
   auto bits = [&](agx_apple9_vir_opcode op, uint32_t x, uint32_t mask) {
      uint32_t src[] = {x, imm(mask)};
      return agx_apple9_vir_emit(&p, op, AGX_APPLE9_ENC_LOGIC_EXTENDED, src, 2, 0);
   };
   auto negate = bits(AGX_APPLE9_VIR_IXOR, a, 0x80000000u);
   auto absolute = bits(AGX_APPLE9_VIR_IAND, negate, 0x7fffffffu);
   auto negative_absolute = bits(AGX_APPLE9_VIR_IXOR, absolute, 0x80000000u);
   uint32_t src[] = {negative_absolute, b};
   auto x = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSUB,
      AGX_APPLE9_ENC_FLOAT2_COMPACT, src, 2, 0);
   src[0] = absolute;
   auto y = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSUB,
      AGX_APPLE9_ENC_FLOAT2_COMPACT, src, 2, 0);
   auto sum = add(x, y);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *first = agx_apple9_definition(&p, x);
   EXPECT_EQ(first->op, AGX_APPLE9_VIR_FADD);
   EXPECT_EQ(first->src[0], a);
   EXPECT_EQ(first->src_abs_mask, 1u);
   EXPECT_EQ(first->src_neg_mask, 3u);
   EXPECT_EQ(agx_apple9_definition(&p, y)->src_neg_mask, 2u);
   EXPECT_EQ(agx_apple9_definition(&p, sum)->src[1], y);
}

TEST_F(Apple9Optimization, SelectsOnlyExactlyRepresentableFloatImmediates)
{
   auto a = agx_apple9_vir_input(&p, 4);
   for (uint32_t value : {0u, 0x80000000u, 0x3fa00000u, 0xbfa00000u,
                          0x3f800001u, 0x7f800000u, 0x7fc00000u}) {
      uint32_t src[] = {a, imm(value)};
      auto result = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMUL,
         AGX_APPLE9_ENC_FLOAT2_COMPACT, src, 2, 0);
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
   uint8_t phys[] = {95,80,64,32};
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_FADD; I.encoding = AGX_APPLE9_ENC_FLOAT2_ABS_EXTENDED;
   I.dest = 0; I.src[0] = 1; I.src[1] = 2; I.nr_srcs = 2;
   I.src_abs_mask = I.src_neg_mask = I.live_after_mask = 3;
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
   const uint8_t add[] = {0xf9,0xa1,0x64,0x81,0x02,0x1d,0x02,0x00,0x03,0x00};
   ASSERT_EQ(packed.length, sizeof(add));
   EXPECT_EQ(memcmp(packed.bytes, add, sizeof(add)), 0);
   I.op = AGX_APPLE9_VIR_FMUL;
   I.encoding = AGX_APPLE9_ENC_FLOAT2_MUL_ABS_EXTENDED;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
   const uint8_t mul[] = {0xf9,0xa1,0x65,0x81,0x02,0x1d,0x02,0x00,0x03,0x00,0x00,0x00};
   ASSERT_EQ(packed.length, sizeof(mul));
   EXPECT_EQ(memcmp(packed.bytes, mul, sizeof(mul)), 0);
   I.op = AGX_APPLE9_VIR_FMA; I.encoding = AGX_APPLE9_ENC_FLOAT3_MODIFIER_EXTENDED;
   I.src[2] = 3; I.nr_srcs = 3;
   I.src_abs_mask = I.live_after_mask = 7; I.src_neg_mask = 5;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
   const uint8_t fma[] = {0xf9,0xa1,0x66,0x81,0x1b,0xc0,0x02,0x1d,0x00,0x00,0x03,0x00};
   ASSERT_EQ(packed.length, sizeof(fma));
   EXPECT_EQ(memcmp(packed.bytes, fma, sizeof(fma)), 0);
}

TEST(Apple9Packer, FloatSelectModifierFieldsAreIndependent)
{
   uint8_t phys[] = {95, 64, 65, 66, 67};
   for (unsigned abs = 0; abs < 16; ++abs) {
      for (unsigned neg = 0; neg < 16; neg += 2) {
         agx_apple9_vir_instr I = {};
         I.op = AGX_APPLE9_VIR_SELECT;
         I.encoding = (abs & 3) ? AGX_APPLE9_ENC_SELECT_MODIFIER_EXTENDED
                               : AGX_APPLE9_ENC_SELECT_GPR_WIDE;
         I.dest = 0; I.nr_srcs = 4;
         I.src[0] = 1; I.src[1] = 2; I.src[2] = 3; I.src[3] = 4;
         I.immediate = AGX_APPLE9_SELECT_FLT;
         I.src_abs_mask = abs; I.src_neg_mask = neg;
         agx_apple9_packed_instruction packed;
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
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
   uint8_t phys[] = {95, 64, 65, 66, 67};
   const uint8_t low[] = {0, 1, 2, 4, 0, 0, 0};
   const uint8_t high[] = {0, 0, 0, 0, 1, 2, 4};
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_SELECT;
   I.encoding = AGX_APPLE9_ENC_SELECT_MODIFIER_EXTENDED;
   I.dest = 0; I.nr_srcs = 4;
   I.src[0] = 1; I.src[1] = 2; I.src[2] = 3; I.src[3] = 4;
   I.immediate = AGX_APPLE9_SELECT_FLT;
   I.src_abs_mask = 15; I.src_neg_mask = 14; I.live_after_mask = 15;
   for (unsigned slot = 0; slot <= 6; ++slot) {
      I.scoreboard_slot = (agx_apple9_scoreboard_slot)slot;
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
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
   for (auto enc : {AGX_APPLE9_ENC_FLOAT2_IMMEDIATE_EXTENDED,
         AGX_APPLE9_ENC_FLOAT2_MODIFIER_EXTENDED,
         AGX_APPLE9_ENC_FLOAT2_ABS_EXTENDED,
         AGX_APPLE9_ENC_FLOAT2_MUL_ABS_EXTENDED,
         AGX_APPLE9_ENC_FLOAT3_SATURATE_EXTENDED,
         AGX_APPLE9_ENC_FLOAT3_MODIFIER_EXTENDED}) {
      bool fma = enc == AGX_APPLE9_ENC_FLOAT3_SATURATE_EXTENDED ||
                 enc == AGX_APPLE9_ENC_FLOAT3_MODIFIER_EXTENDED;
      agx_apple9_vir_instr I = {};
      I.encoding = enc;
      I.op = fma ? AGX_APPLE9_VIR_FMA
         : enc == AGX_APPLE9_ENC_FLOAT2_IMMEDIATE_EXTENDED ? AGX_APPLE9_VIR_FADD_IMM
         : enc == AGX_APPLE9_ENC_FLOAT2_MUL_ABS_EXTENDED ? AGX_APPLE9_VIR_FMUL
         : AGX_APPLE9_VIR_FADD;
      I.nr_srcs = fma ? 3 : I.op == AGX_APPLE9_VIR_FADD_IMM ? 1 : 2;
      I.dest = 0; I.src[0] = 1; I.src[1] = 2; I.src[2] = 3;
      I.saturate = true;
      uint8_t phys[] = {95, 64, 80, 32};
      for (unsigned slot = 0; slot <= 6; ++slot) {
         SCOPED_TRACE(enc);
         SCOPED_TRACE(slot);
         I.scoreboard_slot = (agx_apple9_scoreboard_slot)slot;
         agx_apple9_packed_instruction packed;
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
         unsigned first = fma ? 7 : 5;
         EXPECT_EQ(packed.bytes[first] >> 5, low[slot]);
         EXPECT_EQ(packed.bytes[first + 2] >> 5, high[slot]);
         EXPECT_TRUE(packed.bytes[first + 2] & 2);
      }
   }
}

TEST_F(Apple9Optimization, UniformWritesEndUniformReadCseScope)
{
   auto zero = imm(0), value = agx_apple9_vir_input(&p, 4);
   auto before = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, AGX_APPLE9_GRAPHICS_ROOT_WORDS);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_STORE_UNIFORM,
      AGX_APPLE9_ENC_STORE_UNIFORM, &value, 1, AGX_APPLE9_GRAPHICS_ROOT_WORDS));
   auto after = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, AGX_APPLE9_GRAPHICS_ROOT_WORDS);
   auto result = add(before, after);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_definition(&p, result)->src[0], before);
   EXPECT_EQ(agx_apple9_definition(&p, result)->src[1], after);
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
   auto uniform = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 255);
   auto input = agx_apple9_vir_input(&p, 64);
   uint32_t src[] = {uniform, input};
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR,
      AGX_APPLE9_ENC_LOGIC_EXTENDED, src, 2, 0);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   const auto *I = agx_apple9_definition(&p, p.output);
   EXPECT_EQ(I->alu_src_uniform_mask, 1);
   EXPECT_EQ(I->alu_src_value[0], 255u);
   EXPECT_EQ(I->nr_srcs, 1);
   EXPECT_EQ(I->src[0], input);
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
         src[i] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, AGX_APPLE9_ENC_GET_SR, nullptr, 0, 0x10a0 + (i));
      bool wide = op == AGX_APPLE9_VIR_IMUL_WIDE;
      auto value = wide ? a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, AGX_APPLE9_ENC_INT_MUL_WIDE, 2, src, 2, true)
         : agx_apple9_vir_emit(&p, op,
              op == AGX_APPLE9_VIR_IMAD ? AGX_APPLE9_ENC_INT_MAD_EXTENDED
                                       : AGX_APPLE9_ENC_INT_ADD_EXTENDED,
              src, op == AGX_APPLE9_VIR_IMAD ? 3 : 2, 0);
      for (unsigned c = 0; c < (wide ? 2u : 1u); ++c) {
         uint32_t v = value + c;
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_STORE_UNIFORM,
            AGX_APPLE9_ENC_STORE_UNIFORM, &v, 1, (wide ? 254 : 255) + c));
      }
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      unsigned stores = 0;
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         auto *I = a9_test_instr(&p, i);
         if (I->op != AGX_APPLE9_VIR_STORE_UNIFORM) continue;
         ++stores;
         EXPECT_EQ(I->uniform_op, op);
         EXPECT_EQ(I->uniform_signed, wide);
         EXPECT_EQ(I->dest, AGX_APPLE9_VREG_INVALID);
         EXPECT_EQ(I->nr_srcs, op == AGX_APPLE9_VIR_IMAD ? 3 : 2);
         EXPECT_EQ(I->immediate, wide ? 254u : 255u);
      }
      EXPECT_EQ(stores, 1u);
      auto b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
         &apple9_nir_options, "uniform_destination");
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << (reason ?: "");
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         auto *I = a9_test_instr(&p, i);
         if (I->op != AGX_APPLE9_VIR_STORE_UNIFORM) continue;
         agx_apple9_packed_instruction packed;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(I, p.phys, &packed, &reason)) << (reason ?: "");
         EXPECT_EQ(packed.bytes[4] & 3, 1);
         EXPECT_EQ((packed.bytes[3] >> 1) | ((packed.bytes[4] & 1) << 7), wide ? 254 : 255);
      }
      ralloc_free(b.shader);
      agx_apple9_vir_finish(&p);
   }
}

TEST(Apple9Packer, UniformPredicateSourcesMatchT8132Probes)
{
   const uint8_t phys[] = {45};
   for (bool extended : {false, true}) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_PREDICATE_COMPARE;
      I.encoding = extended ? AGX_APPLE9_ENC_PREDICATE_COMPARE_EXTENDED
                            : AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT;
      I.predicate_form = extended ? AGX_APPLE9_PREDICATE_FORM_EXTENDED
                                  : AGX_APPLE9_PREDICATE_FORM_SHORT;
      I.dest = AGX_APPLE9_VREG_INVALID;
      I.nr_srcs = 1;
      I.src[0] = 0;
      I.immediate = extended ? unsigned(AGX_APPLE9_PREDICATE_EXT_FEQ)
                             : unsigned(AGX_APPLE9_PREDICATE_ULT);
      I.alu_src_uniform_mask = 2;
      I.alu_src_value[1] = 240;
      const uint8_t short_bytes[] = {0x0a,0x5b,0x3a,0x61,0x05,0x06};
      const uint8_t long_bytes[] = {0x0a,0x5b,0x3b,0x61,0x06,0,0,0x06,0,0};
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, extended ? 10u : 6u);
      EXPECT_EQ(memcmp(packed.bytes, extended ? long_bytes : short_bytes, packed.length), 0);
   }
}

TEST_F(Apple9Optimization, PredicateUniformSourcesFoldWithoutAResult)
{
   auto zero = imm(0);
   auto u = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 240);
   auto input = agx_apple9_vir_input(&p, 45);
   uint32_t src[] = {input, u};
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_PREDICATE_COMPARE,
      AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT, src, 2, AGX_APPLE9_PREDICATE_ULT));
   auto *predicate = agx_apple9_last_instr(&p);
   p.output = zero;
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   EXPECT_EQ(predicate->nr_srcs, 1u);
   EXPECT_EQ(predicate->src[0], input);
   EXPECT_EQ(predicate->alu_src_uniform_mask, 2u);
   EXPECT_EQ(predicate->alu_src_value[1], 240u);
}

TEST(Apple9Packer, UniformShiftsMatchT8132Probes)
{
   const struct {
      agx_apple9_vir_opcode op;
      agx_apple9_encoding encoding;
      unsigned slot, variable, gpr;
      uint8_t bytes[12];
      unsigned size;
   } cases[] = {
      {AGX_APPLE9_VIR_ISHR, AGX_APPLE9_ENC_SHIFT_EXTENDED, 0, 0, 42, {0xa7,0x01,0x54,0x50,0x02,0xc0,0x17,0x78,0x42,0x00}, 10},
      {AGX_APPLE9_VIR_ISHR, AGX_APPLE9_ENC_SHIFT_ARITH_REGISTER, 0, 1, 42, {0xa7,0x01,0x54,0x50,0x02,0xc0,0x53,0xd9,0xc2,0x00}, 10},
      {AGX_APPLE9_VIR_ISHR, AGX_APPLE9_ENC_SHIFT_ARITH_REGISTER, 1, 1, 45, {0xa7,0x01,0x54,0x50,0x02,0xb4,0x80,0xdf,0x62,0x00}, 10},
      {AGX_APPLE9_VIR_USHR, AGX_APPLE9_ENC_SHIFT_LOGICAL_IMMEDIATE, 0, 0, 42, {0xa7,0x00,0x54,0x50,0x02,0xc0,0x17,0x00,0xf0,0x11,0x00,0x00}, 12},
      {AGX_APPLE9_VIR_USHR, AGX_APPLE9_ENC_SHIFT_LOGICAL_REGISTER, 0, 1, 42, {0xa7,0x00,0x54,0x50,0x02,0xc0,0x53,0x01,0xf0,0x13,0x04,0x00}, 12},
      {AGX_APPLE9_VIR_USHR, AGX_APPLE9_ENC_SHIFT_LOGICAL_REGISTER, 1, 1, 45, {0xa7,0x00,0x54,0x50,0x02,0xb4,0x80,0x07,0xf0,0x13,0x01,0x00}, 12},
      {AGX_APPLE9_VIR_ISHL, AGX_APPLE9_ENC_SHIFT_LOGICAL_IMMEDIATE, 0, 0, 42, {0x27,0x00,0x54,0x50,0x02,0xc0,0x17,0x00,0xf0,0x11,0x00,0x00}, 12},
      {AGX_APPLE9_VIR_ISHL, AGX_APPLE9_ENC_SHIFT_LOGICAL_REGISTER, 0, 1, 42, {0x27,0x00,0x54,0x50,0x02,0xc0,0x53,0x01,0xf0,0x13,0x04,0x00}, 12},
      {AGX_APPLE9_VIR_ISHL, AGX_APPLE9_ENC_SHIFT_LOGICAL_REGISTER, 1, 1, 45, {0x27,0x00,0x54,0x50,0x02,0xb4,0x80,0x07,0xf0,0x13,0x01,0x00}, 12},
   };
   for (const auto &c : cases) {
      agx_apple9_vir_instr I = {};
      I.op = c.op; I.encoding = c.encoding; I.dest = 0; I.dest_components = 1;
      I.nr_srcs = c.variable; I.src[0] = 1;
      I.immediate = c.variable ? 0 : 5;
      I.alu_src_uniform_mask = 1u << c.slot;
      I.alu_src_value[c.slot] = 240;
      const uint8_t phys[] = {40, (uint8_t)c.gpr};
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, c.size);
      EXPECT_EQ(memcmp(packed.bytes, c.bytes, c.size), 0);
   }
}

TEST_F(Apple9Optimization, UniformShiftAmountPreservesRegisterForm)
{
   auto zero = imm(0);
   auto amount = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 240);
   auto input = agx_apple9_vir_input(&p, 45);
   uint32_t src[] = {input, amount};
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_USHR,
      AGX_APPLE9_ENC_SHIFT_LOGICAL_REGISTER, src, 2, 0);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *I = agx_apple9_definition(&p, p.output);
   ASSERT_NE(I, nullptr);
   EXPECT_EQ(I->nr_srcs, 1u);
   EXPECT_EQ(I->alu_src_uniform_mask, 2u);
   EXPECT_EQ(I->encoding, AGX_APPLE9_ENC_SHIFT_LOGICAL_REGISTER);
}

TEST(Apple9Packer, UniformConversionsMatchT8132Probes)
{
   const struct {
      agx_apple9_vir_opcode op;
      agx_apple9_encoding encoding;
      uint8_t bytes[10];
      unsigned size;
   } cases[] = {
      {AGX_APPLE9_VIR_I2F32, AGX_APPLE9_ENC_SINT_TO_FLOAT, {0xa7,0x07,0x54,0x50,0x03,0xc0,0xaf,0x40}, 8},
      {AGX_APPLE9_VIR_U2F32, AGX_APPLE9_ENC_UINT_TO_FLOAT, {0xa7,0x07,0x54,0x50,0x03,0xc0,0xaf,0x00}, 8},
      {AGX_APPLE9_VIR_F2I32, AGX_APPLE9_ENC_FLOAT_TO_SINT, {0x27,0x07,0x54,0x50,0x03,0xc0,0xb7,0x40,0x03,0x00}, 10},
      {AGX_APPLE9_VIR_F2U32, AGX_APPLE9_ENC_FLOAT_TO_UINT, {0x27,0x07,0x54,0x50,0x03,0xc0,0xb7,0x00,0x02,0x00}, 10},
   };
   for (const auto &c : cases) {
      agx_apple9_vir_instr I = {};
      I.op = c.op; I.encoding = c.encoding; I.dest = 0; I.dest_components = 1;
      I.alu_src_uniform_mask = 1; I.alu_src_value[0] = 240;
      const uint8_t phys[] = {40};
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, c.size);
      EXPECT_EQ(memcmp(packed.bytes, c.bytes, c.size), 0);
      I.alu_src_value[0] = 256;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
   }
}

TEST_F(Apple9Optimization, UniformConversionRemovesGprImport)
{
   auto zero = imm(0);
   auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 240);
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_U2F32,
      AGX_APPLE9_ENC_UINT_TO_FLOAT, &input, 1, 0);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *I = agx_apple9_definition(&p, p.output);
   ASSERT_NE(I, nullptr);
   EXPECT_EQ(I->nr_srcs, 0u);
   EXPECT_EQ(I->alu_src_uniform_mask, 1u);
   EXPECT_EQ(I->alu_src_value[0], 240u);
}
TEST(Apple9Packer, UniformBitUnaryMatchT8132Probes)
{
   const struct {
      agx_apple9_vir_opcode op;
      agx_apple9_encoding encoding;
      uint8_t bytes[10];
      unsigned size;
   } cases[] = {
      {AGX_APPLE9_VIR_BIT_COUNT, AGX_APPLE9_ENC_BIT_UNARY, {0x27,0x05,0x54,0x50,0x03,0xc0,0xdf,0x00}, 8},
      {AGX_APPLE9_VIR_BIT_REVERSE, AGX_APPLE9_ENC_BIT_UNARY, {0xa7,0x04,0x54,0x50,0x02,0xc0,0x5f,0x00}, 8},
      {AGX_APPLE9_VIR_UFIND_MSB, AGX_APPLE9_ENC_BIT_UNARY, {0xa7,0x05,0x54,0x50,0x02,0xc0,0x5f,0x00}, 8},
   };
   for (const auto &c : cases) {
      agx_apple9_vir_instr I = {};
      I.op = c.op; I.encoding = c.encoding; I.dest = 0; I.dest_components = 1;
      I.alu_src_uniform_mask = 1; I.alu_src_value[0] = 240;
      const uint8_t phys[] = {40};
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, c.size);
      EXPECT_EQ(memcmp(packed.bytes, c.bytes, c.size), 0);
      I.alu_src_value[0] = 256;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
   }
}

TEST_F(Apple9Optimization, UniformBitUnaryRemovesGprImport)
{
   auto zero = imm(0);
   auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 240);
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_BIT_REVERSE,
      AGX_APPLE9_ENC_BIT_UNARY, &input, 1, 0);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *I = agx_apple9_definition(&p, p.output);
   ASSERT_NE(I, nullptr);
   EXPECT_EQ(I->nr_srcs, 0u);
   EXPECT_EQ(I->alu_src_uniform_mask, 1u);
   EXPECT_EQ(I->alu_src_value[0], 240u);
}
TEST(Apple9Packer, UniformFloatSpecialMatchT8132Probes)
{
   const struct {
      agx_apple9_vir_opcode op;
      agx_apple9_encoding encoding;
      uint8_t bytes[10];
      unsigned size;
   } cases[] = {
      {AGX_APPLE9_VIR_FFLOOR, AGX_APPLE9_ENC_FLOAT_SPECIAL_UNIFORM, {0x2f,0x00,0x54,0x50,0x02,0xc0,0xb3,0x00,0x02,0x00}, 10},
      {AGX_APPLE9_VIR_FCEIL, AGX_APPLE9_ENC_FLOAT_SPECIAL_UNIFORM, {0x2f,0x00,0x54,0x50,0x02,0xc0,0xb3,0x00,0x04,0x00}, 10},
      {AGX_APPLE9_VIR_FTRUNC, AGX_APPLE9_ENC_FLOAT_SPECIAL_UNIFORM, {0x2f,0x00,0x54,0x50,0x02,0xc0,0xb3,0x00,0x06,0x00}, 10},
      {AGX_APPLE9_VIR_FROUND_EVEN, AGX_APPLE9_ENC_FLOAT_SPECIAL_UNIFORM, {0x2f,0x00,0x54,0x50,0x02,0xc0,0xb3,0x00,0x00,0x00}, 10},
      {AGX_APPLE9_VIR_FRSQ, AGX_APPLE9_ENC_FLOAT_SPECIAL_UNIFORM, {0xaf,0x01,0x54,0x50,0x02,0xc0,0xb3,0x00,0x00,0x00}, 10},
      {AGX_APPLE9_VIR_FEXP2, AGX_APPLE9_ENC_FLOAT_SPECIAL_UNIFORM, {0xaf,0x02,0x54,0x50,0x02,0xc0,0xb3,0x00,0x00,0x00}, 10},
      {AGX_APPLE9_VIR_FLOG2, AGX_APPLE9_ENC_FLOAT_SPECIAL_UNIFORM, {0x2f,0x02,0x54,0x50,0x02,0xc0,0xb3,0x00,0x00,0x00}, 10},
   };
   for (const auto &c : cases) {
      agx_apple9_vir_instr I = {};
      I.op = c.op; I.encoding = c.encoding; I.dest = 0; I.dest_components = 1;
      I.immediate = 2; I.alu_src_uniform_mask = 1; I.alu_src_value[0] = 240;
      const uint8_t phys[] = {40};
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, c.size);
      EXPECT_EQ(memcmp(packed.bytes, c.bytes, c.size), 0);
      I.alu_src_value[0] = 256;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
   }
}

TEST_F(Apple9Optimization, UniformFloatSpecialRemovesGprImport)
{
   auto zero = imm(0);
   auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 240);
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FLOG2,
      AGX_APPLE9_ENC_FLOAT_SPECIAL, &input, 1, 2);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *I = agx_apple9_definition(&p, p.output);
   ASSERT_NE(I, nullptr);
   EXPECT_EQ(I->nr_srcs, 0u);
   EXPECT_EQ(I->alu_src_uniform_mask, 1u);
   EXPECT_EQ(I->alu_src_value[0], 240u);
   uint8_t phys[8] = {};
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(I, phys, &packed, &reason)) << (reason ?: "");
   EXPECT_EQ(packed.length, 10u);
}

TEST_F(Apple9Optimization, ReciprocalDoesNotFoldUnvalidatedUniformSource)
{
   auto zero = imm(0);
   auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 240);
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRCP,
      AGX_APPLE9_ENC_FLOAT_SPECIAL, &input, 1, 2);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *I = agx_apple9_definition(&p, p.output);
   ASSERT_NE(I, nullptr);
   EXPECT_EQ(I->nr_srcs, 1u);
   EXPECT_EQ(I->alu_src_uniform_mask, 0u);
   EXPECT_EQ(I->encoding, AGX_APPLE9_ENC_FLOAT_SPECIAL);

   agx_apple9_vir_instr invalid = *I;
   invalid.encoding = AGX_APPLE9_ENC_FLOAT_SPECIAL_UNIFORM;
   invalid.nr_srcs = 0; invalid.dest = 0;
   invalid.alu_src_uniform_mask = 1; invalid.alu_src_value[0] = 240;
   uint8_t phys[] = {40};
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&invalid, phys, &packed, &reason));
}


TEST_F(Apple9Optimization, ImmutableUniformImportsFoldAcrossBlocksAndMasks)
{
   auto zero = imm(0);
   auto uniform = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 240);
   auto input = agx_apple9_vir_input(&p, 4);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_ELSE,
      AGX_APPLE9_ENC_EXEC_MASK_ELSE, nullptr, 0, 0));
   auto after_mask = add(input, uniform);
   agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
   auto after_block = add(input, uniform);
   p.output = add(after_mask, after_block);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   for (auto value : {after_mask, after_block}) {
      const auto *I = agx_apple9_definition(&p, value);
      ASSERT_NE(I, nullptr);
      EXPECT_EQ(I->nr_srcs, 1u);
      EXPECT_EQ(I->alu_src_uniform_mask, 2u);
      EXPECT_EQ(I->alu_src_value[1], 240u);
   }
   /* Register expressions remain scoped to their original active lanes. */
   EXPECT_EQ(agx_apple9_definition(&p, p.output)->src[0], after_mask);
   EXPECT_EQ(agx_apple9_definition(&p, p.output)->src[1], after_block);
}

TEST_F(Apple9Optimization, MutableUniformWindowKeepsCrossBlockImportsInGprs)
{
   auto zero = imm(0);
   auto uniform = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
      AGX_APPLE9_ENC_LOGIC_UNIFORM, &zero, 1, 240);
   auto input = agx_apple9_vir_input(&p, 4);
   agx_apple9_block_begin(&p, agx_apple9_block_create(&p));
   p.output = add(input, uniform);
   /* A later write can reach earlier blocks through a loop backedge. */
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_STORE_UNIFORM,
      AGX_APPLE9_ENC_STORE_UNIFORM, &input, 1, 240));
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *I = agx_apple9_definition(&p, p.output);
   ASSERT_NE(I, nullptr);
   EXPECT_EQ(I->nr_srcs, 2u);
   EXPECT_EQ(I->alu_src_uniform_mask, 0u);
}

TEST_F(Apple9Optimization, SelectXorSwapsComplementaryArmsAndKeepsOtherUses)
{
   for (uint32_t mask : {1u, 0xffffffffu}) {
      for (bool uniform_compare : {false, true}) {
         agx_apple9_vir_finish(&p);
         agx_apple9_vir_init(&p);
         auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, AGX_APPLE9_ENC_GET_SR, nullptr, 0, 0x10a0);
         auto zero = imm(0), one = imm(mask);
         auto compare = uniform_compare ? agx_apple9_vir_emit(&p,
            AGX_APPLE9_VIR_IOR_UNIFORM, AGX_APPLE9_ENC_LOGIC_UNIFORM,
            &zero, 1, 241) : imm(17);
         uint32_t selected[] = {input, compare, one, zero};
         auto original = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT,
            AGX_APPLE9_ENC_SELECT_GPR_WIDE, selected, 4, AGX_APPLE9_SELECT_ULT);
         uint32_t inverted[] = {one, original};
         auto result = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR,
            AGX_APPLE9_ENC_LOGIC_EXTENDED, inverted, 2, 0);
         p.output = add(original, result);
         ASSERT_TRUE(agx_apple9_optimize_vir(&p));
         ASSERT_TRUE(agx_apple9_analyze_uses(&p));
         auto S = agx_apple9_definition(&p, original);
         auto R = agx_apple9_definition(&p, result);
         ASSERT_EQ(S->op, AGX_APPLE9_VIR_SELECT);
         ASSERT_EQ(R->op, AGX_APPLE9_VIR_SELECT);
         EXPECT_EQ(R->alu_src_uniform_mask, uniform_compare ? 2u : 0u);
         if (uniform_compare) EXPECT_EQ(R->alu_src_value[1], 241u);
         EXPECT_EQ(R->src[0], input);
         /* An arm is an 8-bit literal or one of the last GPR sources. */
         auto arm = [&](const agx_apple9_vir_instr *I, unsigned k) {
            unsigned literals = I->alu_src_immediate_mask & 0xc;
            if (literals & (4u << k))
               return I->alu_src_value[2 + k];
            unsigned r = I->nr_srcs - (2 - util_bitcount(literals));
            if (k && !(literals & 4))
               ++r;
            auto D = agx_apple9_definition(&p, I->src[r]);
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
      auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, AGX_APPLE9_ENC_GET_SR, nullptr, 0, 0x10a0);
      uint32_t sources[] = {imm(literal), input};
      p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMAX,
         AGX_APPLE9_ENC_MINMAX_COMPACT, sources, 2, 0);
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      const auto *I = agx_apple9_definition(&p, p.output);
      ASSERT_EQ(I->op, AGX_APPLE9_VIR_FMAX);
      if (literal & 0x7fffffffu) {
         EXPECT_EQ(I->alu_src_immediate_mask, 2u);
         EXPECT_EQ(I->alu_src_value[1], literal);
         ASSERT_EQ(I->nr_srcs, 1u);
         EXPECT_EQ(I->src[0], input);
      } else {
         EXPECT_EQ(I->alu_src_immediate_mask, 0u);
         ASSERT_EQ(I->nr_srcs, 2u);
         EXPECT_EQ(I->src[1], input);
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
      auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, AGX_APPLE9_ENC_GET_SR, nullptr, 0, 0x10a0);
      auto other = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, AGX_APPLE9_ENC_GET_SR, nullptr, 0, 0x10a0 + (1));
      uint32_t sources[] = {imm(5), input, input, other};
      p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT,
         AGX_APPLE9_ENC_SELECT_GPR_WIDE, sources, 4, condition);
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      const auto *S = agx_apple9_definition(&p, p.output);
      ASSERT_EQ(S->op, AGX_APPLE9_VIR_SELECT);
      if ((condition & 0xff) == AGX_APPLE9_SELECT_ILT) {
         EXPECT_EQ(S->immediate, condition);
         EXPECT_EQ(S->alu_src_immediate_mask & 2, 2u);
         EXPECT_EQ(S->alu_src_value[1], 5u);
         EXPECT_EQ(S->src[0], input);
      } else {
         EXPECT_EQ(S->immediate, condition);
         EXPECT_EQ(S->alu_src_immediate_mask & 3, 0u);
      }
   }
}

TEST_F(Apple9Optimization, SelectXorKeepsNoncomplementaryArms)
{
   auto input = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, AGX_APPLE9_ENC_GET_SR, nullptr, 0, 0x10a0);
   uint32_t selected[] = {input, imm(17), imm(0), imm(3)};
   auto original = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT,
      AGX_APPLE9_ENC_SELECT_GPR_WIDE, selected, 4, AGX_APPLE9_SELECT_ULT);
   uint32_t inverted[] = {original, imm(1)};
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR,
      AGX_APPLE9_ENC_LOGIC_EXTENDED, inverted, 2, 0);
   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   ASSERT_TRUE(agx_apple9_analyze_uses(&p));
   EXPECT_EQ(agx_apple9_definition(&p, p.output)->op, AGX_APPLE9_VIR_IXOR);
}

TEST_F(Apple9Optimization, CseDeduplicatesIterAndCubeRespectingControlFlow)
{
   auto x = agx_apple9_vir_input(&p, 0);
   auto y = agx_apple9_vir_input(&p, 1);
   auto z = agx_apple9_vir_input(&p, 2);
   uint32_t xyz[] = {x, y, z};

   /* Duplicate VIR_ITER in the same block CSEs; across EXEC_MASK_PUSH it does not. */
   auto it0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ITER, AGX_APPLE9_ENC_ITER,
                                  nullptr, 0, 0);
   auto it1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ITER, AGX_APPLE9_ENC_ITER,
                                  nullptr, 0, 0);
   /* Duplicate VIR_CUBE (both 2-comp imm=0 and 1-comp imm=1) CSE in-block. */
   auto c0a = a9_tuple(&p, AGX_APPLE9_VIR_CUBE, AGX_APPLE9_ENC_CUBE, 2, xyz, 3, 0);
   auto c0b = a9_tuple(&p, AGX_APPLE9_VIR_CUBE, AGX_APPLE9_ENC_CUBE, 2, xyz, 3, 0);
   auto c1a = a9_alu3(&p, AGX_APPLE9_VIR_CUBE, AGX_APPLE9_ENC_CUBE, xyz[0], xyz[1], xyz[2], 1);
   auto c1b = a9_alu3(&p, AGX_APPLE9_VIR_CUBE, AGX_APPLE9_ENC_CUBE, xyz[0], xyz[1], xyz[2], 1);

   uint32_t s_it[] = {it0, it1};
   auto sum_it = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
                                     AGX_APPLE9_ENC_FLOAT2_COMPACT, s_it, 2, 0);
   uint32_t s_c0[] = {c0a + 1, c0b + 1};
   auto sum_c0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
                                     AGX_APPLE9_ENC_FLOAT2_COMPACT, s_c0, 2, 0);
   uint32_t s_c1[] = {c1a, c1b};
   auto sum_c1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
                                     AGX_APPLE9_ENC_FLOAT2_COMPACT, s_c1, 2, 0);

   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_PUSH,
      AGX_APPLE9_ENC_EXEC_MASK_PUSH, nullptr, 0, AGX_APPLE9_EXEC_MASK_SOURCE(0)));
   auto it_after = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ITER,
                                       AGX_APPLE9_ENC_ITER, nullptr, 0, 0);
   auto c1_after = a9_alu3(&p, AGX_APPLE9_VIR_CUBE, AGX_APPLE9_ENC_CUBE, xyz[0], xyz[1], xyz[2], 1);
   uint32_t s_cf[] = {it_after, c1_after};
   auto sum_cf = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
                                     AGX_APPLE9_ENC_FLOAT2_COMPACT, s_cf, 2, 0);
   uint32_t s_all0[] = {sum_it, sum_c0};
   auto t0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
                                 AGX_APPLE9_ENC_FLOAT2_COMPACT, s_all0, 2, 0);
   uint32_t s_all1[] = {sum_c1, sum_cf};
   auto t1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
                                 AGX_APPLE9_ENC_FLOAT2_COMPACT, s_all1, 2, 0);
   uint32_t s_out[] = {t0, t1};
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
                                  AGX_APPLE9_ENC_FLOAT2_COMPACT, s_out, 2, 0);

   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   EXPECT_EQ(agx_apple9_definition(&p, sum_it)->src[0], it0);
   EXPECT_EQ(agx_apple9_definition(&p, sum_it)->src[1], it0);
   EXPECT_EQ(agx_apple9_definition(&p, sum_c0)->src[0], c0a + 1);
   EXPECT_EQ(agx_apple9_definition(&p, sum_c0)->src[1], c0a + 1);
   EXPECT_EQ(agx_apple9_definition(&p, sum_c1)->src[0], c1a);
   EXPECT_EQ(agx_apple9_definition(&p, sum_c1)->src[1], c1a);
   /* Across EXEC_MASK_PUSH, CSE must NOT reuse pre-mask definitions. */
   EXPECT_EQ(agx_apple9_definition(&p, sum_cf)->src[0], it_after);
   EXPECT_EQ(agx_apple9_definition(&p, sum_cf)->src[1], c1_after);
}

TEST_F(Apple9Optimization, FoldSaturateDoesNotCrossStoreUniform)
{
   /* P0-C2: x = FADD(v, u7); STORE_UNIFORM u7 = new; y = FSAT(x).
    * fold_saturate must NOT move FADD past STORE_UNIFORM u7. */
   auto v = agx_apple9_vir_input(&p, 0);
   auto new_u = agx_apple9_vir_input(&p, 1);
   auto u7 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
                                 AGX_APPLE9_ENC_UNIFORM_MOVE, nullptr, 0, 7);
   uint32_t add_srcs[] = {v, u7};
   auto x = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
                                AGX_APPLE9_ENC_FLOAT2_COMPACT, add_srcs, 2, 0);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_STORE_UNIFORM, AGX_APPLE9_ENC_STORE_UNIFORM, &new_u, 1,
      7));
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FSAT,
                                  AGX_APPLE9_ENC_FLOAT2_IMMEDIATE_EXTENDED, &x,
                                  1, 0);

   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   const auto *out_ins = agx_apple9_definition(&p, p.output);
   ASSERT_NE(out_ins, nullptr);
   /* Output must stay a separate clamping FADD_IMM(x, 0) rather than relocating
    * FADD(v, u7) after STORE_UNIFORM u7! */
   EXPECT_EQ(out_ins->op, AGX_APPLE9_VIR_FADD_IMM);
   EXPECT_TRUE(out_ins->saturate);
   EXPECT_EQ(out_ins->alu_src_uniform_mask, 0u);
}

TEST_F(Apple9Optimization, Fp32SignFoldDoesNotCorruptHalfSource)
{
   /* P0-C3: After pass 1 folds UNPACK_HALF into FADD (src_half_mask = 1),
    * pass 2 (triggered by constants) must NOT fold IXOR 0x80000000 on the
    * packed 32-bit word into src_neg_mask on the low FP16 half. */
   auto raw = agx_apple9_vir_input(&p, 0);
   auto other = agx_apple9_vir_input(&p, 1);
   auto sign_mask = imm(0x80000000u);
   uint32_t xor_srcs[] = {raw, sign_mask};
   auto flipped = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR,
                                      AGX_APPLE9_ENC_LOGIC_EXTENDED, xor_srcs,
                                      2, 0);
   auto unpacked = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UNPACK_HALF,
                                       AGX_APPLE9_ENC_HALF_TO_FLOAT, &flipped,
                                       1, 0);
   uint32_t add_srcs[] = {unpacked, other};
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
                                  AGX_APPLE9_ENC_FLOAT2_COMPACT, add_srcs, 2,
                                  0);

   agx_apple9_uniform_constants constants = {};
   constants.base = 4;
   constants.count = 1;
   constants.values[0] = 0x3f800000u;
   ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, &constants));

   const auto *add = agx_apple9_definition(&p, p.output);
   ASSERT_NE(add, nullptr);
   EXPECT_EQ(add->op, AGX_APPLE9_VIR_FADD);
   EXPECT_EQ(add->src_half_mask, 1u);
   EXPECT_EQ(add->src_neg_mask, 0u);
   EXPECT_EQ(add->src[0], flipped);
}

TEST_F(Apple9Optimization, UniformInliningSkipsHalfSelectedSource)
{
   /* P0-C4: Constant uniform table must NOT inline a uniform into a slot that
    * already has src_half_mask set (uniform_mask & half_mask is illegal). */
   auto other = agx_apple9_vir_input(&p, 0);
   auto packed_half = imm(0x3c003c00u);
   auto unpacked = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UNPACK_HALF,
                                       AGX_APPLE9_ENC_HALF_TO_FLOAT,
                                       &packed_half, 1, 0);
   uint32_t add_srcs[] = {unpacked, other};
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
                                  AGX_APPLE9_ENC_FLOAT2_COMPACT, add_srcs, 2,
                                  0);

   agx_apple9_uniform_constants constants = {};
   constants.base = 4;
   constants.count = 1;
   constants.values[0] = 0x3c003c00u;
   ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, &constants));

   const auto *add = agx_apple9_definition(&p, p.output);
   ASSERT_NE(add, nullptr);
   EXPECT_EQ(add->alu_src_uniform_mask & add->src_half_mask, 0u);
   /* Also verify the resulting instruction actually packs cleanly. */
   const char *reason = nullptr;
   agx_apple9_packed_instruction packed = {};
   std::vector<uint8_t> phys(p.value_count, 0);
   for (unsigned v = 0; v < p.value_count; ++v)
      phys[v] = (uint8_t)(v % 32);
   EXPECT_TRUE(agx_apple9_pack_vir_instruction(add, phys.data(), &packed, &reason))
      << (reason ?: "");
}

TEST_F(Apple9Optimization, FoldUniformStoresRejectsHalfAndHiMasks)
{
   /* P0-C5: fold_uniform_stores must NOT drop src_half_mask / src_hi_mask when
    * fusing an integer ALU into STORE_UNIFORM. */
   auto a = agx_apple9_vir_input(&p, 0);
   auto b = agx_apple9_vir_input(&p, 1);
   uint32_t srcs[] = {a, b};
   auto sum = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD,
                                  AGX_APPLE9_ENC_INT_ADD_EXTENDED, srcs, 2, 0);
   auto *add = agx_apple9_last_instr(&p);
   add->src_half_mask = 1;
   add->src_hi_mask = 1;
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_STORE_UNIFORM, AGX_APPLE9_ENC_STORE_UNIFORM, &sum, 1,
      4));
   auto *store = agx_apple9_last_instr(&p);

   ASSERT_TRUE(agx_apple9_optimize_vir(&p));
   EXPECT_EQ(store->encoding, AGX_APPLE9_ENC_STORE_UNIFORM);
   EXPECT_EQ(store->nr_srcs, 1u);
}

TEST_F(Apple9Optimization, SinglePassConstantsPreferMinifloatAndCommuteFma)
{
   /* P1-6: single-pass agx_apple9_optimize_vir_with_constants prefers
    * encodable minifloat literals over constant-table uniforms and commutes
    * FMA(minifloat_imm, uniform_const, acc) -> FMA(uniform_const, minifloat_imm, acc). */
   auto acc = agx_apple9_vir_input(&p, 0);
   auto lit_one = imm(0x3f800000u);      /* 1.0f: encodable minifloat */
   auto non_lit = imm(0x40490fdbu);      /* pi: only in constant table */
   uint32_t srcs[] = {lit_one, non_lit, acc};
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMA,
                                  AGX_APPLE9_ENC_FLOAT3_EXTENDED, srcs, 3, 0);

   struct agx_apple9_uniform_constants constants = {};
   constants.base = 12;
   constants.count = 2;
   constants.values[0] = 0x3f800000u; /* 1.0f also present in constant table */
   constants.values[1] = 0x40490fdbu; /* pi in u13 */
   ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, &constants));

   const auto *fma = agx_apple9_definition(&p, p.output);
   ASSERT_NE(fma, nullptr);
   /* Slot 0 gets u13 (pi), slot 1 gets immediate 1.0f, slot 2 stays GPR acc. */
   EXPECT_EQ(fma->alu_src_uniform_mask, 1u);
   EXPECT_EQ(fma->alu_src_value[0], 13u);
   EXPECT_EQ(fma->alu_src_immediate_mask, 2u);
   EXPECT_EQ(fma->alu_src_value[1], 0x3f800000u);
   EXPECT_EQ(fma->nr_srcs, 1u);
   EXPECT_EQ(fma->src[0], acc);
}

TEST_F(Apple9Optimization, SinglePassUniformSignMaskStillFoldsToNegate)
{
   /* When 0x80000000 is in the constant table, single-pass optimization turns
    * IXOR(x, 0x80000000) into a 1-src uniform IXOR before visiting FADD;
    * select_float_sources must still fold it into FADD's negate modifier. */
   auto x = agx_apple9_vir_input(&p, 0);
   auto y = agx_apple9_vir_input(&p, 1);
   auto sign_bit = imm(0x80000000u);
   uint32_t xor_srcs[] = {x, sign_bit};
   auto neg_x = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR,
                                    AGX_APPLE9_ENC_LOGIC_EXTENDED, xor_srcs, 2, 0);
   uint32_t add_srcs[] = {neg_x, y};
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
                                  AGX_APPLE9_ENC_FLOAT2_COMPACT, add_srcs, 2, 0);

   struct agx_apple9_uniform_constants constants = {};
   constants.base = 10;
   constants.count = 1;
   constants.values[0] = 0x80000000u;
   ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, &constants));

   const auto *fadd = agx_apple9_definition(&p, p.output);
   ASSERT_NE(fadd, nullptr);
   EXPECT_EQ(fadd->src_neg_mask, 1u);
   EXPECT_EQ(fadd->nr_srcs, 2u);
   EXPECT_EQ(fadd->src[0], x);
   EXPECT_EQ(fadd->src[1], y);
}
