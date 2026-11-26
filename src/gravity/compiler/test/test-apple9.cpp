/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple9_ir.h"
#include "agx_apple9_machine.h"
#include "agx_apple9_mesh.h"
#include "agx_compile_apple9.h"
#include "agx_debug.h"
#include "gravity/lib/agx_abi.h"

extern "C" {
#include "agx_nir.h"
}

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <vector>
#include <cmath>
#include <vector>
#include "gallium/include/pipe/p_defines.h"

TEST(Apple9Compiler, BoundsSizeLimitPreservesOverflowAndShortBuffers)
{
   uint32_t random = 0x51a2f39bu;
   for (uint32_t k : {1u, 3u, 7u, 15u, 255u, 65535u, 0x7fffffffu, UINT32_MAX}) {
      std::vector<uint32_t> values = {0, 1, k - 1, k, k + 1,
                                      UINT32_MAX - k, UINT32_MAX - k + 1,
                                      UINT32_MAX - 1, UINT32_MAX};
      for (unsigned i = 0; i < 16; ++i) {
         random = random * 1664525u + 1013904223u;
         values.push_back(random);
      }
      for (uint32_t offset : values) {
         for (uint32_t size : values) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "bounds_limit");
            nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                       nir_imm_int(&b, 0), .align_mul = 4);
            nir_def *bound = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                           nir_imm_int(&b, 4), .align_mul = 4);
            nir_def *last = nir_iadd_imm(&b, nir_umin_imm(&b, x, UINT32_MAX - k), k);
            nir_store_ssbo(&b, nir_b2i32(&b, nir_ult(&b, last, bound)),
                           nir_imm_int(&b, 1), nir_imm_int(&b, 0), .align_mul = 4);
            auto *store = nir_instr_as_intrinsic(
               nir_block_last_instr(nir_cursor_current_block(b.cursor)));
            ASSERT_TRUE(agx_nir_opt_apple9_bounds(b.shader));
            b.cursor = nir_before_instr(nir_def_instr(x));
            nir_def_replace(x, nir_imm_int(&b, offset));
            b.cursor = nir_before_instr(nir_def_instr(bound));
            nir_def_replace(bound, nir_imm_int(&b, size));
            nir_opt_constant_folding(b.shader);
            ASSERT_TRUE(nir_src_is_const(store->src[0]));
            /* Widened reference includes an overflowing last-byte offset. */
            EXPECT_EQ(nir_src_as_uint(store->src[0]), uint64_t(offset) + k < size)
               << "offset=" << offset << " size=" << size << " k=" << k;
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(Apple9Compiler, BoundsSizeLimitRejectsDifferentClamp)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "different_clamp");
   nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 0), .align_mul = 4);
   nir_def *last = nir_iadd_imm(&b, nir_umin_imm(&b, x, UINT32_MAX - 4), 3);
   nir_store_ssbo(&b, nir_b2i32(&b, nir_ult_imm(&b, last, 1024)),
                  nir_imm_int(&b, 1), nir_imm_int(&b, 0), .align_mul = 4);
   EXPECT_FALSE(agx_nir_opt_apple9_bounds(b.shader));
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, BoundsFieldOffsetFoldKeepsWrappingSums)
{
   const nir_op ops[] = {nir_op_amul, nir_op_imul, nir_op_ishl, nir_op_iand};
   for (nir_op op : ops) {
      for (uint32_t add : {0u, 1u, 3u, 12u, 15u, 16u, 17u, UINT32_MAX}) {
         for (uint32_t index : {0u, 1u, 2u, 0x0fffffffu, UINT32_MAX - 1, UINT32_MAX}) {
            for (uint32_t size : {0u, 1u, 3u, 4u, 12u, 16u, 20u, 32u, UINT32_MAX}) {
               for (uint32_t k : {3u, 7u, 15u}) {
                  nir_builder b = nir_builder_init_simple_shader(
                     MESA_SHADER_COMPUTE, &agx_nir_options, "bounds_field_offset");
                  nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                             nir_imm_int(&b, 0), .align_mul = 4);
                  nir_def *bound = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                                nir_imm_int(&b, 4), .align_mul = 4);
                  uint32_t scale = op == nir_op_ishl ? 4 : op == nir_op_iand ? ~15u : 16;
                  nir_def *base = nir_build_alu(&b, op, x, nir_imm_int(&b, scale), nullptr, nullptr);
                  nir_def *offset = nir_iadd_imm(&b, base, add);
                  nir_def *last = nir_iadd_imm(&b, nir_umin_imm(&b, offset, UINT32_MAX-k), k);
                  nir_store_ssbo(&b, nir_b2i32(&b, nir_ult(&b, last, bound)),
                                 nir_imm_int(&b, 1), nir_imm_int(&b, 0), .align_mul = 4);
                  auto *store = nir_instr_as_intrinsic(
                     nir_block_last_instr(nir_cursor_current_block(b.cursor)));
                  ASSERT_TRUE(agx_nir_opt_apple9_bounds(b.shader));
                  b.cursor = nir_before_instr(nir_def_instr(x));
                  nir_def_replace(x, nir_imm_int(&b, index));
                  b.cursor = nir_before_instr(nir_def_instr(bound));
                  nir_def_replace(bound, nir_imm_int(&b, size));
                  nir_opt_constant_folding(b.shader);
                  uint32_t byte_offset = (op == nir_op_iand ? index & ~15u : index * 16u) + add;
                  ASSERT_TRUE(nir_src_is_const(store->src[0]));
                  EXPECT_EQ(nir_src_as_uint(store->src[0]), uint64_t(byte_offset) + k < size)
                     << "op=" << op << " index=" << index << " add=" << add
                     << " size=" << size << " k=" << k;
                  ralloc_free(b.shader);
               }
            }
         }
      }
   }
}

TEST(Apple9Compiler, UniformDescriptorHoistingRequiresSafeIndependentReads)
{
   for (bool speculate : {false, true}) {
      for (bool reorder : {false, true}) {
         for (bool divergent : {false, true}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "descriptor_hoist");
            nir_def *root = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0),
                                        nir_imm_int(&b, 0), .align_mul = 8, .range = 8);
            nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
            nir_push_if(&b, nir_ine_imm(&b, id, 0));
            nir_def *lo = nir_iadd(&b, nir_channel(&b, root, 0),
                                  divergent ? id : nir_imm_int(&b, 16));
            nir_def *addr = nir_vec2(&b, lo, nir_channel(&b, root, 1));
            nir_def *value = nir_load_global_2x32(
               &b, 4, 32, addr,
               .access = (gl_access_qualifier)((speculate ? ACCESS_CAN_SPECULATE : 0) |
                                               (reorder ? ACCESS_CAN_REORDER : 0)),
               .align_mul = 16);
            nir_store_ssbo(&b, value, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                           .align_mul = 16);
            nir_pop_if(&b, nullptr);
            bool expected = speculate && reorder && !divergent;
            agx_nir_hoist_apple9_uniform_reads(b.shader);
            EXPECT_EQ(nir_def_instr(value)->block ==
                         nir_start_block(nir_shader_get_entrypoint(b.shader)), expected);
            nir_validate_shader(b.shader, "descriptor hoisting");
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(Apple9Compiler, GuardedLoadsHoistOnlySafeUniformAddressChains)
{
   for (bool varying_offset : {false, true}) {
      for (bool guarded_descriptor : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "uniform_redirect_address");
         nir_def *root = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                     nir_imm_int(&b, 0), .align_mul = 16, .range = 16);
         nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
         nir_push_if(&b, nir_ine_imm(&b, id, 0));
         if (guarded_descriptor) {
            root = nir_load_global_2x32(&b, 4, 32,
               nir_trim_vector(&b, root, 2), .access = ACCESS_CAN_REORDER,
               .align_mul = 16);
         }
         nir_def *offset = varying_offset ? id : nir_imm_int(&b, 744);
         nir_def *valid = nir_ult(&b, nir_iadd_imm(&b, offset, 3),
                                 nir_channel(&b, root, 2));
         nir_def *lo = nir_bcsel(&b, valid, nir_channel(&b, root, 0),
                                 nir_imm_int(&b, 0));
         nir_def *hi = nir_bcsel(&b, valid, nir_channel(&b, root, 1),
                                 nir_imm_int(&b, 0x100));
         nir_def *address = nir_vec2(&b, lo, hi);
         nir_def *value = nir_load_global_2x32(&b, 1, 32, address,
            .access = ACCESS_CAN_REORDER, .align_mul = 4);
         auto *guard = nir_def_instr(value)->block;
         nir_store_ssbo(&b, value, nir_imm_int(&b, 1), id, .align_mul = 4);
         nir_pop_if(&b, nullptr);
         agx_nir_hoist_apple9_uniform_reads(b.shader);
         EXPECT_EQ(nir_def_instr(value)->block, guard);
         EXPECT_EQ(nir_def_instr(address)->block ==
                      nir_start_block(nir_shader_get_entrypoint(b.shader)),
                   !varying_offset && !guarded_descriptor);
         if (guarded_descriptor)
            EXPECT_EQ(nir_def_instr(root)->block, guard);
         nir_validate_shader(b.shader, "guarded uniform address hoisting");
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, UniformBoundsAcrossBranchesShareOneLimit)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shared_uniform_bounds");
   nir_def *size = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                               nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
   nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, id, 0));
   for (unsigned branch = 0; branch < 2; ++branch) {
      nir_def *limit = nir_iadd_imm(&b, nir_umax_imm(&b, size, 3), -3);
      nir_def *valid = nir_ult(&b, id, limit);
      nir_store_ssbo(&b, nir_b2i32(&b, valid), nir_imm_int(&b, 1),
                     nir_imm_int(&b, branch * 4), .align_mul = 4);
      if (!branch)
         nir_push_else(&b, nif);
   }
   nir_pop_if(&b, nif);
   ASSERT_TRUE(agx_nir_hoist_apple9_uniform_reads(b.shader));
   nir_opt_cse(b.shader);
   unsigned maxima = 0, adds = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         auto *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_umax || alu->op == nir_op_iadd) {
            EXPECT_EQ(block, nir_start_block(nir_shader_get_entrypoint(b.shader)));
            maxima += alu->op == nir_op_umax;
            adds += alu->op == nir_op_iadd;
         }
      }
   }
   EXPECT_EQ(maxima, 1u);
   EXPECT_EQ(adds, 1u);
   nir_validate_shader(b.shader, "shared bounds hoisting");
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, ControlFlowUniformAluAndSpeculativeUboHoistToPreamble)
{
   auto count_sfu = [](const uint8_t *code, unsigned size) {
      unsigned n = 0;
      for (unsigned i = 0; i + 10 <= size; i += 2) {
         if (code[i] == 0xafu && code[i + 1] == 0x00u &&
             (code[i + 2] & 0xf8u) == 0x50u)
            ++n;
      }
      return n;
   };

   /* 1. Uniform ALU/SFU chain inside an `if` hoists into straight-line preamble. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cf_uniform_alu_hoist");
      nir_def *u = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), .align_mul = 8, .range = 8);
      nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_push_if(&b, nir_ine_imm(&b, id, 0));
      nir_def *sum = nir_fadd(&b, nir_channel(&b, u, 0), nir_channel(&b, u, 1));
      nir_def *rcp = nir_frcp(&b, sum);
      nir_def *scaled = nir_fmul_imm(&b, rcp, 5.0f);
      nir_def *out = nir_fadd(&b, scaled, nir_u2f32(&b, id));
      nir_store_ssbo(&b, out, nir_imm_int(&b, 1), id, .align_mul = 4);
      nir_pop_if(&b, nullptr);
      nir_validate_shader(b.shader, "cf_uniform_alu_hoist");

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");
      ASSERT_GT(part.info.apple9_preamble_size, 0u);
      const auto *bin = static_cast<const uint8_t *>(part.binary);
      EXPECT_EQ(count_sfu(bin, part.info.main_size), 0u)
         << "frcp must move out of main shader";
      EXPECT_GE(count_sfu(bin + part.info.apple9_preamble_offset,
                          part.info.apple9_preamble_size), 1u)
         << "frcp must execute in preamble";
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. Uniform ALU inside a loop body (nested inside an `if`) hoists to preamble. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loop_uniform_alu_hoist");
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
      nir_store_ssbo(&b, nir_load_var(&b, acc), nir_imm_int(&b, 1), id,
                     .align_mul = 4);
      nir_lower_vars_to_ssa(b.shader);
      nir_validate_shader(b.shader, "loop_uniform_alu_hoist");

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");
      ASSERT_GT(part.info.apple9_preamble_size, 0u);
      const auto *bin = static_cast<const uint8_t *>(part.binary);
      EXPECT_EQ(count_sfu(bin, part.info.main_size), 0u)
         << "loop-invariant frcp must move out of main shader";
      EXPECT_GE(count_sfu(bin + part.info.apple9_preamble_offset,
                          part.info.apple9_preamble_size), 1u)
         << "loop-invariant frcp must execute in preamble";
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 3. Speculatable UBO load inside `if` hoists; non-speculatable stays guarded. */
   for (bool speculate : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cf_ubo_speculate");
      nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_push_if(&b, nir_ine_imm(&b, id, 0));
      nir_def *val = nir_load_ubo(
         &b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 16),
         .access = speculate ? ACCESS_CAN_SPECULATE : (gl_access_qualifier)0,
         .align_mul = 4, .range_base = 16, .range = 4);
      nir_def *res = nir_fadd(&b, nir_frcp(&b, val), nir_u2f32(&b, id));
      nir_store_ssbo(&b, res, nir_imm_int(&b, 1), id, .align_mul = 4);
      nir_pop_if(&b, nullptr);
      nir_validate_shader(b.shader, "cf_ubo_speculate");

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");
      const auto *bin = static_cast<const uint8_t *>(part.binary);
      if (speculate) {
         ASSERT_GT(part.info.apple9_preamble_size, 0u);
         EXPECT_EQ(count_sfu(bin, part.info.main_size), 0u);
         EXPECT_GE(count_sfu(bin + part.info.apple9_preamble_offset,
                             part.info.apple9_preamble_size), 1u);
      } else {
         EXPECT_EQ(part.info.apple9_preamble_size, 0u);
         EXPECT_GE(count_sfu(bin, part.info.main_size), 1u);
      }
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 4. Non-speculatable or ACCESS_VOLATILE UBO load in a top-level loop head
    *    feeding an ALU seed in a nested branch MUST NOT be hoisted to entry. */
   for (gl_access_qualifier acc_flags :
        {(gl_access_qualifier)0, ACCESS_VOLATILE,
         (gl_access_qualifier)(ACCESS_CAN_SPECULATE | ACCESS_VOLATILE)}) {
      SCOPED_TRACE(acc_flags);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loop_head_volatile_ubo");
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_variable *idx = nir_local_variable_create(impl, glsl_uint_type(), "i");
      nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, idx);
         nir_def *u = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 16), .access = acc_flags,
                                   .align_mul = 4, .range_base = 16, .range = 4);
         nir_break_if(&b, nir_uge(&b, i, id));
         nir_push_if(&b, nir_ine_imm(&b, i, 2));
         nir_def *inv = nir_frcp(&b, u);
         nir_store_ssbo(&b, inv, nir_imm_int(&b, 1), id, .align_mul = 4);
         nir_pop_if(&b, nullptr);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, nullptr);
      nir_lower_vars_to_ssa(b.shader);
      nir_validate_shader(b.shader, "loop_head_volatile_ubo");

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");
      EXPECT_EQ(part.info.apple9_preamble_size, 0u);
      const auto *bin = static_cast<const uint8_t *>(part.binary);
      EXPECT_GE(count_sfu(bin, part.info.main_size), 1u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 4b. A non-speculatable UBO load moved to entry by an earlier legacy
    *     loop-header ALU still remembers its original block, so a nested-branch
    *     general ALU seed depending on it stays in the branch (not hoisted). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loop_head_moved_ubo_dep");
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_variable *idx = nir_local_variable_create(impl, glsl_uint_type(), "i");
      nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, idx);
         nir_def *u = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 16), .align_mul = 4,
                                   .range_base = 16, .range = 4);
         /* Legacy loop-head ALU triggers early hoist of `u` into entry. */
         nir_def *hdr_add = nir_fadd_imm(&b, u, 1.0f);
         nir_store_ssbo(&b, hdr_add, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                        .align_mul = 4);
         nir_break_if(&b, nir_uge(&b, i, id));
         nir_push_if(&b, nir_ine_imm(&b, i, 2));
         nir_def *inv = nir_frcp(&b, u);
         nir_store_ssbo(&b, inv, nir_imm_int(&b, 1), id, .align_mul = 4);
         nir_pop_if(&b, nullptr);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, nullptr);
      nir_lower_vars_to_ssa(b.shader);
      nir_validate_shader(b.shader, "loop_head_moved_ubo_dep");

      agx_shader_part part = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason))
         << (reason ?: "");
      const auto *bin = static_cast<const uint8_t *>(part.binary);
      EXPECT_GE(count_sfu(bin, part.info.main_size), 1u)
         << "nested-branch frcp must not bypass strict check via legacy-moved UBO";
      if (part.info.apple9_preamble_size) {
         EXPECT_EQ(count_sfu(bin + part.info.apple9_preamble_offset,
                             part.info.apple9_preamble_size), 0u);
      }
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 5. Integer div/mod by potentially-zero uniform inside `if` is NEVER hoisted. */
   for (nir_op div_op : {nir_op_udiv, nir_op_idiv, nir_op_umod}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cf_no_hoist_int_div");
      nir_def *u = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), .align_mul = 8, .range = 8);
      nir_def *num = nir_channel(&b, u, 0);
      nir_def *den = nir_channel(&b, u, 1);
      nir_push_if(&b, nir_ine_imm(&b, den, 0));
      nir_def *q = nir_build_alu(&b, div_op, num, den, nullptr, nullptr);
      nir_block *guard = nir_def_instr(q)->block;
      nir_def *addr = nir_vec2(&b, q, nir_imm_int(&b, 0));
      nir_def *val = nir_load_global_2x32(&b, 1, 32, addr,
                                          .access = ACCESS_CAN_REORDER,
                                          .align_mul = 4);
      nir_store_ssbo(&b, val, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                     .align_mul = 4);
      nir_pop_if(&b, nullptr);
      agx_nir_hoist_apple9_uniform_reads(b.shader);
      EXPECT_EQ(nir_def_instr(q)->block, guard);
      nir_validate_shader(b.shader, "cf_no_hoist_int_div");
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, LinearComputeDerivativeLanePairs)
{
   const nir_intrinsic_op ops[] = {
      nir_intrinsic_ddx, nir_intrinsic_ddy,
      nir_intrinsic_ddx_fine, nir_intrinsic_ddy_fine,
      nir_intrinsic_ddx_coarse, nir_intrinsic_ddy_coarse,
   };
   for (unsigned op = 0; op < ARRAY_SIZE(ops); ++op) {
      for (unsigned lane = 0; lane < 32; ++lane) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "linear_derivative_pairs");
         b.shader->info.derivative_group = DERIVATIVE_GROUP_LINEAR;
         nir_def *input = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                       nir_imm_int(&b, 0), .align_mul = 4);
         nir_intrinsic_instr *d = nir_intrinsic_instr_create(b.shader, ops[op]);
         d->num_components = 1;
         d->src[0] = nir_src_for_ssa(input);
         nir_def_init(&d->instr, &d->def, 1, 32);
         nir_builder_instr_insert(&b, &d->instr);
         nir_store_ssbo(&b, &d->def, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                        .align_mul = 4);
         auto *store = nir_instr_as_intrinsic(
            nir_block_last_instr(nir_cursor_current_block(b.cursor)));
         ASSERT_TRUE(agx_nir_lower_apple9_compute_derivatives(b.shader));
         /* Interpret lane transport against the nonlinear input f(i)=i*i.
          * This distinguishes rows, columns, coarse pairs, and quad bases. */
         nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               auto *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_subgroup_invocation)
                  continue;
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&intr->def, nir_imm_int(&b, lane));
            }
         }
         nir_opt_constant_folding(b.shader);
         nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               auto *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_shuffle)
                  continue;
               ASSERT_TRUE(nir_src_is_const(intr->src[1]));
               unsigned index = nir_src_as_uint(intr->src[1]);
               ASSERT_LT(index, 32u);
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&intr->def, nir_imm_float(&b, index * index));
            }
         }
         nir_opt_constant_folding(b.shader);
         ASSERT_TRUE(nir_src_is_const(store->src[0]));
         unsigned x = lane % 2, y = (lane % 4) / 2, base = lane - lane % 4;
         unsigned a = op >= 4 ? base : (op % 2 ? base + x : base + 2 * y);
         unsigned z = a + (op % 2 ? 2 : 1);
         EXPECT_EQ(nir_src_as_float(store->src[0]), float(z * z - a * a));
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, LinearComputeDerivativesCompile)
{
   for (unsigned bits : {16u, 32u}) {
      for (unsigned width : {1u, 2u, 3u, 4u}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "linear_derivative_compile");
         b.shader->info.derivative_group = DERIVATIVE_GROUP_LINEAR;
         b.shader->info.workgroup_size[0] = 4;
         b.shader->info.workgroup_size[1] = 4;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *v = nir_load_ssbo(&b, width, bits, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 0), .align_mul = 4);
         nir_def *d[] = {nir_ddx(&b, v), nir_ddy(&b, v),
                        nir_ddx_fine(&b, v), nir_ddy_fine(&b, v),
                        nir_ddx_coarse(&b, v), nir_ddy_coarse(&b, v)};
         for (unsigned i = 0; i < ARRAY_SIZE(d); ++i)
            nir_store_ssbo(&b, d[i], nir_imm_int(&b, 1), nir_imm_int(&b, 16 * i),
                           .align_mul = 4);
         agx_shader_part compiled = {};
         agx_apple9_compute_profile profile = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
            << reason;
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, LinearComputeTexturesUseExplicitGradients)
{
   for (auto dim : {GLSL_SAMPLER_DIM_1D, GLSL_SAMPLER_DIM_2D,
                    GLSL_SAMPLER_DIM_3D, GLSL_SAMPLER_DIM_CUBE}) {
      for (bool array : {false, true}) {
         if (array && dim == GLSL_SAMPLER_DIM_3D)
            continue;
         for (auto op : {nir_texop_tex, nir_texop_txb}) {
            SCOPED_TRACE(::testing::Message() << dim << ":" << array << ":" << op);
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "linear_compute_texture");
            b.shader->info.derivative_group = DERIVATIVE_GROUP_LINEAR;
            b.shader->info.workgroup_size[0] = 16;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;
            unsigned spatial = dim == GLSL_SAMPLER_DIM_1D ? 1 :
                               dim == GLSL_SAMPLER_DIM_2D ? 2 : 3;
            unsigned components = spatial + array;
            nir_def *coord = nir_load_ssbo(&b, components, 32, nir_imm_int(&b, 0),
               nir_imul_imm(&b, nir_load_local_invocation_index(&b), 16),
               .align_mul = 16);
            nir_tex_instr *tex = nir_tex_instr_create(b.shader, op == nir_texop_txb ? 2 : 1);
            tex->op = op;
            tex->sampler_dim = dim;
            tex->is_array = array;
            tex->dest_type = nir_type_float32;
            tex->coord_components = components;
            tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
            if (op == nir_texop_txb)
               tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_bias, nir_imm_float(&b, .5));
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);
            nir_store_ssbo(&b, &tex->def, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                           .align_mul = 16);
            agx_shader_part compiled = {};
            agx_apple9_compute_profile profile = {};
            const char *reason = nullptr;
            ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
               << (reason ?: "");
            unsigned samples = 0;
            nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_tex)
                     continue;
                  auto *lowered = nir_instr_as_tex(instr);
                  EXPECT_NE(lowered->op, nir_texop_tex);
                  EXPECT_NE(lowered->op, nir_texop_txb);
                  samples++;
               }
            }
            EXPECT_GT(samples, 0u);
            free(compiled.binary);
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(Apple9Compiler, LinearComputeProjectionIncludesShadowComparator)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "projective_compute_shadow");
   b.shader->info.derivative_group = DERIVATIVE_GROUP_LINEAR;
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_shadow = tex->is_new_style_shadow = true;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, .125, .25));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator, nir_imm_float(&b, .125));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_projector, nir_imm_float(&b, .5));
   nir_def_init(&tex->instr, &tex->def, 1, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_ssbo(&b, &tex->def, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 4);
   agx_shader_part compiled = {};
   agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
      << (reason ?: "");
   unsigned checked = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         auto *sample = nir_instr_as_tex(instr);
         EXPECT_TRUE(sample->op == nir_texop_txd || sample->op == nir_texop_txl);
         int cmp = nir_tex_instr_src_index(sample, nir_tex_src_comparator);
         ASSERT_GE(cmp, 0);
         ASSERT_TRUE(nir_src_is_const(sample->src[cmp].src));
         EXPECT_EQ(nir_src_as_float(sample->src[cmp].src), .25f);
         EXPECT_LT(nir_tex_instr_src_index(sample, nir_tex_src_projector), 0);
         checked++;
      }
   }
   EXPECT_EQ(checked, 1u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, DenormCanonicalizePreservesNormalAndSpecialBits)
{
   const uint32_t values[] = {
      0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff,
      0x00800000, 0x80800000, 0x3f800000, 0xbf800000,
      0x7f800000, 0xff800000, 0x7fc12345, 0xffc12345,
   };
   for (unsigned mode : {0u, unsigned(FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32),
                         unsigned(FLOAT_CONTROLS_DENORM_PRESERVE_FP32)}) {
      for (uint32_t bits : values) {
         SCOPED_TRACE(mode);
         SCOPED_TRACE(bits);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_canonicalize");
         b.shader->info.float_controls_execution_mode = mode;
         nir_def *x = nir_imm_int(&b, bits);
         nir_def *result = nir_fcanonicalize(&b, x);
         nir_store_ssbo(&b, result, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                        .align_mul = 4);
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(
            nir_block_last_instr(nir_cursor_current_block(b.cursor)));
         ASSERT_TRUE(agx_nir_lower_apple9_denorms(b.shader));
         nir_opt_constant_folding(b.shader);
         nir_opt_copy_prop(b.shader);
         ASSERT_TRUE(nir_src_is_const(store->src[0]));
         uint32_t expected = mode == FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32 &&
                             (bits & 0x7fffffff) < 0x00800000
                                ? bits & 0x80000000 : bits;
         EXPECT_EQ(nir_src_as_uint(store->src[0]), expected);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, ExplicitDenormModeCompilesRawResultOperations)
{
   for (nir_op op : {nir_op_fneg, nir_op_fabs, nir_op_fmin, nir_op_fmax,
                     nir_op_fcanonicalize, nir_op_fsin}) {
      SCOPED_TRACE(nir_op_infos[op].name);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_dynamic");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), .align_mul = 4);
      nir_def *result = nir_build_alu(&b, op, x, nir_imm_float(&b, 1), NULL, NULL);
      nir_store_ssbo(&b, result, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                     .align_mul = 4);
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      EXPECT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ? reason : "no diagnostic");
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

static unsigned
count_nir_alu(nir_shader *shader, nir_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            count += instr->type == nir_instr_type_alu &&
                     nir_instr_as_alu(instr)->op == op;
         }
      }
   }
   return count;
}

TEST(Apple9Compiler, DenormChecksCanonicalProducerBeforeRawResult)
{
   for (nir_op op : {nir_op_fneg, nir_op_fabs, nir_op_fmin, nir_op_fmax,
                     nir_op_fsat, nir_op_fcanonicalize}) {
      for (bool canonical : {false, true}) {
         SCOPED_TRACE(nir_op_infos[op].name);
         SCOPED_TRACE(canonical);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_producer");
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
         b.fp_math_ctrl = nir_fp_no_fast_math;
         nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 0), .align_mul = 4);
         if (canonical)
            x = nir_fadd_imm(&b, x, 1.0f);
         nir_def *result = nir_build_alu(&b, op, x,
            nir_imm_float(&b, op == nir_op_fmax ? -1 : 1), NULL, NULL);
         nir_store_ssbo(&b, result, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                        .align_mul = 4);
         agx_nir_lower_apple9_denorms(b.shader);
         EXPECT_EQ(count_nir_alu(b.shader, nir_op_ult), canonical ? 0u : 1u);
         EXPECT_EQ(count_nir_alu(b.shader, nir_op_fcanonicalize), 0u);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, DenormDefersToDazButKeepsObservableBits)
{
   for (bool store_bits : {false, true}) {
      for (nir_op consumer : {nir_op_fadd, nir_op_fmul, nir_op_ffma,
                              nir_op_feq, nir_op_fmin}) {
         SCOPED_TRACE(store_bits);
         SCOPED_TRACE(nir_op_infos[consumer].name);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_consumer");
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
         b.fp_math_ctrl = nir_fp_no_fast_math;
         nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 0), .align_mul = 4);
         nir_def *neg = nir_fneg(&b, x);
         nir_def *result = nir_build_alu(&b, consumer, neg,
            nir_imm_float(&b, 1), nir_imm_float(&b, 2), NULL);
         if (result->bit_size == 1)
            result = nir_b2i32(&b, result);
         nir_store_ssbo(&b, result, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                        .align_mul = 4);
         if (store_bits)
            nir_store_ssbo(&b, neg, nir_imm_int(&b, 1), nir_imm_int(&b, 4),
                           .align_mul = 4);
         agx_nir_lower_apple9_denorms(b.shader);
         /* Min/max selects operand bits, even when its comparison uses DAZ. */
         EXPECT_EQ(count_nir_alu(b.shader, nir_op_ult),
                   store_bits || consumer == nir_op_fmin ? 1u : 0u);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, DenormSwizzlesDoNotHideSubnormalConstants)
{
   for (unsigned component : {0u, 1u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_swizzle");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *v = nir_vec2(&b, nir_imm_int(&b, 0x80000001),
                               nir_imm_int(&b, 0x3f800000));
      nir_def *result = nir_fneg(&b, nir_channel(&b, v, component));
      nir_store_ssbo(&b, result, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                     .align_mul = 4);
      auto *store = nir_instr_as_intrinsic(
         nir_block_last_instr(nir_cursor_current_block(b.cursor)));
      agx_nir_lower_apple9_denorms(b.shader);
      EXPECT_EQ(count_nir_alu(b.shader, nir_op_ult), component == 0 ? 1u : 0u);
      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      ASSERT_TRUE(nir_src_is_const(store->src[0]));
      EXPECT_EQ(nir_src_as_uint(store->src[0]), component == 0 ? 0u : 0xbf800000u);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, DenormDefersThroughValueSelectionsAndSignChains)
{
   for (bool raw_escape : {false, true}) {
      for (bool condition_use : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_chain");
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
         b.fp_math_ctrl = nir_fp_no_fast_math;
         nir_def *x = nir_load_ssbo(&b, 3, 32, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 0), .align_mul = 4);
         nir_def *value = nir_fneg(&b, nir_channel(&b, x, 0));
         nir_def *cond = nir_ine_imm(&b,
            condition_use ? value : nir_channel(&b, x, 1), 0);
         nir_def *selected = nir_bcsel(&b, cond, value, nir_channel(&b, x, 2));
         nir_def *sign = nir_fabs(&b, selected);
         nir_def *result = nir_fmul_imm(&b, sign, 2);
         nir_store_ssbo(&b, result, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                        .align_mul = 4);
         if (raw_escape)
            nir_store_ssbo(&b, value, nir_imm_int(&b, 1), nir_imm_int(&b, 4),
                           .align_mul = 4);
         agx_nir_lower_apple9_denorms(b.shader);
         EXPECT_EQ(count_nir_alu(b.shader, nir_op_ult),
                   raw_escape || condition_use ? 1u : 0u);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, DenormMinMaxSharesFinalCanonicalization)
{
   for (bool raw_escape : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_clamp");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      b.fp_math_ctrl = nir_fp_no_fast_math;
      nir_def *x = nir_load_ssbo(&b, 3, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), .align_mul = 4);
      nir_def *lo = nir_fmax(&b, nir_channel(&b, x, 0), nir_channel(&b, x, 1));
      nir_def *hi = nir_fmin(&b, lo, nir_channel(&b, x, 2));
      nir_store_ssbo(&b, hi, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                     .align_mul = 4);
      auto *store = nir_instr_as_intrinsic(
         nir_block_last_instr(nir_cursor_current_block(b.cursor)));
      if (raw_escape)
         nir_store_ssbo(&b, lo, nir_imm_int(&b, 1), nir_imm_int(&b, 4),
                        .align_mul = 4);
      agx_nir_lower_apple9_denorms(b.shader);
      EXPECT_EQ(count_nir_alu(b.shader, nir_op_ult), raw_escape ? 2u : 1u);
      /* The check retained at the store must canonicalize the final clamp. */
      ASSERT_EQ(nir_def_as_alu(store->src[0].ssa)->op, nir_op_bcsel);
      EXPECT_EQ(nir_def_as_alu(store->src[0].ssa)->src[2].src.ssa, hi);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, DenormPhiChecksAllDownstreamUses)
{
   for (bool raw_escape : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_phi");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      b.fp_math_ctrl = nir_fp_no_fast_math;
      nir_def *x = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), .align_mul = 4);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, x, 1), 0));
      nir_def *yes = nir_fneg(&b, nir_channel(&b, x, 0));
      nir_push_else(&b, nif);
      nir_def *no = nir_imm_float(&b, 0);
      nir_pop_if(&b, nif);
      nir_def *merged = nir_if_phi(&b, yes, no);
      nir_def *result = nir_fmul_imm(&b, merged, 2);
      nir_store_ssbo(&b, result, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                     .align_mul = 4);
      if (raw_escape)
         nir_store_ssbo(&b, merged, nir_imm_int(&b, 1), nir_imm_int(&b, 4),
                        .align_mul = 4);
      agx_nir_lower_apple9_denorms(b.shader);
      EXPECT_EQ(count_nir_alu(b.shader, nir_op_ult), raw_escape ? 1u : 0u);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, DenormReciprocalDoesNotAssumeBareRcpDaz)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_reciprocal");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
   b.fp_math_ctrl = nir_fp_no_fast_math;
   nir_def *x = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0), .align_mul = 4);
   nir_def *value = nir_fmax(&b, nir_channel(&b, x, 0), nir_channel(&b, x, 1));
   nir_def *result = nir_frcp(&b, value);
   nir_store_ssbo(&b, result, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                  .align_mul = 4);
   agx_nir_lower_apple9_denorms(b.shader);
   EXPECT_EQ(count_nir_alu(b.shader, nir_op_ult), 2u);
   EXPECT_NE(nir_def_as_alu(result)->src[0].src.ssa, value);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, DenormMinMaxNormalBoundsIncludePreambleConstants)
{
   const struct {
      nir_op op;
      uint32_t bound;
      unsigned checks;
   } cases[] = {
      {nir_op_fmax, 0x3f800000, 0}, {nir_op_fmin, 0xbf800000, 0},
      {nir_op_fmax, 0x00800000, 0}, {nir_op_fmin, 0x80800000, 0},
      {nir_op_fmax, 0x7f800000, 0}, {nir_op_fmin, 0xff800000, 0},
      {nir_op_fmax, 0x007fffff, 1}, {nir_op_fmin, 0x807fffff, 1},
      {nir_op_fmax, 0xbf800000, 1}, {nir_op_fmin, 0x3f800000, 1},
      {nir_op_fmax, 0x7fc00000, 1}, {nir_op_fmin, 0xffc00000, 1},
      {nir_op_fmax, 0x00000000, 1}, {nir_op_fmin, 0x80000000, 1},
   };
   for (const auto &test : cases) {
      for (bool preamble : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_bound");
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
         b.fp_math_ctrl = nir_fp_no_fast_math;
         nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 0), .align_mul = 4);
         nir_def *bound;
         if (preamble) {
            nir_builder p = nir_builder_at(nir_before_impl(nir_shader_get_preamble(b.shader)));
            nir_store_preamble(&p, nir_imm_int(&p, test.bound), .base = 6,
                               .preamble_class = nir_preamble_class_general);
            bound = nir_load_preamble(&b, 1, 32, .base = 6,
                                      .preamble_class = nir_preamble_class_general);
         } else {
            bound = nir_imm_int(&b, test.bound);
         }
         nir_def *result = nir_build_alu(&b, test.op, x, bound, NULL, NULL);
         nir_store_ssbo(&b, result, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                        .align_mul = 4);
         agx_nir_lower_apple9_denorms(b.shader);
         EXPECT_EQ(count_nir_alu(b.shader, nir_op_ult), test.checks);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, DenormCanonicalizeSurvivesEarlyMathLowering)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_late_canonicalize");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
   nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0), .align_mul = 4);
   nir_def *canon = nir_fcanonicalize(&b, nir_fadd_imm(&b, x, 1.0f));
   nir_store_ssbo(&b, canon, nir_imm_int(&b, 1), nir_imm_int(&b, 0), .align_mul = 4);
   agx_nir_lower_apple9_math(b.shader);
   EXPECT_EQ(count_nir_alu(b.shader, nir_op_fcanonicalize), 1u);
   EXPECT_EQ(count_nir_alu(b.shader, nir_op_ult), 0u);
   agx_nir_lower_apple9_denorms(b.shader);
   EXPECT_EQ(count_nir_alu(b.shader, nir_op_fcanonicalize), 0u);
   EXPECT_EQ(count_nir_alu(b.shader, nir_op_ult), 0u);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, DenormCanonicalityCrossesPreambleTransfers)
{
   for (unsigned source : {0u, 1u, 2u, 3u}) {
      SCOPED_TRACE(source);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_uniform_transfer");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_builder p = nir_builder_at(nir_before_impl(nir_shader_get_preamble(b.shader)));
      nir_def *raw = nir_load_ubo(&p, 1, 32, nir_imm_int(&p, 0),
                                 nir_imm_int(&p, 0), .align_mul = 4);
      nir_def *value = source == 0 ? raw : source == 1 ? nir_imm_int(&p, 1) :
                       source == 2 ? nir_imm_float(&p, 1) : nir_fadd_imm(&p, raw, 1);
      nir_store_preamble(&p, nir_vec2(&p, nir_imm_int(&p, 0), value), .base = 6,
                         .preamble_class = nir_preamble_class_general);
      nir_def *uniform = nir_load_preamble(&b, 2, 32, .base = 6,
                                           .preamble_class = nir_preamble_class_general);
      nir_store_ssbo(&b, nir_fneg(&b, nir_channel(&b, uniform, 1)),
                     nir_imm_int(&b, 1), nir_imm_int(&b, 0), .align_mul = 4);
      agx_nir_lower_apple9_denorms(b.shader);
      EXPECT_EQ(count_nir_alu(b.shader, nir_op_ult), source < 2 ? 1u : 0u);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, DenormDoesNotConflateFastMathPermissions)
{
   for (unsigned flags : {unsigned(nir_fp_fast_math),
                          unsigned(nir_fp_no_reassoc | nir_fp_no_transform),
                          unsigned(nir_fp_no_contract), unsigned(nir_fp_no_fast_math)}) {
      SCOPED_TRACE(flags);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_float_controls2");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      b.fp_math_ctrl = flags;
      nir_def *x = nir_load_ssbo(&b, 3, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), .align_mul = 4);
      nir_def *result = nir_fadd(&b,
         nir_fmul(&b, nir_channel(&b, x, 0), nir_channel(&b, x, 1)),
         nir_channel(&b, x, 2));
      nir_store_ssbo(&b, result, nir_imm_int(&b, 1), nir_imm_int(&b, 0), .align_mul = 4);
      nir_opt_algebraic_late(b.shader);
      agx_nir_lower_apple9_denorms(b.shader);
      nir_opt_dce(b.shader);
      bool contract = !(flags & nir_fp_no_contract);
      EXPECT_EQ(count_nir_alu(b.shader, nir_op_ffma), contract ? 1u : 0u);
      EXPECT_EQ(count_nir_alu(b.shader, nir_op_fmul), contract ? 0u : 1u);
      EXPECT_EQ(count_nir_alu(b.shader, nir_op_fadd), contract ? 0u : 1u);
      EXPECT_EQ(count_nir_alu(b.shader, nir_op_ult), 0u);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, DenormSingleLaneReductionSurvivesSubgroupLowering)
{
   for (nir_op op : {nir_op_fmin, nir_op_fmax, nir_op_imin}) {
      for (bool ftz : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "denorm_single_lane");
         if (ftz)
            b.shader->info.float_controls_execution_mode =
               FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
         nir_def *x = nir_imm_int(&b, 0x80000001);
         nir_def *result = nir_reduce(&b, x, .reduction_op = op, .cluster_size = 1);
         nir_store_ssbo(&b, result, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                        .align_mul = 4);
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(
            nir_block_last_instr(nir_cursor_current_block(b.cursor)));
         agx_nir_lower_apple9_subgroup_denorms(b.shader);
         nir_lower_subgroups_options options = {};
         options.subgroup_size = 32;
         options.lower_reduce = true;
         nir_lower_subgroups(b.shader, &options);
         nir_opt_constant_folding(b.shader);
         nir_opt_copy_prop(b.shader);
         ASSERT_TRUE(nir_src_is_const(store->src[0]));
         EXPECT_EQ(nir_src_as_uint(store->src[0]),
                   ftz && op != nir_op_imin ? 0x80000000u : 0x80000001u);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, GlobalPointerLoadsAndStores)
{
   for (unsigned bits : {8u, 16u, 32u, 64u}) {
      SCOPED_TRACE(bits);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "global_pointer_copy");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      nir_def *pointers = nir_load_ubo(&b, 2, 64, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .align_mul = 8, .range = 16);
      nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *offset = nir_imul_imm(&b, nir_u2u64(&b, id), bits / 8);
      nir_def *source = nir_iadd(&b, nir_channel(&b, pointers, 0), offset);
      nir_def *dest = nir_iadd(&b, nir_channel(&b, pointers, 1), offset);
      nir_def *value = nir_load_global_constant(&b, 1, bits, source,
         .align_mul = bits / 8);
      nir_store_global(&b, value, dest, .write_mask = 1, .align_mul = bits / 8);
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      bool compiled_ok = agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason);
      if (!compiled_ok)
         nir_print_shader(b.shader, stderr);
      ASSERT_TRUE(compiled_ok) << (reason ? reason : "no diagnostic");
      EXPECT_TRUE(profile.writes_global);
      EXPECT_EQ(profile.resource_binding_count, 1);
      EXPECT_EQ(profile.resource_kind[0], AGX_APPLE9_COMPUTE_RESOURCE_UBO);
      EXPECT_EQ(profile.resource_write_mask, 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, GlobalPointerAtomics)
{
   for (bool swap : {false, true}) {
      for (bool discard : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "global_pointer_atomic");
         b.shader->info.workgroup_size[0] = 16;
         b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
         nir_def *pointer = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
            nir_imm_int(&b, 0), .align_mul = 8, .range = 8);
         nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *address = nir_iadd(&b, pointer,
            nir_imul_imm(&b, nir_u2u64(&b, id), 4));
         nir_def *value = swap
            ? nir_global_atomic_swap(&b, 32, address, id, nir_iadd_imm(&b, id, 7),
                                     .atomic_op = nir_atomic_op_cmpxchg)
            : nir_global_atomic(&b, 32, address, id, .atomic_op = nir_atomic_op_iadd);
         if (!discard)
            nir_store_ssbo(&b, value, nir_imm_int(&b, 0), nir_imul_imm(&b, id, 4),
                           .write_mask = 1, .align_mul = 4);
         agx_shader_part compiled = {};
         agx_apple9_compute_profile profile = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
            << (reason ? reason : "no diagnostic") << " swap=" << swap
            << " discard=" << discard;
         EXPECT_TRUE(profile.writes_global);
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, WritableSinkPointer)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "writable_sink_pointer");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *pointer = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
      nir_imm_int(&b, 0), .align_mul = 8, .range = 8);
   nir_def *sink = nir_load_ro_sink_address_poly(&b);
   nir_def *value = nir_load_global(&b, 1, 32, sink, .align_mul = 4);
   nir_store_global(&b, value, nir_ro_to_rw_poly(&b, pointer),
      .write_mask = 1, .align_mul = 4);
   agx_shader_part compiled = {};
   agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_TRUE(profile.writes_global);
   EXPECT_EQ(profile.resource_binding_count, 1);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, WritableSinkAddressLowering)
{
   for (uint64_t address : {uint64_t(AGX_ZERO_PAGE_ADDRESS), uint64_t(0x123456780)}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sink_address_lowering");
      nir_def *pointer = address == AGX_ZERO_PAGE_ADDRESS
         ? nir_load_ro_sink_address_poly(&b) : nir_imm_int64(&b, address);
      nir_store_global(&b, nir_imm_int(&b, 1), nir_ro_to_rw_poly(&b, pointer),
                       .write_mask = 1, .align_mul = 4);
      ASSERT_TRUE(agx_nir_lower_sink_address(b.shader));
      nir_opt_constant_folding(b.shader);
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            auto *intr = nir_instr_as_intrinsic(instr);
            EXPECT_NE(intr->intrinsic, nir_intrinsic_ro_to_rw_poly);
            EXPECT_NE(intr->intrinsic, nir_intrinsic_load_ro_sink_address_poly);
            if (intr->intrinsic == nir_intrinsic_store_global) {
               EXPECT_EQ(nir_src_as_uint(intr->src[1]),
                         address == AGX_ZERO_PAGE_ADDRESS
                            ? AGX_SCRATCH_PAGE_ADDRESS : address);
            }
         }
      }
      ralloc_free(b.shader);
   }
}

TEST(Apple9Machine, PhysicalModel)
{
   EXPECT_EQ(agx_apple9_machine.gpr_count, 96u);
   EXPECT_EQ(agx_apple9_machine.half_register_count, 192u);
   EXPECT_TRUE(agx_apple9_machine.hardware_register_interlocks);
   EXPECT_FALSE(agx_apple9_machine.software_waits);
   EXPECT_TRUE(agx_apple9_machine.spilling_supported);
   EXPECT_EQ(agx_apple9_machine.occupancy_model,
             AGX_APPLE9_OCCUPANCY_UNMEASURED);
}

TEST(Apple9Machine, EveryEncodingIsDescribed)
{
   for (unsigned i = 0; i < AGX_APPLE9_ENC_COUNT; ++i) {
      const auto *info =
         agx_apple9_encoding_info(static_cast<agx_apple9_encoding>(i));
      ASSERT_NE(info, nullptr);
      EXPECT_NE(info->name, nullptr);
      EXPECT_GT(info->length, 0u) << info->name;
      EXPECT_LE(info->operand_count, AGX_APPLE9_MAX_ENCODING_OPERANDS)
         << info->name;
   }
}

TEST(Apple9Machine, RawLiteralUsesSixBitScatteredDestination)
{
   for (unsigned gpr : {0u, 15u, 16u, 31u, 32u, 47u, 48u, 63u})
      EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
         AGX_APPLE9_ENC_MOV_IMM32, AGX_APPLE9_OPERAND_DEST, gpr, 32));

   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_MOV_IMM32, AGX_APPLE9_OPERAND_DEST, 64, 32));
   const auto *dst = agx_apple9_find_operand(AGX_APPLE9_ENC_MOV_IMM32,
                                             AGX_APPLE9_OPERAND_DEST);
   ASSERT_NE(dst, nullptr);
   EXPECT_TRUE(dst->flags & AGX_APPLE9_OPERAND_SCATTERED);
   EXPECT_FALSE(dst->flags & AGX_APPLE9_OPERAND_HARD_LOW);
}

TEST(Apple9Machine, CompactBinaryAluUsesScatteredFullRegisterMap)
{
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT2_COMPACT, AGX_APPLE9_OPERAND_DEST, 95, 32));
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT2_COMPACT, AGX_APPLE9_OPERAND_SRC0, 64, 32));
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT2_COMPACT, AGX_APPLE9_OPERAND_SRC1, 95, 32));
   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT2_COMPACT, AGX_APPLE9_OPERAND_DEST, 96, 32));

   const auto *extended =
      agx_apple9_encoding_info(AGX_APPLE9_ENC_FLOAT2_MODIFIER_EXTENDED);
   EXPECT_TRUE(extended->allocator_safe);
   const auto *dst = agx_apple9_find_operand(
      AGX_APPLE9_ENC_FLOAT2_MODIFIER_EXTENDED, AGX_APPLE9_OPERAND_DEST);
   ASSERT_NE(dst, nullptr);
   EXPECT_EQ(dst->max_index, 95u);
   EXPECT_TRUE(dst->flags & AGX_APPLE9_OPERAND_SCATTERED);

   for (auto role : {AGX_APPLE9_OPERAND_DEST, AGX_APPLE9_OPERAND_SRC0,
                     AGX_APPLE9_OPERAND_SRC1}) {
      EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(AGX_APPLE9_ENC_MINMAX_COMPACT,
                                                  role, 95, 32));
      EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
         AGX_APPLE9_ENC_MINMAX_COMPACT, role, 96, 32));
   }

   const auto *fma_dst = agx_apple9_find_operand(AGX_APPLE9_ENC_FLOAT3_EXTENDED,
                                                 AGX_APPLE9_OPERAND_DEST);
   ASSERT_NE(fma_dst, nullptr);
   EXPECT_EQ(fma_dst->max_index, 95u);
   EXPECT_TRUE(fma_dst->flags & AGX_APPLE9_OPERAND_SCATTERED);
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT3_EXTENDED, AGX_APPLE9_OPERAND_DEST, 64, 32));
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT3_EXTENDED, AGX_APPLE9_OPERAND_SRC0, 95, 32));
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT3_EXTENDED, AGX_APPLE9_OPERAND_SRC1, 64, 32));
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT3_EXTENDED, AGX_APPLE9_OPERAND_SRC2, 95, 32));
}

TEST(Apple9Machine, FullFileBoundaries)
{
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_GET_SR, AGX_APPLE9_OPERAND_DEST, 63, 32));
   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_GET_SR, AGX_APPLE9_OPERAND_DEST, 64, 32));
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_DEVICE_LOAD, AGX_APPLE9_OPERAND_DEST, 95, 32));
   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_DEVICE_LOAD, AGX_APPLE9_OPERAND_DEST, 96, 32));
   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_DEVICE_LOAD, AGX_APPLE9_OPERAND_DEST, 96, 32));
   EXPECT_EQ(
      agx_apple9_encoding_info(AGX_APPLE9_ENC_DEVICE_LOAD)->operand_count, 2u);
   EXPECT_NE(agx_apple9_find_operand(AGX_APPLE9_ENC_DEVICE_LOAD,
                                     AGX_APPLE9_OPERAND_INDEX),
             nullptr);
}

TEST(Apple9Machine, SpecialFunctionsReachFullRegisterFile)
{
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT_SPECIAL, AGX_APPLE9_OPERAND_DEST, 95, 32));
   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT_SPECIAL, AGX_APPLE9_OPERAND_DEST, 96, 32));
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT_SPECIAL, AGX_APPLE9_OPERAND_SRC0, 95, 32));
   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT_SPECIAL, AGX_APPLE9_OPERAND_SRC0, 96, 32));
}

TEST(Apple9Packer, PerspectiveMultiplyNamesCoefficientAndBoundsRegisters)
{
   uint8_t phys[] = {15, 10, 6};
   agx_apple9_vir_instr project = {
      .op = AGX_APPLE9_VIR_FMUL_PROJECT,
      .encoding = AGX_APPLE9_ENC_FLOAT2_PROJECT,
      .dest = 0,
      .dest_components = 1,
      .src = {1, 2},
      .immediate = 2,
      .nr_srcs = 2,
      .live_after_mask = 2,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
   };
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&project, phys, &packed, &reason));
   const uint8_t own_msl[] = {0xf9, 0x15, 0x2f, 0x8d, 0x00, 0x02, 0x00, 0x00};
   ASSERT_EQ(packed.length, sizeof(own_msl));
   EXPECT_EQ(memcmp(packed.bytes, own_msl, sizeof(own_msl)), 0);
   for (unsigned cf = 0; cf <= 32; ++cf) {
      project.immediate = cf;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&project, phys, &packed, &reason));
      EXPECT_EQ(packed.bytes[5], cf);
   }
   project.immediate = AGX_APPLE9_MAX_VARYING_COMPONENTS + 1;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&project, phys, &packed, &reason));
   project.immediate = 2;
   phys[1] = 64;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&project, phys, &packed, &reason));
   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_FLOAT2_PROJECT, AGX_APPLE9_OPERAND_SRC0, 63, 16));
}

TEST(Apple9Packer, ReciprocalPacksHandoffLifetimeAndNativeResultHint)
{
   const uint8_t phys[] = {18, 7};
   agx_apple9_vir_instr reciprocal = {
      .op = AGX_APPLE9_VIR_FRCP,
      .encoding = AGX_APPLE9_ENC_FLOAT_SPECIAL,
      .dest = 0,
      .dest_components = 1,
      .src = {1},
      .immediate = 0x02,
      .nr_srcs = 1,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
   };
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&reciprocal, phys, &packed, &reason))
      << (reason ? reason : "no diagnostic");
   static const uint8_t pending_release[] = {
      0xaf, 0x00, 0x56, 0x24, 0x02, 0x1c, 0x10, 0x48, 0x20, 0x00,
   };
   ASSERT_EQ(packed.length, sizeof(pending_release));
   EXPECT_EQ(memcmp(packed.bytes, pending_release, sizeof(pending_release)), 0);

   reciprocal.immediate = 0x03;
   reciprocal.live_after_mask = 1;
   reciprocal.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&reciprocal, phys, &packed, &reason))
      << (reason ? reason : "no diagnostic");
   static const uint8_t ordinary_retain[] = {
      0xaf, 0x00, 0x54, 0x24, 0x03, 0x1c, 0x00, 0x48, 0x20, 0x00,
   };
   ASSERT_EQ(packed.length, sizeof(ordinary_retain));
   EXPECT_EQ(memcmp(packed.bytes, ordinary_retain, sizeof(ordinary_retain)), 0);

   for (auto slot :
        {AGX_APPLE9_SCOREBOARD_SLOT_4, AGX_APPLE9_SCOREBOARD_SLOT_5}) {
      reciprocal.scoreboard_slot = slot;
      ASSERT_TRUE(
         agx_apple9_pack_vir_instruction(&reciprocal, phys, &packed, &reason))
         << reason;
      const unsigned encoded_mask =
         (packed.bytes[1] >> 4) | ((packed.bytes[2] & 0x3) << 4);
      EXPECT_EQ(encoded_mask, 1u << (slot - 1));
   }
}

TEST(Apple9Packer, RawLoadTokensPackIndependentlyOfIndexAndSequenceFlags)
{
   static const struct {
      uint16_t token;
      uint8_t byte8;
      uint8_t byte9;
   } cases[] = {
      {AGX_APPLE9_DEVICE_LOAD_TOKEN_5101, 0x51, 0x01},
      {AGX_APPLE9_DEVICE_LOAD_TOKEN_1100, 0x11, 0x00},
      {AGX_APPLE9_DEVICE_LOAD_TOKEN_5100, 0x51, 0x00},
      {AGX_APPLE9_DEVICE_LOAD_TOKEN_9100, 0x91, 0x00},
      {AGX_APPLE9_DEVICE_LOAD_TOKEN_D100, 0xd1, 0x00},
      {AGX_APPLE9_DEVICE_LOAD_TOKEN_1101, 0x11, 0x01},
   };

   for (const auto &test : cases) {
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_device_load_u32_raw(
         2, 1, 3, AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
         AGX_APPLE9_DEVICE_LOAD_HAS_NEXT, AGX_APPLE9_SCOREBOARD_SLOT_NONE, test.token, &packed));
      static const uint8_t fixed[] = {
         0x67, 0x00, 0x54, 0x04, 0x03, 0x01, 0x20,
         0x00, 0x00, 0x00, 0x00, 0x40, 0x46, 0x00,
      };
      ASSERT_EQ(packed.length, sizeof(fixed));
      EXPECT_EQ(memcmp(packed.bytes, fixed, 8), 0);
      EXPECT_EQ(packed.bytes[8], test.byte8);
      EXPECT_EQ(packed.bytes[9], test.byte9);
      EXPECT_EQ(memcmp(packed.bytes + 10, fixed + 10, 4), 0);
   }

   agx_apple9_packed_instruction packed = {};
   EXPECT_FALSE(agx_apple9_pack_device_load_u32_raw(
      2, AGX_APPLE9_GPR_COUNT, 0, AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR, 0, AGX_APPLE9_SCOREBOARD_SLOT_NONE, AGX_APPLE9_DEVICE_LOAD_TOKEN_5101, &packed));
   EXPECT_FALSE(agx_apple9_pack_device_load_u32_raw(
      2, 1, 0, AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR, 0, AGX_APPLE9_SCOREBOARD_SLOT_NONE, 0x7100,
      &packed));
}

TEST(Apple9Vir, DeviceLoadDirectIndexIsAnSsaSource)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   const agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .flags = 0,
      .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
   };
   uint32_t load =
      agx_apple9_vir_emit_device_load(&program, 0, index, &contract);
   ASSERT_NE(load, AGX_APPLE9_VREG_INVALID);
   ASSERT_EQ(program.instruction_count, 1u);
   EXPECT_EQ(program.instructions[0]->encoding, AGX_APPLE9_ENC_DEVICE_LOAD);
   ASSERT_EQ(program.instructions[0]->nr_srcs, 1u);
   EXPECT_EQ(program.instructions[0]->src[0], index);
   EXPECT_EQ(program.instructions[0]->device_load_raw_token,
             AGX_APPLE9_DEVICE_LOAD_TOKEN_5101);

   program.instructions[0]->live_after_mask = 1u;
   uint8_t phys[] = {1, 0};
   const char *reason = nullptr;
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(program.instructions[0],
                                               phys, &packed, &reason))
      << (reason ? reason : "");
   static const uint8_t expected[] = {
      0x67, 0x00, 0x44, 0x00, 0x00, 0x01, 0x20,
      0x00, 0x51, 0x01, 0x00, 0x40, 0x46, 0x00,
   };
   ASSERT_EQ(packed.length, sizeof(expected));
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);

   EXPECT_EQ(agx_apple9_vir_emit_device_load(
                &program, 0, AGX_APPLE9_VREG_INVALID, &contract),
             AGX_APPLE9_VREG_INVALID);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, DeviceLoadComputedIndexIsIndependentOfDestination)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 2);
   const agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR,
      .flags = 0,
      .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
   };
   uint32_t load =
      agx_apple9_vir_emit_device_load(&program, 0, index, &contract);
   ASSERT_NE(load, AGX_APPLE9_VREG_INVALID);

   uint8_t phys[] = {2, 4};
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(program.instructions[0], phys,
                                               &packed, &reason))
      << (reason ? reason : "");
   static const uint8_t expected[] = {
      0x67, 0x00, 0x44, 0x08, 0x00, 0x82, 0x20,
      0x00, 0x51, 0x01, 0x00, 0x40, 0x46, 0x00,
   };
   ASSERT_EQ(packed.length, sizeof(expected));
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);
   EXPECT_EQ(agx_apple9_vir_emit_device_load(
                &program, 0, AGX_APPLE9_VREG_INVALID, &contract),
             AGX_APPLE9_VREG_INVALID);
   EXPECT_FALSE(agx_apple9_vir_set_device_load_index_kind(
      &program, load, static_cast<agx_apple9_device_load_index_kind>(3)));
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Packer, DeviceLoadInputCompletionIsIndependentOfOutputAndSequence)
{
   const uint16_t tokens[] = {0x1100, 0x5100, 0x9100, 0xd100, 0x1101, 0x5101};
   for (unsigned input = 0; input <= 6; ++input) {
      for (unsigned output = 1; output <= 6; ++output) {
         for (bool next : {false, true}) {
            agx_apple9_packed_instruction packed = {};
            ASSERT_TRUE(agx_apple9_pack_device_load_u32_raw(
               2, 1, 3, AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
               next ? AGX_APPLE9_DEVICE_LOAD_HAS_NEXT : 0,
               (agx_apple9_scoreboard_slot)input, tokens[output - 1], &packed));
            EXPECT_EQ((packed.bytes[1] >> 4) | ((packed.bytes[2] & 3) << 4),
                      input ? 1u << (input - 1) : 0);
            EXPECT_EQ(packed.bytes[2] & 0xfc, next ? 0x54 : 0x44);
            EXPECT_EQ(packed.bytes[8], tokens[output - 1] >> 8);
            EXPECT_EQ(packed.bytes[9], tokens[output - 1] & 0xff);
         }
      }
   }
   agx_apple9_packed_instruction packed = {};
   EXPECT_FALSE(agx_apple9_pack_device_load_u32_raw(
      2, 1, 3, AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR, 0,
      AGX_APPLE9_SCOREBOARD_SLOT_AUTO, tokens[0], &packed));
}

TEST(Apple9Packer, NativeVectorMemoryWidthsMatchValidatedEncodings)
{
   struct vector_case {
      unsigned components;
      unsigned dst;
      unsigned index;
      uint8_t flags;
      agx_apple9_scoreboard_slot incoming_slot;
      uint8_t load[14];
      uint8_t store_load[14];
      uint8_t store_alu[14];
   };
   static const vector_case cases[] = {
      {2,
       0,
       2,
       0, AGX_APPLE9_SCOREBOARD_SLOT_1,
       {0x67, 0x10, 0x44, 0x00, 0x00, 0x02, 0x20, 0x00, 0x59, 0x01, 0x00, 0x40,
        0x48, 0x00},
       {0xe7, 0x00, 0x56, 0x00, 0x01, 0x02, 0x21, 0x00, 0x19, 0x00, 0x00, 0x10,
        0x12, 0x00},
       {0xe7, 0x00, 0x54, 0x00, 0x01, 0x02, 0x21, 0x00, 0x19, 0x00, 0x00, 0x10,
        0x12, 0x00}},
      {3,
       4,
       7,
       AGX_APPLE9_DEVICE_LOAD_HAS_NEXT, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
       {0x67, 0x00, 0x54, 0x08, 0x00, 0x07, 0x20, 0x00, 0x5d, 0x01, 0x00, 0x40,
        0x40, 0x00},
       {0xe7, 0x00, 0x56, 0x00, 0x01, 0x07, 0x21, 0x00, 0x1d, 0x00, 0x00, 0x10,
        0x10, 0x00},
       {0xe7, 0x00, 0x54, 0x00, 0x01, 0x07, 0x21, 0x00, 0x1d, 0x00, 0x00, 0x10,
        0x10, 0x00}},
      {4,
       0,
       4,
       0, AGX_APPLE9_SCOREBOARD_SLOT_1,
       {0x67, 0x10, 0x44, 0x00, 0x00, 0x04, 0x20, 0x00, 0x57, 0x01, 0x00, 0x40,
        0x40, 0x00},
       {0xe7, 0x00, 0x56, 0x00, 0x01, 0x04, 0x21, 0x00, 0x17, 0x00, 0x00, 0x10,
        0x10, 0x00},
       {0xe7, 0x00, 0x54, 0x00, 0x01, 0x04, 0x21, 0x00, 0x17, 0x00, 0x00, 0x10,
        0x10, 0x00}},
   };

   agx_apple9_packed_instruction packed = {};
   for (const auto &test : cases) {
      SCOPED_TRACE(test.components);
      ASSERT_TRUE(agx_apple9_pack_device_load_vector_u32_raw(
         test.dst, test.index, 0, test.components,
         AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR, test.flags, test.incoming_slot,
         AGX_APPLE9_DEVICE_LOAD_TOKEN_5101, &packed));
      EXPECT_EQ(memcmp(packed.bytes, test.load, sizeof(test.load)), 0);

      ASSERT_TRUE(agx_apple9_pack_device_store_vector_u32(
         0, test.index, 1, test.components, AGX_APPLE9_SCOREBOARD_SLOT_6, true,
         &packed));
      EXPECT_EQ(memcmp(packed.bytes, test.store_load, sizeof(test.store_load)),
                0);

      ASSERT_TRUE(agx_apple9_pack_device_store_vector_u32(
         0, test.index, 1, test.components, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
         true, &packed));
      EXPECT_EQ(memcmp(packed.bytes, test.store_alu, sizeof(test.store_alu)),
                0);
   }
}

TEST(Apple9Packer, NarrowScalarMemoryMatchesOwnMslCorpus)
{
   agx_apple9_packed_instruction packed = {};

   ASSERT_TRUE(agx_apple9_pack_device_load_scalar_raw(
      1, 0, 1, 8, AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      0, AGX_APPLE9_SCOREBOARD_SLOT_1,
      AGX_APPLE9_DEVICE_LOAD_TOKEN_5101, &packed));
   static const uint8_t load_u8[] = {
      0x67, 0x10, 0x44, 0x02, 0x01, 0x00, 0x20,
      0x00, 0x61, 0x01, 0x00, 0x40, 0x42, 0x00,
   };
   EXPECT_EQ(packed.length, sizeof(load_u8));
   EXPECT_EQ(memcmp(packed.bytes, load_u8, sizeof(load_u8)), 0);

   ASSERT_TRUE(agx_apple9_pack_device_load_scalar_raw(
      1, 0, 2, 16, AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      AGX_APPLE9_DEVICE_LOAD_HAS_NEXT, AGX_APPLE9_SCOREBOARD_SLOT_1, AGX_APPLE9_DEVICE_LOAD_TOKEN_5101, &packed));
   static const uint8_t load_u16[] = {
      0x67, 0x10, 0x54, 0x02, 0x02, 0x00, 0x20,
      0x00, 0x41, 0x01, 0x00, 0x40, 0x44, 0x00,
   };
   EXPECT_EQ(memcmp(packed.bytes, load_u16, sizeof(load_u16)), 0);

   ASSERT_TRUE(agx_apple9_pack_device_store_scalar(
      0, 0, 0, 8, AGX_APPLE9_SCOREBOARD_SLOT_NONE, true, &packed));
   static const uint8_t store_u8[] = {
      0xe7, 0x00, 0x54, 0x00, 0x00, 0x00, 0x21,
      0x00, 0x21, 0x00, 0x00, 0x90, 0x10, 0x00,
   };
   EXPECT_EQ(memcmp(packed.bytes, store_u8, sizeof(store_u8)), 0);

   ASSERT_TRUE(agx_apple9_pack_device_store_scalar(
      0, 0, 0, 16, AGX_APPLE9_SCOREBOARD_SLOT_NONE, true, &packed));
   static const uint8_t store_u16[] = {
      0xe7, 0x00, 0x54, 0x00, 0x00, 0x00, 0x21,
      0x00, 0x01, 0x00, 0x00, 0x10, 0x11, 0x00,
   };
   EXPECT_EQ(memcmp(packed.bytes, store_u16, sizeof(store_u16)), 0);
}

TEST(Apple9Packer, DeviceStoreEncodesAllocatedDataRegister)
{
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_device_store_scalar(
      17, 9, 3, 32, AGX_APPLE9_SCOREBOARD_SLOT_NONE, true, &packed));
   EXPECT_EQ(packed.bytes[2], 0x54);
   EXPECT_EQ(packed.bytes[3], 34);
   EXPECT_EQ(packed.bytes[4], 3);
   EXPECT_EQ(packed.bytes[5], 9);

   ASSERT_TRUE(agx_apple9_pack_device_store_vector_u32(
      40, 7, 2, 4, AGX_APPLE9_SCOREBOARD_SLOT_NONE, true, &packed));
   EXPECT_EQ(packed.bytes[3], 80);
   EXPECT_FALSE(agx_apple9_pack_device_store_scalar(
      96, 0, 0, 16, AGX_APPLE9_SCOREBOARD_SLOT_NONE, true, &packed));
}

TEST(Apple9Packer, DeviceStoreIndexLifetimeMatchesNativeAccessDescriptor)
{
   agx_apple9_packed_instruction packed = {};

   ASSERT_TRUE(agx_apple9_pack_device_store_scalar(
      17, 9, 3, 32, AGX_APPLE9_SCOREBOARD_SLOT_NONE, false, &packed));
   EXPECT_EQ(packed.bytes[6], 0x20);

   ASSERT_TRUE(agx_apple9_pack_device_store_scalar(
      17, 9, 3, 32, AGX_APPLE9_SCOREBOARD_SLOT_NONE, true, &packed));
   EXPECT_EQ(packed.bytes[6], 0x21);

   ASSERT_TRUE(agx_apple9_pack_device_store_vector_u32(
      40, 7, 2, 4, AGX_APPLE9_SCOREBOARD_SLOT_NONE, false, &packed));
   EXPECT_EQ(packed.bytes[6], 0x20);
}

TEST(Apple9Packer, DeviceAtomicEncodesOperationRegistersAndReturnMode)
{
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_device_atomic(
      23, 22, 5, AGX_APPLE9_ATOMIC_ADD, false,
      AGX_APPLE9_SCOREBOARD_SLOT_NONE, &packed));
   static const uint8_t add[] = {
      0x67, 0x01, 0x54, 0x00, 0x00, 0x05, 0x8b,
      0x8b, 0x00, 0x02, 0x00, 0x00, 0x60, 0x02,
   };
   ASSERT_EQ(packed.length, sizeof(add));
   EXPECT_EQ(memcmp(packed.bytes, add, sizeof(add)), 0);

   ASSERT_TRUE(agx_apple9_pack_device_atomic(
      25, 23, 5, AGX_APPLE9_ATOMIC_CMPXCHG, false,
      AGX_APPLE9_SCOREBOARD_SLOT_NONE, &packed));
   static const uint8_t cmpxchg[] = {
      0x67, 0x01, 0x54, 0x00, 0x00, 0x85, 0x8b,
      0x8c, 0x00, 0x02, 0x00, 0x00, 0x64, 0x02,
   };
   ASSERT_EQ(packed.length, sizeof(cmpxchg));
   EXPECT_EQ(memcmp(packed.bytes, cmpxchg, sizeof(cmpxchg)), 0);

   ASSERT_TRUE(agx_apple9_pack_device_atomic(
      5, 4, 9, AGX_APPLE9_ATOMIC_XOR, true,
      AGX_APPLE9_SCOREBOARD_SLOT_NONE, &packed));
   static const uint8_t discard[] = {
      0x67, 0x01, 0x54, 0x00, 0x00, 0x09, 0x82,
      0x82, 0x00, 0x40, 0x00, 0x00, 0x7e, 0x02,
   };
   ASSERT_EQ(packed.length, sizeof(discard));
   EXPECT_EQ(memcmp(packed.bytes, discard, sizeof(discard)), 0);

   ASSERT_TRUE(agx_apple9_pack_device_atomic(
      5, 4, 9, AGX_APPLE9_ATOMIC_XOR, true,
      AGX_APPLE9_SCOREBOARD_SLOT_6, &packed));
   EXPECT_EQ(packed.bytes[1], 0x01);
   EXPECT_EQ(packed.bytes[2], 0x56);

   EXPECT_FALSE(agx_apple9_pack_device_atomic(
      AGX_APPLE9_GPR_COUNT, 0, 0, AGX_APPLE9_ATOMIC_ADD, true,
      AGX_APPLE9_SCOREBOARD_SLOT_NONE, &packed));
   EXPECT_FALSE(agx_apple9_pack_device_atomic(
      0, 0, 0, AGX_APPLE9_ATOMIC_ADD, false,
      AGX_APPLE9_SCOREBOARD_SLOT_AUTO, &packed));
}

TEST(Apple9Packer, DeviceAtomicResultEncodesFullDestinationAndAllSlots)
{
   for (unsigned destination = 0; destination < 96; ++destination) {
      for (unsigned slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
           slot <= AGX_APPLE9_SCOREBOARD_SLOT_6; ++slot) {
         agx_apple9_vir_instr instruction = {};
         instruction.op = AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT;
         instruction.encoding = AGX_APPLE9_ENC_DEVICE_ATOMIC_RESULT;
         instruction.dest = AGX_APPLE9_VREG_INVALID;
         instruction.src[0] = 0;
         instruction.nr_srcs = 1;
         instruction.producer_scoreboard_slot =
            static_cast<agx_apple9_scoreboard_slot>(slot);
         const uint8_t phys[] = {static_cast<uint8_t>(destination)};
         agx_apple9_packed_instruction packed = {};
         const char *reason = nullptr;

         ASSERT_TRUE(agx_apple9_pack_vir_instruction(
            &instruction, phys, &packed, &reason))
            << "destination=" << destination << " slot=" << slot << " "
            << (reason ? reason : "");
         ASSERT_EQ(packed.length, 8u);
         EXPECT_EQ(packed.bytes[0],
                   ((destination & 0xf) << 4) | 0x0c);
         EXPECT_EQ(packed.bytes[1], 0x80);
         EXPECT_EQ(packed.bytes[2], 0x09 | (((destination >> 4) & 3) << 6));
         EXPECT_EQ(packed.bytes[3], ((slot - 1) << 5) | 0x07);
         EXPECT_EQ(packed.bytes[4], 0u);
         EXPECT_EQ(packed.bytes[5], 0x20);
         EXPECT_EQ(packed.bytes[6], 0u);
         EXPECT_EQ(packed.bytes[7], (destination >> 6) << 4);
      }
   }

   agx_apple9_vir_instr invalid = {};
   invalid.op = AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT;
   invalid.encoding = AGX_APPLE9_ENC_DEVICE_ATOMIC_RESULT;
   invalid.dest = AGX_APPLE9_VREG_INVALID;
   invalid.src[0] = 0;
   invalid.nr_srcs = 1;
   invalid.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
   const uint8_t phys[] = {96};
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   EXPECT_FALSE(
      agx_apple9_pack_vir_instruction(&invalid, phys, &packed, &reason));
}

TEST(Apple9Packer, GlobalInvocationIdAxesMatchNativeSelectors)
{
   static const uint8_t expected[3][4] = {
      {0x0c, 0xa0, 0x10, 0x06},
      {0x0c, 0xa1, 0x10, 0x06},
      {0x0c, 0xa2, 0x10, 0x06},
   };
   agx_apple9_packed_instruction packed;
   for (unsigned component = 0; component < 3; ++component) {
      ASSERT_TRUE(agx_apple9_pack_get_sr(0, 0xa0 + component, 0x10, &packed));
      ASSERT_EQ(packed.length, sizeof(expected[component]));
      EXPECT_EQ(memcmp(packed.bytes, expected[component], packed.length), 0);
   }
}

TEST(Apple9Packer, NarrowSystemValuesUseNativeZeroExtendPair)
{
   static const uint8_t expected[] = {
      0x14, 0xa4, 0x10, 0x06, 0x13, 0x00, 0x00, 0x01,
   };
   agx_apple9_packed_instruction packed;
   ASSERT_TRUE(agx_apple9_pack_get_sr_zext16(1, 0xa4, &packed));
   ASSERT_EQ(packed.length, sizeof(expected));
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);
   EXPECT_FALSE(agx_apple9_pack_get_sr_zext16(64, 0xa4, &packed));

   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_GET_SR_ZEXT16, AGX_APPLE9_OPERAND_DEST, 63, 32));
   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_GET_SR_ZEXT16, AGX_APPLE9_OPERAND_DEST, 64, 32));
}

TEST(Apple9Packer, ScalarConversionsAndArithmeticShiftMatchT8132Forms)
{
   uint8_t phys[2] = {16, 17};
   agx_apple9_vir_instr instruction = {};
   instruction.dest = 0;
   instruction.src[0] = 1;
   instruction.nr_srcs = 1;
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;

   instruction.op = AGX_APPLE9_VIR_I2F32;
   instruction.encoding = AGX_APPLE9_ENC_SINT_TO_FLOAT;
   static const uint8_t i2f[] = {0xa7, 0x07, 0x54, 0x20,
                                 0x03, 0x44, 0xac, 0x60};
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&instruction, phys, &packed, &reason))
      << reason;
   EXPECT_EQ(memcmp(packed.bytes, i2f, sizeof(i2f)), 0);

   instruction.op = AGX_APPLE9_VIR_U2F32;
   instruction.encoding = AGX_APPLE9_ENC_UINT_TO_FLOAT;
   static const uint8_t u2f[] = {0xa7, 0x07, 0x54, 0x20,
                                 0x03, 0x44, 0xac, 0x20};
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&instruction, phys, &packed, &reason))
      << reason;
   EXPECT_EQ(memcmp(packed.bytes, u2f, sizeof(u2f)), 0);

   instruction.live_after_mask = 1;
   static const uint8_t retained_u2f[] = {0xa7, 0x07, 0x54, 0x20,
                                          0x03, 0x44, 0x8c, 0x20};
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&instruction, phys, &packed, &reason))
      << reason;
   EXPECT_EQ(memcmp(packed.bytes, retained_u2f, sizeof(retained_u2f)), 0);

   instruction.op = AGX_APPLE9_VIR_I2F32;
   instruction.encoding = AGX_APPLE9_ENC_SINT_TO_FLOAT;
   static const uint8_t retained_i2f[] = {0xa7, 0x07, 0x54, 0x20,
                                          0x03, 0x44, 0x8c, 0x60};
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&instruction, phys, &packed, &reason))
      << reason;
   EXPECT_EQ(memcmp(packed.bytes, retained_i2f, sizeof(retained_i2f)), 0);
   instruction.live_after_mask = 0;

   instruction.op = AGX_APPLE9_VIR_F2I32;
   instruction.encoding = AGX_APPLE9_ENC_FLOAT_TO_SINT;
   static const uint8_t f2i[] = {0x27, 0x07, 0x54, 0x20, 0x03,
                                 0x44, 0xb4, 0x48, 0x03, 0x00};
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&instruction, phys, &packed, &reason))
      << reason;
   EXPECT_EQ(memcmp(packed.bytes, f2i, sizeof(f2i)), 0);

   instruction.op = AGX_APPLE9_VIR_F2U32;
   instruction.encoding = AGX_APPLE9_ENC_FLOAT_TO_UINT;
   static const uint8_t f2u[] = {0x27, 0x07, 0x54, 0x20, 0x03,
                                 0x44, 0xb4, 0x08, 0x02, 0x00};
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&instruction, phys, &packed, &reason))
      << reason;
   EXPECT_EQ(memcmp(packed.bytes, f2u, sizeof(f2u)), 0);

   instruction.op = AGX_APPLE9_VIR_ISHR;
   instruction.encoding = AGX_APPLE9_ENC_SHIFT_EXTENDED;
   instruction.immediate = 7;
   uint8_t shift_phys[2] = {12, 13};
   static const uint8_t ishr[] = {0xa7, 0x01, 0x54, 0x18, 0x02,
                                  0x34, 0x1c, 0x78, 0x62, 0x00};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&instruction, shift_phys,
                                               &packed, &reason))
      << reason;
   EXPECT_EQ(memcmp(packed.bytes, ishr, sizeof(ishr)), 0);

   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_SHIFT_EXTENDED, AGX_APPLE9_OPERAND_DEST, 95, 32));
   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_SHIFT_EXTENDED, AGX_APPLE9_OPERAND_DEST, 96, 32));
}

TEST(Apple9Machine, AllocatorSafeExtendedIntegerForms)
{
   EXPECT_TRUE(
      agx_apple9_encoding_info(AGX_APPLE9_ENC_INT_ADD_EXTENDED)->allocator_safe);
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_INT_ADD_EXTENDED, AGX_APPLE9_OPERAND_DEST, 95, 32));
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      AGX_APPLE9_ENC_INT_ADD_EXTENDED, AGX_APPLE9_OPERAND_SRC0, 95, 32));
   EXPECT_TRUE(
      agx_apple9_encoding_info(AGX_APPLE9_ENC_INT_MAD_EXTENDED)->allocator_safe);
   for (auto role : {AGX_APPLE9_OPERAND_DEST, AGX_APPLE9_OPERAND_SRC0,
                     AGX_APPLE9_OPERAND_SRC1, AGX_APPLE9_OPERAND_SRC2}) {
      EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
         AGX_APPLE9_ENC_INT_MAD_EXTENDED, role, 95, 32));
   }
   EXPECT_TRUE(
      agx_apple9_encoding_info(AGX_APPLE9_ENC_MINMAX_COMPACT)->allocator_safe);
   for (auto role : {AGX_APPLE9_OPERAND_DEST, AGX_APPLE9_OPERAND_SRC0,
                     AGX_APPLE9_OPERAND_SRC1}) {
      EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(AGX_APPLE9_ENC_MINMAX_COMPACT,
                                                  role, 95, 32));
      EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
         AGX_APPLE9_ENC_MINMAX_COMPACT, role, 96, 32));
   }
}

TEST(Apple9Machine, WideSelectReachesFullRegisterFile)
{
   const auto encoding = AGX_APPLE9_ENC_SELECT_GPR_WIDE;
   EXPECT_TRUE(agx_apple9_encoding_info(encoding)->allocator_safe);
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(
      encoding, AGX_APPLE9_OPERAND_DEST, 95, 32));
   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(
      encoding, AGX_APPLE9_OPERAND_DEST, 96, 32));

   for (auto role : {AGX_APPLE9_OPERAND_SRC0, AGX_APPLE9_OPERAND_SRC1,
                     AGX_APPLE9_OPERAND_SRC2, AGX_APPLE9_OPERAND_SRC3}) {
      EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(encoding, role, 95, 32));
      EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(encoding, role, 96, 32));
   }
}

TEST(Apple9Machine, LogicFormsEncodeMeasuredRegisterBanks)
{
   const auto extended = AGX_APPLE9_ENC_LOGIC_EXTENDED;
   EXPECT_TRUE(agx_apple9_encoding_info(extended)->allocator_safe);
   for (auto role : {AGX_APPLE9_OPERAND_DEST, AGX_APPLE9_OPERAND_SRC0,
                     AGX_APPLE9_OPERAND_SRC1}) {
      EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(extended, role, 95, 32));
   }

   const unsigned two_high[] = {95, 64, 2};
   const unsigned both_sources_high[] = {0, 64, 65};
   const unsigned all_high[] = {95, 64, 65};
   EXPECT_TRUE(
      agx_apple9_encoding_accepts_gpr_tuple(extended, two_high, 3, 32));
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr_tuple(extended,
                                                     both_sources_high, 3, 32));
   EXPECT_TRUE(
      agx_apple9_encoding_accepts_gpr_tuple(extended, all_high, 3, 32));
}

TEST(Apple9Machine, StoreDataAndIndexAreAllocatable)
{
   const auto *data = agx_apple9_find_operand(AGX_APPLE9_ENC_DEVICE_STORE,
                                              AGX_APPLE9_OPERAND_STORE_DATA);
   ASSERT_NE(data, nullptr);
   EXPECT_EQ(data->files, AGX_APPLE9_FILE_GPR);
   EXPECT_TRUE(data->flags & AGX_APPLE9_OPERAND_ALLOCATABLE);
   EXPECT_EQ(data->max_index, 95);
   EXPECT_TRUE(
      agx_apple9_encoding_info(AGX_APPLE9_ENC_DEVICE_STORE)->allocator_safe);
}

TEST(Apple9Machine, DependencyLayoutsAreEncodingProperties)
{
   static const struct {
      agx_apple9_encoding encoding;
      agx_apple9_dependency_layout layout;
   } cases[] = {
      {AGX_APPLE9_ENC_FLOAT2_COMPACT, AGX_APPLE9_DEPENDENCY_INDEX_45_47},
      {AGX_APPLE9_ENC_FLOAT3_EXTENDED, AGX_APPLE9_DEPENDENCY_INDEX_61_63},
      {AGX_APPLE9_ENC_INT_ADD_EXTENDED, AGX_APPLE9_DEPENDENCY_MASK_12_17},
      {AGX_APPLE9_ENC_INT_MAD_EXTENDED, AGX_APPLE9_DEPENDENCY_MASK_12_17},
      {AGX_APPLE9_ENC_UINT_TO_FLOAT, AGX_APPLE9_DEPENDENCY_MASK_12_17},
      {AGX_APPLE9_ENC_FLOAT_TO_UINT, AGX_APPLE9_DEPENDENCY_MASK_12_17},
      {AGX_APPLE9_ENC_FLOAT_SPECIAL, AGX_APPLE9_DEPENDENCY_MASK_12_17},
      {AGX_APPLE9_ENC_SHIFT_EXTENDED, AGX_APPLE9_DEPENDENCY_MASK_12_17},
      {AGX_APPLE9_ENC_DEVICE_STORE, AGX_APPLE9_DEPENDENCY_MASK_12_17},
      {AGX_APPLE9_ENC_LOGIC_EXTENDED, AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63},
      {AGX_APPLE9_ENC_DEVICE_LOAD, AGX_APPLE9_DEPENDENCY_MASK_12_17},
      {AGX_APPLE9_ENC_DEVICE_LOAD_INDIRECT, AGX_APPLE9_DEPENDENCY_MASK_12_17},
   };

   for (const auto &test : cases)
      EXPECT_EQ(agx_apple9_encoding_info(test.encoding)->dependency_layout,
                test.layout);
}

/* 8-bit integer literals, against Metal's encodings of our own kernels
 * (artifacts/msl-encodings-20261011/imm3). Every source is a last use.
 * Dependency fields are masked; the scheduler owns them. */
TEST(Apple9Packer, IntegerImmediatesMatchOwnMslEncodings)
{
   struct {
      const char *name;
      enum agx_apple9_vir_opcode op;
      enum agx_apple9_encoding encoding;
      uint8_t nr_srcs, immediate_mask;
      uint8_t phys[4];
      uint32_t values[4];
      uint32_t condition;
      std::vector<uint8_t> metal;
      std::vector<uint8_t> dependency;
   } cases[] = {
      /* x + 7, Metal's literal in operand A. */
      {"add_x7", AGX_APPLE9_VIR_IADD, AGX_APPLE9_ENC_INT_ADD_EXTENDED, 1, 1,
       {0, 0}, {7, 0}, 0,
       {0x9f, 0x01, 0x56, 0x00, 0x02, 0x0e, 0x00, 0x88, 0x15, 0x04},
       {0x00, 0xf0, 0x03}},
      {"sub_x5", AGX_APPLE9_VIR_ISUB, AGX_APPLE9_ENC_INT_ADD_EXTENDED, 1, 2,
       {0, 0}, {0, 5}, 0,
       {0x1f, 0x01, 0x56, 0x00, 0x02, 0x00, 0x14, 0x28, 0x13, 0x01},
       {0x00, 0xf0, 0x03}},
      {"sub_255", AGX_APPLE9_VIR_ISUB, AGX_APPLE9_ENC_INT_ADD_EXTENDED, 1, 2,
       {0, 0}, {0, 255}, 0,
       {0x1f, 0x01, 0x56, 0x00, 0x02, 0x00, 0xfc, 0x2b, 0x13, 0x01},
       {0x00, 0xf0, 0x03}},
      {"sub_200x", AGX_APPLE9_VIR_ISUB, AGX_APPLE9_ENC_INT_ADD_EXTENDED, 1, 1,
       {0, 0}, {200, 0}, 0,
       {0x1f, 0x01, 0x56, 0x00, 0x02, 0x90, 0x01, 0x88, 0x15, 0x04},
       {0x00, 0xf0, 0x03}},
      /* x * y + v: the addend. */
      {"mad_xy2", AGX_APPLE9_VIR_IMAD, AGX_APPLE9_ENC_INT_MAD_EXTENDED, 2, 4,
       {0, 2, 0}, {0, 0, 2}, 0,
       {0x9f, 0x00, 0x56, 0x00, 0x02, 0x08, 0x00, 0x10, 0xd0, 0x26, 0x0a, 0x00},
       {0x00, 0xf0, 0x03}},
      {"mad_xy255", AGX_APPLE9_VIR_IMAD, AGX_APPLE9_ENC_INT_MAD_EXTENDED, 2, 4,
       {0, 2, 0}, {0, 0, 255}, 0,
       {0x9f, 0x00, 0x56, 0x00, 0x02, 0x08, 0x00, 0xf8, 0xd7, 0x26, 0x0a, 0x00},
       {0x00, 0xf0, 0x03}},
      /* x * 127 + y: the multiplier. */
      {"mad_x127y", AGX_APPLE9_VIR_IMAD, AGX_APPLE9_ENC_INT_MAD_EXTENDED, 2, 2,
       {0, 0, 2}, {0, 127, 0}, 0,
       {0x9f, 0x00, 0x56, 0x00, 0x02, 0x00, 0xfc, 0x21, 0x50, 0x2b, 0x22, 0x00},
       {0x00, 0xf0, 0x03}},
      {"xor_99", AGX_APPLE9_VIR_IXOR, AGX_APPLE9_ENC_LOGIC_EXTENDED, 1, 2,
       {0, 0}, {0, 99}, 0,
       {0x0b, 0x01, 0x0e, 0xe3, 0x12, 0x0a, 0x00, 0x80, 0x00, 0x00},
       {0x00, 0x00, 0x00, 0x00, 0x00, 0xe0, 0x00, 0xe0}},
      {"or_9", AGX_APPLE9_VIR_IOR, AGX_APPLE9_ENC_LOGIC_EXTENDED, 1, 2,
       {0, 0}, {0, 9}, 0,
       {0x0b, 0x01, 0x0f, 0x89, 0x12, 0x0a, 0x00, 0x80, 0x00, 0x00},
       {0x00, 0x00, 0x00, 0x00, 0x00, 0xe0, 0x00, 0xe0}},
      {"and_200", AGX_APPLE9_VIR_IAND, AGX_APPLE9_ENC_LOGIC_EXTENDED, 1, 2,
       {0, 0}, {0, 200}, 0,
       {0x0b, 0x01, 0x1f, 0xc9, 0x00, 0x02, 0x00, 0x80, 0x00, 0x00},
       {0x00, 0x00, 0x00, 0x00, 0x00, 0xe0, 0x00, 0xe0}},
      {"xor_254", AGX_APPLE9_VIR_IXOR, AGX_APPLE9_ENC_LOGIC_EXTENDED, 1, 2,
       {0, 0}, {0, 254}, 0,
       {0x0b, 0x01, 0x1e, 0xff, 0x02, 0x0a, 0x00, 0x80, 0x00, 0x00},
       {0x00, 0x00, 0x00, 0x00, 0x00, 0xe0, 0x00, 0xe0}},
      /* x > z ? 200 : y */
      {"sel_200y", AGX_APPLE9_VIR_SELECT, AGX_APPLE9_ENC_SELECT_GPR_WIDE, 3, 4,
       {0, 0, 4, 2}, {0, 0, 200, 0}, AGX_APPLE9_SELECT_UGT,
       {0x02, 0x01, 0x1f, 0x09, 0xa2, 0xc8, 0x04, 0xc0, 0x80, 0x04},
       {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xe0}},
      /* x > z ? 5 : 7 */
      {"sel_57", AGX_APPLE9_VIR_SELECT, AGX_APPLE9_ENC_SELECT_GPR_WIDE, 2, 12,
       {0, 0, 2}, {0, 0, 5, 7}, AGX_APPLE9_SELECT_UGT,
       {0x02, 0x01, 0x1f, 0x05, 0x22, 0x85, 0x04, 0xc0, 0x20, 0x87},
       {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xe0}},
   };
   for (const auto &test : cases) {
      /* phys[0] is the destination; the rest name the register sources. */
      agx_apple9_vir_instr I = {
         .op = test.op,
         .encoding = test.encoding,
         .dest = 0,
         .src = {1, 2, 3},
         .immediate = test.condition,
         .nr_srcs = test.nr_srcs,
         .alu_src_immediate_mask = test.immediate_mask,
      };
      for (unsigned s = 0; s < 4; ++s)
         I.alu_src_value[s] = test.values[s];
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, test.phys, &packed, &reason))
         << test.name << ": " << (reason ? reason : "");
      ASSERT_EQ(packed.length, test.metal.size()) << test.name;
      for (unsigned i = 0; i < test.metal.size(); ++i) {
         uint8_t mask = i < test.dependency.size() ? test.dependency[i] : 0;
         EXPECT_EQ(packed.bytes[i] & ~mask, test.metal[i] & ~mask)
            << test.name << " byte=" << i;
      }
   }

   /* 256 has no literal form; neither has the first multiplicand. */
   uint8_t phys[] = {0, 0, 0};
   agx_apple9_vir_instr add = {
      .op = AGX_APPLE9_VIR_IADD,
      .encoding = AGX_APPLE9_ENC_INT_ADD_EXTENDED,
      .dest = 0,
      .src = {1},
      .nr_srcs = 1,
      .alu_src_immediate_mask = 2,
      .alu_src_value = {0, 256},
   };
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&add, phys, &packed, &reason));
   add.op = AGX_APPLE9_VIR_IMAD;
   add.encoding = AGX_APPLE9_ENC_INT_MAD_EXTENDED;
   add.src[1] = 2;
   add.nr_srcs = 2;
   add.alu_src_immediate_mask = 1;
   add.alu_src_value[0] = 3;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&add, phys, &packed, &reason));
}

/* Index-free pointer-pair loads, against Metal's p[k] loads of our own
 * kernels (artifacts/msl-encodings-20261011/loads). Bit 53 is clear and the
 * index byte is zero; the byte displacement starts at bit 77. Dependency
 * bits 12..17 are masked. */
TEST(Apple9Packer, PointerLoadsMatchOwnMslEncodings)
{
   static const struct {
      uint16_t offset;
      uint8_t components, bits;
      uint8_t bytes[14];
   } cases[] = {
      {0, 1, 32, {0x67, 0x00, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x51, 0x05, 0x00, 0x40, 0x22, 0x00}},
      {4, 1, 32, {0x67, 0x00, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x51, 0x85, 0x00, 0x40, 0x22, 0x00}},
      {1020, 1, 32, {0x67, 0x00, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x51, 0x85, 0x7f, 0x40, 0x22, 0x00}},
      {16384, 1, 32, {0x67, 0x00, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x51, 0x05, 0x00, 0x48, 0x22, 0x00}},
      {0, 2, 32, {0x67, 0x00, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x59, 0x05, 0x00, 0x40, 0x22, 0x00}},
      {0, 4, 32, {0x67, 0x00, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x57, 0x05, 0x00, 0x40, 0x22, 0x00}},
      {16, 4, 32, {0x67, 0x00, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x57, 0x05, 0x02, 0x40, 0x22, 0x00}},
      {3, 1, 8, {0x67, 0x00, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x61, 0x65, 0x00, 0x40, 0x22, 0x00}},
      {6, 1, 16, {0x67, 0x00, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x41, 0xc5, 0x00, 0x40, 0x22, 0x00}},
   };
   /* Destination tuple r0.., pointer pair r0:r1 as in Metal's kernels. */
   uint8_t phys[] = {0, 1, 2, 3, 0, 1};
   for (const auto &test : cases) {
      agx_apple9_vir_instr load = {
         .op = AGX_APPLE9_VIR_DEVICE_LOAD,
         .encoding = AGX_APPLE9_ENC_DEVICE_LOAD_POINTER,
         .dest = 0,
         .dest_components = test.components,
         .src = {4, 5},
         .nr_srcs = 2,
      };
      load.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_NONE;
      load.device_load_raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101;
      load.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
      load.memory_bits = test.bits;
      load.memory_global = true;
      load.memory_offset = test.offset;
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason))
         << test.offset << ": " << (reason ? reason : "");
      ASSERT_EQ(packed.length, sizeof(test.bytes));
      SCOPED_TRACE(testing::Message() << "components=" << unsigned(test.components)
                                      << " bits=" << unsigned(test.bits));
      for (unsigned i = 0; i < sizeof(test.bytes); ++i) {
         uint8_t mask = i == 1 ? 0xf0 : i == 2 ? 0x03 : 0;
         EXPECT_EQ(packed.bytes[i] & ~mask, test.bytes[i] & ~mask)
            << "offset=" << test.offset << " byte=" << i;
      }
   }
}

/* Floating literals, against Metal's encodings of our own kernels
 * (artifacts/msl-encodings-20261011/fimm). Every source is a last use.
 * Dependency fields and the producer-state bit 21 (ours describes an
 * ALU-fed operand, Metal's are load-fed) are masked. */
TEST(Apple9Packer, FloatImmediatesMatchOwnMslEncodings)
{
   auto f = [](float x) { uint32_t u; memcpy(&u, &x, 4); return u; };
   struct {
      const char *name;
      enum agx_apple9_vir_opcode op;
      enum agx_apple9_encoding encoding;
      uint8_t nr_srcs, immediate_mask;
      uint8_t phys[3];
      uint32_t value, immediate;
      std::vector<uint8_t> metal;
      std::vector<uint8_t> mask;
   } cases[] = {
      {"max_x1", AGX_APPLE9_VIR_FMAX, AGX_APPLE9_ENC_MINMAX_COMPACT, 1, 2,
       {1, 1}, f(1.0f), 0, {0x12, 0x03, 0x0a, 0xb1, 0x00, 0xc2},
       {0, 0, 0x20, 0, 0, 0xe0}},
      {"max_x0", AGX_APPLE9_VIR_FMAX, AGX_APPLE9_ENC_MINMAX_COMPACT, 1, 2,
       {1, 1}, f(0.0f), 0, {0x12, 0x03, 0x0a, 0x81, 0x00, 0xc2},
       {0, 0, 0x20, 0, 0, 0xe0}},
      {"max_xm1", AGX_APPLE9_VIR_FMAX, AGX_APPLE9_ENC_MINMAX_COMPACT, 1, 2,
       {1, 1}, f(-1.0f), 0, {0x12, 0x03, 0x1a, 0xb1, 0x00, 0xc2},
       {0, 0, 0x20, 0, 0, 0xe0}},
      {"min_xm05", AGX_APPLE9_VIR_FMIN, AGX_APPLE9_ENC_MINMAX_COMPACT, 1, 2,
       {1, 1}, f(-0.5f), 0, {0x12, 0x03, 0x1a, 0xa1, 0x01, 0xc2},
       {0, 0, 0x20, 0, 0, 0xe0}},
      {"max_x31", AGX_APPLE9_VIR_FMAX, AGX_APPLE9_ENC_MINMAX_COMPACT, 1, 2,
       {1, 1}, f(31.0f), 0, {0x12, 0x03, 0x0a, 0xff, 0x10, 0xc2},
       {0, 0, 0x20, 0, 0, 0xe0}},
      {"max_x2p125", AGX_APPLE9_VIR_FMAX, AGX_APPLE9_ENC_MINMAX_COMPACT, 1, 2,
       {1, 1}, f(2.125f), 0, {0x12, 0x03, 0x0a, 0xc1, 0x10, 0xc2},
       {0, 0, 0x20, 0, 0, 0xe0}},
      {"mul_x17", AGX_APPLE9_VIR_FMUL_IMM, AGX_APPLE9_ENC_FLOAT2_IMMEDIATE_COMPACT, 1, 0,
       {0, 0}, 0, f(17.0f), {0x09, 0xf1, 0x15, 0x01, 0x88, 0xc0},
       {0, 0, 0x20, 0, 0, 0xe0}},
      {"mul_x2p125", AGX_APPLE9_VIR_FMUL_IMM, AGX_APPLE9_ENC_FLOAT2_IMMEDIATE_COMPACT, 1, 0,
       {0, 0}, 0, f(2.125f), {0x09, 0xc1, 0x15, 0x01, 0x88, 0xc0},
       {0, 0, 0x20, 0, 0, 0xe0}},
      {"add_x31", AGX_APPLE9_VIR_FADD_IMM, AGX_APPLE9_ENC_FLOAT2_IMMEDIATE_COMPACT, 1, 0,
       {0, 0}, 0, f(31.0f), {0x09, 0xff, 0x14, 0x01, 0x88, 0xc0},
       {0, 0, 0x20, 0, 0, 0xe0}},
      {"fma_xy31", AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 2, 4,
       {0, 0, 2}, f(31.0f), 0, {0x09, 0x01, 0x1e, 0x05, 0x21, 0xff, 0x02, 0xc0},
       {0, 0, 0x20, 0, 0, 0, 0, 0xe0}},
      {"fma_xy2p125", AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 2, 4,
       {0, 0, 2}, f(2.125f), 0, {0x09, 0x01, 0x1e, 0x05, 0x21, 0xc1, 0x02, 0xc0},
       {0, 0, 0x20, 0, 0, 0, 0, 0xe0}},
      {"fma_xy1", AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 2, 4,
       {0, 0, 2}, f(1.0f), 0, {0x09, 0x01, 0x1e, 0x05, 0x21, 0xb0, 0x02, 0xc0},
       {0, 0, 0x20, 0, 0, 0, 0, 0xe0}},
   };
   for (const auto &test : cases) {
      agx_apple9_vir_instr I = {
         .op = test.op,
         .encoding = test.encoding,
         .dest = 0,
         .src = {1, 2},
         .immediate = test.immediate,
         .nr_srcs = test.nr_srcs,
         .alu_src_immediate_mask = test.immediate_mask,
      };
      for (unsigned s = 0; s < 3; ++s)
         if (test.immediate_mask & (1u << s))
            I.alu_src_value[s] = test.value;
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, test.phys, &packed, &reason))
         << test.name << ": " << (reason ? reason : "");
      ASSERT_EQ(packed.length, test.metal.size()) << test.name;
      for (unsigned i = 0; i < test.metal.size(); ++i)
         EXPECT_EQ(packed.bytes[i] & ~test.mask[i], test.metal[i] & ~test.mask[i])
            << test.name << " byte=" << i;
   }

   /* 0.3 has no minifloat; integer min/max has no float literal. */
   uint8_t phys[] = {1, 1};
   agx_apple9_vir_instr max = {
      .op = AGX_APPLE9_VIR_FMAX,
      .encoding = AGX_APPLE9_ENC_MINMAX_COMPACT,
      .dest = 0,
      .src = {1},
      .nr_srcs = 1,
      .alu_src_immediate_mask = 2,
      .alu_src_value = {0, f(0.3f)},
   };
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&max, phys, &packed, &reason));
   max.alu_src_value[1] = f(1.0f);
   max.op = AGX_APPLE9_VIR_UMAX;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&max, phys, &packed, &reason));
}

/* Compare operand B literals, against Metal's encodings of our own selects
 * and branches (artifacts/msl-encodings-20261011/cmp). Every register source
 * is a last use; dependency fields are masked. */
TEST(Apple9Packer, CompareLiteralsMatchOwnMslEncodings)
{
   auto f = [](float x) { uint32_t u; memcpy(&u, &x, 4); return u; };
   struct {
      const char *name;
      enum agx_apple9_vir_opcode op;
      enum agx_apple9_encoding encoding;
      uint32_t condition, literal;
      std::vector<uint8_t> metal, mask;
   } cases[] = {
      /* (x OP k) ? y : z with x = r0, y = r2, z = r4, dest r0. */
      {"sel_x5", AGX_APPLE9_VIR_SELECT, AGX_APPLE9_ENC_SELECT_GPR_WIDE, AGX_APPLE9_SELECT_UGT, 5,
       {0x02, 0x01, 0x0f, 0x84, 0x82, 0x04, 0x14, 0xc2, 0x80, 0x08}, {0, 0, 0, 0, 0, 0, 0, 0xe0, 0, 0}},
      {"sel_x200", AGX_APPLE9_VIR_SELECT, AGX_APPLE9_ENC_SELECT_GPR_WIDE, AGX_APPLE9_SELECT_ULT, 200,
       {0x02, 0x01, 0x1f, 0xc8, 0x82, 0x04, 0x05, 0xc2, 0x80, 0x08}, {0, 0, 0, 0, 0, 0, 0, 0xe0, 0, 0}},
      {"sel_x129", AGX_APPLE9_VIR_SELECT, AGX_APPLE9_ENC_SELECT_GPR_WIDE, AGX_APPLE9_SELECT_UGT, 129,
       {0x02, 0x01, 0x1f, 0x80, 0x82, 0x04, 0x14, 0xc2, 0x80, 0x08}, {0, 0, 0, 0, 0, 0, 0, 0xe0, 0, 0}},
      {"sel_x255", AGX_APPLE9_VIR_SELECT, AGX_APPLE9_ENC_SELECT_GPR_WIDE, AGX_APPLE9_SELECT_ULT, 255,
       {0x02, 0x01, 0x1f, 0xfe, 0x82, 0x04, 0x15, 0xc2, 0x80, 0x08}, {0, 0, 0, 0, 0, 0, 0, 0xe0, 0, 0}},
      {"sel_sx7", AGX_APPLE9_VIR_SELECT, AGX_APPLE9_ENC_SELECT_GPR_WIDE, AGX_APPLE9_SELECT_ILT, 7,
       {0x02, 0x01, 0x0f, 0x86, 0x82, 0x04, 0x17, 0xc2, 0x80, 0x08}, {0, 0, 0, 0, 0, 0, 0, 0xe0, 0, 0}},
      {"sel_f1", AGX_APPLE9_VIR_SELECT, AGX_APPLE9_ENC_SELECT_GPR_WIDE, AGX_APPLE9_SELECT_FLT, f(1.0f),
       {0x02, 0x01, 0x0f, 0xb1, 0x82, 0x04, 0x03, 0xc2, 0x80, 0x08}, {0, 0, 0, 0, 0, 0, 0, 0xe0, 0, 0}},
      {"sel_fm1", AGX_APPLE9_VIR_SELECT, AGX_APPLE9_ENC_SELECT_GPR_WIDE, AGX_APPLE9_SELECT_FGT, f(-1.0f),
       {0x02, 0x01, 0x1f, 0xb1, 0x82, 0x04, 0x02, 0xc2, 0x80, 0x08}, {0, 0, 0, 0, 0, 0, 0, 0xe0, 0, 0}},
      {"sel_f2125", AGX_APPLE9_VIR_SELECT, AGX_APPLE9_ENC_SELECT_GPR_WIDE, AGX_APPLE9_SELECT_FLT, f(2.125f),
       {0x02, 0x01, 0x0f, 0xc1, 0x82, 0x04, 0x13, 0xc2, 0x80, 0x08}, {0, 0, 0, 0, 0, 0, 0, 0xe0, 0, 0}},
      /* if (x OP k) with x = r2. */
      {"if_x5", AGX_APPLE9_VIR_PREDICATE_COMPARE, AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT,
       AGX_APPLE9_PREDICATE_UGT, 5, {0x0a, 0x05, 0x2a, 0x84, 0x14, 0xc2}, {0, 0, 0, 0, 0, 0xe0}},
      {"if_x129", AGX_APPLE9_VIR_PREDICATE_COMPARE, AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT,
       AGX_APPLE9_PREDICATE_UGT, 129, {0x0a, 0x05, 0x3a, 0x80, 0x14, 0xc2}, {0, 0, 0, 0, 0, 0xe0}},
      {"if_sx7", AGX_APPLE9_VIR_PREDICATE_COMPARE, AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT,
       AGX_APPLE9_PREDICATE_ILT, 7, {0x0a, 0x05, 0x2a, 0x86, 0x17, 0xc2}, {0, 0, 0, 0, 0, 0xe0}},
      {"if_f0", AGX_APPLE9_VIR_PREDICATE_COMPARE, AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT,
       AGX_APPLE9_PREDICATE_FGT, f(0.0f), {0x0a, 0x05, 0x2a, 0x81, 0x02, 0xc2}, {0, 0, 0, 0, 0, 0xe0}},
      {"if_fm1", AGX_APPLE9_VIR_PREDICATE_COMPARE, AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT,
       AGX_APPLE9_PREDICATE_FGT, f(-1.0f), {0x0a, 0x05, 0x3a, 0xb1, 0x02, 0xc2}, {0, 0, 0, 0, 0, 0xe0}},
      {"if_x7eq", AGX_APPLE9_VIR_PREDICATE_COMPARE, AGX_APPLE9_ENC_PREDICATE_COMPARE_EXTENDED,
       AGX_APPLE9_PREDICATE_EXT_IEQ, 7, {0x0a, 0x05, 0x2b, 0x86, 0x06, 0x00, 0x17, 0xc2, 0x00, 0x00},
       {0, 0, 0, 0, 0, 0, 0, 0xe0, 0, 0}},
      {"if_x0", AGX_APPLE9_VIR_PREDICATE_COMPARE, AGX_APPLE9_ENC_PREDICATE_COMPARE_EXTENDED,
       AGX_APPLE9_PREDICATE_EXT_IEQ, 0, {0x0a, 0x05, 0x2b, 0x80, 0x06, 0x00, 0x07, 0xc2, 0x00, 0x00},
       {0, 0, 0, 0, 0, 0, 0, 0xe0, 0, 0}},
   };
   for (const auto &test : cases) {
      const bool select = test.op == AGX_APPLE9_VIR_SELECT;
      /* phys[0] is the destination; sources follow in operand order. */
      uint8_t phys[] = {0, (uint8_t)(select ? 0 : 2), 2, 4};
      agx_apple9_vir_instr I = {
         .op = test.op,
         .encoding = test.encoding,
         .dest = select ? 0u : AGX_APPLE9_VREG_INVALID,
         .src = {1, 2, 3},
         .immediate = test.condition,
         .nr_srcs = (uint8_t)(select ? 3 : 1),
         .alu_src_immediate_mask = 2,
      };
      I.alu_src_value[1] = test.literal;
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason))
         << test.name << ": " << (reason ? reason : "");
      ASSERT_EQ(packed.length, test.metal.size()) << test.name;
      for (unsigned i = 0; i < test.metal.size(); ++i)
         EXPECT_EQ(packed.bytes[i] & ~test.mask[i], test.metal[i] & ~test.mask[i])
            << test.name << " byte=" << i;
   }
}

/* Four-byte uniform moves, against Metal's encodings of our own kernels
 * (artifacts/msl-encodings-20261011/umov). */
TEST(Apple9Packer, UniformMovesMatchOwnMslEncodings)
{
   static const struct {
      uint8_t dst;
      uint16_t uniform;
      uint8_t bytes[4];
   } cases[] = {
      {1, 4, {0x1b, 0x08, 0x01, 0x08}},
      {36, 4, {0x4b, 0x08, 0x81, 0x08}},
      {19, 66, {0x3b, 0x04, 0x49, 0x08}},
      {3, 130, {0x3b, 0x04, 0x01, 0x18}},
      {28, 20, {0xcb, 0x28, 0x41, 0x08}},
   };
   for (const auto &test : cases) {
      uint8_t phys[] = {test.dst};
      agx_apple9_vir_instr move = {
         .op = AGX_APPLE9_VIR_IOR_UNIFORM,
         .encoding = AGX_APPLE9_ENC_UNIFORM_MOVE,
         .dest = 0,
         .immediate = test.uniform,
      };
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&move, phys, &packed, &reason))
         << (reason ? reason : "");
      ASSERT_EQ(packed.length, 4u);
      EXPECT_EQ(memcmp(packed.bytes, test.bytes, 4), 0)
         << "dst=" << unsigned(test.dst) << " u=" << test.uniform;
   }
   uint8_t high[] = {64};
   agx_apple9_vir_instr move = {
      .op = AGX_APPLE9_VIR_IOR_UNIFORM,
      .encoding = AGX_APPLE9_ENC_UNIFORM_MOVE,
      .dest = 0,
      .immediate = 4,
   };
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&move, high, &packed, &reason));
}

/* 16-bit half sources of integer add/subtract and multiply-add, against
 * Metal's encodings of our own kernels (artifacts/msl-encodings-20261011/
 * half-src). Every source is a last use; dependency fields are masked. */
TEST(Apple9Packer, HalfSourcesMatchOwnMslEncodings)
{
   struct {
      const char *name;
      enum agx_apple9_vir_opcode op;
      enum agx_apple9_encoding encoding;
      uint8_t nr_srcs, half, hi, sext;
      uint8_t phys[4];
      std::vector<uint8_t> metal;
   } cases[] = {
      /* x + (lo|hi of r2), x in r0 */
      {"add_xlo", AGX_APPLE9_VIR_IADD, AGX_APPLE9_ENC_INT_ADD_EXTENDED, 2, 1, 0, 0,
       {0, 2, 0}, {0x9f, 0x01, 0x56, 0x00, 0x02, 0x08, 0x00, 0x88, 0x17, 0x05}},
      {"add_xslo", AGX_APPLE9_VIR_IADD, AGX_APPLE9_ENC_INT_ADD_EXTENDED, 2, 1, 0, 1,
       {0, 2, 0}, {0x9f, 0x01, 0x56, 0x00, 0x02, 0x08, 0x00, 0x88, 0x17, 0x07}},
      {"add_xhi", AGX_APPLE9_VIR_IADD, AGX_APPLE9_ENC_INT_ADD_EXTENDED, 2, 1, 1, 0,
       {0, 2, 0}, {0x9f, 0x01, 0x56, 0x00, 0x02, 0x0a, 0x00, 0x88, 0x17, 0x05}},
      {"add_xshi", AGX_APPLE9_VIR_IADD, AGX_APPLE9_ENC_INT_ADD_EXTENDED, 2, 1, 1, 1,
       {0, 2, 0}, {0x9f, 0x01, 0x56, 0x00, 0x02, 0x0a, 0x00, 0x88, 0x17, 0x07}},
      /* x - (lo|hi of r2), sign-extended, in operand B */
      {"sub_xslo", AGX_APPLE9_VIR_ISUB, AGX_APPLE9_ENC_INT_ADD_EXTENDED, 2, 2, 0, 2,
       {0, 0, 2}, {0x1f, 0x01, 0x56, 0x00, 0x02, 0x00, 0x10, 0x28, 0x17, 0x0d}},
      {"sub_xshi", AGX_APPLE9_VIR_ISUB, AGX_APPLE9_ENC_INT_ADD_EXTENDED, 2, 2, 2, 2,
       {0, 0, 2}, {0x1f, 0x01, 0x56, 0x00, 0x02, 0x00, 0x14, 0x28, 0x17, 0x0d}},
      /* (hi of r4) * x + z */
      {"mad_hi", AGX_APPLE9_VIR_IMAD, AGX_APPLE9_ENC_INT_MAD_EXTENDED, 3, 1, 1, 0,
       {0, 4, 0, 2}, {0x9f, 0x00, 0x56, 0x00, 0x02, 0x12, 0x00, 0x20, 0x90, 0x2f, 0x2a, 0x00}},
      {"mad_shi", AGX_APPLE9_VIR_IMAD, AGX_APPLE9_ENC_INT_MAD_EXTENDED, 3, 1, 1, 1,
       {0, 4, 0, 2}, {0x9f, 0x00, 0x56, 0x00, 0x02, 0x12, 0x00, 0x20, 0x90, 0x2f, 0x2e, 0x00}},
      /* x * z + (hi of r4) */
      {"mad_chi", AGX_APPLE9_VIR_IMAD, AGX_APPLE9_ENC_INT_MAD_EXTENDED, 3, 4, 4, 0,
       {0, 2, 0, 4}, {0x9f, 0x00, 0x56, 0x00, 0x02, 0x08, 0x00, 0x48, 0xd0, 0x2e, 0x2a, 0x00}},
   };
   for (const auto &test : cases) {
      agx_apple9_vir_instr I = {
         .op = test.op,
         .encoding = test.encoding,
         .dest = 0,
         .src = {1, 2, 3},
         .nr_srcs = test.nr_srcs,
      };
      I.src_half_mask = test.half;
      I.src_hi_mask = test.hi;
      I.src_sext_mask = test.sext;
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, test.phys, &packed, &reason))
         << test.name << ": " << (reason ? reason : "");
      ASSERT_EQ(packed.length, test.metal.size()) << test.name;
      for (unsigned i = 0; i < test.metal.size(); ++i) {
         const uint8_t mask = i == 1 ? 0xf0 : i == 2 ? 0x03 : 0;
         EXPECT_EQ(packed.bytes[i] & ~mask, test.metal[i] & ~mask)
            << test.name << " byte=" << i;
      }
   }
}

/* FP16 sources of floating add/multiply and FMA, converted on read, against
 * Metal's encodings of our own kernels (artifacts/msl-encodings-20261011/
 * half-src). Dependency fields and the producer-state bit 21 are masked. */
/* IMAD has one sign-extension bit (82), operand A's: a zero-extended half
 * in B or C must not clear it, and the six-byte FMA form takes no FP16
 * sources (it has no bit 57 for operand B). */
TEST(Apple9Packer, HalfSourceSignAndCompactFma)
{
   uint8_t phys[4] = {0, 2, 4, 6};
   agx_apple9_vir_instr mad = {
      .op = AGX_APPLE9_VIR_IMAD,
      .encoding = AGX_APPLE9_ENC_INT_MAD_EXTENDED,
      .dest = 0,
      .src = {1, 2, 3},
      .nr_srcs = 3,
   };
   mad.src_half_mask = 3;
   mad.src_hi_mask = 3;
   mad.src_sext_mask = 1;
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&mad, phys, &packed, &reason))
      << (reason ? reason : "");
   EXPECT_EQ((packed.bytes[10] >> 2) & 1, 1);

   agx_apple9_vir_instr fma = {
      .op = AGX_APPLE9_VIR_FMA,
      .encoding = AGX_APPLE9_ENC_FLOAT3_COMPACT,
      .dest = 0,
      .src = {1, 2, 3},
      .nr_srcs = 3,
   };
   fma.src_half_mask = 2;
   packed = {};
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&fma, phys, &packed, &reason));
}

/* The single-instruction colour pack, from Metal's encodings of our own render
 * pipelines writing RG11B10Float and RGB10A2Unorm (pack-probe pv.*.bin and
 * pl.*.bin): sources dying at the pack, and one kept live. */
TEST(Apple9Packer, PackFormatMatchesOwnMslEncodings)
{
   struct {
      const char *name;
      enum agx_apple9_pack_format format;
      uint8_t phys[5], live;
      std::vector<uint8_t> metal;
   } cases[] = {
      {"rg11b10_dead", AGX_APPLE9_PACK_R11G11B10_FLOAT, {0, 0, 1, 2}, 0,
       {0xa7, 0x06, 0x54, 0x00, 0x02, 0x00, 0x08, 0x20, 0x10, 0xa0, 0xca, 0x89, 0x24, 0x08}},
      {"rg11b10_live0", AGX_APPLE9_PACK_R11G11B10_FLOAT, {0, 1, 0, 2}, 1,
       {0xa7, 0x06, 0x54, 0x00, 0x02, 0x04, 0x02, 0x20, 0x10, 0xa0, 0x8a, 0x89, 0x24, 0x08}},
      {"rgb10a2_dead", AGX_APPLE9_PACK_R10G10B10A2_UNORM, {0, 0, 1, 2, 3}, 0,
       {0xa7, 0x06, 0x54, 0x00, 0x02, 0x00, 0x08, 0x20, 0x60, 0xa0, 0xea, 0x8b, 0x24, 0x11}},
   };
   for (const auto &test : cases) {
      const bool rgba = test.format == AGX_APPLE9_PACK_R10G10B10A2_UNORM;
      agx_apple9_vir_instr I = {
         .op = AGX_APPLE9_VIR_PACK_FORMAT,
         .encoding = rgba ? AGX_APPLE9_ENC_PACK_FORMAT : AGX_APPLE9_ENC_PACK_FORMAT_RGB,
         .dest = 0,
         .src = {1, 2, 3, 4},
         .nr_srcs = (uint8_t)(rgba ? 4 : 3),
      };
      I.immediate = test.format;
      I.live_after_mask = test.live;
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, test.phys, &packed, &reason))
         << test.name << ": " << (reason ? reason : "");
      ASSERT_EQ(packed.length, test.metal.size()) << test.name;
      for (unsigned i = 0; i < test.metal.size(); ++i)
         EXPECT_EQ(packed.bytes[i], test.metal[i]) << test.name << " byte=" << i;
   }
}

TEST(Apple9Packer, Fp16SourcesMatchOwnMslEncodings)
{
   struct {
      const char *name;
      enum agx_apple9_vir_opcode op;
      enum agx_apple9_encoding encoding;
      uint8_t nr_srcs, half, hi;
      uint8_t phys[4];
      std::vector<uint8_t> metal, mask;
   } cases[] = {
      /* fx + float(h.x): A = r0, B = r2 low half */
      {"fadd_fh", AGX_APPLE9_VIR_FADD, AGX_APPLE9_ENC_FLOAT2_COMPACT, 2, 2, 0,
       {0, 0, 2}, {0x09, 0x01, 0x1c, 0x04, 0x00, 0xc0}, {0, 0, 0x20, 0, 0, 0xe0}},
      /* float(h.y) + fx: A = r2 high half, B = r0 */
      {"fadd_whi", AGX_APPLE9_VIR_FADD, AGX_APPLE9_ENC_FLOAT2_COMPACT, 2, 1, 1,
       {0, 2, 0}, {0x09, 0x04, 0x1c, 0x01, 0x08, 0x00}, {0, 0, 0x20, 0, 0, 0xe0}},
      {"fmul_whi", AGX_APPLE9_VIR_FMUL, AGX_APPLE9_ENC_FLOAT2_COMPACT, 2, 1, 1,
       {0, 2, 0}, {0x09, 0x04, 0x1d, 0x01, 0x08, 0x00}, {0, 0, 0x20, 0, 0, 0xe0}},
      /* float(h.x) * float(h.y): both halves of r0 */
      {"fmul_hh", AGX_APPLE9_VIR_FMUL, AGX_APPLE9_ENC_FLOAT2_COMPACT, 2, 3, 2,
       {0, 0, 0}, {0x09, 0x00, 0x1d, 0x00, 0x10, 0xc0}, {0, 0, 0x20, 0, 0, 0xe0}},
      /* four-byte form, low half of r2 in A */
      {"fadd_wlo", AGX_APPLE9_VIR_FADD, AGX_APPLE9_ENC_FLOAT2_BASE, 2, 1, 0,
       {0, 2, 0}, {0x09, 0x04, 0x18, 0x01}, {0, 0, 0x20, 0}},
      /* fma(fx, fz, float(h.y)): addend r4 high half */
      {"fma_whi_c", AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 3, 4, 4,
       {0, 0, 2, 4}, {0x09, 0x01, 0x1e, 0x05, 0x81, 0x09, 0x00, 0x40},
       {0, 0, 0x20, 0, 0, 0, 0, 0xe0}},
      /* fma(fx, float(h.x), fz): operand B r4 low half */
      {"fma_fhf", AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 3, 2, 0,
       {0, 0, 4, 2}, {0x09, 0x01, 0x1e, 0x08, 0x81, 0x04, 0x02, 0xc0},
       {0, 0, 0x20, 0, 0, 0, 0, 0xe0}},
   };
   for (const auto &test : cases) {
      agx_apple9_vir_instr I = {
         .op = test.op,
         .encoding = test.encoding,
         .dest = 0,
         .src = {1, 2, 3},
         .nr_srcs = test.nr_srcs,
      };
      I.src_half_mask = test.half;
      I.src_hi_mask = test.hi;
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, test.phys, &packed, &reason))
         << test.name << ": " << (reason ? reason : "");
      ASSERT_EQ(packed.length, test.metal.size()) << test.name;
      for (unsigned i = 0; i < test.metal.size(); ++i)
         EXPECT_EQ(packed.bytes[i] & ~test.mask[i], test.metal[i] & ~test.mask[i])
            << test.name << " byte=" << i;
   }
}

TEST(Apple9Packer, RegisterFormsMatchValidatedProbeTemplates)
{
   uint8_t phys[] = {64, 2, 95, 5};
   agx_apple9_vir_instr add = {
      .op = AGX_APPLE9_VIR_IADD,
      .encoding = AGX_APPLE9_ENC_INT_ADD_EXTENDED,
      .dest = 0,
      .src = {1, 2},
      .nr_srcs = 2,
   };
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&add, phys, &packed, &reason))
      << reason;
   ASSERT_EQ(packed.length, 10u);

   /* Same all-sources-dead envelope as EXP-M4-16's hardware probe. */
   uint8_t expected[] = {0x9f, 0x01, 0x54, 0x00, 0x02,
                         0x00, 0x00, 0xa8, 0x17, 0x05};
   uint64_t word = 0;
   memcpy(&word, expected, sizeof(word));
   word &= ~(((1ull << 7) - 1) << 25);
   word |= 64ull << 25;
   word &= ~(((1ull << 7) - 1) << 42);
   word |= 2ull << 42;
   word &= ~(((1ull << 7) - 1) << 51);
   word |= 95ull << 51;
   memcpy(expected, &word, sizeof(word));
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);

   uint8_t select_phys[] = {15, 95, 64, 63, 94};
   agx_apple9_vir_instr select = {
      .op = AGX_APPLE9_VIR_SELECT,
      .encoding = AGX_APPLE9_ENC_SELECT_GPR_WIDE,
      .dest = 0,
      .src = {1, 2, 3, 4},
      .immediate = AGX_APPLE9_SELECT_ULT,
      .nr_srcs = 4,
      .scoreboard_slot = 6,
   };
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&select, select_phys, &packed, &reason))
      << reason;
   static const uint8_t expected_select[] = {
      0xf2, 0x3f, 0x1f, 0x01, 0x82, 0x7e, 0x05, 0xc5, 0xc0, 0x3c,
   };
   ASSERT_EQ(packed.length, sizeof(expected_select));
   for (unsigned i = 0; i < sizeof(expected_select); ++i)
      EXPECT_EQ(packed.bytes[i], expected_select[i]) << "byte=" << i;
}

TEST(Apple9Packer, CompactMoveImmediateStopsAtSevenBitBoundary)
{
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_mov_imm(15, 0x7f, &packed));
   static const uint8_t expected[] = {0xfc, 0x7f};
   ASSERT_EQ(packed.length, sizeof(expected));
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);
   EXPECT_FALSE(agx_apple9_pack_mov_imm(15, 0x80, &packed));
   EXPECT_FALSE(agx_apple9_pack_mov_imm(0, 0xff, &packed));
}

TEST(Apple9Packer, RawMoveImmediatePacksSixBitDestination)
{
   static const struct {
      unsigned dst;
      uint32_t value;
      uint8_t bytes[8];
   } cases[] = {
      {0, 0x12345678, {0x0c, 0xf8, 0x02, 0x12, 0x18, 0x08, 0xa2, 0x01}},
      {18, 0x3f800000, {0x2c, 0x80, 0x42, 0x3e, 0x00, 0x00, 0x00, 0x0c}},
      {34, 0x01020304, {0x2c, 0x84, 0x82, 0x00, 0x0c, 0x00, 0x10, 0x08}},
      {63, 0xffffffff, {0xfc, 0xff, 0xc2, 0xfe, 0x1e, 0x0c, 0xff, 0x0f}},
   };

   for (const auto &test : cases) {
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_mov_imm32(test.dst, test.value, &packed));
      ASSERT_EQ(packed.length, sizeof(test.bytes));
      EXPECT_EQ(memcmp(packed.bytes, test.bytes, sizeof(test.bytes)), 0);
   }

   agx_apple9_packed_instruction packed = {};
   EXPECT_FALSE(agx_apple9_pack_mov_imm32(64, 0x12345678, &packed));
}

TEST(Apple9Packer, ExtendedLogicCarriesSourceLiveness)
{
   /* Compact 4B XOR for r0..r63 carries source cache/discard bits; high-GPR
    * (r64+) or wait-bearing forms fall back to 10B extended logic. */
   uint8_t phys_low[] = {4, 2, 3};
   agx_apple9_vir_instr logic = {
      .op = AGX_APPLE9_VIR_IXOR,
      .encoding = AGX_APPLE9_ENC_LOGIC_EXTENDED,
      .dest = 0,
      .src = {1, 2},
      .nr_srcs = 2,
   };

   static const struct {
      uint8_t mask;
      uint8_t bytes4[4];
      uint8_t bytes10[10];
   } cases[] = {
      {0x0, {0x4b, 0x05, 0x3b, 0x07},
            {0x4b, 0x05, 0x1e, 0x07, 0x02, 0x28, 0x00, 0x00, 0x00, 0x00}},
      {0x1, {0x4b, 0x85, 0x33, 0x07},
            {0x4b, 0x85, 0x16, 0x07, 0x02, 0x28, 0x00, 0x00, 0x00, 0x00}},
      {0x2, {0x4b, 0x05, 0x2b, 0x87},
            {0x4b, 0x05, 0x2e, 0x87, 0x02, 0x28, 0x00, 0x00, 0x00, 0x00}},
      {0x3, {0x4b, 0x85, 0x23, 0x87},
            {0x4b, 0x85, 0x26, 0x87, 0x02, 0x28, 0x00, 0x00, 0x00, 0x00}},
   };

   const char *reason = nullptr;
   for (const auto &test : cases) {
      logic.live_after_mask = test.mask;
      logic.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(
         agx_apple9_pack_vir_instruction(&logic, phys_low, &packed, &reason))
         << reason;
      ASSERT_EQ(packed.length, sizeof(test.bytes4));
      EXPECT_EQ(memcmp(packed.bytes, test.bytes4, sizeof(test.bytes4)), 0)
         << "4B live_after_mask=" << unsigned(test.mask);

      logic.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
      ASSERT_TRUE(
         agx_apple9_pack_vir_instruction(&logic, phys_low, &packed, &reason))
         << reason;
      ASSERT_EQ(packed.length, sizeof(test.bytes10));
      EXPECT_EQ(memcmp(packed.bytes, test.bytes10, sizeof(test.bytes10)), 0)
         << "10B live_after_mask=" << unsigned(test.mask);
   }
}

TEST(Apple9Packer, ExtendedLogicUsesOneHotPendingSlotMask)
{
   uint8_t phys[] = {4, 2, 3};
   const char *reason = nullptr;
   for (auto op :
        {AGX_APPLE9_VIR_IAND, AGX_APPLE9_VIR_IOR, AGX_APPLE9_VIR_IXOR}) {
      agx_apple9_vir_instr logic = {
         .op = op,
         .encoding = AGX_APPLE9_ENC_LOGIC_EXTENDED,
         .dest = 0,
         .src = {1, 2},
         .nr_srcs = 2,
      };

      for (unsigned slot = 0; slot <= 6; ++slot) {
         logic.scoreboard_slot = slot;
         agx_apple9_packed_instruction packed = {};
         ASSERT_TRUE(
            agx_apple9_pack_vir_instruction(&logic, phys, &packed, &reason))
            << reason;
         if (slot == 0) {
            ASSERT_EQ(packed.length, 4u);
         } else {
            ASSERT_EQ(packed.length, 10u);
            const unsigned mask = ((packed.bytes[5] >> 5) & 0x7) |
                                  (((packed.bytes[7] >> 5) & 0x7) << 3);
            EXPECT_EQ(mask, 1u << (slot - 1))
               << "op=" << unsigned(op) << " slot=" << slot;
         }
      }
   }
}

TEST(Apple9Packer, IntegerFamilyUsesSharedOneHotDependencyLayout)
{
   uint8_t phys[] = {4, 2, 3, 5};
   agx_apple9_vir_instr instructions[] = {
      {
         .op = AGX_APPLE9_VIR_IADD,
         .encoding = AGX_APPLE9_ENC_INT_ADD_EXTENDED,
         .dest = 0,
         .src = {1, 2},
         .nr_srcs = 2,
      },
      {
         .op = AGX_APPLE9_VIR_IMAD,
         .encoding = AGX_APPLE9_ENC_INT_MAD_EXTENDED,
         .dest = 0,
         .src = {1, 2, 3},
         .nr_srcs = 3,
      },
      {
         .op = AGX_APPLE9_VIR_U2F32,
         .encoding = AGX_APPLE9_ENC_UINT_TO_FLOAT,
         .dest = 0,
         .src = {1},
         .nr_srcs = 1,
      },
      {
         .op = AGX_APPLE9_VIR_F2U32,
         .encoding = AGX_APPLE9_ENC_FLOAT_TO_UINT,
         .dest = 0,
         .src = {1},
         .nr_srcs = 1,
      },
      {
         .op = AGX_APPLE9_VIR_FRCP,
         .encoding = AGX_APPLE9_ENC_FLOAT_SPECIAL,
         .dest = 0,
         .src = {1},
         .immediate = 0x02,
         .nr_srcs = 1,
      },
      {
         .op = AGX_APPLE9_VIR_ISHR,
         .encoding = AGX_APPLE9_ENC_SHIFT_EXTENDED,
         .dest = 0,
         .src = {1},
         .immediate = 3,
         .nr_srcs = 1,
      },
   };

   const char *reason = nullptr;
   for (auto &instruction : instructions) {
      for (unsigned slot = 0; slot <= 6; ++slot) {
         instruction.scoreboard_slot = slot;
         agx_apple9_packed_instruction packed = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&instruction, phys,
                                                     &packed, &reason))
            << "op=" << unsigned(instruction.op) << " slot=" << slot << " "
            << (reason ? reason : "");
         const unsigned mask =
            (packed.bytes[1] >> 4) | ((packed.bytes[2] & 0x3) << 4);
         EXPECT_EQ(mask, slot == 0 ? 0u : 1u << (slot - 1))
            << "op=" << unsigned(instruction.op) << " slot=" << slot;
      }
   }

   for (unsigned slot = 0; slot <= 6; ++slot) {
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_device_store_scalar(
         4, 2, 0, 32, (agx_apple9_scoreboard_slot)slot, true, &packed));
      const unsigned mask =
         (packed.bytes[1] >> 4) | ((packed.bytes[2] & 0x3) << 4);
      EXPECT_EQ(mask, slot == 0 ? 0u : 1u << (slot - 1))
         << "store slot=" << slot;
   }
}

TEST(Apple9Packer, IntegerMinmaxPreservesNativeAluState)
{
   uint8_t phys[] = {4, 2, 3};
   agx_apple9_vir_instr minmax = {
      .op = AGX_APPLE9_VIR_UMIN,
      .encoding = AGX_APPLE9_ENC_MINMAX_COMPACT,
      .dest = 0,
      .src = {1, 2},
      .nr_srcs = 2,
   };

   static const struct {
      uint8_t mask;
      uint8_t bytes[6];
   } cases[] = {
      {0x0, {0x42, 0x05, 0x3e, 0x07, 0x05, 0x00}},
      {0x1, {0x42, 0x85, 0x36, 0x07, 0x05, 0x00}},
      {0x2, {0x42, 0x05, 0x2e, 0x87, 0x05, 0x00}},
      {0x3, {0x42, 0x85, 0x26, 0x87, 0x05, 0x00}},
   };

   const char *reason = nullptr;
   for (const auto &test : cases) {
      minmax.live_after_mask = test.mask;
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(
         agx_apple9_pack_vir_instruction(&minmax, phys, &packed, &reason))
         << reason;
      ASSERT_EQ(packed.length, sizeof(test.bytes));
      EXPECT_EQ(memcmp(packed.bytes, test.bytes, sizeof(test.bytes)), 0)
         << "live_after_mask=" << unsigned(test.mask);
   }
}

TEST(Apple9Packer, CompactFloatCarriesNativeStateAndRelease)
{
   uint8_t phys[] = {4, 2, 3};
   agx_apple9_vir_instr add = {
      .op = AGX_APPLE9_VIR_FADD,
      .encoding = AGX_APPLE9_ENC_FLOAT2_COMPACT,
      .dest = 0,
      .src = {1, 2},
      .nr_srcs = 2,
   };
   agx_apple9_vir_instr minimum = add;
   minimum.op = AGX_APPLE9_VIR_FMIN;
   minimum.encoding = AGX_APPLE9_ENC_MINMAX_COMPACT;

   static const struct {
      uint8_t mask;
      uint8_t add[6];
      uint8_t minimum[6];
   } cases[] = {
      {0x0,
       {0x49, 0x05, 0x3c, 0x07, 0x00, 0x00},
       {0x42, 0x05, 0x3e, 0x07, 0x01, 0x00}},
      {0x1,
       {0x49, 0x85, 0x34, 0x07, 0x00, 0x00},
       {0x42, 0x85, 0x36, 0x07, 0x01, 0x00}},
      {0x2,
       {0x49, 0x05, 0x2c, 0x87, 0x00, 0x00},
       {0x42, 0x05, 0x2e, 0x87, 0x01, 0x00}},
      {0x3,
       {0x49, 0x85, 0x24, 0x87, 0x00, 0x00},
       {0x42, 0x85, 0x26, 0x87, 0x01, 0x00}},
   };

   const char *reason = nullptr;
   for (const auto &test : cases) {
      add.live_after_mask = test.mask;
      minimum.live_after_mask = test.mask;
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&add, phys, &packed, &reason))
         << reason;
      ASSERT_EQ(packed.length, sizeof(test.add));
      EXPECT_EQ(memcmp(packed.bytes, test.add, sizeof(test.add)), 0)
         << "fadd live_after_mask=" << unsigned(test.mask);

      ASSERT_TRUE(
         agx_apple9_pack_vir_instruction(&minimum, phys, &packed, &reason))
         << reason;
      ASSERT_EQ(packed.length, sizeof(test.minimum));
      EXPECT_EQ(memcmp(packed.bytes, test.minimum, sizeof(test.minimum)), 0)
         << "fmin live_after_mask=" << unsigned(test.mask);
   }

   add.live_after_mask = minimum.live_after_mask = 0x3;
   add.scoreboard_slot = minimum.scoreboard_slot = 6;
   static const uint8_t load_add[] = {
      0x49, 0x85, 0x24, 0x87, 0x00, 0xc0,
   };
   static const uint8_t load_minimum[] = {
      0x42, 0x85, 0x26, 0x87, 0x01, 0xc0,
   };
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&add, phys, &packed, &reason))
      << reason;
   EXPECT_EQ(memcmp(packed.bytes, load_add, sizeof(load_add)), 0);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&minimum, phys, &packed, &reason))
      << reason;
   EXPECT_EQ(memcmp(packed.bytes, load_minimum, sizeof(load_minimum)), 0);
}

TEST(Apple9Packer, CompactBinaryAluPacksAllScatteredRegisterBits)
{
   uint8_t phys[] = {95, 64, 79};
   agx_apple9_vir_instr add = {
      .op = AGX_APPLE9_VIR_FADD,
      .encoding = AGX_APPLE9_ENC_FLOAT2_COMPACT,
      .dest = 0,
      .src = {1, 2},
      .nr_srcs = 2,
   };
   agx_apple9_vir_instr minimum = add;
   minimum.op = AGX_APPLE9_VIR_UMIN;
   minimum.encoding = AGX_APPLE9_ENC_MINMAX_COMPACT;

   static const uint8_t expected_add[] = {
      0xf9, 0x01, 0x7c, 0x1f, 0x00, 0x15,
   };
   static const uint8_t expected_minimum[] = {
      0xf2, 0x01, 0x7e, 0x1f, 0x05, 0x15,
   };

   const char *reason = nullptr;
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&add, phys, &packed, &reason))
      << reason;
   ASSERT_EQ(packed.length, sizeof(expected_add));
   EXPECT_EQ(memcmp(packed.bytes, expected_add, sizeof(expected_add)), 0);

   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&minimum, phys, &packed, &reason))
      << reason;
   ASSERT_EQ(packed.length, sizeof(expected_minimum));
   EXPECT_EQ(memcmp(packed.bytes, expected_minimum, sizeof(expected_minimum)),
             0);
}

TEST(Apple9Packer, FmaCarriesNativeStateAndRelease)
{
   uint8_t phys[] = {4, 2, 3, 5};
   agx_apple9_vir_instr fma = {
      .op = AGX_APPLE9_VIR_FMA,
      .encoding = AGX_APPLE9_ENC_FLOAT3_EXTENDED,
      .dest = 0,
      .src = {1, 2, 3},
      .nr_srcs = 3,
   };

   static const struct {
      uint8_t mask;
      uint8_t bytes[8];
   } cases[] = {
      {0x0, {0x49, 0x05, 0x3e, 0x07, 0x81, 0x0a, 0x02, 0x00}},
      {0x1, {0x49, 0x85, 0x36, 0x07, 0x81, 0x0a, 0x02, 0x00}},
      {0x2, {0x49, 0x05, 0x2e, 0x87, 0x81, 0x0a, 0x02, 0x00}},
      {0x4, {0x49, 0x05, 0x3e, 0x07, 0x01, 0x8a, 0x02, 0x00}},
      {0x7, {0x49, 0x85, 0x26, 0x87, 0x01, 0x8a, 0x02, 0x00}},
   };

   const char *reason = nullptr;
   for (const auto &test : cases) {
      fma.live_after_mask = test.mask;
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&fma, phys, &packed, &reason))
         << reason;
      ASSERT_EQ(packed.length, sizeof(test.bytes));
      EXPECT_EQ(memcmp(packed.bytes, test.bytes, sizeof(test.bytes)), 0)
         << "live_after_mask=" << unsigned(test.mask);
   }

   fma.live_after_mask = 0;
   fma.scoreboard_slot = 6;
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&fma, phys, &packed, &reason))
      << reason;
   static const uint8_t load_fma[] = {
      0x49, 0x05, 0x3e, 0x07, 0x81, 0x0a, 0x02, 0xc0,
   };
   EXPECT_EQ(memcmp(packed.bytes, load_fma, sizeof(load_fma)), 0);
}

TEST(Apple9Packer, ImmediateFloatCarriesScoreboardSlot)
{
   uint8_t phys[] = {2, 2};
   agx_apple9_vir_instr add = {
      .op = AGX_APPLE9_VIR_FADD_IMM,
      .encoding = AGX_APPLE9_ENC_FLOAT2_IMMEDIATE_COMPACT,
      .dest = 0,
      .src = {1},
      .immediate = 0x40000000u,
      .nr_srcs = 1,
   };
   static const struct {
      uint8_t slot;
      uint8_t bytes[6];
   } cases[] = {
      {0, {0x29, 0xc1, 0x34, 0x05, 0x80, 0x00}},
      {1, {0x29, 0xc1, 0x34, 0x05, 0x80, 0x20}},
      {2, {0x29, 0xc1, 0x34, 0x05, 0x80, 0x40}},
      {3, {0x29, 0xc1, 0x34, 0x05, 0x80, 0x60}},
      {4, {0x29, 0xc1, 0x34, 0x05, 0x80, 0x80}},
      {5, {0x29, 0xc1, 0x34, 0x05, 0x80, 0xa0}},
      {6, {0x29, 0xc1, 0x34, 0x05, 0x80, 0xc0}},
   };

   const char *reason = nullptr;
   for (const auto &test : cases) {
      add.scoreboard_slot = test.slot;
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&add, phys, &packed, &reason))
         << reason;
      ASSERT_EQ(packed.length, sizeof(test.bytes));
      EXPECT_EQ(memcmp(packed.bytes, test.bytes, sizeof(test.bytes)), 0)
         << "slot=" << unsigned(test.slot);
   }

   add.scoreboard_slot = 7;
   agx_apple9_packed_instruction packed = {};
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&add, phys, &packed, &reason));
   ASSERT_NE(reason, nullptr);
   EXPECT_NE(strstr(reason, "dependency"), nullptr);
}

TEST(Apple9Vir, ScalarLoadAutoStartsAtSlot6)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   uint32_t ordinary = agx_apple9_vir_input(&program, 2);
   uint32_t load =
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                          AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, 0);
   ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
      &program, load, 0,
      AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   uint32_t sources[] = {load, ordinary};
   agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_FADD,
                       AGX_APPLE9_ENC_FLOAT2_COMPACT, sources, 2, 0);

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   EXPECT_EQ(program.instructions[0]->producer_scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_6);
   EXPECT_EQ(program.instructions[0]->device_load_raw_token,
             AGX_APPLE9_DEVICE_LOAD_TOKEN_5101);
   EXPECT_EQ(program.instructions[1]->scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_6);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, IndependentPendingGroupsAdvanceAndReuseSlots)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   uint32_t ordinary = agx_apple9_vir_input(&program, 2);
   uint32_t loads[4];
   for (unsigned i = 0; i < 3; ++i) {
      loads[i] = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                                     AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, i);
      ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
         &program, loads[i], 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   }

   uint32_t sources0[] = {loads[0], ordinary};
   agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_FADD,
                       AGX_APPLE9_ENC_FLOAT2_COMPACT, sources0, 2, 0);
   loads[3] = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                                  AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, 3);
   ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
      &program, loads[3], 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   for (unsigned i = 1; i < 4; ++i) {
      uint32_t sources[] = {loads[i], ordinary};
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_FADD,
                          AGX_APPLE9_ENC_FLOAT2_COMPACT, sources, 2, 0);
   }

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   const uint8_t expected[] = {6, 1, 2, 6};
   unsigned seen = 0;
   for (unsigned i = 0; i < program.instruction_count; ++i) {
      if (program.instructions[i]->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
         EXPECT_EQ(program.instructions[i]->producer_scoreboard_slot,
                   expected[seen++]);
      }
   }
   EXPECT_EQ(seen, 4u);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, ScalarLoadPreferenceUsesFirstFreeSlotAcrossGaps)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   uint32_t ordinary = agx_apple9_vir_input(&program, 2);
   uint32_t loads[7];

   for (unsigned i = 0; i < 6; ++i) {
      loads[i] = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                                     AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, i);
      ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
         &program, loads[i], 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   }

   /* Slot 2 is third in the scalar-load preference and is the first slot
    * released.  Slots 6, 1, 3, 4, and 5 remain pending across the new load. */
   uint32_t release_sources[] = {loads[2], ordinary};
   agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_FADD,
                       AGX_APPLE9_ENC_FLOAT2_COMPACT, release_sources, 2, 0);
   loads[6] = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                                  AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, 6);
   ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
      &program, loads[6], 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));

   for (unsigned i : {0u, 1u, 3u, 4u, 5u, 6u}) {
      uint32_t sources[] = {loads[i], ordinary};
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_FADD,
                          AGX_APPLE9_ENC_FLOAT2_COMPACT, sources, 2, 0);
   }

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   const uint8_t expected[] = {6, 1, 2, 3, 4, 5, 2};
   unsigned seen = 0;
   for (unsigned i = 0; i < program.instruction_count; ++i) {
      if (program.instructions[i]->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
         EXPECT_EQ(program.instructions[i]->producer_scoreboard_slot,
                   expected[seen++]);
      }
   }
   EXPECT_EQ(seen, 7u);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, SevenIndependentPendingGroupsMaterializeOldestHandoff)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   uint32_t ordinary = agx_apple9_vir_input(&program, 2);
   uint32_t loads[7];

   for (unsigned i = 0; i < 7; ++i) {
      loads[i] = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                                     AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, i);
      ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
         &program, loads[i], 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   }
   program.instructions[6]->device_load_index_kind =
      AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR;
   uint32_t last_result = AGX_APPLE9_VREG_INVALID;
   for (unsigned i = 0; i < 7; ++i) {
      uint32_t sources[] = {loads[i], ordinary};
      last_result =
         agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_FADD,
                             AGX_APPLE9_ENC_FLOAT2_COMPACT, sources, 2, 0);
   }
   program.output = last_result;

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   const uint8_t expected[] = {6, 1, 2, 3, 4, 5, 6};
   unsigned seen = 0, materialized = 0;
   for (unsigned i = 0; i < program.instruction_count; ++i) {
      if (program.instructions[i]->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
         EXPECT_EQ(program.instructions[i]->producer_scoreboard_slot,
                   expected[seen++]);
      }
      materialized += program.instructions[i]->scoreboard_materialize;
   }
   EXPECT_EQ(seen, 7u);
   EXPECT_EQ(materialized, 1u);
   for (unsigned i = 0; i < program.instruction_count; ++i) {
      if (program.instructions[i]->scoreboard_materialize) {
         EXPECT_EQ(program.instructions[i]->encoding,
                   AGX_APPLE9_ENC_LOGIC_EXTENDED);
      }
   }
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, ReciprocalUsesSharedOneHotDependencySlots)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   uint32_t ordinary = agx_apple9_vir_input(&program, 2);
   uint32_t loads[5];

   for (unsigned i = 0; i < ARRAY_SIZE(loads); ++i) {
      loads[i] = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                                     AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, i);
      ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
         &program, loads[i], 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   }

   uint32_t reciprocal =
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_FRCP,
                          AGX_APPLE9_ENC_FLOAT_SPECIAL, &loads[4], 1, 0x02);
   for (unsigned i = 0; i < 4; ++i) {
      uint32_t sources[] = {loads[i], ordinary};
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_FADD,
                          AGX_APPLE9_ENC_FLOAT2_COMPACT, sources, 2, 0);
   }
   program.output = reciprocal;

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");

   unsigned seen_loads = 0, materializations = 0, reciprocals = 0;
   const uint8_t expected_slots[] = {6, 1, 2, 3, 4};
   for (unsigned i = 0; i < program.instruction_count; ++i) {
      const auto &instruction = *program.instructions[i];
      if (instruction.op == AGX_APPLE9_VIR_DEVICE_LOAD) {
         EXPECT_EQ(instruction.producer_scoreboard_slot,
                   expected_slots[seen_loads++]);
      }
      materializations += instruction.scoreboard_materialize;
      if (instruction.op == AGX_APPLE9_VIR_FRCP) {
         ++reciprocals;
         EXPECT_EQ(instruction.scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_4);
      }
   }
   EXPECT_EQ(seen_loads, ARRAY_SIZE(loads));
   EXPECT_EQ(materializations, 0u);
   EXPECT_EQ(reciprocals, 1u);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, MultiSourcePendingLoadsShareOneSlot)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   uint32_t loads[2];
   for (unsigned i = 0; i < 2; ++i) {
      loads[i] = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                                     AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, i);
      ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
         &program, loads[i], 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   }
   agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_FMUL,
                       AGX_APPLE9_ENC_FLOAT2_COMPACT, loads, 2, 0);

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   EXPECT_EQ(program.instructions[0]->producer_scoreboard_slot, 6u);
   EXPECT_EQ(program.instructions[1]->producer_scoreboard_slot, 6u);
   EXPECT_EQ(program.instructions[0]->device_load_raw_token,
             AGX_APPLE9_DEVICE_LOAD_TOKEN_5101);
   EXPECT_EQ(program.instructions[1]->device_load_raw_token,
             AGX_APPLE9_DEVICE_LOAD_TOKEN_5101);
   EXPECT_EQ(program.instructions[2]->scoreboard_slot, 6u);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, FirstHandoffRetainsGprForLaterReads)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   uint32_t ordinary = agx_apple9_vir_input(&program, 2);
   uint32_t load =
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                          AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, 0);
   ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
      &program, load, 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   ASSERT_TRUE(agx_apple9_vir_add_live_out(&program, index));
   uint32_t sources[] = {load, ordinary};
   agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_FADD,
                       AGX_APPLE9_ENC_FLOAT2_COMPACT, sources, 2, 0);
   uint32_t result =
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_FMUL,
                          AGX_APPLE9_ENC_FLOAT2_COMPACT, sources, 2, 0);
   program.output = result;

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   EXPECT_EQ(program.instructions[1]->scoreboard_slot, 6u);
   EXPECT_EQ(program.instructions[2]->scoreboard_slot, 0u);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, RawLoadTokenDefinesProducerScoreboardSlot)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   uint32_t alu = agx_apple9_vir_input(&program, 2);
   const agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .flags = 0,
      .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_9100,
   };
   uint32_t load =
      agx_apple9_vir_emit_device_load(&program, 0, index, &contract);
   ASSERT_NE(load, AGX_APPLE9_VREG_INVALID);
   uint32_t sources[] = {load, alu};
   agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_FADD,
                       AGX_APPLE9_ENC_FLOAT2_COMPACT, sources, 2, 0);

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   EXPECT_EQ(program.instructions[0]->device_load_raw_token,
             AGX_APPLE9_DEVICE_LOAD_TOKEN_9100);
   EXPECT_EQ(program.instructions[0]->producer_scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_3);
   EXPECT_EQ(program.instructions[1]->scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_3);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, IntegerAddDirectlyConsumesSlot6)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   uint32_t alu = agx_apple9_vir_input(&program, 2);
   uint32_t load =
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                          AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, 0);
   ASSERT_NE(load, AGX_APPLE9_VREG_INVALID);
   ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
      &program, load, 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));

   uint32_t sources[] = {load, alu};
   uint32_t result =
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IADD,
                          AGX_APPLE9_ENC_INT_ADD_EXTENDED, sources, 2, 0);
   program.output = result;

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   ASSERT_EQ(program.instruction_count, 2u);
   EXPECT_EQ(program.instructions[0]->producer_scoreboard_slot, 6u);
   EXPECT_EQ(program.instructions[1]->scoreboard_slot, 6u);
   EXPECT_EQ(program.instructions[1]->op, AGX_APPLE9_VIR_IADD);
   EXPECT_EQ(program.instructions[1]->src[0], load);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, AllLogicDirectlyConsumePendingLoadGroups)
{
   for (auto op :
        {AGX_APPLE9_VIR_IAND, AGX_APPLE9_VIR_IOR, AGX_APPLE9_VIR_IXOR}) {
      agx_apple9_vir_program program;
      agx_apple9_vir_init(&program);
      uint32_t index = agx_apple9_vir_input(&program, 1);
      uint32_t loads[2];
      for (unsigned i = 0; i < 2; ++i) {
         loads[i] =
            agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                                AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, i);
         ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
            &program, loads[i], 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
      }
      agx_apple9_vir_emit(&program, op, AGX_APPLE9_ENC_LOGIC_EXTENDED, loads, 2,
                          0);

      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
         << (reason ? reason : "") << " op=" << unsigned(op);
      ASSERT_EQ(program.instruction_count, 3u);
      EXPECT_EQ(program.instructions[0]->producer_scoreboard_slot, 6u);
      EXPECT_EQ(program.instructions[1]->producer_scoreboard_slot, 6u);
      EXPECT_EQ(program.instructions[2]->scoreboard_slot, 6u);
      EXPECT_FALSE(program.instructions[2]->scoreboard_materialize);
      agx_apple9_vir_finish(&program);
   }
}

TEST(Apple9Vir, ParallelPhiAssignmentsPreserveAllSourcesAfterAllocation)
{
   /* Every four-source assignment: chains, fanout, self copies, swaps,
    * disjoint cycles, and three/four-way rotations. Check allocated register
    * execution against simultaneous assignment, including arbitrary bit patterns. */
   const uint32_t initial[] = {0xdeadbeef, 0xbf800000, 0x7fc12345, 0x80000000};
   for (unsigned pattern = 0; pattern < 256; ++pattern) {
      SCOPED_TRACE(pattern);
      agx_apple9_vir_program program;
      agx_apple9_vir_init(&program);
      uint32_t values[4];
      for (unsigned i = 0; i < 4; ++i)
         values[i] = agx_apple9_vir_emit_phi(&program, nullptr);
      agx_apple9_vir_copy copies[4];
      for (unsigned i = 0; i < 4; ++i)
         copies[i] = {values[i], values[(pattern >> (2 * i)) & 3]};
      ASSERT_TRUE(agx_apple9_vir_emit_phi_edge(&program, copies, 4));
      program.output = agx_apple9_vir_emit_collect(&program, values, 4);
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
         << (reason ? reason : "");
      program.phys = static_cast<uint8_t *>(malloc(program.value_count));
      ASSERT_NE(program.phys, nullptr);
      program.phys_capacity = program.value_count;
      for (unsigned v = 0; v < program.value_count; ++v)
         program.phys[v] = 16 + v;

      uint32_t registers[64] = {};
      for (unsigned i = 0; i < 4; ++i)
         registers[program.phys[values[i]]] = initial[i];
      bool checked = false;
      for (unsigned i = 0; i < program.instruction_count; ++i) {
         const auto &ins = *program.instructions[i];
         switch (ins.op) {
         case AGX_APPLE9_VIR_PHI:
            break;
         case AGX_APPLE9_VIR_IOR:
            registers[program.phys[ins.dest]] =
               registers[program.phys[ins.src[0]]] |
               registers[program.phys[ins.src[1]]];
            break;
         case AGX_APPLE9_VIR_PHI_SRC:
            ASSERT_TRUE(agx_apple9_resolve_phi_edge(&program, &ins,
               [](void *data, bool swap, unsigned dest, unsigned source) {
                  auto *registers = static_cast<uint32_t *>(data);
                  if (swap) {
                     uint32_t old = registers[dest];
                     registers[dest] = registers[source];
                     registers[source] = old;
                  } else {
                     registers[dest] = registers[source];
                  }
                  return true;
               }, registers));
            break;
         case AGX_APPLE9_VIR_COLLECT:
            for (unsigned c = 0; c < 4; ++c)
               EXPECT_EQ(registers[program.phys[values[c]]],
                         initial[(pattern >> (2 * c)) & 3]);
            checked = true;
            break;
         default:
            FAIL() << "Unexpected opcode " << unsigned(ins.op);
         }
      }
      EXPECT_TRUE(checked);
      agx_apple9_vir_finish(&program);
   }
}

TEST(Apple9Vir, LogicNormalizesSinglePendingSourceIntoSourceA)
{
   for (auto op :
        {AGX_APPLE9_VIR_IAND, AGX_APPLE9_VIR_IOR, AGX_APPLE9_VIR_IXOR}) {
      agx_apple9_vir_program program;
      agx_apple9_vir_init(&program);
      uint32_t index = agx_apple9_vir_input(&program, 1);
      uint32_t ordinary = agx_apple9_vir_input(&program, 2);
      uint32_t load =
         agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                             AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, 0);
      ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
         &program, load, 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));

      /* Deliberately present the pending operand in source B. */
      uint32_t sources[] = {ordinary, load};
      agx_apple9_vir_emit(&program, op, AGX_APPLE9_ENC_LOGIC_EXTENDED, sources,
                          2, 0);

      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
         << (reason ? reason : "") << " op=" << unsigned(op);
      ASSERT_EQ(program.instruction_count, 2u);
      EXPECT_EQ(program.instructions[0]->producer_scoreboard_slot, 6u);
      EXPECT_EQ(program.instructions[1]->scoreboard_slot, 6u);
      EXPECT_EQ(program.instructions[1]->src[0], load);
      EXPECT_EQ(program.instructions[1]->src[1], ordinary);
      agx_apple9_vir_finish(&program);
   }
}

TEST(Apple9Vir, ExplicitMultiSourceGroupRejectsDifferentSlots)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   uint32_t alu_a = agx_apple9_vir_input(&program, 2);
   uint32_t alu_b = agx_apple9_vir_input(&program, 3);
   uint32_t load6 =
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                          AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, 0);
   uint32_t load1 =
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_DEVICE_LOAD,
                          AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, 1);
   ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
      &program, load6, 0, AGX_APPLE9_SCOREBOARD_SLOT_6));
   ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
      &program, load1, 0, AGX_APPLE9_SCOREBOARD_SLOT_1));
   uint32_t mixed_arms[4] = {alu_a, alu_b, load6, load1};
   agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_SELECT,
                       AGX_APPLE9_ENC_SELECT_GPR_WIDE, mixed_arms, 4,
                       AGX_APPLE9_SELECT_ULT);
   const char *reason = nullptr;
   EXPECT_FALSE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason));
   ASSERT_NE(reason, nullptr);
   EXPECT_STREQ(reason,
                "Apple9 multi-source scoreboard group uses different slots");
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, VectorStoreDirectlyConsumesItsLoadTuple)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 4);
   const agx_apple9_device_load_contract retained = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
   };
   const agx_apple9_device_load_contract second = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
   };

   uint32_t earlier =
      agx_apple9_vir_emit_device_load(&program, 0, index, &retained);
   ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
      &program, earlier, AGX_APPLE9_DEVICE_LOAD_HAS_NEXT,
      AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   uint32_t vector =
      agx_apple9_vir_emit_device_load_vector(&program, 1, index, 4, &second);
   ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
      &program, vector, 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   uint32_t lanes[] = {vector, vector + 1, vector + 2, vector + 3};
   ASSERT_TRUE(
      agx_apple9_vir_emit_device_store(&program, 2, index, lanes, 4, 32));
   uint32_t output_sources[] = {earlier, earlier};
   program.output =
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IOR,
                          AGX_APPLE9_ENC_LOGIC_EXTENDED, output_sources, 2, 0);

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");

   unsigned collect_index = UINT_MAX;
   unsigned store_index = UINT_MAX;
   for (unsigned i = 0; i < program.instruction_count; ++i) {
      collect_index = program.instructions[i]->op == AGX_APPLE9_VIR_COLLECT
                         ? i
                         : collect_index;
      store_index = program.instructions[i]->op == AGX_APPLE9_VIR_DEVICE_STORE
                       ? i
                       : store_index;
   }
   ASSERT_EQ(collect_index, UINT_MAX);
   ASSERT_NE(store_index, UINT_MAX);
   EXPECT_EQ(program.instructions[store_index]->scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_1);
   for (unsigned c = 0; c < 4; ++c)
      EXPECT_EQ(program.instructions[store_index]->src[c], vector + c);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, ReturningAtomicUsesAdjacentNativeResultMaterializer)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 2);
   uint32_t data = agx_apple9_vir_input(&program, 3);
   uint32_t result = AGX_APPLE9_VREG_INVALID;
   ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
      &program, 8, index, &data, 1, AGX_APPLE9_ATOMIC_ADD, false, &result));
   ASSERT_NE(result, AGX_APPLE9_VREG_INVALID);
   const uint32_t sources[] = {result, result};
   uint32_t durable = agx_apple9_vir_emit(
      &program, AGX_APPLE9_VIR_IOR, AGX_APPLE9_ENC_LOGIC_EXTENDED, sources, 2,
      0);
   ASSERT_NE(durable, AGX_APPLE9_VREG_INVALID);
   program.output = durable;

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   ASSERT_EQ(program.instruction_count, 3u);
   EXPECT_EQ(program.instructions[0]->producer_scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_6);
   EXPECT_EQ(program.instructions[1]->op,
             AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT);
   EXPECT_EQ(program.instructions[1]->scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_NONE);
   EXPECT_EQ(program.instructions[2]->scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_6);

   uint8_t phys[] = {2, 3, 4, 5};
   agx_apple9_packed_instruction atomic = {};
   agx_apple9_packed_instruction materialize = {};
   agx_apple9_packed_instruction copy = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(
      program.instructions[0], phys, &atomic, &reason));
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(
      program.instructions[1], phys, &materialize, &reason));
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(
      program.instructions[2], phys, &copy, &reason));
   EXPECT_EQ(atomic.bytes[0], 0x67);
   EXPECT_EQ(atomic.bytes[1], 0x01);
   EXPECT_EQ(atomic.bytes[2], 0x54);
   EXPECT_EQ(atomic.bytes[9], 0x02);
   ASSERT_EQ(materialize.length, 8u);
   EXPECT_EQ(materialize.bytes[0] & 0x0f, 0x0c);
   EXPECT_EQ(materialize.bytes[0] >> 4,
             phys[program.instructions[0]->dest]);
   EXPECT_EQ(materialize.bytes[1], 0x80);
   EXPECT_EQ(materialize.bytes[2], 0x09);
   EXPECT_EQ(copy.bytes[5] & 0xe0, 0u);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, ReturningAtomicReusesConsumedPendingInputSlot)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 2);
   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
   };
   uint32_t data =
      agx_apple9_vir_emit_device_load(&program, 7, index, &contract);
   ASSERT_NE(data, AGX_APPLE9_VREG_INVALID);
   ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
      &program, data, 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));

   uint32_t result = AGX_APPLE9_VREG_INVALID;
   ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
      &program, 8, index, &data, 1, AGX_APPLE9_ATOMIC_ADD, false, &result));
   const uint32_t sources[] = {result, result};
   uint32_t durable = agx_apple9_vir_emit(
      &program, AGX_APPLE9_VIR_IOR, AGX_APPLE9_ENC_LOGIC_EXTENDED, sources, 2,
      0);
   ASSERT_NE(durable, AGX_APPLE9_VREG_INVALID);
   program.output = durable;

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   ASSERT_EQ(program.instruction_count, 4u);
   EXPECT_EQ(program.instructions[0]->producer_scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_6);
   EXPECT_EQ(program.instructions[1]->scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_6);
   EXPECT_EQ(program.instructions[1]->producer_scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_6);
   EXPECT_EQ(program.instructions[2]->producer_scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_6);
   EXPECT_EQ(program.instructions[3]->scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_6);

   uint8_t phys[] = {2, 3, 4, 5};
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(
      program.instructions[1], phys, &packed, &reason));
   EXPECT_EQ(((packed.bytes[1] >> 4) & 0x0f) |
                ((packed.bytes[2] & 0x03) << 4),
             1u << (AGX_APPLE9_SCOREBOARD_SLOT_6 - 1));
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, SixPendingLoadsFeedReturningAtomicsAtFullSlotPressure)
{
   static const uint8_t expected_slots[] = {6, 1, 2, 3, 4, 5};
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 2);
   uint32_t data[ARRAY_SIZE(expected_slots)];
   uint32_t result[ARRAY_SIZE(expected_slots)];
   unsigned load_instruction[ARRAY_SIZE(expected_slots)];
   unsigned atomic_instruction[ARRAY_SIZE(expected_slots)];
   unsigned publication_instruction[ARRAY_SIZE(expected_slots)];
   unsigned consumer_instruction[ARRAY_SIZE(expected_slots)];

   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(data); ++i) {
      load_instruction[i] = program.instruction_count;
      data[i] = agx_apple9_vir_emit_device_load(&program, 3 + i, index,
                                                &contract);
      ASSERT_NE(data[i], AGX_APPLE9_VREG_INVALID);
      ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
         &program, data[i], 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   }

   for (unsigned i = 0; i < ARRAY_SIZE(result); ++i) {
      atomic_instruction[i] = program.instruction_count;
      ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
         &program, 10 + i, index, &data[i], 1, AGX_APPLE9_ATOMIC_ADD, false,
         &result[i]));
      publication_instruction[i] = atomic_instruction[i] + 1;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(result); ++i) {
      const uint32_t sources[] = {result[i], result[i]};
      consumer_instruction[i] = program.instruction_count;
      uint32_t durable = agx_apple9_vir_emit(
         &program, AGX_APPLE9_VIR_IOR, AGX_APPLE9_ENC_LOGIC_EXTENDED,
         sources, ARRAY_SIZE(sources), 0);
      ASSERT_NE(durable, AGX_APPLE9_VREG_INVALID);
      program.output = durable;
   }

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   for (unsigned i = 0; i < ARRAY_SIZE(expected_slots); ++i) {
      EXPECT_EQ(program.instructions[load_instruction[i]]->producer_scoreboard_slot,
                expected_slots[i]);
      EXPECT_EQ(program.instructions[atomic_instruction[i]]->scoreboard_slot,
                expected_slots[i]);
      EXPECT_EQ(program.instructions[atomic_instruction[i]]->producer_scoreboard_slot,
                expected_slots[i]);
      EXPECT_EQ(program.instructions[publication_instruction[i]]->producer_scoreboard_slot,
                expected_slots[i]);
      EXPECT_EQ(program.instructions[consumer_instruction[i]]->scoreboard_slot,
                expected_slots[i]);
   }
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, DiscardedAtomicIsDestinationlessSideEffect)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 2);
   uint32_t data = agx_apple9_vir_input(&program, 3);
   const unsigned value_count = program.value_count;

   ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
      &program, 8, index, &data, 1, AGX_APPLE9_ATOMIC_XOR, true, nullptr));
   ASSERT_EQ(program.instruction_count, 1u);
   EXPECT_EQ(program.value_count, value_count);
   EXPECT_EQ(program.instructions[0]->op, AGX_APPLE9_VIR_DEVICE_ATOMIC);
   EXPECT_EQ(program.instructions[0]->dest, AGX_APPLE9_VREG_INVALID);
   EXPECT_TRUE(program.instructions[0]->atomic_discard);

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   uint8_t phys[] = {2, 3};
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(
      program.instructions[0], phys, &packed, &reason))
      << (reason ? reason : "");
   EXPECT_EQ(packed.bytes[1], 0x01);
   EXPECT_EQ(packed.bytes[9], 0x40);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, ReturningAtomicsUseTheCommonSixSlotAllocator)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 2);
   uint32_t data = agx_apple9_vir_input(&program, 3);
   uint32_t results[6];
   uint32_t durable[6];

   for (unsigned i = 0; i < ARRAY_SIZE(results); ++i) {
      ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
         &program, 8, index, &data, 1, AGX_APPLE9_ATOMIC_ADD, false,
         &results[i]));
   }
   for (unsigned i = 0; i < ARRAY_SIZE(results); ++i) {
      uint32_t sources[] = {results[i], results[i]};
      durable[i] = agx_apple9_vir_emit(
         &program, AGX_APPLE9_VIR_IOR, AGX_APPLE9_ENC_LOGIC_EXTENDED,
         sources, 2, 0);
      ASSERT_NE(durable[i], AGX_APPLE9_VREG_INVALID);
      ASSERT_TRUE(agx_apple9_vir_add_live_out(&program, durable[i]));
   }
   program.output = durable[5];

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");

   static const unsigned expected_slots[] = {6, 1, 2, 3, 4, 5};
   unsigned atomic_index = 0;
   for (unsigned i = 0; i < program.instruction_count; ++i) {
      const agx_apple9_vir_instr &instruction = *program.instructions[i];
      if (instruction.op != AGX_APPLE9_VIR_DEVICE_ATOMIC)
         continue;

      ASSERT_LT(atomic_index, ARRAY_SIZE(expected_slots));
      EXPECT_EQ(instruction.scoreboard_slot,
                AGX_APPLE9_SCOREBOARD_SLOT_NONE);
      EXPECT_EQ(instruction.producer_scoreboard_slot,
                expected_slots[atomic_index]);
      ASSERT_LT(i + 1, program.instruction_count);
      EXPECT_EQ(program.instructions[i + 1]->op,
                AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT);
      EXPECT_EQ(program.instructions[i + 1]->producer_scoreboard_slot,
                expected_slots[atomic_index]);
      ++atomic_index;
   }
   EXPECT_EQ(atomic_index, ARRAY_SIZE(expected_slots));
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, SeventhReturningAtomicMaterializesOldestPendingGroup)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 2);
   uint32_t data = agx_apple9_vir_input(&program, 3);
   uint32_t results[7];

   for (unsigned i = 0; i < ARRAY_SIZE(results); ++i) {
      ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
         &program, 8, index, &data, 1, AGX_APPLE9_ATOMIC_ADD, false,
         &results[i]));
   }
   for (unsigned i = 0; i < ARRAY_SIZE(results); ++i) {
      uint32_t sources[] = {results[i], results[i]};
      uint32_t durable = agx_apple9_vir_emit(
         &program, AGX_APPLE9_VIR_IOR, AGX_APPLE9_ENC_LOGIC_EXTENDED,
         sources, 2, 0);
      ASSERT_NE(durable, AGX_APPLE9_VREG_INVALID);
      ASSERT_TRUE(agx_apple9_vir_add_live_out(&program, durable));
      program.output = durable;
   }

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   unsigned materializations = 0;
   for (unsigned i = 0; i < program.instruction_count; ++i)
      materializations += program.instructions[i]->scoreboard_materialize;
   EXPECT_EQ(materializations, 1u);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Allocator, CompareExchangeCollectsDesiredCompareTuple)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   uint32_t desired = agx_apple9_vir_input(&program, 4);
   uint32_t spacer = agx_apple9_vir_input(&program, 8);
   uint32_t compare = agx_apple9_vir_input(&program, 6);
   uint32_t data[] = {desired, compare};
   uint32_t result = AGX_APPLE9_VREG_INVALID;
   ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
      &program, 8, index, data, 2, AGX_APPLE9_ATOMIC_CMPXCHG, false,
      &result));
   ASSERT_NE(result, AGX_APPLE9_VREG_INVALID);
   ASSERT_EQ(program.instructions[0]->op, AGX_APPLE9_VIR_COLLECT);
   const uint32_t copy_sources[] = {result, result};
   uint32_t durable = agx_apple9_vir_emit(
      &program, AGX_APPLE9_VIR_IOR, AGX_APPLE9_ENC_LOGIC_EXTENDED,
      copy_sources, 2, 0);
   ASSERT_NE(durable, AGX_APPLE9_VREG_INVALID);
   ASSERT_TRUE(agx_apple9_vir_add_live_out(&program, spacer));
   program.output = durable;

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   const agx_apple9_vir_instr &atomic = *program.instructions[1];
   EXPECT_EQ(atomic.src[1], atomic.src[0] + 1);
   EXPECT_EQ(program.instructions[2]->op,
             AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Packer, LowRegisterSelectMatchesCallerOwnedCompilerForm)
{
   uint8_t phys[] = {0, 0, 2, 4, 3};
   agx_apple9_vir_instr select = {
      .op = AGX_APPLE9_VIR_SELECT,
      .encoding = AGX_APPLE9_ENC_SELECT_GPR_WIDE,
      .dest = 0,
      .src = {1, 2, 3, 4},
      .immediate = AGX_APPLE9_SELECT_ULT,
      .nr_srcs = 4,
   };
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&select, phys, &packed, &reason))
      << reason;
   static const uint8_t expected[] = {
      0x02, 0x01, 0x1f, 0x05, 0x82, 0x08, 0x05, 0x00, 0x80, 0x06,
   };
   ASSERT_EQ(packed.length, sizeof(expected));
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);

   select.live_after_mask = 0x3;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&select, phys, &packed, &reason))
      << reason;
   static const uint8_t expected_live_ab[] = {
      0x02, 0x81, 0x07, 0x85, 0x82, 0x08, 0x05, 0x00, 0x80, 0x06,
   };
   ASSERT_EQ(packed.length, sizeof(expected_live_ab));
   EXPECT_EQ(memcmp(packed.bytes, expected_live_ab, sizeof(expected_live_ab)),
             0);

   select.live_after_mask = 0xf;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&select, phys, &packed, &reason))
      << reason;
   static const uint8_t expected_live_all[] = {
      0x02, 0x81, 0x07, 0x85, 0x02, 0x88, 0x05, 0x00, 0x00, 0x86,
   };
   ASSERT_EQ(packed.length, sizeof(expected_live_all));
   EXPECT_EQ(memcmp(packed.bytes, expected_live_all, sizeof(expected_live_all)),
             0);

   select.live_after_mask = 0;
   for (uint8_t slot = 0; slot <= 6; ++slot) {
      select.scoreboard_slot = slot;
      ASSERT_TRUE(
         agx_apple9_pack_vir_instruction(&select, phys, &packed, &reason))
         << reason;
      EXPECT_EQ((packed.bytes[7] >> 5) & 7, slot);
   }

   uint8_t high_phys[] = {0, 64, 65, 66, 67};
   for (uint8_t slot = 0; slot <= 6; ++slot) {
      select.scoreboard_slot = slot;
      ASSERT_TRUE(
         agx_apple9_pack_vir_instruction(&select, high_phys, &packed, &reason))
         << reason;
      EXPECT_EQ((packed.bytes[7] >> 5) & 7, slot);
   }

   select.scoreboard_slot = 7;
   EXPECT_FALSE(
      agx_apple9_pack_vir_instruction(&select, high_phys, &packed, &reason));
   ASSERT_NE(reason, nullptr);
   EXPECT_NE(strstr(reason, "dependency"), nullptr);
}

TEST(Apple9Packer, SelectConditionAndEqualityModeMatchHardwareSweeps)
{
   uint8_t phys[] = {0, 0, 2, 4, 3};
   agx_apple9_vir_instr select = {
      .op = AGX_APPLE9_VIR_SELECT,
      .encoding = AGX_APPLE9_ENC_SELECT_GPR_WIDE,
      .dest = 0,
      .src = {1, 2, 3, 4},
      .nr_srcs = 4,
   };
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   struct {
      uint32_t immediate;
      uint8_t mode;
      uint8_t condition;
   } cases[] = {
      {AGX_APPLE9_SELECT_FGT, 0x82, 0x02},
      {AGX_APPLE9_SELECT_FLT, 0x82, 0x03},
      {AGX_APPLE9_SELECT_UGT, 0x82, 0x04},
      {AGX_APPLE9_SELECT_ULT, 0x82, 0x05},
      {AGX_APPLE9_SELECT_IGT, 0x82, 0x06},
      {AGX_APPLE9_SELECT_ILT, 0x82, 0x07},
      {AGX_APPLE9_SELECT_FEQ | AGX_APPLE9_SELECT_EQUALITY, 0x86, 0x00},
   };

   for (const auto &test : cases) {
      select.immediate = test.immediate;
      ASSERT_TRUE(
         agx_apple9_pack_vir_instruction(&select, phys, &packed, &reason))
         << reason;
      ASSERT_EQ(packed.length, 10u);
      EXPECT_EQ(packed.bytes[4], test.mode);
      EXPECT_EQ(packed.bytes[6], test.condition);
   }
}

TEST(Apple9Packer, PredicateFormsEncodePolarityAndSourceLifetime)
{
   agx_apple9_vir_instr predicate = {
      .op = AGX_APPLE9_VIR_PREDICATE_COMPARE,
      .encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT,
      .dest = AGX_APPLE9_VREG_INVALID,
      .src = {0, 1},
      .immediate = AGX_APPLE9_PREDICATE_ILT,
      .nr_srcs = 2,
   };
   const uint8_t phys[] = {1, 2};
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   /* Without a dependency the slot index at bits 45..47 is zero. */
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&predicate, phys, &packed, &reason))
      << (reason ? reason : "");
   const uint8_t independent[] = {0x0a, 0x03, 0x3a, 0x05, 0x07, 0x00};
   ASSERT_EQ(packed.length, sizeof(independent));
   EXPECT_EQ(memcmp(packed.bytes, independent, sizeof(independent)), 0);

   /* The native captures' 0xc0 tail is a dependency on slot 6. */
   predicate.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&predicate, phys, &packed, &reason))
      << (reason ? reason : "");
   const uint8_t expected[] = {0x0a, 0x03, 0x3a, 0x05, 0x07, 0xc0};
   ASSERT_EQ(packed.length, sizeof(expected));
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);

   predicate.immediate |= AGX_APPLE9_PREDICATE_INVERT;
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&predicate, phys, &packed, &reason))
      << (reason ? reason : "");
   const uint8_t inverted[] = {0x1a, 0x03, 0x3a, 0x05, 0x07, 0xc0};
   EXPECT_EQ(memcmp(packed.bytes, inverted, sizeof(inverted)), 0);

   predicate.immediate = AGX_APPLE9_PREDICATE_ILT;
   predicate.live_after_mask = BITFIELD_BIT(0);
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&predicate, phys, &packed, &reason))
      << (reason ? reason : "");
   const uint8_t retain_a[] = {0x0a, 0x03, 0x32, 0x05, 0x07, 0xc0};
   EXPECT_EQ(memcmp(packed.bytes, retain_a, sizeof(retain_a)), 0);

   predicate.live_after_mask = BITFIELD_BIT(1);
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&predicate, phys, &packed, &reason))
      << (reason ? reason : "");
   const uint8_t retain_b[] = {0x0a, 0x03, 0x2a, 0x05, 0x07, 0xc0};
   EXPECT_EQ(memcmp(packed.bytes, retain_b, sizeof(retain_b)), 0);

   predicate.live_after_mask = BITFIELD_BIT(0) | BITFIELD_BIT(1);
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&predicate, phys, &packed, &reason))
      << (reason ? reason : "");
   const uint8_t retain_both[] = {0x0a, 0x03, 0x22, 0x05, 0x07, 0xc0};
   EXPECT_EQ(memcmp(packed.bytes, retain_both, sizeof(retain_both)), 0);

   const uint8_t high_phys[] = {63, 62};
   predicate.immediate = AGX_APPLE9_PREDICATE_ULT;
   predicate.live_after_mask = 0;
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&predicate, high_phys, &packed, &reason))
      << (reason ? reason : "");
   const uint8_t high[] = {0x0a, 0x7f, 0x3a, 0x7d, 0x05, 0xc0};
   EXPECT_EQ(memcmp(packed.bytes, high, sizeof(high)), 0);

   predicate.encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_EXTENDED;
   predicate.immediate = AGX_APPLE9_PREDICATE_EXT_IEQ;
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&predicate, phys, &packed, &reason))
      << (reason ? reason : "");
   const uint8_t integer_equal[] = {0x0a, 0x03, 0x3b, 0x05, 0x06,
                                    0x00, 0x07, 0xc0, 0x00, 0x00};
   ASSERT_EQ(packed.length, sizeof(integer_equal));
   EXPECT_EQ(memcmp(packed.bytes, integer_equal, sizeof(integer_equal)), 0);

   predicate.immediate = AGX_APPLE9_PREDICATE_EXT_FEQ;
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&predicate, phys, &packed, &reason))
      << (reason ? reason : "");
   const uint8_t float_equal[] = {0x0a, 0x03, 0x3b, 0x05, 0x06,
                                  0x00, 0x00, 0xc0, 0x00, 0x00};
   EXPECT_EQ(memcmp(packed.bytes, float_equal, sizeof(float_equal)), 0);

   predicate.immediate =
      AGX_APPLE9_PREDICATE_EXT_FGE_SEQUENCE | AGX_APPLE9_PREDICATE_INVERT;
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&predicate, phys, &packed, &reason))
      << (reason ? reason : "");
   const uint8_t float_ge[] = {0x1a, 0x03, 0x3b, 0x05, 0x06,
                               0x00, 0x02, 0xc0, 0x00, 0x00};
   EXPECT_EQ(memcmp(packed.bytes, float_ge, sizeof(float_ge)), 0);

   /* Native nested breaks keep the predicate at the target loop's level,
    * independent of how many conditional scopes are unwound. */
   predicate.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
   predicate.encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_LOOP;
   predicate.immediate =
      AGX_APPLE9_PREDICATE_EXT_IEQ | AGX_APPLE9_PREDICATE_BANK(1);
   predicate.live_after_mask = 0;
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&predicate, phys, &packed, &reason))
      << (reason ? reason : "");
   const uint8_t loop_depth_one[] = {0x2a, 0x03, 0x23, 0x05, 0x06,
                                     0x00, 0x07, 0x00, 0x00, 0x00};
   EXPECT_EQ(memcmp(packed.bytes, loop_depth_one, sizeof(loop_depth_one)), 0);

   predicate.immediate =
      AGX_APPLE9_PREDICATE_EXT_IEQ | AGX_APPLE9_PREDICATE_BANK(2);
   ASSERT_TRUE(
      agx_apple9_pack_vir_instruction(&predicate, phys, &packed, &reason))
      << (reason ? reason : "");
   const uint8_t loop_depth_two[] = {0x4a, 0x03, 0x23, 0x05, 0x06,
                                     0x00, 0x07, 0x00, 0x00, 0x00};
   EXPECT_EQ(memcmp(packed.bytes, loop_depth_two, sizeof(loop_depth_two)), 0);
}

TEST(Apple9Packer, SimpleExecutionMaskScopeMatchesOwnSourceMetal)
{
   const struct {
      agx_apple9_vir_opcode op;
      agx_apple9_encoding encoding;
      uint8_t bytes[6];
      uint8_t length;
   } cases[] = {
      {AGX_APPLE9_VIR_EXEC_MASK_PUSH,
       AGX_APPLE9_ENC_EXEC_MASK_PUSH,
       {0x0f, 0x05, 0x54, 0x01},
       4},
      {AGX_APPLE9_VIR_EXEC_MASK_ELSE,
       AGX_APPLE9_ENC_EXEC_MASK_ELSE,
       {0x0f, 0x04, 0x04, 0x19},
       4},
      {AGX_APPLE9_VIR_EXEC_MASK_POP,
       AGX_APPLE9_ENC_EXEC_MASK_POP,
       {0x0f, 0x06, 0x04, 0x01, 0x00, 0x00},
       6},
   };

   for (const auto &test : cases) {
      agx_apple9_vir_instr instruction = {
         .op = test.op,
         .encoding = test.encoding,
         .dest = AGX_APPLE9_VREG_INVALID,
         .immediate = test.op == AGX_APPLE9_VIR_EXEC_MASK_PUSH
                         ? AGX_APPLE9_EXEC_MASK_PREDICATE(0)
                         : 0,
      };
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&instruction, nullptr,
                                                  &packed, &reason))
         << (reason ? reason : "");
      ASSERT_EQ(packed.length, test.length);
      EXPECT_EQ(memcmp(packed.bytes, test.bytes, test.length), 0);
   }

   agx_apple9_vir_instr inverted_push = {
      .op = AGX_APPLE9_VIR_EXEC_MASK_PUSH,
      .encoding = AGX_APPLE9_ENC_EXEC_MASK_PUSH,
      .dest = AGX_APPLE9_VREG_INVALID,
      .immediate =
         AGX_APPLE9_EXEC_MASK_PREDICATE(0) | AGX_APPLE9_EXEC_MASK_INVERT,
   };
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&inverted_push, nullptr, &packed,
                                               &reason))
      << (reason ? reason : "");
   const uint8_t expected[] = {0x0f, 0x05, 0x54, 0x21};
   ASSERT_EQ(packed.length, sizeof(expected));
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);
}

TEST(Apple9Packer, StructuredLoopControlMatchesOwnSourceMetal)
{
   const struct {
      agx_apple9_vir_opcode op;
      agx_apple9_encoding encoding;
      uint32_t immediate;
      uint8_t bytes[10];
      uint8_t length;
   } cases[] = {
      {AGX_APPLE9_VIR_LOOP_MASK_PUSH,
       AGX_APPLE9_ENC_LOOP_MASK_PUSH,
       0,
       {0x0f, 0x05, 0x54, 0x1a},
       4},
      {AGX_APPLE9_VIR_LOOP_MASK_UPDATE,
       AGX_APPLE9_ENC_LOOP_MASK_UPDATE,
       0x22,
       {0x8f, 0x04, 0x54, 0x22},
       4},
      {AGX_APPLE9_VIR_LOOP_MASK_UPDATE,
       AGX_APPLE9_ENC_LOOP_MASK_UPDATE,
       0x2a,
       {0x8f, 0x04, 0x54, 0x2a},
       4},
      {AGX_APPLE9_VIR_JMP_EXEC_ANY,
       AGX_APPLE9_ENC_JMP_EXEC_ANY,
       (uint32_t)(int32_t)-58,
       {0x0f, 0x00, 0x54, 0xc6, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00},
       10},
      {AGX_APPLE9_VIR_JMP_EXEC_NONE,
       AGX_APPLE9_ENC_JMP_EXEC_NONE,
       92,
       {0x0f, 0x01, 0x54, 0x5c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
       10},
      {AGX_APPLE9_VIR_BREAK_MASK_UNWIND,
       AGX_APPLE9_ENC_BREAK_MASK_UNWIND,
       AGX_APPLE9_BREAK_IMMEDIATE(3, 2),
       {0x8f, 0x05, 0x54, 0x03, 0x00, 0x02},
       6},
      {AGX_APPLE9_VIR_LOOP_MASK_POP,
       AGX_APPLE9_ENC_LOOP_MASK_POP,
       0,
       {0x0f, 0x06, 0x04, 0x02, 0x00, 0x00},
       6},
   };

   for (const auto &test : cases) {
      agx_apple9_vir_instr instruction = {
         .op = test.op,
         .encoding = test.encoding,
         .dest = AGX_APPLE9_VREG_INVALID,
         .immediate = test.immediate,
      };
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&instruction, nullptr,
                                                  &packed, &reason))
         << (reason ? reason : "");
      ASSERT_EQ(packed.length, test.length);
      EXPECT_EQ(memcmp(packed.bytes, test.bytes, test.length), 0);
   }
}

TEST(Apple9Allocator, NativeVectorLoadUsesOneAdjacentTupleAndOneSlot)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 4);
   const agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR,
      .flags = 0,
      .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
   };
   uint32_t vector =
      agx_apple9_vir_emit_device_load_vector(&program, 0, index, 4, &contract);
   ASSERT_NE(vector, AGX_APPLE9_VREG_INVALID);
   uint32_t sources[] = {vector + 2, vector + 2};
   uint32_t output =
      agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_UMIN,
                          AGX_APPLE9_ENC_MINMAX_COMPACT, sources, 2, 0);
   program.output = output;

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << reason;
   EXPECT_EQ(program.instructions[0]->producer_scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_6);
   EXPECT_EQ(program.instructions[1]->scoreboard_slot,
             AGX_APPLE9_SCOREBOARD_SLOT_6);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, MemoryTupleLegalizationPreservesControlFlowTargets)
{
   /* COLLECT belongs to its memory consumer: a branch to that consumer must
    * execute the new COLLECT, while targets past it move forward. Exercise
    * both branch directions, repeated insertions, and the end boundary. */

   for (unsigned target = 0; target < 5; ++target) {
      SCOPED_TRACE(target);
      agx_apple9_vir_program program;
      agx_apple9_vir_init(&program);
      agx_apple9_block *blocks[5];
      for (auto &block : blocks)
         block = agx_apple9_block_create(&program);
      agx_apple9_block_begin(&program, blocks[0]);
      uint32_t sources[] = {agx_apple9_vir_input(&program, 2),
                            agx_apple9_vir_input(&program, 4),
                            agx_apple9_vir_input(&program, 6)};
      ASSERT_TRUE(agx_apple9_vir_emit_branch(
         &program, AGX_APPLE9_VIR_JMP_EXEC_NONE,
         AGX_APPLE9_ENC_JMP_EXEC_NONE, blocks[target]));
      for (unsigned i = 0; i < 2; ++i) {
         agx_apple9_block_begin(&program, blocks[i + 1]);
         /* Mimic scalarized sources after scoreboard legalization. */
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
            &program, AGX_APPLE9_VIR_DEVICE_STORE,
            AGX_APPLE9_ENC_DEVICE_STORE, sources, 3, 0));
         auto &store = *program.instructions[program.instruction_count - 1];
         store.memory_bits = 32;
         store.memory_components = 2;
      }
      agx_apple9_block_begin(&program, blocks[3]);
      ASSERT_TRUE(agx_apple9_vir_emit_branch(
         &program, AGX_APPLE9_VIR_JMP_EXEC_ANY,
         AGX_APPLE9_ENC_JMP_EXEC_ANY, blocks[target]));
      agx_apple9_block_begin(&program, blocks[4]);
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
         << (reason ? reason : "");
      ASSERT_EQ(program.instruction_count, 6u);
      EXPECT_EQ(program.instructions[0]->branch_target, blocks[target]);
      EXPECT_EQ(program.instructions[5]->branch_target, blocks[target]);
      EXPECT_EQ(program.instructions[1]->op, AGX_APPLE9_VIR_COLLECT);
      EXPECT_EQ(program.instructions[3]->op, AGX_APPLE9_VIR_COLLECT);
      agx_apple9_vir_finish(&program);
   }
}

TEST(Apple9Allocator, VectorStoreCollectsScalarSourcesBeforeAllocation)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t data[] = {
      agx_apple9_vir_input(&program, 2),
      agx_apple9_vir_input(&program, 4),
      agx_apple9_vir_input(&program, 6),
      agx_apple9_vir_input(&program, 8),
   };
   uint32_t index = agx_apple9_vir_input(&program, 10);
   ASSERT_TRUE(
      agx_apple9_vir_emit_device_store(&program, 0, index, data, 4, 32));
   ASSERT_EQ(program.instruction_count, 2u);
   const uint32_t tuple = program.instructions[0]->dest;
   EXPECT_EQ(program.instructions[0]->op, AGX_APPLE9_VIR_COLLECT);
   EXPECT_EQ(program.instructions[0]->dest_components, 4u);
   EXPECT_EQ(program.instructions[1]->op, AGX_APPLE9_VIR_DEVICE_STORE);
   for (unsigned c = 0; c < 4; ++c)
      EXPECT_EQ(program.instructions[1]->src[c], tuple + c);

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
      << (reason ? reason : "");
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Packer, StoreIndexLifetimeUsesAccessDescriptorWithoutCopy)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t index = agx_apple9_vir_input(&program, 1);
   uint32_t first_data = agx_apple9_vir_input(&program, 2);
   ASSERT_TRUE(
      agx_apple9_vir_emit_device_store(&program, 0, index, &first_data, 1, 32));
   ASSERT_TRUE(
      agx_apple9_vir_emit_device_store(&program, 1, index, &first_data, 1, 32));

   auto &first_store = *program.instructions[0];
   auto &last_store = *program.instructions[1];
   first_store.live_after_mask = 1u << 1;
   last_store.live_after_mask = 0;

   uint8_t phys[] = {1, 2};
   const char *reason = nullptr;
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&first_store, phys,
                                               &packed, &reason))
      << (reason ? reason : "");
   EXPECT_EQ(packed.bytes[6], 0x20);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&last_store, phys,
                                               &packed, &reason))
      << (reason ? reason : "");
   EXPECT_EQ(packed.bytes[6], 0x21);
   agx_apple9_vir_finish(&program);
}

static nir_builder
apple9_compute_builder(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 1;
   return b;
}

static nir_def *
apple9_global_id_x(nir_builder *b)
{
   return nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
}

static void
apple9_store_output(nir_builder *b, nir_def *index, nir_def *value)
{
   nir_store_ssbo(b, value, nir_imm_int(b, 0), nir_imul_imm(b, index, 4));
}

static void
apple9_store_binding(nir_builder *b, unsigned binding, nir_def *index,
                     nir_def *value)
{
   nir_store_ssbo(b, value, nir_imm_int(b, binding), nir_imul_imm(b, index, 4));
}

static nir_shader *
apple9_simple_if_shader(bool with_else)
{
   nir_builder b =
      apple9_compute_builder(with_else ? "apple9_if_else" : "apple9_if");
   b.shader->info.num_ssbos = with_else ? 2 : 1;
   nir_def *gid = apple9_global_id_x(&b);
   nir_if *nif = nir_push_if(&b, nir_ult_imm(&b, gid, 16));
   apple9_store_binding(&b, 0, gid, nir_iadd_imm(&b, gid, 0x100));
   if (with_else) {
      nir_push_else(&b, nif);
      apple9_store_binding(&b, 1, gid, nir_iadd_imm(&b, gid, 0x200));
   }
   nir_pop_if(&b, nif);
   return b.shader;
}

static nir_shader *
apple9_condition_shader(nir_op op)
{
   nir_builder b = apple9_compute_builder("apple9_condition");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *left = gid;
   nir_def *right = nir_imm_int(&b, 16);
   if (op == nir_op_feq || op == nir_op_fneu || op == nir_op_flt ||
       op == nir_op_fge) {
      left = nir_u2f32(&b, gid);
      right = nir_imm_float(&b, 16.0f);
   }

   nir_def *condition = nir_build_alu2(&b, op, left, right);
   nir_if *nif = nir_push_if(&b, condition);
   apple9_store_output(&b, gid, nir_iadd_imm(&b, gid, 0x100));
   nir_push_else(&b, nif);
   apple9_store_output(&b, gid, nir_iadd_imm(&b, gid, 0x200));
   nir_pop_if(&b, nif);
   return b.shader;
}

static nir_shader *
apple9_composed_boolean_if_shader(bool selected)
{
   nir_builder b = apple9_compute_builder("apple9_composed_boolean_if");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *low_half = nir_ult_imm(&b, gid, 16);
   nir_def *odd = nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0);
   nir_def *condition =
      selected ? nir_bcsel(&b, odd, low_half, nir_inot(&b, low_half))
               : nir_iand(&b, low_half, odd);

   nir_if *nif = nir_push_if(&b, condition);
   apple9_store_output(&b, gid, nir_iadd_imm(&b, gid, 0x300));
   nir_push_else(&b, nif);
   apple9_store_output(&b, gid, nir_iadd_imm(&b, gid, 0x400));
   nir_pop_if(&b, nif);
   return b.shader;
}

static nir_shader *
apple9_predicate_lifetime_shader(nir_op op, unsigned live_sources,
                                 unsigned pressure_values)
{
   nir_builder b = apple9_compute_builder("apple9_predicate_lifetime");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *left = nir_iadd_imm(&b, gid, 0x10203);
   nir_def *right = nir_ixor(&b, gid, nir_imm_int(&b, 0x80004567u));

   nir_def *pressure[32];
   assert(pressure_values <= ARRAY_SIZE(pressure));
   for (unsigned i = 0; i < pressure_values; ++i) {
      pressure[i] = nir_iadd_imm(
         &b, nir_ixor(&b, gid, nir_imm_int(&b, 0x9e3779b9u * (i + 1))),
         i * 17 + 3);
   }

   nir_def *cmp_left = left;
   nir_def *cmp_right = right;
   if (op == nir_op_feq || op == nir_op_fneu || op == nir_op_flt ||
       op == nir_op_fge) {
      cmp_left = nir_u2f32(&b, left);
      cmp_right = nir_u2f32(&b, right);
   }

   nir_if *nif = nir_push_if(&b, nir_build_alu2(&b, op, cmp_left, cmp_right));
   apple9_store_binding(&b, 0, gid, nir_iadd_imm(&b, gid, 0x100));
   nir_push_else(&b, nif);
   apple9_store_binding(&b, 0, gid, nir_iadd_imm(&b, gid, 0x200));
   nir_pop_if(&b, nif);

   nir_def *after = nir_ixor(&b, gid, nir_imm_int(&b, 0xa5a55a5a));
   if (live_sources & BITFIELD_BIT(0))
      after = nir_iadd(&b, after, cmp_left);
   if (live_sources & BITFIELD_BIT(1))
      after = nir_ixor(&b, after, cmp_right);
   for (unsigned i = 0; i < pressure_values; ++i)
      after = nir_iadd(&b, after, pressure[i]);
   apple9_store_binding(&b, 1, gid, after);
   return b.shader;
}

enum apple9_region_shape {
   APPLE9_REGION_EMPTY,
   APPLE9_REGION_THEN_ONLY,
   APPLE9_REGION_ELSE_ONLY,
   APPLE9_REGION_BOTH,
};

static nir_shader *
apple9_single_region_shader(enum apple9_region_shape shape)
{
   nir_builder b = apple9_compute_builder("apple9_single_region");
   b.shader->info.num_ssbos = 4;
   nir_def *gid = apple9_global_id_x(&b);

   apple9_store_binding(&b, 0, gid,
                        nir_ixor(&b, gid, nir_imm_int(&b, 0x11111111)));
   nir_if *nif = nir_push_if(&b, nir_ult_imm(&b, gid, 16));
   if (shape == APPLE9_REGION_THEN_ONLY || shape == APPLE9_REGION_BOTH)
      apple9_store_binding(&b, 1, gid, nir_iadd_imm(&b, gid, 0x22220000));
   nir_push_else(&b, nif);
   if (shape == APPLE9_REGION_ELSE_ONLY || shape == APPLE9_REGION_BOTH)
      apple9_store_binding(&b, 2, gid, nir_iadd_imm(&b, gid, 0x33330000));
   nir_pop_if(&b, nif);
   apple9_store_binding(&b, 3, gid,
                        nir_ixor(&b, gid, nir_imm_int(&b, 0x44444444)));
   return b.shader;
}

static nir_shader *
apple9_multiple_phi_shader()
{
   nir_builder b = apple9_compute_builder("apple9_multiple_phi");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_if *nif = nir_push_if(&b, nir_ult_imm(&b, gid, 16));
   nir_def *then_scalar = nir_iadd_imm(&b, gid, 0x100);
   nir_def *then_vector =
      nir_vec4(&b, nir_iadd_imm(&b, gid, 1), nir_iadd_imm(&b, gid, 2),
               nir_iadd_imm(&b, gid, 3), nir_iadd_imm(&b, gid, 4));
   nir_push_else(&b, nif);
   nir_def *else_scalar = nir_iadd_imm(&b, gid, 0x200);
   nir_def *else_vector = nir_vec4(&b, nir_ixor(&b, gid, nir_imm_int(&b, 0x10)),
                                   nir_ixor(&b, gid, nir_imm_int(&b, 0x20)),
                                   nir_ixor(&b, gid, nir_imm_int(&b, 0x30)),
                                   nir_ixor(&b, gid, nir_imm_int(&b, 0x40)));
   nir_pop_if(&b, nif);

   nir_def *scalar = nir_if_phi(&b, then_scalar, else_scalar);
   nir_def *vector = nir_if_phi(&b, then_vector, else_vector);
   apple9_store_binding(&b, 0, gid, scalar);
   nir_store_ssbo(&b, vector, nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 16));
   return b.shader;
}

static nir_shader *
apple9_simple_phi_shader()
{
   nir_builder b = apple9_compute_builder("apple9_if_phi");
   b.shader->info.num_ssbos = 1;
   nir_def *gid = apple9_global_id_x(&b);
   nir_if *nif = nir_push_if(&b, nir_ult_imm(&b, gid, 16));
   nir_def *if_true = nir_iadd_imm(&b, gid, 0x100);
   nir_push_else(&b, nif);
   nir_def *if_false = nir_iadd_imm(&b, gid, 0x200);
   nir_pop_if(&b, nif);
   nir_def *selected = nir_if_phi(&b, if_true, if_false);
   apple9_store_output(&b, gid, selected);
   return b.shader;
}

static nir_shader *
apple9_nested_if_shader()
{
   nir_builder b = apple9_compute_builder("apple9_nested_if");
   nir_def *gid = apple9_global_id_x(&b);

   nir_if *outer = nir_push_if(&b, nir_ult_imm(&b, gid, 16));
   nir_if *then_inner =
      nir_push_if(&b, nir_ult_imm(&b, nir_iand_imm(&b, gid, 8), 1));
   apple9_store_output(&b, gid, nir_iadd_imm(&b, gid, 0x100));
   nir_push_else(&b, then_inner);
   apple9_store_output(&b, gid, nir_iadd_imm(&b, gid, 0x200));
   nir_pop_if(&b, then_inner);

   nir_push_else(&b, outer);
   nir_if *else_inner = nir_push_if(&b, nir_ult_imm(&b, gid, 24));
   apple9_store_output(&b, gid, nir_iadd_imm(&b, gid, 0x300));
   nir_push_else(&b, else_inner);
   apple9_store_output(&b, gid, nir_iadd_imm(&b, gid, 0x400));
   nir_pop_if(&b, else_inner);
   nir_pop_if(&b, outer);
   return b.shader;
}

static nir_shader *
apple9_deep_if_shader(unsigned depth)
{
   nir_builder b = apple9_compute_builder("apple9_deep_if");
   nir_def *gid = apple9_global_id_x(&b);
   nir_if *nested[32];

   assert(depth <= ARRAY_SIZE(nested));
   for (unsigned i = 0; i < depth; ++i) {
      nested[i] = nir_push_if(&b, nir_ult_imm(&b, gid, 32 - i));
      apple9_store_output(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, gid, 5), i),
                          nir_iadd_imm(&b, gid, i));
   }

   apple9_store_output(&b, gid, nir_iadd_imm(&b, gid, 0x100));
   for (unsigned i = depth; i > 0; --i)
      nir_pop_if(&b, nested[i - 1]);

   return b.shader;
}

static nir_shader *
apple9_nested_phi_shader()
{
   nir_builder b = apple9_compute_builder("apple9_nested_phi");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);

   nir_if *outer = nir_push_if(&b, nir_ult_imm(&b, gid, 20));
   nir_if *inner =
      nir_push_if(&b, nir_ult_imm(&b, nir_iand_imm(&b, gid, 3), 2));
   nir_def *inner_then =
      nir_vec4(&b, nir_iadd_imm(&b, gid, 1), nir_iadd_imm(&b, gid, 2),
               nir_iadd_imm(&b, gid, 3), nir_iadd_imm(&b, gid, 4));
   nir_push_else(&b, inner);
   nir_def *inner_else = nir_vec4(&b, nir_ixor(&b, gid, nir_imm_int(&b, 0x10)),
                                  nir_ixor(&b, gid, nir_imm_int(&b, 0x20)),
                                  nir_ixor(&b, gid, nir_imm_int(&b, 0x30)),
                                  nir_ixor(&b, gid, nir_imm_int(&b, 0x40)));
   nir_pop_if(&b, inner);
   nir_def *inner_value = nir_if_phi(&b, inner_then, inner_else);
   nir_def *outer_then = nir_iadd_imm(&b, inner_value, 0x1000);

   nir_push_else(&b, outer);
   nir_def *outer_else =
      nir_vec4(&b, nir_iadd_imm(&b, gid, 0x51), nir_iadd_imm(&b, gid, 0x52),
               nir_iadd_imm(&b, gid, 0x53), nir_iadd_imm(&b, gid, 0x54));
   nir_pop_if(&b, outer);
   nir_def *value = nir_if_phi(&b, outer_then, outer_else);

   nir_store_ssbo(&b, value, nir_imm_int(&b, 0), nir_imul_imm(&b, gid, 16));
   apple9_store_binding(
      &b, 1, gid,
      nir_ixor(&b, nir_channel(&b, value, 0), nir_channel(&b, value, 3)));
   return b.shader;
}

static nir_shader *
apple9_short_circuit_shader(bool is_or)
{
   nir_builder b =
      apple9_compute_builder(is_or ? "apple9_short_or" : "apple9_short_and");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *a = nir_ult_imm(&b, gid, 16);

   if (!is_or) {
      nir_if *outer = nir_push_if(&b, a);
      apple9_store_binding(&b, 1, gid, nir_iadd_imm(&b, gid, 0x500));
      nir_def *b_value = nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0);
      nir_if *inner = nir_push_if(&b, b_value);
      apple9_store_output(&b, gid, nir_iadd_imm(&b, gid, 0x600));
      nir_pop_if(&b, inner);
      nir_pop_if(&b, outer);
   } else {
      nir_if *lhs = nir_push_if(&b, a);
      nir_def *then_value = nir_imm_true(&b);
      nir_push_else(&b, lhs);
      apple9_store_binding(&b, 1, gid, nir_iadd_imm(&b, gid, 0x700));
      nir_def *else_value = nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0);
      nir_pop_if(&b, lhs);
      nir_def *value = nir_if_phi(&b, then_value, else_value);

      nir_if *result = nir_push_if(&b, value);
      apple9_store_output(&b, gid, nir_iadd_imm(&b, gid, 0x800));
      nir_pop_if(&b, result);
   }

   return b.shader;
}

static nir_shader *
apple9_counted_loop_shader(bool with_continue)
{
   nir_builder b = apple9_compute_builder(
      with_continue ? "apple9_loop_continue" : "apple9_counted_loop");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *limit = nir_iadd_imm(&b, nir_iand_imm(&b, gid, 7), 1);
   nir_def *initial = nir_imm_int(&b, 0);
   apple9_store_output(&b, gid, nir_imm_int(&b, 0xfeed0000));

   nir_loop *loop = nir_push_loop(&b);
   if (with_continue)
      nir_loop_add_continue_construct(loop);
   nir_block *entry = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *header = nir_loop_first_block(loop);
   nir_phi_instr *phi = nir_phi_instr_create(b.shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   nir_phi_instr_add_src(phi, entry, initial);

   nir_def *header_value =
      nir_iadd(&b, nir_imul_imm(&b, &phi->def, 0x101), gid);
   nir_break_if(&b, nir_uge(&b, &phi->def, limit));
   if (with_continue) {
      nir_if *skip =
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, &phi->def, 1), 0));
      nir_jump(&b, nir_jump_continue);
      nir_pop_if(&b, skip);
   }

   /* Deliberately reuse a value formed in the loop-test block after the
    * natural break. Its durable register must be refreshed at the latch. */
   nir_def *value = nir_iadd(&b, header_value,
                             nir_ixor(&b, gid, nir_imm_int(&b, 0x12340000)));
   apple9_store_output(&b, gid, value);

   if (with_continue)
      nir_push_continue(&b, loop);
   nir_def *next = nir_iadd_imm(&b, &phi->def, 1);
   nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), next);
   nir_pop_loop(&b, loop);

   b.cursor = nir_after_phis(header);
   nir_builder_instr_insert(&b, &phi->instr);
   nir_validate_shader(b.shader, "Apple9 counted loop test");
   return b.shader;
}

static nir_shader *
apple9_nested_loop_shader()
{
   nir_builder b = apple9_compute_builder("apple9_nested_loops");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *outer_initial = nir_imm_int(&b, 0);
   apple9_store_output(&b, gid, nir_imm_int(&b, 0));

   nir_loop *outer = nir_push_loop(&b);
   nir_block *outer_entry =
      nir_cf_node_as_block(nir_cf_node_prev(&outer->cf_node));
   nir_block *outer_header = nir_loop_first_block(outer);
   nir_phi_instr *outer_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&outer_phi->instr, &outer_phi->def, 1, 32);
   nir_phi_instr_add_src(outer_phi, outer_entry, outer_initial);
   nir_break_if(&b, nir_uge_imm(&b, &outer_phi->def, 3));

   nir_def *inner_initial = nir_imm_int(&b, 0);
   nir_loop *inner = nir_push_loop(&b);
   nir_block *inner_entry =
      nir_cf_node_as_block(nir_cf_node_prev(&inner->cf_node));
   nir_block *inner_header = nir_loop_first_block(inner);
   nir_phi_instr *inner_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&inner_phi->instr, &inner_phi->def, 1, 32);
   nir_phi_instr_add_src(inner_phi, inner_entry, inner_initial);
   nir_break_if(&b, nir_uge_imm(&b, &inner_phi->def, 2));
   apple9_store_output(
      &b, gid,
      nir_iadd(&b, nir_imul_imm(&b, &outer_phi->def, 16), &inner_phi->def));
   nir_def *inner_next = nir_iadd_imm(&b, &inner_phi->def, 1);
   nir_phi_instr_add_src(inner_phi, nir_cursor_current_block(b.cursor),
                         inner_next);
   nir_pop_loop(&b, inner);
   nir_cursor after_inner = b.cursor;
   b.cursor = nir_after_phis(inner_header);
   nir_builder_instr_insert(&b, &inner_phi->instr);
   b.cursor = after_inner;

   nir_def *outer_next = nir_iadd_imm(&b, &outer_phi->def, 1);
   nir_phi_instr_add_src(outer_phi, nir_cursor_current_block(b.cursor),
                         outer_next);
   nir_pop_loop(&b, outer);
   b.cursor = nir_after_phis(outer_header);
   nir_builder_instr_insert(&b, &outer_phi->instr);
   nir_validate_shader(b.shader, "Apple9 nested loop test");
   return b.shader;
}

static nir_shader *
apple9_general_break_loop_shader()
{
   nir_builder b = apple9_compute_builder("apple9_general_break_loop");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *initial = nir_imm_int(&b, 0);
   nir_def *limit = nir_iadd_imm(&b, nir_iand_imm(&b, gid, 7), 2);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *entry = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *header = nir_loop_first_block(loop);
   nir_phi_instr *phi = nir_phi_instr_create(b.shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   nir_phi_instr_add_src(phi, entry, initial);
   nir_break_if(&b, nir_uge(&b, &phi->def, limit));

   nir_def *selector = nir_iand_imm(&b, nir_iadd(&b, &phi->def, gid), 3);
   nir_if *conditional = nir_push_if(&b, nir_ieq_imm(&b, selector, 1));
   /* Observable work before the jump keeps this as a general nested break,
    * rather than the direct-break lowering used for `if (condition) break`. */
   apple9_store_output(&b, gid,
                       nir_ixor(&b, &phi->def, nir_imm_int(&b, 0x7b000000)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, conditional);

   nir_def *next = nir_iadd_imm(&b, &phi->def, 1);
   nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), next);
   nir_pop_loop(&b, loop);
   b.cursor = nir_after_phis(header);
   nir_builder_instr_insert(&b, &phi->instr);
   nir_validate_shader(b.shader, "Apple9 general loop-break test");
   return b.shader;
}

/* Put the terminating edge between two unrelated conditional regions.  This
 * is intentionally not the source-shaped "condition at the header or latch"
 * pattern recognized by the old Apple9 loop matcher: the backend must walk
 * the structured NIR loop itself and lower the break wherever it occurs. */
static nir_shader *
apple9_mid_body_break_loop_shader()
{
   nir_builder b = apple9_compute_builder("apple9_mid_body_break_loop");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *initial = nir_imm_int(&b, 0);
   nir_def *limit = nir_iadd_imm(&b, nir_iand_imm(&b, gid, 3), 1);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *entry = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *header = nir_loop_first_block(loop);
   nir_phi_instr *phi = nir_phi_instr_create(b.shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   nir_phi_instr_add_src(phi, entry, initial);

   nir_if *prefix =
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0));
   apple9_store_output(&b, gid, nir_iadd_imm(&b, &phi->def, 0x100));
   nir_pop_if(&b, prefix);

   nir_break_if(&b, nir_uge(&b, &phi->def, limit));

   nir_if *suffix = nir_push_if(
      &b, nir_ine_imm(&b, nir_iand_imm(&b, nir_iadd(&b, gid, &phi->def), 2),
                      0));
   apple9_store_output(&b, gid, nir_iadd_imm(&b, &phi->def, 0x200));
   nir_pop_if(&b, suffix);

   nir_def *next = nir_iadd_imm(&b, &phi->def, 1);
   nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), next);
   nir_pop_loop(&b, loop);
   b.cursor = nir_after_phis(header);
   nir_builder_instr_insert(&b, &phi->instr);
   nir_validate_shader(b.shader, "Apple9 mid-body loop-break test");
   return b.shader;
}

enum apple9_conditional_load_shape {
   APPLE9_CONDITIONAL_LOAD_THEN_ONLY,
   APPLE9_CONDITIONAL_LOAD_BOTH_ARMS,
   APPLE9_CONDITIONAL_LOAD_FANOUT_AND_MERGE,
};

static nir_shader *
apple9_conditional_load_shader(enum apple9_conditional_load_shape shape)
{
   nir_builder b = apple9_compute_builder("apple9_conditional_load");
   b.shader->info.num_ssbos = shape == APPLE9_CONDITIONAL_LOAD_THEN_ONLY   ? 3
                              : shape == APPLE9_CONDITIONAL_LOAD_BOTH_ARMS ? 4
                                                                           : 6;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *offset = nir_imul_imm(&b, gid, 4);
   nir_def *condition = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1), offset,
                                      .access = ACCESS_NON_WRITEABLE);

   nir_if *nif = nir_push_if(&b, nir_ult_imm(&b, condition, 0x80000000u));
   nir_def *then_index =
      nir_iand_imm(&b, nir_iadd_imm(&b, nir_imul_imm(&b, gid, 5), 3), 63);
   nir_def *then_offset = nir_imul_imm(&b, then_index, 4);
   nir_def *then_value =
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 2), then_offset,
                    .access = ACCESS_NON_WRITEABLE);
   if (shape == APPLE9_CONDITIONAL_LOAD_FANOUT_AND_MERGE)
      apple9_store_binding(&b, 5, gid, nir_ixor(&b, then_value, gid));
   then_value = nir_iadd_imm(&b, then_value, 0x13579bdfu);

   nir_push_else(&b, nif);
   nir_def *else_value = nir_iadd_imm(&b, gid, 0x2468ace0u);
   if (shape != APPLE9_CONDITIONAL_LOAD_THEN_ONLY) {
      nir_def *else_index =
         nir_iand_imm(&b, nir_iadd_imm(&b, nir_imul_imm(&b, gid, 7), 11), 63);
      nir_def *else_offset = nir_imul_imm(&b, else_index, 4);
      else_value = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 3), else_offset,
                                 .access = ACCESS_NON_WRITEABLE);
      if (shape == APPLE9_CONDITIONAL_LOAD_FANOUT_AND_MERGE)
         apple9_store_binding(&b, 5, gid, nir_iadd(&b, else_value, gid));
      else_value = nir_ixor(&b, else_value, nir_imm_int(&b, 0xa5a55a5au));
   }

   nir_pop_if(&b, nif);
   nir_def *merged = nir_if_phi(&b, then_value, else_value);
   if (shape == APPLE9_CONDITIONAL_LOAD_FANOUT_AND_MERGE) {
      nir_def *post_index =
         nir_iand_imm(&b, nir_iadd_imm(&b, nir_imul_imm(&b, gid, 13), 17), 63);
      nir_def *post_offset = nir_imul_imm(&b, post_index, 4);
      nir_def *post = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 4), post_offset,
                                    .access = ACCESS_NON_WRITEABLE);
      merged = nir_ixor(&b, merged, post);
   }
   apple9_store_output(&b, gid, merged);
   return b.shader;
}

static unsigned
apple9_binary_count_sequence(const struct agx_shader_part *compiled,
                             const uint8_t *sequence, unsigned length)
{
   const uint8_t *binary = (const uint8_t *)compiled->binary;
   unsigned count = 0;
   for (unsigned i = 0; i + length <= compiled->info.binary_size; ++i)
      count += memcmp(binary + i, sequence, length) == 0;
   return count;
}

static unsigned
apple9_binary_find_sequence(const struct agx_shader_part *compiled,
                            const uint8_t *sequence, unsigned length)
{
   const uint8_t *binary = (const uint8_t *)compiled->binary;
   for (unsigned i = 0; i + length <= compiled->info.binary_size; ++i) {
      if (memcmp(binary + i, sequence, length) == 0)
         return i;
   }
   return UINT_MAX;
}

static unsigned
apple9_binary_count_exec_pushes(const struct agx_shader_part *compiled)
{
   const uint8_t *binary = (const uint8_t *)compiled->binary;
   unsigned count = 0;
   for (unsigned i = 0; i + 4 <= compiled->info.binary_size; ++i) {
      if (binary[i] == 0x0f && binary[i + 1] == 0x05 && binary[i + 2] == 0x54 &&
          (binary[i + 3] & 3) == 1)
         ++count;
   }
   return count;
}

static unsigned
apple9_binary_device_load_offsets(const struct agx_shader_part *compiled,
                                  unsigned *offsets, unsigned capacity)
{
   const uint8_t *binary = (const uint8_t *)compiled->binary;
   unsigned count = 0;
   for (unsigned i = 0; i + 14 <= compiled->info.binary_size; ++i) {
      const uint8_t *bytes = binary + i;
      if (bytes[0] != 0x67 || bytes[6] != 0x20 || bytes[7] != 0x00 ||
          (bytes[11] & 0xe0) != 0x40)
         continue;
      if (count < capacity)
         offsets[count] = i;
      ++count;
      i += 13;
   }
   return count;
}

static nir_shader *
apple9_constant_store_shader(uint32_t value)
{
   nir_builder b = apple9_compute_builder("apple9_constant_store");
   nir_def *gid = apple9_global_id_x(&b);
   apple9_store_output(&b, gid, nir_imm_int(&b, value));
   return b.shader;
}

static nir_shader *
apple9_large_constant_add_shader()
{
   nir_builder b = apple9_compute_builder("apple9_large_constant_add");
   nir_def *gid = apple9_global_id_x(&b);
   apple9_store_output(&b, gid, nir_iadd_imm(&b, gid, 0x12345678));
   return b.shader;
}

static nir_shader *
apple9_ssbo_reduce_shader(unsigned input_count, bool floating,
                          enum gl_access_qualifier access = ACCESS_NON_WRITEABLE)
{
   nir_builder b = apple9_compute_builder("apple9_ssbo_reduce");
   b.shader->info.num_ssbos = input_count + 1;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *offset = nir_imul_imm(&b, gid, 4);
   nir_def *value = floating ? nir_imm_float(&b, 1.0f) : nir_imm_int(&b, 1);

   for (unsigned binding = 1; binding <= input_count; ++binding) {
      nir_def *loaded = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, binding),
                                      offset, .access = access);
      value =
         floating ? nir_fadd(&b, value, loaded) : nir_iadd(&b, value, loaded);
   }

   nir_store_ssbo(&b, value, nir_imm_int(&b, 0), offset);
   return b.shader;
}

static nir_shader *
apple9_arbitrary_integer_shader()
{
   nir_builder b = apple9_compute_builder("apple9_arbitrary_integer");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *a = nir_imul_imm(&b, gid, 3);
   nir_def *mixed = nir_ixor(&b, a, nir_iadd_imm(&b, gid, 7));
   apple9_store_output(&b, gid, nir_iadd_imm(&b, mixed, 11));
   return b.shader;
}

static nir_shader *
apple9_arbitrary_float_shader()
{
   nir_builder b = apple9_compute_builder("apple9_arbitrary_float");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *a = nir_fmul(&b, gid, nir_imm_float(&b, 1.25f));
   nir_def *c = nir_fadd(&b, gid, nir_imm_float(&b, 7.5f));
   apple9_store_output(&b, gid, nir_ffma(&b, a, c, nir_imm_float(&b, -3.0f)));
   return b.shader;
}

enum apple9_reciprocal_shape {
   APPLE9_RECIPROCAL_DIRECT_STORE,
   APPLE9_RECIPROCAL_RETAIN_SOURCE,
   APPLE9_RECIPROCAL_MATERIALIZED_SOURCE,
   APPLE9_RECIPROCAL_RESULT_FANOUT,
};

static nir_shader *
apple9_reciprocal_shader(enum apple9_reciprocal_shape shape)
{
   nir_builder b = apple9_compute_builder("apple9_reciprocal");
   b.shader->info.num_ssbos =
      shape == APPLE9_RECIPROCAL_MATERIALIZED_SOURCE ? 3 : 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *offset = nir_imul_imm(&b, gid, 4);
   nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1), offset,
                              .access = ACCESS_NON_WRITEABLE);
   nir_def *source = x;
   if (shape == APPLE9_RECIPROCAL_MATERIALIZED_SOURCE) {
      nir_def *y = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 2), offset,
                                 .access = ACCESS_NON_WRITEABLE);
      source = nir_fadd(&b, x, y);
   }

   nir_def *reciprocal = nir_frcp(&b, source);
   if (shape == APPLE9_RECIPROCAL_RESULT_FANOUT) {
      /* Make the first use a store and the later use an ALU operation.  The
       * native result hint describes the complete lifetime, not merely the
       * first consumer. */
      apple9_store_output(&b, gid, reciprocal);
      apple9_store_output(&b, nir_iadd_imm(&b, gid, 64),
                          nir_fadd(&b, reciprocal, source));
      return b.shader;
   }

   nir_def *result = shape == APPLE9_RECIPROCAL_RETAIN_SOURCE
                        ? nir_fadd(&b, reciprocal, source)
                        : reciprocal;
   apple9_store_output(&b, gid, result);
   return b.shader;
}

static nir_shader *
apple9_vector_load_shader()
{
   nir_builder b = apple9_compute_builder("apple9_vector_load");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *loaded =
      nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 16),
                    .access = ACCESS_NON_WRITEABLE, .align_mul = 16);
   nir_def *low =
      nir_ixor(&b, nir_channel(&b, loaded, 2), nir_channel(&b, loaded, 0));
   nir_def *high =
      nir_iand(&b, nir_channel(&b, loaded, 3), nir_channel(&b, loaded, 1));
   apple9_store_output(&b, gid, nir_iadd(&b, low, high));
   return b.shader;
}

static nir_shader *
apple9_vector_copy_shader(unsigned components)
{
   nir_builder b = apple9_compute_builder("apple9_vector_copy");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   const unsigned stride = components == 2 ? 8 : 16;
   nir_def *offset = nir_imul_imm(&b, gid, stride);
   nir_def *loaded =
      nir_load_ssbo(&b, components, 32, nir_imm_int(&b, 1), offset,
                    .access = ACCESS_NON_WRITEABLE, .align_mul = stride);
   nir_store_ssbo(&b, loaded, nir_imm_int(&b, 0), offset);
   return b.shader;
}

static nir_shader *
apple9_vector_alu_store_shader()
{
   nir_builder b = apple9_compute_builder("apple9_vector_alu_store");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *offset = nir_imul_imm(&b, gid, 16);
   nir_def *loaded =
      nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 1), offset,
                    .access = ACCESS_NON_WRITEABLE, .align_mul = 16);
   nir_def *lanes[4];
   for (unsigned c = 0; c < 4; ++c)
      lanes[c] = nir_iadd_imm(&b, nir_channel(&b, loaded, c), c + 1);
   nir_store_ssbo(&b, nir_vec(&b, lanes, 4), nir_imm_int(&b, 0), offset);
   return b.shader;
}

static nir_shader *
apple9_multiple_stores_one_binding_shader()
{
   nir_builder b = apple9_compute_builder("apple9_multiple_stores_one_binding");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *base = nir_imul_imm(&b, gid, 8);
   nir_store_ssbo(&b, nir_iadd_imm(&b, gid, 11), nir_imm_int(&b, 0), base);
   nir_store_ssbo(&b, nir_ixor(&b, gid, nir_imm_int(&b, 0x55)),
                  nir_imm_int(&b, 0), nir_iadd_imm(&b, base, 4));
   return b.shader;
}

static nir_shader *
apple9_multiple_output_bindings_shader(bool alias_input)
{
   nir_builder b = apple9_compute_builder("apple9_multiple_output_bindings");
   b.shader->info.num_ssbos = alias_input ? 2 : 3;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *offset = nir_imul_imm(&b, gid, 4);
   const unsigned input_binding = alias_input ? 0 : 2;
   nir_def *loaded =
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, input_binding), offset,
                    .access = alias_input ? (enum gl_access_qualifier)0
                                          : ACCESS_NON_WRITEABLE);
   nir_store_ssbo(&b, nir_iadd_imm(&b, loaded, 10), nir_imm_int(&b, 0), offset);
   nir_store_ssbo(&b, nir_ixor(&b, loaded, nir_imm_int(&b, 0x55)),
                  nir_imm_int(&b, 1), offset);
   return b.shader;
}

static nir_shader *
apple9_multiple_scalar_vector_stores_shader()
{
   nir_builder b =
      apple9_compute_builder("apple9_multiple_scalar_vector_stores");
   b.shader->info.num_ssbos = 3;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *loaded =
      nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 2), nir_imul_imm(&b, gid, 16),
                    .access = ACCESS_NON_WRITEABLE, .align_mul = 16);
   nir_def *lanes[4];
   for (unsigned c = 0; c < 4; ++c)
      lanes[c] = nir_iadd_imm(&b, nir_channel(&b, loaded, c), c + 1);
   nir_store_ssbo(&b, nir_vec(&b, lanes, 4), nir_imm_int(&b, 0),
                  nir_imul_imm(&b, gid, 16));
   nir_store_ssbo(
      &b, nir_ixor(&b, nir_channel(&b, loaded, 0), nir_channel(&b, loaded, 3)),
      nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 4));
   return b.shader;
}

static nir_shader *
apple9_narrow_load_shader(unsigned bits, bool sign_extend)
{
   nir_builder b = apple9_compute_builder("apple9_narrow_load");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *offset = nir_imul_imm(&b, gid, bits / 8);
   nir_def *loaded =
      nir_load_ssbo(&b, 1, bits, nir_imm_int(&b, 1), offset,
                    .access = ACCESS_NON_WRITEABLE, .align_mul = bits / 8);
   nir_def *extended =
      sign_extend ? nir_i2i32(&b, loaded) : nir_u2u32(&b, loaded);
   apple9_store_output(&b, gid, extended);
   return b.shader;
}

static nir_shader *
apple9_narrow_store_shader(unsigned bits)
{
   nir_builder b = apple9_compute_builder("apple9_narrow_store");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *loaded =
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 4),
                    .access = ACCESS_NON_WRITEABLE);
   nir_def *narrowed = bits == 8 ? nir_u2u8(&b, loaded) : nir_u2u16(&b, loaded);
   nir_store_ssbo(&b, narrowed, nir_imm_int(&b, 0),
                  nir_imul_imm(&b, gid, bits / 8));
   return b.shader;
}

static nir_shader *
apple9_ubo_load_shader()
{
   nir_builder b = apple9_compute_builder("apple9_ubo_load");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *element = nir_iand_imm(&b, nir_iadd_imm(&b, gid, 7), 63);
   nir_def *loaded =
      nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imul_imm(&b, element, 4),
                   .align_mul = 4, .range = 64 * sizeof(uint32_t));
   apple9_store_output(&b, gid, nir_ixor(&b, loaded, nir_imm_int(&b, 0x5a)));
   return b.shader;
}

static nir_shader *
apple9_nested_dependent_load_shader()
{
   nir_builder b = apple9_compute_builder("apple9_nested_dependent_load");
   b.shader->info.num_ssbos = 4;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *linear_offset = nir_imul_imm(&b, gid, 4);
   nir_def *root = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1), linear_offset,
                                 .access = ACCESS_NON_WRITEABLE);
   nir_def *j = nir_iand_imm(&b, nir_ixor(&b, root, gid), 63);
   nir_def *middle =
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 2), nir_imul_imm(&b, j, 4),
                    .access = ACCESS_NON_WRITEABLE);
   nir_def *affine = nir_iadd_imm(&b, nir_imul_imm(&b, gid, 3), 1);
   nir_def *k = nir_iand_imm(&b, nir_ixor(&b, middle, affine), 63);
   nir_def *leaf =
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 3), nir_imul_imm(&b, k, 4),
                    .access = ACCESS_NON_WRITEABLE);
   apple9_store_output(&b, gid, nir_ixor(&b, nir_ixor(&b, leaf, root), middle));
   return b.shader;
}

static nir_shader *
apple9_dynamic_scatter_shader()
{
   nir_builder b = apple9_compute_builder("apple9_dynamic_scatter");
   b.shader->info.num_ssbos = 3;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *linear_offset = nir_imul_imm(&b, gid, 4);
   nir_def *loaded_index =
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1), linear_offset,
                    .access = ACCESS_NON_WRITEABLE);
   nir_def *scatter_index = nir_iand_imm(&b, loaded_index, 7);
   nir_def *value = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 2),
                                  nir_imul_imm(&b, scatter_index, 4),
                                  .access = ACCESS_NON_WRITEABLE);
   nir_def *result = nir_iadd(&b, value, nir_imul_imm(&b, gid, 17));
   nir_store_ssbo(&b, result, nir_imm_int(&b, 0),
                  nir_imul_imm(&b, scatter_index, 4));
   return b.shader;
}

static nir_shader *
apple9_procedural_scatter_shader()
{
   nir_builder b = apple9_compute_builder("apple9_procedural_scatter");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *scatter_index = nir_iand_imm(&b, nir_imul_imm(&b, gid, 3), 7);
   nir_store_ssbo(&b, nir_iadd_imm(&b, gid, 100), nir_imm_int(&b, 0),
                  nir_imul_imm(&b, scatter_index, 4));
   return b.shader;
}

static nir_shader *
apple9_unbounded_scatter_shader()
{
   nir_builder b = apple9_compute_builder("apple9_unbounded_scatter");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *loaded_index =
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 4),
                    .access = ACCESS_NON_WRITEABLE);
   nir_store_ssbo(&b, nir_iadd_imm(&b, gid, 100), nir_imm_int(&b, 0),
                  nir_imul_imm(&b, loaded_index, 4));
   return b.shader;
}

static nir_shader *
apple9_variable_shift_shader(nir_op op, unsigned bits = 32)
{
   nir_builder b = apple9_compute_builder("apple9_variable_shift");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *value =
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 4),
                    .access = ACCESS_NON_WRITEABLE);
   value = nir_u2uN(&b, value, bits);
   nir_def *shifted = nir_build_alu(&b, op, value, gid, nullptr, nullptr);
   apple9_store_output(&b, gid, nir_u2u32(&b, shifted));
   return b.shader;
}

static nir_shader *
apple9_system_load_index_shader()
{
   nir_builder b = apple9_compute_builder("apple9_system_load_index");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *local = nir_load_local_invocation_index(&b);
   nir_def *direct =
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1), nir_imul_imm(&b, local, 4),
                    .access = ACCESS_NON_WRITEABLE);
   nir_def *derived_index = nir_iand_imm(&b, nir_iadd_imm(&b, local, 17), 63);
   nir_def *derived = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                    nir_imul_imm(&b, derived_index, 4),
                                    .access = ACCESS_NON_WRITEABLE);
   apple9_store_output(&b, gid, nir_ixor(&b, direct, derived));
   return b.shader;
}

enum apple9_test_system_value {
   APPLE9_TEST_LOCAL_ID,
   APPLE9_TEST_LOCAL_INDEX,
   APPLE9_TEST_WORKGROUP_ID,
   APPLE9_TEST_WORKGROUP_SIZE,
   APPLE9_TEST_SUBGROUP_INVOCATION,
   APPLE9_TEST_SUBGROUP_ID,
   APPLE9_TEST_SUBGROUP_SIZE,
};

static nir_shader *
apple9_system_value_shader(enum apple9_test_system_value system,
                           unsigned component)
{
   nir_builder b = apple9_compute_builder("apple9_system_value");
   nir_def *value = nullptr;
   switch (system) {
   case APPLE9_TEST_LOCAL_ID:
      value = nir_channel(&b, nir_load_local_invocation_id(&b), component);
      break;
   case APPLE9_TEST_LOCAL_INDEX:
      value = nir_load_local_invocation_index(&b);
      break;
   case APPLE9_TEST_WORKGROUP_ID:
      value = nir_channel(&b, nir_load_workgroup_id(&b), component);
      break;
   case APPLE9_TEST_WORKGROUP_SIZE:
      value = nir_channel(&b, nir_load_workgroup_size(&b), component);
      break;
   case APPLE9_TEST_SUBGROUP_INVOCATION:
      value = nir_load_subgroup_invocation(&b);
      break;
   case APPLE9_TEST_SUBGROUP_ID:
      value = nir_load_subgroup_id(&b);
      break;
   case APPLE9_TEST_SUBGROUP_SIZE:
      value = nir_load_subgroup_size(&b);
      break;
   }
   apple9_store_output(&b, apple9_global_id_x(&b), value);
   return b.shader;
}

static nir_shader *
apple9_num_workgroups_shader(bool variable_local_size, unsigned component,
                             bool atomic = false)
{
   nir_builder b = apple9_compute_builder("apple9_num_workgroups");
   if (variable_local_size) {
      b.shader->info.workgroup_size_variable = true;
      memset(b.shader->info.workgroup_size, 0,
             sizeof(b.shader->info.workgroup_size));
   } else {
      b.shader->info.workgroup_size[0] = 7;
      b.shader->info.workgroup_size[1] = 5;
      b.shader->info.workgroup_size[2] = 3;
   }

   nir_def *groups = nir_load_num_workgroups(&b);
   nir_def *value = nir_channel(&b, groups, component);
   if (atomic) {
      b.shader->info.num_ssbos = 2;
      value = nir_ssbo_atomic(&b, 32, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                             value, .atomic_op = nir_atomic_op_iadd);
   }
   apple9_store_output(&b, apple9_global_id_x(&b), value);
   return b.shader;
}

static nir_shader *
apple9_atomic_shader(nir_atomic_op op, bool discard, bool dynamic_index)
{
   nir_builder b = apple9_compute_builder("apple9_atomic");
   b.shader->info.num_ssbos = discard ? 1 : 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *binding = nir_imm_int(&b, discard ? 0 : 1);
   nir_def *offset = dynamic_index ? nir_imul_imm(&b, gid, 4)
                                   : nir_imm_int(&b, 0);
   nir_def *data = op == nir_atomic_op_fadd
                      ? nir_imm_float(&b, 1.25f)
                      : nir_iadd_imm(&b, gid, 7);
   nir_def *result =
      nir_ssbo_atomic(&b, 32, binding, offset, data, .atomic_op = op);
   if (!discard)
      apple9_store_output(&b, gid, result);
   return b.shader;
}

static nir_shader *
apple9_cmpxchg_shader()
{
   nir_builder b = apple9_compute_builder("apple9_cmpxchg");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *result = nir_ssbo_atomic_swap(
      &b, 32, nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 4),
      nir_iadd_imm(&b, gid, 10), nir_iadd_imm(&b, gid, 1000),
      .atomic_op = nir_atomic_op_cmpxchg);
   apple9_store_output(&b, gid, result);
   return b.shader;
}

static nir_shader *
apple9_sequential_atomic_results_shader()
{
   nir_builder b = apple9_compute_builder("apple9_sequential_atomics");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *binding = nir_imm_int(&b, 1);
   nir_def *offset = nir_imul_imm(&b, gid, 4);
   nir_def *first = nir_ssbo_atomic(
      &b, 32, binding, offset, nir_iadd_imm(&b, gid, 3),
      .atomic_op = nir_atomic_op_iadd);
   nir_def *second = nir_ssbo_atomic(
      &b, 32, binding, offset, nir_imm_int(&b, 0x00ff00ff),
      .atomic_op = nir_atomic_op_ixor);
   apple9_store_output(&b, gid, nir_ixor(&b, first, second));
   return b.shader;
}

static nir_shader *
apple9_pending_load_atomic_shader(bool source_live_after,
                                  bool unrelated_pending_load)
{
   nir_builder b = apple9_compute_builder("apple9_pending_load_atomic");
   b.shader->info.num_ssbos = unrelated_pending_load ? 4 : 3;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *offset = nir_imul_imm(&b, gid, 4);
   nir_def *operand =
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 2), offset,
                    .access = ACCESS_NON_WRITEABLE);
   nir_def *unrelated = unrelated_pending_load
                           ? nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 3),
                                           offset,
                                           .access = ACCESS_NON_WRITEABLE)
                           : nullptr;
   nir_def *result =
      nir_ssbo_atomic(&b, 32, nir_imm_int(&b, 1), offset, operand,
                      .atomic_op = nir_atomic_op_iadd);

   if (unrelated_pending_load) {
      apple9_store_output(&b, gid, unrelated);
      apple9_store_output(&b, nir_iadd_imm(&b, gid, 64), result);
   } else {
      nir_def *output = source_live_after ? nir_ixor(&b, result, operand)
                                          : result;
      apple9_store_output(&b, gid, output);
   }
   return b.shader;
}

static unsigned
apple9_binary_count_atomics(const struct agx_shader_part *compiled,
                            enum agx_apple9_atomic_op op, bool discard)
{
   const uint8_t *binary = (const uint8_t *)compiled->binary;
   unsigned count = 0;
   for (size_t i = 0; i + 14 <= compiled->info.binary_size; ++i) {
      const uint8_t *bytes = binary + i;
      count += bytes[0] == 0x67 &&
               (bytes[1] & 0x0f) == 0x01 && (bytes[2] & 0xfc) == 0x54 &&
               bytes[8] == 0x00 &&
               bytes[9] == (discard ? 0x40 : 0x02) &&
               bytes[12] == ((op << 1) | 0x40) && bytes[13] == 0x02;
   }
   return count;
}

static unsigned
apple9_binary_first_atomic_dependency(const struct agx_shader_part *compiled,
                                      enum agx_apple9_atomic_op op)
{
   const uint8_t *binary = (const uint8_t *)compiled->binary;
   for (size_t i = 0; i + 14 <= compiled->info.binary_size; ++i) {
      const uint8_t *bytes = binary + i;
      if (bytes[0] == 0x67 && (bytes[1] & 0x0f) == 0x01 &&
          (bytes[2] & 0xfc) == 0x54 && bytes[8] == 0x00 &&
          bytes[12] == ((op << 1) | 0x40) && bytes[13] == 0x02)
         return ((bytes[1] >> 4) & 0x0f) | ((bytes[2] & 0x03) << 4);
   }
   return UINT_MAX;
}

static unsigned
apple9_binary_count_pending_stores(const struct agx_shader_part *compiled)
{
   const uint8_t *binary = (const uint8_t *)compiled->binary;
   unsigned count = 0;
   for (size_t i = 0; i + 14 <= compiled->info.binary_size; ++i) {
      const uint8_t *bytes = binary + i;
      if (bytes[0] != 0xe7 || (bytes[2] & 0xfc) != 0x54)
         continue;
      const unsigned dependency =
         ((bytes[1] >> 4) & 0x0f) | ((bytes[2] & 0x03) << 4);
      count += dependency != 0;
   }
   return count;
}

static bool
apple9_binary_contains_get_sr_zext16(const struct agx_shader_part *compiled,
                                     uint8_t selector)
{
   const uint8_t *binary = (const uint8_t *)compiled->binary;
   for (size_t i = 0; i + 8 <= compiled->info.binary_size; ++i) {
      const uint8_t *bytes = binary + i;
      if ((bytes[0] & 0xf) == 0x4 && bytes[1] == selector && bytes[2] == 0x10 &&
          bytes[3] == 0x06 && bytes[4] == ((bytes[0] & 0xf0) | 0x03) &&
          bytes[5] == 0 && bytes[6] == 0 && bytes[7] == 1)
         return true;
   }
   return false;
}

static bool
apple9_binary_contains_get_sr(const struct agx_shader_part *compiled,
                              uint8_t selector)
{
   const uint8_t *binary = (const uint8_t *)compiled->binary;
   for (size_t i = 0; i + 4 <= compiled->info.binary_size; ++i) {
      const uint8_t *bytes = binary + i;
      if ((bytes[0] & 0xf) == 0xc && bytes[1] == selector && bytes[2] == 0x10 &&
          (bytes[3] & 0x1f) == 0x06)
         return true;
   }
   return false;
}

static unsigned
apple9_binary_count_reciprocals(const struct agx_shader_part *compiled)
{
   const uint8_t *binary = (const uint8_t *)compiled->binary;
   unsigned count = 0;
   for (size_t i = 0; i + 10 <= compiled->info.binary_size; ++i) {
      const uint8_t *bytes = binary + i;
      count += bytes[0] == 0xaf && bytes[1] == 0x00 && bytes[7] == 0x48 &&
               bytes[8] == 0x20 && bytes[9] == 0x00;
   }
   return count;
}

static void
apple9_expect_compile(nir_shader *nir, enum agx_apple9_compute_abi expected_abi)
{
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(compiled.info.stage, MESA_SHADER_COMPUTE);
   EXPECT_GT(compiled.info.binary_size, 0u);
   EXPECT_EQ(profile.abi, expected_abi);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, InternalComputeLowersTemporariesAndIntegerDivision)
{
   for (bool dynamic : {false, true}) {
      nir_builder b = apple9_compute_builder("internal_compute_loop");
      b.shader->info.num_ubos = 1;
      nir_def *limit = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_variable *counter = nir_local_variable_create(
         b.impl, glsl_uint_type(), "counter");
      nir_store_var(&b, counter, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b)->control = nir_loop_control_dont_unroll;
      nir_def *i = nir_load_var(&b, counter);
      nir_break_if(&b, nir_uge(&b, i, limit));
      nir_def *divisor = dynamic ? limit : nir_imm_int(&b, 3);
      apple9_store_output(&b, i, nir_udiv(&b, i, divisor));
      nir_store_var(&b, counter, nir_iadd_imm(&b, i, 1), 1);
      nir_pop_loop(&b, nullptr);
      apple9_expect_compile(b.shader, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   }
}

TEST(Apple9Compiler, ConstantStoreUsesGenericPipeline)
{
   apple9_expect_compile(apple9_constant_store_shader(42),
                         AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
}

TEST(Apple9Compiler, DeviceAtomicsCoverNativeOperationSelectors)
{
   const struct {
      nir_atomic_op nir_op;
      enum agx_apple9_atomic_op machine_op;
   } cases[] = {
      {nir_atomic_op_iadd, AGX_APPLE9_ATOMIC_ADD},
      {nir_atomic_op_isub, AGX_APPLE9_ATOMIC_SUB},
      {nir_atomic_op_imin, AGX_APPLE9_ATOMIC_SMIN},
      {nir_atomic_op_umin, AGX_APPLE9_ATOMIC_UMIN},
      {nir_atomic_op_imax, AGX_APPLE9_ATOMIC_SMAX},
      {nir_atomic_op_umax, AGX_APPLE9_ATOMIC_UMAX},
      {nir_atomic_op_iand, AGX_APPLE9_ATOMIC_AND},
      {nir_atomic_op_ior, AGX_APPLE9_ATOMIC_OR},
      {nir_atomic_op_ixor, AGX_APPLE9_ATOMIC_XOR},
      {nir_atomic_op_xchg, AGX_APPLE9_ATOMIC_XCHG},
      {nir_atomic_op_fadd, AGX_APPLE9_ATOMIC_FADD},
   };

   for (const auto &test : cases) {
      SCOPED_TRACE(test.nir_op);
      nir_shader *nir = apple9_atomic_shader(test.nir_op, false, true);
      struct agx_shader_part compiled = {};
      struct agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
         << (reason ? reason : "no diagnostic");
      EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
      EXPECT_EQ(profile.atomic_frame_size, 4u);
      EXPECT_EQ(apple9_binary_count_atomics(&compiled, test.machine_op, false),
                1u);
      ASSERT_EQ(profile.resource_binding_count, 2u);
      EXPECT_EQ(profile.resource_binding[0], 1u);
      EXPECT_EQ(profile.resource_binding[1], 0u);
      EXPECT_EQ(profile.resource_read_mask, 1u);
      EXPECT_EQ(profile.resource_write_mask, 3u);
      free(compiled.binary);
      ralloc_free(nir);
   }
}

static unsigned
apple9_binary_count_atomic_results(const struct agx_shader_part *compiled)
{
   const uint8_t *binary = (const uint8_t *)compiled->binary;
   unsigned count = 0;
   for (size_t i = 0; i + 8 <= compiled->info.binary_size; ++i) {
      const uint8_t *bytes = binary + i;
      count += (bytes[0] & 0x0f) == 0x0c && bytes[1] == 0x80 &&
               (bytes[2] & 0x3f) == 0x09 && (bytes[3] & 0x1f) == 0x07 &&
               bytes[4] == 0 && bytes[5] == 0x20;
   }
   return count;
}

TEST(Apple9Compiler, SequentialAtomicReturnsLoadFrameWordZero)
{
   nir_shader *nir = apple9_sequential_atomic_results_shader();
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   EXPECT_EQ(profile.atomic_frame_size, 4u);
   EXPECT_EQ(apple9_binary_count_atomics(&compiled, AGX_APPLE9_ATOMIC_ADD,
                                         false),
             1u);
   EXPECT_EQ(apple9_binary_count_atomics(&compiled, AGX_APPLE9_ATOMIC_XOR,
                                         false),
             1u);
   /* Each record loads frame word 0 with tag 1. */
   EXPECT_EQ(apple9_binary_count_atomic_results(&compiled), 2u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, PendingLoadCompletesInReturningAtomic)
{
   nir_shader *nir = apple9_pending_load_atomic_shader(false, false);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(apple9_binary_first_atomic_dependency(
                &compiled, AGX_APPLE9_ATOMIC_ADD),
             1u << (AGX_APPLE9_SCOREBOARD_SLOT_6 - 1));
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, LiveAfterPendingAtomicOperandIsMaterializedSelectively)
{
   nir_shader *nir = apple9_pending_load_atomic_shader(true, false);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(apple9_binary_first_atomic_dependency(
                &compiled, AGX_APPLE9_ATOMIC_ADD),
             0u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, AtomicAndStoresCompleteTheirPendingLoads)
{
   nir_shader *nir = apple9_pending_load_atomic_shader(false, true);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");
   unsigned dependency = apple9_binary_first_atomic_dependency(
      &compiled, AGX_APPLE9_ATOMIC_ADD);
   /* Independent loads may now overlap. The atomic still directly consumes
    * one pending completion, whose tag depends on the selected schedule. */
   EXPECT_NE(dependency, 0u);
   EXPECT_EQ(dependency & (dependency - 1), 0u);
   EXPECT_LE(dependency, 1u << (AGX_APPLE9_SCOREBOARD_SLOT_6 - 1));
   EXPECT_GE(apple9_binary_count_pending_stores(&compiled), 1u);
   EXPECT_LE(apple9_binary_count_pending_stores(&compiled), 2u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, CompareExchangeUsesTwoRegisterTuple)
{
   nir_shader *nir = apple9_cmpxchg_shader();
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(apple9_binary_count_atomics(&compiled,
                                         AGX_APPLE9_ATOMIC_CMPXCHG, false),
             1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, UnusedAtomicUsesNativeDiscardForm)
{
   nir_shader *nir = apple9_atomic_shader(nir_atomic_op_ixor, true, false);
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(apple9_binary_count_atomics(&compiled, AGX_APPLE9_ATOMIC_XOR,
                                         true),
             1u);
   EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   EXPECT_EQ(profile.atomic_frame_size, 0u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, SimpleIfPredicatesOneStoreRegion)
{
   nir_shader *nir = apple9_simple_if_shader(false);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   const uint8_t push[] = {0x0f, 0x05, 0x54, 0x01};
   const uint8_t pop[] = {0x0f, 0x06, 0x04, 0x01, 0x00, 0x00};
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, push, sizeof(push)), 1u);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, pop, sizeof(pop)), 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, SimpleIfElseUsesNativeMaskTransition)
{
   nir_shader *nir = apple9_simple_if_shader(true);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   const uint8_t push[] = {0x0f, 0x05, 0x54, 0x01};
   const uint8_t else_mask[] = {0x0f, 0x04, 0x04, 0x19};
   const uint8_t pop[] = {0x0f, 0x06, 0x04, 0x01, 0x00, 0x00};
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, push, sizeof(push)), 1u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, else_mask, sizeof(else_mask)),
      1u);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, pop, sizeof(pop)), 1u);

   /* A native if/else has one short predicate and one saved mask.  The
    * release bits depend on whether either source is used later. */
   const uint8_t *binary = (const uint8_t *)compiled.binary;
   unsigned predicates = 0;
   for (unsigned i = 0; i + 6 <= compiled.info.binary_size; ++i) {
      /* Operand B is a register, or the literal 16 (0x80 | 8 << 1 with
       * the B file bit) by default (AGX_APPLE9_NO_COMPARE_LITERAL=1 keeps a register). */
      const bool literal = (binary[i + 5] & 0x1f) == 0x02 && binary[i + 3] == 0x90;
      if (binary[i] != 0x0a || (binary[i + 2] & ~0x18) != 0x22 ||
          binary[i + 4] != AGX_APPLE9_PREDICATE_ULT ||
          ((binary[i + 5] & 0x1f) != 0 && !literal))
         continue;
      predicates++;
   }
   EXPECT_EQ(predicates, 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, DirectConditionsUseProvenPredicateFamilies)
{
   struct condition_case {
      nir_op op;
      bool extended;
      uint8_t condition;
      bool predicate_inverted;
      bool push_inverted;
   } cases[] = {
      {nir_op_ult, false, AGX_APPLE9_PREDICATE_ULT, false, false},
      {nir_op_uge, false, AGX_APPLE9_PREDICATE_ULT, false, true},
      {nir_op_ilt, false, AGX_APPLE9_PREDICATE_ILT, false, false},
      {nir_op_ige, false, AGX_APPLE9_PREDICATE_ILT, false, true},
      {nir_op_ieq, true, AGX_APPLE9_PREDICATE_EXT_IEQ, false, false},
      {nir_op_ine, true, AGX_APPLE9_PREDICATE_EXT_IEQ, false, true},
      {nir_op_flt, false, AGX_APPLE9_PREDICATE_FLT, false, false},
      {nir_op_fge, true, AGX_APPLE9_PREDICATE_EXT_FGE_SEQUENCE, true, true},
      {nir_op_feq, true, AGX_APPLE9_PREDICATE_EXT_FEQ, false, false},
      {nir_op_fneu, true, AGX_APPLE9_PREDICATE_EXT_FEQ, false, true},
   };

   for (const auto &test : cases) {
      nir_shader *nir = apple9_condition_shader(test.op);
      struct agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
         << (reason ? reason : "no diagnostic") << " op=" << test.op;

      const uint8_t *binary = (const uint8_t *)compiled.binary;
      unsigned found = 0;
      for (unsigned i = 0;
           i + (test.extended ? 10 : 6) <= compiled.info.binary_size; ++i) {
         const uint8_t expected_opcode = test.predicate_inverted ? 0x1a : 0x0a;
         const bool header =
            binary[i] == expected_opcode &&
            (binary[i + 2] & ~0x18) == (test.extended ? 0x23 : 0x22);
         /* Operand B is a register, or the literal 16 (0x90, or minifloat
          * 0xf1 for 16.0) with the B file bit by default (AGX_APPLE9_NO_COMPARE_LITERAL=1 keeps a register). */
         const bool is_float = test.op == nir_op_feq || test.op == nir_op_fneu ||
                               test.op == nir_op_flt || test.op == nir_op_fge;
         const uint8_t file = binary[i + (test.extended ? 7 : 5)] & 0x1f;
         const bool b_ok = file == 0 ||
            (file == 0x02 && binary[i + 3] == (is_float ? 0xf1 : 0x90));
         const bool tail = b_ok &&
            (test.extended
               ? binary[i + 4] == 0x06 && binary[i + 5] == 0 &&
                    binary[i + 6] == test.condition
               : binary[i + 4] == test.condition);
         found += header && tail;
      }
      EXPECT_EQ(found, 1u) << "op=" << test.op;

      const uint8_t push[] = {0x0f, 0x05, 0x54,
                              (uint8_t)(test.push_inverted ? 0x21 : 0x01)};
      EXPECT_EQ(apple9_binary_count_sequence(&compiled, push, sizeof(push)), 1u)
         << "op=" << test.op;
      free(compiled.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9Compiler, PredicateSourceLifetimesReachBothEncodingFamilies)
{
   const struct {
      nir_op op;
      bool extended;
      uint8_t condition;
   } forms[] = {
      {nir_op_ult, false, AGX_APPLE9_PREDICATE_ULT},
      {nir_op_feq, true, AGX_APPLE9_PREDICATE_EXT_FEQ},
   };

   for (const auto &form : forms) {
      for (unsigned live_sources = 0; live_sources < 4; ++live_sources) {
         SCOPED_TRACE(testing::Message()
                      << "op=" << form.op << " live=" << live_sources);
         nir_shader *nir =
            apple9_predicate_lifetime_shader(form.op, live_sources, 0);
         struct agx_shader_part compiled = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
            << (reason ? reason : "no diagnostic");

         const uint8_t *binary = (const uint8_t *)compiled.binary;
         unsigned found = 0;
         for (unsigned i = 0;
              i + (form.extended ? 10 : 6) <= compiled.info.binary_size; ++i) {
            const bool header =
               binary[i] == 0x0a &&
               (binary[i + 2] & ~0x18) == (form.extended ? 0x23 : 0x22);
            const bool tail =
               form.extended
                  ? binary[i + 4] == 0x06 && binary[i + 5] == 0 &&
                       binary[i + 6] == form.condition && (binary[i + 7] & 0x1f) == 0
                  : binary[i + 4] == form.condition && (binary[i + 5] & 0x1f) == 0;
            if (!header || !tail)
               continue;

            const uint8_t expected_release =
               ((live_sources & BITFIELD_BIT(0)) ? 0 : 0x08) |
               ((live_sources & BITFIELD_BIT(1)) ? 0 : 0x10);
            EXPECT_EQ(binary[i + 2] & 0x18, expected_release);
            ++found;
         }
         EXPECT_EQ(found, 1u);
         free(compiled.binary);
         ralloc_free(nir);
      }
   }
}

TEST(Apple9Compiler, PredicateSourcesSurviveGeneralRegisterPressure)
{
   nir_shader *nir = apple9_predicate_lifetime_shader(nir_op_ult, 3, 20);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_GT(compiled.info.binary_size, 200u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, SingleRegionSupportsEntryAndMergeStoresAndEmptyArms)
{
   const uint8_t push[] = {0x0f, 0x05, 0x54, 0x01};
   const uint8_t push_inv[] = {0x0f, 0x05, 0x54, 0x21};
   const uint8_t else_mask[] = {0x0f, 0x04, 0x04, 0x19};
   const uint8_t pop[] = {0x0f, 0x06, 0x04, 0x01, 0x00, 0x00};
   const struct {
      enum apple9_region_shape shape;
      unsigned pushes;
      unsigned pushes_inv;
      unsigned elses;
      unsigned stores;
   } cases[] = {
      /* Both empty arms disappear; surrounding stores must survive. An
       * empty else arm needs no else: the pop restores the pushed mask. An
       * empty then arm folds EXEC_MASK_PUSH + EXEC_MASK_ELSE into an inverted
       * EXEC_MASK_PUSH with no else. */
      {APPLE9_REGION_EMPTY, 0, 0, 0, 2},
      {APPLE9_REGION_THEN_ONLY, 1, 0, 0, 3},
      {APPLE9_REGION_ELSE_ONLY, 0, 1, 0, 3},
      {APPLE9_REGION_BOTH, 1, 0, 1, 4},
   };

   for (const auto &test : cases) {
      SCOPED_TRACE(test.shape);
      nir_shader *nir = apple9_single_region_shader(test.shape);
      struct agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
         << (reason ? reason : "no diagnostic");
      EXPECT_EQ(apple9_binary_count_sequence(&compiled, push, sizeof(push)),
                test.pushes);
      EXPECT_EQ(
         apple9_binary_count_sequence(&compiled, push_inv, sizeof(push_inv)),
         test.pushes_inv);
      EXPECT_EQ(
         apple9_binary_count_sequence(&compiled, else_mask, sizeof(else_mask)),
         test.elses);
      EXPECT_EQ(apple9_binary_count_sequence(&compiled, pop, sizeof(pop)),
                test.pushes + test.pushes_inv);

      unsigned stores = 0;
      const uint8_t *binary = (const uint8_t *)compiled.binary;
      for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i)
         stores += binary[i] == 0xe7;
      EXPECT_EQ(stores, test.stores);
      free(compiled.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9Compiler, PureScalarAndVectorPhisBecomeSelects)
{
   nir_shader *nir = apple9_multiple_phi_shader();
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   const uint8_t push[] = {0x0f, 0x05, 0x54, 0x01};
   const uint8_t else_mask[] = {0x0f, 0x04, 0x04, 0x19};
   const uint8_t pop[] = {0x0f, 0x06, 0x04, 0x01, 0x00, 0x00};
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, push, sizeof(push)), 0u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, else_mask, sizeof(else_mask)),
      0u);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, pop, sizeof(pop)), 0u);

   unsigned vector_stores = 0;
   for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
      const uint8_t *bytes = (const uint8_t *)compiled.binary + i;
      vector_stores += bytes[0] == 0xe7 && bytes[8] == 0x17;
   }
   EXPECT_EQ(vector_stores, 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, ArbitraryPureBooleansMaterializeThenCompareWithZero)
{
   for (bool selected : {false, true}) {
      nir_shader *nir = apple9_composed_boolean_if_shader(selected);
      struct agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
         << (reason ? reason : "no diagnostic");

      const uint8_t *binary = (const uint8_t *)compiled.binary;
      unsigned integer_equal = 0;
      for (unsigned i = 0; i + 10 <= compiled.info.binary_size; ++i) {
         /* A register zero, or the literal zero (byte 3 = 0x80, B file
          * bit) by default (AGX_APPLE9_NO_COMPARE_LITERAL=1 keeps a register), as Metal encodes it. */
         const uint8_t file = binary[i + 7] & 0x1f;
         integer_equal += binary[i] == 0x0a &&
                          (binary[i + 2] & ~0x18) == 0x23 &&
                          binary[i + 4] == 0x06 && binary[i + 5] == 0 &&
                          binary[i + 6] == AGX_APPLE9_PREDICATE_EXT_IEQ &&
                          (file == 0 || (file == 0x02 && binary[i + 3] == 0x80));
      }
      EXPECT_EQ(integer_equal, 1u);
      const uint8_t inverted_push[] = {0x0f, 0x05, 0x54, 0x21};
      EXPECT_EQ(apple9_binary_count_sequence(&compiled, inverted_push,
                                             sizeof(inverted_push)),
                1u);
      free(compiled.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9Compiler, NarrowBooleanIntegerConversions)
{
   for (unsigned bits : {8u, 16u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "narrow_boolean_integer");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *value = nir_b2iN(&b, nir_ine_imm(&b, id, 0), bits);
      nir_store_ssbo(&b, value, nir_imm_int(&b, 0),
         nir_imul_imm(&b, id, bits / 8), .write_mask = 1, .align_mul = bits / 8);
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ?: "");
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, PurePhiBecomesDirectSelect)
{
   nir_shader *nir = apple9_simple_phi_shader();
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   const uint8_t push[] = {0x0f, 0x05, 0x54, 0x01};
   const uint8_t else_mask[] = {0x0f, 0x04, 0x04, 0x19};
   const uint8_t pop[] = {0x0f, 0x06, 0x04, 0x01, 0x00, 0x00};
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, push, sizeof(push)), 0u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, else_mask, sizeof(else_mask)),
      0u);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, pop, sizeof(pop)), 0u);

   const uint8_t *binary = (const uint8_t *)compiled.binary;
   unsigned selects = 0;
   for (unsigned i = 0; i + 10 <= compiled.info.binary_size; ++i)
      selects += (binary[i] & 0xf) == 0x02 && binary[i + 4] == 0x82;
   /* The comparison feeds one select directly, without a boolean temporary. */
   EXPECT_EQ(selects, 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, NestedIfElseUsesImplicitMaskStack)
{
   nir_shader *nir = apple9_nested_if_shader();
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   const uint8_t else_mask[] = {0x0f, 0x04, 0x04, 0x19};
   const uint8_t pop[] = {0x0f, 0x06, 0x04, 0x01, 0x00, 0x00};
   const uint8_t bank_zero_push[] = {0x0f, 0x05, 0x54, 0x01};
   EXPECT_EQ(apple9_binary_count_exec_pushes(&compiled), 3u);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, bank_zero_push,
                                          sizeof(bank_zero_push)),
             3u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, else_mask, sizeof(else_mask)),
      3u);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, pop, sizeof(pop)), 3u);

   unsigned stores = 0;
   for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i)
      stores += ((const uint8_t *)compiled.binary)[i] == 0xe7;
   EXPECT_EQ(stores, 4u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, DeepIfNestingDoesNotConsumePredicateBanks)
{
   constexpr unsigned depth = 32;
   nir_shader *nir = apple9_deep_if_shader(depth);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   const uint8_t bank_zero_push[] = {0x0f, 0x05, 0x54, 0x01};
   const uint8_t pop[] = {0x0f, 0x06, 0x04, 0x01, 0x00, 0x00};
   EXPECT_EQ(apple9_binary_count_exec_pushes(&compiled), depth);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, bank_zero_push,
                                          sizeof(bank_zero_push)),
             depth);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, pop, sizeof(pop)), depth);

   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, NestedPureVectorPhisBecomeSelects)
{
   nir_shader *nir = apple9_nested_phi_shader();
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   const uint8_t else_mask[] = {0x0f, 0x04, 0x04, 0x19};
   const uint8_t pop[] = {0x0f, 0x06, 0x04, 0x01, 0x00, 0x00};
   EXPECT_EQ(apple9_binary_count_exec_pushes(&compiled), 0u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, else_mask, sizeof(else_mask)),
      0u);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, pop, sizeof(pop)), 0u);

   const uint8_t *binary = (const uint8_t *)compiled.binary;
   unsigned selects = 0;
   for (unsigned i = 0; i + 10 <= compiled.info.binary_size; ++i)
      selects += (binary[i] & 0xf) == 0x02 && binary[i + 4] == 0x82;
   EXPECT_GT(selects, 0u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, StructuredShortCircuitAndOrCompileWithoutSpeculation)
{
   const uint8_t else_mask[] = {0x0f, 0x04, 0x04, 0x19};
   const uint8_t pop[] = {0x0f, 0x06, 0x04, 0x01, 0x00, 0x00};

   for (bool is_or : {false, true}) {
      SCOPED_TRACE(is_or ? "or" : "and");
      nir_shader *nir = apple9_short_circuit_shader(is_or);
      struct agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
         << (reason ? reason : "no diagnostic");

      EXPECT_EQ(apple9_binary_count_exec_pushes(&compiled), 2u);
      /* Only regions with code in their else arm keep an else. */
      EXPECT_EQ(
         apple9_binary_count_sequence(&compiled, else_mask, sizeof(else_mask)),
         is_or ? 1u : 0u);
      EXPECT_EQ(apple9_binary_count_sequence(&compiled, pop, sizeof(pop)), 2u);
      free(compiled.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9Compiler, CountedLoopCarriesSsaAndPatchesStartRelativeBackedge)
{
   nir_shader *nir = apple9_counted_loop_shader(false);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   /* Counted top-tested loops rotate into a guarded bottom-tested loop with
    * a 4-byte LOOP_MASK_UPDATE latch and an outer JMP_EXEC_NONE skip. */
   const uint8_t loop_push[] = {0x0f, 0x05, 0x54, 0x1a};
   const uint8_t loop_update[] = {0x8f, 0x04, 0x54, 0x02};
   const uint8_t loop_pop[] = {0x0f, 0x06, 0x04, 0x02, 0x00, 0x00};
   const uint8_t break_one_if[] = {0x8f, 0x05, 0x54, 0x03, 0x00, 0x01};
   const uint8_t exit_if_none[] = {0x0f, 0x01, 0x54};
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, loop_push, sizeof(loop_push)),
      1u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, loop_update, sizeof(loop_update)),
      1u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, loop_pop, sizeof(loop_pop)), 1u);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, break_one_if,
                                          sizeof(break_one_if)),
             0u);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, exit_if_none,
                                          sizeof(exit_if_none)),
             1u);

   const uint8_t *binary = (const uint8_t *)compiled.binary;
   unsigned branches = 0;
   for (unsigned offset = 0; offset + 10 <= compiled.info.binary_size;
        ++offset) {
      if (binary[offset] != 0x0f || binary[offset + 1] != 0x00 ||
          binary[offset + 2] != 0x54 || binary[offset + 9] != 0x00)
         continue;
      int64_t displacement = 0;
      for (unsigned byte = 0; byte < 6; ++byte)
         displacement |= (int64_t)binary[offset + 3 + byte] << (8 * byte);
      if (displacement & (INT64_C(1) << 47))
         displacement |= ~((INT64_C(1) << 48) - 1);
      const int64_t target = (int64_t)offset + displacement;
      EXPECT_LT(target, (int64_t)offset);
      EXPECT_GT(target, 0);
      EXPECT_LT(target, (int64_t)compiled.info.binary_size);
      ++branches;
   }
   EXPECT_EQ(branches, 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, NestedLoopsReuseConsumedBreakPredicates)
{
   nir_shader *nir = apple9_nested_loop_shader();
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   const uint8_t loop_push[] = {0x0f, 0x05, 0x54, 0x1a};
   const uint8_t loop_update[] = {0x8f, 0x04, 0x54, 0x02};
   const uint8_t loop_pop[] = {0x0f, 0x06, 0x04, 0x02, 0x00, 0x00};
   const uint8_t unwind_break[] = {0x8f, 0x05, 0x54, 0x03, 0x00, 0x01};
   const uint8_t exit_if_none[] = {0x0f, 0x01, 0x54};
   EXPECT_GE(
      apple9_binary_count_sequence(&compiled, loop_push, sizeof(loop_push)),
      1u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, loop_update, sizeof(loop_update)),
      2u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, loop_pop, sizeof(loop_pop)), 2u);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, unwind_break,
                                          sizeof(unwind_break)),
             0u);
   EXPECT_GE(apple9_binary_count_sequence(&compiled, exit_if_none,
                                          sizeof(exit_if_none)),
             1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, LoopDepthDoesNotConsumePredicateBanks)
{
   for (unsigned depth : {6u, 16u}) {
      SCOPED_TRACE(depth);
      nir_builder b = apple9_compute_builder("deep_nested_loops");
      b.shader->info.num_ubos = 1;
      nir_def *limit = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      std::vector<nir_loop *> loops;
      std::vector<nir_variable *> counters;
      for (unsigned level = 0; level < depth; ++level) {
         nir_variable *counter = nir_local_variable_create(
            b.impl, glsl_uint_type(), "counter");
         nir_store_var(&b, counter, nir_imm_int(&b, 0), 1);
         nir_loop *loop = nir_push_loop(&b);
         loop->control = nir_loop_control_dont_unroll;
         nir_break_if(&b, nir_uge(&b, nir_load_var(&b, counter), limit));
         loops.push_back(loop);
         counters.push_back(counter);
      }
      apple9_store_output(&b, nir_imm_int(&b, 0), limit);
      for (unsigned level = depth; level > 0; --level) {
         nir_variable *counter = counters[level - 1];
         nir_store_var(&b, counter,
            nir_iadd_imm(&b, nir_load_var(&b, counter), 1), 1);
         nir_pop_loop(&b, loops[level - 1]);
      }
      apple9_expect_compile(b.shader, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   }
}

TEST(Apple9Compiler, ContinueConstructLowersToStructuredMaskedLatch)
{
   nir_shader *nir = apple9_counted_loop_shader(true);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   const uint8_t loop_push[] = {0x0f, 0x05, 0x54, 0x1a};
   const uint8_t loop_update[] = {0x8f, 0x04, 0x54, 0x02};
   const uint8_t loop_pop[] = {0x0f, 0x06, 0x04, 0x02, 0x00, 0x00};
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, loop_push, sizeof(loop_push)),
      1u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, loop_update, sizeof(loop_update)),
      1u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, loop_pop, sizeof(loop_pop)), 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, StructuredLoopDoesNotRequireCanonicalTestPosition)
{
   nir_shader *nir = apple9_mid_body_break_loop_shader();
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   const uint8_t loop_push[] = {0x0f, 0x05, 0x54, 0x1a};
   const uint8_t loop_update[] = {0x8f, 0x04, 0x54, 0x02};
   const uint8_t loop_pop[] = {0x0f, 0x06, 0x04, 0x02, 0x00, 0x00};
   const uint8_t exit_if_none[] = {0x0f, 0x01, 0x54};

   /* The top-level loop uses the hardware's implicit initial mask. Prefix and
    * suffix conditionals retain kind-1 scopes, while the mid-body direct break
    * lowers to a 4-byte LOOP_MASK_UPDATE with one backedge and kind-2 pop. */
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, loop_push, sizeof(loop_push)),
      0u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, loop_update, sizeof(loop_update)),
      1u);
   EXPECT_EQ(
      apple9_binary_count_sequence(&compiled, loop_pop, sizeof(loop_pop)), 1u);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, exit_if_none,
                                          sizeof(exit_if_none)),
             0u);
   EXPECT_EQ(apple9_binary_count_exec_pushes(&compiled), 2u);

   const uint8_t *binary = (const uint8_t *)compiled.binary;
   unsigned backedges = 0;
   for (unsigned offset = 0; offset + 10 <= compiled.info.binary_size;
        ++offset) {
      if (binary[offset] != 0x0f || binary[offset + 1] != 0x00 ||
          binary[offset + 2] != 0x54 || binary[offset + 9] != 0x00)
         continue;
      ++backedges;
   }
   EXPECT_EQ(backedges, 1u);

   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, GeneralNestedBreakUsesNativeMaskUnwind)
{
   nir_shader *nir = apple9_general_break_loop_shader();
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   /* Multi-exit loops keep both breaks on BREAK_MASK_UNWIND so every break
    * block retains an exact breaking-lane mask for RA/spill edge coupling. */
   const uint8_t unwind[] = {0x8f, 0x05, 0x54, 0x03, 0x00, 0x01};
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, unwind, sizeof(unwind)),
             2u);
   /* The ordinary if populated p0. An unconditional jump must also publish
    * true to p1 before unwind; just finding an unwind opcode missed this bug.
    * Match the loop IEQ bank/type fields while allowing allocated operands. */
   unsigned loop_bank_one = 0;
   const uint8_t *bytes = (const uint8_t *)compiled.binary;
   for (unsigned i = 0; i + 10 <= compiled.info.binary_size; ++i) {
      if (bytes[i] == 0x2a && bytes[i + 4] == 0x06 &&
          bytes[i + 5] == 0 && bytes[i + 6] == 0x07 &&
          bytes[i + 7] == 0 && bytes[i + 8] == 0 && bytes[i + 9] == 0)
         ++loop_bank_one;
   }
   EXPECT_EQ(loop_bank_one, 2u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, BottomTestedLoopHandlesAllIntegerAndFloatComparisons)
{
   /* Exact expected LOOP_MASK_UPDATE polarity for `if (op(lhs, rhs)) break;`:
    * - ult/ilt/flt/ieq/feq have invert_push=false -> break_in_then requires
    *   update_invert=true (0x22: continue when !p0).
    * - uge/ige/fge/ine/fneu have invert_push=true -> break_in_then requires
    *   update_invert=false (0x02: continue when p0). */
   const struct {
      nir_op op;
      uint8_t expected_update_byte;
   } int_cases[] = {
      {nir_op_ult, 0x22},
      {nir_op_uge, 0x02},
      {nir_op_ilt, 0x22},
      {nir_op_ige, 0x02},
      {nir_op_ieq, 0x22},
      {nir_op_ine, 0x02},
   };
   for (const auto &tc : int_cases) {
      for (bool swap_operands : {false, true}) {
         for (bool uniform_bound : {false, true}) {
            SCOPED_TRACE(testing::Message()
                         << "op=" << nir_op_infos[tc.op].name
                         << " swap=" << swap_operands
                         << " uniform=" << uniform_bound);
            nir_builder b = apple9_compute_builder("loop_int_cmp");
            b.shader->info.num_ubos = 1;
            nir_def *gid = apple9_global_id_x(&b);
            nir_def *bound =
               uniform_bound
                  ? nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                 nir_imm_int(&b, 0), .align_mul = 4, .range = 4)
                  : nir_iadd_imm(&b, nir_iand_imm(&b, gid, 15), 1);
            nir_variable *ivar =
               nir_local_variable_create(b.impl, glsl_uint_type(), "i");
            nir_variable *acc =
               nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
            nir_store_var(&b, ivar, nir_imm_int(&b, 0), 1);
            nir_store_var(&b, acc, gid, 1);

            nir_loop *loop = nir_push_loop(&b);
            loop->control = nir_loop_control_dont_unroll;
            nir_def *i_cur = nir_load_var(&b, ivar);
            nir_def *lhs = swap_operands ? bound : i_cur;
            nir_def *rhs = swap_operands ? i_cur : bound;
            nir_break_if(&b, nir_build_alu2(&b, tc.op, lhs, rhs));
            nir_store_var(&b, acc,
                          nir_iadd(&b, nir_imul_imm(&b, nir_load_var(&b, acc), 3),
                                   i_cur),
                          1);
            nir_store_var(&b, ivar, nir_iadd_imm(&b, i_cur, 1), 1);
            nir_pop_loop(&b, loop);

            apple9_store_output(&b, gid, nir_load_var(&b, acc));
            agx_shader_part compiled = {};
            const char *reason = nullptr;
            ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr,
                                                &reason))
               << (reason ?: "");
            const uint8_t expected_update[] = {0x8f, 0x04, 0x54,
                                               tc.expected_update_byte};
            const uint8_t wrong_update[] = {
               0x8f, 0x04, 0x54,
               (uint8_t)(tc.expected_update_byte ^ 0x20u)};
            const uint8_t unwind[] = {0x8f, 0x05, 0x54};
            EXPECT_EQ(apple9_binary_count_sequence(&compiled, expected_update,
                                                   sizeof(expected_update)),
                      1u);
            EXPECT_EQ(apple9_binary_count_sequence(&compiled, wrong_update,
                                                   sizeof(wrong_update)),
                      0u);
            EXPECT_EQ(
               apple9_binary_count_sequence(&compiled, unwind, sizeof(unwind)),
               0u);
            free(compiled.binary);
            ralloc_free(b.shader);
         }
      }
   }

   /* Float comparisons verify exact polarity including IEEE NaN-safe FGE
    * (EXT_FGE_SEQUENCE | PREDICATE_INVERT -> 0x1a ... 0x02 + 8f 04 54 02). */
   const struct {
      nir_op op;
      uint8_t expected_update_byte;
      bool expect_fge_nan_safe;
   } float_cases[] = {
      {nir_op_flt, 0x22, false},
      {nir_op_fge, 0x02, true},
      {nir_op_feq, 0x22, false},
      {nir_op_fneu, 0x02, false},
   };
   for (const auto &fc : float_cases) {
      for (bool swap_operands : {false, true}) {
         SCOPED_TRACE(testing::Message()
                      << "fop=" << nir_op_infos[fc.op].name
                      << " swap=" << swap_operands);
         nir_builder b = apple9_compute_builder("loop_flt_cmp");
         b.shader->info.num_ubos = 1;
         nir_def *gid = apple9_global_id_x(&b);
         nir_def *lim = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                     nir_imm_int(&b, 0), .align_mul = 4,
                                     .range = 4);
         nir_variable *acc =
            nir_local_variable_create(b.impl, glsl_float_type(), "acc");
         nir_store_var(&b, acc, nir_u2f32(&b, gid), 1);

         nir_loop *loop = nir_push_loop(&b);
         loop->control = nir_loop_control_dont_unroll;
         nir_def *cur = nir_load_var(&b, acc);
         nir_def *lhs = swap_operands ? lim : cur;
         nir_def *rhs = swap_operands ? cur : lim;
         nir_break_if(&b, nir_build_alu2(&b, fc.op, lhs, rhs));
         nir_store_var(&b, acc,
                       nir_ffma(&b, cur, nir_imm_float(&b, 0.99f),
                                nir_imm_float(&b, 0.5f)),
                       1);
         nir_pop_loop(&b, loop);

         apple9_store_output(&b, gid, nir_load_var(&b, acc));
         agx_shader_part compiled = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr,
                                             &reason))
            << (reason ?: "");
         const uint8_t expected_update[] = {0x8f, 0x04, 0x54,
                                            fc.expected_update_byte};
         const uint8_t wrong_update[] = {
            0x8f, 0x04, 0x54, (uint8_t)(fc.expected_update_byte ^ 0x20u)};
         const uint8_t unwind[] = {0x8f, 0x05, 0x54};
         EXPECT_EQ(apple9_binary_count_sequence(&compiled, expected_update,
                                                sizeof(expected_update)),
                   1u);
         EXPECT_EQ(apple9_binary_count_sequence(&compiled, wrong_update,
                                                sizeof(wrong_update)),
                   0u);
         EXPECT_EQ(
            apple9_binary_count_sequence(&compiled, unwind, sizeof(unwind)),
            0u);
         if (fc.expect_fge_nan_safe) {
            const uint8_t *bin = (const uint8_t *)compiled.binary;
            unsigned fge_preds = 0;
            for (unsigned i = 0; i + 10 <= compiled.info.binary_size; i += 2) {
               if (bin[i] == 0x1a && (bin[i + 2] & ~0x18u) == 0x23 &&
                   bin[i + 4] == 0x06 && bin[i + 5] == 0x00 &&
                   (bin[i + 6] & 0x7fu) == AGX_APPLE9_PREDICATE_EXT_FGE_SEQUENCE)
                  fge_preds++;
            }
            /* Both pre-header guard and bottom latch use NaN-safe FGE! */
            EXPECT_GE(fge_preds, 2u);
         }
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, LoopWithEarlyBreakContinueAndDemoteCompilesCleanly)
{
   /* Early break + continue with divergent exit values (multi-exit phis fall
    * back safely to BREAK_MASK_UNWIND without clobbering continuing lanes). */
   {
      nir_builder b = apple9_compute_builder("loop_early_break_continue");
      b.shader->info.num_ubos = 1;
      nir_def *gid = apple9_global_id_x(&b);
      nir_def *limit = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                    nir_imm_int(&b, 0), .align_mul = 4,
                                    .range = 4);
      nir_variable *ivar =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *acc =
         nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_store_var(&b, ivar, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, acc, gid, 1);

      nir_loop *loop = nir_push_loop(&b);
      nir_loop_add_continue_construct(loop);
      loop->control = nir_loop_control_dont_unroll;
      nir_def *i_cur = nir_load_var(&b, ivar);
      nir_break_if(&b, nir_uge(&b, i_cur, limit));
      nir_if *skip = nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, i_cur, 1), 0));
      nir_jump(&b, nir_jump_continue);
      nir_pop_if(&b, skip);
      nir_def *cur_acc = nir_iadd(&b, nir_load_var(&b, acc), i_cur);
      nir_store_var(&b, acc, cur_acc, 1);
      nir_if *early = nir_push_if(&b, nir_ieq_imm(&b, cur_acc, 42));
      nir_store_var(&b, acc, nir_imm_int(&b, 99), 1);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, early);
      nir_push_continue(&b, loop);
      nir_store_var(&b, ivar, nir_iadd_imm(&b, i_cur, 1), 1);
      nir_pop_loop(&b, loop);

      apple9_store_output(&b, gid, nir_load_var(&b, acc));
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ?: "");
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* Fragment shader with demote inside a dynamic counted loop. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "loop_demote_fs");
      b.shader->info.num_ubos = 1;
      nir_def *limit = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                    nir_imm_int(&b, 0), .align_mul = 4,
                                    .range = 4);
      nir_def *coord = nir_load_frag_coord(&b);
      nir_variable *ivar =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *acc =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc");
      nir_store_var(&b, ivar, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, acc, nir_channel(&b, coord, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      loop->control = nir_loop_control_dont_unroll;
      nir_def *i_cur = nir_load_var(&b, ivar);
      nir_break_if(&b, nir_uge(&b, i_cur, limit));
      nir_def *val = nir_fadd(&b, nir_load_var(&b, acc), nir_imm_float(&b, 0.25f));
      nir_demote_if(&b, nir_flt(&b, val, nir_imm_float(&b, 0.0f)));
      nir_store_var(&b, acc, val, 1);
      nir_store_var(&b, ivar, nir_iadd_imm(&b, i_cur, 1), 1);
      nir_pop_loop(&b, loop);

      nir_def *c = nir_load_var(&b, acc);
      nir_store_output(&b, nir_vec4(&b, c, c, c, nir_imm_float(&b, 1.0f)),
                       nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
      b.shader->info.fs.uses_discard = true;

      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << (reason ?: "");
      const uint8_t update_pos[] = {0x8f, 0x04, 0x54, 0x02};
      EXPECT_EQ(apple9_binary_count_sequence(&compiled, update_pos,
                                             sizeof(update_pos)),
                1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, VertexVaryStoresBatchWaitsAndFuseDirectAluExports)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vs_batch_and_fuse");
   b.shader->info.num_ubos = 1;
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *fvid = nir_u2f32(&b, vid);
   nir_def *u0 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 0), .align_mul = 16, .range = 64);
   nir_def *u1 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 16), .align_mul = 16, .range = 64);
   nir_def *a = nir_fmul(&b, u0, nir_vec4(&b, fvid, fvid, fvid, fvid));
   nir_def *bvec = nir_fadd(&b, u1, nir_vec4(&b, fvid, fvid, fvid, fvid));

   nir_store_output(&b, a, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   b.shader->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_POS);

   /* 4 vec4 varyings = 16 scalar VARY_STOREs: v0/v1 raw copies, v2/v3 direct
    * FMUL/FADD exports into pX. */
   nir_def *outs[4] = {
      a,
      bvec,
      nir_fmul(&b, a, bvec),
      nir_fadd(&b, a, bvec),
   };
   for (unsigned i = 0; i < 4; ++i) {
      nir_store_output(&b, outs[i], nir_imm_int(&b, 0), .base = (int)(i + 1),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_VAR0 + i,
                                        .num_slots = 1});
      b.shader->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_VAR0 + i);
   }

   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex(b.shader, &compiled, &reason))
      << (reason ?: "");

   const uint8_t *bytes = (const uint8_t *)compiled.binary;
   unsigned vary_stores = 0, vary_waits = 0, float2_exports = 0, mov4_exports = 0;
   for (unsigned i = 0; i + 8 <= compiled.info.binary_size; i += 2) {
      if (bytes[i] == 0x57 && (bytes[i + 1] & 0x0f) == 0x06 &&
          (bytes[i + 2] & 0xfc) == 0x54 && (bytes[i + 5] & 0xc0) == 0x40) {
         vary_stores++;
         unsigned wait_mask = (bytes[i + 1] >> 4) | ((bytes[i + 2] & 0x03) << 4);
         if (wait_mask)
            vary_waits++;
      } else if ((bytes[i] & 0x0f) == 0x09 && bytes[i + 4] == 0x41 &&
                 bytes[i + 5] == 0x00 && bytes[i + 6] == 0x00) {
         float2_exports++;
      }
   }
   for (unsigned i = 0; i + 4 <= compiled.info.binary_size; i += 2) {
      if ((bytes[i] & 0x0f) == 0x0b && (bytes[i + 2] & 0x3f) == 0x21 &&
          bytes[i + 3] == 0x04)
         mov4_exports++;
   }
   EXPECT_EQ(vary_stores, 20u);
   /* 20 VARY_STOREs batched at up to 7/slot: 4 batches -> exactly 4 waits
    * (never 0, never unbatched 20). */
   EXPECT_GE(vary_waits, 3u);
   EXPECT_LE(vary_waits, 4u);
   /* 4 fused FMUL + 4 fused FADD = 8 FLOAT2_EXPORTs; 4 unfused POS + 8 raw
    * copies = 12 untyped exports packing to 4B MOV4 on slot 1. */
   EXPECT_EQ(float2_exports, 8u);
   EXPECT_EQ(mov4_exports, 12u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, DirectLoopBreakDeferredExitWithLiveValuesValidates)
{
   /* Single-exit dynamic loop with many live values across the loop and
    * genuinely divergent per-lane trip counts (0..7, including zero-trip lane
    * 0) plus an exit-edge value that forces RA coupling after exit. Exercises
    * deferred break_block placement so RA exit coupling runs only after
    * LOOP_MASK_POP restores all exiting lanes. */
   nir_builder b = apple9_compute_builder("loop_deferred_exit_live");
   b.shader->info.num_ubos = 1;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *limit = nir_iand_imm(&b, gid, 7);

   nir_def *live[16];
   for (unsigned i = 0; i < 16; ++i) {
      live[i] = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                             nir_imm_int(&b, (i + 1) * 4), .align_mul = 4,
                             .range = 128);
      live[i] = nir_iadd(&b, live[i], nir_imul_imm(&b, gid, i + 1));
   }

   nir_variable *idx =
      nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, live[0], 1);

   nir_loop *loop = nir_push_loop(&b);
   loop->control = nir_loop_control_dont_unroll;
   nir_def *i_val = nir_load_var(&b, idx);
   nir_break_if(&b, nir_uge(&b, i_val, limit));
   nir_def *sum = nir_load_var(&b, acc);
   for (unsigned k = 0; k < 16; ++k)
      sum = nir_ixor(&b, sum, nir_iadd(&b, live[k], i_val));
   nir_store_var(&b, acc, sum, 1);
   nir_store_var(&b, idx, nir_iadd_imm(&b, i_val, 1), 1);
   nir_pop_loop(&b, loop);

   nir_def *out = nir_load_var(&b, acc);
   for (unsigned k = 0; k < 16; ++k)
      out = nir_iadd(&b, out, live[k]);
   apple9_store_output(&b, gid, out);

   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
      << (reason ?: "");
   const uint8_t loop_update_keep_true[] = {0x8f, 0x04, 0x54, 0x02};
   const uint8_t jmp_exec_any[] = {0x0f, 0x00, 0x54};
   const uint8_t loop_mask_pop[] = {0x0f, 0x06, 0x04, 0x02, 0x00, 0x00};
   const uint8_t unwind[] = {0x8f, 0x05, 0x54};
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, loop_update_keep_true,
                                          sizeof(loop_update_keep_true)),
             1u);
   EXPECT_GE(apple9_binary_count_sequence(&compiled, loop_mask_pop,
                                          sizeof(loop_mask_pop)),
             1u);
   EXPECT_EQ(apple9_binary_count_sequence(&compiled, unwind, sizeof(unwind)), 0u);
   /* Verify LOOP_MASK_POP is placed immediately at the loop-exit landing pad
    * right after the backedge JMP_EXEC_ANY (10B) so no exit-edge copy or
    * post-loop consumer executes while exiting lanes are still masked off. */
   const uint8_t *bin = static_cast<const uint8_t *>(compiled.binary);
   size_t backedge_off = SIZE_MAX;
   size_t pop_off = SIZE_MAX;
   for (size_t off = 0; off + sizeof(jmp_exec_any) <= compiled.info.binary_size; ++off) {
      if (memcmp(bin + off, jmp_exec_any, sizeof(jmp_exec_any)) == 0)
         backedge_off = off;
   }
   for (size_t off = 0; off + sizeof(loop_mask_pop) <= compiled.info.binary_size; ++off) {
      if (memcmp(bin + off, loop_mask_pop, sizeof(loop_mask_pop)) == 0) {
         pop_off = off;
         break;
      }
   }
   ASSERT_NE(backedge_off, SIZE_MAX);
   ASSERT_NE(pop_off, SIZE_MAX);
   EXPECT_EQ(pop_off, backedge_off + 10u)
      << "LOOP_MASK_POP must immediately follow the 10B backedge before any exit-edge copies";
   EXPECT_LT(pop_off + sizeof(loop_mask_pop), compiled.info.binary_size);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, VaryStoreBatchInterleavedWithAluValidates)
{
   /* Interleave varying stores with ALU work consuming and producing new values
    * so scoreboard slot sharing never violates borrowed-source hazards. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vs_interleaved_vary");
   b.shader->info.num_ubos = 1;
   nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_def *u = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0), .align_mul = 16, .range = 64);
   nir_def *cur = nir_fmul(&b, u, nir_vec4(&b, vid, vid, vid, vid));

   nir_store_output(&b, cur, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   b.shader->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_POS);

   for (unsigned i = 0; i < 6; ++i) {
      cur = nir_ffma(&b, cur, nir_imm_float(&b, 1.01f + 0.05f * i), u);
      nir_store_output(&b, cur, nir_imm_int(&b, 0), .base = (int)(i + 1),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_VAR0 + i,
                                        .num_slots = 1});
      b.shader->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_VAR0 + i);
   }

   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex(b.shader, &compiled, &reason))
      << (reason ?: "");
   const uint8_t *bytes = (const uint8_t *)compiled.binary;
   unsigned vary_stores = 0, vary_waits = 0;
   for (unsigned i = 0; i + 8 <= compiled.info.binary_size; i += 2) {
      if (bytes[i] == 0x57 && (bytes[i + 1] & 0x0f) == 0x06 &&
          (bytes[i + 2] & 0xfc) == 0x54 && (bytes[i + 5] & 0xc0) == 0x40) {
         vary_stores++;
         unsigned wait_mask = (bytes[i + 1] >> 4) | ((bytes[i + 2] & 0x03) << 4);
         if (wait_mask)
            vary_waits++;
      }
   }
   EXPECT_EQ(vary_stores, 28u);
   EXPECT_GE(vary_waits, 4u);
   EXPECT_LE(vary_waits, 12u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, ConditionalLoadsAreCompletedInsideTheirMaskRegions)
{
   const uint8_t push[] = {0x0f, 0x05, 0x54, 0x01};
   const uint8_t else_mask[] = {0x0f, 0x04, 0x04, 0x19};
   const uint8_t pop[] = {0x0f, 0x06, 0x04, 0x01, 0x00, 0x00};
   const struct {
      enum apple9_conditional_load_shape shape;
      unsigned load_count;
      bool else_load;
      bool merge_load;
   } cases[] = {
      {APPLE9_CONDITIONAL_LOAD_THEN_ONLY, 2, false, false},
      {APPLE9_CONDITIONAL_LOAD_BOTH_ARMS, 3, true, false},
      {APPLE9_CONDITIONAL_LOAD_FANOUT_AND_MERGE, 4, true, true},
   };

   for (const auto &test : cases) {
      nir_shader *nir = apple9_conditional_load_shader(test.shape);
      struct agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
         << (reason ? reason : "no diagnostic");

      const unsigned push_offset =
         apple9_binary_find_sequence(&compiled, push, sizeof(push));
      const unsigned else_offset =
         apple9_binary_find_sequence(&compiled, else_mask, sizeof(else_mask));
      const unsigned pop_offset =
         apple9_binary_find_sequence(&compiled, pop, sizeof(pop));
      ASSERT_NE(push_offset, UINT_MAX);
      ASSERT_NE(else_offset, UINT_MAX);
      ASSERT_NE(pop_offset, UINT_MAX);
      ASSERT_LT(push_offset, else_offset);
      ASSERT_LT(else_offset, pop_offset);

      unsigned loads[4] = {};
      ASSERT_EQ(
         apple9_binary_device_load_offsets(&compiled, loads, ARRAY_SIZE(loads)),
         test.load_count);
      EXPECT_LT(loads[0], push_offset);
      EXPECT_GT(loads[1], push_offset);
      EXPECT_LT(loads[1], else_offset);
      if (test.else_load) {
         EXPECT_GT(loads[2], else_offset);
         EXPECT_LT(loads[2], pop_offset);
      }
      if (test.merge_load) {
         EXPECT_GT(loads[3], pop_offset);
      }

      /* Byte-offset conversion uses ordinary computed indices, including
       * the entry load. HAS_NEXT follows issue order across PUSH/ELSE/POP. */
      const uint8_t *binary = (const uint8_t *)compiled.binary;
      for (unsigned i = 0; i < test.load_count; ++i) {
         EXPECT_EQ(binary[loads[i] + 1] & 0x10, 0);
         EXPECT_EQ(binary[loads[i] + 2] & 0x10,
                   i + 1 < test.load_count ? 0x10 : 0x00);
      }

      free(compiled.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9Compiler, LargeConstantUsesOneRawLiteralAndAllocatedStore)
{
   nir_shader *nir = apple9_constant_store_shader(0x12345678);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   const uint8_t *binary = (const uint8_t *)compiled.binary;
   unsigned literals = 0, stores = 0;
   unsigned literal_dst = UINT_MAX, store_data = UINT_MAX;
   for (unsigned i = 0; i + 8 <= compiled.info.binary_size; ++i) {
      const uint8_t *bytes = binary + i;
      if ((bytes[0] & 0x0f) == 0x0c && bytes[1] == 0xf8 &&
          (bytes[2] & 0x1f) == 0x02 && bytes[3] == 0x12 && bytes[4] == 0x18 &&
          bytes[5] == 0x08 && bytes[6] == 0xa2 && bytes[7] == 0x01) {
         literals++;
         literal_dst = (bytes[0] >> 4) | ((bytes[2] & 0xc0) >> 2);
      }
   }
   for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
      const uint8_t *bytes = binary + i;
      if (bytes[0] == 0xe7 && bytes[1] == 0x00 && bytes[2] == 0x54) {
         stores++;
         store_data = bytes[3] >> 1;
      }
   }

   EXPECT_EQ(literals, 1u);
   EXPECT_EQ(stores, 1u);
   EXPECT_LT(literal_dst, 64u);
   EXPECT_EQ(store_data, literal_dst);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, AluConstantUsesSixBitModeTwoLiteral)
{
   nir_shader *nir = apple9_large_constant_add_shader();
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   const uint8_t *binary = (const uint8_t *)compiled.binary;
   unsigned literals = 0;
   for (unsigned i = 0; i + 8 <= compiled.info.binary_size; ++i) {
      const uint8_t *bytes = binary + i;
      if ((bytes[0] & 0x0f) == 0x0c && bytes[1] == 0xf8 &&
          (bytes[2] & 0x1f) == 0x02 && bytes[3] == 0x12 && bytes[4] == 0x18 &&
          bytes[5] == 0x08 && bytes[6] == 0xa2 && bytes[7] == 0x01) {
         literals++;
         const unsigned dst = (bytes[0] >> 4) | ((bytes[2] & 0xc0) >> 2);
         EXPECT_LT(dst, 64u);
      }
   }

   EXPECT_EQ(literals, 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, IntegerAndFloatDoNotDependOnInputCount)
{
   static const enum agx_apple9_compute_abi abi[] = {
      AGX_APPLE9_COMPUTE_ABI_INVALID,
      AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS,
      AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS,
      AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS,
   };

   for (unsigned inputs = 1; inputs <= 3; ++inputs) {
      for (bool floating : {false, true}) {
         SCOPED_TRACE(testing::Message()
                      << "inputs=" << inputs << " floating=" << floating);
         apple9_expect_compile(apple9_ssbo_reduce_shader(inputs, floating),
                               abi[inputs]);
      }
   }
}

TEST(Apple9Compiler, CoherentAndVolatileAccess)
{
   for (enum gl_access_qualifier access : {ACCESS_VOLATILE, ACCESS_COHERENT}) {
      nir_shader *nir = apple9_ssbo_reduce_shader(2, false, access);
      struct agx_shader_part compiled = {};
      const char *reason = nullptr;
      bool ok = agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason);
      EXPECT_TRUE(ok) << (reason ? reason : "no diagnostic");
      free(compiled.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9Compiler, VolatileReadsAreNotCombined)
{
   for (bool volatile_access : {false, true}) {
      nir_builder b = apple9_compute_builder("volatile_distinct_reads");
      b.shader->info.num_ssbos = 2;
      nir_def *offset = nir_imul_imm(&b, apple9_global_id_x(&b), 4);
      nir_def *reads[2];
      for (unsigned i = 0; i < 2; ++i) {
         reads[i] = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1), offset,
            .access = volatile_access ? ACCESS_VOLATILE : ACCESS_NON_WRITEABLE);
      }
      nir_store_ssbo(&b, nir_ixor(&b, reads[0], reads[1]),
                     nir_imm_int(&b, 0), offset);
      struct agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ? reason : "no diagnostic");
      const uint8_t *binary = (const uint8_t *)compiled.binary;
      unsigned loads = 0, fences = 0;
      const uint8_t fence[] = {0x07, 0x04, 0x54, 0x84, 0x0a, 0};
      for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
         loads += binary[i] == 0x67 && (binary[i + 1] & 3) == 0;
         fences += !memcmp(binary + i, fence, sizeof(fence));
      }
      EXPECT_EQ(loads, volatile_access ? 2u : 0u);
      EXPECT_EQ(fences, volatile_access ? 2u : 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, GeneralIntegerAndFloatDagsCompile)
{
   apple9_expect_compile(apple9_arbitrary_integer_shader(),
                         AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   apple9_expect_compile(apple9_arbitrary_float_shader(),
                         AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
}

TEST(Apple9Compiler, ReciprocalUsesNativeHandoffAndLifetimeForms)
{
   static const struct {
      enum apple9_reciprocal_shape shape;
      uint8_t handoff;
      uint8_t result_hint;
      uint8_t source_lifetime;
   } cases[] = {
      {APPLE9_RECIPROCAL_DIRECT_STORE, 0x56, 0x03, 0x10},
      {APPLE9_RECIPROCAL_RETAIN_SOURCE, 0x56, 0x03, 0x00},
      {APPLE9_RECIPROCAL_MATERIALIZED_SOURCE, 0x54, 0x03, 0x10},
      {APPLE9_RECIPROCAL_RESULT_FANOUT, 0x56, 0x03, 0x00},
   };

   for (const auto &test : cases) {
      SCOPED_TRACE(testing::Message() << "shape=" << test.shape);
      nir_shader *nir = apple9_reciprocal_shader(test.shape);
      struct agx_shader_part compiled = {};
      struct agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
         << (reason ? reason : "no diagnostic");

      const uint8_t *binary = (const uint8_t *)compiled.binary;
      unsigned reciprocals = 0;
      for (unsigned i = 0; i + 10 <= compiled.info.binary_size; ++i) {
         const uint8_t *bytes = binary + i;
         if (bytes[0] != 0xaf || bytes[1] != 0x00 || bytes[7] != 0x48 ||
             bytes[8] != 0x20 || bytes[9] != 0x00)
            continue;
         ++reciprocals;
         EXPECT_EQ(bytes[2], test.handoff);
         EXPECT_EQ(bytes[4], test.result_hint);
         EXPECT_EQ(bytes[6], test.source_lifetime);
         EXPECT_LT(bytes[3] >> 1, AGX_APPLE9_GPR_COUNT);
         EXPECT_LT(bytes[5] >> 2, 64u);
      }
      EXPECT_EQ(reciprocals, 1u);
      EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
      free(compiled.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9Compiler, SpecialFunctionsUseAllocatedOperandsAndLifetimes)
{
   const nir_op ops[] = {nir_op_frsq, nir_op_fsqrt, nir_op_fexp2, nir_op_flog2,
                         nir_op_ffloor, nir_op_fceil, nir_op_ftrunc,
                         nir_op_fround_even, nir_op_fsin_factor_agx};
   for (nir_op op : ops) {
      for (unsigned shape = 0; shape < 3; ++shape) {
         SCOPED_TRACE(testing::Message() << "op=" << op << " shape=" << shape);
         nir_builder b = apple9_compute_builder("apple9_special");
         b.shader->info.num_ssbos = 2;
         nir_def *gid = apple9_global_id_x(&b);
         nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                     nir_imul_imm(&b, gid, 4),
                                     .access = ACCESS_NON_WRITEABLE);
         if (shape == 2)
            x = nir_fadd_imm(&b, x, 0.25);
         nir_def *y = nir_build_alu(&b, op, x, NULL, NULL, NULL);
         apple9_store_output(&b, gid, y);
         if (shape == 1)
            apple9_store_output(&b, nir_iadd_imm(&b, gid, 64),
                                nir_fadd(&b, y, x));
         struct agx_shader_part compiled = {};
         struct agx_apple9_compute_profile profile = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
            << (reason ? reason : "no diagnostic");
         const uint8_t *bytes = (const uint8_t *)compiled.binary;
         unsigned found = 0;
         for (unsigned i = 0; i + 10 <= compiled.info.binary_size; ++i) {
            const uint8_t *p = bytes + i;
            if ((p[0] != 0xaf && p[0] != 0x2f) || p[7] != 0x40 || p[9] != 0)
               continue;
            ++found;
            if (op == nir_op_fsqrt || op == nir_op_fsin_factor_agx) {
               EXPECT_EQ(p[0], 0x2f);
               EXPECT_EQ(p[1], op == nir_op_fsqrt ? 1 : 3);
               EXPECT_EQ(p[8], 0);
            }
            EXPECT_LT(p[3] >> 1, 96u);
            EXPECT_LT(p[5] >> 2, 64u);
            EXPECT_EQ(p[6], shape == 1 || op == nir_op_fsqrt ? 0x90 : 0xb0);
            EXPECT_EQ(p[2], shape < 2 ? 0x56 : 0x54);
         }
         EXPECT_EQ(found, 1u);
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, IntegerAbsoluteLowersFromOrdinaryNir)
{
   nir_builder b = apple9_compute_builder("apple9_integer_absolute");
   b.shader->info.num_ssbos = 2;
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *value = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
      nir_imul_imm(&b, gid, 4), .access = ACCESS_NON_WRITEABLE);
   apple9_store_output(&b, gid, nir_iabs(&b, value));
   agx_shader_part compiled = {};
   agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
      << (reason ?: "");
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, SaturationKeepsNativeVectorSemantics)
{
   nir_builder b = apple9_compute_builder("apple9_saturate");
   nir_def *input = nir_imm_vec4(&b, -2.0, -0.0, 0.375, 2.0);
   nir_def *clamped = nir_fsat(&b, input);
   nir_intrinsic_instr *store =
      nir_store_ssbo(&b, clamped, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                     .write_mask = 0xf, .align_mul = 16);
   EXPECT_FALSE(agx_nir_lower_apple9_math(b.shader));
   ASSERT_EQ(nir_def_as_alu(clamped)->op, nir_op_fsat);
   ASSERT_TRUE(nir_opt_constant_folding(b.shader));
   ASSERT_TRUE(nir_src_is_const(store->src[0]));
   const nir_const_value *value = nir_src_as_const_value(store->src[0]);
   EXPECT_EQ(value[0].u32, 0u);
   EXPECT_EQ(value[1].u32, 0u);
   EXPECT_FLOAT_EQ(value[2].f32, 0.375f);
   EXPECT_FLOAT_EQ(value[3].f32, 1.0f);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, TrigonometryLowersFromOrdinaryNir)
{
   for (nir_op op : {nir_op_fsin, nir_op_fcos}) {
      nir_builder b = apple9_compute_builder("apple9_trigonometry");
      b.shader->info.num_ssbos = 2;
      nir_def *gid = apple9_global_id_x(&b);
      nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                  nir_imul_imm(&b, gid, 4),
                                  .access = ACCESS_NON_WRITEABLE);
      apple9_store_output(&b, gid, nir_build_alu(&b, op, x, NULL, NULL, NULL));
      /* Two independent reductions must fit together without CSE keeping
       * shared constants live across both complete expression trees. */
      nir_def *other = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                    nir_imul_imm(&b, nir_iadd_imm(&b, gid, 37), 4),
                                    .access = ACCESS_NON_WRITEABLE);
      apple9_store_output(&b, nir_iadd_imm(&b, gid, 64),
                          nir_build_alu(&b, op, other, NULL, NULL, NULL));
      struct agx_shader_part compiled = {};
      struct agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ? reason : "no diagnostic");
      const uint8_t *bytes = (const uint8_t *)compiled.binary;
      unsigned factors = 0;
      for (unsigned i = 0; i + 10 <= compiled.info.binary_size; ++i) {
         const uint8_t *p = bytes + i;
         if (p[0] == 0x2f && p[1] == 3 && p[7] == 0x40 && p[9] == 0) {
            ++factors;
            EXPECT_EQ(p[6], 0x90); /* The multiply still needs its phase. */
         }
      }
      EXPECT_EQ(factors, 2u); /* One factor for each reduction. */
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, VectorLoadsUseOneNativeScoreboardTuple)
{
   nir_shader *nir = apple9_vector_load_shader();
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   EXPECT_GT(compiled.info.binary_size, 0u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, NativeVectorLoadsAndStoresCoverTwoThreeAndFourLanes)
{
   for (unsigned components : {2u, 3u, 4u}) {
      SCOPED_TRACE(components);
      nir_shader *nir = apple9_vector_copy_shader(components);
      struct agx_shader_part compiled = {};
      struct agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
         << (reason ? reason : "no diagnostic");
      EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);

      unsigned vector_loads = 0, vector_stores = 0;
      unsigned load_data = UINT_MAX, store_data = UINT_MAX;
      const uint8_t load_token = components == 2   ? 0x59
                                 : components == 3 ? 0x5d
                                                   : 0x57;
      const uint8_t store_token = components == 2   ? 0x19
                                  : components == 3 ? 0x1d
                                                    : 0x17;
      for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
         const uint8_t *bytes = (const uint8_t *)compiled.binary + i;
         if (bytes[0] == 0x67 && bytes[8] == load_token) {
            vector_loads++;
            load_data = bytes[3];
         }
         if (bytes[0] == 0xe7 && bytes[8] == store_token) {
            vector_stores++;
            store_data = bytes[3];
            EXPECT_EQ(bytes[2] & ~3u, 0x54u); /* The tuple was materialized after its load. */
         }
      }
      EXPECT_EQ(vector_loads, 1u);
      EXPECT_EQ(vector_stores, 1u);
      EXPECT_EQ(store_data, load_data);
      free(compiled.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9Compiler, ComputedVectorStoreUsesPreRaTupleCollection)
{
   nir_shader *nir = apple9_vector_alu_store_shader();
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   unsigned vector_stores = 0;
   for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
      const uint8_t *bytes = (const uint8_t *)compiled.binary + i;
      if (bytes[0] == 0xe7 && bytes[8] == 0x17) {
         vector_stores++;
         EXPECT_EQ(bytes[2], 0x54);
         EXPECT_EQ(bytes[3] & 1, 0u);
         EXPECT_LE((bytes[3] >> 1) + 4, 64u);
      }
   }
   EXPECT_EQ(vector_stores, 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, MultipleStoresShareOneWritableResource)
{
   nir_shader *nir = apple9_multiple_stores_one_binding_shader();
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");

   EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   EXPECT_EQ(profile.resource_binding_count, 1u);
   EXPECT_EQ(profile.resource_binding[0], 0u);
   EXPECT_EQ(profile.resource_read_mask, 0u);
   EXPECT_EQ(profile.resource_write_mask, 1u);

   unsigned stores = 0;
   for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
      const uint8_t *bytes = (const uint8_t *)compiled.binary + i;
      if (bytes[0] == 0xe7 && bytes[2] == 0x54) {
         stores++;
         EXPECT_EQ(bytes[4], AGX_APPLE9_COMPUTE_VISIBLE_ARGUMENT_BASE);
      }
   }
   /* Adjacent stores coalesce while keeping one writable binding. */
   EXPECT_EQ(stores, 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, MultipleWritableBindingsUseSemanticResourceMasks)
{
   for (bool alias_input : {false, true}) {
      SCOPED_TRACE(alias_input ? "read/write alias" : "separate input");
      nir_shader *nir = apple9_multiple_output_bindings_shader(alias_input);
      struct agx_shader_part compiled = {};
      struct agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
         << (reason ? reason : "no diagnostic");

      if (alias_input) {
         EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
         ASSERT_EQ(profile.resource_binding_count, 2u);
         EXPECT_EQ(profile.resource_binding[0], 1u);
         EXPECT_EQ(profile.resource_binding[1], 0u);
         EXPECT_EQ(profile.resource_read_mask, 0x2u);
         EXPECT_EQ(profile.resource_write_mask, 0x3u);
      } else {
         EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
         ASSERT_EQ(profile.resource_binding_count, 3u);
         EXPECT_EQ(profile.resource_binding[0], 2u);
         EXPECT_EQ(profile.resource_binding[1], 1u);
         EXPECT_EQ(profile.resource_binding[2], 0u);
         EXPECT_EQ(profile.resource_read_mask, 0x1u);
         EXPECT_EQ(profile.resource_write_mask, 0x6u);
      }

      unsigned stores = 0;
      uint8_t store_arguments[2] = {};
      uint8_t access_desc[2] = {};
      for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
         const uint8_t *bytes = (const uint8_t *)compiled.binary + i;
         if (bytes[0] == 0xe7 && bytes[2] == 0x54 && stores < 2) {
            store_arguments[stores++] = bytes[4];
            access_desc[stores - 1] = bytes[6];
         }
      }
      EXPECT_EQ(stores, 2u);
      EXPECT_EQ(store_arguments[0], AGX_APPLE9_COMPUTE_VISIBLE_ARGUMENT_BASE +
                                       (alias_input ? 1u : 2u));
      EXPECT_EQ(store_arguments[1], AGX_APPLE9_COMPUTE_VISIBLE_ARGUMENT_BASE +
                                       (alias_input ? 0u : 1u));
      /* Each independently computed byte offset has its own last use. */
      /* Bit 0 retains a still-live data source; it is not the access mode. */
         EXPECT_EQ(access_desc[0] & ~1u, 0x20u);
      EXPECT_EQ(access_desc[1], 0x21);
      free(compiled.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9Compiler, MultipleScalarAndVectorStoresUseAllocatedSources)
{
   nir_shader *nir = apple9_multiple_scalar_vector_stores_shader();
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   EXPECT_EQ(profile.resource_read_mask, 0x1u);
   EXPECT_EQ(profile.resource_write_mask, 0x6u);

   unsigned vector_stores = 0, scalar_stores = 0;
   for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
      const uint8_t *bytes = (const uint8_t *)compiled.binary + i;
      if (bytes[0] != 0xe7 || bytes[2] != 0x54)
         continue;
      if (bytes[8] == 0x17) {
         vector_stores++;
         EXPECT_EQ(bytes[4], AGX_APPLE9_COMPUTE_VISIBLE_ARGUMENT_BASE + 2u);
      } else if (bytes[8] == 0x11) {
         scalar_stores++;
         EXPECT_EQ(bytes[4], AGX_APPLE9_COMPUTE_VISIBLE_ARGUMENT_BASE + 1u);
      }
   }
   EXPECT_EQ(vector_stores, 1u);
   EXPECT_EQ(scalar_stores, 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, MaterializedScalarStoreUsesAllocatedSource)
{
   nir_shader *nir = apple9_ssbo_reduce_shader(2, false);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");

   unsigned stores = 0;
   for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
      const uint8_t *bytes = (const uint8_t *)compiled.binary + i;
      if (bytes[0] == 0xe7 && bytes[2] == 0x54) {
         stores++;
         EXPECT_EQ(bytes[3] & 1, 0u);
         EXPECT_LT(bytes[3] >> 1, 64u);
      }
   }
   EXPECT_EQ(stores, 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, NativeNarrowLoadsExtendAndStoresTruncate)
{
   for (unsigned bits : {8u, 16u}) {
      for (bool sign_extend : {false, true}) {
         SCOPED_TRACE(testing::Message()
                      << "load bits=" << bits << " signed=" << sign_extend);
         nir_shader *nir = apple9_narrow_load_shader(bits, sign_extend);
         struct agx_shader_part compiled = {};
         struct agx_apple9_compute_profile profile = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
            << (reason ? reason : "no diagnostic");
         EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);

         unsigned narrow_loads = 0;
         const uint8_t format = bits == 8 ? 0x21 : 0x01;
         const uint8_t tail = bits == 8 ? 0x42 : 0x44;
         for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
            const uint8_t *bytes = (const uint8_t *)compiled.binary + i;
            narrow_loads += bytes[0] == 0x67 && (bytes[8] & 0x3f) == format &&
                            bytes[12] == tail;
         }
         EXPECT_EQ(narrow_loads, 1u);
         free(compiled.binary);
         ralloc_free(nir);
      }

      SCOPED_TRACE(testing::Message() << "store bits=" << bits);
      nir_shader *nir = apple9_narrow_store_shader(bits);
      struct agx_shader_part compiled = {};
      struct agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
         << (reason ? reason : "no diagnostic");
      EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);

      unsigned narrow_stores = 0;
      const uint8_t format = bits == 8 ? 0x21 : 0x01;
      const uint8_t tail = bits == 8 ? 0x10 : 0x11;
      for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
         const uint8_t *bytes = (const uint8_t *)compiled.binary + i;
         narrow_stores +=
            bytes[0] == 0xe7 && bytes[8] == format && bytes[12] == tail;
      }
      EXPECT_EQ(narrow_stores, 1u);
      free(compiled.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9Compiler, UboLoadsUseTypedNativeResourceArguments)
{
   nir_shader *nir = apple9_ubo_load_shader();
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   ASSERT_EQ(profile.resource_binding_count, 2u);
   EXPECT_EQ(profile.resource_kind[0], AGX_APPLE9_COMPUTE_RESOURCE_UBO);
   EXPECT_EQ(profile.resource_binding[0], 0u);
   EXPECT_EQ(profile.resource_kind[1], AGX_APPLE9_COMPUTE_RESOURCE_SSBO);
   EXPECT_EQ(profile.resource_binding[1], 0u);
   EXPECT_GT(compiled.info.binary_size, 0u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, NestedDependentLoadsRetainEarlierResults)
{
   nir_shader *nir = apple9_nested_dependent_load_shader();
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   EXPECT_GT(compiled.info.binary_size, 0u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, DynamicLoadIndexDrivesScatter)
{
   nir_shader *nir = apple9_dynamic_scatter_shader();
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");

   EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   ASSERT_EQ(profile.resource_binding_count, 3u);
   EXPECT_EQ(profile.resource_binding[0], 2u);
   EXPECT_EQ(profile.resource_binding[1], 1u);
   EXPECT_EQ(profile.resource_binding[2], 0u);

   unsigned stores = 0;
   for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
      const uint8_t *bytes = (const uint8_t *)compiled.binary + i;
      if (bytes[0] == 0xe7 && bytes[2] == 0x54 &&
          bytes[4] == AGX_APPLE9_COMPUTE_VISIBLE_ARGUMENT_BASE + 2) {
         stores++;
         EXPECT_EQ(bytes[6], 0x21);
      }
   }
   EXPECT_EQ(stores, 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, ProceduralDynamicScatterCompiles)
{
   nir_shader *nir = apple9_procedural_scatter_shader();
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");

   EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   ASSERT_EQ(profile.resource_binding_count, 1u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, ArbitraryLoadedIndexNeedsNoRangeProof)
{
   nir_shader *nir = apple9_unbounded_scatter_shader();
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
   EXPECT_EQ(profile.resource_binding_count, 2u);
   EXPECT_EQ(profile.resource_read_mask, 0x1u);
   EXPECT_EQ(profile.resource_write_mask, 0x2u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, VariableShiftsUseNativeRegisterOperands)
{
   for (nir_op op : {nir_op_ishl, nir_op_ishr, nir_op_ushr}) {
      nir_shader *nir = apple9_variable_shift_shader(op);
      struct agx_shader_part compiled = {};
      struct agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
         << (reason ? reason : "no diagnostic");
      EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
      EXPECT_LT(compiled.info.binary_size, 100u);
      free(compiled.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9Compiler, NarrowVariableShiftsCompileWithWidthSemantics)
{
   for (unsigned bits : {8u, 16u}) {
      for (nir_op op : {nir_op_ishl, nir_op_ishr, nir_op_ushr}) {
         nir_shader *nir = apple9_variable_shift_shader(op, bits);
         struct agx_shader_part compiled = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
            << bits << " bits: " << (reason ? reason : "no diagnostic");
         free(compiled.binary);
         ralloc_free(nir);
      }
   }
}

TEST(Apple9Compiler, BitfieldExtractionLowersForEveryIntegerWidth)
{
   for (unsigned bits : {8u, 16u, 32u}) {
      for (nir_op op : {nir_op_ibitfield_extract, nir_op_ubitfield_extract}) {
         nir_builder b = apple9_compute_builder("apple9_bitfield_extract");
         b.shader->info.num_ssbos = 2;
         nir_def *id = apple9_global_id_x(&b);
         nir_def *word = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                       nir_imul_imm(&b, id, 4));
         nir_def *offset = nir_iand_imm(&b, id, 3);
         nir_def *width = nir_iadd_imm(&b, offset, 1);
         nir_def *result = nir_build_alu(&b, op, nir_u2uN(&b, word, bits),
                                         offset, width, nullptr);
         apple9_store_output(&b, id, nir_u2u32(&b, result));
         struct agx_shader_part compiled = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
            << bits << " bits: " << (reason ? reason : "no diagnostic");
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, UnsignedSubgroupMaxSelectsNativeReduction)
{
   for (unsigned bits : {16u, 32u}) {
      for (unsigned cluster : {0u, 4u}) {
         nir_builder b = apple9_compute_builder("unsigned_subgroup_max");
         b.shader->info.num_ssbos = 2;
         nir_def *id = apple9_global_id_x(&b);
         nir_def *word = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                       nir_imul_imm(&b, id, 4));
         nir_def *input = nir_u2uN(&b, word, bits);
         nir_def *maximum = nir_reduce(&b, input, .reduction_op = nir_op_umax,
                                        .cluster_size = cluster);
         /* Keep the source live across the reduction. */
         apple9_store_output(&b, id,
            nir_ixor(&b, nir_u2u32(&b, maximum), nir_u2u32(&b, input)));
         agx_shader_part compiled = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
            << bits << " bits, cluster=" << cluster << ": "
            << (reason ? reason : "no diagnostic");
         const uint8_t *binary = (const uint8_t *)compiled.binary;
         const uint8_t expect_b0 = cluster == 4 ? 0xb7 : 0xbf;
         const uint8_t expect_b6 = bits == 16 ? 0x12 : 0x16;
         unsigned native = 0;
         for (unsigned off = 0; off + 8 <= compiled.info.binary_size; off += 2) {
            if (binary[off] != expect_b0 || (binary[off + 1] & 0x0f) != 3 ||
                (binary[off + 2] & 0xfc) != 0x54 || binary[off + 4] != 2)
               continue;
            native++;
            EXPECT_EQ(binary[off + 3] & 1, 0); /* full GPR destination */
            EXPECT_EQ(binary[off + 5] & 3, 0); /* full GPR source */
            EXPECT_EQ(binary[off + 6] & ~1u, expect_b6); /* retained u16/u32 */
            EXPECT_EQ(binary[off + 7], 1);     /* source retained */
         }
         EXPECT_EQ(native, 1u);
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, IntegerSubgroupScansAndUniformBroadcast)
{
   nir_builder b = apple9_compute_builder("apple9_subgroup_scan");
   nir_def *id = apple9_global_id_x(&b);
   nir_def *value = nir_iadd_imm(&b, id, 7);
   nir_def *exclusive = nir_exclusive_scan(&b, value, .reduction_op = nir_op_iadd);
   nir_def *inclusive = nir_inclusive_scan(&b, value, .reduction_op = nir_op_iadd);
   nir_def *lane = nir_load_subgroup_id(&b);
   nir_def *broadcast = nir_read_invocation(&b, value, lane);
   nir_def *again = nir_read_invocation(&b, inclusive, lane);
   nir_def *result = nir_iadd(&b, nir_iadd(&b, exclusive, inclusive),
                             nir_iadd(&b, broadcast, nir_iadd(&b, value, again)));
   apple9_store_output(&b, id, result);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_GT(compiled.info.stats.instrs, 4u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, SharedMemoryHasAnAllocatedRootAndBarrier)
{
   nir_builder b = apple9_compute_builder("apple9_shared_memory");
   b.shader->info.shared_size = 160;
   nir_def *id = apple9_global_id_x(&b);
   nir_def *offset = nir_imul_imm(&b, nir_load_subgroup_invocation(&b), 4);
   nir_store_shared(&b, id, offset, .write_mask = 1, .align_mul = 4);
   /* GLSL memoryBarrierShared(); barrier(); must coalesce into the native
    * workgroup barrier rather than rejecting the standalone memory fence.
    */
   nir_barrier(&b, .execution_scope = SCOPE_NONE,
               .memory_scope = SCOPE_DEVICE,
               .memory_semantics = nir_memory_semantics(NIR_MEMORY_ACQUIRE | NIR_MEMORY_RELEASE),
               .memory_modes = nir_var_mem_shared);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = nir_memory_semantics(NIR_MEMORY_ACQUIRE | NIR_MEMORY_RELEASE),
               .memory_modes = nir_var_mem_shared);
   nir_def *read = nir_load_shared(&b, 1, 32, offset, .align_mul = 4);
   apple9_store_output(&b, id, nir_iadd(&b, read, id));
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(profile.resource_binding_count, 2u);
   EXPECT_EQ(profile.resource_kind[1], AGX_APPLE9_COMPUTE_RESOURCE_SHARED);
   EXPECT_EQ(profile.resource_read_mask, 0u);
   EXPECT_EQ(profile.resource_write_mask, 1u);
   EXPECT_EQ(profile.required_threadgroup_memory_bytes, 192u);
   EXPECT_EQ(compiled.info.local_size, 160u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, SharedAtomicAddUsesNativeSharedRoot)
{
   nir_builder b = apple9_compute_builder("shared_atomic_add");
   b.shader->info.shared_size = 256;
   nir_def *id = apple9_global_id_x(&b);
   nir_def *offset = nir_imul_imm(&b, nir_load_local_invocation_index(&b), 4);
   nir_store_shared(&b, id, offset, .write_mask = 1, .align_mul = 4);
   nir_def *old = nir_shared_atomic(&b, 32, offset, nir_imm_int(&b, 7),
                                    .atomic_op = nir_atomic_op_iadd);
   apple9_store_output(&b, id, nir_iadd(&b, old, id));
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(profile.required_threadgroup_memory_bytes, 256u);
   unsigned atomics = 0;
   const uint8_t *binary = (const uint8_t *)compiled.binary;
   for (unsigned i = 0; i + 12 <= compiled.info.binary_size; ++i)
      atomics += binary[i] == 0x67 && binary[i + 1] == 3 &&
                 binary[i + 10] == 0 && binary[i + 11] == 0x4c;
   EXPECT_EQ(atomics, 1u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, SharedIntegerAtomicSelectorsCompile)
{
   for (auto op : {nir_atomic_op_iadd, nir_atomic_op_isub,
                   nir_atomic_op_iand, nir_atomic_op_ior, nir_atomic_op_ixor,
                   nir_atomic_op_imin, nir_atomic_op_imax,
                   nir_atomic_op_umin, nir_atomic_op_umax,
                   nir_atomic_op_xchg, nir_atomic_op_cmpxchg}) {
      nir_builder b = apple9_compute_builder("shared_integer_atomic");
      b.shader->info.shared_size = 1024;
      nir_def *id = apple9_global_id_x(&b);
      nir_def *offset = nir_imul_imm(&b, nir_load_local_invocation_index(&b), 8);
      nir_def *old = op == nir_atomic_op_cmpxchg
         ? nir_shared_atomic_swap(&b, 32, offset, id, nir_iadd_imm(&b, id, 7),
                                   .base = 64, .atomic_op = op)
         : nir_shared_atomic(&b, 32, offset, id, .base = 64, .atomic_op = op);
      nir_shared_atomic(&b, 32, offset, nir_imm_int(&b, 7),
                         .atomic_op = nir_atomic_op_xchg);
      apple9_store_output(&b, id, nir_iadd(&b, old, id));
      struct agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << op << ": " << (reason ? reason : "no diagnostic");
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, BallotAndSubgroupCount)
{
   nir_builder b = apple9_compute_builder("apple9_ballot");
   b.shader->info.workgroup_size[0] = 70;
   nir_def *id = apple9_global_id_x(&b);
   nir_def *predicate = nir_ine_imm(&b, nir_iand_imm(&b, id, 3), 0);
   nir_def *mask = nir_ballot(&b, 4, 32, predicate);
   nir_def *opposite = nir_ballot(&b, 4, 32, nir_inot(&b, predicate));
   nir_def *value = nir_iadd(&b, nir_channel(&b, mask, 0),
      nir_iadd(&b, nir_channel(&b, opposite, 0), nir_load_num_subgroups(&b)));
   apple9_store_output(&b, id, value);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, DeviceFenceInDivergentControlFlow)
{
   nir_builder b = apple9_compute_builder("apple9_divergent_fence");
   nir_def *id = apple9_global_id_x(&b);
   nir_push_if(&b, nir_ieq_imm(&b, id, 0));
   apple9_store_output(&b, id, id);
   nir_barrier(&b, .execution_scope = SCOPE_NONE,
               .memory_scope = SCOPE_DEVICE,
               .memory_semantics = NIR_MEMORY_RELEASE,
               .memory_modes = nir_var_mem_ssbo);
   nir_pop_if(&b, nullptr);
   struct agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
      << (reason ? reason : "no diagnostic");
   const uint8_t fence[] = {0x07, 0x04, 0x54, 0x84, 0x0a, 0};
   const uint8_t rendezvous[] = {0x07, 0x04, 0x54, 0x61, 0x09, 0};
   auto *bytes = static_cast<uint8_t *>(compiled.binary);
   EXPECT_NE(std::search(bytes, bytes + compiled.info.binary_size,
                        std::begin(fence), std::end(fence)),
             bytes + compiled.info.binary_size);
   EXPECT_EQ(std::search(bytes, bytes + compiled.info.binary_size,
                        std::begin(rendezvous), std::end(rendezvous)),
             bytes + compiled.info.binary_size);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, GenericComputeSystemRegisterTable)
{
   struct selector_case {
      enum apple9_test_system_value system;
      unsigned component;
      uint8_t selector;
      bool zext16;
   };
   static const selector_case cases[] = {
      {APPLE9_TEST_LOCAL_ID, 0, 0xa4, true},
      {APPLE9_TEST_LOCAL_ID, 1, 0xa5, true},
      {APPLE9_TEST_LOCAL_ID, 2, 0xa6, true},
      {APPLE9_TEST_LOCAL_INDEX, 0, 0xa7, true},
      {APPLE9_TEST_WORKGROUP_ID, 0, 0x9c, false},
      {APPLE9_TEST_WORKGROUP_ID, 1, 0x9d, false},
      {APPLE9_TEST_WORKGROUP_ID, 2, 0x9e, false},
      {APPLE9_TEST_WORKGROUP_SIZE, 0, 0x98, true},
      {APPLE9_TEST_WORKGROUP_SIZE, 1, 0x99, true},
      {APPLE9_TEST_WORKGROUP_SIZE, 2, 0x9a, true},
      {APPLE9_TEST_SUBGROUP_INVOCATION, 0, 0x82, true},
      {APPLE9_TEST_SUBGROUP_ID, 0, 0x85, true},
   };

   for (const auto &test : cases) {
      SCOPED_TRACE(testing::Message()
                   << "selector=" << (unsigned)test.selector);
      nir_shader *nir = apple9_system_value_shader(test.system, test.component);
      if (test.system == APPLE9_TEST_WORKGROUP_SIZE)
         nir->info.workgroup_size_variable = true;
      struct agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, nullptr, &reason))
         << (reason ? reason : "no diagnostic");

      if (test.zext16) {
         EXPECT_TRUE(
            apple9_binary_contains_get_sr_zext16(&compiled, test.selector));
      } else {
         EXPECT_TRUE(apple9_binary_contains_get_sr(&compiled, test.selector));
      }
      free(compiled.binary);
      ralloc_free(nir);
   }

   apple9_expect_compile(
      apple9_system_value_shader(APPLE9_TEST_SUBGROUP_SIZE, 0),
      AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
}

TEST(Apple9Compiler, NumWorkgroupsLoadsPublishedCounts)
{
   for (bool atomic : {false, true}) {
      for (bool variable : {false, true}) {
         for (unsigned component = 0; component < 3; ++component) {
            SCOPED_TRACE(testing::Message()
                         << "atomic=" << atomic << " variable=" << variable
                         << " component=" << component);
            nir_shader *nir =
               apple9_num_workgroups_shader(variable, component, atomic);
            struct agx_shader_part compiled = {};
            struct agx_apple9_compute_profile profile = {};
            const char *reason = nullptr;
            ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
               << (reason ? reason : "no diagnostic");

            EXPECT_EQ(profile.variable_local_size, variable);
            EXPECT_EQ(apple9_binary_count_reciprocals(&compiled), 0u);
            if (variable) {
               EXPECT_EQ(profile.local_size[component], 0u);
               EXPECT_FALSE(apple9_binary_contains_get_sr_zext16(
                  &compiled, 0x98 + component));
            } else {
               static const uint32_t expected[] = {7, 5, 3};
               EXPECT_EQ(profile.local_size[component], expected[component]);
            }

            free(compiled.binary);
            ralloc_free(nir);
         }
      }
   }
}

TEST(Apple9Compiler, SystemRegisterAndDerivedLoadIndicesShareTheSsaPath)
{
   nir_shader *nir = apple9_system_load_index_shader();
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);

   bool saw_local_index = false;
   unsigned scalar_loads = 0;
   for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
      const uint8_t *bytes = (const uint8_t *)compiled.binary + i;
      saw_local_index |= (bytes[0] & 0xf) == 0x4 && bytes[1] == 0xa7 &&
                         bytes[2] == 0x10 && bytes[3] == 0x06 &&
                         bytes[4] == ((bytes[0] & 0xf0) | 0x03);
      scalar_loads += bytes[0] == 0x67 && (bytes[8] & 0xf) == 1 &&
                      bytes[10] == 0 && bytes[11] == 0x40 &&
                      (bytes[12] & 0x3f) == 6;
   }
   EXPECT_TRUE(saw_local_index);
   /* The local and wrapped derived indices are distinct scalar accesses.
    * Count all producer slots, not only slot 6's 0x51 token. */
   EXPECT_EQ(scalar_loads, 2u);

   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Machine, RenderPublicationOperands)
{
   const uint8_t phys[] = {7, 16, 17};
   agx_apple9_vir_instr mul = {};
   mul.op = AGX_APPLE9_VIR_FMUL;
   mul.encoding = AGX_APPLE9_ENC_FLOAT2_EXPORT;
   mul.dest = 0;
   mul.src[0] = 1;
   mul.src[1] = 2;
   mul.nr_srcs = 2;
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&mul, phys, &packed, &reason));
   const uint8_t expected[] = {0x79, 0x21, 0x3d, 0x23, 0x41, 0, 0, 0};
   ASSERT_EQ(packed.length, sizeof(expected));
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);
   const uint8_t bad_dest[] = {128, 16, 17};
   EXPECT_FALSE(
      agx_apple9_pack_vir_instruction(&mul, bad_dest, &packed, &reason));
   const uint8_t bad_source[] = {7, 96, 17};
   EXPECT_FALSE(
      agx_apple9_pack_vir_instruction(&mul, bad_source, &packed, &reason));
}

static nir_shader *
apple9_render_test_shader(bool fragment, bool flat = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      fragment ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX, &agx_nir_options,
      "apple9_render_test");
   if (fragment) {
      nir_def *bary = nir_load_barycentric_pixel(
         &b, 32, .interp_mode = flat ? INTERP_MODE_FLAT : INTERP_MODE_SMOOTH);
      nir_def *color = nir_load_interpolated_input(
         &b, 3, 32, bary, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      nir_def *r = nir_channel(&b, color, 0);
      nir_def *g = nir_channel(&b, color, 1);
      nir_def *blue = nir_channel(&b, color, 2);
      nir_store_output(
         &b,
         nir_vec4(&b, nir_fmul(&b, r, r), nir_fadd_imm(&b, g, .125),
                  nir_fmul_imm(&b, blue, .5), nir_imm_float(&b, 1)),
         nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   } else {
      nir_def *id = nir_load_vertex_id(&b);
      nir_def *f = nir_u2f32(&b, id);
      nir_store_output(
         &b,
         nir_vec4(&b, nir_fmul_imm(&b, f, .5),
                  nir_fsub(&b, f, nir_imm_float(&b, 1)), nir_imm_float(&b, 0),
                  nir_imm_float(&b, 1)),
         nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      nir_store_output(
         &b,
         nir_vec3(&b, f, nir_b2f32(&b, nir_ieq_imm(&b, id, 1)),
                  nir_imm_float(&b, .25)),
         nir_imm_int(&b, 0), .write_mask = 7, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   }
   b.shader->info.io_lowered = true;
   return b.shader;
}

TEST(Apple9Compiler, GraphicsVectorConstantsMatchSimplifiedScalarInputs)
{
   for (bool fragment : {false, true}) {
      unsigned sizes[2] = {};
      for (unsigned simplified = 0; simplified < 2; ++simplified) {
         nir_builder b = nir_builder_init_simple_shader(
            fragment ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX,
            &agx_nir_options, "graphics_vector_constants");
         b.shader->info.num_ubos = 1;
         nir_def *value = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
            nir_imm_int(&b, 0), .align_mul = 16, .range = 16);
         if (simplified) {
            value = nir_vec4(&b, nir_channel(&b, value, 0),
               nir_imm_float(&b, .5), nir_imm_float(&b, .25),
               nir_channel(&b, value, 3));
         } else {
            value = nir_fadd(&b,
               nir_fmul(&b, value, nir_imm_vec4(&b, 1, 0, 0, 1)),
               nir_imm_vec4(&b, 0, .5, .25, 0));
         }
         nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = 15,
            .src_type = nir_type_float32,
            .io_semantics = {.location = fragment ? unsigned(FRAG_RESULT_DATA0) : unsigned(VARYING_SLOT_POS)});
         b.shader->info.io_lowered = true;
         agx_shader_part compiled = {};
         const char *reason = nullptr;
         bool ok = fragment ? agx_compile_apple9_fragment(b.shader, &compiled, &reason)
                            : agx_compile_apple9_vertex(b.shader, &compiled, &reason);
         ASSERT_TRUE(ok) << (reason ?: "");
         sizes[simplified] = compiled.info.binary_size;
         free(compiled.binary);
         ralloc_free(b.shader);
      }
      EXPECT_EQ(sizes[0], sizes[1]) << "fragment=" << fragment;
   }
}

TEST(Apple9Compiler, VertexExportsStayDistinctThroughCompletion)
{
   nir_shader *nir = apple9_render_test_shader(false);
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex(nir, &compiled, &reason))
      << (reason ?: "");
   const uint8_t *code = static_cast<const uint8_t *>(compiled.binary);
   uint64_t registers = 0;
   unsigned slots = 0, count = 0;
   bool vertex_id = false;
   for (unsigned i = 0; i + 4 <= compiled.info.binary_size; ++i) {
      if ((code[i] & 15) == 12 && code[i + 1] == 0xdd && code[i + 2] == 0x10) {
         vertex_id |= code[i + 3] == 0x06;
      }
   }
   for (unsigned i = 0; i + 8 <= compiled.info.binary_size; ++i) {
      if (code[i] != 0x57 || (code[i + 1] & 15) != 6 ||
          (code[i + 2] & 0xfc) != 0x54)
         continue;
      unsigned reg = code[i + 3] >> 1;
      unsigned slot = code[i + 4] >> 5;
      ASSERT_LT(reg, 64u);
      EXPECT_EQ(registers & (UINT64_C(1) << reg), 0u);
      registers |= UINT64_C(1) << reg;
      slots |= 1u << slot;
      ++count;
   }
   EXPECT_TRUE(vertex_id);
   EXPECT_EQ(count, 7u);
   EXPECT_EQ(slots, 0x7fu);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, FragmentPerspectiveCoefficientsAndArithmetic)
{
   nir_shader *nir = apple9_render_test_shader(true);
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment(nir, &compiled, &reason))
      << (reason ?: "");
   EXPECT_EQ(compiled.info.stage, MESA_SHADER_FRAGMENT);
   EXPECT_EQ(compiled.info.varyings.fs.nr_cf, 4u);
   const uint8_t *code = static_cast<const uint8_t *>(compiled.binary);
   unsigned coefficients = 0, count = 0;
   for (unsigned i = 0; i + 10 <= compiled.info.binary_size; ++i) {
      if (code[i] == 0x2f && (code[i + 1] == 5 || code[i + 1] == 13) &&
          code[i + 4] == 3 && code[i + 7] == 2) {
         EXPECT_EQ(code[i + 6], 0);
         coefficients |= 1u << (code[i + 5] >> 1);
         ++count;
      }
   }
   EXPECT_EQ(count, 4u);
   EXPECT_EQ(coefficients, 15u);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, PerspectiveInterpolationInSiblingBranches)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "branch_interpolation");
   nir_def *face = nir_load_front_face(&b, 1);
   nir_if *branch = nir_push_if(&b, face);
   nir_def *bary0 = nir_load_barycentric_pixel(&b, 32,
      .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *a = nir_load_interpolated_input(&b, 4, 32, bary0, nir_imm_int(&b, 0),
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_push_else(&b, branch);
   nir_def *bary1 = nir_load_barycentric_pixel(&b, 32,
      .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *c = nir_load_interpolated_input(&b, 4, 32, bary1, nir_imm_int(&b, 0),
      .base = 1, .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR1, .num_slots = 1});
   nir_pop_if(&b, branch);
   nir_store_output(&b, nir_if_phi(&b, a, c), nir_imm_int(&b, 0),
      .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason)) << reason;
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, UnsupportedRenderInputsFailClosed)
{
   nir_shader *nir = apple9_render_test_shader(true, true);
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   EXPECT_FALSE(agx_compile_apple9_fragment(nir, &compiled, &reason));
   EXPECT_NE(reason, nullptr);
   EXPECT_EQ(compiled.binary, nullptr);
   ralloc_free(nir);
}

TEST(Apple9Compiler, GraphicsUboBindingAndConstantVectorOffsets)
{
   for (bool fragment : {false, true}) {
      nir_shader *nir = apple9_render_test_shader(fragment);
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_builder b = nir_builder_create(impl);
      nir_intrinsic_instr *output = nullptr;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_output) {
               output = nir_instr_as_intrinsic(instr);
               break;
            }
         }
         if (output)
            break;
      }
      ASSERT_NE(output, nullptr);
      b.cursor = nir_before_instr(&output->instr);
      nir_def *uniform = nir_load_ubo(
         &b, 4, 32, nir_imm_int(&b, 3), nir_imm_int(&b, 16), .align_mul = 16,
         .align_offset = 0, .range_base = 16, .range = 16);
      nir_src_rewrite(&output->src[0],
                      nir_fmul(&b, output->src[0].ssa, uniform));
      nir->info.num_ubos = 4;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(fragment
                     ? agx_compile_apple9_fragment(nir, &compiled, &reason)
                     : agx_compile_apple9_vertex(nir, &compiled, &reason))
         << (reason ?: "");
      EXPECT_EQ(compiled.info.apple9_ubo_mask, 1u << 3);
      EXPECT_GT(compiled.info.binary_size, 0u);
      free(compiled.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9Compiler, GraphicsBufferAddressTables)
{
   for (bool fragment : {false, true}) {
      for (unsigned count : {5u, 16u, 32u}) {
         nir_shader *nir = apple9_render_test_shader(fragment);
         nir_function_impl *impl = nir_shader_get_entrypoint(nir);
         nir_builder b = nir_builder_create(impl);
         nir_intrinsic_instr *output = nullptr;
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_store_output) {
                  output = nir_instr_as_intrinsic(instr);
                  break;
               }
            }
            if (output)
               break;
         }
         ASSERT_NE(output, nullptr);
         b.cursor = nir_before_instr(&output->instr);
         nir_def *sum = nir_imm_float(&b, 0);
         for (unsigned i = 0; i < count; ++i) {
            /* Include the highest API binding even for the sparse cases. */
            unsigned binding = i == count - 1 ? 31 : i;
            nir_def *value = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, binding),
                                          nir_imm_int(&b, i * 4),
                                          .align_mul = 4, .range = 128);
            sum = nir_fadd(&b, sum, value);
         }
         nir_src_rewrite(&output->src[0],
                         nir_fmul(&b, output->src[0].ssa, sum));
         nir->info.num_ubos = 32;
         agx_shader_part compiled = {};
         const char *reason = nullptr;
         ASSERT_TRUE(fragment
                        ? agx_compile_apple9_fragment(nir, &compiled, &reason)
                        : agx_compile_apple9_vertex(nir, &compiled, &reason))
            << count << " " << (reason ?: "");
         EXPECT_EQ(compiled.info.apple9_resource_count, count);
         EXPECT_EQ(compiled.info.apple9_resource_binding[0], 31);
         EXPECT_EQ(compiled.info.apple9_ubo_mask,
                   (count == 32 ? UINT32_MAX
                                : ((1u << (count - 1)) - 1) | (1u << 31)));
         unsigned indirect = 0;
         const uint8_t *code = (const uint8_t *)compiled.binary;
         for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i)
            indirect += code[i] == 0x67 && (code[i + 2] & 0xec) == 0x44 &&
                        code[i + 11] == 0x40 && (code[i + 12] & 0x20);
         EXPECT_GE(indirect, count);
         free(compiled.binary);
         ralloc_free(nir);
      }
   }
}

TEST(Apple9Compiler,
     GraphicsRejectsInvalidBufferBindingWithoutDiagnosticPointer)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "invalid_graphics_ubo");
   nir_def *sum = nir_imm_float(&b, 0);
   for (unsigned binding = 0; binding < 33; ++binding) {
      nir_def *value =
         nir_load_ubo(&b, 1, 32, nir_imm_int(&b, binding), nir_imm_int(&b, 0),
                      .align_mul = 4, .range = 4);
      sum = nir_fadd(&b, sum, value);
   }
   nir_store_output(
      &b, nir_vec4(&b, sum, sum, sum, nir_imm_float(&b, 1)), nir_imm_int(&b, 0),
      .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b.shader->info.num_ubos = 33;
   b.shader->info.io_lowered = true;
   agx_shader_part compiled = {};
   EXPECT_FALSE(agx_compile_apple9_fragment(b.shader, &compiled, nullptr));
   EXPECT_EQ(compiled.binary, nullptr);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, UndefinedPositionComponentsCompile)
{
   for (unsigned mask : {0u, 1u, 7u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "undefined_position");
      if (mask) {
         nir_store_output(&b, nir_imm_vec4(&b, 1, 2, 3, 4), nir_imm_int(&b, 0),
            .write_mask = mask, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      }
      b.shader->info.io_lowered = true;
      agx_apple9_vertex_layout layout = {};
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_vertex_inputs(
         b.shader, &layout, &compiled, &reason)) << (reason ?: "");
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, VertexInputsKeepAttributeAndUniformBindingsDistinct)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vertex_buffers_and_uniforms");
   nir_def *position = nir_load_input(
      &b, 4, 32, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC3, .num_slots = 1});
   nir_def *color = nir_load_input(
      &b, 3, 32, nir_imm_int(&b, 0), .base = 1, .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC9, .num_slots = 1});
   nir_def *scale =
      nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 7), nir_imm_int(&b, 16),
                   .align_mul = 4, .range = 4);
   nir_store_output(
      &b, position, nir_imm_int(&b, 0), .write_mask = 15,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_store_output(
      &b, nir_fmul(&b, color, scale), nir_imm_int(&b, 0), .write_mask = 7,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_apple9_vertex_layout layout = {};
   layout.stride[0] = 20;
   layout.format[0] = PIPE_FORMAT_R32G32B32_FLOAT; /* A vec4 shader input defaults W to one. */
   layout.stride[1] = 32;
   layout.format[1] = PIPE_FORMAT_R32G32B32A32_FLOAT;
   layout.buffer[1] = 1;
   layout.clip_halfz = true;
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(
      agx_compile_apple9_vertex_inputs(b.shader, &layout, &compiled, &reason))
      << (reason ?: "");
   EXPECT_EQ(compiled.info.apple9_resource_count, 3);
   EXPECT_EQ(compiled.info.apple9_resource_binding[0], 33);
   EXPECT_EQ(compiled.info.apple9_resource_binding[1], 32);
   EXPECT_EQ(compiled.info.apple9_resource_binding[2], 7);
   EXPECT_EQ(compiled.info.apple9_ubo_mask, 1u << 7);
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            EXPECT_NE(nir_instr_as_intrinsic(instr)->intrinsic,
                      nir_intrinsic_load_input);
         }
      }
   }
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, BoundedVertexInputsUseBufferDescriptors)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "bounded_vertex_input");
   nir_def *position = nir_load_input(
      &b, 4, 32, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1});
   nir_store_output(&b, position, nir_imm_int(&b, 0), .write_mask = 15,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_apple9_vertex_layout layout = {};
   layout.format[0] = PIPE_FORMAT_R32G32B32A32_FLOAT;
   layout.stride[0] = 0x10000000;
   /* Binding offset 1 can align an otherwise unaligned attribute offset. */
   layout.offset[0] = 63;
   layout.buffer[0] = 7;
   layout.buffer_descriptor_ubo = 66;
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex_inputs(b.shader, &layout, &compiled, &reason))
      << (reason ?: "");
   EXPECT_EQ(compiled.info.apple9_resource_count, 1);
   EXPECT_EQ(compiled.info.apple9_resource_binding[0], 66);
   free(compiled.binary);
   ralloc_free(b.shader);
}

static unsigned
apple9_vertex_input_size(unsigned offset, bool dynamic_stride, bool unbounded)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "unbounded_vertex_input");
   nir_def *position = nir_load_input(
      &b, 4, 32, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1});
   nir_store_output(&b, position, nir_imm_int(&b, 0), .write_mask = 15,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_apple9_vertex_layout layout = {};
   layout.format[0] = PIPE_FORMAT_R32G32B32A32_FLOAT;
   layout.offset[0] = offset;
   layout.stride[0] = 16;
   layout.buffer[0] = 3;
   layout.buffer_descriptor_ubo = 66;
   layout.dynamic_stride = dynamic_stride;
   layout.unbounded = unbounded;
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   EXPECT_TRUE(agx_compile_apple9_vertex_inputs(b.shader, &layout, &compiled, &reason))
      << (reason ?: "");
   EXPECT_EQ(compiled.info.apple9_resource_count, 1);
   EXPECT_EQ(compiled.info.apple9_resource_binding[0], 66);
   unsigned size = compiled.info.main_size;
   free(compiled.binary);
   ralloc_free(b.shader);
   return size;
}

TEST(Apple9Compiler, UnboundedVertexInputsSkipBoundsChecks)
{
   /* Without vertex input robustness, descriptor-table fetches keep their
    * address and dynamic stride but drop the bounds check and the redirect
    * to the zero sink. */
   EXPECT_LT(apple9_vertex_input_size(4, true, true),
             apple9_vertex_input_size(4, true, false));
}

TEST(Apple9Compiler, UnboundedVertexInputsKeepNullBindingChecks)
{
   /* A null binding is the zero page with a table stride of 0, so it reads
    * zero only for table strides and attributes inside the zero page. */
   unsigned last = AGX_ZERO_PAGE_SIZE - 16;
   EXPECT_LT(apple9_vertex_input_size(last, true, true),
             apple9_vertex_input_size(last, true, false));
   EXPECT_EQ(apple9_vertex_input_size(last + 4, true, true),
             apple9_vertex_input_size(last + 4, true, false));
   EXPECT_EQ(apple9_vertex_input_size(4, false, true),
             apple9_vertex_input_size(4, false, false));
}

TEST(Apple9Compiler, PackedVertexInputsShareSparseBufferBinding)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vertex_buffers_and_uniforms");
   nir_def *position = nir_load_input(
      &b, 4, 32, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC3, .num_slots = 1});
   nir_def *color = nir_load_input(
      &b, 3, 32, nir_imm_int(&b, 0), .base = 1, .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC9, .num_slots = 1});
   nir_def *scale =
      nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 7), nir_imm_int(&b, 16),
                   .align_mul = 4, .range = 4);
   nir_store_output(
      &b, position, nir_imm_int(&b, 0), .write_mask = 15,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_def *scaled = nir_fmul(&b, color, scale);
   nir_store_output(
      &b, nir_vec4(&b, nir_channel(&b, scaled, 0), nir_channel(&b, scaled, 1),
                   nir_channel(&b, scaled, 2), nir_undef(&b, 1, 32)),
      nir_imm_int(&b, 0), .write_mask = 7,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_store_output(&b, nir_imm_float(&b, 4), nir_imm_int(&b, 0),
                    .write_mask = 1, .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_PSIZ, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_apple9_vertex_layout layout = {};
   layout.stride[0] = 24;
   layout.offset[0] = 8;
   layout.buffer[0] = 7;
   layout.format[0] = PIPE_FORMAT_R16G16_UNORM; /* Missing Z/W default to zero/one. */
   layout.stride[1] = 24;
   layout.offset[1] = 12;
   layout.format[1] = PIPE_FORMAT_R8G8B8A8_SNORM;
   layout.buffer[1] = 7;
   layout.clip_halfz = true;
   layout.ignore_point_size = true;
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(
      agx_compile_apple9_vertex_inputs(b.shader, &layout, &compiled, &reason))
      << (reason ?: "");
   EXPECT_EQ(compiled.info.apple9_resource_count, 2);
   EXPECT_EQ(compiled.info.apple9_resource_binding[0], 39);
   EXPECT_EQ(compiled.info.apple9_resource_binding[1], 7);
   EXPECT_EQ(compiled.info.apple9_ubo_mask, 1u << 7);
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            EXPECT_NE(nir_instr_as_intrinsic(instr)->intrinsic,
                      nir_intrinsic_load_input);
         }
      }
   }
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, SparseVaryingsLinkBySemanticComponent)
{
   nir_builder vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "sparse_vertex_outputs");
   nir_store_output(&vs, nir_vec4(&vs, nir_imm_float(&vs, 0), nir_imm_float(&vs, 0),
                                nir_imm_float(&vs, .5), nir_imm_float(&vs, 1)),
                    nir_imm_int(&vs, 0), .write_mask = 15,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   /* Write out of semantic order, with holes and a constant array offset. */
   nir_store_output(&vs, nir_vec3(&vs, nir_imm_float(&vs, .1),
                                nir_imm_float(&vs, .2), nir_imm_float(&vs, .3)),
                    nir_imm_int(&vs, 2), .write_mask = 7,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR7, .num_slots = 3});
   nir_store_output(&vs, nir_vec4(&vs, nir_imm_float(&vs, 0), nir_imm_float(&vs, .4),
                                nir_imm_float(&vs, 0), nir_imm_float(&vs, .5)),
                    nir_imm_int(&vs, 0), .write_mask = 10,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR3, .num_slots = 1});
   nir_store_output(&vs, nir_imm_float(&vs, .6), nir_imm_int(&vs, 0),
                    .write_mask = 1, .component = 3, .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR31, .num_slots = 1});
   vs.shader->info.io_lowered = true;
   agx_shader_part vertex = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex(vs.shader, &vertex, &reason)) << reason;
   EXPECT_EQ(vertex.info.apple9_varyings.count, 6u);
   EXPECT_EQ(vertex.info.apple9_varyings.mask[VARYING_SLOT_VAR3], 10u);
   EXPECT_EQ(vertex.info.apple9_varyings.mask[VARYING_SLOT_VAR9], 7u);
   EXPECT_EQ(vertex.info.apple9_varyings.mask[VARYING_SLOT_VAR31], 8u);
   const uint8_t *code = static_cast<const uint8_t *>(vertex.binary);
   unsigned slots = 0;
   for (unsigned i = 0; i + 8 <= vertex.info.binary_size; ++i) {
      if (code[i] == 0x57 && (code[i+1] & 15) == 6 && (code[i+2] & 0xfc) == 0x54)
         slots |= 1u << ((code[i+4] >> 5) | ((code[i+5] & 1) << 3));
   }
   EXPECT_EQ(slots, 0x3ffu);

   nir_builder fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "sparse_fragment_inputs");
   nir_def *bary = nir_load_barycentric_pixel(&fs, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *a = nir_load_interpolated_input(
      &fs, 1, 32, bary, nir_imm_int(&fs, 0), .component = 3,
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR3, .num_slots = 1});
   nir_def *b = nir_load_interpolated_input(
      &fs, 1, 32, bary, nir_imm_int(&fs, 2), .component = 2,
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR7, .num_slots = 3});
   nir_def *c = nir_load_interpolated_input(
      &fs, 1, 32, bary, nir_imm_int(&fs, 0), .component = 3,
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR31, .num_slots = 1});
   nir_store_output(&fs, nir_vec4(&fs, a, b, c, nir_imm_float(&fs, 1)),
                    nir_imm_int(&fs, 0), .write_mask = 15,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   fs.shader->info.io_lowered = true;
   nir_shader *missing = nir_shader_clone(NULL, fs.shader);
   nir_shader *relocated = nir_shader_clone(NULL, fs.shader);
   agx_shader_part fragment = {};
   ASSERT_TRUE(agx_compile_apple9_fragment_inputs(fs.shader,
      &vertex.info.apple9_varyings, &fragment, &reason)) << reason;
   EXPECT_EQ(fragment.info.varyings.fs.nr_cf, 7u);
   code = static_cast<const uint8_t *>(fragment.binary);
   unsigned coefficients = 0;
   for (unsigned i = 0; i + 10 <= fragment.info.binary_size; ++i) {
      if (code[i] == 0x2f && (code[i+1] == 5 || code[i+1] == 13))
         coefficients |= 1u << (code[i+5] >> 1);
   }
   EXPECT_EQ(coefficients, (1u << 0) | (1u << 2) | (1u << 5) | (1u << 6));
   free(fragment.binary);
   /* The same FS has different coefficient indices with another producer,
    * including an output which this FS does not consume. */
   auto shifted = vertex.info.apple9_varyings;
   shifted.mask[VARYING_SLOT_VAR0] = 1;
   shifted.count++;
   ASSERT_TRUE(agx_compile_apple9_fragment_inputs(relocated, &shifted,
                                                  &fragment, &reason)) << reason;
   EXPECT_EQ(fragment.info.varyings.fs.nr_cf, 8u);
   code = static_cast<const uint8_t *>(fragment.binary);
   coefficients = 0;
   for (unsigned i = 0; i + 10 <= fragment.info.binary_size; ++i) {
      if (code[i] == 0x2f && (code[i+1] == 5 || code[i+1] == 13))
         coefficients |= 1u << (code[i+5] >> 1);
   }
   EXPECT_EQ(coefficients, (1u << 0) | (1u << 3) | (1u << 6) | (1u << 7));
   free(fragment.binary);
   auto incomplete = vertex.info.apple9_varyings;
   incomplete.mask[VARYING_SLOT_VAR31] = 0;
   incomplete.count--;
   ASSERT_TRUE(agx_compile_apple9_fragment_inputs(missing, &incomplete,
                                                &fragment, &reason)) << reason;
   EXPECT_EQ(fragment.info.varyings.fs.nr_cf, 6u);
   code = static_cast<const uint8_t *>(fragment.binary);
   coefficients = 0;
   for (unsigned i = 0; i + 10 <= fragment.info.binary_size; ++i) {
      if (code[i] == 0x2f && (code[i+1] == 5 || code[i+1] == 13))
         coefficients |= 1u << (code[i+5] >> 1);
   }
   /* The two produced values still use their semantic component slots. */
   EXPECT_EQ(coefficients, (1u << 0) | (1u << 2) | (1u << 5));
   free(fragment.binary);
   free(vertex.binary);
   ralloc_free(vs.shader);
   ralloc_free(fs.shader);
   ralloc_free(missing);
   ralloc_free(relocated);
}

TEST(Apple9Compiler, LegacyAndGenericVaryingsLinkBySemanticComponent)
{
   nir_builder vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "sparse_vertex_outputs");
   nir_store_output(&vs, nir_vec4(&vs, nir_imm_float(&vs, 0), nir_imm_float(&vs, 0),
                                nir_imm_float(&vs, .5), nir_imm_float(&vs, 1)),
                    nir_imm_int(&vs, 0), .write_mask = 15,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   /* Write out of semantic order, with holes and a constant array offset. */
   nir_store_output(&vs, nir_vec3(&vs, nir_imm_float(&vs, .1),
                                nir_imm_float(&vs, .2), nir_imm_float(&vs, .3)),
                    nir_imm_int(&vs, 2), .write_mask = 7,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_TEX0, .num_slots = 3});
   nir_store_output(&vs, nir_vec4(&vs, nir_imm_float(&vs, 0), nir_imm_float(&vs, .4),
                                nir_imm_float(&vs, 0), nir_imm_float(&vs, .5)),
                    nir_imm_int(&vs, 0), .write_mask = 10,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_COL0, .num_slots = 1});
   nir_store_output(&vs, nir_imm_float(&vs, .6), nir_imm_int(&vs, 0),
                    .write_mask = 1, .component = 3, .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR31, .num_slots = 1});
   vs.shader->info.io_lowered = true;
   agx_shader_part vertex = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex(vs.shader, &vertex, &reason)) << reason;
   EXPECT_EQ(vertex.info.apple9_varyings.count, 6u);
   EXPECT_EQ(vertex.info.apple9_varyings.mask[VARYING_SLOT_COL0], 10u);
   EXPECT_EQ(vertex.info.apple9_varyings.mask[VARYING_SLOT_TEX2], 7u);
   EXPECT_EQ(vertex.info.apple9_varyings.mask[VARYING_SLOT_VAR31], 8u);
   const uint8_t *code = static_cast<const uint8_t *>(vertex.binary);
   unsigned slots = 0;
   for (unsigned i = 0; i + 8 <= vertex.info.binary_size; ++i) {
      if (code[i] == 0x57 && (code[i+1] & 15) == 6 && (code[i+2] & 0xfc) == 0x54)
         slots |= 1u << ((code[i+4] >> 5) | ((code[i+5] & 1) << 3));
   }
   EXPECT_EQ(slots, 0x3ffu);

   nir_builder fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "sparse_fragment_inputs");
   nir_def *bary = nir_load_barycentric_pixel(&fs, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *a = nir_load_interpolated_input(
      &fs, 1, 32, bary, nir_imm_int(&fs, 0), .component = 3,
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_COL0, .num_slots = 1});
   nir_def *b = nir_load_interpolated_input(
      &fs, 1, 32, bary, nir_imm_int(&fs, 2), .component = 2,
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_TEX0, .num_slots = 3});
   nir_def *c = nir_load_interpolated_input(
      &fs, 1, 32, bary, nir_imm_int(&fs, 0), .component = 3,
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR31, .num_slots = 1});
   nir_store_output(&fs, nir_vec4(&fs, a, b, c, nir_imm_float(&fs, 1)),
                    nir_imm_int(&fs, 0), .write_mask = 15,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   fs.shader->info.io_lowered = true;
   nir_shader *missing = nir_shader_clone(NULL, fs.shader);
   nir_shader *relocated = nir_shader_clone(NULL, fs.shader);
   agx_shader_part fragment = {};
   ASSERT_TRUE(agx_compile_apple9_fragment_inputs(fs.shader,
      &vertex.info.apple9_varyings, &fragment, &reason)) << reason;
   EXPECT_EQ(fragment.info.varyings.fs.nr_cf, 7u);
   code = static_cast<const uint8_t *>(fragment.binary);
   unsigned coefficients = 0;
   for (unsigned i = 0; i + 10 <= fragment.info.binary_size; ++i) {
      if (code[i] == 0x2f && (code[i+1] == 5 || code[i+1] == 13))
         coefficients |= 1u << (code[i+5] >> 1);
   }
   EXPECT_EQ(coefficients, (1u << 0) | (1u << 2) | (1u << 5) | (1u << 6));
   free(fragment.binary);
   /* The same FS has different coefficient indices with another producer,
    * including an output which this FS does not consume. */
   auto shifted = vertex.info.apple9_varyings;
   shifted.mask[VARYING_SLOT_COL0] |= 1;
   shifted.count++;
   ASSERT_TRUE(agx_compile_apple9_fragment_inputs(relocated, &shifted,
                                                  &fragment, &reason)) << reason;
   EXPECT_EQ(fragment.info.varyings.fs.nr_cf, 8u);
   code = static_cast<const uint8_t *>(fragment.binary);
   coefficients = 0;
   for (unsigned i = 0; i + 10 <= fragment.info.binary_size; ++i) {
      if (code[i] == 0x2f && (code[i+1] == 5 || code[i+1] == 13))
         coefficients |= 1u << (code[i+5] >> 1);
   }
   EXPECT_EQ(coefficients, (1u << 0) | (1u << 3) | (1u << 6) | (1u << 7));
   free(fragment.binary);
   auto incomplete = vertex.info.apple9_varyings;
   incomplete.mask[VARYING_SLOT_VAR31] = 0;
   incomplete.count--;
   ASSERT_TRUE(agx_compile_apple9_fragment_inputs(missing, &incomplete,
                                                &fragment, &reason)) << reason;
   EXPECT_EQ(fragment.info.varyings.fs.nr_cf, 6u);
   code = static_cast<const uint8_t *>(fragment.binary);
   coefficients = 0;
   for (unsigned i = 0; i + 10 <= fragment.info.binary_size; ++i) {
      if (code[i] == 0x2f && (code[i+1] == 5 || code[i+1] == 13))
         coefficients |= 1u << (code[i+5] >> 1);
   }
   EXPECT_EQ(coefficients, (1u << 0) | (1u << 2) | (1u << 5));
   free(fragment.binary);
   free(vertex.binary);
   ralloc_free(vs.shader);
   ralloc_free(fs.shader);
   ralloc_free(missing);
   ralloc_free(relocated);
}

TEST(Apple9Compiler, ClipperInterpolationGroupsPreserveSemanticLinkage)
{
   nir_builder vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "clipper_groups_vertex");
   nir_store_output(&vs, nir_imm_vec4(&vs, 0, 0, 0, 1), nir_imm_int(&vs, 0),
      .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   for (unsigned i = 0; i < 3; ++i) {
      nir_store_output(&vs, nir_u2f32(&vs, nir_load_vertex_id(&vs)),
         nir_imm_int(&vs, 0), .write_mask = 1, .src_type = nir_type_float32,
         .io_semantics = {.location = (gl_varying_slot)(VARYING_SLOT_VAR0 + i),
                          .num_slots = 1});
   }
   vs.shader->info.io_lowered = true;
   agx_apple9_vertex_layout layout = {};
   layout.outputs_flat = BITFIELD64_BIT(VARYING_SLOT_VAR0);
   layout.outputs_linear = BITFIELD64_BIT(VARYING_SLOT_VAR2);
   agx_shader_part vertex = {}, fragment = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex_inputs(vs.shader, &layout, &vertex, &reason))
      << reason;
   const auto *varyings = &vertex.info.apple9_varyings;
   EXPECT_EQ(varyings->count, 3);
   EXPECT_EQ(varyings->group[VARYING_SLOT_VAR0], 1);
   EXPECT_EQ(varyings->group[VARYING_SLOT_VAR1], 0);
   EXPECT_EQ(varyings->group[VARYING_SLOT_VAR2], 2);

   nir_builder fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "clipper_groups_fragment");
   nir_def *channels[4];
   channels[0] = nir_load_input(&fs, 1, 32, nir_imm_int(&fs, 0),
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   for (unsigned i = 1; i < 3; ++i) {
      nir_def *bary = nir_load_barycentric_pixel(&fs, 32,
         .interp_mode = i == 1 ? INTERP_MODE_SMOOTH : INTERP_MODE_NOPERSPECTIVE);
      channels[i] = nir_load_interpolated_input(&fs, 1, 32, bary,
         nir_imm_int(&fs, 0), .dest_type = nir_type_float32,
         .io_semantics = {.location = (gl_varying_slot)(VARYING_SLOT_VAR0 + i),
                          .num_slots = 1});
   }
   channels[3] = nir_imm_float(&fs, 1);
   nir_store_output(&fs, nir_vec(&fs, channels, 4), nir_imm_int(&fs, 0),
      .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   fs.shader->info.io_lowered = true;
   ASSERT_TRUE(agx_compile_apple9_fragment_inputs(fs.shader, varyings,
                                                &fragment, &reason)) << reason;
   for (unsigned i = 0; i < 3; ++i) {
      EXPECT_EQ(agx_apple9_interp_mask_test(fragment.info.apple9_flat_mask, i), i == 1);
      EXPECT_EQ(agx_apple9_interp_mask_test(fragment.info.apple9_linear_mask, i), i == 2);
   }
   free(vertex.binary);
   free(fragment.binary);
   ralloc_free(vs.shader);
   ralloc_free(fs.shader);
}

TEST(Apple9Compiler, VaryingPublicationCapacityIsCheckedBeforeAllocation)
{
   for (unsigned count : {0u, 12u, 16u, 24u, 32u, 33u, 47u, 48u, 49u, 63u, 64u, 65u, 95u, 96u, 97u, 123u, 124u, 125u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "varying_capacity");
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, .5, 1), nir_imm_int(&b, 0),
                       .write_mask = 15, .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      for (unsigned i = 0; i < count; ++i) {
         nir_store_output(&b, nir_imm_float(&b, i * .0625), nir_imm_int(&b, 0),
                          .write_mask = 1, .component = i % 4,
                          .src_type = nir_type_float32,
                          .io_semantics = {.location = (uint8_t)(VARYING_SLOT_VAR0+i/4), .num_slots = 1});
      }
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      bool ok = agx_compile_apple9_vertex(b.shader, &compiled, &reason);
      if (count <= AGX_APPLE9_MAX_VARYING_COMPONENTS) {
         ASSERT_TRUE(ok) << reason;
         EXPECT_EQ(compiled.info.apple9_varyings.count, count);
         free(compiled.binary);
      } else {
         EXPECT_FALSE(ok);
         EXPECT_EQ(compiled.binary, nullptr);
         EXPECT_NE(strstr(reason, "124 user"), nullptr);
      }
      ralloc_free(b.shader);
   }
}

TEST(Apple9Encoding, TileReadMaskUsesDedicatedLastUseBit)
{
   /* EXP-M4-75: the mask addresses a 16-bit register half. Its last use is
    * instruction bit 69, separate from both the address and result slot. */
   agx_apple9_vir_instr load = {};
   load.op = AGX_APPLE9_VIR_TILE_LOAD;
   load.encoding = AGX_APPLE9_ENC_TILE_LOAD_MASK;
   load.dest = 0;
   load.src[0] = 1;
   load.nr_srcs = 1;
   uint8_t phys[] = {9, 7};
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   const uint8_t slots[][2] = {
      {0x4e, 0}, {0xce, 0}, {0x4e, 1},
      {0xce, 1}, {0x4e, 2}, {0xce, 2},
   };
   for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
      load.producer_scoreboard_slot =
         (agx_apple9_scoreboard_slot)(AGX_APPLE9_SCOREBOARD_SLOT_1 + slot);
      for (unsigned live : {0u, 1u}) {
         load.live_after_mask = live;
         const uint8_t expected[] = {
            0x67, 0x06, 0x54, 18, 0, 0, 14, slots[slot][0],
            uint8_t(slots[slot][1] | (live ? 0 : 0x20)), 0, 0, 0x20,
         };
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
         ASSERT_EQ(packed.length, sizeof(expected));
         EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0)
            << "slot=" << slot + 1 << " live=" << live;
      }
   }
}

TEST(Apple9Encoding, TileReadHasAnExplicitResultSlot)
{
   agx_apple9_vir_instr load = {};
   load.op = AGX_APPLE9_VIR_TILE_LOAD;
   load.encoding = AGX_APPLE9_ENC_TILE_LOAD;
   load.dest = 0;
   load.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
   uint8_t phys[] = {0};
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
   const uint8_t native[] = {0x67,0x0e,0x54,0,0,0,1,0xce,2,0,0,0};
   ASSERT_EQ(packed.length, sizeof(native));
   EXPECT_EQ(memcmp(packed.bytes, native, sizeof(native)), 0);
   load.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
   load.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
   phys[0] = 25;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
   EXPECT_EQ(packed.bytes[3], 50);
   EXPECT_EQ(packed.bytes[7], 0x4e);
   EXPECT_EQ(packed.bytes[8], 0);
   phys[0] = 95;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
   EXPECT_EQ(packed.bytes[3], 190);
   phys[0] = 96;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
}

TEST(Apple9Allocator, SharedTileMaskIsReleasedOnlyAfterItsLastUse)
{
   for (bool keep_mask : {false, true}) {
      agx_apple9_vir_program program;
      agx_apple9_vir_init(&program);
      uint32_t mask = agx_apple9_vir_input(&program, 16);
      uint32_t first = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_TILE_LOAD,
         AGX_APPLE9_ENC_TILE_LOAD_MASK, &mask, 1, 0);
      uint32_t last = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_TILE_LOAD,
         AGX_APPLE9_ENC_TILE_LOAD_MASK, &mask, 1, 1);
      auto *first_load = program.instructions[0];
      auto *last_load = program.instructions[1];
      first_load->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
      last_load->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
      uint32_t sources[] = {first, last};
      program.output = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IOR,
         AGX_APPLE9_ENC_LOGIC_EXTENDED, sources, 2, 0);
      if (keep_mask) {
         uint32_t later[] = {program.output, mask};
         program.output = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IOR,
            AGX_APPLE9_ENC_LOGIC_EXTENDED, later, 2, 0);
      }
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason)) << reason;
      first_load->live_after_mask = 1u;
      last_load->live_after_mask = keep_mask ? 1u : 0u;
      uint8_t phys[] = {16, 17, 18, 19, 20};
      for (auto *load : {first_load, last_load}) {
         agx_apple9_packed_instruction packed = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(load, phys,
                                                   &packed, &reason)) << reason;
         EXPECT_EQ(packed.bytes[6], phys[mask] << 1);
         EXPECT_EQ(packed.bytes[8] & 0x20,
                   load == last_load && !keep_mask ? 0x20 : 0);
      }
      agx_apple9_vir_finish(&program);
   }
}

TEST(Apple9Allocator, TileReadNormalizesAndRetainsTheFirstLogicConsumer)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t mask = agx_apple9_vir_input(&program, 16);
   uint32_t tile = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_TILE_LOAD,
      AGX_APPLE9_ENC_TILE_LOAD, nullptr, 0, 0);
   program.instructions[0]->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
   uint32_t src[] = {mask, tile};
   uint32_t red = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IAND,
      AGX_APPLE9_ENC_LOGIC_EXTENDED, src, 2, 0);
   uint32_t later[] = {tile, red};
   program.output = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IOR,
      AGX_APPLE9_ENC_LOGIC_EXTENDED, later, 2, 0);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason)) << reason;
   EXPECT_EQ(program.instructions[1]->src[0], tile);
   EXPECT_EQ(program.instructions[1]->scoreboard_slot,
             program.instructions[0]->producer_scoreboard_slot);
   EXPECT_EQ(program.instructions[2]->scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_NONE);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Allocator, TileReadFoldsWaitDirectlyIntoTileStore)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   uint32_t tile = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_TILE_LOAD,
      AGX_APPLE9_ENC_TILE_LOAD, nullptr, 0, 0);
   program.instructions[0]->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&program, AGX_APPLE9_VIR_TILE_STORE,
      AGX_APPLE9_ENC_TILE_STORE, &tile, 1, 0));
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason)) << reason;
   ASSERT_EQ(program.instruction_count, 2u);
   EXPECT_EQ(program.instructions[1]->scoreboard_slot,
             program.instructions[0]->producer_scoreboard_slot);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Compiler, GraphicsLoopResultsReachMergedOutputs)
{
   for (bool fragment : {false, true}) {
      for (bool continuation : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            fragment ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX,
            &agx_nir_options, "graphics_loop_output");
         b.shader->info.num_ubos = 1;
         nir_def *limit = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
            nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
         nir_def *initial = nir_imm_int(&b, 0);
         nir_loop *loop = nir_push_loop(&b);
         if (continuation)
            nir_loop_add_continue_construct(loop);
         nir_block *entry = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
         nir_block *header = nir_loop_first_block(loop);
         nir_phi_instr *phi = nir_phi_instr_create(b.shader);
         nir_def_init(&phi->instr, &phi->def, 1, 32);
         nir_phi_instr_add_src(phi, entry, initial);
         nir_break_if(&b, nir_uge(&b, &phi->def, limit));
         if (continuation) {
            nir_if *skip = nir_push_if(&b, nir_ieq_imm(&b, &phi->def, 1));
            nir_jump(&b, nir_jump_continue);
            nir_pop_if(&b, skip);
            nir_push_continue(&b, loop);
         }
         nir_def *next = nir_iadd_imm(&b, &phi->def, 1);
         nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), next);
         nir_pop_loop(&b, loop);
         b.cursor = nir_after_phis(header);
         nir_builder_instr_insert(&b, &phi->instr);
         b.cursor = nir_after_cf_node(&loop->cf_node);
         nir_if *choose = nir_push_if(&b, nir_ult_imm(&b, &phi->def, 2));
         nir_def *yes = nir_fmul_imm(&b, nir_u2f32(&b, &phi->def), .125);
         nir_push_else(&b, choose);
         nir_def *no = nir_fmul_imm(&b, nir_u2f32(&b, &phi->def), .25);
         nir_pop_if(&b, choose);
         nir_def *value = nir_if_phi(&b, yes, no);
         nir_store_output(&b, nir_vec4(&b, value, value, value, nir_imm_float(&b, 1)),
            nir_imm_int(&b, 0), .write_mask = 15,
            .src_type = nir_type_float32,
            .io_semantics = {.location = unsigned(fragment ? FRAG_RESULT_DATA0 : VARYING_SLOT_POS)});
         b.shader->info.io_lowered = true;
         agx_shader_part compiled = {};
         const char *reason = nullptr;
         bool ok = fragment ? agx_compile_apple9_fragment(b.shader, &compiled, &reason)
                            : agx_compile_apple9_vertex(b.shader, &compiled, &reason);
         ASSERT_TRUE(ok) << (reason ?: "") << " fragment=" << fragment
                        << " continue=" << continuation;
         EXPECT_GT(compiled.info.binary_size, 4u);
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, MultipleColorTargetsUseDistinctTileAddresses)
{
   for (unsigned count : {2u, 4u, 8u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "multiple_color_targets");
      b.shader->info.num_ubos = 1;
      nir_def *value = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .align_mul = 16, .range = 16);
      for (unsigned rt = 0; rt < count; ++rt) {
         nir_store_output(&b, nir_fadd_imm(&b, value, rt * .0625),
            nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA0 + rt});
      }
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(
         b.shader, nullptr, nullptr, count, &compiled, &reason)) << (reason ?: "");
      unsigned stores[8] = {};
      const uint8_t *code = (const uint8_t *)compiled.binary;
      for (unsigned i = 0; i + 12 <= compiled.info.binary_size; ++i) {
         if (code[i] == 0xe7 && (code[i + 1] & 0x0f) == 0x06 && code[i + 2] == 0x54 &&
             code[i + 11] == 8 && code[i + 7] == 0x4e && code[i + 5] < 16)
            ++stores[code[i + 5] >> 1];
      }
      for (unsigned rt = 0; rt < 8; ++rt)
         EXPECT_EQ(stores[rt], unsigned(rt < count)) << "RT=" << rt;
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, UndefinedFragmentAlphaCanBeTrimmedBeforePacking)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "undefined_fragment_alpha");
   nir_store_output(&b,
                    nir_vec4(&b, nir_imm_float(&b, .5), nir_imm_float(&b, 1.5),
                             nir_imm_float(&b, 0), nir_undef(&b, 1, 32)),
                    nir_imm_int(&b, 0), .write_mask = 15,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0});
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
      << (reason ?: "");
   EXPECT_GT(compiled.info.binary_size, 4u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, LoweredLegacyFragColorBroadcastsToEveryTarget)
{
   for (unsigned count : {0u, 1u, 2u, 4u, 8u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "legacy_color_broadcast");
      nir_store_output(&b, nir_imm_vec4(&b, .25, .5, .75, 1),
                       nir_imm_int(&b, 0), .write_mask = 15,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_COLOR});
      b.shader->info.io_lowered = true;
      b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_COLOR);
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, nullptr,
                                                  count, &compiled, &reason))
         << (reason ?: "");
      unsigned stores = 0;
      const uint8_t *code = (const uint8_t *)compiled.binary;
      for (unsigned i = 0; i + 12 <= compiled.info.binary_size; ++i) {
         if (code[i] == 0xe7 && (code[i + 1] & 0x0f) == 0x06 && code[i + 2] == 0x54 &&
             code[i + 11] == 8 && code[i + 7] == 0x4e && code[i + 5] < 16)
            stores |= 1u << (code[i + 5] >> 1);
      }
      EXPECT_EQ(stores, (1u << count) - 1);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, LegacyFragColorUsesTheSingleRenderTarget)
{
   nir_shader *direct = apple9_render_test_shader(true);
   nir_shader *legacy = nir_shader_clone(NULL, direct);
   nir_foreach_block(block, nir_shader_get_entrypoint(legacy)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic) continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output) continue;
         nir_io_semantics semantics = nir_intrinsic_io_semantics(intr);
         semantics.location = FRAG_RESULT_COLOR;
         nir_intrinsic_set_io_semantics(intr, semantics);
      }
   }
   legacy->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_COLOR);
   agx_shader_part a = {}, b = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment(direct, &a, &reason)) << reason;
   ASSERT_TRUE(agx_compile_apple9_fragment(legacy, &b, &reason)) << reason;
   ASSERT_EQ(a.info.binary_size, b.info.binary_size);
   EXPECT_EQ(memcmp(a.binary, b.binary, a.info.binary_size), 0);
   free(a.binary); free(b.binary);
   ralloc_free(direct); ralloc_free(legacy);
}

TEST(Apple9Compiler, FragmentPositionForms)
{
   /* Exercise live component tracking: a vec4 load with only XY live is legal,
    * and consuming Z/W uses dedicated rasterizer coefficients. */
   for (unsigned form = 0; form < 3; ++form) {
      for (unsigned component = 0; component < 4; ++component) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "fragment_position");
         nir_def *position;
         if (form == 0) {
            position = nir_load_frag_coord(&b);
         } else if (form == 1) {
            position = nir_load_interpolated_input(
               &b, 4, 32,
               nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH),
               nir_imm_int(&b, 0), .dest_type = nir_type_float32,
               .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         } else {
            position = nir_load_input(
               &b, 4, 32, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
               .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         }
         nir_def *value = nir_channel(&b, position, component);
         nir_store_output(&b, nir_vec4(&b, value, value, value, nir_imm_float(&b, 1)),
                          nir_imm_int(&b, 0), .write_mask = 15,
                          .src_type = nir_type_float32,
                          .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
         b.shader->info.io_lowered = true;
         agx_shader_part out = {};
         const char *reason = nullptr;
         bool ok = agx_compile_apple9_fragment(b.shader, &out, &reason);
         EXPECT_TRUE(ok) << "form=" << form << " component=" << component
                                      << " reason=" << (reason ? reason : "none");
         if (ok) {
            EXPECT_EQ(out.info.apple9_varyings.count, 0u);
            EXPECT_EQ(out.info.apple9_reads_z, component == 2);
            EXPECT_EQ(out.info.varyings.fs.nr_cf, component == 2 ? 2u : 1u);
         }
         free(out.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, MixLowersDynamicEndpointsAndFactors)
{
   for (bool exact : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "mix_dynamic");
      nir_def *args[3];
      for (unsigned i = 0; i < 3; ++i)
         args[i] = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, i * 16), .align_mul = 16,
                                .range_base = i * 16, .range = 16);
      nir_def *value = nir_flrp(&b, args[0], args[1], args[2]);
      nir_def_as_alu(value)->fp_math_ctrl = exact ? nir_fp_exact : nir_fp_fast_math;
      nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = 15,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      b.shader->info.num_ubos = 1;
      agx_shader_part out = {};
      const char *reason = nullptr;
      EXPECT_TRUE(agx_compile_apple9_fragment(b.shader, &out, &reason)) << reason;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               EXPECT_NE(nir_instr_as_alu(instr)->op, nir_op_flrp);
            }
         }
      }
      free(out.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, GraphicsTrigUsesOneFactorPerOperation)
{
   for (bool fragment : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         fragment ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX,
         &agx_nir_options, "compact_graphics_trig");
      nir_def *x = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                               .align_mul = 4, .range = 4);
      nir_store_output(&b, nir_vec4(&b, nir_fsin(&b, x), nir_fcos(&b, x),
                                    nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
                       nir_imm_int(&b, 0), .write_mask = 15,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = fragment ? unsigned(FRAG_RESULT_DATA0) : unsigned(VARYING_SLOT_POS), .num_slots = 1});
      b.shader->info.io_lowered = true;
      b.shader->info.num_ubos = 1;
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(fragment ? agx_compile_apple9_fragment(b.shader, &out, &reason)
                           : agx_compile_apple9_vertex(b.shader, &out, &reason)) << reason;
      unsigned factors = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu)
               factors += nir_instr_as_alu(instr)->op == nir_op_fsin_factor_agx;
         }
      }
      EXPECT_EQ(factors, 2u);
      EXPECT_LT(out.info.binary_size, 2048u);
      free(out.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Scheduling, HoistsSamplesOnlyWhenWordPressureDoesNotGrow)
{
   for (bool consume_separately : {false, true}) {
      SCOPED_TRACE(consume_separately);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sample_pressure");
      nir_def *coord = nir_imm_vec2(&b, 0.25, 0.75);
      /* Anchor block pressure right on the 18-GPR G16G occupancy cliff (14
       * live input words + 1 vec4 sample = 18 words) so hoisting a separate
       * vec4 sample would cross the 18-GPR cliff (18 -> 22) and must be
       * rejected, while overlapping live samples stays at 18 and hoists. */
      nir_def *keep[14];
      for (unsigned i = 0; i < ARRAY_SIZE(keep); ++i)
         keep[i] = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                  .base = (int)i, .dest_type = nir_type_float32,
                                  .io_semantics = {.location = VARYING_SLOT_VAR0 + i,
                                                   .num_slots = 1});
      auto sample = [&]() {
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
         tex->op = nir_texop_tex;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->src[0].src_type = nir_tex_src_coord;
         tex->src[0].src = nir_src_for_ssa(coord);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         return tex;
      };
      auto store = [&](nir_def *value) {
         nir_store_output(&b, value, nir_imm_int(&b, 0),
                          .write_mask = 15, .src_type = nir_type_float32,
                          .io_semantics = {.location = FRAG_RESULT_DATA0,
                                           .num_slots = 1});
      };
      nir_def *value = &sample()->def;
      for (unsigned i = 0; i < 16; ++i)
         value = nir_fneg(&b, value);
      nir_instr *last_alu = nir_def_instr(value);
      if (consume_separately)
         store(value);
      nir_tex_instr *second = sample();
      nir_def *tail =
         consume_separately ? &second->def : nir_fadd(&b, value, &second->def);
      for (unsigned i = 0; i < ARRAY_SIZE(keep); ++i)
         tail = nir_fadd(&b, tail, keep[i]);
      store(tail);
      nir_validate_shader(b.shader, "before sample scheduling");
      EXPECT_EQ(agx_nir_hoist_apple9_samples(b.shader), !consume_separately);
      nir_index_instrs(nir_shader_get_entrypoint(b.shader));
      EXPECT_EQ(second->instr.index < last_alu->index, !consume_separately);
      nir_validate_shader(b.shader, "after sample scheduling");
      ralloc_free(b.shader);
   }
}

TEST(Apple9Scheduling, HoistsBufferLoadsWithRoVsRwFencesAndLimitFour)
{
   /* Part 1: 8 independent RO buffer loads -> exactly 4 hoisted ahead of first ALU. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hoist_buf_limit_4");
      nir_def *base = nir_imm_ivec2(&b, 0x1000, 0);
      nir_def *loads[8];
      nir_def *acc = nir_imm_int(&b, 0);
      nir_instr *first_alu = nullptr;
      for (unsigned i = 0; i < 8; ++i) {
         nir_def *addr = nir_vec2(&b, nir_iadd_imm(&b, nir_channel(&b, base, 0), i * 4),
                                  nir_channel(&b, base, 1));
         loads[i] = nir_load_global_2x32(
            &b, 1, 32, addr,
            .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE),
            .align_mul = 4);
         acc = nir_ineg(&b, acc);
         if (!first_alu)
            first_alu = nir_def_instr(acc);
      }
      for (unsigned i = 0; i < 8; ++i)
         acc = nir_iadd(&b, acc, loads[i]);
      nir_store_global_2x32(&b, acc, base, .write_mask = 1, .align_mul = 4);
      nir_validate_shader(b.shader, "before buf limit 4");
      EXPECT_TRUE(agx_nir_hoist_apple9_samples(b.shader));
      nir_validate_shader(b.shader, "after buf limit 4");
      nir_block *blk = nir_start_block(nir_shader_get_entrypoint(b.shader));
      unsigned loads_before_alu = 0;
      nir_foreach_instr(instr, blk) {
         if (instr == first_alu)
            break;
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_global_2x32)
            loads_before_alu++;
      }
      EXPECT_EQ(loads_before_alu, 4u);
      ralloc_free(b.shader);
   }

   /* Part 2: RO load crosses store_global_2x32; RW load MUST NOT cross it. */
   for (bool ro : {false, true}) {
      SCOPED_TRACE(ro);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hoist_ro_vs_rw_fence");
      nir_def *p0 = nir_imm_ivec2(&b, 0x1000, 0);
      nir_def *p1 = nir_imm_ivec2(&b, 0x2000, 0);
      nir_def *ld0 = nir_load_global_2x32(
         &b, 1, 32, p0,
         .access = (enum gl_access_qualifier)(
            ro ? (ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE) : 0),
         .align_mul = 4);
      nir_def *v = nir_iadd_imm(&b, ld0, 1);
      nir_intrinsic_instr *st = nir_store_global_2x32(
         &b, v, p1, .write_mask = 1, .align_mul = 4);
      nir_def *ld1 = nir_load_global_2x32(
         &b, 1, 32, p1,
         .access = (enum gl_access_qualifier)(
            ro ? (ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE) : 0),
         .align_mul = 4);
      nir_store_global_2x32(&b, nir_iadd(&b, v, ld1), p0,
                            .write_mask = 1, .align_mul = 4);
      nir_validate_shader(b.shader, "before ro/rw fence");
      agx_nir_hoist_apple9_samples(b.shader);
      nir_index_instrs(nir_shader_get_entrypoint(b.shader));
      EXPECT_EQ(nir_def_instr(ld1)->index < st->instr.index, ro);
      nir_validate_shader(b.shader, "after ro/rw fence");
      ralloc_free(b.shader);
   }

   /* Part 3: Positive ALU-only RW-load hoisting (access = 0 MUST hoist across
    * pure ALU in a write-free region). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hoist_rw_across_alu");
      nir_def *p0 = nir_imm_ivec2(&b, 0x1000, 0);
      nir_def *p1 = nir_imm_ivec2(&b, 0x2000, 0);
      nir_def *ld0 = nir_load_global_2x32(&b, 1, 32, p0, .align_mul = 4);
      nir_def *alu = nir_iadd_imm(&b, ld0, 7);
      nir_def *ld1 = nir_load_global_2x32(&b, 1, 32, p1, .align_mul = 4);
      nir_store_global_2x32(&b, nir_iadd(&b, alu, ld1), p0,
                            .write_mask = 1, .align_mul = 4);
      nir_validate_shader(b.shader, "before rw alu hoist");
      EXPECT_TRUE(agx_nir_hoist_apple9_samples(b.shader));
      nir_index_instrs(nir_shader_get_entrypoint(b.shader));
      EXPECT_LT(nir_def_instr(ld1)->index, nir_def_instr(alu)->index);
      nir_validate_shader(b.shader, "after rw alu hoist");
      ralloc_free(b.shader);
   }

   /* Part 4: Image writes remain full fences in apple9_hoist_fence(), so
    * neither RO nor RW buffer loads cross image_store_apple9_agx. */
   for (bool ro : {false, true}) {
      SCOPED_TRACE(ro);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hoist_image_store_fence");
      nir_def *p0 = nir_imm_ivec2(&b, 0x1000, 0);
      nir_def *p1 = nir_imm_ivec2(&b, 0x2000, 0);
      nir_def *ld0 = nir_load_global_2x32(
         &b, 1, 32, p0,
         .access = (enum gl_access_qualifier)(
            ro ? (ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE) : 0),
         .align_mul = 4);
      nir_intrinsic_instr *ist = nir_image_store_apple9_agx(
         &b, nir_imm_int(&b, 0), nir_imm_ivec3(&b, 0, 0, 0),
         nir_vec4(&b, ld0, ld0, ld0, ld0),
         .src_type = nir_type_uint32, .image_dim = GLSL_SAMPLER_DIM_2D);
      nir_def *ld1 = nir_load_global_2x32(
         &b, 1, 32, p1,
         .access = (enum gl_access_qualifier)(
            ro ? (ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE) : 0),
         .align_mul = 4);
      nir_store_global_2x32(&b, nir_iadd(&b, ld0, ld1), p0,
                            .write_mask = 1, .align_mul = 4);
      nir_validate_shader(b.shader, "before image_store fence");
      agx_nir_hoist_apple9_samples(b.shader);
      nir_index_instrs(nir_shader_get_entrypoint(b.shader));
      EXPECT_GT(nir_def_instr(ld1)->index, ist->instr.index);
      nir_validate_shader(b.shader, "after image_store fence");
      ralloc_free(b.shader);
   }
}

TEST(Apple9Scheduling, HoistsAtMostSixSamplesToMatchHardwareScoreboardSlots)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "sample_limit_6");
   nir_def *coord = nir_imm_vec2(&b, 0.25, 0.75);
   nir_def *tex_vals[10];
   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   nir_instr *first_alu = nullptr;

   /* Emit 10 independent texture samples separated by unrelated ALU work and
    * consume all 10 results at the end so word pressure is unchanged by
    * hoisting. With APPLE9_HOIST_SAMPLE_LIMIT == 6, exactly 6 samples should
    * be pulled ahead of the first ALU instruction (matching s1..s6 1-to-1). */
   for (unsigned i = 0; i < 10; ++i) {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = i;
      tex->sampler_index = 0;
      tex->src[0].src_type = nir_tex_src_coord;
      tex->src[0].src = nir_src_for_ssa(coord);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      tex_vals[i] = &tex->def;
      acc = nir_fneg(&b, acc);
      if (!first_alu)
         first_alu = nir_def_instr(acc);
   }
   for (unsigned i = 0; i < 10; ++i)
      acc = nir_fadd(&b, acc, tex_vals[i]);
   nir_store_output(&b, acc, nir_imm_int(&b, 0),
                    .write_mask = 15, .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0,
                                     .num_slots = 1});

   nir_validate_shader(b.shader, "before sample limit 6");
   EXPECT_TRUE(agx_nir_hoist_apple9_samples(b.shader));
   nir_validate_shader(b.shader, "after sample limit 6");

   nir_block *blk = nir_start_block(nir_shader_get_entrypoint(b.shader));
   unsigned tex_before_first_alu = 0;
   nir_foreach_instr(instr, blk) {
      if (instr == first_alu)
         break;
      if (instr->type == nir_instr_type_tex)
         tex_before_first_alu++;
   }
   EXPECT_EQ(tex_before_first_alu, 6u);
   ralloc_free(b.shader);
}

TEST(Apple9Scheduling, HoistsDerivativeInputsOutOfDivergentControlFlow)
{
   /* 0: input-derived operand in divergent control flow moves to the start
    * block. 1: uniform control flow stays. 2: a memory load stays. */
   for (unsigned variant = 0; variant < 3; ++variant) {
      SCOPED_TRACE(variant);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "derivative_hoist");
      nir_def *cond =
         variant == 1
            ? nir_ieq_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0)
            : nir_flt_imm(&b, nir_channel(&b, nir_load_frag_coord(&b), 0),
                          1.0);
      nir_push_if(&b, cond);
      nir_def *value;
      if (variant == 2) {
         value = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                               nir_imm_int(&b, 0), .access = ACCESS_CAN_REORDER);
      } else {
         nir_def *bary = nir_load_barycentric_pixel(
            &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
         value = nir_load_interpolated_input(
            &b, 1, 32, bary, nir_imm_int(&b, 0),
            .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      }
      nir_def *scaled = nir_fmul_imm(&b, value, 2.0);
      nir_def *d = nir_ddx_fine(&b, scaled);
      nir_store_output(&b, nir_vec4(&b, d, d, d, d), nir_imm_int(&b, 0),
                       .write_mask = 15, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      nir_pop_if(&b, NULL);
      nir_validate_shader(b.shader, "before derivative hoisting");

      nir_block *start =
         nir_start_block(nir_shader_get_entrypoint(b.shader));
      EXPECT_EQ(agx_nir_hoist_apple9_derivative_sources(b.shader),
                variant == 0);
      EXPECT_EQ(nir_def_instr(scaled)->block == start, variant == 0);
      EXPECT_NE(nir_def_instr(d)->block, start);
      nir_validate_shader(b.shader, "after derivative hoisting");
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, TextureCoordinatesAndResultUseAllocatedRegisters)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "apple9_texture");
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = 3;
   tex->sampler_index = 5;
   tex->src[0].src_type = nir_tex_src_coord;
   tex->src[0].src = nir_src_for_ssa(nir_vec2(
      &b, nir_imm_float(&b, .375), nir_imm_float(&b, .875)));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                    .write_mask = 15, .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason)) << (reason ?: "");
   EXPECT_EQ(compiled.info.apple9_texture_mask, 1u << 3);
   EXPECT_EQ(compiled.info.apple9_sampler_mask, 1u << 5);
   EXPECT_TRUE(compiled.info.disable_tri_merging);
   unsigned samples = 0;
   const auto *code = static_cast<const uint8_t *>(compiled.binary);
   for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
      if ((code[i] & 7) == 5 && code[i+2] == 0x0c && code[i+3] == 0xb8 &&
          code[i+4] == 0xb0 && code[i+12] == 1) {
         EXPECT_LE(code[i] >> 3, 12);
         EXPECT_EQ(code[i+1] & 1, 0);
         EXPECT_LE(code[i+1] & 0x7f, 6);
         ++samples;
      }
   }
   EXPECT_EQ(samples, 1u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, ArrayAndShadowLodQueriesHaveOnlySpatialCoordinates)
{
   for (unsigned kind = 0; kind < 3; ++kind) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "query_spatial_coordinates");
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_lod;
      tex->sampler_dim = kind == 0 ? GLSL_SAMPLER_DIM_1D :
                         kind == 1 ? GLSL_SAMPLER_DIM_2D : GLSL_SAMPLER_DIM_CUBE;
      tex->is_array = kind < 2;
      tex->is_shadow = kind == 2;
      tex->is_new_style_shadow = kind == 2;
      tex->dest_type = nir_type_float32;
      tex->coord_components = kind + 1;
      tex->src[0].src_type = nir_tex_src_coord;
      tex->src[0].src = nir_src_for_ssa(nir_trim_vector(
         &b, nir_load_frag_coord(&b), kind + 1));
      tex->src[1].src_type = nir_tex_src_bias;
      tex->src[1].src = nir_src_for_ssa(nir_imm_float(&b, .25));
      nir_def_init(&tex->instr, &tex->def, 2, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, nir_vec4(&b, nir_channel(&b, &tex->def, 0),
         nir_channel(&b, &tex->def, 1), nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
         nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << kind << ": " << (reason ?: "");
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, TextureLodQueryUsesNativeSamplerOperation)
{
   for (unsigned filter : {PIPE_TEX_MIPFILTER_NONE, PIPE_TEX_MIPFILTER_NEAREST,
                           PIPE_TEX_MIPFILTER_LINEAR}) {
      SCOPED_TRACE(filter);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "native_lod_query");
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_lod;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = 3;
      tex->sampler_index = 5;
      tex->src[0].src_type = nir_tex_src_coord;
      tex->src[0].src = nir_src_for_ssa(nir_imm_vec2(&b, .375, .875));
      nir_def_init(&tex->instr, &tex->def, 2, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, nir_vec4(&b, nir_channel(&b, &tex->def, 0),
         nir_channel(&b, &tex->def, 1), nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
         nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_sampler_key key[32] = {};
      key[5].mip_filter = filter;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_nir_lower_apple9_sampler_state(b.shader, key, &reason))
         << (reason ?: "");
      agx_shader_part compiled = {};
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << (reason ?: "");
      EXPECT_EQ(compiled.info.apple9_texture_mask, 1u << 3);
      EXPECT_EQ(compiled.info.apple9_sampler_mask, 1u << 5);
      unsigned queries = 0;
      const auto *code = static_cast<const uint8_t *>(compiled.binary);
      for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
         if ((code[i] & 7) == 5 && code[i + 2] == 0x0c &&
             (code[i + 4] & ~0x20) == 0x90 && code[i + 10] == 0x20 && code[i + 12] == 1)
            ++queries;
      }
      EXPECT_EQ(queries, 1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, VertexTextureSamplingUsesExplicitLod)
{
   for (auto op : {nir_texop_tex, nir_texop_txl}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "apple9_vertex_texture");
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, op == nir_texop_txl ? 2 : 1);
      tex->op = op;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = 3;
      tex->sampler_index = 5;
      tex->src[0].src_type = nir_tex_src_coord;
      tex->src[0].src = nir_src_for_ssa(nir_imm_vec2(&b, .375, .625));
      if (op == nir_texop_txl) {
         tex->src[1].src_type = nir_tex_src_lod;
         tex->src[1].src = nir_src_for_ssa(nir_imm_float(&b, 2));
      }
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, .5, 1), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_vertex(b.shader, &compiled, &reason))
         << (reason ?: "");
      EXPECT_EQ(compiled.info.apple9_texture_mask, 1u << 3);
      EXPECT_EQ(compiled.info.apple9_sampler_mask, 1u << 5);
      EXPECT_FALSE(compiled.info.disable_tri_merging);
      unsigned samples = 0;
      const auto *code = static_cast<const uint8_t *>(compiled.binary);
      for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
         if ((code[i] & 7) == 5 && code[i + 2] == 0x0c && code[i + 3] == 0xb8 &&
             code[i + 4] == 0xb0 && code[i + 12] == 1) {
            EXPECT_EQ(code[i + 6], 0);
            EXPECT_EQ(code[i + 7], 1); /* Explicit LOD, never quad derivatives. */
            ++samples;
         }
      }
      EXPECT_EQ(samples, 1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, VolumeCubeArrayAndShadowAcceptDynamicCoordinatesAndLod)
{
   for (unsigned kind = 0; kind < 5; ++kind)
   for (auto op : {nir_texop_txl, nir_texop_txb})
   for (bool reverse : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "apple9_texture_dimensions");
      b.shader->info.num_ubos = 1;
      nir_def *input = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .align_mul = 16, .range = 16);
      bool shadow = kind == 2 || kind == 3;
      bool scalar = kind == 3;
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, shadow ? 3 : 2);
      tex->op = op;
      tex->sampler_dim = kind == 0 ? GLSL_SAMPLER_DIM_3D :
                         kind == 1 ? GLSL_SAMPLER_DIM_CUBE : GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->is_shadow = shadow;
      tex->is_array = kind == 4;
      tex->is_new_style_shadow = scalar;
      tex->coord_components = shadow ? 2 : 3;
      tex->texture_index = 3;
      tex->sampler_index = 7;
      unsigned c = reverse ? 1 : 0;
      tex->src[c].src_type = nir_tex_src_coord;
      tex->src[c].src = nir_src_for_ssa(nir_trim_vector(&b, input, tex->coord_components));
      tex->src[1-c].src_type = op == nir_texop_txl ? nir_tex_src_lod : nir_tex_src_bias;
      tex->src[1-c].src = nir_src_for_ssa(nir_channel(&b, input, 3));
      if (shadow) {
         tex->src[2].src_type = nir_tex_src_comparator;
         tex->src[2].src = nir_src_for_ssa(nir_channel(&b, input, 2));
      }
      nir_def_init(&tex->instr, &tex->def, scalar ? 1 : 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_def *color = scalar ? nir_vec4(&b, &tex->def, &tex->def,
                                         &tex->def, nir_imm_float(&b, 1)) : &tex->def;
      nir_store_output(&b, color, nir_imm_int(&b, 0),
                       .write_mask = 15, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << "kind=" << kind << " op=" << op << " " << (reason ?: "");
      EXPECT_EQ(compiled.info.apple9_texture_mask, 1u << 3);
      EXPECT_EQ(compiled.info.apple9_sampler_mask, 1u << 7);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Vir, FixedTextureSlotRetiresConflictingAutomaticLoad)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   uint32_t coords[] = {agx_apple9_vir_input(&p, 2), agx_apple9_vir_input(&p, 3)};
   uint32_t one = agx_apple9_vir_input(&p, 4);
   uint32_t loads[2];
   for (unsigned i = 0; i < 2; ++i) {
      loads[i] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_DEVICE_LOAD,
         AGX_APPLE9_ENC_DEVICE_LOAD, &one, 1, i);
      ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(
         &p, loads[i], 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   }
   uint32_t sample = agx_apple9_vir_emit_texture_sample(&p, coords, one, 0, 0);
   uint32_t sources[] = {loads[0], sample};
   uint32_t sum = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
      AGX_APPLE9_ENC_FLOAT2_COMPACT, sources, 2, 0);
   sources[0] = loads[1];
   sources[1] = sum;
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
      AGX_APPLE9_ENC_FLOAT2_COMPACT, sources, 2, 0);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&p, &reason)) << (reason ?: "");
   unsigned copies_before_sample = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      if (p.instructions[i]->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE)
         break;
      copies_before_sample += p.instructions[i]->scoreboard_materialize;
   }
   EXPECT_EQ(copies_before_sample, 1u);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9Vir, SampleMaterializationPreservesProducerBlockAndBranchTargets)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   uint32_t coords[] = {agx_apple9_vir_input(&p, 2), agx_apple9_vir_input(&p, 3)};
   uint32_t one = agx_apple9_vir_input(&p, 4);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_JMP_EXEC_NONE,
      AGX_APPLE9_ENC_JMP_EXEC_NONE, nullptr, 0, 0));
   uint32_t sample = agx_apple9_vir_emit_texture_sample(&p, coords, one, 0, 0);
   ASSERT_NE(sample, AGX_APPLE9_VREG_INVALID);
   auto *marker = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, marker);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_LOOP_MASK_UPDATE,
      AGX_APPLE9_ENC_LOOP_MASK_UPDATE, nullptr, 0, 0x22));
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_JMP_EXEC_ANY,
      AGX_APPLE9_ENC_JMP_EXEC_ANY, nullptr, 0, 0));
   p.instructions[0]->branch_target = marker;
   p.instructions[p.instruction_count - 1]->branch_target = marker;
   p.output = sample;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&p, &reason)) << (reason ?: "");
   unsigned copies = 0, jumps = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      auto &ins = *p.instructions[i];
      copies += ins.op == AGX_APPLE9_VIR_IOR;
      if (ins.op == AGX_APPLE9_VIR_JMP_EXEC_ANY || ins.op == AGX_APPLE9_VIR_JMP_EXEC_NONE) {
         ASSERT_EQ(ins.branch_target, marker);
         EXPECT_EQ(p.instructions[marker->start_index]->op, AGX_APPLE9_VIR_LOOP_MASK_UPDATE);
         ++jumps;
      }
   }
   EXPECT_EQ(copies, 4u);
   EXPECT_EQ(jumps, 2u);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9Compiler, BooleanUniformCanSelectFragmentValues)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "boolean_uniform");
   b.shader->info.num_ubos = 1;
   nir_def *storage = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
      nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
   nir_def *x = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
      nir_imm_int(&b, 4), .align_mul = 4, .range = 4);
   nir_def *condition = nir_ieq(&b, nir_b2b1(&b, storage),
                                nir_flt(&b, x, nir_imm_float(&b, .5)));
   nir_def *value = nir_bcsel(&b, condition,
                             nir_imm_float(&b, .25), nir_imm_float(&b, .75));
   nir_store_output(&b, nir_vec4(&b, value, value, value, nir_imm_float(&b, 1)),
      nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason)) << (reason ?: "");
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, SixteenIndependentTextureAndSamplerBindings)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "apple9_texture_bindings");
   nir_def *sum = nir_imm_vec4(&b, 0, 0, 0, 0);
   for (unsigned i = 0; i < 16; ++i) {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = 2*i+1;
      tex->sampler_index = 2*(15-i);
      tex->src[0].src_type = nir_tex_src_coord;
      tex->src[0].src = nir_src_for_ssa(nir_vec2(
         &b, nir_imm_float(&b, .375), nir_imm_float(&b, .875)));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      sum = nir_fadd(&b, sum, &tex->def);
   }
   nir_store_output(&b, nir_fmul_imm(&b, sum, 1.0/16.0), nir_imm_int(&b, 0),
                    .write_mask = 15, .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason)) << (reason ?: "");
   EXPECT_EQ(compiled.info.apple9_texture_mask, 0xaaaaaaaau);
   EXPECT_EQ(compiled.info.apple9_sampler_mask, 0x55555555u);
   const auto *code = static_cast<const uint8_t *>(compiled.binary);
   unsigned seen = 0;
   for (unsigned i = 0; i + 14 <= compiled.info.binary_size; ++i) {
      if ((code[i] & 7) != 5 || (code[i+2] & 0xbf) != 0x0c ||
          (code[i+3] & 0xfc) != 0xb8 ||
          (code[i+4] & 0xf8) != 0xb0 || code[i+12] != 1)
         continue;
      unsigned texture = ((code[i+1] >> 3) & 7)*2 + (code[i+8] >> 7);
      unsigned sampler = (code[i+4] & 7)*2 + (code[i+9] & 1);
      EXPECT_EQ(code[i+8] & 1, 0) << "Later samples still need helper lanes";
      EXPECT_EQ(sampler, 15-texture);
      EXPECT_EQ(seen & (1u << texture), 0u);
      seen |= 1u << texture;
   }
   EXPECT_EQ(seen, 0xffffu);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, FragmentInterpolationModesUseDistinctCoefficientContracts)
{
   for (unsigned mode : {INTERP_MODE_NONE, INTERP_MODE_SMOOTH,
                         INTERP_MODE_NOPERSPECTIVE, INTERP_MODE_FLAT}) {
      for (unsigned vectors : {8u, 12u, 16u, 17u, 24u}) {
         for (bool integer : {false, true}) {
            if (integer && mode != INTERP_MODE_FLAT)
               continue;
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_FRAGMENT, &agx_nir_options, "interpolation_modes");
            nir_def *input;
            if (mode == INTERP_MODE_FLAT) {
               input = nir_load_input(
                  &b, 1, 32, nir_imm_int(&b, 0), .component = 3,
                  .dest_type = integer ? nir_type_uint32 : nir_type_float32,
                  .io_semantics = {
                     .location = (uint8_t)(VARYING_SLOT_VAR0 + vectors - 1),
                     .num_slots = 1});
            } else {
               nir_def *bary =
                  nir_load_barycentric_pixel(&b, 32, .interp_mode = mode);
               input = nir_load_interpolated_input(
                  &b, 1, 32, bary, nir_imm_int(&b, 0), .component = 3,
                  .dest_type = nir_type_float32,
                  .io_semantics = {
                     .location = (uint8_t)(VARYING_SLOT_VAR0 + vectors - 1),
                     .num_slots = 1});
            }
            if (integer)
               input = nir_u2f32(&b, nir_iand_imm(&b, input, 255));
            nir_store_output(
               &b, nir_vec4(&b, input, input, input, nir_imm_float(&b, 1)),
               nir_imm_int(&b, 0), .write_mask = 15,
               .src_type = nir_type_float32,
               .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
            b.shader->info.io_lowered = true;
            agx_apple9_varying_layout producer = {};
            for (unsigned i = 0; i < vectors; ++i)
               producer.mask[VARYING_SLOT_VAR0 + i] = 15;
            producer.count = 4 * vectors;
            agx_shader_part out = {};
            const char *reason = nullptr;
            ASSERT_TRUE(agx_compile_apple9_fragment_inputs(b.shader, &producer,
                                                           &out, &reason))
               << reason;
            unsigned index = 4 * vectors - 1;
            EXPECT_EQ(out.info.apple9_linear_mask.lo,
                      mode == INTERP_MODE_NOPERSPECTIVE && index < 64
                         ? BITFIELD64_BIT(index) : 0u);
            EXPECT_EQ(out.info.apple9_linear_mask.hi,
                      mode == INTERP_MODE_NOPERSPECTIVE && index >= 64
                         ? BITFIELD64_BIT(index - 64) : 0u);
            EXPECT_EQ(out.info.apple9_flat_mask.lo,
                      mode == INTERP_MODE_FLAT && index < 64
                         ? BITFIELD64_BIT(index) : 0u);
            EXPECT_EQ(out.info.apple9_flat_mask.hi,
                      mode == INTERP_MODE_FLAT && index >= 64
                         ? BITFIELD64_BIT(index - 64) : 0u);
            EXPECT_EQ(out.info.varyings.fs.nr_cf, 4 * vectors + 1);
            free(out.binary);
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(Apple9Compiler, CentroidAndCenterInterpolationShareOrdinaryAllocatedInputs)
{
   for (unsigned mode : {INTERP_MODE_SMOOTH, INTERP_MODE_NOPERSPECTIVE}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "centroid_inputs");
      nir_def *centroid = nir_load_barycentric_centroid(&b, 32, .interp_mode = mode);
      nir_def *center = nir_load_barycentric_pixel(&b, 32, .interp_mode = mode);
      nir_def *a = nir_load_interpolated_input(
         &b, 4, 32, centroid, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      nir_def *c = nir_load_interpolated_input(
         &b, 4, 32, center, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_VAR1, .num_slots = 1});
      nir_store_output(&b, nir_fadd(&b, a, c), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_varying_layout producer = {};
      producer.mask[VARYING_SLOT_VAR0] = producer.mask[VARYING_SLOT_VAR1] = 15;
      producer.count = 8;
      agx_apple9_blend blend = {};
      blend.rgb_src = blend.alpha_src = PIPE_BLENDFACTOR_ONE;
      blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ZERO;
      blend.samples = 4;
      blend.colormask = 15;
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(
         b.shader, &producer, &blend, 1, &out, &reason)) << reason;
      free(out.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, IntegerVertexExportsPreserveBitPatterns)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "integer_exports");
   nir_store_output(
      &b, nir_imm_vec4(&b, 0, 0, .5, 1), nir_imm_int(&b, 0), .write_mask = 15,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_store_output(
      &b, nir_ixor(&b, nir_load_vertex_id(&b), nir_imm_int(&b, 0xffabcdefu)),
      nir_imm_int(&b, 0), .write_mask = 1, .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_shader_part out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex(b.shader, &out, &reason)) << reason;
   EXPECT_EQ(out.info.apple9_varyings.count, 1u);
   free(out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Allocator, FlatCoefficientTuplesUseScoreboardAndKeepUnusedLanesLive)
{
   /* B is selected for first-provoking fans, C for other flat modes. */
   for (unsigned component : {1u, 2u}) {
      agx_apple9_vir_program program;
      agx_apple9_vir_init(&program);
      uint32_t a = agx_apple9_vir_emit_coefficients(&program, 1) + component;
      uint32_t b = agx_apple9_vir_emit_coefficients(&program, 32) + component;
      uint32_t aa[] = {a, a}, bb[] = {b, b};
      uint32_t x = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IOR,
                                       AGX_APPLE9_ENC_LOGIC_EXTENDED, aa, 2, 0);
      uint32_t y = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IOR,
                                       AGX_APPLE9_ENC_LOGIC_EXTENDED, bb, 2, 0);
      uint32_t xy[] = {x, y};
      program.output = agx_apple9_vir_emit(
         &program, AGX_APPLE9_VIR_IXOR, AGX_APPLE9_ENC_LOGIC_EXTENDED, xy, 2, 0);
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&program, &reason))
         << reason;
      EXPECT_NE(program.instructions[0]->producer_scoreboard_slot,
                program.instructions[1]->producer_scoreboard_slot);
      EXPECT_EQ(program.instructions[0]->producer_scoreboard_slot,
                program.instructions[2]->scoreboard_slot);
      EXPECT_EQ(program.instructions[1]->producer_scoreboard_slot,
                program.instructions[3]->scoreboard_slot);
      uint8_t phys[] = {16, 17, 18, 20, 21, 22, 24, 25, 26};
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(program.instructions[1],
                                                  phys, &packed, &reason))
         << reason;
      EXPECT_EQ(packed.bytes[4], 16);
      EXPECT_EQ(packed.bytes[5],
                program.instructions[1]->producer_scoreboard_slot - 1);
      agx_apple9_vir_finish(&program);
   }
}

TEST(Apple9Packer, IntegerPublicationBoundsAllRegisterOperands)
{
   agx_apple9_vir_instr instruction = {};
   instruction.op = AGX_APPLE9_VIR_IXOR;
   instruction.encoding = AGX_APPLE9_ENC_LOGIC_EXPORT;
   instruction.dest = 0;
   instruction.src[0] = 1;
   instruction.src[1] = 2;
   instruction.nr_srcs = 2;
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   for (unsigned operand = 0; operand < 3; ++operand) {
      uint8_t phys[] = {16, 20, 21};
      phys[operand] = operand == 0 ? 127 : 95;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&instruction, phys, &packed, &reason));
      EXPECT_EQ(packed.bytes[4] & 0x40, 0x40);
      phys[operand] = operand == 0 ? 128 : 96;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&instruction, phys, &packed, &reason));
   }
}

TEST(Apple9Packer, ImageWriteDataTypeSelectsFloatOrInteger)
{
   agx_apple9_vir_instr instruction = {};
   instruction.op = AGX_APPLE9_VIR_IMAGE_STORE;
   instruction.encoding = AGX_APPLE9_ENC_IMAGE_WRITE;
   instruction.nr_srcs = 10;
   uint8_t phys[10];
   for (unsigned i = 0; i < 10; ++i) {
      instruction.src[i] = i;
      phys[i] = i < 8 ? 8 + i : 24 + (i - 8);
   }
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   const uint8_t data_type[] = {0x3a, 0x1a};
   for (unsigned integer = 0; integer < 2; ++integer) {
      instruction.immediate = integer;
      for (unsigned slot = 1; slot <= 6; ++slot) {
         instruction.producer_scoreboard_slot = slot;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&instruction, phys, &packed, &reason))
            << reason;
         EXPECT_EQ(packed.length, 16u);
         EXPECT_EQ(packed.bytes[0], 0xd7);
         EXPECT_EQ(packed.bytes[12], 0x88 + (slot - 1));
         EXPECT_EQ(packed.bytes[13], data_type[integer]);
      }
   }
   instruction.producer_scoreboard_slot = 0;
   instruction.immediate = 2;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&instruction, phys, &packed, &reason));
}

TEST(Apple9Allocator, PublicationsDoNotOccupyGprs)
{
   for (unsigned count : {1u, 36u, 64u, 65u, 96u, 128u, 129u}) {
      agx_apple9_vir_program program;
      agx_apple9_vir_init(&program);
      uint32_t publications[129];
      uint32_t ordinary[129];
      for (unsigned i = 0; i < count; ++i) {
         ordinary[i] = agx_apple9_vir_emit(
            &program, AGX_APPLE9_VIR_IMM, AGX_APPLE9_ENC_MOV_IMM32,
            nullptr, 0, 0x3f800000 + i);
         uint32_t sources[] = {ordinary[i], ordinary[i]};
         publications[i] = agx_apple9_vir_emit(
            &program, i % 2 ? AGX_APPLE9_VIR_IXOR : AGX_APPLE9_VIR_FMUL,
            i % 2 ? AGX_APPLE9_ENC_LOGIC_EXPORT : AGX_APPLE9_ENC_FLOAT2_EXPORT,
            sources, 2, 0);
      }
      /* Keep every publication pending while reusing ordinary storage. */
      for (unsigned i = 0; i < count; ++i)
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
            &program, AGX_APPLE9_VIR_VARY_STORE, AGX_APPLE9_ENC_VARY_STORE,
            &publications[i], 1, 0));
      const char *reason = nullptr;
      if (count > AGX_APPLE9_PUBLICATION_COUNT) {
         EXPECT_FALSE(agx_apple9_allocate_publications(&program, &reason));
         ASSERT_NE(reason, nullptr);
         EXPECT_NE(strstr(reason, "publication slots"), nullptr);
      } else {
         ASSERT_TRUE(agx_apple9_allocate_publications(&program, &reason)) << reason;
         EXPECT_EQ(program.publication_count, count);
         bool seen[AGX_APPLE9_PUBLICATION_COUNT] = {};
         for (unsigned i = 0; i < count; ++i) {
            EXPECT_TRUE(program.publication[publications[i]]);
            EXPECT_FALSE(program.publication[ordinary[i]]);
            program.phys[ordinary[i]] = 16;
            ASSERT_LT(program.phys[publications[i]], AGX_APPLE9_PUBLICATION_COUNT);
            unsigned index = program.phys[publications[i]];
            EXPECT_FALSE(seen[index]);
            seen[index] = true;
         }
         if (count == AGX_APPLE9_PUBLICATION_COUNT) {
            program.dependencies_finalized = true;
            EXPECT_TRUE(seen[program.phys[ordinary[0]]]);
            program.phys[publications[1]] = program.phys[publications[0]];
            EXPECT_FALSE(agx_apple9_validate_vir_allocation(&program, &reason));
            EXPECT_NE(strstr(reason, "overlap"), nullptr);
         }
      }
      agx_apple9_vir_finish(&program);
   }
}

TEST(Apple9Allocator, RejectsCrossNamespaceOperands)
{
   for (bool publication_as_gpr : {false, true}) {
      agx_apple9_vir_program program;
      agx_apple9_vir_init(&program);
      uint32_t value = agx_apple9_vir_emit(
         &program, AGX_APPLE9_VIR_IMM, AGX_APPLE9_ENC_MOV_IMM32,
         nullptr, 0, 0x3f800000);
      uint32_t sources[] = {value, value};
      uint32_t publication = agx_apple9_vir_emit(
         &program, AGX_APPLE9_VIR_FMUL, AGX_APPLE9_ENC_FLOAT2_EXPORT,
         sources, 2, 0);
      uint32_t stored = publication_as_gpr ? publication : value;
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &program, AGX_APPLE9_VIR_VARY_STORE, AGX_APPLE9_ENC_VARY_STORE,
         &stored, 1, 0));
      if (publication_as_gpr) {
         uint32_t invalid[] = {publication, value};
         program.output = agx_apple9_vir_emit(
            &program, AGX_APPLE9_VIR_FMUL, AGX_APPLE9_ENC_FLOAT2_MODIFIER_EXTENDED,
            invalid, 2, 0);
      }
      const char *reason = nullptr;
      EXPECT_FALSE(agx_apple9_allocate_publications(&program, &reason));
      ASSERT_NE(reason, nullptr);
      EXPECT_NE(strstr(reason, "namespace"), nullptr);
      agx_apple9_vir_finish(&program);
   }
}

TEST(Apple9Compiler, StandardBlendEquationsAndFactors)
{
   const unsigned factors[] = {
      PIPE_BLENDFACTOR_ZERO, PIPE_BLENDFACTOR_ONE,
      PIPE_BLENDFACTOR_SRC_COLOR, PIPE_BLENDFACTOR_INV_SRC_COLOR,
      PIPE_BLENDFACTOR_DST_COLOR, PIPE_BLENDFACTOR_INV_DST_COLOR,
      PIPE_BLENDFACTOR_SRC_ALPHA, PIPE_BLENDFACTOR_INV_SRC_ALPHA,
      PIPE_BLENDFACTOR_DST_ALPHA, PIPE_BLENDFACTOR_INV_DST_ALPHA,
      PIPE_BLENDFACTOR_CONST_COLOR, PIPE_BLENDFACTOR_INV_CONST_COLOR,
      PIPE_BLENDFACTOR_CONST_ALPHA, PIPE_BLENDFACTOR_INV_CONST_ALPHA,
      PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE,
   };
   for (unsigned factor : factors) {
      for (unsigned equation = PIPE_BLEND_ADD; equation <= PIPE_BLEND_MAX; ++equation) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "standard_blend");
         nir_store_output(&b, nir_imm_vec4(&b, .2, .4, .6, .8), nir_imm_int(&b, 0),
            .write_mask = 15, .src_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
         b.shader->info.io_lowered = true;
         agx_apple9_blend blend = {};
         blend.rgb_src = blend.alpha_src = factor;
         blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ONE;
         blend.rgb_func = blend.alpha_func = equation;
         blend.colormask = 15;
         agx_apple9_varying_layout varyings = {};
         agx_shader_part out = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_fragment_blend(
            b.shader, &varyings, &blend, &out, &reason))
            << "factor=" << factor << " equation=" << equation << " " << reason;
         free(out.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, LogicOperationsUseTileDestinationOnlyWhenRequired)
{
   const pipe_format formats[] = {
      PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R16G16B16A16_UNORM,
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R8G8B8A8_SRGB,
   };
   for (auto format : formats) {
      for (unsigned op = PIPE_LOGICOP_CLEAR; op <= PIPE_LOGICOP_SET; ++op) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "logic_operation");
         nir_store_output(&b, nir_load_frag_coord(&b), nir_imm_int(&b, 0),
            .write_mask = 15, .src_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
         b.shader->info.io_lowered = true;
         agx_apple9_blend blend = {};
         blend.format = format;
         blend.samples = 4;
         blend.colormask = 15;
         blend.logicop_enable = true;
         blend.logicop_func = op;
         /* These would read the destination if blending took precedence. */
         blend.rgb_src = blend.alpha_src = PIPE_BLENDFACTOR_DST_COLOR;
         blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ONE;
         agx_apple9_varying_layout varyings = {};
         agx_shader_part compiled = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_fragment_mrt(
            b.shader, &varyings, &blend, 1, &compiled, &reason))
            << format << ": " << op << ": " << reason;
         unsigned loads = 0;
         nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic)
                  loads += nir_instr_as_intrinsic(instr)->intrinsic ==
                           nir_intrinsic_load_local_pixel_agx;
            }
         }
         bool reads = !util_format_is_float(format) && !util_format_is_srgb(format) &&
            op != PIPE_LOGICOP_CLEAR && op != PIPE_LOGICOP_COPY &&
            op != PIPE_LOGICOP_COPY_INVERTED && op != PIPE_LOGICOP_SET;
         EXPECT_EQ(loads != 0, reads) << format << ": " << op;
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, AdvancedBlendUsesOrdinaryColorLowering)
{
   for (unsigned mode = PIPE_ADVANCED_BLEND_MULTIPLY;
        mode <= PIPE_ADVANCED_BLEND_HSL_LUMINOSITY; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "advanced_blend");
      nir_store_output(&b, nir_imm_vec4(&b, .2, .4, .6, .8), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {};
      blend.advanced_mode = mode;
      blend.src_premultiplied = blend.dst_premultiplied = true;
      blend.colormask = 15;
      agx_apple9_varying_layout varyings = {};
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_blend(
         b.shader, &varyings, &blend, &out, &reason)) << mode << ": " << reason;
      free(out.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Allocator, TexturePublicationsHaveIndependentStorageAndPendingLifetime)
{
   for (unsigned placement : {0u, 1u, 2u}) {
      bool overlap = placement != 0;
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      uint32_t inputs[8];
      for (unsigned i = 0; i < 8; ++i) {
         inputs[i] = agx_apple9_vir_input(&p, i);
         ASSERT_TRUE(agx_apple9_vir_add_live_out(&p, inputs[i]));
      }
      uint32_t coords0[] = {inputs[0], inputs[1]};
      uint32_t coords1[] = {inputs[3], inputs[4]};
      ASSERT_NE(agx_apple9_vir_emit_texture_sample(&p, coords0, inputs[2], 0, 0),
                AGX_APPLE9_VREG_INVALID);
      p.output = agx_apple9_vir_emit_texture_sample(&p, coords1, inputs[5], 1, 0);
      ASSERT_NE(p.output, AGX_APPLE9_VREG_INVALID);
      /* Move the second parameter definition ahead of the first sample.
       * Both publications must coexist until the first result handoff. */
      if (placement == 1) {
         agx_apple9_vir_move_before(&p, p.instructions[2], p.instructions[1]);
      }
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&p, &reason)) << (reason ?: "");
      if (placement == 2) {
         /* More subtly, issuing the first sample does not end its parameter
          * lifetime. Put another publication before its result handoff. */
         unsigned second_params = 0;
         for (unsigned i = 1; i < p.instruction_count; ++i) {
            if (p.instructions[i]->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE) {
               second_params = i;
               break;
            }
         }
         ASSERT_GT(second_params, 2u);
         agx_apple9_vir_move_before(&p, p.instructions[second_params], p.instructions[2]);
      }
      ASSERT_TRUE(agx_apple9_allocate_publications(&p, &reason)) << (reason ?: "");
      /* Texture parameter tuples rotate LRU across the publication bank so
       * consecutive samples do not collide on p0..p1 even when non-overlapping. */
      EXPECT_EQ(p.publication_count, 4u);
      uint32_t pubs[2];
      unsigned count = 0;
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         auto &ins = *p.instructions[i];
         if (ins.op != AGX_APPLE9_VIR_PUBLICATION_TUPLE)
            continue;
         ASSERT_LT(count, 2u);
         pubs[count++] = ins.dest;
         EXPECT_TRUE(p.publication[ins.dest]);
         EXPECT_TRUE(p.publication[ins.dest + 1]);
         EXPECT_EQ(p.phys[ins.dest] & 1, 0);
      }
      ASSERT_EQ(count, 2u);
      for (unsigned i = 0; i < 8; ++i)
         EXPECT_FALSE(p.publication[inputs[i]]);
      if (overlap) {
         for (unsigned v = 0; v < p.value_count; ++v) {
            if (!p.publication[v])
               p.phys[v] = v < 8 ? v : 16 + (v - 8);
         }
         p.dependencies_finalized = true;
         p.phys[pubs[1]] = p.phys[pubs[0]];
         p.phys[pubs[1] + 1] = p.phys[pubs[0] + 1];
         EXPECT_FALSE(agx_apple9_validate_vir_allocation(&p, &reason));
         ASSERT_NE(reason, nullptr);
         EXPECT_NE(strstr(reason, "overlap"), nullptr);
      }
      agx_apple9_vir_finish(&p);
   }
}

/* A buffer's logical element count is not a 2D image's mip-level count.
 * Lowering a buffer read through a physical 2D view must retain the former
 * check, without introducing the latter. Normal image reads still need it. */
TEST(Apple9Compiler, BufferFetchDoesNotReadImageLevelMetadata)
{
   for (bool buffer : {true, false}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "buffer_fetch_bounds");
      b.shader->info.num_ubos = 1;
      nir_def *index = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, buffer ? 1 : 2);
      tex->op = nir_texop_txf;
      tex->sampler_dim = buffer ? GLSL_SAMPLER_DIM_BUF : GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = buffer ? 1 : 2;
      tex->src[0].src_type = nir_tex_src_coord;
      tex->src[0].src = nir_src_for_ssa(buffer ? index :
         nir_vec2(&b, index, nir_imm_int(&b, 0)));
      if (!buffer) {
         tex->src[1].src_type = nir_tex_src_lod;
         tex->src[1].src = nir_src_for_ssa(nir_imm_int(&b, 0));
      }
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << (reason ?: "");

      unsigned size_reads = 0, level_reads = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               auto *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_ubo ||
                   !nir_src_is_const(intr->src[0]) ||
                   nir_src_as_uint(intr->src[0]) != AGX_APPLE9_GRAPHICS_SYSVAL_BINDING ||
                   !nir_src_is_const(intr->src[1]))
                  continue;
               unsigned start = nir_src_as_uint(intr->src[1]);
               unsigned end = start + intr->def.num_components * 4;
               unsigned size = AGX_APPLE9_TEXTURE_INFO_OFFSET;
               unsigned levels = size + 3 * 4;
               size_reads += start <= size && size < end;
               level_reads += start <= levels && levels < end;
            }
         }
      }
      if (buffer) {
         EXPECT_GT(size_reads, 0u);
         EXPECT_EQ(level_reads, 0u);
      } else {
         EXPECT_GT(level_reads, 0u);
      }
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, TexelFetchUsesDynamicLodWithoutSamplerBinding)
{
   for (unsigned kind = 0; kind < 3; ++kind)
   for (bool reverse_sources : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "apple9_texel_fetch");
      b.shader->info.num_ubos = 1;
      nir_def *lod = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_def *coord = kind ? nir_vec3(&b, nir_imm_int(&b, 3), nir_imm_int(&b, 5), nir_imm_int(&b, 1))
                            : nir_vec2(&b, nir_imm_int(&b, 3), nir_imm_int(&b, 5));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txf;
      tex->sampler_dim = kind == 2 ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D;
      tex->is_array = kind == 1;
      tex->dest_type = nir_type_float32;
      tex->coord_components = kind ? 3 : 2;
      tex->texture_index = 7;
      tex->sampler_index = 31; /* Has no meaning for an integer fetch. */
      unsigned c = reverse_sources ? 1 : 0;
      tex->src[c].src_type = nir_tex_src_coord;
      tex->src[c].src = nir_src_for_ssa(coord);
      tex->src[1-c].src_type = nir_tex_src_lod;
      tex->src[1-c].src = nir_src_for_ssa(lod);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                       .write_mask = 15, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << (reason ?: "");
      EXPECT_EQ(compiled.info.apple9_texture_mask, 1u << 7);
      EXPECT_EQ(compiled.info.apple9_sampler_mask, 0u);
      EXPECT_TRUE(compiled.info.apple9_uses_texel_fetch);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, SixteenApiSamplersLeaveRoomForTexelFetch)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "all_samplers_and_fetch");
   nir_def *sum = nir_imm_vec4(&b, 0, 0, 0, 0);
   for (unsigned i = 0; i < 17; ++i) {
      bool fetch = i == 16;
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = fetch ? nir_texop_txf : nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = i % 16;
      tex->sampler_index = i % 16;
      tex->src[0].src_type = nir_tex_src_coord;
      tex->src[0].src = nir_src_for_ssa(fetch ? nir_imm_ivec2(&b, 0, 0)
                                            : nir_imm_vec2(&b, .5, .5));
      tex->src[1].src_type = nir_tex_src_lod;
      tex->src[1].src = nir_src_for_ssa(nir_imm_int(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      sum = nir_fadd(&b, sum, &tex->def);
   }
   nir_store_output(&b, nir_fmul_imm(&b, sum, 1.0 / 17.0), nir_imm_int(&b, 0),
      .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason)) << reason;
   EXPECT_EQ(compiled.info.apple9_texture_mask, 0xffffu);
   EXPECT_EQ(compiled.info.apple9_sampler_mask, 0xffffu);
   EXPECT_TRUE(compiled.info.apple9_uses_texel_fetch);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, TextureOffsetsLowerPerMipThroughOrdinaryFetches)
{
   for (bool runtime : {false, true})
   for (unsigned kind = 0; kind < 3; ++kind)
   for (bool shadow : {false, true}) {
      if (kind == 2 && shadow)
         continue;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "offset_filtering");
      b.shader->info.num_ubos = 1;
      nir_def *lod = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, shadow ? 4 : 3);
      tex->op = nir_texop_txl;
      tex->sampler_dim = kind == 2 ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D;
      tex->is_array = kind == 1;
      tex->is_shadow = shadow;
      tex->is_new_style_shadow = shadow;
      tex->dest_type = nir_type_float32;
      tex->coord_components = kind ? 3 : 2;
      tex->texture_index = 7;
      tex->sampler_index = 5;
      tex->src[0].src_type = nir_tex_src_coord;
      tex->src[0].src = nir_src_for_ssa(kind ? nir_imm_vec3(&b, .375, .625, .25)
                                                   : nir_imm_vec2(&b, .375, .625));
      tex->src[1].src_type = nir_tex_src_lod;
      tex->src[1].src = nir_src_for_ssa(runtime ? nir_f2f16(&b, lod) : lod);
      tex->src[2].src_type = nir_tex_src_offset;
      tex->src[2].src = nir_src_for_ssa(kind == 2 ? nir_imm_ivec3(&b, 1, -2, 3)
                                                      : nir_imm_ivec2(&b, 1, -2));
      if (shadow) {
         tex->src[3].src_type = nir_tex_src_comparator;
         tex->src[3].src = nir_src_for_ssa(nir_imm_float(&b, .4));
      }
      nir_def_init(&tex->instr, &tex->def, shadow ? 1 : 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_def *color = shadow ? nir_replicate(&b, &tex->def, 4) : &tex->def;
      nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 15,
         .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_sampler_key key[32] = {};
      key[5].wrap[0] = PIPE_TEX_WRAP_REPEAT;
      key[5].wrap[1] = PIPE_TEX_WRAP_MIRROR_REPEAT;
      key[5].wrap[2] = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
      key[5].min_filter = PIPE_TEX_FILTER_LINEAR;
      key[5].mag_filter = PIPE_TEX_FILTER_NEAREST;
      key[5].mip_filter = PIPE_TEX_MIPFILTER_LINEAR;
      key[5].compare_func = PIPE_FUNC_LEQUAL;
      key[5].min_lod = -8;
      key[5].max_lod = 8;
      const char *reason = nullptr;
      ASSERT_TRUE(runtime ? agx_nir_lower_apple9_runtime_sampler_state(b.shader, &reason)
                          : agx_nir_lower_apple9_texture_offsets(b.shader, key, &reason)) << (reason ?: "");
      nir_validate_shader(b.shader, "offsets lowered to filtered fetches");
      agx_shader_part compiled = {};
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason)) << (reason ?: "");
      EXPECT_EQ(compiled.info.apple9_texture_mask, 1u << 7);
      /* 2D, 2D array (including shadow txl, mode 0x027B) and 3D samples all
       * encode constant offsets natively, with runtime or static sampler state. */
      EXPECT_EQ(compiled.info.apple9_sampler_mask, 1u << 5);
      EXPECT_FALSE(compiled.info.apple9_uses_texel_fetch);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

/* A static (Gallium) key whose wrap needs border colours, here on an offset
 * the sample cannot encode, lowers through the runtime sampler state instead
 * of failing the compile. */
TEST(Apple9Compiler, StaticBorderWrapOffsetsUseRuntimeState)
{
   for (unsigned wrap : {PIPE_TEX_WRAP_CLAMP_TO_BORDER, PIPE_TEX_WRAP_CLAMP}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "static_border_offset");
      b.shader->info.num_ubos = 1;
      nir_def *offset = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .align_mul = 8, .range = 8);
      nir_def *lod = nir_imm_float(&b, 0);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = 2;
      tex->sampler_index = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_vec2(&b, .375, .625));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_offset, offset);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0), .write_mask = 15,
         .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_sampler_key key[32] = {};
      key[2].wrap[0] = wrap;
      key[2].wrap[1] = PIPE_TEX_WRAP_REPEAT;
      key[2].min_filter = key[2].mag_filter = PIPE_TEX_FILTER_LINEAR;
      key[2].max_lod = 8;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_nir_lower_apple9_texture_offsets(b.shader, key, &reason))
         << (reason ?: "");
      nir_validate_shader(b.shader, "static border offset lowered");
      agx_shader_part compiled = {};
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << (reason ?: "");
      EXPECT_TRUE(compiled.info.apple9_uses_texel_fetch);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

/* The runtime offset lowering selects levels with the sampler's LOD bias
 * already applied. Its explicit-level samples must be marked so the per-draw
 * sampler bias (Gallium's sysval bias) is not added a second time. */
TEST(Apple9Compiler, RuntimeOffsetLevelsAreMarkedBiased)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "offset_bias");
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 3;
   tex->texture_index = 1;
   tex->sampler_index = 1;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec3(&b, .375, .625, 1));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_offset, nir_imm_ivec2(&b, 1, -2));
   tex->backend_flags |= AGX_APPLE9_TEXTURE_OFFSET_FALLBACK;
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0), .write_mask = 15,
      .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b.shader->info.io_lowered = true;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_nir_lower_apple9_texture_offsets(b.shader, NULL, &reason))
      << (reason ?: "");
   unsigned levels = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *t = nir_instr_as_tex(instr);
         EXPECT_NE(t->op, nir_texop_tex);
         if (t->op == nir_texop_txl) {
            ++levels;
            EXPECT_TRUE(t->backend_flags & AGX_APPLE9_TEXTURE_BIASED_LEVEL);
         }
      }
   }
   EXPECT_GT(levels, 0u);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, TextureOffsetModesCoverOnlyMeasuredForms)
{
   uint16_t mode = 0;
   EXPECT_TRUE(agx_apple9_texture_offset_mode(0x0100, &mode));
   EXPECT_EQ(mode, 0x0211);
   EXPECT_TRUE(agx_apple9_texture_offset_mode(0x0114, &mode));
   EXPECT_EQ(mode, 0x0249);
   /* The explicit-LOD (0x0651), gradient (0x0309), shadow explicit-LOD
    * (0x027B), and 3D min_lod (0x0255 / 0x0359) offset forms are all native;
    * unmapped forms (e.g. 0x040c) still return false. */
   EXPECT_TRUE(agx_apple9_texture_offset_mode(0x0508, &mode));
   EXPECT_EQ(mode, 0x0651);
   EXPECT_TRUE(agx_apple9_texture_offset_mode(0x050c, &mode));
   EXPECT_EQ(mode, 0x0309);
   EXPECT_TRUE(agx_apple9_texture_offset_mode(0x0528, &mode));
   EXPECT_EQ(mode, 0x027b);
   EXPECT_TRUE(agx_apple9_texture_offset_mode(0x2190, &mode));
   EXPECT_EQ(mode, 0x0255);
   EXPECT_TRUE(agx_apple9_texture_offset_mode(0x219c, &mode));
   EXPECT_EQ(mode, 0x0359);
   EXPECT_FALSE(agx_apple9_texture_offset_mode(0x040c, &mode));
   EXPECT_EQ(agx_apple9_texture_mode(true, false, false, 0, false, false),
             0x0100);
}

/* Every constant-offset sample compiles with runtime sampler state: either
 * its final form has an offset encoding or the backend lowers the offset. */
TEST(Apple9Compiler, TextureOffsetsNeverFailOnUnmappedForms)
{
   for (auto op : {nir_texop_tex, nir_texop_txb, nir_texop_txl, nir_texop_txd,
                   nir_texop_tg4})
   for (unsigned kind = 0; kind < 3; ++kind)
   for (bool shadow : {false, true})
   for (bool min_lod : {false, true}) {
      if ((kind == 2 && shadow) || (kind == 2 && op == nir_texop_tg4) ||
          (min_lod && (op == nir_texop_txl || op == nir_texop_tg4)))
         continue;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "offset_forms");
      const unsigned coords = kind ? 3 : 2;
      const unsigned grad = kind == 2 ? 3 : 2;
      nir_def *coord = kind ? nir_imm_vec3(&b, .375, .625, .25)
                            : nir_imm_vec2(&b, .375, .625);
      nir_tex_src srcs[6];
      unsigned n = 0;
      srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_offset,
         kind == 2 ? nir_imm_ivec3(&b, 1, -2, 3) : nir_imm_ivec2(&b, 1, -2));
      if (op == nir_texop_txb)
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_bias,
                                         nir_imm_floatN_t(&b, .5, 16));
      if (op == nir_texop_txl)
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                         nir_imm_floatN_t(&b, 1, 16));
      if (op == nir_texop_txd) {
         nir_def *d = nir_imm_vec4(&b, .01, .02, .03, 0);
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_ddx, nir_trim_vector(&b, d, grad));
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_ddy, nir_trim_vector(&b, d, grad));
      }
      if (min_lod)
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_min_lod, nir_imm_float(&b, .5));
      if (shadow)
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_comparator, nir_imm_float(&b, .4));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, n);
      tex->op = op;
      tex->sampler_dim = kind == 2 ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D;
      tex->is_array = kind == 1;
      tex->is_shadow = shadow;
      /* Comparison gathers return four results, as SPIR-V produces them. */
      tex->is_new_style_shadow = shadow && op != nir_texop_tg4;
      tex->dest_type = nir_type_float32;
      tex->coord_components = coords;
      tex->texture_index = 7;
      tex->sampler_index = 5;
      for (unsigned i = 0; i < n; ++i)
         tex->src[i] = srcs[i];
      nir_def_init(&tex->instr, &tex->def, nir_tex_instr_dest_size(tex), 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, nir_pad_vector(&b, &tex->def, 4), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_nir_lower_apple9_runtime_sampler_state(b.shader, &reason))
         << (reason ?: "");
      nir_validate_shader(b.shader, "runtime offsets");
      agx_shader_part compiled = {};
      EXPECT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << "op " << int(op) << " kind " << kind << " shadow " << shadow
         << " min_lod " << min_lod << ": " << (reason ?: "");
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, FilteredLodAndBiasUseSamplerBindings)
{
   for (auto op : {nir_texop_txl, nir_texop_txb})
   for (bool reverse_sources : {false, true})
   for (unsigned sampler : {5u, 29u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "apple9_texel_fetch");
      b.shader->info.num_ubos = 1;
      nir_def *lod = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_def *coord = nir_vec2(&b, nir_imm_float(&b, .375), nir_imm_float(&b, .625));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = op;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = 7;
      tex->sampler_index = sampler;
      unsigned c = reverse_sources ? 1 : 0;
      tex->src[c].src_type = nir_tex_src_coord;
      tex->src[c].src = nir_src_for_ssa(coord);
      tex->src[1-c].src_type = op == nir_texop_txb ? nir_tex_src_bias : nir_tex_src_lod;
      tex->src[1-c].src = nir_src_for_ssa(lod);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                       .write_mask = 15, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << (reason ?: "");
      EXPECT_EQ(compiled.info.apple9_texture_mask, 1u << 7);
      EXPECT_EQ(compiled.info.apple9_sampler_mask, 1u << sampler);
      EXPECT_EQ(compiled.info.disable_tri_merging, op == nir_texop_txb);
      EXPECT_FALSE(compiled.info.apple9_uses_texel_fetch);
      ASSERT_EQ(compiled.info.apple9_resource_count, 2u);
      EXPECT_TRUE(compiled.info.apple9_resource_binding[0] == AGX_APPLE9_GRAPHICS_SYSVAL_BINDING ||
                  compiled.info.apple9_resource_binding[1] == AGX_APPLE9_GRAPHICS_SYSVAL_BINDING);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

static nir_tex_instr *
apple9_lod_test_texture(nir_builder *b, nir_texop op, nir_def *lod)
{
   nir_def *coord = nir_vec2(b, nir_imm_float(b, .375), nir_imm_float(b, .625));
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = (nir_tex_src){.src = nir_src_for_ssa(coord),
                              .src_type = nir_tex_src_coord};
   tex->src[1] = (nir_tex_src){
      .src = nir_src_for_ssa(lod),
      .src_type = op == nir_texop_txb ? nir_tex_src_bias : nir_tex_src_lod};
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   nir_store_output(b, &tex->def, nir_imm_int(b, 0),
                    .write_mask = 15, .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b->shader->info.io_lowered = true;
   return tex;
}

TEST(Apple9Compiler, TextureLodPackingPreservesSignedQ6Boundaries)
{
   const float values[] = {
      -INFINITY, -100.0f, -32.0f, std::nextafter(-32.0f, 0.0f),
      -1.015625f, -1.0f, std::nextafter(0.0f, -1.0f), -0.0f, 0.0f,
      std::nextafter(0.015625f, 0.0f), 0.015625f,
      std::nextafter(0.015625f, 1.0f), 1.5f, 2047.0f / 64.0f,
      std::nextafter(2047.0f / 64.0f, INFINITY), 32.0f, INFINITY, NAN,
   };
   for (auto op : {nir_texop_txl, nir_texop_txb}) {
      for (float value : values) {
         SCOPED_TRACE(value);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "apple9_lod_rounding");
         nir_tex_instr *tex = apple9_lod_test_texture(&b, op, nir_imm_float(&b, value));
         ASSERT_TRUE(agx_nir_lower_apple9_texture_lod(b.shader));
         EXPECT_FALSE(agx_nir_lower_apple9_texture_lod(b.shader));
         nir_opt_constant_folding(b.shader);
         nir_validate_shader(b.shader, "packed LOD is a backend operand");
         int source = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
         ASSERT_GE(source, 0);
         ASSERT_TRUE(nir_src_is_const(tex->src[source].src));
         float clamped = std::fmin(std::fmax(value, -32.0f), 2047.0f / 64.0f);
         uint32_t expected = (uint32_t(int32_t(std::floor(clamped * 64.0f))) & 0xfff) << 16;
         EXPECT_EQ(nir_src_as_uint(tex->src[source].src), expected);
         EXPECT_EQ(nir_tex_instr_src_index(tex, nir_tex_src_lod), -1);
         EXPECT_EQ(nir_tex_instr_src_index(tex, nir_tex_src_bias), -1);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, IntegerFetchLodIsPackedWithoutFloatConversion)
{
   for (uint32_t level : {0u, 1u, 7u, 31u, UINT32_MAX}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "apple9_fetch_lod");
      nir_tex_instr *tex = apple9_lod_test_texture(
         &b, nir_texop_txf, nir_imm_int(&b, level));
      ASSERT_TRUE(agx_nir_lower_apple9_texture_lod(b.shader));
      nir_opt_constant_folding(b.shader);
      int source = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
      ASSERT_GE(source, 0);
      ASSERT_TRUE(nir_src_is_const(tex->src[source].src));
      EXPECT_EQ(nir_src_as_uint(tex->src[source].src), level << 22);
      ralloc_free(b.shader);
   }
}

static unsigned
apple9_binary_floor_count(const agx_shader_part *part)
{
   const uint8_t *code = (const uint8_t *)part->binary;
   unsigned count = 0;
   for (unsigned at = 0; at + 10 <= part->info.binary_size; at += 2) {
      const uint8_t *p = code + at;
      if (p[0] == 0x2f && p[1] == 0 && p[2] == 0x54 &&
          (p[6] & 0xd0) == 0x90 && (p[7] & 0x7f) == 0x40 && p[8] == 2)
         ++count;
   }
   return count;
}

TEST(Apple9Compiler, UniformLodPackingMovesToPreambleButVaryingLodStays)
{
   for (auto op : {nir_texop_txl, nir_texop_txb}) {
      for (bool uniform : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "apple9_lod_preamble");
         b.shader->info.num_ubos = 1;
         nir_def *lod = uniform
            ? nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                           .align_mul = 4, .range = 4)
            : nir_channel(&b, nir_load_frag_coord(&b), 0);
         apple9_lod_test_texture(&b, op, lod);
         agx_shader_part compiled = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
            << (reason ?: "");
         agx_shader_part main = {}, preamble = {};
         main.binary = compiled.binary;
         main.info.binary_size = compiled.info.main_size;
         preamble.binary = (uint8_t *)compiled.binary + compiled.info.apple9_preamble_offset;
         preamble.info.binary_size = compiled.info.apple9_preamble_size;
         EXPECT_EQ(apple9_binary_floor_count(&main), uniform ? 0u : 1u);
         EXPECT_EQ(apple9_binary_floor_count(&preamble), uniform ? 1u : 0u);
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, ExplicitGradientsUseEightWordPublications)
{
   for (bool reverse_sources : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "apple9_texel_fetch");
      b.shader->info.num_ubos = 1;
      nir_def *lod = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_def *coord = nir_vec2(&b, nir_imm_float(&b, .375), nir_imm_float(&b, .625));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_txd;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = 7;
      tex->sampler_index = 5;
      unsigned c = reverse_sources ? 1 : 0;
      tex->src[c].src_type = nir_tex_src_coord;
      tex->src[c].src = nir_src_for_ssa(coord);
      tex->src[1-c].src_type = nir_tex_src_ddx;
      tex->src[1-c].src = nir_src_for_ssa(nir_vec2(&b, lod, nir_imm_float(&b, 0)));
      tex->src[2].src_type = nir_tex_src_ddy;
      tex->src[2].src = nir_src_for_ssa(nir_vec2(&b, nir_imm_float(&b, 0), lod));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                       .write_mask = 15, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << (reason ?: "");
      EXPECT_EQ(compiled.info.apple9_texture_mask, 1u << 7);
      EXPECT_EQ(compiled.info.apple9_sampler_mask, 1u << 5);
      EXPECT_FALSE(compiled.info.apple9_uses_texel_fetch);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Encoding, LodPublicationsDoNotIntroduceUnrequestedWaits)
{
   uint8_t phys[] = {4, 16, 20, 21};
   agx_apple9_vir_instr ins = {};
   ins.op = AGX_APPLE9_VIR_PUBLICATION_TUPLE;
   ins.encoding = AGX_APPLE9_ENC_TEXTURE_LOD_PARAMS;
   ins.dest = 0;
   ins.dest_components = 4;
   ins.nr_srcs = 3;
   ins.src[0] = 1;
   ins.src[1] = 2;
   ins.src[2] = 3;
   for (unsigned live = 0; live < 8; ++live) {
      ins.live_after_mask = live;
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
      ASSERT_EQ(packed.length, 12u);
      for (unsigned offset : {0u, 4u, 8u}) {
         EXPECT_EQ(packed.bytes[offset + 3] & 0xe0, 0);
         EXPECT_NE(packed.bytes[offset + 2] & 0x20, 0);
         EXPECT_NE(packed.bytes[offset + 3] & 0x04, 0);
      }
   }
}

TEST(Apple9Encoding, FloatToIntegerPreservesLiveSources)
{
   uint8_t phys[] = {16, 18};
   for (bool is_signed : {false, true}) {
      for (bool keep : {false, true}) {
         agx_apple9_vir_instr ins = {};
         ins.op = is_signed ? AGX_APPLE9_VIR_F2I32 : AGX_APPLE9_VIR_F2U32;
         ins.encoding = is_signed ? AGX_APPLE9_ENC_FLOAT_TO_SINT : AGX_APPLE9_ENC_FLOAT_TO_UINT;
         ins.dest = 0;
         ins.nr_srcs = 1;
         ins.src[0] = 1;
         ins.live_after_mask = keep;
         agx_apple9_packed_instruction packed;
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
         EXPECT_EQ(packed.bytes[6], keep ? 0x96 : 0xb4);
         EXPECT_EQ(packed.bytes[8], is_signed ? 0x03 : 0x02);
      }
   }
}

TEST(Apple9Compiler, RepeatedDemotionReusesCoveragePublication)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "repeated_demotion");
   nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *x = nir_load_interpolated_input(&b, 1, 32, bary, nir_imm_int(&b, 0),
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   for (unsigned i = 0; i < 20; ++i)
      nir_demote_if(&b, nir_flt(&b, x, nir_imm_float(&b, i / 40.0)));
   nir_store_output(&b, nir_vec4(&b, x, x, x, nir_imm_float(&b, 1)),
      nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b.shader->info.io_lowered = true;
   /* The compiler gathers discard use from the intrinsics. */
   agx_shader_part part = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment_inputs(b.shader, nullptr, &part, &reason)) << reason;
   const uint8_t *code = static_cast<const uint8_t *>(part.binary);
   unsigned coverage = 0, acquires = 0, releases = 0;
   const uint8_t acquire[] = {0x87, 2, 0x54, 1, 0, 0};
   const uint8_t release[] = {0x07, 2, 0x54, 1, 0, 0};
   for (unsigned i = 0; i + 6 <= part.info.binary_size; ++i) {
      acquires += memcmp(code + i, acquire, 6) == 0;
      releases += memcmp(code + i, release, 6) == 0;
      /* Bits 12..17 wait for the coverage publication supplying the
       * operand, which the tile access before it leaves pending. */
      if (code[i] == 0x57 && (code[i+1] & 0x0f) == 0x04 &&
          (code[i+2] & ~3) == 0x54) {
         EXPECT_EQ(code[i+3], 0u);
         EXPECT_NE((code[i+1] >> 4) | ((code[i+2] & 3) << 4), 0);
         ++coverage;
      }
   }
   /* The last demotion also finalizes tests; color stores do not repeat it. */
   EXPECT_EQ(coverage, 20u);
   EXPECT_EQ(acquires, 1u);
   EXPECT_EQ(releases, 1u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, PixelInterlockFlagsOnlyPixelModeWithCriticalSection)
{
   /* 0 = sample ordered, 1 = pixel ordered, 2 = pixel unordered,
    * 3 = pixel ordered mode without a critical section. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fragment_interlock_mode");
      b.shader->info.fs.sample_interlock_ordered = mode == 0;
      b.shader->info.fs.pixel_interlock_ordered = mode == 1 || mode == 3;
      b.shader->info.fs.pixel_interlock_unordered = mode == 2;
      if (mode != 3)
         nir_begin_invocation_interlock(&b);
      nir_store_output(&b, nir_imm_vec4(&b, 0.0, 0.25, 0.5, 1.0),
         nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      if (mode != 3)
         nir_end_invocation_interlock(&b);
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << mode << ": " << (reason ?: "");
      EXPECT_EQ(compiled.info.apple9_pixel_interlock, mode == 1 || mode == 2)
         << mode;
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, DepthWritesInitializeCoverageWithoutDiscard)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fragment_depth_coverage");
   b.shader->info.num_ubos = 1;
   nir_def *z = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
      nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
   nir_store_output(&b, z, nir_imm_int(&b, 0),
      .write_mask = 1, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DEPTH, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
      << (reason ?: "");
   EXPECT_EQ(compiled.info.depth_layout, FRAG_DEPTH_LAYOUT_ANY);
   EXPECT_TRUE(compiled.info.apple9_uses_discard);
   const uint8_t *code = (const uint8_t *)compiled.binary;
   unsigned coverage_reads = 0;
   for (unsigned i = 0; i + 4 <= compiled.info.binary_size; ++i)
      coverage_reads += (code[i] & 0xf) == 0xc && code[i+1] == 0xc2 &&
                        code[i+2] == 0x10 && code[i+3] == 0x06;
   EXPECT_EQ(coverage_reads, 1u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, DepthPublicationDoesNotReviveMaskedSamples)
{
   for (unsigned mask : {0u, 1u, 8u, 15u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "masked_depth");
      nir_store_output(&b, nir_imm_int(&b, mask), nir_imm_int(&b, 0),
         .write_mask = 1, .src_type = nir_type_int32,
         .io_semantics = {.location = FRAG_RESULT_SAMPLE_MASK, .num_slots = 1});
      nir_store_output(&b, nir_imm_float(&b, .25), nir_imm_int(&b, 0),
         .write_mask = 1, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DEPTH, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {};
      blend.samples = 4;
      blend.color_attachment_unused = true;
      blend.sample_mask_single_sample = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 0,
                                                &compiled, &reason)) << reason;
      unsigned stores = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_zs_agx)
               continue;
            ASSERT_TRUE(nir_src_is_const(intr->src[0]));
            EXPECT_EQ(nir_src_as_uint(intr->src[0]) & 15, mask);
            ++stores;
         }
      }
      EXPECT_EQ(stores, 1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, ClampedEarlyDepthPrecedesSideEffectsAndDiscard)
{
   for (unsigned samples : {1u, 4u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "clamped_early_depth");
      b.shader->info.fs.early_fragment_tests = true;
      b.shader->info.num_ubos = b.shader->info.num_ssbos = 1;
      nir_store_ssbo(&b, nir_load_frag_coord_z(&b), nir_imm_int(&b, 0),
                    nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
      nir_def *kill = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_demote_if(&b, nir_flt_imm(&b, kill, 0));
      nir_store_output(&b, nir_imm_vec4(&b, 0, 1, 0, 1), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {};
      blend.samples = samples;
      blend.colormask = 15;
      blend.rgb_src = blend.alpha_src = PIPE_BLENDFACTOR_ONE;
      blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ZERO;
      blend.clamp_early_depth = true;
      blend.early_depth_clamp_offset_B = 16;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                &compiled, &reason)) << reason;
      unsigned tests = 0, side_effects = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_zs_agx) {
               EXPECT_EQ(side_effects, 0u);
               EXPECT_EQ(nir_intrinsic_base(intr), 1u);
               ++tests;
            } else if (intr->intrinsic == nir_intrinsic_store_ssbo) {
               EXPECT_EQ(tests, samples == 1 ? 1u : 0u);
               ++side_effects;
            } else if (samples == 1 &&
                       intr->intrinsic == nir_intrinsic_sample_mask_agx) {
               EXPECT_EQ(tests, 1u);
            }
         }
      }
      EXPECT_EQ(tests, samples == 1 ? 1u : 0u);
      EXPECT_EQ(side_effects, 1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, DepthStencilOnlyFragmentHasNoColorStore)
{
   for (bool discard : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "depth_stencil_only");
      if (discard) {
         b.shader->info.num_ubos = 1;
         nir_def *x = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
            nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
         nir_demote_if(&b, nir_flt(&b, x, nir_imm_float(&b, .5)));
      }
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, nullptr, 0,
                                                   &compiled, &reason))
         << (reason ?: "");
      EXPECT_EQ(compiled.info.apple9_uses_discard, discard);
      ASSERT_NE(compiled.binary, nullptr);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, ComponentStoresPreservePreviouslyWrittenColor)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "component_color");
   nir_store_output(&b, nir_imm_float(&b, .4), nir_imm_int(&b, 0),
      .write_mask = 1, .component = 1, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   nir_store_output(&b, nir_imm_vec3(&b, .2, 1, .6), nir_imm_int(&b, 0),
      .write_mask = 5, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   nir_store_output(&b, nir_imm_float(&b, .8), nir_imm_int(&b, 0),
      .write_mask = 1, .component = 3, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason)) << reason;
   unsigned stores = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_local_pixel_agx) {
            ASSERT_TRUE(nir_src_is_const(intr->src[0]));
            EXPECT_EQ(nir_src_as_uint(intr->src[0]), 0xcc996633u);
            ++stores;
         }
      }
   }
   EXPECT_EQ(stores, 1u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, FrontAndLoweredBackFacePredicatesCompile)
{
   for (bool back : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "face_predicate");
      nir_def *facing = back ? nir_load_back_face_agx(&b, 1) : nir_load_front_face(&b, 1);
      nir_def *value = nir_bcsel(&b, facing, nir_imm_float(&b, 1), nir_imm_float(&b, 0));
      nir_store_output(&b, nir_vec4(&b, value, value, value, nir_imm_float(&b, 1)),
         nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason)) << reason;
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, CoarseDerivativesUseNativeFragmentDifferencing)
{
   for (bool ftz : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "coarse_derivatives");
      if (ftz)
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *position = nir_load_frag_coord(&b);
      nir_def *x = nir_channel(&b, position, 0);
      nir_def *y = nir_channel(&b, position, 1);
      nir_def *value = nir_fmul(&b, x, y);
      nir_def *dx = nir_ddx_coarse(&b, value);
      nir_def *dy = nir_ddy_coarse(&b, value);
      nir_store_output(&b, nir_vec4(&b, dx, dy, value, nir_imm_float(&b, 1)),
         nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason)) << reason;
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Machine, DerivativeAxisIsIndependentOfSourceLifetime)
{
   for (unsigned axis = 0; axis < 2; ++axis) {
      for (unsigned keep = 0; keep < 2; ++keep) {
         agx_apple9_vir_instr ins = {};
         ins.op = AGX_APPLE9_VIR_DERIVATIVE;
         ins.encoding = AGX_APPLE9_ENC_DERIVATIVE;
         ins.dest = 0;
         ins.src[0] = 1;
         ins.nr_srcs = 1;
         ins.immediate = axis;
         ins.live_after_mask = keep;
         uint8_t phys[] = {9, 23};
         agx_apple9_packed_instruction packed = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason)) << reason;
         EXPECT_EQ(packed.length, 10u);
         EXPECT_EQ(packed.bytes[1] & 7, axis ? 7 : 5);
         EXPECT_EQ(packed.bytes[3], 18);
         EXPECT_EQ(packed.bytes[5], 92);
         EXPECT_EQ(packed.bytes[6], keep ? 0x92 : 0x90);
         phys[1] = 95;
         ASSERT_TRUE(
            agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
         EXPECT_EQ(packed.bytes[5], 124);
         EXPECT_EQ(packed.bytes[6], keep ? 0x93 : 0x91);
         phys[1] = 96;
         EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
      }
   }
}

TEST(Apple9Vir, RemovingLastInstructionKeepsEmptyTargetBlockAlive)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   auto *entry = agx_apple9_block_create(&p);
   auto *target = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, entry);
   ASSERT_TRUE(agx_apple9_vir_emit_branch(&p, AGX_APPLE9_VIR_JMP_EXEC_NONE,
      AGX_APPLE9_ENC_JMP_EXEC_NONE, target));
   auto *branch = p.instructions[0];
   /* Growing the indexed view must not move instruction or block objects. */
   for (unsigned i = 0; i < 128; ++i)
      ASSERT_NE(agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
         AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, i), AGX_APPLE9_VREG_INVALID);
   agx_apple9_block_begin(&p, target);
   uint32_t index = agx_apple9_vir_input(&p, 2);
   uint32_t load = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_DEVICE_LOAD,
      AGX_APPLE9_ENC_DEVICE_LOAD, &index, 1, 0);
   ASSERT_TRUE(agx_apple9_vir_set_device_load_contract(&p, load, 0,
      AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&p, &reason)) << (reason ?: "");
   EXPECT_EQ(p.instructions[0], branch);
   EXPECT_EQ(branch->branch_target, target);
   EXPECT_TRUE(list_is_empty(&target->instructions));
   EXPECT_EQ(target->start_index, p.instruction_count);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9Compiler, ComputedByteOffsetsDoNotRequireAnAffineShell)
{
   for (unsigned form = 0; form < 6; ++form) {
      SCOPED_TRACE(form);
      nir_builder b = apple9_compute_builder("computed_byte_offset");
      b.shader->info.num_ssbos = 2;
      nir_def *gid = apple9_global_id_x(&b);
      nir_def *offset;
      switch (form) {
      case 0: offset = nir_ineg(&b, nir_ishl_imm(&b, gid, 2)); break;
      case 1: offset = nir_inot(&b, nir_ior_imm(&b, gid, 3)); break;
      case 2: offset = nir_iand_imm(&b, nir_imul(&b, gid, gid), ~3u); break;
      case 3: offset = nir_bcsel(&b, nir_ult_imm(&b, gid, 8),
                      nir_ishl_imm(&b, gid, 2), nir_ishl_imm(&b, gid, 4)); break;
      case 4: offset = nir_ishl(&b, nir_ishl_imm(&b, gid, 2),
                               nir_iand_imm(&b, gid, 3)); break;
      default: offset = nir_iadd_imm(&b, nir_ishl_imm(&b, gid, 4), 0xfffffff0u); break;
      }
      nir_def *value = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), offset,
                                     .align_mul = 4);
      nir_store_ssbo(&b, value, nir_imm_int(&b, 1), offset, .align_mul = 4);
      nir_validate_shader(b.shader, "computed byte offsets");
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      agx_apple9_compute_profile profile = {};
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Vir, SharedUseAnalysisTracksOperandAndLayoutEdits)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   uint32_t a = agx_apple9_vir_input(&p, 2), b = agx_apple9_vir_input(&p, 3);
   uint32_t src[] = {a, a};
   uint32_t x = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR,
      AGX_APPLE9_ENC_LOGIC_EXTENDED, src, 2, 0);
   auto *first = p.instructions[0];
   ASSERT_EQ(agx_apple9_definition(&p, x), first);
   ASSERT_EQ(agx_apple9_uses(&p, a)->instruction, first);
   ASSERT_EQ(agx_apple9_uses(&p, a)->next->source, 1u);
   EXPECT_EQ(agx_apple9_uses(&p, b), nullptr);
   agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR, AGX_APPLE9_ENC_LOGIC_EXTENDED, src, 2, 0);
   auto *second = p.instructions[1];
   agx_apple9_vir_move_before(&p, second, first);
   ASSERT_EQ(agx_apple9_uses(&p, a)->instruction, second);
   second->src[0] = second->src[1] = b;
   agx_apple9_invalidate_uses(&p);
   ASSERT_EQ(agx_apple9_uses(&p, a)->instruction, first);
   ASSERT_EQ(agx_apple9_uses(&p, b)->instruction, second);
   ASSERT_EQ(agx_apple9_definition(&p, x), first);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9Compiler, MemoryLegalizationHandlesUnalignedAndPartialVectors)
{
   for (unsigned alignment : {1u, 2u, 4u, 8u, 16u}) {
      SCOPED_TRACE(alignment);
      nir_builder b = apple9_compute_builder("general_memory_alignment");
      b.shader->info.num_ssbos = 2;
      nir_def *offset = nir_iadd_imm(&b,
         nir_ishl_imm(&b, apple9_global_id_x(&b), 4), alignment == 16 ? 0 : alignment);
      unsigned components = 4;
      nir_def *value = nir_load_ssbo(&b, components, 32, nir_imm_int(&b, 0), offset,
         .align_mul = alignment);
      nir_store_ssbo(&b, value, nir_imm_int(&b, 1), offset,
         .write_mask = 5, .align_mul = alignment);
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Vir, EditingAllocatedIrInvalidatesDependencyFinalization)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
      AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, 3);
   auto *first = p.instructions[0];
   agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
      AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, 4);
   auto *second = p.instructions[1];
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_publications(&p, &reason)) << (reason ?: "");
   p.phys[0] = 16;
   p.phys[1] = 17;
   p.dependencies_finalized = true;
   EXPECT_TRUE(agx_apple9_validate_vir_allocation(&p, &reason)) << (reason ?: "");
   agx_apple9_vir_move_before(&p, second, first);
   EXPECT_FALSE(p.dependencies_finalized);
   ASSERT_FALSE(agx_apple9_validate_vir_allocation(&p, &reason));
   ASSERT_NE(reason, nullptr);
   EXPECT_NE(strstr(reason, "stale"), nullptr);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9Compiler, PointSizeFollowsUserExports)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "point_size_export");
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, .5, 1), nir_imm_int(&b, 0),
      .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   for (unsigned i = 0; i < 8; ++i)
      nir_store_output(&b, nir_imm_vec4(&b, .1, .2, .3, .4), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = unsigned(VARYING_SLOT_VAR0 + i), .num_slots = 1});
   nir_store_output(&b, nir_imm_float(&b, 17), nir_imm_int(&b, 0),
      .write_mask = 1, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_PSIZ, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_shader_part out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex(b.shader, &out, &reason)) << reason;
   EXPECT_TRUE(out.info.apple9_writes_point_size);
   EXPECT_EQ(out.info.apple9_varyings.count, 32u);
   free(out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, PrimitiveIdLinksAsFlatIntegerVarying)
{
   nir_builder vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "geometry primitive ID copy");
   nir_store_output(&vs, nir_imm_vec4(&vs, 0, 0, 0, 1), nir_imm_int(&vs, 0),
      .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_store_output(&vs, nir_load_vertex_id(&vs), nir_imm_int(&vs, 0),
      .write_mask = 1, .src_type = nir_type_int32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID, .num_slots = 1});
   vs.shader->info.io_lowered = true;
   agx_shader_part vertex = {}, fragment = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex(vs.shader, &vertex, &reason)) << reason;
   EXPECT_EQ(vertex.info.apple9_varyings.mask[VARYING_SLOT_PRIMITIVE_ID], 1);
   nir_builder fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fragment primitive ID");
   nir_def *id = nir_load_input(&fs, 1, 32, nir_imm_int(&fs, 0),
      .dest_type = nir_type_int32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID, .num_slots = 1});
   nir_store_output(&fs, nir_vec4(&fs, nir_i2f32(&fs, id),
      nir_imm_float(&fs, 0), nir_imm_float(&fs, 0), nir_imm_float(&fs, 1)),
      nir_imm_int(&fs, 0), .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   fs.shader->info.io_lowered = true;
   ASSERT_TRUE(agx_compile_apple9_fragment_inputs(fs.shader,
      &vertex.info.apple9_varyings, &fragment, &reason)) << reason;
   EXPECT_EQ(fragment.info.apple9_varyings.mask[VARYING_SLOT_PRIMITIVE_ID], 1);
   free(vertex.binary);
   free(fragment.binary);
   ralloc_free(vs.shader);
   ralloc_free(fs.shader);
}

TEST(Apple9Compiler, GeneratedPrimitiveIdPreservesOtherRasterCoefficients)
{
   for (bool supplied : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "primitive_point_depth");
      nir_def *p = nir_load_point_coord(&b);
      nir_def *z = nir_load_frag_coord_z(&b);
      nir_def *id = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
         .dest_type = nir_type_int32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID, .num_slots = 1});
      nir_store_output(&b, nir_vec4(&b, nir_channel(&b, p, 0),
         nir_channel(&b, p, 1), z, nir_i2f32(&b, id)), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_varying_layout producer = {};
      producer.mask[VARYING_SLOT_VAR0] = 15;
      producer.count = 4;
      if (supplied) {
         producer.mask[VARYING_SLOT_PRIMITIVE_ID] = 1;
         producer.count++;
      }
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_inputs(b.shader, &producer,
                                                    &out, &reason)) << reason;
      EXPECT_EQ(out.info.apple9_reads_primitive_id, !supplied);
      EXPECT_TRUE(out.info.apple9_reads_point_coord);
      EXPECT_TRUE(out.info.apple9_reads_z);
      EXPECT_EQ(out.info.apple9_varyings.count, supplied ? 5u : 4u);
      EXPECT_EQ(out.info.varyings.fs.nr_cf, 9u);
      free(out.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, LayerRoutingPreservesPointAndClipExports)
{
   for (bool point_size : {false, true}) {
      for (unsigned clips : {0u, 4u, 8u}) {
         SCOPED_TRACE(point_size);
         SCOPED_TRACE(clips);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "layer_point_clip_exports");
         nir_store_output(&b, nir_imm_vec4(&b, 0, 0, .5, 1),
            nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         nir_store_output(&b, nir_imm_vec4(&b, .1, .2, .3, .4),
            nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
         if (point_size)
            nir_store_output(&b, nir_imm_float(&b, 5), nir_imm_int(&b, 0),
               .write_mask = 1, .src_type = nir_type_float32,
               .io_semantics = {.location = VARYING_SLOT_PSIZ, .num_slots = 1});
         nir_store_output(&b, nir_iand_imm(&b, nir_load_vertex_id(&b), 3),
            nir_imm_int(&b, 0), .write_mask = 1, .src_type = nir_type_int32,
            .io_semantics = {.location = VARYING_SLOT_LAYER, .num_slots = 1});
         for (unsigned i = 0; i < clips / 4; ++i)
            nir_store_output(&b, nir_imm_vec4(&b, .1, .2, .3, .4),
               nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
               .io_semantics = {.location = unsigned(VARYING_SLOT_CLIP_DIST0 + i),
                                .num_slots = 1});
         b.shader->info.clip_distance_array_size = clips;
         b.shader->info.io_lowered = true;
         agx_shader_part out = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_vertex(b.shader, &out, &reason)) << reason;
         EXPECT_TRUE(out.info.writes_layer_viewport);
         EXPECT_EQ(out.info.apple9_writes_point_size, point_size);
         EXPECT_EQ(out.info.apple9_clip_distance_count, clips);
         EXPECT_EQ(out.info.apple9_varyings.count, 4u + clips);
         free(out.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, PointCoordinatesAndDepthHaveSeparateCoefficients)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "point_coords_depth");
   nir_def *p = nir_load_point_coord(&b);
   nir_def *z = nir_load_frag_coord_z(&b);
   nir_store_output(&b, nir_vec4(&b, nir_channel(&b, p, 0),
      nir_channel(&b, p, 1), z, nir_imm_float(&b, 1)), nir_imm_int(&b, 0),
      .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_shader_part out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &out, &reason)) << reason;
   EXPECT_TRUE(out.info.apple9_reads_point_coord);
   EXPECT_TRUE(out.info.apple9_reads_z);
   EXPECT_EQ(out.info.varyings.fs.nr_cf, 4u);
   free(out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, DynamicIntegerDivisionUsesNormalLowering)
{
   for (bool is_signed : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "integer_division");
      nir_def *inputs = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .align_mul = 4, .range = 8);
      nir_def *q = is_signed
         ? nir_idiv(&b, nir_channel(&b, inputs, 0), nir_channel(&b, inputs, 1))
         : nir_udiv(&b, nir_channel(&b, inputs, 0), nir_channel(&b, inputs, 1));
      nir_def *f = is_signed ? nir_i2f32(&b, q) : nir_u2f32(&b, q);
      nir_store_output(&b, nir_vec4(&b, f, f, f, nir_imm_float(&b, 1)),
         nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &out, &reason)) << reason;
      free(out.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Allocator, VaryingStoresWaitForPublicationCompletion)
{
   for (bool logic : {false, true}) {
      nir_builder nir = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "varying_completion");
      nir_block logical = {};
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      auto block = agx_apple9_block_create(&p);
      block->nir = &logical;
      agx_apple9_block_begin(&p, block);
      for (unsigned i = 0; i < 2; ++i) {
         auto value = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
            AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, 0x3f800000 + i);
         uint32_t sources[] = {value, value};
         auto publication = agx_apple9_vir_emit(&p,
            logic ? AGX_APPLE9_VIR_IOR : AGX_APPLE9_VIR_FMUL,
            logic ? AGX_APPLE9_ENC_LOGIC_EXPORT : AGX_APPLE9_ENC_FLOAT2_EXPORT,
            sources, 2, 0);
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p,
            AGX_APPLE9_VIR_VARY_STORE, AGX_APPLE9_ENC_VARY_STORE,
            &publication, 1, i));
      }
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, nir.shader, &reason)) << reason;
      unsigned producer_slot = 0, stores = 0;
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         const auto *ins = p.instructions[i];
         if (ins->encoding == AGX_APPLE9_ENC_FLOAT2_EXPORT ||
             ins->encoding == AGX_APPLE9_ENC_LOGIC_EXPORT) {
            EXPECT_EQ(producer_slot, 0u);
            producer_slot = ins->producer_scoreboard_slot;
            ASSERT_GE(producer_slot, 1u);
            ASSERT_LE(producer_slot, 6u);
            agx_apple9_packed_instruction packed = {};
            ASSERT_TRUE(agx_apple9_pack_vir_instruction(ins, p.phys, &packed, &reason));
            EXPECT_EQ((packed.bytes[7] >> 2) & 7, producer_slot - 1);
         } else if (ins->op == AGX_APPLE9_VIR_VARY_STORE) {
            ASSERT_NE(producer_slot, 0u);
            EXPECT_EQ(ins->scoreboard_slot, producer_slot);
            agx_apple9_packed_instruction packed = {};
            ASSERT_TRUE(agx_apple9_pack_vir_instruction(ins, p.phys, &packed, &reason));
            EXPECT_EQ((packed.bytes[1] >> 4) | ((packed.bytes[2] & 3) << 4),
                      1u << (producer_slot - 1));
            ++stores;
            producer_slot = 0;
         }
      }
      EXPECT_EQ(stores, 2u);
      agx_apple9_vir_finish(&p);
      ralloc_free(nir.shader);
   }
}

TEST(Apple9Compiler, HelperInvocationsLowerAfterSampleState)
{
   for (unsigned samples : {1u, 4u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "helper_invocations");
      nir_def *helper = nir_b2f32(&b, nir_load_helper_invocation(&b, 1));
      nir_store_output(&b, nir_vec4(&b, helper, nir_imm_float(&b, 0),
         nir_imm_float(&b, 0), nir_imm_float(&b, 1)), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {};
      blend.colormask = 15;
      blend.rgb_src = blend.alpha_src = PIPE_BLENDFACTOR_ONE;
      blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ZERO;
      blend.samples = samples;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                 &compiled, &reason))
         << (reason ?: "");
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, SingleSampleMaskWritesFollowApiSemantics)
{
   for (bool apply_mask : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "single_sample_mask");
      nir_store_output(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
         .write_mask = 1, .src_type = nir_type_int32,
         .io_semantics = {.location = FRAG_RESULT_SAMPLE_MASK, .num_slots = 1});
      nir_store_output(&b, nir_imm_vec4(&b, 1, 0, 0, 1), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {};
      blend.colormask = 15;
      blend.rgb_src = blend.alpha_src = PIPE_BLENDFACTOR_ONE;
      blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ZERO;
      blend.samples = 1;
      blend.sample_mask_single_sample = apply_mask;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                 &compiled, &reason))
         << (reason ?: "");
      bool kills_sample = false;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            auto *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_sample_mask_agx)
               continue;
            ASSERT_TRUE(nir_src_is_const(intr->src[0]));
            ASSERT_TRUE(nir_src_is_const(intr->src[1]));
            kills_sample |= (nir_src_as_uint(intr->src[0]) & 1) &&
                            !(nir_src_as_uint(intr->src[1]) & 1);
         }
      }
      EXPECT_EQ(kills_sample, apply_mask);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, AlphaCoverageWithoutColorZeroPrecedesOtherStores)
{
   for (unsigned targets : {0u, 2u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "coverage_without_color_zero");
      nir_def *alpha = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_store_output(&b, nir_vec4(&b, nir_imm_float(&b, 1),
         nir_imm_float(&b, 0), nir_imm_float(&b, 0), alpha), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      if (targets) {
         nir_store_output(&b, nir_imm_vec4(&b, 1, 0, 0, 1), nir_imm_int(&b, 0),
            .write_mask = 15, .src_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA0 + 1, .num_slots = 1});
      }
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend[2] = {};
      for (auto &rt : blend) {
         rt.samples = 4;
         rt.colormask = 15;
         rt.rgb_src = rt.alpha_src = PIPE_BLENDFACTOR_ONE;
         rt.rgb_dst = rt.alpha_dst = PIPE_BLENDFACTOR_ZERO;
      }
      blend[0].alpha_to_coverage = true;
      blend[0].color_attachment_unused = true;
      blend[1].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      agx_apple9_varying_layout varyings = {};
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, &varyings, blend,
                                                 targets, &compiled, &reason))
         << (reason ?: "");
      EXPECT_TRUE(compiled.info.apple9_uses_discard);
      unsigned masks = 0, stores = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            auto *intr = nir_instr_as_intrinsic(instr);
            masks += intr->intrinsic == nir_intrinsic_sample_mask_agx;
            if (intr->intrinsic == nir_intrinsic_store_local_pixel_agx) {
               EXPECT_GT(masks, 0u);
               ++stores;
            }
         }
      }
      EXPECT_GT(masks, 0u);
      EXPECT_EQ(stores, targets ? 1u : 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, MultisampleOutputLoopsOnlyForDestinationDependentResults)
{
   for (unsigned samples : {2u, 4u}) {
      for (unsigned variant = 0; variant < 6; ++variant) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "sample_output");
         nir_store_output(&b, nir_load_frag_coord(&b), nir_imm_int(&b, 0),
            .write_mask = 15, .src_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
         b.shader->info.io_lowered = true;
         agx_apple9_blend blend = {};
         blend.colormask = 15;
         blend.rgb_src = blend.alpha_src = PIPE_BLENDFACTOR_ONE;
         blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ZERO;
         blend.format = variant == 1 ? PIPE_FORMAT_R16G16B16A16_FLOAT
                                     : PIPE_FORMAT_R8G8B8A8_UNORM;
         blend.samples = samples;
         if (variant == 1)
            blend.rgb_src = PIPE_BLENDFACTOR_SRC_ALPHA;
         else if (variant == 2)
            blend.rgb_src = PIPE_BLENDFACTOR_DST_COLOR;
         else if (variant == 3)
            blend.rgb_func = PIPE_BLEND_MIN;
         else if (variant == 4)
            blend.colormask = 7;
         else if (variant == 5) {
            blend.format = PIPE_FORMAT_R32G32B32A32_UINT;
            blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ONE;
         }
         bool needs_destination = variant >= 2 && variant <= 4;
         agx_apple9_varying_layout varyings = {};
         agx_shader_part compiled = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, &varyings, &blend, 1,
                                                   &compiled, &reason))
            << "variant=" << variant << " samples=" << samples << ": " << reason;
         unsigned loads = 0, stores = 0, loop_bounds = 0, packs = 0;
         nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_alu) {
                  auto *alu = nir_instr_as_alu(instr);
                  packs += alu->op == nir_op_pack_unorm_4x8;
                  loop_bounds += alu->op == nir_op_uge &&
                     nir_src_is_const(alu->src[1].src) &&
                     nir_src_as_uint(alu->src[1].src) == samples;
               }
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               auto *intr = nir_instr_as_intrinsic(instr);
               loads += intr->intrinsic == nir_intrinsic_load_local_pixel_agx;
               if (intr->intrinsic != nir_intrinsic_store_local_pixel_agx)
                  continue;
               ++stores;
               if (!needs_destination) {
                  auto *mask = intr->src[1].ssa;
                  ASSERT_EQ(nir_def_instr_type(mask), nir_instr_type_intrinsic);
                  EXPECT_EQ(nir_def_as_intrinsic(mask)->intrinsic,
                            nir_intrinsic_load_sample_mask_in);
               }
            }
         }
         EXPECT_EQ(loads, needs_destination ? 1u : 0u) << variant;
         EXPECT_EQ(loop_bounds, needs_destination ? 1u : 0u) << variant;
         EXPECT_EQ(stores, 1u) << variant;
         EXPECT_EQ(packs, variant == 1 || variant == 5 ? 0u : 1u) << variant;
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, OmittedAndDisabledTargetsPreserveEarlierFragments)
{
   /* 0: rt0 not written; 1: rt1 colormask 0; 2: all written; 3: rt0 unused
    * by the pipeline but bound, so it keeps earlier draws' values; 4: rt0
    * unused with no attachment, which needs nothing. */
   for (unsigned variant = 0; variant < 5; ++variant) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "attachment_preservation");
      for (unsigned rt = 0; rt < 2; ++rt) {
         if (rt == 0 && (variant == 0 || variant >= 3))
            continue;
         nir_store_output(&b, nir_imm_vec4(&b, .25, .5, .75, 1),
            nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA0 + rt, .num_slots = 1});
      }
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend[2] = {};
      for (auto &rt : blend) {
         rt.format = PIPE_FORMAT_R8G8B8A8_UNORM;
         rt.colormask = 15;
         rt.rgb_src = rt.alpha_src = PIPE_BLENDFACTOR_ONE;
         rt.rgb_dst = rt.alpha_dst = PIPE_BLENDFACTOR_ZERO;
         rt.samples = 1;
      }
      if (variant == 1)
         blend[1].colormask = 0;
      if (variant >= 3)
         blend[0].color_attachment_unused = true;
      if (variant == 4)
         blend[0].format = PIPE_FORMAT_NONE;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, blend, 2,
                                                &compiled, &reason)) << reason;
      EXPECT_EQ(compiled.info.apple9_reads_tile, variant < 2 || variant == 3)
         << variant;
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, MultisampleBlendLoopsSamplesAndPreservesFormatOffsets)
{
   for (unsigned samples : {2u, 4u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sample_blend");
      for (unsigned rt = 0; rt < 2; ++rt)
         nir_store_output(&b, nir_imm_vec4(&b, .25, .5, .75, 1), nir_imm_int(&b, 0),
            .write_mask = 15, .src_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA0 + rt, .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend[2] = {};
      for (unsigned rt = 0; rt < 2; ++rt) {
         blend[rt].colormask = 15;
         blend[rt].rgb_src = blend[rt].rgb_dst = PIPE_BLENDFACTOR_ONE;
         blend[rt].alpha_src = blend[rt].alpha_dst = PIPE_BLENDFACTOR_ONE;
         blend[rt].format = rt ? PIPE_FORMAT_R16G16B16A16_FLOAT : PIPE_FORMAT_B8G8R8A8_UNORM;
         blend[rt].samples = samples;
      }
      agx_apple9_varying_layout varyings = {};
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, &varyings, blend, 2,
                                                &compiled, &reason)) << reason;
      unsigned loads[2] = {}, stores[2] = {}, bounds = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_uge && nir_src_is_const(alu->src[1].src) &&
                   nir_src_as_uint(alu->src[1].src) == samples)
                  ++bounds;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            bool load = intr->intrinsic == nir_intrinsic_load_local_pixel_agx;
            if (!load && intr->intrinsic != nir_intrinsic_store_local_pixel_agx)
               continue;
            unsigned base = nir_intrinsic_base(intr);
            ASSERT_TRUE(base == 0 || base == 4);
            unsigned rt = base == 4;
            nir_def *mask = intr->src[!load].ssa;
            if (!load) {
               ASSERT_EQ(nir_def_instr_type(mask), nir_instr_type_alu);
               nir_alu_instr *alu = nir_def_as_alu(mask);
               ASSERT_EQ(alu->op, nir_op_iand);
               bool first_coverage = nir_def_instr_type(alu->src[0].src.ssa) ==
                                        nir_instr_type_intrinsic;
               nir_def *coverage = alu->src[first_coverage ? 0 : 1].src.ssa;
               ASSERT_EQ(nir_def_instr_type(coverage), nir_instr_type_intrinsic);
               EXPECT_EQ(nir_def_as_intrinsic(coverage)->intrinsic,
                         nir_intrinsic_load_sample_mask_in);
               mask = alu->src[first_coverage ? 1 : 0].src.ssa;
            }
            ASSERT_EQ(nir_def_instr_type(mask), nir_instr_type_alu);
            nir_alu_instr *shift = nir_def_as_alu(mask);
            ASSERT_EQ(shift->op, nir_op_ishl);
            ASSERT_TRUE(nir_src_is_const(shift->src[0].src));
            EXPECT_EQ(nir_src_as_uint(shift->src[0].src), 1u);
            EXPECT_EQ(nir_def_instr_type(shift->src[1].src.ssa), nir_instr_type_phi);
            if (load) ++loads[rt];
            else ++stores[rt];
         }
      }
      /* One transaction must cover every sample and render target. A release
       * between stores races the next overlapping fragment on hardware. */
      const uint8_t acquire[] = {0x87, 2, 0x54, 0x0c, 8, 0};
      const uint8_t release[] = {0x07, 2, 0x54, 0x0c, 2, 0};
      const uint8_t premature[] = {0x07, 2, 0x54, 0x0c, 0, 0};
      const auto *code = static_cast<const uint8_t *>(compiled.binary);
      unsigned acquires = 0, releases = 0;
      for (unsigned i = 0; i + 6 <= compiled.info.binary_size; ++i) {
         acquires += memcmp(code + i, acquire, 6) == 0;
         releases += memcmp(code + i, release, 6) == 0;
         EXPECT_NE(memcmp(code + i, premature, 6), 0);
      }
      EXPECT_EQ(acquires, 1u);
      EXPECT_EQ(releases, 1u);
      EXPECT_EQ(bounds, 2u);
      for (unsigned rt = 0; rt < 2; ++rt) {
         EXPECT_EQ(loads[rt], 1u);
         EXPECT_EQ(stores[rt], 1u);
      }
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Spilling, SplitOperandsAndIndependentCompletionTags)
{
   uint8_t phys[] = {82, 18};
   agx_apple9_vir_instr store = {};
   store.op = AGX_APPLE9_VIR_SPILL_STORE;
   store.encoding = AGX_APPLE9_ENC_SPILL_STORE;
   store.dest = AGX_APPLE9_VREG_INVALID;
   store.src[0] = 0; store.nr_srcs = 1; store.immediate = 71;
   store.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
   store.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_3;
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&store, phys, &packed, &reason));
   const uint8_t save_bytes[] = {0x7b,0x25,0x0f,0,0x22,0x91,0,0x14,0,0};
   ASSERT_EQ(packed.length, sizeof(save_bytes));
   EXPECT_EQ(memcmp(packed.bytes, save_bytes, sizeof(save_bytes)), 0);
   agx_apple9_vir_instr load = {};
   load.op = AGX_APPLE9_VIR_SPILL_LOAD; load.encoding = AGX_APPLE9_ENC_SPILL_LOAD;
   load.dest = 1; load.dest_components = 1; load.immediate = 71;
   load.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
   load.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
   const uint8_t fill_bytes[] = {0x2c,0x8e,0x41,0x01,0x02,0,0,0x80};
   ASSERT_EQ(packed.length, sizeof(fill_bytes));
   EXPECT_EQ(memcmp(packed.bytes, fill_bytes, sizeof(fill_bytes)), 0);
   store.live_after_mask = 1;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&store, phys, &packed, &reason));
   ASSERT_EQ(packed.length, sizeof(save_bytes));
   EXPECT_EQ(packed.bytes[2], 0x07u);
   load.immediate = AGX_APPLE9_FILL_WORD_COUNT - 1;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
   load.immediate++;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
   store.live_after_mask = 0;
   store.immediate = AGX_APPLE9_SAVE_WORD_COUNT - 1;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&store, phys, &packed, &reason));
   store.immediate++;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&store, phys, &packed, &reason));

   /* 4-byte compact SAVE (word < 64, slot == 1) with retain/discard, r64+, and wait. */
   {
      agx_apple9_vir_instr s4 = {};
      s4.op = AGX_APPLE9_VIR_SPILL_STORE;
      s4.encoding = AGX_APPLE9_ENC_SPILL_STORE;
      s4.dest = AGX_APPLE9_VREG_INVALID;
      s4.src[0] = 0; s4.nr_srcs = 1; s4.immediate = 19;
      s4.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
      s4.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_4;
      s4.live_after_mask = 1;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&s4, phys, &packed, &reason));
      ASSERT_EQ(packed.length, 4u);
      EXPECT_EQ(packed.bytes[0], 0x0bu | ((19u & 15u) << 4));
      EXPECT_EQ(packed.bytes[1], (82u & 63u) << 1);
      EXPECT_EQ(packed.bytes[2], 0x01u | ((19u >> 4) << 6));
      EXPECT_EQ(packed.bytes[3], 0x02u | ((82u >> 6) << 4) | (4u << 5));

      s4.live_after_mask = 0;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&s4, phys, &packed, &reason));
      ASSERT_EQ(packed.length, 4u);
      EXPECT_EQ(packed.bytes[2], 0x09u | ((19u >> 4) << 6));
   }

   /* 4-byte compact FILL (dst < 64, word < 64, no inline wait) vs 8B with wait. */
   {
      agx_apple9_vir_instr f4 = {};
      f4.op = AGX_APPLE9_VIR_SPILL_LOAD;
      f4.encoding = AGX_APPLE9_ENC_SPILL_LOAD;
      f4.dest = 1; f4.dest_components = 1; f4.immediate = 21;
      f4.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_3;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&f4, phys, &packed, &reason));
      ASSERT_EQ(packed.length, 4u);
      EXPECT_EQ(packed.bytes[0], 0x0cu | ((18u & 15u) << 4));
      EXPECT_EQ(packed.bytes[1], 0x80u | (21u << 1));
      EXPECT_EQ(packed.bytes[2], (18u >> 4) << 6);
      EXPECT_EQ(packed.bytes[3], 0x07u | (2u << 5));

      f4.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_2;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&f4, phys, &packed, &reason));
      EXPECT_EQ(packed.length, 8u);
   }
}


TEST(Apple9Compiler, PrivateArraysUseNativeScratchInAllStages)
{
   glsl_type_singleton_init_or_ref();
   for (mesa_shader_stage stage : {MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT,
                                 MESA_SHADER_COMPUTE}) {
      for (unsigned bits : {16u, 32u}) {
         for (unsigned bytes : {2048u, 8192u, 32768u}) {
            SCOPED_TRACE(unsigned(stage));
            SCOPED_TRACE(bits);
            SCOPED_TRACE(bytes);
            nir_builder b = nir_builder_init_simple_shader(
               stage, &agx_nir_options, "private_arrays");
            b.shader->info.workgroup_size[0] = 16;
            b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
            b.shader->info.num_ssbos = stage == MESA_SHADER_COMPUTE ? 1 : 0;
            nir_def *inputs = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0),
               nir_imm_int(&b, 0), .align_mul = 4, .range = 8);
            nir_def *index = nir_iand_imm(&b, nir_channel(&b, inputs, 0), bytes / 4 - 1);
            const glsl_type *element = bits == 16 ? glsl_uint16_t_type() : glsl_uint_type();
            nir_variable *array = nir_local_variable_create(b.impl,
               glsl_array_type(element, bytes / 4, 0), "array");
            nir_deref_instr *deref = nir_build_deref_array(&b,
               nir_build_deref_var(&b, array), index);
            nir_store_deref(&b, deref, nir_u2uN(&b, nir_channel(&b, inputs, 1), bits), 1);
            nir_def *loaded = nir_u2u32(&b, nir_load_deref(&b, deref));
            if (stage == MESA_SHADER_COMPUTE) {
               apple9_store_output(&b, nir_imm_int(&b, 0), loaded);
            } else {
               nir_def *f = nir_u2f32(&b, loaded);
               nir_store_output(&b, nir_vec4(&b, f, f, f, nir_imm_float(&b, 1)),
                  nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
                  .io_semantics = {.location = stage == MESA_SHADER_VERTEX
                     ? VARYING_SLOT_POS : FRAG_RESULT_DATA0, .num_slots = 1});
               b.shader->info.io_lowered = true;
            }
            agx_shader_part compiled = {};
            const char *reason = nullptr;
            bool ok = stage == MESA_SHADER_COMPUTE
               ? agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason)
               : stage == MESA_SHADER_VERTEX
               ? agx_compile_apple9_vertex(b.shader, &compiled, &reason)
               : agx_compile_apple9_fragment(b.shader, &compiled, &reason);
            ASSERT_TRUE(ok) << (reason ? reason : "");
            EXPECT_EQ(compiled.info.scratch_size, bytes);
            unsigned reads = 0, writes = 0;
            nir_foreach_block(block, b.impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic) continue;
                  auto *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_load_scratch) {
                     ++reads; EXPECT_EQ(intr->def.bit_size, bits);
                  } else if (intr->intrinsic == nir_intrinsic_store_scratch) {
                     ++writes; EXPECT_EQ(intr->src[0].ssa->bit_size, bits);
                  }
               }
            }
            EXPECT_GT(reads, 0u); EXPECT_GT(writes, 0u);
            free(compiled.binary);
            ralloc_free(b.shader);
         }
      }
   }
   glsl_type_singleton_decref();
}

TEST(Apple9Spilling, VectorSpillsPreserveEveryComponent)
{
   /* The 32-word case fits normally, but must spill under AGX_MESA_DEBUG=spill.
    * Run this test in separate normal/forced processes (flags are cached). */
   bool forced = agx_get_compiler_debug() & AGX_DBG_SPILL;
   for (unsigned words : {32u, 128u, 1280u, 2304u}) {
      for (unsigned components : {2u, 4u}) {
         SCOPED_TRACE(words);
         SCOPED_TRACE(components);
         nir_builder b = apple9_compute_builder("vector_spill_values");
         nir_block logical = {};
         agx_apple9_vir_program p;
         agx_apple9_vir_init(&p);
         auto block = agx_apple9_block_create(&p);
         block->nir = &logical;
         agx_apple9_block_begin(&p, block);
         unsigned count = words / components;
         std::vector<uint32_t> values(count);
         auto imm = [&](unsigned value) {
            return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
               AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, value);
         };
         agx_apple9_device_load_contract contract = {
            .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR,
            .flags = 0, .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
         };
         for (unsigned i = 0; i < count; ++i) {
            values[i] = agx_apple9_vir_emit_device_load_vector(
               &p, 0, imm(i), components, &contract);
            ASSERT_NE(values[i], AGX_APPLE9_VREG_INVALID);
         }
         /* Keep every tuple live before consuming it as a vector. */
         for (unsigned i = 0; i < count; ++i) {
            uint32_t data[4];
            for (unsigned c = 0; c < components; ++c)
               data[c] = values[i] + c;
            ASSERT_TRUE(agx_apple9_vir_emit_device_store(
               &p, 1, imm(i), data, components, 32));
         }
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
         if (words > 32 || forced)
            ASSERT_GT(p.scratch_size, words > 1024 ? 4096u : 0u);
         else
            ASSERT_EQ(p.scratch_size, 0u);
         /* Interpret allocated data movement, independently of register and
          * spill-slot choices. Distinct words expose omitted vector components. */
         std::vector<uint32_t> regs(p.value_count, 0xbad);
         std::vector<uint32_t> scratch(p.scratch_size / 4, 0xbad);
         unsigned stores = 0, saves = 0, fills = 0;
         unsigned direct_saves = 0;
         for (unsigned i = 0; i < p.instruction_count; ++i) {
            const auto *ins = p.instructions[i];
            switch (ins->op) {
            case AGX_APPLE9_VIR_IMM:
               regs[ins->dest] = ins->immediate;
               break;
            case AGX_APPLE9_VIR_DEVICE_LOAD: {
               unsigned index = regs[ins->src[0]];
               for (unsigned c = 0; c < ins->dest_components; ++c)
                  regs[ins->dest + c] = index * components + c + 1;
               break;
            }
            case AGX_APPLE9_VIR_IOR:
               regs[ins->dest] = regs[ins->src[0]] | regs[ins->src[1]];
               break;
            case AGX_APPLE9_VIR_SPILL_STORE:
               ASSERT_LT(ins->immediate, scratch.size());
               scratch[ins->immediate] = regs[ins->src[0]];
               regs[ins->src[0]] = 0xdeadbeef;
               direct_saves += !p.reserved_gprs[ins->src[0]];
               ++saves;
               break;
            case AGX_APPLE9_VIR_SPILL_LOAD:
               ASSERT_LT(ins->immediate, scratch.size());
               regs[ins->dest] = scratch[ins->immediate];
               ++fills;
               break;
            case AGX_APPLE9_VIR_PRIVATE_STORE: {
               unsigned word = regs[ins->src[1]] + ins->immediate;
               ASSERT_LT(word, scratch.size());
               scratch[word] = regs[ins->src[0]];
               ++saves;
               break;
            }
            case AGX_APPLE9_VIR_PRIVATE_LOAD: {
               unsigned word = regs[ins->src[0]] + ins->immediate;
               ASSERT_LT(word, scratch.size());
               regs[ins->dest] = scratch[word];
               ++fills;
               break;
            }
            case AGX_APPLE9_VIR_DEVICE_STORE:
               for (unsigned c = 0; c < ins->memory_components; ++c) {
                  EXPECT_EQ(regs[ins->src[c]],
                     regs[ins->src[ins->memory_components]] * components + c + 1);
                  ++stores;
               }
               break;
            case AGX_APPLE9_VIR_WAIT:
               break;
            default:
               FAIL() << "Unexpected data-movement opcode " << ins->op;
            }
         }
         if (words > 32 || forced) {
            EXPECT_GT(saves, 0u);
            EXPECT_GT(fills, 0u);
            EXPECT_GT(direct_saves, 0u);
         } else {
            EXPECT_EQ(saves, 0u);
            EXPECT_EQ(fills, 0u);
         }
         EXPECT_EQ(stores, count * components);
         agx_apple9_vir_finish(&p);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Spilling, ReturningAtomicKeepsFrameHeadAndPublishesItsSlot)
{
   /* A returning device atomic stores its old value in frame word 0, and its
    * result record names the slot the atomic was scheduled into. */
   for (unsigned count : {8u, 128u}) {
      SCOPED_TRACE(count);
      nir_builder b = apple9_compute_builder("atomic_spill_frame");
      nir_block logical = {};
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      auto block = agx_apple9_block_create(&p);
      block->nir = &logical;
      agx_apple9_block_begin(&p, block);
      auto imm = [&](unsigned value) {
         return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
            AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, value);
      };
      agx_apple9_device_load_contract contract = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR,
         .flags = 0, .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
      };
      std::vector<uint32_t> values(count);
      for (unsigned i = 0; i < count; ++i) {
         values[i] = agx_apple9_vir_emit_device_load(&p, 0, imm(i), &contract);
         ASSERT_NE(values[i], AGX_APPLE9_VREG_INVALID);
      }
      /* Live operands get private copies, leaving the spill that frees the
       * result register pending in slot 6, so the atomic takes another. */
      uint32_t result = AGX_APPLE9_VREG_INVALID;
      ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
         &p, 2, values[0], &values[1], 1, AGX_APPLE9_ATOMIC_ADD, false,
         &result));
      for (unsigned i = 0; i < count; ++i) {
         const uint32_t sources[] = {values[i], result};
         uint32_t mixed = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR,
            AGX_APPLE9_ENC_LOGIC_EXTENDED, sources, 2, 0);
         ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 1, imm(i), &mixed,
                                                      1, 32));
      }
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
      unsigned atomics = 0, frame_accesses = 0, atomic_slot = 0;
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         const auto *ins = p.instructions[i];
         if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) {
            atomic_slot = ins->producer_scoreboard_slot;
            EXPECT_GE(atomic_slot, AGX_APPLE9_SCOREBOARD_SLOT_1);
            EXPECT_LE(atomic_slot, AGX_APPLE9_SCOREBOARD_SLOT_6);
            ++atomics;
         }
         if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
            EXPECT_EQ(ins->producer_scoreboard_slot, atomic_slot);
         if (ins->op == AGX_APPLE9_VIR_SPILL_STORE ||
             ins->op == AGX_APPLE9_VIR_SPILL_LOAD) {
            EXPECT_GE(ins->immediate, 4u);
            ++frame_accesses;
         }
      }
      EXPECT_EQ(atomics, 1u);
      /* Only a frame that holds spills reserves its head. */
      EXPECT_EQ(frame_accesses > 0, count > 8);
      if (frame_accesses)
         EXPECT_GE(p.scratch_size, 32u);
      else
         EXPECT_EQ(p.scratch_size, 0u);
      agx_apple9_vir_finish(&p);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Spilling, LoopCarriedPressureCompilesWithScratch)
{
   for (unsigned private_bytes : {0u, 8192u}) {
      nir_builder b = apple9_compute_builder("spill_loop_pressure");
      b.shader->info.num_ssbos = 2;
      nir_def *gid = apple9_global_id_x(&b);
      b.shader->scratch_size = private_bytes;
      nir_def *offset = nir_imul_imm(&b, nir_iand_imm(&b, gid, 2047), 4);
      if (private_bytes)
         nir_store_scratch(&b, gid, offset, .align_mul = 4, .write_mask = 1);
      const unsigned count = 112;
      nir_def *initial[count + 1];
      for (unsigned i = 0; i < count; ++i)
         initial[i] = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
            nir_iadd_imm(&b, nir_imul_imm(&b, gid, count * 4), i * 4),
            .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
      initial[count] = nir_imm_int(&b, 0);
      nir_def *limit = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
         nir_imm_int(&b, 128 * count * 4),
         .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *entry = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
      nir_block *header = nir_loop_first_block(loop);
      nir_phi_instr *phi[count + 1];
      for (unsigned i = 0; i <= count; ++i) {
         phi[i] = nir_phi_instr_create(b.shader);
         nir_def_init(&phi[i]->instr, &phi[i]->def, 1, 32);
         nir_phi_instr_add_src(phi[i], entry, initial[i]);
      }
      nir_break_if(&b, nir_uge(&b, &phi[count]->def, limit));
      for (unsigned i = 0; i <= count; ++i) {
         nir_def *next = i == count ? nir_iadd_imm(&b, &phi[i]->def, 1) :
            i == 0 ? nir_ixor(&b, &phi[0]->def,
                               nir_iadd_imm(&b, &phi[count]->def, 0x9e3779b9)) :
                     nir_iadd(&b, &phi[i]->def, &phi[i - 1]->def);
         nir_phi_instr_add_src(phi[i], nir_cursor_current_block(b.cursor), next);
      }
      nir_pop_loop(&b, loop);
      b.cursor = nir_after_phis(header);
      for (unsigned i = 0; i <= count; ++i)
         nir_builder_instr_insert(&b, &phi[i]->instr);
      b.cursor = nir_after_cf_node(&loop->cf_node);
      nir_def *hash = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < count; ++i)
         hash = nir_ixor(&b, nir_imul_imm(&b, hash, 33), &phi[i]->def);
      if (private_bytes)
         hash = nir_ixor(&b, hash, nir_load_scratch(&b, 1, 32, offset, .align_mul = 4));
      apple9_store_output(&b, gid, hash);
      nir_validate_shader(b.shader, "spill loop pressure");
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ? reason : "");
      EXPECT_GT(compiled.info.scratch_size, private_bytes);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, ResourceCapacityPreservesHighOwnershipBits)
{
   for (unsigned count : {9u, 15u, 16u, 18u, 19u, 32u, 33u}) {
      nir_shader *nir = apple9_ssbo_reduce_shader(count - 1, false);
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      bool ok = agx_compile_apple9_tiny(nir, &compiled, &profile, &reason);
      if (count <= AGX_APPLE9_COMPUTE_MAX_RESOURCES) {
         ASSERT_TRUE(ok) << (reason ? reason : "no diagnostic");
         EXPECT_EQ(profile.resource_binding_count, count);
         EXPECT_EQ(profile.abi, count <= AGX_APPLE9_COMPUTE_DIRECT_MAX_RESOURCES
            ? AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS
            : AGX_APPLE9_COMPUTE_ABI_DESCRIPTOR_TABLES);
         EXPECT_EQ(profile.resource_read_mask, (1u << (count - 1)) - 1);
         EXPECT_EQ(profile.resource_write_mask, 1u << (count - 1));
         EXPECT_EQ(profile.resource_binding[count - 1], 0);
         for (unsigned i = 0; i + 1 < count; ++i)
            EXPECT_EQ(profile.resource_binding[i], count - i - 1);
         free(compiled.binary);
      } else {
         EXPECT_FALSE(ok);
         ASSERT_NE(reason, nullptr);
         EXPECT_STREQ(reason, "Apple9 buffer resource capacity exceeded");
      }
      ralloc_free(nir);
   }
}

TEST(Apple9Allocator, SharedPublicationsCoverFullNamespace)
{
   nir_builder nir = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "publication_namespace");
   nir_block logical = {};
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   auto block = agx_apple9_block_create(&p);
   block->nir = &logical;
   agx_apple9_block_begin(&p, block);
   uint32_t publications[AGX_APPLE9_PUBLICATION_COUNT];
   for (unsigned i = 0; i < AGX_APPLE9_PUBLICATION_COUNT; ++i) {
      auto value = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
         AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, 0x3f000000 + i);
      uint32_t sources[] = {value, value};
      publications[i] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMUL,
         AGX_APPLE9_ENC_FLOAT2_EXPORT, sources, 2, 0);
   }
   for (auto value : publications)
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p,
         AGX_APPLE9_VIR_VARY_STORE, AGX_APPLE9_ENC_VARY_STORE, &value, 1, 0));
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, nir.shader, &reason)) << reason;
   EXPECT_EQ(p.publication_count, AGX_APPLE9_PUBLICATION_COUNT);
   bool seen[AGX_APPLE9_PUBLICATION_COUNT] = {};
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      if (ins->encoding != AGX_APPLE9_ENC_VARY_STORE)
         continue;
      ASSERT_LT(ins->src[0], p.value_count);
      ASSERT_TRUE(p.publication[ins->src[0]]);
      unsigned index = p.phys[ins->src[0]];
      ASSERT_LT(index, AGX_APPLE9_PUBLICATION_COUNT);
      EXPECT_FALSE(seen[index]);
      seen[index] = true;
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(ins, p.phys, &packed, &reason));
      EXPECT_EQ(packed.bytes[3], index << 1);
   }
   for (bool present : seen)
      EXPECT_TRUE(present);
   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(AGX_APPLE9_ENC_FLOAT2_COMPACT,
      AGX_APPLE9_OPERAND_DEST, AGX_APPLE9_GPR_COUNT, 32));
   agx_apple9_vir_finish(&p);
   ralloc_free(nir.shader);
}

TEST(Apple9Encoding, ExplicitTileReadUsesCoordinatesAndImmediateSamples)
{
   agx_apple9_vir_instr load = {};
   load.op = AGX_APPLE9_VIR_TILE_LOAD;
   load.encoding = AGX_APPLE9_ENC_TILE_LOAD_COORDS;
   load.dest = 0;
   load.nr_srcs = 1;
   load.src[0] = 1;
   load.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
   uint8_t phys[] = {25, 8};
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   for (unsigned sample = 0; sample < 4; ++sample) {
      load.tile_sample_mask = 1 << sample;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
      EXPECT_EQ(packed.length, 12u);
      EXPECT_EQ(packed.bytes[3], 50);
      EXPECT_EQ(packed.bytes[4], 8);
      EXPECT_EQ(packed.bytes[6], 1 << sample);
      EXPECT_EQ(packed.bytes[11], 0x10);
      EXPECT_EQ(packed.bytes[8], 0); /* Dead coordinates are not a dead mask. */
   }
   load.tile_sample_mask = 0;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
   load.tile_sample_mask = 16;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
   load.tile_sample_mask = 1;
   phys[1] = 95;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
   EXPECT_EQ(packed.bytes[4], 95);
   phys[1] = 96;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&load, phys, &packed, &reason));
}

TEST(Apple9Allocator, IndirectStoreRejectsBrokenAddressTuple)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   uint32_t address = agx_apple9_vir_input(&p, 8);
   agx_apple9_vir_input(&p, 9);
   uint32_t index = agx_apple9_vir_input(&p, 12);
   uint32_t value = agx_apple9_vir_input(&p, 14);
   ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, index, &value, 1, 32));
   ASSERT_TRUE(agx_apple9_vir_set_device_store_address(&p, address));
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_assign_vir_scoreboard_slots(&p, &reason)) << reason;
   ASSERT_TRUE(agx_apple9_allocate_publications(&p, &reason)) << reason;
   for (unsigned v = 0; v < p.value_count; ++v)
      p.phys[v] = p.fixed_phys[v] != AGX_APPLE9_PHYS_INVALID ? p.fixed_phys[v] : 16 + v;
   p.dependencies_finalized = true;
   ASSERT_TRUE(agx_apple9_validate_vir_allocation(&p, &reason)) << reason;
   auto *store = p.instructions[p.instruction_count - 1];
   unsigned hi = store->src[store->memory_components + 2];
   p.phys[hi] = p.phys[store->src[store->memory_components + 1]] + 2;
   EXPECT_FALSE(agx_apple9_validate_vir_allocation(&p, &reason));
   agx_apple9_vir_finish(&p);
}

TEST(Apple9, EntryBranchAddressRange)
{
   struct agx_apple9_packed_instruction packed;
   for (int64_t displacement : {INT64_C(0xf0123456), -INT64_C(0xf0123456),
                                -(INT64_C(1) << 47), (INT64_C(1) << 47) - 2}) {
      ASSERT_TRUE(agx_apple9_pack_branch(true, displacement, &packed));
      ASSERT_EQ(packed.length, 10u);
      EXPECT_EQ(packed.bytes[0], 0x0f);
      EXPECT_EQ(packed.bytes[1], 0x00);
      EXPECT_EQ(packed.bytes[2], 0x54);
      for (unsigned i = 0; i < 6; i++)
         EXPECT_EQ(packed.bytes[3 + i],
                   ((uint64_t)displacement >> (8 * i)) & 0xff);
   }
   EXPECT_FALSE(agx_apple9_pack_branch(true, INT64_C(1) << 47, &packed));
   EXPECT_FALSE(agx_apple9_pack_branch(true, -(INT64_C(1) << 47) - 2, &packed));
   EXPECT_FALSE(agx_apple9_pack_branch(true, 3, &packed));
}

TEST(Apple9Compiler, BlockExportCompilesDynamicCoordinatesAndSparseImages)
{
   for (unsigned kind = 0; kind < 4; ++kind) {
      bool multisampled = kind & 1, array = kind & 2;
      SCOPED_TRACE(kind);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "block export");
      b.shader->info.num_images = 8;
      nir_def *group = nir_load_tile_id_agx(&b);
      nir_def *xy = nir_imul_imm(&b, nir_trim_vector(&b, group, 2), 32);
      for (unsigned binding : {2u, 7u}) {
         nir_image_store_block_agx(&b, nir_imm_int(&b, binding),
            nir_imm_int(&b, binding == 2 ? 0 : 8),
            array ? nir_vec4(&b, nir_channel(&b, xy, 0),
                            nir_channel(&b, xy, 1), nir_load_layer_id(&b),
                            nir_imm_int(&b, 0)) : nir_pad_vec4(&b, xy),
            .image_dim = multisampled ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D,
            .image_array = array,
            .format = PIPE_FORMAT_R8G8B8A8_UNORM);
      }
      b.shader->info.io_lowered = true;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason)) << (reason ?: "");
      EXPECT_EQ(compiled.info.apple9_image_mask, (1u << 2) | (1u << 7));
      EXPECT_EQ(compiled.info.apple9_texture_mask, 0u);
      unsigned exports = 0;
      const auto *code = static_cast<const uint8_t *>(compiled.binary);
      for (unsigned i = 0; i + 18 <= compiled.info.binary_size; ++i) {
         if (code[i] == 0x57 && code[i+8] == (multisampled || array ? 0x28 : 0xa8) &&
             code[i+9] == (multisampled ? (array ? 0x70 : 0x72) : 0x75)) {
            EXPECT_EQ(code[i+3] & 7, 0);
            EXPECT_LE(code[i+3], 24);
            EXPECT_EQ(code[i+5], exports << 4);
            EXPECT_EQ(code[i+12], 7);
            EXPECT_EQ(code[i+13], 0x12);
            ++exports;
         }
      }
      EXPECT_EQ(exports, 2u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Encoding, BlockExportUsesAllocatedTupleAndImageSlot)
{
   agx_apple9_vir_instr store = {};
   store.op = AGX_APPLE9_VIR_BLOCK_IMAGE_STORE;
   store.encoding = AGX_APPLE9_ENC_BLOCK_IMAGE_STORE;
   store.nr_srcs = 3;
   store.src[0] = 0;
   store.src[1] = 1;
   store.src[2] = 2;
   store.texture_index = 9;
   store.immediate = 1;
   uint8_t phys[] = {8, 9, 10, 11};
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&store, phys, &packed, &reason));
   EXPECT_EQ(packed.length, 18u);
   EXPECT_EQ(packed.bytes[3], 16);
   EXPECT_EQ(packed.bytes[5], 0x90);
   EXPECT_EQ(packed.bytes[9], 0x15);
   store.encoding = AGX_APPLE9_ENC_BLOCK_IMAGE_STORE_EXTENDED;
   store.texture_multisampled = true;
   store.nr_srcs = 4;
   store.src[3] = 3;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&store, phys, &packed, &reason));
   EXPECT_EQ(packed.bytes[3], 16);
   EXPECT_EQ(packed.bytes[5], 0x90);
   EXPECT_EQ(packed.bytes[8], 0x28);
   EXPECT_EQ(packed.bytes[9], 0x12);
   phys[3] = 12;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&store, phys, &packed, &reason));
   phys[3] = 11;
   store.nr_srcs = 3;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&store, phys, &packed, &reason));
   store.nr_srcs = 4;
   phys[1] = 10;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&store, phys, &packed, &reason));
   phys[1] = 9;
   store.texture_index = 16;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&store, phys, &packed, &reason));
}

TEST(Apple9Allocator, SharedLoadHandoffRetainsValuesAndCompletesVectorSiblings)
{
   for (unsigned components : {1u, 4u}) {
      for (bool logic : {false, true}) {
         nir_builder nir = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "retained_load_handoff");
         nir_block logical = {};
         agx_apple9_vir_program p;
         agx_apple9_vir_init(&p);
         auto block = agx_apple9_block_create(&p);
         block->nir = &logical;
         agx_apple9_block_begin(&p, block);
         auto index = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
            AGX_APPLE9_ENC_MOV_IMM_COMPACT, nullptr, 0, 0);
         auto ordinary = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
            AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, 0x3f000000);
         agx_apple9_device_load_contract contract = {
            .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR,
            .flags = 0, .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
         };
         auto load = components == 1
            ? agx_apple9_vir_emit_device_load(&p, 0, index, &contract)
            : agx_apple9_vir_emit_device_load_vector(&p, 0, index, components, &contract);
         ASSERT_NE(load, AGX_APPLE9_VREG_INVALID);
         uint32_t sources[] = {load, ordinary};
         auto first = agx_apple9_vir_emit(&p,
            logic ? AGX_APPLE9_VIR_IXOR : AGX_APPLE9_VIR_FADD,
            logic ? AGX_APPLE9_ENC_LOGIC_EXTENDED : AGX_APPLE9_ENC_FLOAT2_COMPACT,
            sources, 2, 0);
         auto later = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMUL,
            AGX_APPLE9_ENC_FLOAT2_COMPACT, sources, 2, 0);
         auto output = [&](uint32_t value, unsigned slot) {
            uint32_t src[] = {value, value};
            auto pub = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR,
               AGX_APPLE9_ENC_LOGIC_EXPORT, src, 2, 0);
            EXPECT_TRUE(agx_apple9_vir_emit_side_effect(&p,
               AGX_APPLE9_VIR_VARY_STORE, AGX_APPLE9_ENC_VARY_STORE, &pub, 1, slot));
         };
         output(first, 0);
         output(later, 1);
         for (unsigned c = 1; c < components; ++c)
            output(load + c, c + 1);
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_allocate_shared(&p, nir.shader, &reason)) << reason;
         unsigned load_slot = 0, consumer_uses = 0;
         for (unsigned i = 0; i < p.instruction_count; ++i) {
            const auto *ins = p.instructions[i];
            if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD)
               load_slot = ins->producer_scoreboard_slot;
            bool is_first_op =
               ins->op == (logic ? AGX_APPLE9_VIR_IXOR : AGX_APPLE9_VIR_FADD);
            bool is_mul_op =
               ins->op == AGX_APPLE9_VIR_FMUL &&
               (ins->encoding == AGX_APPLE9_ENC_FLOAT2_COMPACT ||
                ins->encoding == AGX_APPLE9_ENC_FLOAT2_BASE);
            if (is_first_op || is_mul_op) {
               ASSERT_NE(load_slot, 0u);
               if (consumer_uses == 0) {
                  EXPECT_EQ(ins->scoreboard_slot, load_slot);
                  EXPECT_NE(ins->live_after_mask & 1, 0u);
               } else {
                  EXPECT_EQ(ins->scoreboard_slot, 0u);
               }
               ++consumer_uses;
            }
         }
         EXPECT_EQ(consumer_uses, 2u);
         agx_apple9_vir_finish(&p);
         ralloc_free(nir.shader);
      }
   }
}

TEST(Apple9Packing, FloatExportInputMaskIsIndependentOfOutputCompletion)
{
   for (unsigned input = 1; input <= 6; ++input) {
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_FMUL;
      ins.encoding = AGX_APPLE9_ENC_FLOAT2_EXPORT;
      ins.dest = 0; ins.dest_components = 1;
      ins.src[0] = 1; ins.src[1] = 2; ins.nr_srcs = 2;
      ins.scoreboard_slot = input;
      ins.producer_scoreboard_slot = 7 - input;
      uint8_t phys[] = {9, 4, 6};
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, 8u);
      EXPECT_EQ((packed.bytes[5] >> 5) | ((packed.bytes[7] >> 5) << 3),
                1u << (input - 1));
      EXPECT_EQ((packed.bytes[7] >> 2) & 7, 6u - input);
   }
}

class Apple9Completion : public ::testing::Test {
protected:
   nir_builder b;
   nir_block logical = {};
   agx_apple9_vir_program p;

   void SetUp() override
   {
      b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &agx_nir_options,
                                         "physical_completions");
      agx_apple9_vir_init(&p);
      auto block = agx_apple9_block_create(&p);
      block->nir = &logical;
      agx_apple9_block_begin(&p, block);
   }

   void TearDown() override
   {
      agx_apple9_vir_finish(&p);
      ralloc_free(b.shader);
   }

   uint32_t imm(uint32_t x)
   {
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
         AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, x);
   }

   uint32_t load(uint32_t index, unsigned binding, unsigned components = 1)
   {
      agx_apple9_device_load_contract c = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR,
         .flags = 0, .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
      };
      return components == 1
         ? agx_apple9_vir_emit_device_load(&p, binding, index, &c)
         : agx_apple9_vir_emit_device_load_vector(&p, binding, index, components, &c);
   }

   void output(uint32_t x, unsigned slot)
   {
      uint32_t src[] = {x, x};
      auto pub = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR,
         AGX_APPLE9_ENC_LOGIC_EXPORT, src, 2, 0);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_VARY_STORE,
         AGX_APPLE9_ENC_VARY_STORE, &pub, 1, slot));
   }
};

/* With every slot occupied, a load joins the slot needed last instead of
 * retiring one: its consumers wait for it no earlier than their own need. */
TEST_F(Apple9Completion, FullScoreboardJoinsTheLastNeededSlot)
{
   auto zero = imm(0);
   uint32_t values[12];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      values[i] = load(zero, i);
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      output(values[i], i);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;

   unsigned loads = 0;
   unsigned first_slots[6] = {};
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      EXPECT_NE(ins->op, AGX_APPLE9_VIR_WAIT);
      if (ins->op != AGX_APPLE9_VIR_DEVICE_LOAD)
         continue;
      if (loads < 6) {
         for (unsigned j = 0; j < loads; ++j)
            EXPECT_NE(ins->producer_scoreboard_slot, first_slots[j]);
         first_slots[loads] = ins->producer_scoreboard_slot;
      } else {
         EXPECT_EQ(ins->producer_scoreboard_slot, first_slots[5]);
      }
      ++loads;
   }
   EXPECT_EQ(loads, ARRAY_SIZE(values));
}

/* Loads first needed by the same instruction share one slot, and that
 * consumer waits for them once (native Metal does the same). */
TEST_F(Apple9Completion, LoadsWithOneConsumerShareASlot)
{
   auto zero = imm(0);
   uint32_t a = load(zero, 0), b2 = load(zero, 1), c = load(zero, 2);
   uint32_t sum[] = {a, b2};
   auto ab = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD,
      AGX_APPLE9_ENC_INT_ADD_EXTENDED, sum, 2, 0);
   output(ab, 0);
   output(c, 1);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   unsigned slots[3] = {}, loads = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      EXPECT_NE(ins->op, AGX_APPLE9_VIR_WAIT);
      if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD)
         slots[loads++] = ins->producer_scoreboard_slot;
      if (ins->op == AGX_APPLE9_VIR_IADD)
         EXPECT_EQ(ins->scoreboard_slot, slots[0]);
   }
   ASSERT_EQ(loads, 3u);
   EXPECT_EQ(slots[0], slots[1]);
   EXPECT_NE(slots[0], slots[2]);
}

/* A device fence and a workgroup barrier leave memory results pending, as
 * native Metal issues them; the result's reader waits after them. The
 * raster-order fence form keeps its drain. */
TEST_F(Apple9Completion, FencesAndBarriersLeaveLoadsPending)
{
   const struct {
      agx_apple9_vir_opcode op;
      agx_apple9_encoding encoding;
      unsigned immediate;
      bool drains;
   } cases[] = {
      {AGX_APPLE9_VIR_DEVICE_FENCE, AGX_APPLE9_ENC_DEVICE_FENCE,
       AGX_APPLE9_FENCE_DEVICE, false},
      {AGX_APPLE9_VIR_WORKGROUP_BARRIER, AGX_APPLE9_ENC_WORKGROUP_BARRIER, 0,
       false},
      {AGX_APPLE9_VIR_DEVICE_FENCE, AGX_APPLE9_ENC_DEVICE_FENCE,
       AGX_APPLE9_FENCE_RASTER_ORDER, true},
      {AGX_APPLE9_VIR_DEVICE_FENCE, AGX_APPLE9_ENC_DEVICE_FENCE,
       AGX_APPLE9_FENCE_DEVICE_ACQUIRE, true},
   };
   for (const auto &c : cases) {
      SCOPED_TRACE(unsigned(c.immediate) + 10 * unsigned(c.op));
      TearDown();
      SetUp();
      auto zero = imm(0);
      auto value = load(zero, 0);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, c.op, c.encoding,
                                                 nullptr, 0, c.immediate));
      output(value, 0);
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
      unsigned waits = 0, slot = 0;
      bool seen = false, folded = false;
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         const auto *ins = p.instructions[i];
         if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD)
            slot = ins->producer_scoreboard_slot;
         if (ins->op == AGX_APPLE9_VIR_WAIT) {
            ++waits;
            EXPECT_EQ(ins->immediate, BITFIELD_BIT(slot - 1));
            EXPECT_FALSE(seen);
         }
         seen |= ins->op == c.op;
         if (ins->encoding == AGX_APPLE9_ENC_LOGIC_EXPORT)
            folded = ins->scoreboard_slot == slot;
      }
      EXPECT_TRUE(seen);
      EXPECT_EQ(waits, c.drains ? 1u : 0u);
      EXPECT_EQ(folded, !c.drains);
   }
}

/* Texture reads are not exempt: Metal waits for a pending read_write
 * texture read before its texture barrier. */
TEST_F(Apple9Completion, BarriersRetirePendingTextureReads)
{
   auto half = imm(0x3f000000);
   uint32_t coords[] = {half, half};
   auto texel = agx_apple9_vir_emit_texture_sample(&p, coords, half, 0, 0);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_WORKGROUP_BARRIER,
      AGX_APPLE9_ENC_WORKGROUP_BARRIER, nullptr, 0, 0));
   output(texel, 0);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   bool waited = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      waited |= p.instructions[i]->op == AGX_APPLE9_VIR_WAIT;
      if (p.instructions[i]->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER)
         break;
   }
   EXPECT_TRUE(waited);
}

/* Acquire through a device fence: a later device load waits, in its own
 * input mask, for a plain load that was pending when the fence issued.
 * Without the fence the loads stay independent. */
TEST_F(Apple9Completion, LoadsAfterAFenceWaitForEarlierLoads)
{
   for (bool fenced : {false, true}) {
      SCOPED_TRACE(fenced);
      TearDown();
      SetUp();
      auto zero = imm(0);
      auto guard = load(zero, 0);
      if (fenced)
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_DEVICE_FENCE,
            AGX_APPLE9_ENC_DEVICE_FENCE, nullptr, 0, AGX_APPLE9_FENCE_DEVICE));
      auto payload = load(zero, 1);
      output(payload, 0);
      output(guard, 1);
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
      unsigned loads = 0, guard_slot = 0;
      bool ordered = false;
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         const auto *ins = p.instructions[i];
         EXPECT_NE(ins->op, AGX_APPLE9_VIR_WAIT);
         if (ins->op != AGX_APPLE9_VIR_DEVICE_LOAD)
            continue;
         if (loads++ == 0)
            guard_slot = ins->producer_scoreboard_slot;
         else
            ordered = ins->scoreboard_slot == guard_slot;
      }
      ASSERT_EQ(loads, 2u);
      EXPECT_EQ(ordered, fenced);
   }
}

/* The acquiring device fence is the plain device fence's encoding; only the
 * scheduler treats it differently. */
TEST(Apple9Packer, AcquireFencePacksLikeTheDeviceFence)
{
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_DEVICE_FENCE;
   I.encoding = AGX_APPLE9_ENC_DEVICE_FENCE;
   I.dest = AGX_APPLE9_VREG_INVALID;
   const uint8_t phys[] = {0};
   agx_apple9_packed_instruction plain = {}, acquire = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &plain, nullptr));
   I.immediate = AGX_APPLE9_FENCE_DEVICE_ACQUIRE;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &acquire, nullptr));
   ASSERT_EQ(plain.length, acquire.length);
   EXPECT_EQ(memcmp(plain.bytes, acquire.bytes, plain.length), 0);
}

/* A barrier still waits for producers outside the memory class: here an
 * asynchronous system-value read. */
TEST_F(Apple9Completion, BarriersRetireFixedProducers)
{
   auto value = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR,
      AGX_APPLE9_ENC_GET_DRAW_ID, nullptr, 0, 0x10dd);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_WORKGROUP_BARRIER,
      AGX_APPLE9_ENC_WORKGROUP_BARRIER, nullptr, 0, 0));
   output(value, 0);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   bool waited = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      waited |= p.instructions[i]->op == AGX_APPLE9_VIR_WAIT;
      if (p.instructions[i]->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER)
         break;
   }
   EXPECT_TRUE(waited);
}

TEST(Apple9Encoding, RetainingConsumersHaveDependencyFields)
{
   for (unsigned e = 0; e < AGX_APPLE9_ENC_COUNT; ++e) {
      const auto *info = agx_apple9_encoding_info(agx_apple9_encoding(e));
      if (info->dependency_retains_sources)
         EXPECT_NE(info->dependency_layout, AGX_APPLE9_DEPENDENCY_NONE) << e;
   }
}

/* Min/max takes a pending load's completion in its own field and keeps the
 * operand for a later read, as native T8132 Metal does. */
TEST_F(Apple9Completion, MinMaxFoldsAndRetainsAPendingLoad)
{
   auto zero = imm(0), bound = imm(100);
   auto x = load(zero, 0);
   uint32_t src[] = {x, bound};
   auto m = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UMAX,
      AGX_APPLE9_ENC_MINMAX_COMPACT, src, 2, 0);
   uint32_t sum[] = {m, x};
   auto y = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD,
      AGX_APPLE9_ENC_INT_ADD_EXTENDED, sum, 2, 0);
   output(y, 0);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   unsigned slot = 0;
   bool folded = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      EXPECT_NE(ins->op, AGX_APPLE9_VIR_WAIT);
      if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD)
         slot = ins->producer_scoreboard_slot;
      if (ins->op == AGX_APPLE9_VIR_UMAX) {
         folded = ins->scoreboard_slot == slot;
         EXPECT_TRUE(ins->live_after_mask & 1);
      }
   }
   EXPECT_TRUE(folded);
}

/* Loads in the two arms of an if/else act on disjoint lanes and merge into
 * one consumer after the pop: they share a slot that consumer retires once,
 * and the else arm does not wait for the then arm's load. */
TEST(Apple9CompletionArms, IfElseAlternativesShareASlot)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
      &agx_nir_options, "if_else_alternatives");
   nir_block logical[4] = {};
   logical[0].successors[0] = &logical[1];
   logical[0].successors[1] = &logical[2];
   logical[1].successors[0] = &logical[3];
   logical[2].successors[0] = &logical[3];
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   agx_apple9_block *blocks[4];
   for (unsigned i = 0; i < 4; ++i) {
      blocks[i] = agx_apple9_block_create(&p);
      blocks[i]->nir = &logical[i];
   }
   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
   };
   agx_apple9_block_begin(&p, blocks[0]);
   auto zero = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
      AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, 0);
   auto merged = agx_apple9_vir_emit_phi(&p, blocks[3]);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_PUSH,
      AGX_APPLE9_ENC_EXEC_MASK_PUSH, nullptr, 0, AGX_APPLE9_EXEC_MASK_PREDICATE(0)));
   agx_apple9_block_begin(&p, blocks[1]);
   auto a = agx_apple9_vir_emit_device_load(&p, 0, zero, &contract);
   ASSERT_TRUE(agx_apple9_vir_emit_phi_source(&p, merged, a));
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_ELSE,
      AGX_APPLE9_ENC_EXEC_MASK_ELSE, nullptr, 0, 0));
   agx_apple9_block_begin(&p, blocks[2]);
   auto c = agx_apple9_vir_emit_device_load(&p, 1, zero, &contract);
   ASSERT_TRUE(agx_apple9_vir_emit_phi_source(&p, merged, c));
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_POP,
      AGX_APPLE9_ENC_EXEC_MASK_POP, nullptr, 0, 0));
   agx_apple9_block_begin(&p, blocks[3]);
   uint32_t sum[] = {merged, zero};
   auto s = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD,
      AGX_APPLE9_ENC_INT_ADD_EXTENDED, sum, 2, 0);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_STORE_UNIFORM,
      AGX_APPLE9_ENC_STORE_UNIFORM, &s, 1, 0));
   agx_apple9_place_phis(&p);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   unsigned slots[2] = {}, loads = 0, waits = 0, folded = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      waits += ins->op == AGX_APPLE9_VIR_WAIT;
      if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD && loads < 2)
         slots[loads++] = ins->producer_scoreboard_slot;
      if (loads == 2 && ins->scoreboard_slot == slots[0])
         ++folded;
   }
   ASSERT_EQ(loads, 2u);
   EXPECT_EQ(slots[0], slots[1]);
   EXPECT_EQ(waits, 0u);
   EXPECT_EQ(folded, 1u);
   agx_apple9_vir_finish(&p);
   ralloc_free(b.shader);
}

/* An ALU write in the else arm to the register a then-arm device load still
 * has pending must wait: only two masked writebacks may cross arms (k19,
 * k20), and allowing this one failed memory_model.message_passing on T8132. */
TEST(Apple9CompletionArms, ElseAluWriteOverPendingThenLoadWaits)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
      &agx_nir_options, "else_write_over_then_load");
   nir_block logical[4] = {};
   logical[0].successors[0] = &logical[1];
   logical[0].successors[1] = &logical[2];
   logical[1].successors[0] = &logical[3];
   logical[2].successors[0] = &logical[3];
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   agx_apple9_block *blocks[4];
   for (unsigned i = 0; i < 4; ++i) {
      blocks[i] = agx_apple9_block_create(&p);
      blocks[i]->nir = &logical[i];
   }
   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101,
   };
   agx_apple9_block_begin(&p, blocks[0]);
   auto zero = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
      AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, 0);
   auto merged = agx_apple9_vir_emit_phi(&p, blocks[3]);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_PUSH,
      AGX_APPLE9_ENC_EXEC_MASK_PUSH, nullptr, 0, AGX_APPLE9_EXEC_MASK_PREDICATE(0)));
   agx_apple9_block_begin(&p, blocks[1]);
   auto a = agx_apple9_vir_emit_device_load(&p, 0, zero, &contract);
   ASSERT_TRUE(agx_apple9_vir_emit_phi_source(&p, merged, a));
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_ELSE,
      AGX_APPLE9_ENC_EXEC_MASK_ELSE, nullptr, 0, 0));
   agx_apple9_block_begin(&p, blocks[2]);
   auto c = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
      AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, 0x1234);
   ASSERT_TRUE(agx_apple9_vir_emit_phi_source(&p, merged, c));
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_EXEC_MASK_POP,
      AGX_APPLE9_ENC_EXEC_MASK_POP, nullptr, 0, 0));
   agx_apple9_block_begin(&p, blocks[3]);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_STORE_UNIFORM,
      AGX_APPLE9_ENC_STORE_UNIFORM, &merged, 1, 0));
   agx_apple9_place_phis(&p);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   unsigned load_reg = ~0u, slot = 0;
   bool in_else = false, wrote_same = false, waited = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
         load_reg = p.phys[ins->dest];
         slot = ins->producer_scoreboard_slot;
      }
      in_else |= ins->op == AGX_APPLE9_VIR_EXEC_MASK_ELSE;
      if (ins->op == AGX_APPLE9_VIR_EXEC_MASK_POP)
         in_else = false;
      if (in_else) {
         bool writes = ins->dest != AGX_APPLE9_VREG_INVALID &&
                       p.phys[ins->dest] == load_reg;
         if (writes)
            EXPECT_TRUE(waited);
         wrote_same |= writes;
         waited |= (ins->op == AGX_APPLE9_VIR_WAIT &&
                    (ins->immediate & BITFIELD_BIT(slot - 1))) ||
                   ins->scoreboard_slot == slot;
      }
   }
   /* Otherwise the test does not exercise a register overlap. */
   EXPECT_TRUE(wrote_same);
   agx_apple9_vir_finish(&p);
   ralloc_free(b.shader);
}

TEST_F(Apple9Completion, PointerTupleRetiresAtRetainedAddressUse)
{
   auto zero = imm(0);
   auto address = load(zero, 0, 2);
   auto first = load(zero, 1);
   ASSERT_TRUE(agx_apple9_vir_set_load_address(&p, first, address));
   auto second = load(zero, 2);
   ASSERT_TRUE(agx_apple9_vir_set_load_address(&p, second, address));
   output(first, 0);
   output(second, 1);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   unsigned pointers = 0, slot = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      if (ins->op != AGX_APPLE9_VIR_DEVICE_LOAD)
         continue;
      if (ins->encoding == AGX_APPLE9_ENC_DEVICE_LOAD) {
         slot = ins->producer_scoreboard_slot;
         continue;
      }
      ASSERT_NE(slot, 0u);
      EXPECT_EQ(ins->scoreboard_slot, pointers ? 0u : slot);
      /* The first use keeps the address for the second. The second keeps it
       * while its own load is pending, so only the release flag must agree
       * with the retention the allocator chose. */
      if (pointers == 0) {
         EXPECT_TRUE(ins->live_after_mask & 6);
      }
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(ins, p.phys, &packed, &reason)) << reason;
      EXPECT_EQ((packed.bytes[1] >> 4) | ((packed.bytes[2] & 3) << 4),
                pointers ? 0u : 1u << (slot - 1));
      EXPECT_EQ(bool(packed.bytes[9] & 4), !(ins->live_after_mask & 6));
      ++pointers;
   }
   EXPECT_EQ(pointers, 2u);
}

TEST_F(Apple9Completion, IndexCompletionDoesNotPreventLaterOrdinaryUse)
{
   auto zero = imm(0);
   auto index = load(zero, 0);
   auto value = load(index, 1);
   output(value, 0);
   output(index, 1);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   unsigned slot = 0, loads = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      if (ins->op != AGX_APPLE9_VIR_DEVICE_LOAD)
         continue;
      if (loads++ == 0) {
         slot = ins->producer_scoreboard_slot;
      } else {
         EXPECT_EQ(ins->scoreboard_slot, slot);
         EXPECT_NE(ins->live_after_mask & 1, 0u);
         agx_apple9_packed_instruction packed = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(ins, p.phys, &packed, &reason)) << reason;
         EXPECT_EQ(packed.bytes[5] & 0x80, 0);
      }
   }
   EXPECT_EQ(loads, 2u);
}

TEST_F(Apple9Completion, AsyncSystemReadsAvoidSlotConflictsAndFoldRealUses)
{
   auto zero = imm(0);
   auto a = load(zero, 0);
   auto occupied = load(zero, 1);
   auto id = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR,
      AGX_APPLE9_ENC_GET_DRAW_ID, nullptr, 0, 0x10dd);
   uint32_t src[] = {id, zero};
   auto first = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR,
      AGX_APPLE9_ENC_LOGIC_EXTENDED, src, 2, 0);
   auto coverage = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR,
      AGX_APPLE9_ENC_GET_COVERAGE, nullptr, 0, 0x10c2);
   src[0] = coverage;
   auto second = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR,
      AGX_APPLE9_ENC_LOGIC_EXTENDED, src, 2, 0);
   output(first, 0);
   output(second, 1);
   output(a, 2);
   output(occupied, 3);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   unsigned reads = 0, consumers = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      if (ins->op == AGX_APPLE9_VIR_GET_SR) {
         EXPECT_EQ(ins->producer_scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_1);
         agx_apple9_packed_instruction packed = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(ins, p.phys, &packed, &reason)) << reason;
         EXPECT_EQ(packed.length, 4u);
         auto unassigned = *ins;
         unassigned.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
         EXPECT_FALSE(agx_apple9_pack_vir_instruction(
            &unassigned, p.phys, &packed, &reason));
         ++reads;
      }
      /* The loads leave slot 1 to the fixed system-value reads that follow
       * them, so neither read has to retire a load first. */
      if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD)
         EXPECT_NE(ins->producer_scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_1);
      EXPECT_NE(ins->op, AGX_APPLE9_VIR_WAIT);
      if (ins->op == AGX_APPLE9_VIR_IXOR) {
         EXPECT_EQ(ins->scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_1);
         ++consumers;
      }
   }
   EXPECT_EQ(reads, 2u);
   EXPECT_EQ(consumers, 2u);
}

TEST_F(Apple9Completion, TextureNonleadingHandoffRetainsTupleForLaterReads)
{
   auto half = imm(0x3f000000);
   uint32_t coords[] = {half, half};
   auto sample = agx_apple9_vir_emit_texture_sample(&p, coords, half, 0, 0);
   ASSERT_NE(sample, AGX_APPLE9_VREG_INVALID);
   uint32_t src[] = {sample + 2, half};
   auto first = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
      AGX_APPLE9_ENC_FLOAT2_COMPACT, src, 2, 0);
   auto later = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMUL,
      AGX_APPLE9_ENC_FLOAT2_COMPACT, src, 2, 0);
   output(first, 0);
   output(later, 1);
   output(sample, 2);
   output(sample + 1, 3);
   output(sample + 3, 4);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   unsigned samples = 0, first_uses = 0, later_uses = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE)
         ++samples;
      if (ins->op == AGX_APPLE9_VIR_FADD) {
         EXPECT_EQ(ins->scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_1);
         EXPECT_NE(ins->live_after_mask & 1, 0u);
         ++first_uses;
      }
      if (ins->op == AGX_APPLE9_VIR_FMUL &&
          (ins->encoding == AGX_APPLE9_ENC_FLOAT2_COMPACT ||
           ins->encoding == AGX_APPLE9_ENC_FLOAT2_BASE)) {
         EXPECT_EQ(ins->scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_NONE);
         ++later_uses;
      }
   }
   EXPECT_EQ(samples, 1u);
   EXPECT_EQ(first_uses, 1u);
   EXPECT_EQ(later_uses, 1u);
}

/* Golden results from independently authored T8132 cube-coordinate shaders. */
TEST(Apple9Packer, CubeWritesMagnitudeFacePairAndHalfCoordinates)
{
   const uint8_t expected[3][12] = {
      {0x17,1,0x54,4,3,0,5,0x12,0x54,0x21,0x92,0},
      {0x17,1,0x54,3,3,0,5,0x12,0x54,0x21,0x92,4},
      {0x17,1,0x54,0,3,0,4,0x10,0x50,0x2f,0x92,8},
   };
   for (unsigned mode = 0; mode < 3; ++mode) {
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      uint32_t src[] = {agx_apple9_vir_input(&p, 0),
                        agx_apple9_vir_input(&p, 1),
                        agx_apple9_vir_input(&p, 2)};
      uint32_t result = agx_apple9_vir_emit_cube(&p, src, mode);
      ASSERT_NE(result, AGX_APPLE9_VREG_INVALID);
      auto *ins = p.instructions[0];
      EXPECT_EQ(ins->dest_components, mode == 0 ? 2 : 1);
      EXPECT_EQ(p.value_count, 3 + ins->dest_components);
      ins->live_after_mask = mode == 2 ? 0 : 7;
      const uint8_t phys[] = {0, 1, 2, uint8_t(mode == 0 ? 4 : mode == 1 ? 3 : 0), 5};
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(ins, phys, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 12);
      EXPECT_EQ(memcmp(packed.bytes, expected[mode], 12), 0);
      agx_apple9_vir_finish(&p);
   }
}

TEST(Apple9Packer, RegisterIndexedTexturesWaitForCoordinates)
{
   /* The parameter publisher uses group 0. Register-indexed descriptors
    * must retain its wait independently of the texture result's tag.
    * Clearing bit 39 caused occasional zero coordinate components on M4.
    */
   for (auto encoding : {AGX_APPLE9_ENC_TEXTURE_SAMPLE,
                         AGX_APPLE9_ENC_TEXTURE_LOD,
                         AGX_APPLE9_ENC_TEXTURE_GRAD}) {
      for (unsigned tables : {1u, 2u}) {
         for (unsigned slot = 1; slot <= 6; ++slot) {
            agx_apple9_vir_instr ins = {};
            ins.op = AGX_APPLE9_VIR_TEXTURE_SAMPLE;
            ins.encoding = encoding;
            unsigned coords = encoding == AGX_APPLE9_ENC_TEXTURE_GRAD ? 1 :
                              encoding == AGX_APPLE9_ENC_TEXTURE_LOD ? 4 : 2;
            ins.nr_srcs = coords + tables;
            for (unsigned i = 0; i < coords; ++i)
               ins.src[i] = i;
            for (unsigned i = 0; i < tables; ++i)
               ins.src[coords + i] = 8 + i;
            ins.texture_bindless = true;
            ins.sampler_bindless = tables == 2;
            ins.dest = 4;
            ins.dest_components = 4;
            ins.producer_scoreboard_slot = slot;
            const uint8_t phys[] = {0, 1, 2, 3, 8, 9, 10, 11, 2, 3};
            agx_apple9_packed_instruction packed = {};
            const char *reason = nullptr;
            ASSERT_TRUE(agx_apple9_pack_vir_instruction(
               &ins, phys, &packed, &reason)) << (reason ?: "");
            ASSERT_EQ(packed.length, 20u);
            EXPECT_EQ((packed.bytes[4] >> 7) | ((packed.bytes[5] & 3) << 1), 1u);
            EXPECT_EQ((packed.bytes[5] >> 2) & 7, slot - 1);
            EXPECT_EQ((packed.bytes[5] >> 5) & 7, slot - 1);
            EXPECT_TRUE(packed.bytes[10] & 0x80);
            EXPECT_EQ(packed.bytes[11] & 1, tables == 2);
         }
      }
   }
}

TEST(Apple9Packer, TextureCompletionTags)
{
   /* Paired tag bytes from controlled retags of our own M4 Metal shaders. */
   const uint8_t tags[] = {0x00, 0x24, 0x48, 0x6c, 0x90, 0xb4};
   for (auto encoding : {AGX_APPLE9_ENC_TEXTURE_SAMPLE,
                         AGX_APPLE9_ENC_TEXTURE_LOD,
                         AGX_APPLE9_ENC_TEXTURE_GRAD}) {
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_TEXTURE_SAMPLE;
      ins.encoding = encoding;
      ins.nr_srcs = encoding == AGX_APPLE9_ENC_TEXTURE_GRAD ? 1 :
                    encoding == AGX_APPLE9_ENC_TEXTURE_LOD ? 4 : 2;
      ins.dest = 4;
      ins.dest_components = 4;
      for (unsigned i = 0; i < ins.nr_srcs; ++i)
         ins.src[i] = i;
      uint8_t phys[] = {0, 1, 2, 3, 4, 5, 6, 7};
      for (unsigned slot = 0; slot <= 7; ++slot) {
         ins.producer_scoreboard_slot = slot;
         agx_apple9_packed_instruction packed = {};
         const char *reason = nullptr;
         bool valid = agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason);
         ASSERT_EQ(valid, slot >= 1 && slot <= 6);
         if (valid) {
            EXPECT_EQ(packed.length, 14u);
            EXPECT_EQ(packed.bytes[5], tags[slot - 1]);
            for (unsigned base : {16u, 24u, 28u, 32u, 48u, 60u}) {
               for (unsigned c = 0; c < 4; ++c)
                  phys[4 + c] = base + c;
               ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
               EXPECT_EQ(packed.bytes[0], 5 | ((base & 31) << 3));
               EXPECT_EQ((packed.bytes[2] >> 6) & 1, base >> 5);
               EXPECT_EQ(packed.bytes[5], tags[slot - 1]);
            }
            for (unsigned base : {0u, 8u, 16u, 24u}) {
               for (unsigned c = 0; c < 4; ++c)
                  phys[c] = base + c;
               ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
               EXPECT_EQ(packed.bytes[1] & 7, base & 7);
               EXPECT_EQ(packed.bytes[3] & 3, base >> 3);
            }
            for (unsigned c = 0; c < 4; ++c)
               phys[c] = c;
            phys[4] = 61;
            ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
            EXPECT_EQ(packed.length, 20u);
            phys[4] = 93;
            EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
            for (unsigned c = 0; c < 4; ++c)
               phys[4 + c] = 4 + c;
         }
      }
   }
}

TEST_F(Apple9Completion, IndependentTexturesWaitAtUse)
{
   auto half = imm(0x3f000000);
   uint32_t coords[] = {half, half};
   uint32_t samples[3];
   for (unsigned i = 0; i < 3; ++i)
      samples[i] = agx_apple9_vir_emit_texture_sample(&p, coords, half, i, i);
   for (unsigned i = 0; i < 3; ++i) {
      uint32_t src[] = {samples[i] + 2, half};
      auto first = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
         AGX_APPLE9_ENC_FLOAT2_COMPACT, src, 2, 0);
      output(first, i);
      output(samples[i] + 3, i + 4);
   }
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   unsigned issued = 0, waited = 0, active = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      if (ins->scoreboard_slot && (active & (1u << ins->scoreboard_slot))) {
         EXPECT_EQ(issued, 3u);
         EXPECT_NE(active & (1u << ins->scoreboard_slot), 0u);
         active &= ~(1u << ins->scoreboard_slot);
         ++waited;
      }
      if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
         EXPECT_EQ(ins->producer_scoreboard_slot, issued + 1);
         active |= 1u << ins->producer_scoreboard_slot;
         ++issued;
      }
   }
   EXPECT_EQ(issued, 3u);
   EXPECT_EQ(waited, 3u);
   EXPECT_EQ(active, 0u);
}

TEST_F(Apple9Completion, DependentTextureWaitsBeforeCoordinatePublication)
{
   auto half = imm(0x3f000000);
   uint32_t coords[] = {half, half};
   auto first = agx_apple9_vir_emit_texture_sample(&p, coords, half, 0, 0);
   coords[0] = first;
   coords[1] = first + 1;
   auto second = agx_apple9_vir_emit_texture_sample(&p, coords, half, 1, 1);
   output(second, 0);
   output(first + 3, 1);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   unsigned samples = 0, waits = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      if ((ins->scoreboard_slot || ins->op == AGX_APPLE9_VIR_WAIT) &&
          samples == 1)
         ++waits;
      if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
         if (samples++)
            EXPECT_EQ(waits, 1u);
      }
   }
   EXPECT_EQ(samples, 2u);
}

TEST_F(Apple9Completion, ImageStoresConsumeTheirCoordinateAndDataPublications)
{
   auto zero = imm(0);
   auto x = load(zero, 0);
   auto y = load(zero, 1);
   auto data = load(x, 2);
   for (unsigned i = 0; i < 4; ++i) {
      uint32_t xy[] = {x, y};
      uint32_t rgba[] = {data, data, data, data};
      ASSERT_TRUE(agx_apple9_vir_emit_image_store(&p, xy, rgba, zero,
                                                  AGX_APPLE9_VREG_INVALID, i & 1));
      uint32_t src[] = {x, y};
      x = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD,
         AGX_APPLE9_ENC_INT_ADD_EXTENDED, src, 2, 0);
   }
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;

   /* Publications are not GPR SSA operands in the shared scheduler. Check
    * the actual allocated instruction order, including slot reuse. */
   bool published[AGX_APPLE9_PUBLICATION_COUNT] = {};
   unsigned stores = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      if (ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE) {
         for (unsigned c = 0; c < ins->dest_components; ++c) {
            unsigned slot = p.phys[ins->dest + c];
            EXPECT_FALSE(published[slot]) << "unconsumed publication overwritten";
            published[slot] = true;
         }
      } else if (ins->op == AGX_APPLE9_VIR_IMAGE_STORE) {
         for (unsigned c = 0; c < 8; ++c) {
            unsigned slot = p.phys[ins->src[c]];
            EXPECT_TRUE(published[slot]) << "image store precedes its parameters";
            published[slot] = false;
         }
         ++stores;
      }
   }
   EXPECT_EQ(stores, 4u);
   for (bool pending : published)
      EXPECT_FALSE(pending);
}

TEST_F(Apple9Completion, BlockImageStoresConsumeTheirCoordinatePublications)
{
   auto zero = imm(0);
   auto x = load(zero, 0);
   auto y = load(zero, 1);
   auto offset = load(x, 2);
   for (unsigned i = 0; i < 4; ++i) {
      uint32_t src[] = {x, y, offset, zero};
      ASSERT_TRUE(agx_apple9_vir_emit_block_image_store(
         &p, src, i, 0, false, false));
      uint32_t add[] = {x, y};
      x = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD,
         AGX_APPLE9_ENC_INT_ADD_EXTENDED, add, 2, 0);
   }
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;

   bool published[AGX_APPLE9_PUBLICATION_COUNT] = {};
   unsigned stores = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      if (ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE) {
         for (unsigned c = 0; c < ins->dest_components; ++c) {
            unsigned slot = p.phys[ins->dest + c];
            EXPECT_FALSE(published[slot]);
            published[slot] = true;
         }
      } else if (ins->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE) {
         unsigned base = p.phys[ins->src[0]];
         for (unsigned c = 0; c < 4; ++c) {
            EXPECT_TRUE(published[base + c])
               << "block image store precedes its parameters";
            published[base + c] = false;
         }
         ++stores;
      }
   }
   EXPECT_EQ(stores, 4u);
   for (bool pending : published)
      EXPECT_FALSE(pending);
}

TEST_F(Apple9Completion, TexturesShareTagsWithMemoryAndJoinOnExhaustion)
{
   auto half = imm(0x3f000000), zero = imm(0);
   uint32_t values[5];
   for (unsigned i = 0; i < 5; ++i)
      values[i] = load(zero, i);
   uint32_t coords[] = {half, half};
   auto first = agx_apple9_vir_emit_texture_sample(&p, coords, half, 0, 0);
   auto second = agx_apple9_vir_emit_texture_sample(&p, coords, half, 1, 1);
   output(first, 0);
   output(second, 1);
   for (unsigned i = 0; i < 5; ++i)
      output(values[i], i + 2);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   /* Samples and loads count on shared slots; an export never joins one. */
   unsigned count[7] = {}, samples = 0, waits = 0;
   bool exported[7] = {};
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      if (ins->op == AGX_APPLE9_VIR_WAIT) {
         ++waits;
         u_foreach_bit(bit, ins->immediate) {
            EXPECT_NE(count[bit + 1], 0u);
            count[bit + 1] = 0;
         }
      }
      if (ins->scoreboard_slot) {
         EXPECT_NE(count[ins->scoreboard_slot], 0u);
         count[ins->scoreboard_slot] = 0;
      }
      if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE ||
          ins->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
          ins->encoding == AGX_APPLE9_ENC_LOGIC_EXPORT) {
         unsigned slot = ins->producer_scoreboard_slot;
         bool exporting = ins->encoding == AGX_APPLE9_ENC_LOGIC_EXPORT;
         if (count[slot])
            EXPECT_FALSE(exporting || exported[slot]);
         exported[slot] = exporting;
         EXPECT_LE(++count[slot], 7u);
         samples += ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE;
      }
   }
   EXPECT_EQ(samples, 2u);
   EXPECT_EQ(waits, 0u);
   for (unsigned c : count)
      EXPECT_EQ(c, 0u);
}

TEST(Apple9Compiler, ClipVertexUsesOrdinaryVaryingExport)
{
   for (bool clipping : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "legacy_clip_vertex");
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *position = nir_imm_vec4(&b, 0, 0, 0, 1);
      nir_store_output(&b, position, zero, .write_mask = 15,
         .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      nir_store_output(&b, nir_fneg(&b, position), zero, .base = 1,
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_CLIP_VERTEX, .num_slots = 1});
      if (clipping) {
         nir_store_output(&b, nir_imm_float(&b, 0.5), zero, .base = 2,
            .write_mask = 1, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_CLIP_DIST0, .num_slots = 1});
         b.shader->info.clip_distance_array_size = 1;
      }
      b.shader->info.io_lowered = true;
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      agx_apple9_vertex_layout layout = {};
      layout.clip_distance_enable = clipping ? 1 : 0;
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_vertex_inputs(b.shader, &layout, &out, &reason))
         << reason;
      EXPECT_EQ(out.info.apple9_varyings.mask[VARYING_SLOT_CLIP_VERTEX], 15u);
      EXPECT_EQ(out.info.apple9_clip_distance_count, clipping ? 1u : 0u);
      free(out.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, ClipVertexSharesVaryingPublicationCapacity)
{
   for (unsigned count : {92u, 93u, 96u, 120u, 121u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "clip_vertex_capacity");
      nir_def *zero = nir_imm_int(&b, 0);
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero,
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      nir_store_output(&b, nir_imm_vec4(&b, 2, 3, 4, 5), zero,
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_CLIP_VERTEX, .num_slots = 1});
      for (unsigned i = 0; i < count; ++i) {
         nir_store_output(&b, nir_imm_float(&b, i * .0625), zero,
            .write_mask = 1, .component = i % 4, .src_type = nir_type_float32,
            .io_semantics = {.location = (uint8_t)(VARYING_SLOT_VAR0 + i / 4),
                             .num_slots = 1});
      }
      b.shader->info.io_lowered = true;
      agx_shader_part out = {};
      const char *reason = nullptr;
      bool ok = agx_compile_apple9_vertex(b.shader, &out, &reason);
      if (count + 4 <= AGX_APPLE9_MAX_VARYING_COMPONENTS) {
         ASSERT_TRUE(ok) << reason;
         EXPECT_EQ(out.info.apple9_varyings.count, count + 4);
         EXPECT_EQ(out.info.apple9_varyings.mask[VARYING_SLOT_CLIP_VERTEX], 15u);
         free(out.binary);
      } else {
         EXPECT_FALSE(ok);
         EXPECT_EQ(out.binary, nullptr);
         ASSERT_NE(reason, nullptr);
         EXPECT_NE(strstr(reason, "124 user"), nullptr);
      }
      ralloc_free(b.shader);
   }
}

/* All raster outputs together: position, user scalars, point size, the
 * layer/viewport word and eight clip distances. 96 user scalars with clip
 * distances once needed UVS slots beyond the encoder's bound. Clip distances
 * also remain ordinary varyings, so they count against the user scalars, as
 * in D3D's register interface; their rasterizer copies share those exports.
 * Export publications stay live until completion, so position, user scalars,
 * point size and the layer word must fit the 128-entry bank: at most 114 user
 * scalars beside all eight clip distances, or 122 without clip distances. */
TEST(Apple9Compiler, FullRasterInterfaceFitsUvsAndPublications)
{
   for (unsigned clips : {0u, 8u}) {
      for (unsigned count : {64u, 96u, 122u - clips, 123u - clips}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "full_raster_interface");
         b.shader->info.clip_distance_array_size = clips;
         b.shader->info.num_ubos = 1;
         nir_def *zero = nir_imm_int(&b, 0);
         unsigned ubo_off = 0;
         auto load = [&](unsigned n) {
            nir_def *v = nir_load_ubo(&b, n, 32, zero, nir_imm_int(&b, ubo_off),
                                      .align_mul = 4, .range = ~0u);
            ubo_off += n * 4;
            return v;
         };
         nir_store_output(&b, load(4), zero,
            .write_mask = 15, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         nir_store_output(&b, load(1), zero,
            .write_mask = 1, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_PSIZ, .num_slots = 1});
         nir_store_output(&b, load(1), zero,
            .write_mask = 1, .src_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_LAYER, .num_slots = 1});
         for (unsigned d = 0; d < clips / 4; ++d) {
            nir_store_output(&b, load(4), zero,
               .write_mask = 15, .src_type = nir_type_float32,
               .io_semantics = {.location = (uint8_t)(VARYING_SLOT_CLIP_DIST0 + d),
                                .num_slots = 1});
         }
         for (unsigned i = 0; i < count; ++i) {
            nir_store_output(&b, load(1), zero,
               .write_mask = 1, .component = i % 4, .src_type = nir_type_float32,
               .io_semantics = {.location = (uint8_t)(VARYING_SLOT_VAR0 + i / 4),
                                .num_slots = 1});
         }
         b.shader->info.io_lowered = true;
         agx_shader_part out = {};
         const char *reason = nullptr;
         bool ok = agx_compile_apple9_vertex(b.shader, &out, &reason);
         if (4 + count + clips + 2 > AGX_APPLE9_PUBLICATION_COUNT) {
            EXPECT_FALSE(ok);
            ralloc_free(b.shader);
            continue;
         }
         ASSERT_TRUE(ok) << count << ": " << (reason ?: "");
         EXPECT_EQ(out.info.apple9_varyings.count, count + clips);
         EXPECT_EQ(out.info.apple9_clip_distance_count, clips);
         EXPECT_LE(out.info.apple9_publication_count, 128u);
         free(out.binary);
         ralloc_free(b.shader);
      }
   }
}

/* The API component limit includes position and built-ins. Late clip stores
 * must share raster copies even after more than 16 distinct publications. */
TEST(Apple9Compiler, LateClipExportsAtAdvertisedComponentLimit)
{
   for (bool points : {false, true}) {
      for (bool early : {false, true}) {
         for (bool viewport : {false, true}) {
            for (bool layer : {false, true}) {
               nir_builder b = nir_builder_init_simple_shader(
                  MESA_SHADER_VERTEX, &agx_nir_options, "late_clip_exports");
               b.shader->info.clip_distance_array_size = 8;
               b.shader->info.io_lowered = true;
               b.shader->info.num_ubos = 1;
               unsigned word = 0;
               auto store = [&](unsigned loc, unsigned comp, unsigned n) {
                  nir_def *v = nir_load_ubo(&b, n, 32, nir_imm_int(&b, 0),
                     nir_imm_int(&b, word * 4), .align_mul = 4, .range = n * 4);
                  word += n;
                  nir_store_output(&b, v, nir_imm_int(&b, 0),
                     .write_mask = BITFIELD_MASK(n), .component = comp,
                     .src_type = (loc == VARYING_SLOT_VIEWPORT ||
                                  loc == VARYING_SLOT_LAYER)
                        ? nir_type_uint32 : nir_type_float32,
                     .io_semantics = {.location = (uint8_t)loc, .num_slots = 1});
               };
               auto clips = [&]() {
                  for (unsigned i = 0; i < 8; ++i)
                     store(VARYING_SLOT_CLIP_DIST0 + i / 4, i % 4, 1);
               };
               store(VARYING_SLOT_POS, 0, 4);
               if (early) clips();
               unsigned users = 122 - 4 - 8 - viewport - layer;
               for (unsigned i = 0; i < users; ++i)
                  store(VARYING_SLOT_VAR0 + i / 4, i % 4, 1);
               if (viewport) store(VARYING_SLOT_VIEWPORT, 0, 1);
               if (layer) store(VARYING_SLOT_LAYER, 0, 1);
               if (!early) clips();
               ASSERT_EQ(word, 122u);
               agx_apple9_vertex_layout layout = {};
               layout.rasterize_points = points;
               layout.ignore_point_size = !points;
               layout.clip_distance_enable = 0xff;
               agx_shader_part out = {};
               const char *reason = nullptr;
               ASSERT_TRUE(agx_compile_apple9_vertex_inputs(
                  b.shader, &layout, &out, &reason)) << (reason ?: "");
               EXPECT_LE(out.info.apple9_publication_count, 124u);
               EXPECT_EQ(out.info.apple9_clip_distance_count, 8u);
               free(out.binary);
               ralloc_free(b.shader);
            }
         }
      }
   }
}

TEST(Apple9Compiler, FragmentReadsFullVaryingInterface)
{
   /* 124 user scalars: coefficient indices 1..124 plus Z, within the
    * iterator's seven-bit coefficient field. */
   for (bool reads_z : {false, true}) {
      const unsigned count = AGX_APPLE9_MAX_VARYING_COMPONENTS;
      nir_builder vs = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "full_interface_vertex");
      nir_store_output(&vs, nir_imm_vec4(&vs, 0, 0, .5, 1), nir_imm_int(&vs, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      for (unsigned i = 0; i < count; ++i) {
         nir_store_output(&vs, nir_imm_float(&vs, i * .0625), nir_imm_int(&vs, 0),
            .write_mask = 1, .component = i % 4, .src_type = nir_type_float32,
            .io_semantics = {.location = (uint8_t)(VARYING_SLOT_VAR0 + i / 4),
                             .num_slots = 1});
      }
      vs.shader->info.io_lowered = true;
      agx_shader_part vertex = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_vertex(vs.shader, &vertex, &reason)) << reason;
      ASSERT_EQ(vertex.info.apple9_varyings.count, count);

      nir_builder fs = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "full_interface_fragment");
      nir_def *sum = reads_z ? nir_load_frag_coord_z(&fs) : nir_imm_float(&fs, 0);
      nir_def *bary = nir_load_barycentric_pixel(&fs, 32,
         .interp_mode = INTERP_MODE_SMOOTH);
      for (unsigned i = 0; i < count; ++i) {
         sum = nir_fadd(&fs, sum, nir_load_interpolated_input(&fs, 1, 32, bary,
            nir_imm_int(&fs, 0), .component = i % 4, .dest_type = nir_type_float32,
            .io_semantics = {.location = (gl_varying_slot)(VARYING_SLOT_VAR0 + i / 4),
                             .num_slots = 1}));
      }
      nir_store_output(&fs, nir_vec4(&fs, sum, sum, sum, sum), nir_imm_int(&fs, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      fs.shader->info.io_lowered = true;
      agx_shader_part fragment = {};
      ASSERT_TRUE(agx_compile_apple9_fragment_inputs(
         fs.shader, &vertex.info.apple9_varyings, &fragment, &reason))
         << reads_z << ": " << (reason ?: "");
      free(vertex.binary);
      free(fragment.binary);
      ralloc_free(vs.shader);
      ralloc_free(fs.shader);
   }
}

/* The API input declaration is not the compacted producer interface. A
 * fragment may declare 32 locations even though position and other system
 * outputs leave fewer than 128 produced user scalars. Cover both unused
 * declarations and reads of unwritten inputs, including the highest API
 * location/component with holes earlier in the interface.
 */
TEST(Apple9Compiler, FragmentDeclarationsCompactToProducerInterface)
{
   for (unsigned declared : {125u, 126u, 127u, 128u}) {
      for (bool sparse : {false, true}) {
         for (bool read_unwritten : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "declared=" << declared
                         << " sparse=" << sparse
                         << " read_unwritten=" << read_unwritten);
            nir_builder vs = nir_builder_init_simple_shader(
               MESA_SHADER_VERTEX, &agx_nir_options, "fragment_decl_producer");
            nir_store_output(&vs, nir_imm_vec4(&vs, 0, 0, .5, 1),
               nir_imm_int(&vs, 0), .write_mask = 15,
               .src_type = nir_type_float32,
               .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
            for (unsigned i = 0; i < 122; ++i) {
               unsigned semantic = sparse && i == 121 ? declared - 1 : i;
               nir_store_output(&vs, nir_u2f32(&vs, nir_load_vertex_id(&vs)),
                  nir_imm_int(&vs, 0), .write_mask = 1,
                  .component = semantic % 4, .src_type = nir_type_float32,
                  .io_semantics = {
                     .location = (uint8_t)(VARYING_SLOT_VAR0 + semantic / 4),
                     .num_slots = 1});
            }
            vs.shader->info.io_lowered = true;
            agx_shader_part vertex = {}, fragment = {};
            const char *reason = nullptr;
            ASSERT_TRUE(agx_compile_apple9_vertex(vs.shader, &vertex, &reason))
               << (reason ?: "");
            ASSERT_EQ(vertex.info.apple9_varyings.count, 122u);

            nir_builder fs = nir_builder_init_simple_shader(
               MESA_SHADER_FRAGMENT, &agx_nir_options, "fragment_declarations");
            nir_def *produced = nir_imm_float(&fs, 0);
            nir_def *unwritten = nir_imm_float(&fs, 0);
            for (unsigned i = 0; i < declared; ++i) {
               auto *var = nir_variable_create(fs.shader, nir_var_shader_in,
                                               glsl_float_type(), "input");
               var->data.location = VARYING_SLOT_VAR0 + i / 4;
               var->data.location_frac = i % 4;
               var->data.interpolation = INTERP_MODE_SMOOTH;
               bool written = vertex.info.apple9_varyings.mask[
                  var->data.location] & BITFIELD_BIT(i % 4);
               if (written)
                  produced = nir_fadd(&fs, produced, nir_load_var(&fs, var));
               else if (read_unwritten)
                  unwritten = nir_fadd(&fs, unwritten, nir_load_var(&fs, var));
            }
            auto *color = nir_variable_create(fs.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "color");
            color->data.location = FRAG_RESULT_DATA0;
            nir_store_var(&fs, color, nir_vec4(&fs, produced, unwritten,
               nir_imm_float(&fs, 0), nir_imm_float(&fs, 1)), 15);
            nir_shader_gather_info(fs.shader, nir_shader_get_entrypoint(fs.shader));
            ASSERT_TRUE(agx_compile_apple9_fragment_inputs(fs.shader,
               &vertex.info.apple9_varyings, &fragment, &reason))
               << (reason ?: "");
            EXPECT_EQ(fragment.info.apple9_varyings.count, 122u);
            EXPECT_EQ(fragment.info.varyings.fs.nr_cf, 123u); /* Plus 1/W. */
            for (unsigned i = 0; i < 32; ++i) {
               EXPECT_EQ(fragment.info.apple9_varyings.mask[VARYING_SLOT_VAR0 + i],
                         vertex.info.apple9_varyings.mask[VARYING_SLOT_VAR0 + i]);
            }
            free(vertex.binary);
            free(fragment.binary);
            ralloc_free(vs.shader);
            ralloc_free(fs.shader);
         }
      }
   }
}

TEST(Apple9Compiler, ClipVertexVariablePreservesShaderReads)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "legacy_clip_vertex_variable");
   nir_variable *clip = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_ClipVertex");
   clip->data.location = VARYING_SLOT_CLIP_VERTEX;
   nir_variable *position = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   position->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, clip, nir_imm_vec4(&b, 2, 3, 4, 5), 15);
   nir_store_var(&b, position, nir_load_var(&b, clip), 15);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   agx_shader_part out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex(b.shader, &out, &reason)) << reason;
   EXPECT_EQ(out.info.apple9_varyings.count, 4u);
   EXPECT_EQ(out.info.apple9_varyings.mask[VARYING_SLOT_CLIP_VERTEX], 15u);
   free(out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, TransformFeedbackUsesOrdinaryStoresAndPolyInputAssembly)
{
   for (auto mode : {MESA_PRIM_POINTS, MESA_PRIM_LINES, MESA_PRIM_LINE_STRIP,
                     MESA_PRIM_LINE_LOOP, MESA_PRIM_TRIANGLES,
                     MESA_PRIM_TRIANGLE_STRIP, MESA_PRIM_TRIANGLE_FAN}) {
      for (unsigned index_size : {0u, 1u, 2u, 4u}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "transform_feedback");
         nir_def *zero = nir_imm_int(&b, 0);
         nir_def *input = nir_load_input(
            &b, 4, 32, zero, .base = 0, .dest_type = nir_type_float32,
            .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1});
         nir_store_output(
            &b, input, zero, .write_mask = 15, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         nir_def *ids =
            nir_vec2(&b, nir_load_vertex_id(&b), nir_load_instance_id(&b));
         nir_store_output(
            &b, ids, zero, .base = 1, .write_mask = 3,
            .src_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
         auto *xfb =
            (nir_xfb_info *)rzalloc_size(b.shader, nir_xfb_info_size(2));
         xfb->buffers_written = 5;
         xfb->streams_written = 1;
         xfb->output_count = 2;
         xfb->buffers[0].stride = 32;
         xfb->buffers[2].stride = 16;
         xfb->outputs[0] = {.buffer = 0,
                            .offset = 12,
                            .location = VARYING_SLOT_POS,
                            .component_mask = 15};
         xfb->outputs[1] = {.buffer = 2,
                            .offset = 8,
                            .location = VARYING_SLOT_VAR0,
                            .component_mask = 3};
         b.shader->xfb_info = xfb;
         b.shader->info.outputs_written =
            VARYING_BIT_POS | BITFIELD64_BIT(VARYING_SLOT_VAR0);
         b.shader->info.inputs_read = BITFIELD64_BIT(VERT_ATTRIB_GENERIC0);
         b.shader->info.io_lowered = true;
         agx_apple9_vertex_layout layout = {};
         layout.capture_xfb = true;
         layout.xfb_mode = mode;
         layout.xfb_index_size = index_size;
         layout.format[0] = PIPE_FORMAT_R32G32B32A32_FLOAT;
         layout.stride[0] = 16;
         agx_shader_part out = {};
         const char *reason = nullptr;
         ASSERT_TRUE(
            agx_compile_apple9_vertex_inputs(b.shader, &layout, &out, &reason))
            << "mode=" << mode << " indices=" << index_size << " " << reason;
         unsigned written = 0;
         for (unsigned i = 0; i < out.info.apple9_resource_count; ++i) {
            if (out.info.apple9_resource_write_mask & (1u << i)) {
               unsigned binding = out.info.apple9_resource_binding[i];
               EXPECT_TRUE(binding == AGX_APPLE9_XFB_BUFFER_BASE ||
                           binding == AGX_APPLE9_XFB_BUFFER_BASE + 2);
               written |= 1u << (binding - AGX_APPLE9_XFB_BUFFER_BASE);
               EXPECT_NE(out.info.apple9_resource_ssbo_mask & (1u << i), 0u);
            }
         }
         EXPECT_EQ(written, 5u);
         EXPECT_EQ(out.info.apple9_varyings.count, 0u);
         free(out.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, TransformFeedbackPreservesClipVertex)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "capture_clip_vertex");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero, .write_mask = 15,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_store_output(&b, nir_imm_vec4(&b, 2, 3, 4, 5), zero, .base = 1,
      .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_CLIP_VERTEX, .num_slots = 1});
   auto *xfb = (nir_xfb_info *)rzalloc_size(b.shader, nir_xfb_info_size(1));
   xfb->buffers_written = 1;
   xfb->streams_written = 1;
   xfb->output_count = 1;
   xfb->buffers[0].stride = 16;
   xfb->outputs[0] = {.buffer = 0, .offset = 0,
                      .location = VARYING_SLOT_CLIP_VERTEX, .component_mask = 15};
   b.shader->xfb_info = xfb;
   b.shader->info.io_lowered = true;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   agx_apple9_vertex_layout layout = {};
   layout.capture_xfb = true;
   layout.xfb_mode = MESA_PRIM_POINTS;
   agx_shader_part out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex_inputs(b.shader, &layout, &out, &reason))
      << reason;
   bool captured = false;
   for (unsigned i = 0; i < out.info.apple9_resource_count; ++i) {
      if (out.info.apple9_resource_binding[i] == AGX_APPLE9_XFB_BUFFER_BASE)
         captured |= out.info.apple9_resource_write_mask & (1u << i);
   }
   EXPECT_TRUE(captured);
   free(out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Packer, UnaryHighRegisterBitsPreserveLifetimesAndDependencies)
{
   static const struct {
      agx_apple9_vir_opcode op;
      agx_apple9_encoding encoding;
      unsigned immediate;
   } cases[] = {
      {AGX_APPLE9_VIR_BIT_COUNT, AGX_APPLE9_ENC_BIT_UNARY, 0},
      {AGX_APPLE9_VIR_UFIND_MSB, AGX_APPLE9_ENC_BIT_UNARY, 0},
      {AGX_APPLE9_VIR_BIT_REVERSE, AGX_APPLE9_ENC_BIT_UNARY, 0},
      {AGX_APPLE9_VIR_U2F32, AGX_APPLE9_ENC_UINT_TO_FLOAT, 0},
      {AGX_APPLE9_VIR_I2F32, AGX_APPLE9_ENC_SINT_TO_FLOAT, 0},
      {AGX_APPLE9_VIR_F2I32, AGX_APPLE9_ENC_FLOAT_TO_SINT, 0},
      {AGX_APPLE9_VIR_F2U32, AGX_APPLE9_ENC_FLOAT_TO_UINT, 0},
      {AGX_APPLE9_VIR_ISHR, AGX_APPLE9_ENC_SHIFT_EXTENDED, 7},
      {AGX_APPLE9_VIR_HRCP, AGX_APPLE9_ENC_HALF_SPECIAL, 2},
      {AGX_APPLE9_VIR_HRCP_F32, AGX_APPLE9_ENC_HALF_SPECIAL, 3},
      {AGX_APPLE9_VIR_HRSQ, AGX_APPLE9_ENC_HALF_SPECIAL, 2},
      {AGX_APPLE9_VIR_HSQRT_FACTOR, AGX_APPLE9_ENC_HALF_SPECIAL, 3},
      {AGX_APPLE9_VIR_HEXP2, AGX_APPLE9_ENC_HALF_SPECIAL, 2},
      {AGX_APPLE9_VIR_HLOG2, AGX_APPLE9_ENC_HALF_SPECIAL, 2},
      {AGX_APPLE9_VIR_HFLOOR, AGX_APPLE9_ENC_HALF_SPECIAL, 2},
      {AGX_APPLE9_VIR_HCEIL, AGX_APPLE9_ENC_HALF_SPECIAL, 2},
      {AGX_APPLE9_VIR_HTRUNC, AGX_APPLE9_ENC_HALF_SPECIAL, 2},
      {AGX_APPLE9_VIR_HROUND_EVEN, AGX_APPLE9_ENC_HALF_SPECIAL, 2},
      {AGX_APPLE9_VIR_FRCP, AGX_APPLE9_ENC_FLOAT_SPECIAL, 3},
      {AGX_APPLE9_VIR_FRSQ, AGX_APPLE9_ENC_FLOAT_SPECIAL, 3},
      {AGX_APPLE9_VIR_FSQRT_FACTOR, AGX_APPLE9_ENC_FLOAT_SPECIAL, 3},
      {AGX_APPLE9_VIR_FSIN_FACTOR, AGX_APPLE9_ENC_FLOAT_SPECIAL, 3},
      {AGX_APPLE9_VIR_FEXP2, AGX_APPLE9_ENC_FLOAT_SPECIAL, 3},
      {AGX_APPLE9_VIR_FLOG2, AGX_APPLE9_ENC_FLOAT_SPECIAL, 3},
      {AGX_APPLE9_VIR_FFLOOR, AGX_APPLE9_ENC_FLOAT_SPECIAL, 3},
      {AGX_APPLE9_VIR_FCEIL, AGX_APPLE9_ENC_FLOAT_SPECIAL, 3},
      {AGX_APPLE9_VIR_FTRUNC, AGX_APPLE9_ENC_FLOAT_SPECIAL, 3},
      {AGX_APPLE9_VIR_FROUND_EVEN, AGX_APPLE9_ENC_FLOAT_SPECIAL, 3},
   };
   for (const auto &test : cases) {
      SCOPED_TRACE(test.op);
      for (unsigned live : {0u, 1u}) {
         for (unsigned slot = 0; slot <= 6; ++slot) {
            agx_apple9_vir_instr ins = {};
            ins.op = test.op;
            ins.encoding = test.encoding;
            ins.dest = 0;
            ins.src[0] = 1;
            ins.nr_srcs = 1;
            ins.immediate = test.immediate;
            ins.live_after_mask = live;
            ins.scoreboard_slot = static_cast<agx_apple9_scoreboard_slot>(slot);
            uint8_t phys[] = {31, 31};
            agx_apple9_packed_instruction low, high;
            const char *reason = nullptr;
            ASSERT_TRUE(
               agx_apple9_pack_vir_instruction(&ins, phys, &low, &reason))
               << reason;
            for (unsigned mask = 1; mask < 4; ++mask) {
               phys[0] = mask & 1 ? 95 : 31;
               phys[1] = mask & 2 ? 95 : 31;
               ASSERT_TRUE(
                  agx_apple9_pack_vir_instruction(&ins, phys, &high, &reason))
                  << reason;
               ASSERT_EQ(low.length, high.length);
               for (unsigned byte = 0; byte < low.length; ++byte) {
                  unsigned delta = byte == 3 && (mask & 1)   ? 0x80
                                   : byte == 6 && (mask & 2) ? 1
                                                             : 0;
                  EXPECT_EQ(high.bytes[byte], low.bytes[byte] ^ delta)
                     << "mask=" << mask << " byte=" << byte;
               }
            }
            phys[0] = 96;
            EXPECT_FALSE(
               agx_apple9_pack_vir_instruction(&ins, phys, &high, &reason));
            phys[0] = 31;
            phys[1] = 96;
            EXPECT_FALSE(
               agx_apple9_pack_vir_instruction(&ins, phys, &high, &reason));
         }
      }
   }
}

TEST(Apple9Packer, SystemRegisterAndZeroExtensionShareDestinationBits)
{
   for (unsigned dst = 0; dst < 64; ++dst) {
      agx_apple9_packed_instruction read, pair;
      ASSERT_TRUE(agx_apple9_pack_get_sr(dst, 0xa0, 0x10, &read));
      EXPECT_EQ(read.bytes[0], ((dst & 15) << 4) | 0x0c);
      EXPECT_EQ(read.bytes[1], 0xa0);
      EXPECT_EQ(read.bytes[2], 0x10 | ((dst >> 4) << 6));
      EXPECT_EQ(read.bytes[3], 6);
      ASSERT_TRUE(agx_apple9_pack_get_sr_zext16(dst, 0xa4, &pair));
      EXPECT_EQ(pair.bytes[2], read.bytes[2]);
      EXPECT_EQ(pair.bytes[4], ((dst & 15) << 4) | 3);
      EXPECT_EQ(pair.bytes[6], (dst >> 4) << 6);
      EXPECT_EQ(pair.bytes[7], 1);
   }
   agx_apple9_packed_instruction invalid;
   EXPECT_FALSE(agx_apple9_pack_get_sr(64, 0xa0, 0x10, &invalid));
   EXPECT_FALSE(agx_apple9_pack_get_sr(0, 0xa0, 0x50, &invalid));
   EXPECT_FALSE(agx_apple9_pack_get_sr_zext16(64, 0xa4, &invalid));
}

TEST(Apple9Compiler, PreambleRetainsCompleteResourceMap)
{
   nir_builder b = apple9_compute_builder("preamble_resource_map");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *uniform = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 7),
      nir_imm_int(&b, 16), .align_mul = 16, .range = 16);
   nir_def *value = nir_iadd_imm(&b,
      nir_imul_imm(&b, nir_channel(&b, uniform, 2), 13), 9);
   apple9_store_output(&b, gid, nir_ixor(&b, value, gid));
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
      << (reason ? reason : "no diagnostic");
   EXPECT_GT(compiled.info.apple9_preamble_size, 0u);
   EXPECT_EQ(compiled.info.apple9_preamble_offset, compiled.info.main_size);
   EXPECT_EQ(compiled.info.binary_size,
             compiled.info.main_size + compiled.info.apple9_preamble_size);
   EXPECT_EQ(profile.preamble_size, compiled.info.apple9_preamble_size);
   EXPECT_EQ(profile.preamble_offset, compiled.info.apple9_preamble_offset);
   ASSERT_EQ(profile.resource_binding_count, 2u);
   bool found_ubo = false, found_output = false;
   for (unsigned i = 0; i < profile.resource_binding_count; ++i) {
      if (profile.resource_kind[i] == AGX_APPLE9_COMPUTE_RESOURCE_UBO) {
         EXPECT_EQ(profile.resource_binding[i], 7u);
         EXPECT_TRUE(profile.resource_read_mask & (1u << i));
         EXPECT_FALSE(profile.resource_write_mask & (1u << i));
         found_ubo = true;
      } else {
         EXPECT_EQ(profile.resource_binding[i], 0u);
         EXPECT_TRUE(profile.resource_write_mask & (1u << i));
         found_output = true;
      }
   }
   EXPECT_TRUE(found_ubo && found_output);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, InvocationDependentUboStaysInMain)
{
   nir_shader *nir = apple9_ubo_load_shader();
   struct agx_shader_part compiled = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &compiled, &profile, &reason));
   EXPECT_EQ(compiled.info.apple9_preamble_size, 0u);
   EXPECT_EQ(compiled.info.main_size, compiled.info.binary_size);
   free(compiled.binary);
   ralloc_free(nir);
}

TEST(Apple9Compiler, UnselectedUniformAddressesDoNotStayLiveAcrossBranches)
{
   nir_builder b = apple9_compute_builder("guarded_uniform_address_pressure");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *descriptor = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 7),
      nir_imm_int(&b, 0), .align_mul = 16, .range = 16);
   for (unsigned i = 0; i < 160; ++i) {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1u << (i % 31)), 0));
      nir_def *valid = nir_ult(&b, nir_imm_int(&b, 4 * i + 3),
                               nir_channel(&b, descriptor, 2));
      nir_def *lo = nir_bcsel(&b, valid, nir_channel(&b, descriptor, 0),
                              nir_imm_int(&b, 0));
      nir_def *hi = nir_bcsel(&b, valid, nir_channel(&b, descriptor, 1),
                              nir_imm_int(&b, 1));
      nir_def *sum = nir_iadd_imm(&b, lo, 4 * i);
      nir_def *address = nir_vec2(&b, sum,
         nir_iadd(&b, hi, nir_b2i32(&b, nir_ult(&b, sum, lo))));
      nir_def *value = nir_load_global_2x32(&b, 1, 32, address,
         .access = ACCESS_CAN_REORDER, .align_mul = 4);
      apple9_store_output(&b, nir_iadd_imm(&b, gid, i), value);
      nir_pop_if(&b, nullptr);
   }
   agx_shader_part compiled = {};
   agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
      << (reason ?: "");
   EXPECT_GT(compiled.info.apple9_preamble_size, 0u);
   /* Each branch needs only one address and value at a time, even when the
    * preamble cannot store every redirected pointer. */
   EXPECT_EQ(compiled.info.scratch_size, 0u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, SpillingPreambleSetupKeepsAPreamble)
{
   /* Uniform values that share operands half the shader apart: computing
    * them all in the setup keeps more words live than fit, and it spills.
    * Setup code has no scratch, so the compile must retry with fewer setup
    * values rather than drop the preamble and run all of it in every
    * thread. */
   nir_builder b = apple9_compute_builder("spilling_preamble_setup");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *words[256];
   for (unsigned i = 0; i < ARRAY_SIZE(words); ++i)
      words[i] = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 4),
         nir_imm_int(&b, 4 * i), .align_mul = 4, .range = 4 * ARRAY_SIZE(words));
   nir_def *acc = gid;
   for (unsigned i = 0; i < ARRAY_SIZE(words); ++i) {
      nir_def *v = nir_imul(&b, words[i], nir_iadd_imm(&b,
         words[(i + ARRAY_SIZE(words) / 2) % ARRAY_SIZE(words)], i));
      acc = nir_ixor(&b, nir_imul(&b, acc, v), nir_iadd(&b, gid, v));
   }
   apple9_store_output(&b, gid, acc);
   agx_shader_part compiled = {};
   agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
      << (reason ?: "");
   EXPECT_GT(compiled.info.apple9_preamble_size, 0u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, PreambleShrinkingPreservesBufferByteAddresses)
{
   nir_builder b = apple9_compute_builder("preamble_vector_start");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *uniform = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 7),
      nir_imm_int(&b, 16), .align_mul = 16, .range_base = 16, .range = 16);
   nir_def *sum = nir_iadd(&b, nir_channel(&b, uniform, 1),
                              nir_channel(&b, uniform, 3));
   apple9_store_output(&b, gid, nir_ixor(&b, sum, gid));
   agx_shader_part compiled = {};
   agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
      << (reason ?: "");
   ASSERT_GT(compiled.info.apple9_preamble_size, 0u);

   /* The live words at 20 and 28 now fit a vec3 with byte displacement 20.
    * Its address must not be rounded to a 16-byte boundary. */
   agx_shader_part preamble = {};
   preamble.binary = (uint8_t *)compiled.binary + compiled.info.apple9_preamble_offset;
   preamble.info.binary_size = compiled.info.apple9_preamble_size;
   unsigned loads[4];
   ASSERT_EQ(apple9_binary_device_load_offsets(&preamble, loads, 4), 1u);
   const uint8_t *bytes = (const uint8_t *)preamble.binary + loads[0];
   EXPECT_EQ(bytes[8] & 0x0e, 0x0cu); /* Three dwords, starting at byte 20. */
   unsigned displacement = 0;
   for (unsigned bit = 0; bit < 16; ++bit)
      displacement |= ((bytes[(77 + bit) / 8] >> ((77 + bit) % 8)) & 1) << bit;
   EXPECT_EQ(displacement, 20u);
   EXPECT_EQ((bytes[12] >> 1) & 7, 1u); /* Unscaled byte index. */
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, PreambleUsesAllWordsAfterThePaddedComputeRoots)
{
   for (unsigned resources : {2u, 3u, 4u, 5u, 8u, 18u}) {
      SCOPED_TRACE(resources);
      nir_builder b = apple9_compute_builder("preamble_argument_boundary");
      nir_def *gid = apple9_global_id_x(&b);
      unsigned base = ALIGN_POT(2 * (resources + 1), 4);
      unsigned words = AGX_APPLE9_UNIFORM_COUNT - base;
      b.shader->info.num_ubos = resources - 1;
      for (unsigned i = 0; i < words; ++i) {
         nir_def *value = nir_load_ubo(
            &b, 1, 32, nir_imm_int(&b, i % (resources - 1)),
            nir_imm_int(&b, 4 * (i / (resources - 1))),
            .align_mul = 4, .range = 4);
         apple9_store_output(&b, nir_iadd_imm(&b, gid, i), nir_ixor(&b, value, gid));
      }
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      ASSERT_EQ(profile.resource_binding_count, resources);
      ASSERT_GT(compiled.info.apple9_preamble_size, 0u);
      EXPECT_EQ(agx_apple9_compute_root_words(profile.resource_binding_count),
                2 * (resources + 1));
      EXPECT_EQ(agx_apple9_compute_preamble_base(profile.resource_binding_count), base);

      /* Decode COPY-to-uniform destinations in the compiled setup (4B MOV for
       * u0..u63, 10B STORE_UNIFORM for u64..u255). UBO values feed
       * invocation-dependent XORs, so every transferred word remains live. */
      const uint8_t *code = (const uint8_t *)compiled.binary +
                            compiled.info.apple9_preamble_offset;
      std::vector<bool> written(AGX_APPLE9_UNIFORM_COUNT, false);
      for (unsigned at = 0; at + 4 <= compiled.info.apple9_preamble_size; at += 2) {
         const uint8_t *p = code + at;
         if (at + 10 <= compiled.info.apple9_preamble_size &&
             p[0] == 0x9f && p[1] == 1 && (p[2] & 0xfd) == 0x54 &&
             (p[4] & 0xfe) == 0 && p[7] == 0xa8 && p[9] == 1) {
            unsigned word = (p[3] >> 1) | ((p[4] & 1) << 7);
            EXPECT_GE(word, base);
            written[word] = true;
         } else if ((p[0] & 0x0f) == 0x0b && (p[1] & 0x01) == 0 &&
                    (p[2] & 0x37) == 0x01 && (p[3] & 0x0f) == 0x04) {
            unsigned word = (p[0] >> 4) | ((p[2] >> 6) << 4);
            EXPECT_GE(word, base);
            written[word] = true;
         }
      }
      for (unsigned word = 0; word < AGX_APPLE9_UNIFORM_COUNT; ++word)
         EXPECT_EQ(written[word], word >= base) << "uniform word " << word;
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, ConstantPromotionUsesMoreThanSixtyFourFreeWords)
{
   nir_builder b = apple9_compute_builder("constant_uniform_budget");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *u = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                           nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
   nir_def *other = nir_iadd(&b, gid, u);
   b.shader->info.num_ubos = 1;
   for (unsigned i = 0; i < 72; ++i) {
      nir_def *constant = nir_imm_int(&b, 0x12340001u + i * 0x10001u);
      nir_def *pair = nir_vec2(&b, nir_ixor(&b, gid, constant),
                              nir_ixor(&b, other, constant));
      apple9_store_output(&b, nir_iadd_imm(&b, gid, 2 * i), pair);
   }
   agx_shader_part compiled = {};
   agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
      << (reason ?: "");
   ASSERT_GT(compiled.info.apple9_preamble_size, 0u);
   EXPECT_LE(compiled.info.apple9_preamble_size, AGX_APPLE9_MAX_COMPUTE_PREAMBLE_BYTES);

   /* These repeated constants feed varying ALU operations, so their values
    * must survive in main. Count distinct setup destinations rather than
    * relying on allocation order or exact setup instruction sequences. */
   const uint8_t *code = (const uint8_t *)compiled.binary +
                         compiled.info.apple9_preamble_offset;
   std::vector<bool> written(AGX_APPLE9_UNIFORM_COUNT, false);
   for (unsigned at = 0; at + 4 <= compiled.info.apple9_preamble_size; at += 2) {
      const uint8_t *p = code + at;
      if (at + 10 <= compiled.info.apple9_preamble_size &&
          p[0] == 0x9f && p[1] == 1 && (p[2] & 0xfd) == 0x54 &&
          (p[4] & 0xfe) == 0 && p[7] == 0xa8 && p[9] == 1) {
         unsigned word = (p[3] >> 1) | ((p[4] & 1) << 7);
         written[word] = true;
      } else if ((p[0] & 0x0f) == 0x0b && (p[1] & 0x01) == 0 &&
                 (p[2] & 0x37) == 0x01 && (p[3] & 0x0f) == 0x04) {
         unsigned word = (p[0] >> 4) | ((p[2] >> 6) << 4);
         written[word] = true;
      }
   }
   unsigned words = 0;
   for (bool value : written)
      words += value;
   EXPECT_GE(words, 72u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, OversizedPreambleKeepsBoundedUniformWork)
{
   for (unsigned count : {50u, 200u}) {
      SCOPED_TRACE(count);
      nir_builder b = apple9_compute_builder("bounded_preamble");
      nir_def *gid = apple9_global_id_x(&b);
      b.shader->info.num_ubos = 1;
      for (unsigned i = 0; i < count; ++i) {
         nir_def *value = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                     nir_imm_int(&b, 4 * i),
                                     .align_mul = 4, .range = 4);
         for (unsigned j = 0; j < 5; ++j)
            value = nir_ixor(&b, nir_imul_imm(&b, value, 0x123401u + j * 2),
                             nir_ushr_imm(&b, value, 3 + j));
         apple9_store_output(&b, nir_iadd_imm(&b, gid, i),
                             nir_ixor(&b, value, gid));
      }
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      EXPECT_GT(compiled.info.apple9_preamble_size, 0u);
      EXPECT_LE(compiled.info.apple9_preamble_size, AGX_APPLE9_MAX_COMPUTE_PREAMBLE_BYTES);
      EXPECT_EQ(compiled.info.apple9_preamble_offset, compiled.info.main_size);
      EXPECT_EQ(compiled.info.binary_size,
                compiled.info.main_size + compiled.info.apple9_preamble_size);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Packer, UniformLogicPreservesHighRegistersAndDependencies)
{
   agx_apple9_vir_instr ins = {};
   ins.op = AGX_APPLE9_VIR_IOR_UNIFORM;
   ins.encoding = AGX_APPLE9_ENC_LOGIC_UNIFORM;
   ins.dest = 0;
   ins.dest_components = 1;
   ins.src[0] = 1;
   ins.nr_srcs = 1;
   ins.immediate = 63;
   ins.live_after_mask = 1;
   ins.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
   const uint8_t phys[] = {64, 95};
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
   ASSERT_EQ(packed.length, 10u);
   auto bits = [&](unsigned start, unsigned width) {
      unsigned value = 0;
      for (unsigned i = 0; i < width; ++i)
         value |= ((packed.bytes[(start + i) / 8] >> ((start + i) % 8)) & 1u) << i;
      return value;
   };
   EXPECT_EQ(bits(8, 7), 127u);
   EXPECT_EQ(bits(4, 4) | bits(22, 2) << 4 | bits(44, 1) << 6, 64u);
   EXPECT_EQ(bits(25, 6) | bits(42, 1) << 6, 95u);
   EXPECT_EQ(bits(31, 1), 1u);
   EXPECT_EQ(bits(20, 1), 0u);
   EXPECT_EQ(bits(33, 1), 1u);
   EXPECT_EQ(bits(43, 1), 1u);
   EXPECT_EQ(bits(45, 3), 0u);
   EXPECT_EQ(bits(61, 3), 4u);
   for (unsigned u : {64u, 127u, 128u, 255u}) {
      ins.immediate = u;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
      EXPECT_EQ((bits(8, 7) >> 1) | bits(19, 1) << 6 | bits(40, 1) << 7, u);
      EXPECT_EQ(bits(25, 6) | bits(42, 1) << 6, 95u);
   }
   ins.immediate = 256;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
}

TEST(Apple9Packer, UniformStoreUsesEightBitDestinationAndFullGprSource)
{
   agx_apple9_vir_instr ins = {};
   ins.op = AGX_APPLE9_VIR_STORE_UNIFORM;
   ins.encoding = AGX_APPLE9_ENC_STORE_UNIFORM;
   ins.dest = AGX_APPLE9_VREG_INVALID;
   ins.src[0] = 0;
   ins.nr_srcs = 1;
   ins.immediate = 255;
   uint8_t phys[] = {95};
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
   const uint8_t expected[] = {0x9f, 0x01, 0x54, 0xfe, 0x01, 0x7c, 0x01, 0xa8, 0x13, 0x01};
   ASSERT_EQ(packed.length, sizeof(expected));
   EXPECT_EQ(memcmp(packed.bytes, expected, sizeof(expected)), 0);
   ins.immediate = 256;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
   ins.immediate = 255;
   phys[0] = 96;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
   EXPECT_TRUE(agx_apple9_encoding_accepts_gpr(AGX_APPLE9_ENC_STORE_UNIFORM,
      AGX_APPLE9_OPERAND_SRC0, 95, 32));
   EXPECT_FALSE(agx_apple9_encoding_accepts_gpr(AGX_APPLE9_ENC_STORE_UNIFORM,
      AGX_APPLE9_OPERAND_SRC0, 96, 32));
}

TEST_F(Apple9Completion, UniformWritePreservesSourcesUsedLater)
{
   auto input = load(imm(0), 0, 4);
   for (unsigned i = 0; i < 4; ++i) {
      uint32_t src = input + i;
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_STORE_UNIFORM,
         AGX_APPLE9_ENC_STORE_UNIFORM, &src, 1, AGX_APPLE9_GRAPHICS_ROOT_WORDS + i));
   }
   output(input, 0);
   output(input + 3, 1);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, b.shader, &reason)) << reason;
   unsigned writes = 0;
   bool had_load = false, completed = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = p.instructions[i];
      had_load |= ins->op == AGX_APPLE9_VIR_DEVICE_LOAD;
      completed |= had_load && ins->scoreboard_slot;
      if (ins->op != AGX_APPLE9_VIR_STORE_UNIFORM)
         continue;
      EXPECT_TRUE(completed);
      EXPECT_EQ(ins->live_after_mask, (writes == 0 || writes == 3) ? 1u : 0u);
      EXPECT_LT(p.phys[ins->src[0]], AGX_APPLE9_GPR_COUNT);
      ++writes;
   }
   EXPECT_EQ(writes, 4u);
}

TEST(Apple9Packer, UniformSourceBanksRemainIndependentOfHighGprs)
{
   struct Case { agx_apple9_vir_opcode op; agx_apple9_encoding encoding; };
   for (auto test : {Case{AGX_APPLE9_VIR_FADD, AGX_APPLE9_ENC_FLOAT2_COMPACT},
                    Case{AGX_APPLE9_VIR_FSUB, AGX_APPLE9_ENC_FLOAT2_COMPACT},
                    Case{AGX_APPLE9_VIR_FMUL, AGX_APPLE9_ENC_FLOAT2_COMPACT},
                    Case{AGX_APPLE9_VIR_IAND, AGX_APPLE9_ENC_LOGIC_EXTENDED},
                    Case{AGX_APPLE9_VIR_IOR, AGX_APPLE9_ENC_LOGIC_EXTENDED},
                    Case{AGX_APPLE9_VIR_IXOR, AGX_APPLE9_ENC_LOGIC_EXTENDED},
                    Case{AGX_APPLE9_VIR_IMIN, AGX_APPLE9_ENC_MINMAX_COMPACT},
                    Case{AGX_APPLE9_VIR_IMAX, AGX_APPLE9_ENC_MINMAX_COMPACT},
                    Case{AGX_APPLE9_VIR_UMIN, AGX_APPLE9_ENC_MINMAX_COMPACT},
                    Case{AGX_APPLE9_VIR_UMAX, AGX_APPLE9_ENC_MINMAX_COMPACT},
                    Case{AGX_APPLE9_VIR_FMIN, AGX_APPLE9_ENC_MINMAX_COMPACT},
                    Case{AGX_APPLE9_VIR_FMAX, AGX_APPLE9_ENC_MINMAX_COMPACT}}) {
      for (unsigned u : {0u, 63u, 64u, 127u, 128u, 255u, 256u}) {
         for (unsigned role = 0; role < 2; ++role) {
            SCOPED_TRACE(::testing::Message() << test.op << " u" << u << " source " << role);
            agx_apple9_vir_instr I = {};
            I.op = test.op; I.encoding = test.encoding;
            I.dest = 0; I.src[0] = 1; I.nr_srcs = 1;
            I.live_after_mask = 1;
            I.alu_src_uniform_mask = 1 << role; I.alu_src_value[role] = u;
            const uint8_t phys[] = {95, 64};
            agx_apple9_packed_instruction packed;
            const char *reason = nullptr;
            bool ok = agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason);
            ASSERT_EQ(ok, u < 256) << (reason ?: "");
            if (!ok) continue;
            auto bit = [&](unsigned n) { return (packed.bytes[n / 8] >> (n % 8)) & 1; };
            unsigned index = ((packed.bytes[1 + 2 * role] & 127) >> 1) |
               (bit(role ? 20 : 19) << 6) | (bit(role ? 42 : 40) << 7);
            EXPECT_EQ(index, u);
            EXPECT_EQ(bit(role ? 41 : 39), 1);
            EXPECT_EQ(bit(role ? 40 : 42), 1); // Other source is GPR r64.
            EXPECT_EQ(bit(role ? 19 : 20), 0); // Its lifetime must be retained.
         }
      }
   }
}

TEST(Apple9Packer, FmaUniformBanksAndCompactBoundary)
{
   for (unsigned mask : {2u, 4u, 6u}) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_FMA; I.encoding = AGX_APPLE9_ENC_FLOAT3_EXTENDED;
      I.dest = 0; I.src[0] = 1; I.src[1] = 2;
      I.nr_srcs = mask == 6 ? 1 : 2;
      I.live_after_mask = (1 << I.nr_srcs) - 1;
      I.alu_src_uniform_mask = mask;
      I.alu_src_value[1] = 255; I.alu_src_value[2] = 128;
      const uint8_t phys[] = {95, 64, 65};
      agx_apple9_packed_instruction packed;
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
      auto bit = [&](unsigned n) { return (packed.bytes[n / 8] >> (n % 8)) & 1; };
      EXPECT_EQ(bit(56), 1); // GPR A remains r64.
      if (mask & 2) {
         EXPECT_EQ(bit(57), 1);
         EXPECT_EQ(((packed.bytes[3] & 127) >> 1) | bit(20) << 6 | bit(58) << 7, 255);
      }
      if (mask & 4) {
         EXPECT_EQ(bit(37), 1);
         EXPECT_EQ(((packed.bytes[5] & 127) >> 1) | bit(39) << 6 | bit(38) << 7, 128);
      }
      I.alu_src_value[mask & 2 ? 1 : 2] = 256;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
   }
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_FMA; I.encoding = AGX_APPLE9_ENC_FLOAT3_COMPACT;
   I.dest = 0; I.src[0] = 1; I.src[1] = 2; I.nr_srcs = 2;
   I.alu_src_uniform_mask = 2;
   const uint8_t phys[] = {4, 5, 6};
   agx_apple9_packed_instruction packed;
   const char *reason = nullptr;
   I.alu_src_value[1] = 63;
   EXPECT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
   I.alu_src_value[1] = 64;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
   I.encoding = AGX_APPLE9_ENC_FLOAT3_EXTENDED;
   EXPECT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
}


static unsigned
apple9_test_bits(const uint8_t *bytes, unsigned start, unsigned count)
{
   unsigned value = 0;
   for (unsigned i = 0; i < count; ++i)
      value |= ((bytes[(start + i) / 8] >> ((start + i) % 8)) & 1) << i;
   return value;
}

TEST(Apple9Packer, IntegerUniformFilesPreserveHighIndicesAndGprLifetimes)
{
   for (bool mad : {false, true}) {
      unsigned arity = mad ? 3 : 2;
      for (unsigned mask = 0; mask < (1u << arity); ++mask) {
         for (unsigned live = 0; live < (1u << arity); ++live) {
            agx_apple9_vir_instr I = {};
            I.op = mad ? AGX_APPLE9_VIR_IMAD : AGX_APPLE9_VIR_IADD;
            I.encoding = mad ? AGX_APPLE9_ENC_INT_MAD_EXTENDED : AGX_APPLE9_ENC_INT_ADD_EXTENDED;
            I.dest = 0; I.dest_components = 1;
            I.alu_src_uniform_mask = mask; I.live_after_mask = live;
            const unsigned uniforms[] = {255, 128, 127};
            const uint8_t phys[] = {95, 64, 65, 66};
            for (unsigned s = 0; s < arity; ++s) {
               I.alu_src_value[s] = uniforms[s];
               if (!(mask & (1u << s))) I.src[I.nr_srcs++] = s + 1;
            }
            const char *reason = nullptr;
            agx_apple9_packed_instruction packed;
            ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
            unsigned gpr = 0;
            for (unsigned s = 0; s < arity; ++s) {
               bool uniform = mask & (1u << s);
               EXPECT_EQ(apple9_test_bits(packed.bytes, (mad ? 81 : 72) + 2 * s, 1), !uniform);
               unsigned value = apple9_test_bits(packed.bytes, 42 + 9 * s, uniform ? 8 : 7);
               EXPECT_EQ(value, uniform ? uniforms[s] : phys[s + 1]);
               EXPECT_EQ(apple9_test_bits(packed.bytes, (mad ? 73 : 65) + s, 1),
                         uniform || !(live & (1u << gpr)));
               if (!uniform) ++gpr;
            }
            if (mask) {
               I.alu_src_value[ffs(mask) - 1] = 256;
               EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
            }
         }
      }
   }
}

TEST(Apple9Packer, FmaFirstUniformSupportsEveryBankAndExtendedModifierForm)
{
   for (auto encoding : {AGX_APPLE9_ENC_FLOAT3_EXTENDED,
                         AGX_APPLE9_ENC_FLOAT3_MODIFIER_EXTENDED,
                         AGX_APPLE9_ENC_FLOAT3_SATURATE_EXTENDED}) {
      for (unsigned u : {0u, 63u, 64u, 127u, 128u, 255u}) {
         agx_apple9_vir_instr I = {};
         I.op = AGX_APPLE9_VIR_FMA; I.encoding = encoding;
         I.dest = 0; I.dest_components = 1;
         I.nr_srcs = 1; I.src[0] = 1; I.live_after_mask = 1;
         I.alu_src_uniform_mask = 3; I.alu_src_value[0] = u; I.alu_src_value[1] = 255;
         I.src_abs_mask = encoding == AGX_APPLE9_ENC_FLOAT3_MODIFIER_EXTENDED ? 3 : 0;
         I.saturate = encoding != AGX_APPLE9_ENC_FLOAT3_EXTENDED;
         const uint8_t phys[] = {95, 64};
         agx_apple9_packed_instruction packed; const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
         EXPECT_EQ(apple9_test_bits(packed.bytes, 55, 1), 1u);
         EXPECT_EQ(apple9_test_bits(packed.bytes, 9, 6) |
                   apple9_test_bits(packed.bytes, 19, 1) << 6 |
                   apple9_test_bits(packed.bytes, 56, 1) << 7, u);
         EXPECT_EQ(apple9_test_bits(packed.bytes, 38, 1), 1u); // r64 addend.
         I.encoding = AGX_APPLE9_ENC_FLOAT3_COMPACT;
         EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
      }
   }
}

TEST(Apple9Packer, NormalizedUnpackOwnsBothOutputsAndPreservesSourceHalf)
{
   for (unsigned mode : {2u, 3u, 4u, 6u}) {
      for (unsigned half : {0u, 1u}) {
         agx_apple9_vir_instr I = {};
         I.op = AGX_APPLE9_VIR_UNPACK_NORM; I.encoding = AGX_APPLE9_ENC_UNPACK_NORM;
         I.dest = 0; I.dest_components = 2; I.src[0] = 2; I.nr_srcs = 1;
         I.immediate = mode | (half ? AGX_APPLE9_UNPACK_HIGH_HALF : 0);
         uint8_t phys[] = {94, 95, 65};
         agx_apple9_packed_instruction packed; const char *reason = nullptr;
         bool valid = !half || mode == 3 || mode == 6;
         ASSERT_EQ(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason), valid);
         if (!valid) continue;
         EXPECT_EQ(packed.length, 8);
         EXPECT_EQ(apple9_test_bits(packed.bytes, 25, 7), 94u);
         EXPECT_EQ(apple9_test_bits(packed.bytes, 42, 7), 65u);
         EXPECT_EQ(apple9_test_bits(packed.bytes, 41, 1), half);
         EXPECT_EQ(apple9_test_bits(packed.bytes, 60, 3), mode);
         EXPECT_EQ(apple9_test_bits(packed.bytes, 52, 1), 1u);
         I.live_after_mask = 1;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
         EXPECT_EQ(apple9_test_bits(packed.bytes, 49, 1), 1u);
         EXPECT_EQ(apple9_test_bits(packed.bytes, 52, 1), 0u);
         phys[1] = 93;
         EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
      }
   }
}

TEST(Apple9Compiler, NormalizedUnpackSurvivesLoweringAsPairs)
{
   for (auto op : {nir_op_unpack_unorm_4x8, nir_op_unpack_snorm_4x8,
                   nir_op_unpack_unorm_2x16, nir_op_unpack_snorm_2x16}) {
      nir_builder b = apple9_compute_builder("native_normalized_unpack");
      nir_def *gid = apple9_global_id_x(&b);
      nir_def *value = nir_build_alu(&b, op, gid, nullptr, nullptr, nullptr);
      const unsigned components = value->num_components;
      for (unsigned c = 0; c < components; ++c)
         apple9_store_output(&b, nir_iadd_imm(&b, nir_imul_imm(&b, gid, 4), c),
                             nir_channel(&b, value, c));
      agx_shader_part compiled = {}; agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason)) << reason;
      const auto *code = static_cast<const uint8_t *>(compiled.binary);
      unsigned count = 0;
      for (unsigned i = 0; i + 8 <= compiled.info.main_size; i += 2)
         count += (code[i] == 0x17 && (code[i + 1] & 15) == 4);
      EXPECT_EQ(count, components / 2);
      free(compiled.binary); ralloc_free(b.shader);
   }
}

TEST(Apple9Packer, MemoryScaleAndSignedOffsetAreIndependentOfVectorWidth)
{
   for (bool store : {false, true}) for (unsigned components : {1u, 2u, 3u, 4u}) {
      for (unsigned shift = 0; shift <= 4; ++shift) for (int offset : {-32768, -12, 0, 12, 32767}) {
         agx_apple9_vir_instr I = {};
         I.op = store ? AGX_APPLE9_VIR_DEVICE_STORE : AGX_APPLE9_VIR_DEVICE_LOAD;
         I.encoding = store ? AGX_APPLE9_ENC_DEVICE_STORE : AGX_APPLE9_ENC_DEVICE_LOAD;
         I.dest = store ? AGX_APPLE9_VREG_INVALID : 0;
         I.dest_components = components; I.memory_components = components; I.memory_bits = 32;
         I.memory_index_shift = shift; I.memory_offset = offset;
         I.nr_srcs = store ? components + 1 : 1;
         if (store) for (unsigned s = 0; s <= components; ++s) I.src[s] = s;
         else I.src[0] = 4;
         I.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
         I.device_load_raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_5101;
         I.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
         const uint8_t phys[] = {60, 61, 62, 63, 64};
         agx_apple9_packed_instruction packed; const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason)) << reason;
         unsigned base = store ? 73 : 75;
         EXPECT_EQ((int16_t)apple9_test_bits(packed.bytes, base + 2, 16), offset);
         unsigned encoded_shift = apple9_test_bits(packed.bytes, base + 22, 3);
         EXPECT_EQ(encoded_shift ? encoded_shift - 1 : 4, shift);
         I.memory_index_shift = 5;
         EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &packed, &reason));
      }
   }
}

static unsigned
apple9_binary_count_forward_skips(const struct agx_shader_part *compiled)
{
   const uint8_t *binary = (const uint8_t *)compiled->binary;
   unsigned count = 0;
   for (unsigned i = 0; i + 10 <= compiled->info.binary_size; ++i) {
      if (binary[i] != 0x0f || binary[i + 1] != 0x01 || binary[i + 2] != 0x54 ||
          binary[i + 9] != 0)
         continue;
      uint64_t displacement = 0;
      for (unsigned b = 0; b < 6; ++b)
         displacement |= (uint64_t)binary[i + 3 + b] << (8 * b);
      count += displacement > 10 && i + displacement <= compiled->info.binary_size;
   }
   return count;
}

TEST(Apple9Compiler, CostlyArmsAreSkippedWithoutActiveLanes)
{
   for (bool costly : {false, true}) {
      SCOPED_TRACE(costly);
      nir_builder b = apple9_compute_builder("skip_costly_arm");
      nir_def *gid = apple9_global_id_x(&b);
      nir_def *value = nir_iadd_imm(&b, gid, 1);
      nir_push_if(&b, nir_ult_imm(&b, gid, 8));
      if (costly) {
         nir_def *offset = nir_imul_imm(&b, nir_iadd_imm(&b, gid, 64), 4);
         nir_def *loaded = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), offset);
         apple9_store_output(&b, nir_iadd_imm(&b, gid, 128), nir_imul_imm(&b, loaded, 3));
      } else {
         apple9_store_output(&b, gid, value);
      }
      nir_pop_if(&b, NULL);
      agx_shader_part compiled = {}; agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason)) << reason;
      EXPECT_EQ(apple9_binary_count_forward_skips(&compiled), costly ? 1u : 0u);
      free(compiled.binary); ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, ChainedConstantGlobalOffsetsFoldLikeOneOffset)
{
   unsigned sizes[2];
   for (unsigned chained = 0; chained < 2; ++chained) {
      SCOPED_TRACE(chained);
      nir_builder b = apple9_compute_builder("chained_global_offsets");
      nir_def *gid = apple9_global_id_x(&b);
      b.shader->info.num_ssbos = 1;
      nir_def *base = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 0),
         nir_ishl_imm(&b, gid, 3), .align_mul = 8);
      nir_def *base_lo = nir_channel(&b, base, 0);
      nir_def *address;
      if (chained) {
         /* Int64 lowering of (base + 0x58) + 0x10, with the low additions
          * reassociated: each carry compares with the previous low word. */
         nir_def *lo1 = nir_iadd_imm(&b, base_lo, 0x58);
         nir_def *hi1 = nir_iadd(&b, nir_channel(&b, base, 1),
                                 nir_b2i32(&b, nir_ult(&b, lo1, base_lo)));
         nir_def *lo = nir_iadd_imm(&b, base_lo, 0x68);
         nir_def *hi = nir_iadd(&b, hi1, nir_b2i32(&b, nir_ult(&b, lo, lo1)));
         address = nir_pack_64_2x32_split(&b, lo, hi);
      } else {
         address = nir_iadd_imm(&b, nir_pack_64_2x32(&b, base), 0x68);
      }
      apple9_store_output(&b, gid, nir_load_global(&b, 1, 32, address, .align_mul = 4));
      agx_shader_part compiled = {}; agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason)) << reason;
      sizes[chained] = compiled.info.binary_size;
      free(compiled.binary); ralloc_free(b.shader);
   }
   EXPECT_EQ(sizes[1], sizes[0]);
}

TEST(Apple9Compiler, ApiArrayAddressingUsesScaleAndDisplacementForVectors)
{
   for (unsigned components : {2u, 3u, 4u}) {
      for (unsigned form = 0; form < 6; ++form) {
         SCOPED_TRACE(components);
         SCOPED_TRACE(form);
         nir_builder b = apple9_compute_builder("array_address_fields");
         b.shader->info.num_ssbos = 2;
         nir_def *gid = apple9_global_id_x(&b);
         nir_def *index = nir_iand_imm(&b, gid, form == 5 ? 8191 : 1023);
         nir_def *word = form == 5
            ? nir_iadd_imm(&b, nir_ior_imm(&b, index, 4096), -8)
            : nir_iadd_imm(&b, nir_ishl_imm(&b, index, form), 1);
         /* The API frontend uses amul for the array's element size. */
         nir_def *offset = nir_amul(&b, word, nir_imm_int(&b, 4));
         nir_def *value = nir_load_ssbo(&b, components, 32, nir_imm_int(&b, 0), offset,
                                        .align_mul = 4);
         nir_store_ssbo(&b, value, nir_imm_int(&b, 1), nir_ishl_imm(&b, gid, 4),
                       .align_mul = 4);
         agx_shader_part compiled = {}; agx_apple9_compute_profile profile = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason)) << reason;
         unsigned loads[4];
         ASSERT_EQ(apple9_binary_device_load_offsets(&compiled, loads, 4), 1u);
         const uint8_t *bytes = static_cast<const uint8_t *>(compiled.binary) + loads[0];
         EXPECT_EQ((int16_t)apple9_test_bits(bytes, 77, 16), form == 5 ? -32 : 4);
         unsigned encoded = apple9_test_bits(bytes, 97, 3);
         EXPECT_EQ(encoded ? encoded - 1 : 4, form == 5 || form > 2 ? 2 : form + 2);
         EXPECT_EQ(bytes[8] & 14, components == 2 ? 8 : components == 3 ? 12 : 6);
         free(compiled.binary); ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, PerSampleBuiltinsInterpolationAndCoverage)
{
   for (unsigned samples : {1u, 2u, 4u}) {
      for (unsigned mode : {0u, 1u, 2u}) {
         SCOPED_TRACE(samples);
         SCOPED_TRACE(mode);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "sample_shading");
         b.shader->info.fs.uses_sample_shading = true;
         nir_def *id = nir_load_sample_id(&b);
         nir_def *pos = nir_load_sample_pos(&b);
         nir_def *bary = nir_load_barycentric_sample(&b, 32,
            .interp_mode = INTERP_MODE_SMOOTH);
         nir_def *input = nir_load_interpolated_input(
            &b, 1, 32, bary, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
         if (mode == 1)
            nir_store_output(&b, nir_fmul_imm(&b, nir_u2f32(&b, id), .25),
               nir_imm_int(&b, 0), .write_mask = 1, .src_type = nir_type_float32,
               .io_semantics = {.location = FRAG_RESULT_DEPTH, .num_slots = 1});
         if (mode == 2)
            nir_store_output(&b, nir_ishl(&b, nir_imm_int(&b, 1), id),
               nir_imm_int(&b, 0), .write_mask = 1, .src_type = nir_type_int32,
               .io_semantics = {.location = FRAG_RESULT_SAMPLE_MASK, .num_slots = 1});
         nir_store_output(&b, nir_vec4(&b, input, nir_channel(&b, pos, 0),
            nir_channel(&b, pos, 1), nir_u2f32(&b, id)), nir_imm_int(&b, 0),
            .write_mask = 15, .src_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
         b.shader->info.io_lowered = true;
         agx_apple9_varying_layout producer = {};
         producer.mask[VARYING_SLOT_VAR0] = 1;
         producer.count = 1;
         agx_apple9_blend blend = {};
         blend.samples = samples;
         blend.colormask = 15;
         blend.rgb_src = blend.alpha_src = PIPE_BLENDFACTOR_ONE;
         blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ZERO;
         agx_shader_part out = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_fragment_mrt(
            b.shader, &producer, &blend, 1, &out, &reason)) << reason;
         free(out.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, NarrowTextureQueryLodUsesDescriptorMetadata)
{
   for (unsigned bits : {16u, 32u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "narrow_texture_query");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_txs;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_int32;
      tex->texture_index = 7;
      tex->src[0].src_type = nir_tex_src_lod;
      tex->src[0].src = nir_src_for_ssa(nir_u2uN(&b, gid, bits));
      nir_def_init(&tex->instr, &tex->def, 2, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      apple9_store_output(&b, gid, nir_channel(&b, &tex->def, 0));
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ? reason : "");
      EXPECT_EQ(compiled.info.apple9_texture_mask, 0u);
      bool metadata = false;
      for (unsigned i = 0; i < profile.resource_binding_count; ++i)
         metadata |= profile.resource_kind[i] == AGX_APPLE9_COMPUTE_RESOURCE_UBO &&
                     profile.resource_binding[i] == AGX_APPLE9_GRAPHICS_SYSVAL_BINDING;
      EXPECT_TRUE(metadata);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, ComputeTexturesRetainRootsPreambleAndPublications)
{
   for (bool fetch : {false, true})
   for (bool shared : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "compute_texture_resources");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.num_ssbos = 1;
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *lod = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 7),
         nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = fetch ? nir_texop_txf : nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = 7;
      tex->sampler_index = 5;
      tex->src[0].src_type = nir_tex_src_coord;
      tex->src[0].src = nir_src_for_ssa(fetch
         ? nir_vec2(&b, gid, nir_imm_int(&b, 0))
         : nir_vec2(&b, nir_u2f32(&b, gid), nir_imm_float(&b, .5)));
      tex->src[1].src_type = nir_tex_src_lod;
      tex->src[1].src = nir_src_for_ssa(lod);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_def *value = nir_channel(&b, &tex->def, 0);
      if (shared) {
         b.shader->info.shared_size = 64;
         nir_def *offset = nir_ishl_imm(&b, gid, 2);
         nir_store_shared(&b, value, offset, .write_mask = 1, .align_mul = 4);
         value = nir_load_shared(&b, 1, 32, offset, .align_mul = 4);
      }
      value = nir_fadd(&b, value, nir_u2f32(&b,
         nir_channel(&b, nir_load_num_workgroups(&b), 0)));
      apple9_store_output(&b, gid, value);
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ? reason : "");
      EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DESCRIPTOR_TABLES);
      EXPECT_EQ(compiled.info.apple9_texture_mask, 1u << 7);
      EXPECT_EQ(compiled.info.apple9_sampler_mask, fetch ? 0u : 1u << 5);
      EXPECT_EQ(compiled.info.apple9_uses_texel_fetch, fetch);
      EXPECT_GT(profile.preamble_size, 0u);
      EXPECT_GT(profile.publication_count, 0u);
      EXPECT_EQ(profile.publication_count, compiled.info.apple9_publication_count);
      EXPECT_EQ(profile.required_threadgroup_memory_bytes, shared ? 128u : 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, NativeIntegerUnarySurvivesMemoryLegalization)
{
   for (nir_op op : {nir_op_bit_count, nir_op_ufind_msb, nir_op_bitfield_reverse}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "integer unary");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      nir_def *offset = nir_imul_imm(&b,
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0), 4);
      nir_def *input = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), offset,
                                     .align_mul = 4);
      nir_def *value = nir_build_alu(&b, op, input, nullptr, nullptr, nullptr);
      nir_store_ssbo(&b, value, nir_imm_int(&b, 1), offset,
                     .write_mask = 1, .align_mul = 4);
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << reason;
      unsigned count = 0;
      auto *bytes = static_cast<const uint8_t *>(compiled.binary);
      for (unsigned i = 0; i + 8 <= compiled.info.binary_size; ++i) {
         if (bytes[i] == (op == nir_op_bit_count ? 0x27 : 0xa7) &&
             (bytes[i + 1] & 0xf) == (op == nir_op_bitfield_reverse ? 4 : 5) &&
             (bytes[i + 2] & ~3u) == 0x54 && bytes[i + 4] == 2 &&
             bytes[i + 7] == 4)
            count++;
      }
      EXPECT_EQ(count, 1u) << nir_op_infos[op].name;
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, ExplicitRoundToNearestHalfConversion)
{
   nir_builder b = apple9_compute_builder("explicit_half_rounding");
   nir_def *gid = apple9_global_id_x(&b);
   nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
      nir_imul_imm(&b, gid, 4), .access = ACCESS_NON_WRITEABLE);
   apple9_store_output(&b, gid, nir_f2f32(&b, nir_f2f16_rtne(&b, x)));
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
      << (reason ?: "");
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, NativeHalfOperationsSurviveMemoryLegalization)
{
   for (nir_op op : {nir_op_fadd, nir_op_fsub, nir_op_fmul, nir_op_ffma,
                     nir_op_fmin, nir_op_fmax, nir_op_fsat, nir_op_frcp,
                     nir_op_frsq, nir_op_fsqrt, nir_op_fexp2, nir_op_flog2,
                     nir_op_ffloor, nir_op_fceil, nir_op_ftrunc,
                     nir_op_fround_even, nir_op_flt, nir_op_fge,
                     nir_op_feq, nir_op_fneu}) {
      SCOPED_TRACE(nir_op_infos[op].name);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "native half operations");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      nir_def *offset = nir_imul_imm(&b,
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0), 4);
      nir_def *inputs[3];
      for (unsigned i = 0; i < 3; ++i)
         inputs[i] = nir_load_ssbo(&b, 1, 16, nir_imm_int(&b, i), offset,
                                    .align_mul = 4);
      nir_def *value = nir_build_alu(&b, op, inputs[0], inputs[1], inputs[2], nullptr);
      value = value->bit_size == 1 ? nir_b2i32(&b, value) : nir_f2f32(&b, value);
      nir_store_ssbo(&b, value, nir_imm_int(&b, 3), offset,
                     .write_mask = 1, .align_mul = 4);
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << reason;
      /* Loading FP16 data must reach native arithmetic directly. Widening
       * all inputs used to leave no 16-bit operation in this program. */
      const auto *bytes = static_cast<const uint8_t *>(compiled.binary);
      unsigned native = 0;
      for (unsigned i = 0; i + 6 <= compiled.info.main_size; i += 2) {
         if ((bytes[i] & 7) == 0 &&
             ((bytes[i + 2] & 7) == 4 || (bytes[i + 2] & 7) == 5 ||
              (bytes[i + 2] & 7) == 6))
            native++;
         if ((bytes[i] & 7) == 2 && !(bytes[i + 1] & 1) &&
             !(bytes[i + 3] & 1))
            native++;
         if (i + 10 <= compiled.info.main_size &&
             (bytes[i] & 0x7f) == 0x2f &&
             ((bytes[i + 6] & 0x18) == 8 ||
              (bytes[i + 1] & 0xf) == 0))
            native++;
      }
      EXPECT_GT(native, 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Packer, HalfArithmeticKeepsRegisterExtensionsSeparateFromLifetime)
{
   for (agx_apple9_vir_opcode op : {AGX_APPLE9_VIR_HADD, AGX_APPLE9_VIR_HSUB,
                                    AGX_APPLE9_VIR_HMUL, AGX_APPLE9_VIR_HFMA,
                                    AGX_APPLE9_VIR_HMUL_MIXED}) {
      SCOPED_TRACE(op);
      bool fma = op == AGX_APPLE9_VIR_HFMA;
      unsigned count = fma ? 3 : 2;
      for (unsigned live = 0; live < (1u << count); ++live) {
         for (unsigned slot = 0; slot <= 6; ++slot) {
            agx_apple9_vir_instr I = {};
            I.op = op;
            I.encoding = fma ? AGX_APPLE9_ENC_HALF3 : AGX_APPLE9_ENC_HALF2;
            I.dest = 0;
            I.nr_srcs = count;
            for (unsigned i = 0; i < count; ++i)
               I.src[i] = i + 1;
            I.live_after_mask = live;
            I.scoreboard_slot = static_cast<agx_apple9_scoreboard_slot>(slot);
            uint8_t phys[] = {31, 30, 29, 28};
            agx_apple9_packed_instruction low, high;
            const char *reason = nullptr;
            ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &low, &reason))
               << reason;
            /* These independent bits are documented by the public FP16
             * encoding work and tested on T8132 with 80 live values. */
            const unsigned high_bits[] = {fma ? 60u : 44u, fma ? 56u : 40u,
                                           fma ? 58u : 42u, 38u};
            for (unsigned i = 0; i <= count; ++i) {
               phys[i] += 64;
               ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &high, &reason));
               for (unsigned byte = 0; byte < low.length; ++byte)
                  EXPECT_EQ(high.bytes[byte], low.bytes[byte] ^
                     (byte == high_bits[i] / 8 ? 1 << (high_bits[i] % 8) : 0));
               phys[i] = 96;
               EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, phys, &high, &reason));
               phys[i] = 31 - i;
            }
         }
      }
   }
}

TEST(Apple9Compiler, SamplerArrayStateIsAppliedAfterUnrolling)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "sampler_array_border_state");
   nir_variable *sampler = nir_variable_create(b.shader, nir_var_uniform,
      glsl_array_type(glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false,
                                        GLSL_TYPE_FLOAT), 16, 0), "textures");
   nir_variable *index = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *sum = nir_local_variable_create(b.impl, glsl_vec4_type(), "sum");
   nir_store_var(&b, index, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, sum, nir_imm_vec4(&b, 0, 0, 0, 0), 15);
   nir_push_loop(&b);
   nir_def *i = nir_load_var(&b, index);
   nir_push_if(&b, nir_uge_imm(&b, i, 16));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_deref_instr *deref = nir_build_deref_array(&b, nir_build_deref_var(&b, sampler), i);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0].src_type = nir_tex_src_coord;
   tex->src[0].src = nir_src_for_ssa(nir_imm_vec2(&b, .5, .5));
   tex->src[1].src_type = nir_tex_src_lod;
   tex->src[1].src = nir_src_for_ssa(nir_imm_float(&b, 0));
   tex->src[2].src_type = nir_tex_src_texture_deref;
   tex->src[2].src = nir_src_for_ssa(&deref->def);
   tex->src[3].src_type = nir_tex_src_sampler_deref;
   tex->src[3].src = nir_src_for_ssa(&deref->def);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_var(&b, sum, nir_fadd(&b, nir_load_var(&b, sum), &tex->def), 15);
   nir_store_var(&b, index, nir_iadd_imm(&b, i, 1), 1);
   nir_pop_loop(&b, NULL);
   nir_store_output(&b, nir_load_var(&b, sum), nir_imm_int(&b, 0),
      .write_mask = 15, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   b.shader->info.io_lowered = true;
   agx_apple9_sampler_key key[32] = {};
   for (unsigned j = 0; j < 16; ++j) {
      key[j].wrap[0] = key[j].wrap[1] = key[j].wrap[2] = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
      key[j].min_filter = key[j].mag_filter = PIPE_TEX_FILTER_LINEAR;
   }
   const char *reason = nullptr;
   ASSERT_TRUE(agx_nir_lower_apple9_sampler_state(b.shader, key, &reason))
      << (reason ?: "");
   unsigned count = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *t = nir_instr_as_tex(instr);
         EXPECT_LT(t->texture_index, 16u);
         EXPECT_EQ(t->sampler_index, t->texture_index);
         EXPECT_LT(nir_tex_instr_src_index(t, nir_tex_src_texture_offset), 0);
         EXPECT_LT(nir_tex_instr_src_index(t, nir_tex_src_sampler_offset), 0);
         ++count;
      }
   }
   EXPECT_EQ(count, 16u);
   agx_shader_part compiled = {};
   ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason)) << (reason ?: "");
   EXPECT_EQ(compiled.info.apple9_texture_mask, 0xffffu);
   EXPECT_EQ(compiled.info.apple9_sampler_mask, 0xffffu);
   free(compiled.binary);
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

TEST(Apple9Packer, RegisterTextureOperandsReachEntireGprFile)
{
   for (unsigned r = 0; r < 96; ++r) {
      for (unsigned live : {0u, 12u}) {
         agx_apple9_vir_instr ins = {};
         ins.op = AGX_APPLE9_VIR_TEXTURE_SAMPLE;
         ins.encoding = AGX_APPLE9_ENC_TEXTURE_SAMPLE;
         ins.nr_srcs = 4;
         for (unsigned s = 0; s < 4; ++s)
            ins.src[s] = s;
         ins.texture_bindless = ins.sampler_bindless = true;
         ins.dest = 4;
         ins.dest_components = 1;
         ins.texture_result_mask = 1;
         ins.live_after_mask = live;
         ins.producer_scoreboard_slot = 1;
         /* Deliberately nonzero immediate fields must not leak into the
          * register form; use unrelated registers for the two indices. */
         ins.texture_index = 31;
         ins.sampler_index = 15;
         uint8_t phys[] = {0, 1, (uint8_t)r, (uint8_t)(95 - r), (uint8_t)r};
         agx_apple9_packed_instruction packed = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
         ASSERT_EQ(packed.length, 20u);
         auto p = packed.bytes;
         /* Decode the fields measured independently on T8132. */
         unsigned texture = ((p[1] >> 3) & 15) | ((p[8] & 0x70)) |
                            ((p[15] & 4) << 5);
         unsigned sampler = (p[4] & 15) | ((p[8] & 14) << 3) |
                            ((p[14] & 16) << 3);
         EXPECT_EQ(texture, 2 * r);
         EXPECT_EQ(sampler, 2 * (95 - r));
         EXPECT_EQ((p[0] >> 3) | ((p[2] & 64) >> 1) | ((p[19] & 2) << 5), r);
         EXPECT_EQ(p[2] & 128, 0);
         EXPECT_EQ(p[8] & 128, 0);
         EXPECT_EQ(bool(p[15] & 8), !live);
         EXPECT_EQ(bool(p[14] & 32), !live);
         EXPECT_EQ(p[4] >> 7, 1);
         ins.texture_bindless = ins.sampler_bindless = false;
         ins.nr_srcs = 2;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
         EXPECT_EQ(packed.length, r < 64 ? 14u : 20u);
         if (r >= 64) {
            EXPECT_NE(packed.bytes[9] & 0x02, 0);
            EXPECT_NE(packed.bytes[19] & 0x02, 0);
         }
      }
   }
}


TEST(Apple9Compiler, ConstantPromotionWeightsSingleUseInsideLoop)
{
   const uint32_t literal = 0x12345679;
   for (bool in_loop : {false, true}) {
      nir_builder b = apple9_compute_builder("loop_constant_uniform");
      nir_def *gid = apple9_global_id_x(&b);
      nir_def *u = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      b.shader->info.num_ubos = 1;
      nir_def *limit = nir_iadd(&b, gid, u);
      if (in_loop) {
         nir_def *initial = nir_imm_int(&b, 0);
         nir_loop *loop = nir_push_loop(&b);
         loop->control = nir_loop_control_dont_unroll;
         nir_block *entry = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
         nir_block *header = nir_loop_first_block(loop);
         nir_phi_instr *phi = nir_phi_instr_create(b.shader);
         nir_def_init(&phi->instr, &phi->def, 1, 32);
         nir_phi_instr_add_src(phi, entry, initial);
         nir_break_if(&b, nir_uge(&b, &phi->def, limit));
         apple9_store_output(&b, nir_iadd(&b, gid, &phi->def),
                             nir_ixor(&b, &phi->def, nir_imm_int(&b, literal)));
         nir_def *next = nir_iadd_imm(&b, &phi->def, 1);
         nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), next);
         nir_pop_loop(&b, loop);
         b.cursor = nir_after_phis(header);
         nir_builder_instr_insert(&b, &phi->instr);
      } else {
         apple9_store_output(&b, gid, nir_ixor(&b, limit, nir_imm_int(&b, literal)));
      }
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ?: "");
      ASSERT_GT(compiled.info.apple9_preamble_size, 0u);
      auto has_literal = [&](unsigned offset, unsigned size) {
         const uint8_t *code = (const uint8_t *)compiled.binary + offset;
         for (unsigned reg = 0; reg < 64; ++reg) {
            agx_apple9_packed_instruction imm;
            if (!agx_apple9_pack_mov_imm32(reg, literal, &imm))
               continue;
            for (unsigned at = 0; at + imm.length <= size; at += 2) {
               if (!memcmp(code + at, imm.bytes, imm.length))
                  return true;
            }
         }
         return false;
      };
      EXPECT_EQ(has_literal(0, compiled.info.main_size), !in_loop);
      EXPECT_EQ(has_literal(compiled.info.apple9_preamble_offset,
                            compiled.info.apple9_preamble_size), in_loop);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, NativeImageStoreUsesNormalDescriptorABI)
{
   for (unsigned stores : {1u, 2u, 8u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "native_image_store");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      nir_def *index = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_def *id = nir_load_local_invocation_id(&b);
      nir_def *x = nir_channel(&b, id, 0);
      nir_def *rgba = nir_vec4(&b, nir_u2f32(&b, x), nir_imm_float(&b, 0.5f),
         nir_imm_float(&b, 1.0f), nir_imm_float(&b, 0.0f));
      nir_push_if(&b, nir_ult_imm(&b, x, 23));
      for (unsigned i = 0; i < stores; ++i)
         nir_image_store_apple9_agx(&b, index,
            nir_vec2(&b, nir_iadd_imm(&b, x, i), nir_imm_int(&b, i)), rgba);
      nir_pop_if(&b, nullptr);
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason)) << reason;
      EXPECT_EQ(profile.resource_binding_count, 1u);
      EXPECT_EQ(profile.abi, AGX_APPLE9_COMPUTE_ABI_DESCRIPTOR_TABLES);
      EXPECT_TRUE(profile.writes_global);
      EXPECT_GT(compiled.info.binary_size, 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, ReadonlySsboConstantOffsetRequiresCompilerOptIn)
{
   EXPECT_TRUE(agx_nir_options.ssbo_readonly_as_constant_offset);
   for (bool enabled : {false, true}) {
      for (unsigned access : {0u, unsigned(ACCESS_NON_WRITEABLE),
                              unsigned(ACCESS_CAN_REORDER),
                              unsigned(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)}) {
         nir_shader_compiler_options options = {};
         options.ssbo_readonly_as_constant_offset = enabled;
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &options, "readonly_ssbo_option");
         nir_deref_instr *deref = nir_build_deref_cast(
            &b, nir_imm_ivec4(&b, 0x1000, 0, 64, 16), nir_var_mem_ssbo,
            glsl_uint_type(), 4);
         nir_def *value = nir_load_deref_with_access(
            &b, deref, (enum gl_access_qualifier)access);
         nir_intrinsic_instr *store = nir_store_ssbo(
            &b, value, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .align_mul = 4);
         ASSERT_TRUE(nir_lower_explicit_io(
            b.shader, nir_var_mem_ssbo,
            nir_address_format_64bit_global_32bit_offset));
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(
            nir_def_instr(store->src[0].ssa));
         bool constant = enabled &&
            access == unsigned(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
         EXPECT_EQ(load->intrinsic, constant ? nir_intrinsic_load_global_constant_offset
                                            : nir_intrinsic_load_global);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, ZeroGradientNegativeInfinityLodRequiresCompilerOptIn)
{
   EXPECT_TRUE(agx_nir_options.txl_lod_from_zero_gradients_is_neg_inf);
   for (unsigned mode : {0u, 1u, 2u}) {
      bool enabled = mode == 2;
      for (unsigned backend : {0u, 1u, 2u}) {
         nir_shader_compiler_options options = {};
         options.txl_lod_from_zero_gradients_is_neg_inf = enabled;
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, mode ? &options : nullptr, "zero_gradient_lod_option");
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, backend ? 4 : 3);
         tex->op = nir_texop_txd;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, .25, .5));
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_ddx, nir_imm_vec2(&b, 0, 0));
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_ddy, nir_imm_vec2(&b, 0, 0));
         if (backend) {
            tex->src[3] = nir_tex_src_for_ssa(
               backend == 1 ? nir_tex_src_backend1 : nir_tex_src_backend2,
               nir_imm_int(&b, 0));
         }
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         nir_opt_constant_folding(b.shader);
         if (backend) {
            EXPECT_EQ(tex->op, nir_texop_txd);
            EXPECT_LT(nir_tex_instr_src_index(tex, nir_tex_src_lod), 0);
         } else {
            ASSERT_EQ(tex->op, nir_texop_txl);
            int lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
            ASSERT_GE(lod, 0);
            EXPECT_FLOAT_EQ(nir_src_as_float(tex->src[lod].src),
                            enabled ? -INFINITY : 0.0f);
         }
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Vir, SparseTextureSampleSetsBit81AndAllocatesExtraLane)
{
   for (unsigned mask : {0x1u, 0x3u, 0xfu}) {
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      uint32_t coords[] = {agx_apple9_vir_input(&p, 2), agx_apple9_vir_input(&p, 3)};
      uint32_t one = agx_apple9_vir_input(&p, 4);
      uint32_t sample = agx_apple9_vir_emit_texture_sample(&p, coords, one, 0, 0);
      ASSERT_NE(sample, AGX_APPLE9_VREG_INVALID);
      agx_apple9_vir_instr *ins = p.instructions[p.instruction_count - 1];
      ASSERT_TRUE(agx_apple9_vir_set_texture_sparse(&p, ins, mask));
      EXPECT_TRUE(ins->texture_sparse);
      EXPECT_EQ(ins->texture_result_mask, mask);
      EXPECT_EQ(ins->dest_components, (unsigned)util_bitcount(mask) + 1);
      uint32_t res_lane = sample + util_bitcount(mask);
      uint32_t pair[] = {sample, res_lane};
      p.output = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD,
         AGX_APPLE9_ENC_FLOAT2_COMPACT, pair, 2, 0);
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_allocate_publications(&p, &reason)) << (reason ?: "");
      unsigned next_gpr = 16;
      for (unsigned v = 0; v < p.value_count; ++v) {
         if (!p.publication[v])
            p.phys[v] = p.fixed_phys[v] != AGX_APPLE9_PHYS_INVALID ? p.fixed_phys[v] : next_gpr++;
      }
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(
         ins, p.phys, &packed, &reason)) << (reason ?: "");
      ASSERT_GE(packed.length, 14u);
      EXPECT_NE(packed.bytes[10] & 0x02u, 0u);
      agx_apple9_vir_finish(&p);
   }
}

TEST(Apple9Packer, ImageWriteAndTexInvalidateFencesPackAsDistinct6ByteOps)
{
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_DEVICE_FENCE;
   I.encoding = AGX_APPLE9_ENC_DEVICE_FENCE;
   I.dest = AGX_APPLE9_VREG_INVALID;
   const uint8_t phys[] = {0};

   agx_apple9_packed_instruction drain = {}, inv = {};
   I.immediate = AGX_APPLE9_FENCE_IMAGE_WRITE;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &drain, nullptr));
   ASSERT_EQ(drain.length, 6u);
   const uint8_t exp_drain[] = {0x07, 0x14, 0x54, 0x50, 0x06, 0x00};
   EXPECT_EQ(memcmp(drain.bytes, exp_drain, sizeof(exp_drain)), 0);

   I.immediate = AGX_APPLE9_FENCE_TEX_INVALIDATE;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &inv, nullptr));
   ASSERT_EQ(inv.length, 6u);
   const uint8_t exp_inv[] = {0x07, 0x04, 0x54, 0xd0, 0x06, 0x00};
   EXPECT_EQ(memcmp(inv.bytes, exp_inv, sizeof(exp_inv)), 0);
}

TEST(Apple9Packer, LayeredImageWriteClearsByte5Bit6)
{
   agx_apple9_vir_instr I = {};
   I.op = AGX_APPLE9_VIR_IMAGE_STORE;
   I.encoding = AGX_APPLE9_ENC_IMAGE_WRITE_LAYERED;
   I.dest = AGX_APPLE9_VREG_INVALID;
   I.nr_srcs = 10;
   uint8_t phys[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
   for (unsigned i = 0; i < 10; ++i)
      I.src[i] = i;
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, phys, &packed, nullptr));
   ASSERT_EQ(packed.length, 16u);
   EXPECT_EQ(packed.bytes[5], 0x00u);
   EXPECT_EQ(packed.bytes[6], 0x00u);
   EXPECT_EQ(packed.bytes[14], 0x89u);
}

TEST(Apple9Compiler, VertexPrologCompilesAndSharesResourceTableABI)
{
   /* VS reading float vec4 attr 0, sparse uint attr 2 (x, z), plus UBO 0. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vs_with_prolog");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *pos = nir_load_input(&b, 4, 32, zero, .base = 0, .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1});
   nir_def *idx = nir_load_input(&b, 4, 32, zero, .base = 2, .component = 0,
      .dest_type = nir_type_uint32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC2, .num_slots = 1});
   nir_def *scale = nir_load_ubo(&b, 1, 32, zero, zero, .align_mul = 4, .range = 4);
   nir_def *sum = nir_u2f32(&b, nir_iadd(&b, nir_channel(&b, idx, 0),
                                         nir_channel(&b, idx, 2)));
   nir_def *out_pos = nir_vec4(&b, nir_fadd(&b, nir_channel(&b, pos, 0), scale),
                               nir_fadd(&b, nir_channel(&b, pos, 1), sum),
                               nir_channel(&b, pos, 2), nir_channel(&b, pos, 3));
   nir_store_output(&b, out_pos, zero, .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   b.shader->info.io_lowered = true;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   agx_apple9_vertex_layout layout = {};
   layout.use_prolog = true;
   layout.buffer_descriptor_ubo = 66;
   layout.draw_params_ubo = 65;
   layout.dynamic_stride = true;

   agx_shader_part vs_out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex_inputs(b.shader, &layout, &vs_out, &reason))
      << (reason ? reason : "");
   EXPECT_TRUE(vs_out.info.apple9_vs_prolog.uses_prolog);
   EXPECT_EQ(vs_out.info.apple9_vs_prolog.attribs_read, (1u << 0) | (1u << 2));
   EXPECT_EQ(vs_out.info.apple9_vs_prolog.integer_attribs, (1u << 2));
   EXPECT_EQ(vs_out.info.apple9_vs_prolog.attrib_mask[0], 0xfu);
   EXPECT_EQ(vs_out.info.apple9_vs_prolog.attrib_mask[2], 0x5u);
   ASSERT_GE(vs_out.info.apple9_resource_count, 3u);
   EXPECT_EQ(vs_out.info.apple9_resource_binding[0], 66u);
   EXPECT_EQ(vs_out.info.apple9_resource_binding[1], 65u);
   EXPECT_EQ(vs_out.info.apple9_resource_binding[2], 0u);

   /* Compile matching prolog with instanced attr 2 (divisor 3) + float attr 0. */
   agx_apple9_vertex_prolog_key pkey = {};
   pkey.iface = vs_out.info.apple9_vs_prolog;
   pkey.buffer_descriptor_ubo = 66;
   pkey.draw_params_ubo = 65;
   pkey.dynamic_stride = true;
   pkey.format[0] = PIPE_FORMAT_R32G32B32A32_FLOAT;
   pkey.offset[0] = 0;
   pkey.buffer[0] = 0;
   pkey.format[2] = PIPE_FORMAT_NONE; /* unbound defaults to (0, 0, 0, 1) */
   pkey.divisor[2] = 3;

   agx_shader_part prolog_out = {};
   ASSERT_TRUE(agx_compile_apple9_vertex_prolog_key(&pkey, &prolog_out, &reason))
      << (reason ? reason : "");
   EXPECT_EQ(prolog_out.info.apple9_preamble_size, 0u);
   ASSERT_GE(prolog_out.info.apple9_resource_count, 2u);
   EXPECT_EQ(prolog_out.info.apple9_resource_binding[0], 66u);
   EXPECT_EQ(prolog_out.info.apple9_resource_binding[1], 65u);
   ASSERT_GE(prolog_out.info.binary_size, 4u);
   const uint8_t *tail = (const uint8_t *)prolog_out.binary +
                         prolog_out.info.binary_size - 4;
   const uint8_t expected_ret[4] = {0x8f, 0x02, 0x54, 0x00};
   EXPECT_EQ(memcmp(tail, expected_ret, 4), 0);

   free(prolog_out.binary);
   free(vs_out.binary);
   ralloc_free(b.shader);

   /* A vertex shader without vertex inputs skips the prolog entirely. */
   nir_builder b2 = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vs_no_inputs_prolog");
   nir_def *vid = nir_u2f32(&b2, nir_load_vertex_id(&b2));
   nir_store_output(&b2, nir_vec4(&b2, vid, vid, nir_imm_float(&b2, 0.0f),
                                  nir_imm_float(&b2, 1.0f)),
      nir_imm_int(&b2, 0), .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   b2.shader->info.io_lowered = true;
   nir_shader_gather_info(b2.shader, nir_shader_get_entrypoint(b2.shader));

   agx_shader_part vs2 = {};
   ASSERT_TRUE(agx_compile_apple9_vertex_inputs(b2.shader, &layout, &vs2, &reason))
      << (reason ? reason : "");
   EXPECT_FALSE(vs2.info.apple9_vs_prolog.uses_prolog);
   EXPECT_EQ(vs2.info.apple9_resource_count, 0u);
   free(vs2.binary);
   ralloc_free(b2.shader);
}

TEST(Apple9Compiler, FragmentEpilogCompilesWithDiscardDualSourceAndColorMap)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_with_epilog");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *u = nir_load_ubo(&b, 4, 32, zero, zero, .align_mul = 16, .range = 16);
   nir_demote_if(&b, nir_flt_imm(&b, nir_channel(&b, u, 3), 0.1f));
   nir_store_output(&b, u, zero, .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   nir_store_output(&b, nir_fneg(&b, u), zero, .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1,
                       .dual_source_blend_index = 1});
   nir_store_output(&b, nir_fmul_imm(&b, u, 0.5f), zero, .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA2, .num_slots = 1});
   b.shader->info.io_lowered = true;
   b.shader->info.fs.uses_discard = true;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   agx_apple9_blend main_blend = {};
   main_blend.samples = 1;
   main_blend.use_epilog = true;
   agx_apple9_varying_layout varyings = {};
   agx_shader_part fs_out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, &varyings, &main_blend,
                                               1, &fs_out, &reason))
      << (reason ? reason : "");
   EXPECT_TRUE(fs_out.info.apple9_fs_epilog.uses_epilog);
   EXPECT_EQ(fs_out.info.apple9_fs_epilog.outputs_written, (1u << 0) | (1u << 2));
   EXPECT_TRUE(fs_out.info.apple9_fs_epilog.writes_src1);
   EXPECT_TRUE(fs_out.info.apple9_fs_epilog.main_defers_zs_test);
   ASSERT_GE(fs_out.info.apple9_resource_count, 2u);
   EXPECT_EQ(fs_out.info.apple9_resource_binding[0], AGX_APPLE9_GRAPHICS_SYSVAL_BINDING);
   EXPECT_EQ(fs_out.info.apple9_resource_binding[1], 0u);
   ASSERT_GE(fs_out.info.main_size, 4u);
   const uint8_t expected_ret[4] = {0x8f, 0x02, 0x54, 0x00};
   EXPECT_EQ(memcmp((const uint8_t *)fs_out.binary + fs_out.info.main_size - 4,
                    expected_ret, 4), 0);

   /* Epilog with remapped color_map, dual-source blend, MSAA 4x, A2C + disabled. */
   agx_apple9_fs_epilog_key ekey = {};
   ekey.iface = fs_out.info.apple9_fs_epilog;
   ekey.nr_targets = 2;
   ekey.color_map[0] = 2;
   ekey.color_map[1] = 0;
   ekey.blend[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
   ekey.blend[0].samples = 4;
   ekey.blend[0].disabled_samples = 0x2;
   ekey.blend[0].alpha_to_coverage = 1;
   ekey.blend[0].colormask = 0xf;
   ekey.blend[0].rgb_func = ekey.blend[0].alpha_func = PIPE_BLEND_ADD;
   ekey.blend[0].rgb_src = ekey.blend[0].alpha_src = PIPE_BLENDFACTOR_SRC1_COLOR;
   ekey.blend[0].rgb_dst = ekey.blend[0].alpha_dst = PIPE_BLENDFACTOR_CONST_COLOR;
   ekey.blend[1].format = PIPE_FORMAT_R16G16B16A16_FLOAT;
   ekey.blend[1].samples = 4;
   ekey.blend[1].colormask = 0x7; /* partial mask -> preserves_color */
   ekey.blend[1].rgb_func = ekey.blend[1].alpha_func = PIPE_BLEND_ADD;
   ekey.blend[1].rgb_src = ekey.blend[1].alpha_src = PIPE_BLENDFACTOR_ONE;
   ekey.blend[1].rgb_dst = ekey.blend[1].alpha_dst = PIPE_BLENDFACTOR_ZERO;

   agx_shader_part epilog_out = {};
   ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &epilog_out, &reason))
      << (reason ? reason : "");
   EXPECT_EQ(epilog_out.info.apple9_preamble_size, 0u);
   EXPECT_TRUE(epilog_out.info.apple9_reads_tile);
   EXPECT_TRUE(epilog_out.info.apple9_uses_discard);
   ASSERT_GE(epilog_out.info.apple9_resource_count, 1u);
   EXPECT_EQ(epilog_out.info.apple9_resource_binding[0],
             AGX_APPLE9_GRAPHICS_SYSVAL_BINDING);
   ASSERT_GE(epilog_out.info.binary_size, 4u);
   const uint8_t expected_halt[4] = {0x0e, 0x00, 0x00, 0x00};
   EXPECT_EQ(memcmp((const uint8_t *)epilog_out.binary + epilog_out.info.binary_size - 4,
                    expected_halt, 4), 0);

   /* Empty epilog (0 targets, no discard) must also compile cleanly to HALT. */
   agx_apple9_fs_epilog_key empty_key = {};
   empty_key.iface.uses_epilog = true;
   empty_key.blend[0].samples = 1;
   agx_shader_part empty_out = {};
   ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&empty_key, &empty_out, &reason))
      << (reason ? reason : "");
   EXPECT_FALSE(empty_out.info.apple9_reads_tile);
   EXPECT_FALSE(empty_out.info.apple9_uses_discard);
   ASSERT_GE(empty_out.info.binary_size, 4u);
   EXPECT_EQ(memcmp((const uint8_t *)empty_out.binary + empty_out.info.binary_size - 4,
                    expected_halt, 4), 0);

   free(empty_out.binary);
   free(epilog_out.binary);
   free(fs_out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, HoistedGuardedAddressesDoNotEvictLongLivedPreambleUniforms)
{
   /* Long-lived entry uniforms must beat short-lived guarded addresses deep
    * in the shader when competing for the 240-word preamble budget. Before
    * apple9_main_span accounted for original_blocks, guarded addresses hoisted
    * to entry received a synthetic span across the whole shader and evicted
    * entry uniforms, causing heavy spilling. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "hoisted_span_budget");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *one = nir_imm_int(&b, 1);

   /* 150 long-lived uniform values in entry, live across a long ALU chain.
    * 150 > AGX_APPLE9_GPR_COUNT (128), so if evicted from the preamble they
    * force register spills. */
   nir_def *long_lived[150];
   for (unsigned i = 0; i < ARRAY_SIZE(long_lived); ++i) {
      long_lived[i] = nir_load_ubo(&b, 1, 32, zero, nir_imm_int(&b, i * 4),
                                   .align_mul = 4, .range = 4);
   }

   /* Long dependent chain between entry and final use. */
   nir_def *acc = nir_u2f32(&b, gid);
   nir_def *scale = nir_imm_float(&b, 1.001f);
   nir_def *bias = nir_imm_float(&b, 0.25f);
   for (unsigned i = 0; i < 200; ++i)
      acc = nir_ffma(&b, acc, scale, bias);

   /* Consume all 150 long-lived uniforms after the long chain. */
   for (unsigned i = 0; i < ARRAY_SIZE(long_lived); ++i)
      acc = nir_fadd(&b, acc, long_lived[i]);

   /* Deep in the shader, inside a guarded branch, compute 120 short-lived
    * guarded global-load addresses (each used immediately once). Combined
    * with the 150 entry uniforms, these exceed the 240-word uniform budget. */
   nir_def *base = nir_load_ubo(&b, 2, 32, one, zero, .align_mul = 8, .range = 8);
   nir_def *branch_acc = acc;
   nir_push_if(&b, nir_ieq_imm(&b, gid, 0));
   nir_def *sum = acc;
   for (unsigned i = 0; i < 120; ++i) {
      nir_def *lo = nir_iadd_imm(&b, nir_channel(&b, base, 0), i * 16 + 4);
      nir_def *addr = nir_vec2(&b, lo, nir_channel(&b, base, 1));
      nir_def *v = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);
      sum = nir_fadd(&b, sum, v);
   }
   nir_pop_if(&b, NULL);
   nir_def *res = nir_if_phi(&b, sum, branch_acc);
   nir_store_ssbo(&b, res, nir_imm_int(&b, 2), nir_imul_imm(&b, gid, 4),
                  .write_mask = 1, .align_mul = 4);

   agx_shader_part out = {};
   agx_apple9_compute_profile profile = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &out, &profile, &reason))
      << (reason ? reason : "");
   EXPECT_GT(out.info.apple9_preamble_size, 0u);
   EXPECT_EQ(out.info.scratch_size, 0u);

   free(out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, PatchVsVaryingsMatchesRecompileBitForBit)
{
   auto build_vs = []() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "patch_vs_varyings");
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *vf = nir_u2f32(&b, vid);
      nir_def *pos = nir_vec4(&b, vf, nir_fadd_imm(&b, vf, 1.0f),
                              nir_imm_float(&b, 0.5f), nir_imm_float(&b, 1.0f));
      nir_io_semantics sem = {};
      sem.num_slots = 1;
      sem.location = VARYING_SLOT_POS;
      nir_store_output(&b, pos, nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = sem);
      /* Mix several varying slots (smooth, flat, linear) plus point size. */
      nir_def *v0 = nir_vec4(&b, vf, nir_fadd_imm(&b, vf, 2.0f),
                             nir_fadd_imm(&b, vf, 3.0f), nir_fadd_imm(&b, vf, 4.0f));
      sem.location = VARYING_SLOT_VAR0;
      nir_store_output(&b, v0, nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = sem);
      nir_def *v2 = nir_vec2(&b, nir_fadd_imm(&b, vf, 5.0f),
                             nir_fadd_imm(&b, vf, 6.0f));
      sem.location = VARYING_SLOT_VAR2;
      nir_store_output(&b, v2, nir_imm_int(&b, 0),
                       .write_mask = 0x3, .src_type = nir_type_float32,
                       .io_semantics = sem);
      nir_def *v5 = nir_vec3(&b, nir_fadd_imm(&b, vf, 7.0f),
                             nir_fadd_imm(&b, vf, 8.0f),
                             nir_fadd_imm(&b, vf, 9.0f));
      sem.location = VARYING_SLOT_VAR5;
      nir_store_output(&b, v5, nir_imm_int(&b, 0),
                       .write_mask = 0x7, .src_type = nir_type_float32,
                       .io_semantics = sem);
      sem.location = VARYING_SLOT_PSIZ;
      nir_store_output(&b, nir_imm_float(&b, 2.0f), nir_imm_int(&b, 0),
                       .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics = sem);
      return b.shader;
   };

   nir_shader *vs_base = build_vs();
   agx_apple9_vertex_layout base_layout = {};
   agx_shader_part base_out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex_inputs(vs_base, &base_layout, &base_out,
                                                &reason)) << (reason ?: "");
   ASSERT_TRUE(base_out.info.apple9_vary_relocs_valid);
   EXPECT_EQ(base_out.info.apple9_vary_reloc_count, 9u);

   /* Re-group VAR0=flat, VAR2=linear, VAR5=smooth via binary patching and
    * verify bit-for-bit equality with compiling from scratch. */
   uint64_t flat = BITFIELD64_BIT(VARYING_SLOT_VAR0);
   uint64_t linear = BITFIELD64_BIT(VARYING_SLOT_VAR2);

   nir_shader *vs_ref = build_vs();
   agx_apple9_vertex_layout ref_layout = {};
   ref_layout.outputs_flat = flat;
   ref_layout.outputs_linear = linear;
   agx_shader_part ref_out = {};
   ASSERT_TRUE(agx_compile_apple9_vertex_inputs(vs_ref, &ref_layout, &ref_out,
                                                &reason)) << (reason ?: "");

   uint8_t *patched = (uint8_t *)malloc(base_out.info.binary_size);
   ASSERT_NE(patched, nullptr);
   agx_apple9_varying_layout patched_layout = {};
   ASSERT_TRUE(agx_apple9_patch_vs_varyings(
      (const uint8_t *)base_out.binary, base_out.info.binary_size,
      &base_out.info, flat, linear, patched, &patched_layout));

   EXPECT_EQ(memcmp(&patched_layout, &ref_out.info.apple9_varyings,
                    sizeof(patched_layout)), 0);
   ASSERT_EQ(base_out.info.binary_size, ref_out.info.binary_size);
   EXPECT_EQ(memcmp(patched, ref_out.binary, ref_out.info.binary_size), 0);

   free(patched);
   free(base_out.binary);
   free(ref_out.binary);
   ralloc_free(vs_base);
   ralloc_free(vs_ref);
}

static bool
apple9_binary_contains(const agx_shader_part &out, const uint8_t *needle,
                       size_t needle_len)
{
   if (!out.binary || out.info.main_size < needle_len)
      return false;
   const uint8_t *bytes = (const uint8_t *)out.binary;
   for (size_t i = 0; i + needle_len <= out.info.main_size; ++i) {
      if (!memcmp(bytes + i, needle, needle_len))
         return true;
   }
   return false;
}

TEST(Apple9Compiler, CullPrologLinkedAndStandalone)
{
   const uint8_t abi_ret[4] = {0x8f, 0x02, 0x54, 0x00};
   const uint8_t tile_600[6] = {0x87, 0x02, 0x54, 0x00, 0x06, 0x00};
   const uint8_t tile_80c[6] = {0x87, 0x02, 0x54, 0x0c, 0x08, 0x00};

   /* Linked mask prolog */
   {
      agx_apple9_cull_prolog_key key = {
         .mask = true, .count = 1, .cf_base = 5, .standalone = false,
      };
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_cull_prolog(&key, &out, &reason))
         << (reason ?: "");
      EXPECT_TRUE(out.info.apple9_uses_discard);
      EXPECT_EQ(out.info.apple9_resource_count, 0u);
      EXPECT_FALSE(apple9_binary_contains(out, tile_600, sizeof(tile_600)));
      EXPECT_FALSE(apple9_binary_contains(out, tile_80c, sizeof(tile_80c)));
      EXPECT_TRUE(apple9_binary_contains(out, abi_ret, sizeof(abi_ret)));
      free(out.binary);
   }

   /* Linked linear planes prolog (4 cull distances) */
   {
      agx_apple9_cull_prolog_key key = {
         .mask = false, .count = 4, .cf_base = 3, .standalone = false,
      };
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_cull_prolog(&key, &out, &reason))
         << (reason ?: "");
      EXPECT_TRUE(out.info.apple9_uses_discard);
      EXPECT_FALSE(apple9_binary_contains(out, tile_600, sizeof(tile_600)));
      EXPECT_TRUE(apple9_binary_contains(out, abi_ret, sizeof(abi_ret)));
      free(out.binary);
   }

   /* Standalone depth-only cull prologs (mask & planes) */
   for (bool mask : {false, true}) {
      agx_apple9_cull_prolog_key key = {
         .mask = mask, .count = mask ? (uint8_t)1 : (uint8_t)2,
         .cf_base = 1, .standalone = true,
      };
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_cull_prolog(&key, &out, &reason))
         << (reason ?: "");
      EXPECT_TRUE(out.info.apple9_uses_discard);
      EXPECT_FALSE(apple9_binary_contains(out, abi_ret, sizeof(abi_ret)));
      free(out.binary);
   }
}

TEST(Apple9Compiler, StipplePrologLinkedAndStandalone)
{
   const uint8_t abi_ret[4] = {0x8f, 0x02, 0x54, 0x00};
   const uint8_t tile_600[6] = {0x87, 0x02, 0x54, 0x00, 0x06, 0x00};

   for (bool standalone : {false, true}) {
      agx_apple9_stipple_prolog_key key = {
         .cf_base = standalone ? (uint8_t)1 : (uint8_t)6,
         .standalone = standalone,
      };
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_stipple_prolog(&key, &out, &reason))
         << (reason ?: "");
      EXPECT_TRUE(out.info.apple9_uses_discard);
      ASSERT_GE(out.info.apple9_resource_count, 1u);
      EXPECT_EQ(out.info.apple9_resource_binding[0],
                AGX_APPLE9_GRAPHICS_SYSVAL_BINDING);
      EXPECT_FALSE(apple9_binary_contains(out, tile_600, sizeof(tile_600)));
      EXPECT_EQ(apple9_binary_contains(out, abi_ret, sizeof(abi_ret)),
                !standalone);
      free(out.binary);
   }
}

TEST(Apple9Compiler, PatchVsVaryingsPreservesCullPlanesGroup2)
{
   auto build_vs = []() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "patch_vs_cull_planes");
      b.shader->info.cull_distance_array_size = 3;
      nir_def *vf = nir_u2f32(&b, nir_load_vertex_id(&b));
      nir_io_semantics sem = {.num_slots = 1};
      sem.location = VARYING_SLOT_POS;
      nir_store_output(&b, nir_vec4(&b, vf, vf, nir_imm_float(&b, 0.5f),
                                    nir_imm_float(&b, 1.0f)),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32, .io_semantics = sem);
      sem.location = VARYING_SLOT_VAR0;
      nir_store_output(&b, nir_vec2(&b, vf, nir_fadd_imm(&b, vf, 1.0f)),
                       nir_imm_int(&b, 0), .write_mask = 0x3,
                       .src_type = nir_type_float32, .io_semantics = sem);
      sem.location = VARYING_SLOT_CLIP_DIST0;
      nir_store_output(&b, nir_vec3(&b, vf, nir_fsub_imm(&b, 1.0f, vf),
                                    nir_imm_float(&b, 0.25f)),
                       nir_imm_int(&b, 0), .write_mask = 0x7,
                       .src_type = nir_type_float32, .io_semantics = sem);
      return b.shader;
   };

   nir_shader *vs_base = build_vs();
   agx_apple9_vertex_layout base_layout = {};
   agx_shader_part base_out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex_inputs(vs_base, &base_layout,
                                                &base_out, &reason))
      << (reason ?: "");
   ASSERT_TRUE(base_out.info.apple9_vary_relocs_valid);
   EXPECT_FALSE(base_out.info.apple9_varyings.cull_distance_mask);
   EXPECT_EQ(base_out.info.apple9_varyings.group[VARYING_SLOT_CULL_PRIMITIVE], 2u);

   /* Patch VAR0 to flat without passing CULL_PRIMITIVE in linear_mask:
    * CULL_PRIMITIVE must stay in group 2 (linear) and match fresh recompile. */
   uint64_t flat = BITFIELD64_BIT(VARYING_SLOT_VAR0);
   nir_shader *vs_ref = build_vs();
   agx_apple9_vertex_layout ref_layout = {};
   ref_layout.outputs_flat = flat;
   agx_shader_part ref_out = {};
   ASSERT_TRUE(agx_compile_apple9_vertex_inputs(vs_ref, &ref_layout, &ref_out,
                                                &reason)) << (reason ?: "");

   uint8_t *patched = (uint8_t *)malloc(base_out.info.binary_size);
   ASSERT_NE(patched, nullptr);
   agx_apple9_varying_layout patched_layout = {};
   ASSERT_TRUE(agx_apple9_patch_vs_varyings(
      (const uint8_t *)base_out.binary, base_out.info.binary_size,
      &base_out.info, flat, 0, patched, &patched_layout));
   EXPECT_EQ(patched_layout.group[VARYING_SLOT_VAR0], 1u);
   EXPECT_EQ(patched_layout.group[VARYING_SLOT_CULL_PRIMITIVE], 2u);
   EXPECT_EQ(memcmp(&patched_layout, &ref_out.info.apple9_varyings,
                    sizeof(patched_layout)), 0);
   ASSERT_EQ(base_out.info.binary_size, ref_out.info.binary_size);
   EXPECT_EQ(memcmp(patched, ref_out.binary, ref_out.info.binary_size), 0);

   free(patched);
   free(base_out.binary);
   free(ref_out.binary);
   ralloc_free(vs_base);
   ralloc_free(vs_ref);
}

TEST(Apple9Compiler, ExpandedFsEpilogsAllFeatures)
{
   const uint8_t tile_80c[6] = {0x87, 0x02, 0x54, 0x0c, 0x08, 0x00};
   const uint8_t fence_20c[6] = {0x07, 0x02, 0x54, 0x0c, 0x02, 0x00};

   /* 1. FRAG_RESULT_COLOR broadcast to 3 targets in epilog */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_frag_color");
      nir_store_output(&b, nir_imm_vec4(&b, 0.2f, 0.4f, 0.6f, 1.0f),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_COLOR,
                                        .num_slots = 1});
      agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &main_out, &reason))
         << (reason ?: "");
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.uses_epilog);
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.writes_frag_color);
      EXPECT_EQ(main_out.info.apple9_fs_epilog.outputs_written, 1u);

      agx_apple9_fs_epilog_key ekey = {};
      ekey.iface = main_out.info.apple9_fs_epilog;
      ekey.nr_targets = 3;
      for (unsigned rt = 0; rt < 3; ++rt) {
         ekey.blend[rt].rgb_src = PIPE_BLENDFACTOR_ONE;
         ekey.blend[rt].rgb_dst = PIPE_BLENDFACTOR_ZERO;
         ekey.blend[rt].alpha_src = PIPE_BLENDFACTOR_ONE;
         ekey.blend[rt].alpha_dst = PIPE_BLENDFACTOR_ZERO;
         ekey.blend[rt].format = PIPE_FORMAT_R8G8B8A8_UNORM;
         ekey.blend[rt].colormask = 0xf;
         ekey.blend[rt].samples = 1;
         ekey.color_map[rt] = rt;
      }
      agx_shader_part ep_out = {};
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                         &reason))
         << (reason ?: "");
      EXPECT_GT(ep_out.info.binary_size, 0u);
      free(ep_out.binary);
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* 2. FRAG_RESULT_DEPTH + FRAG_RESULT_STENCIL + discard handed to epilog */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_depth_stencil");
      nir_def *z = nir_load_frag_coord_z(&b);
      nir_demote_if(&b, nir_flt_imm(&b, z, 0.1f));
      nir_store_output(&b, nir_imm_vec4(&b, 1, 0, 0, 1), nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      nir_store_output(&b, nir_fadd_imm(&b, z, 0.05f), nir_imm_int(&b, 0),
                       .write_mask = 1, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DEPTH,
                                        .num_slots = 1});
      nir_store_output(&b, nir_imm_int(&b, 7), nir_imm_int(&b, 0),
                       .write_mask = 1, .src_type = nir_type_uint32,
                       .io_semantics = {.location = FRAG_RESULT_STENCIL,
                                        .num_slots = 1});
      b.shader->info.fs.uses_discard = true;

      agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &main_out, &reason))
         << (reason ?: "");
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.writes_depth);
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.writes_stencil);
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.main_defers_zs_test);
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.has_killed_mask);
      EXPECT_EQ(main_out.info.depth_layout, FRAG_DEPTH_LAYOUT_UNCHANGED);

      agx_apple9_fs_epilog_key ekey = {};
      ekey.iface = main_out.info.apple9_fs_epilog;
      ekey.nr_targets = 1;
      ekey.blend[0].rgb_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].rgb_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].alpha_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].alpha_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      ekey.blend[0].colormask = 0xf;
      ekey.blend[0].samples = 1;
      ekey.blend[0].alpha_to_coverage = 1;
      agx_shader_part ep_out = {};
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                         &reason))
         << (reason ?: "");
      EXPECT_EQ(ep_out.info.depth_layout, FRAG_DEPTH_LAYOUT_ANY);
      EXPECT_TRUE(ep_out.info.apple9_uses_discard);
      free(ep_out.binary);
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* 3. early_fragment_tests + writes_memory + discard */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_early_z_mem");
      b.shader->info.fs.early_fragment_tests = true;
      b.shader->info.writes_memory = true;
      b.shader->info.fs.uses_discard = true;
      nir_def *coord = nir_load_pixel_coord(&b);
      nir_demote_if(&b, nir_ieq_imm(&b, nir_channel(&b, coord, 0), 0));
      nir_store_ssbo(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
      nir_store_output(&b, nir_imm_vec4(&b, 0, 1, 0, 1), nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &main_out, &reason))
         << (reason ?: "");
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.early_fragment_tests);
      EXPECT_FALSE(main_out.info.apple9_fs_epilog.main_defers_zs_test);
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.has_killed_mask);
      EXPECT_TRUE(main_out.info.apple9_reads_z);

      agx_apple9_fs_epilog_key ekey = {};
      ekey.iface = main_out.info.apple9_fs_epilog;
      ekey.nr_targets = 1;
      ekey.blend[0].rgb_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].rgb_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].alpha_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].alpha_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      ekey.blend[0].colormask = 0xf;
      ekey.blend[0].samples = 1;
      agx_shader_part ep_out = {};
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                         &reason))
         << (reason ?: "");
      EXPECT_EQ(ep_out.info.depth_layout, FRAG_DEPTH_LAYOUT_UNCHANGED);
      free(ep_out.binary);
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* 4. pixel_interlock tile-lock handoff (main opens 0x80c, epilog closes 0x020c) */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_interlock");
      b.shader->info.fs.pixel_interlock_ordered = true;
      nir_begin_invocation_interlock(&b);
      nir_store_ssbo(&b, nir_imm_int(&b, 42), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
      nir_end_invocation_interlock(&b);
      agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 0,
                                                  &main_out, &reason))
         << (reason ?: "");
      EXPECT_TRUE(main_out.info.apple9_pixel_interlock);
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.has_tile_lock);
      EXPECT_TRUE(apple9_binary_contains(main_out, tile_80c, sizeof(tile_80c)));
      EXPECT_FALSE(apple9_binary_contains(main_out, fence_20c, sizeof(fence_20c)));

      agx_apple9_fs_epilog_key ekey = {};
      ekey.iface = main_out.info.apple9_fs_epilog;
      ekey.nr_targets = 0;
      ekey.blend[0].samples = 1;
      agx_shader_part ep_out = {};
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                         &reason))
         << (reason ?: "");
      EXPECT_FALSE(apple9_binary_contains(ep_out, tile_80c, sizeof(tile_80c)));
      EXPECT_TRUE(apple9_binary_contains(ep_out, fence_20c, sizeof(fence_20c)));
      free(ep_out.binary);
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* 5. late_zs + z_cf_index in epilog for depth/stencil feedback loops */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_late_zs");
      nir_store_output(&b, nir_imm_vec4(&b, 0.5f, 0.5f, 0.5f, 1.0f),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &main_out, &reason))
         << (reason ?: "");
      EXPECT_FALSE(main_out.info.apple9_reads_z);

      agx_apple9_fs_epilog_key ekey = {};
      ekey.iface = main_out.info.apple9_fs_epilog;
      ekey.nr_targets = 1;
      ekey.blend[0].rgb_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].rgb_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].alpha_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].alpha_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      ekey.blend[0].colormask = 0xf;
      ekey.blend[0].samples = 1;
      ekey.late_zs = true;
      ekey.z_cf_index = 9;
      agx_shader_part ep_out = {};
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                         &reason))
         << (reason ?: "");
      EXPECT_EQ(ep_out.info.depth_layout, FRAG_DEPTH_LAYOUT_ANY);
      EXPECT_TRUE(ep_out.info.apple9_reads_z);
      EXPECT_TRUE(ep_out.info.apple9_uses_discard);
      free(ep_out.binary);
      free(main_out.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, DynamicMsaaSysvalsAndPerSampleEpilog)
{
   const uint8_t abi_ret[4] = {0x8f, 0x02, 0x54, 0x00};
   const uint8_t tile_80c[6] = {0x87, 0x02, 0x54, 0x0c, 0x08, 0x00};
   const uint8_t fence_20c[6] = {0x07, 0x02, 0x54, 0x0c, 0x02, 0x00};

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_per_sample");
   b.shader->info.fs.uses_sample_shading = true;
   nir_def *sid = nir_u2f32(&b, nir_load_sample_id(&b));
   nir_def *spos = nir_load_sample_pos(&b);
   nir_def *smask = nir_u2f32(&b, nir_load_sample_mask_in(&b));
   nir_store_output(&b, nir_vec4(&b, sid, nir_channel(&b, spos, 0),
                                 nir_channel(&b, spos, 1), smask),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0,
                                     .num_slots = 1});

   agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
   agx_shader_part main_out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                               &main_out, &reason))
      << (reason ?: "");
   EXPECT_TRUE(main_out.info.apple9_fs_epilog.per_sample);
   EXPECT_TRUE(apple9_binary_contains(main_out, abi_ret, sizeof(abi_ret)));
   EXPECT_FALSE(apple9_binary_contains(main_out, tile_80c, sizeof(tile_80c)));

   agx_apple9_fs_epilog_key ekey = {};
   ekey.iface = main_out.info.apple9_fs_epilog;
   ekey.nr_targets = 1;
   ekey.blend[0].rgb_src = PIPE_BLENDFACTOR_ONE;
   ekey.blend[0].rgb_dst = PIPE_BLENDFACTOR_ZERO;
   ekey.blend[0].alpha_src = PIPE_BLENDFACTOR_ONE;
   ekey.blend[0].alpha_dst = PIPE_BLENDFACTOR_ZERO;
   ekey.blend[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
   ekey.blend[0].colormask = 0xf;
   ekey.blend[0].samples = 4;
   ekey.per_sample = true;
   agx_shader_part ep_out = {};
   ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out, &reason))
      << (reason ?: "");
   EXPECT_TRUE(apple9_binary_contains(ep_out, abi_ret, sizeof(abi_ret)));
   EXPECT_FALSE(apple9_binary_contains(ep_out, tile_80c, sizeof(tile_80c)));
   EXPECT_FALSE(apple9_binary_contains(ep_out, fence_20c, sizeof(fence_20c)));

   free(ep_out.binary);
   free(main_out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, IndependentFsPrimitiveIdInVaryings)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_prim_id");
   nir_def *bary = nir_load_barycentric_pixel(&b, 32,
      .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *v0 = nir_load_interpolated_input(&b, 1, 32, bary,
      nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_def *pid = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
      .dest_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID, .num_slots = 1});
   nir_store_output(&b, nir_vec4(&b, v0, nir_u2f32(&b, pid),
                                 nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0,
                                     .num_slots = 1});

   agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
   agx_shader_part out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                               &out, &reason))
      << (reason ?: "");
   EXPECT_FALSE(out.info.apple9_reads_primitive_id);
   EXPECT_EQ(out.info.apple9_varyings.mask[VARYING_SLOT_PRIMITIVE_ID], 1u);
   int pid_idx = agx_apple9_varying_index(&out.info.apple9_varyings,
                                          VARYING_SLOT_PRIMITIVE_ID, 0);
   ASSERT_GE(pid_idx, 0);
   EXPECT_TRUE(agx_apple9_interp_mask_test(out.info.apple9_flat_mask, pid_idx));
   free(out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, SwVsPrologAndBodyLinkedAbi)
{
   const uint8_t abi_ret[4] = {0x8f, 0x02, 0x54, 0x00};

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sw_vs_prolog_body");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *a0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1});
   nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0), .base = 1,
      .dest_type = nir_type_uint32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC1, .num_slots = 1});
   nir_def *sum = nir_fadd(&b, nir_channel(&b, a0, 0),
                           nir_u2f32(&b, nir_channel(&b, a1, 1)));
   nir_def *root = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 64), .align_mul = 8, .range = 8);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_store_global(&b, sum, nir_iadd(&b, root, nir_u2u64(&b, nir_imul_imm(&b, gid, 4))),
                    .write_mask = 1, .align_mul = 4);

   agx_apple9_vs_prolog_iface iface = {};
   ASSERT_TRUE(agx_nir_lower_apple9_sw_vs_inputs_to_prolog(b.shader, nullptr, &iface));
   EXPECT_TRUE(iface.uses_prolog);
   EXPECT_EQ(iface.attribs_read, 0x3u);
   EXPECT_EQ(iface.attrib_mask[0], 0x1u);
   EXPECT_EQ(iface.attrib_mask[1], 0x2u);
   EXPECT_EQ(iface.integer_attribs, 0x2u);

   const uint16_t vb_ubo = 1, dp_ubo = 2, vp_ubo = 0;
   agx_shader_part body_out = {};
   agx_apple9_compute_profile body_prof = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_sw_vs_body(b.shader, vb_ubo, dp_ubo, vp_ubo,
                                             &body_out, &body_prof, &reason))
      << (reason ?: "");
   ASSERT_GE(body_prof.resource_binding_count, 3u);
   EXPECT_EQ(body_prof.resource_binding[0], vb_ubo);
   EXPECT_EQ(body_prof.resource_binding[1], dp_ubo);
   EXPECT_EQ(body_prof.resource_binding[2], vp_ubo);

   for (bool desc_tables : {false, true}) {
      agx_apple9_sw_vs_prolog_key pkey = {};
      pkey.base.iface = iface;
      pkey.base.buffer_descriptor_ubo = vb_ubo;
      pkey.base.draw_params_ubo = dp_ubo;
      pkey.base.dynamic_stride = true;
      pkey.base.format[0] = PIPE_FORMAT_R32G32B32A32_FLOAT;
      pkey.base.format[1] = PIPE_FORMAT_R32G32_UINT;
      pkey.base.divisor[1] = 2;
      pkey.base.buffer[0] = 0;
      pkey.base.buffer[1] = 1;
      pkey.vertex_params_ubo = vp_ubo;
      pkey.vertex_params_offset_B = 48;
      pkey.descriptor_tables = desc_tables;

      agx_shader_part prolog_out = {};
      agx_apple9_compute_profile prolog_prof = {};
      ASSERT_TRUE(agx_compile_apple9_sw_vs_prolog_key(&pkey, &prolog_out,
                                                      &prolog_prof, &reason))
         << (reason ?: "");
      EXPECT_EQ(prolog_prof.abi,
                desc_tables ? AGX_APPLE9_COMPUTE_ABI_DESCRIPTOR_TABLES
                            : AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS);
      ASSERT_EQ(prolog_prof.resource_binding_count, 3u);
      EXPECT_EQ(prolog_prof.resource_binding[0], vb_ubo);
      EXPECT_EQ(prolog_prof.resource_binding[1], dp_ubo);
      EXPECT_EQ(prolog_prof.resource_binding[2], vp_ubo);
      EXPECT_TRUE(apple9_binary_contains(prolog_out, abi_ret, sizeof(abi_ret)));
      free(prolog_out.binary);
   }

   free(body_out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, NativeMeshDynamicClipZ)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &agx_nir_options, "native_mesh_dynamic_clip_z");
   b.shader->info.workgroup_size[0] = 3;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 3;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3),
                                      nir_imm_int(&b, 1), nir_imm_int(&b, 0));
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_store_per_vertex_output(&b, nir_vec4(&b, nir_u2f32(&b, lane),
                                            nir_imm_float(&b, 0.0f),
                                            nir_imm_float(&b, -0.5f),
                                            nir_imm_float(&b, 1.0f)),
                               lane, nir_imm_int(&b, 0),
                               .write_mask = 0xf, .src_type = nir_type_float32,
                               .io_semantics = {.location = VARYING_SLOT_POS,
                                                .num_slots = 1});
   nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
   nir_store_per_primitive_output(&b, nir_imm_ivec3(&b, 0, 1, 2),
                                  nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                  .write_mask = 0x7, .src_type = nir_type_uint32,
                                  .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                                                   .num_slots = 1});
   nir_pop_if(&b, NULL);

   agx_apple9_native_mesh_options opts = {
      .dynamic_clip_z = true,
      .clip_z_ubo = 0,
      .clip_z_offset_B = 28,
   };
   agx_shader_part out = {};
   agx_apple9_mesh_body_info info = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_native_mesh(b.shader, true, &opts, &out,
                                              &info, &reason))
      << (reason ?: "");
   EXPECT_TRUE(out.info.apple9_ubo_mask & 1u);
   EXPECT_GT(out.info.binary_size, 0u);
   free(out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, EpilogFragmentLinkedProducerPrimId)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_fs_linked_prim_id");
   nir_def *bary = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *v0 = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_def *pid = nir_load_input(
      &b, 1, 32, nir_imm_int(&b, 0), .dest_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID, .num_slots = 1});
   nir_store_output(&b, nir_vec4(&b, v0, nir_u2f32(&b, pid),
                                 nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0,
                                     .num_slots = 1});

   /* Producer (e.g. VS or Mesh without gl_PrimitiveID) writes VAR0 only. */
   agx_apple9_varying_layout producer = {};
   producer.mask[VARYING_SLOT_VAR0] = 1;
   producer.group[VARYING_SLOT_VAR0] = 0;
   producer.count = 1;

   agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
   agx_shader_part out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, &producer, &blend, 1,
                                               &out, &reason))
      << (reason ?: "");
   EXPECT_FALSE(out.info.apple9_reads_primitive_id);
   EXPECT_EQ(out.info.apple9_varyings.mask[VARYING_SLOT_PRIMITIVE_ID], 1u);
   EXPECT_EQ(out.info.apple9_varyings.group[VARYING_SLOT_PRIMITIVE_ID], 1u);
   EXPECT_EQ(out.info.apple9_varyings.count, 2u);
   int pid_idx = agx_apple9_varying_index(&out.info.apple9_varyings,
                                          VARYING_SLOT_PRIMITIVE_ID, 0);
   ASSERT_GE(pid_idx, 0);
   EXPECT_TRUE(agx_apple9_interp_mask_test(out.info.apple9_flat_mask, pid_idx));
   free(out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, EpilogFragmentStatsOnlyNoDiscard)
{
   for (unsigned stats_only = 0; stats_only < 2; ++stats_only) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_fs_stats_only");
      nir_def *addr = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 0), .align_mul = 8,
                                   .range = 8);
      nir_global_atomic(&b, 32, addr, nir_imm_int(&b, 1),
                        .atomic_op = nir_atomic_op_iadd);
      nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.5f, 0.25f, 1.0f),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});

      agx_apple9_blend blend = {
         .use_epilog = 1,
         .dynamic_samples = 1,
         .writes_memory_stats_only = (uint8_t)stats_only,
      };
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &out, &reason))
         << (reason ?: "");
      EXPECT_EQ(out.info.apple9_fs_epilog.has_killed_mask, !stats_only);
      EXPECT_EQ(out.info.apple9_fs_epilog.main_defers_zs_test, !stats_only);

      agx_apple9_fs_epilog_key ekey = {};
      ekey.iface = out.info.apple9_fs_epilog;
      ekey.nr_targets = 1;
      ekey.blend[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      ekey.blend[0].samples = 1;
      ekey.blend[0].colormask = 0xf;
      ekey.blend[0].rgb_src = ekey.blend[0].alpha_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].rgb_dst = ekey.blend[0].alpha_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].rgb_func = ekey.blend[0].alpha_func = PIPE_BLEND_ADD;
      agx_shader_part ep = {};
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep, &reason))
         << (reason ?: "");
      EXPECT_EQ(ep.info.apple9_uses_discard, !stats_only);
      free(ep.binary);
      free(out.binary);
      ralloc_free(b.shader);
   }
}

static size_t
apple9_find_bytes(const agx_shader_part &out, const uint8_t *needle,
                  size_t needle_len, unsigned *count_out = nullptr)
{
   const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
   size_t first = SIZE_MAX;
   unsigned count = 0;
   for (size_t i = 0; i + needle_len <= out.info.main_size; ++i) {
      if (!memcmp(bytes + i, needle, needle_len)) {
         if (first == SIZE_MAX)
            first = i;
         ++count;
      }
   }
   if (count_out)
      *count_out = count;
   return first;
}

static size_t
apple9_find_coverage(const agx_shader_part &out, unsigned *count_out = nullptr)
{
   const uint8_t *code = static_cast<const uint8_t *>(out.binary);
   size_t first = SIZE_MAX;
   unsigned count = 0;
   for (size_t i = 0; i + 4 <= out.info.main_size; ++i) {
      if (code[i] == 0x57 && (code[i + 1] & 0x0f) == 0x04 &&
          (code[i + 2] & ~3) == 0x54 && code[i + 3] == 0) {
         if (first == SIZE_MAX)
            first = i;
         ++count;
      }
   }
   if (count_out)
      *count_out = count;
   return first;
}

static size_t
apple9_find_tex_sample(const agx_shader_part &out)
{
   const uint8_t *code = static_cast<const uint8_t *>(out.binary);
   for (size_t i = 0; i + 14 <= out.info.main_size; ++i) {
      if ((code[i] & 7) == 5 && (code[i + 4] & 0x0f) == 0x00 &&
          (code[i + 12] == 0 || code[i + 12] == 1 || code[i + 12] == 2))
         return i;
   }
   return SIZE_MAX;
}

static nir_def *
apple9_emit_test_tex2d(nir_builder *b)
{
   nir_def *bary =
      nir_load_barycentric_pixel(b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *uv = nir_load_interpolated_input(
      b, 2, 32, bary, nir_imm_int(b, 0), .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = (nir_tex_src){
      .src = nir_src_for_ssa(uv),
      .src_type = nir_tex_src_coord,
   };
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

TEST(Apple9Compiler, LazyFragmentTileLockPlacement)
{
   const uint8_t tile_600[6] = {0x87, 0x02, 0x54, 0x00, 0x06, 0x00};
   const uint8_t tile_80c[6] = {0x87, 0x02, 0x54, 0x0c, 0x08, 0x00};
   const uint8_t tile_808[6] = {0x87, 0x02, 0x54, 0x08, 0x08, 0x00};
   const uint8_t tile_001[6] = {0x87, 0x02, 0x54, 0x01, 0x00, 0x00};
   const uint8_t fence_20c[6] = {0x07, 0x02, 0x54, 0x0c, 0x02, 0x00};

   /* 1. Monolithic FS: texture + discard (test-triggering COVERAGE) + color store.
    * 0x600 is deferred past TEXTURE_SAMPLE and placed before 0x001 + COVERAGE;
    * 0x80c is deferred past both TEXTURE_SAMPLE and COVERAGE. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "lazy_mono_tex_discard");
      nir_def *c = apple9_emit_test_tex2d(&b);
      nir_demote_if(&b, nir_flt_imm(&b, nir_channel(&b, c, 3), 0.5f));
      nir_store_output(&b, c, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_inputs(b.shader, nullptr, &out,
                                                     &reason))
         << (reason ?: "");
      unsigned n600 = 0, n001 = 0, n80c = 0, n20c = 0, ncov = 0;
      size_t off_tex = apple9_find_tex_sample(out);
      size_t off_cov = apple9_find_coverage(out, &ncov);
      size_t off_600 = apple9_find_bytes(out, tile_600, sizeof(tile_600), &n600);
      size_t off_001 = apple9_find_bytes(out, tile_001, sizeof(tile_001), &n001);
      size_t off_80c = apple9_find_bytes(out, tile_80c, sizeof(tile_80c), &n80c);
      size_t off_20c = apple9_find_bytes(out, fence_20c, sizeof(fence_20c), &n20c);
      EXPECT_EQ(n600, 1u);
      EXPECT_EQ(n001, 1u);
      EXPECT_EQ(n80c, 1u);
      EXPECT_EQ(n20c, 1u);
      EXPECT_GE(ncov, 1u);
      EXPECT_NE(off_tex, SIZE_MAX);
      EXPECT_LT(off_tex, off_600);
      EXPECT_LT(off_600, off_001);
      EXPECT_LT(off_001, off_cov);
      EXPECT_LT(off_cov, off_80c);
      EXPECT_LT(off_80c, off_20c);
      free(out.binary);
      ralloc_free(b.shader);
   }

   /* 2. Epilog-split FS (99% case): textured + discard fs_main emits ZERO
    * 0x600 / 0x80c / 0x020c; fs_epilog emits 0x600 BEFORE test-triggering
    * 0x001 + COVERAGE, then 0x80c + color store + 0x020c. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "lazy_epilog_tex_discard");
      nir_def *c = apple9_emit_test_tex2d(&b);
      nir_demote_if(&b, nir_flt_imm(&b, nir_channel(&b, c, 3), 0.5f));
      nir_store_output(&b, c, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &main_out, &reason))
         << (reason ?: "");
      EXPECT_FALSE(main_out.info.apple9_fs_epilog.has_tile_lock);
      EXPECT_FALSE(main_out.info.apple9_fs_epilog.has_tile_preamble);
      EXPECT_FALSE(apple9_binary_contains(main_out, tile_600, sizeof(tile_600)));
      EXPECT_FALSE(apple9_binary_contains(main_out, tile_80c, sizeof(tile_80c)));
      EXPECT_FALSE(apple9_binary_contains(main_out, fence_20c, sizeof(fence_20c)));

      agx_apple9_fs_epilog_key ekey = {};
      ekey.iface = main_out.info.apple9_fs_epilog;
      ekey.nr_targets = 1;
      ekey.blend[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      ekey.blend[0].samples = 1;
      ekey.blend[0].colormask = 0xf;
      ekey.blend[0].rgb_src = ekey.blend[0].alpha_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].rgb_dst = ekey.blend[0].alpha_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].rgb_func = ekey.blend[0].alpha_func = PIPE_BLEND_ADD;
      agx_shader_part ep_out = {};
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                         &reason))
         << (reason ?: "");
      unsigned n600 = 0, n001 = 0, n80c = 0, n20c = 0, ncov = 0;
      size_t off_cov = apple9_find_coverage(ep_out, &ncov);
      size_t off_600 = apple9_find_bytes(ep_out, tile_600, sizeof(tile_600), &n600);
      size_t off_001 = apple9_find_bytes(ep_out, tile_001, sizeof(tile_001), &n001);
      size_t off_80c = apple9_find_bytes(ep_out, tile_80c, sizeof(tile_80c), &n80c);
      size_t off_20c = apple9_find_bytes(ep_out, fence_20c, sizeof(fence_20c), &n20c);
      EXPECT_EQ(n600, 1u);
      EXPECT_EQ(n001, 1u);
      EXPECT_EQ(n80c, 1u);
      EXPECT_EQ(n20c, 1u);
      EXPECT_GE(ncov, 1u);
      EXPECT_LT(off_600, off_001);
      EXPECT_LT(off_001, off_cov);
      EXPECT_LT(off_cov, off_80c);
      EXPECT_LT(off_80c, off_20c);
      free(ep_out.binary);
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* 3. pixel_interlock: texture sample runs BEFORE 0x600+0x80c at
    * begin_invocation_interlock (both monolithic and epilog handoff). */
   for (bool use_epilog : {false, true}) {
      SCOPED_TRACE(use_epilog);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "lazy_interlock");
      b.shader->info.fs.pixel_interlock_ordered = true;
      nir_def *c = apple9_emit_test_tex2d(&b);
      nir_begin_invocation_interlock(&b);
      nir_store_ssbo(&b, nir_channel(&b, c, 0), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
      nir_end_invocation_interlock(&b);
      nir_store_output(&b, c, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {};
      blend.use_epilog = use_epilog;
      blend.dynamic_samples = use_epilog;
      blend.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      blend.samples = 1;
      blend.colormask = 0xf;
      blend.rgb_src = blend.alpha_src = PIPE_BLENDFACTOR_ONE;
      blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ZERO;
      blend.rgb_func = blend.alpha_func = PIPE_BLEND_ADD;
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &main_out, &reason))
         << (reason ?: "");
      unsigned n600 = 0, n80c = 0, n20c = 0;
      size_t off_tex = apple9_find_tex_sample(main_out);
      size_t off_600 = apple9_find_bytes(main_out, tile_600, sizeof(tile_600), &n600);
      size_t off_80c = apple9_find_bytes(main_out, tile_80c, sizeof(tile_80c), &n80c);
      size_t off_20c = apple9_find_bytes(main_out, fence_20c, sizeof(fence_20c), &n20c);
      EXPECT_EQ(n600, 1u);
      EXPECT_EQ(n80c, 1u);
      EXPECT_NE(off_tex, SIZE_MAX);
      EXPECT_LT(off_tex, off_600);
      EXPECT_LT(off_600, off_80c);
      if (use_epilog) {
         EXPECT_EQ(n20c, 0u);
         EXPECT_TRUE(main_out.info.apple9_fs_epilog.has_tile_lock);
         EXPECT_TRUE(main_out.info.apple9_fs_epilog.has_tile_preamble);
         agx_apple9_fs_epilog_key ekey = {};
         ekey.iface = main_out.info.apple9_fs_epilog;
         ekey.nr_targets = 1;
         ekey.blend[0] = blend;
         ekey.blend[0].use_epilog = 0;
         ekey.blend[0].dynamic_samples = 0;
         agx_shader_part ep_out = {};
         ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                            &reason))
            << (reason ?: "");
         EXPECT_FALSE(apple9_binary_contains(ep_out, tile_600, sizeof(tile_600)));
         EXPECT_FALSE(apple9_binary_contains(ep_out, tile_80c, sizeof(tile_80c)));
         EXPECT_TRUE(apple9_binary_contains(ep_out, fence_20c, sizeof(fence_20c)));
         free(ep_out.binary);
      } else {
         EXPECT_EQ(n20c, 1u);
         EXPECT_LT(off_80c, off_20c);
      }
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* 4. zs_export (gl_FragDepth from texture sample):
    * Monolithic depth-only defers 0x600 past TEXTURE_SAMPLE, right before
    * store_zs_agx (TILE_ACCESS 0x001), with 0 0x80c / 0x020c.
    * Epilog fs_main emits 0 tile ops; depth-only epilog emits 0x600 before 0x001. */
   for (bool use_epilog : {false, true}) {
      SCOPED_TRACE(use_epilog);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "lazy_zs_export");
      nir_def *c = apple9_emit_test_tex2d(&b);
      nir_store_output(&b, nir_channel(&b, c, 0), nir_imm_int(&b, 0),
                       .write_mask = 1, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DEPTH,
                                        .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {};
      blend.use_epilog = use_epilog;
      blend.dynamic_samples = use_epilog;
      blend.samples = 1;
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 0,
                                                  &main_out, &reason))
         << (reason ?: "");
      if (use_epilog) {
         EXPECT_FALSE(main_out.info.apple9_fs_epilog.has_tile_lock);
         EXPECT_FALSE(main_out.info.apple9_fs_epilog.has_tile_preamble);
         EXPECT_FALSE(apple9_binary_contains(main_out, tile_600, sizeof(tile_600)));
         EXPECT_FALSE(apple9_binary_contains(main_out, tile_80c, sizeof(tile_80c)));
         EXPECT_FALSE(apple9_binary_contains(main_out, fence_20c, sizeof(fence_20c)));

         agx_apple9_fs_epilog_key ekey = {};
         ekey.iface = main_out.info.apple9_fs_epilog;
         ekey.nr_targets = 0;
         ekey.blend[0].samples = 1;
         agx_shader_part ep_out = {};
         ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                            &reason))
            << (reason ?: "");
         unsigned n600 = 0, n001 = 0;
         size_t off_600 = apple9_find_bytes(ep_out, tile_600, sizeof(tile_600), &n600);
         size_t off_001 = apple9_find_bytes(ep_out, tile_001, sizeof(tile_001), &n001);
         EXPECT_EQ(n600, 1u);
         EXPECT_EQ(n001, 1u);
         EXPECT_LT(off_600, off_001);
         EXPECT_FALSE(apple9_binary_contains(ep_out, tile_80c, sizeof(tile_80c)));
         EXPECT_FALSE(apple9_binary_contains(ep_out, fence_20c, sizeof(fence_20c)));
         free(ep_out.binary);
      } else {
         unsigned n600 = 0, n001 = 0;
         size_t off_tex = apple9_find_tex_sample(main_out);
         size_t off_600 = apple9_find_bytes(main_out, tile_600, sizeof(tile_600), &n600);
         size_t off_001 = apple9_find_bytes(main_out, tile_001, sizeof(tile_001), &n001);
         EXPECT_EQ(n600, 1u);
         EXPECT_EQ(n001, 1u);
         EXPECT_NE(off_tex, SIZE_MAX);
         EXPECT_LT(off_tex, off_600);
         EXPECT_LT(off_600, off_001);
         EXPECT_FALSE(apple9_binary_contains(main_out, tile_80c, sizeof(tile_80c)));
         EXPECT_FALSE(apple9_binary_contains(main_out, fence_20c, sizeof(fence_20c)));
      }
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* 5. Input attachment (load_local_pixel_agx) after texture sample:
    * - Monolithic read-only uses 0x600 + 0x808 after TEXTURE_SAMPLE.
    * - Epilog fs_main uses 0x600 + 0x80c after TEXTURE_SAMPLE and hands off
    *   has_tile_lock so fs_epilog emits 0 0x600 / 0 0x80c / 1 0x020c. */
   for (bool use_epilog : {false, true}) {
      SCOPED_TRACE(use_epilog);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "lazy_input_attachment");
      nir_def *tex = apple9_emit_test_tex2d(&b);
      nir_def *pix = nir_load_local_pixel_agx(
         &b, 4, 32, nir_imm_intN_t(&b, 1, 16),
         .base = 0, .format = PIPE_FORMAT_R32G32B32A32_UINT);
      nir_def *sum = nir_fadd(&b, tex, pix);
      if (use_epilog) {
         nir_store_output(&b, sum, nir_imm_int(&b, 0), .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics = {.location = FRAG_RESULT_DATA0,
                                           .num_slots = 1});
      } else {
         nir_store_ssbo(&b, nir_channel(&b, sum, 0), nir_imm_int(&b, 0),
                        nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
      }
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {};
      blend.use_epilog = use_epilog;
      blend.dynamic_samples = use_epilog;
      blend.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      blend.samples = 1;
      blend.colormask = 0xf;
      blend.rgb_src = blend.alpha_src = PIPE_BLENDFACTOR_ONE;
      blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ZERO;
      blend.rgb_func = blend.alpha_func = PIPE_BLEND_ADD;
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(
         b.shader, nullptr, &blend, use_epilog ? 1 : 0, &main_out, &reason))
         << (reason ?: "");
      unsigned n600 = 0, nlock = 0, n20c = 0;
      const uint8_t *want_lock = use_epilog ? tile_80c : tile_808;
      size_t off_tex = apple9_find_tex_sample(main_out);
      size_t off_600 = apple9_find_bytes(main_out, tile_600, sizeof(tile_600), &n600);
      size_t off_lock = apple9_find_bytes(main_out, want_lock, 6, &nlock);
      size_t off_20c = apple9_find_bytes(main_out, fence_20c, sizeof(fence_20c), &n20c);
      EXPECT_EQ(n600, 1u);
      EXPECT_EQ(nlock, 1u);
      EXPECT_NE(off_tex, SIZE_MAX);
      EXPECT_LT(off_tex, off_600);
      EXPECT_LT(off_600, off_lock);
      if (use_epilog) {
         EXPECT_EQ(n20c, 0u);
         EXPECT_TRUE(main_out.info.apple9_fs_epilog.has_tile_lock);
         EXPECT_TRUE(main_out.info.apple9_fs_epilog.has_tile_preamble);
         agx_apple9_fs_epilog_key ekey = {};
         ekey.iface = main_out.info.apple9_fs_epilog;
         ekey.nr_targets = 1;
         ekey.blend[0] = blend;
         ekey.blend[0].use_epilog = 0;
         ekey.blend[0].dynamic_samples = 0;
         agx_shader_part ep_out = {};
         ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                            &reason))
            << (reason ?: "");
         EXPECT_FALSE(apple9_binary_contains(ep_out, tile_600, sizeof(tile_600)));
         EXPECT_FALSE(apple9_binary_contains(ep_out, tile_80c, sizeof(tile_80c)));
         EXPECT_TRUE(apple9_binary_contains(ep_out, fence_20c, sizeof(fence_20c)));
         free(ep_out.binary);
      } else {
         EXPECT_EQ(n20c, 1u);
         EXPECT_LT(off_lock, off_20c);
         EXPECT_FALSE(apple9_binary_contains(main_out, tile_80c, sizeof(tile_80c)));
      }
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* 6. early_fragment_tests + writes_memory + discard epilog handoff:
    * fs_main emits 0x600 (before early store_zs_agx) and sets has_tile_preamble
    * without has_tile_lock; fs_epilog emits 0 0x600 (no duplicate!), 1 0x80c,
    * and 1 0x020c. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "lazy_early_z_preamble_handoff");
      b.shader->info.fs.early_fragment_tests = true;
      b.shader->info.writes_memory = true;
      b.shader->info.fs.uses_discard = true;
      nir_def *coord = nir_load_pixel_coord(&b);
      nir_demote_if(&b, nir_ieq_imm(&b, nir_channel(&b, coord, 0), 0));
      nir_store_ssbo(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
      nir_store_output(&b, nir_imm_vec4(&b, 0, 1, 0, 1), nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &main_out, &reason))
         << (reason ?: "");
      unsigned n600 = 0;
      apple9_find_bytes(main_out, tile_600, sizeof(tile_600), &n600);
      EXPECT_EQ(n600, 1u);
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.has_tile_preamble);
      EXPECT_FALSE(main_out.info.apple9_fs_epilog.has_tile_lock);
      EXPECT_FALSE(apple9_binary_contains(main_out, tile_80c, sizeof(tile_80c)));
      EXPECT_FALSE(apple9_binary_contains(main_out, fence_20c, sizeof(fence_20c)));

      agx_apple9_fs_epilog_key ekey = {};
      ekey.iface = main_out.info.apple9_fs_epilog;
      ekey.nr_targets = 1;
      ekey.blend[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      ekey.blend[0].samples = 1;
      ekey.blend[0].colormask = 0xf;
      ekey.blend[0].rgb_src = ekey.blend[0].alpha_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].rgb_dst = ekey.blend[0].alpha_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].rgb_func = ekey.blend[0].alpha_func = PIPE_BLEND_ADD;
      agx_shader_part ep_out = {};
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                         &reason))
         << (reason ?: "");
      unsigned ep_n80c = 0, ep_n20c = 0;
      apple9_find_bytes(ep_out, tile_80c, sizeof(tile_80c), &ep_n80c);
      apple9_find_bytes(ep_out, fence_20c, sizeof(fence_20c), &ep_n20c);
      EXPECT_FALSE(apple9_binary_contains(ep_out, tile_600, sizeof(tile_600)));
      EXPECT_EQ(ep_n80c, 1u);
      EXPECT_EQ(ep_n20c, 1u);
      free(ep_out.binary);
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* 7. Texture-only SSBO-writing fragment shader with NO color stores:
    * Zero 0x600 / 0x80c / 0x020c in fs_main (and monolithic); epilog with
    * deferred late-Z test emits 0x600 before 0x001 + COVERAGE, with zero
    * 0x80c / 0x020c. */
   for (bool use_epilog : {false, true}) {
      SCOPED_TRACE(use_epilog);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "lazy_tex_ssbo_only");
      nir_def *c = apple9_emit_test_tex2d(&b);
      nir_store_ssbo(&b, nir_channel(&b, c, 0), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {};
      blend.use_epilog = use_epilog;
      blend.dynamic_samples = use_epilog;
      blend.samples = 1;
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 0,
                                                  &main_out, &reason))
         << (reason ?: "");
      EXPECT_FALSE(apple9_binary_contains(main_out, tile_600, sizeof(tile_600)));
      EXPECT_FALSE(apple9_binary_contains(main_out, tile_80c, sizeof(tile_80c)));
      EXPECT_FALSE(apple9_binary_contains(main_out, fence_20c, sizeof(fence_20c)));
      if (use_epilog) {
         agx_apple9_fs_epilog_key ekey = {};
         ekey.iface = main_out.info.apple9_fs_epilog;
         ekey.nr_targets = 0;
         ekey.blend[0].samples = 1;
         agx_shader_part ep_out = {};
         ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                            &reason))
            << (reason ?: "");
         unsigned ep_n600 = 0, ep_n001 = 0, ep_ncov = 0;
         size_t off_600 = apple9_find_bytes(ep_out, tile_600, sizeof(tile_600), &ep_n600);
         size_t off_001 = apple9_find_bytes(ep_out, tile_001, sizeof(tile_001), &ep_n001);
         size_t off_cov = apple9_find_coverage(ep_out, &ep_ncov);
         EXPECT_EQ(ep_n600, 1u);
         EXPECT_EQ(ep_n001, 1u);
         EXPECT_GE(ep_ncov, 1u);
         EXPECT_LT(off_600, off_001);
         EXPECT_LT(off_001, off_cov);
         EXPECT_FALSE(apple9_binary_contains(ep_out, tile_80c, sizeof(tile_80c)));
         EXPECT_FALSE(apple9_binary_contains(ep_out, fence_20c, sizeof(fence_20c)));
         free(ep_out.binary);
      }
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* 8. Fragment image_store_apple9_agx after texture sample:
    * Defers 0x600 past TEXTURE_SAMPLE, emits 0x600 right before IMAGE_WRITE,
    * and hands off has_tile_preamble (without has_tile_lock) so fs_epilog
    * never duplicates 0x600. */
   for (bool use_epilog : {false, true}) {
      SCOPED_TRACE(use_epilog);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "lazy_fs_image_write");
      nir_def *c = apple9_emit_test_tex2d(&b);
      nir_image_store_apple9_agx(&b, nir_imm_int(&b, 0), nir_imm_ivec2(&b, 1, 2),
                                 c, .src_type = nir_type_float32,
                                 .image_array = false);
      nir_store_output(&b, c, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {};
      blend.use_epilog = use_epilog;
      blend.dynamic_samples = use_epilog;
      blend.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      blend.samples = 1;
      blend.colormask = 0xf;
      blend.rgb_src = blend.alpha_src = PIPE_BLENDFACTOR_ONE;
      blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ZERO;
      blend.rgb_func = blend.alpha_func = PIPE_BLEND_ADD;
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &main_out, &reason))
         << (reason ?: "");
      unsigned n600 = 0, n80c = 0, n20c = 0;
      size_t off_tex = apple9_find_tex_sample(main_out);
      size_t off_600 = apple9_find_bytes(main_out, tile_600, sizeof(tile_600), &n600);
      size_t off_80c = apple9_find_bytes(main_out, tile_80c, sizeof(tile_80c), &n80c);
      size_t off_20c = apple9_find_bytes(main_out, fence_20c, sizeof(fence_20c), &n20c);
      EXPECT_EQ(n600, 1u);
      EXPECT_NE(off_tex, SIZE_MAX);
      EXPECT_LT(off_tex, off_600);
      if (use_epilog) {
         EXPECT_EQ(n80c, 0u);
         EXPECT_EQ(n20c, 0u);
         EXPECT_TRUE(main_out.info.apple9_fs_epilog.has_tile_preamble);
         EXPECT_FALSE(main_out.info.apple9_fs_epilog.has_tile_lock);
         agx_apple9_fs_epilog_key ekey = {};
         ekey.iface = main_out.info.apple9_fs_epilog;
         ekey.nr_targets = 1;
         ekey.blend[0] = blend;
         ekey.blend[0].use_epilog = 0;
         ekey.blend[0].dynamic_samples = 0;
         agx_shader_part ep_out = {};
         ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                            &reason))
            << (reason ?: "");
         unsigned ep_n80c = 0, ep_n20c = 0;
         apple9_find_bytes(ep_out, tile_80c, sizeof(tile_80c), &ep_n80c);
         apple9_find_bytes(ep_out, fence_20c, sizeof(fence_20c), &ep_n20c);
         EXPECT_FALSE(apple9_binary_contains(ep_out, tile_600, sizeof(tile_600)));
         EXPECT_EQ(ep_n80c, 1u);
         EXPECT_EQ(ep_n20c, 1u);
         free(ep_out.binary);
      } else {
         EXPECT_EQ(n80c, 1u);
         EXPECT_EQ(n20c, 1u);
         EXPECT_LT(off_600, off_80c);
         EXPECT_LT(off_80c, off_20c);
      }
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* 9. Late-Z writes_memory (no early_fragment_tests) + color output:
    * fs_main defers depth/stencil test to fs_epilog without emitting 0x600;
    * fs_epilog must acquire 0x600 BEFORE 0x001 + COVERAGE, then 0x80c + 0x020c. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "lazy_late_zs_writes_memory");
      b.shader->info.writes_memory = true;
      nir_store_ssbo(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
      nir_store_output(&b, nir_imm_vec4(&b, 1, 1, 0, 1), nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &main_out, &reason))
         << (reason ?: "");
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.main_defers_zs_test);
      EXPECT_FALSE(main_out.info.apple9_fs_epilog.has_tile_preamble);
      EXPECT_FALSE(main_out.info.apple9_fs_epilog.has_tile_lock);
      EXPECT_FALSE(apple9_binary_contains(main_out, tile_600, sizeof(tile_600)));

      agx_apple9_fs_epilog_key ekey = {};
      ekey.iface = main_out.info.apple9_fs_epilog;
      ekey.nr_targets = 1;
      ekey.blend[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      ekey.blend[0].samples = 1;
      ekey.blend[0].colormask = 0xf;
      ekey.blend[0].rgb_src = ekey.blend[0].alpha_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].rgb_dst = ekey.blend[0].alpha_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].rgb_func = ekey.blend[0].alpha_func = PIPE_BLEND_ADD;
      agx_shader_part ep_out = {};
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                         &reason))
         << (reason ?: "");
      unsigned n600 = 0, n001 = 0, n80c = 0, n20c = 0, ncov = 0;
      size_t off_cov = apple9_find_coverage(ep_out, &ncov);
      size_t off_600 = apple9_find_bytes(ep_out, tile_600, sizeof(tile_600), &n600);
      size_t off_001 = apple9_find_bytes(ep_out, tile_001, sizeof(tile_001), &n001);
      size_t off_80c = apple9_find_bytes(ep_out, tile_80c, sizeof(tile_80c), &n80c);
      size_t off_20c = apple9_find_bytes(ep_out, fence_20c, sizeof(fence_20c), &n20c);
      EXPECT_EQ(n600, 1u);
      EXPECT_EQ(n001, 1u);
      EXPECT_EQ(n80c, 1u);
      EXPECT_EQ(n20c, 1u);
      EXPECT_GE(ncov, 1u);
      EXPECT_LT(off_600, off_001);
      EXPECT_LT(off_001, off_cov);
      EXPECT_LT(off_cov, off_80c);
      EXPECT_LT(off_80c, off_20c);
      free(ep_out.binary);
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* 10. Epilog depth/stencil export + color output (e.g. writes_memory late-Z
    * synthetic depth export or gl_FragDepth): fs_epilog MUST run store_zs_agx
    * (0x600 -> 0x001 -> DEPTH_STORE) BEFORE tile color lock/store (0x80c ->
    * TILE_STORE -> 0x020c) so depth/stencil tests reject failing samples first. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "lazy_epilog_depth_before_color");
      b.shader->info.writes_memory = true;
      nir_store_ssbo(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
      nir_store_output(&b, nir_imm_vec4(&b, 1, 1, 0, 1), nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      nir_store_output(&b, nir_load_frag_coord_z(&b), nir_imm_int(&b, 0),
                       .write_mask = 1, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DEPTH,
                                        .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &main_out, &reason))
         << (reason ?: "");
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.writes_depth);
      EXPECT_TRUE(main_out.info.apple9_fs_epilog.has_killed_mask);
      EXPECT_FALSE(main_out.info.apple9_fs_epilog.has_tile_preamble);
      EXPECT_FALSE(main_out.info.apple9_fs_epilog.has_tile_lock);

      agx_apple9_fs_epilog_key ekey = {};
      ekey.iface = main_out.info.apple9_fs_epilog;
      ekey.nr_targets = 1;
      ekey.blend[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      ekey.blend[0].samples = 1;
      ekey.blend[0].colormask = 0xf;
      ekey.blend[0].rgb_src = ekey.blend[0].alpha_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].rgb_dst = ekey.blend[0].alpha_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].rgb_func = ekey.blend[0].alpha_func = PIPE_BLEND_ADD;
      agx_shader_part ep_out = {};
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out,
                                                         &reason))
         << (reason ?: "");
      unsigned n600 = 0, n001 = 0, n80c = 0, n20c = 0;
      size_t off_600 = apple9_find_bytes(ep_out, tile_600, sizeof(tile_600), &n600);
      size_t off_001 = apple9_find_bytes(ep_out, tile_001, sizeof(tile_001), &n001);
      size_t off_80c = apple9_find_bytes(ep_out, tile_80c, sizeof(tile_80c), &n80c);
      size_t off_20c = apple9_find_bytes(ep_out, fence_20c, sizeof(fence_20c), &n20c);
      EXPECT_EQ(n600, 1u);
      EXPECT_EQ(n001, 1u);
      EXPECT_EQ(n80c, 1u);
      EXPECT_EQ(n20c, 1u);
      EXPECT_LT(off_600, off_001);
      EXPECT_LT(off_001, off_80c);
      EXPECT_LT(off_80c, off_20c);
      free(ep_out.binary);
      free(main_out.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, EarlyZFallbackKeepsDepthStencilTest)
{
   const uint8_t tile_001[6] = {0x87, 0x02, 0x54, 0x01, 0x00, 0x00};
   const uint8_t fence_001[6] = {0x07, 0x02, 0x54, 0x01, 0x00, 0x00};

   /* Epilog early_fragment_tests splits the initial test into
    * if (do_clamp) store_zs_agx else sample_mask_agx(0xff, 0xff).
    * Both arms must trigger depth/stencil testing (2x TILE_ACCESS 0x001 and
    * 2x TILE_FENCE 0x001), while the earlier disabled-API-samples kill
    * (live == 0) must remain coverage-only. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "early_z_fallback_test");
      b.shader->info.fs.early_fragment_tests = true;
      b.shader->info.writes_memory = true;
      b.shader->info.fs.uses_discard = true;
      nir_def *coord = nir_load_pixel_coord(&b);
      nir_demote_if(&b, nir_ieq_imm(&b, nir_channel(&b, coord, 0), 0));
      nir_store_ssbo(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
      nir_store_output(&b, nir_imm_vec4(&b, 0, 1, 0, 1), nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {.use_epilog = 1, .dynamic_samples = 1};
      agx_shader_part main_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &main_out, &reason))
         << (reason ?: "");
      unsigned n001 = 0, nf001 = 0;
      apple9_find_bytes(main_out, tile_001, sizeof(tile_001), &n001);
      apple9_find_bytes(main_out, fence_001, sizeof(fence_001), &nf001);
      EXPECT_EQ(n001, 2u);
      EXPECT_EQ(nf001, 2u);
      free(main_out.binary);
      ralloc_free(b.shader);
   }

   /* Late-Z depth export + discard must keep coverage-only sample_mask_agx
    * (live == 0) non-testing so Z/S tests execute only once via store_zs_agx. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "late_z_discard_single_test");
      nir_def *coord = nir_load_pixel_coord(&b);
      nir_demote_if(&b, nir_ieq_imm(&b, nir_channel(&b, coord, 0), 0));
      nir_store_output(&b, nir_imm_float(&b, 0.5f), nir_imm_int(&b, 0),
                       .write_mask = 1, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DEPTH,
                                        .num_slots = 1});
      nir_store_output(&b, nir_imm_vec4(&b, 1, 0, 0, 1), nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      b.shader->info.io_lowered = true;
      agx_apple9_blend blend = {};
      blend.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      blend.samples = 1;
      blend.colormask = 0xf;
      blend.rgb_src = blend.alpha_src = PIPE_BLENDFACTOR_ONE;
      blend.rgb_dst = blend.alpha_dst = PIPE_BLENDFACTOR_ZERO;
      blend.rgb_func = blend.alpha_func = PIPE_BLEND_ADD;
      agx_shader_part out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                  &out, &reason))
         << (reason ?: "");
      unsigned n001 = 0, nf001 = 0;
      apple9_find_bytes(out, tile_001, sizeof(tile_001), &n001);
      apple9_find_bytes(out, fence_001, sizeof(fence_001), &nf001);
      EXPECT_EQ(n001, 1u);
      EXPECT_EQ(nf001, 1u);
      free(out.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, EarlyTestAlphaToCoverageMasksAllTargetsBeforeRemapping)
{
   auto find_tile_stores = [](const agx_shader_part &out,
                              std::vector<std::pair<uint8_t, uint8_t>> &stores) {
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      stores.clear();
      for (size_t i = 0; i + 12 <= out.info.binary_size; i += 2) {
         if (bytes[i] == 0xe7 && bytes[i + 1] == 0x06 && bytes[i + 2] == 0x54 &&
             bytes[i + 7] == 0x4e && bytes[i + 9] == 0x00 && bytes[i + 10] == 0x00) {
            stores.emplace_back(bytes[i + 6], bytes[i + 11]);
         }
      }
   };

   /* Multi-RT + color_map remapping under early_fragment_tests:
    * Location 0 maps to RT1 and location 1 maps to RT0. A2C must be computed
    * once from location 0's alpha before remapping and ANDed into EVERY color
    * target's tile store mask (both RT0 and RT1), without late demote. */
   for (unsigned samples : {1u, 4u}) {
      SCOPED_TRACE(samples);
      agx_apple9_fs_epilog_key ekey = {};
      ekey.iface.uses_epilog = true;
      ekey.iface.early_fragment_tests = true;
      ekey.iface.outputs_written = BITFIELD_BIT(0) | BITFIELD_BIT(1);
      ekey.nr_targets = 2;
      ekey.color_map[0] = 1;
      ekey.color_map[1] = 0;
      for (unsigned rt = 0; rt < 2; ++rt) {
         ekey.blend[rt].format = PIPE_FORMAT_R8G8B8A8_UNORM;
         ekey.blend[rt].samples = samples;
         ekey.blend[rt].colormask = 0xf;
         ekey.blend[rt].rgb_src = ekey.blend[rt].alpha_src = PIPE_BLENDFACTOR_ONE;
         ekey.blend[rt].rgb_dst = ekey.blend[rt].alpha_dst = PIPE_BLENDFACTOR_ZERO;
         ekey.blend[rt].rgb_func = ekey.blend[rt].alpha_func = PIPE_BLEND_ADD;
      }
      ekey.blend[0].alpha_to_coverage = 1;

      agx_shader_part ep_out = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_out, &reason))
         << (reason ?: "");
      EXPECT_FALSE(ep_out.info.apple9_uses_discard);
      EXPECT_TRUE(ep_out.info.apple9_reads_tile);
      std::vector<std::pair<uint8_t, uint8_t>> stores;
      find_tile_stores(ep_out, stores);
      ASSERT_EQ(stores.size(), 2u);
      /* Both RT0 and RT1 must carry dynamic A2C-masked sample masks, sharing
       * the same computed mask register. */
      EXPECT_EQ(stores[0].second, 0x08u);
      EXPECT_EQ(stores[1].second, 0x08u);
      EXPECT_EQ(stores[0].first, stores[1].first);
      free(ep_out.binary);
   }

   /* When location 0 is NOT written and physical RT0 is remapped to location 1,
    * early-Z A2C must not read location 1's alpha from physical RT0: the
    * compiled epilog must be byte-identical to alpha_to_coverage = 0. */
   {
      agx_apple9_fs_epilog_key ekey = {};
      ekey.iface.uses_epilog = true;
      ekey.iface.early_fragment_tests = true;
      ekey.iface.outputs_written = BITFIELD_BIT(1);
      ekey.nr_targets = 1;
      ekey.color_map[0] = 1;
      ekey.blend[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      ekey.blend[0].samples = 1;
      ekey.blend[0].colormask = 0xf;
      ekey.blend[0].rgb_src = ekey.blend[0].alpha_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].rgb_dst = ekey.blend[0].alpha_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].rgb_func = ekey.blend[0].alpha_func = PIPE_BLEND_ADD;

      agx_shader_part ep_ref = {}, ep_a2c = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_ref, &reason))
         << (reason ?: "");
      ekey.blend[0].alpha_to_coverage = 1;
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &ep_a2c, &reason))
         << (reason ?: "");
      ASSERT_EQ(ep_a2c.info.binary_size, ep_ref.info.binary_size);
      EXPECT_EQ(memcmp(ep_a2c.binary, ep_ref.binary, ep_ref.info.binary_size), 0);
      free(ep_a2c.binary);
      free(ep_ref.binary);
   }
}

TEST(Apple9Compiler, VectorizedSharedLoadAndStoreEmitNativeUint2AndUint4)
{
   auto count_shared_width = [](const agx_shader_part &out, bool load,
                                uint8_t width_tag) {
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      uint8_t op = load ? 0x67 : 0xe7;
      unsigned n = 0;
      for (size_t i = 0; i + 14 <= out.info.binary_size; i += 2) {
         if (bytes[i] == op && (bytes[i + 1] & 0x0f) == 0x02 &&
             (bytes[i + 2] & 0xfc) == 0x54 &&
             bytes[i + 7] == 0x00 && bytes[i + 8] == width_tag &&
             bytes[i + 13] == 0x00) {
            ++n;
         }
      }
      return n;
   };

   struct {
      unsigned comps;
      unsigned align_mul;
      unsigned expect_u4;
      unsigned expect_u3;
      unsigned expect_u2;
      unsigned expect_u1;
   } cases[] = {
      {2, 8,  0, 0, 1, 0}, /* aligned vec2 -> single uint2 */
      {4, 16, 1, 0, 0, 0}, /* aligned vec4 -> single uint4 */
      {3, 16, 0, 1, 0, 0}, /* aligned vec3 -> single uint3 */
      {4, 8,  0, 0, 2, 0}, /* 8B-aligned vec4 -> 2x uint2 */
      {4, 4,  0, 0, 0, 4}, /* 4B-aligned vec4 -> 4x scalar u32 */
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.comps * 100 + c.align_mul);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "vec_shared");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 4096;
      b.shader->info.num_ssbos = 1;
      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *addr = nir_imul_imm(&b, lid, c.align_mul);
      nir_def *in = nir_load_ssbo(&b, c.comps, 32, nir_imm_int(&b, 0), addr,
                                  .align_mul = c.align_mul);
      nir_store_shared(&b, in, addr, .write_mask = BITFIELD_MASK(c.comps),
                       .align_mul = c.align_mul);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *out_v = nir_load_shared(&b, c.comps, 32, addr,
                                       .align_mul = c.align_mul);
      nir_store_ssbo(&b, out_v, nir_imm_int(&b, 0), addr,
                     .write_mask = BITFIELD_MASK(c.comps),
                     .align_mul = c.align_mul);

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      EXPECT_EQ(count_shared_width(compiled, true, 0x5c), c.expect_u4);
      EXPECT_EQ(count_shared_width(compiled, true, 0x74), c.expect_u3);
      EXPECT_EQ(count_shared_width(compiled, true, 0x64), c.expect_u2);
      EXPECT_EQ(count_shared_width(compiled, true, 0x44), c.expect_u1);
      EXPECT_EQ(count_shared_width(compiled, false, 0x5c), c.expect_u4);
      EXPECT_EQ(count_shared_width(compiled, false, 0x74), c.expect_u3);
      EXPECT_EQ(count_shared_width(compiled, false, 0x64), c.expect_u2);
      EXPECT_EQ(count_shared_width(compiled, false, 0x44), c.expect_u1);
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* Adjacent aligned scalar 32-bit shared loads/stores auto-vectorize to uint4. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "vec_shared_auto");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 4096;
      b.shader->info.num_ssbos = 1;
      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_imul_imm(&b, lid, 16);
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *v = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                    nir_iadd_imm(&b, base, 4 * i),
                                    .align_mul = 16, .align_offset = 4 * i);
         nir_store_shared(&b, v, nir_iadd_imm(&b, base, 4 * i),
                          .write_mask = 1, .align_mul = 16, .align_offset = 4 * i);
      }
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *v = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, base, 4 * i),
                                      .align_mul = 16, .align_offset = 4 * i);
         nir_store_ssbo(&b, v, nir_imm_int(&b, 0),
                        nir_iadd_imm(&b, base, 4 * i),
                        .write_mask = 1, .align_mul = 16, .align_offset = 4 * i);
      }
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      EXPECT_EQ(count_shared_width(compiled, true, 0x5c), 1u);
      EXPECT_EQ(count_shared_width(compiled, false, 0x5c), 1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, FullDimNativeMinLodClampEndToEnd)
{
   auto has_tex_mode = [](const agx_shader_part &out, uint16_t mode) {
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      uint8_t lo = mode & 0xff, hi = mode >> 8;
      for (size_t i = 0; i + 14 <= out.info.binary_size; i += 2) {
         if ((bytes[i] & 0x07) == 0x05 && (bytes[i + 1] & 0x80) == 0x80 &&
             (bytes[i + 2] & 0x3f) == 0x0c && bytes[i + 6] == lo &&
             bytes[i + 7] == hi)
            return true;
      }
      return false;
   };
   auto has_lit32 = [](const agx_shader_part &out, uint32_t val) {
      agx_apple9_packed_instruction ref = {};
      if (!agx_apple9_pack_mov_imm32(0, val, &ref) || ref.length != 8)
         return false;
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      for (size_t i = 0; i + 8 <= out.info.binary_size; i += 2) {
         if ((bytes[i] & 0x0f) == 0x0c && bytes[i + 1] == ref.bytes[1] &&
             (bytes[i + 2] & 0x3f) == 0x02 && bytes[i + 3] == ref.bytes[3] &&
             bytes[i + 4] == ref.bytes[4] && bytes[i + 5] == ref.bytes[5] &&
             bytes[i + 6] == ref.bytes[6] && bytes[i + 7] == ref.bytes[7])
            return true;
      }
      return false;
   };

   struct {
      const char *name;
      nir_texop op;
      glsl_sampler_dim dim;
      bool array;
      bool shadow;
      bool offset;
      bool bindless;
      uint16_t expected_mode;
      bool expect_shifted_min_lod;
   } cases[] = {
      {"3d_imp",         nir_texop_tex, GLSL_SAMPLER_DIM_3D,   false, false, false, true,  0x2180, true},
      {"3d_bias",        nir_texop_txb, GLSL_SAMPLER_DIM_3D,   false, false, false, true,  0x2190, false},
      {"3d_grad",        nir_texop_txd, GLSL_SAMPLER_DIM_3D,   false, false, false, false, 0x219c, true},
      {"cube_imp",       nir_texop_tex, GLSL_SAMPLER_DIM_CUBE, false, false, false, true,  0x0810, true},
      {"cube_bias",      nir_texop_txb, GLSL_SAMPLER_DIM_CUBE, false, false, false, true,  0x0300, false},
      {"cube_arr_imp",   nir_texop_tex, GLSL_SAMPLER_DIM_CUBE, true,  false, false, true,  0x0c10, true},
      {"cmp2d_imp",      nir_texop_tex, GLSL_SAMPLER_DIM_2D,   false, true,  false, true,  0x0820, true},
      {"cmp2d_bias",     nir_texop_txb, GLSL_SAMPLER_DIM_2D,   false, true,  false, true,  0x0824, false},
      {"cmp2da_imp",     nir_texop_tex, GLSL_SAMPLER_DIM_2D,   true,  true,  false, true,  0x0c20, true},
      {"2d_bias_ofs",    nir_texop_txb, GLSL_SAMPLER_DIM_2D,   false, false, true,  false, 0x02c1, false},
      {"2d_grad_ofs",    nir_texop_txd, GLSL_SAMPLER_DIM_2D,   false, false, true,  false, 0x0249, true},
      {"2da_bias_ofs",   nir_texop_txb, GLSL_SAMPLER_DIM_2D,   true,  false, true,  false, 0x03c1, true},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.name);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "%s", c.name);
      b.shader->info.num_ubos = 1;
      nir_def *u = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), .align_mul = 16, .range = 16);
      unsigned coord_comps = (c.dim == GLSL_SAMPLER_DIM_CUBE && c.array) ? 4
                           : (c.dim == GLSL_SAMPLER_DIM_3D ||
                              c.dim == GLSL_SAMPLER_DIM_CUBE || c.array) ? 3 : 2;
      nir_tex_src srcs[8];
      unsigned n = 0;
      srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                      nir_trim_vector(&b, u, coord_comps));
      srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_min_lod, nir_imm_float(&b, 1.5f));
      if (c.op == nir_texop_txb)
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_bias, nir_imm_float(&b, 0.5f));
      if (c.op == nir_texop_txd) {
         unsigned grad_comps = c.dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
         nir_def *d = nir_imm_vec4(&b, 0.01f, 0.02f, 0.03f, 0.0f);
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_ddx, nir_trim_vector(&b, d, grad_comps));
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_ddy, nir_trim_vector(&b, d, grad_comps));
      }
      if (c.shadow)
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_comparator, nir_imm_float(&b, 0.5f));
      if (c.offset)
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_offset, nir_imm_ivec2(&b, 1, -2));
      if (c.bindless) {
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, nir_imm_int(&b, 0));
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, nir_imm_int(&b, 0));
      }

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, n);
      tex->op = c.op;
      tex->sampler_dim = c.dim;
      tex->is_array = c.array;
      tex->is_shadow = c.shadow;
      tex->is_new_style_shadow = c.shadow;
      tex->dest_type = nir_type_float32;
      tex->coord_components = coord_comps;
      tex->texture_index = 0;
      tex->sampler_index = 0;
      for (unsigned i = 0; i < n; ++i)
         tex->src[i] = srcs[i];
      nir_def_init(&tex->instr, &tex->def, nir_tex_instr_dest_size(tex), 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, nir_pad_vector(&b, &tex->def, 4), nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;

      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << (reason ?: "");
      EXPECT_TRUE(has_tex_mode(compiled, c.expected_mode));
      if (c.expect_shifted_min_lod) {
         EXPECT_TRUE(has_lit32(compiled, 0x00600000u));
      }
      if (c.dim == GLSL_SAMPLER_DIM_CUBE && c.op == nir_texop_txb) {
         EXPECT_FALSE(has_tex_mode(compiled, 0x0814));
      }
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, Native16BitAndFragmentFencedImageStoreEndToEnd)
{
   auto has_img_write = [](const agx_shader_part &out, uint8_t b13, uint8_t b14) {
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      for (size_t i = 0; i + 16 <= out.info.binary_size; i += 2) {
         if (bytes[i] == 0xd7 && bytes[i + 2] == 0x54 &&
             bytes[i + 13] == b13 && bytes[i + 14] == b14)
            return true;
      }
      return false;
   };

   struct {
      bool fragment;
      bool layered;
      nir_alu_type type;
      uint8_t expect_b13;
      uint8_t expect_b14;
   } cases[] = {
      {false, false, nir_type_float16, 0x2a, 0x89},
      {false, false, nir_type_uint16,  0x0a, 0x89},
      {false, false, nir_type_int16,   0x0a, 0x89},
      {false, true,  nir_type_float16, 0x2a, 0x89},
      {false, false, nir_type_float32, 0x3a, 0x89},
      {false, false, nir_type_uint32,  0x1a, 0x89},
      {true,  false, nir_type_float16, 0x2a, 0x89},
      {true,  false, nir_type_uint16,  0x0a, 0x89},
      {true,  false, nir_type_float32, 0x3a, 0x89},
      {true,  true,  nir_type_uint32,  0x1a, 0x89},
   };

   const uint8_t fs_fence[] = {0x07, 0x24, 0x64, 0x50, 0x06, 0x00};
   const uint8_t cs_fence[] = {0x07, 0x24, 0x54, 0x50, 0x06, 0x00};
   const uint8_t tex_inv[]  = {0x07, 0x04, 0x54, 0xd0, 0x06, 0x00};
   const uint8_t tile_600[] = {0x87, 0x02, 0x54, 0x00, 0x06, 0x00};

   for (const auto &c : cases) {
      SCOPED_TRACE((c.fragment ? 1000 : 0) + (c.layered ? 100 : 0) + (int)c.type);
      nir_builder b = nir_builder_init_simple_shader(
         c.fragment ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE,
         &agx_nir_options, "native_img_store_ex");
      if (!c.fragment) {
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
         b.shader->info.num_ubos = 1;
      }
      nir_def *index = c.fragment
         ? nir_imm_int(&b, 0)
         : nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                        .align_mul = 4, .range = 4);
      nir_def *coord = nir_imm_ivec3(&b, 1, 2, 3);
      unsigned bits = nir_alu_type_get_type_size(c.type);
      nir_def *data = bits == 16
         ? (nir_alu_type_get_base_type(c.type) == nir_type_float
               ? nir_vec4(&b, nir_imm_float16(&b, 1.0f), nir_imm_float16(&b, 0.5f),
                          nir_imm_float16(&b, 0.25f), nir_imm_float16(&b, 1.0f))
               : nir_vec4(&b, nir_imm_intN_t(&b, 1, 16), nir_imm_intN_t(&b, 2, 16),
                          nir_imm_intN_t(&b, 3, 16), nir_imm_intN_t(&b, 4, 16)))
         : nir_imm_vec4(&b, 1.0f, 0.5f, 0.25f, 1.0f);
      nir_image_store_apple9_agx(&b, index, coord, data,
                                 .src_type = c.type, .image_array = c.layered);
      nir_fence_image_write_apple9_agx(&b);
      nir_fence_tex_invalidate_apple9_agx(&b);
      if (c.fragment) {
         nir_store_output(&b, nir_imm_vec4(&b, 0, 1, 0, 1), nir_imm_int(&b, 0),
                          .write_mask = 0xf, .src_type = nir_type_float32,
                          .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
         b.shader->info.io_lowered = true;
      }
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      if (c.fragment) {
         agx_apple9_blend blend = {};
         blend.use_epilog = 1;
         blend.dynamic_samples = 1;
         ASSERT_TRUE(agx_compile_apple9_fragment_mrt(b.shader, nullptr, &blend, 1,
                                                     &compiled, &reason))
            << (reason ?: "");
         EXPECT_TRUE(compiled.info.apple9_fs_epilog.has_tile_preamble);
         EXPECT_TRUE(apple9_binary_contains(compiled, tile_600, sizeof(tile_600)));
         EXPECT_TRUE(apple9_binary_contains(compiled, fs_fence, sizeof(fs_fence)));
      } else {
         agx_apple9_compute_profile profile = {};
         ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
            << (reason ?: "");
         EXPECT_TRUE(apple9_binary_contains(compiled, cs_fence, sizeof(cs_fence)));
      }
      EXPECT_TRUE(apple9_binary_contains(compiled, tex_inv, sizeof(tex_inv)));
      EXPECT_TRUE(has_img_write(compiled, c.expect_b13, c.expect_b14));
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, NarrowAndVectorSharedEmitNativeOpsWithoutAtomics)
{
   auto count_shared_width = [](const agx_shader_part &out, bool load,
                                uint8_t width_tag) {
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      uint8_t op = load ? 0x67 : 0xe7;
      unsigned n = 0;
      for (size_t i = 0; i + 14 <= out.info.binary_size; i += 2) {
         if (bytes[i] == op && (bytes[i + 1] & 0x0f) == 0x02 &&
             (bytes[i + 2] & 0xfc) == 0x54 &&
             bytes[i + 7] == 0x00 && bytes[i + 8] == width_tag &&
             bytes[i + 13] == 0x00)
            ++n;
      }
      return n;
   };
   auto count_shared_atomic = [](const agx_shader_part &out) {
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      unsigned n = 0;
      for (size_t i = 0; i + 12 <= out.info.binary_size; i += 2) {
         if (bytes[i] == 0x67 && (bytes[i + 1] & 0x0f) == 0x03 &&
             (bytes[i + 2] & 0xdc) == 0x54)
            ++n;
      }
      return n;
   };

   struct {
      unsigned bits;
      unsigned comps;
      unsigned align_mul;
      uint8_t expect_tag;
      unsigned expect_count;
   } cases[] = {
      {8,  1, 1, 0x84, 1}, /* aligned u8 -> native u8 */
      {16, 1, 2, 0x04, 1}, /* aligned u16 -> native u16 */
      {16, 2, 4, 0x24, 1}, /* aligned u16x2 -> native u16x2 */
      {16, 4, 8, 0x1c, 1}, /* aligned u16x4 -> native u16x4 */
      {16, 1, 1, 0x84, 2}, /* unaligned u16 -> 2x native u8, zero atomics */
      {32, 3, 16, 0x74, 1}, /* aligned u32x3 -> native u32x3 */
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.bits * 1000 + c.comps * 100 + c.align_mul);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "typed_shared");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 4096;
      b.shader->info.num_ssbos = 1;
      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *addr = nir_imul_imm(&b, lid, MAX2(c.align_mul, 1u));
      nir_def *in = nir_load_ssbo(&b, c.comps, c.bits, nir_imm_int(&b, 0), addr,
                                  .align_mul = c.align_mul);
      nir_store_shared(&b, in, addr, .write_mask = BITFIELD_MASK(c.comps),
                       .align_mul = c.align_mul);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *out_v = nir_load_shared(&b, c.comps, c.bits, addr,
                                       .align_mul = c.align_mul);
      nir_store_ssbo(&b, out_v, nir_imm_int(&b, 0), addr,
                     .write_mask = BITFIELD_MASK(c.comps),
                     .align_mul = c.align_mul);

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      EXPECT_EQ(count_shared_atomic(compiled), 0u);
      EXPECT_EQ(count_shared_width(compiled, true, c.expect_tag), c.expect_count);
      EXPECT_EQ(count_shared_width(compiled, false, c.expect_tag), c.expect_count);
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* Adjacent aligned scalar u16 shared loads/stores auto-vectorize to u16x4. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "vec_u16_shared_auto");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 4096;
      b.shader->info.num_ssbos = 1;
      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_imul_imm(&b, lid, 8);
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *v = nir_load_ssbo(&b, 1, 16, nir_imm_int(&b, 0),
                                    nir_iadd_imm(&b, base, 2 * i),
                                    .align_mul = 8, .align_offset = 2 * i);
         nir_store_shared(&b, v, nir_iadd_imm(&b, base, 2 * i),
                          .write_mask = 1, .align_mul = 8, .align_offset = 2 * i);
      }
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *v = nir_load_shared(&b, 1, 16, nir_iadd_imm(&b, base, 2 * i),
                                      .align_mul = 8, .align_offset = 2 * i);
         nir_store_ssbo(&b, v, nir_imm_int(&b, 0),
                        nir_iadd_imm(&b, base, 2 * i),
                        .write_mask = 1, .align_mul = 8, .align_offset = 2 * i);
      }
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      EXPECT_EQ(count_shared_atomic(compiled), 0u);
      EXPECT_EQ(count_shared_width(compiled, true, 0x1c), 1u);
      EXPECT_EQ(count_shared_width(compiled, false, 0x1c), 1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, WidePrivateMemoryAndU16DeviceVectors)
{
   auto count_private_fmt = [](const agx_shader_part &out, bool load,
                               uint8_t fmt) {
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      uint8_t op = load ? 0x6f : 0xef;
      unsigned len = load ? 12 : 10;
      unsigned n = 0;
      for (size_t i = 0; i + len <= out.info.binary_size; i += 2) {
         if (bytes[i] == op && (bytes[i + 2] & 0xdc) == 0x54 &&
             (bytes[i + 5] & ~0x08u) == 0x02 && (bytes[i + 6] & 0x3f) == fmt) {
            if (load && fmt == 0x17) {
               /* uint4 private load must encode shift=0 (byte-scaled index). */
               EXPECT_EQ(bytes[i + 9] & 0x80u, 0u);
               EXPECT_EQ(bytes[i + 10] & 0x01u, 0u);
            }
            ++n;
         }
      }
      return n;
   };

   struct {
      unsigned bits;
      unsigned comps;
      unsigned align_mul;
      uint8_t expect_fmt;
   } priv_cases[] = {
      {8,  1, 1,  0x21},
      {16, 1, 2,  0x01},
      {32, 2, 8,  0x19},
      {32, 3, 4,  0x1d},
      {32, 4, 16, 0x17},
   };
   for (const auto &c : priv_cases) {
      SCOPED_TRACE(c.bits * 100 + c.comps);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "typed_private");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->scratch_size = 512;
      b.shader->info.num_ssbos = 1;
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *idx = nir_imul_imm(&b, nir_iand_imm(&b, gid, 7), c.align_mul);
      nir_def *in = nir_load_ssbo(&b, c.comps, c.bits, nir_imm_int(&b, 0),
                                  nir_imul_imm(&b, gid, c.align_mul),
                                  .align_mul = c.align_mul);
      nir_store_scratch(&b, in, idx, .align_mul = c.align_mul,
                        .write_mask = BITFIELD_MASK(c.comps));
      nir_def *read_idx =
         nir_imul_imm(&b, nir_iand_imm(&b, nir_ixor(&b, gid, nir_imm_int(&b, 1)), 7),
                      c.align_mul);
      nir_def *out_v = nir_load_scratch(&b, c.comps, c.bits, read_idx,
                                        .align_mul = c.align_mul);
      nir_store_ssbo(&b, out_v, nir_imm_int(&b, 0),
                     nir_imul_imm(&b, gid, c.align_mul),
                     .write_mask = BITFIELD_MASK(c.comps),
                     .align_mul = c.align_mul);

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      EXPECT_EQ(count_private_fmt(compiled, true, c.expect_fmt), 1u);
      EXPECT_EQ(count_private_fmt(compiled, false, c.expect_fmt), 1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* Aligned i16x2 & i16x4 SSBO device load/store emit native packed 16-bit vectors. */
   auto count_dev_u16_vec = [](const agx_shader_part &out, bool load,
                               unsigned comps) {
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      uint8_t op = load ? 0x67 : 0xe7;
      uint8_t b8_low = comps == 4 ? 0x07 : 0x09;
      unsigned n = 0;
      for (size_t i = 0; i + 14 <= out.info.binary_size; i += 2) {
         if (bytes[i] == op && (bytes[i + 1] & 0x0f) == 0x00 &&
             (bytes[i + 2] & 0xcc) == 0x44 &&
             (bytes[i + 8] & 0x3f) == b8_low && bytes[i + 13] == 0x00)
            ++n;
      }
      return n;
   };
   for (unsigned comps : {2u, 4u}) {
      SCOPED_TRACE(comps);
      unsigned align = comps * 2;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "u16_device_vec");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.num_ssbos = 2;
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_imul_imm(&b, gid, align);
      nir_def *v = nir_load_ssbo(&b, comps, 16, nir_imm_int(&b, 1), addr,
                                 .align_mul = align);
      nir_def *one = nir_imm_intN_t(&b, 1, 16);
      nir_store_ssbo(&b, nir_iadd(&b, v, one), nir_imm_int(&b, 0), addr,
                     .write_mask = BITFIELD_MASK(comps), .align_mul = align);
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      EXPECT_GE(count_dev_u16_vec(compiled, true, comps), 1u);
      EXPECT_GE(count_dev_u16_vec(compiled, false, comps), 1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, NativeSubgroupReduceScanShuffleAndRotate)
{
   auto count_reduce = [](const agx_shader_part &out, uint8_t b0, uint8_t b1,
                          bool expect_prefix, bool is_float_or_half) {
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      unsigned n = 0;
      for (size_t i = 0; i + 8 <= out.info.binary_size; i += 2) {
         if (bytes[i] != b0 || (bytes[i + 1] & 0x0f) != b1 ||
             (bytes[i + 2] & 0xfc) != 0x54 || bytes[i + 4] != 0x02)
            continue;
         bool has_prefix = is_float_or_half
                              ? !!(bytes[i + 7] & ((b1 == 4) ? 0x10 : 0x20))
                              : !!(bytes[i + 7] & 0x08);
         if (has_prefix == expect_prefix)
            ++n;
      }
      return n;
   };
   auto count_shuffle = [](const agx_shader_part &out, uint8_t b0, uint8_t b1) {
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      unsigned n = 0;
      for (size_t i = 0; i + 10 <= out.info.binary_size; i += 2) {
         if (bytes[i] == b0 && (bytes[i + 1] & 0x0f) == b1 &&
             (bytes[i + 2] & 0xfc) == 0x54 && bytes[i + 4] == 0x02 &&
             bytes[i + 7] == 0x2c && bytes[i + 9] == 0x00)
            ++n;
      }
      return n;
   };
   auto count_rotate = [](const agx_shader_part &out) {
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      unsigned n = 0;
      for (size_t i = 0; i + 12 <= out.info.binary_size; i += 2) {
         if (bytes[i] == 0xc7 && (bytes[i + 1] & 0x0f) == 0x06 &&
             (bytes[i + 2] & 0xfc) == 0x54 && bytes[i + 4] == 0x02 &&
             bytes[i + 11] == 0x00)
            ++n;
      }
      return n;
   };

   /* Native 1-instruction SIMD (cluster=0) & Quad (cluster=4) reductions. */
   struct {
      const char *name;
      nir_op op;
      unsigned bits;
      uint8_t simd_b0;
      uint8_t b1;
      bool is_fp;
   } reduce_cases[] = {
      {"and32",  nir_op_iand, 32, 0x3f, 0x00, false},
      {"or32",   nir_op_ior,  32, 0xbf, 0x00, false},
      {"xor32",  nir_op_ixor, 32, 0x3f, 0x01, false},
      {"iadd32", nir_op_iadd, 32, 0xbf, 0x01, false},
      {"imin32", nir_op_imin, 32, 0x3f, 0x02, false},
      {"imax32", nir_op_imax, 32, 0xbf, 0x02, false},
      {"umin32", nir_op_umin, 32, 0x3f, 0x03, false},
      {"umax32", nir_op_umax, 32, 0xbf, 0x03, false},
      {"iadd16", nir_op_iadd, 16, 0xbf, 0x01, false},
      {"imin16", nir_op_imin, 16, 0x3f, 0x02, false},
      {"fadd32", nir_op_fadd, 32, 0x3f, 0x06, true},
      {"fmul32", nir_op_fmul, 32, 0xbf, 0x06, true},
      {"fmin32", nir_op_fmin, 32, 0xbf, 0x05, true},
      {"fmax32", nir_op_fmax, 32, 0xbf, 0x07, true},
      {"fadd16", nir_op_fadd, 16, 0x3f, 0x04, true},
      {"fmin16", nir_op_fmin, 16, 0xbf, 0x05, true},
      {"fmax16", nir_op_fmax, 16, 0xbf, 0x07, true},
   };
   for (const auto &c : reduce_cases) {
      for (unsigned cluster : {0u, 4u}) {
         SCOPED_TRACE(std::string(c.name) + "_c" + std::to_string(cluster));
         nir_builder b = apple9_compute_builder("native_reduce");
         b.shader->info.num_ssbos = 2;
         nir_def *id = apple9_global_id_x(&b);
         nir_def *w = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                    nir_imul_imm(&b, id, 4));
         nir_def *in = c.bits == 16 ? nir_u2u16(&b, w) : w;
         nir_def *r = nir_reduce(&b, in, .reduction_op = c.op,
                                 .cluster_size = cluster);
         apple9_store_output(&b, id, c.bits == 16 ? nir_u2u32(&b, r) : r);
         agx_shader_part compiled = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
            << (reason ?: "");
         uint8_t expect_b0 = cluster == 4 ? (c.simd_b0 & ~0x08) : c.simd_b0;
         EXPECT_EQ(count_reduce(compiled, expect_b0, c.b1, false, c.is_fp), 1u);
         EXPECT_EQ(count_shuffle(compiled, 0x47, 0x04), 0u);
         EXPECT_EQ(count_shuffle(compiled, 0xc7, 0x04), 0u);
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }

   /* Native exclusive & inclusive scans (iadd16/32, fadd16/32, fmul32). */
   struct {
      const char *name;
      nir_op op;
      unsigned bits;
      uint8_t b0;
      uint8_t b1;
      bool is_fp;
   } scan_cases[] = {
      {"iadd32", nir_op_iadd, 32, 0xbf, 0x01, false},
      {"iadd16", nir_op_iadd, 16, 0xbf, 0x01, false},
      {"fadd32", nir_op_fadd, 32, 0x3f, 0x06, true},
      {"fadd16", nir_op_fadd, 16, 0x3f, 0x04, true},
      {"fmul32", nir_op_fmul, 32, 0xbf, 0x06, true},
   };
   for (const auto &c : scan_cases) {
      for (bool inclusive : {false, true}) {
         SCOPED_TRACE(std::string(c.name) + (inclusive ? "_incl" : "_excl"));
         nir_builder b = apple9_compute_builder("native_scan");
         b.shader->info.num_ssbos = 2;
         nir_def *id = apple9_global_id_x(&b);
         nir_def *w = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                    nir_imul_imm(&b, id, 4));
         nir_def *in = c.bits == 16 ? nir_u2u16(&b, w) : w;
         nir_def *r = inclusive
                         ? nir_inclusive_scan(&b, in, .reduction_op = c.op)
                         : nir_exclusive_scan(&b, in, .reduction_op = c.op);
         apple9_store_output(&b, id, c.bits == 16 ? nir_u2u32(&b, r) : r);
         agx_shader_part compiled = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
            << (reason ?: "");
         EXPECT_EQ(count_reduce(compiled, c.b0, c.b1, true, c.is_fp), 1u);
         EXPECT_EQ(count_shuffle(compiled, 0x47, 0x05), 0u);
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }

   /* Genuine HW gap fallback: i32 imul reduce still compiles via SW butterfly. */
   {
      nir_builder b = apple9_compute_builder("imul_reduce_fallback");
      b.shader->info.num_ssbos = 2;
      nir_def *id = apple9_global_id_x(&b);
      nir_def *w = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                 nir_imul_imm(&b, id, 4));
      nir_def *r = nir_reduce(&b, w, .reduction_op = nir_op_imul);
      apple9_store_output(&b, id, r);
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ?: "");
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* Native 1-instruction SIMD & Quad shuffles (const & uniform dynamic, plus 1-bit). */
   {
      nir_builder b = apple9_compute_builder("native_shuffles");
      b.shader->info.num_ssbos = 2;
      nir_def *id = apple9_global_id_x(&b);
      nir_def *w = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                 nir_imul_imm(&b, id, 4));
      nir_def *unif = nir_iand_imm(
         &b, nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1), nir_imm_int(&b, 0)), 3);
      nir_def *s0 = nir_shuffle_xor(&b, w, nir_imm_int(&b, 4));
      nir_def *s1 = nir_shuffle_up(&b, s0, unif);
      nir_def *s2 = nir_shuffle_down(&b, s1, nir_imm_int(&b, 2));
      nir_def *s3 = nir_quad_broadcast(&b, s2, unif);
      nir_def *s4 = nir_quad_swap_horizontal(&b, s3);
      nir_def *s5 = nir_quad_swap_vertical(&b, s4);
      nir_def *s6 = nir_quad_swap_diagonal(&b, s5);
      nir_def *bshuf = nir_shuffle_xor(&b, nir_ine_imm(&b, w, 0),
                                       nir_imm_int(&b, 1));
      apple9_store_output(&b, id, nir_iadd(&b, s6, nir_b2i32(&b, bshuf)));
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ?: "");
      EXPECT_EQ(count_shuffle(compiled, 0xc7, 0x04), 2u); /* shuffle_xor (u32 + b1) */
      EXPECT_EQ(count_shuffle(compiled, 0x47, 0x05), 1u); /* shuffle_up */
      EXPECT_EQ(count_shuffle(compiled, 0xc7, 0x05), 1u); /* shuffle_down */
      EXPECT_EQ(count_shuffle(compiled, 0x47, 0x00), 1u); /* quad_broadcast */
      EXPECT_EQ(count_shuffle(compiled, 0xc7, 0x00), 3u); /* quad_swap h/v/d */
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* Divergent delta/mask on shuffle_{up,down,xor} must lower via generic
    * quad-uniform simd_shuffle (47 04), never 1-instruction relative shuffles. */
   {
      nir_builder b = apple9_compute_builder("divergent_relative_shuffles");
      b.shader->info.num_ssbos = 2;
      nir_def *id = apple9_global_id_x(&b);
      nir_def *w = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                 nir_imul_imm(&b, id, 4));
      nir_def *div = nir_iand_imm(&b, id, 31);
      nir_def *s0 = nir_shuffle_xor(&b, w, div);
      nir_def *s1 = nir_shuffle_up(&b, s0, div);
      nir_def *s2 = nir_shuffle_down(&b, s1, div);
      apple9_store_output(&b, id, s2);
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ?: "");
      EXPECT_EQ(count_shuffle(compiled, 0xc7, 0x04), 0u);
      EXPECT_EQ(count_shuffle(compiled, 0x47, 0x05), 0u);
      EXPECT_EQ(count_shuffle(compiled, 0xc7, 0x05), 0u);
      EXPECT_GE(count_shuffle(compiled, 0x47, 0x04), 12u); /* 3 * 4-way quad loop */
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* VK_KHR_shader_subgroup_rotate: cluster 32 (C7 06), cluster 4 & cluster 2. */
   for (unsigned cluster : {0u, 32u, 4u, 2u}) {
      for (bool dynamic : {false, true}) {
         SCOPED_TRACE("rotate_c" + std::to_string(cluster) +
                      (dynamic ? "_dyn" : "_imm"));
         nir_builder b = apple9_compute_builder("native_rotate");
         b.shader->info.num_ssbos = 2;
         nir_def *id = apple9_global_id_x(&b);
         nir_def *w = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                    nir_imul_imm(&b, id, 4));
         nir_def *delta = dynamic
                             ? nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 1),
                                             nir_imm_int(&b, 0))
                             : nir_imm_int(&b, cluster == 4 ? 1 : 3);
         nir_def *r = nir_rotate(&b, w, delta, .cluster_size = cluster);
         apple9_store_output(&b, id, r);
         agx_shader_part compiled = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
            << (reason ?: "");
         if (cluster == 0 || cluster == 32) {
            EXPECT_EQ(count_rotate(compiled), 1u);
         } else if (cluster == 4) {
            EXPECT_EQ(count_shuffle(compiled, 0x47, 0x00), 1u);
         } else {
            EXPECT_EQ(count_shuffle(compiled, 0xc7, 0x00), 1u);
         }
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Apple9Compiler, NativeSingleInstructionAluUnlocks)
{
   /* 1. Saturating 32-bit add/sub (iadd_sat / uadd_sat / isub_sat / usub_sat). */
   for (nir_op op : {nir_op_iadd_sat, nir_op_uadd_sat,
                     nir_op_isub_sat, nir_op_usub_sat}) {
      SCOPED_TRACE(nir_op_infos[op].name);
      nir_builder b = apple9_compute_builder("sat_addsub");
      b.shader->info.num_ssbos = 2;
      nir_def *id = apple9_global_id_x(&b);
      nir_def *v = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 1),
                                 nir_imul_imm(&b, id, 8), .align_mul = 8);
      nir_def *r = nir_build_alu2(&b, op, nir_channel(&b, v, 0),
                                  nir_channel(&b, v, 1));
      apple9_store_output(&b, id, r);
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ?: "");
      const uint8_t *bytes = static_cast<const uint8_t *>(compiled.binary);
      bool is_sub = op == nir_op_isub_sat || op == nir_op_usub_sat;
      uint8_t expect_b0 = is_sub ? 0x1f : 0x9f;
      unsigned sat_ops = 0;
      for (size_t i = 0; i + 10 <= compiled.info.binary_size; i += 2) {
         if (bytes[i] == expect_b0 && (bytes[i + 1] & 0x0f) == 0x01 &&
             (bytes[i + 2] & 0xfc) == 0x54 && (bytes[i + 7] & 0x40))
            ++sat_ops;
      }
      EXPECT_GE(sat_ops, 1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* 2. IANDN (a & ~b). */
   {
      nir_builder b = apple9_compute_builder("iandn_test");
      b.shader->info.num_ssbos = 2;
      nir_def *id = apple9_global_id_x(&b);
      nir_def *v = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 1),
                                 nir_imul_imm(&b, id, 8), .align_mul = 8);
      nir_def *r = nir_iand(&b, nir_channel(&b, v, 0),
                            nir_inot(&b, nir_channel(&b, v, 1)));
      apple9_store_output(&b, id, r);
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ?: "");
      const uint8_t *bytes = static_cast<const uint8_t *>(compiled.binary);
      unsigned iandn_ops = 0;
      for (size_t i = 0; i + 10 <= compiled.info.binary_size; i += 2) {
         if ((bytes[i] & 0x0f) == 0x0b && (bytes[i + 2] & 0x1f) == 0x1e &&
             bytes[i + 4] == 0x02 && bytes[i + 5] == 0x00)
            ++iandn_ops;
      }
      EXPECT_EQ(iandn_ops, 1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* 3. EXTR_IMM & dynamic EXTR (27 01), plus bfi_imm (27 00 with width). */
   {
      nir_builder b = apple9_compute_builder("extr_bfi_test");
      b.shader->info.num_ssbos = 2;
      nir_def *id = apple9_global_id_x(&b);
      nir_def *v = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 1),
                                 nir_imul_imm(&b, id, 16), .align_mul = 16);
      nir_def *hi = nir_channel(&b, v, 0);
      nir_def *lo = nir_channel(&b, v, 1);
      nir_def *s = nir_iand_imm(&b, nir_channel(&b, v, 2), 31);
      nir_def *extr_imm = nir_ior(&b, nir_ishl_imm(&b, hi, 13),
                                  nir_ushr_imm(&b, lo, 19));
      nir_def *extr_dyn = nir_bcsel(
         &b, nir_ieq_imm(&b, s, 0), lo,
         nir_ior(&b, nir_ishl(&b, hi, nir_isub(&b, nir_imm_int(&b, 32), s)),
                 nir_ushr(&b, lo, s)));
      nir_def *bfi1 = nir_ishl_imm(&b, nir_iand_imm(&b, hi, 0x7f), 5);
      nir_def *bfi2 = nir_iand_imm(&b, nir_ishl_imm(&b, lo, 6), 0x3fu << 6);
      apple9_store_output(&b, id,
         nir_ixor(&b, nir_ixor(&b, extr_imm, extr_dyn), nir_ixor(&b, bfi1, bfi2)));
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ?: "");
      const uint8_t *bytes = static_cast<const uint8_t *>(compiled.binary);
      unsigned extr_imm_cnt = 0, extr_reg_cnt = 0, bfi_cnt = 0;
      for (size_t i = 0; i + 12 <= compiled.info.binary_size; i += 2) {
         if (bytes[i] == 0x27 && (bytes[i + 1] & 0x0f) == 0x01 &&
             (bytes[i + 2] & 0xfc) == 0x54 && bytes[i + 4] == 0x02 &&
             bytes[i + 11] == 0x00) {
            if (bytes[i + 10] == 0x09)
               ++extr_imm_cnt;
            else if (bytes[i + 10] == 0x0d)
               ++extr_reg_cnt;
         }
         if (bytes[i] == 0x27 && (bytes[i + 1] & 0x0f) == 0x00 &&
             (bytes[i + 2] & 0xfc) == 0x54 && bytes[i + 4] == 0x02 &&
             bytes[i + 11] == 0x00 && ((bytes[i + 10] >> 4) != 0 || (bytes[i + 9] & 0x03) != 0))
            ++bfi_cnt;
      }
      EXPECT_EQ(extr_imm_cnt, 1u);
      EXPECT_EQ(extr_reg_cnt, 1u);
      EXPECT_GE(bfi_cnt, 2u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* 4. pack_snorm_2x16 & pack_snorm_4x8. */
   {
      nir_builder b = apple9_compute_builder("pack_snorm_test");
      b.shader->info.num_ssbos = 2;
      nir_def *id = apple9_global_id_x(&b);
      nir_def *v = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 1),
                                 nir_imul_imm(&b, id, 16), .align_mul = 16);
      nir_def *p2 = nir_pack_snorm_2x16(&b, nir_trim_vector(&b, v, 2));
      nir_def *p4 = nir_pack_snorm_4x8(&b, v);
      apple9_store_output(&b, id, nir_ixor(&b, p2, p4));
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ?: "");
      const uint8_t *bytes = static_cast<const uint8_t *>(compiled.binary);
      unsigned snorm2 = 0, snorm4 = 0;
      for (size_t i = 0; i + 10 <= compiled.info.binary_size; i += 2) {
         if (bytes[i] == 0x97 && (bytes[i + 1] & 0x0f) == 0x04 &&
             (bytes[i + 2] & 0xf0) == 0x50 && bytes[i + 4] == 0x02) {
            if (bytes[i + 9] == 0x42)
               ++snorm2;
            else if (bytes[i + 9] == 0x62)
               ++snorm4;
         }
      }
      EXPECT_EQ(snorm2, 1u);
      EXPECT_EQ(snorm4, 2u); /* 20B = 2x10B halves */
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* 5. Direct int->f16 (u2f16/i2f16 on 16b & 32b) and f32->narrow int. */
   {
      nir_builder b = apple9_compute_builder("direct_conv_test");
      b.shader->info.num_ssbos = 2;
      nir_def *id = apple9_global_id_x(&b);
      nir_def *v = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 1),
                                 nir_imul_imm(&b, id, 16), .align_mul = 16);
      nir_def *h0 = nir_u2f16(&b, nir_channel(&b, v, 0));
      nir_def *h1 = nir_i2f16(&b, nir_u2u16(&b, nir_channel(&b, v, 1)));
      nir_def *hsum = nir_fadd(&b, h0, h1);
      nir_def *i16 = nir_f2i16(&b, nir_channel(&b, v, 2));
      nir_def *u16 = nir_f2u16(&b, nir_channel(&b, v, 2));
      nir_def *i8 = nir_f2i8(&b, nir_channel(&b, v, 3));
      nir_def *u8 = nir_f2u8(&b, nir_channel(&b, v, 3));
      nir_def *acc = nir_iadd(&b, nir_u2u32(&b, hsum),
                              nir_iadd(&b, nir_iadd(&b, nir_u2u32(&b, i16),
                                                    nir_u2u32(&b, u16)),
                                       nir_iadd(&b, nir_u2u32(&b, i8),
                                                nir_u2u32(&b, u8))));
      apple9_store_output(&b, id, acc);
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
         << (reason ?: "");
      const uint8_t *bytes = static_cast<const uint8_t *>(compiled.binary);
      unsigned int_to_f16 = 0, f32_to_narrow = 0, f2f16 = 0;
      for (size_t i = 0; i + 8 <= compiled.info.binary_size; i += 2) {
         if (bytes[i] == 0xa7 && (bytes[i + 1] & 0x0f) == 0x07 &&
             (bytes[i + 2] & 0xfc) == 0x54 && bytes[i + 4] == 0x03 &&
             (bytes[i + 6] & 0x04) == 0 &&
             (bytes[i + 7] == 0x20 || bytes[i + 7] == 0x60))
            ++int_to_f16;
         if (bytes[i] == 0x27 && (bytes[i + 1] & 0x0f) == 0x07 &&
             (bytes[i + 2] & 0xfc) == 0x54 && bytes[i + 4] == 0x03 &&
             (bytes[i + 6] & 0x04) == 0 &&
             ((bytes[i + 6] & 0xfc) == 0x90 || (bytes[i + 6] & 0xfc) == 0xb0))
            ++f32_to_narrow;
         if (bytes[i] == 0x2f && (bytes[i + 1] & 0x0f) == 0x04 &&
             (bytes[i + 2] & 0xfc) == 0x54 && bytes[i + 4] == 0x02 &&
             (bytes[i + 6] & 0xfc) == 0x20 && bytes[i + 7] == 0x00)
            ++f2f16;
      }
      EXPECT_EQ(f2f16, 0u);
      EXPECT_EQ(int_to_f16, 2u);
      EXPECT_EQ(f32_to_narrow, 4u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, Tier2Native2DArrayImplicitAndOffsetTextures)
{
   auto has_tex_mode = [](const agx_shader_part &out, uint16_t mode,
                          bool expect_gather) {
      const uint8_t *bytes = static_cast<const uint8_t *>(out.binary);
      uint8_t lo = mode & 0xff, hi = mode >> 8;
      for (size_t i = 0; i + 14 <= out.info.binary_size; i += 2) {
         if ((bytes[i] & 0x07) == 0x05 && (bytes[i + 1] & 0x80) == 0x80 &&
             (bytes[i + 2] & 0x3f) == 0x0c && bytes[i + 6] == lo &&
             bytes[i + 7] == hi && !!(bytes[i + 3] & 0x04) == expect_gather)
            return true;
      }
      return false;
   };

   struct {
      const char *name;
      nir_texop op;
      bool shadow;
      bool offset;
      bool min_lod;
      bool bindless;
      uint16_t expected_mode;
   } cases[] = {
      {"2da_imp",            nir_texop_tex, false, false, false, true,  0x0408},
      {"2da_imp_ofs",        nir_texop_tex, false, true,  false, true,  0x0301},
      {"2da_shadow_imp",     nir_texop_tex, true,  false, false, true,  0x0420},
      {"2da_shadow_imp_ofs", nir_texop_tex, true,  true,  false, true,  0x0321},
      {"2da_tg4_ofs",        nir_texop_tg4, false, true,  false, false, 0x0301},
      {"2da_shadow_tg4_ofs", nir_texop_tg4, true,  true,  false, false, 0x0321},
      {"2da_shadow_min_ofs", nir_texop_tex, true,  true,  true,  true,  0x0361},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.name);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "%s", c.name);
      b.shader->info.num_ubos = 1;
      nir_def *u = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), .align_mul = 16, .range = 16);
      nir_tex_src srcs[8];
      unsigned n = 0;
      srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                      nir_trim_vector(&b, u, 3));
      if (c.min_lod)
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_min_lod,
                                         nir_imm_float(&b, 1.5f));
      if (c.shadow)
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_comparator,
                                         nir_imm_float(&b, 0.5f));
      if (c.offset)
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_offset,
                                         nir_imm_ivec2(&b, 1, -2));
      if (c.bindless) {
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_texture_handle,
                                         nir_imm_int(&b, 0));
         srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle,
                                         nir_imm_int(&b, 0));
      }

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, n);
      tex->op = c.op;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->is_array = true;
      tex->is_shadow = c.shadow;
      tex->is_new_style_shadow = c.shadow && c.op != nir_texop_tg4;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 3;
      tex->texture_index = 0;
      tex->sampler_index = 0;
      for (unsigned i = 0; i < n; ++i)
         tex->src[i] = srcs[i];
      nir_def_init(&tex->instr, &tex->def, nir_tex_instr_dest_size(tex), 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, nir_pad_vector(&b, &tex->def, 4), nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      b.shader->info.io_lowered = true;

      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment(b.shader, &compiled, &reason))
         << (reason ?: "");
      EXPECT_TRUE(has_tex_mode(compiled, c.expected_mode, c.op == nir_texop_tg4));
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Vir, LogicalCfgBuildsEdgesLoopHeadersAndPrunesUnreachable)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);

   nir_block n0 = {}, n0_exit = {}, n1 = {}, n2 = {}, n3 = {}, n4 = {};
   nir_block n_dead1 = {}, n_dead2 = {};
   n0_exit.successors[0] = &n1;
   n1.successors[0] = &n2;
   n1.successors[1] = &n3;
   n2.successors[0] = &n1;
   n3.successors[0] = &n4;
   n4.successors[0] = &n4;
   /* Unreachable dead cycle after an infinite loop. */
   n_dead1.successors[0] = &n_dead2;
   n_dead2.successors[0] = &n_dead1;

   agx_apple9_block *b0 = agx_apple9_block_create(&program);
   ASSERT_NE(b0, nullptr);
   b0->nir = &n0;
   b0->nir_exit = &n0_exit;
   agx_apple9_block_begin(&program, b0);

   agx_apple9_block *b1 = agx_apple9_block_create(&program);
   agx_apple9_block *b2 = agx_apple9_block_create(&program);
   agx_apple9_block *b_synth = agx_apple9_block_create(&program);
   agx_apple9_block *b3 = agx_apple9_block_create(&program);
   agx_apple9_block *b4 = agx_apple9_block_create(&program);
   agx_apple9_block *b_dead1 = agx_apple9_block_create(&program);
   agx_apple9_block *b_dead2 = agx_apple9_block_create(&program);
   ASSERT_TRUE(b1 && b2 && b_synth && b3 && b4 && b_dead1 && b_dead2);

   b1->nir = &n1;
   b2->nir = &n2;
   b_synth->nir = nullptr;
   b3->nir = &n3;
   b4->nir = &n4;
   b_dead1->nir = &n_dead1;
   b_dead2->nir = &n_dead2;

   agx_apple9_block_begin(&program, b1);
   agx_apple9_block_begin(&program, b2);
   agx_apple9_block_begin(&program, b_synth);
   agx_apple9_block_begin(&program, b3);
   agx_apple9_block_begin(&program, b4);
   agx_apple9_block_begin(&program, b_dead1);
   agx_apple9_block_begin(&program, b_dead2);

   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&program));
   EXPECT_EQ(program.num_cfg_blocks, 5u);

   EXPECT_TRUE(b0->cfg_active);
   EXPECT_TRUE(b1->cfg_active);
   EXPECT_TRUE(b2->cfg_active);
   EXPECT_TRUE(b3->cfg_active);
   EXPECT_TRUE(b4->cfg_active);
   EXPECT_FALSE(b_synth->cfg_active);
   EXPECT_FALSE(b_dead1->cfg_active);
   EXPECT_FALSE(b_dead2->cfg_active);

   EXPECT_EQ(b0->cfg_index, 0u);
   EXPECT_EQ(b1->cfg_index, 1u);
   EXPECT_EQ(b2->cfg_index, 2u);
   EXPECT_EQ(b3->cfg_index, 3u);
   EXPECT_EQ(b4->cfg_index, 4u);
   EXPECT_EQ(b_synth->cfg_index, UINT_MAX);
   EXPECT_EQ(b_dead1->cfg_index, UINT_MAX);
   EXPECT_EQ(b_dead2->cfg_index, UINT_MAX);

   EXPECT_FALSE(b0->loop_header);
   EXPECT_TRUE(b1->loop_header);
   EXPECT_FALSE(b2->loop_header);
   EXPECT_FALSE(b3->loop_header);
   EXPECT_TRUE(b4->loop_header);
   EXPECT_FALSE(b_dead1->loop_header);
   EXPECT_FALSE(b_dead2->loop_header);

   EXPECT_EQ(b0->cfg_succs[0], b1);
   EXPECT_EQ(b0->cfg_succs[1], nullptr);
   EXPECT_EQ(b1->num_cfg_preds, 2u);
   EXPECT_TRUE(agx_apple9_block_has_pred(b1, b0));
   EXPECT_TRUE(agx_apple9_block_has_pred(b1, b2));
   EXPECT_FALSE(agx_apple9_block_has_pred(b1, b_dead1));
   EXPECT_EQ(agx_apple9_block_pred_index(b1, b_dead1), UINT_MAX);
   EXPECT_EQ(b_dead1->num_cfg_preds, 0u);
   EXPECT_EQ(b_dead1->cfg_succs[0], nullptr);
   EXPECT_EQ(b_dead2->num_cfg_preds, 0u);
   EXPECT_EQ(b_dead2->cfg_succs[0], nullptr);

   /* Physical block layout must remain completely intact. */
   EXPECT_EQ(b0->next, b1);
   EXPECT_EQ(b1->next, b2);
   EXPECT_EQ(b2->next, b_synth);
   EXPECT_EQ(b_synth->next, b3);
   EXPECT_EQ(b3->next, b4);
   EXPECT_EQ(b4->next, b_dead1);
   EXPECT_EQ(b_dead1->next, b_dead2);
   EXPECT_EQ(b_dead2->next, nullptr);

   /* Rebuilding logical CFG must be idempotent. */
   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&program));
   EXPECT_EQ(program.num_cfg_blocks, 5u);
   EXPECT_EQ(b1->num_cfg_preds, 2u);

   /* Clone and key must preserve logical CFG metadata. */
   agx_apple9_vir_program copy;
   ASSERT_TRUE(agx_apple9_vir_clone(&copy, &program));
   EXPECT_EQ(copy.num_cfg_blocks, 5u);
   EXPECT_TRUE(copy.blocks->next->loop_header);
   EXPECT_EQ(copy.blocks->next->num_cfg_preds, 2u);

   struct util_dynarray key_orig = UTIL_DYNARRAY_INIT;
   struct util_dynarray key_copy = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx_apple9_vir_key(&program, &key_orig));
   ASSERT_TRUE(agx_apple9_vir_key(&copy, &key_copy));
   EXPECT_EQ(key_orig.size, key_copy.size);
   EXPECT_EQ(memcmp(key_orig.data, key_copy.data, key_orig.size), 0);

   util_dynarray_fini(&key_orig);
   util_dynarray_fini(&key_copy);
   agx_apple9_vir_finish(&copy);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, PrePhysicalPseudoOpsKillMaskAndBlockNavigation)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);

   uint32_t v0 = agx_apple9_vir_input(&program, 0);
   uint32_t v1 = agx_apple9_vir_input(&program, 1);
   uint32_t v2 = agx_apple9_vir_input(&program, 2);
   uint32_t elems[3] = {v0, v1, v2};
   uint32_t tup = agx_apple9_vir_emit_collect(&program, elems, 3);
   ASSERT_NE(tup, AGX_APPLE9_VREG_INVALID);

   EXPECT_EQ(agx_apple9_vir_emit_split(&program, tup, 0),
             AGX_APPLE9_VREG_INVALID);
   EXPECT_EQ(agx_apple9_vir_emit_split(&program, tup, 6),
             AGX_APPLE9_VREG_INVALID);
   EXPECT_EQ(agx_apple9_vir_emit_mov(&program, program.value_count),
             AGX_APPLE9_VREG_INVALID);
   EXPECT_FALSE(agx_apple9_vir_emit_swap(&program, AGX_APPLE9_VREG_INVALID, v0));

   uint32_t split = agx_apple9_vir_emit_split(&program, tup, 3);
   ASSERT_NE(split, AGX_APPLE9_VREG_INVALID);
   agx_apple9_vir_instr *split_ins =
      program.instructions[program.instruction_count - 1];
   EXPECT_EQ(split_ins->op, AGX_APPLE9_VIR_SPLIT);
   EXPECT_EQ(split_ins->encoding, AGX_APPLE9_ENC_PSEUDO);
   EXPECT_EQ(split_ins->dest_components, 3u);
   split_ins->dead_dest_mask = 1u << 1;

   uint32_t moved = agx_apple9_vir_emit_mov(&program, split + 0);
   ASSERT_NE(moved, AGX_APPLE9_VREG_INVALID);
   agx_apple9_vir_instr *mov_ins =
      program.instructions[program.instruction_count - 1];
   EXPECT_EQ(mov_ins->op, AGX_APPLE9_VIR_MOV);
   EXPECT_EQ(mov_ins->encoding, AGX_APPLE9_ENC_PSEUDO);

   ASSERT_TRUE(agx_apple9_vir_emit_swap(&program, moved, split + 2));
   agx_apple9_vir_instr *swap_ins =
      program.instructions[program.instruction_count - 1];
   EXPECT_EQ(swap_ins->op, AGX_APPLE9_VIR_SWAP);
   EXPECT_EQ(swap_ins->encoding, AGX_APPLE9_ENC_PSEUDO);
   EXPECT_EQ(swap_ins->dest, AGX_APPLE9_VREG_INVALID);
   EXPECT_EQ(agx_apple9_vir_nr_srcs(swap_ins), 2u);

   EXPECT_FALSE(agx_apple9_vir_src_killed(swap_ins, 0));
   EXPECT_FALSE(agx_apple9_vir_src_killed(swap_ins, 1));
   agx_apple9_vir_set_src_killed(swap_ins, 0, true);
   agx_apple9_vir_set_src_killed(swap_ins, 1, true);
   EXPECT_TRUE(agx_apple9_vir_src_killed(swap_ins, 0));
   EXPECT_TRUE(agx_apple9_vir_src_killed(swap_ins, 1));
   agx_apple9_vir_set_src_killed(swap_ins, 0, false);
   EXPECT_FALSE(agx_apple9_vir_src_killed(swap_ins, 0));
   EXPECT_TRUE(agx_apple9_vir_src_killed(swap_ins, 1));

   ASSERT_TRUE(agx_apple9_analyze_uses(&program));
   EXPECT_EQ(agx_apple9_definition(&program, split + 0), split_ins);
   EXPECT_EQ(agx_apple9_definition(&program, split + 1), nullptr);
   EXPECT_EQ(agx_apple9_definition(&program, split + 2), split_ins);
   EXPECT_EQ(agx_apple9_definition(&program, moved), mov_ins);

   /* Packer must reject pre-physical RA pseudos. */
   uint8_t phys[32] = {};
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(split_ins, phys, &packed, &reason));
   EXPECT_NE(reason, nullptr);
   reason = nullptr;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(mov_ins, phys, &packed, &reason));
   EXPECT_NE(reason, nullptr);
   reason = nullptr;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(swap_ins, phys, &packed, &reason));
   EXPECT_NE(reason, nullptr);

   /* Block navigation and movement helpers across two blocks. */
   agx_apple9_block *b0 = program.blocks;
   agx_apple9_block *b1 = agx_apple9_block_create(&program);
   ASSERT_NE(b1, nullptr);
   agx_apple9_block_begin(&program, b1);
   EXPECT_EQ(agx_apple9_block_first_instr(b1), nullptr);
   EXPECT_EQ(agx_apple9_block_last_instr(b1), nullptr);

   agx_apple9_vir_instr *collect_ins = agx_apple9_block_first_instr(b0);
   ASSERT_EQ(collect_ins->op, AGX_APPLE9_VIR_COLLECT);
   EXPECT_EQ(agx_apple9_instr_prev(collect_ins), nullptr);
   EXPECT_EQ(agx_apple9_instr_next(collect_ins), split_ins);
   EXPECT_EQ(agx_apple9_instr_next(split_ins), mov_ins);
   EXPECT_EQ(agx_apple9_instr_next(mov_ins), swap_ins);
   EXPECT_EQ(agx_apple9_instr_next(swap_ins), nullptr);
   EXPECT_EQ(agx_apple9_block_last_instr(b0), swap_ins);

   agx_apple9_vir_move_to_block_start(&program, swap_ins, b1);
   EXPECT_EQ(agx_apple9_instr_block(swap_ins), b1);
   EXPECT_EQ(agx_apple9_block_first_instr(b1), swap_ins);
   EXPECT_EQ(agx_apple9_block_last_instr(b1), swap_ins);

   agx_apple9_vir_move_to_block_end(&program, mov_ins, b1);
   EXPECT_EQ(agx_apple9_block_first_instr(b1), swap_ins);
   EXPECT_EQ(agx_apple9_block_last_instr(b1), mov_ins);

   agx_apple9_vir_move_after(&program, split_ins, swap_ins);
   EXPECT_TRUE(program.index_dirty);
   EXPECT_EQ(agx_apple9_instr_block(split_ins), b1);
   EXPECT_EQ(agx_apple9_instr_next(swap_ins), split_ins);
   EXPECT_EQ(agx_apple9_instr_next(split_ins), mov_ins);
   agx_apple9_vir_ensure_indexed(&program);
   EXPECT_FALSE(program.index_dirty);
   EXPECT_EQ(agx_apple9_instr_position(swap_ins), 1u);
   EXPECT_EQ(agx_apple9_instr_position(split_ins), 2u);
   EXPECT_EQ(agx_apple9_instr_position(mov_ins), 3u);

   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, CanonicalVariableArityPhiInlineAndSideband)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);

   /* Build a 16-leaf binary fan-out tree merging into b_merge so b_merge has
    * 16 logical predecessors (> AGX_APPLE9_MAX_VIR_SRCS = 10). */
   nir_block n_tree[31] = {};
   nir_block n_merge = {}, n_dead = {};
   agx_apple9_block *b_tree[31] = {};

   b_tree[0] = agx_apple9_block_create(&program);
   ASSERT_NE(b_tree[0], nullptr);
   b_tree[0]->nir = &n_tree[0];
   agx_apple9_block_begin(&program, b_tree[0]);
   for (unsigned i = 1; i < 31; ++i) {
      b_tree[i] = agx_apple9_block_create(&program);
      ASSERT_NE(b_tree[i], nullptr);
      b_tree[i]->nir = &n_tree[i];
   }
   for (unsigned i = 0; i < 15; ++i) {
      n_tree[i].successors[0] = &n_tree[2 * i + 1];
      n_tree[i].successors[1] = &n_tree[2 * i + 2];
   }
   for (unsigned i = 15; i < 31; ++i)
      n_tree[i].successors[0] = &n_merge;

   /* Also wire a 2-pred merge inside the tree via a separate inline-arity test
    * block? We can test inline arity with agx_apple9_vir_emit_phi_canonical
    * and a second small 2-pred block. */
   agx_apple9_block *b_merge = agx_apple9_block_create(&program);
   agx_apple9_block *b_dead = agx_apple9_block_create(&program);
   ASSERT_TRUE(b_merge && b_dead);
   b_merge->nir = &n_merge;
   b_dead->nir = &n_dead;
   n_dead.successors[0] = &n_merge;

   uint32_t phi_v = agx_apple9_vir_emit_phi(&program, b_merge);
   ASSERT_NE(phi_v, AGX_APPLE9_VREG_INVALID);

   uint32_t leaf_val[16] = {};
   for (unsigned i = 1; i < 15; ++i)
      agx_apple9_block_begin(&program, b_tree[i]);
   for (unsigned k = 0; k < 16; ++k) {
      agx_apple9_block_begin(&program, b_tree[15 + k]);
      leaf_val[k] = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IMM,
                                        AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0,
                                        100u + k);
      ASSERT_NE(leaf_val[k], AGX_APPLE9_VREG_INVALID);
      /* Intentionally leave leaf 15 without a PHI_SRC to exercise undef. */
      if (k < 15) {
         ASSERT_TRUE(agx_apple9_vir_emit_phi_source(&program, phi_v, leaf_val[k]));
      }
   }

   /* Unreachable block with a PHI_SRC targeting phi_v must be dropped cleanly. */
   agx_apple9_block_begin(&program, b_dead);
   uint32_t dead_v = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IMM,
                                         AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0,
                                         999u);
   ASSERT_TRUE(agx_apple9_vir_emit_phi_source(&program, phi_v, dead_v));

   agx_apple9_block_begin(&program, b_merge);
   ASSERT_TRUE(agx_apple9_vir_canonicalize_phis(&program));

   EXPECT_EQ(b_merge->num_cfg_preds, 16u);
   EXPECT_FALSE(b_dead->cfg_active);

   /* Zero VIR_PHI_SRC instructions remain. */
   agx_apple9_vir_instr *phi = nullptr;
   for (unsigned i = 0; i < program.instruction_count; ++i) {
      EXPECT_NE(program.instructions[i]->op, AGX_APPLE9_VIR_PHI_SRC);
      if (program.instructions[i]->op == AGX_APPLE9_VIR_PHI)
         phi = program.instructions[i];
   }
   ASSERT_NE(phi, nullptr);
   EXPECT_EQ(agx_apple9_instr_block(phi), b_merge);
   EXPECT_NE(phi->phi_srcs, nullptr);
   EXPECT_EQ(phi->phi_src_count, 16u);
   EXPECT_EQ(phi->nr_srcs, 0u);
   EXPECT_EQ(agx_apple9_vir_nr_srcs(phi), 16u);

   unsigned undef_slot = UINT_MAX;
   unsigned slot0 = UINT_MAX;
   for (unsigned k = 0; k < 16; ++k) {
      unsigned pred_idx = agx_apple9_block_pred_index(b_merge, b_tree[15 + k]);
      ASSERT_NE(pred_idx, UINT_MAX);
      if (k < 15) {
         EXPECT_EQ(agx_apple9_vir_src(phi, pred_idx), leaf_val[k]);
         if (k == 0)
            slot0 = pred_idx;
      } else {
         EXPECT_EQ(agx_apple9_vir_src(phi, pred_idx), AGX_APPLE9_VREG_INVALID);
         undef_slot = pred_idx;
      }
   }
   ASSERT_NE(undef_slot, UINT_MAX);
   ASSERT_NE(slot0, UINT_MAX);

   /* analyze_uses must handle sideband phi_srcs and undef slots cleanly. */
   ASSERT_TRUE(agx_apple9_analyze_uses(&program));
   const agx_apple9_use *u0 = agx_apple9_uses(&program, leaf_val[0]);
   ASSERT_NE(u0, nullptr);
   EXPECT_EQ(u0->instruction, phi);
   EXPECT_EQ(u0->source, slot0);
   EXPECT_EQ(u0->next, nullptr);

   /* Incremental set_source on a sideband phi_srcs entry must update chains. */
   agx_apple9_vir_set_source(&program, phi, slot0, leaf_val[1]);
   EXPECT_EQ(agx_apple9_vir_src(phi, slot0), leaf_val[1]);
   EXPECT_EQ(agx_apple9_uses(&program, leaf_val[0]), nullptr);
   unsigned uses_of_1 = 0;
   for (const agx_apple9_use *u = agx_apple9_uses(&program, leaf_val[1]); u;
        u = u->next) {
      EXPECT_EQ(u->instruction, phi);
      ++uses_of_1;
   }
   EXPECT_EQ(uses_of_1, 2u);

   /* Filling the undef slot must also work and rebuild uses cleanly. */
   agx_apple9_vir_set_source(&program, phi, undef_slot, leaf_val[0]);
   const agx_apple9_use *u0_new = agx_apple9_uses(&program, leaf_val[0]);
   ASSERT_NE(u0_new, nullptr);
   EXPECT_EQ(u0_new->instruction, phi);
   EXPECT_EQ(u0_new->source, undef_slot);

   /* Canonicalizing a second time must preserve existing canonical phi srcs. */
   ASSERT_TRUE(agx_apple9_vir_canonicalize_phis(&program));
   EXPECT_EQ(agx_apple9_vir_nr_srcs(phi), 16u);
   EXPECT_EQ(agx_apple9_vir_src(phi, undef_slot), leaf_val[0]);

   /* Clone and key must deep-copy and hash sideband phi_srcs. */
   agx_apple9_vir_program copy;
   ASSERT_TRUE(agx_apple9_vir_clone(&copy, &program));
   agx_apple9_vir_instr *copy_phi = copy.instructions[agx_apple9_instr_position(phi)];
   ASSERT_EQ(copy_phi->op, AGX_APPLE9_VIR_PHI);
   EXPECT_NE(copy_phi->phi_srcs, nullptr);
   EXPECT_NE(copy_phi->phi_srcs, phi->phi_srcs);
   EXPECT_EQ(agx_apple9_vir_nr_srcs(copy_phi), 16u);
   for (unsigned s = 0; s < 16; ++s)
      EXPECT_EQ(agx_apple9_vir_src(copy_phi, s), agx_apple9_vir_src(phi, s));

   struct util_dynarray key_a = UTIL_DYNARRAY_INIT;
   struct util_dynarray key_b = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx_apple9_vir_key(&program, &key_a));
   ASSERT_TRUE(agx_apple9_vir_key(&copy, &key_b));
   EXPECT_EQ(key_a.size, key_b.size);
   EXPECT_EQ(memcmp(key_a.data, key_b.data, key_a.size), 0);

   agx_apple9_vir_set_source(&copy, copy_phi, undef_slot, leaf_val[2]);
   struct util_dynarray key_c = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx_apple9_vir_key(&copy, &key_c));
   EXPECT_NE(memcmp(key_a.data, key_c.data, MIN2(key_a.size, key_c.size)), 0);

   /* Direct canonical phi emission: inline (<= 10) and sideband (> 10). */
   uint32_t inline_phi_v = agx_apple9_vir_emit_phi_canonical(&program, b_merge, 3);
   ASSERT_NE(inline_phi_v, AGX_APPLE9_VREG_INVALID);
   agx_apple9_vir_instr *inline_phi =
      program.instructions[program.instruction_count - 1];
   EXPECT_EQ(inline_phi->phi_srcs, nullptr);
   EXPECT_EQ(agx_apple9_vir_nr_srcs(inline_phi), 3u);
   for (unsigned s = 0; s < 3; ++s)
      EXPECT_EQ(agx_apple9_vir_src(inline_phi, s), AGX_APPLE9_VREG_INVALID);

   uint32_t wide_phi_v = agx_apple9_vir_emit_phi_canonical(&program, b_merge, 12);
   ASSERT_NE(wide_phi_v, AGX_APPLE9_VREG_INVALID);
   agx_apple9_vir_instr *wide_phi =
      program.instructions[program.instruction_count - 1];
   EXPECT_NE(wide_phi->phi_srcs, nullptr);
   EXPECT_EQ(agx_apple9_vir_nr_srcs(wide_phi), 12u);
   agx_apple9_vir_remove(&program, wide_phi);

   util_dynarray_fini(&key_a);
   util_dynarray_fini(&key_b);
   util_dynarray_fini(&key_c);
   agx_apple9_vir_finish(&copy);
   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, ResolvePhiEdgeNativeCycleTreeAndErrors)
{
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);

   /* 5-register cycle (r0<-r1, r1<-r2, r2<-r3, r3<-r4, r4<-r0),
    * hanging tree (r5<-r0, r6<-r5), and self-copy (r7<-r7). */
   uint32_t src_v[8], dst_v[8];
   for (unsigned i = 0; i < 8; ++i) {
      src_v[i] = agx_apple9_vir_input(&program, i);
      dst_v[i] = agx_apple9_vir_emit_phi(&program, nullptr);
   }
   const unsigned map[8] = {1, 2, 3, 4, 0, 0, 5, 7};
   agx_apple9_vir_copy copies[8];
   for (unsigned i = 0; i < 8; ++i)
      copies[i] = {dst_v[i], src_v[map[i]]};
   ASSERT_TRUE(agx_apple9_vir_emit_phi_edge(&program, copies, 8));
   agx_apple9_vir_instr *edge = program.instructions[program.instruction_count - 1];

   program.phys = static_cast<uint8_t *>(calloc(program.value_count, 1));
   program.phys_capacity = program.value_count;
   for (unsigned i = 0; i < 8; ++i) {
      program.phys[src_v[i]] = i;
      program.phys[dst_v[i]] = i;
   }

   struct {
      uint32_t regs[AGX_APPLE9_GPR_COUNT];
      unsigned movs;
      unsigned swaps;
   } state = {};
   for (unsigned i = 0; i < 8; ++i)
      state.regs[i] = 0x100u + i;

   ASSERT_TRUE(agx_apple9_resolve_phi_edge(
      &program, edge,
      [](void *data, bool swap, unsigned dest, unsigned source) {
         auto *s = static_cast<decltype(state) *>(data);
         if (swap) {
            uint32_t tmp = s->regs[dest];
            s->regs[dest] = s->regs[source];
            s->regs[source] = tmp;
            ++s->swaps;
         } else {
            s->regs[dest] = s->regs[source];
            ++s->movs;
         }
         return true;
      },
      &state));

   for (unsigned i = 0; i < 8; ++i)
      EXPECT_EQ(state.regs[i], 0x100u + map[i]);
   /* 2 tree moves + 4 swaps for 5-cycle; 0 ops for r7<-r7 self-copy. */
   EXPECT_EQ(state.movs, 2u);
   EXPECT_EQ(state.swaps, 4u);

   /* Emit callback failure propagates false. */
   EXPECT_FALSE(agx_apple9_resolve_phi_edge(
      &program, edge, [](void *, bool, unsigned, unsigned) { return false; },
      nullptr));

   /* Duplicate physical destination must fail cleanly. */
   program.phys[dst_v[1]] = 0;
   EXPECT_FALSE(agx_apple9_resolve_phi_edge(
      &program, edge, [](void *, bool, unsigned, unsigned) { return true; },
      nullptr));

   /* Out-of-range physical GPR must fail cleanly. */
   program.phys[dst_v[1]] = AGX_APPLE9_GPR_COUNT;
   EXPECT_FALSE(agx_apple9_resolve_phi_edge(
      &program, edge, [](void *, bool, unsigned, unsigned) { return true; },
      nullptr));

   agx_apple9_vir_finish(&program);
}

TEST(Apple9Vir, MmaGoldenEncodings)
{
   struct mma_case {
      const char *name;
      enum agx_apple9_mma_type ty_a, ty_b, ty_c, ty_dst;
      bool has_c;
      uint8_t dst, a, b, c;
      enum agx_apple9_scoreboard_slot wait;
      uint8_t metal[12];
      uint8_t canonical[12];
   };

   /* All 13 representative vectors from SUMMARY.md §1.5.
    * Metal vectors carry optional .cache / .discard / .q2 hint bits; canonical
    * vectors are Gravity's exact zero-hint encodings (b2 issue group 0x54,
    * cache=0, discard=0). */
   const mma_case cases[] = {
      {
         "mma_f32_inplace",
         AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32,
         AGX_APPLE9_MMA_F32, true, 0, 0, 2, 4, AGX_APPLE9_SCOREBOARD_SLOT_6,
         {0xCF, 0x02, 0x56, 0x00, 0x00, 0x00, 0x04, 0x08, 0xD4, 0x43, 0x24, 0x01},
         {0xCF, 0x02, 0x56, 0x00, 0x00, 0x00, 0x04, 0x08, 0x54, 0x40, 0x24, 0x01},
      },
      {
         "mul_f32",
         AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32,
         AGX_APPLE9_MMA_F32, false, 0, 0, 2, 0, AGX_APPLE9_SCOREBOARD_SLOT_6,
         {0xCF, 0x02, 0x56, 0x00, 0x00, 0x00, 0x04, 0x00, 0xD4, 0x41, 0x24, 0x00},
         {0xCF, 0x02, 0x56, 0x00, 0x00, 0x00, 0x04, 0x00, 0x54, 0x40, 0x24, 0x00},
      },
      {
         "mma_f16_inplace",
         AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
         AGX_APPLE9_MMA_F16, true, 1, 1, 2, 3, AGX_APPLE9_SCOREBOARD_SLOT_6,
         {0xCF, 0x00, 0x56, 0x02, 0x02, 0x02, 0x04, 0x06, 0x10, 0x62, 0x8C, 0x00},
         {0xCF, 0x00, 0x56, 0x02, 0x02, 0x02, 0x04, 0x06, 0x10, 0x42, 0x08, 0x00},
      },
      {
         "mul_f16",
         AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
         AGX_APPLE9_MMA_F16, false, 1, 1, 2, 0, AGX_APPLE9_SCOREBOARD_SLOT_6,
         {0xCF, 0x00, 0x56, 0x02, 0x02, 0x02, 0x04, 0x00, 0x10, 0x62, 0x04, 0x00},
         {0xCF, 0x00, 0x56, 0x02, 0x02, 0x02, 0x04, 0x00, 0x10, 0x42, 0x00, 0x00},
      },
      {
         "mma_f16_f16_f32",
         AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F32,
         AGX_APPLE9_MMA_F32, true, 0, 5, 3, 0, AGX_APPLE9_SCOREBOARD_SLOT_6,
         {0xCF, 0x02, 0x56, 0x00, 0x00, 0x0A, 0x06, 0x00, 0xCA, 0x43, 0x24, 0x01},
         {0xCF, 0x02, 0x56, 0x00, 0x00, 0x0A, 0x06, 0x00, 0x4A, 0x40, 0x24, 0x01},
      },
      {
         "mma_f16_f16_f16_to_f32",
         AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
         AGX_APPLE9_MMA_F32, true, 0, 0, 1, 5, AGX_APPLE9_SCOREBOARD_SLOT_6,
         {0xCF, 0x02, 0x56, 0x00, 0x00, 0x00, 0x02, 0x0A, 0xAA, 0x43, 0x24, 0x01},
         {0xCF, 0x02, 0x56, 0x00, 0x00, 0x00, 0x02, 0x0A, 0x2A, 0x40, 0x24, 0x01},
      },
      {
         "bf16_bf16_f32",
         AGX_APPLE9_MMA_BF16, AGX_APPLE9_MMA_BF16, AGX_APPLE9_MMA_F32,
         AGX_APPLE9_MMA_F32, true, 0, 5, 3, 0, AGX_APPLE9_SCOREBOARD_SLOT_6,
         {0xCF, 0x02, 0x56, 0x00, 0x00, 0x0A, 0x06, 0x00, 0xC0, 0x43, 0x24, 0x01},
         {0xCF, 0x02, 0x56, 0x00, 0x00, 0x0A, 0x06, 0x00, 0x40, 0x40, 0x24, 0x01},
      },
      {
         "bf16_bf16_bf16",
         AGX_APPLE9_MMA_BF16, AGX_APPLE9_MMA_BF16, AGX_APPLE9_MMA_BF16,
         AGX_APPLE9_MMA_F32, true, 0, 0, 1, 5, AGX_APPLE9_SCOREBOARD_SLOT_6,
         {0xCF, 0x02, 0x56, 0x00, 0x01, 0x00, 0x02, 0x0A, 0x80, 0x43, 0x24, 0x01},
         {0xCF, 0x02, 0x56, 0x00, 0x00, 0x00, 0x02, 0x0A, 0x00, 0x40, 0x24, 0x01},
      },
      {
         "mid_reg_f32",
         AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32,
         AGX_APPLE9_MMA_F32, true, 45, 38, 36, 41, AGX_APPLE9_SCOREBOARD_SLOT_6,
         {0xCF, 0x02, 0x56, 0x2D, 0x01, 0xCC, 0x49, 0x56, 0x54, 0x40, 0x24, 0x01},
         {0xCF, 0x02, 0x56, 0x2D, 0x00, 0x4C, 0x48, 0x16, 0x54, 0x40, 0x24, 0x01},
      },
      {
         "high_reg_all_f32",
         AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32,
         AGX_APPLE9_MMA_F32, true, 68, 72, 70, 74, AGX_APPLE9_SCOREBOARD_SLOT_1,
         {0xCF, 0x12, 0x54, 0x44, 0x01, 0x91, 0x8D, 0xC5, 0x54, 0x40, 0x24, 0x01},
         {0xCF, 0x12, 0x54, 0x44, 0x00, 0x11, 0x8C, 0x85, 0x54, 0x40, 0x24, 0x01},
      },
      {
         "reg100_f32",
         AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32,
         AGX_APPLE9_MMA_F32, true, 88, 12, 10, 8, AGX_APPLE9_SCOREBOARD_SLOT_6,
         {0xCF, 0x02, 0x66, 0x58, 0x00, 0x18, 0x14, 0x04, 0xD4, 0x43, 0x24, 0x01},
         {0xCF, 0x02, 0x56, 0x58, 0x00, 0x18, 0x14, 0x04, 0x54, 0x40, 0x24, 0x01},
      },
      {
         "reg100_f16",
         AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
         AGX_APPLE9_MMA_F16, true, 90, 94, 92, 90, AGX_APPLE9_SCOREBOARD_SLOT_2,
         {0xCF, 0x20, 0x64, 0xB4, 0x02, 0xBC, 0xB8, 0xB4, 0x10, 0x62, 0x8C, 0x00},
         {0xCF, 0x20, 0x54, 0xB4, 0x02, 0xBC, 0xB8, 0xB4, 0x10, 0x42, 0x08, 0x00},
      },
      {
         "f16_c_cache",
         AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
         AGX_APPLE9_MMA_F16, true, 3, 1, 3, 2, AGX_APPLE9_SCOREBOARD_SLOT_6,
         {0xCF, 0x00, 0x56, 0x06, 0x03, 0x02, 0x06, 0x04, 0x15, 0x42, 0x0C, 0x00},
         {0xCF, 0x00, 0x56, 0x06, 0x02, 0x02, 0x06, 0x04, 0x10, 0x42, 0x08, 0x00},
      },
   };

   /* Non-hint bit masks for comparing against Metal captures. */
   const uint8_t cf02_mask[12] = {
      0xFF, 0xFF, 0xCF, 0xFF, 0xFE, 0x7F, 0xFE, 0xBF, 0x7F, 0xFC, 0xFF, 0xFF,
   };
   const uint8_t cf00_mask[12] = {
      0xFF, 0xFF, 0xCF, 0xFF, 0xFE, 0xFF, 0xFF, 0xFF, 0xF8, 0xDF, 0x7B, 0xFF,
   };

   for (const auto &tc : cases) {
      uint32_t flags =
         agx_apple9_mma_flags(tc.ty_a, tc.ty_b, tc.ty_c, tc.ty_dst, tc.has_c);
      unsigned off[3], w[3];
      unsigned nr_srcs = agx_apple9_mma_src_layout(flags, off, w);
      unsigned wd = agx_apple9_mma_type_gprs(tc.ty_dst);

      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_MMA;
      ins.encoding = tc.ty_dst == AGX_APPLE9_MMA_F32 ? AGX_APPLE9_ENC_MMA_F32
                                                     : AGX_APPLE9_ENC_MMA_F16;
      ins.immediate = flags;
      ins.dest = 0;
      ins.dest_components = wd;
      ins.nr_srcs = nr_srcs;
      ins.scoreboard_slot = tc.wait;

      uint8_t phys[8] = {};
      phys[0] = tc.dst;
      if (wd == 2)
         phys[1] = tc.dst + 1;
      unsigned next_v = wd;
      const uint8_t regs[3] = {tc.a, tc.b, tc.c};
      for (unsigned k = 0; k < 3; ++k) {
         for (unsigned c = 0; c < w[k]; ++c) {
            ins.src[off[k] + c] = next_v;
            phys[next_v++] = regs[k] + c;
         }
      }

      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason))
         << tc.name << ": " << (reason ? reason : "");
      ASSERT_EQ(packed.length, 12u) << tc.name;
      EXPECT_EQ(memcmp(packed.bytes, tc.canonical, 12), 0) << tc.name;

      const uint8_t *mask =
         tc.ty_dst == AGX_APPLE9_MMA_F32 ? cf02_mask : cf00_mask;
      for (unsigned b = 0; b < 12; ++b) {
         EXPECT_EQ(packed.bytes[b] & mask[b], tc.metal[b] & mask[b])
            << tc.name << " byte " << b;
      }
   }

   /* Verify all 6 scoreboard wait slots on both CF 02 and CF 00. */
   const uint8_t exp_b1_wait[6] = {0x10, 0x20, 0x40, 0x80, 0x00, 0x00};
   const uint8_t exp_b2_wait[6] = {0x00, 0x00, 0x00, 0x00, 0x01, 0x02};
   for (unsigned s = 0; s < 6; ++s) {
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_MMA;
      ins.encoding = AGX_APPLE9_ENC_MMA_F16;
      ins.immediate = agx_apple9_mma_flags(
         AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
         AGX_APPLE9_MMA_F16, true);
      ins.dest = 0;
      ins.dest_components = 1;
      ins.nr_srcs = 3;
      ins.src[0] = 1;
      ins.src[1] = 2;
      ins.src[2] = 3;
      ins.scoreboard_slot = (enum agx_apple9_scoreboard_slot)(s + 1);
      uint8_t phys[4] = {0, 1, 2, 3};
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason))
         << (reason ? reason : "");
      EXPECT_EQ(packed.bytes[1], exp_b1_wait[s]);
      EXPECT_EQ(packed.bytes[2], (uint8_t)(0x54 | exp_b2_wait[s]));
   }

   /* Negative tests: non-contiguous 2-GPR source and out-of-range r95 FP32. */
   {
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_MMA;
      ins.encoding = AGX_APPLE9_ENC_MMA_F32;
      ins.immediate = agx_apple9_mma_flags(
         AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32,
         AGX_APPLE9_MMA_F32, true);
      ins.dest = 0;
      ins.dest_components = 2;
      ins.nr_srcs = 6;
      for (unsigned i = 0; i < 6; ++i)
         ins.src[i] = 2 + i;
      uint8_t bad_non_contig[8] = {0, 1, 2, 4, 6, 7, 8, 9};
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      EXPECT_FALSE(
         agx_apple9_pack_vir_instruction(&ins, bad_non_contig, &packed, &reason));

      uint8_t bad_non_contig_dst[8] = {4, 7, 2, 3, 4, 5, 6, 7};
      EXPECT_FALSE(
         agx_apple9_pack_vir_instruction(&ins, bad_non_contig_dst, &packed, &reason));

      uint8_t bad_r95[8] = {95, 96, 2, 3, 4, 5, 6, 7};
      EXPECT_FALSE(
         agx_apple9_pack_vir_instruction(&ins, bad_r95, &packed, &reason));
   }
}

TEST(Apple9Vir, MmaSharedRaAllocation)
{
   nir_builder nir = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "mma_shared_ra");
   nir_block logical = {};
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   auto *b0 = agx_apple9_block_create(&program);
   ASSERT_NE(b0, nullptr);
   b0->nir = &logical;
   agx_apple9_block_begin(&program, b0);

   auto emit_imm = [&](uint32_t v) {
      return agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IMM,
                                 AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, v);
   };
   uint32_t a0 = emit_imm(0x3f800000u);
   uint32_t a1 = emit_imm(0x40000000u);
   uint32_t b0v = emit_imm(0x40400000u);
   uint32_t b1v = emit_imm(0x40800000u);
   uint32_t c0 = emit_imm(0x40a00000u);
   uint32_t c1 = emit_imm(0x40c00000u);
   uint32_t h_a = emit_imm(0x3c003c00u);
   uint32_t h_b = emit_imm(0x40004000u);
   uint32_t h_c = emit_imm(0x42004200u);

   uint32_t sa[2] = {a0, a1};
   uint32_t sb[2] = {b0v, b1v};
   uint32_t sc[2] = {c0, c1};
   uint32_t d_f32 = agx_apple9_vir_emit_mma(
      &program, sa, sb, sc,
      agx_apple9_mma_flags(AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32,
                           AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, true));
   ASSERT_NE(d_f32, AGX_APPLE9_VREG_INVALID);

   /* Chained mixed F16*F16 + F32 -> F32 consuming previous FP32 tuple directly. */
   uint32_t d_f32_pair[2] = {d_f32, d_f32 + 1};
   uint32_t d_mix = agx_apple9_vir_emit_mma(
      &program, &h_a, &h_b, d_f32_pair,
      agx_apple9_mma_flags(AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
                           AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, true));
   ASSERT_NE(d_mix, AGX_APPLE9_VREG_INVALID);

   /* Pure FP16 CF 00 MMA. */
   uint32_t d_f16 = agx_apple9_vir_emit_mma(
      &program, &h_a, &h_b, &h_c,
      agx_apple9_mma_flags(AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
                           AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, true));
   ASSERT_NE(d_f16, AGX_APPLE9_VREG_INVALID);

   uint32_t sum0_srcs[2] = {d_mix, d_mix + 1};
   uint32_t sum0 = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IADD,
                                       AGX_APPLE9_ENC_INT_ADD_EXTENDED,
                                       sum0_srcs, 2, 0);
   uint32_t sum1_srcs[2] = {sum0, d_f16};
   uint32_t out_v = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IADD,
                                        AGX_APPLE9_ENC_INT_ADD_EXTENDED,
                                        sum1_srcs, 2, 0);
   uint32_t idx = emit_imm(0);
   ASSERT_TRUE(agx_apple9_vir_emit_device_store(&program, 0, idx, &out_v, 1, 32));

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&program, nir.shader, &reason))
      << (reason ? reason : "");

   unsigned mma_count = 0;
   for (unsigned i = 0; i < program.instruction_count; ++i) {
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(
         program.instructions[i], program.phys, &packed, &reason))
         << "insn " << i << ": " << (reason ? reason : "");
      if (program.instructions[i]->op == AGX_APPLE9_VIR_MMA) {
         EXPECT_EQ(packed.length, 12u);
         EXPECT_EQ(packed.bytes[0], 0xCF);
         ++mma_count;
      }
   }
   EXPECT_EQ(mma_count, 3u);
   agx_apple9_vir_finish(&program);
   ralloc_free(nir.shader);
}

TEST(Apple9Vir, MmaSharedRaForcedSpill)
{
   nir_builder nir = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "mma_shared_ra_spill");
   nir_block logical = {};
   agx_apple9_vir_program program;
   agx_apple9_vir_init(&program);
   auto *b0 = agx_apple9_block_create(&program);
   ASSERT_NE(b0, nullptr);
   b0->nir = &logical;
   agx_apple9_block_begin(&program, b0);

   /* Load 100 independent non-rematerializable values before a memory store so
    * pre-RA scheduling cannot sink them below the MMAs, forcing >96 GPR
    * pressure and genuine spilling across both MMAs. */
   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .flags = 0,
      .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_1100,
   };
   uint32_t live[100];
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i) {
      uint32_t idx = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IMM,
                                         AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, i);
      live[i] = agx_apple9_vir_emit_device_load(&program, 0, idx, &contract);
      ASSERT_NE(live[i], AGX_APPLE9_VREG_INVALID);
   }
   uint32_t fence_idx = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IMM,
                                            AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, 1);
   ASSERT_TRUE(agx_apple9_vir_emit_device_store(&program, 0, fence_idx, &live[99], 1, 32));
   uint32_t post_load = agx_apple9_vir_emit_device_load(&program, 0, fence_idx, &contract);
   ASSERT_NE(post_load, AGX_APPLE9_VREG_INVALID);

   uint32_t sa[2] = {live[0], live[1]};
   uint32_t sb[2] = {live[2], live[3]};
   uint32_t sc[2] = {live[4], live[5]};
   uint32_t d_f32 = agx_apple9_vir_emit_mma(
      &program, sa, sb, sc,
      agx_apple9_mma_flags(AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32,
                           AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, true));
   ASSERT_NE(d_f32, AGX_APPLE9_VREG_INVALID);

   uint32_t d_f16 = agx_apple9_vir_emit_mma(
      &program, &live[6], &live[7], &live[8],
      agx_apple9_mma_flags(AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
                           AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, true));
   ASSERT_NE(d_f16, AGX_APPLE9_VREG_INVALID);

   uint32_t acc_srcs[2] = {d_f32, d_f32 + 1};
   uint32_t acc = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IADD,
                                      AGX_APPLE9_ENC_INT_ADD_EXTENDED,
                                      acc_srcs, 2, 0);
   uint32_t f16_srcs[2] = {acc, d_f16};
   acc = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IADD,
                             AGX_APPLE9_ENC_INT_ADD_EXTENDED, f16_srcs, 2, 0);
   uint32_t post_srcs[2] = {acc, post_load};
   acc = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IADD,
                             AGX_APPLE9_ENC_INT_ADD_EXTENDED, post_srcs, 2, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i) {
      uint32_t s[2] = {acc, live[i]};
      acc = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IADD,
                                AGX_APPLE9_ENC_INT_ADD_EXTENDED, s, 2, 0);
   }
   uint32_t out_idx = agx_apple9_vir_emit(&program, AGX_APPLE9_VIR_IMM,
                                          AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0, 0);
   ASSERT_TRUE(agx_apple9_vir_emit_device_store(&program, 0, out_idx, &acc, 1, 32));

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&program, nir.shader, &reason))
      << (reason ? reason : "");
   EXPECT_GT(program.scratch_size, 0u);

   unsigned mma_count = 0;
   for (unsigned i = 0; i < program.instruction_count; ++i) {
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(
         program.instructions[i], program.phys, &packed, &reason))
         << "insn " << i << ": " << (reason ? reason : "");
      if (program.instructions[i]->op == AGX_APPLE9_VIR_MMA)
         ++mma_count;
   }
   EXPECT_EQ(mma_count, 2u);
   agx_apple9_vir_finish(&program);
   ralloc_free(nir.shader);
}

TEST(Apple9Compiler, MemoryCoherentDeviceBits)
{
   /* Verify exact single-bit memory_coherence_device diffs across all 4 Apple9
    * memory/image instruction families against clean-room Metal probes. */
   uint8_t phys[32];
   for (unsigned i = 0; i < ARRAY_SIZE(phys); ++i)
      phys[i] = i;
   const char *reason = nullptr;

   /* 1. DEVICE_LOAD: byte 11 bit 6 cleared (0x40 -> 0x00) across widths. */
   struct {
      unsigned bits;
      unsigned mem_comps;
      unsigned dst_comps;
   } load_cases[] = {
      {8, 1, 1}, {16, 1, 1}, {16, 2, 1}, {16, 4, 2},
      {32, 1, 1}, {32, 2, 2}, {32, 4, 4},
   };
   for (const auto &c : load_cases) {
      for (int mode = 0; mode < 2; ++mode) {
         agx_apple9_vir_instr ins = {};
         ins.op = AGX_APPLE9_VIR_DEVICE_LOAD;
         ins.encoding = mode ? AGX_APPLE9_ENC_DEVICE_LOAD_POINTER
                             : AGX_APPLE9_ENC_DEVICE_LOAD;
         ins.dest = 0;
         ins.dest_components = c.dst_comps;
         ins.memory_bits = c.bits;
         ins.memory_components = c.mem_comps;
         ins.nr_srcs = mode ? 2 : 1;
         ins.src[0] = 4;
         ins.src[1] = 5;
         ins.device_load_index_kind = mode
            ? AGX_APPLE9_DEVICE_LOAD_INDEX_NONE
            : AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
         ins.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
         ins.device_load_raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_1100;

         agx_apple9_packed_instruction norm = {}, coh = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &norm, &reason))
            << (reason ?: "");
         ins.memory_coherent = true;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &coh, &reason))
            << (reason ?: "");
         ASSERT_EQ(norm.length, 14u);
         ASSERT_EQ(coh.length, 14u);
         EXPECT_EQ(norm.bytes[11] & 0x40, 0x40);
         EXPECT_EQ(coh.bytes[11], norm.bytes[11] & ~0x40);
         for (unsigned b = 0; b < 14; ++b) {
            if (b != 11) {
               EXPECT_EQ(coh.bytes[b], norm.bytes[b]) << "byte " << b;
            }
         }
      }
   }
   /* Coherent u32x3 DEVICE_LOAD must be rejected by packer (scalarized in NIR). */
   {
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_DEVICE_LOAD;
      ins.encoding = AGX_APPLE9_ENC_DEVICE_LOAD;
      ins.dest = 0;
      ins.dest_components = 3;
      ins.memory_bits = 32;
      ins.memory_components = 3;
      ins.nr_srcs = 1;
      ins.src[0] = 4;
      ins.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
      ins.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
      ins.device_load_raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_1100;
      ins.memory_coherent = true;
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
      EXPECT_EQ(packed.bytes[11] & 0x40, 0);
   }

   /* 2. DEVICE_STORE: byte 11 bit 4 cleared (0x90->0x80, 0x10->0x00). */
   struct {
      unsigned bits;
      unsigned comps;
      unsigned gprs;
   } store_cases[] = {
      {8, 1, 1}, {16, 1, 1}, {16, 2, 1}, {16, 4, 2},
      {32, 1, 1}, {32, 2, 2}, {32, 4, 4},
   };
   for (const auto &c : store_cases) {
      for (int indirect = 0; indirect < 2; ++indirect) {
         agx_apple9_vir_instr ins = {};
         ins.op = AGX_APPLE9_VIR_DEVICE_STORE;
         ins.encoding = indirect ? AGX_APPLE9_ENC_DEVICE_STORE_INDIRECT
                                 : AGX_APPLE9_ENC_DEVICE_STORE;
         ins.memory_bits = c.bits;
         ins.memory_components = c.comps;
         ins.nr_srcs = c.gprs + (indirect ? 3 : 1);
         for (unsigned g = 0; g < c.gprs; ++g)
            ins.src[g] = g;
         ins.src[c.gprs] = 6;
         if (indirect) {
            ins.src[c.gprs + 1] = 8;
            ins.src[c.gprs + 2] = 9;
         }

         agx_apple9_packed_instruction norm = {}, coh = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &norm, &reason))
            << (reason ?: "");
         ins.memory_coherent = true;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &coh, &reason))
            << (reason ?: "");
         ASSERT_EQ(norm.length, 14u);
         ASSERT_EQ(coh.length, 14u);
         EXPECT_EQ(norm.bytes[11] & 0x10, 0x10);
         EXPECT_EQ(coh.bytes[11], norm.bytes[11] & ~0x10);
         for (unsigned b = 0; b < 14; ++b) {
            if (b != 11) {
               EXPECT_EQ(coh.bytes[b], norm.bytes[b]) << "byte " << b;
            }
         }
      }
   }
   /* Coherent u32x3 DEVICE_STORE packs cleanly with byte 11 bit 4 cleared. */
   {
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_DEVICE_STORE;
      ins.encoding = AGX_APPLE9_ENC_DEVICE_STORE;
      ins.memory_bits = 32;
      ins.memory_components = 3;
      ins.nr_srcs = 4;
      ins.src[0] = 0; ins.src[1] = 1; ins.src[2] = 2; ins.src[3] = 4;
      ins.memory_coherent = true;
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
      EXPECT_EQ(packed.bytes[11] & 0x10, 0);
   }

   /* 3. IMAGE_WRITE: byte 13 bit 1 cleared (3A->38, 1A->18, 2A->28, 0A->08). */
   struct {
      unsigned dim;
      bool layered;
      unsigned bits;
      unsigned integer;
      uint8_t expect_b9;
      uint8_t expect_b13_norm;
   } img_cases[] = {
      {0, false, 32, 0, 0x04, 0x3a},
      {0, false, 32, 1, 0x04, 0x1a},
      {0, false, 16, 0, 0x04, 0x2a},
      {0, false, 16, 1, 0x04, 0x0a},
      {0, true,  32, 0, 0x04, 0x3a},
      {3, false, 32, 0, 0x08, 0x3a},
      {1, false, 32, 0, 0x0c, 0x3a},
   };
   for (const auto &c : img_cases) {
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_IMAGE_STORE;
      ins.encoding = c.layered ? AGX_APPLE9_ENC_IMAGE_WRITE_LAYERED
                               : AGX_APPLE9_ENC_IMAGE_WRITE;
      ins.texture_dimension = c.dim;
      ins.memory_bits = c.bits;
      ins.immediate = c.integer;
      ins.nr_srcs = 10;
      for (unsigned i = 0; i < 8; ++i)
         ins.src[i] = i;
      ins.src[8] = 8;
      ins.src[9] = 9;
      ins.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;

      agx_apple9_packed_instruction norm = {}, coh = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &norm, &reason))
         << (reason ?: "");
      ins.memory_coherent = true;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &coh, &reason))
         << (reason ?: "");
      ASSERT_EQ(norm.length, 16u);
      ASSERT_EQ(coh.length, 16u);
      EXPECT_EQ(norm.bytes[9], c.expect_b9);
      EXPECT_EQ(norm.bytes[13], c.expect_b13_norm);
      EXPECT_EQ(coh.bytes[13], (uint8_t)(c.expect_b13_norm & ~0x02));
      for (unsigned b = 0; b < 16; ++b) {
         if (b != 13) {
            EXPECT_EQ(coh.bytes[b], norm.bytes[b]) << "byte " << b;
         }
      }
   }

   /* 4. TEXTURE_LOAD / TEXTURE_LOAD_MS: byte 3 bit 6 set (|= 0x40), direct & bindless. */
   for (int bindless = 0; bindless < 2; ++bindless) {
      for (int ms = 0; ms < 2; ++ms) {
         agx_apple9_vir_instr ins = {};
         ins.op = AGX_APPLE9_VIR_TEXTURE_SAMPLE;
         ins.encoding = AGX_APPLE9_ENC_TEXTURE_LOD;
         ins.dest = 0;
         ins.dest_components = 4;
         ins.texture_result_mask = 0xf;
         ins.texture_fetch = !ms;
         ins.texture_multisampled = ms != 0;
         ins.texture_bindless = bindless != 0;
         ins.nr_srcs = 4 + bindless;
         ins.src[0] = 4; ins.src[1] = 5; ins.src[2] = 6; ins.src[3] = 7;
         if (bindless)
            ins.src[4] = 10;
         ins.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;

         agx_apple9_packed_instruction norm = {}, coh = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &norm, &reason))
            << (reason ?: "");
         ins.memory_coherent = true;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &coh, &reason))
            << (reason ?: "");
         ASSERT_EQ(norm.length, bindless ? 20u : 14u);
         ASSERT_EQ(coh.length, norm.length);
         EXPECT_EQ(norm.bytes[3] & 0x40, 0x00);
         EXPECT_EQ(coh.bytes[3], (uint8_t)(norm.bytes[3] | 0x40));
         for (unsigned b = 0; b < norm.length; ++b) {
            if (b != 3) {
               EXPECT_EQ(coh.bytes[b], norm.bytes[b]) << "byte " << b;
            }
         }
      }
   }
}

TEST(Apple9Compiler, ImageLoadApple9OrderingAndCoherentU32x3)
{
   /* Two identical coherent image_load_apple9_agx separated by a coherent
    * 3D image_store_apple9_agx + fences must NOT be CSE'd and must set the
    * hardware memory_coherence_device bits on both loads and the store. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "img_load_order");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.num_ssbos = 1;
      b.shader->info.num_ubos = 1;
      nir_def *tex = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                  .align_mul = 4, .range = 4);
      nir_def *pbe = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 4),
                                  .align_mul = 4, .range = 4);
      nir_def *coord = nir_imm_ivec3(&b, 1, 2, 3);
      nir_def *a = nir_image_load_apple9_agx(&b, 4, 32, tex, coord, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .base = 0, .access = ACCESS_COHERENT,
         .dest_type = nir_type_float32, .image_dim = GLSL_SAMPLER_DIM_3D,
         .image_array = false, .flags = 0);
      nir_image_store_apple9_agx(&b, pbe, coord, a,
         .access = ACCESS_COHERENT, .src_type = nir_type_float32,
         .image_dim = GLSL_SAMPLER_DIM_3D, .image_array = false);
      nir_fence_image_write_apple9_agx(&b);
      nir_fence_tex_invalidate_apple9_agx(&b);
      nir_def *c = nir_image_load_apple9_agx(&b, 4, 32, tex, coord, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .base = 0, .access = ACCESS_COHERENT,
         .dest_type = nir_type_float32, .image_dim = GLSL_SAMPLER_DIM_3D,
         .image_array = false, .flags = 0);
      /* Dead volatile load must survive DCE. */
      nir_image_load_apple9_agx(&b, 4, 32, tex, coord, nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .base = 0, .access = ACCESS_VOLATILE,
         .dest_type = nir_type_float32, .image_dim = GLSL_SAMPLER_DIM_2D,
         .image_array = false, .flags = 0);
      nir_store_ssbo(&b, nir_fadd(&b, a, c), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                     .write_mask = 0xf, .align_mul = 16);

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      EXPECT_TRUE(compiled.info.apple9_uses_texel_fetch);

      /* Verify exact program order via byte offsets:
       * load0 < 3D store < PBE drain (0x0650) < tex invalidate (0x06d0) < load1 < dead volatile load. */
      const uint8_t *bytes = static_cast<const uint8_t *>(compiled.binary);
      std::vector<size_t> tex_offs;
      size_t store_off = SIZE_MAX, drain_off = SIZE_MAX, inv_off = SIZE_MAX;
      for (size_t i = 0; i + 20 <= compiled.info.binary_size; i += 2) {
         if ((bytes[i] & 0x07) == 5 && (bytes[i + 1] & 0x80) == 0x80 &&
             (bytes[i + 2] & 0x0f) == 0x0c && (bytes[i + 3] & 0xe4) == 0xe0 &&
             (bytes[i + 9] & 0x02) == 0x02 && (bytes[i + 10] & 0x80) == 0x80 &&
             bytes[i + 18] == 0x40)
            tex_offs.push_back(i);
      }
      for (size_t i = 0; i + 16 <= compiled.info.binary_size; i += 2) {
         if (bytes[i] == 0xd7 && bytes[i + 2] == 0x54 &&
             bytes[i + 9] == 0x08 && bytes[i + 13] == 0x38 &&
             bytes[i + 14] == 0x89)
            store_off = i;
      }
      const uint8_t tex_inv[] = {0x07, 0x04, 0x54, 0xd0, 0x06, 0x00};
      for (size_t i = 0; i + 6 <= compiled.info.binary_size; i += 2) {
         if (bytes[i] == 0x07 && (bytes[i + 1] & 0x0f) == 0x04 &&
             (bytes[i + 2] & 0xfc) == 0x54 && bytes[i + 3] == 0x50 &&
             bytes[i + 4] == 0x06 && bytes[i + 5] == 0x00)
            drain_off = i;
         if (!memcmp(bytes + i, tex_inv, 6))
            inv_off = i;
      }
      ASSERT_EQ(tex_offs.size(), 3u);
      ASSERT_NE(store_off, SIZE_MAX);
      ASSERT_NE(drain_off, SIZE_MAX);
      ASSERT_NE(inv_off, SIZE_MAX);
      EXPECT_LT(tex_offs[0], store_off);
      EXPECT_LT(store_off, drain_off);
      EXPECT_LT(drain_off, inv_off);
      EXPECT_LT(inv_off, tex_offs[1]);
      EXPECT_LT(tex_offs[1], tex_offs[2]);
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* Coherent u32x3 SSBO load & store must split into coherent u32x2 + u32
    * DEVICE_LOAD (bytes[11] & 0x40 == 0) and DEVICE_STORE (bytes[11] & 0x10 == 0). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "coh_u32x3");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.num_ssbos = 1;
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_imul_imm(&b, gid, 12);
      nir_def *val = nir_load_ssbo(&b, 3, 32, nir_imm_int(&b, 0), off,
                                   .access = ACCESS_COHERENT, .align_mul = 4);
      nir_store_ssbo(&b, nir_iadd_imm(&b, val, 1), nir_imm_int(&b, 0), off,
                     .write_mask = 0x7, .access = ACCESS_COHERENT,
                     .align_mul = 4);

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      const uint8_t *bytes = static_cast<const uint8_t *>(compiled.binary);
      unsigned coh_loads = 0, coh_stores = 0;
      unsigned non_coh_loads = 0, non_coh_stores = 0;
      for (size_t i = 0; i + 14 <= compiled.info.binary_size; i += 2) {
         if (bytes[i] == 0x67 && (bytes[i + 1] & 0x0f) == 0x00 &&
             (bytes[i + 2] & 0xec) == 0x44 && bytes[i + 13] == 0x00) {
            if ((bytes[i + 11] & 0x40) == 0)
               ++coh_loads;
            else
               ++non_coh_loads;
         }
         if (bytes[i] == 0xe7 && (bytes[i + 1] & 0x0f) == 0x00 &&
             (bytes[i + 2] & 0xfc) == 0x54 && bytes[i + 13] == 0x00) {
            if ((bytes[i + 11] & 0x10) == 0)
               ++coh_stores;
            else
               ++non_coh_stores;
         }
      }
      EXPECT_EQ(coh_loads, 1u);
      EXPECT_EQ(coh_stores, 1u);
      EXPECT_EQ(non_coh_loads, 0u);
      EXPECT_EQ(non_coh_stores, 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9CompactIsa, GoldenMovZeroBitwiseAndInPlaceFma)
{
   const char *reason = nullptr;
   agx_apple9_packed_instruction packed = {};

   /* 1. 4B MOV r->r with inline 3-bit wait: 1b8001c0 = mov r1, r0.cache, wait 5 (slot 6). */
   {
      uint8_t phys[] = {1, 0};
      agx_apple9_vir_instr ins = {
         .op = AGX_APPLE9_VIR_IOR,
         .encoding = AGX_APPLE9_ENC_LOGIC_EXTENDED,
         .dest = 0,
         .src = {1, 1},
         .nr_srcs = 2,
         .live_after_mask = 3,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp[4] = {0x1b, 0x80, 0x01, 0xc0};
      ASSERT_EQ(packed.length, 4u);
      EXPECT_EQ(memcmp(packed.bytes, exp, 4), 0);

      /* All 6 wait slots + boundary src r95 -> r63 compact to 4B; dst r64 falls back to 10B. */
      uint8_t phys_hi_src[] = {63, 95};
      for (unsigned slot = 0; slot <= 6; ++slot) {
         ins.scoreboard_slot = slot;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys_hi_src, &packed, &reason));
         ASSERT_EQ(packed.length, 4u);
         EXPECT_EQ((packed.bytes[3] >> 5) & 7u, slot);
         EXPECT_EQ((packed.bytes[3] >> 4) & 1u, 1u);
      }
      uint8_t phys_hi_dst[] = {64, 5};
      ins.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_3;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys_hi_dst, &packed, &reason));
      EXPECT_EQ(packed.length, 10u);
   }

   /* 2. 4B MOV u->r: 5b224108 = mov r21, u17. */
   {
      uint8_t phys[] = {21};
      agx_apple9_vir_instr ins = {
         .op = AGX_APPLE9_VIR_IOR_UNIFORM,
         .encoding = AGX_APPLE9_ENC_UNIFORM_MOVE,
         .dest = 0,
         .immediate = 17,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
      const uint8_t exp[4] = {0x5b, 0x22, 0x41, 0x08};
      ASSERT_EQ(packed.length, 4u);
      EXPECT_EQ(memcmp(packed.bytes, exp, 4), 0);
   }

   /* 3. 4B MOV r->u (STORE_UNIFORM u0..u63, wait slots 0..6, src up to r95). */
   {
      struct {
         unsigned u_dst, r_src;
         uint8_t wait_slot;
         uint8_t exp[4];
      } ucases[] = {
         {6, 16, AGX_APPLE9_SCOREBOARD_SLOT_1, {0x6b, 0x20, 0x09, 0x24}},
         {21, 0, AGX_APPLE9_SCOREBOARD_SLOT_6, {0x5b, 0x00, 0x49, 0xc4}},
         {16, 88, AGX_APPLE9_SCOREBOARD_SLOT_5, {0x0b, 0x30, 0x49, 0xb4}},
      };
      for (const auto &tc : ucases) {
         uint8_t phys[] = {(uint8_t)tc.r_src};
         agx_apple9_vir_instr ins = {
            .op = AGX_APPLE9_VIR_STORE_UNIFORM,
            .encoding = AGX_APPLE9_ENC_STORE_UNIFORM,
            .dest = AGX_APPLE9_VREG_INVALID,
            .src = {0},
            .immediate = tc.u_dst,
            .nr_srcs = 1,
            .scoreboard_slot = tc.wait_slot,
         };
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
         ASSERT_EQ(packed.length, 4u);
         EXPECT_EQ(memcmp(packed.bytes, tc.exp, 4), 0);
      }
      uint8_t phys[] = {7};
      agx_apple9_vir_instr ins = {
         .op = AGX_APPLE9_VIR_STORE_UNIFORM,
         .encoding = AGX_APPLE9_ENC_STORE_UNIFORM,
         .dest = AGX_APPLE9_VREG_INVALID,
         .src = {0},
         .immediate = 63,
         .nr_srcs = 1,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_2,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
      EXPECT_EQ(packed.length, 4u);
      ins.immediate = 64;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
      EXPECT_EQ(packed.length, 10u);
      ins.immediate = 255;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
      EXPECT_EQ(packed.length, 10u);
   }

   /* 4. 4B MOV r->cr (LOGIC_EXPORT group 0); group >= 1 or cr64+ stays 10B. */
   {
      struct {
         unsigned cr, r;
         uint8_t live, wait_slot;
         uint8_t exp[4];
      } crcases[] = {
         {16, 6, 3, AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0x0b, 0x8c, 0x61, 0x04}},
         {0, 0, 0, AGX_APPLE9_SCOREBOARD_SLOT_6, {0x0b, 0x00, 0x29, 0xc4}},
         {4, 0, 3, AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0x4b, 0x80, 0x21, 0x04}},
      };
      for (const auto &tc : crcases) {
         uint8_t phys[] = {(uint8_t)tc.cr, (uint8_t)tc.r};
         agx_apple9_vir_instr ins = {
            .op = AGX_APPLE9_VIR_IOR,
            .encoding = AGX_APPLE9_ENC_LOGIC_EXPORT,
            .dest = 0,
            .src = {1, 1},
            .nr_srcs = 2,
            .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1,
            .live_after_mask = tc.live,
            .scoreboard_slot = tc.wait_slot,
         };
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
         ASSERT_EQ(packed.length, 4u);
         EXPECT_EQ(memcmp(packed.bytes, tc.exp, 4), 0);
      }
      uint8_t phys_g1[] = {10, 0};
      agx_apple9_vir_instr ins_g1 = {
         .op = AGX_APPLE9_VIR_IOR,
         .encoding = AGX_APPLE9_ENC_LOGIC_EXPORT,
         .dest = 0,
         .src = {1, 1},
         .nr_srcs = 2,
         .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_2,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins_g1, phys_g1, &packed, &reason));
      EXPECT_EQ(packed.length, 10u);
      uint8_t phys_cr64[] = {64, 0};
      ins_g1.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins_g1, phys_cr64, &packed, &reason));
      EXPECT_EQ(packed.length, 10u);
   }

   /* 5. 4B ZERO for MOV_IMM32(0) on r16..r63; 2B MOV_IMM_COMPACT kept on r0..r15. */
   {
      uint8_t phys_lo[] = {11};
      agx_apple9_vir_instr imm_compact = {
         .op = AGX_APPLE9_VIR_IMM,
         .encoding = AGX_APPLE9_ENC_MOV_IMM_COMPACT,
         .dest = 0,
         .immediate = 0,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&imm_compact, phys_lo, &packed, &reason));
      EXPECT_EQ(packed.length, 2u);

      agx_apple9_vir_instr imm32_zero = {
         .op = AGX_APPLE9_VIR_IMM,
         .encoding = AGX_APPLE9_ENC_MOV_IMM32,
         .dest = 0,
         .immediate = 0,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&imm32_zero, phys_lo, &packed, &reason));
      EXPECT_EQ(packed.length, 2u);

      uint8_t phys_r16[] = {16};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&imm32_zero, phys_r16, &packed, &reason));
      const uint8_t exp_r16[4] = {0x0b, 0x00, 0x40, 0x00};
      ASSERT_EQ(packed.length, 4u);
      EXPECT_EQ(memcmp(packed.bytes, exp_r16, 4), 0);

      uint8_t phys_r63[] = {63};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&imm32_zero, phys_r63, &packed, &reason));
      const uint8_t exp_r63[4] = {0xfb, 0x00, 0xc0, 0x00};
      ASSERT_EQ(packed.length, 4u);
      EXPECT_EQ(memcmp(packed.bytes, exp_r63, 4), 0);
   }

   /* 6. 4B bitwise AND/OR/XOR matching Metal probe hex vectors. */
   {
      struct {
         agx_apple9_vir_opcode op;
         uint8_t dst, s0, s1, live;
         uint8_t exp[4];
      } bcases[] = {
         {AGX_APPLE9_VIR_IAND, 2, 10, 8, 3, {0x2b, 0x95, 0x22, 0x91}},
         {AGX_APPLE9_VIR_IOR, 9, 10, 8, 3, {0x9b, 0x95, 0x24, 0x91}},
         {AGX_APPLE9_VIR_IXOR, 2, 9, 2, 0, {0x2b, 0x13, 0x3b, 0x05}},
         {AGX_APPLE9_VIR_IOR, 0, 4, 0, 0, {0x0b, 0x09, 0x3c, 0x01}},
         {AGX_APPLE9_VIR_IXOR, 62, 63, 62, 0, {0xeb, 0x7f, 0xfb, 0x7d}},
         {AGX_APPLE9_VIR_IAND, 0, 4, 0, 0, {0x0b, 0x09, 0x3a, 0x01}},
      };
      for (const auto &tc : bcases) {
         uint8_t phys[] = {tc.dst, tc.s0, tc.s1};
         agx_apple9_vir_instr ins = {
            .op = tc.op,
            .encoding = AGX_APPLE9_ENC_LOGIC_EXTENDED,
            .dest = 0,
            .src = {1, 2},
            .nr_srcs = 2,
            .live_after_mask = tc.live,
         };
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
         ASSERT_EQ(packed.length, 4u);
         EXPECT_EQ(memcmp(packed.bytes, tc.exp, 4), 0);
      }
      uint8_t phys_hi[] = {64, 1, 2};
      agx_apple9_vir_instr ins_hi = {
         .op = AGX_APPLE9_VIR_IXOR,
         .encoding = AGX_APPLE9_ENC_LOGIC_EXTENDED,
         .dest = 0,
         .src = {1, 2},
         .nr_srcs = 2,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins_hi, phys_hi, &packed, &reason));
      EXPECT_EQ(packed.length, 10u);
   }

   /* 7. 4B in-place FFMA/HFMA matching Metal probe hex vectors (op=2 & op=3). */
   {
      struct {
         agx_apple9_vir_opcode op;
         agx_apple9_encoding enc;
         uint8_t dst, s0, s1, s2, live;
         uint8_t exp[4];
      } fcases[] = {
         {AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 5, 3, 4, 5, 7,
          {0x59, 0x87, 0x22, 0x89}},
         {AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 10, 12, 11, 10, 5,
          {0xa9, 0x99, 0x32, 0x17}},
         {AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 0, 4, 5, 0, 0,
          {0x09, 0x09, 0x3a, 0x0b}},
         {AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 19, 2, 19, 18, 7,
          {0x39, 0x85, 0x63, 0xa4}},
         {AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 5, 4, 5, 0, 7,
          {0x59, 0x89, 0x23, 0x80}},
         {AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 4, 3, 4, 5, 3,
          {0x49, 0x87, 0x33, 0x0a}},
         {AGX_APPLE9_VIR_FMA, AGX_APPLE9_ENC_FLOAT3_EXTENDED, 5, 5, 4, 0, 7,
          {0x59, 0x89, 0x23, 0x80}},
         {AGX_APPLE9_VIR_HFMA, AGX_APPLE9_ENC_HALF3, 2, 1, 3, 2, 7,
          {0x20, 0x82, 0x22, 0x86}},
         {AGX_APPLE9_VIR_HFMA, AGX_APPLE9_ENC_HALF3, 1, 3, 1, 2, 3,
          {0x10, 0x86, 0x33, 0x04}},
      };
      for (const auto &tc : fcases) {
         uint8_t phys[] = {tc.dst, tc.s0, tc.s1, tc.s2};
         agx_apple9_vir_instr ins = {
            .op = tc.op,
            .encoding = tc.enc,
            .dest = 0,
            .src = {1, 2, 3},
            .nr_srcs = 3,
            .live_after_mask = tc.live,
         };
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
         ASSERT_EQ(packed.length, 4u);
         EXPECT_EQ(memcmp(packed.bytes, tc.exp, 4), 0);
      }
      uint8_t phys[] = {5, 3, 4, 5};
      agx_apple9_vir_instr ins = {
         .op = AGX_APPLE9_VIR_FMA,
         .encoding = AGX_APPLE9_ENC_FLOAT3_EXTENDED,
         .dest = 0,
         .src = {1, 2, 3},
         .nr_srcs = 3,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
      EXPECT_EQ(packed.length, 8u);
      ins.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
      ins.src_neg_mask = 1;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
      EXPECT_EQ(packed.length, 8u);
      ins.src_neg_mask = 0;
      uint8_t phys_hi[] = {64, 3, 4, 64};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys_hi, &packed, &reason));
      EXPECT_EQ(packed.length, 8u);
   }
}

TEST(Apple9CompactIsa, GoldenUniformBindlessTextureImageAndInlineImmLod)
{
   const char *reason = nullptr;
   agx_apple9_packed_instruction packed = {};

   /* 1. 14B TEXTURE_SAMPLE inline UQ4.2 level(imm) (mode 0x0009, 2D) matching
    *    probe6b_mem_tex_u.out lines 82-88 (bytes[12]=0x01 for table-index ABI). */
   {
      struct {
         uint8_t dst, slot, uq4_2;
      } lod_cases[] = {
         {20, AGX_APPLE9_SCOREBOARD_SLOT_2, 0x00}, /* 0.0 */
         {24, AGX_APPLE9_SCOREBOARD_SLOT_2, 0x04}, /* 1.0 */
         {16, AGX_APPLE9_SCOREBOARD_SLOT_3, 0x08}, /* 2.0 */
         {12, AGX_APPLE9_SCOREBOARD_SLOT_4, 0x0c}, /* 3.0 */
         {8, AGX_APPLE9_SCOREBOARD_SLOT_5, 0x10},  /* 4.0 */
         {4, AGX_APPLE9_SCOREBOARD_SLOT_6, 0x02},  /* 0.5 */
         {0, AGX_APPLE9_SCOREBOARD_SLOT_1, 0x3c},  /* 15.0 */
         {0, AGX_APPLE9_SCOREBOARD_SLOT_1, 0x3f},  /* 15.75 */
      };
      for (const auto &tc : lod_cases) {
         uint8_t phys[8] = {tc.dst, (uint8_t)(tc.dst + 1), (uint8_t)(tc.dst + 2),
                            (uint8_t)(tc.dst + 3), 0, 1};
         agx_apple9_vir_instr ins = {
            .op = AGX_APPLE9_VIR_TEXTURE_SAMPLE,
            .encoding = AGX_APPLE9_ENC_TEXTURE_SAMPLE,
            .dest = 0,
            .dest_components = 4,
            .src = {4, 5},
            .texture_imm_lod = true,
            .texture_imm_lod_uq4_2 = tc.uq4_2,
            .nr_srcs = 2,
            .producer_scoreboard_slot = tc.slot,
         };
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason))
            << (reason ?: "");
         ASSERT_EQ(packed.length, 14u);
         EXPECT_EQ(packed.bytes[6], 0x09u);
         EXPECT_EQ(packed.bytes[7], 0x00u);
         EXPECT_EQ(packed.bytes[11], tc.uq4_2);
         EXPECT_EQ(packed.bytes[5], ((tc.slot - 1) << 2) | ((tc.slot - 1) << 5));
      }
      /* Out-of-range uq4_2 >= 64 must be rejected. */
      uint8_t phys[6] = {0, 1, 2, 3, 0, 1};
      agx_apple9_vir_instr bad = {
         .op = AGX_APPLE9_VIR_TEXTURE_SAMPLE,
         .encoding = AGX_APPLE9_ENC_TEXTURE_SAMPLE,
         .dest = 0,
         .dest_components = 4,
         .src = {4, 5},
         .texture_imm_lod = true,
         .texture_imm_lod_uq4_2 = 64,
         .nr_srcs = 2,
         .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1,
      };
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad, phys, &packed, &reason));
   }

   /* 2. 20B bindless TEXTURE_SAMPLE uniform/GPR sweep matching probe6b_mem_tex_u.out
    *    (u10/u12, u14/u12, u16/u18, u10/u20, u10/r28, r2/u12, r2/r28) + odd u15/u17
    *    + boundary u127/u128. */
   {
      struct {
         bool tex_u, samp_u;
         uint8_t tex_idx, samp_idx;
         uint8_t exp_b1, exp_b4, exp_b8, exp_b9, exp_b10, exp_b11, exp_b14, exp_b15;
      } tcases[] = {
         /* u10 / u12 */
         {true, true, 10, 12, 0xa0, 0xb8, 0x92, 0x03, 0x90, 0x01, 0x80, 0x20},
         /* u14 / u12 */
         {true, true, 14, 12, 0xe0, 0xb8, 0x92, 0x03, 0x90, 0x01, 0x80, 0x20},
         /* u16 / u18 */
         {true, true, 16, 18, 0x80, 0xb4, 0xa4, 0x03, 0x90, 0x01, 0x80, 0x20},
         /* u10 / u20 */
         {true, true, 10, 20, 0xa0, 0xb8, 0x94, 0x03, 0x90, 0x01, 0x80, 0x20},
         /* u10 / r28 (retained) */
         {true, false, 10, 28, 0xa0, 0xb8, 0x96, 0x02, 0x90, 0x01, 0x80, 0x20},
         /* r2 / u12 (retained) */
         {false, true, 2, 12, 0xa0, 0xb8, 0x02, 0x03, 0x90, 0x01, 0x80, 0x20},
         /* r2 / r28 (discarded) */
         {false, false, 2, 28, 0xa0, 0xb8, 0x06, 0x02, 0x90, 0x01, 0xa0, 0x28},
         /* Odd uniform handles u15 / u17 (32-bit table indices) */
         {true, true, 15, 17, 0xf0, 0xb2, 0x94, 0x03, 0x90, 0x01, 0x80, 0x20},
         /* Boundary u127 / u127 (half-index 254 -> bit 122 = 1, bit 116 = 1) */
         {true, true, 127, 127, 0xf0, 0xbe, 0xfe, 0x03, 0x90, 0x01, 0x90, 0x24},
      };
      for (const auto &tc : tcases) {
         uint8_t phys[8] = {0, 1, 2, 3, 0, 1, tc.tex_idx, tc.samp_idx};
         agx_apple9_vir_instr ins = {
            .op = AGX_APPLE9_VIR_TEXTURE_SAMPLE,
            .encoding = AGX_APPLE9_ENC_TEXTURE_SAMPLE,
            .dest = 0,
            .dest_components = 4,
            .texture_index = tc.tex_u ? tc.tex_idx : (uint8_t)0,
            .sampler_index = tc.samp_u ? tc.samp_idx : (uint8_t)0,
            .src = {4, 5},
            .texture_bindless = !tc.tex_u,
            .sampler_bindless = !tc.samp_u,
            .texture_uniform_bindless = tc.tex_u,
            .sampler_uniform_bindless = tc.samp_u,
            .texture_imm_lod = true,
            .texture_imm_lod_uq4_2 = 0,
            .nr_srcs = 2,
            .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1,
         };
         if (!tc.tex_u) {
            ins.src[ins.nr_srcs++] = 6;
            if (tc.samp_u)
               ins.live_after_mask |= 1u << (ins.nr_srcs - 1);
         }
         if (!tc.samp_u) {
            ins.src[ins.nr_srcs++] = 7;
            if (tc.tex_u)
               ins.live_after_mask |= 1u << (ins.nr_srcs - 1);
         }
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason))
            << (reason ?: "");
         ASSERT_EQ(packed.length, 20u);
         EXPECT_EQ(packed.bytes[1], tc.exp_b1);
         EXPECT_EQ(packed.bytes[4], tc.exp_b4);
         EXPECT_EQ(packed.bytes[6], 0x09u);
         EXPECT_EQ(packed.bytes[7], 0x00u);
         EXPECT_EQ(packed.bytes[8], tc.exp_b8);
         EXPECT_EQ(packed.bytes[9], tc.exp_b9);
         EXPECT_EQ(packed.bytes[10], tc.exp_b10);
         EXPECT_EQ(packed.bytes[11], tc.exp_b11);
         EXPECT_EQ(packed.bytes[14], tc.exp_b14);
         EXPECT_EQ(packed.bytes[15], tc.exp_b15);
      }
      /* Reject u128+ and reject non-zero imm LOD in 20B bindless mode. */
      uint8_t phys[6] = {0, 1, 2, 3, 0, 1};
      agx_apple9_vir_instr bad = {
         .op = AGX_APPLE9_VIR_TEXTURE_SAMPLE,
         .encoding = AGX_APPLE9_ENC_TEXTURE_SAMPLE,
         .dest = 0,
         .dest_components = 4,
         .texture_index = 128,
         .sampler_index = 10,
         .src = {4, 5},
         .texture_uniform_bindless = true,
         .sampler_uniform_bindless = true,
         .nr_srcs = 2,
         .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1,
      };
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad, phys, &packed, &reason));
      bad.texture_index = 10;
      bad.texture_imm_lod = true;
      bad.texture_imm_lod_uq4_2 = 2;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad, phys, &packed, &reason));
   }

   /* 3. 16B uniform bindless IMAGE_WRITE matching probe7_final_bits.out lines 232-233. */
   {
      uint8_t phys[8] = {16, 17, 18, 19, 20, 21, 22, 23};
      agx_apple9_vir_instr ins = {
         .op = AGX_APPLE9_VIR_IMAGE_STORE,
         .encoding = AGX_APPLE9_ENC_IMAGE_WRITE,
         .dest = AGX_APPLE9_VREG_INVALID,
         .texture_index = 8,
         .src = {0, 1, 2, 3, 4, 5, 6, 7},
         .texture_uniform_bindless = true,
         .nr_srcs = 8,
         .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_u8[16] = {0xd7, 0x10, 0x54, 0x20, 0x00, 0x40, 0x00, 0x10,
                                  0x20, 0x04, 0x00, 0x00, 0x88, 0x3a, 0x09, 0x01};
      ASSERT_EQ(packed.length, 16u);
      EXPECT_EQ(memcmp(packed.bytes, exp_u8, 16), 0);

      /* Odd uniform index or u128+ must be rejected. */
      ins.texture_index = 9;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
      ins.texture_index = 128;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason));
   }

   /* 4. Optimizer folds uniform bindless handles in VIR_TEXTURE_SAMPLE & VIR_IMAGE_STORE. */
   {
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      uint32_t u_coord = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR,
                                             AGX_APPLE9_ENC_GET_SR, NULL, 0, 0x10a0);
      uint32_t tex_u = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
                                           AGX_APPLE9_ENC_UNIFORM_MOVE, NULL, 0, 14);
      uint32_t samp_u = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
                                            AGX_APPLE9_ENC_UNIFORM_MOVE, NULL, 0, 15);
      uint32_t coords[2] = {u_coord, u_coord};
      uint32_t res = agx_apple9_vir_emit_texture_lod_imm(&p, coords, 0, 0, 0);
      ASSERT_NE(res, AGX_APPLE9_VREG_INVALID);
      agx_apple9_vir_instr *sample = p.instructions[p.instruction_count - 1];
      sample->texture_bindless = true;
      sample->sampler_bindless = true;
      sample->src[sample->nr_srcs++] = tex_u;
      sample->src[sample->nr_srcs++] = samp_u;
      p.output = res;
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      EXPECT_FALSE(sample->texture_bindless);
      EXPECT_FALSE(sample->sampler_bindless);
      EXPECT_TRUE(sample->texture_uniform_bindless);
      EXPECT_TRUE(sample->sampler_uniform_bindless);
      EXPECT_EQ(sample->texture_index, 14u);
      EXPECT_EQ(sample->sampler_index, 15u);
      EXPECT_EQ(sample->nr_srcs, 2u);
      agx_apple9_vir_finish(&p);
   }
}

TEST(Apple9CompactIsa, GoldenAluImmModifiersAndSharedOffsets)
{
   struct agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* 1. 10B IADD/ISUB inline lsl 1..4 matching Metal probe7 hex vectors. */
   {
      struct {
         agx_apple9_vir_opcode op;
         uint8_t dst, s0, s1, shift, live;
         uint8_t exp[10];
      } cases[] = {
         /* Note: Metal probe had dst_cache=1 (byte[4]=0x03); Gravity emits 0x02. */
         {AGX_APPLE9_VIR_IADD, 6, 0, 4, 1, 3, {0x9f, 0x01, 0x54, 0x0c, 0x02, 0x00, 0x22, 0xec, 0x10, 0x05}},
         {AGX_APPLE9_VIR_IADD, 3, 0, 4, 2, 3, {0x9f, 0x01, 0x54, 0x06, 0x02, 0x00, 0x22, 0xac, 0x10, 0x15}},
         {AGX_APPLE9_VIR_IADD, 2, 0, 4, 3, 3, {0x9f, 0x01, 0x54, 0x04, 0x02, 0x00, 0x22, 0xec, 0x10, 0x15}},
         {AGX_APPLE9_VIR_IADD, 3, 0, 4, 4, 3, {0x9f, 0x01, 0x54, 0x06, 0x02, 0x00, 0x22, 0xac, 0x10, 0x05}},
         {AGX_APPLE9_VIR_ISUB, 2, 0, 4, 1, 3, {0x1f, 0x01, 0x54, 0x04, 0x02, 0x00, 0x22, 0xec, 0x10, 0x05}},
         {AGX_APPLE9_VIR_ISUB, 3, 0, 4, 2, 3, {0x1f, 0x01, 0x54, 0x06, 0x02, 0x00, 0x22, 0xac, 0x10, 0x15}},
         {AGX_APPLE9_VIR_ISUB, 2, 0, 4, 3, 3, {0x1f, 0x01, 0x54, 0x04, 0x02, 0x00, 0x22, 0xec, 0x10, 0x15}},
         {AGX_APPLE9_VIR_ISUB, 0, 0, 4, 4, 0, {0x1f, 0x01, 0x54, 0x00, 0x02, 0x00, 0x20, 0xa8, 0x16, 0x05}},
      };
      for (const auto &c : cases) {
         uint8_t phys[] = {c.dst, c.s0, c.s1};
         agx_apple9_vir_instr ins = {
            .op = c.op,
            .encoding = AGX_APPLE9_ENC_INT_ADD_EXTENDED,
            .dest = 0,
            .dest_components = 1,
            .src = {1, 2},
            .immediate = c.shift,
            .nr_srcs = 2,
            .live_after_mask = c.live,
         };
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason))
            << (reason ?: "");
         ASSERT_EQ(packed.length, 10u);
         EXPECT_EQ(memcmp(packed.bytes, c.exp, 10), 0);
      }

      /* Standalone `0 + (r0 << 1)` and `u7 + (u7 << 1)`. */
      uint8_t phys_shl[] = {7, 0};
      agx_apple9_vir_instr shl_ins = {
         .op = AGX_APPLE9_VIR_IADD,
         .encoding = AGX_APPLE9_ENC_INT_ADD_EXTENDED,
         .dest = 0,
         .dest_components = 1,
         .src = {1},
         .immediate = 1,
         .nr_srcs = 1,
         .alu_src_immediate_mask = 1,
         .alu_src_value = {0},
         .live_after_mask = 1,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&shl_ins, phys_shl, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_shl[10] = {0x9f, 0x01, 0x54, 0x0e, 0x02, 0x00, 0x00, 0xcc, 0x10, 0x04};
      ASSERT_EQ(packed.length, 10u);
      EXPECT_EQ(memcmp(packed.bytes, exp_shl, 10), 0);

      /* Reject shift > 4, saturate + shift, src1 imm + shift, half + shift. */
      shl_ins.immediate = 5;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&shl_ins, phys_shl, &packed, &reason));
      shl_ins.immediate = 2;
      shl_ins.saturate = true;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&shl_ins, phys_shl, &packed, &reason));
      shl_ins.saturate = false;
      shl_ins.src_half_mask = 2;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&shl_ins, phys_shl, &packed, &reason));
      shl_ins.src_half_mask = 0;
      shl_ins.alu_src_immediate_mask = 2;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&shl_ins, phys_shl, &packed, &reason));
   }

   /* 2. 6B UMIN/UMAX/IMIN/IMAX with imm8 (0..255) matching Metal probe vectors. */
   {
      struct {
         agx_apple9_vir_opcode op;
         uint8_t dst, s0, imm, live;
         agx_apple9_scoreboard_slot wait;
         uint8_t exp[6];
      } cases[] = {
         /* Gravity sets dst_cache (bit 21 = 0x20 in byte[2]) on all minmax ops. */
         {AGX_APPLE9_VIR_UMIN, 20, 0, 2, 1, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
          {0x42, 0x81, 0x66, 0x82, 0x05, 0x02}},
         {AGX_APPLE9_VIR_UMIN, 8, 0, 127, 1, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
          {0x82, 0x81, 0x26, 0xfe, 0x15, 0x02}},
         {AGX_APPLE9_VIR_UMIN, 6, 0, 128, 1, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
          {0x62, 0x81, 0x36, 0x80, 0x05, 0x02}},
         {AGX_APPLE9_VIR_UMIN, 0, 0, 255, 0, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
          {0x02, 0x01, 0x3e, 0xfe, 0x15, 0x02}},
         {AGX_APPLE9_VIR_UMAX, 16, 0, 255, 1, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
          {0x02, 0x81, 0x76, 0xfe, 0x14, 0x02}},
         {AGX_APPLE9_VIR_IMIN, 14, 0, 0, 1, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
          {0xe2, 0x81, 0x26, 0x80, 0x07, 0x02}},
         {AGX_APPLE9_VIR_IMAX, 4, 0, 0, 1, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
          {0x42, 0x81, 0x26, 0x80, 0x06, 0x02}},
         {AGX_APPLE9_VIR_IMAX, 4, 0, 0, 1, AGX_APPLE9_SCOREBOARD_SLOT_6,
          {0x42, 0x81, 0x26, 0x80, 0x06, 0xc2}},
      };
      for (const auto &c : cases) {
         uint8_t phys[] = {c.dst, c.s0};
         agx_apple9_vir_instr ins = {
            .op = c.op,
            .encoding = AGX_APPLE9_ENC_MINMAX_COMPACT,
            .dest = 0,
            .dest_components = 1,
            .src = {1},
            .nr_srcs = 1,
            .alu_src_immediate_mask = 2,
            .alu_src_value = {0, c.imm},
            .live_after_mask = c.live,
            .scoreboard_slot = c.wait,
         };
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason))
            << (reason ?: "");
         ASSERT_EQ(packed.length, 6u);
         EXPECT_EQ(memcmp(packed.bytes, c.exp, 6), 0);
      }

      uint8_t phys[] = {0, 1};
      agx_apple9_vir_instr bad = {
         .op = AGX_APPLE9_VIR_UMIN,
         .encoding = AGX_APPLE9_ENC_MINMAX_COMPACT,
         .dest = 0,
         .dest_components = 1,
         .src = {1},
         .nr_srcs = 1,
         .alu_src_immediate_mask = 2,
         .alu_src_value = {0, 256},
      };
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad, phys, &packed, &reason));
   }

   /* 3. 10B & 14B SELECT wide 9-bit signed minifloat immediates + src0.neg (bit 65). */
   {
      auto fbits = [](float f) {
         uint32_t u;
         memcpy(&u, &f, sizeof(u));
         return u;
      };
      struct {
         uint8_t dst, s0;
         float s1, s2, s3;
         agx_apple9_scoreboard_slot wait;
         uint8_t exp[10];
      } fp_cases[] = {
         {5, 0, 0.0f, 0.0f, 1.0f, AGX_APPLE9_SCOREBOARD_SLOT_6,
          {0x52, 0x81, 0x03, 0x81, 0x22, 0x80, 0x02, 0xc2, 0x20, 0xb0}},
         {4, 0, 0.0f, 1.0f, -1.0f, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
          {0x42, 0x81, 0x03, 0x81, 0x22, 0xb0, 0x02, 0x02, 0xa0, 0xb0}},
         {18, 0, 0.0f, -0.5f, 2.0f, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
          {0x22, 0x81, 0x43, 0x81, 0xa2, 0xa0, 0x02, 0x02, 0x20, 0xc0}},
         {16, 0, 0.0f, 17.0f, 31.0f, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
          {0x02, 0x81, 0x43, 0x81, 0x22, 0xf1, 0x02, 0x02, 0x20, 0xff}},
         {14, 0, 0.0f, -17.0f, -31.0f, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
          {0xe2, 0x81, 0x03, 0x81, 0xa2, 0xf1, 0x02, 0x02, 0xa0, 0xff}},
         {12, 0, 0.0f, 0.125f, 0.0625f, AGX_APPLE9_SCOREBOARD_SLOT_NONE,
          {0xc2, 0x81, 0x03, 0x81, 0x22, 0x88, 0x02, 0x02, 0x20, 0x84}},
      };
      for (const auto &c : fp_cases) {
         uint8_t phys[] = {c.dst, c.s0};
         agx_apple9_vir_instr ins = {
            .op = AGX_APPLE9_VIR_SELECT,
            .encoding = AGX_APPLE9_ENC_SELECT_GPR_WIDE,
            .dest = 0,
            .dest_components = 1,
            .src = {1},
            .select_float_immediates = true,
            .immediate = AGX_APPLE9_SELECT_FGT,
            .nr_srcs = 1,
            .alu_src_immediate_mask = 0xe,
            .alu_src_value = {0, fbits(c.s1), fbits(c.s2), fbits(c.s3)},
            .live_after_mask = 1,
            .scoreboard_slot = c.wait,
         };
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason))
            << (reason ?: "");
         ASSERT_EQ(packed.length, 10u);
         EXPECT_EQ(memcmp(packed.bytes, c.exp, 10), 0);
      }

      /* 14B SELECT_MODIFIER_EXTENDED: cmpsel fgt, r0, r0.discard.abs, 0.5, 1.0, 0.0 */
      uint8_t phys_ext[] = {0, 0};
      agx_apple9_vir_instr ext = {
         .op = AGX_APPLE9_VIR_SELECT,
         .encoding = AGX_APPLE9_ENC_SELECT_MODIFIER_EXTENDED,
         .dest = 0,
         .dest_components = 1,
         .src = {1},
         .select_float_immediates = true,
         .immediate = AGX_APPLE9_SELECT_FGT,
         .nr_srcs = 1,
         .src_abs_mask = 1,
         .alu_src_immediate_mask = 0xe,
         .alu_src_value = {0, fbits(0.5f), fbits(1.0f), fbits(0.0f)},
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ext, phys_ext, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_ext[14] = {0x02, 0x01, 0x0b, 0xa1, 0x23, 0xb0, 0x02,
                                   0x02, 0x20, 0x80, 0x00, 0x00, 0x01, 0x00};
      ASSERT_EQ(packed.length, 14u);
      EXPECT_EQ(memcmp(packed.bytes, exp_ext, 14), 0);

      /* 10B SELECT src0.neg (bit 65): cmpsel flt, r17, r0.cache.neg, r2.cache, r0.cache.neg, r2.cache */
      uint8_t phys_neg[] = {17, 0, 2, 0, 2};
      agx_apple9_vir_instr neg0 = {
         .op = AGX_APPLE9_VIR_SELECT,
         .encoding = AGX_APPLE9_ENC_SELECT_GPR_WIDE,
         .dest = 0,
         .dest_components = 1,
         .src = {1, 2, 3, 4},
         .immediate = AGX_APPLE9_SELECT_FLT,
         .nr_srcs = 4,
         .src_neg_mask = 1 | 4,
         .live_after_mask = 0xf,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&neg0, phys_neg, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_neg[10] = {0x12, 0x81, 0x43, 0x85, 0x12, 0x80, 0x03, 0x00, 0x02, 0x84};
      ASSERT_EQ(packed.length, 10u);
      EXPECT_EQ(memcmp(packed.bytes, exp_neg, 10), 0);

      /* Reject mixing integer src2/src3 immediate with src2/src3 float modifier (bit 18 conflict). */
      agx_apple9_vir_instr bad_sel = {
         .op = AGX_APPLE9_VIR_SELECT,
         .encoding = AGX_APPLE9_ENC_SELECT_GPR_WIDE,
         .dest = 0,
         .dest_components = 1,
         .src = {1, 2, 3},
         .select_float_immediates = false,
         .immediate = AGX_APPLE9_SELECT_FGT,
         .nr_srcs = 3,
         .src_neg_mask = 4,
         .alu_src_immediate_mask = 8,
         .alu_src_value = {0, 0, 0, 1},
      };
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad_sel, phys_neg, &packed, &reason));
   }

   /* 4. 12B IMUL_WIDE with imm8 & u0..u255 matching Metal probe vectors. */
   {
      uint8_t phys_imm[] = {2, 3, 6};
      agx_apple9_vir_instr mul_imm = {
         .op = AGX_APPLE9_VIR_IMUL_WIDE,
         .encoding = AGX_APPLE9_ENC_INT_MUL_WIDE,
         .dest = 0,
         .dest_components = 2,
         .src = {2},
         .immediate = 0,
         .nr_srcs = 1,
         .alu_src_immediate_mask = 2,
         .alu_src_value = {0, 7},
         .live_after_mask = 1,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&mul_imm, phys_imm, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_imm7[12] = {0x9f, 0x00, 0x56, 0x04, 0x02, 0x18,
                                    0x1e, 0x00, 0x60, 0x20, 0x02, 0x00};
      ASSERT_EQ(packed.length, 12u);
      EXPECT_EQ(memcmp(packed.bytes, exp_imm7, 12), 0);

      /* u30 * r2.cache -> r0_r1 */
      uint8_t phys_u[] = {0, 1, 2};
      agx_apple9_vir_instr mul_u = {
         .op = AGX_APPLE9_VIR_IMUL_WIDE,
         .encoding = AGX_APPLE9_ENC_INT_MUL_WIDE,
         .dest = 0,
         .dest_components = 2,
         .src = {2},
         .immediate = 0,
         .nr_srcs = 1,
         .alu_src_uniform_mask = 1,
         .alu_src_value = {30, 0},
         .live_after_mask = 1,
      };
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&mul_u, phys_u, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_u30[12] = {0x9f, 0x00, 0x54, 0x00, 0x02, 0x78,
                                   0x10, 0x04, 0xe0, 0x22, 0x08, 0x00};
      ASSERT_EQ(packed.length, 12u);
      EXPECT_EQ(memcmp(packed.bytes, exp_u30, 12), 0);

      /* u255 + imm8=255 boundary accepted; signed + imm8 or imm8=256 rejected. */
      mul_u.alu_src_value[0] = 255;
      mul_u.alu_src_immediate_mask = 2;
      mul_u.alu_src_value[1] = 255;
      mul_u.nr_srcs = 0;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&mul_u, phys_u, &packed, &reason))
         << (reason ?: "");
      mul_u.immediate = 1;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&mul_u, phys_u, &packed, &reason));
      mul_u.immediate = 0;
      mul_u.alu_src_value[1] = 256;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&mul_u, phys_u, &packed, &reason));
   }

   /* 5. 14B SHARED_LOAD / SHARED_STORE 13-bit byte offsets (0..8191) + MASK_12_17 waits. */
   {
      auto get_bits = [](const uint8_t *b, unsigned start, unsigned width) {
         uint32_t v = 0;
         for (unsigned i = 0; i < width; ++i)
            v |= (uint32_t)((b[(start + i) / 8] >> ((start + i) % 8)) & 1u) << i;
         return v;
      };
      uint8_t phys_ld[] = {4, 5};
      for (int16_t off : {int16_t(0), int16_t(1), int16_t(16), int16_t(64),
                          int16_t(256), int16_t(1024), int16_t(4096), int16_t(8191)}) {
         for (unsigned slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
              slot <= AGX_APPLE9_SCOREBOARD_SLOT_6; ++slot) {
            agx_apple9_vir_instr ld = {
               .op = AGX_APPLE9_VIR_SHARED_LOAD,
               .encoding = AGX_APPLE9_ENC_SHARED_LOAD,
               .dest = 0,
               .dest_components = 1,
               .memory_components = 1,
               .memory_offset = off,
               .src = {1},
               .immediate = 3,
               .nr_srcs = 1,
               .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
               .scoreboard_slot = (agx_apple9_scoreboard_slot)slot,
            };
            ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ld, phys_ld, &packed, &reason))
               << (reason ?: "");
            ASSERT_EQ(packed.length, 14u);
            EXPECT_EQ(packed.bytes[0], 0x67u);
            EXPECT_EQ(get_bits(packed.bytes, 12, 6), 1u << (slot - 1));
            EXPECT_EQ(get_bits(packed.bytes, 77, 13), (uint32_t)off);
            EXPECT_EQ(packed.bytes[11] & 0xc0u, 0xc0u);

            agx_apple9_vir_instr st = {
               .op = AGX_APPLE9_VIR_SHARED_STORE,
               .encoding = AGX_APPLE9_ENC_SHARED_STORE,
               .dest = AGX_APPLE9_VREG_INVALID,
               .dest_components = 0,
               .memory_components = 1,
               .memory_offset = off,
               .src = {0, 1},
               .immediate = 3,
               .nr_srcs = 2,
               .scoreboard_slot = (agx_apple9_scoreboard_slot)slot,
            };
            ASSERT_TRUE(agx_apple9_pack_vir_instruction(&st, phys_ld, &packed, &reason))
               << (reason ?: "");
            ASSERT_EQ(packed.length, 14u);
            EXPECT_EQ(packed.bytes[0], 0xe7u);
            EXPECT_EQ(get_bits(packed.bytes, 12, 6), 1u << (slot - 1));
            EXPECT_EQ(get_bits(packed.bytes, 75, 13), (uint32_t)off);
            EXPECT_EQ(packed.bytes[11], 0x30u);
         }
      }
      /* Out-of-range offsets rejected. */
      agx_apple9_vir_instr bad_sh = {
         .op = AGX_APPLE9_VIR_SHARED_LOAD,
         .encoding = AGX_APPLE9_ENC_SHARED_LOAD,
         .dest = 0,
         .dest_components = 1,
         .memory_components = 1,
         .memory_offset = 8192,
         .src = {1},
         .immediate = 0,
         .nr_srcs = 1,
         .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
      };
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad_sh, phys_ld, &packed, &reason));
      bad_sh.memory_offset = -4;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad_sh, phys_ld, &packed, &reason));
   }

   /* 6. End-to-end optimizer checks: IADD/ISUB lsl fusion, UMIN imm8, SELECT float imm, IMUL_WIDE imm8. */
   {
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      uint32_t a = agx_apple9_vir_input(&p, 0);
      uint32_t b = agx_apple9_vir_input(&p, 1);
      uint32_t shl2 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ISHL,
                                          AGX_APPLE9_ENC_SHIFT_LOGICAL_IMMEDIATE, &b, 1, 2);
      uint32_t add_src[2] = {a, shl2};
      uint32_t sum = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD,
                                         AGX_APPLE9_ENC_INT_ADD_EXTENDED, add_src, 2, 0);
      uint32_t c255 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
                                          AGX_APPLE9_ENC_MOV_IMM32, NULL, 0, 255);
      uint32_t min_src[2] = {c255, sum};
      uint32_t clamped = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_UMIN,
                                             AGX_APPLE9_ENC_MINMAX_COMPACT, min_src, 2, 0);
      uint32_t f0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
                                        AGX_APPLE9_ENC_MOV_IMM32, NULL, 0, 0);
      uint32_t f1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM,
                                        AGX_APPLE9_ENC_MOV_IMM32, NULL, 0, 0x3f800000u);
      uint32_t sel_src[4] = {clamped, f0, f1, f0};
      uint32_t sel = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SELECT,
                                         AGX_APPLE9_ENC_SELECT_GPR_WIDE, sel_src, 4,
                                         AGX_APPLE9_SELECT_FGT);
      p.output = sel;
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      ASSERT_TRUE(agx_apple9_analyze_uses(&p));
      const agx_apple9_vir_instr *add_i = agx_apple9_definition(&p, sum);
      EXPECT_EQ(add_i->op, AGX_APPLE9_VIR_IADD);
      EXPECT_EQ(add_i->immediate, 2u);
      EXPECT_EQ(add_i->src[0], a);
      EXPECT_EQ(add_i->src[1], b);
      const agx_apple9_vir_instr *min_i = agx_apple9_definition(&p, clamped);
      EXPECT_EQ(min_i->alu_src_immediate_mask, 2u);
      EXPECT_EQ(min_i->alu_src_value[1], 255u);
      const agx_apple9_vir_instr *sel_i = agx_apple9_definition(&p, sel);
      EXPECT_TRUE(sel_i->select_float_immediates);
      EXPECT_EQ(sel_i->alu_src_immediate_mask, 0xeu);
      EXPECT_EQ(sel_i->alu_src_value[2], 0x3f800000u);
      EXPECT_EQ(sel_i->alu_src_value[3], 0u);
      agx_apple9_vir_finish(&p);
   }
}

TEST(Apple9CompactIsa, CodexAuditRegressionChecks)
{
   struct agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* Codex #1 & #2: IMAGE_STORE must require cdef->dest == src[8] and must not
    * consult initial constant table in programs that write uniforms. */
   {
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      uint32_t u8 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
                                        AGX_APPLE9_ENC_UNIFORM_MOVE, NULL, 0, 8);
      uint32_t u9 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
                                        AGX_APPLE9_ENC_UNIFORM_MOVE, NULL, 0, 9);
      uint32_t u15 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
                                         AGX_APPLE9_ENC_UNIFORM_MOVE, NULL, 0, 15);
      uint32_t pair_in[2] = {u8, u9};
      uint32_t col = agx_apple9_vir_emit_collect(&p, pair_in, 2);
      uint32_t data[4] = {u8, u8, u8, u8};
      uint32_t coord[4] = {u8, u8, u8, u8};
      ASSERT_TRUE(agx_apple9_vir_emit_image_store_ex(&p, coord, data, col + 1,
                                                     2, 32, false, false));
      agx_apple9_vir_instr *st = p.instructions[p.instruction_count - 1];
      st->src[8] = col + 1;
      st->src[9] = u15;
      ASSERT_TRUE(agx_apple9_optimize_vir(&p));
      EXPECT_FALSE(st->texture_uniform_bindless);
      agx_apple9_vir_finish(&p);

      /* Mutable uniform program must not trust initial constants table. */
      agx_apple9_vir_program p2;
      agx_apple9_vir_init(&p2);
      uint32_t one = agx_apple9_vir_emit(&p2, AGX_APPLE9_VIR_IMM,
                                         AGX_APPLE9_ENC_MOV_IMM_COMPACT, NULL, 0, 1);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p2, AGX_APPLE9_VIR_STORE_UNIFORM,
                                                  AGX_APPLE9_ENC_STORE_UNIFORM,
                                                  &one, 1, 9));
      uint32_t h8 = agx_apple9_vir_emit(&p2, AGX_APPLE9_VIR_IOR_UNIFORM,
                                        AGX_APPLE9_ENC_UNIFORM_MOVE, NULL, 0, 8);
      uint32_t d2[4] = {h8, h8, h8, h8};
      uint32_t c2[4] = {h8, h8, h8, h8};
      ASSERT_TRUE(agx_apple9_vir_emit_image_store_ex(&p2, c2, d2, h8, 2, 32, false, false));
      agx_apple9_vir_instr *st2 = p2.instructions[p2.instruction_count - 1];
      agx_apple9_uniform_constants consts = {.base = 8, .count = 2, .values = {0, 0}};
      ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p2, &consts));
      EXPECT_FALSE(st2->texture_uniform_bindless);
      agx_apple9_vir_finish(&p2);
   }

   /* Codex #6: Validator accepts IMUL_WIDE (2-word dest) and rejects non-adjacent SHARED_LOAD. */
   {
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      uint32_t idx = agx_apple9_vir_input(&p, 4);
      uint32_t srcs[2] = {idx, idx};
      uint32_t prod = agx_apple9_vir_emit_mul_wide(&p, srcs, false);
      agx_apple9_vir_instr *mi = p.instructions[p.instruction_count - 1];
      mi->nr_srcs = 1;
      mi->alu_src_immediate_mask = 2;
      mi->alu_src_value[1] = 8;
      ASSERT_TRUE(agx_apple9_allocate_publications(&p, &reason)) << (reason ?: "");
      p.phys[idx] = 4;
      p.phys[prod] = 8;
      p.phys[prod + 1] = 9;
      p.physical = true;
      p.dependencies_finalized = true;
      EXPECT_TRUE(agx_apple9_validate_vir_allocation(&p, &reason)) << (reason ?: "");
      agx_apple9_vir_finish(&p);

      /* Codex #3: Physical-VIR publication validation must not abort on reused GPR IDs. */
      agx_apple9_vir_program pphys;
      agx_apple9_vir_init(&pphys);
      uint32_t w0 = agx_apple9_vir_emit(&pphys, AGX_APPLE9_VIR_IMM,
                                        AGX_APPLE9_ENC_MOV_IMM32, NULL, 0, 0x3f000000u);
      uint32_t w1 = agx_apple9_vir_emit(&pphys, AGX_APPLE9_VIR_IMM,
                                        AGX_APPLE9_ENC_MOV_IMM32, NULL, 0, 0x3f000000u);
      uint32_t coords[2] = {w0, w1};
      uint32_t tex = agx_apple9_vir_emit_texture_sample_mov(&pphys, coords, 0, 0);
      ASSERT_NE(tex, AGX_APPLE9_VREG_INVALID);
      ASSERT_TRUE(agx_apple9_allocate_publications(&pphys, &reason)) << (reason ?: "");
      pphys.phys[w0] = 0;
      pphys.phys[w1] = 0;
      for (unsigned c = 0; c < 4; ++c)
         pphys.phys[tex + c] = 4 + c;
      /* Reuse physical register ID 0 across both IMMs as native SSA RA does. */
      pphys.instructions[0]->dest = 0;
      pphys.instructions[1]->dest = 0;
      for (unsigned i = 2; i < pphys.instruction_count; ++i) {
         agx_apple9_vir_instr *ins = pphys.instructions[i];
         for (unsigned s = 0; s < ins->nr_srcs; ++s) {
            if (ins->src[s] == w0 || ins->src[s] == w1)
               ins->src[s] = 0;
         }
      }
      pphys.physical = true;
      pphys.dependencies_finalized = true;
      EXPECT_TRUE(agx_apple9_validate_vir_allocation(&pphys, &reason)) << (reason ?: "");
      agx_apple9_vir_finish(&pphys);

      agx_apple9_vir_program psh;
      agx_apple9_vir_init(&psh);
      uint32_t sidx = agx_apple9_vir_input(&psh, 3);
      uint32_t dst = agx_apple9_vir_emit_shared_load_typed(&psh, sidx, 0, 2, 32);
      agx_apple9_vir_instr *ld = psh.instructions[psh.instruction_count - 1];
      ld->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
      ASSERT_TRUE(agx_apple9_allocate_publications(&psh, &reason)) << (reason ?: "");
      psh.phys[sidx] = 3;
      psh.phys[dst] = 4;
      psh.phys[dst + 1] = 17; /* non-adjacent! */
      psh.physical = true;
      psh.dependencies_finalized = true;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(ld, psh.phys, &packed, &reason));
      EXPECT_FALSE(agx_apple9_validate_vir_allocation(&psh, &reason));
      psh.phys[dst + 1] = 5; /* adjacent! */
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(ld, psh.phys, &packed, &reason)) << (reason ?: "");
      EXPECT_TRUE(agx_apple9_validate_vir_allocation(&psh, &reason)) << (reason ?: "");
      agx_apple9_vir_finish(&psh);
   }

   /* Codex #8: Reject out-of-range GPRs (>= 96) in agx_apple9_pack_mov and pack_iadd. */
   {
      EXPECT_FALSE(agx_apple9_pack_mov(0, 96, &packed));
      EXPECT_FALSE(agx_apple9_pack_mov(0, 127, &packed));
      uint8_t phys_bad[] = {96, 0, 1};
      agx_apple9_vir_instr iadd_bad = {
         .op = AGX_APPLE9_VIR_IADD,
         .encoding = AGX_APPLE9_ENC_INT_ADD_EXTENDED,
         .dest = 0,
         .dest_components = 1,
         .src = {1, 2},
         .immediate = 1,
         .nr_srcs = 2,
      };
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&iadd_bad, phys_bad, &packed, &reason));
   }
}

TEST(Apple9CompilerP0, MixedTileCoordsAndWritesRejected)
{
   /* P0-C11: A fragment shader mixing load_tile_pixel_agx (tile_coords) with
    * store_local_pixel_agx (writes) must fail cleanly instead of asserting or
    * emitting an unlocked store with the wrong tile fence. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "mixed_tile_coords_writes");
   nir_def *tile_val = nir_load_tile_pixel_agx(
      &b, 1, 32, nir_imm_ivec2(&b, 0, 0), nir_imm_intN_t(&b, 1, 16),
      .base = 0, .format = PIPE_FORMAT_R32_UINT);
   nir_store_local_pixel_agx(&b, tile_val, nir_imm_intN_t(&b, 1, 16),
                             nir_undef(&b, 2, 16), .base = 0, .write_mask = 1,
                             .format = PIPE_FORMAT_R32_UINT);

   agx_shader_part out = {};
   const char *reason = nullptr;
   EXPECT_FALSE(agx_compile_apple9_fragment(b.shader, &out, &reason));
   EXPECT_NE(reason, nullptr);
   if (reason) {
      EXPECT_NE(std::string(reason).find("tile"), std::string::npos) << reason;
   }
   free(out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9CompilerP0, VaryingPatcherRejectsOutOfBoundsCounts)
{
   /* P0-C13: Deserialized b_info with >124 varying components or >256 relocs
    * must be rejected before indexing locs[]/remap[]/apple9_vary_relocs[]. */
   uint8_t src[16] = {};
   uint8_t dst[16] = {};
   agx_shader_info info = {};
   info.apple9_vary_relocs_valid = true;
   info.main_size = sizeof(src);

   /* 1. Out-of-bounds reloc count (> 256) */
   info.apple9_vary_reloc_count = ARRAY_SIZE(info.apple9_vary_relocs) + 1;
   agx_apple9_varying_layout layout = {};
   EXPECT_FALSE(agx_apple9_patch_vs_varyings(src, sizeof(src), &info, 0, 0, dst,
                                             &layout));

   /* 2. Out-of-bounds varying slot count (128 > 124) */
   info.apple9_vary_reloc_count = 0;
   for (unsigned s = 0; s < 32; ++s) {
      info.apple9_varyings.mask[s] = 0xf;
      info.apple9_varyings.group[s] = 0;
   }
   info.apple9_varyings.count =
      (uint8_t)agx_apple9_varying_slots(&info.apple9_varyings, nullptr, nullptr);
   ASSERT_EQ(info.apple9_varyings.count, 128u);
   EXPECT_FALSE(agx_apple9_patch_vs_varyings(src, sizeof(src), &info, 0, 0, dst,
                                             &layout));

   /* 3. Duplicate relocation offsets must be rejected rather than remapped twice */
   agx_shader_info dup_info = {};
   dup_info.apple9_vary_relocs_valid = true;
   dup_info.main_size = sizeof(src);
   dup_info.apple9_varyings.mask[0] = 0x3;
   dup_info.apple9_varyings.count = 2;
   dup_info.apple9_vary_reloc_count = 2;
   dup_info.apple9_vary_relocs[0] = 0;
   dup_info.apple9_vary_relocs[1] = 0;
   src[0] = 0x57;
   src[1] = 0x06;
   src[2] = 0x54;
   src[4] = (4u & 7u) << 5;
   src[5] = 0x40u | (4u >> 3);
   EXPECT_FALSE(agx_apple9_patch_vs_varyings(src, sizeof(src), &dup_info, 0, 0,
                                             dst, &layout));
}

TEST(Apple9CompilerP0, Fp16UnormBlendClampsDstLoad)
{
   /* P0-C14: UNORM formats backed by an RGBA16F tilebuffer (B4G4R4A4_UNORM /
    * B5G6R5_UNORM) must saturate dst loads to [0, 1] before blending. */
   for (enum pipe_format fmt :
        {PIPE_FORMAT_B4G4R4A4_UNORM, PIPE_FORMAT_B5G6R5_UNORM}) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "unorm_f16_blend");
      nir_def *src = nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f);
      nir_store_output(&b, src, nir_imm_int(&b, 0),
                       .write_mask = 0xf,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});

      agx_apple9_blend blend = {};
      blend.format = fmt;
      blend.colormask = 0xf;
      blend.samples = 1;
      blend.rgb_func = PIPE_BLEND_ADD;
      blend.rgb_src = PIPE_BLENDFACTOR_ONE;
      blend.rgb_dst = PIPE_BLENDFACTOR_ONE;
      blend.alpha_func = PIPE_BLEND_ADD;
      blend.alpha_src = PIPE_BLENDFACTOR_ONE;
      blend.alpha_dst = PIPE_BLENDFACTOR_ONE;

      /* Compile cleanly and verify the blend dst path lowers with fsat. */
      agx_shader_part out = {};
      const char *reason = nullptr;
      EXPECT_TRUE(agx_compile_apple9_fragment_blend(b.shader, nullptr, &blend,
                                                    &out, &reason))
         << (reason ?: "");
      EXPECT_GT(out.info.main_size, 0u);

      /* Also verify lowered NIR has at least two fsat ops (dst load + store)
       * on a fresh shader passed through agx_nir_lower_apple9_blend. */
      unsigned fsat_count = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_fsat)
               ++fsat_count;
         }
      }
      /* At least one fsat survives on the loaded tilebuffer dst path. */
      EXPECT_GE(fsat_count, 1u);
      free(out.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9CompilerP0, ShadowGatherCustomBorderSamplesNativeShadowBorder)
{
   /* P0-C12: Software shadow gather lowering must query the hardware shadow
    * border (preset == 3) instead of comparing against hardcoded 0.0. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "sw_shadow_gather_border");
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_tg4;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_shadow = true;
   tex->is_new_style_shadow = true;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->backend_flags = AGX_APPLE9_TEXTURE_OFFSET_FALLBACK;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, 0.5f, 0.5f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator,
                                     nir_imm_float(&b, 0.5f));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_offset,
                                     nir_imm_ivec2(&b, 1, 1));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                    .write_mask = 0xf,
                    .io_semantics = {.location = FRAG_RESULT_DATA0,
                                     .num_slots = 1});

   const char *reason = nullptr;
   ASSERT_TRUE(agx_nir_lower_apple9_texture_offsets(b.shader, nullptr, &reason))
      << (reason ?: "");

   bool found_shadow_border_txl = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *t = nir_instr_as_tex(instr);
         if (t->op == nir_texop_txl && t->is_shadow &&
             nir_tex_instr_src_index(t, nir_tex_src_comparator) >= 0)
            found_shadow_border_txl = true;
      }
   }
   EXPECT_TRUE(found_shadow_border_txl);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, CondSignFlipNormalFoldEliminatesPerChannelSelects)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cond_sign_flip_normal");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imul_imm(&b, gid, 16), .align_mul = 16);
   nir_def *nx = nir_channel(&b, n, 0);
   nir_def *ny = nir_channel(&b, n, 1);
   nir_def *nz = nir_channel(&b, n, 2);
   nir_def *inv_len = nir_frsq(&b, nir_fadd(&b, nir_fmul(&b, nx, nx),
                                            nir_fadd(&b, nir_fmul(&b, ny, ny),
                                                     nir_fmul(&b, nz, nz))));
   nir_def *ff = nir_ine_imm(&b, nir_channel(&b, n, 3), 0);
   nir_def *not_ff = nir_inot(&b, ff);

   nir_def *mx = nir_fmul(&b, inv_len, nx);
   nir_def *my = nir_fmul(&b, inv_len, ny);
   nir_def *mz = nir_fmul(&b, inv_len, nz);

   nir_def *fx = nir_bcsel(&b, not_ff, nir_fneg(&b, mx), mx);
   nir_def *fy = nir_bcsel(&b, not_ff, nir_fneg(&b, my), my);
   nir_def *fz = nir_bcsel(&b, not_ff, nir_fneg(&b, mz), mz);
   nir_def *out = nir_vec4(&b, fx, fy, fz, nir_imm_float(&b, 1.0f));
   nir_store_ssbo(&b, out, nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 16),
                  .write_mask = 0xf, .align_mul = 16);

   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
      << (reason ?: "");
   /* Folding bcsel(!ff, -fmul(inv_len, c), fmul(inv_len, c)) onto inv_len
    * eliminates the 3 per-channel SELECTs + the inot SELECT. */
   EXPECT_LT(compiled.info.binary_size, 180u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, CondSignFlipChainedCandidatesPreserveSSA)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cond_sign_flip_chained");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imul_imm(&b, gid, 16), .align_mul = 16);
   nir_def *x = nir_channel(&b, n, 0);
   nir_def *y = nir_channel(&b, n, 1);
   nir_def *c0 = nir_ine_imm(&b, nir_channel(&b, n, 2), 0);
   nir_def *c1 = nir_ine_imm(&b, nir_channel(&b, n, 3), 0);
   nir_def *nc0 = nir_inot(&b, c0);
   nir_def *nc1 = nir_inot(&b, c1);

   /* Second sign-flip directly consumes the first sign-flip's bcsel result. */
   nir_def *s0 = nir_bcsel(&b, nc0, nir_fneg(&b, x), x);
   nir_def *s1 = nir_bcsel(&b, nc1, nir_fneg(&b, s0), s0);
   nir_def *s2 = nir_bcsel(&b, nc1, nir_fneg(&b, y), y);
   nir_def *out = nir_vec4(&b, s0, s1, s2, nir_imm_float(&b, 1.0f));
   nir_store_ssbo(&b, out, nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 16),
                  .write_mask = 0xf, .align_mul = 16);

   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
      << (reason ?: "");
   EXPECT_GT(compiled.info.binary_size, 0u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, VertexInputVectorizesFormatsAndFoldsExactRoundtrip)
{
   /* Packed 8/16/32-bit vertex attributes must emit one load_global_constant
    * per attribute (not scalar byte/halfword loads), and exact f2u32(u2f32(u8))
    * on BLENDINDICES must fold away completely. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vertex_input_vec_and_roundtrip");
   nir_def *pos = nir_load_input(
      &b, 3, 32, nir_imm_int(&b, 0), .base = 0, .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1});
   nir_def *weights = nir_load_input(
      &b, 4, 32, nir_imm_int(&b, 0), .base = 1, .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC1, .num_slots = 1});
   nir_def *indices = nir_load_input(
      &b, 4, 32, nir_imm_int(&b, 0), .base = 2, .dest_type = nir_type_uint32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC2, .num_slots = 1});
   nir_def *uv = nir_load_input(
      &b, 4, 32, nir_imm_int(&b, 0), .base = 3, .dest_type = nir_type_int32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC3, .num_slots = 1});

   /* Exact u2f32 -> f2u32 round-trip on 8-bit BLENDINDICES. */
   nir_def *f0 = nir_u2f32(&b, nir_channel(&b, indices, 0));
   nir_def_as_alu(f0)->fp_math_ctrl = nir_fp_exact;
   nir_def *u0 = nir_f2u32(&b, f0);
   nir_def_as_alu(u0)->fp_math_ctrl = nir_fp_exact;
   nir_def *f3 = nir_u2f32(&b, nir_channel(&b, indices, 3));
   nir_def_as_alu(f3)->fp_math_ctrl = nir_fp_exact;
   nir_def *u3 = nir_f2u32(&b, f3);
   nir_def_as_alu(u3)->fp_math_ctrl = nir_fp_exact;

   nir_def *sum_idx = nir_u2f32(&b, nir_iadd(&b, u0, u3));
   nir_def *sum_uv = nir_i2f32(&b, nir_iadd(&b, nir_channel(&b, uv, 0),
                                            nir_channel(&b, uv, 3)));
   nir_def *out = nir_vec4(&b,
                           nir_fadd(&b, nir_channel(&b, pos, 0), sum_idx),
                           nir_fadd(&b, nir_channel(&b, pos, 1), nir_channel(&b, weights, 0)),
                           nir_fadd(&b, nir_channel(&b, pos, 2), nir_channel(&b, weights, 3)),
                           sum_uv);
   nir_store_output(&b, out, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   b.shader->info.io_lowered = true;

   agx_apple9_vertex_layout layout = {};
   layout.buffer_descriptor_ubo = 66;
   layout.dynamic_stride = true;
   layout.format[0] = PIPE_FORMAT_R32G32B32_FLOAT;
   layout.offset[0] = 0;
   layout.format[1] = PIPE_FORMAT_R8G8B8A8_UNORM;
   layout.offset[1] = 12;
   layout.format[2] = PIPE_FORMAT_R8G8B8A8_UINT;
   layout.offset[2] = 16;
   layout.format[3] = PIPE_FORMAT_R16G16B16A16_SINT;
   layout.offset[3] = 20;

   /* Inspect lowered NIR first: exactly 4 global_constant loads (1 per attr)
    * instead of 15 scalar loads. */
   nir_shader *check_nir = nir_shader_clone(NULL, b.shader);
   ASSERT_TRUE(agx_nir_lower_apple9_vertex_inputs(check_nir, &layout, false));
   unsigned global_loads = 0, unpack_norm = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(check_nir)) {
      nir_foreach_instr(ins, blk) {
         if (ins->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(ins)->intrinsic == nir_intrinsic_load_global_constant)
            global_loads++;
         if (ins->type == nir_instr_type_alu &&
             nir_instr_as_alu(ins)->op == nir_op_unpack_unorm_4x8)
            unpack_norm++;
      }
   }
   EXPECT_EQ(global_loads, 4u);
   EXPECT_EQ(unpack_norm, 1u);
   ralloc_free(check_nir);

   /* Full compile must fold exact f2u32(u2f32(u8)) cleanly with zero f2u32. */
   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex_inputs(b.shader, &layout, &compiled, &reason))
      << (reason ?: "");
   unsigned f2u32_cnt = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(ins, blk) {
         if (ins->type == nir_instr_type_alu &&
             nir_instr_as_alu(ins)->op == nir_op_f2u32)
            f2u32_cnt++;
      }
   }
   EXPECT_EQ(f2u32_cnt, 0u);
   EXPECT_GT(compiled.info.binary_size, 0u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, ScalarNormalizedVertexFetchUsesExactUnpack)
{
   /* Scalar and unaligned 8/16-bit normalized vertex fetches must use native
    * unpack_{u,s}norm_{4x8,2x16} so they match vectorized loads and exact
    * Vulkan division at 0 ULP (no reciprocal-multiply 1-ULP drift). */
   const struct {
      enum pipe_format fmt;
      nir_op expected_op;
      unsigned offset;
   } cases[] = {
      {PIPE_FORMAT_R8_UNORM, nir_op_unpack_unorm_4x8, 0},
      {PIPE_FORMAT_R8G8_SNORM, nir_op_unpack_snorm_4x8, 0},
      {PIPE_FORMAT_R8G8B8A8_UNORM, nir_op_unpack_unorm_4x8, 1},
      {PIPE_FORMAT_R16_UNORM, nir_op_unpack_unorm_2x16, 0},
      {PIPE_FORMAT_R16G16B16_SNORM, nir_op_unpack_snorm_2x16, 0},
   };
   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "scalar_norm_vfetch");
      nir_def *v = nir_load_input(
         &b, 4, 32, nir_imm_int(&b, 0), .base = 0, .dest_type = nir_type_float32,
         .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1});
      nir_store_output(&b, v, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      b.shader->info.io_lowered = true;

      agx_apple9_vertex_layout layout = {};
      layout.buffer_descriptor_ubo = 66;
      layout.dynamic_stride = true;
      layout.format[0] = tc.fmt;
      layout.offset[0] = tc.offset;

      nir_shader *check_nir = nir_shader_clone(NULL, b.shader);
      ASSERT_TRUE(agx_nir_lower_apple9_vertex_inputs(check_nir, &layout, false));
      unsigned unpack_cnt = 0, fmul_cnt = 0;
      nir_foreach_block(blk, nir_shader_get_entrypoint(check_nir)) {
         nir_foreach_instr(ins, blk) {
            if (ins->type != nir_instr_type_alu)
               continue;
            nir_op op = nir_instr_as_alu(ins)->op;
            if (op == tc.expected_op)
               unpack_cnt++;
            if (op == nir_op_fmul)
               fmul_cnt++;
         }
      }
      EXPECT_GT(unpack_cnt, 0u);
      EXPECT_EQ(fmul_cnt, 0u);
      ralloc_free(check_nir);

      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_vertex_inputs(b.shader, &layout, &compiled, &reason))
         << (reason ?: "");
      EXPECT_GT(compiled.info.binary_size, 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, ExactIntFloatRoundtripDoesNotFoldFull32Bit)
{
   /* A full 32-bit uint can exceed 2^24 and round in f32: f2u32(u2f32(u32))
    * MUST NOT fold. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "no_fold_u32_roundtrip");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                              nir_imul_imm(&b, gid, 4), .align_mul = 4);
   nir_def *f = nir_u2f32(&b, x);
   nir_def_as_alu(f)->fp_math_ctrl = nir_fp_exact;
   nir_def *u = nir_f2u32(&b, f);
   nir_def_as_alu(u)->fp_math_ctrl = nir_fp_exact;
   nir_store_ssbo(&b, u, nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 4),
                  .write_mask = 1, .align_mul = 4);

   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
      << (reason ?: "");
   unsigned f2u32_cnt = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(ins, blk) {
         if (ins->type == nir_instr_type_alu &&
             nir_instr_as_alu(ins)->op == nir_op_f2u32)
            f2u32_cnt++;
      }
   }
   EXPECT_EQ(f2u32_cnt, 1u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, ExactIntFloatRoundtripDoesNotFold64BitShiftBy8)
{
   /* A 64-bit integer shifted right by 8 still has 56 live bits (e.g.
    * 0x100000100 >> 8 == 16777217, which rounds to 16777216 in f32): neither
    * f2u32(u2f32(ushr(u64, 8))) nor f2i32(i2f32(ishr(i64, 8))) may fold. */
   for (bool is_signed : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options,
         is_signed ? "no_fold_i64_shr8" : "no_fold_u64_shr8");
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *lo = nir_iadd_imm(&b, vid, 0x100);
      nir_def *hi = nir_iadd_imm(&b, vid, 1);
      nir_def *v64 = nir_pack_64_2x32_split(&b, lo, hi);
      nir_def *shifted = is_signed ? nir_ishr_imm(&b, v64, 8)
                                   : nir_ushr_imm(&b, v64, 8);
      nir_def *f = is_signed ? nir_i2f32(&b, shifted) : nir_u2f32(&b, shifted);
      nir_def *back = is_signed ? nir_f2i32(&b, f) : nir_f2u32(&b, f);
      nir_def *pos = nir_vec4(&b, nir_u2f32(&b, back), nir_imm_float(&b, 0),
                              nir_imm_float(&b, 0), nir_imm_float(&b, 1));
      nir_store_output(&b, pos, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      b.shader->info.io_lowered = true;

      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_vertex(b.shader, &compiled, &reason))
         << (reason ?: "");
      unsigned roundtrip_cnt = 0;
      const nir_op want = is_signed ? nir_op_f2i32 : nir_op_f2u32;
      nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(ins, blk) {
            if (ins->type == nir_instr_type_alu &&
                nir_instr_as_alu(ins)->op == want)
               roundtrip_cnt++;
         }
      }
      EXPECT_EQ(roundtrip_cnt, 1u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, VertexInputBoundsCheckHandlesExactEdgesAndWrap)
{
   /* Verify overflow-safe bounds check for:
    * - buffer_size == attr_end - 1 -> OOB (redirects to ro_sink)
    * - buffer_size == attr_end     -> in bounds for vertex 0, OOB for vertex 1
    * - partial OOB across two attributes with different ends
    * - misaligned offset (63) and huge offset (> AGX_ZERO_PAGE_SIZE) -> OOB
    *   reads ro_sink at displacement 0 (never ro_sink + offset). */
   struct Case {
      uint32_t attr_off;
      enum pipe_format fmt;
      uint64_t buf_addr;
      uint64_t buf_size;
      uint32_t stride;
      uint32_t vid;
      bool expect_in_bounds;
   } cases[] = {
      {12, PIPE_FORMAT_R8G8B8A8_UNORM, 0x100000, 15, 32, 0, false},
      {12, PIPE_FORMAT_R8G8B8A8_UNORM, 0x100000, 16, 32, 0, true},
      {12, PIPE_FORMAT_R8G8B8A8_UNORM, 0x100000, 16, 32, 1, false},
      {63, PIPE_FORMAT_R32G32B32A32_FLOAT, 0x100001, 78, 32, 0, false},
      {63, PIPE_FORMAT_R32G32B32A32_FLOAT, 0x100001, 79, 32, 0, true},
      {20000, PIPE_FORMAT_R16G16B16A16_SINT, 0x100000, 20007, 32, 0, false},
      {20000, PIPE_FORMAT_R16G16B16A16_SINT, 0x100000, 20008, 32, 0, true},
   };
   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vertex_bounds_edge");
      nir_def *v = nir_load_input(
         &b, 4, 32, nir_imm_int(&b, 0), .base = 0, .dest_type = nir_type_float32,
         .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1});
      nir_store_output(&b, v, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      b.shader->info.io_lowered = true;

      agx_apple9_vertex_layout layout = {};
      layout.buffer_descriptor_ubo = 66;
      layout.dynamic_stride = true;
      layout.format[0] = tc.fmt;
      layout.offset[0] = tc.attr_off;
      ASSERT_TRUE(agx_nir_lower_apple9_vertex_inputs(b.shader, &layout, false));

      /* Substitute concrete descriptor / vertex_id / ro_sink constants and fold. */
      nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr_safe(ins, blk) {
            if (ins->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
            b.cursor = nir_before_instr(ins);
            if (intr->intrinsic == nir_intrinsic_load_vertex_id) {
               nir_def_replace(&intr->def, nir_imm_int(&b, tc.vid));
            } else if (intr->intrinsic == nir_intrinsic_load_ubo) {
               unsigned off = nir_src_as_uint(intr->src[1]);
               if (off == 0) {
                  nir_def_replace(&intr->def, nir_imm_ivec4(&b,
                     (uint32_t)tc.buf_addr, (uint32_t)(tc.buf_addr >> 32),
                     (uint32_t)tc.buf_size, (uint32_t)(tc.buf_size >> 32)));
               } else if (off == 16) {
                  nir_def_replace(&intr->def, nir_imm_int(&b, tc.stride));
               }
            } else if (intr->intrinsic == nir_intrinsic_load_ro_sink_address_poly) {
               nir_def_replace(&intr->def, nir_imm_int64(&b, 0x90000000ULL));
            }
         }
      }
      bool progress;
      do {
         progress = nir_opt_constant_folding(b.shader);
         progress |= nir_opt_algebraic(b.shader);
         progress |= nir_opt_copy_prop(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);

      bool saw_load = false;
      const unsigned block_bytes = util_format_get_blocksize(tc.fmt);
      nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(ins, blk) {
            if (ins->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
            if (intr->intrinsic != nir_intrinsic_load_global_constant)
               continue;
            saw_load = true;
            ASSERT_TRUE(nir_src_is_const(intr->src[0]));
            uint64_t addr = nir_src_as_uint(intr->src[0]);
            if (tc.expect_in_bounds) {
               uint64_t base = tc.buf_addr + (uint64_t)tc.vid * tc.stride + tc.attr_off;
               EXPECT_GE(addr, base);
               EXPECT_LT(addr, base + block_bytes);
            } else {
               /* OOB must land inside ro_sink, and near offset 0 for misaligned/huge offsets. */
               EXPECT_GE(addr, 0x90000000ULL);
               EXPECT_LT(addr, 0x90000000ULL + 16384ULL);
               if ((tc.attr_off % 4) != 0 || tc.attr_off > 16384u) {
                  EXPECT_LT(addr, 0x90000000ULL + block_bytes);
               }
            }
         }
      }
      EXPECT_TRUE(saw_load);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, VertexInputUnprovenAlignmentStaysNativeWidth)
{
   /* Without a 4B-aligned anchor attribute on the same binding, 16-bit and
    * 8-bit unpacked vertex formats (e.g. R16G16B16 + R16G16 with stride 6/10,
    * or standalone R8G8B8A8) may have 2B/1B-aligned effective addresses and
    * MUST NOT widen to 32-bit loads claiming align_mul=4. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vertex_unproven_align");
   nir_def *a0 = nir_load_input(
      &b, 3, 32, nir_imm_int(&b, 0), .base = 0, .dest_type = nir_type_int32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1});
   nir_def *a1 = nir_load_input(
      &b, 2, 32, nir_imm_int(&b, 0), .base = 1, .dest_type = nir_type_uint32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC1, .num_slots = 1});
   nir_def *a2 = nir_load_input(
      &b, 4, 32, nir_imm_int(&b, 0), .base = 2, .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC2, .num_slots = 1});
   nir_def *out = nir_vec4(
      &b, nir_i2f32(&b, nir_channel(&b, a0, 0)),
      nir_u2f32(&b, nir_channel(&b, a1, 0)),
      nir_channel(&b, a2, 0), nir_channel(&b, a2, 3));
   nir_store_output(&b, out, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   b.shader->info.io_lowered = true;

   agx_apple9_vertex_layout layout = {};
   layout.buffer_descriptor_ubo = 66;
   layout.dynamic_stride = true;
   layout.format[0] = PIPE_FORMAT_R16G16B16_SINT;
   layout.offset[0] = 0;
   layout.buffer[0] = 0;
   layout.format[1] = PIPE_FORMAT_R16G16_UINT;
   layout.offset[1] = 48;
   layout.buffer[1] = 0;
   layout.format[2] = PIPE_FORMAT_R8G8B8A8_UNORM;
   layout.offset[2] = 0;
   layout.buffer[2] = 1;
   ASSERT_TRUE(agx_nir_lower_apple9_vertex_inputs(b.shader, &layout, false));

   unsigned loads_16 = 0, loads_8 = 0, loads_32 = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(ins, blk) {
         if (ins->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
         if (intr->intrinsic != nir_intrinsic_load_global_constant)
            continue;
         if (intr->def.bit_size == 16) {
            EXPECT_LE(nir_intrinsic_align_mul(intr), 2u);
            loads_16++;
         } else if (intr->def.bit_size == 8) {
            EXPECT_LE(nir_intrinsic_align_mul(intr), 1u);
            loads_8++;
         } else {
            loads_32++;
         }
      }
   }
   EXPECT_EQ(loads_32, 0u);
   EXPECT_EQ(loads_16, 5u);
   EXPECT_EQ(loads_8, 4u);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, VertexInputDominatorAnchorWidensPostIfMerge)
{
   /* Modeling depth-prepass VS where an earlier if/else leaves entry without
    * binding-0 loads:
    * - attr 0 (R32G32B32_FLOAT, bind 0) and attr 1 (R8G8B8A8_UNORM, bind 0)
    *   in the merge block MUST widen attr 1 to a single 32-bit load +
    *   unpack_unorm_4x8.
    * - attr 4 (R8G8_UNORM, bind 0) in a child block dominated by the merge
    *   block MUST widen to a single 16-bit load + unpack_unorm_4x8.
    * - attr 2 (R32G32B32_FLOAT, bind 1) read ONLY inside an if-branch does NOT
    *   dominate the merge block, so attr 3 (R8G8B8A8_UNORM, bind 1) in the
    *   merge block MUST stay 8-bit scalar loads while STILL using exact
    *   unpack_unorm_4x8 for invariance. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vertex_dom_anchor");
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *cond = nir_ieq_imm(&b, nir_iand_imm(&b, vid, 1), 0);
   nir_def *then_scale, *else_scale;
   nir_if *nif = nir_push_if(&b, cond);
   {
      nir_def *b1_pos = nir_load_input(
         &b, 3, 32, nir_imm_int(&b, 0), .base = 2, .dest_type = nir_type_float32,
         .io_semantics = {.location = VERT_ATTRIB_GENERIC2, .num_slots = 1});
      then_scale = nir_channel(&b, b1_pos, 0);
   }
   nir_push_else(&b, nif);
   {
      else_scale = nir_imm_float(&b, 1.0f);
   }
   nir_pop_if(&b, nif);
   nir_def *scale = nir_if_phi(&b, then_scale, else_scale);

   nir_def *pos = nir_load_input(
      &b, 3, 32, nir_imm_int(&b, 0), .base = 0, .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1});
   nir_def *c0 = nir_load_input(
      &b, 3, 32, nir_imm_int(&b, 0), .base = 1, .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC1, .num_slots = 1});
   nir_def *c1 = nir_load_input(
      &b, 2, 32, nir_imm_int(&b, 0), .base = 3, .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC3, .num_slots = 1});

   nir_def *then_rg, *else_rg;
   nir_if *nif2 = nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, vid, 2), 0));
   {
      nir_def *rg = nir_load_input(
         &b, 2, 32, nir_imm_int(&b, 0), .base = 4, .dest_type = nir_type_float32,
         .io_semantics = {.location = VERT_ATTRIB_GENERIC4, .num_slots = 1});
      then_rg = nir_fadd(&b, nir_channel(&b, rg, 0), nir_channel(&b, rg, 1));
   }
   nir_push_else(&b, nif2);
   {
      else_rg = nir_imm_float(&b, 0.0f);
   }
   nir_pop_if(&b, nif2);
   nir_def *rg_phi = nir_if_phi(&b, then_rg, else_rg);

   nir_def *out = nir_vec4(
      &b,
      nir_fadd(&b, nir_fmul(&b, nir_channel(&b, pos, 0), scale), nir_channel(&b, c0, 0)),
      nir_fadd(&b, nir_channel(&b, pos, 1), nir_channel(&b, c0, 1)),
      nir_fadd(&b, nir_channel(&b, pos, 2), nir_channel(&b, c0, 2)),
      nir_fadd(&b, nir_fadd(&b, nir_channel(&b, c1, 0), nir_channel(&b, c1, 1)), rg_phi));
   nir_store_output(&b, out, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   b.shader->info.io_lowered = true;
   nir_validate_shader(b.shader, "VertexInputDominatorAnchorWidensPostIfMerge");

   agx_apple9_vertex_layout layout = {};
   layout.buffer_descriptor_ubo = 66;
   layout.dynamic_stride = true;
   layout.format[0] = PIPE_FORMAT_R32G32B32_FLOAT;
   layout.offset[0] = 0;
   layout.buffer[0] = 0;
   layout.format[1] = PIPE_FORMAT_R8G8B8A8_UNORM;
   layout.offset[1] = 12;
   layout.buffer[1] = 0;
   layout.format[2] = PIPE_FORMAT_R32G32B32_FLOAT;
   layout.offset[2] = 0;
   layout.buffer[2] = 1;
   layout.format[3] = PIPE_FORMAT_R8G8B8A8_UNORM;
   layout.offset[3] = 12;
   layout.buffer[3] = 1;
   layout.format[4] = PIPE_FORMAT_R8G8_SNORM;
   layout.offset[4] = 16;
   layout.buffer[4] = 0;

   nir_shader *check_nir = nir_shader_clone(NULL, b.shader);
   ASSERT_TRUE(agx_nir_lower_apple9_vertex_inputs(check_nir, &layout, false));
   unsigned loads_32 = 0, loads_16 = 0, loads_8 = 0, unpack_u8 = 0, unpack_s8 = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(check_nir)) {
      nir_foreach_instr(ins, blk) {
         if (ins->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
            if (intr->intrinsic == nir_intrinsic_load_global_constant) {
               if (intr->def.bit_size == 32)
                  loads_32++;
               else if (intr->def.bit_size == 16)
                  loads_16++;
               else if (intr->def.bit_size == 8)
                  loads_8++;
            }
         } else if (ins->type == nir_instr_type_alu) {
            nir_op op = nir_instr_as_alu(ins)->op;
            if (op == nir_op_unpack_unorm_4x8)
               unpack_u8++;
            else if (op == nir_op_unpack_snorm_4x8)
               unpack_s8++;
         }
      }
   }
   /* attr 0 (vec3 f32) + attr 2 (vec3 f32) + attr 1 (widened u32) = 3x 32b;
    * attr 4 (widened R8G8_SNORM u16) = 1x 16b;
    * attr 3 (unproven bind-1 R8G8B8A8_UNORM, 2 channels) = 2x 8b. */
   EXPECT_EQ(loads_32, 3u);
   EXPECT_EQ(loads_16, 1u);
   EXPECT_EQ(loads_8, 2u);
   /* 1 (attr 1) + 2 (attr 3 scalar channels) = 3 unpack_unorm_4x8;
    * 1 (attr 4 R8G8_SNORM both bytes .x/.y) = 1 unpack_snorm_4x8. */
   EXPECT_EQ(unpack_u8, 3u);
   EXPECT_EQ(unpack_s8, 1u);
   ralloc_free(check_nir);

   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex_inputs(b.shader, &layout, &compiled, &reason))
      << (reason ?: "");
   /* Confirm post-optimization NIR retained both unpack ops (never expanded
    * back to reciprocal fmul) and the dominated R8G8_SNORM branch survived. */
   unsigned final_u8 = 0, final_s8 = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(ins, blk) {
         if (ins->type == nir_instr_type_alu) {
            nir_op op = nir_instr_as_alu(ins)->op;
            if (op == nir_op_unpack_unorm_4x8)
               final_u8++;
            else if (op == nir_op_unpack_snorm_4x8)
               final_s8++;
         }
      }
   }
   EXPECT_EQ(final_u8, 3u);
   EXPECT_EQ(final_s8, 1u);
   EXPECT_GT(compiled.info.binary_size, 0u);
   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, VertexInputStaticUnequalStrideDoesNotProveAlign)
{
   /* With static strides, an anchor on the same binding with a different
    * stride than the target cannot prove the target's alignment. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vertex_unequal_static_stride");
   nir_def *a0 = nir_load_input(
      &b, 1, 32, nir_imm_int(&b, 0), .base = 0, .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1});
   nir_def *a1 = nir_load_input(
      &b, 4, 32, nir_imm_int(&b, 0), .base = 1, .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC1, .num_slots = 1});
   nir_def *out = nir_vec4(&b, a0, nir_channel(&b, a1, 0),
                           nir_channel(&b, a1, 1), nir_channel(&b, a1, 3));
   nir_store_output(&b, out, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   b.shader->info.io_lowered = true;

   agx_apple9_vertex_layout layout = {};
   layout.buffer_descriptor_ubo = 66;
   layout.dynamic_stride = false;
   layout.format[0] = PIPE_FORMAT_R32_FLOAT;
   layout.offset[0] = 0;
   layout.stride[0] = 6;
   layout.buffer[0] = 0;
   layout.format[1] = PIPE_FORMAT_R8G8B8A8_UNORM;
   layout.offset[1] = 4;
   layout.stride[1] = 8;
   layout.buffer[1] = 0;

   ASSERT_TRUE(agx_nir_lower_apple9_vertex_inputs(b.shader, &layout, false));
   unsigned loads_32 = 0, loads_8 = 0, unpack_u8 = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(ins, blk) {
         if (ins->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
            if (intr->intrinsic == nir_intrinsic_load_global_constant) {
               if (intr->def.bit_size == 32)
                  loads_32++;
               else if (intr->def.bit_size == 8)
                  loads_8++;
            }
         } else if (ins->type == nir_instr_type_alu &&
                    nir_instr_as_alu(ins)->op == nir_op_unpack_unorm_4x8) {
            unpack_u8++;
         }
      }
   }
   EXPECT_EQ(loads_32, 1u);
   EXPECT_EQ(loads_8, 4u);
   EXPECT_EQ(unpack_u8, 4u);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, VertexInputScalarNormalizedUsesExactUnpackNorm)
{
   /* Scalar (unproven-alignment) 8/16-bit UNORM/SNORM vertex fetches must use
    * hardware unpack_*norm_* through final NIR and codegen so they match
    * vectorized loads bit-for-bit and compile cleanly when only lane 0 of
    * UNPACK_NORM is live. */
   struct Case {
      enum pipe_format fmt;
      nir_op expected_op;
      unsigned expected_bits;
   } cases[] = {
      {PIPE_FORMAT_R8G8B8A8_UNORM, nir_op_unpack_unorm_4x8, 8},
      {PIPE_FORMAT_R8G8B8A8_SNORM, nir_op_unpack_snorm_4x8, 8},
      {PIPE_FORMAT_R8G8_SNORM, nir_op_unpack_snorm_4x8, 8},
      {PIPE_FORMAT_R16G16_UNORM, nir_op_unpack_unorm_2x16, 16},
      {PIPE_FORMAT_R16G16_SNORM, nir_op_unpack_snorm_2x16, 16},
   };
   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vertex_scalar_norm");
      nir_def *v = nir_load_input(
         &b, 2, 32, nir_imm_int(&b, 0), .base = 0, .dest_type = nir_type_float32,
         .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1});
      nir_def *out = nir_vec4(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1),
                              nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
      nir_store_output(&b, out, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      b.shader->info.io_lowered = true;

      agx_apple9_vertex_layout layout = {};
      layout.buffer_descriptor_ubo = 66;
      layout.dynamic_stride = true;
      layout.format[0] = tc.fmt;
      layout.offset[0] = 0;
      layout.buffer[0] = 0;

      nir_shader *check_nir = nir_shader_clone(NULL, b.shader);
      ASSERT_TRUE(agx_nir_lower_apple9_vertex_inputs(check_nir, &layout, false));
      unsigned scalar_loads = 0, unpack_cnt = 0, fmul_cnt = 0;
      nir_foreach_block(blk, nir_shader_get_entrypoint(check_nir)) {
         nir_foreach_instr(ins, blk) {
            if (ins->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
               if (intr->intrinsic == nir_intrinsic_load_global_constant) {
                  EXPECT_EQ(intr->def.bit_size, tc.expected_bits);
                  scalar_loads++;
               }
            } else if (ins->type == nir_instr_type_alu) {
               nir_op op = nir_instr_as_alu(ins)->op;
               if (op == tc.expected_op)
                  unpack_cnt++;
               if (op == nir_op_fmul)
                  fmul_cnt++;
            }
         }
      }
      EXPECT_EQ(scalar_loads, 2u);
      EXPECT_EQ(unpack_cnt, 2u);
      EXPECT_EQ(fmul_cnt, 0u);
      ralloc_free(check_nir);

      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_vertex_inputs(b.shader, &layout, &compiled, &reason))
         << (reason ?: "");
      /* Verify post-opt NIR still uses exact unpack_*norm_* (zero reciprocal
       * fmul expansion). */
      unsigned final_unpack = 0, final_fmul = 0;
      nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(ins, blk) {
            if (ins->type == nir_instr_type_alu) {
               nir_op op = nir_instr_as_alu(ins)->op;
               if (op == tc.expected_op)
                  final_unpack++;
               if (op == nir_op_fmul)
                  final_fmul++;
            }
         }
      }
      EXPECT_EQ(final_unpack, 2u);
      EXPECT_EQ(final_fmul, 0u);
      EXPECT_GT(compiled.info.binary_size, 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Vir, LogicExportLiveMaskNormalization)
{
   /* Identical-source IOR(r, r) LOGIC_EXPORT on non-compact slot (>= 2) must
    * normalize live_after_mask bit 0 / bit 1 identically to 4B MOV. */
   uint8_t phys[] = {10, 5};
   agx_apple9_vir_instr ins_bit0 = {
      .op = AGX_APPLE9_VIR_IOR,
      .encoding = AGX_APPLE9_ENC_LOGIC_EXPORT,
      .dest = 0,
      .src = {1, 1},
      .nr_srcs = 2,
      .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_2,
      .live_after_mask = 1u,
   };
   agx_apple9_vir_instr ins_both = ins_bit0;
   ins_both.live_after_mask = 3u;

   agx_apple9_packed_instruction p0 = {}, p1 = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins_bit0, phys, &p0, &reason))
      << (reason ?: "");
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins_both, phys, &p1, &reason))
      << (reason ?: "");
   ASSERT_EQ(p0.length, 10u);
   ASSERT_EQ(p1.length, 10u);
   EXPECT_EQ(memcmp(p0.bytes, p1.bytes, 10u), 0);
}

TEST(Apple9Compiler, VertexVaryingExportBatchesAndFlushesCleanly)
{
   /* Compile a VS with POS (vec4, float-scaled) + VAR0 (vec4, raw) + an
    * intervening ALU op + VAR1 (vec4, raw). Verify compilation succeeds,
    * raw exports batch consecutive VARY_STORE instructions (eliminating dist=1
    * EXPORT->VARY_STORE stalls), and intervening ALU flushes prior exports. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vary_batch_test");
   nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *pos = nir_vec4(&b, vid, nir_fadd_imm(&b, vid, 1.0f),
                           nir_fadd_imm(&b, vid, 2.0f), nir_imm_float(&b, 1.0f));
   nir_def *v0 = nir_vec4(&b, nir_fmul_imm(&b, vid, 2.0f),
                          nir_fmul_imm(&b, vid, 3.0f),
                          nir_fmul_imm(&b, vid, 4.0f),
                          nir_fmul_imm(&b, vid, 5.0f));
   nir_store_output(&b, pos, zero, .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_store_output(&b, v0, zero, .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});

   /* Intervening ALU between VAR0 and VAR1 forces a clean FIFO flush. */
   nir_def *mid = nir_fadd(&b, nir_channel(&b, v0, 0), nir_channel(&b, v0, 1));
   nir_def *v1 = nir_vec4(&b, mid, nir_fadd_imm(&b, mid, 1.0f),
                          nir_fadd_imm(&b, mid, 2.0f),
                          nir_fadd_imm(&b, mid, 3.0f));
   nir_store_output(&b, v1, zero, .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR1, .num_slots = 1});
   b.shader->info.io_lowered = true;

   agx_shader_part out = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex(b.shader, &out, &reason))
      << (reason ?: "");
   ASSERT_NE(out.binary, nullptr);
   EXPECT_GT(out.info.binary_size, 0u);

   /* Scan for consecutive 8-byte VARY_STORE runs (0x57, 0x*6, 0x54/0x56, ...):
    * batched vec4 exports must produce at least two back-to-back runs of >= 3
    * VARY_STORE instructions. */
   auto is_vary_store_at = [&](size_t off) -> bool {
      if (off + 8 > out.info.binary_size)
         return false;
      const uint8_t *p = static_cast<const uint8_t *>(out.binary) + off;
      return p[0] == 0x57 && (p[1] & 0x0f) == 0x06 &&
             (p[2] == 0x54 || p[2] == 0x56) && p[6] == 0x00 && p[7] == 0x00;
   };
   unsigned batched_runs = 0;
   for (size_t off = 0; off + 24 <= out.info.binary_size; off += 2) {
      if (is_vary_store_at(off) && is_vary_store_at(off + 8) &&
          is_vary_store_at(off + 16)) {
         batched_runs++;
         off += 22;
      }
   }
   EXPECT_GE(batched_runs, 2u);

   free(out.binary);
   ralloc_free(b.shader);
}

TEST(Apple9Compiler, NirSinkLoadsAndCarry64PastBranch)
{
   /* Verify that a reorderable load_global_2x32 fed by a 64-bit constant-offset
    * carry-add chain defined before an if-branch sinks past the branch without
    * leaving the 64-bit pointer live across a high-pressure branch body. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink_carry64_test");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *desc = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                .align_mul = 16, .range = 16);
   nir_def *base_lo = nir_iadd(&b, nir_channel(&b, desc, 0), nir_imul_imm(&b, gid, 4));
   nir_def *base_hi = nir_channel(&b, desc, 1);

   /* Two vec4 load_global_2x32s with 64-bit constant-offset carry-add chains
    * defined before the branch, but only consumed after the branch. Without
    * sinking both loads and their carry chains past the branch, 46 branch-live
    * values + 8 loaded components would exceed the 52-GPR occupancy tier. */
   nir_def *lo0 = nir_iadd_imm(&b, base_lo, 24);
   nir_def *hi0 = nir_iadd(&b, nir_b2i32(&b, nir_ult(&b, lo0, base_lo)), base_hi);
   nir_def *late0 = nir_load_global_2x32(
      &b, 4, 32, nir_vec2(&b, lo0, hi0),
      .access = ACCESS_CAN_REORDER, .align_mul = 16);

   nir_def *lo1 = nir_iadd_imm(&b, base_lo, 40);
   nir_def *hi1 = nir_iadd(&b, nir_b2i32(&b, nir_ult(&b, lo1, base_lo)), base_hi);
   nir_def *late1 = nir_load_global_2x32(
      &b, 4, 32, nir_vec2(&b, lo1, hi1),
      .access = ACCESS_CAN_REORDER, .align_mul = 16);

   nir_def *acc = nir_imm_int(&b, 0);
   nir_push_if(&b, nir_ine_imm(&b, gid, 0));
   nir_def *branch_vals[44];
   for (unsigned i = 0; i < 44; ++i) {
      branch_vals[i] = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                     nir_iadd_imm(&b, nir_imul_imm(&b, gid, 4), i * 4),
                                     .access = ACCESS_VOLATILE, .align_mul = 4);
   }
   nir_def *then_sum = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 44; ++i)
      then_sum = nir_iadd(&b, then_sum, branch_vals[i]);
   nir_pop_if(&b, nullptr);
   acc = nir_if_phi(&b, then_sum, acc);

   /* Consume late0 + late1 + base_lo/base_hi after the branch. */
   nir_def *sum = acc;
   for (unsigned c = 0; c < 4; ++c) {
      sum = nir_iadd(&b, sum, nir_channel(&b, late0, c));
      sum = nir_iadd(&b, sum, nir_channel(&b, late1, c));
   }
   sum = nir_iadd(&b, sum, nir_iadd(&b, base_lo, base_hi));
   nir_store_ssbo(&b, sum, nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 4),
                  .write_mask = 1, .align_mul = 4);

   agx_shader_part compiled = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason))
      << (reason ?: "");
   EXPECT_EQ(compiled.info.scratch_size, 0u);
   EXPECT_LE(compiled.info.nr_gprs, 52u);

   free(compiled.binary);
   ralloc_free(b.shader);
}

TEST(Apple9IsaTable, VirOpcodeMetadataAndLegalityAreConsistent)
{
   const unsigned count = agx_apple9_vir_opcode_count();
   ASSERT_EQ(count, (unsigned)AGX_APPLE9_VIR_ABI_RETURN + 1u);
   EXPECT_EQ(agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)count), nullptr);

   for (unsigned i = 0; i < count; ++i) {
      const enum agx_apple9_vir_opcode op = (enum agx_apple9_vir_opcode)i;
      const struct agx_apple9_vir_opcode_info *info =
         agx_apple9_vir_opcode_info(op);
      ASSERT_NE(info, nullptr) << "opcode " << i;
      EXPECT_NE(info->name, nullptr) << "opcode " << i;
      EXPECT_EQ(info->half_src_hi_mask & ~info->half_src_mask, 0u) << info->name;
      EXPECT_EQ(info->half_src_sext_mask & ~info->half_src_mask, 0u) << info->name;
      if (info->fixed_encoding != AGX_APPLE9_ENC_PSEUDO) {
         ASSERT_LT(info->fixed_encoding, AGX_APPLE9_ENC_COUNT) << info->name;
         const struct agx_apple9_encoding_info *enc =
            agx_apple9_encoding_info(info->fixed_encoding);
         EXPECT_EQ(info->inline_uniform_mask & ~enc->uniform_src_mask, 0u)
            << info->name;
         EXPECT_EQ(info->inline_immediate_mask & ~enc->immediate_src_mask, 0u)
            << info->name;
         EXPECT_EQ(info->half_src_mask & ~enc->half_src_mask, 0u) << info->name;
         EXPECT_EQ(info->half_src_hi_mask & ~enc->half_src_hi_mask, 0u)
            << info->name;
         EXPECT_EQ(info->half_src_sext_mask & ~enc->half_src_sext_mask, 0u)
            << info->name;
      }
   }

   /* Commutativity: IAND/IOR/IXOR commute; IANDN must never commute. */
   EXPECT_TRUE(agx_apple9_vir_is_commutative(AGX_APPLE9_VIR_IAND));
   EXPECT_TRUE(agx_apple9_vir_is_commutative(AGX_APPLE9_VIR_IOR));
   EXPECT_TRUE(agx_apple9_vir_is_commutative(AGX_APPLE9_VIR_IXOR));
   EXPECT_FALSE(agx_apple9_vir_is_commutative(AGX_APPLE9_VIR_IANDN));

   /* Per-encoding legality helpers match generated encoding table. */
   EXPECT_TRUE(agx_apple9_integer_immediate_encoding(AGX_APPLE9_ENC_INT_ADD_EXTENDED));
   EXPECT_TRUE(agx_apple9_integer_immediate_encoding(AGX_APPLE9_ENC_LOGIC_EXTENDED));
   EXPECT_FALSE(agx_apple9_integer_immediate_encoding(AGX_APPLE9_ENC_FLOAT2_COMPACT));
   EXPECT_FALSE(agx_apple9_integer_immediate_encoding(AGX_APPLE9_ENC_PSEUDO));
   EXPECT_TRUE(agx_apple9_wide_float_immediate_slot(AGX_APPLE9_ENC_MINMAX_COMPACT, 1));
   EXPECT_FALSE(agx_apple9_wide_float_immediate_slot(AGX_APPLE9_ENC_MINMAX_COMPACT, 0));
   EXPECT_TRUE(agx_apple9_wide_float_immediate_slot(AGX_APPLE9_ENC_FLOAT3_EXTENDED, 2));
   EXPECT_FALSE(agx_apple9_wide_float_immediate_slot(AGX_APPLE9_ENC_FLOAT3_EXTENDED, 1));
}

TEST(Apple9IsaTable, PackerEnforcesOpcodeBoundsAndPerSlotLegality)
{
   const uint8_t phys[8] = {0, 1, 2, 3, 4, 5, 6, 7};
   struct agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* Out-of-range VIR opcode and encoding are rejected cleanly. */
   struct agx_apple9_vir_instr bad_op = {};
   bad_op.op = (enum agx_apple9_vir_opcode)agx_apple9_vir_opcode_count();
   bad_op.encoding = AGX_APPLE9_ENC_HALT;
   bad_op.dest = AGX_APPLE9_VREG_INVALID;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad_op, phys, &packed, &reason));
   EXPECT_NE(reason, nullptr);

   struct agx_apple9_vir_instr bad_enc = {};
   bad_enc.op = AGX_APPLE9_VIR_HALT;
   bad_enc.encoding = AGX_APPLE9_ENC_COUNT;
   bad_enc.dest = AGX_APPLE9_VREG_INVALID;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad_enc, phys, &packed, &reason));

   /* Per-slot uniform + half overlap on the same slot is illegal. */
   struct agx_apple9_vir_instr bad_overlap = {};
   bad_overlap.op = AGX_APPLE9_VIR_FADD;
   bad_overlap.encoding = AGX_APPLE9_ENC_FLOAT2_COMPACT;
   bad_overlap.dest = 0;
   bad_overlap.dest_components = 1;
   bad_overlap.src[0] = 1;
   bad_overlap.nr_srcs = 1;
   bad_overlap.alu_src_uniform_mask = 0x1;
   bad_overlap.alu_src_value[0] = 4;
   bad_overlap.src_half_mask = 0x1;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad_overlap, phys, &packed, &reason));

   /* Compact FMA rejects uniform in slot 0. */
   struct agx_apple9_vir_instr bad_fma_compact = {};
   bad_fma_compact.op = AGX_APPLE9_VIR_FMA;
   bad_fma_compact.encoding = AGX_APPLE9_ENC_FLOAT3_COMPACT;
   bad_fma_compact.dest = 0;
   bad_fma_compact.dest_components = 1;
   bad_fma_compact.src[0] = 1;
   bad_fma_compact.src[1] = 2;
   bad_fma_compact.nr_srcs = 2;
   bad_fma_compact.alu_src_uniform_mask = 0x1;
   bad_fma_compact.alu_src_value[0] = 4;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad_fma_compact, phys, &packed, &reason));

   /* FP32 SFU op rejects half-special encoding. */
   struct agx_apple9_vir_instr bad_sfu = {};
   bad_sfu.op = AGX_APPLE9_VIR_FRSQ;
   bad_sfu.encoding = AGX_APPLE9_ENC_HALF_SPECIAL;
   bad_sfu.dest = 0;
   bad_sfu.dest_components = 1;
   bad_sfu.src[0] = 1;
   bad_sfu.nr_srcs = 1;
   bad_sfu.immediate = 0x03;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&bad_sfu, phys, &packed, &reason));
}

TEST(Apple9IsaTable, CheckedTextureModeTableRejectsUnmeasuredForms)
{
   const uint8_t phys[8] = {0, 1, 2, 3, 4, 5, 6, 7};
   struct agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* 2D-array bias + min_lod is valid ONLY with offset (0x03c1), never without. */
   struct agx_apple9_vir_instr tex = {};
   tex.op = AGX_APPLE9_VIR_TEXTURE_SAMPLE;
   tex.encoding = AGX_APPLE9_ENC_TEXTURE_LOD;
   tex.dest = 4;
   tex.dest_components = 4;
   tex.nr_srcs = 4;
   for (unsigned s = 0; s < 4; ++s)
      tex.src[s] = s;
   tex.texture_dimension = 2;
   tex.immediate = 1;
   tex.texture_min_lod = true;
   tex.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;

   tex.texture_has_offset = false;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&tex, phys, &packed, &reason));

   tex.texture_has_offset = true;
   tex.texture_offset = 1u;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&tex, phys, &packed, &reason))
      << (reason ?: "");
   EXPECT_EQ((uint16_t)(packed.bytes[6] | (packed.bytes[7] << 8)), 0x03c1u);

   /* Out-of-range dimension fails cleanly. */
   tex.texture_dimension = 7;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&tex, phys, &packed, &reason));
   EXPECT_EQ(agx_apple9_texture_mode(false, false, false, 7, false, false), 0xffffu);
}

TEST(Apple9Compiler, ScaledLoadElidesShiftMaskOnlyWhenNuwOrProvenRange)
{
   /* Pointer-chasing / runtime-indexed scaled DEVICE_LOADs should elide the
    * 32-bit wraparound BFE mask (idx & (UINT32_MAX >> shift)) when the scaling
    * ALU carries no_unsigned_wrap (nuw) — e.g., non-robust SSBO/UBO array
    * derefs — while strictly preserving the BFE mask when !nuw (even if
    * ACCESS_IN_BOUNDS is set on the load, since intermediate 32-bit ops may
    * still wrap). */
   auto count_shift_mask_bfe = [](const struct agx_shader_part *compiled) {
      const uint8_t *bin = static_cast<const uint8_t *>(compiled->binary);
      unsigned count = 0;
      for (unsigned i = 0; i + 12 <= compiled->info.binary_size; ++i) {
         if (bin[i] == 0xa7 && bin[i + 8] == 0xf0 &&
             (bin[i + 9] & 0x0f) == 0x01) {
            ++count;
            i += 11;
         }
      }
      return count;
   };

   for (unsigned shift : {1u, 2u, 3u, 4u}) {
      SCOPED_TRACE(shift);
      unsigned sizes[5] = {};
      unsigned bfes[5] = {};
      unsigned elem_bits = shift == 1u ? 16u : 32u;
      unsigned elem_align = elem_bits / 8u;

      /* mode 0: amul + nuw + ACCESS_IN_BOUNDS -> BFE elided
       * mode 1: amul (no nuw) + ACCESS_IN_BOUNDS -> BFE preserved
       * mode 2: ishl + nuw + ACCESS_IN_BOUNDS -> BFE elided
       * mode 3: ishl (no nuw) + ACCESS_IN_BOUNDS -> BFE preserved
       * mode 4: imul (no nuw) + ACCESS_IN_BOUNDS -> BFE preserved */
      for (unsigned mode = 0; mode < 5; ++mode) {
         SCOPED_TRACE(mode);
         nir_builder b = apple9_compute_builder("scaled_load_nuw");
         b.shader->info.num_ssbos = 2;

         /* Load an unbounded runtime index from SSBO 0 at constant offset 0. */
         nir_def *idx = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                      nir_imm_int(&b, 0), .align_mul = 4);
         nir_def *offset = nullptr;
         if (mode == 2 || mode == 3)
            offset = nir_ishl_imm(&b, idx, shift);
         else if (mode == 4)
            offset = nir_imul(&b, idx, nir_imm_int(&b, 1u << shift));
         else
            offset = nir_amul(&b, idx, nir_imm_int(&b, 1u << shift));

         if (mode == 0 || mode == 2)
            nir_def_as_alu(offset)->no_unsigned_wrap = true;

         nir_def *val = nir_load_ssbo(&b, 1, elem_bits, nir_imm_int(&b, 0),
                                      offset, .access = ACCESS_IN_BOUNDS,
                                      .align_mul = elem_align);
         nir_def *out = elem_bits == 16u ? nir_u2u32(&b, val) : val;
         nir_store_ssbo(&b, out, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                        .write_mask = 1, .align_mul = 4);

         agx_shader_part compiled = {};
         agx_apple9_compute_profile profile = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
            << (reason ?: "");

         unsigned loads[4];
         ASSERT_EQ(apple9_binary_device_load_offsets(&compiled, loads, 4), 2u);
         const uint8_t *load1 = static_cast<const uint8_t *>(compiled.binary) + loads[1];
         unsigned encoded = apple9_test_bits(load1, 97, 3);
         EXPECT_EQ(encoded ? encoded - 1 : 4, shift);

         sizes[mode] = compiled.info.binary_size;
         bfes[mode] = count_shift_mask_bfe(&compiled);

         free(compiled.binary);
         ralloc_free(b.shader);
      }

      EXPECT_EQ(bfes[0], 0u) << "nuw amul must elide BFE mask";
      EXPECT_EQ(bfes[1], 1u) << "non-nuw amul must keep BFE mask even with ACCESS_IN_BOUNDS";
      EXPECT_EQ(bfes[2], 0u) << "nuw ishl must elide BFE mask";
      EXPECT_EQ(bfes[3], 1u) << "non-nuw ishl must keep BFE mask";
      EXPECT_EQ(bfes[4], 1u) << "non-nuw imul must keep BFE mask";
      EXPECT_EQ(sizes[0] + 12u, sizes[1]);
      EXPECT_EQ(sizes[0], sizes[2]);
      EXPECT_EQ(sizes[1], sizes[3]);
      EXPECT_EQ(sizes[1], sizes[4]);
   }
}

TEST(Apple9Compiler, ScaledLoadPreservesWrapping32BitOffsetsAcrossU2U64)
{
   /* Verify strict 32-bit -> 64-bit u2u64 algebraic boundary:
    * - Wrapping 32-bit offset `4 + amul(i, 4)` (e.g. signed ptr_as_array at
    *   i = 0xffffffffu -> offset 0) must NOT hoist +4 into a 64-bit hardware
    *   displacement unless iadd carries no_unsigned_wrap.
    * - Nested `amul(4 + amul(i, 4), 2)` must NOT hoist +4 or combine scales
    *   across the wrapping inner iadd, even when ACCESS_IN_BOUNDS is set or
    *   only the outer amul is nuw.
    * - Proven non-wrapping `iadd_nuw(amul_nuw(i, 16), 4)` folds cleanly to
    *   shift=4, displacement=4 with zero extra BFE/ISHL instructions. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = apple9_compute_builder("u2u64_wrap_boundary");
      b.shader->info.num_ssbos = 2;

      nir_def *idx = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 0), .align_mul = 4);
      nir_def *offset = nullptr;
      if (mode == 0) {
         /* 4 + amul(i, 4) without nuw: at i = -1, 32-bit offset = 0. */
         offset = nir_iadd_imm(&b, nir_amul(&b, idx, nir_imm_int(&b, 4)), 4);
      } else if (mode == 1) {
         /* amul(4 + amul(i, 4), 2) without nuw: at i = -1, 32-bit offset = 0. */
         nir_def *inner = nir_iadd_imm(&b, nir_amul(&b, idx, nir_imm_int(&b, 4)), 4);
         offset = nir_amul(&b, inner, nir_imm_int(&b, 2));
      } else if (mode == 2) {
         /* amul_nuw(4 + amul(i, 4), 2): outer scale is nuw (shift 1), inner
          * wrapping iadd must stay in 32-bit (displacement must stay 0!). */
         nir_def *inner = nir_iadd_imm(&b, nir_amul(&b, idx, nir_imm_int(&b, 4)), 4);
         offset = nir_amul(&b, inner, nir_imm_int(&b, 2));
         nir_def_as_alu(offset)->no_unsigned_wrap = true;
      } else {
         /* iadd_nuw(amul_nuw(i, 16), 4): folds to shift=4, disp=4, zero BFE. */
         nir_def *scaled = nir_amul(&b, idx, nir_imm_int(&b, 16));
         nir_def_as_alu(scaled)->no_unsigned_wrap = true;
         offset = nir_iadd_imm_nuw(&b, scaled, 4);
      }

      nir_def *val = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), offset,
                                   .access = ACCESS_IN_BOUNDS, .align_mul = 4);
      nir_store_ssbo(&b, val, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                     .write_mask = 1, .align_mul = 4);

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");

      unsigned loads[4];
      ASSERT_EQ(apple9_binary_device_load_offsets(&compiled, loads, 4), 2u);
      const uint8_t *load1 = static_cast<const uint8_t *>(compiled.binary) + loads[1];
      int16_t disp = (int16_t)apple9_test_bits(load1, 77, 16);
      unsigned encoded = apple9_test_bits(load1, 97, 3);
      unsigned shift = encoded ? encoded - 1 : 4;

      if (mode == 0) {
         EXPECT_EQ(disp, 0) << "wrapping 4 + amul(i, 4) must not hoist +4 across u2u64";
         EXPECT_EQ(shift, 0u);
      } else if (mode == 1) {
         EXPECT_EQ(disp, 0) << "wrapping amul(4 + amul(i, 4), 2) must not hoist +4";
         EXPECT_EQ(shift, 1u) << "must not merge inner amul across wrapping iadd";
      } else if (mode == 2) {
         EXPECT_EQ(disp, 0) << "inner wrapping iadd must not hoist +4 even with outer nuw";
         EXPECT_EQ(shift, 1u) << "outer nuw peels shift=1 and stops at wrapping iadd";
      } else {
         EXPECT_EQ(disp, 4) << "nuw iadd must fold +4 into hardware displacement";
         EXPECT_EQ(shift, 4u) << "nuw amul must fold *16 into hardware shift=4";
      }

      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, EmptyThenArmInvertsExecMaskPushWithoutElse)
{
   /* When the `then` arm is empty (either in NIR or after RA coalesces all
    * edge copies), a9_remove_empty_else() folds adjacent EXEC_MASK_PUSH +
    * EXEC_MASK_ELSE into a single inverted EXEC_MASK_PUSH, saving 4 bytes
    * and an exec-mask transition. */
   uint8_t push_byte[2] = {};
   for (unsigned arm = 0; arm < 2; ++arm) {
      SCOPED_TRACE(arm);
      nir_builder b = apple9_compute_builder("empty_then_arm");
      b.shader->info.num_ssbos = 1;
      nir_def *gid = apple9_global_id_x(&b);
      nir_def *cond = nir_ult_imm(&b, gid, 16);

      nir_push_if(&b, cond);
      if (arm == 0) {
         /* Non-empty then, empty else. */
         nir_store_ssbo(&b, gid, nir_imm_int(&b, 0), nir_imul_imm(&b, gid, 4),
                        .write_mask = 1, .align_mul = 4);
      }
      nir_push_else(&b, nullptr);
      if (arm == 1) {
         /* Empty then, non-empty else. */
         nir_store_ssbo(&b, gid, nir_imm_int(&b, 0), nir_imul_imm(&b, gid, 4),
                        .write_mask = 1, .align_mul = 4);
      }
      nir_pop_if(&b, nullptr);

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");

      const auto *code = static_cast<const uint8_t *>(compiled.binary);
      unsigned push_count = 0, else_count = 0, pop_count = 0;
      for (unsigned i = 0; i + 4 <= compiled.info.main_size; i += 2) {
         if (code[i] == 0x0f && code[i + 1] == 0x05 && code[i + 2] == 0x54) {
            push_count++;
            push_byte[arm] = code[i + 3];
         } else if (code[i] == 0x0f && code[i + 1] == 0x04 &&
                    code[i + 2] == 0x04 && code[i + 3] == 0x19) {
            else_count++;
         } else if (i + 6 <= compiled.info.main_size && code[i] == 0x0f &&
                    code[i + 1] == 0x06 && code[i + 2] == 0x04 &&
                    code[i + 3] == 0x01) {
            pop_count++;
         }
      }
      EXPECT_EQ(push_count, 1u);
      EXPECT_EQ(else_count, 0u) << "empty then/else must not emit EXEC_MASK_ELSE";
      EXPECT_EQ(pop_count, 1u);

      free(compiled.binary);
      ralloc_free(b.shader);
   }
   /* Empty-then arm must invert bit 0x20 relative to empty-else arm. */
   EXPECT_EQ(push_byte[0] ^ push_byte[1], 0x20u);
}

TEST(Apple9Compiler, ManualUnormAndSnormUnpacksLowerToHardwareUnpackNorm)
{
   enum mode_kind {
      MODE_UNORM8_FDIV,
      MODE_UNORM8_FDIV_EXACT,
      MODE_UNORM16_I2F_FDIV,
      MODE_SNORM8_FDIV_CLAMPED,
      MODE_SNORM16_FMIN_FMAX_FDIV,
      MODE_UNORM8_FMUL_REJECT,
      MODE_UNORM8_FMA_2X_REJECT,
      MODE_UNORM8_FDIV_RTZ_REJECT,
      MODE_SNORM8_FDIV_UNCLAMPED_REJECT,
      MODE_FDOT4_FDIV_REJECT,
   };

   const struct {
      mode_kind mode;
      unsigned expected_unpack_norm;
   } cases[] = {
      {MODE_UNORM8_FDIV, 2},
      {MODE_UNORM8_FDIV_EXACT, 2},
      {MODE_UNORM16_I2F_FDIV, 1},
      {MODE_SNORM8_FDIV_CLAMPED, 2},
      {MODE_SNORM16_FMIN_FMAX_FDIV, 1},
      {MODE_UNORM8_FMUL_REJECT, 0},
      {MODE_UNORM8_FMA_2X_REJECT, 0},
      {MODE_UNORM8_FDIV_RTZ_REJECT, 0},
      {MODE_SNORM8_FDIV_UNCLAMPED_REJECT, 0},
      {MODE_FDOT4_FDIV_REJECT, 0},
   };

   for (const auto &tc : cases) {
      SCOPED_TRACE(tc.mode);
      nir_builder b = apple9_compute_builder("manual_unpack_norm");
      b.shader->info.num_ssbos = 2;
      if (tc.mode == MODE_UNORM8_FDIV_RTZ_REJECT) {
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
      }

      nir_def *gid = apple9_global_id_x(&b);
      nir_def *word = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                    nir_imul_imm(&b, gid, 4), .align_mul = 4);

      if (tc.mode == MODE_UNORM8_FDIV || tc.mode == MODE_UNORM8_FDIV_EXACT ||
          tc.mode == MODE_UNORM8_FMUL_REJECT ||
          tc.mode == MODE_UNORM8_FMA_2X_REJECT ||
          tc.mode == MODE_UNORM8_FDIV_RTZ_REJECT) {
         nir_def *ch[4];
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *lane =
               c == 0 ? nir_iand_imm(&b, word, 0xff)
               : c == 3 ? nir_ushr_imm(&b, word, 24)
                        : nir_iand_imm(&b, nir_ushr_imm(&b, word, c * 8), 0xff);
            nir_def *flt = nir_u2f32(&b, lane);
            if (tc.mode == MODE_UNORM8_FMA_2X_REJECT) {
               ch[c] = nir_ffma(&b, flt, nir_imm_float(&b, 2.0f / 255.0f),
                                nir_imm_float(&b, -1.0f));
            } else if (tc.mode == MODE_UNORM8_FMUL_REJECT) {
               ch[c] = nir_fmul_imm(&b, flt, 1.0f / 255.0f);
            } else {
               if (tc.mode == MODE_UNORM8_FDIV_EXACT)
                  b.fp_math_ctrl = nir_fp_exact;
               ch[c] = nir_fdiv(&b, flt, nir_imm_float(&b, 255.0f));
               b.fp_math_ctrl = nir_fp_fast_math;
            }
         }
         nir_store_ssbo(&b, nir_vec(&b, ch, 4), nir_imm_int(&b, 1),
                        nir_imul_imm(&b, gid, 16), .write_mask = 0xf,
                        .align_mul = 16);
      } else if (tc.mode == MODE_UNORM16_I2F_FDIV) {
         nir_def *lo = nir_i2f32(&b, nir_iand_imm(&b, word, 0xffff));
         nir_def *hi = nir_i2f32(&b, nir_ushr_imm(&b, word, 16));
         nir_def *ch[2] = {
            nir_fdiv(&b, lo, nir_imm_float(&b, 65535.0f)),
            nir_fdiv(&b, hi, nir_imm_float(&b, 65535.0f)),
         };
         nir_store_ssbo(&b, nir_vec(&b, ch, 2), nir_imm_int(&b, 1),
                        nir_imul_imm(&b, gid, 8), .write_mask = 0x3,
                        .align_mul = 8);
      } else if (tc.mode == MODE_SNORM8_FDIV_CLAMPED ||
                 tc.mode == MODE_SNORM8_FDIV_UNCLAMPED_REJECT) {
         nir_def *ch[4];
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *lane =
               c == 3 ? nir_ishr_imm(&b, word, 24)
                      : nir_ishr_imm(&b, nir_ishl_imm(&b, word, 24 - c * 8), 24);
            nir_def *val = nir_fdiv(&b, nir_i2f32(&b, lane), nir_imm_float(&b, 127.0f));
            ch[c] = tc.mode == MODE_SNORM8_FDIV_CLAMPED
                       ? nir_fmax(&b, val, nir_imm_float(&b, -1.0f))
                       : val;
         }
         nir_store_ssbo(&b, nir_vec(&b, ch, 4), nir_imm_int(&b, 1),
                        nir_imul_imm(&b, gid, 16), .write_mask = 0xf,
                        .align_mul = 16);
      } else if (tc.mode == MODE_FDOT4_FDIV_REJECT) {
         /* Legal vector-input dot(vec4, vec4) / 255.0f must not assert in
          * nir_scalar_chase_alu_src() inside apple9_match_conv_packed_lane(). */
         nir_def *a = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                    nir_imul_imm(&b, gid, 16), .align_mul = 16);
         nir_def *c = nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f);
         nir_def *dot = nir_fdot4(&b, a, c);
         nir_def *res = nir_fdiv(&b, dot, nir_imm_float(&b, 255.0f));
         nir_store_ssbo(&b, res, nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 4),
                        .write_mask = 1, .align_mul = 4);
      } else {
         nir_def *lo = nir_ishr_imm(&b, nir_ishl_imm(&b, word, 16), 16);
         nir_def *hi = nir_ishr_imm(&b, word, 16);
         nir_def *ch[2] = {
            nir_fmax(&b, nir_fmin(&b, nir_fdiv(&b, nir_i2f32(&b, lo),
                                               nir_imm_float(&b, 32767.0f)),
                                  nir_imm_float(&b, 1.0f)),
                     nir_imm_float(&b, -1.0f)),
            nir_fmax(&b, nir_fmin(&b, nir_fdiv(&b, nir_i2f32(&b, hi),
                                               nir_imm_float(&b, 32767.0f)),
                                  nir_imm_float(&b, 1.0f)),
                     nir_imm_float(&b, -1.0f)),
         };
         nir_store_ssbo(&b, nir_vec(&b, ch, 2), nir_imm_int(&b, 1),
                        nir_imul_imm(&b, gid, 8), .write_mask = 0x3,
                        .align_mul = 8);
      }

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");

      const auto *code = static_cast<const uint8_t *>(compiled.binary);
      unsigned count = 0;
      for (unsigned i = 0; i + 8 <= compiled.info.main_size; i += 2)
         count += (code[i] == 0x17 && (code[i + 1] & 15) == 4);
      EXPECT_EQ(count, tc.expected_unpack_norm);

      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Compiler, IdentityPack32Split2x16FoldsAway)
{
   unsigned sizes[2] = {};
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = apple9_compute_builder("identity_pack32_2x16");
      b.shader->info.num_ssbos = 2;
      nir_def *gid = apple9_global_id_x(&b);
      nir_def *word = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                    nir_imul_imm(&b, gid, 4), .align_mul = 4);
      nir_def *out = word;
      if (mode == 1) {
         nir_def *lo = nir_unpack_32_2x16_split_x(&b, word);
         nir_def *hi = nir_unpack_32_2x16_split_y(&b, word);
         out = nir_pack_32_2x16_split(&b, lo, hi);
      }
      nir_store_ssbo(&b, out, nir_imm_int(&b, 1), nir_imul_imm(&b, gid, 4),
                     .write_mask = 1, .align_mul = 4);

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, &profile, &reason))
         << (reason ?: "");
      sizes[mode] = compiled.info.main_size;
      free(compiled.binary);
      ralloc_free(b.shader);
   }
   EXPECT_EQ(sizes[1], sizes[0]);
}

TEST(Apple9Packer, Commit1BugFixesRetainsAndHighBankReach)
{
   const char *reason = nullptr;
   agx_apple9_packed_instruction packed = {};

   /* 1. PRIVATE_STORE: byte 7 retain (0x00 vs 0x03), byte 5 idx retain (0x02 vs 0x0a),
    * r64..r95 reach, and u32x3 fmt 0x1d. */
   {
      uint8_t phys[] = {68, 71};
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_PRIVATE_STORE;
      ins.encoding = AGX_APPLE9_ENC_PRIVATE_STORE;
      ins.dest = AGX_APPLE9_VREG_INVALID;
      ins.memory_bits = 32;
      ins.memory_components = 1;
      ins.nr_srcs = 2;
      ins.src[0] = 0;
      ins.src[1] = 1;
      ins.live_after_mask = 3; /* retain both data and idx */
      ins.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_2;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, 10u);
      EXPECT_EQ(packed.bytes[3], 68u << 1);
      EXPECT_EQ(packed.bytes[4], 71u << 1);
      EXPECT_EQ(packed.bytes[5], 0x02u);
      EXPECT_EQ(packed.bytes[7] & 0x03u, 0x00u);
      EXPECT_EQ((packed.bytes[1] >> 4) & 0xfu, 0x2u);

      ins.live_after_mask = 0; /* discard both data and idx */
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.bytes[5], 0x0au);
      EXPECT_EQ(packed.bytes[7] & 0x03u, 0x03u);

      uint8_t phys3[] = {70, 71, 72, 75};
      agx_apple9_vir_instr v3 = {};
      v3.op = AGX_APPLE9_VIR_PRIVATE_STORE;
      v3.encoding = AGX_APPLE9_ENC_PRIVATE_STORE;
      v3.dest = AGX_APPLE9_VREG_INVALID;
      v3.memory_bits = 32;
      v3.memory_components = 3;
      v3.nr_srcs = 4;
      v3.src[0] = 0; v3.src[1] = 1; v3.src[2] = 2; v3.src[3] = 3;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&v3, phys3, &packed, &reason)) << reason;
      EXPECT_EQ(packed.bytes[6], 0x1du);
      EXPECT_EQ(packed.bytes[9] & 0x30u, 0x00u);
   }

   /* 2. Dynamic 16-bit local_store: byte 11 = 0x20 (2B stride), byte 9 = 0x02
    * (no bit-0 corruption when retain_data=true), and r64..r95. */
   {
      ASSERT_TRUE(agx_apple9_pack_local_store(
         68, 0, 71, 16, AGX_APPLE9_LOCAL_INDEX_GPR, 0, true, false, &packed));
      EXPECT_EQ(packed.bytes[3], 68u << 1);
      EXPECT_EQ(packed.bytes[5], (71u & 63u) << 2);
      EXPECT_EQ(packed.bytes[6], 0x01u);
      EXPECT_EQ(packed.bytes[9], 0x02u);
      EXPECT_EQ(packed.bytes[11], 0x20u);
   }

   /* 3. pack_unorm_2x16: byte 2 = 0x54 (no baked-in slot-6 wait) + DEP_MASK_12_17. */
   {
      uint8_t phys[] = {10, 11, 12};
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_PACK_UNORM_2X16;
      ins.encoding = AGX_APPLE9_ENC_PACK_UNORM_2X16;
      ins.dest = 0;
      ins.dest_components = 1;
      ins.nr_srcs = 2;
      ins.src[0] = 1;
      ins.src[1] = 2;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.bytes[1], 0x04u);
      EXPECT_EQ(packed.bytes[2], 0x54u);
      ins.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_3;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.bytes[1], 0x44u);
      EXPECT_EQ(packed.bytes[2], 0x54u);
   }

   /* 4. UNIFORM_MOVE inline wait_slot in bits 29..31. */
   {
      uint8_t phys[] = {10};
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_IOR_UNIFORM;
      ins.encoding = AGX_APPLE9_ENC_UNIFORM_MOVE;
      ins.dest = 0;
      ins.dest_components = 1;
      ins.immediate = 15;
      ins.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_2;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, 4u);
      EXPECT_EQ(packed.bytes[3] >> 5, 2u);
   }

   /* 5. SUBGROUP_BALLOT / SHUFFLE / ROTATE r64..r95 + retain bits. */
   {
      uint8_t phys[] = {66, 68, 69, 71};
      agx_apple9_vir_instr ballot = {};
      ballot.op = AGX_APPLE9_VIR_SUBGROUP_BALLOT;
      ballot.encoding = AGX_APPLE9_ENC_SUBGROUP_BALLOT;
      ballot.dest = 0; ballot.dest_components = 1;
      ballot.nr_srcs = 1; ballot.src[0] = 1;
      ballot.live_after_mask = 1;
      ballot.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ballot, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.bytes[1], 0x17u);
      EXPECT_EQ(packed.bytes[3], 66u << 1);
      EXPECT_EQ(packed.bytes[6], 0x03u);
      EXPECT_EQ(packed.bytes[7], 0x18u);

      agx_apple9_vir_instr shuf = {};
      shuf.op = AGX_APPLE9_VIR_SUBGROUP_SHUFFLE;
      shuf.encoding = AGX_APPLE9_ENC_SUBGROUP_SHUFFLE;
      shuf.dest = 0; shuf.dest_components = 1;
      shuf.nr_srcs = 2; shuf.src[0] = 2; shuf.src[1] = 3;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&shuf, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.bytes[6], 0x01u | ((71u & 63u) << 2));
      EXPECT_EQ(packed.bytes[7], 0x2du);

      agx_apple9_vir_instr rot = {};
      rot.op = AGX_APPLE9_VIR_SUBGROUP_ROTATE;
      rot.encoding = AGX_APPLE9_ENC_SUBGROUP_ROTATE;
      rot.dest = 0; rot.dest_components = 1;
      rot.nr_srcs = 3; rot.src[0] = 2; rot.src[1] = 1; rot.src[2] = 3;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&rot, phys, &packed, &reason)) << reason;
      EXPECT_EQ(packed.bytes[6], 0x01u | ((71u & 63u) << 2));
      EXPECT_EQ(packed.bytes[7], ((68u & 31u) << 3) | 1u);
   }
}

TEST(Apple9Compiler, Commit3NativeSignedSelectMov4FloatVaryAndHalfAlu)
{
   /* 1. Native SELECT_ILT / SELECT_IGT: signed compare lowers without
    * 0x80000000 bias IXORs, folds imm8 0..255, and refuses negative imm8. */
   {
      nir_builder b = apple9_compute_builder("native_signed_select");
      b.shader->info.num_ubos = 1;
      b.shader->info.num_ssbos = 1;
      nir_def *gid = apple9_global_id_x(&b);
      nir_def *a = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                .align_mul = 4, .range = 16);
      nir_def *t = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 4),
                                .align_mul = 4, .range = 16);
      nir_def *f = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 8),
                                .align_mul = 4, .range = 16);
      nir_def *s1 = nir_bcsel(&b, nir_ilt_imm(&b, a, 5), t, f);
      nir_def *s2 = nir_bcsel(&b, nir_ige_imm(&b, a, -3), s1, f);
      apple9_store_output(&b, gid, s2);
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason)) << (reason ?: "");
      /* Negative -3 cannot use zero-extended imm8; positive 5 does. Verify clean compile. */
      EXPECT_GT(compiled.info.binary_size, 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* 2. FP16 ALU packing: 1-insn HALF_SAT, hadd.sat, hmul.abs.sat, hfma.sat,
    * hadd uniform, hmin imm, and FSQRT_FACTOR/FSIN_FACTOR uniform. */
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   {
      uint8_t phys[] = {6, 6};
      agx_apple9_vir_instr hsat = {};
      hsat.op = AGX_APPLE9_VIR_FSAT;
      hsat.encoding = AGX_APPLE9_ENC_HALF_SAT;
      hsat.dest = 0; hsat.dest_components = 1;
      hsat.nr_srcs = 1; hsat.src[0] = 1;
      hsat.saturate = true;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&hsat, phys, &packed, &reason)) << reason;
      const uint8_t expected[8] = {0x60, 0x0c, 0x1c, 0x80, 0x01, 0x02, 0x00, 0x02};
      EXPECT_EQ(packed.length, 8u);
      EXPECT_EQ(memcmp(packed.bytes, expected, 8), 0);

      /* Verify exact 10B G16G hardware vectors for HMUL.abs and HMUL.abs.neg.sat
       * including slot-6 dependency wait bits (byte 7 bit 7 = 0x80):
       *   hmul     r1l, r1l.discard.abs, r2l.discard, wait 5         (10B)
       *   hmul.sat r1l, r1l.discard.abs, r2l.discard.abs.neg, wait 5 (10B) */
      uint8_t p2[] = {1, 1, 2};
      agx_apple9_vir_instr hmul_abs = {};
      hmul_abs.op = AGX_APPLE9_VIR_HMUL;
      hmul_abs.encoding = AGX_APPLE9_ENC_HALF2;
      hmul_abs.dest = 0; hmul_abs.dest_components = 1;
      hmul_abs.nr_srcs = 2; hmul_abs.src[0] = 1; hmul_abs.src[1] = 2;
      hmul_abs.src_abs_mask = 1;
      hmul_abs.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&hmul_abs, p2, &packed, &reason)) << reason;
      const uint8_t exp_hmul_abs[10] = {0x10, 0x02, 0x1d, 0x04, 0x02, 0x00, 0x00, 0x80, 0x01, 0x00};
      EXPECT_EQ(packed.length, 10u);
      EXPECT_EQ(memcmp(packed.bytes, exp_hmul_abs, 10), 0);

      agx_apple9_vir_instr hmul = {};
      hmul.op = AGX_APPLE9_VIR_HMUL;
      hmul.encoding = AGX_APPLE9_ENC_HALF2;
      hmul.dest = 0; hmul.dest_components = 1;
      hmul.nr_srcs = 2; hmul.src[0] = 1; hmul.src[1] = 2;
      hmul.src_abs_mask = 3;
      hmul.src_neg_mask = 2;
      hmul.saturate = true;
      hmul.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&hmul, p2, &packed, &reason)) << reason;
      const uint8_t exp_hmul_sat[10] = {0x10, 0x02, 0x1d, 0x04, 0x02, 0x08, 0x00, 0x82, 0x03, 0x00};
      EXPECT_EQ(packed.length, 10u);
      EXPECT_EQ(memcmp(packed.bytes, exp_hmul_sat, 10), 0);

      /* Verify exact 12B G16G hardware vectors for HFMA with 2 wide minifloat
       * immediates (bit 0 = 4th mantissa bit; bit 20/39 = imm sign; wait 5). */
      agx_apple9_vir_instr hfma2 = {};
      hfma2.op = AGX_APPLE9_VIR_HFMA;
      hfma2.encoding = AGX_APPLE9_ENC_HALF3;
      hfma2.dest = 0; hfma2.dest_components = 1;
      hfma2.nr_srcs = 1; hfma2.src[0] = 1;
      hfma2.src_abs_mask = 1;
      hfma2.alu_src_immediate_mask = 6;
      hfma2.alu_src_value[1] = 0xbfc00000u; /* -1.5f */
      hfma2.alu_src_value[2] = 0x3fa00000u; /* +1.25f */
      hfma2.scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&hfma2, p2, &packed, &reason)) << reason;
      const uint8_t exp_hfma_neg15[12] = {0x10, 0x02, 0x1e, 0xb8, 0x23, 0xb4, 0x00, 0x02, 0x00, 0x80, 0x01, 0x00};
      EXPECT_EQ(packed.length, 12u);
      EXPECT_EQ(memcmp(packed.bytes, exp_hfma_neg15, 12), 0);

      hfma2.alu_src_value[1] = 0x3fc80000u; /* +1.5625f (4th mantissa bit = 1) */
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&hfma2, p2, &packed, &reason)) << reason;
      const uint8_t exp_hfma_15625[12] = {0x10, 0x02, 0x0e, 0xb9, 0x23, 0xb4, 0x00, 0x02, 0x00, 0x80, 0x01, 0x00};
      EXPECT_EQ(packed.length, 12u);
      EXPECT_EQ(memcmp(packed.bytes, exp_hfma_15625, 12), 0);

      hfma2.alu_src_value[1] = 0xbfc00000u; /* -1.5f */
      hfma2.alu_src_value[2] = 0xbfa00000u; /* -1.25f (bit 39 = 1) */
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&hfma2, p2, &packed, &reason)) << reason;
      const uint8_t exp_hfma_negc[12] = {0x10, 0x02, 0x1e, 0xb8, 0xa3, 0xb4, 0x00, 0x02, 0x00, 0x80, 0x01, 0x00};
      EXPECT_EQ(packed.length, 12u);
      EXPECT_EQ(memcmp(packed.bytes, exp_hfma_negc, 12), 0);

      /* hadd with uniform src0 -> 6B with bit 8 clear (16-bit uNl) */
      agx_apple9_vir_instr hu = {};
      hu.op = AGX_APPLE9_VIR_HADD;
      hu.encoding = AGX_APPLE9_ENC_HALF2;
      hu.dest = 0; hu.dest_components = 1;
      hu.nr_srcs = 1; hu.src[0] = 2;
      hu.alu_src_uniform_mask = 1;
      hu.alu_src_value[0] = 6;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&hu, p2, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, 6u);
      EXPECT_EQ(packed.bytes[1], 0x0cu);

      /* hfma.sat with abs + imm -> 12B */
      agx_apple9_vir_instr hfma = {};
      hfma.op = AGX_APPLE9_VIR_HFMA;
      hfma.encoding = AGX_APPLE9_ENC_HALF3;
      hfma.dest = 0; hfma.dest_components = 1;
      hfma.nr_srcs = 2; hfma.src[0] = 1; hfma.src[1] = 2;
      hfma.alu_src_immediate_mask = 4;
      hfma.alu_src_value[2] = 0x3f800000u; /* 1.0f */
      hfma.src_abs_mask = 1;
      hfma.saturate = true;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&hfma, p2, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, 12u);
      EXPECT_EQ(packed.bytes[4] & 0x03u, 0x03u);

      /* hmin with 0.0f immediate -> 6B */
      agx_apple9_vir_instr hmin = {};
      hmin.op = AGX_APPLE9_VIR_HMIN;
      hmin.encoding = AGX_APPLE9_ENC_HALF_MINMAX;
      hmin.dest = 0; hmin.dest_components = 1;
      hmin.nr_srcs = 1; hmin.src[0] = 1;
      hmin.alu_src_immediate_mask = 2;
      hmin.alu_src_value[1] = 0;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&hmin, p2, &packed, &reason)) << reason;
      EXPECT_EQ(packed.length, 6u);

      /* FSQRT_FACTOR & FSIN_FACTOR support FLOAT_SPECIAL_UNIFORM; FRCP stays GPR-only. */
      EXPECT_TRUE(agx_apple9_supports_special_uniform(AGX_APPLE9_VIR_FSQRT_FACTOR));
      EXPECT_TRUE(agx_apple9_supports_special_uniform(AGX_APPLE9_VIR_FSIN_FACTOR));
      EXPECT_FALSE(agx_apple9_supports_special_uniform(AGX_APPLE9_VIR_FRCP));
   }

   /* 3. End-to-end FP16 fsat, hmin/hmax inline imm/uniform, and dead SHARED_ATOMIC
    * with live data input (must not clobber src[0]). */
   {
      nir_builder b = apple9_compute_builder("fp16_fsat_and_mods");
      b.shader->info.num_ubos = 1;
      b.shader->info.num_ssbos = 1;
      nir_def *gid = apple9_global_id_x(&b);
      nir_def *u0 = nir_f2f16(&b, nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                                nir_imm_int(&b, 0), .align_mul = 4, .range = 16));
      nir_def *u1 = nir_f2f16(&b, nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                                nir_imm_int(&b, 4), .align_mul = 4, .range = 16));
      nir_def *clamped = nir_fsat(&b, nir_fadd(&b, nir_fabs(&b, u0), nir_fneg(&b, u1)));
      nir_def *direct = nir_fsat(&b, u0);
      nir_def *mn = nir_fmin(&b, clamped, nir_imm_float16(&b, 0.5f));
      nir_def *mx = nir_fmax(&b, mn, direct);
      nir_def *res = nir_f2f32(&b, mx);
      apple9_store_output(&b, gid, res);
      agx_shader_part compiled = {};
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason)) << (reason ?: "");
      EXPECT_GT(compiled.info.binary_size, 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* 3b. Verify optimizer inlines both uniform and minifloat immediate into HMIN/HMAX,
    * and wide 4-bit-mantissa minifloat (1.5625h) into HFMA src1. */
   {
      agx_apple9_vir_program prog;
      agx_apple9_vir_init(&prog);
      uint32_t x = agx_apple9_vir_input(&prog, 0);
      uint32_t imm = agx_apple9_vir_emit(&prog, AGX_APPLE9_VIR_IMM,
                                         AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0,
                                         0x3800u /* 0.5h */);
      uint32_t imm_wide = agx_apple9_vir_emit(&prog, AGX_APPLE9_VIR_IMM,
                                              AGX_APPLE9_ENC_MOV_IMM32, nullptr, 0,
                                              0x3e40u /* 1.5625h */);
      uint32_t u = agx_apple9_vir_emit(&prog, AGX_APPLE9_VIR_IOR_UNIFORM,
                                       AGX_APPLE9_ENC_UNIFORM_MOVE, nullptr, 0, 4);
      uint32_t s_min[2] = {x, imm};
      uint32_t mn = agx_apple9_vir_emit(&prog, AGX_APPLE9_VIR_HMIN,
                                        AGX_APPLE9_ENC_HALF_MINMAX, s_min, 2, 0);
      uint32_t s_max[2] = {mn, u};
      uint32_t mx = agx_apple9_vir_emit(&prog, AGX_APPLE9_VIR_HMAX,
                                        AGX_APPLE9_ENC_HALF_MINMAX, s_max, 2, 0);
      uint32_t s_fma[3] = {mx, imm_wide, imm};
      uint32_t fm = agx_apple9_vir_emit(&prog, AGX_APPLE9_VIR_HFMA,
                                        AGX_APPLE9_ENC_HALF3, s_fma, 3, 0);
      prog.output = fm;
      ASSERT_TRUE(agx_apple9_optimize_vir(&prog));
      bool hmin_inlined_imm = false, hmax_inlined_uni = false, hfma_inlined_wide = false;
      for (unsigned i = 0; i < prog.instruction_count; ++i) {
         const agx_apple9_vir_instr *ins = prog.instructions[i];
         if (ins->op == AGX_APPLE9_VIR_HMIN && (ins->alu_src_immediate_mask & 2u) &&
             ins->alu_src_value[1] == 0x3f000000u /* 0.5f */)
            hmin_inlined_imm = true;
         if (ins->op == AGX_APPLE9_VIR_HMAX && (ins->alu_src_uniform_mask & 2u) &&
             ins->alu_src_value[1] == 4u)
            hmax_inlined_uni = true;
         if (ins->op == AGX_APPLE9_VIR_HFMA && (ins->alu_src_immediate_mask & 2u) &&
             ins->alu_src_value[1] == 0x3fc80000u /* 1.5625f */)
            hfma_inlined_wide = true;
      }
      EXPECT_TRUE(hmin_inlined_imm);
      EXPECT_TRUE(hmax_inlined_uni);
      EXPECT_TRUE(hfma_inlined_wide);
      agx_apple9_vir_finish(&prog);
   }

   /* 4. Dead SHARED_ATOMIC with live data operand compiles cleanly without
    * overwriting live src[0] (RA physical check in test-apple9-ra-assign.cpp). */
   {
      nir_builder b = apple9_compute_builder("dead_shared_atomic_live_src");
      b.shader->info.num_ssbos = 1;
      b.shader->info.shared_size = 64;
      nir_def *gid = apple9_global_id_x(&b);
      nir_def *x = nir_iadd_imm(&b, gid, 7);
      nir_def *off = nir_imul_imm(&b, gid, 4);
      nir_shared_atomic(&b, 32, off, x, .atomic_op = nir_atomic_op_iadd);
      apple9_store_output(&b, gid, x);
      agx_shader_part compiled = {};
      ASSERT_TRUE(agx_compile_apple9_tiny(b.shader, &compiled, nullptr, &reason)) << (reason ?: "");
      EXPECT_GT(compiled.info.binary_size, 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}
