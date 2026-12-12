/* SPDX-License-Identifier: MIT
 * Verify Apple9 cooperative matrix lowering optimizations:
 *  1. Packed u32 storage for 16-bit (f16/bf16) cooperative matrices eliminates
 *     pack/unpack bit-twiddling across loop phis around cmat_muladd_agx.
 *  2. 4B-aligned row_major f16/bf16 cmat_load and cmat_store emit a single
 *     32-bit shared load/store; 2B-aligned odd-stride accesses are safely
 *     split by memory legalization into two 16-bit accesses.
 *  3. lane -> (row, col0) coordinate math is hoisted out of loops to function
 *     entry.
 *  4. Packed cmat_construct, cmat_extract, cmat_insert, cmat_convert,
 *     cmat_unary_op, cmat_binary_op, and cmat_bitcast lower and compile cleanly.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "../hk_entrypoints.h"
#include "../hk_shader_priv.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "gravity/compiler/agx_compile.h"
#include "gravity/compiler/agx_compile_apple9.h"

#define CHECK(c)                                                               \
   do {                                                                        \
      if (!(c)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #c);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static void
test_shared_var_info(const struct glsl_type *type, unsigned *size,
                     unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));
   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length;
   *align = length == 3 ? comp_size : MIN2(comp_size * length, 16u);
}

static unsigned
count_intrinsics(nir_shader *nir, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

static unsigned
count_intrinsics_in_loops(nir_shader *nir, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         bool in_loop = false;
         for (nir_cf_node *cf = block->cf_node.parent; cf; cf = cf->parent) {
            if (cf->type == nir_cf_node_loop) {
               in_loop = true;
               break;
            }
         }
         if (!in_loop)
            continue;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

static unsigned
count_alu_op(nir_shader *nir, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static void
lower_and_compile_compute_with_staging(nir_shader *nir, bool stage_wg_ab,
                          unsigned *out_load_shared_32,
                          unsigned *out_load_shared_16,
                          unsigned *out_store_shared_32,
                          unsigned *out_store_shared_16,
                          unsigned *out_gprs)
{
   nir->info.api_subgroup_size = 32;
   nir->info.min_subgroup_size = 32;
   nir->info.max_subgroup_size = 32;

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   bool lowered_cmat = false;
   NIR_PASS(lowered_cmat, nir, hk_nir_lower_cooperative_matrix_with_staging,
            stage_wg_ab);
   nir_validate_shader(nir, "after hk_nir_lower_cooperative_matrix");
   if (lowered_cmat || nir->info.cs.has_cooperative_matrix) {
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_lower_returns);
      NIR_PASS(_, nir, nir_inline_functions);
      nir_remove_non_entrypoints(nir);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_opt_copy_prop_vars);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, agx_apple9_lower_indirect_temps);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            test_shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);
   agx_preprocess_nir(nir);

   /* No unlowered cmat calls or helper function calls may survive. */
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            CHECK(instr->type != nir_instr_type_cmat_call);
            CHECK(instr->type != nir_instr_type_call);
         }
      }
   }

   struct agx_shader_part part = {0};
   struct agx_apple9_compute_profile profile = {0};
   const char *reason = NULL;
   if (!agx_compile_apple9_tiny(nir, &part, &profile, &reason)) {
      fprintf(stderr, "agx_compile_apple9_tiny failed (%s): %s\n",
              nir->info.name, reason ? reason : "(null)");
      nir_print_shader(nir, stderr);
      abort();
   }

   unsigned ld32 = 0, ld16 = 0, st32 = 0, st16 = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_shared) {
               if (intr->def.bit_size == 32)
                  ld32++;
               else if (intr->def.bit_size == 16)
                  ld16++;
            } else if (intr->intrinsic == nir_intrinsic_store_shared) {
               if (intr->src[0].ssa->bit_size == 32)
                  st32++;
               else if (intr->src[0].ssa->bit_size == 16)
                  st16++;
            }
         }
      }
   }
   if (out_load_shared_32)
      *out_load_shared_32 = ld32;
   if (out_load_shared_16)
      *out_load_shared_16 = ld16;
   if (out_store_shared_32)
      *out_store_shared_32 = st32;
   if (out_store_shared_16)
      *out_store_shared_16 = st16;
   if (out_gprs)
      *out_gprs = part.info.nr_gprs;

   free(part.binary);
}

static void
lower_and_compile_compute(nir_shader *nir, unsigned *ld32, unsigned *ld16,
                          unsigned *st32, unsigned *st16, unsigned *gprs)
{
   lower_and_compile_compute_with_staging(nir, true, ld32, ld16, st32, st16, gprs);
}

static void
sink_shared_u32_to_global(nir_builder *b, nir_variable *sh_var)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   nir_def *gid = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_deref_instr *base =
      nir_build_deref_cast(b, &nir_build_deref_var(b, sh_var)->def,
                           nir_var_mem_shared, glsl_uint_type(), 4);
   nir_deref_instr *elem =
      nir_build_deref_ptr_as_array(b, base, nir_iand_imm(b, gid, 7));
   nir_def *val = nir_load_deref(b, elem);
   nir_store_global(b, val,
                    nir_iadd(b, nir_imm_int64(b, 0x80000),
                             nir_u2u64(b, nir_imul_imm(b, gid, 4))),
                    .write_mask = 1, .align_mul = 4);
}

/* Case 1: Packed f16 cooperative matrix loop with 4B-aligned row_major shared
 * f16vec2 loads/stores must emit zero pack/unpack_32_2x16 around
 * cmat_muladd_agx, hoist load_subgroup_invocation out of the loop, and use
 * single 32-bit load_shared/store_shared. */
static void
test_f16_packed_loop_aligned_row_major(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cmat_f16_aligned");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   const struct glsl_cmat_description desc_a = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_A,
   };
   const struct glsl_cmat_description desc_b = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_B,
   };
   const struct glsl_cmat_description desc_c = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_ACCUMULATOR,
   };
   const struct glsl_type *f16v2 = glsl_vector_type(GLSL_TYPE_FLOAT16, 2);

   nir_variable *sh_a = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(f16v2, 256, 0), "sh_a");
   nir_variable *sh_b = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(f16v2, 256, 0), "sh_b");
   nir_variable *sh_c = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(f16v2, 64, 0), "sh_c");

   nir_variable *mat_a =
      nir_local_variable_create(impl, glsl_cmat_type(&desc_a), "mat_a");
   nir_variable *mat_b =
      nir_local_variable_create(impl, glsl_cmat_type(&desc_b), "mat_b");
   nir_variable *mat_c =
      nir_local_variable_create(impl, glsl_cmat_type(&desc_c), "mat_c");
   nir_variable *k_var = nir_local_variable_create(impl, glsl_uint_type(), "k");

   nir_def *k_lim = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                 nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
   nir_cmat_construct(&b, &nir_build_deref_var(&b, mat_c)->def,
                      nir_imm_float16(&b, 0.0f));

   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);
   nir_loop *loop = nir_push_loop(&b);
   loop->control = nir_loop_control_dont_unroll;
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_break_if(&b, nir_uge(&b, k, k_lim));
      nir_deref_instr *pa =
         nir_build_deref_array(&b, nir_build_deref_var(&b, sh_a),
                               nir_imul_imm(&b, k, 4));
      nir_deref_instr *pb =
         nir_build_deref_array(&b, nir_build_deref_var(&b, sh_b),
                               nir_imul_imm(&b, k, 4));
      nir_cmat_load(&b, &nir_build_deref_var(&b, mat_a)->def, &pa->def,
                    nir_imm_int(&b, 16),
                    .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_load(&b, &nir_build_deref_var(&b, mat_b)->def, &pb->def,
                    nir_imm_int(&b, 16),
                    .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_muladd(&b, &nir_build_deref_var(&b, mat_c)->def,
                      &nir_build_deref_var(&b, mat_a)->def,
                      &nir_build_deref_var(&b, mat_b)->def,
                      &nir_build_deref_var(&b, mat_c)->def);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_deref_instr *pc =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sh_c), 0);
   nir_cmat_store(&b, &pc->def, &nir_build_deref_var(&b, mat_c)->def,
                  nir_imm_int(&b, 4),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   sink_shared_u32_to_global(&b, sh_c);

   unsigned ld32 = 0, ld16 = 0, st32 = 0, st16 = 0;
   lower_and_compile_compute(b.shader, &ld32, &ld16, &st32, &st16, NULL);

   /* Zero pack/unpack around cmat_muladd_agx, hoisted lane coordinates,
    * and single 32-bit shared loads & store (+1 sink readback). */
   CHECK(count_intrinsics(b.shader, nir_intrinsic_cmat_muladd_agx) == 1);
   CHECK(count_alu_op(b.shader, nir_op_pack_32_2x16) == 0);
   CHECK(count_alu_op(b.shader, nir_op_pack_32_2x16_split) == 0);
   CHECK(count_alu_op(b.shader, nir_op_unpack_32_2x16) == 0);
   CHECK(count_alu_op(b.shader, nir_op_unpack_32_2x16_split_x) == 0);
   CHECK(count_alu_op(b.shader, nir_op_unpack_32_2x16_split_y) == 0);
   CHECK(count_intrinsics_in_loops(b.shader, nir_intrinsic_load_subgroup_invocation) == 0);
   CHECK(ld32 == 3 && ld16 == 0);
   CHECK(st32 == 1 && st16 == 0);

   ralloc_free(b.shader);
}

/* Case 2: Unaligned 2B-stride row_major f16 cmat_load / cmat_store (odd stride
 * 9 in shared float16_t[]) must be safely split into two 16-bit shared ops by
 * memory legalization and compile cleanly. */
static void
test_f16_unaligned_odd_stride_row_major(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cmat_f16_unaligned");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   const struct glsl_cmat_description desc = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_ACCUMULATOR,
   };
   const struct glsl_type *f16 = glsl_float16_t_type();

   nir_variable *sh_in = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(f16, 128, 0), "sh_in");
   nir_variable *sh_out = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(f16, 128, 0), "sh_out");
   nir_variable *mat =
      nir_local_variable_create(impl, glsl_cmat_type(&desc), "mat");

   nir_deref_instr *pin =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sh_in), 1);
   nir_deref_instr *pout =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sh_out), 1);
   nir_cmat_load(&b, &nir_build_deref_var(&b, mat)->def, &pin->def,
                 nir_imm_int(&b, 9),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_store(&b, &pout->def, &nir_build_deref_var(&b, mat)->def,
                  nir_imm_int(&b, 9),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   sink_shared_u32_to_global(&b, sh_out);

   unsigned ld32 = 0, ld16 = 0, st32 = 0, st16 = 0;
   lower_and_compile_compute(b.shader, &ld32, &ld16, &st32, &st16, NULL);
   /* Odd-stride 2B-aligned cmat load/store split to 2x 16-bit (+1 u32 sink). */
   CHECK(ld32 == 1 && ld16 == 2);
   CHECK(st32 == 0 && st16 == 2);

   ralloc_free(b.shader);
}

/* Case 3: Packed f16/bf16 cmat_extract, cmat_insert, cmat_convert, unary/binary
 * ops, and bf16 MMA compile cleanly end-to-end. */
static void
test_packed_bf16_and_element_ops(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cmat_bf16_ops");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   const struct glsl_cmat_description desc_a = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_BFLOAT16,
      .use = GLSL_CMAT_USE_A,
   };
   const struct glsl_cmat_description desc_b = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_BFLOAT16,
      .use = GLSL_CMAT_USE_B,
   };
   const struct glsl_cmat_description desc_c = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_BFLOAT16,
      .use = GLSL_CMAT_USE_ACCUMULATOR,
   };
   const struct glsl_cmat_description desc_f32 = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_FLOAT,
      .use = GLSL_CMAT_USE_ACCUMULATOR,
   };
   const struct glsl_type *bf16v2 = glsl_vector_type(GLSL_TYPE_BFLOAT16, 2);

   nir_variable *sh = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(bf16v2, 64, 0), "sh");
   nir_variable *sh_out = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(glsl_vec2_type(), 64, 0),
      "sh_out");

   nir_variable *ma =
      nir_local_variable_create(impl, glsl_cmat_type(&desc_a), "ma");
   nir_variable *mb =
      nir_local_variable_create(impl, glsl_cmat_type(&desc_b), "mb");
   nir_variable *mc =
      nir_local_variable_create(impl, glsl_cmat_type(&desc_c), "mc");
   nir_variable *mf =
      nir_local_variable_create(impl, glsl_cmat_type(&desc_f32), "mf");

   nir_deref_instr *psh =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sh), 0);
   nir_cmat_load(&b, &nir_build_deref_var(&b, ma)->def, &psh->def,
                 nir_imm_int(&b, 4),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &nir_build_deref_var(&b, mb)->def, &psh->def,
                 nir_imm_int(&b, 4),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   nir_cmat_construct(&b, &nir_build_deref_var(&b, mc)->def,
                      nir_imm_intN_t(&b, 0, 16));
   nir_cmat_muladd(&b, &nir_build_deref_var(&b, mc)->def,
                   &nir_build_deref_var(&b, ma)->def,
                   &nir_build_deref_var(&b, mb)->def,
                   &nir_build_deref_var(&b, mc)->def);
   nir_cmat_unary_op(&b, &nir_build_deref_var(&b, mc)->def,
                     &nir_build_deref_var(&b, mc)->def,
                     .alu_op = nir_op_fneg);
   nir_def *el0 = nir_cmat_extract(&b, 16, &nir_build_deref_var(&b, mc)->def,
                                   nir_imm_int(&b, 0));
   nir_cmat_insert(&b, &nir_build_deref_var(&b, mc)->def, el0,
                   &nir_build_deref_var(&b, mc)->def, nir_imm_int(&b, 1));
   nir_cmat_convert(&b, &nir_build_deref_var(&b, mf)->def,
                    &nir_build_deref_var(&b, mc)->def);
   nir_deref_instr *pout =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sh_out), 0);
   nir_cmat_store(&b, &pout->def, &nir_build_deref_var(&b, mf)->def,
                  nir_imm_int(&b, 4),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   sink_shared_u32_to_global(&b, sh_out);

   unsigned ld32 = 0, ld16 = 0;
   lower_and_compile_compute(b.shader, &ld32, &ld16, NULL, NULL, NULL);
   /* row_major bf16 load is 1x 32-bit (+1 u32 sink); col_major is 2x 16-bit. */
   CHECK(ld32 == 2 && ld16 == 2);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_cmat_muladd_agx) == 1);

   ralloc_free(b.shader);
}

/* Case 4: Reusing a column-major f16 B tile across 4 row-major A tiles and 4
 * cmat_muladd ops must deduplicate the 4x redundant B shared loads (8 -> 2)
 * without reordering cmat_muladd_agx. */
static void
test_col_major_b_shared_reload_dedup(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cmat_b_dedup");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   const struct glsl_cmat_description desc_a = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_A,
   };
   const struct glsl_cmat_description desc_b = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_B,
   };
   const struct glsl_cmat_description desc_c = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_ACCUMULATOR,
   };
   const struct glsl_type *f16v2 = glsl_vector_type(GLSL_TYPE_FLOAT16, 2);

   nir_variable *sh_a = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(f16v2, 256, 0), "sh_a");
   nir_variable *sh_b = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(f16v2, 64, 0), "sh_b");
   nir_variable *sh_c = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(f16v2, 256, 0), "sh_c");

   nir_variable *ma =
      nir_local_variable_create(impl, glsl_cmat_type(&desc_a), "ma");
   nir_variable *mb =
      nir_local_variable_create(impl, glsl_cmat_type(&desc_b), "mb");
   nir_variable *mc[4];
   for (unsigned m = 0; m < 4; ++m) {
      mc[m] = nir_local_variable_create(impl, glsl_cmat_type(&desc_c), "mc");
      nir_cmat_construct(&b, &nir_build_deref_var(&b, mc[m])->def,
                         nir_imm_float16(&b, 0.0f));
   }

   for (unsigned m = 0; m < 4; ++m) {
      nir_deref_instr *pa =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sh_a), m * 32);
      nir_deref_instr *pb =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sh_b), 0);
      nir_cmat_load(&b, &nir_build_deref_var(&b, ma)->def, &pa->def,
                    nir_imm_int(&b, 4),
                    .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_load(&b, &nir_build_deref_var(&b, mb)->def, &pb->def,
                    nir_imm_int(&b, 4),
                    .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
      nir_cmat_muladd(&b, &nir_build_deref_var(&b, mc[m])->def,
                      &nir_build_deref_var(&b, ma)->def,
                      &nir_build_deref_var(&b, mb)->def,
                      &nir_build_deref_var(&b, mc[m])->def);
   }

   for (unsigned m = 0; m < 4; ++m) {
      nir_deref_instr *pc =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sh_c), m * 32);
      nir_cmat_store(&b, &pc->def, &nir_build_deref_var(&b, mc[m])->def,
                     nir_imm_int(&b, 4),
                     .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   }
   sink_shared_u32_to_global(&b, sh_c);

   unsigned ld32 = 0, ld16 = 0;
   lower_and_compile_compute(b.shader, &ld32, &ld16, NULL, NULL, NULL);
   /* 4 distinct row_major A loads (32-bit) + 1 sink load = 5;
    * 4 identical col_major B loads (2x16-bit each) deduplicate from 8 -> 2. */
   CHECK(count_intrinsics(b.shader, nir_intrinsic_cmat_muladd_agx) == 4);
   CHECK(ld32 == 5 && ld16 == 2);

   ralloc_free(b.shader);
}

/* Case 5: 16x16x16 cooperative matrix decomposes cleanly into 2x2x2 native
 * 8x8x8 MMAs with packed u32 storage, vectorized row-major A/C IO, and
 * deduplicated column-major B shared loads. */
static void
test_16x16x16_coopmat_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cmat_16x16x16");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   const struct glsl_cmat_description desc_a = {
      .rows = 16, .cols = 16, .element_type = GLSL_TYPE_FLOAT16,
      .scope = SCOPE_SUBGROUP,
      .use = GLSL_CMAT_USE_A,
   };
   const struct glsl_cmat_description desc_b = {
      .rows = 16, .cols = 16, .element_type = GLSL_TYPE_FLOAT16,
      .scope = SCOPE_SUBGROUP,
      .use = GLSL_CMAT_USE_B,
   };
   const struct glsl_cmat_description desc_c = {
      .rows = 16, .cols = 16, .element_type = GLSL_TYPE_FLOAT16,
      .scope = SCOPE_SUBGROUP,
      .use = GLSL_CMAT_USE_ACCUMULATOR,
   };
   const struct glsl_type *f16v2 = glsl_vector_type(GLSL_TYPE_FLOAT16, 2);

   nir_variable *sh_a = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(f16v2, 256, 0), "sh_a");
   nir_variable *sh_b = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(f16v2, 256, 0), "sh_b");
   nir_variable *sh_c = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(f16v2, 256, 0), "sh_c");

   nir_variable *ma =
      nir_local_variable_create(impl, glsl_cmat_type(&desc_a), "ma");
   nir_variable *mb =
      nir_local_variable_create(impl, glsl_cmat_type(&desc_b), "mb");
   nir_variable *mc =
      nir_local_variable_create(impl, glsl_cmat_type(&desc_c), "mc");

   nir_cmat_construct(&b, &nir_build_deref_var(&b, mc)->def,
                      nir_imm_float16(&b, 0.0f));
   nir_deref_instr *pa =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sh_a), 0);
   nir_deref_instr *pb =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sh_b), 0);
   nir_deref_instr *pc =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sh_c), 0);

   nir_cmat_load(&b, &nir_build_deref_var(&b, ma)->def, &pa->def,
                 nir_imm_int(&b, 8),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &nir_build_deref_var(&b, mb)->def, &pb->def,
                 nir_imm_int(&b, 8),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   nir_cmat_muladd(&b, &nir_build_deref_var(&b, mc)->def,
                   &nir_build_deref_var(&b, ma)->def,
                   &nir_build_deref_var(&b, mb)->def,
                   &nir_build_deref_var(&b, mc)->def);
   nir_cmat_store(&b, &pc->def, &nir_build_deref_var(&b, mc)->def,
                  nir_imm_int(&b, 8),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   sink_shared_u32_to_global(&b, sh_c);

   /* A partial subgroup must not disable subgroup-scope splitting. */
   nir_shader *partial = nir_shader_clone(NULL, b.shader);
   partial->info.workgroup_size[0] = 33;
   partial->info.min_subgroup_size = 32;
   CHECK(nir_cooperative_matrix_subgroup_count(partial) == 2);
   CHECK(hk_nir_lower_cooperative_matrix(partial));
   CHECK(count_intrinsics(partial, nir_intrinsic_cmat_muladd_agx) == 8);
   ralloc_free(partial);

   unsigned ld32 = 0, ld16 = 0, st32 = 0, st16 = 0;
   lower_and_compile_compute(b.shader, &ld32, &ld16, &st32, &st16, NULL);
   /* 2x2x2 = 8 native 8x8x8 MMAs; 4 row_major A loads (+1 sink = 5);
    * 4 col_major B 8x8 sub-tiles (2x16-bit each = 8, not 16); 4 row_major C stores. */
   CHECK(count_intrinsics(b.shader, nir_intrinsic_cmat_muladd_agx) == 8);
   CHECK(ld32 == 5 && ld16 == 8);
   CHECK(st32 == 4 && st16 == 0);
   CHECK(b.shader->scratch_size == 0);

   ralloc_free(b.shader);
}

/* Case 6: Physical device cooperative matrix enumeration advertises all 14
 * supported entries with the seven 16x16x16 shapes preceding the seven 8x8x8
 * shapes and identical component-type order within each group. */
static void
test_coopmat_properties_order(void)
{
   uint32_t count = 0;
   CHECK(hk_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(
            VK_NULL_HANDLE, &count, NULL) == VK_SUCCESS);
   CHECK(count == 14);

   VkCooperativeMatrixPropertiesKHR props[14] = {0};
   for (unsigned i = 0; i < 14; ++i)
      props[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
   CHECK(hk_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(
            VK_NULL_HANDLE, &count, props) == VK_SUCCESS);
   CHECK(count == 14);

   for (unsigned i = 0; i < 7; ++i) {
      CHECK(props[i].MSize == 16 && props[i].NSize == 16 && props[i].KSize == 16);
      CHECK(props[i].scope == VK_SCOPE_SUBGROUP_KHR);
      CHECK(props[i + 7].MSize == 8 && props[i + 7].NSize == 8 &&
            props[i + 7].KSize == 8);
      CHECK(props[i + 7].scope == VK_SCOPE_SUBGROUP_KHR);
      CHECK(props[i].AType == props[i + 7].AType);
      CHECK(props[i].BType == props[i + 7].BType);
      CHECK(props[i].CType == props[i + 7].CType);
      CHECK(props[i].ResultType == props[i + 7].ResultType);
      CHECK(props[i].saturatingAccumulation == props[i + 7].saturatingAccumulation);
   }
}

/* Helper: create a 2-input scalar combine function `out = max(a, b)` for
 * cooperative matrix reductions. */
static nir_function *
create_reduce_max_fn(nir_shader *shader, const struct glsl_type *scalar_type,
                     const char *name)
{
   unsigned bit_size = glsl_get_bit_size(scalar_type);
   nir_function *fn = nir_function_create(shader, name);
   fn->cmat_call = true;
   fn->num_params = 3;
   fn->params = ralloc_array(shader, nir_parameter, 3);
   fn->params[0] = (nir_parameter){
      .num_components = 1, .bit_size = 32, .type = scalar_type,
   };
   fn->params[1] = (nir_parameter){
      .num_components = 1, .bit_size = bit_size, .type = scalar_type,
   };
   fn->params[2] = (nir_parameter){
      .num_components = 1, .bit_size = bit_size, .type = scalar_type,
   };

   nir_function_impl *impl = nir_function_impl_create(fn);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *out_ptr = nir_load_param(&b, 0);
   nir_def *x = nir_load_param(&b, 1);
   nir_def *y = nir_load_param(&b, 2);
   nir_deref_instr *out_deref =
      nir_build_deref_cast(&b, out_ptr, nir_var_function_temp, scalar_type, 0);
   nir_store_deref(&b, out_deref, nir_fmax(&b, x, y), 1);
   return fn;
}

/* Helper: create a per-element callback `out = max(elem0, elem1) + float(row+col)`
 * taking an extra cooperative matrix element parameter (mirroring FlashAttention). */
static nir_function *
create_per_elem_max_fn(nir_shader *shader, const struct glsl_type *scalar_type,
                       const char *name)
{
   unsigned bit_size = glsl_get_bit_size(scalar_type);
   nir_function *fn = nir_function_create(shader, name);
   fn->cmat_call = true;
   fn->num_params = 5;
   fn->params = ralloc_array(shader, nir_parameter, 5);
   fn->params[0] = (nir_parameter){
      .num_components = 1, .bit_size = 32, .type = scalar_type,
   };
   fn->params[1] = (nir_parameter){
      .num_components = 1, .bit_size = 32, .type = glsl_uint_type(),
   };
   fn->params[2] = (nir_parameter){
      .num_components = 1, .bit_size = 32, .type = glsl_uint_type(),
   };
   fn->params[3] = (nir_parameter){
      .num_components = 1, .bit_size = bit_size, .type = scalar_type,
   };
   fn->params[4] = (nir_parameter){
      .num_components = 1, .bit_size = bit_size, .type = scalar_type,
   };

   nir_function_impl *impl = nir_function_impl_create(fn);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *out_ptr = nir_load_param(&b, 0);
   nir_def *row = nir_load_param(&b, 1);
   nir_def *col = nir_load_param(&b, 2);
   nir_def *e0 = nir_load_param(&b, 3);
   nir_def *e1 = nir_load_param(&b, 4);
   nir_def *coord_f = nir_u2f32(&b, nir_iadd(&b, row, col));
   if (bit_size == 16)
      coord_f = nir_f2f16(&b, coord_f);
   nir_def *res = nir_fadd(&b, nir_fmax(&b, e0, e1), coord_f);
   nir_deref_instr *out_deref =
      nir_build_deref_cast(&b, out_ptr, nir_var_function_temp, scalar_type, 0);
   nir_store_deref(&b, out_deref, res, 1);
   return fn;
}

/* Helper: create a 2D block-decode callback `(out, buf_ptr, blk0, blk1, in0, in1)`
 * reading a 16-bit block element from PhysicalStorageBuffer (`nir_var_mem_global`). */
static nir_function *
create_decode_f16_fn(nir_shader *shader, const char *name)
{
   const struct glsl_type *f16 = glsl_float16_t_type();
   const struct glsl_type *blk_type = glsl_array_type(f16, 4, 2);
   nir_function *fn = nir_function_create(shader, name);
   fn->cmat_call = true;
   fn->num_params = 6;
   fn->params = ralloc_array(shader, nir_parameter, 6);
   fn->params[0] = (nir_parameter){ .num_components = 1, .bit_size = 32, .type = f16 };
   fn->params[1] = (nir_parameter){ .num_components = 1, .bit_size = 64, .type = glsl_uint64_t_type() };
   fn->params[2] = (nir_parameter){ .num_components = 1, .bit_size = 32, .type = glsl_uint_type() };
   fn->params[3] = (nir_parameter){ .num_components = 1, .bit_size = 32, .type = glsl_uint_type() };
   fn->params[4] = (nir_parameter){ .num_components = 1, .bit_size = 32, .type = glsl_uint_type() };
   fn->params[5] = (nir_parameter){ .num_components = 1, .bit_size = 32, .type = glsl_uint_type() };

   nir_function_impl *impl = nir_function_impl_create(fn);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *out_ptr = nir_load_param(&b, 0);
   nir_def *blk_ptr = nir_load_param(&b, 1);
   nir_def *in_col = nir_load_param(&b, 5);
   nir_deref_instr *blk_deref =
      nir_build_deref_cast(&b, blk_ptr, nir_var_mem_global, blk_type, 8);
   nir_deref_instr *elem_deref =
      nir_build_deref_array(&b, blk_deref, nir_u2u64(&b, in_col));
   nir_def *val = nir_load_deref(&b, elem_deref);
   nir_deref_instr *out_deref =
      nir_build_deref_cast(&b, out_ptr, nir_var_function_temp, f16, 0);
   nir_store_deref(&b, out_deref, val, 1);
   return fn;
}

/* Helper: build a 2D tensor layout local struct matching NIR_TENSOR_LAYOUT_*. */
static nir_deref_instr *
build_tensor_layout_2d(nir_builder *b, nir_function_impl *impl,
                       uint32_t dim0, uint32_t dim1,
                       uint32_t span0, uint32_t span1,
                       uint32_t stride0, uint32_t stride1,
                       uint32_t blk0, uint32_t blk1,
                       uint32_t clamp_val)
{
   struct glsl_struct_field fields[6] = {
      [NIR_TENSOR_LAYOUT_BLOCKSIZE] = { .type = glsl_uvec_type(2), .name = "blocksize" },
      [NIR_TENSOR_LAYOUT_LAYOUT_DIM] = { .type = glsl_uvec_type(2), .name = "layout_dim" },
      [NIR_TENSOR_LAYOUT_STRIDE] = { .type = glsl_uvec_type(2), .name = "stride" },
      [NIR_TENSOR_LAYOUT_OFFSET] = { .type = glsl_uvec_type(2), .name = "offset" },
      [NIR_TENSOR_LAYOUT_SPAN] = { .type = glsl_uvec_type(2), .name = "span" },
      [NIR_TENSOR_LAYOUT_CLAMP_VALUE] = { .type = glsl_uint_type(), .name = "clamp_value" },
   };
   const struct glsl_type *layout_type =
      glsl_struct_type(fields, ARRAY_SIZE(fields), "tensor_layout_2d", false);
   nir_variable *var = nir_local_variable_create(impl, layout_type, "tlayout");
   nir_deref_instr *deref = nir_build_deref_var(b, var);

   nir_store_deref(b, nir_build_deref_struct(b, deref, NIR_TENSOR_LAYOUT_LAYOUT_DIM),
                   nir_imm_ivec2(b, dim0, dim1), 0x3);
   nir_store_deref(b, nir_build_deref_struct(b, deref, NIR_TENSOR_LAYOUT_SPAN),
                   nir_imm_ivec2(b, span0, span1), 0x3);
   nir_store_deref(b, nir_build_deref_struct(b, deref, NIR_TENSOR_LAYOUT_STRIDE),
                   nir_imm_ivec2(b, stride0, stride1), 0x3);
   nir_store_deref(b, nir_build_deref_struct(b, deref, NIR_TENSOR_LAYOUT_OFFSET),
                   nir_imm_ivec2(b, 0, 0), 0x3);
   nir_store_deref(b, nir_build_deref_struct(b, deref, NIR_TENSOR_LAYOUT_BLOCKSIZE),
                   nir_imm_ivec2(b, blk0, blk1), 0x3);
   nir_store_deref(b, nir_build_deref_struct(b, deref, NIR_TENSOR_LAYOUT_CLAMP_VALUE),
                   nir_imm_int(b, clamp_val), 0x1);
   return deref;
}

static nir_deref_instr *
test_global_ptr_deref(nir_builder *b, unsigned ubo_off,
                      const struct glsl_type *type, unsigned stride)
{
   nir_def *addr = nir_load_ubo(b, 1, 64, nir_imm_int(b, 0),
                                nir_imm_int(b, ubo_off),
                                .align_mul = 8, .range = 64);
   return nir_build_deref_cast(b, addr, nir_var_mem_global, type, stride);
}

static unsigned
count_if_nodes(nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);
         if (next && next->type == nir_cf_node_if)
            n++;
      }
   }
   return n;
}

/* Case 7: Subgroup 8x8 in-register cmat_transpose (zero shared memory) plus
 * workgroup-scope cmat_get_coordinate (Bug 2 guard: outer row multiplied by
 * box.inner_rows, not box.inner_cols) and workgroup cmat_transpose. */
static void
test_cm2_get_coordinate_and_transpose(void)
{
   /* 7a: Subgroup 8x8 f16 in-register transpose + get_coordinate -> 0 shared mem. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cm2_sg_tr_coord");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.cs.has_cooperative_matrix = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

      const struct glsl_cmat_description desc = {
         .rows = 8, .cols = 8, .element_type = GLSL_TYPE_FLOAT16,
         .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_SUBGROUP,
      };
      nir_variable *m0 = nir_local_variable_create(impl, glsl_cmat_type(&desc), "m0");
      nir_variable *m1 = nir_local_variable_create(impl, glsl_cmat_type(&desc), "m1");
      nir_deref_instr *gptr =
         test_global_ptr_deref(&b, 0, glsl_float16_t_type(), 2);
      nir_cmat_load(&b, &nir_build_deref_var(&b, m0)->def, &gptr->def,
                    nir_imm_int(&b, 8), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_transpose(&b, &nir_build_deref_var(&b, m1)->def,
                         &nir_build_deref_var(&b, m0)->def);
      nir_def *coord = nir_cmat_get_coordinate(&b, nir_imm_int(&b, 1), .cmat_desc = desc);
      nir_def *el = nir_cmat_extract(&b, 16, &nir_build_deref_var(&b, m1)->def,
                                     nir_imm_int(&b, 0));
      nir_def *out_val = nir_iadd(&b, nir_iadd(&b, nir_channel(&b, coord, 0),
                                               nir_channel(&b, coord, 1)),
                                  nir_u2u32(&b, el));
      nir_def *out_base = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                       nir_imm_int(&b, 8),
                                       .align_mul = 8, .range = 64);
      nir_store_global(&b, out_val,
                       nir_iadd(&b, out_base,
                                nir_u2u64(&b, nir_imul_imm(&b, nir_load_subgroup_invocation(&b), 4))),
                       .write_mask = 1, .align_mul = 4);

      lower_and_compile_compute(b.shader, NULL, NULL, NULL, NULL, NULL);
      CHECK(b.shader->info.shared_size == 0);
      ralloc_free(b.shader);
   }

   /* 7b: Workgroup 64x16 (WG=128 -> tall-narrow 4x1 grid: inner_rows=4, inner_cols=1,
    * outer_rows=2, outer_cols=2). Verify get_coordinate uses inner_rows=4 for
    * row offset (index 4 -> outer_row=1 -> row_add = 1 * 4 * 8 = 32, NOT 8!). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cm2_wg_coord_bug2");
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 32;
      b.shader->info.min_subgroup_size = 32;
      b.shader->info.max_subgroup_size = 32;
      b.shader->info.cs.has_cooperative_matrix = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

      const struct glsl_cmat_description desc = {
         .rows = 64, .cols = 16, .element_type = GLSL_TYPE_FLOAT,
         .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
      };
      const struct glsl_cmat_description desc_t = {
         .rows = 16, .cols = 64, .element_type = GLSL_TYPE_FLOAT,
         .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
      };
      nir_variable *m0 = nir_local_variable_create(impl, glsl_cmat_type(&desc), "m0");
      nir_variable *mt = nir_local_variable_create(impl, glsl_cmat_type(&desc_t), "mt");
      nir_cmat_construct(&b, &nir_build_deref_var(&b, m0)->def, nir_imm_float(&b, 1.0f));
      nir_cmat_transpose(&b, &nir_build_deref_var(&b, mt)->def,
                         &nir_build_deref_var(&b, m0)->def);

      /* Element index 4 -> split_idx = 2 -> outer_row = 1, outer_col = 0.
       * Row offset for outer_row=1 on 4x1 grid must be (1*4 + sg_row)*8 = 32 + 8*sg_row. */
      nir_def *coord = nir_cmat_get_coordinate(&b, nir_imm_int(&b, 4), .cmat_desc = desc);
      nir_def *row = nir_channel(&b, coord, 0);
      nir_def *col = nir_channel(&b, coord, 1);
      nir_def *el = nir_cmat_extract(&b, 32, &nir_build_deref_var(&b, mt)->def,
                                     nir_imm_int(&b, 0));
      nir_def *out_val = nir_iadd(&b, nir_iadd(&b, row, col), el);
      nir_def *out_base = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                       nir_imm_int(&b, 8),
                                       .align_mul = 8, .range = 64);
      nir_store_global(&b, out_val,
                       nir_iadd(&b, out_base,
                                nir_u2u64(&b, nir_imul_imm(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0), 4))),
                       .write_mask = 1, .align_mul = 4);

      /* Check lowered NIR before full compilation to confirm outer_row*4*8 = 32. */
      NIR_PASS(_, b.shader, hk_nir_lower_cooperative_matrix);
      nir_validate_shader(b.shader, "wg_coord_bug2");
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      NIR_PASS(_, b.shader, nir_opt_algebraic);
      NIR_PASS(_, b.shader, nir_opt_constant_folding);

      bool found_row_base_32 = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_iadd)
               continue;
            for (unsigned s = 0; s < 2; s++) {
               if (nir_src_is_const(alu->src[s].src) &&
                   nir_src_as_uint(alu->src[s].src) == 32u)
                  found_row_base_32 = true;
            }
         }
      }
      CHECK(found_row_base_32);

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);
      NIR_PASS(_, b.shader, agx_apple9_lower_indirect_temps);
      NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global);
      NIR_PASS(_, b.shader, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
               test_shared_var_info);
      NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
      agx_preprocess_nir(b.shader);

      struct agx_shader_part part = {0};
      struct agx_apple9_compute_profile profile = {0};
      const char *reason = NULL;
      CHECK(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason));
      CHECK(b.shader->info.shared_size > 0 &&
            b.shader->info.shared_size <= AGX_APPLE9_MAX_SHARED_BYTES);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Case 8: Workgroup per-element callback with an extra cmat parameter (Mold)
 * inlines cleanly and compiles end-to-end. */
static void
test_cm2_per_element_op_and_extra_cmat(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cm2_per_elem");
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   nir_function *cb = create_per_elem_max_fn(b.shader, glsl_float_type(), "MaxCb");

   const struct glsl_cmat_description desc = {
      .rows = 32, .cols = 16, .element_type = GLSL_TYPE_FLOAT,
      .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
   };
   nir_variable *m_cur = nir_local_variable_create(impl, glsl_cmat_type(&desc), "m_cur");
   nir_variable *m_old = nir_local_variable_create(impl, glsl_cmat_type(&desc), "m_old");
   nir_variable *m_dst = nir_local_variable_create(impl, glsl_cmat_type(&desc), "m_dst");

   nir_deref_instr *g_in = test_global_ptr_deref(&b, 0, glsl_float_type(), 4);
   nir_deref_instr *g_out = test_global_ptr_deref(&b, 8, glsl_float_type(), 4);

   nir_cmat_load(&b, &nir_build_deref_var(&b, m_cur)->def, &g_in->def,
                 nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_construct(&b, &nir_build_deref_var(&b, m_old)->def, nir_imm_float(&b, -1.0f));

   nir_cmat_call_instr *call =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_per_element_op, cb);
   call->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, m_dst)->def);
   call->params[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
   call->params[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
   call->params[3] = nir_src_for_ssa(&nir_build_deref_var(&b, m_cur)->def);
   call->params[4] = nir_src_for_ssa(&nir_build_deref_var(&b, m_old)->def);
   nir_builder_instr_insert(&b, &call->instr);

   nir_cmat_store(&b, &g_out->def, &nir_build_deref_var(&b, m_dst)->def,
                  nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   lower_and_compile_compute(b.shader, NULL, NULL, NULL, NULL, NULL);
   CHECK(b.shader->info.shared_size == 0);
   ralloc_free(b.shader);
}

/* Case 9: ROW, COLUMN, ROW|COLUMN, and 2X2 reductions across subgroup (16x16)
 * and workgroup (32x32, WG=256) scopes reuse a single shared scratch array
 * and compile cleanly. */
static void
test_cm2_reduce_row_col_and_2x2(void)
{
   const enum { SG_16, WG_256 } modes[2] = { SG_16, WG_256 };
   for (unsigned m = 0; m < 2; m++) {
      bool is_wg = modes[m] == WG_256;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options,
         is_wg ? "cs_cm2_reduce_wg256" : "cs_cm2_reduce_sg16");
      b.shader->info.workgroup_size[0] = is_wg ? 256 : 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.cs.has_cooperative_matrix = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

      nir_function *max_fn = create_reduce_max_fn(b.shader, glsl_float_type(), "maxFn");

      unsigned dim = is_wg ? 32 : 16;
      const struct glsl_cmat_description desc = {
         .rows = dim, .cols = dim, .element_type = GLSL_TYPE_FLOAT,
         .use = GLSL_CMAT_USE_ACCUMULATOR,
         .scope = is_wg ? SCOPE_WORKGROUP : SCOPE_SUBGROUP,
      };
      const struct glsl_cmat_description desc_half = {
         .rows = dim / 2, .cols = dim / 2, .element_type = GLSL_TYPE_FLOAT,
         .use = GLSL_CMAT_USE_ACCUMULATOR,
         .scope = is_wg ? SCOPE_WORKGROUP : SCOPE_SUBGROUP,
      };

      nir_variable *src = nir_local_variable_create(impl, glsl_cmat_type(&desc), "src");
      nir_variable *r_row = nir_local_variable_create(impl, glsl_cmat_type(&desc), "r_row");
      nir_variable *r_col = nir_local_variable_create(impl, glsl_cmat_type(&desc), "r_col");
      nir_variable *r_all = nir_local_variable_create(impl, glsl_cmat_type(&desc), "r_all");
      nir_variable *r_2x2 = nir_local_variable_create(impl, glsl_cmat_type(&desc_half), "r_2x2");

      nir_deref_instr *g_in = test_global_ptr_deref(&b, 0, glsl_float_type(), 4);
      nir_deref_instr *g_out = test_global_ptr_deref(&b, 8, glsl_float_type(), 4);

      nir_cmat_load(&b, &nir_build_deref_var(&b, src)->def, &g_in->def,
                    nir_imm_int(&b, dim), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      nir_cmat_reduce flags[3] = {
         NIR_CMAT_REDUCE_ROW,
         NIR_CMAT_REDUCE_COLUMN,
         NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN,
      };
      nir_variable *dsts[3] = { r_row, r_col, r_all };
      for (unsigned k = 0; k < 3; k++) {
         nir_cmat_call_instr *rc =
            nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_reduce, max_fn);
         rc->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, dsts[k])->def);
         rc->params[1] = nir_src_for_ssa(&nir_build_deref_var(&b, src)->def);
         rc->const_index[0] = flags[k];
         nir_builder_instr_insert(&b, &rc->instr);
      }

      nir_cmat_call_instr *r2 =
         nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_reduce, max_fn);
      r2->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, r_2x2)->def);
      r2->params[1] = nir_src_for_ssa(&nir_build_deref_var(&b, src)->def);
      r2->const_index[0] = NIR_CMAT_REDUCE_2X2;
      nir_builder_instr_insert(&b, &r2->instr);

      /* Combine results into r_row and store + store r_2x2 so nothing DCEs. */
      nir_cmat_binary_op(&b, &nir_build_deref_var(&b, r_row)->def,
                         &nir_build_deref_var(&b, r_row)->def,
                         &nir_build_deref_var(&b, r_col)->def,
                         .alu_op = nir_op_fadd);
      nir_cmat_binary_op(&b, &nir_build_deref_var(&b, r_row)->def,
                         &nir_build_deref_var(&b, r_row)->def,
                         &nir_build_deref_var(&b, r_all)->def,
                         .alu_op = nir_op_fadd);
      nir_cmat_store(&b, &g_out->def, &nir_build_deref_var(&b, r_row)->def,
                     nir_imm_int(&b, dim), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_deref_instr *g_out2 = test_global_ptr_deref(&b, 16, glsl_float_type(), 4);
      nir_cmat_store(&b, &g_out2->def, &nir_build_deref_var(&b, r_2x2)->def,
                     nir_imm_int(&b, dim / 2), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      lower_and_compile_compute(b.shader, NULL, NULL, NULL, NULL, NULL);
      if (!is_wg) {
         CHECK(b.shader->info.shared_size == 0);
      } else {
         /* Single reused shared scratch buffer across all 4 WG reductions
          * (6144 B max instead of ~20 KiB from 4 separate arrays). */
         CHECK(b.shader->info.shared_size > 0 &&
               b.shader->info.shared_size <= 8192u);
         CHECK(b.shader->info.shared_size <= AGX_APPLE9_MAX_SHARED_BYTES);
      }
      ralloc_free(b.shader);
   }
}

/* Case 10: Bug 1 & Bug 5 guard — multi-K workgroup GEMM across WG=128 (2x2),
 * WG=256 (4x2), WG=512 (4x4), and 2D WG=(128, 2, 1) must emit the exact full
 * K-split count of native 8x8x8 MMAs (never dropping outer_cols - 1 of K). */
static void
test_cm2_wg_muladd_multi_k_and_sizes(void)
{
   struct {
      const char *name;
      unsigned wg_x, wg_y, wg_z;
      unsigned M, N, K;
      unsigned expected_mmas;
   } cases[] = {
      /* WG=128 -> 2x2 grid: 32x32x64 => m=2, n=2, k=8 => 32 MMAs */
      { "cs_cm2_wg128_32x32x64",  128, 1, 1, 32, 32, 64, 32 },
      /* WG=256 -> 4x2 grid: 64x64x64 => m=2, n=4, k=8 => 64 MMAs */
      { "cs_cm2_wg256_64x64x64",  256, 1, 1, 64, 64, 64, 64 },
      /* WG=512 -> 4x4 grid: 64x64x64 => m=2, n=2, k=8 => 32 MMAs */
      { "cs_cm2_wg512_64x64x64",  512, 1, 1, 64, 64, 64, 32 },
      /* 2D WG=(128,2,1)=256 -> 4x2 grid: 64x64x32 => m=2, n=4, k=4 => 32 MMAs */
      { "cs_cm2_wg128x2_64x64x32", 128, 2, 1, 64, 64, 32, 32 },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "%s", cases[i].name);
      b.shader->info.workgroup_size[0] = cases[i].wg_x;
      b.shader->info.workgroup_size[1] = cases[i].wg_y;
      b.shader->info.workgroup_size[2] = cases[i].wg_z;
      b.shader->info.cs.has_cooperative_matrix = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

      const struct glsl_cmat_description da = {
         .rows = cases[i].M, .cols = cases[i].K, .element_type = GLSL_TYPE_FLOAT16,
         .use = GLSL_CMAT_USE_A, .scope = SCOPE_WORKGROUP,
      };
      const struct glsl_cmat_description db = {
         .rows = cases[i].K, .cols = cases[i].N, .element_type = GLSL_TYPE_FLOAT16,
         .use = GLSL_CMAT_USE_B, .scope = SCOPE_WORKGROUP,
      };
      const struct glsl_cmat_description dc = {
         .rows = cases[i].M, .cols = cases[i].N, .element_type = GLSL_TYPE_FLOAT,
         .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
      };

      nir_variable *ma = nir_local_variable_create(impl, glsl_cmat_type(&da), "ma");
      nir_variable *mb = nir_local_variable_create(impl, glsl_cmat_type(&db), "mb");
      nir_variable *mc = nir_local_variable_create(impl, glsl_cmat_type(&dc), "mc");

      nir_deref_instr *ga = test_global_ptr_deref(&b, 0, glsl_float16_t_type(), 2);
      nir_deref_instr *gb = test_global_ptr_deref(&b, 8, glsl_float16_t_type(), 2);
      nir_deref_instr *gc = test_global_ptr_deref(&b, 16, glsl_float_type(), 4);

      nir_cmat_load(&b, &nir_build_deref_var(&b, ma)->def, &ga->def,
                    nir_imm_int(&b, cases[i].K), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_load(&b, &nir_build_deref_var(&b, mb)->def, &gb->def,
                    nir_imm_int(&b, cases[i].N), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_construct(&b, &nir_build_deref_var(&b, mc)->def, nir_imm_float(&b, 0.0f));
      nir_cmat_muladd(&b, &nir_build_deref_var(&b, mc)->def,
                      &nir_build_deref_var(&b, ma)->def,
                      &nir_build_deref_var(&b, mb)->def,
                      &nir_build_deref_var(&b, mc)->def);
      nir_cmat_store(&b, &gc->def, &nir_build_deref_var(&b, mc)->def,
                     nir_imm_int(&b, cases[i].N), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      lower_and_compile_compute(b.shader, NULL, NULL, NULL, NULL, NULL);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_cmat_muladd_agx) ==
            cases[i].expected_mmas);
      CHECK(b.shader->info.shared_size == 0);
      ralloc_free(b.shader);
   }
}

/* Case 11: Bug 3 guard — excess subgroups (16x16 workgroup matrix on WG=256,
 * only 4 of 8 subgroups active) with tensor_load (both contiguous fast path
 * and clamped block-decoded general path) and tensor_store must clamp sgid
 * safely and guard tensor stores with a subgroup-bounds if. */
static void
test_cm2_wg_excess_subgroup_store_guard_and_tensor_io(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cm2_wg_excess_sg_tensor");
   b.shader->info.workgroup_size[0] = 256;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   nir_function *dec_fn = create_decode_f16_fn(b.shader, "decodeF16");

   const struct glsl_cmat_description desc = {
      .rows = 16, .cols = 16, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
   };
   nir_variable *m_fast = nir_local_variable_create(impl, glsl_cmat_type(&desc), "m_fast");
   nir_variable *m_dec = nir_local_variable_create(impl, glsl_cmat_type(&desc), "m_dec");
   nir_variable *m_clip = nir_local_variable_create(impl, glsl_cmat_type(&desc), "m_clip");
   nir_cmat_construct(&b, &nir_build_deref_var(&b, m_clip)->def, nir_imm_float16(&b, 0.0f));

   nir_deref_instr *g_in0 = test_global_ptr_deref(&b, 0, glsl_float16_t_type(), 2);
   nir_deref_instr *g_in1 = test_global_ptr_deref(&b, 8, glsl_float16_t_type(), 2);
   nir_deref_instr *g_out = test_global_ptr_deref(&b, 16, glsl_float16_t_type(), 2);

   /* Contiguous unclamped row-major 2D layout -> fast path. */
   nir_deref_instr *lay_fast =
      build_tensor_layout_2d(&b, impl, 16, 16, 16, 16, 16, 1, 1, 1, 0);
   struct nir_cmat_tensor_load tl_fast = {
      .layout_clamp_mode = NIR_TENSOR_CLAMP_UNDEFINED,
   };
   nir_cmat_call_instr *load0 =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_tensor_load, NULL);
   load0->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, m_fast)->def);
   load0->params[1] = nir_src_for_ssa(&g_in0->def);
   load0->params[2] = nir_src_for_ssa(&lay_fast->def);
   load0->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   load0->params[4] = nir_src_for_ssa(&nir_build_deref_var(&b, m_clip)->def);
   nir_cmat_call_set_tensor_load_info(load0, tl_fast);
   nir_cmat_call_set_cmat_desc(load0, desc);
   nir_builder_instr_insert(&b, &load0->instr);

   /* Clamped block-decoded layout (1x4 blocks) -> general path + decode_fn. */
   nir_deref_instr *lay_dec =
      build_tensor_layout_2d(&b, impl, 12, 12, 16, 16, 4, 1, 1, 4, 0);
   struct nir_cmat_tensor_load tl_dec = {
      .layout_clamp_mode = NIR_TENSOR_CLAMP_CONSTANT,
   };
   nir_cmat_call_instr *load1 =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_tensor_load, dec_fn);
   load1->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, m_dec)->def);
   load1->params[1] = nir_src_for_ssa(&g_in1->def);
   load1->params[2] = nir_src_for_ssa(&lay_dec->def);
   load1->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   load1->params[4] = nir_src_for_ssa(&nir_build_deref_var(&b, m_clip)->def);
   nir_cmat_call_set_tensor_load_info(load1, tl_dec);
   nir_cmat_call_set_cmat_desc(load1, desc);
   nir_builder_instr_insert(&b, &load1->instr);

   nir_cmat_binary_op(&b, &nir_build_deref_var(&b, m_fast)->def,
                      &nir_build_deref_var(&b, m_fast)->def,
                      &nir_build_deref_var(&b, m_dec)->def,
                      .alu_op = nir_op_fadd);

   nir_cmat_call_instr *st =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_tensor_store, NULL);
   st->params[0] = nir_src_for_ssa(&g_out->def);
   st->params[1] = nir_src_for_ssa(&nir_build_deref_var(&b, m_fast)->def);
   st->params[2] = nir_src_for_ssa(&lay_fast->def);
   st->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   nir_cmat_call_set_tensor_load_info(st, tl_fast);
   nir_cmat_call_set_cmat_desc(st, desc);
   nir_builder_instr_insert(&b, &st->instr);

   lower_and_compile_compute(b.shader, NULL, NULL, NULL, NULL, NULL);
   /* Store subgroup guard (sgid < 4) must survive in CFG! */
   CHECK(count_if_nodes(b.shader) >= 1);
   ralloc_free(b.shader);
}

/* Case 12: Bug 4 guard — two muladds in the same WG=256 shader using two
 * distinct A variables of the EXACT same glsl_type (32x16 USE_A) with
 * different accumulator grids (32x8 -> inner_cols=1 vs 32x32 -> inner_cols=2)
 * must not collide in split_var_info. */
static void
test_cm2_wg_multi_muladd_type_reuse(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cm2_wg_bug4_type_reuse");
   b.shader->info.workgroup_size[0] = 256;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = 32;
   b.shader->info.min_subgroup_size = 32;
   b.shader->info.max_subgroup_size = 32;
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   const struct glsl_cmat_description da = {
      .rows = 32, .cols = 16, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_A, .scope = SCOPE_WORKGROUP,
   };
   const struct glsl_cmat_description db1 = {
      .rows = 16, .cols = 8, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_B, .scope = SCOPE_WORKGROUP,
   };
   const struct glsl_cmat_description dc1 = {
      .rows = 32, .cols = 8, .element_type = GLSL_TYPE_FLOAT,
      .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
   };
   const struct glsl_cmat_description db2 = {
      .rows = 16, .cols = 32, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_B, .scope = SCOPE_WORKGROUP,
   };
   const struct glsl_cmat_description dc2 = {
      .rows = 32, .cols = 32, .element_type = GLSL_TYPE_FLOAT,
      .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
   };

   /* a1_src -> a1 (cmat_copy chain) and a2_src -> a2 share glsl_cmat_type(&da)! */
   nir_variable *a1_src = nir_local_variable_create(impl, glsl_cmat_type(&da), "a1_src");
   nir_variable *a1 = nir_local_variable_create(impl, glsl_cmat_type(&da), "a1");
   nir_variable *b1 = nir_local_variable_create(impl, glsl_cmat_type(&db1), "b1");
   nir_variable *c1 = nir_local_variable_create(impl, glsl_cmat_type(&dc1), "c1");

   nir_variable *a2_src = nir_local_variable_create(impl, glsl_cmat_type(&da), "a2_src");
   nir_variable *a2 = nir_local_variable_create(impl, glsl_cmat_type(&da), "a2");
   nir_variable *b2 = nir_local_variable_create(impl, glsl_cmat_type(&db2), "b2");
   nir_variable *c2 = nir_local_variable_create(impl, glsl_cmat_type(&dc2), "c2");
   nir_variable *clip = nir_local_variable_create(impl, glsl_cmat_type(&da), "clip");
   nir_cmat_construct(&b, &nir_build_deref_var(&b, clip)->def, nir_imm_float16(&b, 0.0f));

   nir_deref_instr *g0 = test_global_ptr_deref(&b, 0, glsl_float16_t_type(), 2);
   nir_deref_instr *g1 = test_global_ptr_deref(&b, 8, glsl_float16_t_type(), 2);
   nir_deref_instr *g_out1 = test_global_ptr_deref(&b, 16, glsl_float_type(), 4);
   nir_deref_instr *g_out2 = test_global_ptr_deref(&b, 24, glsl_float_type(), 4);

   nir_deref_instr *lay_a =
      build_tensor_layout_2d(&b, impl, 32, 16, 32, 16, 16, 1, 1, 1, 0);
   struct nir_cmat_tensor_load tl = { .layout_clamp_mode = NIR_TENSOR_CLAMP_UNDEFINED };

   nir_cmat_call_instr *la1 =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_tensor_load, NULL);
   la1->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, a1_src)->def);
   la1->params[1] = nir_src_for_ssa(&g0->def);
   la1->params[2] = nir_src_for_ssa(&lay_a->def);
   la1->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   la1->params[4] = nir_src_for_ssa(&nir_build_deref_var(&b, clip)->def);
   nir_cmat_call_set_tensor_load_info(la1, tl);
   nir_cmat_call_set_cmat_desc(la1, da);
   nir_builder_instr_insert(&b, &la1->instr);
   nir_cmat_copy(&b, &nir_build_deref_var(&b, a1)->def, &nir_build_deref_var(&b, a1_src)->def);

   nir_cmat_call_instr *la2 =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_tensor_load, NULL);
   la2->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, a2_src)->def);
   la2->params[1] = nir_src_for_ssa(&g1->def);
   la2->params[2] = nir_src_for_ssa(&lay_a->def);
   la2->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   la2->params[4] = nir_src_for_ssa(&nir_build_deref_var(&b, clip)->def);
   nir_cmat_call_set_tensor_load_info(la2, tl);
   nir_cmat_call_set_cmat_desc(la2, da);
   nir_builder_instr_insert(&b, &la2->instr);
   nir_cmat_copy(&b, &nir_build_deref_var(&b, a2)->def, &nir_build_deref_var(&b, a2_src)->def);

   nir_cmat_construct(&b, &nir_build_deref_var(&b, b1)->def, nir_imm_float16(&b, 1.0f));
   nir_cmat_construct(&b, &nir_build_deref_var(&b, c1)->def, nir_imm_float(&b, 0.0f));
   nir_cmat_muladd(&b, &nir_build_deref_var(&b, c1)->def,
                   &nir_build_deref_var(&b, a1)->def,
                   &nir_build_deref_var(&b, b1)->def,
                   &nir_build_deref_var(&b, c1)->def);

   nir_cmat_construct(&b, &nir_build_deref_var(&b, b2)->def, nir_imm_float16(&b, 1.0f));
   nir_cmat_construct(&b, &nir_build_deref_var(&b, c2)->def, nir_imm_float(&b, 0.0f));
   nir_cmat_muladd(&b, &nir_build_deref_var(&b, c2)->def,
                   &nir_build_deref_var(&b, a2)->def,
                   &nir_build_deref_var(&b, b2)->def,
                   &nir_build_deref_var(&b, c2)->def);

   nir_cmat_store(&b, &g_out1->def, &nir_build_deref_var(&b, c1)->def,
                  nir_imm_int(&b, 8), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_store(&b, &g_out2->def, &nir_build_deref_var(&b, c2)->def,
                  nir_imm_int(&b, 32), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   struct nir_lower_coopmat_args args = { .m_gran = 8, .n_gran = 8, .k_gran = 8 };
   /* Reject a partial final subgroup before rewriting any matrices. */
   b.shader->info.workgroup_size[0] = 17;
   b.shader->info.workgroup_size[1] = 15;
   CHECK(!nir_lower_cooperative_matrix_flexible_dimensions(b.shader, &args));
   CHECK(!hk_nir_lower_cooperative_matrix(b.shader));
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 16;
   CHECK(nir_cooperative_matrix_subgroup_count(b.shader) == 8);

   /* Inspect tensor_load inner_cols right after flexible dimension splitting:
    * a1_src must see c1's inner_cols == 1 while a2_src sees c2's inner_cols == 2. */
   CHECK(nir_lower_cooperative_matrix_flexible_dimensions(b.shader, &args));
   bool saw_ic1 = false, saw_ic2 = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_cmat_call)
            continue;
         nir_cmat_call_instr *c = nir_instr_as_cmat_call(instr);
         if (c->op != nir_cmat_call_op_tensor_load)
            continue;
         struct nir_cmat_tensor_load info = nir_cmat_call_tensor_load_info(c);
         if (info.inner_cols == 1)
            saw_ic1 = true;
         if (info.inner_cols == 2)
            saw_ic2 = true;
      }
   }
   CHECK(saw_ic1 && saw_ic2);

   lower_and_compile_compute(b.shader, NULL, NULL, NULL, NULL, NULL);
   ralloc_free(b.shader);
}

/* Case 13: FlashAttention-shaped shaders (WG=128 4x1 and WG=256 Br=64 HSK=256)
 * with cross-use converts (Q->Qf16, P->P_A) and reductions stay well within
 * AGX_APPLE9_MAX_SHARED_BYTES via 4x1 direct convert, strip-wise conversion,
 * and single shared scratch reuse. */
static void
test_cm2_flash_attn_shaped_shared_budget(void)
{
   /* 13a: WG=128, Br=32, Bc=32, HSK=128 -> 4x1 grid eliminates Q->Qf16, P->P_A,
    * and ReduceRow shared mem; only ReduceRowAndColumn uses 1024 B! */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cm2_fa_wg128");
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.cs.has_cooperative_matrix = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

      nir_function *max_f32 = create_reduce_max_fn(b.shader, glsl_float_type(), "maxF32");
      nir_function *max_f16 = create_reduce_max_fn(b.shader, glsl_float16_t_type(), "maxF16");

      const struct glsl_cmat_description dq = {
         .rows = 32, .cols = 128, .element_type = GLSL_TYPE_FLOAT,
         .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
      };
      const struct glsl_cmat_description dqf16 = {
         .rows = 32, .cols = 128, .element_type = GLSL_TYPE_FLOAT16,
         .use = GLSL_CMAT_USE_A, .scope = SCOPE_WORKGROUP,
      };
      const struct glsl_cmat_description dkt = {
         .rows = 128, .cols = 32, .element_type = GLSL_TYPE_FLOAT16,
         .use = GLSL_CMAT_USE_B, .scope = SCOPE_WORKGROUP,
      };
      const struct glsl_cmat_description ds = {
         .rows = 32, .cols = 32, .element_type = GLSL_TYPE_FLOAT,
         .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
      };
      const struct glsl_cmat_description dpa = {
         .rows = 32, .cols = 32, .element_type = GLSL_TYPE_FLOAT16,
         .use = GLSL_CMAT_USE_A, .scope = SCOPE_WORKGROUP,
      };
      const struct glsl_cmat_description dmv = {
         .rows = 32, .cols = 32, .element_type = GLSL_TYPE_FLOAT16,
         .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
      };

      nir_variable *Q = nir_local_variable_create(impl, glsl_cmat_type(&dq), "Q");
      nir_variable *Qf16 = nir_local_variable_create(impl, glsl_cmat_type(&dqf16), "Qf16");
      nir_variable *KT = nir_local_variable_create(impl, glsl_cmat_type(&dkt), "KT");
      nir_variable *S = nir_local_variable_create(impl, glsl_cmat_type(&ds), "S");
      nir_variable *rmax = nir_local_variable_create(impl, glsl_cmat_type(&ds), "rmax");
      nir_variable *PA = nir_local_variable_create(impl, glsl_cmat_type(&dpa), "PA");
      nir_variable *mv = nir_local_variable_create(impl, glsl_cmat_type(&dmv), "mv");
      nir_variable *mvmax = nir_local_variable_create(impl, glsl_cmat_type(&dmv), "mvmax");

      nir_deref_instr *gq = test_global_ptr_deref(&b, 0, glsl_float_type(), 4);
      nir_deref_instr *gk = test_global_ptr_deref(&b, 8, glsl_float16_t_type(), 2);
      nir_deref_instr *gout = test_global_ptr_deref(&b, 16, glsl_float_type(), 4);

      nir_cmat_load(&b, &nir_build_deref_var(&b, Q)->def, &gq->def,
                    nir_imm_int(&b, 128), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_convert(&b, &nir_build_deref_var(&b, Qf16)->def, &nir_build_deref_var(&b, Q)->def);
      nir_cmat_load(&b, &nir_build_deref_var(&b, KT)->def, &gk->def,
                    nir_imm_int(&b, 32), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_construct(&b, &nir_build_deref_var(&b, S)->def, nir_imm_float(&b, 0.0f));
      nir_cmat_muladd(&b, &nir_build_deref_var(&b, S)->def,
                      &nir_build_deref_var(&b, Qf16)->def,
                      &nir_build_deref_var(&b, KT)->def,
                      &nir_build_deref_var(&b, S)->def);

      nir_cmat_call_instr *rr =
         nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_reduce, max_f32);
      rr->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, rmax)->def);
      rr->params[1] = nir_src_for_ssa(&nir_build_deref_var(&b, S)->def);
      rr->const_index[0] = NIR_CMAT_REDUCE_ROW;
      nir_builder_instr_insert(&b, &rr->instr);

      nir_cmat_convert(&b, &nir_build_deref_var(&b, PA)->def, &nir_build_deref_var(&b, rmax)->def);
      nir_cmat_load(&b, &nir_build_deref_var(&b, mv)->def, &gk->def,
                    nir_imm_int(&b, 32), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_call_instr *rm =
         nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_reduce, max_f16);
      rm->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, mvmax)->def);
      rm->params[1] = nir_src_for_ssa(&nir_build_deref_var(&b, mv)->def);
      rm->const_index[0] = NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN;
      nir_builder_instr_insert(&b, &rm->instr);

      nir_cmat_convert(&b, &nir_build_deref_var(&b, S)->def, &nir_build_deref_var(&b, PA)->def);
      nir_cmat_convert(&b, &nir_build_deref_var(&b, rmax)->def, &nir_build_deref_var(&b, mvmax)->def);
      nir_cmat_binary_op(&b, &nir_build_deref_var(&b, S)->def,
                         &nir_build_deref_var(&b, S)->def,
                         &nir_build_deref_var(&b, rmax)->def,
                         .alu_op = nir_op_fadd);
      nir_cmat_store(&b, &gout->def, &nir_build_deref_var(&b, S)->def,
                     nir_imm_int(&b, 32), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      lower_and_compile_compute(b.shader, NULL, NULL, NULL, NULL, NULL);
      CHECK(b.shader->info.shared_size <= 2048u);
      CHECK(b.shader->info.shared_size <= AGX_APPLE9_MAX_SHARED_BYTES);
      ralloc_free(b.shader);
   }

   /* 13b: WG=256, Br=64, HSK=256 -> row-stripped convert + single scratch reuse
    * must stay well below AGX_APPLE9_MAX_SHARED_BYTES (32768 B). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cm2_fa_wg256_hsk256");
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.cs.has_cooperative_matrix = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

      nir_function *max_f32 = create_reduce_max_fn(b.shader, glsl_float_type(), "maxF32");

      const struct glsl_cmat_description dq = {
         .rows = 64, .cols = 256, .element_type = GLSL_TYPE_FLOAT16,
         .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
      };
      const struct glsl_cmat_description dqf16 = {
         .rows = 64, .cols = 256, .element_type = GLSL_TYPE_FLOAT16,
         .use = GLSL_CMAT_USE_A, .scope = SCOPE_WORKGROUP,
      };
      const struct glsl_cmat_description ds = {
         .rows = 64, .cols = 32, .element_type = GLSL_TYPE_FLOAT,
         .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
      };
      const struct glsl_cmat_description dpa = {
         .rows = 64, .cols = 32, .element_type = GLSL_TYPE_FLOAT16,
         .use = GLSL_CMAT_USE_A, .scope = SCOPE_WORKGROUP,
      };

      nir_variable *Q = nir_local_variable_create(impl, glsl_cmat_type(&dq), "Q");
      nir_variable *Qf16 = nir_local_variable_create(impl, glsl_cmat_type(&dqf16), "Qf16");
      nir_variable *S = nir_local_variable_create(impl, glsl_cmat_type(&ds), "S");
      nir_variable *rmax = nir_local_variable_create(impl, glsl_cmat_type(&ds), "rmax");
      nir_variable *PA = nir_local_variable_create(impl, glsl_cmat_type(&dpa), "PA");

      nir_deref_instr *gq = test_global_ptr_deref(&b, 0, glsl_float16_t_type(), 2);
      nir_deref_instr *gs = test_global_ptr_deref(&b, 8, glsl_float_type(), 4);
      nir_deref_instr *gout = test_global_ptr_deref(&b, 16, glsl_float16_t_type(), 2);

      nir_cmat_load(&b, &nir_build_deref_var(&b, Q)->def, &gq->def,
                    nir_imm_int(&b, 256), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_convert(&b, &nir_build_deref_var(&b, Qf16)->def, &nir_build_deref_var(&b, Q)->def);
      nir_cmat_load(&b, &nir_build_deref_var(&b, S)->def, &gs->def,
                    nir_imm_int(&b, 32), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      nir_cmat_call_instr *rr =
         nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_reduce, max_f32);
      rr->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, rmax)->def);
      rr->params[1] = nir_src_for_ssa(&nir_build_deref_var(&b, S)->def);
      rr->const_index[0] = NIR_CMAT_REDUCE_ROW;
      nir_builder_instr_insert(&b, &rr->instr);

      nir_cmat_convert(&b, &nir_build_deref_var(&b, PA)->def, &nir_build_deref_var(&b, rmax)->def);
      nir_cmat_store(&b, &gout->def, &nir_build_deref_var(&b, Qf16)->def,
                     nir_imm_int(&b, 256), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_deref_instr *gout2 = test_global_ptr_deref(&b, 24, glsl_float16_t_type(), 2);
      nir_cmat_store(&b, &gout2->def, &nir_build_deref_var(&b, PA)->def,
                     nir_imm_int(&b, 32), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

      lower_and_compile_compute(b.shader, NULL, NULL, NULL, NULL, NULL);
      /* 32-row strip * (256 + 8) * 2 B = 16896 B (well under 32768 B!). */
      CHECK(b.shader->info.shared_size > 0 &&
            b.shader->info.shared_size <= 17408u);
      CHECK(b.shader->info.shared_size <= AGX_APPLE9_MAX_SHARED_BYTES);
      ralloc_free(b.shader);
   }
}

/* Case 14: Flexible dimensions property enumeration advertises all 28 entries
 * (7 type combos x {SUBGROUP/0, WG/128, WG/256, WG/512}) at 8x8x8 granularity
 * and satisfies llama.cpp's exact VK_NV_cooperative_matrix2 enablement gate. */
static void
test_cm2_flexible_dimensions_properties(void)
{
   uint32_t count = 0;
   CHECK(hk_GetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV(
            VK_NULL_HANDLE, &count, NULL) == VK_SUCCESS);
   CHECK(count == 28);

   VkCooperativeMatrixFlexibleDimensionsPropertiesNV props[28] = {0};
   for (unsigned i = 0; i < 28; ++i) {
      props[i].sType =
         VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV;
   }
   CHECK(hk_GetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV(
            VK_NULL_HANDLE, &count, props) == VK_SUCCESS);
   CHECK(count == 28);

   bool found_fp16_128 = false, found_fp16_256 = false;
   bool found_fp32_128 = false, found_fp32_256 = false;
   bool found_bf16_128 = false, found_bf16_256 = false;
   unsigned seen_sg = 0, seen_128 = 0, seen_256 = 0, seen_512 = 0;

   for (unsigned i = 0; i < 28; ++i) {
      const VkCooperativeMatrixFlexibleDimensionsPropertiesNV *p = &props[i];
      CHECK(p->MGranularity == 8 && p->NGranularity == 8 && p->KGranularity == 8);
      CHECK(p->saturatingAccumulation == VK_FALSE);

      if (p->scope == VK_SCOPE_SUBGROUP_KHR) {
         CHECK(p->workgroupInvocations == 0);
         seen_sg++;
      } else {
         CHECK(p->scope == VK_SCOPE_WORKGROUP_KHR);
         if (p->workgroupInvocations == 128)
            seen_128++;
         else if (p->workgroupInvocations == 256)
            seen_256++;
         else if (p->workgroupInvocations == 512)
            seen_512++;
         else
            CHECK(false);

         if (p->AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
             p->BType == VK_COMPONENT_TYPE_FLOAT16_KHR) {
            if (p->workgroupInvocations == 128 &&
                p->MGranularity <= 32 && p->NGranularity <= 16 && p->KGranularity <= 16) {
               if (p->CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                   p->ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR)
                  found_fp16_128 = true;
               if (p->CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                   p->ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                  found_fp32_128 = true;
            }
            if (p->workgroupInvocations == 256 &&
                p->MGranularity <= 32 && p->NGranularity <= 32 && p->KGranularity <= 16) {
               if (p->CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                   p->ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR)
                  found_fp16_256 = true;
               if (p->CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                   p->ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                  found_fp32_256 = true;
            }
         }
         if (p->AType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
             p->BType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
             p->CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
             p->ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
            if (p->workgroupInvocations == 128 &&
                p->MGranularity <= 32 && p->NGranularity <= 16 && p->KGranularity <= 16)
               found_bf16_128 = true;
            if (p->workgroupInvocations == 256 &&
                p->MGranularity <= 32 && p->NGranularity <= 32 && p->KGranularity <= 16)
               found_bf16_256 = true;
         }
      }
   }

   CHECK(seen_sg == 7 && seen_128 == 7 && seen_256 == 7 && seen_512 == 7);
   CHECK(found_fp16_128 && found_fp16_256);
   CHECK(found_fp32_128 && found_fp32_256);
   CHECK(found_bf16_128 && found_bf16_256);
}

static unsigned
count_scalar_u16_shared_ops(const nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_shared &&
                intr->def.bit_size == 16 && intr->def.num_components == 1)
               n++;
            else if (intr->intrinsic == nir_intrinsic_store_shared &&
                     intr->src[0].ssa->bit_size == 16 &&
                     intr->src[0].ssa->num_components == 1)
               n++;
         }
      }
   }
   return n;
}

static unsigned
count_global_load_bytes(const nir_shader *nir)
{
   unsigned bytes = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global ||
                intr->intrinsic == nir_intrinsic_load_global_constant ||
                intr->intrinsic == nir_intrinsic_load_global_2x32 ||
                intr->intrinsic == nir_intrinsic_load_agx)
               bytes += intr->def.num_components * (intr->def.bit_size / 8);
         }
      }
   }
   return bytes;
}

static nir_shader *
build_cm2_wg_stage_gemm(unsigned M, unsigned N, unsigned K, unsigned wg_size,
                        bool decode_a, unsigned existing_shared_bytes)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cm2_wg_stage");
   b.shader->info.workgroup_size[0] = wg_size;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = 32;
   b.shader->info.min_subgroup_size = 32;
   b.shader->info.max_subgroup_size = 32;
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   if (existing_shared_bytes) {
      nir_variable *sh = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), existing_shared_bytes / 4, 0),
         "existing_sh");
      /* Reference the existing shared array so DCE keeps it alive. */
      nir_deref_instr *sh_d = nir_build_deref_array_imm(
         &b, nir_build_deref_var(&b, sh), 0);
      nir_store_deref(&b, sh_d, nir_load_local_invocation_index(&b), 1);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                      .memory_scope = SCOPE_WORKGROUP,
                      .memory_semantics = NIR_MEMORY_ACQ_REL,
                      .memory_modes = nir_var_mem_shared);
   }

   const struct glsl_cmat_description da = {
      .rows = M, .cols = K, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_A, .scope = SCOPE_WORKGROUP,
   };
   const struct glsl_cmat_description db = {
      .rows = K, .cols = N, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_B, .scope = SCOPE_WORKGROUP,
   };
   const struct glsl_cmat_description dc = {
      .rows = M, .cols = N, .element_type = GLSL_TYPE_FLOAT,
      .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
   };

   nir_variable *t_a = nir_local_variable_create(impl, glsl_cmat_type(&da), "t_a");
   nir_variable *m_a = nir_local_variable_create(impl, glsl_cmat_type(&da), "m_a");
   nir_variable *s_a = nir_local_variable_create(impl, glsl_cmat_type(&da), "s_a");
   nir_variable *c_a = nir_local_variable_create(impl, glsl_cmat_type(&da), "c_a");

   nir_variable *t_b = nir_local_variable_create(impl, glsl_cmat_type(&db), "t_b");
   nir_variable *m_b = nir_local_variable_create(impl, glsl_cmat_type(&db), "m_b");
   nir_variable *s_b = nir_local_variable_create(impl, glsl_cmat_type(&db), "s_b");
   nir_variable *c_b = nir_local_variable_create(impl, glsl_cmat_type(&db), "c_b");

   nir_variable *m_c = nir_local_variable_create(impl, glsl_cmat_type(&dc), "m_c");
   nir_cmat_construct(&b, &nir_build_deref_var(&b, m_c)->def, nir_imm_float(&b, 0.0f));

   nir_deref_instr *g_a = test_global_ptr_deref(&b, 0, glsl_float16_t_type(), 2);
   nir_deref_instr *g_b = test_global_ptr_deref(&b, 8, glsl_float16_t_type(), 2);
   nir_deref_instr *g_d = test_global_ptr_deref(&b, 16, glsl_float_type(), 4);

   nir_function *dec_fn = decode_a ? create_decode_f16_fn(b.shader, "stage_dec_a") : NULL;
   unsigned bs_k = decode_a ? 8 : 1;
   nir_deref_instr *lay_a =
      build_tensor_layout_2d(&b, impl, M, K, M, K, K / bs_k, 1, 1, bs_k, 0);
   nir_deref_instr *lay_b =
      build_tensor_layout_2d(&b, impl, K, N, K, N, N, 1, 1, 1, 0);
   nir_deref_instr *lay_d =
      build_tensor_layout_2d(&b, impl, M, N, M, N, N, 1, 1, 1, 0);

   struct nir_cmat_tensor_load tl = {
      .layout_clamp_mode = NIR_TENSOR_CLAMP_UNDEFINED,
   };

   /* Mirror SPIR-V vtn_cmat pattern: dead clip copy + 2-hop cmat_copy chain. */
   nir_cmat_copy(&b, &nir_build_deref_var(&b, c_a)->def,
                 &nir_build_deref_var(&b, m_a)->def);
   nir_cmat_call_instr *la =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_tensor_load, dec_fn);
   la->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, t_a)->def);
   la->params[1] = nir_src_for_ssa(&g_a->def);
   la->params[2] = nir_src_for_ssa(&lay_a->def);
   la->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   la->params[4] = nir_src_for_ssa(&nir_build_deref_var(&b, c_a)->def);
   nir_cmat_call_set_tensor_load_info(la, tl);
   nir_cmat_call_set_cmat_desc(la, da);
   nir_builder_instr_insert(&b, &la->instr);
   nir_cmat_copy(&b, &nir_build_deref_var(&b, m_a)->def,
                 &nir_build_deref_var(&b, t_a)->def);

   nir_cmat_copy(&b, &nir_build_deref_var(&b, c_b)->def,
                 &nir_build_deref_var(&b, m_b)->def);
   nir_cmat_call_instr *lb =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_tensor_load, NULL);
   lb->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, t_b)->def);
   lb->params[1] = nir_src_for_ssa(&g_b->def);
   lb->params[2] = nir_src_for_ssa(&lay_b->def);
   lb->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   lb->params[4] = nir_src_for_ssa(&nir_build_deref_var(&b, c_b)->def);
   nir_cmat_call_set_tensor_load_info(lb, tl);
   nir_cmat_call_set_cmat_desc(lb, db);
   nir_builder_instr_insert(&b, &lb->instr);
   nir_cmat_copy(&b, &nir_build_deref_var(&b, m_b)->def,
                 &nir_build_deref_var(&b, t_b)->def);

   nir_cmat_copy(&b, &nir_build_deref_var(&b, s_a)->def,
                 &nir_build_deref_var(&b, m_a)->def);
   nir_cmat_copy(&b, &nir_build_deref_var(&b, s_b)->def,
                 &nir_build_deref_var(&b, m_b)->def);
   nir_cmat_muladd(&b, &nir_build_deref_var(&b, m_c)->def,
                   &nir_build_deref_var(&b, s_a)->def,
                   &nir_build_deref_var(&b, s_b)->def,
                   &nir_build_deref_var(&b, m_c)->def);

   nir_cmat_call_instr *st =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_tensor_store, NULL);
   st->params[0] = nir_src_for_ssa(&g_d->def);
   st->params[1] = nir_src_for_ssa(&nir_build_deref_var(&b, m_c)->def);
   st->params[2] = nir_src_for_ssa(&lay_d->def);
   st->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   nir_cmat_call_set_tensor_load_info(st, tl);
   nir_cmat_call_set_cmat_desc(st, dc);
   nir_builder_instr_insert(&b, &st->instr);

   return b.shader;
}

/* Case 15: Cooperative K-chunked shared-memory A/B staging (f16, block-decode
 * K=32, A/B env toggle, and shared-memory budget fallback). */
static void
test_cm2_wg_cooperative_ab_staging(void)
{
   /* 15a: f16 64x64x32 on WG=256 (4x2 grid): staged vs unstaged comparison. */
   nir_shader *unstaged = build_cm2_wg_stage_gemm(64, 64, 32, 256, false, 0);
   lower_and_compile_compute_with_staging(unstaged, false, NULL, NULL, NULL,
                                          NULL, NULL);
   unsigned unstaged_gload_bytes = count_global_load_bytes(unstaged);
   unsigned unstaged_shared = unstaged->info.shared_size;
   CHECK(unstaged_shared == 0);
   CHECK(count_intrinsics(unstaged, nir_intrinsic_cmat_muladd_agx) == 32);
   ralloc_free(unstaged);

   nir_shader *staged = build_cm2_wg_stage_gemm(64, 64, 32, 256, false, 0);
   lower_and_compile_compute(staged, NULL, NULL, NULL, NULL, NULL);
   unsigned staged_gload_bytes = count_global_load_bytes(staged);
   CHECK(staged->info.shared_size > 0 && staged->info.shared_size <= 16384);
   CHECK(count_intrinsics(staged, nir_intrinsic_cmat_muladd_agx) == 32);
   CHECK(count_intrinsics(staged, nir_intrinsic_load_shared) > 0);
   CHECK(count_intrinsics(staged, nir_intrinsic_store_shared) > 0);
   CHECK(count_intrinsics(staged, nir_intrinsic_barrier) >= 2);
   CHECK(count_scalar_u16_shared_ops(staged) == 0);
   CHECK(staged_gload_bytes > 0 && staged_gload_bytes < unstaged_gload_bytes);
   ralloc_free(staged);

   /* 15b: Block-decoded A (K=32, bs_k=8) + f16 B on WG=256. */
   nir_shader *dec = build_cm2_wg_stage_gemm(64, 64, 32, 256, true, 0);
   lower_and_compile_compute(dec, NULL, NULL, NULL, NULL, NULL);
   CHECK(dec->info.shared_size > 0 && dec->info.shared_size <= 16384);
   CHECK(count_intrinsics(dec, nir_intrinsic_cmat_muladd_agx) == 32);
   CHECK(count_intrinsics(dec, nir_intrinsic_store_shared) > 0);
   CHECK(count_scalar_u16_shared_ops(dec) == 0);
   ralloc_free(dec);

   /* 15c: Shared-memory budget fallback when existing shared memory leaves too
    * little room under AGX_APPLE9_MAX_SHARED_BYTES (32768 B). */
   nir_shader *budget = build_cm2_wg_stage_gemm(64, 64, 32, 256, false, 30720);
   lower_and_compile_compute(budget, NULL, NULL, NULL, NULL, NULL);
   CHECK(budget->info.shared_size == 30720);
   CHECK(count_intrinsics(budget, nir_intrinsic_cmat_muladd_agx) == 32);
   ralloc_free(budget);

   /* 15d: Dead cmat_copy writes (as emitted by spirv-opt -O leaving dead
    * OpStore %mat_a %load_res while forwarding %load_res straight into muladd)
    * must be stripped so cooperative A/B staging still triggers. */
   {
      nir_shader *dead = build_cm2_wg_stage_gemm(64, 64, 32, 256, false, 0);
      nir_function_impl *impl = nir_shader_get_entrypoint(dead);
      nir_builder b = nir_builder_create(impl);
      nir_variable *t_a = NULL, *t_b = NULL, *m_a = NULL, *m_b = NULL;
      nir_foreach_function_temp_variable(var, impl) {
         if (strcmp(var->name, "t_a") == 0) t_a = var;
         else if (strcmp(var->name, "t_b") == 0) t_b = var;
         else if (strcmp(var->name, "m_a") == 0) m_a = var;
         else if (strcmp(var->name, "m_b") == 0) m_b = var;
      }
      CHECK(t_a && t_b && m_a && m_b);
      nir_variable *dead_a = nir_local_variable_create(impl, t_a->type, "dead_a");
      nir_variable *dead_b = nir_local_variable_create(impl, t_b->type, "dead_b");
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_cmat_muladd) {
               b.cursor = nir_before_instr(instr);
               nir_cmat_copy(&b, &nir_build_deref_var(&b, dead_a)->def,
                             &nir_build_deref_var(&b, t_a)->def);
               nir_cmat_copy(&b, &nir_build_deref_var(&b, dead_b)->def,
                             &nir_build_deref_var(&b, t_b)->def);
               /* Also point muladd directly at t_a/t_b so m_a/m_b/s_a/s_b become
                * a dead 2-hop chain like spirv-opt -O produces. */
               nir_src_rewrite(&intr->src[1], &nir_build_deref_var(&b, t_a)->def);
               nir_src_rewrite(&intr->src[2], &nir_build_deref_var(&b, t_b)->def);
            }
         }
      }
      lower_and_compile_compute(dead, NULL, NULL, NULL, NULL, NULL);
      CHECK(dead->info.shared_size > 0 && dead->info.shared_size <= 20480);
      CHECK(count_intrinsics(dead, nir_intrinsic_load_shared) > 0);
      CHECK(count_intrinsics(dead, nir_intrinsic_store_shared) > 0);
      CHECK(count_global_load_bytes(dead) < unstaged_gload_bytes);
      ralloc_free(dead);
   }

   /* 15e: Multi-chunk K (128x256x64 on WG=256 => k_splits=8, chosen_k_stage=2)
    * must emit a rolled runtime nir_loop over k0 (128 static MMAs instead of
    * 512 unrolled MMAs) and compile cleanly under APPLE9_RA_VALIDATE. */
   {
      nir_shader *rolled = build_cm2_wg_stage_gemm(128, 256, 64, 256, false, 0);
      lower_and_compile_compute(rolled, NULL, NULL, NULL, NULL, NULL);
      CHECK(rolled->info.shared_size > 0 && rolled->info.shared_size <= 20480);
      CHECK(count_intrinsics(rolled, nir_intrinsic_cmat_muladd_agx) == 128);
      CHECK(count_intrinsics(rolled, nir_intrinsic_load_shared) > 0);
      CHECK(count_intrinsics(rolled, nir_intrinsic_store_shared) > 0);
      ralloc_free(rolled);
   }
}

/* Case 16: Tensor clamp upper-bound must use unsigned comparison (nir_uge) so
 * ~0u sentinel dimensions (used by flash_attn_cm2 GQA masks) never falsely
 * clamp valid coordinates to the constant clamp value. */
static void
test_cm2_tensor_clamp_uint_max_dim(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cm2_clamp_uint_max");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   const struct glsl_cmat_description desc = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_SUBGROUP,
   };
   nir_variable *mat = nir_local_variable_create(impl, glsl_cmat_type(&desc), "mat");
   nir_variable *m_clip = nir_local_variable_create(impl, glsl_cmat_type(&desc), "m_clip");
   nir_deref_instr *g_in = test_global_ptr_deref(&b, 0, glsl_float16_t_type(), 2);
   nir_deref_instr *g_out = test_global_ptr_deref(&b, 8, glsl_float16_t_type(), 2);

   nir_deref_instr *lay_d =
      build_tensor_layout_2d(&b, impl, 0xFFFFFFFFu, 64, 8, 8, 0, 1, 1, 1, 0);

   nir_cmat_call_instr *ld =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_tensor_load, NULL);
   ld->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, mat)->def);
   ld->params[1] = nir_src_for_ssa(&g_in->def);
   ld->params[2] = nir_src_for_ssa(&lay_d->def);
   ld->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   ld->params[4] = nir_src_for_ssa(&nir_build_deref_var(&b, m_clip)->def);
   struct nir_cmat_tensor_load tl = {
      .layout_clamp_mode = NIR_TENSOR_CLAMP_CONSTANT,
   };
   nir_cmat_call_set_tensor_load_info(ld, tl);
   nir_cmat_call_set_cmat_desc(ld, desc);
   nir_builder_instr_insert(&b, &ld->instr);

   nir_cmat_store(&b, &g_out->def, &nir_build_deref_var(&b, mat)->def,
                  nir_imm_int(&b, 8), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   lower_and_compile_compute(b.shader, NULL, NULL, NULL, NULL, NULL);
   /* With signed nir_ige(c, -1), the entire load folds away to constant 0 and
    * zero global loads remain. With unsigned nir_uge(c, ~0u), loads survive. */
   CHECK(count_global_load_bytes(b.shader) > 0);
   ralloc_free(b.shader);
}

/* Case 17: Wide WG cmat_convert (32x576 ACC->A on WG=256, matching DeepSeek MLA
 * flash_attn_cm2 Q->Qf16) must strip along columns so shared scratch stays
 * <= 16 KiB (well below AGX_APPLE9_MAX_SHARED_BYTES = 32768). */
static void
test_cm2_wg_wide_convert_col_strip(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cm2_wide_convert_32x576");
   b.shader->info.workgroup_size[0] = 256;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.min_subgroup_size = 32;
   b.shader->info.max_subgroup_size = 32;
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   const struct glsl_cmat_description dq = {
      .rows = 32, .cols = 576, .element_type = GLSL_TYPE_FLOAT,
      .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
   };
   const struct glsl_cmat_description da = {
      .rows = 32, .cols = 576, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_A, .scope = SCOPE_WORKGROUP,
   };
   const struct glsl_cmat_description db = {
      .rows = 576, .cols = 32, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_B, .scope = SCOPE_WORKGROUP,
   };
   const struct glsl_cmat_description dc = {
      .rows = 32, .cols = 32, .element_type = GLSL_TYPE_FLOAT,
      .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
   };

   nir_variable *mq = nir_local_variable_create(impl, glsl_cmat_type(&dq), "mq");
   nir_variable *ma = nir_local_variable_create(impl, glsl_cmat_type(&da), "ma");
   nir_variable *mb = nir_local_variable_create(impl, glsl_cmat_type(&db), "mb");
   nir_variable *mc = nir_local_variable_create(impl, glsl_cmat_type(&dc), "mc");

   nir_deref_instr *gq = test_global_ptr_deref(&b, 0, glsl_float_type(), 4);
   nir_deref_instr *gb = test_global_ptr_deref(&b, 8, glsl_float16_t_type(), 2);
   nir_deref_instr *gc = test_global_ptr_deref(&b, 16, glsl_float_type(), 4);

   nir_cmat_load(&b, &nir_build_deref_var(&b, mq)->def, &gq->def,
                 nir_imm_int(&b, 576), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_convert(&b, &nir_build_deref_var(&b, ma)->def,
                    &nir_build_deref_var(&b, mq)->def);
   nir_cmat_load(&b, &nir_build_deref_var(&b, mb)->def, &gb->def,
                 nir_imm_int(&b, 32), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_construct(&b, &nir_build_deref_var(&b, mc)->def, nir_imm_float(&b, 0.0f));
   nir_cmat_muladd(&b, &nir_build_deref_var(&b, mc)->def,
                   &nir_build_deref_var(&b, ma)->def,
                   &nir_build_deref_var(&b, mb)->def,
                   &nir_build_deref_var(&b, mc)->def);
   nir_cmat_store(&b, &gc->def, &nir_build_deref_var(&b, mc)->def,
                  nir_imm_int(&b, 32), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   lower_and_compile_compute(b.shader, NULL, NULL, NULL, NULL, NULL);
   CHECK(b.shader->info.shared_size > 0 && b.shader->info.shared_size <= 16384u);
   /* 32x32x576 on 4x2 grid => m=1, n=2, k=72 => 144 MMAs per subgroup. */
   CHECK(count_intrinsics(b.shader, nir_intrinsic_cmat_muladd_agx) == 144u);
   ralloc_free(b.shader);
}

/* Case 18: Unclipped 2D transposed tensorViewNV fast path must omit dead clip
 * branches and redundant linearize/udiv/umod coordinate roundtrips. */
static void
run_cm2_2d_tensor_view_case(uint32_t clip_row_span, unsigned *out_if_blocks,
                            unsigned *out_divmod)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_cm2_unclipped_view");
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = 32;
   b.shader->info.min_subgroup_size = 32;
   b.shader->info.max_subgroup_size = 32;
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   const struct glsl_cmat_description da = {
      .rows = 64, .cols = 16, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_A, .scope = SCOPE_WORKGROUP,
   };
   const struct glsl_cmat_description db = {
      .rows = 16, .cols = 64, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_B, .scope = SCOPE_WORKGROUP,
   };
   const struct glsl_cmat_description dc = {
      .rows = 64, .cols = 64, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_ACCUMULATOR, .scope = SCOPE_WORKGROUP,
   };

   nir_variable *ma = nir_local_variable_create(impl, glsl_cmat_type(&da), "ma");
   nir_variable *mb = nir_local_variable_create(impl, glsl_cmat_type(&db), "mb");
   nir_variable *mc = nir_local_variable_create(impl, glsl_cmat_type(&dc), "mc");
   nir_variable *ca = nir_local_variable_create(impl, glsl_cmat_type(&da), "ca");
   nir_variable *cb = nir_local_variable_create(impl, glsl_cmat_type(&db), "cb");

   nir_cmat_construct(&b, &nir_build_deref_var(&b, mc)->def, nir_imm_float16(&b, 0.0f));
   nir_cmat_copy(&b, &nir_build_deref_var(&b, ca)->def, &nir_build_deref_var(&b, ma)->def);
   nir_cmat_copy(&b, &nir_build_deref_var(&b, cb)->def, &nir_build_deref_var(&b, mb)->def);

   nir_deref_instr *g_a = test_global_ptr_deref(&b, 0, glsl_float16_t_type(), 2);
   nir_deref_instr *g_b = test_global_ptr_deref(&b, 8, glsl_float16_t_type(), 2);
   nir_deref_instr *g_d = test_global_ptr_deref(&b, 16, glsl_float16_t_type(), 2);

   nir_deref_instr *lay_a =
      build_tensor_layout_2d(&b, impl, 64, 16, 64, 16, 16, 1, 1, 1, 0);
   /* Transposed B tensor: memory layout is [64, 16] (N x K), viewed as [16, 64] (K x N). */
   nir_deref_instr *lay_b =
      build_tensor_layout_2d(&b, impl, 64, 16, 64, 16, 16, 1, 1, 1, 0);
   nir_deref_instr *lay_d =
      build_tensor_layout_2d(&b, impl, 64, 64, 64, 64, 64, 1, 1, 1, 0);

   struct glsl_struct_field vfields[6] = {
      [NIR_TENSOR_VIEW_DIM] = { .type = glsl_uvec_type(2), .name = "dim" },
      [NIR_TENSOR_VIEW_STRIDE] = { .type = glsl_uvec_type(2), .name = "stride" },
      [NIR_TENSOR_VIEW_CLIP_ROW_OFFSET] = { .type = glsl_uint_type(), .name = "clip_row_off" },
      [NIR_TENSOR_VIEW_CLIP_ROW_SPAN] = { .type = glsl_uint_type(), .name = "clip_row_span" },
      [NIR_TENSOR_VIEW_CLIP_COL_OFFSET] = { .type = glsl_uint_type(), .name = "clip_col_off" },
      [NIR_TENSOR_VIEW_CLIP_COL_SPAN] = { .type = glsl_uint_type(), .name = "clip_col_span" },
   };
   const struct glsl_type *vtype =
      glsl_struct_type(vfields, ARRAY_SIZE(vfields), "tensor_view_2d", false);
   nir_variable *vvar = nir_local_variable_create(impl, vtype, "tview_b");
   nir_deref_instr *vderef = nir_build_deref_var(&b, vvar);
   nir_store_deref(&b, nir_build_deref_struct(&b, vderef, NIR_TENSOR_VIEW_CLIP_ROW_OFFSET),
                   nir_imm_int(&b, 0), 1);
   nir_store_deref(&b, nir_build_deref_struct(&b, vderef, NIR_TENSOR_VIEW_CLIP_ROW_SPAN),
                   nir_imm_int(&b, clip_row_span), 1);
   nir_store_deref(&b, nir_build_deref_struct(&b, vderef, NIR_TENSOR_VIEW_CLIP_COL_OFFSET),
                   nir_imm_int(&b, 0), 1);
   nir_store_deref(&b, nir_build_deref_struct(&b, vderef, NIR_TENSOR_VIEW_CLIP_COL_SPAN),
                   nir_imm_int(&b, 0xffffffffu), 1);

   struct nir_cmat_tensor_load tl_a = {
      .layout_clamp_mode = NIR_TENSOR_CLAMP_UNDEFINED,
   };
   nir_cmat_call_instr *la =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_tensor_load, NULL);
   la->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, ma)->def);
   la->params[1] = nir_src_for_ssa(&g_a->def);
   la->params[2] = nir_src_for_ssa(&lay_a->def);
   la->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   la->params[4] = nir_src_for_ssa(&nir_build_deref_var(&b, ca)->def);
   nir_cmat_call_set_tensor_load_info(la, tl_a);
   nir_cmat_call_set_cmat_desc(la, da);
   nir_builder_instr_insert(&b, &la->instr);

   struct nir_cmat_tensor_load tl_b = {
      .layout_clamp_mode = NIR_TENSOR_CLAMP_UNDEFINED,
      .tensor_view = 1,
      .view_has_dims = 0,
      .view_permutations = { 1, 0, 0, 0, 0 },
   };
   nir_cmat_call_instr *lb =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_tensor_load, NULL);
   lb->params[0] = nir_src_for_ssa(&nir_build_deref_var(&b, mb)->def);
   lb->params[1] = nir_src_for_ssa(&g_b->def);
   lb->params[2] = nir_src_for_ssa(&lay_b->def);
   lb->params[3] = nir_src_for_ssa(&vderef->def);
   lb->params[4] = nir_src_for_ssa(&nir_build_deref_var(&b, cb)->def);
   nir_cmat_call_set_tensor_load_info(lb, tl_b);
   nir_cmat_call_set_cmat_desc(lb, db);
   nir_builder_instr_insert(&b, &lb->instr);

   nir_cmat_muladd(&b, &nir_build_deref_var(&b, mc)->def,
                   &nir_build_deref_var(&b, ma)->def,
                   &nir_build_deref_var(&b, mb)->def,
                   &nir_build_deref_var(&b, mc)->def);

   nir_cmat_call_instr *st =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_tensor_store, NULL);
   st->params[0] = nir_src_for_ssa(&g_d->def);
   st->params[1] = nir_src_for_ssa(&nir_build_deref_var(&b, mc)->def);
   st->params[2] = nir_src_for_ssa(&lay_d->def);
   st->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   nir_cmat_call_set_tensor_load_info(st, tl_a);
   nir_cmat_call_set_cmat_desc(st, dc);
   nir_builder_instr_insert(&b, &st->instr);

   lower_and_compile_compute(b.shader, NULL, NULL, NULL, NULL, NULL);

   unsigned if_blocks = 0, divmod_count = 0;
   nir_foreach_block(block, impl) {
      for (nir_cf_node *cf = block->cf_node.parent; cf; cf = cf->parent) {
         if (cf->type == nir_cf_node_if) {
            if_blocks++;
            break;
         }
      }
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_op op = nir_instr_as_alu(instr)->op;
         if (op == nir_op_udiv || op == nir_op_umod)
            divmod_count++;
      }
   }
   CHECK(count_intrinsics(b.shader, nir_intrinsic_cmat_muladd_agx) == 32u);
   *out_if_blocks = if_blocks;
   *out_divmod = divmod_count;
   ralloc_free(b.shader);
}

static void
test_cm2_unclipped_2d_tensor_view_fast_path(void)
{
   unsigned unclipped_ifs = 0, unclipped_divmod = 0;
   unsigned clipped_ifs = 0, clipped_divmod = 0;
   run_cm2_2d_tensor_view_case(0xffffffffu, &unclipped_ifs, &unclipped_divmod);
   run_cm2_2d_tensor_view_case(8u, &clipped_ifs, &clipped_divmod);
   CHECK(unclipped_divmod == 0);
   CHECK(unclipped_ifs < clipped_ifs);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_f16_packed_loop_aligned_row_major();
   test_f16_unaligned_odd_stride_row_major();
   test_packed_bf16_and_element_ops();
   test_col_major_b_shared_reload_dedup();
   test_16x16x16_coopmat_lowering();
   test_coopmat_properties_order();
   test_cm2_get_coordinate_and_transpose();
   test_cm2_per_element_op_and_extra_cmat();
   test_cm2_reduce_row_col_and_2x2();
   test_cm2_wg_muladd_multi_k_and_sizes();
   test_cm2_wg_excess_subgroup_store_guard_and_tensor_io();
   test_cm2_wg_multi_muladd_type_reuse();
   test_cm2_flash_attn_shaped_shared_budget();
   test_cm2_flexible_dimensions_properties();
   test_cm2_wg_cooperative_ab_staging();
   test_cm2_tensor_clamp_uint_max_dim();
   test_cm2_wg_wide_convert_col_strip();
   test_cm2_unclipped_2d_tensor_view_fast_path();

   glsl_type_singleton_decref();
   puts("Apple9 cooperative matrix lowering: pass");
   return 0;
}
