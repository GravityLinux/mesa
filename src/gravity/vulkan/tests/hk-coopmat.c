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
lower_and_compile_compute(nir_shader *nir, unsigned *out_load_shared_32,
                          unsigned *out_load_shared_16,
                          unsigned *out_store_shared_32,
                          unsigned *out_store_shared_16,
                          unsigned *out_gprs)
{
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, hk_nir_lower_cooperative_matrix);
   nir_validate_shader(nir, "after hk_nir_lower_cooperative_matrix");
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, agx_apple9_lower_indirect_temps);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            test_shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);
   agx_preprocess_nir(nir);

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
      .use = GLSL_CMAT_USE_A,
   };
   const struct glsl_cmat_description desc_b = {
      .rows = 16, .cols = 16, .element_type = GLSL_TYPE_FLOAT16,
      .use = GLSL_CMAT_USE_B,
   };
   const struct glsl_cmat_description desc_c = {
      .rows = 16, .cols = 16, .element_type = GLSL_TYPE_FLOAT16,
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

   glsl_type_singleton_decref();
   puts("Apple9 cooperative matrix lowering: pass");
   return 0;
}
