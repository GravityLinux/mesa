/* SPDX-License-Identifier: MIT
 * Verify Apple9 L1I loop-unroll prioritization and bounded indirect-temp
 * scratch lowering:
 *  1. Outer tile loops wrapping inner indirect-local loops are capped before
 *     starving inner/epilogue accumulator loops.
 *  2. Nested indirect-local loops exceeding the 4,096-insn cap roll the outer
 *     loop first while keeping inner/epilogue loops unrolled in SSA.
 *  3. Small indirect loops over non-scratch variables are not capped when
 *     leaving them rolled would emit a larger if-else tree.
 *  4. Regression guards for force_unroll / oversized indirect / child_added /
 *     loop-invariant indirect derefs.
 *  5. Bounded scratch vs if-else thresholds for 128 B / 256 B / wide-element /
 *     small / cumulative indirect function_temp arrays, plus end-to-end Apple9
 *     compute compilation verifying 128 B scratch is not re-expanded.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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

static unsigned
cf_list_loop_count(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += cf_list_loop_count(&nif->then_list);
         n += cf_list_loop_count(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += 1u + cf_list_loop_count(&loop->body);
      }
   }
   return n;
}

static unsigned
shader_loop_count(nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir)
      n += cf_list_loop_count(&impl->body);
   return n;
}

static unsigned
cf_list_if_count(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += 1u + cf_list_if_count(&nif->then_list) +
              cf_list_if_count(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += cf_list_if_count(&loop->body);
      }
   }
   return n;
}

static unsigned
shader_if_count(nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir)
      n += cf_list_if_count(&impl->body);
   return n;
}

static nir_loop *
cf_list_nth_loop(struct exec_list *cf_list, unsigned *rem)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_loop *found = cf_list_nth_loop(&nif->then_list, rem);
         if (found)
            return found;
         found = cf_list_nth_loop(&nif->else_list, rem);
         if (found)
            return found;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (*rem == 0)
            return loop;
         (*rem)--;
         nir_loop *found = cf_list_nth_loop(&loop->body, rem);
         if (found)
            return found;
      }
   }
   return NULL;
}

static nir_loop *
shader_nth_loop(nir_shader *nir, unsigned idx)
{
   nir_foreach_function_impl(impl, nir) {
      nir_loop *found = cf_list_nth_loop(&impl->body, &idx);
      if (found)
         return found;
   }
   return NULL;
}

static unsigned
count_intrinsics(nir_shader *nir, nir_intrinsic_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               count++;
         }
      }
   }
   return count;
}

static nir_def *
imm_f16vec2(nir_builder *b, float x, float y)
{
   return nir_vec2(b, nir_imm_float16(b, x), nir_imm_float16(b, y));
}

static nir_def *
imm_f16vec4(nir_builder *b, float x, float y, float z, float w)
{
   return nir_vec4(b, nir_imm_float16(b, x), nir_imm_float16(b, y),
                   nir_imm_float16(b, z), nir_imm_float16(b, w));
}

static void
run_early_unroll_loop(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, hk_apple9_opt_loop_unroll);
   } while (progress);
}

/* Case 1: Outer [[unroll]] tile loop (BK) wrapping inner indirect-local array
 * loops over a 256 B accumulator (f16vec2 sums[64]), preceded by a regular
 * staging loop and followed by an epilogue loop over sums[64].
 * The outer BK loop does not index sums[64] itself, so it must be capped at
 * the regular L1I budget while every inner/epilogue sums[64] loop unrolls
 * cleanly and promotes sums[64] completely to SSA with zero scratch. */
static void
test_outer_tile_loop_capped_inner_indirect_unrolled(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_outer_tile_inner_indirect");
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   const struct glsl_type *f16v2 = glsl_vector_type(GLSL_TYPE_FLOAT16, 2);
   nir_variable *sums =
      nir_local_variable_create(impl, glsl_array_type(f16v2, 64, 0), "sums");
   nir_variable *init_i = nir_local_variable_create(impl, glsl_uint_type(), "init_i");
   nir_variable *stage_i = nir_local_variable_create(impl, glsl_uint_type(), "stage_i");
   nir_variable *bk_k = nir_local_variable_create(impl, glsl_uint_type(), "bk_k");
   nir_variable *row_i = nir_local_variable_create(impl, glsl_uint_type(), "row_i");
   nir_variable *col_j = nir_local_variable_create(impl, glsl_uint_type(), "col_j");
   nir_variable *epi_i = nir_local_variable_create(impl, glsl_uint_type(), "epi_i");
   nir_variable *stage_acc =
      nir_local_variable_create(impl, glsl_vec4_type(), "stage_acc");

   nir_def *handle = nir_imm_int(&b, 0);
   nir_store_var(&b, stage_acc, nir_imm_vec4(&b, 0, 0, 0, 0), 0xf);

   /* Init sums[0..63] = 0 */
   nir_store_var(&b, init_i, nir_imm_int(&b, 0), 1);
   nir_loop *l_init = nir_push_loop(&b);
   l_init->control = nir_loop_control_unroll;
   {
      nir_def *i = nir_load_var(&b, init_i);
      nir_break_if(&b, nir_uge_imm(&b, i, 64));
      nir_store_array_var(&b, sums, i, imm_f16vec2(&b, 0.0f, 0.0f), 0x3);
      nir_store_var(&b, init_i, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   /* Preceding regular loop (no local indirects, ~1,100 est insns) that used
    * to steal from the shared indirect budget before reaching inner loops. */
   nir_store_var(&b, stage_i, nir_imm_int(&b, 0), 1);
   nir_loop *l_stage = nir_push_loop(&b);
   l_stage->control = nir_loop_control_unroll;
   {
      nir_def *s = nir_load_var(&b, stage_i);
      nir_break_if(&b, nir_uge_imm(&b, s, 20));
      nir_def *acc = nir_load_var(&b, stage_acc);
      for (unsigned t = 0; t < 2; t++) {
         nir_def *coord = nir_vec4(&b, s, nir_imm_int(&b, t),
                                   nir_imm_int(&b, 0), nir_imm_int(&b, 0));
         nir_def *px = nir_bindless_image_load(
            &b, 4, 32, handle, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
            .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
         acc = nir_fadd(&b, acc, px);
      }
      nir_store_var(&b, stage_acc, acc, 0xf);
      nir_store_var(&b, stage_i, nir_iadd_imm(&b, s, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   /* Outer [[unroll]] BK loop (trip_count = 4, does NOT index sums itself). */
   nir_store_var(&b, bk_k, nir_imm_int(&b, 0), 1);
   nir_loop *l_bk = nir_push_loop(&b);
   l_bk->control = nir_loop_control_unroll;
   {
      nir_def *k = nir_load_var(&b, bk_k);
      nir_break_if(&b, nir_uge_imm(&b, k, 4));

      /* Inner 8x8 MMA-like loop indexing sums[i*8 + j]. */
      nir_store_var(&b, row_i, nir_imm_int(&b, 0), 1);
      nir_loop *l_i = nir_push_loop(&b);
      l_i->control = nir_loop_control_unroll;
      {
         nir_def *i = nir_load_var(&b, row_i);
         nir_break_if(&b, nir_uge_imm(&b, i, 8));

         nir_store_var(&b, col_j, nir_imm_int(&b, 0), 1);
         nir_loop *l_j = nir_push_loop(&b);
         l_j->control = nir_loop_control_unroll;
         {
            nir_def *j = nir_load_var(&b, col_j);
            nir_break_if(&b, nir_uge_imm(&b, j, 8));
            nir_def *idx = nir_iadd(&b, nir_imul_imm(&b, i, 8), j);
            nir_def *a = nir_f2f16(&b, nir_u2f32(&b, nir_iadd(&b, k, i)));
            nir_def *bv = nir_f2f16(&b, nir_u2f32(&b, nir_iadd(&b, k, j)));
            nir_def *cur = nir_load_array_var(&b, sums, idx);
            nir_def *upd = nir_ffma(&b, nir_vec2(&b, a, a), nir_vec2(&b, bv, bv), cur);
            nir_store_array_var(&b, sums, idx, upd, 0x3);
            nir_store_var(&b, col_j, nir_iadd_imm(&b, j, 1), 1);
         }
         nir_pop_loop(&b, NULL);
         nir_store_var(&b, row_i, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, NULL);
      nir_store_var(&b, bk_k, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   /* Epilogue storing sums[0..63] to global memory. */
   nir_store_var(&b, epi_i, nir_imm_int(&b, 0), 1);
   nir_loop *l_epi = nir_push_loop(&b);
   l_epi->control = nir_loop_control_unroll;
   {
      nir_def *i = nir_load_var(&b, epi_i);
      nir_break_if(&b, nir_uge_imm(&b, i, 64));
      nir_def *val = nir_load_array_var(&b, sums, i);
      nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x80000),
                               nir_u2u64(&b, nir_imul_imm(&b, i, 4)));
      nir_store_global(&b, val, addr, .write_mask = 0x3, .align_mul = 4);
      nir_store_var(&b, epi_i, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, stage_acc), nir_imm_int64(&b, 0x90000),
                    .write_mask = 0xf, .align_mul = 4);

   run_early_unroll_loop(b.shader);
   NIR_PASS(_, b.shader, agx_apple9_lower_indirect_temps);
   NIR_PASS(_, b.shader, nir_opt_dce);
   NIR_PASS(_, b.shader, nir_remove_dead_variables, nir_var_function_temp, NULL);

   /* Both regular loops (stage + outer BK) may stay rolled; ALL sums[64] loops
    * (init, i, j, epilogue) must have unrolled so sums[64] promoted 100% to SSA
    * with zero scratch and zero if-else trees. */
   CHECK(b.shader->scratch_size == 0);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_load_scratch) == 0);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_store_scratch) == 0);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_load_deref) == 0);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_store_deref) == 0);
   /* Outer BK loop (the last surviving loop) must stay rolled. */
   CHECK(shader_loop_count(b.shader) >= 1);
   nir_loop *last = shader_nth_loop(b.shader, shader_loop_count(b.shader) - 1);
   CHECK(last && last->control == nir_loop_control_dont_unroll);

   ralloc_free(b.shader);
}

/* Case 2: Nested indirect-local loops exceeding the 4,096-insn cap (modeled on
 * scalar flash attention): outer c=0..7 indexes Sf[32] (128 B) and wraps inner
 * d=0..3, r=0..3 indexing Of[16] (f16vec4, 128 B), followed by an epilogue
 * loop over Of[16]. Inner d/r and epilogue must unroll (promoting Of[16] to
 * SSA), while only outer c is capped and Sf[32] lowers cleanly to scratch
 * (zero if-else explosion). */
static void
test_nested_indirect_budget_prioritizes_inner_over_outer(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_nested_indirect_priority");
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   const struct glsl_type *f16v4 = glsl_vector_type(GLSL_TYPE_FLOAT16, 4);
   nir_variable *Of =
      nir_local_variable_create(impl, glsl_array_type(f16v4, 16, 0), "Of");
   nir_variable *Sf = nir_local_variable_create(
      impl, glsl_array_type(glsl_float_type(), 32, 0), "Sf");
   nir_variable *ci = nir_local_variable_create(impl, glsl_uint_type(), "ci");
   nir_variable *di = nir_local_variable_create(impl, glsl_uint_type(), "di");
   nir_variable *ri = nir_local_variable_create(impl, glsl_uint_type(), "ri");
   nir_variable *ei = nir_local_variable_create(impl, glsl_uint_type(), "ei");

   nir_def *handle = nir_imm_int(&b, 0);

   /* Initialize Of[0..15] and Sf[0..31] */
   nir_store_var(&b, ei, nir_imm_int(&b, 0), 1);
   nir_loop *l_init_o = nir_push_loop(&b);
   l_init_o->control = nir_loop_control_unroll;
   {
      nir_def *i = nir_load_var(&b, ei);
      nir_break_if(&b, nir_uge_imm(&b, i, 16));
      nir_store_array_var(&b, Of, i, imm_f16vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);
      nir_store_var(&b, ei, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_var(&b, ei, nir_imm_int(&b, 0), 1);
   nir_loop *l_init_s = nir_push_loop(&b);
   l_init_s->control = nir_loop_control_unroll;
   {
      nir_def *i = nir_load_var(&b, ei);
      nir_break_if(&b, nir_uge_imm(&b, i, 32));
      nir_store_array_var(&b, Sf, i, nir_u2f32(&b, i), 1);
      nir_store_var(&b, ei, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   /* Outer c=0..7 (indirect on Sf[c*4 + r], heavy body -> total > 4,096 if
    * unrolled) wrapping inner d=0..3, r=0..3 (indirect on Of[r*4 + d]). */
   nir_store_var(&b, ci, nir_imm_int(&b, 0), 1);
   nir_loop *l_c = nir_push_loop(&b);
   l_c->control = nir_loop_control_unroll;
   {
      nir_def *c = nir_load_var(&b, ci);
      nir_break_if(&b, nir_uge_imm(&b, c, 8));

      nir_store_var(&b, di, nir_imm_int(&b, 0), 1);
      nir_loop *l_d = nir_push_loop(&b);
      l_d->control = nir_loop_control_unroll;
      {
         nir_def *d = nir_load_var(&b, di);
         nir_break_if(&b, nir_uge_imm(&b, d, 4));
         /* Heavy image loads so unrolling d (4x) fits (~500 insns), while
          * unrolling outer c on top (8x * ~600 = ~4,800) exceeds 4,096. */
         nir_def *v = nir_imm_vec4(&b, 0, 0, 0, 0);
         for (unsigned k = 0; k < 5; k++) {
            nir_def *coord = nir_vec4(&b, c, d, nir_imm_int(&b, k),
                                      nir_imm_int(&b, 0));
            nir_def *px = nir_bindless_image_load(
               &b, 4, 32, handle, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
               .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
            v = nir_fadd(&b, v, px);
         }
         nir_def *v16 = nir_f2f16(&b, v);

         nir_store_var(&b, ri, nir_imm_int(&b, 0), 1);
         nir_loop *l_r = nir_push_loop(&b);
         l_r->control = nir_loop_control_unroll;
         {
            nir_def *r = nir_load_var(&b, ri);
            nir_break_if(&b, nir_uge_imm(&b, r, 4));
            nir_def *s_idx = nir_iadd(&b, nir_imul_imm(&b, c, 4), r);
            nir_def *o_idx = nir_iadd(&b, nir_imul_imm(&b, r, 4), d);
            nir_def *w = nir_f2f16(&b, nir_load_array_var(&b, Sf, s_idx));
            nir_def *cur = nir_load_array_var(&b, Of, o_idx);
            nir_def *upd = nir_ffma(&b, nir_replicate(&b, w, 4), v16, cur);
            nir_store_array_var(&b, Of, o_idx, upd, 0xf);
            nir_store_var(&b, ri, nir_iadd_imm(&b, r, 1), 1);
         }
         nir_pop_loop(&b, NULL);
         nir_store_var(&b, di, nir_iadd_imm(&b, d, 1), 1);
      }
      nir_pop_loop(&b, NULL);
      nir_store_var(&b, ci, nir_iadd_imm(&b, c, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   /* Epilogue storing Of[0..15] to global memory. */
   nir_store_var(&b, ei, nir_imm_int(&b, 0), 1);
   nir_loop *l_epi = nir_push_loop(&b);
   l_epi->control = nir_loop_control_unroll;
   {
      nir_def *i = nir_load_var(&b, ei);
      nir_break_if(&b, nir_uge_imm(&b, i, 16));
      nir_def *val = nir_load_array_var(&b, Of, i);
      nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x80000),
                               nir_u2u64(&b, nir_imul_imm(&b, i, 8)));
      nir_store_global(&b, val, addr, .write_mask = 0xf, .align_mul = 8);
      nir_store_var(&b, ei, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   run_early_unroll_loop(b.shader);
   NIR_PASS(_, b.shader, agx_apple9_lower_indirect_temps);
   NIR_PASS(_, b.shader, nir_opt_dead_cf);
   NIR_PASS(_, b.shader, nir_opt_dce);
   NIR_PASS(_, b.shader, nir_remove_dead_variables, nir_var_function_temp, NULL);

   /* Only outer c stays rolled (1 loop with its 1 break_if); inner d, r, init,
    * and epilogue all unrolled so Of[16] promoted to SSA and ONLY Sf[32]
    * (128 B) lowered to scratch with zero if-else trees. */
   CHECK(shader_loop_count(b.shader) == 1);
   CHECK(shader_if_count(b.shader) == 1);
   CHECK(b.shader->scratch_size == 128);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_load_scratch) > 0);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_store_scratch) > 0);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_load_deref) == 0);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_store_deref) == 0);

   ralloc_free(b.shader);
}

/* Case 3: A tiny loop over a small register-resident local array (float a[4],
 * 16 B, will NOT lower to scratch) must not be marked dont_unroll when leaving
 * it rolled would emit a larger if-else tree, even after budget is full. */
static void
test_non_scratch_small_indirect_avoids_if_else_blowup(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_avoid_if_else_blowup");
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   nir_variable *small_arr = nir_local_variable_create(
      impl, glsl_array_type(glsl_float_type(), 4, 0), "small_arr");
   nir_variable *ri = nir_local_variable_create(impl, glsl_uint_type(), "ri");
   nir_def *handle = nir_imm_int(&b, 0);

   /* Pad base shader past 4,096 estimated instructions (180 * 24 = 4,320). */
   nir_def *pad = nir_imm_vec4(&b, 0, 0, 0, 0);
   for (unsigned k = 0; k < 180; k++) {
      nir_def *coord = nir_vec4(&b, nir_imm_int(&b, k), nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), nir_imm_int(&b, 0));
      nir_def *px = nir_bindless_image_load(
         &b, 4, 32, handle, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
      pad = nir_fadd(&b, pad, px);
   }

   /* Tiny loop indexing float small_arr[4] (added ~9 <= if_else_penalty ~12). */
   nir_store_var(&b, ri, nir_imm_int(&b, 0), 1);
   nir_loop *l_small = nir_push_loop(&b);
   l_small->control = nir_loop_control_unroll;
   {
      nir_def *r = nir_load_var(&b, ri);
      nir_break_if(&b, nir_uge_imm(&b, r, 4));
      nir_store_array_var(&b, small_arr, r,
                          nir_fadd(&b, nir_channel(&b, pad, 0), nir_u2f32(&b, r)),
                          1);
      nir_store_var(&b, ri, nir_iadd_imm(&b, r, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *res = nir_fadd(&b, nir_load_array_var_imm(&b, small_arr, 0),
                           nir_load_array_var_imm(&b, small_arr, 3));
   nir_store_global(&b, res, nir_imm_int64(&b, 0x80000),
                    .write_mask = 1, .align_mul = 4);

   run_early_unroll_loop(b.shader);
   NIR_PASS(_, b.shader, nir_opt_dead_cf);
   CHECK(shader_loop_count(b.shader) == 0);
   CHECK(shader_if_count(b.shader) == 0);

   ralloc_free(b.shader);
}

/* Case 4: Preserve all 01daab42841 L1I cap guarantees:
 *  (a) [[unroll]] with indirect shader_temp (not local) stays capped at 1,800.
 *  (b) Single pathological indirect function_temp loop (> 4,096) stays capped.
 *  (c) Nested regular loops account for child_added so outer caps and sibling
 *      unrolls in the first call.
 *  (d) Heavy loop with a loop-invariant indirect local deref (arr[ubo_idx])
 *      stays capped at 1,800 instead of inheriting the 4,096 budget. */
static void
test_l1i_cap_regression_guards(void)
{
   /* (a) shader_temp indirect loop stays capped at 1,800. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_force_unroll_l1i_cap");
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_variable *idx = nir_local_variable_create(impl, glsl_uint_type(), "i");
      nir_variable *acc = nir_local_variable_create(impl, glsl_vec4_type(), "acc");
      nir_variable *sh_arr = nir_variable_create(
         b.shader, nir_var_shader_temp, glsl_array_type(glsl_vec4_type(), 27, 0),
         "sh_arr");
      nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, acc, nir_imm_vec4(&b, 0, 0, 0, 0), 0xf);
      nir_def *handle = nir_imm_int(&b, 0);
      nir_loop *loop = nir_push_loop(&b);
      loop->control = nir_loop_control_unroll;
      {
         nir_def *i = nir_load_var(&b, idx);
         nir_break_if(&b, nir_uge_imm(&b, i, 27));
         nir_def *sum = nir_load_var(&b, acc);
         for (unsigned k = 0; k < 3; k++) {
            nir_def *coord = nir_vec4(&b, i, nir_imm_int(&b, k),
                                      nir_imm_int(&b, 0), nir_imm_int(&b, 0));
            nir_def *px = nir_bindless_image_load(
               &b, 4, 32, handle, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
               .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
            sum = nir_fadd(&b, sum, px);
         }
         nir_store_array_var(&b, sh_arr, i, sum, 0xf);
         nir_store_var(&b, acc, sum, 0xf);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, NULL);
      nir_store_global(&b, nir_load_array_var_imm(&b, sh_arr, 5),
                       nir_imm_int64(&b, 0x80000), .write_mask = 0xf,
                       .align_mul = 4);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(shader_loop_count(b.shader) == 1);
      CHECK(hk_apple9_opt_loop_unroll(b.shader));
      CHECK(shader_loop_count(b.shader) == 1);
      nir_loop *surviving = shader_nth_loop(b.shader, 0);
      CHECK(surviving && surviving->control == nir_loop_control_dont_unroll);
      CHECK(!hk_apple9_opt_loop_unroll(b.shader));
      ralloc_free(b.shader);
   }

   /* (b) Pathological indirect function_temp loop (> 4,096) stays capped. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_indirect_huge_capped");
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_variable *idx = nir_local_variable_create(impl, glsl_uint_type(), "i");
      nir_variable *arr = nir_local_variable_create(
         impl, glsl_array_type(glsl_vec4_type(), 32, 0), "arr");
      nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);
      nir_def *handle = nir_imm_int(&b, 0);
      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, idx);
         nir_break_if(&b, nir_uge_imm(&b, i, 32));
         nir_def *sum = nir_imm_vec4(&b, 0, 0, 0, 0);
         for (unsigned k = 0; k < 6; k++) {
            nir_def *coord = nir_vec4(&b, i, nir_imm_int(&b, k),
                                      nir_imm_int(&b, 0), nir_imm_int(&b, 0));
            nir_def *px = nir_bindless_image_load(
               &b, 4, 32, handle, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
               .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
            sum = nir_fadd(&b, sum, px);
         }
         nir_store_array_var(&b, arr, i, sum, 0xf);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, NULL);
      nir_store_global(&b, nir_load_array_var_imm(&b, arr, 5),
                       nir_imm_int64(&b, 0x80000), .write_mask = 0xf,
                       .align_mul = 4);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(shader_loop_count(b.shader) == 1);
      CHECK(hk_apple9_opt_loop_unroll(b.shader));
      CHECK(shader_loop_count(b.shader) == 1);
      CHECK(!hk_apple9_opt_loop_unroll(b.shader));
      ralloc_free(b.shader);
   }

   /* (c) Nested regular loops + sibling loop (child_added accounting). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_nested_loop_l1i_cap");
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_variable *oi = nir_local_variable_create(impl, glsl_uint_type(), "oi");
      nir_variable *ii = nir_local_variable_create(impl, glsl_uint_type(), "ii");
      nir_variable *si = nir_local_variable_create(impl, glsl_uint_type(), "si");
      nir_variable *acc = nir_local_variable_create(impl, glsl_vec4_type(), "acc");
      nir_store_var(&b, oi, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, acc, nir_imm_vec4(&b, 0, 0, 0, 0), 0xf);
      nir_def *handle = nir_imm_int(&b, 0);
      nir_push_loop(&b);
      {
         nir_def *o = nir_load_var(&b, oi);
         nir_break_if(&b, nir_uge_imm(&b, o, 8));
         nir_store_var(&b, ii, nir_imm_int(&b, 0), 1);
         nir_push_loop(&b);
         {
            nir_def *j = nir_load_var(&b, ii);
            nir_break_if(&b, nir_uge_imm(&b, j, 16));
            nir_def *coord = nir_vec4(&b, o, j, nir_imm_int(&b, 0),
                                      nir_imm_int(&b, 0));
            nir_def *px = nir_bindless_image_load(
               &b, 4, 32, handle, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
               .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
            nir_store_var(&b, acc, nir_fadd(&b, nir_load_var(&b, acc), px), 0xf);
            nir_store_var(&b, ii, nir_iadd_imm(&b, j, 1), 1);
         }
         nir_pop_loop(&b, NULL);
         nir_def *pad_coord = nir_vec4(&b, o, nir_imm_int(&b, 99),
                                       nir_imm_int(&b, 0), nir_imm_int(&b, 0));
         nir_def *pad_px = nir_bindless_image_load(
            &b, 4, 32, handle, pad_coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
            .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
         nir_store_var(&b, acc, nir_fadd(&b, nir_load_var(&b, acc), pad_px), 0xf);
         nir_store_var(&b, oi, nir_iadd_imm(&b, o, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      nir_store_var(&b, si, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      {
         nir_def *s = nir_load_var(&b, si);
         nir_break_if(&b, nir_uge_imm(&b, s, 20));
         nir_def *c0 = nir_vec4(&b, s, nir_imm_int(&b, 1),
                                nir_imm_int(&b, 0), nir_imm_int(&b, 0));
         nir_def *c1 = nir_vec4(&b, s, nir_imm_int(&b, 2),
                                nir_imm_int(&b, 0), nir_imm_int(&b, 0));
         nir_def *p0 = nir_bindless_image_load(
            &b, 4, 32, handle, c0, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
            .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
         nir_def *p1 = nir_bindless_image_load(
            &b, 4, 32, handle, c1, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
            .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
         nir_store_var(&b, acc, nir_fadd(&b, nir_load_var(&b, acc),
                                         nir_fadd(&b, p0, p1)), 0xf);
         nir_store_var(&b, si, nir_iadd_imm(&b, s, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      nir_store_global(&b, nir_load_var(&b, acc), nir_imm_int64(&b, 0x80000),
                       .write_mask = 0xf, .align_mul = 4);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(shader_loop_count(b.shader) == 3);
      CHECK(hk_apple9_opt_loop_unroll(b.shader));
      CHECK(shader_loop_count(b.shader) == 1);
      CHECK(!hk_apple9_opt_loop_unroll(b.shader));
      CHECK(shader_loop_count(b.shader) == 1);
      ralloc_free(b.shader);
   }

   /* (d) Loop-invariant indirect local deref (arr[ubo_idx]) does NOT grant the
    *     4,096 indirect budget: loop stays capped at 1,800. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_invariant_indirect_cap");
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_variable *idx = nir_local_variable_create(impl, glsl_uint_type(), "i");
      nir_variable *arr = nir_local_variable_create(
         impl, glsl_array_type(glsl_vec4_type(), 16, 0), "arr");
      nir_def *dyn_idx = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                      nir_imm_int(&b, 0), .align_mul = 4,
                                      .range_base = 0, .range = 4);
      nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);
      nir_def *handle = nir_imm_int(&b, 0);
      nir_loop *loop = nir_push_loop(&b);
      loop->control = nir_loop_control_unroll;
      {
         nir_def *i = nir_load_var(&b, idx);
         nir_break_if(&b, nir_uge_imm(&b, i, 27));
         nir_def *sum = nir_load_array_var(&b, arr, dyn_idx);
         for (unsigned k = 0; k < 3; k++) {
            nir_def *coord = nir_vec4(&b, i, nir_imm_int(&b, k),
                                      nir_imm_int(&b, 0), nir_imm_int(&b, 0));
            nir_def *px = nir_bindless_image_load(
               &b, 4, 32, handle, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
               .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
            sum = nir_fadd(&b, sum, px);
         }
         nir_store_array_var(&b, arr, dyn_idx, sum, 0xf);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, NULL);
      nir_store_global(&b, nir_load_array_var_imm(&b, arr, 0),
                       nir_imm_int64(&b, 0x80000), .write_mask = 0xf,
                       .align_mul = 4);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(shader_loop_count(b.shader) == 1);
      CHECK(hk_apple9_opt_loop_unroll(b.shader));
      CHECK(shader_loop_count(b.shader) == 1);
      nir_loop *surviving = shader_nth_loop(b.shader, 0);
      CHECK(surviving && surviving->control == nir_loop_control_dont_unroll);
      ralloc_free(b.shader);
   }
}

/* Case 5: Direct tests of agx_apple9_lower_indirect_temps() covering 128 B
 * (f16vec4[4][4]), 256 B (f16vec2[64]), narrow-element 64 B (uint8_t[64]),
 * small register-resident (vec4[4]), and cumulative > 128 B arrays. */
static void
test_indirect_temp_scratch_thresholds(void)
{
   const struct glsl_type *f16v4 = glsl_vector_type(GLSL_TYPE_FLOAT16, 4);
   const struct glsl_type *f16v2 = glsl_vector_type(GLSL_TYPE_FLOAT16, 2);
   const struct glsl_type *u8_t = glsl_uint8_t_type();

   /* (a) 128 B f16vec4[4][4] -> scratch, 0 if-else trees. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_scratch_128b");
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_variable *arr = nir_local_variable_create(
         impl, glsl_array_type(glsl_array_type(f16v4, 4, 0), 4, 0), "Of");
      nir_def *r = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_def *d = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 4), .align_mul = 4, .range = 4);
      nir_deref_instr *ref = nir_build_deref_array(
         &b, nir_build_deref_array(&b, nir_build_deref_var(&b, arr), r), d);
      nir_store_deref(&b, ref, imm_f16vec4(&b, 1.0f, 2.0f, 3.0f, 4.0f), 0xf);
      nir_def *loaded = nir_load_deref(&b, ref);
      nir_store_global(&b, loaded, nir_imm_int64(&b, 0x80000),
                       .write_mask = 0xf, .align_mul = 8);

      CHECK(agx_apple9_lower_indirect_temps(b.shader));
      CHECK(b.shader->scratch_size >= 128);
      CHECK(shader_if_count(b.shader) == 0);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_scratch) == 1);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_store_scratch) == 1);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_deref) == 0);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_store_deref) == 0);
      ralloc_free(b.shader);
   }

   /* (b) 256 B f16vec2[64] -> scratch, 0 if-else trees. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_scratch_256b");
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_variable *arr = nir_local_variable_create(
         impl, glsl_array_type(f16v2, 64, 0), "sums");
      nir_def *idx = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_store_array_var(&b, arr, idx, imm_f16vec2(&b, 1.0f, 2.0f), 0x3);
      nir_def *loaded = nir_load_array_var(&b, arr, idx);
      nir_store_global(&b, loaded, nir_imm_int64(&b, 0x80000),
                       .write_mask = 0x3, .align_mul = 4);

      CHECK(agx_apple9_lower_indirect_temps(b.shader));
      CHECK(b.shader->scratch_size >= 256);
      CHECK(shader_if_count(b.shader) == 0);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_scratch) == 1);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_store_scratch) == 1);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_deref) == 0);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_store_deref) == 0);
      ralloc_free(b.shader);
   }

   /* (c) 64 B uint8_t[64] (64 elements > 16) -> scratch, 0 if-else trees. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_scratch_u8_64");
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_variable *arr = nir_local_variable_create(
         impl, glsl_array_type(u8_t, 64, 0), "lut");
      nir_def *idx = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_store_array_var(&b, arr, idx, nir_imm_intN_t(&b, 7, 8), 1);
      nir_def *loaded = nir_u2u32(&b, nir_load_array_var(&b, arr, idx));
      nir_store_global(&b, loaded, nir_imm_int64(&b, 0x80000),
                       .write_mask = 1, .align_mul = 4);

      CHECK(agx_apple9_lower_indirect_temps(b.shader));
      CHECK(b.shader->scratch_size >= 64);
      CHECK(shader_if_count(b.shader) == 0);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_scratch) == 1);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_store_scratch) == 1);
      ralloc_free(b.shader);
   }

   /* (d) Small 64 B vec4[4] (16 scalar elems) stays in registers (0 scratch). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_regs_vec4_4");
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_variable *arr = nir_local_variable_create(
         impl, glsl_array_type(glsl_vec4_type(), 4, 0), "m");
      nir_def *idx = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_store_array_var(&b, arr, idx, nir_imm_vec4(&b, 1, 2, 3, 4), 0xf);
      nir_def *loaded = nir_load_array_var(&b, arr, idx);
      nir_store_global(&b, loaded, nir_imm_int64(&b, 0x80000),
                       .write_mask = 0xf, .align_mul = 4);

      CHECK(agx_apple9_lower_indirect_temps(b.shader));
      CHECK(b.shader->scratch_size == 0);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_scratch) == 0);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_store_scratch) == 0);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_deref) == 0);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_store_deref) == 0);
      ralloc_free(b.shader);
   }

   /* (e) Cumulative cap: three 64 B vec4[4] arrays keep 128 B in regs and spill
    *     the third to scratch (64 B). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_regs_cumulative_cap");
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_def *idx = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_def *sum = nir_imm_vec4(&b, 0, 0, 0, 0);
      for (unsigned k = 0; k < 3; k++) {
         nir_variable *arr = nir_local_variable_create(
            impl, glsl_array_type(glsl_vec4_type(), 4, 0), "m");
         nir_store_array_var(&b, arr, idx, nir_imm_vec4(&b, k, k, k, k), 0xf);
         sum = nir_fadd(&b, sum, nir_load_array_var(&b, arr, idx));
      }
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x80000),
                       .write_mask = 0xf, .align_mul = 4);

      CHECK(agx_apple9_lower_indirect_temps(b.shader));
      CHECK(b.shader->scratch_size == 64);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_scratch) == 1);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_store_scratch) == 1);
      ralloc_free(b.shader);
   }
}

/* Case 6: End-to-end Apple9 compute compilation of un-unrolled 128 B and 256 B
 * indirect local arrays must preserve scratch lowering (without un-lowering
 * 128 B scratch back into an if-else tree) and emit compact machine code. */
static void
test_apple9_compute_preserves_scratch(void)
{
   const struct glsl_type *f16v4 = glsl_vector_type(GLSL_TYPE_FLOAT16, 4);
   const struct glsl_type *f16v2 = glsl_vector_type(GLSL_TYPE_FLOAT16, 2);

   for (unsigned variant = 0; variant < 2; variant++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options,
         variant == 0 ? "cs_e2e_128b_scratch" : "cs_e2e_256b_scratch");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *idx = nir_iand_imm(&b, gid, variant == 0 ? 15 : 63);
      nir_def *addr = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 0), .align_mul = 8,
                                   .range = 8);
      if (variant == 0) {
         nir_variable *arr = nir_local_variable_create(
            impl, glsl_array_type(f16v4, 16, 0), "Of");
         nir_store_array_var(&b, arr, idx, imm_f16vec4(&b, 1.0f, 2.0f, 3.0f, 4.0f), 0xf);
         nir_def *val = nir_f2f32(&b, nir_load_array_var(&b, arr, idx));
         nir_store_global(&b, val, addr, .write_mask = 0xf, .align_mul = 16);
      } else {
         nir_variable *arr = nir_local_variable_create(
            impl, glsl_array_type(f16v2, 64, 0), "sums");
         nir_store_array_var(&b, arr, idx, imm_f16vec2(&b, 1.0f, 2.0f), 0x3);
         nir_def *val = nir_f2f32(&b, nir_load_array_var(&b, arr, idx));
         nir_store_global(&b, val, addr, .write_mask = 0x3, .align_mul = 8);
      }

      NIR_PASS(_, b.shader, agx_apple9_lower_indirect_temps);
      CHECK(b.shader->scratch_size >= (variant == 0 ? 128u : 256u));

      struct agx_shader_part part = {0};
      struct agx_apple9_compute_profile profile = {0};
      const char *reason = NULL;
      bool ok = agx_compile_apple9_tiny(b.shader, &part, &profile, &reason);
      CHECK(ok);
      CHECK(part.info.scratch_size >= (variant == 0 ? 128u : 256u));
      /* Compact scratch load/store shader: well under 2 KiB (an un-lowered
       * 16/64-way if-else tree would blow up to many KiB). */
      CHECK(part.info.main_size > 0 && part.info.main_size < 2048);

      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Case 7: A 128 B accumulator (vec2[16]) whose hot-loop accesses are entirely
 * constant-indexed and whose only dynamic derefs are cold read-only selects in
 * a separate rolled epilogue stays in registers (scratch=0, 0 spills). Moving
 * a dynamic read into the hot loop or adding a dynamic write demotes it back
 * to 128 B scratch. */
static void
test_hot_static_cold_ro_accumulator_stays_in_regs(void)
{
   for (unsigned mode = 0; mode < 3; mode++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &apple9_nir_options,
         mode == 0 ? "cs_hot_static_cold_ro" :
         mode == 1 ? "cs_hot_dyn_read_scratch" : "cs_cold_dyn_write_scratch");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

      nir_variable *sums = nir_local_variable_create(
         impl, glsl_array_type(glsl_vec2_type(), 16, 0), "sums");
      nir_variable *k_var = nir_local_variable_create(impl, glsl_uint_type(), "k");
      nir_variable *e_var = nir_local_variable_create(impl, glsl_uint_type(), "e");

      nir_def *k_lim = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                    nir_imm_int(&b, 0), .align_mul = 4, .range = 4);
      nir_def *addr = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 8), .align_mul = 8, .range = 8);

      for (unsigned i = 0; i < 16; i++)
         nir_store_array_var_imm(&b, sums, i, nir_imm_vec2(&b, 0.0f, 0.0f), 0x3);

      /* Hot rolled loop with 16 constant-indexed updates. */
      nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);
      nir_loop *l_hot = nir_push_loop(&b);
      l_hot->control = nir_loop_control_dont_unroll;
      {
         nir_def *k = nir_load_var(&b, k_var);
         nir_break_if(&b, nir_uge(&b, k, k_lim));
         nir_def *kf = nir_u2f32(&b, k);
         nir_def *extra = nir_imm_vec2(&b, 1.0f, 1.0f);
         if (mode == 1)
            extra = nir_load_array_var(&b, sums, nir_iand_imm(&b, k, 15));
         for (unsigned i = 0; i < 16; i++) {
            nir_def *cur = nir_load_array_var_imm(&b, sums, i);
            nir_def *upd = nir_fadd(&b, cur,
                                    nir_fmul(&b, nir_vec2(&b, kf, kf), extra));
            nir_store_array_var_imm(&b, sums, i, upd, 0x3);
         }
         nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      /* Cold rolled epilogue with dynamic index. */
      nir_store_var(&b, e_var, nir_imm_int(&b, 0), 1);
      nir_loop *l_epi = nir_push_loop(&b);
      l_epi->control = nir_loop_control_dont_unroll;
      {
         nir_def *e = nir_load_var(&b, e_var);
         nir_break_if(&b, nir_uge_imm(&b, e, 16));
         if (mode == 2)
            nir_store_array_var(&b, sums, e, nir_imm_vec2(&b, 2.0f, 3.0f), 0x3);
         nir_def *val = nir_load_array_var(&b, sums, e);
         nir_def *dst = nir_iadd(&b, addr, nir_u2u64(&b, nir_imul_imm(&b, e, 8)));
         nir_store_global(&b, val, dst, .write_mask = 0x3, .align_mul = 8);
         nir_store_var(&b, e_var, nir_iadd_imm(&b, e, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      NIR_PASS(_, b.shader, agx_apple9_lower_indirect_temps);
      if (mode == 0) {
         CHECK(b.shader->scratch_size == 0);
         CHECK(count_intrinsics(b.shader, nir_intrinsic_load_scratch) == 0);
         CHECK(count_intrinsics(b.shader, nir_intrinsic_store_scratch) == 0);
      } else {
         CHECK(b.shader->scratch_size >= 128);
         CHECK(count_intrinsics(b.shader, nir_intrinsic_load_scratch) > 0);
         CHECK(count_intrinsics(b.shader, nir_intrinsic_store_scratch) > 0);
      }

      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {0};
      struct agx_apple9_compute_profile profile = {0};
      const char *reason = NULL;
      CHECK(agx_compile_apple9_tiny(b.shader, &part, &profile, &reason));
      if (mode == 0)
         CHECK(part.info.scratch_size == 0);
      else
         CHECK(part.info.scratch_size >= 128);

      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Case 8: A small inner loop (j=0..2) performing parent-driven indirect local
 * accesses inside an indirect-local loop (i=0..16) must be prioritized in
 * Tier 0 even when total_est exceeds the regular L1I budget, so it does not
 * get capped and block the parent loop from unrolling to SSA. */
static void
test_inner_component_loop_inside_indirect_unrolls(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_inner_comp_indirect");
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);

   const struct glsl_type *f16v2 = glsl_vector_type(GLSL_TYPE_FLOAT16, 2);
   nir_variable *sums =
      nir_local_variable_create(impl, glsl_array_type(f16v2, 16, 0), "sums");
   nir_variable *iv = nir_local_variable_create(impl, glsl_uint_type(), "i");
   nir_variable *jv = nir_local_variable_create(impl, glsl_uint_type(), "j");
   nir_def *handle = nir_imm_int(&b, 0);

   /* Pad base shader past 1,800 (regular L1I budget) but well below 4,096. */
   nir_def *pad = nir_imm_vec4(&b, 0, 0, 0, 0);
   for (unsigned k = 0; k < 85; k++) {
      nir_def *coord = nir_vec4(&b, nir_imm_int(&b, k), nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), nir_imm_int(&b, 0));
      nir_def *px = nir_bindless_image_load(
         &b, 4, 32, handle, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
      pad = nir_fadd(&b, pad, px);
   }
   nir_def *p16 = nir_f2f16(&b, nir_channel(&b, pad, 0));
   for (unsigned i = 0; i < 16; i++)
      nir_store_array_var_imm(&b, sums, i, nir_vec2(&b, p16, p16), 0x3);

   /* Outer i=0..16 (indirect on sums[i]) wrapping inner j=0..2 (bcsel on
    * components of sums[i], not itself indexing an array deref). */
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_loop *li = nir_push_loop(&b);
   li->control = nir_loop_control_unroll;
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_uge_imm(&b, i, 16));
      nir_store_var(&b, jv, nir_imm_int(&b, 0), 1);
      nir_loop *lj = nir_push_loop(&b);
      lj->control = nir_loop_control_unroll;
      {
         nir_def *j = nir_load_var(&b, jv);
         nir_break_if(&b, nir_uge_imm(&b, j, 2));
         nir_def *v = nir_load_array_var(&b, sums, i);
         nir_def *el = nir_bcsel(&b, nir_ieq_imm(&b, j, 0),
                                 nir_channel(&b, v, 0), nir_channel(&b, v, 1));
         nir_def *clamped = nir_fmax(&b, el, nir_imm_float16(&b, -1.0f));
         nir_def *nx = nir_bcsel(&b, nir_ieq_imm(&b, j, 0),
                                 clamped, nir_channel(&b, v, 0));
         nir_def *ny = nir_bcsel(&b, nir_ieq_imm(&b, j, 1),
                                 clamped, nir_channel(&b, v, 1));
         nir_store_array_var(&b, sums, i, nir_vec2(&b, nx, ny), 0x3);
         nir_store_var(&b, jv, nir_iadd_imm(&b, j, 1), 1);
      }
      nir_pop_loop(&b, NULL);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *out = nir_f2f32(&b, nir_load_array_var_imm(&b, sums, 7));
   nir_store_global(&b, out, nir_imm_int64(&b, 0x80000),
                    .write_mask = 0x3, .align_mul = 4);

   run_early_unroll_loop(b.shader);
   NIR_PASS(_, b.shader, agx_apple9_lower_indirect_temps);
   NIR_PASS(_, b.shader, nir_opt_dce);
   CHECK(shader_loop_count(b.shader) == 0);
   CHECK(b.shader->scratch_size == 0);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_load_scratch) == 0);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_store_scratch) == 0);
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_outer_tile_loop_capped_inner_indirect_unrolled();
   test_nested_indirect_budget_prioritizes_inner_over_outer();
   test_non_scratch_small_indirect_avoids_if_else_blowup();
   test_l1i_cap_regression_guards();
   test_indirect_temp_scratch_thresholds();
   test_apple9_compute_preserves_scratch();
   test_hot_static_cold_ro_accumulator_stays_in_regs();
   test_inner_component_loop_inside_indirect_unrolls();

   glsl_type_singleton_decref();
   puts("L1I unroll priority and bounded indirect scratch: pass");
   return 0;
}
