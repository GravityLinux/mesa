/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "agx_apple9_mesh.h"
#include "agx_nir.h"
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%u: %s\n", __LINE__, #x); exit(1); } } while (0)
#define LANES 32
#include "apple9-mesh-executor.h"

static nir_shader *
source(unsigned threads, unsigned builtin, bool collision)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &apple9_nir_options, "primitive flat broadcast");
   b.shader->info.workgroup_size[0] = threads;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 3;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3),
                                      nir_imm_int(&b, 1), nir_imm_int(&b, 0));
   nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
   for (unsigned v = 0; v < 3; ++v) {
      nir_store_per_vertex_output(&b, nir_imm_vec4(&b, v == 1 ? .5 : -.5,
         v == 2 ? .5 : -.5, .5, 1), nir_imm_int(&b, v), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      nir_store_per_vertex_output(&b, nir_imm_int(&b, 100 + v),
         nir_imm_int(&b, v), nir_imm_int(&b, 0), .component = 1,
         .write_mask = 1, .src_type = nir_type_uint32,
         .io_semantics = {.location = collision ? VARYING_SLOT_VAR3 : VARYING_SLOT_VAR5, .num_slots = 1});
   }
   nir_store_per_primitive_output(&b, nir_imm_ivec3(&b, 2, 0, 1),
      nir_imm_int(&b, 0), nir_imm_int(&b, 0), .write_mask = 7,
      .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES, .num_slots = 1});
   nir_pop_if(&b, NULL);
   nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), threads - 1));
   nir_def *input = nir_load_global(&b, 2, 32, nir_imm_int64(&b, INPUT_ADDR), .align_mul = 4);
   nir_store_per_primitive_output(&b, nir_channel(&b, input, 0),
      nir_imm_int(&b, 0), nir_imm_int(&b, 1), .component = 2,
      .write_mask = 1, .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_VAR2, .num_slots = 2});
   nir_store_per_primitive_output(&b, nir_imm_int(&b, 37),
      nir_imm_int(&b, 0), nir_imm_int(&b, 0), .write_mask = 1,
      .src_type = nir_type_uint32,
      .io_semantics = {.location = builtin, .num_slots = 1});
   nir_push_if(&b, nir_ult_imm(&b, nir_channel(&b, input, 1), 2));
   nir_store_per_primitive_output(&b, nir_ine_imm(&b, nir_channel(&b, input, 1), 0),
      nir_imm_int(&b, 0), nir_imm_int(&b, 0), .write_mask = 1,
      .src_type = nir_type_bool1,
      .io_semantics = {.location = VARYING_SLOT_CULL_PRIMITIVE, .num_slots = 1});
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
      .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_shader_out);
   nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
   nir_def *read = nir_load_per_primitive_output(&b, 1, 32, nir_imm_int(&b, 0),
      nir_imm_int(&b, 0), .component = 2, .dest_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_VAR3, .num_slots = 1});
   nir_store_per_primitive_output(&b, nir_ixor(&b, read, nir_imm_int(&b, 0x1234)),
      nir_imm_int(&b, 0), nir_imm_int(&b, 0), .component = 3,
      .write_mask = 1, .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_VAR3, .num_slots = 1});
   nir_pop_if(&b, NULL);
   return b.shader;
}

static bool
compile_native_mesh_provoking_first(
   nir_shader *nir, const struct agx_apple9_native_mesh_options *options,
   struct agx_shader_part *code, struct agx_apple9_mesh_body_info *info,
   const char **reason)
{
   if (!agx_nir_lower_apple9_native_mesh(nir, true, options, info, reason))
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_provoking_last) {
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def_replace(&intr->def, nir_imm_int(&b, 0));
         }
      }
   }
   return agx_compile_apple9_native_mesh_lowered(nir, options, code, info, reason);
}

static void
check(unsigned threads, unsigned cull)
{
   nir_shader *nir = source(threads, VARYING_SLOT_PRIMITIVE_ID, false);
   const struct agx_apple9_native_mesh_options options = {
      .attributes = true, .primitive_vertices = true,
      /* Primitive semantics must override an incompatible interpolation mask. */
      .outputs_linear = VARYING_BIT_VAR(3),
   };
   struct agx_apple9_mesh_body_info info;
   const char *reason = NULL;
   CHECK(agx_nir_lower_apple9_native_mesh(nir, true, &options, &info, &reason));
   CHECK(info.primitive_vertices == (VARYING_BIT_VAR(3) |
      VARYING_BIT_PRIMITIVE_ID));
   CHECK(info.cull_primitive && !info.layout.primitive_components);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_mesh_submit_channel_apple9_agx ||
             intr->intrinsic == nir_intrinsic_mesh_submit_scalar_apple9_agx) {
            nir_instr_remove(instr);
         } else if (intr->intrinsic == nir_intrinsic_load_provoking_last) {
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def_replace(&intr->def, nir_imm_int(&b, 0));
         }
      }
   }
   nir_lower_vars_to_ssa(nir);
   nir_opt_dce(nir);
   struct machine m = {
      .variable_counts = true,
      .shared_begin = info.shared_offset_B,
      .shared_end = info.local_allocation_B,
      .expected_vertices = cull == 1 ? 0 : 4,
      .expected_primitives = cull == 1 ? 0 : 1,
   };
   /* A previous workgroup may leave arbitrary local memory. Mode 2 skips
    * the application cull store and must retain the unculled triangle. */
   memset(m.local, 0xa5, sizeof(m.local));
   uint32_t input[2] = {0x7fc01234, cull};
   m.region[5] = (struct region){INPUT_ADDR, sizeof(input), (uint8_t *)input, NULL};
   m.value = calloc(impl->ssa_alloc, sizeof(*m.value));
   CHECK(m.value);
   execute(&m, &impl->body, ALL_LANES);
   CHECK(m.controls == ALL_LANES);
   if (cull != 1) {
      /* Provoking corner 0 (orig index 2) is duplicated to vertex 3. */
      const uint8_t indices[] = {3, 0, 1};
      for (unsigned i = 0; i < 3; ++i)
         CHECK(m.local[i] == indices[i]);
      unsigned stride = 4 * info.layout.max_vertices;
      uint32_t val;
      unsigned slot_v5 = info.layout.vertex_component[VARYING_SLOT_VAR5][1];
      unsigned slot_pid = info.layout.vertex_component[VARYING_SLOT_PRIMITIVE_ID][0];
      unsigned slot_v3_2 = info.layout.vertex_component[VARYING_SLOT_VAR3][2];
      unsigned slot_v3_3 = info.layout.vertex_component[VARYING_SLOT_VAR3][3];
      memcpy(&val, m.local + info.layout.position_B + stride * slot_v5 + 12, 4);
      CHECK(val == 102);
      memcpy(&val, m.local + info.layout.position_B + stride * slot_pid + 12, 4);
      CHECK(val == 37);
      memcpy(&val, m.local + info.layout.position_B + stride * slot_v3_2 + 12, 4);
      CHECK(val == input[0]);
      memcpy(&val, m.local + info.layout.position_B + stride * slot_v3_3 + 12, 4);
      CHECK(val == (input[0] ^ 0x1234));
   }
   free(m.value);
   ralloc_free(nir);
   nir = source(threads, VARYING_SLOT_PRIMITIVE_ID, false);
   struct agx_shader_part code = {0};
   if (!compile_native_mesh_provoking_first(nir, &options, &code, &info, &reason)) {
      fprintf(stderr, "compile: %s\n", reason); exit(1);
   }
   CHECK(code.info.apple9_varyings.count == 4);
   CHECK(!code.info.apple9_varyings.mask[VARYING_SLOT_CULL_PRIMITIVE]);
   CHECK(code.info.apple9_varyings.group[VARYING_SLOT_VAR3] == 1);
   CHECK(code.info.apple9_varyings.group[VARYING_SLOT_PRIMITIVE_ID] == 1);
   free(code.binary);
   ralloc_free(nir);
}

int main(void)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned t = 0; t < 3; ++t)
      for (unsigned cull = 0; cull < 3; ++cull)
         check(t == 0 ? 1 : t == 1 ? 3 : 16, cull);
   const unsigned builtins[] = {VARYING_SLOT_LAYER, VARYING_SLOT_VIEWPORT,
                                VARYING_SLOT_PRIMITIVE_SHADING_RATE};
   for (unsigned k = 0; k < 6; ++k) {
      nir_shader *nir = source(1, k < 3 ? builtins[k] : VARYING_SLOT_PRIMITIVE_ID, k == 3);
      struct agx_apple9_native_mesh_options options = {
         .attributes = k != 4, .primitive_vertices = k != 5,
      };
      struct agx_shader_part code = {0};
      struct agx_apple9_mesh_body_info info;
      const char *reason = NULL;
      bool ok = compile_native_mesh_provoking_first(nir, &options, &code, &info, &reason);
      if (k == 3) {
         /* G6: same-slot vertex+primitive outputs now route cleanly via the
          * hardware 0xd0 per-primitive output plane. */
         CHECK(ok && code.binary);
         CHECK(info.layout.primitive_components > 0);
         CHECK(code.info.apple9_primitive_components == info.layout.primitive_components);
         free(code.binary);
      } else {
         CHECK(!ok && reason && !code.binary);
      }
      ralloc_free(nir);
   }
   glsl_type_singleton_decref();
   puts("primitive vertices: T1/T3/T16, cull true/false/untaken with poisoned local memory, sparse raw bits, cross-lane output reads, builtin/gate/alias rejection");
   return 0;
}
