/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 * Host tests of local output publication and hardware mesh completion.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "agx_apple9_mesh.h"
#include "agx_nir.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define LANES 32
#include "apple9-mesh-executor.h"
#include "apple9-mesh-counts.h"
#include "mesh-native-fixtures.h"
#include "mesh-clip-fixtures.h"


static nir_shader *
source(const struct native_mesh_fixture *f, unsigned threads)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &apple9_nir_options, "normal_mesh_fixture_inputs");
   b.shader->info.workgroup_size[0] = threads;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 3;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, f->vertices),
                                      nir_imm_int(&b, f->primitives),
                                      nir_imm_int(&b, 0));
   for (unsigned i = 0; i < 3; ++i) {
      nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), i % threads));
      nir_def *v[4];
      for (unsigned c = 0; c < 4; ++c)
         v[c] = nir_imm_int(&b, f->positions[4 * i + c]);
      nir_store_per_vertex_output(
         &b, nir_vec(&b, v, 4), nir_imm_int(&b, i), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      nir_pop_if(&b, NULL);
   }
   nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
   nir_store_per_primitive_output(
      &b, nir_imm_ivec3(&b, f->indices[0], f->indices[1], f->indices[2]),
      nir_imm_int(&b, 0), nir_imm_int(&b, 0), .write_mask = 7,
      .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                       .num_slots = 1});
   nir_pop_if(&b, NULL);
   return b.shader;
}

enum { PRESSURE_VALUES = 24 };
#define PRESSURE_INPUT  0x24000ull
#define PRESSURE_OUTPUT 0x28000ull

/* Test-only ordinary loads/stores keep independently supplied values live
 * across completion. No fixed GPRs or compiler allocation hooks are involved. */
static void
add_pressure(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_instr *control = NULL;
   nir_foreach_block(block, impl)
      nir_foreach_instr(i, block)
         if (i->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(i)->intrinsic ==
                nir_intrinsic_mesh_control_apple9_agx)
            control = i;
   CHECK(control);
   nir_builder b = nir_builder_at(nir_before_instr(control));
   nir_def *live[PRESSURE_VALUES];
   for (unsigned i = 0; i < PRESSURE_VALUES; ++i)
      live[i] =
         nir_load_global(&b, 1, 32, nir_imm_int64(&b, PRESSURE_INPUT + 4 * i),
                         .align_mul = 4, .access = ACCESS_VOLATILE);
   nir_barrier(&b, .memory_scope = SCOPE_DEVICE,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_global);
   b.cursor = nir_after_impl(impl);
   nir_barrier(&b, .memory_scope = SCOPE_DEVICE,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_global);
   nir_def *address = nir_iadd_imm(
      &b,
      nir_u2u64(&b, nir_imul_imm(&b, nir_load_local_invocation_index(&b),
                                 4 * PRESSURE_VALUES)),
      PRESSURE_OUTPUT);
   for (unsigned i = 0; i < PRESSURE_VALUES; ++i)
      nir_store_global(&b, live[i], nir_iadd_imm(&b, address, 4 * i),
                       .align_mul = 4);
   nir_progress(true, impl, nir_metadata_none);
   nir_validate_shader(nir, "test pressure across mesh completion");
}

static const char *export_dir;

static void
run_fixture(const struct native_mesh_fixture *f, bool pressure, bool clip_halfz,
            unsigned threads)
{
   const struct agx_apple9_native_mesh_options options = {.clip_halfz = clip_halfz};
   struct agx_apple9_mesh_body_info info;
   const char *reason = NULL;
   nir_shader *nir = source(f, threads);
   if (clip_halfz)
      nir_lower_io_to_scalar(nir, nir_var_shader_out, NULL, NULL);
   CHECK(agx_nir_lower_apple9_native_mesh(nir, true, &options, &info, &reason));
   if (pressure)
      add_pressure(nir);
   nir_lower_vars_to_ssa(nir);
   nir_opt_dce(nir);
   struct machine m = {0};
   uint32_t pressure_input[PRESSURE_VALUES],
      pressure_output[LANES][PRESSURE_VALUES] = {{0}};
   uint8_t pressure_written[sizeof(pressure_output)] = {0};
   for (unsigned i = 0; i < PRESSURE_VALUES; ++i)
      pressure_input[i] = 0x12340000 + 17 * i;
   m.region[4] = (struct region){PRESSURE_OUTPUT, sizeof(pressure_output),
                                 (uint8_t *)pressure_output, pressure_written};
   m.region[5] = (struct region){PRESSURE_INPUT, sizeof(pressure_input),
                                 (uint8_t *)pressure_input, NULL};
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   m.value = calloc(impl->ssa_alloc, sizeof(*m.value));
   CHECK(m.value);
   execute(&m, &impl->body, ALL_LANES);
   CHECK(m.barriers == 1 + clip_halfz && m.fences == 6 + 2 * pressure);
   CHECK(m.controls == ALL_LANES && m.scalars == 1);
   CHECK(m.writes == (pressure ? LANES * PRESSURE_VALUES : 0));
   for (unsigned c = 0; c < 4; ++c) {
      CHECK(m.channels[c] == 7);
      for (unsigned v = 0; v < 3; ++v) {
         uint32_t value;
         memcpy(&value, m.local + info.layout.position_B + 16 * c + 4 * v, 4);
         uint32_t expected = f->positions[4 * v + c];
         if (clip_halfz && c == 2) {
            float z, w;
            memcpy(&z, &f->positions[4 * v + 2], 4);
            memcpy(&w, &f->positions[4 * v + 3], 4);
            float converted = fmaf(-z, .5f, fmaf(w, .5f, z));
            memcpy(&expected, &converted, 4);
         }
         CHECK(value == expected);
         CHECK(m.submitted_position[v][c] == expected);
      }
   }
   for (unsigned i = 0; i < 3; ++i)
      CHECK(m.local[i] == f->indices[i]);
   if (pressure) {
      for (unsigned lane = 0; lane < LANES; ++lane)
         CHECK(!memcmp(pressure_output[lane], pressure_input,
                       sizeof(pressure_input)));
      for (unsigned i = 0; i < sizeof(pressure_written); ++i)
         CHECK(pressure_written[i]);
   }
   free(m.value);
   struct agx_shader_part code = {0};
   ralloc_free(nir);
   nir = source(f, threads);
   if (clip_halfz)
      nir_lower_io_to_scalar(nir, nir_var_shader_out, NULL, NULL);
   bool ok = agx_nir_lower_apple9_native_mesh(nir, true, &options, &info, &reason);
   if (ok && pressure)
      add_pressure(nir);
   if (ok)
      ok = agx_compile_apple9_mesh_lowered(nir, &info.key, &code, &reason);
   if (!ok)
      fprintf(stderr, "compile failed: %s\n", reason);
   CHECK(ok);
   CHECK(code.info.apple9_body_only && code.info.binary_size);
   CHECK(!info.requires_mesh_completion && info.requires_native_entry);
   CHECK(info.layout.primitive_count_B == 16 && info.layout.local_size_B == 96);
   if (export_dir && !pressure && !clip_halfz) {
      char path[1024];
      CHECK(snprintf(path, sizeof(path), "%s/%s.bin", export_dir, f->name) <
            sizeof(path));
      FILE *file = fopen(path, "wb");
      CHECK(file && fwrite(code.binary, 1, code.info.binary_size, file) ==
                       code.info.binary_size);
      CHECK(!fclose(file));
      CHECK(snprintf(path, sizeof(path), "%s/%s.json", export_dir, f->name) <
            sizeof(path));
      file = fopen(path, "w");
      CHECK(file);
      fprintf(
         file,
         "{\"native_launch_required\":true,\"binary_size\":%u,"
         "\"gprs\":%u,\"scratch\":%u,\"atomic_frame\":%u,"
         "\"preamble_offset\":%u,\"preamble_size\":%u,"
         "\"local_output_bytes\":%u,\"argument_words\":%u,"
         "\"output_root\":%u,\"draw_uniform\":%u,\"abi_version\":%u}\n",
         code.info.binary_size, code.info.nr_gprs, code.info.scratch_size,
         code.info.apple9_atomic_frame_size, code.info.apple9_preamble_offset,
         code.info.apple9_preamble_size, info.layout.local_size_B,
         info.argument_uniform_words, info.key.output_root,
         AGX_APPLE9_MESH_DRAW_UNIFORM, AGX_APPLE9_MESH_ABI_VERSION);
      CHECK(!fclose(file));
   }
   printf("fixture=%s pressure=%u halfz=%u implicit=1 units=1+4+1 gprs=%u scratch=%u bytes=%u\n",
          f->name, pressure, clip_halfz, code.info.nr_gprs, code.info.scratch_size,
          code.info.binary_size);
   free(code.binary);
   ralloc_free(nir);
}

struct attribute {
   unsigned slot, component, group;
};

static nir_shader *
attribute_source(const struct attribute *attrs, unsigned count)
{
   nir_shader *nir = source(&h1_fixtures[0], 16);
   nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(nir)));
   for (unsigned v = 0; v < 3; ++v) {
      nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), v));
      for (unsigned i = 0; i < count; ++i)
         nir_store_per_vertex_output(
            &b, nir_imm_int(&b, 0x3f000000 + 256 * i + v),
            nir_imm_int(&b, v), nir_imm_int(&b, 0),
            .component = attrs[i].component, .write_mask = 1,
            .src_type = nir_type_float32,
            .io_semantics = {.location = attrs[i].slot, .num_slots = 1});
      nir_pop_if(&b, NULL);
   }
   return nir;
}

static void
run_attributes(const char *name, const struct attribute *attrs, unsigned count)
{
   struct agx_apple9_native_mesh_options options = {.attributes = true};
   for (unsigned i = 0; i < count; ++i) {
      if (attrs[i].group == 1)
         options.outputs_flat |= BITFIELD64_BIT(attrs[i].slot);
      if (attrs[i].group == 2)
         options.outputs_linear |= BITFIELD64_BIT(attrs[i].slot);
   }
   const char *reason = NULL;
   struct agx_apple9_mesh_body_info info;
   nir_shader *nir = attribute_source(attrs, count);
   CHECK(agx_nir_lower_apple9_native_mesh(nir, true, &options, &info, &reason));
   nir_lower_vars_to_ssa(nir);
   nir_opt_dce(nir);
   struct machine m = {0};
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   m.value = calloc(impl->ssa_alloc, sizeof(*m.value));
   CHECK(m.value);
   execute(&m, &impl->body, ALL_LANES);
   CHECK(m.barriers == 1 && m.fences == 6 + count);
   CHECK(m.controls == ALL_LANES && m.scalars == 1 && !m.writes);
   /* Derive packed order independently of the compiler's indexing helper. */
   unsigned channel[124];
   for (unsigned i = 0; i < count; ++i) {
      channel[i] = 4;
      for (unsigned j = 0; j < count; ++j)
         channel[i] += attrs[j].group < attrs[i].group ||
            (attrs[j].group == attrs[i].group &&
             (attrs[j].slot < attrs[i].slot ||
              (attrs[j].slot == attrs[i].slot &&
               attrs[j].component < attrs[i].component)));
      CHECK(m.channels[channel[i]] == 7);
      for (unsigned v = 0; v < 3; ++v)
         CHECK(m.submitted_position[v][channel[i]] == 0x3f000000 + 256 * i + v);
   }
   free(m.value);
   ralloc_free(nir);
   nir = attribute_source(attrs, count);
   struct agx_shader_part code = {0};
   CHECK(agx_compile_apple9_native_mesh(nir, true, &options, &code, &info, &reason));
   CHECK(code.info.apple9_varyings.count == count);
   CHECK(info.layout.local_size_B == 96 + 16 * count);
   for (unsigned i = 0; i < count; ++i) {
      CHECK(code.info.apple9_varyings.mask[attrs[i].slot] & BITFIELD_BIT(attrs[i].component));
      CHECK(code.info.apple9_varyings.group[attrs[i].slot] == attrs[i].group);
   }
   printf("fixture=%s pressure=0 halfz=0 gprs=%u channels=", name, code.info.nr_gprs);
   for (unsigned c = 0; c < 4; ++c)
      printf("%s%u:%u", c ? "," : "", c, 32 + 16 * c);
   /* Publication walks local semantic order, even when channel order differs. */
   for (unsigned slot = VARYING_SLOT_VAR0; slot <= VARYING_SLOT_VAR31; ++slot) {
      for (unsigned c = 0; c < 4; ++c) {
         for (unsigned i = 0; i < count; ++i) {
            if (attrs[i].slot == slot && attrs[i].component == c)
               printf(",%u:%u", channel[i], 32 + 16 * info.layout.vertex_component[slot][c]);
         }
      }
   }
   puts("");
   free(code.binary);
   ralloc_free(nir);
   nir = attribute_source(attrs, count);
   CHECK(!agx_compile_apple9_native_mesh(nir, true, NULL, &code, &info, &reason));
   CHECK(!code.binary && strstr(reason, "attributes development path is disabled"));
   ralloc_free(nir);
}

static void
check_attributes(void)
{
   for (unsigned g = 0; g < 3; ++g) {
      const struct attribute a = {VARYING_SLOT_VAR0, 0, g};
      run_attributes(g == 0 ? "ATTR_SMOOTH" : g == 1 ? "ATTR_FLAT" : "ATTR_LINEAR", &a, 1);
   }
   const struct attribute mixed[] = {
      {VARYING_SLOT_VAR0, 3, 2}, {VARYING_SLOT_VAR2, 1, 1},
      {VARYING_SLOT_VAR4, 2, 0}, {VARYING_SLOT_VAR4, 0, 0},
      {VARYING_SLOT_VAR7, 1, 2},
   };
   run_attributes("ATTR_MIXED_SPARSE", mixed, ARRAY_SIZE(mixed));
   struct attribute wide[124];
   for (unsigned i = 0; i < ARRAY_SIZE(wide); ++i)
      wide[i] = (struct attribute){VARYING_SLOT_VAR0 + i / 4, i % 4, (i / 4) % 3};
   run_attributes("ATTR_LIMIT", wide, ARRAY_SIZE(wide));
   const struct agx_apple9_native_mesh_options options = {.attributes = true};
   const char *reason = NULL;
   struct agx_shader_part code = {0};
   struct agx_apple9_mesh_body_info info;
   for (unsigned primitive = 0; primitive < 2; ++primitive) {
      nir_shader *nir = primitive ? source(&h1_fixtures[0], 16)
                                  : attribute_source(wide, ARRAY_SIZE(wide));
      nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(nir)));
      if (primitive)
         nir_store_per_primitive_output(
            &b, nir_imm_float(&b, 1), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
            .write_mask = 1, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      else
         nir_store_per_vertex_output(
            &b, nir_imm_float(&b, 1), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
            .write_mask = 1, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_VAR31, .num_slots = 1});
      CHECK(!agx_compile_apple9_native_mesh(nir, true, &options, &code, &info, &reason));
      CHECK(!code.binary && strstr(reason, primitive ? "primitive attributes" : "124 user"));
      ralloc_free(nir);
   }
}

static void
reject_unsupported(void)
{
   for (unsigned variant = 0; variant < 4; ++variant) {
      struct native_mesh_fixture f = h1_fixtures[0];
      nir_shader *nir = source(&f, 16);
      if (variant == 1)
         nir->info.mesh.max_primitives_out = 257;
      if (variant == 2)
         nir->info.workgroup_size[0] = 2048;
      if (variant == 3)
         nir->info.task_payload_size = 16;
      struct agx_shader_part code = {0};
      struct agx_apple9_mesh_body_info info = {0};
      const char *reason = NULL;
      CHECK(!agx_compile_apple9_native_mesh(nir, variant != 0, NULL, &code, &info,
                                            &reason));
      CHECK(!code.binary && reason);
      if (!variant)
         CHECK(strstr(reason, "disabled"));
      ralloc_free(nir);
   }
}


/* Compile the raw XYZ values, GLSL-style vector equality/inequality, and
 * independent component comparisons. The assembly checker binds distinct
 * child and compute grids and evaluates this bounded data-flow slice. */
static void
check_num_workgroups(void)
{
   const unsigned sizes[] = {1, 16, 17, 128};
   for (unsigned t = 0; t < ARRAY_SIZE(sizes); ++t) {
      nir_shader *nir = source(&h1_fixtures[0], sizes[t]);
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
      nir_def *groups = nir_load_num_workgroups(&b);
      nir_def *expected = nir_imm_ivec3(&b, 5, 6, 7);
      nir_def *values[] = {
         nir_channel(&b, groups, 0), nir_channel(&b, groups, 1),
         nir_channel(&b, groups, 2),
         nir_b2i32(&b, nir_ball_iequal3(&b, groups, expected)),
         nir_b2i32(&b, nir_bany_inequal3(&b, groups, expected)),
         nir_b2i32(&b, nir_ieq_imm(&b, nir_channel(&b, groups, 0), 5)),
         nir_b2i32(&b, nir_ieq_imm(&b, nir_channel(&b, groups, 1), 6)),
         nir_b2i32(&b, nir_ieq_imm(&b, nir_channel(&b, groups, 2), 7)),
      };
      for (unsigned c = 0; c < ARRAY_SIZE(values); ++c)
         nir_store_global(&b, values[c], nir_imm_int64(&b, INPUT_ADDR + 64 + 4 * c),
                          .align_mul = 4, .access = ACCESS_VOLATILE);
      const struct agx_apple9_native_mesh_options options = {
         .physical_threads = 32,
      };
      struct agx_shader_part code = {0};
      struct agx_apple9_mesh_body_info info;
      const char *reason = NULL;
      CHECK(agx_compile_apple9_native_mesh(nir, true, &options, &code, &info, &reason));
      CHECK(code.binary && !code.info.scratch_size);
      printf("num-workgroups logical=%u physical=%u\n", sizes[t], options.physical_threads);
      free(code.binary);
      ralloc_free(nir);
   }
}

static void
check_guard_empty_grid(void)
{
   const uint32_t grids[][3] = {
      {0, 0, 0}, {0, 2, 3}, {2, 0, 3}, {2, 3, 0}, {1, 1, 1}, {2, 3, 4},
   };
   const struct agx_apple9_native_mesh_options options = {
      .guard_empty_grid = true,
   };
   for (unsigned g = 0; g < ARRAY_SIZE(grids); ++g) {
      bool empty = !grids[g][0] || !grids[g][1] || !grids[g][2];
      nir_shader *nir = source(&h1_fixtures[0], 16);
      nir_builder b =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(nir)));
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_store_global(&b, nir_iadd_imm(&b, lane, 1),
                       nir_iadd(&b, nir_imm_int64(&b, PRESSURE_OUTPUT),
                                nir_u2u64(&b, nir_imul_imm(&b, lane, 4))),
                       .align_mul = 4, .access = ACCESS_VOLATILE);
      struct agx_apple9_mesh_body_info info = {0};
      const char *reason = NULL;
      CHECK(agx_nir_lower_apple9_native_mesh(nir, true, &options, &info, &reason));
      CHECK(info.guard_empty_grid);
      nir_lower_vars_to_ssa(nir);
      nir_opt_dce(nir);

      struct machine m = {0};
      memcpy(m.num_groups, grids[g], sizeof(m.num_groups));
      m.variable_counts = true;
      m.expected_vertices = empty ? 0 : 3;
      m.expected_primitives = empty ? 0 : 1;
      uint32_t side_effect[LANES] = {0};
      uint8_t side_effect_written[sizeof(side_effect)] = {0};
      m.region[4] = (struct region){PRESSURE_OUTPUT, sizeof(side_effect),
                                    (uint8_t *)side_effect, side_effect_written};
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      m.value = calloc(impl->ssa_alloc, sizeof(*m.value));
      CHECK(m.value);
      execute(&m, &impl->body, ALL_LANES);
      CHECK(m.controls == ALL_LANES && m.scalars == 1);
      CHECK(m.writes == (empty ? 0 : 16));
      for (unsigned i = 0; i < 16; ++i)
         CHECK(side_effect[i] == (empty ? 0 : i + 1));
      for (unsigned i = 16; i < LANES; ++i)
         CHECK(side_effect[i] == 0);
      free(m.value);
      ralloc_free(nir);
   }
}

int
main(int argc, char **argv)
{
   if (argc == 2 && !strcmp(argv[1], "--num-workgroups")) {
      glsl_type_singleton_init_or_ref();
      check_num_workgroups();
      glsl_type_singleton_decref();
      return 0;
   }
   if (argc == 2 && !strcmp(argv[1], "--counts")) {
      glsl_type_singleton_init_or_ref();
      check_conditional_counts();
      glsl_type_singleton_decref();
      return 0;
   }
   bool clip = argc == 3 && !strcmp(argv[1], "--export-clip");
   CHECK(argc == 1 || (argc == 3 && (!strcmp(argv[1], "--export") || clip)));
   if (argc == 3)
      export_dir = argv[2];
   glsl_type_singleton_init_or_ref();
   if (clip) {
      for (unsigned i = 0; i < ARRAY_SIZE(clip_fixtures); ++i) {
         struct native_mesh_fixture f = h1_fixtures[0];
         f.name = clip_fixtures[i].name;
         memcpy(f.positions, clip_fixtures[i].positions, sizeof(f.positions));
         /* Preserve all four position components, including non-unit W.
          * Hardware clipping is deliberately outside this host interpreter. */
         run_fixture(&f, false, false, 16);
      }
      glsl_type_singleton_decref();
      return 0;
   }
   reject_unsupported();
   check_attributes();
   check_guard_empty_grid();
   for (unsigned threads = 1; threads < 16; ++threads) {
      struct native_mesh_fixture f = h1_fixtures[0];
      char name[32];
      snprintf(name, sizeof(name), "PARTIAL_T%u", threads);
      f.name = name;
      run_fixture(&f, false, false, threads);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(h1_fixtures); ++i)
      run_fixture(&h1_fixtures[i], false, false, 16);
   run_fixture(&h1_fixtures[0], true, false, 16);
   for (unsigned i = 0; i < ARRAY_SIZE(clip_fixtures); ++i) {
      struct native_mesh_fixture f = h1_fixtures[0];
      f.name = clip_fixtures[i].name;
      memcpy(f.positions, clip_fixtures[i].positions, sizeof(f.positions));
      run_fixture(&f, false, false, 16);
      run_fixture(&f, false, true, 16);
   }
   glsl_type_singleton_decref();
   return 0;
}
