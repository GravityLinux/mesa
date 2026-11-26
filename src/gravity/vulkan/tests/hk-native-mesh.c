/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hk_apple9_mesh.h"
#include "hk_apple9_native_batch.h"
#include "agx_hw.h"
#include "gravity/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%u: %s\n", __LINE__, #c); exit(1); } } while (0)

static bool
build_mesh_command(void *out, size_t capacity,
                   const struct agx_apple9_render_pipeline *p,
                   const uint32_t state[AGX_APPLE9_MESH_STATE_WORDS],
                   const uint32_t groups[3],
                   const uint32_t object_local_size[3], bool enable)
{
   size_t bytes = 0;
   return hk_apple9_mesh_command_build_delta_ex(
             out, capacity, p, state, groups, object_local_size, enable, false,
             NULL, NULL, &bytes) &&
          bytes == HK_APPLE9_MESH_COMMAND_BYTES;
}

static bool
build_mesh_command_delta(void *out, size_t capacity,
                         const struct agx_apple9_render_pipeline *p,
                         const uint32_t state[AGX_APPLE9_MESH_STATE_WORDS],
                         const uint32_t groups[3],
                         const uint32_t object_local_size[3], bool enable,
                         const uint8_t *previous, const uint8_t *record,
                         size_t *bytes)
{
   return hk_apple9_mesh_command_build_delta_ex(
      out, capacity, p, state, groups, object_local_size, enable, false,
      previous, record, bytes);
}

static nir_shader *
mesh_source(unsigned attributes)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &apple9_nir_options, "native runtime contract");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 3;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3),
                                      nir_imm_int(&b, 1), nir_imm_int(&b, 0));
   for (unsigned i = 0; i < 3; ++i)
      nir_store_per_vertex_output(
         &b, nir_imm_vec4(&b, i == 0 ? -.5 : i == 1 ? .5 : 0,
                          i == 2 ? .5 : -.5, .5, 1),
         nir_imm_int(&b, i), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   for (unsigned i = 0; i < attributes; ++i)
      for (unsigned v = 0; v < 3; ++v)
         nir_store_per_vertex_output(
            &b, nir_imm_float(&b, i + v), nir_imm_int(&b, v), nir_imm_int(&b, 0),
            .component = i % 4, .write_mask = 1, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_VAR0 + i / 4, .num_slots = 1});
   nir_store_per_primitive_output(
      &b, nir_imm_ivec3(&b, 0, 1, 2), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .write_mask = 7, .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES, .num_slots = 1});
   return b.shader;
}

static void
check_contract(bool object, unsigned attributes)
{
   const struct agx_apple9_mesh_key k = AGX_APPLE9_MESH_KEY;
   nir_shader *nir = object ? agx_nir_apple9_taskless_object(&k) : mesh_source(attributes);
   struct agx_shader_part part = {0};
   struct agx_apple9_mesh_body_info info = {0};
   const char *reason = NULL;
   const struct agx_apple9_native_mesh_options options = {.attributes = true};
   CHECK(object ? agx_compile_apple9_native_object(nir, true, &k, NULL, &part, &info, &reason)
                : agx_compile_apple9_native_mesh(nir, true, &options, &part, &info, &reason));
   enum hk_apple9_native_stage stage = object ? HK_APPLE9_NATIVE_OBJECT
                                             : HK_APPLE9_NATIVE_MESH;
   CHECK(hk_apple9_native_shader_valid(&part.info, &info, stage));
   CHECK(!hk_apple9_native_shader_valid(&part.info, &info, HK_APPLE9_NATIVE_NONE));
   struct agx_shader_info bad = part.info;
   bad.apple9_body_only = false;
   CHECK(!hk_apple9_native_shader_valid(&bad, &info, stage));
   bad = part.info;
   bad.scratch_size = UINT16_MAX + 1u;
   CHECK(!hk_apple9_native_shader_valid(&bad, &info, stage));
   /* G1: scratch spills and returned-atomic frames within uint16_t are admitted
    * and wired into frame_extent_a / frame_extent_b. */
   struct agx_shader_info framed = part.info;
   framed.scratch_size = 128;
   framed.apple9_atomic_frame_size = 192;
   CHECK(hk_apple9_native_shader_valid(&framed, &info, stage));
   struct agx_apple9_launch_parameters framed_launch;
   CHECK(hk_apple9_native_launch_parameters(&framed_launch, &framed, &info,
                                            stage, UINT64_C(0x1200000000),
                                            UINT64_C(0x1200123400)));
   CHECK(framed_launch.frame_extent_a == 192);
   CHECK(framed_launch.frame_extent_b == 128);
   framed.scratch_size = 256;
   framed.apple9_atomic_frame_size = 128;
   CHECK(hk_apple9_native_launch_parameters(&framed_launch, &framed, &info,
                                            stage, UINT64_C(0x1200000000),
                                            UINT64_C(0x1200123400)));
   CHECK(framed_launch.frame_extent_a == 256);
   CHECK(framed_launch.frame_extent_b == 256);
   framed.scratch_size = 8;
   framed.apple9_atomic_frame_size = 0;
   CHECK(hk_apple9_native_launch_parameters(&framed_launch, &framed, &info,
                                            stage, UINT64_C(0x1200000000),
                                            UINT64_C(0x1200123400)));
   CHECK(framed_launch.frame_extent_a == (object ? 16 : 64));
   CHECK(framed_launch.frame_extent_b == (object ? 16 : 64));
   bad = part.info;
   bad.local_size = 128;
   CHECK(!hk_apple9_native_shader_valid(&bad, &info, stage));
   bad = part.info;
   bad.workgroup_size[0] = object ? 32 : 16;
   CHECK(!hk_apple9_native_shader_valid(&bad, &info, stage));
   struct agx_apple9_mesh_body_info wrong = info;
   wrong.shared_size_B = 4;
   CHECK(!hk_apple9_native_shader_valid(&part.info, &wrong, stage));
   wrong = info;
   wrong.key.grid_offset_B = 4;
   CHECK(!hk_apple9_native_shader_valid(&part.info, &wrong, stage));
   wrong = info;
   wrong.requires_object_completion = true;
   CHECK(!hk_apple9_native_shader_valid(&part.info, &wrong, stage));

   const uint64_t base = UINT64_C(0x1200000000), code = base + 0x123400;
   struct agx_apple9_launch_parameters launch;
   CHECK(hk_apple9_native_launch_parameters(&launch, &part.info, &info,
                                             stage, base, code));
   CHECK(launch.frame_extent_a == (object ? 16 : 64));
   CHECK(launch.frame_extent_b == launch.frame_extent_a);
   CHECK(launch.threadgroup_memory_bytes == (object ? 128 :
      ALIGN_POT(MAX2(128, 96 + 16 * attributes), 64)));
   CHECK(launch.entry_offset == code - base);
   launch.resource_table = base + 0x445000;
   launch.launch_address = base + 0x448000;
   enum agx_apple9_launch_stage kind = object ? AGX_APPLE9_LAUNCH_TASK
                                             : AGX_APPLE9_LAUNCH_MESH;
   uint8_t bytes[256];
   CHECK(agx_apple9_launch_build(bytes, sizeof(bytes), kind, &launch));
   size_t at = agx_apple9_launch_call_offset(kind, 0);
   uint64_t encoded = 0;
   for (unsigned i = 0; i < 6; ++i)
      encoded |= (uint64_t)bytes[at + 2 + i] << (8 * i);
   CHECK(encoded == 2 * code + 0x2a);
   CHECK(bytes[at + 8] == (object ? 2 : 6));
   CHECK(!hk_apple9_native_launch_parameters(&launch, &part.info, &info,
                                              stage, base, base - 2));
   CHECK(!hk_apple9_native_launch_parameters(&launch, &part.info, &info,
                                              stage, base, base + (UINT64_C(1) << 32)));
   if (!object) {
      struct agx_apple9_mesh_state_parameters state = {
         .layout = &info.layout, .object_launch = 0x2400, .mesh_launch = 0x2000,
         .threads = 16, .has_object_stage = true,
      };
      uint32_t packet[AGX_APPLE9_MESH_STATE_WORDS];
      CHECK(agx_apple9_mesh_state_build(packet, &state));
      CHECK(packet[0] == 0x40000d2c && packet[1] == ((5 + attributes) << 8 | (4 + attributes)));
      CHECK(packet[6] == state.object_launch && packet[8] == state.mesh_launch);
      CHECK(packet[9] == 1 && packet[11] == 0x400810 && packet[13] == 5 + attributes);
      struct agx_apple9_render_pipeline pipeline = {
         .ppp = 0x4000, .primitive = AGX_PRIMITIVE_TRIANGLES,
         .ppp_viewport_offset = 0x100, .ppp_viewport_words = 10,
      };
      const uint32_t groups[] = {1, 1, 1}, wide[] = {2, 1, 1};
      const uint32_t local[] = {16, 1, 1}, scalar[] = {1, 1, 1};
      uint32_t command[HK_APPLE9_MESH_COMMAND_BYTES / 4], before[40];
      CHECK(build_mesh_command(command, sizeof(command), &pipeline,
                                          packet, groups, local, true));
      CHECK(!memcmp(command, packet, sizeof(packet)));
      CHECK(command[32] == (0x70000000 | (AGX_PRIMITIVE_TRIANGLES << 8)));
      for (unsigned i = 0; i < 3; ++i) {
         CHECK(command[33 + i] == groups[i] * local[i]);
         CHECK(command[36 + i] == local[i]);
      }
      CHECK(command[39] == 0xc0000000);
      memcpy(before, command, sizeof(command));
      CHECK(!build_mesh_command(command, sizeof(command), &pipeline,
                                           packet, groups, local, false));
      CHECK(!memcmp(before, command, sizeof(command)));
      CHECK(!build_mesh_command(command, sizeof(command), &pipeline,
                                           packet, wide, local, true));
      CHECK(!memcmp(before, command, sizeof(command)));
      CHECK(!build_mesh_command(command, sizeof(command), &pipeline,
                                           packet, groups, scalar, true));
      CHECK(!memcmp(before, command, sizeof(command)));
      state.task_payload_size_B = 4;
      CHECK(agx_apple9_mesh_state_build(packet, &state) && packet[9] == 1);
      state.task_payload_size_B = 2048;
      CHECK(agx_apple9_mesh_state_build(packet, &state) && packet[9] == 2);
      state.task_payload_size_B = 16384;
      CHECK(agx_apple9_mesh_state_build(packet, &state) && packet[9] == 16);
      state.task_payload_size_B = 16388;
      CHECK(!agx_apple9_mesh_state_build(packet, &state));
      state.task_payload_size_B = 4;
      state.has_object_stage = false;
      CHECK(!agx_apple9_mesh_state_build(packet, &state));
      state.has_object_stage = true;
      state.task_payload_size_B = 0;
   }
   free(part.binary);
   ralloc_free(nir);
}

/* Feed the packet's actual physical entry width to the independent encoded
 * mask checker. The logical size changes the NIR wrapper, never that width. */
static void
mask_fixtures(void)
{
   const unsigned sizes[] = {1, 3, 16};
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
      const struct agx_apple9_mesh_key key = AGX_APPLE9_MESH_KEY;
      nir_shader *nir = agx_nir_apple9_taskless_object(&key);
      nir->info.workgroup_size[0] = sizes[i];
      struct agx_shader_part part = {0};
      struct agx_apple9_mesh_body_info info;
      const char *reason = NULL;
      CHECK(agx_compile_apple9_native_object(nir, true, &key, NULL, &part, &info, &reason));
      CHECK(info.logical_size[0] == sizes[i]);
      uint32_t local[3];
      for (unsigned c = 0; c < 3; ++c)
         local[c] = part.info.workgroup_size[c];
      const uint32_t groups[] = {1, 1, 1};
      /* Header/PPP contents do not affect the dispatch-tail/mask contract. */
      uint32_t state[AGX_APPLE9_MESH_STATE_WORDS] = {0};
      struct agx_apple9_render_pipeline pipeline = {
         .ppp = 0x4000, .primitive = AGX_PRIMITIVE_TRIANGLES,
      };
      uint32_t command[HK_APPLE9_MESH_COMMAND_BYTES / 4];
      CHECK(build_mesh_command(command, sizeof(command), &pipeline,
                                          state, groups, local, true));
      printf("object-mask logical=%u physical=%u dispatch=", sizes[i], local[0]);
      for (unsigned c = 33; c < 39; ++c)
         printf("%s%u", c == 33 ? "" : ",", command[c]);
      printf(" binary=");
      for (unsigned c = 0; c < part.info.binary_size; ++c)
         printf("%02x", ((const uint8_t *)part.binary)[c]);
      putchar('\n');
      free(part.binary);
      ralloc_free(nir);
   }
}

static void
check_bad_allocation(const struct agx_shader_info *code,
                     const struct agx_apple9_mesh_body_info *body)
{
   CHECK(!hk_apple9_native_shader_valid(code, body, HK_APPLE9_NATIVE_MESH));
   struct agx_apple9_launch_parameters launch, before;
   memset(&before, 0xa5, sizeof(before));
   memcpy(&launch, &before, sizeof(launch));
   CHECK(!hk_apple9_native_launch_parameters(&launch, code, body,
      HK_APPLE9_NATIVE_MESH, 0, 0x1000));
   CHECK(!memcmp(&launch, &before, sizeof(launch)));
}

static void
check_shared_admission(unsigned attributes, unsigned shared_bytes,
                       unsigned logical_threads)
{
   nir_shader *nir = mesh_source(attributes);
   nir->info.workgroup_size[0] = logical_threads;
   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
   nir->info.shared_size = shared_bytes;
   if (shared_bytes)
      nir_store_shared(&b, nir_imm_int(&b, 123),
         nir_imm_int(&b, (shared_bytes - 4) & ~3u),
         .align_mul = 4, .write_mask = 1);
   struct agx_shader_part part = {0};
   struct agx_apple9_mesh_body_info info = {0};
   const char *reason = NULL;
   unsigned threads = 32;
   const struct agx_apple9_native_mesh_options options = {
      .attributes = true, .physical_threads = threads,
   };
   CHECK(agx_compile_apple9_native_mesh(nir, true, &options, &part, &info, &reason));
   unsigned output = 96 + 16 * attributes;
   unsigned total = output + ALIGN_POT(shared_bytes, 4);
   CHECK(info.shared_offset_B == (shared_bytes ? output : 0));
   CHECK(info.shared_size_B == shared_bytes && info.local_allocation_B == total);
   CHECK(part.info.local_size == (shared_bytes ? total : 0));
   CHECK(hk_apple9_native_shader_valid(&part.info, &info, HK_APPLE9_NATIVE_MESH));
   CHECK(!hk_apple9_native_shader_valid(&part.info, &info, HK_APPLE9_NATIVE_OBJECT));
   struct agx_apple9_launch_parameters launch;
   CHECK(hk_apple9_native_launch_parameters(&launch, &part.info, &info,
      HK_APPLE9_NATIVE_MESH, 0, 0x1000));
   CHECK(launch.threadgroup_memory_bytes == ALIGN_POT(MAX2(128, total), 64));
   /* User shared storage changes the launch allocation, not output rows. */
   struct agx_apple9_mesh_state_parameters state = {
      .layout = &info.layout, .object_launch = 0x2400, .mesh_launch = 0x2000,
      .threads = part.info.workgroup_size[0], .has_object_stage = true,
   };
   uint32_t packet[AGX_APPLE9_MESH_STATE_WORDS];
   CHECK(agx_apple9_mesh_state_build(packet, &state));
   CHECK(packet[11] == (0x400800 | threads) && packet[13] == 5 + attributes);

   struct agx_apple9_mesh_body_info bad = info;
   bad.shared_offset_B ^= 16;
   check_bad_allocation(&part.info, &bad);
   bad = info;
   bad.local_allocation_B -= 4;
   check_bad_allocation(&part.info, &bad);
   bad = info;
   bad.shared_size_B = UINT32_MAX;
   check_bad_allocation(&part.info, &bad);
   bad = info;
   bad.shared_size_B = 32768 - output + 1;
   bad.local_allocation_B = output + ALIGN_POT(bad.shared_size_B, 4);
   check_bad_allocation(&part.info, &bad);
   bad = info;
   bad.logical_size[0] = 0;
   check_bad_allocation(&part.info, &bad);
   bad = info;
   bad.logical_size[0] = AGX_APPLE9_NATIVE_MAX_INVOCATIONS + 1;
   check_bad_allocation(&part.info, &bad);
   bad = info;
   bad.key.physical_threads = 64;
   check_bad_allocation(&part.info, &bad);
   struct agx_shader_info wrong = part.info;
   wrong.local_size ^= 4;
   check_bad_allocation(&wrong, &info);
   wrong = part.info;
   wrong.workgroup_size[0] = threads == 16 ? 32 : 16;
   check_bad_allocation(&wrong, &info);
   wrong = part.info;
   wrong.scratch_size = UINT16_MAX + 1u;
   check_bad_allocation(&wrong, &info);
   free(part.binary);
   ralloc_free(nir);
}

static void
check_child_grids(void)
{
   const uint32_t valid[][3] = {
      {1, 1, 1}, {32, 1, 1}, {5, 6, 7},
      {65535, 16, 1}, {1, 65535, 16}, {16, 1, 65535},
      /* Exactly 2^20 - 1, with each axis below its separate limit. */
      {1023, 1025, 1},
   };
   const uint32_t invalid[][3] = {
      {0, 1, 1}, {1, 0, 1}, {1, 1, 0},
      {65536, 1, 1}, {1, 65536, 1}, {1, 1, 65536},
      {1024, 1024, 1}, {65535, 17, 1}, {65535, 65535, 65535},
      {UINT32_MAX, UINT32_MAX, UINT32_MAX},
   };
   CHECK(!hk_apple9_native_mesh_grid_valid(NULL));
   for (unsigned i = 0; i < ARRAY_SIZE(valid); ++i)
      CHECK(hk_apple9_native_mesh_grid_valid(valid[i]));
   for (unsigned i = 0; i < ARRAY_SIZE(invalid); ++i)
      CHECK(!hk_apple9_native_mesh_grid_valid(invalid[i]));
}

static void
check_mesh_ring_fits(void)
{
   uint64_t max_groups = 123;
   CHECK(!agx_apple9_mesh_ring_fits(NULL, 1));
   CHECK(!agx_apple9_mesh_ring_max_groups(NULL, &max_groups));

   /* Safe-stride U0_B unlocks wg_rows == 32 and wg_rows > 40 across all layouts
    * with a wrap-safe stride <= 2048 (4096 % stride == 0 || >= vtx_rows). */
   const struct agx_apple9_mesh_layout safe_cases[] = {
      {.max_vertices = 0, .vertex_components = 0},
      {.max_vertices = 3, .max_primitives = 1, .indices_per_primitive = 3, .vertex_components = 4},
      {.max_vertices = 32, .max_primitives = 42, .indices_per_primitive = 3, .vertex_components = 4},
      {.max_vertices = 16, .max_primitives = 1, .indices_per_primitive = 3, .vertex_components = 8},
      {.max_vertices = 32, .max_primitives = 32, .indices_per_primitive = 3, .vertex_components = 4},
      {.max_vertices = 4, .max_primitives = 2, .indices_per_primitive = 3, .vertex_components = 24},
      {.max_vertices = 8, .max_primitives = 6, .indices_per_primitive = 3, .vertex_components = 12},
      {.max_vertices = 4, .max_primitives = 2, .indices_per_primitive = 3, .vertex_components = 32},
      {.max_vertices = 4, .max_primitives = 2, .indices_per_primitive = 3, .vertex_components = 56},
      {.max_vertices = 16, .max_primitives = 18, .indices_per_primitive = 3, .vertex_components = 32},
      {.max_vertices = 16, .max_primitives = 18, .indices_per_primitive = 3, .vertex_components = 64},
      {.max_vertices = 32, .max_primitives = 42, .indices_per_primitive = 3, .vertex_components = 32},
      {.max_vertices = 8, .max_primitives = 6, .indices_per_primitive = 3, .vertex_components = 128},
      {.max_vertices = 24, .max_primitives = 30, .indices_per_primitive = 3, .vertex_components = 8},
      {.max_vertices = 128, .max_primitives = 64, .indices_per_primitive = 3, .vertex_components = 8},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(safe_cases); ++i) {
      uint32_t u0_b = 0, stride = 0;
      CHECK(agx_apple9_mesh_safe_u0_b(&safe_cases[i], &u0_b, &stride));
      if (safe_cases[i].max_vertices) {
         uint64_t vtx_rows =
            (uint64_t)DIV_ROUND_UP(safe_cases[i].max_vertices, 4u) *
            ALIGN_POT(safe_cases[i].vertex_components, 4u);
         uint64_t rem = AGX_APPLE9_MESH_RING_ROWS % stride;
         CHECK(u0_b >= safe_cases[i].max_vertices &&
               (u0_b == safe_cases[i].max_vertices || (u0_b % 4u) == 0));
         CHECK(stride <= AGX_APPLE9_MESH_SAFE_STRIDE_MAX);
         CHECK(rem == 0 || rem >= vtx_rows);
      }
      CHECK(agx_apple9_mesh_ring_max_groups(&safe_cases[i], &max_groups));
      CHECK(max_groups == UINT64_MAX);
      CHECK(agx_apple9_mesh_ring_fits(&safe_cases[i], 0));
      CHECK(agx_apple9_mesh_ring_fits(&safe_cases[i], 65535));
      CHECK(agx_apple9_mesh_ring_fits(&safe_cases[i],
                                      HK_APPLE9_NATIVE_MAX_GROUP_TOTAL));
   }

   /* Silicon-verified exact safe U0_B points from T8132 sweeps. */
   {
      uint32_t u0 = 0, st = 0;
      struct agx_apple9_mesh_layout v16c32 = {
         .max_vertices = 16, .max_primitives = 18, .indices_per_primitive = 3, .vertex_components = 32,
      };
      CHECK(agx_apple9_mesh_safe_u0_b(&v16c32, &u0, &st) && u0 == 20 && st == 164);
      struct agx_apple9_mesh_layout v32c32 = {
         .max_vertices = 32, .max_primitives = 42, .indices_per_primitive = 3, .vertex_components = 32,
      };
      CHECK(agx_apple9_mesh_safe_u0_b(&v32c32, &u0, &st) && u0 == 52 && st == 424);
      struct agx_apple9_mesh_layout v4c24 = {
         .max_vertices = 4, .max_primitives = 2, .indices_per_primitive = 3, .vertex_components = 24,
      };
      CHECK(agx_apple9_mesh_safe_u0_b(&v4c24, &u0, &st) && u0 == 8 && st == 52);
      struct agx_apple9_mesh_layout v4c56 = {
         .max_vertices = 4, .max_primitives = 2, .indices_per_primitive = 3, .vertex_components = 56,
      };
      CHECK(agx_apple9_mesh_safe_u0_b(&v4c56, &u0, &st) && u0 == 12 && st == 172);

      /* Variable index-row buckets (> 4 rows with runtime-variable P) cannot
       * safely wrap the 4,096-row ring and fall back to bounded admission. */
      struct agx_apple9_mesh_layout var_idx = {
         .max_vertices = 32, .max_primitives = 42, .indices_per_primitive = 3,
         .vertex_components = 8, .variable_idx_rows = true,
      };
      CHECK(!agx_apple9_mesh_safe_u0_b(&var_idx, &u0, &st));
      uint64_t var_max = 0;
      CHECK(agx_apple9_mesh_ring_max_groups(&var_idx, &var_max));
      CHECK(var_max == 4096u / (8u * 8u + 8u)); /* 56 non-wrapping groups */
      CHECK(agx_apple9_mesh_ring_fits(&var_idx, var_max));
      CHECK(!agx_apple9_mesh_ring_fits(&var_idx, var_max + 1));

      /* Constant P=42 (fixed_idx_rows=8) stays unbounded with rem >= live_rows. */
      struct agx_apple9_mesh_layout fixed_idx = {
         .max_vertices = 32, .max_primitives = 42, .indices_per_primitive = 3,
         .vertex_components = 8, .fixed_idx_rows = 8,
      };
      CHECK(agx_apple9_mesh_safe_u0_b(&fixed_idx, &u0, &st) && u0 == 60 && st == 128);

      /* Silicon boundary regression cases: rem == vtx_rows (without idx_rows)
       * fails at the wrap workgroup; require rem == 0 || rem >= vtx_rows + idx_rows. */
      struct agx_apple9_mesh_layout v16c48 = {
         .max_vertices = 16, .max_primitives = 18, .indices_per_primitive = 3,
         .vertex_components = 48,
      };
      CHECK(agx_apple9_mesh_safe_u0_b(&v16c48, &u0, &st) && u0 == 32 && st == 388);
      struct agx_apple9_mesh_layout v128c8 = {
         .max_vertices = 128, .max_primitives = 32, .indices_per_primitive = 3,
         .vertex_components = 8, .fixed_idx_rows = 8,
      };
      CHECK(agx_apple9_mesh_safe_u0_b(&v128c8, &u0, &st) && u0 == 168 && st == 344);

      /* Position-only (planes == 4) with variable_idx_rows uses unified
       * power-of-2 GCD alignment (G=64 for V32/P42, G=32 for V24/P31). */
      struct agx_apple9_mesh_layout pos_var_idx = {
         .max_vertices = 32, .max_primitives = 42, .indices_per_primitive = 3,
         .vertex_components = 4, .variable_idx_rows = true,
      };
      struct agx_apple9_mesh_ring_plan plan;
      CHECK(agx_apple9_mesh_ring_plan_solve(&pos_var_idx, &plan));
      CHECK(plan.stride_gcd == 64 && plan.max_stride == 64 &&
            agx_apple9_mesh_ring_plan_u0_b_for_bucket(&plan, 1) == 60 &&
            agx_apple9_mesh_ring_plan_u0_b_for_bucket(&plan, 2) == 56);
      CHECK(agx_apple9_mesh_safe_u0_b(&pos_var_idx, &u0, &st) && u0 == 56 && st == 64);
      struct agx_apple9_mesh_layout gs4_var_idx = {
         .max_vertices = 24, .max_primitives = 31, .indices_per_primitive = 3,
         .vertex_components = 4, .variable_idx_rows = true,
      };
      CHECK(agx_apple9_mesh_safe_u0_b(&gs4_var_idx, &u0, &st) && u0 == 24 && st == 32);

      /* Silicon-proven GCD multi-bucket U0_B(b) (Q6_DYNP: V=16, P=42, comps=36):
       * planes=36 (% 8 == 4), live_rows=152 <= G=256:
       * b=4 -> U0_B=28 (stride=256), b=8 -> U0_B=56 (stride=512), unbounded! */
      struct agx_apple9_mesh_layout q6_dynp = {
         .max_vertices = 16, .max_primitives = 42, .indices_per_primitive = 3,
         .vertex_components = 36, .variable_idx_rows = true,
      };
      CHECK(agx_apple9_mesh_ring_plan_solve(&q6_dynp, &plan));
      CHECK(plan.stride_gcd == 256 && plan.max_stride == 512 &&
            plan.max_live_rows == 152 && !plan.constant_stride &&
            agx_apple9_mesh_ring_plan_u0_b_for_bucket(&plan, 1) == 28 &&
            agx_apple9_mesh_ring_plan_u0_b_for_bucket(&plan, 2) == 56);
      uint64_t q6_max = 0;
      CHECK(agx_apple9_mesh_ring_max_groups(&q6_dynp, &q6_max) &&
            q6_max == UINT64_MAX);

      /* Hardware MESH_CONTROL U0_B is capped at 256 (values > 256 corrupt or
       * hang the 64 KiB mesh output ring once workgroups wrap row 4,096 on
       * T8132 silicon). Layouts requiring U0_B > 256 (V=256/P=255 lines
       * live_rows=544, or V=256/P=32 query lines live_rows=260) stay ring-
       * bounded to 4096 / live_rows non-wrapping workgroups per render pass. */
      struct agx_apple9_mesh_layout max_lines = {
         .max_vertices = 256, .max_primitives = 255, .indices_per_primitive = 2,
         .vertex_components = 8, .fixed_idx_rows = 32,
      };
      CHECK(!agx_apple9_mesh_safe_u0_b(&max_lines, &u0, &st));
      uint64_t lines_max = 0;
      CHECK(agx_apple9_mesh_ring_max_groups(&max_lines, &lines_max) &&
            lines_max == 4096u / (64u * 8u + 32u));
      CHECK(agx_apple9_mesh_ring_fits(&max_lines, 1));
      struct agx_apple9_mesh_layout query_lines = {
         .max_vertices = 256, .max_primitives = 256, .indices_per_primitive = 2,
         .vertex_components = 4, .fixed_idx_rows = 4,
      };
      CHECK(!agx_apple9_mesh_safe_u0_b(&query_lines, &u0, &st));
      uint64_t qlines_max = 0;
      CHECK(agx_apple9_mesh_ring_max_groups(&query_lines, &qlines_max) &&
            qlines_max == 4096u / (64u * 4u + 32u));
   }

   /* Huge footprints exceeding the 2048-row safe-stride ceiling remain bounded
    * to 4096 / wg_rows so cumulative ring occupancy never wraps. */
   const struct {
      unsigned max_vertices, max_primitives, vertex_components;
      uint64_t max_safe_groups;
   } ring_cases[] = {
      {256, 1, 32, 1},   /* 64*32 + 8 = 2056 > 2048: 4096 / 2056 = 1 */
      {256, 1, 60, 1},   /* 64*60 + 8 = 3848 <= 4096: single WG fits */
      {128, 1, 64, 1},   /* 32*64 + 8 = 2056 > 2048: 4096 / 2056 = 1 */
      {128, 1, 124, 1},  /* 32*124 + 8 = 3976 <= 4096: single WG fits */
   };
   for (unsigned i = 0; i < ARRAY_SIZE(ring_cases); ++i) {
      struct agx_apple9_mesh_layout l = {
         .max_vertices = ring_cases[i].max_vertices,
         .max_primitives = ring_cases[i].max_primitives,
         .indices_per_primitive = 3,
         .vertex_components = ring_cases[i].vertex_components,
      };
      CHECK(!agx_apple9_mesh_safe_u0_b(&l, NULL, NULL));
      CHECK(agx_apple9_mesh_ring_max_groups(&l, &max_groups));
      CHECK(max_groups == ring_cases[i].max_safe_groups);
      CHECK(agx_apple9_mesh_ring_fits(&l, 0));
      CHECK(agx_apple9_mesh_ring_fits(&l, 1));
      CHECK(agx_apple9_mesh_ring_fits(&l, ring_cases[i].max_safe_groups));
      CHECK(!agx_apple9_mesh_ring_fits(&l, ring_cases[i].max_safe_groups + 1));
   }

   /* Impossible / overflowing layouts (> 64 KiB for a single workgroup). */
   const struct agx_apple9_mesh_layout huge_cases[] = {
      {.max_vertices = 256, .vertex_components = 64},
      {.max_vertices = UINT32_MAX, .vertex_components = 4},
      {.max_vertices = 4, .vertex_components = UINT32_MAX},
      {.max_vertices = UINT32_MAX, .vertex_components = UINT32_MAX},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(huge_cases); ++i) {
      CHECK(!agx_apple9_mesh_ring_max_groups(&huge_cases[i], &max_groups));
      CHECK(!agx_apple9_mesh_ring_fits(&huge_cases[i], 0));
      CHECK(!agx_apple9_mesh_ring_fits(&huge_cases[i], 1));
   }
}

/* A native block continuing a render updates the header block plus only the
 * PPP blocks whose bytes changed; without a previous record it is the full
 * chain, word for word. */
static void
check_ppp_delta(void)
{
   const struct agx_apple9_render_pipeline pipeline = {
      .ppp = 0x4000, .primitive = AGX_PRIMITIVE_TRIANGLES,
   };
   const uint32_t groups[] = {1, 1, 1}, local[] = {16, 1, 1};
   uint32_t state[AGX_APPLE9_MESH_STATE_WORDS] = {0x40000d2c};
   uint32_t full[HK_APPLE9_MESH_COMMAND_BYTES / 4], delta[HK_APPLE9_MESH_COMMAND_BYTES / 4];
   uint8_t previous[AGX_APPLE9_PPP_RECORD_MAX], record[AGX_APPLE9_PPP_RECORD_MAX];
   for (unsigned i = 0; i < sizeof(previous); ++i)
      previous[i] = i * 7;
   memcpy(record, previous, sizeof(record));
   size_t bytes;
   CHECK(build_mesh_command(full, sizeof(full), &pipeline, state, groups, local, true));
   CHECK(build_mesh_command_delta(delta, sizeof(delta), &pipeline, state, groups,
                                            local, true, NULL, NULL, &bytes));
   CHECK(bytes == sizeof(full) && !memcmp(full, delta, sizeof(full)));

   /* Unchanged, or changed only outside the update blocks: the header alone. */
   const unsigned tail = 8, s = AGX_APPLE9_MESH_STATE_WORDS;
   for (unsigned pass = 0; pass < 2; ++pass) {
      if (pass)
         record[0x30] ^= 0xff;
      CHECK(build_mesh_command_delta(delta, sizeof(delta), &pipeline, state, groups,
                                               local, true, previous, record, &bytes));
      CHECK(bytes == (s + 2 + tail) * 4);
      CHECK(!memcmp(delta, state, sizeof(state)));
      CHECK(delta[s] == 0x500 && delta[s + 1] == 0x4000);
      CHECK(!memcmp(delta + s + 2, full + s + 18, tail * 4));
   }

   /* The header changing is still one update; other blocks join when one of
    * their bytes changes (the last byte of the 0x70 block, the viewport). */
   record[0] ^= 1;
   record[0x70 + 7 * 4 - 1] ^= 1;
   record[0xc0] ^= 1;
   CHECK(build_mesh_command_delta(delta, sizeof(delta), &pipeline, state, groups,
                                            local, true, previous, record, &bytes));
   CHECK(bytes == (s + 6 + tail) * 4);
   CHECK(delta[s] == 0x500 && delta[s + 1] == 0x4000);
   CHECK(delta[s + 2] == 7 << 8 && delta[s + 3] == 0x4070);
   CHECK(delta[s + 4] == 10 << 8 && delta[s + 5] == 0x40c0);
   CHECK(!memcmp(delta + s + 6, full + s + 18, tail * 4));

   /* A moved, larger viewport block is compared and named where it is. */
   const struct agx_apple9_render_pipeline moved = {
      .ppp = 0x4000, .primitive = AGX_PRIMITIVE_TRIANGLES,
      .ppp_viewport_offset = 0x100, .ppp_viewport_words = 18,
   };
   memcpy(record, previous, sizeof(record));
   record[0x100 + 18 * 4 - 1] ^= 1;
   CHECK(build_mesh_command_delta(delta, sizeof(delta), &moved, state, groups,
                                            local, true, previous, record, &bytes));
   CHECK(bytes == (s + 4 + tail) * 4);
   CHECK(delta[s + 2] == 18 << 8 && delta[s + 3] == 0x4100);
}

static void
check_batch_ring_budget(void)
{
   const struct hk_apple9_native_profile profile = {
      .blocks = true,
      .max_render_primitives = HK_APPLE9_NATIVE_RENDER_PRIMITIVES,
   };
   const struct hk_apple9_stream_summary base_stream = {
      .native = true,
      .has_draws = true,
      .primitives = 32,
   };
   const struct hk_apple9_draw_summary base_draw = {
      .native = true,
      .primitives = 32,
   };

   /* Two ring-limited huge draws (2056 rows each) individually fit 4096 rows,
    * but combined (4112 > 4096) must split into separate renders. */
   struct agx_apple9_mesh_layout huge_lim = {
      .max_vertices = 256, .max_primitives = 1, .indices_per_primitive = 3,
      .vertex_components = 32,
   };
   uint64_t rows = 0;
   bool limited = false;
   CHECK(agx_apple9_mesh_ring_usage(&huge_lim, 1, &rows, &limited));
   CHECK(limited && rows == 2056);
   struct hk_apple9_stream_summary s = base_stream;
   struct hk_apple9_draw_summary d = base_draw;
   s.ring_rows = rows;
   s.ring_limited = limited;
   d.ring_rows = rows;
   d.ring_limited = limited;
   CHECK(!hk_apple9_native_stream_admits(&s, &d, &profile));

   /* Safe-stride layouts (e.g. V=16/P=18/comps=32, V=32/P=32/comps=20) report
    * limited=false and batch freely with one another, split against ring-limited
    * draws when combined rows exceed 4096, and ordinary VS draws stay admissible. */
   struct agx_apple9_mesh_layout v16c32 = {
      .max_vertices = 16, .max_primitives = 18, .indices_per_primitive = 3,
      .vertex_components = 32,
   };
   CHECK(agx_apple9_mesh_ring_usage(&v16c32, 1000, &rows, &limited));
   CHECK(!limited && rows == 1000 * 164);
   s = base_stream;
   d = base_draw;
   s.ring_rows = rows;
   s.ring_stride_gcd = 164;
   s.ring_max_live_rows = 132;
   s.ring_stride_constant = true;
   s.ring_limited = false;
   d.ring_rows = rows;
   d.ring_stride_gcd = 164;
   d.ring_live_rows = 132;
   d.ring_stride_constant = true;
   d.ring_limited = false;
   CHECK(hk_apple9_native_stream_admits(&s, &d, &profile));
   d.ring_rows = 2056;
   d.ring_limited = true;
   CHECK(!hk_apple9_native_stream_admits(&s, &d, &profile));
   s.ring_rows = 2056;
   s.ring_limited = true;
   d = (struct hk_apple9_draw_summary){.native = false, .primitives = 32};
   CHECK(hk_apple9_native_stream_admits(&s, &d, &profile));
}

int
main(int argc, char **argv)
{
   /* The broad logical-workgroup/attribute contract is the explicit research
    * route. The mask-only compiler fixture does not enable driver routing. */
   CHECK(hk_apple9_native_mesh_enabled() == (argc == 1));
   glsl_type_singleton_init_or_ref();
   if (argc == 2 && !strcmp(argv[1], "--mask-fixtures")) {
      mask_fixtures();
      glsl_type_singleton_decref();
      return 0;
   }
   CHECK(argc == 1);
   check_ppp_delta();
   check_child_grids();
   check_mesh_ring_fits();
   check_batch_ring_budget();
   check_contract(false, 0);
   check_contract(false, 1);
   check_contract(false, 5);
   check_contract(false, 124);
   check_contract(true, 0);
   const unsigned sizes[] = {1, 16, 17, 32, 33, 64, 127, 128};
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
      check_shared_admission(0, 0, sizes[i]);
      check_shared_admission(0, 28672, sizes[i]);
   }
   check_shared_admission(0, 28671, 128);
   check_shared_admission(0, 32672, 128);
   check_shared_admission(124, 28672, 128);
   check_shared_admission(124, 30688, 128);
   struct agx_apple9_mesh_arguments args = {
      .graphics = {0x1000, 0x2000, 0x3000},
      .output_root = HK_APPLE9_NATIVE_OUTPUT_ROOT,
      .grid_root = HK_APPLE9_NATIVE_GRID_ROOT, .draw = 0x4000,
   };
   uint64_t words[10];
   CHECK(agx_apple9_mesh_arguments_build(words, &args));
   CHECK(words[0] == 0x1000 && words[1] == 0x2000 && words[2] == 0x3000);
   CHECK(words[6] == 0 && words[7] == 64 && words[8] == 0 && words[9] == 0x4000);
   glsl_type_singleton_decref();
   puts("native mesh: compiler contracts, implicit roots, launch and packet validation passed");
   return 0;
}
