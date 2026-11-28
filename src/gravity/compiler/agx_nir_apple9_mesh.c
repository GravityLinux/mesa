/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include <string.h>
#include "compiler/nir/nir_builder.h"
#include "util/bitscan.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "agx_apple9_mesh.h"
#include "agx_nir.h"

static bool
fail(const char **reason, const char *text)
{
   if (reason)
      *reason = text;
   return false;
}

static bool
is_workgroup_barrier(nir_instr *instr)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier &&
          nir_intrinsic_execution_scope(nir_instr_as_intrinsic(instr)) ==
             SCOPE_WORKGROUP;
}

static bool
native_workgroup_valid(const nir_shader *nir, unsigned max_invocations,
                       const char **reason)
{
   if (nir->info.workgroup_size_variable)
      return fail(reason, "native mesh/object requires a fixed API workgroup size");
   if (nir->info.api_subgroup_size && nir->info.api_subgroup_size != 32)
      return fail(reason, "native mesh/object requires architectural subgroup size 32");
   unsigned threads = 1;
   for (unsigned d = 0; d < 3; ++d) {
      unsigned size = nir->info.workgroup_size[d];
      if (!size || size > max_invocations / threads)
         return fail(reason,
                     max_invocations == AGX_APPLE9_NATIVE_THREADS
                        ? "native object supports 1..16 API invocations at "
                          "physical T16; wider launches require T32"
                        : "native mesh/object supports 1..1024 API invocations at physical T32");
      threads *= size;
   }
   return true;
}

static void
lower_explicit_mem_io(nir_shader *nir, nir_variable_mode mode)
{
   nir_remove_dead_variables(nir, mode, NULL);
   nir_lower_vars_to_explicit_types(nir, mode,
                                    glsl_get_natural_size_align_bytes);
   nir_lower_explicit_io(nir, mode, nir_address_format_32bit_offset);
   nir_remove_dead_variables(nir, mode, NULL);
}

static nir_def *
load_local_u8(nir_builder *b, unsigned root, nir_def *byte_offset)
{
   nir_def *word = nir_iand_imm(b, byte_offset, ~3u);
   nir_def *shift = nir_imul_imm(b, nir_iand_imm(b, byte_offset, 3u), 8u);
   nir_def *raw = nir_load_local_apple9_agx(b, word, .base = root);
   return nir_iand_imm(b, nir_ushr(b, raw, shift), 0xffu);
}

static bool
is_output(nir_intrinsic_op op)
{
   return op == nir_intrinsic_store_per_vertex_output ||
          op == nir_intrinsic_store_per_primitive_output ||
          op == nir_intrinsic_load_per_vertex_output ||
          op == nir_intrinsic_load_per_primitive_output;
}

static bool
is_store(nir_intrinsic_op op)
{
   return op == nir_intrinsic_store_per_vertex_output ||
          op == nir_intrinsic_store_per_primitive_output;
}

static bool
is_primitive(nir_intrinsic_op op)
{
   return op == nir_intrinsic_store_per_primitive_output ||
          op == nir_intrinsic_load_per_primitive_output;
}

/* Resolve constant IO-slot offsets before building the linked component map.
 * A dynamic vertex/primitive index is independent of an IO-slot offset. */
static unsigned
location(const nir_intrinsic_instr *intr)
{
   unsigned offset_src = is_store(intr->intrinsic) ? 2 : 1;
   return nir_intrinsic_io_semantics(intr).location +
          nir_src_as_uint(intr->src[offset_src]);
}

static bool
mesh_scalar_const_or_zero_bcsel(nir_scalar s, uint32_t *out_val, unsigned depth)
{
   if (nir_scalar_is_const(s)) {
      uint64_t v = nir_scalar_as_uint(s);
      if (v > UINT32_MAX)
         return false;
      *out_val = (uint32_t)v;
      return true;
   }
   if (!depth || !nir_scalar_is_alu(s))
      return false;
   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_bcsel) {
      uint32_t va = 0, vb = 0;
      if (mesh_scalar_const_or_zero_bcsel(nir_scalar_chase_alu_src(s, 1), &va,
                                          depth - 1) &&
          mesh_scalar_const_or_zero_bcsel(nir_scalar_chase_alu_src(s, 2), &vb,
                                          depth - 1) &&
          (va == 0 || vb == 0 || va == vb)) {
         *out_val = MAX2(va, vb);
         return true;
      }
   } else if (op == nir_op_umin) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      uint32_t inner = 0;
      if (nir_scalar_is_const(a) &&
          mesh_scalar_const_or_zero_bcsel(b, &inner, depth - 1)) {
         *out_val = (uint32_t)MIN2((uint64_t)inner, nir_scalar_as_uint(a));
         return true;
      }
      if (nir_scalar_is_const(b) &&
          mesh_scalar_const_or_zero_bcsel(a, &inner, depth - 1)) {
         *out_val = (uint32_t)MIN2((uint64_t)inner, nir_scalar_as_uint(b));
         return true;
      }
   }
   return false;
}

static bool
mesh_count_const_or_zero_bcsel(nir_src src, uint32_t *out_val)
{
   return mesh_scalar_const_or_zero_bcsel(nir_scalar_resolved(src.ssa, 0),
                                          out_val, 4);
}

static bool
validate(nir_shader *nir, const struct agx_apple9_mesh_key *key,
         struct agx_apple9_mesh_layout *layout, const char **reason)
{
   if (nir->info.stage != MESA_SHADER_MESH &&
       nir->info.stage != MESA_SHADER_TASK)
      return fail(reason, "Apple9 native IO requires mesh or task NIR");
   uint64_t logical_threads = 1;
   for (unsigned d = 0; d < 3; ++d)
      logical_threads *= nir->info.workgroup_size[d];
   bool expanded = key && key->physical_threads > logical_threads;
   if (key && key->physical_threads &&
       (nir->info.workgroup_size_variable || !logical_threads ||
        key->physical_threads < logical_threads || key->physical_threads > 256))
      return fail(reason, "invalid Apple9 mesh physical workgroup width");
   if (key && key->physical_threads && nir->info.stage == MESA_SHADER_TASK &&
       ((key->physical_threads != AGX_APPLE9_NATIVE_THREADS &&
         key->physical_threads != AGX_APPLE9_NATIVE_SERIAL_THREADS) ||
        !native_workgroup_valid(nir, key->physical_threads, reason)))
      return fail(reason,
                  "native object expansion requires physical T16 or T32 within workgroup limits");
   if (expanded && nir->info.derivative_group != DERIVATIVE_GROUP_NONE)
      return fail(reason,
                  "expanded Apple9 mesh derivative groups are unsupported");
   if (nir->info.shared_size > AGX_APPLE9_MAX_SHARED_BYTES)
      return fail(reason, "Apple9 mesh shared allocation exceeds local capacity");
   if (nir->info.task_payload_size > AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES)
      return fail(reason, "Apple9 native task payload exceeds 16 KiB hardware limit");
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared)
      return fail(reason,
                  "Apple9 native bodies require explicit shared IO");
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_task_payload)
      return fail(reason,
                  "Apple9 native bodies require explicit payload IO");
   /* Local root N owns uniform words 2*N and 2*N+1. Check the entire
    * fixed graphics window, including its group-count and shared roots. */
   if (!key || key->output_root >= 64 || key->grid_root >= 64 ||
       (key->primitive_count_bits != 16 && key->primitive_count_bits != 32) ||
       2 * key->output_root < key->reserved_uniform_words ||
       2 * key->grid_root < key->reserved_uniform_words ||
       key->payload_uniform < key->reserved_uniform_words ||
       (key->payload_uniform & 1) || key->payload_uniform >= 255 ||
       key->output_root == key->grid_root ||
       key->payload_uniform / 2 == key->output_root ||
       key->payload_uniform / 2 == key->grid_root || (key->grid_offset_B & 3) ||
       key->grid_offset_B > AGX_APPLE9_MAX_SHARED_BYTES - 16)
      return fail(reason,
                  "Apple9 native stage arguments overlap or are out of range");
   if (nir->info.stage == MESA_SHADER_TASK && nir->info.shared_size) {
      unsigned shared_offset = ALIGN_POT(key->grid_offset_B + 16, 16);
      if (shared_offset > AGX_APPLE9_MAX_SHARED_BYTES ||
          ALIGN_POT(nir->info.shared_size, 4) >
             AGX_APPLE9_MAX_SHARED_BYTES - shared_offset)
         return fail(reason,
                     "Apple9 native task grid and shared allocations exceed local capacity");
   }

   memset(layout, 0, sizeof(*layout));
   memset(layout->vertex_component, 0xff, sizeof(layout->vertex_component));
   memset(layout->primitive_component, 0xff,
          sizeof(layout->primitive_component));
   if (nir->info.stage == MESA_SHADER_MESH) {
      /* Preserve storage for any nonzero declared axis so legal body accesses
       * (e.g. max_vertices=64, max_primitives=0) stay strictly within the
       * output allocation; publication clamps both counts to (0, 0). */
      layout->max_vertices = MAX2(nir->info.mesh.max_vertices_out, 1u);
      layout->max_primitives = MAX2(nir->info.mesh.max_primitives_out, 1u);
      layout->indices_per_primitive =
         agx_apple9_mesh_indices_per_primitive(nir->info.mesh.primitive_type);
      if (nir->info.mesh.max_vertices_out > 256 ||
          nir->info.mesh.max_primitives_out > 512 ||
          !layout->indices_per_primitive)
         return fail(
            reason,
            "Apple9 native body requires point, line or triangle output with u8 indices");
   }

   bool payload = false, local_output = false;
   uint64_t max_idx_rows =
      nir->info.stage == MESA_SHADER_MESH ? agx_apple9_mesh_idx_rows(layout) : 0;
   bool idx_variable = false;
   bool v_variable = false, p_variable = false, saw_set_counts = false;
   uint32_t max_v_const = 0, max_p_const = 0;
   uint16_t idx_bucket = 0;
   uint8_t vertex[VARYING_SLOT_MAX] = {0}, primitive[VARYING_SLOT_MAX] = {0};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_load_shared ||
                intr->intrinsic == nir_intrinsic_store_shared ||
                intr->intrinsic == nir_intrinsic_shared_atomic ||
                intr->intrinsic == nir_intrinsic_shared_atomic_swap) &&
                (!nir->info.shared_size ||
                 nir_intrinsic_base(intr) >= nir->info.shared_size))
               return fail(
                  reason,
                  "Apple9 native shared IO requires an allocated byte range");
            bool is_payload_write =
               intr->intrinsic == nir_intrinsic_store_task_payload ||
               intr->intrinsic == nir_intrinsic_task_payload_atomic ||
               intr->intrinsic == nir_intrinsic_task_payload_atomic_swap;
            bool is_payload_op =
               intr->intrinsic == nir_intrinsic_load_task_payload ||
               is_payload_write;
            payload |= is_payload_op;
            local_output |=
               is_output(intr->intrinsic) ||
               intr->intrinsic ==
                  nir_intrinsic_set_vertex_and_primitive_count ||
               intr->intrinsic == nir_intrinsic_launch_mesh_workgroups;
            if (is_payload_write && nir->info.stage != MESA_SHADER_TASK)
               return fail(
                  reason,
                  "Apple9 native mesh task payload is read-only");
            if (is_payload_op) {
               if (!nir->info.task_payload_size ||
                   nir_intrinsic_base(intr) >= nir->info.task_payload_size)
                  return fail(
                     reason,
                     "Apple9 native task payload IO requires an allocated 16 KiB byte range");
               nir_src *off_src = nir_get_io_offset_src(intr);
               if (off_src && nir_src_is_const(*off_src)) {
                  unsigned access_B;
                  if (intr->intrinsic == nir_intrinsic_store_task_payload) {
                     access_B = (intr->src[0].ssa->bit_size / 8) *
                                intr->src[0].ssa->num_components;
                  } else {
                     access_B = (intr->def.bit_size / 8) *
                                intr->def.num_components;
                  }
                  uint64_t end_B = (uint64_t)nir_intrinsic_base(intr) +
                                   nir_src_as_uint(*off_src) + access_B;
                  if (end_B > nir->info.task_payload_size ||
                      end_B > AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES)
                     return fail(
                        reason,
                        "Apple9 native task payload IO exceeds 16 KiB byte range");
               }
            }
            if (intr->intrinsic ==
                   nir_intrinsic_launch_mesh_workgroups_with_payload_deref)
               return fail(
                  reason,
                  "Apple9 native body requires explicit payload loads/stores");

            if (intr->intrinsic ==
                   nir_intrinsic_set_vertex_and_primitive_count &&
                nir->info.stage != MESA_SHADER_MESH)
               return fail(reason,
                           "Apple9 mesh counts used outside a mesh stage");
            if (intr->intrinsic ==
                nir_intrinsic_set_vertex_and_primitive_count) {
               if ((nir_src_is_const(intr->src[0]) &&
                    nir_src_as_uint(intr->src[0]) >
                       nir->info.mesh.max_vertices_out) ||
                   (nir_src_is_const(intr->src[1]) &&
                    nir_src_as_uint(intr->src[1]) >
                       nir->info.mesh.max_primitives_out))
                  return fail(reason,
                              "Apple9 mesh counts exceed the output declaration");
               saw_set_counts = true;
               uint32_t v_val = 0;
               if (!v_variable) {
                  if (!mesh_count_const_or_zero_bcsel(intr->src[0], &v_val) ||
                      v_val > nir->info.mesh.max_vertices_out)
                     v_variable = true;
                  else
                     max_v_const = MAX2(max_v_const, v_val);
               }
               uint32_t p_val = 0;
               bool p_const =
                  mesh_count_const_or_zero_bcsel(intr->src[1], &p_val) &&
                  p_val <= nir->info.mesh.max_primitives_out;
               if (!p_const)
                  p_variable = true;
               else
                  max_p_const = MAX2(max_p_const, p_val);
               if (max_idx_rows > 4u && !idx_variable) {
                  if (!p_const) {
                     idx_variable = true;
                  } else if (p_val > 0) {
                     uint16_t bucket =
                        (uint16_t)(DIV_ROUND_UP(
                                      (uint64_t)p_val *
                                         layout->indices_per_primitive,
                                      64u) *
                                   4u);
                     if (!idx_bucket)
                        idx_bucket = bucket;
                     else if (idx_bucket != bucket)
                        idx_variable = true;
                  }
               }
            }
            if (intr->intrinsic == nir_intrinsic_launch_mesh_workgroups &&
                (nir->info.stage != MESA_SHADER_TASK ||
                 nir_intrinsic_base(intr)))
               return fail(
                  reason,
                  "Apple9 task grid requires the workgroup's payload base");
            if (!is_output(intr->intrinsic))
               continue;
            if (nir->info.stage != MESA_SHADER_MESH)
               return fail(reason,
                           "Apple9 mesh output used outside a mesh stage");
            unsigned offset_src = is_store(intr->intrinsic) ? 2 : 1;
            if (!nir_src_is_const(intr->src[offset_src]))
               return fail(reason,
                           "Apple9 native IO slot offsets must be constant");
            if ((uint64_t)nir_intrinsic_io_semantics(intr).location +
                   nir_src_as_uint(intr->src[offset_src]) >=
                VARYING_SLOT_MAX)
               return fail(reason, "Apple9 native IO slot offset overflows");
            unsigned slot = location(intr),
                     comp = nir_intrinsic_component(intr);
            unsigned components = intr->num_components;
            if (slot >= VARYING_SLOT_MAX || comp + components > 4)
               return fail(reason,
                           "Apple9 native IO slot/component is out of range");
            bool prim = is_primitive(intr->intrinsic);
            if (slot == VARYING_SLOT_CULL_PRIMITIVE)
               return fail(reason,
                           "Apple9 native hardware culling is not implemented");
            if (slot == VARYING_SLOT_PRIMITIVE_INDICES) {
               if (!prim)
                  return fail(
                     reason,
                     "Apple9 native index output must be per-primitive");
               if (comp + components > layout->indices_per_primitive)
                  return fail(reason,
                              "Apple9 index component shape is invalid");
               continue;
            }
            /* Clip distances, point size (points topology), and lowered
             * primitive builtins (PrimitiveID, Layer, ViewportIndex) occupy
             * per-vertex planes in the native local layout. */
            bool clip = (slot == VARYING_SLOT_CLIP_DIST0 ||
                         slot == VARYING_SLOT_CLIP_DIST1 ||
                         slot == AGX_APPLE9_CLIP_MIRROR_SLOT ||
                         slot == AGX_APPLE9_CLIP_MIRROR_SLOT + 1) && !prim;
            bool psiz = slot == VARYING_SLOT_PSIZ && !prim &&
                        nir->info.mesh.primitive_type == MESA_PRIM_POINTS;
            bool scalar_builtin = slot == VARYING_SLOT_PRIMITIVE_ID ||
                                  (!prim && (slot == VARYING_SLOT_LAYER ||
                                             slot == VARYING_SLOT_VIEWPORT));
            if ((psiz || scalar_builtin) && (comp || components != 1))
               return fail(reason,
                           "Apple9 native scalar output builtin must be scalar");
            if (slot != VARYING_SLOT_POS && !clip && !psiz && !scalar_builtin &&
                slot < VARYING_SLOT_VAR0)
               return fail(reason,
                           "Apple9 native output builtin is not implemented");
            unsigned bits = is_store(intr->intrinsic)
                               ? nir_src_bit_size(intr->src[0])
                               : intr->def.bit_size;
            if (bits != 32 || (slot == VARYING_SLOT_POS && prim))
               return fail(
                  reason,
                  "Apple9 native user/position outputs require 32-bit components");
            unsigned mask = is_store(intr->intrinsic)
                               ? nir_intrinsic_write_mask(intr)
                               : BITFIELD_MASK(components);
            (prim ? primitive : vertex)[slot] |= mask << comp;
         }
      }
   }
   unsigned local_root =
      nir->info.stage == MESA_SHADER_TASK ? key->grid_root : key->output_root;
   if (payload && local_output && key->payload_uniform / 2 == local_root)
      return fail(reason,
                  "Apple9 local root aliases the payload pointer argument");
   if (nir->info.stage == MESA_SHADER_TASK)
      return true;

   if (max_idx_rows <= 4u) {
      layout->variable_idx_rows = false;
      layout->fixed_idx_rows = 4u;
   } else if (idx_variable || key->cull_compaction) {
      layout->variable_idx_rows = true;
      layout->fixed_idx_rows = 0;
   } else {
      layout->variable_idx_rows = false;
      layout->fixed_idx_rows = idx_bucket ? idx_bucket : (uint16_t)max_idx_rows;
   }

   layout->max_emitted_vertices = 0;
   if (saw_set_counts && !v_variable) {
      if (!key->has_primitive_vertices) {
         if (max_v_const > 0 && max_v_const < layout->max_vertices)
            layout->max_emitted_vertices = (uint16_t)max_v_const;
      } else if (!p_variable) {
         uint32_t total_v = max_v_const + max_p_const;
         if (total_v > 0 && total_v < layout->max_vertices)
            layout->max_emitted_vertices = (uint16_t)total_v;
      }
   }

   /* ViewportIndex is linked as a flat varying for fragment reads AND packed
    * into the rasterizer's shared Layer/Viewport word at VARYING_SLOT_LAYER. */
   if (vertex[VARYING_SLOT_VIEWPORT] & 1)
      vertex[VARYING_SLOT_LAYER] |= 1;

   /* On Apple9, point rasterization drops primitives unless PointSize is
    * published in the UVS (PPP bit 18). Always allocate the VARYING_SLOT_PSIZ
    * plane for points topology so native completion supplies default 1.0f
    * when gl_PointSize is omitted. */
   if (nir->info.mesh.primitive_type == MESA_PRIM_POINTS)
      vertex[VARYING_SLOT_PSIZ] |= 1;

   /* Always allocate every declared gl_ClipDistance plane (and its rasterizer
    * mirror when linked to FS) so declared-but-unwritten clip distances are
    * zero-initialized at entry rather than rejecting the native path. */
   for (unsigned d = 0; d < MIN2(nir->info.clip_distance_array_size, 8u); ++d) {
      vertex[VARYING_SLOT_CLIP_DIST0 + d / 4] |= BITFIELD_BIT(d % 4);
      if (key->clip_linked)
         vertex[AGX_APPLE9_CLIP_MIRROR_SLOT + d / 4] |= BITFIELD_BIT(d % 4);
   }

   /* Output contract validated with the retained opaque mesh completion at
    * 256V/32P, 64V/512P and 64V/32P with primitive attributes (dynamic indices).
    * Culling remains provisional. Which fields fixed-function hardware reads
    * directly is unknown; revalidate when replacing that completion.
    * The index area is padded to a 16-byte count/header region. Position
    * and user values are component planes, each rounded to four vertices.
    * Culling/control reserves 16-byte-aligned four-byte slots before positions. */
   layout->primitive_count_B = agx_apple9_mesh_primitive_count_offset(
      layout->max_primitives, layout->indices_per_primitive);
   layout->vertex_count_B = layout->primitive_count_B + 4;
   layout->cull_B = layout->primitive_count_B + 16;
   layout->position_B = layout->cull_B;
   layout->vertex_pitch_B = ALIGN_POT(layout->max_vertices, 4) * 4;
   for (unsigned c = 0; c < 4; ++c)
      layout->vertex_component[VARYING_SLOT_POS][c] =
         layout->vertex_components++;
   for (unsigned slot = 0; slot < VARYING_SLOT_MAX; ++slot) {
      if (slot == VARYING_SLOT_POS)
         continue;
      u_foreach_bit(c, vertex[slot])
         layout->vertex_component[slot][c] = layout->vertex_components++;
      u_foreach_bit(c, primitive[slot])
         layout->primitive_component[slot][c] = layout->primitive_components++;
   }
   /* Multi-bucket dynamic primitive counts (variable_idx_rows) require
    * planes % 8 == 4 so (planes / 4) is odd and invertible modulo every
    * power-of-2 ring alignment G | 4096. When planes % 8 == 0, pad
    * vertex_components to (planes + 1) using unused VAR scalar planes
    * whenever a GCD multi-bucket ring plan exists and the padded layout still
    * fits in both the 32 KiB local allocation and 128-component UVS limit. */
   if (key->pad_variable_idx_planes && layout->variable_idx_rows &&
       layout->max_vertices > 0) {
      unsigned link = layout->primitive_components != 0;
      unsigned planes = ALIGN_POT(layout->vertex_components + link, 4u);
      if ((planes & 7u) == 0u) {
         unsigned target_n = planes + 1u;
         unsigned target = target_n - link;
         unsigned padded_local_B =
            layout->position_B + layout->vertex_pitch_B * target_n;
         unsigned padded_shared_off = ALIGN_POT(padded_local_B, 16);
         struct agx_apple9_mesh_layout trial = *layout;
         trial.vertex_components = target;
         if (target_n <= 4u + AGX_APPLE9_MAX_VARYING_COMPONENTS &&
             padded_local_B <= AGX_APPLE9_MAX_SHARED_BYTES &&
             ALIGN_POT(nir->info.shared_size, 4) <=
                AGX_APPLE9_MAX_SHARED_BYTES - padded_shared_off &&
             agx_apple9_mesh_ring_plan_solve(&trial, NULL)) {
            for (unsigned slot = VARYING_SLOT_VAR0 + 31;
                 layout->vertex_components < target &&
                 slot >= VARYING_SLOT_VAR0;
                 --slot) {
               if (vertex[slot] || primitive[slot])
                  continue;
               for (unsigned c = 0;
                    layout->vertex_components < target && c < 4; ++c) {
                  layout->vertex_component[slot][c] =
                     layout->vertex_components++;
               }
            }
            for (unsigned slot = VARYING_SLOT_VAR0 + 31;
                 layout->vertex_components < target &&
                 slot >= VARYING_SLOT_VAR0;
                 --slot) {
               for (unsigned c = 0;
                    layout->vertex_components < target && c < 4; ++c) {
                  if ((vertex[slot] | primitive[slot]) & BITFIELD_BIT(c))
                     continue;
                  layout->vertex_component[slot][c] =
                     layout->vertex_components++;
               }
            }
         }
      }
   }
   layout->primitive_stride_B = layout->primitive_components * 4;
   /* Primitive attributes have a separate device record. The local output
    * contract reserves one linking plane when such records are present. */
   layout->local_size_B =
      layout->position_B +
      layout->vertex_pitch_B *
         (layout->vertex_components + (layout->primitive_components != 0));
   if (layout->local_size_B > AGX_APPLE9_MAX_SHARED_BYTES)
      return fail(
         reason,
         "Apple9 native output layout exceeds the measured local allocation");
   unsigned shared_offset = ALIGN_POT(layout->local_size_B, 16);
   if (ALIGN_POT(nir->info.shared_size, 4) >
       AGX_APPLE9_MAX_SHARED_BYTES - shared_offset)
      return fail(reason,
                  "Apple9 mesh output and shared allocations exceed local capacity");
   return true;
}

static bool
lower_global_invocation_id(nir_builder *b, nir_intrinsic_instr *intr,
                           UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_global_invocation_id)
      return false;
   unsigned bit_size = intr->def.bit_size;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *group_size = nir_u2uN(b, nir_load_workgroup_size(b), bit_size);
   nir_def *group_id = nir_u2uN(b, nir_load_workgroup_id(b), bit_size);
   nir_def *local_id = nir_u2uN(b, nir_load_local_invocation_id(b), bit_size);
   nir_def *global_id =
      nir_iadd(b, nir_imul(b, group_id, group_size), local_id);
   nir_def_replace(&intr->def, global_id);
   return true;
}

static bool
lower_mesh_global_id(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, lower_global_invocation_id,
                                     nir_metadata_control_flow, NULL);
}

static void
serialize_logical_workgroup(nir_shader *nir, unsigned physical_threads,
                            bool preserve_clips, unsigned clip_distances)
{
   nir_lower_system_values(nir);
   lower_mesh_global_id(nir);
   nir_lower_halt_to_return(nir);
   nir_lower_returns(nir);
   nir_lower_workgroup_size(nir, physical_threads);
   bool progress;
   do {
      progress = nir_lower_vars_to_ssa(nir);
      progress |= nir_opt_copy_prop(nir);
      progress |= nir_opt_constant_folding(nir);
      progress |= nir_opt_dead_cf(nir);
      progress |= nir_opt_remove_phis(nir);
      progress |= nir_opt_dce(nir);
   } while (progress);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (preserve_clips) {
      nir->info.clip_distance_array_size = clip_distances;
      nir->info.cull_distance_array_size = 0;
   }
}

static bool
freeze_logical_workgroup(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   unsigned threads = *(const unsigned *)data;
   if (intr->intrinsic != nir_intrinsic_load_workgroup_size &&
       intr->intrinsic != nir_intrinsic_load_num_subgroups)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value = intr->intrinsic == nir_intrinsic_load_num_subgroups
                       ? nir_imm_int(b, DIV_ROUND_UP(threads, 32))
                       : nir_imm_ivec3(b, b->shader->info.workgroup_size[0],
                                       b->shader->info.workgroup_size[1],
                                       b->shader->info.workgroup_size[2]);
   nir_def_replace(&intr->def, value);
   return true;
}

/* Mask one application region, leaving the adjacent rendezvous converged.
 * Cross-region values are repaired after all regions have been extracted. */
static void
mask_region(nir_cursor start, nir_cursor end, unsigned threads)
{
   if (nir_cursors_equal(start, end))
      return;
   nir_cf_list user;
   start = nir_cf_extract(&user, start, end);
   nir_builder b = nir_builder_at(start);
   nir_push_if(&b,
               nir_ult_imm(&b, nir_load_local_invocation_index(&b), threads));
   b.cursor = nir_cf_reinsert(&user, b.cursor);
   nir_pop_if(&b, NULL);
}

/* A workgroup rendezvous that also orders local memory: the nested-barrier
 * flag below and native mesh completion depend on its memory semantics. */
static void
workgroup_barrier(nir_builder *b)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

/* Barriers inside application control flow, with more than one simdgroup of
 * application lanes. Workgroup barriers are uniform across the application
 * lanes, so every simdgroup holding any of them executes the same number B.
 * Simdgroups are 32 consecutive invocation indices, so the side each takes
 * below is uniform within it.
 *
 * Application lanes count their barriers; afterwards invocation 0 publishes
 * B in a word that held a sentinel, then the application side closes with
 * one rendezvous (B + 1 in all). The other simdgroups count rendezvous k and
 * read the word after each: it can only change between rendezvous B and
 * B + 1, so they see it at k = B (racing the store) or at k = B + 1, and in
 * the first case take one more rendezvous. Each simdgroup decides on one
 * read (its first lane's), so its lanes cannot see the race differently. Both
 * sides then meet at a final rendezvous and the word is cleared. Nothing
 * depends on how hardware treats simdgroups that have exited. The word is the
 * unused last word of the output count header; it reads zero again before the
 * body ends. */
#define NESTED_PENDING 0xffffffffu

static void
mask_nested(nir_function_impl *impl, unsigned threads, unsigned root,
            unsigned word)
{
   nir_variable *count =
      nir_local_variable_create(impl, glsl_uint_type(), "mesh_barriers");
   /* Count every application workgroup barrier where it executes. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (!is_workgroup_barrier(instr))
            continue;
         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_store_var(&b, count, nir_iadd_imm(&b, nir_load_var(&b, count), 1),
                       1);
      }
   }
   nir_cf_list user;
   nir_cf_extract(&user, nir_before_impl(impl), nir_after_impl(impl));
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *index = nir_load_local_invocation_index(&b);
   nir_def *first = nir_ieq_imm(&b, index, 0);
   nir_def *offset = nir_imm_int(&b, word);
   nir_store_var(&b, count, nir_imm_int(&b, 0), 1);
   nir_push_if(&b, first);
   nir_store_local_apple9_agx(&b, nir_imm_int(&b, NESTED_PENDING), offset,
                              .base = root, .bit_size = 32);
   nir_pop_if(&b, NULL);
   workgroup_barrier(&b);
   nir_push_if(&b, nir_ult_imm(&b, nir_iand_imm(&b, index, ~31u), threads));
   {
      nir_push_if(&b, nir_ult_imm(&b, index, threads));
      b.cursor = nir_cf_reinsert(&user, b.cursor);
      nir_pop_if(&b, NULL);
      nir_push_if(&b, first);
      nir_store_local_apple9_agx(&b, nir_load_var(&b, count), offset,
                                 .base = root, .bit_size = 32);
      nir_pop_if(&b, NULL);
      workgroup_barrier(&b);
   }
   nir_push_else(&b, NULL);
   {
      nir_variable *seen =
         nir_local_variable_create(impl, glsl_uint_type(), "mesh_rendezvous");
      nir_variable *published =
         nir_local_variable_create(impl, glsl_uint_type(), "mesh_published");
      nir_store_var(&b, seen, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      {
         workgroup_barrier(&b);
         nir_store_var(&b, seen, nir_iadd_imm(&b, nir_load_var(&b, seen), 1),
                       1);
         /* One value per simdgroup: lanes racing the store must not split. */
         nir_def *value = nir_read_first_invocation(
            &b, nir_load_local_apple9_agx(&b, offset, .base = root));
         nir_store_var(&b, published, value, 1);
         nir_break_if(&b, nir_ine_imm(&b, value, NESTED_PENDING));
      }
      nir_pop_loop(&b, NULL);
      /* Seen at k = B: the application still owes its closing rendezvous. */
      nir_push_if(
         &b, nir_ieq(&b, nir_load_var(&b, seen), nir_load_var(&b, published)));
      workgroup_barrier(&b);
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);
   workgroup_barrier(&b);
   nir_push_if(&b, first);
   nir_store_local_apple9_agx(&b, nir_imm_int(&b, 0), offset, .base = root,
                              .bit_size = 32);
   nir_pop_if(&b, NULL);
}

static bool
mask_mesh_body(nir_shader *nir, const struct agx_apple9_mesh_key *key,
               const struct agx_apple9_mesh_layout *layout,
               const char **reason)
{
   unsigned threads = nir->info.workgroup_size[0] *
                      nir->info.workgroup_size[1] * nir->info.workgroup_size[2];
   if (!key->physical_threads ||
       (key->physical_threads == threads &&
        nir->info.workgroup_size[1] == 1 && nir->info.workgroup_size[2] == 1))
      return true;

   /* With every application lane in simdgroup 0, application barriers only
    * order lanes of that simdgroup: shrink them to subgroup scope (as RADV
    * does for small mesh workgroups), so extra simdgroups never rendezvous
    * with the application, wherever its barriers are. */
   bool nested = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (!is_workgroup_barrier(instr))
               continue;
            nir_intrinsic_instr *barrier = nir_instr_as_intrinsic(instr);
            if (threads <= 32) {
               nir_intrinsic_set_execution_scope(barrier, SCOPE_SUBGROUP);
               if (nir_intrinsic_memory_scope(barrier) == SCOPE_WORKGROUP)
                  nir_intrinsic_set_memory_scope(barrier, SCOPE_SUBGROUP);
            } else if (block->cf_node.parent != &impl->cf_node) {
               nested = true;
            }
         }
      }
   }
   if (nested && !layout)
      return fail(
         reason, "expanded native mesh nested barriers need the output layout");

   /* Flatten the physical launch without changing the application's 3D IDs,
    * GlobalInvocationID, WorkgroupSize, or subgroup count. Because
    * apple9_nir_options.has_cs_global_id is true, nir_lower_compute_system_values
    * leaves load_global_invocation_id intact, which would read the physical
    * launch stride instead of the logical workgroup size. */
   nir_lower_system_values(nir);
   lower_mesh_global_id(nir);
   nir_lower_compute_system_values_options options = {
      .lower_cs_local_id_to_index = true,
   };
   nir_lower_compute_system_values(nir, &options);
   nir_shader_intrinsics_pass(nir, freeze_logical_workgroup,
                              nir_metadata_control_flow, &threads);
   nir_foreach_function_impl(impl, nir) {
      if (nested) {
         /* Unverified on hardware: nothing must read this header word while
          * the body runs (formation's own reads are checked on the host). */
         mask_nested(impl, threads, key->output_root,
                     layout->primitive_count_B + 12);
      } else {
         /* Converged barriers split the masked application regions.
          * CF extraction may split/merge blocks, but instruction pointers
          * survive: collect barriers first rather than iterating blocks
          * while mutating. */
         struct util_dynarray barriers;
         util_dynarray_init(&barriers, NULL);
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (is_workgroup_barrier(instr))
                  util_dynarray_append(&barriers, instr);
            }
         }
         nir_cursor start = nir_before_impl(impl);
         util_dynarray_foreach(&barriers, nir_instr *, barrier) {
            mask_region(start, nir_before_instr(*barrier), threads);
            start = nir_after_instr(*barrier);
         }
         mask_region(start, nir_after_impl(impl), threads);
         util_dynarray_fini(&barriers);
      }
      nir_progress(true, impl, nir_metadata_none);
      /* Values defined in one mask must still reach the later active region;
       * inactive lanes receive undef, which no application operation consumes. */
      nir_repair_ssa_impl(impl);
   }
   if (nested)
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   nir->info.workgroup_size[0] = key->physical_threads;
   nir->info.workgroup_size[1] = nir->info.workgroup_size[2] = 1;
   return true;
}

struct lower {
   const struct agx_apple9_mesh_key *key;
   struct agx_apple9_mesh_body_info *info;
};

static nir_def *
payload_pointer(nir_builder *b, const struct lower *s, nir_def *offset)
{
   nir_def *base =
      s->key->hw_payload
         ? nir_load_mesh_payload_base_apple9_agx(b)
         : nir_load_native_pointer_apple9_agx(b, .base = s->key->payload_uniform);
   if (s->key->payload_data_offset_B)
      offset = nir_iadd_imm(b, offset, s->key->payload_data_offset_B);
   return nir_iadd(b, nir_pack_64_2x32(b, base), nir_u2u64(b, offset));
}

static void
store_local(nir_builder *b, unsigned root, nir_def *value, nir_def *offset,
            unsigned bits)
{
   nir_store_local_apple9_agx(b, nir_u2uN(b, value, bits), nir_u2u32(b, offset),
                              .base = root, .bit_size = bits);
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower *s = data;
   const struct agx_apple9_mesh_layout *l = &s->info->layout;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      /* Preserve normal shared operations, including atomic/width lowering
       * and memory semantics. Selection uses the native output root. */
      nir_intrinsic_set_base(intr, nir_intrinsic_base(intr) +
                                     s->info->shared_offset_B);
      return true;
   case nir_intrinsic_load_task_payload: {
      nir_def *off =
         nir_iadd_imm(b, intr->src[0].ssa, nir_intrinsic_base(intr));
      nir_def *v = nir_load_global(
         b, intr->def.num_components, intr->def.bit_size,
         payload_pointer(b, s, off), .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr),
         .access = nir_intrinsic_access(intr));
      nir_def_replace(&intr->def, v);
      return true;
   }
   case nir_intrinsic_store_task_payload: {
      nir_def *off =
         nir_iadd_imm(b, intr->src[1].ssa, nir_intrinsic_base(intr));
      nir_store_global(b, intr->src[0].ssa, payload_pointer(b, s, off),
                       .align_mul = nir_intrinsic_align_mul(intr),
                       .align_offset = nir_intrinsic_align_offset(intr),
                       .write_mask = nir_intrinsic_write_mask(intr),
                       .access = nir_intrinsic_access(intr));
      break;
   }
   case nir_intrinsic_task_payload_atomic:
   case nir_intrinsic_task_payload_atomic_swap: {
      bool swap = intr->intrinsic == nir_intrinsic_task_payload_atomic_swap;
      nir_def *off =
         nir_iadd_imm(b, intr->src[0].ssa, nir_intrinsic_base(intr));
      nir_def *ptr = payload_pointer(b, s, off);
      nir_def *v = swap
         ? nir_global_atomic_swap(b, intr->def.bit_size, ptr,
                                  intr->src[1].ssa, intr->src[2].ssa,
                                  .atomic_op = nir_intrinsic_atomic_op(intr))
         : nir_global_atomic(b, intr->def.bit_size, ptr, intr->src[1].ssa,
                             .atomic_op = nir_intrinsic_atomic_op(intr));
      nir_def_replace(&intr->def, v);
      return true;
   }
   case nir_intrinsic_barrier: {
      nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (!(modes & (nir_var_mem_task_payload | nir_var_shader_out)))
         return false;
      if (modes & nir_var_mem_task_payload)
         modes = (modes & ~nir_var_mem_task_payload) | nir_var_mem_global;
      if (modes & nir_var_shader_out) {
         modes = (modes & ~nir_var_shader_out) | nir_var_mem_shared;
         if (l->primitive_components)
            modes |= nir_var_mem_global;
      }
      nir_intrinsic_set_memory_modes(intr, modes);
      return true;
   }
   case nir_intrinsic_set_vertex_and_primitive_count: {
      /* Bound runtime counts before publishing or narrowing either operand.
       * Completion must not submit channels beyond the declared layout.
       * Use a single empty shape even when only one input count is zero, or
       * when the shader declared max_vertices == 0 or max_primitives == 0. */
      nir_def *v = s->info->empty_output
                      ? nir_imm_int(b, 0)
                      : nir_umin(b, intr->src[0].ssa,
                                 nir_imm_int(b, l->max_vertices));
      nir_def *p = s->info->empty_output
                      ? nir_imm_int(b, 0)
                      : nir_umin(b, intr->src[1].ssa,
                                 nir_imm_int(b, l->max_primitives));
      nir_def *nonempty = nir_iand(b, nir_ine_imm(b, v, 0),
                                    nir_ine_imm(b, p, 0));
      v = nir_bcsel(b, nonempty, v, nir_imm_int(b, 0));
      p = nir_bcsel(b, nonempty, p, nir_imm_int(b, 0));
      nir_src_rewrite(&intr->src[0], v);
      nir_src_rewrite(&intr->src[1], p);
      nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
      /* Every supported primitive capacity fits the 16-bit logical count.
       * Its memory handoff may reserve a wider zero-extended word. */
      nir_store_local_apple9_agx(
         b, nir_u2u16(b, p), nir_imm_int(b, l->primitive_count_B),
         .base = s->key->output_root, .bit_size = s->key->primitive_count_bits);
      nir_pop_if(b, NULL);
      /* Keep both normalized count SSA operands until a complete native stage
       * contract consumes them. Body compilation emits the primitive store
       * but must not silently discard the vertex count. */
      return true;
   }
   case nir_intrinsic_launch_mesh_workgroups:
      /* Preserve the collective terminator as an explicit semantic marker.
       * Body compilation records it; a future generated completion ABI must
       * perform the three-lane export, not an inline lane-zero shortcut. */
      nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
      for (unsigned c = 0; c < 3; ++c)
         store_local(b, s->key->grid_root, nir_channel(b, intr->src[0].ssa, c),
                     nir_imm_int(b, s->key->grid_offset_B + 4 * c), 32);
      nir_pop_if(b, NULL);
      /* A structured region permits a terminating return even when the
       * original intrinsic has unreachable instructions after it. */
      nir_push_if(b, nir_imm_true(b));
      nir_end_task_apple9_agx(b);
      nir_jump(b, nir_jump_return);
      nir_pop_if(b, NULL);
      break;
   default:
      if (!is_output(intr->intrinsic))
         return false;
      bool store = is_store(intr->intrinsic),
           prim = is_primitive(intr->intrinsic);
      unsigned slot = location(intr), component = nir_intrinsic_component(intr);
      nir_def *index = intr->src[store ? 1 : 0].ssa;
      unsigned mask = store ? nir_intrinsic_write_mask(intr)
                            : BITFIELD_MASK(intr->def.num_components);
      nir_def *values[4] = {0};
      u_foreach_bit(c, mask) {
         nir_def *offset;
         unsigned bits = 32;
         if (slot == VARYING_SLOT_PRIMITIVE_INDICES) {
            offset =
               nir_iadd_imm(b, nir_imul_imm(b, index, l->indices_per_primitive),
                            component + c);
            bits = 8;
         } else if (prim) {
            unsigned channel = l->primitive_component[slot][component + c];
            offset = nir_iadd_imm(
               b, nir_imul_imm(b, index, l->primitive_stride_B), channel * 4);
         } else {
            unsigned channel = l->vertex_component[slot][component + c];
            offset = nir_iadd_imm(b, nir_imul_imm(b, index, 4),
                                  l->position_B + channel * l->vertex_pitch_B);
         }
         nir_def *address = NULL;
         if (prim && slot != VARYING_SLOT_PRIMITIVE_INDICES)
            address = nir_iadd(
               b,
               nir_pack_64_2x32(b, nir_load_mesh_primitive_base_apple9_agx(b)),
               nir_u2u64(b, offset));
         if (store) {
            nir_def *value = nir_channel(b, intr->src[0].ssa, c);
            if (address)
               nir_store_global(b, value, address, .align_mul = 4);
            else
               store_local(b, s->key->output_root, value, offset, bits);
         } else if (slot == VARYING_SLOT_PRIMITIVE_INDICES) {
            values[c] = load_local_u8(b, s->key->output_root, offset);
         } else {
            values[c] = address
                           ? nir_load_global(b, 1, 32, address, .align_mul = 4)
                           : nir_load_local_apple9_agx(
                                b, offset, .base = s->key->output_root);
         }
      }
      if (!store) {
         nir_def_replace(&intr->def,
                         nir_vec(b, values, intr->def.num_components));
         return true;
      }
      break;
   }
   nir_instr_remove(&intr->instr);
   return true;
}

bool
agx_nir_lower_apple9_mesh(nir_shader *nir,
                          const struct agx_apple9_mesh_key *key,
                          struct agx_apple9_mesh_body_info *info,
                          const char **reason)
{
   if (reason)
      *reason = NULL;
   struct agx_apple9_mesh_body_info result = {0};
   if (!info)
      return fail(reason, "Apple9 native IO requires body metadata output");
   if (!validate(nir, key, &result.layout, reason))
      return false;
   result.key = *key;
   result.shared_size_B = nir->info.shared_size;
   if (nir->info.stage == MESA_SHADER_TASK) {
      result.shared_offset_B = result.shared_size_B
                                  ? ALIGN_POT(key->grid_offset_B + 16, 16) : 0;
      result.local_allocation_B = result.shared_size_B
         ? result.shared_offset_B + ALIGN_POT(result.shared_size_B, 4)
         : 0;
   } else {
      result.shared_offset_B = result.shared_size_B
                                  ? ALIGN_POT(result.layout.local_size_B, 16) : 0;
      result.local_allocation_B = result.shared_size_B
         ? result.shared_offset_B + ALIGN_POT(result.shared_size_B, 4)
         : result.layout.local_size_B;
   }
   result.task_payload_size_B = nir->info.task_payload_size;
   result.task_payload_stride_B = ALIGN_POT(nir->info.task_payload_size, 16);
   result.empty_output =
      nir->info.stage == MESA_SHADER_MESH &&
      (key->empty_output || !nir->info.mesh.max_vertices_out ||
       !nir->info.mesh.max_primitives_out);
   memcpy(result.logical_size, nir->info.workgroup_size,
          sizeof(result.logical_size));
   result.argument_uniform_words = agx_apple9_mesh_argument_words(key);
   result.requires_native_entry = true;
   result.requires_object_completion = nir->info.stage == MESA_SHADER_TASK;
   result.requires_mesh_completion = nir->info.stage == MESA_SHADER_MESH;
   *info = result;
   struct lower s = {key, info};
   nir_shader_intrinsics_pass(nir, lower_intrinsic, nir_metadata_none, &s);
   /* The backend's shared bound describes the physical allocation containing
    * these rebased accesses. Zero retains the existing no-user-shared ABI. */
   if (result.shared_size_B)
      nir->info.shared_size = result.local_allocation_B;
   return true;
}

bool
agx_nir_apple9_object_grid_export(nir_builder *b,
                                  const struct agx_apple9_mesh_key *key)
{
   if (b->shader->info.stage != MESA_SHADER_TASK || !key ||
       key->grid_root >= 64 ||
       2 * key->grid_root < key->reserved_uniform_words ||
       (key->grid_offset_B & 3) ||
       key->grid_offset_B > AGX_APPLE9_MAX_SHARED_BYTES - 12)
      return false;
   /* Re-expressed from the user-approved object-helper decode (2026-10-14)
    * and encodings of our authored MSL operations, through our own NIR and
    * encoders. This is not derived from the opaque mesh helper.
    * Lanes 0-2 share lane 0's SIMD group. The object-grid fence completes
    * lane 0's grid stores before these loads; another lane mapping would
    * require a workgroup barrier and a newly validated caller contract. */
   nir_def *index = nir_load_local_invocation_index(b);
   nir_fence_mesh_grid_apple9_agx(b);
   nir_push_if(b, nir_ult_imm(b, index, 3));
   nir_def *word = nir_load_local_apple9_agx(
      b, nir_iadd_imm(b, nir_imul_imm(b, index, 4), key->grid_offset_B),
      .base = key->grid_root);
   nir_export_mesh_grid_word_apple9_agx(b, word);
   nir_pop_if(b, NULL);
   return true;
}

/* Region IDs cover both instructions and if conditions, so the validator can
 * reject callee SSA escaping even through a condition in the caller. */
struct object_regions {
   struct hash_table *ids;
   unsigned active, next;
};

static bool
validate_object_regions(struct exec_list *list, struct object_regions *r)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            nir_intrinsic_op op = instr->type == nir_instr_type_intrinsic
                                     ? nir_instr_as_intrinsic(instr)->intrinsic
                                     : nir_intrinsic_nop;
            bool begin = op == nir_intrinsic_begin_object_call_apple9_agx;
            bool end = op == nir_intrinsic_end_object_call_apple9_agx;
            if (begin || end) {
               if (node->parent->type != nir_cf_node_function ||
                   (begin ? r->active != 0 : r->active == 0))
                  return false;
               r->active = begin ? ++r->next : 0;
            } else if (r->active) {
               if (instr->type == nir_instr_type_phi ||
                   instr->type == nir_instr_type_call ||
                   instr->type == nir_instr_type_jump)
                  return false;
               _mesa_hash_table_insert(r->ids, instr,
                                       (void *)(uintptr_t)r->active);
            }
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (r->active)
            _mesa_hash_table_insert(r->ids, nif,
                                    (void *)(uintptr_t)r->active);
         if (!validate_object_regions(&nif->then_list, r) ||
             !validate_object_regions(&nif->else_list, r))
            return false;
      } else if (node->type == nir_cf_node_loop) {
         if (r->active ||
             !validate_object_regions(&nir_cf_node_as_loop(node)->body, r))
            return false;
      } else {
         return false;
      }
   }
   return true;
}

bool
agx_nir_lower_apple9_object_calls(nir_shader *nir, const char **reason)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   struct util_dynarray calls = UTIL_DYNARRAY_INIT;
   bool found = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         bool call = intr->intrinsic == nir_intrinsic_launch_mesh_workgroups_apple9_agx;
         if (!call && intr->intrinsic != nir_intrinsic_begin_object_call_apple9_agx &&
                      intr->intrinsic != nir_intrinsic_end_object_call_apple9_agx)
            continue;
         found = true;
         if (nir->info.stage != MESA_SHADER_TASK ||
             nir->info.workgroup_size_variable ||
             (nir->info.workgroup_size[0] != AGX_APPLE9_NATIVE_THREADS &&
              nir->info.workgroup_size[0] != AGX_APPLE9_NATIVE_SERIAL_THREADS) ||
             nir->info.workgroup_size[1] != 1 ||
             nir->info.workgroup_size[2] != 1 ||
             block->cf_node.parent->type != nir_cf_node_function) {
            util_dynarray_fini(&calls);
            return fail(reason, "object grid calls require a converged T16 or T32 leaf caller");
         }
         if (call)
            util_dynarray_append(&calls, intr);
      }
   }
   if (!found) {
      util_dynarray_fini(&calls);
      return true;
   }

   /* Expand only after all NIR motion/optimization. The semantic builder owns
    * the body; selection chooses its system values, compare and load forms. */
   nir_builder b = nir_builder_create(impl);
   util_dynarray_foreach(&calls, nir_intrinsic_instr *, call) {
      const struct agx_apple9_mesh_key key = {
         .grid_root = nir_intrinsic_base(*call),
         .grid_offset_B = nir_intrinsic_range_base(*call),
      };
      b.cursor = nir_before_instr(&(*call)->instr);
      nir_begin_object_call_apple9_agx(&b);
      if (!agx_nir_apple9_object_grid_export(&b, &key)) {
         util_dynarray_fini(&calls);
         return fail(reason, "invalid object grid local storage");
      }
      nir_end_object_call_apple9_agx(&b);
      nir_instr_remove(&(*call)->instr);
   }
   nir_progress(calls.size != 0, impl, nir_metadata_none);
   util_dynarray_fini(&calls);

   struct object_regions r = {.ids = _mesa_pointer_hash_table_create(NULL)};
   if (!r.ids)
      return fail(reason, "out of memory validating object call regions");
   bool valid = validate_object_regions(&impl->body, &r) && !r.active;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         struct hash_entry *entry = _mesa_hash_table_search(r.ids, instr);
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;
         nir_foreach_use_including_if(use, def) {
            const void *parent = nir_src_is_if(use)
                                    ? (void *)nir_src_use_if(use)
                                    : (void *)nir_src_use_instr(use);
            struct hash_entry *consumer = _mesa_hash_table_search(r.ids, parent);
            /* No SSA interface: inputs come from the callee's own semantic
             * loads. This also prevents lazy selection of a caller ALU def
             * inside the callee and later reuse of that virtual value. */
            valid &= entry ? consumer && consumer->data == entry->data
                           : consumer == NULL;
         }
      }
   }
   _mesa_hash_table_destroy(r.ids, NULL);
   return valid || fail(reason, "invalid closed NIR object call region");
}

static nir_shader *
apple9_taskless_object(const struct agx_apple9_mesh_key *key, bool guard_empty)
{
   if (!key || key->grid_root >= 64 ||
       (key->physical_threads &&
        key->physical_threads != AGX_APPLE9_NATIVE_THREADS) ||
       2 * key->grid_root < key->reserved_uniform_words ||
       key->grid_root == AGX_APPLE9_MESH_DRAW_UNIFORM / 2 ||
       (key->grid_offset_B & 3) ||
       key->grid_offset_B > AGX_APPLE9_MAX_SHARED_BYTES - 12)
      return NULL;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &apple9_nir_options,
      guard_empty ? "apple9_taskless_object_guarded" : "apple9_taskless_object");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *address = nir_pack_64_2x32(
      &b, nir_load_native_pointer_apple9_agx(
             &b, .base = AGX_APPLE9_MESH_DRAW_UNIFORM));
   nir_def *count[3];
   for (unsigned i = 0; i < 3; ++i) {
      count[i] = nir_load_global(
         &b, 1, 32, nir_iadd_imm(&b, address, 4 * i), .align_mul = 4,
         .access = ACCESS_NON_WRITEABLE);
   }
   if (guard_empty) {
      nir_def *active = nir_iand(
         &b, nir_iand(&b, nir_ine_imm(&b, count[0], 0), nir_ine_imm(&b, count[1], 0)),
         nir_ine_imm(&b, count[2], 0));
      for (unsigned i = 0; i < 3; ++i)
         count[i] = nir_bcsel(&b, active, count[i], nir_imm_int(&b, 1));
   }
   nir_launch_mesh_workgroups(&b, nir_vec(&b, count, 3));
   nir_validate_shader(b.shader, "Apple9 taskless T1 object");
   return b.shader;
}

nir_shader *
agx_nir_apple9_taskless_object(const struct agx_apple9_mesh_key *key)
{
   return apple9_taskless_object(key, false);
}

nir_shader *
agx_nir_apple9_taskless_object_guarded(const struct agx_apple9_mesh_key *key)
{
   return apple9_taskless_object(key, true);
}

static void
emit_query_add(nir_builder *b, nir_def *params_ptr, unsigned field_offset,
               nir_def *delta)
{
   nir_def *addr = nir_load_global(
      b, 1, 64, nir_iadd_imm(b, params_ptr, field_offset),
      .align_mul = 8, .access = ACCESS_NON_WRITEABLE);
   nir_if *active = nir_push_if(b, nir_ine_imm(b, addr, 0));
   active->control = nir_selection_control_dont_flatten;
   nir_def *old = nir_global_atomic(b, 32, addr, delta,
                                    .atomic_op = nir_atomic_op_iadd);
   nir_if *carry = nir_push_if(b, nir_ult(b, nir_iadd(b, old, delta), old));
   carry->control = nir_selection_control_dont_flatten;
   nir_global_atomic(b, 32, nir_iadd_imm(b, addr, 4), nir_imm_int(b, 1),
                     .atomic_op = nir_atomic_op_iadd);
   nir_pop_if(b, carry);
   nir_pop_if(b, active);
}

bool
agx_nir_lower_apple9_native_object(
   nir_shader *nir, bool enable_native_mesh,
   const struct agx_apple9_mesh_key *key,
   const struct agx_apple9_native_object_options *options,
   struct agx_apple9_mesh_body_info *info, const char **reason)
{
   if (!enable_native_mesh)
      return fail(reason, "native object development path is disabled");
   if (!key || nir->info.stage != MESA_SHADER_TASK)
      return fail(reason, "native object requires task NIR and a mesh key");

   unsigned physical_threads =
      key->physical_threads ? key->physical_threads : AGX_APPLE9_NATIVE_THREADS;
   if (physical_threads == AGX_APPLE9_NATIVE_THREADS) {
      if (!native_workgroup_valid(nir, AGX_APPLE9_NATIVE_THREADS, reason))
         return false;
   } else if (physical_threads == AGX_APPLE9_NATIVE_SERIAL_THREADS) {
      if (!native_workgroup_valid(nir, AGX_APPLE9_NATIVE_MAX_INVOCATIONS, reason))
         return false;
   } else {
      return fail(reason, "native object physical workgroup must be T16 or T32");
   }

   lower_explicit_mem_io(nir, nir_var_mem_shared);
   lower_explicit_mem_io(nir, nir_var_mem_task_payload);

   if (nir->info.task_payload_size > AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES)
      return fail(reason, "native object task payload exceeds 16 KiB hardware limit");

   unsigned min_stride = ALIGN_POT(nir->info.task_payload_size, 16);
   unsigned payload_stride_B =
      options && options->payload_stride_B ? options->payload_stride_B : min_stride;
   bool write_child_grid = options && options->write_child_grid;
   bool hw_payload = key->hw_payload || (options && options->hw_payload);
   uint16_t payload_data_offset_B =
      options && options->payload_data_offset_B ? options->payload_data_offset_B
                                                : key->payload_data_offset_B;
   if (payload_data_offset_B && payload_data_offset_B != 16)
      return fail(reason, "native object payload data offset must be 0 or 16");
   if ((payload_stride_B & 15) || payload_stride_B < min_stride ||
       payload_stride_B > AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES ||
       (payload_data_offset_B &&
        payload_stride_B > AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES - payload_data_offset_B) ||
       (hw_payload && write_child_grid && !payload_data_offset_B &&
        payload_stride_B > AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES - 16))
      return fail(reason, "native object task payload stride is invalid");

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   struct util_dynarray launches = UTIL_DYNARRAY_INIT;
   bool reads_num_workgroups = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_num_workgroups)
            reads_num_workgroups = true;
         if (intr->intrinsic ==
             nir_intrinsic_launch_mesh_workgroups_with_payload_deref) {
            util_dynarray_fini(&launches);
            return fail(reason, "native object requires explicit payload IO");
         }
         if (intr->intrinsic == nir_intrinsic_launch_mesh_workgroups) {
            if (nir_intrinsic_base(intr)) {
               util_dynarray_fini(&launches);
               return fail(reason, "Apple9 task grid requires the workgroup's payload base");
            }
            util_dynarray_append(&launches, intr);
         }
      }
   }

   uint16_t logical_size[3];
   memcpy(logical_size, nir->info.workgroup_size, sizeof(logical_size));
   unsigned logical_threads =
      logical_size[0] * logical_size[1] * logical_size[2];
   if (logical_threads > physical_threads) {
      /* Ensure every serialized logical subgroup completes all user payload
       * and shared writes before a terminating EmitMeshTasks executes, and
       * lower the termination return before serializing across subgroups. */
      util_dynarray_foreach(&launches, nir_intrinsic_instr *, launch) {
         nir_builder lb = nir_builder_at(nir_before_instr(&(*launch)->instr));
         workgroup_barrier(&lb);
         lb.cursor = nir_after_instr(&(*launch)->instr);
         nir_push_if(&lb, nir_imm_true(&lb));
         nir_jump(&lb, nir_jump_return);
         nir_pop_if(&lb, NULL);
      }
      nir_progress(launches.size != 0, impl, nir_metadata_none);
      serialize_logical_workgroup(nir, physical_threads, false, 0);
   }
   util_dynarray_fini(&launches);

   struct agx_apple9_mesh_key physical = *key;
   physical.physical_threads = physical_threads;
   physical.hw_payload = hw_payload;
   physical.payload_data_offset_B = payload_data_offset_B;
   if (!agx_nir_lower_apple9_mesh(nir, &physical, info, reason))
      return false;
   memcpy(info->logical_size, logical_size, sizeof(logical_size));
   info->task_payload_stride_B = payload_stride_B;
   info->writes_child_grid = write_child_grid;
   info->reads_num_workgroups = reads_num_workgroups;
   info->cond_render_guard = options && options->cond_render_guard;
   info->query_instrumented = options && options->query_instrumentation;
   nir_lower_returns(nir);
   if (!mask_mesh_body(nir, &physical, NULL, reason))
      return false;

   /* Extract the lowered user body when wrapping in a conditional rendering
    * predicate guard (G9) so skipped draws run zero user instructions, count
    * zero task invocations, and publish the pre-initialized (0, 0, 0) grid. */
   impl = nir_shader_get_entrypoint(nir);
   nir_cf_list user_body;
   if (info->cond_render_guard)
      nir_cf_extract(&user_body, nir_before_impl(impl), nir_after_impl(impl));

   /* Initialize the local grid record to (0, 0, 0) from physical lane 0 before
    * the user body runs so early returns, predicated draws, or shaders without
    * a dynamic launch cleanly publish an empty 0-group child grid. */
   nir_builder entry = nir_builder_at(nir_before_impl(impl));
   nir_push_if(&entry,
               nir_ieq_imm(&entry, nir_load_local_invocation_index(&entry), 0));
   for (unsigned c = 0; c < 3; ++c)
      store_local(&entry, key->grid_root, nir_imm_int(&entry, 0),
                  nir_imm_int(&entry, key->grid_offset_B + 4 * c), 32);
   nir_pop_if(&entry, NULL);

   nir_if *cond_if = NULL;
   if (info->cond_render_guard) {
      nir_def *pred_va = nir_load_ubo(
         &entry, 1, 64, nir_imm_int(&entry, options->cond_render_ubo),
         nir_imm_int(&entry, options->cond_render_pred_offset_B),
         .align_mul = 8, .range_base = options->cond_render_pred_offset_B,
         .range = 8);
      nir_def *inverted = nir_load_ubo(
         &entry, 1, 32, nir_imm_int(&entry, options->cond_render_ubo),
         nir_imm_int(&entry, options->cond_render_inv_offset_B),
         .align_mul = 4, .range_base = options->cond_render_inv_offset_B,
         .range = 4);
      nir_if *has_pred = nir_push_if(&entry, nir_ine_imm(&entry, pred_va, 0));
      has_pred->control = nir_selection_control_dont_flatten;
      nir_def *pred_val = nir_load_global(
         &entry, 1, 32, pred_va, .align_mul = 4,
         .access = ACCESS_NON_WRITEABLE);
      nir_def *pred_active = nir_ixor(&entry, nir_ine_imm(&entry, pred_val, 0),
                                      nir_ine_imm(&entry, inverted, 0));
      nir_push_else(&entry, has_pred);
      nir_def *unpred_active = nir_imm_true(&entry);
      nir_pop_if(&entry, has_pred);
      nir_def *active = nir_if_phi(&entry, pred_active, unpred_active);
      cond_if = nir_push_if(&entry, active);
      cond_if->control = nir_selection_control_dont_flatten;
   }

   if (info->query_instrumented) {
      nir_def *qptr = nir_load_ubo(
         &entry, 1, 64, nir_imm_int(&entry, options->query_ubo),
         nir_imm_int(&entry, options->query_offset_B),
         .align_mul = 8, .range_base = options->query_offset_B, .range = 8);
      nir_if *qactive = nir_push_if(&entry, nir_ine_imm(&entry, qptr, 0));
      qactive->control = nir_selection_control_dont_flatten;
      nir_push_if(&entry,
                  nir_ieq_imm(&entry, nir_load_local_invocation_index(&entry), 0));
      emit_query_add(
         &entry, qptr,
         offsetof(struct agx_apple9_mesh_query_params, task_invocations),
         nir_imm_int(&entry, logical_threads));
      nir_pop_if(&entry, NULL);
      nir_pop_if(&entry, qactive);
   }

   if (info->cond_render_guard) {
      entry.cursor = nir_cf_reinsert(&user_body, entry.cursor);
      nir_pop_if(&entry, cond_if);
   }

   nir_builder b = nir_builder_at(nir_after_impl(impl));
   /* Application stores (including payload writes and all three grid words
    * from API lane 0) finish before the compiler-owned collective sees
    * physical lanes 0..physical_threads-1. */
   workgroup_barrier(&b);
   if (options) {
      /* Normalize any partial-zero child grid (e.g. (0, 5, 2)) to canonical
       * (0, 0, 0) in both the local export record and the optional payload
       * child-grid slot before the 3-lane grid export reads local memory. */
      nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
      nir_def *g[3];
      for (unsigned c = 0; c < 3; ++c) {
         g[c] = nir_load_local_apple9_agx(
            &b, nir_imm_int(&b, key->grid_offset_B + 4 * c),
            .base = key->grid_root);
      }
      nir_def *active =
         nir_iand(&b, nir_iand(&b, nir_ine_imm(&b, g[0], 0),
                               nir_ine_imm(&b, g[1], 0)),
                  nir_ine_imm(&b, g[2], 0));
      nir_def *base =
         write_child_grid
            ? nir_pack_64_2x32(
                 &b, hw_payload
                        ? nir_load_mesh_payload_base_apple9_agx(&b)
                        : nir_load_native_pointer_apple9_agx(
                             &b, .base = key->payload_uniform))
            : NULL;
      unsigned child_grid_off_B =
         payload_data_offset_B ? 0u : payload_stride_B;
      for (unsigned c = 0; c < 3; ++c) {
         nir_def *word = nir_bcsel(&b, active, g[c], nir_imm_int(&b, 0));
         store_local(&b, key->grid_root, word,
                     nir_imm_int(&b, key->grid_offset_B + 4 * c), 32);
         if (write_child_grid) {
            nir_store_global(&b, word,
                             nir_iadd_imm(&b, base, child_grid_off_B + 4 * c),
                             .align_mul = 4);
         }
      }
      nir_pop_if(&b, NULL);
      workgroup_barrier(&b);
   }
   if (info->task_payload_size_B || write_child_grid) {
      nir_barrier(&b, .memory_scope = SCOPE_DEVICE,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_global);
   }
   nir_launch_mesh_workgroups_apple9_agx(&b, .base = key->grid_root,
                                         .range_base = key->grid_offset_B);
   info->requires_object_completion = false;
   nir_progress(true, impl, nir_metadata_none);
   nir_validate_shader(nir, "Apple9 native object workgroup expansion");
   return true;
}

/* =========================================================================
 * Native MESH Lowering & Hardware Completion (Unified T32 Publication)
 * ========================================================================= */

static bool
eligible(nir_shader *nir, unsigned physical_threads, bool allow_task_payload,
         const char **reason)
{
   if (allow_task_payload &&
       nir->info.task_payload_size > AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES)
      return fail(reason, "native mesh task payload exceeds 16 KiB hardware limit");
   if (nir->info.stage != MESA_SHADER_MESH ||
       (!allow_task_payload && nir->info.task_payload_size) ||
       !agx_apple9_mesh_indices_per_primitive(nir->info.mesh.primitive_type) ||
       nir->info.mesh.max_vertices_out > 256 ||
       nir->info.mesh.max_primitives_out > 256)
      return fail(reason, "native mesh requires V0..256 P0..256 points, lines or triangles");
   if (physical_threads != AGX_APPLE9_NATIVE_SERIAL_THREADS)
      return fail(reason, "native mesh physical workgroup must be T32");
   if (!native_workgroup_valid(nir, AGX_APPLE9_NATIVE_MAX_INVOCATIONS, reason))
      return false;
   return true;
}

/* Point size does not participate in line or triangle rasterization. Strip
 * constant-offset stores before body IO validation so shaders writing
 * gl_PointSize in gl_PerVertex are not rejected; indirect offsets and loads
 * remain for the IO validator to decline. */
static bool
drop_unused_point_size(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_per_vertex_output)
      return false;
   if (!nir_src_is_const(intr->src[2]))
      return false;
   uint64_t slot = nir_intrinsic_io_semantics(intr).location +
                   (uint64_t)nir_src_as_uint(intr->src[2]);
   if (slot != VARYING_SLOT_PSIZ)
      return false;
   nir_instr_remove(&intr->instr);
   return true;
}

/* Apple9 hardware drops points with size >= 512.0 and requires >= 1.0.
 * Clamp authored gl_PointSize stores to [1.0, 511.9375], matching the
 * vertex shader path (apple9_lower_point_size). */
static bool
clamp_point_size(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_per_vertex_output)
      return false;
   if (!nir_src_is_const(intr->src[2]))
      return false;
   uint64_t slot = nir_intrinsic_io_semantics(intr).location +
                   (uint64_t)nir_src_as_uint(intr->src[2]);
   if (slot != VARYING_SLOT_PSIZ || intr->num_components != 1 ||
       nir_intrinsic_component(intr) || nir_src_bit_size(intr->src[0]) != 32)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *size =
      nir_fmin(b, nir_fmax(b, intr->src[0].ssa, nir_imm_float(b, 1.0f)),
               nir_imm_float(b, 511.9375f));
   nir_src_rewrite(&intr->src[0], size);
   return true;
}

/* Keep the actual vertex count in compiler-owned local storage. The body
 * lowerer leaves the count marker so completion can consume both operands. */
static bool
consume_count(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct agx_apple9_mesh_body_info *info = data;
   if (intr->intrinsic == nir_intrinsic_set_vertex_and_primitive_count) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
      nir_store_local_apple9_agx(b, intr->src[0].ssa,
                                 nir_imm_int(b, info->layout.vertex_count_B),
                                 .base = info->key.output_root, .bit_size = 32);
      nir_pop_if(b, NULL);
      nir_instr_remove(&intr->instr);
      return true;
   }
   return false;
}

nir_def *
agx_nir_apple9_index_publication_lanes(nir_builder *b, nir_def *primitives,
                                       unsigned k)
{
   assert(k >= 1 && k <= 3);
   nir_def *bytes = nir_imul_imm(b, primitives, k);
   /* Counts are normalized before publication; one lane retains the empty
    * handoff used by the existing native path. */
   return nir_umax_imm(b, nir_ushr_imm(b, nir_iadd_imm(b, bytes, 3), 2), 1);
}

static void
device_fence(nir_builder *b)
{
   nir_barrier(b, .memory_scope = SCOPE_DEVICE,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_global);
}

struct primitive_lower {
   uint64_t mask;
   unsigned vertex_base;
};

static bool
lower_primitive_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct primitive_lower *lower = data;
   uint64_t mask = lower->mask;
   bool store = intr->intrinsic == nir_intrinsic_store_per_primitive_output;
   if (!store && intr->intrinsic != nir_intrinsic_load_per_primitive_output)
      return false;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned slot = sem.location + nir_src_as_uint(intr->src[store ? 2 : 1]);
   if (slot >= 64 || !(mask & BITFIELD64_BIT(slot)))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   sem.location = slot;
   sem.num_slots = 1;
   nir_def *vertex =
      nir_iadd_imm(b, intr->src[store ? 1 : 0].ssa, lower->vertex_base);
   if (store) {
      nir_def *value = intr->src[0].ssa;
      nir_store_per_vertex_output(
         b, value, vertex, nir_imm_int(b, 0),
         .base = nir_intrinsic_base(intr), .range = 1,
         .component = nir_intrinsic_component(intr),
         .write_mask = nir_intrinsic_write_mask(intr),
         .src_type = nir_intrinsic_src_type(intr),
         .io_semantics = sem);
      nir_instr_remove(&intr->instr);
   } else {
      nir_def *value = nir_load_per_vertex_output(
         b, intr->def.num_components, 32, vertex, nir_imm_int(b, 0),
         .base = nir_intrinsic_base(intr), .range = 1,
         .component = nir_intrinsic_component(intr),
         .dest_type = nir_intrinsic_dest_type(intr), .io_semantics = sem);
      nir_def_replace(&intr->def, value);
   }
   return true;
}

static bool
primitive_outputs(nir_shader *nir, bool allow_layer_viewport,
                  bool allow_hw_prim, bool force_hw_prim, uint64_t *mask,
                  const char **reason)
{
   uint64_t vertex = 0;
   *mask = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_set_vertex_and_primitive_count &&
                nir_src_is_const(intr->src[0]) &&
                nir_src_as_uint(intr->src[0]) > nir->info.mesh.max_vertices_out)
               return fail(reason, "primitive vertex counts exceed the original declaration");
            bool store = intr->intrinsic == nir_intrinsic_store_per_primitive_output ||
                         intr->intrinsic == nir_intrinsic_store_per_vertex_output;
            bool prim = intr->intrinsic == nir_intrinsic_store_per_primitive_output ||
                        intr->intrinsic == nir_intrinsic_load_per_primitive_output;
            if (!store && !prim && intr->intrinsic != nir_intrinsic_load_per_vertex_output)
               continue;
            unsigned offset = store ? 2 : 1;
            if (!nir_src_is_const(intr->src[offset]))
               return fail(reason, "primitive outputs require constant IO slots");
            uint64_t slot = nir_intrinsic_io_semantics(intr).location +
                            (uint64_t)nir_src_as_uint(intr->src[offset]);
            if (slot >= 64)
               return fail(reason, "primitive output IO slot is unsupported");
            if (!prim) {
               vertex |= BITFIELD64_BIT(slot);
               continue;
            }
            if (slot == VARYING_SLOT_PRIMITIVE_INDICES)
               continue;
            bool user = slot >= VARYING_SLOT_VAR0 && slot <= VARYING_SLOT_VAR31;
            bool cull = slot == VARYING_SLOT_CULL_PRIMITIVE;
            bool layer_vp = allow_layer_viewport &&
                            (slot == VARYING_SLOT_LAYER ||
                             slot == VARYING_SLOT_VIEWPORT);
            if (cull)
               return fail(reason, "primitive vertex copies require separately lowered culling");
            if (!user && !layer_vp && slot != VARYING_SLOT_PRIMITIVE_ID)
               return fail(reason, "primitive output builtin is unsupported");
            unsigned bits = store ? nir_src_bit_size(intr->src[0]) : intr->def.bit_size;
            if (bits != 32)
               return fail(reason, "primitive outputs require 32-bit components");
            if (!user && (intr->num_components != 1 || nir_intrinsic_component(intr)))
               return fail(reason, "primitive output builtin must be scalar");
            *mask |= BITFIELD64_BIT(slot);
         }
      }
   }
   if (!*mask)
      return true;
   /* Hardware 0xd0 per-primitive output plane carries VAR0..31 and
    * PRIMITIVE_ID directly in the hardware parameter heap (GET_SR 0xe2/0xe3),
    * lifting both V + P <= 256 and vertex/primitive slot collisions while
    * keeping Layer/ViewportIndex on the rasterizer UVS plane. */
   const uint64_t hw_eligible =
      VARYING_BIT_PRIMITIVE_ID | BITFIELD64_RANGE(VARYING_SLOT_VAR0, 32);
   uint64_t user_prim = *mask & hw_eligible;
   unsigned vbase = nir->info.mesh.max_vertices_out;
   unsigned pcount = MAX2(nir->info.mesh.max_primitives_out, 1u);
   bool use_hw_prim =
      allow_hw_prim && user_prim &&
      (force_hw_prim || vbase + pcount >= 256 || (user_prim & vertex) != 0);
   if (use_hw_prim)
      *mask &= ~user_prim;
   if (!*mask)
      return true;
   if (vbase + pcount > 256)
      return fail(reason, "primitive vertex copies exceed 256 native vertices");
   if (*mask & vertex)
      return fail(reason, "primitive and vertex outputs cannot share a slot");
   struct primitive_lower lower = {
      .mask = *mask,
      .vertex_base = vbase,
   };
   nir_shader_intrinsics_pass(nir, lower_primitive_output, nir_metadata_none, &lower);
   nir->info.per_primitive_outputs &= ~*mask;
   /* Keep runtime count normalization bounded by the application's
    * original declaration, before expanding the allocation. */
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_set_vertex_and_primitive_count)
               continue;
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_src_rewrite(&intr->src[0], nir_umin_imm(
               &b, intr->src[0].ssa, nir->info.mesh.max_vertices_out));
         }
      }
   }
   nir->info.mesh.max_vertices_out = vbase + pcount;
   return true;
}

/* A flat per-primitive value can use the normal varying plane when the
 * provoking vertex belongs only to that primitive. Preserve every original
 * vertex component (including flat per-vertex attributes and clip mirrors),
 * and change only that corner's index. Smooth interpolation is unchanged.
 *
 * Primitive body stores start at the declared vertex maximum. The compact
 * destination starts at the actual vertex count, so it can overlap those
 * stores. Read each round's primitive values before any lane overwrites them;
 * ascending rounds cannot overwrite a later round's source. Original vertex
 * rows always precede all destinations and need no temporary copy.
 */
static nir_def *
duplicate_primitive_vertices(nir_builder *b,
                             const struct agx_apple9_mesh_body_info *info,
                             nir_def *lane, nir_def *vertices,
                             nir_def *primitives, unsigned threads)
{
   const struct agx_apple9_mesh_layout *l = &info->layout;
   unsigned root = info->key.output_root;
   nir_def *corner = nir_bcsel(b, nir_ine_imm(b, nir_load_provoking_last(b), 0),
                              nir_imm_int(b, l->indices_per_primitive - 1),
                              nir_imm_int(b, 0));
   for (unsigned first = 0; first < l->max_primitives; first += threads) {
      nir_def *p = nir_iadd_imm(b, lane, first);
      nir_def *active = nir_ult(b, p, primitives);
      nir_def *dst = nir_iadd(b, vertices, p);
      nir_def *byte = nir_iadd(b, nir_imul_imm(b, p, l->indices_per_primitive), corner);
      nir_def *value[VARYING_SLOT_MAX][4] = {0};
      nir_def *undefined = nir_undef(b, 1, 32);
      nir_push_if(b, active);
      nir_def *word = nir_load_local_apple9_agx(
         b, nir_iand_imm(b, byte, ~3), .base = root);
      nir_def *vertex = nir_iand_imm(b, nir_ushr(b, word,
         nir_imul_imm(b, nir_iand_imm(b, byte, 3), 8)), 0xff);
      for (unsigned slot = 0; slot < VARYING_SLOT_MAX; ++slot) {
         bool primitive = slot < 64 && (info->primitive_vertices & BITFIELD64_BIT(slot));
         for (unsigned c = 0; c < 4; ++c) {
            unsigned component = l->vertex_component[slot][c];
            if (component == AGX_APPLE9_MESH_UNUSED)
               continue;
            unsigned plane = agx_apple9_mesh_plane_offset(l, slot, c);
            nir_def *src = primitive ? nir_iadd_imm(b, p, info->original_max_vertices)
                                     : vertex;
            nir_def *v = nir_load_local_apple9_agx(
               b, nir_iadd_imm(b, nir_imul_imm(b, src, 4), plane), .base = root);
            if (primitive)
               value[slot][c] = v;
            else
               nir_store_local_apple9_agx(
                  b, v, nir_iadd_imm(b, nir_imul_imm(b, dst, 4), plane),
                  .base = root, .bit_size = 32);
         }
      }
      nir_pop_if(b, NULL);
      u_foreach_bit64(slot, info->primitive_vertices) {
         for (unsigned c = 0; c < 4; ++c) {
            if (value[slot][c])
               value[slot][c] = nir_if_phi(b, value[slot][c], undefined);
         }
      }
      workgroup_barrier(b);
      nir_push_if(b, active);
      u_foreach_bit64(slot, info->primitive_vertices) {
         for (unsigned c = 0; c < 4; ++c) {
            if (!value[slot][c])
               continue;
            unsigned plane = agx_apple9_mesh_plane_offset(l, slot, c);
            nir_store_local_apple9_agx(
               b, value[slot][c], nir_iadd_imm(b, nir_imul_imm(b, dst, 4), plane),
               .base = root, .bit_size = 32);
         }
      }
      nir_store_local_apple9_agx(b, dst, byte, .base = root, .bit_size = 8);
      nir_pop_if(b, NULL);
   }
   workgroup_barrier(b);
   return nir_iadd(b, vertices, primitives);
}

/* Pack the rasterizer's shared Layer/Viewport word into VARYING_SLOT_LAYER:
 * layer in the low 16 bits, viewport index in the high 16 bits, matching
 * apple9_lower_layer_viewport_output() in the vertex path. */
static void
pack_layer_viewport(nir_builder *b, const struct agx_apple9_mesh_body_info *info,
                    nir_def *lane, nir_def *vertices, unsigned physical_threads,
                    bool has_layer)
{
   const struct agx_apple9_mesh_layout *l = &info->layout;
   unsigned root = info->key.output_root;
   unsigned layer_plane = agx_apple9_mesh_plane_offset(l, VARYING_SLOT_LAYER, 0);
   bool has_vp = l->vertex_component[VARYING_SLOT_VIEWPORT][0] != AGX_APPLE9_MESH_UNUSED;
   unsigned vp_plane =
      has_vp ? agx_apple9_mesh_plane_offset(l, VARYING_SLOT_VIEWPORT, 0) : 0;

   for (unsigned first = 0; first < l->max_vertices; first += physical_threads) {
      nir_def *v = nir_iadd_imm(b, lane, first);
      nir_push_if(b, nir_ult(b, v, vertices));
      nir_def *off = nir_imul_imm(b, v, 4);
      nir_def *word = nir_imm_int(b, 0);
      if (has_layer) {
         nir_def *layer = nir_load_local_apple9_agx(
            b, nir_iadd_imm(b, off, layer_plane), .base = root);
         word = nir_iand_imm(b, layer, 0xffff);
      }
      if (has_vp) {
         nir_def *vp = nir_load_local_apple9_agx(
            b, nir_iadd_imm(b, off, vp_plane), .base = root);
         nir_def *shifted = nir_ishl_imm(b, vp, 16);
         word = has_layer ? nir_ior(b, word, shifted) : shifted;
      }
      nir_store_local_apple9_agx(b, word, nir_iadd_imm(b, off, layer_plane),
                                 .base = root, .bit_size = 32);
      nir_pop_if(b, NULL);
   }
   workgroup_barrier(b);
}

/* Local planes stay in semantic/component order for shader output reads.
 * U channels use the fragment linker's interpolation groups instead. */
static bool
varying_layout(const struct agx_apple9_mesh_body_info *info,
               const struct agx_apple9_native_mesh_options *options,
               struct agx_apple9_varying_layout *varyings,
               const char **reason)
{
   const struct agx_apple9_mesh_layout *layout = &info->layout;
   memset(varyings, 0, sizeof(*varyings));
   if (layout->primitive_components &&
       (!options || !options->attributes ||
        (!options->hw_primitive_outputs && !options->primitive_vertices)))
      return fail(reason, "native mesh primitive attributes are disabled");
   unsigned count = 0;
   uint64_t flat = (options ? options->outputs_flat : 0) |
                   info->primitive_vertices |
                   VARYING_BIT_PRIMITIVE_ID | VARYING_BIT_VIEWPORT;
   uint64_t linear = options ? options->outputs_linear : 0;
   for (unsigned slot = 0; slot < VARYING_SLOT_MAX; ++slot) {
      /* Link clip distances only when the fragment stage reads them. The
       * rasterizer then consumes distinct mirror planes; excluding those
       * from the varyings keeps the stride equal to the PPP output count.
       * PointSize and the packed Layer/Viewport word are rasterizer-only. */
      bool clip = slot == VARYING_SLOT_CLIP_DIST0 || slot == VARYING_SLOT_CLIP_DIST1;
      bool mirror = slot == AGX_APPLE9_CLIP_MIRROR_SLOT ||
                    slot == AGX_APPLE9_CLIP_MIRROR_SLOT + 1;
      if (slot == VARYING_SLOT_POS || slot == VARYING_SLOT_PSIZ ||
          slot == VARYING_SLOT_LAYER || (clip && !info->clip_linked) ||
          (mirror && info->clip_linked))
         continue;
      for (unsigned c = 0; c < 4; ++c) {
         if (layout->vertex_component[slot][c] == AGX_APPLE9_MESH_UNUSED)
            continue;
         if (slot >= ARRAY_SIZE(varyings->mask) ||
             !agx_apple9_varying_supported(slot))
            return fail(reason, "native mesh varying location is unsupported");
         varyings->mask[slot] |= BITFIELD_BIT(c);
         ++count;
      }
      if (slot < ARRAY_SIZE(varyings->mask) && varyings->mask[slot])
         varyings->group[slot] = agx_apple9_varying_group(flat, linear, slot);
   }
   if (count && (!options || !options->attributes))
      return fail(reason, "native mesh attributes development path is disabled");
   if (count > AGX_APPLE9_MAX_VARYING_COMPONENTS)
      return fail(reason, "native mesh exceeds 124 user varying scalars");
   varyings->count = count;
   return true;
}

/* Per-vertex cull distances share CLIP_DIST0/1 with the clip distances,
 * after them. They are not rasterizer outputs on the native path: move them
 * into compiler-owned shared storage at state->base, one float per vertex
 * and plane, so the output planes keep matching the PPP output count. */
struct cull_storage {
   unsigned clip, cull, base;
   bool keep_outputs, failed;
};

static bool
move_cull_distance(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct cull_storage *st = data;
   bool store = intr->intrinsic == nir_intrinsic_store_per_vertex_output;
   if (!store && intr->intrinsic != nir_intrinsic_load_per_vertex_output &&
       intr->intrinsic != nir_intrinsic_load_output &&
       intr->intrinsic != nir_intrinsic_store_output)
      return false;
   unsigned location = nir_intrinsic_io_semantics(intr).location;
   if (location != VARYING_SLOT_CLIP_DIST0 && location != VARYING_SLOT_CLIP_DIST1)
      return false;
   nir_src *offset_src = nir_get_io_offset_src(intr);
   if (!nir_src_is_const(*offset_src)) {
      st->failed = true;
      return false;
   }
   unsigned first = 4 * (location - VARYING_SLOT_CLIP_DIST0 +
                         nir_src_as_uint(*offset_src)) +
                    nir_intrinsic_component(intr);
   unsigned mask = store ? nir_intrinsic_write_mask(intr)
                         : BITFIELD_MASK(intr->def.num_components);
   unsigned cull_mask = 0;
   u_foreach_bit(c, mask) {
      if (first + c >= st->clip && first + c < st->clip + st->cull)
         cull_mask |= BITFIELD_BIT(c);
   }
   if (!cull_mask)
      return false;
   if (!store) {
      if (intr->intrinsic != nir_intrinsic_load_per_vertex_output) {
         st->failed = true;
         return false;
      }
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *vertex = intr->src[0].ssa;
      nir_def *slot_off = intr->src[1].ssa;
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      unsigned base_comp = nir_intrinsic_component(intr);
      nir_alu_type dest_type = nir_intrinsic_dest_type(intr);
      nir_def *comps[4] = {0};
      for (unsigned c = 0; c < intr->def.num_components; ++c) {
         if (cull_mask & BITFIELD_BIT(c)) {
            unsigned plane = first + c - st->clip;
            nir_def *offset = nir_imul_imm(
               b, nir_iadd_imm(b, nir_imul_imm(b, vertex, st->cull), plane), 4);
            comps[c] = nir_load_shared(b, 1, 32, offset,
                                       .base = st->base, .align_mul = 4);
         } else {
            /* Narrow remaining ClipDistance lanes to scalar loads so validate()
             * never allocates phantom vertex planes for redirected CullDistance
             * lanes. */
            comps[c] = nir_load_per_vertex_output(
               b, 1, intr->def.bit_size, vertex, slot_off,
               .base = nir_intrinsic_base(intr),
               .range = nir_intrinsic_range(intr),
               .component = base_comp + c, .dest_type = dest_type,
               .io_semantics = sem);
         }
      }
      nir_def *vec = nir_vec(b, comps, intr->def.num_components);
      nir_def_replace(&intr->def, vec);
      return true;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *vertex = intr->src[1].ssa;
   u_foreach_bit(c, cull_mask) {
      unsigned plane = first + c - st->clip;
      nir_def *offset = nir_imul_imm(b, nir_iadd_imm(b, nir_imul_imm(b, vertex, st->cull),
                                                     plane), 4);
      nir_store_shared(b, nir_channel(b, intr->src[0].ssa, c), offset,
                       .base = st->base, .align_mul = 4);
   }
   if (!st->keep_outputs) {
      if (mask & ~cull_mask)
         nir_intrinsic_set_write_mask(intr, mask & ~cull_mask);
      else
         nir_instr_remove(&intr->instr);
   }
   return true;
}

/* Mirror each clip-distance store into the private slots, so the linked
 * varying and the rasterizer copy have separate planes and the mesh plane
 * count stays equal to the PPP output count. */
struct clip_mirror {
   unsigned distances;
   bool failed;
};

static bool
mirror_clip_distance(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct clip_mirror *clip = data;
   if (intr->intrinsic != nir_intrinsic_store_per_vertex_output)
      return false;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_CLIP_DIST0 && sem.location != VARYING_SLOT_CLIP_DIST1)
      return false;
   /* This pass runs before the general output-IO validator. An unsupported
    * indirect slot must decline the native path before reading an immediate. */
   if (!nir_src_is_const(intr->src[2])) {
      clip->failed = true;
      return false;
   }
   uint64_t first = 4 * ((uint64_t)sem.location - VARYING_SLOT_CLIP_DIST0 +
                        nir_src_as_uint(intr->src[2])) + nir_intrinsic_component(intr);
   b->cursor = nir_after_instr(&intr->instr);
   u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
      uint64_t d = first + c;
      if (d >= clip->distances)
         continue;
      nir_io_semantics mirror = {
         .location = AGX_APPLE9_CLIP_MIRROR_SLOT + d / 4, .num_slots = 1,
      };
      nir_store_per_vertex_output(b, nir_channel(b, intr->src[0].ssa, c), intr->src[1].ssa,
                                  nir_imm_int(b, 0), .component = d % 4, .write_mask = 1,
                                  .src_type = nir_type_float32, .io_semantics = mirror);
   }
   return true;
}

struct primitive_cull_storage {
   unsigned base;
   bool written, failed;
};

static bool
move_primitive_cull(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct primitive_cull_storage *st = data;
   bool store = intr->intrinsic == nir_intrinsic_store_per_primitive_output;
   if ((!store && intr->intrinsic != nir_intrinsic_load_per_primitive_output) ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_CULL_PRIMITIVE)
      return false;

   if (store) {
      if (!nir_src_is_const(intr->src[2]) || nir_src_as_uint(intr->src[2]) ||
          intr->num_components != 1 || nir_intrinsic_component(intr) ||
          nir_intrinsic_write_mask(intr) != 1 ||
          (nir_src_bit_size(intr->src[0]) != 1 &&
           nir_src_bit_size(intr->src[0]) != 32)) {
         st->failed = true;
         return false;
      }
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *value = intr->src[0].ssa;
      if (value->bit_size == 1)
         value = nir_b2i32(b, value);
      nir_store_shared(b, value, nir_imul_imm(b, intr->src[1].ssa, 4),
                       .base = st->base, .align_mul = 4, .write_mask = 1);
      nir_instr_remove(&intr->instr);
      st->written = true;
      return true;
   }

   /* Support EXT mesh gl_CullPrimitiveEXT readback from shared storage. */
   if (!nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1]) ||
       intr->def.num_components != 1 || nir_intrinsic_component(intr) ||
       (intr->def.bit_size != 1 && intr->def.bit_size != 32)) {
      st->failed = true;
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *val = nir_load_shared(b, 1, 32, nir_imul_imm(b, intr->src[0].ssa, 4),
                                  .base = st->base, .align_mul = 4);
   if (intr->def.bit_size == 1)
      val = nir_ine_imm(b, val, 0);
   nir_def_replace(&intr->def, val);
   st->written = true;
   return true;
}

/* CullPrimitive and CullDistance are independent reasons to cull a primitive
 * (point, line, or triangle). Cull distances cull when all K vertices are
 * negative for some plane. Surviving primitives are compacted in-place (index
 * bytes, primitive_vertices slots, and hardware 0xd0 records) so culled
 * primitives are physically eliminated before publication — working identically
 * for points, lines, triangles, wireframe, and conservative rasterization. */
static void
cull_primitives(nir_builder *b, const struct agx_apple9_mesh_body_info *info,
                nir_def *lane, nir_def **vertices_io, nir_def **primitives_io)
{
   const struct agx_apple9_mesh_layout *l = &info->layout;
   const unsigned root = info->key.output_root;
   const unsigned k = l->indices_per_primitive;
   const unsigned cull_B = info->shared_offset_B + info->cull_B;

   nir_variable *p_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "cull_p");
   nir_variable *out_p_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "cull_out_p");

   nir_push_if(b, nir_ieq_imm(b, lane, 0));
   nir_store_var(b, p_var, nir_imm_int(b, 0), 1);
   nir_store_var(b, out_p_var, nir_imm_int(b, 0), 1);

   nir_def *prim_base =
      l->primitive_components
         ? nir_pack_64_2x32(b, nir_load_mesh_primitive_base_apple9_agx(b))
         : NULL;

   nir_push_loop(b);
   {
      nir_def *p = nir_load_var(b, p_var);
      nir_push_if(b, nir_uge(b, p, *primitives_io));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);

      nir_def *src_byte = nir_imul_imm(b, p, k);
      nir_def *v[3] = {0};
      for (unsigned i = 0; i < k; ++i)
         v[i] = load_local_u8(b, root, nir_iadd_imm(b, src_byte, i));

      nir_def *culled = nir_imm_false(b);
      if (info->cull_primitive) {
         nir_def *offset = nir_iadd_imm(
            b, nir_imul_imm(b, p, 4),
            info->shared_offset_B + info->cull_primitive_B);
         culled = nir_ine_imm(
            b, nir_load_local_apple9_agx(b, offset, .base = root), 0);
      }
      for (unsigned d = 0; d < info->cull_distances; ++d) {
         nir_def *all = nir_imm_true(b);
         for (unsigned i = 0; i < k; ++i) {
            nir_def *offset = nir_iadd_imm(
               b, nir_imul_imm(b, v[i], 4 * info->cull_distances),
               cull_B + 4 * d);
            nir_def *value = nir_load_local_apple9_agx(b, offset, .base = root);
            all = nir_iand(b, all, nir_flt_imm(b, value, 0));
         }
         culled = nir_ior(b, culled, all);
      }

      nir_push_if(b, nir_inot(b, culled));
      {
         nir_def *dst_p = nir_load_var(b, out_p_var);
         nir_push_if(b, nir_ine(b, dst_p, p));
         {
            nir_def *dst_byte = nir_imul_imm(b, dst_p, k);
            for (unsigned i = 0; i < k; ++i) {
               nir_store_local_apple9_agx(b, v[i], nir_iadd_imm(b, dst_byte, i),
                                          .base = root, .bit_size = 8);
            }
            if (info->primitive_vertices) {
               nir_def *src_row = nir_imul_imm(
                  b, nir_iadd_imm(b, p, info->original_max_vertices), 4);
               nir_def *dst_row = nir_imul_imm(
                  b, nir_iadd_imm(b, dst_p, info->original_max_vertices), 4);
               u_foreach_bit64(slot, info->primitive_vertices) {
                  for (unsigned c = 0; c < 4; ++c) {
                     if (l->vertex_component[slot][c] == AGX_APPLE9_MESH_UNUSED)
                        continue;
                     unsigned plane = agx_apple9_mesh_plane_offset(l, slot, c);
                     nir_def *val = nir_load_local_apple9_agx(
                        b, nir_iadd_imm(b, src_row, plane), .base = root);
                     nir_store_local_apple9_agx(
                        b, val, nir_iadd_imm(b, dst_row, plane),
                        .base = root, .bit_size = 32);
                  }
               }
            }
            if (l->primitive_components) {
               nir_def *src_rec = nir_iadd(
                  b, prim_base,
                  nir_u2u64(b, nir_imul_imm(b, p, l->primitive_stride_B)));
               nir_def *dst_rec = nir_iadd(
                  b, prim_base,
                  nir_u2u64(b, nir_imul_imm(b, dst_p, l->primitive_stride_B)));
               for (unsigned w = 0; w < l->primitive_components; ++w) {
                  nir_def *val = nir_load_global(
                     b, 1, 32, nir_iadd_imm(b, src_rec, w * 4), .align_mul = 4);
                  nir_store_global(
                     b, val, nir_iadd_imm(b, dst_rec, w * 4), .align_mul = 4);
               }
            }
         }
         nir_pop_if(b, NULL);
         nir_store_var(b, out_p_var, nir_iadd_imm(b, dst_p, 1), 1);
      }
      nir_pop_if(b, NULL);

      nir_store_var(b, p_var, nir_iadd_imm(b, p, 1), 1);
   }
   nir_pop_loop(b, NULL);

   nir_def *final_p = nir_load_var(b, out_p_var);
   nir_store_local_apple9_agx(
      b, final_p, nir_imm_int(b, l->primitive_count_B),
      .base = root, .bit_size = info->key.primitive_count_bits);
   nir_push_if(b, nir_ieq_imm(b, final_p, 0));
   nir_store_local_apple9_agx(
      b, nir_imm_int(b, 0), nir_imm_int(b, l->vertex_count_B),
      .base = root, .bit_size = 32);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);

   workgroup_barrier(b);

   nir_def *new_p = nir_load_local_apple9_agx(
      b, nir_imm_int(b, l->primitive_count_B), .base = root);
   if (info->key.primitive_count_bits == 16)
      new_p = nir_iand_imm(b, new_p, 0xffff);
   *primitives_io = new_p;
   *vertices_io = nir_load_local_apple9_agx(
      b, nir_imm_int(b, l->vertex_count_B), .base = root);
}

/* nir_shader_gather_info resets clip/cull_distance_array_size when IO is
 * already lowered without nir_var_shader_out variables. Preserve the
 * remaining rasterizer clip-distance count across internal re-gathers. */
static void
gather_mesh_info_preserving_clips(nir_shader *nir, unsigned clip_distances)
{
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.clip_distance_array_size = clip_distances;
   nir->info.cull_distance_array_size = 0;
}

static nir_def *
emit_const_slot_io(nir_builder *b, nir_intrinsic_instr *orig, unsigned slot_off)
{
   nir_intrinsic_instr *clone =
      nir_intrinsic_instr_create(b->shader, orig->intrinsic);
   clone->num_components = orig->num_components;
   nir_intrinsic_copy_const_indices(clone, orig);
   nir_io_semantics sem = nir_intrinsic_io_semantics(orig);
   sem.location += slot_off;
   sem.num_slots = 1;
   nir_intrinsic_set_io_semantics(clone, sem);
   if (nir_intrinsic_has_base(clone))
      nir_intrinsic_set_base(clone, nir_intrinsic_base(orig) + slot_off);
   if (nir_intrinsic_has_range(clone))
      nir_intrinsic_set_range(clone, 1);

   bool store = orig->intrinsic == nir_intrinsic_store_per_vertex_output ||
                orig->intrinsic == nir_intrinsic_store_per_primitive_output;
   if (store) {
      clone->src[0] = nir_src_for_ssa(orig->src[0].ssa);
      clone->src[1] = nir_src_for_ssa(orig->src[1].ssa);
      clone->src[2] = nir_src_for_ssa(nir_imm_int(b, 0));
      nir_builder_instr_insert(b, &clone->instr);
      return NULL;
   }

   clone->src[0] = nir_src_for_ssa(orig->src[0].ssa);
   clone->src[1] = nir_src_for_ssa(nir_imm_int(b, 0));
   nir_def_init(&clone->instr, &clone->def, orig->def.num_components,
                orig->def.bit_size);
   nir_builder_instr_insert(b, &clone->instr);
   return &clone->def;
}

static nir_def *
emit_slot_tree(nir_builder *b, nir_intrinsic_instr *orig, nir_def *offset,
               unsigned start, unsigned end)
{
   assert(start < end);
   if (start == end - 1)
      return emit_const_slot_io(b, orig, start);

   unsigned mid = start + (end - start) / 2;
   nir_push_if(b, nir_ult_imm(b, offset, mid));
   nir_def *then_def = emit_slot_tree(b, orig, offset, start, mid);
   nir_push_else(b, NULL);
   nir_def *else_def = emit_slot_tree(b, orig, offset, mid, end);
   nir_pop_if(b, NULL);
   return then_def ? nir_if_phi(b, then_def, else_def) : NULL;
}

/* Native mesh links a fixed component map, so per-vertex/per-primitive
 * output-array slot offsets must be constant while dynamic vertex/primitive
 * indices stay untouched. Lower only non-constant user-varying slot offsets
 * strictly on the native clone so emulated fallback NIR never pays for
 * if-else trees on vertex/primitive indexing. */
static bool
lower_indirect_io_slots(nir_shader *nir)
{
   struct util_dynarray work = UTIL_DYNARRAY_INIT;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            bool store = intr->intrinsic == nir_intrinsic_store_per_vertex_output ||
                         intr->intrinsic == nir_intrinsic_store_per_primitive_output;
            bool load = intr->intrinsic == nir_intrinsic_load_per_vertex_output ||
                        intr->intrinsic == nir_intrinsic_load_per_primitive_output;
            if (!store && !load)
               continue;
            unsigned offset_src = store ? 2 : 1;
            if (nir_src_is_const(intr->src[offset_src]))
               continue;
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            bool var_range = sem.location >= VARYING_SLOT_VAR0 &&
                             sem.num_slots > 1 &&
                             sem.location + sem.num_slots <= VARYING_SLOT_VAR0 + 32;
            bool clip_range = sem.location == VARYING_SLOT_CLIP_DIST0 &&
                              sem.num_slots == 2;
            if (!var_range && !clip_range)
               continue;
            util_dynarray_append(&work, intr);
         }
      }
   }
   if (!util_dynarray_num_elements(&work, nir_intrinsic_instr *)) {
      util_dynarray_fini(&work);
      return false;
   }

   util_dynarray_foreach(&work, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      bool store = intr->intrinsic == nir_intrinsic_store_per_vertex_output ||
                   intr->intrinsic == nir_intrinsic_store_per_primitive_output;
      unsigned offset_src = store ? 2 : 1;
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      nir_builder b = nir_builder_at(nir_before_instr(&intr->instr));
      nir_def *offset = intr->src[offset_src].ssa;

      if (store) {
         nir_push_if(&b, nir_ult_imm(&b, offset, sem.num_slots));
         emit_slot_tree(&b, intr, offset, 0, sem.num_slots);
         nir_pop_if(&b, NULL);
         nir_instr_remove(&intr->instr);
      } else {
         nir_push_if(&b, nir_ult_imm(&b, offset, sem.num_slots));
         nir_def *in_bounds = emit_slot_tree(&b, intr, offset, 0, sem.num_slots);
         nir_push_else(&b, NULL);
         nir_def *oob =
            nir_imm_zero(&b, intr->def.num_components, intr->def.bit_size);
         nir_pop_if(&b, NULL);
         nir_def_replace(&intr->def, nir_if_phi(&b, in_bounds, oob));
      }
   }
   util_dynarray_fini(&work);

   unsigned saved_clip = nir->info.clip_distance_array_size;
   unsigned saved_cull = nir->info.cull_distance_array_size;
   nir_foreach_function_impl(impl, nir)
      nir_progress(true, impl, nir_metadata_none);
   nir_opt_constant_folding(nir);
   nir_opt_dce(nir);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.clip_distance_array_size = saved_clip;
   nir->info.cull_distance_array_size = saved_cull;
   return true;
}

struct native_child_grid_lower {
   unsigned payload_uniform;
   unsigned grid_offset_B;
   bool hw_payload;
   bool lowered;
};

static bool
lower_native_mesh_child_num_workgroups(nir_builder *b,
                                       nir_intrinsic_instr *intr, void *data)
{
   struct native_child_grid_lower *st = data;
   if (intr->intrinsic != nir_intrinsic_load_num_workgroups)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = nir_pack_64_2x32(
      b, st->hw_payload
            ? nir_load_mesh_payload_base_apple9_agx(b)
            : nir_load_native_pointer_apple9_agx(b, .base = st->payload_uniform));
   nir_def *addr = nir_iadd_imm(b, base, st->grid_offset_B);
   nir_def *nwg = nir_load_global(b, 3, 32, addr, .align_mul = 4,
                                  .access = ACCESS_NON_WRITEABLE);
   nir_def_replace(&intr->def, nir_u2uN(b, nwg, intr->def.bit_size));
   st->lowered = true;
   return true;
}

bool
agx_nir_lower_apple9_native_mesh(
   nir_shader *nir, bool enable_native_mesh,
   const struct agx_apple9_native_mesh_options *options,
   struct agx_apple9_mesh_body_info *info, const char **reason)
{
   if (!enable_native_mesh)
      return fail(reason, "native mesh development path is disabled");
   unsigned physical_threads = options && options->physical_threads
                                  ? options->physical_threads
                                  : AGX_APPLE9_NATIVE_SERIAL_THREADS;
   bool native_object_payload = options && options->native_object_payload;
   bool native_object_hw_payload = options && options->native_object_hw_payload;
   if (native_object_hw_payload && !native_object_payload)
      return fail(reason,
                  "native mesh hardware payload requires native object payload mode");
   if (!eligible(nir, physical_threads, native_object_payload, reason))
      return false;

   lower_indirect_io_slots(nir);

   /* Strip unused gl_PointSize stores on lines and triangles before IO
    * validation runs. Point topology retains VARYING_SLOT_PSIZ and clamps
    * authored sizes to Apple9's [1.0, 511.9375] hardware range. */
   if (nir->info.mesh.primitive_type == MESA_PRIM_POINTS) {
      nir_shader_intrinsics_pass(nir, clamp_point_size,
                                 nir_metadata_control_flow, NULL);
   } else if (nir_shader_intrinsics_pass(nir, drop_unused_point_size,
                                         nir_metadata_control_flow, NULL)) {
      nir->info.outputs_written &= ~VARYING_BIT_PSIZ;
   }

   lower_explicit_mem_io(nir, nir_var_mem_shared);

   unsigned payload_stride_B = 0;
   uint16_t payload_data_offset_B = 0;
   struct native_child_grid_lower child_grid = {0};
   if (native_object_payload) {
      lower_explicit_mem_io(nir, nir_var_mem_task_payload);
      if (nir->info.task_payload_size > AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES)
         return fail(reason,
                     "native mesh task payload exceeds 16 KiB hardware limit");
      payload_data_offset_B = options->native_object_payload_data_offset_B;
      if (payload_data_offset_B && payload_data_offset_B != 16)
         return fail(reason, "native mesh payload data offset must be 0 or 16");
      unsigned min_stride = ALIGN_POT(nir->info.task_payload_size, 16);
      payload_stride_B = options->native_object_payload_stride_B
                            ? options->native_object_payload_stride_B
                            : min_stride;
      if ((payload_stride_B & 15) || payload_stride_B < min_stride ||
          payload_stride_B > AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES ||
          (payload_data_offset_B &&
           payload_stride_B >
              AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES - payload_data_offset_B))
         return fail(reason, "native mesh task payload stride is invalid");
      child_grid = (struct native_child_grid_lower){
         .payload_uniform = AGX_APPLE9_MESH_PAYLOAD_UNIFORM,
         .grid_offset_B = payload_data_offset_B ? 0u : payload_stride_B,
         .hw_payload = native_object_hw_payload,
      };
      nir_shader_intrinsics_pass(nir, lower_native_mesh_child_num_workgroups,
                                 nir_metadata_control_flow, &child_grid);
      if (native_object_hw_payload && child_grid.lowered &&
          !payload_data_offset_B &&
          payload_stride_B > AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES - 16)
         return fail(reason,
                     "native mesh hardware child grid exceeds 16 KiB payload limit");
   }

   struct cull_storage cull = {
      .clip = nir->info.clip_distance_array_size,
      .cull = nir->info.cull_distance_array_size,
      .base = ALIGN_POT(nir->info.shared_size, 4),
      .keep_outputs = options && options->link_clip_distances,
   };
   if (cull.cull) {
      unsigned cull_verts = MAX2(nir->info.mesh.max_vertices_out, 1u);
      if (cull.cull > 8 || cull.base > AGX_APPLE9_MAX_SHARED_BYTES ||
          cull_verts * cull.cull * 4 >
             AGX_APPLE9_MAX_SHARED_BYTES - cull.base)
         return fail(reason, "native mesh cull distances exceed local shared capacity");
      nir_shader_intrinsics_pass(nir, move_cull_distance, nir_metadata_control_flow, &cull);
      if (cull.failed)
         return fail(reason, "native mesh cull distances must be constant-indexed per-vertex stores");
      nir->info.shared_size = cull.base + cull_verts * cull.cull * 4;
      nir->info.cull_distance_array_size = 0;
   }
   struct primitive_cull_storage primitive_cull = {
      .base = ALIGN_POT(nir->info.shared_size, 4),
   };
   nir_shader_intrinsics_pass(nir, move_primitive_cull,
                              nir_metadata_control_flow, &primitive_cull);
   if (primitive_cull.failed)
      return fail(reason, "native mesh CullPrimitive requires scalar stores with zero slot offset");
   if (primitive_cull.written) {
      unsigned cull_prims = MAX2(nir->info.mesh.max_primitives_out, 1u);
      if (primitive_cull.base > AGX_APPLE9_MAX_SHARED_BYTES ||
          cull_prims * 4 >
             AGX_APPLE9_MAX_SHARED_BYTES - primitive_cull.base)
         return fail(reason, "native mesh CullPrimitive exceeds local shared capacity");
      nir->info.shared_size = primitive_cull.base + cull_prims * 4;
      gather_mesh_info_preserving_clips(nir, cull.clip);
   }
   bool clip_linked = options && options->link_clip_distances &&
                      (nir->info.clip_distance_array_size || cull.cull);
   if (clip_linked && nir->info.clip_distance_array_size) {
      if (nir->info.outputs_written &
          BITFIELD64_RANGE(AGX_APPLE9_CLIP_MIRROR_SLOT, 2))
         return fail(reason, "native mesh clip mirror slots are already written");
      struct clip_mirror clip = {.distances = nir->info.clip_distance_array_size};
      nir_shader_intrinsics_pass(nir, mirror_clip_distance, nir_metadata_control_flow, &clip);
      if (clip.failed)
         return fail(reason, "native mesh linked clip distances require constant slot offsets");
      gather_mesh_info_preserving_clips(nir, clip.distances);
   }

   uint16_t logical_size[3];
   memcpy(logical_size, nir->info.workgroup_size, sizeof(logical_size));
   unsigned logical_threads = logical_size[0] * logical_size[1] * logical_size[2];
   if (logical_threads > physical_threads) {
      /* Preserve the application's subgroup width and execute its subgroups
       * in order between workgroup barriers. The common pass supplies masks
       * for the final partial subgroup and keeps logical IDs and values live
       * across barriers. Completion is appended only after this transform. */
      serialize_logical_workgroup(nir, physical_threads, true, cull.clip);
   }

   const bool empty_output =
      !nir->info.mesh.max_vertices_out || !nir->info.mesh.max_primitives_out;
   struct agx_apple9_mesh_key key = AGX_APPLE9_MESH_KEY;
   uint64_t primitive_vertices = 0;
   unsigned original_max_vertices = nir->info.mesh.max_vertices_out;
   bool allow_layer_viewport = options && options->layer_viewport;
   bool allow_hw_prim = options && options->attributes &&
                        (options->hw_primitive_outputs ||
                         options->primitive_vertices);
   bool force_hw_prim = options && options->hw_primitive_outputs;
   if (options && options->attributes &&
       (options->primitive_vertices || options->hw_primitive_outputs) &&
       !primitive_outputs(nir, allow_layer_viewport, allow_hw_prim,
                          force_hw_prim, &primitive_vertices, reason))
      return false;

   const bool has_layer =
      (primitive_vertices & VARYING_BIT_LAYER) ||
      (nir->info.outputs_written & VARYING_BIT_LAYER);
   key.physical_threads = physical_threads;
   key.hw_payload = native_object_hw_payload;
   key.payload_data_offset_B = payload_data_offset_B;
   key.cull_compaction = cull.cull || primitive_cull.written;
   key.pad_variable_idx_planes = options && options->attributes;
   key.clip_linked = clip_linked;
   key.empty_output = empty_output;
   key.has_primitive_vertices = primitive_vertices != 0;
   if (!agx_nir_lower_apple9_mesh(nir, &key, info, reason))
      return false;
   if (native_object_payload) {
      info->task_payload_stride_B = payload_stride_B;
      info->reads_child_grid = child_grid.lowered;
      info->reads_native_payload =
         info->task_payload_size_B > 0 || child_grid.lowered;
   }
   memcpy(info->logical_size, logical_size, sizeof(logical_size));
   info->primitive_vertices = primitive_vertices;
   info->original_max_vertices = primitive_vertices ? original_max_vertices : 0;
   const struct agx_apple9_mesh_layout *layout = &info->layout;
   struct agx_apple9_varying_layout varyings;
   info->clip_linked = clip_linked;
   if (!varying_layout(info, options, &varyings, reason))
      return false;
   /* Clip distances, point size, and packed layer/viewport need rasterizer
    * planes; cull distances stay in shared storage until completion. */
   info->writes_point_size =
      layout->vertex_component[VARYING_SLOT_PSIZ][0] != AGX_APPLE9_MESH_UNUSED;
   info->writes_layer_viewport =
      layout->vertex_component[VARYING_SLOT_LAYER][0] != AGX_APPLE9_MESH_UNUSED;
   info->clip_distances = nir->info.clip_distance_array_size;
   info->cull_distances = cull.cull;
   info->cull_B = cull.base;
   info->cull_primitive = primitive_cull.written;
   info->cull_primitive_B = primitive_cull.written ? primitive_cull.base : 0;
   if (info->clip_distances > 8 || info->clip_distances + info->cull_distances > 8)
      return fail(reason, "native mesh supports eight clip plus cull distances");
   /* Hardware per-primitive outputs publish a 0xd0 link that consumes two flat
    * fragment coefficients (word offset and handle), whose indices must fit
    * within VIR_ITER_FLAT's AGX_APPLE9_MAX_VARYING_COMPONENTS limit (124). */
   if (4 + varyings.count + (layout->primitive_components != 0 ? 2u : 0u) +
       info->writes_point_size + info->writes_layer_viewport +
       info->clip_distances > 4 + AGX_APPLE9_MAX_VARYING_COMPONENTS)
      return fail(reason, "native mesh varyings and rasterizer outputs exceed the UVS");
   nir_shader_intrinsics_pass(nir, consume_count, nir_metadata_none, info);
   nir_lower_returns(nir);
   if (!mask_mesh_body(nir, &key, layout, reason))
      return false;
   bool guard_empty_grid = options && options->guard_empty_grid;
   info->guard_empty_grid = guard_empty_grid;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list user_body;
   if (guard_empty_grid)
      nir_cf_extract(&user_body, nir_before_impl(impl), nir_after_impl(impl));
   /* A uniform return can bypass SetMeshOutputs entirely. Such a workgroup
    * emits nothing. Initialize both count words before the application mask;
    * only lane zero writes them, and completion reads after its workgroup
    * barrier. No initialization of undefined output attributes is needed. */
   nir_builder entry = nir_builder_at(nir_before_impl(impl));
   nir_push_if(&entry, nir_ieq_imm(&entry,
                                 nir_load_local_invocation_index(&entry), 0));
   nir_store_local_apple9_agx(
      &entry, nir_imm_int(&entry, 0),
      nir_imm_int(&entry, layout->primitive_count_B),
      .base = key.output_root, .bit_size = key.primitive_count_bits);
   nir_store_local_apple9_agx(
      &entry, nir_imm_int(&entry, 0),
      nir_imm_int(&entry, layout->vertex_count_B),
      .base = key.output_root, .bit_size = 32);
   nir_pop_if(&entry, NULL);
   if (info->cull_primitive) {
      /* Unwritten flags are undefined by the API, but must not depend on a
       * previous workgroup's LDS contents. Initialize every flag before the
       * application mask, including flags owned by inactive logical lanes. */
      nir_def *lane = nir_load_local_invocation_index(&entry);
      for (unsigned first = 0; first < layout->max_primitives;
           first += physical_threads) {
         nir_def *primitive = nir_iadd_imm(&entry, lane, first);
         nir_push_if(&entry, nir_ult_imm(&entry, primitive,
                                       layout->max_primitives));
         nir_store_local_apple9_agx(
            &entry, nir_imm_int(&entry, 0),
            nir_iadd_imm(&entry, nir_imul_imm(&entry, primitive, 4),
                         info->shared_offset_B + info->cull_primitive_B),
            .base = key.output_root, .bit_size = 32);
         nir_pop_if(&entry, NULL);
      }
      workgroup_barrier(&entry);
   }
   if (info->writes_point_size || info->writes_layer_viewport ||
       info->clip_distances) {
      /* Initialize default PointSize (1.0f), Layer/Viewport (0), and
       * ClipDistance (0.0f) planes before the application body runs so omitted
       * or conditionally unwritten outputs never read stale LDS values. */
      nir_def *lane = nir_load_local_invocation_index(&entry);
      unsigned psiz_plane =
         info->writes_point_size
            ? agx_apple9_mesh_plane_offset(layout, VARYING_SLOT_PSIZ, 0) : 0;
      unsigned layer_plane =
         info->writes_layer_viewport
            ? agx_apple9_mesh_plane_offset(layout, VARYING_SLOT_LAYER, 0) : 0;
      bool has_vp =
         info->writes_layer_viewport &&
         layout->vertex_component[VARYING_SLOT_VIEWPORT][0] != AGX_APPLE9_MESH_UNUSED;
      unsigned vp_plane =
         has_vp ? agx_apple9_mesh_plane_offset(layout, VARYING_SLOT_VIEWPORT, 0) : 0;
      for (unsigned first = 0; first < layout->max_vertices;
           first += physical_threads) {
         nir_def *v = nir_iadd_imm(&entry, lane, first);
         nir_push_if(&entry, nir_ult_imm(&entry, v, layout->max_vertices));
         nir_def *off = nir_imul_imm(&entry, v, 4);
         if (info->writes_point_size)
            nir_store_local_apple9_agx(&entry, nir_imm_float(&entry, 1.0f),
                                       nir_iadd_imm(&entry, off, psiz_plane),
                                       .base = key.output_root, .bit_size = 32);
         if (info->writes_layer_viewport)
            nir_store_local_apple9_agx(&entry, nir_imm_int(&entry, 0),
                                       nir_iadd_imm(&entry, off, layer_plane),
                                       .base = key.output_root, .bit_size = 32);
         if (has_vp)
            nir_store_local_apple9_agx(&entry, nir_imm_int(&entry, 0),
                                       nir_iadd_imm(&entry, off, vp_plane),
                                       .base = key.output_root, .bit_size = 32);
         for (unsigned d = 0; d < info->clip_distances; ++d) {
            unsigned clip_plane = agx_apple9_mesh_plane_offset(
               layout, VARYING_SLOT_CLIP_DIST0 + d / 4, d % 4);
            nir_store_local_apple9_agx(&entry, nir_imm_int(&entry, 0),
                                       nir_iadd_imm(&entry, off, clip_plane),
                                       .base = key.output_root, .bit_size = 32);
            if (info->clip_linked) {
               unsigned mirror_plane = agx_apple9_mesh_plane_offset(
                  layout, AGX_APPLE9_CLIP_MIRROR_SLOT + d / 4, d % 4);
               nir_store_local_apple9_agx(&entry, nir_imm_int(&entry, 0),
                                          nir_iadd_imm(&entry, off, mirror_plane),
                                          .base = key.output_root, .bit_size = 32);
            }
         }
         nir_pop_if(&entry, NULL);
      }
      workgroup_barrier(&entry);
   }
   nir_def *grid_active = NULL;
   if (guard_empty_grid) {
      /* Guard GPU-zeroed grids (e.g. conditional rendering) that substitute a
       * (1, 1, 1) dummy launch when any grid axis is zero. Because
       * load_num_workgroups reads the draw's immutable 3-word grid, the branch
       * is workgroup-uniform: empty draws skip every application instruction
       * and side effect and publish zero vertices/primitives via the
       * pre-initialized header. */
      nir_def *nwg = nir_load_num_workgroups(&entry);
      grid_active = nir_iand(
         &entry,
         nir_iand(&entry, nir_ine_imm(&entry, nir_channel(&entry, nwg, 0), 0),
                  nir_ine_imm(&entry, nir_channel(&entry, nwg, 1), 0)),
         nir_ine_imm(&entry, nir_channel(&entry, nwg, 2), 0));
      nir_if *guard = nir_push_if(&entry, grid_active);
      guard->control = nir_selection_control_dont_flatten;
      entry.cursor = nir_cf_reinsert(&user_body, entry.cursor);
      nir_pop_if(&entry, guard);
   }
   nir_builder b = nir_builder_at(nir_after_impl(impl));

   /* If software culling will compact 0xd0 per-primitive records in global
    * memory on lane 0, flush all lanes' global stores before the workgroup
    * barrier so lane 0 reads completed per-primitive records. */
   if (layout->primitive_components && (info->cull_distances || info->cull_primitive))
      device_fence(&b);
   workgroup_barrier(&b);

   nir_def *primitives =
      info->empty_output
         ? nir_imm_int(&b, 0)
         : nir_load_local_apple9_agx(
              &b, nir_imm_int(&b, layout->primitive_count_B),
              .base = key.output_root);
   if (!info->empty_output && key.primitive_count_bits == 16)
      primitives = nir_iand_imm(&b, primitives, 0xffff);
   nir_def *vertices =
      info->empty_output
         ? nir_imm_int(&b, 0)
         : nir_load_local_apple9_agx(
              &b, nir_imm_int(&b, layout->vertex_count_B),
              .base = key.output_root);
   nir_def *lane = nir_load_local_invocation_index(&b);
   if (info->cull_distances || info->cull_primitive)
      cull_primitives(&b, info, lane, &vertices, &primitives);
   if (options && options->query_instrumentation) {
      info->query_instrumented = true;
      nir_if *qguard = NULL;
      if (grid_active) {
         qguard = nir_push_if(&b, grid_active);
         qguard->control = nir_selection_control_dont_flatten;
      }
      nir_def *qptr = nir_load_ubo(
         &b, 1, 64, nir_imm_int(&b, options->query_ubo),
         nir_imm_int(&b, options->query_offset_B),
         .align_mul = 8, .range_base = options->query_offset_B, .range = 8);
      nir_if *qactive = nir_push_if(&b, nir_ine_imm(&b, qptr, 0));
      qactive->control = nir_selection_control_dont_flatten;
      nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      unsigned logical_threads =
         logical_size[0] * logical_size[1] * logical_size[2];
      emit_query_add(
         &b, qptr,
         offsetof(struct agx_apple9_mesh_query_params, mesh_invocations),
         nir_imm_int(&b, logical_threads));
      emit_query_add(
         &b, qptr,
         offsetof(struct agx_apple9_mesh_query_params, mesh_primitives),
         primitives);
      /* Apple9 exposes no fixed-function post-clipping primitive counter;
       * report post-cull primitives for both clipping invocations and clipping
       * primitives, matching hk_ia_update() and hk_nir_tess_fused.c. */
      emit_query_add(
         &b, qptr,
         offsetof(struct agx_apple9_mesh_query_params, clip_invocations),
         primitives);
      emit_query_add(
         &b, qptr,
         offsetof(struct agx_apple9_mesh_query_params, clip_primitives),
         primitives);
      nir_pop_if(&b, NULL);
      nir_pop_if(&b, qactive);
      if (qguard)
         nir_pop_if(&b, qguard);
   }
   if (primitive_vertices)
      vertices = duplicate_primitive_vertices(&b, info, lane, vertices, primitives,
                                               physical_threads);
   if (info->writes_layer_viewport)
      pack_layer_viewport(&b, info, lane, vertices, physical_threads, has_layer);
   if (layout->primitive_components) {
      /* Hardware 0xd0 per-primitive output plane: write (uint32_t)(prim_base >> 16)
       * into the reserved +1 flat linking plane for every published vertex. */
      nir_def *prim_base = nir_load_mesh_primitive_base_apple9_agx(&b);
      nir_def *handle = nir_ior(
         &b, nir_ushr_imm(&b, nir_channel(&b, prim_base, 0), 16),
         nir_ishl_imm(&b, nir_channel(&b, prim_base, 1), 16));
      unsigned link_plane =
         layout->position_B + layout->vertex_components * layout->vertex_pitch_B;
      for (unsigned first = 0; first < layout->max_vertices;
           first += physical_threads) {
         nir_def *v = nir_iadd_imm(&b, lane, first);
         nir_push_if(&b, nir_ult(&b, v, vertices));
         nir_store_local_apple9_agx(
            &b, handle, nir_iadd_imm(&b, nir_imul_imm(&b, v, 4), link_plane),
            .base = key.output_root, .bit_size = 32);
         nir_pop_if(&b, NULL);
      }
      workgroup_barrier(&b);
   }
   if (options && (options->clip_halfz || options->dynamic_clip_z)) {
      /* Convert the completed homogeneous position, after all body writes and
       * output reads. Doing this at publication also handles scalar/partial
       * stores and different invocations writing Z and W. Keep W unchanged:
       * U consumes it for clipping and perspective division.
       * When dynamic_clip_z is set, load clip_z_coeff (0.5 for [-w,w], 0.0 for
       * [0,w]) from the caller's draw UBO and skip conversion when zero.
       * The body barrier above makes its final Z/W visible. */
      nir_def *coeff = options->dynamic_clip_z
         ? nir_load_ubo(&b, 1, 32, nir_imm_int(&b, options->clip_z_ubo),
                        nir_imm_int(&b, options->clip_z_offset_B),
                        .align_mul = 4, .range_base = options->clip_z_offset_B,
                        .range = 4)
         : nir_imm_float(&b, 0.5f);
      if (options->dynamic_clip_z)
         nir_push_if(&b, nir_fneu_imm(&b, coeff, 0.0f));
      unsigned z_plane = agx_apple9_mesh_plane_offset(layout, VARYING_SLOT_POS, 2);
      unsigned w_plane = agx_apple9_mesh_plane_offset(layout, VARYING_SLOT_POS, 3);
      for (unsigned first = 0; first < layout->max_vertices;
           first += physical_threads) {
         nir_def *vertex = nir_iadd_imm(&b, lane, first);
         nir_push_if(&b, nir_ult(&b, vertex, vertices));
         nir_def *offset = nir_imul_imm(&b, vertex, 4);
         nir_def *z_address = nir_iadd_imm(&b, offset, z_plane);
         nir_def *w_address = nir_iadd_imm(&b, offset, w_plane);
         nir_def *z = nir_load_local_apple9_agx(&b, z_address,
                                                .base = key.output_root);
         nir_def *w = nir_load_local_apple9_agx(&b, w_address,
                                                .base = key.output_root);
         nir_def *converted = nir_ffma_weak(
            &b, nir_fneg(&b, z), coeff, nir_ffma_weak(&b, w, coeff, z));
         nir_store_local_apple9_agx(&b, converted, z_address,
                                    .base = key.output_root, .bit_size = 32);
         nir_pop_if(&b, NULL);
      }
      if (options->dynamic_clip_z)
         nir_pop_if(&b, NULL);
      workgroup_barrier(&b);
   }
   /* Publish the completed output memory before issuing mesh allocation.
    * U0 consumes the counts but does not write these global output planes.
    * Keeping this fence before U0 lets the first channel submit consume U0's
    * separate completion dependency through its measured input-wait field.
    *
    * When a wrap-safe U0_B stride exists for this layout, pass that constant
    * U0_B for every non-empty workgroup so all dynamic SetMeshOutputsEXT(v, p)
    * counts share one wrap-safe stride across the 4,096-row ring while
    * MESH_SUBMIT_CHANNEL / MESH_SUBMIT_SCALAR still publish the exact runtime
    * vertex count. When no wrap-safe plan exists (ring_plan_solve == false),
    * agx_apple9_mesh_ring_max_groups() caps each render at 4096 / wg_rows
    * workgroups (limited = true) so actual strides <= wg_rows never wrap. */
   device_fence(&b);
   nir_def *u0_b = vertices;
   struct agx_apple9_mesh_ring_plan ring_plan;
   if (agx_apple9_mesh_ring_plan_solve(layout, &ring_plan)) {
      if (layout->variable_idx_rows) {
         /* Multi-bucket dynamic SetMeshOutputsEXT(v, p): select the per-bucket
          * GCD-aligned U0_B(b) so every reachable index-row bucket advances the
          * 4,096-row ring by a multiple of power-of-2 G >= max_live_rows with
          * zero degenerate primitives. */
         nir_def *idx_bytes =
            nir_imul_imm(&b, primitives, layout->indices_per_primitive);
         unsigned num_buckets = (unsigned)(agx_apple9_mesh_idx_rows(layout) / 4u);
         nir_def *dyn_u0_b;
         if (num_buckets == 2u) {
            uint32_t u0_b1 =
               agx_apple9_mesh_ring_plan_u0_b_for_bucket(&ring_plan, 1u);
            uint32_t u0_b2 =
               agx_apple9_mesh_ring_plan_u0_b_for_bucket(&ring_plan, 2u);
            dyn_u0_b = nir_bcsel(&b, nir_ule_imm(&b, idx_bytes, 64),
                                 nir_imm_int(&b, u0_b1),
                                 nir_imm_int(&b, u0_b2));
         } else {
            nir_def *k =
               nir_ushr_imm(&b, nir_iadd_imm(&b, idx_bytes, 63), 6);
            nir_def *delta = nir_iand_imm(
               &b,
               nir_isub(&b, nir_imul_imm(&b, k, ring_plan.gcd_inv_neg),
                        nir_imm_int(&b, ring_plan.quads)),
               ring_plan.gcd_q_mask);
            nir_def *q_b = nir_iadd_imm(&b, delta, ring_plan.quads);
            dyn_u0_b = nir_ishl_imm(&b, q_b, 2);
         }
         u0_b = nir_bcsel(&b, nir_ine_imm(&b, vertices, 0), dyn_u0_b,
                          nir_imm_int(&b, 0));
      } else if (ring_plan.const_u0_b > 4u) {
         u0_b = nir_bcsel(&b, nir_ine_imm(&b, vertices, 0),
                          nir_imm_int(&b, ring_plan.const_u0_b),
                          nir_imm_int(&b, 0));
      }
   }
   nir_mesh_control_apple9_agx(&b, nir_u2u16(&b, primitives),
                               nir_u2u16(&b, u0_b), .base = 1);

   /* Each channel/index collective publishes at most one round of entries.
    * Its lanes form a contiguous prefix supplying one common source byte
    * offset (second operand, S2's uniform-base invariant); the destination
    * entry is bits 16 and up of the first operand: the channel selector for
    * vertex channels, the vertex-count operand for packed index words. Later
    * rounds advance both. Air 2026-10-24: a repeat without the destination
    * aliases entry 0; with it V64/P126 at T32 is exact. Single-round classes
    * keep destination 0 and emit the same code. Rounds beyond the runtime
    * counts are skipped, never issued empty. */
   const unsigned round = MIN2(physical_threads, AGX_APPLE9_PUBLICATION_ROUND);
   const unsigned clip_distances = info->clip_distances;
   const bool has_prim_link = layout->primitive_components != 0;
   unsigned prim_link_channel = 4;
   if (has_prim_link) {
      for (unsigned slot = 0; slot < ARRAY_SIZE(varyings.mask); ++slot) {
         if (varyings.group[slot] < 2)
            prim_link_channel += util_bitcount(varyings.mask[slot]);
      }
   }
   for (unsigned first = 0; first < layout->max_vertices; first += round) {
      nir_def *active = nir_ult(&b, nir_iadd_imm(&b, lane, first), vertices);
      if (round != physical_threads)
         active = nir_iand(&b, active, nir_ult_imm(&b, lane, round));
      nir_push_if(&b, active);
      const uint32_t destination = first << 16;
      for (unsigned c = 0; c < 4; ++c) {
         unsigned plane = agx_apple9_mesh_plane_offset(layout, VARYING_SLOT_POS, c);
         nir_mesh_submit_channel_apple9_agx(&b, nir_imm_int(&b, c | destination),
                                            nir_imm_int(&b, plane + 4 * first));
         device_fence(&b);
      }
      for (unsigned slot = 0; slot < ARRAY_SIZE(varyings.mask); ++slot) {
         u_foreach_bit(c, varyings.mask[slot]) {
            unsigned idx = agx_apple9_varying_index(&varyings, slot, c);
            unsigned channel =
               4 + idx + (has_prim_link && varyings.group[slot] == 2 ? 1u : 0u);
            unsigned plane = agx_apple9_mesh_plane_offset(layout, slot, c);
            nir_mesh_submit_channel_apple9_agx(
               &b, nir_imm_int(&b, channel | destination),
               nir_imm_int(&b, plane + 4 * first));
            device_fence(&b);
         }
      }
      if (has_prim_link) {
         unsigned link_plane =
            layout->position_B + layout->vertex_components * layout->vertex_pitch_B;
         nir_mesh_submit_channel_apple9_agx(
            &b, nir_imm_int(&b, prim_link_channel | destination),
            nir_imm_int(&b, link_plane + 4 * first));
         device_fence(&b);
      }
      /* Rasterizer outputs follow the user varyings (+ optional 0xd0 link) in
       * VS UVS order: PointSize, packed Layer/Viewport word, then ClipDistances.
       * The total published channel count equals the PPP output count
       * 4 + varyings + has_prim_link + point_size + layer_viewport + clip_distances. */
      unsigned raster_channel = 4 + varyings.count + (has_prim_link ? 1u : 0u);
      if (info->writes_point_size) {
         unsigned plane = agx_apple9_mesh_plane_offset(layout, VARYING_SLOT_PSIZ, 0);
         nir_mesh_submit_channel_apple9_agx(
            &b, nir_imm_int(&b, raster_channel | destination),
            nir_imm_int(&b, plane + 4 * first));
         device_fence(&b);
         ++raster_channel;
      }
      if (info->writes_layer_viewport) {
         unsigned plane = agx_apple9_mesh_plane_offset(layout, VARYING_SLOT_LAYER, 0);
         nir_mesh_submit_channel_apple9_agx(
            &b, nir_imm_int(&b, raster_channel | destination),
            nir_imm_int(&b, plane + 4 * first));
         device_fence(&b);
         ++raster_channel;
      }
      for (unsigned d = 0; d < clip_distances; ++d) {
         unsigned slot = (info->clip_linked ? AGX_APPLE9_CLIP_MIRROR_SLOT
                                            : VARYING_SLOT_CLIP_DIST0) + d / 4;
         unsigned plane = agx_apple9_mesh_plane_offset(layout, slot, d % 4);
         nir_mesh_submit_channel_apple9_agx(
            &b, nir_imm_int(&b, (raster_channel + d) | destination),
            nir_imm_int(&b, plane + 4 * first));
         device_fence(&b);
      }
      nir_pop_if(&b, NULL);
   }
   /* Preserve the qualified first operand (actual vertex count) in the low
    * bits. Index words start at byte 0 of the output root. */
   nir_def *words = agx_nir_apple9_index_publication_lanes(
      &b, primitives, layout->indices_per_primitive);
   unsigned max_words =
      MAX2(DIV_ROUND_UP(layout->max_primitives * layout->indices_per_primitive, 4), 1);
   for (unsigned first = 0; first < max_words; first += round) {
      nir_def *active = nir_ult(&b, nir_iadd_imm(&b, lane, first), words);
      if (round != physical_threads)
         active = nir_iand(&b, active, nir_ult_imm(&b, lane, round));
      nir_push_if(&b, active);
      nir_def *count = first ? nir_ior_imm(&b, vertices, first << 16) : vertices;
      nir_mesh_submit_scalar_apple9_agx(&b, count, nir_imm_int(&b, 4 * first));
      device_fence(&b);
      nir_pop_if(&b, NULL);
   }

   info->requires_mesh_completion = false;
   nir_progress(true, nir_shader_get_entrypoint(nir), nir_metadata_none);
   if (info->cull_distances || info->cull_primitive)
      nir_lower_vars_to_ssa(nir);
   nir_validate_shader(nir, "native Apple9 mesh completion");
   return true;
}

bool
agx_compile_apple9_native_mesh(
   nir_shader *nir, bool enable_native_mesh,
   const struct agx_apple9_native_mesh_options *options,
   struct agx_shader_part *out, struct agx_apple9_mesh_body_info *info,
   const char **reason)
{
   memset(out, 0, sizeof(*out));
   if (!agx_nir_lower_apple9_native_mesh(nir, enable_native_mesh, options,
                                         info, reason))
      return false;
   return agx_compile_apple9_native_mesh_lowered(nir, options, out, info, reason);
}

bool
agx_compile_apple9_native_mesh_lowered(
   nir_shader *nir, const struct agx_apple9_native_mesh_options *options,
   struct agx_shader_part *out, const struct agx_apple9_mesh_body_info *info,
   const char **reason)
{
   memset(out, 0, sizeof(*out));
   if (!agx_compile_apple9_mesh_lowered(nir, &info->key, out, reason))
      return false;
   out->info.apple9_writes_point_size = info->writes_point_size;
   out->info.writes_layer_viewport = info->writes_layer_viewport;
   out->info.apple9_clip_distance_count = info->clip_distances;
   out->info.apple9_primitive_components = info->layout.primitive_components;
   return varying_layout(info, options, &out->info.apple9_varyings,
                         reason);
}
