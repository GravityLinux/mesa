/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"
#include "hk_apple9_mesh.h"
#include "hk_cmd_buffer.h"
#include "hk_nir_fused_vs.h"
#include "hk_shader.h"
#include "libagx.h"

/* =========================================================================
 * Zero-PREGFX Fused OBJECT(VS + TCS) -> MESH(TES) HW-Mesh Tessellation
 *
 * Eliminates the PREGFX CDM compute pass, intermediate patch/vertex DRAM ring,
 * tessellator count/scan/emit dispatches, and HK_READS_INTERNAL tiling barrier
 * for hardware-eligible direct and indexed tessellation draws:
 *
 * - OBJECT(VS + TCS) runs 1 parent workgroup per input patch (physical T32),
 *   fetches VBO/IBO vertices in parallel via the shared fused-VS helper, stages
 *   live VS->TCS outputs in threadgroup shared memory, runs TCS with top-level
 *   barriers preserved, culls patches with any outer <= 0 or NaN via
 *   EmitMeshTasksEXT(0, 0, 0), writes a compact 40 B header + tightly packed
 *   live TCS outputs directly into per-parent GET_SR 0xe0/0xe1 task payload,
 *   and launches the exact child MESH workgroup count.
 *
 * - MESH(TES) reads the 40 B header and live patch CPs directly from
 *   GET_SR 0xe0/0xe1, generates (u, v) domain coordinates and shared-vertex
 *   meshlet topology procedurally in registers (Quads and Triangles; Equal,
 *   FractionalOdd, and FractionalEven spacing; CW and CCW winding + dynamic
 *   domain origin), evaluates ONE shared copy of the TES body in parallel
 *   across unique meshlet vertices, and publishes directly to the Apple9
 *   hardware mesh output ring.
 * ========================================================================= */

#define HK_TESS_PAYLOAD_HEADER_B 40u
#define HK_TESS_MP_HDR_B         16u /* packed_counts, instance_id, pad[2] */
#define HK_TESS_MP_MAX_K         16u
/* Keep Tier 1 multi-patch hardware payload <= 4 KiB (words[9] <= 4) so the
 * 512 KiB 0x1ca48 aperture retains >= 128 concurrent parent WGs while packing
 * up to K = 32 / out_v (K = 10 for 3-CP tris, K = 8 for 4-CP quads). */
#define HK_TESS_MP_TIER1_MAX_PAYLOAD_B 4096u
#define HK_TESS_SHM_LEVELS_B     24u /* 6 x float: outer[0..3], inner[0..1] */

#define HK_TESS_FLAG_FLIP_WINDING (1u << 0)
#define HK_TESS_FLAG_ALL_ONES     (1u << 1)

/* Spacing IDs matching src/gravity/libcl/tess_fused.cl. */
static unsigned
tess_fused_spacing_id(enum gl_tess_spacing spacing)
{
   switch (spacing) {
   case TESS_SPACING_FRACTIONAL_ODD:
      return 1u;
   case TESS_SPACING_FRACTIONAL_EVEN:
      return 2u;
   default:
      return 0u;
   }
}

static void
tess_opt_fold_inlined(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
   } while (progress);
}

struct tess_meshlet_shape {
   unsigned max_v;
   unsigned max_p;
   unsigned p_strip;
};

static struct tess_meshlet_shape
choose_meshlet_shape(unsigned vertex_components)
{
   unsigned planes = ALIGN_POT(vertex_components, 4);
   unsigned planes_odd = (planes & 7u) == 0u ? planes + 4u : planes;

   /* Prefer widened multi-bucket shapes (V=32/P=42 first, then V=24/P=42)
    * whenever GCD power-of-2 multi-bucket U0_B(b) keeps ring stride compact
    * (zero degenerate tris, whole-patch tess=4 in 1 WG, and power-of-2 stride
    * GCD for zero-split mixed-stride render-pass batching). Allowing
    * plan32.max_stride <= 1024 unlocks V=32/P=42 (p_chunk=29, 1.38x fewer
    * MESH WGs than V=24/P=42) for 16..20-component G-buffer shaders
    * (padded planes=20, G=256, strides=[1024, 768]) while 32..36-component
    * shaders use V=24/P=42 (G=256, strides=[256, 512]). */
   if (planes_odd <= 4u + AGX_APPLE9_MAX_VARYING_COMPONENTS) {
      const struct agx_apple9_mesh_layout l32 = {
         .max_vertices = 32,
         .max_primitives = 42,
         .indices_per_primitive = 3,
         .vertex_components = planes_odd,
         .variable_idx_rows = true,
      };
      struct agx_apple9_mesh_ring_plan plan32;
      if (agx_apple9_mesh_ring_plan_solve(&l32, &plan32) &&
          plan32.max_stride <= 1024u) {
         return (struct tess_meshlet_shape){
            .max_v = 32,
            .max_p = 42,
            .p_strip = 30,
         };
      }

      const struct agx_apple9_mesh_layout l24 = {
         .max_vertices = 24,
         .max_primitives = 42,
         .indices_per_primitive = 3,
         .vertex_components = planes_odd,
         .variable_idx_rows = true,
      };
      struct agx_apple9_mesh_ring_plan plan24;
      if (agx_apple9_mesh_ring_plan_solve(&l24, &plan24) &&
          plan24.max_stride <= 512u) {
         return (struct tess_meshlet_shape){
            .max_v = 24,
            .max_p = 42,
            .p_strip = 20,
         };
      }
   }

   if (planes <= 68) {
      /* Wider varying payloads (planes 40..68): single 4-row index bucket with
       * safe-stride U0_B keeps ring concurrency high and unbounded. */
      return (struct tess_meshlet_shape){
         .max_v = 16,
         .max_p = 18,
         .p_strip = 14,
      };
   }
   /* Very wide varying payloads (planes 72..128): V8/P6 keeps safe-stride
    * ring occupancy compact while still packing 2 tess=1 tris or quads. */
   return (struct tess_meshlet_shape){
      .max_v = 8,
      .max_p = 6,
      .p_strip = 6,
   };
}

/* Maximum triangles packed into one multi-ring triangle child WG.
 * Any contiguous slice of P triangles along the concentric-ring stream
 * touches at most P + 3 unique vertices (P + 2 within a single ring, +1 when
 * crossing ring boundaries or merging the odd center triangle). */
static inline unsigned
tess_tri_chunk_prims(const struct tess_meshlet_shape *shape)
{
   unsigned cap = shape->max_v > 3 ? shape->max_v - 3 : 1;
   return MIN2(shape->max_p, cap);
}

/* Maximum interior quad cells packed into one row-major quad child WG.
 * Any contiguous row-major slice of Q cells (2*Q triangles) touches at most
 * 2*Q + 4 unique vertices (2*Q + 2 on a single row, +2 when wrapping across a
 * row boundary with Q < qu). For Q = 1 (max_v == 4), a single cell never wraps
 * and uses 4 vertices. Row-major chunking guarantees identical primitive order
 * across all meshlet shapes and whole-patch mode (Vulkan invariance rule 1). */
static inline unsigned
tess_quad_int_chunk_cells(const struct tess_meshlet_shape *shape)
{
   unsigned cap = shape->max_v >= 6 ? (shape->max_v - 4) / 2 : 1;
   return MIN2(shape->max_p / 2, cap);
}

static bool
tes_output_slot_ok(unsigned loc, unsigned comp, unsigned num_comps,
                   unsigned clip_size, unsigned cull_size)
{
   if (comp + num_comps > 4)
      return false;
   switch (loc) {
   case VARYING_SLOT_POS:
      return true;
   case VARYING_SLOT_PSIZ:
      return comp == 0 && num_comps == 1;
   case VARYING_SLOT_CLIP_DIST0:
   case VARYING_SLOT_CLIP_DIST1:
      return 4 * (loc - VARYING_SLOT_CLIP_DIST0) + comp + num_comps <= 8;
   case VARYING_SLOT_CULL_DIST0:
   case VARYING_SLOT_CULL_DIST1:
      return clip_size + 4 * (loc - VARYING_SLOT_CULL_DIST0) + comp +
                num_comps <=
             8 &&
             cull_size > 0;
   default:
      return loc >= VARYING_SLOT_VAR0 && loc < VARYING_SLOT_VAR0 + 32;
   }
}

static bool
is_control_barrier(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_barrier &&
          nir_intrinsic_execution_scope(intr) != SCOPE_NONE;
}

static bool
validate_tcs_barriers(nir_shader *tcs, const char **reason)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(tcs);
   nir_foreach_block(block, impl) {
      bool top_level = block->cf_node.parent == &impl->cf_node;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_barrier)
            continue;
         if (!top_level && nir_intrinsic_execution_scope(intr) != SCOPE_NONE) {
            if (reason)
               *reason = "fused tess requires top-level TCS control barriers";
            return false;
         }
      }
   }
   return true;
}

static void
scan_tes_clip_cull_sizes(const nir_shader *tes, unsigned *clip_out,
                         unsigned *cull_out)
{
   unsigned clip_size = tes->info.clip_distance_array_size;
   unsigned cull_size = tes->info.cull_distance_array_size;
   if (clip_size || cull_size) {
      *clip_out = clip_size;
      *cull_out = cull_size;
      return;
   }
   nir_foreach_function_impl(impl, (nir_shader *)tes) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output ||
                !nir_src_is_const(intr->src[1]))
               continue;
            uint64_t loc = (uint64_t)nir_intrinsic_io_semantics(intr).location +
                           nir_src_as_uint(intr->src[1]);
            unsigned wmask = nir_intrinsic_write_mask(intr);
            if (!wmask)
               continue;
            unsigned hi = nir_intrinsic_component(intr) + util_last_bit(wmask);
            if (loc == VARYING_SLOT_CLIP_DIST0 || loc == VARYING_SLOT_CLIP_DIST1) {
               unsigned end = 4u * (loc - VARYING_SLOT_CLIP_DIST0) + hi;
               if (end > clip_size)
                  clip_size = end;
            } else if (loc == VARYING_SLOT_CULL_DIST0 ||
                       loc == VARYING_SLOT_CULL_DIST1) {
               unsigned end = 4u * (loc - VARYING_SLOT_CULL_DIST0) + hi;
               if (end > cull_size)
                  cull_size = end;
            }
         }
      }
   }
   *clip_out = clip_size;
   *cull_out = cull_size;
}

static bool
validate_stages(const nir_shader *vs, const nir_shader *tcs,
                const nir_shader *tes,
                const struct hk_tess_fused_options *opts,
                enum tess_primitive_mode *out_domain,
                enum gl_tess_spacing *out_spacing, bool *out_ccw,
                unsigned *out_tcs_verts, const char **reason)
{
#define REJECT(msg)                                                            \
   do {                                                                        \
      if (reason)                                                              \
         *reason = msg;                                                        \
      return false;                                                            \
   } while (0)
   if (!vs || !tcs || !tes || vs->info.stage != MESA_SHADER_VERTEX ||
       !vs->info.io_lowered || tcs->info.stage != MESA_SHADER_TESS_CTRL ||
       !tcs->info.io_lowered || tes->info.stage != MESA_SHADER_TESS_EVAL ||
       !tes->info.io_lowered)
      REJECT("fused tess requires lowered VS, TCS, and TES NIR");

   enum tess_primitive_mode domain =
      tes->info.tess._primitive_mode != TESS_PRIMITIVE_UNSPECIFIED
         ? tes->info.tess._primitive_mode
         : tcs->info.tess._primitive_mode;
   enum gl_tess_spacing spacing =
      tes->info.tess.spacing != TESS_SPACING_UNSPECIFIED
         ? tes->info.tess.spacing
         : tcs->info.tess.spacing;
   if (spacing == TESS_SPACING_UNSPECIFIED)
      spacing = TESS_SPACING_EQUAL;
   bool point_mode = tes->info.tess.point_mode || tcs->info.tess.point_mode;
   bool ccw = tes->info.tess.ccw || tcs->info.tess.ccw;
   unsigned out_v = tcs->info.tess.tcs_vertices_out;

   if (domain != TESS_PRIMITIVE_TRIANGLES && domain != TESS_PRIMITIVE_QUADS)
      REJECT("fused tess supports triangles and quads domains only");
   if (spacing != TESS_SPACING_EQUAL &&
       spacing != TESS_SPACING_FRACTIONAL_ODD &&
       spacing != TESS_SPACING_FRACTIONAL_EVEN)
      REJECT("unsupported tessellation spacing mode");
   if (point_mode)
      REJECT("fused tess does not support point_mode");
   if (!out_v || out_v > 32)
      REJECT("fused tess requires 1..32 TCS output vertices");

   if (tcs->xfb_info || tes->xfb_info || tcs->info.writes_memory ||
       tes->info.writes_memory || tcs->info.outputs_written_16bit ||
       tcs->info.inputs_read_16bit || tes->info.outputs_written_16bit ||
       tes->info.inputs_read_16bit || tcs->info.shared_size ||
       tes->info.shared_size)
      REJECT("fused tess excludes XFB, memory writes, shared memory, and 16-bit IO");

   if (vs->info.float_controls_execution_mode !=
       tcs->info.float_controls_execution_mode)
      REJECT("fused tess requires matching VS and TCS float execution controls");

   unsigned clip_size = 0, cull_size = 0;
   scan_tes_clip_cull_sizes(tes, &clip_size, &cull_size);
   if (clip_size > 8 || cull_size > 8 || clip_size + cull_size > 8)
      REJECT("fused tess supports at most 8 clip plus cull distances");
   if (!(tes->info.outputs_written & VARYING_BIT_POS))
      REJECT("fused tess requires Position output in TES");

   if (!hk_nir_fused_validate_vs(vs, opts ? &opts->vertex : NULL, reason))
      return false;

   /* Volatile VS loads have observable side effects even when TCS reads no VS
    * outputs and cannot be skipped or re-evaluated; fall back to SW tess. */
   nir_foreach_block(block, nir_shader_get_entrypoint((nir_shader *)vs)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (nir_intrinsic_has_access(intr) &&
             (nir_intrinsic_access(intr) & ACCESS_VOLATILE))
            REJECT("fused tess falls back on volatile VS loads");
      }
   }

   /* Validate TCS instructions. */
   unsigned tcs_impls = 0;
   nir_foreach_function_impl(impl, tcs) {
      if (++tcs_impls > 1)
         REJECT("fused tess requires single-entrypoint TCS");
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_call)
               REJECT("fused tess requires inlined TCS calls");
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_per_vertex_input: {
               if (!nir_src_is_const(intr->src[1]))
                  REJECT("fused tess requires constant TCS input slot offsets");
               uint64_t loc = (uint64_t)nir_intrinsic_io_semantics(intr).location +
                              nir_src_as_uint(intr->src[1]);
               if (loc >= VARYING_SLOT_MAX || intr->def.bit_size != 32 ||
                   nir_intrinsic_component(intr) + intr->def.num_components > 4)
                  REJECT("unsupported TCS per-vertex input load");
               break;
            }
            case nir_intrinsic_store_per_vertex_output: {
               if (!nir_src_is_const(intr->src[2]))
                  REJECT("fused tess requires constant TCS output slot offsets");
               uint64_t loc = (uint64_t)nir_intrinsic_io_semantics(intr).location +
                              nir_src_as_uint(intr->src[2]);
               if (loc >= VARYING_SLOT_MAX || intr->src[0].ssa->bit_size != 32 ||
                   nir_intrinsic_component(intr) +
                         intr->src[0].ssa->num_components >
                      4)
                  REJECT("unsupported TCS per-vertex output store");
               break;
            }
            case nir_intrinsic_store_output: {
               if (!nir_src_is_const(intr->src[1]))
                  REJECT("fused tess requires constant TCS patch output offsets");
               uint64_t loc = (uint64_t)nir_intrinsic_io_semantics(intr).location +
                              nir_src_as_uint(intr->src[1]);
               unsigned max_c = loc == VARYING_SLOT_TESS_LEVEL_INNER ? 2 : 4;
               if ((loc != VARYING_SLOT_TESS_LEVEL_OUTER &&
                    loc != VARYING_SLOT_TESS_LEVEL_INNER &&
                    !(loc >= VARYING_SLOT_PATCH0 &&
                      loc < VARYING_SLOT_PATCH0 + 32)) ||
                   intr->src[0].ssa->bit_size != 32 ||
                   nir_intrinsic_component(intr) +
                         intr->src[0].ssa->num_components >
                      max_c)
                  REJECT("unsupported TCS patch output store");
               break;
            }
            case nir_intrinsic_load_output: {
               if (!nir_src_is_const(intr->src[0]))
                  REJECT("fused tess requires constant TCS load_output offsets");
               uint64_t loc = (uint64_t)nir_intrinsic_io_semantics(intr).location +
                              nir_src_as_uint(intr->src[0]);
               unsigned max_c = loc == VARYING_SLOT_TESS_LEVEL_INNER ? 2 : 4;
               if ((loc != VARYING_SLOT_TESS_LEVEL_OUTER &&
                    loc != VARYING_SLOT_TESS_LEVEL_INNER) ||
                   intr->def.bit_size != 32 ||
                   nir_intrinsic_component(intr) + intr->def.num_components >
                      max_c)
                  REJECT("fused tess does not support non-level TCS output reads");
               break;
            }
            case nir_intrinsic_load_per_vertex_output:
               REJECT("fused tess falls back on cross-invocation TCS output reads");
            case nir_intrinsic_load_deref:
            case nir_intrinsic_store_deref:
               if (!nir_deref_mode_is_one_of(
                      nir_src_as_deref(intr->src[0]),
                      nir_var_function_temp | nir_var_shader_temp))
                  REJECT("fused tess requires lowered external TCS dereferences");
               break;
            case nir_intrinsic_barrier:
            case nir_intrinsic_load_invocation_id:
            case nir_intrinsic_load_primitive_id:
            case nir_intrinsic_load_patch_vertices_in:
            case nir_intrinsic_load_instance_id:
            case nir_intrinsic_load_base_instance:
            case nir_intrinsic_load_draw_id:
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_push_constant:
            case nir_intrinsic_load_root_agx:
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
            case nir_intrinsic_load_global_constant_offset:
            case nir_intrinsic_load_ro_sink_address_poly:
            case nir_intrinsic_load_constant:
            case nir_intrinsic_image_load_apple9_agx:
               break;
            default:
               REJECT("unsupported TCS intrinsic in fused tess");
            }
         }
      }
   }

   /* Validate TES instructions. */
   unsigned tes_impls = 0;
   nir_foreach_function_impl(impl, tes) {
      if (++tes_impls > 1)
         REJECT("fused tess requires single-entrypoint TES");
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_call)
               REJECT("fused tess requires inlined TES calls");
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_store_output: {
               if (!nir_src_is_const(intr->src[1]))
                  REJECT("fused tess requires constant TES output slot offsets");
               uint64_t loc = (uint64_t)nir_intrinsic_io_semantics(intr).location +
                              nir_src_as_uint(intr->src[1]);
               if (loc >= VARYING_SLOT_MAX || intr->src[0].ssa->bit_size != 32 ||
                   !tes_output_slot_ok(loc, nir_intrinsic_component(intr),
                                       intr->src[0].ssa->num_components,
                                       clip_size, cull_size))
                  REJECT("unsupported TES output store in fused tess");
               break;
            }
            case nir_intrinsic_load_per_vertex_input: {
               if (!nir_src_is_const(intr->src[1]))
                  REJECT("fused tess requires constant TES per-vertex slot offsets");
               if (nir_src_is_const(intr->src[0]) &&
                   nir_src_as_uint(intr->src[0]) >= out_v)
                  REJECT("TES per-vertex input index out of range");
               uint64_t loc = (uint64_t)nir_intrinsic_io_semantics(intr).location +
                              nir_src_as_uint(intr->src[1]);
               if (loc >= VARYING_SLOT_MAX || intr->def.bit_size != 32 ||
                   nir_intrinsic_component(intr) + intr->def.num_components > 4)
                  REJECT("unsupported TES per-vertex input load");
               break;
            }
            case nir_intrinsic_load_input: {
               if (!nir_src_is_const(intr->src[0]))
                  REJECT("fused tess requires constant TES patch input offsets");
               uint64_t loc = (uint64_t)nir_intrinsic_io_semantics(intr).location +
                              nir_src_as_uint(intr->src[0]);
               unsigned max_c = loc == VARYING_SLOT_TESS_LEVEL_INNER ? 2 : 4;
               if ((loc != VARYING_SLOT_TESS_LEVEL_OUTER &&
                    loc != VARYING_SLOT_TESS_LEVEL_INNER &&
                    !(loc >= VARYING_SLOT_PATCH0 &&
                      loc < VARYING_SLOT_PATCH0 + 32)) ||
                   intr->def.bit_size != 32 ||
                   nir_intrinsic_component(intr) + intr->def.num_components >
                      max_c)
                  REJECT("unsupported TES patch input load");
               break;
            }
            case nir_intrinsic_load_deref:
            case nir_intrinsic_store_deref:
               if (!nir_deref_mode_is_one_of(
                      nir_src_as_deref(intr->src[0]),
                      nir_var_function_temp | nir_var_shader_temp))
                  REJECT("fused tess requires lowered external TES dereferences");
               break;
            case nir_intrinsic_load_tess_coord:
            case nir_intrinsic_load_tess_coord_xy:
            case nir_intrinsic_load_tess_level_outer:
            case nir_intrinsic_load_tess_level_inner:
            case nir_intrinsic_load_primitive_id:
            case nir_intrinsic_load_patch_vertices_in:
            case nir_intrinsic_load_draw_id:
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_push_constant:
            case nir_intrinsic_load_root_agx:
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
            case nir_intrinsic_load_global_constant_offset:
            case nir_intrinsic_load_ro_sink_address_poly:
            case nir_intrinsic_load_constant:
            case nir_intrinsic_image_load_apple9_agx:
               break;
            default:
               REJECT("unsupported TES intrinsic in fused tess");
            }
         }
      }
   }

   *out_domain = domain;
   *out_spacing = spacing;
   *out_ccw = ccw;
   *out_tcs_verts = out_v;
   return true;
#undef REJECT
}

/* Worst-case per-patch child WG and primitive upper bounds at max tess
 * factor (64, or 63 for fractional_odd), used only if a layout is ring-limited. */
static void
tess_max_patch_counts(enum tess_primitive_mode domain,
                      enum gl_tess_spacing spacing,
                      const struct tess_meshlet_shape *shape,
                      unsigned *out_wgs, unsigned *out_prims)
{
   unsigned n = spacing == TESS_SPACING_FRACTIONAL_ODD ? 63u : 64u;
   unsigned q = n - 2u;
   if (domain == TESS_PRIMITIVE_QUADS) {
      *out_prims = 4u * n + 4u * q + 2u * q * q;
      *out_wgs = DIV_ROUND_UP(4u * n + 4u * q, shape->p_strip) +
                 DIV_ROUND_UP(q * q, tess_quad_int_chunk_cells(shape));
   } else {
      *out_prims = 3u * n + 3u * q + ((3u * q * q) >> 1);
      *out_wgs = DIV_ROUND_UP(*out_prims, tess_tri_chunk_prims(shape));
   }
}

/* =========================================================================
 * Payload Layout Calculation (Tight Component Packing of Live TCS Outputs)
 * ========================================================================= */

struct tess_payload_layout {
   unsigned out_v;
   uint8_t pv_mask[VARYING_SLOT_MAX];
   uint16_t pv_off[VARYING_SLOT_MAX][4]; /* byte offset within vertex record */
   unsigned pv_stride_B;
   uint8_t pc_mask[32];
   uint16_t pc_off[32][4]; /* byte offset relative to per-patch record start */
   unsigned pc_B;
   unsigned tcs_copy_B; /* out_v * pv_stride_B + pc_B */
   bool has_raw_levels;
   unsigned raw_levels_off; /* byte offset relative to per-patch record start */
   unsigned per_patch_B;    /* 40 + (tier==2 ? 0 : tcs_copy_B + raw_levels) */
   unsigned mp_tier;        /* 0 = 1-patch, 1 = general TCS, 2 = passthrough */
   unsigned mp_k;           /* patches per OBJECT WG (1..16) */
   unsigned mp_bin_desc_off;
   unsigned mp_large_end_off;
   unsigned mp_meta_off;
   unsigned payload_B;
};

static unsigned
calc_mp_payload_bytes(unsigned k, unsigned per_patch_B)
{
   unsigned table_B = 8u * DIV_ROUND_UP(k, 2u);
   return ALIGN_POT(HK_TESS_MP_HDR_B + table_B + k * per_patch_B, 16);
}

static void
configure_multipatch_layout(struct tess_payload_layout *pl, unsigned tier,
                            unsigned k)
{
   pl->mp_tier = tier;
   pl->mp_k = k;
   pl->per_patch_B =
      tier == 2
         ? HK_TESS_PAYLOAD_HEADER_B
         : (HK_TESS_PAYLOAD_HEADER_B + pl->tcs_copy_B +
            (pl->has_raw_levels ? 24u : 0u));
   unsigned half_table_B = 4u * DIV_ROUND_UP(k, 2u);
   pl->mp_bin_desc_off = HK_TESS_MP_HDR_B;
   pl->mp_large_end_off = pl->mp_bin_desc_off + half_table_B;
   pl->mp_meta_off = pl->mp_large_end_off + half_table_B;
   pl->payload_B = ALIGN_POT(pl->mp_meta_off + k * pl->per_patch_B, 16);
}

static void
compute_payload_layout(const nir_shader *tes, unsigned out_v,
                       struct tess_payload_layout *pl)
{
   memset(pl, 0, sizeof(*pl));
   pl->out_v = out_v;

   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)tes);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_per_vertex_input) {
            unsigned loc = nir_intrinsic_io_semantics(intr).location +
                           nir_src_as_uint(intr->src[1]);
            unsigned comp = nir_intrinsic_component(intr);
            pl->pv_mask[loc] |= BITFIELD_MASK(intr->def.num_components) << comp;
         } else if (intr->intrinsic == nir_intrinsic_load_input) {
            unsigned loc = nir_intrinsic_io_semantics(intr).location +
                           nir_src_as_uint(intr->src[0]);
            if (loc == VARYING_SLOT_TESS_LEVEL_OUTER ||
                loc == VARYING_SLOT_TESS_LEVEL_INNER) {
               pl->has_raw_levels = true;
            } else if (loc >= VARYING_SLOT_PATCH0 &&
                       loc < VARYING_SLOT_PATCH0 + 32) {
               unsigned comp = nir_intrinsic_component(intr);
               pl->pc_mask[loc - VARYING_SLOT_PATCH0] |=
                  BITFIELD_MASK(intr->def.num_components) << comp;
            }
         } else if (intr->intrinsic == nir_intrinsic_load_tess_level_outer ||
                    intr->intrinsic == nir_intrinsic_load_tess_level_inner) {
            pl->has_raw_levels = true;
         }
      }
   }

   unsigned pv_off = 0;
   for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc) {
      u_foreach_bit(c, pl->pv_mask[loc]) {
         pl->pv_off[loc][c] = pv_off;
         pv_off += 4;
      }
   }
   pl->pv_stride_B = pv_off;

   unsigned off = HK_TESS_PAYLOAD_HEADER_B + out_v * pl->pv_stride_B;
   unsigned pc_start = off;
   for (unsigned p = 0; p < 32; ++p) {
      u_foreach_bit(c, pl->pc_mask[p]) {
         pl->pc_off[p][c] = off;
         off += 4;
      }
   }
   pl->pc_B = off - pc_start;
   pl->tcs_copy_B = out_v * pl->pv_stride_B + pl->pc_B;
   if (pl->has_raw_levels) {
      pl->raw_levels_off = off;
      off += 24;
   }
   configure_multipatch_layout(pl, 0, 1);
}

/* =========================================================================
 * Static Passthrough-TCS Analyzer (Tier 2 Compact-Descriptor Multi-Patch)
 *
 * Proves when every live per-vertex TCS output read by TES is an unconditional
 * per-invocation passthrough of the corresponding VS output at gl_InvocationID,
 * with no patch constants or raw-level TES reads, and a cheap pure VS. When
 * eligible:
 *  - OBJECT strips per-vertex TCS stores, DCEs non-cull VS outputs (so culled
 *    patches never fetch normal/tangent/UV VBOs), and packs K <= 16 patches
 *    into <= 720 B <= 1,024 B of native 0xe0/0xe1 task payload.
 *  - MESH evaluates VS cooperatively once per surviving CP into threadgroup
 *    SHM before running the single shared TES body across packed patches.
 * ========================================================================= */

struct tcs_pt_channel {
   bool mapped;
   uint16_t vs_loc;
   uint8_t vs_comp;
};

struct tcs_passthrough_info {
   bool eligible;
   bool single_inv_patch_main;
   unsigned single_inv_id;
   uint8_t vs_tes_read_mask[VARYING_SLOT_MAX];
   struct tcs_pt_channel map[VARYING_SLOT_MAX][4];
};

static bool
is_tcs_self_vidx(nir_def *def, unsigned out_v)
{
   nir_scalar s = nir_scalar_resolved(def, 0);
   nir_instr *ins = nir_def_instr(s.def);
   if (ins->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(ins)->intrinsic == nir_intrinsic_load_invocation_id)
      return true;
   if (out_v == 1 && nir_scalar_is_const(s) && nir_scalar_as_uint(s) == 0)
      return true;
   return false;
}

/* Recognize direct TCS per-vertex passthrough channels (load_per_vertex_input
 * from the invocation's own control point). Packed/ALU-transformed TCS outputs
 * are intentionally excluded from Tier 2 and route cleanly to Tier 1. */
static bool
resolve_tcs_pt_channel(nir_def *val, unsigned comp, unsigned out_v,
                       struct tcs_pt_channel *out)
{
   memset(out, 0, sizeof(*out));
   nir_scalar s = nir_scalar_resolved(val, comp);
   nir_instr *ins = nir_def_instr(s.def);
   if (ins->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *ld = nir_instr_as_intrinsic(ins);
   if (ld->intrinsic != nir_intrinsic_load_per_vertex_input ||
       !nir_src_is_const(ld->src[1]) || !is_tcs_self_vidx(ld->src[0].ssa, out_v))
      return false;
   uint64_t vloc = (uint64_t)nir_intrinsic_io_semantics(ld).location +
                   nir_src_as_uint(ld->src[1]);
   unsigned vcomp = nir_intrinsic_component(ld) + s.comp;
   if (vloc >= VARYING_SLOT_MAX || vcomp >= 4)
      return false;
   *out = (struct tcs_pt_channel){
      .mapped = true,
      .vs_loc = (uint16_t)vloc,
      .vs_comp = (uint8_t)vcomp,
   };
   return true;
}

static bool
match_if_inv_eq_const(const nir_if *nif, bool in_then, unsigned *const_out)
{
   nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
   nir_instr *ins = nir_def_instr(cond.def);
   if (ins->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(ins);
   if (alu->op == nir_op_ieq || alu->op == nir_op_ine) {
      bool want_eq = (alu->op == nir_op_ieq) == in_then;
      if (!want_eq)
         return false;
      nir_scalar s0 =
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[cond.comp]);
      nir_scalar s1 =
         nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[cond.comp]);
      bool i0 = nir_def_instr(s0.def)->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(nir_def_instr(s0.def))->intrinsic ==
                   nir_intrinsic_load_invocation_id;
      bool i1 = nir_def_instr(s1.def)->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(nir_def_instr(s1.def))->intrinsic ==
                   nir_intrinsic_load_invocation_id;
      if (i0 && nir_scalar_is_const(s1)) {
         *const_out = (unsigned)nir_scalar_as_uint(s1);
         return true;
      }
      if (i1 && nir_scalar_is_const(s0)) {
         *const_out = (unsigned)nir_scalar_as_uint(s0);
         return true;
      }
      return false;
   }
   if (alu->op == nir_op_ult || alu->op == nir_op_uge) {
      bool want_lt = (alu->op == nir_op_ult) == in_then;
      if (!want_lt)
         return false;
      nir_scalar s0 =
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[cond.comp]);
      nir_scalar s1 =
         nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[cond.comp]);
      bool i0 = nir_def_instr(s0.def)->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(nir_def_instr(s0.def))->intrinsic ==
                   nir_intrinsic_load_invocation_id;
      if (i0 && nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 1u) {
         *const_out = 0;
         return true;
      }
   }
   return false;
}

static bool
block_enclosing_inv_const(nir_block *block, unsigned out_v, unsigned *const_out)
{
   if (out_v == 1) {
      *const_out = 0;
      return true;
   }
   nir_cf_node *child = &block->cf_node;
   for (nir_cf_node *p = child->parent; p; child = p, p = p->parent) {
      if (p->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(p);
      bool in_then = false;
      foreach_list_typed(nir_cf_node, n, node, &nif->then_list) {
         if (n == child) {
            in_then = true;
            break;
         }
      }
      unsigned c = 0;
      if (match_if_inv_eq_const(nif, in_then, &c)) {
         *const_out = c;
         return true;
      }
   }
   return false;
}

static bool
tcs_barrier_is_external(const nir_intrinsic_instr *intr)
{
   assert(intr->intrinsic == nir_intrinsic_barrier);
   nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
   if (modes & ~(nir_var_shader_out | nir_var_mem_shared))
      return true;
   if (modes != 0 && nir_intrinsic_memory_scope(intr) > SCOPE_WORKGROUP)
      return true;
   return false;
}

static nir_shader *
build_tcs_cull_clone(const nir_shader *tcs, bool single_inv,
                     unsigned single_inv_id)
{
   nir_shader *cull = nir_shader_clone(NULL, tcs);
   if (!cull)
      return NULL;
   nir_function_impl *impl = nir_shader_get_entrypoint(cull);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_per_vertex_output) {
            nir_instr_remove(instr);
         } else if (single_inv && intr->intrinsic == nir_intrinsic_barrier &&
                    !tcs_barrier_is_external(intr)) {
            nir_instr_remove(instr);
         } else if (single_inv &&
                    intr->intrinsic == nir_intrinsic_load_invocation_id) {
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def_replace(&intr->def, nir_imm_int(&b, single_inv_id));
         }
      }
   }
   nir_progress(true, impl, nir_metadata_none);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, cull, nir_opt_copy_prop);
      NIR_PASS(progress, cull, nir_opt_constant_folding);
      NIR_PASS(progress, cull, nir_opt_if, 0);
      NIR_PASS(progress, cull, nir_opt_dead_cf);
      NIR_PASS(progress, cull, nir_opt_dce);
   } while (progress);
   return cull;
}

static bool
analyze_tcs_passthrough(const nir_shader *vs_source, const nir_shader *vs,
                        const nir_shader *tcs, const nir_shader *tes,
                        const struct tess_payload_layout *pl,
                        struct tcs_passthrough_info *out)
{
   memset(out, 0, sizeof(*out));
   if (pl->pc_B != 0 || pl->has_raw_levels)
      return false;
   if (vs->info.float_controls_execution_mode !=
          tes->info.float_controls_execution_mode ||
       vs->info.writes_memory)
      return false;

   /* Reject if VS carries unlowered load_constant backed by VS constant_data
    * or atomic/volatile reads whose second evaluation in MESH could observe a
    * different value than OBJECT saw for the same control point. */
   nir_foreach_block(block, nir_shader_get_entrypoint((nir_shader *)vs)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (vs->constant_data_size > 0 &&
             intr->intrinsic == nir_intrinsic_load_constant)
            return false;
         if (nir_intrinsic_has_access(intr) &&
             (nir_intrinsic_access(intr) & (ACCESS_ATOMIC | ACCESS_VOLATILE)))
            return false;
      }
   }

   /* Verify every live TES per-vertex input component is unconditionally
    * written at top level by TCS as a direct passthrough of
    * gl_in[gl_InvocationID]. */
   bool seen[VARYING_SLOT_MAX][4] = {{false}};
   nir_function_impl *tcs_impl = nir_shader_get_entrypoint((nir_shader *)tcs);
   nir_foreach_block(block, tcs_impl) {
      bool top_level = block->cf_node.parent == &tcs_impl->cf_node;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump &&
             nir_instr_as_jump(instr)->type == nir_jump_return)
            return false;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_per_vertex_output)
            continue;
         unsigned loc = nir_intrinsic_io_semantics(intr).location +
                        nir_src_as_uint(intr->src[2]);
         if (loc >= VARYING_SLOT_MAX || !pl->pv_mask[loc])
            continue;
         unsigned comp = nir_intrinsic_component(intr);
         unsigned wmask = nir_intrinsic_write_mask(intr);
         u_foreach_bit(i, wmask) {
            unsigned c = comp + i;
            if (c >= 4 || !(pl->pv_mask[loc] & BITFIELD_BIT(c)))
               continue;
            if (!top_level || !is_tcs_self_vidx(intr->src[1].ssa, pl->out_v) ||
                seen[loc][c])
               return false;
            if (!resolve_tcs_pt_channel(intr->src[0].ssa, i, pl->out_v,
                                        &out->map[loc][c]))
               return false;
            seen[loc][c] = true;
         }
      }
   }

   for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc) {
      u_foreach_bit(c, pl->pv_mask[loc]) {
         if (!seen[loc][c])
            return false;
         const struct tcs_pt_channel *ch = &out->map[loc][c];
         out->vs_tes_read_mask[ch->vs_loc] |= BITFIELD_BIT(ch->vs_comp);
      }
   }

   /* Check VS re-evaluation cost on a DCE'd clone of the pre-VBO-expansion
    * VS keeping only TES-needed outputs: reject loops, >1 texture fetch, or
    * heavy non-trivial ALU (>256 real ALU ops excluding mov/vec swizzles). */
   nir_shader *vs_cost = nir_shader_clone(NULL, vs_source);
   if (!vs_cost)
      return false;
   nir_foreach_block(block, nir_shader_get_entrypoint(vs_cost)) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         unsigned loc = nir_intrinsic_io_semantics(intr).location +
                        nir_src_as_uint(intr->src[1]);
         unsigned comp = nir_intrinsic_component(intr);
         unsigned wmask = nir_intrinsic_write_mask(intr);
         unsigned keep =
            loc < VARYING_SLOT_MAX
               ? (wmask & ((unsigned)out->vs_tes_read_mask[loc] >> comp))
               : 0;
         if (!keep)
            nir_instr_remove(instr);
         else if (keep != wmask)
            nir_intrinsic_set_write_mask(intr, keep);
      }
   }
   NIR_PASS(_, vs_cost, nir_opt_dce);
   NIR_PASS(_, vs_cost, nir_opt_dead_cf);
   unsigned alu_ops = 0, tex_ops = 0;
   bool has_loop = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(vs_cost)) {
      for (nir_cf_node *p = block->cf_node.parent; p; p = p->parent) {
         if (p->type == nir_cf_node_loop) {
            has_loop = true;
            break;
         }
      }
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_op op = nir_instr_as_alu(instr)->op;
            if (op != nir_op_mov && !nir_op_is_vec(op))
               alu_ops++;
         } else if (instr->type == nir_instr_type_tex ||
                    (instr->type == nir_instr_type_intrinsic &&
                     nir_instr_as_intrinsic(instr)->intrinsic ==
                        nir_intrinsic_image_load_apple9_agx)) {
            tex_ops++;
         }
      }
   }
   ralloc_free(vs_cost);
   if (has_loop || alu_ops > 256 || tex_ops > 1)
      return false;

   /* Inspect post-strip tcs_cull to verify no TCS output reads remain after
    * stripping per-vertex stores and check whether tess-level computation runs
    * on a single invocation (unlocking K=16 parallel patches in 1 wave). */
   nir_shader *cull = build_tcs_cull_clone(tcs, false, 0);
   if (!cull)
      return false;
   bool uses_inv_id = false;
   bool has_ext_exec_bar = false;
   bool has_ext_effect = false;
   bool guarded_ok = true;
   bool have_id = false;
   unsigned inv_id = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(cull)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_per_vertex_output) {
            ralloc_free(cull);
            return false;
         }
         bool is_ext_bar =
            intr->intrinsic == nir_intrinsic_barrier &&
            tcs_barrier_is_external(intr);
         bool is_vol_or_atomic =
            nir_intrinsic_has_access(intr) &&
            (nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_ATOMIC));
         if (is_ext_bar && nir_intrinsic_execution_scope(intr) != SCOPE_NONE)
            has_ext_exec_bar = true;
         if (is_ext_bar || is_vol_or_atomic)
            has_ext_effect = true;
         if (intr->intrinsic == nir_intrinsic_load_invocation_id)
            uses_inv_id = true;
         if (intr->intrinsic == nir_intrinsic_store_output ||
             intr->intrinsic == nir_intrinsic_load_output ||
             is_ext_bar || is_vol_or_atomic) {
            unsigned c = 0;
            if (!block_enclosing_inv_const(block, pl->out_v, &c) ||
                c >= pl->out_v) {
               guarded_ok = false;
            } else if (!have_id) {
               have_id = true;
               inv_id = c;
            } else if (inv_id != c) {
               guarded_ok = false;
            }
         }
      }
   }
   ralloc_free(cull);

   if (!has_ext_exec_bar && !uses_inv_id && !has_ext_effect) {
      out->single_inv_patch_main = true;
      out->single_inv_id = 0;
   } else if (!has_ext_exec_bar && guarded_ok) {
      out->single_inv_patch_main = true;
      out->single_inv_id = have_id ? inv_id : 0;
   } else {
      out->single_inv_patch_main = false;
      out->single_inv_id = 0;
   }
   out->eligible = true;
   return true;
}

/* =========================================================================
 * Shared IO Vectorization & Constant Small-Divisor Helpers
 * ========================================================================= */

static void
nir_udiv_umod_dyn(nir_builder *b, nir_def *num, nir_def *den, nir_def **out_q,
                  nir_def **out_r)
{
   nir_def *q = nir_udiv(b, num, den);
   *out_q = q;
   *out_r = nir_isub(b, num, nir_imul(b, q, den));
}

/* Exact unsigned div/mod by small compile-time constant c in [1..32] for
 * dividends v < 1024 (workgroup lane / K*pcp / max_cps indices). */
static void
nir_udiv_umod_small_const(nir_builder *b, nir_def *v, unsigned c,
                          nir_def **out_q, nir_def **out_r)
{
   assert(c >= 1 && c <= 32);
   if (c == 1) {
      *out_q = v;
      *out_r = nir_imm_int(b, 0);
      return;
   }
   if (util_is_power_of_two_nonzero(c)) {
      unsigned shift = util_logbase2(c);
      *out_q = nir_ushr_imm(b, v, shift);
      *out_r = nir_iand_imm(b, v, c - 1);
      return;
   }
   unsigned magic = (65536u + c - 1u) / c;
   nir_def *q = nir_ushr_imm(b, nir_imul_imm(b, v, magic), 16);
   *out_q = q;
   *out_r = nir_isub(b, v, nir_imul_imm(b, q, c));
}

static unsigned
tess_pot_align(unsigned val)
{
   if (!val)
      return 16u;
   unsigned a = val & -val;
   return MIN2(a, 16u);
}

static nir_def *
emit_tess_mem_load(nir_builder *b, nir_def *base, const unsigned *offs,
                   unsigned num, bool is_shared, unsigned base_align)
{
   assert(num >= 1 && num <= 4);
   nir_def *comps[4] = {NULL};
   for (unsigned i = 0; i < num;) {
      unsigned run = 1;
      while (i + run < num && offs[i + run] == offs[i] + run * 4u)
         run++;
      unsigned w = run;
      unsigned amul = is_shared ? base_align : 4u;
      unsigned aoff = is_shared ? (offs[i] & (amul - 1u)) : 0u;
      if (is_shared) {
         unsigned eff = nir_combined_align(amul, aoff);
         if (w >= 4 && eff >= 16)
            w = 4;
         else if (w >= 3 && eff >= 16)
            w = 3;
         else if (w >= 2 && eff >= 8)
            w = 2;
         else
            w = 1;
      }
      nir_def *addr = base ? (offs[i] ? nir_iadd_imm(b, base, offs[i]) : base)
                           : nir_imm_int(b, offs[i]);
      nir_def *v = is_shared
                      ? nir_load_shared(b, w, 32, addr, .align_mul = amul,
                                        .align_offset = aoff)
                      : nir_load_task_payload(b, w, 32, addr, .align_mul = 4);
      for (unsigned k = 0; k < w; ++k)
         comps[i + k] = w == 1 ? v : nir_channel(b, v, k);
      i += w;
   }
   return num == 1 ? comps[0] : nir_vec(b, comps, num);
}

static void
emit_tess_mem_store(nir_builder *b, nir_def *base, nir_def **vals,
                    const unsigned *offs, unsigned count, bool is_shared,
                    unsigned base_align)
{
   for (unsigned i = 0; i < count;) {
      unsigned run = 1;
      while (i + run < count && run < 4 && offs[i + run] == offs[i] + run * 4u)
         run++;
      unsigned w = run;
      unsigned amul = is_shared ? base_align : 4u;
      unsigned aoff = is_shared ? (offs[i] & (amul - 1u)) : 0u;
      if (is_shared) {
         unsigned eff = nir_combined_align(amul, aoff);
         if (w >= 4 && eff >= 16)
            w = 4;
         else if (w >= 3 && eff >= 16)
            w = 3;
         else if (w >= 2 && eff >= 8)
            w = 2;
         else
            w = 1;
      }
      nir_def *addr = base ? (offs[i] ? nir_iadd_imm(b, base, offs[i]) : base)
                           : nir_imm_int(b, offs[i]);
      nir_def *vec = w == 1 ? vals[i] : nir_vec(b, &vals[i], w);
      if (is_shared) {
         nir_store_shared(b, vec, addr, .align_mul = amul, .align_offset = aoff,
                          .write_mask = nir_component_mask(w));
      } else {
         nir_store_task_payload(b, vec, addr, .align_mul = 4,
                                .write_mask = nir_component_mask(w));
      }
      i += w;
   }
}

static void
emit_shm_zero_vec4(nir_builder *b, nir_function_impl *impl, nir_def *lane,
                   unsigned base_off_B, unsigned size_B)
{
   assert((base_off_B & 15u) == 0 && (size_B & 15u) == 0);
   unsigned n_vec4 = size_B / 16u;
   if (!n_vec4)
      return;
   nir_def *zero4 = nir_imm_ivec4(b, 0, 0, 0, 0);
   unsigned iters = DIV_ROUND_UP(n_vec4, 32u);
   if (iters <= 2u) {
      for (unsigned it = 0; it < iters; ++it) {
         nir_def *q = it ? nir_iadd_imm(b, lane, it * 32u) : lane;
         nir_push_if(b, nir_ult_imm(b, q, n_vec4));
         nir_def *off =
            base_off_B ? nir_iadd_imm(b, nir_ishl_imm(b, q, 4), base_off_B)
                       : nir_ishl_imm(b, q, 4);
         nir_store_shared(b, zero4, off, .align_mul = 16, .write_mask = 15);
         nir_pop_if(b, NULL);
      }
   } else {
      nir_variable *q_v =
         nir_local_variable_create(impl, glsl_uint_type(), "ft_z4_q");
      nir_store_var(b, q_v, lane, 1);
      nir_loop *loop = nir_push_loop(b);
      loop->control = nir_loop_control_dont_unroll;
      {
         nir_def *q = nir_load_var(b, q_v);
         nir_push_if(b, nir_uge_imm(b, q, n_vec4));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, NULL);
         nir_def *off =
            base_off_B ? nir_iadd_imm(b, nir_ishl_imm(b, q, 4), base_off_B)
                       : nir_ishl_imm(b, q, 4);
         nir_store_shared(b, zero4, off, .align_mul = 16, .write_mask = 15);
         nir_store_var(b, q_v, nir_iadd_imm(b, q, 32), 1);
      }
      nir_pop_loop(b, loop);
   }
}

static void
emit_shm_to_payload_chunk(nir_builder *b, nir_function_impl *impl,
                          nir_def *lane, nir_def *src_base, nir_def *dst_base,
                          unsigned base_off, unsigned count, unsigned comps,
                          const char *var_name)
{
   assert(comps == 1 || comps == 2 || comps == 4);
   const unsigned elem_bytes = comps * 4u;
   const unsigned shift = util_logbase2(elem_bytes);
   const unsigned wmask = nir_component_mask(comps);
   const unsigned iters = DIV_ROUND_UP(count, 32u);
   if (iters <= 2u) {
      for (unsigned it = 0; it < iters; ++it) {
         nir_def *q = it ? nir_iadd_imm(b, lane, it * 32u) : lane;
         nir_push_if(b, nir_ult_imm(b, q, count));
         nir_def *off = base_off
                           ? nir_iadd_imm(b, nir_ishl_imm(b, q, shift), base_off)
                           : nir_ishl_imm(b, q, shift);
         nir_def *v = nir_load_shared(b, comps, 32, nir_iadd(b, src_base, off),
                                      .align_mul = elem_bytes);
         nir_store_task_payload(b, v, nir_iadd(b, dst_base, off),
                                .align_mul = 4, .write_mask = wmask);
         nir_pop_if(b, NULL);
      }
   } else {
      nir_variable *q_v =
         nir_local_variable_create(impl, glsl_uint_type(), var_name);
      nir_store_var(b, q_v, lane, 1);
      nir_loop *loop = nir_push_loop(b);
      loop->control = nir_loop_control_dont_unroll;
      {
         nir_def *q = nir_load_var(b, q_v);
         nir_push_if(b, nir_uge_imm(b, q, count));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, NULL);
         nir_def *off = base_off
                           ? nir_iadd_imm(b, nir_ishl_imm(b, q, shift), base_off)
                           : nir_ishl_imm(b, q, shift);
         nir_def *v = nir_load_shared(b, comps, 32, nir_iadd(b, src_base, off),
                                      .align_mul = elem_bytes);
         nir_store_task_payload(b, v, nir_iadd(b, dst_base, off),
                                .align_mul = 4, .write_mask = wmask);
         nir_store_var(b, q_v, nir_iadd_imm(b, q, 32), 1);
      }
      nir_pop_loop(b, loop);
   }
}

static void
emit_shm_to_payload_copy(nir_builder *b, nir_function_impl *impl, nir_def *lane,
                         nir_def *src_base, nir_def *dst_base,
                         unsigned copy_bytes, unsigned src_align)
{
   assert((copy_bytes & 3u) == 0);
   unsigned n_vec4 = src_align >= 16u ? copy_bytes / 16u : 0u;
   unsigned rem_off = n_vec4 * 16u;
   if (n_vec4 > 0) {
      emit_shm_to_payload_chunk(b, impl, lane, src_base, dst_base, 0, n_vec4, 4,
                                "ft_cp_q4");
   }

   unsigned rem_bytes = copy_bytes - rem_off;
   if (rem_bytes == 0)
      return;

   if (src_align >= 16u && (rem_bytes == 12u || rem_bytes == 8u)) {
      unsigned w = rem_bytes / 4u;
      nir_push_if(b, nir_ieq_imm(b, lane, 0));
      nir_def *src_a = rem_off ? nir_iadd_imm(b, src_base, rem_off) : src_base;
      nir_def *dst_a = rem_off ? nir_iadd_imm(b, dst_base, rem_off) : dst_base;
      nir_def *v = nir_load_shared(b, w, 32, src_a, .align_mul = 16);
      nir_store_task_payload(b, v, dst_a, .align_mul = 4,
                             .write_mask = nir_component_mask(w));
      nir_pop_if(b, NULL);
      return;
   }

   if (src_align >= 8u && rem_bytes >= 8u && n_vec4 == 0) {
      unsigned n_vec2 = rem_bytes / 8u;
      emit_shm_to_payload_chunk(b, impl, lane, src_base, dst_base, 0, n_vec2, 2,
                                "ft_cp_q2");
      rem_off += n_vec2 * 8u;
      rem_bytes = copy_bytes - rem_off;
   }

   if (rem_bytes > 0) {
      emit_shm_to_payload_chunk(b, impl, lane, src_base, dst_base, rem_off,
                                rem_bytes / 4u, 1, "ft_cp_w");
   }
}

struct tess_wave_loop {
   nir_variable *idx_v;
   nir_loop *loop;
   nir_if *guard_if;
   nir_def *idx;
};

static void
tess_wave_loop_begin(nir_builder *b, nir_function_impl *impl, nir_def *lane,
                     nir_def *limit, bool multi_iter, bool dont_unroll,
                     const char *name, struct tess_wave_loop *wl)
{
   *wl = (struct tess_wave_loop){0};
   if (multi_iter) {
      wl->idx_v = nir_local_variable_create(impl, glsl_uint_type(), name);
      nir_store_var(b, wl->idx_v, lane, 1);
      wl->loop = nir_push_loop(b);
      if (dont_unroll)
         wl->loop->control = nir_loop_control_dont_unroll;
      wl->idx = nir_load_var(b, wl->idx_v);
      nir_push_if(b, nir_uge(b, wl->idx, limit));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
   } else {
      wl->idx = lane;
      wl->guard_if = nir_push_if(b, nir_ult(b, wl->idx, limit));
      wl->guard_if->control = nir_selection_control_dont_flatten;
   }
}

static void
tess_wave_loop_end(nir_builder *b, struct tess_wave_loop *wl)
{
   if (wl->guard_if)
      nir_pop_if(b, wl->guard_if);
   if (wl->loop) {
      nir_store_var(b, wl->idx_v, nir_iadd_imm(b, wl->idx, 32), 1);
      nir_pop_loop(b, wl->loop);
   }
}

struct tess_fused_vs_ctx {
   nir_shader *vs;
   const uint8_t *read_mask;
   nir_variable *slot_vars[VARYING_SLOT_MAX];
   struct hk_nir_fused_vs_lower lower;
};

struct tess_fused_vs_dst {
   nir_variable *vid;
   nir_variable *vpos;
   nir_variable *iid;
   nir_variable *fv;
   nir_variable *bi;
   nir_variable *out[VARYING_SLOT_MAX];
};

static bool
prepare_fused_vs_template(nir_shader *vs, const uint8_t *read_mask,
                          struct tess_fused_vs_ctx *ctx)
{
   memset(ctx, 0, sizeof(*ctx));
   ctx->vs = vs;
   ctx->read_mask = read_mask;
   ctx->lower.vs_read_mask = read_mask;
   ctx->lower.vs_slot_vars = ctx->slot_vars;
   if (!vs || !read_mask)
      return false;

   bool any_read = false;
   for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc) {
      if (read_mask[loc]) {
         any_read = true;
         ctx->slot_vars[loc] = nir_variable_create(
            vs, nir_var_shader_temp, glsl_vec4_type(), "ft_vs_slot");
      }
   }
   if (!any_read)
      return false;

   ctx->lower.in_vertex_id =
      nir_variable_create(vs, nir_var_shader_temp, glsl_uint_type(), "ft_vid");
   ctx->lower.in_vertex_pos =
      nir_variable_create(vs, nir_var_shader_temp, glsl_uint_type(), "ft_vpos");
   ctx->lower.in_instance_id =
      nir_variable_create(vs, nir_var_shader_temp, glsl_uint_type(), "ft_iid");
   ctx->lower.in_first_vertex =
      nir_variable_create(vs, nir_var_shader_temp, glsl_uint_type(), "ft_fv");
   ctx->lower.in_base_instance =
      nir_variable_create(vs, nir_var_shader_temp, glsl_uint_type(), "ft_bi");
   NIR_PASS(_, vs, nir_shader_intrinsics_pass, hk_nir_fused_lower_vs_intr,
            nir_metadata_none, &ctx->lower);
   NIR_PASS(_, vs, nir_opt_dce);
   NIR_PASS(_, vs, nir_opt_dead_cf);
   return true;
}

static void
create_fused_vs_dst_vars(nir_shader *dst, const uint8_t *read_mask,
                         struct tess_fused_vs_dst *d)
{
   memset(d, 0, sizeof(*d));
   d->vid = nir_variable_create(dst, nir_var_shader_temp, glsl_uint_type(),
                                "ft_v_vid");
   d->vpos = nir_variable_create(dst, nir_var_shader_temp, glsl_uint_type(),
                                 "ft_v_vpos");
   d->iid = nir_variable_create(dst, nir_var_shader_temp, glsl_uint_type(),
                                "ft_v_iid");
   d->fv = nir_variable_create(dst, nir_var_shader_temp, glsl_uint_type(),
                               "ft_v_fv");
   d->bi = nir_variable_create(dst, nir_var_shader_temp, glsl_uint_type(),
                               "ft_v_bi");
   for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc) {
      if (read_mask[loc])
         d->out[loc] = nir_variable_create(dst, nir_var_shader_temp,
                                           glsl_vec4_type(), "ft_v_out");
   }
}

static void
inline_fused_vs_eval(nir_builder *b, const struct tess_fused_vs_ctx *ctx,
                     const struct tess_fused_vs_dst *d, bool run_vs,
                     nir_def *vpos, nir_def *index_buffer,
                     nir_def *index_buffer_size, nir_def *index_size_B,
                     nir_def *first_vertex, nir_def *instance_id,
                     nir_def *base_instance)
{
   for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc) {
      if (!d->out[loc])
         continue;
      nir_def *def = loc == VARYING_SLOT_POS ? nir_imm_vec4(b, 0, 0, 0, 1)
                                             : nir_imm_vec4(b, 0, 0, 0, 0);
      nir_store_var(b, d->out[loc], def, 15);
   }
   if (!run_vs)
      return;

   nir_def *vid_zb = hk_nir_fused_fetch_vertex_id_zero_base(
      b, vpos, index_buffer, index_buffer_size, index_size_B);
   nir_def *vid = nir_iadd(b, vid_zb, first_vertex);
   nir_store_var(b, d->vpos, vid_zb, 1);
   nir_store_var(b, d->vid, vid, 1);
   nir_store_var(b, d->iid, instance_id, 1);
   nir_store_var(b, d->fv, first_vertex, 1);
   nir_store_var(b, d->bi, base_instance, 1);

   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   _mesa_hash_table_insert(remap, ctx->lower.in_vertex_id, d->vid);
   _mesa_hash_table_insert(remap, ctx->lower.in_vertex_pos, d->vpos);
   _mesa_hash_table_insert(remap, ctx->lower.in_instance_id, d->iid);
   _mesa_hash_table_insert(remap, ctx->lower.in_first_vertex, d->fv);
   _mesa_hash_table_insert(remap, ctx->lower.in_base_instance, d->bi);
   for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc) {
      if (ctx->slot_vars[loc])
         _mesa_hash_table_insert(remap, ctx->slot_vars[loc], d->out[loc]);
   }
   nir_inline_function_impl(b, nir_shader_get_entrypoint(ctx->vs), NULL, remap);
   _mesa_hash_table_destroy(remap, NULL);
}

static bool
tess_mem_vectorize_cb(unsigned align_mul, unsigned align_offset,
                      unsigned bit_size, unsigned num_components,
                      int64_t hole_size, nir_intrinsic_instr *low,
                      nir_intrinsic_instr *high, void *data)
{
   if (hole_size != 0 || bit_size != 32 || num_components < 2 ||
       num_components > 4)
      return false;
   unsigned align = nir_combined_align(align_mul, align_offset);
   if (low->intrinsic == nir_intrinsic_load_shared ||
       low->intrinsic == nir_intrinsic_store_shared) {
      unsigned req = num_components == 2 ? 8 : 16;
      return align >= req;
   }
   return align >= 4;
}

/* Vectorize task_payload and shared loads/stores BEFORE agx_nir_lower_apple9_mesh
 * wraps 32-bit payload offsets in u2u64 (which would otherwise block merging
 * pre-scalarized DXVK/SPIR-V TES payload reads into vec2/vec3/vec4). */
static void
tess_opt_vectorize_io(nir_shader *nir)
{
   if (nir->options)
      NIR_PASS(_, nir, nir_opt_algebraic);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_dce);
   const nir_load_store_vectorize_options vec_opts = {
      .modes = nir_var_mem_task_payload | nir_var_mem_shared,
      .callback = tess_mem_vectorize_cb,
   };
   if (nir_opt_load_store_vectorize(nir, &vec_opts)) {
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
}

/* =========================================================================
 * Part 1: Synthesize OBJECT(VS + TCS) NIR Shader
 * ========================================================================= */

struct tcs_lower_state {
   const struct tess_payload_layout *pl;
   const uint8_t *vs_read_mask;
   const uint16_t (*vs_shm_off)[4];
   unsigned vs_stride_B;
   unsigned vs_shm_off_B;
   unsigned max_input_pcp;
   bool tcs_to_shm;
   unsigned tcs_shm_off_B;
   unsigned tcs_shm_stride_B;
   nir_def *inv_id;
   nir_def *patch_local;
   nir_def *patch_id;
   nir_def *instance_id;
   nir_def *base_instance;
   nir_def *input_patch_size;
};

static bool
lower_tcs_intr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct tcs_lower_state *s = data;
   assert(s->patch_local);
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_invocation_id:
      nir_def_replace(&intr->def,
                      s->pl->out_v == 1 ? nir_imm_int(b, 0) : s->inv_id);
      return true;
   case nir_intrinsic_load_primitive_id:
      nir_def_replace(&intr->def, s->patch_id);
      return true;
   case nir_intrinsic_load_instance_id:
      nir_def_replace(&intr->def, s->instance_id);
      return true;
   case nir_intrinsic_load_base_instance:
      nir_def_replace(&intr->def, s->base_instance);
      return true;
   case nir_intrinsic_load_patch_vertices_in:
      nir_def_replace(&intr->def, s->input_patch_size);
      return true;
   case nir_intrinsic_load_per_vertex_input: {
      unsigned loc = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[1]);
      unsigned comp = nir_intrinsic_component(intr);
      unsigned num = intr->def.num_components;
      nir_def *vidx =
         nir_umin(b, intr->src[0].ssa, nir_imm_int(b, s->max_input_pcp - 1));
      nir_def *vslot =
         nir_iadd(b, nir_imul_imm(b, s->patch_local, s->max_input_pcp), vidx);
      nir_def *vbase = nir_iadd_imm(
         b, nir_imul_imm(b, vslot, s->vs_stride_B), s->vs_shm_off_B);
      unsigned offs[4];
      for (unsigned i = 0; i < num; ++i)
         offs[i] = s->vs_shm_off[loc][comp + i];
      unsigned base_align =
         MIN2(tess_pot_align(s->vs_shm_off_B), tess_pot_align(s->vs_stride_B));
      nir_def_replace(&intr->def, emit_tess_mem_load(b, vbase, offs, num, true,
                                                     base_align));
      return true;
   }
   case nir_intrinsic_store_per_vertex_output: {
      unsigned loc = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[2]);
      unsigned comp = nir_intrinsic_component(intr);
      unsigned wmask = nir_intrinsic_write_mask(intr);
      if (s->pl->mp_tier != 2 && loc < VARYING_SLOT_MAX && s->pl->pv_mask[loc]) {
         nir_def *vals[4];
         unsigned offs[4];
         unsigned n = 0;
         u_foreach_bit(i, wmask) {
            unsigned c = comp + i;
            if (!(s->pl->pv_mask[loc] & BITFIELD_BIT(c)))
               continue;
            vals[n] = nir_channel(b, intr->src[0].ssa, i);
            offs[n] = s->pl->pv_off[loc][c];
            n++;
         }
         if (n > 0) {
            nir_def *vidx =
               nir_umin(b, intr->src[1].ssa, nir_imm_int(b, s->pl->out_v - 1));
            nir_def *vbase;
            unsigned base_align = 4;
            if (s->tcs_to_shm) {
               nir_def *pbase = nir_iadd_imm(
                  b, nir_imul_imm(b, s->patch_local, s->tcs_shm_stride_B),
                  s->tcs_shm_off_B);
               vbase = nir_iadd(b, pbase, nir_imul_imm(b, vidx, s->pl->pv_stride_B));
               unsigned patch_align =
                  MIN2(tess_pot_align(s->tcs_shm_off_B),
                       tess_pot_align(s->tcs_shm_stride_B));
               base_align = MIN2(patch_align, tess_pot_align(s->pl->pv_stride_B));
            } else {
               vbase = nir_iadd_imm(b, nir_imul_imm(b, vidx, s->pl->pv_stride_B),
                                    s->pl->mp_meta_off + HK_TESS_PAYLOAD_HEADER_B);
            }
            emit_tess_mem_store(b, vbase, vals, offs, n, s->tcs_to_shm,
                                base_align);
         }
      }
      nir_instr_remove(&intr->instr);
      return true;
   }
   case nir_intrinsic_store_output: {
      unsigned loc = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[1]);
      unsigned comp = nir_intrinsic_component(intr);
      unsigned wmask = nir_intrinsic_write_mask(intr);
      if (loc == VARYING_SLOT_TESS_LEVEL_OUTER ||
          loc == VARYING_SLOT_TESS_LEVEL_INNER) {
         unsigned base_idx = loc == VARYING_SLOT_TESS_LEVEL_INNER ? 4 : 0;
         unsigned max_c = loc == VARYING_SLOT_TESS_LEVEL_INNER ? 2 : 4;
         nir_def *vals[4];
         unsigned offs[4];
         unsigned n = 0;
         u_foreach_bit(i, wmask) {
            unsigned c = comp + i;
            if (c >= max_c)
               continue;
            vals[n] = nir_channel(b, intr->src[0].ssa, i);
            offs[n] = (base_idx + c) * 4u;
            n++;
         }
         if (n > 0) {
            nir_def *lbase =
               nir_imul_imm(b, s->patch_local, HK_TESS_SHM_LEVELS_B);
            emit_tess_mem_store(b, lbase, vals, offs, n, true,
                                tess_pot_align(HK_TESS_SHM_LEVELS_B));
         }
      } else if (s->pl->mp_tier != 2 && loc >= VARYING_SLOT_PATCH0 &&
                 loc < VARYING_SLOT_PATCH0 + 32) {
         unsigned p = loc - VARYING_SLOT_PATCH0;
         nir_def *vals[4];
         unsigned offs[4];
         unsigned n = 0;
         u_foreach_bit(i, wmask) {
            unsigned c = comp + i;
            if (!(s->pl->pc_mask[p] & BITFIELD_BIT(c)))
               continue;
            vals[n] = nir_channel(b, intr->src[0].ssa, i);
            offs[n] = s->tcs_to_shm
                         ? (s->pl->pc_off[p][c] - HK_TESS_PAYLOAD_HEADER_B)
                         : s->pl->pc_off[p][c];
            n++;
         }
         if (n > 0) {
            nir_def *pbase = NULL;
            unsigned base_align = 4;
            if (s->tcs_to_shm) {
               pbase = nir_iadd_imm(
                  b, nir_imul_imm(b, s->patch_local, s->tcs_shm_stride_B),
                  s->tcs_shm_off_B);
               base_align = MIN2(tess_pot_align(s->tcs_shm_off_B),
                                 tess_pot_align(s->tcs_shm_stride_B));
            } else {
               pbase = nir_imm_int(b, s->pl->mp_meta_off);
            }
            emit_tess_mem_store(b, pbase, vals, offs, n, s->tcs_to_shm,
                                base_align);
         }
      }
      nir_instr_remove(&intr->instr);
      return true;
   }
   case nir_intrinsic_load_output: {
      unsigned loc = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[0]);
      unsigned comp = nir_intrinsic_component(intr);
      unsigned num = intr->def.num_components;
      unsigned base_idx = loc == VARYING_SLOT_TESS_LEVEL_INNER ? 4 : 0;
      nir_def *lbase = nir_imul_imm(b, s->patch_local, HK_TESS_SHM_LEVELS_B);
      unsigned offs[4];
      for (unsigned i = 0; i < num; ++i)
         offs[i] = (base_idx + comp + i) * 4u;
      nir_def_replace(
         &intr->def,
         emit_tess_mem_load(b, lbase, offs, num, true,
                            tess_pot_align(HK_TESS_SHM_LEVELS_B)));
      return true;
   }
   case nir_intrinsic_barrier: {
      /* Translate TCS output memory class to every backing storage class used
       * by lowered TCS outputs (shared tess_levels / staged outputs + task
       * payload backed by global memory). Preserve memory-only barriers and
       * original semantics and scope rather than dropping them. */
      nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (modes & nir_var_shader_out) {
         modes = (modes & ~nir_var_shader_out) | nir_var_mem_shared |
                 nir_var_mem_task_payload;
         nir_intrinsic_set_memory_modes(intr, modes);
      }
      if (nir_intrinsic_execution_scope(intr) != SCOPE_NONE) {
         nir_intrinsic_set_execution_scope(intr, SCOPE_WORKGROUP);
         if (modes && nir_intrinsic_memory_scope(intr) < SCOPE_WORKGROUP)
            nir_intrinsic_set_memory_scope(intr, SCOPE_WORKGROUP);
      }
      return true;
   }
   default:
      return false;
   }
}

struct tcs_split_barrier {
   mesa_scope memory_scope;
   nir_memory_semantics memory_semantics;
   nir_variable_mode memory_modes;
};

static void
emit_tcs_split_barrier(nir_builder *b, const struct tcs_split_barrier *sb)
{
   nir_variable_mode modes = sb->memory_modes;
   if (modes & nir_var_shader_out) {
      modes = (modes & ~nir_var_shader_out) | nir_var_mem_shared |
              nir_var_mem_task_payload;
   }
   mesa_scope mem_scope = sb->memory_scope;
   if (modes && mem_scope < SCOPE_WORKGROUP)
      mem_scope = SCOPE_WORKGROUP;
   nir_memory_semantics sem = sb->memory_semantics;
   if (modes && !sem)
      sem = NIR_MEMORY_ACQ_REL;
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = mem_scope,
               .memory_semantics = sem,
               .memory_modes = modes);
}

struct patch_tess_calc {
   nir_def *f_out[4];
   nir_def *f_in[2];
   nir_def *packed_n_out;
   nir_def *packed_n_in_flags;
   nir_def *w_prefix;
   nir_def *child_wgs;
   nir_def *is_small;
   nir_def *v_patch;
   nir_def *p_patch;
};

/* Emit pipeline statistics atomics ONCE per parent OBJECT WG (hoisted from
 * child MESH WGs so high-tessellation draws execute 10x-300x fewer global L2
 * atomics while preserving exact Vulkan domain-point & primitive counts).
 * Must be called in uniform CF across all 32 lanes. */
static void
emit_tess_pipeline_stats_wg(nir_builder *b, nir_def *tp, nir_def *lane,
                            nir_def *v_val, nir_def *p_val)
{
   nir_def *mask = hk_nir_fused_param_u32(
      b, tp, offsetof(struct hk_apple9_fused_tess_params, stat_mask));
   nir_if *if_any = nir_push_if(b, nir_ine_imm(b, mask, 0));
   if_any->control = nir_selection_control_dont_flatten;
   {
      nir_def *v_tot = nir_reduce(b, v_val, .reduction_op = nir_op_iadd);
      nir_def *p_tot = nir_reduce(b, p_val, .reduction_op = nir_op_iadd);

      nir_if *if_l0 = nir_push_if(b, nir_ieq_imm(b, lane, 0));
      if_l0->control = nir_selection_control_dont_flatten;
      {
         nir_if *if_tes = nir_push_if(
            b, nir_iand(b, nir_test_mask(b, mask, 1u), nir_ine_imm(b, v_tot, 0)));
         nir_def *a_tes = hk_nir_fused_param_u64(
            b, tp, offsetof(struct hk_apple9_fused_tess_params, stat_tes_invocations));
         nir_global_atomic(b, 32, a_tes, v_tot, .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(b, if_tes);

         nir_if *if_cinv = nir_push_if(
            b, nir_iand(b, nir_test_mask(b, mask, 2u), nir_ine_imm(b, p_tot, 0)));
         nir_def *a_cinv = hk_nir_fused_param_u64(
            b, tp, offsetof(struct hk_apple9_fused_tess_params, stat_clip_invocations));
         nir_global_atomic(b, 32, a_cinv, p_tot, .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(b, if_cinv);

         nir_if *if_cprim = nir_push_if(
            b, nir_iand(b, nir_test_mask(b, mask, 4u), nir_ine_imm(b, p_tot, 0)));
         nir_def *a_cprim = hk_nir_fused_param_u64(
            b, tp, offsetof(struct hk_apple9_fused_tess_params, stat_clip_primitives));
         nir_global_atomic(b, 32, a_cprim, p_tot, .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(b, if_cprim);
      }
      nir_pop_if(b, if_l0);
   }
   nir_pop_if(b, if_any);
}

/* Shared per-patch clamping, 16.16 fixed-point seg-count derivation, whole-patch
 * classification, and multi-WG count calculation (via libagx tess_fused.cl). */
static void
emit_patch_tess_calc(nir_builder *b, enum tess_primitive_mode domain,
                     enum gl_tess_spacing spacing,
                     const struct tess_meshlet_shape *shape,
                     nir_def *const raw_out[4], nir_def *const raw_in[2],
                     struct patch_tess_calc *res)
{
   const bool is_quad = domain == TESS_PRIMITIVE_QUADS;
   nir_def *is_quad_v = nir_imm_bool(b, is_quad);
   nir_def *sp_v = nir_imm_int(b, tess_fused_spacing_id(spacing));
   nir_def *raw_out_v = nir_vec4(b, raw_out[0], raw_out[1], raw_out[2],
                                 is_quad ? raw_out[3] : nir_imm_float(b, 1.0f));
   nir_def *raw_in_v = nir_vec2(b, raw_in[0],
                                is_quad ? raw_in[1] : nir_imm_float(b, 1.0f));

   nir_def *f_out_v = libagx_tess_clamp_outer(b, is_quad_v, sp_v, raw_out_v);
   nir_def *f_in_v =
      libagx_tess_clamp_inner(b, is_quad_v, sp_v, f_out_v, raw_in_v);

   nir_def *shape_v = nir_imm_ivec4(
      b, shape->max_v, shape->max_p, shape->p_strip,
      is_quad ? tess_quad_int_chunk_cells(shape) : tess_tri_chunk_prims(shape));
   nir_def *cnt =
      libagx_tess_patch_counts(b, is_quad_v, sp_v, f_out_v, f_in_v, shape_v);

   for (unsigned e = 0; e < 4; ++e)
      res->f_out[e] = nir_channel(b, f_out_v, e);
   for (unsigned a = 0; a < 2; ++a)
      res->f_in[a] = nir_channel(b, f_in_v, a);

   nir_def *vp_pk = nir_channel(b, cnt, 2);
   nir_def *wg_pk = nir_channel(b, cnt, 3);
   res->packed_n_out = nir_channel(b, cnt, 0);
   res->packed_n_in_flags = nir_channel(b, cnt, 1);
   if (spacing == TESS_SPACING_EQUAL) {
      res->f_in[0] =
         nir_u2f32(b, nir_iand_imm(b, res->packed_n_in_flags, 0xff));
      if (is_quad) {
         res->f_in[1] = nir_u2f32(
            b, nir_iand_imm(b, nir_ushr_imm(b, res->packed_n_in_flags, 8), 0xff));
      }
   }
   res->v_patch = nir_iand_imm(b, vp_pk, 0xffff);
   res->p_patch = nir_ushr_imm(b, vp_pk, 16);
   res->w_prefix = nir_iand_imm(b, wg_pk, 0x7fff);
   res->child_wgs = nir_iand_imm(b, nir_ushr_imm(b, wg_pk, 15), 0xffff);
   res->is_small = nir_ine_imm(b, nir_ushr_imm(b, wg_pk, 31), 0);
}

static void
scan_tcs_vs_reads(const nir_shader *tcs, uint8_t vs_read_mask[VARYING_SLOT_MAX],
                  bool *vs_any_read, unsigned *max_const_vidx)
{
   memset(vs_read_mask, 0, VARYING_SLOT_MAX);
   *vs_any_read = false;
   if (max_const_vidx)
      *max_const_vidx = 0;
   nir_function_impl *tcs_impl = nir_shader_get_entrypoint((nir_shader *)tcs);
   nir_foreach_block(block, tcs_impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_per_vertex_input) {
            unsigned loc = nir_intrinsic_io_semantics(intr).location +
                           nir_src_as_uint(intr->src[1]);
            unsigned comp = nir_intrinsic_component(intr);
            vs_read_mask[loc] |= BITFIELD_MASK(intr->def.num_components) << comp;
            *vs_any_read = true;
            if (max_const_vidx && nir_src_is_const(intr->src[0])) {
               unsigned idx = nir_src_as_uint(intr->src[0]);
               if (idx < 32 && idx + 1 > *max_const_vidx)
                  *max_const_vidx = idx + 1;
            }
         }
      }
   }
}

/* Append one order-preserving child-WG segment (u16 desc + u16 end_wg) into
 * the packed u32 arrays at mp_bin_desc_off / mp_large_end_off. */
static void
emit_mp_seg_record(nir_builder *b, const struct tess_payload_layout *pl,
                   nir_variable *n_segs_v, nir_variable *d_lo_v,
                   nir_variable *e_lo_v, nir_def *desc, nir_def *end_wg)
{
   nir_def *ns = nir_load_var(b, n_segs_v);
   nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, ns, 1), 0));
   {
      nir_store_var(b, d_lo_v, desc, 1);
      nir_store_var(b, e_lo_v, end_wg, 1);
   }
   nir_push_else(b, NULL);
   {
      nir_def *word_off = nir_ishl_imm(b, nir_ushr_imm(b, ns, 1), 2);
      nir_def *dword = nir_ior(b, nir_load_var(b, d_lo_v),
                               nir_ishl_imm(b, desc, 16));
      nir_def *eword = nir_ior(b, nir_load_var(b, e_lo_v),
                               nir_ishl_imm(b, end_wg, 16));
      nir_store_task_payload(
         b, dword, nir_iadd_imm(b, word_off, pl->mp_bin_desc_off),
         .align_mul = 4, .write_mask = 1);
      nir_store_task_payload(
         b, eword, nir_iadd_imm(b, word_off, pl->mp_large_end_off),
         .align_mul = 4, .write_mask = 1);
   }
   nir_pop_if(b, NULL);
   nir_store_var(b, n_segs_v, nir_iadd_imm(b, ns, 1), 1);
}

/* Unified OBJECT(VS+TCS) builder (K = 1..16 patches per OBJECT WG):
 *  - Tier 0/1 (General TCS): runs K patches in parallel (K * out_v <= 32),
 *    stages TCS outputs in SHM (or directly in task payload if K=1 exceeds SHM),
 *    culls + compacts in strict input order via subgroupBallot, copies ONLY
 *    surviving patches into 0xe0/0xe1 task payload.
 *  - Tier 2 (Passthrough TCS): strips per-vertex TCS stores, DCEs non-cull VS
 *    outputs, runs K <= 16 patches in parallel, compacts surviving patches in
 *    input order into compact 40 B descriptors + seg_desc + seg_wg_end (<= 720 B). */
static nir_shader *
build_object_shader_mp(nir_shader *vs, nir_shader *tcs_in,
                       enum tess_primitive_mode domain,
                       enum gl_tess_spacing spacing,
                       const struct tess_payload_layout *pl,
                       const struct tess_meshlet_shape *shape,
                       const struct tcs_passthrough_info *pt,
                       unsigned max_input_pcp, unsigned static_input_patch_size,
                       bool enable_pipeline_stats, const char **reason)
{
   const unsigned K = pl->mp_k;
   const bool tier2 = pl->mp_tier == 2;
   const bool single_inv_t2 = tier2 && pt && pt->single_inv_patch_main;
   assert(K >= 1 && K <= HK_TESS_MP_MAX_K);
   assert(single_inv_t2 || K * pl->out_v <= 32u);

   nir_shader *tcs = tcs_in;
   if (tier2) {
      tcs = build_tcs_cull_clone(tcs_in, single_inv_t2,
                                 single_inv_t2 ? pt->single_inv_id : 0);
      ralloc_free(tcs_in);
      if (!tcs) {
         if (reason)
            *reason = "out of memory building Tier 2 TCS cull clone";
         return NULL;
      }
   }

   uint8_t vs_read_mask[VARYING_SLOT_MAX];
   bool vs_any_read = false;
   scan_tcs_vs_reads(tcs, vs_read_mask, &vs_any_read, NULL);

   uint16_t vs_shm_off[VARYING_SLOT_MAX][4];
   memset(vs_shm_off, 0, sizeof(vs_shm_off));
   unsigned vs_stride_B = 0;
   for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc) {
      u_foreach_bit(c, vs_read_mask[loc]) {
         vs_shm_off[loc][c] = vs_stride_B;
         vs_stride_B += 4;
      }
   }

   const unsigned shm_limit =
      AGX_APPLE9_MAX_SHARED_BYTES - HK_APPLE9_NATIVE_GRID_ROOT - 16;
   const unsigned shm_levels_B = ALIGN_POT(K * HK_TESS_SHM_LEVELS_B, 16);
   const unsigned shm_compact_off_B = shm_levels_B;
   const unsigned shm_compact_B = ALIGN_POT(K * 16u, 16);
   const unsigned shm_vs_off_B = shm_compact_off_B + shm_compact_B;
   unsigned shm_tcs_stride_B =
      (!tier2 && pl->tcs_copy_B > 0) ? pl->tcs_copy_B : 0;
   if (vs_any_read) {
      unsigned vs16 = ALIGN_POT(vs_stride_B, 16);
      unsigned vs8 = ALIGN_POT(vs_stride_B, 8);
      unsigned base_tcs_B =
         shm_tcs_stride_B ? ALIGN_POT(K * shm_tcs_stride_B, 16) : 0;
      if (shm_vs_off_B + ALIGN_POT(K * max_input_pcp * vs16, 16) + base_tcs_B <=
          shm_limit)
         vs_stride_B = vs16;
      else if (shm_vs_off_B + ALIGN_POT(K * max_input_pcp * vs8, 16) +
                  base_tcs_B <= shm_limit)
         vs_stride_B = vs8;
   }
   const unsigned shm_vs_B =
      vs_any_read ? ALIGN_POT(K * max_input_pcp * vs_stride_B, 16) : 0;
   const unsigned shm_tcs_off_B = shm_vs_off_B + shm_vs_B;
   if (shm_tcs_off_B > shm_limit) {
      ralloc_free(tcs);
      if (reason)
         *reason = "fused tess OBJECT shared staging exceeds 32 KiB";
      return NULL;
   }
   /* For K=1, fall back to direct task-payload TCS writes if SHM staging
    * cannot fit alongside VS->TCS outputs. */
   bool tcs_to_shm = !tier2 && pl->tcs_copy_B > 0;
   if (tcs_to_shm) {
      unsigned tcs16 = ALIGN_POT(shm_tcs_stride_B, 16);
      unsigned tcs8 = ALIGN_POT(shm_tcs_stride_B, 8);
      if (shm_tcs_off_B + ALIGN_POT(K * tcs16, 16) <= shm_limit)
         shm_tcs_stride_B = tcs16;
      else if (shm_tcs_off_B + ALIGN_POT(K * tcs8, 16) <= shm_limit)
         shm_tcs_stride_B = tcs8;
      else if (K == 1 &&
               shm_tcs_off_B + ALIGN_POT(shm_tcs_stride_B, 16) > shm_limit) {
         tcs_to_shm = false;
         shm_tcs_stride_B = 0;
      }
   }
   const unsigned shm_tcs_B =
      (tcs_to_shm && shm_tcs_stride_B) ? ALIGN_POT(K * shm_tcs_stride_B, 16) : 0;
   const unsigned shared_bytes = shm_tcs_off_B + shm_tcs_B;
   if (shared_bytes > shm_limit) {
      ralloc_free(tcs);
      if (reason)
         *reason = "fused tess OBJECT shared staging exceeds 32 KiB";
      return NULL;
   }

   /* Prepare VS template (DCE'd to only live VS->TCS cull outputs). */
   struct tess_fused_vs_ctx vs_ctx;
   if (vs_any_read)
      prepare_fused_vs_template(vs, vs_read_mask, &vs_ctx);

   nir_shader *obj = tcs;
   nir_function_impl *impl = nir_shader_get_entrypoint(obj);

   /* Extract TCS segments split at top-level control barriers. */
   struct util_dynarray barriers = UTIL_DYNARRAY_INIT;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (is_control_barrier(instr))
            util_dynarray_append(&barriers, instr);
      }
   }
   unsigned num_bars = util_dynarray_num_elements(&barriers, nir_instr *);
   unsigned num_segs = num_bars + 1;
   nir_cf_list *tcs_segs = calloc(num_segs, sizeof(*tcs_segs));
   struct tcs_split_barrier *bar_info =
      num_bars ? calloc(num_bars, sizeof(*bar_info)) : NULL;
   if (!tcs_segs || (num_bars && !bar_info)) {
      free(tcs_segs);
      free(bar_info);
      util_dynarray_fini(&barriers);
      ralloc_free(obj);
      if (reason)
         *reason = "out of memory splitting multi-patch TCS segments";
      return NULL;
   }
   nir_cursor cur = nir_before_impl(impl);
   for (unsigned s = 0; s < num_bars; ++s) {
      nir_instr *bar = *util_dynarray_element(&barriers, nir_instr *, s);
      nir_intrinsic_instr *bi = nir_instr_as_intrinsic(bar);
      bar_info[s] = (struct tcs_split_barrier){
         .memory_scope = nir_intrinsic_memory_scope(bi),
         .memory_semantics = nir_intrinsic_memory_semantics(bi),
         .memory_modes = nir_intrinsic_memory_modes(bi),
      };
      nir_cf_extract(&tcs_segs[s], cur, nir_before_instr(bar));
      cur = nir_after_instr(bar);
   }
   nir_cf_extract(&tcs_segs[num_segs - 1], cur, nir_after_impl(impl));
   util_dynarray_foreach(&barriers, nir_instr *, bar)
      nir_instr_remove(*bar);
   util_dynarray_fini(&barriers);

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *tp = nir_load_tess_param_buffer_poly(&b);

   nir_def *index_buffer = hk_nir_fused_param_u64(
      &b, tp, offsetof(struct hk_apple9_fused_tess_params, index_buffer));
   nir_def *index_buffer_size = hk_nir_fused_param_u64(
      &b, tp, offsetof(struct hk_apple9_fused_tess_params, index_buffer_size));
   nir_def *index_size_B = hk_nir_fused_param_u32(
      &b, tp, offsetof(struct hk_apple9_fused_tess_params, index_size_B));
   nir_def *input_patch_size =
      static_input_patch_size
         ? nir_imm_int(&b, static_input_patch_size)
         : hk_nir_fused_param_u32(
              &b, tp, offsetof(struct hk_apple9_fused_tess_params, input_patch_size));
   nir_def *first_vertex = hk_nir_fused_param_u32(
      &b, tp, offsetof(struct hk_apple9_fused_tess_params, first_vertex));
   nir_def *base_instance = hk_nir_fused_param_u32(
      &b, tp, offsetof(struct hk_apple9_fused_tess_params, base_instance));
   nir_def *patches_per_instance = hk_nir_fused_param_u32(
      &b, tp, offsetof(struct hk_apple9_fused_tess_params, patches_per_instance));
   nir_def *first_patch = hk_nir_fused_param_u32(
      &b, tp, offsetof(struct hk_apple9_fused_tess_params, first_patch));
   nir_def *groups_x = hk_nir_fused_param_u32(
      &b, tp, offsetof(struct hk_apple9_fused_tess_params, groups_x));
   nir_def *first_instance_offset = hk_nir_fused_param_u32(
      &b, tp, offsetof(struct hk_apple9_fused_tess_params, first_instance_offset));
   nir_def *flip_winding = hk_nir_fused_param_u32(
      &b, tp, offsetof(struct hk_apple9_fused_tess_params, flip_winding));

   nir_def *wg_linear =
      nir_iadd(&b, nir_imul(&b, nir_channel(&b, wg, 1), groups_x),
               nir_channel(&b, wg, 0));
   nir_def *wg_patch_base = nir_imul_imm(&b, wg_linear, K);
   nir_def *in_bounds_patches = nir_umin(
      &b, nir_usub_sat(&b, patches_per_instance, wg_patch_base),
      nir_imm_int(&b, K));
   nir_def *wg_has_patches = nir_ine_imm(&b, in_bounds_patches, 0);
   nir_def *instance_id =
      nir_iadd(&b, nir_channel(&b, wg, 2), first_instance_offset);

   /* Zero-init shared tess_levels (K * 6 floats) and TCS staging in SHM (or
    * directly in task payload when K=1 exceeds SHM). */
   {
      nir_push_if(&b, wg_has_patches);
      emit_shm_zero_vec4(&b, impl, lane, 0, shm_levels_B);
      if (shm_tcs_B > 0) {
         emit_shm_zero_vec4(&b, impl, lane, shm_tcs_off_B, shm_tcs_B);
      } else if (!tier2 && pl->tcs_copy_B > 0) {
         const unsigned dst_off = pl->mp_meta_off + HK_TESS_PAYLOAD_HEADER_B;
         unsigned n_vec4 = pl->tcs_copy_B / 16u;
         unsigned rem_off = n_vec4 * 16u;
         unsigned rem_words = (pl->tcs_copy_B - rem_off) / 4u;
         if (n_vec4 > 0) {
            nir_def *zero4 = nir_imm_ivec4(&b, 0, 0, 0, 0);
            unsigned iters = DIV_ROUND_UP(n_vec4, 32u);
            for (unsigned it = 0; it < iters; ++it) {
               nir_def *q = it ? nir_iadd_imm(&b, lane, it * 32u) : lane;
               nir_push_if(&b, nir_ult_imm(&b, q, n_vec4));
               nir_store_task_payload(
                  &b, zero4,
                  nir_iadd_imm(&b, nir_ishl_imm(&b, q, 4), dst_off),
                  .align_mul = 4, .write_mask = 15);
               nir_pop_if(&b, NULL);
            }
         }
         if (rem_words > 0) {
            nir_push_if(&b, nir_ult_imm(&b, lane, rem_words));
            nir_store_task_payload(
               &b, nir_imm_int(&b, 0),
               nir_iadd_imm(&b, nir_ishl_imm(&b, lane, 2), dst_off + rem_off),
               .align_mul = 4, .write_mask = 1);
            nir_pop_if(&b, NULL);
         }
      }
      nir_pop_if(&b, NULL);
   }

   /* Phase 1: Parallel VS execution across in_bounds_patches * input_patch_size
    * vertices in waves of 32 lanes (only live VS->TCS outputs). */
   if (vs_any_read) {
      struct tess_fused_vs_dst vs_dst;
      create_fused_vs_dst_vars(obj, vs_read_mask, &vs_dst);

      nir_def *total_vs = nir_imul(&b, in_bounds_patches, input_patch_size);
      const bool single_wave_vs =
         K == 1 ||
         (static_input_patch_size > 0 && K * static_input_patch_size <= 32u);
      struct tess_wave_loop wl;
      tess_wave_loop_begin(&b, impl, lane, total_vs, !single_wave_vs, false,
                           "ft_mp_v", &wl);
      {
         nir_def *v = wl.idx;
         nir_def *p_local = NULL, *cp_local = NULL;
         if (K == 1) {
            p_local = nir_imm_int(&b, 0);
            cp_local = v;
         } else if (static_input_patch_size > 0) {
            nir_udiv_umod_small_const(&b, v, static_input_patch_size, &p_local,
                                      &cp_local);
         } else {
            p_local = nir_udiv(&b, v, input_patch_size);
            cp_local = nir_umod(&b, v, input_patch_size);
         }
         nir_def *p_id =
            nir_iadd(&b, first_patch, nir_iadd(&b, wg_patch_base, p_local));
         nir_def *vpos =
            nir_iadd(&b, nir_imul(&b, p_id, input_patch_size), cp_local);
         inline_fused_vs_eval(&b, &vs_ctx, &vs_dst, true, vpos, index_buffer,
                              index_buffer_size, index_size_B, first_vertex,
                              instance_id, base_instance);

         nir_def *cp_clamped =
            (static_input_patch_size > 0 &&
             static_input_patch_size <= max_input_pcp)
               ? cp_local
               : nir_umin(&b, cp_local, nir_imm_int(&b, max_input_pcp - 1));
         nir_def *vslot =
            nir_iadd(&b, nir_imul_imm(&b, p_local, max_input_pcp), cp_clamped);
         nir_def *vbase =
            nir_iadd_imm(&b, nir_imul_imm(&b, vslot, vs_stride_B), shm_vs_off_B);
         unsigned vs_align =
            MIN2(tess_pot_align(shm_vs_off_B), tess_pot_align(vs_stride_B));
         for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc) {
            if (!vs_dst.out[loc])
               continue;
            nir_def *val = nir_load_var(&b, vs_dst.out[loc]);
            nir_def *vals[4];
            unsigned offs[4];
            unsigned n = 0;
            u_foreach_bit(c, vs_read_mask[loc]) {
               vals[n] = nir_channel(&b, val, c);
               offs[n] = vs_shm_off[loc][c];
               n++;
            }
            emit_tess_mem_store(&b, vbase, vals, offs, n, true, vs_align);
         }
      }
      tess_wave_loop_end(&b, &wl);
   }

   /* Top-level barrier: VS outputs + SHM zero-init visible to TCS. */
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared | nir_var_mem_task_payload);

   /* Phase 2: Parallel TCS execution across all K patches. */
   nir_def *tcs_patch_local;
   nir_def *tcs_inv_id;
   nir_def *tcs_cond;
   if (single_inv_t2) {
      tcs_patch_local = lane;
      tcs_inv_id = nir_imm_int(&b, pt->single_inv_id);
      tcs_cond = nir_ult(&b, lane, in_bounds_patches);
   } else if (K == 1) {
      tcs_patch_local = nir_imm_int(&b, 0);
      tcs_inv_id = lane;
      tcs_cond = nir_iand(&b, wg_has_patches, nir_ult_imm(&b, lane, pl->out_v));
   } else if (pl->out_v == 1) {
      tcs_patch_local = lane;
      tcs_inv_id = nir_imm_int(&b, 0);
      tcs_cond = nir_ult(&b, lane, in_bounds_patches);
   } else {
      nir_udiv_umod_small_const(&b, lane, pl->out_v, &tcs_patch_local,
                                &tcs_inv_id);
      tcs_cond = nir_iand(&b, nir_ult_imm(&b, lane, K * pl->out_v),
                          nir_ult(&b, tcs_patch_local, in_bounds_patches));
   }
   nir_def *tcs_patch_id =
      nir_iadd(&b, first_patch, nir_iadd(&b, wg_patch_base, tcs_patch_local));

   for (unsigned s = 0; s < num_segs; ++s) {
      nir_if *tcs_if = nir_push_if(&b, tcs_cond);
      tcs_if->control = nir_selection_control_dont_flatten;
      b.cursor = nir_cf_reinsert(&tcs_segs[s], b.cursor);
      nir_pop_if(&b, tcs_if);
      if (s + 1 < num_segs)
         emit_tcs_split_barrier(&b, &bar_info[s]);
   }
   free(tcs_segs);
   free(bar_info);
   nir_block *start_block = nir_start_block(impl);
   nir_foreach_block(block, impl) {
      if (block == start_block)
         continue;
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_load_const ||
             instr->type == nir_instr_type_undef)
            nir_instr_move(nir_before_block(start_block), instr);
      }
   }
   nir_progress(true, impl, nir_metadata_none);
   nir_repair_ssa_impl(impl);

   struct tcs_lower_state tcs_state = {
      .pl = pl,
      .vs_read_mask = vs_read_mask,
      .vs_shm_off = vs_shm_off,
      .vs_stride_B = vs_stride_B,
      .vs_shm_off_B = shm_vs_off_B,
      .max_input_pcp = max_input_pcp,
      .tcs_to_shm = tcs_to_shm,
      .tcs_shm_off_B = shm_tcs_off_B,
      .tcs_shm_stride_B = shm_tcs_stride_B,
      .inv_id = tcs_inv_id,
      .patch_local = tcs_patch_local,
      .patch_id = tcs_patch_id,
      .instance_id = instance_id,
      .base_instance = base_instance,
      .input_patch_size = input_patch_size,
   };
   NIR_PASS(_, obj, nir_shader_intrinsics_pass, lower_tcs_intr,
            nir_metadata_none, &tcs_state);

   /* Barrier after TCS so all out_v lanes' writes to SHM_LEVELS and SHM_TCS
    * are visible to Phase 3 (skipped only in single-inv Tier 2 where lane p
    * reads its own SHM_LEVELS[p]). */
   b.cursor = nir_after_impl(impl);
   if (!single_inv_t2) {
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared | nir_var_mem_task_payload);
   }

   /* Phase 3: Parallel per-patch culling, clamping, seg-counts & classification
    * across lanes 0 .. K - 1, followed by subgroupBallot compaction into
    * [0..n_small-1] (packable small patches) + [n_small..surv-1] (large multi-WG). */
   nir_variable *is_small_var =
      nir_local_variable_create(impl, glsl_bool_type(), "ft_mp_is_small");
   nir_variable *is_large_var =
      nir_local_variable_create(impl, glsl_bool_type(), "ft_mp_is_large");
   nir_variable *f_out_var =
      nir_local_variable_create(impl, glsl_vec4_type(), "ft_mp_fout");
   nir_variable *f_in_var =
      nir_local_variable_create(impl, glsl_vec2_type(), "ft_mp_fin");
   nir_variable *raw_out_var =
      pl->has_raw_levels
         ? nir_local_variable_create(impl, glsl_vec4_type(), "ft_mp_rout")
         : NULL;
   nir_variable *raw_in_var =
      pl->has_raw_levels
         ? nir_local_variable_create(impl, glsl_vec2_type(), "ft_mp_rin")
         : NULL;
   nir_variable *pk_nout_var =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_pknout");
   nir_variable *pk_nin_var =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_pknin");
   nir_variable *w_or_vp_var =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_worvp");
   nir_variable *v_or_w_var =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_vorw");
   nir_variable *p_cnt_var =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_pcnt");
   nir_variable *v_stat_var =
      enable_pipeline_stats
         ? nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_vstat")
         : NULL;
   nir_variable *p_stat_var =
      enable_pipeline_stats
         ? nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_pstat")
         : NULL;
   nir_variable *launch_x =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_launch_x");

   nir_store_var(&b, is_small_var, nir_imm_false(&b), 1);
   nir_store_var(&b, is_large_var, nir_imm_false(&b), 1);
   nir_store_var(&b, launch_x, nir_imm_int(&b, 0), 1);
   if (enable_pipeline_stats) {
      nir_store_var(&b, v_stat_var, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, p_stat_var, nir_imm_int(&b, 0), 1);
   }

   nir_def *p3_patch_id =
      nir_iadd(&b, first_patch, nir_iadd(&b, wg_patch_base, lane));

   nir_if *p3_if = nir_push_if(&b, nir_ult(&b, lane, in_bounds_patches));
   p3_if->control = nir_selection_control_dont_flatten;
   {
      const unsigned n_edges = domain == TESS_PRIMITIVE_QUADS ? 4 : 3;
      nir_def *lbase = nir_imul_imm(&b, lane, HK_TESS_SHM_LEVELS_B);
      nir_def *ro01 = nir_load_shared(&b, 2, 32, lbase, .align_mul = 8);
      nir_def *ro23 =
         nir_load_shared(&b, 2, 32, nir_iadd_imm(&b, lbase, 8), .align_mul = 8);
      nir_def *ri01 =
         nir_load_shared(&b, 2, 32, nir_iadd_imm(&b, lbase, 16), .align_mul = 8);
      nir_def *raw_out[4] = {
         nir_channel(&b, ro01, 0), nir_channel(&b, ro01, 1),
         nir_channel(&b, ro23, 0), nir_channel(&b, ro23, 1),
      };
      nir_def *raw_in[2] = {
         nir_channel(&b, ri01, 0), nir_channel(&b, ri01, 1),
      };

      nir_def *alive = nir_imm_true(&b);
      for (unsigned e = 0; e < n_edges; ++e)
         alive = nir_iand(&b, alive, nir_flt(&b, nir_imm_float(&b, 0.0f), raw_out[e]));

      nir_if *alive_if = nir_push_if(&b, alive);
      alive_if->control = nir_selection_control_dont_flatten;
      {
         struct patch_tess_calc tc = {0};
         /* flip_winding is carried once in MP_HDR.packed_counts. */
         emit_patch_tess_calc(&b, domain, spacing, shape, raw_out, raw_in, &tc);
         nir_store_var(&b, is_small_var, tc.is_small, 1);
         nir_store_var(&b, is_large_var, nir_inot(&b, tc.is_small), 1);
         nir_store_var(
            &b, f_out_var,
            nir_vec4(&b, tc.f_out[0], tc.f_out[1], tc.f_out[2], tc.f_out[3]), 15);
         nir_store_var(&b, f_in_var, nir_vec2(&b, tc.f_in[0], tc.f_in[1]), 3);
         if (pl->has_raw_levels) {
            nir_store_var(
               &b, raw_out_var,
               nir_vec4(&b, raw_out[0], raw_out[1], raw_out[2], raw_out[3]), 15);
            nir_store_var(&b, raw_in_var, nir_vec2(&b, raw_in[0], raw_in[1]), 3);
         }
         nir_store_var(&b, pk_nout_var, tc.packed_n_out, 1);
         nir_store_var(&b, pk_nin_var, tc.packed_n_in_flags, 1);
         nir_def *vp_packed =
            nir_ior(&b, tc.v_patch, nir_ishl_imm(&b, tc.p_patch, 16));
         nir_store_var(&b, w_or_vp_var,
                       nir_bcsel(&b, tc.is_small, vp_packed, tc.w_prefix), 1);
         nir_store_var(&b, v_or_w_var,
                       nir_bcsel(&b, tc.is_small, tc.v_patch, tc.child_wgs), 1);
         nir_store_var(&b, p_cnt_var, tc.p_patch, 1);
         if (enable_pipeline_stats) {
            nir_store_var(
               &b, v_stat_var,
               nir_bcsel(&b, tc.is_small, tc.v_patch, nir_imm_int(&b, 0)), 1);
            nir_store_var(&b, p_stat_var, tc.p_patch, 1);
         }
      }
      nir_pop_if(&b, alive_if);
   }
   nir_pop_if(&b, p3_if);

   /* Uniform 32-lane order-preserving subgroupBallot compaction: preserves
    * strict Vulkan input patch order across mixed small and large patches. */
   nir_def *is_small = nir_load_var(&b, is_small_var);
   nir_def *is_large = nir_load_var(&b, is_large_var);
   nir_def *is_alive = nir_ior(&b, is_small, is_large);
   nir_def *surv_mask = nir_ballot(&b, 1, 32, is_alive);
   nir_def *surv = nir_bit_count(&b, surv_mask);

   /* Fast early exit on 100%-culled OBJECT WGs: ZERO 0xe0/0xe1 payload writes! */
   nir_if *any_surv = nir_push_if(&b, nir_ine_imm(&b, surv, 0));
   any_surv->control = nir_selection_control_dont_flatten;
   {
      if (enable_pipeline_stats) {
         emit_tess_pipeline_stats_wg(&b, tp, lane, nir_load_var(&b, v_stat_var),
                                     nir_load_var(&b, p_stat_var));
      }
      nir_push_if(&b, is_alive);
      {
         nir_def *lt_mask =
            nir_iadd_imm(&b, nir_ishl(&b, nir_imm_int(&b, 1), lane), -1);
         nir_def *dst_slot = nir_bit_count(&b, nir_iand(&b, surv_mask, lt_mask));

         /* Write compacted 40 B patch_meta[dst_slot] directly to 0xe0/0xe1. */
         nir_def *mbase = nir_iadd_imm(
            &b, nir_imul_imm(&b, dst_slot, pl->per_patch_B), pl->mp_meta_off);
         nir_def *f_in_val = nir_load_var(&b, f_in_var);
         nir_store_task_payload(&b, nir_load_var(&b, f_out_var), mbase,
                                .align_mul = 4, .write_mask = 15);
         nir_store_task_payload(
            &b,
            nir_vec4(&b, nir_channel(&b, f_in_val, 0),
                     nir_channel(&b, f_in_val, 1), p3_patch_id,
                     nir_load_var(&b, pk_nout_var)),
            nir_iadd_imm(&b, mbase, 16), .align_mul = 4, .write_mask = 15);
         nir_store_task_payload(
            &b,
            nir_vec2(&b, nir_load_var(&b, pk_nin_var),
                     nir_load_var(&b, w_or_vp_var)),
            nir_iadd_imm(&b, mbase, 32), .align_mul = 4, .write_mask = 3);
         if (pl->has_raw_levels) {
            nir_store_task_payload(&b, nir_load_var(&b, raw_out_var),
                                   nir_iadd_imm(&b, mbase, pl->raw_levels_off),
                                   .align_mul = 4, .write_mask = 15);
            nir_store_task_payload(
               &b, nir_load_var(&b, raw_in_var),
               nir_iadd_imm(&b, mbase, pl->raw_levels_off + 16), .align_mul = 4,
               .write_mask = 3);
         }

         /* Record compact metadata in SHM (16 B/slot, 16-byte aligned):
          * (v_small or large_wgs, p_small, orig_lane, is_small ? 1 : 0). */
         nir_def *cbase =
            nir_iadd_imm(&b, nir_ishl_imm(&b, dst_slot, 4), shm_compact_off_B);
         nir_def *sm_flag =
            nir_bcsel(&b, is_small, nir_imm_int(&b, 1), nir_imm_int(&b, 0));
         nir_store_shared(&b,
                          nir_vec4(&b, nir_load_var(&b, v_or_w_var),
                                   nir_load_var(&b, p_cnt_var), lane, sm_flag),
                          cbase, .align_mul = 16, .write_mask = 15);
      }
      nir_pop_if(&b, NULL);

      /* Barrier: SHM_COMPACT visible to all 32 lanes (Tier 1 copy + lane 0). */
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      /* Tier 0/1: parallel SHM_TCS -> 0xe0/0xe1 copy for surviving patches. */
      if (tcs_to_shm && pl->tcs_copy_B > 0) {
         unsigned src_align =
            MIN2(tess_pot_align(shm_tcs_off_B), tess_pot_align(shm_tcs_stride_B));
         nir_variable *s_var =
            nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_s");
         nir_store_var(&b, s_var, nir_imm_int(&b, 0), 1);
         nir_loop *cp_loop = nir_push_loop(&b);
         {
            nir_def *s = nir_load_var(&b, s_var);
            nir_push_if(&b, nir_uge(&b, s, surv));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);

            nir_def *orig_p = nir_load_shared(
               &b, 1, 32,
               nir_iadd_imm(&b, nir_ishl_imm(&b, s, 4), shm_compact_off_B + 8),
               .align_mul = 8);
            nir_def *src_base = nir_iadd_imm(
               &b, nir_imul_imm(&b, orig_p, shm_tcs_stride_B), shm_tcs_off_B);
            nir_def *dst_base = nir_iadd_imm(
               &b, nir_imul_imm(&b, s, pl->per_patch_B),
               pl->mp_meta_off + HK_TESS_PAYLOAD_HEADER_B);
            emit_shm_to_payload_copy(&b, impl, lane, src_base, dst_base,
                                     pl->tcs_copy_B, src_align);
            nir_store_var(&b, s_var, nir_iadd_imm(&b, s, 1), 1);
         }
         nir_pop_loop(&b, cp_loop);
      }

      /* Lane 0: order-preserving segment packing — consecutive small patches
       * pack into shared child MESH WGs, flushing any open small bin before
       * each large multi-WG patch so Vulkan primitive order is strictly exact. */
      nir_if *l0_if = nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      l0_if->control = nir_selection_control_dont_flatten;
      {
         nir_variable *n_segs_v =
            nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_nsegs");
         nir_variable *acc_v =
            nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_acc");
         nir_variable *d_lo_v =
            nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_dlo");
         nir_variable *e_lo_v =
            nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_elo");
         nir_variable *i_v =
            nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_si");
         nir_variable *bstart_v =
            nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_bs");
         nir_variable *bcnt_v =
            nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_bc");
         nir_variable *curv_v =
            nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_cv");
         nir_variable *curp_v =
            nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_cp");
         nir_store_var(&b, n_segs_v, nir_imm_int(&b, 0), 1);
         nir_store_var(&b, acc_v, nir_imm_int(&b, 0), 1);
         nir_store_var(&b, d_lo_v, nir_imm_int(&b, 0), 1);
         nir_store_var(&b, e_lo_v, nir_imm_int(&b, 0), 1);
         nir_store_var(&b, i_v, nir_imm_int(&b, 0), 1);
         nir_store_var(&b, bstart_v, nir_imm_int(&b, 0), 1);
         nir_store_var(&b, bcnt_v, nir_imm_int(&b, 0), 1);
         nir_store_var(&b, curv_v, nir_imm_int(&b, 0), 1);
         nir_store_var(&b, curp_v, nir_imm_int(&b, 0), 1);

         nir_loop *seg_loop = nir_push_loop(&b);
         {
            nir_def *i = nir_load_var(&b, i_v);
            nir_push_if(&b, nir_uge(&b, i, surv));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);

            nir_def *cbase =
               nir_iadd_imm(&b, nir_ishl_imm(&b, i, 4), shm_compact_off_B);
            nir_def *c = nir_load_shared(&b, 4, 32, cbase, .align_mul = 16);
            nir_def *vw = nir_channel(&b, c, 0);
            nir_def *pp = nir_channel(&b, c, 1);
            nir_def *is_sm = nir_ine_imm(&b, nir_channel(&b, c, 3), 0);

            nir_push_if(&b, is_sm);
            {
               nir_def *bcnt = nir_load_var(&b, bcnt_v);
               nir_def *curv = nir_load_var(&b, curv_v);
               nir_def *curp = nir_load_var(&b, curp_v);
               nir_def *overflow = nir_iand(
                  &b, nir_ine_imm(&b, bcnt, 0),
                  nir_ior(&b,
                          nir_ugt_imm(&b, nir_iadd(&b, curv, vw), shape->max_v),
                          nir_ugt_imm(&b, nir_iadd(&b, curp, pp), shape->max_p)));
               nir_push_if(&b, overflow);
               {
                  nir_def *new_acc = nir_iadd_imm(&b, nir_load_var(&b, acc_v), 1);
                  nir_store_var(&b, acc_v, new_acc, 1);
                  nir_def *desc = nir_ior(&b, nir_load_var(&b, bstart_v),
                                          nir_ishl_imm(&b, bcnt, 5));
                  emit_mp_seg_record(&b, pl, n_segs_v, d_lo_v, e_lo_v, desc,
                                     new_acc);
                  nir_store_var(&b, bstart_v, i, 1);
                  nir_store_var(&b, bcnt_v, nir_imm_int(&b, 1), 1);
                  nir_store_var(&b, curv_v, vw, 1);
                  nir_store_var(&b, curp_v, pp, 1);
               }
               nir_push_else(&b, NULL);
               {
                  nir_push_if(&b, nir_ieq_imm(&b, bcnt, 0));
                  nir_store_var(&b, bstart_v, i, 1);
                  nir_pop_if(&b, NULL);
                  nir_store_var(&b, bcnt_v, nir_iadd_imm(&b, bcnt, 1), 1);
                  nir_store_var(&b, curv_v, nir_iadd(&b, curv, vw), 1);
                  nir_store_var(&b, curp_v, nir_iadd(&b, curp, pp), 1);
               }
               nir_pop_if(&b, NULL);
            }
            nir_push_else(&b, NULL);
            {
               /* Large multi-WG patch: flush any open small bin first, then
                * emit a large segment (count == 0 in bits 5..9). */
               nir_def *bcnt = nir_load_var(&b, bcnt_v);
               nir_push_if(&b, nir_ine_imm(&b, bcnt, 0));
               {
                  nir_def *acc1 = nir_iadd_imm(&b, nir_load_var(&b, acc_v), 1);
                  nir_store_var(&b, acc_v, acc1, 1);
                  nir_def *bdesc = nir_ior(&b, nir_load_var(&b, bstart_v),
                                           nir_ishl_imm(&b, bcnt, 5));
                  emit_mp_seg_record(&b, pl, n_segs_v, d_lo_v, e_lo_v, bdesc,
                                     acc1);
                  nir_store_var(&b, bcnt_v, nir_imm_int(&b, 0), 1);
                  nir_store_var(&b, curv_v, nir_imm_int(&b, 0), 1);
                  nir_store_var(&b, curp_v, nir_imm_int(&b, 0), 1);
               }
               nir_pop_if(&b, NULL);
               nir_def *acc2 = nir_iadd(&b, nir_load_var(&b, acc_v), vw);
               nir_store_var(&b, acc_v, acc2, 1);
               emit_mp_seg_record(&b, pl, n_segs_v, d_lo_v, e_lo_v, i, acc2);
            }
            nir_pop_if(&b, NULL);
            nir_store_var(&b, i_v, nir_iadd_imm(&b, i, 1), 1);
         }
         nir_pop_loop(&b, seg_loop);

         /* Flush trailing open small bin if present. */
         nir_def *rem_bcnt = nir_load_var(&b, bcnt_v);
         nir_push_if(&b, nir_ine_imm(&b, rem_bcnt, 0));
         {
            nir_def *acc_f = nir_iadd_imm(&b, nir_load_var(&b, acc_v), 1);
            nir_store_var(&b, acc_v, acc_f, 1);
            nir_def *fdesc = nir_ior(&b, nir_load_var(&b, bstart_v),
                                     nir_ishl_imm(&b, rem_bcnt, 5));
            emit_mp_seg_record(&b, pl, n_segs_v, d_lo_v, e_lo_v, fdesc, acc_f);
         }
         nir_pop_if(&b, NULL);

         /* Flush trailing odd u16 segment entry if n_segs is odd. */
         nir_def *n_segs = nir_load_var(&b, n_segs_v);
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, n_segs, 1), 0));
         {
            nir_def *word_off = nir_ishl_imm(&b, nir_ushr_imm(&b, n_segs, 1), 2);
            nir_store_task_payload(
               &b, nir_load_var(&b, d_lo_v),
               nir_iadd_imm(&b, word_off, pl->mp_bin_desc_off), .align_mul = 4,
               .write_mask = 1);
            nir_store_task_payload(
               &b, nir_load_var(&b, e_lo_v),
               nir_iadd_imm(&b, word_off, pl->mp_large_end_off), .align_mul = 4,
               .write_mask = 1);
         }
         nir_pop_if(&b, NULL);

         /* Write 16 B MP_HDR at offset 0. */
         nir_def *gflags = nir_bcsel(
            &b, nir_ine_imm(&b, flip_winding, 0),
            nir_imm_int(&b, HK_TESS_FLAG_FLIP_WINDING), nir_imm_int(&b, 0));
         nir_def *packed_counts =
            nir_ior(&b, nir_ior(&b, n_segs, nir_ishl_imm(&b, surv, 8)),
                    nir_ishl_imm(&b, gflags, 24));
         nir_store_task_payload(
            &b,
            nir_vec4(&b, packed_counts, instance_id, nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0)),
            nir_imm_int(&b, 0), .align_mul = 4, .write_mask = 15);
         nir_store_var(&b, launch_x, nir_load_var(&b, acc_v), 1);
      }
      nir_pop_if(&b, l0_if);
   }
   nir_pop_if(&b, any_surv);

   /* Final workgroup barrier ensuring all 32 lanes' 0xe0/0xe1 payload stores
    * complete before lane 0 exports the child MESH grid. */
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared | nir_var_mem_task_payload);

   nir_def *gx = nir_load_var(&b, launch_x);
   nir_def *nz = nir_ine_imm(&b, gx, 0);
   nir_def *gy = nir_bcsel(&b, nz, nir_imm_int(&b, 1), nir_imm_int(&b, 0));
   nir_launch_mesh_workgroups(&b, nir_vec3(&b, gx, gy, gy));

   obj->constant_data = NULL;
   obj->constant_data_size = 0;

   NIR_PASS(_, obj, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out, NULL);
   obj->info.stage = MESA_SHADER_TASK;
   memset(&obj->info.tess, 0, sizeof(obj->info.tess));
   obj->info.workgroup_size[0] = 32;
   obj->info.workgroup_size[1] = obj->info.workgroup_size[2] = 1;
   obj->info.workgroup_size_variable = false;
   obj->info.shared_size = shared_bytes;
   obj->info.task_payload_size = pl->payload_B;
   obj->info.outputs_written = 0;
   obj->info.patch_outputs_written = 0;
   obj->info.inputs_read = 0;
   obj->info.patch_inputs_read = 0;

   nir_progress(true, impl, nir_metadata_none);
   nir_repair_ssa_impl(impl);
   NIR_PASS(_, obj, nir_lower_global_vars_to_local);
   NIR_PASS(_, obj, nir_lower_vars_to_ssa);
   tess_opt_fold_inlined(obj);
   tess_opt_vectorize_io(obj);
   NIR_PASS(_, obj, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out, NULL);
   nir_shader_gather_info(obj, impl);
   obj->info.shared_size = shared_bytes;
   obj->info.task_payload_size = pl->payload_B;
   nir_validate_shader(obj, "multi-patch fused OBJECT(VS+TCS) lowering");
   return obj;
}

/* =========================================================================
 * Part 2: Synthesize Shared-Vertex MESH(TES) NIR Shader
 * ========================================================================= */

static void
emit_triangle_prim(nir_builder *b, nir_def *prim_idx, nir_def *i0, nir_def *i1,
                   nir_def *i2, nir_def *flip_winding)
{
   nir_def *a = i0;
   nir_def *c1 = nir_bcsel(b, flip_winding, i2, i1);
   nir_def *c2 = nir_bcsel(b, flip_winding, i1, i2);
   nir_store_per_primitive_output(
      b, nir_vec3(b, a, c1, c2), prim_idx, nir_imm_int(b, 0), .write_mask = 7,
      .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                       .num_slots = 1});
}

struct tes_lower_state {
   const struct tess_payload_layout *pl;
   unsigned clip_size;
   unsigned cull_size;
   nir_def *lane;
   nir_def *uv;
   nir_def *patch_id;
   /* Byte base of owning patch record in task payload (always set by unified builder). */
   nir_def *patch_meta_base;
   /* Multi-patch Tier 2: load per-vertex CPs from MESH SHM instead of task payload. */
   bool tier2_shm;
   nir_def *local_patch_idx;
};

static bool
lower_tes_intr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct tes_lower_state *s = data;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_tess_coord_xy:
      nir_def_replace(&intr->def, s->uv);
      return true;
   case nir_intrinsic_load_primitive_id:
      nir_def_replace(&intr->def, s->patch_id);
      return true;
   case nir_intrinsic_load_patch_vertices_in:
      nir_def_replace(&intr->def, nir_imm_int(b, s->pl->out_v));
      return true;
   case nir_intrinsic_load_tess_level_outer:
   case nir_intrinsic_load_tess_level_inner: {
      assert(s->patch_meta_base);
      unsigned rel = s->pl->raw_levels_off +
                     (intr->intrinsic == nir_intrinsic_load_tess_level_inner ? 16 : 0);
      nir_def *off = nir_iadd_imm(b, s->patch_meta_base, rel);
      nir_def *v = nir_load_task_payload(
         b, intr->def.num_components, 32, off, .align_mul = 4);
      nir_def_replace(&intr->def, v);
      return true;
   }
   case nir_intrinsic_load_input: {
      assert(s->patch_meta_base);
      unsigned loc = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[0]);
      unsigned comp = nir_intrinsic_component(intr);
      unsigned num = intr->def.num_components;
      if (loc == VARYING_SLOT_TESS_LEVEL_OUTER ||
          loc == VARYING_SLOT_TESS_LEVEL_INNER) {
         unsigned rel = s->pl->raw_levels_off +
                        (loc == VARYING_SLOT_TESS_LEVEL_INNER ? 16 : 0) +
                        comp * 4;
         nir_def *off = nir_iadd_imm(b, s->patch_meta_base, rel);
         nir_def *v = nir_load_task_payload(b, num, 32, off, .align_mul = 4);
         nir_def_replace(&intr->def, v);
         return true;
      }
      unsigned p = loc - VARYING_SLOT_PATCH0;
      unsigned offs[4];
      for (unsigned i = 0; i < num; ++i)
         offs[i] = s->pl->pc_off[p][comp + i];
      nir_def_replace(
         &intr->def,
         emit_tess_mem_load(b, s->patch_meta_base, offs, num, false, 4));
      return true;
   }
   case nir_intrinsic_load_per_vertex_input: {
      unsigned loc = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[1]);
      unsigned comp = nir_intrinsic_component(intr);
      unsigned num = intr->def.num_components;
      nir_def *vidx =
         nir_umin(b, intr->src[0].ssa, nir_imm_int(b, s->pl->out_v - 1));
      unsigned offs[4];
      for (unsigned i = 0; i < num; ++i)
         offs[i] = s->pl->pv_off[loc][comp + i];
      if (s->tier2_shm) {
         nir_def *cp_slot =
            s->pl->out_v == 1
               ? s->local_patch_idx
               : nir_iadd(b, nir_imul_imm(b, s->local_patch_idx, s->pl->out_v),
                          vidx);
         nir_def *vbase = nir_imul_imm(b, cp_slot, s->pl->pv_stride_B);
         nir_def_replace(&intr->def,
                         emit_tess_mem_load(b, vbase, offs, num, true,
                                            tess_pot_align(s->pl->pv_stride_B)));
         return true;
      }
      assert(s->patch_meta_base);
      nir_def *pbase =
         nir_iadd_imm(b, s->patch_meta_base, HK_TESS_PAYLOAD_HEADER_B);
      nir_def *vbase = nir_iadd(b, pbase, nir_imul_imm(b, vidx, s->pl->pv_stride_B));
      nir_def_replace(&intr->def,
                      emit_tess_mem_load(b, vbase, offs, num, false, 4));
      return true;
   }
   case nir_intrinsic_store_output: {
      unsigned loc = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[1]);
      unsigned comp = nir_intrinsic_component(intr);
      unsigned wmask = nir_intrinsic_write_mask(intr);
      if (loc == VARYING_SLOT_PSIZ) {
         nir_instr_remove(&intr->instr);
         return true;
      }
      if (loc == VARYING_SLOT_CULL_DIST0 || loc == VARYING_SLOT_CULL_DIST1) {
         u_foreach_bit(i, wmask) {
            unsigned idx = s->clip_size +
                           4 * (loc - VARYING_SLOT_CULL_DIST0) + comp + i;
            unsigned tloc = VARYING_SLOT_CLIP_DIST0 + idx / 4;
            unsigned tcomp = idx % 4;
            nir_store_per_vertex_output(
               b, nir_channel(b, intr->src[0].ssa, i), s->lane,
               nir_imm_int(b, 0), .component = tcomp, .write_mask = 1,
               .src_type = nir_type_float32,
               .io_semantics = {.location = tloc, .num_slots = 1});
         }
         nir_instr_remove(&intr->instr);
         return true;
      }
      nir_store_per_vertex_output(
         b, intr->src[0].ssa, s->lane, nir_imm_int(b, 0), .component = comp,
         .write_mask = wmask, .src_type = nir_intrinsic_src_type(intr),
         .io_semantics = {.location = loc, .num_slots = 1});
      nir_instr_remove(&intr->instr);
      return true;
   }
   default:
      return false;
   }
}

/* =========================================================================
 * Shared Multi-WG High-Tessellation Chunkers (Used by K=1 and K>=2 MESH)
 * ========================================================================= */

struct quad_mwg_state {
   nir_def *v_live;
   nir_def *p_live;
   /* Compact packed state passed to unified Quad prim & UV evaluators:
    *   s0: bit 31 = is_outer, bits 0..30 = t0 (outer) or q0 (interior)
    *   s1: outer: o_st | (i_st << 8) | (no << 16); interior: g_first | (len << 16)
    *   s2: outer: 0; interior: gap */
   nir_def *s0;
   nir_def *s1;
   nir_def *s2;
};

/* Multi-WG Quad chunk setup: computes uniform chunk parameters for either
 * the continuous 4-edge outer border ring (local_wg < w_outer) or the
 * row-major interior grid (local_wg >= w_outer), converging into one shared
 * primitive emitter and one shared UV evaluator with packed Branch 1. */
static void
emit_quad_multi_wg_setup(nir_builder *b, const struct tess_meshlet_shape *shape,
                         nir_def *lane, nir_def *local_wg, nir_def *pk_nout,
                         nir_def *n_in_u, nir_def *n_in_v, nir_def *w_prefix,
                         struct quad_mwg_state *out)
{
   const unsigned q_chunk = tess_quad_int_chunk_cells(shape);
   nir_def *n0 = nir_iand_imm(b, pk_nout, 0xff);
   nir_def *n1 = nir_iand_imm(b, nir_ushr_imm(b, pk_nout, 8), 0xff);
   nir_def *n2 = nir_iand_imm(b, nir_ushr_imm(b, pk_nout, 16), 0xff);
   nir_def *n3 = nir_iand_imm(b, nir_ushr_imm(b, pk_nout, 24), 0xff);
   nir_def *qu = nir_usub_sat(b, n_in_u, nir_imm_int(b, 2));
   nir_def *qv = nir_usub_sat(b, n_in_v, nir_imm_int(b, 2));

   nir_def *vl_o = NULL, *pl_o = NULL, *s0_o = NULL, *s1_o = NULL;
   nir_def *vl_i = NULL, *pl_i = NULL, *s0_i = NULL, *s1_i = NULL, *s2_i = NULL;
   nir_def *zero = nir_imm_int(b, 0);

   nir_push_if(b, nir_ult(b, local_wg, w_prefix));
   {
      nir_def *outer_sum = nir_iadd(b, nir_iadd(b, n0, n1), nir_iadd(b, n2, n3));
      nir_def *inner_perim = nir_ishl_imm(b, nir_iadd(b, qu, qv), 1);
      nir_def *inner_rs = nir_umax(b, inner_perim, nir_imm_int(b, 1));
      nir_def *t_total = nir_iadd(b, outer_sum, inner_perim);
      nir_def *t0 = nir_imul_imm(b, local_wg, shape->p_strip);
      nir_def *t1 = nir_umin(b, nir_iadd_imm(b, t0, shape->p_strip), t_total);
      nir_def *cnt = nir_usub_sat(b, t1, t0);

      /* Compute uniform chunk endpoints t0 (lane 0) and t1 (lane 1) in one
       * shared libagx_tess_quad_outer_pos call and broadcast via read_invocation. */
      nir_def *t_q = nir_bcsel(b, nir_ieq_imm(b, lane, 1), t1, t0);
      nir_def *oi_q = libagx_tess_quad_outer_pos(b, t_q, pk_nout, qu, qv);
      nir_def *o_q = nir_channel(b, oi_q, 0);
      nir_def *i_q = nir_channel(b, oi_q, 1);
      nir_def *o0 = nir_read_invocation(b, o_q, nir_imm_int(b, 0));
      nir_def *i0 = nir_read_invocation(b, i_q, nir_imm_int(b, 0));
      nir_def *o1 = nir_read_invocation(b, o_q, nir_imm_int(b, 1));
      nir_def *i1 = nir_read_invocation(b, i_q, nir_imm_int(b, 1));

      nir_def *no = nir_umin(b, nir_iadd_imm(b, nir_isub(b, o1, o0), 1), outer_sum);
      nir_def *o_st = nir_bcsel(
         b, nir_ior(b, nir_ieq(b, no, outer_sum), nir_uge(b, o0, outer_sum)),
         nir_imm_int(b, 0), o0);
      nir_def *ni_v = nir_umin(b, nir_iadd_imm(b, nir_isub(b, i1, i0), 1), inner_rs);
      nir_def *i_st = nir_bcsel(
         b, nir_ior(b, nir_ieq(b, ni_v, inner_rs), nir_uge(b, i0, inner_rs)),
         nir_imm_int(b, 0), i0);
      vl_o = nir_bcsel(b, nir_ieq_imm(b, cnt, 0), nir_imm_int(b, 0),
                       nir_iadd(b, no, ni_v));
      pl_o = cnt;
      s0_o = nir_ior_imm(b, t0, 1u << 31);
      s1_o = nir_ior(b, nir_ior(b, o_st, nir_ishl_imm(b, i_st, 8)),
                     nir_ishl_imm(b, no, 16));
   }
   nir_push_else(b, NULL);
   {
      nir_def *int_id = nir_isub(b, local_wg, w_prefix);
      nir_def *tot_q = nir_imul(b, qu, qv);
      nir_def *q0 = nir_imul_imm(b, int_id, q_chunk);
      nir_def *q1 = nir_umin(b, nir_iadd_imm(b, q0, q_chunk), tot_q);
      nir_def *q_cnt = nir_usub_sat(b, q1, q0);
      nir_def *q1_last = nir_usub_sat(b, q1, nir_imm_int(b, 1));
      nir_def *qu_safe = nir_umax(b, qu, nir_imm_int(b, 1));
      nir_def *iw = nir_iadd_imm(b, qu, 1);

      nir_def *q_q = nir_bcsel(b, nir_ieq_imm(b, lane, 1), q1_last, q0);
      nir_def *y_q = NULL, *x_q = NULL;
      nir_udiv_umod_dyn(b, q_q, qu_safe, &y_q, &x_q);
      nir_def *g_q = nir_iadd(b, nir_imul(b, y_q, iw), x_q);
      nir_def *g_first = nir_read_invocation(b, g_q, nir_imm_int(b, 0));
      nir_def *g_top_end =
         nir_iadd_imm(b, nir_read_invocation(b, g_q, nir_imm_int(b, 1)), 1);
      nir_def *len = nir_iadd_imm(b, nir_usub_sat(b, g_top_end, g_first), 1);
      nir_def *gap = nir_usub_sat(b, iw, len);
      vl_i = nir_bcsel(b, nir_ieq_imm(b, q_cnt, 0), nir_imm_int(b, 0),
                       nir_iadd(b, len, nir_umin(b, len, iw)));
      pl_i = nir_ishl_imm(b, q_cnt, 1);
      s0_i = q0;
      s1_i = nir_ior(b, g_first, nir_ishl_imm(b, len, 16));
      s2_i = gap;
   }
   nir_pop_if(b, NULL);

   out->v_live = nir_if_phi(b, vl_o, vl_i);
   out->p_live = nir_if_phi(b, pl_o, pl_i);
   out->s0 = nir_if_phi(b, s0_o, s0_i);
   out->s1 = nir_if_phi(b, s1_o, s1_i);
   out->s2 = nir_if_phi(b, zero, s2_i);
}

struct tri_mwg_state {
   nir_def *p0;
   nir_def *p_live;
   nir_def *v_live;
   nir_def *rst_pk;
   nir_def *vb_pk;
};

/* Multi-WG Triangle chunk setup: packs up to p_chunk consecutive triangles in
 * exact tessellator.h order across edges, concentric rings, and the odd center
 * triangle. Computes uniform endpoints (p0, p1_last) in one call via lane 0/1
 * read_invocation so stitcher and ring-locator code is emitted only once. */
static void
emit_tri_multi_wg_setup(nir_builder *b, const struct tess_meshlet_shape *shape,
                        nir_def *lane, nir_def *local_wg, nir_def *pk_nout,
                        nir_def *ni, struct tri_mwg_state *out)
{
   const unsigned p_chunk = tess_tri_chunk_prims(shape);
   nir_def *n0 = nir_iand_imm(b, pk_nout, 0xff);
   nir_def *n1 = nir_iand_imm(b, nir_ushr_imm(b, pk_nout, 8), 0xff);
   nir_def *n2 = nir_iand_imm(b, nir_ushr_imm(b, pk_nout, 16), 0xff);
   nir_def *outer_sum = nir_iadd(b, nir_iadd(b, n0, n1), n2);
   nir_def *nim2 = nir_usub_sat(b, ni, nir_imm_int(b, 2));
   nir_def *t0_ring = nir_iadd(b, outer_sum, nir_imul_imm(b, nim2, 3));
   nir_def *p_int =
      nir_ushr_imm(b, nir_imul_imm(b, nir_imul(b, nim2, nim2), 3), 1);
   nir_def *p_total = nir_iadd(b, t0_ring, p_int);

   nir_def *p0 = nir_imul_imm(b, local_wg, p_chunk);
   nir_def *p1 = nir_umin(b, nir_iadd_imm(b, p0, p_chunk), p_total);
   nir_def *p_live = nir_usub_sat(b, p1, p0);
   nir_def *p1_last = nir_usub_sat(b, p1, nir_imm_int(b, 1));

   nir_def *is_l1 = nir_ieq_imm(b, lane, 1);
   nir_def *p_q = nir_bcsel(b, is_l1, p1_last, p0);
   nir_def *roi_q = libagx_tess_tri_mwg_query(b, p_q, is_l1, pk_nout, ni);
   nir_def *r_q = nir_channel(b, roi_q, 0);
   nir_def *o_q = nir_channel(b, roi_q, 1);
   nir_def *i_q = nir_channel(b, roi_q, 2);

   nir_def *r0 = nir_read_invocation(b, r_q, nir_imm_int(b, 0));
   nir_def *r1 = nir_read_invocation(b, r_q, nir_imm_int(b, 1));
   nir_def *o_start = nir_read_invocation(b, o_q, nir_imm_int(b, 0));
   nir_def *i_start = nir_read_invocation(b, i_q, nir_imm_int(b, 0));
   nir_def *o_end = nir_read_invocation(b, o_q, nir_imm_int(b, 1));
   nir_def *i_end = nir_read_invocation(b, i_q, nir_imm_int(b, 1));

   nir_def *fin = libagx_tess_tri_mwg_finish(
      b, p_live, pk_nout, ni, nir_vec4(b, r0, r1, o_start, o_end),
      nir_vec2(b, i_start, i_end));
   out->p0 = p0;
   out->p_live = p_live;
   out->v_live = nir_channel(b, fin, 0);
   out->rst_pk = nir_channel(b, fin, 1);
   out->vb_pk = nir_channel(b, fin, 2);
}

/* Large multi-WG patches duplicate boundary vertices across child MESH WGs, so
 * TES runs v_live times per child WG (exceeding unique domain points). Clipping
 * stats and small-patch TES stats stay hoisted in parent OBJECT; large child
 * MESH WGs emit only this single masked TES invocation atomic on lane 0. */
static void
emit_mesh_tes_invocations_stat(nir_builder *b, nir_def *v_live)
{
   nir_def *tp = nir_load_tess_param_buffer_poly(b);
   nir_def *mask = hk_nir_fused_param_u32(
      b, tp, offsetof(struct hk_apple9_fused_tess_params, stat_mask));
   nir_if *if_tes = nir_push_if(
      b, nir_iand(b, nir_test_mask(b, mask, 1u), nir_ine_imm(b, v_live, 0)));
   if_tes->control = nir_selection_control_dont_flatten;
   {
      nir_def *a_tes = hk_nir_fused_param_u64(
         b, tp, offsetof(struct hk_apple9_fused_tess_params, stat_tes_invocations));
      nir_global_atomic(b, 32, a_tes, v_live, .atomic_op = nir_atomic_op_iadd);
   }
   nir_pop_if(b, if_tes);
}

/* Multi-Patch MESH(TES) builder (K = 2..16):
 *  - Branch 1 (wg_id < n_packed_bins): decodes bin_desc[wg_id] -> (start, count)
 *    small patches packed into this child MESH WG, computes exact per-patch
 *    (v_off, p_off, uv) and emits primitives across all count patches in parallel.
 *  - Branch 2 (wg_id >= n_packed_bins): scans large_wg_end[] to find the owning
 *    large patch and local_wg_id, then runs the exact existing multi-WG strip /
 *    tile / ring / center topology generator.
 *  - Tier 2 ONLY: cooperatively evaluates VS once per unique surviving CP into
 *    MESH threadgroup SHM (total_cps = bin_count * out_v) before the TES body.
 *  - Converges into ONE shared copy of the user TES body across lane < v_live. */
static nir_shader *
build_mesh_shader_mp(nir_shader *tes, nir_shader *vs_tes,
                     enum tess_primitive_mode domain,
                     enum gl_tess_spacing spacing,
                     const struct tess_payload_layout *pl,
                     const struct tess_meshlet_shape *shape,
                     const struct tcs_passthrough_info *pt,
                     unsigned clip_size, unsigned cull_size,
                     unsigned static_input_patch_size,
                     bool export_primitive_id, bool enable_pipeline_stats)
{
   const bool tier2 = pl->mp_tier == 2;
   const bool tier2_has_vs = tier2 && pl->pv_stride_B > 0 && vs_tes && pt;
   const unsigned min_v = domain == TESS_PRIMITIVE_QUADS ? 4u : 3u;
   const unsigned max_packed = MIN2(pl->mp_k, shape->max_v / min_v);
   const unsigned max_cps = max_packed * pl->out_v;
   const unsigned mesh_vs_shm_B =
      tier2_has_vs ? ALIGN_POT(max_cps * pl->pv_stride_B, 16) : 0u;

   /* Prepare Tier 2 VS clone for cooperative SHM evaluation in MESH. */
   struct tess_fused_vs_ctx vs_ctx;
   bool vs_tes_any_read =
      tier2_has_vs &&
      prepare_fused_vs_template(vs_tes, pt->vs_tes_read_mask, &vs_ctx);

   NIR_PASS(_, tes, nir_lower_returns);
   NIR_PASS(_, tes, nir_lower_tess_coord_z, domain == TESS_PRIMITIVE_TRIANGLES);

   nir_function_impl *impl = nir_shader_get_entrypoint(tes);
   nir_cf_list tes_body;
   nir_cf_extract(&tes_body, nir_before_impl(impl), nir_after_impl(impl));

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *wg_id = nir_channel(&b, nir_load_workgroup_id(&b), 0);

   /* Load 16 B MP_HDR from 0xe0/0xe1 task payload. */
   nir_def *hdr =
      nir_load_task_payload(&b, 2, 32, nir_imm_int(&b, 0), .align_mul = 4);
   nir_def *packed_counts = nir_channel(&b, hdr, 0);
   nir_def *instance_id = nir_channel(&b, hdr, 1);
   nir_def *n_segs = nir_iand_imm(&b, packed_counts, 0xff);
   nir_def *flip_winding = nir_ine_imm(
      &b, nir_iand_imm(&b, nir_ushr_imm(&b, packed_counts, 24),
                       HK_TESS_FLAG_FLIP_WINDING),
      0);

   nir_variable *v_live_var =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_vl");
   nir_variable *p_live_var =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_pl");
   nir_variable *uv_var =
      nir_local_variable_create(impl, glsl_vec2_type(), "ft_mp_uv");
   nir_variable *v_pslot_var =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_vps");
   nir_variable *v_pid_var =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_vpid");
   nir_variable *v_lp_var =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_vlp");
   nir_variable *bin_start_var =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_bstart");
   nir_variable *bin_count_var =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_bcnt");

   nir_store_var(&b, v_live_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, p_live_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, uv_var, nir_imm_vec2(&b, 0.0f, 0.0f), 3);
   nir_store_var(&b, v_pslot_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, v_pid_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, v_lp_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, bin_start_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, bin_count_var, nir_imm_int(&b, 0), 1);

   const unsigned prim_iters = DIV_ROUND_UP(shape->max_p, 32u);
   assert(prim_iters <= 2u);

   /* Unified order-preserving segment lookup (<= K <= 16 iterations): find the
    * unique segment s with prev_end <= wg_id < seg_wg_end[s]. */
   nir_variable *seg_i_v =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_segi");
   nir_variable *seg_prev_v =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_segp");
   nir_variable *seg_found_v =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_segf");
   nir_store_var(&b, seg_i_v, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, seg_prev_v, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, seg_found_v, nir_imm_int(&b, 0), 1);

   nir_loop *seg_scan = nir_push_loop(&b);
   {
      nir_def *si = nir_load_var(&b, seg_i_v);
      nir_push_if(&b, nir_uge(&b, si, n_segs));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *le_off = nir_iadd_imm(
         &b, nir_ishl_imm(&b, nir_ushr_imm(&b, si, 1), 2),
         pl->mp_large_end_off);
      nir_def *le_word =
         nir_load_task_payload(&b, 1, 32, le_off, .align_mul = 4);
      nir_def *end_s = nir_iand_imm(
         &b, nir_ushr(&b, le_word, nir_ishl_imm(&b, nir_iand_imm(&b, si, 1), 4)),
         0xffff);
      nir_push_if(&b, nir_ult(&b, wg_id, end_s));
      {
         nir_store_var(&b, seg_found_v, si, 1);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, seg_prev_v, end_s, 1);
      nir_store_var(&b, seg_i_v, nir_iadd_imm(&b, si, 1), 1);
   }
   nir_pop_loop(&b, seg_scan);

   nir_def *seg_idx = nir_load_var(&b, seg_found_v);
   nir_def *bd_off = nir_iadd_imm(
      &b, nir_ishl_imm(&b, nir_ushr_imm(&b, seg_idx, 1), 2),
      pl->mp_bin_desc_off);
   nir_def *bd_word = nir_load_task_payload(&b, 1, 32, bd_off, .align_mul = 4);
   nir_def *bd = nir_iand_imm(
      &b, nir_ushr(&b, bd_word, nir_ishl_imm(&b, nir_iand_imm(&b, seg_idx, 1), 4)),
      0xffff);
   nir_def *seg_start = nir_iand_imm(&b, bd, 0x1f);
   nir_def *seg_cnt = nir_iand_imm(&b, nir_ushr_imm(&b, bd, 5), 0x1f);

   nir_def *is_packed = nir_ine_imm(&b, seg_cnt, 0);

   nir_variable *my_vl_v =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_myvl");
   /* Pack (ps | (lp << 8) | (voff << 16)) into 1 u32 per prim iter (2 regs
    * instead of 6) to keep MESH register pressure low across the prim loop. */
   nir_variable *my_p_pk[2] = {NULL, NULL};
   nir_store_var(&b, my_vl_v, nir_imm_int(&b, 0), 1);
   for (unsigned it = 0; it < prim_iters; ++it) {
      my_p_pk[it] =
         nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_ppk");
      nir_store_var(&b, my_p_pk[it], seg_start, 1);
   }

   /* Compact multi-WG state carried from Branch 2 into the unified single-site
    * primitive loop & UV evaluator (5 u32 scalars total for both domains). */
   nir_variable *mwg_s0_v =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_s0");
   nir_variable *mwg_s1_v =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_s1");
   nir_variable *mwg_s2_v =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_s2");
   nir_variable *mwg_pknout_v =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_pkno");
   nir_variable *mwg_pknin_v =
      nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_pkni");
   nir_store_var(&b, mwg_s0_v, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, mwg_s1_v, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, mwg_s2_v, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, mwg_pknout_v, nir_imm_int(&b, 0x01010101u), 1);
   nir_store_var(&b, mwg_pknin_v, nir_imm_int(&b, 1), 1);

   /* ---- Branch 1 (seg_cnt != 0): Packed Consecutive Small Patches ---- */
   nir_if *br_packed = nir_push_if(&b, is_packed);
   br_packed->control = nir_selection_control_dont_flatten;
   {
      nir_def *b_start = seg_start;
      nir_def *b_cnt = seg_cnt;
      nir_store_var(&b, bin_start_var, b_start, 1);
      nir_store_var(&b, bin_count_var, b_cnt, 1);

      nir_variable *v_acc_v =
         nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_vacc");
      nir_variable *p_acc_v =
         nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_pacc");
      nir_variable *j_v =
         nir_local_variable_create(impl, glsl_uint_type(), "ft_mp_j");

      nir_store_var(&b, v_acc_v, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, p_acc_v, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, j_v, nir_imm_int(&b, 0), 1);

      /* Prefix-sum (v_patch, p_patch) across the bin's packed patches (<= 10 iters). */
      nir_loop *ps_loop = nir_push_loop(&b);
      {
         nir_def *j = nir_load_var(&b, j_v);
         nir_push_if(&b, nir_uge(&b, j, b_cnt));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *pslot = nir_iadd(&b, b_start, j);
         nir_def *vp_off = nir_iadd_imm(
            &b, nir_imul_imm(&b, pslot, pl->per_patch_B), pl->mp_meta_off + 36);
         nir_def *vp_word =
            nir_load_task_payload(&b, 1, 32, vp_off, .align_mul = 4);
         nir_def *vp = nir_iand_imm(&b, vp_word, 0xffff);
         nir_def *pp = nir_ushr_imm(&b, vp_word, 16);

         nir_def *vacc = nir_load_var(&b, v_acc_v);
         nir_def *pacc = nir_load_var(&b, p_acc_v);
         nir_def *vnext = nir_iadd(&b, vacc, vp);
         nir_def *pnext = nir_iadd(&b, pacc, pp);

         nir_def *v_hit =
            nir_iand(&b, nir_uge(&b, lane, vacc), nir_ult(&b, lane, vnext));
         nir_push_if(&b, v_hit);
         {
            nir_store_var(&b, v_lp_var, j, 1);
            nir_store_var(&b, v_pslot_var, pslot, 1);
            nir_store_var(&b, my_vl_v, nir_isub(&b, lane, vacc), 1);
         }
         nir_pop_if(&b, NULL);

         for (unsigned it = 0; it < prim_iters; ++it) {
            nir_def *p_it = it ? nir_iadd_imm(&b, lane, it * 32u) : lane;
            nir_def *p_hit =
               nir_iand(&b, nir_uge(&b, p_it, pacc), nir_ult(&b, p_it, pnext));
            nir_push_if(&b, p_hit);
            {
               nir_def *lp = nir_isub(&b, p_it, pacc);
               nir_def *pk = nir_ior(&b, nir_ior(&b, pslot, nir_ishl_imm(&b, lp, 8)),
                                     nir_ishl_imm(&b, vacc, 16));
               nir_store_var(&b, my_p_pk[it], pk, 1);
            }
            nir_pop_if(&b, NULL);
         }

         nir_store_var(&b, v_acc_v, vnext, 1);
         nir_store_var(&b, p_acc_v, pnext, 1);
         nir_store_var(&b, j_v, nir_iadd_imm(&b, j, 1), 1);
      }
      nir_pop_loop(&b, ps_loop);

      nir_store_var(&b, v_live_var, nir_load_var(&b, v_acc_v), 1);
      nir_store_var(&b, p_live_var, nir_load_var(&b, p_acc_v), 1);
   }
   /* ---- Branch 2 (seg_cnt == 0): Multi-WG Large Patch ---- */
   nir_push_else(&b, br_packed);
   {
      nir_def *pslot = seg_start;
      nir_def *local_wg = nir_isub(&b, wg_id, nir_load_var(&b, seg_prev_v));
      nir_store_var(&b, v_pslot_var, pslot, 1);
      nir_store_var(&b, v_lp_var, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, bin_start_var, pslot, 1);
      nir_store_var(&b, bin_count_var, nir_imm_int(&b, 1), 1);

      nir_def *mbase = nir_iadd_imm(
         &b, nir_imul_imm(&b, pslot, pl->per_patch_B), pl->mp_meta_off);
      if (domain == TESS_PRIMITIVE_QUADS) {
         nir_def *pk_tri = nir_load_task_payload(
            &b, 3, 32, nir_iadd_imm(&b, mbase, 28), .align_mul = 4);
         nir_def *pk_nout = nir_channel(&b, pk_tri, 0);
         nir_def *pk_nin = nir_channel(&b, pk_tri, 1);
         nir_def *w_prefix = nir_channel(&b, pk_tri, 2);
         nir_def *n_in_u = nir_iand_imm(&b, pk_nin, 0xff);
         nir_def *n_in_v = nir_iand_imm(&b, nir_ushr_imm(&b, pk_nin, 8), 0xff);
         struct quad_mwg_state qmwg = {0};
         emit_quad_multi_wg_setup(&b, shape, lane, local_wg, pk_nout, n_in_u,
                                  n_in_v, w_prefix, &qmwg);
         nir_store_var(&b, v_live_var, qmwg.v_live, 1);
         nir_store_var(&b, p_live_var, qmwg.p_live, 1);
         nir_store_var(&b, mwg_s0_v, qmwg.s0, 1);
         nir_store_var(&b, mwg_s1_v, qmwg.s1, 1);
         nir_store_var(&b, mwg_s2_v, qmwg.s2, 1);
         nir_store_var(&b, mwg_pknout_v, pk_nout, 1);
         nir_store_var(&b, mwg_pknin_v, pk_nin, 1);
      } else {
         nir_def *pk_pair = nir_load_task_payload(
            &b, 2, 32, nir_iadd_imm(&b, mbase, 28), .align_mul = 4);
         nir_def *pk_nout = nir_channel(&b, pk_pair, 0);
         nir_def *pk_nin = nir_channel(&b, pk_pair, 1);
         nir_def *n_in_u = nir_iand_imm(&b, pk_nin, 0xff);
         struct tri_mwg_state mwg = {0};
         emit_tri_multi_wg_setup(&b, shape, lane, local_wg, pk_nout, n_in_u,
                                 &mwg);
         nir_store_var(&b, v_live_var, mwg.v_live, 1);
         nir_store_var(&b, p_live_var, mwg.p_live, 1);
         nir_store_var(&b, mwg_s0_v, mwg.p0, 1);
         nir_store_var(&b, mwg_s1_v, mwg.rst_pk, 1);
         nir_store_var(&b, mwg_s2_v, mwg.vb_pk, 1);
         nir_store_var(&b, mwg_pknout_v, pk_nout, 1);
         nir_store_var(&b, mwg_pknin_v, pk_nin, 1);
      }
   }
   nir_pop_if(&b, br_packed);

   nir_def *vl_cur = nir_load_var(&b, v_live_var);
   nir_def *pl_cur = nir_load_var(&b, p_live_var);
   nir_def *mwg_s0 = nir_load_var(&b, mwg_s0_v);
   nir_def *mwg_s1 = nir_load_var(&b, mwg_s1_v);
   nir_def *mwg_s2 = nir_load_var(&b, mwg_s2_v);
   nir_def *sp_v = nir_imm_int(&b, tess_fused_spacing_id(spacing));

   /* ---- Unified Quad Primitive Emission & UV Evaluation (Single Site) ---- */
   if (domain == TESS_PRIMITIVE_QUADS) {
      nir_def *mwg_is_outer = nir_ine_imm(&b, nir_ushr_imm(&b, mwg_s0, 31), 0);
      nir_def *mwg_base = nir_iand_imm(&b, mwg_s0, 0x7fffffffu);

      struct tess_wave_loop pwl;
      tess_wave_loop_begin(&b, impl, lane, pl_cur, prim_iters > 1, true,
                           "ft_mp_qp", &pwl);
      {
         nir_def *p = pwl.idx;
         nir_def *pk_nout_p = NULL, *pk_nin_p = NULL, *ao_p = NULL;
         nir_def *outer_p = NULL, *tq_p = NULL, *tri_p = NULL, *voff_p = NULL;
         nir_def *pk_nout_m = NULL, *pk_nin_m = NULL;
         nir_def *tq_m = NULL, *tri_m = NULL;
         nir_def *false_v = nir_imm_false(&b);
         nir_def *zero_v = nir_imm_int(&b, 0);

         nir_push_if(&b, is_packed);
         {
            nir_def *pk = nir_load_var(&b, my_p_pk[0]);
            if (prim_iters > 1) {
               pk = nir_bcsel(&b, nir_uge_imm(&b, p, 32),
                              nir_load_var(&b, my_p_pk[1]), pk);
            }
            nir_def *ps = nir_iand_imm(&b, pk, 0xff);
            nir_def *lp = nir_iand_imm(&b, nir_ushr_imm(&b, pk, 8), 0xff);
            voff_p = nir_ushr_imm(&b, pk, 16);
            nir_def *mbase = nir_iadd_imm(
               &b, nir_imul_imm(&b, ps, pl->per_patch_B), pl->mp_meta_off);
            nir_def *pk_pair = nir_load_task_payload(
               &b, 2, 32, nir_iadd_imm(&b, mbase, 28), .align_mul = 4);
            pk_nout_p = nir_channel(&b, pk_pair, 0);
            pk_nin_p = nir_channel(&b, pk_pair, 1);
            nir_def *no_p[4];
            for (unsigned e = 0; e < 4; ++e)
               no_p[e] =
                  nir_iand_imm(&b, nir_ushr_imm(&b, pk_nout_p, 8 * e), 0xff);
            nir_def *qu_p = nir_usub_sat(&b, nir_iand_imm(&b, pk_nin_p, 0xff),
                                         nir_imm_int(&b, 2));
            nir_def *qv_p = nir_usub_sat(
               &b, nir_iand_imm(&b, nir_ushr_imm(&b, pk_nin_p, 8), 0xff),
               nir_imm_int(&b, 2));
            nir_def *ep4 = nir_iadd(
               &b,
               nir_iadd(&b, nir_iadd(&b, no_p[0], no_p[1]),
                        nir_iadd(&b, no_p[2], no_p[3])),
               nir_ishl_imm(&b, nir_iadd(&b, qu_p, qv_p), 1));
            ao_p = nir_ine_imm(
               &b,
               nir_iand_imm(&b, nir_ushr_imm(&b, pk_nin_p, 16),
                            HK_TESS_FLAG_ALL_ONES),
               0);
            outer_p = nir_iand(&b, nir_inot(&b, ao_p), nir_ult(&b, lp, ep4));
            nir_def *ip = nir_usub_sat(&b, lp, ep4);
            tq_p = nir_bcsel(&b, outer_p, lp, nir_ushr_imm(&b, ip, 1));
            tri_p = nir_bcsel(&b, ao_p, lp, nir_iand_imm(&b, ip, 1));
         }
         nir_push_else(&b, NULL);
         {
            pk_nout_m = nir_load_var(&b, mwg_pknout_v);
            pk_nin_m = nir_load_var(&b, mwg_pknin_v);
            tq_m = nir_iadd(
               &b, mwg_base,
               nir_bcsel(&b, mwg_is_outer, p, nir_ushr_imm(&b, p, 1)));
            tri_m = nir_iand_imm(&b, p, 1);
         }
         nir_pop_if(&b, NULL);

         nir_def *ao_u = nir_if_phi(&b, ao_p, false_v);
         nir_def *is_outer_u = nir_if_phi(&b, outer_p, mwg_is_outer);
         nir_def *tq_u = nir_if_phi(&b, tq_p, tq_m);
         nir_def *tri_u = nir_if_phi(&b, tri_p, tri_m);
         nir_def *voff_u = nir_if_phi(&b, voff_p, zero_v);
         nir_def *pk_nout_u = nir_if_phi(&b, pk_nout_p, pk_nout_m);
         nir_def *pk_nin_u = nir_if_phi(&b, pk_nin_p, pk_nin_m);

         nir_def *idx = libagx_tess_quad_prim_indices(
            &b, is_packed, ao_u, is_outer_u, tq_u, tri_u, voff_u, pk_nout_u,
            pk_nin_u, mwg_s1, mwg_s2);
         emit_triangle_prim(&b, p, nir_channel(&b, idx, 0),
                            nir_channel(&b, idx, 1), nir_channel(&b, idx, 2),
                            flip_winding);
      }
      tess_wave_loop_end(&b, &pwl);

      /* One shared Quad vertex header load & UV evaluation across Branch 1 & 2. */
      nir_if *v_if = nir_push_if(&b, nir_ult(&b, lane, vl_cur));
      v_if->control = nir_selection_control_dont_flatten;
      {
         nir_def *ps = nir_load_var(&b, v_pslot_var);
         nir_def *mbase = nir_iadd_imm(
            &b, nir_imul_imm(&b, ps, pl->per_patch_B), pl->mp_meta_off);
         nir_def *f_out_v =
            nir_load_task_payload(&b, 4, 32, mbase, .align_mul = 4);
         nir_def *hdr_mid = nir_load_task_payload(
            &b, 4, 32, nir_iadd_imm(&b, mbase, 16), .align_mul = 4);
         nir_def *pk_nin = nir_load_task_payload(
            &b, 1, 32, nir_iadd_imm(&b, mbase, 32), .align_mul = 4);
         nir_def *pid = nir_channel(&b, hdr_mid, 2);
         nir_def *pk_nout = nir_channel(&b, hdr_mid, 3);
         nir_store_var(&b, v_pid_var, pid, 1);

         nir_def *f_in_v =
            nir_vec2(&b, nir_channel(&b, hdr_mid, 0), nir_channel(&b, hdr_mid, 1));
         nir_def *ao_u = nir_iand(
            &b, is_packed,
            nir_ine_imm(&b,
                        nir_iand_imm(&b, nir_ushr_imm(&b, pk_nin, 16),
                                     HK_TESS_FLAG_ALL_ONES),
                        0));
         nir_def *lv = nir_bcsel(&b, is_packed, nir_load_var(&b, my_vl_v), lane);
         nir_def *uv = libagx_tess_quad_vertex_uv(
            &b, sp_v, is_packed, ao_u, lv, lane, pk_nout, pk_nin, f_out_v,
            f_in_v, mwg_s0, mwg_s1, mwg_s2);
         nir_store_var(&b, uv_var, uv, 3);
      }
      nir_pop_if(&b, v_if);
   }

   /* ---- Unified Triangle Primitive Emission & UV Evaluation (Single Site) ---- */
   if (domain == TESS_PRIMITIVE_TRIANGLES) {
      /* One shared primitive emission loop across Branch 1 & Branch 2. */
      struct tess_wave_loop pwl;
      tess_wave_loop_begin(&b, impl, lane, pl_cur, prim_iters > 1, true,
                           "ft_mp_tp", &pwl);
      {
         nir_def *p = pwl.idx;
         nir_def *pk_nout_p = NULL, *pk_nin_p = NULL;
         nir_def *ao_p = NULL, *r_p = NULL, *t_p = NULL;
         nir_def *vbo_p = NULL, *vbi_p = NULL, *sto_p = NULL, *sti_p = NULL;
         nir_def *pk_nout_m = NULL, *pk_nin_m = NULL;
         nir_def *r_m = NULL, *t_m = NULL;
         nir_def *vbo_m = NULL, *vbi_m = NULL, *sto_m = NULL, *sti_m = NULL;
         nir_def *false_p = nir_imm_false(&b);

         nir_push_if(&b, is_packed);
         {
            nir_def *pk = nir_load_var(&b, my_p_pk[0]);
            if (prim_iters > 1) {
               pk = nir_bcsel(&b, nir_uge_imm(&b, p, 32),
                              nir_load_var(&b, my_p_pk[1]), pk);
            }
            nir_def *ps = nir_iand_imm(&b, pk, 0xff);
            nir_def *lp = nir_iand_imm(&b, nir_ushr_imm(&b, pk, 8), 0xff);
            nir_def *voff = nir_ushr_imm(&b, pk, 16);
            nir_def *mbase = nir_iadd_imm(
               &b, nir_imul_imm(&b, ps, pl->per_patch_B), pl->mp_meta_off);
            nir_def *pk_pair = nir_load_task_payload(
               &b, 2, 32, nir_iadd_imm(&b, mbase, 28), .align_mul = 4);
            pk_nout_p = nir_channel(&b, pk_pair, 0);
            pk_nin_p = nir_channel(&b, pk_pair, 1);
            nir_def *ni_p = nir_iand_imm(&b, pk_nin_p, 0xff);
            ao_p = nir_ine_imm(
               &b,
               nir_iand_imm(&b, nir_ushr_imm(&b, pk_nin_p, 16),
                            HK_TESS_FLAG_ALL_ONES),
               0);
            nir_def *loc = libagx_tess_tri_wp_prim_loc(&b, ao_p, lp, voff,
                                                       pk_nout_p, ni_p);
            r_p = nir_channel(&b, loc, 0);
            t_p = nir_channel(&b, loc, 1);
            vbo_p = nir_channel(&b, loc, 2);
            vbi_p = nir_channel(&b, loc, 3);
            sto_p = nir_imm_int(&b, 0);
            sti_p = nir_imm_int(&b, 0);
         }
         nir_push_else(&b, NULL);
         {
            pk_nout_m = nir_load_var(&b, mwg_pknout_v);
            pk_nin_m = nir_load_var(&b, mwg_pknin_v);
            nir_def *ni_m = nir_iand_imm(&b, pk_nin_m, 0xff);
            nir_def *loc = libagx_tess_tri_mwg_prim_loc(
               &b, p, mwg_s0, pk_nout_m, ni_m, mwg_s1, mwg_s2);
            r_m = nir_channel(&b, loc, 0);
            t_m = nir_channel(&b, loc, 1);
            nir_def *vb_pk = nir_channel(&b, loc, 2);
            nir_def *st_pk = nir_channel(&b, loc, 3);
            vbo_m = nir_iand_imm(&b, vb_pk, 0xffff);
            vbi_m = nir_ushr_imm(&b, vb_pk, 16);
            sto_m = nir_iand_imm(&b, st_pk, 0xffff);
            sti_m = nir_ushr_imm(&b, st_pk, 16);
         }
         nir_pop_if(&b, NULL);

         nir_def *pk_nout_u = nir_if_phi(&b, pk_nout_p, pk_nout_m);
         nir_def *pk_nin_u = nir_if_phi(&b, pk_nin_p, pk_nin_m);
         nir_def *ao_u = nir_if_phi(&b, ao_p, false_p);
         nir_def *r_u = nir_if_phi(&b, r_p, r_m);
         nir_def *t_u = nir_if_phi(&b, t_p, t_m);
         nir_def *vbo_u = nir_if_phi(&b, vbo_p, vbo_m);
         nir_def *vbi_u = nir_if_phi(&b, vbi_p, vbi_m);
         nir_def *sto_u = nir_if_phi(&b, sto_p, sto_m);
         nir_def *sti_u = nir_if_phi(&b, sti_p, sti_m);

         nir_def *ni_u = nir_iand_imm(&b, pk_nin_u, 0xff);
         nir_def *vb_st = nir_vec4(&b, vbo_u, vbi_u, sto_u, sti_u);
         nir_def *idx = libagx_tess_tri_prim_indices(
            &b, ao_u, r_u, t_u, pk_nout_u, ni_u, vb_st);
         emit_triangle_prim(&b, p, nir_channel(&b, idx, 0),
                            nir_channel(&b, idx, 1), nir_channel(&b, idx, 2),
                            flip_winding);
      }
      tess_wave_loop_end(&b, &pwl);

      /* One shared vertex header load & UV evaluation across Branch 1 & 2. */
      nir_if *v_if = nir_push_if(&b, nir_ult(&b, lane, vl_cur));
      v_if->control = nir_selection_control_dont_flatten;
      {
         nir_def *ps = nir_load_var(&b, v_pslot_var);
         nir_def *mbase = nir_iadd_imm(
            &b, nir_imul_imm(&b, ps, pl->per_patch_B), pl->mp_meta_off);
         nir_def *f_out_v =
            nir_load_task_payload(&b, 4, 32, mbase, .align_mul = 4);
         nir_def *hdr_mid = nir_load_task_payload(
            &b, 4, 32, nir_iadd_imm(&b, mbase, 16), .align_mul = 4);
         nir_def *pk_nin = nir_load_task_payload(
            &b, 1, 32, nir_iadd_imm(&b, mbase, 32), .align_mul = 4);
         nir_def *fi_u = nir_channel(&b, hdr_mid, 0);
         nir_def *pid = nir_channel(&b, hdr_mid, 2);
         nir_def *pk_nout = nir_channel(&b, hdr_mid, 3);
         nir_store_var(&b, v_pid_var, pid, 1);

         nir_def *ni_u = nir_iand_imm(&b, pk_nin, 0xff);
         nir_def *ao_u = nir_iand(
            &b, is_packed,
            nir_ine_imm(&b,
                        nir_iand_imm(&b, nir_ushr_imm(&b, pk_nin, 16),
                                     HK_TESS_FLAG_ALL_ONES),
                        0));

         nir_def *lv_p = NULL, *rek_p = NULL, *rek_m = NULL;
         nir_push_if(&b, is_packed);
         {
            lv_p = nir_load_var(&b, my_vl_v);
            nir_def *zero3 = nir_imm_ivec3(&b, 0, 0, 0);
            nir_def *wrek = NULL;
            nir_push_if(&b, ao_u);
            nir_push_else(&b, NULL);
            {
               wrek = libagx_tess_tri_wp_vertex_loc(&b, lv_p, pk_nout, ni_u);
            }
            nir_pop_if(&b, NULL);
            rek_p = nir_if_phi(&b, zero3, wrek);
         }
         nir_push_else(&b, NULL);
         {
            rek_m = libagx_tess_tri_mwg_vertex_loc(&b, lane, pk_nout, ni_u,
                                                   mwg_s1, mwg_s2);
         }
         nir_pop_if(&b, NULL);

         nir_def *lv_u = nir_if_phi(&b, lv_p, lane);
         nir_def *rek_u = nir_if_phi(&b, rek_p, rek_m);
         nir_def *uv = libagx_tess_tri_vertex_uv(
            &b, sp_v, ao_u, lv_u, rek_u, pk_nout, f_out_v, ni_u, fi_u);
         nir_store_var(&b, uv_var, uv, 3);
      }
      nir_pop_if(&b, v_if);
   }

   /* Publish exact dynamic mesh output counts (single SetMeshOutputsEXT site). */
   nir_def *v_live = nir_load_var(&b, v_live_var);
   nir_def *p_live = nir_load_var(&b, p_live_var);
   nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
   nir_set_vertex_and_primitive_count(&b, v_live, p_live, nir_imm_int(&b, 0));
   if (enable_pipeline_stats) {
      nir_if *if_lg = nir_push_if(&b, nir_inot(&b, is_packed));
      if_lg->control = nir_selection_control_dont_flatten;
      emit_mesh_tes_invocations_stat(&b, v_live);
      nir_pop_if(&b, if_lg);
   }
   nir_pop_if(&b, NULL);

   /* ---- Tier 2 ONLY: Cooperative Parallel VS Evaluation into MESH SHM ---- */
   if (tier2_has_vs) {
      nir_def *tp = nir_load_tess_param_buffer_poly(&b);
      nir_def *index_buffer = hk_nir_fused_param_u64(
         &b, tp, offsetof(struct hk_apple9_fused_tess_params, index_buffer));
      nir_def *index_buffer_size = hk_nir_fused_param_u64(
         &b, tp, offsetof(struct hk_apple9_fused_tess_params, index_buffer_size));
      nir_def *index_size_B = hk_nir_fused_param_u32(
         &b, tp, offsetof(struct hk_apple9_fused_tess_params, index_size_B));
      nir_def *input_patch_size =
         static_input_patch_size
            ? nir_imm_int(&b, static_input_patch_size)
            : hk_nir_fused_param_u32(
                 &b, tp, offsetof(struct hk_apple9_fused_tess_params, input_patch_size));
      nir_def *first_vertex = hk_nir_fused_param_u32(
         &b, tp, offsetof(struct hk_apple9_fused_tess_params, first_vertex));
      nir_def *base_instance = hk_nir_fused_param_u32(
         &b, tp, offsetof(struct hk_apple9_fused_tess_params, base_instance));

      struct tess_fused_vs_dst m_vs_dst;
      create_fused_vs_dst_vars(tes, pt->vs_tes_read_mask, &m_vs_dst);

      nir_def *b_start = nir_load_var(&b, bin_start_var);
      nir_def *b_cnt = nir_load_var(&b, bin_count_var);
      nir_def *total_cps =
         pl->out_v == 1 ? b_cnt : nir_imul_imm(&b, b_cnt, pl->out_v);
      const unsigned cp_iters = DIV_ROUND_UP(max_cps, 32u);

      /* Use a loop when max_cps > 32 so VS is inlined only ONCE in MESH. */
      struct tess_wave_loop cwl;
      tess_wave_loop_begin(&b, impl, lane, total_cps, cp_iters > 1, false,
                           "ft_mp_cpit", &cwl);
      {
         nir_def *idx = cwl.idx;
         nir_def *lp = NULL, *cp = NULL;
         nir_udiv_umod_small_const(&b, idx, pl->out_v, &lp, &cp);
         nir_def *pslot = nir_iadd(&b, b_start, lp);
         nir_def *pid_off = nir_iadd_imm(
            &b, nir_imul_imm(&b, pslot, pl->per_patch_B), pl->mp_meta_off + 24);
         nir_def *p_id =
            nir_load_task_payload(&b, 1, 32, pid_off, .align_mul = 4);
         nir_def *vbase = nir_imul_imm(&b, idx, pl->pv_stride_B);
         unsigned pv_align = tess_pot_align(pl->pv_stride_B);
         const bool cp_always_valid =
            static_input_patch_size > 0 && static_input_patch_size >= pl->out_v;

         if (!cp_always_valid)
            nir_push_if(&b, nir_ult(&b, cp, input_patch_size));
         {
            nir_def *vpos =
               nir_iadd(&b, nir_imul(&b, p_id, input_patch_size), cp);
            inline_fused_vs_eval(&b, &vs_ctx, &m_vs_dst, vs_tes_any_read, vpos,
                                 index_buffer, index_buffer_size, index_size_B,
                                 first_vertex, instance_id, base_instance);

            /* Store mapped TCS per-vertex outputs into MESH SHM. */
            for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc) {
               if (!pl->pv_mask[loc])
                  continue;
               nir_def *vals[4];
               unsigned offs[4];
               unsigned n = 0;
               u_foreach_bit(c, pl->pv_mask[loc]) {
                  const struct tcs_pt_channel *ch = &pt->map[loc][c];
                  nir_def *v = nir_load_var(&b, m_vs_dst.out[ch->vs_loc]);
                  vals[n] = nir_channel(&b, v, ch->vs_comp);
                  offs[n] = pl->pv_off[loc][c];
                  n++;
               }
               emit_tess_mem_store(&b, vbase, vals, offs, n, true, pv_align);
            }
         }
         if (!cp_always_valid) {
            nir_push_else(&b, NULL);
            {
               /* Out-of-range CP when pcp < out_v: zero-init matching K=1. */
               for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc) {
                  if (!pl->pv_mask[loc])
                     continue;
                  nir_def *vals[4];
                  unsigned offs[4];
                  unsigned n = 0;
                  u_foreach_bit(c, pl->pv_mask[loc]) {
                     vals[n] = nir_imm_int(&b, 0);
                     offs[n] = pl->pv_off[loc][c];
                     n++;
                  }
                  emit_tess_mem_store(&b, vbase, vals, offs, n, true, pv_align);
               }
            }
            nir_pop_if(&b, NULL);
         }
      }
      tess_wave_loop_end(&b, &cwl);

      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }

   /* ---- ONE Single Shared TES Body Execution (Parallel Across V_live) ---- */
   nir_def *uv_val = nir_load_var(&b, uv_var);
   nir_def *v_pid = nir_load_var(&b, v_pid_var);
   nir_def *v_pslot = nir_load_var(&b, v_pslot_var);
   nir_def *v_lp = nir_load_var(&b, v_lp_var);
   nir_def *patch_meta_base =
      tier2
         ? NULL
         : nir_iadd_imm(&b, nir_imul_imm(&b, v_pslot, pl->per_patch_B),
                        pl->mp_meta_off);

   nir_if *tes_active = nir_push_if(&b, nir_ult(&b, lane, v_live));
   tes_active->control = nir_selection_control_dont_flatten;
   {
      for (unsigned d = 0; d < clip_size + cull_size; ++d) {
         nir_store_per_vertex_output(
            &b, nir_imm_float(&b, 0.0f), lane, nir_imm_int(&b, 0),
            .component = d % 4, .write_mask = 1, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_CLIP_DIST0 + d / 4,
                             .num_slots = 1});
      }
      if (export_primitive_id) {
         nir_store_per_vertex_output(
            &b, v_pid, lane, nir_imm_int(&b, 0), .write_mask = 1,
            .src_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID,
                             .num_slots = 1});
      }
      b.cursor = nir_cf_reinsert(&tes_body, b.cursor);
   }
   nir_pop_if(&b, tes_active);

   struct tes_lower_state tes_state = {
      .pl = pl,
      .clip_size = clip_size,
      .cull_size = cull_size,
      .lane = lane,
      .uv = uv_val,
      .patch_id = v_pid,
      .patch_meta_base = patch_meta_base,
      .tier2_shm = tier2_has_vs,
      .local_patch_idx = v_lp,
   };
   NIR_PASS(_, tes, nir_shader_intrinsics_pass, lower_tes_intr,
            nir_metadata_none, &tes_state);

   NIR_PASS(_, tes, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out, NULL);
   memset(&tes->info.mesh, 0, sizeof(tes->info.mesh));
   tes->info.stage = MESA_SHADER_MESH;
   tes->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   tes->info.mesh.max_vertices_out = shape->max_v;
   tes->info.mesh.max_primitives_out = shape->max_p;
   tes->info.workgroup_size[0] = 32;
   tes->info.workgroup_size[1] = tes->info.workgroup_size[2] = 1;
   tes->info.workgroup_size_variable = false;
   tes->info.shared_size = mesh_vs_shm_B;
   tes->info.task_payload_size = pl->payload_B;
   tes->info.inputs_read = 0;
   tes->info.patch_inputs_read = 0;

   nir_progress(true, impl, nir_metadata_none);
   nir_repair_ssa_impl(impl);
   NIR_PASS(_, tes, nir_lower_global_vars_to_local);
   NIR_PASS(_, tes, nir_lower_vars_to_ssa);
   tess_opt_fold_inlined(tes);
   tess_opt_vectorize_io(tes);
   NIR_PASS(_, tes, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out, NULL);
   nir_shader_gather_info(tes, impl);
   tes->info.clip_distance_array_size = clip_size;
   tes->info.cull_distance_array_size = cull_size;
   tes->info.shared_size = mesh_vs_shm_B;
   tes->info.task_payload_size = pl->payload_B;
   nir_validate_shader(tes, "multi-patch fused MESH(TES) lowering");
   return tes;
}

/* =========================================================================
 * Strip Unread TES Generic Outputs Against Linked FS Mask
 * ========================================================================= */

static bool
strip_unread_tes_var_outputs(nir_builder *b, nir_intrinsic_instr *intr,
                             void *data)
{
   const uint8_t *fs_mask = data;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   unsigned loc = nir_intrinsic_io_semantics(intr).location +
                  nir_src_as_uint(intr->src[1]);
   if (loc == VARYING_SLOT_PSIZ) {
      nir_instr_remove(&intr->instr);
      return true;
   }
   if (loc < VARYING_SLOT_VAR0 || loc >= VARYING_SLOT_VAR0 + 32)
      return false;
   unsigned comp = nir_intrinsic_component(intr);
   unsigned wmask = nir_intrinsic_write_mask(intr);
   unsigned live_mask =
      wmask & ((unsigned)fs_mask[loc - VARYING_SLOT_VAR0] >> comp);
   if (live_mask == wmask)
      return false;
   if (!live_mask) {
      nir_instr_remove(&intr->instr);
      return true;
   }
   nir_intrinsic_set_write_mask(intr, live_mask);
   return true;
}

/* =========================================================================
 * Narrow Synthetic TCS RMW Vector Stores (nir_lower_array_deref_of_vec)
 *
 * hk_shader_nir runs nir_lower_array_deref_of_vec on TCS outputs so scalar
 * writes to vec4 outputs become load_per_vertex_output + vec4 + store.
 * Stripping unmodified passthrough channels eliminates those synthetic RMW
 * loads cleanly while leaving genuine cross-invocation reads intact.
 * ========================================================================= */

static bool
same_tcs_vertex_index(nir_def *a, nir_def *b)
{
   if (a == b)
      return true;
   nir_instr *ia = nir_def_instr(a);
   nir_instr *ib = nir_def_instr(b);
   if (ia->type == nir_instr_type_load_const &&
       ib->type == nir_instr_type_load_const) {
      nir_load_const_instr *ca = nir_instr_as_load_const(ia);
      nir_load_const_instr *cb = nir_instr_as_load_const(ib);
      return ca->def.bit_size == cb->def.bit_size &&
             ca->value[0].u64 == cb->value[0].u64;
   }
   if (ia->type == nir_instr_type_intrinsic &&
       ib->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(ia)->intrinsic == nir_intrinsic_load_invocation_id &&
       nir_instr_as_intrinsic(ib)->intrinsic == nir_intrinsic_load_invocation_id)
      return true;
   return false;
}

static void
resolve_tcs_store_channel(nir_def *val, unsigned ch, nir_def **out_def,
                          unsigned *out_comp)
{
   for (unsigned depth = 0; depth < 8; ++depth) {
      nir_instr *instr = nir_def_instr(val);
      if (instr->type != nir_instr_type_alu)
         break;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (nir_op_is_vec(alu->op) && ch < nir_op_infos[alu->op].num_inputs) {
         val = alu->src[ch].src.ssa;
         ch = alu->src[ch].swizzle[0];
      } else if (alu->op == nir_op_mov && ch < alu->def.num_components) {
         val = alu->src[0].src.ssa;
         ch = alu->src[0].swizzle[ch];
      } else {
         break;
      }
   }
   *out_def = val;
   *out_comp = ch;
}

static bool
no_intervening_tcs_write(nir_instr *from, nir_instr *to, unsigned loc,
                         unsigned channel, bool per_vertex)
{
   if (from->block != to->block)
      return false;
   unsigned ch_bit = BITFIELD_BIT(channel);
   for (nir_instr *cur = nir_instr_next(from); cur && cur != to;
        cur = nir_instr_next(cur)) {
      if (cur->type == nir_instr_type_call)
         return false;
      if (cur->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(cur);
      if (intr->intrinsic == nir_intrinsic_barrier)
         return false;
      if (intr->intrinsic == nir_intrinsic_store_deref &&
          nir_deref_mode_may_be(nir_src_as_deref(intr->src[0]),
                                nir_var_shader_out))
         return false;
      if (per_vertex && intr->intrinsic == nir_intrinsic_store_per_vertex_output) {
         if (!nir_src_is_const(intr->src[2]))
            return false;
         unsigned sloc = nir_intrinsic_io_semantics(intr).location +
                         nir_src_as_uint(intr->src[2]);
         if (sloc == loc) {
            unsigned smask =
               (nir_intrinsic_write_mask(intr) &
                nir_component_mask(intr->num_components))
               << nir_intrinsic_component(intr);
            if (smask & ch_bit)
               return false;
         }
      } else if (!per_vertex && intr->intrinsic == nir_intrinsic_store_output) {
         if (!nir_src_is_const(intr->src[1]))
            return false;
         unsigned sloc = nir_intrinsic_io_semantics(intr).location +
                         nir_src_as_uint(intr->src[1]);
         if (sloc == loc) {
            unsigned smask =
               (nir_intrinsic_write_mask(intr) &
                nir_component_mask(intr->num_components))
               << nir_intrinsic_component(intr);
            if (smask & ch_bit)
               return false;
         }
      }
   }
   return true;
}

static bool
narrow_tcs_rmw_stores(nir_shader *tcs)
{
   bool progress = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(tcs);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
         bool pv;
         unsigned off_src;
         if (st->intrinsic == nir_intrinsic_store_per_vertex_output) {
            pv = true;
            off_src = 2;
         } else if (st->intrinsic == nir_intrinsic_store_output) {
            pv = false;
            off_src = 1;
         } else {
            continue;
         }
         if (!nir_src_is_const(st->src[off_src]))
            continue;
         unsigned loc = nir_intrinsic_io_semantics(st).location +
                        nir_src_as_uint(st->src[off_src]);
         unsigned comp = nir_intrinsic_component(st);
         unsigned ncomps = st->num_components;
         unsigned full_mask = nir_component_mask(ncomps);
         unsigned wmask = nir_intrinsic_write_mask(st) & full_mask;

         unsigned new_mask = wmask;
         u_foreach_bit(i, wmask) {
            nir_def *ch = NULL;
            unsigned swiz = 0;
            resolve_tcs_store_channel(st->src[0].ssa, i, &ch, &swiz);
            nir_instr *ch_instr = nir_def_instr(ch);
            if (ch_instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *ld = nir_instr_as_intrinsic(ch_instr);
            if (pv) {
               if (ld->intrinsic != nir_intrinsic_load_per_vertex_output ||
                   !nir_src_is_const(ld->src[1]))
                  continue;
               unsigned lloc = nir_intrinsic_io_semantics(ld).location +
                               nir_src_as_uint(ld->src[1]);
               if (lloc != loc ||
                   nir_intrinsic_component(ld) + swiz != comp + i ||
                   !same_tcs_vertex_index(ld->src[0].ssa, st->src[1].ssa))
                  continue;
            } else {
               if (ld->intrinsic != nir_intrinsic_load_output ||
                   !nir_src_is_const(ld->src[0]))
                  continue;
               unsigned lloc = nir_intrinsic_io_semantics(ld).location +
                               nir_src_as_uint(ld->src[0]);
               if (lloc != loc ||
                   nir_intrinsic_component(ld) + swiz != comp + i)
                  continue;
            }
            if (no_intervening_tcs_write(&ld->instr, &st->instr, loc, comp + i,
                                         pv))
               new_mask &= ~BITFIELD_BIT(i);
         }

         if (!new_mask) {
            nir_instr_remove(&st->instr);
            progress = true;
            continue;
         }

         unsigned first = ffs(new_mask) - 1;
         unsigned last = util_last_bit(new_mask) - 1;
         unsigned span = last - first + 1;
         bool need_rewrite =
            (new_mask != wmask) || (first > 0) || (span < ncomps);
         if (!need_rewrite && new_mask != full_mask) {
            /* Strip masked-off lanes that still keep dead RMW loads alive in
             * the store's source vector (e.g. wrmask=xz with load in .y). */
            unsigned dead_mask = full_mask & ~new_mask;
            u_foreach_bit(i, dead_mask) {
               nir_def *ch = NULL;
               unsigned swiz = 0;
               resolve_tcs_store_channel(st->src[0].ssa, i, &ch, &swiz);
               if (nir_def_instr(ch)->type != nir_instr_type_undef) {
                  need_rewrite = true;
                  break;
               }
            }
         }
         if (need_rewrite) {
            nir_builder b = nir_builder_at(nir_before_instr(&st->instr));
            if (util_bitcount(new_mask) == 1) {
               nir_def *ch = NULL;
               unsigned swiz = 0;
               resolve_tcs_store_channel(st->src[0].ssa, first, &ch, &swiz);
               nir_def *scalar = nir_channel(&b, ch, swiz);
               nir_src_rewrite(&st->src[0], scalar);
               st->num_components = 1;
               nir_intrinsic_set_component(st, comp + first);
               nir_intrinsic_set_write_mask(st, 1);
            } else {
               nir_def *elems[4];
               unsigned bit_size = st->src[0].ssa->bit_size;
               for (unsigned j = 0; j < span; ++j) {
                  if (new_mask & BITFIELD_BIT(first + j)) {
                     nir_def *ch = NULL;
                     unsigned swiz = 0;
                     resolve_tcs_store_channel(st->src[0].ssa, first + j, &ch,
                                               &swiz);
                     elems[j] = nir_channel(&b, ch, swiz);
                  } else {
                     elems[j] = nir_undef(&b, 1, bit_size);
                  }
               }
               nir_def *packed = nir_vec(&b, elems, span);
               nir_src_rewrite(&st->src[0], packed);
               st->num_components = span;
               nir_intrinsic_set_component(st, comp + first);
               nir_intrinsic_set_write_mask(st, new_mask >> first);
            }
            progress = true;
         }
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* =========================================================================
 * Public Entry Point
 * ========================================================================= */

static bool
tess_fit_vs_shm(unsigned k, unsigned out_v, unsigned static_pcp,
                unsigned max_const_vidx, bool vs_any, unsigned vs_stride,
                unsigned base_shm, unsigned shm_limit, unsigned *out_pcp)
{
   unsigned pcp_try =
      !vs_any ? 32u
              : (static_pcp ? static_pcp
                            : MIN2(32u, MAX3(out_v, max_const_vidx, 4u)));
   unsigned pcp_min =
      !vs_any ? 32u
              : (static_pcp ? static_pcp
                            : MIN2(32u, MAX2(out_v, max_const_vidx)));
   unsigned vs_shm = vs_any ? ALIGN_POT(k * pcp_try * vs_stride, 16) : 0u;
   if (base_shm + vs_shm > shm_limit && pcp_try > pcp_min) {
      pcp_try = pcp_min;
      vs_shm = ALIGN_POT(k * pcp_try * vs_stride, 16);
   }
   if (base_shm + vs_shm > shm_limit)
      return false;
   *out_pcp = pcp_try;
   return true;
}

bool
hk_nir_tess_fused_lower(const nir_shader *vs_source,
                        const nir_shader *tcs_source,
                        const nir_shader *tes_source,
                        const struct hk_tess_fused_options *options,
                        nir_shader **out_object, nir_shader **out_mesh,
                        struct hk_tess_fused_info *out_info,
                        const char **reason)
{
   if (reason)
      *reason = NULL;
   if (out_object)
      *out_object = NULL;
   if (out_mesh)
      *out_mesh = NULL;

   if (!vs_source || !tcs_source || !tes_source ||
       tcs_source->info.stage != MESA_SHADER_TESS_CTRL) {
      if (reason)
         *reason = "fused tess requires lowered VS, TCS, and TES NIR";
      return false;
   }

   nir_shader *tcs_clean = nir_shader_clone(NULL, tcs_source);
   if (!tcs_clean) {
      if (reason)
         *reason = "out of memory cloning TCS";
      return false;
   }
   if (narrow_tcs_rmw_stores(tcs_clean)) {
      NIR_PASS(_, tcs_clean, nir_opt_dce);
      NIR_PASS(_, tcs_clean, nir_opt_copy_prop);
      NIR_PASS(_, tcs_clean, nir_opt_constant_folding);
      NIR_PASS(_, tcs_clean, nir_opt_dce);
   }

   enum tess_primitive_mode domain;
   enum gl_tess_spacing spacing;
   bool ccw;
   unsigned out_v;
   if (!validate_stages(vs_source, tcs_clean, tes_source, options, &domain,
                        &spacing, &ccw, &out_v, reason)) {
      ralloc_free(tcs_clean);
      return false;
   }

   nir_shader *vs = nir_shader_clone(NULL, vs_source);
   nir_shader *tcs = tcs_clean;
   nir_shader *tes = nir_shader_clone(NULL, tes_source);
   if (!vs || !tcs || !tes) {
      ralloc_free(vs);
      ralloc_free(tcs);
      ralloc_free(tes);
      if (reason)
         *reason = "out of memory cloning fused tess stages";
      return false;
   }

   if (!hk_nir_fused_prepare_vs(vs, options ? &options->vertex : NULL, reason)) {
      ralloc_free(vs);
      ralloc_free(tcs);
      ralloc_free(tes);
      return false;
   }

   NIR_PASS(_, tcs, nir_lower_returns);
   NIR_PASS(_, tcs, nir_opt_constant_folding);
   NIR_PASS(_, tcs, nir_opt_dce);
   if (!validate_tcs_barriers(tcs, reason)) {
      ralloc_free(vs);
      ralloc_free(tcs);
      ralloc_free(tes);
      return false;
   }

   /* Strip TES generic outputs unused by the linked FS so both varying planes
    * and TCS->TES payload footprints shrink to the exact live set. */
   unsigned clip_size = 0, cull_size = 0;
   scan_tes_clip_cull_sizes(tes, &clip_size, &cull_size);
   if (options && options->has_fs_inputs_mask) {
      NIR_PASS(_, tes, nir_shader_intrinsics_pass, strip_unread_tes_var_outputs,
               nir_metadata_control_flow, (void *)options->fs_var_read_mask);
      NIR_PASS(_, tes, nir_opt_dce);
      NIR_PASS(_, tes, nir_opt_dead_cf);
   }

   /* Compute exact FS-linked TES output component count. */
   uint8_t out_masks[VARYING_SLOT_MAX] = {0};
   nir_foreach_block(block, nir_shader_get_entrypoint(tes)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         unsigned loc = nir_intrinsic_io_semantics(intr).location +
                        nir_src_as_uint(intr->src[1]);
         unsigned comp = nir_intrinsic_component(intr);
         unsigned wmask = nir_intrinsic_write_mask(intr);
         if (loc == VARYING_SLOT_PSIZ || loc == VARYING_SLOT_CULL_DIST0 ||
             loc == VARYING_SLOT_CULL_DIST1)
            continue;
         out_masks[loc] |= wmask << comp;
      }
   }
   const bool export_primitive_id =
      options && options->fs_reads_primitive_id;
   if (export_primitive_id)
      out_masks[VARYING_SLOT_PRIMITIVE_ID] |= 1;

   unsigned vertex_components = 4; /* VARYING_SLOT_POS */
   for (unsigned loc = VARYING_SLOT_VAR0; loc < VARYING_SLOT_VAR0 + 32; ++loc)
      vertex_components += util_bitcount(out_masks[loc]);
   if ((out_masks[VARYING_SLOT_LAYER] & 1) ||
       (out_masks[VARYING_SLOT_VIEWPORT] & 1))
      vertex_components += 1;
   if (out_masks[VARYING_SLOT_VIEWPORT] & 1)
      vertex_components += 1;
   if (out_masks[VARYING_SLOT_PRIMITIVE_ID] & 1)
      vertex_components += 1;
   vertex_components += clip_size;
   if (options && options->fs_reads_clip_distance)
      vertex_components += clip_size + cull_size;

   if (vertex_components > 4 + AGX_APPLE9_MAX_VARYING_COMPONENTS) {
      ralloc_free(vs);
      ralloc_free(tcs);
      ralloc_free(tes);
      if (reason)
         *reason = "fused tess TES outputs exceed Apple9 UVS varying capacity";
      return false;
   }

   struct tess_payload_layout pl;
   compute_payload_layout(tes, out_v, &pl);
   unsigned max_payload =
      MIN2(options && options->max_payload_bytes ? options->max_payload_bytes
                                                 : 1024u,
           (unsigned)AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES);

   struct tess_meshlet_shape shape = choose_meshlet_shape(vertex_components);

   unsigned max_child_wgs = 0, max_patch_prims = 0;
   tess_max_patch_counts(domain, spacing, &shape, &max_child_wgs,
                         &max_patch_prims);

   /* Select two-tier multi-patch packing (Tier 2 Passthrough-TCS K <= 16, or
    * Tier 1 General-TCS K = 2..16) whenever it fits inside max_payload
    * and threadgroup SHM budgets; otherwise fall back cleanly to K = 1
    * through the same unified builder. */
   const unsigned shm_limit =
      AGX_APPLE9_MAX_SHARED_BYTES - HK_APPLE9_NATIVE_GRID_ROOT - 16;
   const bool allow_mp =
      hk_apple9_tess_multipatch_enabled() &&
      !(options && options->disable_multipatch);

   const unsigned static_pcp =
      (options && options->input_patch_size >= 1 &&
       options->input_patch_size <= 32)
         ? options->input_patch_size
         : 0u;

   struct tcs_passthrough_info pt_info = {0};
   unsigned selected_tier = 0;
   unsigned selected_k = 1;
   unsigned selected_max_pcp = static_pcp ? static_pcp : 32u;

   if (allow_mp &&
       analyze_tcs_passthrough(vs_source, vs, tcs, tes, &pl, &pt_info)) {
      /* Tier 2: Compact-Descriptor Passthrough-TCS Multi-Patch Packing. */
      nir_shader *cull_probe = build_tcs_cull_clone(
         tcs, pt_info.single_inv_patch_main,
         pt_info.single_inv_patch_main ? pt_info.single_inv_id : 0);
      uint8_t cull_vs_mask[VARYING_SLOT_MAX] = {0};
      bool cull_vs_any = false;
      unsigned max_const_vidx = 0;
      if (cull_probe) {
         scan_tcs_vs_reads(cull_probe, cull_vs_mask, &cull_vs_any,
                           &max_const_vidx);
         ralloc_free(cull_probe);
      }
      unsigned cull_vs_stride = 0;
      for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc)
         cull_vs_stride += 4u * util_bitcount(cull_vs_mask[loc]);

      const unsigned min_v = domain == TESS_PRIMITIVE_QUADS ? 4u : 3u;
      const unsigned mesh_out_est_B =
         ALIGN_POT(shape.max_p * 3u, 16) + 16u +
         ALIGN_POT(shape.max_v, 4) * 4u * (vertex_components + 6u) +
         shape.max_v * 4u * cull_size;
      unsigned k_max =
         pt_info.single_inv_patch_main
            ? HK_TESS_MP_MAX_K
            : MIN2(HK_TESS_MP_MAX_K, 32u / out_v);
      for (unsigned k = k_max; k >= 2; --k) {
         if (calc_mp_payload_bytes(k, HK_TESS_PAYLOAD_HEADER_B) > max_payload)
            continue;
         unsigned max_packed = MIN2(k, shape.max_v / min_v);
         unsigned mesh_vs_shm =
            pl.pv_stride_B
               ? ALIGN_POT(max_packed * out_v * pl.pv_stride_B, 16)
               : 0u;
         if (mesh_out_est_B + mesh_vs_shm > AGX_APPLE9_MAX_SHARED_BYTES - 1024u)
            continue;

         unsigned base_shm =
            ALIGN_POT(k * HK_TESS_SHM_LEVELS_B, 16) + ALIGN_POT(k * 16u, 16);
         unsigned pcp_fit = 0;
         if (tess_fit_vs_shm(k, out_v, static_pcp, max_const_vidx, cull_vs_any,
                             cull_vs_stride, base_shm, shm_limit, &pcp_fit)) {
            selected_tier = 2;
            selected_k = k;
            selected_max_pcp = pcp_fit;
            break;
         }
      }
   }

   if (allow_mp && selected_tier == 0 && out_v <= 16) {
      /* Tier 1: General-TCS Full-Payload Multi-Patch Packing (K = 2..16). */
      uint8_t t1_vs_mask[VARYING_SLOT_MAX] = {0};
      bool t1_vs_any = false;
      unsigned max_const_vidx = 0;
      scan_tcs_vs_reads(tcs, t1_vs_mask, &t1_vs_any, &max_const_vidx);
      unsigned t1_vs_stride = 0;
      for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc)
         t1_vs_stride += 4u * util_bitcount(t1_vs_mask[loc]);

      const unsigned per_patch_t1 =
         HK_TESS_PAYLOAD_HEADER_B + pl.tcs_copy_B + (pl.has_raw_levels ? 24u : 0u);
      const unsigned t1_max_payload =
         MIN2(max_payload, HK_TESS_MP_TIER1_MAX_PAYLOAD_B);
      unsigned k_max = MIN2(HK_TESS_MP_MAX_K, 32u / out_v);
      for (unsigned k = k_max; k >= 2; --k) {
         if (calc_mp_payload_bytes(k, per_patch_t1) > t1_max_payload)
            continue;
         unsigned base_shm =
            ALIGN_POT(k * HK_TESS_SHM_LEVELS_B, 16) + ALIGN_POT(k * 16u, 16) +
            (pl.tcs_copy_B ? ALIGN_POT(k * pl.tcs_copy_B, 16) : 0u);
         unsigned pcp_fit = 0;
         if (tess_fit_vs_shm(k, out_v, static_pcp, max_const_vidx, t1_vs_any,
                             t1_vs_stride, base_shm, shm_limit, &pcp_fit)) {
            selected_tier = 1;
            selected_k = k;
            selected_max_pcp = pcp_fit;
            break;
         }
      }
   }

   configure_multipatch_layout(&pl, selected_tier, selected_k);
   if (pl.payload_B > max_payload) {
      ralloc_free(vs);
      ralloc_free(tcs);
      ralloc_free(tes);
      if (reason)
         *reason = "fused tess per-parent payload exceeds hardware slot stride";
      return false;
   }

   nir_shader *vs_tes = NULL;
   if (selected_tier == 2 && pl.pv_stride_B > 0) {
      vs_tes = nir_shader_clone(NULL, vs);
      if (!vs_tes) {
         ralloc_free(vs);
         ralloc_free(tcs);
         ralloc_free(tes);
         if (reason)
            *reason = "out of memory cloning VS for Tier 2 MESH";
         return false;
      }
   }

   const bool enable_pipeline_stats = options && options->enable_pipeline_stats;
   nir_shader *obj = build_object_shader_mp(
      vs, tcs, domain, spacing, &pl, &shape,
      selected_tier == 2 ? &pt_info : NULL, selected_max_pcp, static_pcp,
      enable_pipeline_stats, reason);
   ralloc_free(vs);
   if (!obj) {
      ralloc_free(vs_tes);
      ralloc_free(tes);
      return false;
   }

   nir_shader *mesh = build_mesh_shader_mp(
      tes, vs_tes, domain, spacing, &pl, &shape,
      selected_tier == 2 ? &pt_info : NULL, clip_size, cull_size, static_pcp,
      export_primitive_id, enable_pipeline_stats);
   ralloc_free(vs_tes);
   if (!mesh) {
      ralloc_free(obj);
      ralloc_free(tes);
      return false;
   }

   if (out_info) {
      *out_info = (struct hk_tess_fused_info){
         .domain = domain,
         .spacing = spacing,
         .ccw = ccw,
         .tcs_vertices_out = out_v,
         .patches_per_group = selected_k,
         .multipatch_tier = selected_tier,
         .max_input_pcp = selected_max_pcp,
         .payload_B = pl.payload_B,
         .max_child_wgs_per_patch = max_child_wgs,
         .max_prims_per_patch = max_patch_prims,
         .mesh_max_vertices = shape.max_v,
         .mesh_max_primitives = shape.max_p,
      };
   }
   if (out_object)
      *out_object = obj;
   else
      ralloc_free(obj);
   if (out_mesh)
      *out_mesh = mesh;
   else
      ralloc_free(mesh);
   return true;
}
