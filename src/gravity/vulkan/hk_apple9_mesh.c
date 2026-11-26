/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include "hk_apple9_mesh.h"
#include "hk_physical_device.h"
#include "hk_device.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include <string.h>

DEBUG_GET_ONCE_BOOL_OPTION(native_mesh, "HK_APPLE9_NATIVE_MESH", false)
/* Land the qualified path without enabling the 31-class default. */
DEBUG_GET_ONCE_BOOL_OPTION(native_index, "HK_APPLE9_NATIVE_INDEX", false)
DEBUG_GET_ONCE_OPTION(native_stages, "HK_APPLE9_NATIVE_STAGES", NULL)
DEBUG_GET_ONCE_BOOL_OPTION(native_gs, "HK_APPLE9_GS_NATIVE", false)
DEBUG_GET_ONCE_BOOL_OPTION(native_tess, "HK_APPLE9_TESS_NATIVE", false)
DEBUG_GET_ONCE_BOOL_OPTION(tess_multipatch, "HK_APPLE9_TESS_MULTIPATCH", true)
DEBUG_GET_ONCE_BOOL_OPTION(native_gs_pack, "HK_APPLE9_NATIVE_GS_PACK", false)
DEBUG_GET_ONCE_BOOL_OPTION(native_tes_pack, "HK_APPLE9_NATIVE_TES_PACK", false)

bool
hk_apple9_native_tes_pack_enabled(void)
{
   return debug_get_option_native_tes_pack();
}

bool
hk_apple9_native_gs_pack_enabled(void)
{
   return debug_get_option_native_gs_pack();
}

bool
hk_apple9_native_gs_packed_class(unsigned threads, unsigned vertices,
                                 unsigned primitives)
{
   return threads == 32 &&
          ((vertices == 3 * HK_APPLE9_NATIVE_GS_PACK && primitives == 17) ||
           (vertices == 4 * HK_APPLE9_NATIVE_GS_PACK && primitives == 16));
}

DEBUG_GET_ONCE_BOOL_OPTION(native_task_bridge, "HK_APPLE9_NATIVE_TASK_BRIDGE", true)
DEBUG_GET_ONCE_BOOL_OPTION(native_object, "HK_APPLE9_NATIVE_OBJECT", true)

bool
hk_apple9_native_task_bridge_enabled(void)
{
   return hk_apple9_native_mesh_enabled() && debug_get_option_native_task_bridge();
}

bool
hk_apple9_native_object_enabled(void)
{
   return hk_apple9_native_mesh_enabled() && debug_get_option_native_object();
}

bool
hk_apple9_native_tess_enabled(void)
{
   return hk_apple9_native_mesh_enabled() && debug_get_option_native_tess();
}

bool
hk_apple9_tess_multipatch_enabled(void)
{
   return debug_get_option_tess_multipatch();
}

bool
hk_apple9_native_gs_enabled(void)
{
   return hk_apple9_native_mesh_enabled() && debug_get_option_native_gs();
}
/* Qualified attribute/P1 support belongs to the opt-in native path. These
 * switches remain available for explicit comparisons within that path. */
DEBUG_GET_ONCE_BOOL_OPTION(native_mesh_attributes, "HK_APPLE9_NATIVE_MESH_ATTRIBUTES", true)
DEBUG_GET_ONCE_BOOL_OPTION(native_mesh_primitive_lowering, "HK_APPLE9_NATIVE_MESH_PRIMITIVE_LOWERING", true)
DEBUG_GET_ONCE_OPTION(native_mesh_packed_shapes,
                      "HK_APPLE9_NATIVE_MESH_PACKED_SHAPES", NULL)

static const struct {
   unsigned threads, vertices, primitives;
   const char *name;
} packed_shapes[] = {
#define HK_PACKED_MESH_SHAPE(t, v, p) {t, v, p, "T" #t "V" #v "P" #p},
#include "hk_apple9_packed_mesh_shapes.def"
#undef HK_PACKED_MESH_SHAPE
};
static_assert(ARRAY_SIZE(packed_shapes) <= 64, "packed shape selection mask");

uint64_t
hk_apple9_packed_mesh_shapes_parse(const char *selection)
{
   uint64_t mask = 0;
   if (!selection || !*selection)
      return 0;

   do {
      size_t length = strcspn(selection, ",");
      unsigned i;
      for (i = 0; i < ARRAY_SIZE(packed_shapes); ++i) {
         if (strlen(packed_shapes[i].name) == length &&
             !strncmp(selection, packed_shapes[i].name, length)) {
            mask |= BITFIELD64_BIT(i);
            break;
         }
      }
      /* Reject the whole selection, rather than silently widen or truncate a
       * malformed qualification list. In particular, "1" and "all" fail. */
      if (i == ARRAY_SIZE(packed_shapes))
         return 0;
      selection += length;
      if (!*selection)
         return mask;
   } while (*++selection);
   return 0;
}

bool
hk_apple9_packed_mesh_class_selected(uint64_t selection, unsigned threads,
                                    unsigned vertices, unsigned primitives)
{
   for (unsigned i = 0; i < ARRAY_SIZE(packed_shapes); ++i) {
      if ((selection & BITFIELD64_BIT(i)) &&
          threads == packed_shapes[i].threads &&
          vertices == packed_shapes[i].vertices &&
          primitives == packed_shapes[i].primitives)
         return true;
   }
   return false;
}

bool
hk_apple9_packed_mesh_class_fit(uint64_t selection, unsigned min_threads,
                                unsigned min_vertices, unsigned min_primitives,
                                unsigned *out_threads, unsigned *out_vertices,
                                unsigned *out_primitives)
{
   bool found = false;
   unsigned best_t = UINT_MAX, best_v = UINT_MAX, best_p = UINT_MAX;
   for (unsigned i = 0; i < ARRAY_SIZE(packed_shapes); ++i) {
      if (!(selection & BITFIELD64_BIT(i)))
         continue;
      unsigned t = packed_shapes[i].threads;
      unsigned v = packed_shapes[i].vertices;
      unsigned p = packed_shapes[i].primitives;
      if (t < min_threads || v < min_vertices || p < min_primitives)
         continue;
      if (!found || v < best_v || (v == best_v && p < best_p) ||
          (v == best_v && p == best_p && t < best_t)) {
         found = true;
         best_t = t;
         best_v = v;
         best_p = p;
      }
   }
   if (!found)
      return false;
   if (out_threads)
      *out_threads = best_t;
   if (out_vertices)
      *out_vertices = best_v;
   if (out_primitives)
      *out_primitives = best_p;
   return true;
}

static bool
packed_class_enabled(unsigned threads, unsigned vertices, unsigned primitives)
{
   return hk_apple9_packed_mesh_class_selected(
      hk_apple9_native_mesh_packed_shapes(), threads, vertices, primitives);
}

uint64_t
hk_apple9_native_mesh_packed_shapes(void)
{
   /* An explicit legacy research configuration keeps its original semantics,
    * including HK_APPLE9_NATIVE_MESH=0 as a complete opt-out. When
    * HK_APPLE9_NATIVE_MESH=1 without an explicit shape list, default to the
    * 31 qualified native-index classes (including T32V32P32) so 1-round
    * position-only meshlets route natively without needing an extra override.
    * An explicit shape list alone must not widen the production qualification. */
   if (getenv("HK_APPLE9_NATIVE_MESH")) {
      if (!hk_apple9_native_mesh_enabled())
         return 0;
      const char *selection = debug_get_option_native_mesh_packed_shapes();
      return selection ? hk_apple9_packed_mesh_shapes_parse(selection)
                       : hk_apple9_native_index_shapes();
   }
   return debug_get_option_native_index() ? hk_apple9_native_index_shapes() : 0;
}

uint64_t
hk_apple9_native_index_shapes(void)
{
   static const char names[] =
#define HK_NATIVE_INDEX_SHAPE(t, v, p) ",T" #t "V" #v "P" #p
#include "hk_apple9_native_index_shapes.def"
#undef HK_NATIVE_INDEX_SHAPE
      ;
   return hk_apple9_packed_mesh_shapes_parse(names + 1);
}

bool
hk_apple9_native_index_enabled(const struct hk_physical_device *pdev)
{
   return pdev && agx_has_native_mesh(&pdev->dev) &&
          !pdev->disable_native_index &&
          debug_get_option_native_index() &&
          !getenv("HK_APPLE9_NATIVE_MESH");
}

bool
hk_apple9_native_mesh_available(const struct hk_physical_device *pdev)
{
   return pdev && agx_has_native_mesh(&pdev->dev) &&
          (hk_apple9_native_mesh_enabled() ||
           hk_apple9_native_index_enabled(pdev));
}

bool
hk_apple9_native_mesh_available_device(struct hk_device *dev)
{
   if (!dev || !agx_has_native_mesh(&dev->dev)) {
      if (dev && hk_apple9_native_mesh_enabled()) {
         static bool warned_disabled;
         if (!p_atomic_xchg(&warned_disabled, true))
            fprintf(stderr,
                    "HK_APPLE9_NATIVE_MESH: kernel does not advertise "
                    "DRM_ASAHI_FEATURE_NATIVE_MESH; refusing native mesh submission\n");
      }
      return false;
   }
   return hk_apple9_native_mesh_available(hk_device_physical(dev));
}

bool
hk_apple9_native_object_available(const struct hk_physical_device *pdev)
{
   return hk_apple9_native_object_enabled() && pdev &&
          agx_has_native_mesh(&pdev->dev);
}

bool
hk_apple9_native_object_available_device(struct hk_device *dev)
{
   return hk_apple9_native_object_enabled() &&
          hk_apple9_native_mesh_available_device(dev);
}

uint8_t
hk_apple9_native_stage_policy(const struct hk_physical_device *pdev)
{
   /* Stage qualification and its default decision are independent of native
    * index. An explicit stage selection enables host/device qualification;
    * absence, zero or an unknown selection keeps production GS/TES off. */
   if (!hk_apple9_native_index_enabled(pdev) || pdev->disable_native_stages)
      return 0;
   const char *selection = debug_get_option_native_stages();
   if (!selection || !strcmp(selection, "0"))
      return 0;
   if (!strcmp(selection, "gs"))
      return HK_APPLE9_NATIVE_GS_BIT;
   if (!strcmp(selection, "tes"))
      return HK_APPLE9_NATIVE_TES_BIT;
   if (!strcmp(selection, "gs,tes"))
      return HK_APPLE9_NATIVE_STAGE_BITS;

   static bool warned_invalid;
   if (!p_atomic_xchg(&warned_invalid, true))
      fprintf(stderr, "HK_APPLE9_NATIVE_STAGES: unknown selection '%s'; "
                      "expected 0, gs, tes or gs,tes; stages disabled\n",
              selection);
   return 0;
}

bool
hk_apple9_native_stage_available_device(struct hk_device *dev,
                                        mesa_shader_stage stage)
{
   if (!hk_apple9_native_mesh_available_device(dev))
      return false;
   if (stage == MESA_SHADER_GEOMETRY && hk_apple9_native_gs_enabled())
      return true;
   if (stage == MESA_SHADER_TESS_EVAL && hk_apple9_native_tess_enabled())
      return true;
   unsigned bit = stage == MESA_SHADER_GEOMETRY ? HK_APPLE9_NATIVE_GS_BIT
                : stage == MESA_SHADER_TESS_EVAL ? HK_APPLE9_NATIVE_TES_BIT : 0;
   return (hk_apple9_native_stage_policy(hk_device_physical(dev)) & bit) != 0;
}

bool
hk_apple9_native_stage_class(mesa_shader_stage stage, unsigned threads,
                             unsigned vertices, unsigned primitives)
{
   /* The initial GS/TES contract never inherits the wider index class list.
    * In particular W64 and T16V16P16 cannot enter through a generated stage. */
   /* Packed GS publishes 8 triangles' fixed slots through two qualified
    * index classes (Air 39b7da1: 2.2 vs 9.4 ns of TA per triangle). */
   if (stage == MESA_SHADER_GEOMETRY && threads == 32 &&
       hk_apple9_native_gs_pack_enabled())
      return hk_apple9_native_gs_packed_class(threads, vertices, primitives);
   if (stage == MESA_SHADER_TESS_EVAL && threads == 32 &&
       hk_apple9_native_tes_pack_enabled())
      return vertices == 32 && primitives == 16;
   if (threads != 16)
      return false;
   if (stage == MESA_SHADER_GEOMETRY)
      return (vertices == 3 && primitives == 1) ||
             (vertices == 4 && primitives == 2);
   return stage == MESA_SHADER_TESS_EVAL && vertices == 3 && primitives == 1;
}

bool
hk_apple9_native_mesh_workgroup_eligible(const nir_shader *nir)
{
   unsigned threads = hk_apple9_native_mesh_threads(nir->info.workgroup_size);
   if (!threads || nir->info.workgroup_size_variable ||
       (nir->info.api_subgroup_size && nir->info.api_subgroup_size != 32))
      return false;

   if (nir->info.workgroup_size[0] == threads &&
       nir->info.workgroup_size[1] == 1 && nir->info.workgroup_size[2] == 1)
      return true;

   /* Output resource classes describe physical publication, independently
    * of the application's logical workgroup. The existing P1 lowering masks
    * 1..16 logical lanes onto T16 and serializes up to four architectural
    * subgroups onto T32. Keep the larger-output gate at its qualified shape
    * while this logical P1 range is validated through ordinary Vulkan.
    * Derivative-bearing expansion needs its own geometry-preservation proof.
    */
   return nir->info.stage == MESA_SHADER_MESH &&
          nir->info.mesh.max_vertices_out == 3 &&
          nir->info.mesh.max_primitives_out == 1 &&
          nir->info.derivative_group == DERIVATIVE_GROUP_NONE;
}

bool
hk_apple9_native_mesh_round_counts_eligible(const uint16_t size[3],
                                             unsigned vertices,
                                             unsigned primitives)
{
   /* Research only: declarations beyond one publication round of their
    * natural T16/T32 width. Shapes that fit one round keep the class path.
    * Rounds are qualified at T32 only (Air 2026-10-24: 16-entry rounds at T16
    * over-count primitives), so these shapes always launch at T32 and 1..16
    * API invocations run masked. */
   unsigned threads = hk_apple9_native_mesh_threads(size);
   return hk_apple9_native_mesh_enabled() && threads && vertices &&
          vertices <= 256 && primitives && primitives <= 256 &&
          (vertices > threads || DIV_ROUND_UP(3 * primitives, 4) > threads);
}

static bool
model_counts_eligible(const uint16_t size[3], unsigned vertices,
                      unsigned primitives)
{
   return hk_apple9_native_mesh_enabled() && hk_apple9_native_mesh_threads(size) &&
          vertices <= 256 && primitives <= 256;
}

bool
hk_apple9_native_mesh_model_counts_eligible(const uint16_t size[3],
                                          unsigned vertices,
                                          unsigned primitives)
{
   /* Research: any T16/T32 declaration the publication model covers, launched
    * at T32. V3/P1 keeps the P1 path, which also lowers primitive outputs. */
   return model_counts_eligible(size, vertices, primitives) &&
          !(vertices == 3 && primitives == 1);
}

bool
hk_apple9_native_mesh_round_shape_eligible_ex(const nir_shader *nir,
                                              bool allow_task_payload)
{
   bool points_or_lines = nir->info.mesh.primitive_type == MESA_PRIM_POINTS ||
                          nir->info.mesh.primitive_type == MESA_PRIM_LINES;
   bool empty_output = !nir->info.mesh.max_vertices_out ||
                       !nir->info.mesh.max_primitives_out;
   bool payload_ok = allow_task_payload
                        ? nir->info.task_payload_size <=
                             AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES
                        : !nir->info.task_payload_size;
   return nir->info.stage == MESA_SHADER_MESH && payload_ok &&
          (points_or_lines || nir->info.mesh.primitive_type == MESA_PRIM_TRIANGLES) &&
          !nir->info.workgroup_size_variable &&
          (!nir->info.api_subgroup_size || nir->info.api_subgroup_size == 32) &&
          nir->info.derivative_group == DERIVATIVE_GROUP_NONE &&
          (!(nir->info.per_primitive_outputs &
             ~(VARYING_BIT_PRIMITIVE_INDICES | VARYING_BIT_CULL_PRIMITIVE)) ||
           (hk_apple9_native_mesh_primitive_lowering_enabled() &&
            (!(nir->info.per_primitive_outputs &
               (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)) ||
             nir->info.mesh.max_vertices_out + nir->info.mesh.max_primitives_out <= 256))) &&
          model_counts_eligible(
             nir->info.workgroup_size, nir->info.mesh.max_vertices_out,
             nir->info.mesh.max_primitives_out) &&
          (points_or_lines || nir->info.mesh.max_vertices_out != 3 ||
           nir->info.mesh.max_primitives_out != 1) &&
          /* Within one round, position-only shapes stay under the explicit
           * class list (T16V16P16 is deliberately excluded); the model takes
           * only the outputs that path cannot carry. */
          (points_or_lines || empty_output || allow_task_payload ||
           nir->info.clip_distance_array_size ||
           nir->info.cull_distance_array_size ||
           hk_apple9_native_mesh_round_counts_eligible(
              nir->info.workgroup_size, nir->info.mesh.max_vertices_out,
              nir->info.mesh.max_primitives_out) ||
           (nir->info.outputs_written &
            ~(VARYING_BIT_POS | VARYING_BIT_PRIMITIVE_INDICES |
              VARYING_BIT_PRIMITIVE_COUNT | VARYING_BIT_PSIZ)));
}

bool
hk_apple9_native_mesh_round_shape_eligible(const nir_shader *nir)
{
   return hk_apple9_native_mesh_round_shape_eligible_ex(nir, false);
}

bool
hk_apple9_native_mesh_packed_shape_eligible(const nir_shader *nir)
{
   unsigned threads = hk_apple9_native_mesh_threads(nir->info.workgroup_size);
   /* Match the qualified class, not every shape satisfying ceil(3P/4)<=W.
    * Larger output classes retain W x 1 x 1. P1 logical expansion and
    * serialization do not change the physical output allocation. */
   return nir->info.stage == MESA_SHADER_MESH &&
          nir->info.mesh.primitive_type == MESA_PRIM_TRIANGLES &&
          !nir->info.task_payload_size && !nir->info.shared_size &&
          !nir->info.clip_distance_array_size &&
          !nir->info.cull_distance_array_size &&
          hk_apple9_native_mesh_workgroup_eligible(nir) &&
          !(nir->info.outputs_written &
            ~(VARYING_BIT_POS | VARYING_BIT_PRIMITIVE_INDICES)) &&
          !(nir->info.per_primitive_outputs & ~VARYING_BIT_PRIMITIVE_INDICES) &&
          packed_class_enabled(threads, nir->info.mesh.max_vertices_out,
                                nir->info.mesh.max_primitives_out);
}

bool
hk_apple9_native_mesh_attributes_enabled(void)
{
   return debug_get_option_native_mesh_attributes();
}

bool
hk_apple9_native_mesh_enabled(void)
{
   return debug_get_option_native_mesh();
}

bool
hk_apple9_native_mesh_primitive_lowering_enabled(void)
{
   return hk_apple9_native_mesh_enabled() &&
          hk_apple9_native_mesh_attributes_enabled() &&
          debug_get_option_native_mesh_primitive_lowering();
}

bool
hk_apple9_native_mesh_grid_valid(const uint32_t groups[3])
{
   if (!groups)
      return false;

   unsigned total = 1;
   for (unsigned i = 0; i < 3; ++i) {
      if (!groups[i] || groups[i] > HK_APPLE9_NATIVE_MAX_GROUP_COUNT ||
          groups[i] > HK_APPLE9_NATIVE_MAX_GROUP_TOTAL / total)
         return false;
      total *= groups[i];
   }
   return true;
}

bool
hk_apple9_native_object_grid_valid(const uint32_t groups[3])
{
   if (!groups)
      return false;

   unsigned total = 1;
   for (unsigned i = 0; i < 3; ++i) {
      if (!groups[i] || groups[i] > HK_APPLE9_NATIVE_MAX_GROUP_COUNT ||
          groups[i] > AGX_NATIVE_OBJECT_MAX_GROUPS / total)
         return false;
      total *= groups[i];
   }
   return true;
}

static bool
logical_size_valid(const uint16_t size[3], unsigned limit)
{
   unsigned total = 1;
   for (unsigned i = 0; i < 3; ++i) {
      if (!size[i] || size[i] > limit / total)
         return false;
      total *= size[i];
   }
   return true;
}

unsigned
hk_apple9_native_mesh_threads(const uint16_t local_size[3])
{
   if (!local_size ||
       !logical_size_valid(local_size, AGX_APPLE9_NATIVE_MAX_INVOCATIONS))
      return 0;
   return logical_size_valid(local_size, AGX_APPLE9_NATIVE_THREADS)
             ? AGX_APPLE9_NATIVE_THREADS : AGX_APPLE9_NATIVE_SERIAL_THREADS;
}

static bool
local_allocation_valid(const struct agx_shader_info *code,
                       const struct agx_apple9_mesh_body_info *body,
                       enum hk_apple9_native_stage stage)
{
   unsigned output = body->layout.local_size_B;
   if (output > AGX_APPLE9_MAX_SHARED_BYTES ||
       body->shared_size_B > AGX_APPLE9_MAX_SHARED_BYTES)
      return false;
   unsigned offset = 0;
   if (body->shared_size_B) {
      offset = stage == HK_APPLE9_NATIVE_OBJECT
                  ? ALIGN_POT(body->key.grid_offset_B + 16, 16)
                  : ALIGN_POT(output, 16);
   }
   unsigned shared = ALIGN_POT(body->shared_size_B, 4);
   if (offset > AGX_APPLE9_MAX_SHARED_BYTES ||
       shared > AGX_APPLE9_MAX_SHARED_BYTES - offset)
      return false;
   unsigned total = body->shared_size_B ? offset + shared : output;
   if (stage == HK_APPLE9_NATIVE_OBJECT &&
       total > AGX_APPLE9_MAX_SHARED_BYTES - HK_APPLE9_NATIVE_GRID_ROOT)
      return false;
   return body->shared_offset_B == offset &&
          body->local_allocation_B == total &&
          code->local_size == (body->shared_size_B ? total : 0);
}

bool
hk_apple9_native_shader_valid(const struct agx_shader_info *code,
                               const struct agx_apple9_mesh_body_info *body,
                               enum hk_apple9_native_stage stage)
{
   if (!code || !body || stage == HK_APPLE9_NATIVE_NONE ||
       stage > HK_APPLE9_NATIVE_MESH || !code->apple9_body_only ||
       !code->binary_size || code->scratch_size > UINT16_MAX ||
       code->workgroup_size[1] != 1 || code->workgroup_size[2] != 1 ||
       body->requires_mesh_completion || body->requires_object_completion ||
       body->argument_uniform_words != AGX_APPLE9_MESH_ARGUMENT_WORDS)
      return false;
   const struct agx_apple9_mesh_key *k = &body->key;
   const struct agx_apple9_mesh_key expected = AGX_APPLE9_MESH_KEY;
   if (k->reserved_uniform_words != expected.reserved_uniform_words ||
       k->output_root != expected.output_root ||
       k->primitive_count_bits != expected.primitive_count_bits ||
       k->payload_uniform != expected.payload_uniform ||
       k->grid_root != expected.grid_root || k->grid_offset_B ||
       (k->payload_data_offset_B && k->payload_data_offset_B != 16) ||
       code->workgroup_size[0] != k->physical_threads ||
       !local_allocation_valid(code, body, stage) ||
       body->task_payload_size_B > AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES ||
       (body->task_payload_stride_B & 15) ||
       body->task_payload_stride_B < ALIGN_POT(body->task_payload_size_B, 16) ||
       body->task_payload_stride_B > AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES ||
       ((k->hw_payload || k->payload_data_offset_B) &&
        agx_apple9_task_payload_alloc_bytes(body) >
           AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES) ||
       code->apple9_writes_point_size != body->writes_point_size ||
       code->writes_layer_viewport != body->writes_layer_viewport ||
       code->apple9_clip_distance_count != body->clip_distances ||
       body->clip_distances > 8)
      return false;
   if (stage == HK_APPLE9_NATIVE_OBJECT) {
      unsigned logical_limit =
         k->physical_threads == AGX_APPLE9_NATIVE_THREADS
            ? AGX_APPLE9_NATIVE_THREADS
            : k->physical_threads == AGX_APPLE9_NATIVE_SERIAL_THREADS
                 ? AGX_APPLE9_NATIVE_MAX_INVOCATIONS : 0;
      if (!logical_limit ||
          !logical_size_valid(body->logical_size, logical_limit))
         return false;
      if (k->hw_payload && !hk_apple9_native_mesh_enabled())
         return false;
      return !body->layout.local_size_B && !body->reads_native_payload &&
             !body->reads_child_grid;
   }
   if (body->writes_child_grid || body->cond_render_guard ||
       ((body->task_payload_size_B || body->reads_native_payload ||
         body->reads_child_grid || k->hw_payload) &&
        !hk_apple9_native_mesh_enabled()) ||
       (body->reads_child_grid && !body->reads_native_payload))
      return false;
   const struct agx_apple9_mesh_layout *l = &body->layout;
   if (body->primitive_vertices) {
      if (!body->publication_rounds ||
          (!body->original_max_vertices && !body->empty_output) ||
          body->original_max_vertices + l->max_primitives != l->max_vertices ||
          body->primitive_broadcast ||
          (body->primitive_vertices &
           ~(VARYING_BIT_PRIMITIVE_ID | VARYING_BIT_LAYER |
             VARYING_BIT_VIEWPORT |
             BITFIELD64_RANGE(VARYING_SLOT_VAR0, 32))))
         return false;
      /* VARYING_SLOT_LAYER is packed into the rasterizer-only Layer/Viewport
       * word rather than linked as a varying; ViewportIndex is linked flat. */
      u_foreach_bit64(slot, body->primitive_vertices & ~VARYING_BIT_LAYER) {
         if (!code->apple9_varyings.mask[slot] ||
             code->apple9_varyings.group[slot] !=
                agx_apple9_varying_group(body->primitive_vertices, 0, slot))
            return false;
      }
   } else if (body->original_max_vertices) {
      return false;
   }
   if (body->cull_primitive &&
       (!body->publication_rounds || (body->cull_primitive_B & 3) ||
        body->cull_primitive_B > body->shared_size_B ||
        l->max_primitives > (body->shared_size_B - body->cull_primitive_B) / 4))
      return false;
   /* Compiled layouts must always carry nonzero capacities (empty_output bodies
    * preserve nonzero declared axes and clamp only zero axes to 1). */
   if (!l->max_vertices || !l->max_primitives)
      return false;
   /* The lowering flag binds the binary to this path: a class binary with
    * stale metadata cannot pass as a masked T32 round binary, or vice versa. */
   if (body->publication_rounds
          ? !model_counts_eligible(body->logical_size, l->max_vertices,
                                   l->max_primitives) ||
               (!body->empty_output && l->indices_per_primitive == 3 &&
                l->max_vertices == 3 && l->max_primitives == 1)
          : hk_apple9_native_mesh_round_counts_eligible(body->logical_size,
                                                         l->max_vertices,
                                                         l->max_primitives))
      return false;
   if (body->empty_output && !body->publication_rounds)
      return false;
   if (body->publication_rounds) {
      unsigned count_B = ALIGN_POT(l->indices_per_primitive * l->max_primitives, 16);
      unsigned position_B = count_B + 16;
      unsigned pitch_B = ALIGN_POT(l->max_vertices, 4) * 4;
      unsigned non_varying = 4 + body->writes_point_size +
                             body->writes_layer_viewport + body->clip_distances;
      unsigned link = l->primitive_components != 0;
      unsigned n = l->vertex_components + link;
      return k->physical_threads == AGX_APPLE9_NATIVE_SERIAL_THREADS &&
             !body->primitive_broadcast &&
             (l->indices_per_primitive >= 1 && l->indices_per_primitive <= 3) &&
             body->writes_point_size == (l->indices_per_primitive == 1) &&
             l->vertex_components >= non_varying &&
             n <= 4 + AGX_APPLE9_MAX_VARYING_COMPONENTS &&
             code->apple9_varyings.count == l->vertex_components - non_varying &&
             l->primitive_components <= 128 &&
             l->primitive_stride_B == l->primitive_components * 4 &&
             code->apple9_primitive_components == l->primitive_components &&
             !l->culling &&
             l->primitive_count_B == count_B && l->vertex_count_B == count_B + 4 &&
             l->cull_B == position_B && l->position_B == position_B &&
             l->vertex_pitch_B == pitch_B &&
             l->local_size_B == position_B + n * pitch_B;
   }
  unsigned logical_limit =
      k->physical_threads == AGX_APPLE9_NATIVE_THREADS
         ? AGX_APPLE9_NATIVE_THREADS
         : k->physical_threads == AGX_APPLE9_NATIVE_SERIAL_THREADS
              ? AGX_APPLE9_NATIVE_MAX_INVOCATIONS : 0;
   if (!logical_limit || !logical_size_valid(body->logical_size, logical_limit))
      return false;
   if (hk_apple9_native_mesh_threads(body->logical_size) != k->physical_threads)
      return false;
   /* The default policy also checks the exact P1 declaration at upload;
    * a research P1 shader binary must not bypass the production scope. */
   if (l->max_vertices != 3 || l->max_primitives != 1 ||
       !hk_apple9_native_mesh_enabled()) {
      unsigned count_B = ALIGN_POT(3 * l->max_primitives, 16);
      unsigned position_B = count_B + 16;
      unsigned pitch_B = ALIGN_POT(l->max_vertices, 4) * 4;
      return packed_class_enabled(k->physical_threads, l->max_vertices,
                                   l->max_primitives) &&
             ((l->max_vertices == 3 && l->max_primitives == 1) ||
              (body->logical_size[0] == k->physical_threads &&
               body->logical_size[1] == 1 && body->logical_size[2] == 1)) &&
             !body->shared_size_B && !body->primitive_broadcast &&
             !body->writes_point_size && !body->writes_layer_viewport &&
             l->indices_per_primitive == 3 && l->vertex_components == 4 &&
             !code->apple9_varyings.count && !l->primitive_components &&
             !l->primitive_stride_B && !l->culling &&
             l->primitive_count_B == count_B &&
             l->vertex_count_B == count_B + 4 && l->cull_B == position_B &&
             l->position_B == position_B && l->vertex_pitch_B == pitch_B &&
             l->local_size_B == position_B + 4 * pitch_B;
   }
   unsigned non_varying = 4 + body->writes_layer_viewport + body->clip_distances;
   unsigned link = l->primitive_components != 0;
   unsigned n = l->vertex_components + link;
   return l->max_vertices == 3 && l->max_primitives == 1 &&
          l->indices_per_primitive == 3 && !body->writes_point_size &&
          l->vertex_components >= non_varying &&
          n <= 4 + AGX_APPLE9_MAX_VARYING_COMPONENTS &&
          code->apple9_varyings.count == l->vertex_components - non_varying &&
          l->primitive_components <= 128 &&
          l->primitive_stride_B == l->primitive_components * 4 &&
          code->apple9_primitive_components == l->primitive_components &&
          !l->culling &&
          l->local_size_B == 32 + 16 * n && l->position_B == 32 &&
          l->vertex_pitch_B == 16;
}

bool
hk_apple9_native_launch_parameters(
   struct agx_apple9_launch_parameters *out,
   const struct agx_shader_info *code,
   const struct agx_apple9_mesh_body_info *body,
   enum hk_apple9_native_stage stage, uint64_t shader_base,
   uint64_t code_address)
{
   if (!out || !hk_apple9_native_shader_valid(code, body, stage) ||
       code_address < shader_base || code_address - shader_base > UINT32_MAX ||
       (code_address & 1) ||
       code->apple9_preamble_size > AGX_APPLE9_MAX_GRAPHICS_PREAMBLE_BYTES ||
       code->apple9_preamble_offset > code->binary_size ||
       code->apple9_preamble_size >
          code->binary_size - code->apple9_preamble_offset)
      return false;
   /* Native frame backing is an entry/call requirement (object 16, mesh 64);
    * expand frame_extent_a for returned atomics and both extents for spills. */
   unsigned frame = stage == HK_APPLE9_NATIVE_OBJECT ? 16 : 64;
   unsigned scratch = code->scratch_size;
   unsigned atomic = code->apple9_atomic_frame_size;
   *out = (struct agx_apple9_launch_parameters){
      .shader_base = shader_base,
      .entry_offset = code_address - shader_base,
      .publication_count = code->apple9_publication_count,
      .frame_extent_a = MAX2(frame, MAX2(scratch, atomic)),
      .frame_extent_b = MAX2(frame, scratch),
      .threadgroup_memory_bytes = stage == HK_APPLE9_NATIVE_OBJECT
                                    ? (uint32_t)hk_apple9_native_object_tg_memory_bytes(body)
                                    : util_next_power_of_two(MAX2(
                                         HK_APPLE9_NATIVE_LOCAL_BYTES,
                                         body->local_allocation_B)),
      .preamble_address = code->apple9_preamble_size
                             ? code_address + code->apple9_preamble_offset : 0,
   };
   return true;
}

bool
hk_apple9_mesh_command_build_ex(void *out, size_t capacity,
                                const struct agx_apple9_render_pipeline *p,
                                const uint32_t state[AGX_APPLE9_MESH_STATE_WORDS],
                                const uint32_t groups[3],
                                const uint32_t object_local_size[3], bool enable,
                                bool multi_parent)
{
   size_t bytes;
   return hk_apple9_mesh_command_build_delta_ex(
             out, capacity, p, state, groups, object_local_size, enable,
             multi_parent, NULL, NULL, &bytes) &&
          bytes == HK_APPLE9_MESH_COMMAND_BYTES;
}

bool
hk_apple9_mesh_command_build(void *out, size_t capacity,
                             const struct agx_apple9_render_pipeline *p,
                             const uint32_t state[AGX_APPLE9_MESH_STATE_WORDS],
                             const uint32_t groups[3],
                             const uint32_t object_local_size[3], bool enable)
{
   return hk_apple9_mesh_command_build_ex(out, capacity, p, state, groups,
                                          object_local_size, enable, false);
}

/* The PPP state blocks of a record, in update-chain order: byte offset and
 * length in words. The viewport block may move and grow (several viewports). */
static unsigned
hk_apple9_ppp_blocks(const struct agx_apple9_render_pipeline *p,
                     uint16_t offset[9], uint8_t words[9])
{
   static const uint16_t offsets[] = {0, 0x40, 0x5c, 0x70, 0x8c, 0xc0, 0xa0, 0xac, 0xf0};
   static const uint8_t lengths[] = {5, 7, 5, 7, 5, 10, 3, 2, 2};
   for (unsigned i = 0; i < 9; ++i) {
      offset[i] = offsets[i];
      words[i] = lengths[i];
   }
   if (p->ppp_viewport_words)
      words[5] = p->ppp_viewport_words;
   if (p->ppp_viewport_offset)
      offset[5] = p->ppp_viewport_offset;
   return 9;
}

static bool
hk_apple9_ppp_viewport_valid(const struct agx_apple9_render_pipeline *p)
{
   if (p->ppp_viewport_words > 255 || (p->ppp_viewport_offset & 3))
      return false;
   const uint32_t vp_off = p->ppp_viewport_offset ? p->ppp_viewport_offset : 0xc0u;
   const uint32_t vp_words = p->ppp_viewport_words ? p->ppp_viewport_words : 10u;
   return vp_off <= AGX_APPLE9_PPP_RECORD_MAX &&
          vp_words * 4u <= AGX_APPLE9_PPP_RECORD_MAX - vp_off;
}

/* As hk_apple9_mesh_command_build_ex, but when the previous native block of the
 * same render left PPP state `previous` (CPU bytes of its record), update only
 * the blocks whose bytes changed, always including the first (its header):
 * PPP state persists across a render's blocks, and Metal's second block of a
 * render updates one block (Air D2 capture). *bytes is the block length. */
bool
hk_apple9_mesh_command_build_delta_ex(void *out, size_t capacity,
                                      const struct agx_apple9_render_pipeline *p,
                                      const uint32_t state[AGX_APPLE9_MESH_STATE_WORDS],
                                      const uint32_t groups[3],
                                      const uint32_t object_local_size[3],
                                      bool enable, bool multi_parent,
                                      const uint8_t *previous,
                                      const uint8_t *record, size_t *bytes)
{
   if (!enable || !out || !p || !state || !groups || !object_local_size ||
       !bytes || capacity < HK_APPLE9_MESH_COMMAND_BYTES ||
       object_local_size[1] != 1 || object_local_size[2] != 1 ||
       p->primitive > 0xf || (p->ppp & 3) ||
       p->ppp > UINT32_MAX - AGX_APPLE9_PPP_RECORD_MAX ||
       !hk_apple9_ppp_viewport_valid(p))
      return false;
   if (multi_parent) {
      if (!hk_apple9_native_object_grid_valid(groups) ||
          (object_local_size[0] != AGX_APPLE9_NATIVE_THREADS &&
           object_local_size[0] != AGX_APPLE9_NATIVE_SERIAL_THREADS))
         return false;
   } else {
      if (groups[0] != 1 || groups[1] != 1 || groups[2] != 1 ||
          object_local_size[0] != AGX_APPLE9_NATIVE_THREADS)
         return false;
   }
   uint32_t words[HK_APPLE9_MESH_COMMAND_BYTES / 4];
   memcpy(words, state, AGX_APPLE9_MESH_STATE_WORDS * 4);
   unsigned at = AGX_APPLE9_MESH_STATE_WORDS;
   /* Each update names a block; the word before it carries its length. */
   uint16_t offset[9];
   uint8_t length[9];
   unsigned blocks = hk_apple9_ppp_blocks(p, offset, length);
   for (unsigned i = 0; i < blocks; ++i) {
      if (previous && record && i &&
          (i != 5 || (offset[i] == 0xc0 && length[i] == 10)) &&
          !memcmp(previous + offset[i], record + offset[i], length[i] * 4u))
         continue;
      words[at++] = length[i] << 8;
      words[at++] = p->ppp + offset[i];
   }
   words[at++] = 0x70000000 | (p->primitive << 8);
   /* The dispatch tail carries total threads, then local threads. The mesh
    * state count is independent of object entry participation. Launch the
    * compiler's physical workgroup so ordinary mask pops can reconverge all
    * completion lanes, even when only API lane zero runs the taskless body. */
   for (unsigned i = 0; i < 3; ++i)
      words[at++] = groups[i] * object_local_size[i];
   for (unsigned i = 0; i < 3; ++i)
      words[at++] = object_local_size[i];
   words[at++] = 0xc0000000;
   assert(at <= ARRAY_SIZE(words));
   memcpy(out, words, at * 4);
   *bytes = at * 4;
   return true;
}

bool
hk_apple9_mesh_command_build_delta(void *out, size_t capacity,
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

/* Native 6-word VDM indirect OBJECT+MESH dispatch packet (0x72000600):
 * [0x70000000 | BIT(25) | (prim << 8)] [addr_hi] [addr_lo] [tpx] [tpy] [tpz]
 * pointing directly at {uint32_t x, y, z} with zero CDM compute pre-pass. */
bool
hk_apple9_mesh_command_build_indirect_delta(
   void *out, size_t capacity, const struct agx_apple9_render_pipeline *p,
   const uint32_t state[AGX_APPLE9_MESH_STATE_WORDS], uint64_t indirect_addr,
   const uint32_t object_local_size[3], bool enable,
   const uint8_t *previous, const uint8_t *record, size_t *bytes)
{
   if (!enable || !out || !p || !state || !indirect_addr || (indirect_addr & 3) ||
       !object_local_size || !bytes ||
       capacity < HK_APPLE9_MESH_INDIRECT_COMMAND_BYTES ||
       (object_local_size[0] != AGX_APPLE9_NATIVE_THREADS &&
        object_local_size[0] != AGX_APPLE9_NATIVE_SERIAL_THREADS) ||
       object_local_size[1] != 1 || object_local_size[2] != 1 ||
       p->primitive > 0xf || (p->ppp & 3) ||
       p->ppp > UINT32_MAX - AGX_APPLE9_PPP_RECORD_MAX ||
       !hk_apple9_ppp_viewport_valid(p))
      return false;

   uint32_t words[HK_APPLE9_MESH_INDIRECT_COMMAND_BYTES / 4];
   memcpy(words, state, AGX_APPLE9_MESH_STATE_WORDS * 4);
   unsigned at = AGX_APPLE9_MESH_STATE_WORDS;
   uint16_t offset[9];
   uint8_t length[9];
   unsigned blocks = hk_apple9_ppp_blocks(p, offset, length);
   for (unsigned i = 0; i < blocks; ++i) {
      if (previous && record && i &&
          (i != 5 || (offset[i] == 0xc0 && length[i] == 10)) &&
          !memcmp(previous + offset[i], record + offset[i], length[i] * 4u))
         continue;
      words[at++] = length[i] << 8;
      words[at++] = p->ppp + offset[i];
   }
   words[at++] = 0x72000000u | (p->primitive << 8);
   words[at++] = (uint32_t)(indirect_addr >> 32);
   words[at++] = (uint32_t)indirect_addr;
   for (unsigned i = 0; i < 3; ++i)
      words[at++] = object_local_size[i];
   words[at++] = 0xc0000000u;
   assert(at <= ARRAY_SIZE(words));
   memcpy(out, words, at * 4);
   *bytes = at * 4;
   return true;
}

bool
hk_apple9_mesh_command_build_indirect(
   void *out, size_t capacity,
   const struct agx_apple9_render_pipeline *pipeline,
   const uint32_t state[AGX_APPLE9_MESH_STATE_WORDS], uint64_t indirect_addr,
   const uint32_t object_local_size[3], bool enable)
{
   size_t bytes;
   return hk_apple9_mesh_command_build_indirect_delta(
             out, capacity, pipeline, state, indirect_addr, object_local_size,
             enable, NULL, NULL, &bytes) &&
          bytes == HK_APPLE9_MESH_INDIRECT_COMMAND_BYTES;
}
