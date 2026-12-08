/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_compile_apple9_internal.h"
#include "agx_compile.h"
#include "gravity/debug.h"
#include "gravity/lib/agx_abi.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct apple9_emitter {
   struct util_dynarray bytes;
   unsigned instructions;
};

/* The backend proved a compute program has no observable effect: callers
 * may run nothing for it instead of failing the pipeline. */
const char agx_apple9_compute_without_effects[] =
   "Apple9 compute program has no stores or other side effects";

static bool
apple9_emit_packed(struct apple9_emitter *emitter,
                   const struct agx_apple9_packed_instruction *packed);

static bool
apple9_emit(struct apple9_emitter *emitter, unsigned length,
            const uint8_t *encoded)
{
   void *dst = util_dynarray_grow_bytes(&emitter->bytes, 1, length);
   if (!dst)
      return false;
   memcpy(dst, encoded, length);
   emitter->instructions++;
   return true;
}

static bool
apple9_emit_stop(struct apple9_emitter *emitter)
{
   const uint8_t encoded[4] = {0x0e, 0, 0, 0};
   return apple9_emit(emitter, sizeof(encoded), encoded);
}


static bool
apple9_emit_packed(struct apple9_emitter *emitter,
                   const struct agx_apple9_packed_instruction *packed)
{
   if (packed->length == 0 || packed->length > sizeof(packed->bytes))
      return false;
   return apple9_emit(emitter, packed->length, packed->bytes);
}

static int
apple9_compare_buffer_resource(const void *a_, const void *b_)
{
   const struct apple9_buffer_resource *a = a_;
   const struct apple9_buffer_resource *b = b_;
   /* Preserve the original ABI ordering: read-only inputs first, writable
    * resources last.  Existing one-output programs therefore remain
    * byte-identical, while multiple outputs receive deterministic arguments. */
   if (a->write != b->write)
      return (int)a->write - (int)b->write;
   if (a->kind != b->kind)
      return (int)a->kind - (int)b->kind;
   return (int)b->binding - (int)a->binding;
}

static struct apple9_buffer_resource *
apple9_find_buffer_resource(struct apple9_buffer_map *map,
                            enum agx_apple9_compute_resource_kind kind,
                            uint32_t binding)
{
   for (unsigned i = 0; i < map->count; ++i) {
      if (map->resource[i].kind == kind && map->resource[i].binding == binding)
         return &map->resource[i];
   }
   return NULL;
}

static bool
apple9_is_ssbo_atomic(nir_intrinsic_op op)
{
   return op == nir_intrinsic_ssbo_atomic ||
          op == nir_intrinsic_ssbo_atomic_swap;
}

static bool
apple9_is_global_atomic(nir_intrinsic_op op)
{
   return op == nir_intrinsic_global_atomic_2x32 ||
          op == nir_intrinsic_global_atomic_swap_2x32;
}

bool
apple9_is_buffer_atomic(nir_intrinsic_op op)
{
   return apple9_is_ssbo_atomic(op) || apple9_is_global_atomic(op);
}

/* Collect semantic API bindings before selecting a package.  The native
 * launch programs publish a compact pointer table; read/write ownership is
 * host-side scheduling state, not a distinct pointer encoding. */
bool
apple9_collect_buffer_map(nir_shader *nir, struct apple9_buffer_map *map,
                          bool allow_abi_return, const char **reason)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_local_apple9_agx ||
             intr->intrinsic == nir_intrinsic_store_local_apple9_agx ||
             intr->intrinsic == nir_intrinsic_launch_mesh_workgroups_apple9_agx)
            map->native_root_words =
               MAX2(map->native_root_words,
                    ALIGN_POT(2 * nir_intrinsic_base(intr) + 2, 4));
         if (intr->intrinsic == nir_intrinsic_load_native_pointer_apple9_agx)
            map->native_root_words =
               MAX2(map->native_root_words,
                    ALIGN_POT(nir_intrinsic_base(intr) + 2, 4));
         map->writes_global |= intr->intrinsic == nir_intrinsic_store_global_2x32 ||
                               apple9_is_global_atomic(intr->intrinsic) ||
                               intr->intrinsic == nir_intrinsic_image_store_apple9_agx;
         if (intr->intrinsic != nir_intrinsic_load_ssbo &&
             intr->intrinsic != nir_intrinsic_load_ubo &&
             intr->intrinsic != nir_intrinsic_store_ssbo &&
             !apple9_is_ssbo_atomic(intr->intrinsic))
            continue;

         const bool store = intr->intrinsic == nir_intrinsic_store_ssbo;
         const bool atomic = apple9_is_ssbo_atomic(intr->intrinsic);
         nir_def *binding_def = store ? intr->src[1].ssa : intr->src[0].ssa;
         uint32_t binding;
         if (!apple9_const_u32(nir_get_scalar(binding_def, 0), &binding) ||
             binding > UINT8_MAX) {
            *reason = "Apple9 buffer compiler requires constant bindings";
            return false;
         }

         enum agx_apple9_compute_resource_kind kind =
            !store && intr->intrinsic == nir_intrinsic_load_ubo
               ? AGX_APPLE9_COMPUTE_RESOURCE_UBO
               : AGX_APPLE9_COMPUTE_RESOURCE_SSBO;
         struct apple9_buffer_resource *resource =
            apple9_find_buffer_resource(map, kind, binding);
         if (resource == NULL) {
            if (map->count == ARRAY_SIZE(map->resource)) {
               *reason = "Apple9 buffer resource capacity exceeded";
               return false;
            }
            resource = &map->resource[map->count++];
            *resource = (struct apple9_buffer_resource){
               .kind = kind,
               .binding = binding,
            };
         }
         resource->read |= !store;
         resource->write |= store || atomic;
      }
   }

   bool has_store = map->writes_global;
   for (unsigned i = 0; i < map->count; ++i)
      has_store |= map->resource[i].write;
   if (!has_store && !allow_abi_return && nir->info.stage == MESA_SHADER_COMPUTE) {
      *reason = agx_apple9_compute_without_effects;
      return false;
   }

   if (map->count > map->reserved_count) {
      qsort(&map->resource[map->reserved_count],
            map->count - map->reserved_count, sizeof(map->resource[0]),
            apple9_compare_buffer_resource);
   }
   if (nir->info.shared_size) {
      if ((nir->info.stage != MESA_SHADER_COMPUTE &&
           nir->info.stage != MESA_SHADER_TASK &&
           nir->info.stage != MESA_SHADER_MESH) ||
          nir->info.shared_size > AGX_APPLE9_MAX_SHARED_BYTES ||
          map->count == AGX_APPLE9_COMPUTE_MAX_RESOURCES) {
         *reason = "Apple9 shared memory exceeds the supported compute allocation";
         return false;
      }
      /* Shared storage is local to a workgroup. Its root participates in the
       * argument ABI but carries no external-buffer hazard or API binding. */
      map->resource[map->count++] = (struct apple9_buffer_resource){
         .kind = AGX_APPLE9_COMPUTE_RESOURCE_SHARED,
      };
   }
   map->descriptor_tables = map->force_descriptor_tables ||
      nir->info.stage != MESA_SHADER_COMPUTE ||
      map->count > AGX_APPLE9_COMPUTE_DIRECT_MAX_RESOURCES;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block)
         map->descriptor_tables |= instr->type == nir_instr_type_tex ||
            (instr->type == nir_instr_type_intrinsic &&
             (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_image_store_apple9_agx ||
              nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_image_load_apple9_agx));
   }
   for (unsigned i = 0; i < map->count; ++i) {
      if (map->resource[i].read)
         map->read_mask |= BITFIELD_BIT(i);
      if (map->resource[i].write)
         map->write_mask |= BITFIELD_BIT(i);
   }
   return true;
}

static unsigned
apple9_buffer_argument(const struct apple9_buffer_map *map,
                       enum agx_apple9_compute_resource_kind kind,
                       uint32_t binding)
{
   for (unsigned i = 0; i < map->count; ++i) {
      if (map->resource[i].kind == kind && map->resource[i].binding == binding)
         return i;
   }
   return UINT_MAX;
}

bool
apple9_atomic_op(nir_atomic_op op, enum agx_apple9_atomic_op *out)
{
   static const struct {
      nir_atomic_op nir;
      enum agx_apple9_atomic_op a9;
   } map[] = {
      {nir_atomic_op_iadd,    AGX_APPLE9_ATOMIC_ADD},
      {nir_atomic_op_isub,    AGX_APPLE9_ATOMIC_SUB},
      {nir_atomic_op_imin,    AGX_APPLE9_ATOMIC_SMIN},
      {nir_atomic_op_umin,    AGX_APPLE9_ATOMIC_UMIN},
      {nir_atomic_op_imax,    AGX_APPLE9_ATOMIC_SMAX},
      {nir_atomic_op_umax,    AGX_APPLE9_ATOMIC_UMAX},
      {nir_atomic_op_iand,    AGX_APPLE9_ATOMIC_AND},
      {nir_atomic_op_ior,     AGX_APPLE9_ATOMIC_OR},
      {nir_atomic_op_ixor,    AGX_APPLE9_ATOMIC_XOR},
      {nir_atomic_op_xchg,    AGX_APPLE9_ATOMIC_XCHG},
      {nir_atomic_op_fadd,    AGX_APPLE9_ATOMIC_FADD},
      {nir_atomic_op_cmpxchg, AGX_APPLE9_ATOMIC_CMPXCHG},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(map); ++i) {
      if (map[i].nir == op) {
         *out = map[i].a9;
         return true;
      }
   }
   return false;
}

/* Resource count selects package layout, never shader semantics. */
static bool
apple9_find_buffer_dag(nir_shader *nir, const struct apple9_buffer_map *map,
                       bool allow_abi_return, struct util_dynarray *loads,
                       struct util_dynarray *stores,
                       struct util_dynarray *atomics,
                       struct util_dynarray *temp_instrs, const char **reason)
{

   if ((map->count < 1 && nir->info.stage == MESA_SHADER_COMPUTE) ||
       map->count > ARRAY_SIZE(map->resource)) {
      *reason = "Apple9 buffer compiler requires one to eight resources";
      return false;
   }

   bool uniform_stores = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!apple9_validate_cf_list(&impl->body, reason))
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         uniform_stores |= intr->intrinsic == nir_intrinsic_store_preamble;
         if (intr->intrinsic != nir_intrinsic_load_ssbo &&
             intr->intrinsic != nir_intrinsic_load_ubo &&
             intr->intrinsic != nir_intrinsic_store_ssbo &&
             intr->intrinsic != nir_intrinsic_load_global_2x32 &&
             intr->intrinsic != nir_intrinsic_store_global_2x32 &&
             !apple9_is_buffer_atomic(intr->intrinsic))
            continue;
         const bool atomic = apple9_is_buffer_atomic(intr->intrinsic);

         const bool global = intr->intrinsic == nir_intrinsic_load_global_2x32 ||
                             intr->intrinsic == nir_intrinsic_store_global_2x32 ||
                             apple9_is_global_atomic(intr->intrinsic);
         const bool load = intr->intrinsic != nir_intrinsic_store_ssbo &&
                           intr->intrinsic != nir_intrinsic_store_global_2x32 && !atomic;
         nir_def *address = global ? intr->src[load || atomic ? 0 : 1].ssa : NULL;
         if (address && (address->bit_size != 32 || address->num_components != 2)) {
            *reason = "Apple9 global access requires a 64-bit address pair";
            return false;
         }
         nir_instr *prev_before = nir_instr_prev(&intr->instr);
         nir_builder builder = nir_builder_at(nir_before_instr(&intr->instr));
         nir_def *offset = global ? nir_imm_int(&builder, 0) :
                           load || atomic ? intr->src[1].ssa : intr->src[2].ssa;
         nir_scalar index;
         unsigned index_scale = 0, index_add = 0;
         uint8_t index_shift = 0;
         int16_t byte_offset = 0;
         const unsigned bit_size = atomic ? intr->def.bit_size
                                   : load  ? intr->def.bit_size
                                           : intr->src[0].ssa->bit_size;
         const unsigned components = atomic ? 1 : load ? intr->def.num_components
                                                       : intr->src[0].ssa->num_components;
         /* Loads and stores fold the offset exactly. Atomics shift it to an
          * element index, which is exact only for an aligned base, so they
          * keep the complete address. */
         nir_def *split_base = NULL, *split_offset = NULL;
         bool addr_ok = false;
         if (global && !atomic &&
             apple9_split_global_address(&builder, address, &split_base,
                                         &split_offset) &&
             apple9_memory_address(nir, intr, split_offset, bit_size / 8,
                                   components, &index, &index_shift,
                                   &byte_offset)) {
            address = split_base;
            addr_ok = true;
         } else if (atomic ? apple9_element_index(intr, offset, bit_size / 8, components,
                                                  &index, &index_scale, &index_add)
                           : apple9_memory_address(nir, intr, offset, bit_size / 8, components,
                                                   &index, &index_shift, &byte_offset)) {
            addr_ok = true;
         }
         if (temp_instrs) {
            for (nir_instr *tmp = prev_before ? nir_instr_next(prev_before)
                                              : nir_block_first_instr(block);
                 tmp && tmp != &intr->instr; tmp = nir_instr_next(tmp)) {
               util_dynarray_append(temp_instrs, tmp);
            }
         }
         if (!addr_ok) {
            *reason =
               "Apple9 buffer compiler requires a supported 32-bit byte offset";
            return false;
         }

         nir_def *binding_def = global ? NULL : load || atomic ? intr->src[0].ssa
                                                                 : intr->src[1].ssa;
         uint32_t binding = 0;
         if (!global && !apple9_const_u32(nir_get_scalar(binding_def, 0), &binding)) {
            *reason = "Apple9 buffer compiler requires constant bindings";
            return false;
         }

         if (atomic) {
            unsigned data_src = global ? 1 : 2;
            bool swap = intr->intrinsic == nir_intrinsic_ssbo_atomic_swap ||
                        intr->intrinsic == nir_intrinsic_global_atomic_swap_2x32;
            if (bit_size != 32 || intr->def.num_components != 1 ||
                intr->src[data_src].ssa->bit_size != 32 ||
                intr->src[data_src].ssa->num_components != 1 ||
                (swap &&
                 (nir_intrinsic_atomic_op(intr) != nir_atomic_op_cmpxchg ||
                  intr->src[data_src + 1].ssa->bit_size != 32 ||
                  intr->src[data_src + 1].ssa->num_components != 1))) {
               *reason = "Apple9 supports scalar 32-bit SSBO atomics";
               return false;
            }

            enum agx_apple9_atomic_op op;
            if (!apple9_atomic_op(nir_intrinsic_atomic_op(intr), &op)) {
               *reason = "Apple9 encountered an unsupported SSBO atomic operation";
               return false;
            }

            unsigned argument = global ? 0 : apple9_buffer_argument(
               map, AGX_APPLE9_COMPUTE_RESOURCE_SSBO, binding);
            if (argument == UINT_MAX) {
               *reason = "Apple9 atomic binding is absent from its resource map";
               return false;
            }

            struct apple9_buffer_atomic entry = {
               .intr = intr,
               .block = block,
               .index = index,
               .address = address,
               .argument = argument,
               .index_scale = index_scale,
               .index_add = index_add,
               .op = op,
            };
            util_dynarray_append(atomics, entry);
         } else if (load) {
            const bool u16_vec =
               intr->def.bit_size == 16 &&
               (intr->def.num_components == 2 || intr->def.num_components == 4);
            if (intr->def.num_components == 0 || intr->def.num_components > 4 ||
                (intr->def.bit_size != 8 && intr->def.bit_size != 16 &&
                 intr->def.bit_size != 32) ||
                (intr->def.bit_size != 32 && intr->def.num_components != 1 &&
                 !u16_vec)) {
               *reason =
                  "Apple9 inputs must be scalar 8/16-bit, u16x2/u16x4, or u32 vector buffer loads";
               return false;
            }
            enum agx_apple9_compute_resource_kind kind =
               intr->intrinsic == nir_intrinsic_load_ubo
                  ? AGX_APPLE9_COMPUTE_RESOURCE_UBO
                  : AGX_APPLE9_COMPUTE_RESOURCE_SSBO;
            unsigned argument = global ? 0 : apple9_buffer_argument(map, kind, binding);
            if (argument == UINT_MAX) {
               *reason = "Apple9 input binding is absent from its resource map";
               return false;
            }
            const nir_component_mask_t read_mask =
               (nir_intrinsic_access(intr) & ACCESS_VOLATILE)
                  ? BITFIELD_MASK(intr->def.num_components)
                  : nir_def_components_read(&intr->def);
            if (read_mask) {
               struct apple9_scalar_load load = {
                  .intr = intr,
                  .block = block,
                  .index = index,
                  .address = address,
                  .argument = argument,
                  .read_mask = read_mask,
                  .read_count = util_bitcount(read_mask),
                  .index_shift = index_shift,
                  .byte_offset = byte_offset,
                  .bit_size = intr->def.bit_size,
               };
               util_dynarray_append(loads, load);
            }
         } else {
            const unsigned components = intr->src[0].ssa->num_components;
            if (components < 1 || components > 4) {
               *reason = "Apple9 store requires one to four components";
               return false;
            }
            const bool u16_vec =
               bit_size == 16 && (components == 2 || components == 4);
            if (nir_intrinsic_write_mask(intr) != BITFIELD_MASK(components) ||
                (bit_size != 8 && bit_size != 16 && bit_size != 32) ||
                (bit_size != 32 && components != 1 && !u16_vec)) {
               *reason = "Apple9 requires complete scalar, u16x2/u16x4, or u32 tuple stores";
               return false;
            }
            unsigned argument = global ? 0 : apple9_buffer_argument(
               map, AGX_APPLE9_COMPUTE_RESOURCE_SSBO, binding);
            if (argument == UINT_MAX) {
               *reason =
                  "Apple9 output binding is absent from its resource map";
               return false;
            }

            struct apple9_buffer_store store = {
               .intr = intr,
               .block = block,
               .index = index,
               .address = address,
               .argument = argument,
               .components = components,
               .index_shift = index_shift,
               .byte_offset = byte_offset,
               .bit_size = bit_size,
               .lowered_index = AGX_APPLE9_VREG_INVALID,
            };
            util_dynarray_append(stores, store);
         }
      }
   }

   if (!uniform_stores && !map->writes_global && !allow_abi_return &&
       stores->size == 0 && atomics->size == 0 &&
       nir->info.stage == MESA_SHADER_COMPUTE) {
      *reason = "Apple9 requires at least one SSBO side effect";
      return false;
   }

   return true;
}


static _Thread_local FILE *apple9_log_stream;

FILE *
apple9_log(void)
{
   return apple9_log_stream ? apple9_log_stream : stderr;
}

FILE *
apple9_swap_log_stream(FILE *stream)
{
   FILE *previous = apple9_log_stream;
   apple9_log_stream = stream;
   return previous;
}

void
agx_apple9_dump_info(const struct agx_shader_info *info)
{
   if (!agx_apple9_debug_enabled(AGX_A9_DBG_ASM))
      return;
   FILE *f = apple9_log();
   fprintf(f, "APPLE9_INFO stage=%u body_only=%u tri_merge_off=%u "
              "early_zs=%u depth_layout=%u writes_sample_mask=%u "
              "reads_z=%u discard=%u interlock=%u layer_viewport=%u "
              "point_size=%u point_coord=%u primitive_id=%u "
              "reads_tile=%u clip=%u bary=%#x draw_id=%u "
              "local=%u scratch=%u gprs=%u "
              "publications=%u atomic_frame=%u ubo=%#x tex=%#x samp=%#x img=%#x "
              "ssbo=%#x writes=%#x outputs=%#" PRIx64 " linear=%" PRIx64 ",%" PRIx64
              " flat=%" PRIx64 ",%" PRIx64 " workgroup=%u,%u,%u varyings=%u,%u,",
           info->stage, info->apple9_body_only, info->disable_tri_merging,
           info->early_fragment_tests, info->depth_layout,
           info->writes_sample_mask, info->apple9_reads_z,
           info->apple9_uses_discard, info->apple9_pixel_interlock,
           info->writes_layer_viewport, info->apple9_writes_point_size,
           info->apple9_reads_point_coord, info->apple9_reads_primitive_id,
           info->apple9_reads_tile, info->apple9_clip_distance_count,
           info->apple9_barycentric_mask, info->uses_draw_id,
           info->local_size, info->scratch_size, info->nr_gprs,
           info->apple9_publication_count, info->apple9_atomic_frame_size,
           info->apple9_ubo_mask, info->apple9_texture_mask,
           info->apple9_sampler_mask, info->apple9_image_mask,
           info->apple9_resource_ssbo_mask, info->apple9_resource_write_mask,
           info->outputs, info->apple9_linear_mask.lo,
           info->apple9_linear_mask.hi, info->apple9_flat_mask.lo,
           info->apple9_flat_mask.hi, info->workgroup_size[0],
           info->workgroup_size[1], info->workgroup_size[2],
           info->apple9_varyings.count,
           info->apple9_varyings.cull_distance_mask);
   for (unsigned i = 0; i < ARRAY_SIZE(info->apple9_varyings.mask); ++i)
      fprintf(f, "%02x%02x", info->apple9_varyings.mask[i],
              info->apple9_varyings.group[i]);
   fprintf(f, " per_vertex=%u", info->apple9_per_vertex_count);
   for (unsigned i = 0;
        i < MIN2(info->apple9_per_vertex_count, AGX_APPLE9_MAX_PER_VERTEX); ++i)
      fprintf(f, ",%u", info->apple9_per_vertex[i]);
   fprintf(f, " resources=%u", info->apple9_resource_count);
   for (unsigned i = 0;
        i < MIN2(info->apple9_resource_count, AGX_APPLE9_MAX_GRAPHICS_BUFFERS); ++i)
      fprintf(f, ",%u", info->apple9_resource_binding[i]);
   fputc('\n', f);
}


struct apple9_stall_metrics {
   unsigned tex_d12;
   unsigned dev_d12;
   unsigned total_d12;
   unsigned standalone_waits;
};

struct apple9_hoist_block_metrics {
   unsigned unhoisted_peak_live;
   unsigned hoisted_peak_live;
   unsigned active_peak_delta;
   unsigned max_point_delta;
};

static void
apple9_measure_stalls(const struct agx_apple9_vir_program *program,
                      struct apple9_stall_metrics *stalls)
{
   *stalls = (struct apple9_stall_metrics){0};
   agx_apple9_foreach_block(program, block) {
      unsigned prod_idx[7];
      enum agx_apple9_vir_opcode prod_op[7];
      for (unsigned s = 0; s < ARRAY_SIZE(prod_idx); ++s) {
         prod_idx[s] = UINT_MAX;
         prod_op[s] = AGX_APPLE9_VIR_IMM;
      }
      unsigned idx = 0;
      agx_apple9_foreach_instr_in_block(block, ins) {
         unsigned wait_mask = ins->wait_mask;
         if (ins->op == AGX_APPLE9_VIR_WAIT) {
            ++stalls->standalone_waits;
            wait_mask |= ins->immediate;
         }
         if (wait_mask) {
            for (unsigned s = 1; s <= 6; ++s) {
               if (!(wait_mask & BITFIELD_BIT(s - 1)) ||
                   prod_idx[s] == UINT_MAX)
                  continue;
               if (idx - prod_idx[s] <= 2u) {
                  ++stalls->total_d12;
                  if (prod_op[s] == AGX_APPLE9_VIR_TEXTURE_SAMPLE)
                     ++stalls->tex_d12;
                  else if (prod_op[s] == AGX_APPLE9_VIR_DEVICE_LOAD)
                     ++stalls->dev_d12;
               }
            }
         }
         if (ins->producer_scoreboard_slot >= 1 &&
             ins->producer_scoreboard_slot <= 6) {
            prod_idx[ins->producer_scoreboard_slot] = idx;
            prod_op[ins->producer_scoreboard_slot] = ins->op;
         }
         ++idx;
      }
   }
}

static void
apple9_cleanup_temp_instrs(nir_shader *nir, struct util_dynarray *temp_instrs)
{
   unsigned count = util_dynarray_num_elements(temp_instrs, nir_instr *);
   if (count) {
      nir_instr **instrs = temp_instrs->data;
      for (unsigned i = count; i-- > 0;) {
         nir_instr_remove(instrs[i]);
         nir_instr_free(instrs[i]);
      }
      nir_progress(true, nir_shader_get_entrypoint(nir),
                   nir_metadata_control_flow);
   }
   util_dynarray_fini(temp_instrs);
}

static void
apple9_prepare_dag_nir(nir_shader *nir)
{
   /* Preamble preparation runs algebraic optimization after prepare_dag and
    * can recreate fcanonicalize or bit-preserving float operations. Lower
    * FTZ after that last optimization boundary, independently in each main
    * and preamble candidate. Do not run algebraic rules after materializing
    * the integer checks. */
   /* FP32 DenormPreserve takes the same boundary: guard every affected
    * operation once no later rule can recreate one. */
   bool denorm_progress = agx_nir_lower_apple9_denorms(nir);
   denorm_progress |= agx_nir_lower_apple9_denorm_preserve(nir);
   if (denorm_progress) {
      bool progress;
      do {
         progress = nir_opt_constant_folding(nir);
         progress |= nir_opt_copy_prop(nir);
         progress |= nir_opt_cse(nir);
         progress |= nir_opt_dce(nir);
      } while (progress);
   }

   apple9_nir_rotate_loops(nir);

   /* Selection follows NIR order, so shorten live ranges after lowering and
    * before collecting loads or assigning virtual registers. Use the same
    * movement options as the Apple8 backend; NIR checks load reorderability.
    */
   nir_move_options move = nir_move_const_undef | nir_move_load_ubo |
                           nir_move_load_input | nir_move_load_frag_coord |
                           nir_move_comparisons | nir_move_copies |
                           nir_move_load_ssbo | nir_move_alu;
   nir_opt_sink(nir, move);
   if (apple9_nir_sink_loads(nir))
      nir_opt_sink(nir, move);
   nir_opt_move(nir, move);
   agx_nir_hoist_apple9_derivative_sources(nir);
}

static bool
apple9_compile_dag_once(nir_shader *nir, struct agx_shader_part *out,
                        struct agx_apple9_compute_profile *profile,
                        const struct apple9_stage_contract *contract,
                        const struct apple9_buffer_map *resources,
                        const struct agx_apple9_uniform_constants *constants,
                        bool preamble, bool hoist,
                        struct apple9_dag_cost *cost,
                        struct apple9_stall_metrics *stalls,
                        const struct apple9_hoist_undo *hoist_undo,
                        struct apple9_hoist_block_metrics *hmetrics,
                        const char **reason)
{
   if (hoist)
      agx_nir_hoist_apple9_samples(nir);
   if (!agx_nir_lower_apple9_object_calls(nir, reason))
      return false;
   if (agx_apple9_debug_enabled(AGX_A9_DBG_FINAL_NIR))
      nir_print_shader(nir, apple9_log());

   struct util_dynarray loads = UTIL_DYNARRAY_INIT;
   struct util_dynarray stores = UTIL_DYNARRAY_INIT;
   struct util_dynarray atomics = UTIL_DYNARRAY_INIT;
   struct util_dynarray temp_instrs = UTIL_DYNARRAY_INIT;
   struct apple9_buffer_map resource_map = *resources;

   if (!apple9_find_buffer_dag(nir, &resource_map,
                               !preamble && contract && contract->force_abi_return,
                               &loads, &stores, &atomics, &temp_instrs, reason)) {
      apple9_cleanup_temp_instrs(nir, &temp_instrs);
      util_dynarray_fini(&loads);
      util_dynarray_fini(&stores);
      util_dynarray_fini(&atomics);
      return false;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_index_ssa_defs(impl);
   nir_index_blocks(impl);
   uint32_t texture_mask = 0, sampler_mask = 0, image_mask = 0;
   bool uses_texel_fetch = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_image_store_block_agx) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0]) >= 32) {
               *reason = "Apple9 block export requires a constant image binding";
               apple9_cleanup_temp_instrs(nir, &temp_instrs);
               util_dynarray_fini(&loads);
               util_dynarray_fini(&stores);
               util_dynarray_fini(&atomics);
               return false;
            }
            image_mask |= BITFIELD_BIT(nir_src_as_uint(intr->src[0]));
         }
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_image_load_apple9_agx &&
                nir_intrinsic_base(intr) == 0)
               uses_texel_fetch = true;
         }
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            apple9_texture_table_masks(tex, &texture_mask, &sampler_mask,
                                       &uses_texel_fetch);
         }
      }
   }
   /* Every varying store exports its value, and exports stay published
    * until completion. Only when that would exceed the publication bank are
    * values stored to several slots exported once. */
   unsigned varying_exports = 0;
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
            if (store->intrinsic == nir_intrinsic_store_output)
               varying_exports += util_bitcount(nir_intrinsic_write_mask(store));
            else if (store->intrinsic == nir_intrinsic_store_uvs_agx)
               varying_exports += store->src[0].ssa->num_components;
         }
      }
   }
   const struct agx_apple9_varying_layout *varyings =
      (!preamble && contract) ? contract->varyings : NULL;
   const struct agx_apple9_mesh_key *mesh_key =
      contract ? contract->mesh_key : NULL;
   struct apple9_dag_lower lower = {
      .share_exports = varying_exports > 128,
      .nir = nir,
      .perspective_root_reciprocal = AGX_APPLE9_VREG_INVALID,
      .has_abi_return = !preamble && contract && contract->force_abi_return,
      .defer_zs_release = !preamble && contract && contract->defer_zs_release,
      .cf_base = (!preamble && contract) ? contract->cf_base : 0,
      .z_cf_index = (!preamble && contract) ? contract->z_cf_index : 0,
      .texture_mask = texture_mask,
      .image_mask = image_mask,
      .sampler_mask = sampler_mask,
      .varyings = varyings,
      .loads = loads.data,
      .load_count =
         util_dynarray_num_elements(&loads, struct apple9_scalar_load),
      .atomics = atomics.data,
      .atomic_count =
         util_dynarray_num_elements(&atomics, struct apple9_buffer_atomic),
      .argument_base = resources->descriptor_tables
                          ? 2 : AGX_APPLE9_COMPUTE_VISIBLE_ARGUMENT_BASE,
      .buffer_table = resources->descriptor_tables,
      /* Native mesh consumes the child grid published for the generated
       * object stage. Graphics root 3 is not the compute group-count root
       * in this ABI; the immutable XYZ record is at the draw pointer.
       * Native API task shaders are currently rejected. If accepted later,
       * mesh NumWorkGroups must read the task-launch counts here instead
       * of the direct draw grid. */
      .groups_argument = mesh_key &&
                               (nir->info.stage == MESA_SHADER_MESH ||
                                nir->info.stage == MESA_SHADER_TASK)
                            ? AGX_APPLE9_MESH_DRAW_UNIFORM / 2
                            : resources->descriptor_tables
                                 ? AGX_APPLE9_COMPUTE_GROUPS_ROOT : 0,
      .shared_root = UINT_MAX,
      .preamble_base = apple9_preamble_base(resources),
      .structured_cf = apple9_cf_list_has_control_flow(&impl->body),
   };
   if (nir->info.shared_size) {
      /* Native mesh shared offsets were rebased after the output planes;
       * native object shared offsets were rebased after the grid record. */
      lower.shared_root = mesh_key
         ? (nir->info.stage == MESA_SHADER_TASK
               ? mesh_key->grid_root
               : mesh_key->output_root)
         : resources->descriptor_tables
              ? AGX_APPLE9_COMPUTE_SHARED_ARGUMENT
              : lower.argument_base + apple9_buffer_argument(
                   resources, AGX_APPLE9_COMPUTE_RESOURCE_SHARED, 0);
   }
   agx_apple9_dag_cache_reset(&lower.cache);
   /* Reserve depth before assigning point-coordinate coefficients, independent
    * of the order in which the DAG visits the two built-ins. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_frag_coord_z)
            lower.reads_z = true;
         if (nir->info.stage == MESA_SHADER_FRAGMENT &&
             intr->intrinsic == nir_intrinsic_load_input &&
             nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_PRIMITIVE_ID &&
             !varyings->mask[VARYING_SLOT_PRIMITIVE_ID])
            lower.reads_primitive_id = true;
         if (nir->info.stage != MESA_SHADER_FRAGMENT || !varyings)
            continue;
         /* Coefficients after the point coordinates depend on it. */
         if (intr->intrinsic == nir_intrinsic_load_point_coord)
            lower.reads_point_coord = true;
         if (intr->intrinsic ==
                nir_intrinsic_load_mesh_primitive_word_offset_apple9_agx ||
             intr->intrinsic ==
                nir_intrinsic_load_mesh_primitive_handle_apple9_agx)
            lower.reads_mesh_primitive_outputs = true;
         if (apple9_is_barycentric_coord(intr->intrinsic)) {
            lower.barycentric_mask |=
               nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE ? 2 : 1;
         }
         if (intr->intrinsic == nir_intrinsic_load_input_vertex &&
             nir_src_is_const(intr->src[1])) {
            unsigned location = nir_intrinsic_io_semantics(intr).location +
                                nir_src_as_uint(intr->src[1]);
            for (unsigned c = 0; c < intr->def.num_components; ++c) {
               int index = agx_apple9_varying_index(
                  varyings, location, nir_intrinsic_component(intr) + c);
               if (index < 0 || apple9_per_vertex_slot(&lower, index) >= 0)
                  continue;
               if (lower.per_vertex_count == AGX_APPLE9_MAX_PER_VERTEX) {
                  *reason = "too many Apple9 per-vertex fragment inputs";
                  goto fail;
               }
               lower.per_vertex[lower.per_vertex_count++] = index;
            }
         }
      }
   }
   lower.load_instruction_count = lower.load_count;
   lower.load_by_def_count = impl->ssa_alloc;
   lower.num_nir_blocks = impl->num_blocks;
   if (lower.load_count) {
      lower.load_by_def =
         calloc(MAX2(lower.load_by_def_count, 1u), sizeof(*lower.load_by_def));
      lower.block_load_count =
         calloc(MAX2(lower.num_nir_blocks, 1u), sizeof(*lower.block_load_count));
      if (!lower.load_by_def || !lower.block_load_count) {
         *reason = "out of memory indexing Apple9 buffer loads";
         goto fail;
      }
      for (unsigned i = 0; i < lower.load_count; ++i) {
         struct apple9_scalar_load *l = &lower.loads[i];
         assert(l->intr->def.index < lower.load_by_def_count);
         lower.load_by_def[l->intr->def.index] = l;
         assert(l->block->index < lower.num_nir_blocks);
         lower.block_load_count[l->block->index]++;
      }
   }
   agx_apple9_vir_init(&lower.program);
   memset(lower.entry_vreg, 0xff, sizeof(lower.entry_vreg));
   {
      /* Emit ABI register preloads at the very start of block 0 before any
       * synthetic zero/system-value instructions so agx_preload stays in the
       * preload section of the entry block. */
      BITSET_DECLARE(entry_regs, AGX_APPLE9_GPR_COUNT) = {0};
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_exported_agx)
               continue;
            unsigned base = nir_intrinsic_base(intr);
            if (intr->def.bit_size != 32 ||
                base + intr->def.num_components > AGX_APPLE9_GPR_COUNT) {
               *reason = "Apple9 ABI entry register out of range";
               goto fail;
            }
            for (unsigned c = 0; c < intr->def.num_components; ++c)
               BITSET_SET(entry_regs, base + c);
         }
      }
      unsigned reg;
      BITSET_FOREACH_SET(reg, entry_regs, AGX_APPLE9_GPR_COUNT) {
         lower.entry_vreg[reg] =
            agx_apple9_vir_emit_entry_reg(&lower.program, reg);
         if (lower.entry_vreg[reg] == AGX_APPLE9_VREG_INVALID) {
            *reason = "out of memory emitting Apple9 ABI entry preload";
            goto fail;
         }
      }
   }
   /* System values are cached by selector across the whole shader. Read them
    * before divergent control flow so a first use in one arm cannot leave
    * lanes in another arm with an undefined cached value. This also applies
    * to instance IDs introduced by vertex attribute lowering. */
   if (lower.structured_cf) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_infos[intr->intrinsic].has_dest)
               continue;
            for (unsigned c = 0; c < intr->def.num_components; ++c) {
               struct apple9_system_source system;
               if (apple9_system_source(nir_get_scalar(&intr->def, c), &system) &&
                   apple9_dag_system(&lower, system) == AGX_APPLE9_VREG_INVALID) {
                  *reason = "could not initialize Apple9 system value";
                  goto fail;
               }
            }
         }
      }
   }
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_FRONT_FACE) &&
       apple9_dag_system(&lower, (struct apple9_system_source){.selector = 0xc5}) ==
          AGX_APPLE9_VREG_INVALID) {
      *reason = "could not initialize Apple9 facing state";
      goto fail;
   }
   lower.nir_blocks = calloc(impl->num_blocks, sizeof(*lower.nir_blocks));
   if (!lower.nir_blocks) {
      *reason = "out of memory indexing Apple9 blocks";
      goto fail;
   }
   nir_foreach_block(block, impl) {
      lower.nir_blocks[block->index] = agx_apple9_block_create(&lower.program);
      if (!lower.nir_blocks[block->index]) {
         *reason = "out of memory creating Apple9 blocks";
         goto fail;
      }
      lower.nir_blocks[block->index]->nir = block;
   }
   lower.ssa_map_count = impl->ssa_alloc * APPLE9_SSA_COMPONENTS;
   lower.ssa_to_vreg = malloc(lower.ssa_map_count * sizeof(uint32_t));
   if (lower.ssa_to_vreg == NULL) {
      *reason = "out of memory indexing Apple9 NIR";
      goto fail;
   }
   for (unsigned i = 0; i < lower.ssa_map_count; ++i)
      lower.ssa_to_vreg[i] = AGX_APPLE9_VREG_INVALID;

   /* Demotion and explicit depth/stencil export consume raster coverage.
    * Do not let ZS-only shaders use uninitialized coverage SSA indices. */
   const bool zs_export = nir->info.stage == MESA_SHADER_FRAGMENT &&
      (nir->info.outputs_written & (BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
                                    BITFIELD64_BIT(FRAG_RESULT_STENCIL)));
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       (nir->info.fs.uses_discard || zs_export)) {
      uint32_t coverage = a9_get_sr_async(&lower.program, 0xc2, 0x10);
      uint32_t low[] = {coverage, apple9_dag_imm(&lower, 15)};
      uint32_t high[] = {coverage, apple9_dag_imm(&lower, 240)};
      uint32_t affected =
         apple9_dag_emit(&lower, AGX_APPLE9_VIR_IAND, low, 2, 0);
      lower.coverage_mask = affected;
      uint32_t middle =
         apple9_dag_emit(&lower, AGX_APPLE9_VIR_IAND, high, 2, 0);
      lower.coverage_control = middle;
      if (middle == AGX_APPLE9_VREG_INVALID)
         goto fail;
   }

   /* Hold the tile transaction across every sample and attachment, acquiring
    * the tile preamble (0x600) and pixel lock (0x80c/0x808) lazily right
    * before the first tile access or interlock (and hoisting before any
    * enclosing control flow). Releasing individual stores lets later
    * fragments overtake this one. */
   const enum apple9_tile_mode tile_mode =
      (!preamble && contract) ? contract->tile_mode : APPLE9_TILE_NORMAL;
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      bool reads = false, writes = false, has_store_zs = false,
           has_image_write = false, has_test_coverage = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            nir_intrinsic_op op = intr->intrinsic;
            reads |= op == nir_intrinsic_load_local_pixel_agx ||
                     op == nir_intrinsic_load_tile_pixel_agx;
            lower.tile_coords |= op == nir_intrinsic_load_tile_pixel_agx;
            writes |= op == nir_intrinsic_store_local_pixel_agx;
            lower.interlock |= op == nir_intrinsic_begin_invocation_interlock;
            has_store_zs |= op == nir_intrinsic_store_zs_agx;
            has_image_write |= op == nir_intrinsic_image_store_apple9_agx;
            has_test_coverage |= op == nir_intrinsic_sample_mask_agx &&
                                 apple9_sample_mask_tests(intr);
         }
      }
      if (lower.interlock && lower.tile_coords) {
         *reason = "Apple9 fragment interlock with tile coordinates is unsupported";
         goto fail;
      }
      if (lower.tile_coords && writes) {
         *reason = "Apple9 mixed tile-coordinate reads with tile writes is unsupported";
         goto fail;
      }
      if (tile_mode == APPLE9_TILE_PROLOG) {
         /* Prolog emits only COVERAGE (no tile loads/stores) and needs no
          * serializing TILE_ACCESS 0x600 or 0x80c. */
      } else if (tile_mode == APPLE9_TILE_EPILOG_PER_SAMPLE) {
         /* Per-sample trampoline acquires 0x600/0x80c once before the sample
          * loop and releases 0x020c + ZS once after the final sample. */
         lower.tile_access = true;
         lower.tile_lock_held = APPLE9_TILE_LOCK_EXCLUSIVE;
         lower.tile_read = reads;
         lower.tile_write = true;
      } else if (tile_mode == APPLE9_TILE_EPILOG_TAIL_LOCKED) {
         /* fs_main already acquired 0x600 + 0x80c and handed off the lock for
          * this epilog to release. */
         lower.tile_access = true;
         lower.tile_lock_held = APPLE9_TILE_LOCK_EXCLUSIVE;
         lower.tile_read = reads;
         lower.tile_write = true;
      } else {
         if (tile_mode == APPLE9_TILE_EPILOG_TAIL_PREAMBLE) {
            /* fs_main already emitted 0x600 (e.g. early_fragment_tests
             * store_zs_agx or fragment IMAGE_WRITE), without 0x80c. */
            lower.tile_access = true;
         } else if (reads || writes || image_mask || lower.interlock ||
                    has_store_zs || has_image_write || has_test_coverage) {
            lower.tile_preamble_needed = true;
            lower.tile_preamble_imm =
               image_mask ? 0x700 : lower.tile_coords ? 0xf00 : 0x600;
            if (image_mask || lower.tile_coords) {
               if (!apple9_acquire_tile_preamble(&lower))
                  goto fail;
            }
         }
         if ((reads || writes || lower.interlock) && !lower.tile_coords) {
            lower.tile_lock_mode =
               (writes || lower.interlock || tile_mode == APPLE9_TILE_EPILOG_MAIN)
                  ? APPLE9_TILE_LOCK_EXCLUSIVE
                  : APPLE9_TILE_LOCK_SHARED;
            lower.tile_read = reads;
            lower.tile_write = writes;
         }
         if (lower.tile_coords)
            lower.tile_read = reads;
      }
   }


   if (!apple9_emit_cf_list(&lower, &stores, &impl->body)) {
      *reason = lower.reason != NULL
                   ? lower.reason
                   : "could not emit Apple9 structured control flow";
      goto fail;
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       tile_mode == APPLE9_TILE_EPILOG_MAIN) {
      assert(lower.tile_lock_held != APPLE9_TILE_LOCK_SHARED);
      lower.handed_off_tile_lock =
         lower.tile_lock_held == APPLE9_TILE_LOCK_EXCLUSIVE;
      lower.handed_off_tile_preamble = lower.tile_access;
   }

   if (!preamble && !lower.has_abi_return &&
       nir->info.stage == MESA_SHADER_VERTEX && lower.position_mask != 15) {
      *reason = "Apple9 render requires complete position";
      goto fail;
   }

   /* Finalize tile writes once after all color outputs. The release marks
    * completion of the fragment's tile transaction, including MRT stores. */
   const bool any_tile_lock = lower.tile_lock_held != APPLE9_TILE_LOCK_NONE;
   bool need_tile_fence =
      tile_mode == APPLE9_TILE_EPILOG_TAIL_LOCKED ||
      (tile_mode != APPLE9_TILE_PROLOG &&
       tile_mode != APPLE9_TILE_EPILOG_PER_SAMPLE &&
       !(tile_mode == APPLE9_TILE_EPILOG_MAIN && lower.handed_off_tile_lock) &&
       (lower.tile_coords ? lower.tile_read : any_tile_lock));
   if (nir->info.stage == MESA_SHADER_FRAGMENT && need_tile_fence &&
       !agx_apple9_vir_emit_side_effect(
          &lower.program, AGX_APPLE9_VIR_TILE_FENCE, NULL, 0,
          lower.tile_coords ? 0x0300 : 0x020c))
      goto fail;

   if (lower.emitted_load_count != lower.load_instruction_count) {
      *reason = "Apple9 DAG contains an input load outside the store graph";
      goto fail;
   }

   /* A callable object needs a main terminator before its out-of-line leaves.
    * Include it in scheduling so every completion edge is visible pre-RA. */
   if (lower.has_abi_return) {
      lower.program.current_block = lower.program.last_block;
      if (!agx_apple9_vir_emit_abi_return_srcs(
             &lower.program, lower.abi_outputs.data,
             util_dynarray_num_elements(&lower.abi_outputs, struct a9_src)))
         goto fail;
   } else if (lower.object_calls &&
              !agx_apple9_vir_emit_side_effect(&lower.program, AGX_APPLE9_VIR_HALT,
                 NULL, 0, 0))
      goto fail;

   if (!apple9_finalize_phis(&lower)) {
      *reason = lower.reason ? lower.reason
                             : "failed to finalize Apple9 phis";
      goto fail;
   }
   lower.program.fragment_shader = nir->info.stage == MESA_SHADER_FRAGMENT;

   if (!agx_apple9_optimize_vir_with_constants(&lower.program, constants)) {
      *reason = "out of memory optimizing Apple9 virtual IR";
      goto fail;
   }
   if (!agx_apple9_allocate_shared(&lower.program, reason))
      goto fail;

   if (lower.object_calls &&
       !agx_apple9_layout_object_calls(&lower.program, reason))
      goto fail;

   if (agx_apple9_trace_enabled()) {
      fprintf(apple9_log(), "APPLE9_ALLOC_STATS stage=%u peak_live_gprs=%u publications=%u scratch_bytes=%u spill_slots=%u\n",
              nir->info.stage, lower.program.peak_live_gprs,
              lower.program.publication_count, lower.program.scratch_size,
              lower.program.spill_slots);
      unsigned i = 0;
      agx_apple9_foreach_instr_global(&lower.program, _b, instruction) {
         fprintf(apple9_log(), "APPLE9_ALLOC i=%u op=%u dst=", i++,
                 instruction->op);
         if (!a9_dst_valid(instruction->dst))
            fputs("-", apple9_log());
         else
            fprintf(apple9_log(), "%c%u",
                    instruction->dst.kind == A9_LOC_PUB ? 'p' : 'r',
                    instruction->dst.value);
         fputs(" src=", apple9_log());
         unsigned live_mask = 0;
         bool first = true;
         for (unsigned s = 0; s < instruction->nr_srcs; ++s) {
            struct a9_src src = a9_src_at(instruction, s);
            if (!a9_src_is_reg(src))
               continue;
            if (!src.kill && s < 16)
               live_mask |= BITFIELD_BIT(s);
            fprintf(apple9_log(), "%s%c%u", first ? "" : ",",
                    src.kind == A9_LOC_PUB ? 'p' : 'r', src.value);
            first = false;
         }
         fprintf(apple9_log(), " imm=%#x live=%#x wait=%#x producer_slot=%u\n",
                 instruction->immediate, live_mask,
                 instruction->wait_mask,
                 instruction->producer_scoreboard_slot);
      }
   }

   struct apple9_emitter emitter = {.bytes = UTIL_DYNARRAY_INIT};
   struct agx_apple9_packed_instruction packed;
   unsigned *vir_offsets =
      malloc(((size_t)lower.program.instruction_count + 1) * sizeof(*vir_offsets));
   if (vir_offsets == NULL) {
      *reason = "out of memory recording Apple9 branch boundaries";
      goto fail;
   }

   unsigned instr_idx = 0;
   agx_apple9_foreach_block(&lower.program, block) {
      block->offset = emitter.bytes.size;
      agx_apple9_foreach_instr_in_block(block, instruction) {
         const unsigned i = instr_idx++;
         vir_offsets[i] = emitter.bytes.size;
         if (!agx_apple9_pack_vir_instruction(instruction, &packed, reason) ||
             (packed.length == 0 &&
              !(instruction->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
                instruction->immediate == AGX_APPLE9_FENCE_COMPILER_BARRIER))) {
            if (agx_apple9_trace_enabled()) {
               fprintf(apple9_log(), "APPLE9_PACK_FAIL i=%u op=%u dst=", i,
                       instruction->op);
               if (!a9_dst_valid(instruction->dst))
                  fputs("-", apple9_log());
               else
                  fprintf(apple9_log(), "%c%u",
                          instruction->dst.kind == A9_LOC_PUB ? 'p' : 'r',
                          instruction->dst.value);
               fputs(" src=", apple9_log());
               bool first = true;
               for (unsigned s = 0; s < instruction->nr_srcs; ++s) {
                  struct a9_src src = a9_src_at(instruction, s);
                  if (!a9_src_is_reg(src))
                     continue;
                  fprintf(apple9_log(), "%s%c%u", first ? "" : ",",
                          src.kind == A9_LOC_PUB ? 'p' : 'r', src.value);
                  first = false;
               }
               if (agx_apple9_vir_extra_kind(instruction->op) ==
                   AGX_APPLE9_VIR_EXTRA_TEX) {
                  fprintf(apple9_log(), " tex=%u samp=%u dim=%u fetch=%u ms=%u shadow=%u "
                          "imm=%u comps=%u mask=%x slot=%u\n",
                          instruction->u.tex.texture_index, instruction->u.tex.sampler_index,
                          instruction->u.tex.dimension, instruction->u.tex.fetch,
                          instruction->u.tex.multisampled,
                          instruction->u.tex.shadow, instruction->immediate,
                          instruction->dst.comps,
                          instruction->u.tex.result_mask,
                          instruction->producer_scoreboard_slot);
               } else {
                  fprintf(apple9_log(), " imm=%u comps=%u slot=%u\n",
                          instruction->immediate, instruction->dst.comps,
                          instruction->producer_scoreboard_slot);
               }
            }
            if (*reason == NULL)
               *reason = "Apple9 DAG instruction pack failed";
            util_dynarray_fini(&emitter.bytes);
            free(vir_offsets);
            goto fail;
         }
         if (packed.length > 0 && !apple9_emit_packed(&emitter, &packed)) {
            *reason = "out of memory emitting Apple9 machine code";
            util_dynarray_fini(&emitter.bytes);
            free(vir_offsets);
            goto fail;
         }
         if (agx_apple9_trace_enabled()) {
            fprintf(apple9_log(), "APPLE9_VIR i=%u op=%u dst=", i,
                    instruction->op);
            if (!a9_dst_valid(instruction->dst))
               fputs("-", apple9_log());
            else
               fprintf(apple9_log(), "%c%u",
                       instruction->dst.kind == A9_LOC_PUB ? 'p' : 'r',
                       instruction->dst.value);
            fputs(" src=", apple9_log());
            unsigned live_mask = 0;
            bool first = true;
            for (unsigned s = 0; s < instruction->nr_srcs; ++s) {
               struct a9_src src = a9_src_at(instruction, s);
               if (!a9_src_is_reg(src))
                  continue;
               if (!src.kill && s < 16)
                  live_mask |= BITFIELD_BIT(s);
               fprintf(apple9_log(), "%s%c%u", first ? "" : ",",
                       src.kind == A9_LOC_PUB ? 'p' : 'r', src.value);
               first = false;
            }
            fprintf(apple9_log(), " live=%#x wait=%#x producer_slot=%u\n",
                    live_mask, instruction->wait_mask,
                    instruction->producer_scoreboard_slot);
         }
      }
   }
   assert(instr_idx == lower.program.instruction_count);
   vir_offsets[instr_idx] = emitter.bytes.size;

   /* Branch displacements are relative to the start of the branch, not its
    * end. Resolve them only now: COLLECT and physical phi-edge copies can emit a
    * variable number of physical instructions after allocation. */
   instr_idx = 0;
   agx_apple9_foreach_instr_global(&lower.program, _b, instruction) {
      const unsigned i = instr_idx++;
      if (instruction->op != AGX_APPLE9_VIR_JMP_EXEC_ANY &&
          instruction->op != AGX_APPLE9_VIR_JMP_EXEC_NONE &&
          instruction->op != AGX_APPLE9_VIR_OBJECT_CALL)
         continue;

      if (!instruction->u.cf.branch_target || !instruction->u.cf.branch_target->placed) {
         *reason = "Apple9 branch targets an unplaced block";
         util_dynarray_fini(&emitter.bytes);
         free(vir_offsets);
         goto fail;
      }
      const int64_t displacement =
         (int64_t)instruction->u.cf.branch_target->offset - vir_offsets[i];
      if (displacement < INT32_MIN || displacement > INT32_MAX) {
         *reason = "Apple9 branch displacement exceeds the compiler range";
         util_dynarray_fini(&emitter.bytes);
         free(vir_offsets);
         goto fail;
      }

      struct agx_apple9_vir_instr resolved = *instruction;
      resolved.immediate = (uint32_t)(int32_t)displacement;
      if (!agx_apple9_pack_vir_instruction(&resolved, &packed, reason) ||
          packed.length != 10u) {
         if (*reason == NULL)
            *reason = "could not resolve an Apple9 branch displacement";
         util_dynarray_fini(&emitter.bytes);
         free(vir_offsets);
         goto fail;
      }
      memcpy((uint8_t *)emitter.bytes.data + vir_offsets[i], packed.bytes,
             packed.length);
   }
   /* List final packed bytes after branch fixups, without changing codegen.
    * A row can contain multiple instructions for an expanded VIR pseudo. */
   if (agx_apple9_debug_enabled(AGX_A9_DBG_ASM)) {
      fprintf(apple9_log(), "%s_ASM_BEGIN stage=%u\n",
              preamble ? "APPLE9_PREAMBLE" : "APPLE9", nir->info.stage);
      instr_idx = 0;
      for (const struct agx_apple9_vir_instr *ins =
              agx_apple9_first_instr(&lower.program);
           ins; ins = agx_apple9_instr_next_global(ins)) {
         const unsigned i = instr_idx++;
         fprintf(apple9_log(), "APPLE9_ASM offset=%u op=%u dst=",
                 vir_offsets[i], ins->op);
         if (!a9_dst_valid(ins->dst))
            fputs("-", apple9_log());
         else
            fprintf(apple9_log(), "%c%u", ins->dst.kind == A9_LOC_PUB ? 'p' : 'r',
                    ins->dst.value);
         fputs(" src=", apple9_log());
         bool first = true;
         for (unsigned j = 0; j < ins->nr_srcs; ++j) {
            struct a9_src src = a9_src_at(ins, j);
            if (!a9_src_is_reg(src))
               continue;
            fprintf(apple9_log(), "%s%c%u", first ? "" : ",",
                    src.kind == A9_LOC_PUB ? 'p' : 'r', src.value);
            first = false;
         }
         fprintf(apple9_log(), " imm=%#x wait=%#x producer=%u bytes=", ins->immediate,
                 ins->wait_mask, ins->producer_scoreboard_slot);
         for (unsigned j = vir_offsets[i]; j < vir_offsets[i + 1]; ++j)
            fprintf(apple9_log(), "%02x", ((const uint8_t *)emitter.bytes.data)[j]);
         fputc('\n', apple9_log());
      }
      fputs("APPLE9_ASM_END\n", apple9_log());
   }
   if (!preamble && nir->info.stage == MESA_SHADER_VERTEX && varyings) {
      out->info.apple9_vary_relocs_valid = true;
      out->info.apple9_vary_reloc_count = 0;
      instr_idx = 0;
      for (const struct agx_apple9_vir_instr *ins =
              agx_apple9_first_instr(&lower.program);
           ins; ins = agx_apple9_instr_next_global(ins)) {
         const unsigned i = instr_idx++;
         if (ins->op != AGX_APPLE9_VIR_VARY_STORE ||
             ins->immediate < 4 || ins->immediate >= 4 + varyings->count)
            continue;
         if ((vir_offsets[i] & 1) || (vir_offsets[i] / 2) > UINT16_MAX ||
             out->info.apple9_vary_reloc_count >= AGX_APPLE9_MAX_VARY_RELOCS) {
            out->info.apple9_vary_relocs_valid = false;
            out->info.apple9_vary_reloc_count = 0;
            break;
         }
         out->info.apple9_vary_relocs[out->info.apple9_vary_reloc_count++] =
            (uint16_t)(vir_offsets[i] / 2);
      }
   }
   free(vir_offsets);
   if (agx_apple9_trace_enabled()) {
      fputs("APPLE9_BINARY ", apple9_log());
      const uint8_t *binary = emitter.bytes.data;
      for (unsigned i = 0; i < emitter.bytes.size; ++i)
         fprintf(apple9_log(), "%02x", binary[i]);
      fputc('\n', apple9_log());
   }
   if (!lower.object_calls && !lower.has_abi_return &&
       !apple9_emit_stop(&emitter)) {
      *reason = "out of memory emitting Apple9 shader stop";
      util_dynarray_fini(&emitter.bytes);
      goto fail;
   }
   if (stalls)
      apple9_measure_stalls(&lower.program, stalls);
   const bool collect_hmetrics =
      hmetrics && hoist_undo && hoist_undo->mem_ctx && !hoist_undo->oom;
   unsigned prev_tier_max = 0;
   unsigned ucount = 0;
   const struct apple9_hoist_undo_block *ublocks = NULL;
   if (collect_hmetrics) {
      *hmetrics = (struct apple9_hoist_block_metrics){0};
      const unsigned gprs = MAX2(lower.program.peak_live_gprs,
                                 lower.program.max_phys_gpr + 1u);
      prev_tier_max = apple9_prev_occupancy_tier_gprs(gprs);
      ucount = util_dynarray_num_elements(&hoist_undo->blocks,
                                          struct apple9_hoist_undo_block);
      ublocks = hoist_undo->blocks.data;
      for (unsigned i = 0; i < ucount; ++i) {
         hmetrics->max_point_delta =
            MAX2(hmetrics->max_point_delta, ublocks[i].point_delta);
      }
   }
   if (cost || collect_hmetrics) {
      if (cost) {
         *cost = (struct apple9_dag_cost){
            .gprs = MAX2(lower.program.peak_live_gprs,
                         lower.program.max_phys_gpr + 1u),
         };
      }
      agx_apple9_foreach_block(&lower.program, block) {
         if (cost) {
            unsigned depth = 0;
            for (nir_cf_node *node = block->nir
                                        ? block->nir->cf_node.parent : NULL;
                 node; node = node->parent)
               depth += node->type == nir_cf_node_loop;
            /* A loop-depth heuristic, not measured invocation counts. */
            const unsigned insn_weight = 1u << (2 * MIN2(depth, 4));
            const uint64_t spill_weight = UINT64_C(1) << (3 * MIN2(depth, 6));
            agx_apple9_foreach_instr_in_block(block, ins) {
               if (cost->instructions <= UINT_MAX - insn_weight)
                  cost->instructions += insn_weight;
               else
                  cost->instructions = UINT_MAX;
               if (ins->op == AGX_APPLE9_VIR_SPILL_STORE ||
                   ins->op == AGX_APPLE9_VIR_SPILL_LOAD) {
                  cost->weighted_spills += spill_weight;
                  ++cost->spills;
               }
            }
         }
         if (collect_hmetrics && block->cfg_active) {
            const struct apple9_hoist_undo_block *found = NULL;
            if (block->nir) {
               for (unsigned i = 0; i < ucount; ++i) {
                  if (ublocks[i].block == block->nir) {
                     found = &ublocks[i];
                     break;
                  }
               }
            }
            if (found) {
               hmetrics->hoisted_peak_live =
                  MAX2(hmetrics->hoisted_peak_live, block->peak_live_gprs);
               if (block->peak_live_gprs > prev_tier_max) {
                  hmetrics->active_peak_delta =
                     MAX2(hmetrics->active_peak_delta, found->peak_delta);
               }
            } else {
               hmetrics->unhoisted_peak_live =
                  MAX2(hmetrics->unhoisted_peak_live, block->peak_live_gprs);
            }
         }
      }
   }
   if (agx_apple9_debug_enabled(AGX_A9_DBG_STATS)) {
      unsigned copies = 0, waits = 0, saves = 0, fills = 0;
      agx_apple9_foreach_instr_global(&lower.program, _b, ins) {
         copies += ins->op == AGX_APPLE9_VIR_IOR &&
                   !a9_dst_is_pub(ins->dst) &&
                   ins->nr_srcs == 2 &&
                   a9_src_is_reg(ins->srcs[0]) && a9_src_is_reg(ins->srcs[1]) &&
                   ins->srcs[0].kind == ins->srcs[1].kind &&
                   ins->srcs[0].value == ins->srcs[1].value;
         waits += ins->wait_mask != 0;
         saves += ins->op == AGX_APPLE9_VIR_SPILL_STORE;
         fills += ins->op == AGX_APPLE9_VIR_SPILL_LOAD;
      }
      fprintf(apple9_log(), "%s_CODEGEN stage=%u bytes=%u instructions=%u copies=%u waits=%u saves=%u fills=%u gprs=%u scratch=%u\n",
              preamble ? "APPLE9_PREAMBLE" : "APPLE9",
              nir->info.stage, emitter.bytes.size, lower.program.instruction_count,
              copies, waits, saves, fills, lower.program.peak_live_gprs,
              lower.program.scratch_size);
   }


   out->binary = emitter.bytes.data;
   out->info.stage = nir->info.stage;
   out->info.apple9_linear_mask = lower.linear_mask;
   out->info.apple9_reads_z = lower.reads_z;
   out->info.apple9_reads_primitive_id = lower.reads_primitive_id;
   out->info.apple9_reads_mesh_primitive_outputs =
      lower.reads_mesh_primitive_outputs;
   out->info.depth_layout = lower.writes_z ? FRAG_DEPTH_LAYOUT_ANY
                                          : FRAG_DEPTH_LAYOUT_UNCHANGED;
   out->info.apple9_reads_point_coord = lower.reads_point_coord;
   out->info.apple9_barycentric_mask = lower.barycentric_mask;
   out->info.apple9_per_vertex_count = lower.per_vertex_count;
   memcpy(out->info.apple9_per_vertex, lower.per_vertex,
          sizeof(out->info.apple9_per_vertex));
   out->info.apple9_writes_point_size = nir->info.stage == MESA_SHADER_VERTEX &&
      (nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_PSIZ));
   out->info.writes_layer_viewport = nir->info.stage == MESA_SHADER_VERTEX &&
      (nir->info.outputs_written & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT));
   out->info.apple9_clip_distance_count = nir->info.stage == MESA_SHADER_VERTEX
      ? nir->info.clip_distance_array_size : 0;
   /* Interlocked fragments need the same ordered tile access as blending. */
   out->info.apple9_reads_tile = lower.tile_read || lower.interlock;
   out->info.apple9_flat_mask = lower.flat_mask;
   out->info.apple9_texture_mask = texture_mask;
   out->info.apple9_image_mask = image_mask;
   out->info.apple9_sampler_mask = sampler_mask;
   out->info.apple9_uses_texel_fetch = uses_texel_fetch;
   out->info.apple9_uses_discard = nir->info.stage == MESA_SHADER_FRAGMENT &&
                                    (nir->info.fs.uses_discard || lower.writes_z ||
                                     lower.writes_s);
   out->info.apple9_pixel_interlock = lower.interlock &&
      (nir->info.fs.pixel_interlock_ordered ||
       nir->info.fs.pixel_interlock_unordered);
   out->info.apple9_fs_epilog.has_tile_lock = lower.handed_off_tile_lock;
   out->info.apple9_fs_epilog.has_tile_preamble = lower.handed_off_tile_preamble;
   out->info.disable_tri_merging = nir->info.stage == MESA_SHADER_FRAGMENT &&
      (nir->info.uses_wide_subgroup_intrinsics ||
       nir->info.fs.needs_coarse_quad_helper_invocations || nir->info.writes_memory);
   if (nir->info.stage != MESA_SHADER_COMPUTE) {
      out->info.apple9_resource_count = resource_map.count;
      out->info.apple9_resource_write_mask = resource_map.write_mask;
      for (unsigned i = 0; i < resource_map.count; ++i) {
         /* The local allocation has an argument root, not a descriptor-table
          * entry. It is appended after external resources by the collector. */
         if (resource_map.resource[i].kind == AGX_APPLE9_COMPUTE_RESOURCE_SHARED) {
            assert(i + 1 == resource_map.count);
            --out->info.apple9_resource_count;
            continue;
         }
         unsigned binding = resource_map.resource[i].binding;
         out->info.apple9_resource_binding[i] = binding;
         if (resource_map.resource[i].kind == AGX_APPLE9_COMPUTE_RESOURCE_SSBO)
            out->info.apple9_resource_ssbo_mask |= BITFIELD_BIT(i);
         else if (binding < 32)
            out->info.apple9_ubo_mask |= BITFIELD_BIT(binding);
      }
   }
   if (varyings)
      out->info.apple9_varyings = *varyings;
   if (!preamble && nir->info.stage == MESA_SHADER_FRAGMENT)
      out->info.varyings.fs.nr_cf = (varyings ? varyings->count : 0) + 1 + lower.reads_z +
                                  lower.reads_primitive_id + 2 * lower.reads_point_coord +
                                  2 * util_bitcount(lower.barycentric_mask) +
                                  lower.per_vertex_count +
                                  2 * lower.reads_mesh_primitive_outputs;
   out->info.main_size = emitter.bytes.size;
   out->info.binary_size = emitter.bytes.size;
   if (agx_apple9_debug_enabled(AGX_A9_DBG_BINARY)) {
      fprintf(apple9_log(), "APPLE9_BINARY stage=%u size=%u ", nir->info.stage,
              (unsigned)emitter.bytes.size);
      for (unsigned i = 0; i < emitter.bytes.size; ++i)
         fprintf(apple9_log(), "%02x", ((const uint8_t *)emitter.bytes.data)[i]);
      fprintf(apple9_log(), "\n");
   }
   /* nr_gprs is the architectural GPR high-water mark for Apple9.  Keep the
    * established minimum tier, but do not collapse every program using r16+
    * back to the old 16-register capture tier. */
   out->info.nr_gprs = MAX2(lower.program.max_phys_gpr + 1, 8);
   out->info.scratch_size = lower.program.scratch_size;
   out->info.local_size = nir->info.shared_size;
   out->info.apple9_publication_count = lower.program.publication_count;
   agx_apple9_foreach_instr_global(&lower.program, _b, ins) {
      if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC && !ins->u.mem.atomic_discard)
         out->info.apple9_atomic_frame_size = 4;
   }
   out->info.stats.instrs = emitter.instructions;
   for (unsigned d = 0; d < 3; ++d)
      out->info.workgroup_size[d] = nir->info.workgroup_size[d];

   if (profile != NULL) {
      const unsigned resource_count = resource_map.count;
      *profile = AGX_APPLE9_DIRECT_BUFFERS_COMPUTE_PROFILE;
      if (resources->descriptor_tables)
         profile->abi = AGX_APPLE9_COMPUTE_ABI_DESCRIPTOR_TABLES;
      profile->atomic_frame_size = out->info.apple9_atomic_frame_size;
      profile->resource_binding_count = resource_count;
      profile->resource_read_mask = resource_map.read_mask;
      profile->resource_write_mask = resource_map.write_mask;
      profile->writes_global = resource_map.writes_global;
      profile->required_threadgroup_memory_bytes = nir->info.shared_size
         ? ALIGN_POT(MAX2(nir->info.shared_size, 128u), 64u) : 0;
      for (unsigned i = 0; i < profile->resource_binding_count; ++i) {
         profile->resource_binding[i] = resource_map.resource[i].binding;
         profile->resource_kind[i] = resource_map.resource[i].kind;
      }
      profile->scratch_size = lower.program.scratch_size;
      profile->publication_count = lower.program.publication_count;
      profile->variable_local_size = nir->info.workgroup_size_variable;
      for (unsigned d = 0; d < 3; ++d)
         profile->local_size[d] = nir->info.workgroup_size[d];
   }

   apple9_cleanup_temp_instrs(nir, &temp_instrs);
   free(lower.load_by_def);
   free(lower.block_load_count);
   free(lower.nir_blocks);
   free(lower.ssa_to_vreg);
   util_dynarray_fini(&lower.phi_edges);
   util_dynarray_fini(&lower.abi_outputs);
   agx_apple9_vir_finish(&lower.program);
   util_dynarray_fini(&loads);
   util_dynarray_fini(&stores);
   util_dynarray_fini(&atomics);
   return true;

fail:
   if (lower.program.oom && reason &&
       (!*reason || !strstr(*reason, "out of memory")))
      *reason = "out of memory building Apple9 VIR";
   apple9_cleanup_temp_instrs(nir, &temp_instrs);
   free(lower.load_by_def);
   free(lower.block_load_count);
   free(lower.nir_blocks);
   free(lower.ssa_to_vreg);
   util_dynarray_fini(&lower.phi_edges);
   util_dynarray_fini(&lower.abi_outputs);
   agx_apple9_vir_finish(&lower.program);
   util_dynarray_fini(&loads);
   util_dynarray_fini(&stores);
   util_dynarray_fini(&atomics);
   return false;
}


static bool
apple9_compile_is_oom_reason(const char *reason)
{
   return reason && (strstr(reason, "out of memory") != NULL ||
                     strstr(reason, "OOM") != NULL);
}

static bool
apple9_should_retry_unhoisted(bool ok, const struct apple9_dag_cost *cost,
                              unsigned hoist_delta,
                              const struct apple9_hoist_block_metrics *hm,
                              bool have_metrics)
{
   if (!ok || cost->spills > 0)
      return true;
   const unsigned gprs = cost->gprs;
   if (!have_metrics) {
      return hoist_delta > 0 &&
             apple9_near_occupancy_cliff(gprs, MIN2(hoist_delta + 2u, 8u));
   }
   const unsigned prev_tier = apple9_prev_occupancy_tier_gprs(gprs);
   if (prev_tier == 0 || hm->unhoisted_peak_live > prev_tier)
      return false;
   if (hm->active_peak_delta > 0 &&
       apple9_near_occupancy_cliff(gprs,
                                   MIN2(hm->active_peak_delta + 2u, 8u)))
      return true;
   /* Pre-RA live demand still fits on prev_tier, but hoisting added >= 4 GPRs
    * of mid-block overlap and post-coloring vector fragmentation overshot
    * pre-RA live by >= 4 GPRs across the cliff. */
   const unsigned pre_ra_peak =
      MAX2(hm->unhoisted_peak_live, hm->hoisted_peak_live);
   return pre_ra_peak <= prev_tier &&
          gprs >= pre_ra_peak + 4u &&
          hm->max_point_delta >= 4u &&
          apple9_near_occupancy_cliff(gprs, MIN2(hm->max_point_delta, 8u));
}

bool
apple9_compile_dag_body(nir_shader *nir, struct agx_shader_part *out,
                        struct agx_apple9_compute_profile *profile,
                        const struct apple9_stage_contract *contract,
                        const struct apple9_buffer_map *resources,
                        const struct agx_apple9_uniform_constants *constants,
                        bool preamble, struct apple9_dag_cost *cost,
                        const char **reason)
{
   apple9_prepare_dag_nir(nir);
   if (preamble) {
      return apple9_compile_dag_once(nir, out, profile, contract, resources,
                                     constants, true, true,
                                     cost, NULL, NULL, NULL, reason);
   }

   struct apple9_hoist_undo undo = {0};
   unsigned hoist_delta = 0;
   bool did_hoist =
      apple9_nir_hoist_samples_with_undo(nir, &undo, &hoist_delta);
   if (!did_hoist || undo.oom) {
      apple9_hoist_undo_fini(&undo);
      return apple9_compile_dag_once(nir, out, profile, contract, resources,
                                     constants, false, false,
                                     cost, NULL, NULL, NULL, reason);
   }

   /* Task object-call lowering mutates NIR; clone only for task shaders. */
   nir_shader *hoisted_nir = nir;
   nir_shader *task_clone = NULL;
   if (nir->info.stage == MESA_SHADER_TASK) {
      task_clone = nir_shader_clone(NULL, nir);
      if (!task_clone) {
         apple9_hoist_undo_fini(&undo);
         return apple9_compile_dag_once(nir, out, profile, contract, resources,
                                        constants, false, false,
                                        cost, NULL, NULL, NULL, reason);
      }
      apple9_hoist_undo_restore(nir, &undo);
      apple9_hoist_undo_fini(&undo);
      hoisted_nir = task_clone;
   }

   const bool capture_log =
      (agx_apple9_debug_flags() &
       (AGX_A9_DBG_ASM | AGX_A9_DBG_BINARY | AGX_A9_DBG_STATS |
        AGX_A9_DBG_TRACE | AGX_A9_DBG_FINAL_NIR)) != 0;
   char *hoist_log = NULL, *alt_log = NULL;
   size_t hoist_log_size = 0, alt_log_size = 0;

   struct apple9_dag_cost hoisted_cost = {0};
   struct apple9_stall_metrics hoisted_stalls = {0};
   struct apple9_hoist_block_metrics hmetrics = {0};
   FILE *stream = capture_log ? open_memstream(&hoist_log, &hoist_log_size) : NULL;
   FILE *previous = stream ? apple9_swap_log_stream(stream) : NULL;
   bool ok = apple9_compile_dag_once(hoisted_nir, out, profile, contract, resources,
                                     constants, false, false,
                                     &hoisted_cost, &hoisted_stalls,
                                     task_clone ? NULL : &undo,
                                     task_clone ? NULL : &hmetrics, reason);
   if (stream) {
      apple9_swap_log_stream(previous);
      fclose(stream);
   }

   bool use_alt = false;
   struct agx_shader_part alt_out = {0};
   struct agx_apple9_compute_profile alt_profile = {0};
   struct apple9_dag_cost alt_cost = {0};
   struct apple9_stall_metrics alt_stalls = {0};
   const char *alt_reason = NULL;
   const bool oom = !ok && reason && apple9_compile_is_oom_reason(*reason);
   if (!oom &&
       apple9_should_retry_unhoisted(ok, &hoisted_cost, hoist_delta,
                                     &hmetrics, !task_clone)) {
      if (!task_clone)
         apple9_hoist_undo_restore(nir, &undo);
      FILE *alt_stream =
         capture_log ? open_memstream(&alt_log, &alt_log_size) : NULL;
      FILE *alt_prev = alt_stream ? apple9_swap_log_stream(alt_stream) : NULL;
      bool alt_ok = apple9_compile_dag_once(
         nir, &alt_out, profile ? &alt_profile : NULL, contract,
         resources, constants, false, false, &alt_cost, &alt_stalls,
         NULL, NULL, &alt_reason);
      if (alt_stream) {
         apple9_swap_log_stream(alt_prev);
         fclose(alt_stream);
      }
      if (alt_ok) {
         const bool alt_improves_occ =
            alt_cost.spills == 0 && hoisted_cost.spills == 0 &&
            apple9_dag_occupancy(alt_cost.gprs) >
               apple9_dag_occupancy(hoisted_cost.gprs);
         use_alt =
            !ok ||
            alt_cost.weighted_spills < hoisted_cost.weighted_spills ||
            (alt_cost.weighted_spills == hoisted_cost.weighted_spills &&
             alt_cost.spills < hoisted_cost.spills) ||
            (alt_improves_occ &&
             alt_stalls.tex_d12 <= hoisted_stalls.tex_d12 &&
             alt_stalls.dev_d12 <= hoisted_stalls.dev_d12 &&
             alt_stalls.total_d12 <= hoisted_stalls.total_d12 &&
             alt_stalls.standalone_waits <= hoisted_stalls.standalone_waits &&
             apple9_dag_cost_less(&alt_cost, &hoisted_cost));
      } else if (!ok && reason && apple9_compile_is_oom_reason(alt_reason)) {
         *reason = alt_reason;
      }
   }
   apple9_hoist_undo_fini(&undo);
   ralloc_free(task_clone);

   if (use_alt) {
      if (ok)
         free(out->binary);
      *out = alt_out;
      if (profile)
         *profile = alt_profile;
      if (cost)
         *cost = alt_cost;
      if (reason)
         *reason = NULL;
      ok = true;
   } else {
      free(alt_out.binary);
      if (ok && cost)
         *cost = hoisted_cost;
   }

   const char *log = use_alt ? alt_log : hoist_log;
   size_t log_size = use_alt ? alt_log_size : hoist_log_size;
   if (log && log_size)
      fwrite(log, 1, log_size, apple9_log());
   free(hoist_log);
   free(alt_log);
   return ok;
}


bool
apple9_compile_workgroup_body_ex(
   nir_shader *nir, struct agx_shader_part *out,
   struct agx_apple9_compute_profile *profile,
   const struct apple9_stage_contract *contract, const char **reason_out)
{
   /* Make every source-level continue an ordinary structured masked region
    * ending at the loop latch. This upstream NIR pass preserves SSA and leaves
    * one backedge, matching the Apple9 loop machine directly. */
   nir_lower_continue_constructs(nir);

   agx_nir_lower_apple9_compute_derivatives(nir);
   apple9_lower_subgroups(nir);

   /* Internal compute shaders may use function temporaries just like API
    * frontends. Normalize them to the SSA form consumed by this backend,
    * without un-lowering scratch that an API frontend intentionally kept out
    * of register-resident if-else trees. */
   agx_nir_lower_printf_buffer(nir);
   if (nir->info.internal && nir->scratch_size <= 128)
      nir_lower_scratch_to_var(nir);
   nir_lower_array_deref_of_vec(nir, nir_var_function_temp, NULL,
                               nir_lower_indirect_array_deref_of_vec_load |
                               nir_lower_indirect_array_deref_of_vec_store);
   agx_apple9_lower_indirect_temps(nir);
   nir_remove_dead_variables(nir, nir_var_mem_shared, NULL);
   nir_lower_vars_to_explicit_types(nir, nir_var_mem_shared,
                                    glsl_get_natural_size_align_bytes);
   nir_lower_explicit_io(nir, nir_var_mem_shared, nir_address_format_32bit_offset);
   bool progress;
   do {
      progress = nir_opt_constant_folding(nir);
      progress |= nir_opt_copy_prop(nir);
      progress |= nir_opt_remove_phis(nir);
      progress |= nir_opt_dead_cf(nir);
      progress |= nir_opt_dce(nir);
   } while (progress);
   apple9_lower_textures(nir);
   apple9_lower_idiv(nir);
   agx_nir_opt_apple9_bounds(nir);
   agx_nir_lower_apple9_math(nir);
   if (agx_nir_lower_apple9_compute_derivatives(nir))
      apple9_lower_subgroups(nir);
   nir_lower_alu_to_scalar(nir, NULL, NULL);
   nir_lower_all_phis_to_scalar(nir);

   if (agx_apple9_debug_enabled(AGX_A9_DBG_NIR))
      nir_print_shader(nir, stderr);

   const char *reason = NULL;
   memset(out, 0, sizeof(*out));
   if (profile != NULL)
      memset(profile, 0, sizeof(*profile));
   if (reason_out != NULL)
      *reason_out = NULL;

   const struct agx_apple9_mesh_key *native_key =
      contract ? contract->mesh_key : NULL;
   if (nir->info.stage != MESA_SHADER_COMPUTE &&
       !(native_key && (nir->info.stage == MESA_SHADER_TASK ||
                        nir->info.stage == MESA_SHADER_MESH))) {
      reason = "Apple9 bounded compiler supports only compute shaders";
      goto unsupported;
   }

   if (!nir->info.workgroup_size_variable) {
      uint64_t local_threads = 1;
      for (unsigned d = 0; d < 3; ++d) {
         if (!nir->info.workgroup_size[d] ||
             nir->info.workgroup_size[d] > 1024 / local_threads) {
            reason = "Apple9 compute requires a legal fixed local size";
            goto unsupported;
         }
         local_threads *= nir->info.workgroup_size[d];
      }
   }

   if (apple9_compile_dag(nir, out, profile, contract, &reason))
      return true;

unsupported:
   if (reason_out != NULL)
      *reason_out = reason;
   if (agx_apple9_debug_enabled(AGX_A9_DBG_NIR))
      fprintf(stderr, "Apple9 compute compilation failed: %s\n",
              reason ? reason : "unknown reason");
   return false;
}

static bool
apple9_compile_workgroup_body(nir_shader *nir, struct agx_shader_part *out,
                              struct agx_apple9_compute_profile *profile,
                              const struct agx_apple9_mesh_key *native_key,
                              const char **reason_out)
{
   const struct apple9_stage_contract contract = {
      .mesh_key = native_key,
      .allow_preamble = true,
   };
   return apple9_compile_workgroup_body_ex(nir, out, profile, &contract,
                                           reason_out);
}

bool
agx_compile_apple9_tiny(nir_shader *nir, struct agx_shader_part *out,
                        struct agx_apple9_compute_profile *profile,
                        const char **reason)
{
   return apple9_compile_workgroup_body(nir, out, profile, NULL, reason);
}

bool
agx_compile_apple9_mesh_lowered(nir_shader *nir,
                               const struct agx_apple9_mesh_key *key,
                               struct agx_shader_part *out, const char **reason)
{
   if (!apple9_compile_workgroup_body(nir, out, NULL, key, reason))
      return false;
   out->info.apple9_body_only = true;
   return true;
}

bool
agx_compile_apple9_native_object(
   nir_shader *nir, bool enable_native_mesh,
   const struct agx_apple9_mesh_key *key,
   const struct agx_apple9_native_object_options *options,
   struct agx_shader_part *out, struct agx_apple9_mesh_body_info *info,
   const char **reason)
{
   memset(out, 0, sizeof(*out));
   if (!agx_nir_lower_apple9_native_object(nir, enable_native_mesh, key,
                                           options, info, reason))
      return false;
   return agx_compile_apple9_mesh_lowered(nir, &info->key, out, reason);
}
