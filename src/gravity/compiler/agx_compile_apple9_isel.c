/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_compile_apple9_internal.h"
#include "gravity/debug.h"
#include "gravity/lib/agx_abi.h"
#include <stdlib.h>
#include <string.h>

bool
apple9_system_source(nir_scalar scalar, struct apple9_system_source *source)
{
   scalar = apple9_chase_trivial(scalar);
   if (nir_def_instr_type(scalar.def) != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_op op = nir_def_as_intrinsic(scalar.def)->intrinsic;
   /* NIR pixel coordinates are 16-bit. The fragment SR reads a full word;
    * framebuffer coordinates fit in 16 bits (maximum dimension 16384). */
   if (scalar.def->bit_size != 32 &&
       !(op == nir_intrinsic_load_pixel_coord && scalar.def->bit_size == 16))
      return false;
   unsigned components = scalar.def->num_components;
   uint8_t base;
   bool zext16 = false;
   bool global_id = false;

   switch (op) {
   case nir_intrinsic_load_mesh_primitive_base_apple9_agx:
      base = 0xe2;
      components = 2;
      zext16 = scalar.comp == 1;
      break;
   case nir_intrinsic_load_mesh_payload_base_apple9_agx:
      base = 0xe0;
      components = 2;
      zext16 = scalar.comp == 1;
      break;
   case nir_intrinsic_load_pixel_coord:
      base = 0xa0;
      components = 2;
      break;
   case nir_intrinsic_load_global_invocation_id:
      base = 0xa0;
      global_id = true;
      break;
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_vertex_id_zero_base:
      base = 0xdd;
      components = 1;
      break;
   case nir_intrinsic_load_instance_id:
      base = 0xd8;
      components = 1;
      break;
   case nir_intrinsic_load_layer_id:
      base = 0xc3;
      components = 1;
      break;
   case nir_intrinsic_load_tile_id_agx:
   case nir_intrinsic_load_workgroup_id:
      base = 0x9c;
      break;
   case nir_intrinsic_load_local_invocation_id:
      base = 0xa4;
      zext16 = true;
      break;
   case nir_intrinsic_load_workgroup_size:
      base = 0x98;
      zext16 = true;
      break;
   case nir_intrinsic_load_local_invocation_index:
      base = 0xa7;
      components = 1;
      zext16 = true;
      break;
   case nir_intrinsic_load_subgroup_invocation:
      base = 0x82;
      components = 1;
      zext16 = true;
      break;
   case nir_intrinsic_load_subgroup_id:
      base = 0x85;
      components = 1;
      zext16 = true;
      break;
   default:
      return false;
   }

   if (scalar.comp >= components || scalar.comp >= 3)
      return false;
   *source = (struct apple9_system_source){
      .selector = base + scalar.comp,
      .zext16 = zext16,
      .global_id = global_id,
   };
   return true;
}


static unsigned
apple9_texture_handle_count(const nir_tex_instr *tex)
{
   return (nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0) +
          (nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0);
}

/* Immediate table slots used by a texture operation. */
void
apple9_texture_table_masks(const nir_tex_instr *tex, uint32_t *textures,
                           uint32_t *samplers, bool *fetch)
{
   if (nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) < 0)
      *textures |= BITFIELD_BIT(tex->texture_index);
   if (nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0)
      return;
   if (apple9_texture_uses_fetch_sampler(tex))
      *fetch = true;
   else
      *samplers |= BITFIELD_BIT(tex->sampler_index);
}

bool
apple9_texture_supported(const nir_tex_instr *tex)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_MS) {
      return tex->op == nir_texop_txf_ms && tex->coord_components == 4 &&
             !tex->is_shadow &&
             tex->num_srcs == 1 + apple9_texture_handle_count(tex) &&
             tex->src[0].src_type == nir_tex_src_coord &&
             tex->src[0].src.ssa->bit_size == 32 &&
             tex->src[0].src.ssa->num_components == 4 &&
             tex->def.bit_size == 32 &&
             tex->def.num_components == 4 + tex->is_sparse &&
             tex->texture_index < 32 && tex->sampler_index == APPLE9_FETCH_SAMPLER;
   }
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_1D) {
      bool fetch = tex->op == nir_texop_txf;
      int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      return (tex->op == nir_texop_tex || fetch) && !tex->is_shadow &&
             nir_tex_instr_src_index(tex, nir_tex_src_offset) < 0 &&
             nir_tex_instr_src_index(tex, nir_tex_src_backend2) < 0 &&
             coord >= 0 && tex->coord_components == 1u + tex->is_array &&
             tex->src[coord].src.ssa->bit_size == 32 &&
             tex->def.bit_size == 32 &&
             tex->def.num_components == 4u + tex->is_sparse &&
             (tex->dest_type == nir_type_float32 ||
              tex->dest_type == nir_type_int32 ||
              tex->dest_type == nir_type_uint32) &&
             tex->num_srcs == 1u + fetch + apple9_texture_handle_count(tex) &&
             tex->texture_index < 32 &&
             tex->sampler_index <= APPLE9_FETCH_SAMPLER;
   }
   /* Offsets without a native encoding are expanded with sampler state
    * before selection. */
   const bool offset = nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0;
   if (offset && !agx_apple9_texture_native_offset(tex, NULL))
      return false;
   bool gather = tex->op == nir_texop_tg4;
   bool explicit_lod = tex->op == nir_texop_txl || tex->op == nir_texop_txb ||
                       tex->op == nir_texop_txf;
   bool gradient = tex->op == nir_texop_txd;
   bool array = tex->is_array && tex->sampler_dim == GLSL_SAMPLER_DIM_2D;
   bool cube_array = tex->is_array && tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   bool volume = array || tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
                 tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   unsigned color_comps = tex->def.num_components - tex->is_sparse;
   if ((!explicit_lod && !gradient && !gather && tex->op != nir_texop_tex) ||
       (gather && (color_comps != 4 || tex->is_gather_implicit_lod ||
                   tex->component > 3)) ||
       (!volume && tex->sampler_dim != GLSL_SAMPLER_DIM_2D) ||
       (tex->is_array && !array && !cube_array) ||
       (tex->is_shadow && tex->sampler_dim == GLSL_SAMPLER_DIM_3D) ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && gradient) ||
       tex->coord_components != (cube_array ? 4 : volume ? 3 : 2) ||
       tex->def.bit_size != 32 ||
       (color_comps != 4 && !(tex->is_shadow && color_comps == 1)) ||
       (tex->dest_type != nir_type_float32 && tex->dest_type != nir_type_int32 &&
        tex->dest_type != nir_type_uint32) ||
       tex->num_srcs != (gradient ? 3 : explicit_lod ? 2 : 1) + tex->is_shadow +
                        offset + apple9_texture_handle_count(tex) +
                        (nir_tex_instr_src_index(tex, nir_tex_src_backend2) >= 0) ||
       tex->texture_index >= 32 ||
       (tex->sampler_index > APPLE9_FETCH_SAMPLER))
      return false;
   int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   int lod = nir_tex_instr_src_index(tex, tex->op == nir_texop_txb
                                             ? nir_tex_src_bias : nir_tex_src_lod);
   int packed_lod = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
   if (packed_lod >= 0) {
      if (!explicit_lod || lod >= 0)
         return false;
      lod = packed_lod;
   }
   if (gradient) {
      for (enum nir_tex_src_type type = nir_tex_src_ddx;
           type <= nir_tex_src_ddy; ++type) {
         int source = nir_tex_instr_src_index(tex, type);
         if (source < 0 || tex->src[source].src.ssa->bit_size != 32 ||
             tex->src[source].src.ssa->num_components !=
                (tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2))
            return false;
      }
   }
   int comparator = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   if (tex->is_shadow && (comparator < 0 || tex->src[comparator].src.ssa->bit_size != 32))
      return false;
   /* A packed minimum LOD accompanies 2D/2D-array/3D gradients and native
    * volume/cube/shadow/offset implicit and biased samples. */
   int min_lod = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
   if (min_lod >= 0) {
      bool cube_as_array = !!(tex->backend_flags & AGX_APPLE9_TEXTURE_CUBE_AS_ARRAY);
      bool ok = tex->src[min_lod].src.ssa->bit_size == 32;
      if (gradient) {
         bool has_offset = nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0;
         ok &= tex->is_shadow
                  ? (tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
                     (!tex->is_array || has_offset))
                  : (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
                     tex->sampler_dim == GLSL_SAMPLER_DIM_3D);
      } else if (tex->op == nir_texop_txb) {
         ok &= tex->is_shadow
            ? (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array)
            : (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
               tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
               (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && cube_as_array));
      } else if (tex->op == nir_texop_tex) {
         ok &= tex->is_shadow
            ? (tex->sampler_dim == GLSL_SAMPLER_DIM_2D)
            : (tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
               (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && !cube_as_array));
      } else {
         ok = false;
      }
      if (!ok)
         return false;
   }
   return coord >= 0 && tex->src[coord].src.ssa->bit_size == 32 &&
          (!explicit_lod || (lod >= 0 && tex->src[lod].src.ssa->bit_size == 32 &&
                      tex->src[lod].src.ssa->num_components == 1));
}


static uint8_t
apple9_current_load_flags(struct apple9_dag_lower *lower)
{
   assert(lower->active_load_instruction_count > 0);
   assert(lower->active_emitted_load_count <
          lower->active_load_instruction_count);
   assert(lower->emitted_load_count < lower->load_instruction_count);

   uint8_t flags = lower->emitted_load_count + 1 < lower->load_instruction_count
                      ? AGX_APPLE9_DEVICE_LOAD_HAS_NEXT
                      : 0;

   return flags;
}


uint32_t
apple9_dag_emit(struct apple9_dag_lower *lower, enum agx_apple9_vir_opcode op,
                const uint32_t *src, unsigned nr_srcs, uint32_t immediate)
{
   uint32_t value =
      agx_apple9_vir_emit(&lower->program, op, src, nr_srcs, immediate);
   if (value == AGX_APPLE9_VREG_INVALID)
      lower->reason = agx_apple9_oom(
         &lower->program, "out of memory building Apple9 virtual IR");
   return value;
}

uint32_t
apple9_dag_imm(struct apple9_dag_lower *lower, uint32_t value)
{
   /* Metal normally folds a scalar literal into the consuming ALU operand
    * descriptor. Remaining materialized literals use VIR_IMM (r0..r95) and
    * auto-compact at pack time to 2B mov_imm2 (r0..r15, 0..127) or 4B mov4
    * zero (r16..r63, 0). */
   return apple9_dag_emit(lower, AGX_APPLE9_VIR_IMM, NULL, 0, value);
}

/* NIR caller and callee can share a VIR block but have different live lanes.
 * Every synthetic value cache belongs to the execution context, so invalidate
 * the entire aggregate at both boundaries. Keep the instruction ledger and
 * NIR SSA map: neither is a synthetic-value cache, and closed-region validation
 * forbids NIR values from crossing into or out of the callee.
 */
static bool
apple9_closed_context_boundary(struct apple9_dag_lower *lower, bool enter)
{
   agx_apple9_dag_cache_reset(&lower->cache);
   lower->object_region = enter;
   lower->object_calls |= enter;
   return true;
}

uint32_t
apple9_dag_zero(struct apple9_dag_lower *lower)
{
   /* Reuse zero only within the current block and active execution mask
    * (invalidated on every mask transition) rather than pinning a GPR from
    * the entry block across blocks and loops. */
   if (lower->cache.zero_vreg == AGX_APPLE9_VREG_INVALID ||
       lower->cache.zero_block != lower->program.current_block) {
      lower->cache.zero_vreg = apple9_dag_imm(lower, 0);
      lower->cache.zero_block = lower->program.current_block;
   }
   return lower->cache.zero_vreg;
}

static uint32_t
apple9_buffer_address(struct apple9_dag_lower *lower, unsigned argument)
{
   assert(lower->buffer_table);
   assert(argument < ARRAY_SIZE(lower->cache.binding_pointer));
   if (lower->cache.binding_pointer_block != lower->program.current_block) {
      lower->cache.binding_pointer_block = lower->program.current_block;
      memset(lower->cache.binding_pointer, 0xff, sizeof(lower->cache.binding_pointer));
   }
   if (lower->cache.binding_pointer[argument] != AGX_APPLE9_VREG_INVALID)
      return lower->cache.binding_pointer[argument];

   /* The draw's binding table is immutable even when its buffers are
    * writable. Cache only that pointer, and only within its defining block. */
   uint32_t index = apple9_dag_imm(lower, argument);
   if (index == AGX_APPLE9_VREG_INVALID)
      return index;
   const struct agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .flags = AGX_APPLE9_DEVICE_LOAD_HAS_NEXT,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
   };
   uint32_t address = a9_emit_device_load(
      &lower->program, lower->argument_base, index, 2, 32, &contract);
   if (address == AGX_APPLE9_VREG_INVALID)
      return AGX_APPLE9_VREG_INVALID;
   lower->cache.binding_pointer[argument] = address;
   return address;
}

static uint32_t
apple9_dag_emit_zero_hi16(struct apple9_dag_lower *lower, uint32_t value)
{
   if (value == AGX_APPLE9_VREG_INVALID)
      return value;
   return apple9_dag_emit(lower, AGX_APPLE9_VIR_ZERO_HI16, &value, 1, 0);
}

uint32_t
apple9_dag_system(struct apple9_dag_lower *lower,
                  struct apple9_system_source system)
{
   /* A read first emitted in one arm does not dominate sibling arms. */
   if (lower->cache.system_block != lower->program.current_block) {
      lower->cache.system_block = lower->program.current_block;
      memset(lower->cache.system_vreg, 0xff, sizeof(lower->cache.system_vreg));
   }
   if (lower->cache.system_vreg[system.selector] == AGX_APPLE9_VREG_INVALID) {
      if (system.zext16) {
         uint32_t sr_val = apple9_dag_emit(
            lower, AGX_APPLE9_VIR_GET_SR, NULL, 0, system.selector);
         if (sr_val != AGX_APPLE9_VREG_INVALID) {
            struct agx_apple9_vir_instr *sr =
               agx_apple9_block_last_instr(lower->program.current_block);
            sr->u.sr.is_16bit = true;
            sr->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
            sr_val = apple9_dag_emit_zero_hi16(lower, sr_val);
         }
         lower->cache.system_vreg[system.selector] = sr_val;
      } else {
         /* Multi-slot async GET_SR reaches r0..r95 and auto-compacts to the
          * 4-byte form when allocated below r64. */
         lower->cache.system_vreg[system.selector] =
            a9_get_sr_async(&lower->program, system.selector, 0x10);
      }
   }

   return lower->cache.system_vreg[system.selector];
}

static bool
apple9_dag_binary_lookup(nir_op op, enum agx_apple9_vir_opcode *out)
{
   static const struct {
      nir_op nir;
      enum agx_apple9_vir_opcode op;
   } map[] = {
      {nir_op_iadd, AGX_APPLE9_VIR_IADD},
      {nir_op_isub, AGX_APPLE9_VIR_ISUB},
      {nir_op_iand, AGX_APPLE9_VIR_IAND},
      {nir_op_ior,  AGX_APPLE9_VIR_IOR},
      {nir_op_ixor, AGX_APPLE9_VIR_IXOR},
      {nir_op_imin, AGX_APPLE9_VIR_IMIN},
      {nir_op_imax, AGX_APPLE9_VIR_IMAX},
      {nir_op_umin, AGX_APPLE9_VIR_UMIN},
      {nir_op_umax, AGX_APPLE9_VIR_UMAX},
      {nir_op_fmin, AGX_APPLE9_VIR_FMIN},
      {nir_op_fmax, AGX_APPLE9_VIR_FMAX},
      {nir_op_fadd, AGX_APPLE9_VIR_FADD},
      {nir_op_fsub, AGX_APPLE9_VIR_FSUB},
      {nir_op_fmul, AGX_APPLE9_VIR_FMUL},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(map); ++i) {
      if (map[i].nir == op) {
         *out = map[i].op;
         return true;
      }
   }
   return false;
}


/* A global address held by an even-aligned pair of preamble uniforms is the
 * memory instruction's uniform base, as native Metal addresses its buffer
 * arguments (device_load ..., u0_u1, r1). The base field names the pair by
 * half its first uniform, so no GPR pair is formed. */
static bool
apple9_uniform_address(const struct apple9_dag_lower *lower, nir_def *address,
                       unsigned *binding)
{
   unsigned word[2];
   for (unsigned c = 0; c < 2; ++c) {
      nir_scalar s = apple9_chase_trivial(nir_get_scalar(address, c));
      if (s.def->bit_size != 32 ||
          nir_def_instr_type(s.def) != nir_instr_type_intrinsic ||
          nir_def_as_intrinsic(s.def)->intrinsic != nir_intrinsic_load_preamble)
         return false;
      word[c] = lower->preamble_base +
                nir_intrinsic_base(nir_def_as_intrinsic(s.def)) + s.comp;
   }
   if ((word[0] & 1) || word[1] != word[0] + 1 ||
       word[1] >= agx_arch_uniform_word_count(lower->program.arch))
      return false;
   *binding = word[0] / 2;
   return true;
}

static uint32_t
apple9_lower_global_address(struct apple9_dag_lower *lower, nir_def *address)
{
   uint32_t pair[2];
   for (unsigned c = 0; c < 2; ++c) {
      pair[c] = apple9_lower_dag_scalar(lower, nir_get_scalar(address, c));
      if (pair[c] == AGX_APPLE9_VREG_INVALID)
         return pair[c];
   }
   /* Adjacent values, such as a loaded pointer or descriptor, already form
    * the pair when they begin a tuple (apple9_shared_dataflow). */
   if (pair[1] == pair[0] + 1)
      return pair[0];
   return agx_apple9_vir_emit_collect(&lower->program, pair, 2);
}

static bool
apple9_attach_indirect_address(struct agx_apple9_vir_program *program,
                               struct agx_apple9_vir_instr *ins,
                               uint32_t address)
{
   if (!ins || address >= program->value_count ||
       address + 1 >= program->value_count || ins->u.mem.global)
      return false;
   if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD && ins->nr_srcs == 1) {
      ins->immediate = 0;
   } else if (ins->op != AGX_APPLE9_VIR_DEVICE_STORE &&
              ins->op != AGX_APPLE9_VIR_DEVICE_ATOMIC) {
      return false;
   }
   ins->u.mem.global = true;
   if (!agx_apple9_vir_push_src(ins, a9_ssa(address)) ||
       !agx_apple9_vir_push_src(ins, a9_ssa(address + 1))) {
      program->error = AGX_COMPILE_OOM;
      return false;
   }
   agx_apple9_invalidate_uses(program);
   return true;
}

static uint32_t apple9_emit_dag_select_raw(struct apple9_dag_lower *lower,
                                           uint32_t cmp_a, uint32_t cmp_b,
                                           uint32_t if_true, uint32_t if_false,
                                           uint32_t immediate);
static uint32_t apple9_dag_shift_imm(struct apple9_dag_lower *lower, nir_op op,
                                     uint32_t source, unsigned amount);

static uint32_t
apple9_dag_hidden_load(struct apple9_dag_lower *lower, unsigned binding,
                       unsigned element)
{
   uint32_t index = apple9_dag_imm(lower, element);
   if (index == AGX_APPLE9_VREG_INVALID)
      return index;

   const struct agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
   };
   uint32_t value = a9_emit_device_load(&lower->program, binding, index, 1, 32,
                                        &contract);
   if (value == AGX_APPLE9_VREG_INVALID) {
      lower->reason = "could not emit an Apple9 hidden-resource load";
      return AGX_APPLE9_VREG_INVALID;
   }

   return value;
}

/* Both dispatch modes publish a pointer to three 32-bit group counts. */
static uint32_t
apple9_dag_num_workgroups(struct apple9_dag_lower *lower, unsigned component)
{
   if (component >= 3) {
      lower->reason = "Apple9 load_num_workgroups has an invalid component";
      return AGX_APPLE9_VREG_INVALID;
   }

   return apple9_dag_hidden_load(lower, lower->groups_argument, component);
}

uint32_t
apple9_lower_dag_source(struct apple9_dag_lower *lower, nir_scalar parent,
                        unsigned source)
{
   return apple9_lower_dag_scalar(
      lower, apple9_chase_trivial(nir_scalar_chase_alu_src(parent, source)));
}

static bool
apple9_chase_bf2f(nir_scalar s, nir_scalar *out, bool *neg)
{
   bool negated = false;
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fneg &&
       s.def->bit_size == 32) {
      negated = true;
      s = nir_scalar_chase_alu_src(s, 0);
   }
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_bf2f)
      return false;
   nir_scalar src = nir_scalar_chase_alu_src(s, 0);
   if (src.def->bit_size != 16)
      return false;
   if (negated && !neg)
      return false;
   *out = src;
   if (neg)
      *neg = negated;
   return true;
}

static bool
apple9_bf16_denorm_preserve(const struct apple9_dag_lower *lower)
{
   const uint32_t mode = lower->nir->info.float_controls_execution_mode;
   return nir_is_denorm_preserve(mode, 16) || nir_is_denorm_preserve(mode, 32);
}

static uint32_t
apple9_try_lower_f2bf_alu(struct apple9_dag_lower *lower, nir_scalar f2bf_s,
                          nir_scalar inner_s)
{
   if (apple9_bf16_denorm_preserve(lower) ||
       !nir_scalar_is_alu(inner_s) || inner_s.def->bit_size != 32 ||
       inner_s.def->num_components != 1 ||
       !list_is_singular(&inner_s.def->uses) ||
       nir_def_instr(inner_s.def)->block != nir_def_instr(f2bf_s.def)->block)
      return AGX_APPLE9_VREG_INVALID;

   nir_op iop = nir_scalar_alu_op(inner_s);
   nir_scalar a, b, c;
   enum agx_apple9_vir_opcode vop = AGX_APPLE9_VIR_BF2_PART;
   uint32_t bf_mode = AGX_APPLE9_BF2_ADD;
   unsigned arity = 2;
   if (iop == nir_op_fadd) {
      bool neg0 = false, neg1 = false;
      if (!apple9_chase_bf2f(nir_scalar_chase_alu_src(inner_s, 0), &a, &neg0) ||
          !apple9_chase_bf2f(nir_scalar_chase_alu_src(inner_s, 1), &b, &neg1) ||
          (neg0 && neg1))
         return AGX_APPLE9_VREG_INVALID;
      if (neg0) {
         nir_scalar tmp = a;
         a = b;
         b = tmp;
         bf_mode = AGX_APPLE9_BF2_SUB;
      } else {
         bf_mode = neg1 ? AGX_APPLE9_BF2_SUB : AGX_APPLE9_BF2_ADD;
      }
   } else if (iop == nir_op_fsub) {
      if (!apple9_chase_bf2f(nir_scalar_chase_alu_src(inner_s, 0), &a, NULL) ||
          !apple9_chase_bf2f(nir_scalar_chase_alu_src(inner_s, 1), &b, NULL))
         return AGX_APPLE9_VREG_INVALID;
      bf_mode = AGX_APPLE9_BF2_SUB;
   } else if (iop == nir_op_fmul) {
      if (!apple9_chase_bf2f(nir_scalar_chase_alu_src(inner_s, 0), &a, NULL) ||
          !apple9_chase_bf2f(nir_scalar_chase_alu_src(inner_s, 1), &b, NULL))
         return AGX_APPLE9_VREG_INVALID;
      bf_mode = AGX_APPLE9_BF2_MUL;
   } else if (iop == nir_op_ffma) {
      if (!apple9_chase_bf2f(nir_scalar_chase_alu_src(inner_s, 0), &a, NULL) ||
          !apple9_chase_bf2f(nir_scalar_chase_alu_src(inner_s, 1), &b, NULL) ||
          !apple9_chase_bf2f(nir_scalar_chase_alu_src(inner_s, 2), &c, NULL))
         return AGX_APPLE9_VREG_INVALID;
      vop = AGX_APPLE9_VIR_BFFMA_PART;
      bf_mode = 0;
      arity = 3;
   } else {
      return AGX_APPLE9_VREG_INVALID;
   }

   uint32_t srcs[3];
   srcs[0] = apple9_lower_dag_scalar(lower, a);
   srcs[1] = apple9_lower_dag_scalar(lower, b);
   if (srcs[0] == AGX_APPLE9_VREG_INVALID || srcs[1] == AGX_APPLE9_VREG_INVALID)
      return AGX_APPLE9_VREG_INVALID;
   if (arity == 3) {
      srcs[2] = apple9_lower_dag_scalar(lower, c);
      if (srcs[2] == AGX_APPLE9_VREG_INVALID)
         return AGX_APPLE9_VREG_INVALID;
   }
   uint32_t part = apple9_dag_emit(lower, vop, srcs, arity, bf_mode);
   return apple9_dag_emit_zero_hi16(lower, part);
}


bool
apple9_normalize_compare(nir_op op, struct apple9_compare *compare)
{
   switch (op) {
   case nir_op_feq:
      *compare =
         (struct apple9_compare){APPLE9_COMPARE_FLOAT, APPLE9_COMPARE_EQUAL};
      break;
   case nir_op_fneu:
      *compare = (struct apple9_compare){APPLE9_COMPARE_FLOAT,
                                         APPLE9_COMPARE_NOT_EQUAL};
      break;
   case nir_op_flt:
      *compare =
         (struct apple9_compare){APPLE9_COMPARE_FLOAT, APPLE9_COMPARE_LESS};
      break;
   case nir_op_fge:
      *compare = (struct apple9_compare){APPLE9_COMPARE_FLOAT,
                                         APPLE9_COMPARE_GREATER_EQUAL};
      break;
   case nir_op_ieq:
      *compare =
         (struct apple9_compare){APPLE9_COMPARE_INTEGER, APPLE9_COMPARE_EQUAL};
      break;
   case nir_op_ine:
      *compare = (struct apple9_compare){APPLE9_COMPARE_INTEGER,
                                         APPLE9_COMPARE_NOT_EQUAL};
      break;
   case nir_op_ilt:
      *compare =
         (struct apple9_compare){APPLE9_COMPARE_SIGNED, APPLE9_COMPARE_LESS};
      break;
   case nir_op_ige:
      *compare = (struct apple9_compare){APPLE9_COMPARE_SIGNED,
                                         APPLE9_COMPARE_GREATER_EQUAL};
      break;
   case nir_op_ult:
      *compare =
         (struct apple9_compare){APPLE9_COMPARE_UNSIGNED, APPLE9_COMPARE_LESS};
      break;
   case nir_op_uge:
      *compare = (struct apple9_compare){APPLE9_COMPARE_UNSIGNED,
                                         APPLE9_COMPARE_GREATER_EQUAL};
      break;
   default:
      return false;
   }

   return true;
}

static bool
apple9_select_condition(const struct apple9_compare *compare,
                        uint32_t *immediate)
{
   if (compare->domain == APPLE9_COMPARE_FLOAT) {
      switch (compare->relation) {
      case APPLE9_COMPARE_EQUAL:
      case APPLE9_COMPARE_NOT_EQUAL:
         *immediate = AGX_APPLE9_SELECT_FEQ | AGX_APPLE9_SELECT_EQUALITY;
         return true;
      case APPLE9_COMPARE_LESS:
         *immediate = AGX_APPLE9_SELECT_FLT;
         return true;
      case APPLE9_COMPARE_GREATER_EQUAL:
         *immediate = AGX_APPLE9_SELECT_FGT | AGX_APPLE9_SELECT_EQUALITY;
         return true;
      }
   } else if (compare->domain == APPLE9_COMPARE_UNSIGNED &&
              compare->relation == APPLE9_COMPARE_LESS) {
      *immediate = AGX_APPLE9_SELECT_ULT;
      return true;
   }

   return false;
}

static uint32_t
apple9_emit_dag_select_raw(struct apple9_dag_lower *lower, uint32_t cmp_a,
                           uint32_t cmp_b, uint32_t if_true, uint32_t if_false,
                           uint32_t immediate)
{
   uint32_t sources[4] = {cmp_a, cmp_b, if_true, if_false};
   for (unsigned i = 0; i < ARRAY_SIZE(sources); ++i) {
      if (sources[i] == AGX_APPLE9_VREG_INVALID)
         return AGX_APPLE9_VREG_INVALID;
   }

   return apple9_dag_emit(lower, AGX_APPLE9_VIR_SELECT, sources,
                                      ARRAY_SIZE(sources), immediate);
}

static uint32_t
apple9_emit_dag_select(struct apple9_dag_lower *lower, nir_scalar predicate,
                       uint32_t if_true, uint32_t if_false)
{
   predicate = apple9_chase_trivial(predicate);
   if (nir_def_instr_type(predicate.def) != nir_instr_type_alu) {
      lower->reason = "Apple9 DAG select requires a supported comparison";
      return AGX_APPLE9_VREG_INVALID;
   }

   struct apple9_compare compare;
   if (!apple9_normalize_compare(nir_scalar_alu_op(predicate), &compare)) {
      lower->reason = "Apple9 DAG select requires a supported comparison";
      return AGX_APPLE9_VREG_INVALID;
   }

   uint32_t cmp_a = apple9_lower_dag_source(lower, predicate, 0);
   uint32_t cmp_b = apple9_lower_dag_source(lower, predicate, 1);
   if (cmp_a == AGX_APPLE9_VREG_INVALID || cmp_b == AGX_APPLE9_VREG_INVALID)
      return AGX_APPLE9_VREG_INVALID;

   if (compare.domain == APPLE9_COMPARE_SIGNED) {
      bool ge = compare.relation == APPLE9_COMPARE_GREATER_EQUAL;
      return apple9_emit_dag_select_raw(lower, cmp_a, cmp_b,
                                        ge ? if_false : if_true,
                                        ge ? if_true : if_false,
                                        AGX_APPLE9_SELECT_ILT);
   }

   if (compare.domain == APPLE9_COMPARE_UNSIGNED &&
       compare.relation == APPLE9_COMPARE_GREATER_EQUAL) {
      return apple9_emit_dag_select_raw(lower, cmp_a, cmp_b, if_false, if_true,
                                        AGX_APPLE9_SELECT_ULT);
   }

   if (compare.domain == APPLE9_COMPARE_INTEGER) {
      /* The equality bit turns the integer less-than select into equality,
       * as Metal emits it. Inequality swaps the arms. Validated on T8132:
       * 11,271 operator/switch/loop/integer/subgroup CTS cases, while
       * IGT with the bit is not equality.
       */
      bool not_equal = compare.relation == APPLE9_COMPARE_NOT_EQUAL;
      return apple9_emit_dag_select_raw(
         lower, cmp_a, cmp_b, not_equal ? if_false : if_true,
         not_equal ? if_true : if_false,
         AGX_APPLE9_SELECT_ILT | AGX_APPLE9_SELECT_EQUALITY);
   }

   uint32_t immediate;
   if (!apple9_select_condition(&compare, &immediate)) {
      lower->reason = "Apple9 DAG select requires a supported comparison";
      return AGX_APPLE9_VREG_INVALID;
   }

   if (compare.domain == APPLE9_COMPARE_FLOAT &&
       compare.relation == APPLE9_COMPARE_NOT_EQUAL) {
      uint32_t temporary = if_true;
      if_true = if_false;
      if_false = temporary;
   }

   uint32_t result = apple9_emit_dag_select_raw(lower, cmp_a, cmp_b,
                                                if_true, if_false, immediate);
   if (result != AGX_APPLE9_VREG_INVALID &&
       compare.domain == APPLE9_COMPARE_FLOAT &&
       nir_scalar_chase_alu_src(predicate, 0).def->bit_size == 16) {
      struct agx_apple9_vir_instr *sel =
         agx_apple9_block_last_instr(lower->program.current_block);
      sel->half_op = true;
   }
   return result;
}

/* Keep ordinary Boolean SSA distinct from the transient predicate/mask state.
 * Metal follows the same split: comparisons may feed control directly, while
 * Boolean values that fan out or are combined are materialized as 0/1 GPRs.
 * This routine handles only pure ALU DAGs. Side-effecting short-circuit
 * expressions remain structured NIR control flow and are never speculated. */
uint32_t
apple9_lower_bool_scalar(struct apple9_dag_lower *lower, nir_scalar scalar)
{
   scalar = apple9_chase_trivial(scalar);
   if (scalar.def->bit_size != 1 || scalar.comp >= 4) {
      lower->reason = "Apple9 Boolean lowering requires a scalar i1 value";
      return AGX_APPLE9_VREG_INVALID;
   }

   const unsigned key = scalar.def->index * APPLE9_SSA_COMPONENTS + scalar.comp;
   if (key >= lower->ssa_map_count) {
      lower->reason =
         "Apple9 Boolean lowering encountered an invalid SSA index";
      return AGX_APPLE9_VREG_INVALID;
   }
   if (lower->ssa_to_vreg[key] != AGX_APPLE9_VREG_INVALID)
      return lower->ssa_to_vreg[key];

   uint32_t value = AGX_APPLE9_VREG_INVALID;
   if (nir_scalar_is_const(scalar)) {
      /* Rematerialize constant Booleans at each use, such as a phi edge copy
       * in its predecessor arm, rather than keeping one register live across
       * the program.
       */
      return apple9_dag_imm(lower, nir_scalar_as_uint(scalar) != 0);
   } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
              nir_def_as_intrinsic(scalar.def)->intrinsic ==
                 nir_intrinsic_load_preamble) {
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(scalar.def);
      unsigned word = nir_intrinsic_base(intr) + scalar.comp;
      if (scalar.def->bit_size != 1 ||
          word >= agx_arch_uniform_word_count(lower->program.arch) -
                  lower->preamble_base)
         return AGX_APPLE9_VREG_INVALID;
      /* Rematerialize 0/1 preamble Booleans at each use so uniform compares
       * fold into SELECT/predicate operands without pinning a GPR. */
      return apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR_UNIFORM, NULL, 0,
         lower->preamble_base + word);
   } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
              (nir_def_as_intrinsic(scalar.def)->intrinsic == nir_intrinsic_load_front_face ||
               nir_def_as_intrinsic(scalar.def)->intrinsic == nir_intrinsic_load_back_face_agx) &&
              lower->nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* The word read of selector 0xc5 reports back-facing. Convert to
       * NIR's front-facing Boolean, as in the upstream AGX convention. */
      uint32_t facing = apple9_dag_system(lower,
         (struct apple9_system_source){.selector = 0xc5});
      uint32_t zero = apple9_dag_zero(lower);
      bool back = nir_def_as_intrinsic(scalar.def)->intrinsic ==
                  nir_intrinsic_load_back_face_agx;
      uint32_t one = apple9_dag_imm(lower, 1);
      value = apple9_emit_dag_select_raw(lower, zero, facing,
         back ? one : zero, back ? zero : one, AGX_APPLE9_SELECT_ULT);
   } else if (nir_def_instr_type(scalar.def) == nir_instr_type_alu) {
      const nir_op op = nir_scalar_alu_op(scalar);
      struct apple9_compare compare;
      if (apple9_normalize_compare(op, &compare)) {
         uint32_t one = apple9_dag_imm(lower, 1);
         uint32_t zero = apple9_dag_zero(lower);
         if (one != AGX_APPLE9_VREG_INVALID && zero != AGX_APPLE9_VREG_INVALID)
            value = apple9_emit_dag_select(lower, scalar, one, zero);
      } else {
         switch (op) {
         case nir_op_b2b1: {
            /* Uniform Boolean storage is 32 bits; Boolean SSA uses 0/1. */
            uint32_t source = apple9_lower_dag_source(lower, scalar, 0);
            uint32_t one = apple9_dag_imm(lower, 1);
            uint32_t zero = apple9_dag_zero(lower);
            if (source != AGX_APPLE9_VREG_INVALID &&
                one != AGX_APPLE9_VREG_INVALID && zero != AGX_APPLE9_VREG_INVALID)
               value = apple9_emit_dag_select_raw(lower, zero, source, one, zero,
                                                   AGX_APPLE9_SELECT_ULT);
            break;
         }
         case nir_op_iand:
         case nir_op_ior:
         case nir_op_ixor: {
            /* With a comparison operand, one SELECT replaces its 0/1
             * materialization and the logic op: a | b = cmp ? 1 : b and
             * a & b = cmp ? b : 0. Chains of compares ORed together are common
             * in translated vertex shaders. Prefer a comparison no other user
             * has materialized.
             */
            int fuse = -1;
            for (unsigned s = 0; op != nir_op_ixor && s < 2; ++s) {
               nir_scalar src =
                  apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, s));
               struct apple9_compare compare;
               if (nir_def_instr_type(src.def) != nir_instr_type_alu ||
                   !apple9_normalize_compare(nir_scalar_alu_op(src), &compare))
                  continue;
               const unsigned src_key = src.def->index * APPLE9_SSA_COMPONENTS + src.comp;
               if (fuse < 0 || (src_key < lower->ssa_map_count &&
                                lower->ssa_to_vreg[src_key] ==
                                   AGX_APPLE9_VREG_INVALID))
                  fuse = s;
            }
            if (fuse >= 0) {
               uint32_t other = apple9_lower_bool_scalar(
                  lower, nir_scalar_chase_alu_src(scalar, 1 - fuse));
               uint32_t constant = op == nir_op_ior ? apple9_dag_imm(lower, 1)
                                                    : apple9_dag_zero(lower);
               nir_scalar compare = nir_scalar_chase_alu_src(scalar, fuse);
               if (other != AGX_APPLE9_VREG_INVALID &&
                   constant != AGX_APPLE9_VREG_INVALID)
                  value = op == nir_op_ior
                     ? apple9_emit_dag_select(lower, compare, constant, other)
                     : apple9_emit_dag_select(lower, compare, other, constant);
               break;
            }
            uint32_t sources[2] = {
               apple9_lower_bool_scalar(lower,
                                        nir_scalar_chase_alu_src(scalar, 0)),
               apple9_lower_bool_scalar(lower,
                                        nir_scalar_chase_alu_src(scalar, 1)),
            };
            if (sources[0] != AGX_APPLE9_VREG_INVALID &&
                sources[1] != AGX_APPLE9_VREG_INVALID) {
               enum agx_apple9_vir_opcode bin_op;
               if (apple9_dag_binary_lookup(op, &bin_op))
                  value = apple9_dag_emit(lower, bin_op, sources,
                                          ARRAY_SIZE(sources), 0);
            }
            break;
         }
         case nir_op_inot: {
            uint32_t source = apple9_lower_bool_scalar(
               lower, nir_scalar_chase_alu_src(scalar, 0));
            uint32_t one = apple9_dag_imm(lower, 1);
            uint32_t sources[2] = {source, one};
            if (source != AGX_APPLE9_VREG_INVALID &&
                one != AGX_APPLE9_VREG_INVALID)
               value = apple9_dag_emit(lower, AGX_APPLE9_VIR_IXOR, sources,
                                       ARRAY_SIZE(sources), 0);
            break;
         }
         case nir_op_bcsel: {
            uint32_t if_true = apple9_lower_bool_scalar(
               lower, nir_scalar_chase_alu_src(scalar, 1));
            uint32_t if_false = apple9_lower_bool_scalar(
               lower, nir_scalar_chase_alu_src(scalar, 2));
            nir_scalar predicate =
               apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 0));
            while (nir_def_instr_type(predicate.def) == nir_instr_type_alu &&
                   nir_scalar_alu_op(predicate) == nir_op_inot) {
               uint32_t temporary = if_true;
               if_true = if_false;
               if_false = temporary;
               predicate = apple9_chase_trivial(
                  nir_scalar_chase_alu_src(predicate, 0));
            }
            struct apple9_compare compare;
            if (nir_def_instr_type(predicate.def) == nir_instr_type_alu &&
                apple9_normalize_compare(nir_scalar_alu_op(predicate), &compare)) {
               value = apple9_emit_dag_select(lower, predicate, if_true, if_false);
               break;
            }
            uint32_t condition = apple9_lower_bool_scalar(lower, predicate);
            uint32_t zero = apple9_dag_zero(lower);
            value = apple9_emit_dag_select_raw(lower, zero, condition, if_true,
                                               if_false, AGX_APPLE9_SELECT_ULT);
            break;
         }
         default:
            break;
         }
      }
   }

   if (value == AGX_APPLE9_VREG_INVALID && lower->reason == NULL)
      lower->reason =
         "Apple9 Boolean lowering encountered an unsupported value";
   if (value != AGX_APPLE9_VREG_INVALID)
      lower->ssa_to_vreg[key] = value;
   return value;
}

static bool
apple9_bool_has_compare(const struct apple9_dag_lower *lower, nir_scalar s,
                        unsigned depth)
{
   s = apple9_chase_trivial(s);
   while (nir_def_instr_type(s.def) == nir_instr_type_alu &&
          nir_scalar_alu_op(s) == nir_op_inot)
      s = apple9_chase_trivial(nir_scalar_chase_alu_src(s, 0));
   if (nir_def_instr_type(s.def) != nir_instr_type_alu)
      return false;
   const nir_op op = nir_scalar_alu_op(s);
   struct apple9_compare cmp;
   if (apple9_normalize_compare(op, &cmp))
      return true;
   if ((op == nir_op_iand || op == nir_op_ior) && depth < 4 &&
       nir_def_instr(s.def)->block == lower->active_nir_block) {
      return apple9_bool_has_compare(lower, nir_scalar_chase_alu_src(s, 0),
                                     depth + 1) ||
             apple9_bool_has_compare(lower, nir_scalar_chase_alu_src(s, 1),
                                     depth + 1);
   }
   return false;
}

/* Lower bcsel(predicate, if_true, if_false) directly into chained SELECTs
 * without materializing intermediate 0/1 booleans for single-use block-local
 * iand/ior comparison trees:
 *   bcsel(a & b, T, F) = bcsel(a, bcsel(b, T, F), F)
 *   bcsel(a | b, T, F) = bcsel(a, T, bcsel(b, T, F))
 */
static uint32_t
apple9_emit_dag_bcsel_pred(struct apple9_dag_lower *lower, nir_scalar predicate,
                           uint32_t if_true, uint32_t if_false, unsigned depth,
                           bool dst_half)
{
   predicate = apple9_chase_trivial(predicate);
   while (nir_def_instr_type(predicate.def) == nir_instr_type_alu &&
          nir_scalar_alu_op(predicate) == nir_op_inot) {
      uint32_t temporary = if_true;
      if_true = if_false;
      if_false = temporary;
      predicate = apple9_chase_trivial(nir_scalar_chase_alu_src(predicate, 0));
   }
   uint32_t res = AGX_APPLE9_VREG_INVALID;
   struct apple9_compare compare;
   if (nir_def_instr_type(predicate.def) == nir_instr_type_alu) {
      const nir_op pred_op = nir_scalar_alu_op(predicate);
      if (apple9_normalize_compare(pred_op, &compare)) {
         res = apple9_emit_dag_select(lower, predicate, if_true, if_false);
         goto mark_half;
      }
      const unsigned pred_key =
         predicate.def->index * APPLE9_SSA_COMPONENTS + predicate.comp;
      if ((pred_op == nir_op_iand || pred_op == nir_op_ior) && depth < 4 &&
          nir_def_instr(predicate.def)->block == lower->active_nir_block &&
          list_is_singular(&predicate.def->uses) &&
          (pred_key >= lower->ssa_map_count ||
           lower->ssa_to_vreg[pred_key] == AGX_APPLE9_VREG_INVALID)) {
         nir_scalar s0 = nir_scalar_chase_alu_src(predicate, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(predicate, 1);
         if (apple9_bool_has_compare(lower, s0, depth + 1) ||
             apple9_bool_has_compare(lower, s1, depth + 1)) {
            uint32_t mid = apple9_emit_dag_bcsel_pred(lower, s1, if_true,
                                                      if_false, depth + 1,
                                                      dst_half);
            if (mid == AGX_APPLE9_VREG_INVALID)
               return mid;
            return pred_op == nir_op_iand
               ? apple9_emit_dag_bcsel_pred(lower, s0, mid, if_false,
                                            depth + 1, dst_half)
               : apple9_emit_dag_bcsel_pred(lower, s0, if_true, mid,
                                            depth + 1, dst_half);
         }
      }
   }
   uint32_t condition = apple9_lower_bool_scalar(lower, predicate);
   uint32_t zero = apple9_dag_zero(lower);
   if (condition == AGX_APPLE9_VREG_INVALID || zero == AGX_APPLE9_VREG_INVALID)
      return AGX_APPLE9_VREG_INVALID;
   res = apple9_emit_dag_select_raw(lower, zero, condition, if_true, if_false,
                                    AGX_APPLE9_SELECT_ULT);

mark_half:
   if (dst_half && lower->program.arch == AGX_ARCH_APPLE9 &&
       res != AGX_APPLE9_VREG_INVALID &&
       lower->program.current_block) {
      struct agx_apple9_vir_instr *last =
         agx_apple9_block_last_instr(lower->program.current_block);
      if (last && last->op == AGX_APPLE9_VIR_SELECT &&
          a9_dst_is_ssa(last->dst) && last->dst.value == res)
         last->dst.half = 1;
   }
   return res;
}

static uint32_t
apple9_dag_shift_imm(struct apple9_dag_lower *lower, nir_op op, uint32_t source,
                     unsigned amount)
{
   if (source == AGX_APPLE9_VREG_INVALID)
      return source;
   amount &= 31;
   if (amount == 0)
      return source;
   return apple9_dag_emit(lower,
      op == nir_op_ishr ? AGX_APPLE9_VIR_ISHR :
      op == nir_op_ushr ? AGX_APPLE9_VIR_USHR : AGX_APPLE9_VIR_ISHL,
      &source, 1, amount);
}

/* Unsigned bitfield extract (source >> offset) & (2^width - 1); width 0
 * keeps every bit above offset, a plain logical shift. */
static uint32_t
apple9_dag_extract(struct apple9_dag_lower *lower, uint32_t source,
                   unsigned offset, unsigned width)
{
   if (source == AGX_APPLE9_VREG_INVALID || (!offset && !width))
      return source;
   return apple9_dag_emit(lower, AGX_APPLE9_VIR_USHR, &source, 1,
                          offset | (width << AGX_APPLE9_SHIFT_WIDTH_SHIFT));
}

static uint32_t
apple9_dag_shift_variable(struct apple9_dag_lower *lower, nir_op op,
                          uint32_t source, nir_scalar shift, unsigned bits)
{
   uint32_t amount = apple9_lower_dag_scalar(lower, shift);
   if (source == AGX_APPLE9_VREG_INVALID || amount == AGX_APPLE9_VREG_INVALID)
      return AGX_APPLE9_VREG_INVALID;

   /* Hardware shifts saturate outside 0..31, whereas NIR masks the amount
    * to the operand width. Reuse an existing sufficiently narrow AND. */
   bool bounded = false;
   if (nir_def_instr_type(shift.def) == nir_instr_type_alu &&
       nir_scalar_alu_op(shift) == nir_op_iand) {
      for (unsigned s = 0; s < 2; ++s) {
         uint32_t mask;
         if (apple9_const_u32(nir_scalar_chase_alu_src(shift, s), &mask) &&
             mask < bits)
            bounded = true;
      }
   }
   if (!bounded) {
      uint32_t sources[] = {amount, apple9_dag_imm(lower, bits - 1)};
      amount = apple9_dag_emit(lower, AGX_APPLE9_VIR_IAND, sources, 2, 0);
   }
   if (amount == AGX_APPLE9_VREG_INVALID)
      return amount;
   uint32_t sources[] = {source, amount};
   return apple9_dag_emit(lower,
      op == nir_op_ishr ? AGX_APPLE9_VIR_ISHR :
      op == nir_op_ushr ? AGX_APPLE9_VIR_USHR : AGX_APPLE9_VIR_ISHL,
      sources, 2, 0);
}

/* Coefficient tuples are one asynchronous load, even when NIR consumes
 * multiple words. Publish the entire SSA tuple for later scalar consumers. */
static uint32_t
apple9_lower_coefficients(struct apple9_dag_lower *lower, nir_scalar scalar)
{
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(scalar.def);
   if (lower->nir->info.stage != MESA_SHADER_FRAGMENT ||
       scalar.def->bit_size != 32 || scalar.comp >= 3 ||
       nir_intrinsic_interp_mode(intr) != INTERP_MODE_FLAT ||
       !nir_src_is_const(intr->src[0]))
      return AGX_APPLE9_VREG_INVALID;
   unsigned location = nir_intrinsic_io_semantics(intr).location +
                       nir_src_as_uint(intr->src[0]);
   int index = agx_apple9_varying_index(lower->varyings, location,
                                   nir_intrinsic_component(intr));
   if (index < 0)
      return AGX_APPLE9_VREG_INVALID;
   agx_apple9_interp_mask_set(&lower->flat_mask, index);
   uint32_t base = a9_coefficients(&lower->program, index + 1);
   if (base == AGX_APPLE9_VREG_INVALID)
      return base;
   for (unsigned c = 0; c < 3; ++c)
      lower->ssa_to_vreg[intr->def.index * APPLE9_SSA_COMPONENTS + c] = base + c;
   return base + scalar.comp;
}

/* Coefficients after 1/W, the varyings, primitive ID, depth and the point
 * coordinates: two perspective and then two linear barycentric weights, as
 * used, followed by one raw-vertex coefficient per per-vertex scalar.
 */
static unsigned
apple9_extra_coefficient_base(const struct apple9_dag_lower *lower)
{
   return 1 + lower->varyings->count + lower->reads_primitive_id +
          lower->reads_z + 2 * lower->reads_point_coord;
}

int
apple9_per_vertex_slot(const struct apple9_dag_lower *lower, int index)
{
   for (unsigned i = 0; i < lower->per_vertex_count; ++i) {
      if (lower->per_vertex[i] == index)
         return i;
   }
   return -1;
}

/* Interpolate one coefficient at the pixel centre, or at `position` when it
 * is valid, perspective-correct unless `linear`. */
static uint32_t
apple9_emit_interpolation(struct apple9_dag_lower *lower, unsigned coefficient,
                          uint32_t position, bool linear)
{
   bool at_position = position != AGX_APPLE9_VREG_INVALID;
   if (linear) {
      return apple9_dag_emit(lower, AGX_APPLE9_VIR_ITER,
                             at_position ? &position : NULL, at_position,
                             coefficient);
   }
   uint32_t reciprocal;
   /* A reciprocal first emitted in one arm does not dominate sibling arms.
    * Reuse a top-level reciprocal across dominated blocks, and otherwise
    * reuse only within the block where it was computed. */
   if (!at_position &&
       lower->perspective_root_reciprocal != AGX_APPLE9_VREG_INVALID) {
      reciprocal = lower->perspective_root_reciprocal;
   } else if (!at_position &&
              lower->cache.perspective_block == lower->program.current_block) {
      reciprocal = lower->cache.perspective_reciprocal;
   } else {
      uint32_t denominator = apple9_dag_emit(
         lower, AGX_APPLE9_VIR_ITER, at_position ? &position : NULL,
         at_position, 0);
      reciprocal = apple9_dag_emit(lower, AGX_APPLE9_VIR_FRCP, &denominator, 1, 3);
      if (!at_position) {
         if (!lower->mask_depth && !lower->loop_depth && !lower->object_region)
            lower->perspective_root_reciprocal = reciprocal;
         lower->cache.perspective_reciprocal = reciprocal;
         lower->cache.perspective_block = lower->program.current_block;
      }
   }
   uint32_t value = apple9_dag_emit(
      lower, AGX_APPLE9_VIR_ITER,
      at_position ? &position : NULL, at_position, coefficient);
   /* Keep raw varyings available to homogeneous clipping. Native shade-7
    * coefficients pair with a coefficient-aware projective multiply, which
    * handles the rasterizer's primitive-constant representation. */
   uint32_t src[] = {value, reciprocal};
   return apple9_dag_emit(lower, AGX_APPLE9_VIR_FMUL_PROJECT, src, 2, coefficient);
}

static uint32_t
apple9_lower_interpolated_input(struct apple9_dag_lower *lower,
                                nir_scalar scalar)
{
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(scalar.def);
   bool flat = intr->intrinsic == nir_intrinsic_load_input;
   nir_intrinsic_instr *bary = flat ? NULL : nir_src_as_intrinsic(intr->src[0]);
   unsigned offset = flat ? 0 : 1;
   bool at_position = bary &&
      (bary->intrinsic == nir_intrinsic_load_barycentric_centroid ||
       bary->intrinsic == nir_intrinsic_load_barycentric_at_sample);
   bool linear =
      bary && nir_intrinsic_interp_mode(bary) == INTERP_MODE_NOPERSPECTIVE;
   /* Legacy color inputs retain NONE for glShadeModel. The state tracker
    * lowers GL_FLAT to load_input because caps.flatshade is false; remaining
    * NONE inputs therefore use the same perspective contract as SMOOTH. */
   const unsigned component = nir_intrinsic_component(intr) + scalar.comp;
   if (lower->nir->info.stage != MESA_SHADER_FRAGMENT ||
       scalar.def->bit_size != 32 || component >= 4 ||
       !nir_src_is_const(intr->src[offset]) ||
       (!flat &&
        (!bary || (!at_position && bary->intrinsic != nir_intrinsic_load_barycentric_pixel) ||
         (!linear && nir_intrinsic_interp_mode(bary) != INTERP_MODE_SMOOTH &&
          nir_intrinsic_interp_mode(bary) != INTERP_MODE_NONE)))) {
      lower->reason =
         "Apple9 fragment input requires center/centroid/sample smooth, linear, or flat 32-bit user varyings";
      return AGX_APPLE9_VREG_INVALID;
   }
   unsigned location = nir_intrinsic_io_semantics(intr).location +
                       nir_src_as_uint(intr->src[offset]);
   int index = agx_apple9_varying_index(lower->varyings, location, component);
   if (index < 0 && flat && location == VARYING_SLOT_PRIMITIVE_ID &&
       component == 0 && lower->reads_primitive_id)
      return a9_iter_flat(&lower->program, lower->varyings->count + 1);
   if (index < 0) {
      lower->reason = "Apple9 fragment input is not written by the vertex stage";
      return AGX_APPLE9_VREG_INVALID;
   }
   unsigned cf = lower->cf_base ? (lower->cf_base + (unsigned)index) : ((unsigned)index + 1);
   if (flat) {
      agx_apple9_interp_mask_set(&lower->flat_mask, index);
      return a9_iter_flat(&lower->program, cf);
   }
   uint32_t position = at_position ? apple9_lower_dag_scalar(
      lower, nir_get_scalar(&bary->def, 0)) : AGX_APPLE9_VREG_INVALID;
   if (linear)
      agx_apple9_interp_mask_set(&lower->linear_mask, index);
   return apple9_emit_interpolation(lower, cf, position, linear);
}

/* Interpolation position for centroid and per-sample interpolation. */
static uint32_t
apple9_interpolation_position(struct apple9_dag_lower *lower,
                              nir_intrinsic_instr *bary, bool at_sample)
{
   uint32_t coverage;
   if (at_sample) {
      coverage = apple9_lower_dag_scalar(lower,
                                         nir_get_scalar(bary->src[0].ssa, 0));
   } else {
      coverage = a9_get_sr_async(&lower->program, 0xc2, 0x10);
   }
   return apple9_dag_emit(lower, AGX_APPLE9_VIR_INTERPOLATION_POSITION, &coverage, 1,
                          at_sample);
}

/* The first two barycentric weights come from the rasterizer's barycentric
 * coefficients; the third is computed in NIR. */
static uint32_t
apple9_lower_barycentric_weight(struct apple9_dag_lower *lower,
                                nir_scalar scalar)
{
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(scalar.def);
   bool linear = nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE;
   if (!lower->varyings || scalar.def->bit_size != 32 || scalar.comp >= 2 ||
       !(lower->barycentric_mask & (linear ? 2 : 1))) {
      lower->reason = "Apple9 barycentric weights take two 32-bit components";
      return AGX_APPLE9_VREG_INVALID;
   }
   unsigned coefficient = apple9_extra_coefficient_base(lower) + scalar.comp +
      (linear && (lower->barycentric_mask & 1) ? 2 : 0);
   uint32_t position = AGX_APPLE9_VREG_INVALID;
   if (intr->intrinsic == nir_intrinsic_load_barycentric_coord_centroid ||
       intr->intrinsic == nir_intrinsic_load_barycentric_coord_at_sample) {
      position = apple9_interpolation_position(
         lower, intr,
         intr->intrinsic == nir_intrinsic_load_barycentric_coord_at_sample);
      if (position == AGX_APPLE9_VREG_INVALID)
         return AGX_APPLE9_VREG_INVALID;
   }
   return apple9_emit_interpolation(lower, coefficient, position, linear);
}

/* A per-vertex scalar's coefficient holds the raw values of vertices 0, 1
 * and 2 as its plane terms. */
static uint32_t
apple9_lower_input_vertex(struct apple9_dag_lower *lower, nir_scalar scalar)
{
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(scalar.def);
   if (!lower->varyings || scalar.def->bit_size != 32 ||
       !nir_src_is_const(intr->src[0]) || !nir_src_is_const(intr->src[1]) ||
       nir_src_as_uint(intr->src[0]) > 2) {
      lower->reason =
         "Apple9 per-vertex inputs need constant vertices and 32-bit scalars";
      return AGX_APPLE9_VREG_INVALID;
   }
   unsigned location = nir_intrinsic_io_semantics(intr).location +
                       nir_src_as_uint(intr->src[1]);
   int index = agx_apple9_varying_index(lower->varyings, location,
                                    nir_intrinsic_component(intr) + scalar.comp);
   int slot = index < 0 ? -1 : apple9_per_vertex_slot(lower, index);
   if (slot < 0) {
      lower->reason = "Apple9 per-vertex input is not written by the vertex stage";
      return AGX_APPLE9_VREG_INVALID;
   }
   unsigned coefficient = apple9_extra_coefficient_base(lower) +
      2 * util_bitcount(lower->barycentric_mask) + slot;
   uint32_t base = a9_coefficients(&lower->program, coefficient);
   if (base == AGX_APPLE9_VREG_INVALID)
      return base;
   return base + nir_src_as_uint(intr->src[0]);
}

static unsigned
apple9_shared_align(const nir_intrinsic_instr *intr, unsigned src_idx,
                    unsigned offset_B)
{
   if (nir_src_is_const(intr->src[src_idx])) {
      unsigned addr = nir_src_as_uint(intr->src[src_idx]) + offset_B;
      return nir_combined_align(16, addr & 15u);
   }
   unsigned mul = nir_intrinsic_align_mul(intr);
   if (!mul)
      return 1;
   unsigned off = (nir_intrinsic_align_offset(intr) + offset_B) & (mul - 1u);
   return nir_combined_align(mul, off);
}

static uint32_t
apple9_shared_index(struct apple9_dag_lower *lower, uint32_t base,
                    unsigned offset_B, unsigned shift)
{
   uint32_t address = base;
   if (offset_B) {
      uint32_t add[] = {address, apple9_dag_imm(lower, offset_B)};
      address = apple9_dag_emit(lower, AGX_APPLE9_VIR_IADD, add, 2, 0);
   }
   if (address == AGX_APPLE9_VREG_INVALID || !shift)
      return address;
   return apple9_dag_shift_imm(lower, nir_op_ushr, address, shift);
}

/* Fold constant shared-memory byte displacements (0..8191) directly into the
 * hardware 13-bit immediate byte offset of SHARED_LOAD/SHARED_STORE when the
 * remaining dynamic byte address preserves element alignment. */
static uint32_t
apple9_shared_address(struct apple9_dag_lower *lower,
                      const nir_intrinsic_instr *intr, unsigned src_idx,
                      unsigned offset_B, unsigned shift, int16_t *imm_offset)
{
   *imm_offset = 0;
   const unsigned elem_bytes = 1u << shift;
   nir_scalar base_s =
      apple9_chase_trivial(nir_get_scalar(intr->src[src_idx].ssa, 0));
   uint32_t const_base = 0;
   if (apple9_const_u32(base_s, &const_base)) {
      uint64_t total = (uint64_t)const_base + offset_B;
      if (total < 8192) {
         *imm_offset = (int16_t)total;
         return apple9_dag_zero(lower);
      }
      uint32_t base = apple9_dag_imm(lower, const_base);
      return apple9_shared_index(lower, base, offset_B, shift);
   }

   nir_scalar dyn_s = base_s;
   uint64_t total = offset_B;
   if (nir_def_instr_type(base_s.def) == nir_instr_type_alu &&
       nir_scalar_alu_op(base_s) == nir_op_iadd) {
      for (unsigned s = 0; s < 2; ++s) {
         uint32_t c = 0;
         if (apple9_const_u32(nir_scalar_chase_alu_src(base_s, s), &c) &&
             c < 8192 && total + c < 8192) {
            dyn_s = apple9_chase_trivial(
               nir_scalar_chase_alu_src(base_s, 1 - s));
            total += c;
            break;
         }
      }
   }

   if (total > 0 && (total & (elem_bytes - 1u)) == 0 &&
       apple9_shared_align(intr, src_idx, offset_B) >= elem_bytes) {
      uint32_t hi_base = (uint32_t)(total & ~8191ULL);
      uint32_t lo_imm = (uint32_t)(total & 8191ULL);
      uint32_t dyn = apple9_lower_dag_scalar(lower, dyn_s);
      if (dyn == AGX_APPLE9_VREG_INVALID)
         return AGX_APPLE9_VREG_INVALID;
      uint32_t idx =
         shift ? apple9_dag_shift_imm(lower, nir_op_ushr, dyn, shift) : dyn;
      if (idx == AGX_APPLE9_VREG_INVALID)
         return AGX_APPLE9_VREG_INVALID;
      if (hi_base) {
         uint32_t add[] = {idx, apple9_dag_imm(lower, hi_base >> shift)};
         idx = apple9_dag_emit(lower, AGX_APPLE9_VIR_IADD, add, 2, 0);
         if (idx == AGX_APPLE9_VREG_INVALID)
            return AGX_APPLE9_VREG_INVALID;
      }
      *imm_offset = (int16_t)lo_imm;
      return idx;
   }

   uint32_t base = apple9_lower_dag_scalar(lower, base_s);
   if (base == AGX_APPLE9_VREG_INVALID)
      return AGX_APPLE9_VREG_INVALID;
   return apple9_shared_index(lower, base, offset_B, shift);
}

static uint32_t
apple9_pack_u16x2(struct apple9_dag_lower *lower, uint32_t lo, uint32_t hi)
{
   if (lower->program.arch == AGX_ARCH_APPLE10) {
      uint32_t lo16 = apple9_dag_emit_zero_hi16(lower, lo);
      uint32_t hi16 = apple9_dag_shift_imm(lower, nir_op_ishl, hi, 16);
      if (lo16 == AGX_APPLE9_VREG_INVALID || hi16 == AGX_APPLE9_VREG_INVALID)
         return AGX_APPLE9_VREG_INVALID;
      uint32_t pair[2] = {lo16, hi16};
      return apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, pair, 2, 0);
   }
   /* Pack two 16-bit half values into a 32-bit GPR via VIR_PACK_2X16 so the
    * half-register allocator can coalesce (lo, hi) directly into (rNl, rNh)
    * with zero instructions (or a single 4B MOV16 per uncoalesced half). */
   uint32_t pair[2] = {lo, hi};
   return apple9_dag_emit(lower, AGX_APPLE9_VIR_PACK_2X16, pair, 2, 0);
}

bool
apple9_subgroup_reduce_op(enum agx_arch arch, nir_op op, unsigned bits,
                          bool scan, uint32_t float_controls,
                          enum agx_apple9_subgroup_reduce_op *out)
{
   enum agx_apple9_subgroup_reduce_op resolved;
   switch (op) {
   case nir_op_iand:
      if (scan || (bits != 16 && bits != 32))
         return false;
      resolved = AGX_APPLE9_SUBGROUP_REDUCE_AND;
      break;
   case nir_op_ior:
      if (scan || (bits != 16 && bits != 32))
         return false;
      resolved = AGX_APPLE9_SUBGROUP_REDUCE_OR;
      break;
   case nir_op_ixor:
      if (scan || (bits != 16 && bits != 32))
         return false;
      resolved = AGX_APPLE9_SUBGROUP_REDUCE_XOR;
      break;
   case nir_op_iadd:
      if (bits != 16 && bits != 32)
         return false;
      resolved = AGX_APPLE9_SUBGROUP_REDUCE_IADD;
      break;
   case nir_op_imin:
      if (scan || (bits != 16 && bits != 32))
         return false;
      resolved = AGX_APPLE9_SUBGROUP_REDUCE_IMIN;
      break;
   case nir_op_imax:
      if (scan || (bits != 16 && bits != 32))
         return false;
      resolved = AGX_APPLE9_SUBGROUP_REDUCE_IMAX;
      break;
   case nir_op_umin:
      if (scan || (bits != 16 && bits != 32))
         return false;
      resolved = AGX_APPLE9_SUBGROUP_REDUCE_UMIN;
      break;
   case nir_op_umax:
      if (scan || (bits != 16 && bits != 32))
         return false;
      resolved = AGX_APPLE9_SUBGROUP_REDUCE_UMAX;
      break;
   case nir_op_fadd:
      if (bits == 32 && !nir_is_denorm_preserve(float_controls, 32)) {
         resolved = AGX_APPLE9_SUBGROUP_REDUCE_FADD;
      } else if (bits == 16 && agx_arch_has_f16_add_reduce(arch) &&
                 !nir_is_denorm_flush_to_zero(float_controls, 16)) {
         resolved = AGX_APPLE9_SUBGROUP_REDUCE_HADD;
      } else {
         return false;
      }
      break;
   case nir_op_fmul:
      if (bits == 32 && !nir_is_denorm_preserve(float_controls, 32)) {
         resolved = AGX_APPLE9_SUBGROUP_REDUCE_FMUL;
      } else {
         return false;
      }
      break;
   case nir_op_fmin:
      if (scan)
         return false;
      if (bits == 32 && !nir_is_denorm_preserve(float_controls, 32)) {
         resolved = AGX_APPLE9_SUBGROUP_REDUCE_FMIN;
      } else if (bits == 16 && !nir_is_denorm_flush_to_zero(float_controls, 16)) {
         resolved = AGX_APPLE9_SUBGROUP_REDUCE_HMIN;
      } else {
         return false;
      }
      break;
   case nir_op_fmax:
      if (scan)
         return false;
      if (bits == 32 && !nir_is_denorm_preserve(float_controls, 32)) {
         resolved = AGX_APPLE9_SUBGROUP_REDUCE_FMAX;
      } else if (bits == 16 && !nir_is_denorm_flush_to_zero(float_controls, 16)) {
         resolved = AGX_APPLE9_SUBGROUP_REDUCE_HMAX;
      } else {
         return false;
      }
      break;
   default:
      return false;
   }
   if (out)
      *out = resolved;
   return true;
}

static bool
apple9_scalar_bounded_u5(nir_scalar s)
{
   s = apple9_chase_trivial(s);
   uint32_t c;
   if (apple9_const_u32(s, &c))
      return c <= 31;
   if (nir_def_instr_type(s.def) != nir_instr_type_alu)
      return false;
   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_iand || op == nir_op_umin) {
      for (unsigned i = 0; i < 2; ++i) {
         if (apple9_const_u32(nir_scalar_chase_alu_src(s, i), &c) && c <= 31)
            return true;
      }
   }
   return false;
}

static bool
apple9_match_negated_shift(nir_scalar expr, nir_scalar shift)
{
   expr = apple9_chase_trivial(expr);
   if (nir_def_instr_type(expr.def) != nir_instr_type_alu)
      return false;
   nir_op op = nir_scalar_alu_op(expr);
   if (op == nir_op_iand) {
      for (unsigned i = 0; i < 2; ++i) {
         uint32_t mask;
         if (apple9_const_u32(nir_scalar_chase_alu_src(expr, i), &mask) &&
             mask == 31) {
            expr = apple9_chase_trivial(nir_scalar_chase_alu_src(expr, 1 - i));
            if (nir_def_instr_type(expr.def) != nir_instr_type_alu)
               return false;
            op = nir_scalar_alu_op(expr);
            break;
         }
      }
   }
   if (op == nir_op_ineg)
      return nir_scalar_equal(
         apple9_chase_trivial(nir_scalar_chase_alu_src(expr, 0)), shift);
   if (op == nir_op_isub) {
      uint32_t lhs;
      if (apple9_const_u32(nir_scalar_chase_alu_src(expr, 0), &lhs) &&
          (lhs == 0 || lhs == 32) &&
          nir_scalar_equal(
             apple9_chase_trivial(nir_scalar_chase_alu_src(expr, 1)), shift))
         return true;
   }
   if (op == nir_op_iadd) {
      for (unsigned i = 0; i < 2; ++i) {
         uint32_t lhs;
         nir_scalar neg =
            apple9_chase_trivial(nir_scalar_chase_alu_src(expr, 1 - i));
         if (apple9_const_u32(nir_scalar_chase_alu_src(expr, i), &lhs) &&
             lhs == 32 &&
             nir_def_instr_type(neg.def) == nir_instr_type_alu &&
             nir_scalar_alu_op(neg) == nir_op_ineg &&
             nir_scalar_equal(
                apple9_chase_trivial(nir_scalar_chase_alu_src(neg, 0)), shift))
            return true;
      }
   }
   return false;
}

/* Match 32-bit guarded dynamic funnel shift right / rotate:
 *   s == 0 ? lo : ((hi << (32 - s)) | (lo >> s))
 * where s is provably in 0..31. Hardware EXTR computes ((hi << 32 | lo) >> s),
 * which already returns lo when s == 0. */
static bool
apple9_match_dynamic_extr(nir_scalar scalar, nir_scalar *hi_out,
                          nir_scalar *lo_out, nir_scalar *shift_out)
{
   if (scalar.def->bit_size != 32)
      return false;
   nir_scalar pred = apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 0));
   nir_scalar t_arm = apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 1));
   nir_scalar f_arm = apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 2));
   while (nir_def_instr_type(pred.def) == nir_instr_type_alu &&
          nir_scalar_alu_op(pred) == nir_op_inot) {
      nir_scalar tmp = t_arm;
      t_arm = f_arm;
      f_arm = tmp;
      pred = apple9_chase_trivial(nir_scalar_chase_alu_src(pred, 0));
   }
   if (nir_def_instr_type(pred.def) != nir_instr_type_alu)
      return false;
   nir_op cmp = nir_scalar_alu_op(pred);
   if (cmp != nir_op_ieq && cmp != nir_op_ine)
      return false;
   nir_scalar shift = {0};
   bool found_zero = false;
   for (unsigned i = 0; i < 2; ++i) {
      uint32_t c;
      if (apple9_const_u32(nir_scalar_chase_alu_src(pred, i), &c) && c == 0) {
         shift = apple9_chase_trivial(nir_scalar_chase_alu_src(pred, 1 - i));
         found_zero = true;
         break;
      }
   }
   if (!found_zero || shift.def->bit_size != 32 ||
       !apple9_scalar_bounded_u5(shift))
      return false;
   /* nir_opt_algebraic strips (& 31) from shift counts while leaving the
    * zero-guard test on (raw & 31). Accept either the masked or unmasked
    * shift operand in the shift expressions. */
   nir_scalar raw_shift = shift;
   bool has_raw_shift = false;
   if (nir_def_instr_type(shift.def) == nir_instr_type_alu &&
       nir_scalar_alu_op(shift) == nir_op_iand) {
      for (unsigned i = 0; i < 2; ++i) {
         uint32_t mask;
         if (apple9_const_u32(nir_scalar_chase_alu_src(shift, i), &mask) &&
             mask == 31) {
            raw_shift =
               apple9_chase_trivial(nir_scalar_chase_alu_src(shift, 1 - i));
            has_raw_shift = true;
            break;
         }
      }
   }
   nir_scalar zero_arm = cmp == nir_op_ieq ? t_arm : f_arm;
   nir_scalar nz_arm = cmp == nir_op_ieq ? f_arm : t_arm;
   if (nir_def_instr_type(nz_arm.def) != nir_instr_type_alu ||
       nir_scalar_alu_op(nz_arm) != nir_op_ior)
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar shl = apple9_chase_trivial(nir_scalar_chase_alu_src(nz_arm, i));
      nir_scalar shr =
         apple9_chase_trivial(nir_scalar_chase_alu_src(nz_arm, 1 - i));
      if (nir_def_instr_type(shl.def) != nir_instr_type_alu ||
          nir_def_instr_type(shr.def) != nir_instr_type_alu ||
          nir_scalar_alu_op(shl) != nir_op_ishl ||
          nir_scalar_alu_op(shr) != nir_op_ushr)
         continue;
      nir_scalar lo = apple9_chase_trivial(nir_scalar_chase_alu_src(shr, 0));
      nir_scalar shr_amt =
         apple9_chase_trivial(nir_scalar_chase_alu_src(shr, 1));
      bool shr_matches = nir_scalar_equal(shr_amt, shift) ||
                         (has_raw_shift && nir_scalar_equal(shr_amt, raw_shift));
      if (!nir_scalar_equal(lo, zero_arm) || !shr_matches)
         continue;
      nir_scalar shl_amt = nir_scalar_chase_alu_src(shl, 1);
      bool shl_matches = apple9_match_negated_shift(shl_amt, shift) ||
                         (has_raw_shift &&
                          apple9_match_negated_shift(shl_amt, raw_shift));
      if (!shl_matches)
         continue;
      *hi_out = apple9_chase_trivial(nir_scalar_chase_alu_src(shl, 0));
      *lo_out = lo;
      *shift_out = shift;
      return true;
   }
   return false;
}

uint32_t
apple9_lower_dag_scalar(struct apple9_dag_lower *lower, nir_scalar scalar)
{
   scalar = apple9_chase_trivial(scalar);
   if (scalar.def->bit_size == 1)
      return apple9_lower_bool_scalar(lower, scalar);
   bool wide_product = scalar.def->bit_size == 64 &&
      nir_def_instr_type(scalar.def) == nir_instr_type_alu &&
      (nir_scalar_alu_op(scalar) == nir_op_imul_2x32_64 ||
       nir_scalar_alu_op(scalar) == nir_op_umul_2x32_64);
   if ((scalar.def->bit_size != 8 && scalar.def->bit_size != 16 &&
        scalar.def->bit_size != 32 && !wide_product) ||
       scalar.comp >= APPLE9_SSA_COMPONENTS) {
      lower->reason =
         "Apple9 DAG compiler supports 8-, 16- and 32-bit scalar components";
      return AGX_APPLE9_VREG_INVALID;
   }

   unsigned key = scalar.def->index * APPLE9_SSA_COMPONENTS + scalar.comp;
   if (key >= lower->ssa_map_count) {
      lower->reason = "Apple9 DAG compiler encountered an invalid SSA index";
      return AGX_APPLE9_VREG_INVALID;
   }
   if (lower->ssa_to_vreg[key] != AGX_APPLE9_VREG_INVALID)
      return lower->ssa_to_vreg[key];

   uint32_t value = AGX_APPLE9_VREG_INVALID;
   uint32_t constant;
   if (nir_scalar_is_const(scalar)) {
      constant = nir_scalar_as_uint(scalar);
      if (scalar.def->bit_size < 32)
         constant &= BITFIELD_MASK(scalar.def->bit_size);
      if (constant == 0 && lower->structured_cf)
         return apple9_dag_zero(lower);
      value = apple9_dag_imm(lower, constant);
   } else if (nir_def_instr_type(scalar.def) == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(nir_def_instr(scalar.def));
      if (!apple9_texture_supported(tex)) {
         lower->reason = "Apple9 requires a non-shadow FP32 2D sample or integer texel fetch";
         return AGX_APPLE9_VREG_INVALID;
      }
      int coord_source = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      uint32_t coords[4];
      for (unsigned c = 0; c < tex->coord_components; ++c)
         coords[c] = apple9_lower_dag_scalar(
            lower, nir_get_scalar(tex->src[coord_source].src.ssa, c));
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
         uint32_t major = a9_tuple(&lower->program, AGX_APPLE9_VIR_CUBE, 2, coords, 3, 0);
         uint32_t u = a9_alu3(&lower->program, AGX_APPLE9_VIR_CUBE, coords[0], coords[1],
                              coords[2], 1);
         uint32_t v = a9_alu3(&lower->program, AGX_APPLE9_VIR_CUBE, coords[0], coords[1],
                              coords[2], 2);
         if (major == AGX_APPLE9_VREG_INVALID || u == AGX_APPLE9_VREG_INVALID ||
             v == AGX_APPLE9_VREG_INVALID)
            return AGX_APPLE9_VREG_INVALID;
         uint32_t reciprocal = apple9_dag_emit(lower, AGX_APPLE9_VIR_FRCP, &major, 1, 2);
         uint32_t sources[] = {u, reciprocal, apple9_dag_imm(lower, 0x3f000000)};
         coords[0] = apple9_dag_emit(lower, AGX_APPLE9_VIR_FMA, sources, 3, 0);
         sources[0] = v;
         coords[1] = apple9_dag_emit(lower, AGX_APPLE9_VIR_FMA, sources, 3, 0);
         /* The face operation only defines the low half of its second GPR. */
         sources[0] = major + 1;
         sources[1] = apple9_dag_imm(lower, 0xffff);
         coords[2] = apple9_dag_emit(lower, AGX_APPLE9_VIR_IAND, sources, 2, 0);
      }
      uint32_t layer_or_face = tex->coord_components >= 3 ? coords[2] : 0;
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && tex->is_array) {
         uint32_t face = coords[2], cube = coords[3];
         uint32_t sources[] = {cube, apple9_dag_imm(lower, 6), face};
         if (tex->backend_flags & AGX_APPLE9_TEXTURE_CUBE_AS_ARRAY) {
            /* Seamful cube arrays sample faces as 2D array layers,
             * layer = 6 * cube + face. */
            layer_or_face = apple9_dag_emit(lower, AGX_APPLE9_VIR_IMAD, sources, 3, 0);
            coords[2] = layer_or_face;
         } else {
            /* Native cube arrays read the cube index from bits 0-11 and
             * the face from bits 12-14 of the packed LOD word. */
            sources[0] = face;
            sources[1] = apple9_dag_imm(lower, 1u << 12);
            sources[2] = cube;
            layer_or_face = apple9_dag_emit(lower, AGX_APPLE9_VIR_IMAD, sources, 3, 0);
         }
      }
      if (tex->is_shadow) {
         int comparator = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
         coords[2] = apple9_lower_dag_scalar(lower,
            nir_get_scalar(tex->src[comparator].src.ssa, 0));
      }
      unsigned texture = util_bitcount(lower->texture_mask &
                                       BITFIELD_MASK(tex->texture_index));
      /* Table indices are emitted before the sample that reads them. */
      uint32_t handles[2];
      unsigned handle_count = 0;
      for (unsigned h = 0; h < 2; ++h) {
         int src = nir_tex_instr_src_index(
            tex, h ? nir_tex_src_sampler_handle : nir_tex_src_texture_handle);
         if (src >= 0)
            handles[handle_count++] = apple9_lower_dag_scalar(
               lower, nir_get_scalar(tex->src[src].src.ssa, 0));
      }
      uint32_t result;
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_1D) {
         bool fetch = tex->op == nir_texop_txf;
         unsigned sampler =
            util_bitcount(lower->sampler_mask & BITFIELD_MASK(tex->sampler_index));
         uint32_t one = (fetch || !tex->is_array)
                           ? AGX_APPLE9_VREG_INVALID
                           : apple9_dag_imm(lower, 0x3f800000);
         result = a9_tex_1d(&lower->program, coords[0],
                            tex->is_array ? coords[1] : AGX_APPLE9_VREG_INVALID,
                            one, texture, sampler, fetch);
      } else if (tex->op == nir_texop_txf_ms) {
         result = a9_tex_volume(&lower->program, coords, coords[3], texture,
                                util_bitcount(lower->sampler_mask),
                                tex->is_array ? 2 : 0, 0, false, false, true);
      } else if (tex->op == nir_texop_txd) {
         unsigned dimension = tex->is_array ? 2 :
            tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 0;
         unsigned axes = dimension == 3 ? 3 : 2;
         int min_lod = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
         unsigned prefix = (dimension == 3 && min_lod < 0) ? 3 :
            dimension || tex->is_shadow || min_lod >= 0 ? 4 : 2;
         uint32_t sources[10] = {coords[0], coords[1]};
         if (dimension == 3)
            sources[2] = coords[2];
         if (prefix == 4) {
            sources[2] = dimension == 3 || tex->is_shadow ? coords[2]
                                                         : apple9_dag_zero(lower);
            sources[3] = tex->is_array ? layer_or_face : apple9_dag_zero(lower);
            if (min_lod >= 0) {
               uint32_t fields[] = {sources[3], apple9_lower_dag_scalar(
                  lower, nir_get_scalar(tex->src[min_lod].src.ssa, 0))};
               sources[3] = tex->is_array ? apple9_dag_emit(lower,
                  AGX_APPLE9_VIR_IOR, fields, 2, 0)
                  : fields[1];
            }
         }
         for (unsigned derivative = 0; derivative < 2; ++derivative) {
            int source = nir_tex_instr_src_index(
               tex, derivative ? nir_tex_src_ddy : nir_tex_src_ddx);
            for (unsigned c = 0; c < axes; ++c)
               sources[prefix + 2 * c + derivative] = apple9_lower_dag_scalar(
                  lower, nir_get_scalar(tex->src[source].src.ssa, c));
         }
         result = a9_emit_tex_grad(
            &lower->program, sources, texture,
            util_bitcount(lower->sampler_mask & BITFIELD_MASK(tex->sampler_index)),
            dimension, tex->is_shadow, min_lod >= 0);
      } else if (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->is_array &&
                 (tex->op == nir_texop_tex || tex->op == nir_texop_tg4) &&
                 nir_tex_instr_src_index(tex, nir_tex_src_backend2) < 0) {
         unsigned sampler =
            util_bitcount(lower->sampler_mask & BITFIELD_MASK(tex->sampler_index));
         /* 2D-array implicit/gather uses mode 0x0408 (+offset 0x0301) for
          * color and 0x0420 (+offset 0x0321) for depth comparison. Place
          * layer in both word 2 (non-shadow) and word 3 so both 0x04xx and
          * 0x03xx offset forms observe the exact layer. */
         uint32_t coords3[3] = {
            coords[0],
            coords[1],
            tex->is_shadow ? coords[2] : layer_or_face,
         };
         result = a9_tex_volume(&lower->program, coords3, layer_or_face,
                                texture, sampler, 2, 2, tex->is_shadow, false,
                                false);
      } else if (tex->op == nir_texop_txl || tex->op == nir_texop_txb ||
                 tex->op == nir_texop_txf ||
                 (tex->op == nir_texop_tex &&
                  nir_tex_instr_src_index(tex, nir_tex_src_backend2) >= 0) ||
                 (tex->op == nir_texop_tg4 &&
                  (tex->coord_components >= 3 || tex->is_shadow))) {
         bool bias = tex->op == nir_texop_txb;
         int lod_source = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
         if (lod_source < 0 && tex->op != nir_texop_tg4 && tex->op != nir_texop_tex) {
            lower->reason = "Apple9 texture LOD was not packed before selection";
            return AGX_APPLE9_VREG_INVALID;
         }
         /* Gather reads the base level; implicit min_lod carries no bias. */
         uint32_t packed_lod = lod_source < 0 ? apple9_dag_zero(lower) :
            apple9_lower_dag_scalar(
               lower, nir_get_scalar(tex->src[lod_source].src.ssa, 0));
         bool fetch = tex->op == nir_texop_txf;
         int min_lod = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
         uint32_t min_word = min_lod < 0 ? AGX_APPLE9_VREG_INVALID :
            apple9_lower_dag_scalar(lower,
               nir_get_scalar(tex->src[min_lod].src.ssa, 0));
         unsigned sampler =
            util_bitcount(lower->sampler_mask & BITFIELD_MASK(tex->sampler_index));
         unsigned dimension =
            (tex->backend_flags & AGX_APPLE9_TEXTURE_CUBE_AS_ARRAY) ? 2 :
            tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ? (tex->is_array ? 4 : 1) :
            tex->is_array ? 2 :
               tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 0;
         if (min_lod >= 0) {
            bool has_offset = nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0;
            if (dimension == 2 && !tex->is_shadow) {
               uint32_t fields[] = {packed_lod, layer_or_face};
               packed_lod = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, fields, 2, 0);
               /* A biased 2D-array sample takes its minimum LOD (Q6 << 16) in
                * word 2 and (bias << 16 | layer) in word 3; with offset it uses
                * mode 0x03c1, without offset mode 0x040c. */
               coords[2] = min_word;
               result = a9_tex_volume(&lower->program, coords, packed_lod,
                                      texture, sampler, 2, true, false,
                                      has_offset, false);
            } else if (dimension == 0 && !tex->is_shadow) {
               uint32_t fields[] = {packed_lod, min_word};
               uint32_t word3 = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, fields, 2, 0);
               uint32_t c3[3] = {coords[0], coords[1], apple9_dag_zero(lower)};
               result = a9_tex_volume(&lower->program, c3, word3, texture,
                                      sampler, 0, true, false, true, false);
            } else {
               uint32_t word3 = min_word;
               if (dimension == 1 || dimension == 4 ||
                   (dimension == 2 && tex->is_shadow)) {
                  uint32_t fields[] = {min_word, layer_or_face};
                  word3 = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, fields, 2, 0);
               } else if (bias) {
                  uint32_t fields[] = {packed_lod, min_word};
                  word3 = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, fields, 2, 0);
               }
               result = a9_tex_volume(&lower->program, coords, word3, texture,
                                      sampler, dimension, bias, tex->is_shadow,
                                      true, false);
            }
         } else if (tex->coord_components >= 3 || tex->is_shadow) {
            if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE || tex->is_array) {
               uint32_t fields[] = {packed_lod, layer_or_face};
               packed_lod = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, fields, 2, 0);
            }
            result = a9_tex_volume(&lower->program, coords, packed_lod, texture,
                                   sampler, dimension, bias, tex->is_shadow,
                                   false, false);
         } else {
            /* 2D explicit constant LOD: use inline UQ4.2 mode 0x0009 (2 coords,
             * 0 LOD GPRs) for exact quarter-integers 0.00..15.75 in 14B direct
             * mode, and for level(0.0f) in 20B bindless mode. Also fold 2D
             * zero-bias txb (e.g. immutable sampler with mipLodBias == 0) back
             * to the 2-word implicit sample form. */
            uint32_t packed_const = 0;
            bool use_imm_lod = false;
            bool use_zero_bias = false;
            bool use_fetch0 = false;
            uint8_t uq4_2 = 0;
            if ((tex->op == nir_texop_txl || tex->op == nir_texop_txb ||
                 tex->op == nir_texop_txf) &&
                dimension == 0 && !tex->is_array && !tex->is_shadow &&
                !tex->is_sparse &&
                !(tex->backend_flags & AGX_APPLE9_TEXTURE_LOD_QUERY) &&
                nir_tex_instr_src_index(tex, nir_tex_src_offset) < 0 &&
                lod_source >= 0 &&
                apple9_const_u32(nir_get_scalar(tex->src[lod_source].src.ssa, 0),
                                 &packed_const) &&
                (packed_const & ~0x0fff0000u) == 0) {
               if (tex->op == nir_texop_txl) {
                  int32_t q6 = ((int32_t)(packed_const << 4)) >> 20;
                  if (q6 >= 0 && q6 <= 63 * 16 && (q6 & 15) == 0) {
                     uq4_2 = (uint8_t)(q6 >> 4);
                     use_imm_lod =
                        uq4_2 == 0 ||
                        (!handle_count && lower->program.arch == AGX_ARCH_APPLE9);
                  }
               } else if (packed_const == 0) {
                  if (tex->op == nir_texop_txf)
                     use_fetch0 = lower->program.arch == AGX_ARCH_APPLE9;
                  else
                     use_zero_bias = true;
               }
            }
            if (use_imm_lod || use_zero_bias || use_fetch0) {
               result = a9_tex_2d(&lower->program, coords, use_imm_lod, uq4_2,
                                  texture, sampler);
            } else {
               result = a9_tex_lod(&lower->program, coords, packed_lod, texture,
                                   sampler, bias);
            }
         }
         if (fetch && result != AGX_APPLE9_VREG_INVALID) {
            struct agx_apple9_vir_instr *f =
               agx_apple9_block_last_instr(lower->program.current_block);
            f->u.tex.fetch = true;
            /* A level-0 fetch can use the native G17G tex_read form. */
            int level = nir_tex_instr_src_index(tex, nir_tex_src_lod);
            f->u.tex.fetch_lod_zero =
               lod_source >= 0 && nir_src_is_const(tex->src[lod_source].src) &&
               !nir_src_as_uint(tex->src[lod_source].src) &&
               (level < 0 || (nir_src_is_const(tex->src[level].src) &&
                              !nir_src_as_uint(tex->src[level].src)));
         }
      } else {
         result = a9_tex_2d(
            &lower->program, coords, false, 0, texture,
            util_bitcount(lower->sampler_mask & BITFIELD_MASK(tex->sampler_index)));
      }
      if (result == AGX_APPLE9_VREG_INVALID) {
         lower->reason = "could not emit Apple9 texture sample";
         return result;
      }
      /* Texture returns are a packed tuple, not four fixed channel slots.
       * Preserve logical swizzles while allocating only the channels read
       * by NIR. In particular, a .zw use returns two adjacent registers.
       * Sparse texture ops return the residency code in the final lane. */
      unsigned color_comps = tex->def.num_components - tex->is_sparse;
      unsigned mask = nir_def_components_read(scalar.def) & BITFIELD_MASK(color_comps);
      if (tex->is_sparse && !mask)
         mask = 1;
      assert((tex->is_sparse && scalar.comp == color_comps) ||
             (mask & BITFIELD_BIT(scalar.comp)));
      struct agx_apple9_vir_instr *sample =
         agx_apple9_block_last_instr(lower->program.current_block);
      if (handle_count) {
         sample->u.tex.texture_bindless =
            nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0;
         sample->u.tex.sampler_bindless =
            nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0;
         if (!sample->u.tex.texture_bindless) {
            lower->reason = "Apple9 register sampler index needs a register texture index";
            return AGX_APPLE9_VREG_INVALID;
         }
         for (unsigned h = 0; h < handle_count; ++h) {
            if (!agx_apple9_vir_push_src(sample, a9_ssa(handles[h]))) {
               lower->program.error = AGX_COMPILE_OOM;
               return AGX_APPLE9_VREG_INVALID;
            }
         }
         agx_apple9_invalidate_uses(&lower->program);
      }
      sample->u.tex.lod_query = tex->backend_flags & AGX_APPLE9_TEXTURE_LOD_QUERY;
      sample->u.tex.has_offset =
         agx_apple9_texture_native_offset(tex, &sample->u.tex.offset);
      if (tex->op == nir_texop_tg4) {
         /* A gather always returns its four footprint texels. */
         mask = 0xf;
         sample->u.tex.gather = true;
         sample->u.tex.gather_component = tex->is_shadow ? 0 : tex->component;
      }
      /* Apple10 texture results are one selected channel or the first N. */
      if (lower->program.arch == AGX_ARCH_APPLE10 && !sample->u.tex.gather &&
          util_bitcount(mask) > 1)
         mask = BITFIELD_MASK(util_last_bit(mask));
      if (tex->is_sparse) {
         if (!agx_apple9_vir_set_texture_sparse(&lower->program, sample, mask)) {
            lower->reason = "could not enable Apple9 sparse texture return";
            return AGX_APPLE9_VREG_INVALID;
         }
      } else {
         sample->u.tex.result_mask = mask;
         sample->dst.comps = util_bitcount(mask);
      }
      unsigned packed = 0;
      for (unsigned c = 0; c < color_comps; ++c) {
         if (mask & BITFIELD_BIT(c))
            lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + c] = result + packed++;
      }
      if (tex->is_sparse)
         lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + color_comps] = result + packed;
      value = lower->ssa_to_vreg[key];
   } else {
      struct apple9_system_source system;
      const bool subgroup_size =
         nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
         nir_def_as_intrinsic(scalar.def)->intrinsic ==
            nir_intrinsic_load_subgroup_size;
      nir_intrinsic_instr *intr = nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic
         ? nir_def_as_intrinsic(scalar.def) : NULL;
      if (intr && intr->intrinsic == nir_intrinsic_ballot) {
         if (scalar.def->bit_size != 32 || scalar.def->num_components != 1)
            return AGX_APPLE9_VREG_INVALID;
         uint32_t source = apple9_lower_dag_scalar(lower,
            nir_get_scalar(intr->src[0].ssa, 0));
         value = apple9_dag_emit(lower, AGX_APPLE9_VIR_SUBGROUP_BALLOT, &source, 1, 0);
      } else if (intr && intr->intrinsic == nir_intrinsic_load_scratch) {
         const unsigned bits = scalar.def->bit_size;
         if ((bits != 8 && bits != 16 && bits != 32) ||
             apple9_shared_align(intr, 0, 0) < bits / 8)
            return AGX_APPLE9_VREG_INVALID;
         uint32_t base = apple9_lower_dag_scalar(lower,
            nir_get_scalar(intr->src[0].ssa, 0));
         if (base == AGX_APPLE9_VREG_INVALID)
            return AGX_APPLE9_VREG_INVALID;
         const bool is_volatile = !!(nir_intrinsic_access(intr) & ACCESS_VOLATILE);
         const nir_component_mask_t read =
            (is_volatile ? BITFIELD_MASK(scalar.def->num_components)
                         : nir_def_components_read(scalar.def)) |
            BITFIELD_BIT(scalar.comp);
         for (unsigned c = 0; c < scalar.def->num_components;) {
            if (!(read & BITFIELD_BIT(c))) {
               ++c;
               continue;
            }
            unsigned offset_B = (bits / 8) * c;
            unsigned align = apple9_shared_align(intr, 0, offset_B);
            unsigned w = 1;
            unsigned shift = util_logbase2(bits / 8);
            unsigned word_offset = 0;
            uint32_t idx;
            if (bits == 32 && c + 4 <= scalar.def->num_components &&
                align >= 16 && util_bitcount(read & (0xfu << c)) >= 3) {
               w = 4;
               /* Private uint4 uses shift=0 with a byte-scaled dynamic index. */
               idx = apple9_shared_index(lower, base, offset_B, 0);
            } else if (bits == 32 && c + 3 <= scalar.def->num_components &&
                       align >= 4 && (read & (0x7u << c)) == (0x7u << c)) {
               w = 3;
               /* Private uint3 (fmt 0x1d) uses shift=0 with a byte-scaled index. */
               idx = apple9_shared_index(lower, base, offset_B, 0);
            } else if (bits == 32 && c + 2 <= scalar.def->num_components &&
                       align >= 8 && (read & (0x3u << c)) == (0x3u << c)) {
               w = 2;
               idx = apple9_shared_index(lower, base, offset_B, 3);
            } else if (bits == 32) {
               idx = apple9_shared_index(lower, base, 0, 2);
               word_offset = c;
            } else {
               idx = apple9_shared_index(lower, base, offset_B, shift);
            }
            if (idx == AGX_APPLE9_VREG_INVALID)
               return AGX_APPLE9_VREG_INVALID;
            uint32_t loaded = a9_emit_local_load(
               &lower->program, true, idx, word_offset, w, bits);
            if (loaded == AGX_APPLE9_VREG_INVALID)
               return AGX_APPLE9_VREG_INVALID;
            for (unsigned k = 0; k < w; ++k)
               lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + c + k] =
                  loaded + k;
            c += w;
         }
         lower->program.private_size = lower->nir->scratch_size;
         value = lower->ssa_to_vreg[key];
      } else if (intr && intr->intrinsic ==
                            nir_intrinsic_load_native_pointer_apple9_agx) {
         unsigned word = nir_intrinsic_base(intr) + scalar.comp;
         if (word >= agx_arch_uniform_word_count(lower->program.arch))
            return AGX_APPLE9_VREG_INVALID;
         /* Rematerialize immutable uniform reads at use time rather than
          * pinning GPRs from the entry block across the whole shader. */
         return apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR_UNIFORM, NULL, 0, word);
      } else if (intr &&
                 intr->intrinsic == nir_intrinsic_load_local_apple9_agx) {
         uint32_t address =
            apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[0].ssa, 0));
         address = apple9_dag_shift_imm(lower, nir_op_ushr, address, 2);
         value = apple9_dag_emit(lower, AGX_APPLE9_VIR_SHARED_LOAD, &address, 1,
                                 nir_intrinsic_base(intr));
         if (value != AGX_APPLE9_VREG_INVALID)
            agx_apple9_block_last_instr(lower->program.current_block)
               ->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
      } else if (intr && intr->intrinsic == nir_intrinsic_load_shared) {
         const unsigned bits = scalar.def->bit_size;
         if ((bits != 8 && bits != 16 && bits != 32) ||
             apple9_shared_align(intr, 0, nir_intrinsic_base(intr)) < bits / 8 ||
             lower->shared_root == UINT_MAX)
            return AGX_APPLE9_VREG_INVALID;
         const bool is_volatile = !!(nir_intrinsic_access(intr) & ACCESS_VOLATILE);
         const nir_component_mask_t read =
            (is_volatile ? BITFIELD_MASK(scalar.def->num_components)
                         : nir_def_components_read(scalar.def)) |
            BITFIELD_BIT(scalar.comp);
         for (unsigned c = 0; c < scalar.def->num_components;) {
            if (!(read & BITFIELD_BIT(c))) {
               ++c;
               continue;
            }
            unsigned offset_B = nir_intrinsic_base(intr) + (bits / 8) * c;
            unsigned align = apple9_shared_align(intr, 0, offset_B);
            unsigned w = 1;
            unsigned shift = util_logbase2(bits / 8);
            if (bits == 32) {
               if (c + 4 <= scalar.def->num_components && align >= 16 &&
                   (read & (0x8u << c)) &&
                   util_bitcount(read & (0xfu << c)) >= 3) {
                  w = 4;
                  shift = 4;
               } else if (c + 3 <= scalar.def->num_components && align >= 16 &&
                          (read & (0x7u << c)) == (0x7u << c)) {
                  w = 3;
                  shift = 4;
               } else if (c + 2 <= scalar.def->num_components && align >= 8 &&
                          (read & (0x3u << c)) == (0x3u << c)) {
                  w = 2;
                  shift = 3;
               }
            } else if (bits == 16) {
               if (c + 4 <= scalar.def->num_components && align >= 8 &&
                   (read & (0x3u << c)) && (read & (0xcu << c))) {
                  w = 4;
                  shift = 3;
               } else if (c + 2 <= scalar.def->num_components && align >= 4 &&
                          (read & (0x3u << c)) == (0x3u << c)) {
                  w = 2;
                  shift = 2;
               }
            }
            int16_t imm_offset = 0;
            uint32_t idx =
               apple9_shared_address(lower, intr, 0, offset_B, shift, &imm_offset);
            if (idx == AGX_APPLE9_VREG_INVALID)
               return AGX_APPLE9_VREG_INVALID;
            uint32_t loaded = a9_emit_local_load(
               &lower->program, false, idx, lower->shared_root, w, bits);
            if (loaded == AGX_APPLE9_VREG_INVALID)
               return AGX_APPLE9_VREG_INVALID;
            agx_apple9_block_last_instr(lower->program.current_block)
               ->u.mem.offset = imm_offset;
            if (bits == 16 && (w == 2 || w == 4)) {
               for (unsigned p = 0; p < w / 2; ++p) {
                  lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + c + 2 * p] =
                     loaded + p;
                  if (read & BITFIELD_BIT(c + 2 * p + 1)) {
                     uint32_t hi = apple9_dag_shift_imm(lower, nir_op_ushr,
                                                        loaded + p, 16);
                     if (hi == AGX_APPLE9_VREG_INVALID)
                        return AGX_APPLE9_VREG_INVALID;
                     lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + c + 2 * p + 1] = hi;
                  }
               }
            } else {
               for (unsigned k = 0; k < w; ++k)
                  lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + c + k] =
                     loaded + k;
            }
            c += w;
         }
         value = lower->ssa_to_vreg[key];
      } else if (intr && intr->intrinsic == nir_intrinsic_cmat_muladd_agx) {
         uint32_t flags = nir_intrinsic_flags(intr);
         enum agx_apple9_mma_type ty_a = agx_apple9_mma_src_type(flags, 0);
         enum agx_apple9_mma_type ty_b = agx_apple9_mma_src_type(flags, 1);
         enum agx_apple9_mma_type ty_c = agx_apple9_mma_src_type(flags, 2);
         enum agx_apple9_mma_type ty_dst = agx_apple9_mma_dst_type(flags);
         bool has_c = agx_apple9_mma_has_c(flags);
         unsigned wa = agx_apple9_mma_type_gprs(ty_a);
         unsigned wb = agx_apple9_mma_type_gprs(ty_b);
         unsigned wc = has_c ? agx_apple9_mma_type_gprs(ty_c) : 0u;
         unsigned wd = agx_apple9_mma_type_gprs(ty_dst);
         if (scalar.def->bit_size != 32 || scalar.def->num_components != wd ||
             intr->src[0].ssa->bit_size != 32 ||
             intr->src[0].ssa->num_components != wa ||
             intr->src[1].ssa->bit_size != 32 ||
             intr->src[1].ssa->num_components != wb ||
             (has_c && (intr->src[2].ssa->bit_size != 32 ||
                        intr->src[2].ssa->num_components != wc))) {
            lower->reason = "Apple9 cmat_muladd_agx operand width mismatch";
            return AGX_APPLE9_VREG_INVALID;
         }
         uint32_t src_a[2], src_b[2], src_c[2];
         for (unsigned c = 0; c < wa; ++c) {
            src_a[c] = apple9_lower_dag_scalar(
               lower, nir_get_scalar(intr->src[0].ssa, c));
            if (src_a[c] == AGX_APPLE9_VREG_INVALID)
               return AGX_APPLE9_VREG_INVALID;
         }
         for (unsigned c = 0; c < wb; ++c) {
            src_b[c] = apple9_lower_dag_scalar(
               lower, nir_get_scalar(intr->src[1].ssa, c));
            if (src_b[c] == AGX_APPLE9_VREG_INVALID)
               return AGX_APPLE9_VREG_INVALID;
         }
         for (unsigned c = 0; c < wc; ++c) {
            src_c[c] = apple9_lower_dag_scalar(
               lower, nir_get_scalar(intr->src[2].ssa, c));
            if (src_c[c] == AGX_APPLE9_VREG_INVALID)
               return AGX_APPLE9_VREG_INVALID;
         }
         uint32_t dst = agx_apple9_vir_emit_mma(
            &lower->program, src_a, src_b, has_c ? src_c : NULL, flags);
         if (dst == AGX_APPLE9_VREG_INVALID) {
            lower->reason = "Apple9 could not emit VIR MMA";
            return AGX_APPLE9_VREG_INVALID;
         }
         for (unsigned c = 0; c < wd; ++c)
            lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + c] =
               dst + c;
         value = lower->ssa_to_vreg[key];
      } else if (intr && intr->intrinsic == nir_intrinsic_reduce) {
         enum agx_apple9_subgroup_reduce_op reduce_op;
         unsigned cluster = nir_intrinsic_cluster_size(intr);
         unsigned bits = scalar.def->bit_size;
         if ((cluster != 0 && cluster != 4 && cluster < 32) ||
             !apple9_subgroup_reduce_op(
                lower->program.arch, nir_intrinsic_reduction_op(intr), bits, false,
                lower->nir->info.float_controls_execution_mode, &reduce_op)) {
            lower->reason = "Apple9 native reduction requires supported SIMD or quad op";
            return AGX_APPLE9_VREG_INVALID;
         }
         uint32_t source = apple9_lower_dag_scalar(lower,
            nir_get_scalar(intr->src[0].ssa, scalar.comp));
         if (source == AGX_APPLE9_VREG_INVALID)
            return source;
         value = a9_subgroup_reduce(
            &lower->program, reduce_op, source, bits, cluster == 4, false);
      } else if (intr && (intr->intrinsic == nir_intrinsic_inclusive_scan ||
                   intr->intrinsic == nir_intrinsic_exclusive_scan)) {
         enum agx_apple9_subgroup_reduce_op scan_op;
         unsigned bits = scalar.def->bit_size;
         if (!apple9_subgroup_reduce_op(
                lower->program.arch, nir_intrinsic_reduction_op(intr), bits, true,
                lower->nir->info.float_controls_execution_mode, &scan_op)) {
            lower->reason = "Apple9 subgroup scan op is unsupported";
            return AGX_APPLE9_VREG_INVALID;
         }
         uint32_t source = apple9_lower_dag_scalar(lower,
            nir_get_scalar(intr->src[0].ssa, scalar.comp));
         if (source == AGX_APPLE9_VREG_INVALID)
            return source;
         if (intr->intrinsic == nir_intrinsic_exclusive_scan) {
            value = a9_subgroup_reduce(
               &lower->program, scan_op, source, bits, false, true);
         } else if (scan_op == AGX_APPLE9_SUBGROUP_REDUCE_IADD && bits == 16) {
            uint32_t excl = a9_subgroup_reduce(
               &lower->program, scan_op, source, 16, false, true);
            if (excl == AGX_APPLE9_VREG_INVALID)
               return excl;
            uint32_t add[] = {excl, source};
            value = apple9_dag_emit(lower, AGX_APPLE9_VIR_IADD, add, 2, 0);
         } else {
            value = a9_subgroup_inclusive_scan(
               &lower->program, scan_op, source, bits, false);
         }
      } else if (intr && intr->intrinsic == nir_intrinsic_pack_format_agx) {
         enum pipe_format fmt = nir_intrinsic_format(intr);
         const bool srgb = fmt == PIPE_FORMAT_R8G8B8A8_SRGB;
         const bool rgba = srgb || fmt == PIPE_FORMAT_R10G10B10A2_UNORM;
         if ((fmt != PIPE_FORMAT_R11G11B10_FLOAT && !rgba) ||
             intr->src[0].ssa->bit_size != 32 ||
             intr->src[0].ssa->num_components < (rgba ? 4 : 3))
            return AGX_APPLE9_VREG_INVALID;
         uint32_t sources[4];
         for (unsigned c = 0; c < (rgba ? 4 : 3); ++c) {
            sources[c] = apple9_lower_dag_scalar(lower,
               nir_get_scalar(intr->src[0].ssa, c));
            if (sources[c] == AGX_APPLE9_VREG_INVALID)
               return AGX_APPLE9_VREG_INVALID;
         }
         value = srgb
            ? apple9_dag_emit(lower, AGX_APPLE9_VIR_PACK_SRGB_4X8, sources, 4, 0)
            : apple9_dag_emit(lower, AGX_APPLE9_VIR_PACK_FORMAT,
                              sources, rgba ? 4 : 3,
                              rgba ? AGX_APPLE9_PACK_R10G10B10A2_UNORM
                                   : AGX_APPLE9_PACK_R11G11B10_FLOAT);
      } else if (intr && intr->intrinsic == nir_intrinsic_unpack_format_agx) {
         if (nir_intrinsic_format(intr) != PIPE_FORMAT_R8G8B8A8_SRGB ||
             scalar.def->bit_size != 32 || scalar.comp >= 4)
            return AGX_APPLE9_VREG_INVALID;
         unsigned mode = scalar.comp >= 2
            ? (AGX_APPLE9_UNPACK_SRGB8_LINEAR | AGX_APPLE9_UNPACK_HIGH_HALF)
            : AGX_APPLE9_UNPACK_SRGB8;
         uint32_t source = apple9_lower_dag_scalar(
            lower, nir_get_scalar(intr->src[0].ssa, 0));
         if (source == AGX_APPLE9_VREG_INVALID)
            return source;
         uint32_t pair = a9_tuple(&lower->program, AGX_APPLE9_VIR_UNPACK_NORM, 2, &source, 1,
                                  mode);
         if (pair == AGX_APPLE9_VREG_INVALID)
            return pair;
         unsigned first = scalar.comp & ~1u;
         lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + first] = pair;
         lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + first + 1] = pair + 1;
         return pair + (scalar.comp & 1);
      } else if (intr && (intr->intrinsic == nir_intrinsic_read_invocation ||
                          intr->intrinsic == nir_intrinsic_shuffle ||
                          intr->intrinsic == nir_intrinsic_shuffle_xor ||
                          intr->intrinsic == nir_intrinsic_shuffle_up ||
                          intr->intrinsic == nir_intrinsic_shuffle_down ||
                          intr->intrinsic == nir_intrinsic_quad_broadcast)) {
         if (scalar.def->bit_size != 32)
            return AGX_APPLE9_VREG_INVALID;
         enum agx_apple9_subgroup_shuffle_mode mode =
            intr->intrinsic == nir_intrinsic_shuffle_xor ? AGX_APPLE9_SUBGROUP_SHUFFLE_XOR
            : intr->intrinsic == nir_intrinsic_shuffle_up ? AGX_APPLE9_SUBGROUP_SHUFFLE_UP
            : intr->intrinsic == nir_intrinsic_shuffle_down ? AGX_APPLE9_SUBGROUP_SHUFFLE_DOWN
            : intr->intrinsic == nir_intrinsic_quad_broadcast ? AGX_APPLE9_QUAD_SHUFFLE_IDX
                                                              : AGX_APPLE9_SUBGROUP_SHUFFLE_IDX;
         uint32_t data = apple9_lower_dag_scalar(lower,
            nir_get_scalar(intr->src[0].ssa, scalar.comp));
         if (data == AGX_APPLE9_VREG_INVALID)
            return data;
         nir_scalar lane_s = apple9_chase_trivial(nir_get_scalar(intr->src[1].ssa, 0));
         uint32_t k;
         if (apple9_const_u32(lane_s, &k) &&
             k <= (mode == AGX_APPLE9_QUAD_SHUFFLE_IDX ? 3u : 31u)) {
            value = a9_alu2_imm(&lower->program, AGX_APPLE9_VIR_SUBGROUP_SHUFFLE, data, k, mode);
         } else {
            uint32_t lane = apple9_lower_dag_scalar(lower, lane_s);
            if (lane == AGX_APPLE9_VREG_INVALID)
               return lane;
            value = a9_alu2(&lower->program, AGX_APPLE9_VIR_SUBGROUP_SHUFFLE, data, lane, mode);
         }
      } else if (intr && (intr->intrinsic == nir_intrinsic_quad_swap_horizontal ||
                          intr->intrinsic == nir_intrinsic_quad_swap_vertical ||
                          intr->intrinsic == nir_intrinsic_quad_swap_diagonal)) {
         if (scalar.def->bit_size != 32)
            return AGX_APPLE9_VREG_INVALID;
         uint32_t data = apple9_lower_dag_scalar(lower,
            nir_get_scalar(intr->src[0].ssa, scalar.comp));
         if (data == AGX_APPLE9_VREG_INVALID)
            return data;
         uint8_t mask = intr->intrinsic == nir_intrinsic_quad_swap_horizontal ? 1
                        : intr->intrinsic == nir_intrinsic_quad_swap_vertical ? 2
                                                                              : 3;
         value = a9_alu2_imm(&lower->program, AGX_APPLE9_VIR_SUBGROUP_SHUFFLE, data, mask,
                             AGX_APPLE9_QUAD_SHUFFLE_XOR);
      } else if (intr && intr->intrinsic == nir_intrinsic_rotate) {
         if (scalar.def->bit_size != 32)
            return AGX_APPLE9_VREG_INVALID;
         unsigned cluster = nir_intrinsic_cluster_size(intr);
         uint32_t data = apple9_lower_dag_scalar(lower,
            nir_get_scalar(intr->src[0].ssa, scalar.comp));
         if (data == AGX_APPLE9_VREG_INVALID)
            return data;
         nir_scalar delta_s = apple9_chase_trivial(nir_get_scalar(intr->src[1].ssa, 0));
         uint32_t k;
         bool is_const = apple9_const_u32(delta_s, &k);
         if (cluster == 0 || cluster >= 32) {
            if (is_const) {
               k &= 31;
               value = k == 0 ? data
                              : a9_alu3_imm(&lower->program,
                                            AGX_APPLE9_VIR_SUBGROUP_ROTATE,
                                            data, data, k, 0);
            } else {
               uint32_t delta = apple9_lower_dag_scalar(lower, delta_s);
               delta = apple9_dag_extract(lower, delta, 0, 5);
               if (delta == AGX_APPLE9_VREG_INVALID)
                  return delta;
               value = a9_alu3(&lower->program, AGX_APPLE9_VIR_SUBGROUP_ROTATE, data, data,
                               delta, 0);
            }
         } else if (cluster == 4) {
            if (is_const && (k & 3) == 0) {
               value = data;
            } else if (is_const && (k & 3) == 2) {
               value = a9_alu2_imm(&lower->program,
                                   AGX_APPLE9_VIR_SUBGROUP_SHUFFLE, data, 2,
                                   AGX_APPLE9_QUAD_SHUFFLE_XOR);
            } else {
               uint32_t inv = apple9_dag_system(
                  lower, (struct apple9_system_source){.selector = 0x82, .zext16 = true});
               uint32_t delta = apple9_lower_dag_scalar(lower, delta_s);
               if (inv == AGX_APPLE9_VREG_INVALID || delta == AGX_APPLE9_VREG_INVALID)
                  return AGX_APPLE9_VREG_INVALID;
               uint32_t sum_srcs[] = {inv, delta};
               uint32_t sum = apple9_dag_emit(lower, AGX_APPLE9_VIR_IADD, sum_srcs, 2, 0);
               uint32_t lane = apple9_dag_extract(lower, sum, 0, 2);
               if (lane == AGX_APPLE9_VREG_INVALID)
                  return lane;
               value = a9_alu2(&lower->program, AGX_APPLE9_VIR_SUBGROUP_SHUFFLE, data, lane,
                               AGX_APPLE9_QUAD_SHUFFLE_IDX);
            }
         } else if (cluster == 2) {
            if (is_const) {
               value = (k & 1) ? a9_alu2_imm(&lower->program,
                                             AGX_APPLE9_VIR_SUBGROUP_SHUFFLE,
                                             data, 1,
                                             AGX_APPLE9_QUAD_SHUFFLE_XOR)
                               : data;
            } else {
               uint32_t delta = apple9_lower_dag_scalar(lower, delta_s);
               uint32_t mask = apple9_dag_extract(lower, delta, 0, 1);
               if (mask == AGX_APPLE9_VREG_INVALID)
                  return mask;
               value = a9_alu2(&lower->program, AGX_APPLE9_VIR_SUBGROUP_SHUFFLE, data, mask,
                               AGX_APPLE9_QUAD_SHUFFLE_XOR);
            }
         } else {
            lower->reason = "Apple9 native subgroup rotate requires cluster 2, 4, or 32";
            return AGX_APPLE9_VREG_INVALID;
         }
      } else if (intr && (intr->intrinsic == nir_intrinsic_ddx ||
                   intr->intrinsic == nir_intrinsic_ddy ||
                   intr->intrinsic == nir_intrinsic_ddx_fine ||
                   intr->intrinsic == nir_intrinsic_ddy_fine ||
                   intr->intrinsic == nir_intrinsic_ddx_coarse ||
                   intr->intrinsic == nir_intrinsic_ddy_coarse)) {
         const bool compute_deriv_ok =
            lower->program.arch == AGX_ARCH_APPLE10 &&
            lower->nir->info.stage == MESA_SHADER_COMPUTE &&
            lower->nir->info.derivative_group == DERIVATIVE_GROUP_LINEAR &&
            intr->def.bit_size == 32;
         if (lower->nir->info.stage != MESA_SHADER_FRAGMENT && !compute_deriv_ok)
            return AGX_APPLE9_VREG_INVALID;
         uint32_t source = apple9_lower_dag_scalar(lower,
            nir_get_scalar(intr->src[0].ssa, scalar.comp));
         if (source != AGX_APPLE9_VREG_INVALID)
            value = apple9_dag_emit(lower, AGX_APPLE9_VIR_DERIVATIVE, &source, 1,
               intr->intrinsic == nir_intrinsic_ddy ||
               intr->intrinsic == nir_intrinsic_ddy_fine ||
               intr->intrinsic == nir_intrinsic_ddy_coarse);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
          nir_def_as_intrinsic(scalar.def)->intrinsic == nir_intrinsic_load_frag_coord_w) {
         /* Coefficient zero is interpolated reciprocal clip W. */
         value = apple9_dag_emit(lower, AGX_APPLE9_VIR_ITER, NULL, 0, 0);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 nir_def_as_intrinsic(scalar.def)->intrinsic == nir_intrinsic_load_frag_coord_z) {
         lower->reads_z = true;
         unsigned z_cf = lower->z_cf_index
            ? lower->z_cf_index
            : (1 + (lower->varyings ? lower->varyings->count : 0) + lower->reads_primitive_id);
         value = apple9_dag_emit(lower, AGX_APPLE9_VIR_ITER, NULL, 0, z_cf);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 nir_def_as_intrinsic(scalar.def)->intrinsic == nir_intrinsic_load_point_coord) {
         if (scalar.comp >= 2)
            return AGX_APPLE9_VREG_INVALID;
         lower->reads_point_coord = true;
         value = apple9_dag_emit(lower, AGX_APPLE9_VIR_ITER, NULL, 0,
                                 1 + lower->varyings->count + lower->reads_primitive_id + lower->reads_z + scalar.comp);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 nir_def_as_intrinsic(scalar.def)->intrinsic == nir_intrinsic_load_coefficients_agx) {
         value = apple9_lower_coefficients(lower, scalar);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 apple9_is_barycentric_coord(
                    nir_def_as_intrinsic(scalar.def)->intrinsic)) {
         value = apple9_lower_barycentric_weight(lower, scalar);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 nir_def_as_intrinsic(scalar.def)->intrinsic ==
                    nir_intrinsic_load_input_vertex) {
         value = apple9_lower_input_vertex(lower, scalar);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 (nir_def_as_intrinsic(scalar.def)->intrinsic ==
                     nir_intrinsic_load_mesh_primitive_word_offset_apple9_agx ||
                  nir_def_as_intrinsic(scalar.def)->intrinsic ==
                     nir_intrinsic_load_mesh_primitive_handle_apple9_agx)) {
         if (lower->nir->info.stage != MESA_SHADER_FRAGMENT ||
             !lower->reads_mesh_primitive_outputs || !lower->varyings ||
             scalar.comp != 0)
            return AGX_APPLE9_VREG_INVALID;
         unsigned cf = apple9_extra_coefficient_base(lower) +
                       2 * util_bitcount(lower->barycentric_mask) +
                       lower->per_vertex_count +
                       (nir_def_as_intrinsic(scalar.def)->intrinsic ==
                           nir_intrinsic_load_mesh_primitive_handle_apple9_agx
                           ? 1u : 0u);
         if (cf > AGX_APPLE9_MAX_VARYING_COMPONENTS) {
            lower->reason =
               "Apple9 mesh primitive link coefficient exceeds VIR_ITER_FLAT limit";
            return AGX_APPLE9_VREG_INVALID;
         }
         value = a9_iter_flat(&lower->program, cf);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
          (nir_def_as_intrinsic(scalar.def)->intrinsic ==
              nir_intrinsic_load_interpolated_input ||
           nir_def_as_intrinsic(scalar.def)->intrinsic ==
              nir_intrinsic_load_input)) {
         value = apple9_lower_interpolated_input(lower, scalar);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 (nir_def_as_intrinsic(scalar.def)->intrinsic ==
                     nir_intrinsic_load_local_pixel_agx ||
                  nir_def_as_intrinsic(scalar.def)->intrinsic ==
                     nir_intrinsic_load_tile_pixel_agx)) {
         nir_intrinsic_instr *intr = nir_def_as_intrinsic(scalar.def);
         if (lower->nir->info.stage != MESA_SHADER_FRAGMENT ||
             scalar.comp >= intr->num_components || intr->num_components > 4 ||
             intr->def.bit_size != 32 ||
             (nir_intrinsic_format(intr) != PIPE_FORMAT_R32_UINT &&
              nir_intrinsic_format(intr) != PIPE_FORMAT_R32G32_UINT &&
              nir_intrinsic_format(intr) != PIPE_FORMAT_R32G32B32_UINT &&
              nir_intrinsic_format(intr) != PIPE_FORMAT_R32G32B32A32_UINT) ||
             (nir_intrinsic_base(intr) & 3) ||
             (intr->src[0].ssa->bit_size != 16 &&
              intr->src[0].ssa->bit_size != 32))
            return AGX_APPLE9_VREG_INVALID;
         const bool coords =
            intr->intrinsic == nir_intrinsic_load_tile_pixel_agx;
         if (coords && (!nir_src_is_const(intr->src[0]) ||
                        !nir_src_as_uint(intr->src[0]) ||
                        nir_src_as_uint(intr->src[0]) > 15 ||
                        intr->src[1].ssa->bit_size != 32 ||
                        intr->src[1].ssa->num_components != 1))
            return AGX_APPLE9_VREG_INVALID;
         uint32_t source = apple9_lower_dag_scalar(
            lower, nir_get_scalar(intr->src[coords ? 1 : 0].ssa, 0));
         if (source == AGX_APPLE9_VREG_INVALID)
            return AGX_APPLE9_VREG_INVALID;
         if (!coords && !apple9_acquire_tile_lock(lower))
            return AGX_APPLE9_VREG_INVALID;
         assert(lower->tile_access && lower->tile_read);
         value = apple9_dag_emit(lower, AGX_APPLE9_VIR_TILE_LOAD,
                                 &source, 1,
                                 nir_intrinsic_base(intr) / 4 + scalar.comp);
         if (value != AGX_APPLE9_VREG_INVALID) {
            struct agx_apple9_vir_instr *load =
               agx_apple9_block_last_instr(lower->program.current_block);
            load->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
            if (coords)
               load->u.mem.tile_sample_mask = nir_src_as_uint(intr->src[0]);
         }
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 (nir_def_as_intrinsic(scalar.def)->intrinsic ==
                     nir_intrinsic_load_barycentric_centroid ||
                  nir_def_as_intrinsic(scalar.def)->intrinsic ==
                     nir_intrinsic_load_barycentric_at_sample)) {
         nir_intrinsic_instr *bary = nir_def_as_intrinsic(scalar.def);
         value = apple9_interpolation_position(
            lower, bary,
            bary->intrinsic == nir_intrinsic_load_barycentric_at_sample);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 (nir_def_as_intrinsic(scalar.def)->intrinsic ==
                     nir_intrinsic_load_sample_mask_in ||
                  /* Raster coverage. Per-sample shading uses this to mask
                   * helper invocations for uncovered samples. */
                  nir_def_as_intrinsic(scalar.def)->intrinsic ==
                     nir_intrinsic_load_sample_mask)) {
         value = a9_get_sr_async(&lower->program, 0xc2, 0x10);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 nir_def_as_intrinsic(scalar.def)->intrinsic ==
                    nir_intrinsic_load_exported_agx) {
         nir_intrinsic_instr *intr = nir_def_as_intrinsic(scalar.def);
         unsigned reg = nir_intrinsic_base(intr) + scalar.comp;
         if (intr->def.bit_size != 32 ||
             reg >= agx_arch_gpr_count(lower->program.arch))
            return AGX_APPLE9_VREG_INVALID;
         value = lower->entry_vreg[reg];
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 nir_def_as_intrinsic(scalar.def)->intrinsic ==
                    nir_intrinsic_load_preamble) {
         nir_intrinsic_instr *intr = nir_def_as_intrinsic(scalar.def);
         unsigned word = nir_intrinsic_base(intr) + scalar.comp;
         if (scalar.def->bit_size != 32 ||
             word >= agx_arch_uniform_word_count(lower->program.arch) -
                     lower->preamble_base)
            return AGX_APPLE9_VREG_INVALID;
         /* A uniform move reads the word without a zero register.
          * Rematerialize immutable uniform imports at each use so bindless
          * handles do not pin GPRs across the entire shader; in-block CSE
          * and inline uniform folding clean up repeated uses. */
         return apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR_UNIFORM, NULL, 0,
            lower->preamble_base + word);
      } else if (subgroup_size) {
         /* Native Metal materializes the architectural SIMD width. */
         value = apple9_dag_imm(lower, 32);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 nir_def_as_intrinsic(scalar.def)->intrinsic ==
                    nir_intrinsic_load_num_workgroups) {
         value = apple9_dag_num_workgroups(lower, scalar.comp);
      } else if (apple9_system_source(scalar, &system)) {
         value = apple9_dag_system(lower, system);
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_intrinsic &&
                 (nir_def_as_intrinsic(scalar.def)->intrinsic ==
                     nir_intrinsic_load_ssbo ||
                  nir_def_as_intrinsic(scalar.def)->intrinsic ==
                     nir_intrinsic_load_ubo ||
                  nir_def_as_intrinsic(scalar.def)->intrinsic ==
                     nir_intrinsic_load_global_2x32)) {
         struct apple9_scalar_load *load =
            lower->load_by_def && scalar.def->index < lower->load_by_def_count
               ? lower->load_by_def[scalar.def->index]
               : NULL;
         if (load == NULL || !(load->read_mask & BITFIELD_BIT(scalar.comp))) {
            lower->reason =
               "Apple9 DAG load is absent from the resource ledger";
            return AGX_APPLE9_VREG_INVALID;
         }
         if (load->block != lower->active_nir_block) {
            lower->reason =
               "Apple9 DAG load escaped its active control-flow region";
            return AGX_APPLE9_VREG_INVALID;
         }

         uint32_t index = apple9_lower_dag_scalar(lower, load->index);
         if (index == AGX_APPLE9_VREG_INVALID)
            return index;

         unsigned binding = lower->argument_base + load->argument;
         const bool uniform_base = load->address &&
            apple9_uniform_address(lower, load->address, &binding);
         uint32_t address = AGX_APPLE9_VREG_INVALID;
         if (load->address && !uniform_base)
            address = apple9_lower_global_address(lower, load->address);
         else if (!load->address && lower->buffer_table)
            address = apple9_buffer_address(lower, load->argument);
         if (!uniform_base && (load->address || lower->buffer_table) &&
             address == AGX_APPLE9_VREG_INVALID)
            return address;

         unsigned read_count = load->read_count;

         /* Preserve the semantic vector extent with one result tuple. Index
          * scale and byte displacement do not depend on that extent. */
         if (read_count >= 2) {
            const unsigned components = load->intr->def.num_components;
            const bool u16_vec =
               load->bit_size == 16 && (components == 2 || components == 4);
            uint8_t flags = apple9_current_load_flags(lower);
            const struct agx_apple9_device_load_contract contract = {
               .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
               .flags = flags,
               .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
            };
            const uint32_t base = a9_emit_device_load(
               &lower->program, binding, index, components, u16_vec ? 16 : 32,
               &contract);
            if (base == AGX_APPLE9_VREG_INVALID) {
               lower->reason =
                  "could not describe an Apple9 native vector load";
               return AGX_APPLE9_VREG_INVALID;
            }

            struct agx_apple9_vir_instr *memory =
               agx_apple9_block_last_instr(lower->program.current_block);
            memory->u.mem.index_shift = load->index_shift;
            memory->u.mem.offset = load->byte_offset;
            memory->u.mem.global = uniform_base;
            memory->memory_coherent =
               nir_intrinsic_has_access(load->intr) &&
               (nir_intrinsic_access(load->intr) &
                (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_ATOMIC)) != 0;
            if (lower->loop_depth > 0 && memory->memory_coherent)
               lower->has_loop_coherent_device_read = true;
            if (address != AGX_APPLE9_VREG_INVALID &&
                !apple9_attach_indirect_address(&lower->program, memory,
                                                address))
               return AGX_APPLE9_VREG_INVALID;

            if (u16_vec) {
               const nir_component_mask_t read_mask =
                  ((nir_intrinsic_access(load->intr) & ACCESS_VOLATILE)
                      ? BITFIELD_MASK(components)
                      : nir_def_components_read(scalar.def)) |
                  BITFIELD_BIT(scalar.comp);
               for (unsigned p = 0; p < components / 2; ++p) {
                  lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + 2 * p] =
                     base + p;
                  if (read_mask & BITFIELD_BIT(2 * p + 1)) {
                     uint32_t hi = apple9_dag_shift_imm(lower, nir_op_ushr,
                                                        base + p, 16);
                     if (hi == AGX_APPLE9_VREG_INVALID)
                        return AGX_APPLE9_VREG_INVALID;
                     lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + 2 * p + 1] = hi;
                  }
               }
            } else {
               for (unsigned c = 0; c < components; ++c) {
                  const unsigned lane_key = scalar.def->index * APPLE9_SSA_COMPONENTS + c;
                  lower->ssa_to_vreg[lane_key] = base + c;
               }
            }
            ++lower->active_emitted_load_count;
            ++lower->emitted_load_count;
            return lower->ssa_to_vreg[key];
         }

         const uint32_t source[] = {index};
         value = apple9_dag_emit(
            lower, AGX_APPLE9_VIR_DEVICE_LOAD,
            source, 1, binding);
         if (value == AGX_APPLE9_VREG_INVALID) {
            lower->reason = lower->reason != NULL
                               ? lower->reason
                               : "could not describe an Apple9 device load";
            return AGX_APPLE9_VREG_INVALID;
         }
         struct agx_apple9_vir_instr *memory =
            agx_apple9_block_last_instr(lower->program.current_block);
         memory->u.mem.global = uniform_base;
         memory->u.mem.bits = load->bit_size;
         memory->u.mem.index_shift = load->index_shift;
         memory->u.mem.offset = load->byte_offset + scalar.comp * (load->bit_size / 8);
         memory->memory_coherent =
            nir_intrinsic_has_access(load->intr) &&
            (nir_intrinsic_access(load->intr) &
             (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_ATOMIC)) != 0;
         if (lower->loop_depth > 0 && memory->memory_coherent)
            lower->has_loop_coherent_device_read = true;
         memory->u.mem.device_load_flags = apple9_current_load_flags(lower);
         memory->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
         if (address != AGX_APPLE9_VREG_INVALID &&
             !apple9_attach_indirect_address(&lower->program, memory, address))
            return AGX_APPLE9_VREG_INVALID;
         ++lower->active_emitted_load_count;
         ++lower->emitted_load_count;
      } else if (nir_def_instr_type(scalar.def) == nir_instr_type_alu) {
         nir_op op = nir_scalar_alu_op(scalar);

         if (scalar.def->bit_size == 16 &&
             (op == nir_op_fadd || op == nir_op_fsub || op == nir_op_fmul ||
              op == nir_op_ffma || op == nir_op_ffma_weak ||
              op == nir_op_fmin || op == nir_op_fmax)) {
            bool fma = op == nir_op_ffma || op == nir_op_ffma_weak;
            nir_scalar input[3];
            for (unsigned s = 0; s < (fma ? 3 : 2); ++s)
               input[s] = apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, s));
            if (op == nir_op_fmul) {
               /* NIR expresses division as a multiply by reciprocal. Keep
                * the reciprocal in FP32 for this use: binary16 reciprocals
                * overflow for small divisors even when the quotient fits.
                * Both inputs still enter their native FP16 hardware ports. */
               for (unsigned s = 0; s < 2; ++s) {
                  if (nir_scalar_is_alu(input[s]) &&
                      nir_scalar_alu_op(input[s]) == nir_op_frcp) {
                     uint32_t divisor = apple9_lower_dag_scalar(lower,
                        nir_scalar_chase_alu_src(input[s], 0));
                     uint32_t numerator = apple9_lower_dag_scalar(lower,
                        input[1 - s]);
                     if (divisor == AGX_APPLE9_VREG_INVALID ||
                         numerator == AGX_APPLE9_VREG_INVALID)
                        return AGX_APPLE9_VREG_INVALID;
                     uint32_t sources[] = {
                        apple9_dag_emit(lower, AGX_APPLE9_VIR_HRCP_F32, &divisor, 1, 3),
                        numerator};
                     value = apple9_dag_emit(lower, AGX_APPLE9_VIR_HMUL_MIXED, sources, 2, 0);
                     lower->ssa_to_vreg[key] = value;
                     return value;
                  }
               }
            }
            if (op == nir_op_fadd) {
               /* The compact half add can negate its second physical source.
                * Give subtraction its ordinary a-b semantics in VIR. */
               for (unsigned s = 0; s < 2; ++s) {
                  if (nir_scalar_is_alu(input[s]) &&
                      nir_scalar_alu_op(input[s]) == nir_op_fneg) {
                     nir_scalar positive = input[1 - s];
                     nir_scalar negative = nir_scalar_chase_alu_src(input[s], 0);
                     input[0] = positive;
                     input[1] = negative;
                     op = nir_op_fsub;
                     break;
                  }
               }
            }
            uint32_t sources[3];
            for (unsigned s = 0; s < (fma ? 3 : 2); ++s) {
               sources[s] = apple9_lower_dag_scalar(lower, input[s]);
               if (sources[s] == AGX_APPLE9_VREG_INVALID)
                  return sources[s];
            }
            enum agx_apple9_vir_opcode vir_op =
               fma ? AGX_APPLE9_VIR_HFMA
               : op == nir_op_fadd ? AGX_APPLE9_VIR_HADD
               : op == nir_op_fsub ? AGX_APPLE9_VIR_HSUB
               : op == nir_op_fmin ? AGX_APPLE9_VIR_HMIN
               : op == nir_op_fmax ? AGX_APPLE9_VIR_HMAX
                                    : AGX_APPLE9_VIR_HMUL;
            value = apple9_dag_emit(lower, vir_op,
               sources, fma ? 3 : 2, 0);
         } else if (op == nir_op_i2i8 || op == nir_op_i2i16 || op == nir_op_i2i32 ||
             op == nir_op_u2u8 || op == nir_op_u2u16 || op == nir_op_u2u32) {
            nir_scalar source_scalar =
               apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 0));
            const unsigned source_bits = source_scalar.def->bit_size;
            const unsigned destination_bits = scalar.def->bit_size;
            uint32_t source = apple9_lower_dag_scalar(lower, source_scalar);
            if (source == AGX_APPLE9_VREG_INVALID)
               return source;

            if (destination_bits <= source_bits) {
               /* Narrowing is a semantic truncation.  Keep the low bits in
                * the same SSA value; a narrow store consumes exactly those
                * bits, while any later widening emits its own extension. */
               value = source;
            } else if (op == nir_op_u2u8 || op == nir_op_u2u16 ||
                       op == nir_op_u2u32) {
               uint32_t mask = apple9_dag_imm(
                  lower,
                  source_bits == 32 ? UINT32_MAX : BITFIELD_MASK(source_bits));
               uint32_t sources[2] = {source, mask};
               if (mask != AGX_APPLE9_VREG_INVALID)
                  value = apple9_dag_emit(lower, AGX_APPLE9_VIR_IAND,
                                          sources, ARRAY_SIZE(sources), 0);
            } else {
               const unsigned shift = 32 - source_bits;
               uint32_t scale = apple9_dag_imm(lower, 1u << shift);
               uint32_t zero = apple9_dag_zero(lower);
               uint32_t sources[3] = {source, scale, zero};
               uint32_t shifted =
                  scale == AGX_APPLE9_VREG_INVALID ||
                        zero == AGX_APPLE9_VREG_INVALID
                     ? AGX_APPLE9_VREG_INVALID
                     : apple9_dag_emit(lower, AGX_APPLE9_VIR_IMAD, sources,
                                       ARRAY_SIZE(sources), 0);
               if (shifted != AGX_APPLE9_VREG_INVALID)
                  value =
                     apple9_dag_shift_imm(lower, nir_op_ishr, shifted, shift);
            }
         } else if (op == nir_op_f2f16 || op == nir_op_f2f16_rtne ||
                    op == nir_op_f2f32 ||
                    op == nir_op_unpack_half_2x16) {
            nir_scalar source_scalar = nir_scalar_chase_alu_src(scalar, 0);
            unsigned half = 0;
            if (op == nir_op_unpack_half_2x16) {
               nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(scalar.def));
               source_scalar = nir_get_scalar(alu->src[0].src.ssa,
                                               alu->src[0].swizzle[0]);
               half = scalar.comp;
            }
            bool narrow = op == nir_op_f2f16 || op == nir_op_f2f16_rtne;
            if ((narrow && source_scalar.def->bit_size != 32) ||
                (op == nir_op_f2f32 && source_scalar.def->bit_size != 16) ||
                half > 1) {
               lower->reason = "unsupported Apple9 float conversion width";
               return AGX_APPLE9_VREG_INVALID;
            }
            uint32_t source = apple9_lower_dag_scalar(lower, source_scalar);
            if (source != AGX_APPLE9_VREG_INVALID) {
               if (narrow) {
                  uint32_t conv =
                     apple9_dag_emit(lower, AGX_APPLE9_VIR_HALF_CONV, &source, 1, 0);
                  value = apple9_dag_emit_zero_hi16(lower, conv);
               } else {
                  value = apple9_dag_emit(lower, AGX_APPLE9_VIR_UNPACK_HALF,
                                          &source, 1, half);
               }
            }
         } else if (op == nir_op_bfmul || op == nir_op_bffma) {
            if (apple9_bf16_denorm_preserve(lower)) {
               lower->reason = "Apple9 bfloat16 ALU requires denorm-preserve lowering";
               return AGX_APPLE9_VREG_INVALID;
            }
            const unsigned arity = op == nir_op_bffma ? 3u : 2u;
            uint32_t srcs[3];
            bool ok = scalar.def->bit_size == 16;
            for (unsigned s = 0; ok && s < arity; ++s) {
               nir_scalar src_s = nir_scalar_chase_alu_src(scalar, s);
               if (src_s.def->bit_size != 16) {
                  ok = false;
                  break;
               }
               srcs[s] = apple9_lower_dag_scalar(lower, src_s);
               ok = srcs[s] != AGX_APPLE9_VREG_INVALID;
            }
            if (!ok) {
               if (!lower->reason)
                  lower->reason = "unsupported Apple9 bfloat16 ALU width";
               return AGX_APPLE9_VREG_INVALID;
            }
            uint32_t part = apple9_dag_emit(
               lower, op == nir_op_bffma ? AGX_APPLE9_VIR_BFFMA_PART : AGX_APPLE9_VIR_BF2_PART,
               srcs, arity, op == nir_op_bffma ? 0u : AGX_APPLE9_BF2_MUL);
            value = apple9_dag_emit_zero_hi16(lower, part);
         } else if (op == nir_op_f2bf || op == nir_op_bf2f) {
            nir_scalar source_scalar = nir_scalar_chase_alu_src(scalar, 0);
            if ((op == nir_op_f2bf && source_scalar.def->bit_size != 32) ||
                (op == nir_op_bf2f && source_scalar.def->bit_size != 16)) {
               lower->reason = "unsupported Apple9 bfloat16 conversion width";
               return AGX_APPLE9_VREG_INVALID;
            }
            if (op == nir_op_f2bf)
               value = apple9_try_lower_f2bf_alu(lower, scalar, source_scalar);
            if (value == AGX_APPLE9_VREG_INVALID && !lower->reason) {
               uint32_t source = apple9_lower_dag_scalar(lower, source_scalar);
               if (source != AGX_APPLE9_VREG_INVALID) {
                  if (op == nir_op_f2bf) {
                     uint32_t conv = apple9_dag_emit(
                        lower, AGX_APPLE9_VIR_HALF_CONV, &source, 1,
                        AGX_APPLE9_HALF_CONV_BFLOAT);
                     value = apple9_dag_emit_zero_hi16(lower, conv);
                  } else {
                     value = apple9_dag_shift_imm(lower, nir_op_ishl, source, 16);
                  }
               }
            }
         } else if (op == nir_op_unpack_unorm_2x16 || op == nir_op_unpack_snorm_2x16 ||
                    op == nir_op_unpack_unorm_4x8 || op == nir_op_unpack_snorm_4x8) {
            bool narrow = op == nir_op_unpack_unorm_4x8 || op == nir_op_unpack_snorm_4x8;
            bool sign = op == nir_op_unpack_snorm_2x16 || op == nir_op_unpack_snorm_4x8;
            unsigned mode = narrow ? (sign ? AGX_APPLE9_UNPACK_SNORM8 : AGX_APPLE9_UNPACK_UNORM8)
                                   : (sign ? AGX_APPLE9_UNPACK_SNORM16 : AGX_APPLE9_UNPACK_UNORM16);
            if (narrow && scalar.comp >= 2)
               mode |= AGX_APPLE9_UNPACK_HIGH_HALF;
            uint32_t source = apple9_lower_dag_source(lower, scalar, 0);
            if (source == AGX_APPLE9_VREG_INVALID)
               return source;
            uint32_t pair = a9_tuple(&lower->program, AGX_APPLE9_VIR_UNPACK_NORM, 2, &source, 1,
                                     mode);
            if (pair == AGX_APPLE9_VREG_INVALID)
               return pair;
            unsigned first = scalar.comp & ~1u;
            lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + first] = pair;
            lower->ssa_to_vreg[scalar.def->index * APPLE9_SSA_COMPONENTS + first + 1] = pair + 1;
            return pair + (scalar.comp & 1);
         } else if (op == nir_op_pack_unorm_2x16 ||
                    op == nir_op_pack_unorm_4x8 ||
                    op == nir_op_pack_snorm_2x16 ||
                    op == nir_op_pack_snorm_4x8) {
            bool bytes = op == nir_op_pack_unorm_4x8 || op == nir_op_pack_snorm_4x8;
            bool snorm = op == nir_op_pack_snorm_2x16 || op == nir_op_pack_snorm_4x8;
            nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(scalar.def));
            uint32_t sources[4];
            for (unsigned c = 0; c < (bytes ? 4 : 2); ++c) {
               nir_scalar input = nir_get_scalar(alu->src[0].src.ssa,
                                                 alu->src[0].swizzle[c]);
               sources[c] = apple9_lower_dag_scalar(lower, input);
               if (sources[c] == AGX_APPLE9_VREG_INVALID)
                  return AGX_APPLE9_VREG_INVALID;
            }
            value = apple9_dag_emit(
               lower,
               snorm ? (bytes ? AGX_APPLE9_VIR_PACK_SNORM_4X8
                              : AGX_APPLE9_VIR_PACK_SNORM_2X16)
                     : (bytes ? AGX_APPLE9_VIR_PACK_UNORM_4X8
                              : AGX_APPLE9_VIR_PACK_UNORM_2X16),
               sources, bytes ? 4 : 2, 0);
         } else if (op == nir_op_pack_half_2x16 ||
                    op == nir_op_pack_half_2x16_split) {
            nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(scalar.def));
            nir_scalar inputs[2];
            for (unsigned c = 0; c < 2; ++c) {
               unsigned s = op == nir_op_pack_half_2x16_split ? c : 0;
               unsigned channel = op == nir_op_pack_half_2x16_split ? 0 : c;
               inputs[c] = nir_get_scalar(alu->src[s].src.ssa,
                                           alu->src[s].swizzle[channel]);
            }
            uint32_t source = apple9_lower_dag_scalar(lower, inputs[0]);
            if (source == AGX_APPLE9_VREG_INVALID)
               return source;
            uint32_t upper;
            if (apple9_const_u32(inputs[1], &upper) && upper == 0) {
               uint32_t conv =
                  apple9_dag_emit(lower, AGX_APPLE9_VIR_HALF_CONV, &source, 1, 0);
               value = apple9_dag_emit_zero_hi16(lower, conv);
            } else {
               uint32_t sources[] = {source,
                  apple9_lower_dag_scalar(lower, inputs[1])};
               if (sources[1] != AGX_APPLE9_VREG_INVALID)
                  value = apple9_dag_emit(lower, AGX_APPLE9_VIR_PACK_HALF_2X16, sources, 2, 0);
            }
         } else if (op == nir_op_pack_32_2x16_split) {
            nir_scalar lo_s = apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 0));
            nir_scalar hi_s = apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 1));
            if (nir_def_instr_type(lo_s.def) == nir_instr_type_alu &&
                nir_scalar_alu_op(lo_s) == nir_op_f2bf &&
                nir_def_instr_type(hi_s.def) == nir_instr_type_alu &&
                nir_scalar_alu_op(hi_s) == nir_op_f2bf) {
               nir_scalar lo_f32 = nir_scalar_chase_alu_src(lo_s, 0);
               nir_scalar hi_f32 = nir_scalar_chase_alu_src(hi_s, 0);
               if (lo_f32.def->bit_size == 32 && hi_f32.def->bit_size == 32) {
                  uint32_t sources[2] = {
                     apple9_lower_dag_scalar(lower, lo_f32),
                     apple9_lower_dag_scalar(lower, hi_f32),
                  };
                  if (sources[0] != AGX_APPLE9_VREG_INVALID &&
                      sources[1] != AGX_APPLE9_VREG_INVALID)
                     value = apple9_dag_emit(lower, AGX_APPLE9_VIR_PACK_BFLOAT_2X16,
                                             sources, 2, 0);
               }
            } else {
               uint32_t lo = apple9_lower_dag_source(lower, scalar, 0);
               uint32_t hi = apple9_lower_dag_source(lower, scalar, 1);
               if (lo != AGX_APPLE9_VREG_INVALID && hi != AGX_APPLE9_VREG_INVALID)
                  value = apple9_pack_u16x2(lower, lo, hi);
            }
         } else if (op == nir_op_bcsel) {
            nir_scalar extr_hi, extr_lo, extr_shift;
            if (apple9_match_dynamic_extr(scalar, &extr_hi, &extr_lo,
                                          &extr_shift)) {
               uint32_t hi = apple9_lower_dag_scalar(lower, extr_hi);
               uint32_t lo = apple9_lower_dag_scalar(lower, extr_lo);
               uint32_t sh = apple9_lower_dag_scalar(lower, extr_shift);
               if (hi != AGX_APPLE9_VREG_INVALID &&
                   lo != AGX_APPLE9_VREG_INVALID &&
                   sh != AGX_APPLE9_VREG_INVALID)
                  value = a9_alu3(&lower->program, AGX_APPLE9_VIR_EXTR, hi, lo, sh, 0);
               lower->ssa_to_vreg[key] = value;
               return value;
            }
            uint32_t if_true = apple9_lower_dag_source(lower, scalar, 1);
            uint32_t if_false = apple9_lower_dag_source(lower, scalar, 2);
            if (if_true == AGX_APPLE9_VREG_INVALID ||
                if_false == AGX_APPLE9_VREG_INVALID) {
               value = AGX_APPLE9_VREG_INVALID;
            } else {
               value = apple9_emit_dag_bcsel_pred(
                  lower, nir_scalar_chase_alu_src(scalar, 0),
                  if_true, if_false, 0, scalar.def->bit_size == 16);
            }
         } else if (op == nir_op_b2i8 || op == nir_op_b2i16 || op == nir_op_b2i32) {
            /* Canonical zero/one fits every integer destination width. */
            value = apple9_lower_bool_scalar(
               lower, nir_scalar_chase_alu_src(scalar, 0));
         } else if (op == nir_op_b2f32) {
            uint32_t boolean = apple9_lower_bool_scalar(
               lower, nir_scalar_chase_alu_src(scalar, 0));
            if (boolean != AGX_APPLE9_VREG_INVALID)
               value =
                  apple9_dag_emit(lower, AGX_APPLE9_VIR_U2F32, &boolean, 1, 0);
         } else if (op == nir_op_fsqrt) {
            uint32_t source = apple9_lower_dag_source(lower, scalar, 0);
            if (source != AGX_APPLE9_VREG_INVALID) {
               bool half = scalar.def->bit_size == 16;
               uint32_t factor = apple9_dag_emit(
                  lower, half ? AGX_APPLE9_VIR_HSQRT_FACTOR
                              : AGX_APPLE9_VIR_FSQRT_FACTOR, &source, 1, 3);
               uint32_t sources[] = {factor, source};
               value = apple9_dag_emit(lower,
                  half ? AGX_APPLE9_VIR_HMUL_MIXED : AGX_APPLE9_VIR_FMUL,
                  sources, 2, 0);
            }
         } else if (op == nir_op_frcp || op == nir_op_frsq ||
                    op == nir_op_fsin_factor_agx || op == nir_op_fexp2 ||
                    op == nir_op_flog2 || op == nir_op_ffloor ||
                    op == nir_op_fceil || op == nir_op_ftrunc ||
                    op == nir_op_fround_even) {
            static const struct {
               nir_op nir;
               enum agx_apple9_vir_opcode f32, f16;
               bool has_f16;
            } specials[] = {
               {nir_op_frcp,            AGX_APPLE9_VIR_FRCP,        AGX_APPLE9_VIR_HRCP,        true},
               {nir_op_frsq,            AGX_APPLE9_VIR_FRSQ,        AGX_APPLE9_VIR_HRSQ,        true},
               {nir_op_fsin_factor_agx, AGX_APPLE9_VIR_FSIN_FACTOR, AGX_APPLE9_VIR_FSIN_FACTOR, false},
               {nir_op_fexp2,           AGX_APPLE9_VIR_FEXP2,       AGX_APPLE9_VIR_HEXP2,       true},
               {nir_op_flog2,           AGX_APPLE9_VIR_FLOG2,       AGX_APPLE9_VIR_HLOG2,       true},
               {nir_op_ffloor,          AGX_APPLE9_VIR_FFLOOR,      AGX_APPLE9_VIR_HFLOOR,      true},
               {nir_op_fceil,           AGX_APPLE9_VIR_FCEIL,       AGX_APPLE9_VIR_HCEIL,       true},
               {nir_op_ftrunc,          AGX_APPLE9_VIR_FTRUNC,      AGX_APPLE9_VIR_HTRUNC,      true},
               {nir_op_fround_even,     AGX_APPLE9_VIR_FROUND_EVEN, AGX_APPLE9_VIR_HROUND_EVEN, true},
            };
            bool half = scalar.def->bit_size == 16;
            enum agx_apple9_vir_opcode special = AGX_APPLE9_VIR_FRCP;
            bool found = false;
            for (unsigned i = 0; i < ARRAY_SIZE(specials); ++i) {
               if (specials[i].nir == op) {
                  if (half && !specials[i].has_f16)
                     return AGX_APPLE9_VREG_INVALID;
                  special = half ? specials[i].f16 : specials[i].f32;
                  found = true;
                  break;
               }
            }
            if (!found)
               return AGX_APPLE9_VREG_INVALID;
            uint32_t source = apple9_lower_dag_source(lower, scalar, 0);
            if (source != AGX_APPLE9_VREG_INVALID)
               value = apple9_dag_emit(lower, special,
                                       &source, 1, half ? 2 : 3);
         } else if (op == nir_op_bit_count || op == nir_op_ufind_msb ||
                    op == nir_op_bitfield_reverse) {
            uint32_t source = apple9_lower_dag_source(lower, scalar, 0);
            if (source != AGX_APPLE9_VREG_INVALID) {
               enum agx_apple9_vir_opcode vir_op =
                  op == nir_op_bit_count ? AGX_APPLE9_VIR_BIT_COUNT
                  : op == nir_op_ufind_msb ? AGX_APPLE9_VIR_UFIND_MSB
                                           : AGX_APPLE9_VIR_BIT_REVERSE;
               value = apple9_dag_emit(lower, vir_op, &source, 1, 0);
            }
         } else if (op == nir_op_u2f32 || op == nir_op_i2f32 ||
                    op == nir_op_u2f16 || op == nir_op_i2f16 ||
                    op == nir_op_f2i32 || op == nir_op_f2u32 ||
                    op == nir_op_f2i16 || op == nir_op_f2u16 ||
                    op == nir_op_f2i8 || op == nir_op_f2u8) {
            uint32_t source = apple9_lower_dag_source(lower, scalar, 0);
            if (source != AGX_APPLE9_VREG_INVALID) {
               unsigned bits = nir_scalar_chase_alu_src(scalar, 0).def->bit_size;
               bool to_f16 = op == nir_op_u2f16 || op == nir_op_i2f16;
               bool to_narrow_int = op == nir_op_f2i16 || op == nir_op_f2u16 ||
                                    op == nir_op_f2i8 || op == nir_op_f2u8;
               /* Native int->f16 handles 16- and 32-bit sources directly.
                * Extend narrower inputs (or <32-bit inputs to f32) first. */
               if ((bits < 32 && (op == nir_op_u2f32 || op == nir_op_i2f32)) ||
                   (bits < 16 && to_f16)) {
                  if (op == nir_op_u2f16 || op == nir_op_u2f32) {
                     uint32_t sources[] = {
                        source, apple9_dag_imm(lower, BITFIELD_MASK(bits))};
                     source = apple9_dag_emit(lower, AGX_APPLE9_VIR_IAND, sources, 2, 0);
                  } else {
                     source = apple9_dag_shift_imm(lower, nir_op_ishl,
                                                   source, 32 - bits);
                     source = apple9_dag_shift_imm(lower, nir_op_ishr,
                                                   source, 32 - bits);
                  }
                  if (source == AGX_APPLE9_VREG_INVALID)
                     return source;
               }
               /* The integer conversions read an FP32 source. Widen binary16
                * values held in the low register half first. */
               if (bits == 16 &&
                   (op == nir_op_f2i32 || op == nir_op_f2u32 || to_narrow_int)) {
                  source = apple9_dag_emit(lower, AGX_APPLE9_VIR_UNPACK_HALF, &source, 1, 0);
                  if (source == AGX_APPLE9_VREG_INVALID)
                     return source;
               }
               enum agx_apple9_vir_opcode vir_op;
               if (to_f16) {
                  bool is_signed = op == nir_op_i2f16;
                  vir_op = bits == 16
                              ? (is_signed ? AGX_APPLE9_VIR_I16_2F16
                                           : AGX_APPLE9_VIR_U16_2F16)
                              : (is_signed ? AGX_APPLE9_VIR_I2F16
                                           : AGX_APPLE9_VIR_U2F16);
               } else if (to_narrow_int) {
                  bool is_signed = op == nir_op_f2i16 || op == nir_op_f2i8;
                  vir_op = scalar.def->bit_size == 16
                              ? (is_signed ? AGX_APPLE9_VIR_F2I16
                                           : AGX_APPLE9_VIR_F2U16)
                              : (is_signed ? AGX_APPLE9_VIR_F2I8
                                           : AGX_APPLE9_VIR_F2U8);
               } else {
                  vir_op = op == nir_op_u2f32 ? AGX_APPLE9_VIR_U2F32
                           : op == nir_op_i2f32 ? AGX_APPLE9_VIR_I2F32
                           : op == nir_op_f2i32 ? AGX_APPLE9_VIR_F2I32
                                                : AGX_APPLE9_VIR_F2U32;
               }
               value = apple9_dag_emit(lower, vir_op, &source, 1, 0);
            }
         } else if ((op == nir_op_iadd_sat || op == nir_op_uadd_sat ||
                     op == nir_op_isub_sat || op == nir_op_usub_sat) &&
                    scalar.def->bit_size == 32) {
            uint32_t a = apple9_lower_dag_source(lower, scalar, 0);
            uint32_t b = apple9_lower_dag_source(lower, scalar, 1);
            if (a != AGX_APPLE9_VREG_INVALID && b != AGX_APPLE9_VREG_INVALID) {
               bool is_sub = op == nir_op_isub_sat || op == nir_op_usub_sat;
               bool is_signed = op == nir_op_iadd_sat || op == nir_op_isub_sat;
               value = a9_iadd_sat(&lower->program, a, b, is_sub, is_signed);
            }
         } else if (op == nir_op_inot || op == nir_op_fneg ||
                    op == nir_op_fabs || op == nir_op_ineg) {
            uint32_t source = apple9_lower_dag_source(lower, scalar, 0);
            if (source == AGX_APPLE9_VREG_INVALID)
               return source;
            bool half = scalar.def->bit_size == 16;
            uint32_t immediate = op == nir_op_fneg   ? (half ? 0x8000u : 0x80000000u)
                                 : op == nir_op_fabs ? (half ? 0x7fffu : 0x7fffffffu)
                                 : op == nir_op_inot ? UINT32_MAX
                                                     : 0;
            uint32_t other = apple9_dag_imm(lower, immediate);
            if (other == AGX_APPLE9_VREG_INVALID)
               return other;
            uint32_t sources[2];
            enum agx_apple9_vir_opcode vir_op;
            if (op == nir_op_ineg) {
               sources[0] = other;
               sources[1] = source;
               vir_op = AGX_APPLE9_VIR_ISUB;
            } else {
               sources[0] = source;
               sources[1] = other;
               vir_op =
                  op == nir_op_fabs ? AGX_APPLE9_VIR_IAND : AGX_APPLE9_VIR_IXOR;
            }
            value = apple9_dag_emit(lower, vir_op, sources, 2, 0);
         } else if (op == nir_op_unpack_64_2x32_split_x ||
                    op == nir_op_unpack_64_2x32_split_y) {
            /* Extended multiply exposes the hardware product tuple directly.
             * General 64-bit arithmetic remains outside this scalar backend. */
            uint32_t product = apple9_lower_dag_source(lower, scalar, 0);
            if (product != AGX_APPLE9_VREG_INVALID)
               value = product + (op == nir_op_unpack_64_2x32_split_y);
         } else if (op == nir_op_imul_high || op == nir_op_umul_high ||
                    op == nir_op_imul_2x32_64 || op == nir_op_umul_2x32_64) {
            uint32_t sources[] = {
               apple9_lower_dag_source(lower, scalar, 0),
               apple9_lower_dag_source(lower, scalar, 1),
            };
            if (sources[0] != AGX_APPLE9_VREG_INVALID &&
                sources[1] != AGX_APPLE9_VREG_INVALID) {
               uint32_t product = a9_tuple(
                  &lower->program, AGX_APPLE9_VIR_IMUL_WIDE, 2, sources, 2,
                  op == nir_op_imul_high || op == nir_op_imul_2x32_64);
               if (product != AGX_APPLE9_VREG_INVALID)
                  value = product + !wide_product;
            }
         } else if (op == nir_op_imul || op == nir_op_amul) {
            uint32_t sources[3] = {
               apple9_lower_dag_source(lower, scalar, 0),
               apple9_lower_dag_source(lower, scalar, 1),
               apple9_dag_zero(lower),
            };
            if (sources[0] != AGX_APPLE9_VREG_INVALID &&
                sources[1] != AGX_APPLE9_VREG_INVALID &&
                sources[2] != AGX_APPLE9_VREG_INVALID)
               value = apple9_dag_emit(lower, AGX_APPLE9_VIR_IMAD, sources,
                                       3, 0);
         } else if (op == nir_op_ishl || op == nir_op_ishr || op == nir_op_ushr) {
            nir_scalar shift =
               apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 1));
            unsigned bits = scalar.def->bit_size;
            uint32_t amount;
            if (op == nir_op_ishl && bits == 32 &&
                apple9_const_u32(shift, &amount)) {
               unsigned s = amount & 31;
               nir_scalar lhs =
                  apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 0));
               if (s > 0 &&
                   nir_def_instr_type(lhs.def) == nir_instr_type_alu &&
                   nir_scalar_alu_op(lhs) == nir_op_iand) {
                  for (unsigned i = 0; i < 2; ++i) {
                     uint32_t mask;
                     if (!apple9_const_u32(nir_scalar_chase_alu_src(lhs, i), &mask) ||
                         !mask || mask == UINT32_MAX || (mask & (mask + 1)))
                        continue;
                     unsigned width = util_bitcount(mask);
                     if (lower->program.arch == AGX_ARCH_APPLE9 &&
                         s + width < 32) {
                        uint32_t src = apple9_lower_dag_source(lower, lhs, 1 - i);
                        if (src != AGX_APPLE9_VREG_INVALID)
                           value = a9_bfi_imm(&lower->program, src, s, width);
                        lower->ssa_to_vreg[key] = value;
                        return value;
                     }
                  }
               }
            }
            uint32_t source = apple9_lower_dag_source(lower, scalar, 0);
            if (source == AGX_APPLE9_VREG_INVALID)
               return source;
            /* Narrow SSA values occupy 32-bit registers whose high bits are
             * undefined. Right shifts observe those bits unless the input is
             * extended first. Left shifts only need the width-correct count:
             * their low bits are independent of the undefined high bits. */
            if (bits < 32 && op == nir_op_ushr) {
               uint32_t sources[] = {source, apple9_dag_imm(lower, BITFIELD_MASK(bits))};
               source = apple9_dag_emit(lower, AGX_APPLE9_VIR_IAND, sources, 2, 0);
            } else if (bits < 32 && op == nir_op_ishr) {
               source = apple9_dag_shift_imm(lower, nir_op_ishl, source, 32 - bits);
               source = apple9_dag_shift_imm(lower, nir_op_ishr, source, 32 - bits);
            }
            value = apple9_const_u32(shift, &amount)
                       ? apple9_dag_shift_imm(lower, op, source, amount & (bits - 1))
                       : apple9_dag_shift_variable(lower, op, source, shift, bits);
         } else if (op == nir_op_fsat) {
            uint32_t source = apple9_lower_dag_source(lower, scalar, 0);
            if (source != AGX_APPLE9_VREG_INVALID) {
               const bool is_half = scalar.def->bit_size == 16;
               value = apple9_dag_emit(
                  lower, AGX_APPLE9_VIR_FSAT,
                  &source, 1, 0);
               if (value != AGX_APPLE9_VREG_INVALID && is_half)
                  agx_apple9_block_last_instr(lower->program.current_block)->half_op = true;
            }
         } else if (op == nir_op_ffma || op == nir_op_ffma_weak) {
            uint32_t sources[3] = {
               apple9_lower_dag_source(lower, scalar, 0),
               apple9_lower_dag_source(lower, scalar, 1),
               apple9_lower_dag_source(lower, scalar, 2),
            };
            if (sources[0] != AGX_APPLE9_VREG_INVALID &&
                sources[1] != AGX_APPLE9_VREG_INVALID &&
                sources[2] != AGX_APPLE9_VREG_INVALID)
               value = apple9_dag_emit(lower, AGX_APPLE9_VIR_FMA, sources,
                                       3, 0);
         } else {
            if (op == nir_op_iadd) {
               for (unsigned i = 0; i < 2; ++i) {
                  nir_scalar mul = apple9_chase_trivial(
                     nir_scalar_chase_alu_src(scalar, i));
                  if (nir_def_instr_type(mul.def) != nir_instr_type_alu ||
                      (nir_scalar_alu_op(mul) != nir_op_imul &&
                       nir_scalar_alu_op(mul) != nir_op_amul))
                     continue;
                  /* Low-product IMAD has the same wrapping arithmetic as
                   * NIR's multiply followed by add, including signed data. */
                  uint32_t sources[] = {
                     apple9_lower_dag_source(lower, mul, 0),
                     apple9_lower_dag_source(lower, mul, 1),
                     apple9_lower_dag_source(lower, scalar, 1 - i),
                  };
                  if (sources[0] != AGX_APPLE9_VREG_INVALID &&
                      sources[1] != AGX_APPLE9_VREG_INVALID &&
                      sources[2] != AGX_APPLE9_VREG_INVALID)
                     value = apple9_dag_emit(
                        lower, AGX_APPLE9_VIR_IMAD, sources, 3, 0);
                  lower->ssa_to_vreg[key] = value;
                  return value;
               }
            }
            /* x & (2^w - 1) and (x >> k) & (2^w - 1) are one bitfield
             * extract: the logical shift-right immediate form with a width. */
            for (unsigned i = 0; op == nir_op_iand &&
                                 scalar.def->bit_size == 32 && i < 2; ++i) {
               uint32_t mask, amount;
               if (!apple9_const_u32(nir_scalar_chase_alu_src(scalar, i), &mask) ||
                   !mask || mask == UINT32_MAX)
                  continue;
               if (!(mask & (mask + 1))) {
                  unsigned width = util_bitcount(mask), offset = 0;
                  nir_scalar field =
                     apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 1 - i));
                  uint32_t source;
                  if (nir_def_instr_type(field.def) == nir_instr_type_alu &&
                      nir_scalar_alu_op(field) == nir_op_ushr &&
                      field.def->bit_size == 32 &&
                      apple9_const_u32(nir_scalar_chase_alu_src(field, 1), &amount)) {
                     offset = amount & 31;
                     source = apple9_lower_dag_source(lower, field, 0);
                  } else {
                     source = apple9_lower_dag_source(lower, scalar, 1 - i);
                  }
                  value = apple9_dag_extract(lower, source, offset,
                                             offset + width >= 32 ? 0 : width);
                  lower->ssa_to_vreg[key] = value;
                  return value;
               }
               /* (x << s) & (((1u << w) - 1) << s) is one masked left shift
                * (bfi_imm). */
               unsigned s = ffs(mask) - 1;
               uint32_t low_mask = mask >> s;
               if (lower->program.arch == AGX_ARCH_APPLE9 &&
                   s > 0 && !(low_mask & (low_mask + 1))) {
                  unsigned width = util_bitcount(low_mask);
                  nir_scalar field =
                     apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 1 - i));
                  if (s + width < 32 &&
                      nir_def_instr_type(field.def) == nir_instr_type_alu &&
                      nir_scalar_alu_op(field) == nir_op_ishl &&
                      field.def->bit_size == 32 &&
                      apple9_const_u32(nir_scalar_chase_alu_src(field, 1), &amount) &&
                      (amount & 31) == s) {
                     uint32_t source = apple9_lower_dag_source(lower, field, 0);
                     if (source != AGX_APPLE9_VREG_INVALID)
                        value = a9_bfi_imm(&lower->program, source, s, width);
                     lower->ssa_to_vreg[key] = value;
                     return value;
                  }
               }
            }
            /* a & ~b selects the single-instruction IANDN (andn2). */
            for (unsigned i = 0; op == nir_op_iand &&
                                 scalar.def->bit_size >= 8 && i < 2; ++i) {
               nir_scalar inv =
                  apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, i));
               if (nir_def_instr_type(inv.def) == nir_instr_type_alu &&
                   nir_scalar_alu_op(inv) == nir_op_inot) {
                  uint32_t a = apple9_lower_dag_source(lower, scalar, 1 - i);
                  uint32_t b = apple9_lower_dag_source(lower, inv, 0);
                  if (a != AGX_APPLE9_VREG_INVALID &&
                      b != AGX_APPLE9_VREG_INVALID)
                     value = a9_alu2(&lower->program, AGX_APPLE9_VIR_IANDN, a, b, 0);
                  lower->ssa_to_vreg[key] = value;
                  return value;
               }
            }
            /* (hi << (32 - k)) | (lo >> k) selects single-instruction EXTR. */
            for (unsigned i = 0; op == nir_op_ior &&
                                 scalar.def->bit_size == 32 && i < 2; ++i) {
               nir_scalar shl =
                  apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, i));
               nir_scalar shr =
                  apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 1 - i));
               uint32_t shl_amt, shr_amt;
               if (nir_def_instr_type(shl.def) == nir_instr_type_alu &&
                   nir_def_instr_type(shr.def) == nir_instr_type_alu &&
                   nir_scalar_alu_op(shl) == nir_op_ishl &&
                   nir_scalar_alu_op(shr) == nir_op_ushr &&
                   apple9_const_u32(nir_scalar_chase_alu_src(shl, 1), &shl_amt) &&
                   apple9_const_u32(nir_scalar_chase_alu_src(shr, 1), &shr_amt)) {
                  unsigned k = shr_amt & 31;
                  if (k >= 1 && k <= 31 && (shl_amt & 31) == 32 - k) {
                     uint32_t hi = apple9_lower_dag_source(lower, shl, 0);
                     uint32_t lo = apple9_lower_dag_source(lower, shr, 0);
                     if (hi != AGX_APPLE9_VREG_INVALID &&
                         lo != AGX_APPLE9_VREG_INVALID)
                        value = a9_alu3_imm(&lower->program, AGX_APPLE9_VIR_EXTR, hi, lo, k, 0);
                     lower->ssa_to_vreg[key] = value;
                     return value;
                  }
               }
            }
            /* (u2u32(f2bf(hi)) << 16) | u2u32(f2bf(lo)) -> PACK_BFLOAT_2X16. */
            for (unsigned i = 0; op == nir_op_ior &&
                                 scalar.def->bit_size == 32 && i < 2; ++i) {
               nir_scalar hi_shl =
                  apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, i));
               nir_scalar lo_u32 =
                  apple9_chase_trivial(nir_scalar_chase_alu_src(scalar, 1 - i));
               uint32_t shl_amt;
               if (nir_def_instr_type(hi_shl.def) == nir_instr_type_alu &&
                   nir_scalar_alu_op(hi_shl) == nir_op_ishl &&
                   apple9_const_u32(nir_scalar_chase_alu_src(hi_shl, 1), &shl_amt) &&
                   (shl_amt & 31) == 16) {
                  nir_scalar hi_u32 =
                     apple9_chase_trivial(nir_scalar_chase_alu_src(hi_shl, 0));
                  if (nir_def_instr_type(hi_u32.def) == nir_instr_type_alu &&
                      nir_scalar_alu_op(hi_u32) == nir_op_u2u32 &&
                      nir_def_instr_type(lo_u32.def) == nir_instr_type_alu &&
                      nir_scalar_alu_op(lo_u32) == nir_op_u2u32) {
                     nir_scalar hi_bf =
                        apple9_chase_trivial(nir_scalar_chase_alu_src(hi_u32, 0));
                     nir_scalar lo_bf =
                        apple9_chase_trivial(nir_scalar_chase_alu_src(lo_u32, 0));
                     if (nir_def_instr_type(hi_bf.def) == nir_instr_type_alu &&
                         nir_scalar_alu_op(hi_bf) == nir_op_f2bf &&
                         nir_def_instr_type(lo_bf.def) == nir_instr_type_alu &&
                         nir_scalar_alu_op(lo_bf) == nir_op_f2bf) {
                        nir_scalar hi_f32 = nir_scalar_chase_alu_src(hi_bf, 0);
                        nir_scalar lo_f32 = nir_scalar_chase_alu_src(lo_bf, 0);
                        if (hi_f32.def->bit_size == 32 &&
                            lo_f32.def->bit_size == 32) {
                           uint32_t sources[2] = {
                              apple9_lower_dag_scalar(lower, lo_f32),
                              apple9_lower_dag_scalar(lower, hi_f32),
                           };
                           if (sources[0] != AGX_APPLE9_VREG_INVALID &&
                               sources[1] != AGX_APPLE9_VREG_INVALID)
                              value = apple9_dag_emit(
                                 lower, AGX_APPLE9_VIR_PACK_BFLOAT_2X16, sources, 2, 0);
                           lower->ssa_to_vreg[key] = value;
                           return value;
                        }
                     }
                  }
               }
            }
            enum agx_apple9_vir_opcode bin_op;
            if (apple9_dag_binary_lookup(op, &bin_op)) {
               uint32_t sources[2] = {
                  apple9_lower_dag_source(lower, scalar, 0),
                  apple9_lower_dag_source(lower, scalar, 1),
               };
               if (sources[0] != AGX_APPLE9_VREG_INVALID &&
                   sources[1] != AGX_APPLE9_VREG_INVALID) {
                  value = apple9_dag_emit(lower, bin_op, sources, 2, 0);
                  if (lower->program.arch == AGX_ARCH_APPLE9 &&
                      scalar.def->bit_size == 16 &&
                      value != AGX_APPLE9_VREG_INVALID &&
                      (bin_op == AGX_APPLE9_VIR_IADD ||
                       bin_op == AGX_APPLE9_VIR_ISUB ||
                       bin_op == AGX_APPLE9_VIR_IAND ||
                       bin_op == AGX_APPLE9_VIR_IOR ||
                       bin_op == AGX_APPLE9_VIR_IXOR)) {
                     struct agx_apple9_vir_instr *last =
                        agx_apple9_block_last_instr(lower->program.current_block);
                     if (last && a9_dst_is_ssa(last->dst) && last->dst.value == value)
                        last->dst.half = 1;
                  }
               }
            }
         }
      }
   }

   if (value == AGX_APPLE9_VREG_INVALID && lower->reason == NULL)
      lower->reason =
         "Apple9 DAG compiler encountered an unsupported scalar operation";
   if (value != AGX_APPLE9_VREG_INVALID)
      lower->ssa_to_vreg[key] = value;
   return value;
}

static bool
apple9_lower_buffer_store_operands(struct apple9_dag_lower *lower,
                                   struct apple9_buffer_store *store)
{
   for (unsigned c = 0; c < ARRAY_SIZE(store->output); ++c)
      store->output[c] = AGX_APPLE9_VREG_INVALID;

   for (unsigned c = 0; c < store->components; ++c) {
      store->output[c] = apple9_lower_dag_scalar(
         lower,
         apple9_chase_trivial(nir_get_scalar(store->intr->src[0].ssa, c)));
      if (store->output[c] == AGX_APPLE9_VREG_INVALID)
         return false;
   }

   uint32_t index = apple9_lower_dag_scalar(lower, store->index);
   store->lowered_index = index;
   return index != AGX_APPLE9_VREG_INVALID;
}

static bool
apple9_emit_buffer_store(struct apple9_dag_lower *lower,
                         const struct apple9_buffer_store *store)
{
   if (store->lowered_index == AGX_APPLE9_VREG_INVALID)
      return false;

   unsigned binding = lower->argument_base + store->argument;
   const bool uniform_base = store->address &&
      apple9_uniform_address(lower, store->address, &binding);
   uint32_t address = AGX_APPLE9_VREG_INVALID;
   if (store->address && !uniform_base)
      address = apple9_lower_global_address(lower, store->address);
   else if (!store->address && lower->buffer_table)
      address = apple9_buffer_address(lower, store->argument);
   if (!uniform_base && (store->address || lower->buffer_table) &&
       address == AGX_APPLE9_VREG_INVALID)
      return false;
   const uint32_t *store_data = store->output;
   uint32_t packed[2];
   if (store->bit_size == 16 &&
       (store->components == 2 || store->components == 4)) {
      for (unsigned p = 0; p < store->components / 2; ++p) {
         packed[p] = apple9_pack_u16x2(lower, store->output[2 * p],
                                       store->output[2 * p + 1]);
         if (packed[p] == AGX_APPLE9_VREG_INVALID)
            return false;
      }
      store_data = packed;
   }
   if (!agx_apple9_vir_emit_device_store(&lower->program, binding,
                                         store->lowered_index, store_data,
                                         store->components, store->bit_size))
      return false;
   struct agx_apple9_vir_instr *memory =
      agx_apple9_block_last_instr(lower->program.current_block);
   memory->u.mem.global = uniform_base;
   memory->u.mem.index_shift = store->index_shift;
   memory->u.mem.offset = store->byte_offset;
   memory->memory_coherent =
      nir_intrinsic_has_access(store->intr) &&
      (nir_intrinsic_access(store->intr) &
       (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_ATOMIC)) != 0;
   return address == AGX_APPLE9_VREG_INVALID ||
          apple9_attach_indirect_address(&lower->program, memory, address);
}

static bool
apple9_emit_buffer_atomic(struct apple9_dag_lower *lower,
                          const struct apple9_buffer_atomic *atomic)
{
   uint32_t index = atomic->index_scale == 0
                       ? apple9_dag_zero(lower)
                       : apple9_lower_dag_scalar(lower, atomic->index);
   if (index == AGX_APPLE9_VREG_INVALID)
      return false;

   if (atomic->index_scale > 1) {
      uint32_t scale = apple9_dag_imm(lower, atomic->index_scale);
      uint32_t zero = apple9_dag_zero(lower);
      uint32_t sources[3] = {index, scale, zero};
      if (scale == AGX_APPLE9_VREG_INVALID || zero == AGX_APPLE9_VREG_INVALID)
         return false;
      index = apple9_dag_emit(lower, AGX_APPLE9_VIR_IMAD, sources,
                              ARRAY_SIZE(sources), 0);
   }
   if (atomic->index_add != 0 && index != AGX_APPLE9_VREG_INVALID) {
      uint32_t add = apple9_dag_imm(lower, atomic->index_add);
      uint32_t sources[2] = {index, add};
      index = add == AGX_APPLE9_VREG_INVALID
                 ? AGX_APPLE9_VREG_INVALID
                 : apple9_dag_emit(lower, AGX_APPLE9_VIR_IADD, sources,
                                   ARRAY_SIZE(sources), 0);
   }
   if (index == AGX_APPLE9_VREG_INVALID)
      return false;

   const bool discard = nir_def_components_read(&atomic->intr->def) == 0;
   unsigned data_src = atomic->address ? 1 : 2;
   uint32_t data[2];
   unsigned data_components = 1;
   if (atomic->op == AGX_APPLE9_ATOMIC_CMPXCHG) {
      /* Native tuple order is desired, compare. NIR spells the sources as
       * compare, desired. */
      data[0] = apple9_lower_dag_scalar(
         lower, apple9_chase_trivial(nir_get_scalar(atomic->intr->src[data_src + 1].ssa,
                                                     0)));
      data[1] = apple9_lower_dag_scalar(
         lower, apple9_chase_trivial(nir_get_scalar(atomic->intr->src[data_src].ssa,
                                                     0)));
      data_components = 2;
      for (unsigned c = 0; c < data_components; ++c) {
         if (data[c] == AGX_APPLE9_VREG_INVALID)
            return false;
      }
   } else {
      nir_scalar scalar = apple9_chase_trivial(
         nir_get_scalar(atomic->intr->src[data_src].ssa, 0));
      data[0] = apple9_lower_dag_scalar(lower, scalar);
      if (data[0] == AGX_APPLE9_VREG_INVALID)
         return false;


   }

   uint32_t result = AGX_APPLE9_VREG_INVALID;
   unsigned binding = lower->argument_base + atomic->argument;
   const bool uniform_base = atomic->address &&
      apple9_uniform_address(lower, atomic->address, &binding);
   uint32_t address = atomic->address && !uniform_base
                         ? apple9_lower_global_address(lower, atomic->address)
                         : AGX_APPLE9_VREG_INVALID;
   if (!atomic->address && lower->buffer_table)
      address = apple9_buffer_address(lower, atomic->argument);
   if (!uniform_base && (atomic->address || lower->buffer_table) &&
       address == AGX_APPLE9_VREG_INVALID)
      return false;
   if (!agx_apple9_vir_emit_device_atomic(
          &lower->program, binding, index,
          data, data_components, atomic->op, discard, &result)) {
      lower->reason = "could not emit an Apple9 VIR device atomic";
      return false;
   }
   struct agx_apple9_vir_instr *memory =
      agx_apple9_block_last_instr(lower->program.current_block);
   if (memory && memory->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
      memory = agx_apple9_instr_prev(memory);
   if (uniform_base && memory && memory->op == AGX_APPLE9_VIR_DEVICE_ATOMIC)
      memory->u.mem.global = true;

   if (address != AGX_APPLE9_VREG_INVALID &&
       !apple9_attach_indirect_address(&lower->program, memory, address))
      return false;

   if (!discard) {
      if (lower->loop_depth > 0)
         lower->has_loop_coherent_device_read = true;
      const unsigned key = atomic->intr->def.index * APPLE9_SSA_COMPONENTS;
      if (key >= lower->ssa_map_count) {
         lower->reason = "Apple9 atomic has an invalid SSA index";
         return false;
      }
      /* Preserve the pending value until its real first consumer. Scoreboard
       * allocation selects a free slot and the ordinary register allocator
       * selects the result-publication landing GPR. */
      lower->ssa_to_vreg[key] = result;
   }

   return true;
}


static unsigned
apple9_load_instruction_count_in_block(const struct apple9_dag_lower *lower,
                                       nir_block *block)
{
   return lower->block_load_count && block->index < lower->num_nir_blocks
             ? lower->block_load_count[block->index]
             : 0;
}

static struct apple9_buffer_store *
apple9_find_store(struct util_dynarray *stores, nir_intrinsic_instr *intr)
{
   util_dynarray_foreach(stores, struct apple9_buffer_store, store) {
      if (store->intr == intr)
         return store;
   }
   return NULL;
}

static struct apple9_buffer_atomic *
apple9_find_atomic(struct apple9_dag_lower *lower, nir_intrinsic_instr *intr)
{
   for (unsigned i = 0; i < lower->atomic_count; ++i) {
      if (lower->atomics[i].intr == intr)
         return &lower->atomics[i];
   }
   return NULL;
}


static uint32_t
apple9_pack_coverage(struct apple9_dag_lower *lower, uint32_t affected,
                     uint32_t live)
{
   if (lower->program.arch == AGX_ARCH_APPLE10) {
      /* Apple10 (G17G) control word: bits 0-7 keep K, bits 24-31 target T.
       * Target all samples (0xff) and keep affected live covered samples. */
      uint32_t target_src[] = {affected, lower->coverage_mask};
      uint32_t target = apple9_dag_emit(lower, AGX_APPLE9_VIR_IAND, target_src, 2, 0);
      uint32_t keep_src[] = {live, target};
      uint32_t keep = apple9_dag_emit(lower, AGX_APPLE9_VIR_IAND, keep_src, 2, 0);
      uint32_t sources[] = {keep, apple9_dag_imm(lower, 0xff000000u)};
      return apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, sources, 2, 0);
   }
   uint32_t low[] = {affected, lower->coverage_mask};
   affected = apple9_dag_emit(lower, AGX_APPLE9_VIR_IAND, low, 2, 0);
   uint32_t middle = apple9_dag_shift_imm(lower, nir_op_ishl, affected, 4);
   uint32_t middle_mask[] = {middle, lower->coverage_control};
   middle = apple9_dag_emit(lower, AGX_APPLE9_VIR_IAND, middle_mask, 2, 0);
   uint32_t pack[] = {affected, apple9_dag_imm(lower, 256), middle};
   uint32_t control = apple9_dag_emit(lower, AGX_APPLE9_VIR_IMAD, pack, 3, 0);
   uint32_t live_mask[] = {live, lower->coverage_mask};
   live = apple9_dag_emit(lower, AGX_APPLE9_VIR_IAND, live_mask, 2, 0);
   uint32_t sources[] = {control, live};
   control = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, sources, 2, 0);
   return control;
}

/* Releasing the depth/stencil domain ends testing for the fragment, so tests
 * repeated in a loop (per-sample shading) release once after the loop. */
bool
apple9_emit_zs_release(struct apple9_dag_lower *lower)
{
   lower->releases_zs = true;
   if (lower->defer_zs_release)
      return true;
   if (lower->loop_depth) {
      lower->zs_release_pending = true;
      return true;
   }
   return agx_apple9_vir_emit_side_effect(&lower->program,
      AGX_APPLE9_VIR_TILE_FENCE, NULL, 0, 1);
}

static bool
apple9_emit_coverage(struct apple9_dag_lower *lower, uint32_t affected,
                     uint32_t live, bool tests)
{
   uint32_t control = apple9_pack_coverage(lower, affected, live);
   uint32_t publish[] = {control, control};
   control = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, publish, 2, 0);
   if (control != AGX_APPLE9_VREG_INVALID)
      agx_apple9_block_last_instr(lower->program.current_block)->dst.is_pub = true;
   return control != AGX_APPLE9_VREG_INVALID &&
      (!tests || apple9_acquire_tile_preamble(lower)) &&
      (!tests || agx_apple9_vir_emit_side_effect(&lower->program,
         AGX_APPLE9_VIR_TILE_ACCESS, NULL, 0, 1)) &&
      agx_apple9_vir_emit_side_effect(&lower->program,
         AGX_APPLE9_VIR_COVERAGE, &control, 1, 0) &&
      (!tests || apple9_emit_zs_release(lower));
}

static bool
apple9_dag_scalar_cached(const struct apple9_dag_lower *lower,
                         nir_scalar scalar)
{
   scalar = apple9_chase_trivial(scalar);
   if (scalar.def->bit_size == 1 || scalar.comp >= APPLE9_SSA_COMPONENTS)
      return false;
   unsigned key = scalar.def->index * APPLE9_SSA_COMPONENTS + scalar.comp;
   return key < lower->ssa_map_count &&
          lower->ssa_to_vreg[key] != AGX_APPLE9_VREG_INVALID;
}

static bool
apple9_flush_vary_stores(struct apple9_dag_lower *lower)
{
   for (unsigned i = 0; i < lower->pending_vary_store_count; ++i) {
      uint32_t pub = lower->pending_vary_stores[i].publication;
      if (!agx_apple9_vir_emit_side_effect(
             &lower->program, AGX_APPLE9_VIR_VARY_STORE, &pub, 1,
             lower->pending_vary_stores[i].slot))
         return false;
   }
   lower->pending_vary_store_count = 0;
   return true;
}

static bool
apple9_emit_graphics_output(struct apple9_dag_lower *lower,
                            nir_intrinsic_instr *intr)
{
   const bool fragment = lower->nir->info.stage == MESA_SHADER_FRAGMENT;
   if (fragment) {
      if (intr->intrinsic != nir_intrinsic_store_local_pixel_agx ||
          (intr->src[1].ssa->bit_size != 16 &&
           intr->src[1].ssa->bit_size != 32) ||
          nir_intrinsic_explicit_coord(intr) ||
          (nir_intrinsic_format(intr) != PIPE_FORMAT_R32_UINT &&
              nir_intrinsic_format(intr) != PIPE_FORMAT_R32G32_UINT &&
              nir_intrinsic_format(intr) != PIPE_FORMAT_R32G32B32_UINT &&
              nir_intrinsic_format(intr) != PIPE_FORMAT_R32G32B32A32_UINT) ||
          (nir_intrinsic_base(intr) & 3) ||
          intr->src[0].ssa->bit_size != 32 ||
          intr->num_components < 1 || intr->num_components > 4)
         return false;
      uint32_t sample_mask = apple9_lower_dag_scalar(lower,
         nir_get_scalar(intr->src[1].ssa, 0));
      if (sample_mask == AGX_APPLE9_VREG_INVALID)
         return false;
      uint32_t colors[4];
      for (unsigned word = 0; word < intr->num_components; ++word) {
         colors[word] = apple9_lower_dag_scalar(
            lower, nir_get_scalar(intr->src[0].ssa, word));
         if (colors[word] == AGX_APPLE9_VREG_INVALID)
            return false;
      }
      if (!apple9_acquire_tile_lock(lower))
         return false;
      assert(lower->tile_access && lower->tile_write &&
             lower->tile_lock_held == APPLE9_TILE_LOCK_EXCLUSIVE);
      for (unsigned word = 0; word < intr->num_components; ++word) {
         uint32_t store_sources[] = {colors[word], sample_mask};
         if (!agx_apple9_vir_emit_side_effect(
                &lower->program, AGX_APPLE9_VIR_TILE_STORE, store_sources, 2,
                nir_intrinsic_base(intr) / 4 + word))
            return false;
      }
      return true;
   }
   if (!nir_src_is_const(intr->src[1]) || intr->src[0].ssa->bit_size != 32)
      return false;
   bool uvs = intr->intrinsic == nir_intrinsic_store_uvs_agx;
   const unsigned location = uvs ? VARYING_SLOT_MAX
      : nir_intrinsic_io_semantics(intr).location + nir_src_as_uint(intr->src[1]);
   nir_alu_type type = uvs ? nir_type_float32 : nir_intrinsic_src_type(intr);
   if (type != nir_type_float32 && type != nir_type_int32 &&
       type != nir_type_uint32)
      return false;

   unsigned count = 0;
   unsigned slots[4];
   unsigned comps[4];
   nir_scalar scalars[4];
   for (unsigned c = 0; c < intr->num_components; ++c) {
      if (!uvs && !(nir_intrinsic_write_mask(intr) & BITFIELD_BIT(c)))
         continue;
      unsigned component = (uvs ? 0 : nir_intrinsic_component(intr)) + c;
      if (component >= 4)
         return false;
      unsigned slot = component;
      if (uvs) {
         slot = nir_src_as_uint(intr->src[1]) + c;
      } else if (location == VARYING_SLOT_PSIZ) {
         if (component != 0)
            return false;
         slot = 4 + lower->varyings->count;
      } else if (location != VARYING_SLOT_POS) {
         int index = agx_apple9_varying_index(lower->varyings, location, component);
         if (index < 0)
            return false;
         slot = 4 + index;
      }
      slots[count] = slot;
      comps[count] = component;
      scalars[count] = nir_get_scalar(intr->src[0].ssa, c);
      count++;
   }
   if (!count)
      return true;

   if (lower->share_exports &&
       lower->cache.export_memo_block != lower->active_nir_block) {
      lower->cache.export_memo_block = lower->active_nir_block;
      lower->cache.export_memo_count = 0;
   }

   nir_scalar chased[4];
   uint32_t memo_pub[4];
   for (unsigned k = 0; k < count; ++k) {
      chased[k] = apple9_chase_trivial(scalars[k]);
      memo_pub[k] = AGX_APPLE9_VREG_INVALID;
      for (unsigned m = 0;
           lower->share_exports && m < lower->cache.export_memo_count; ++m) {
         if (lower->cache.export_memo[m].scalar.def == chased[k].def &&
             lower->cache.export_memo[m].scalar.comp == chased[k].comp) {
            memo_pub[k] = lower->cache.export_memo[m].publication;
            break;
         }
      }
   }

   /* Keep pending export publications isolated from GPR-writing ALU so their
    * borrowed source registers are never clobbered before VARY_STORE retires.
    * Flush before lowering any source not already in a GPR or memoized. */
   if (lower->pending_vary_store_count > 0) {
      bool all_ready = true;
      for (unsigned k = 0; all_ready && k < count; ++k) {
         if (memo_pub[k] == AGX_APPLE9_VREG_INVALID &&
             !apple9_dag_scalar_cached(lower, scalars[k]))
            all_ready = false;
      }
      if (!all_ready && !apple9_flush_vary_stores(lower))
         return false;
   }

   uint32_t values[4];
   for (unsigned k = 0; k < count; ++k) {
      if (memo_pub[k] != AGX_APPLE9_VREG_INVALID) {
         values[k] = AGX_APPLE9_VREG_INVALID;
         continue;
      }
      values[k] = apple9_lower_dag_scalar(lower, scalars[k]);
      if (values[k] == AGX_APPLE9_VREG_INVALID)
         return false;
   }

   for (unsigned k = 0; k < count; ++k) {
      /* Flush a full 7-deep batch BEFORE publishing the next varying so the
       * new batch starts with slot 1 free (allowing 4B MOV4 packing and a
       * single wait per 7 VARY_STOREs). */
      if (lower->pending_vary_store_count == ARRAY_SIZE(lower->pending_vary_stores) &&
          !apple9_flush_vary_stores(lower))
         return false;

      /* Export publications stay live until completion, so a value stored to
       * several UVS slots (a clip distance's varying and rasterizer copies)
       * publishes once. UVS transport is untyped: IOR(v, v) packs to 4B MOV4
       * on slot 1. */
      uint32_t exported = memo_pub[k];
      for (unsigned m = 0; lower->share_exports &&
                           exported == AGX_APPLE9_VREG_INVALID &&
                           m < lower->cache.export_memo_count; ++m) {
         if (lower->cache.export_memo[m].value == values[k])
            exported = lower->cache.export_memo[m].publication;
      }
      if (exported == AGX_APPLE9_VREG_INVALID) {
         uint32_t sources[] = {values[k], values[k]};
         exported = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, sources, 2, 0);
         if (exported != AGX_APPLE9_VREG_INVALID)
            agx_apple9_block_last_instr(lower->program.current_block)->dst.is_pub = true;
         if (lower->share_exports && exported != AGX_APPLE9_VREG_INVALID &&
             lower->cache.export_memo_count < AGX_APPLE9_PUBLICATION_COUNT) {
            lower->cache.export_memo[lower->cache.export_memo_count++] =
               (struct agx_apple9_export_memo){chased[k], values[k], exported, true};
         }
      }
      if (exported == AGX_APPLE9_VREG_INVALID)
         return false;
      lower->pending_vary_stores[lower->pending_vary_store_count].publication = exported;
      lower->pending_vary_stores[lower->pending_vary_store_count].slot = slots[k];
      lower->pending_vary_store_count++;
      if (location == VARYING_SLOT_POS)
         lower->position_mask |= BITFIELD_BIT(comps[k]);
   }
   return true;
}

static bool
apple9_instr_preserves_vary_batch(const struct apple9_dag_lower *lower,
                                  nir_instr *instr)
{
   if (instr->type == nir_instr_type_phi)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
      if (op == nir_intrinsic_load_barycentric_pixel ||
          op == nir_intrinsic_load_preamble ||
          op == nir_intrinsic_load_native_pointer_apple9_agx)
         return true;
      if ((op == nir_intrinsic_store_output ||
           op == nir_intrinsic_store_uvs_agx) &&
          lower->nir->info.stage != MESA_SHADER_FRAGMENT)
         return true;
      return false;
   }
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (!nir_op_is_vec_or_mov(alu->op) || alu->def.bit_size == 1)
         return false;
      const nir_component_mask_t read = nir_def_components_read(&alu->def);
      for (unsigned c = 0; c < alu->def.num_components; ++c) {
         if ((read & BITFIELD_BIT(c)) &&
             !apple9_dag_scalar_cached(lower, nir_get_scalar(&alu->def, c)))
            return false;
      }
      return true;
   }
   return false;
}

/* Emit one NIR block in its original instruction order. Pure SSA expressions
 * are still recursively selected, but dominance guarantees that recursion
 * cannot pull a definition across an earlier side effect. Device loads are
 * issued where their NIR instruction occurs and stores are appended exactly
 * where their intrinsic occurs. */
static bool
apple9_emit_device_fence(struct apple9_dag_lower *lower, bool acquire)
{
   enum agx_apple9_fence_mode mode =
      lower->program.arch == AGX_ARCH_APPLE10
         ? AGX_APPLE9_FENCE_DEVICE_G17G
         : (acquire ? AGX_APPLE9_FENCE_DEVICE_ACQUIRE
                    : AGX_APPLE9_FENCE_DEVICE);
   return agx_apple9_vir_emit_side_effect(&lower->program,
      AGX_APPLE9_VIR_DEVICE_FENCE, NULL, 0, mode);
}

static bool
apple9_emit_texture_fence(struct apple9_dag_lower *lower)
{
   if (lower->program.arch != AGX_ARCH_APPLE10)
      return apple9_emit_device_fence(lower, true);
   return agx_apple9_vir_emit_side_effect(&lower->program,
      AGX_APPLE9_VIR_DEVICE_FENCE, NULL, 0, AGX_APPLE9_FENCE_TEXTURE);
}

/* A vector read only as MMA16 A or B operands. Collect it into a register
 * tuple where it is defined so a loop-invariant operand is not re-collected
 * in every iteration. */
static bool
apple9_mma16_operand_vec(const nir_alu_instr *alu)
{
   if (!nir_op_is_vec(alu->op) || alu->def.bit_size != 32 ||
       (alu->def.num_components != 2 && alu->def.num_components != 4) ||
       list_is_empty(&alu->def.uses))
      return false;
   nir_foreach_use_including_if(use, &alu->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_intrinsic ||
          nir_instr_as_intrinsic(user)->intrinsic != nir_intrinsic_mma16_agx)
         return false;
      nir_intrinsic_instr *mma = nir_instr_as_intrinsic(user);
      if (use != &mma->src[0] && use != &mma->src[1])
         return false;
   }
   return true;
}

static bool
apple9_emit_mma16_operand(struct apple9_dag_lower *lower, nir_alu_instr *alu)
{
   uint32_t words[4];
   const unsigned n = alu->def.num_components;
   for (unsigned c = 0; c < n; ++c) {
      words[c] = apple9_lower_dag_scalar(lower, nir_get_scalar(&alu->def, c));
      if (words[c] == AGX_APPLE9_VREG_INVALID)
         return false;
   }
   const uint32_t tuple = agx_apple9_vir_emit_collect(&lower->program, words, n);
   if (tuple == AGX_APPLE9_VREG_INVALID) {
      lower->reason = "could not collect an MMA16 operand";
      return false;
   }
   for (unsigned c = 0; c < n; ++c)
      lower->ssa_to_vreg[alu->def.index * APPLE9_SSA_COMPONENTS + c] = tuple + c;
   return true;
}

static uint32_t
apple9_mma16_source(struct apple9_dag_lower *lower, nir_def *def, unsigned c)
{
   const unsigned key = def->index * APPLE9_SSA_COMPONENTS + c;
   if (key < lower->ssa_map_count &&
       lower->ssa_to_vreg[key] != AGX_APPLE9_VREG_INVALID)
      return lower->ssa_to_vreg[key];
   return apple9_lower_dag_scalar(lower, nir_get_scalar(def, c));
}

static bool
apple9_emit_mma16(struct apple9_dag_lower *lower, nir_intrinsic_instr *intr)
{
   const unsigned flags = nir_intrinsic_flags(intr);
   const unsigned a_type = flags & 3u, b_type = (flags >> 2) & 3u;
   if (lower->program.arch != AGX_ARCH_APPLE10) {
      lower->reason = "MMA16 requires Apple10 (G17G) neural accelerator";
      return false;
   }
   if (!agx_apple10_mma16_types_valid((uint8_t)a_type, (uint8_t)b_type)) {
      lower->reason = "MMA16 has invalid operand types";
      return false;
   }
   const unsigned words = agx_apple10_mma16_type_gprs((enum agx_apple10_mma16_type)a_type);
   if (intr->src[0].ssa->num_components != words ||
       intr->src[1].ssa->num_components != words ||
       intr->src[2].ssa->num_components != 8 ||
       intr->src[0].ssa->bit_size != 32 || intr->src[1].ssa->bit_size != 32 ||
       intr->src[2].ssa->bit_size != 32 || intr->def.num_components != 8) {
      lower->reason = "MMA16 has invalid operands";
      return false;
   }

   uint32_t a[4], b[4], c[8];
   for (unsigned i = 0; i < words; ++i) {
      a[i] = apple9_mma16_source(lower, intr->src[0].ssa, i);
      b[i] = apple9_mma16_source(lower, intr->src[1].ssa, i);
      if (a[i] == AGX_APPLE9_VREG_INVALID || b[i] == AGX_APPLE9_VREG_INVALID)
         return false;
   }
   bool zero = true;
   for (unsigned i = 0; i < 8; ++i) {
      uint32_t cv = 0;
      zero &= apple9_const_u32(nir_get_scalar(intr->src[2].ssa, i), &cv) &&
              cv == 0;
   }
   for (unsigned i = 0; !zero && i < 8; ++i) {
      c[i] = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[2].ssa, i));
      if (c[i] == AGX_APPLE9_VREG_INVALID)
         return false;
   }

   const uint32_t d = agx_apple9_vir_emit_mma16(
      &lower->program, a, b, zero ? NULL : c,
      (enum agx_apple10_mma16_type)a_type, (enum agx_apple10_mma16_type)b_type);
   if (d == AGX_APPLE9_VREG_INVALID) {
      lower->reason = "could not emit an Apple10 MMA16";
      return false;
   }
   for (unsigned i = 0; i < 8; ++i)
      lower->ssa_to_vreg[intr->def.index * APPLE9_SSA_COMPONENTS + i] = d + i;
   lower->uses_neural = true;
   return true;
}

bool
apple9_emit_block(struct apple9_dag_lower *lower, struct util_dynarray *stores,
                  nir_block *block)
{
   lower->active_nir_block = block;
   lower->active_load_instruction_count =
      apple9_load_instruction_count_in_block(lower, block);
   lower->active_emitted_load_count = 0;

   nir_foreach_instr(instr, block) {
      if (lower->pending_vary_store_count > 0 &&
          !apple9_instr_preserves_vary_batch(lower, instr)) {
         if (!apple9_flush_vary_stores(lower))
            return false;
      }

      if (instr->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         for (unsigned c = 0; c < phi->def.num_components; ++c) {
            const unsigned key = phi->def.index * APPLE9_SSA_COMPONENTS + c;
            if (key >= lower->ssa_map_count ||
                lower->ssa_to_vreg[key] == AGX_APPLE9_VREG_INVALID) {
               lower->reason =
                  "Apple9 merge phi was not prepared before its block";
               return false;
            }
         }
         continue;
      }

      if (instr->type == nir_instr_type_jump) {
         if (!apple9_emit_jump(lower, block, nir_instr_as_jump(instr)))
            return false;
         continue;
      }

      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         /* Preserve distinct volatile accesses through native optimization
          * and scheduling. The device fence orders each access against
          * earlier memory operations.
          */
         if (nir_intrinsic_has_access(intr) &&
             (nir_intrinsic_access(intr) & ACCESS_VOLATILE) &&
             !apple9_emit_device_fence(lower, true))
            return false;
         if (intr->intrinsic == nir_intrinsic_mma16_agx) {
            if (!apple9_emit_mma16(lower, intr))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_rt_get_sr_agx) {
            if (lower->program.arch != AGX_ARCH_APPLE10)
               return false;
            uint32_t v = a9_get_sr_async(&lower->program,
                                         (uint8_t)nir_intrinsic_base(intr),
                                         0x10);
            if (v == AGX_APPLE9_VREG_INVALID)
               return false;
            lower->ssa_to_vreg[intr->def.index * APPLE9_SSA_COMPONENTS] = v;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_rt_load_uniform_agx) {
            if (lower->program.arch != AGX_ARCH_APPLE10)
               return false;
            uint32_t v = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR_UNIFORM,
                                         NULL, 0, nir_intrinsic_base(intr));
            if (v == AGX_APPLE9_VREG_INVALID)
               return false;
            lower->ssa_to_vreg[intr->def.index * APPLE9_SSA_COMPONENTS] = v;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_rt_write_agx) {
            if (lower->program.arch != AGX_ARCH_APPLE10)
               return false;
            const unsigned count = intr->src[0].ssa->num_components;
            if (count < 1 || count > 4)
               return false;
            uint32_t data[4];
            for (unsigned c = 0; c < count; ++c) {
               data[c] = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[0].ssa, c));
               if (data[c] == AGX_APPLE9_VREG_INVALID)
                  return false;
            }
            uint32_t xv = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[1].ssa, 0));
            uint32_t sv = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[2].ssa, 0));
            if (xv == AGX_APPLE9_VREG_INVALID || sv == AGX_APPLE9_VREG_INVALID)
               return false;
            const uint32_t ds = nir_intrinsic_desc_set(intr);
            const uint32_t fl = nir_intrinsic_flags(intr);
            const uint8_t off = (uint8_t)nir_intrinsic_base(intr);
            const uint8_t sp = (uint8_t)(ds & 0xffu);
            const uint8_t gb = (uint8_t)((ds >> 8) & 0xffu);
            const uint8_t s_unif = (uint8_t)((ds >> 16) & 0xffu);
            const uint8_t b4_flags = (uint8_t)((ds >> 24) & 0xffu);
            const uint8_t b5_flags = (uint8_t)(fl & 0xffu);
            const uint8_t rt_flags = (uint8_t)((fl >> 8) & 0xffu);
            if (!agx_apple9_vir_emit_rt_write(&lower->program, data, count,
                                              xv, sv, gb, sp, off, s_unif,
                                              b4_flags, b5_flags, rt_flags))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_rt_read_agx) {
            if (lower->program.arch != AGX_ARCH_APPLE10)
               return false;
            const unsigned count = intr->def.num_components;
            if (count < 1 || count > 4)
               return false;
            uint32_t xv = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[0].ssa, 0));
            uint32_t sv = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[1].ssa, 0));
            if (xv == AGX_APPLE9_VREG_INVALID || sv == AGX_APPLE9_VREG_INVALID)
               return false;
            const uint32_t ds = nir_intrinsic_desc_set(intr);
            const uint32_t fl = nir_intrinsic_flags(intr);
            const uint8_t off = (uint8_t)nir_intrinsic_base(intr);
            const uint8_t sp = (uint8_t)(ds & 0xffu);
            const uint8_t gb = (uint8_t)((ds >> 8) & 0xffu);
            const uint8_t s_unif = (uint8_t)((ds >> 16) & 0xffu);
            const uint8_t b4_flags = (uint8_t)((ds >> 24) & 0xffu);
            const uint8_t b5_flags = (uint8_t)(fl & 0xffu);
            const uint8_t rt_flags = (uint8_t)((fl >> 8) & 0xffu);
            const uint16_t ext_le = (uint16_t)((fl >> 16) & 0xffffu);
            uint32_t d = agx_apple9_vir_emit_rt_read(&lower->program, count,
                                                     xv, sv, gb, sp, off, s_unif,
                                                     b4_flags, b5_flags, rt_flags,
                                                     ext_le);
            if (d == AGX_APPLE9_VREG_INVALID)
               return false;
            for (unsigned c = 0; c < count; ++c)
               lower->ssa_to_vreg[intr->def.index * APPLE9_SSA_COMPONENTS + c] = d + c;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_rt_pub_agx) {
            if (lower->program.arch != AGX_ARCH_APPLE10)
               return false;
            uint32_t v = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[0].ssa, 0));
            if (v == AGX_APPLE9_VREG_INVALID)
               return false;
            if (!agx_apple9_vir_emit_rt_pub(&lower->program, v,
                                            (uint8_t)nir_intrinsic_base(intr),
                                            (uint8_t)(nir_intrinsic_flags(intr) & 3u)))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_rt_sync_agx) {
            if (lower->program.arch != AGX_ARCH_APPLE10)
               return false;
            if (!agx_apple9_vir_emit_rt_sync(&lower->program,
                                             (uint8_t)nir_intrinsic_base(intr)))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_rt_vote_ae_agx) {
            if (lower->program.arch != AGX_ARCH_APPLE10)
               return false;
            uint32_t lo = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[0].ssa, 0));
            uint32_t hi = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[0].ssa, 1));
            if (lo == AGX_APPLE9_VREG_INVALID || hi == AGX_APPLE9_VREG_INVALID)
               return false;
            const uint32_t fl = nir_intrinsic_flags(intr);
            if (!agx_apple9_vir_emit_rt_vote_ae(&lower->program, lo, hi,
                                                (uint8_t)nir_intrinsic_base(intr),
                                                (uint8_t)(fl & 0xffu)))
               return false;
            lower->uses_rt = true;
            if (fl & 0x100u)
               lower->rt_instanced = true;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_rt_step_read_agx) {
            if (lower->program.arch != AGX_ARCH_APPLE10)
               return false;
            uint32_t sv = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[0].ssa, 0));
            if (sv == AGX_APPLE9_VREG_INVALID)
               return false;
            uint32_t d = agx_apple9_vir_emit_rt_step_read(&lower->program, sv);
            if (d == AGX_APPLE9_VREG_INVALID)
               return false;
            lower->ssa_to_vreg[intr->def.index * APPLE9_SSA_COMPONENTS] = d;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_rt_vote_af_agx) {
            if (lower->program.arch != AGX_ARCH_APPLE10)
               return false;
            if (!agx_apple9_vir_emit_rt_vote_af(&lower->program))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_load_barycentric_pixel)
            continue; /* Interpolation mode is consumed by the input operation. */
         /* Acquire the pixel lock at begin_invocation_interlock (or earlier
          * if a prior tile access already opened it). Its end orders the
          * section's memory accesses before the release at exit. */
         if (intr->intrinsic == nir_intrinsic_begin_invocation_interlock) {
            if (!apple9_acquire_tile_lock(lower))
               return false;
            assert(lower->tile_lock_held == APPLE9_TILE_LOCK_EXCLUSIVE);
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_end_invocation_interlock) {
            if (!agx_apple9_vir_emit_side_effect(&lower->program,
                   AGX_APPLE9_VIR_DEVICE_FENCE,
                   NULL, 0, 1))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_barrier) {
            unsigned exec_scope = nir_intrinsic_execution_scope(intr);
            unsigned mem_scope = nir_intrinsic_memory_scope(intr);
            unsigned modes = nir_intrinsic_memory_modes(intr);
            if (exec_scope > SCOPE_WORKGROUP ||
                (modes & ~(nir_var_mem_shared | nir_var_mem_global |
                           nir_var_mem_ssbo | nir_var_image))) {
               lower->reason = "Apple9 barrier scope or memory class is unsupported";
               return false;
            }
            const bool acquire =
               (nir_intrinsic_memory_semantics(intr) & NIR_MEMORY_ACQUIRE) != 0;
            const bool dev_mem =
               mem_scope != SCOPE_NONE &&
               (modes & (nir_var_mem_global | nir_var_mem_ssbo)) != 0;
            const bool img_mem =
               mem_scope != SCOPE_NONE && (modes & nir_var_image) != 0;
            const bool shared_mem =
               mem_scope != SCOPE_NONE && (modes & nir_var_mem_shared) != 0;
            const bool need_dev_wide =
               mem_scope > SCOPE_WORKGROUP && (dev_mem || img_mem);

            const bool apple10 = lower->program.arch == AGX_ARCH_APPLE10;
            if (exec_scope == SCOPE_WORKGROUP) {
               bool emitted_exec = false;
               if (need_dev_wide) {
                  if (!apple9_emit_device_fence(lower, acquire))
                     return false;
                  if (apple10 && img_mem && !apple9_emit_texture_fence(lower))
                     return false;
               } else if (mem_scope == SCOPE_WORKGROUP && dev_mem) {
                  if (apple10) {
                     if (!apple9_emit_device_fence(lower, acquire))
                        return false;
                  } else {
                     /* Core-local workgroup device-memory + execution barrier (0x0885). */
                     if (!agx_apple9_vir_emit_side_effect(&lower->program,
                            AGX_APPLE9_VIR_WORKGROUP_BARRIER, NULL, 0,
                            AGX_APPLE9_WORKGROUP_BARRIER_DEVICE))
                        return false;
                     emitted_exec = true;
                  }
               }
               if (apple10 && img_mem && !need_dev_wide &&
                   mem_scope >= SCOPE_SUBGROUP) {
                  if (!apple9_emit_texture_fence(lower))
                     return false;
               } else if (!apple10 && mem_scope == SCOPE_WORKGROUP && img_mem) {
                  /* Workgroup-scope texture barrier (0x0e51 + 0x0ed1) includes
                   * execution rendezvous. */
                  if (!agx_apple9_vir_emit_side_effect(&lower->program,
                         AGX_APPLE9_VIR_DEVICE_FENCE, NULL, 0,
                         AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP) ||
                      !agx_apple9_vir_emit_side_effect(&lower->program,
                         AGX_APPLE9_VIR_DEVICE_FENCE, NULL, 0,
                         AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP))
                     return false;
                  emitted_exec = true;
               }
               if (shared_mem && mem_scope >= SCOPE_WORKGROUP) {
                  if (!agx_apple9_vir_emit_side_effect(&lower->program,
                         AGX_APPLE9_VIR_WORKGROUP_BARRIER, NULL, 0,
                         AGX_APPLE9_WORKGROUP_BARRIER_SHARED))
                     return false;
                  emitted_exec = true;
               }
               if (!emitted_exec) {
                  /* Execution-only workgroup barrier (0x0941, omits TG-mem 0x20). */
                  if (!agx_apple9_vir_emit_side_effect(&lower->program,
                         AGX_APPLE9_VIR_WORKGROUP_BARRIER, NULL, 0,
                         AGX_APPLE9_WORKGROUP_BARRIER_NONE))
                     return false;
               }
            } else {
               if (need_dev_wide) {
                  if (!apple9_emit_device_fence(lower, acquire))
                     return false;
                  if (apple10 && img_mem && !apple9_emit_texture_fence(lower))
                     return false;
               } else if (apple10 && img_mem && mem_scope >= SCOPE_SUBGROUP) {
                  if (!apple9_emit_texture_fence(lower))
                     return false;
               } else if (mem_scope == SCOPE_WORKGROUP && img_mem) {
                  /* Workgroup texture fence without rendezvous (0x0e50 + 0x0ed0). */
                  if (!agx_apple9_vir_emit_side_effect(&lower->program,
                         AGX_APPLE9_VIR_DEVICE_FENCE, NULL, 0,
                         AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP_MEM) ||
                      !agx_apple9_vir_emit_side_effect(&lower->program,
                         AGX_APPLE9_VIR_DEVICE_FENCE, NULL, 0,
                         AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP_MEM))
                     return false;
               } else if (mem_scope != SCOPE_NONE &&
                          (dev_mem || img_mem || shared_mem)) {
                  /* Subgroup/invocation/workgroup-memory-only barriers need 0
                   * HW fence instructions on Apple9 (same core coherent L1 +
                   * lockstep SIMD); keep a zero-byte compiler ordering barrier. */
                  if (!agx_apple9_vir_emit_side_effect(&lower->program,
                         AGX_APPLE9_VIR_DEVICE_FENCE, NULL, 0,
                         AGX_APPLE9_FENCE_COMPILER_BARRIER))
                     return false;
               }
            }
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_store_scratch) {
            const unsigned bits = intr->src[0].ssa->bit_size;
            if ((bits != 8 && bits != 16 && bits != 32) ||
                apple9_shared_align(intr, 1, 0) < bits / 8)
               return false;
            uint32_t base = apple9_lower_dag_scalar(lower,
               nir_get_scalar(intr->src[1].ssa, 0));
            if (base == AGX_APPLE9_VREG_INVALID)
               return false;
            const unsigned wmask = nir_intrinsic_write_mask(intr);
            for (unsigned c = 0; c < intr->num_components;) {
               if (!(wmask & BITFIELD_BIT(c))) {
                  ++c;
                  continue;
               }
               unsigned offset_B = (bits / 8) * c;
               unsigned align = apple9_shared_align(intr, 1, offset_B);
               unsigned w = 1;
               unsigned shift = util_logbase2(bits / 8);
               unsigned word_offset = 0;
               uint32_t idx;
               if (bits == 32 && c + 4 <= intr->num_components &&
                   align >= 16 && (wmask & (0xfu << c)) == (0xfu << c)) {
                  w = 4;
                  /* Private uint4 uses shift=0 with a byte-scaled index. */
                  idx = apple9_shared_index(lower, base, offset_B, 0);
               } else if (bits == 32 && c + 3 <= intr->num_components &&
                          align >= 4 && (wmask & (0x7u << c)) == (0x7u << c)) {
                  w = 3;
                  /* Private uint3 (fmt 0x1d) uses shift=0 with a byte-scaled index. */
                  idx = apple9_shared_index(lower, base, offset_B, 0);
               } else if (bits == 32 && c + 2 <= intr->num_components &&
                          align >= 8 && (wmask & (0x3u << c)) == (0x3u << c)) {
                  w = 2;
                  idx = apple9_shared_index(lower, base, offset_B, 3);
               } else if (bits == 32) {
                  idx = apple9_shared_index(lower, base, 0, 2);
                  word_offset = c;
               } else {
                  idx = apple9_shared_index(lower, base, offset_B, shift);
               }
               if (idx == AGX_APPLE9_VREG_INVALID)
                  return false;
               uint32_t data[4];
               for (unsigned k = 0; k < w; ++k) {
                  data[k] = apple9_lower_dag_scalar(
                     lower, nir_get_scalar(intr->src[0].ssa, c + k));
                  if (data[k] == AGX_APPLE9_VREG_INVALID)
                     return false;
               }
               if (!a9_emit_local_store(&lower->program, true, data, w, bits,
                                        idx, word_offset))
                  return false;
               c += w;
            }
            lower->program.private_size = lower->nir->scratch_size;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_mesh_control_apple9_agx ||
             intr->intrinsic == nir_intrinsic_mesh_submit_channel_apple9_agx ||
             intr->intrinsic == nir_intrinsic_mesh_submit_scalar_apple9_agx) {
            if (lower->nir->info.stage != MESA_SHADER_MESH)
               return false;
            bool control = intr->intrinsic == nir_intrinsic_mesh_control_apple9_agx;
            bool channel = intr->intrinsic ==
                              nir_intrinsic_mesh_submit_channel_apple9_agx;
            uint32_t sources[2];
            for (unsigned s = 0; s < 2; ++s) {
               if (nir_src_bit_size(intr->src[s]) != (control ? 16 : 32))
                  return false;
               sources[s] = apple9_lower_dag_scalar(
                  lower, nir_get_scalar(intr->src[s].ssa, 0));
               if (sources[s] == AGX_APPLE9_VREG_INVALID)
                  return false;
            }
            if (control) {
               /* U0 consumes a 16-bit primitive count in src[0], but NIR
                * algebraic rules (such as during preamble preparation) may
                * strip an explicit (x & 0xffff) feeding u2u16(x), leaving
                * stale upper bits in the 32-bit GPR because u2u16 lowers as a
                * no-op. Mask src[0] to 16 bits unless it is already masked. */
               nir_scalar prim_s = apple9_chase_trivial(
                  nir_get_scalar(intr->src[0].ssa, 0));
               bool masked16 = nir_scalar_is_const(prim_s);
               if (!masked16 &&
                   nir_def_instr_type(prim_s.def) == nir_instr_type_alu &&
                   nir_scalar_alu_op(prim_s) == nir_op_u2u16) {
                  nir_scalar inner = apple9_chase_trivial(
                     nir_scalar_chase_alu_src(prim_s, 0));
                  if (nir_def_instr_type(inner.def) == nir_instr_type_alu &&
                      nir_scalar_alu_op(inner) == nir_op_iand) {
                     for (unsigned k = 0; k < 2; ++k) {
                        uint32_t mask;
                        if (apple9_const_u32(nir_scalar_chase_alu_src(inner, k),
                                             &mask) &&
                            mask <= 0xffff)
                           masked16 = true;
                     }
                  }
               }
               if (!masked16) {
                  sources[0] = apple9_dag_extract(lower, sources[0], 0, 16);
                  if (sources[0] == AGX_APPLE9_VREG_INVALID)
                     return false;
               }
               if (nir_intrinsic_base(intr) > 1 ||
                   !a9_mesh_control(&lower->program, sources[0], sources[1],
                                    nir_intrinsic_base(intr)))
                  return false;
            } else if (!a9_mesh_submit(&lower->program, sources, channel,
                                       channel)) {
               return false;
            }
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_set_vertex_and_primitive_count) {
            /* Stage-body compilation preserves logical counts in NIR for
             * the future completion lowering. Only the separately lowered
             * primitive-count memory publication is encoded here. */
            if (lower->nir->info.stage != MESA_SHADER_MESH)
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_begin_object_call_apple9_agx) {
            if (lower->object_region ||
                !agx_apple9_vir_emit_side_effect(&lower->program,
                   AGX_APPLE9_VIR_OBJECT_CALL,
                   NULL, 0, 0))
               return false;
            if (!apple9_closed_context_boundary(lower, true))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_end_object_call_apple9_agx) {
            if (!lower->object_region ||
                !agx_apple9_vir_emit_side_effect(&lower->program,
                   AGX_APPLE9_VIR_OBJECT_RETURN,
                   NULL, 0, 0) ||
                !agx_apple9_vir_emit_side_effect(&lower->program,
                   AGX_APPLE9_VIR_OBJECT_RESUME,
                   NULL, 0, 0))
               return false;
            if (!apple9_closed_context_boundary(lower, false))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_fence_mesh_grid_apple9_agx) {
            if (lower->nir->info.stage != MESA_SHADER_TASK ||
                !agx_apple9_vir_emit_side_effect(
                   &lower->program, AGX_APPLE9_VIR_DEVICE_FENCE, NULL, 0,
                   AGX_APPLE9_FENCE_OBJECT_GRID))
               return false;
            continue;
         }
         if (intr->intrinsic ==
             nir_intrinsic_export_mesh_grid_word_apple9_agx) {
            if (lower->nir->info.stage != MESA_SHADER_TASK)
               return false;
            uint32_t value = apple9_lower_dag_scalar(
               lower, nir_get_scalar(intr->src[0].ssa, 0));
            uint32_t sources[] = {value, value};
            uint32_t publication =
               apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, sources, 2, 0);
            if (publication != AGX_APPLE9_VREG_INVALID)
               agx_apple9_block_last_instr(lower->program.current_block)->dst.is_pub = true;
            if (publication == AGX_APPLE9_VREG_INVALID ||
                !agx_apple9_vir_emit_side_effect(
                   &lower->program, AGX_APPLE9_VIR_OBJECT_GRID_EXPORT, &publication, 1, 0))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_end_task_apple9_agx) {
            if (lower->nir->info.stage != MESA_SHADER_TASK)
               return false;
            /* This API compiles a body only. Its required collective
             * completion is reported in agx_apple9_mesh_body_info, never
             * substituted with an executable native STOP epilogue. */
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_store_local_apple9_agx) {
            unsigned bits = nir_intrinsic_bit_size(intr);
            if ((bits != 8 && bits != 16 && bits != 32) ||
                nir_src_bit_size(intr->src[0]) < 8 ||
                nir_src_bit_size(intr->src[0]) > 32 ||
                nir_intrinsic_base(intr) >= 64)
               return false;
            unsigned offset_B = 0;
            if (intr->src[1].ssa->bit_size != 32)
               return false;
            enum agx_apple9_local_index_kind index_kind =
               AGX_APPLE9_LOCAL_INDEX_NONE;
            uint32_t address = AGX_APPLE9_VREG_INVALID;
            if (nir_src_is_const(intr->src[1]) &&
                nir_src_as_uint(intr->src[1]) < 8192) {
               offset_B = nir_src_as_uint(intr->src[1]);
            } else {
               index_kind = AGX_APPLE9_LOCAL_INDEX_GPR;
               address = apple9_lower_dag_scalar(
                  lower, nir_get_scalar(intr->src[1].ssa, 0));
               address = apple9_dag_shift_imm(lower, nir_op_ushr, address,
                                              util_logbase2(bits / 8));
            }
            uint32_t sources[] = {
               apple9_lower_dag_scalar(lower,
                                       nir_get_scalar(intr->src[0].ssa, 0)),
               address,
            };
            unsigned source_bits = nir_src_bit_size(intr->src[0]);
            if (source_bits < bits && !nir_src_is_const(intr->src[0])) {
               uint32_t extend[] = {sources[0], apple9_dag_imm(lower, BITFIELD_MASK(source_bits))};
               sources[0] = apple9_dag_emit(lower, AGX_APPLE9_VIR_IAND, extend, ARRAY_SIZE(extend), 0);
            }
            if (!agx_apple9_vir_emit_side_effect(
                   &lower->program, AGX_APPLE9_VIR_LOCAL_STORE,
                   sources, index_kind == AGX_APPLE9_LOCAL_INDEX_GPR ? 2 : 1,
                   nir_intrinsic_base(intr)))
               return false;
            struct agx_apple9_vir_instr *store_ins =
               agx_apple9_block_last_instr(lower->program.current_block);
            store_ins->u.mem.bits = bits;
            store_ins->u.mem.offset = offset_B;
            store_ins->u.mem.local_index_kind = index_kind;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_store_shared) {
            const unsigned bits = intr->src[0].ssa->bit_size;
            if ((bits != 8 && bits != 16 && bits != 32) ||
                apple9_shared_align(intr, 1, nir_intrinsic_base(intr)) < bits / 8 ||
                lower->shared_root == UINT_MAX)
               return false;
            const unsigned wmask = nir_intrinsic_write_mask(intr);
            for (unsigned c = 0; c < intr->num_components;) {
               if (!(wmask & BITFIELD_BIT(c))) {
                  ++c;
                  continue;
               }
               unsigned offset_B = nir_intrinsic_base(intr) + (bits / 8) * c;
               unsigned align = apple9_shared_align(intr, 1, offset_B);
               unsigned w = 1;
               unsigned shift = util_logbase2(bits / 8);
               if (bits == 32) {
                  if (c + 4 <= intr->num_components && align >= 16 &&
                      (wmask & (0xfu << c)) == (0xfu << c)) {
                     w = 4;
                     shift = 4;
                  } else if (c + 3 <= intr->num_components && align >= 16 &&
                             (wmask & (0x7u << c)) == (0x7u << c)) {
                     w = 3;
                     shift = 4;
                  } else if (c + 2 <= intr->num_components && align >= 8 &&
                             (wmask & (0x3u << c)) == (0x3u << c)) {
                     w = 2;
                     shift = 3;
                  }
               } else if (bits == 16) {
                  if (c + 4 <= intr->num_components && align >= 8 &&
                      (wmask & (0xfu << c)) == (0xfu << c)) {
                     w = 4;
                     shift = 3;
                  } else if (c + 2 <= intr->num_components && align >= 4 &&
                             (wmask & (0x3u << c)) == (0x3u << c)) {
                     w = 2;
                     shift = 2;
                  }
               }
               uint32_t data[4];
               if (bits == 16 && (w == 2 || w == 4)) {
                  for (unsigned p = 0; p < w / 2; ++p) {
                     uint32_t lo = apple9_lower_dag_scalar(
                        lower, nir_get_scalar(intr->src[0].ssa, c + 2 * p));
                     uint32_t hi = apple9_lower_dag_scalar(
                        lower, nir_get_scalar(intr->src[0].ssa, c + 2 * p + 1));
                     if (lo == AGX_APPLE9_VREG_INVALID ||
                         hi == AGX_APPLE9_VREG_INVALID)
                        return false;
                     data[p] = apple9_pack_u16x2(lower, lo, hi);
                     if (data[p] == AGX_APPLE9_VREG_INVALID)
                        return false;
                  }
               } else {
                  for (unsigned k = 0; k < w; ++k) {
                     data[k] = apple9_lower_dag_scalar(
                        lower, nir_get_scalar(intr->src[0].ssa, c + k));
                     if (data[k] == AGX_APPLE9_VREG_INVALID)
                        return false;
                  }
               }
               int16_t imm_offset = 0;
               uint32_t idx =
                  apple9_shared_address(lower, intr, 1, offset_B, shift, &imm_offset);
               if (idx == AGX_APPLE9_VREG_INVALID ||
                   !a9_emit_local_store(&lower->program, false, data, w, bits,
                                        idx, lower->shared_root))
                  return false;
               agx_apple9_block_last_instr(lower->program.current_block)
                  ->u.mem.offset = imm_offset;
               c += w;
            }
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_shared_atomic ||
             intr->intrinsic == nir_intrinsic_shared_atomic_swap) {
            enum agx_apple9_atomic_op operation;
            bool swap = intr->intrinsic == nir_intrinsic_shared_atomic_swap;
            if (intr->def.bit_size != 32 || intr->def.num_components != 1 ||
                !apple9_atomic_op(nir_intrinsic_atomic_op(intr), &operation) ||
                (swap != (operation == AGX_APPLE9_ATOMIC_CMPXCHG)) ||
                operation == AGX_APPLE9_ATOMIC_FADD ||
                lower->shared_root == UINT_MAX)
               return false;
            uint32_t address = apple9_lower_dag_scalar(lower,
               nir_get_scalar(intr->src[0].ssa, 0));
            if (nir_intrinsic_base(intr)) {
               uint32_t add[] = {address,
                  apple9_dag_imm(lower, nir_intrinsic_base(intr))};
               address = apple9_dag_emit(lower, AGX_APPLE9_VIR_IADD, add, 2, 0);
            }
            address = apple9_dag_shift_imm(lower, nir_op_ushr, address, 2);
            unsigned components = swap ? 2 : 1;
            uint32_t sources[3];
            /* The native compare-exchange tuple is desired, compare. */
            sources[0] = apple9_lower_dag_scalar(lower,
               nir_get_scalar(intr->src[swap ? 2 : 1].ssa, 0));
            if (swap)
               sources[1] = apple9_lower_dag_scalar(lower,
                  nir_get_scalar(intr->src[1].ssa, 0));
            sources[components] = address;
            uint32_t result = apple9_dag_emit(lower,
               AGX_APPLE9_VIR_SHARED_ATOMIC,
               sources, components + 1, lower->shared_root);
            if (result == AGX_APPLE9_VREG_INVALID)
               return false;
            struct agx_apple9_vir_instr *atomic =
               agx_apple9_block_last_instr(lower->program.current_block);
            atomic->u.mem.atomic_op = operation;
            atomic->u.mem.components = components;
            atomic->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
            lower->ssa_to_vreg[intr->def.index * APPLE9_SSA_COMPONENTS] = result;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_store_zs_agx) {
            const unsigned zs = nir_intrinsic_base(intr);
            if (!zs || (zs & ~3u))
               return false;
            uint32_t mask = apple9_lower_dag_scalar(
               lower, nir_get_scalar(intr->src[0].ssa, 0));
            uint32_t control = apple9_pack_coverage(lower, mask, mask);
            /* The control word keeps coverage in its low half and carries a
             * 16-bit stencil reference in its high half. The second word is
             * depth. Mode 1 consumes stencil, 3 depth, and 7 both. */
            if (zs & 2) {
               uint32_t stencil = apple9_lower_dag_scalar(lower,
                  nir_get_scalar(intr->src[2].ssa, 0));
               uint32_t sources[] = {control,
                  apple9_dag_shift_imm(lower, nir_op_ishl, stencil, 16)};
               control = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, sources, 2, 0);
            }
            /* Hardware bounds exported depth to [0, 1]; drivers clamp to a
             * narrower depth-clamp range in NIR. NaN passes through. */
            uint32_t depth = control;
            if (zs & 1)
               depth = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[1].ssa, 0));
            unsigned mode = zs == 1 ? 3 : zs == 2 ? 1 : 7;
            bool split = zs == 2;
            uint32_t fields[] = {control, split ? control : depth};
            /* Stencil-only publication reads the control word split by lane
             * half; depth modes read lane-major control and depth words. */
            uint32_t value = a9_tuple(&lower->program,
                                      AGX_APPLE9_VIR_PUBLICATION_TUPLE, 2,
                                      fields, 2, split);
            if (value != AGX_APPLE9_VREG_INVALID)
               agx_apple9_block_last_instr(lower->program.current_block)->u.pub.layout =
                  AGX_APPLE9_PUB_LAYOUT_PAIR;
            uint32_t pair[] = {value, value + 1};
            if (value == AGX_APPLE9_VREG_INVALID ||
                !apple9_acquire_tile_preamble(lower) ||
                !agx_apple9_vir_emit_side_effect(&lower->program,
                   AGX_APPLE9_VIR_TILE_ACCESS, NULL, 0, 1) ||
                !agx_apple9_vir_emit_side_effect(&lower->program,
                   AGX_APPLE9_VIR_DEPTH_STORE, pair, 2, mode) ||
                !apple9_emit_zs_release(lower))
               return false;
            lower->writes_z |= zs & 1;
            lower->writes_s |= !!(zs & 2);
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_sample_mask_agx) {
            uint32_t affected = apple9_lower_dag_scalar(lower,
               nir_get_scalar(intr->src[0].ssa, 0));
            uint32_t live = apple9_lower_dag_scalar(lower,
               nir_get_scalar(intr->src[1].ssa, 0));
            bool tests = apple9_sample_mask_tests(intr);
            if (lower->nir->info.stage != MESA_SHADER_FRAGMENT ||
                affected == AGX_APPLE9_VREG_INVALID || live == AGX_APPLE9_VREG_INVALID ||
                !apple9_emit_coverage(lower, affected, live, tests))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_store_output ||
             intr->intrinsic == nir_intrinsic_store_uvs_agx ||
             intr->intrinsic == nir_intrinsic_store_local_pixel_agx) {
            if (!apple9_emit_graphics_output(lower, intr)) {
               if (!lower->reason)
                  lower->reason = "unsupported Apple9 graphics output";
               return false;
            }
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_fence_image_write_apple9_agx ||
             intr->intrinsic == nir_intrinsic_fence_tex_invalidate_apple9_agx) {
            unsigned mode =
               intr->intrinsic == nir_intrinsic_fence_image_write_apple9_agx
                  ? (lower->nir->info.stage == MESA_SHADER_FRAGMENT
                        ? AGX_APPLE9_FENCE_IMAGE_WRITE_FS
                        : AGX_APPLE9_FENCE_IMAGE_WRITE)
                  : AGX_APPLE9_FENCE_TEX_INVALIDATE;
            if (!agx_apple9_vir_emit_side_effect(&lower->program,
                   AGX_APPLE9_VIR_DEVICE_FENCE,
                   NULL, 0, mode))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_image_store_apple9_agx) {
            nir_alu_type src_type = nir_intrinsic_src_type(intr);
            unsigned data_bits = intr->src[2].ssa->bit_size;
            if (data_bits != 16 && data_bits != 32) {
               lower->reason = "Apple9 native image store requires 16-bit or 32-bit data";
               return false;
            }
            unsigned type_bits = nir_alu_type_get_type_size(src_type);
            if (type_bits != 0 && type_bits != data_bits) {
               lower->reason = "Apple9 native image store data width mismatch";
               return false;
            }
            bool integer = nir_alu_type_get_base_type(src_type) != nir_type_float &&
                           src_type != nir_type_invalid;
            bool fragment = lower->nir->info.stage == MESA_SHADER_FRAGMENT;
            bool layered = nir_intrinsic_image_array(intr);
            enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
            unsigned store_dim = dim == GLSL_SAMPLER_DIM_3D ? 3 :
                                 (dim == GLSL_SAMPLER_DIM_CUBE && !layered) ? 1 :
                                 layered ? 2 : 0;
            bool has_z = store_dim != 0;
            bool coherent = (nir_intrinsic_access(intr) &
                             (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_ATOMIC)) != 0;
            uint32_t index = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[0].ssa, 0));
            uint32_t coords[3];
            coords[0] = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[1].ssa, 0));
            coords[1] = apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[1].ssa, 1));
            coords[2] = has_z
               ? apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[1].ssa, 2))
               : 0;
            uint32_t data[4];
            if (data_bits == 16) {
               uint32_t mask16 = apple9_dag_imm(lower, 0xffff);
               for (unsigned p = 0; p < 2; ++p) {
                  uint32_t lo = apple9_lower_dag_scalar(
                     lower, nir_get_scalar(intr->src[2].ssa, 2 * p));
                  uint32_t hi = apple9_lower_dag_scalar(
                     lower, nir_get_scalar(intr->src[2].ssa, 2 * p + 1));
                  if (lo == AGX_APPLE9_VREG_INVALID || hi == AGX_APPLE9_VREG_INVALID)
                     return false;
                  uint32_t lo_src[] = {lo, mask16};
                  uint32_t lo_masked = apple9_dag_emit(lower, AGX_APPLE9_VIR_IAND, lo_src, 2, 0);
                  uint32_t hi_shifted = apple9_dag_shift_imm(lower, nir_op_ishl, hi, 16);
                  uint32_t or_src[] = {lo_masked, hi_shifted};
                  data[p] = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, or_src, 2, 0);
                  if (data[p] == AGX_APPLE9_VREG_INVALID)
                     return false;
               }
            } else {
               for (unsigned c = 0; c < 4; ++c) {
                  data[c] = apple9_lower_dag_scalar(
                     lower, nir_get_scalar(intr->src[2].ssa, c));
                  if (data[c] == AGX_APPLE9_VREG_INVALID)
                     return false;
               }
            }
            if (index == AGX_APPLE9_VREG_INVALID ||
                coords[0] == AGX_APPLE9_VREG_INVALID ||
                coords[1] == AGX_APPLE9_VREG_INVALID ||
                (has_z && coords[2] == AGX_APPLE9_VREG_INVALID) ||
                (fragment && !apple9_acquire_tile_preamble(lower)) ||
                !agx_apple9_vir_emit_image_store_ex(
                   &lower->program, coords, data, index,
                   store_dim, data_bits, integer))
               return false;
            struct agx_apple9_vir_instr *store =
               agx_apple9_block_last_instr(lower->program.current_block);
            store->memory_coherent = coherent;
            store->u.tex.image_write_only =
               (nir_intrinsic_access(intr) & ACCESS_NON_READABLE) != 0;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_image_load_apple9_agx) {
            const bool is_sparse = (nir_intrinsic_flags(intr) & 1u) != 0;
            const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
            const bool array = nir_intrinsic_image_array(intr);
            const bool ms = dim == GLSL_SAMPLER_DIM_MS;
            const enum gl_access_qualifier access = nir_intrinsic_access(intr);
            const bool coherent =
               (access & (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_ATOMIC)) != 0;
            const bool is_volatile = (access & ACCESS_VOLATILE) != 0;
            const bool bindless_sampler = nir_intrinsic_base(intr) != 0;
            const unsigned color_comps = intr->def.num_components - is_sparse;
            if (intr->def.bit_size != 32 || color_comps == 0 || color_comps > 4 ||
                (dim != GLSL_SAMPLER_DIM_1D && dim != GLSL_SAMPLER_DIM_2D &&
                 dim != GLSL_SAMPLER_DIM_3D && dim != GLSL_SAMPLER_DIM_MS)) {
               lower->reason = "Apple9 native image load has unsupported format or dimension";
               return false;
            }
            const nir_component_mask_t used_mask =
               nir_def_components_read(&intr->def);
            const bool dead_volatile = is_volatile && used_mask == 0;
            const bool emit_sparse = is_sparse && !dead_volatile;
            unsigned mask = used_mask & BITFIELD_MASK(color_comps);
            if (emit_sparse && !mask && (used_mask & BITFIELD_BIT(color_comps)))
               mask = 1;
            if (!mask && !dead_volatile)
               continue;
            if (!mask)
               mask = 1;

            uint32_t tex_handle = apple9_lower_dag_scalar(
               lower, nir_get_scalar(intr->src[0].ssa, 0));
            uint32_t sampler_handle = bindless_sampler
               ? apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[3].ssa, 0))
               : AGX_APPLE9_VREG_INVALID;
            uint32_t coords[4];
            coords[0] = apple9_lower_dag_scalar(
               lower, nir_get_scalar(intr->src[1].ssa, 0));
            coords[1] = apple9_lower_dag_scalar(
               lower, nir_get_scalar(intr->src[1].ssa, 1));
            if (tex_handle == AGX_APPLE9_VREG_INVALID ||
                (bindless_sampler && sampler_handle == AGX_APPLE9_VREG_INVALID) ||
                coords[0] == AGX_APPLE9_VREG_INVALID ||
                coords[1] == AGX_APPLE9_VREG_INVALID)
               return false;

            const unsigned sampler =
               bindless_sampler ? 0 : util_bitcount(lower->sampler_mask);
            /* Apple10 has no coherent bit on TEXTURE_SAMPLE; invalidate the
             * texture cache explicitly before coherent/volatile image reads. */
            if (lower->program.arch == AGX_ARCH_APPLE10 &&
                (coherent || is_volatile) &&
                !apple9_emit_texture_fence(lower))
               return false;
            uint32_t result = AGX_APPLE9_VREG_INVALID;
            if (ms) {
               uint32_t sample_word;
               if (nir_src_is_const(intr->src[2]) &&
                   nir_src_as_uint(intr->src[2]) == 0) {
                  sample_word = apple9_dag_zero(lower);
               } else {
                  uint32_t s = apple9_lower_dag_scalar(
                     lower, nir_get_scalar(intr->src[2].ssa, 0));
                  if (s == AGX_APPLE9_VREG_INVALID)
                     return false;
                  sample_word = apple9_dag_shift_imm(lower, nir_op_ishl, s, 12);
               }
               if (array) {
                  uint32_t layer = apple9_lower_dag_scalar(
                     lower, nir_get_scalar(intr->src[1].ssa, 2));
                  if (layer == AGX_APPLE9_VREG_INVALID)
                     return false;
                  if (nir_src_is_const(intr->src[2]) &&
                      nir_src_as_uint(intr->src[2]) == 0) {
                     coords[2] = layer;
                  } else {
                     uint32_t fields[] = {layer, sample_word};
                     coords[2] = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, fields, 2, 0);
                  }
               } else {
                  coords[2] = sample_word;
               }
               coords[3] = apple9_dag_zero(lower);
               if (coords[2] == AGX_APPLE9_VREG_INVALID ||
                   coords[3] == AGX_APPLE9_VREG_INVALID)
                  return false;
               result = a9_tex_volume(&lower->program, coords, coords[3], 0,
                                      sampler, array ? 2 : 0, 0, false, false,
                                      true);
            } else if (dim == GLSL_SAMPLER_DIM_1D) {
               uint32_t layer = AGX_APPLE9_VREG_INVALID;
               if (array) {
                  layer = apple9_lower_dag_scalar(
                     lower, nir_get_scalar(intr->src[1].ssa, 2));
                  if (layer == AGX_APPLE9_VREG_INVALID)
                     return false;
               }
               uint32_t lod = AGX_APPLE9_VREG_INVALID;
               if (!nir_src_is_const(intr->src[2]) ||
                   nir_src_as_uint(intr->src[2]) != 0) {
                  lod = apple9_lower_dag_scalar(
                     lower, nir_get_scalar(intr->src[2].ssa, 0));
                  if (lod == AGX_APPLE9_VREG_INVALID)
                     return false;
               }
               result = a9_tex_1d(&lower->program, coords[0], layer, lod, 0,
                                  sampler, true);
            } else {
               const bool lod_zero = nir_src_is_const(intr->src[2]) &&
                                     nir_src_as_uint(intr->src[2]) == 0;
               uint32_t packed_lod = AGX_APPLE9_VREG_INVALID;
               if (lod_zero) {
                  packed_lod = apple9_dag_zero(lower);
               } else {
                  uint32_t lod = apple9_lower_dag_scalar(
                     lower, nir_get_scalar(intr->src[2].ssa, 0));
                  if (lod == AGX_APPLE9_VREG_INVALID)
                     return false;
                  packed_lod = apple9_dag_shift_imm(lower, nir_op_ishl, lod, 22);
               }
               if (packed_lod == AGX_APPLE9_VREG_INVALID)
                  return false;
               if (dim == GLSL_SAMPLER_DIM_3D || array) {
                  coords[2] = apple9_lower_dag_scalar(
                     lower, nir_get_scalar(intr->src[1].ssa, 2));
                  if (coords[2] == AGX_APPLE9_VREG_INVALID)
                     return false;
                  uint32_t word3 = packed_lod;
                  if (array) {
                     if (lod_zero) {
                        word3 = coords[2];
                     } else {
                        uint32_t fields[] = {packed_lod, coords[2]};
                        word3 = apple9_dag_emit(lower, AGX_APPLE9_VIR_IOR, fields, 2, 0);
                        if (word3 == AGX_APPLE9_VREG_INVALID)
                           return false;
                     }
                  }
                  unsigned vir_dim = dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
                  result = a9_tex_volume(&lower->program, coords, word3, 0,
                                         sampler, vir_dim, 0, false, false,
                                         false);
               } else if (lod_zero && !emit_sparse &&
                          lower->program.arch == AGX_ARCH_APPLE9) {
                  result = a9_tex_2d(&lower->program, coords, false, 0, 0,
                                     sampler);
               } else {
                  result = a9_tex_lod(&lower->program, coords, packed_lod, 0,
                                      sampler, false);
               }
               if (result != AGX_APPLE9_VREG_INVALID) {
                  struct agx_apple9_vir_instr *f =
                     agx_apple9_block_last_instr(lower->program.current_block);
                  f->u.tex.fetch = true;
                  f->u.tex.fetch_lod_zero = lod_zero;
               }
            }
            if (result == AGX_APPLE9_VREG_INVALID) {
               lower->reason = "could not emit Apple9 native image load";
               return false;
            }
            struct agx_apple9_vir_instr *sample =
               agx_apple9_block_last_instr(lower->program.current_block);
            sample->u.tex.texture_bindless = true;
            if (!agx_apple9_vir_push_src(sample, a9_ssa(tex_handle))) {
               lower->program.error = AGX_COMPILE_OOM;
               return false;
            }
            if (bindless_sampler) {
               sample->u.tex.sampler_bindless = true;
               if (!agx_apple9_vir_push_src(sample, a9_ssa(sampler_handle))) {
                  lower->program.error = AGX_COMPILE_OOM;
                  return false;
               }
            }
            sample->memory_coherent = coherent;
            sample->memory_volatile = is_volatile;
            agx_apple9_invalidate_uses(&lower->program);
            if (lower->program.arch == AGX_ARCH_APPLE10 && util_bitcount(mask) > 1)
               mask = BITFIELD_MASK(util_last_bit(mask));
            if (emit_sparse) {
               if (!agx_apple9_vir_set_texture_sparse(&lower->program, sample, mask)) {
                  lower->reason = "could not enable Apple9 sparse storage load return";
                  return false;
               }
            } else {
               sample->u.tex.result_mask = mask;
               sample->dst.comps = util_bitcount(mask);
            }
            unsigned packed = 0;
            for (unsigned c = 0; c < color_comps; ++c) {
               if (mask & BITFIELD_BIT(c))
                  lower->ssa_to_vreg[intr->def.index * APPLE9_SSA_COMPONENTS + c] =
                     result + packed++;
            }
            if (emit_sparse)
               lower->ssa_to_vreg[intr->def.index * APPLE9_SSA_COMPONENTS + color_comps] =
                  result + packed;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_image_store_block_agx) {
            bool multisampled = nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS;
            bool sample_zero =
               (nir_intrinsic_access(intr) & AGX_APPLE9_BLOCK_STORE_SAMPLE_ZERO) != 0;
            if ((!multisampled && nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_2D) ||
                (multisampled && sample_zero) ||
                nir_intrinsic_explicit_coord(intr))
               return false;
            enum pipe_format format = nir_intrinsic_format(intr);
            unsigned tile_format = agx_apple9_block_export_format(format);
            if (tile_format > 15)
               return false;
            const struct util_format_description *fdesc =
               util_format_description(format);
            if (lower->program.arch == AGX_ARCH_APPLE10 &&
                fdesc->channel[0].size == 16 &&
                fdesc->channel[0].normalized &&
                fdesc->channel[0].type == UTIL_FORMAT_TYPE_UNSIGNED)
               tile_format |= 0x10;
            unsigned binding = nir_src_as_uint(intr->src[0]);
            unsigned image = util_bitcount(lower->texture_mask) +
               util_bitcount(lower->image_mask & BITFIELD_MASK(binding));
            uint32_t src[] = {
               apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[2].ssa, 0)),
               apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[2].ssa, 1)),
               apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[1].ssa, 0)),
               nir_intrinsic_image_array(intr)
                  ? apple9_lower_dag_scalar(lower, nir_get_scalar(intr->src[2].ssa, 2))
                  : AGX_APPLE9_VREG_INVALID,
            };
            /* The last word combines the tile byte offset above the mip
             * level. Layered views retain the whole mip allocation so the
             * hardware derives the physical stride between array planes. */
            src[2] = apple9_dag_shift_imm(lower, nir_op_ishl, src[2], 16);
            if (!agx_apple9_vir_emit_block_image_store(&lower->program, src, image,
                                                       tile_format, multisampled,
                                                       nir_intrinsic_image_array(intr),
                                                       sample_zero))
               return false;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_export_agx) {
            nir_def *def = intr->src[0].ssa;
            unsigned base = nir_intrinsic_base(intr);
            if (def->bit_size != 32 ||
                base + def->num_components >
                   agx_arch_gpr_count(lower->program.arch))
               return false;
            for (unsigned c = 0; c < def->num_components; ++c) {
               uint32_t value = apple9_lower_dag_scalar(lower, nir_get_scalar(def, c));
               if (value == AGX_APPLE9_VREG_INVALID)
                  return false;
               struct a9_src *slot =
                  util_dynarray_grow(&lower->abi_outputs, struct a9_src, 1);
               if (!slot) {
                  lower->program.error = AGX_COMPILE_OOM;
                  return false;
               }
               *slot = a9_abi_src(value, base + c);
            }
            lower->has_abi_return = true;
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_store_preamble) {
            nir_def *def = intr->src[0].ssa;
            unsigned base = nir_intrinsic_base(intr);
            if ((def->bit_size != 32 &&
                 !(def->bit_size == 1 && def->num_components == 1)) ||
                base + def->num_components >
                   agx_arch_uniform_word_count(lower->program.arch) -
                   lower->preamble_base)
               return false;
            for (unsigned c = 0; c < def->num_components; ++c) {
               uint32_t value = def->bit_size == 1
                  ? apple9_lower_bool_scalar(lower, nir_get_scalar(def, c))
                  : apple9_lower_dag_scalar(lower, nir_get_scalar(def, c));
               if (value == AGX_APPLE9_VREG_INVALID ||
                   !agx_apple9_vir_emit_side_effect(&lower->program,
                      AGX_APPLE9_VIR_STORE_UNIFORM,
                      &value, 1, lower->preamble_base + base + c))
                  return false;
            }
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_store_ssbo ||
             intr->intrinsic == nir_intrinsic_store_global_2x32) {
            struct apple9_buffer_store *store = apple9_find_store(stores, intr);
            if (store == NULL ||
                !apple9_lower_buffer_store_operands(lower, store) ||
                !apple9_emit_buffer_store(lower, store)) {
               if (lower->reason == NULL)
                  lower->reason = "could not emit an Apple9 VIR device store";
               return false;
            }
            continue;
         }
         if (apple9_is_buffer_atomic(intr->intrinsic)) {
            struct apple9_buffer_atomic *atomic =
               apple9_find_atomic(lower, intr);
            if (atomic == NULL || !apple9_emit_buffer_atomic(lower, atomic)) {
               if (lower->reason == NULL)
                  lower->reason = "could not emit an Apple9 device atomic";
               return false;
            }
            continue;
         }
      }

      if (instr->type == nir_instr_type_alu &&
          apple9_mma16_operand_vec(nir_instr_as_alu(instr))) {
         if (!apple9_emit_mma16_operand(lower, nir_instr_as_alu(instr)))
            return false;
         continue;
      }

      nir_def *def = nir_instr_def(instr);
      if (def && def->bit_size == 1 && instr->type != nir_instr_type_load_const &&
          !(instr->type == nir_instr_type_intrinsic &&
            nir_instr_as_intrinsic(instr)->intrinsic ==
               nir_intrinsic_load_preamble)) {
         /* A Boolean consumed in another block must be computed while its
          * defining execution mask is still active. In particular, deferring
          * a loop-carried value to the back edge skips its computation for
          * lanes taking an earlier break and leaves loop-exit uses undefined.
          * Keep block-local predicates available for direct selection. */
         bool crosses_block = false;
         nir_foreach_use(use, def) {
            if (nir_src_use_instr(use)->block != block)
               crosses_block = true;
         }
         nir_foreach_if_use(use, def) {
            if (nir_cf_node_prev(&nir_src_use_if(use)->cf_node) != &block->cf_node)
               crosses_block = true;
         }
         if (crosses_block) {
            const nir_component_mask_t read = nir_def_components_read(def);
            for (unsigned c = 0; c < def->num_components; ++c) {
               if ((read & BITFIELD_BIT(c)) &&
                   apple9_lower_bool_scalar(lower, nir_get_scalar(def, c)) ==
                      AGX_APPLE9_VREG_INVALID)
                  return false;
            }
         }
      }
      if (def == NULL || def->bit_size == 1 ||
          (def->bit_size != 8 && def->bit_size != 16 && def->bit_size != 32 &&
           def->bit_size != 64))
         continue;
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_load_preamble ||
             op == nir_intrinsic_load_native_pointer_apple9_agx)
            continue;
      }

      const bool volatile_load = instr->type == nir_instr_type_intrinsic &&
         nir_intrinsic_has_access(nir_instr_as_intrinsic(instr)) &&
         (nir_intrinsic_access(nir_instr_as_intrinsic(instr)) & ACCESS_VOLATILE);
      const nir_component_mask_t read = volatile_load
         ? BITFIELD_MASK(def->num_components) : nir_def_components_read(def);
      struct agx_apple9_vir_instr *prev_last =
         lower->program.current_block
            ? agx_apple9_block_last_instr(lower->program.current_block)
            : NULL;
      for (unsigned c = 0; c < def->num_components; ++c) {
         if ((read & BITFIELD_BIT(c)) &&
             apple9_lower_dag_scalar(lower, nir_get_scalar(def, c)) ==
                AGX_APPLE9_VREG_INVALID)
            return false;
      }
      if (volatile_load && lower->program.current_block) {
         struct agx_apple9_vir_instr *ins =
            prev_last ? agx_apple9_instr_next(prev_last)
                      : agx_apple9_block_first_instr(lower->program.current_block);
         for (; ins; ins = agx_apple9_instr_next(ins)) {
            if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD)
               ins->memory_volatile = true;
         }
      }
   }

   if (!apple9_flush_vary_stores(lower))
      return false;

   if (lower->active_emitted_load_count !=
       lower->active_load_instruction_count) {
      lower->reason = "Apple9 block loads were not emitted completely";
      return false;
   }

   lower->active_nir_block = NULL;
   return true;
}
