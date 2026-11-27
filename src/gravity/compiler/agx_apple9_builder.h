/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AGX_APPLE9_BUILDER_H
#define AGX_APPLE9_BUILDER_H

#include "agx_apple9_ir.h"
#include "util/macros.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Generic VIR instruction emitters. Allocate dest_components SSA values when
 * dest_components > 0 (rolling back on OOM), or emit a side-effect instruction
 * when dest_components == 0. Return NULL on failure. */
struct agx_apple9_vir_instr *
a9_emit_srcs(struct agx_apple9_vir_program *p, enum agx_apple9_vir_opcode op,
             unsigned dest_components, const struct a9_src *srcs,
             unsigned nr_srcs, uint32_t immediate);

struct agx_apple9_vir_instr *
a9_emit_raw(struct agx_apple9_vir_program *p, enum agx_apple9_vir_opcode op,
            unsigned dest_components, const uint32_t *srcs, unsigned nr_srcs,
            uint32_t immediate);

/* Unified texture parameter-publication + TEXTURE_SAMPLE descriptor. */
struct a9_tex_desc {
   enum agx_apple9_pub_layout pub_layout;
   enum agx_apple9_texture_form texture_form;
   uint8_t pub_comps;
   uint8_t nr_pub_srcs;
   uint8_t sample_nr_srcs; /* 0 defaults to pub_comps */
   unsigned texture;
   unsigned sampler;
   unsigned dimension;
   uint8_t imm_lod_uq4_2;
   uint32_t immediate;
   bool shadow;
   bool min_lod;
   bool multisampled;
   bool fetch;
   bool imm_lod;
   uint32_t pub_srcs[10];
};

uint32_t a9_emit_tex(struct agx_apple9_vir_program *p,
                     const struct a9_tex_desc *desc);

uint32_t a9_emit_tex_grad(struct agx_apple9_vir_program *p, const uint32_t *src,
                          unsigned texture, unsigned sampler,
                          unsigned dimension, bool shadow, bool min_lod);

/* Unified scalar/vector device load (bits = 32 for 1..4 comps, bits = 16 for
 * 2 or 4 packed half comps). */
uint32_t a9_emit_device_load(
   struct agx_apple9_vir_program *p, unsigned binding, uint32_t index,
   unsigned components, unsigned bits,
   const struct agx_apple9_device_load_contract *contract);

/* Unified threadgroup (is_private=false) and private (is_private=true) memory
 * loads and stores. */
uint32_t a9_emit_local_load(struct agx_apple9_vir_program *p, bool is_private,
                            uint32_t index, unsigned imm, unsigned components,
                            unsigned bits);

bool a9_emit_local_store(struct agx_apple9_vir_program *p, bool is_private,
                         const uint32_t *data, unsigned components,
                         unsigned bits, uint32_t index, unsigned imm);

static inline bool
a9_srcs_valid(const struct agx_apple9_vir_program *p, const uint32_t *srcs,
              unsigned nr_srcs)
{
   if (!p || nr_srcs > AGX_APPLE9_MAX_VIR_SRCS || (nr_srcs && !srcs))
      return false;
   for (unsigned i = 0; i < nr_srcs; ++i) {
      if (srcs[i] >= p->value_count)
         return false;
   }
   return true;
}

static inline bool
a9_src_list_valid(const struct agx_apple9_vir_program *p,
                  const struct a9_src *srcs, unsigned nr_srcs)
{
   if (!p || nr_srcs > AGX_APPLE9_MAX_VIR_SRCS || (nr_srcs && !srcs))
      return false;
   for (unsigned i = 0; i < nr_srcs; ++i) {
      if (srcs[i].kind == A9_LOC_SSA && srcs[i].value >= p->value_count)
         return false;
   }
   return true;
}

static inline struct agx_apple9_vir_instr *
a9_emit_srcs_checked(struct agx_apple9_vir_program *p,
                     enum agx_apple9_vir_opcode op, unsigned dest_components,
                     const struct a9_src *srcs, unsigned nr_srcs,
                     uint32_t immediate)
{
   if (!a9_src_list_valid(p, srcs, nr_srcs))
      return NULL;
   return a9_emit_srcs(p, op, dest_components, srcs, nr_srcs, immediate);
}

static inline struct agx_apple9_vir_instr *
a9_emit_checked(struct agx_apple9_vir_program *p, enum agx_apple9_vir_opcode op,
                unsigned dest_components, const uint32_t *srcs,
                unsigned nr_srcs, uint32_t immediate)
{
   if (!a9_srcs_valid(p, srcs, nr_srcs))
      return NULL;
   return a9_emit_raw(p, op, dest_components, srcs, nr_srcs, immediate);
}

static inline uint32_t
a9_tuple(struct agx_apple9_vir_program *p, enum agx_apple9_vir_opcode op,
         unsigned dest_components, const uint32_t *srcs, unsigned nr_srcs,
         uint32_t immediate)
{
   struct agx_apple9_vir_instr *ins =
      a9_emit_checked(p, op, dest_components, srcs, nr_srcs, immediate);
   return ins ? ins->dst.value : AGX_APPLE9_VREG_INVALID;
}

static inline uint32_t
a9_alu1(struct agx_apple9_vir_program *p, enum agx_apple9_vir_opcode op,
        uint32_t s0, uint32_t immediate)
{
   return a9_tuple(p, op, 1, &s0, 1, immediate);
}

static inline uint32_t
a9_alu2(struct agx_apple9_vir_program *p, enum agx_apple9_vir_opcode op,
        uint32_t s0, uint32_t s1, uint32_t immediate)
{
   const uint32_t srcs[2] = {s0, s1};
   return a9_tuple(p, op, 1, srcs, 2, immediate);
}

static inline uint32_t
a9_alu3(struct agx_apple9_vir_program *p, enum agx_apple9_vir_opcode op,
        uint32_t s0, uint32_t s1, uint32_t s2, uint32_t immediate)
{
   const uint32_t srcs[3] = {s0, s1, s2};
   return a9_tuple(p, op, 1, srcs, 3, immediate);
}

static inline uint32_t
a9_alu2_imm(struct agx_apple9_vir_program *p, enum agx_apple9_vir_opcode op,
            uint32_t s0, uint32_t imm_val, uint32_t immediate)
{
   const struct a9_src srcs[2] = {a9_ssa(s0), a9_imm(imm_val)};
   struct agx_apple9_vir_instr *ins =
      a9_emit_srcs_checked(p, op, 1, srcs, 2, immediate);
   return ins ? ins->dst.value : AGX_APPLE9_VREG_INVALID;
}

static inline uint32_t
a9_alu3_imm(struct agx_apple9_vir_program *p, enum agx_apple9_vir_opcode op,
            uint32_t s0, uint32_t s1, uint32_t imm_val, uint32_t immediate)
{
   const struct a9_src srcs[3] = {a9_ssa(s0), a9_ssa(s1), a9_imm(imm_val)};
   struct agx_apple9_vir_instr *ins =
      a9_emit_srcs_checked(p, op, 1, srcs, 3, immediate);
   return ins ? ins->dst.value : AGX_APPLE9_VREG_INVALID;
}

static inline uint32_t
a9_iadd_sat(struct agx_apple9_vir_program *p, uint32_t a, uint32_t b,
            bool is_sub, bool is_signed)
{
   const uint32_t srcs[2] = {a, b};
   struct agx_apple9_vir_instr *ins = a9_emit_checked(
      p, is_sub ? AGX_APPLE9_VIR_ISUB : AGX_APPLE9_VIR_IADD, 1, srcs, 2, 0);
   if (!ins)
      return AGX_APPLE9_VREG_INVALID;
   ins->saturate = true;
   if (is_signed) {
      ins->srcs[0].sext = 1u;
      ins->srcs[1].sext = 1u;
   }
   return ins->dst.value;
}

uint32_t a9_subgroup_reduce(struct agx_apple9_vir_program *p,
                            enum agx_apple9_subgroup_reduce_op op, uint32_t src,
                            unsigned bits, bool quad, bool prefix_exclusive);

static inline uint32_t
a9_subgroup_inclusive_scan(struct agx_apple9_vir_program *p,
                           enum agx_apple9_subgroup_reduce_op op, uint32_t src,
                           unsigned bits, bool quad)
{
   enum agx_apple9_vir_opcode combine_op;
   switch (op) {
   case AGX_APPLE9_SUBGROUP_REDUCE_IADD:
      if (bits != 32)
         return AGX_APPLE9_VREG_INVALID;
      combine_op = AGX_APPLE9_VIR_IADD;
      break;
   case AGX_APPLE9_SUBGROUP_REDUCE_FADD:
      combine_op = AGX_APPLE9_VIR_FADD;
      break;
   case AGX_APPLE9_SUBGROUP_REDUCE_FMUL:
      combine_op = AGX_APPLE9_VIR_FMUL;
      break;
   case AGX_APPLE9_SUBGROUP_REDUCE_HADD:
      combine_op = AGX_APPLE9_VIR_HADD;
      break;
   default:
      return AGX_APPLE9_VREG_INVALID;
   }
   uint32_t excl = a9_subgroup_reduce(p, op, src, bits, quad, true);
   return excl == AGX_APPLE9_VREG_INVALID
             ? excl
             : a9_alu2(p, combine_op, excl, src, 0);
}

static inline uint32_t
a9_bfi_imm(struct agx_apple9_vir_program *p, uint32_t src, uint8_t shift,
           uint8_t width)
{
   if (shift > 31 || width > 63)
      return AGX_APPLE9_VREG_INVALID;
   return a9_alu1(p, AGX_APPLE9_VIR_ISHL, src,
                  shift | ((uint32_t)width << AGX_APPLE9_SHIFT_WIDTH_SHIFT));
}

static inline uint32_t
a9_coefficients(struct agx_apple9_vir_program *p, unsigned coefficient)
{
   struct agx_apple9_vir_instr *ins =
      a9_emit_raw(p, AGX_APPLE9_VIR_ITER_FLAT, 3, NULL, 0, coefficient);
   if (!ins)
      return AGX_APPLE9_VREG_INVALID;
   ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
   return ins->dst.value;
}

static inline uint32_t
a9_iter_flat(struct agx_apple9_vir_program *p, unsigned coefficient)
{
   uint32_t base = a9_coefficients(p, coefficient);
   return base == AGX_APPLE9_VREG_INVALID ? base : base + 2;
}

static inline uint32_t
a9_get_sr_async(struct agx_apple9_vir_program *p, uint8_t selector,
                uint8_t datapath)
{
   if (!p || (datapath & 0xc1))
      return AGX_APPLE9_VREG_INVALID;
   struct agx_apple9_vir_instr *ins =
      a9_emit_raw(p, AGX_APPLE9_VIR_GET_SR, 1, NULL, 0,
                  ((uint32_t)datapath << 8) | selector);
   if (!ins)
      return AGX_APPLE9_VREG_INVALID;
   ins->u.sr.kind = AGX_APPLE9_GET_SR_ASYNC;
   ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
   return ins->dst.value;
}

static inline bool
a9_branch(struct agx_apple9_vir_program *p, enum agx_apple9_vir_opcode op,
          struct agx_apple9_block *target)
{
   if (op != AGX_APPLE9_VIR_JMP_EXEC_ANY && op != AGX_APPLE9_VIR_JMP_EXEC_NONE)
      return false;
   struct agx_apple9_vir_instr *ins = a9_emit_raw(p, op, 0, NULL, 0, 0);
   if (!ins)
      return false;
   ins->u.cf.branch_target = target;
   return true;
}

static inline bool
a9_mesh_control(struct agx_apple9_vir_program *p, uint32_t primitives,
                uint32_t auxiliary, bool control42)
{
   const uint32_t src[2] = {primitives, auxiliary};
   struct agx_apple9_vir_instr *ins =
      a9_emit_checked(p, AGX_APPLE9_VIR_MESH_CONTROL, 0, src, 2, 0);
   if (!ins)
      return false;
   ins->srcs[0].half = 1u;
   ins->srcs[1].half = 1u;
   ins->mesh_control42 = control42;
   return true;
}

static inline bool
a9_mesh_submit(struct agx_apple9_vir_program *p, const uint32_t src[2],
               bool channel, bool release)
{
   struct agx_apple9_vir_instr *ins = a9_emit_checked(
      p,
      channel ? AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL
              : AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR,
      0, src, 2, 0);
   if (!ins)
      return false;
   ins->mesh_release = release;
   return true;
}

static inline uint32_t
a9_tex_2d(struct agx_apple9_vir_program *p, const uint32_t coords[2],
          bool imm_lod, uint8_t lod_uq4_2, unsigned texture, unsigned sampler)
{
   if (!coords || (imm_lod && lod_uq4_2 > 63))
      return AGX_APPLE9_VREG_INVALID;
   const struct a9_tex_desc d = {
      .pub_layout = AGX_APPLE9_PUB_LAYOUT_TEXTURE_COORDS_MOV,
      .texture_form = AGX_APPLE9_TEX_FORM_SAMPLE,
      .pub_comps = 2,
      .nr_pub_srcs = 2,
      .texture = texture,
      .sampler = sampler,
      .imm_lod_uq4_2 = (uint8_t)(imm_lod ? lod_uq4_2 : 0),
      .imm_lod = imm_lod,
      .pub_srcs = {coords[0], coords[1]},
   };
   return a9_emit_tex(p, &d);
}

static inline uint32_t
a9_tex_lod(struct agx_apple9_vir_program *p, const uint32_t coords[2],
           uint32_t packed_lod, unsigned texture, unsigned sampler, bool bias)
{
   if (!coords)
      return AGX_APPLE9_VREG_INVALID;
   const struct a9_tex_desc d = {
      .pub_layout = AGX_APPLE9_PUB_LAYOUT_TEXTURE_LOD,
      .texture_form = AGX_APPLE9_TEX_FORM_LOD,
      .pub_comps = 4,
      .nr_pub_srcs = 3,
      .texture = texture,
      .sampler = sampler,
      .immediate = bias,
      .pub_srcs = {coords[0], coords[1], packed_lod},
   };
   return a9_emit_tex(p, &d);
}

static inline uint32_t
a9_tex_volume(struct agx_apple9_vir_program *p, const uint32_t coords[3],
              uint32_t extra, unsigned texture, unsigned sampler,
              unsigned dimension, uint32_t immediate, bool shadow, bool min_lod,
              bool multisampled)
{
   if (!coords)
      return AGX_APPLE9_VREG_INVALID;
   if (!multisampled) {
      if (immediate == 2) {
         if (dimension != 2 && !(dimension == 4 && shadow))
            return AGX_APPLE9_VREG_INVALID;
      } else if (min_lod) {
         const bool bias = immediate != 0;
         const bool ok =
            shadow ? (dimension == 0 || (dimension == 2 && !bias))
                   : ((dimension == 0 && bias) || dimension == 1 ||
                      (dimension == 2 && bias) || dimension == 3 ||
                      (dimension == 4 && !bias));
         if (!ok)
            return AGX_APPLE9_VREG_INVALID;
      } else if (shadow ? (dimension > 2 && dimension != 4)
                        : (dimension < 1 || dimension > 4)) {
         return AGX_APPLE9_VREG_INVALID;
      }
   }
   const struct a9_tex_desc d = {
      .pub_layout = AGX_APPLE9_PUB_LAYOUT_TEXTURE_VOLUME,
      .texture_form = AGX_APPLE9_TEX_FORM_LOD,
      .pub_comps = 4,
      .nr_pub_srcs = 4,
      .texture = texture,
      .sampler = sampler,
      .dimension = dimension,
      .immediate = immediate,
      .shadow = shadow,
      .min_lod = min_lod,
      .multisampled = multisampled,
      .pub_srcs = {coords[0], coords[1], coords[2], extra},
   };
   return a9_emit_tex(p, &d);
}

static inline uint32_t
a9_tex_1d(struct agx_apple9_vir_program *p, uint32_t coord,
          uint32_t layer_or_invalid, uint32_t one, unsigned texture,
          unsigned sampler, bool fetch)
{
   const bool array = layer_or_invalid != AGX_APPLE9_VREG_INVALID;
   if (!array && !fetch) {
      const struct a9_tex_desc d = {
         .pub_layout = AGX_APPLE9_PUB_LAYOUT_SINGLE,
         .texture_form = AGX_APPLE9_TEX_FORM_SAMPLE,
         .pub_comps = 1,
         .nr_pub_srcs = 1,
         .texture = texture,
         .sampler = sampler,
         .dimension = 5u,
         .pub_srcs = {coord},
      };
      return a9_emit_tex(p, &d);
   }
   const uint32_t s1 = array ? layer_or_invalid : coord;
   const struct a9_tex_desc d = {
      .pub_layout = fetch ? AGX_APPLE9_PUB_LAYOUT_TEXTURE_LOD
                          : AGX_APPLE9_PUB_LAYOUT_TEXTURE_COORDS,
      .texture_form = fetch ? AGX_APPLE9_TEX_FORM_LOD
                            : AGX_APPLE9_TEX_FORM_SAMPLE,
      .pub_comps = (uint8_t)(fetch ? 4u : 2u),
      .nr_pub_srcs = 3,
      .texture = texture,
      .sampler = sampler,
      .dimension = array ? 6u : 5u,
      .fetch = fetch,
      .pub_srcs = {coord, s1, fetch ? s1 : one},
   };
   return a9_emit_tex(p, &d);
}

#ifdef __cplusplus
}
#endif

#endif /* AGX_APPLE9_BUILDER_H */
