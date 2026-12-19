/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple9_ir_priv.h"
#include "agx_apple9_vir_table.h"
#include "agx_apple10_pack.h"
#include "agx_compile_apple9.h"
#include "agx_apple9_encoding.h"
#include "agx_apple9_profile.h"

#include <assert.h>
#include <string.h>

static void
set_bits(uint8_t *encoded, unsigned start, unsigned width, uint64_t value)
{
   assert(width <= 64);
   assert(width == 64 || value < (1ull << width));

   uint64_t mask = width == 64 ? UINT64_MAX : ((1ull << width) - 1);
   for (unsigned bit = 0; bit < width; ++bit) {
      unsigned byte = (start + bit) / 8;
      unsigned shift = (start + bit) % 8;
      encoded[byte] &= ~(1u << shift);
      encoded[byte] |= ((value & mask) >> bit & 1u) << shift;
   }
}

static bool
agx_apple9_dependency_mask_valid(enum agx_apple9_dependency_layout layout,
                                 uint8_t wait_mask)
{
   /* Only Apple10 layouts can name its seventh slot (hardware slot 6). */
   const bool apple10 = layout == AGX_APPLE10_DEPENDENCY_INDEX ||
                        layout == AGX_APPLE10_DEPENDENCY_MASK;
   if (wait_mask & ~BITFIELD_MASK(apple10 ? 7 : 6))
      return false;

   switch (layout) {
   case AGX_APPLE9_DEPENDENCY_NONE:
      return wait_mask == 0;
   case AGX_APPLE9_DEPENDENCY_INDEX_29_31:
   case AGX_APPLE9_DEPENDENCY_INDEX_39_41:
   case AGX_APPLE9_DEPENDENCY_INDEX_45_47:
   case AGX_APPLE9_DEPENDENCY_INDEX_61_63:
   case AGX_APPLE10_DEPENDENCY_INDEX:
      return util_bitcount(wait_mask) <= 1;
   case AGX_APPLE9_DEPENDENCY_MASK_12_17:
   case AGX_APPLE9_DEPENDENCY_MASK_39_41_148_150:
   case AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63:
   case AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79:
   case AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95:
   case AGX_APPLE10_DEPENDENCY_MASK:
      return true;
   }

   return false;
}

static bool
apple9_pack_dependency(uint8_t *bytes, unsigned length,
                       enum agx_apple9_dependency_layout layout,
                       uint8_t wait_mask)
{
   if (!agx_apple9_dependency_mask_valid(layout, wait_mask))
      return false;

   const unsigned slot = util_last_bit(wait_mask);

   switch (layout) {
   case AGX_APPLE9_DEPENDENCY_NONE:
      return true;
   case AGX_APPLE9_DEPENDENCY_INDEX_29_31:
      if (length * 8 < 32)
         return false;
      set_bits(bytes, 29, 3, slot);
      return true;
   case AGX_APPLE9_DEPENDENCY_INDEX_39_41:
      if (length * 8 < 42)
         return false;
      set_bits(bytes, 39, 3, slot);
      return true;
   case AGX_APPLE9_DEPENDENCY_INDEX_45_47:
      if (length * 8 < 48)
         return false;
      set_bits(bytes, 45, 3, slot);
      return true;
   case AGX_APPLE9_DEPENDENCY_INDEX_61_63:
      if (length * 8 < 64)
         return false;
      set_bits(bytes, 61, 3, slot);
      return true;
   case AGX_APPLE9_DEPENDENCY_MASK_12_17:
      if (length * 8 < 18)
         return false;
      set_bits(bytes, 12, 6, wait_mask);
      return true;
   case AGX_APPLE9_DEPENDENCY_MASK_39_41_148_150:
      if (length * 8 < 151)
         return false;
      set_bits(bytes, 39, 3, wait_mask & 0x7u);
      set_bits(bytes, 148, 3, (wait_mask >> 3) & 0x7u);
      return true;
   case AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63:
   case AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79:
   case AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95: {
      unsigned offset = layout == AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63 ? 45 : 61;
      unsigned second = offset +
         (layout == AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95 ? 32 : 16);
      if (length * 8 < second + 3)
         return false;
      set_bits(bytes, offset, 3, wait_mask & 0x7u);
      set_bits(bytes, second, 3, (wait_mask >> 3) & 0x7u);
      return true;
   }
   case AGX_APPLE10_DEPENDENCY_INDEX:
   case AGX_APPLE10_DEPENDENCY_MASK:
      return false;
   }

   return false;
}


static void
packed_init(struct agx_apple9_packed_instruction *packed, const uint8_t *bytes,
            unsigned length)
{
   assert(length <= sizeof(packed->bytes));
   memset(packed, 0, sizeof(*packed));
   memcpy(packed->bytes, bytes, length);
   packed->length = length;
}

static void
pack_scattered_dst(uint8_t *bytes, unsigned dst, unsigned hi_bit)
{
   set_bits(bytes, 4, 4, dst & 0xf);
   set_bits(bytes, 22, 2, (dst >> 4) & 3);
   set_bits(bytes, hi_bit, 1, (dst >> 6) & 1);
}

static bool
apple9_local_mem_valid(const struct agx_apple9_vir_instr *I,
                       bool is_private, bool load)
{
   unsigned bits = I->u.mem.bits ? I->u.mem.bits : 32;
   unsigned comps = I->u.mem.components ? I->u.mem.components
                    : load ? I->dst.comps : 1;
   unsigned gprs = 0;
   if (!agx_apple9_local_type_valid(is_private, comps, bits, &gprs) ||
       I->nr_srcs != (load ? 1u : gprs + 1u) ||
       I->immediate >= (is_private ? 8192u : 64u) ||
       (!is_private && (I->u.mem.offset < 0 || I->u.mem.offset >= 8192)) ||
       I->dst.comps != (load ? gprs : 0u) ||
       (load ? !a9_dst_is_gpr(I->dst) : a9_dst_valid(I->dst)) ||
       (load && (I->producer_scoreboard_slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
                 I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)))
      return false;
   const bool scalar16 = !is_private && bits == 16 && comps == 1;
   if (load) {
      if (!scalar16 && (I->dst.half || I->dst.hi))
         return false;
   } else {
      if (!scalar16 && (a9_src_at(I, 0).half || a9_src_at(I, 0).hi))
         return false;
   }
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (!a9_src_is_gpr(a9_src_at(I, s)))
         return false;
      if ((load || s > 0) && (a9_src_at(I, s).half || a9_src_at(I, s).hi))
         return false;
   }
   unsigned data = load ? I->dst.value : a9_src_at(I, 0).value;
   unsigned index = a9_src_at(I, load ? 0 : gprs).value;
   if (data + gprs > AGX_APPLE9_GPR_COUNT || index >= AGX_APPLE9_GPR_COUNT)
      return false;
   if (!load) {
      for (unsigned c = 1; c < gprs; ++c) {
         if (a9_src_at(I, c).value != data + c)
            return false;
      }
   }
   return true;
}

static inline const struct agx_apple9_private_mem_fmt *
apple9_private_fmt(const struct agx_apple9_vir_instr *I)
{
   unsigned bits = I->u.mem.bits ? I->u.mem.bits : 32;
   unsigned comps = I->u.mem.components ? I->u.mem.components
                    : (I->op == AGX_APPLE9_VIR_PRIVATE_LOAD ? I->dst.comps : 1);
   unsigned fi = bits == 8 ? 0 : bits == 16 ? 1 : 1 + comps;
   return &agx_apple9_private_mem_formats[fi];
}

static inline const struct agx_apple9_shared_mem_fmt *
apple9_shared_fmt(const struct agx_apple9_vir_instr *I)
{
   unsigned bits = I->u.mem.bits ? I->u.mem.bits : 32;
   unsigned comps = I->u.mem.components ? I->u.mem.components
                    : (I->op == AGX_APPLE9_VIR_SHARED_LOAD ? I->dst.comps : 1);
   unsigned fi = bits == 8 ? 0
               : bits == 16 ? (comps == 1 ? 1 : comps == 2 ? 2 : 3)
                            : (3 + comps);
   return &agx_apple9_shared_mem_formats[fi];
}

static bool
apple9_mma_valid(const struct agx_apple9_vir_instr *I,
                 enum agx_apple9_mma_type want_dst)
{
   if (!agx_apple9_mma_flags_valid(I->immediate) ||
       !a9_dst_is_gpr(I->dst) ||
       agx_apple9_mma_dst_type(I->immediate) != want_dst)
      return false;
   unsigned dst_comps = agx_apple9_mma_type_gprs(want_dst);
   unsigned off[3], w[3];
   if (I->nr_srcs != agx_apple9_mma_src_layout(I->immediate, off, w) ||
       agx_apple9_vir_dest_components(I) != dst_comps)
      return false;
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (!a9_src_is_gpr(a9_src_at(I, s)))
         return false;
   }
   bool has_c = agx_apple9_mma_has_c(I->immediate);
   unsigned dst = I->dst.value;
   unsigned src_a = a9_src_at(I, off[0]).value;
   unsigned src_b = a9_src_at(I, off[1]).value;
   unsigned src_c = has_c ? a9_src_at(I, off[2]).value : 0u;
   return dst + dst_comps <= AGX_APPLE9_GPR_COUNT &&
          src_a + w[0] <= AGX_APPLE9_GPR_COUNT &&
          src_b + w[1] <= AGX_APPLE9_GPR_COUNT &&
          (!has_c || src_c + w[2] <= AGX_APPLE9_GPR_COUNT) &&
          (w[0] != 2 || a9_src_at(I, off[0] + 1).value == src_a + 1) &&
          (w[1] != 2 || a9_src_at(I, off[1] + 1).value == src_b + 1) &&
          (w[2] != 2 || a9_src_at(I, off[2] + 1).value == src_c + 1);
}

static inline unsigned
apple9_mma_src_reg(const struct agx_apple9_vir_instr *I, unsigned which)
{
   if (which == 2 && !agx_apple9_mma_has_c(I->immediate))
      return 0u;
   unsigned off[3], w[3];
   agx_apple9_mma_src_layout(I->immediate, off, w);
   return a9_src_at(I, off[which]).value;
}

static inline bool
apple9_mma_src_live(const struct agx_apple9_vir_instr *I, unsigned which)
{
   bool has_c = agx_apple9_mma_has_c(I->immediate);
   if (which == 2 && !has_c)
      return false;
   unsigned off[3], w[3];
   agx_apple9_mma_src_layout(I->immediate, off, w);
   unsigned n = has_c ? 3u : 2u;
   bool own_live[3] = {false, false, false};
   unsigned reg[3] = {0, 0, 0};
   for (unsigned i = 0; i < n; ++i) {
      reg[i] = a9_src_at(I, off[i]).value;
      for (unsigned k = 0; k < w[i]; ++k) {
         if (a9_src_live(I, off[i] + k))
            own_live[i] = true;
      }
   }
   if (own_live[which])
      return true;
   /* Never discard a register that another operand slot of the same MMA marks live. */
   for (unsigned j = 0; j < n; ++j) {
      if (j == which || !own_live[j])
         continue;
      if (reg[which] < reg[j] + w[j] && reg[j] < reg[which] + w[which])
         return true;
   }
   return false;
}

static inline bool
apple9_mma_src_discard(const struct agx_apple9_vir_instr *I, unsigned which)
{
   if (which == 2 && !agx_apple9_mma_has_c(I->immediate))
      return false;
   return !apple9_mma_src_live(I, which);
}

static inline uint8_t
apple9_mma_c_enc(const struct agx_apple9_vir_instr *I)
{
   if (!agx_apple9_mma_has_c(I->immediate))
      return 0u;
   unsigned src_c = apple9_mma_src_reg(I, 2);
   uint8_t enc = (uint8_t)(((src_c & 0x55u) << 1) | ((src_c & 0xAAu) >> 1));
   if (apple9_mma_src_live(I, 2))
      enc |= 0x40u;
   return enc;
}

/* Exact O(1) IEEE-754 bit extraction for Apple9 FP32 minifloat immediates:
 * - Narrow (3-bit mantissa): 0.0, subnormals m * 2^-5 (m=1..7, exp_code=8),
 *   and normals (1 + m/8) * 2^(e-11) for e=9..15 (IEEE exp 125..131).
 * - Wide (4-bit mantissa): adds odd 4-bit mantissas for normals e=9..15 with
 *   *low = true. */
bool
agx_apple9_encode_float_immediate_wide(uint32_t bits, uint8_t *encoded,
                                       bool *low)
{
   const uint32_t mag = bits & 0x7fffffffu;
   *encoded = 0;
   *low = false;
   if (mag == 0) {
      *encoded = 0x81;
      return true;
   }
   const unsigned exp = (mag >> 23) & 0xffu;
   const unsigned frac = mag & 0x7fffffu;
   if (exp >= 125 && exp <= 131) {
      if (frac & 0x7ffffu)
         return false;
      const unsigned m4 = frac >> 19;
      *encoded = (uint8_t)(((exp - 116) << 4) | (m4 & ~1u) | 1u);
      *low = (m4 & 1u) != 0;
      return true;
   }
   if (exp >= 122 && exp <= 124) {
      const unsigned shift = 20u + (125u - exp);
      if (frac & ((1u << shift) - 1u))
         return false;
      const unsigned m = (0x800000u | frac) >> shift;
      *encoded = (uint8_t)(0x80u | (m << 1) | 1u);
      return true;
   }
   return false;
}

bool
agx_apple9_encode_float_immediate(uint32_t bits, uint8_t *encoded)
{
   bool low = false;
   if (!agx_apple9_encode_float_immediate_wide(bits, encoded, &low) || low) {
      *encoded = 0;
      return false;
   }
   return true;
}

static inline uint8_t
apple9_float_imm_enc(uint32_t bits)
{
   uint8_t encoded = 0;
   bool low = false;
   agx_apple9_encode_float_immediate_wide(bits, &encoded, &low);
   return encoded;
}

static inline bool
apple9_float_imm_low(uint32_t bits)
{
   uint8_t encoded = 0;
   bool low = false;
   agx_apple9_encode_float_immediate_wide(bits, &encoded, &low);
   return low;
}

#include "agx_apple9_pack.h"

static bool
apple9_pack_alu_srcs_max(const struct agx_apple9_vir_instr *I,
                         unsigned arity, unsigned max_gprs,
                         uint32_t *values, uint8_t *live, uint8_t *cache);

static inline bool
apple9_pack_alu_srcs(const struct agx_apple9_vir_instr *I,
                     unsigned arity, uint32_t *values, uint8_t *live,
                     uint8_t *cache)
{
   return apple9_pack_alu_srcs_max(I, arity, AGX_APPLE9_GPR_COUNT, values, live, cache);
}

static void
pack_integer_source(uint8_t *bytes, unsigned source, bool uniform, bool live,
                    bool cache, unsigned value_bit, unsigned discard_bit,
                    unsigned file_bit);

static bool
pack_unary_linear_alu(const struct agx_apple9_vir_instr *I,
                      struct agx_apple9_packed_instruction *packed)
{
   const struct agx_apple9_vir_opcode_info *info = &agx_apple9_vir_opcodes[I->op];
   if (!a9_dst_is_gpr(I->dst))
      return false;
   const unsigned dst = I->dst.value;
   uint32_t source[1];
   uint8_t live, cache;
   if (!apple9_pack_alu_srcs(I, 1, source, &live, &cache) ||
       I->srcs[0].kind == A9_LOC_IMM || dst >= AGX_APPLE9_GPR_COUNT)
      return false;
   const bool s0_uni = I->srcs[0].kind == A9_LOC_UNIFORM;
   uint8_t bytes[10];
   unsigned len = 8, disc_bit = 53, file_bit = 61;
   if (info->family == AGX_APPLE9_VIR_FAMILY_I2F) {
      const struct agx_apple9_i2f_desc *d = &agx_apple9_i2f_table[info->family_index];
      const bool dst_is_16 = !(d->b6_type_bits & 0x04);
      const bool src_is_16 = !(d->b6_type_bits & 0x08);
      if (!dst_is_16 && (I->dst.half || I->dst.hi))
         return false;
      a9_encode_i2f(bytes, dst, source[0], d->b6_type_bits >> 2, !(live & 1u), d->b7);
      if (dst_is_16)
         set_bits(bytes, 24, 1, I->dst.hi);
      if (src_is_16 && !s0_uni)
         set_bits(bytes, 41, 1, I->srcs[0].hi);
   } else if (info->family == AGX_APPLE9_VIR_FAMILY_F2I) {
      const struct agx_apple9_f2i_desc *d = &agx_apple9_f2i_table[info->family_index];
      if (d->wide && (I->dst.half || I->dst.hi))
         return false;
      a9_encode_f2i(bytes, dst, source[0], cache & 1u, d->wide, !(live & 1u), d->b7, d->b8);
      if (!d->wide)
         set_bits(bytes, 24, 1, I->dst.hi);
      len = 10; file_bit = 59;
   } else {
      if (I->immediate || I->dst.half || I->dst.hi)
         return false;
      const struct agx_apple9_bit_unary_desc *d = &agx_apple9_bit_unary_table[info->family_index];
      a9_encode_bit_unary(bytes, d->b0, d->b1, dst, source[0], cache & 1u, !(live & 1u));
      if (s0_uni && d->uniform_alt_fmt) {
         bytes[4] = 0x03;
         bytes[6] = 0xcc;
      }
      disc_bit = 52; file_bit = 58;
   }
   if (s0_uni)
      pack_integer_source(bytes, source[0], true, false, false, 42, disc_bit, file_bit);
   packed_init(packed, bytes, len);
   return true;
}

static bool
pack_fspecial(const struct agx_apple9_vir_instr *instruction,
              struct agx_apple9_packed_instruction *packed)
{
   const struct agx_apple9_vir_opcode_info *info =
      &agx_apple9_vir_opcodes[instruction->op];
   const struct agx_apple9_fspecial_desc *desc =
      &agx_apple9_fspecial_table[info->family_index];
   if (!a9_dst_is_gpr(instruction->dst))
      return false;
   const unsigned dst = instruction->dst.value;
   bool half = desc->is_half_op;
   uint32_t source[1];
   uint8_t live;
   if (!apple9_pack_alu_srcs(instruction, 1, source, &live, NULL))
      return false;
   const struct a9_src s0 = instruction->srcs[0];
   if ((s0.kind == A9_LOC_UNIFORM &&
        (half || !agx_apple9_supports_special_uniform((enum agx_apple9_vir_opcode)instruction->op))) ||
       s0.kind == A9_LOC_IMM ||
       dst >= AGX_APPLE9_GPR_COUNT ||
       (instruction->immediate != 0x02 && instruction->immediate != 0x03))
      return false;

   bool reciprocal = desc->reciprocal, wide_factor = desc->wide_factor;
   if ((!half || wide_factor) && (instruction->dst.half || instruction->dst.hi))
      return false;
   unsigned precision = half
      ? (reciprocal ? (wide_factor ? 0x44 : 0x46) : (wide_factor ? 0x40 : 0x60))
      : desc->precision;
   unsigned rounding = desc->rounding | (half && reciprocal && !wide_factor ? 0x10 : 0);
   unsigned b6 = reciprocal ? ((live & 1u) ? 0x00 : 0x10)
                            : ((live & 1u)
                                  ? (half ? (wide_factor ? 0x8a : 0x8c) : 0x90)
                                  : (half ? (wide_factor ? 0xaa : 0xac) : 0xb0));
   uint8_t bytes[10];
   a9_encode_fspecial(bytes, desc->family, desc->function, dst,
                      instruction->immediate, source[0], b6 >> 1,
                      precision, rounding);
   if (half && !wide_factor)
      set_bits(bytes, 24, 1, instruction->dst.hi);
   if (half && s0.kind == A9_LOC_GPR)
      set_bits(bytes, 41, 1, s0.hi);
   if (s0.kind == A9_LOC_UNIFORM)
      pack_integer_source(bytes, source[0], true, false, false, 42, 53, 62);
   if (instruction->saturate)
      set_bits(bytes, reciprocal ? 65 : 58, 1, 1);
   set_bits(bytes, reciprocal ? 70 : 63, 1, s0.abs);
   set_bits(bytes, reciprocal ? 71 : 64, 1, s0.neg);
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_shift(const struct agx_apple9_vir_instr *I,
           struct agx_apple9_packed_instruction *packed)
{
   bool arithmetic = I->op == AGX_APPLE9_VIR_ISHR;
   if ((I->nr_srcs != 1 && I->nr_srcs != 2) || !a9_dst_is_gpr(I->dst))
      return false;
   bool variable = I->nr_srcs == 2;
   uint32_t source[2];
   uint8_t live;
   if (!apple9_pack_alu_srcs(I, variable ? 2 : 1, source, &live, NULL))
      return false;
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (I->srcs[s].kind == A9_LOC_IMM)
         return false;
   }
   unsigned dst = I->dst.value;
   if (dst >= AGX_APPLE9_GPR_COUNT ||
       (!arithmetic && I->op != AGX_APPLE9_VIR_USHR && I->op != AGX_APPLE9_VIR_ISHL) ||
       (variable ? I->immediate
                 : (I->immediate & ~(31u | (63u << AGX_APPLE9_SHIFT_WIDTH_SHIFT))) ||
                   ((I->immediate >> AGX_APPLE9_SHIFT_WIDTH_SHIFT) && arithmetic)))
      return false;

   uint8_t bytes[12];
   if (arithmetic)
      a9_encode_shift_arith(bytes, dst, source[0], !variable,
                            !(live & 1u), variable && !(live & 2u), variable);
   else
      a9_encode_shift_log(bytes, I->op != AGX_APPLE9_VIR_ISHL, dst, source[0],
                          !(live & 1u), variable && !(live & 2u), variable,
                          variable ? 0 : (I->immediate >> AGX_APPLE9_SHIFT_WIDTH_SHIFT));
   if (I->dst.cache)
      set_bits(bytes, 32, 1, 1);
   if (variable)
      set_bits(bytes, 51, 7, source[1] & 127);
   else
      set_bits(bytes, 50, 5, I->immediate & 31);
   for (unsigned s = 0; s < (variable ? 2u : 1u); ++s) {
      if (I->srcs[s].kind == A9_LOC_UNIFORM)
         pack_integer_source(bytes, source[s], true, false, false, s ? 51 : 42,
                             (arithmetic ? 62 : 72) + s,
                             (arithmetic ? 69 : 80) + 2 * s);
   }
   packed_init(packed, bytes, arithmetic ? 10 : 12);
   return true;
}

/* Fixed integer sources use the GPR cache bit as uniform bit 7. The
 * descriptor's discard bit distinguishes a uniform from an immediate when
 * the register-file bit is clear; GPR lifetime remains independent. */
static void
pack_integer_source(uint8_t *bytes, unsigned source, bool uniform, bool live,
                    bool cache, unsigned value_bit, unsigned discard_bit,
                    unsigned file_bit)
{
   set_bits(bytes, value_bit, 7, source & 0x7f);
   set_bits(bytes, value_bit + 7, 1, uniform ? source >> 7 : (live && cache));
   set_bits(bytes, discard_bit, 1, uniform || !live);
   set_bits(bytes, file_bit, 1, !uniform);
}

/* An 8-bit literal starts one bit below the register field and covers its
 * bank bit. The register-file and discard bits are clear, as is a per-source
 * descriptor bit beside the lifetime fields. Only zero extension is defined:
 * Metal selects another operand form from 256 up and subtracts negative
 * addends. */
static void
pack_integer_immediate(uint8_t *bytes, uint32_t value, unsigned value_bit,
                       unsigned discard_bit, unsigned file_bit,
                       unsigned descriptor_bit)
{
   assert(value <= UINT8_MAX);
   set_bits(bytes, value_bit - 1, 8, value);
   set_bits(bytes, value_bit + 7, 1, 0);
   set_bits(bytes, discard_bit, 1, 0);
   set_bits(bytes, file_bit, 1, 0);
   set_bits(bytes, descriptor_bit, 1, 0);
}

/* Compare operand B literal (Metal's encodings of our own compares): the
 * uniform-index byte holds a minifloat, or 0x80 | integer bits 1..6. Bit 20
 * holds the float sign or integer bit 7; bit 4 of the condition byte holds
 * the fourth mantissa bit or integer bit 0. */
static bool
pack_compare_literal(uint8_t *bytes, const struct agx_apple9_vir_instr *I,
                     uint32_t value, unsigned condition_bit, unsigned file_bit)
{
   if (agx_apple9_compare_is_float(I)) {
      uint8_t encoded;
      bool low;
      if (!agx_apple9_encode_float_immediate_wide(value, &encoded, &low))
         return false;
      bytes[3] = encoded;
      set_bits(bytes, 20, 1, value >> 31);
      set_bits(bytes, condition_bit, 1, low);
   } else {
      if (value > UINT8_MAX)
         return false;
      bytes[3] = 0x80 | (((value >> 1) & 0x3f) << 1);
      set_bits(bytes, 20, 1, value >> 7);
      set_bits(bytes, condition_bit, 1, value & 1);
   }
   set_bits(bytes, file_bit, 1, 1);
   set_bits(bytes, file_bit + 1, 1, 0);
   return true;
}

/* A register operand read as a 16-bit half (Metal's encodings of our own
 * kernels): the register field holds a half-register index, so the bit
 * below the register number selects the high half; the per-source width bit
 * clears, and an integer sign-extension bit may be set. */
static bool
pack_half_source(uint8_t *bytes, struct a9_src src, unsigned hi_bit,
                 unsigned width_bit, unsigned sext_bit)
{
   if (!src.half)
      return !src.hi && !src.sext;
   if (a9_src_is_inline(src))
      return false;
   set_bits(bytes, hi_bit, 1, src.hi);
   set_bits(bytes, width_bit, 1, 0);
   if (sext_bit != ~0u)
      set_bits(bytes, sext_bit, 1, src.sext);
   return true;
}

/* Load and store share byte addressing but place the fields two bits apart. */
static bool
pack_memory_address(const struct agx_apple9_vir_instr *I,
                    struct agx_apple9_packed_instruction *packed)
{
   /* T8132 validates shifts through four. The larger-field probe failed,
    * so larger scales remain explicit ALU expressions. */
   if (I->u.mem.index_shift > 4)
      return false;
   unsigned base = I->op == AGX_APPLE9_VIR_DEVICE_LOAD ? 75 : 73;
   set_bits(packed->bytes, base + 2, 16, (uint16_t)I->u.mem.offset);
   set_bits(packed->bytes, base + 22, 3,
            I->u.mem.index_shift == 4 ? 0 : I->u.mem.index_shift + 1);
   return true;
}

static bool
pack_linear_int_srcs(uint8_t *bytes, const struct agx_apple9_vir_instr *I,
                     const uint32_t *source, uint8_t live, uint8_t cache,
                     unsigned arity, unsigned disc_base, unsigned file_base,
                     unsigned width_base, unsigned width_stride,
                     unsigned sext_base, unsigned sext_stride,
                     bool sext_only_s0, bool allow_half)
{
   for (unsigned s = 0; s < arity; ++s) {
      const struct a9_src src = I->srcs[s];
      unsigned bit = BITFIELD_BIT(s);
      if (src.kind == A9_LOC_IMM) {
         pack_integer_immediate(bytes, source[s], 42 + 9 * s, disc_base + s,
                                file_base + 2 * s, width_base + width_stride * s);
      } else {
         pack_integer_source(bytes, source[s], src.kind == A9_LOC_UNIFORM,
                             live & bit, cache & bit, 42 + 9 * s, disc_base + s,
                             file_base + 2 * s);
         if (!allow_half)
            continue;
         unsigned sext_bit = (sext_only_s0 && s > 0) ? ~0u : (sext_base + sext_stride * s);
         if (I->saturate && !src.half) {
            if (src.hi)
               return false;
            if (src.sext && sext_bit != ~0u)
               set_bits(bytes, sext_bit, 1, 1);
         } else if (!pack_half_source(bytes, src, 41 + 9 * s,
                                      width_base + width_stride * s, sext_bit)) {
            return false;
         }
      }
   }
   return true;
}

static bool
pack_iadd(const struct agx_apple9_vir_instr *I,
          struct agx_apple9_packed_instruction *packed)
{
   uint32_t source[3];
   uint8_t live, cache;
   if (!a9_dst_is_gpr(I->dst) || I->dst.value >= AGX_APPLE9_GPR_COUNT ||
       I->immediate > 4 || !apple9_pack_alu_srcs(I, 2, source, &live, &cache))
      return false;
   if (I->immediate &&
       (I->saturate || I->srcs[1].kind == A9_LOC_IMM ||
        I->srcs[0].half || I->srcs[1].half))
      return false;
   if (I->dst.half && (I->saturate || I->immediate))
      return false;
   uint8_t bytes[10] = {I->op == AGX_APPLE9_VIR_ISUB ? 0x1f : 0x9f, 0x01, 0x54,
                        0, 0x02, 0, 0, I->saturate ? 0xe8 : 0xa8, 0x17, 0x05};
   set_bits(bytes, 25, 7, I->dst.value);
   if (I->dst.half) {
      set_bits(bytes, 24, 1, I->dst.hi);
      set_bits(bytes, 59, 2, 0);
   }
   set_bits(bytes, 32, 1, I->dst.cache);
   if (!pack_linear_int_srcs(bytes, I, source, live, cache, 2, 65, 72, 61, 2, 73, 2, false, true))
      return false;
   if (I->immediate) {
      set_bits(bytes, 64, 1, 0);
      set_bits(bytes, 62, 1, I->immediate & 1);
      set_bits(bytes, 76, 1, (I->immediate >> 1) & 1);
   }
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_imad(const struct agx_apple9_vir_instr *I,
          struct agx_apple9_packed_instruction *packed)
{
   uint32_t source[3];
   uint8_t live, cache;
   if (!a9_dst_is_gpr(I->dst) || I->dst.value >= AGX_APPLE9_GPR_COUNT ||
       I->immediate || !apple9_pack_alu_srcs(I, 3, source, &live, &cache) ||
       I->srcs[0].kind == A9_LOC_IMM || I->srcs[1].sext || I->srcs[2].sext)
      return false;
   uint8_t bytes[12] = {0x9f, 0, 0x54, 0, 0x02, 0, 0, 0, 0xd0, 0x2f, 0x2a, 0};
   set_bits(bytes, 25, 7, I->dst.value);
   set_bits(bytes, 32, 1, I->dst.cache);
   if (!pack_linear_int_srcs(bytes, I, source, live, cache, 3, 73, 81, 70, 1, 82, 0, true, true))
      return false;
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_mul_wide(const struct agx_apple9_vir_instr *I,
              struct agx_apple9_packed_instruction *packed)
{
   uint32_t source[3];
   uint8_t live, cache;
   if (!a9_dst_is_gpr(I->dst) || I->dst.comps != 2 || I->immediate > 1 ||
       !apple9_pack_alu_srcs(I, 2, source, &live, &cache))
      return false;
   unsigned dst = I->dst.value;
   if (dst + 1 >= AGX_APPLE9_GPR_COUNT ||
        I->srcs[0].kind == A9_LOC_IMM ||
       (I->immediate && I->srcs[1].kind == A9_LOC_IMM))
      return false;
   uint8_t bytes[12] = {0x9f, 0, 0x54, 0, 0x02, 0, 0, 0,
                        0xe0, 0x26, I->immediate ? 0x1e : 0x0a, 0};
   set_bits(bytes, 25, 7, dst);
   set_bits(bytes, 32, 1, I->dst.cache);
   pack_linear_int_srcs(bytes, I, source, live, cache, 2, 73, 81, 70, 1, 0, 0, false, false);
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

/* Uniform index bits overlap GPR lifetime fields. Pack the selected file last. */
static void
pack_binary_uniforms(uint8_t *bytes, const struct agx_apple9_vir_instr *I,
                     const uint32_t source[3], bool half)
{
   for (unsigned s = 0; s < 2; ++s) {
      if (I->srcs[s].kind != A9_LOC_UNIFORM)
         continue;
      set_bits(bytes, 8 + 16 * s, 1, !half);
      a9_scat2_uniform(bytes, s, source[s]);
   }
}

/* Compact 4-byte in-place FMA/HFMA (dst == one source, all GPRs < 64). */
static bool
try_pack_fma4(unsigned dst, bool dst_hi, unsigned s0, bool s0_hi,
              unsigned s1, bool s1_hi, unsigned s2, bool s2_hi,
              uint8_t live, uint8_t cache, bool is_half,
              struct agx_apple9_packed_instruction *packed,
              enum agx_apple9_dependency_layout *packed_layout)
{
   if (dst >= 64 || s0 >= 64 || s1 >= 64 || s2 >= 64)
      return false;
   if (!is_half && (dst_hi || s0_hi || s1_hi || s2_hi))
      return false;
   const unsigned dh = a9_hreg(dst, dst_hi);
   const unsigned h0 = a9_hreg(s0, s0_hi);
   const unsigned h1 = a9_hreg(s1, s1_hi);
   const unsigned h2 = a9_hreg(s2, s2_hi);
   unsigned fma_op = 0, src_a = 0, src_b = 0;
   bool hi_a = false, hi_b = false;
   bool live_a = false, live_b = false;
   bool cache_a = false, cache_b = false;
   if (dh == h2 && h0 != dh && h1 != dh) {
      fma_op = 2; src_a = s0; src_b = s1; hi_a = s0_hi; hi_b = s1_hi;
      live_a = !!(live & 1u); live_b = !!(live & 2u);
      cache_a = !!(cache & 1u); cache_b = !!(cache & 2u);
   } else if (dh == h1 && h0 != dh && h2 != dh) {
      fma_op = 3; src_a = s0; src_b = s2; hi_a = s0_hi; hi_b = s2_hi;
      live_a = !!(live & 1u); live_b = !!(live & 4u);
      cache_a = !!(cache & 1u); cache_b = !!(cache & 4u);
   } else if (dh == h0 && h1 != dh && h2 != dh) {
      fma_op = 3; src_a = s1; src_b = s2; hi_a = s1_hi; hi_b = s2_hi;
      live_a = !!(live & 2u); live_b = !!(live & 4u);
      cache_a = !!(cache & 2u); cache_b = !!(cache & 4u);
   } else {
      return false;
   }
   if (src_a == src_b) {
      live_a = live_b = live_a || live_b;
      cache_a = cache_b = cache_a || cache_b;
   }
   uint8_t compact_bytes[4];
   if (!agx_apple9_encode_fma4(compact_bytes, dst, src_a, src_b, fma_op,
                               is_half, dst_hi, hi_a, hi_b, true,
                               live_a && cache_a, !live_a,
                               live_b && cache_b, !live_b))
      return false;
   packed_init(packed, compact_bytes, sizeof(compact_bytes));
   *packed_layout = AGX_APPLE9_DEPENDENCY_NONE;
   return true;
}

static bool
apple9_pack_alu_srcs_max(const struct agx_apple9_vir_instr *I,
                         unsigned arity, unsigned max_gprs,
                         uint32_t *values, uint8_t *live, uint8_t *cache)
{
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)I->op);
   if (!info || I->nr_srcs != arity)
      return false;
   *live = 0;
   if (cache)
      *cache = 0;
   for (unsigned s = 0; s < arity; ++s) {
      const unsigned bit = BITFIELD_BIT(s);
      const struct a9_src src = a9_src_at(I, s);
      if (src.kind == A9_LOC_UNIFORM) {
         if (!agx_apple9_instr_admits_inline_alu(I) ||
             !(info->inline_uniform_mask & bit) ||
             src.value >= AGX_APPLE9_UNIFORM_COUNT)
            return false;
         values[s] = src.value;
      } else if (src.kind == A9_LOC_IMM) {
         if (!agx_apple9_instr_admits_inline_alu(I) ||
             !(info->inline_immediate_mask & bit) ||
             !agx_apple9_instr_immediate_encodable(I, s, src.value))
            return false;
         values[s] = src.value;
      } else if (src.kind == A9_LOC_GPR) {
         const unsigned r = src.value;
         if (r >= max_gprs)
            return false;
         values[s] = r;
         if (!src.kill) {
            *live |= bit;
            if (cache && src.cache)
               *cache |= bit;
         }
      } else {
         return false;
      }
   }
   return true;
}

static bool
pack_fma_common(const struct agx_apple9_vir_instr *I,
                bool is_half, unsigned max_gprs,
                struct agx_apple9_packed_instruction *packed,
                enum agx_apple9_dependency_layout *packed_layout)
{
   uint32_t source[3];
   uint8_t live, cache;
   if (I->immediate || !a9_dst_is_gpr(I->dst) ||
       (!is_half && (I->dst.half || I->dst.hi)) ||
       !apple9_pack_alu_srcs_max(I, 3, max_gprs, source, &live, &cache) ||
       I->srcs[0].kind == A9_LOC_IMM)
      return false;

   unsigned dst = I->dst.value;
   if (dst >= max_gprs)
      return false;
   unsigned inline_mask = 0, abs_mask = 0, neg_mask = 0;
   unsigned half_mask = 0, hi_mask = 0, sext_mask = 0;
   for (unsigned s = 0; s < 3; ++s) {
      unsigned bit = BITFIELD_BIT(s);
      if (a9_src_is_inline(I->srcs[s])) inline_mask |= bit;
      if (I->srcs[s].abs) abs_mask |= bit;
      if (I->srcs[s].neg) neg_mask |= bit;
      if (I->srcs[s].half) half_mask |= bit;
      if (I->srcs[s].hi) hi_mask |= bit;
      if (I->srcs[s].sext) sext_mask |= bit;
   }
   unsigned g[3] = {
      (inline_mask & 1) ? 0 : source[0],
      (inline_mask & 2) ? 0 : source[1],
      (inline_mask & 4) ? 0 : source[2],
   };
   const enum a9_fma_form form = a9_select_fma_form(I);
   bool extended = form == A9_FMA_FORM_EXTENDED;
   bool wide_mask = form == A9_FMA_FORM_WIDE_MASK;
   if (form == A9_FMA_FORM_COMPACT4 &&
       try_pack_fma4(dst, I->dst.hi, g[0], I->srcs[0].hi,
                     g[1], I->srcs[1].hi, g[2], I->srcs[2].hi,
                     live, cache, is_half, packed, packed_layout))
      return true;

   bool compact = form == A9_FMA_FORM_COMPACT6;

   uint8_t bytes[12] = {is_half ? 0x00 : 0x09, is_half ? 0x00 : 0x01, 0x1e,
                        is_half ? 0x00 : 0x05, 0x81, is_half ? 0x00 : 0x08,
                        is_half ? 0x00 : 0x02, 0};
   if (!is_half || I->dst.cache)
      set_bits(bytes, 21, 1, 1);
   a9_scat4_dst(bytes, dst);
   for (unsigned s = 0; s < 3; ++s) {
      if (!(inline_mask & BITFIELD_BIT(s)))
         a9_scat4_gpr(bytes, s, g[s], live & BITFIELD_BIT(s), cache & BITFIELD_BIT(s));
   }
   for (unsigned s = 0; s < 3; ++s) {
      if (I->srcs[s].kind == A9_LOC_UNIFORM) {
         a9_scat4_uniform(bytes, s, source[s]);
      } else if (s >= 1 && I->srcs[s].kind == A9_LOC_IMM) {
         uint8_t encoded;
         bool low = false;
         bool wide_imm = is_half || s == 2;
         if (wide_imm ? !agx_apple9_encode_float_immediate_wide(source[s], &encoded, &low)
                      : !agx_apple9_encode_float_immediate(source[s], &encoded))
            return false;
         unsigned disc_val = 0;
         if (is_half) {
            if (!I->srcs[s].abs)
               disc_val = (source[s] >> 31) ^ ((neg_mask >> s) & 1);
            neg_mask &= ~BITFIELD_BIT(s);
         } else if (!I->srcs[s].abs) {
            neg_mask ^= (source[s] >> 31) << s;
         }
         a9_scat4_imm_byte(bytes, s,
                           wide_imm ? (uint8_t)((encoded & ~1u) | low) : encoded,
                           disc_val);
      }
   }
   set_bits(bytes, 35, 1, !!(abs_mask & 4));
   set_bits(bytes, 36, 1, !!(neg_mask & 4));
   set_bits(bytes, 59, 1, !!(neg_mask & 1) ^ !!(neg_mask & 2));
   if (is_half) {
      set_bits(bytes, 3, 1, I->dst.hi);
      if (I->srcs[0].kind == A9_LOC_GPR)
         set_bits(bytes, 8, 1, I->srcs[0].hi);
      if (I->srcs[1].kind == A9_LOC_GPR)
         set_bits(bytes, 24, 1, I->srcs[1].hi);
      if (I->srcs[2].kind == A9_LOC_GPR)
         set_bits(bytes, 40, 1, I->srcs[2].hi);
   } else if (half_mask) {
      if (sext_mask || (hi_mask & ~half_mask) ||
          (half_mask & inline_mask) || compact)
         return false;
      if (half_mask & 1) {
         set_bits(bytes, 8, 1, 0);
         set_bits(bytes, 51, 1, !!(hi_mask & 1));
      }
      if (half_mask & 2) {
         set_bits(bytes, 24, 1, 0);
         set_bits(bytes, 52, 1, !!(hi_mask & 2));
      }
      if (half_mask & 4) {
         set_bits(bytes, 49, 1, 0);
         set_bits(bytes, 40, 1, !!(hi_mask & 4));
      }
   }
   if (compact) {
      set_bits(bytes, 32, 2, 0);
      set_bits(bytes, 37, 1, !!(inline_mask & 2));
      if (I->srcs[1].kind == A9_LOC_UNIFORM)
         set_bits(bytes, 38, 1, (source[1] >> 7) & 1);
      *packed_layout = AGX_APPLE9_DEPENDENCY_NONE;
   } else if (extended) {
      set_bits(bytes, 32, 2, 3);
      set_bits(bytes, 80, 2, abs_mask & 3);
      *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79;
   } else if (wide_mask) {
      set_bits(bytes, 32, 2, 2);
      *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79;
   } else {
      *packed_layout = AGX_APPLE9_DEPENDENCY_INDEX_61_63;
   }
   if (I->saturate)
      set_bits(bytes, 73, 1, 1);
   packed_init(packed, bytes, compact ? 6 : extended ? 12 : wide_mask ? 10 : 8);
   return true;
}

static bool
pack_bf2_part(const struct agx_apple9_vir_instr *I, unsigned max_gprs,
              struct agx_apple9_packed_instruction *packed,
              enum agx_apple9_dependency_layout *packed_layout)
{
   uint32_t source[3];
   uint8_t live, cache;
   if (!a9_dst_is_gpr(I->dst) || I->dst.value >= max_gprs ||
       I->immediate > AGX_APPLE9_BF2_MUL || I->saturate ||
       !apple9_pack_alu_srcs_max(I, 2, max_gprs, source, &live, &cache))
      return false;
   for (unsigned s = 0; s < 2; ++s) {
      if (!a9_src_is_gpr(I->srcs[s]) || I->srcs[s].abs || I->srcs[s].neg ||
          I->srcs[s].half || I->srcs[s].hi || I->srcs[s].sext)
         return false;
   }
   /* 8B native bfloat16 2-src ALU (fadd/fsub/fmul .bfloat):
    * b0[3]=0 (16b dst), b1[0]=0 & b3[0]=0 (16b srcs), b4=0x01 (8B),
    * b6=0xc0 & b7[0]=1 (dst/src0/src1 bfloat16), b5[3]=neg1 (fsub). */
   uint8_t bytes[8] = {0x01, 0x00, 0x1c, 0x00, 0x01, 0x00, 0xc0, 0x01};
   if (I->dst.cache)
      set_bits(bytes, 21, 1, 1);
   if (I->immediate == AGX_APPLE9_BF2_MUL)
      set_bits(bytes, 16, 3, 5);
   else if (I->immediate == AGX_APPLE9_BF2_SUB)
      set_bits(bytes, 43, 1, 1);
   if (!a9_scat2_regs(bytes, I->dst.value, source[0], source[1], live, cache,
                      max_gprs, max_gprs))
      return false;
   *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63;
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_bffma_part(const struct agx_apple9_vir_instr *I, unsigned max_gprs,
                struct agx_apple9_packed_instruction *packed,
                enum agx_apple9_dependency_layout *packed_layout)
{
   uint32_t source[3];
   uint8_t live, cache;
   if (!a9_dst_is_gpr(I->dst) || I->dst.value >= max_gprs ||
       I->immediate || I->saturate ||
       !apple9_pack_alu_srcs_max(I, 3, max_gprs, source, &live, &cache))
      return false;
   for (unsigned s = 0; s < 3; ++s) {
      if (!a9_src_is_gpr(I->srcs[s]) || I->srcs[s].abs || I->srcs[s].neg ||
          I->srcs[s].half || I->srcs[s].hi || I->srcs[s].sext)
         return false;
   }
   /* 10B native bfloat16 FMA (ffma .bfloat):
    * b0[3]=0 (16b dst), b1[0]=0 & b3[0]=0 & b6[1]=0 (16b srcs),
    * b4=0x86 (10B + src2_bf@34 + disc2@39), b8=0xc0 & b9[0]=1 (dst/src0/src1 bf). */
   uint8_t bytes[10] = {0x01, 0x00, 0x1e, 0x00, 0x86,
                        0x00, 0x00, 0x00, 0xc0, 0x01};
   if (I->dst.cache)
      set_bits(bytes, 21, 1, 1);
   a9_scat4_dst(bytes, I->dst.value);
   for (unsigned s = 0; s < 3; ++s)
      a9_scat4_gpr(bytes, s, source[s], live & BITFIELD_BIT(s), cache & BITFIELD_BIT(s));
   *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79;
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_half_alu(const struct agx_apple9_vir_instr *I, unsigned max_gprs,
              struct agx_apple9_packed_instruction *packed,
              enum agx_apple9_dependency_layout *packed_layout)
{
   if (I->op == AGX_APPLE9_VIR_HFMA)
      return pack_fma_common(I, true, max_gprs, packed, packed_layout);
   bool mixed = I->op == AGX_APPLE9_VIR_HMUL_MIXED;
   uint32_t source[3];
   uint8_t live, cache;
   if (I->immediate || !a9_dst_is_gpr(I->dst) ||
       I->dst.value >= max_gprs ||
       !apple9_pack_alu_srcs_max(I, 2, max_gprs, source, &live, &cache) ||
       I->srcs[0].kind == A9_LOC_IMM || I->srcs[1].kind == A9_LOC_IMM)
      return false;
   unsigned abs_mask = (I->srcs[0].abs ? 1u : 0u) | (I->srcs[1].abs ? 2u : 0u);
   unsigned neg_mask = (I->srcs[0].neg ? 1u : 0u) | (I->srcs[1].neg ? 2u : 0u);
   if (mixed && (a9_src_is_inline(I->srcs[0]) || a9_src_is_inline(I->srcs[1]) ||
                 I->srcs[0].half || I->srcs[0].hi || abs_mask || neg_mask))
      return false;

   uint8_t bytes[12] = {0, 0, (I->op == AGX_APPLE9_VIR_HMUL || mixed) ? 0x1d : 0x1c, 0};
   if (I->dst.cache)
      set_bits(bytes, 21, 1, 1);
   if (mixed) {
      set_bits(bytes, 0, 1, 1);
      set_bits(bytes, 8, 1, 1);
      set_bits(bytes, 34, 1, I->dst.hi);
   } else {
      set_bits(bytes, 3, 1, I->dst.hi);
   }
   a9_scat2_dst(bytes, I->dst.value);
   for (unsigned s = 0; s < 2; ++s) {
      if (I->srcs[s].kind != A9_LOC_UNIFORM) {
         a9_scat2_gpr(bytes, s, source[s], live & BITFIELD_BIT(s), cache & BITFIELD_BIT(s));
         if (mixed) {
            if (s == 1)
               set_bits(bytes, 36, 1, I->srcs[1].hi);
         } else {
            set_bits(bytes, s ? 24 : 8, 1, I->srcs[s].hi);
         }
      }
   }
   pack_binary_uniforms(bytes, I, source, true);
   if ((I->op == AGX_APPLE9_VIR_HSUB) ^ !!(neg_mask & 2))
      set_bits(bytes, 43, 1, 1);
   unsigned length = 6;
   if (a9_select_half_alu_form(I) == A9_HALF_ALU_FORM_EXTENDED) {
      set_bits(bytes, 32, 2, abs_mask ? 2 : 1);
      set_bits(bytes, 49, 1, neg_mask & 1);
      set_bits(bytes, 57, 1, I->saturate);
      if (abs_mask)
         set_bits(bytes, 64, 2, abs_mask);
      *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63;
      length = abs_mask ? 10 : 8;
   }
   packed_init(packed, bytes, length);
   return true;
}

static bool
pack_float2(const struct agx_apple9_vir_instr *instruction, unsigned max_gprs,
            struct agx_apple9_packed_instruction *packed,
            enum agx_apple9_dependency_layout *packed_layout)
{
   const bool is_project = instruction->op == AGX_APPLE9_VIR_FMUL_PROJECT;
   const bool is_export = a9_dst_is_pub(instruction->dst);
   if (is_project ? !a9_dst_is_gpr(instruction->dst)
                  : !a9_dst_is_phys(instruction->dst))
      return false;
   uint32_t src[3];
   uint8_t live, cache;
   if (!apple9_pack_alu_srcs_max(instruction, 2, max_gprs, src, &live, &cache) ||
       instruction->srcs[0].kind == A9_LOC_IMM ||
       instruction->srcs[1].kind == A9_LOC_IMM)
      return false;
   const unsigned abs_mask =
      (instruction->srcs[0].abs ? 1u : 0u) | (instruction->srcs[1].abs ? 2u : 0u);
   const unsigned neg_mask =
      (instruction->srcs[0].neg ? 1u : 0u) | (instruction->srcs[1].neg ? 2u : 0u);
   if ((is_project || is_export) && (abs_mask || neg_mask))
      return false;
   uint8_t bytes[12] = {0x09, 0x05, 0x1c, 0x01, 0x00, 0x00};
   if (instruction->op == AGX_APPLE9_VIR_FMUL || is_project)
      set_bits(bytes, 16, 3, is_project ? 7 : 5);
   else
      set_bits(bytes, 16, 3, 4);
   if ((instruction->op == AGX_APPLE9_VIR_FSUB) ^ !!(neg_mask & 2))
      set_bits(bytes, 43, 1, 1);

   const unsigned dst = instruction->dst.value;
   const unsigned s0 = instruction->srcs[0].kind == A9_LOC_UNIFORM ? 0u : src[0];
   const unsigned s1 = instruction->srcs[1].kind == A9_LOC_UNIFORM ? 0u : src[1];
   set_bits(bytes, 21, 1, 1);
   if (!a9_scat2_regs(bytes, dst, s0, s1, live, cache,
                      is_export ? AGX_APPLE9_PUBLICATION_COUNT : max_gprs,
                      max_gprs))
      return false;
   pack_binary_uniforms(bytes, instruction, src, false);
   /* An FP16 source converted on read (Metal's encodings of our own
    * kernels): the width bit (8 for A, 24 for B) clears and bit 35 or 36
    * selects the high half, which the four-byte form cannot name. */
   if (instruction->srcs[0].half || instruction->srcs[1].half) {
      if (is_project || is_export ||
          instruction->srcs[0].sext || instruction->srcs[1].sext)
         return false;
      for (unsigned s = 0; s < 2; ++s) {
         if (!instruction->srcs[s].half)
            continue;
         if (instruction->srcs[s].kind == A9_LOC_UNIFORM)
            return false;
         set_bits(bytes, s ? 24 : 8, 1, 0);
         set_bits(bytes, 35 + s, 1, instruction->srcs[s].hi);
      }
   }
   if (is_project) {
      if (instruction->immediate > AGX_APPLE9_MAX_VARYING_COMPONENTS)
         return false;
      bytes[5] = instruction->immediate;
      bytes[7] = (uint8_t)(((src[0] >> 6) & 1u) |
                           (((src[1] >> 6) & 1u) << 2) |
                           (((dst >> 6) & 1u) << 4));
      *packed_layout = AGX_APPLE9_DEPENDENCY_NONE;
      packed_init(packed, bytes, 8);
   } else if (is_export) {
      if (dst >= AGX_APPLE9_PUBLICATION_COUNT ||
          src[0] >= max_gprs || src[1] >= max_gprs)
         return false;
      bytes[4] |= 0x41;
      if (dst >= 128)
         set_bits(bytes, 50, 1, (dst >> 7) & 1);
      if (instruction->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      if (instruction->producer_scoreboard_slot)
         set_bits(bytes, 58, 3, instruction->producer_scoreboard_slot - 1);
      *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63;
      packed_init(packed, bytes, 8);
   } else {
      const enum a9_float2_form form = a9_select_float2_form(instruction);
      const bool has_abs = abs_mask != 0;
      unsigned length;
      if (form == A9_FLOAT2_FORM_COMPACT4) {
         set_bits(bytes, 18, 1, 0);
         length = 4;
         *packed_layout = AGX_APPLE9_DEPENDENCY_NONE;
      } else if (form == A9_FLOAT2_FORM_EXTENDED) {
         set_bits(bytes, 32, 2, has_abs ? 2 : 1);
         set_bits(bytes, 49, 1, neg_mask & 1);
         if (has_abs)
            set_bits(bytes, 64, 2, abs_mask);
         if (instruction->saturate)
            set_bits(bytes, 57, 1, 1);
         length = has_abs ? (instruction->op == AGX_APPLE9_VIR_FMUL ? 12 : 10) : 8;
         *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63;
      } else {
         length = 6;
         *packed_layout = AGX_APPLE9_DEPENDENCY_INDEX_45_47;
      }
      packed_init(packed, bytes, length);
   }
   return true;
}

uint16_t
agx_apple9_texture_mode(bool explicit_lod, bool gradient, bool bias,
                        unsigned dimension, bool shadow, bool min_lod)
{
   if (dimension >= AGX_APPLE9_TEXTURE_DIM_COUNT)
      return AGX_APPLE9_TEXTURE_MODE_INVALID;
   enum agx_apple9_texture_mode_kind kind =
      gradient       ? AGX_APPLE9_TEX_MODE_GRAD
      : !explicit_lod ? AGX_APPLE9_TEX_MODE_IMPLICIT
      : bias          ? AGX_APPLE9_TEX_MODE_BIAS
                      : AGX_APPLE9_TEX_MODE_EXPLICIT_LOD;
   return agx_apple9_texture_modes[kind][dimension][shadow][min_lod][0];
}

/* A texel offset selects the offset form of the sample mode word. The
 * pairs are generated from agx_apple9_isa.py (measured from our own MSL
 * compiled for G16, form by form, and array-offset-probe). */
bool
agx_apple9_texture_offset_mode(uint16_t mode, uint16_t *offset_mode)
{
   for (unsigned m = 0; m < AGX_APPLE9_TEXTURE_OFFSET_PAIR_COUNT; ++m) {
      if (agx_apple9_texture_offset_pairs[m].mode == mode) {
         if (offset_mode)
            *offset_mode = agx_apple9_texture_offset_pairs[m].offset_mode;
         return true;
      }
   }
   return false;
}

static bool
pack_logic_extended(const struct agx_apple9_vir_instr *I,
                    struct agx_apple9_packed_instruction *packed,
                    enum agx_apple9_dependency_layout *packed_layout)
{
   uint32_t source[3];
   uint8_t live, cache;
   bool is_export = a9_dst_is_pub(I->dst);
   const bool half_dst = I->dst.half;
   if (!a9_dst_is_phys(I->dst) ||
       !apple9_pack_alu_srcs(I, 2, source, &live, &cache) ||
       I->srcs[0].kind == A9_LOC_IMM ||
       (a9_src_is_inline(I->srcs[0]) && a9_src_is_inline(I->srcs[1])))
      return false;
   if (!half_dst &&
       (I->dst.hi || I->srcs[0].half || I->srcs[0].hi ||
        I->srcs[1].half || I->srcs[1].hi))
      return false;
   if (half_dst &&
       (is_export || I->srcs[0].kind == A9_LOC_UNIFORM ||
        I->srcs[1].kind == A9_LOC_UNIFORM))
      return false;
   const unsigned dst = I->dst.value;
   if (is_export &&
       (dst >= AGX_APPLE9_PUBLICATION_COUNT ||
        source[0] >= AGX_APPLE9_GPR_COUNT || source[1] >= AGX_APPLE9_GPR_COUNT))
      return false;

   static const uint8_t op_cfg[4][3] = {
      {0x1f, 0x00, 0x00}, /* IAND */
      {0x1e, 0x02, 0x00}, /* IANDN */
      {0x1f, 0x02, 0x08}, /* IOR */
      {0x1e, 0x02, 0x08}, /* IXOR */
   };
   unsigned idx = I->op == AGX_APPLE9_VIR_IAND ? 0
                : I->op == AGX_APPLE9_VIR_IANDN ? 1
                : I->op == AGX_APPLE9_VIR_IOR ? 2 : 3;
   uint8_t bytes[10] = {0x0b, 0x05, op_cfg[idx][0], 0x01, op_cfg[idx][1],
                        op_cfg[idx][2], 0, 0, 0, 0};

   const bool s0_inline = a9_src_is_inline(I->srcs[0]);
   const bool s1_inline = a9_src_is_inline(I->srcs[1]);
   if (!s0_inline && !s1_inline && source[0] == source[1]) {
      if (live & 3u)
         live |= 3u;
      if (cache & 3u)
         cache |= 3u;
   }
   if (live & 2u)
      set_bits(bytes, 21, 1, 1);
   if (!a9_scat2_regs(bytes, dst, s0_inline ? 0 : source[0],
                      s1_inline ? 0 : source[1], live, cache,
                      is_export ? AGX_APPLE9_PUBLICATION_COUNT : AGX_APPLE9_GPR_COUNT,
                      AGX_APPLE9_GPR_COUNT))
      return false;
   if (is_export) {
      bytes[4] |= 0x40;
      if (dst >= 128)
         set_bits(bytes, 50, 1, (dst >> 7) & 1);
      set_bits(bytes, 21, 1, 1);
      if (I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      if (I->producer_scoreboard_slot)
         set_bits(bytes, 58, 3, I->producer_scoreboard_slot - 1);
   }
   pack_binary_uniforms(bytes, I, source, false);
   if (I->srcs[1].kind == A9_LOC_IMM) {
      assert(source[1] <= UINT8_MAX);
      set_bits(bytes, 21, 1, 0);
      a9_scat2_imm_u8(bytes, source[1], true);
   }
   if (half_dst) {
      set_bits(bytes, 3, 1, 0);
      set_bits(bytes, 8, 1, 0);
      set_bits(bytes, 34, 1, I->dst.hi);
      set_bits(bytes, 35, 1, I->srcs[0].hi);
      if (!s1_inline) {
         set_bits(bytes, 24, 1, 0);
         set_bits(bytes, 36, 1, I->srcs[1].hi);
      }
   }
   *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63;
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_logic(const struct agx_apple9_vir_instr *I,
           struct agx_apple9_packed_instruction *packed,
           enum agx_apple9_dependency_layout *packed_layout)
{
   uint32_t source[3];
   uint8_t live, cache;
   bool is_export = a9_dst_is_pub(I->dst);
   const enum a9_logic_form form = a9_select_logic_form(I);
   if (form != A9_LOGIC_FORM_EXTENDED &&
       apple9_pack_alu_srcs(I, 2, source, &live, &cache)) {
      const unsigned dst = I->dst.value;
      if (form == A9_LOGIC_FORM_MOV4) {
         if (!I->dst.half &&
             (I->dst.hi || I->srcs[0].half || I->srcs[0].hi ||
              I->srcs[1].half || I->srcs[1].hi))
            return false;
         const bool src_live = !!(live & 3u);
         const bool src_cache = src_live && !!(cache & 3u);
         uint8_t compact_bytes[4];
         const bool ok = I->dst.half
            ? agx_apple9_encode_mov4_half(compact_bytes, dst, I->dst.hi,
                                          source[0], I->srcs[0].hi, false,
                                          false, src_cache, !src_live, 0)
            : agx_apple9_encode_mov4(compact_bytes, dst, source[0], false,
                                     is_export, false, is_export, src_cache,
                                     !src_live, 0);
         if (ok) {
            packed_init(packed, compact_bytes, sizeof(compact_bytes));
            *packed_layout = AGX_APPLE9_DEPENDENCY_INDEX_29_31;
            return true;
         }
      } else {
         if (I->dst.half || I->dst.hi ||
             I->srcs[0].half || I->srcs[0].hi ||
             I->srcs[1].half || I->srcs[1].hi)
            return false;
         const unsigned bitop = I->op == AGX_APPLE9_VIR_IAND ? 2u
                              : I->op == AGX_APPLE9_VIR_IXOR ? 3u : 4u;
         bool live0 = !!(live & 1u), live1 = !!(live & 2u);
         bool cache0 = live0 && !!(cache & 1u), cache1 = live1 && !!(cache & 2u);
         if (source[0] == source[1]) {
            live0 = live1 = live0 || live1;
            cache0 = cache1 = cache0 || cache1;
         }
         uint8_t compact_bytes[4];
         if (agx_apple9_encode_bitop4(compact_bytes, dst, source[0], source[1],
                                      bitop, true, cache0, !live0, cache1, !live1)) {
            packed_init(packed, compact_bytes, sizeof(compact_bytes));
            *packed_layout = AGX_APPLE9_DEPENDENCY_NONE;
            return true;
         }
      }
   }
   return pack_logic_extended(I, packed, packed_layout);
}

static bool
pack_uniform_store(const struct agx_apple9_vir_instr *I,
                   struct agx_apple9_packed_instruction *packed,
                   enum agx_apple9_dependency_layout *packed_layout)
{
   bool copy = I->u.uni.op == 0;
   bool add = I->u.uni.op == AGX_APPLE9_VIR_IADD ||
              I->u.uni.op == AGX_APPLE9_VIR_ISUB;
   bool mad = I->u.uni.op == AGX_APPLE9_VIR_IMAD;
   bool wide = I->u.uni.op == AGX_APPLE9_VIR_IMUL_WIDE;
   if ((!copy && !add && !mad && !wide) ||
       a9_dst_valid(I->dst) ||
       I->immediate >= AGX_APPLE9_UNIFORM_COUNT ||
       I->nr_srcs != (copy ? 1 : mad ? 3 : 2) ||
       (wide && ((I->immediate & 1) || I->immediate + 1 >= AGX_APPLE9_UNIFORM_COUNT)))
      return false;
   unsigned regs[3];
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (!a9_src_is_gpr(I->srcs[s]))
         return false;
      regs[s] = a9_src_at(I, s).value;
      if (regs[s] >= AGX_APPLE9_GPR_COUNT)
         return false;
   }
   if (a9_select_uniform_store_form(I) == A9_UNIFORM_STORE_FORM_MOV4) {
      const bool src_live = !I->srcs[0].kill;
      const bool src_cache = src_live && I->srcs[0].cache;
      uint8_t compact_bytes[4];
      if (agx_apple9_encode_mov4(compact_bytes, I->immediate, regs[0],
                                 false, true, false, false, src_cache,
                                 !src_live, 0)) {
         packed_init(packed, compact_bytes, sizeof(compact_bytes));
         *packed_layout = AGX_APPLE9_DEPENDENCY_INDEX_29_31;
         return true;
      }
   }
   uint8_t bytes[12] = {0x9f, 0x01, 0x54, 0, 0, 0, 0, 0xa8, 0x17, 0x05};
   if (mad || wide) {
      const uint8_t multiply[] = {0x9f, 0, 0x54, 0, 0, 0, 0, 0, 0xd0, 0x2f, 0x2a, 0};
      memcpy(bytes, multiply, sizeof(bytes));
      if (wide) {
         bytes[8] = 0xe0; bytes[9] = 0x26;
         bytes[10] = I->u.uni.is_signed ? 0x1e : 0x0a;
      }
   } else if (add && I->u.uni.op == AGX_APPLE9_VIR_ISUB) {
      bytes[0] = 0x1f;
   }
   /* COPY is IADD with an inline integer zero, not a read of GPR r0. */
   if (copy) {
      bytes[9] = 1;          /* Source B uses the alternative operand file. */
      set_bits(bytes, 66, 1, 0); /* Select an integer immediate, not a uniform. */
   }
   set_bits(bytes, 25, 8, I->immediate);
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      set_bits(bytes, 42 + 9 * s, 7, regs[s]);
      if (!I->srcs[s].kill) {
         set_bits(bytes, 49 + 9 * s, 1, I->srcs[s].cache);
         set_bits(bytes, (mad || wide ? 73 : 65) + s, 1, 0);
      }
   }
   packed_init(packed, bytes, mad || wide ? 12 : 10);
   return true;
}

static bool
pack_minmax(const struct agx_apple9_vir_instr *instruction, unsigned max_gprs,
            struct agx_apple9_packed_instruction *packed)
{
   uint32_t source[3];
   uint8_t live, cache;
   if (!a9_dst_is_gpr(instruction->dst) ||
       !apple9_pack_alu_srcs_max(instruction, 2, max_gprs, source, &live, &cache) ||
       instruction->srcs[0].kind == A9_LOC_IMM ||
       (a9_src_is_inline(instruction->srcs[0]) &&
        a9_src_is_inline(instruction->srcs[1])))
      return false;
   const struct agx_apple9_vir_opcode_info *info =
      &agx_apple9_vir_opcodes[instruction->op];
   const struct agx_apple9_minmax_desc *desc =
      &agx_apple9_minmax_table[info->family_index];
   bool half = !!(info->props & AGX_APPLE9_VIR_PROP_HALF_OP);
   bool floating = desc->floating;
   /* FP32 min/max takes a wide minifloat operand B; integer min/max takes
    * an 8-bit unsigned immediate (0..255). */
   if (instruction->srcs[1].kind == A9_LOC_IMM && instruction->srcs[1].neg)
      return false;
   if (instruction->srcs[0].abs || instruction->srcs[1].abs ||
       instruction->srcs[0].neg || (!floating && instruction->srcs[1].neg))
      return false;
   uint8_t select = desc->select;

   uint8_t bytes[6] = {0x02, 0x01, 0x1e, 0x05, select, 0x00};

   set_bits(bytes, 21, 1, 1);
   if (!a9_scat2_regs(bytes, instruction->dst.value,
                      a9_src_is_inline(instruction->srcs[0]) ? 0 : source[0],
                      a9_src_is_inline(instruction->srcs[1]) ? 0 : source[1],
                      live, cache, max_gprs, max_gprs))
      return false;
   if (instruction->srcs[1].neg) {
      set_bits(bytes, 18, 1, 0);
      set_bits(bytes, 43, 1, 1);
   }
   if (half) {
      set_bits(bytes, 3, 1, instruction->dst.hi);
      set_bits(bytes, 8, 1, 0);
      set_bits(bytes, 17, 1, 0);
      set_bits(bytes, 24, 1, 0);
      if (instruction->srcs[0].kind == A9_LOC_GPR)
         set_bits(bytes, 35, 1, instruction->srcs[0].hi);
      if (instruction->srcs[1].kind == A9_LOC_GPR)
         set_bits(bytes, 36, 1, instruction->srcs[1].hi);
   } else if (instruction->dst.half || instruction->dst.hi) {
      return false;
   }
   pack_binary_uniforms(bytes, instruction, source, half);
   if (instruction->srcs[1].kind == A9_LOC_IMM) {
      if (floating) {
         uint8_t encoded;
         bool low;
         if (!agx_apple9_encode_float_immediate_wide(source[1], &encoded, &low))
            return false;
         bytes[3] = encoded;
         set_bits(bytes, 18, 1, 0);
         set_bits(bytes, 20, 1, source[1] >> 31);
         set_bits(bytes, 36, 1, low);
         set_bits(bytes, 41, 1, 1);
         set_bits(bytes, 42, 1, 0);
      } else {
         if (source[1] > UINT8_MAX)
            return false;
         set_bits(bytes, 18, 1, 1);
         a9_scat2_imm_u8(bytes, source[1], false);
      }
   }
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_select(const struct agx_apple9_vir_instr *instruction, unsigned max_gprs,
            struct agx_apple9_packed_instruction *packed,
            enum agx_apple9_dependency_layout *packed_layout)
{
   bool half = instruction->half_op;
   uint32_t source[4];
   uint8_t live, cache;
   if (!a9_dst_is_gpr(instruction->dst) ||
       !apple9_pack_alu_srcs_max(instruction, 4, max_gprs, source, &live, &cache))
      return false;
   unsigned dst = instruction->dst.value;
   if (dst >= max_gprs)
      return false;
   unsigned abs_mask = 0, neg_mask = 0, imm_mask = 0;
   for (unsigned s = 0; s < 4; ++s) {
      unsigned bit = BITFIELD_BIT(s);
      if (instruction->srcs[s].abs) abs_mask |= bit;
      if (instruction->srcs[s].neg) neg_mask |= bit;
      if (instruction->srcs[s].kind == A9_LOC_IMM) imm_mask |= bit;
      if (s < 2 && (instruction->srcs[s].half || instruction->srcs[s].hi) && !half)
         return false;
      if (s >= 2 && (instruction->srcs[s].half || instruction->srcs[s].hi) &&
          !instruction->dst.half)
         return false;
   }
   bool extended =
      a9_select_select_form(instruction) == A9_SELECT_FORM_EXTENDED;
   if ((imm_mask & 1) ||
       ((imm_mask & 14) && half) ||
       ((abs_mask | neg_mask) & imm_mask) ||
       ((imm_mask & 12) && !instruction->select_float_immediates &&
        ((abs_mask | neg_mask) & 12)))
      return false;

   uint8_t bytes[14] = {0x02, 0x01, 0x1f, 0x01, 0x82,
                        0x00, 0x05, 0x00, 0x80, 0x00};

   const unsigned condition = instruction->immediate & 0xff;
   if ((abs_mask || neg_mask) &&
       condition != AGX_APPLE9_SELECT_FEQ && condition != AGX_APPLE9_SELECT_FGT &&
       condition != AGX_APPLE9_SELECT_FLT)
      return false;
   if (condition != AGX_APPLE9_SELECT_FEQ &&
       condition != AGX_APPLE9_SELECT_FGT &&
       condition != AGX_APPLE9_SELECT_FLT &&
       condition != AGX_APPLE9_SELECT_UGT &&
       condition != AGX_APPLE9_SELECT_ULT &&
       condition != AGX_APPLE9_SELECT_IGT && condition != AGX_APPLE9_SELECT_ILT)
      return false;

   bytes[6] = condition;
   if (instruction->immediate & AGX_APPLE9_SELECT_EQUALITY)
      bytes[4] |= 0x04;

   a9_scat4_dst(bytes, dst);
   for (unsigned s = 0; s < 4; ++s)
      a9_scat4_gpr(bytes, s, source[s], live & BITFIELD_BIT(s), cache & BITFIELD_BIT(s));
   for (unsigned s = 0; s < 4; ++s) {
      if (instruction->srcs[s].kind == A9_LOC_UNIFORM) {
         a9_scat4_uniform(bytes, s, source[s]);
      } else if (s == 1 && instruction->srcs[1].kind == A9_LOC_IMM) {
         set_bits(bytes, 31, 1, 1);
         if (!pack_compare_literal(bytes, instruction, source[1], 52, 57))
            return false;
      } else if (instruction->srcs[s].kind == A9_LOC_IMM) {
         if (instruction->select_float_immediates) {
            uint8_t encoded;
            bool low;
            if (!agx_apple9_encode_float_immediate_wide(source[s], &encoded, &low))
               return false;
            a9_scat4_imm_byte(bytes, s, (encoded & ~1u) | (uint8_t)low,
                              source[s] >> 31);
         } else {
            assert(source[s] <= UINT8_MAX);
            a9_scat4_imm_byte(bytes, s,
                              0x80u | (((source[s] >> 1) & 0x3fu) << 1) |
                              (source[s] & 1u), source[s] >> 7);
         }
      }
   }
   if (extended) {
      set_bits(bytes, 32, 2, 3);
      set_bits(bytes, 96, 2, abs_mask & 3);
   }
   if (((abs_mask | neg_mask) & 12) ||
       (instruction->select_float_immediates && (imm_mask & 12)))
      set_bits(bytes, 18, 1, 0);
   set_bits(bytes, 35, 1, !!(abs_mask & 4));
   set_bits(bytes, 36, 1, !!(neg_mask & 4));
   set_bits(bytes, 67, 1, !!(abs_mask & 8));
   set_bits(bytes, 68, 1, !!(neg_mask & 8));
   set_bits(bytes, 59, 1, !!(neg_mask & 2));
   set_bits(bytes, 65, 1, !!(neg_mask & 1));
   if (half) {
      if (abs_mask || neg_mask)
         return false;
      /* HALF_COMPARE_SELECT narrows the FP16 compare inputs (bits 8 & 24);
       * compare high-half bits live at bits 51 (src0) and 52 (src1). */
      set_bits(bytes, 8, 1, 0);
      set_bits(bytes, 24, 1, 0);
      if (instruction->srcs[0].kind == A9_LOC_GPR)
         set_bits(bytes, 51, 1, instruction->srcs[0].hi);
      if (instruction->srcs[1].kind == A9_LOC_GPR)
         set_bits(bytes, 52, 1, instruction->srcs[1].hi);
   }
   if (instruction->dst.half) {
      /* 16-bit result and select arms (Ds = bit 17 = 0) are orthogonal to
       * compare width (half_op): dst_hi @ bit 3, src2_hi @ 40, src3_hi @ 72. */
      set_bits(bytes, 17, 1, 0);
      set_bits(bytes, 3, 1, instruction->dst.hi);
      if (instruction->srcs[2].kind == A9_LOC_GPR)
         set_bits(bytes, 40, 1, instruction->srcs[2].hi);
      if (instruction->srcs[3].kind == A9_LOC_GPR)
         set_bits(bytes, 72, 1, instruction->srcs[3].hi);
   }
   *packed_layout = extended ? AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95
                             : AGX_APPLE9_DEPENDENCY_INDEX_61_63;
   packed_init(packed, bytes, extended ? 14 : 10);
   return true;
}

static bool
pack_predicate_compare(const struct agx_apple9_vir_instr *instruction,
                       unsigned max_gprs,
                       struct agx_apple9_packed_instruction *packed,
                       enum agx_apple9_dependency_layout *packed_layout)
{
   const bool half = instruction->half_op;
   const bool extended_form =
      instruction->u.pred.form == AGX_APPLE9_PREDICATE_FORM_EXTENDED;
   const bool loop_form =
      instruction->u.pred.form == AGX_APPLE9_PREDICATE_FORM_LOOP;
   const bool short_form =
      instruction->u.pred.form == AGX_APPLE9_PREDICATE_FORM_SHORT;
   if ((!short_form && !extended_form && !loop_form) || (half && loop_form) ||
       a9_dst_valid(instruction->dst) ||
       (instruction->immediate & ~(0xffu | AGX_APPLE9_PREDICATE_INVERT |
                                   AGX_APPLE9_PREDICATE_BANK_MASK)) != 0)
      return false;

   const unsigned condition = instruction->immediate & 0xff;
   if (short_form) {
      if (condition != AGX_APPLE9_PREDICATE_FGT &&
          condition != AGX_APPLE9_PREDICATE_FLT &&
          condition != AGX_APPLE9_PREDICATE_UGT &&
          condition != AGX_APPLE9_PREDICATE_ULT &&
          condition != AGX_APPLE9_PREDICATE_IGT &&
          condition != AGX_APPLE9_PREDICATE_ILT)
         return false;
   } else if (condition != AGX_APPLE9_PREDICATE_EXT_FEQ &&
              condition != AGX_APPLE9_PREDICATE_EXT_FGE_SEQUENCE &&
              condition != AGX_APPLE9_PREDICATE_EXT_FLE_SEQUENCE &&
              condition != AGX_APPLE9_PREDICATE_EXT_IEQ) {
      return false;
   }

   uint32_t source[3];
   uint8_t live;
   if (!apple9_pack_alu_srcs_max(instruction, 2, max_gprs, source, &live, NULL) ||
       instruction->srcs[0].kind == A9_LOC_IMM ||
       (instruction->srcs[1].kind == A9_LOC_IMM && (half || loop_form)))
      return false;
   if (!half &&
       (instruction->srcs[0].half || instruction->srcs[0].hi ||
        instruction->srcs[1].half || instruction->srcs[1].hi))
      return false;
   unsigned src0 = source[0], src1 = source[1];

   const unsigned predicate_bank =
      (instruction->immediate & AGX_APPLE9_PREDICATE_BANK_MASK) >>
      AGX_APPLE9_PREDICATE_BANK_SHIFT;
   if (predicate_bank >= AGX_APPLE9_PREDICATE_BANK_COUNT)
      return false;

   uint8_t bytes[10];
   a9_encode_pred_cmp(bytes, !!(instruction->immediate & AGX_APPLE9_PREDICATE_INVERT),
                      predicate_bank, !half, src0 & 63, extended_form || loop_form,
                      !loop_form && !(live & 1u), !loop_form && !(live & 2u),
                      !half, src1 & 63, short_form ? condition : 0x06,
                      short_form ? 0x00 : condition);
   set_bits(bytes, short_form ? 40 : 56, 1, (src0 >> 6) & 1);
   set_bits(bytes, short_form ? 42 : 58, 1, (src1 >> 6) & 1);
   if (half) {
      if (instruction->srcs[0].kind == A9_LOC_GPR)
         set_bits(bytes, short_form ? 35 : 51, 1, instruction->srcs[0].hi);
      if (instruction->srcs[1].kind == A9_LOC_GPR)
         set_bits(bytes, short_form ? 36 : 52, 1, instruction->srcs[1].hi);
   }
   if (short_form) {
      pack_binary_uniforms(bytes, instruction, source, false);
   } else {
      for (unsigned s = 0; s < 2; ++s) {
         if (instruction->srcs[s].kind == A9_LOC_UNIFORM)
            a9_scat4_uniform(bytes, s, source[s]);
      }
   }
   if (instruction->srcs[1].kind == A9_LOC_IMM &&
       !pack_compare_literal(bytes, instruction, source[1],
                             short_form ? 36 : 52, short_form ? 41 : 57))
      return false;
   *packed_layout = short_form ? AGX_APPLE9_DEPENDENCY_INDEX_45_47
                               : AGX_APPLE9_DEPENDENCY_INDEX_61_63;
   packed_init(packed, bytes, short_form ? 6 : 10);
   return true;
}

static void
apple9_mem_live_flags(const struct agx_apple9_vir_instr *I, unsigned data,
                      unsigned data_gprs, unsigned index, bool indirect,
                      unsigned ptr, bool *release_data, bool *release_index,
                      bool *release_ptr)
{
   bool data_live = false;
   for (unsigned c = 0; c < data_gprs; ++c)
      data_live |= a9_src_live(I, c);
   bool index_live = a9_src_live(I, data_gprs);
   bool ptr_live =
      indirect && (a9_src_live(I, data_gprs + 1) || a9_src_live(I, data_gprs + 2));
   bool idx_in_data = index >= data && index < data + data_gprs;
   bool idx_in_ptr = indirect && (index == ptr || index == ptr + 1);
   bool data_ov_ptr = indirect && ptr < data + data_gprs && data < ptr + 2;
   *release_index = !index_live && !(data_live && idx_in_data) && !(ptr_live && idx_in_ptr);
   if (release_data)
      *release_data = !data_live && !(index_live && idx_in_data) && !(ptr_live && data_ov_ptr);
   *release_ptr = indirect && !ptr_live && !(index_live && idx_in_ptr) && !(data_live && data_ov_ptr);
}

static bool
apple9_device_mem_fmt(unsigned bits, unsigned mem_comps,
                      uint8_t *fmt_out, unsigned *gprs_out)
{
   if (bits == 16 && (mem_comps == 2 || mem_comps == 4)) {
      *gprs_out = mem_comps / 2;
      *fmt_out = mem_comps == 4 ? 0x07 : 0x09;
      return true;
   }
   if (mem_comps == 1 && (bits == 8 || bits == 16 || bits == 32)) {
      static const uint8_t s_fmt[] = {0x21, 0x01, 0x11};
      *gprs_out = 1;
      *fmt_out = s_fmt[bits == 8 ? 0 : bits == 16 ? 1 : 2];
      return true;
   }
   if (bits == 32 && mem_comps >= 2 && mem_comps <= 4) {
      static const uint8_t v_fmt[] = {0x11, 0x19, 0x1d, 0x17};
      *gprs_out = mem_comps;
      *fmt_out = v_fmt[mem_comps - 1];
      return true;
   }
   return false;
}

static bool
pack_device_load(const struct agx_apple9_vir_instr *I,
                 struct agx_apple9_packed_instruction *packed)
{
   const unsigned comps = I->dst.comps ? I->dst.comps : 1;
   const bool pointer =
      I->u.mem.device_load_index_kind == AGX_APPLE9_DEVICE_LOAD_INDEX_NONE;
   const bool indirect = !pointer && I->nr_srcs == 3u;
   if (!a9_dst_is_gpr(I->dst) || I->immediate > UINT8_MAX ||
       (I->u.mem.device_load_flags & ~AGX_APPLE9_DEVICE_LOAD_HAS_NEXT) ||
       !agx_apple9_device_load_slot_valid(I->producer_scoreboard_slot) ||
       (pointer
           ? (I->nr_srcs != 2 || I->u.mem.index_shift)
           : ((I->u.mem.device_load_index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR &&
               I->u.mem.device_load_index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR) ||
              (I->nr_srcs != 1u && I->nr_srcs != 3u))))
      return false;

   const unsigned bits = I->u.mem.bits ? I->u.mem.bits : 32;
   /* Canonical VIR sets u.mem.components == 0 (infer element count from
    * dst.comps) or an element count whose derived GPR width matches dst.comps
    * (e.g. 4x16-bit -> 2 GPRs). */
   const unsigned mem_comps = I->u.mem.components ? I->u.mem.components : comps;
   uint8_t fmt;
   unsigned gprs;
   if (!apple9_device_mem_fmt(bits, mem_comps, &fmt, &gprs) || comps != gprs)
      return false;
   const bool scalar16 = bits == 16 && mem_comps == 1;
   if (!scalar16 && (I->dst.half || I->dst.hi))
      return false;

   const unsigned dst = I->dst.value;
   if (dst >= AGX_APPLE9_GPR_COUNT || dst > AGX_APPLE9_GPR_COUNT - gprs)
      return false;
   uint8_t encoded_index = 0;
   if (!pointer) {
      if (!a9_src_is_gpr(a9_src_at(I, 0)))
         return false;
      const unsigned index = a9_src_at(I, 0).value;
      if (index >= AGX_APPLE9_GPR_COUNT)
         return false;
      encoded_index = a9_src_live(I, 0) ? index : (0x80u | index);
   }

   uint8_t bytes[14];
   /* pack_memory_address() writes shift bits 1..3 of bytes[12]; base tail is 0x40. */
   a9_encode_device_load(
      bytes, !!(I->u.mem.device_load_flags & AGX_APPLE9_DEVICE_LOAD_HAS_NEXT), dst,
      I->immediate, encoded_index, !pointer, fmt,
      I->producer_scoreboard_slot - AGX_APPLE9_SCOREBOARD_SLOT_1, 0x40u);
   if (scalar16)
      set_bits(bytes, 24, 1, I->dst.hi);
   if (pointer || indirect) {
      const unsigned base_src = pointer ? 0 : 1;
      if (!a9_src_is_gpr(a9_src_at(I, base_src)) ||
          !a9_src_is_gpr(a9_src_at(I, base_src + 1)))
         return false;
      const unsigned address = a9_src_at(I, base_src).value;
      if (address >= AGX_APPLE9_GPR_COUNT - 1 ||
          a9_src_at(I, base_src + 1).value != address + 1)
         return false;
      bytes[4] = address;
      bytes[12] = pointer ? ((bytes[12] & ~0x40u) | 0x20u) : (bytes[12] | 0x20u);
      if (!a9_src_live(I, base_src) && !a9_src_live(I, base_src + 1))
         bytes[9] |= 0x04;
   }
   if (I->memory_coherent)
      bytes[11] &= ~0x40;
   packed_init(packed, bytes, sizeof(bytes));
   return pack_memory_address(I, packed);
}

static bool
pack_device_store(const struct agx_apple9_vir_instr *I,
                  struct agx_apple9_packed_instruction *packed)
{
   const unsigned comps = I->u.mem.components;
   const unsigned gprs = agx_apple9_mem_data_gprs(I);
   const bool indirect = I->nr_srcs == gprs + 3u;
   if (comps < 1 || comps > 4 || a9_dst_valid(I->dst) ||
       (!indirect && I->nr_srcs != gprs + 1u) ||
       I->immediate > UINT8_MAX)
      return false;

   uint8_t b8;
   unsigned fmt_gprs;
   if (!apple9_device_mem_fmt(I->u.mem.bits, comps, &b8, &fmt_gprs) ||
       fmt_gprs != gprs)
      return false;

   const bool scalar16 = I->u.mem.bits == 16 && comps == 1;
   if (!scalar16 && (a9_src_at(I, 0).half || a9_src_at(I, 0).hi))
      return false;
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (!a9_src_is_gpr(a9_src_at(I, s)))
         return false;
      if (s > 0 && (a9_src_at(I, s).half || a9_src_at(I, s).hi))
         return false;
   }
   const unsigned data = a9_src_at(I, 0).value;
   const unsigned index = a9_src_at(I, gprs).value;
   if (data >= AGX_APPLE9_GPR_COUNT || data > AGX_APPLE9_GPR_COUNT - gprs ||
       index >= AGX_APPLE9_GPR_COUNT)
      return false;
   for (unsigned c = 1; c < gprs; ++c) {
      if (a9_src_at(I, c).value != data + c)
         return false;
   }
   unsigned address = 0;
   if (indirect) {
      address = a9_src_at(I, gprs + 1).value;
      if (address >= AGX_APPLE9_GPR_COUNT - 1 ||
          a9_src_at(I, gprs + 2).value != address + 1)
         return false;
   }
   bool release_index, release_ptr;
   apple9_mem_live_flags(I, data, gprs, index, indirect,
                         address, NULL, &release_index, &release_ptr);

   uint8_t bytes[14];
   /* pack_memory_address() writes shift bits across bytes[11] bit 7 and
    * bytes[12] bits 0..1; base b11 and tail are both 0x10. */
   a9_encode_device_store_raw(bytes, data, I->immediate, index, release_index,
                              b8, 0x10u, 0x10u);
   if (scalar16)
      set_bits(bytes, 24, 1, a9_src_at(I, 0).hi);
   if (indirect) {
      bytes[4] = address;
      bytes[12] |= 0x08;
      if (release_ptr)
         bytes[9] |= 0x01;
   }
   if (I->memory_coherent)
      bytes[11] &= ~0x10;
   packed_init(packed, bytes, sizeof(bytes));
   return pack_memory_address(I, packed);
}

static bool
pack_device_atomic(const struct agx_apple9_vir_instr *I,
                   struct agx_apple9_packed_instruction *packed)
{
   const unsigned comps = I->u.mem.components;
   const unsigned expected_comps =
      I->u.mem.atomic_op == AGX_APPLE9_ATOMIC_CMPXCHG ? 2 : 1;
   const bool indirect = I->nr_srcs == comps + 3u;
   if (I->u.mem.bits != 32 ||
       (I->u.mem.atomic_discard
           ? (a9_dst_valid(I->dst) ||
              I->producer_scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE)
           : (!a9_dst_is_gpr(I->dst) || I->dst.value >= AGX_APPLE9_GPR_COUNT ||
              !agx_apple9_device_load_slot_valid(I->producer_scoreboard_slot))) ||
       (!indirect && I->nr_srcs != comps + 1u) ||
       comps != expected_comps || !agx_apple9_atomic_op_valid(I->u.mem.atomic_op))
      return false;

   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (!a9_src_is_gpr(a9_src_at(I, s)))
         return false;
   }
   const unsigned data = a9_src_at(I, 0).value;
   const unsigned index = a9_src_at(I, comps).value;
   if (index >= AGX_APPLE9_GPR_COUNT || data >= AGX_APPLE9_GPR_COUNT ||
       data > AGX_APPLE9_GPR_COUNT - comps)
      return false;
   for (unsigned c = 1; c < comps; ++c) {
      if (a9_src_at(I, c).value != data + c)
         return false;
   }
   unsigned base = I->immediate;
   if (indirect) {
      base = a9_src_at(I, comps + 1).value;
      if (base >= AGX_APPLE9_GPR_COUNT - 1 ||
          a9_src_at(I, comps + 2).value != base + 1)
         return false;
   } else if (base >= 128) {
      return false;
   }

   uint8_t bytes[14];
   a9_encode_device_atomic_raw(bytes, base, data, index, !I->u.mem.atomic_discard,
                               I->u.mem.atomic_op);
   bool release_data, release_index, release_ptr;
   apple9_mem_live_flags(I, data, comps, index, indirect, base,
                         &release_data, &release_index, &release_ptr);
   if (release_index)
      bytes[8] |= 0x01;
   if (release_data)
      bytes[9] |= 0x40;
   if (indirect) {
      if (release_ptr)
         bytes[9] |= 0x20;
      bytes[13] |= 0x01;
   }
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_texture_sample(const struct agx_apple9_vir_instr *instruction,
                    struct agx_apple9_packed_instruction *packed,
                    enum agx_apple9_dependency_layout *packed_layout)
{
   const bool has_tex_bindless =
      instruction->u.tex.texture_bindless || instruction->u.tex.texture_uniform_bindless;
   const bool has_samp_bindless =
      instruction->u.tex.sampler_bindless || instruction->u.tex.sampler_uniform_bindless;
   const unsigned table_sources =
      instruction->u.tex.texture_bindless + instruction->u.tex.sampler_bindless;
   const bool lod = instruction->u.tex.form == AGX_APPLE9_TEX_FORM_LOD;
   const bool multisampled = instruction->u.tex.multisampled;
   const bool gradient = instruction->u.tex.form == AGX_APPLE9_TEX_FORM_GRAD;
   const bool extended = lod || gradient;
   const bool is_1d_single =
      !extended && instruction->u.tex.dimension == 5 &&
      !instruction->u.tex.shadow;
   const unsigned coord_srcs =
      instruction->nr_srcs >= table_sources
         ? instruction->nr_srcs - table_sources
         : 0u;
   const bool nr_srcs_ok =
      instruction->nr_srcs >= table_sources &&
      (gradient ? coord_srcs == 1u
       : extended ? coord_srcs == 4u
       : is_1d_single ? (coord_srcs == 1u || coord_srcs == 2u)
                      : coord_srcs == 2u);
   unsigned mask = instruction->u.tex.result_mask ?
      instruction->u.tex.result_mask : 0xf;
   if (!a9_dst_is_gpr(instruction->dst) ||
       (instruction->u.tex.form > AGX_APPLE9_TEX_FORM_GRAD) ||
       (instruction->u.tex.texture_bindless && instruction->u.tex.texture_uniform_bindless) ||
       (instruction->u.tex.sampler_bindless && instruction->u.tex.sampler_uniform_bindless) ||
       (has_samp_bindless && !has_tex_bindless) ||
       !nr_srcs_ok ||
       mask > 0xf ||
       instruction->dst.comps != util_bitcount(mask) + instruction->u.tex.sparse ||
       (!instruction->u.tex.texture_uniform_bindless &&
        instruction->u.tex.texture_index >= AGX_APPLE9_GRAPHICS_MAX_TEXTURES) ||
       (!instruction->u.tex.sampler_uniform_bindless &&
        instruction->u.tex.sampler_index >= AGX_APPLE9_GRAPHICS_MAX_SAMPLERS) ||
       instruction->immediate > (lod ? 2u : 0u) ||
       (instruction->u.tex.imm_lod &&
        (extended || multisampled || instruction->u.tex.shadow ||
         instruction->u.tex.fetch || instruction->u.tex.lod_query ||
         instruction->u.tex.gather || instruction->u.tex.min_lod ||
         instruction->u.tex.has_offset ||
         instruction->u.tex.dimension != 0 ||
         instruction->u.tex.imm_lod_uq4_2 > 63 ||
         (has_tex_bindless && instruction->u.tex.imm_lod_uq4_2 != 0))) ||
       (instruction->immediate == 2u &&
        (instruction->u.tex.fetch || multisampled ||
         instruction->u.tex.min_lod ||
         (instruction->u.tex.dimension != 2 &&
          !(instruction->u.tex.dimension == 4 &&
            instruction->u.tex.shadow)))) ||
       instruction->u.tex.dimension >= AGX_APPLE9_TEXTURE_DIM_COUNT ||
       instruction->producer_scoreboard_slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
       instruction->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
      return false;
   for (unsigned s = 0; s < instruction->nr_srcs; ++s) {
      const struct a9_src src = a9_src_at(instruction, s);
      if (s < coord_srcs ? !a9_src_is_pub(src) : !a9_src_is_gpr(src))
         return false;
   }
   unsigned dst = instruction->dst.value;
   unsigned coord = a9_src_at(instruction, 0).value;
   bool grad_volume_block =
      instruction->u.tex.dimension == 3 ||
      instruction->u.tex.dimension == 1 ||
      instruction->u.tex.dimension == 4;
   const unsigned coord_align_mask =
      gradient ? (grad_volume_block ? 15u : 3u)
      : extended ? 3u
      : is_1d_single ? 0u
                     : 1u;
   const unsigned coord_max =
      gradient ? (grad_volume_block ? 240u : 248u)
      : extended ? 252u
                 : (coord_srcs == 1u ? 255u : 254u);
   if (dst + instruction->dst.comps > AGX_APPLE9_GPR_COUNT ||
       coord > coord_max ||
       (coord & coord_align_mask) ||
       (!gradient && coord_srcs >= 2u && a9_src_at(instruction, 1).value != coord + 1) ||
       (!gradient && extended &&
        (a9_src_at(instruction, 2).value != coord + 2 ||
         a9_src_at(instruction, 3).value != coord + 3)))
      return false;

   uint16_t mode = AGX_APPLE9_TEXTURE_MODE_INVALID;
   uint8_t b10 = 0x10, b11 = 0;
   if (instruction->u.tex.imm_lod) {
      mode = 0x0009;
      b11 = instruction->u.tex.imm_lod_uq4_2;
   } else if (instruction->u.tex.fetch || multisampled) {
      if (instruction->immediate || instruction->u.tex.shadow ||
          instruction->u.tex.min_lod || instruction->u.tex.lod_query ||
          instruction->u.tex.gather || instruction->u.tex.has_offset ||
          (instruction->u.tex.fetch && multisampled))
         return false;
      if (!lod) {
         if (!instruction->u.tex.fetch || instruction->u.tex.dimension != 0)
            return false;
         mode = 0x0117;
      } else {
         mode = instruction->u.tex.fetch
                   ? agx_apple9_texture_fetch_modes[instruction->u.tex.dimension]
                   : agx_apple9_texture_ms_modes[instruction->u.tex.dimension];
      }
      b10 = 0;
   } else {
      if (instruction->u.tex.min_lod &&
          (instruction->u.tex.lod_query || instruction->u.tex.gather))
         return false;
      if (!extended && instruction->u.tex.dimension != 0 &&
          instruction->u.tex.dimension != 5 &&
          instruction->u.tex.dimension != 6)
         return false;
      enum agx_apple9_texture_mode_kind kind =
         gradient ? AGX_APPLE9_TEX_MODE_GRAD
         : (!lod || instruction->immediate == 2) ? AGX_APPLE9_TEX_MODE_IMPLICIT
         : instruction->immediate ? AGX_APPLE9_TEX_MODE_BIAS
                                  : AGX_APPLE9_TEX_MODE_EXPLICIT_LOD;
      mode = agx_apple9_texture_modes[kind][instruction->u.tex.dimension]
                                     [instruction->u.tex.shadow]
                                     [instruction->u.tex.min_lod]
                                     [instruction->u.tex.has_offset];
   }
   if (mode == AGX_APPLE9_TEXTURE_MODE_INVALID)
      return false;
   if (instruction->u.tex.shadow)
      b10 = 0;
   if (instruction->u.tex.lod_query) {
      if (gradient || multisampled || instruction->u.tex.shadow ||
          instruction->u.tex.fetch || instruction->u.tex.has_offset ||
          (mask & ~3u))
         return false;
      b10 = 0x20;
   }
   if (instruction->u.tex.gather) {
      if (gradient || multisampled || instruction->u.tex.fetch ||
          instruction->u.tex.lod_query || mask != 0xf ||
          instruction->u.tex.gather_component > 3)
         return false;
      mask = 1u << instruction->u.tex.gather_component;
      b10 = 0;
   }
   if (instruction->u.tex.sparse) {
      if (instruction->u.tex.lod_query)
         return false;
      b10 |= 0x02;
   }

   static const uint8_t selectors[16] = {
      0, 0, 1, 5, 2, 8, 9, 6, 3, 4, 10, 13, 11, 12, 14, 7,
   };
   unsigned tag = instruction->producer_scoreboard_slot - 1;
   uint8_t bytes[14];
   a9_encode_tex_base(bytes, dst, coord,
                      has_tex_bindless ? 0 : instruction->u.tex.texture_index,
                      has_samp_bindless ? 0 : instruction->u.tex.sampler_index,
                      instruction->memory_coherent, instruction->u.tex.gather,
                      selectors[mask], tag, tag, mode, b10, b11);
   if (instruction->u.tex.has_offset) {
      a9_patch_tex_offset(bytes, instruction->u.tex.offset & 15,
                          (instruction->u.tex.offset >> 4) & 15,
                          (instruction->u.tex.offset >> 8) & 15);
   }
   if (agx_apple9_texture_sample_is_wide(instruction)) {
      uint8_t wide[20] = {0};
      memcpy(wide, bytes, 14);
      wide[9] |= 0x02;
      set_bits(wide, 128, 3, coord >> 5);
      set_bits(wide, 153, 1, dst >> 6);
      if (has_tex_bindless) {
         const unsigned texture_src = instruction->nr_srcs - table_sources;
         wide[10] |= 0x80;
         wide[15] = 0x20;
         unsigned texture_reg = instruction->u.tex.texture_uniform_bindless
                                   ? instruction->u.tex.texture_index
                                   : a9_src_at(instruction, texture_src).value;
         if (!instruction->u.tex.texture_uniform_bindless &&
             texture_reg >= AGX_APPLE9_GPR_COUNT)
            return false;
         a9_patch_tex_bindless_tex(
            wide, dst >> 6, texture_reg * 2, instruction->u.tex.texture_uniform_bindless,
            instruction->u.tex.texture_uniform_bindless
               ? (texture_reg >> 7)
               : !a9_src_live(instruction, texture_src));
         if (has_samp_bindless) {
            unsigned sampler_reg = instruction->u.tex.sampler_uniform_bindless
                                      ? instruction->u.tex.sampler_index
                                      : a9_src_at(instruction, instruction->nr_srcs - 1).value;
            if (!instruction->u.tex.sampler_uniform_bindless &&
                sampler_reg >= AGX_APPLE9_GPR_COUNT)
               return false;
            wide[11] |= 0x01;
            wide[14] = 0x80;
            a9_patch_tex_bindless_samp(
               wide, sampler_reg * 2, instruction->u.tex.sampler_uniform_bindless,
               instruction->u.tex.sampler_uniform_bindless
                  ? (sampler_reg >> 7)
                  : !a9_src_live(instruction, instruction->nr_srcs - 1));
         }
      }
      *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_39_41_148_150;
      packed_init(packed, wide, sizeof(wide));
      return true;
   }
   *packed_layout = AGX_APPLE9_DEPENDENCY_INDEX_39_41;
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_vir_instruction_body(const struct agx_apple9_vir_instr *instruction,
                          unsigned max_gprs,
                          struct agx_apple9_packed_instruction *packed,
                          enum agx_apple9_dependency_layout *packed_layout,
                          const char **reason)
{
   if (reason != NULL)
      *reason = NULL;

   const struct agx_apple9_vir_opcode_info *info =
      &agx_apple9_vir_opcodes[instruction->op];

   switch (info->family) {
   case AGX_APPLE9_VIR_FAMILY_FIXED_BYTES: {
      const struct agx_apple9_fixed_bytes_desc *desc =
         &agx_apple9_fixed_bytes_table[info->family_index];
      if (instruction->nr_srcs != 0 || instruction->immediate != 0 ||
          a9_dst_valid(instruction->dst))
         goto fail;
      packed_init(packed, desc->bytes, desc->length);
      return true;
   }
   case AGX_APPLE9_VIR_FAMILY_I2F:
   case AGX_APPLE9_VIR_FAMILY_F2I:
   case AGX_APPLE9_VIR_FAMILY_BIT_UNARY:
      return pack_unary_linear_alu(instruction, packed);
   case AGX_APPLE9_VIR_FAMILY_FSPECIAL:
      return pack_fspecial(instruction, packed);
   case AGX_APPLE9_VIR_FAMILY_MINMAX:
      return pack_minmax(instruction, max_gprs, packed);
   case AGX_APPLE9_VIR_FAMILY_HALF_ALU:
      return pack_half_alu(instruction, max_gprs, packed, packed_layout);
   case AGX_APPLE9_VIR_FAMILY_FLOAT2:
      return pack_float2(instruction, max_gprs, packed, packed_layout);
   case AGX_APPLE9_VIR_FAMILY_IADD:
      return pack_iadd(instruction, packed);
   case AGX_APPLE9_VIR_FAMILY_LOGIC:
      return pack_logic(instruction, packed, packed_layout);
   case AGX_APPLE9_VIR_FAMILY_SHIFT:
      return pack_shift(instruction, packed);
   case AGX_APPLE9_VIR_FAMILY_NONE:
      break;
   }

   if (info->kind == AGX_APPLE9_VIR_KIND_PSEUDO &&
       instruction->op != AGX_APPLE9_VIR_ENTRY_REG)
      goto fail;

   bool gen_handled = false;
   bool gen_ok = agx_apple9_pack_generated_vir(instruction, max_gprs, packed,
                                               packed_layout, &gen_handled);
   if (gen_handled) {
      if (!gen_ok)
         goto fail;
      return true;
   }

   switch (instruction->op) {
   case AGX_APPLE9_VIR_STORE_UNIFORM:
      return pack_uniform_store(instruction, packed, packed_layout);
   case AGX_APPLE9_VIR_IMUL_WIDE:
      return pack_mul_wide(instruction, packed);
   case AGX_APPLE9_VIR_DEVICE_LOAD:
      return pack_device_load(instruction, packed);
   case AGX_APPLE9_VIR_DEVICE_STORE:
      return pack_device_store(instruction, packed);
   case AGX_APPLE9_VIR_DEVICE_ATOMIC:
      return pack_device_atomic(instruction, packed);
   case AGX_APPLE9_VIR_TEXTURE_SAMPLE:
      return pack_texture_sample(instruction, packed, packed_layout);
   case AGX_APPLE9_VIR_IMAD:
      return pack_imad(instruction, packed);
   case AGX_APPLE9_VIR_FMA:
      return pack_fma_common(instruction, false, max_gprs, packed, packed_layout);
   case AGX_APPLE9_VIR_BF2_PART:
      return pack_bf2_part(instruction, max_gprs, packed, packed_layout);
   case AGX_APPLE9_VIR_BFFMA_PART:
      return pack_bffma_part(instruction, max_gprs, packed, packed_layout);
   case AGX_APPLE9_VIR_SELECT:
      return pack_select(instruction, max_gprs, packed, packed_layout);
   case AGX_APPLE9_VIR_PREDICATE_COMPARE:
      return pack_predicate_compare(instruction, max_gprs, packed, packed_layout);
   default:
      break;
   }

fail:
   if (reason != NULL)
      *reason = "Apple9 packer cannot encode this virtual instruction";
   return false;
}


static bool
apple9_instr_supports_half_dst(const struct agx_apple9_vir_instr *I,
                               const struct agx_apple9_vir_opcode_info *info)
{
   switch (info->family) {
   case AGX_APPLE9_VIR_FAMILY_HALF_ALU:
      return true;
   case AGX_APPLE9_VIR_FAMILY_MINMAX:
      return !!(info->props & AGX_APPLE9_VIR_PROP_HALF_OP);
   case AGX_APPLE9_VIR_FAMILY_FSPECIAL: {
      const struct agx_apple9_fspecial_desc *d =
         &agx_apple9_fspecial_table[info->family_index];
      return d->is_half_op && !d->wide_factor;
   }
   case AGX_APPLE9_VIR_FAMILY_I2F:
      return !(agx_apple9_i2f_table[info->family_index].b6_type_bits & 0x04);
   case AGX_APPLE9_VIR_FAMILY_F2I:
      return !agx_apple9_f2i_table[info->family_index].wide;
   case AGX_APPLE9_VIR_FAMILY_IADD:
      return !I->saturate && !I->immediate;
   case AGX_APPLE9_VIR_FAMILY_LOGIC:
      return !a9_dst_is_pub(I->dst);
   default:
      break;
   }
   switch (I->op) {
   case AGX_APPLE9_VIR_IMM:
      return I->immediate <= 0xffffu;
   case AGX_APPLE9_VIR_GET_SR:
      return I->u.sr.is_16bit;
   case AGX_APPLE9_VIR_FSAT:
      return I->half_op;
   case AGX_APPLE9_VIR_HALF_CONV:
      return !(I->immediate & AGX_APPLE9_HALF_CONV_WIDEN);
   case AGX_APPLE9_VIR_SELECT:
      return true;
   case AGX_APPLE9_VIR_DEVICE_LOAD:
   case AGX_APPLE9_VIR_SHARED_LOAD: {
      const unsigned mem_comps =
         I->u.mem.components ? I->u.mem.components : I->dst.comps;
      return I->u.mem.bits == 16 && mem_comps == 1;
   }
   default:
      return false;
   }
}

static bool
pack_vir_instruction_arch(const struct agx_apple9_vir_instr *instruction,
                          enum agx_arch arch,
                          struct agx_apple9_packed_instruction *packed,
                          const char **reason)
{
   if (reason != NULL)
      *reason = NULL;

   if (!instruction || !packed)
      return false;
   if (instruction->dst.kind == A9_LOC_SSA)
      return false;
   for (unsigned s = 0; s < instruction->nr_srcs; ++s) {
      if (a9_src_at(instruction, s).kind == A9_LOC_SSA)
         return false;
   }

   const unsigned max_gprs = agx_arch_gpr_count(arch);
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)instruction->op);
   if (!info) {
      if (reason)
         *reason = "Apple9 instruction has an out-of-range opcode";
      return false;
   }

   if (info->props & AGX_APPLE9_VIR_PROP_NO_DEST) {
      if (a9_dst_valid(instruction->dst)) {
         if (reason)
            *reason = "Apple9 side-effect instruction must not have a destination";
         return false;
      }
   }

   if (a9_dst_valid(instruction->dst)) {
      const unsigned comps = instruction->dst.comps;
      const unsigned max_reg =
         a9_dst_is_pub(instruction->dst)
            ? AGX_APPLE9_PUBLICATION_COUNT
            : (instruction->op == AGX_APPLE9_VIR_ENTRY_REG
                  ? 256u
                  : max_gprs);
      if (!comps || comps > max_reg || instruction->dst.value > max_reg - comps) {
         if (reason)
            *reason = "Apple9 destination register tuple exceeds register file";
         return false;
      }
      const bool multi_comp =
         !!(info->props & AGX_APPLE9_VIR_PROP_MULTI_COMP_DEST);
      if (!multi_comp && comps != 1) {
         if (reason)
            *reason = "Apple9 scalar instruction must define a single register";
         return false;
      }
      if (instruction->dst.hi && !instruction->dst.half) {
         if (reason)
            *reason = "Apple9 high half destination requires dst.half";
         return false;
      }
      if (instruction->dst.half &&
          (!a9_dst_is_gpr(instruction->dst) || comps != 1 ||
           !apple9_instr_supports_half_dst(instruction, info))) {
         if (reason)
            *reason = "Apple9 instruction does not support a half-register destination";
         return false;
      }
   }

   if (instruction->producer_scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE) {
      bool valid_prod_slot = false;
      if (info->fixed_producer_slot != 0) {
         valid_prod_slot =
            instruction->producer_scoreboard_slot == info->fixed_producer_slot;
      } else {
         valid_prod_slot =
            agx_apple9_instr_is_async_producer(instruction) ||
            instruction->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT;
      }
      if (!valid_prod_slot) {
         if (reason)
            *reason =
               "Apple9 instruction does not accept this producer scoreboard slot";
         return false;
      }
   }

   if (arch == AGX_ARCH_APPLE10) {
      if (agx_apple10_handles(instruction)) {
         const enum agx_apple9_dependency_layout a10_layout =
            agx_apple10_dependency_layout(instruction);
         if (!agx_apple9_dependency_mask_valid(a10_layout, instruction->wait_mask)) {
            if (reason != NULL)
               *reason =
                  "Apple10 instruction dependency does not fit its encoding layout";
            return false;
         }
         return agx_apple10_pack(instruction, packed, reason);
      }
      /* Never let Apple10-divergent ops silently fall through to Apple9 encodings. */
      if ((instruction->op == AGX_APPLE9_VIR_SELECT && !instruction->half_op) ||
          instruction->op == AGX_APPLE9_VIR_TILE_ACCESS ||
          instruction->op == AGX_APPLE9_VIR_TILE_FENCE ||
          (instruction->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
           instruction->immediate != AGX_APPLE9_FENCE_COMPILER_BARRIER) ||
          ((instruction->op == AGX_APPLE9_VIR_FADD ||
            instruction->op == AGX_APPLE9_VIR_FSUB ||
            instruction->op == AGX_APPLE9_VIR_FMUL) &&
           instruction->nr_srcs == 2 &&
           (a9_src_at(instruction, 0).abs || a9_src_at(instruction, 1).abs))) {
         if (reason != NULL)
            *reason =
               "Apple10 instruction form is not supported (no Apple9 fallback)";
         return false;
      }
   }

   for (unsigned s = 0; s < instruction->nr_srcs; ++s) {
      const struct a9_src src = a9_src_at(instruction, s);
      const unsigned bit = s < 8 ? BITFIELD_BIT(s) : 0u;
      if (src.kind == A9_LOC_UNIFORM) {
         if (!agx_apple9_instr_admits_inline_alu(instruction) ||
             !(info->inline_uniform_mask & bit)) {
            if (reason)
               *reason = "Apple9 operation does not admit inline ALU operands";
            return false;
         }
      } else if (src.kind == A9_LOC_IMM) {
         if (!agx_apple9_instr_admits_inline_alu(instruction) ||
             !(info->inline_immediate_mask & bit)) {
            if (reason)
               *reason = "Apple9 operation does not admit inline ALU operands";
            return false;
         }
      }
      if ((src.half && !(info->half_src_mask & bit)) ||
          (src.hi && !(info->half_src_hi_mask & bit)) ||
          (src.sext && !(info->half_src_sext_mask & bit)) ||
          (src.half && a9_src_is_inline(src))) {
         if (reason)
            *reason = "Apple9 operation does not take half-register sources";
         return false;
      }
   }

   const bool int_add_sat = !!(info->props & AGX_APPLE9_VIR_PROP_INT_ADD_SAT);
   if (instruction->saturate && !agx_apple9_supports_saturate(instruction) &&
       !int_add_sat) {
      if (reason)
         *reason = "Apple9 operation has no supported saturation modifier";
      return false;
   }

   enum agx_apple9_dependency_layout packed_layout =
      agx_apple9_instr_dependency_layout_arch(instruction, arch);
   if (!pack_vir_instruction_body(instruction, max_gprs, packed, &packed_layout,
                                  reason))
      return false;
   assert(packed_layout == agx_apple9_instr_dependency_layout_arch(instruction, arch));

   if (!agx_apple9_dependency_mask_valid(packed_layout, instruction->wait_mask)) {
      if (reason != NULL)
         *reason =
            "Apple9 instruction dependency does not fit its encoding layout";
      return false;
   }

   if (!apple9_pack_dependency(packed->bytes, packed->length, packed_layout,
                               instruction->wait_mask)) {
      if (reason != NULL)
         *reason = "Apple9 could not encode the instruction dependency";
      return false;
   }

   return true;
}

bool
agx_apple9_pack_vir_instruction_arch(const struct agx_apple9_vir_instr *instruction,
                                     enum agx_arch arch,
                                     struct agx_apple9_packed_instruction *packed,
                                     const char **reason)
{
   if (!pack_vir_instruction_arch(instruction, arch, packed, reason))
      return false;
   if (arch == AGX_ARCH_APPLE10 &&
       !agx_apple10_check_encoding(instruction, packed)) {
      if (reason)
         *reason = "Apple10 encoding does not match a known instruction form";
      return false;
   }
   return true;
}

bool
agx_apple9_pack_vir_instruction(const struct agx_apple9_vir_instr *instruction,
                                struct agx_apple9_packed_instruction *packed,
                                const char **reason)
{
   return agx_apple9_pack_vir_instruction_arch(instruction, AGX_ARCH_APPLE9,
                                               packed, reason);
}
