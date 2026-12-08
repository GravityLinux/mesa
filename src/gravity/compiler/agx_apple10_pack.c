/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 *
 * Apple10 (G17G, M5) instruction encoder for instruction families whose
 * Apple9 encodings changed or are new on Apple10.
 *
 * Bit n of an instruction is bit (n % 8) of byte (n / 8).
 */

#include "agx_apple10_pack.h"
#include "agx_apple9_encoding.h"
#include "agx_apple9_ir_priv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "util/bitscan.h"
#include "util/compiler.h"
#include "util/macros.h"
#include "util/u_debug.h"

static inline void
put_bit(uint8_t *bytes, unsigned bit, bool value)
{
   if (value)
      bytes[bit / 8] |= 1u << (bit % 8);
   else
      bytes[bit / 8] &= ~(1u << (bit % 8));
}

static inline void
put_field(uint8_t *bytes, const uint8_t *bits, unsigned count, uint32_t value)
{
   for (unsigned i = 0; i < count; ++i)
      put_bit(bytes, bits[i], (value >> i) & 1u);
}

static inline void
put_bits_list(uint8_t *bytes, const uint8_t *bits, unsigned count)
{
   for (unsigned i = 0; i < count; ++i)
      put_bit(bytes, bits[i], 1);
}

static inline void
emit(struct agx_apple9_packed_instruction *packed, const uint8_t *bytes,
     unsigned length)
{
   assert(packed->length + length <= sizeof(packed->bytes));
   memcpy(packed->bytes + packed->length, bytes, length);
   packed->length += length;
}

static const uint8_t dst_bits[7] = {4, 59, 60, 7, 61, 23, 19};
static const uint8_t a_bits[8] = {70, 71, 72, 73, 74, 75, 76, 77};
static const uint8_t b_bits[8] = {8, 9, 29, 30, 31, 47, 64, 65};
static const uint8_t b_mul64_reg_bits[7] = {9, 28, 29, 31, 30, 64, 65};
static const uint8_t c_bits[8] = {82, 97, 98, 99, 68, 101, 80, 103};
static const uint8_t ashift_bits[3] = {80, 82, 88};
static const uint8_t alu_wait_bits[8] = {10, 11, 12, 13, 14, 63, 22, 3};

enum {
   A_WIDE = 79,
   A_RELEASE = 85,
   B_WIDE = 67,
   C_WIDE = 86,
   C_RELEASE = 87,
   C_LITERAL = 96,
};

enum apple10_family {
   FAMILY_ADD,
   FAMILY_MAD,
   FAMILY_MUL64,
   FAMILY_SHIFT,
};

struct apple10_operand {
   bool literal;
   uint32_t value;
   bool half, high, sext, release;
};

static inline bool
put_alu_wait_mask(uint8_t *bytes, uint8_t wait_mask, bool wait_slot7)
{
   if (wait_mask & ~BITFIELD_MASK(6))
      return false;
   for (unsigned i = 0; i < 6; ++i) {
      if (wait_mask & BITFIELD_BIT(i))
         put_bit(bytes, alu_wait_bits[i], 1);
   }
   if (wait_slot7)
      put_bit(bytes, alu_wait_bits[7], 1);
   return true;
}

/* Wait mask encoded in bits 10..15 (slots 0..5): VARY_STORE_G17G and
 * INTERPOLATION_POSITION. */
static inline bool
put_wait_mask_10_15(uint8_t *bytes, uint8_t wait_mask)
{
   if (wait_mask & ~BITFIELD_MASK(6))
      return false;
   for (unsigned i = 0; i < 6; ++i) {
      if (wait_mask & BITFIELD_BIT(i))
         put_bit(bytes, 10 + i, 1);
   }
   return true;
}

/* Whether source `s` of a fixed-template op may set its release bit.
 * A released register zeroes after read, so never release a register that
 * remains live, is shared with another source, or overlaps the destination. */
static bool
fixed_src_release(const struct agx_apple9_vir_instr *I, unsigned s)
{
   const struct a9_src src = a9_src_at(I, s);
   if (!a9_src_is_gpr(src) || !src.kill || src.half)
      return false;
   const unsigned reg = src.value;
   for (unsigned o = 0; o < I->nr_srcs; ++o) {
      if (o == s)
         continue;
      const struct a9_src other = a9_src_at(I, o);
      if (a9_src_is_gpr(other) && other.value == reg)
         return false;
   }
   if (a9_dst_is_gpr(I->dst)) {
      const unsigned dst = I->dst.value;
      const unsigned comps = I->dst.comps ? I->dst.comps : 1u;
      if (reg >= dst && reg < dst + comps)
         return false;
   }
   return true;
}

static bool
gather_operands(const struct agx_apple9_vir_instr *I, unsigned arity,
                struct apple10_operand *ops)
{
   if (I->nr_srcs != arity)
      return false;
   for (unsigned s = 0; s < arity; ++s) {
      const struct a9_src src = a9_src_at(I, s);
      memset(&ops[s], 0, sizeof(ops[s]));
      if (src.kind == A9_LOC_UNIFORM)
         return false;
      if (src.kind == A9_LOC_IMM) {
         if (src.value > UINT8_MAX)
            return false;
         ops[s].literal = true;
         ops[s].value = src.value;
         continue;
      }
      if (!a9_src_is_gpr(src) || src.value > AGX_APPLE10_MAX_GPR)
         return false;
      ops[s].value = src.value;
      ops[s].half = src.half;
      ops[s].high = src.hi;
      ops[s].sext = src.sext;
      /* Only release if no other operand of the same op reads the same GPR. */
      bool dup = false;
      for (unsigned o = 0; o < arity; ++o) {
         if (o != s) {
            const struct a9_src other = a9_src_at(I, o);
            if (a9_src_is_gpr(other) && other.value == src.value) {
               dup = true;
               break;
            }
         }
      }
      ops[s].release = src.kill && !dup;
   }
   return true;
}

static void
from_template(uint8_t *bytes, const uint8_t *tmpl, unsigned length,
              const uint8_t *b_reg)
{
   memcpy(bytes, tmpl, length);
   put_field(bytes, dst_bits, 7, 0);
   put_field(bytes, a_bits, 8, 0);
   put_bit(bytes, b_bits[0], 0);
   put_field(bytes, b_reg, 7, 0);
}

static bool
set_dst(uint8_t *bytes, unsigned dst)
{
   if (dst > AGX_APPLE10_MAX_GPR)
      return false;
   put_field(bytes, dst_bits, 7, dst);
   return true;
}

static bool
set_a(uint8_t *bytes, enum apple10_family family,
      const struct apple10_operand *a)
{
   if (a->literal) {
      put_field(bytes, a_bits, 8, a->value);
      if (family == FAMILY_SHIFT) {
         put_bit(bytes, A_WIDE, 1);
         put_bit(bytes, 68, 1);
         put_bit(bytes, 69, 1);
      } else if (family == FAMILY_MUL64) {
         return false;
      } else {
         put_bit(bytes, A_WIDE, 0);
         put_bit(bytes, 81, 1);
         put_bit(bytes, 83, 1);
      }
      put_bit(bytes, A_RELEASE, 0);
      return true;
   }
   if (a->sext && (!a->half || family != FAMILY_ADD))
      return false;
   put_field(bytes, a_bits, 8, (a->value << 1) | (a->high ? 1u : 0u));
   put_bit(bytes, A_WIDE, !a->half);
   put_bit(bytes, A_RELEASE, a->release);
   if (family == FAMILY_ADD)
      put_bit(bytes, 87, a->sext);
   return true;
}

static void
b_mode_bits(enum apple10_family family, bool subtract, unsigned *lit0,
            unsigned *lit1, unsigned *release)
{
   if (family == FAMILY_SHIFT || subtract) {
      *lit0 = 21;
      *lit1 = 34;
      *release = 34;
   } else {
      *lit0 = 34;
      *lit1 = 69;
      *release = 69;
   }
}

static bool
set_b(uint8_t *bytes, enum apple10_family family, bool subtract,
      const struct apple10_operand *b)
{
   unsigned lit0, lit1, release;
   b_mode_bits(family, subtract, &lit0, &lit1, &release);
   put_bit(bytes, lit0, 0);
   put_bit(bytes, lit1, 0);
   if (b->literal) {
      if (family == FAMILY_MUL64 || family == FAMILY_SHIFT)
         return false;
      put_field(bytes, b_bits, 8, b->value);
      put_bit(bytes, lit0, 1);
      put_bit(bytes, lit1, 1);
      return true;
   }
   if (b->sext && (!b->half || family != FAMILY_ADD || subtract))
      return false;
   put_bit(bytes, b_bits[0], b->high);
   put_field(bytes, family == FAMILY_MUL64 ? b_mul64_reg_bits : b_bits + 1, 7,
             b->value);
   put_bit(bytes, B_WIDE, !b->half);
   put_bit(bytes, release, b->release);
   if (family == FAMILY_ADD && !subtract)
      put_bit(bytes, 86, b->sext);
   return true;
}

static bool
set_c(uint8_t *bytes, const struct apple10_operand *c)
{
   if (c->literal) {
      put_field(bytes, c_bits, 8, c->value);
      put_bit(bytes, C_WIDE, 0);
      put_bit(bytes, C_LITERAL, 1);
      put_bit(bytes, C_RELEASE, 0);
      put_bit(bytes, 105, 1);
      return true;
   }
   if (c->half || c->sext)
      return false;
   put_field(bytes, c_bits, 8, c->value << 1);
   put_bit(bytes, C_WIDE, 1);
   put_bit(bytes, C_LITERAL, 0);
   put_bit(bytes, C_RELEASE, c->release);
   put_bit(bytes, 105, 0);
   return true;
}

static const uint8_t add_template[12] = {
   0x2f, 0x00, 0x04, 0x1a, 0x21, 0x00, 0xa3, 0x02, 0x08, 0x80, 0x01, 0x00
};
static const uint8_t mad_template[14] = {
   0x2f, 0x00, 0x04, 0x1a, 0x21, 0x00, 0xa1, 0x02, 0x08, 0x80, 0x00, 0x00,
   0x00, 0x00
};
static const uint8_t mul64_template[12] = {
   0x2f, 0x00, 0x04, 0x02, 0x21, 0x00, 0xa9, 0x02, 0x08, 0x81, 0x00, 0x30
};
static const uint8_t shl_template[14] = {
   0x27, 0x00, 0x00, 0x1a, 0x22, 0x00, 0xa0, 0x02, 0x08, 0x80, 0x00, 0x34,
   0x00, 0x00
};
static const uint8_t sar_template[12] = {
   0x2f, 0x00, 0x00, 0x1a, 0x22, 0x00, 0xa3, 0x02, 0x08, 0x80, 0x40, 0x00
};

/* (A << ashift) + B, or B - (A << ashift). */
static bool
pack_add(uint8_t *bytes, bool subtract, unsigned dst,
         const struct apple10_operand *a, const struct apple10_operand *b,
         unsigned ashift, bool sat, bool sat_signed)
{
   static const uint8_t ashift_code[5] = {1, 2, 3, 4, 0};
   if (ashift > 4 || (a->literal && b->literal))
      return false;
   if (sat && (a->half || b->half || a->sext || b->sext || a->literal ||
               b->literal || ashift))
      return false;
   from_template(bytes, add_template, 12, b_bits + 1);
   bytes[6] = subtract ? 0xa2 : 0xa3;
   put_bit(bytes, 21, 0);
   put_bit(bytes, 34, 0);
   put_bit(bytes, 69, 0);
   put_field(bytes, ashift_bits, 3, ashift_code[ashift]);
   if (!set_dst(bytes, dst) || !set_a(bytes, FAMILY_ADD, a) ||
       !set_b(bytes, FAMILY_ADD, subtract, b))
      return false;
   if (sat) {
      put_bit(bytes, 68, 1);
      if (sat_signed) {
         put_bit(bytes, 86, 1);
         put_bit(bytes, subtract ? 43 : 87, 1);
      }
   }
   return true;
}

static bool
pack_mad(uint8_t *bytes, unsigned dst, const struct apple10_operand *a,
         const struct apple10_operand *b, const struct apple10_operand *c)
{
   if (a->literal && b->literal)
      return false;
   from_template(bytes, mad_template, 14, b_bits + 1);
   put_bit(bytes, 34, 0);
   put_bit(bytes, 69, 0);
   if ((a->sext && !a->half) || (b->sext && !b->half))
      return false;
   struct apple10_operand a_zext = *a, b_zext = *b;
   a_zext.sext = b_zext.sext = false;
   if (!set_dst(bytes, dst) || !set_a(bytes, FAMILY_MAD, &a_zext) ||
       !set_b(bytes, FAMILY_MAD, false, &b_zext) || !set_c(bytes, c))
      return false;
   put_bit(bytes, 95, a->sext);
   put_bit(bytes, 94, b->sext);
   return true;
}

static bool
pack_shift(uint8_t *bytes, uint8_t op, unsigned *length, unsigned dst,
           const struct apple10_operand *value,
           const struct apple10_operand *amount)
{
   if (value->literal || value->half || amount->half)
      return false;
   if (op == 0xa3) {
      from_template(bytes, sar_template, 12, b_bits + 1);
      *length = 12;
   } else {
      from_template(bytes, shl_template, 14, b_bits + 1);
      *length = 14;
   }
   bytes[6] = op;
   put_bit(bytes, 68, 0);
   put_bit(bytes, 69, 0);
   put_bit(bytes, 21, 0);
   return set_dst(bytes, dst) && set_a(bytes, FAMILY_SHIFT, amount) &&
          set_b(bytes, FAMILY_SHIFT, false, value);
}

static bool
pack_extract(uint8_t *bytes, unsigned dst, const struct apple10_operand *value,
             unsigned offset, unsigned count)
{
   static const uint8_t count_bits[5] = {108, 109, 110, 111, 96};
   unsigned length;
   struct apple10_operand amount = {.literal = true, .value = offset};
   if (count == 0 || count > 31 || offset > 31 ||
       !pack_shift(bytes, 0xa1, &length, dst, value, &amount))
      return false;
   bytes[0] |= 0x08;
   put_field(bytes, count_bits, 5, count);
   return true;
}

/* Funnel shift right / EXTR (a2 02, 14 bytes):
 * dst = ((uint64_t)hi << 32 | (uint64_t)lo) >> (shift & 31). */
static bool
pack_extr(const struct agx_apple9_vir_instr *I, unsigned dst, uint8_t *bytes)
{
   static const uint8_t tmpl[14] = {
      0x27, 0x00, 0x00, 0x02, 0x22, 0xa0, 0xa2, 0x02, 0x00, 0x80, 0x44, 0x00,
      0x00, 0x00
   };
   static const uint8_t hi_bits[7] = {9, 27, 28, 29, 30, 31, 80};
   static const uint8_t lo_bits[7] = {97, 98, 99, 100, 101, 102, 103};
   static const uint8_t imm_bits[5] = {70, 71, 72, 73, 74};
   static const uint8_t reg_bits[7] = {71, 72, 73, 74, 75, 76, 77};
   if (I->nr_srcs != 3 || I->immediate || dst > AGX_APPLE10_MAX_GPR)
      return false;
   const struct a9_src s_hi = a9_src_at(I, 0);
   const struct a9_src s_lo = a9_src_at(I, 1);
   const struct a9_src s_sh = a9_src_at(I, 2);
   if (!a9_src_is_gpr(s_hi) || !a9_src_is_gpr(s_lo) ||
       s_hi.value > AGX_APPLE10_MAX_GPR || s_lo.value > AGX_APPLE10_MAX_GPR)
      return false;

   memcpy(bytes, tmpl, sizeof(tmpl));
   put_field(bytes, dst_bits, 7, dst);
   put_field(bytes, hi_bits, 7, s_hi.value);
   put_bit(bytes, 66, fixed_src_release(I, 0));
   put_field(bytes, lo_bits, 7, s_lo.value);
   put_bit(bytes, 107, fixed_src_release(I, 1));
   if (s_sh.kind == A9_LOC_IMM) {
      if (s_sh.value > 31)
         return false;
      put_field(bytes, imm_bits, 5, s_sh.value);
      put_bit(bytes, 83, 1);
      put_bit(bytes, 84, 1);
      put_bit(bytes, 85, 0);
   } else if (a9_src_is_gpr(s_sh)) {
      if (s_sh.value > AGX_APPLE10_MAX_GPR)
         return false;
      put_field(bytes, reg_bits, 7, s_sh.value);
      put_bit(bytes, 83, 0);
      put_bit(bytes, 84, 0);
      put_bit(bytes, 85, fixed_src_release(I, 2));
   } else {
      return false;
   }
   return true;
}

static const uint8_t special_src_a[7] = {9, 29, 30, 31, 47, 64, 65};
static const uint8_t special_src_b[7] = {9, 28, 29, 31, 30, 64, 65};
static const uint8_t popcount_src[7] = {9, 46, 47, 25, 27, 28, 29};

struct apple10_special {
   uint8_t op;
   bool layout_b;
   uint8_t neg, abs, sat;
};

static bool
special_desc(enum agx_apple9_vir_opcode op, struct apple10_special *d,
             unsigned *round, bool *src16, bool *dst16)
{
   bool half = true, wide_result = false;
   *round = 0;
   switch (op) {
   case AGX_APPLE9_VIR_FRCP: half = false; FALLTHROUGH;
   case AGX_APPLE9_VIR_HRCP:
      *d = (struct apple10_special){0xa1, false, 43, 79, 77};
      break;
   case AGX_APPLE9_VIR_HRCP_F32:
      *d = (struct apple10_special){0xa1, false, 43, 79, 77};
      wide_result = true;
      break;
   case AGX_APPLE9_VIR_FRSQ: half = false; FALLTHROUGH;
   case AGX_APPLE9_VIR_HRSQ:
      *d = (struct apple10_special){0xa3, false, 43, 78, 76};
      break;
   case AGX_APPLE9_VIR_FSQRT_FACTOR:
      half = false;
      *d = (struct apple10_special){0xa2, false, 43, 78, 76};
      break;
   case AGX_APPLE9_VIR_HSQRT_FACTOR:
      *d = (struct apple10_special){0xa2, false, 43, 78, 76};
      wide_result = true;
      break;
   case AGX_APPLE9_VIR_FSIN_FACTOR:
      half = false;
      *d = (struct apple10_special){0xa6, false, 43, 78, 76};
      break;
   case AGX_APPLE9_VIR_FEXP2: half = false; FALLTHROUGH;
   case AGX_APPLE9_VIR_HEXP2:
      *d = (struct apple10_special){0xa5, true, 70, 79, 76};
      break;
   case AGX_APPLE9_VIR_FLOG2: half = false; FALLTHROUGH;
   case AGX_APPLE9_VIR_HLOG2:
      *d = (struct apple10_special){0xa4, true, 70, 79, 76};
      break;
   case AGX_APPLE9_VIR_FROUND_EVEN: half = false; FALLTHROUGH;
   case AGX_APPLE9_VIR_HROUND_EVEN:
      *d = (struct apple10_special){0xa0, false, 43, 78, 76};
      break;
   case AGX_APPLE9_VIR_FFLOOR: half = false; FALLTHROUGH;
   case AGX_APPLE9_VIR_HFLOOR:
      *d = (struct apple10_special){0xa0, false, 43, 78, 76};
      *round = 1;
      break;
   case AGX_APPLE9_VIR_FCEIL: half = false; FALLTHROUGH;
   case AGX_APPLE9_VIR_HCEIL:
      *d = (struct apple10_special){0xa0, false, 43, 78, 76};
      *round = 2;
      break;
   case AGX_APPLE9_VIR_FTRUNC: half = false; FALLTHROUGH;
   case AGX_APPLE9_VIR_HTRUNC:
      *d = (struct apple10_special){0xa0, false, 43, 78, 76};
      *round = 3;
      break;
   default:
      return false;
   }
   *src16 = half;
   *dst16 = half && !wide_result;
   return true;
}

static bool
pack_special(const struct agx_apple9_vir_instr *I, unsigned dst,
             const struct apple10_operand *src, uint8_t *bytes)
{
   struct apple10_special d;
   unsigned round;
   bool src16, dst16;
   if (!special_desc((enum agx_apple9_vir_opcode)I->op, &d, &round, &src16,
                     &dst16) ||
       src->literal || src->half || dst > AGX_APPLE10_MAX_GPR)
      return false;
   static const uint8_t layout_a[10] = {
      0x27, 0x00, 0x04, 0x10, 0x22, 0x20, 0xa0, 0x02, 0x00, 0x00
   };
   static const uint8_t layout_b[10] = {
      0x27, 0x00, 0x04, 0x08, 0x22, 0x20, 0xa0, 0x02, 0x00, 0x00
   };
   memcpy(bytes, d.layout_b ? layout_b : layout_a, 10);
   bytes[6] = d.op;
   put_field(bytes, dst_bits, 7, dst);
   put_field(bytes, d.layout_b ? special_src_b : special_src_a, 7, src->value);
   if (src16)
      put_bit(bytes, 8, src->high);
   put_bit(bytes, 68, !src16);
   put_bit(bytes, 67, src16);
   put_bit(bytes, 69, src->release);
   if (d.layout_b) {
      put_bit(bytes, 25, !dst16);
      put_bit(bytes, 44, dst16);
   } else {
      put_bit(bytes, 27, !dst16);
      put_bit(bytes, 25, dst16);
   }
   put_bit(bytes, d.neg, a9_src_at(I, 0).neg);
   put_bit(bytes, d.abs, a9_src_at(I, 0).abs);
   put_bit(bytes, d.sat, I->saturate);
   if (d.op == 0xa0) {
      put_bit(bytes, 70, round & 1);
      put_bit(bytes, 71, round >> 1);
   }
   return true;
}

static bool
pack_bit_unary(const struct agx_apple9_vir_instr *I, unsigned dst,
               const struct apple10_operand *src, uint8_t *bytes)
{
   if (src->literal || src->half || dst > AGX_APPLE10_MAX_GPR)
      return false;
   switch (I->op) {
   case AGX_APPLE9_VIR_BIT_REVERSE: {
      static const uint8_t t[10] = {
         0x2f, 0x00, 0x00, 0x1a, 0x22, 0x00, 0xa9, 0x02, 0x00, 0x00
      };
      memcpy(bytes, t, 10);
      put_field(bytes, special_src_a, 7, src->value);
      put_bit(bytes, 67, 1);
      put_bit(bytes, 25, 1);
      put_bit(bytes, 34, src->release);
      break;
   }
   case AGX_APPLE9_VIR_UFIND_MSB: {
      static const uint8_t t[10] = {
         0x2f, 0x80, 0x00, 0x1a, 0x2a, 0x00, 0xab, 0x02, 0x00, 0x00
      };
      memcpy(bytes, t, 10);
      put_field(bytes, special_src_a, 7, src->value);
      put_bit(bytes, 67, 1);
      put_bit(bytes, 25, 1);
      put_bit(bytes, 69, src->release);
      break;
   }
   case AGX_APPLE9_VIR_BIT_COUNT: {
      static const uint8_t t[10] = {
         0x2f, 0x00, 0x00, 0x00, 0x32, 0x30, 0xaa, 0x02, 0x00, 0x00
      };
      memcpy(bytes, t, 10);
      put_field(bytes, popcount_src, 7, src->value);
      put_bit(bytes, 31, 1);
      put_bit(bytes, 44, 1);
      put_bit(bytes, 66, src->release);
      break;
   }
   default:
      return false;
   }
   put_field(bytes, dst_bits, 7, dst);
   put_bit(bytes, 8, 0);
   put_bit(bytes, 24, 0);
   return true;
}

/* Bitwise logic (10 bytes): truth table over (A, B) in bits 16 (1,1),
 * 33 (1,0), 43 (0,1), and 32 (0,0).
 * IAND = 0x8 (a & b), IANDN = 0x4 (a & ~b), IOR = 0xe (a | b), IXOR = 0x6 (a ^ b). */
static bool
pack_logic(enum agx_apple9_vir_opcode op, unsigned dst,
           const struct apple10_operand *a, const struct apple10_operand *b,
           bool wait_slot7, uint8_t *bytes)
{
   static const uint8_t fixed[] = {0, 1, 5, 17, 18, 36, 37, 45, 53, 55, 57};
   static const uint8_t a_desc[8] = {8, 9, 46, 47, 25, 27, 28, 29};
   static const uint8_t b_desc[8] = {70, 71, 72, 73, 74, 75, 76, 77};
   unsigned table;
   switch (op) {
   case AGX_APPLE9_VIR_IAND:  table = 0x8; break;
   case AGX_APPLE9_VIR_IANDN: table = 0x4; break;
   case AGX_APPLE9_VIR_IOR:   table = 0xe; break;
   case AGX_APPLE9_VIR_IXOR:  table = 0x6; break;
   default: return false;
   }
   if (a->literal || a->sext || b->sext || dst > AGX_APPLE10_MAX_GPR)
      return false;
   memset(bytes, 0, 10);
   put_bits_list(bytes, fixed, ARRAY_SIZE(fixed));
   put_field(bytes, dst_bits, 7, dst);
   put_bit(bytes, 44, 1);
   put_field(bytes, a_desc, 8, (a->value << 1) | (a->high ? 1u : 0u));
   put_bit(bytes, 31, !a->half);
   put_bit(bytes, 66, a->release);
   if (b->literal) {
      put_field(bytes, b_desc, 8, b->value);
      put_bit(bytes, 48, 1);
      put_bit(bytes, 49, 1);
      put_bit(bytes, 79, 1);
   } else {
      put_field(bytes, b_desc, 8, (b->value << 1) | (b->high ? 1u : 0u));
      put_bit(bytes, 79, !b->half);
      put_bit(bytes, 50, b->release);
   }
   put_bit(bytes, 16, (table >> 3) & 1u);
   put_bit(bytes, 33, (table >> 2) & 1u);
   put_bit(bytes, 43, (table >> 1) & 1u);
   put_bit(bytes, 32, table & 1u);
   put_bit(bytes, 3, wait_slot7);
   return true;
}

/* Native integer -> float / half conversions (af 02, 10 bytes):
 * U2F32, I2F32, U2F16, I2F16, U16_2F16, I16_2F16 (plus 16-bit half src). */
static bool
pack_int_to_float(const struct agx_apple9_vir_instr *I, unsigned dst,
                  const struct apple10_operand *src, uint8_t *bytes)
{
   static const uint8_t fixed[] = {
      0, 1, 2, 5, 33, 37, 47, 48, 49, 50, 51, 53, 55, 57
   };
   static const uint8_t src_desc[8] = {8, 9, 28, 29, 31, 30, 64, 65};
   bool dst_f32 = false, src_32 = true, is_signed = false;
   switch (I->op) {
   case AGX_APPLE9_VIR_U2F32:
      dst_f32 = true;
      src_32 = !src->half;
      is_signed = false;
      break;
   case AGX_APPLE9_VIR_I2F32:
      dst_f32 = true;
      src_32 = !src->half;
      is_signed = true;
      break;
   case AGX_APPLE9_VIR_U2F16:
      dst_f32 = false;
      src_32 = !src->half;
      is_signed = false;
      break;
   case AGX_APPLE9_VIR_I2F16:
      dst_f32 = false;
      src_32 = !src->half;
      is_signed = true;
      break;
   case AGX_APPLE9_VIR_U16_2F16:
      dst_f32 = false;
      src_32 = false;
      is_signed = false;
      break;
   case AGX_APPLE9_VIR_I16_2F16:
      dst_f32 = false;
      src_32 = false;
      is_signed = true;
      break;
   default:
      return false;
   }
   if (src->literal || dst > AGX_APPLE10_MAX_GPR)
      return false;
   memset(bytes, 0, 10);
   put_bits_list(bytes, fixed, ARRAY_SIZE(fixed));
   put_field(bytes, dst_bits, 7, dst);
   put_bit(bytes, 24, 0);
   put_bit(bytes, 25, dst_f32);
   put_field(bytes, src_desc, 8, (src->value << 1) | (src->high ? 1u : 0u));
   put_bit(bytes, 67, src_32);
   put_bit(bytes, 68, 0);
   put_bit(bytes, 70, is_signed);
   put_bit(bytes, 69, src->release);
   return true;
}

/* Native float / half -> integer conversions (ae 02, 10 bytes):
 * F2I32, F2U32, F2I16, F2U16, F2I8, F2U8 (both f32 and f16 sources). */
static bool
pack_float_to_int(const struct agx_apple9_vir_instr *I, bool negate,
                  unsigned dst, const struct apple10_operand *src,
                  uint8_t *bytes)
{
   static const uint8_t fixed[] = {
      0, 1, 2, 5, 27, 28, 33, 37, 49, 50, 51, 53, 55, 57, 72
   };
   static const uint8_t src_desc[8] = {8, 9, 29, 30, 31, 47, 64, 65};
   bool w32 = false, b8 = false, b70 = false, b71 = false, b73 = false;
   switch (I->op) {
   case AGX_APPLE9_VIR_F2I32: w32 = true;  b70 = true;  b71 = false; b73 = false; break;
   case AGX_APPLE9_VIR_F2U32: w32 = true;  b70 = false; b71 = true;  b73 = true;  break;
   case AGX_APPLE9_VIR_F2I16: w32 = false; b70 = false; b71 = false; b73 = true;  break;
   case AGX_APPLE9_VIR_F2U16: w32 = false; b70 = false; b71 = true;  b73 = false; break;
   case AGX_APPLE9_VIR_F2I8:  w32 = false; b8 = true;   b70 = false; b71 = false; b73 = false; break;
   case AGX_APPLE9_VIR_F2U8:  w32 = false; b8 = true;   b70 = true;  b71 = false; b73 = true;  break;
   default:
      return false;
   }
   if (src->literal || dst > AGX_APPLE10_MAX_GPR)
      return false;
   memset(bytes, 0, 10);
   put_bits_list(bytes, fixed, ARRAY_SIZE(fixed));
   put_field(bytes, dst_bits, 7, dst);
   put_bit(bytes, 24, 0);
   put_bit(bytes, 25, w32);
   put_bit(bytes, 35, b8);
   put_field(bytes, src_desc, 8, (src->value << 1) | (src->high ? 1u : 0u));
   put_bit(bytes, 67, src->half);
   put_bit(bytes, 68, !src->half);
   put_bit(bytes, 70, b70);
   put_bit(bytes, 71, b71);
   put_bit(bytes, 73, b73);
   put_bit(bytes, 43, negate);
   put_bit(bytes, 69, src->release);
   return true;
}

/* Execution-mask operations. */
enum { CF_PUSH = 1, CF_POP = 3, CF_ELSE = 5, CF_LOOP_UPDATE = 7 };
enum { CF_TRUE = 6 };

static bool
pack_stack_op(uint8_t *bytes, unsigned *length, unsigned op, unsigned source,
              bool invert, unsigned count, bool brk)
{
   static const uint8_t count_lo[4][2] = {{0, 1}, {0, 0}, {1, 0}, {1, 1}};
   if (source > 7 || count > 7 || (count >= 4 && op != CF_POP && !brk))
      return false;
   memset(bytes, 0, 8);
   bytes[0] = (op << 4) | 0x0e;
   bytes[3] = 0x0e;
   if (op == CF_POP || op == CF_ELSE) {
      bytes[1] |= 0x03;
      bytes[2] |= 0x40;
   }
   for (unsigned i = 0; i < 3; ++i)
      put_bit(bytes, 12 + i, (source >> i) & 1u);
   put_bit(bytes, 17, invert);
   put_bit(bytes, 20, brk);
   put_bit(bytes, 7, count_lo[count & 3][0]);
   put_bit(bytes, 19, count_lo[count & 3][1]);
   *length = 4;
   if (count >> 2) {
      bytes[2] |= 0x01;
      bytes[4] = count >> 2;
      *length = 8;
   }
   return true;
}

bool
agx_apple10_encode_branch(uint8_t bytes[10], bool any, int64_t displacement)
{
   return agx_apple10_encode_rel_target(bytes, any ? 0x5e : 0x3e, displacement);
}

static bool
is_control(const struct agx_apple9_vir_instr *I)
{
   switch (I->op) {
   case AGX_APPLE9_VIR_EXEC_MASK_PUSH:
   case AGX_APPLE9_VIR_EXEC_MASK_ELSE:
   case AGX_APPLE9_VIR_EXEC_MASK_POP:
   case AGX_APPLE9_VIR_LOOP_MASK_PUSH:
   case AGX_APPLE9_VIR_LOOP_MASK_POP:
   case AGX_APPLE9_VIR_LOOP_MASK_UPDATE:
   case AGX_APPLE9_VIR_BREAK_MASK_UNWIND:
   case AGX_APPLE9_VIR_JMP_EXEC_ANY:
   case AGX_APPLE9_VIR_JMP_EXEC_NONE:
      return true;
   default:
      return false;
   }
}

static bool
pack_control(const struct agx_apple9_vir_instr *I, uint8_t *bytes,
             unsigned *length)
{
   const uint32_t imm = I->immediate;
   if (I->nr_srcs)
      return false;
   switch (I->op) {
   case AGX_APPLE9_VIR_EXEC_MASK_PUSH: {
      const unsigned selector = imm & 0xffu;
      if ((imm & ~(0xffu | AGX_APPLE9_EXEC_MASK_INVERT)) ||
          selector < AGX_APPLE9_EXEC_MASK_SOURCE(0) ||
          selector > AGX_APPLE9_EXEC_MASK_SOURCE(7) ||
          (selector - AGX_APPLE9_EXEC_MASK_SOURCE(0)) % 4)
         return false;
      return pack_stack_op(bytes, length, CF_PUSH,
                           (selector - AGX_APPLE9_EXEC_MASK_SOURCE(0)) / 4,
                           !!(imm & AGX_APPLE9_EXEC_MASK_INVERT), 1, false);
   }
   case AGX_APPLE9_VIR_EXEC_MASK_ELSE:
      return !imm && pack_stack_op(bytes, length, CF_ELSE, CF_TRUE, false, 1, false);
   case AGX_APPLE9_VIR_EXEC_MASK_POP:
      return !imm && pack_stack_op(bytes, length, CF_POP, 0, false, 1, false);
   case AGX_APPLE9_VIR_LOOP_MASK_PUSH:
      return !imm && pack_stack_op(bytes, length, CF_PUSH, CF_TRUE, false, 2, false);
   case AGX_APPLE9_VIR_LOOP_MASK_POP:
      return !imm && pack_stack_op(bytes, length, CF_POP, 0, false, 2, false);
   case AGX_APPLE9_VIR_LOOP_MASK_UPDATE: {
      const unsigned selector = imm & ~AGX_APPLE9_LOOP_MASK_INVERT;
      if (imm > UINT8_MAX || selector < AGX_APPLE9_LOOP_MASK_PREDICATE(0) ||
          selector > AGX_APPLE9_LOOP_MASK_PREDICATE(AGX_APPLE9_PREDICATE_BANK_COUNT - 1) ||
          (selector - AGX_APPLE9_LOOP_MASK_PREDICATE(0)) % 4)
         return false;
      return pack_stack_op(bytes, length, CF_LOOP_UPDATE,
                           (selector - AGX_APPLE9_LOOP_MASK_PREDICATE(0)) / 4,
                           !!(imm & AGX_APPLE9_LOOP_MASK_INVERT), 2, false);
   }
   case AGX_APPLE9_VIR_BREAK_MASK_UNWIND: {
      const unsigned scopes = AGX_APPLE9_BREAK_SCOPE_TAG(imm);
      const unsigned bank = AGX_APPLE9_BREAK_PREDICATE_BANK(imm);
      if ((imm >> 16) || scopes < 2 || bank >= AGX_APPLE9_PREDICATE_BANK_COUNT)
         return false;
      return pack_stack_op(bytes, length, CF_PUSH, bank, false, scopes, true);
   }
   case AGX_APPLE9_VIR_JMP_EXEC_ANY:
   case AGX_APPLE9_VIR_JMP_EXEC_NONE:
      *length = 10;
      return agx_apple10_encode_branch(bytes,
                                       I->op == AGX_APPLE9_VIR_JMP_EXEC_ANY,
                                       (int32_t)imm);
   default:
      return false;
   }
}

/* Unified Apple10 memory load/store (14 bytes = 4B HEAD + 10B PART) for
 * device, threadgroup (shared, PART bit 1), and thread (private, PART bit 17)
 * across 8/16/32-bit x 1/2/3/4 components. */
static bool
pack_memory_unified(const struct agx_apple9_vir_instr *I, uint8_t *bytes)
{
   static const uint8_t head_reg[6] = {4, 5, 6, 7, 22, 23};
   static const uint8_t head_base[7] = {9, 10, 11, 12, 13, 14, 15};
   static const uint8_t head_index[7] = {25, 26, 27, 28, 29, 30, 31};
   static const uint8_t slot_bits[3] = {3, 4, 20};
   static const uint8_t comp_bits[4] = {5, 6, 11, 33};
   static const uint8_t scale_bits[3] = {29, 30, 39};
   static const uint8_t offset_bits[16] = {
      21, 22, 23, 24, 25, 26, 27, 28, 72, 73, 74, 75, 76, 77, 78, 79
   };
   static const uint8_t wait_bits[8] = {13, 14, 15, 45, 46, 47, 62, 63};
   static const uint8_t comp_code[5] = {0, 0, 5, 6, 7};
   static const uint8_t scale_code[5] = {1, 4, 2, 3, 0};
   static const uint8_t load_part[10] = {
      0x18, 0x02, 0x10, 0xc0, 0x41, 0x00, 0x80, 0x00, 0x00, 0x00
   };
   static const uint8_t store_part[10] = {
      0x01, 0x00, 0x10, 0x80, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00
   };

   const bool is_device = I->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
                          I->op == AGX_APPLE9_VIR_DEVICE_STORE;
   const bool is_shared = I->op == AGX_APPLE9_VIR_SHARED_LOAD ||
                          I->op == AGX_APPLE9_VIR_SHARED_STORE;
   const bool is_private = I->op == AGX_APPLE9_VIR_PRIVATE_LOAD ||
                           I->op == AGX_APPLE9_VIR_PRIVATE_STORE;
   if (!is_device && !is_shared && !is_private)
      return false;

   const bool load = I->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
                     I->op == AGX_APPLE9_VIR_SHARED_LOAD ||
                     I->op == AGX_APPLE9_VIR_PRIVATE_LOAD;
   const bool table = is_device && I->u.mem.setup_table_load;
   const bool pointer = is_device && agx_apple9_device_load_is_pointer(I);
   const bool indirect = load ? agx_apple9_device_load_is_indirect(I)
                              : agx_apple9_device_store_is_indirect(I);

   const unsigned bits = I->u.mem.bits ? I->u.mem.bits : 32u;
   const unsigned components =
      I->u.mem.components ? I->u.mem.components
                          : (load ? MAX2((unsigned)I->dst.comps, 1u) : 1u);
   const bool u16_vec = bits == 16 && (components == 2 || components == 4);
   const unsigned gprs = u16_vec ? components / 2 : components;
   const unsigned data_srcs = load ? 0 : gprs;

   if (components < 1 || components > 4 ||
       (bits != 8 && bits != 16 && bits != 32) ||
       (components > 1 && bits != 32 && !u16_vec))
      return false;

   unsigned shift;
   int offset;
   if (is_device) {
      shift = I->u.mem.index_shift;
      offset = I->u.mem.offset;
   } else if (is_shared) {
      /* Must match agx_compile_apple9_isel.c shared address shift. */
      if (bits == 8)
         shift = 0;
      else if (bits == 16)
         shift = components == 1 ? 1 : (components == 2 ? 2 : 3);
      else
         shift = components == 1 ? 2 : (components == 2 ? 3 : 4);
      offset = I->u.mem.offset;
   } else {
      /* Private scratch: u32x3 and u32x4 use byte-scaled index (shift 0). */
      if (I->immediate >= 8192u)
         return false;
      if (bits == 8)
         shift = 0;
      else if (bits == 16)
         shift = 1;
      else
         shift = components == 1 ? 2 : (components == 2 ? 3 : 0);
      offset = 4 * (int)I->immediate;
   }

   if (shift > 4 || (offset & ((int)(bits / 8) - 1)) ||
       offset < INT16_MIN || offset > INT16_MAX)
      return false;

   unsigned reg;
   if (load) {
      if (!a9_dst_is_gpr(I->dst) || I->dst.comps != gprs ||
          I->producer_scoreboard_slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
          I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      reg = I->dst.value;
   } else {
      if (I->nr_srcs < gprs || !a9_src_is_gpr(a9_src_at(I, 0)))
         return false;
      reg = a9_src_at(I, 0).value;
      for (unsigned c = 1; c < gprs; ++c) {
         const struct a9_src ds = a9_src_at(I, c);
         if (!a9_src_is_gpr(ds) || ds.value != reg + c)
            return false;
      }
   }
   if (reg + gprs > AGX_APPLE10_GPR_COUNT)
      return false;

   unsigned base = 0, index = 0, expected_srcs = 0;
   bool gpr_base = false, has_index = false, release_index = false;
   if (table) {
      if (!load || bits != 32 || (components != 1 && components != 2))
         return false;
      expected_srcs = 0;
      base = 2;
      gpr_base = true;
      has_index = false;
   } else if (pointer) {
      if (!load || I->u.mem.index_shift != 0)
         return false;
      expected_srcs = 2;
      if (I->nr_srcs != 2 || !a9_src_is_gpr(a9_src_at(I, 0)) ||
          !a9_src_is_gpr(a9_src_at(I, 1)))
         return false;
      base = a9_src_at(I, 0).value;
      if (a9_src_at(I, 1).value != base + 1)
         return false;
      gpr_base = true;
      has_index = false;
   } else {
      expected_srcs = data_srcs + 1 + (indirect ? 2 : 0);
      if (I->nr_srcs != expected_srcs)
         return false;
      const struct a9_src idx_src = a9_src_at(I, data_srcs);
      if (!a9_src_is_gpr(idx_src))
         return false;
      index = idx_src.value;
      has_index = true;
      /* Never release index if a store's data shares that register or base does. */
      bool index_aliased = false;
      if (!load && index >= reg && index < reg + gprs)
         index_aliased = true;
      if (indirect) {
         const struct a9_src b0 = a9_src_at(I, data_srcs + 1);
         const struct a9_src b1 = a9_src_at(I, data_srcs + 2);
         if (!a9_src_is_gpr(b0) || !a9_src_is_gpr(b1) ||
             b1.value != b0.value + 1)
            return false;
         base = b0.value;
         gpr_base = true;
         if (index == base || index == base + 1)
            index_aliased = true;
      } else if (is_private) {
         base = 0;
         gpr_base = false;
      } else {
         base = 2u * I->immediate;
         gpr_base = false;
      }
      release_index = idx_src.kill && !index_aliased;
   }
   if (I->nr_srcs != expected_srcs ||
       (gpr_base ? (base + 1u >= AGX_APPLE10_GPR_COUNT) : (base > 126u)) ||
       index > AGX_APPLE10_MAX_GPR)
      return false;

   if (util_bitcount(I->wait_mask) > 1 || (I->wait_mask & ~BITFIELD_MASK(6)))
      return false;
   const unsigned wait_code = I->wait_mask ? (unsigned)ffs(I->wait_mask) : 0u;

   memset(bytes, 0, 14);
   bytes[0] = 0x07;
   bytes[2] = 0x03;
   put_field(bytes, head_reg, 6, reg);
   put_bit(bytes, 3, bits == 32);
   put_field(bytes, head_base, 7, base);
   put_field(bytes, head_index, 7, index);

   uint8_t *part = bytes + 4;
   memcpy(part, load ? load_part : store_part, 10);
   if (is_device && I->memory_coherent)
      put_bit(part, 19, 1);
   if (is_shared)
      put_bit(part, 1, 1);
   if (is_private)
      put_bit(part, 17, 1);
   put_bit(part, 7, gpr_base);
   put_bit(part, 12, reg >> 6);
   put_bit(part, 9, has_index);
   put_bit(part, 10, has_index ? release_index : true);
   if (load) {
      put_field(part, slot_bits, 3, I->producer_scoreboard_slot - 1u);
   } else {
      bool data_aliased = has_index && index == reg;
      if (indirect && (base == reg || base + 1 == reg))
         data_aliased = true;
      put_bit(part, 20, gprs == 1 && components == 1 &&
                        a9_src_at(I, 0).kill && !data_aliased);
   }
   put_bit(part, 42, bits == 8);
   put_field(part, comp_bits, 4, comp_code[components]);
   put_field(part, scale_bits, 3, scale_code[shift]);
   put_field(part, offset_bits, 16, (uint32_t)offset & 0xffffu);
   if (wait_code)
      put_field(part, wait_bits, 8, wait_code);
   return true;
}

/* Spill store / fill (8 bytes, word slots 0..511). */
static const uint8_t spill_wait_bits[6] = {10, 11, 12, 13, 14, 63};

static bool
pack_spill(const struct agx_apple9_vir_instr *I, uint8_t *bytes)
{
   static const uint8_t store_tmpl[8] = {
      0x23, 0x00, 0x07, 0x00, 0x26, 0xe0, 0xa4, 0x02
   };
   static const uint8_t fill_tmpl[8] = {
      0x24, 0x80, 0x21, 0x02, 0x26, 0x00, 0xad, 0x02
   };
   static const uint8_t store_slot[9] = {4, 59, 60, 7, 61, 23, 19, 20, 62};
   static const uint8_t store_src[7] = {9, 27, 28, 29, 30, 31, 48};
   static const uint8_t store_prod[3] = {44, 45, 46};
   static const uint8_t fill_slot[9] = {9, 27, 28, 25, 30, 31, 29, 49, 62};
   static const uint8_t fill_prod[3] = {40, 41, 42};
   const bool store = I->op == AGX_APPLE9_VIR_SPILL_STORE;
   const unsigned prod = I->producer_scoreboard_slot;
   if (I->immediate > 511 || prod < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
       prod > AGX_APPLE9_SCOREBOARD_SLOT_6 ||
       (I->wait_mask & ~BITFIELD_MASK(6)))
      return false;
   if (store) {
      if (I->nr_srcs != 1 || !a9_src_is_gpr(a9_src_at(I, 0)) ||
          a9_src_at(I, 0).value > AGX_APPLE10_MAX_GPR)
         return false;
      memcpy(bytes, store_tmpl, 8);
      put_field(bytes, store_src, 7, a9_src_at(I, 0).value);
      put_field(bytes, store_slot, 9, I->immediate);
      put_bit(bytes, 47, 1);
      put_bit(bytes, 50, 1);
      put_bit(bytes, 34, a9_src_at(I, 0).kill);
      put_field(bytes, store_prod, 3, prod - 1u);
   } else {
      if (I->nr_srcs || !a9_dst_is_gpr(I->dst) ||
          I->dst.value > AGX_APPLE10_MAX_GPR)
         return false;
      memcpy(bytes, fill_tmpl, 8);
      put_field(bytes, dst_bits, 7, I->dst.value);
      put_field(bytes, fill_slot, 9, I->immediate);
      put_bit(bytes, 33, 1);
      put_bit(bytes, 34, 0);
      put_field(bytes, fill_prod, 3, prod - 1u);
   }
   for (unsigned i = 0; i < 6; ++i) {
      if (I->wait_mask & BITFIELD_BIT(i))
         put_bit(bytes, spill_wait_bits[i], 1);
   }
   return true;
}

/* Device / threadgroup atomics (12 bytes). */
static bool
pack_atomic(const struct agx_apple9_vir_instr *I, uint8_t *bytes)
{
   static const uint8_t head_reg[6] = {4, 5, 6, 7, 22, 23};
   static const uint8_t head_base[7] = {9, 10, 11, 12, 13, 14, 15};
   static const uint8_t head_index[7] = {25, 26, 27, 28, 29, 30, 31};
   static const uint8_t slot_bits[3] = {3, 4, 20};
   static const uint8_t op_bits[4] = {5, 11, 19, 60};
   static const uint8_t data_bits[7] = {41, 42, 43, 44, 45, 46, 47};
   static const uint8_t wait_bits[6] = {13, 14, 15, 61, 62, 63};
   static const uint8_t part_template[8] = {0, 0, 0x04, 0x80, 0x10, 0, 0, 0};

   const bool shared = I->op == AGX_APPLE9_VIR_SHARED_ATOMIC;
   const bool indirect = agx_apple9_device_atomic_is_indirect(I);
   const unsigned components =
      I->u.mem.atomic_op == AGX_APPLE9_ATOMIC_CMPXCHG ? 2u : 1u;
   const bool returning = shared || !I->u.mem.atomic_discard;
   const unsigned bits = I->u.mem.bits ? I->u.mem.bits : 32u;
   if (I->nr_srcs != components + 1 + (indirect ? 2 : 0) ||
       bits != 32 || (I->u.mem.components && I->u.mem.components != components))
      return false;

   if (!a9_src_is_gpr(a9_src_at(I, 0)))
      return false;
   const unsigned data = a9_src_at(I, 0).value;
   if (components == 2 && (!a9_src_is_gpr(a9_src_at(I, 1)) ||
                           a9_src_at(I, 1).value != data + 1))
      return false;
   const struct a9_src idx_src = a9_src_at(I, components);
   if (!a9_src_is_gpr(idx_src))
      return false;
   const unsigned index = idx_src.value;
   unsigned base = 2u * I->immediate;
   if (indirect) {
      const struct a9_src b0 = a9_src_at(I, components + 1);
      const struct a9_src b1 = a9_src_at(I, components + 2);
      if (!a9_src_is_gpr(b0) || !a9_src_is_gpr(b1) || b1.value != b0.value + 1)
         return false;
      base = b0.value;
   }
   unsigned reg = data;
   if (returning) {
      if (!a9_dst_is_gpr(I->dst) ||
          I->producer_scoreboard_slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
          I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      reg = I->dst.value;
   }
   if (reg > AGX_APPLE10_MAX_GPR || data + components > AGX_APPLE10_GPR_COUNT ||
       index > AGX_APPLE10_MAX_GPR || base > 127 ||
       util_bitcount(I->wait_mask) > 1 || (I->wait_mask & ~BITFIELD_MASK(6)))
      return false;
   const unsigned wait_code = I->wait_mask ? (unsigned)ffs(I->wait_mask) : 0u;

   bool index_aliased = (index >= data && index < data + components) ||
                        (indirect && (index == base || index == base + 1));
   bool data_aliased = (data == index) ||
                       (indirect && (data == base || data == base + 1));

   memset(bytes, 0, 12);
   bytes[0] = 0x07;
   bytes[2] = 0x03;
   put_field(bytes, head_reg, 6, reg & 63u);
   put_bit(bytes, 3, 1);
   put_field(bytes, head_base, 7, base);
   put_field(bytes, head_index, 7, index);
   uint8_t *part = bytes + 4;
   memcpy(part, part_template, sizeof(part_template));
   put_bit(part, 12, reg >> 6);
   put_bit(part, 0, returning);
   put_bit(part, 1, shared);
   put_bit(part, 7, indirect);
   put_bit(part, 9, 1);
   put_bit(part, 10, idx_src.kill && !index_aliased);
   if (returning)
      put_field(part, slot_bits, 3, I->producer_scoreboard_slot - 1u);
   put_field(part, op_bits, 4, I->u.mem.atomic_op & 0xfu);
   put_bit(part, 30, 1); /* scale code 2: 4-byte word index */
   put_field(part, data_bits, 7, data);
   put_bit(part, 39, a9_src_at(I, 0).kill && components == 1 && !data_aliased);
   put_field(part, wait_bits, 6, wait_code);
   return true;
}

/* Texture sampling & texel fetch templates (up to 22 bytes). */
struct g17g_tex_template {
   const char *key;
   uint8_t length;
   uint8_t bytes[22];
};

static const struct g17g_tex_template g17g_tex_templates[] = {
   {"s_2d_l0", 22, {0x0f, 0x04, 0x12, 0x00, 0x41, 0x80, 0x00, 0x21, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_l0_o", 22, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x00, 0x21, 0x01, 0x08, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_lv", 22, {0x0f, 0x07, 0x12, 0x00, 0x45, 0x80, 0x00, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_lv_o", 22, {0x0f, 0x07, 0x12, 0x00, 0x45, 0x80, 0x03, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_gr", 22, {0x0f, 0x06, 0x12, 0x00, 0x41, 0x80, 0x01, 0x61, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_gr_o", 22, {0x0f, 0x06, 0x12, 0x00, 0x41, 0x80, 0x00, 0x61, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2da_l0", 22, {0x0f, 0x04, 0x12, 0x00, 0x45, 0x80, 0x00, 0x41, 0x01, 0x08, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2da_l0_o", 22, {0x0f, 0x07, 0x12, 0x00, 0x45, 0x80, 0x00, 0x41, 0x01, 0x10, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2da_lv", 22, {0x0f, 0x04, 0x12, 0x00, 0x41, 0x80, 0x00, 0x61, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2da_lv_o", 22, {0x0f, 0x04, 0x12, 0x00, 0x41, 0x80, 0x03, 0x61, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2da_gr", 22, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x00, 0x81, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2da_gr_o", 22, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x03, 0x81, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_3d_l0", 22, {0x0f, 0x05, 0x12, 0x00, 0x45, 0x80, 0x03, 0x41, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_3d_l0_o", 22, {0x0f, 0x04, 0x12, 0x00, 0x41, 0x80, 0x00, 0x41, 0x01, 0x10, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x03, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_3d_lv", 22, {0x0f, 0x05, 0x12, 0x00, 0x45, 0x80, 0x02, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_3d_lv_o", 22, {0x0f, 0x05, 0x12, 0x00, 0x45, 0x80, 0x01, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x03, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_3d_gr", 22, {0x0f, 0x07, 0x12, 0x00, 0x45, 0x80, 0x02, 0x61, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_3d_gr_o", 22, {0x0f, 0x07, 0x12, 0x00, 0x45, 0x80, 0x01, 0x61, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x03, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cube_l0", 22, {0x0f, 0x05, 0x12, 0x00, 0x41, 0x80, 0x02, 0x21, 0x01, 0x08, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cube_lv", 22, {0x0f, 0x04, 0x12, 0x00, 0x41, 0x80, 0x02, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cube_gr", 22, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x02, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cubea_l0", 22, {0x0f, 0x06, 0x12, 0x00, 0x45, 0x80, 0x03, 0x21, 0x01, 0x08, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cubea_lv", 22, {0x0f, 0x04, 0x12, 0x00, 0x41, 0x80, 0x00, 0x21, 0x01, 0x08, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cubea_gr", 22, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x00, 0x21, 0x01, 0x08, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_grm", 22, {0x0f, 0x04, 0x12, 0x00, 0x45, 0x80, 0x01, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_imp", 22, {0x0f, 0x06, 0x16, 0x00, 0x41, 0x80, 0x00, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_imp_o", 22, {0x0f, 0x06, 0x16, 0x00, 0x41, 0x80, 0x03, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x80, 0xf1, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_bias", 22, {0x0f, 0x06, 0x16, 0x00, 0x45, 0x80, 0x01, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_biasi", 22, {0x0f, 0x05, 0x16, 0x00, 0x45, 0x80, 0x00, 0x21, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_mlci", 22, {0x0f, 0x07, 0x16, 0x00, 0x41, 0x80, 0x00, 0x21, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_mlc", 22, {0x0f, 0x05, 0x16, 0x00, 0x45, 0x80, 0x00, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2d_bmlc", 22, {0x0f, 0x04, 0x16, 0x00, 0x41, 0x80, 0x02, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"c_2d_l0", 14, {0x0f, 0x05, 0x12, 0x00, 0x41, 0x80, 0x00, 0x41, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"c_2d_l0_o", 22, {0x0f, 0x04, 0x12, 0x00, 0x45, 0x80, 0x00, 0x41, 0x01, 0x08, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"c_2d_lv", 10, {0x0f, 0x04, 0x12, 0x00, 0x41, 0x80, 0x01, 0x21, 0x00, 0x18}},
   {"c_2d_lv_o", 22, {0x0f, 0x04, 0x12, 0x00, 0x41, 0x80, 0x00, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"c_2d_gr", 10, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x01, 0x61, 0x00, 0x18}},
   {"c_2d_gr_o", 22, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x00, 0x61, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"c_2da_l0", 14, {0x0f, 0x05, 0x12, 0x00, 0x45, 0x80, 0x00, 0x61, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00}},
   {"c_2da_l0_o", 22, {0x0f, 0x04, 0x12, 0x00, 0x41, 0x80, 0x01, 0x61, 0x01, 0x10, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"c_2da_lv", 14, {0x0f, 0x05, 0x12, 0x00, 0x41, 0x80, 0x00, 0x81, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"c_2da_lv_o", 22, {0x0f, 0x05, 0x12, 0x00, 0x41, 0x80, 0x03, 0x81, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"c_2da_gr", 14, {0x0f, 0x04, 0x12, 0x00, 0x45, 0x80, 0x00, 0x81, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"c_2da_gr_o", 22, {0x0f, 0x04, 0x12, 0x00, 0x45, 0x80, 0x03, 0x81, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"c_cube_l0", 14, {0x0f, 0x06, 0x12, 0x00, 0x41, 0x80, 0x02, 0x21, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00}},
   {"c_cube_lv", 14, {0x0f, 0x05, 0x12, 0x00, 0x41, 0x80, 0x02, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"c_cubea_l0", 14, {0x0f, 0x07, 0x12, 0x00, 0x45, 0x80, 0x03, 0x21, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00}},
   {"c_cubea_lv", 14, {0x0f, 0x05, 0x12, 0x00, 0x41, 0x80, 0x00, 0x21, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00}},
   {"g_2d", 14, {0x0f, 0x06, 0x12, 0x00, 0x41, 0x80, 0x00, 0x21, 0x01, 0x18, 0x10, 0x00, 0x00, 0x00}},
   {"g_2d_o", 22, {0x0f, 0x06, 0x12, 0x00, 0x41, 0x80, 0x03, 0x21, 0x01, 0x18, 0x11, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"g_2da", 14, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x03, 0x41, 0x01, 0x18, 0x10, 0x00, 0x00, 0x00}},
   {"g_2da_o", 22, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x02, 0x41, 0x01, 0x00, 0x13, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"g_cube", 14, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x01, 0x21, 0x01, 0x00, 0x12, 0x00, 0x00, 0x00}},
   {"g_cubea", 14, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x03, 0x21, 0x01, 0x00, 0x12, 0x00, 0x00, 0x00}},
   {"gc_2d", 14, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x00, 0x41, 0x01, 0x18, 0x10, 0x00, 0x00, 0x00}},
   {"gc_2d_o", 22, {0x0f, 0x07, 0x12, 0x00, 0x41, 0x80, 0x03, 0x41, 0x01, 0x18, 0x11, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"gc_2da", 14, {0x0f, 0x04, 0x12, 0x00, 0x45, 0x80, 0x03, 0x61, 0x01, 0x18, 0x10, 0x00, 0x00, 0x00}},
   {"gc_2da_o", 22, {0x0f, 0x04, 0x12, 0x00, 0x45, 0x80, 0x02, 0x61, 0x01, 0x00, 0x13, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"gc_cube", 14, {0x0f, 0x04, 0x12, 0x00, 0x45, 0x80, 0x01, 0x21, 0x01, 0x00, 0x12, 0x00, 0x00, 0x00}},
   {"gc_cubea", 14, {0x0f, 0x04, 0x12, 0x00, 0x45, 0x80, 0x03, 0x21, 0x01, 0x00, 0x12, 0x00, 0x00, 0x00}},
   {"q_2d", 10, {0x0f, 0x06, 0x16, 0x01, 0x41, 0x80, 0x00, 0x21, 0x00, 0x18}},
   {"s_2d_bias_o", 22, {0x0f, 0x06, 0x16, 0x00, 0x45, 0x80, 0x00, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"qu_2d", 10, {0x0f, 0x06, 0x16, 0x01, 0x41, 0x80, 0x20, 0x21, 0x00, 0x18}},
   {"s_2da_imp", 22, {0x0f, 0x07, 0x16, 0x00, 0x41, 0x80, 0x03, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2da_imp_o", 22, {0x0f, 0x07, 0x16, 0x00, 0x41, 0x80, 0x02, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2da_bias", 22, {0x0f, 0x07, 0x16, 0x00, 0x45, 0x80, 0x00, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2da_bias_o", 22, {0x0f, 0x07, 0x16, 0x00, 0x45, 0x80, 0x03, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2da_mlc", 22, {0x0f, 0x06, 0x16, 0x00, 0x45, 0x80, 0x03, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2da_bmlc", 22, {0x0f, 0x05, 0x16, 0x00, 0x41, 0x80, 0x01, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_2da_grm", 22, {0x0f, 0x05, 0x12, 0x00, 0x45, 0x80, 0x00, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"q_2da", 10, {0x0f, 0x06, 0x16, 0x01, 0x41, 0x80, 0x00, 0x21, 0x00, 0x18}},
   {"qu_2da", 10, {0x0f, 0x06, 0x16, 0x01, 0x41, 0x80, 0x20, 0x21, 0x00, 0x18}},
   {"s_3d_imp", 22, {0x0f, 0x06, 0x16, 0x00, 0x41, 0x80, 0x02, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_3d_imp_o", 22, {0x0f, 0x06, 0x16, 0x00, 0x41, 0x80, 0x01, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x01, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_3d_bias", 22, {0x0f, 0x05, 0x16, 0x00, 0x41, 0x80, 0x03, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_3d_bias_o", 22, {0x0f, 0x05, 0x16, 0x00, 0x41, 0x80, 0x02, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x01, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_3d_mlc", 22, {0x0f, 0x04, 0x16, 0x00, 0x45, 0x80, 0x02, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_3d_bmlc", 22, {0x0f, 0x06, 0x16, 0x00, 0x41, 0x80, 0x03, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_3d_grm", 22, {0x0f, 0x04, 0x12, 0x00, 0x41, 0x80, 0x03, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"q_3d", 10, {0x0f, 0x06, 0x16, 0x01, 0x41, 0x80, 0x02, 0x21, 0x00, 0x18}},
   {"qu_3d", 10, {0x0f, 0x06, 0x16, 0x01, 0x41, 0x80, 0x22, 0x21, 0x00, 0x18}},
   {"s_cube_imp", 22, {0x0f, 0x07, 0x16, 0x00, 0x41, 0x80, 0x01, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cube_bias", 22, {0x0f, 0x07, 0x16, 0x00, 0x45, 0x80, 0x02, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cube_mlc", 22, {0x0f, 0x06, 0x16, 0x00, 0x45, 0x80, 0x01, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cube_bmlc", 22, {0x0f, 0x05, 0x16, 0x00, 0x41, 0x80, 0x03, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cube_grm", 22, {0x0f, 0x05, 0x12, 0x00, 0x45, 0x80, 0x02, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"q_cube", 14, {0x0f, 0x07, 0x16, 0x01, 0x41, 0x80, 0x01, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"qu_cube", 14, {0x0f, 0x07, 0x16, 0x01, 0x41, 0x80, 0x21, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"s_cubea_imp", 22, {0x0f, 0x07, 0x16, 0x00, 0x41, 0x80, 0x03, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cubea_bias", 22, {0x0f, 0x07, 0x16, 0x00, 0x45, 0x80, 0x00, 0x21, 0x01, 0x08, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cubea_mlc", 22, {0x0f, 0x06, 0x16, 0x00, 0x45, 0x80, 0x03, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cubea_bmlc", 22, {0x0f, 0x05, 0x16, 0x00, 0x41, 0x80, 0x01, 0x21, 0x01, 0x08, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"s_cubea_grm", 22, {0x0f, 0x05, 0x12, 0x00, 0x45, 0x80, 0x00, 0x41, 0x01, 0x08, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
   {"q_cubea", 10, {0x0f, 0x06, 0x16, 0x01, 0x45, 0x80, 0x01, 0x21, 0x00, 0x10}},
   {"qu_cubea", 10, {0x0f, 0x06, 0x16, 0x01, 0x45, 0x80, 0x21, 0x21, 0x00, 0x10}},
   {"c_2d_imp", 10, {0x0f, 0x07, 0x16, 0x00, 0x41, 0x80, 0x00, 0x21, 0x00, 0x18}},
   {"c_2d_imp_o", 22, {0x0f, 0x07, 0x16, 0x00, 0x41, 0x80, 0x03, 0x21, 0x01, 0x18, 0x01, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"c_2d_bias", 10, {0x0f, 0x07, 0x16, 0x00, 0x45, 0x80, 0x01, 0x21, 0x00, 0x18}},
   {"c_2d_bias_o", 22, {0x0f, 0x07, 0x16, 0x00, 0x45, 0x80, 0x00, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"c_2d_mlc", 10, {0x0f, 0x06, 0x16, 0x00, 0x45, 0x80, 0x00, 0x21, 0x00, 0x18}},
   {"c_2d_bmlc", 10, {0x0f, 0x05, 0x16, 0x00, 0x41, 0x80, 0x02, 0x21, 0x00, 0x18}},
   {"c_2da_imp", 10, {0x0f, 0x04, 0x16, 0x00, 0x45, 0x80, 0x03, 0x21, 0x00, 0x18}},
   {"c_2da_imp_o", 22, {0x0f, 0x04, 0x16, 0x00, 0x45, 0x80, 0x02, 0x21, 0x01, 0x00, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"c_2da_bias", 14, {0x0f, 0x04, 0x16, 0x00, 0x41, 0x80, 0x01, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"c_2da_bias_o", 22, {0x0f, 0x04, 0x16, 0x00, 0x41, 0x80, 0x00, 0x21, 0x01, 0x08, 0x03, 0x00, 0x00, 0x80, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
   {"c_2da_mlc", 10, {0x0f, 0x07, 0x16, 0x00, 0x45, 0x80, 0x03, 0x21, 0x00, 0x18}},
   {"c_2da_bmlc", 14, {0x0f, 0x06, 0x16, 0x00, 0x41, 0x80, 0x01, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"c_cube_imp", 14, {0x0f, 0x04, 0x16, 0x00, 0x45, 0x80, 0x01, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"c_cube_bias", 14, {0x0f, 0x04, 0x16, 0x00, 0x41, 0x80, 0x03, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"c_cube_mlc", 14, {0x0f, 0x07, 0x16, 0x00, 0x45, 0x80, 0x01, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"c_cube_bmlc", 14, {0x0f, 0x06, 0x16, 0x00, 0x41, 0x80, 0x03, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"c_cube_gr", 14, {0x0f, 0x04, 0x12, 0x00, 0x45, 0x80, 0x02, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"c_cubea_imp", 14, {0x0f, 0x04, 0x16, 0x00, 0x45, 0x80, 0x03, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"c_cubea_bias", 14, {0x0f, 0x04, 0x16, 0x00, 0x41, 0x80, 0x01, 0x21, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00}},
   {"c_cubea_mlc", 14, {0x0f, 0x07, 0x16, 0x00, 0x45, 0x80, 0x03, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"c_cubea_bmlc", 14, {0x0f, 0x06, 0x16, 0x00, 0x41, 0x80, 0x01, 0x21, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00}},
   {"c_cubea_gr", 14, {0x0f, 0x04, 0x12, 0x00, 0x45, 0x80, 0x00, 0x41, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00}},
   {"f_2d_lv", 10, {0x0f, 0x05, 0x1a, 0x00, 0x41, 0x80, 0x01, 0x21, 0x00, 0x18}},
   {"f_2da_lv", 14, {0x0f, 0x06, 0x1a, 0x00, 0x41, 0x80, 0x00, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"f_3d_lv", 10, {0x0f, 0x06, 0x1a, 0x00, 0x45, 0x80, 0x02, 0x21, 0x00, 0x18}},
   {"f_cube_lv", 14, {0x0f, 0x06, 0x1a, 0x00, 0x41, 0x80, 0x02, 0x21, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00}},
   {"f_cubea_lv", 14, {0x0f, 0x06, 0x1a, 0x00, 0x41, 0x80, 0x00, 0x21, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00}},
   {"f_2dms", 14, {0x0f, 0x04, 0x1a, 0x00, 0x45, 0x80, 0x01, 0x21, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00}},
   {"f_2dmsa", 14, {0x0f, 0x05, 0x1a, 0x00, 0x41, 0x80, 0x02, 0x21, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00}},
};

static const struct g17g_tex_template *
g17g_tex_template(const struct agx_apple9_vir_instr *I)
{
   static const char *const dims[5] = {"2d", "cube", "2da", "3d", "cubea"};
   if (I->u.tex.dimension > 4 || I->u.tex.texture_uniform_bindless ||
       I->u.tex.sampler_uniform_bindless ||
       (I->u.tex.sparse && (I->u.tex.lod_query || I->u.tex.multisampled)))
      return NULL;
   if (I->u.tex.multisampled) {
      const char *ms_key = I->u.tex.dimension == 2 ? "f_2dmsa" :
                           I->u.tex.dimension == 0 ? "f_2dms" : NULL;
      if (!ms_key || I->u.tex.form != AGX_APPLE9_TEX_FORM_LOD ||
          I->immediate || I->u.tex.shadow || I->u.tex.gather ||
          I->u.tex.min_lod || I->u.tex.lod_query ||
          (I->u.tex.has_offset && I->u.tex.offset))
         return NULL;
      for (unsigned i = 0; i < ARRAY_SIZE(g17g_tex_templates); ++i) {
         if (!strcmp(g17g_tex_templates[i].key, ms_key))
            return &g17g_tex_templates[i];
      }
      return NULL;
   }
   if (I->u.tex.lod_query &&
       (I->u.tex.form != AGX_APPLE9_TEX_FORM_LOD || !I->immediate ||
        I->u.tex.shadow || I->u.tex.gather || I->u.tex.fetch ||
        I->u.tex.min_lod || (I->u.tex.has_offset && I->u.tex.offset)))
      return NULL;
   const char *dim = dims[I->u.tex.dimension];
   const char *off = (I->u.tex.has_offset && I->u.tex.offset) ? "_o" : "";
   char key[24];
   if (I->u.tex.fetch) {
      if (I->u.tex.form != AGX_APPLE9_TEX_FORM_LOD || I->u.tex.shadow ||
          I->u.tex.gather || *off)
         return NULL;
      snprintf(key, sizeof(key), "f_%s_lv", dim);
   } else if (I->u.tex.gather) {
      snprintf(key, sizeof(key), "%s_%s%s", I->u.tex.shadow ? "gc" : "g",
               dim, off);
   } else {
      const char *mode;
      switch (I->u.tex.form) {
      case AGX_APPLE9_TEX_FORM_SAMPLE:
         mode = "imp";
         break;
      case AGX_APPLE9_TEX_FORM_LOD:
         mode = I->u.tex.min_lod ? "bmlc" : I->immediate ? "bias" : "lv";
         break;
      case AGX_APPLE9_TEX_FORM_GRAD:
         mode = I->u.tex.min_lod ? "grm" : "gr";
         break;
      default:
         return NULL;
      }
      snprintf(key, sizeof(key), "%s_%s_%s%s", I->u.tex.shadow ? "c" : "s",
               dim, mode, off);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(g17g_tex_templates); ++i) {
      if (!strcmp(g17g_tex_templates[i].key, key))
         return &g17g_tex_templates[i];
   }
   /* Every *_o template is its base form plus bit 111 (constant offset
    * enable) and the offset field at 112..123, both of which pack_sample
    * writes, so fall back to the base form for offset variants without a
    * template of their own (e.g. bias + min LOD clamp + offset). */
   const size_t len = strlen(key);
   if (*off && len > 2 && !strcmp(key + len - 2, "_o")) {
      key[len - 2] = '\0';
      for (unsigned i = 0; i < ARRAY_SIZE(g17g_tex_templates); ++i) {
         if (!strcmp(g17g_tex_templates[i].key, key) &&
             g17g_tex_templates[i].length >= 22)
            return &g17g_tex_templates[i];
      }
   }
   return NULL;
}

static unsigned
g17g_tex_pub_count(const struct agx_apple9_vir_instr *I)
{
   switch (I->u.tex.form) {
   case AGX_APPLE9_TEX_FORM_SAMPLE: return 2;
   case AGX_APPLE9_TEX_FORM_GRAD:   return 1;
   case AGX_APPLE9_TEX_FORM_LOD:    return 4;
   default:                         return 0;
   }
}

static bool
tex_read_ok(const struct agx_apple9_vir_instr *I)
{
   const unsigned mask = I->u.tex.result_mask ? I->u.tex.result_mask : 0xfu;
   return I->u.tex.form == AGX_APPLE9_TEX_FORM_LOD && I->u.tex.fetch &&
          (I->u.tex.fetch_lod_zero ||
           (I->u.tex.imm_lod && I->u.tex.imm_lod_uq4_2 == 0)) &&
          I->u.tex.texture_bindless && !I->u.tex.texture_uniform_bindless &&
          !I->u.tex.sampler_uniform_bindless && !I->u.tex.sparse &&
          (I->u.tex.dimension == 0 || I->u.tex.dimension == 2 ||
           I->u.tex.dimension == 3) &&
          !I->u.tex.multisampled && !I->u.tex.shadow && !I->u.tex.min_lod &&
          !I->u.tex.gather && !I->u.tex.lod_query && !I->u.tex.has_offset &&
          mask <= 0xfu &&
          (util_bitcount(mask) == 1 || mask == BITFIELD_MASK(util_last_bit(mask))) &&
          I->nr_srcs == 5u + (I->u.tex.sampler_bindless ? 1u : 0u);
}

static bool
sample_ok(const struct agx_apple9_vir_instr *I)
{
   const unsigned pubs = g17g_tex_pub_count(I);
   const unsigned mask = I->u.tex.gather ? 0xfu :
      (I->u.tex.result_mask ? I->u.tex.result_mask : 0xfu);
   return g17g_tex_template(I) && pubs &&
          (I->u.tex.texture_bindless || !I->u.tex.sampler_bindless) &&
          I->nr_srcs == pubs + (I->u.tex.texture_bindless ? 1u : 0u) +
                        (I->u.tex.sampler_bindless ? 1u : 0u) &&
          mask <= 0xfu &&
          (util_bitcount(mask) == 1 || mask == BITFIELD_MASK(util_last_bit(mask)));
}

static bool
pack_tex_read(const struct agx_apple9_vir_instr *I,
              struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t dst_bits6[6] = {4, 5, 6, 7, 22, 23};
   static const uint8_t pub_bits[7] = {25, 26, 27, 28, 29, 30, 31};
   static const uint8_t index_bits[8] = {51, 44, 45, 46, 67, 68, 69, 70};
   static const uint8_t slot_bits[3] = {35, 36, 52};
   static const uint8_t comp_bits[2] = {53, 54};
   static const uint8_t part[4][6] = {
      [0] = {0x40, 0x80, 0x00, 0x21, 0x00, 0x00},
      [2] = {0x45, 0x80, 0x00, 0x21, 0x00, 0x08},
      [3] = {0x44, 0x80, 0x03, 0x21, 0x00, 0x00},
   };
   if (!tex_read_ok(I) || I->wait_mask || !a9_dst_is_gpr(I->dst))
      return false;
   const unsigned mask = I->u.tex.result_mask ? I->u.tex.result_mask : 0xfu;
   const unsigned dst = I->dst.value;
   for (unsigned p = 0; p < 4; ++p) {
      if (!a9_src_is_pub(a9_src_at(I, p)))
         return false;
   }
   const unsigned pub = a9_src_at(I, 0).value;
   if (!a9_src_is_gpr(a9_src_at(I, 4)))
      return false;
   const unsigned index = a9_src_at(I, 4).value;
   const unsigned slot = I->producer_scoreboard_slot;
   if (dst + util_bitcount(mask) > 64 || pub > 60 || (pub & 1u) ||
       a9_src_at(I, 1).value != pub + 1 || a9_src_at(I, 2).value != pub + 2 ||
       a9_src_at(I, 3).value != pub + 3 || 2u * index > 255u ||
       slot < AGX_APPLE9_SCOREBOARD_SLOT_1 || slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
      return false;
   uint8_t bytes[14] = {0x07, 0x06, 0x1a, 0x00};
   memcpy(bytes + 4, part[I->u.tex.dimension], 6);
   put_bit(bytes, 3, 1);
   put_field(bytes, dst_bits6, 6, dst);
   put_field(bytes, pub_bits, 7, pub);
   put_bit(bytes, 32, 1);
   put_bit(bytes, 64, 1);
   put_bit(bytes, 56, 0);
   put_bit(bytes, 55, 1);
   put_field(bytes, index_bits, 8, 2u * index);
   put_field(bytes, slot_bits, 3, slot - 1u);
   if (util_bitcount(mask) == 1) {
      put_field(bytes, comp_bits, 2, ffs(mask) - 1u);
   } else {
      put_bit(bytes, 59, 1);
      put_field(bytes, comp_bits, 2, util_bitcount(mask) - 1u);
   }
   emit(packed, bytes, 14);
   return true;
}

static bool
pack_sample(const struct agx_apple9_vir_instr *I,
            struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t dst_bits6[6] = {4, 5, 6, 7, 22, 23};
   static const uint8_t pub_bits[7] = {25, 26, 27, 28, 29, 30, 31};
   static const uint8_t index_bits[8] = {51, 44, 45, 46, 67, 68, 69, 70};
   static const uint8_t sampler_bits[8] = {40, 41, 42, 43, 71, 72, 73, 74};
   static const uint8_t pair_bits[4] = {10, 11, 12, 13};
   static const uint8_t slot_bits[3] = {35, 36, 52};
   static const uint8_t comp_bits[2] = {53, 54};
   if (!sample_ok(I) || I->wait_mask || !a9_dst_is_gpr(I->dst))
      return false;
   const struct g17g_tex_template *t = g17g_tex_template(I);
   const unsigned pubs = g17g_tex_pub_count(I);
   const unsigned mask = I->u.tex.gather ? 0xfu :
      (I->u.tex.result_mask ? I->u.tex.result_mask : 0xfu);
   const unsigned dst = I->dst.value;
   for (unsigned p = 0; p < pubs; ++p) {
      if (!a9_src_is_pub(a9_src_at(I, p)))
         return false;
   }
   const unsigned pub = a9_src_at(I, 0).value;
   for (unsigned p = 1; p < pubs; ++p) {
      if (a9_src_at(I, p).value != pub + p)
         return false;
   }
   unsigned texture = I->u.tex.texture_index;
   if (I->u.tex.texture_bindless) {
      if (!a9_src_is_gpr(a9_src_at(I, pubs)))
         return false;
      texture = 2u * a9_src_at(I, pubs).value;
   }
   unsigned sampler = I->u.tex.sampler_index;
   if (I->u.tex.sampler_bindless) {
      const unsigned sidx = pubs + (I->u.tex.texture_bindless ? 1u : 0u);
      if (!a9_src_is_gpr(a9_src_at(I, sidx)))
         return false;
      sampler = 2u * a9_src_at(I, sidx).value;
   }
   const unsigned slot = I->producer_scoreboard_slot;
   if (dst + util_bitcount(mask) + I->u.tex.sparse > 64 || pub > 62 || (pub & 1u) ||
       texture > 255 || sampler > 255 ||
       slot < AGX_APPLE9_SCOREBOARD_SLOT_1 || slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
      return false;

   uint8_t bytes[22] = {0};
   unsigned length = MAX2((unsigned)t->length, 14u);
   memcpy(bytes, t->bytes, t->length);
   /* Texture forms are 10 bytes, extended to 14 by bit 64 and to 22 by bit
    * 80; every 22-byte form also carries bit 143. Bit 127 (22-byte forms
    * only) returns a residency code after the colour registers: 0 when all
    * texels are resident, bit 0 set otherwise (silicon, x29 spfb probe). */
   if (I->u.tex.sparse) {
      if (length < 22) {
         put_bit(bytes, 80, 1);
         put_bit(bytes, 143, 1);
         length = 22;
      }
      put_bit(bytes, 127, 1);
   }
   /* Never retire helper invocations (bit 18 = 0). */
   put_bit(bytes, 18, 0);
   put_bit(bytes, 32, 1);
   put_bit(bytes, 64, 1);
   put_bit(bytes, 3, 1);
   put_field(bytes, dst_bits6, 6, dst);
   put_field(bytes, pub_bits, 7, pub);
   put_bit(bytes, 55, I->u.tex.texture_bindless);
   put_bit(bytes, 56, !I->u.tex.texture_bindless);
   put_field(bytes, index_bits, 8, texture);
   put_bit(bytes, 37, I->u.tex.sampler_bindless);
   put_bit(bytes, 38, !I->u.tex.sampler_bindless);
   put_field(bytes, sampler_bits, 8, sampler);
   put_field(bytes, pair_bits, 4, 2);
   put_field(bytes, slot_bits, 3, slot - 1u);
   for (unsigned b = 96; b < 108; ++b)
      put_bit(bytes, b, 0);
   if (I->u.tex.gather) {
      put_bit(bytes, 59, 0);
      put_field(bytes, comp_bits, 2, I->u.tex.gather_component);
   } else if (util_bitcount(mask) == 1) {
      put_bit(bytes, 59, 0);
      put_field(bytes, comp_bits, 2, ffs(mask) - 1u);
   } else {
      put_bit(bytes, 59, 1);
      put_field(bytes, comp_bits, 2, util_bitcount(mask) - 1u);
   }
   if (I->u.tex.lod_query)
      put_bit(bytes, 24, 1);
   if (I->u.tex.has_offset && I->u.tex.offset) {
      if (length < 22)
         return false;
      put_bit(bytes, 111, 1);
      for (unsigned b = 0; b < 12; ++b)
         put_bit(bytes, 112 + b, (I->u.tex.offset >> b) & 1u);
   }
   emit(packed, bytes, length);
   return true;
}

/* Native 14-byte compare-select. */
static bool
select_condition(const struct agx_apple9_vir_instr *I, bool *is_float,
                 unsigned *code)
{
   const uint32_t imm = I->immediate;
   if (imm & ~(0xffu | AGX_APPLE9_SELECT_EQUALITY))
      return false;
   const bool eq = !!(imm & AGX_APPLE9_SELECT_EQUALITY);
   *is_float = true;
   switch ((imm & 0xffu) | (eq ? 0x100u : 0u)) {
   case AGX_APPLE9_SELECT_FEQ | 0x100u: *code = 0; return true;
   case AGX_APPLE9_SELECT_FLT:          *code = 1; return true;
   case AGX_APPLE9_SELECT_FLT | 0x100u: *code = 2; return true;
   case AGX_APPLE9_SELECT_FGT | 0x100u: *code = 3; return true;
   case AGX_APPLE9_SELECT_FGT:          *code = 4; return true;
   }
   *is_float = false;
   switch ((imm & 0xffu) | (eq ? 0x100u : 0u)) {
   case AGX_APPLE9_SELECT_UGT:          *code = 5; return true;
   case AGX_APPLE9_SELECT_ULT:          *code = 6; return true;
   case AGX_APPLE9_SELECT_IGT:          *code = 3; return true;
   case AGX_APPLE9_SELECT_ILT:          *code = 1; return true;
   case AGX_APPLE9_SELECT_ILT | 0x100u: *code = 2; return true;
   }
   return false;
}

static bool
select_native_ok(const struct agx_apple9_vir_instr *I)
{
   bool is_float;
   unsigned code;
   if (I->half_op || I->select_float_immediates || I->nr_srcs != 4 ||
       !(a9_dst_is_gpr(I->dst) || a9_dst_is_ssa(I->dst)) || I->dst.comps != 1 ||
       !select_condition(I, &is_float, &code))
      return false;
   unsigned imm_mask = 0, abs_mask = 0, neg_mask = 0;
   for (unsigned s = 0; s < 4; ++s) {
      const struct a9_src src = a9_src_at(I, s);
      if (src.half ||
          !(a9_src_is_gpr(src) || a9_src_is_ssa(src) || src.kind == A9_LOC_IMM))
         return false;
      if (src.kind == A9_LOC_IMM) {
         if (src.value > UINT8_MAX)
            return false;
         imm_mask |= BITFIELD_BIT(s);
      }
      if (src.abs)
         abs_mask |= BITFIELD_BIT(s);
      if (src.neg)
         neg_mask |= BITFIELD_BIT(s);
   }
   if ((imm_mask & 3u) == 3u || (abs_mask & ~3u) || (neg_mask & ~2u))
      return false;
   if (is_float)
      return !(imm_mask & 3u);
   return !abs_mask && !neg_mask;
}

static void
put_select_operand(uint8_t *bytes, const struct apple10_operand *op,
                   const uint8_t *reg, const uint8_t *imm, unsigned notgpr,
                   unsigned release)
{
   if (op->literal) {
      put_field(bytes, imm, 8, op->value);
      put_bit(bytes, notgpr, 1);
   } else {
      put_field(bytes, reg, 7, op->value);
      put_bit(bytes, release, op->release);
   }
}

static bool
pack_select_native(const struct agx_apple9_vir_instr *I, unsigned dst,
                   struct apple10_operand *ops, uint8_t *bytes)
{
   static const uint8_t ifixed[] = {
      1, 5, 16, 17, 18, 25, 27, 32, 33, 37, 50, 51, 53, 55, 57, 108
   };
   static const uint8_t ffixed[] = {
      1, 5, 16, 17, 18, 25, 27, 32, 33, 37, 53, 55, 57, 68, 80, 110
   };
   static const uint8_t ca_reg[7] = {71, 72, 73, 74, 75, 76, 77};
   static const uint8_t ca_imm[8] = {70, 71, 72, 73, 74, 75, 76, 77};
   static const uint8_t i_cb[7] = {9, 29, 30, 31, 47, 48, 49};
   static const uint8_t i_s1[7] = {83, 24, 67, 68, 69, 80, 88};
   static const uint8_t i_s1i[8] = {82, 83, 24, 67, 68, 69, 80, 88};
   static const uint8_t i_s0[7] = {65, 101, 98, 104, 96, 97, 99};
   static const uint8_t i_s0i[8] = {96, 65, 101, 98, 104, 106, 97, 99};
   static const uint8_t f_cb[7] = {9, 29, 30, 31, 47, 64, 48};
   static const uint8_t f_s1[7] = {97, 65, 99, 100, 69, 102, 103};
   static const uint8_t f_s1i[8] = {82, 97, 65, 99, 100, 69, 102, 103};
   static const uint8_t f_s0[7] = {24, 101, 98, 104, 106, 107, 88};
   static const uint8_t f_s0i[8] = {98, 24, 101, 104, 105, 106, 107, 88};
   bool is_float;
   unsigned code;
   if (!select_native_ok(I) || !select_condition(I, &is_float, &code) ||
       dst > AGX_APPLE10_MAX_GPR)
      return false;
   memset(bytes, 0, 14);
   if (is_float) {
      put_bits_list(bytes, ffixed, ARRAY_SIZE(ffixed));
      put_field(bytes, dst_bits, 7, dst);
      put_field(bytes, ca_reg, 7, ops[0].value);
      put_bit(bytes, 85, ops[0].release);
      put_field(bytes, f_cb, 7, ops[1].value);
      put_bit(bytes, 66, ops[1].release);
      put_select_operand(bytes, &ops[2], f_s1, f_s1i, 86, 87);
      put_select_operand(bytes, &ops[3], f_s0, f_s0i, 91, 93);
      put_bit(bytes, 22, code & 1u);
      put_bit(bytes, 90, (code >> 1) & 1u);
      put_bit(bytes, 94, (code >> 2) & 1u);
      put_bit(bytes, 109, a9_src_at(I, 0).abs);
      put_bit(bytes, 108, a9_src_at(I, 1).abs);
      put_bit(bytes, 43, a9_src_at(I, 1).neg);
      return true;
   }
   if (ops[1].literal) {
      struct apple10_operand t = ops[0];
      ops[0] = ops[1];
      ops[1] = t;
      static const uint8_t reversed[7] = {0, 3, 2, 1, 4, 6, 5};
      code = reversed[code];
   }
   put_bits_list(bytes, ifixed, ARRAY_SIZE(ifixed));
   put_field(bytes, dst_bits, 7, dst);
   if (ops[0].literal) {
      put_field(bytes, ca_imm, 8, ops[0].value);
      put_bit(bytes, 64, 1);
      put_bit(bytes, 81, 1);
   } else {
      put_field(bytes, ca_reg, 7, ops[0].value);
      put_bit(bytes, 79, 1);
      put_bit(bytes, 85, ops[0].release);
   }
   put_field(bytes, i_cb, 7, ops[1].value);
   put_bit(bytes, 34, ops[1].release);
   put_select_operand(bytes, &ops[2], i_s1, i_s1i, 86, 87);
   put_select_operand(bytes, &ops[3], i_s0, i_s0i, 91, 107);
   put_bit(bytes, 22, code & 1u);
   put_bit(bytes, 90, (code >> 1) & 1u);
   put_bit(bytes, 109, (code >> 2) & 1u);
   return true;
}

/* Deferred image-store join helpers. */
unsigned
agx_apple10_store_join_mode(void)
{
   static int mode = -1;
   if (mode < 0) {
      const char *env = getenv("AGX_G17G_DEFER_JOIN");
      mode = env ? atoi(env) : 2;
   }
   return (unsigned)mode;
}

void
agx_apple10_pack_store_join(struct agx_apple9_packed_instruction *packed,
                            bool full)
{
   static const uint8_t fence[12] = {
      0x87, 0x26, 0x00, 0x06, 0x00, 0x04,
      0x87, 0x1e, 0x00, 0x06, 0x00, 0x00
   };
   memset(packed, 0, sizeof(*packed));
   if (!full) {
      uint8_t wait[6] = {0x0f, 0x00, 0x00, 0x06, 0x00, 0x00};
      for (unsigned slot = 1; slot <= 6; ++slot)
         put_bit(wait, 42 + slot - 1, 1);
      emit(packed, wait, sizeof(wait));
      return;
   }
   emit(packed, fence, sizeof(fence));
}

/* Native 18-byte storage image store (1D/2D/1DA/2DA/3D/Cube/CubeArray,
 * 16-bit & 32-bit, float & integer, imm & dynamic LOD).
 * Note: 2D uses bit 27 = 0, bit 91 = 1; 2DA uses bit 27 = 1, bit 91 = 0. */
static bool
pack_image_store(const struct agx_apple9_vir_instr *I,
                 struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t tmpl[18] = {
      0x25, 0x04, 0x11, 0x04, 0x24, 0x20, 0xa0, 0x02, 0x00,
      0x80, 0x00, 0x8c, 0x00, 0x20, 0x08, 0x00, 0x01, 0x00
   };
   static const uint8_t index_bits[9] = {82, 64, 24, 67, 68, 69, 80, 81, 72};
   static const uint8_t mode_bits[3] = {113, 114, 115};
   static const uint8_t base_bits[3] = {125, 126, 127};
   static const uint8_t lod_bits[4] = {117, 118, 119, 120};

   if (I->wait_mask || I->immediate > 1 || I->u.tex.texture_uniform_bindless)
      return false;
   const unsigned bits = I->u.tex.image_bits ? I->u.tex.image_bits : 32u;
   const unsigned pub_count = agx_apple9_image_store_pub_count(I);
   if ((bits != 16 && bits != 32) || (pub_count != 4 && pub_count != 8) ||
       I->nr_srcs != pub_count + 2u)
      return false;

   for (unsigned i = 0; i < pub_count; ++i) {
      if (!a9_src_is_pub(a9_src_at(I, i)))
         return false;
   }
   const unsigned base = a9_src_at(I, 0).value;
   if (base > 14 || (base & 1u))
      return false;
   for (unsigned i = 1; i < pub_count; ++i) {
      if (a9_src_at(I, i).value != base + i)
         return false;
   }
   if (!a9_src_is_gpr(a9_src_at(I, pub_count)))
      return false;
   const unsigned index = a9_src_at(I, pub_count).value;
   if (index > AGX_APPLE10_MAX_GPR)
      return false;

   uint8_t bytes[18];
   memcpy(bytes, tmpl, sizeof(bytes));
   put_field(bytes, index_bits, 9, 2u * index);
   put_bit(bytes, 92, 1);
   put_bit(bytes, 85, 0);
   put_bit(bytes, 25, 0);
   put_bit(bytes, 26, bits == 32);
   put_bit(bytes, 4, !I->immediate); /* 1 = float/half, 0 = int/uint */
   put_field(bytes, mode_bits, 3, 4);
   put_field(bytes, base_bits, 3, base >> 1);

   /* Dimension encoding (verified on applegpu_g17g):
    *   1D(5) / 2D(0):    bit27=0, bit44=0, bit70=0, bit71=1, bit91=1, bit128=1
    *   1DA(6) / 2DA(2):  bit27=1, bit44=0, bit70=0, bit71=1, bit91=0, bit128=1
    *   3D(3):            bit27=0, bit44=1, bit70=0, bit71=1, bit91=1, bit128=1
    *   Cube(1):          bit27=0, bit44=0, bit70=1, bit71=0, bit91=1, bit128=1
    *   CubeArray(4):     bit27=1, bit44=1, bit70=1, bit71=1, bit91=0, bit128=0 */
   static int dimexp = -1;
   if (dimexp < 0) {
      const char *e = getenv("AGX_G17G_IMGW_DIM");
      dimexp = e ? atoi(e) : 1;
   }
   if (dimexp == 1) {
      /* Silicon-verified M5 encoding (old Gravity packer): one form for
       * every dimension. */
      put_bit(bytes, 27, 1);
      put_bit(bytes, 44, 0);
      put_bit(bytes, 70, 0);
      put_bit(bytes, 71, 0);
      put_bit(bytes, 91, 1);
      put_bit(bytes, 128, 1);
   } else switch (I->u.tex.dimension) {
   case 0: /* 2D */
   case 5: /* 1D */
      put_bit(bytes, 27, 0);
      put_bit(bytes, 44, 0);
      put_bit(bytes, 70, 0);
      put_bit(bytes, 71, 1);
      put_bit(bytes, 91, 1);
      put_bit(bytes, 128, 1);
      break;
   case 2: /* 2D_array */
   case 6: /* 1D_array */
      put_bit(bytes, 27, 1);
      put_bit(bytes, 44, 0);
      put_bit(bytes, 70, 0);
      put_bit(bytes, 71, 1);
      put_bit(bytes, 91, 0);
      put_bit(bytes, 128, 1);
      break;
   case 3: /* 3D */
      put_bit(bytes, 27, 0);
      put_bit(bytes, 44, 1);
      put_bit(bytes, 70, 0);
      put_bit(bytes, 71, 1);
      put_bit(bytes, 91, 1);
      put_bit(bytes, 128, 1);
      break;
   case 1: /* Cube */
      put_bit(bytes, 27, 0);
      put_bit(bytes, 44, 0);
      put_bit(bytes, 70, 1);
      put_bit(bytes, 71, 0);
      put_bit(bytes, 91, 1);
      put_bit(bytes, 128, 1);
      break;
   case 4: /* Cube_array */
      put_bit(bytes, 27, 1);
      put_bit(bytes, 44, 1);
      put_bit(bytes, 70, 1);
      put_bit(bytes, 71, 1);
      put_bit(bytes, 91, 0);
      put_bit(bytes, 128, 0);
      break;
   default:
      return false;
   }

   if (I->u.tex.imm_lod) {
      const unsigned lod = I->u.tex.imm_lod_uq4_2 >> 2;
      if (lod > 15)
         return false;
      put_field(bytes, lod_bits, 4, lod);
   }

   emit(packed, bytes, sizeof(bytes));
   return true;
}

/* Interpolation ops: ITER (10B), ITER_FLAT (8B), INTERPOLATION_POSITION (10B). */
static bool
pack_interpolation(const struct agx_apple9_vir_instr *I,
                   struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t iter_coef_bits[7] = {8, 9, 28, 29, 31, 30, 64};
   static const uint8_t iter_pos_bits[7] = {65, 66, 67, 68, 69, 70, 71};
   static const uint8_t flat_coef_bits[7] = {44, 45, 46, 47, 24, 26, 31};
   static const uint8_t ipos_src_bits[7] = {9, 29, 30, 31, 47, 64, 65};

   if (!a9_dst_is_gpr(I->dst))
      return false;
   const unsigned dst = I->dst.value;
   if (dst > AGX_APPLE10_MAX_GPR)
      return false;

   uint8_t bytes[10];
   if (I->op == AGX_APPLE9_VIR_ITER) {
      static const uint8_t tmpl[10] = {
         0x27, 0x00, 0x04, 0x0a, 0x22, 0x20, 0xaa, 0x02, 0x10, 0x02
      };
      const bool at = I->nr_srcs == 1;
      if (I->wait_mask || I->nr_srcs > 1 || I->immediate > 127)
         return false;
      if (at && (!a9_src_is_gpr(a9_src_at(I, 0)) ||
                 a9_src_at(I, 0).value > AGX_APPLE10_MAX_GPR))
         return false;
      memcpy(bytes, tmpl, sizeof(tmpl));
      put_field(bytes, dst_bits, 7, dst);
      put_field(bytes, iter_coef_bits, 7, I->immediate);
      put_bit(bytes, 73, !at);
      if (at) {
         put_field(bytes, iter_pos_bits, 7, a9_src_at(I, 0).value);
         put_bit(bytes, 74, a9_src_at(I, 0).kill);
      }
      emit(packed, bytes, 10);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_ITER_FLAT) {
      static const uint8_t tmpl[8] = {
         0x27, 0x00, 0x04, 0x00, 0x11, 0x00, 0xa6, 0x42
      };
      static const uint8_t slot_bits[3] = {40, 41, 42};
      const unsigned slot = I->producer_scoreboard_slot;
      if (I->wait_mask || I->nr_srcs || I->dst.comps != 3 ||
          dst + 2 > AGX_APPLE10_MAX_GPR || I->immediate > 127 ||
          slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
          slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      memcpy(bytes, tmpl, sizeof(tmpl));
      put_field(bytes, dst_bits, 7, dst);
      put_field(bytes, flat_coef_bits, 7, I->immediate);
      put_field(bytes, slot_bits, 3, slot - 1u);
      emit(packed, bytes, 8);
      return true;
   }
   /* AGX_APPLE9_VIR_INTERPOLATION_POSITION */
   static const uint8_t tmpl[10] = {
      0x27, 0x00, 0x04, 0x1a, 0x2a, 0x00, 0xab, 0x02, 0x00, 0x00
   };
   if (I->nr_srcs != 1 || I->immediate > 1 ||
       !a9_src_is_gpr(a9_src_at(I, 0)) ||
       a9_src_at(I, 0).value > AGX_APPLE10_MAX_GPR)
      return false;
   memcpy(bytes, tmpl, sizeof(tmpl));
   put_field(bytes, dst_bits, 7, dst);
   put_field(bytes, ipos_src_bits, 7, a9_src_at(I, 0).value);
   put_bit(bytes, 73, I->immediate);
   put_bit(bytes, 21, fixed_src_release(I, 0));
   if (!put_wait_mask_10_15(bytes, I->wait_mask))
      return false;
   emit(packed, bytes, 10);
   return true;
}

/* Pack format (16 bytes): R10G10B10A2_UNORM and R11G11B10_FLOAT. */
static bool
pack_pack_format(const struct agx_apple9_vir_instr *I,
                 struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t rgb10a2[16] = {
      0x27, 0x00, 0x00, 0x1a, 0x26, 0x00, 0xad, 0x02,
      0x10, 0x00, 0x21, 0x4c, 0x00, 0x20, 0x00, 0x00
   };
   static const uint8_t rg11b10f[16] = {
      0x27, 0x00, 0x00, 0x1a, 0x26, 0x00, 0xad, 0x02,
      0x10, 0x00, 0x21, 0x48, 0x00, 0x30, 0x23, 0x00
   };
   static const uint8_t src_bits[4][7] = {
      {9, 29, 30, 31, 47, 64, 65},
      {71, 72, 73, 74, 75, 76, 77},
      {97, 98, 99, 100, 69, 87, 88},
      {101, 105, 102, 104, 106, 107, 112},
   };
   static const uint8_t rel_bits[4] = {34, 85, 94, 109};

   const bool rgba = I->immediate == AGX_APPLE9_PACK_R10G10B10A2_UNORM;
   const unsigned n = rgba ? 4u : 3u;
   if (I->immediate > AGX_APPLE9_PACK_R10G10B10A2_UNORM || I->nr_srcs != n ||
       !a9_dst_is_gpr(I->dst) || I->dst.value > AGX_APPLE10_MAX_GPR)
      return false;
   uint8_t bytes[16];
   memcpy(bytes, rgba ? rgb10a2 : rg11b10f, sizeof(bytes));
   put_field(bytes, dst_bits, 7, I->dst.value);
   for (unsigned s = 0; s < n; ++s) {
      const struct a9_src src = a9_src_at(I, s);
      if (!a9_src_is_gpr(src) || src.half || src.value > AGX_APPLE10_MAX_GPR)
         return false;
      put_field(bytes, src_bits[s], 7, src.value);
      put_bit(bytes, rel_bits[s], fixed_src_release(I, s));
   }
   if (!put_alu_wait_mask(bytes, I->wait_mask, true))
      return false;
   emit(packed, bytes, sizeof(bytes));
   return true;
}

/* Tile ordering tokens & block-store completion wait (6 bytes). */
static const uint8_t *
tile_order_bytes(const struct agx_apple9_vir_instr *I)
{
   static const uint8_t entry[6] = {0x07, 0x30, 0x00, 0x05, 0x00, 0x00};
   static const uint8_t colour_acquire[6] = {0xe7, 0x47, 0x00, 0x05, 0x00, 0x00};
   static const uint8_t colour_release[6] = {0xe7, 0x17, 0x00, 0x04, 0x00, 0x00};
   static const uint8_t zs_acquire[6] = {0x0f, 0x00, 0x00, 0x05, 0x00, 0x00};
   static const uint8_t zs_release[6] = {0x0f, 0x00, 0x00, 0x04, 0x00, 0x00};
   static const uint8_t block_store_wait[6] = {0x0f, 0x00, 0x00, 0x26, 0x00, 0x00};
   const uint32_t imm = I->immediate;
   if (I->nr_srcs)
      return NULL;
   if (I->op == AGX_APPLE9_VIR_TILE_ACCESS) {
      if (imm == 0x600 || imm == 0x700)
         return entry;
      if ((imm & ~0xfcu) == 0x800)
         return colour_acquire;
      if (imm == 1)
         return zs_acquire;
   } else if (I->op == AGX_APPLE9_VIR_TILE_FENCE) {
      if (I->u.fence.block_store && imm == 0x300)
         return block_store_wait;
      if ((imm & ~0xfcu) == 0x200)
         return colour_release;
      if (imm == 1)
         return zs_release;
   }
   return NULL;
}

/* Tile load / store (14 bytes). */
static bool
pack_tile(const struct agx_apple9_vir_instr *I,
          struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t store_tmpl[14] = {
      0x27, 0x00, 0x05, 0x02, 0x21, 0x01, 0xad, 0x02,
      0x00, 0x00, 0x61, 0x00, 0x00, 0x00
   };
   static const uint8_t load_tmpl[14] = {
      0x27, 0x00, 0x05, 0x02, 0x01, 0x80, 0xbc, 0x02,
      0x00, 0x00, 0x40, 0x00, 0x20, 0x00
   };
   static const uint8_t tile_off_bits[5] = {65, 67, 68, 69, 70};
   static const uint8_t tile_smask_store_bits[8] = {8, 9, 66, 35, 76, 31, 87, 88};
   static const uint8_t tile_smask_load_bits[8] = {8, 9, 66, 98, 76, 31, 87, 88};

   const bool store = I->op == AGX_APPLE9_VIR_TILE_STORE;
   const bool dynamic = store ? (I->nr_srcs == 2)
                              : (I->nr_srcs == 1 && I->u.mem.tile_sample_mask == 0);
   if (I->nr_srcs != (store ? 1u : 0u) + (dynamic ? 1u : 0u) ||
       I->immediate >= 32)
      return false;
   const unsigned data = store ? a9_src_at(I, 0).value : I->dst.value;
   if (store ? !a9_src_is_gpr(a9_src_at(I, 0)) : !a9_dst_is_gpr(I->dst))
      return false;
   if (data > AGX_APPLE10_MAX_GPR)
      return false;
   const unsigned mask_src = store ? 1u : 0u;
   if (dynamic && (!a9_src_is_gpr(a9_src_at(I, mask_src)) ||
                   a9_src_at(I, mask_src).value > 63))
      return false;

   uint8_t bytes[14];
   memcpy(bytes, store ? store_tmpl : load_tmpl, 14);
   put_field(bytes, dst_bits, 7, data);
   put_field(bytes, tile_off_bits, 5, I->immediate);
   const uint8_t *smask_bits = store ? tile_smask_store_bits : tile_smask_load_bits;
   if (dynamic) {
      put_bit(bytes, 91, 0);
      put_bit(bytes, 92, !store);
      put_field(bytes, smask_bits, 7, a9_src_at(I, mask_src).value << 1);
   } else {
      const unsigned imm_mask =
         (!store && I->u.mem.tile_sample_mask) ? I->u.mem.tile_sample_mask : 1u;
      put_bit(bytes, 91, 1);
      put_bit(bytes, 92, 1);
      put_field(bytes, smask_bits, 8, imm_mask);
   }
   if (store) {
      put_bit(bytes, 80, fixed_src_release(I, 0));
   } else {
      static const uint8_t slot_bits[3] = {40, 41, 42};
      const unsigned slot = I->producer_scoreboard_slot;
      if (slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
          slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      put_field(bytes, slot_bits, 3, slot - 1u);
   }
   if (!put_alu_wait_mask(bytes, I->wait_mask, true))
      return false;
   emit(packed, bytes, 14);
   return true;
}

/* Depth / stencil / coverage emit (8 bytes). */
static bool
pack_zs_emit(const struct agx_apple9_vir_instr *I,
             struct agx_apple9_packed_instruction *packed)
{
   uint8_t bytes[8] = {0x25, 0x00, 0x12, 0x00, 0x20, 0x00, 0xa0, 0x02};
   if (I->op == AGX_APPLE9_VIR_COVERAGE) {
      if (I->nr_srcs != 1 || !a9_src_is_pub(a9_src_at(I, 0)) ||
          a9_src_at(I, 0).value != 0 || I->immediate)
         return false;
   } else {
      if (I->nr_srcs != 2 || !a9_src_is_pub(a9_src_at(I, 0)) ||
          !a9_src_is_pub(a9_src_at(I, 1)) || a9_src_at(I, 0).value != 0 ||
          a9_src_at(I, 1).value != 1)
         return false;
      put_bit(bytes, 18, 1);
      switch (I->immediate) {
      case 1: break;
      case 3: put_bit(bytes, 24, 1); break;
      case 7: put_bit(bytes, 23, 1); break;
      default: return false;
      }
   }
   if (!put_alu_wait_mask(bytes, I->wait_mask, true))
      return false;
   emit(packed, bytes, 8);
   return true;
}

/* Block image store (12 bytes; trailing slot-6 wait is a separate TILE_FENCE). */
static bool
pack_block_image_store(const struct agx_apple9_vir_instr *I,
                       struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t tex_bits[4] = {82, 64, 24, 67};
   static const uint8_t tag_bits[3] = {46, 47, 19};
   const bool array = I->u.tex.dimension == 2;
   const bool ms = I->u.tex.multisampled;
   if ((I->u.tex.dimension != 0 && !array) ||
       I->nr_srcs != (array || ms ? 4u : 3u) ||
       !a9_src_is_pub(a9_src_at(I, 0)) || a9_src_at(I, 0).value != 0 ||
       !a9_src_is_pub(a9_src_at(I, 1)) || a9_src_at(I, 1).value != 1 ||
       !a9_src_is_pub(a9_src_at(I, 2)) || a9_src_at(I, 2).value != 2 ||
       I->u.tex.texture_index >= 16 || (I->immediate & ~0x17u))
      return false;
   uint8_t bytes[12] = {
      0x25, 0x00, 0x05, 0x00, 0x24, 0x00, 0xa0, 0x12, 0x00, 0x00, 0x00, 0x00
   };
   bytes[9] = (I->immediate & 7u) << 5;
   bytes[11] = ms ? (array ? 0x85 : 0x95) : (array ? 0x45 : 0x55);
   put_bit(bytes, 61, ms);
   put_bit(bytes, 59, !!(I->immediate & 0x10u));
   put_field(bytes, tex_bits, 4, I->u.tex.texture_index);
   put_field(bytes, tag_bits, 3, 6);
   put_bit(bytes, 20, 1);
   if (!put_alu_wait_mask(bytes, I->wait_mask, true))
      return false;
   emit(packed, bytes, 12);
   return true;
}

/* Vertex varying store (VARY_STORE_G17G, 8 bytes, wait bits 10..15). */
static bool
pack_vary_store(const struct agx_apple9_vir_instr *I,
                struct agx_apple9_packed_instruction *packed)
{
   if (I->nr_srcs != 1 || !a9_src_is_pub(a9_src_at(I, 0)))
      return false;
   const unsigned slot = I->immediate;
   const unsigned pub = a9_src_at(I, 0).value;
   if (slot >= 256u || pub >= AGX_APPLE9_PUBLICATION_COUNT)
      return false;
   uint8_t bytes[8] = {
      0x35,
      (uint8_t)(slot & 3u),
      0x33,
      (uint8_t)((((slot >> 2) & 3u) << 3) | (((slot >> 4) & 1u) << 1) |
                ((slot >> 5) & 1u) | (((slot >> 6) & 1u) << 7) |
                (((slot >> 7) & 1u) << 5)),
      (uint8_t)(0x24 | (((pub >> 4) & 1u) << 3) | (((pub >> 5) & 1u) << 4) |
                (((pub >> 6) & 1u) << 7)),
      (uint8_t)((pub >> 7) & 1u),
      0xa0,
      (uint8_t)(((pub & 15u) << 3) | 2u),
   };
   if (!put_wait_mask_10_15(bytes, I->wait_mask))
      return false;
   emit(packed, bytes, sizeof(bytes));
   return true;
}

/* Derivative (10 bytes). */
static bool
pack_derivative(const struct agx_apple9_vir_instr *I,
                struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t src_bits[7] = {9, 28, 29, 31, 30, 64, 65};
   uint8_t bytes[10] = {
      0x27, 0x00, 0x00, 0x0a, 0x23, 0x20, 0xaa, 0x02, 0x10, 0x00
   };
   if (I->nr_srcs != 1 || I->immediate > 1 || !a9_dst_is_gpr(I->dst) ||
       !a9_src_is_gpr(a9_src_at(I, 0)) || a9_src_at(I, 0).half ||
       I->dst.value > AGX_APPLE10_MAX_GPR ||
       a9_src_at(I, 0).value > AGX_APPLE10_MAX_GPR)
      return false;
   put_field(bytes, dst_bits, 7, I->dst.value);
   put_field(bytes, src_bits, 7, a9_src_at(I, 0).value);
   put_bit(bytes, 50, I->immediate);
   put_bit(bytes, 76, I->saturate);
   if (!put_alu_wait_mask(bytes, I->wait_mask, true))
      return false;
   emit(packed, bytes, 10);
   return true;
}

/* Normalized & sRGB unpack (a8 02, 10 bytes, f32 & f16 outputs). */
static bool
pack_unpack_norm(const struct agx_apple9_vir_instr *I,
                 struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t src_bits[7] = {9, 29, 30, 31, 47, 64, 65};
   static const uint8_t kind_bits[4] = {67, 70, 71, 73};
   uint8_t bytes[10] = {
      0x27, 0x00, 0x00, 0x18, 0x21, 0x00, 0xa8, 0x02, 0x10, 0x00
   };
   const bool f16_dst = !!(I->immediate & AGX_APPLE9_UNPACK_F16);
   const bool high = !!(I->immediate & AGX_APPLE9_UNPACK_HIGH_HALF);
   if (I->nr_srcs != 1 || !a9_dst_is_gpr(I->dst) ||
       !a9_src_is_gpr(a9_src_at(I, 0)) || a9_src_at(I, 0).half ||
       (I->immediate & ~(0xffu | AGX_APPLE9_UNPACK_HIGH_HALF | AGX_APPLE9_UNPACK_F16)))
      return false;
   unsigned kind;
   switch (I->immediate & 0xffu) {
   case AGX_APPLE9_UNPACK_UNORM8:       kind = 0x6; break;
   case AGX_APPLE9_UNPACK_SNORM8:       kind = 0xa; break;
   case AGX_APPLE9_UNPACK_UNORM16:      kind = 0x5; break;
   case AGX_APPLE9_UNPACK_SNORM16:      kind = 0x3; break;
   case AGX_APPLE9_UNPACK_SRGB8:        kind = 0x8; break;
   case AGX_APPLE9_UNPACK_SRGB8_LINEAR: kind = 0xc; break;
   default: return false;
   }
   const unsigned want_comps = f16_dst ? 1u : 2u;
   const unsigned dst = I->dst.value;
   const unsigned src = a9_src_at(I, 0).value;
   if (I->dst.comps != want_comps || dst + want_comps > AGX_APPLE10_GPR_COUNT ||
       src > AGX_APPLE10_MAX_GPR)
      return false;
   put_field(bytes, dst_bits, 7, dst);
   put_bit(bytes, 25, !f16_dst);
   put_field(bytes, src_bits, 7, src);
   put_bit(bytes, 8, high);
   put_field(bytes, kind_bits, 4, kind);
   put_bit(bytes, 68, 1);
   put_bit(bytes, 34, fixed_src_release(I, 0));
   if (!put_alu_wait_mask(bytes, I->wait_mask, true))
      return false;
   emit(packed, bytes, 10);
   return true;
}

/* Normalized & sRGB pack (a9 02, 12 bytes, full 7-bit regs r0..r125,
 * f32 & f16 sources, ALU_WAIT8): PACK_UNORM_2X16, PACK_SNORM_2X16, PACK_NORM_PART. */
static bool
pack_norm_pack(const struct agx_apple9_vir_instr *I,
               struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t x_bits[7] = {9, 27, 28, 29, 30, 31, 65};
   static const uint8_t y_bits[7] = {71, 39, 73, 74, 75, 76, 42};
   uint8_t bytes[12] = {
      0x27, 0x00, 0x00, 0x02, 0x21, 0x80, 0xa9, 0x02, 0x00, 0x00, 0x00, 0x00
   };
   if (I->nr_srcs != 2 || !a9_dst_is_gpr(I->dst) || I->dst.comps != 1 ||
       I->dst.value > AGX_APPLE10_MAX_GPR)
      return false;
   const struct a9_src sx = a9_src_at(I, 0);
   const struct a9_src sy = a9_src_at(I, 1);
   if (!a9_src_is_gpr(sx) || !a9_src_is_gpr(sy) ||
       sx.value > AGX_APPLE10_MAX_GPR || sy.value > AGX_APPLE10_MAX_GPR ||
       (sx.hi && !sx.half) || (sy.hi && !sy.half))
      return false;

   unsigned b9 = 0, pair = 0;
   if (I->op == AGX_APPLE9_VIR_PACK_UNORM_2X16) {
      if (I->immediate)
         return false;
      b9 = 0x82u;
   } else if (I->op == AGX_APPLE9_VIR_PACK_SNORM_2X16) {
      if (I->immediate)
         return false;
      b9 = 0x42u;
   } else if (I->op == AGX_APPLE9_VIR_PACK_NORM_PART) {
      if (I->immediate & ~0x1ffu)
         return false;
      b9 = I->immediate & 0xffu;
      pair = (I->immediate >> 8) & 1u;
   } else {
      return false;
   }

   bool b86 = false, b87 = false, b94 = false;
   switch (b9) {
   case 0x82u: b86 = false; b87 = true;  b94 = false; break; /* unorm2x16 */
   case 0x42u: b86 = false; b87 = false; b94 = true;  break; /* snorm2x16 */
   case 0xc2u: b86 = false; b87 = true;  b94 = true;  break; /* unorm4x8 */
   case 0x62u: b86 = true;  b87 = false; b94 = true;  break; /* snorm4x8 */
   case 0x22u: b86 = true;  b87 = false; b94 = false; break; /* srgb4x8 lo */
   case 0xa2u: b86 = true;  b87 = true;  b94 = false; break; /* srgb4x8 hi */
   default: return false;
   }

   put_field(bytes, dst_bits, 7, I->dst.value);
   put_bit(bytes, 24, pair);
   put_field(bytes, x_bits, 7, sx.value);
   put_bit(bytes, 8, sx.hi);
   put_bit(bytes, 67, sx.half);
   put_bit(bytes, 68, !sx.half);
   put_field(bytes, y_bits, 7, sy.value);
   put_bit(bytes, 70, sy.hi);
   put_bit(bytes, 79, sy.half);
   put_bit(bytes, 80, !sy.half);
   put_bit(bytes, 86, b86);
   put_bit(bytes, 87, b87);
   put_bit(bytes, 94, b94);
   /* Keep release bits clear for 4x8 pairs (two halves may share sources),
    * or set safely via fixed_src_release only when dst != src. */
   if (b9 == 0x82u || b9 == 0x42u) {
      put_bit(bytes, 69, fixed_src_release(I, 0));
      put_bit(bytes, 41, fixed_src_release(I, 1));
   }
   if (!put_alu_wait_mask(bytes, I->wait_mask, true))
      return false;
   emit(packed, bytes, 12);
   return true;
}

/* Cube coordinates (14 bytes). */
static bool
pack_cube(unsigned mode, unsigned dst, const struct apple10_operand *ops,
          uint8_t *bytes)
{
   static const uint8_t tmpl[14] = {
      0x27, 0x00, 0x00, 0x00, 0x29, 0x10, 0xa2, 0x02,
      0x00, 0x00, 0x00, 0x00, 0x00, 0xc0
   };
   static const uint8_t src_bits[3][7] = {
      {65, 74, 75, 76, 96, 97, 99},
      {25, 66, 28, 30, 77, 78, 98},
      {9, 47, 27, 29, 31, 70, 71},
   };
   static const uint8_t release_bits[3] = {87, 86, 85};
   if (mode > 2 || dst + (mode == 0 ? 1u : 0u) > AGX_APPLE10_MAX_GPR)
      return false;
   memcpy(bytes, tmpl, sizeof(tmpl));
   put_field(bytes, dst_bits, 7, dst);
   for (unsigned i = 0; i < 3; ++i) {
      if (ops[i].literal || ops[i].half)
         return false;
      put_field(bytes, src_bits[i], 7, ops[i].value);
      put_bit(bytes, 80 + i, 1);
      put_bit(bytes, release_bits[i], ops[i].release);
   }
   put_bit(bytes, 45, mode != 0);
   put_bit(bytes, 73, mode == 2);
   put_bit(bytes, 79, mode != 2);
   put_bit(bytes, 83, mode != 2);
   put_bit(bytes, 84, mode != 2);
   return true;
}

/* Generalized subgroup operations (M5_G17G_METAL26_ISA_FACTS.md §5). */
static const uint8_t sg_src_a[7] = {9, 29, 30, 31, 47, 64, 65};
static const uint8_t sg_src_b[7] = {9, 28, 29, 31, 30, 64, 65};
static const uint8_t sg_lane_imm_bits[5] = {70, 71, 72, 73, 74};
static const uint8_t sg_lane_reg_bits[7] = {71, 72, 73, 74, 75, 76, 77};

/* SIMD & Quad shuffles (a0..a3, a8..ab, 10 bytes, imm & reg, 16b & 32b). */
static bool
pack_subgroup_shuffle(const struct agx_apple9_vir_instr *I, unsigned dst,
                      uint8_t *bytes)
{
   static const uint8_t tmpl[10] = {
      0x27, 0x00, 0x01, 0x18, 0x20, 0x00, 0xa8, 0x02, 0x00, 0x00
   };
   static const uint8_t mode_op[6] = {
      [AGX_APPLE9_SUBGROUP_SHUFFLE_IDX]  = 0xa8,
      [AGX_APPLE9_SUBGROUP_SHUFFLE_XOR]  = 0xa9,
      [AGX_APPLE9_SUBGROUP_SHUFFLE_UP]   = 0xaa,
      [AGX_APPLE9_SUBGROUP_SHUFFLE_DOWN] = 0xab,
      [AGX_APPLE9_QUAD_SHUFFLE_IDX]      = 0xa0,
      [AGX_APPLE9_QUAD_SHUFFLE_XOR]      = 0xa1,
   };
   if (I->nr_srcs != 2 || I->immediate > AGX_APPLE9_QUAD_SHUFFLE_XOR ||
       dst > AGX_APPLE10_MAX_GPR)
      return false;
   const struct a9_src s0 = a9_src_at(I, 0);
   const struct a9_src s1 = a9_src_at(I, 1);
   if (!a9_src_is_gpr(s0) || s0.value > AGX_APPLE10_MAX_GPR)
      return false;
   const bool wide = !I->half_op && !s0.half;
   memcpy(bytes, tmpl, sizeof(tmpl));
   bytes[6] = mode_op[I->immediate];
   put_field(bytes, dst_bits, 7, dst);
   put_bit(bytes, 25, wide);
   put_field(bytes, sg_src_a, 7, s0.value);
   put_bit(bytes, 8, s0.hi);
   put_bit(bytes, 67, wide);
   put_bit(bytes, 21, fixed_src_release(I, 0));
   if (s1.kind == A9_LOC_IMM) {
      if (s1.value > 31)
         return false;
      put_bit(bytes, 68, 1);
      put_bit(bytes, 69, 1);
      put_field(bytes, sg_lane_imm_bits, 5, s1.value);
   } else if (a9_src_is_gpr(s1)) {
      if (s1.value > AGX_APPLE10_MAX_GPR)
         return false;
      put_bit(bytes, 68, 0);
      put_bit(bytes, 69, 0);
      put_field(bytes, sg_lane_reg_bits, 7, s1.value);
      put_bit(bytes, 79, fixed_src_release(I, 1));
   } else {
      return false;
   }
   return true;
}

/* Shuffle-and-fill down / SUBGROUP_ROTATE (ad 02, 12 bytes, imm & reg). */
static bool
pack_subgroup_rotate(const struct agx_apple9_vir_instr *I, unsigned dst,
                     uint8_t *bytes)
{
   static const uint8_t tmpl[12] = {
      0x27, 0x00, 0x01, 0x1a, 0x20, 0x00, 0xad, 0x02, 0x00, 0x00, 0x00, 0x90
   };
   static const uint8_t fill_bits[7] = {81, 86, 67, 82, 83, 87, 88};
   if (I->nr_srcs != 3 || I->immediate || dst > AGX_APPLE10_MAX_GPR)
      return false;
   const struct a9_src s0 = a9_src_at(I, 0);
   const struct a9_src s_fill = a9_src_at(I, 1);
   const struct a9_src s_delta = a9_src_at(I, 2);
   if (!a9_src_is_gpr(s0) || !a9_src_is_gpr(s_fill) ||
       s0.value > AGX_APPLE10_MAX_GPR || s_fill.value > AGX_APPLE10_MAX_GPR)
      return false;
   memcpy(bytes, tmpl, sizeof(tmpl));
   put_field(bytes, dst_bits, 7, dst);
   put_field(bytes, sg_src_a, 7, s0.value);
   put_bit(bytes, 21, fixed_src_release(I, 0));
   put_field(bytes, fill_bits, 7, s_fill.value);
   put_bit(bytes, 85, fixed_src_release(I, 1));
   if (s_delta.kind == A9_LOC_IMM) {
      if (s_delta.value > 31)
         return false;
      put_bit(bytes, 68, 1);
      put_bit(bytes, 69, 1);
      put_field(bytes, sg_lane_imm_bits, 5, s_delta.value);
   } else if (a9_src_is_gpr(s_delta)) {
      if (s_delta.value > AGX_APPLE10_MAX_GPR)
         return false;
      put_bit(bytes, 68, 0);
      put_bit(bytes, 69, 0);
      put_field(bytes, sg_lane_reg_bits, 7, s_delta.value);
      put_bit(bytes, 79, fixed_src_release(I, 2));
   } else {
      return false;
   }
   return true;
}

/* Generalized SIMD & Quad reductions and exclusive prefix scans (10 bytes). */
static bool
pack_subgroup_reduce(const struct agx_apple9_vir_instr *I, unsigned dst,
                     uint8_t *bytes)
{
   static const uint8_t tmpl[10] = {
      0x27, 0x00, 0x00, 0x08, 0x23, 0x80, 0x00, 0x02, 0x00, 0x00
   };
   const uint32_t valid_flags = AGX_APPLE9_SUBGROUP_REDUCE_QUAD |
                                AGX_APPLE9_SUBGROUP_REDUCE_PREFIX |
                                AGX_APPLE9_SUBGROUP_REDUCE_16BIT;
   if (I->nr_srcs != 1 || (I->immediate & ~(0xffu | valid_flags)) ||
       dst > AGX_APPLE10_MAX_GPR)
      return false;
   const enum agx_apple9_subgroup_reduce_op op =
      (enum agx_apple9_subgroup_reduce_op)(I->immediate & 0xffu);
   const bool quad = !!(I->immediate & AGX_APPLE9_SUBGROUP_REDUCE_QUAD);
   const bool prefix = !!(I->immediate & AGX_APPLE9_SUBGROUP_REDUCE_PREFIX);
   const bool is16 = !!(I->immediate & AGX_APPLE9_SUBGROUP_REDUCE_16BIT);
   if (!agx_apple9_subgroup_reduce_valid(op, is16 ? 16 : 32, prefix))
      return false;
   const struct a9_src s0 = a9_src_at(I, 0);
   if (!a9_src_is_gpr(s0) || s0.value > AGX_APPLE10_MAX_GPR)
      return false;

   uint8_t op_byte = 0;
   bool b25 = !is16, b47 = true, b67 = false, b70 = false;
   switch (op) {
   case AGX_APPLE9_SUBGROUP_REDUCE_AND:  op_byte = 0xa0; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_OR:   op_byte = 0xa1; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_XOR:  op_byte = 0xa2; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_IADD: op_byte = 0xa3; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_IMIN: op_byte = 0xa4; b70 = true; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_IMAX: op_byte = 0xa5; b70 = true; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_UMIN: op_byte = 0xa6; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_UMAX: op_byte = 0xa7; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_FADD: op_byte = 0xac; b25 = false; b67 = true; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_FMUL: op_byte = 0xad; b25 = false; b67 = true; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_FMIN: op_byte = 0xab; b25 = true;  break;
   case AGX_APPLE9_SUBGROUP_REDUCE_FMAX: op_byte = 0xaf; b25 = true;  break;
   case AGX_APPLE9_SUBGROUP_REDUCE_HADD: op_byte = 0xa8; b25 = true;  b47 = false; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_HMIN: op_byte = 0xab; b25 = false; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_HMAX: op_byte = 0xaf; b25 = false; break;
   default: return false;
   }

   memcpy(bytes, tmpl, sizeof(tmpl));
   bytes[6] = op_byte;
   put_field(bytes, dst_bits, 7, dst);
   put_bit(bytes, 18, !quad);
   put_bit(bytes, 25, b25);
   put_bit(bytes, 47, b47);
   put_field(bytes, sg_src_b, 7, s0.value);
   put_bit(bytes, 8, s0.hi);
   put_bit(bytes, 67, b67);
   put_bit(bytes, 70, b70);
   put_bit(bytes, 73, !prefix);
   put_bit(bytes, 34, fixed_src_release(I, 0));
   return true;
}

/* Subgroup ballot (CB != 0, 12 bytes). */
static bool
pack_ballot_nonzero(unsigned dst, const struct apple10_operand *cb,
                    uint8_t *bytes)
{
   static const uint8_t tmpl[12] = {
      0x27, 0x00, 0x00, 0x18, 0x21, 0x00, 0xae, 0x02, 0x00, 0x00, 0x00, 0x00
   };
   if (dst > AGX_APPLE10_MAX_GPR || cb->literal || cb->half)
      return false;
   memcpy(bytes, tmpl, 12);
   put_field(bytes, dst_bits, 7, dst);
   put_bit(bytes, 25, 1);
   put_field(bytes, sg_src_a, 7, cb->value);
   put_bit(bytes, 67, 1);
   put_bit(bytes, 34, cb->release);
   put_bit(bytes, 68, 1);
   put_bit(bytes, 69, 1);
   put_bit(bytes, 90, 1);
   put_bit(bytes, 83, 1);
   return true;
}

/* Native f32 add/sub/mul with abs modifiers (12B add/sub, 14B mul). */
static bool
pack_float2_native(const struct agx_apple9_vir_instr *I, unsigned dst,
                   const struct apple10_operand *ops, uint8_t *bytes,
                   unsigned *length)
{
   static const uint8_t add_tmpl[12] = {
      0x21, 0x00, 0x04, 0x0a, 0x22, 0x20, 0xa0, 0x02, 0x00, 0x00, 0x12, 0x00
   };
   static const uint8_t mul_tmpl[14] = {
      0x21, 0x00, 0x05, 0x10, 0x22, 0x80, 0xa0, 0x02, 0x18, 0x00, 0x00, 0x00,
      0x00, 0x10
   };
   static const uint8_t add_s0[7] = {83, 65, 67, 68, 69, 70, 71};
   static const uint8_t add_s1[7] = {9, 28, 29, 31, 30, 80, 48};
   static const uint8_t mul_sa[7] = {9, 29, 30, 31, 97, 64, 48};
   static const uint8_t mul_sb[7] = {71, 72, 73, 74, 75, 76, 77};
   const bool mul = I->op == AGX_APPLE9_VIR_FMUL;
   if (dst > AGX_APPLE10_MAX_GPR || ops[0].literal || ops[1].literal ||
       ops[0].sext || ops[1].sext)
      return false;
   unsigned neg = (a9_src_at(I, 0).neg ? 1u : 0u) |
                  (a9_src_at(I, 1).neg ? 2u : 0u);
   const unsigned abs_mask = (a9_src_at(I, 0).abs ? 1u : 0u) |
                             (a9_src_at(I, 1).abs ? 2u : 0u);
   if (I->op == AGX_APPLE9_VIR_FSUB)
      neg ^= 2u;
   if (mul) {
      memcpy(bytes, mul_tmpl, sizeof(mul_tmpl));
      *length = sizeof(mul_tmpl);
      put_field(bytes, mul_sa, 7, ops[0].value);
      put_bit(bytes, 8, ops[0].high);
      put_bit(bytes, 50, ops[0].half);
      put_bit(bytes, 66, ops[0].release);
      put_field(bytes, mul_sb, 7, ops[1].value);
      put_bit(bytes, 70, ops[1].high);
      put_bit(bytes, 67, !ops[1].half);
      put_bit(bytes, 79, ops[1].half);
      put_bit(bytes, 85, ops[1].release);
      put_bit(bytes, 21, util_bitcount(neg) & 1u);
      put_bit(bytes, 82, abs_mask & 1u);
      put_bit(bytes, 91, (abs_mask >> 1) & 1u);
      put_bit(bytes, 89, I->saturate);
   } else {
      memcpy(bytes, add_tmpl, sizeof(add_tmpl));
      *length = sizeof(add_tmpl);
      put_field(bytes, add_s0, 7, ops[0].value);
      put_bit(bytes, 82, ops[0].high);
      put_bit(bytes, 84, !ops[0].half);
      put_bit(bytes, 86, ops[0].half);
      put_bit(bytes, 75, ops[0].release);
      put_field(bytes, add_s1, 7, ops[1].value);
      put_bit(bytes, 8, ops[1].high);
      put_bit(bytes, 50, ops[1].half);
      put_bit(bytes, 66, ops[1].release);
      put_bit(bytes, 21, neg & 1u);
      put_bit(bytes, 90, (neg >> 1) & 1u);
      put_bit(bytes, 94, abs_mask & 1u);
      put_bit(bytes, 79, (abs_mask >> 1) & 1u);
      put_bit(bytes, 76, I->saturate);
   }
   put_field(bytes, dst_bits, 7, dst);
   return true;
}

static bool
pub_mov_is_short(const struct agx_apple9_vir_instr *I)
{
   /* The 4-byte compact publication move is unverified on M5 silicon and
    * texture/image parameter tuples written with it misbehave there (old
    * Gravity always used the 10-byte logic export). AGX_G17G_SHORT_PUBMOV=1
    * re-enables it for experiments. */
   static int short_ok = -1;
   if (short_ok < 0) {
      const char *e = getenv("AGX_G17G_SHORT_PUBMOV");
      short_ok = e ? atoi(e) : 0;
   }
   if (!short_ok)
      return false;
   const unsigned mode = I->immediate & AGX_APPLE9_PUB_MOV_MODE_MASK;
   return !(I->immediate & ~AGX_APPLE9_PUB_MOV_MODE_MASK) &&
          mode == AGX_APPLE9_PUB_MOV_NORMAL &&
          a9_dst_is_pub(I->dst) && I->dst.comps == 1 && I->dst.value < 64u &&
          I->nr_srcs == 1 && a9_src_is_gpr(a9_src_at(I, 0)) &&
          a9_src_at(I, 0).value < 64u &&
          I->producer_scoreboard_slot <= AGX_APPLE9_SCOREBOARD_SLOT_1 &&
          util_bitcount(I->wait_mask) <= 1;
}

/* Publication move: 4B compact form (verified native on G17G when dst/src < 64
 * and popcount(wait_mask) <= 1), or 10B native logic export. */
static bool
pack_pub_mov(const struct agx_apple9_vir_instr *I,
             struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t slot_bits[3] = {40, 41, 42};
   if ((I->immediate & ~AGX_APPLE9_PUB_MOV_MODE_MASK) ||
       !a9_dst_is_pub(I->dst) || I->nr_srcs != 1 ||
       !a9_src_is_gpr(a9_src_at(I, 0)))
      return false;
   const unsigned mode = I->immediate & AGX_APPLE9_PUB_MOV_MODE_MASK;
   const unsigned pub = I->dst.value;
   const unsigned src = a9_src_at(I, 0).value;
   if (pub >= AGX_APPLE9_PUBLICATION_COUNT || src > AGX_APPLE10_MAX_GPR)
      return false;

   if (pub_mov_is_short(I)) {
      const bool live = !a9_src_at(I, 0).kill;
      const unsigned wait_code = I->wait_mask ? (unsigned)ffs(I->wait_mask) : 0u;
      uint8_t write[4] = {
         (uint8_t)(((pub & 0xfu) << 4) | 0x0bu),
         (uint8_t)((src << 1) | (live ? 0x80u : 0u)),
         (uint8_t)(0x21u | (live ? 0u : 0x08u) | (((pub >> 4) & 3u) << 6)),
         (uint8_t)(0x04u | (wait_code << 5)),
      };
      emit(packed, write, sizeof(write));
      return true;
   }

   if (mode == AGX_APPLE9_PUB_MOV_PAIR_SPLIT) {
      if (I->dst.comps != 2 || pub > AGX_APPLE9_PUBLICATION_COUNT - 2 ||
          (pub & 1u))
         return false;
   } else if (I->dst.comps != 1) {
      return false;
   }

   /* Never release a duplicate GPR across both operands of IOR(r, r). */
   const struct apple10_operand op = {
      .value = src,
      .release = false,
   };
   uint8_t bytes[10];
   if (!pack_logic(AGX_APPLE9_VIR_IOR, 0, &op, &op, true, bytes))
      return false;
   put_bit(bytes, 36, 0);
   put_field(bytes, dst_bits, 7, pub & 0x7fu);
   put_bit(bytes, 20, pub >> 7);
   if (mode == AGX_APPLE9_PUB_MOV_PAIR_LANE_MAJOR ||
       mode == AGX_APPLE9_PUB_MOV_PAIR_SPLIT ||
       mode == AGX_APPLE9_PUB_MOV_BLOCK_STORE) {
      put_field(bytes, slot_bits, 3, 7);
   } else if (I->producer_scoreboard_slot) {
      if (I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      put_field(bytes, slot_bits, 3, I->producer_scoreboard_slot - 1u);
   }
   if (!put_alu_wait_mask(bytes, I->wait_mask, true))
      return false;
   emit(packed, bytes, sizeof(bytes));
   return true;
}

static bool
ior_uniform_is_short(const struct agx_apple9_vir_instr *I)
{
   return I->nr_srcs == 0 && a9_dst_is_gpr(I->dst) && I->dst.comps == 1 &&
          I->dst.value < 64u && I->immediate < 64u &&
          util_bitcount(I->wait_mask) <= 1;
}

/* Uniform -> GPR move (4B short form for dst < 64 & u < 64, or Apple10 native
 * 8B form supporting all GPRs r0..r127, all uniforms u0..u255, and full ALU
 * wait masks). */
static bool
pack_ior_uniform(const struct agx_apple9_vir_instr *I,
                 struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t tmpl[8] = {
      0x23, 0x00, 0x07, 0x02, 0x22, 0xa0, 0xac, 0x02
   };
   static const uint8_t uni_bits[8] = {9, 27, 28, 29, 30, 31, 48, 49};

   if (I->nr_srcs != 0 || !a9_dst_is_gpr(I->dst) || I->dst.comps != 1 ||
       I->dst.value > AGX_APPLE10_MAX_GPR ||
       I->immediate >= AGX_APPLE9_UNIFORM_COUNT)
      return false;

   if (ior_uniform_is_short(I)) {
      const unsigned dst = I->dst.value;
      const unsigned uni = I->immediate;
      const unsigned wait_code = I->wait_mask ? (unsigned)ffs(I->wait_mask) : 0u;
      uint8_t bytes[4] = {
         (uint8_t)(((dst & 0xfu) << 4) | 0x0bu),
         (uint8_t)((uni & 0x3fu) << 1),
         (uint8_t)(0x01u | (((dst >> 4) & 3u) << 6)),
         (uint8_t)(0x08u | (wait_code << 5)),
      };
      emit(packed, bytes, sizeof(bytes));
      return true;
   }

   uint8_t bytes[8];
   memcpy(bytes, tmpl, sizeof(bytes));
   put_field(bytes, dst_bits, 7, I->dst.value);
   put_field(bytes, uni_bits, 8, I->immediate);
   if (!put_alu_wait_mask(bytes, I->wait_mask, false))
      return false;
   emit(packed, bytes, sizeof(bytes));
   return true;
}

static bool
store_uniform_is_short(const struct agx_apple9_vir_instr *I)
{
   return I->u.uni.op == 0 && I->nr_srcs == 1 && I->immediate < 64u &&
          a9_src_is_gpr(a9_src_at(I, 0)) && a9_src_at(I, 0).value < 64u &&
          util_bitcount(I->wait_mask) <= 1;
}

/* MMA16 (10 bytes). */
static const uint8_t mma16_a_bits[7] = {26, 27, 28, 25, 24, 31, 29};
static const uint8_t mma16_b_bits[7] = {71, 72, 73, 74, 75, 76, 42};
static const uint8_t mma16_fixed_ones[] = {
   0, 1, 2, 5, 16, 18, 33, 37, 53, 55, 57
};

static bool
mma16_type_int(enum agx_apple10_mma16_type t)
{
   return t == AGX_APPLE10_MMA16_U8 || t == AGX_APPLE10_MMA16_S8;
}

bool
agx_apple10_encode_mma16(uint8_t bytes[AGX_APPLE10_MMA16_BYTES],
                         const struct agx_apple10_mma16 *m)
{
   const bool integer = mma16_type_int(m->a_type);
   if (integer != mma16_type_int(m->b_type) ||
       m->a_type > AGX_APPLE10_MMA16_S8 || m->b_type > AGX_APPLE10_MMA16_S8)
      return false;
   const unsigned words = integer ? 2u : 4u;
   if (m->dst + 8 > AGX_APPLE10_GPR_COUNT ||
       m->a + words > AGX_APPLE10_GPR_COUNT ||
       m->b + words > AGX_APPLE10_GPR_COUNT)
      return false;
   if ((m->dst & 7u) || (m->a & (words - 1u)) || (m->b & 3u))
      return false;
   if ((m->release_a && m->a < m->dst + 8 && m->dst < m->a + words) ||
       (m->release_b && m->b < m->dst + 8 && m->dst < m->b + words))
      return false;

   memset(bytes, 0, AGX_APPLE10_MMA16_BYTES);
   put_bits_list(bytes, mma16_fixed_ones, ARRAY_SIZE(mma16_fixed_ones));
   put_field(bytes, dst_bits, 7, m->dst);
   put_field(bytes, mma16_a_bits, 7, m->a);
   put_field(bytes, mma16_b_bits, 7, m->b);
   put_field(bytes, alu_wait_bits, 8, m->wait_mask);
   put_bit(bytes, 21, m->release_a);
   put_bit(bytes, 41, m->release_b);
   put_bit(bytes, 35, m->chain);
   put_bit(bytes, 65, !m->accumulate);
   put_bit(bytes, 48, integer);
   if (integer) {
      put_bit(bytes, 70, m->a_type == AGX_APPLE10_MMA16_S8);
      put_bit(bytes, 43, m->b_type == AGX_APPLE10_MMA16_S8);
   } else {
      put_bit(bytes, 50, m->a_type == AGX_APPLE10_MMA16_F16);
      put_bit(bytes, 62, m->b_type == AGX_APPLE10_MMA16_F16);
   }
   return true;
}

static bool
mma16_release_disabled(void)
{
   static int disabled = -1;
   if (disabled < 0)
      disabled = debug_get_bool_option("AGX_APPLE10_MMA16_NO_RELEASE", false);
   return disabled;
}

static bool
mma16_tuple_release(const struct agx_apple9_vir_instr *I, unsigned first,
                    unsigned words)
{
   if (mma16_release_disabled())
      return false;
   for (unsigned c = 0; c < words; ++c) {
      if (!fixed_src_release(I, first + c))
         return false;
   }
   return true;
}

/* Apple10 (G17G) hardware ray-tracing R1 (RT.a9 14B write / RT.a8 16B read). */
static bool
pack_rt_r1(const struct agx_apple9_vir_instr *I, uint8_t out[16], unsigned *len_out)
{
   static const uint8_t D_bits[7] = {4, 59, 60, 7, 61, 23, 19};
   static const uint8_t X_bits[6] = {85, 87, 88, 89, 90, 91};
   static const uint8_t S_bits[7] = {45, 46, 47, 62, 26, 31, 8};

   const bool is_read = (I->op == AGX_APPLE9_VIR_RT_READ);
   const unsigned count = I->u.rt.count;
   const uint8_t flags = I->u.rt.flags;
   const bool s_is_unif = (flags & AGX_APPLE10_RT_FLAG_S_UNIF) != 0;
   const bool x_en = (flags & AGX_APPLE10_RT_FLAG_X_EN) != 0;
   const bool b10_6 = (flags & AGX_APPLE10_RT_FLAG_B10_6) != 0;
   const bool sp3_hdr64 = (flags & AGX_APPLE10_RT_FLAG_SP3_HDR64) != 0;
   const bool b13_04 = (flags & AGX_APPLE10_RT_FLAG_B13_04) != 0;
   const bool d_hi = (flags & AGX_APPLE10_RT_FLAG_D_HI) != 0;
   const bool b12_02 = (flags & AGX_APPLE10_RT_FLAG_B12_02) != 0;

   if (count < 1 || count > 4 || (I->wait_mask & ~BITFIELD_MASK(6)))
      return false;

   unsigned D = 0, X = 0, S = 0;
   if (is_read) {
      if (!a9_dst_is_gpr(I->dst) || I->dst.comps != count || I->dst.value > 63 ||
          I->producer_scoreboard_slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
          I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      D = I->dst.value;
      if (!a9_src_is_gpr(a9_src_at(I, 0)) || a9_src_at(I, 0).value > 63)
         return false;
      X = a9_src_at(I, 0).value;
      if (s_is_unif) {
         S = I->u.rt.s_unif;
      } else {
         if (I->nr_srcs < 2 || !a9_src_is_gpr(a9_src_at(I, 1)) ||
             a9_src_at(I, 1).value > 63)
            return false;
         S = a9_src_at(I, 1).value;
      }
   } else {
      if (!a9_src_is_gpr(a9_src_at(I, 0)) || a9_src_at(I, 0).value > 63)
         return false;
      D = a9_src_at(I, 0).value;
      for (unsigned c = 1; c < count; ++c) {
         if (!a9_src_is_gpr(a9_src_at(I, c)) || a9_src_at(I, c).value != D + c)
            return false;
      }
      if (!a9_src_is_gpr(a9_src_at(I, count)) || a9_src_at(I, count).value > 63)
         return false;
      X = a9_src_at(I, count).value;
      if (s_is_unif) {
         S = I->u.rt.s_unif;
      } else {
         if (I->nr_srcs < count + 2 || !a9_src_is_gpr(a9_src_at(I, count + 1)) ||
             a9_src_at(I, count + 1).value > 63)
            return false;
         S = a9_src_at(I, count + 1).value;
      }
   }

   /* Width sub-code & bit 94 (b11[6]) */
   uint8_t sub = 0;
   uint8_t b11hi = sp3_hdr64 ? 1u : 0u;
   if (is_read) {
      static const uint8_t rd_sub[5] = {0, 0, 8, 12, 6};
      sub = rd_sub[count];
   } else {
      /* Bit 80 (sub[0]) on Apple10 RT.a9 writes is D_release (frees D..D+count-1
       * in the hardware register renamer!). Keep bit 80 = 0 so live source GPRs
       * are preserved across the write! */
      if (count == 1)      { sub = 0; }
      else if (count == 2) { sub = 8; }
      else if (count == 3) { sub = 8; b11hi |= 4u; }
      else                 { sub = 2; b11hi |= 4u; }
   }

   const uint8_t off = I->u.rt.off;
   const uint8_t b8 = (uint8_t)(((off >> 4) << 4) | (x_en ? 0x02u : 0x00u));
   const uint8_t b9 = (uint8_t)(((off & 0x0fu) << 4) | ((I->u.rt.sp & 0x03u) << 2));
   const uint8_t b5_lo = is_read
      ? (uint8_t)((I->u.rt.b5_flags & 0x18u) | ((I->producer_scoreboard_slot - 1u) & 0x07u))
      : (uint8_t)(I->u.rt.b5_flags & 0x1fu);

   memset(out, 0, 16);
   out[0] = (flags & AGX_APPLE10_RT_FLAG_WAIT_SLOT7) ? 0x2fu : 0x27u;
   out[2] = 0x01;
   out[3] = (uint8_t)(I->u.rt.gb | (d_hi ? 0x01u : 0x00u));
   out[4] = (uint8_t)((I->u.rt.b4_flags & 0xefu) | (s_is_unif ? 0x10u : 0x00u));
   out[5] = b5_lo;
   out[6] = is_read ? 0xa8u : 0xa9u;
   out[7] = 0x02;
   out[8] = b8;
   out[9] = b9;
   out[10] = (uint8_t)((sub & 0x0fu) | (b10_6 ? 0x40u : 0x00u));
   out[11] = (uint8_t)(b11hi << 4);
   out[12] = b12_02 ? 0x02u : 0x01u;
   out[13] = b13_04 ? 0x04u : 0x84u;
   if (is_read) {
      out[14] = (uint8_t)(I->u.rt.ext_le & 0xffu);
      out[15] = (uint8_t)(I->u.rt.ext_le >> 8);
   }
   put_field(out, D_bits, 7, D);
   put_field(out, S_bits, 7, S);
   put_field(out, X_bits, 6, X);
   if (!put_alu_wait_mask(out, I->wait_mask, false))
      return false;
   *len_out = is_read ? 16u : 14u;
   return true;
}

static bool
pack_rt_vote_ae(const struct agx_apple9_vir_instr *I, uint8_t out[14])
{
   if (I->nr_srcs != 2 || !a9_src_is_gpr(a9_src_at(I, 0)) ||
       !a9_src_is_gpr(a9_src_at(I, 1)))
      return false;
   const unsigned reg = a9_src_at(I, 0).value;
   if ((reg & 1u) || reg >= 32 || a9_src_at(I, 1).value != reg + 1)
      return false;
   const uint8_t u_as_id = (uint8_t)(I->immediate & 0xffu);
   const uint8_t b13 = (uint8_t)((I->immediate >> 8) & 0xffu);
   const uint8_t b10 = (uint8_t)((reg & 0x0fu) | (((reg >> 4) & 1u) << 5));
   const uint8_t bytes[14] = {
      0x27, 0x04, 0x29, 0x01, 0xa2, 0xc1, 0xae, 0x02,
      0x01, (uint8_t)(0x68u + u_as_id), b10, 0x00, 0x00, b13
   };
   memcpy(out, bytes, 14);
   return true;
}

static bool
pack_rt_sync(const struct agx_apple9_vir_instr *I, uint8_t out[6])
{
   const uint8_t bytes[6] = { 0x17, (uint8_t)(I->immediate & 0xffu), 0x00, 0x06, 0x00, 0x00 };
   memcpy(out, bytes, 6);
   return true;
}

static bool
pack_rt_step_read(const struct agx_apple9_vir_instr *I, uint8_t out[16])
{
   static const uint8_t D_bits[7] = {4, 59, 60, 7, 61, 23, 19};
   static const uint8_t S_bits[7] = {45, 46, 47, 62, 26, 31, 8};
   if (!a9_dst_is_gpr(I->dst) || I->dst.comps != 1 || I->dst.value > 63 ||
       I->nr_srcs != 1 || !a9_src_is_gpr(a9_src_at(I, 0)) ||
       a9_src_at(I, 0).value > 63 ||
       I->producer_scoreboard_slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
       I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6 ||
       (I->wait_mask & ~BITFIELD_MASK(6)))
      return false;
   memset(out, 0, 16);
   out[0] = 0x07; /* op5 = 0 for 0x88 */
   out[2] = 0x01;
   out[3] = 0x08;
   out[4] = 0x02;
   out[5] = (uint8_t)((I->producer_scoreboard_slot - 1u) & 0x07u);
   out[6] = 0x88;
   out[7] = 0x02;
   out[8] = 0x00;
   out[9] = 0x70; /* sp=0, off=+7 */
   out[12] = 0x01;
   out[13] = 0x04;
   put_field(out, D_bits, 7, I->dst.value);
   put_field(out, S_bits, 7, a9_src_at(I, 0).value);
   return put_alu_wait_mask(out, I->wait_mask, false);
}

static bool
pack_rt_vote_af(uint8_t out[8])
{
   static const uint8_t bytes[8] = {0x27, 0x04, 0x09, 0x00, 0x32, 0xc0, 0xaf, 0x02};
   memcpy(out, bytes, 8);
   return true;
}

static bool
pack_rt_pub(const struct agx_apple9_vir_instr *I, uint8_t out[16], unsigned *len_out)
{
   static const uint8_t S_bits[7] = {45, 46, 47, 62, 26, 31, 8};
   if (I->nr_srcs != 1 || !a9_src_is_gpr(a9_src_at(I, 0)))
      return false;
   const unsigned src = a9_src_at(I, 0).value;
   if (I->immediate == 0x200u) {
      if (src > 127)
         return false;
      static const uint8_t rt2[16] = {
         0x27, 0x00, 0x21, 0x12, 0x82, 0x00, 0xa8, 0x02,
         0x00, 0x00, 0x03, 0x00, 0x01, 0x84, 0x01, 0x00
      };
      memcpy(out, rt2, 16);
      put_field(out, S_bits, 7, src);
      *len_out = 16;
      return true;
   }
   if (src > 63)
      return false;
   const unsigned pub = I->immediate & 0x0fu;
   const bool live = (I->immediate & 0x100u) != 0;
   out[0] = (uint8_t)((pub << 4) | 0x0bu);
   out[1] = (uint8_t)((src << 1) | (live ? 0x80u : 0x00u));
   out[2] = (uint8_t)(0x21u | (live ? 0x00u : 0x08u));
   out[3] = 0x04u;
   *len_out = 4;
   return true;
}

static bool
pack_mma16(const struct agx_apple9_vir_instr *I,
           uint8_t bytes[AGX_APPLE10_MMA16_BYTES])
{
   if (!agx_apple10_mma16_types_valid(I->u.mma16.a_type, I->u.mma16.b_type) ||
       !a9_dst_is_gpr(I->dst) || I->dst.comps != 8 || I->saturate ||
       (I->wait_mask & ~BITFIELD_MASK(6)))
      return false;
   const unsigned words = agx_apple10_mma16_a_words(I);
   const bool accumulate = I->u.mma16.accumulate;
   if (I->nr_srcs != 2u * words + (accumulate ? 8u : 0u))
      return false;

   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      const struct a9_src src = a9_src_at(I, s);
      if (!a9_src_is_gpr(src) || src.half || src.abs || src.neg || src.sext)
         return false;
   }
   const unsigned dst = I->dst.value;
   const unsigned a = a9_src_at(I, 0).value;
   const unsigned b = a9_src_at(I, words).value;
   for (unsigned c = 0; c < words; ++c) {
      if (a9_src_at(I, c).value != a + c ||
          a9_src_at(I, words + c).value != b + c)
         return false;
   }
   for (unsigned c = 0; accumulate && c < 8; ++c) {
      if (a9_src_at(I, 2u * words + c).value != dst + c)
         return false;
   }

   const struct agx_apple10_mma16 m = {
      .dst = dst,
      .a = a,
      .b = b,
      .a_type = (enum agx_apple10_mma16_type)I->u.mma16.a_type,
      .b_type = (enum agx_apple10_mma16_type)I->u.mma16.b_type,
      .accumulate = accumulate,
      .chain = accumulate && I->u.mma16.chain,
      .release_a = mma16_tuple_release(I, 0, words),
      .release_b = mma16_tuple_release(I, words, words),
      .wait_mask = I->wait_mask,
   };
   return agx_apple10_encode_mma16(bytes, &m);
}

static bool
float2_needs_apple10(const struct agx_apple9_vir_instr *I)
{
   if (a9_dst_is_pub(I->dst) || I->nr_srcs != 2)
      return false;
   const struct a9_src s0 = a9_src_at(I, 0);
   const struct a9_src s1 = a9_src_at(I, 1);
   if (a9_src_is_inline(s0) || a9_src_is_inline(s1))
      return false;
   return s0.abs || s1.abs;
}

bool
agx_apple10_handles(const struct agx_apple9_vir_instr *I)
{
   if (is_control(I))
      return true;
   switch (I->op) {
   case AGX_APPLE9_VIR_MMA16:
   case AGX_APPLE9_VIR_RT_WRITE:
   case AGX_APPLE9_VIR_RT_READ:
   case AGX_APPLE9_VIR_RT_VOTE_AE:
   case AGX_APPLE9_VIR_RT_SYNC:
   case AGX_APPLE9_VIR_RT_PUB:
   case AGX_APPLE9_VIR_RT_STEP_READ:
   case AGX_APPLE9_VIR_RT_VOTE_AF:
   case AGX_APPLE9_VIR_DEVICE_LOAD:
   case AGX_APPLE9_VIR_DEVICE_STORE:
   case AGX_APPLE9_VIR_SHARED_LOAD:
   case AGX_APPLE9_VIR_SHARED_STORE:
   case AGX_APPLE9_VIR_PRIVATE_LOAD:
   case AGX_APPLE9_VIR_PRIVATE_STORE:
   case AGX_APPLE9_VIR_SPILL_STORE:
   case AGX_APPLE9_VIR_SPILL_LOAD:
   case AGX_APPLE9_VIR_SHARED_ATOMIC:
   case AGX_APPLE9_VIR_DEVICE_ATOMIC:
   case AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT:
   case AGX_APPLE9_VIR_WORKGROUP_BARRIER:
   case AGX_APPLE9_VIR_WAIT:
   case AGX_APPLE9_VIR_STORE_UNIFORM:
   case AGX_APPLE9_VIR_PUB_MOV:
   case AGX_APPLE9_VIR_VARY_STORE:
   case AGX_APPLE9_VIR_IADD:
   case AGX_APPLE9_VIR_ISUB:
   case AGX_APPLE9_VIR_IMAD:
   case AGX_APPLE9_VIR_IMUL_WIDE:
   case AGX_APPLE9_VIR_ISHL:
   case AGX_APPLE9_VIR_USHR:
   case AGX_APPLE9_VIR_ISHR:
   case AGX_APPLE9_VIR_EXTR:
   case AGX_APPLE9_VIR_BIT_COUNT:
   case AGX_APPLE9_VIR_UFIND_MSB:
   case AGX_APPLE9_VIR_BIT_REVERSE:
   case AGX_APPLE9_VIR_IAND:
   case AGX_APPLE9_VIR_IANDN:
   case AGX_APPLE9_VIR_IOR:
   case AGX_APPLE9_VIR_IXOR:
   case AGX_APPLE9_VIR_U2F32:
   case AGX_APPLE9_VIR_I2F32:
   case AGX_APPLE9_VIR_U2F16:
   case AGX_APPLE9_VIR_I2F16:
   case AGX_APPLE9_VIR_U16_2F16:
   case AGX_APPLE9_VIR_I16_2F16:
   case AGX_APPLE9_VIR_F2I32:
   case AGX_APPLE9_VIR_F2U32:
   case AGX_APPLE9_VIR_F2I16:
   case AGX_APPLE9_VIR_F2U16:
   case AGX_APPLE9_VIR_F2I8:
   case AGX_APPLE9_VIR_F2U8:
   case AGX_APPLE9_VIR_TEXTURE_SAMPLE:
   case AGX_APPLE9_VIR_IMAGE_STORE:
   case AGX_APPLE9_VIR_BLOCK_IMAGE_STORE:
   case AGX_APPLE9_VIR_ITER:
   case AGX_APPLE9_VIR_ITER_FLAT:
   case AGX_APPLE9_VIR_INTERPOLATION_POSITION:
   case AGX_APPLE9_VIR_TILE_LOAD:
   case AGX_APPLE9_VIR_TILE_STORE:
   case AGX_APPLE9_VIR_COVERAGE:
   case AGX_APPLE9_VIR_DEPTH_STORE:
   case AGX_APPLE9_VIR_DERIVATIVE:
   case AGX_APPLE9_VIR_CUBE:
   case AGX_APPLE9_VIR_UNPACK_NORM:
   case AGX_APPLE9_VIR_PACK_UNORM_2X16:
   case AGX_APPLE9_VIR_PACK_SNORM_2X16:
   case AGX_APPLE9_VIR_PACK_NORM_PART:
   case AGX_APPLE9_VIR_PACK_FORMAT:
   case AGX_APPLE9_VIR_SUBGROUP_BALLOT:
   case AGX_APPLE9_VIR_SUBGROUP_REDUCE:
   case AGX_APPLE9_VIR_SUBGROUP_SHUFFLE:
   case AGX_APPLE9_VIR_SUBGROUP_ROTATE:
   case AGX_APPLE9_VIR_ABI_RETURN:
      return true;
   case AGX_APPLE9_VIR_IOR_UNIFORM:
      return I->nr_srcs == 0;
   case AGX_APPLE9_VIR_DEVICE_FENCE:
      return I->immediate == AGX_APPLE9_FENCE_DEVICE ||
             I->immediate == AGX_APPLE9_FENCE_DEVICE_ACQUIRE ||
             I->immediate == AGX_APPLE9_FENCE_DEVICE_G17G ||
             I->immediate == AGX_APPLE9_FENCE_TEXTURE ||
             I->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE ||
             I->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE_FS ||
             I->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP ||
             I->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP_MEM ||
             I->immediate == AGX_APPLE9_FENCE_TEX_INVALIDATE ||
             I->immediate == AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP ||
             I->immediate == AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP_MEM;
   case AGX_APPLE9_VIR_TILE_ACCESS:
   case AGX_APPLE9_VIR_TILE_FENCE:
      return tile_order_bytes(I) != NULL;
   case AGX_APPLE9_VIR_FADD:
   case AGX_APPLE9_VIR_FSUB:
   case AGX_APPLE9_VIR_FMUL:
      return float2_needs_apple10(I);
   case AGX_APPLE9_VIR_SELECT:
      return select_native_ok(I);
   case AGX_APPLE9_VIR_ZERO_HI16:
      /* Apple9 passthrough handles immediate == 0 (ZERO_HI16); Apple10 adds
       * immediate == 1 for ZERO_LO16 (03 00 00 00, bf16 -> f32). */
      return I->immediate == 1u;
   default: {
      struct apple10_special d;
      unsigned round;
      bool src16, dst16;
      return special_desc((enum agx_apple9_vir_opcode)I->op, &d, &round,
                          &src16, &dst16);
   }
   }
}

enum agx_apple9_dependency_layout
agx_apple10_dependency_layout(const struct agx_apple9_vir_instr *I)
{
   if (is_control(I))
      return AGX_APPLE9_DEPENDENCY_NONE;
   switch (I->op) {
   case AGX_APPLE9_VIR_DEVICE_LOAD:
   case AGX_APPLE9_VIR_DEVICE_STORE:
   case AGX_APPLE9_VIR_SHARED_LOAD:
   case AGX_APPLE9_VIR_SHARED_STORE:
   case AGX_APPLE9_VIR_PRIVATE_LOAD:
   case AGX_APPLE9_VIR_PRIVATE_STORE:
   case AGX_APPLE9_VIR_SHARED_ATOMIC:
   case AGX_APPLE9_VIR_DEVICE_ATOMIC:
      return AGX_APPLE10_DEPENDENCY_INDEX;
   case AGX_APPLE9_VIR_IOR_UNIFORM:
      return ior_uniform_is_short(I) ? AGX_APPLE10_DEPENDENCY_INDEX
                                     : AGX_APPLE10_DEPENDENCY_MASK;
   case AGX_APPLE9_VIR_STORE_UNIFORM:
      return store_uniform_is_short(I) ? AGX_APPLE10_DEPENDENCY_INDEX
                                       : AGX_APPLE10_DEPENDENCY_MASK;
   case AGX_APPLE9_VIR_PUB_MOV:
      return pub_mov_is_short(I) ? AGX_APPLE10_DEPENDENCY_INDEX
                                 : AGX_APPLE10_DEPENDENCY_MASK;
   case AGX_APPLE9_VIR_RT_WRITE:
   case AGX_APPLE9_VIR_RT_READ:
   case AGX_APPLE9_VIR_RT_STEP_READ:
   case AGX_APPLE9_VIR_RT_VOTE_AE:
   case AGX_APPLE9_VIR_RT_SYNC:
   case AGX_APPLE9_VIR_RT_PUB:
   case AGX_APPLE9_VIR_RT_VOTE_AF:
      return AGX_APPLE9_DEPENDENCY_NONE;
   case AGX_APPLE9_VIR_TEXTURE_SAMPLE:
   case AGX_APPLE9_VIR_IMAGE_STORE:
   case AGX_APPLE9_VIR_ITER:
   case AGX_APPLE9_VIR_ITER_FLAT:
   case AGX_APPLE9_VIR_TILE_ACCESS:
   case AGX_APPLE9_VIR_TILE_FENCE:
   case AGX_APPLE9_VIR_WORKGROUP_BARRIER:
   case AGX_APPLE9_VIR_DEVICE_FENCE:
   case AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT:
   case AGX_APPLE9_VIR_WAIT:
   case AGX_APPLE9_VIR_ZERO_HI16:
      return AGX_APPLE9_DEPENDENCY_NONE;
   default:
      return AGX_APPLE10_DEPENDENCY_MASK;
   }
}

bool
agx_apple10_pack(const struct agx_apple9_vir_instr *I,
                 struct agx_apple9_packed_instruction *packed,
                 const char **reason)
{
   memset(packed, 0, sizeof(*packed));
   struct apple10_operand ops[4];
   uint8_t bytes[16];

   if (is_control(I)) {
      unsigned length = 0;
      if (I->wait_mask || !pack_control(I, bytes, &length))
         goto fail;
      emit(packed, bytes, length);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_ABI_RETURN) {
      if (I->nr_srcs || I->immediate)
         goto fail;
      agx_apple10_encode_return(bytes);
      if (!put_alu_wait_mask(bytes, I->wait_mask, false))
         goto fail;
      emit(packed, bytes, 8);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_MMA16) {
      if (!pack_mma16(I, bytes))
         goto fail;
      emit(packed, bytes, AGX_APPLE10_MMA16_BYTES);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_RT_WRITE || I->op == AGX_APPLE9_VIR_RT_READ) {
      unsigned len = 0;
      if (!pack_rt_r1(I, bytes, &len))
         goto fail;
      emit(packed, bytes, len);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_RT_VOTE_AE) {
      if (!pack_rt_vote_ae(I, bytes))
         goto fail;
      emit(packed, bytes, 14);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_RT_SYNC) {
      if (!pack_rt_sync(I, bytes))
         goto fail;
      emit(packed, bytes, 6);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_RT_PUB) {
      unsigned len = 0;
      if (!pack_rt_pub(I, bytes, &len))
         goto fail;
      emit(packed, bytes, len);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_RT_STEP_READ) {
      if (!pack_rt_step_read(I, bytes))
         goto fail;
      emit(packed, bytes, 16);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_RT_VOTE_AF) {
      if (!pack_rt_vote_af(bytes))
         goto fail;
      emit(packed, bytes, 8);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
       I->op == AGX_APPLE9_VIR_DEVICE_STORE ||
       I->op == AGX_APPLE9_VIR_SHARED_LOAD ||
       I->op == AGX_APPLE9_VIR_SHARED_STORE ||
       I->op == AGX_APPLE9_VIR_PRIVATE_LOAD ||
       I->op == AGX_APPLE9_VIR_PRIVATE_STORE) {
      if (!pack_memory_unified(I, bytes))
         goto fail;
      emit(packed, bytes, 14);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_SPILL_STORE ||
       I->op == AGX_APPLE9_VIR_SPILL_LOAD) {
      if (!pack_spill(I, bytes))
         goto fail;
      emit(packed, bytes, 8);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_SHARED_ATOMIC ||
       I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) {
      if (!pack_atomic(I, bytes))
         goto fail;
      emit(packed, bytes, 12);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
      const unsigned slot = I->producer_scoreboard_slot;
      if (I->wait_mask || slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
          slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         goto fail;
      static const uint8_t wait[6] = {0x0f, 0x00, 0x00, 0x06, 0x00, 0x00};
      memcpy(bytes, wait, sizeof(wait));
      put_bit(bytes, 42 + slot - 1, 1);
      emit(packed, bytes, sizeof(wait));
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER) {
      if (I->wait_mask)
         goto fail;
      static const uint8_t barrier[12] = {
         0x0f, 0x69, 0x00, 0x06, 0x00, 0x00,
         0x27, 0x51, 0x00, 0x06, 0x00, 0x00
      };
      emit(packed, barrier, sizeof(barrier));
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_DEVICE_FENCE) {
      if (I->wait_mask)
         goto fail;
      switch (I->immediate) {
      case AGX_APPLE9_FENCE_TEXTURE: {
         static const uint8_t fence[18] = {
            0x87, 0x26, 0x00, 0x06, 0x00, 0x04,
            0x87, 0x1e, 0x00, 0x06, 0x00, 0x00,
            0x0f, 0x2b, 0x00, 0x06, 0x00, 0x00
         };
         emit(packed, fence, sizeof(fence));
         return true;
      }
      case AGX_APPLE9_FENCE_IMAGE_WRITE:
      case AGX_APPLE9_FENCE_IMAGE_WRITE_FS:
      case AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP:
      case AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP_MEM: {
         static const uint8_t flush[6] = {0x87, 0x26, 0x00, 0x06, 0x00, 0x04};
         emit(packed, flush, sizeof(flush));
         return true;
      }
      case AGX_APPLE9_FENCE_TEX_INVALIDATE:
      case AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP:
      case AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP_MEM: {
         static const uint8_t inv[6] = {0x87, 0x1e, 0x00, 0x06, 0x00, 0x00};
         emit(packed, inv, sizeof(inv));
         return true;
      }
      case AGX_APPLE9_FENCE_DEVICE_ACQUIRE: {
         static const uint8_t acq[6] = {0x0f, 0x1a, 0x00, 0x06, 0x00, 0x00};
         emit(packed, acq, sizeof(acq));
         return true;
      }
      case AGX_APPLE9_FENCE_DEVICE:
      case AGX_APPLE9_FENCE_DEVICE_G17G: {
         static const uint8_t dev[6] = {0x0f, 0x2b, 0x00, 0x06, 0x00, 0x00};
         emit(packed, dev, sizeof(dev));
         return true;
      }
      default:
         goto fail;
      }
   }
   if (I->op == AGX_APPLE9_VIR_STORE_UNIFORM) {
      if (I->u.uni.op != 0 || I->nr_srcs != 1 ||
          !a9_src_is_gpr(a9_src_at(I, 0)) ||
          I->immediate >= AGX_APPLE10_UNIFORM_WORD_COUNT)
         goto fail;
      const unsigned uniform = I->immediate;
      const unsigned src = a9_src_at(I, 0).value;
      const bool release = a9_src_at(I, 0).kill;
      if (src > AGX_APPLE10_MAX_GPR || (I->wait_mask & ~BITFIELD_MASK(6)))
         goto fail;
      if (store_uniform_is_short(I)) {
         const unsigned wait_code = I->wait_mask ? (unsigned)ffs(I->wait_mask) : 0u;
         const uint8_t write[4] = {
            (uint8_t)(((uniform & 15u) << 4) | 0x0bu),
            (uint8_t)(src << 1),
            (uint8_t)((release ? 0x09u : 0x01u) | ((uniform >> 4) << 6)),
            (uint8_t)(0x04u | (wait_code << 5)),
         };
         emit(packed, write, sizeof(write));
         return true;
      }
      const struct apple10_operand a = {.value = src, .release = release};
      const struct apple10_operand zero = {.literal = true};
      if (!pack_add(bytes, false, 0, &a, &zero, 0, false, false))
         goto fail;
      put_field(bytes, dst_bits, 7, uniform);
      put_bit(bytes, 36, 1);
      if (!put_alu_wait_mask(bytes, I->wait_mask, true))
         goto fail;
      emit(packed, bytes, 12);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_WAIT) {
      if (I->wait_mask || I->nr_srcs || !I->immediate ||
          I->immediate > BITFIELD_MASK(6))
         goto fail;
      uint8_t wait[6] = {0x0f, 0x00, 0x00, 0x06, 0x00, 0x00};
      if (I->wait_register_only)
         wait[0] = 0x07;
      for (unsigned i = 0; i < 6; ++i)
         put_bit(wait, 42 + i, (I->immediate >> i) & 1u);
      /* Old Gravity's silicon-verified standalone wait leaves bit 30 clear;
       * AGX_G17G_WAIT_B30=1 restores it for experiments. */
      static int b30 = -1;
      if (b30 < 0) {
         const char *e = getenv("AGX_G17G_WAIT_B30");
         b30 = e ? atoi(e) : 0;
      }
      put_bit(wait, 30, b30);
      emit(packed, wait, sizeof(wait));
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_IOR_UNIFORM && I->nr_srcs == 0) {
      if (!pack_ior_uniform(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_PUB_MOV) {
      if (!pack_pub_mov(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_VARY_STORE) {
      if (!pack_vary_store(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
      if (tex_read_ok(I) ? !pack_tex_read(I, packed) : !pack_sample(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_IMAGE_STORE) {
      if (!pack_image_store(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_TILE_STORE || I->op == AGX_APPLE9_VIR_TILE_LOAD) {
      if (!pack_tile(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_TILE_ACCESS || I->op == AGX_APPLE9_VIR_TILE_FENCE) {
      const uint8_t *order = tile_order_bytes(I);
      if (I->wait_mask || !order)
         goto fail;
      emit(packed, order, 6);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE) {
      if (!pack_block_image_store(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_COVERAGE || I->op == AGX_APPLE9_VIR_DEPTH_STORE) {
      if (!pack_zs_emit(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_PACK_FORMAT) {
      if (!pack_pack_format(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_DERIVATIVE) {
      if (!pack_derivative(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_UNPACK_NORM) {
      if (!pack_unpack_norm(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_PACK_UNORM_2X16 ||
       I->op == AGX_APPLE9_VIR_PACK_SNORM_2X16 ||
       I->op == AGX_APPLE9_VIR_PACK_NORM_PART) {
      if (!pack_norm_pack(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_ITER || I->op == AGX_APPLE9_VIR_ITER_FLAT ||
       I->op == AGX_APPLE9_VIR_INTERPOLATION_POSITION) {
      if (!pack_interpolation(I, packed))
         goto fail;
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_CUBE) {
      if (!a9_dst_is_gpr(I->dst) || I->immediate > 2 ||
          I->dst.comps != (I->immediate == 0 ? 2u : 1u) ||
          !gather_operands(I, 3, ops) ||
          !pack_cube(I->immediate, I->dst.value, ops, bytes) ||
          !put_alu_wait_mask(bytes, I->wait_mask, true))
         goto fail;
      emit(packed, bytes, 14);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_ZERO_HI16) {
      /* ZERO_LO16 (immediate == 1, dst < 64): 03 00 00 00. */
      if (I->immediate != 1u || I->wait_mask || I->nr_srcs != 1 ||
          !a9_dst_is_gpr(I->dst) || I->dst.value >= 64u ||
          !a9_src_is_gpr(a9_src_at(I, 0)) ||
          a9_src_at(I, 0).value != I->dst.value)
         goto fail;
      const unsigned dst = I->dst.value;
      uint8_t z[4] = {
         (uint8_t)(((dst & 0xfu) << 4) | 0x03u),
         0x00,
         (uint8_t)((dst >> 4) << 6),
         0x00,
      };
      emit(packed, z, sizeof(z));
      return true;
   }

   /* Remaining ops are scalar (or 2-word IMUL_WIDE) ALU with ALU_WAIT8. */
   const bool export_pub =
      (I->op == AGX_APPLE9_VIR_IOR || I->op == AGX_APPLE9_VIR_IXOR ||
       I->op == AGX_APPLE9_VIR_IAND || I->op == AGX_APPLE9_VIR_IANDN) &&
      a9_dst_is_pub(I->dst);
   if (export_pub) {
      if (I->dst.comps != 1)
         goto fail;
   } else {
      const unsigned want_comps = I->op == AGX_APPLE9_VIR_IMUL_WIDE ? 2u : 1u;
      if (!a9_dst_is_gpr(I->dst) || I->dst.comps != want_comps)
         goto fail;
   }
   const unsigned dst = I->dst.value;
   if (I->wait_mask & ~BITFIELD_MASK(6))
      goto fail;

   switch (I->op) {
   case AGX_APPLE9_VIR_IADD:
   case AGX_APPLE9_VIR_ISUB: {
      if (I->immediate > 4 || !gather_operands(I, 2, ops))
         goto fail;
      const bool sub = I->op == AGX_APPLE9_VIR_ISUB;
      const bool sat = !!I->saturate;
      const bool sat_signed = sat && a9_src_at(I, 0).sext;
      if (sat) {
         if (a9_src_at(I, 0).sext != a9_src_at(I, 1).sext)
            goto fail;
         ops[0].sext = false;
         ops[1].sext = false;
      }
      /* Hardware computes (A << ashift) + B or B - (A << ashift).
       * VIR computes srcs[0] +/- (srcs[1] << ashift). When !sub and
       * ashift == 0, keep canonical A = ops[0], B = ops[1]. */
      const bool swap = sub || I->immediate != 0;
      if (!pack_add(bytes, sub, dst, swap ? &ops[1] : &ops[0],
                    swap ? &ops[0] : &ops[1], I->immediate, sat,
                    sat_signed))
         goto fail;
      emit(packed, bytes, 12);
      goto done;
   }
   case AGX_APPLE9_VIR_SELECT: {
      static const uint8_t slot_bits[6] = {10, 11, 12, 13, 14, 63};
      if (!gather_operands(I, 4, ops) ||
          !pack_select_native(I, dst, ops, bytes))
         goto fail;
      for (unsigned i = 0; i < 6; ++i) {
         if (I->wait_mask & BITFIELD_BIT(i))
            put_bit(bytes, slot_bits[i], 1);
      }
      emit(packed, bytes, 14);
      return true;
   }
   case AGX_APPLE9_VIR_SUBGROUP_SHUFFLE:
      if (!pack_subgroup_shuffle(I, dst, bytes))
         goto fail;
      emit(packed, bytes, 10);
      goto done;
   case AGX_APPLE9_VIR_SUBGROUP_ROTATE:
      if (!pack_subgroup_rotate(I, dst, bytes))
         goto fail;
      emit(packed, bytes, 12);
      goto done;
   case AGX_APPLE9_VIR_SUBGROUP_REDUCE:
      if (!pack_subgroup_reduce(I, dst, bytes))
         goto fail;
      emit(packed, bytes, 10);
      goto done;
   case AGX_APPLE9_VIR_SUBGROUP_BALLOT: {
      static const uint8_t slot_bits[6] = {10, 11, 12, 13, 14, 63};
      if (I->immediate || !gather_operands(I, 1, ops) ||
          !pack_ballot_nonzero(dst, &ops[0], bytes))
         goto fail;
      for (unsigned i = 0; i < 6; ++i) {
         if (I->wait_mask & BITFIELD_BIT(i))
            put_bit(bytes, slot_bits[i], 1);
      }
      put_bit(bytes, 3, 1);
      emit(packed, bytes, 12);
      return true;
   }
   case AGX_APPLE9_VIR_IMAD:
      if (I->immediate || !gather_operands(I, 3, ops) ||
          !pack_mad(bytes, dst, &ops[0], &ops[1], &ops[2]))
         goto fail;
      emit(packed, bytes, 14);
      goto done;
   case AGX_APPLE9_VIR_IMUL_WIDE:
      if (I->immediate > 1 || !gather_operands(I, 2, ops) ||
          ops[0].literal || ops[1].literal || ops[0].half || ops[1].half ||
          dst + 1 > AGX_APPLE10_MAX_GPR)
         goto fail;
      from_template(bytes, mul64_template, 12, b_mul64_reg_bits);
      if (!set_dst(bytes, dst) || !set_a(bytes, FAMILY_MUL64, &ops[0]) ||
          !set_b(bytes, FAMILY_MUL64, false, &ops[1]))
         goto fail;
      put_bit(bytes, 43, I->immediate);
      put_bit(bytes, 95, I->immediate);
      emit(packed, bytes, 12);
      goto done;
   case AGX_APPLE9_VIR_ISHL:
   case AGX_APPLE9_VIR_USHR:
   case AGX_APPLE9_VIR_ISHR: {
      const uint8_t op = I->op == AGX_APPLE9_VIR_ISHL ? 0xa0
                       : I->op == AGX_APPLE9_VIR_USHR ? 0xa1 : 0xa3;
      const bool variable = I->nr_srcs == 2;
      unsigned width = 0;
      struct apple10_operand amount = {.literal = true};
      if (variable) {
         if (I->immediate || !gather_operands(I, 2, ops))
            goto fail;
         amount = ops[1];
      } else {
         if (!gather_operands(I, 1, ops))
            goto fail;
         amount.value = I->immediate & 31u;
         width = I->immediate >> AGX_APPLE9_SHIFT_WIDTH_SHIFT;
         if ((I->immediate & ~(31u | (63u << AGX_APPLE9_SHIFT_WIDTH_SHIFT))) ||
             (width && I->op != AGX_APPLE9_VIR_USHR) || width > 32)
            goto fail;
      }
      unsigned length = 0;
      if (width == 0 || width == 32) {
         if (!pack_shift(bytes, op, &length, dst, &ops[0], &amount))
            goto fail;
         emit(packed, bytes, length);
         goto done;
      }
      if (!pack_extract(bytes, dst, &ops[0], amount.value, width))
         goto fail;
      emit(packed, bytes, 14);
      goto done;
   }
   case AGX_APPLE9_VIR_EXTR:
      if (!pack_extr(I, dst, bytes))
         goto fail;
      emit(packed, bytes, 14);
      goto done;
   case AGX_APPLE9_VIR_IAND:
   case AGX_APPLE9_VIR_IANDN:
   case AGX_APPLE9_VIR_IOR:
   case AGX_APPLE9_VIR_IXOR: {
      if (I->immediate || !gather_operands(I, 2, ops) ||
          !pack_logic((enum agx_apple9_vir_opcode)I->op, export_pub ? 0 : dst,
                      &ops[0], &ops[1], true, bytes))
         goto fail;
      if (export_pub) {
         static const uint8_t slot_bits[3] = {40, 41, 42};
         if (dst >= AGX_APPLE9_PUBLICATION_COUNT ||
             I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
            goto fail;
         put_bit(bytes, 36, 0);
         put_field(bytes, dst_bits, 7, dst & 0x7fu);
         put_bit(bytes, 20, dst >> 7);
         if (I->param_export)
            put_field(bytes, slot_bits, 3, 7);
         else if (I->producer_scoreboard_slot)
            put_field(bytes, slot_bits, 3, I->producer_scoreboard_slot - 1u);
      }
      emit(packed, bytes, 10);
      goto done;
   }
   case AGX_APPLE9_VIR_U2F32:
   case AGX_APPLE9_VIR_I2F32:
   case AGX_APPLE9_VIR_U2F16:
   case AGX_APPLE9_VIR_I2F16:
   case AGX_APPLE9_VIR_U16_2F16:
   case AGX_APPLE9_VIR_I16_2F16:
      if (I->immediate || a9_src_at(I, 0).abs || a9_src_at(I, 0).neg ||
          !gather_operands(I, 1, ops) ||
          !pack_int_to_float(I, dst, &ops[0], bytes))
         goto fail;
      emit(packed, bytes, 10);
      goto done;
   case AGX_APPLE9_VIR_F2I32:
   case AGX_APPLE9_VIR_F2U32:
   case AGX_APPLE9_VIR_F2I16:
   case AGX_APPLE9_VIR_F2U16:
   case AGX_APPLE9_VIR_F2I8:
   case AGX_APPLE9_VIR_F2U8:
      if (I->immediate || a9_src_at(I, 0).abs ||
          !gather_operands(I, 1, ops) ||
          !pack_float_to_int(I, a9_src_at(I, 0).neg, dst, &ops[0], bytes))
         goto fail;
      emit(packed, bytes, 10);
      goto done;
   case AGX_APPLE9_VIR_FADD:
   case AGX_APPLE9_VIR_FSUB:
   case AGX_APPLE9_VIR_FMUL: {
      unsigned length = 0;
      if (I->immediate || !gather_operands(I, 2, ops) ||
          !pack_float2_native(I, dst, ops, bytes, &length))
         goto fail;
      emit(packed, bytes, length);
      goto done;
   }
   case AGX_APPLE9_VIR_BIT_COUNT:
   case AGX_APPLE9_VIR_UFIND_MSB:
   case AGX_APPLE9_VIR_BIT_REVERSE:
      if (I->immediate || !gather_operands(I, 1, ops) ||
          !pack_bit_unary(I, dst, &ops[0], bytes))
         goto fail;
      emit(packed, bytes, 10);
      goto done;
   default:
      /* The Apple9 special immediate is a width hint (2 half, 3 f32); G17G
       * takes the width from the opcode, so both share one encoding. The
       * cube-map coordinate path emits FRCP with 2. */
      if (I->immediate > 3 || I->immediate == 1 ||
          !gather_operands(I, 1, ops) ||
          !pack_special(I, dst, &ops[0], bytes))
         goto fail;
      emit(packed, bytes, 10);
      goto done;
   }

done:
   if (!put_alu_wait_mask(packed->bytes, I->wait_mask, true))
      goto fail;
   return true;

fail:
   if (reason && !*reason)
      *reason = "Apple10 instruction form is not supported";
   if (debug_get_bool_option("AGX_G17G_PACK_LOG", false)) {
      fprintf(stderr, "G17G_PACK_REJECT op=%u nr_srcs=%u imm=0x%x dst=%u.%u comps=%u",
              I->op, I->nr_srcs, I->immediate, I->dst.kind, I->dst.value,
              I->dst.comps);
      for (unsigned s = 0; s < I->nr_srcs; ++s)
         fprintf(stderr, " s%u=%u.%u", s, a9_src_at(I, s).kind, a9_src_at(I, s).value);
      if (I->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE)
         fprintf(stderr, " tex[form=%u dim=%u sh=%u ga=%u fe=%u mlod=%u lq=%u off=%u/0x%x sp=%u tb=%u sb=%u tub=%u sub=%u mask=0x%x slot=%u wait=0x%x ms=%u tmpl=%d]",
                 I->u.tex.form, I->u.tex.dimension, I->u.tex.shadow, I->u.tex.gather,
                 I->u.tex.fetch, I->u.tex.min_lod, I->u.tex.lod_query,
                 I->u.tex.has_offset, I->u.tex.offset, I->u.tex.sparse,
                 I->u.tex.texture_bindless, I->u.tex.sampler_bindless,
                 I->u.tex.texture_uniform_bindless, I->u.tex.sampler_uniform_bindless,
                 I->u.tex.result_mask, I->producer_scoreboard_slot, I->wait_mask,
                 I->u.tex.multisampled, g17g_tex_template(I) != NULL);
      fprintf(stderr, "\n");
   }
   return false;
}
