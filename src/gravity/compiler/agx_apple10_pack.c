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
#include "agx_apple10_isa.h"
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

#define A10_PUT(bytes, form, field, value)                                     \
   put_field((bytes), agx_apple10_##form##_##field,                            \
             ARRAY_SIZE(agx_apple10_##form##_##field), (value))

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

static const uint8_t *const dst_bits = agx_apple10_iadd_dst;
static const uint8_t *const a_bits = agx_apple10_iadd_a;
static const uint8_t *const b_bits = agx_apple10_iadd_b;
static const uint8_t *const b_mul64_reg_bits = agx_apple10_imul_wide_b + 1;
static const uint8_t *const c_bits = agx_apple10_imad_c;
static const uint8_t *const ashift_bits = agx_apple10_iadd_ashift;
static const uint8_t *const alu_wait_bits = agx_apple10_iadd_wait;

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
   bool uniform;
   uint32_t value;
   bool half, high, sext, release, cache;
};

static bool
apple10_rcache_enabled(void)
{
   const char *env = getenv("AGX_APPLE10_RCACHE");
   if (!env || !env[0])
      return true;
   return strcmp(env, "0") != 0 && strcmp(env, "off") != 0 &&
          strcmp(env, "false") != 0;
}

static inline bool
put_alu_wait_mask(uint8_t *bytes, uint8_t wait_mask, bool wait_slot7)
{
   /* WAIT8 forms (those that also set the hw slot 7 bit) can name hw slot 6
    * through the full 8-bit mask. */
   if (wait_mask & ~BITFIELD_MASK(wait_slot7 ? 7 : 6))
      return false;
   for (unsigned i = 0; i < 7; ++i) {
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
gather_operands_ex(const struct agx_apple9_vir_instr *I, unsigned arity,
                   struct apple10_operand *ops, bool allow_uniform)
{
   if (I->nr_srcs != arity)
      return false;
   for (unsigned s = 0; s < arity; ++s) {
      const struct a9_src src = a9_src_at(I, s);
      memset(&ops[s], 0, sizeof(ops[s]));
      if (src.kind == A9_LOC_UNIFORM) {
         if (!allow_uniform || src.value > 127u)
            return false;
         ops[s].uniform = true;
         ops[s].value = src.value;
         ops[s].half = src.half;
         ops[s].high = src.hi;
         ops[s].sext = src.sext;
         continue;
      }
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
      ops[s].cache = src.cache && !ops[s].release;
   }
   return true;
}

static bool
gather_operands(const struct agx_apple9_vir_instr *I, unsigned arity,
                struct apple10_operand *ops)
{
   return gather_operands_ex(I, arity, ops, false);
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
   if (a->uniform) {
      if (family == FAMILY_MUL64 || (a->sext && (!a->half || family != FAMILY_ADD)))
         return false;
      put_field(bytes, a_bits, 8, (a->value << 1) | (a->high ? 1u : 0u));
      put_bit(bytes, A_WIDE, !a->half);
      put_bit(bytes, A_RELEASE, 0);
      if (family == FAMILY_SHIFT) {
         put_bit(bytes, 68, 1);
         put_bit(bytes, 69, 0);
      } else {
         put_bit(bytes, 81, 1);
         put_bit(bytes, 83, 0);
      }
      if (family == FAMILY_ADD)
         put_bit(bytes, 87, a->sext);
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
   if (b->uniform) {
      if (b->sext && (!b->half || family != FAMILY_ADD || subtract))
         return false;
      put_bit(bytes, b_bits[0], b->high);
      put_field(bytes, family == FAMILY_MUL64 ? b_mul64_reg_bits : b_bits + 1, 7,
                b->value);
      put_bit(bytes, B_WIDE, !b->half);
      put_bit(bytes, lit0, 1);
      put_bit(bytes, lit1, 0);
      if (family == FAMILY_ADD && !subtract)
         put_bit(bytes, 86, b->sext);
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
   if (c->sext)
      return false;
   if (c->uniform) {
      put_field(bytes, c_bits, 8, (c->value << 1) | (c->high ? 1u : 0u));
      put_bit(bytes, C_WIDE, !c->half);
      put_bit(bytes, C_LITERAL, 1);
      put_bit(bytes, C_RELEASE, 0);
      put_bit(bytes, 105, 0);
      return true;
   }
   put_field(bytes, c_bits, 8, (c->value << 1) | (c->high ? 1u : 0u));
   put_bit(bytes, C_WIDE, !c->half);
   put_bit(bytes, C_LITERAL, 0);
   put_bit(bytes, C_RELEASE, c->release);
   put_bit(bytes, 105, 0);
   return true;
}


/* (A << ashift) + B, or B - (A << ashift). */
static bool
pack_add(uint8_t *bytes, bool subtract, unsigned dst, bool dst_cache,
         const struct apple10_operand *a, const struct apple10_operand *b,
         unsigned ashift, bool sat, bool sat_signed)
{
   static const uint8_t ashift_code[5] = {1, 2, 3, 4, 0};
   const bool a_alt = a->literal || a->uniform;
   const bool b_alt = b->literal || b->uniform;
   if (ashift > 4 || (a_alt && b_alt))
      return false;
   if (sat && (a->half || b->half || a->sext || b->sext || a_alt || b_alt ||
               ashift))
      return false;
   from_template(bytes, subtract ? agx_apple10_isub_init : agx_apple10_iadd_init,
                 AGX_APPLE10_IADD_LENGTH, b_bits + 1);
   put_bit(bytes, 21, 0);
   put_bit(bytes, 34, 0);
   put_bit(bytes, 69, 0);
   put_field(bytes, ashift_bits, 3, ashift_code[ashift]);
   if (!set_dst(bytes, dst) || !set_a(bytes, FAMILY_ADD, a) ||
       !set_b(bytes, FAMILY_ADD, subtract, b))
      return false;
   if (!subtract && apple10_rcache_enabled()) {
      A10_PUT(bytes, iadd, dst_cache, dst_cache);
      A10_PUT(bytes, iadd, a_cache, !a_alt && !a->release && a->cache);
      A10_PUT(bytes, iadd, b_cache, !b_alt && !b->release && b->cache);
   }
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
   const bool a_alt = a->literal || a->uniform;
   const bool b_alt = b->literal || b->uniform;
   unsigned uni_cnt = (a->uniform ? 1u : 0u) + (b->uniform ? 1u : 0u) +
                      (c->uniform ? 1u : 0u);
   if ((a_alt && b_alt) || uni_cnt > 1u)
      return false;
   from_template(bytes, agx_apple10_imad_init, AGX_APPLE10_IMAD_LENGTH, b_bits + 1);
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
   if (value->literal || value->half || amount->half ||
       (value->uniform && (amount->literal || amount->uniform)))
      return false;
   if (op == 0xa3) {
      from_template(bytes, agx_apple10_ishr_init, AGX_APPLE10_ISHR_LENGTH, b_bits + 1);
      *length = AGX_APPLE10_ISHR_LENGTH;
   } else {
      from_template(bytes, op == 0xa1 ? agx_apple10_ushr_init : agx_apple10_ishl_init,
                    AGX_APPLE10_ISHL_LENGTH, b_bits + 1);
      *length = AGX_APPLE10_ISHL_LENGTH;
   }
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
   if (I->nr_srcs != 3 || I->immediate || dst > AGX_APPLE10_MAX_GPR)
      return false;
   const struct a9_src s_hi = a9_src_at(I, 0);
   const struct a9_src s_lo = a9_src_at(I, 1);
   const struct a9_src s_sh = a9_src_at(I, 2);
   if (!a9_src_is_gpr(s_hi) || !a9_src_is_gpr(s_lo) ||
       s_hi.value > AGX_APPLE10_MAX_GPR || s_lo.value > AGX_APPLE10_MAX_GPR)
      return false;

   memcpy(bytes, agx_apple10_extr_init, AGX_APPLE10_EXTR_LENGTH);
   put_field(bytes, agx_apple10_extr_dst, 7, dst);
   put_field(bytes, agx_apple10_extr_hi, 7, s_hi.value);
   put_bit(bytes, agx_apple10_extr_hi_rel[0], fixed_src_release(I, 0));
   put_field(bytes, agx_apple10_extr_lo, 7, s_lo.value);
   put_bit(bytes, agx_apple10_extr_lo_rel[0], fixed_src_release(I, 1));
   if (s_sh.kind == A9_LOC_IMM) {
      if (s_sh.value > 31)
         return false;
      put_field(bytes, agx_apple10_extr_a, 8, s_sh.value);
      put_field(bytes, agx_apple10_extr_a_lit, 2, 3);
      put_bit(bytes, agx_apple10_extr_a_rel[0], 0);
   } else if (a9_src_is_gpr(s_sh)) {
      if (s_sh.value > AGX_APPLE10_MAX_GPR)
         return false;
      put_field(bytes, agx_apple10_extr_a, 8, s_sh.value << 1);
      put_field(bytes, agx_apple10_extr_a_lit, 2, 0);
      put_bit(bytes, agx_apple10_extr_a_rel[0], fixed_src_release(I, 2));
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
   const uint8_t *init;
   switch (d.op) {
   case 0xa0: init = agx_apple10_fround_init; break;
   case 0xa1: init = agx_apple10_frcp_init; break;
   case 0xa2: init = agx_apple10_fsqrt_factor_init; break;
   case 0xa3: init = agx_apple10_frsq_init; break;
   case 0xa4: init = agx_apple10_flog2_init; break;
   case 0xa5: init = agx_apple10_fexp2_init; break;
   case 0xa6: init = agx_apple10_fsin_factor_init; break;
   default: return false;
   }
   memcpy(bytes, init, AGX_APPLE10_FROUND_LENGTH);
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
   if (d.op == 0xa0)
      put_field(bytes, agx_apple10_fround_round, 2, round);
   if (d.op == 0xa1 && apple10_rcache_enabled()) {
      A10_PUT(bytes, frcp, dst_cache, I->dst.cache);
      A10_PUT(bytes, frcp, src_cache, !src->release && src->cache);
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
      memcpy(bytes, agx_apple10_bit_reverse_init, AGX_APPLE10_BIT_REVERSE_LENGTH);
      put_field(bytes, special_src_a, 7, src->value);
      put_bit(bytes, 67, 1);
      put_bit(bytes, 25, 1);
      put_bit(bytes, 34, src->release);
      break;
   }
   case AGX_APPLE9_VIR_UFIND_MSB: {
      memcpy(bytes, agx_apple10_ufind_msb_init, AGX_APPLE10_UFIND_MSB_LENGTH);
      put_field(bytes, special_src_a, 7, src->value);
      put_bit(bytes, 67, 1);
      put_bit(bytes, 25, 1);
      put_bit(bytes, 69, src->release);
      break;
   }
   case AGX_APPLE9_VIR_BIT_COUNT: {
      memcpy(bytes, agx_apple10_bit_count_init, AGX_APPLE10_BIT_COUNT_LENGTH);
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
   static const uint8_t *const a_desc = agx_apple10_logic_a;
   static const uint8_t *const b_desc = agx_apple10_logic_b;
   unsigned table;
   switch (op) {
   case AGX_APPLE9_VIR_IAND:  table = 0x8; break;
   case AGX_APPLE9_VIR_IANDN: table = 0x4; break;
   case AGX_APPLE9_VIR_IOR:   table = 0xe; break;
   case AGX_APPLE9_VIR_IXOR:  table = 0x6; break;
   default: return false;
   }
   if (a->literal || a->sext || b->sext || dst > AGX_APPLE10_MAX_GPR ||
       (a->uniform && (b->literal || b->uniform)))
      return false;
   memcpy(bytes, agx_apple10_logic_init, AGX_APPLE10_LOGIC_LENGTH);
   put_field(bytes, dst_bits, 7, dst);
   put_field(bytes, a_desc, 8, (a->value << 1) | (a->high ? 1u : 0u));
   put_bit(bytes, 31, !a->half);
   put_bit(bytes, 64, a->uniform);
   put_bit(bytes, 66, a->uniform ? 0 : a->release);
   if (b->literal) {
      put_field(bytes, b_desc, 8, b->value);
      put_bit(bytes, 48, 1);
      put_bit(bytes, 49, 1);
      put_bit(bytes, 79, 1);
   } else if (b->uniform) {
      put_field(bytes, b_desc, 8, (b->value << 1) | (b->high ? 1u : 0u));
      put_bit(bytes, 48, 1);
      put_bit(bytes, 49, 0);
      put_bit(bytes, 79, !b->half);
      put_bit(bytes, 50, 0);
   } else {
      put_field(bytes, b_desc, 8, (b->value << 1) | (b->high ? 1u : 0u));
      put_bit(bytes, 79, !b->half);
      put_bit(bytes, 50, b->release);
   }
   put_field(bytes, agx_apple10_logic_tt, 4, table);
   put_bit(bytes, 3, wait_slot7);
   return true;
}

/* Native integer -> float / half conversions (af 02, 10 bytes):
 * U2F32, I2F32, U2F16, I2F16, U16_2F16, I16_2F16 (plus 16-bit half src). */
static bool
pack_int_to_float(const struct agx_apple9_vir_instr *I, unsigned dst,
                  const struct apple10_operand *src, uint8_t *bytes)
{
   static const uint8_t *const src_desc = agx_apple10_i2f_src;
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
   memcpy(bytes, agx_apple10_i2f_init, AGX_APPLE10_I2F_LENGTH);
   put_field(bytes, dst_bits, 7, dst);
   put_bit(bytes, 24, 0);
   put_bit(bytes, 25, dst_f32);
   put_field(bytes, src_desc, 8, (src->value << 1) | (src->high ? 1u : 0u));
   put_bit(bytes, 67, src_32);
   put_bit(bytes, 68, 0);
   put_bit(bytes, 70, is_signed);
   put_bit(bytes, 69, src->release);
   if (apple10_rcache_enabled()) {
      A10_PUT(bytes, i2f, dst_cache, I->dst.cache);
      A10_PUT(bytes, i2f, src_cache, !src->release && src->cache);
   }
   return true;
}

/* Native float / half -> integer conversions (ae 02, 10 bytes):
 * F2I32, F2U32, F2I16, F2U16, F2I8, F2U8 (both f32 and f16 sources). */
static bool
pack_float_to_int(const struct agx_apple9_vir_instr *I, bool negate,
                  unsigned dst, const struct apple10_operand *src,
                  uint8_t *bytes)
{
   static const uint8_t *const src_desc = agx_apple10_f2i_src;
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
   memcpy(bytes, agx_apple10_f2i_init, AGX_APPLE10_F2I_LENGTH);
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
   static const uint8_t count_code[4] = {2, 0, 1, 3};
   if (source > 7 || count > 255 || (count >= 4 && op != CF_POP && !brk) ||
       (brk && op != CF_PUSH))
      return false;
   const bool ext = count >> 2;
   const uint8_t *init;
   switch (op) {
   case CF_PUSH:
      init = ext ? agx_apple10_cf_push_ext_init : agx_apple10_cf_push_init;
      break;
   case CF_POP:
      init = ext ? agx_apple10_cf_pop_ext_init : agx_apple10_cf_pop_init;
      break;
   case CF_ELSE:
      init = ext ? agx_apple10_cf_else_ext_init : agx_apple10_cf_else_init;
      break;
   case CF_LOOP_UPDATE:
      init = ext ? agx_apple10_cf_loop_update_ext_init
                 : agx_apple10_cf_loop_update_init;
      break;
   default:
      return false;
   }
   *length = ext ? AGX_APPLE10_CF_PUSH_EXT_LENGTH : AGX_APPLE10_CF_PUSH_LENGTH;
   memset(bytes, 0, AGX_APPLE10_CF_PUSH_EXT_LENGTH);
   memcpy(bytes, init, *length);
   A10_PUT(bytes, cf_push_ext, source, source);
   A10_PUT(bytes, cf_push_ext, invert, invert);
   A10_PUT(bytes, cf_push_ext, count, count_code[count & 3]);
   if (brk)
      A10_PUT(bytes, cf_push, brk, 1);
   if (ext)
      A10_PUT(bytes, cf_push_ext, count_hi, count >> 2);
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

/* Unified Apple10 memory load/store (8/10/14 bytes = 4B HEAD + 4/6/10B PART)
 * for device, threadgroup (shared, PART bit 1), and thread (private, PART
 * bit 17) across 8/16/32-bit x 1/2/3/4 components.
 *
 * Zero-offset accesses use the compact 8B (bit 63 = 0) and 10B (bit 63 = 1,
 * bit 64 = 0) forms. AGX_APPLE10_COMPACT_MEM=off forces 14B, =store limits
 * compact forms to stores. */
static unsigned
apple10_compact_mem_mode(void)
{
   const char *env = getenv("AGX_APPLE10_COMPACT_MEM");
   if (!env || !env[0])
      return 2;
   if (!strcmp(env, "0") || !strcmp(env, "off") || !strcmp(env, "false"))
      return 0;
   if (!strcmp(env, "store") || !strcmp(env, "stores"))
      return 1;
   return 2;
}

static bool
pack_memory_unified(const struct agx_apple9_vir_instr *I, uint8_t *bytes,
                    unsigned *length_out)
{
   static const uint8_t comp_code[5] = {0, 0, 5, 6, 7};
   static const uint8_t scale_code[5] = {1, 4, 2, 3, 0};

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
          I->producer_scoreboard_slot > AGX_APPLE10_SCOREBOARD_SLOT_7)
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

   if (util_bitcount(I->wait_mask) > 1 || (I->wait_mask & ~BITFIELD_MASK(7)))
      return false;
   const unsigned wait_code = I->wait_mask ? (unsigned)ffs(I->wait_mask) : 0u;

   const unsigned compact_mode = apple10_compact_mem_mode();
   const bool allow_compact =
      offset == 0 && (load ? (compact_mode >= 2) : (compact_mode >= 1));
   const bool use_8b = allow_compact && bits != 8 && scale_code[shift] < 4u;
   const bool use_10b = allow_compact && !use_8b;
   const unsigned length =
      use_8b ? AGX_APPLE10_MEM_LOAD8_LENGTH
             : use_10b ? AGX_APPLE10_MEM_LOAD10_LENGTH
                       : AGX_APPLE10_MEM_LOAD_LENGTH;

   if (use_8b) {
      memcpy(bytes, load ? agx_apple10_mem_load8_init : agx_apple10_mem_store8_init,
             AGX_APPLE10_MEM_LOAD8_LENGTH);
   } else if (use_10b) {
      memcpy(bytes, load ? agx_apple10_mem_load10_init : agx_apple10_mem_store10_init,
             AGX_APPLE10_MEM_LOAD10_LENGTH);
   } else {
      memcpy(bytes, load ? agx_apple10_mem_load_init : agx_apple10_mem_store_init,
             AGX_APPLE10_MEM_LOAD_LENGTH);
   }

   /* Common 8-byte header + low PART fields share identical bit positions
    * across mem_{load,store}{8,10,14}. */
   A10_PUT(bytes, mem_load8, reg, reg & 63u);
   A10_PUT(bytes, mem_load8, w32, bits == 32);
   A10_PUT(bytes, mem_load8, base, base);
   A10_PUT(bytes, mem_load8, index, index);
   A10_PUT(bytes, mem_load8, coherent, is_device && I->memory_coherent);
   A10_PUT(bytes, mem_load8, shared, is_shared);
   A10_PUT(bytes, mem_load8, private, is_private);
   A10_PUT(bytes, mem_load8, gpr_base, gpr_base);
   A10_PUT(bytes, mem_load8, reg_hi, reg >> 6);
   A10_PUT(bytes, mem_load8, has_index, has_index);
   A10_PUT(bytes, mem_load8, index_rel, has_index ? release_index : true);
   if (load) {
      A10_PUT(bytes, mem_load8, slot, I->producer_scoreboard_slot - 1u);
   } else {
      bool data_aliased = has_index && index == reg;
      if (indirect && (base == reg || base + 1 == reg))
         data_aliased = true;
      A10_PUT(bytes, mem_store8, data_rel,
              gprs == 1 && components == 1 && a9_src_at(I, 0).kill &&
                 !data_aliased);
   }
   if (use_8b) {
      A10_PUT(bytes, mem_load8, comps, comp_code[components]);
      A10_PUT(bytes, mem_load8, scale, scale_code[shift]);
      A10_PUT(bytes, mem_load8, offset, 0);
      A10_PUT(bytes, mem_load8, wait, wait_code);
   } else if (use_10b) {
      A10_PUT(bytes, mem_load10, byte, bits == 8);
      A10_PUT(bytes, mem_load10, comps, comp_code[components]);
      A10_PUT(bytes, mem_load10, scale, scale_code[shift]);
      A10_PUT(bytes, mem_load10, offset, 0);
      A10_PUT(bytes, mem_load10, wait, wait_code);
   } else {
      A10_PUT(bytes, mem_load, byte, bits == 8);
      A10_PUT(bytes, mem_load, comps, comp_code[components]);
      A10_PUT(bytes, mem_load, scale, scale_code[shift]);
      A10_PUT(bytes, mem_load, offset, (uint32_t)offset & 0xffffu);
      A10_PUT(bytes, mem_load, wait, wait_code);
   }
   *length_out = length;
   return true;
}

/* Spill store / fill (8 bytes, word slots 0..511). */
static bool
pack_spill(const struct agx_apple9_vir_instr *I, uint8_t *bytes)
{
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
      memcpy(bytes, agx_apple10_spill_store_init, AGX_APPLE10_SPILL_STORE_LENGTH);
      A10_PUT(bytes, spill_store, src, a9_src_at(I, 0).value);
      A10_PUT(bytes, spill_store, slot, I->immediate);
      A10_PUT(bytes, spill_store, src_rel, a9_src_at(I, 0).kill);
      A10_PUT(bytes, spill_store, prod, prod - 1u);
      A10_PUT(bytes, spill_store, wait, I->wait_mask);
   } else {
      if (I->nr_srcs || !a9_dst_is_gpr(I->dst) ||
          I->dst.value > AGX_APPLE10_MAX_GPR)
         return false;
      memcpy(bytes, agx_apple10_spill_load_init, AGX_APPLE10_SPILL_LOAD_LENGTH);
      A10_PUT(bytes, spill_load, dst, I->dst.value);
      A10_PUT(bytes, spill_load, slot, I->immediate);
      A10_PUT(bytes, spill_load, prod, prod - 1u);
      A10_PUT(bytes, spill_load, wait, I->wait_mask);
   }
   return true;
}

/* Device / threadgroup atomics (12 bytes). */
static bool
pack_atomic(const struct agx_apple9_vir_instr *I, uint8_t *bytes)
{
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
       util_bitcount(I->wait_mask) > 1 || (I->wait_mask & ~BITFIELD_MASK(7)))
      return false;
   const unsigned wait_code = I->wait_mask ? (unsigned)ffs(I->wait_mask) : 0u;

   bool index_aliased = (index >= data && index < data + components) ||
                        (indirect && (index == base || index == base + 1));
   bool data_aliased = (data == index) ||
                       (indirect && (data == base || data == base + 1));

   memcpy(bytes, agx_apple10_atomic_init, AGX_APPLE10_ATOMIC_LENGTH);
   A10_PUT(bytes, atomic, reg, reg & 63u);
   A10_PUT(bytes, atomic, w32, 1);
   A10_PUT(bytes, atomic, base, base);
   A10_PUT(bytes, atomic, index, index);
   A10_PUT(bytes, atomic, reg_hi, reg >> 6);
   A10_PUT(bytes, atomic, returning, returning);
   A10_PUT(bytes, atomic, shared, shared);
   A10_PUT(bytes, atomic, indirect, indirect);
   A10_PUT(bytes, atomic, has_index, 1);
   A10_PUT(bytes, atomic, index_rel, idx_src.kill && !index_aliased);
   if (returning)
      A10_PUT(bytes, atomic, slot, I->producer_scoreboard_slot - 1u);
   A10_PUT(bytes, atomic, op, I->u.mem.atomic_op & 0xfu);
   A10_PUT(bytes, atomic, scale, 1);
   A10_PUT(bytes, atomic, data, data);
   A10_PUT(bytes, atomic, data_rel,
           a9_src_at(I, 0).kill && components == 1 && !data_aliased);
   A10_PUT(bytes, atomic, wait, wait_code);
   return true;
}

/* Texture sample / fetch (14 or 22 bytes). */
enum tex_lod_mode {
   TEX_IMPLICIT,
   TEX_IMPLICIT_MIN,
   TEX_LOD,
   TEX_GRAD,
   TEX_GRAD_MIN,
   TEX_BIAS,
   TEX_BIAS_MIN,
};

/* Mode index: per-dimension base for implicit LOD, plus a LOD-mode step,
 * plus 1 for depth compare, plus 24 for a constant texel offset. */
static bool
tex_mode_index(const struct agx_apple9_vir_instr *I, unsigned *index)
{
   static const uint8_t implicit_base[5] = {98, 139, 123, 114, 155};
   static const uint8_t fetch_index[5] = {105, 146, 130, 118, 162};
   static const uint8_t ms_fetch_index[3] = {172, 0, 177};
   static const uint8_t step[2][7] = {
      {0, 3, 5, 8, 10, 12, 14},
      {0, 2, 3, 5, 6, 7, 8},
   };
   const unsigned dim = I->u.tex.dimension;
   const bool offset = I->u.tex.has_offset && I->u.tex.offset;
   const bool cube = dim == 1 || dim == 4;
   if (dim > 4 || I->u.tex.texture_uniform_bindless ||
       I->u.tex.sampler_uniform_bindless ||
       (I->u.tex.sparse && (I->u.tex.lod_query || I->u.tex.multisampled)) ||
       (offset && cube) || (I->u.tex.shadow && dim == 3))
      return false;
   if (I->u.tex.multisampled) {
      if ((dim != 0 && dim != 2) || I->u.tex.form != AGX_APPLE9_TEX_FORM_LOD ||
          I->immediate || I->u.tex.shadow || I->u.tex.gather ||
          I->u.tex.min_lod || I->u.tex.lod_query || offset)
         return false;
      *index = ms_fetch_index[dim];
      return true;
   }
   if (I->u.tex.lod_query &&
       (I->u.tex.form != AGX_APPLE9_TEX_FORM_LOD || !I->immediate ||
        I->u.tex.shadow || I->u.tex.gather || I->u.tex.fetch ||
        I->u.tex.min_lod || offset))
      return false;
   if (I->u.tex.fetch) {
      if (I->u.tex.form != AGX_APPLE9_TEX_FORM_LOD || I->u.tex.shadow ||
          I->u.tex.gather || offset)
         return false;
      *index = fetch_index[dim];
      return true;
   }
   enum tex_lod_mode mode;
   if (I->u.tex.gather) {
      if (dim == 3)
         return false;
      mode = TEX_IMPLICIT;
   } else {
      switch (I->u.tex.form) {
      case AGX_APPLE9_TEX_FORM_SAMPLE:
         mode = TEX_IMPLICIT;
         break;
      case AGX_APPLE9_TEX_FORM_LOD:
         mode = I->u.tex.min_lod ? TEX_BIAS_MIN :
                I->immediate ? TEX_BIAS : TEX_LOD;
         break;
      case AGX_APPLE9_TEX_FORM_GRAD:
         mode = I->u.tex.min_lod ? TEX_GRAD_MIN : TEX_GRAD;
         break;
      default:
         return false;
      }
   }
   *index = implicit_base[dim] + step[dim == 3][mode] +
            (I->u.tex.shadow ? 1u : 0u) + (offset ? 24u : 0u);
   return true;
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
   unsigned index;
   const unsigned pubs = g17g_tex_pub_count(I);
   const unsigned mask = I->u.tex.gather ? 0xfu :
      (I->u.tex.result_mask ? I->u.tex.result_mask : 0xfu);
   return tex_mode_index(I, &index) && pubs &&
          (I->u.tex.texture_bindless || !I->u.tex.sampler_bindless) &&
          I->nr_srcs == pubs + (I->u.tex.texture_bindless ? 1u : 0u) +
                        (I->u.tex.sampler_bindless ? 1u : 0u) &&
          mask <= 0xfu &&
          (util_bitcount(mask) == 1 || mask == BITFIELD_MASK(util_last_bit(mask)));
}

static void
put_tex_result(uint8_t *bytes, unsigned mask)
{
   if (util_bitcount(mask) == 1) {
      put_bit(bytes, agx_apple10_tex22_multi[0], 0);
      put_field(bytes, agx_apple10_tex22_comp, 2, ffs(mask) - 1u);
   } else {
      put_bit(bytes, agx_apple10_tex22_multi[0], 1);
      put_field(bytes, agx_apple10_tex22_comp, 2, util_bitcount(mask) - 1u);
   }
}

/* Texel fetch at LOD 0 with a bindless texture handle. */
static bool
pack_tex_read(const struct agx_apple9_vir_instr *I,
              struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t read_index[4] = {2, 0, 38, 30};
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
       slot < AGX_APPLE9_SCOREBOARD_SLOT_1 || slot > AGX_APPLE10_SCOREBOARD_SLOT_7)
      return false;
   uint8_t bytes[AGX_APPLE10_TEX14_LENGTH];
   memcpy(bytes, agx_apple10_tex14_init, sizeof(bytes));
   put_field(bytes, agx_apple10_tex14_mode, 8, read_index[I->u.tex.dimension]);
   put_field(bytes, agx_apple10_tex14_wait, 4, 1);
   put_bit(bytes, agx_apple10_tex14_fetch[0], 1);
   put_bit(bytes, agx_apple10_tex14_last[0], 1);
   put_field(bytes, agx_apple10_tex14_pub_id, 4, 1);
   put_bit(bytes, agx_apple10_tex14_smp_direct[0], 1);
   put_field(bytes, agx_apple10_tex14_dst, 7, dst);
   put_field(bytes, agx_apple10_tex14_pub, 7, pub);
   put_bit(bytes, agx_apple10_tex14_tex_bindless[0], 1);
   put_field(bytes, agx_apple10_tex14_tex, 8, 2u * index);
   put_field(bytes, agx_apple10_tex14_slot, 3, slot - 1u);
   put_tex_result(bytes, mask);
   emit(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_sample(const struct agx_apple9_vir_instr *I,
            struct agx_apple9_packed_instruction *packed)
{
   unsigned index;
   if (!sample_ok(I) || I->wait_mask || !a9_dst_is_gpr(I->dst) ||
       !tex_mode_index(I, &index))
      return false;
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
       slot < AGX_APPLE9_SCOREBOARD_SLOT_1 || slot > AGX_APPLE10_SCOREBOARD_SLOT_7)
      return false;

   const bool offset = I->u.tex.has_offset && I->u.tex.offset;
   const bool filtered = (!I->u.tex.shadow && !I->u.tex.gather &&
                          !I->u.tex.fetch && !I->u.tex.multisampled) ||
                         (I->u.tex.sparse && !offset);
   const unsigned length = (filtered || offset || I->u.tex.sparse)
                           ? AGX_APPLE10_TEX22_LENGTH
                                                : AGX_APPLE10_TEX14_LENGTH;
   uint8_t bytes[AGX_APPLE10_TEX22_LENGTH];
   memcpy(bytes, length == AGX_APPLE10_TEX22_LENGTH ? agx_apple10_tex22_init
                                                    : agx_apple10_tex14_init,
          length);
   put_field(bytes, agx_apple10_tex22_mode, 8, index);
   put_field(bytes, agx_apple10_tex22_wait, 4, 2);
   put_bit(bytes, agx_apple10_tex22_last[0], 1);
   put_field(bytes, agx_apple10_tex22_pub_id, 4, 1);
   put_bit(bytes, agx_apple10_tex22_fetch[0],
           I->u.tex.fetch || I->u.tex.multisampled);
   put_bit(bytes, agx_apple10_tex22_gather[0], I->u.tex.gather);
   put_bit(bytes, agx_apple10_tex22_lod_query[0], I->u.tex.lod_query);
   put_field(bytes, agx_apple10_tex22_dst, 7, dst);
   put_field(bytes, agx_apple10_tex22_pub, 7, pub);
   put_bit(bytes, agx_apple10_tex22_tex_bindless[0], I->u.tex.texture_bindless);
   put_bit(bytes, agx_apple10_tex22_tex_direct[0], !I->u.tex.texture_bindless);
   put_field(bytes, agx_apple10_tex22_tex, 8, texture);
   put_bit(bytes, agx_apple10_tex22_smp_bindless[0], I->u.tex.sampler_bindless);
   put_bit(bytes, agx_apple10_tex22_smp_direct[0], !I->u.tex.sampler_bindless);
   put_field(bytes, agx_apple10_tex22_smp, 8, sampler);
   put_field(bytes, agx_apple10_tex22_slot, 3, slot - 1u);
   if (I->u.tex.gather) {
      put_bit(bytes, agx_apple10_tex22_multi[0], 0);
      put_field(bytes, agx_apple10_tex22_comp, 2, I->u.tex.gather_component);
   } else {
      put_tex_result(bytes, mask);
   }
   if (length == AGX_APPLE10_TEX22_LENGTH) {
      put_bit(bytes, agx_apple10_tex22_filtered[0], filtered);
      put_bit(bytes, agx_apple10_tex22_sparse[0], I->u.tex.sparse);
      put_bit(bytes, agx_apple10_tex22_offset_en[0], offset);
      if (offset)
         put_field(bytes, agx_apple10_tex22_offset, 12, I->u.tex.offset);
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
   if (is_float) {
      memcpy(bytes, agx_apple10_select_f_init, AGX_APPLE10_SELECT_F_LENGTH);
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
   memcpy(bytes, agx_apple10_select_i_init, AGX_APPLE10_SELECT_I_LENGTH);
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

/* Native 18-byte storage image store (1D/2D/1DA/2DA/3D/Cube/CubeArray,
 * 16-bit & 32-bit, float & integer, imm & dynamic LOD).
 * Note: 2D uses bit 27 = 0, bit 91 = 1; 2DA uses bit 27 = 1, bit 91 = 0. */
static bool
pack_image_store(const struct agx_apple9_vir_instr *I,
                 struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t *const index_bits = agx_apple10_image_store_index;
   static const uint8_t *const mode_bits = agx_apple10_image_store_mode;
   static const uint8_t *const base_bits = agx_apple10_image_store_pub;
   static const uint8_t *const lod_bits = agx_apple10_image_store_lod;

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

   uint8_t bytes[AGX_APPLE10_IMAGE_STORE_LENGTH];
   memcpy(bytes, agx_apple10_image_store_init, sizeof(bytes));
   put_field(bytes, index_bits, 9, 2u * index);
   put_bit(bytes, 92, 1);
   put_bit(bytes, 85, 0);
   put_bit(bytes, 25, 0);
   put_bit(bytes, 26, bits == 32);
   put_bit(bytes, 4, !I->immediate); /* 1 = float/half, 0 = int/uint */
   put_field(bytes, mode_bits, 3, 4);
   put_field(bytes, base_bits, 3, base >> 1);

   /* The verified image-write form is common to all dimensions. */
   put_bit(bytes, 27, 1);
   put_bit(bytes, 44, 0);
   put_bit(bytes, 70, 0);
   put_bit(bytes, 71, 0);
   put_bit(bytes, 91, 1);
   put_bit(bytes, 128, 1);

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
   static const uint8_t *const iter_coef_bits = agx_apple10_iter_coef;
   static const uint8_t *const iter_pos_bits = agx_apple10_iter_pos;
   static const uint8_t *const flat_coef_bits = agx_apple10_iter_flat_coef;
   static const uint8_t *const ipos_src_bits = agx_apple10_interpolation_position_src;

   if (!a9_dst_is_gpr(I->dst))
      return false;
   const unsigned dst = I->dst.value;
   if (dst > AGX_APPLE10_MAX_GPR)
      return false;

   uint8_t bytes[10];
   if (I->op == AGX_APPLE9_VIR_ITER) {
      const bool at = I->nr_srcs == 1;
      if (I->wait_mask || I->nr_srcs > 1 || I->immediate > 127)
         return false;
      if (at && (!a9_src_is_gpr(a9_src_at(I, 0)) ||
                 a9_src_at(I, 0).value > AGX_APPLE10_MAX_GPR))
         return false;
      memcpy(bytes, agx_apple10_iter_init, AGX_APPLE10_ITER_LENGTH);
      put_field(bytes, dst_bits, 7, dst);
      if (apple10_rcache_enabled())
         A10_PUT(bytes, iter, dst_cache, I->dst.cache);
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
      static const uint8_t *const slot_bits = agx_apple10_iter_flat_slot;
      const unsigned slot = I->producer_scoreboard_slot;
      if (I->wait_mask || I->nr_srcs || I->dst.comps != 3 ||
          dst + 2 > AGX_APPLE10_MAX_GPR || I->immediate > 127 ||
          slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
          slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      memcpy(bytes, agx_apple10_iter_flat_init, AGX_APPLE10_ITER_FLAT_LENGTH);
      put_field(bytes, dst_bits, 7, dst);
      put_field(bytes, flat_coef_bits, 7, I->immediate);
      put_field(bytes, slot_bits, 3, slot - 1u);
      emit(packed, bytes, 8);
      return true;
   }
   /* AGX_APPLE9_VIR_INTERPOLATION_POSITION */
   if (I->nr_srcs != 1 || I->immediate > 1 ||
       !a9_src_is_gpr(a9_src_at(I, 0)) ||
       a9_src_at(I, 0).value > AGX_APPLE10_MAX_GPR)
      return false;
   memcpy(bytes, agx_apple10_interpolation_position_init,
          AGX_APPLE10_INTERPOLATION_POSITION_LENGTH);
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
   static const uint8_t *const src_bits[4] = {
      agx_apple10_pack_rgb10a2_s0, agx_apple10_pack_rgb10a2_s1,
      agx_apple10_pack_rgb10a2_s2, agx_apple10_pack_rgb10a2_s3,
   };
   static const uint8_t *const rel_bits[4] = {
      agx_apple10_pack_rgb10a2_s0_rel, agx_apple10_pack_rgb10a2_s1_rel,
      agx_apple10_pack_rgb10a2_s2_rel, agx_apple10_pack_rgb10a2_s3_rel,
   };

   const bool rgba = I->immediate == AGX_APPLE9_PACK_R10G10B10A2_UNORM;
   const unsigned n = rgba ? 4u : 3u;
   if (I->immediate > AGX_APPLE9_PACK_R10G10B10A2_UNORM || I->nr_srcs != n ||
       !a9_dst_is_gpr(I->dst) || I->dst.value > AGX_APPLE10_MAX_GPR)
      return false;
   uint8_t bytes[16];
   memcpy(bytes, rgba ? agx_apple10_pack_rgb10a2_init : agx_apple10_pack_rg11b10f_init,
          sizeof(bytes));
   put_field(bytes, dst_bits, 7, I->dst.value);
   for (unsigned s = 0; s < n; ++s) {
      const struct a9_src src = a9_src_at(I, s);
      if (!a9_src_is_gpr(src) || src.half || src.value > AGX_APPLE10_MAX_GPR)
         return false;
      put_field(bytes, src_bits[s], 7, src.value);
      put_bit(bytes, rel_bits[s][0], fixed_src_release(I, s));
   }
   if (!put_alu_wait_mask(bytes, I->wait_mask, true))
      return false;
   emit(packed, bytes, sizeof(bytes));
   return true;
}

static unsigned
put_sync(uint8_t *bytes, const uint8_t *init, unsigned b3, unsigned op,
         unsigned arg, unsigned wait)
{
   memcpy(bytes, init, AGX_APPLE10_SYNC06_LENGTH);
   A10_PUT(bytes, sync06, b3, b3);
   A10_PUT(bytes, sync06, op, op);
   A10_PUT(bytes, sync06, arg, arg);
   A10_PUT(bytes, sync06, wait, wait);
   return AGX_APPLE10_SYNC06_LENGTH;
}

/* Tile ordering tokens & block-store completion wait (6 bytes). */
static bool
tile_order_bytes(const struct agx_apple9_vir_instr *I, uint8_t *bytes)
{
   const uint32_t imm = I->immediate;
   if (I->nr_srcs)
      return false;
   if (I->op == AGX_APPLE9_VIR_TILE_ACCESS) {
      if (imm == 0x600 || imm == 0x700)
         return put_sync(bytes, agx_apple10_sync05_init, 0, 0, 0x30, 0);
      if ((imm & ~0xfcu) == 0x800)
         return put_sync(bytes, agx_apple10_sync05_init, 0, 0xe, 0x47, 0);
      if (imm == 1)
         return put_sync(bytes, agx_apple10_sync05_init, 1, 0, 0, 0);
   } else if (I->op == AGX_APPLE9_VIR_TILE_FENCE) {
      if (I->u.fence.block_store && imm == 0x300)
         return put_sync(bytes, agx_apple10_sync26_init, 1, 0, 0, 0);
      if ((imm & ~0xfcu) == 0x200)
         return put_sync(bytes, agx_apple10_sync04_init, 0, 0xe, 0x17, 0);
      if (imm == 1)
         return put_sync(bytes, agx_apple10_sync04_init, 1, 0, 0, 0);
   }
   return false;
}

/* Tile load / store (14 bytes). */
static bool
pack_tile(const struct agx_apple9_vir_instr *I,
          struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t *const tile_off_bits = agx_apple10_tile_store_off;
   static const uint8_t *const tile_smask_store_bits = agx_apple10_tile_store_smask;
   static const uint8_t *const tile_smask_load_bits = agx_apple10_tile_load_smask;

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
   memcpy(bytes, store ? agx_apple10_tile_store_init : agx_apple10_tile_load_init,
          AGX_APPLE10_TILE_STORE_LENGTH);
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
   uint8_t bytes[AGX_APPLE10_ZS_EMIT_LENGTH];
   memcpy(bytes, agx_apple10_zs_emit_init, sizeof(bytes));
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
   const bool array = I->u.tex.dimension == 2;
   const bool ms = I->u.tex.multisampled;
   if ((I->u.tex.dimension != 0 && !array) ||
       I->nr_srcs != (array || ms ? 4u : 3u) ||
       !a9_src_is_pub(a9_src_at(I, 0)) || a9_src_at(I, 0).value != 0 ||
       !a9_src_is_pub(a9_src_at(I, 1)) || a9_src_at(I, 1).value != 1 ||
       !a9_src_is_pub(a9_src_at(I, 2)) || a9_src_at(I, 2).value != 2 ||
       I->u.tex.texture_index >= 16 || (I->immediate & ~0x17u))
      return false;
   uint8_t bytes[AGX_APPLE10_BLOCK_IMAGE_STORE_LENGTH];
   memcpy(bytes, agx_apple10_block_image_store_init, sizeof(bytes));
   A10_PUT(bytes, block_image_store, imm, I->immediate & 7u);
   A10_PUT(bytes, block_image_store, kind,
           ms ? (array ? 0x85 : 0x95) : (array ? 0x45 : 0x55));
   A10_PUT(bytes, block_image_store, ms, ms);
   A10_PUT(bytes, block_image_store, b59, !!(I->immediate & 0x10u));
   A10_PUT(bytes, block_image_store, tex, I->u.tex.texture_index);
   A10_PUT(bytes, block_image_store, tag, 6);
   A10_PUT(bytes, block_image_store, b20, 1);
   if (!put_alu_wait_mask(bytes, I->wait_mask, true))
      return false;
   emit(packed, bytes, sizeof(bytes));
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
   uint8_t bytes[AGX_APPLE10_VARY_STORE_LENGTH];
   memcpy(bytes, agx_apple10_vary_store_init, sizeof(bytes));
   A10_PUT(bytes, vary_store, slot, slot);
   A10_PUT(bytes, vary_store, pub, pub);
   if (!put_alu_wait_mask(bytes, I->wait_mask, false))
      return false;
   emit(packed, bytes, sizeof(bytes));
   return true;
}

/* Derivative (10 bytes). */
static bool
pack_derivative(const struct agx_apple9_vir_instr *I,
                struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t *const src_bits = agx_apple10_derivative_src;
   uint8_t bytes[AGX_APPLE10_DERIVATIVE_LENGTH];
   memcpy(bytes, agx_apple10_derivative_init, sizeof(bytes));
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
   static const uint8_t *const src_bits = agx_apple10_unpack_norm_src + 1;
   static const uint8_t *const kind_bits = agx_apple10_unpack_norm_kind;
   uint8_t bytes[AGX_APPLE10_UNPACK_NORM_LENGTH];
   memcpy(bytes, agx_apple10_unpack_norm_init, sizeof(bytes));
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
   static const uint8_t *const x_bits = agx_apple10_norm_pack_x + 1;
   static const uint8_t *const y_bits = agx_apple10_norm_pack_y + 1;
   uint8_t bytes[AGX_APPLE10_NORM_PACK_LENGTH];
   memcpy(bytes, agx_apple10_norm_pack_init, sizeof(bytes));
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
   static const uint8_t *const src_bits[3] = {
      agx_apple10_cube_s0, agx_apple10_cube_s1, agx_apple10_cube_s2,
   };
   static const uint8_t *const release_bits[3] = {
      agx_apple10_cube_s0_rel, agx_apple10_cube_s1_rel, agx_apple10_cube_s2_rel,
   };
   if (mode > 2 || dst + (mode == 0 ? 1u : 0u) > AGX_APPLE10_MAX_GPR)
      return false;
   memcpy(bytes, agx_apple10_cube_init, AGX_APPLE10_CUBE_LENGTH);
   put_field(bytes, dst_bits, 7, dst);
   for (unsigned i = 0; i < 3; ++i) {
      if (ops[i].literal || ops[i].half)
         return false;
      put_field(bytes, src_bits[i], 7, ops[i].value);
      put_bit(bytes, agx_apple10_cube_s0_w[0] + i, 1);
      put_bit(bytes, release_bits[i][0], ops[i].release);
   }
   put_bit(bytes, 45, mode != 0);
   put_bit(bytes, 73, mode == 2);
   put_bit(bytes, 79, mode != 2);
   put_bit(bytes, 83, mode != 2);
   put_bit(bytes, 84, mode != 2);
   return true;
}

/* Generalized subgroup operations (M5_G17G_METAL26_ISA_FACTS.md §5). */
static const uint8_t *const sg_src_a = agx_apple10_shuffle_idx_src + 1;
static const uint8_t *const sg_src_b = agx_apple10_reduce_and_src + 1;
static const uint8_t *const sg_lane_imm_bits = agx_apple10_shuffle_idx_lane;
static const uint8_t *const sg_lane_reg_bits = agx_apple10_shuffle_idx_lane + 1;

/* SIMD & Quad shuffles (a0..a3, a8..ab, 10 bytes, imm & reg, 16b & 32b). */
static bool
pack_subgroup_shuffle(const struct agx_apple9_vir_instr *I, unsigned dst,
                      uint8_t *bytes)
{
   static const uint8_t *const mode_init[6] = {
      [AGX_APPLE9_SUBGROUP_SHUFFLE_IDX]  = agx_apple10_shuffle_idx_init,
      [AGX_APPLE9_SUBGROUP_SHUFFLE_XOR]  = agx_apple10_shuffle_xor_init,
      [AGX_APPLE9_SUBGROUP_SHUFFLE_UP]   = agx_apple10_shuffle_up_init,
      [AGX_APPLE9_SUBGROUP_SHUFFLE_DOWN] = agx_apple10_shuffle_down_init,
      [AGX_APPLE9_QUAD_SHUFFLE_IDX]      = agx_apple10_quad_shuffle_idx_init,
      [AGX_APPLE9_QUAD_SHUFFLE_XOR]      = agx_apple10_quad_shuffle_xor_init,
   };
   if (I->nr_srcs != 2 || I->immediate > AGX_APPLE9_QUAD_SHUFFLE_XOR ||
       dst > AGX_APPLE10_MAX_GPR)
      return false;
   const struct a9_src s0 = a9_src_at(I, 0);
   const struct a9_src s1 = a9_src_at(I, 1);
   if (!a9_src_is_gpr(s0) || s0.value > AGX_APPLE10_MAX_GPR)
      return false;
   const bool wide = !I->half_op && !s0.half;
   memcpy(bytes, mode_init[I->immediate], AGX_APPLE10_SHUFFLE_IDX_LENGTH);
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
   static const uint8_t *const fill_bits = agx_apple10_shuffle_fill_down_fill;
   if (I->nr_srcs != 3 || I->immediate || dst > AGX_APPLE10_MAX_GPR)
      return false;
   const struct a9_src s0 = a9_src_at(I, 0);
   const struct a9_src s_fill = a9_src_at(I, 1);
   const struct a9_src s_delta = a9_src_at(I, 2);
   if (!a9_src_is_gpr(s0) || !a9_src_is_gpr(s_fill) ||
       s0.value > AGX_APPLE10_MAX_GPR || s_fill.value > AGX_APPLE10_MAX_GPR)
      return false;
   memcpy(bytes, agx_apple10_shuffle_fill_down_init, AGX_APPLE10_SHUFFLE_FILL_DOWN_LENGTH);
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

   const uint8_t *init = NULL;
   bool b25 = !is16, b47 = true, b67 = false, b70 = false;
   switch (op) {
   case AGX_APPLE9_SUBGROUP_REDUCE_AND:  init = agx_apple10_reduce_and_init; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_OR:   init = agx_apple10_reduce_or_init; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_XOR:  init = agx_apple10_reduce_xor_init; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_IADD: init = agx_apple10_reduce_iadd_init; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_IMIN: init = agx_apple10_reduce_imin_init; b70 = true; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_IMAX: init = agx_apple10_reduce_imax_init; b70 = true; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_UMIN: init = agx_apple10_reduce_umin_init; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_UMAX: init = agx_apple10_reduce_umax_init; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_FADD: init = agx_apple10_reduce_fadd_init; b25 = false; b67 = true; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_FMUL: init = agx_apple10_reduce_fmul_init; b25 = false; b67 = true; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_FMIN: init = agx_apple10_reduce_fmin_init; b25 = true;  break;
   case AGX_APPLE9_SUBGROUP_REDUCE_FMAX: init = agx_apple10_reduce_fmax_init; b25 = true;  break;
   case AGX_APPLE9_SUBGROUP_REDUCE_HADD: init = agx_apple10_reduce_hadd_init; b25 = true;  b47 = false; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_HMIN: init = agx_apple10_reduce_fmin_init; b25 = false; break;
   case AGX_APPLE9_SUBGROUP_REDUCE_HMAX: init = agx_apple10_reduce_fmax_init; b25 = false; break;
   default: return false;
   }

   memcpy(bytes, init, AGX_APPLE10_REDUCE_AND_LENGTH);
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
   if (dst > AGX_APPLE10_MAX_GPR || cb->literal || cb->half)
      return false;
   memcpy(bytes, agx_apple10_ballot_init, AGX_APPLE10_BALLOT_LENGTH);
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
   static const uint8_t *const add_s0 = agx_apple10_fadd_native_a + 1;
   static const uint8_t *const add_s1 = agx_apple10_fadd_native_b + 1;
   static const uint8_t *const mul_sa = agx_apple10_fmul_native_a + 1;
   static const uint8_t *const mul_sb = agx_apple10_fmul_native_b + 1;
   const bool mul = I->op == AGX_APPLE9_VIR_FMUL;
   if (dst > AGX_APPLE10_MAX_GPR || ops[0].literal || ops[1].literal ||
       ops[0].sext || ops[1].sext || (ops[0].uniform && ops[1].uniform) ||
       (mul && ops[0].uniform))
      return false;
   unsigned neg = (a9_src_at(I, 0).neg ? 1u : 0u) |
                  (a9_src_at(I, 1).neg ? 2u : 0u);
   const unsigned abs_mask = (a9_src_at(I, 0).abs ? 1u : 0u) |
                             (a9_src_at(I, 1).abs ? 2u : 0u);
   if (I->op == AGX_APPLE9_VIR_FSUB)
      neg ^= 2u;
   if (mul) {
      memcpy(bytes, agx_apple10_fmul_native_init, AGX_APPLE10_FMUL_NATIVE_LENGTH);
      *length = AGX_APPLE10_FMUL_NATIVE_LENGTH;
      put_field(bytes, mul_sa, 7, ops[0].value);
      put_bit(bytes, 8, ops[0].high);
      put_bit(bytes, 50, ops[0].half);
      put_bit(bytes, 66, ops[0].release);
      put_field(bytes, mul_sb, 7, ops[1].value);
      put_bit(bytes, 70, ops[1].high);
      put_bit(bytes, 67, !ops[1].half);
      put_bit(bytes, 79, ops[1].half);
      put_bit(bytes, 83, ops[1].uniform);
      put_bit(bytes, 85, ops[1].uniform ? 0 : ops[1].release);
      put_bit(bytes, 21, util_bitcount(neg) & 1u);
      put_bit(bytes, 82, abs_mask & 1u);
      put_bit(bytes, 91, (abs_mask >> 1) & 1u);
      put_bit(bytes, 89, I->saturate);
   } else {
      memcpy(bytes, agx_apple10_fadd_native_init, AGX_APPLE10_FADD_NATIVE_LENGTH);
      *length = AGX_APPLE10_FADD_NATIVE_LENGTH;
      put_field(bytes, add_s0, 7, ops[0].value);
      put_bit(bytes, 82, ops[0].high);
      put_bit(bytes, 84, !ops[0].half);
      put_bit(bytes, 86, ops[0].half);
      put_bit(bytes, 73, ops[0].uniform);
      put_bit(bytes, 75, ops[0].uniform ? 0 : ops[0].release);
      put_field(bytes, add_s1, 7, ops[1].value);
      put_bit(bytes, 8, ops[1].high);
      put_bit(bytes, 50, ops[1].half);
      put_bit(bytes, 51, ops[1].uniform);
      put_bit(bytes, 66, ops[1].uniform ? 0 : ops[1].release);
      put_bit(bytes, 21, neg & 1u);
      put_bit(bytes, 90, (neg >> 1) & 1u);
      put_bit(bytes, 94, abs_mask & 1u);
      put_bit(bytes, 79, (abs_mask >> 1) & 1u);
      put_bit(bytes, 76, I->saturate);
   }
   put_field(bytes, dst_bits, 7, dst);
   if (apple10_rcache_enabled())
      A10_PUT(bytes, fadd_native, dst_cache, I->dst.cache);
   return true;
}

/* Use the 10-byte logic export for all publication moves. */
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
          I->dst.value < 64u && I->immediate < AGX_APPLE9_UNIFORM_COUNT &&
          util_bitcount(I->wait_mask) <= 1 &&
          !(I->wait_mask & ~BITFIELD_MASK(6));
}

/* Uniform -> GPR move (4B short a9_mov4_uniform for dst < 64 & u0..u255 with
 * single wait slot, or Apple10 native 8B mov_uniform supporting r0..r127 and
 * full ALU wait masks). */
static bool
pack_ior_uniform(const struct agx_apple9_vir_instr *I,
                 struct agx_apple9_packed_instruction *packed)
{
   static const uint8_t *const uni_bits = agx_apple10_mov_uniform_uniform;

   if (I->nr_srcs != 0 || !a9_dst_is_gpr(I->dst) || I->dst.comps != 1 ||
       I->dst.value > AGX_APPLE10_MAX_GPR ||
       I->immediate >= AGX_APPLE9_UNIFORM_COUNT)
      return false;

   if (ior_uniform_is_short(I)) {
      const unsigned wait_code = I->wait_mask ? (unsigned)ffs(I->wait_mask) : 0u;
      uint8_t bytes[AGX_APPLE10_A9_MOV4_UNIFORM_LENGTH];
      memcpy(bytes, agx_apple10_a9_mov4_uniform_init, sizeof(bytes));
      A10_PUT(bytes, a9_mov4_uniform, dst, I->dst.value);
      if (apple10_rcache_enabled())
         A10_PUT(bytes, a9_mov4_uniform, dst_cache, I->dst.cache);
      A10_PUT(bytes, a9_mov4_uniform, src, I->immediate);
      A10_PUT(bytes, a9_mov4_uniform, wait, wait_code);
      emit(packed, bytes, sizeof(bytes));
      return true;
   }

   uint8_t bytes[AGX_APPLE10_MOV_UNIFORM_LENGTH];
   memcpy(bytes, agx_apple10_mov_uniform_init, sizeof(bytes));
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
static const uint8_t *const mma16_a_bits = agx_apple10_mma16_a;
static const uint8_t *const mma16_b_bits = agx_apple10_mma16_b;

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

   static_assert(AGX_APPLE10_MMA16_BYTES == AGX_APPLE10_MMA16_LENGTH, "mma16 length");
   memcpy(bytes, agx_apple10_mma16_init, AGX_APPLE10_MMA16_LENGTH);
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
mma16_tuple_release(const struct agx_apple9_vir_instr *I, unsigned first,
                    unsigned words)
{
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
   const bool wait_slot7 = (flags & AGX_APPLE10_RT_FLAG_WAIT_SLOT7) != 0;

   if (count < 1 || count > 4 || (I->wait_mask & ~BITFIELD_MASK(6)) ||
       (I->u.rt.gb & 0x95u) || !(I->u.rt.b4_flags & 0x02u))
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

   /* Width sub-code & bit 94 (wide_wr). */
   uint8_t sub = 0;
   bool wide_wr = false;
   if (is_read) {
      static const uint8_t rd_sub[5] = {0, 0, 8, 12, 6};
      sub = rd_sub[count];
   } else {
      /* Bit 80 (sub[0]) on Apple10 RT.a9 writes is D_release (frees D..D+count-1
       * in the hardware register renamer!). Keep bit 80 = 0 so live source GPRs
       * are preserved across the write! */
      if (count == 1)      { sub = 0; }
      else if (count == 2) { sub = 8; }
      else if (count == 3) { sub = 8; wide_wr = true; }
      else                 { sub = 2; wide_wr = true; }
   }

   const unsigned gb_val = ((I->u.rt.gb >> 1) & 1u) |
                           (((I->u.rt.gb >> 3) & 1u) << 1) |
                           (((I->u.rt.gb >> 5) & 1u) << 2) |
                           (((I->u.rt.gb >> 6) & 1u) << 3);
   const unsigned b4_val = (I->u.rt.b4_flags & 1u) |
                           (((I->u.rt.b4_flags >> 2) & 3u) << 1) |
                           (((I->u.rt.b4_flags >> 5) & 7u) << 3);

   if (is_read) {
      memcpy(out, agx_apple10_rt_read_init, AGX_APPLE10_RT_READ_LENGTH);
      A10_PUT(out, rt_read, slot, (I->producer_scoreboard_slot - 1u) & 0x07u);
      A10_PUT(out, rt_read, b5_flags, (I->u.rt.b5_flags >> 3) & 0x03u);
      A10_PUT(out, rt_read, ext, I->u.rt.ext_le);
      *len_out = AGX_APPLE10_RT_READ_LENGTH;
   } else {
      memcpy(out, agx_apple10_rt_write_init, AGX_APPLE10_RT_WRITE_LENGTH);
      A10_PUT(out, rt_write, b5_flags, I->u.rt.b5_flags & 0x1fu);
      A10_PUT(out, rt_write, wide_wr, wide_wr);
      *len_out = AGX_APPLE10_RT_WRITE_LENGTH;
   }

   /* Common _RT_R1 fields share identical bit positions on rt_read and rt_write. */
   A10_PUT(out, rt_read, dst, D);
   A10_PUT(out, rt_read, src, S);
   A10_PUT(out, rt_read, x, X);
   A10_PUT(out, rt_read, d_hi, d_hi);
   A10_PUT(out, rt_read, gb, gb_val);
   A10_PUT(out, rt_read, s_unif, s_is_unif);
   A10_PUT(out, rt_read, b4_flags, b4_val);
   A10_PUT(out, rt_read, x_en, x_en);
   A10_PUT(out, rt_read, sp, I->u.rt.sp & 0x03u);
   A10_PUT(out, rt_read, off, I->u.rt.off);
   A10_PUT(out, rt_read, sub, sub & 0x0fu);
   A10_PUT(out, rt_read, b10_6, b10_6);
   A10_PUT(out, rt_read, sp3_hdr64, sp3_hdr64);
   A10_PUT(out, rt_read, b12_mode, b12_02 ? 2u : 1u);
   A10_PUT(out, rt_read, b13_hi, !b13_04);
   return put_alu_wait_mask(out, I->wait_mask, wait_slot7);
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
   memcpy(out, agx_apple10_rt_vote_ae_init, AGX_APPLE10_RT_VOTE_AE_LENGTH);
   A10_PUT(out, rt_vote_ae, as_id, (0x68u + (I->immediate & 0xffu)) & 0xffu);
   A10_PUT(out, rt_vote_ae, reg, reg);
   A10_PUT(out, rt_vote_ae, flags, (I->immediate >> 8) & 0xffu);
   return true;
}

static bool
pack_rt_sync(const struct agx_apple9_vir_instr *I, uint8_t out[6])
{
   put_sync(out, agx_apple10_sync06_init, 0, 1, I->immediate & 0xffu, 0);
   return true;
}

static bool
pack_rt_step_read(const struct agx_apple9_vir_instr *I, uint8_t out[16])
{
   if (!a9_dst_is_gpr(I->dst) || I->dst.comps != 1 || I->dst.value > 63 ||
       I->nr_srcs != 1 || !a9_src_is_gpr(a9_src_at(I, 0)) ||
       a9_src_at(I, 0).value > 63 ||
       I->producer_scoreboard_slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
       I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6 ||
       (I->wait_mask & ~BITFIELD_MASK(6)))
      return false;
   memcpy(out, agx_apple10_rt_step_read_init, AGX_APPLE10_RT_STEP_READ_LENGTH);
   A10_PUT(out, rt_step_read, slot, I->producer_scoreboard_slot - 1u);
   A10_PUT(out, rt_step_read, dst, I->dst.value);
   A10_PUT(out, rt_step_read, src, a9_src_at(I, 0).value);
   return put_alu_wait_mask(out, I->wait_mask, false);
}

static bool
pack_rt_vote_af(uint8_t out[8])
{
   memcpy(out, agx_apple10_rt_vote_af_init, AGX_APPLE10_RT_VOTE_AF_LENGTH);
   return true;
}

static bool
pack_rt_pub(const struct agx_apple9_vir_instr *I, uint8_t out[16], unsigned *len_out)
{
   if (I->nr_srcs != 1 || !a9_src_is_gpr(a9_src_at(I, 0)))
      return false;
   const unsigned src = a9_src_at(I, 0).value;
   if (I->immediate == 0x200u) {
      if (src > 127)
         return false;
      memcpy(out, agx_apple10_rt_pub_wide_init, AGX_APPLE10_RT_PUB_WIDE_LENGTH);
      A10_PUT(out, rt_pub_wide, src, src);
      *len_out = AGX_APPLE10_RT_PUB_WIDE_LENGTH;
      return true;
   }
   if (src > 63)
      return false;
   const unsigned pub = I->immediate & 0x0fu;
   const bool live = (I->immediate & 0x100u) != 0;
   memcpy(out, agx_apple10_a9_mov4_init, AGX_APPLE10_A9_MOV4_LENGTH);
   A10_PUT(out, a9_mov4, dst, pub);
   A10_PUT(out, a9_mov4, dst_cache, 1);
   A10_PUT(out, a9_mov4, dst_uniform, 1);
   A10_PUT(out, a9_mov4, src, src);
   A10_PUT(out, a9_mov4, src_cache, live);
   A10_PUT(out, a9_mov4, src_discard, !live);
   *len_out = AGX_APPLE10_A9_MOV4_LENGTH;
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
   if (s0.kind == A9_LOC_IMM || s1.kind == A9_LOC_IMM)
      return false;
   const bool u0 = s0.kind == A9_LOC_UNIFORM;
   const bool u1 = s1.kind == A9_LOC_UNIFORM;
   if ((u0 && u1) || (u0 && (I->op == AGX_APPLE9_VIR_FMUL || s0.value > 127u)) ||
       (u1 && s1.value > 127u))
      return false;
   return s0.abs || s1.abs;
}

uint8_t
agx_apple10_uniform_src_mask(const struct agx_apple9_vir_instr *I)
{
   switch (I->op) {
   case AGX_APPLE9_VIR_IADD:
   case AGX_APPLE9_VIR_ISUB:
      return !I->saturate ? 0x3u : 0u;
   case AGX_APPLE9_VIR_IMAD:
      return !I->immediate ? 0x7u : 0u;
   case AGX_APPLE9_VIR_IMUL_WIDE:
      return I->immediate <= 1u ? 0x2u : 0u;
   case AGX_APPLE9_VIR_ISHL:
   case AGX_APPLE9_VIR_USHR:
   case AGX_APPLE9_VIR_ISHR:
      return (I->nr_srcs == 2u && !I->immediate) ? 0x3u : 0u;
   case AGX_APPLE9_VIR_IAND:
   case AGX_APPLE9_VIR_IANDN:
   case AGX_APPLE9_VIR_IOR:
   case AGX_APPLE9_VIR_IXOR:
      return (!I->immediate && !a9_dst_is_pub(I->dst)) ? 0x3u : 0u;
   case AGX_APPLE9_VIR_FADD:
   case AGX_APPLE9_VIR_FSUB:
      return float2_needs_apple10(I) ? 0x3u : 0u;
   case AGX_APPLE9_VIR_FMUL:
      return float2_needs_apple10(I) ? 0x2u : 0u;
   default:
      return 0u;
   }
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
      {
         uint8_t order[AGX_APPLE10_SYNC06_LENGTH];
         return tile_order_bytes(I, order);
      }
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
      return AGX_APPLE10_DEPENDENCY_MASK;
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
   uint8_t bytes[24];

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
      unsigned len = 0;
      if (!pack_memory_unified(I, bytes, &len))
         goto fail;
      emit(packed, bytes, len);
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
      emit(packed, bytes,
           put_sync(bytes, agx_apple10_sync06_init, 1, 0, 0,
                    BITFIELD_BIT(slot - 1)));
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER) {
      if (I->wait_mask)
         goto fail;
      unsigned n = put_sync(bytes, agx_apple10_sync06_init, 1, 0, 0x69, 0);
      n += put_sync(bytes + n, agx_apple10_sync06_init, 0, 2, 0x51, 0);
      emit(packed, bytes, n);
      return true;
   }
   if (I->op == AGX_APPLE9_VIR_DEVICE_FENCE) {
      if (I->wait_mask)
         goto fail;
      const uint8_t *s06 = agx_apple10_sync06_init;
      unsigned n = 0;
      switch (I->immediate) {
      case AGX_APPLE9_FENCE_TEXTURE:
         n += put_sync(bytes + n, s06, 0, 8, 0x26, 1);
         n += put_sync(bytes + n, s06, 0, 8, 0x1e, 0);
         n += put_sync(bytes + n, s06, 1, 0, 0x2b, 0);
         break;
      case AGX_APPLE9_FENCE_IMAGE_WRITE:
      case AGX_APPLE9_FENCE_IMAGE_WRITE_FS:
      case AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP:
      case AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP_MEM:
         n += put_sync(bytes + n, s06, 0, 8, 0x26, 1);
         break;
      case AGX_APPLE9_FENCE_TEX_INVALIDATE:
      case AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP:
      case AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP_MEM:
         n += put_sync(bytes + n, s06, 0, 8, 0x1e, 0);
         break;
      case AGX_APPLE9_FENCE_DEVICE_ACQUIRE:
         n += put_sync(bytes + n, s06, 1, 0, 0x1a, 0);
         break;
      case AGX_APPLE9_FENCE_DEVICE:
      case AGX_APPLE9_FENCE_DEVICE_G17G:
         n += put_sync(bytes + n, s06, 1, 0, 0x2b, 0);
         break;
      default:
         goto fail;
      }
      emit(packed, bytes, n);
      return true;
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
         memcpy(bytes, agx_apple10_a9_mov4_init, AGX_APPLE10_A9_MOV4_LENGTH);
         A10_PUT(bytes, a9_mov4, dst, uniform);
         A10_PUT(bytes, a9_mov4, dst_uniform, 1);
         A10_PUT(bytes, a9_mov4, src, src);
         if (apple10_rcache_enabled())
            A10_PUT(bytes, a9_mov4, src_cache, !release && a9_src_at(I, 0).cache);
         A10_PUT(bytes, a9_mov4, src_discard, release);
         A10_PUT(bytes, a9_mov4, wait, wait_code);
         emit(packed, bytes, AGX_APPLE10_A9_MOV4_LENGTH);
         return true;
      }
      const struct apple10_operand a = {
         .value = src,
         .release = release,
         .cache = !release && a9_src_at(I, 0).cache,
      };
      const struct apple10_operand zero = {.literal = true};
      if (!pack_add(bytes, false, 0, false, &a, &zero, 0, false, false))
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
      emit(packed, bytes,
           put_sync(bytes, agx_apple10_sync06_init, !I->wait_register_only,
                    0, 0, I->immediate));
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
      if (I->wait_mask || !tile_order_bytes(I, bytes))
         goto fail;
      emit(packed, bytes, AGX_APPLE10_SYNC06_LENGTH);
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
      /* ZERO_LO16 (immediate == 1, dst < 64): a9_mov4_half_zero. */
      if (I->immediate != 1u || I->wait_mask || I->nr_srcs != 1 ||
          !a9_dst_is_gpr(I->dst) || I->dst.value >= 64u ||
          !a9_src_is_gpr(a9_src_at(I, 0)) ||
          a9_src_at(I, 0).value != I->dst.value)
         goto fail;
      uint8_t z[AGX_APPLE10_A9_MOV4_HALF_ZERO_LENGTH];
      memcpy(z, agx_apple10_a9_mov4_half_zero_init, sizeof(z));
      A10_PUT(z, a9_mov4_half_zero, dst, I->dst.value);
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
   if (I->wait_mask & ~BITFIELD_MASK(7))
      goto fail;

   switch (I->op) {
   case AGX_APPLE9_VIR_IADD:
   case AGX_APPLE9_VIR_ISUB: {
      if (I->immediate > 4 || !gather_operands_ex(I, 2, ops, true))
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
      if (!pack_add(bytes, sub, dst, I->dst.cache,
                    swap ? &ops[1] : &ops[0],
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
      if (I->wait_mask & ~BITFIELD_MASK(6))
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
      if (I->wait_mask & ~BITFIELD_MASK(6))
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
      if (I->immediate || !gather_operands_ex(I, 3, ops, true) ||
          !pack_mad(bytes, dst, &ops[0], &ops[1], &ops[2]))
         goto fail;
      emit(packed, bytes, 14);
      goto done;
   case AGX_APPLE9_VIR_IMUL_WIDE:
      if (I->immediate > 1 || !gather_operands_ex(I, 2, ops, true) ||
          ops[0].literal || ops[1].literal || ops[0].uniform ||
          ops[0].half || ops[1].half ||
          dst + 1 > AGX_APPLE10_MAX_GPR)
         goto fail;
      from_template(bytes, agx_apple10_imul_wide_init, AGX_APPLE10_IMUL_WIDE_LENGTH,
                    b_mul64_reg_bits);
      if (!set_dst(bytes, dst) || !set_a(bytes, FAMILY_MUL64, &ops[0]) ||
          !set_b(bytes, FAMILY_MUL64, false, &ops[1]))
         goto fail;
      A10_PUT(bytes, imul_wide, sx_a, I->immediate);
      A10_PUT(bytes, imul_wide, sx_b, I->immediate);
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
         if (I->immediate || !gather_operands_ex(I, 2, ops, true))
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
      if (I->immediate || !gather_operands_ex(I, 2, ops, !export_pub) ||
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
      if (I->immediate || !gather_operands_ex(I, 2, ops, true) ||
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
                 I->u.tex.multisampled, sample_ok(I));
      fprintf(stderr, "\n");
   }
   return false;
}

bool
agx_apple10_check_encoding(const struct agx_apple9_vir_instr *I,
                           const struct agx_apple9_packed_instruction *packed)
{
   static int mode = -1;
   if (mode < 0) {
      mode = (debug_get_bool_option("AGX_APPLE10_VALIDATE_ENCODING", false) ? 1 : 0) |
             (debug_get_bool_option("AGX_APPLE10_DUMP_ENCODING", false) ? 2 : 0);
   }
   if (!mode)
      return true;
   if (mode & 2) {
      fprintf(stderr, "apple10-encoding %u %d ", I->op, agx_apple10_handles(I));
      for (unsigned i = 0; i < packed->length; ++i)
         fprintf(stderr, "%02x", packed->bytes[i]);
      fprintf(stderr, "\n");
   }
   if (!(mode & 1))
      return true;
   unsigned pos = 0;
   while (pos < packed->length) {
      struct agx_apple10_decoded d;
      if (!agx_apple10_decode(packed->bytes + pos, packed->length - pos, -1, &d)) {
         fprintf(stderr, "apple10: op %u: bytes at %u match no form (best %s, %u bad bits)\n",
                 I->op, pos, d.form >= 0 ? agx_apple10_forms[d.form].name : "none",
                 d.nr_unknown);
         return false;
      }
      pos += d.length;
   }
   return true;
}
