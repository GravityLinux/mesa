/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple9_ir.h"
#include "agx_apple10_pack.h"
#include "util/bitscan.h"
#include "util/half_float.h"
#include "util/hash_table.h"
#include "util/u_math.h"
#include "util/u_memory.h"

/* Selection creates address arithmetic and packing which did not exist
 * during NIR optimization. Keep a semantic whitelist: publications, implicit
 * state, derivatives and memory operations are not ordinary scalar ALU. */
bool
agx_apple9_instr_is_pure_alu(const struct agx_apple9_vir_instr *I)
{
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info(I->op);
   if (!info || !(info->props & AGX_APPLE9_VIR_PROP_PURE_ALU))
      return false;

   if ((I->dst.comps != 1 &&
        !(info->props & AGX_APPLE9_VIR_PROP_PURE_ALU_MULTI_DEST)) ||
       I->memory_volatile || a9_dst_is_pub(I->dst))
      return false;

   return true;
}

static bool
apple9_instr_is_cse_eligible(const struct agx_apple9_vir_instr *I)
{
   if (agx_apple9_instr_is_pure_alu(I))
      return true;
   if (I->memory_volatile)
      return false;
   return (I->op == AGX_APPLE9_VIR_ITER && I->dst.comps == 1) ||
          (I->op == AGX_APPLE9_VIR_CUBE &&
           (I->dst.comps == 1 || I->dst.comps == 2));
}

struct expression {
   uint32_t op, immediate, nr_srcs, components;
   uint32_t saturate, select_float_immediates;
   uint32_t half_op, dst_half, dest_is_pub;
   struct a9_src srcs[AGX_APPLE9_MAX_VIR_SRCS];
};

bool
agx_apple9_supports_saturate(const struct agx_apple9_vir_instr *I)
{
   if (I->memory_volatile || a9_dst_is_pub(I->dst) ||
       I->op == AGX_APPLE9_VIR_FMUL_PROJECT)
      return false;
   /* The ordinary SFU saturation bit is ineffective on direct rounding.
    * Min/max and selects also need an explicit clamping operation. */
   return agx_apple9_vir_opcode_has_prop(I->op, AGX_APPLE9_VIR_PROP_SATURATABLE);
}

static uint32_t
expression_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct expression));
}

static bool
expression_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct expression)) == 0;
}

static uint32_t
resolve(uint32_t *replacement, uint32_t value)
{
   uint32_t root = value;
   while (replacement[root] != root)
      root = replacement[root];
   while (replacement[value] != root) {
      uint32_t next = replacement[value];
      replacement[value] = root;
      value = next;
   }
   return root;
}

static bool
fold_integer(struct agx_apple9_vir_instr *I, const bool *constant,
             const uint32_t *values)
{
   /* Register sources are only the operands still in the register file;
    * a uniform or immediate operand is not a known constant here. */
   if (!I->nr_srcs || I->nr_srcs > 3)
      return false;
   uint32_t c[3] = {0};
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      struct a9_src src = a9_src_at(I, s);
      if (!a9_src_is_ssa(src) || src.half || !constant[src.value])
         return false;
      c[s] = values[src.value];
   }

   if (I->saturate)
      return false;

   uint32_t value;
   switch (I->op) {
   case AGX_APPLE9_VIR_IADD:
      if (I->immediate > 4)
         return false;
      value = c[0] + (c[1] << I->immediate);
      break;
   case AGX_APPLE9_VIR_ISUB:
      if (I->immediate > 4)
         return false;
      value = c[0] - (c[1] << I->immediate);
      break;
   case AGX_APPLE9_VIR_IMAD: value = c[0] * c[1] + c[2]; break;
   case AGX_APPLE9_VIR_IAND: value = c[0] & c[1]; break;
   case AGX_APPLE9_VIR_IANDN: value = c[0] & ~c[1]; break;
   case AGX_APPLE9_VIR_IOR: value = c[0] | c[1]; break;
   case AGX_APPLE9_VIR_IXOR: value = c[0] ^ c[1]; break;
   case AGX_APPLE9_VIR_ZERO_HI16: value = c[0] & 0xffffu; break;
   case AGX_APPLE9_VIR_ISHR:
   case AGX_APPLE9_VIR_USHR:
   case AGX_APPLE9_VIR_ISHL: {
      unsigned shift = I->nr_srcs == 2 ? (c[1] & 0xffff) : I->immediate & 31;
      unsigned width = I->nr_srcs == 2 ? 0 : I->immediate >> AGX_APPLE9_SHIFT_WIDTH_SHIFT;
      if (shift >= 32) {
         value = I->op == AGX_APPLE9_VIR_ISHR && (c[0] & 0x80000000u)
            ? UINT32_MAX : 0;
         break;
      }
      uint32_t src0 = (I->op == AGX_APPLE9_VIR_ISHL && width)
                         ? (c[0] & BITFIELD_MASK(width))
                         : c[0];
      value = I->op == AGX_APPLE9_VIR_ISHL ? src0 << shift : c[0] >> shift;
      if (I->op == AGX_APPLE9_VIR_ISHR && shift && (c[0] & 0x80000000u))
         value |= UINT32_MAX << (32 - shift);
      if (I->op == AGX_APPLE9_VIR_USHR && width)
         value &= BITFIELD_MASK(width);
      break;
   }
   case AGX_APPLE9_VIR_PACK_2X16:
      value = (c[0] & 0xffffu) | (c[1] << 16);
      break;
   default:
      return false;
   }

   if (I->dst.half)
      value &= 0xffffu;
   I->op = AGX_APPLE9_VIR_IMM;
   agx_apple9_vir_shrink_srcs(I, 0);
   I->immediate = value;
   I->select_float_immediates = false;
   I->half_op = false;
   memset(&I->u, 0, sizeof(I->u));
   return true;
}

/* Fuse `a +/- (b << 1..4)` into a single 10B IADD/ISUB with inline lsl, and
 * lower standalone `x << 1..4` from 12B ISHL to 10B `iadd 0, x, lsl k`. */
static void
fold_iadd_shift(struct agx_apple9_vir_instr *I,
                struct agx_apple9_vir_instr **definitions)
{
   if (I->op == AGX_APPLE9_VIR_ISHL &&
       I->nr_srcs == 1 && a9_src_is_ssa(I->srcs[0]) &&
       (I->immediate >> AGX_APPLE9_SHIFT_WIDTH_SHIFT) == 0 &&
       I->immediate >= 1 && I->immediate <= 4) {
      I->op = AGX_APPLE9_VIR_IADD;
      I->srcs[1] = I->srcs[0];
      I->srcs[0] = a9_imm(0);
      I->nr_srcs = 2;
      return;
   }

   if ((I->op != AGX_APPLE9_VIR_IADD && I->op != AGX_APPLE9_VIR_ISUB) ||
       I->dst.half || I->immediate || I->saturate || I->nr_srcs != 2 ||
       !a9_src_is_ssa(I->srcs[0]) || !a9_src_is_ssa(I->srcs[1]) ||
       I->srcs[0].half || I->srcs[1].half)
      return;

   /* Prefer src1 (no swap needed); for commutative IADD, also check src0. */
   for (int s = 1; s >= (I->op == AGX_APPLE9_VIR_IADD ? 0 : 1); --s) {
      const struct agx_apple9_vir_instr *D = definitions[I->srcs[s].value];
      if (!D || (D->op != AGX_APPLE9_VIR_ISHL && D->op != AGX_APPLE9_VIR_IADD) ||
          !agx_apple9_instr_is_pure_alu(D) ||
          agx_apple9_instr_block(D) != agx_apple9_instr_block(I))
         continue;
      bool is_shl = D->op == AGX_APPLE9_VIR_ISHL &&
                    D->nr_srcs == 1 && a9_src_is_ssa(D->srcs[0]) && !D->srcs[0].half &&
                    (D->immediate >> AGX_APPLE9_SHIFT_WIDTH_SHIFT) == 0 &&
                    D->immediate >= 1 && D->immediate <= 4;
      bool is_iadd_shl = D->op == AGX_APPLE9_VIR_IADD &&
                         !D->saturate && D->nr_srcs == 2 &&
                         D->srcs[0].kind == A9_LOC_IMM && D->srcs[0].value == 0 &&
                         a9_src_is_ssa(D->srcs[1]) && !D->srcs[1].half &&
                         D->immediate >= 1 && D->immediate <= 4;
      if (!is_shl && !is_iadd_shl)
         continue;
      struct a9_src shifted = is_iadd_shl ? D->srcs[1] : D->srcs[0];
      if (s == 0) {
         struct a9_src other = I->srcs[1];
         I->srcs[0] = other;
         I->srcs[1] = shifted;
      } else {
         I->srcs[1] = shifted;
      }
      I->immediate = D->immediate;
      return;
   }
}

bool
agx_apple9_supports_special_uniform(enum agx_apple9_vir_opcode op)
{
   return agx_apple9_vir_opcode_has_prop(op,
                                         AGX_APPLE9_VIR_PROP_SPECIAL_UNIFORM);
}

static void
fold_select_xor(struct agx_apple9_vir_instr *I,
                struct agx_apple9_vir_instr **definitions,
                const bool *constant, const uint32_t *values,
                bool uniform_writes)
{
   if (I->op != AGX_APPLE9_VIR_IXOR || I->dst.half || I->nr_srcs != 2 ||
       !a9_src_is_ssa(I->srcs[0]) || !a9_src_is_ssa(I->srcs[1]))
      return;

   for (unsigned c = 0; c < 2; ++c) {
      if (!constant[I->srcs[c].value])
         continue;
      const struct agx_apple9_vir_instr *S = definitions[I->srcs[1 - c].value];
      if (!S || S->op != AGX_APPLE9_VIR_SELECT ||
          S->half_op || S->dst.half || S->nr_srcs != 4 ||
          !agx_apple9_instr_is_pure_alu(S) ||
          agx_apple9_instr_block(S) != agx_apple9_instr_block(I))
         continue;
      if (S->srcs[2].kind == A9_LOC_UNIFORM || S->srcs[3].kind == A9_LOC_UNIFORM ||
          S->srcs[2].abs || S->srcs[2].neg || S->srcs[3].abs || S->srcs[3].neg)
         continue;
      if (uniform_writes &&
          (S->srcs[0].kind == A9_LOC_UNIFORM || S->srcs[1].kind == A9_LOC_UNIFORM))
         continue;

      /* The selected arms are slots 2 and 3, each an immediate or an SSA value.
       * Swapping them implements XOR only when they are complements under this
       * mask; an arbitrary Boolean-valued select need not have opposite arms. */
      uint32_t arm[2] = {0};
      bool known = true;
      for (unsigned k = 0; k < 2; ++k) {
         struct a9_src src = S->srcs[2 + k];
         if (src.kind == A9_LOC_IMM) {
            arm[k] = src.value;
         } else if (a9_src_is_ssa(src)) {
            known &= constant[src.value];
            arm[k] = values[src.value];
         } else {
            known = false;
         }
      }
      if (!known || (arm[0] ^ arm[1]) != values[I->srcs[c].value])
         continue;

      /* Copy the expression into this definition, keeping the original for
       * any other users and preserving this instruction's destination. */
      I->op = S->op;
      I->nr_srcs = 4;
      I->immediate = S->immediate;
      I->select_float_immediates = S->select_float_immediates;
      I->srcs[0] = S->srcs[0];
      I->srcs[1] = S->srcs[1];
      I->srcs[2] = S->srcs[3];
      I->srcs[3] = S->srcs[2];
      return;
   }
}

static void
select_float_sources(struct agx_apple9_vir_instr *I, enum agx_arch arch,
                     struct agx_apple9_vir_instr **definitions,
                     const bool *constant, const uint32_t *values,
                     const struct agx_apple9_uniform_constants *constants)
{
   const bool apple10 = arch == AGX_ARCH_APPLE10;
   if (I->nr_srcs > A9_INLINE_SRCS || a9_instr_has_inline_srcs(I) ||
       a9_dst_is_pub(I->dst))
      return;
   /* The half comparison form keeps narrow operands in word containers, and
    * HMUL_MIXED has no source abs/negate modifier encoding. */
   if ((I->op == AGX_APPLE9_VIR_SELECT && I->half_op) ||
       I->op == AGX_APPLE9_VIR_HMUL_MIXED)
      return;
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info(I->op);
   bool special = info && info->family == AGX_APPLE9_VIR_FAMILY_FSPECIAL;
   bool select = I->op == AGX_APPLE9_VIR_SELECT;
   bool half = info && !!(info->props & AGX_APPLE9_VIR_PROP_HALF_OP);
   bool minmax = I->op == AGX_APPLE9_VIR_FMIN || I->op == AGX_APPLE9_VIR_FMAX ||
                 I->op == AGX_APPLE9_VIR_HMIN || I->op == AGX_APPLE9_VIR_HMAX;
   unsigned condition = I->immediate & 0xff;
   if (select && condition != AGX_APPLE9_SELECT_FEQ &&
       condition != AGX_APPLE9_SELECT_FGT && condition != AGX_APPLE9_SELECT_FLT)
      return;
   if (!special && !select && !minmax && !half &&
       I->op != AGX_APPLE9_VIR_FADD && I->op != AGX_APPLE9_VIR_FSUB &&
       I->op != AGX_APPLE9_VIR_FMUL && I->op != AGX_APPLE9_VIR_FMA)
      return;

   if (I->op == AGX_APPLE9_VIR_FSUB) {
      I->op = AGX_APPLE9_VIR_FADD;
      I->srcs[1].neg ^= 1;
   } else if (I->op == AGX_APPLE9_VIR_HSUB) {
      I->op = AGX_APPLE9_VIR_HADD;
      I->srcs[1].neg ^= 1;
   }

   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (minmax && s == 0)
         continue;
      /* Apple10 native 32-bit SELECT has no abs/neg modifiers on selected arms. */
      if (apple10 && select && s >= 2)
         continue;
      /* Do not fold FP32 sign/abs bit-masks onto a packed FP16 half source:
       * bit 31 is not the sign bit of the low FP16 lane (bit 15). */
      if (!a9_src_is_ssa(I->srcs[s]) || I->srcs[s].half)
         continue;
      while (true) {
         const struct agx_apple9_vir_instr *producer =
            definitions[I->srcs[s].value];
         if (!producer || !agx_apple9_instr_is_pure_alu(producer) ||
             (producer->op != AGX_APPLE9_VIR_IXOR &&
              producer->op != AGX_APPLE9_VIR_IAND) ||
             producer->nr_srcs != 2)
            break;
         uint32_t mask = producer->op == AGX_APPLE9_VIR_IXOR
            ? (half ? 0x8000u : 0x80000000u)
            : (half ? 0x7fffu : 0x7fffffffu);
         int source = -1;
         for (unsigned c = 0; c < 2; ++c) {
            struct a9_src pc = producer->srcs[c];
            struct a9_src po = producer->srcs[1 - c];
            if (!a9_src_is_ssa(po))
               continue;
            if (a9_src_is_ssa(pc) && constant[pc.value] &&
                values[pc.value] == mask) {
               source = 1 - c;
            } else if (pc.kind == A9_LOC_UNIFORM && constants &&
                       pc.value >= constants->base &&
                       pc.value < constants->base + constants->count &&
                       constants->values[pc.value - constants->base] == mask) {
               source = 1 - c;
            }
         }
         if (source < 0)
            break;
         if (minmax && producer->op == AGX_APPLE9_VIR_IAND)
            break;
         if (half && producer->op == AGX_APPLE9_VIR_IAND &&
             !agx_arch_has_f16_abs_modifier(arch))
            break;
         /* Compose modifiers from the outside in. Absolute value discards
          * any negation inside it, but keeps an outer negation. */
         if (producer->op == AGX_APPLE9_VIR_IAND)
            I->srcs[s].abs = true;
         else if (!I->srcs[s].abs)
            I->srcs[s].neg ^= 1;
         I->srcs[s].value = producer->srcs[source].value;
      }
   }

   if (select) {
      /* When both compare inputs are negated, reversing the relation removes
       * both negations while preserving equality and unordered NaNs. On Apple9
       * a lone src0.neg stays in src0 (bit 65) so src1 remains free for a
       * literal; on Apple10 only src1 carries a negate bit (bit 43), so commute
       * a lone src0.neg into src1. */
      if (I->srcs[0].neg && I->srcs[1].neg) {
         if (condition == AGX_APPLE9_SELECT_FGT) condition = AGX_APPLE9_SELECT_FLT;
         else if (condition == AGX_APPLE9_SELECT_FLT) condition = AGX_APPLE9_SELECT_FGT;
         I->srcs[0].neg = false;
         I->srcs[1].neg = false;
         I->immediate = (I->immediate & ~0xffu) | condition;
      } else if (apple10 && I->srcs[0].neg && !I->srcs[1].neg) {
         if (condition == AGX_APPLE9_SELECT_FGT) condition = AGX_APPLE9_SELECT_FLT;
         else if (condition == AGX_APPLE9_SELECT_FLT) condition = AGX_APPLE9_SELECT_FGT;
         struct a9_src tmp = I->srcs[0];
         I->srcs[0] = I->srcs[1];
         I->srcs[1] = tmp;
         I->immediate = (I->immediate & ~0xffu) | condition;
      }
      return;
   }
   if (special || minmax || half)
      return;

   /* Inline constants use an exact minifloat. Preserve unrepresentable
    * constants, half-selected sources, and modifiers which this six-byte form
    * cannot express. */
   if (I->nr_srcs == 2 && !I->srcs[0].half && !I->srcs[1].half) {
      for (int c = 1; c >= 0; --c) {
         unsigned other = 1 - c;
         if (!constant[I->srcs[c].value] || I->srcs[other].abs)
            continue;
         uint32_t value = values[I->srcs[c].value];
         if (I->srcs[c].abs)
            value &= 0x7fffffffu;
         if (I->srcs[c].neg)
            value ^= 0x80000000u;
         uint8_t encoded;
         bool low;
         if (!agx_apple9_encode_float_immediate_wide(value, &encoded, &low))
            continue;
         I->op = I->op == AGX_APPLE9_VIR_FMUL ? AGX_APPLE9_VIR_FMUL_IMM
                                             : AGX_APPLE9_VIR_FADD_IMM;
         I->immediate = value;
         I->srcs[0] = I->srcs[other];
         I->srcs[0].abs = false;
         I->nr_srcs = 1;
         return;
      }
   }
}

/* Compare operand B of a select or predicate holds a literal: a minifloat
 * with sign for floating conditions, an 8-bit integer otherwise. A constant
 * operand A moves to B by reversing an ordered relation. Run after the
 * selected-value literals, which leave the compare operands first. */
static void
inline_compare_literal(struct agx_apple9_vir_instr *I, enum agx_arch arch,
                       const bool *constant, const uint32_t *values)
{
   if (!agx_apple9_compare_literal_slot(I, 1) || I->nr_srcs < 2 ||
       !a9_src_is_ssa(I->srcs[0]) || !a9_src_is_ssa(I->srcs[1]))
      return;
   const bool is_float = agx_apple9_compare_is_float(I);
   /* Apple10 native 32-bit float SELECT has no compare literal encoding. */
   if (arch == AGX_ARCH_APPLE10 && I->op == AGX_APPLE9_VIR_SELECT &&
       !I->half_op && is_float)
      return;
   const bool predicate = I->op == AGX_APPLE9_VIR_PREDICATE_COMPARE;
   const bool extended =
      predicate && I->u.pred.form == AGX_APPLE9_PREDICATE_FORM_EXTENDED;

   uint32_t literal[2];
   bool can[2];
   for (unsigned s = 0; s < 2; ++s) {
      literal[s] = values[I->srcs[s].value];
      if (is_float) {
         if (I->srcs[s].abs) literal[s] &= 0x7fffffffu;
         if (I->srcs[s].neg) literal[s] ^= 0x80000000u;
      }
      bool has_mod = I->srcs[s].abs || I->srcs[s].neg;
      can[s] = constant[I->srcs[s].value] &&
               (is_float || !has_mod) &&
               agx_apple9_compare_literal_encodable(I, literal[s]);
   }

   if (!can[1]) {
      /* a OP k is k OP' a for the reversed ordered relation; equality is
       * symmetric. NaN operands compare false either way. The register
       * moving to A must not carry modifiers, which A cannot take here. */
      const unsigned condition = I->immediate & 0xff;
      /* A select's equality bit does not compose like "or equal": with ILT
       * it is integer equality, and with IGT it is not equality (see the
       * select lowering). Only its symmetric forms commute. */
      const bool equality = !predicate && (I->immediate & AGX_APPLE9_SELECT_EQUALITY);
      unsigned reversed;
      if (extended)
         reversed = condition == AGX_APPLE9_PREDICATE_EXT_FEQ ||
                    condition == AGX_APPLE9_PREDICATE_EXT_IEQ ? condition : ~0u;
      else if (equality)
         reversed = condition == AGX_APPLE9_SELECT_ILT ||
                    condition == AGX_APPLE9_SELECT_FEQ ? condition : ~0u;
      else if (condition == AGX_APPLE9_SELECT_FEQ && !predicate)
         reversed = condition;
      else if (condition >= AGX_APPLE9_SELECT_FGT &&
               condition <= AGX_APPLE9_SELECT_ILT)
         reversed = condition ^ 1;
      else
         reversed = ~0u;
      if (!can[0] || reversed == ~0u ||
          (predicate && (I->srcs[1].abs || I->srcs[1].neg)))
         return;
      I->srcs[0] = I->srcs[1];
      I->immediate = (I->immediate & ~0xffu) | reversed;
      literal[1] = literal[0];
   }

   I->srcs[1] = a9_imm(literal[1]);
}

/* Integer add/subtract, multiply-add, logic and select operand descriptors
 * hold an 8-bit zero-extended literal. Give a constant register operand that
 * form when its slot admits it, commuting it there or negating an add when
 * that is exact. Remaining constants may still select uniform words. */
static void
inline_integer_immediates(struct agx_apple9_vir_instr *I, enum agx_arch arch,
                          const bool *constant, const uint32_t *values)
{
   const bool apple10 = arch == AGX_ARCH_APPLE10;
   bool add = I->op == AGX_APPLE9_VIR_IADD || I->op == AGX_APPLE9_VIR_ISUB;
   bool mad = I->op == AGX_APPLE9_VIR_IMAD && !I->immediate;
   bool mul_wide = !apple10 && I->op == AGX_APPLE9_VIR_IMUL_WIDE && !I->immediate;
   bool iminmax = I->op == AGX_APPLE9_VIR_IMIN || I->op == AGX_APPLE9_VIR_IMAX ||
                  I->op == AGX_APPLE9_VIR_UMIN || I->op == AGX_APPLE9_VIR_UMAX;
   bool logic = (I->op == AGX_APPLE9_VIR_IAND || I->op == AGX_APPLE9_VIR_IOR ||
                 I->op == AGX_APPLE9_VIR_IXOR) && !a9_dst_is_pub(I->dst);
   bool select = I->op == AGX_APPLE9_VIR_SELECT && !I->half_op;
   unsigned arity = select ? 4 : mad ? 3 : 2;
   if (!(add || mad || mul_wide || iminmax || logic || select) ||
       I->saturate || I->nr_srcs != arity || I->dst.comps != (mul_wide ? 2 : 1))
      return;
   for (unsigned s = 0; s < arity; ++s) {
      if (!a9_src_is_ssa(I->srcs[s]) || I->srcs[s].sext)
         return;
   }

   /* Operand values, with the literal each would take inline. Every source
    * of these encodings is one 32-bit register; there is no pair form, and
    * 64-bit integer arithmetic reaches VIR split into 32-bit halves, so a
    * constant low word is itself an exact 32-bit operand. */
   uint32_t literal[4];
   bool fits[4];
   for (unsigned s = 0; s < arity; ++s) {
      uint32_t v = values[I->srcs[s].value];
      if (I->srcs[s].half)
         v = (I->srcs[s].hi ? (v >> 16) : v) & 0xffffu;
      literal[s] = v;
      fits[s] = constant[I->srcs[s].value] && literal[s] <= UINT8_MAX;
   }

   if (add) {
      if (I->immediate) {
         /* Shifted src1 cannot be commuted or turned into an immediate; src0
          * still takes an 8-bit immediate (including 0 for `0 + (x << k)`). */
         fits[1] = false;
      } else {
         /* An exact negation moves a small negative addend into the
          * subtrahend: x + (-c) is x - c, and x - (-c) is x + c. */
         bool sub = I->op == AGX_APPLE9_VIR_ISUB;
         if (!sub && !fits[1] && fits[0]) {
            struct a9_src src = I->srcs[0];
            I->srcs[0] = I->srcs[1]; I->srcs[1] = src;
            literal[1] = literal[0]; fits[1] = true;
            uint32_t v0 = values[I->srcs[0].value];
            if (I->srcs[0].half)
               v0 = (I->srcs[0].hi ? (v0 >> 16) : v0) & 0xffffu;
            fits[0] = constant[I->srcs[0].value] && v0 <= UINT8_MAX;
            literal[0] = v0;
         }
         if (!fits[1] && !I->dst.half && !I->srcs[1].half &&
             constant[I->srcs[1].value] &&
             -literal[1] <= UINT8_MAX && (sub || !fits[0])) {
            I->op = sub ? AGX_APPLE9_VIR_IADD : AGX_APPLE9_VIR_ISUB;
            literal[1] = -literal[1];
            fits[1] = true;
         } else if (!fits[1] && !I->dst.half && !sub && !I->srcs[0].half &&
                    constant[I->srcs[0].value] &&
                    -values[I->srcs[0].value] <= UINT8_MAX) {
            struct a9_src src = I->srcs[0];
            I->srcs[0] = I->srcs[1]; I->srcs[1] = src;
            I->op = AGX_APPLE9_VIR_ISUB;
            literal[1] = -values[src.value];
            fits[1] = true;
         }
      }
   } else if (mad || mul_wide || iminmax || logic) {
      /* Commutative binary/multiplicand slots: A has no literal form. */
      if (fits[0] && !fits[1]) {
         struct a9_src src = I->srcs[0];
         I->srcs[0] = I->srcs[1]; I->srcs[1] = src;
         fits[1] = true; fits[0] = false;
         literal[1] = literal[0];
      }
      fits[0] = false;
   } else {
      /* Comparison operands are handled by inline_compare_literal. Selected
       * arms share bit 18: 1 = 8-bit integer immediates (no arm modifiers),
       * 0 = wide 9-bit signed minifloat immediates (compatible with arm
       * abs/neg modifiers). Pick the mode that inlines more arms. */
      fits[0] = fits[1] = false;
      bool has_arm_mods = I->srcs[2].abs || I->srcs[2].neg ||
                          I->srcs[3].abs || I->srcs[3].neg;
      bool int_ok[4] = {false};
      bool flt_ok[4] = {false};
      uint32_t flt_lit[4] = {0};
      for (unsigned s = 2; s < 4; ++s) {
         if (!constant[I->srcs[s].value])
            continue;
         int_ok[s] = !has_arm_mods && literal[s] <= UINT8_MAX;
         if (I->dst.half)
            continue;
         uint32_t fval = literal[s];
         if (I->srcs[s].abs) fval &= 0x7fffffffu;
         if (I->srcs[s].neg) fval ^= 0x80000000u;
         uint8_t encoded;
         bool low;
         if (agx_apple9_encode_float_immediate_wide(fval, &encoded, &low)) {
            flt_ok[s] = true;
            flt_lit[s] = fval;
         }
      }
      unsigned int_cnt = (unsigned)int_ok[2] + (unsigned)int_ok[3];
      unsigned flt_cnt = apple10 ? 0u : (unsigned)flt_ok[2] + (unsigned)flt_ok[3];
      if (flt_cnt > int_cnt) {
         I->select_float_immediates = true;
         for (unsigned s = 2; s < 4; ++s) {
            fits[s] = flt_ok[s];
            if (fits[s])
               literal[s] = flt_lit[s];
         }
      } else {
         I->select_float_immediates = false;
         fits[2] = int_ok[2];
         fits[3] = int_ok[3];
      }
   }
   /* Both add operands constant were folded already; keep one register. */
   if (add && fits[0] && fits[1])
      fits[0] = false;

   for (unsigned s = 0; s < arity; ++s) {
      if (fits[s])
         I->srcs[s] = a9_imm(literal[s]);
   }
}

/* A pointer-pair load whose element index is zero has an index-free form:
 * the pair and the byte displacement alone form the address. */
static void
drop_zero_load_index(struct agx_apple9_vir_instr *I, const bool *constant,
                     const uint32_t *values)
{
   if (I->op != AGX_APPLE9_VIR_DEVICE_LOAD ||
       I->nr_srcs != 3 ||
       I->u.mem.device_load_index_kind == AGX_APPLE9_DEVICE_LOAD_INDEX_NONE ||
       !a9_src_is_ssa(I->srcs[0]) ||
       !constant[I->srcs[0].value] || values[I->srcs[0].value] != 0)
      return;
   I->srcs[0] = I->srcs[1];
   I->srcs[1] = I->srcs[2];
   I->nr_srcs = 2;
   I->u.mem.index_shift = 0;
   I->u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_NONE;
}

/* Fold uniform-loaded bindless texture/sampler handles (u0..u127) directly
 * into 20B TEXTURE_SAMPLE (bit 71 / bit 72) and even zero-extended uniform
 * pairs (u0..u126 with u+1 == 0) into 16B IMAGE_WRITE (byte 14/15 = 09/01),
 * eliminating pinned IOR_UNIFORM GPRs across shaders. */
struct uniform_facts {
   uint16_t *word;
   uint32_t *gen;
   uint32_t cur_gen;
   unsigned count;
};

static inline uint16_t
uniform_facts_get(const struct uniform_facts *uf, uint32_t v)
{
   return uf->gen[v] == uf->cur_gen ? uf->word[v] : 0;
}

static inline void
uniform_facts_set(struct uniform_facts *uf, uint32_t v, uint16_t val)
{
   uf->word[v] = val;
   uf->gen[v] = uf->cur_gen;
}

static inline void
uniform_facts_clear(struct uniform_facts *uf)
{
   if (++uf->cur_gen == 0) {
      memset(uf->gen, 0, uf->count * sizeof(*uf->gen));
      uf->cur_gen = 1;
   }
}

static void
inline_texture_image_uniforms(struct agx_apple9_vir_instr *I,
                              struct agx_apple9_vir_instr **definitions,
                              const struct uniform_facts *uf,
                              const bool *constant, const uint32_t *values,
                              const struct agx_apple9_uniform_constants *constants)
{
   if (I->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
      if (!I->u.tex.texture_bindless && !I->u.tex.sampler_bindless)
         return;
      if (I->u.tex.sampler_bindless && I->nr_srcs >= 1) {
         struct a9_src s_src = a9_src_at(I, I->nr_srcs - 1);
         uint16_t s_u = a9_src_is_ssa(s_src) ? uniform_facts_get(uf, s_src.value) : 0;
         if (s_u && (s_u - 1u) < AGX_APPLE9_UNIFORM_COUNT) {
            I->u.tex.sampler_index = (uint8_t)(s_u - 1u);
            I->u.tex.sampler_bindless = false;
            I->u.tex.sampler_uniform_bindless = true;
            agx_apple9_vir_shrink_srcs(I, I->nr_srcs - 1);
         }
      }
      if (I->u.tex.texture_bindless && I->nr_srcs >= 1u + I->u.tex.sampler_bindless) {
         unsigned tex_pos = I->nr_srcs - 1u - I->u.tex.sampler_bindless;
         struct a9_src t_src = a9_src_at(I, tex_pos);
         uint16_t t_u = a9_src_is_ssa(t_src) ? uniform_facts_get(uf, t_src.value) : 0;
         if (t_u && (t_u - 1u) < AGX_APPLE9_UNIFORM_COUNT) {
            I->u.tex.texture_index = (uint8_t)(t_u - 1u);
            I->u.tex.texture_bindless = false;
            I->u.tex.texture_uniform_bindless = true;
            if (I->u.tex.sampler_bindless)
               *a9_src_ptr(I, tex_pos) = a9_src_at(I, tex_pos + 1);
            agx_apple9_vir_shrink_srcs(I, I->nr_srcs - 1);
         }
      }
      return;
   }

   if (I->op == AGX_APPLE9_VIR_IMAGE_STORE && !I->u.tex.texture_uniform_bindless) {
      const unsigned pub_count = agx_apple9_image_store_pub_count(I);
      if (I->nr_srcs != pub_count + 2u)
         return;
      struct a9_src lo_s = a9_src_at(I, pub_count);
      struct a9_src hi_s = a9_src_at(I, pub_count + 1);
      if (!a9_src_is_ssa(lo_s) || !a9_src_is_ssa(hi_s))
         return;
      struct agx_apple9_vir_instr *cdef = definitions[lo_s.value];
      const bool from_collect = cdef && cdef->op == AGX_APPLE9_VIR_COLLECT &&
                                a9_dst_valid(cdef->dst) &&
                                cdef->dst.value == lo_s.value &&
                                cdef->dst.comps == 2 &&
                                cdef->nr_srcs == 2 &&
                                a9_src_is_ssa(cdef->srcs[0]) &&
                                a9_src_is_ssa(cdef->srcs[1]) &&
                                hi_s.value == lo_s.value + 1;
      uint32_t lo_v = from_collect ? cdef->srcs[0].value : lo_s.value;
      uint32_t hi_v = from_collect ? cdef->srcs[1].value : hi_s.value;
      uint16_t lo_u = uniform_facts_get(uf, lo_v);
      if (!lo_u)
         return;
      unsigned u = lo_u - 1u;
      if ((u & 1u) || u >= AGX_APPLE9_UNIFORM_COUNT)
         return;
      bool hi_ok = uniform_facts_get(uf, hi_v) == u + 2u;
      if (!hi_ok && constant[hi_v] && values[hi_v] == 0 && constants &&
          u + 1u >= constants->base &&
          u + 1u < constants->base + constants->count &&
          constants->values[(u + 1u) - constants->base] == 0)
         hi_ok = true;
      if (!hi_ok)
         return;
      I->u.tex.texture_index = (uint8_t)u;
      I->u.tex.texture_uniform_bindless = true;
      agx_apple9_vir_shrink_srcs(I, pub_count);
   }
}

static void
inline_alu_sources(struct agx_apple9_vir_instr *I, enum agx_arch arch,
                   const struct uniform_facts *uf,
                   const bool *constant, const uint32_t *values)
{
   if (arch == AGX_ARCH_APPLE10 && agx_apple10_handles(I)) {
      const uint8_t u_mask = agx_apple10_uniform_src_mask(I);
      if (!u_mask || I->nr_srcs > A9_INLINE_SRCS || a9_instr_has_inline_srcs(I))
         return;
      const bool float_mods = I->op == AGX_APPLE9_VIR_FADD ||
                              I->op == AGX_APPLE9_VIR_FSUB ||
                              I->op == AGX_APPLE9_VIR_FMUL;
      const bool half_ok = float_mods ||
                           I->op == AGX_APPLE9_VIR_IADD ||
                           I->op == AGX_APPLE9_VIR_ISUB ||
                           I->op == AGX_APPLE9_VIR_IMAD;
      const bool commute_slot1 =
         I->nr_srcs == 2u && u_mask == BITFIELD_BIT(1) &&
         (I->op == AGX_APPLE9_VIR_FMUL || I->op == AGX_APPLE9_VIR_IMUL_WIDE);
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         const bool can_commute = commute_slot1 && s == 0u;
         if (!(u_mask & BITFIELD_BIT(s)) && !can_commute)
            continue;
         const struct a9_src src = I->srcs[s];
         if (!a9_src_is_ssa(src))
            continue;
         if ((src.half && !half_ok) ||
             ((src.abs || src.neg) && !float_mods))
            continue;
         if (src.sext) {
            if (!src.half ||
                (I->op != AGX_APPLE9_VIR_IADD &&
                 !(I->op == AGX_APPLE9_VIR_ISUB && s == 1u)))
               continue;
         }
         uint16_t uword = uniform_facts_get(uf, src.value);
         if (!uword || uword - 1u > 127u)
            continue;
         struct a9_src uni = a9_uni(uword - 1u);
         uni.half = src.half;
         uni.hi = src.hi;
         uni.sext = src.sext;
         uni.abs = src.abs;
         uni.neg = src.neg;
         if (can_commute) {
            if (I->op == AGX_APPLE9_VIR_IMUL_WIDE &&
                I->srcs[0].sext != I->srcs[1].sext)
               continue;
            I->srcs[0] = I->srcs[1];
            I->srcs[1] = uni;
         } else {
            I->srcs[s] = uni;
         }
         return;
      }
      return;
   }
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info(I->op);
   if (!info || !(info->props & AGX_APPLE9_VIR_PROP_OPT_UNIFORM_INLINE))
      return;
   const bool enc_admits_uniform =
      agx_apple9_instr_admits_inline_alu(I) && info->inline_uniform_mask != 0;
   const bool shift = info->family == AGX_APPLE9_VIR_FAMILY_SHIFT;
   const bool fma = I->op == AGX_APPLE9_VIR_FMA || I->op == AGX_APPLE9_VIR_HFMA;
   const bool half_imm = I->op == AGX_APPLE9_VIR_HFMA ||
                         I->op == AGX_APPLE9_VIR_HMIN ||
                         I->op == AGX_APPLE9_VIR_HMAX;
   const bool minmax_float =
      I->op == AGX_APPLE9_VIR_FMIN || I->op == AGX_APPLE9_VIR_FMAX ||
      I->op == AGX_APPLE9_VIR_HMIN || I->op == AGX_APPLE9_VIR_HMAX;
   const bool dual_uniform =
      !!(info->props & AGX_APPLE9_VIR_PROP_INLINE_DUAL_UNIFORM);
   const unsigned arity = shift ? I->nr_srcs : info->arity;
   if (!enc_admits_uniform || arity == AGX_APPLE9_VIR_ARITY_VARIABLE ||
       I->nr_srcs != arity || arity > A9_INLINE_SRCS ||
       (I->dst.half && info->family == AGX_APPLE9_VIR_FAMILY_LOGIC))
      return;

   /* A later pass may fill logical slots left as registers by an earlier
    * one, for example after literal folding selected some operands. */
   unsigned filled = 0;
   for (unsigned s = 0; s < arity; ++s) {
      if (!a9_src_is_ssa(I->srcs[s]))
         filled |= BITFIELD_BIT(s);
   }

   uint8_t file[4] = {0};
   uint32_t value[4] = {0};
   for (unsigned s = 0; s < arity; ++s) {
      if (filled & BITFIELD_BIT(s))
         continue;
      /* Packed half-register sources must remain in GPRs (uniform + half
       * is illegal in Apple9 encodings). */
      if (I->srcs[s].half)
         continue;
      uint32_t vreg = I->srcs[s].value;
      /* Prefer encodable minifloat literals over constant-table uniforms on
       * FMA and floating min/max so a single pass matches literal selection. */
      if ((fma || minmax_float) && !filled && constant[vreg]) {
         /* The literal takes this slot's modifiers below. FMA operand B
          * and min/max operand A have no fourth mantissa bit. */
         uint32_t raw = half_imm
            ? fui(_mesa_half_to_float((uint16_t)(values[vreg] & 0xffffu)))
            : values[vreg];
         uint32_t literal = raw;
         if (I->srcs[s].abs) literal &= 0x7fffffffu;
         if (I->srcs[s].neg) literal ^= 0x80000000u;
         uint8_t encoded;
         bool low;
         bool wide = minmax_float || s == 2 || (fma && half_imm);
         if (wide ? agx_apple9_encode_float_immediate_wide(literal, &encoded, &low)
                  : agx_apple9_encode_float_immediate(literal, &encoded)) {
            file[s] = AGX_APPLE9_FILE_IMMEDIATE;
            value[s] = raw;
            continue;
         }
      }
      uint16_t uword = uniform_facts_get(uf, vreg);
      if (uword) {
         file[s] = AGX_APPLE9_FILE_UNIFORM;
         value[s] = uword - 1;
      }
   }
   /* Floating min/max takes a literal only as operand B. They commute for
    * NaN operands (the result is the other value) but not for zeros of
    * opposite sign, where G16 returns operand B: max(+0, -0) is -0. A zero
    * literal therefore stays in operand A's register (or a uniform if none is
    * used in operand B). */
   if (minmax_float && file[0] == AGX_APPLE9_FILE_IMMEDIATE &&
       file[1] != AGX_APPLE9_FILE_IMMEDIATE && !I->srcs[1].neg &&
       (value[0] & 0x7fffffffu) != 0) {
      struct a9_src src = I->srcs[0];
      I->srcs[0] = I->srcs[1]; I->srcs[1] = src;
      uint8_t f = file[0]; file[0] = file[1]; file[1] = f;
      uint32_t v = value[0]; value[0] = value[1]; value[1] = v;
   }
   if (minmax_float && file[0] == AGX_APPLE9_FILE_IMMEDIATE) {
      uint16_t u0 = uniform_facts_get(uf, I->srcs[0].value);
      if (!file[1] && u0) {
         file[0] = AGX_APPLE9_FILE_UNIFORM;
         value[0] = u0 - 1;
      } else {
         file[0] = 0;
      }
   }
   if (filled) {
      /* Only one of the two leading operands of a plain binary operation may
       * leave the register file; keep whichever was already selected. */
      if (!dual_uniform && (filled & 3) && (file[0] || file[1]))
         file[0] = file[1] = 0;
      for (unsigned s = 0; s < arity; ++s) {
         if ((filled & BITFIELD_BIT(s)) || file[s] != AGX_APPLE9_FILE_UNIFORM)
            continue;
         struct a9_src u = a9_uni(value[s]);
         u.abs = I->srcs[s].abs;
         u.neg = I->srcs[s].neg;
         I->srcs[s] = u;
      }
      return;
   }
   /* FMA's second multiplicand has a native alternative file selector.
    * Commuting the product preserves its absolute/negate composition,
    * provided neither multiplicand carries a half-register selection.
    * Extended FMA also takes a uniform in A and an immediate in B, so
    * commuting (IMMEDIATE, UNIFORM) -> (UNIFORM, IMMEDIATE) avoids
    * materializing either operand. */
   if (fma && file[0] &&
       (!file[1] ||
        (file[0] == AGX_APPLE9_FILE_IMMEDIATE &&
         file[1] == AGX_APPLE9_FILE_UNIFORM)) &&
       !I->srcs[0].half && !I->srcs[1].half) {
      struct a9_src src = I->srcs[0];
      I->srcs[0] = I->srcs[1]; I->srcs[1] = src;
      uint8_t f = file[0]; file[0] = file[1]; file[1] = f;
      uint32_t v = value[0]; value[0] = value[1]; value[1] = v;
   }
   /* Extended FMA has a uniform selector for A as well. Preserve the
    * compact form when commuting a lone uniform to B; A immediates still
    * fall back to a constant-table uniform if available, otherwise
    * materialization. Fixed integer operands are independent. */
   if (fma && file[0] == AGX_APPLE9_FILE_IMMEDIATE) {
      uint16_t u0 = uniform_facts_get(uf, I->srcs[0].value);
      if (u0) {
         file[0] = AGX_APPLE9_FILE_UNIFORM;
         value[0] = u0 - 1;
      } else {
         file[0] = 0;
      }
   } else if (!dual_uniform && file[0] && file[1]) {
      file[0] = 0;
   }

   for (unsigned s = 0; s < arity; ++s) {
      if (file[s] == AGX_APPLE9_FILE_UNIFORM) {
         struct a9_src u = a9_uni(value[s]);
         u.abs = I->srcs[s].abs;
         u.neg = I->srcs[s].neg;
         I->srcs[s] = u;
      } else if (file[s] == AGX_APPLE9_FILE_IMMEDIATE) {
         if (I->srcs[s].abs) value[s] &= 0x7fffffffu;
         if (I->srcs[s].neg) value[s] ^= 0x80000000u;
         I->srcs[s] = a9_imm(value[s]);
      }
   }
}

static bool
fold_saturate(struct agx_apple9_vir_program *p, const uint32_t *replacement)
{
   struct agx_apple9_vir_instr **definitions =
      CALLOC(p->value_count, sizeof(*definitions));
   unsigned *uses = CALLOC(p->value_count, sizeof(*uses));
   unsigned *scope = CALLOC(p->value_count, sizeof(*scope));
   if (!definitions || !uses || !scope) {
      free(definitions); free(uses); free(scope);
      return false;
   }
   unsigned epoch = 0;
   agx_apple9_foreach_block(p, block) {
      ++epoch;
      agx_apple9_foreach_instr_in_block(block, I) {
         if (I->op == AGX_APPLE9_VIR_STORE_UNIFORM ||
             agx_apple9_vir_opcode_has_prop(I->op, AGX_APPLE9_VIR_PROP_OPT_BARRIER))
            ++epoch;
         bool eliminated = a9_dst_is_ssa(I->dst) &&
                           replacement[I->dst.value] != I->dst.value;
         if (!eliminated) {
            for (unsigned s = 0; s < I->nr_srcs; ++s) {
               struct a9_src src = a9_src_at(I, s);
               if (a9_src_is_ssa(src) && src.value < p->value_count)
                  ++uses[src.value];
            }
         }
         if (a9_dst_is_ssa(I->dst)) {
            for (unsigned c = 0; c < I->dst.comps; ++c) {
               definitions[I->dst.value + c] = I;
               scope[I->dst.value + c] = epoch;
            }
         }
      }
   }

   bool ok = true;
   agx_apple9_foreach_instr_global(p, _b, I) {
      if (I->op != AGX_APPLE9_VIR_FSAT)
         continue;
      bool half = I->half_op;
      struct a9_src s0 = a9_src_at(I, 0);
      struct agx_apple9_vir_instr *producer =
         a9_src_is_ssa(s0) ? definitions[s0.value] : NULL;
      bool producer_half = producer &&
         agx_apple9_vir_opcode_has_prop(producer->op, AGX_APPLE9_VIR_PROP_HALF_OP);
      /* Keep the unclamped value when it has another use. Moving a pure
       * producer into its sole clamp use preserves SSA and source lifetime;
       * an execution-mask transition would change its active lanes. */
      if (producer && producer->op != AGX_APPLE9_VIR_FSAT &&
          producer_half == half &&
          producer->dst.comps == 1 && uses[s0.value] == 1 &&
          uses[I->dst.value] && scope[s0.value] == scope[I->dst.value] &&
          agx_apple9_supports_saturate(producer)) {
         struct a9_dst dest = I->dst;
         if (!agx_apple9_vir_copy_instr(I, producer)) {
            ok = false;
            break;
         }
         I->dst = dest;
      } else if (!half) {
         /* Adding positive zero applies the ordinary FP32 canonicalization
          * before clamping. This also handles a load, select or rounding
          * result whose producer has no supported saturation modifier. */
         I->op = AGX_APPLE9_VIR_FADD_IMM;
         I->immediate = 0;
      }
      I->saturate = true;
   }
   free(definitions); free(uses); free(scope);
   return ok;
}

/* Fuse a sole, adjacent integer producer into publication. Keeping the
 * operation at its store preserves the execution mask and uniform write order.
 * This is a preamble lowering optimization; uniform words remain outside SSA
 * GPR allocation, and publication is still an explicit side effect. */
static bool
fold_uniform_stores(struct agx_apple9_vir_program *p)
{
   if (p->arch == AGX_ARCH_APPLE10)
      return true;
   agx_apple9_invalidate_uses(p);
   if (!agx_apple9_analyze_uses(p))
      return false;
   struct agx_apple9_vir_instr **remove = CALLOC(p->instruction_count, sizeof(*remove));
   if (!remove)
      return false;
   unsigned nr_remove = 0;
   agx_apple9_foreach_block(p, blk) {
      agx_apple9_foreach_instr_in_block(blk, store) {
         struct agx_apple9_vir_instr *alu = agx_apple9_instr_prev(store);
         if (!alu ||
             store->op != AGX_APPLE9_VIR_STORE_UNIFORM ||
             store->u.uni.op != 0 || store->nr_srcs != 1 ||
             store->immediate >= AGX_APPLE9_UNIFORM_COUNT ||
             !a9_dst_valid(alu->dst) || !a9_src_is_ssa(store->srcs[0]) ||
             alu->dst.value != store->srcs[0].value)
            continue;
         switch (alu->op) {
         case AGX_APPLE9_VIR_IADD:
         case AGX_APPLE9_VIR_ISUB:
            if (alu->immediate)
               continue;
            break;
         case AGX_APPLE9_VIR_IMAD:
         case AGX_APPLE9_VIR_IMUL_WIDE:
            break;
         default:
            continue;
         }
         if (alu->saturate || alu->dst.half || alu->nr_srcs > A9_INLINE_SRCS)
            continue;
         bool alu_plain = true;
         for (unsigned s = 0; s < alu->nr_srcs; ++s) {
            struct a9_src src = alu->srcs[s];
            if (!a9_src_is_ssa(src) || src.sext || src.half || src.hi)
               alu_plain = false;
         }
         if (!alu_plain)
            continue;
         bool wide = alu->op == AGX_APPLE9_VIR_IMUL_WIDE;
         struct agx_apple9_vir_instr *high = agx_apple9_instr_next(store);
         if (wide && ((store->immediate & 1) || store->immediate + 1 >= AGX_APPLE9_UNIFORM_COUNT ||
                      !high || high->op != AGX_APPLE9_VIR_STORE_UNIFORM ||
                      high->u.uni.op != 0 || high->nr_srcs != 1 ||
                      !a9_src_is_ssa(high->srcs[0]) ||
                      high->srcs[0].value != alu->dst.value + 1 ||
                      high->immediate != store->immediate + 1))
            continue;
         bool sole = alu->dst.comps == (wide ? 2 : 1);
         for (unsigned c = 0; c < alu->dst.comps; ++c) {
            unsigned v = alu->dst.value + c;
            const struct agx_apple9_use *use = agx_apple9_uses(p, v);
            sole &= use && !use->next && use->instruction == (c ? high : store);
         }
         if (!sole)
            continue;
         store->u.uni.op = alu->op;
         store->u.uni.is_signed = wide && alu->immediate;
         store->nr_srcs = alu->nr_srcs;
         memcpy(store->srcs, alu->srcs, alu->nr_srcs * sizeof(alu->srcs[0]));
         if (wide) {
            remove[nr_remove++] = high;
            store = high;
         }
      }
   }
   if (nr_remove)
      agx_apple9_vir_remove_many(p, remove, nr_remove);
   free(remove);
   agx_apple9_invalidate_uses(p);
   return true;
}

/* Return the constant value of operand `slot` of I when it is an inline
 * immediate, a uniform word named by the constant table, or an SSA IMM def. */
static bool
source_constant_u32(struct agx_apple9_vir_instr *const *defs,
                    unsigned value_count,
                    const struct agx_apple9_uniform_constants *constants,
                    const struct agx_apple9_vir_instr *I, unsigned slot,
                    uint32_t *out)
{
   if (slot >= I->nr_srcs)
      return false;
   struct a9_src s = a9_src_at(I, slot);
   if (s.kind == A9_LOC_IMM) {
      *out = s.value;
      return true;
   }
   if (s.kind == A9_LOC_UNIFORM) {
      if (constants && s.value >= constants->base &&
          s.value < constants->base + constants->count) {
         *out = constants->values[s.value - constants->base];
         return true;
      }
      return false;
   }
   if (a9_src_is_ssa(s) && s.value < value_count) {
      const struct agx_apple9_vir_instr *D = defs[s.value];
      if (D && D->op == AGX_APPLE9_VIR_IMM) {
         *out = D->immediate;
         return true;
      }
   }
   return false;
}

static bool
source_is_constant(struct agx_apple9_vir_instr *const *defs,
                   unsigned value_count,
                   const struct agx_apple9_uniform_constants *constants,
                   const struct agx_apple9_vir_instr *I, unsigned slot,
                   uint32_t value)
{
   uint32_t c = 0;
   return source_constant_u32(defs, value_count, constants, I, slot, &c) &&
          c == value;
}

/* Whether operand `slot` of `R` reads only bits [15:0] natively (without
 * needing a `.half` source modifier). */
static bool
reader_only_uses_lo16(struct agx_apple9_vir_instr *const *defs,
                      unsigned value_count,
                      const struct agx_apple9_uniform_constants *constants,
                      const struct agx_apple9_vir_instr *R, unsigned slot)
{
   struct a9_src s = a9_src_at(R, slot);
   if (s.hi)
      return false;
   if (s.half)
      return true;
   if (R->op == AGX_APPLE9_VIR_HMUL_MIXED)
      return slot == 1;
   if (agx_apple9_vir_opcode_has_prop((enum agx_apple9_vir_opcode)R->op,
                                      AGX_APPLE9_VIR_PROP_HALF_OP))
      return true;
   switch (R->op) {
   case AGX_APPLE9_VIR_BF2_PART:
   case AGX_APPLE9_VIR_BFFMA_PART:
   case AGX_APPLE9_VIR_U16_2F16:
   case AGX_APPLE9_VIR_I16_2F16:
      return true;
   case AGX_APPLE9_VIR_PACK_2X16:
      return slot < 2;
   case AGX_APPLE9_VIR_ZERO_HI16:
      return R->immediate == 0;
   case AGX_APPLE9_VIR_FSAT:
      return R->half_op;
   case AGX_APPLE9_VIR_PREDICATE_COMPARE:
      return R->half_op && slot < 2;
   case AGX_APPLE9_VIR_SELECT:
      return (R->half_op && slot < 2) || (R->dst.half && slot >= 2 && slot < 4);
   case AGX_APPLE9_VIR_IADD:
   case AGX_APPLE9_VIR_ISUB:
      return R->dst.half && !R->saturate && !R->immediate && slot < 2;
   case AGX_APPLE9_VIR_IANDN:
   case AGX_APPLE9_VIR_IOR:
   case AGX_APPLE9_VIR_IXOR:
      return R->dst.half && slot < 2;
   case AGX_APPLE9_VIR_SUBGROUP_REDUCE:
      return (R->immediate & AGX_APPLE9_SUBGROUP_REDUCE_16BIT) != 0;
   case AGX_APPLE9_VIR_DEVICE_STORE:
      return slot == 0 && (R->u.mem.bits == 8 || R->u.mem.bits == 16) &&
             R->u.mem.components == 1;
   case AGX_APPLE9_VIR_SHARED_STORE:
   case AGX_APPLE9_VIR_PRIVATE_STORE:
      return slot == 0 && (R->u.mem.bits == 8 || R->u.mem.bits == 16) &&
             R->u.mem.components <= 1;
   case AGX_APPLE9_VIR_LOCAL_STORE:
      return slot == 0 && (R->u.mem.bits == 8 || R->u.mem.bits == 16);
   case AGX_APPLE9_VIR_UNPACK_HALF:
      return R->immediate == 0;
   case AGX_APPLE9_VIR_HALF_CONV:
      return (R->immediate & AGX_APPLE9_HALF_CONV_WIDEN) &&
             !(R->immediate & AGX_APPLE9_HALF_CONV_SRC_HI);
   case AGX_APPLE9_VIR_ISHL:
      if (R->nr_srcs == 1) {
         unsigned shift = R->immediate & 31u;
         unsigned width = R->immediate >> AGX_APPLE9_SHIFT_WIDTH_SHIFT;
         return shift >= 16u || (width > 0 && width <= 16u);
      }
      return false;
   case AGX_APPLE9_VIR_IAND:
      if (R->dst.half && slot < 2)
         return true;
      if (R->nr_srcs == 2 && slot < 2) {
         uint32_t mask = 0;
         return source_constant_u32(defs, value_count, constants, R, 1u - slot,
                                    &mask) &&
                (mask & 0xffff0000u) == 0;
      }
      return false;
   default:
      return false;
   }
}

/* Whether operand `slot` of `R` natively reads a 16-bit half-register and can
 * directly encode `.hi = 1` (eliminating `USHR(x, 16)` / `unpack_32_2x16_split_y`). */
static bool
reader_accepts_native_hi16(const struct agx_apple9_vir_instr *R, unsigned slot)
{
   struct a9_src s = a9_src_at(R, slot);
   if (s.hi || s.half)
      return false;
   switch (R->op) {
   case AGX_APPLE9_VIR_PACK_2X16:
      return slot < 2;
   case AGX_APPLE9_VIR_HADD:
   case AGX_APPLE9_VIR_HSUB:
   case AGX_APPLE9_VIR_HMUL:
   case AGX_APPLE9_VIR_HFMA:
   case AGX_APPLE9_VIR_HMIN:
   case AGX_APPLE9_VIR_HMAX:
      return true;
   case AGX_APPLE9_VIR_HMUL_MIXED:
      return slot == 1;
   case AGX_APPLE9_VIR_HRCP:
   case AGX_APPLE9_VIR_HRSQ:
   case AGX_APPLE9_VIR_HSQRT_FACTOR:
   case AGX_APPLE9_VIR_HEXP2:
   case AGX_APPLE9_VIR_HLOG2:
   case AGX_APPLE9_VIR_HFLOOR:
   case AGX_APPLE9_VIR_HCEIL:
   case AGX_APPLE9_VIR_HTRUNC:
   case AGX_APPLE9_VIR_HROUND_EVEN:
   case AGX_APPLE9_VIR_HRCP_F32:
      return slot == 0;
   case AGX_APPLE9_VIR_FSAT:
      return slot == 0 && R->half_op && !s.abs && !s.neg;
   case AGX_APPLE9_VIR_U16_2F16:
   case AGX_APPLE9_VIR_I16_2F16:
      return slot == 0;
   case AGX_APPLE9_VIR_UNPACK_HALF:
      return slot == 0 && R->immediate == 0;
   case AGX_APPLE9_VIR_HALF_CONV:
      return slot == 0 && (R->immediate & AGX_APPLE9_HALF_CONV_WIDEN) &&
             !(R->immediate & (AGX_APPLE9_HALF_CONV_BFLOAT |
                               AGX_APPLE9_HALF_CONV_SRC_HI));
   case AGX_APPLE9_VIR_PREDICATE_COMPARE:
      return slot < 2 && R->half_op;
   case AGX_APPLE9_VIR_SELECT:
      if (slot < 2)
         return R->half_op && !s.abs && !s.neg;
      if (slot < 4)
         return R->dst.half;
      return false;
   case AGX_APPLE9_VIR_IAND:
   case AGX_APPLE9_VIR_IANDN:
   case AGX_APPLE9_VIR_IOR:
   case AGX_APPLE9_VIR_IXOR:
      return slot < 2 && R->dst.half && !a9_dst_is_pub(R->dst) &&
             R->nr_srcs == 2 && R->srcs[0].kind != A9_LOC_UNIFORM &&
             R->srcs[1].kind != A9_LOC_UNIFORM;
   case AGX_APPLE9_VIR_DEVICE_STORE:
   case AGX_APPLE9_VIR_SHARED_STORE:
      return slot == 0 && R->u.mem.bits == 16 && R->u.mem.components == 1;
   case AGX_APPLE9_VIR_LOCAL_STORE:
      return slot == 0 && R->u.mem.bits == 16;
   default:
      return false;
   }
}

/* Recognize a 16-bit extract or extension of a 32-bit register x: x & 0xffff,
 * x >> 16 (logical or arithmetic), and (x << 16) >> 16 written as a shift or
 * a multiply by 0x10000. */
static bool
half_extract(struct agx_apple9_vir_instr *const *defs, unsigned value_count,
             const struct agx_apple9_uniform_constants *constants,
             const struct agx_apple9_vir_instr *D, uint32_t *x, bool *hi,
             bool *sext)
{
   if (!D || D->dst.comps != 1 || D->saturate)
      return false;
   if (D->op == AGX_APPLE9_VIR_UNPACK_HALF && D->nr_srcs == 1 &&
       a9_src_is_ssa(D->srcs[0]) && D->immediate <= 1 &&
       !(D->immediate && D->srcs[0].hi)) {
      *x = D->srcs[0].value;
      *hi = D->immediate || D->srcs[0].hi;
      *sext = false;
      return true;
   }
   if (D->op == AGX_APPLE9_VIR_IAND && !a9_dst_is_pub(D->dst) &&
       D->nr_srcs == 2 && !D->srcs[0].half && !D->srcs[1].half) {
      for (unsigned s = 0; s < 2; ++s) {
         if (!source_is_constant(defs, value_count, constants, D, s, 0xffff))
            continue;
         if (!a9_src_is_ssa(D->srcs[1 - s]))
            continue;
         *x = D->srcs[1 - s].value;
         *hi = false;
         *sext = false;
         return true;
      }
      return false;
   }
   const bool shift = D->op == AGX_APPLE9_VIR_USHR || D->op == AGX_APPLE9_VIR_ISHR;
   if (!shift || D->nr_srcs != 1 || !a9_src_is_ssa(D->srcs[0]) ||
       D->srcs[0].half || D->immediate != 16)
      return false;
   const struct agx_apple9_vir_instr *Y =
      D->srcs[0].value < value_count ? defs[D->srcs[0].value] : NULL;
   if (D->op == AGX_APPLE9_VIR_ISHR && Y && Y->dst.comps == 1 &&
       (Y->op == AGX_APPLE9_VIR_ISHL || Y->op == AGX_APPLE9_VIR_IMAD) &&
       Y->nr_srcs <= A9_INLINE_SRCS) {
      bool y_ok = true;
      for (unsigned s = 0; s < Y->nr_srcs; ++s) {
         if (Y->srcs[s].half || Y->srcs[s].kind == A9_LOC_UNIFORM)
            y_ok = false;
      }
      if (y_ok && Y->op == AGX_APPLE9_VIR_ISHL && Y->nr_srcs == 1 &&
          a9_src_is_ssa(Y->srcs[0]) && Y->immediate == 16) {
         *x = Y->srcs[0].value;
         *hi = false;
         *sext = true;
         return true;
      }
      if (y_ok && Y->op == AGX_APPLE9_VIR_IMAD && !Y->immediate &&
          Y->nr_srcs == 3 &&
          source_is_constant(defs, value_count, constants, Y, 2, 0)) {
         for (unsigned s = 0; s < 2; ++s) {
            if (!a9_src_is_ssa(Y->srcs[1 - s]) ||
                !source_is_constant(defs, value_count, constants, Y, s, 0x10000))
               continue;
            *x = Y->srcs[1 - s].value;
            *hi = false;
            *sext = true;
            return true;
         }
      }
   }
   *x = D->srcs[0].value;
   *hi = true;
   *sext = D->op == AGX_APPLE9_VIR_ISHR;
   return true;
}

struct half_use_node {
   struct agx_apple9_vir_instr *instruction;
   uint32_t source;
   uint32_t next;
};

/* Integer add/subtract and multiply-add read 16-bit halves of a register
 * directly, zero- or sign-extended (Metal's encodings of our own kernels).
 * Fold a recognized extract into every reader when all of them can take
 * it, so the extract and its mask constant disappear without extending any
 * other register's lifetime. Uses O(1) tail-appended local use chains so
 * rewriting many readers of the same base register stays linear. */
static bool
fold_half_sources(struct agx_apple9_vir_program *p,
                  const struct agx_apple9_uniform_constants *constants)
{
   bool has_candidate = false;
   unsigned total_uses = 0;
   agx_apple9_foreach_instr_global(p, _b, I) {
      total_uses += I->nr_srcs;
      if (I->op == AGX_APPLE9_VIR_UNPACK_HALF ||
          I->op == AGX_APPLE9_VIR_ZERO_HI16 ||
          I->op == AGX_APPLE9_VIR_IAND ||
          I->op == AGX_APPLE9_VIR_USHR ||
          I->op == AGX_APPLE9_VIR_ISHR)
         has_candidate = true;
   }
   if (!has_candidate || !total_uses)
      return true;

   const unsigned vcount = p->value_count;
   struct agx_apple9_vir_instr **defs = calloc(vcount, sizeof(*defs));
   uint32_t *use_head = malloc(vcount * sizeof(*use_head));
   uint32_t *use_tail = malloc(vcount * sizeof(*use_tail));
   struct half_use_node *nodes = malloc(total_uses * sizeof(*nodes));
   bool ok = defs && use_head && use_tail && nodes;
   if (!ok)
      goto cleanup;

   memset(use_head, 0xff, vcount * sizeof(*use_head));
   memset(use_tail, 0xff, vcount * sizeof(*use_tail));

   unsigned next_node = 0;
   agx_apple9_foreach_instr_global(p, _b, I) {
      if (a9_dst_is_ssa(I->dst)) {
         for (unsigned c = 0; c < I->dst.comps; ++c) {
            if (I->dst.value + c < vcount)
               defs[I->dst.value + c] = I;
         }
      }
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(I, s);
         if (!a9_src_is_ssa(src) || src.value >= vcount)
            continue;
         uint32_t v = src.value;
         uint32_t idx = next_node++;
         nodes[idx] = (struct half_use_node){
            .instruction = I,
            .source = s,
            .next = UINT32_MAX,
         };
         if (use_tail[v] == UINT32_MAX)
            use_head[v] = idx;
         else
            nodes[use_tail[v]].next = idx;
         use_tail[v] = idx;
      }
   }

   const bool apple10 = p->arch == AGX_ARCH_APPLE10;
   bool modified = false;
   agx_apple9_foreach_instr_global(p, _b, D) {
      if (D->op == AGX_APPLE9_VIR_ZERO_HI16 && D->immediate == 0 &&
          a9_dst_is_ssa(D->dst) &&
          D->dst.comps == 1 && D->dst.value < vcount &&
          D->nr_srcs == 1 && a9_src_is_ssa(D->srcs[0]) &&
          D->srcs[0].value < vcount && use_head[D->dst.value] != UINT32_MAX) {
         const uint32_t x = D->srcs[0].value;
         const bool x_same_block =
            defs[x] && agx_apple9_instr_block(defs[x]) == agx_apple9_instr_block(D);
         bool all = true;
         for (uint32_t u = use_head[D->dst.value]; u != UINT32_MAX && all;
              u = nodes[u].next) {
            struct agx_apple9_vir_instr *R = nodes[u].instruction;
            const unsigned slot = nodes[u].source;
            if (!x_same_block &&
                agx_apple9_instr_block(R) != agx_apple9_instr_block(D)) {
               all = false;
               break;
            }
            if (reader_only_uses_lo16(defs, vcount, constants, R, slot))
               continue;
            const struct agx_apple9_vir_opcode_info *r_info =
               agx_apple9_vir_opcode_info(R->op);
            bool a10_ok = !apple10 ||
                          !(R->op == AGX_APPLE9_VIR_SELECT && !R->half_op);
            all = slot < 4 && r_info && !a9_dst_is_pub(R->dst) && a10_ok &&
                  (r_info->props & AGX_APPLE9_VIR_PROP_INT_HALF_SRC) &&
                  !R->saturate && !R->immediate &&
                  (r_info->half_src_mask & BITFIELD_BIT(slot)) &&
                  !a9_src_at(R, slot).half;
         }
         if (all) {
            modified = true;
            uint32_t cur = use_head[D->dst.value];
            use_head[D->dst.value] = UINT32_MAX;
            use_tail[D->dst.value] = UINT32_MAX;
            while (cur != UINT32_MAX) {
               uint32_t next = nodes[cur].next;
               struct agx_apple9_vir_instr *R = nodes[cur].instruction;
               unsigned source = nodes[cur].source;
               bool native_lo =
                  reader_only_uses_lo16(defs, vcount, constants, R, source);
               struct a9_src *rs = a9_src_ptr(R, source);
               rs->value = x;
               if (!native_lo)
                  rs->half = true;
               nodes[cur].source = source;
               nodes[cur].next = UINT32_MAX;
               if (use_tail[x] == UINT32_MAX)
                  use_head[x] = cur;
               else
                  nodes[use_tail[x]].next = cur;
               use_tail[x] = cur;
               cur = next;
            }
         }
         continue;
      }
      uint32_t x;
      bool hi, sext;
      if (!a9_dst_is_ssa(D->dst) || D->dst.value >= vcount ||
          !half_extract(defs, vcount, constants, D, &x, &hi, &sext))
         continue;
      if (use_head[D->dst.value] == UINT32_MAX)
         continue;
      const bool fp16 = D->op == AGX_APPLE9_VIR_UNPACK_HALF;
      const bool zext_lo16 = !fp16 && !hi && !sext;
      const bool zext_hi16 = !fp16 && hi && !sext;
      bool all = true;
      for (uint32_t u = use_head[D->dst.value]; u != UINT32_MAX && all;
           u = nodes[u].next) {
         struct agx_apple9_vir_instr *R = nodes[u].instruction;
         const unsigned slot = nodes[u].source;
         if (zext_lo16 &&
             agx_apple9_instr_block(R) == agx_apple9_instr_block(D) &&
             reader_only_uses_lo16(defs, vcount, constants, R, slot))
            continue;
         if (!apple10 && zext_hi16 &&
             agx_apple9_instr_block(R) == agx_apple9_instr_block(D) &&
             reader_accepts_native_hi16(R, slot))
            continue;
         const struct agx_apple9_vir_opcode_info *r_info =
            agx_apple9_vir_opcode_info(R->op);
         bool reader_ok = false;
         if (slot < 4 && r_info && !a9_dst_is_pub(R->dst)) {
            const uint8_t bit = BITFIELD_BIT(slot);
            if (fp16) {
               reader_ok =
                  (r_info->props & AGX_APPLE9_VIR_PROP_FP16_HALF_SRC) &&
                  (r_info->half_src_mask & bit) &&
                  (!hi || (r_info->half_src_hi_mask & bit));
            } else {
               bool a10_ok = !apple10 ||
                             !((R->op == AGX_APPLE9_VIR_IMAD && slot == 2 && sext) ||
                               (R->op == AGX_APPLE9_VIR_ISUB && slot == 0 && sext) ||
                               (R->op == AGX_APPLE9_VIR_SELECT && !R->half_op));
               reader_ok =
                  a10_ok &&
                  (r_info->props & AGX_APPLE9_VIR_PROP_INT_HALF_SRC) &&
                  !R->saturate && !R->immediate &&
                  (r_info->half_src_mask & bit) &&
                  (!hi || (r_info->half_src_hi_mask & bit)) &&
                  (!sext || (r_info->half_src_sext_mask & bit));
            }
         }
         struct a9_src rs = slot < R->nr_srcs ? a9_src_at(R, slot) : a9_src_none();
         bool half_ok = !rs.hi && (!rs.half || (!fp16 && !sext && !rs.sext));
         all = slot < 4 && reader_ok && half_ok &&
               agx_apple9_instr_block(R) == agx_apple9_instr_block(D);
      }
      if (!all)
         continue;

      modified = true;
      uint32_t cur = use_head[D->dst.value];
      use_head[D->dst.value] = UINT32_MAX;
      use_tail[D->dst.value] = UINT32_MAX;
      while (cur != UINT32_MAX) {
         uint32_t next = nodes[cur].next;
         struct agx_apple9_vir_instr *R = nodes[cur].instruction;
         unsigned source = nodes[cur].source;
         bool native_lo = zext_lo16 &&
            reader_only_uses_lo16(defs, vcount, constants, R, source);
         struct a9_src *rs = a9_src_ptr(R, source);
         rs->value = x;
         if (!native_lo) {
            rs->half = true;
            if (hi) rs->hi = true;
            if (sext) rs->sext = true;
         }
         if (x < vcount) {
            nodes[cur].source = source;
            nodes[cur].next = UINT32_MAX;
            if (use_tail[x] == UINT32_MAX)
               use_head[x] = cur;
            else
               nodes[use_tail[x]].next = cur;
            use_tail[x] = cur;
         }
         cur = next;
      }
   }

   if (modified)
      agx_apple9_invalidate_uses(p);

cleanup:
   free(nodes);
   free(use_tail);
   free(use_head);
   free(defs);
   return ok;
}

bool
agx_apple9_optimize_vir_with_constants(
   struct agx_apple9_vir_program *p,
   const struct agx_apple9_uniform_constants *constants)
{
   assert(!p->dependencies_finalized);
   if (!p->value_count)
      return true;

   uint32_t *replacement = MALLOC(p->value_count * sizeof(*replacement));
   uint32_t *values = CALLOC(p->value_count, sizeof(*values));
   bool *constant = CALLOC(p->value_count, sizeof(*constant));
   uint16_t *uniform_word = MALLOC(p->value_count * sizeof(*uniform_word));
   uint32_t *uniform_gen = CALLOC(p->value_count, sizeof(*uniform_gen));
   struct uniform_facts uf = {
      .word = uniform_word,
      .gen = uniform_gen,
      .cur_gen = 1,
      .count = p->value_count,
   };
   struct expression *keys = CALLOC(p->value_count, sizeof(*keys));
   struct agx_apple9_vir_instr **definitions =
      CALLOC(p->value_count, sizeof(*definitions));
   struct hash_table *expressions =
      _mesa_hash_table_create(NULL, expression_hash, expression_equal);
   struct hash_table_u64 *constant_words = NULL;
   bool success = replacement && values && constant && uniform_word && uniform_gen && keys && definitions && expressions;
   if (!success)
      goto cleanup;
   for (unsigned v = 0; v < p->value_count; ++v)
      replacement[v] = v;

   /* Main-program uniforms cannot change. Their SSA imports keep naming
    * the same word across control-flow and active-lane boundaries. Setup
    * programs that write the window retain the local tracking rules. */
   bool uniform_writes = false;
   agx_apple9_foreach_instr_global(p, _b, I)
      uniform_writes |= I->op == AGX_APPLE9_VIR_STORE_UNIFORM;

   const unsigned uniform_count = agx_arch_uniform_word_count(p->arch);
   if (constants && !uniform_writes) {
      constant_words = _mesa_hash_table_u64_create(NULL);
      if (!constant_words) {
         success = false;
         goto cleanup;
      }
      assert(constants->base + constants->count <= uniform_count);
      for (unsigned i = 0; i < constants->count; ++i)
         _mesa_hash_table_u64_insert(constant_words, constants->values[i],
            (void *)(uintptr_t)(constants->base + i + 1));
   }
   agx_apple9_foreach_block(p, block) {
      _mesa_hash_table_clear(expressions, NULL);
      if (uniform_writes)
         uniform_facts_clear(&uf);
      agx_apple9_foreach_instr_in_block(block, I) {
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         struct a9_src *sp = a9_src_ptr(I, s);
         if (a9_src_is_ssa(*sp) && sp->value < p->value_count)
            sp->value = resolve(replacement, sp->value);
      }
      if (I->op == AGX_APPLE9_VIR_STORE_UNIFORM) {
         /* Uniform reads are reusable only while their argument window is
          * unchanged. Setup may publish another value to the same word. */
         _mesa_hash_table_clear(expressions, NULL);
         uniform_facts_clear(&uf);
      } else if (agx_apple9_vir_opcode_has_prop(I->op,
                                                AGX_APPLE9_VIR_PROP_OPT_BARRIER)) {
         /* A synthetic mask transition may share a logical block. Values
          * produced under its old active lanes need not cover the new ones. */
         _mesa_hash_table_clear(expressions, NULL);
         if (uniform_writes)
            uniform_facts_clear(&uf);
      }
      const bool pure_alu = agx_apple9_instr_is_pure_alu(I);
      if (!pure_alu && !apple9_instr_is_cse_eligible(I)) {
         if (I->op == AGX_APPLE9_VIR_COLLECT && a9_dst_valid(I->dst)) {
            for (unsigned c = 0; c < I->dst.comps; ++c)
               definitions[I->dst.value + c] = I;
         }
         /* A predicate has no SSA destination and cannot be CSE'd as an ALU
          * value, but its explicit operands may still read uniforms. */
         if (I->op == AGX_APPLE9_VIR_PREDICATE_COMPARE) {
            inline_compare_literal(I, p->arch, constant, values);
            inline_alu_sources(I, p->arch, &uf, constant, values);
         }
         if (p->arch != AGX_ARCH_APPLE10)
            inline_texture_image_uniforms(I, definitions, &uf, constant,
                                          values, uniform_writes ? NULL : constants);
         drop_zero_load_index(I, constant, values);
         continue;
      }
      if (pure_alu) {
         fold_integer(I, constant, values);
         fold_iadd_shift(I, definitions);
         fold_select_xor(I, definitions, constant, values, uniform_writes);
         select_float_sources(I, p->arch, definitions, constant, values,
                              uniform_writes ? NULL : constants);
         inline_integer_immediates(I, p->arch, constant, values);
         inline_compare_literal(I, p->arch, constant, values);
         inline_alu_sources(I, p->arch, &uf, constant, values);
      }
      for (unsigned c = 0; c < I->dst.comps; ++c)
         definitions[I->dst.value + c] = I;
      if (I->op == AGX_APPLE9_VIR_IMM) {
         constant[I->dst.value] = true;
         values[I->dst.value] = I->immediate;
         if (constant_words) {
            uint16_t cw = (uintptr_t)_mesa_hash_table_u64_search(
               constant_words, I->immediate);
            if (cw)
               uniform_facts_set(&uf, I->dst.value, cw);
         }
      }
      if (I->op == AGX_APPLE9_VIR_IOR_UNIFORM &&
          I->immediate < uniform_count &&
          (I->nr_srcs == 0 ||
           (I->nr_srcs == 1 && a9_src_is_ssa(I->srcs[0]) &&
            constant[I->srcs[0].value] && !values[I->srcs[0].value])))
         uniform_facts_set(&uf, I->dst.value, I->immediate + 1);
      struct expression *key = &keys[I->dst.value];
      *key = (struct expression){
         .op = I->op,
         .immediate = I->immediate, .nr_srcs = I->nr_srcs,
         .components = I->dst.comps,
         .saturate = I->saturate,
         .select_float_immediates = I->select_float_immediates,
         .half_op = I->half_op,
         .dst_half = I->dst.half,
         .dest_is_pub = a9_dst_is_pub(I->dst),
      };
      assert(I->nr_srcs <= AGX_APPLE9_MAX_VIR_SRCS);
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(I, s);
         src.kill = 0;
         src.retain = 0;
         src.cache = 0;
         src.abi_reg = 0;
         src._pad1 = 0;
         key->srcs[s] = src;
      }
      struct hash_entry *entry = _mesa_hash_table_search(expressions, key);
      if (entry) {
         struct agx_apple9_vir_instr *previous = entry->data;
         for (unsigned c = 0; c < I->dst.comps; ++c)
            replacement[I->dst.value + c] = previous->dst.value + c;
      } else if (!_mesa_hash_table_insert(expressions, key, I)) {
         success = false;
         goto cleanup;
      }
      }
   }

   /* Backedge phi uses can precede their definition in layout order.
    * Rewrite the complete use set once after collecting all replacements.
    * Shared DCE removes the now-unused definitions before allocation. */
   agx_apple9_foreach_instr_global(p, _b, I) {
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         struct a9_src *sp = a9_src_ptr(I, s);
         if (a9_src_is_ssa(*sp) && sp->value < p->value_count)
            sp->value = resolve(replacement, sp->value);
      }
   }
   success = fold_saturate(p, replacement) &&
             (!uniform_writes || fold_uniform_stores(p)) &&
             fold_half_sources(p, constants);

cleanup:
   if (constant_words)
      _mesa_hash_table_u64_destroy(constant_words);
   free(uniform_gen);
   free(uniform_word);
   agx_apple9_invalidate_uses(p);
   if (expressions)
      _mesa_hash_table_destroy(expressions, NULL);
   free(keys);
   free(definitions);
   free(constant);
   free(values);
   free(replacement);
   return success;
}
