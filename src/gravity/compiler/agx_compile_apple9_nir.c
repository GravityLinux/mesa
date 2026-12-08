/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_compile_apple9_internal.h"
#include "gravity/debug.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include <stdlib.h>
#include <string.h>

static bool
apple9_trivial_zero(nir_scalar scalar)
{
   for (unsigned iteration = 0; iteration < 32; ++iteration) {
      scalar = nir_scalar_chase_movs(scalar);
      if (nir_scalar_is_const(scalar))
         return nir_scalar_as_uint(scalar) == 0;
      if (nir_def_instr_type(scalar.def) != nir_instr_type_alu)
         return false;

      nir_op op = nir_scalar_alu_op(scalar);
      if (op == nir_op_vec2 || op == nir_op_vec3 || op == nir_op_vec4) {
         scalar = nir_scalar_chase_alu_src(scalar, scalar.comp);
         continue;
      }
      if (op != nir_op_iadd)
         return false;

      /* A sum is trivially zero only if both terms are. Test a constant term
       * first so ordinary address chains stop at their displacement. */
      nir_scalar left = nir_scalar_chase_movs(nir_scalar_chase_alu_src(scalar, 0));
      nir_scalar right = nir_scalar_chase_movs(nir_scalar_chase_alu_src(scalar, 1));
      if (nir_scalar_is_const(left) && nir_scalar_as_uint(left) != 0)
         return false;
      if (nir_scalar_is_const(right) && nir_scalar_as_uint(right) != 0)
         return false;
      if (!apple9_trivial_zero(left))
         return false;
      scalar = right;
   }
   return false;
}

nir_scalar
apple9_chase_trivial(nir_scalar scalar)
{
   for (unsigned iteration = 0; iteration < 32; ++iteration) {
      scalar = nir_scalar_chase_movs(scalar);
      if (nir_def_instr_type(scalar.def) != nir_instr_type_alu)
         return scalar;

      nir_op op = nir_scalar_alu_op(scalar);
      if (op == nir_op_vec2 || op == nir_op_vec3 || op == nir_op_vec4) {
         scalar = nir_scalar_chase_alu_src(scalar, scalar.comp);
         continue;
      }

      /* Only an addition with a term that reduces to zero is peeled; the
       * other term is chased further. Deciding that needs a zero test, not
       * a full chase of both terms. */
      if (op == nir_op_iadd) {
         nir_scalar left = nir_scalar_chase_alu_src(scalar, 0);
         nir_scalar right = nir_scalar_chase_alu_src(scalar, 1);
         if (apple9_trivial_zero(left)) {
            scalar = right;
            continue;
         }
         if (apple9_trivial_zero(right)) {
            scalar = left;
            continue;
         }
      }

      return scalar;
   }

   return scalar;
}


bool
apple9_const_u32(nir_scalar scalar, uint32_t *value)
{
   scalar = apple9_chase_trivial(scalar);
   if (!nir_scalar_is_const(scalar) || scalar.def->bit_size != 32)
      return false;

   *value = nir_scalar_as_uint(scalar);
   return true;
}

/* Native vectors need element alignment, independently of the index scale.
 * NIR still owns partial-store splitting, exact access extents and aliasing. */
static nir_mem_access_size_align
apple9_memory_format(nir_intrinsic_op op, uint8_t bytes, uint8_t bit_size,
                     uint32_t align_mul, uint32_t align_offset,
                     bool offset_is_const, enum gl_access_qualifier access,
                     const void *data)
{
   unsigned alignment = nir_combined_align(align_mul, align_offset);
   /* 64-bit data, such as a descriptor's pointer, moves as dword tuples so
    * both halves arrive in one register pair. */
   const bool dwords = bit_size == 32 || bit_size == 64;
   if (op == nir_intrinsic_load_scratch || op == nir_intrinsic_store_scratch) {
      if (dwords && alignment >= 16 && bytes >= 16)
         return (nir_mem_access_size_align){.num_components = 4, .bit_size = 32,
            .align = 16, .shift = nir_mem_access_shift_method_scalar};
      if (dwords && alignment >= 4 && bytes >= 12)
         return (nir_mem_access_size_align){.num_components = 3, .bit_size = 32,
            .align = 4, .shift = nir_mem_access_shift_method_scalar};
      if (dwords && alignment >= 8 && bytes >= 8)
         return (nir_mem_access_size_align){.num_components = 2, .bit_size = 32,
            .align = 8, .shift = nir_mem_access_shift_method_scalar};
      if (dwords && alignment >= 4 && bytes >= 4)
         return (nir_mem_access_size_align){.num_components = 1, .bit_size = 32,
            .align = 4, .shift = nir_mem_access_shift_method_scalar};
      unsigned size = MIN2(MIN2(alignment, bytes), 4);
      size = 1u << util_logbase2(size);
      return (nir_mem_access_size_align){.num_components = 1, .bit_size = size * 8,
         .align = size, .shift = nir_mem_access_shift_method_scalar};
   }
   if (dwords && alignment >= 4 && bytes >= 12)
      return (nir_mem_access_size_align){.num_components = MIN2(bytes / 4, 4),
                                         .bit_size = 32, .align = 4};
   if (dwords && alignment >= 4 && bytes >= 8)
      return (nir_mem_access_size_align){.num_components = 2, .bit_size = 32, .align = 4};
   if (bit_size == 16 && alignment >= 8 && bytes >= 8)
      return (nir_mem_access_size_align){.num_components = 4, .bit_size = 16, .align = 8};
   if (bit_size == 16 && alignment >= 4 && bytes >= 4)
      return (nir_mem_access_size_align){.num_components = 2, .bit_size = 16, .align = 4};
   if (bit_size == 32 && bytes >= 4 &&
       (op == nir_intrinsic_load_ssbo || op == nir_intrinsic_load_ubo))
      return (nir_mem_access_size_align){.num_components = 1, .bit_size = 32,
                                         .align = 4, .shift = nir_mem_access_shift_method_scalar};
   unsigned size = MIN2(MIN2(alignment, bytes), 4);
   size = 1u << util_logbase2(size);
   return (nir_mem_access_size_align){.num_components = 1, .bit_size = size * 8,
                                      .align = size};
}

/* Mesa's generic pack lowering leaves these scalar split operations for
 * backends with native halfword packing. Apple9 represents narrow integer
 * values in ordinary 32-bit GPRs, so expand the residual operations. */
static bool
apple9_lower_memory_pack(nir_builder *b, nir_alu_instr *alu, void *data)
{
   nir_def *value;
   b->cursor = nir_before_instr(&alu->instr);
   switch (alu->op) {
   case nir_op_bit_count:
   case nir_op_ufind_msb:
   case nir_op_bitfield_reverse: {
      nir_def *source = nir_ssa_for_alu_src(b, alu, 0);
      if (source->bit_size >= 32)
         return false;
      /* A narrow SSA value need not define its containing GPR's high bits.
       * Extend before counting/scanning; reversal also removes those zeros
       * from the result. 64-bit variants use common pair lowering. */
      value = nir_build_alu(b, alu->op, nir_u2u32(b, source), NULL, NULL, NULL);
      if (alu->op == nir_op_bitfield_reverse)
         value = nir_ushr_imm(b, value, 32 - source->bit_size);
      value = nir_u2uN(b, value, alu->def.bit_size);
      break;
   }
   case nir_op_b2f16:
      value = nir_bcsel(b, nir_ssa_for_alu_src(b, alu, 0),
                        nir_imm_float16(b, 1.0f), nir_imm_float16(b, 0.0f));
      break;
   case nir_op_b2b32:
      /* Boolean values in memory use all bits set for true. Boolean SSA
       * values in this backend use one, so make the conversion explicit. */
      value = nir_i2iN(b, nir_ineg(b, nir_b2i32(b, nir_ssa_for_alu_src(b, alu, 0))),
                       alu->def.bit_size);
      break;
   case nir_op_uadd_sat: {
      /* 32-bit saturating addition uses the native saturating integer add. */
      if (alu->def.bit_size == 32)
         return false;
      /* Keep the carry test in the narrow operand's width. */
      nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *c = nir_ssa_for_alu_src(b, alu, 1);
      nir_def *sum = nir_iadd(b, a, c);
      value = nir_bcsel(b, nir_ult(b, sum, a),
                       nir_imm_intN_t(b, -1, sum->bit_size), sum);
      break;
   }
   case nir_op_usub_sat: {
      if (alu->def.bit_size == 32)
         return false;
      nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *c = nir_ssa_for_alu_src(b, alu, 1);
      value = nir_isub(b, nir_umax(b, a, c), c);
      break;
   }
   case nir_op_iadd_sat:
   case nir_op_isub_sat: {
      if (alu->def.bit_size == 32)
         return false;
      /* Signed overflow flips the result's sign away from the operands'.
       * Saturate toward the first operand's sign. */
      nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *c = nir_ssa_for_alu_src(b, alu, 1);
      const unsigned bits = a->bit_size;
      bool add = alu->op == nir_op_iadd_sat;
      nir_def *result = add ? nir_iadd(b, a, c) : nir_isub(b, a, c);
      nir_def *overflow = add
         ? nir_iand(b, nir_ixor(b, result, a), nir_ixor(b, result, c))
         : nir_iand(b, nir_ixor(b, a, c), nir_ixor(b, a, result));
      nir_def *limit = nir_ixor(b, nir_ishr_imm(b, a, bits - 1),
                                nir_imm_intN_t(b, u_intN_max(bits), bits));
      value = nir_bcsel(b, nir_ilt_imm(b, overflow, 0), limit, result);
      break;
   }
   case nir_op_extract_u8:
   case nir_op_extract_i8:
   case nir_op_extract_u16:
   case nir_op_extract_i16: {
      unsigned width = (alu->op == nir_op_extract_u8 || alu->op == nir_op_extract_i8) ? 8 : 16;
      bool is_signed = alu->op == nir_op_extract_i8 || alu->op == nir_op_extract_i16;
      nir_def *source = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *index = nir_ssa_for_alu_src(b, alu, 1);
      if (source->bit_size != 32 || alu->def.bit_size != 32)
         return false;
      nir_def *shift = nir_imul_imm(b, index, width);
      value = is_signed
         ? nir_ishr_imm(b, nir_ishl(b, source,
              nir_isub(b, nir_imm_int(b, 32 - width), shift)), 32 - width)
         : nir_iand_imm(b, nir_ushr(b, source, shift), BITFIELD_MASK(width));
      break;
   }
   case nir_op_pack_32_2x16_split: {
      /* Fold identity split repack `pack_32_2x16_split(lo16(w), hi16(w)) -> w`. */
      if (alu->def.num_components == 1) {
         nir_scalar lo = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
         nir_scalar hi = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
         nir_scalar lo_word = {0}, hi_word = {0};
         bool lo_ok = false, hi_ok = false;
         if (nir_scalar_is_alu(lo)) {
            nir_op lo_op = nir_scalar_alu_op(lo);
            if (lo_op == nir_op_unpack_32_2x16_split_x ||
                lo_op == nir_op_u2u16 || lo_op == nir_op_i2i16) {
               lo_word = nir_scalar_chase_movs(nir_scalar_chase_alu_src(lo, 0));
               lo_ok = lo_word.def->bit_size == 32;
            }
         }
         if (lo_ok && nir_scalar_is_alu(hi)) {
            nir_op hi_op = nir_scalar_alu_op(hi);
            if (hi_op == nir_op_unpack_32_2x16_split_y) {
               hi_word = nir_scalar_chase_movs(nir_scalar_chase_alu_src(hi, 0));
               hi_ok = hi_word.def->bit_size == 32;
            } else if (hi_op == nir_op_u2u16 || hi_op == nir_op_i2i16) {
               nir_scalar inner =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(hi, 0));
               if (nir_scalar_is_alu(inner) &&
                   (nir_scalar_alu_op(inner) == nir_op_ushr ||
                    nir_scalar_alu_op(inner) == nir_op_ishr)) {
                  nir_scalar sh = nir_scalar_chase_alu_src(inner, 1);
                  if (nir_scalar_is_const(sh) && nir_scalar_as_uint(sh) == 16) {
                     hi_word = nir_scalar_chase_movs(
                        nir_scalar_chase_alu_src(inner, 0));
                     hi_ok = hi_word.def->bit_size == 32;
                  }
               }
            }
         }
         if (lo_ok && hi_ok && nir_scalar_equal(lo_word, hi_word)) {
            value = nir_mov_scalar(b, lo_word);
            break;
         }
      }
      value = nir_ior(b, nir_u2u32(b, nir_ssa_for_alu_src(b, alu, 0)),
                        nir_ishl_imm(b, nir_u2u32(b, nir_ssa_for_alu_src(b, alu, 1)), 16));
      break;
   }
   case nir_op_unpack_32_2x16_split_x:
      value = nir_u2u16(b, nir_ssa_for_alu_src(b, alu, 0));
      break;
   case nir_op_unpack_32_2x16_split_y:
      value = nir_u2u16(b, nir_ushr_imm(b, nir_ssa_for_alu_src(b, alu, 0), 16));
      break;
   default:
      return false;
   }
   nir_def_replace(&alu->def, value);
   return true;
}

/* The IR offset is a wrapping 32-bit byte address. Convert the completed
 * expression to the hardware format's index only after that arithmetic.
 * Access alignment is established by nir_lower_mem_access_bit_sizes. */
bool
apple9_element_index(nir_intrinsic_instr *intr, nir_def *offset,
                     unsigned element_size, unsigned components,
                     nir_scalar *index, unsigned *index_scale, unsigned *index_add)
{
   if (offset->bit_size != 32 || (element_size != 1 && element_size != 2 && element_size != 4))
      return false;
   unsigned stride = components == 1 ? 1 : components == 2 ? 2 : 4;
   unsigned bytes = element_size * stride;
   /* The vector format scales its index by the full padded vector size.
    * Never silently discard low address bits if a later pass changes the
    * alignment established by memory legalization. */
   if (components > 1 && nir_intrinsic_align(intr) < bytes)
      return false;
   nir_builder b = nir_builder_at(nir_before_instr(&intr->instr));
   nir_scalar scalar = apple9_chase_trivial(nir_get_scalar(offset, 0));
   uint32_t constant;
   if (components == 1 && apple9_const_u32(scalar, &constant)) {
      if (constant % bytes)
         return false;
      *index = scalar;
      *index_scale = 0;
      *index_add = constant / bytes;
   } else {
      nir_def *element = bytes == 1 ? offset : nir_ushr_imm(&b, offset, util_logbase2(bytes));
      *index = nir_get_scalar(element, 0);
      *index_scale = stride;
      *index_add = 0;
   }
   return true;
}

/* Int64 lowering expands a global address base64 + zext(offset32) into
 *    lo = iadd(base_lo, offset)
 *    hi = iadd(base_hi, b2i32(ult(lo, base_lo)))
 * which equals the pair (base_lo, base_hi) plus the zero-extended offset for
 * either low addend, so any match is exact. Successive constant additions
 * compare each low word with the previous one, while reassociation can fold
 * their constants into a single low addition from the original base:
 *    lo = iadd(base_lo, k2)
 *    hi = iadd(hi1, b2i32(ult(lo, lo1)))
 * where (lo1, hi1) is base64 + k1. This is base64 + k1 + (k2 - k1) with each
 * step zero-extended, so it equals base64 + zext(k2) when k2 >= k1. Recover
 * the base pair and the offset so the offset can use the memory instruction's
 * index; the base then stays a stable pair (a loaded descriptor, or
 * uniforms). */
static bool
apple9_match_global_address(nir_scalar lo, nir_scalar hi, unsigned depth,
                            nir_scalar pair[2], nir_scalar *offset,
                            bool *constant, uint32_t *value)
{
   lo = apple9_chase_trivial(lo);
   hi = apple9_chase_trivial(hi);
   if (!nir_scalar_is_alu(lo) || nir_scalar_alu_op(lo) != nir_op_iadd ||
       !nir_scalar_is_alu(hi) || nir_scalar_alu_op(hi) != nir_op_iadd ||
       lo.def->bit_size != 32 || hi.def->bit_size != 32)
      return false;
   for (unsigned h = 0; h < 2; ++h) {
      nir_scalar carry = nir_scalar_chase_movs(nir_scalar_chase_alu_src(hi, h));
      if (!nir_scalar_is_alu(carry) || nir_scalar_alu_op(carry) != nir_op_b2i32)
         continue;
      nir_scalar cmp = nir_scalar_chase_movs(nir_scalar_chase_alu_src(carry, 0));
      if (!nir_scalar_is_alu(cmp) || nir_scalar_alu_op(cmp) != nir_op_ult ||
          !nir_scalar_equal(apple9_chase_trivial(nir_scalar_chase_alu_src(cmp, 0)), lo))
         continue;
      nir_scalar previous = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cmp, 1));
      nir_scalar previous_hi = nir_scalar_chase_alu_src(hi, 1 - h);
      for (unsigned l = 0; l < 2; ++l) {
         if (!nir_scalar_equal(nir_scalar_chase_movs(nir_scalar_chase_alu_src(lo, l)),
                               previous))
            continue;
         pair[0] = previous;
         pair[1] = previous_hi;
         *offset = nir_scalar_chase_alu_src(lo, 1 - l);
         /* An unsigned sum overflows exactly when it is below either addend,
          * so a carry against the constant addend (as 64-bit add lowering
          * emits for base + zext(k)) equally names the other addend as the
          * base word. Keep the constant as the offset, which the memory
          * instruction encodes directly, and the pointer as the base pair. */
         uint32_t k;
         if (apple9_const_u32(previous, &k) &&
             !apple9_const_u32(*offset, value)) {
            pair[0] = apple9_chase_trivial(*offset);
            *offset = previous;
         }
         *constant = apple9_const_u32(*offset, value);
         return true;
      }

      uint32_t k1, k2 = 0;
      bool inner_constant;
      nir_scalar inner_offset, root = lo;
      if (depth >= 4 ||
          !apple9_match_global_address(previous, previous_hi, depth + 1, pair,
                                       &inner_offset, &inner_constant, &k1) ||
          !inner_constant)
         continue;
      while (nir_scalar_is_alu(root) && nir_scalar_alu_op(root) == nir_op_iadd) {
         uint32_t addend;
         unsigned s = 0;
         while (s < 2 && !apple9_const_u32(nir_scalar_chase_alu_src(root, s), &addend))
            ++s;
         if (s == 2)
            break;
         k2 += addend;
         root = apple9_chase_trivial(nir_scalar_chase_alu_src(root, 1 - s));
      }
      if (nir_scalar_equal(root, apple9_chase_trivial(pair[0])) && k2 >= k1) {
         *constant = true;
         *value = k2;
         return true;
      }
   }
   return false;
}

bool
apple9_split_global_address(nir_builder *b, nir_def *address, nir_def **base,
                            nir_def **offset)
{
   nir_scalar pair[2], scalar;
   bool constant;
   uint32_t value;
   if (!apple9_match_global_address(nir_get_scalar(address, 0),
                                    nir_get_scalar(address, 1), 0, pair,
                                    &scalar, &constant, &value))
      return false;
   *base = nir_vec_scalars(b, pair, 2);
   *offset = constant ? nir_imm_int(b, value) : nir_mov_scalar(b, scalar);
   return true;
}

/* Conservative lower bounds for unsigned expressions. These establish when
 * a negative displacement cannot underflow before widening the address. */
static uint32_t
apple9_address_lower_bound(nir_scalar value)
{
   value = apple9_chase_trivial(value);
   uint32_t constant;
   if (apple9_const_u32(value, &constant))
      return constant;
   if (!nir_scalar_is_alu(value) ||
       (nir_scalar_alu_op(value) != nir_op_ior &&
        nir_scalar_alu_op(value) != nir_op_umax))
      return 0;
   uint32_t minimum = 0;
   for (unsigned s = 0; s < 2; ++s)
      if (apple9_const_u32(nir_scalar_chase_alu_src(value, s), &constant))
         minimum = MAX2(minimum, constant);
   return minimum;
}

static uint32_t
apple9_address_upper_bound(nir_shader *nir, struct hash_table *bounds, nir_scalar value)
{
   uint32_t maximum = nir_unsigned_upper_bound(nir, bounds, value);
   if (nir_scalar_is_alu(value) && nir_scalar_alu_op(value) == nir_op_iadd) {
      for (unsigned s = 0; s < 2; ++s) {
         uint32_t constant;
         nir_scalar other = apple9_chase_trivial(nir_scalar_chase_alu_src(value, 1 - s));
         if (apple9_const_u32(nir_scalar_chase_alu_src(value, s), &constant) &&
             (int32_t)constant < 0 &&
             apple9_address_lower_bound(other) >= -(int64_t)(int32_t)constant) {
            maximum = MIN2(maximum, nir_unsigned_upper_bound(nir, bounds, other) + constant);
         }
      }
   }
   return maximum;
}

/* Extract only address arithmetic whose 32-bit wrap semantics are preserved.
 * Unknown sums stay in the GPR; a folded shift masks its input if it can wrap.
 * Reserving the trailing component bytes permits scalar selection from a
 * vector access without changing its original 64-bit component addressing. */
bool
apple9_memory_address(nir_shader *nir, nir_intrinsic_instr *intr, nir_def *offset,
                      unsigned element_size, unsigned components, nir_scalar *index,
                      uint8_t *shift, int16_t *displacement)
{
   if (offset->bit_size != 32 || offset->num_components != 1 ||
       (element_size != 1 && element_size != 2 && element_size != 4))
      return false;
   nir_builder b = nir_builder_at(nir_before_instr(&intr->instr));
   nir_scalar value = apple9_chase_trivial(nir_get_scalar(offset, 0));
   int max_offset = INT16_MAX - (components - 1) * element_size;
   *shift = 0;
   *displacement = 0;
   struct hash_table *bounds = _mesa_pointer_hash_table_create(NULL);
   if (!bounds)
      return false;
   /* GLSL buffer indexing uses amul. It has the same wrapping product
    * semantics as imul; matching both keeps this reachable from API shaders.
    * Peel from the outside in, accumulating scale only while the remaining
    * expression can still be evaluated as a 32-bit value without overflow. */
   for (unsigned depth = 0; depth < 8; ++depth) {
      uint32_t constant;
      if (apple9_const_u32(value, &constant)) {
         int64_t total = *displacement + ((int64_t)constant << *shift);
         if (total <= max_offset) {
            *displacement = total;
            *shift = 0;
            value = nir_get_scalar(nir_imm_int(&b, 0), 0);
         }
         break;
      }
      if (!nir_scalar_is_alu(value))
         break;
      nir_op op = nir_scalar_alu_op(value);
      bool peeled = false;
      if (op == nir_op_iadd) {
         for (unsigned s = 0; s < 2; ++s) {
            nir_scalar term = apple9_chase_trivial(nir_scalar_chase_alu_src(value, s));
            nir_scalar other = apple9_chase_trivial(nir_scalar_chase_alu_src(value, 1 - s));
            if (!apple9_const_u32(term, &constant))
               continue;
            int64_t add = (int32_t)constant;
            int64_t total = *displacement + add * (1u << *shift);
            if (total < INT16_MIN || total > max_offset)
               break;
            bool safe = add >= 0 &&
               (nir_def_as_alu(value.def)->no_unsigned_wrap ||
                !nir_addition_might_overflow(nir, bounds, other, constant));
            if (add < 0 && apple9_address_lower_bound(other) >= -add)
               safe = true;
            if (safe) {
               *displacement = total;
               value = other;
               peeled = true;
            }
            break;
         }
      } else if (op == nir_op_ishl || op == nir_op_imul || op == nir_op_amul) {
         for (unsigned s = 0; s < (op == nir_op_ishl ? 1 : 2); ++s) {
            nir_scalar term = nir_scalar_chase_alu_src(value, op == nir_op_ishl ? 1 : s);
            nir_scalar other = apple9_chase_trivial(nir_scalar_chase_alu_src(value, op == nir_op_ishl ? 0 : 1 - s));
            if (!apple9_const_u32(term, &constant))
               continue;
            unsigned amount = op == nir_op_ishl ? (constant & 31) :
               util_is_power_of_two_nonzero(constant) ? util_logbase2(constant) : 32;
            if (amount + *shift > 4)
               break;
            uint32_t maximum = UINT32_MAX >> amount;
            *shift += amount;
            /* Hardware widens the 32-bit index to 64 bits before shifting, so
             * elide the wrap mask only when the 32-bit operation itself is
             * proven not to wrap (explicit no_unsigned_wrap or range bound). */
            bool nuw = nir_def_as_alu(value.def)->no_unsigned_wrap;
            if (!nuw &&
                apple9_address_upper_bound(nir, bounds, other) > maximum) {
               nir_def *base = nir_channel(&b, other.def, other.comp);
               value = nir_get_scalar(nir_iand_imm(&b, base, maximum), 0);
               /* The mask must apply after the remaining arithmetic. */
            } else {
               value = other;
               peeled = true;
            }
            break;
         }
      }
      if (!peeled)
         break;
   }
   *index = value;
   _mesa_hash_table_destroy(bounds, NULL);
   return true;
}


static bool
apple9_lower_global_address_pair(nir_builder *b, nir_intrinsic_instr *intr,
                                UNUSED void *data)
{
   bool load = intr->intrinsic == nir_intrinsic_load_global ||
               intr->intrinsic == nir_intrinsic_load_global_constant;
   bool store = intr->intrinsic == nir_intrinsic_store_global;
   bool atomic = intr->intrinsic == nir_intrinsic_global_atomic ||
                 intr->intrinsic == nir_intrinsic_global_atomic_swap;
   if (!load && !store && !atomic)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_intrinsic_op op = load ? nir_intrinsic_load_global_2x32
                             : nir_intrinsic_store_global_2x32;
   if (atomic)
      op = intr->intrinsic == nir_intrinsic_global_atomic
              ? nir_intrinsic_global_atomic_2x32
              : nir_intrinsic_global_atomic_swap_2x32;
   nir_intrinsic_instr *repl = nir_intrinsic_instr_create(b->shader, op);
   repl->num_components = intr->num_components;
   nir_intrinsic_copy_const_indices(repl, intr);
   /* Constant memory is not written while the shader runs. The pair form
    * has no constant variant, so carry that as reorderability + non-writeable. */
   if (intr->intrinsic == nir_intrinsic_load_global_constant)
      nir_intrinsic_set_access(repl, nir_intrinsic_access(repl) |
                               ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
   for (unsigned s = 0; s < nir_intrinsic_infos[intr->intrinsic].num_srcs; ++s)
      repl->src[s] = intr->src[s];
   unsigned address_src = store ? 1 : 0;
   repl->src[address_src] = nir_src_for_ssa(
      nir_unpack_64_2x32(b, intr->src[address_src].ssa));
   if (!store)
      nir_def_init(&repl->instr, &repl->def, intr->def.num_components, intr->def.bit_size);
   nir_builder_instr_insert(b, &repl->instr);
   if (!store)
      nir_def_rewrite_uses(&intr->def, &repl->def);
   nir_instr_remove(&intr->instr);
   return true;
}

/* Keep native binary16 arithmetic, comparisons and special functions.
 * Remaining composite math keeps the common FP32 expansion. */
static unsigned
apple9_float_alu_width(const nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return 0;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_ffma_weak:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fsat:
   case nir_op_fsqrt:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_ffloor:
   case nir_op_fceil:
   case nir_op_ftrunc:
   case nir_op_fround_even:
   case nir_op_fabs:
   case nir_op_fneg:
      return 0;
   default:
      break;
   }
   if (alu->def.bit_size == 16 &&
       nir_op_infos[alu->op].output_type == nir_type_float)
      return 32;
   /* Narrow integers occupy 32-bit registers without extension. Operations
    * whose result depends on the undefined high bits run at 32 bits with
    * NIR's sign/zero extension. Moves, selects, conversions and bitwise
    * operations only produce the defined low bits. */
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_vec5:
   case nir_op_vec8:
   case nir_op_vec16:
   case nir_op_bcsel:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_inot:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_ineg:
   case nir_op_ishl:
      return 0;
   default:
      break;
   }
   if (nir_op_infos[alu->op].is_conversion)
      return 0;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      nir_alu_type type = nir_op_infos[alu->op].input_types[i];
      unsigned bits = alu->src[i].src.ssa->bit_size;
      if ((nir_alu_type_get_base_type(type) == nir_type_int ||
           nir_alu_type_get_base_type(type) == nir_type_uint) &&
          bits > 1 && bits < 32)
         return 32;
   }
   return 0;
}

/* Spread each input's low 16 bits into alternating bits of a 32-bit word.
 * Image address calculations use this Morton interleave operation.
 */
static bool
apple9_lower_interleave(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_interleave)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *spread[2];
   static const unsigned shifts[] = {8, 4, 2, 1};
   static const uint32_t masks[] = {0x00ff00ff, 0x0f0f0f0f, 0x33333333, 0x55555555};
   for (unsigned c = 0; c < 2; ++c) {
      spread[c] = nir_iand_imm(b, nir_u2u32(b, nir_ssa_for_alu_src(b, alu, c)), 0xffff);
      for (unsigned i = 0; i < ARRAY_SIZE(shifts); ++i)
         spread[c] = nir_iand_imm(b,
            nir_ior(b, spread[c], nir_ishl_imm(b, spread[c], shifts[i])), masks[i]);
   }
   nir_def_replace(&alu->def,
      nir_ior(b, spread[0], nir_ishl_imm(b, spread[1], 1)));
   return true;
}

static bool
apple9_lower_half_conversion(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_u2f16 && alu->op != nir_op_i2f16)
      return false;
   unsigned bits = alu->src[0].src.ssa->bit_size;
   if (bits != 64 && bits != 1)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *source = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *wide = alu->op == nir_op_u2f16 ? nir_u2f32(b, source)
                                           : nir_i2f32(b, source);
   nir_def_replace(&alu->def, nir_f2f16(b, wide));
   return true;
}

/* Shared memory accesses take a 32-bit byte offset. Algebraic rules can
 * narrow the offset computation when its range is small.
 */
static bool
apple9_widen_shared_offset(nir_builder *b, nir_intrinsic_instr *intr,
                           UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_load_scratch:
   case nir_intrinsic_store_scratch:
      break;
   default:
      return false;
   }
   nir_src *offset = nir_get_io_offset_src(intr);
   if (offset->ssa->bit_size >= 32)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(offset, nir_u2u32(b, offset->ssa));
   return true;
}

static void
apple9_legalize_buffer_accesses(nir_shader *nir)
{
   nir_shader_alu_pass(nir, apple9_lower_interleave,
                       nir_metadata_control_flow, NULL);
   nir_shader_alu_pass(nir, apple9_lower_half_conversion,
                       nir_metadata_control_flow, NULL);
   nir_lower_bit_size(nir, apple9_float_alu_width, NULL);
   /* The shared zero/scratch-page ABI also applies to software geometry.
    * Resolve its pointer intrinsics before splitting 64-bit addresses. */
   agx_nir_lower_sink_address(nir);
   const nir_lower_mem_access_bit_sizes_options memory_options = {
      .modes = nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_mem_global |
               nir_var_mem_constant | nir_var_mem_shared | nir_var_function_temp,
      .callback = apple9_memory_format,
   };
   nir_opt_load_store_update_alignments(nir);
   nir_lower_mem_access_bit_sizes(nir, &memory_options);
   nir_shader_intrinsics_pass(nir, apple9_lower_global_address_pair,
                             nir_metadata_control_flow, NULL);
   /* Memory legalization can create ALU operations after preprocessing.
    * Keep native unary bit operations and normalized conversions for
    * selection while expanding the remaining composite operations. */
   const nir_shader_compiler_options *saved_options = nir->options;
   nir_shader_compiler_options memory_alu_options = *saved_options;
   memory_alu_options.lower_bitfield_extract8 = true;
   memory_alu_options.lower_bitfield_extract16 = true;
   memory_alu_options.lower_bitfield_extract = true;
   memory_alu_options.has_bfe = false;
   memory_alu_options.lower_extract_byte = true;
   memory_alu_options.lower_extract_word = true;
   memory_alu_options.has_pack_32_4x8 = false;
   memory_alu_options.lower_bit_count = false;
   memory_alu_options.lower_ufind_msb = false;
   memory_alu_options.lower_ifind_msb = true;
   memory_alu_options.lower_find_lsb = true;
   memory_alu_options.lower_usub_sat = false;
   memory_alu_options.lower_pack_unorm_2x16 = false;
   memory_alu_options.lower_pack_unorm_4x8 = false;
   memory_alu_options.lower_pack_snorm_2x16 = false;
   memory_alu_options.lower_pack_snorm_4x8 = false;
   memory_alu_options.lower_unpack_unorm_2x16 = false;
   memory_alu_options.lower_unpack_unorm_4x8 = false;
   memory_alu_options.lower_unpack_snorm_2x16 = false;
   memory_alu_options.lower_unpack_snorm_4x8 = false;
   memory_alu_options.lower_int64_options |= nir_lower_iadd64 | nir_lower_bcsel64;
   nir->options = &memory_alu_options;
   nir_lower_int64(nir);
   nir_lower_64bit_phis(nir);
   nir_lower_alu(nir);
   nir_lower_pack(nir);
   nir_shader_alu_pass(nir, apple9_lower_memory_pack, nir_metadata_control_flow, NULL);

   /* Undefined lanes can remain in vectors with partial output write masks.
    * Materialize them consistently before instruction selection. */
   nir_lower_undef_to_zero(nir, NULL);
   /* Format and shader-math lowering can create identical expressions. */
   nir_opt_dce(nir);
   bool progress;
   do {
      progress = nir_opt_constant_folding(nir);
      progress |= nir_opt_copy_prop(nir);
      if (progress)
         nir_opt_dce(nir);
      if (nir_opt_algebraic(nir)) {
         nir_opt_dce(nir);
         progress = true;
      }
      if (nir_opt_cse(nir)) {
         nir_opt_dce(nir);
         progress = true;
      }
   } while (progress);
   /* Algebraic optimization can reform 16-bit packing operations. Lower them
    * again without running the algebraic rules that would recombine them. */
   /* Algebraic rules also narrow comparisons of extended values again, so
    * repeat the width legalization after the last algebraic pass. */
   if (nir_lower_pack(nir) |
       nir_shader_alu_pass(nir, apple9_lower_memory_pack,
                           nir_metadata_control_flow, NULL) |
       nir_lower_bit_size(nir, apple9_float_alu_width, NULL)) {
      nir_opt_constant_folding(nir);
      nir_opt_copy_prop(nir);
      nir_opt_cse(nir);
      nir_opt_dce(nir);
   }
   nir->options = saved_options;
}

/* Lightweight re-legalization after nir_opt_shrink_vectors() in preamble
 * preparation: only re-runs ALU/pack cleanup if shrinking a buffer load
 * reduced its alignment and forced nir_lower_mem_access_bit_sizes() to split
 * an access. */
void
apple9_relegalize_shrunk_buffer_accesses(nir_shader *nir)
{
   const nir_lower_mem_access_bit_sizes_options memory_options = {
      .modes = nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_mem_global |
               nir_var_mem_constant | nir_var_mem_shared | nir_var_function_temp,
      .callback = apple9_memory_format,
   };
   nir_opt_load_store_update_alignments(nir);
   if (!nir_lower_mem_access_bit_sizes(nir, &memory_options))
      return;

   nir_shader_intrinsics_pass(nir, apple9_lower_global_address_pair,
                              nir_metadata_control_flow, NULL);
   const nir_shader_compiler_options *saved_options = nir->options;
   nir_shader_compiler_options memory_alu_options = *saved_options;
   memory_alu_options.lower_bitfield_extract8 = true;
   memory_alu_options.lower_bitfield_extract16 = true;
   memory_alu_options.lower_bitfield_extract = true;
   memory_alu_options.has_bfe = false;
   memory_alu_options.lower_extract_byte = true;
   memory_alu_options.lower_extract_word = true;
   memory_alu_options.has_pack_32_4x8 = false;
   memory_alu_options.lower_bit_count = false;
   memory_alu_options.lower_ufind_msb = false;
   memory_alu_options.lower_ifind_msb = true;
   memory_alu_options.lower_find_lsb = true;
   memory_alu_options.lower_usub_sat = false;
   memory_alu_options.lower_pack_unorm_2x16 = false;
   memory_alu_options.lower_pack_unorm_4x8 = false;
   memory_alu_options.lower_pack_snorm_2x16 = false;
   memory_alu_options.lower_pack_snorm_4x8 = false;
   memory_alu_options.lower_unpack_unorm_2x16 = false;
   memory_alu_options.lower_unpack_unorm_4x8 = false;
   memory_alu_options.lower_unpack_snorm_2x16 = false;
   memory_alu_options.lower_unpack_snorm_4x8 = false;
   memory_alu_options.lower_int64_options |= nir_lower_iadd64 | nir_lower_bcsel64;
   nir->options = &memory_alu_options;
   nir_lower_int64(nir);
   nir_lower_64bit_phis(nir);
   nir_lower_alu(nir);
   nir_lower_pack(nir);
   nir_shader_alu_pass(nir, apple9_lower_memory_pack, nir_metadata_control_flow, NULL);
   nir_lower_undef_to_zero(nir, NULL);
   bool progress;
   do {
      progress = nir_opt_constant_folding(nir);
      progress |= nir_opt_copy_prop(nir);
      progress |= nir_opt_cse(nir);
      progress |= nir_opt_dce(nir);
   } while (progress);
   if (nir_opt_algebraic(nir)) {
      nir_lower_pack(nir);
      nir_shader_alu_pass(nir, apple9_lower_memory_pack,
                          nir_metadata_control_flow, NULL);
      nir_lower_bit_size(nir, apple9_float_alu_width, NULL);
      nir_opt_constant_folding(nir);
      nir_opt_copy_prop(nir);
      nir_opt_cse(nir);
      nir_opt_dce(nir);
   }
   nir->options = saved_options;
}

static bool
apple9_mem_vectorize_cb(unsigned align_mul, unsigned align_offset,
                        unsigned bit_size, unsigned num_components,
                        int64_t hole_size, nir_intrinsic_instr *low,
                        nir_intrinsic_instr *high, void *data)
{
   if (low->intrinsic == nir_intrinsic_load_shared ||
       low->intrinsic == nir_intrinsic_store_shared) {
      unsigned align = nir_combined_align(align_mul, align_offset);
      if (num_components == 1) {
         /* Allow deduplicating overlapping/identical scalar shared accesses
          * and widening naturally aligned adjacent narrow loads into a native
          * 16/32-bit scalar access. */
         if ((bit_size != 8 && bit_size != 16 && bit_size != 32) ||
             align < bit_size / 8)
            return false;
      } else if (bit_size == 16) {
         if ((num_components != 2 && num_components != 4) ||
             align < num_components * 2)
            return false;
      } else if (bit_size == 32) {
         unsigned req = num_components == 2 ? 8 : 16;
         if (num_components < 2 || num_components > 4 || align < req)
            return false;
      } else {
         return false;
      }
   } else if (low->intrinsic == nir_intrinsic_load_scratch ||
              low->intrinsic == nir_intrinsic_store_scratch) {
      unsigned align = nir_combined_align(align_mul, align_offset);
      if (num_components == 1) {
         if ((bit_size != 8 && bit_size != 16 && bit_size != 32) ||
             align < bit_size / 8)
            return false;
      } else {
         unsigned req_align = num_components == 3 ? 4 : num_components * 4;
         if (bit_size != 32 || num_components < 2 || num_components > 4 ||
             align < req_align)
            return false;
      }
   }
   return agx_mem_vectorize_cb(align_mul, align_offset, bit_size,
                               num_components, hole_size, low, high, data);
}

void
apple9_prepare_dag(nir_shader *nir, bool already_cleaned)
{
   /* Combine adjacent memory and execution barriers before instruction
    * selection. A shared-memory fence followed by a workgroup barrier is
    * implemented by the same workgroup synchronization instruction.
    */
   nir_opt_combine_barriers(nir, NULL, NULL);

   /* Legalization preserves vectors it is given, but does not discover
    * adjacent scalar accesses. Canonicalize their addresses first and let
    * NIR retain its alignment, aliasing and wrapping-offset checks. */
   if (!already_cleaned) {
      nir_opt_constant_folding(nir);
      nir_opt_cse(nir);
      nir_opt_dce(nir);
   }
   /* Vulkan buffers and descriptors are global memory; their 64-bit
    * addresses are still unsplit here. Vectorize aligned 16/32-bit shared
    * and 32-bit scratch accesses to native vector forms. */
   const nir_load_store_vectorize_options vector_options = {
      .modes = nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_global |
               nir_var_mem_constant | nir_var_mem_shared |
               nir_var_shader_temp,
      .callback = apple9_mem_vectorize_cb,
   };
   if (nir_opt_load_store_vectorize(nir, &vector_options)) {
      nir_opt_copy_prop(nir);
      nir_opt_cse(nir);
      nir_opt_dce(nir);
   }
   /* Shrink unused components of vectorized/frontend loads before legalizing
    * alignments once, avoiding a second full legalization pass during preamble
    * preparation. Volatile loads stay pinned at their full width. */
   nir_opt_shrink_vectors(nir, true);

   apple9_legalize_buffer_accesses(nir);
   bool progress;

   /* Match the common Asahi if-conversion policy. NIR checks side effects
    * and speculation legality; phi removal must follow control-flow edits. */
   const nir_opt_peephole_select_options select_options = {
      .limit = 64,
      .expensive_alu_ok = true,
   };
   do {
      progress = nir_opt_peephole_select(nir, &select_options);
      progress |= nir_opt_remove_phis(nir);
      progress |= nir_opt_dead_cf(nir);
      if (progress) {
         progress |= nir_opt_copy_prop(nir);
         progress |= nir_opt_cse(nir);
         progress |= nir_opt_dce(nir);
      }
   } while (progress);

   /* FMA formation and other late algebraic rules belong after lowering in
    * every shader, not only shaders which happened to contain division.
    * Re-legalize scalar packing/extraction introduced by those rules. */
   bool late_progress = nir_opt_algebraic_late(nir);
   late_progress |= nir_shader_alu_pass(nir, apple9_lower_memory_pack,
                                        nir_metadata_control_flow, NULL);
   if (late_progress) {
      do {
         progress = nir_opt_constant_folding(nir);
         progress |= nir_opt_copy_prop(nir);
         progress |= nir_opt_cse(nir);
         progress |= nir_opt_dce(nir);
      } while (progress);
   }
   /* Constant folding can turn zero gradients into txl after texture lowering.
    * Normalize those new LOD operands before selection/preamble extraction. */
   if (agx_nir_lower_apple9_texture_lod(nir)) {
      nir_opt_constant_folding(nir);
      nir_opt_copy_prop(nir);
      nir_opt_dce(nir);
   }
   nir_shader_intrinsics_pass(nir, apple9_widen_shared_offset,
                              nir_metadata_control_flow, NULL);
}

/* At most this many hoisted samples are unconsumed at once: six matches
 * Apple9's six hardware scoreboard slots (s1..s6) 1-to-1 and avoids slot-6
 * serialization regressions measured on G16G silicon at N=8. */
#define APPLE9_HOIST_SAMPLE_LIMIT 6
/* Match APPLE9_DEVICE_LOAD_MLP_CAP = 4 so hoisted buffer loads overlap across
 * scoreboard slots without thrashing L2 MSHRs or inflating pressure. */
#define APPLE9_HOIST_LOAD_LIMIT 4

/* Long-latency texture samples that fetch from memory (queries return without
 * waiting). */
static bool
apple9_hoist_tex(nir_instr *instr)
{
   return instr->type == nir_instr_type_tex &&
          !nir_tex_instr_is_query(nir_instr_as_tex(instr));
}

/* Read-only / invariant buffer loads: safe to cross unrelated stores and
 * atomics within the same basic block, just like texture samples. */
static bool
apple9_hoist_ro_load(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   enum gl_access_qualifier access =
      nir_intrinsic_has_access(intr) ? nir_intrinsic_access(intr) : 0;
   if (access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
      return false;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global_constant_offset:
   case nir_intrinsic_load_global_constant_bounded:
   case nir_intrinsic_load_constant:
      return true;
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_2x32:
   case nir_intrinsic_load_global_bounded:
   case nir_intrinsic_load_ssbo:
      return (access & (ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE)) ==
             (ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
   default:
      return false;
   }
}

/* Writable non-volatile, non-coherent buffer loads: may hoist within a basic
 * block across pure ALU and independent loads, but NEVER across any potentially
 * aliasing store, atomic, or image write. */
static bool
apple9_hoist_rw_load(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic || apple9_hoist_ro_load(instr))
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   enum gl_access_qualifier access =
      nir_intrinsic_has_access(intr) ? nir_intrinsic_access(intr) : 0;
   if (access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
      return false;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_2x32:
   case nir_intrinsic_load_global_bounded:
   case nir_intrinsic_load_ssbo:
      return true;
   default:
      return false;
   }
}

static bool
apple9_hoist_load(nir_instr *instr)
{
   return apple9_hoist_ro_load(instr) || apple9_hoist_rw_load(instr);
}

static bool
apple9_hoist_candidate(nir_instr *instr)
{
   return apple9_hoist_tex(instr) || apple9_hoist_load(instr);
}

/* Instructions that may move up with a hoisted operation, as part of the
 * slice computing its operands: pure ALU and reorderable non-memory-load
 * intrinsics (buffer loads and textures are hoisted on their own rather than
 * pulled inside another op's slice). */
static bool
apple9_hoist_movable(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_tex:
      return true;
   case nir_instr_type_intrinsic:
      return nir_intrinsic_can_reorder(nir_instr_as_intrinsic(instr));
   default:
      return false;
   }
}

/* Memory-write fences that writable buffer loads may never cross (whereas
 * textures and non-writeable RO buffer loads may cross them). Image stores and
 * image atomics remain full fences in apple9_hoist_fence() so neither textures
 * nor buffer loads cross them. */
static bool
apple9_hoist_write_fence(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_global_2x32:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_global_atomic_2x32:
   case nir_intrinsic_global_atomic_swap_2x32:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      return true;
   default:
      return false;
   }
}

/* Instructions a hoisted operation may not cross. Stores, atomics and shared
 * memory accesses cannot change what textures or non-writeable RO loads read.
 * Output stores and subgroup operations do not interact with them either.
 * Anything that changes which invocations run (discard, demote, terminate),
 * interlocks, barriers and unknown intrinsics stay fences for all classes. */
static bool
apple9_hoist_fence(nir_instr *instr)
{
   if (apple9_hoist_movable(instr) || apple9_hoist_rw_load(instr))
      return false;
   if (instr->type != nir_instr_type_intrinsic)
      return true;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_uvs_agx:
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_global_2x32:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_global_atomic_2x32:
   case nir_intrinsic_global_atomic_swap_2x32:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_rotate:
   case nir_intrinsic_cmat_muladd_agx:
   case nir_intrinsic_ballot:
   case nir_intrinsic_exclusive_scan:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_reduce:
      return false;
   default:
      return true;
   }
}

/* Scalar-word liveness is a conservative scheduling cost, not a physical
 * register bound: later uniform folding and operand constraints can change
 * allocation. Compare both orders with the same model before extending
 * texture-result lifetimes. */
struct apple9_word_pressure {
   unsigned *width;
   BITSET_WORD *live;
   unsigned demand;
};

static bool
apple9_record_width(nir_def *def, void *data)
{
   unsigned *width = data;
   nir_instr *instr = nir_def_instr(def);
   /* Constants, undefs, and rematerialized uniform imports do not occupy
    * persistent GPRs across hoisted texture lifetimes. */
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef ||
       (instr->type == nir_instr_type_intrinsic &&
        (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_preamble ||
         nir_instr_as_intrinsic(instr)->intrinsic ==
            nir_intrinsic_load_native_pointer_apple9_agx))) {
      width[def->index] = 0;
      return true;
   }
   width[def->index] = def->num_components * DIV_ROUND_UP(def->bit_size, 32);
   return true;
}

static bool
apple9_add_live(nir_src *src, void *data)
{
   struct apple9_word_pressure *s = data;
   if (!nir_src_is_undef(*src) && !BITSET_TEST(s->live, src->ssa->index)) {
      BITSET_SET(s->live, src->ssa->index);
      s->demand += s->width[src->ssa->index];
   }
   return true;
}

static bool
apple9_kill_live(nir_def *def, void *data)
{
   struct apple9_word_pressure *s = data;
   if (BITSET_TEST(s->live, def->index)) {
      BITSET_CLEAR(s->live, def->index);
      s->demand -= s->width[def->index];
   }
   return true;
}

static unsigned
apple9_schedule_pressure(nir_block *block, nir_instr **order, unsigned count,
                         unsigned *width, BITSET_WORD *live, unsigned words,
                         unsigned *instr_demand, unsigned *max_point_delta)
{
   memset(live, 0, words * sizeof(*live));
   struct apple9_word_pressure s = {.width = width, .live = live};
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, id) {
      BITSET_SET(live, id);
      s.demand += width[id];
   }
   nir_if *following = nir_block_get_following_if(block);
   if (following)
      apple9_add_live(&following->condition, &s);
   unsigned peak = s.demand;
   unsigned point_delta = 0;
   while (count) {
      nir_instr *instr = order[--count];
      nir_foreach_def(instr, apple9_kill_live, &s);
      nir_foreach_src(instr, apple9_add_live, &s);
      peak = MAX2(peak, s.demand);
      if (instr_demand) {
         if (max_point_delta) {
            if (s.demand > instr_demand[instr->index])
               point_delta = MAX2(point_delta, s.demand - instr_demand[instr->index]);
         } else {
            instr_demand[instr->index] = s.demand;
         }
      }
   }
   if (max_point_delta)
      *max_point_delta = point_delta;
   return peak;
}

struct apple9_hoist_state {
   nir_block *block;
   BITSET_WORD *emitted;
   /* Emitted samples / buffer loads whose results no emitted instruction has
    * consumed yet, tracked independently so load hoisting never crowds out
    * texture waves. */
   BITSET_WORD *pending_tex;
   BITSET_WORD *pending_load;
   /* Readiness walk memo: instructions already found ready in this query. */
   unsigned *visited;
   unsigned query;
   nir_instr **order;
   unsigned count;
};

static void apple9_hoist_emit(struct apple9_hoist_state *s, nir_instr *instr);

static bool
apple9_hoist_emit_src(nir_src *src, void *data)
{
   struct apple9_hoist_state *s = data;
   nir_instr *parent = nir_def_instr(src->ssa);
   if (parent->block == s->block && parent->type != nir_instr_type_phi &&
       !BITSET_TEST(s->emitted, parent->index))
      apple9_hoist_emit(s, parent);
   return true;
}

static bool
apple9_hoist_retire_src(nir_src *src, void *data)
{
   struct apple9_hoist_state *s = data;
   nir_instr *parent = nir_def_instr(src->ssa);
   if (parent->block == s->block) {
      BITSET_CLEAR(s->pending_tex, parent->index);
      BITSET_CLEAR(s->pending_load, parent->index);
   }
   return true;
}

/* Emit an instruction after its unemitted in-block dependencies. */
static void
apple9_hoist_emit(struct apple9_hoist_state *s, nir_instr *instr)
{
   nir_foreach_src(instr, apple9_hoist_emit_src, s);
   if (BITSET_TEST(s->emitted, instr->index))
      return;
   nir_foreach_src(instr, apple9_hoist_retire_src, s);
   BITSET_SET(s->emitted, instr->index);
   s->order[s->count++] = instr;
}

/* Whether a candidate's unemitted dependency slice can move up to the current
 * position: it contains no fence, no other texture/buffer load (preventing
 * dependent loads from stalling early or dragging RW loads across stores), and
 * does not consume a pending sample or load. */
static bool
apple9_hoist_ready_src(nir_src *src, void *data)
{
   struct apple9_hoist_state *s = data;
   nir_instr *parent = nir_def_instr(src->ssa);
   if (parent->block != s->block || parent->type == nir_instr_type_phi)
      return true;
   if (BITSET_TEST(s->emitted, parent->index))
      return !BITSET_TEST(s->pending_tex, parent->index) &&
             !BITSET_TEST(s->pending_load, parent->index);
   if (s->visited[parent->index] == s->query)
      return true;
   if (!apple9_hoist_movable(parent) || apple9_hoist_candidate(parent))
      return false;
   s->visited[parent->index] = s->query;
   return nir_foreach_src(parent, apple9_hoist_ready_src, s);
}

static unsigned
apple9_hoist_count_bits(const BITSET_WORD *bits, unsigned words)
{
   unsigned n = 0;
   for (unsigned i = 0; i < words; ++i)
      n += util_bitcount(bits[i]);
   return n;
}

/* Issue texture samples and reorderable buffer loads early. Selection follows
 * NIR order, so an op placed right before its first use waits for the whole
 * fetch. Within each region between fences, pull later samples (<= 6) and
 * buffer loads (<= 4, with RW loads stopped at store/atomic fences) forward
 * together with the pure arithmetic computing their operands, bounded by the
 * block's G16G occupancy-tier pressure ceiling. */
static bool apple9_has_samples(nir_shader *nir);

static bool
apple9_hoist_undo_record(struct apple9_hoist_undo *undo, nir_block *block,
                         nir_instr *const *original, unsigned count,
                         unsigned peak_delta, unsigned point_delta)
{
   if (!undo || undo->oom)
      return true;
   if (!undo->mem_ctx) {
      undo->mem_ctx = ralloc_context(NULL);
      if (!undo->mem_ctx) {
         undo->oom = true;
         return false;
      }
      util_dynarray_init(&undo->blocks, undo->mem_ctx);
   }
   nir_instr **copy = ralloc_array(undo->mem_ctx, nir_instr *, count);
   if (!copy) {
      ralloc_free(undo->mem_ctx);
      undo->mem_ctx = NULL;
      undo->oom = true;
      return false;
   }
   memcpy(copy, original, count * sizeof(*copy));
   struct apple9_hoist_undo_block entry = {
      .block = block,
      .order = copy,
      .count = count,
      .peak_delta = peak_delta,
      .point_delta = point_delta,
   };
   void *slot =
      util_dynarray_grow(&undo->blocks, struct apple9_hoist_undo_block, 1);
   if (!slot) {
      ralloc_free(undo->mem_ctx);
      undo->mem_ctx = NULL;
      undo->oom = true;
      return false;
   }
   memcpy(slot, &entry, sizeof(entry));
   return true;
}

void
apple9_hoist_undo_restore(nir_shader *nir, const struct apple9_hoist_undo *undo)
{
   if (!undo || !undo->mem_ctx || undo->oom)
      return;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   unsigned count =
      util_dynarray_num_elements(&undo->blocks, struct apple9_hoist_undo_block);
   const struct apple9_hoist_undo_block *blocks = undo->blocks.data;
   for (unsigned b = 0; b < count; ++b) {
      nir_cursor cursor = nir_after_phis(blocks[b].block);
      for (unsigned i = 0; i < blocks[b].count; ++i) {
         nir_instr_move(cursor, blocks[b].order[i]);
         cursor = nir_after_instr(blocks[b].order[i]);
      }
   }
   if (count)
      nir_progress(true, impl, nir_metadata_control_flow);
}

void
apple9_hoist_undo_fini(struct apple9_hoist_undo *undo)
{
   if (!undo)
      return;
   ralloc_free(undo->mem_ctx);
   *undo = (struct apple9_hoist_undo){0};
}

bool
apple9_nir_hoist_samples_with_undo(nir_shader *nir,
                                   struct apple9_hoist_undo *undo,
                                   unsigned *max_pressure_delta)
{
   if (max_pressure_delta)
      *max_pressure_delta = 0;
   unsigned tex_limit = APPLE9_HOIST_SAMPLE_LIMIT;
   unsigned load_limit = APPLE9_HOIST_LOAD_LIMIT;
   /* How far ahead, in NIR instructions, to look for an op to hoist: an
    * upper bound on how far one moves. */
   const unsigned horizon = 256;
   if ((!tex_limit && !load_limit) || !apple9_has_samples(nir))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_live_defs);
   unsigned total = nir_index_instrs(impl);
   unsigned words = BITSET_WORDS(total);
   void *ctx = ralloc_context(NULL);
   if (!ctx)
      return false;
   struct apple9_hoist_state s = {
      .emitted = rzalloc_array(ctx, BITSET_WORD, words + 1),
      .pending_tex = rzalloc_array(ctx, BITSET_WORD, words + 1),
      .pending_load = rzalloc_array(ctx, BITSET_WORD, words + 1),
      .visited = rzalloc_array(ctx, unsigned, total + 1),
      .order = ralloc_array(ctx, nir_instr *, total + 1),
   };
   unsigned *width = rzalloc_array(ctx, unsigned, MAX2(impl->ssa_alloc, 1u));
   unsigned live_words = BITSET_WORDS(impl->ssa_alloc);
   BITSET_WORD *live = rzalloc_array(ctx, BITSET_WORD, MAX2(live_words, 1u));
   nir_instr **original = ralloc_array(ctx, nir_instr *, total + 1);
   unsigned *orig_demand = undo ? rzalloc_array(ctx, unsigned, total + 1) : NULL;
   if (!s.emitted || !s.pending_tex || !s.pending_load || !s.visited ||
       !s.order || !width || !live || !original || (undo && !orig_demand)) {
      ralloc_free(ctx);
      return false;
   }
   nir_foreach_block(b, impl) {
      nir_foreach_instr(i, b)
         nir_foreach_def(i, apple9_record_width, width);
   }
   bool progress = false;

   nir_foreach_block(block, impl) {
      s.block = block;
      s.count = 0;
      bool block_progress = false;
      bool blk_has_tex = false, blk_has_load = false;
      unsigned original_count = 0;
      nir_foreach_instr(i, block) {
         if (i->type != nir_instr_type_phi && i->type != nir_instr_type_jump) {
            original[original_count++] = i;
            if (apple9_hoist_tex(i))
               blk_has_tex = true;
            else if (apple9_hoist_load(i))
               blk_has_load = true;
         }
      }
      if (!blk_has_tex && !blk_has_load)
         continue;
      nir_instr *jump = nir_block_last_instr(block);
      if (jump && jump->type != nir_instr_type_jump)
         jump = NULL;

      unsigned orig_pressure =
         apple9_schedule_pressure(block, original, original_count, width, live,
                                  live_words, orig_demand, NULL);
      if (orig_pressure >= 96)
         continue;
      /* Use the real G16G occupancy-tier ceiling (18/24/28/32/36/40/44 GPRs
       * below 45; flat 832 thr/core shelf across 45..96 GPRs). Sub-45 blocks
       * get bounded intra-tier headroom (<= tier_gprs - 2, at most +4 words);
       * flat-shelf blocks allow +8 words up to 84 to overlap loads/textures
       * without triggering spills. */
      unsigned tier_gprs = MIN2(
         agx_occupancy_for_register_count(2u * MAX2(orig_pressure, 1u)).max_registers / 2u,
         (unsigned)AGX_APPLE9_GPR_COUNT);
      unsigned max_pressure;
      if (orig_pressure > 84u) {
         max_pressure = orig_pressure;
      } else if (orig_pressure > 44u) {
         max_pressure = MIN2(orig_pressure + 8u, 84u);
      } else {
         unsigned tier_cap = tier_gprs > 2u ? tier_gprs - 2u : orig_pressure;
         max_pressure = MAX2(orig_pressure, MIN2(tier_cap, orig_pressure + 4u));
      }

      const struct {
         unsigned tex;
         unsigned load;
      } attempts[] = {
         { tex_limit, load_limit },
         { tex_limit, 2u },
         { tex_limit, 0u },
         { 4u, 2u },
         { 4u, 0u },
         { 2u, 0u },
      };
      unsigned prev_tex = UINT_MAX, prev_load = UINT_MAX;
      bool accepted = false;
      unsigned accepted_pressure = orig_pressure;
      unsigned accepted_point_delta = 0;
      for (unsigned attempt = 0; attempt < ARRAY_SIZE(attempts); ++attempt) {
         unsigned cur_tex_limit = blk_has_tex ? attempts[attempt].tex : 0u;
         unsigned cur_load_limit = blk_has_load ? attempts[attempt].load : 0u;
         if (!cur_tex_limit && !cur_load_limit)
            continue;
         if (cur_tex_limit == prev_tex && cur_load_limit == prev_load)
            continue;
         prev_tex = cur_tex_limit;
         prev_load = cur_load_limit;

         s.count = 0;
         block_progress = false;
         memset(s.emitted, 0, (words + 1) * sizeof(BITSET_WORD));
         memset(s.pending_tex, 0, (words + 1) * sizeof(BITSET_WORD));
         memset(s.pending_load, 0, (words + 1) * sizeof(BITSET_WORD));

         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_phi || instr == jump ||
                BITSET_TEST(s.emitted, instr->index))
               continue;

            /* Before an ordinary instruction, pull later independent samples
             * and buffer loads of the same region forward while there is room. */
            if (!apple9_hoist_fence(instr)) {
               unsigned inflight_tex =
                  apple9_hoist_count_bits(s.pending_tex, words);
               unsigned inflight_load =
                  apple9_hoist_count_bits(s.pending_load, words);
               bool saw_write_fence = apple9_hoist_write_fence(instr);
               unsigned scanned = 0;
               for (nir_instr *next = nir_instr_next(instr);
                    next && next != jump &&
                    (inflight_tex < cur_tex_limit ||
                     inflight_load < cur_load_limit) &&
                    scanned < horizon && !apple9_hoist_fence(next);
                    next = nir_instr_next(next), ++scanned) {
                  if (BITSET_TEST(s.emitted, next->index))
                     continue;
                  bool is_tex = apple9_hoist_tex(next);
                  bool is_ro = !is_tex && apple9_hoist_ro_load(next);
                  bool is_rw = !is_tex && !is_ro && !saw_write_fence &&
                               apple9_hoist_rw_load(next);
                  saw_write_fence |= apple9_hoist_write_fence(next);
                  if (is_tex) {
                     if (inflight_tex >= cur_tex_limit)
                        continue;
                  } else if (is_ro || is_rw) {
                     if (inflight_load >= cur_load_limit)
                        continue;
                  } else {
                     continue;
                  }
                  ++s.query;
                  if (!nir_foreach_src(next, apple9_hoist_ready_src, &s))
                     continue;
                  apple9_hoist_emit(&s, next);
                  if (is_tex) {
                     BITSET_SET(s.pending_tex, next->index);
                     ++inflight_tex;
                  } else {
                     BITSET_SET(s.pending_load, next->index);
                     ++inflight_load;
                  }
                  block_progress = true;
               }
            }

            if (BITSET_TEST(s.emitted, instr->index))
               continue;
            apple9_hoist_emit(&s, instr);
            if (apple9_hoist_tex(instr))
               BITSET_SET(s.pending_tex, instr->index);
            else if (apple9_hoist_load(instr))
               BITSET_SET(s.pending_load, instr->index);
         }

         /* Ops still pending are consumed in later blocks. */
         memset(s.pending_tex, 0, (words + 1) * sizeof(BITSET_WORD));
         memset(s.pending_load, 0, (words + 1) * sizeof(BITSET_WORD));

         if (!block_progress)
            break;
         assert(original_count == s.count);
         unsigned cur_point_delta = 0;
         unsigned new_pressure =
            apple9_schedule_pressure(block, s.order, s.count, width, live,
                                     live_words, orig_demand, &cur_point_delta);
         if (new_pressure <= max_pressure) {
            accepted = true;
            accepted_pressure = new_pressure;
            accepted_point_delta = cur_point_delta;
            break;
         }
      }
      if (!accepted)
         continue;

      unsigned block_peak_delta = accepted_pressure > orig_pressure
                                     ? accepted_pressure - orig_pressure
                                     : 0u;
      apple9_hoist_undo_record(undo, block, original, original_count,
                               block_peak_delta, accepted_point_delta);
      if (max_pressure_delta) {
         *max_pressure_delta = MAX2(*max_pressure_delta, block_peak_delta);
      }

      progress = true;
      /* Rebuild the block: phis, the new order, then the jump. */
      nir_cursor cursor = nir_after_phis(block);
      for (unsigned i = 0; i < s.count; ++i) {
         nir_instr_move(cursor, s.order[i]);
         cursor = nir_after_instr(s.order[i]);
      }
   }
   ralloc_free(ctx);
   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return progress;
}

bool
agx_nir_hoist_apple9_samples(nir_shader *nir)
{
   return apple9_nir_hoist_samples_with_undo(nir, NULL, NULL);
}

/* Compiler dumps for the compile in progress. Trial compiles write to a
 * buffer, so only the result that is kept is dumped. */
/* Derivatives read every lane of the quad, including lanes that have left
 * divergent control flow: D3D runs returned lanes on as helpers, and Vulkan
 * leaves the result undefined. A lane computes a value only where it executes,
 * so a coordinate interpolated after an early return holds stale data in the
 * returned lanes. Compute the input-derived operands of derivatives and
 * implicit-LOD samples in divergent control flow in the start block, which
 * every lane executes.
 */
#define APPLE9_DERIVATIVE_HOIST_MAX 32

static bool
apple9_derivative_hoist_src(nir_src *src, void *data);

static bool
apple9_derivative_hoistable(nir_instr *instr, nir_block *start, unsigned *budget)
{
   if (instr->block == start || (instr->pass_flags & 1))
      return true;
   bool ok = *budget > 0;
   if (ok) {
      --*budget;
      switch (instr->type) {
      case nir_instr_type_alu:
      case nir_instr_type_load_const:
      case nir_instr_type_undef:
         break;
      case nir_instr_type_intrinsic:
         /* Fragment inputs and uniform state. Memory loads stay where
          * their control flow may guard their addresses. */
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_load_interpolated_input:
         case nir_intrinsic_load_input:
         case nir_intrinsic_load_coefficients_agx:
         case nir_intrinsic_load_barycentric_pixel:
         case nir_intrinsic_load_barycentric_centroid:
         case nir_intrinsic_load_barycentric_sample:
         case nir_intrinsic_load_frag_coord:
         case nir_intrinsic_load_frag_coord_z:
         case nir_intrinsic_load_frag_coord_w:
         case nir_intrinsic_load_pixel_coord:
         case nir_intrinsic_load_point_coord:
         case nir_intrinsic_load_preamble:
            break;
         default:
            ok = false;
         }
         break;
      default:
         ok = false;
      }
   }
   ok = ok && nir_foreach_src(instr, apple9_derivative_hoist_src, budget);
   if (!ok)
      return false;
   /* Sources are marked first, so the marked order is a valid move order. */
   instr->pass_flags |= 1;
   return true;
}

static bool
apple9_derivative_hoist_src(nir_src *src, void *data)
{
   unsigned *budget = data;
   nir_instr *parent = nir_def_instr(src->ssa);
   nir_function_impl *impl = nir_cf_node_get_function(&parent->block->cf_node);
   return apple9_derivative_hoistable(parent, nir_start_block(impl), budget);
}

static bool
apple9_in_divergent_cf(nir_block *block)
{
   for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
      if (node->type == nir_cf_node_if &&
          nir_src_is_divergent(&nir_cf_node_as_if(node)->condition))
         return true;
      if (node->type == nir_cf_node_loop &&
          nir_loop_is_divergent(nir_cf_node_as_loop(node)))
         return true;
   }
   return false;
}

static nir_src *
apple9_derivative_operand(nir_instr *instr)
{
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddy_fine:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddy_coarse:
         return &intr->src[0];
      default:
         return NULL;
      }
   }
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (coord >= 0 && nir_tex_instr_has_implicit_derivative(tex))
         return &tex->src[coord].src;
   }
   return NULL;
}

bool
agx_nir_hoist_apple9_derivative_sources(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_block *start = nir_start_block(impl);
   bool has_cf_derivative = false;
   nir_foreach_block(block, impl) {
      if (block == start)
         continue;
      nir_foreach_instr(instr, block) {
         if (apple9_derivative_operand(instr)) {
            has_cf_derivative = true;
            break;
         }
      }
      if (has_cf_derivative)
         break;
   }
   if (!has_cf_derivative)
      return false;

   nir_divergence_analysis(nir);
   bool progress = false;

   nir_foreach_block(block, impl) {
      if (block == start || !apple9_in_divergent_cf(block))
         continue;
      nir_foreach_instr(instr, block) {
         nir_src *src = apple9_derivative_operand(instr);
         if (!src)
            continue;

         nir_instr *parent = nir_def_instr(src->ssa);
         if (parent->block == start)
            continue;

         /* Mark the operand's dependency slice, then move it in order. */
         nir_shader_clear_pass_flags(nir);
         unsigned budget = APPLE9_DERIVATIVE_HOIST_MAX;
         if (!apple9_derivative_hoistable(parent, start, &budget))
            continue;

         nir_cursor cursor = nir_after_block_before_jump(start);
         nir_foreach_block(b, impl) {
            if (b == start)
               continue;
            nir_foreach_instr_safe(i, b) {
               if (i->pass_flags & 1) {
                  nir_instr_move(cursor, i);
                  cursor = nir_after_instr(i);
                  progress = true;
               }
            }
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}


static bool
apple9_has_samples(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (apple9_hoist_candidate(instr))
               return true;
         }
      }
   }
   return false;
}


static nir_loop *
apple9_sink_innermost_loop(nir_cf_node *node)
{
   for (; node != NULL; node = node->parent) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (nir_loop_has_back_edge(loop))
            return loop;
      }
   }
   return NULL;
}

static bool
apple9_sink_loop_contains_block(nir_loop *loop, nir_block *block)
{
   assert(!nir_loop_has_continue_construct(loop));
   nir_block *before = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));
   return block->index > before->index && block->index < after->index;
}

static nir_block *
apple9_sink_adjust_for_loops(nir_block *use_block, nir_block *def_block,
                             bool sink_out_of_loops)
{
   nir_loop *def_loop = NULL;
   if (!sink_out_of_loops) {
      def_loop = apple9_sink_innermost_loop(&def_block->cf_node);
      if (def_loop && nir_loop_has_continue_construct(def_loop))
         return def_block;
   }

   for (nir_block *cur_block = use_block; cur_block != def_block->imm_dom;
        cur_block = cur_block->imm_dom) {
      if (!sink_out_of_loops && def_loop &&
          !apple9_sink_loop_contains_block(def_loop, use_block)) {
         use_block = cur_block;
         continue;
      }

      nir_cf_node *next = nir_cf_node_next(&cur_block->cf_node);
      if (next && next->type == nir_cf_node_loop) {
         nir_loop *following_loop = nir_cf_node_as_loop(next);
         if (nir_loop_has_continue_construct(following_loop))
            return def_block;
         if (nir_loop_has_back_edge(following_loop) &&
             apple9_sink_loop_contains_block(following_loop, use_block)) {
            use_block = cur_block;
            continue;
         }
      }
   }

   return use_block;
}

static nir_block *
apple9_sink_preferred_block(nir_def *def, bool sink_out_of_loops)
{
   nir_block *lca = NULL;
   nir_foreach_use_including_if(use, def) {
      lca = nir_dominance_lca(lca, nir_src_get_block(use));
   }
   if (!lca)
      return NULL;

   lca = apple9_sink_adjust_for_loops(lca, nir_def_block(def),
                                      sink_out_of_loops);
   assert(nir_block_dominates(nir_def_block(def), lca));
   return lca;
}

static bool
apple9_is_sinkable_load(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) & ACCESS_VOLATILE))
      return false;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_global_2x32:
   case nir_intrinsic_load_global:
      return (nir_intrinsic_access(intr) & ACCESS_CAN_REORDER) != 0;
   case nir_intrinsic_load_global_constant:
      return true;
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_constant_agx:
      return nir_intrinsic_can_reorder(intr);
   default:
      return false;
   }
}

static bool
apple9_alu_uses_ballot_true(const nir_alu_instr *alu)
{
   unsigned inputs = nir_op_infos[alu->op].num_inputs;
   for (unsigned i = 0; i < inputs; ++i) {
      nir_intrinsic_instr *intr = nir_src_as_intrinsic(alu->src[i].src);
      if (intr && intr->intrinsic == nir_intrinsic_ballot &&
          nir_src_is_const(intr->src[0]))
         return true;
   }
   return false;
}

static bool
apple9_bcsel_unlocks_load_sink(nir_alu_instr *alu, nir_block *target_block)
{
   if (alu->op != nir_op_bcsel || apple9_alu_uses_ballot_true(alu))
      return false;

   nir_block *def_block = alu->instr.block;
   for (unsigned s = 1; s <= 2; ++s) {
      nir_instr *src_instr = nir_def_instr(alu->src[s].src.ssa);
      if (src_instr->block != def_block || !apple9_is_sinkable_load(src_instr))
         continue;

      nir_def *load_def = nir_instr_def(src_instr);
      nir_block *lca = NULL;
      bool can_sink_load = true;
      nir_foreach_use_including_if(use, load_def) {
         nir_block *ub = nir_src_get_block(use);
         if (ub != def_block) {
            lca = nir_dominance_lca(lca, ub);
            continue;
         }
         if (nir_src_is_if(use)) {
            can_sink_load = false;
            break;
         }
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->type != nir_instr_type_alu) {
            can_sink_load = false;
            break;
         }
         nir_alu_instr *ualu = nir_instr_as_alu(ui);
         if ((ualu->op != nir_op_bcsel && !nir_op_is_vec_or_mov(ualu->op)) ||
             apple9_alu_uses_ballot_true(ualu)) {
            can_sink_load = false;
            break;
         }
         nir_foreach_use_including_if(u2, &ualu->def) {
            lca = nir_dominance_lca(lca, nir_src_get_block(u2));
         }
      }
      if (!can_sink_load || !lca)
         continue;

      nir_block *load_target =
         apple9_sink_adjust_for_loops(lca, def_block, false);
      if (load_target && load_target != def_block &&
          nir_block_dominates(load_target, target_block))
         return true;
   }
   return false;
}

static bool
apple9_src_is_const_like(const nir_src *src)
{
   if (nir_src_is_const(*src) || nir_src_is_undef(*src))
      return true;
   nir_instr *parent = nir_def_instr(src->ssa);
   if (parent->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(parent);
      if (alu->op == nir_op_unpack_64_2x32_split_x ||
          alu->op == nir_op_unpack_64_2x32_split_y ||
          alu->op == nir_op_mov)
         return apple9_src_is_const_like(&alu->src[0].src);
      if (alu->op == nir_op_pack_64_2x32_split || nir_op_is_vec(alu->op)) {
         unsigned n = nir_op_infos[alu->op].num_inputs;
         for (unsigned i = 0; i < n; ++i) {
            if (!apple9_src_is_const_like(&alu->src[i].src))
               return false;
         }
         return true;
      }
      return false;
   }
   if (parent->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_op op = nir_instr_as_intrinsic(parent)->intrinsic;
   return op == nir_intrinsic_load_preamble ||
          op == nir_intrinsic_load_uniform ||
          op == nir_intrinsic_load_ro_sink_address_poly;
}

static bool
apple9_def_live_at_block(nir_def *s, nir_instr *ignore_user,
                         nir_block *target_block)
{
   nir_foreach_use_including_if(u, s) {
      if (!nir_src_is_if(u) && nir_src_use_instr(u) == ignore_user)
         continue;
      if (nir_block_dominates(target_block, nir_src_get_block(u)))
         return true;
   }
   return false;
}

/* Sinking a pure ALU op (such as a 64-bit bounds-check address bcsel or
 * multi-source arithmetic whose other operands are already live at target_block)
 * is guaranteed not to increase live GPR pressure across intervening CF/loops
 * whenever the total 32-bit word width of sources not already live at
 * target_block does not exceed the destination's word width. */
static bool
apple9_alu_sink_pressure_safe(nir_alu_instr *alu, nir_block *target_block)
{
   if (apple9_alu_uses_ballot_true(alu))
      return false;

   unsigned def_words =
      DIV_ROUND_UP((unsigned)alu->def.num_components * alu->def.bit_size, 32u);
   unsigned new_words = 0;
   unsigned inputs = nir_op_infos[alu->op].num_inputs;

   for (unsigned i = 0; i < inputs; ++i) {
      if (apple9_src_is_const_like(&alu->src[i].src))
         continue;
      nir_def *s = alu->src[i].src.ssa;
      bool dup = false;
      for (unsigned prev = 0; prev < i; ++prev) {
         if (alu->src[prev].src.ssa == s) {
            dup = true;
            break;
         }
      }
      if (dup)
         continue;

      if (apple9_def_live_at_block(s, &alu->instr, target_block))
         continue;

      /* Unwrap zero-cost pack_64_2x32_split / vecN to check whether their
       * component sources are already live at target_block. */
      nir_instr *sp = nir_def_instr(s);
      if (sp->type == nir_instr_type_alu) {
         nir_alu_instr *pack = nir_instr_as_alu(sp);
         if (pack->op == nir_op_pack_64_2x32_split || nir_op_is_vec(pack->op)) {
            unsigned n = nir_op_infos[pack->op].num_inputs;
            for (unsigned c = 0; c < n; ++c) {
               if (apple9_src_is_const_like(&pack->src[c].src))
                  continue;
               nir_def *cs = pack->src[c].src.ssa;
               bool cdup = false;
               for (unsigned prev = 0; prev < c; ++prev) {
                  if (pack->src[prev].src.ssa == cs) {
                     cdup = true;
                     break;
                  }
               }
               if (cdup)
                  continue;
               if (!apple9_def_live_at_block(cs, sp, target_block))
                  new_words += DIV_ROUND_UP((unsigned)cs->bit_size, 32u);
            }
            continue;
         }
      }

      new_words += DIV_ROUND_UP((unsigned)s->num_components * s->bit_size, 32u);
   }

   return new_words <= def_words;
}

/* nir_opt_sink does not recognize Apple9's lowered load_global_2x32 nor
 * multi-source bcsel/ALU wrappers around reorderable loads, leaving multi-vec4
 * loads and 64-bit bounds-checked pointers live across downstream branches and
 * loops. Sink reorderable loads and pressure-neutral ALU/bcsel chains to the
 * LCA of their uses without moving into or out of loops. */
bool
apple9_nir_sink_loads(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_dominance |
                                 nir_metadata_dominance_lca);
      bool impl_progress = false;
      for (unsigned iter = 0; iter < 4; ++iter) {
         bool iter_progress = false;
         nir_foreach_block_reverse(block, impl) {
            nir_foreach_instr_reverse_safe(instr, block) {
               if (instr->type == nir_instr_type_load_const) {
                  /* Sink small scalar literals (2B MOV_IMM_COMPACT) to their
                   * dominance LCA even inside loops so constants like 3/7/11/15
                   * don't occupy GPRs across an entire loop body. */
                  nir_load_const_instr *lc = nir_instr_as_load_const(instr);
                  if (lc->def.num_components != 1 || lc->def.bit_size > 32 ||
                      nir_const_value_as_uint(lc->value[0], lc->def.bit_size) > 0x7fu)
                     continue;
                  nir_block *lca = NULL;
                  nir_foreach_use_including_if(use, &lc->def) {
                     lca = nir_dominance_lca(lca, nir_src_get_block(use));
                  }
                  if (!lca || lca == instr->block ||
                      !nir_block_dominates(instr->block, lca))
                     continue;
                  nir_instr_remove(instr);
                  nir_instr_insert(nir_after_phis(lca), instr);
                  iter_progress = true;
                  continue;
               }
               if (instr->type == nir_instr_type_alu) {
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  nir_block *use_block =
                     apple9_sink_preferred_block(&alu->def, false);
                  if (!use_block || use_block == instr->block)
                     continue;
                  if (!apple9_alu_sink_pressure_safe(alu, use_block) &&
                      !apple9_bcsel_unlocks_load_sink(alu, use_block))
                     continue;
                  nir_instr_remove(instr);
                  nir_instr_insert(nir_after_phis(use_block), instr);
                  iter_progress = true;
                  continue;
               }
               if (!apple9_is_sinkable_load(instr))
                  continue;
               nir_block *use_block =
                  apple9_sink_preferred_block(nir_instr_def(instr), false);
               if (!use_block || use_block == instr->block)
                  continue;
               nir_instr_remove(instr);
               nir_instr_insert(nir_after_phis(use_block), instr);
               iter_progress = true;
            }
         }
         impl_progress |= iter_progress;
         if (!iter_progress)
            break;
      }
      nir_progress(impl_progress, impl, nir_metadata_control_flow);
      progress |= impl_progress;
   }
   return progress;
}

/* Rotate top-tested structured loops (`loop { header_test; if (exit) break; body; }`)
 * into guarded bottom-tested loops (`if (init_exit) {} else { loop { body; test; if (exit) break; } }`)
 * when the header contains only cheap pure ALU/uniform-read instructions. This
 * eliminates a mid-loop branch/skip per iteration and pairs with direct
 * LOOP_MASK_UPDATE lowering at the bottom latch. */
static bool
apple9_header_is_cheap_pure(nir_block *header)
{
   unsigned work = 0;
   nir_foreach_instr(instr, header) {
      switch (instr->type) {
      case nir_instr_type_phi:
         break;
      case nir_instr_type_alu:
      case nir_instr_type_load_const:
      case nir_instr_type_undef:
         work++;
         break;
      case nir_instr_type_intrinsic: {
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op != nir_intrinsic_load_preamble &&
             op != nir_intrinsic_load_push_constant)
            return false;
         work++;
         break;
      }
      default:
         return false;
      }
      if (work > 8)
         return false;
   }
   return true;
}

static bool
apple9_rotate_loop(nir_loop *loop)
{
   if (loop->do_while || nir_loop_has_continue_construct(loop))
      return false;

   nir_cf_node *prev_node = nir_cf_node_prev(&loop->cf_node);
   nir_cf_node *next_node = nir_cf_node_next(&loop->cf_node);
   if (!prev_node || prev_node->type != nir_cf_node_block ||
       !next_node || next_node->type != nir_cf_node_block)
      return false;

   nir_block *prev_block = nir_cf_node_as_block(prev_node);
   nir_block *exit_block = nir_cf_node_as_block(next_node);
   nir_block *header_block = nir_loop_first_block(loop);
   nir_block *latch_block = nir_loop_last_block(loop);

   if (nir_block_ends_in_jump(header_block) ||
       nir_block_ends_in_jump(latch_block) ||
       nir_block_num_preds(header_block) != 2)
      return false;

   nir_cf_node *if_node = nir_cf_node_next(&header_block->cf_node);
   if (!if_node || if_node->type != nir_cf_node_if)
      return false;

   nir_if *nif = nir_cf_node_as_if(if_node);
   bool then_breaks = false;
   if (!apple9_is_trivial_loop_break_if(nif, &then_breaks))
      return false;

   nir_cf_node *after_if_node = nir_cf_node_next(if_node);
   if (!after_if_node || after_if_node->type != nir_cf_node_block)
      return false;
   nir_block *after_if = nir_cf_node_as_block(after_if_node);
   /* Already bottom-tested if nothing follows the break if inside the loop. */
   if (after_if == latch_block && exec_list_is_empty(&after_if->instr_list))
      return false;

   if (!apple9_header_is_cheap_pure(header_block))
      return false;

   nir_remove_single_src_phis_block(after_if);
   nir_convert_loop_to_lcssa(loop);
   nir_lower_phis_to_regs_block(header_block, false);
   nir_lower_ssa_defs_to_regs_block(header_block);
   nir_lower_phis_to_regs_block(exit_block, false);

   nir_block *break_blk =
      then_breaks ? nir_if_last_then_block(nif) : nir_if_last_else_block(nif);
   nir_block *cont_arm_blk =
      then_breaks ? nir_if_first_else_block(nif) : nir_if_first_then_block(nif);

   nir_cf_list tmp;
   nir_cf_extract(&tmp, nir_before_block(header_block),
                  nir_after_cf_node(if_node));

   nir_block *cont_block = nir_loop_last_block(loop);
   struct hash_table *remap_table = _mesa_pointer_hash_table_create(NULL);
   nir_cf_list_clone_and_reinsert(&tmp, &loop->cf_node,
                                  nir_after_block(cont_block), remap_table);
   _mesa_hash_table_destroy(remap_table, NULL);

   nir_cf_reinsert(&tmp, nir_after_block(prev_block));
   nir_instr_remove_v(nir_block_last_instr(break_blk));

   nir_cf_extract(&tmp, nir_before_cf_node(&loop->cf_node),
                  nir_after_cf_node(&loop->cf_node));
   nir_cf_reinsert(&tmp, nir_after_block(cont_arm_blk));

   loop->do_while = true;
   return true;
}

static bool
apple9_rotate_loops_cf_list(struct exec_list *cf_list)
{
   bool progress = false;
   foreach_list_typed_safe(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= apple9_rotate_loops_cf_list(&nif->then_list);
         progress |= apple9_rotate_loops_cf_list(&nif->else_list);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= apple9_rotate_loops_cf_list(&loop->body);
         progress |= apple9_rotate_loop(loop);
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

bool
apple9_nir_rotate_loops(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      if (apple9_rotate_loops_cf_list(&impl->body)) {
         nir_progress(true, impl, nir_metadata_none);
         nir_lower_reg_intrinsics_to_ssa_impl(impl);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }
   if (progress) {
      bool opt_progress;
      do {
         opt_progress = nir_opt_constant_folding(nir);
         opt_progress |= nir_opt_copy_prop(nir);
         opt_progress |= nir_opt_remove_phis(nir);
         opt_progress |= nir_opt_dead_cf(nir);
         opt_progress |= nir_opt_dce(nir);
      } while (opt_progress);
   }
   return progress;
}


/* Fold exact integer -> f32 -> integer round-trips when the integer source is
 * provably within the IEEE-754 binary32 exact integer range (<= 24 bits):
 * every uint in [0, 2^24] and sint in [-2^24, 2^24] converts losslessly to
 * float32 and back even when the conversions are marked exact. */
static bool
apple9_src_fits_u24(nir_scalar s, unsigned depth)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (s.def->bit_size <= 24)
      return true;
   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s) <= 0x01000000u;
   if (!nir_scalar_is_alu(s) || depth >= 4)
      return false;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_u2u32:
      return nir_scalar_chase_alu_src(s, 0).def->bit_size <= 16;
   case nir_op_iand: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) <= 0x00ffffffu)
         return true;
      if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) <= 0x00ffffffu)
         return true;
      return apple9_src_fits_u24(a, depth + 1) ||
             apple9_src_fits_u24(b, depth + 1);
   }
   case nir_op_ushr: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      const unsigned bits = s.def->bit_size;
      if (nir_scalar_is_const(sh) && (bits == 32u || bits == 64u) &&
          (nir_scalar_as_uint(sh) & (bits - 1u)) >= bits - 24u)
         return true;
      return apple9_src_fits_u24(nir_scalar_chase_alu_src(s, 0), depth + 1);
   }
   case nir_op_bcsel:
      return apple9_src_fits_u24(nir_scalar_chase_alu_src(s, 1), depth + 1) &&
             apple9_src_fits_u24(nir_scalar_chase_alu_src(s, 2), depth + 1);
   default:
      return false;
   }
}

static bool
apple9_src_fits_s24(nir_scalar s, unsigned depth)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (s.def->bit_size <= 16)
      return true;
   if (nir_scalar_is_const(s)) {
      int64_t v = nir_scalar_as_int(s);
      return v >= -0x01000000 && v <= 0x01000000;
   }
   if (!nir_scalar_is_alu(s) || depth >= 4)
      return false;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_i2i32:
      return nir_scalar_chase_alu_src(s, 0).def->bit_size <= 16;
   case nir_op_ishr: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      const unsigned bits = s.def->bit_size;
      if (nir_scalar_is_const(sh) && (bits == 32u || bits == 64u) &&
          (nir_scalar_as_uint(sh) & (bits - 1u)) >= bits - 24u)
         return true;
      return apple9_src_fits_s24(nir_scalar_chase_alu_src(s, 0), depth + 1);
   }
   case nir_op_bcsel:
      return apple9_src_fits_s24(nir_scalar_chase_alu_src(s, 1), depth + 1) &&
             apple9_src_fits_s24(nir_scalar_chase_alu_src(s, 2), depth + 1);
   default:
      return false;
   }
}

static bool
apple9_opt_exact_int_float_roundtrip(nir_builder *b, nir_alu_instr *alu,
                                     UNUSED void *data)
{
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;
   if (alu->op != nir_op_f2u32 && alu->op != nir_op_f2i32)
      return false;
   nir_scalar inner = nir_scalar_resolved(alu->src[0].src.ssa,
                                          alu->src[0].swizzle[0]);
   if (!nir_scalar_is_alu(inner))
      return false;
   nir_op inner_op = nir_scalar_alu_op(inner);
   if (inner_op != nir_op_u2f32 && inner_op != nir_op_i2f32)
      return false;
   nir_scalar src = nir_scalar_chase_alu_src(inner, 0);

   bool match = false;
   bool signed_ext = false;
   if (inner_op == nir_op_u2f32) {
      /* Values in [0, 2^24] are exact in f32 and non-negative in both u32/i32. */
      match = apple9_src_fits_u24(src, 0);
      signed_ext = false;
   } else if (alu->op == nir_op_f2i32) {
      match = apple9_src_fits_s24(src, 0);
      signed_ext = true;
   }
   if (!match)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *val = nir_mov_scalar(b, src);
   if (val->bit_size != 32)
      val = signed_ext ? nir_i2i32(b, val) : nir_u2u32(b, val);
   nir_def_replace(&alu->def, val);
   return true;
}

bool
apple9_opt_exact_int_float_roundtrip_nir(nir_shader *nir)
{
   return nir_shader_alu_pass(nir, apple9_opt_exact_int_float_roundtrip,
                              nir_metadata_control_flow, NULL);
}

/* Internal shaders can arrive with generic Asahi options. Preserve operations
 * handled by this backend when running algebraic cleanup after legalization. */
static bool
apple9_opt_algebraic(nir_shader *nir)
{
   const nir_shader_compiler_options *saved = nir->options;
   nir_shader_compiler_options options;
   if (saved != &apple9_nir_options) {
      options = *saved;
      options.lower_pack_unorm_2x16 = false;
      options.lower_pack_unorm_4x8 = false;
      options.lower_pack_snorm_2x16 = false;
      options.lower_pack_snorm_4x8 = false;
      options.lower_unpack_unorm_2x16 = false;
      options.lower_unpack_unorm_4x8 = false;
      options.lower_unpack_snorm_2x16 = false;
      options.lower_unpack_snorm_4x8 = false;
      /* Use the native shifts and integer logic until a bitfield instruction
       * is represented by the Apple9 machine model. */
      options.lower_bitfield_extract = true;
      options.has_bfe = false;
      nir->options = &options;
   }
   bool progress = nir_opt_algebraic(nir);
   progress |= apple9_opt_exact_int_float_roundtrip_nir(nir);
   nir->options = saved;
   return progress;
}

static unsigned
apple9_narrow_divide_width(const nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_alu)
      return 0;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_idiv:
   case nir_op_udiv:
   case nir_op_imod:
   case nir_op_umod:
   case nir_op_irem:
      return alu->def.bit_size < 32 ? 32 : 0;
   default:
      return 0;
   }
}

void
apple9_lower_idiv(nir_shader *nir)
{
   /* Narrow quotients use the FP32 quotient/refinement sequence on
    * extended operands, which is exact for 8- and 16-bit ranges.
    */
   nir_lower_bit_size(nir, apple9_narrow_divide_width, NULL);
   /* Optimize constants before quotient/refinement lowering. High products
    * remain semantic NIR and select the upper word of a native wide multiply. */
   bool optimized = nir_opt_idiv_const(nir, 32);
   const nir_lower_idiv_options idiv = {0};
   if (nir_lower_idiv(nir, &idiv) || optimized) {
      agx_nir_lower_accurate_frcp(nir);
      const nir_shader_compiler_options *original_options = nir->options;
      nir_shader_compiler_options alu_options = *original_options;
      alu_options.lower_mul_high = false;
      alu_options.lower_extract_byte = true;
      alu_options.lower_extract_word = true;
      alu_options.lower_iabs = true;
      alu_options.has_fcanonicalize = false;
      nir->options = &alu_options;
      nir_lower_alu(nir);
      apple9_opt_algebraic(nir);
      nir_opt_algebraic_late(nir);
      nir->options = original_options;
   }
}

static bool
apple9_subgroup_operand_uniform(const nir_def *def, unsigned depth)
{
   if (!def || depth > 8)
      return false;
   const nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_load_const:
      return true;
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < num_srcs; ++i) {
         if (!apple9_subgroup_operand_uniform(alu->src[i].src.ssa, depth + 1))
            return false;
      }
      return true;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_workgroup_size:
      case nir_intrinsic_load_subgroup_id:
      case nir_intrinsic_load_num_subgroups:
      case nir_intrinsic_load_subgroup_size:
      case nir_intrinsic_read_first_invocation:
      case nir_intrinsic_ballot:
      case nir_intrinsic_vote_any:
      case nir_intrinsic_vote_all:
      case nir_intrinsic_vote_ieq:
      case nir_intrinsic_vote_feq:
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_constant: {
         if (nir_intrinsic_has_access(intr) &&
             (nir_intrinsic_access(intr) & ACCESS_VOLATILE))
            return false;
         unsigned num_srcs = nir_intrinsic_infos[intr->intrinsic].num_srcs;
         for (unsigned i = 0; i < num_srcs; ++i) {
            if (!apple9_subgroup_operand_uniform(intr->src[i].ssa, depth + 1))
               return false;
         }
         return true;
      }
      case nir_intrinsic_read_invocation:
         return apple9_subgroup_operand_uniform(intr->src[1].ssa, depth + 1);
      case nir_intrinsic_reduce: {
         unsigned cluster = nir_intrinsic_cluster_size(intr);
         return cluster == 0 || cluster >= 32;
      }
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

static bool
apple9_lower_subgroup_filter(const nir_intrinsic_instr *intr, const void *data)
{
   if (intr->def.num_components != 1)
      return true;
   const nir_shader *nir = data;
   uint32_t float_controls =
      nir ? nir->info.float_controls_execution_mode : 0;
   unsigned bits = intr->def.bit_size;

   switch (intr->intrinsic) {
   case nir_intrinsic_reduce: {
      unsigned cluster = nir_intrinsic_cluster_size(intr);
      if (cluster != 0 && cluster != 4 && cluster < 32)
         return true;
      return !apple9_subgroup_reduce_op(nir_intrinsic_reduction_op(intr), bits,
                                        false, float_controls, NULL);
   }
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      return !apple9_subgroup_reduce_op(nir_intrinsic_reduction_op(intr), bits,
                                        true, float_controls, NULL);
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
      /* Apple9 native simd_shuffle_{xor,up,down} require a uniform mask/delta
       * across the subgroup/quad; lower per-lane divergent forms via
       * nir_intrinsic_shuffle so they use the quad-uniform 4-way loop. */
      if (!apple9_subgroup_operand_uniform(intr->src[1].ssa, 0))
         return true;
      return bits != 32 && bits != 1;
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
      /* 1-bit shuffles are widened to 32-bit in apple9_lower_compute_subgroups. */
      return bits != 32 && bits != 1;
   case nir_intrinsic_rotate: {
      unsigned cluster = nir_intrinsic_cluster_size(intr);
      if (cluster != 0 && cluster != 1 && cluster != 2 && cluster != 4 &&
          cluster < 32)
         return true;
      return bits != 32 && bits != 1;
   }
   default:
      return true;
   }
}

static bool
apple9_lower_compute_subgroups(nir_builder *b, nir_intrinsic_instr *intr,
                               UNUSED void *data)
{
   if (intr->intrinsic == nir_intrinsic_load_workgroup_size &&
       !b->shader->info.workgroup_size_variable) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_imm_ivec3(b,
         b->shader->info.workgroup_size[0], b->shader->info.workgroup_size[1],
         b->shader->info.workgroup_size[2]));
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_quad_ballot_agx) {
      /* Extract this quad's four bits from a full ballot. */
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *ballot = nir_ballot(b, 1, 32, intr->src[0].ssa);
      nir_def *shift = nir_iand_imm(b, nir_load_subgroup_invocation(b), ~3);
      nir_def *quad = nir_iand_imm(b, nir_ushr(b, ballot, shift), 0xf);
      nir_def_replace(&intr->def, nir_u2uN(b, quad, intr->def.bit_size));
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_active_subgroup_count_agx) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *count =
         nir_bit_count(b, nir_ballot(b, 1, 32, nir_imm_true(b)));
      nir_def_replace(&intr->def, nir_u2uN(b, count, intr->def.bit_size));
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_active_subgroup_invocation_agx) {
      /* Count the active lanes below this one. */
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *active = nir_ballot(b, 1, 32, nir_imm_true(b));
      nir_def *below = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1),
                                    nir_load_subgroup_invocation(b)), -1);
      nir_def *count = nir_bit_count(b, nir_iand(b, active, below));
      nir_def_replace(&intr->def, nir_u2uN(b, count, intr->def.bit_size));
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_rotate &&
       nir_intrinsic_cluster_size(intr) == 1) {
      nir_def_replace(&intr->def, intr->src[0].ssa);
      return true;
   }
   if (intr->def.bit_size == 1 &&
       (intr->intrinsic == nir_intrinsic_read_invocation ||
        intr->intrinsic == nir_intrinsic_shuffle_xor ||
        intr->intrinsic == nir_intrinsic_shuffle_up ||
        intr->intrinsic == nir_intrinsic_shuffle_down ||
        intr->intrinsic == nir_intrinsic_quad_broadcast ||
        intr->intrinsic == nir_intrinsic_quad_swap_horizontal ||
        intr->intrinsic == nir_intrinsic_quad_swap_vertical ||
        intr->intrinsic == nir_intrinsic_quad_swap_diagonal ||
        intr->intrinsic == nir_intrinsic_rotate)) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_src_rewrite(&intr->src[0], nir_b2i32(b, intr->src[0].ssa));
      intr->def.bit_size = 32;
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *narrow = nir_ine_imm(b, &intr->def, 0);
      nir_def_rewrite_uses_after(&intr->def, narrow);
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_shuffle) {
      b->cursor = nir_before_instr(&intr->instr);
      /* The native shuffle moves 32-bit registers. */
      nir_def *data = intr->src[0].ssa;
      if (data->bit_size == 1)
         data = nir_b2i32(b, data);
      nir_def *target = intr->src[1].ssa;
      nir_def *result;
      if (nir_src_is_const(intr->src[1])) {
         result = nir_read_invocation(b, data, target);
      } else {
         /* As on Apple8, generic dynamic simd_shuffle uses a single low 2-bit
          * index for each quad. Read each index within the target quad with a
          * quad-uniform index and select the requested one.
          */
         nir_def *quad_start = nir_iand_imm(b, target, 0x1c);
         result = NULL;
         for (unsigned i = 0; i < 4; ++i) {
            nir_def *target_i = nir_iadd_imm(b, quad_start, i);
            nir_def *value = nir_read_invocation(b, data, target_i);
            result = result ? nir_bcsel(b, nir_ieq(b, target, target_i),
                                        value, result)
                            : value;
         }
      }
      if (intr->def.bit_size == 1)
         result = nir_ine_imm(b, result, 0);
      nir_def_replace(&intr->def, result);
      return true;
   }
   if (intr->intrinsic != nir_intrinsic_load_num_subgroups)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *size = b->shader->info.workgroup_size_variable
      ? nir_load_workgroup_size(b)
      : nir_imm_ivec3(b, b->shader->info.workgroup_size[0],
                        b->shader->info.workgroup_size[1],
                        b->shader->info.workgroup_size[2]);
   nir_def *threads = nir_imul(b, nir_channel(b, size, 0),
                              nir_imul(b, nir_channel(b, size, 1),
                                          nir_channel(b, size, 2)));
   nir_def_replace(&intr->def, nir_ushr_imm(b, nir_iadd_imm(b, threads, 31), 5));
   return true;
}

/* Cross-lane shuffles move full 32-bit GPRs; native 16-bit reductions and
 * scans keep their 16-bit width. */
static unsigned
apple9_subgroup_width(const nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return 0;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   const nir_shader *nir = data;
   uint32_t float_controls =
      nir ? nir->info.float_controls_execution_mode : 0;
   switch (intr->intrinsic) {
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_rotate:
      return intr->def.bit_size > 1 && intr->def.bit_size < 32 ? 32 : 0;
   case nir_intrinsic_reduce: {
      unsigned cluster = nir_intrinsic_cluster_size(intr);
      if (intr->def.bit_size == 16 &&
          (cluster == 0 || cluster == 4 || cluster >= 32) &&
          apple9_subgroup_reduce_op(nir_intrinsic_reduction_op(intr), 16, false,
                                    float_controls, NULL))
         return 0;
      return intr->def.bit_size > 1 && intr->def.bit_size < 32 ? 32 : 0;
   }
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      if (intr->def.bit_size == 16 &&
          apple9_subgroup_reduce_op(nir_intrinsic_reduction_op(intr), 16, true,
                                    float_controls, NULL))
         return 0;
      return intr->def.bit_size > 1 && intr->def.bit_size < 32 ? 32 : 0;
   case nir_intrinsic_vote_feq:
   case nir_intrinsic_vote_ieq:
      return intr->src[0].ssa->bit_size > 1 && intr->src[0].ssa->bit_size < 32 ? 32 : 0;
   default:
      return 0;
   }
}

void
apple9_lower_subgroups(nir_shader *nir)
{
   agx_nir_lower_apple9_subgroup_denorms(nir);
   nir_lower_bit_size(nir, apple9_subgroup_width, nir);
   /* Pass 1: scalarize vectors and split 64-bit shuffles/rotates before
    * falling back to generic shuffles so native 32-bit scalar ops stay native.
    */
   nir_lower_subgroups_options subgroups = {
      .filter = apple9_lower_subgroup_filter,
      .filter_data = nir,
      .subgroup_size = 32,
      .ballot_bit_size = 32,
      .ballot_components = 1,
      .lower_to_scalar = true,
      .lower_vote = true,
      .lower_vote_feq = true,
      .lower_vote_ieq = true,
      .lower_vote_bool_eq = true,
      .lower_first_invocation_to_ballot = true,
      .lower_read_first_invocation = true,
      .lower_subgroup_masks = true,
      .lower_elect = true,
      .lower_inverse_ballot = true,
      .lower_quad_vote = true,
      .lower_reduce = true,
      .lower_shuffle_to_32bit = true,
   };
   nir_lower_subgroups(nir, &subgroups);
   /* Pass 2+: lower unsupported quad/rotate forms (e.g., 64-bit quad or
    * cluster 8/16 rotate), divergent relative shuffles, and any reductions or
    * shuffles created above. */
   subgroups.lower_relative_shuffle = true;
   subgroups.lower_quad = true;
   subgroups.lower_rotate_to_shuffle = true;
   subgroups.lower_rotate_clustered_to_shuffle = true;
   while (nir_lower_subgroups(nir, &subgroups))
      ;
   nir_shader_intrinsics_pass(nir, apple9_lower_compute_subgroups,
                              nir_metadata_control_flow, NULL);
}

void
apple9_nir_opt_loop(nir_shader *nir, bool unroll)
{
   bool progress;
   do {
      progress = apple9_opt_algebraic(nir);
      progress |= nir_opt_constant_folding(nir);
      progress |= nir_opt_copy_prop(nir);
      progress |= nir_opt_remove_phis(nir);
      progress |= nir_opt_undef(nir);
      if (unroll)
         progress |= nir_opt_loop_unroll(nir);
      progress |= nir_opt_dead_cf(nir);
      progress |= nir_opt_dce(nir);
      progress |= nir_opt_cse(nir);
   } while (progress);
}

void
apple9_nir_lower_math_tail(nir_shader *nir)
{
   apple9_lower_idiv(nir);
   apple9_opt_algebraic(nir);
   agx_nir_opt_apple9_bounds(nir);
   agx_nir_lower_apple9_math(nir);
   nir_lower_alu_to_scalar(nir, NULL, NULL);
   nir_opt_constant_folding(nir);
   nir_opt_copy_prop(nir);
   nir_opt_dce(nir);
}
