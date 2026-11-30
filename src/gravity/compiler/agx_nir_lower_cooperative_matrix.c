/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * VK_KHR_cooperative_matrix lowering for the Apple10 (G17G) neural accelerator.
 *
 * Supports subgroup-scope 16x16x16 matrices. MMA16 uses one lane layout for
 * A, B, and the accumulator: element i (0..7) of lane l (0..31) is
 *
 *    row(l, i) = ((l >> 1) & 3) + 4 * ((l >> 4) & 1) + 8 * (i >> 2)
 *    col(l, i) = 4 * (l & 1) + 8 * ((l >> 3) & 1) + (i & 3)
 *
 * Every cooperative matrix becomes a per-lane 32-bit vector matching MMA16:
 *    32-bit elements: 8 x 32-bit (element i in component i);
 *    16-bit elements: 4 x u32, element i in half (i & 1) of word i / 2;
 *     8-bit elements: 2 x u32, element i in byte (i & 3) of word i / 4.
 *
 * MulAdd lowers to nir_intrinsic_mma16_agx with f32 or i32 accumulation.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_conversion_builder.h"
#include "util/hash_table.h"
#include "agx_apple9_ir.h"
#include "agx_nir.h"

#define CMAT_LENGTH 8

static unsigned
cmat_bits(struct glsl_cmat_description desc)
{
   return glsl_base_type_bit_size(desc.element_type);
}

static unsigned
cmat_words(struct glsl_cmat_description desc)
{
   return CMAT_LENGTH * cmat_bits(desc) / 32;
}

static const struct glsl_type *
cmat_vector_type(struct glsl_cmat_description desc)
{
   if (cmat_bits(desc) == 32)
      return glsl_vector_type(desc.element_type, CMAT_LENGTH);
   return glsl_vector_type(GLSL_TYPE_UINT, cmat_words(desc));
}

static const struct glsl_type *
remap_type(struct hash_table *map, const struct glsl_type *orig)
{
   struct hash_entry *entry = _mesa_hash_table_search(map, orig);
   if (entry)
      return entry->data;

   const struct glsl_type *type = orig;
   const struct glsl_type *leaf = glsl_without_array(orig);
   if (glsl_type_is_cmat(leaf)) {
      type = glsl_type_wrap_in_arrays(
         cmat_vector_type(*glsl_get_cmat_description(leaf)), orig);
   }

   _mesa_hash_table_insert(map, orig, (void *)type);
   return type;
}

static bool
remap_in_place(struct hash_table *map, const struct glsl_type **type)
{
   const struct glsl_type *new_type = remap_type(map, *type);
   if (new_type == *type)
      return false;
   *type = new_type;
   return true;
}

static struct glsl_cmat_description
src_desc(nir_src src)
{
   return *glsl_get_cmat_description(nir_src_as_deref(src)->type);
}

static nir_def *
load_cmat(nir_builder *b, nir_src src)
{
   const struct glsl_cmat_description desc = src_desc(src);
   return nir_build_load_deref(b, cmat_words(desc), 32, src.ssa, 0);
}

static void
store_cmat(nir_builder *b, nir_src dst, nir_def *value)
{
   nir_store_deref(b, nir_src_as_deref(dst), value,
                   nir_component_mask(value->num_components));
}

static void
unpack_elements(nir_builder *b, struct glsl_cmat_description desc,
                nir_def *v, nir_def *e[CMAT_LENGTH])
{
   const unsigned bits = cmat_bits(desc);
   const unsigned per_word = 32 / bits;
   for (unsigned i = 0; i < CMAT_LENGTH; ++i) {
      nir_def *word = nir_channel(b, v, i / per_word);
      if (bits == 32) {
         e[i] = word;
      } else {
         unsigned shift = bits * (i % per_word);
         nir_def *x = shift ? nir_ushr_imm(b, word, shift) : word;
         e[i] = nir_u2uN(b, x, bits);
      }
   }
}

static nir_def *
pack_words(nir_builder *b, unsigned bits, nir_def **e, unsigned count)
{
   if (bits == 32)
      return nir_vec(b, e, count);

   const unsigned per_word = 32 / bits;
   nir_def *words[CMAT_LENGTH];
   for (unsigned w = 0; w < count / per_word; ++w) {
      nir_def *word = NULL;
      for (unsigned k = 0; k < per_word; ++k) {
         nir_def *x = nir_u2u32(b, e[w * per_word + k]);
         if (k)
            x = nir_ishl_imm(b, x, bits * k);
         word = word ? nir_ior(b, word, x) : x;
      }
      words[w] = word;
   }
   return nir_vec(b, words, count / per_word);
}

static nir_def *
pack_elements(nir_builder *b, struct glsl_cmat_description desc,
              nir_def *e[CMAT_LENGTH])
{
   return pack_words(b, cmat_bits(desc), e, CMAT_LENGTH);
}

static void
lane_position(nir_builder *b, nir_def *lane, nir_def **row0, nir_def **col0)
{
   *row0 = nir_iadd(b, nir_iand_imm(b, nir_ushr_imm(b, lane, 1), 3),
                    nir_ishl_imm(b, nir_iand_imm(b, nir_ushr_imm(b, lane, 4), 1), 2));
   *col0 = nir_iadd(b, nir_ishl_imm(b, nir_iand_imm(b, lane, 1), 2),
                    nir_ishl_imm(b, nir_iand_imm(b, nir_ushr_imm(b, lane, 3), 1), 3));
}

static bool
lower_load_store(nir_builder *b, nir_intrinsic_instr *intr)
{
   const bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
   const struct glsl_cmat_description desc = src_desc(intr->src[!is_load]);
   const bool row_major =
      nir_intrinsic_matrix_layout(intr) == GLSL_MATRIX_LAYOUT_ROW_MAJOR;
   const unsigned bits = cmat_bits(desc);
   const unsigned esize = bits / 8;

   nir_deref_instr *ptr = nir_src_as_deref(intr->src[is_load]);
   const nir_variable_mode modes = ptr->modes;
   const unsigned idx_bits = ptr->def.bit_size;
   const unsigned pointee_size = glsl_get_bit_size(ptr->type) / 8 *
                                 glsl_get_vector_elements(ptr->type);
   ptr = nir_build_deref_cast(b, &ptr->def, modes, ptr->type, pointee_size);

   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *row0, *col0;
   lane_position(b, lane, &row0, &col0);
   nir_def *stride = intr->src[2].ssa;
   const struct glsl_type *scalar = glsl_scalar_type(desc.element_type);

   nir_def *e[CMAT_LENGTH];
   nir_def *words = NULL;
   if (!is_load) {
      words = load_cmat(b, intr->src[1]);
      unpack_elements(b, desc, words, e);
   }

   if (row_major) {
      const unsigned chunk_words = cmat_words(desc) / 2;
      const unsigned chunk_bytes = 4 * esize;
      const struct glsl_type *chunk_type =
         bits == 32 ? glsl_vector_type(desc.element_type, 4)
                    : glsl_vector_type(GLSL_TYPE_UINT, chunk_words);
      nir_def *halves[2];
      for (unsigned h = 0; h < 2; ++h) {
         nir_def *row = nir_iadd_imm(b, row0, 8 * h);
         nir_deref_instr *r = nir_build_deref_ptr_as_array(
            b, ptr, nir_u2uN(b, nir_imul(b, row, stride), idx_bits));
         r = nir_build_deref_cast(b, &r->def, modes, scalar, esize);
         r = nir_build_deref_ptr_as_array(b, r, nir_u2uN(b, col0, idx_bits));
         r = nir_build_deref_cast_with_alignment(b, &r->def, modes, chunk_type,
                                                 chunk_bytes, chunk_bytes, 0);
         if (is_load) {
            halves[h] = nir_load_deref(b, r);
         } else {
            nir_def *chunk = bits == 32
               ? nir_channels(b, words, 0xfu << (4 * h))
               : nir_channels(b, words, BITFIELD_RANGE(h * chunk_words, chunk_words));
            nir_store_deref(b, r, chunk, nir_component_mask(chunk->num_components));
         }
      }
      if (is_load) {
         nir_def *comps[CMAT_LENGTH];
         unsigned n = 0;
         for (unsigned h = 0; h < 2; ++h) {
            for (unsigned c = 0; c < halves[h]->num_components; ++c)
               comps[n++] = nir_channel(b, halves[h], c);
         }
         store_cmat(b, intr->src[0], nir_vec(b, comps, n));
      }
   } else {
      for (unsigned i = 0; i < CMAT_LENGTH; ++i) {
         nir_def *row = nir_iadd_imm(b, row0, 8 * (i >> 2));
         nir_def *col = nir_iadd_imm(b, col0, i & 3);
         nir_deref_instr *c = nir_build_deref_ptr_as_array(
            b, ptr, nir_u2uN(b, nir_imul(b, col, stride), idx_bits));
         c = nir_build_deref_cast(b, &c->def, modes, scalar, esize);
         c = nir_build_deref_ptr_as_array(b, c, nir_u2uN(b, row, idx_bits));
         if (is_load)
            e[i] = nir_load_deref(b, c);
         else
            nir_store_deref(b, c, e[i], 1);
      }
      if (is_load)
         store_cmat(b, intr->src[0], pack_elements(b, desc, e));
   }

   nir_instr_remove(&intr->instr);
   return true;
}

static unsigned
mma16_type(struct glsl_cmat_description desc, bool is_signed)
{
   switch (desc.element_type) {
   case GLSL_TYPE_FLOAT16:
      return AGX_APPLE10_MMA16_F16;
   case GLSL_TYPE_BFLOAT16:
      return AGX_APPLE10_MMA16_BF16;
   default:
      assert(cmat_bits(desc) == 8 && "only 16-bit float and 8-bit int MMA16");
      return is_signed ? AGX_APPLE10_MMA16_S8 : AGX_APPLE10_MMA16_U8;
   }
}

static bool
lower_muladd(nir_builder *b, nir_intrinsic_instr *intr)
{
   const struct glsl_cmat_description a_desc = src_desc(intr->src[1]);
   const struct glsl_cmat_description b_desc = src_desc(intr->src[2]);
   const struct glsl_cmat_description c_desc = src_desc(intr->src[3]);
   const struct glsl_cmat_description r_desc = src_desc(intr->src[0]);
   const nir_cmat_signed sign = nir_intrinsic_cmat_signed_mask(intr);
   const bool integer = cmat_bits(a_desc) == 8;

   nir_def *a = load_cmat(b, intr->src[1]);
   nir_def *bm = load_cmat(b, intr->src[2]);
   nir_def *c = load_cmat(b, intr->src[3]);

   if (cmat_bits(c_desc) != 32) {
      nir_def *e[CMAT_LENGTH];
      unpack_elements(b, c_desc, c, e);
      for (unsigned i = 0; i < CMAT_LENGTH; ++i) {
         if (c_desc.element_type == GLSL_TYPE_BFLOAT16)
            e[i] = nir_bf2f(b, e[i]);
         else if (integer)
            e[i] = (sign & NIR_CMAT_C_SIGNED) ? nir_i2i32(b, e[i])
                                              : nir_u2u32(b, e[i]);
         else
            e[i] = nir_f2f32(b, e[i]);
      }
      c = nir_vec(b, e, CMAT_LENGTH);
   }

   const unsigned flags = mma16_type(a_desc, sign & NIR_CMAT_A_SIGNED) |
                          (mma16_type(b_desc, sign & NIR_CMAT_B_SIGNED) << 2);
   nir_def *r = nir_mma16_agx(b, a, bm, c, .flags = flags);

   if (cmat_bits(r_desc) != 32) {
      nir_def *e[CMAT_LENGTH];
      for (unsigned i = 0; i < CMAT_LENGTH; ++i) {
         nir_def *x = nir_channel(b, r, i);
         if (r_desc.element_type == GLSL_TYPE_BFLOAT16)
            e[i] = nir_f2bf(b, x);
         else if (integer)
            e[i] = nir_u2uN(b, x, cmat_bits(r_desc));
         else
            e[i] = nir_f2fN(b, x, cmat_bits(r_desc));
      }
      r = pack_elements(b, r_desc, e);
   }

   store_cmat(b, intr->src[0], r);
   nir_instr_remove(&intr->instr);
   return true;
}

static nir_alu_type
element_alu_type(struct glsl_cmat_description desc, bool is_signed)
{
   return nir_get_nir_type_for_glsl_base_type(
      glsl_apply_signedness_to_base_type(desc.element_type, is_signed));
}

static nir_def *
convert_element(nir_builder *b, nir_def *x, enum glsl_base_type src,
                nir_alu_type src_type, enum glsl_base_type dst,
                nir_alu_type dst_type, bool saturate)
{
   if (src == GLSL_TYPE_BFLOAT16) {
      x = nir_bf2f(b, x);
      src_type = nir_type_float32;
   }
   if (dst == GLSL_TYPE_BFLOAT16) {
      x = nir_convert_with_rounding(b, x, src_type, nir_type_float32,
                                    nir_rounding_mode_undef, saturate);
      return nir_f2bf(b, x);
   }
   if (src_type == dst_type)
      return x;
   return nir_convert_with_rounding(b, x, src_type, dst_type,
                                    nir_rounding_mode_undef, saturate);
}

static bool
lower_instr(nir_builder *b, nir_instr *instr, struct hash_table *map)
{
   if (instr->type == nir_instr_type_deref)
      return remap_in_place(map, &nir_instr_as_deref(instr)->type);

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   b->cursor = nir_before_instr(instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_cmat_length:
      nir_def_replace(&intr->def, nir_imm_int(b, CMAT_LENGTH));
      return true;

   case nir_intrinsic_cmat_construct: {
      const struct glsl_cmat_description desc = src_desc(intr->src[0]);
      nir_def *e[CMAT_LENGTH];
      for (unsigned i = 0; i < CMAT_LENGTH; ++i)
         e[i] = intr->src[1].ssa;
      store_cmat(b, intr->src[0], pack_elements(b, desc, e));
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_extract: {
      const struct glsl_cmat_description desc = src_desc(intr->src[0]);
      nir_def *v = load_cmat(b, intr->src[0]);
      nir_def *index = intr->src[1].ssa;
      const unsigned bits = cmat_bits(desc);
      nir_def *x;
      if (bits == 32) {
         x = nir_vector_extract(b, v, index);
      } else {
         const unsigned log2_per_word = util_logbase2(32 / bits);
         nir_def *word = nir_vector_extract(b, v, nir_ushr_imm(b, index, log2_per_word));
         nir_def *shift = nir_imul_imm(
            b, nir_iand_imm(b, index, (32 / bits) - 1), bits);
         x = nir_u2uN(b, nir_ushr(b, word, shift), bits);
      }
      nir_def_replace(&intr->def, x);
      return true;
   }

   case nir_intrinsic_cmat_insert: {
      const struct glsl_cmat_description desc = src_desc(intr->src[2]);
      nir_def *v = load_cmat(b, intr->src[2]);
      nir_def *value = intr->src[1].ssa;
      nir_def *index = intr->src[3].ssa;
      const unsigned bits = cmat_bits(desc);
      nir_def *r;
      if (bits == 32) {
         r = nir_vector_insert(b, v, value, index);
      } else {
         const unsigned log2_per_word = util_logbase2(32 / bits);
         nir_def *w = nir_ushr_imm(b, index, log2_per_word);
         nir_def *word = nir_vector_extract(b, v, w);
         nir_def *shift = nir_imul_imm(
            b, nir_iand_imm(b, index, (32 / bits) - 1), bits);
         nir_def *mask = nir_ishl(b, nir_imm_int(b, BITFIELD_MASK(bits)), shift);
         word = nir_ior(b, nir_iand(b, word, nir_inot(b, mask)),
                        nir_ishl(b, nir_u2u32(b, value), shift));
         r = nir_vector_insert(b, v, word, w);
      }
      store_cmat(b, intr->src[0], r);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_copy:
      nir_copy_deref(b, nir_src_as_deref(intr->src[0]),
                     nir_src_as_deref(intr->src[1]));
      nir_instr_remove(instr);
      return true;

   case nir_intrinsic_cmat_bitcast: {
      const struct glsl_cmat_description dst = src_desc(intr->src[0]);
      nir_def *v = load_cmat(b, intr->src[1]);
      assert(cmat_words(dst) == v->num_components);
      (void)dst;
      store_cmat(b, intr->src[0], v);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_load:
   case nir_intrinsic_cmat_store:
      return lower_load_store(b, intr);

   case nir_intrinsic_cmat_muladd:
      return lower_muladd(b, intr);

   case nir_intrinsic_cmat_unary_op:
   case nir_intrinsic_cmat_binary_op:
   case nir_intrinsic_cmat_scalar_op: {
      const struct glsl_cmat_description desc = src_desc(intr->src[1]);
      nir_def *x[CMAT_LENGTH], *y[CMAT_LENGTH];
      unpack_elements(b, desc, load_cmat(b, intr->src[1]), x);
      if (intr->intrinsic == nir_intrinsic_cmat_binary_op)
         unpack_elements(b, src_desc(intr->src[2]), load_cmat(b, intr->src[2]), y);
      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
      const nir_op op = nir_intrinsic_alu_op(intr);
      const bool bf16 = desc.element_type == GLSL_TYPE_BFLOAT16;
      nir_def *scalar = intr->intrinsic == nir_intrinsic_cmat_scalar_op
                           ? intr->src[2].ssa : NULL;
      if (bf16 && scalar)
         scalar = nir_bf2f(b, scalar);
      nir_def *e[CMAT_LENGTH];
      for (unsigned i = 0; i < CMAT_LENGTH; ++i) {
         nir_def *xi = bf16 ? nir_bf2f(b, x[i]) : x[i];
         if (intr->intrinsic == nir_intrinsic_cmat_unary_op)
            e[i] = nir_build_alu1(b, op, xi);
         else
            e[i] = nir_build_alu2(b, op, xi,
                                  scalar ? scalar
                                         : bf16 ? nir_bf2f(b, y[i]) : y[i]);
         if (bf16)
            e[i] = nir_f2bf(b, e[i]);
      }
      b->fp_math_ctrl = nir_fp_fast_math;
      store_cmat(b, intr->src[0], pack_elements(b, src_desc(intr->src[0]), e));
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_convert: {
      const struct glsl_cmat_description dst = src_desc(intr->src[0]);
      const struct glsl_cmat_description src = src_desc(intr->src[1]);
      const nir_cmat_signed sign = nir_intrinsic_cmat_signed_mask(intr);
      const nir_alu_type src_type = element_alu_type(src, sign & NIR_CMAT_A_SIGNED);
      const nir_alu_type dst_type =
         element_alu_type(dst, sign & NIR_CMAT_RESULT_SIGNED);
      nir_def *e[CMAT_LENGTH];
      unpack_elements(b, src, load_cmat(b, intr->src[1]), e);
      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
      for (unsigned i = 0; i < CMAT_LENGTH; ++i)
         e[i] = convert_element(b, e[i], src.element_type, src_type,
                                dst.element_type, dst_type,
                                nir_intrinsic_saturate(intr));
      b->fp_math_ctrl = nir_fp_fast_math;
      store_cmat(b, intr->src[0], pack_elements(b, dst, e));
      nir_instr_remove(instr);
      return true;
   }

   default:
      return false;
   }
}

static bool
supported_cmat(const struct glsl_type *type)
{
   type = glsl_without_array(type);
   if (!glsl_type_is_cmat(type))
      return true;
   const struct glsl_cmat_description *desc = glsl_get_cmat_description(type);
   return desc->scope == SCOPE_SUBGROUP && desc->rows == 16 &&
          desc->cols == 16;
}

bool
agx_nir_lower_cooperative_matrix(nir_shader *nir)
{
   if (!mesa_shader_stage_is_compute(nir->info.stage) ||
       !nir->info.cs.has_cooperative_matrix)
      return false;

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_temp) {
      if (!supported_cmat(var->type))
         return false;
   }
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_function_temp_variable(var, impl) {
         if (!supported_cmat(var->type))
            return false;
      }
   }

   struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
   bool progress = false;

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_temp)
      progress |= remap_in_place(map, &var->type);

   nir_foreach_function_impl(impl, nir) {
      bool impl_progress = false;
      nir_foreach_function_temp_variable(var, impl)
         impl_progress |= remap_in_place(map, &var->type);

      nir_builder b = nir_builder_create(impl);
      nir_foreach_block_reverse_safe(block, impl) {
         nir_foreach_instr_reverse_safe(instr, block)
            impl_progress |= lower_instr(&b, instr, map);
      }
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   _mesa_hash_table_destroy(map, NULL);
   return progress;
}

static bool
lower_bfloat16_instr(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_bf2f && alu->op != nir_op_f2bf)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *r;
   if (alu->op == nir_op_bf2f) {
      r = nir_ishl_imm(b, nir_u2u32(b, x), 16);
   } else {
      if (x->bit_size != 32)
         x = nir_f2f32(b, x);
      nir_def *round = nir_iadd_imm(
         b, nir_iand_imm(b, nir_ushr_imm(b, x, 16), 1), 0x7fff);
      nir_def *rounded = nir_ushr_imm(b, nir_iadd(b, x, round), 16);
      nir_def *nan = nir_ior_imm(b, nir_ushr_imm(b, x, 16), 0x40);
      nir_def *is_nan = nir_ult(b, nir_imm_int(b, 0x7f800000),
                                nir_iand_imm(b, x, 0x7fffffff));
      r = nir_u2u16(b, nir_bcsel(b, is_nan, nan, rounded));
   }
   nir_def_replace(&alu->def, r);
   return true;
}

bool
agx_nir_lower_bfloat16(nir_shader *nir)
{
   return nir_shader_alu_pass(nir, lower_bfloat16_instr,
                              nir_metadata_control_flow, NULL);
}
