/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "hk_shader.h"
#include "gravity/compiler/agx_apple9_ir.h"
#include "gravity/compiler/agx_apple9_profile.h"
#include "nir_builder.h"
#include "util/hash_table.h"
#include "util/u_debug.h"

/* Apple9 (G16G) executes 8x8x8 SIMD-group MMA across all 32 lanes with a
 * single uniform layout across A, B, C, and D and across all element types.
 * Each lane (sr2 = 0..31) owns 2 horizontally adjacent elements in the same
 * row:
 *   row  = ((lane & 16) >> 2) | ((lane >> 1) & 3)   in [0..7]
 *   col0 = ((lane &  8) >> 1) | ((lane &  1) << 1)  in {0, 2, 4, 6}
 *   elem[0] = (row, col0), elem[1] = (row, col0 + 1).
 */
#define HK_APPLE9_CMAT_DIM 8u
#define HK_APPLE9_CMAT_LEN 2u

struct hk_lower_cmat_ctx {
   struct hash_table *type_mapping;
};

struct hk_lower_cmat_impl_ctx {
   struct hk_lower_cmat_ctx *shader;
   nir_function_impl *impl;
   nir_def *lane;
   nir_def *row;
   nir_def *col0;
   nir_def *col0_half;
   nir_def *col1;
};

static bool
cmat_is_packed_16bit(struct glsl_cmat_description desc)
{
   return glsl_base_type_bit_size(desc.element_type) == 16;
}

static const struct glsl_type *
remap_matrix_type(struct hk_lower_cmat_ctx *ctx, const struct glsl_type *orig)
{
   struct hash_entry *entry = _mesa_hash_table_search(ctx->type_mapping, orig);
   if (entry)
      return entry->data;

   const struct glsl_type *new_type = orig;
   if (glsl_type_is_cmat(orig)) {
      struct glsl_cmat_description desc = *glsl_get_cmat_description(orig);
      assert(desc.rows == HK_APPLE9_CMAT_DIM && desc.cols == HK_APPLE9_CMAT_DIM);
      /* Store 16-bit cooperative matrices (f16/bf16) as a single packed u32
       * matching Apple9's native 0xCF MMA operand/result layout. This avoids
       * scalarized (phi_lo, phi_hi) pack/unpack round-trips across loop phis
       * and halves accumulator register/scratch footprint. */
      if (cmat_is_packed_16bit(desc))
         new_type = glsl_uint_type();
      else
         new_type = glsl_vector_type(desc.element_type, HK_APPLE9_CMAT_LEN);
   } else if (glsl_type_is_array(orig)) {
      const struct glsl_type *elem = glsl_get_array_element(orig);
      const struct glsl_type *new_elem = remap_matrix_type(ctx, elem);
      if (new_elem != elem) {
         new_type = glsl_array_type(new_elem, glsl_get_length(orig),
                                    glsl_get_explicit_stride(orig));
      }
   } else if (glsl_type_is_struct(orig)) {
      unsigned num_fields = glsl_get_length(orig);
      bool changed = false;
      for (unsigned i = 0; i < num_fields; ++i) {
         const struct glsl_type *ft = glsl_get_struct_field(orig, i);
         if (remap_matrix_type(ctx, ft) != ft) {
            changed = true;
            break;
         }
      }
      if (changed) {
         struct glsl_struct_field *fields =
            malloc(sizeof(*fields) * num_fields);
         if (!fields)
            return orig;
         for (unsigned i = 0; i < num_fields; ++i) {
            fields[i] = *glsl_get_struct_field_data(orig, i);
            fields[i].type = remap_matrix_type(ctx, fields[i].type);
         }
         new_type = glsl_struct_type(fields, num_fields,
                                     glsl_get_type_name(orig),
                                     glsl_struct_type_is_packed(orig));
         free(fields);
      }
   }

   _mesa_hash_table_insert(ctx->type_mapping, orig, (void *)new_type);
   return new_type;
}

static bool
remap_type_in_place(struct hk_lower_cmat_ctx *ctx, const struct glsl_type **type)
{
   const struct glsl_type *new_type = remap_matrix_type(ctx, *type);
   if (new_type == *type)
      return false;

   *type = new_type;
   return true;
}

static struct glsl_cmat_description
cmat_src_desc(nir_src src)
{
   return *glsl_get_cmat_description(nir_src_as_deref(src)->type);
}

static nir_def *
load_cmat_raw(nir_builder *b, nir_src src)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   struct glsl_cmat_description desc = *glsl_get_cmat_description(deref->type);

   if (cmat_is_packed_16bit(desc))
      return nir_build_load_deref(b, 1, 32, &deref->def, 0);

   return nir_build_load_deref(b, HK_APPLE9_CMAT_LEN,
                               glsl_base_type_bit_size(desc.element_type),
                               &deref->def, 0);
}

static void
store_cmat_raw(nir_builder *b, nir_src dst, nir_def *val)
{
   nir_store_deref(b, nir_src_as_deref(dst), val,
                   nir_component_mask(val->num_components));
}

static nir_def *
load_cmat_vec(nir_builder *b, nir_src src)
{
   struct glsl_cmat_description desc = cmat_src_desc(src);
   nir_def *raw = load_cmat_raw(b, src);
   if (cmat_is_packed_16bit(desc))
      return nir_unpack_bits(b, raw, 16);
   return raw;
}

static void
store_cmat_vec(nir_builder *b, nir_src dst, nir_def *vec)
{
   struct glsl_cmat_description desc = cmat_src_desc(dst);
   if (cmat_is_packed_16bit(desc))
      vec = nir_pack_bits(b, vec, 32);
   store_cmat_raw(b, dst, vec);
}

static nir_def *
convert_cmat_base_type(nir_builder *b, nir_def *src,
                       enum glsl_base_type src_type,
                       enum glsl_base_type dst_type)
{
   if (dst_type == src_type)
      return src;

   if (src_type == GLSL_TYPE_BFLOAT16) {
      src = nir_bf2f(b, src);
      return convert_cmat_base_type(b, src, GLSL_TYPE_FLOAT, dst_type);
   }
   if (dst_type == GLSL_TYPE_BFLOAT16) {
      src = convert_cmat_base_type(b, src, src_type, GLSL_TYPE_FLOAT);
      return nir_f2bf(b, src);
   }

   nir_op op = nir_type_conversion_op(
      nir_get_nir_type_for_glsl_base_type(src_type),
      nir_get_nir_type_for_glsl_base_type(dst_type),
      nir_rounding_mode_undef);
   return nir_build_alu1(b, op, src);
}

static enum agx_apple9_mma_type
glsl_to_apple9_mma_type(enum glsl_base_type type)
{
   switch (type) {
   case GLSL_TYPE_FLOAT:
      return AGX_APPLE9_MMA_F32;
   case GLSL_TYPE_FLOAT16:
      return AGX_APPLE9_MMA_F16;
   case GLSL_TYPE_BFLOAT16:
      return AGX_APPLE9_MMA_BF16;
   default:
      UNREACHABLE("Unsupported Apple9 cooperative matrix element type");
   }
}

static void
ensure_lane_coords(struct hk_lower_cmat_impl_ctx *ictx)
{
   if (ictx->row)
      return;

   /* SubgroupLocalInvocationId is invariant across the entire function;
    * compute lane -> (row, col0) once at entry so inner loops do not repeat
    * coordinate bitops on every cmat_load / cmat_store. */
   nir_builder b = nir_builder_at(nir_before_impl(ictx->impl));
   nir_def *lane = nir_load_subgroup_invocation(&b);
   ictx->lane = lane;
   ictx->row = nir_ior(&b, nir_ushr_imm(&b, nir_iand_imm(&b, lane, 16), 2),
                           nir_iand_imm(&b, nir_ushr_imm(&b, lane, 1), 3));
   ictx->col0_half = nir_ior(&b, nir_ushr_imm(&b, nir_iand_imm(&b, lane, 8), 2),
                                 nir_iand_imm(&b, lane, 1));
   ictx->col0 = nir_ishl_imm(&b, ictx->col0_half, 1);
   ictx->col1 = nir_ior_imm(&b, ictx->col0, 1);
}

static bool
lower_cmat_load_store(nir_builder *b, nir_intrinsic_instr *intr,
                      struct hk_lower_cmat_impl_ctx *ictx)
{
   const bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
   const struct glsl_cmat_description desc = cmat_src_desc(intr->src[!is_load]);
   const bool row_major =
      nir_intrinsic_matrix_layout(intr) == GLSL_MATRIX_LAYOUT_ROW_MAJOR;
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[is_load]);

   assert(glsl_type_is_vector_or_scalar(deref->type));
   const unsigned elem_size_B = glsl_base_type_bit_size(desc.element_type) / 8;
   const unsigned ptr_stride =
      (glsl_get_bit_size(deref->type) / 8) *
      glsl_get_vector_elements(deref->type);
   const unsigned idx_bits = deref->def.bit_size;
   const struct glsl_type *elem_type = glsl_scalar_type(desc.element_type);

   ensure_lane_coords(ictx);
   nir_def *row = ictx->row;
   nir_def *col0 = ictx->col0;
   nir_def *col0_half = ictx->col0_half;
   nir_def *col1 = ictx->col1;

   nir_deref_instr *base_deref =
      nir_build_deref_cast(b, &deref->def, deref->modes, deref->type,
                           ptr_stride);
   nir_def *stride = nir_u2uN(b, intr->src[2].ssa, idx_bits);

   if (row_major) {
      nir_def *row_off = nir_imul(b, nir_u2uN(b, row, idx_bits), stride);
      nir_deref_instr *row_deref =
         nir_build_deref_ptr_as_array(b, base_deref, row_off);

      /* Each lane owns two horizontally adjacent elements at even col0
       * (0, 2, 4, 6), forming one contiguous pair at col0_half = col0 >> 1.
       * Casting without forcing cast.align_mul preserves the true pointer/row
       * alignment: 4B-aligned 16-bit pairs lower to a single 32-bit load/store
       * (and 8B-aligned 32-bit pairs to a single 64-bit load/store), while
       * nir_lower_mem_access_bit_sizes safely splits any less-aligned access. */
      const struct glsl_type *pair_type =
         cmat_is_packed_16bit(desc)
            ? glsl_uint_type()
            : glsl_vector_type(desc.element_type, HK_APPLE9_CMAT_LEN);
      unsigned pair_stride = elem_size_B * HK_APPLE9_CMAT_LEN;
      nir_deref_instr *pair_row =
         nir_build_deref_cast(b, &row_deref->def, deref->modes, pair_type,
                              pair_stride);
      nir_deref_instr *e =
         nir_build_deref_ptr_as_array(b, pair_row,
                                      nir_u2uN(b, col0_half, idx_bits));
      if (is_load) {
         nir_def *val = nir_load_deref_with_access(b, e, access);
         store_cmat_raw(b, intr->src[0], val);
      } else {
         nir_def *val = load_cmat_raw(b, intr->src[1]);
         nir_store_deref_with_access(b, e, val,
                                     nir_component_mask(val->num_components),
                                     access);
      }
      nir_instr_remove(&intr->instr);
      return true;
   }

   nir_def *elems[HK_APPLE9_CMAT_LEN];
   if (!is_load) {
      nir_def *src = load_cmat_vec(b, intr->src[!is_load]);
      for (unsigned p = 0; p < HK_APPLE9_CMAT_LEN; ++p)
         elems[p] = nir_channel(b, src, p);
   }

   for (unsigned p = 0; p < HK_APPLE9_CMAT_LEN; ++p) {
      nir_def *col = p ? col1 : col0;
      nir_def *col_off = nir_imul(b, nir_u2uN(b, col, idx_bits), stride);
      nir_deref_instr *e = nir_build_deref_ptr_as_array(b, base_deref, col_off);
      e = nir_build_deref_cast(b, &e->def, deref->modes, elem_type,
                               elem_size_B);
      e = nir_build_deref_ptr_as_array(b, e, nir_u2uN(b, row, idx_bits));

      if (is_load)
         elems[p] = nir_load_deref_with_access(b, e, access);
      else
         nir_store_deref_with_access(b, e, elems[p], 1, access);
   }

   if (is_load)
      store_cmat_vec(b, intr->src[0], nir_vec(b, elems, HK_APPLE9_CMAT_LEN));

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_cmat_get_coordinate(nir_builder *b, nir_intrinsic_instr *intr,
                          struct hk_lower_cmat_impl_ctx *ictx)
{
   ensure_lane_coords(ictx);
   nir_def *col = nir_iadd(b, ictx->col0, intr->src[0].ssa);
   nir_def_replace(&intr->def, nir_vec2(b, ictx->row, col));
   return true;
}

/* In-register 8x8 transpose on Apple9's uniform lane layout:
 *   lane(r, c) = (r2 << 4) | (c2 << 3) | (r1 << 2) | (r0 << 1) | c1, elem = c0.
 * Step 1 transposes each 2x2 sub-block via shuffle_xor(2) (exchanging r0).
 * Step 2 permutes lanes via the involution swapping (b4<->b3) and (b2<->b0). */
static bool
lower_cmat_transpose(nir_builder *b, nir_intrinsic_instr *intr,
                     struct hk_lower_cmat_impl_ctx *ictx)
{
   struct glsl_cmat_description dst_desc = cmat_src_desc(intr->src[0]);
   struct glsl_cmat_description src_desc = cmat_src_desc(intr->src[1]);
   ensure_lane_coords(ictx);

   nir_def *src = load_cmat_vec(b, intr->src[1]);
   nir_def *e0 = nir_channel(b, src, 0);
   nir_def *e1 = nir_channel(b, src, 1);

   nir_def *lane = ictx->lane;
   nir_def *odd_row = nir_ine_imm(b, nir_iand_imm(b, lane, 2), 0);
   nir_def *pick = nir_bcsel(b, odd_row, e0, e1);
   nir_def *swapped = nir_shuffle_xor(b, pick, nir_imm_int(b, 2));
   nir_def *t0 = nir_bcsel(b, odd_row, swapped, e0);
   nir_def *t1 = nir_bcsel(b, odd_row, e1, swapped);

   nir_def *perm_lane =
      nir_ior(b,
              nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, lane, 8), 1),
                         nir_ushr_imm(b, nir_iand_imm(b, lane, 16), 1)),
              nir_ior(b,
                      nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, lane, 1), 2),
                                 nir_iand_imm(b, lane, 2)),
                      nir_ushr_imm(b, nir_iand_imm(b, lane, 4), 2)));

   if (cmat_is_packed_16bit(src_desc) &&
       dst_desc.element_type == src_desc.element_type) {
      nir_def *packed = nir_pack_bits(b, nir_vec2(b, t0, t1), 32);
      nir_def *out = nir_shuffle(b, packed, perm_lane);
      store_cmat_raw(b, intr->src[0], out);
   } else {
      nir_def *d0 = nir_shuffle(b, t0, perm_lane);
      nir_def *d1 = nir_shuffle(b, t1, perm_lane);
      nir_def *res = nir_vec2(b, d0, d1);
      if (dst_desc.element_type != src_desc.element_type) {
         b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
         res = convert_cmat_base_type(b, res, src_desc.element_type,
                                      dst_desc.element_type);
         b->fp_math_ctrl = nir_fp_fast_math;
      }
      store_cmat_vec(b, intr->src[0], res);
   }

   nir_instr_remove(&intr->instr);
   return true;
}

static nir_def *
call_cmat_combine_fn(nir_builder *b, nir_function *fnptr,
                     nir_deref_instr *tmp_deref, nir_def *a, nir_def *b_val)
{
   nir_call(b, fnptr, &tmp_deref->def, a, b_val);
   return nir_load_deref(b, tmp_deref);
}

static bool
lower_cmat_per_element_op_call(nir_builder *b, nir_cmat_call_instr *call,
                               struct hk_lower_cmat_impl_ctx *ictx)
{
   ensure_lane_coords(ictx);
   nir_deref_instr *dst_deref = nir_src_as_deref(call->params[0]);
   nir_function *fnptr = call->callee;

   /* Pre-load source and any extra cmat parameters before writing dst so
    * in-place aliasing (dst == src or dst == extra_cmat) is safe. */
   nir_def *src = load_cmat_vec(b, call->params[3]);
   nir_def **extra_cmats = NULL;
   if (call->num_params > 4) {
      extra_cmats = calloc(call->num_params, sizeof(*extra_cmats));
      for (unsigned j = 4; j < call->num_params; j++) {
         nir_deref_instr *deref = nir_src_as_deref(call->params[j]);
         if (deref && glsl_type_is_cmat(deref->type))
            extra_cmats[j] = load_cmat_vec(b, call->params[j]);
      }
   }

   nir_variable *elem_tmp = nir_local_variable_create(
      b->impl, glsl_get_cmat_element(dst_deref->type), "cmat_elem_tmp");
   nir_deref_instr *elem_deref = nir_build_deref_var(b, elem_tmp);

   nir_def *comps[HK_APPLE9_CMAT_LEN];
   for (unsigned p = 0; p < HK_APPLE9_CMAT_LEN; p++) {
      nir_call_instr *new_call = nir_call_instr_create(b->shader, fnptr);
      nir_def *row_val = nir_iadd(b, call->params[1].ssa, ictx->row);
      nir_def *col_val =
         nir_iadd(b, call->params[2].ssa, p ? ictx->col1 : ictx->col0);

      new_call->params[0] = nir_src_for_ssa(&elem_deref->def);
      new_call->params[1] = nir_src_for_ssa(row_val);
      new_call->params[2] = nir_src_for_ssa(col_val);
      new_call->params[3] = nir_src_for_ssa(nir_channel(b, src, p));

      for (unsigned j = 4; j < call->num_params; j++) {
         if (extra_cmats && extra_cmats[j])
            new_call->params[j] =
               nir_src_for_ssa(nir_channel(b, extra_cmats[j], p));
         else
            new_call->params[j] = nir_src_for_ssa(call->params[j].ssa);
      }

      nir_builder_instr_insert(b, &new_call->instr);
      comps[p] = nir_load_deref(b, elem_deref);
   }

   free(extra_cmats);
   store_cmat_vec(b, call->params[0], nir_vec(b, comps, HK_APPLE9_CMAT_LEN));
   nir_instr_remove(&call->instr);
   return true;
}

static bool
lower_cmat_reduce_call(nir_builder *b, nir_cmat_call_instr *call)
{
   nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
   nir_function *fnptr = call->callee;
   nir_def *src = load_cmat_vec(b, call->params[1]);

   assert(!(reduce & NIR_CMAT_REDUCE_2X2));

   nir_variable *tmp_var = nir_local_variable_create(
      b->impl, glsl_get_bare_type(fnptr->params[0].type), "cmat_reduce_tmp");
   nir_deref_instr *tmp_deref = nir_build_deref_var(b, tmp_var);

   nir_def *e0 = nir_channel(b, src, 0);
   nir_def *e1 = nir_channel(b, src, 1);

   /* Row reduction across all 8 columns: intra-lane (e0, e1), then xor 1
    * (cols {0,1}<->{2,3} and {4,5}<->{6,7}), then xor 8 (cols {0..3}<->{4..7}). */
   if (reduce & NIR_CMAT_REDUCE_ROW) {
      nir_def *v = call_cmat_combine_fn(b, fnptr, tmp_deref, e0, e1);
      v = call_cmat_combine_fn(b, fnptr, tmp_deref, v,
                               nir_shuffle_xor(b, v, nir_imm_int(b, 1)));
      v = call_cmat_combine_fn(b, fnptr, tmp_deref, v,
                               nir_shuffle_xor(b, v, nir_imm_int(b, 8)));
      e0 = v;
      e1 = v;
   }

   /* Column reduction across all 8 rows: xor 2 (bit 0 of row), xor 4 (bit 1),
    * xor 16 (bit 2). When ROW was also set, e0 == e1 so only reduce once. */
   if (reduce & NIR_CMAT_REDUCE_COLUMN) {
      if (reduce & NIR_CMAT_REDUCE_ROW) {
         nir_def *v = e0;
         v = call_cmat_combine_fn(b, fnptr, tmp_deref, v,
                                  nir_shuffle_xor(b, v, nir_imm_int(b, 2)));
         v = call_cmat_combine_fn(b, fnptr, tmp_deref, v,
                                  nir_shuffle_xor(b, v, nir_imm_int(b, 4)));
         v = call_cmat_combine_fn(b, fnptr, tmp_deref, v,
                                  nir_shuffle_xor(b, v, nir_imm_int(b, 16)));
         e0 = v;
         e1 = v;
      } else {
         nir_def *elems[2] = {e0, e1};
         for (unsigned p = 0; p < HK_APPLE9_CMAT_LEN; p++) {
            nir_def *v = elems[p];
            v = call_cmat_combine_fn(b, fnptr, tmp_deref, v,
                                     nir_shuffle_xor(b, v, nir_imm_int(b, 2)));
            v = call_cmat_combine_fn(b, fnptr, tmp_deref, v,
                                     nir_shuffle_xor(b, v, nir_imm_int(b, 4)));
            v = call_cmat_combine_fn(b, fnptr, tmp_deref, v,
                                     nir_shuffle_xor(b, v, nir_imm_int(b, 16)));
            elems[p] = v;
         }
         e0 = elems[0];
         e1 = elems[1];
      }
   }

   store_cmat_vec(b, call->params[0], nir_vec2(b, e0, e1));
   nir_instr_remove(&call->instr);
   return true;
}

static bool
lower_cmat_reduce_finish_call(nir_builder *b, nir_cmat_call_instr *call)
{
   nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
   nir_function *fnptr = call->callee;
   nir_def *src0 = load_cmat_vec(b, call->params[1]);
   nir_def *src1 = load_cmat_vec(b, call->params[2]);

   nir_variable *tmp_var = nir_local_variable_create(
      b->impl, glsl_get_bare_type(fnptr->params[0].type), "cmat_redfin_tmp");
   nir_deref_instr *tmp_deref = nir_build_deref_var(b, tmp_var);

   nir_def *d0, *d1;
   if (reduce & NIR_CMAT_REDUCE_ROW) {
      /* All columns in a row hold the same value after row reduction. */
      d0 = call_cmat_combine_fn(b, fnptr, tmp_deref,
                                nir_channel(b, src0, 0),
                                nir_channel(b, src1, 0));
      d1 = d0;
   } else {
      d0 = call_cmat_combine_fn(b, fnptr, tmp_deref,
                                nir_channel(b, src0, 0),
                                nir_channel(b, src1, 0));
      d1 = call_cmat_combine_fn(b, fnptr, tmp_deref,
                                nir_channel(b, src0, 1),
                                nir_channel(b, src1, 1));
   }

   store_cmat_vec(b, call->params[0], nir_vec2(b, d0, d1));
   nir_instr_remove(&call->instr);
   return true;
}

/* 2x2 reduction of four 8x8 tiles (16x16 total) into one 8x8 tile:
 * For each quadrant m in {0..3}, reduce horizontally intra-lane then vertically
 * via shuffle_xor(2), pack left/right quadrants across r0=(lane&2)!=0, and
 * gather into each destination lane (R2, C2, R1, R0, C1) in 4 shuffles. */
static bool
lower_cmat_reduce_2x2_call(nir_builder *b, nir_cmat_call_instr *call,
                           struct hk_lower_cmat_impl_ctx *ictx)
{
   ensure_lane_coords(ictx);
   nir_function *fnptr = call->callee;

   nir_variable *tmp_var = nir_local_variable_create(
      b->impl, glsl_get_bare_type(fnptr->params[0].type), "cmat_red2x2_tmp");
   nir_deref_instr *tmp_deref = nir_build_deref_var(b, tmp_var);

   nir_def *v[4];
   for (unsigned m = 0; m < 4; m++) {
      nir_def *s = load_cmat_vec(b, call->params[m + 1]);
      nir_def *h = call_cmat_combine_fn(b, fnptr, tmp_deref,
                                        nir_channel(b, s, 0),
                                        nir_channel(b, s, 1));
      v[m] = call_cmat_combine_fn(b, fnptr, tmp_deref, h,
                                  nir_shuffle_xor(b, h, nir_imm_int(b, 2)));
   }

   nir_def *lane = ictx->lane;
   nir_def *odd_r0 = nir_ine_imm(b, nir_iand_imm(b, lane, 2), 0);
   nir_def *top_pack = nir_bcsel(b, odd_r0, v[1], v[0]);
   nir_def *bot_pack = nir_bcsel(b, odd_r0, v[3], v[2]);

   nir_def *src_lane_0 =
      nir_ior(b,
              nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, lane, 4), 2),
                         nir_ishl_imm(b, nir_iand_imm(b, lane, 1), 3)),
              nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, lane, 2), 1),
                         nir_ushr_imm(b, nir_iand_imm(b, lane, 8), 2)));
   nir_def *src_lane_1 = nir_ior_imm(b, src_lane_0, 1);

   nir_def *is_bot = nir_ine_imm(b, nir_iand_imm(b, lane, 16), 0);
   nir_def *d0 = nir_bcsel(b, is_bot,
                           nir_shuffle(b, bot_pack, src_lane_0),
                           nir_shuffle(b, top_pack, src_lane_0));
   nir_def *d1 = nir_bcsel(b, is_bot,
                           nir_shuffle(b, bot_pack, src_lane_1),
                           nir_shuffle(b, top_pack, src_lane_1));

   store_cmat_vec(b, call->params[0], nir_vec2(b, d0, d1));
   nir_instr_remove(&call->instr);
   return true;
}

static bool
scalar_is_const_u32(nir_def *def, unsigned comp, uint32_t *val_out)
{
   nir_scalar s = nir_scalar_resolved(def, comp);
   if (!nir_scalar_is_const(s))
      return false;
   *val_out = nir_scalar_as_uint(s);
   return true;
}

static bool
tensor_is_contiguous_row_major_2d(const struct nir_calc_tensor_info *info)
{
   if (info->decode_fnptr || info->view ||
       info->clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED ||
       info->spans->num_components != 2)
      return false;

   uint32_t bs0 = 0, bs1 = 0, stride1 = 0, span1 = 0;
   if (!scalar_is_const_u32(info->block_sizes, 0, &bs0) || bs0 != 1 ||
       !scalar_is_const_u32(info->block_sizes, 1, &bs1) || bs1 != 1 ||
       !scalar_is_const_u32(info->strides, 1, &stride1) || stride1 != 1 ||
       !scalar_is_const_u32(info->spans, 1, &span1) || span1 < 2 ||
       (span1 & 1u) != 0)
      return false;

   return true;
}

static bool
lower_cmat_tensor_load_store(nir_builder *b, nir_cmat_call_instr *call,
                             struct hk_lower_cmat_impl_ctx *ictx)
{
   ensure_lane_coords(ictx);
   const bool is_load = call->op != nir_cmat_call_op_tensor_store;
   nir_deref_instr *cmat_deref = nir_src_as_deref(call->params[!is_load]);
   const struct glsl_cmat_description desc =
      *glsl_get_cmat_description(cmat_deref->type);
   const unsigned elem_bits = glsl_base_type_bit_size(desc.element_type);
   const unsigned elem_size_B = elem_bits / 8;
   nir_deref_instr *deref = nir_src_as_deref(call->params[is_load]);

   struct nir_calc_tensor_info info = {0};
   nir_calc_tensor_derefs_init(b, &info, call);

   if (info.decode_fnptr &&
       nir_deref_mode_is_one_of(deref, nir_var_mem_ssbo | nir_var_mem_ubo)) {
      nir_def *addr = nir_deref_buffer_address(b, 1, 64, &deref->def);
      deref = nir_build_deref_cast(b, addr, nir_var_mem_global, deref->type,
                                   elem_size_B);
   }

   nir_if *store_sg_guard = NULL;
   if (!is_load && info.wg) {
      nir_def *sgid = nir_load_subgroup_id(b);
      unsigned sg_total =
         MAX2(1u, (unsigned)info.inner_rows * (unsigned)info.inner_cols);
      nir_def *sg_valid;
      if (desc.use == GLSL_CMAT_USE_B) {
         sg_valid = nir_ult_imm(b, sgid, MAX2(1u, (unsigned)info.inner_cols));
      } else if (desc.use == GLSL_CMAT_USE_A && info.inner_cols > 1) {
         sg_valid = nir_iand(b, nir_ult_imm(b, sgid, sg_total),
                             nir_ieq_imm(b, nir_umod_imm(b, sgid, info.inner_cols), 0));
      } else {
         sg_valid = nir_ult_imm(b, sgid, sg_total);
      }
      store_sg_guard = nir_push_if(b, sg_valid);
   }

   /* Fast path: unclamped, non-decoded, contiguous row-major 2D tensor.
    * Each lane owns horizontally adjacent (row, col0) and (row, col0 + 1), so
    * compute the address once and emit a single packed 32-bit/64-bit access. */
   if (tensor_is_contiguous_row_major_2d(&info)) {
      nir_deref_instr *iter_deref = deref;
      nir_calc_tensor_derefs(b, &info, ictx->row, ictx->col0, &iter_deref);

      const struct glsl_type *pair_type =
         cmat_is_packed_16bit(desc)
            ? glsl_uint_type()
            : glsl_vector_type(desc.element_type, HK_APPLE9_CMAT_LEN);
      nir_deref_instr *pair_deref =
         nir_build_deref_cast(b, &iter_deref->def, iter_deref->modes,
                              pair_type, elem_size_B * HK_APPLE9_CMAT_LEN);
      if (is_load) {
         nir_def *val = nir_load_deref(b, pair_deref);
         store_cmat_raw(b, call->params[0], val);
      } else {
         nir_def *val = load_cmat_raw(b, call->params[1]);
         nir_store_deref(b, pair_deref, val,
                         nir_component_mask(val->num_components));
      }

      if (store_sg_guard)
         nir_pop_if(b, store_sg_guard);
      nir_instr_remove(&call->instr);
      return true;
   }

   nir_def *elems[HK_APPLE9_CMAT_LEN];
   nir_def *clips[HK_APPLE9_CMAT_LEN] = {NULL, NULL};
   if (is_load) {
      if (info.view) {
         if (info.row_dyn_offset || info.col_dyn_offset) {
            for (unsigned p = 0; p < HK_APPLE9_CMAT_LEN; p++)
               clips[p] = nir_undef(b, 1, elem_bits);
         } else {
            nir_def *clip_src = load_cmat_vec(b, call->params[4]);
            for (unsigned p = 0; p < HK_APPLE9_CMAT_LEN; p++)
               clips[p] = nir_channel(b, clip_src, p);
         }
      }
   } else {
      nir_def *src = load_cmat_vec(b, call->params[1]);
      for (unsigned p = 0; p < HK_APPLE9_CMAT_LEN; p++)
         elems[p] = nir_channel(b, src, p);
   }

   for (unsigned p = 0; p < HK_APPLE9_CMAT_LEN; p++) {
      info.clipped_if = NULL;
      nir_deref_instr *iter_deref = deref;
      nir_def *col_offset = p ? ictx->col1 : ictx->col0;
      nir_def *idx =
         nir_calc_tensor_derefs(b, &info, ictx->row, col_offset, &iter_deref);

      if (!info.decode_fnptr) {
         if (is_load) {
            if (info.clamp_mode == NIR_TENSOR_CLAMP_CONSTANT &&
                info.clamp_value) {
               nir_if *load_if = nir_push_if(b, nir_inot(b, info.do_clamp));
               nir_def *loaded = nir_load_deref(b, iter_deref);
               nir_push_else(b, load_if);
               nir_def *clamped = nir_u2uN(b, info.clamp_value, elem_bits);
               nir_pop_if(b, load_if);
               elems[p] = nir_if_phi(b, loaded, clamped);
            } else {
               elems[p] = nir_load_deref(b, iter_deref);
            }
         } else {
            if (info.clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED) {
               nir_if *store_if = nir_push_if(b, nir_inot(b, info.do_clamp));
               nir_store_deref(b, iter_deref, elems[p], 1);
               nir_pop_if(b, store_if);
            } else {
               nir_store_deref(b, iter_deref, elems[p], 1);
            }
         }
      } else {
         if (info.clamp_mode == NIR_TENSOR_CLAMP_CONSTANT && info.clamp_value) {
            elems[p] = nir_bcsel(b, info.do_clamp,
                                 nir_u2uN(b, info.clamp_value, elem_bits), idx);
         } else {
            elems[p] = idx;
         }
      }

      if (info.clipped_if) {
         nir_push_else(b, info.clipped_if);
         nir_pop_if(b, info.clipped_if);
         if (is_load)
            elems[p] = nir_if_phi(b, elems[p], clips[p]);
      }
   }

   if (store_sg_guard)
      nir_pop_if(b, store_sg_guard);

   if (is_load)
      store_cmat_vec(b, call->params[0],
                     nir_vec(b, elems, HK_APPLE9_CMAT_LEN));

   nir_instr_remove(&call->instr);
   return true;
}

static bool
lower_cmat_instr(nir_builder *b, nir_instr *instr,
                 struct hk_lower_cmat_impl_ctx *ictx)
{
   /* Processed in reverse so cmat intrinsics still see original cmat derefs. */
   if (instr->type == nir_instr_type_deref) {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      return remap_type_in_place(ictx->shader, &deref->type);
   }

   if (instr->type == nir_instr_type_cmat_call) {
      nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
      b->cursor = nir_before_instr(instr);
      switch (call->op) {
      case nir_cmat_call_op_per_element_op:
         return lower_cmat_per_element_op_call(b, call, ictx);
      case nir_cmat_call_op_reduce:
         return lower_cmat_reduce_call(b, call);
      case nir_cmat_call_op_reduce_finish:
         return lower_cmat_reduce_finish_call(b, call);
      case nir_cmat_call_op_reduce_2x2:
         return lower_cmat_reduce_2x2_call(b, call, ictx);
      case nir_cmat_call_op_tensor_load:
      case nir_cmat_call_op_tensor_store:
         return lower_cmat_tensor_load_store(b, call, ictx);
      default:
         UNREACHABLE("Unsupported cmat_call op");
      }
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   b->cursor = nir_before_instr(instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_cmat_construct: {
      nir_def *r = nir_replicate(b, intr->src[1].ssa, HK_APPLE9_CMAT_LEN);
      store_cmat_vec(b, intr->src[0], r);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_length: {
      nir_def_replace(&intr->def, nir_imm_int(b, HK_APPLE9_CMAT_LEN));
      return true;
   }

   case nir_intrinsic_cmat_get_coordinate:
      return lower_cmat_get_coordinate(b, intr, ictx);

   case nir_intrinsic_cmat_transpose:
      return lower_cmat_transpose(b, intr, ictx);

   case nir_intrinsic_cmat_extract: {
      nir_def *mat = load_cmat_vec(b, intr->src[0]);
      nir_def *elem = nir_vector_extract(b, mat, intr->src[1].ssa);
      nir_def_replace(&intr->def, elem);
      return true;
   }

   case nir_intrinsic_cmat_insert: {
      nir_def *mat = load_cmat_vec(b, intr->src[2]);
      nir_def *r =
         nir_vector_insert(b, mat, intr->src[1].ssa, intr->src[3].ssa);
      store_cmat_vec(b, intr->src[0], r);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_copy: {
      nir_build_copy_deref(b, intr->src[0].ssa, intr->src[1].ssa);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_load:
   case nir_intrinsic_cmat_store:
      return lower_cmat_load_store(b, intr, ictx);

   case nir_intrinsic_cmat_muladd: {
      struct glsl_cmat_description dst_desc = cmat_src_desc(intr->src[0]);
      struct glsl_cmat_description a_desc = cmat_src_desc(intr->src[1]);
      struct glsl_cmat_description b_desc = cmat_src_desc(intr->src[2]);
      struct glsl_cmat_description c_desc = cmat_src_desc(intr->src[3]);

      enum agx_apple9_mma_type ty_a = glsl_to_apple9_mma_type(a_desc.element_type);
      enum agx_apple9_mma_type ty_b = glsl_to_apple9_mma_type(b_desc.element_type);
      enum agx_apple9_mma_type ty_c = glsl_to_apple9_mma_type(c_desc.element_type);
      /* Apple9 has no BF16-destination MMA encoding: accumulate in FP32 and
       * round both lanes back to bfloat16 via native fadd.bfloat. */
      enum agx_apple9_mma_type ty_dst =
         dst_desc.element_type == GLSL_TYPE_BFLOAT16
            ? AGX_APPLE9_MMA_F32
            : glsl_to_apple9_mma_type(dst_desc.element_type);

      /* Raw storage is already packed u32 for 16-bit types and vec2<f32> for
       * FP32, matching cmat_muladd_agx directly with zero bit-packing. */
      nir_def *a = load_cmat_raw(b, intr->src[1]);
      nir_def *b_mat = load_cmat_raw(b, intr->src[2]);
      nir_def *c = load_cmat_raw(b, intr->src[3]);

      unsigned dst_comps = agx_apple9_mma_type_gprs(ty_dst);
      uint32_t flags = agx_apple9_mma_flags(ty_a, ty_b, ty_c, ty_dst, true);
      nir_def *d =
         nir_cmat_muladd_agx(b, dst_comps, a, b_mat, c, .flags = flags);

      if (dst_desc.element_type == GLSL_TYPE_BFLOAT16)
         d = nir_pack_bits(b, nir_f2bf(b, d), 32);

      store_cmat_raw(b, intr->src[0], d);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_unary_op:
   case nir_intrinsic_cmat_binary_op:
   case nir_intrinsic_cmat_scalar_op: {
      struct glsl_cmat_description desc = cmat_src_desc(intr->src[0]);
      bool is_bf16 = desc.element_type == GLSL_TYPE_BFLOAT16;
      nir_def *a = load_cmat_vec(b, intr->src[1]);
      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);

      if (is_bf16)
         a = nir_bf2f(b, a);

      nir_def *r;
      if (intr->intrinsic == nir_intrinsic_cmat_unary_op) {
         r = nir_build_alu1(b, nir_intrinsic_alu_op(intr), a);
      } else {
         nir_def *y = intr->intrinsic == nir_intrinsic_cmat_binary_op
                         ? load_cmat_vec(b, intr->src[2])
                         : intr->src[2].ssa;
         if (is_bf16)
            y = nir_bf2f(b, y);
         r = nir_build_alu2(b, nir_intrinsic_alu_op(intr), a, y);
      }

      if (is_bf16)
         r = nir_f2bf(b, r);

      b->fp_math_ctrl = nir_fp_fast_math;
      store_cmat_vec(b, intr->src[0], r);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_bitcast: {
      store_cmat_raw(b, intr->src[0], load_cmat_raw(b, intr->src[1]));
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_convert: {
      struct glsl_cmat_description dst = cmat_src_desc(intr->src[0]);
      struct glsl_cmat_description src = cmat_src_desc(intr->src[1]);

      if (dst.element_type == src.element_type) {
         store_cmat_raw(b, intr->src[0], load_cmat_raw(b, intr->src[1]));
      } else {
         nir_def *ret = load_cmat_vec(b, intr->src[1]);
         b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
         ret = convert_cmat_base_type(b, ret, src.element_type,
                                      dst.element_type);
         b->fp_math_ctrl = nir_fp_fast_math;
         store_cmat_vec(b, intr->src[0], ret);
      }

      nir_instr_remove(instr);
      return true;
   }

   default:
      return false;
   }
}

static bool
lower_cmat_impl(nir_function_impl *impl, struct hk_lower_cmat_ctx *ctx)
{
   bool progress = false;

   nir_foreach_function_temp_variable(var, impl) {
      if (remap_type_in_place(ctx, &var->type))
         progress = true;
   }

   struct hk_lower_cmat_impl_ctx ictx = {
      .shader = ctx,
      .impl = impl,
   };

   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_reverse_safe(block, impl) {
      nir_foreach_instr_reverse_safe(instr, block) {
         if (lower_cmat_instr(&b, instr, &ictx))
            progress = true;
      }
   }

   return nir_progress(progress, impl, nir_metadata_none);
}

bool
hk_nir_lower_cooperative_matrix_with_staging(nir_shader *nir, bool stage_wg_ab)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE ||
       !nir->info.cs.has_cooperative_matrix ||
       !nir_cooperative_matrix_subgroup_count(nir))
      return false;

   /* Fold specialization constants and prune dead branches inside decode/
    * callback helpers before tensor lowering inspects decode_fnptr derefs. */
   bool progress = false;
   NIR_PASS(progress, nir, nir_opt_constant_folding);
   NIR_PASS(progress, nir, nir_opt_dead_cf);

   /* Split struct-typed local/shader-temp variables before dimension splitting
    * so cooperative matrix members inside structs are split cleanly, promote
    * non-cmat scalars (tensor view clip constants, k/v_use_decode flags) to
    * SSA, and fold/prune dead branches to convergence before splitting/staging. */
   NIR_PASS(progress, nir, nir_split_var_copies);
   NIR_PASS(progress, nir, nir_split_struct_vars,
            nir_var_function_temp | nir_var_shader_temp);
   NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
   for (unsigned iter = 0; iter < 4; iter++) {
      bool cf_progress = false;
      NIR_PASS(cf_progress, nir, nir_opt_copy_prop);
      NIR_PASS(cf_progress, nir, nir_opt_constant_folding);
      NIR_PASS(cf_progress, nir, nir_opt_dce);
      NIR_PASS(cf_progress, nir, nir_opt_dead_cf);
      progress |= cf_progress;
      if (!cf_progress)
         break;
   }


   struct nir_lower_coopmat_args args = {
      .m_gran = HK_APPLE9_CMAT_DIM,
      .n_gran = HK_APPLE9_CMAT_DIM,
      .k_gran = HK_APPLE9_CMAT_DIM,
      .shared_row_pad_bytes = 16,
      .max_shared_scratch_bytes = AGX_APPLE9_MAX_SHARED_BYTES,
      .stage_wg_ab = stage_wg_ab,
      .stage_target_shared_bytes = 20480,
      .direct_unshared_a_shuffle_8x8 = stage_wg_ab,
   };
   bool split_progress =
      nir_lower_cooperative_matrix_flexible_dimensions(nir, &args);
   progress |= split_progress;
   NIR_PASS(progress, nir, nir_opt_deref);
   NIR_PASS(progress, nir, nir_opt_dce);
   NIR_PASS(progress, nir, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp, NULL);

   struct hk_lower_cmat_ctx ctx = {
      .type_mapping = _mesa_pointer_hash_table_create(NULL),
   };

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_temp) {
      if (remap_type_in_place(&ctx, &var->type))
         progress = true;
   }

   nir_foreach_function_impl(impl, nir) {
      if (lower_cmat_impl(impl, &ctx))
         progress = true;
   }

   _mesa_hash_table_destroy(ctx.type_mapping, NULL);
   return progress;
}

DEBUG_GET_ONCE_OPTION(coopmat_stage, "HK_APPLE9_COOPMAT2_STAGE", "1")

bool
hk_nir_lower_cooperative_matrix(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE ||
       !nir->info.cs.has_cooperative_matrix)
      return false;

   return hk_nir_lower_cooperative_matrix_with_staging(
      nir, atoi(debug_get_option_coopmat_stage()) != 0);
}
