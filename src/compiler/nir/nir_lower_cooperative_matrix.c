/*
 * Copyright © 2025 Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#include "nir.h"
#include "nir_deref.h"
#include "nir_builder.h"
#include "util/set.h"

/*
 * Lower flexible size cooperative matrix operations down to operations at the supported granularity.
 */

/*
 * Subgroup scope matricies with flexible dimensions just get split into outer rows and columns.
 * For Workgroup scope matricies there are inner and outer splits.
 * Inner split is a shape based on the number of subgroups in a workgroup.
 * If the WG matrix dimension exceeds the inner split then the
 * outer split handles the workgroup pieces inside the complete matrix.
 */
struct split_box {
   unsigned outer_rows;
   unsigned outer_cols;
   unsigned inner_rows;
   unsigned inner_cols;
   bool wg_split;
};

struct split_var_info {
   struct split_box c_box;
};

struct split_mat {
   struct split_box box;
   struct glsl_cmat_description desc;
   struct glsl_cmat_description orig_desc;
   nir_variable **split_vars;
};

struct split_info {
   struct hash_table *split_var_info;
   struct hash_table *split_mats;
   struct set *consumed_instrs;
   unsigned m_gran;
   unsigned n_gran;
   unsigned k_gran;
   unsigned num_sg_mat_per_wg;
   unsigned inner_box_rows;
   unsigned inner_box_cols;
   unsigned shared_row_pad_bytes;
   unsigned max_shared_scratch_bytes;
   unsigned existing_shared_bytes;
   unsigned stage_target_shared_bytes;
   bool stage_wg_ab;
   bool direct_unshared_a_shuffle_8x8;
   nir_variable *shared_scratch;
   unsigned shared_scratch_bytes;
};

static struct split_var_info *find_var_info(struct hash_table *split_var_info,
                                            const nir_variable *var)
{
   if (!var)
      return NULL;
   struct hash_entry *entry = _mesa_hash_table_search(split_var_info, var);
   return entry ? entry->data : NULL;
}

static unsigned
shared_scratch_budget(const struct split_info *info, unsigned total_cap)
{
   if (!total_cap)
      return UINT32_MAX;
   if (total_cap <= info->existing_shared_bytes)
      return 0;
   return total_cap - info->existing_shared_bytes;
}

static unsigned
shared_row_stride(const struct split_info *info, unsigned cols,
                  unsigned num_rows, unsigned elem_bytes)
{
   if (!info->shared_row_pad_bytes || !elem_bytes)
      return cols;

   unsigned pad_bytes = info->shared_row_pad_bytes;
   unsigned row_bytes = cols * elem_bytes;
   /* An odd multiple of pad_bytes (e.g. 16 B on 32-bank x 4 B shmem) is
    * already bank-conflict-free for 8x8 tiles without extra padding. */
   if (row_bytes % (2 * pad_bytes) == pad_bytes)
      return cols;

   unsigned pad_elems = DIV_ROUND_UP(pad_bytes, elem_bytes);
   unsigned padded_cols = cols + pad_elems;
   unsigned budget = shared_scratch_budget(info, info->max_shared_scratch_bytes);
   if (info->max_shared_scratch_bytes &&
       (uint64_t)num_rows * padded_cols * elem_bytes > budget)
      return cols;
   return padded_cols;
}

static nir_deref_instr *
get_shared_scratch_offset_deref(nir_builder *b, struct split_info *info,
                                enum glsl_base_type elem_type,
                                unsigned byte_offset, unsigned total_bytes)
{
   unsigned elem_bytes = glsl_base_type_bit_size(elem_type) / 8;
   unsigned needed_bytes = ALIGN_POT(total_bytes, 16);
   info->shared_scratch_bytes = MAX2(info->shared_scratch_bytes, needed_bytes);

   if (!info->shared_scratch) {
      info->shared_scratch = nir_variable_create(
         b->shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), 1, 0), "cmat_wg_scratch");
   }

   nir_deref_instr *var_deref = nir_build_deref_var(b, info->shared_scratch);
   nir_deref_instr *cast = nir_build_deref_cast(b, &var_deref->def,
                                                nir_var_mem_shared,
                                                glsl_scalar_type(elem_type),
                                                elem_bytes);
   if (byte_offset) {
      assert(byte_offset % elem_bytes == 0);
      cast = nir_build_deref_ptr_as_array(
         b, cast, nir_imm_int(b, byte_offset / elem_bytes));
   }
   return cast;
}

static nir_deref_instr *
get_shared_scratch_deref(nir_builder *b, struct split_info *info,
                         enum glsl_base_type elem_type, unsigned num_elems)
{
   unsigned elem_bytes = glsl_base_type_bit_size(elem_type) / 8;
   return get_shared_scratch_offset_deref(b, info, elem_type, 0,
                                          num_elems * elem_bytes);
}

static unsigned get_num_splits_box(const struct split_box *box, enum glsl_cmat_use use)
{
   unsigned num_split = box->outer_cols * box->outer_rows;
   if (box->wg_split) {
      /* for accumlator there should be no need to load/store other subgroups */
      /* Split the matrix into parts that can be handled by a single
       * subgroup.
       * for A/B other subgroup will need access to the rows or columns
       * so need to add defs for those.
       */
      if (use == GLSL_CMAT_USE_A)
         num_split *= box->inner_cols;
      else if (use == GLSL_CMAT_USE_B)
         num_split *= box->inner_rows;
   }
   return num_split;
}

static unsigned get_num_splits(struct split_mat *split)
{
   return get_num_splits_box(&split->box, split->desc.use);
}

static unsigned split_alloc_vars(struct split_mat *split, enum glsl_cmat_use use)
{
   unsigned num_split = get_num_splits_box(&split->box, use);
   split->split_vars = ralloc_array(split, struct nir_variable *, num_split);
   return num_split;
}

static struct split_mat *find_split(struct hash_table *split_mats,
                                    nir_intrinsic_instr *intr, int idx)
{
   nir_variable *var = nir_intrinsic_get_var(intr, idx);
   struct hash_entry *entry = _mesa_hash_table_search(split_mats, var);
   return entry ? entry->data : NULL;
}

static struct split_mat *find_call_split(struct hash_table *split_mats,
                                         nir_cmat_call_instr *call, int idx)
{
   nir_deref_instr *deref = nir_src_as_deref(call->params[idx]);
   if (!deref)
      return NULL;
   nir_variable *var = nir_deref_instr_get_variable(deref);
   struct hash_entry *entry = _mesa_hash_table_search(split_mats, var);
   return entry ? entry->data : NULL;
}

static struct nir_deref_instr *recreate_derefs(nir_builder *b, nir_src *src,
                                                nir_variable *var)
{
   nir_deref_instr *deref = nir_src_as_deref(*src);
   nir_deref_path path;
   nir_deref_path_init(&path, deref, NULL);

   nir_deref_instr *old_head = path.path[0];
   b->cursor = nir_after_instr(&old_head->instr);
   nir_deref_instr *head = nir_build_deref_var(b, var);
   for (int i = 1; path.path[i]; i++) {
      nir_deref_instr *old = path.path[i];
      b->cursor = nir_after_instr(&old->instr);
      head = nir_build_deref_follower(b, head, old);
   }

   nir_deref_path_finish(&path);
   return head;
}

static void
get_rowcol_gran(struct glsl_cmat_description desc, unsigned m_gran,
                unsigned n_gran, unsigned k_gran,
                unsigned *row_gran, unsigned *col_gran)
{
   switch (desc.use) {
   case GLSL_CMAT_USE_A:
   default:
      *row_gran = m_gran;
      *col_gran = k_gran;
      break;
   case GLSL_CMAT_USE_B:
      *row_gran = k_gran;
      *col_gran = n_gran;
      break;
   case GLSL_CMAT_USE_ACCUMULATOR:
      *row_gran = m_gran;
      *col_gran = n_gran;
      break;
   }
}

static void
get_lower_sizes(struct glsl_cmat_description desc, unsigned m_gran,
                unsigned n_gran, unsigned k_gran,
                unsigned *split_rows_out, unsigned *split_cols_out)
{
   unsigned split_rows = 0, split_cols = 0;

   unsigned row_gran, col_gran;

   get_rowcol_gran(desc, m_gran, n_gran, k_gran, &row_gran, &col_gran);

   if (desc.rows && desc.rows != row_gran) {
      split_rows = row_gran;
      assert(desc.rows % split_rows == 0);
   }
   if (desc.cols && desc.cols != col_gran) {
      split_cols = col_gran;
      assert(desc.cols % split_cols == 0);
   }

   *split_rows_out = split_rows;
   *split_cols_out = split_cols;
}

static unsigned
largest_divisor_le(unsigned n, unsigned max_val)
{
   for (unsigned d = MIN2(n, max_val); d >= 1; d--) {
      if (n % d == 0)
         return d;
   }
   return 1;
}

/*
 * Determine the 2D subgroup grid (sg_rows, sg_cols) governing which subgroup
 * owns each workgroup-split tile of `split`.
 *  - Accumulator: (box.inner_rows, box.inner_cols)
 *  - A: (box.inner_rows, c_box.inner_cols) so every subgroup in a row holds
 *    the A row required for its C tile.
 *  - B: (c_box.inner_rows, box.inner_cols) so every subgroup in a column holds
 *    the B column required for its C tile.
 */
static void
get_wg_split_sg_grid(const struct split_mat *split,
                     const struct split_var_info *c_info,
                     unsigned *sg_rows_out, unsigned *sg_cols_out)
{
   if (split->desc.use == GLSL_CMAT_USE_A) {
      *sg_rows_out = split->box.inner_rows;
      *sg_cols_out = c_info ? c_info->c_box.inner_cols : 1;
   } else if (split->desc.use == GLSL_CMAT_USE_B) {
      *sg_rows_out = c_info ? c_info->c_box.inner_rows : 1;
      *sg_cols_out = split->box.inner_cols;
   } else {
      *sg_rows_out = split->box.inner_rows;
      *sg_cols_out = split->box.inner_cols;
   }
}

/*
 * Return a boolean indicating whether subgroup `raw_sgid` should store a
 * workgroup-split matrix to memory (excluding excess subgroups and duplicate
 * A/B copies across subgroup rows/columns).
 */
static nir_def *
get_wg_store_valid(nir_builder *b, nir_def *raw_sgid,
                   enum glsl_cmat_use use,
                   unsigned sg_rows, unsigned sg_cols)
{
   unsigned sg_total = MAX2(1u, sg_rows * sg_cols);
   if (use == GLSL_CMAT_USE_B) {
      return nir_ult_imm(b, raw_sgid, MAX2(1u, sg_cols));
   } else if (use == GLSL_CMAT_USE_A && sg_cols > 1) {
      return nir_iand(b, nir_ult_imm(b, raw_sgid, sg_total),
                      nir_ieq_imm(b, nir_umod_imm(b, raw_sgid, sg_cols), 0));
   } else {
      return nir_ult_imm(b, raw_sgid, sg_total);
   }
}

/*
 * Get a subgroup ID that is inside the matrix.
 * This returns a bounded sgid and a nir bool if it's valid or not.
 * All invalid end up in sgid 0.
 */
static nir_def *
get_safe_sgid_box(nir_builder *b, nir_def *sgid,
                  const struct split_box *box,
                  nir_def **sg_valid_out)
{
   nir_def *sg_valid = nir_ult_imm(b, sgid, box->inner_rows * box->inner_cols);
   if (sg_valid_out)
      *sg_valid_out = sg_valid;
   return nir_bcsel(b, sg_valid, sgid, nir_imm_int(b, 0));
}

static void
get_c_splits(const struct split_box *box, int split_index,
             int *outer_row, int *outer_col)
{
   *outer_row = split_index / box->outer_cols;
   *outer_col = split_index % box->outer_cols;
}

/*
 * Calculate the row and column offsets
 * depending on the box split.
 * It decomposes the outer/inner boxes,
 * then the outer row/col, and adds the
 * inner index to the correct offset depending
 * on the use.
 */
static void
get_wg_split_offsets_imm(unsigned split_index,
                         const struct split_box *box,
                         enum glsl_cmat_use use,
                         unsigned *row_offset_out, unsigned *col_offset_out)
{
   unsigned inner_count = (use == GLSL_CMAT_USE_A) ? box->inner_cols :
                          (use == GLSL_CMAT_USE_B) ? box->inner_rows : 1;
   int outer_idx = split_index / inner_count;
   int inner_idx = split_index % inner_count;
   int outer_row = outer_idx / box->outer_cols;
   int outer_col = outer_idx % box->outer_cols;

   *row_offset_out = outer_row * box->inner_rows;
   *col_offset_out = outer_col * box->inner_cols;

   if (use == GLSL_CMAT_USE_A)
      *col_offset_out += inner_idx;
   else if (use == GLSL_CMAT_USE_B)
      *row_offset_out += inner_idx;
}

/*
 * Take the split offsets and integrate into NIR calculations.
 * Clamps `raw_sgid` safely to [0, sg_rows * sg_cols) and computes the
 * subgroup row/column offsets from `(sg_rows, sg_cols)`.
 */
static void
get_wg_split_offsets(nir_builder *b, nir_def *raw_sgid, unsigned split_index,
                     const struct split_box *box,
                     const struct glsl_cmat_description *desc,
                     unsigned sg_rows, unsigned sg_cols,
                     nir_def **row_offset_out, nir_def **col_offset_out)
{
   unsigned row_off_imm, col_off_imm;
   get_wg_split_offsets_imm(split_index, box, desc->use,
                            &row_off_imm, &col_off_imm);

   unsigned sg_total = MAX2(1u, sg_rows * sg_cols);
   nir_def *sgid = nir_bcsel(b, nir_ult_imm(b, raw_sgid, sg_total),
                             raw_sgid, nir_imm_int(b, 0));

   bool has_sg_row = (desc->use != GLSL_CMAT_USE_B);
   bool has_sg_col = (desc->use != GLSL_CMAT_USE_A);

   if (has_sg_row && sg_rows > 1) {
      nir_def *sg_row = sg_cols > 1 ? nir_udiv_imm(b, sgid, sg_cols) : sgid;
      *row_offset_out = nir_imul_imm(b, nir_iadd_imm(b, sg_row, row_off_imm), desc->rows);
   } else {
      *row_offset_out = nir_imm_int(b, row_off_imm * desc->rows);
   }

   if (has_sg_col && sg_cols > 1) {
      nir_def *sg_col = nir_umod_imm(b, sgid, sg_cols);
      *col_offset_out = nir_imul_imm(b, nir_iadd_imm(b, sg_col, col_off_imm), desc->cols);
   } else {
      *col_offset_out = nir_imm_int(b, col_off_imm * desc->cols);
   }
}

static bool
split_desc(struct glsl_cmat_description *desc, struct split_info *info,
           struct split_box *box)
{
   unsigned split_rows = 0, split_cols = 0;
   box->outer_cols = 1;
   box->outer_rows = 1;
   box->inner_rows = 1;
   box->inner_cols = 1;
   box->wg_split = desc->scope == SCOPE_WORKGROUP;

   get_lower_sizes(*desc, info->m_gran, info->n_gran, info->k_gran, &split_rows, &split_cols);

   if (split_rows) {
      box->outer_rows = desc->rows / split_rows;
      desc->rows = split_rows;
   }
   if (split_cols) {
      box->outer_cols = desc->cols / split_cols;
      desc->cols = split_cols;
   }

   /* for workgroups the shape has to be fixed for all matricies in a matmul */
   if (box->wg_split) {
      box->inner_rows = largest_divisor_le(box->outer_rows,
                                           info->inner_box_rows);
      box->inner_cols = largest_divisor_le(box->outer_cols,
                                           info->inner_box_cols);
      box->outer_rows = box->outer_rows / box->inner_rows;
      box->outer_cols = box->outer_cols / box->inner_cols;
   }
   if (box->outer_rows == 1 && box->outer_cols == 1 && !box->wg_split)
      return false;
   return true;
}

static bool
split_cmat_construct(nir_builder *b,
                     nir_intrinsic_instr *intr,
                     struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits < 1)
      return false;

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i]);
      b->cursor = nir_before_instr(instr);
      nir_cmat_construct(b, &dst_deref->def, intr->src[1].ssa);
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_copy(nir_builder *b,
                nir_intrinsic_instr *intr,
                struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 1);

   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits < 1)
      return false;

   assert(src_split);

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i]);
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i]);
      b->cursor = nir_before_instr(instr);
      nir_cmat_copy(b, &dst_deref->def, &src_deref->def);
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_length(nir_builder *b,
                  nir_intrinsic_instr *intr,
                  struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct glsl_cmat_description desc = nir_intrinsic_cmat_desc(intr);
   struct split_box box;

   if (!split_desc(&desc, info, &box))
      return false;

   unsigned splits = get_num_splits_box(&box, desc.use);
   if (splits < 1)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *def = nir_cmat_length(b, .cmat_desc = desc);
   if (splits > 1)
      def = nir_imul_imm(b, def, splits);
   nir_def_replace(&intr->def, def);
   return true;
}

static bool
split_cmat_insert(nir_builder *b,
                  nir_intrinsic_instr *intr,
                  struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 2);

   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits < 1)
      return false;

   assert(src_split);
   b->cursor = nir_before_instr(instr);

   nir_def *len = nir_cmat_length(b, .cmat_desc = *glsl_get_cmat_description(src_split->split_vars[0]->type));
   nir_def *arr_idx = nir_udiv(b, intr->src[3].ssa, len);
   nir_def *base_idx = nir_umod(b, intr->src[3].ssa, len);
   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i]);
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[2], src_split->split_vars[i]);
      b->cursor = nir_before_instr(instr);

      nir_def *new_def = nir_cmat_extract(b, nir_src_bit_size(intr->src[1]), &src_deref->def, base_idx);
      nir_def *cond = nir_ieq_imm(b, arr_idx, i);

      new_def = nir_bcsel(b, cond, intr->src[1].ssa, new_def);
      nir_cmat_insert(b, &dst_deref->def, new_def, &src_deref->def, base_idx);
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_extract(nir_builder *b,
                  nir_intrinsic_instr *intr,
                  struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *src_split = find_split(info->split_mats, intr, 0);

   if (!src_split)
      return false;

   unsigned splits = get_num_splits(src_split);
   if (splits < 1)
      return false;

   b->cursor = nir_before_instr(instr);

   nir_def *len = nir_cmat_length(b, .cmat_desc = *glsl_get_cmat_description(src_split->split_vars[0]->type));
   nir_def *arr_idx = nir_udiv(b, intr->src[1].ssa, len);
   nir_def *base_idx = nir_umod(b, intr->src[1].ssa, len);
   nir_def *last_def = nir_undef(b, 1, intr->def.bit_size);
   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[0], src_split->split_vars[i]);
      b->cursor = nir_before_instr(instr);
      nir_def *cond = nir_ieq_imm(b, arr_idx, i);
      nir_def *new_def = nir_cmat_extract(b, intr->def.bit_size, &src_deref->def, base_idx);

      last_def = nir_bcsel(b, cond, new_def, last_def);
   }
   nir_def_replace(&intr->def, last_def);
   return true;
}

static bool
split_cmat_convert(nir_builder *b,
                   nir_function_impl *impl,
                   nir_intrinsic_instr *intr,
                   struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 1);

   if (!dst_split && !src_split)
      return false;

   assert(dst_split && src_split);

   unsigned splits = get_num_splits(src_split);
   unsigned dst_splits = get_num_splits(dst_split);

   struct glsl_cmat_description dst_desc = src_split->desc;
   dst_desc.element_type = dst_split->desc.element_type;
   struct glsl_cmat_description conv_desc = dst_desc;
   dst_desc.use = dst_split->desc.use;

   nir_variable *dst_var = nir_intrinsic_get_var(intr, 0);
   nir_variable *src_var = nir_intrinsic_get_var(intr, 1);
   struct split_var_info *src_c_info = find_var_info(info->split_var_info, src_var);
   struct split_var_info *dst_c_info = find_var_info(info->split_var_info, dst_var);

   unsigned src_sg_rows = 1, src_sg_cols = 1;
   unsigned dst_sg_rows = 1, dst_sg_cols = 1;
   if (src_split->box.wg_split) {
      get_wg_split_sg_grid(src_split, src_c_info, &src_sg_rows, &src_sg_cols);
      get_wg_split_sg_grid(dst_split, dst_c_info, &dst_sg_rows, &dst_sg_cols);
   }

   /* Direct register-to-register conversion is valid when both sides have the
    * exact same per-subgroup tile ownership and split ordering (always true for
    * non-WG, same-use with matching subgroup grid, ACC<->A on Nx1 grids, and
    * ACC<->B on 1xN grids). */
   bool direct_wg = !src_split->box.wg_split;
   if (src_split->box.wg_split &&
       splits == dst_splits &&
       src_sg_rows == dst_sg_rows &&
       src_sg_cols == dst_sg_cols) {
      if (src_split->desc.use == dst_split->desc.use) {
         direct_wg = true;
      } else if (((src_split->desc.use == GLSL_CMAT_USE_ACCUMULATOR &&
                   dst_split->desc.use == GLSL_CMAT_USE_A) ||
                  (src_split->desc.use == GLSL_CMAT_USE_A &&
                   dst_split->desc.use == GLSL_CMAT_USE_ACCUMULATOR)) &&
                 src_sg_cols == 1 && src_split->box.inner_cols == 1 &&
                 dst_split->box.inner_cols == 1) {
         direct_wg = true;
      } else if (((src_split->desc.use == GLSL_CMAT_USE_ACCUMULATOR &&
                   dst_split->desc.use == GLSL_CMAT_USE_B) ||
                  (src_split->desc.use == GLSL_CMAT_USE_B &&
                   dst_split->desc.use == GLSL_CMAT_USE_ACCUMULATOR)) &&
                 src_sg_rows == 1 && src_split->box.inner_rows == 1 &&
                 dst_split->box.inner_rows == 1) {
         direct_wg = true;
      }
   }

   if (!direct_wg) {
      struct glsl_cmat_description cmat_desc = dst_split->orig_desc;
      unsigned elem_bytes = glsl_base_type_bit_size(dst_split->desc.element_type) / 8;

      /* Strip by outer_row when neither side is USE_B and both sides have
       * matching row decomposition; halves shared scratch for tall tiles. */
      bool strip_by_row =
         src_split->box.outer_rows > 1 &&
         src_split->box.outer_rows == dst_split->box.outer_rows &&
         src_split->box.inner_rows == dst_split->box.inner_rows &&
         src_split->desc.use != GLSL_CMAT_USE_B &&
         dst_split->desc.use != GLSL_CMAT_USE_B;
      unsigned num_row_strips = strip_by_row ? src_split->box.outer_rows : 1;
      unsigned strip_rows = cmat_desc.rows / num_row_strips;

      /* Also strip along columns when a single row-strip would exceed our
       * shared-memory budget (e.g. wide Q tiles like 32x576 on WG=256). */
      unsigned num_col_strips = 1;
      unsigned strip_cols = cmat_desc.cols;
      unsigned src_outer_cols = MAX2(1u, src_split->box.outer_cols);
      unsigned dst_outer_cols = MAX2(1u, dst_split->box.outer_cols);
      unsigned src_outer_rows = MAX2(1u, src_split->box.outer_rows);
      unsigned dst_outer_rows = MAX2(1u, dst_split->box.outer_rows);
      unsigned max_convert_bytes =
         info->max_shared_scratch_bytes ? MIN2(info->max_shared_scratch_bytes, 16384u) : 16384u;
      if (src_split->desc.use != GLSL_CMAT_USE_A &&
          dst_split->desc.use != GLSL_CMAT_USE_B &&
          src_outer_rows == num_row_strips &&
          dst_outer_rows == num_row_strips &&
          strip_rows * shared_row_stride(info, strip_cols, strip_rows, elem_bytes) * elem_bytes > max_convert_bytes) {
         /* Pick the smallest divisor of both outer_cols that brings a single
          * strip under max_convert_bytes (fallback to gcd if still large). */
         unsigned best_k = 1;
         unsigned g = src_outer_cols;
         unsigned b_val = dst_outer_cols;
         while (b_val) {
            unsigned t = g % b_val;
            g = b_val;
            b_val = t;
         }
         for (unsigned k = 2; k <= g; k++) {
            if ((g % k) != 0 || (cmat_desc.cols % k) != 0)
               continue;
            best_k = k;
            unsigned sc = cmat_desc.cols / k;
            if (strip_rows * shared_row_stride(info, sc, strip_rows, elem_bytes) * elem_bytes <= max_convert_bytes)
               break;
         }
         num_col_strips = best_k;
         strip_cols = cmat_desc.cols / num_col_strips;
      }

      unsigned row_stride = shared_row_stride(info, strip_cols, strip_rows, elem_bytes);
      nir_deref_instr *shared_deref =
         get_shared_scratch_deref(b, info, dst_split->desc.element_type,
                                  strip_rows * row_stride);

      nir_def *raw_sgid = nir_load_subgroup_id(b);
      nir_def *store_valid =
         get_wg_store_valid(b, raw_sgid, src_split->desc.use, src_sg_rows, src_sg_cols);

      unsigned src_per_row_strip = splits / num_row_strips;
      unsigned dst_per_row_strip = dst_splits / num_row_strips;
      unsigned src_cols_per_strip = src_per_row_strip / num_col_strips;
      unsigned dst_cols_per_strip = dst_per_row_strip / num_col_strips;

      for (unsigned rstrip = 0; rstrip < num_row_strips; rstrip++) {
         unsigned row_base = rstrip * strip_rows;
         for (unsigned cstrip = 0; cstrip < num_col_strips; cstrip++) {
            unsigned col_base = cstrip * strip_cols;
            unsigned s_begin = num_col_strips > 1 ? (cstrip * src_cols_per_strip) : 0;
            unsigned s_end = num_col_strips > 1 ? (s_begin + src_cols_per_strip) : src_per_row_strip;
            unsigned d_begin = num_col_strips > 1 ? (cstrip * dst_cols_per_strip) : 0;
            unsigned d_end = num_col_strips > 1 ? (d_begin + dst_cols_per_strip) : dst_per_row_strip;

            for (unsigned s = s_begin; s < s_end; s++) {
               unsigned i = rstrip * src_per_row_strip + s;
               nir_variable *temp_var = nir_local_variable_create(impl, dst_split->split_vars[0]->type,
                                                                  "convert_split_tmp");
               temp_var->data.how_declared = nir_var_hidden;
               nir_deref_instr *temp_deref = nir_build_deref_var(b, temp_var);
               nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i]);
               b->cursor = nir_before_instr(instr);
               nir_cmat_convert(b, &temp_deref->def, &src_deref->def,
                                .saturate = nir_intrinsic_saturate(intr),
                                .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr),
                                .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));

               nir_def *row_offset, *col_offset;
               get_wg_split_offsets(b, raw_sgid, i, &src_split->box, &conv_desc,
                                    src_sg_rows, src_sg_cols,
                                    &row_offset, &col_offset);
               if (row_base)
                  row_offset = nir_iadd_imm(b, row_offset, -(int)row_base);
               if (col_base)
                  col_offset = nir_iadd_imm(b, col_offset, -(int)col_base);
               nir_def *this_index = nir_iadd(b, nir_imul_imm(b, row_offset, row_stride), col_offset);

               nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shared_deref, this_index);
               nir_if *store_if = nir_push_if(b, store_valid);
               nir_cmat_store(b, &ptr->def, &temp_deref->def, nir_imm_int(b, row_stride),
                              .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
               nir_pop_if(b, store_if);
            }

            nir_barrier(b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);

            for (unsigned d = d_begin; d < d_end; d++) {
               unsigned i = rstrip * dst_per_row_strip + d;
               nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i]);
               b->cursor = nir_before_instr(instr);
               nir_def *row_offset, *col_offset;
               get_wg_split_offsets(b, raw_sgid, i, &dst_split->box, &dst_desc,
                                    dst_sg_rows, dst_sg_cols,
                                    &row_offset, &col_offset);
               if (row_base)
                  row_offset = nir_iadd_imm(b, row_offset, -(int)row_base);
               if (col_base)
                  col_offset = nir_iadd_imm(b, col_offset, -(int)col_base);

               nir_def *this_index = nir_iadd(b, nir_imul_imm(b, row_offset, row_stride), col_offset);
               nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shared_deref, this_index);

               nir_cmat_load(b, &dst_deref->def, &ptr->def, nir_imm_int(b, row_stride),
                             .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
            }

            /* Barrier after loads so subsequent operations or loop iterations
             * safely reuse the shared scratch buffer. */
            nir_barrier(b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
         }
      }
   } else {
      for (unsigned i = 0; i < splits; i++) {
         nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i]);
         nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i]);
         b->cursor = nir_before_instr(instr);
         nir_cmat_convert(b, &dst_deref->def, &src_deref->def, .saturate = nir_intrinsic_saturate(intr),
                          .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr),
                          .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));
      }
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_transpose(nir_builder *b,
                     nir_function_impl *impl,
                     nir_intrinsic_instr *intr,
                     struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 1);

   if (!dst_split && !src_split)
      return false;

   assert(dst_split && src_split);

   unsigned src_splits = get_num_splits(src_split);
   unsigned dst_splits = get_num_splits(dst_split);

   if (src_split->box.wg_split) {
      struct glsl_cmat_description cmat_desc = dst_split->orig_desc;
      unsigned elem_bytes = glsl_base_type_bit_size(dst_split->desc.element_type) / 8;
      unsigned row_stride = shared_row_stride(info, cmat_desc.cols, cmat_desc.rows, elem_bytes);
      nir_deref_instr *shared_deref =
         get_shared_scratch_deref(b, info, dst_split->desc.element_type,
                                  cmat_desc.rows * row_stride);

      nir_variable *dst_var = nir_intrinsic_get_var(intr, 0);
      nir_variable *src_var = nir_intrinsic_get_var(intr, 1);
      struct split_var_info *src_c_info = find_var_info(info->split_var_info, src_var);
      struct split_var_info *dst_c_info = find_var_info(info->split_var_info, dst_var);
      unsigned src_sg_rows, src_sg_cols, dst_sg_rows, dst_sg_cols;
      get_wg_split_sg_grid(src_split, src_c_info, &src_sg_rows, &src_sg_cols);
      get_wg_split_sg_grid(dst_split, dst_c_info, &dst_sg_rows, &dst_sg_cols);

      nir_def *raw_sgid = nir_load_subgroup_id(b);
      nir_def *store_valid =
         get_wg_store_valid(b, raw_sgid, src_split->desc.use, src_sg_rows, src_sg_cols);

      for (unsigned i = 0; i < src_splits; i++) {
         nir_variable *temp_var = nir_local_variable_create(impl, dst_split->split_vars[0]->type,
                                                            "transpose_split_tmp");
         temp_var->data.how_declared = nir_var_hidden;
         nir_deref_instr *temp_deref = nir_build_deref_var(b, temp_var);
         nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i]);
         b->cursor = nir_before_instr(instr);
         nir_cmat_transpose(b, &temp_deref->def, &src_deref->def, .saturate = nir_intrinsic_saturate(intr),
                            .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr),
                            .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));

         nir_def *row_offset, *col_offset;
         get_wg_split_offsets(b, raw_sgid, i, &src_split->box, &src_split->desc,
                              src_sg_rows, src_sg_cols,
                              &row_offset, &col_offset);
         SWAP(row_offset, col_offset);

         nir_def *this_index = nir_iadd(b, nir_imul_imm(b, row_offset, row_stride), col_offset);
         nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shared_deref, this_index);

         nir_if *store_if = nir_push_if(b, store_valid);
         nir_cmat_store(b, &ptr->def, &temp_deref->def, nir_imm_int(b, row_stride),
                        .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         nir_pop_if(b, store_if);
      }

      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);

      for (unsigned i = 0; i < dst_splits; i++) {
         nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i]);
         b->cursor = nir_before_instr(instr);
         nir_def *row_offset, *col_offset;
         get_wg_split_offsets(b, raw_sgid, i, &dst_split->box, &dst_split->desc,
                              dst_sg_rows, dst_sg_cols,
                              &row_offset, &col_offset);

         nir_def *this_index = nir_iadd(b, nir_imul_imm(b, row_offset, row_stride), col_offset);
         nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shared_deref, this_index);

         nir_cmat_load(b, &dst_deref->def, &ptr->def, nir_imm_int(b, row_stride),
                       .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      }

      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
   } else {
      for (unsigned i = 0; i < src_splits; i++) {
         int r, c;
         get_c_splits(&src_split->box, i, &r, &c);
         int out_idx = c * dst_split->box.outer_cols + r;
         nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[out_idx]);
         nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i]);
         b->cursor = nir_before_instr(instr);
         nir_cmat_transpose(b, &dst_deref->def, &src_deref->def, .saturate = nir_intrinsic_saturate(intr),
                            .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr),
                            .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));
      }
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_bitcast(nir_builder *b,
                   nir_intrinsic_instr *intr,
                   struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 1);

   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits < 1)
      return false;

   assert(src_split);

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i]);
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i]);
      b->cursor = nir_before_instr(instr);
      nir_cmat_bitcast(b, &dst_deref->def, &src_deref->def);
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_binary_op(nir_builder *b,
                     nir_intrinsic_instr *intr,
                     struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src0_split = find_split(info->split_mats, intr, 1);
   struct split_mat *src1_split = find_split(info->split_mats, intr, 2);

   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits < 1)
      return false;

   assert(src0_split);
   assert(src1_split);

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i]);
      nir_deref_instr *src0_deref = recreate_derefs(b, &intr->src[1], src0_split->split_vars[i]);
      nir_deref_instr *src1_deref = recreate_derefs(b, &intr->src[2], src1_split->split_vars[i]);
      b->cursor = nir_before_instr(instr);
      nir_cmat_binary_op(b, &dst_deref->def, &src0_deref->def, &src1_deref->def,
                         .alu_op = nir_intrinsic_alu_op(intr),
                         .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_unary_op(nir_builder *b,
                    nir_intrinsic_instr *intr,
                    struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 1);

   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits < 1)
      return false;

   assert(src_split);

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i]);
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i]);
      b->cursor = nir_before_instr(instr);
      nir_cmat_unary_op(b, &dst_deref->def, &src_deref->def, .alu_op = nir_intrinsic_alu_op(intr),
                        .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_scalar_op(nir_builder *b,
                     nir_intrinsic_instr *intr,
                     struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *dst_split = find_split(info->split_mats, intr, 0);
   struct split_mat *src_split = find_split(info->split_mats, intr, 1);

   if (!dst_split)
      return false;

   unsigned splits = get_num_splits(dst_split);
   if (splits < 1)
      return false;

   assert(src_split);

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &intr->src[0], dst_split->split_vars[i]);
      nir_deref_instr *src_deref = recreate_derefs(b, &intr->src[1], src_split->split_vars[i]);
      b->cursor = nir_before_instr(instr);
      nir_cmat_scalar_op(b, &dst_deref->def, &src_deref->def, intr->src[2].ssa,
                         .alu_op = nir_intrinsic_alu_op(intr),
                         .fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr));
   }
   nir_instr_remove(instr);
   return true;
}

static bool
callee_writes_mem(nir_function *fn, unsigned depth)
{
   if (!fn)
      return false;
   if (!fn->impl || depth > 4)
      return true;

   nir_foreach_block(block, fn->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_store_deref: {
               nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
               if (!dst || !nir_deref_mode_is(dst, nir_var_function_temp))
                  return true;
               break;
            }
            case nir_intrinsic_copy_deref: {
               nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
               if (!dst || !nir_deref_mode_is(dst, nir_var_function_temp))
                  return true;
               break;
            }
            case nir_intrinsic_load_deref:
            case nir_intrinsic_load_param:
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_ssbo:
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
            case nir_intrinsic_load_push_constant:
            case nir_intrinsic_load_shared:
            case nir_intrinsic_load_subgroup_id:
            case nir_intrinsic_load_subgroup_invocation:
            case nir_intrinsic_load_local_invocation_index:
            case nir_intrinsic_load_local_invocation_id:
            case nir_intrinsic_load_workgroup_id:
            case nir_intrinsic_load_num_workgroups:
            case nir_intrinsic_vulkan_resource_index:
            case nir_intrinsic_load_vulkan_descriptor:
               break;
            default:
               return true;
            }
         } else if (instr->type == nir_instr_type_call) {
            nir_call_instr *call = nir_instr_as_call(instr);
            if (callee_writes_mem(call->callee, depth + 1))
               return true;
         } else if (instr->type == nir_instr_type_cmat_call) {
            return true;
         }
      }
   }
   return false;
}

static bool
view_is_unclipped(nir_function_impl *impl, nir_deref_instr *view_deref,
                  unsigned rows, unsigned cols)
{
   if (!view_deref)
      return true;
   nir_variable *view_var = nir_deref_instr_get_variable(view_deref);
   if (!view_var || nir_variable_is_global(view_var))
      return false;

   uint32_t row_off = 0, row_span = 0, col_off = 0, col_span = 0;
   unsigned seen_mask = 0;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_copy_deref) {
            nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
            if (dst && nir_deref_instr_get_variable(dst) == view_var)
               return false;
            continue;
         }
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
         if (!dst || nir_deref_instr_get_variable(dst) != view_var)
            continue;
         if (dst->deref_type != nir_deref_type_struct)
            return false;
         unsigned field = dst->strct.index;
         if (field < NIR_TENSOR_VIEW_CLIP_ROW_OFFSET ||
             field > NIR_TENSOR_VIEW_CLIP_COL_SPAN)
            continue;
         if (!nir_src_is_const(intr->src[1]))
            return false;
         uint32_t val = nir_src_as_uint(intr->src[1]);
         unsigned bit = 1u << (field - NIR_TENSOR_VIEW_CLIP_ROW_OFFSET);
         if (seen_mask & bit)
            return false;
         seen_mask |= bit;
         switch (field) {
         case NIR_TENSOR_VIEW_CLIP_ROW_OFFSET: row_off = val; break;
         case NIR_TENSOR_VIEW_CLIP_ROW_SPAN:   row_span = val; break;
         case NIR_TENSOR_VIEW_CLIP_COL_OFFSET: col_off = val; break;
         case NIR_TENSOR_VIEW_CLIP_COL_SPAN:   col_span = val; break;
         default: break;
         }
      }
   }

   return seen_mask == 0xf &&
          row_off == 0 && col_off == 0 &&
          row_span >= rows && col_span >= cols;
}

static bool
src_is_var(nir_src src, nir_variable *var)
{
   nir_deref_instr *d = nir_src_as_deref(src);
   return d && nir_deref_instr_get_variable(d) == var;
}

static bool
var_is_dead_clip_temp(nir_function_impl *impl, nir_variable *tmp,
                      nir_instr *def_copy)
{
   if (!tmp || nir_variable_is_global(tmp) || !glsl_type_is_cmat(tmp->type))
      return false;

   bool seen_clip = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr == def_copy || instr->type == nir_instr_type_deref)
            continue;
         if (instr->type == nir_instr_type_cmat_call) {
            nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
            if (call->op == nir_cmat_call_op_tensor_load &&
                src_is_var(call->params[4], tmp) &&
                !src_is_var(call->params[0], tmp)) {
               struct nir_cmat_tensor_load tl = nir_cmat_call_tensor_load_info(call);
               struct glsl_cmat_description od = nir_cmat_call_cmat_desc(call);
               if (!tl.tensor_view ||
                   view_is_unclipped(impl, nir_src_as_deref(call->params[3]),
                                     od.rows, od.cols)) {
                  seen_clip = true;
                  continue;
               }
            }
            for (unsigned i = 0; i < call->num_params; i++) {
               if (src_is_var(call->params[i], tmp))
                  return false;
            }
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const nir_intrinsic_info *iinfo = &nir_intrinsic_infos[intr->intrinsic];
            for (unsigned i = 0; i < iinfo->num_srcs; i++) {
               if (src_is_var(intr->src[i], tmp))
                  return false;
            }
         } else if (instr->type == nir_instr_type_call) {
            nir_call_instr *call = nir_instr_as_call(instr);
            for (unsigned i = 0; i < call->num_params; i++) {
               if (src_is_var(call->params[i], tmp))
                  return false;
            }
         }
      }
   }
   return seen_clip;
}

static void
instr_uses_cmat_var(nir_function_impl *impl, nir_instr *instr,
                    nir_variable *var, bool *reads_out, bool *writes_out)
{
   bool reads = false, writes = false;

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const nir_intrinsic_info *iinfo = &nir_intrinsic_infos[intr->intrinsic];
      switch (intr->intrinsic) {
      case nir_intrinsic_cmat_copy: {
         if (src_is_var(intr->src[0], var))
            writes = true;
         if (src_is_var(intr->src[1], var)) {
            nir_deref_instr *dst_d = nir_src_as_deref(intr->src[0]);
            nir_variable *dst_v = dst_d ? nir_deref_instr_get_variable(dst_d) : NULL;
            if (!var_is_dead_clip_temp(impl, dst_v, instr))
               reads = true;
         }
         break;
      }
      case nir_intrinsic_cmat_construct:
      case nir_intrinsic_cmat_convert:
      case nir_intrinsic_cmat_transpose:
      case nir_intrinsic_cmat_bitcast:
      case nir_intrinsic_cmat_unary_op:
      case nir_intrinsic_cmat_binary_op:
      case nir_intrinsic_cmat_scalar_op:
      case nir_intrinsic_cmat_insert:
      case nir_intrinsic_cmat_muladd:
      case nir_intrinsic_cmat_load:
         if (src_is_var(intr->src[0], var))
            writes = true;
         for (unsigned i = 1; i < iinfo->num_srcs; i++) {
            if (src_is_var(intr->src[i], var))
               reads = true;
         }
         break;
      case nir_intrinsic_cmat_store:
         if (src_is_var(intr->src[1], var))
            reads = true;
         break;
      case nir_intrinsic_cmat_extract:
         if (src_is_var(intr->src[0], var))
            reads = true;
         break;
      default:
         for (unsigned i = 0; i < iinfo->num_srcs; i++) {
            if (src_is_var(intr->src[i], var)) {
               reads = true;
               writes = true;
            }
         }
         break;
      }
   } else if (instr->type == nir_instr_type_cmat_call) {
      nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
      switch (call->op) {
      case nir_cmat_call_op_tensor_load: {
         if (src_is_var(call->params[0], var))
            writes = true;
         if (src_is_var(call->params[4], var)) {
            struct nir_cmat_tensor_load tl = nir_cmat_call_tensor_load_info(call);
            struct glsl_cmat_description od = nir_cmat_call_cmat_desc(call);
            if (tl.tensor_view &&
                !view_is_unclipped(impl, nir_src_as_deref(call->params[3]),
                                   od.rows, od.cols))
               reads = true;
         }
         break;
      }
      case nir_cmat_call_op_tensor_store:
         if (src_is_var(call->params[1], var))
            reads = true;
         break;
      case nir_cmat_call_op_reduce:
      case nir_cmat_call_op_reduce_finish:
      case nir_cmat_call_op_reduce_2x2:
         if (src_is_var(call->params[0], var))
            writes = true;
         for (unsigned i = 1; i < call->num_params; i++) {
            if (src_is_var(call->params[i], var))
               reads = true;
         }
         break;
      case nir_cmat_call_op_per_element_op:
         if (src_is_var(call->params[0], var))
            writes = true;
         for (unsigned i = 3; i < call->num_params; i++) {
            if (src_is_var(call->params[i], var))
               reads = true;
         }
         break;
      default:
         for (unsigned i = 0; i < call->num_params; i++) {
            if (src_is_var(call->params[i], var)) {
               reads = true;
               writes = true;
            }
         }
         break;
      }
   } else if (instr->type != nir_instr_type_deref) {
      /* Conservatively reject unknown consumers if they touch a deref of var. */
      if (instr->type == nir_instr_type_call) {
         nir_call_instr *call = nir_instr_as_call(instr);
         for (unsigned i = 0; i < call->num_params; i++) {
            if (src_is_var(call->params[i], var)) {
               reads = true;
               writes = true;
            }
         }
      }
   }

   *reads_out = reads;
   *writes_out = writes;
}

static bool
instr_safe_between_load_and_muladd(nir_instr *mid,
                                   nir_variable *layout_var,
                                   nir_variable *view_var,
                                   nir_variable *src_buf_var)
{
   switch (mid->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(mid);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_deref:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_shared:
      case nir_intrinsic_load_subgroup_id:
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_vulkan_resource_index:
      case nir_intrinsic_load_vulkan_descriptor:
      case nir_intrinsic_cmat_construct:
      case nir_intrinsic_cmat_copy:
      case nir_intrinsic_cmat_unary_op:
      case nir_intrinsic_cmat_binary_op:
      case nir_intrinsic_cmat_scalar_op:
      case nir_intrinsic_cmat_convert:
      case nir_intrinsic_cmat_transpose:
      case nir_intrinsic_cmat_bitcast:
      case nir_intrinsic_cmat_extract:
      case nir_intrinsic_cmat_insert:
      case nir_intrinsic_cmat_length:
      case nir_intrinsic_cmat_get_coordinate:
         return true;
      case nir_intrinsic_store_deref: {
         nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
         if (!dst || !nir_deref_mode_is(dst, nir_var_function_temp))
            return false;
         nir_variable *v = nir_deref_instr_get_variable(dst);
         if (!v || v == layout_var || v == view_var || v == src_buf_var)
            return false;
         return true;
      }
      default:
         return false;
      }
   }
   case nir_instr_type_cmat_call: {
      nir_cmat_call_instr *call = nir_instr_as_cmat_call(mid);
      if (call->op == nir_cmat_call_op_reduce)
         return true;
      if (call->op == nir_cmat_call_op_tensor_load &&
          !callee_writes_mem(call->callee, 0))
         return true;
      return false;
   }
   default:
      return false;
   }
}

#define WG_STAGE_MAX_COPIES 4

struct wg_stage_operand {
   nir_cmat_call_instr *load_call;
   nir_intrinsic_instr *copy_intrs[WG_STAGE_MAX_COPIES];
   unsigned num_copies;
};

static bool
var_dead_after_use(nir_function_impl *impl, nir_variable *var,
                   nir_instr *use_instr, const struct split_info *info)
{
   bool killed_in_block = false;
   for (nir_instr *cur = nir_instr_next(use_instr); cur; cur = nir_instr_next(cur)) {
      if (_mesa_set_search(info->consumed_instrs, cur))
         continue;
      bool r = false, w = false;
      instr_uses_cmat_var(impl, cur, var, &r, &w);
      if (r)
         return false;
      if (w) {
         killed_in_block = true;
         break;
      }
   }

   if (killed_in_block)
      return true;

   /* If not overwritten in the same block, verify no block reads `var` before
    * writing it (so `var` is never live across blocks or loop iterations). */
   nir_foreach_block(b, impl) {
      bool written_in_b = false;
      nir_foreach_instr(i, b) {
         if (_mesa_set_search(info->consumed_instrs, i))
            continue;
         bool r = false, w = false;
         instr_uses_cmat_var(impl, i, var, &r, &w);
         if (r && !written_in_b)
            return false;
         if (w)
            written_in_b = true;
      }
   }
   return true;
}

static bool
find_stageable_tensor_load(nir_function_impl *impl,
                           nir_intrinsic_instr *muladd,
                           unsigned src_idx,
                           const struct split_info *info,
                           struct wg_stage_operand *out)
{
   memset(out, 0, sizeof(*out));
   nir_deref_instr *src_deref = nir_src_as_deref(muladd->src[src_idx]);
   if (!src_deref || src_deref->deref_type != nir_deref_type_var)
      return false;
   nir_variable *cur_var = src_deref->var;
   if (!cur_var || nir_variable_is_global(cur_var) || !glsl_type_is_cmat(cur_var->type))
      return false;

   nir_instr *cur_use = &muladd->instr;
   nir_cmat_call_instr *load_call = NULL;

   /* Follow 0..WG_STAGE_MAX_COPIES same-block cmat_copy hops back to tensor_load. */
   for (unsigned hop = 0; hop <= WG_STAGE_MAX_COPIES; hop++) {
      if (!var_dead_after_use(impl, cur_var, cur_use, info))
         return false;

      nir_instr *def_instr = NULL;
      for (nir_instr *cur = nir_instr_prev(cur_use); cur; cur = nir_instr_prev(cur)) {
         if (_mesa_set_search(info->consumed_instrs, cur))
            continue;
         bool r = false, w = false;
         instr_uses_cmat_var(impl, cur, cur_var, &r, &w);
         if (r && !w)
            return false;
         if (w) {
            def_instr = cur;
            break;
         }
      }
      if (!def_instr)
         return false;

      if (def_instr->type == nir_instr_type_cmat_call) {
         nir_cmat_call_instr *call = nir_instr_as_cmat_call(def_instr);
         if (call->op != nir_cmat_call_op_tensor_load)
            return false;
         load_call = call;
         break;
      }

      if (def_instr->type != nir_instr_type_intrinsic || hop == WG_STAGE_MAX_COPIES)
         return false;
      nir_intrinsic_instr *copy = nir_instr_as_intrinsic(def_instr);
      if (copy->intrinsic != nir_intrinsic_cmat_copy)
         return false;
      nir_deref_instr *next_deref = nir_src_as_deref(copy->src[1]);
      if (!next_deref || next_deref->deref_type != nir_deref_type_var)
         return false;
      nir_variable *next_var = next_deref->var;
      if (!next_var || nir_variable_is_global(next_var) || !glsl_type_is_cmat(next_var->type))
         return false;

      out->copy_intrs[out->num_copies++] = copy;
      cur_var = next_var;
      cur_use = &copy->instr;
   }

   if (!load_call)
      return false;

   /* Ensure decode callback has no memory writes and view (if any) does not clip. */
   if (callee_writes_mem(load_call->callee, 0))
      return false;
   struct nir_cmat_tensor_load tl = nir_cmat_call_tensor_load_info(load_call);
   struct glsl_cmat_description orig_desc = nir_cmat_call_cmat_desc(load_call);
   if (tl.tensor_view) {
      nir_deref_instr *view_deref = nir_src_as_deref(load_call->params[3]);
      if (!view_deref ||
          !view_is_unclipped(impl, view_deref, orig_desc.rows, orig_desc.cols))
         return false;
   }

   /* Verify every instruction strictly between `load_call` and `muladd` is safe
    * to reorder past `load_call` (no memory stores or writes to layout/view). */
   nir_deref_instr *src_buf_deref = nir_src_as_deref(load_call->params[1]);
   nir_deref_instr *layout_deref = nir_src_as_deref(load_call->params[2]);
   nir_deref_instr *view_deref = tl.tensor_view ? nir_src_as_deref(load_call->params[3]) : NULL;
   nir_variable *src_buf_var = src_buf_deref ? nir_deref_instr_get_variable(src_buf_deref) : NULL;
   nir_variable *layout_var = layout_deref ? nir_deref_instr_get_variable(layout_deref) : NULL;
   nir_variable *view_var = view_deref ? nir_deref_instr_get_variable(view_deref) : NULL;

   for (nir_instr *cur = nir_instr_next(&load_call->instr);
        cur && cur != &muladd->instr; cur = nir_instr_next(cur)) {
      bool is_chain_copy = false;
      for (unsigned c = 0; c < out->num_copies; c++) {
         if (cur == &out->copy_intrs[c]->instr) {
            is_chain_copy = true;
            break;
         }
      }
      if (is_chain_copy || _mesa_set_search(info->consumed_instrs, cur))
         continue;
      if (!instr_safe_between_load_and_muladd(cur, layout_var, view_var, src_buf_var))
         return false;
   }

   out->load_call = load_call;
   return true;
}

static bool
layout_is_contiguous_2d(nir_function_impl *impl, nir_deref_instr *layout_deref,
                        unsigned contig_v)
{
   if (!layout_deref)
      return false;
   nir_variable *layout_var = nir_deref_instr_get_variable(layout_deref);
   if (!layout_var || nir_variable_is_global(layout_var))
      return false;

   /* Require every write to layout_var's BLOCKSIZE, STRIDE[1], and SPAN[1]
    * fields to match a contiguous row-major 2D slice (blockSize == {1, 1},
    * stride[1] == 1, span[1] >= contig_v and span[1] % contig_v == 0). */
   bool seen_bs = false, seen_st1 = false, seen_sp1 = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_copy_deref) {
            nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
            if (dst && nir_deref_instr_get_variable(dst) == layout_var)
               return false;
            continue;
         }
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
         if (!dst || nir_deref_instr_get_variable(dst) != layout_var)
            continue;
         if (dst->deref_type != nir_deref_type_struct)
            return false;
         unsigned field = dst->strct.index;
         nir_def *val = intr->src[1].ssa;
         unsigned wmask = nir_intrinsic_write_mask(intr);
         if (field == NIR_TENSOR_LAYOUT_BLOCKSIZE) {
            if (val->num_components != 2)
               return false;
            for (unsigned c = 0; c < 2; c++) {
               if (!(wmask & BITFIELD_BIT(c)))
                  continue;
               nir_scalar s = nir_scalar_resolved(val, c);
               if (!nir_scalar_is_const(s) || nir_scalar_as_uint(s) != 1)
                  return false;
            }
            seen_bs = true;
         } else if (field == NIR_TENSOR_LAYOUT_STRIDE && (wmask & BITFIELD_BIT(1))) {
            if (val->num_components != 2)
               return false;
            nir_scalar s = nir_scalar_resolved(val, 1);
            if (!nir_scalar_is_const(s) || nir_scalar_as_uint(s) != 1)
               return false;
            seen_st1 = true;
         } else if (field == NIR_TENSOR_LAYOUT_SPAN && (wmask & BITFIELD_BIT(1))) {
            if (val->num_components != 2)
               return false;
            nir_scalar s = nir_scalar_resolved(val, 1);
            if (!nir_scalar_is_const(s))
               return false;
            uint32_t sp1 = nir_scalar_as_uint(s);
            if (sp1 < contig_v || (sp1 % contig_v) != 0)
               return false;
            seen_sp1 = true;
         }
      }
   }
   return seen_bs && seen_st1 && seen_sp1;
}

#define LINEAR_STAGE_MAX_SPLIT_ITERS 2

struct linear_stage_plan {
   unsigned vr;
   unsigned vc;
   bool is_transposed;
   unsigned wg_threads;
   unsigned tiles_per_row;
   unsigned total_tiles;
   unsigned iters;
   unsigned nw;
   unsigned elems_per_u32;
   unsigned elem_bits;
   unsigned elem_bytes;
};

struct linear_stage_regs {
   nir_def *r_base[LINEAR_STAGE_MAX_SPLIT_ITERS];
   nir_def *c_base[LINEAR_STAGE_MAX_SPLIT_ITERS];
   nir_def *words[LINEAR_STAGE_MAX_SPLIT_ITERS][4][4];
};

static bool
plan_linear_stage(const nir_shader *shader,
                  const struct nir_cmat_tensor_load *orig_tl,
                  unsigned chunk_rows,
                  unsigned chunk_cols,
                  enum glsl_base_type elem_type,
                  struct linear_stage_plan *out)
{
   unsigned elem_bits = glsl_base_type_bit_size(elem_type);
   unsigned elem_bytes = elem_bits / 8;
   if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4)
      return false;

   unsigned wg_threads = MAX2(1u, shader->info.workgroup_size[0]) *
                         MAX2(1u, shader->info.workgroup_size[1]) *
                         MAX2(1u, shader->info.workgroup_size[2]);
   if (wg_threads < 32)
      return false;

   bool is_transposed =
      orig_tl->tensor_view && !orig_tl->view_has_dims &&
      orig_tl->view_permutations[0] == 1 && orig_tl->view_permutations[1] == 0;

   unsigned vr = 0, vc = 0;
   if (!is_transposed) {
      unsigned max_vc = MIN2(8u, 16u / elem_bytes);
      for (unsigned pass = 0; pass < 2 && !vc; pass++) {
         for (unsigned cand = max_vc; cand >= 2; cand /= 2) {
            if (cand * elem_bytes < 4 || (chunk_cols % cand) != 0)
               continue;
            unsigned total = chunk_rows * (chunk_cols / cand);
            if (pass == 0 && total < wg_threads)
               continue;
            vr = 1;
            vc = cand;
            break;
         }
      }
   } else {
      static const unsigned tr_cands[][2] = {
         { 4, 4 }, { 4, 2 }, { 2, 4 }, { 2, 2 }, { 4, 1 }, { 2, 1 },
      };
      for (unsigned pass = 0; pass < 2 && !vc; pass++) {
         for (unsigned ci = 0; ci < ARRAY_SIZE(tr_cands); ci++) {
            unsigned cr = tr_cands[ci][0];
            unsigned cc = tr_cands[ci][1];
            if (cc * elem_bytes < 4 || cc * elem_bytes > 16 ||
                (chunk_rows % cr) != 0 || (chunk_cols % cc) != 0)
               continue;
            unsigned total = (chunk_rows / cr) * (chunk_cols / cc);
            if (pass == 0 && total < wg_threads)
               continue;
            vr = cr;
            vc = cc;
            break;
         }
      }
   }
   if (!vr || !vc)
      return false;

   unsigned tiles_per_row = chunk_cols / vc;
   unsigned total_tiles = (chunk_rows / vr) * tiles_per_row;
   *out = (struct linear_stage_plan){
      .vr = vr,
      .vc = vc,
      .is_transposed = is_transposed,
      .wg_threads = wg_threads,
      .tiles_per_row = tiles_per_row,
      .total_tiles = total_tiles,
      .iters = DIV_ROUND_UP(total_tiles, wg_threads),
      .nw = (vc * elem_bytes) / 4,
      .elems_per_u32 = 4 / elem_bytes,
      .elem_bits = elem_bits,
      .elem_bytes = elem_bytes,
   };
   return true;
}

static bool
plan_can_split_prefetch(const struct linear_stage_plan *plan)
{
   return plan->iters <= LINEAR_STAGE_MAX_SPLIT_ITERS &&
          (plan->total_tiles % plan->wg_threads) == 0;
}

static unsigned
plan_prefetch_gprs(const struct linear_stage_plan *plan)
{
   return plan->iters * plan->vr * plan->nw;
}

static void
emit_stage_chunk_linear_load_regs(nir_builder *b,
                                  nir_cmat_call_instr *orig_call,
                                  const struct linear_stage_plan *plan,
                                  bool is_col_dyn,
                                  unsigned k0_imm,
                                  nir_def *k0_dyn,
                                  enum glsl_base_type elem_type,
                                  struct linear_stage_regs *regs)
{
   assert(plan_can_split_prefetch(plan));
   unsigned vr = plan->vr, vc = plan->vc, nw = plan->nw;
   unsigned elem_bits = plan->elem_bits, elem_bytes = plan->elem_bytes;

   struct nir_calc_tensor_info tinfo = {0};
   nir_calc_tensor_derefs_init(b, &tinfo, orig_call);
   tinfo.wg = false;
   tinfo.row_imm_offset = is_col_dyn ? 0 : k0_imm;
   tinfo.col_imm_offset = is_col_dyn ? k0_imm : 0;
   tinfo.row_dyn_offset = is_col_dyn ? NULL : k0_dyn;
   tinfo.col_dyn_offset = is_col_dyn ? k0_dyn : NULL;

   bool contig_fast = false;
   if (!tinfo.decode_fnptr &&
       tinfo.clamp_mode == NIR_TENSOR_CLAMP_UNDEFINED &&
       tinfo.spans->num_components == 2 &&
       (!tinfo.view || plan->is_transposed)) {
      unsigned contig_v = plan->is_transposed ? vr : vc;
      contig_fast = layout_is_contiguous_2d(b->impl,
                                            nir_src_as_deref(orig_call->params[2]),
                                            contig_v);
   }

   nir_deref_instr *src_deref = nir_src_as_deref(orig_call->params[1]);
   if (tinfo.decode_fnptr &&
       nir_deref_mode_is_one_of(src_deref, nir_var_mem_ssbo | nir_var_mem_ubo)) {
      nir_def *addr = nir_deref_buffer_address(b, 1, 64, &src_deref->def);
      src_deref = nir_build_deref_cast(b, addr, nir_var_mem_global,
                                       src_deref->type, elem_bytes);
   }

   nir_def *tid = nir_load_local_invocation_index(b);
   for (unsigned it = 0; it < plan->iters; it++) {
      nir_def *tile_idx = it ? nir_iadd_imm(b, tid, it * plan->wg_threads) : tid;
      nir_def *tile_r = (plan->tiles_per_row > 1)
         ? nir_udiv_imm(b, tile_idx, plan->tiles_per_row) : tile_idx;
      nir_def *tile_c = (plan->tiles_per_row > 1)
         ? nir_umod_imm(b, tile_idx, plan->tiles_per_row) : nir_imm_int(b, 0);
      nir_def *r_base = (vr > 1)
         ? (util_is_power_of_two_nonzero(vr)
               ? nir_ishl_imm(b, tile_r, util_logbase2(vr))
               : nir_imul_imm(b, tile_r, vr))
         : tile_r;
      nir_def *c_base = (vc > 1)
         ? (util_is_power_of_two_nonzero(vc)
               ? nir_ishl_imm(b, tile_c, util_logbase2(vc))
               : nir_imul_imm(b, tile_c, vc))
         : tile_c;
      regs->r_base[it] = r_base;
      regs->c_base[it] = c_base;

      nir_def *elems[4][8];
      if (!plan->is_transposed) {
         for (unsigned r = 0; r < vr; r++) {
            nir_def *row = r ? nir_iadd_imm(b, r_base, r) : r_base;
            if (contig_fast) {
               tinfo.clipped_if = NULL;
               nir_deref_instr *base_deref = src_deref;
               nir_calc_tensor_derefs(b, &tinfo, row, c_base, &base_deref);
               for (unsigned c = 0; c < vc;) {
                  unsigned w = MIN2(4u, vc - c);
                  nir_deref_instr *ed = c
                     ? nir_build_deref_ptr_as_array(b, base_deref,
                           nir_imm_intN_t(b, c, base_deref->def.bit_size))
                     : base_deref;
                  nir_deref_instr *vd = (w > 1)
                     ? nir_build_deref_cast(b, &ed->def, ed->modes,
                                            glsl_vector_type(elem_type, w),
                                            elem_bytes)
                     : ed;
                  nir_def *vec = nir_load_deref(b, vd);
                  for (unsigned k = 0; k < w; k++)
                     elems[r][c + k] = nir_channel(b, vec, k);
                  c += w;
               }
               if (tinfo.clipped_if) {
                  nir_push_else(b, tinfo.clipped_if);
                  nir_pop_if(b, tinfo.clipped_if);
                  for (unsigned c = 0; c < vc; c++)
                     elems[r][c] = nir_if_phi(b, elems[r][c], nir_undef(b, 1, elem_bits));
               }
               continue;
            }
            for (unsigned c = 0; c < vc; c++) {
               nir_def *col = c ? nir_iadd_imm(b, c_base, c) : c_base;
               tinfo.clipped_if = NULL;
               nir_deref_instr *iter_deref = src_deref;
               nir_def *idx =
                  nir_calc_tensor_derefs(b, &tinfo, row, col, &iter_deref);
               nir_def *val;
               if (!tinfo.decode_fnptr) {
                  if (tinfo.clamp_mode == NIR_TENSOR_CLAMP_CONSTANT &&
                      tinfo.clamp_value) {
                     nir_if *load_if = nir_push_if(b, nir_inot(b, tinfo.do_clamp));
                     nir_def *loaded = nir_load_deref(b, iter_deref);
                     nir_push_else(b, load_if);
                     nir_def *clamped = nir_u2uN(b, tinfo.clamp_value, elem_bits);
                     nir_pop_if(b, load_if);
                     val = nir_if_phi(b, loaded, clamped);
                  } else {
                     val = nir_load_deref(b, iter_deref);
                  }
               } else {
                  if (tinfo.clamp_mode == NIR_TENSOR_CLAMP_CONSTANT &&
                      tinfo.clamp_value) {
                     val = nir_bcsel(b, tinfo.do_clamp,
                                     nir_u2uN(b, tinfo.clamp_value, elem_bits), idx);
                  } else {
                     val = idx;
                  }
               }
               if (tinfo.clipped_if) {
                  nir_push_else(b, tinfo.clipped_if);
                  nir_pop_if(b, tinfo.clipped_if);
                  val = nir_if_phi(b, val, nir_undef(b, 1, elem_bits));
               }
               elems[r][c] = val;
            }
         }
      } else {
         for (unsigned c = 0; c < vc; c++) {
            nir_def *col = c ? nir_iadd_imm(b, c_base, c) : c_base;
            if (contig_fast) {
               tinfo.clipped_if = NULL;
               nir_deref_instr *base_deref = src_deref;
               nir_calc_tensor_derefs(b, &tinfo, r_base, col, &base_deref);
               for (unsigned r = 0; r < vr;) {
                  unsigned w = MIN2(4u, vr - r);
                  nir_deref_instr *ed = r
                     ? nir_build_deref_ptr_as_array(b, base_deref,
                           nir_imm_intN_t(b, r, base_deref->def.bit_size))
                     : base_deref;
                  nir_deref_instr *vd = (w > 1)
                     ? nir_build_deref_cast(b, &ed->def, ed->modes,
                                            glsl_vector_type(elem_type, w),
                                            elem_bytes)
                     : ed;
                  nir_def *vec = nir_load_deref(b, vd);
                  for (unsigned k = 0; k < w; k++)
                     elems[r + k][c] = nir_channel(b, vec, k);
                  r += w;
               }
               if (tinfo.clipped_if) {
                  nir_push_else(b, tinfo.clipped_if);
                  nir_pop_if(b, tinfo.clipped_if);
                  for (unsigned r = 0; r < vr; r++)
                     elems[r][c] = nir_if_phi(b, elems[r][c], nir_undef(b, 1, elem_bits));
               }
               continue;
            }
            for (unsigned r = 0; r < vr; r++) {
               nir_def *row = r ? nir_iadd_imm(b, r_base, r) : r_base;
               tinfo.clipped_if = NULL;
               nir_deref_instr *iter_deref = src_deref;
               nir_def *idx =
                  nir_calc_tensor_derefs(b, &tinfo, row, col, &iter_deref);
               nir_def *val;
               if (!tinfo.decode_fnptr) {
                  if (tinfo.clamp_mode == NIR_TENSOR_CLAMP_CONSTANT &&
                      tinfo.clamp_value) {
                     nir_if *load_if = nir_push_if(b, nir_inot(b, tinfo.do_clamp));
                     nir_def *loaded = nir_load_deref(b, iter_deref);
                     nir_push_else(b, load_if);
                     nir_def *clamped = nir_u2uN(b, tinfo.clamp_value, elem_bits);
                     nir_pop_if(b, load_if);
                     val = nir_if_phi(b, loaded, clamped);
                  } else {
                     val = nir_load_deref(b, iter_deref);
                  }
               } else {
                  if (tinfo.clamp_mode == NIR_TENSOR_CLAMP_CONSTANT &&
                      tinfo.clamp_value) {
                     val = nir_bcsel(b, tinfo.do_clamp,
                                     nir_u2uN(b, tinfo.clamp_value, elem_bits), idx);
                  } else {
                     val = idx;
                  }
               }
               if (tinfo.clipped_if) {
                  nir_push_else(b, tinfo.clipped_if);
                  nir_pop_if(b, tinfo.clipped_if);
                  val = nir_if_phi(b, val, nir_undef(b, 1, elem_bits));
               }
               elems[r][c] = val;
            }
         }
      }

      for (unsigned r = 0; r < vr; r++) {
         for (unsigned w = 0; w < nw; w++) {
            if (elem_bytes == 4) {
               regs->words[it][r][w] = elems[r][w];
            } else if (elem_bytes == 2) {
               regs->words[it][r][w] =
                  nir_pack_bits(b, nir_vec2(b, elems[r][2 * w],
                                            elems[r][2 * w + 1]), 32);
            } else {
               regs->words[it][r][w] =
                  nir_pack_bits(b, nir_vec4(b, elems[r][4 * w],
                                            elems[r][4 * w + 1],
                                            elems[r][4 * w + 2],
                                            elems[r][4 * w + 3]), 32);
            }
         }
      }
   }
}

static void
emit_stage_chunk_linear_store_regs(nir_builder *b,
                                   const struct linear_stage_plan *plan,
                                   const struct linear_stage_regs *regs,
                                   nir_deref_instr *shmem_deref,
                                   nir_def *shmem_base_off,
                                   unsigned row_stride)
{
   unsigned vr = plan->vr, nw = plan->nw;
   unsigned row_bytes = row_stride * plan->elem_bytes;
   unsigned elems_per_u32 = plan->elems_per_u32;

   for (unsigned it = 0; it < plan->iters; it++) {
      nir_def *r_base = regs->r_base[it];
      nir_def *c_base = regs->c_base[it];
      for (unsigned r = 0; r < vr; r++) {
         nir_def *row = r ? nir_iadd_imm(b, r_base, r) : r_base;
         nir_def *sh_off = nir_iadd(b, nir_imul_imm(b, row, row_stride), c_base);
         if (shmem_base_off)
            sh_off = nir_iadd(b, sh_off, shmem_base_off);

         if (nw == 4 && (row_bytes % 16) == 0) {
            nir_deref_instr *ptr =
               nir_build_deref_ptr_as_array(b, shmem_deref, sh_off);
            nir_deref_instr *cast =
               nir_build_deref_cast(b, &ptr->def, ptr->modes,
                                    glsl_uvec4_type(), 16);
            nir_store_deref(b, cast,
                            nir_vec4(b, regs->words[it][r][0],
                                     regs->words[it][r][1],
                                     regs->words[it][r][2],
                                     regs->words[it][r][3]),
                            0xf);
         } else if (nw % 2 == 0 && (row_bytes % 8) == 0) {
            for (unsigned w = 0; w < nw; w += 2) {
               nir_def *off = w
                  ? nir_iadd_imm(b, sh_off, w * elems_per_u32) : sh_off;
               nir_deref_instr *ptr =
                  nir_build_deref_ptr_as_array(b, shmem_deref, off);
               nir_deref_instr *cast =
                  nir_build_deref_cast(b, &ptr->def, ptr->modes,
                                       glsl_uvec2_type(), 8);
               nir_store_deref(b, cast,
                               nir_vec2(b, regs->words[it][r][w],
                                        regs->words[it][r][w + 1]), 0x3);
            }
         } else {
            for (unsigned w = 0; w < nw; w++) {
               nir_def *off = w
                  ? nir_iadd_imm(b, sh_off, w * elems_per_u32) : sh_off;
               nir_deref_instr *ptr =
                  nir_build_deref_ptr_as_array(b, shmem_deref, off);
               nir_deref_instr *cast =
                  nir_build_deref_cast(b, &ptr->def, ptr->modes,
                                       glsl_uint_type(), 4);
               nir_store_deref(b, cast, regs->words[it][r][w], 0x1);
            }
         }
      }
   }
}

/*
 * Cooperatively stage a 2D chunk (chunk_rows x chunk_cols) of a tensor_load
 * into row-major shared memory (row_stride elements/row) using linear thread
 * distribution with V contiguous elements along the global-contiguous axis.
 *
 * For non-transposed tensors (e.g. row-major F16 or quantized Q4_K/Q8_0 A),
 * each thread loads/decodes V = 4..8 contiguous K-elements on the same row so
 * NIR CSE hoists quant block headers/scales once per V weights and emits
 * packed 64/128-bit shared stores.
 *
 * For 2D transposed tensors (view_permutations = {1, 0}, e.g. B stored [N, K]),
 * each thread loads a V_r x V_c micro-tile in K-contiguous order so global
 * loads vectorize along K while shared stores pack along N.
 */
static bool
emit_stage_chunk_linear(nir_builder *b,
                        nir_cmat_call_instr *orig_call,
                        const struct nir_cmat_tensor_load *orig_tl,
                        nir_deref_instr *shmem_deref,
                        unsigned row_stride,
                        unsigned chunk_rows,
                        unsigned chunk_cols,
                        bool is_col_dyn,
                        unsigned k0_imm,
                        nir_def *k0_dyn,
                        enum glsl_base_type elem_type)
{
   unsigned elem_bits = glsl_base_type_bit_size(elem_type);
   unsigned elem_bytes = elem_bits / 8;
   if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4)
      return false;

   unsigned wg_threads = MAX2(1u, b->shader->info.workgroup_size[0]) *
                         MAX2(1u, b->shader->info.workgroup_size[1]) *
                         MAX2(1u, b->shader->info.workgroup_size[2]);
   if (wg_threads < 32)
      return false;

   bool is_transposed =
      orig_tl->tensor_view && !orig_tl->view_has_dims &&
      orig_tl->view_permutations[0] == 1 && orig_tl->view_permutations[1] == 0;

   unsigned vr = 0, vc = 0;
   if (!is_transposed) {
      unsigned max_vc = MIN2(8u, 16u / elem_bytes);
      for (unsigned pass = 0; pass < 2 && !vc; pass++) {
         for (unsigned cand = max_vc; cand >= 2; cand /= 2) {
            if (cand * elem_bytes < 4 || (chunk_cols % cand) != 0)
               continue;
            unsigned total = chunk_rows * (chunk_cols / cand);
            if (pass == 0 && total < wg_threads)
               continue;
            vr = 1;
            vc = cand;
            break;
         }
      }
   } else {
      static const unsigned tr_cands[][2] = {
         { 4, 4 }, { 4, 2 }, { 2, 4 }, { 2, 2 }, { 4, 1 }, { 2, 1 },
      };
      for (unsigned pass = 0; pass < 2 && !vc; pass++) {
         for (unsigned ci = 0; ci < ARRAY_SIZE(tr_cands); ci++) {
            unsigned cr = tr_cands[ci][0];
            unsigned cc = tr_cands[ci][1];
            if (cc * elem_bytes < 4 || cc * elem_bytes > 16 ||
                (chunk_rows % cr) != 0 || (chunk_cols % cc) != 0)
               continue;
            unsigned total = (chunk_rows / cr) * (chunk_cols / cc);
            if (pass == 0 && total < wg_threads)
               continue;
            vr = cr;
            vc = cc;
            break;
         }
      }
   }
   if (!vr || !vc)
      return false;

   struct nir_calc_tensor_info tinfo = {0};
   nir_calc_tensor_derefs_init(b, &tinfo, orig_call);
   tinfo.wg = false;
   tinfo.row_imm_offset = is_col_dyn ? 0 : k0_imm;
   tinfo.col_imm_offset = is_col_dyn ? k0_imm : 0;
   tinfo.row_dyn_offset = is_col_dyn ? NULL : k0_dyn;
   tinfo.col_dyn_offset = is_col_dyn ? k0_dyn : NULL;

   /* Detect unclamped non-decoded contiguous 2D accesses along the inner
    * global-memory dimension so all V loads share one 64-bit base deref and
    * nir_opt_load_store_vectorize merges them into 64/128-bit DEVICE_LOADs. */
   bool contig_fast = false;
   if (!tinfo.decode_fnptr &&
       tinfo.clamp_mode == NIR_TENSOR_CLAMP_UNDEFINED &&
       tinfo.spans->num_components == 2 &&
       (!tinfo.view || is_transposed)) {
      unsigned contig_v = is_transposed ? vr : vc;
      contig_fast = layout_is_contiguous_2d(b->impl,
                                            nir_src_as_deref(orig_call->params[2]),
                                            contig_v);
   }

   nir_deref_instr *src_deref = nir_src_as_deref(orig_call->params[1]);
   if (tinfo.decode_fnptr &&
       nir_deref_mode_is_one_of(src_deref, nir_var_mem_ssbo | nir_var_mem_ubo)) {
      nir_def *addr = nir_deref_buffer_address(b, 1, 64, &src_deref->def);
      src_deref = nir_build_deref_cast(b, addr, nir_var_mem_global,
                                       src_deref->type, elem_bytes);
   }

   nir_def *tid = nir_load_local_invocation_index(b);
   unsigned tiles_per_row = chunk_cols / vc;
   unsigned total_tiles = (chunk_rows / vr) * tiles_per_row;
   unsigned iters = DIV_ROUND_UP(total_tiles, wg_threads);
   unsigned row_bytes = row_stride * elem_bytes;
   unsigned nw = (vc * elem_bytes) / 4;
   unsigned elems_per_u32 = 4 / elem_bytes;

   for (unsigned it = 0; it < iters; it++) {
      nir_def *tile_idx = it ? nir_iadd_imm(b, tid, it * wg_threads) : tid;
      nir_if *guard = NULL;
      if ((it + 1) * wg_threads > total_tiles)
         guard = nir_push_if(b, nir_ult_imm(b, tile_idx, total_tiles));

      nir_def *tile_r = (tiles_per_row > 1)
         ? nir_udiv_imm(b, tile_idx, tiles_per_row) : tile_idx;
      nir_def *tile_c = (tiles_per_row > 1)
         ? nir_umod_imm(b, tile_idx, tiles_per_row) : nir_imm_int(b, 0);
      nir_def *r_base = (vr > 1)
         ? (util_is_power_of_two_nonzero(vr)
               ? nir_ishl_imm(b, tile_r, util_logbase2(vr))
               : nir_imul_imm(b, tile_r, vr))
         : tile_r;
      nir_def *c_base = (vc > 1)
         ? (util_is_power_of_two_nonzero(vc)
               ? nir_ishl_imm(b, tile_c, util_logbase2(vc))
               : nir_imul_imm(b, tile_c, vc))
         : tile_c;

      nir_def *elems[4][8];
      if (!is_transposed) {
         for (unsigned r = 0; r < vr; r++) {
            nir_def *row = r ? nir_iadd_imm(b, r_base, r) : r_base;
            if (contig_fast) {
               tinfo.clipped_if = NULL;
               nir_deref_instr *base_deref = src_deref;
               nir_calc_tensor_derefs(b, &tinfo, row, c_base, &base_deref);
               for (unsigned c = 0; c < vc;) {
                  unsigned w = MIN2(4u, vc - c);
                  nir_deref_instr *ed = c
                     ? nir_build_deref_ptr_as_array(b, base_deref,
                           nir_imm_intN_t(b, c, base_deref->def.bit_size))
                     : base_deref;
                  nir_deref_instr *vd = (w > 1)
                     ? nir_build_deref_cast(b, &ed->def, ed->modes,
                                            glsl_vector_type(elem_type, w),
                                            elem_bytes)
                     : ed;
                  nir_def *vec = nir_load_deref(b, vd);
                  for (unsigned k = 0; k < w; k++)
                     elems[r][c + k] = nir_channel(b, vec, k);
                  c += w;
               }
               if (tinfo.clipped_if) {
                  nir_push_else(b, tinfo.clipped_if);
                  nir_pop_if(b, tinfo.clipped_if);
                  for (unsigned c = 0; c < vc; c++)
                     elems[r][c] = nir_if_phi(b, elems[r][c], nir_undef(b, 1, elem_bits));
               }
               continue;
            }
            for (unsigned c = 0; c < vc; c++) {
               nir_def *col = c ? nir_iadd_imm(b, c_base, c) : c_base;
               tinfo.clipped_if = NULL;
               nir_deref_instr *iter_deref = src_deref;
               nir_def *idx =
                  nir_calc_tensor_derefs(b, &tinfo, row, col, &iter_deref);
               nir_def *val;
               if (!tinfo.decode_fnptr) {
                  if (tinfo.clamp_mode == NIR_TENSOR_CLAMP_CONSTANT &&
                      tinfo.clamp_value) {
                     nir_if *load_if = nir_push_if(b, nir_inot(b, tinfo.do_clamp));
                     nir_def *loaded = nir_load_deref(b, iter_deref);
                     nir_push_else(b, load_if);
                     nir_def *clamped = nir_u2uN(b, tinfo.clamp_value, elem_bits);
                     nir_pop_if(b, load_if);
                     val = nir_if_phi(b, loaded, clamped);
                  } else {
                     val = nir_load_deref(b, iter_deref);
                  }
               } else {
                  if (tinfo.clamp_mode == NIR_TENSOR_CLAMP_CONSTANT &&
                      tinfo.clamp_value) {
                     val = nir_bcsel(b, tinfo.do_clamp,
                                     nir_u2uN(b, tinfo.clamp_value, elem_bits), idx);
                  } else {
                     val = idx;
                  }
               }
               if (tinfo.clipped_if) {
                  nir_push_else(b, tinfo.clipped_if);
                  nir_pop_if(b, tinfo.clipped_if);
                  val = nir_if_phi(b, val, nir_undef(b, 1, elem_bits));
               }
               elems[r][c] = val;
            }
         }
      } else {
         for (unsigned c = 0; c < vc; c++) {
            nir_def *col = c ? nir_iadd_imm(b, c_base, c) : c_base;
            if (contig_fast) {
               tinfo.clipped_if = NULL;
               nir_deref_instr *base_deref = src_deref;
               nir_calc_tensor_derefs(b, &tinfo, r_base, col, &base_deref);
               for (unsigned r = 0; r < vr;) {
                  unsigned w = MIN2(4u, vr - r);
                  nir_deref_instr *ed = r
                     ? nir_build_deref_ptr_as_array(b, base_deref,
                           nir_imm_intN_t(b, r, base_deref->def.bit_size))
                     : base_deref;
                  nir_deref_instr *vd = (w > 1)
                     ? nir_build_deref_cast(b, &ed->def, ed->modes,
                                            glsl_vector_type(elem_type, w),
                                            elem_bytes)
                     : ed;
                  nir_def *vec = nir_load_deref(b, vd);
                  for (unsigned k = 0; k < w; k++)
                     elems[r + k][c] = nir_channel(b, vec, k);
                  r += w;
               }
               if (tinfo.clipped_if) {
                  nir_push_else(b, tinfo.clipped_if);
                  nir_pop_if(b, tinfo.clipped_if);
                  for (unsigned r = 0; r < vr; r++)
                     elems[r][c] = nir_if_phi(b, elems[r][c], nir_undef(b, 1, elem_bits));
               }
               continue;
            }
            for (unsigned r = 0; r < vr; r++) {
               nir_def *row = r ? nir_iadd_imm(b, r_base, r) : r_base;
               tinfo.clipped_if = NULL;
               nir_deref_instr *iter_deref = src_deref;
               nir_def *idx =
                  nir_calc_tensor_derefs(b, &tinfo, row, col, &iter_deref);
               nir_def *val;
               if (!tinfo.decode_fnptr) {
                  if (tinfo.clamp_mode == NIR_TENSOR_CLAMP_CONSTANT &&
                      tinfo.clamp_value) {
                     nir_if *load_if = nir_push_if(b, nir_inot(b, tinfo.do_clamp));
                     nir_def *loaded = nir_load_deref(b, iter_deref);
                     nir_push_else(b, load_if);
                     nir_def *clamped = nir_u2uN(b, tinfo.clamp_value, elem_bits);
                     nir_pop_if(b, load_if);
                     val = nir_if_phi(b, loaded, clamped);
                  } else {
                     val = nir_load_deref(b, iter_deref);
                  }
               } else {
                  if (tinfo.clamp_mode == NIR_TENSOR_CLAMP_CONSTANT &&
                      tinfo.clamp_value) {
                     val = nir_bcsel(b, tinfo.do_clamp,
                                     nir_u2uN(b, tinfo.clamp_value, elem_bits), idx);
                  } else {
                     val = idx;
                  }
               }
               if (tinfo.clipped_if) {
                  nir_push_else(b, tinfo.clipped_if);
                  nir_pop_if(b, tinfo.clipped_if);
                  val = nir_if_phi(b, val, nir_undef(b, 1, elem_bits));
               }
               elems[r][c] = val;
            }
         }
      }

      /* Pack each row of vc elements into u32 words and emit aligned
       * 128-bit / 64-bit / 32-bit shared stores. */
      for (unsigned r = 0; r < vr; r++) {
         nir_def *row = r
            ? (util_is_power_of_two_nonzero(vr)
                  ? nir_ior_imm(b, r_base, r)
                  : nir_iadd_imm(b, r_base, r))
            : r_base;
         nir_def *words[4];
         for (unsigned w = 0; w < nw; w++) {
            if (elem_bytes == 4) {
               words[w] = elems[r][w];
            } else if (elem_bytes == 2) {
               words[w] = nir_pack_bits(b, nir_vec2(b, elems[r][2 * w],
                                                    elems[r][2 * w + 1]), 32);
            } else {
               words[w] = nir_pack_bits(b, nir_vec4(b, elems[r][4 * w],
                                                    elems[r][4 * w + 1],
                                                    elems[r][4 * w + 2],
                                                    elems[r][4 * w + 3]), 32);
            }
         }

         nir_def *sh_off = nir_iadd(b, nir_imul_imm(b, row, row_stride), c_base);
         if (nw == 4 && (row_bytes % 16) == 0) {
            nir_deref_instr *ptr =
               nir_build_deref_ptr_as_array(b, shmem_deref, sh_off);
            nir_deref_instr *cast =
               nir_build_deref_cast(b, &ptr->def, ptr->modes,
                                    glsl_uvec4_type(), 16);
            nir_store_deref(b, cast, nir_vec(b, words, 4), 0xf);
         } else if (nw % 2 == 0 && (row_bytes % 8) == 0) {
            for (unsigned w = 0; w < nw; w += 2) {
               nir_def *off = w
                  ? nir_iadd_imm(b, sh_off, w * elems_per_u32) : sh_off;
               nir_deref_instr *ptr =
                  nir_build_deref_ptr_as_array(b, shmem_deref, off);
               nir_deref_instr *cast =
                  nir_build_deref_cast(b, &ptr->def, ptr->modes,
                                       glsl_uvec2_type(), 8);
               nir_store_deref(b, cast, nir_vec2(b, words[w], words[w + 1]), 0x3);
            }
         } else {
            for (unsigned w = 0; w < nw; w++) {
               nir_def *off = w
                  ? nir_iadd_imm(b, sh_off, w * elems_per_u32) : sh_off;
               nir_deref_instr *ptr =
                  nir_build_deref_ptr_as_array(b, shmem_deref, off);
               nir_deref_instr *cast =
                  nir_build_deref_cast(b, &ptr->def, ptr->modes,
                                       glsl_uint_type(), 4);
               nir_store_deref(b, cast, words[w], 0x1);
            }
         }
      }

      if (guard)
         nir_pop_if(b, guard);
   }

   return true;
}

/*
 * Decode/load an unshared 8 x (chosen_k_stage * 8) strip of 16-bit operand A
 * directly into registers (V = 2 * chosen_k_stage contiguous K-elements per
 * lane on the lane's MMA row) and redistribute into Apple9's 8x8 MMA lane
 * layout via intra-subgroup shuffles (zero shared memory, zero barriers).
 */
static void
emit_direct_a_shuffle_8x8(nir_builder *b,
                          nir_cmat_call_instr *orig_call,
                          nir_def *m_tile_row_base,
                          unsigned k0_imm,
                          nir_def *k0_dyn,
                          unsigned chosen_k_stage,
                          enum glsl_base_type a_elem,
                          nir_deref_instr **out_derefs)
{
   assert(chosen_k_stage == 2 || chosen_k_stage == 4);
   unsigned elem_bits = glsl_base_type_bit_size(a_elem);
   unsigned elem_bytes = elem_bits / 8;
   unsigned v_len = chosen_k_stage * 2; /* 4 or 8 contiguous K-elements */

   struct nir_calc_tensor_info tinfo = {0};
   nir_calc_tensor_derefs_init(b, &tinfo, orig_call);
   tinfo.wg = false;
   tinfo.row_imm_offset = 0;
   tinfo.col_imm_offset = k0_imm;
   tinfo.row_dyn_offset = NULL;
   tinfo.col_dyn_offset = k0_dyn;

   bool contig_fast =
      !tinfo.decode_fnptr &&
      tinfo.clamp_mode == NIR_TENSOR_CLAMP_UNDEFINED &&
      !tinfo.view &&
      tinfo.spans->num_components == 2 &&
      layout_is_contiguous_2d(b->impl, nir_src_as_deref(orig_call->params[2]),
                              v_len);

   nir_deref_instr *src_deref = nir_src_as_deref(orig_call->params[1]);
   if (tinfo.decode_fnptr &&
       nir_deref_mode_is_one_of(src_deref, nir_var_mem_ssbo | nir_var_mem_ubo)) {
      nir_def *addr = nir_deref_buffer_address(b, 1, 64, &src_deref->def);
      src_deref = nir_build_deref_cast(b, addr, nir_var_mem_global,
                                       src_deref->type, elem_bytes);
   }

   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *lane_row = nir_ior(b,
      nir_ushr_imm(b, nir_iand_imm(b, lane, 16), 2),
      nir_iand_imm(b, nir_ushr_imm(b, lane, 1), 3));
   nir_def *q = nir_ior(b,
      nir_ushr_imm(b, nir_iand_imm(b, lane, 8), 2),
      nir_iand_imm(b, lane, 1));
   nir_def *row = nir_iadd(b, m_tile_row_base, lane_row);
   nir_def *col_base = nir_ishl_imm(b, q, util_logbase2(v_len));

   nir_def *elems[8];
   if (contig_fast) {
      nir_deref_instr *base_deref = src_deref;
      nir_calc_tensor_derefs(b, &tinfo, row, col_base, &base_deref);
      for (unsigned c = 0; c < v_len;) {
         unsigned w = MIN2(4u, v_len - c);
         nir_deref_instr *ed = c
            ? nir_build_deref_ptr_as_array(b, base_deref,
                  nir_imm_intN_t(b, c, base_deref->def.bit_size))
            : base_deref;
         nir_deref_instr *vd = (w > 1)
            ? nir_build_deref_cast(b, &ed->def, ed->modes,
                                   glsl_vector_type(a_elem, w), elem_bytes)
            : ed;
         nir_def *vec = nir_load_deref(b, vd);
         for (unsigned k = 0; k < w; k++)
            elems[c + k] = nir_channel(b, vec, k);
         c += w;
      }
   } else {
      for (unsigned c = 0; c < v_len; c++) {
         nir_def *col = c ? nir_iadd_imm(b, col_base, c) : col_base;
         tinfo.clipped_if = NULL;
         nir_deref_instr *iter_deref = src_deref;
         nir_def *idx =
            nir_calc_tensor_derefs(b, &tinfo, row, col, &iter_deref);
         nir_def *val;
         if (!tinfo.decode_fnptr) {
            if (tinfo.clamp_mode == NIR_TENSOR_CLAMP_CONSTANT &&
                tinfo.clamp_value) {
               nir_if *load_if = nir_push_if(b, nir_inot(b, tinfo.do_clamp));
               nir_def *loaded = nir_load_deref(b, iter_deref);
               nir_push_else(b, load_if);
               nir_def *clamped = nir_u2uN(b, tinfo.clamp_value, elem_bits);
               nir_pop_if(b, load_if);
               val = nir_if_phi(b, loaded, clamped);
            } else {
               val = nir_load_deref(b, iter_deref);
            }
         } else {
            if (tinfo.clamp_mode == NIR_TENSOR_CLAMP_CONSTANT &&
                tinfo.clamp_value) {
               val = nir_bcsel(b, tinfo.do_clamp,
                               nir_u2uN(b, tinfo.clamp_value, elem_bits), idx);
            } else {
               val = idx;
            }
         }
         if (tinfo.clipped_if) {
            nir_push_else(b, tinfo.clipped_if);
            nir_pop_if(b, tinfo.clipped_if);
            val = nir_if_phi(b, val, nir_undef(b, 1, elem_bits));
         }
         elems[c] = val;
      }
   }

   nir_def *w[4];
   for (unsigned p = 0; p < chosen_k_stage; p++)
      w[p] = nir_pack_bits(b, nir_vec2(b, elems[2 * p], elems[2 * p + 1]), 32);

   nir_def *out_u32[4];
   nir_def *b0 = nir_ine_imm(b, nir_iand_imm(b, lane, 1), 0);
   if (chosen_k_stage == 4) {
      nir_def *t0 = nir_shuffle_xor(b, nir_bcsel(b, b0, w[0], w[1]),
                                    nir_imm_int(b, 1));
      nir_def *t2 = nir_shuffle_xor(b, nir_bcsel(b, b0, w[2], w[3]),
                                    nir_imm_int(b, 1));
      nir_def *u0 = nir_bcsel(b, b0, t0, w[0]);
      nir_def *u1 = nir_bcsel(b, b0, w[1], t0);
      nir_def *u2 = nir_bcsel(b, b0, t2, w[2]);
      nir_def *u3 = nir_bcsel(b, b0, w[3], t2);

      nir_def *b1 = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
      nir_def *s0 = nir_shuffle_xor(b, nir_bcsel(b, b1, u0, u2),
                                    nir_imm_int(b, 8));
      nir_def *s1 = nir_shuffle_xor(b, nir_bcsel(b, b1, u1, u3),
                                    nir_imm_int(b, 8));
      out_u32[0] = nir_bcsel(b, b1, s0, u0);
      out_u32[1] = nir_bcsel(b, b1, s1, u1);
      out_u32[2] = nir_bcsel(b, b1, u2, s0);
      out_u32[3] = nir_bcsel(b, b1, u3, s1);
   } else {
      nir_def *src0 = nir_ior(b, nir_iand_imm(b, lane, ~9u),
                              nir_iand_imm(b, nir_ushr_imm(b, q, 1), 1));
      nir_def *src1 = nir_ior_imm(b, src0, 8);
      nir_def *t0 = nir_shuffle(b, w[0], src0);
      nir_def *t1 = nir_shuffle(b, w[1], src0);
      out_u32[0] = nir_bcsel(b, b0, t1, t0);
      nir_def *s0 = nir_shuffle(b, w[0], src1);
      nir_def *s1 = nir_shuffle(b, w[1], src1);
      out_u32[1] = nir_bcsel(b, b0, s1, s0);
   }

   for (unsigned k_local = 0; k_local < chosen_k_stage; k_local++) {
      nir_def *u = nir_unpack_bits(b, out_u32[k_local], 16);
      nir_cmat_construct(b, &out_derefs[k_local]->def, nir_channel(b, u, 0));
      nir_cmat_insert(b, &out_derefs[k_local]->def, nir_channel(b, u, 1),
                      &out_derefs[k_local]->def, nir_imm_int(b, 1));
   }
}

static bool
try_split_cmat_muladd_staged(nir_builder *b,
                             nir_function_impl *impl,
                             nir_intrinsic_instr *intr,
                             struct split_mat *result_split,
                             struct split_mat *a_split,
                             struct split_mat *b_split,
                             struct split_mat *c_split,
                             struct split_info *info)
{
   if (!info->stage_wg_ab || !result_split || !result_split->box.wg_split ||
       !a_split || !b_split || !c_split)
      return false;

   unsigned sg_rows = result_split->box.inner_rows;
   unsigned sg_cols = result_split->box.inner_cols;
   unsigned num_sg = info->num_sg_mat_per_wg;
   if (num_sg <= 1)
      return false;

   unsigned m_splits = result_split->box.outer_rows;
   unsigned n_splits = result_split->box.outer_cols;
   unsigned k_splits = a_split->box.outer_cols * a_split->box.inner_cols;
   if (k_splits == 0 || b_split->box.outer_rows * b_split->box.inner_rows != k_splits)
      return false;

   unsigned m_gran = result_split->desc.rows;
   unsigned n_gran = result_split->desc.cols;
   unsigned k_gran = a_split->desc.cols;
   unsigned m_tiles = m_splits * sg_rows;
   unsigned n_tiles = n_splits * sg_cols;
   unsigned M = m_tiles * m_gran;
   unsigned N = n_tiles * n_gran;

   enum glsl_base_type a_elem = a_split->desc.element_type;
   enum glsl_base_type b_elem = b_split->desc.element_type;
   unsigned a_elem_bytes = glsl_base_type_bit_size(a_elem) / 8;
   unsigned b_elem_bytes = glsl_base_type_bit_size(b_elem) / 8;

   struct wg_stage_operand a_op = {0}, b_op = {0};
   bool stage_a = sg_cols > 1 &&
      find_stageable_tensor_load(impl, intr, 1, info, &a_op);
   bool direct_a = false;
   if (!stage_a && sg_cols == 1 && info->direct_unshared_a_shuffle_8x8 &&
       m_gran == 8 && k_gran == 8 && a_elem_bytes == 2 &&
       find_stageable_tensor_load(impl, intr, 1, info, &a_op)) {
      struct nir_cmat_tensor_load a_tl = nir_cmat_call_tensor_load_info(a_op.load_call);
      bool a_transposed =
         a_tl.tensor_view && !a_tl.view_has_dims &&
         a_tl.view_permutations[0] == 1 && a_tl.view_permutations[1] == 0;
      if (!a_transposed)
         direct_a = true;
   }
   bool stage_b = sg_rows > 1 &&
      find_stageable_tensor_load(impl, intr, 2, info, &b_op);
   if (!stage_a && !stage_b && !direct_a)
      return false;

   unsigned hard_budget = shared_scratch_budget(info, info->max_shared_scratch_bytes);
   unsigned target_cap = info->stage_target_shared_bytes
                            ? MIN2(info->stage_target_shared_bytes,
                                   info->max_shared_scratch_bytes ? info->max_shared_scratch_bytes : info->stage_target_shared_bytes)
                            : info->max_shared_scratch_bytes;
   unsigned target_budget = shared_scratch_budget(info, target_cap);
   if ((stage_a || stage_b) && hard_budget == 0)
      return false;

   /* Choose largest K_stage_tiles in {4, 2, 1} dividing k_splits that fits
    * within the target shared-memory budget (falling back to hard_budget only
    * for K_stage_tiles == 1). */
   static const unsigned k_cands[] = { 4, 2, 1 };
   unsigned chosen_k_stage = 0;
   unsigned a_row_stride = 0, b_row_stride = 0;
   unsigned a_bytes = 0, b_bytes = 0;
   unsigned a_sg_r = 1, a_sg_c = 1, b_sg_r = 1, b_sg_c = 1;

   for (unsigned pass = 0; pass < 2 && !chosen_k_stage; pass++) {
      unsigned budget = (pass == 0) ? target_budget : hard_budget;
      if ((stage_a || stage_b) && budget == 0)
         continue;
      for (unsigned ci = 0; ci < ARRAY_SIZE(k_cands); ci++) {
         unsigned cand = k_cands[ci];
         if (pass == 1 && cand > 1)
            continue;
         if (k_splits % cand != 0)
            continue;
         /* Keep direct-register A live set compact (<= 8 GPRs per subgroup). */
         if (direct_a && cand == 4 && m_splits > 2)
            continue;
         if (direct_a && !stage_b && cand == 1)
            continue;

         unsigned k_stage = cand * k_gran;
         unsigned cur_a_sg_r = 1, cur_a_sg_c = 1;
         unsigned cur_b_sg_r = 1, cur_b_sg_c = 1;
         unsigned cur_a_stride = 0, cur_b_stride = 0;
         unsigned cur_a_bytes = 0, cur_b_bytes = 0;

         if (stage_a) {
            cur_a_sg_r = largest_divisor_le(m_tiles, num_sg);
            cur_a_sg_c = largest_divisor_le(cand, num_sg / cur_a_sg_r);
            cur_a_stride = shared_row_stride(info, k_stage, M, a_elem_bytes);
            cur_a_bytes = ALIGN_POT(M * cur_a_stride * a_elem_bytes, 16);
         }
         if (stage_b) {
            cur_b_sg_c = largest_divisor_le(n_tiles, num_sg);
            cur_b_sg_r = largest_divisor_le(cand, num_sg / cur_b_sg_c);
            cur_b_stride = shared_row_stride(info, N, k_stage, b_elem_bytes);
            cur_b_bytes = ALIGN_POT(k_stage * cur_b_stride * b_elem_bytes, 16);
         }

         if (!(stage_a || stage_b) || cur_a_bytes + cur_b_bytes <= budget) {
            /* For K_stage=32 (cand==4), avoid excessive unrolled load count
             * per subgroup unless it keeps tiles/sg compact (<= 8). */
            unsigned a_per_sg = stage_a ? (m_tiles / cur_a_sg_r) * (cand / cur_a_sg_c) : 0;
            unsigned b_per_sg = stage_b ? (cand / cur_b_sg_r) * (n_tiles / cur_b_sg_c) : 0;
            if (cand == 4 && (a_per_sg > 8 || b_per_sg > 8))
               continue;

            chosen_k_stage = cand;
            a_row_stride = cur_a_stride;
            b_row_stride = cur_b_stride;
            a_bytes = cur_a_bytes;
            b_bytes = cur_b_bytes;
            a_sg_r = cur_a_sg_r;
            a_sg_c = cur_a_sg_c;
            b_sg_r = cur_b_sg_r;
            b_sg_c = cur_b_sg_c;
            break;
         }
      }
   }

   if (!chosen_k_stage)
      return false;

   if (direct_a && chosen_k_stage != 2 && chosen_k_stage != 4) {
      direct_a = false;
      if (!stage_a && !stage_b)
         return false;
   }

   struct nir_cmat_tensor_load orig_a_tl = stage_a
      ? nir_cmat_call_tensor_load_info(a_op.load_call)
      : (struct nir_cmat_tensor_load){0};
   struct nir_cmat_tensor_load orig_b_tl = stage_b
      ? nir_cmat_call_tensor_load_info(b_op.load_call)
      : (struct nir_cmat_tensor_load){0};

   /* Double-buffered K-chunk shmem prefetch: when two staging buffers fit
    * within the 16 KiB/WG shmem occupancy tier (preserving >= 2 WGs/core),
    * accumulator pressure is moderate (num_c <= 16), K_stage >= 16 (cand >= 2),
    * and linear split-stage load/store uses <= 12 GPRs, overlap next-chunk
    * global loads with current-chunk MMAs and halve barrier count. */
   bool double_buf = false;
   struct linear_stage_plan db_a_plan = {0}, db_b_plan = {0};
   unsigned db_budget = MIN2(target_budget,
                             shared_scratch_budget(info, 16384));
   unsigned num_c_tiles = m_splits * n_splits;
   if ((stage_a || direct_a) && stage_b && k_splits >= 4 &&
       num_c_tiles <= 16 &&
       c_split->desc.element_type == result_split->desc.element_type &&
       db_budget > 0) {
      unsigned db_cands[2] = {
         chosen_k_stage,
         (!direct_a && chosen_k_stage >= 4 && (chosen_k_stage % 2) == 0)
            ? (chosen_k_stage / 2) : 0,
      };
      for (unsigned ci = 0; ci < 2; ci++) {
         unsigned cand = db_cands[ci];
         if (cand < 2 || cand >= k_splits || (k_splits % cand) != 0)
            continue;
         if (direct_a && cand != 2 && cand != 4)
            continue;
         unsigned k_stage = cand * k_gran;
         unsigned cur_a_stride = 0, cur_b_stride = 0;
         unsigned cur_a_bytes = 0, cur_b_bytes = 0;
         struct linear_stage_plan cur_a_plan = {0}, cur_b_plan = {0};
         if (stage_a) {
            cur_a_stride = shared_row_stride(info, k_stage, M, a_elem_bytes);
            cur_a_bytes = ALIGN_POT(M * cur_a_stride * a_elem_bytes, 16);
            if (!plan_linear_stage(b->shader, &orig_a_tl, M, k_stage,
                                   a_elem, &cur_a_plan) ||
                !plan_can_split_prefetch(&cur_a_plan))
               continue;
         }
         if (stage_b) {
            cur_b_stride = shared_row_stride(info, N, k_stage, b_elem_bytes);
            cur_b_bytes = ALIGN_POT(k_stage * cur_b_stride * b_elem_bytes, 16);
            if (!plan_linear_stage(b->shader, &orig_b_tl, k_stage, N,
                                   b_elem, &cur_b_plan) ||
                !plan_can_split_prefetch(&cur_b_plan))
               continue;
         }
         if (2 * (cur_a_bytes + cur_b_bytes) > db_budget)
            continue;
         unsigned pref_gprs =
            (stage_a ? plan_prefetch_gprs(&cur_a_plan) : 0) +
            (stage_b ? plan_prefetch_gprs(&cur_b_plan) : 0);
         if (pref_gprs > 12)
            continue;

         double_buf = true;
         chosen_k_stage = cand;
         a_row_stride = cur_a_stride;
         b_row_stride = cur_b_stride;
         a_bytes = cur_a_bytes;
         b_bytes = cur_b_bytes;
         db_a_plan = cur_a_plan;
         db_b_plan = cur_b_plan;
         break;
      }
   }

   unsigned total_stage_bytes = a_bytes + b_bytes;
   unsigned alloc_stage_bytes = double_buf ? (2 * total_stage_bytes) : total_stage_bytes;
   nir_instr *instr = &intr->instr;
   b->cursor = nir_before_instr(instr);

   nir_deref_instr *shmem_a = stage_a
      ? get_shared_scratch_offset_deref(b, info, a_elem, 0, alloc_stage_bytes)
      : NULL;
   nir_deref_instr *shmem_b = stage_b
      ? get_shared_scratch_offset_deref(b, info, b_elem, a_bytes, alloc_stage_bytes)
      : NULL;
   nir_deref_instr *shmem_a1 = (double_buf && stage_a)
      ? get_shared_scratch_offset_deref(b, info, a_elem, total_stage_bytes, alloc_stage_bytes)
      : NULL;
   nir_deref_instr *shmem_b1 = (double_buf && stage_b)
      ? get_shared_scratch_offset_deref(b, info, b_elem, total_stage_bytes + a_bytes, alloc_stage_bytes)
      : NULL;

   /* Prepare accumulator derefs (preserving separate acc_var for k_splits > 1). */
   unsigned num_c = m_splits * n_splits;
   nir_deref_instr **dst_derefs = ralloc_array(info->split_mats, nir_deref_instr *, num_c);
   nir_deref_instr **c_derefs = ralloc_array(info->split_mats, nir_deref_instr *, num_c);
   nir_deref_instr **acc_derefs = ralloc_array(info->split_mats, nir_deref_instr *, num_c);

   for (unsigned idx = 0; idx < num_c; idx++) {
      dst_derefs[idx] = recreate_derefs(b, &intr->src[0], result_split->split_vars[idx]);
      c_derefs[idx] = recreate_derefs(b, &intr->src[3], c_split->split_vars[idx]);
      if (k_splits > 1) {
         nir_variable *acc_var =
            nir_local_variable_create(impl, dst_derefs[idx]->type, "cmat_acc");
         acc_var->data.how_declared = nir_var_hidden;
         b->cursor = nir_before_instr(instr);
         acc_derefs[idx] = nir_build_deref_var(b, acc_var);
      } else {
         acc_derefs[idx] = dst_derefs[idx];
      }
   }

   b->cursor = nir_before_instr(instr);
   nir_def *raw_sgid = nir_load_subgroup_id(b);

   /* Subgroup coordinates for reading back from shared memory (C's grid). */
   unsigned c_sg_total = MAX2(1u, sg_rows * sg_cols);
   nir_def *c_sgid = (c_sg_total < num_sg)
      ? nir_bcsel(b, nir_ult_imm(b, raw_sgid, c_sg_total), raw_sgid, nir_imm_int(b, 0))
      : raw_sgid;
   nir_def *c_sg_row = (sg_rows > 1)
      ? ((sg_cols > 1) ? nir_udiv_imm(b, c_sgid, sg_cols) : c_sgid)
      : nir_imm_int(b, 0);
   nir_def *c_sg_col = (sg_cols > 1)
      ? nir_umod_imm(b, c_sgid, sg_cols)
      : nir_imm_int(b, 0);

   /* Temporary 8x8 tile vars for tile-by-tile staging and shmem readback. */
   nir_variable *a_stage_var = NULL, *b_stage_var = NULL;
   nir_deref_instr *a_stage_deref = NULL, *b_stage_deref = NULL;
   nir_deref_instr **a_k_derefs = NULL;
   nir_deref_instr **a_direct_derefs = NULL;
   nir_deref_instr *b_kn_deref = NULL;

   if (stage_a) {
      struct glsl_cmat_description acc_a_desc = a_split->desc;
      acc_a_desc.use = GLSL_CMAT_USE_ACCUMULATOR;
      a_stage_var = nir_local_variable_create(impl, glsl_cmat_type(&acc_a_desc),
                                              "cmat_stage_a_tmp");
      a_stage_var->data.how_declared = nir_var_hidden;
      a_stage_deref = nir_build_deref_var(b, a_stage_var);

      a_k_derefs = ralloc_array(info->split_mats, nir_deref_instr *, m_splits);
      for (unsigned m = 0; m < m_splits; m++) {
         nir_variable *v = nir_local_variable_create(impl, a_split->split_vars[0]->type,
                                                     "cmat_stage_a_k");
         v->data.how_declared = nir_var_hidden;
         a_k_derefs[m] = nir_build_deref_var(b, v);
      }
   } else if (direct_a) {
      unsigned num_a_direct = m_splits * chosen_k_stage;
      a_direct_derefs = ralloc_array(info->split_mats, nir_deref_instr *, num_a_direct);
      for (unsigned idx = 0; idx < num_a_direct; idx++) {
         nir_variable *v = nir_local_variable_create(impl, a_split->split_vars[0]->type,
                                                     "cmat_direct_a");
         v->data.how_declared = nir_var_hidden;
         a_direct_derefs[idx] = nir_build_deref_var(b, v);
      }
   }

   if (stage_b) {
      struct glsl_cmat_description acc_b_desc = b_split->desc;
      acc_b_desc.use = GLSL_CMAT_USE_ACCUMULATOR;
      b_stage_var = nir_local_variable_create(impl, glsl_cmat_type(&acc_b_desc),
                                              "cmat_stage_b_tmp");
      b_stage_var->data.how_declared = nir_var_hidden;
      b_stage_deref = nir_build_deref_var(b, b_stage_var);

      nir_variable *v = nir_local_variable_create(impl, b_split->split_vars[0]->type,
                                                  "cmat_stage_b_kn");
      v->data.how_declared = nir_var_hidden;
      b_kn_deref = nir_build_deref_var(b, v);
   }

   /* Cooperative grid subgroup coordinates for A and B stores. */
   unsigned a_coop_total = a_sg_r * a_sg_c;
   unsigned b_coop_total = b_sg_r * b_sg_c;
   nir_def *a_sg_row = NULL, *a_sg_col = NULL;
   nir_def *b_sg_row = NULL, *b_sg_col = NULL;

   if (stage_a) {
      nir_def *asg = (a_coop_total < num_sg)
         ? nir_bcsel(b, nir_ult_imm(b, raw_sgid, a_coop_total), raw_sgid, nir_imm_int(b, 0))
         : raw_sgid;
      a_sg_row = (a_sg_r > 1)
         ? ((a_sg_c > 1) ? nir_udiv_imm(b, asg, a_sg_c) : asg)
         : nir_imm_int(b, 0);
      a_sg_col = (a_sg_c > 1) ? nir_umod_imm(b, asg, a_sg_c) : nir_imm_int(b, 0);
   }
   if (stage_b) {
      nir_def *bsg = (b_coop_total < num_sg)
         ? nir_bcsel(b, nir_ult_imm(b, raw_sgid, b_coop_total), raw_sgid, nir_imm_int(b, 0))
         : raw_sgid;
      b_sg_row = (b_sg_r > 1)
         ? ((b_sg_c > 1) ? nir_udiv_imm(b, bsg, b_sg_c) : bsg)
         : nir_imm_int(b, 0);
      b_sg_col = (b_sg_c > 1) ? nir_umod_imm(b, bsg, b_sg_c) : nir_imm_int(b, 0);
   }

   nir_deref_instr **a_cur = ralloc_array(info->split_mats, nir_deref_instr *, m_splits);

   if (double_buf) {
      b->cursor = nir_before_instr(instr);

      bool in_place = true;
      for (unsigned idx = 0; idx < num_c; idx++) {
         if (c_derefs[idx]->deref_type != nir_deref_type_var ||
             dst_derefs[idx]->deref_type != nir_deref_type_var ||
             c_derefs[idx]->var != dst_derefs[idx]->var) {
            in_place = false;
            break;
         }
      }
      if (in_place) {
         for (unsigned idx = 0; idx < num_c; idx++)
            acc_derefs[idx] = dst_derefs[idx];
      } else {
         for (unsigned idx = 0; idx < num_c; idx++)
            nir_cmat_copy(b, &acc_derefs[idx]->def, &c_derefs[idx]->def);
      }

      unsigned k_chunks = k_splits / chosen_k_stage;
      unsigned k_chunk_elems = chosen_k_stage * k_gran;

      /* Prologue: load & store chunk 0 into buf[0] (and decode A[0] if direct_a). */
      if (stage_a) {
         struct linear_stage_regs a0_regs = {0};
         emit_stage_chunk_linear_load_regs(b, a_op.load_call, &db_a_plan,
                                           true, 0, NULL, a_elem, &a0_regs);
         emit_stage_chunk_linear_store_regs(b, &db_a_plan, &a0_regs,
                                            shmem_a, NULL, a_row_stride);
      } else if (direct_a) {
         for (unsigned m = 0; m < m_splits; m++) {
            nir_def *m_row_base =
               nir_imul_imm(b, nir_iadd_imm(b, c_sg_row, m * sg_rows), m_gran);
            emit_direct_a_shuffle_8x8(b, a_op.load_call, m_row_base, 0, NULL,
                                      chosen_k_stage, a_elem,
                                      &a_direct_derefs[m * chosen_k_stage]);
         }
      }
      if (stage_b) {
         struct linear_stage_regs b0_regs = {0};
         emit_stage_chunk_linear_load_regs(b, b_op.load_call, &db_b_plan,
                                           false, 0, NULL, b_elem, &b0_regs);
         emit_stage_chunk_linear_store_regs(b, &db_b_plan, &b0_regs,
                                            shmem_b, NULL, b_row_stride);
      }
      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);

      if (k_chunks == 2) {
         /* Unrolled 2-chunk pipeline: prefetch chunk 1 into registers FIRST
          * (zero SHARED_STORE yet so scheduler overlaps DEVICE_LOADs with
          * chunk 0 MMAs), run chunk 0 MMAs from buf[0], then store chunk 1
          * regs into buf[1] followed by a single barrier. */
         struct linear_stage_regs a1_regs = {0}, b1_regs = {0};
         if (stage_a) {
            emit_stage_chunk_linear_load_regs(b, a_op.load_call, &db_a_plan,
                                              true, k_chunk_elems, NULL,
                                              a_elem, &a1_regs);
         }
         if (stage_b) {
            emit_stage_chunk_linear_load_regs(b, b_op.load_call, &db_b_plan,
                                              false, k_chunk_elems, NULL,
                                              b_elem, &b1_regs);
         }

         for (unsigned k_local = 0; k_local < chosen_k_stage; k_local++) {
            for (unsigned m = 0; m < m_splits; m++) {
               if (direct_a) {
                  a_cur[m] = a_direct_derefs[m * chosen_k_stage + k_local];
               } else {
                  nir_def *sh_r = nir_imul_imm(b, nir_iadd_imm(b, c_sg_row, m * sg_rows), m_gran);
                  nir_def *sh_off = nir_iadd_imm(b, nir_imul_imm(b, sh_r, a_row_stride),
                                                 k_local * k_gran);
                  nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shmem_a, sh_off);
                  nir_cmat_load(b, &a_k_derefs[m]->def, &ptr->def,
                                nir_imm_int(b, a_row_stride),
                                .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                  a_cur[m] = a_k_derefs[m];
               }
            }
            for (unsigned n = 0; n < n_splits; n++) {
               nir_def *sh_c = nir_imul_imm(b, nir_iadd_imm(b, c_sg_col, n * sg_cols), n_gran);
               nir_def *sh_off = nir_iadd_imm(b, sh_c, k_local * k_gran * b_row_stride);
               nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shmem_b, sh_off);
               nir_cmat_load(b, &b_kn_deref->def, &ptr->def,
                             nir_imm_int(b, b_row_stride),
                             .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
               for (unsigned m = 0; m < m_splits; m++) {
                  unsigned idx = m * n_splits + n;
                  nir_cmat_muladd(b, &acc_derefs[idx]->def, &a_cur[m]->def, &b_kn_deref->def,
                                  &acc_derefs[idx]->def,
                                  .saturate = nir_intrinsic_saturate(intr),
                                  .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr));
               }
            }
         }

         if (stage_a) {
            emit_stage_chunk_linear_store_regs(b, &db_a_plan, &a1_regs,
                                               shmem_a1, NULL, a_row_stride);
         } else if (direct_a) {
            for (unsigned m = 0; m < m_splits; m++) {
               nir_def *m_row_base =
                  nir_imul_imm(b, nir_iadd_imm(b, c_sg_row, m * sg_rows), m_gran);
               emit_direct_a_shuffle_8x8(b, a_op.load_call, m_row_base,
                                         k_chunk_elems, NULL,
                                         chosen_k_stage, a_elem,
                                         &a_direct_derefs[m * chosen_k_stage]);
            }
         }
         if (stage_b) {
            emit_stage_chunk_linear_store_regs(b, &db_b_plan, &b1_regs,
                                               shmem_b1, NULL, b_row_stride);
         }
         nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);
      } else {
         /* Rolled ping-pong loop for k_chunks > 2: chunk c reads buf[ping],
          * prefetches chunk c+1 into regs overlapped with MMAs, then stores
          * chunk c+1 into buf[1 - ping] with 1 barrier per chunk. */
         nir_variable *c_var =
            nir_local_variable_create(impl, glsl_uint_type(), "cmat_db_k0");
         c_var->data.how_declared = nir_var_hidden;
         nir_store_var(b, c_var, nir_imm_int(b, 0), 1);

         nir_loop *k_loop = nir_push_loop(b);
         k_loop->control = nir_loop_control_dont_unroll;

         nir_def *c_val = nir_load_var(b, c_var);
         nir_if *exit_if = nir_push_if(b, nir_uge_imm(b, c_val, k_chunks - 1));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, exit_if);

         nir_def *ping = nir_ine_imm(b, nir_iand_imm(b, c_val, 1), 0);
         nir_def *next_c = nir_iadd_imm(b, c_val, 1);
         nir_def *next_k_elem = util_is_power_of_two_nonzero(k_chunk_elems)
            ? nir_ishl_imm(b, next_c, util_logbase2(k_chunk_elems))
            : nir_imul_imm(b, next_c, k_chunk_elems);

         nir_def *read_a_off = stage_a
            ? nir_bcsel(b, ping, nir_imm_int(b, total_stage_bytes / a_elem_bytes),
                        nir_imm_int(b, 0))
            : NULL;
         nir_def *write_a_off = stage_a
            ? nir_bcsel(b, ping, nir_imm_int(b, 0),
                        nir_imm_int(b, total_stage_bytes / a_elem_bytes))
            : NULL;
         nir_def *read_b_off = stage_b
            ? nir_bcsel(b, ping, nir_imm_int(b, total_stage_bytes / b_elem_bytes),
                        nir_imm_int(b, 0))
            : NULL;
         nir_def *write_b_off = stage_b
            ? nir_bcsel(b, ping, nir_imm_int(b, 0),
                        nir_imm_int(b, total_stage_bytes / b_elem_bytes))
            : NULL;

         struct linear_stage_regs a_next_regs = {0}, b_next_regs = {0};
         if (stage_a) {
            emit_stage_chunk_linear_load_regs(b, a_op.load_call, &db_a_plan,
                                              true, 0, next_k_elem,
                                              a_elem, &a_next_regs);
         }
         if (stage_b) {
            emit_stage_chunk_linear_load_regs(b, b_op.load_call, &db_b_plan,
                                              false, 0, next_k_elem,
                                              b_elem, &b_next_regs);
         }

         for (unsigned k_local = 0; k_local < chosen_k_stage; k_local++) {
            for (unsigned m = 0; m < m_splits; m++) {
               if (direct_a) {
                  a_cur[m] = a_direct_derefs[m * chosen_k_stage + k_local];
               } else {
                  nir_def *sh_r = nir_imul_imm(b, nir_iadd_imm(b, c_sg_row, m * sg_rows), m_gran);
                  nir_def *sh_off = nir_iadd(b, read_a_off,
                     nir_iadd_imm(b, nir_imul_imm(b, sh_r, a_row_stride),
                                  k_local * k_gran));
                  nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shmem_a, sh_off);
                  nir_cmat_load(b, &a_k_derefs[m]->def, &ptr->def,
                                nir_imm_int(b, a_row_stride),
                                .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                  a_cur[m] = a_k_derefs[m];
               }
            }
            for (unsigned n = 0; n < n_splits; n++) {
               nir_def *sh_c = nir_imul_imm(b, nir_iadd_imm(b, c_sg_col, n * sg_cols), n_gran);
               nir_def *sh_off = nir_iadd(b, read_b_off,
                  nir_iadd_imm(b, sh_c, k_local * k_gran * b_row_stride));
               nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shmem_b, sh_off);
               nir_cmat_load(b, &b_kn_deref->def, &ptr->def,
                             nir_imm_int(b, b_row_stride),
                             .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
               for (unsigned m = 0; m < m_splits; m++) {
                  unsigned idx = m * n_splits + n;
                  nir_cmat_muladd(b, &acc_derefs[idx]->def, &a_cur[m]->def, &b_kn_deref->def,
                                  &acc_derefs[idx]->def,
                                  .saturate = nir_intrinsic_saturate(intr),
                                  .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr));
               }
            }
         }

         if (stage_a) {
            emit_stage_chunk_linear_store_regs(b, &db_a_plan, &a_next_regs,
                                               shmem_a, write_a_off, a_row_stride);
         } else if (direct_a) {
            for (unsigned m = 0; m < m_splits; m++) {
               nir_def *m_row_base =
                  nir_imul_imm(b, nir_iadd_imm(b, c_sg_row, m * sg_rows), m_gran);
               emit_direct_a_shuffle_8x8(b, a_op.load_call, m_row_base,
                                         0, next_k_elem,
                                         chosen_k_stage, a_elem,
                                         &a_direct_derefs[m * chosen_k_stage]);
            }
         }
         if (stage_b) {
            emit_stage_chunk_linear_store_regs(b, &db_b_plan, &b_next_regs,
                                               shmem_b, write_b_off, b_row_stride);
         }
         nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);

         nir_store_var(b, c_var, next_c, 1);
         nir_pop_loop(b, k_loop);
      }

      /* Epilogue: run final chunk (k_chunks - 1) MMAs from its static buffer. */
      b->cursor = nir_before_instr(instr);
      bool last_buf1 = ((k_chunks - 1) & 1) != 0;
      nir_deref_instr *last_shmem_a = last_buf1 ? shmem_a1 : shmem_a;
      nir_deref_instr *last_shmem_b = last_buf1 ? shmem_b1 : shmem_b;
      for (unsigned k_local = 0; k_local < chosen_k_stage; k_local++) {
         for (unsigned m = 0; m < m_splits; m++) {
            if (direct_a) {
               a_cur[m] = a_direct_derefs[m * chosen_k_stage + k_local];
            } else {
               nir_def *sh_r = nir_imul_imm(b, nir_iadd_imm(b, c_sg_row, m * sg_rows), m_gran);
               nir_def *sh_off = nir_iadd_imm(b, nir_imul_imm(b, sh_r, a_row_stride),
                                              k_local * k_gran);
               nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, last_shmem_a, sh_off);
               nir_cmat_load(b, &a_k_derefs[m]->def, &ptr->def,
                             nir_imm_int(b, a_row_stride),
                             .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
               a_cur[m] = a_k_derefs[m];
            }
         }
         for (unsigned n = 0; n < n_splits; n++) {
            nir_def *sh_c = nir_imul_imm(b, nir_iadd_imm(b, c_sg_col, n * sg_cols), n_gran);
            nir_def *sh_off = nir_iadd_imm(b, sh_c, k_local * k_gran * b_row_stride);
            nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, last_shmem_b, sh_off);
            nir_cmat_load(b, &b_kn_deref->def, &ptr->def,
                          nir_imm_int(b, b_row_stride),
                          .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
            for (unsigned m = 0; m < m_splits; m++) {
               unsigned idx = m * n_splits + n;
               nir_cmat_muladd(b, &acc_derefs[idx]->def, &a_cur[m]->def, &b_kn_deref->def,
                               &acc_derefs[idx]->def,
                               .saturate = nir_intrinsic_saturate(intr),
                               .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr));
            }
         }
      }

      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);

      if (!in_place) {
         for (unsigned idx = 0; idx < num_c; idx++)
            nir_cmat_copy(b, &dst_derefs[idx]->def, &acc_derefs[idx]->def);
      }
   }

   /* When both A and B are staged across multiple K chunks and C/Result share
    * the same element type, emit a rolled runtime nir_loop over k0 rather than
    * unrolling k_splits / chosen_k_stage copies. This keeps large unrolled
    * GEMM shaders (~400 KB) ~4x smaller to avoid L1i cache thrashing. */
   bool use_k_loop =
      !double_buf && (stage_a || direct_a) && stage_b && k_splits > chosen_k_stage &&
      c_split->desc.element_type == result_split->desc.element_type;

   if (use_k_loop) {
      b->cursor = nir_before_instr(instr);

      /* If c_derefs[idx] and dst_derefs[idx] alias the exact same variable
       * (e.g. sum = muladd(a, b, sum)), accumulate directly in place to avoid
       * redundant copies; otherwise copy C -> acc before the loop and
       * acc -> dst after the loop. */
      bool in_place = true;
      for (unsigned idx = 0; idx < num_c; idx++) {
         if (c_derefs[idx]->deref_type != nir_deref_type_var ||
             dst_derefs[idx]->deref_type != nir_deref_type_var ||
             c_derefs[idx]->var != dst_derefs[idx]->var) {
            in_place = false;
            break;
         }
      }
      if (in_place) {
         for (unsigned idx = 0; idx < num_c; idx++)
            acc_derefs[idx] = dst_derefs[idx];
      } else {
         for (unsigned idx = 0; idx < num_c; idx++)
            nir_cmat_copy(b, &acc_derefs[idx]->def, &c_derefs[idx]->def);
      }

      nir_variable *k0_var =
         nir_local_variable_create(impl, glsl_uint_type(), "cmat_stage_k0");
      k0_var->data.how_declared = nir_var_hidden;
      nir_store_var(b, k0_var, nir_imm_int(b, 0), 1);

      nir_loop *k_loop = nir_push_loop(b);
      k_loop->control = nir_loop_control_dont_unroll;

      nir_def *k0_val = nir_load_var(b, k0_var);
      unsigned k_chunks = k_splits / chosen_k_stage;
      unsigned k_chunk_elems = chosen_k_stage * k_gran;
      nir_if *exit_if = nir_push_if(b, nir_uge_imm(b, k0_val, k_chunks));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, exit_if);

      nir_def *k0_elem = util_is_power_of_two_nonzero(k_chunk_elems)
         ? nir_ishl_imm(b, k0_val, util_logbase2(k_chunk_elems))
         : nir_imul_imm(b, k0_val, k_chunk_elems);

      /* 1. Cooperatively stage A chunk into shmem, OR decode unshared A
       * directly into registers + SIMD_SHUFFLE (zero shmem). */
      if (direct_a) {
         for (unsigned m = 0; m < m_splits; m++) {
            nir_def *m_row_base =
               nir_imul_imm(b, nir_iadd_imm(b, c_sg_row, m * sg_rows), m_gran);
            emit_direct_a_shuffle_8x8(b, a_op.load_call, m_row_base, 0, k0_elem,
                                      chosen_k_stage, a_elem,
                                      &a_direct_derefs[m * chosen_k_stage]);
         }
      } else if (!emit_stage_chunk_linear(b, a_op.load_call, &orig_a_tl, shmem_a,
                                          a_row_stride, M, k_chunk_elems,
                                          true, 0, k0_elem, a_elem)) {
         nir_if *a_guard = NULL;
         if (a_coop_total < num_sg)
            a_guard = nir_push_if(b, nir_ult_imm(b, raw_sgid, a_coop_total));

         unsigned a_outer_r = m_tiles / a_sg_r;
         unsigned a_outer_c = chosen_k_stage / a_sg_c;
         for (unsigned or_a = 0; or_a < a_outer_r; or_a++) {
            for (unsigned oc_a = 0; oc_a < a_outer_c; oc_a++) {
               struct nir_cmat_tensor_load tl = {0};
               tl.tensor_view = orig_a_tl.tensor_view;
               tl.view_has_dims = orig_a_tl.view_has_dims;
               tl.layout_clamp_mode = orig_a_tl.layout_clamp_mode;
               for (unsigned p = 0; p < NIR_TENSOR_VIEW_MAX_PERMUTATIONS; p++)
                  tl.view_permutations[p] = orig_a_tl.view_permutations[p];
               tl.wg = true;
               tl.inner_rows = a_sg_r;
               tl.inner_cols = a_sg_c;
               tl.split_row_index = or_a * a_sg_r;
               tl.split_col_index = oc_a * a_sg_c;
               tl.dyn_offset_mode = 2; /* dynamic col element offset */

               nir_cmat_call_instr *sc =
                  nir_cmat_call_instr_create(b->shader, nir_cmat_call_op_tensor_load,
                                             a_op.load_call->callee);
               sc->params[0] = nir_src_for_ssa(&a_stage_deref->def);
               sc->params[1] = a_op.load_call->params[1];
               sc->params[2] = a_op.load_call->params[2];
               sc->params[3] = a_op.load_call->params[3];
               sc->params[4] = nir_src_for_ssa(k0_elem);
               nir_cmat_call_set_tensor_load_info(sc, tl);
               nir_cmat_call_dup_cmat_desc(sc, a_op.load_call);
               nir_builder_instr_insert(b, &sc->instr);

               nir_def *sh_r = nir_imul_imm(b, nir_iadd_imm(b, a_sg_row, or_a * a_sg_r), m_gran);
               nir_def *sh_c = nir_imul_imm(b, nir_iadd_imm(b, a_sg_col, oc_a * a_sg_c), k_gran);
               nir_def *sh_off = nir_iadd(b, nir_imul_imm(b, sh_r, a_row_stride), sh_c);
               nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shmem_a, sh_off);
               nir_cmat_store(b, &ptr->def, &a_stage_deref->def,
                              nir_imm_int(b, a_row_stride),
                              .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
            }
         }

         if (a_guard)
            nir_pop_if(b, a_guard);
      }

      /* 2. Cooperatively load & store B chunk [k0..k0+chosen_k_stage) x [0..N) */
      if (!emit_stage_chunk_linear(b, b_op.load_call, &orig_b_tl, shmem_b,
                                   b_row_stride, k_chunk_elems, N,
                                   false, 0, k0_elem, b_elem)) {
         nir_if *b_guard = NULL;
         if (b_coop_total < num_sg)
            b_guard = nir_push_if(b, nir_ult_imm(b, raw_sgid, b_coop_total));

         unsigned b_outer_r = chosen_k_stage / b_sg_r;
         unsigned b_outer_c = n_tiles / b_sg_c;
         for (unsigned oc_b = 0; oc_b < b_outer_c; oc_b++) {
            for (unsigned or_b = 0; or_b < b_outer_r; or_b++) {
               struct nir_cmat_tensor_load tl = {0};
               tl.tensor_view = orig_b_tl.tensor_view;
               tl.view_has_dims = orig_b_tl.view_has_dims;
               tl.layout_clamp_mode = orig_b_tl.layout_clamp_mode;
               for (unsigned p = 0; p < NIR_TENSOR_VIEW_MAX_PERMUTATIONS; p++)
                  tl.view_permutations[p] = orig_b_tl.view_permutations[p];
               tl.wg = true;
               tl.inner_rows = b_sg_r;
               tl.inner_cols = b_sg_c;
               tl.split_row_index = or_b * b_sg_r;
               tl.split_col_index = oc_b * b_sg_c;
               tl.dyn_offset_mode = 1; /* dynamic row element offset */

               nir_cmat_call_instr *sc =
                  nir_cmat_call_instr_create(b->shader, nir_cmat_call_op_tensor_load,
                                             b_op.load_call->callee);
               sc->params[0] = nir_src_for_ssa(&b_stage_deref->def);
               sc->params[1] = b_op.load_call->params[1];
               sc->params[2] = b_op.load_call->params[2];
               sc->params[3] = b_op.load_call->params[3];
               sc->params[4] = nir_src_for_ssa(k0_elem);
               nir_cmat_call_set_tensor_load_info(sc, tl);
               nir_cmat_call_dup_cmat_desc(sc, b_op.load_call);
               nir_builder_instr_insert(b, &sc->instr);

               nir_def *sh_r = nir_imul_imm(b, nir_iadd_imm(b, b_sg_row, or_b * b_sg_r), k_gran);
               nir_def *sh_c = nir_imul_imm(b, nir_iadd_imm(b, b_sg_col, oc_b * b_sg_c), n_gran);
               nir_def *sh_off = nir_iadd(b, nir_imul_imm(b, sh_r, b_row_stride), sh_c);
               nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shmem_b, sh_off);
               nir_cmat_store(b, &ptr->def, &b_stage_deref->def,
                              nir_imm_int(b, b_row_stride),
                              .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
            }
         }

         if (b_guard)
            nir_pop_if(b, b_guard);
      }

      /* 3. Workgroup barrier so staged A/B chunk is visible in shared memory. */
      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);

      /* 4. K-outer, (N, M)-inner MMA loop reusing loaded A/B tiles across M/N. */
      for (unsigned k_local = 0; k_local < chosen_k_stage; k_local++) {
         for (unsigned m = 0; m < m_splits; m++) {
            if (direct_a) {
               a_cur[m] = a_direct_derefs[m * chosen_k_stage + k_local];
            } else {
               nir_def *sh_r = nir_imul_imm(b, nir_iadd_imm(b, c_sg_row, m * sg_rows), m_gran);
               nir_def *sh_off = nir_iadd_imm(b, nir_imul_imm(b, sh_r, a_row_stride),
                                              k_local * k_gran);
               nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shmem_a, sh_off);
               nir_cmat_load(b, &a_k_derefs[m]->def, &ptr->def,
                             nir_imm_int(b, a_row_stride),
                             .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
               a_cur[m] = a_k_derefs[m];
            }
         }

         for (unsigned n = 0; n < n_splits; n++) {
            nir_def *sh_c = nir_imul_imm(b, nir_iadd_imm(b, c_sg_col, n * sg_cols), n_gran);
            nir_def *sh_off = nir_iadd_imm(b, sh_c,
                                           k_local * k_gran * b_row_stride);
            nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shmem_b, sh_off);
            nir_cmat_load(b, &b_kn_deref->def, &ptr->def,
                          nir_imm_int(b, b_row_stride),
                          .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

            for (unsigned m = 0; m < m_splits; m++) {
               unsigned idx = m * n_splits + n;
               nir_cmat_muladd(b, &acc_derefs[idx]->def, &a_cur[m]->def, &b_kn_deref->def,
                               &acc_derefs[idx]->def,
                               .saturate = nir_intrinsic_saturate(intr),
                               .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr));
            }
         }
      }

      /* 5. Barrier before next K-chunk or subsequent scratch reuse. */
      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);

      nir_store_var(b, k0_var, nir_iadd_imm(b, k0_val, 1), 1);
      nir_pop_loop(b, k_loop);

      if (!in_place) {
         b->cursor = nir_before_instr(instr);
         for (unsigned idx = 0; idx < num_c; idx++)
            nir_cmat_copy(b, &dst_derefs[idx]->def, &acc_derefs[idx]->def);
      }
   }

   for (unsigned k0 = 0; !double_buf && !use_k_loop && k0 < k_splits; k0 += chosen_k_stage) {
      b->cursor = nir_before_instr(instr);
      unsigned k_chunk_elems = chosen_k_stage * k_gran;

      /* 1. Cooperatively load & store A chunk [0..M) x [k0..k0+chosen_k_stage)
       * OR decode unshared A directly in registers + SIMD_SHUFFLE. */
      if (direct_a) {
         for (unsigned m = 0; m < m_splits; m++) {
            nir_def *m_row_base =
               nir_imul_imm(b, nir_iadd_imm(b, c_sg_row, m * sg_rows), m_gran);
            emit_direct_a_shuffle_8x8(b, a_op.load_call, m_row_base,
                                      k0 * k_gran, NULL,
                                      chosen_k_stage, a_elem,
                                      &a_direct_derefs[m * chosen_k_stage]);
         }
      } else if (stage_a &&
                 !emit_stage_chunk_linear(b, a_op.load_call, &orig_a_tl, shmem_a,
                                          a_row_stride, M, k_chunk_elems,
                                          true, k0 * k_gran, NULL, a_elem)) {
         nir_if *a_guard = NULL;
         if (a_coop_total < num_sg)
            a_guard = nir_push_if(b, nir_ult_imm(b, raw_sgid, a_coop_total));

         unsigned a_outer_r = m_tiles / a_sg_r;
         unsigned a_outer_c = chosen_k_stage / a_sg_c;
         for (unsigned or_a = 0; or_a < a_outer_r; or_a++) {
            for (unsigned oc_a = 0; oc_a < a_outer_c; oc_a++) {
               struct nir_cmat_tensor_load tl = {0};
               tl.tensor_view = orig_a_tl.tensor_view;
               tl.view_has_dims = orig_a_tl.view_has_dims;
               tl.layout_clamp_mode = orig_a_tl.layout_clamp_mode;
               for (unsigned p = 0; p < NIR_TENSOR_VIEW_MAX_PERMUTATIONS; p++)
                  tl.view_permutations[p] = orig_a_tl.view_permutations[p];
               tl.wg = true;
               tl.inner_rows = a_sg_r;
               tl.inner_cols = a_sg_c;
               tl.split_row_index = or_a * a_sg_r;
               tl.split_col_index = k0 + oc_a * a_sg_c;

               nir_cmat_call_instr *sc =
                  nir_cmat_call_instr_create(b->shader, nir_cmat_call_op_tensor_load,
                                             a_op.load_call->callee);
               sc->params[0] = nir_src_for_ssa(&a_stage_deref->def);
               sc->params[1] = a_op.load_call->params[1];
               sc->params[2] = a_op.load_call->params[2];
               sc->params[3] = a_op.load_call->params[3];
               sc->params[4] = nir_src_for_ssa(&a_stage_deref->def);
               nir_cmat_call_set_tensor_load_info(sc, tl);
               nir_cmat_call_dup_cmat_desc(sc, a_op.load_call);
               nir_builder_instr_insert(b, &sc->instr);

               nir_def *sh_r = nir_imul_imm(b, nir_iadd_imm(b, a_sg_row, or_a * a_sg_r), m_gran);
               nir_def *sh_c = nir_imul_imm(b, nir_iadd_imm(b, a_sg_col, oc_a * a_sg_c), k_gran);
               nir_def *sh_off = nir_iadd(b, nir_imul_imm(b, sh_r, a_row_stride), sh_c);
               nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shmem_a, sh_off);
               nir_cmat_store(b, &ptr->def, &a_stage_deref->def,
                              nir_imm_int(b, a_row_stride),
                              .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
            }
         }

         if (a_guard) {
            nir_pop_if(b, a_guard);
            b->cursor = nir_before_instr(instr);
         }
      }

      /* 2. Cooperatively load & store B chunk [k0..k0+chosen_k_stage) x [0..N) */
      if (stage_b &&
          !emit_stage_chunk_linear(b, b_op.load_call, &orig_b_tl, shmem_b,
                                   b_row_stride, k_chunk_elems, N,
                                   false, k0 * k_gran, NULL, b_elem)) {
         nir_if *b_guard = NULL;
         if (b_coop_total < num_sg)
            b_guard = nir_push_if(b, nir_ult_imm(b, raw_sgid, b_coop_total));

         unsigned b_outer_r = chosen_k_stage / b_sg_r;
         unsigned b_outer_c = n_tiles / b_sg_c;
         for (unsigned oc_b = 0; oc_b < b_outer_c; oc_b++) {
            for (unsigned or_b = 0; or_b < b_outer_r; or_b++) {
               struct nir_cmat_tensor_load tl = {0};
               tl.tensor_view = orig_b_tl.tensor_view;
               tl.view_has_dims = orig_b_tl.view_has_dims;
               tl.layout_clamp_mode = orig_b_tl.layout_clamp_mode;
               for (unsigned p = 0; p < NIR_TENSOR_VIEW_MAX_PERMUTATIONS; p++)
                  tl.view_permutations[p] = orig_b_tl.view_permutations[p];
               tl.wg = true;
               tl.inner_rows = b_sg_r;
               tl.inner_cols = b_sg_c;
               tl.split_row_index = k0 + or_b * b_sg_r;
               tl.split_col_index = oc_b * b_sg_c;

               nir_cmat_call_instr *sc =
                  nir_cmat_call_instr_create(b->shader, nir_cmat_call_op_tensor_load,
                                             b_op.load_call->callee);
               sc->params[0] = nir_src_for_ssa(&b_stage_deref->def);
               sc->params[1] = b_op.load_call->params[1];
               sc->params[2] = b_op.load_call->params[2];
               sc->params[3] = b_op.load_call->params[3];
               sc->params[4] = nir_src_for_ssa(&b_stage_deref->def);
               nir_cmat_call_set_tensor_load_info(sc, tl);
               nir_cmat_call_dup_cmat_desc(sc, b_op.load_call);
               nir_builder_instr_insert(b, &sc->instr);

               nir_def *sh_r = nir_imul_imm(b, nir_iadd_imm(b, b_sg_row, or_b * b_sg_r), k_gran);
               nir_def *sh_c = nir_imul_imm(b, nir_iadd_imm(b, b_sg_col, oc_b * b_sg_c), n_gran);
               nir_def *sh_off = nir_iadd(b, nir_imul_imm(b, sh_r, b_row_stride), sh_c);
               nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shmem_b, sh_off);
               nir_cmat_store(b, &ptr->def, &b_stage_deref->def,
                              nir_imm_int(b, b_row_stride),
                              .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
            }
         }

         if (b_guard) {
            nir_pop_if(b, b_guard);
            b->cursor = nir_before_instr(instr);
         }
      }

      /* 3. Workgroup barrier so staged A/B chunk is visible in shared memory. */
      if (stage_a || stage_b) {
         nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);
      }

      /* 4. K-outer, (N, M)-inner MMA loop reusing loaded A/B tiles across M/N. */
      for (unsigned k_local = 0; k_local < chosen_k_stage; k_local++) {
         unsigned k = k0 + k_local;

         for (unsigned m = 0; m < m_splits; m++) {
            if (stage_a) {
               b->cursor = nir_before_instr(instr);
               nir_def *sh_r = nir_imul_imm(b, nir_iadd_imm(b, c_sg_row, m * sg_rows), m_gran);
               nir_def *sh_off = nir_iadd_imm(b, nir_imul_imm(b, sh_r, a_row_stride),
                                              k_local * k_gran);
               nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shmem_a, sh_off);
               nir_cmat_load(b, &a_k_derefs[m]->def, &ptr->def,
                             nir_imm_int(b, a_row_stride),
                             .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
               a_cur[m] = a_k_derefs[m];
            } else if (direct_a) {
               a_cur[m] = a_direct_derefs[m * chosen_k_stage + k_local];
            } else {
               a_cur[m] = recreate_derefs(b, &intr->src[1],
                                          a_split->split_vars[m * k_splits + k]);
            }
         }

         for (unsigned n = 0; n < n_splits; n++) {
            nir_deref_instr *b_cur;
            if (stage_b) {
               b->cursor = nir_before_instr(instr);
               nir_def *sh_c = nir_imul_imm(b, nir_iadd_imm(b, c_sg_col, n * sg_cols), n_gran);
               nir_def *sh_off = nir_iadd_imm(b, sh_c,
                                              k_local * k_gran * b_row_stride);
               nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, shmem_b, sh_off);
               nir_cmat_load(b, &b_kn_deref->def, &ptr->def,
                             nir_imm_int(b, b_row_stride),
                             .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
               b_cur = b_kn_deref;
            } else {
               unsigned b_outer_row = k / b_split->box.inner_rows;
               unsigned b_inner_row = k % b_split->box.inner_rows;
               unsigned b_idx = (b_outer_row * b_split->box.outer_cols + n) *
                  b_split->box.inner_rows + b_inner_row;
               b_cur = recreate_derefs(b, &intr->src[2], b_split->split_vars[b_idx]);
            }

            for (unsigned m = 0; m < m_splits; m++) {
               unsigned idx = m * n_splits + n;
               nir_deref_instr *k_c = (k == 0) ? c_derefs[idx] : acc_derefs[idx];
               nir_deref_instr *k_dst = (k == k_splits - 1) ? dst_derefs[idx] : acc_derefs[idx];
               b->cursor = nir_before_instr(instr);
               nir_cmat_muladd(b, &k_dst->def, &a_cur[m]->def, &b_cur->def, &k_c->def,
                               .saturate = nir_intrinsic_saturate(intr),
                               .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr));
            }
         }
      }

      /* 5. Barrier before next K-chunk or subsequent scratch reuse. */
      if (stage_a || stage_b) {
         b->cursor = nir_before_instr(instr);
         nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);
      }
   }

   /* Mark original unstaged tensor_load (and copy) instructions as consumed so
    * split_matrix_impl removes them safely without invalidating reverse iteration. */
   if (stage_a || direct_a) {
      _mesa_set_add(info->consumed_instrs, &a_op.load_call->instr);
      for (unsigned c = 0; c < a_op.num_copies; c++)
         _mesa_set_add(info->consumed_instrs, &a_op.copy_intrs[c]->instr);
   }
   if (stage_b) {
      _mesa_set_add(info->consumed_instrs, &b_op.load_call->instr);
      for (unsigned c = 0; c < b_op.num_copies; c++)
         _mesa_set_add(info->consumed_instrs, &b_op.copy_intrs[c]->instr);
   }

   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_muladd(nir_builder *b,
                  nir_function_impl *impl,
                  nir_intrinsic_instr *intr,
                  struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   struct split_mat *result_split = find_split(info->split_mats, intr, 0);
   struct split_mat *a_split = find_split(info->split_mats, intr, 1);
   struct split_mat *b_split = find_split(info->split_mats, intr, 2);
   struct split_mat *c_split = find_split(info->split_mats, intr, 3);

   if (try_split_cmat_muladd_staged(b, impl, intr, result_split, a_split,
                                    b_split, c_split, info))
      return true;

   unsigned m_splits = 1;
   unsigned n_splits = 1;
   unsigned k_splits = 1;

   if (!result_split && !a_split && !b_split && !c_split)
      return false;

   if (result_split) {
      assert(c_split);
      m_splits = result_split->box.outer_rows;
      n_splits = result_split->box.outer_cols;

      assert(c_split->box.outer_rows == m_splits);
      assert(c_split->box.outer_cols == n_splits);
      if (a_split)
         assert(a_split->box.outer_rows == m_splits);

      if (b_split)
         assert(b_split->box.outer_cols == n_splits);
   }

   if (a_split) {
      unsigned a_k_splits = a_split->box.outer_cols * a_split->box.inner_cols;
      if (a_k_splits > 1) {
         assert(b_split);
         assert(b_split->box.outer_rows * b_split->box.inner_rows == a_k_splits);
         k_splits = a_k_splits;
      }
   }

   for (unsigned m = 0; m < m_splits; m++) {
      for (unsigned n = 0; n < n_splits; n++) {
         unsigned idx = m * n_splits + n;
         nir_deref_instr *dst_deref = result_split ? recreate_derefs(b, &intr->src[0], result_split->split_vars[idx]) : nir_src_as_deref(intr->src[0]);
         nir_deref_instr *c_deref = c_split ? recreate_derefs(b, &intr->src[3], c_split->split_vars[idx]) : nir_src_as_deref(intr->src[3]);
         nir_deref_instr *acc_deref = NULL;
         if (k_splits > 1) {
            nir_variable *acc_var =
               nir_local_variable_create(impl, dst_deref->type, "cmat_acc");
            acc_var->data.how_declared = nir_var_hidden;
            b->cursor = nir_before_instr(instr);
            acc_deref = nir_build_deref_var(b, acc_var);
         }

         for (unsigned k = 0; k < k_splits; k++) {
            unsigned a_idx = m * k_splits + k;
            unsigned b_idx;
            if (b_split && b_split->box.wg_split) {
               unsigned b_outer_row = k / b_split->box.inner_rows;
               unsigned b_inner_row = k % b_split->box.inner_rows;
               b_idx = (b_outer_row * b_split->box.outer_cols + n) *
                  b_split->box.inner_rows + b_inner_row;
            } else {
               b_idx = k * n_splits + n;
            }
            nir_deref_instr *a_deref = a_split ? recreate_derefs(b, &intr->src[1], a_split->split_vars[a_idx]) : nir_src_as_deref(intr->src[1]);
            nir_deref_instr *b_deref = b_split ? recreate_derefs(b, &intr->src[2], b_split->split_vars[b_idx]) : nir_src_as_deref(intr->src[2]);
            nir_deref_instr *k_c_deref = k == 0 ? c_deref : acc_deref;
            nir_deref_instr *k_dst_deref = k == k_splits - 1 ? dst_deref : acc_deref;
            b->cursor = nir_before_instr(instr);

            nir_cmat_muladd(b, &k_dst_deref->def, &a_deref->def, &b_deref->def, &k_c_deref->def,
                            .saturate = nir_intrinsic_saturate(intr),
                            .cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr));
         }
      }
   }

   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_get_coordinate(nir_builder *b,
                          nir_intrinsic_instr *intr,
                          struct split_info *info)
{
   struct glsl_cmat_description desc = nir_intrinsic_cmat_desc(intr);
   struct split_box box;

   if (!split_desc(&desc, info, &box))
      return false;

   nir_def *length = nir_cmat_length(b, .cmat_desc = desc);
   nir_def *rem_def = nir_umod(b, intr->src[0].ssa, length);
   nir_def *split_idx = nir_udiv(b, intr->src[0].ssa, length);

   nir_def *adds[2];
   nir_def *def = nir_cmat_get_coordinate(b, rem_def, .cmat_desc = desc);

   if (box.wg_split) {
      unsigned inner_count = (desc.use == GLSL_CMAT_USE_A) ? box.inner_cols :
                             (desc.use == GLSL_CMAT_USE_B) ? box.inner_rows : 1;
      nir_def *outer_idx = inner_count > 1 ? nir_udiv_imm(b, split_idx, inner_count) : split_idx;
      nir_def *inner_idx = inner_count > 1 ? nir_umod_imm(b, split_idx, inner_count) : nir_imm_int(b, 0);
      nir_def *outer_row = nir_udiv_imm(b, outer_idx, box.outer_cols);
      nir_def *outer_col = nir_umod_imm(b, outer_idx, box.outer_cols);

      nir_def *raw_sgid = nir_load_subgroup_id(b);
      nir_def *sgid = get_safe_sgid_box(b, raw_sgid, &box, NULL);
      nir_def *inner_sg_row = nir_imm_int(b, 0);
      nir_def *inner_sg_col = nir_imm_int(b, 0);

      if (desc.use != GLSL_CMAT_USE_B && box.inner_rows > 1)
         inner_sg_row = box.inner_cols > 1 ? nir_udiv_imm(b, sgid, box.inner_cols) : sgid;

      if (desc.use != GLSL_CMAT_USE_A && box.inner_cols > 1)
         inner_sg_col = nir_umod_imm(b, sgid, box.inner_cols);

      nir_def *row_tile = nir_imul_imm(b, outer_row, box.inner_rows);
      nir_def *col_tile = nir_imul_imm(b, outer_col, box.inner_cols);

      if (desc.use == GLSL_CMAT_USE_A) {
         row_tile = nir_iadd(b, row_tile, inner_sg_row);
         col_tile = nir_iadd(b, col_tile, inner_idx);
      } else if (desc.use == GLSL_CMAT_USE_B) {
         row_tile = nir_iadd(b, row_tile, inner_idx);
         col_tile = nir_iadd(b, col_tile, inner_sg_col);
      } else {
         row_tile = nir_iadd(b, row_tile, inner_sg_row);
         col_tile = nir_iadd(b, col_tile, inner_sg_col);
      }

      adds[0] = nir_imul_imm(b, row_tile, desc.rows);
      adds[1] = nir_imul_imm(b, col_tile, desc.cols);
   } else {
      adds[0] = nir_imul_imm(b, nir_udiv_imm(b, split_idx, box.outer_cols), desc.rows);
      adds[1] = nir_imul_imm(b, nir_umod_imm(b, split_idx, box.outer_cols), desc.cols);
   }

   nir_def *add_vec = nir_vec(b, adds, 2);
   def = nir_iadd(b, def, add_vec);
   nir_def_replace(&intr->def, def);
   return true;
}

static void
call_reduce(nir_builder *b,
            nir_cmat_call_instr *call,
            nir_cmat_reduce reduce,
            nir_def *dst, nir_def *src0)
{
   nir_cmat_call_instr *ncall = nir_cmat_call_instr_create(b->shader, nir_cmat_call_op_reduce, call->callee);
   ncall->params[0] = nir_src_for_ssa(dst);
   ncall->params[1] = nir_src_for_ssa(src0);
   ncall->const_index[0] = reduce;
   nir_builder_instr_insert(b, &ncall->instr);
}

static void
call_reduce_finish(nir_builder *b,
                   nir_cmat_call_instr *call,
                   nir_cmat_reduce reduce,
                   nir_def *dst, nir_def *src0, nir_def *src1)
{
   nir_cmat_call_instr *ncall = nir_cmat_call_instr_create(b->shader, nir_cmat_call_op_reduce_finish, call->callee);
   ncall->params[0] = nir_src_for_ssa(dst);
   ncall->params[1] = nir_src_for_ssa(src0);
   ncall->params[2] = nir_src_for_ssa(src1);
   ncall->const_index[0] = reduce;
   nir_builder_instr_insert(b, &ncall->instr);
}

static void
call_reduce_2x2(nir_builder *b,
                nir_cmat_call_instr *call,
                nir_def *dst,
                nir_def *src0, nir_def *src1,
                nir_def *src2, nir_def *src3)
{
   nir_cmat_call_instr *ncall = nir_cmat_call_instr_create(b->shader, nir_cmat_call_op_reduce_2x2, call->callee);
   ncall->params[0] = nir_src_for_ssa(dst);
   ncall->params[1] = nir_src_for_ssa(src0);
   ncall->params[2] = nir_src_for_ssa(src1);
   ncall->params[3] = nir_src_for_ssa(src2);
   ncall->params[4] = nir_src_for_ssa(src3);
   nir_builder_instr_insert(b, &ncall->instr);
}

static void
split_cmat_reduce_row_col(nir_builder *b,
                          nir_cmat_call_instr *call,
                          struct split_mat *src_split,
                          struct split_mat *dst_split,
                          nir_deref_instr **temp_derefs)
{
   nir_instr *instr = &call->instr;
   nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
   int src_splits = src_split ? get_num_splits(src_split) : 1;
   int outer_rows = src_split ? src_split->box.outer_rows : 1;
   int outer_cols = src_split ? src_split->box.outer_cols : 1;
   int num_groups = 1;
   nir_deref_instr **group_derefs = temp_derefs;

   if (src_splits > 1) {
      if ((reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) ==
          (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) {
         num_groups = 1;
         for (int i = 1; i < src_splits; i++) {
            b->cursor = nir_before_instr(instr);
            call_reduce_finish(b, call, reduce, &temp_derefs[0]->def,
                               &temp_derefs[0]->def, &temp_derefs[i]->def);
         }
      } else if (reduce & NIR_CMAT_REDUCE_ROW) {
         num_groups = outer_rows;
         group_derefs = ralloc_array(NULL, nir_deref_instr *, outer_rows);
         for (int r = 0; r < outer_rows; r++) {
            int base = r * outer_cols;
            group_derefs[r] = temp_derefs[base];
            for (int c = 1; c < outer_cols; c++) {
               b->cursor = nir_before_instr(instr);
               call_reduce_finish(b, call, reduce, &group_derefs[r]->def,
                                  &group_derefs[r]->def,
                                  &temp_derefs[base + c]->def);
            }
         }
      } else if (reduce & NIR_CMAT_REDUCE_COLUMN) {
         num_groups = outer_cols;
         group_derefs = ralloc_array(NULL, nir_deref_instr *, outer_cols);
         for (int c = 0; c < outer_cols; c++) {
            group_derefs[c] = temp_derefs[c];
            for (int r = 1; r < outer_rows; r++) {
               b->cursor = nir_before_instr(instr);
               call_reduce_finish(b, call, reduce, &group_derefs[c]->def,
                                  &group_derefs[c]->def,
                                  &temp_derefs[c + r * outer_cols]->def);
            }
         }
      }
   }

   /* at this point group_derefs contains the reduced src matrices; store them */
   if (dst_split) {
      for (unsigned r = 0; r < dst_split->box.outer_rows; r++) {
         for (unsigned c = 0; c < dst_split->box.outer_cols; c++) {
            int didx = r * dst_split->box.outer_cols + c;
            int idx;
            if ((reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) ==
                (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN))
               idx = 0;
            else if (reduce & NIR_CMAT_REDUCE_ROW)
               idx = r % num_groups;
            else if (reduce & NIR_CMAT_REDUCE_COLUMN)
               idx = c % num_groups;
            else
               UNREACHABLE("Unknown NIR_CMAT_REDUCE_*");

            nir_deref_instr *deref = recreate_derefs(b, &call->params[0], dst_split->split_vars[didx]);
            b->cursor = nir_before_instr(instr);
            nir_cmat_copy(b, &deref->def, &group_derefs[idx]->def);
         }
      }
   } else {
      nir_cmat_copy(b, call->params[0].ssa, &group_derefs[0]->def);
   }

   if (group_derefs != temp_derefs)
      ralloc_free(group_derefs);
}

static void
split_cmat_reduce_row_col_wg(nir_builder *b,
                             nir_function_impl *impl,
                             nir_cmat_call_instr *call,
                             struct split_mat *src_split,
                             struct split_mat *dst_split,
                             const struct glsl_type *temp_type,
                             nir_deref_instr **temp_derefs,
                             struct split_info *info)
{
   nir_instr *instr = &call->instr;
   nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
   int src_splits = get_num_splits(src_split);
   int inner_rows = src_split->box.inner_rows;
   int inner_cols = src_split->box.inner_cols;
   int inner_total = inner_rows * inner_cols;
   int outer_rows = src_split->box.outer_rows;
   int outer_cols = src_split->box.outer_cols;
   unsigned elem_bytes = glsl_base_type_bit_size(src_split->desc.element_type) / 8;

   /* Phase 1: Combine outer splits locally within each subgroup */
   int num_groups;
   nir_deref_instr **group_derefs;

   if ((reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) ==
       (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) {
      num_groups = 1;
      for (int i = 1; i < src_splits; i++) {
         b->cursor = nir_before_instr(instr);
         call_reduce_finish(b, call, reduce, &temp_derefs[0]->def,
                            &temp_derefs[0]->def,
                            &temp_derefs[i]->def);
      }
      group_derefs = temp_derefs;
   } else if (reduce & NIR_CMAT_REDUCE_ROW) {
      num_groups = outer_rows;
      group_derefs = ralloc_array(NULL, nir_deref_instr *, outer_rows);
      for (int r = 0; r < outer_rows; r++) {
         int base = r * outer_cols;
         group_derefs[r] = temp_derefs[base];
         for (int c = 1; c < outer_cols; c++) {
            b->cursor = nir_before_instr(instr);
            call_reduce_finish(b, call, reduce, &group_derefs[r]->def,
                               &group_derefs[r]->def,
                               &temp_derefs[base + c]->def);
         }
      }
   } else {
      num_groups = outer_cols;
      group_derefs = ralloc_array(NULL, nir_deref_instr *, outer_cols);
      for (int c = 0; c < outer_cols; c++) {
         group_derefs[c] = temp_derefs[c];
         for (int r = 1; r < outer_rows; r++) {
            b->cursor = nir_before_instr(instr);
            call_reduce_finish(b, call, reduce, &group_derefs[c]->def,
                               &group_derefs[c]->def,
                               &temp_derefs[c + r * outer_cols]->def);
         }
      }
   }

   /* Phase 2: Exchange across inner subgroups via shared scratch */
   int combine_count;
   if ((reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) ==
       (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN))
      combine_count = inner_total;
   else if (reduce & NIR_CMAT_REDUCE_ROW)
      combine_count = inner_cols;
   else
      combine_count = inner_rows;

   if (combine_count > 1) {
      unsigned total_rows = num_groups * inner_total * src_split->desc.rows;
      unsigned row_stride =
         shared_row_stride(info, src_split->desc.cols, total_rows, elem_bytes);
      unsigned matrix_elems = src_split->desc.rows * row_stride;
      unsigned total_shared = num_groups * inner_total * matrix_elems;

      nir_deref_instr *shared_deref =
         get_shared_scratch_deref(b, info, src_split->desc.element_type, total_shared);

      nir_def *sg_valid;
      nir_def *sgid_safe = get_safe_sgid_box(b, nir_load_subgroup_id(b),
                                             &src_split->box, &sg_valid);
      nir_def *inner_sg_row = nir_udiv_imm(b, sgid_safe, inner_cols);
      nir_def *inner_sg_col = nir_umod_imm(b, sgid_safe, inner_cols);

      for (int g = 0; g < num_groups; g++) {
         nir_def *slot = nir_iadd_imm(b, sgid_safe, g * inner_total);
         nir_def *elem_off = nir_imul_imm(b, slot, matrix_elems);

         nir_deref_instr *ptr =
            nir_build_deref_ptr_as_array(b, shared_deref, elem_off);
         nir_if *store_if = nir_push_if(b, sg_valid);
         nir_cmat_store(b, &ptr->def, &group_derefs[g]->def,
                        nir_imm_int(b, row_stride),
                        .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         nir_pop_if(b, store_if);
      }

      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      nir_variable *load_tmp = nir_local_variable_create(impl, temp_type,
                                                         "reduce_load_tmp");
      load_tmp->data.how_declared = nir_var_hidden;

      for (int g = 0; g < num_groups; g++) {
         for (int j = 0; j < combine_count; j++) {
            nir_def *other_sg;
            if ((reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) ==
                (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) {
               other_sg = nir_imm_int(b, j);
            } else if (reduce & NIR_CMAT_REDUCE_ROW) {
               other_sg = nir_iadd(b,
                                   nir_imul_imm(b, inner_sg_row, inner_cols),
                                   nir_imm_int(b, j));
            } else {
               other_sg = nir_iadd(b,
                                   nir_imul_imm(b, nir_imm_int(b, j), inner_cols),
                                   inner_sg_col);
            }

            nir_def *slot = nir_iadd_imm(b, other_sg, g * inner_total);
            nir_def *elem_off = nir_imul_imm(b, slot, matrix_elems);

            nir_deref_instr *ptr =
               nir_build_deref_ptr_as_array(b, shared_deref, elem_off);
            nir_deref_instr *load_tmp_deref = nir_build_deref_var(b, load_tmp);
            nir_cmat_load(b, &load_tmp_deref->def, &ptr->def,
                          nir_imm_int(b, row_stride),
                          .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

            if (j == 0) {
               nir_cmat_copy(b, &group_derefs[g]->def,
                             &load_tmp_deref->def);
            } else {
               call_reduce_finish(b, call, reduce,
                                  &group_derefs[g]->def,
                                  &group_derefs[g]->def,
                                  &load_tmp_deref->def);
            }
         }
      }

      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }

   /* Phase 2.5: Replicate results to all dest inner subgroups.
    * For changedim, the dest may have more inner subgroups than the
    * source. Only source-valid subgroups have correct reduce results.
    * Use shared scratch to distribute results to all dest subgroups.
    */
   int dst_inner_rows = dst_split ? dst_split->box.inner_rows : 1;
   int dst_inner_cols = dst_split ? dst_split->box.inner_cols : 1;
   int dst_inner_total = dst_inner_rows * dst_inner_cols;

   if (dst_split && dst_split->box.wg_split &&
       (dst_inner_total != inner_total ||
        dst_inner_rows != inner_rows ||
        dst_inner_cols != inner_cols)) {
      int num_unique;
      if ((reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) ==
          (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN))
         num_unique = 1;
      else if (reduce & NIR_CMAT_REDUCE_ROW)
         num_unique = inner_rows;
      else
         num_unique = inner_cols;

      unsigned rep_rows = num_groups * num_unique * src_split->desc.rows;
      unsigned rep_stride =
         shared_row_stride(info, src_split->desc.cols, rep_rows, elem_bytes);
      unsigned rep_matrix_elems = src_split->desc.rows * rep_stride;
      unsigned rep_total = num_groups * num_unique * rep_matrix_elems;

      nir_deref_instr *rep_deref =
         get_shared_scratch_deref(b, info, src_split->desc.element_type, rep_total);

      nir_def *rep_sgid = nir_load_subgroup_id(b);
      nir_def *rep_src_valid;
      nir_def *rep_sgid_safe = get_safe_sgid_box(b, rep_sgid,
                                                 &src_split->box, &rep_src_valid);

      nir_def *store_key;
      if ((reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) ==
          (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN))
         store_key = nir_imm_int(b, 0);
      else if (reduce & NIR_CMAT_REDUCE_ROW)
         store_key = nir_udiv_imm(b, rep_sgid_safe, inner_cols);
      else
         store_key = nir_umod_imm(b, rep_sgid_safe, inner_cols);

      for (int g = 0; g < num_groups; g++) {
         nir_def *slot = nir_iadd_imm(b, store_key, g * num_unique);
         nir_def *elem_off = nir_imul_imm(b, slot, rep_matrix_elems);

         nir_deref_instr *ptr =
            nir_build_deref_ptr_as_array(b, rep_deref, elem_off);
         nir_if *sif = nir_push_if(b, rep_src_valid);
         nir_cmat_store(b, &ptr->def, &group_derefs[g]->def,
                        nir_imm_int(b, rep_stride),
                        .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         nir_pop_if(b, sif);
      }

      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      nir_def *dst_sgid_safe = get_safe_sgid_box(b, rep_sgid,
                                                 &dst_split->box, NULL);

      nir_def *load_key;
      if ((reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) ==
          (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN))
         load_key = nir_imm_int(b, 0);
      else if (reduce & NIR_CMAT_REDUCE_ROW)
         load_key = nir_udiv_imm(b, dst_sgid_safe, dst_inner_cols);
      else
         load_key = nir_umod_imm(b, dst_sgid_safe, dst_inner_cols);

      for (int g = 0; g < num_groups; g++) {
         nir_def *slot = nir_iadd_imm(b, load_key, g * num_unique);
         nir_def *elem_off = nir_imul_imm(b, slot, rep_matrix_elems);

         nir_deref_instr *ptr =
            nir_build_deref_ptr_as_array(b, rep_deref, elem_off);
         nir_cmat_load(b, &group_derefs[g]->def, &ptr->def,
                       nir_imm_int(b, rep_stride),
                       .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      }

      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }

   /* Phase 3: Store results to dst_split */
   if (dst_split) {
      for (unsigned r = 0; r < dst_split->box.outer_rows; r++) {
         for (unsigned c = 0; c < dst_split->box.outer_cols; c++) {
            int didx = r * dst_split->box.outer_cols + c;
            int gidx;
            if ((reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) ==
                (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN))
               gidx = 0;
            else if (reduce & NIR_CMAT_REDUCE_ROW)
               gidx = r % num_groups;
            else
               gidx = c % num_groups;

            nir_deref_instr *deref = recreate_derefs(b, &call->params[0], dst_split->split_vars[didx]);
            b->cursor = nir_before_instr(instr);
            nir_cmat_copy(b, &deref->def, &group_derefs[gidx]->def);
         }
      }
   } else {
      nir_cmat_copy(b, call->params[0].ssa, &group_derefs[0]->def);
   }

   if (group_derefs != temp_derefs)
      ralloc_free(group_derefs);
}

static void
split_cmat_reduce_2x2(nir_builder *b,
                      nir_cmat_call_instr *call,
                      struct split_mat *src_split,
                      struct split_mat *dst_split)
{
   nir_instr *instr = &call->instr;
   int rows = 1, cols = 1;
   if (dst_split) {
      rows = dst_split->box.outer_rows;
      cols = dst_split->box.outer_cols;
   }

   for (unsigned r = 0; r < rows; r++) {
      for (unsigned c = 0; c < cols; c++) {
         int d_idx = c + r * cols;
         int src_top_left_col = c * 2;
         int src_top_left_row = r * 2;
         int src_top_idx = src_top_left_col + src_top_left_row * src_split->box.outer_cols;
         int src_bottom_idx = src_top_left_col + (src_top_left_row + 1) * src_split->box.outer_cols;
         nir_deref_instr *src0_deref = recreate_derefs(b, &call->params[1], src_split->split_vars[src_top_idx]);
         nir_deref_instr *src1_deref = recreate_derefs(b, &call->params[1], src_split->split_vars[src_top_idx + 1]);
         nir_deref_instr *src2_deref = recreate_derefs(b, &call->params[1], src_split->split_vars[src_bottom_idx]);
         nir_deref_instr *src3_deref = recreate_derefs(b, &call->params[1], src_split->split_vars[src_bottom_idx + 1]);
         nir_deref_instr *dst_deref = dst_split ? recreate_derefs(b, &call->params[0], dst_split->split_vars[d_idx]) : nir_src_as_deref(call->params[0]);
         b->cursor = nir_before_instr(instr);
         call_reduce_2x2(b, call, &dst_deref->def, &src0_deref->def, &src1_deref->def, &src2_deref->def, &src3_deref->def);
      }
   }
}

static void
split_cmat_reduce_2x2_wg(nir_builder *b,
                         nir_function_impl *impl,
                         nir_cmat_call_instr *call,
                         struct split_mat *src_split,
                         struct split_mat *dst_split,
                         struct split_info *info)
{
   nir_instr *instr = &call->instr;
   int src_inner_rows = src_split->box.inner_rows;
   int src_inner_cols = src_split->box.inner_cols;
   int src_inner_total = src_inner_rows * src_inner_cols;
   int src_outer_cols = src_split->box.outer_cols;
   int src_splits = get_num_splits(src_split);
   unsigned elem_bytes = glsl_base_type_bit_size(src_split->desc.element_type) / 8;
   unsigned total_rows = src_splits * src_inner_total * src_split->desc.rows;
   unsigned row_stride =
      shared_row_stride(info, src_split->desc.cols, total_rows, elem_bytes);
   unsigned matrix_elems = src_split->desc.rows * row_stride;
   unsigned total_shared = src_splits * src_inner_total * matrix_elems;

   nir_deref_instr *shared_deref =
      get_shared_scratch_deref(b, info, src_split->desc.element_type, total_shared);

   nir_def *sg_valid;
   nir_def *sgid_safe = get_safe_sgid_box(b, nir_load_subgroup_id(b),
                                          &src_split->box, &sg_valid);

   /* Store all source splits to shared scratch */
   for (unsigned i = 0; i < src_splits; i++) {
      nir_def *slot = nir_iadd_imm(b, sgid_safe, i * src_inner_total);
      nir_def *elem_off = nir_imul_imm(b, slot, matrix_elems);

      nir_deref_instr *ptr =
         nir_build_deref_ptr_as_array(b, shared_deref, elem_off);
      nir_deref_instr *src_deref = recreate_derefs(b, &call->params[1], src_split->split_vars[i]);
      b->cursor = nir_before_instr(instr);
      nir_if *store_if = nir_push_if(b, sg_valid);
      nir_cmat_store(b, &ptr->def, &src_deref->def,
                     nir_imm_int(b, row_stride),
                     .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_pop_if(b, store_if);
   }

   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);

   int dst_inner_rows = dst_split ? dst_split->box.inner_rows : 1;
   int dst_inner_cols = dst_split ? dst_split->box.inner_cols : 1;
   int dst_outer_rows = dst_split ? dst_split->box.outer_rows : 1;
   int dst_outer_cols = dst_split ? dst_split->box.outer_cols : 1;

   nir_def *raw_dst_sgid = nir_load_subgroup_id(b);
   nir_def *dst_sgid = nir_bcsel(b, nir_ult_imm(b, raw_dst_sgid, dst_inner_rows * dst_inner_cols),
                                 raw_dst_sgid, nir_imm_int(b, 0));
   nir_def *my_sg_row = nir_udiv_imm(b, dst_sgid, dst_inner_cols);
   nir_def *my_sg_col = nir_umod_imm(b, dst_sgid, dst_inner_cols);

   const struct glsl_type *load_tmp_type = src_split->split_vars[0]->type;

   for (int r = 0; r < dst_outer_rows; r++) {
      for (int c = 0; c < dst_outer_cols; c++) {
         int d_idx = c + r * dst_outer_cols;

         /* Full grid position of this dst cell */
         nir_def *full_dr = nir_iadd_imm(b, my_sg_row,
                                         r * dst_inner_rows);
         nir_def *full_dc = nir_iadd_imm(b, my_sg_col,
                                         c * dst_inner_cols);

         /* Map to 4 source positions in the full grid */
         nir_def *sr = nir_imul_imm(b, full_dr, 2);
         nir_def *sc = nir_imul_imm(b, full_dc, 2);

         nir_def *sr_vals[2] = {sr, nir_iadd_imm(b, sr, 1)};
         nir_def *sc_vals[2] = {sc, nir_iadd_imm(b, sc, 1)};

         nir_deref_instr *src_tmp_derefs[4];
         for (int k = 0; k < 4; k++) {
            nir_def *src_r = sr_vals[k / 2];
            nir_def *src_c = sc_vals[k % 2];

            nir_def *s_outer_r =
               nir_udiv_imm(b, src_r, src_inner_rows);
            nir_def *s_sg_r =
               nir_umod_imm(b, src_r, src_inner_rows);
            nir_def *s_outer_c =
               nir_udiv_imm(b, src_c, src_inner_cols);
            nir_def *s_sg_c =
               nir_umod_imm(b, src_c, src_inner_cols);

            nir_def *s_outer_idx = nir_iadd(b,
                                            nir_imul_imm(b, s_outer_r, src_outer_cols),
                                            s_outer_c);
            nir_def *s_sgid = nir_iadd(b,
                                       nir_imul_imm(b, s_sg_r, src_inner_cols),
                                       s_sg_c);
            nir_def *slot = nir_iadd(b,
                                     nir_imul_imm(b, s_outer_idx, src_inner_total),
                                     s_sgid);
            nir_def *elem_off = nir_imul_imm(b, slot, matrix_elems);

            nir_deref_instr *ptr =
               nir_build_deref_ptr_as_array(b, shared_deref, elem_off);

            nir_variable *src_tmp = nir_local_variable_create(impl, load_tmp_type,
                                                              "reduce_2x2_tmp");
            src_tmp->data.how_declared = nir_var_hidden;
            src_tmp_derefs[k] = nir_build_deref_var(b, src_tmp);
            nir_cmat_load(b, &src_tmp_derefs[k]->def, &ptr->def,
                          nir_imm_int(b, row_stride),
                          .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         }

         nir_deref_instr *dst_deref = dst_split ?
            recreate_derefs(b, &call->params[0], dst_split->split_vars[d_idx]) :
            nir_src_as_deref(call->params[0]);
         b->cursor = nir_before_instr(instr);
         call_reduce_2x2(b, call, &dst_deref->def,
                         &src_tmp_derefs[0]->def, &src_tmp_derefs[1]->def,
                         &src_tmp_derefs[2]->def, &src_tmp_derefs[3]->def);
      }
   }

   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

static bool
split_cmat_call_reduce(nir_builder *b,
                       nir_function_impl *impl,
                       nir_cmat_call_instr *call,
                       struct split_info *info)
{
   nir_instr *instr = &call->instr;
   nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
   struct split_mat *dst_split = find_call_split(info->split_mats, call, 0);
   struct split_mat *src_split = find_call_split(info->split_mats, call, 1);

   if (reduce & (NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)) {
      assert(!(reduce & ~(NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN)));

      /* for each source split - reduce it by itself. */
      int src_splits = 1;
      if (src_split)
         src_splits = get_num_splits(src_split);
      nir_deref_instr **temp_derefs = ralloc_array(NULL, nir_deref_instr *, src_splits);

      const struct glsl_type *temp_type = nir_cmat_call_get_var(call, 1)->type;
      if (src_split)
         temp_type = src_split->split_vars[0]->type;
      for (unsigned i = 0; i < src_splits; i++) {
         nir_variable *temp_var = nir_local_variable_create(impl, temp_type,
                                                            "reduce_split_srcs");
         temp_var->data.how_declared = nir_var_hidden;
         temp_derefs[i] = nir_build_deref_var(b, temp_var);
      }

      /* reduce each individual src matrix */
      for (unsigned i = 0; i < src_splits; i++) {
         nir_deref_instr *src_deref = src_split ?
            recreate_derefs(b, &call->params[1], src_split->split_vars[i]) :
            nir_src_as_deref(call->params[1]);
         b->cursor = nir_before_instr(instr);
         call_reduce(b, call, reduce, &temp_derefs[i]->def, &src_deref->def);
      }

      if (src_split && src_split->box.wg_split) {
         split_cmat_reduce_row_col_wg(b, impl, call, src_split, dst_split, temp_type, temp_derefs, info);
      } else {
         split_cmat_reduce_row_col(b, call, src_split, dst_split, temp_derefs);
      }

      ralloc_free(temp_derefs);
   } else if (reduce & NIR_CMAT_REDUCE_2X2) {
      assert(reduce == NIR_CMAT_REDUCE_2X2);

      /* dst can have target dimensions, but src but be at least twice as large */
      assert (src_split);

      if (src_split->box.wg_split) {
         split_cmat_reduce_2x2_wg(b, impl, call, src_split, dst_split, info);
      } else {
         split_cmat_reduce_2x2(b, call, src_split, dst_split);
      }
   }

   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_load_store(nir_builder *b,
                      nir_intrinsic_instr *intr,
                      struct split_info *info)
{
   nir_instr *instr = &intr->instr;
   const bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
   enum glsl_matrix_layout layout = nir_intrinsic_matrix_layout(intr);
   nir_variable *var = nir_intrinsic_get_var(intr, !is_load);
   struct hash_entry *entry = _mesa_hash_table_search(info->split_mats, var);
   if (!entry)
      return false;

   struct split_mat *split = entry->data;
   unsigned splits = get_num_splits(split);
   nir_def *base_sgid = NULL;
   unsigned sg_rows = 1, sg_cols = 1;

   if (split->box.wg_split) {
      base_sgid = nir_load_subgroup_id(b);
      struct split_var_info *c_info = find_var_info(info->split_var_info, var);
      get_wg_split_sg_grid(split, c_info, &sg_rows, &sg_cols);
   }

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *new_deref = recreate_derefs(b, &intr->src[!is_load], split->split_vars[i]);
      nir_deref_instr *addr_deref = nir_src_as_deref(intr->src[is_load]);
      unsigned dst_bit_size = addr_deref->def.bit_size;
      nir_def *stride = intr->src[2].ssa;
      nir_def *ptr = intr->src[is_load].ssa;

      b->cursor = nir_before_instr(instr);
      if (i > 0 || split->box.wg_split) {
         unsigned deref_bytes_size = glsl_get_explicit_size(addr_deref->type, false);
         const struct glsl_type *scalar_type = glsl_get_scalar_type(glsl_get_cmat_element(new_deref->type));
         unsigned elem_size = glsl_get_explicit_size(scalar_type, false);
         struct glsl_cmat_description desc = *glsl_get_cmat_description(new_deref->type);
         nir_def *row_offset, *col_offset;

         if (split->box.wg_split) {
            get_wg_split_offsets(b, base_sgid, i, &split->box, &desc,
                                 sg_rows, sg_cols,
                                 &row_offset, &col_offset);
         } else {
            int outer_row, outer_col;

            get_c_splits(&split->box, i, &outer_row, &outer_col);

            row_offset = nir_imm_int(b, outer_row * desc.rows);
            col_offset = nir_imm_int(b, outer_col * desc.cols);
         }

         if (layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR)
            SWAP(row_offset, col_offset);

         nir_deref_instr *ptr_deref = addr_deref;
         if (!nir_src_is_const(nir_src_for_ssa(row_offset)) ||
             nir_src_as_uint(nir_src_for_ssa(row_offset)) != 0) {
            ptr_deref = nir_build_deref_cast(b, &ptr_deref->def, addr_deref->modes,
                                             addr_deref->type, deref_bytes_size);
            nir_def *row_index =
               nir_imul(b, nir_u2uN(b, stride, dst_bit_size),
                        nir_u2uN(b, row_offset, dst_bit_size));
            ptr_deref = nir_build_deref_ptr_as_array(b, ptr_deref, row_index);
         }
         if (!nir_src_is_const(nir_src_for_ssa(col_offset)) ||
             nir_src_as_uint(nir_src_for_ssa(col_offset)) != 0) {
            ptr_deref = nir_build_deref_cast(b, &ptr_deref->def, addr_deref->modes,
                                             scalar_type, elem_size);
            ptr_deref = nir_build_deref_ptr_as_array(
               b, ptr_deref, nir_u2uN(b, col_offset, dst_bit_size));
            ptr_deref = nir_build_deref_cast(b, &ptr_deref->def, addr_deref->modes,
                                             addr_deref->type, deref_bytes_size);
         }
         ptr = &ptr_deref->def;
      }
      if (is_load)
         nir_cmat_load(b, &new_deref->def, ptr, stride,
                       .matrix_layout = layout,
                       .access = nir_intrinsic_access(intr));
      else {
         nir_if *store_if_inner = NULL;
         if (split->box.wg_split) {
            nir_def *sg_valid = get_wg_store_valid(b, base_sgid, split->desc.use,
                                                   sg_rows, sg_cols);
            store_if_inner = nir_push_if(b, sg_valid);
         }
         nir_cmat_store(b, ptr, &new_deref->def, stride,
                        .matrix_layout = layout,
                        .access = nir_intrinsic_access(intr));
         if (split->box.wg_split)
            nir_pop_if(b, store_if_inner);
      }
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_call_per_element_op(nir_builder *b,
                               nir_cmat_call_instr *call,
                               struct split_info *info)
{
   nir_instr *instr = &call->instr;
   struct split_mat *dst_split = find_call_split(info->split_mats, call, 0);
   struct split_mat *src_split = find_call_split(info->split_mats, call, 3);
   if (!dst_split)
      return false;

   assert(src_split);
   int splits = get_num_splits(dst_split);
   if (splits < 1)
      return false;

   unsigned sg_rows = 1, sg_cols = 1;
   if (dst_split->box.wg_split) {
      nir_variable *src_var = nir_cmat_call_get_var(call, 3);
      struct split_var_info *c_info = find_var_info(info->split_var_info, src_var);
      get_wg_split_sg_grid(src_split, c_info, &sg_rows, &sg_cols);
   }

   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &call->params[0], dst_split->split_vars[i]);
      nir_deref_instr *src_deref = recreate_derefs(b, &call->params[3], src_split->split_vars[i]);
      struct glsl_cmat_description cmat_desc = *glsl_get_cmat_description(src_split->split_vars[0]->type);
      nir_cmat_call_instr *new_call = nir_cmat_call_instr_create(b->shader, nir_cmat_call_op_per_element_op, call->callee);
      new_call->params[0] = nir_src_for_ssa(&dst_deref->def);

      if (dst_split->box.wg_split) {
         nir_def *sgid = nir_load_subgroup_id(b);
         nir_def *row_offset, *col_offset;
         get_wg_split_offsets(b, sgid, i, &src_split->box, &cmat_desc,
                              sg_rows, sg_cols,
                              &row_offset, &col_offset);

         new_call->params[1] = nir_src_for_ssa(row_offset);
         new_call->params[2] = nir_src_for_ssa(col_offset);
      } else {
         int r, c;
         get_c_splits(&dst_split->box, i, &r, &c);
         new_call->params[1] = nir_src_for_ssa(nir_imm_int(b, cmat_desc.rows * r));
         new_call->params[2] = nir_src_for_ssa(nir_imm_int(b, cmat_desc.cols * c));
      }
      new_call->params[3] = nir_src_for_ssa(&src_deref->def);

      for (unsigned j = 4; j < call->num_params; j++) {
         if (nir_src_as_deref(call->params[j])) {
            struct split_mat *src1_split = find_call_split(info->split_mats, call, j);
            nir_deref_instr *src1_deref = src1_split ? recreate_derefs(b, &call->params[j], src1_split->split_vars[i]) : nir_src_as_deref(call->params[j]);
            new_call->params[j] = src1_deref ? nir_src_for_ssa(&src1_deref->def) : call->params[j];
         } else
            new_call->params[j] = call->params[j];
      }
      b->cursor = nir_before_instr(instr);
      nir_builder_instr_insert(b, &new_call->instr);
   }
   nir_instr_remove(instr);
   return true;
}

static bool
split_cmat_call_tensor_load_store(nir_builder *b,
                                  nir_cmat_call_instr *call,
                                  struct split_info *info)
{
   bool is_load = call->op != nir_cmat_call_op_tensor_store;
   nir_instr *instr = &call->instr;
   struct split_mat *split = find_call_split(info->split_mats, call, !is_load);
   if (!split)
      return false;

   struct split_mat *clip_split = NULL;
   if (is_load) {
      clip_split = find_call_split(info->split_mats, call, 4);
   }
   unsigned splits = get_num_splits(split);
   if (splits < 1)
      return false;

   unsigned sg_rows = 1, sg_cols = 1;
   if (split->box.wg_split) {
      nir_variable *var = nir_cmat_call_get_var(call, !is_load);
      struct split_var_info *c_info = find_var_info(info->split_var_info, var);
      get_wg_split_sg_grid(split, c_info, &sg_rows, &sg_cols);
   }

   struct nir_cmat_tensor_load tensor_load = nir_cmat_call_tensor_load_info(call);
   for (unsigned i = 0; i < splits; i++) {
      nir_deref_instr *dst_deref = recreate_derefs(b, &call->params[!is_load], split->split_vars[i]);
      nir_deref_instr *clip_deref = NULL;

      if (clip_split)
         clip_deref = recreate_derefs(b, &call->params[4], clip_split->split_vars[i]);
      b->cursor = nir_before_instr(instr);
      struct nir_cmat_tensor_load split_tensor_load = { 0 };

      split_tensor_load.tensor_view = tensor_load.tensor_view;
      split_tensor_load.view_has_dims = tensor_load.view_has_dims;
      split_tensor_load.layout_clamp_mode = tensor_load.layout_clamp_mode;
      for (unsigned p = 0; p < NIR_TENSOR_VIEW_MAX_PERMUTATIONS; p++)
         split_tensor_load.view_permutations[p] = tensor_load.view_permutations[p];
      split_tensor_load.wg = tensor_load.wg || split->box.wg_split;

      if (split->box.wg_split) {
         unsigned row_offset, col_offset;
         get_wg_split_offsets_imm(i, &split->box, split->desc.use,
                                  &row_offset, &col_offset);
         split_tensor_load.inner_rows = sg_rows;
         split_tensor_load.inner_cols = sg_cols;
         split_tensor_load.split_row_index = row_offset;
         split_tensor_load.split_col_index = col_offset;
      } else if (i > 0) {
         int r, c;
         get_c_splits(&split->box, i, &r, &c);
         split_tensor_load.split_row_index = r;
         split_tensor_load.split_col_index = c;
      }

      nir_cmat_call_instr *splitcall = nir_cmat_call_instr_create(b->shader, call->op, call->callee);
      splitcall->params[!is_load] = nir_src_for_ssa(&dst_deref->def);
      splitcall->params[is_load] = call->params[is_load];
      splitcall->params[2] = call->params[2];
      splitcall->params[3] = call->params[3];
      if (is_load)
         splitcall->params[4] = nir_src_for_ssa(&clip_deref->def);
      nir_cmat_call_set_tensor_load_info(splitcall, split_tensor_load);
      nir_cmat_call_dup_cmat_desc(splitcall, call);
      nir_builder_instr_insert(b, &splitcall->instr);
   }

   nir_instr_remove(instr);
   return true;
}

static bool
propagate_var_info_pair(struct hash_table *split_var_info,
                        nir_variable *v0, nir_variable *v1)
{
   if (!v0 || !v1 || v0 == v1)
      return false;

   const struct glsl_type *t0 = glsl_without_array(v0->type);
   const struct glsl_type *t1 = glsl_without_array(v1->type);
   if (!glsl_type_is_cmat(t0) || !glsl_type_is_cmat(t1))
      return false;

   struct glsl_cmat_description d0 = *glsl_get_cmat_description(t0);
   struct glsl_cmat_description d1 = *glsl_get_cmat_description(t1);
   if (d0.use != d1.use || d0.scope != d1.scope)
      return false;
   if (d0.use != GLSL_CMAT_USE_A && d0.use != GLSL_CMAT_USE_B)
      return false;

   struct split_var_info *i0 = find_var_info(split_var_info, v0);
   struct split_var_info *i1 = find_var_info(split_var_info, v1);
   if (i0 && !i1) {
      _mesa_hash_table_insert(split_var_info, v1, i0);
      return true;
   }
   if (i1 && !i0) {
      _mesa_hash_table_insert(split_var_info, v0, i1);
      return true;
   }
   return false;
}

static bool
split_matrix_impl_phase1(nir_function_impl *impl, struct split_info *info)
{
   bool progress = false;
   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_cmat_muladd)
            continue;

         nir_variable *c_var = nir_intrinsic_get_var(intr, 3);
         nir_variable *b_var = nir_intrinsic_get_var(intr, 2);
         nir_variable *a_var = nir_intrinsic_get_var(intr, 1);

         struct glsl_cmat_description c_desc =
            *glsl_get_cmat_description(glsl_without_array(c_var->type));
         struct split_box c_box;
         split_desc(&c_desc, info, &c_box);

         if (!find_var_info(info->split_var_info, a_var)) {
            struct split_var_info *si_a = rzalloc(info->split_var_info, struct split_var_info);
            si_a->c_box = c_box;
            _mesa_hash_table_insert(info->split_var_info, a_var, si_a);
         }
         if (!find_var_info(info->split_var_info, b_var)) {
            struct split_var_info *si_b = rzalloc(info->split_var_info, struct split_var_info);
            si_b->c_box = c_box;
            _mesa_hash_table_insert(info->split_var_info, b_var, si_b);
         }
         progress = true;
      }
   }

   /* Propagate muladd accumulator box across same-use variable copies/ops so
    * SPIR-V temporary chains (e.g. tensor_load -> tmp -> user_var -> muladd)
    * inherit the exact accumulator grid without colliding across unrelated
    * variables that happen to share a glsl_type. */
   bool prop;
   do {
      prop = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_cmat_copy:
               case nir_intrinsic_cmat_unary_op:
               case nir_intrinsic_cmat_scalar_op:
               case nir_intrinsic_cmat_bitcast:
               case nir_intrinsic_cmat_convert:
                  prop |= propagate_var_info_pair(info->split_var_info,
                                                  nir_intrinsic_get_var(intr, 0),
                                                  nir_intrinsic_get_var(intr, 1));
                  break;
               case nir_intrinsic_cmat_insert:
                  prop |= propagate_var_info_pair(info->split_var_info,
                                                  nir_intrinsic_get_var(intr, 0),
                                                  nir_intrinsic_get_var(intr, 2));
                  break;
               case nir_intrinsic_cmat_binary_op:
                  prop |= propagate_var_info_pair(info->split_var_info,
                                                  nir_intrinsic_get_var(intr, 0),
                                                  nir_intrinsic_get_var(intr, 1));
                  prop |= propagate_var_info_pair(info->split_var_info,
                                                  nir_intrinsic_get_var(intr, 0),
                                                  nir_intrinsic_get_var(intr, 2));
                  break;
               default:
                  break;
               }
            } else if (instr->type == nir_instr_type_cmat_call) {
               nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
               if (call->op == nir_cmat_call_op_per_element_op) {
                  nir_variable *dst = nir_cmat_call_get_var(call, 0);
                  nir_variable *src = nir_cmat_call_get_var(call, 3);
                  prop |= propagate_var_info_pair(info->split_var_info, dst, src);
               }
            }
         }
      }
   } while (prop);

   return progress;
}

static bool
remove_dead_cmat_copies(nir_function_impl *impl)
{
   bool any = false, progress;
   struct set *read_vars = _mesa_pointer_set_create(NULL);

   do {
      progress = false;
      _mesa_set_clear(read_vars, NULL);

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               unsigned nsrcs = nir_intrinsic_infos[intr->intrinsic].num_srcs;
               for (unsigned s = 0; s < nsrcs; s++) {
                  nir_deref_instr *d = nir_src_as_deref(intr->src[s]);
                  nir_variable *v = d ? nir_deref_instr_get_variable(d) : NULL;
                  if (!v || !glsl_type_is_cmat(v->type))
                     continue;
                  bool is_write_only =
                     (s == 0 && (intr->intrinsic == nir_intrinsic_cmat_construct ||
                                 intr->intrinsic == nir_intrinsic_cmat_copy ||
                                 intr->intrinsic == nir_intrinsic_cmat_load ||
                                 intr->intrinsic == nir_intrinsic_cmat_convert ||
                                 intr->intrinsic == nir_intrinsic_cmat_transpose ||
                                 intr->intrinsic == nir_intrinsic_cmat_bitcast ||
                                 intr->intrinsic == nir_intrinsic_cmat_unary_op ||
                                 intr->intrinsic == nir_intrinsic_cmat_binary_op ||
                                 intr->intrinsic == nir_intrinsic_cmat_scalar_op ||
                                 intr->intrinsic == nir_intrinsic_cmat_muladd ||
                                 intr->intrinsic == nir_intrinsic_cmat_insert));
                  if (!is_write_only)
                     _mesa_set_add(read_vars, v);
               }
            } else if (instr->type == nir_instr_type_cmat_call) {
               nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
               switch (call->op) {
               case nir_cmat_call_op_tensor_load: {
                  nir_deref_instr *clip = nir_src_as_deref(call->params[4]);
                  nir_variable *v = clip ? nir_deref_instr_get_variable(clip) : NULL;
                  if (v && glsl_type_is_cmat(v->type)) {
                     struct nir_cmat_tensor_load tl = nir_cmat_call_tensor_load_info(call);
                     struct glsl_cmat_description od = nir_cmat_call_cmat_desc(call);
                     if (tl.tensor_view &&
                         !view_is_unclipped(impl, nir_src_as_deref(call->params[3]),
                                            od.rows, od.cols))
                        _mesa_set_add(read_vars, v);
                  }
                  break;
               }
               case nir_cmat_call_op_tensor_store: {
                  nir_deref_instr *d = nir_src_as_deref(call->params[1]);
                  nir_variable *v = d ? nir_deref_instr_get_variable(d) : NULL;
                  if (v && glsl_type_is_cmat(v->type))
                     _mesa_set_add(read_vars, v);
                  break;
               }
               case nir_cmat_call_op_reduce:
               case nir_cmat_call_op_reduce_finish:
               case nir_cmat_call_op_reduce_2x2:
                  for (unsigned i = 1; i < call->num_params; i++) {
                     nir_deref_instr *d = nir_src_as_deref(call->params[i]);
                     nir_variable *v = d ? nir_deref_instr_get_variable(d) : NULL;
                     if (v && glsl_type_is_cmat(v->type))
                        _mesa_set_add(read_vars, v);
                  }
                  break;
               case nir_cmat_call_op_per_element_op:
                  for (unsigned i = 3; i < call->num_params; i++) {
                     nir_deref_instr *d = nir_src_as_deref(call->params[i]);
                     nir_variable *v = d ? nir_deref_instr_get_variable(d) : NULL;
                     if (v && glsl_type_is_cmat(v->type))
                        _mesa_set_add(read_vars, v);
                  }
                  break;
               default:
                  for (unsigned i = 0; i < call->num_params; i++) {
                     nir_deref_instr *d = nir_src_as_deref(call->params[i]);
                     nir_variable *v = d ? nir_deref_instr_get_variable(d) : NULL;
                     if (v && glsl_type_is_cmat(v->type))
                        _mesa_set_add(read_vars, v);
                  }
                  break;
               }
            } else if (instr->type == nir_instr_type_call) {
               nir_call_instr *call = nir_instr_as_call(instr);
               for (unsigned i = 0; i < call->num_params; i++) {
                  nir_deref_instr *d = nir_src_as_deref(call->params[i]);
                  nir_variable *v = d ? nir_deref_instr_get_variable(d) : NULL;
                  if (v && glsl_type_is_cmat(v->type))
                     _mesa_set_add(read_vars, v);
               }
            }
         }
      }

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_cmat_copy)
               continue;
            nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
            if (!dst || dst->deref_type != nir_deref_type_var || !dst->var ||
                nir_variable_is_global(dst->var) || !glsl_type_is_cmat(dst->var->type))
               continue;
            if (!_mesa_set_search(read_vars, dst->var)) {
               nir_instr_remove(instr);
               progress = true;
               any = true;
            }
         }
      }
   } while (progress);

   _mesa_set_destroy(read_vars, NULL);
   return any;
}

static bool
split_matrix_impl(nir_function_impl *impl, struct split_info *info)
{
   bool progress = remove_dead_cmat_copies(impl);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_reverse (block, impl) {
      nir_foreach_instr_reverse_safe (instr, block) {
         if (_mesa_set_search(info->consumed_instrs, instr)) {
            nir_instr_remove(instr);
            progress = true;
            continue;
         }
         b.cursor = nir_before_instr(instr);
         switch (instr->type) {
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_cmat_construct:
               progress |= split_cmat_construct(&b, intr, info);
               break;
            case nir_intrinsic_cmat_copy:
               progress |= split_cmat_copy(&b, intr, info);
               break;
            case nir_intrinsic_cmat_length:
               progress |= split_cmat_length(&b, intr, info);
               break;
            case nir_intrinsic_cmat_insert:
               progress |= split_cmat_insert(&b, intr, info);
               break;
            case nir_intrinsic_cmat_extract:
               progress |= split_cmat_extract(&b, intr, info);
               break;
            case nir_intrinsic_cmat_convert:
               progress |= split_cmat_convert(&b, impl, intr, info);
               break;
            case nir_intrinsic_cmat_transpose:
               progress |= split_cmat_transpose(&b, impl, intr, info);
               break;
            case nir_intrinsic_cmat_bitcast:
               progress |= split_cmat_bitcast(&b, intr, info);
               break;
            case nir_intrinsic_cmat_binary_op:
               progress |= split_cmat_binary_op(&b, intr, info);
               break;
            case nir_intrinsic_cmat_unary_op:
               progress |= split_cmat_unary_op(&b, intr, info);
               break;
            case nir_intrinsic_cmat_scalar_op:
               progress |= split_cmat_scalar_op(&b, intr, info);
               break;
            case nir_intrinsic_cmat_muladd:
               progress |= split_cmat_muladd(&b, impl, intr, info);
               break;
            case nir_intrinsic_cmat_load:
            case nir_intrinsic_cmat_store:
               progress |= split_cmat_load_store(&b, intr, info);
               break;
            case nir_intrinsic_cmat_get_coordinate:
               progress |= split_cmat_get_coordinate(&b, intr, info);
               break;
            default:
               break;
            }
            break;
         }
         case nir_instr_type_cmat_call: {
            nir_cmat_call_instr *cmat_call = nir_instr_as_cmat_call(instr);
            switch (cmat_call->op) {
            case nir_cmat_call_op_reduce:
               progress |= split_cmat_call_reduce(&b, impl, cmat_call, info);
               break;
            case nir_cmat_call_op_per_element_op:
               progress |= split_cmat_call_per_element_op(&b, cmat_call, info);
               break;
            case nir_cmat_call_op_tensor_load:
            case nir_cmat_call_op_tensor_store:
               progress |= split_cmat_call_tensor_load_store(&b, cmat_call, info);
               break;
            default:
               break;
            }
            break;
         }
         default:
            break;
         }
      }
   }
   return progress;
}

static void
split_var(nir_shader *shader,
          nir_function_impl *impl,
          struct split_info *info,
          nir_variable *var)
{
   if (!glsl_type_is_cmat(glsl_without_array(var->type)))
      return;

   if (var->data.how_declared == nir_var_hidden)
      return;

   const struct glsl_type *type = var->type;
   if (glsl_type_is_array(type)) {
      type = glsl_without_array(var->type);
   }

   struct glsl_cmat_description desc = *glsl_get_cmat_description(type);
   struct glsl_cmat_description orig_desc = *glsl_get_cmat_description(type);
   struct split_box box;
   if (!split_desc(&desc, info, &box))
       return;

   const struct glsl_type *new_type = glsl_type_wrap_in_arrays(glsl_cmat_type(&desc), var->type);

   struct split_mat *split_mat = rzalloc(info->split_mats, struct split_mat);
   if (!split_mat)
      return;

   split_mat->box = box;
   split_mat->orig_desc = orig_desc;
   split_mat->desc = desc;
   unsigned num_split = split_alloc_vars(split_mat, desc.use);
   for (unsigned i = 0; i < num_split; i++) {
      if (!nir_variable_is_global(var)) {
         split_mat->split_vars[i] = nir_local_variable_create(impl,
                                                              new_type, var->name);
      } else {
         split_mat->split_vars[i] = nir_variable_create(shader, var->data.mode,
                                                        new_type, var->name);
      }
      split_mat->split_vars[i]->data.how_declared = nir_var_hidden;
   }

   _mesa_hash_table_insert(info->split_mats, var, split_mat);
}

static void
choose_wg_subgroup_grid(nir_shader *shader, nir_function_impl *impl,
                        const struct nir_lower_coopmat_args *args,
                        unsigned num_sg,
                        unsigned *inner_box_rows_out,
                        unsigned *inner_box_cols_out)
{
   bool has_row_reduce = false;
   bool has_decoded_a = false, has_decoded_b = false;
   unsigned max_acc_rows = 0, max_acc_cols = 0;
   unsigned min_acc_rows = UINT32_MAX;
   unsigned max_any_rows = 0, max_any_cols = 0;

   nir_foreach_variable_in_shader(var, shader) {
      const struct glsl_type *type = glsl_without_array(var->type);
      if (!glsl_type_is_cmat(type))
         continue;
      struct glsl_cmat_description desc = *glsl_get_cmat_description(type);
      if (desc.scope != SCOPE_WORKGROUP)
         continue;
      max_any_rows = MAX2(max_any_rows, desc.rows);
      max_any_cols = MAX2(max_any_cols, desc.cols);
      if (desc.use == GLSL_CMAT_USE_ACCUMULATOR) {
         max_acc_rows = MAX2(max_acc_rows, desc.rows);
         max_acc_cols = MAX2(max_acc_cols, desc.cols);
         min_acc_rows = MIN2(min_acc_rows, desc.rows);
      }
   }
   nir_foreach_function_temp_variable(var, impl) {
      const struct glsl_type *type = glsl_without_array(var->type);
      if (!glsl_type_is_cmat(type))
         continue;
      struct glsl_cmat_description desc = *glsl_get_cmat_description(type);
      if (desc.scope != SCOPE_WORKGROUP)
         continue;
      max_any_rows = MAX2(max_any_rows, desc.rows);
      max_any_cols = MAX2(max_any_cols, desc.cols);
      if (desc.use == GLSL_CMAT_USE_ACCUMULATOR) {
         max_acc_rows = MAX2(max_acc_rows, desc.rows);
         max_acc_cols = MAX2(max_acc_cols, desc.cols);
         min_acc_rows = MIN2(min_acc_rows, desc.rows);
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_cmat_call) {
            nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
            if (call->op == nir_cmat_call_op_reduce) {
               nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
               if ((reduce & NIR_CMAT_REDUCE_ROW) &&
                   !(reduce & NIR_CMAT_REDUCE_COLUMN))
                  has_row_reduce = true;
            } else if (call->op == nir_cmat_call_op_tensor_load && call->callee) {
               struct glsl_cmat_description od = nir_cmat_call_cmat_desc(call);
               if (od.scope == SCOPE_WORKGROUP) {
                  if (od.use == GLSL_CMAT_USE_A &&
                      glsl_base_type_bit_size(od.element_type) == 16)
                     has_decoded_a = true;
                  else if (od.use == GLSL_CMAT_USE_B)
                     has_decoded_b = true;
               }
            }
         }
      }
   }

   unsigned ref_rows = max_acc_rows ? max_acc_rows : max_any_rows;
   unsigned ref_cols = max_acc_cols ? max_acc_cols : max_any_cols;
   unsigned min_rows = (min_acc_rows != UINT32_MAX) ? min_acc_rows : max_any_rows;

   /* For quantized/decoded A x unquantized B where M >= N and a 1D (num_sg x 1)
    * grid keeps per-subgroup accumulator tiles <= 16 (<= 32 acc GPRs) and B
    * column tiles <= 8 (no extra B SHARED_LOADs vs 2D), keep A unshared (zero
    * A shmem, direct register decode + SIMD_SHUFFLE) and halve staging shmem. */
   unsigned m_tiles_per_sg_1d =
      num_sg ? (ref_rows / (num_sg * args->m_gran)) : 0;
   unsigned n_tiles_total = ref_cols / args->n_gran;
   bool direct_quant_a_1d =
      args->stage_wg_ab && args->direct_unshared_a_shuffle_8x8 &&
      args->m_gran == 8 && args->k_gran == 8 &&
      has_decoded_a && !has_decoded_b &&
      min_rows >= num_sg * args->m_gran && ref_rows >= ref_cols &&
      n_tiles_total <= 8 && m_tiles_per_sg_1d * n_tiles_total <= 16;

   unsigned inner_rows = 1, inner_cols = 1;
   if (num_sg == 4) {
      bool row_reduce_fits = has_row_reduce && min_rows >= 4 * args->m_gran;
      bool tall_narrow = ref_rows >= 4 * args->m_gran && ref_rows > ref_cols;
      if (row_reduce_fits || tall_narrow || direct_quant_a_1d) {
         inner_rows = 4;
         inner_cols = 1;
      } else {
         inner_rows = 2;
         inner_cols = 2;
      }
   } else if (num_sg == 8) {
      if (direct_quant_a_1d) {
         inner_rows = 8;
         inner_cols = 1;
      } else if ((has_row_reduce && min_rows >= 4 * args->m_gran) ||
                 ref_rows >= ref_cols) {
         inner_rows = 4;
         inner_cols = 2;
      } else {
         inner_rows = 2;
         inner_cols = 4;
      }
   } else if (num_sg == 16) {
      inner_rows = 4;
      inner_cols = 4;
   } else {
      unsigned f = 1;
      for (unsigned d = 1; d * d <= num_sg; d++) {
         if (num_sg % d == 0)
            f = d;
      }
      unsigned g = num_sg / f;
      if (ref_rows >= ref_cols) {
         inner_rows = g;
         inner_cols = f;
      } else {
         inner_rows = f;
         inner_cols = g;
      }
   }

   *inner_box_rows_out = inner_rows;
   *inner_box_cols_out = inner_cols;
}

static bool
contains_workgroup_matrix(const struct glsl_type *type)
{
   type = glsl_without_array(type);
   if (glsl_type_is_cmat(type))
      return glsl_get_cmat_description(type)->scope == SCOPE_WORKGROUP;

   if (glsl_type_is_struct_or_ifc(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); i++) {
         if (contains_workgroup_matrix(glsl_get_struct_field(type, i)))
            return true;
      }
   }
   return false;
}

unsigned
nir_cooperative_matrix_subgroup_count(const nir_shader *shader)
{
   unsigned wg_x = MAX2(1u, shader->info.workgroup_size[0]);
   unsigned wg_y = MAX2(1u, shader->info.workgroup_size[1]);
   unsigned wg_z = MAX2(1u, shader->info.workgroup_size[2]);
   unsigned sg_size = shader->info.min_subgroup_size;
   if (!sg_size)
      sg_size = shader->info.api_subgroup_size ? shader->info.api_subgroup_size : 32u;

   const unsigned threads = wg_x * wg_y * wg_z;
   if (threads % sg_size == 0)
      return threads / sg_size;

   /* Only workgroup matrices distribute tiles across the subgroup grid.
    * Rounding down leaves the last subgroup outside it, while rounding up
    * assigns a tile to an incomplete set of lanes. Subgroup-scope matrices
    * need no such grid and can still be split independently.
    */
   nir_foreach_variable_in_shader(var, shader) {
      if (contains_workgroup_matrix(var->type))
         return 0;
   }
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_function_temp_variable(var, impl) {
         if (contains_workgroup_matrix(var->type))
            return 0;
      }
   }
   return DIV_ROUND_UP(threads, sg_size);
}

static bool
lower_dimensions(nir_shader *shader, nir_function_impl *impl,
                 const struct nir_lower_coopmat_args *args)
{
   const unsigned num_sg_mat_per_wg = nir_cooperative_matrix_subgroup_count(shader);
   if (!num_sg_mat_per_wg)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   struct hash_table *split_mats = _mesa_pointer_hash_table_create(mem_ctx);
   struct hash_table *split_var_info = _mesa_pointer_hash_table_create(mem_ctx);
   struct set *consumed_instrs = _mesa_pointer_set_create(mem_ctx);

   bool progress = false;
   unsigned existing_shared_bytes = 0;
   nir_foreach_variable_with_modes(var, shader, nir_var_mem_shared) {
      unsigned size = 0, align = 0;
      glsl_get_natural_size_align_bytes(var->type, &size, &align);
      if (align > 1)
         existing_shared_bytes = ALIGN_POT(existing_shared_bytes, align);
      existing_shared_bytes += size;
   }
   existing_shared_bytes = ALIGN_POT(existing_shared_bytes, 16);

   unsigned inner_box_rows = 1, inner_box_cols = 1;
   choose_wg_subgroup_grid(shader, impl, args, num_sg_mat_per_wg,
                           &inner_box_rows, &inner_box_cols);

   struct split_info split_info = {
      .split_var_info = split_var_info,
      .split_mats = split_mats,
      .consumed_instrs = consumed_instrs,
      .num_sg_mat_per_wg = num_sg_mat_per_wg,
      .inner_box_rows = inner_box_rows,
      .inner_box_cols = inner_box_cols,
      .m_gran = args->m_gran,
      .n_gran = args->n_gran,
      .k_gran = args->k_gran,
      .shared_row_pad_bytes = args->shared_row_pad_bytes,
      .max_shared_scratch_bytes = args->max_shared_scratch_bytes,
      .existing_shared_bytes = existing_shared_bytes,
      .stage_target_shared_bytes = args->stage_target_shared_bytes,
      .stage_wg_ab = args->stage_wg_ab,
      .direct_unshared_a_shuffle_8x8 = args->direct_unshared_a_shuffle_8x8,
   };

   progress = split_matrix_impl_phase1(impl, &split_info);
   nir_foreach_variable_in_shader(var, shader) {
      split_var(shader, NULL, &split_info, var);
   }
   nir_foreach_function_temp_variable (var, impl) {
      split_var(shader, impl, &split_info, var);
   }

   progress |= split_matrix_impl(impl, &split_info);

   if (split_info.shared_scratch) {
      const struct glsl_type *final_type =
         glsl_array_type(glsl_uint_type(),
                         DIV_ROUND_UP(split_info.shared_scratch_bytes, 4), 0);
      split_info.shared_scratch->type = final_type;
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type == nir_deref_type_var &&
                deref->var == split_info.shared_scratch)
               deref->type = final_type;
         }
      }
   }

   _mesa_hash_table_destroy(split_mats, NULL);
   _mesa_hash_table_destroy(split_var_info, NULL);
   ralloc_free(mem_ctx);
   return progress;
}

bool
nir_lower_cooperative_matrix_flexible_dimensions(nir_shader *shader,
                                                 const struct nir_lower_coopmat_args *args)
{
   bool progress = false;

   if (!shader->info.cs.has_cooperative_matrix)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);

   progress |= lower_dimensions(shader, impl, args);

   nir_foreach_function_impl(fnim, shader)
      nir_progress(progress, fnim, 0);
   return progress;
}

/*
 * Cooperative block loads have a decode function.
 * It can take either a Buffer or PhysicalBuffer,
 * but only expects a PhysicalBuffer.
 * This helps finds the cast deref that casts the
 * result of load_param(1).
 */
static nir_deref_instr *
find_decode_deref(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_cast)
               continue;

            if (!nir_def_is_intrinsic(deref->parent.ssa))
               continue;

            nir_intrinsic_instr *parent_intrin = nir_def_as_intrinsic(deref->parent.ssa);
            if (parent_intrin->intrinsic != nir_intrinsic_load_param)
               continue;

            if (nir_intrinsic_param_idx(parent_intrin) != 1)
               continue;

            return deref;
         }
      }
   }
   return NULL;
}

void
nir_calc_tensor_derefs_init(nir_builder *b, struct nir_calc_tensor_info *info,
                            nir_cmat_call_instr *call)
{
   struct nir_cmat_tensor_load tensor_load = nir_cmat_call_tensor_load_info(call);
   nir_deref_instr *layout = nir_src_as_deref(call->params[2]);
   nir_tensor_clamp_mode clamp_mode = tensor_load.layout_clamp_mode;
   struct glsl_cmat_description orig_desc = nir_cmat_call_cmat_desc(call);
   bool is_store = call->op == nir_cmat_call_op_tensor_store;
   nir_deref_instr *cmat_deref = nir_src_as_deref(call->params[is_store]);
   struct glsl_cmat_description desc = *glsl_get_cmat_description(cmat_deref->type);
   bool add_clamp = false;

   info->row_imm_offset = tensor_load.split_row_index * desc.rows;
   info->col_imm_offset = tensor_load.split_col_index * desc.cols;
   info->row_dyn_offset =
      (!is_store && tensor_load.dyn_offset_mode == 1) ? call->params[4].ssa : NULL;
   info->col_dyn_offset =
      (!is_store && tensor_load.dyn_offset_mode == 2) ? call->params[4].ssa : NULL;
   info->desc = desc;
   info->view = NULL;
   if (tensor_load.tensor_view) {
      info->view = nir_src_as_deref(call->params[3]);
      for (unsigned p = 0; p < NIR_TENSOR_VIEW_MAX_PERMUTATIONS; p++)
         info->view_permutations[p] = tensor_load.view_permutations[p];
      info->view_has_dims = tensor_load.view_has_dims;
   }

   info->rows = orig_desc.rows;
   info->cols = orig_desc.cols;
   info->wg = tensor_load.wg;
   info->inner_rows = tensor_load.inner_rows;
   info->inner_cols = tensor_load.inner_cols;

   info->decode_fnptr = call->callee;

   if (is_store && clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED)
      clamp_mode = NIR_TENSOR_CLAMP_CONSTANT;

   add_clamp = clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED;
   info->clamp_mode = clamp_mode;
   if (info->clamp_mode == NIR_TENSOR_CLAMP_CONSTANT)
      info->clamp_value = nir_load_struct_field(b, layout, NIR_TENSOR_LAYOUT_CLAMP_VALUE);
   info->offsets = nir_load_struct_field(b, layout, NIR_TENSOR_LAYOUT_OFFSET);
   info->block_sizes = nir_load_struct_field(b, layout, NIR_TENSOR_LAYOUT_BLOCKSIZE);
   info->layout_dims = add_clamp ? nir_load_struct_field(b, layout, NIR_TENSOR_LAYOUT_LAYOUT_DIM) : NULL;
   info->spans = nir_load_struct_field(b, layout, NIR_TENSOR_LAYOUT_SPAN);
   info->strides = nir_load_struct_field(b, layout, NIR_TENSOR_LAYOUT_STRIDE);

   if (info->view) {
      info->clip_row_offset = nir_load_struct_field(b, info->view, NIR_TENSOR_VIEW_CLIP_ROW_OFFSET);
      info->clip_col_offset = nir_load_struct_field(b, info->view, NIR_TENSOR_VIEW_CLIP_COL_OFFSET);
      info->clip_col_span = nir_load_struct_field(b, info->view, NIR_TENSOR_VIEW_CLIP_COL_SPAN);
      info->clip_row_span = nir_load_struct_field(b, info->view, NIR_TENSOR_VIEW_CLIP_ROW_SPAN);

      if (info->view_has_dims) {
         info->view_dims = nir_load_struct_field(b, info->view, NIR_TENSOR_VIEW_DIM);
         info->view_strides = nir_load_struct_field(b, info->view, NIR_TENSOR_VIEW_STRIDE);
      } else {
         info->view_dims = info->spans;
         info->view_strides = NULL;
      }
   }
}

static bool
cmat_scalar_const_u32(nir_function_impl *impl, nir_def *def, unsigned comp,
                      uint32_t *val_out)
{
   nir_scalar s = nir_scalar_resolved(def, comp);
   if (nir_scalar_is_const(s)) {
      *val_out = nir_scalar_as_uint(s);
      return true;
   }
   if (!impl || nir_def_instr_type(def) != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *load = nir_def_as_intrinsic(def);
   if (load->intrinsic != nir_intrinsic_load_deref)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(load->src[0]);
   if (!deref || deref->deref_type != nir_deref_type_struct)
      return false;
   nir_deref_instr *parent = nir_deref_instr_parent(deref);
   if (!parent || parent->deref_type != nir_deref_type_var)
      return false;
   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || nir_variable_is_global(var))
      return false;
   unsigned field = deref->strct.index;

   bool seen = false;
   uint32_t val = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call) {
            nir_call_instr *call = nir_instr_as_call(instr);
            for (unsigned i = 0; i < call->num_params; i++) {
               nir_deref_instr *p = nir_src_as_deref(call->params[i]);
               if (p && nir_deref_instr_get_variable(p) == var)
                  return false;
            }
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_copy_deref) {
            nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
            if (dst && nir_deref_instr_get_variable(dst) == var)
               return false;
            continue;
         }
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
         if (!dst || nir_deref_instr_get_variable(dst) != var)
            continue;
         if (dst->deref_type != nir_deref_type_struct)
            return false;
         if (dst->strct.index != field)
            continue;
         if (!(nir_intrinsic_write_mask(intr) & BITFIELD_BIT(comp)))
            continue;
         nir_scalar ws = nir_scalar_resolved(intr->src[1].ssa, comp);
         if (!nir_scalar_is_const(ws))
            return false;
         uint32_t wv = nir_scalar_as_uint(ws);
         if (seen && wv != val)
            return false;
         val = wv;
         seen = true;
      }
   }
   if (!seen)
      return false;
   *val_out = val;
   return true;
}

static bool
tensor_view_is_unclipped(nir_function_impl *impl,
                         const struct nir_calc_tensor_info *info)
{
   uint32_t ro = 0, co = 0, rs = 0, cs = 0;
   return info->rows > 0 && info->cols > 0 &&
          cmat_scalar_const_u32(impl, info->clip_row_offset, 0, &ro) && ro == 0 &&
          cmat_scalar_const_u32(impl, info->clip_col_offset, 0, &co) && co == 0 &&
          cmat_scalar_const_u32(impl, info->clip_row_span, 0, &rs) && rs >= info->rows &&
          cmat_scalar_const_u32(impl, info->clip_col_span, 0, &cs) && cs >= info->cols;
}

static nir_def *
nir_calc_tensor_view_linear(nir_builder *b,
                            struct nir_calc_tensor_info *info,
                            nir_def *row, nir_def *col)
{
   if (!tensor_view_is_unclipped(b->impl, info)) {
      nir_def *clipped_row = nir_ior(b,
                                     nir_ult(b, row, info->clip_row_offset),
                                     nir_uge(b, row, nir_iadd(b, info->clip_row_span, info->clip_row_offset)));
      nir_def *clipped_col = nir_ior(b,
                                     nir_ult(b, col, info->clip_col_offset),
                                     nir_uge(b, col, nir_iadd(b, info->clip_col_span, info->clip_col_offset)));
      nir_def *unclipped = nir_inot(b, nir_ior(b, clipped_row, clipped_col));

      info->clipped_if = nir_push_if(b, unclipped);

      row = nir_isub(b, row, info->clip_row_offset);
      col = nir_isub(b, col, info->clip_col_offset);
   }

   /* matrixCoordToLinear */

   nir_def *width = nir_umin(b, nir_imm_int(b, info->cols), info->clip_col_span);
   nir_def *idx = nir_iadd(b, nir_imul(b, row, width), col);

   int nc = info->view_dims->num_components;
   nir_def *view_coord[5];
   for (int dim = nc - 1; dim >= 0; dim--) {
      uint32_t i = info->view_permutations[dim];
      nir_def *view_dim = nir_channel(b, info->view_dims, i);
      view_coord[i] = nir_umod(b, idx, view_dim);
      idx = nir_udiv(b, idx, view_dim);
   }

   /* viewCoordToLinear */
   nir_def *stride[5];
   if (info->view_strides) {
      for (int dim = 0; dim < nc; dim++) {
         stride[dim] = nir_channel(b, info->view_strides, dim);
      }
   } else {
      stride[nc - 1] = nir_imm_int(b, 1);
      for (int dim = nc - 2; dim >= 0; --dim) {
         stride[dim] = nir_imul(b, stride[dim + 1], nir_channel(b, info->spans, dim + 1));
      }
   }

   idx = nir_imm_int(b, 0);
   for (int dim = nc - 1; dim >= 0; --dim) {
      idx = nir_iadd(b, idx, nir_imul(b, view_coord[dim], stride[dim]));
   }
   return idx;
}

nir_def *
nir_calc_tensor_derefs(nir_builder *b, struct nir_calc_tensor_info *info,
                       nir_def *row, nir_def *col,
                       nir_deref_instr **iter_deref_p)
{
   nir_def *idx;
   nir_def *span_coord[5];

   info->clipped_if = NULL;

   if (info->wg) {
      unsigned sg_total = MAX2(1u, (unsigned)info->inner_rows * (unsigned)info->inner_cols);
      nir_def *raw_sgid = nir_load_subgroup_id(b);
      nir_def *sgid = nir_bcsel(b, nir_ult_imm(b, raw_sgid, sg_total),
                                raw_sgid, nir_imm_int(b, 0));

      if (info->desc.use != GLSL_CMAT_USE_B &&
          info->inner_rows > 1) {
         nir_def *inner_sg_row = info->inner_cols > 1 ?
            nir_udiv_imm(b, sgid, info->inner_cols) : sgid;
         row = nir_iadd(b, row, nir_imul_imm(b, inner_sg_row, info->desc.rows));
      }

      if (info->desc.use != GLSL_CMAT_USE_A &&
          info->inner_cols > 1) {
         nir_def *inner_sg_col = nir_umod_imm(b, sgid, info->inner_cols);
         col = nir_iadd(b, col, nir_imul_imm(b, inner_sg_col, info->desc.cols));
      }
   }

   col = nir_iadd_imm(b, col, info->col_imm_offset);
   row = nir_iadd_imm(b, row, info->row_imm_offset);
   if (info->col_dyn_offset)
      col = nir_iadd(b, col, info->col_dyn_offset);
   if (info->row_dyn_offset)
      row = nir_iadd(b, row, info->row_dyn_offset);

   nir_deref_instr *iter_deref = *iter_deref_p;
   iter_deref = nir_build_deref_cast(b, &iter_deref->def, iter_deref->modes,
                                     glsl_scalar_type(info->desc.element_type),
                                     glsl_base_type_bit_size(info->desc.element_type) / 8);

   /* Fast 2D identity/transpose path: when matrix dimensions match tensor
    * spans and the view (if any) is unclipped with no custom view dims, map
    * (row, col) directly to span_coord without linearize/div/mod roundtrips. */
   int nc = info->spans->num_components;
   bool direct_2d = false;
   uint32_t sp0 = 0, sp1 = 0;
   if (nc == 2 && info->rows > 0 && info->cols > 0 &&
       cmat_scalar_const_u32(b->impl, info->spans, 0, &sp0) &&
       cmat_scalar_const_u32(b->impl, info->spans, 1, &sp1)) {
      if (!info->view) {
         if (sp1 == info->cols && sp0 >= info->rows) {
            span_coord[0] = row;
            span_coord[1] = col;
            direct_2d = true;
         }
      } else if (!info->view_has_dims && !info->view_strides &&
                 tensor_view_is_unclipped(b->impl, info)) {
         if (info->view_permutations[0] == 1 && info->view_permutations[1] == 0 &&
             sp0 == info->cols && sp1 >= info->rows) {
            span_coord[0] = col;
            span_coord[1] = row;
            direct_2d = true;
         } else if (info->view_permutations[0] == 0 && info->view_permutations[1] == 1 &&
                    sp1 == info->cols && sp0 >= info->rows) {
            span_coord[0] = row;
            span_coord[1] = col;
            direct_2d = true;
         }
      }
   }

   if (!direct_2d) {
      if (info->view) {
         idx = nir_calc_tensor_view_linear(b, info, row, col);
      } else {
         /* matrixCoordToLinear */
         idx = nir_iadd(b, nir_imul_imm(b, row, info->cols), col);
      }

      /* linearToSpanCoord */
      for (int dim = nc - 1; dim >= 0; dim--) {
         nir_def *span_dim = nir_channel(b, info->spans, dim);
         span_coord[dim] = nir_umod(b, idx, span_dim);
         idx = nir_udiv(b, idx, span_dim);
      }
   }

   /* spanCoordToTensorCoord */
   nir_def *block_coord[5];
   nir_def *coord_in_block[5];

   info->do_clamp = nir_imm_false(b);
   for (unsigned dim = 0; dim < nc; dim++) {
      nir_def *c = nir_iadd(b, span_coord[dim], nir_channel(b, info->offsets, dim));

      nir_def *this_clamp;
      if (info->clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED) {
         this_clamp = nir_ior(b, nir_ilt_imm(b, c, 0), nir_uge(b, c, nir_channel(b, info->layout_dims, dim)));
         info->do_clamp = nir_ior(b, info->do_clamp, this_clamp);
      } else
         this_clamp = nir_imm_false(b);

      nir_def *c_clamped = c;
      switch (info->clamp_mode) {
      case NIR_TENSOR_CLAMP_UNDEFINED:
      case NIR_TENSOR_CLAMP_CONSTANT:
         c_clamped = nir_imm_int(b, 0);
         break;
      case NIR_TENSOR_CLAMP_EDGE:
         c_clamped = nir_umin(b, nir_imax_imm(b, c, 0), nir_iadd_imm(b, nir_channel(b, info->layout_dims, dim), -1));
         break;
      case NIR_TENSOR_CLAMP_REPEAT:
         c_clamped = nir_imod(b, c, nir_channel(b, info->layout_dims, dim));
         break;
      case NIR_TENSOR_CLAMP_REPEAT_MIRRORED: {
         nir_def *dimX = nir_channel(b, info->layout_dims, dim);
         c_clamped = nir_imod(b, c, nir_iadd_imm(b, nir_imul_imm(b, dimX, 2), -2));
         nir_def *val = nir_isub(b, nir_iadd_imm(b, nir_imul_imm(b, dimX, 2), -2), c_clamped);
         c_clamped = nir_bcsel(b, nir_ige(b, c_clamped, dimX), val, c_clamped);
         break;
      }
      }

      if (info->clamp_mode != NIR_TENSOR_CLAMP_UNDEFINED)
         c = nir_bcsel(b, this_clamp, c_clamped, c);
      if (info->decode_fnptr)
         coord_in_block[dim] = nir_umod(b, c, nir_channel(b, info->block_sizes, dim));
      block_coord[dim] = nir_udiv(b, c, nir_channel(b, info->block_sizes, dim));
   }

   /* tensorCoordToLinear */
   idx = nir_imm_int(b, 0);
   for (unsigned dim = 0; dim < nc; dim++) {
      idx = nir_iadd(b, idx, nir_imul(b, block_coord[dim], nir_channel(b, info->strides, dim)));
   }

   if (info->decode_fnptr) {
      nir_variable *decode_out_tmp = nir_local_variable_create(b->impl, glsl_get_bare_type(info->decode_fnptr->params[0].type), "decode_tmp");
      nir_deref_instr *decode_out_tmp_deref = nir_build_deref_var(b, decode_out_tmp);
      nir_call_instr *call = nir_call_instr_create(b->shader, info->decode_fnptr);
      nir_deref_instr *param_deref = find_decode_deref(info->decode_fnptr->impl);
      /*
       * The first parameter must be a pointer type with storage class PhysicalStorageBuffer,
       * and the parameter is filled a pointer computed by multiplying the index returned by
       * matrixCoordToTensorElement(WithView) by the size of the pointee type.
       */
      nir_def *idx_def;
      if (param_deref) {
         nir_deref_instr *idx_deref = nir_build_deref_cast(b, &iter_deref->def,
                                                           iter_deref->modes,
                                                           param_deref->type,
                                                           glsl_get_explicit_size(param_deref->type, true));
         idx_deref = nir_build_deref_ptr_as_array(b, idx_deref, nir_u2uN(b, idx, iter_deref->def.bit_size));
         idx_def = &idx_deref->def;
      } else
         idx_def = nir_undef(b, info->decode_fnptr->params[1].num_components,
                             info->decode_fnptr->params[1].bit_size);

      call->params[0] = nir_src_for_ssa(&decode_out_tmp_deref->def);
      call->params[1] = nir_src_for_ssa(idx_def);
      for (unsigned dim = 0; dim < nc; dim++) {
         call->params[2 + dim] = nir_src_for_ssa(block_coord[dim]);
         call->params[2 + nc + dim] = nir_src_for_ssa(coord_in_block[dim]);
      }
      nir_builder_instr_insert(b, &call->instr);
      idx = nir_load_deref(b, decode_out_tmp_deref);
   } else {
      *iter_deref_p = nir_build_deref_ptr_as_array(b, iter_deref, nir_u2uN(b, idx, iter_deref->def.bit_size));
   }

   return idx;
}

