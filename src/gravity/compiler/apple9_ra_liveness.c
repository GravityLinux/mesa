/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "apple9_ra_sched.h"
#include "apple9_ra_assign.h"
#include "apple9_ra_internal.h"
#include "apple9_ra_spill.h"
#include "agx_compile.h"

#include <assert.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "util/u_worklist.h"

void
apple9_ra_liveness_init(struct apple9_ra_liveness_info *info)
{
   memset(info, 0, sizeof(*info));
}

void
apple9_ra_liveness_finish(struct apple9_ra_liveness_info *info)
{
   if (!info)
      return;
   ralloc_free(info->mem_ctx);
   memset(info, 0, sizeof(*info));
}

static inline bool
is_valid_gpr(const struct agx_apple9_vir_program *p,
             const BITSET_WORD *pub_defs, uint32_t v)
{
   return v != AGX_APPLE9_VREG_INVALID && v < p->value_count &&
          !(pub_defs && BITSET_TEST(pub_defs, v));
}

static inline void
clear_src_kills(struct agx_apple9_vir_instr *ins)
{
   for (unsigned s = 0; s < ins->nr_srcs; ++s)
      a9_src_ptr(ins, s)->kill = 0;
}

#define instr_src_count apple9_ra_instr_src_count
#define instr_src_val   apple9_ra_instr_src_val

static bool
build_defs_and_pub(const struct agx_apple9_vir_program *p, void *mem_ctx,
                   bool post_spill_only,
                   struct agx_apple9_vir_instr ***defs_out,
                   BITSET_WORD **pub_defs_out)
{
   const unsigned valloc = MAX2(p->value_count, 1u);
   if (p->value_count > UINT32_MAX - BITSET_WORDBITS ||
       valloc > (SIZE_MAX / 2) / sizeof(struct agx_apple9_vir_instr *))
      return false;
   struct agx_apple9_vir_instr **defs =
      rzalloc_array(mem_ctx, struct agx_apple9_vir_instr *, valloc);
   BITSET_WORD *pub_defs = BITSET_RZALLOC(mem_ctx, valloc);
   if (!defs || !pub_defs)
      return false;

   agx_apple9_foreach_block(p, blk) {
      agx_apple9_foreach_instr_in_block(blk, ins) {
         if (!a9_dst_is_ssa(ins->dst))
            continue;
         bool pub = agx_apple9_vir_publishes(ins);
         for (unsigned c = 0; c < ins->dst.comps && ins->dst.value + c < p->value_count; ++c) {
            if (post_spill_only && ins->op == AGX_APPLE9_VIR_SPLIT &&
                c < 8 && (ins->dst.dead_mask & (1u << c)))
               continue;
            if (!post_spill_only || blk->cfg_active)
               defs[ins->dst.value + c] = ins;
            if (pub)
               BITSET_SET(pub_defs, ins->dst.value + c);
         }
      }
   }
   *defs_out = defs;
   *pub_defs_out = pub_defs;
   return true;
}

bool
apple9_ra_build_defs_and_pub_mask(const struct agx_apple9_vir_program *p,
                                  void *mem_ctx,
                                  struct agx_apple9_vir_instr ***defs_out,
                                  BITSET_WORD **pub_defs_out)
{
   return build_defs_and_pub(p, mem_ctx, false, defs_out, pub_defs_out);
}

/* -------------------------------------------------------------------------
 * Unified O(V + E) VIR dead code elimination (pre-RA & post-spill)
 * ------------------------------------------------------------------------- */

static bool
can_eliminate_instr(const struct agx_apple9_vir_program *p,
                    const BITSET_WORD *pub_defs,
                    const struct agx_apple9_vir_instr *ins,
                    bool post_spill_only)
{
   if (!a9_dst_is_ssa(ins->dst) || ins->memory_volatile ||
       (ins->dst.value < p->value_count && pub_defs &&
        BITSET_TEST(pub_defs, ins->dst.value)))
      return false;

   if (post_spill_only) {
      const struct agx_apple9_block *blk = agx_apple9_instr_block(ins);
      return blk && blk->cfg_active && ins->dst.value < p->value_count &&
             (ins->op == AGX_APPLE9_VIR_MOV || ins->op == AGX_APPLE9_VIR_PHI ||
              ins->op == AGX_APPLE9_VIR_COLLECT ||
              ins->op == AGX_APPLE9_VIR_SPLIT ||
              ins->op == AGX_APPLE9_VIR_GET_SR ||
              ins->op == AGX_APPLE9_VIR_ITER ||
              ins->op == AGX_APPLE9_VIR_ITER_FLAT ||
              agx_apple9_instr_is_pure_alu(ins));
   }

   return !agx_apple9_vir_publishes(ins) &&
          ins->op != AGX_APPLE9_VIR_DEVICE_ATOMIC &&
          ins->op != AGX_APPLE9_VIR_SHARED_ATOMIC &&
          !agx_apple9_vir_after_logical_end(ins);
}

bool
apple9_ra_dce_ex(struct agx_apple9_vir_program *p, bool post_spill_only)
{
   if (!p)
      return false;
   const unsigned n = p->instruction_count;
   if (n == 0)
      return true;

   const unsigned vcount = p->value_count;
   void *mem_ctx = ralloc_context(NULL);
   if (!mem_ctx)
      return false;

   struct agx_apple9_vir_instr **def_ins = NULL;
   BITSET_WORD *pub_defs = NULL;
   BITSET_WORD *val_live = BITSET_RZALLOC(mem_ctx, MAX2(vcount, 1u));
   bool *ins_live = rzalloc_array(mem_ctx, bool, n);
   const struct agx_apple9_vir_instr **work =
      ralloc_array(mem_ctx, const struct agx_apple9_vir_instr *, n);
   if (!build_defs_and_pub(p, mem_ctx, post_spill_only, &def_ins, &pub_defs) ||
       !val_live || !ins_live || !work) {
      ralloc_free(mem_ctx);
      return false;
   }

   agx_apple9_vir_number_instructions(p);
   unsigned work_top = 0;
   agx_apple9_foreach_block(p, blk) {
      if (post_spill_only && !blk->cfg_active)
         continue;
      agx_apple9_foreach_instr_in_block(blk, ins) {
         if (can_eliminate_instr(p, pub_defs, ins, post_spill_only))
            continue;
         if (!ins_live[ins->index]) {
            ins_live[ins->index] = true;
            work[work_top++] = ins;
         }
         if (!post_spill_only && a9_dst_is_ssa(ins->dst) &&
             (ins->memory_volatile || agx_apple9_vir_publishes(ins))) {
            for (unsigned c = 0; c < ins->dst.comps && ins->dst.value + c < vcount; ++c)
               BITSET_SET(val_live, ins->dst.value + c);
         }
      }
   }

   while (work_top > 0) {
      const struct agx_apple9_vir_instr *ins = work[--work_top];
      if (!post_spill_only && ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
         continue;
      const unsigned cnt = post_spill_only ? agx_apple9_vir_nr_srcs(ins)
                                           : instr_src_count(p, def_ins, ins);
      for (unsigned s = 0; s < cnt; ++s) {
         uint32_t v = post_spill_only ? agx_apple9_vir_src(ins, s)
                                      : instr_src_val(ins, s);
         if (v == AGX_APPLE9_VREG_INVALID || v >= vcount || BITSET_TEST(val_live, v))
            continue;
         BITSET_SET(val_live, v);
         const struct agx_apple9_vir_instr *d = def_ins[v];
         if (d && !ins_live[d->index]) {
            ins_live[d->index] = true;
            work[work_top++] = d;
         }
      }
   }

   struct agx_apple9_vir_instr **to_remove = NULL;
   unsigned remove_count = 0;
   agx_apple9_foreach_block(p, blk) {
      if (post_spill_only && !blk->cfg_active)
         continue;
      agx_apple9_foreach_instr_in_block(blk, ins) {
         if (!ins_live[ins->index]) {
            if (!to_remove &&
                !(to_remove = ralloc_array(mem_ctx, struct agx_apple9_vir_instr *, n))) {
               ralloc_free(mem_ctx);
               return false;
            }
            to_remove[remove_count++] = ins;
            continue;
         }
         if (!post_spill_only && a9_dst_is_ssa(ins->dst)) {
            uint8_t dead_mask = 0;
            if (!ins->memory_volatile && !agx_apple9_vir_publishes(ins) &&
                !(ins->dst.value < vcount && BITSET_TEST(pub_defs, ins->dst.value))) {
               for (unsigned c = 0; c < ins->dst.comps && c < 8; ++c) {
                  if (ins->dst.value + c < vcount && !BITSET_TEST(val_live, ins->dst.value + c))
                     dead_mask |= (uint8_t)(1u << c);
               }
            }
            ins->dst.dead_mask = dead_mask;
         }
      }
   }

   if (remove_count > 0)
      agx_apple9_vir_remove_many(p, to_remove, remove_count);
   ralloc_free(mem_ctx);
   return true;
}

bool
apple9_ra_dce(struct agx_apple9_vir_program *p)
{
   return apple9_ra_dce_ex(p, false);
}

/* -------------------------------------------------------------------------
 * Shared bitset & per-instruction liveness step helpers
 * ------------------------------------------------------------------------- */

bool
apple9_ra_sparse_bitset_init_checked(struct u_sparse_bitset *s,
                                     unsigned num_bits, void *mem_ctx)
{
   u_sparse_bitset_init(s, num_bits, mem_ctx);
   return !(_u_sparse_bitset_is_small(s) && !s->vals);
}

bool
apple9_ra_sparse_bitset_set_checked(struct u_sparse_bitset *s, unsigned bit)
{
   if (_u_sparse_bitset_is_small(s)) {
      if (unlikely(!s->vals))
         return false;
      assert(bit < s->capacity);
      BITSET_SET(s->vals, bit);
      return true;
   }
   unsigned offset = bit & U_SPARSE_BITSET_OFFSET_MASK;
   struct u_sparse_bitset_node *node = _u_sparse_bitset_get_node(s, offset);
   if (!node) {
      node = rzalloc(s->mem_ctx, struct u_sparse_bitset_node);
      if (unlikely(!node))
         return false;
      node->offset = offset;
      rb_tree_insert(&s->tree, &node->node, _u_sparse_bitset_node_compare);
   }
   BITSET_SET(node->vals, bit & U_SPARSE_BITSET_BIT_INDEX_MASK);
   return true;
}

void
apple9_ra_flat_bitset_clear_instr_vals(const struct agx_apple9_vir_program *p,
                                       struct agx_apple9_vir_instr *const *defs,
                                       BITSET_WORD *bits,
                                       const struct agx_apple9_vir_instr *ins)
{
   if (a9_dst_is_ssa(ins->dst)) {
      for (unsigned c = 0; c < ins->dst.comps && ins->dst.value + c < p->value_count; ++c)
         BITSET_CLEAR(bits, ins->dst.value + c);
   }
   unsigned cnt = instr_src_count(p, defs, ins);
   for (unsigned s = 0; s < cnt; ++s) {
      uint32_t v = instr_src_val(ins, s);
      if (v < p->value_count)
         BITSET_CLEAR(bits, v);
   }
}

void
apple9_ra_flat_bitset_clear_block_vals(const struct agx_apple9_vir_program *p,
                                       struct agx_apple9_vir_instr *const *defs,
                                       BITSET_WORD *bits,
                                       struct u_sparse_bitset *live_out,
                                       struct agx_apple9_block *blk)
{
   U_SPARSE_BITSET_FOREACH_SET(live_out, v)
      BITSET_CLEAR(bits, v);
   agx_apple9_foreach_instr_in_block(blk, I)
      apple9_ra_flat_bitset_clear_instr_vals(p, defs, bits, I);
}

static inline unsigned
val_hweight(const struct agx_apple9_vir_program *p,
            const BITSET_WORD *is_half, uint32_t v)
{
   return (is_half && v < p->value_count && BITSET_TEST(is_half, v)) ? 1u : 2u;
}

unsigned
apple9_ra_liveness_step_instr(const struct agx_apple9_vir_program *p,
                              struct agx_apple9_vir_instr *const *defs,
                              const BITSET_WORD *pub_defs,
                              const BITSET_WORD *is_half, BITSET_WORD *live,
                              struct agx_apple9_vir_instr *ins,
                              bool update_kill_mask, unsigned *cur_live_hregs)
{
   if (ins->op == AGX_APPLE9_VIR_PHI ||
       ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
      if (update_kill_mask)
         clear_src_kills(ins);
      return 0;
   }

   unsigned unlive_hdefs = 0;
   if (a9_dst_is_ssa(ins->dst)) {
      for (unsigned c = 0; c < ins->dst.comps; ++c) {
         uint32_t d = ins->dst.value + c;
         if (!is_valid_gpr(p, pub_defs, d))
            continue;
         unsigned hw = val_hweight(p, is_half, d);
         if (BITSET_TEST(live, d)) {
            BITSET_CLEAR(live, d);
            if (cur_live_hregs)
               *cur_live_hregs -= hw;
         } else if (c >= 8 || !(ins->dst.dead_mask & (1u << c))) {
            unlive_hdefs += hw;
         }
      }
   }

   const unsigned cnt = instr_src_count(p, defs, ins);
   if (update_kill_mask) {
      if (ins->op == AGX_APPLE9_VIR_SPLIT) {
         bool any_valid = false, any_live = false;
         for (unsigned c = 0; c < cnt; ++c) {
            uint32_t v = instr_src_val(ins, c);
            if (is_valid_gpr(p, pub_defs, v)) {
               any_valid = true;
               any_live |= BITSET_TEST(live, v);
            }
         }
         clear_src_kills(ins);
         if (any_valid && !any_live && ins->nr_srcs > 0)
            a9_src_ptr(ins, 0)->kill = 1;
      } else {
         for (unsigned s = 0; s < cnt; ++s) {
            uint32_t v = agx_apple9_vir_src(ins, s);
            a9_src_ptr(ins, s)->kill =
               (is_valid_gpr(p, pub_defs, v) && !BITSET_TEST(live, v)) ? 1u : 0u;
         }
      }
   }
   for (unsigned s = 0; s < cnt; ++s) {
      uint32_t v = instr_src_val(ins, s);
      if (is_valid_gpr(p, pub_defs, v) && !BITSET_TEST(live, v)) {
         BITSET_SET(live, v);
         if (cur_live_hregs)
            *cur_live_hregs += val_hweight(p, is_half, v);
      }
   }
   return unlive_hdefs;
}

/* -------------------------------------------------------------------------
 * Unified compact cross-block CFG liveness engine
 * ------------------------------------------------------------------------- */

struct live_ctx {
   const struct agx_apple9_vir_program *p;
   const struct apple9_ra_liveness_config *cfg;
   struct agx_apple9_vir_instr *const *defs;
   const BITSET_WORD *pub_defs;
};

struct blk_ud_slice {
   uint32_t use_off, use_cnt, def_off, def_cnt;
};

static inline bool
push_u32(struct util_dynarray *buf, uint32_t v)
{
   uint32_t *slot = util_dynarray_grow(buf, uint32_t, 1);
   if (unlikely(!slot))
      return false;
   *slot = v;
   return true;
}

static inline bool
liveness_val_tracked(const struct live_ctx *ctx, uint32_t v)
{
   if (ctx->cfg->mode == APPLE9_RA_LIVENESS_MEM)
      return v < ctx->p->value_count && ctx->cfg->mem_nodes[v] != UINT32_MAX;
   return is_valid_gpr(ctx->p, ctx->pub_defs, v) &&
          !(ctx->cfg->mode == APPLE9_RA_LIVENESS_SPILL && ctx->cfg->skip_mem &&
            apple9_ra_value_is_mem(ctx->cfg->spill_state, v));
}

static inline bool
liveness_skip_instr(enum apple9_ra_liveness_mode mode,
                    const struct agx_apple9_vir_instr *I)
{
   if (I->op == AGX_APPLE9_VIR_PHI)
      return true;
   if (mode == APPLE9_RA_LIVENESS_VALIDATE)
      return a9_instr_is_phys_op(I) || I->op == AGX_APPLE9_VIR_SWAP ||
             I->op == AGX_APPLE9_VIR_SPILL_LOAD ||
             I->op == AGX_APPLE9_VIR_SPILL_STORE;
   return mode != APPLE9_RA_LIVENESS_MEM &&
          I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT;
}

static unsigned
liveness_instr_defs(const struct live_ctx *ctx,
                    const struct agx_apple9_vir_instr *ins, uint32_t out[16])
{
   const enum apple9_ra_liveness_mode mode = ctx->cfg->mode;
   if (!a9_dst_is_ssa(ins->dst))
      return 0;
   if (mode == APPLE9_RA_LIVENESS_MEM) {
      if (!liveness_val_tracked(ctx, ins->dst.value))
         return 0;
      out[0] = ins->dst.value;
      return 1;
   }

   const unsigned comps =
      (mode == APPLE9_RA_LIVENESS_VALIDATE && ins->dst.comps == 0) ? 1u : ins->dst.comps;
   if (comps == 0)
      return 0;
   if (mode == APPLE9_RA_LIVENESS_SPILL) {
      if (!is_valid_gpr(ctx->p, ctx->pub_defs, ins->dst.value))
         return 0;
      if (ins->op != AGX_APPLE9_VIR_SPLIT &&
          (comps <= 1 || !BITSET_TEST(ctx->cfg->direct_lanes, ins->dst.value))) {
         out[0] = ins->dst.value;
         return 1;
      }
   }

   unsigned count = 0;
   for (unsigned c = 0; c < comps && count < 16; ++c) {
      if (mode != APPLE9_RA_LIVENESS_GPR && ins->op == AGX_APPLE9_VIR_SPLIT &&
          c < 8 && (ins->dst.dead_mask & (1u << c)))
         continue;
      if (is_valid_gpr(ctx->p, ctx->pub_defs, ins->dst.value + c))
         out[count++] = ins->dst.value + c;
   }
   return count;
}

static inline bool
record_use(const struct live_ctx *ctx, BITSET_WORD *work_live,
           struct util_dynarray *all_uses, uint32_t v)
{
   if (!liveness_val_tracked(ctx, v) || BITSET_TEST(work_live, v))
      return true;
   BITSET_SET(work_live, v);
   return push_u32(all_uses, v);
}

static bool
record_instr_uses(const struct live_ctx *ctx, const struct agx_apple9_vir_instr *I,
                  BITSET_WORD *work_live, struct util_dynarray *all_uses)
{
   if (I->op == AGX_APPLE9_VIR_SPLIT &&
       ctx->cfg->mode == APPLE9_RA_LIVENESS_VALIDATE) {
      unsigned comps = (I->dst.kind == A9_LOC_NONE) ? 0u
                       : (I->dst.comps ? I->dst.comps : 1u);
      for (unsigned c = 0; I->nr_srcs >= 1 && c < comps; ++c) {
         if (c < 8 && (I->dst.dead_mask & (1u << c)))
            continue;
         uint32_t v = I->nr_srcs == comps ? agx_apple9_vir_src(I, c)
                                          : (agx_apple9_vir_src(I, 0) + c);
         if (unlikely(!record_use(ctx, work_live, all_uses, v)))
            return false;
      }
      return true;
   }

   const bool use_split = (ctx->cfg->mode == APPLE9_RA_LIVENESS_GPR);
   const unsigned cnt = use_split ? instr_src_count(ctx->p, ctx->defs, I)
                                  : agx_apple9_vir_nr_srcs(I);
   for (unsigned s = 0; s < cnt; ++s) {
      uint32_t v = use_split ? instr_src_val(I, s) : agx_apple9_vir_src(I, s);
      if (unlikely(!record_use(ctx, work_live, all_uses, v)))
         return false;
   }
   return true;
}

static inline void
compute_compact_live_in(BITSET_WORD *cur_in, const BITSET_WORD *lo,
                        size_t cross_bytes, const struct blk_ud_slice *sl,
                        const uint32_t *def_arr, const uint32_t *use_arr)
{
   memcpy(cur_in, lo, cross_bytes);
   for (uint32_t k = 0; k < sl->def_cnt; ++k)
      BITSET_CLEAR(cur_in, def_arr[sl->def_off + k]);
   for (uint32_t k = 0; k < sl->use_cnt; ++k)
      BITSET_SET(cur_in, use_arr[sl->use_off + k]);
}

static bool
sparse_merge_checked(struct u_sparse_bitset *dst, struct u_sparse_bitset *src,
                     bool *changed_out)
{
   bool changed = false;
   if (_u_sparse_bitset_is_small(src)) {
      changed = _u_bitset_merge(dst->vals, src->vals, BITSET_WORDS(src->capacity));
      if (changed_out)
         *changed_out |= changed;
      return true;
   }
   rb_tree_foreach(struct u_sparse_bitset_node, node, &src->tree, node) {
      if (BITSET_IS_EMPTY(node->vals))
         continue;
      struct u_sparse_bitset_node *dn = _u_sparse_bitset_get_node(dst, node->offset);
      if (!dn) {
         dn = rzalloc(dst->mem_ctx, struct u_sparse_bitset_node);
         if (unlikely(!dn))
            return false;
         dn->offset = node->offset;
         rb_tree_insert(&dst->tree, &dn->node, _u_sparse_bitset_node_compare);
      }
      changed |= _u_bitset_merge(dn->vals, node->vals, ARRAY_SIZE(node->vals));
   }
   if (changed_out)
      *changed_out |= changed;
   return true;
}

static bool
compute_sparse_live_in(struct u_sparse_bitset *cur_in,
                       struct u_sparse_bitset *lo,
                       const struct blk_ud_slice *sl,
                       const uint32_t *def_arr, const uint32_t *use_arr)
{
   u_sparse_bitset_clear_all(cur_in);
   if (unlikely(!sparse_merge_checked(cur_in, lo, NULL)))
      return false;
   for (uint32_t k = 0; k < sl->def_cnt; ++k)
      u_sparse_bitset_clear(cur_in, def_arr[sl->def_off + k]);
   for (uint32_t k = 0; k < sl->use_cnt; ++k) {
      if (unlikely(!apple9_ra_sparse_bitset_set_checked(cur_in, use_arr[sl->use_off + k])))
         return false;
   }
   return true;
}

static bool
collect_compact_vregs(const BITSET_WORD *dense, struct u_sparse_bitset *sparse,
                      unsigned cross_count, const uint32_t *compact_to_vreg,
                      struct util_dynarray *out)
{
   util_dynarray_clear(out);
   unsigned cid;
   if (sparse) {
      U_SPARSE_BITSET_FOREACH_SET(sparse, cid) {
         if (unlikely(!push_u32(out, compact_to_vreg[cid])))
            return false;
      }
   } else {
      BITSET_FOREACH_SET(cid, dense, cross_count) {
         if (unlikely(!push_u32(out, compact_to_vreg[cid])))
            return false;
      }
   }
   return true;
}

bool
apple9_ra_liveness_run(struct agx_apple9_vir_program *p,
                       const struct apple9_ra_liveness_config *cfg)
{
   if (!p || !cfg)
      return false;

   const enum apple9_ra_liveness_mode mode = cfg->mode;
   if (mode == APPLE9_RA_LIVENESS_MEM &&
       (!cfg->mem_nodes || !cfg->flat_live_out || !cfg->flat_live_words))
      return false;

   struct apple9_ra_liveness_info *info =
      (mode == APPLE9_RA_LIVENESS_GPR) ? cfg->gpr_out : NULL;
   if (info)
      apple9_ra_liveness_init(info);
   if (mode == APPLE9_RA_LIVENESS_GPR && p->num_cfg_blocks == 0 && p->blocks &&
       !agx_apple9_vir_build_logical_cfg(p))
      return false;

   const unsigned num_blocks = cfg->num_blocks ? cfg->num_blocks : p->num_cfg_blocks;
   if (num_blocks == 0) {
      if (mode == APPLE9_RA_LIVENESS_GPR)
         p->peak_live_gprs = 0;
      return true;
   }

   const unsigned vcount = p->value_count;
   const size_t max_blk_elem =
      MAX2(sizeof(struct u_sparse_bitset), sizeof(struct blk_ud_slice));
   if (vcount > UINT32_MAX - BITSET_WORDBITS ||
       MAX2(vcount, 1u) > (SIZE_MAX / 2) / sizeof(struct agx_apple9_vir_instr *) ||
       num_blocks > (SIZE_MAX / 2) / max_blk_elem)
      return false;

   const size_t live_words =
      (mode != APPLE9_RA_LIVENESS_MEM && cfg->flat_live_words)
         ? (size_t)cfg->flat_live_words : BITSET_WORDS(MAX2(vcount, 1u));
   if (live_words > (SIZE_MAX / 2) / sizeof(BITSET_WORD))
      return false;
   void *scratch_ctx = ralloc_context(NULL);
   if (!scratch_ctx)
      return false;

   void *mem_ctx = info ? ralloc_context(NULL) : NULL;
   if (info) {
      info->mem_ctx = mem_ctx;
      info->num_cfg_blocks = num_blocks;
      info->value_count = vcount;
      if (!mem_ctx ||
          !(info->live_in = rzalloc_array(mem_ctx, struct u_sparse_bitset, num_blocks)) ||
          !(info->live_out = rzalloc_array(mem_ctx, struct u_sparse_bitset, num_blocks)) ||
          !(info->block_peak_gprs = rzalloc_array(mem_ctx, unsigned, num_blocks)))
         goto fail;
   }

   struct agx_apple9_block **cfg_blocks =
      cfg->cfg_blocks ? (struct agx_apple9_block **)cfg->cfg_blocks
                      : rzalloc_array(scratch_ctx, struct agx_apple9_block *, num_blocks);
   struct agx_apple9_vir_instr **defs = NULL;
   BITSET_WORD *owned_pub = NULL;
   BITSET_WORD *work_live = rzalloc_array(scratch_ctx, BITSET_WORD, live_words);
   BITSET_WORD *cross_mask = rzalloc_array(scratch_ctx, BITSET_WORD, live_words);
   struct blk_ud_slice *slices =
      rzalloc_array(scratch_ctx, struct blk_ud_slice, num_blocks);
   if (!cfg_blocks || !work_live || !cross_mask || !slices)
      goto fail;

   if (mode == APPLE9_RA_LIVENESS_GPR &&
       !apple9_ra_build_defs_and_pub_mask(p, scratch_ctx, &defs, &owned_pub))
      goto fail;

   const struct live_ctx ctx = {
      .p = p, .cfg = cfg, .defs = defs,
      .pub_defs = owned_pub ? owned_pub : cfg->pub_defs,
   };

   if (!cfg->cfg_blocks) {
      agx_apple9_foreach_block(p, blk) {
         if (!blk->cfg_active) {
            if (mode == APPLE9_RA_LIVENESS_GPR)
               agx_apple9_foreach_instr_in_block(blk, I) clear_src_kills(I);
            continue;
         }
         assert(blk->cfg_index < num_blocks);
         cfg_blocks[blk->cfg_index] = blk;
      }
   }

   if (mode == APPLE9_RA_LIVENESS_SPILL) {
      for (unsigned bi = 0; bi < num_blocks; ++bi) {
         struct agx_apple9_block *b = cfg_blocks[bi];
         if (b->live_words < live_words || !b->live_in || !b->live_out) {
            BITSET_WORD *ni = calloc(live_words, sizeof(BITSET_WORD));
            BITSET_WORD *no = calloc(live_words, sizeof(BITSET_WORD));
            if (!ni || !no) {
               free(ni);
               free(no);
               goto fail;
            }
            free(b->live_in);
            free(b->live_out);
            b->live_in = ni;
            b->live_out = no;
            b->live_words = live_words;
         } else {
            memset(b->live_in, 0, live_words * sizeof(BITSET_WORD));
            memset(b->live_out, 0, live_words * sizeof(BITSET_WORD));
         }
      }
   }

   /* Pass 1: Backward walk per block for upward-exposed uses, defs, and
    * compact cross-block value mask. */
   struct util_dynarray all_uses, all_defs;
   util_dynarray_init(&all_uses, scratch_ctx);
   util_dynarray_init(&all_defs, scratch_ctx);

   for (unsigned b = 0; b < num_blocks; ++b) {
      struct agx_apple9_block *blk = cfg_blocks[b];
      if (!blk)
         continue;
      if (info && unlikely(!apple9_ra_sparse_bitset_init_checked(&info->live_in[b], vcount, mem_ctx) ||
                           !apple9_ra_sparse_bitset_init_checked(&info->live_out[b], vcount, mem_ctx)))
         goto fail;

      slices[b].def_off = util_dynarray_num_elements(&all_defs, uint32_t);
      slices[b].use_off = util_dynarray_num_elements(&all_uses, uint32_t);

      for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(blk);
           I; I = agx_apple9_instr_prev(I)) {
         if (liveness_skip_instr(mode, I))
            continue;
         uint32_t dests[16];
         unsigned nd = liveness_instr_defs(&ctx, I, dests);
         for (unsigned d = 0; d < nd; ++d) {
            BITSET_CLEAR(work_live, dests[d]);
            if (unlikely(!push_u32(&all_defs, dests[d])))
               goto fail;
         }
         if (unlikely(!record_instr_uses(&ctx, I, work_live, &all_uses)))
            goto fail;
      }

      uint32_t *uarr = util_dynarray_begin(&all_uses);
      uint32_t u_end = util_dynarray_num_elements(&all_uses, uint32_t);
      uint32_t u_w = slices[b].use_off;
      for (uint32_t r = slices[b].use_off; r < u_end; ++r) {
         if (BITSET_TEST(work_live, uarr[r])) {
            BITSET_CLEAR(work_live, uarr[r]);
            BITSET_SET(cross_mask, uarr[r]);
            uarr[u_w++] = uarr[r];
         }
      }
      all_uses.size = (size_t)u_w * sizeof(uint32_t);
      slices[b].use_cnt = u_w - slices[b].use_off;
      slices[b].def_cnt = util_dynarray_num_elements(&all_defs, uint32_t) - slices[b].def_off;

      agx_apple9_foreach_phi(blk, phi) {
         for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(phi); ++s) {
            uint32_t v = agx_apple9_vir_src(phi, s);
            if (liveness_val_tracked(&ctx, v))
               BITSET_SET(cross_mask, v);
         }
      }
   }

   unsigned cross_count = 0;
   for (size_t w = 0; w < live_words; ++w)
      cross_count += util_bitcount(cross_mask[w]);

   /* Compact cross-block renumbering keeps bitset memory tiny on large shaders;
    * fall back to u_sparse_bitset when the compact matrix exceeds 8 MiB. */
   const size_t cross_words = BITSET_WORDS(MAX2(cross_count, 1u));
   const size_t cross_bytes = cross_words * sizeof(BITSET_WORD);
   const bool use_sparse =
      (uint64_t)num_blocks * cross_words > (8u * 1024u * 1024u) / sizeof(BITSET_WORD);

   uint32_t *vreg_to_compact = ralloc_array(scratch_ctx, uint32_t, MAX2(vcount, 1u));
   uint32_t *compact_to_vreg = ralloc_array(scratch_ctx, uint32_t, MAX2(cross_count, 1u));
   BITSET_WORD *live_out_flat = NULL, *cur_in = NULL;
   struct u_sparse_bitset *live_out_sparse = NULL;
   struct u_sparse_bitset cur_in_sparse = { 0 };
   if (!vreg_to_compact || !compact_to_vreg)
      goto fail;
   if (use_sparse) {
      live_out_sparse = rzalloc_array(scratch_ctx, struct u_sparse_bitset, num_blocks);
      if (!live_out_sparse ||
          !apple9_ra_sparse_bitset_init_checked(&cur_in_sparse, MAX2(cross_count, 1u), scratch_ctx))
         goto fail;
      for (unsigned b = 0; b < num_blocks; ++b) {
         if (unlikely(!apple9_ra_sparse_bitset_init_checked(&live_out_sparse[b],
                                                            MAX2(cross_count, 1u), scratch_ctx)))
            goto fail;
      }
   } else {
      live_out_flat = rzalloc_size(scratch_ctx, (size_t)num_blocks * cross_bytes);
      cur_in = ralloc_size(scratch_ctx, cross_bytes);
      if (!live_out_flat || !cur_in)
         goto fail;
   }
   memset(vreg_to_compact, 0xff, MAX2(vcount, 1u) * sizeof(uint32_t));

   unsigned cid_next = 0, v;
   BITSET_FOREACH_SET(v, cross_mask, vcount) {
      vreg_to_compact[v] = cid_next;
      compact_to_vreg[cid_next++] = v;
   }
   assert(cid_next == cross_count);

   uint32_t *use_arr = util_dynarray_begin(&all_uses);
   uint32_t *def_arr = util_dynarray_begin(&all_defs);
   for (unsigned b = 0; b < num_blocks; ++b) {
      for (uint32_t k = 0; k < slices[b].use_cnt; ++k)
         use_arr[slices[b].use_off + k] = vreg_to_compact[use_arr[slices[b].use_off + k]];
      uint32_t d_off = slices[b].def_off, kept = 0;
      for (uint32_t k = 0; k < slices[b].def_cnt; ++k) {
         uint32_t cid = vreg_to_compact[def_arr[d_off + k]];
         if (cid != UINT32_MAX)
            def_arr[d_off + kept++] = cid;
      }
      slices[b].def_cnt = kept;
   }

   /* Pass 2: Backwards-may dataflow fixed point over compact live_out rows. */
   u_worklist worklist;
   u_worklist_init(&worklist, num_blocks, scratch_ctx);
   if (unlikely(!worklist.present || !worklist.entries)) {
      u_worklist_fini(&worklist);
      goto fail;
   }
   for (unsigned b = 0; b < num_blocks; ++b) {
      if (cfg_blocks[b])
         u_worklist_push_head(&worklist, cfg_blocks[b], cfg_index);
   }

   while (!u_worklist_is_empty(&worklist)) {
      struct agx_apple9_block *blk =
         u_worklist_pop_head(&worklist, struct agx_apple9_block, cfg_index);
      const unsigned b = blk->cfg_index;

      if (use_sparse) {
         if (unlikely(!compute_sparse_live_in(&cur_in_sparse, &live_out_sparse[b],
                                              &slices[b], def_arr, use_arr))) {
            u_worklist_fini(&worklist);
            goto fail;
         }
         agx_apple9_foreach_phi(blk, phi) {
            if (a9_dst_valid(phi->dst) && liveness_val_tracked(&ctx, phi->dst.value) &&
                vreg_to_compact[phi->dst.value] != UINT32_MAX)
               u_sparse_bitset_clear(&cur_in_sparse, vreg_to_compact[phi->dst.value]);
         }
      } else {
         compute_compact_live_in(cur_in, live_out_flat + (size_t)b * cross_words,
                                 cross_bytes, &slices[b], def_arr, use_arr);
         agx_apple9_foreach_phi(blk, phi) {
            if (a9_dst_valid(phi->dst) && liveness_val_tracked(&ctx, phi->dst.value) &&
                vreg_to_compact[phi->dst.value] != UINT32_MAX)
               BITSET_CLEAR(cur_in, vreg_to_compact[phi->dst.value]);
         }
      }

      for (unsigned p_idx = 0; p_idx < blk->num_cfg_preds; ++p_idx) {
         struct agx_apple9_block *pred = blk->cfg_preds[p_idx];
         if (!pred || !pred->cfg_active)
            continue;
         bool changed = false;
         if (use_sparse) {
            struct u_sparse_bitset *pred_lo = &live_out_sparse[pred->cfg_index];
            if (unlikely(!sparse_merge_checked(pred_lo, &cur_in_sparse, &changed))) {
               u_worklist_fini(&worklist);
               goto fail;
            }
            agx_apple9_foreach_phi(blk, phi) {
               if (p_idx >= agx_apple9_vir_nr_srcs(phi))
                  continue;
               uint32_t pv = agx_apple9_vir_src(phi, p_idx);
               if (liveness_val_tracked(&ctx, pv)) {
                  uint32_t cid = vreg_to_compact[pv];
                  if (!u_sparse_bitset_test(pred_lo, cid)) {
                     if (unlikely(!apple9_ra_sparse_bitset_set_checked(pred_lo, cid))) {
                        u_worklist_fini(&worklist);
                        goto fail;
                     }
                     changed = true;
                  }
               }
            }
         } else {
            BITSET_WORD *pred_lo = live_out_flat + (size_t)pred->cfg_index * cross_words;
            changed = _u_bitset_merge(pred_lo, cur_in, (unsigned)cross_words);
            agx_apple9_foreach_phi(blk, phi) {
               if (p_idx >= agx_apple9_vir_nr_srcs(phi))
                  continue;
               uint32_t pv = agx_apple9_vir_src(phi, p_idx);
               if (liveness_val_tracked(&ctx, pv)) {
                  uint32_t cid = vreg_to_compact[pv];
                  if (!BITSET_TEST(pred_lo, cid)) {
                     BITSET_SET(pred_lo, cid);
                     changed = true;
                  }
               }
            }
         }
         if (changed)
            u_worklist_push_tail(&worklist, pred, cfg_index);
      }
   }
   u_worklist_fini(&worklist);

   /* Pass 3: Unpack converged sets and optionally compute kills & GPR peak. */
   const BITSET_WORD *is_half = NULL;
   if (mode == APPLE9_RA_LIVENESS_GPR) {
      is_half = cfg->is_half;
      if (!is_half && vcount > 0 && p->arch == AGX_ARCH_APPLE9) {
         BITSET_WORD *local_half = BITSET_RZALLOC(scratch_ctx, vcount);
         if (!local_half)
            goto fail;
         apple9_ra_compute_half_values(p, local_half);
         is_half = local_half;
      }
   }

   struct util_dynarray lo_vregs, in_vregs;
   util_dynarray_init(&lo_vregs, scratch_ctx);
   util_dynarray_init(&in_vregs, scratch_ctx);
   unsigned global_peak = 0;
   for (unsigned b = 0; b < num_blocks; ++b) {
      struct agx_apple9_block *blk = cfg_blocks[b];
      if (!blk)
         continue;

      const BITSET_WORD *lo_dense = use_sparse ? NULL : live_out_flat + (size_t)b * cross_words;
      struct u_sparse_bitset *lo_sparse = use_sparse ? &live_out_sparse[b] : NULL;
      if (unlikely(!collect_compact_vregs(lo_dense, lo_sparse, cross_count,
                                          compact_to_vreg, &lo_vregs)))
         goto fail;
      const uint32_t *lo_arr = util_dynarray_begin(&lo_vregs);
      const unsigned lo_cnt = util_dynarray_num_elements(&lo_vregs, uint32_t);

      if (mode == APPLE9_RA_LIVENESS_MEM) {
         BITSET_WORD *dst_out = cfg->flat_live_out + (size_t)b * cfg->flat_live_words;
         memset(dst_out, 0, cfg->flat_live_words * sizeof(BITSET_WORD));
         for (unsigned i = 0; i < lo_cnt; ++i)
            BITSET_SET(dst_out, cfg->mem_nodes[lo_arr[i]]);
         continue;
      }

      if (use_sparse) {
         if (unlikely(!compute_sparse_live_in(&cur_in_sparse, lo_sparse,
                                              &slices[b], def_arr, use_arr) ||
                      !collect_compact_vregs(NULL, &cur_in_sparse, cross_count,
                                             compact_to_vreg, &in_vregs)))
            goto fail;
      } else {
         compute_compact_live_in(cur_in, lo_dense, cross_bytes, &slices[b], def_arr, use_arr);
         if (unlikely(!collect_compact_vregs(cur_in, NULL, cross_count,
                                             compact_to_vreg, &in_vregs)))
            goto fail;
      }
      const uint32_t *in_arr = util_dynarray_begin(&in_vregs);
      const unsigned in_cnt = util_dynarray_num_elements(&in_vregs, uint32_t);

      if (mode == APPLE9_RA_LIVENESS_GPR) {
         unsigned cur_h = 0;
         if (info) {
            for (unsigned i = 0; i < in_cnt; ++i) {
               if (unlikely(!apple9_ra_sparse_bitset_set_checked(&info->live_in[b], in_arr[i])))
                  goto fail;
            }
         }
         for (unsigned i = 0; i < lo_cnt; ++i) {
            uint32_t lv = lo_arr[i];
            if (info && unlikely(!apple9_ra_sparse_bitset_set_checked(&info->live_out[b], lv)))
               goto fail;
            BITSET_SET(work_live, lv);
            cur_h += val_hweight(p, is_half, lv);
         }

         unsigned block_peak_h = cur_h;
         for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(blk);
              I; I = agx_apple9_instr_prev(I)) {
            if (I->op == AGX_APPLE9_VIR_PHI) {
               clear_src_kills(I);
               continue;
            }
            unsigned cur_after_h = cur_h;
            unsigned unlive_h = apple9_ra_liveness_step_instr(
               p, defs, ctx.pub_defs, is_half, work_live, I, true, &cur_h);
            block_peak_h = MAX3(block_peak_h, cur_after_h + unlive_h, cur_h);
         }

         for (unsigned i = 0; i < in_cnt; ++i)
            BITSET_CLEAR(work_live, in_arr[i]);
         unsigned block_peak = (block_peak_h + 1u) / 2u;
         blk->peak_live_gprs = block_peak;
         if (info)
            info->block_peak_gprs[b] = block_peak;
         global_peak = MAX2(global_peak, block_peak);
         continue;
      }

      BITSET_WORD *dst_in = (mode == APPLE9_RA_LIVENESS_SPILL)
                               ? blk->live_in : cfg->flat_live_in + (size_t)b * live_words;
      BITSET_WORD *dst_out = (mode == APPLE9_RA_LIVENESS_SPILL)
                                ? blk->live_out : cfg->flat_live_out + (size_t)b * live_words;
      for (unsigned i = 0; i < in_cnt; ++i)
         BITSET_SET(dst_in, in_arr[i]);
      for (unsigned i = 0; i < lo_cnt; ++i) {
         uint32_t lv = lo_arr[i];
         BITSET_SET(dst_out, lv);
         if (cfg->set_kills)
            BITSET_SET(work_live, lv);
      }

      if (cfg->set_kills) {
         for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(blk);
              I; I = agx_apple9_instr_prev(I)) {
            if (I->op == AGX_APPLE9_VIR_PHI) {
               clear_src_kills(I);
               continue;
            }
            if (I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
               continue;
            uint32_t dests[16];
            unsigned nd = liveness_instr_defs(&ctx, I, dests);
            for (unsigned d = 0; d < nd; ++d)
               BITSET_CLEAR(work_live, dests[d]);
            clear_src_kills(I);
            for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
               uint32_t sv = agx_apple9_vir_src(I, s);
               if (liveness_val_tracked(&ctx, sv)) {
                  agx_apple9_vir_set_src_killed(I, s, !BITSET_TEST(work_live, sv));
                  BITSET_SET(work_live, sv);
               }
            }
         }
         for (unsigned i = 0; i < in_cnt; ++i)
            BITSET_CLEAR(work_live, in_arr[i]);
      }
   }

   if (mode == APPLE9_RA_LIVENESS_GPR) {
      if (info)
         info->peak_live_gprs = global_peak;
      p->peak_live_gprs = global_peak;
   }
   ralloc_free(scratch_ctx);
   return true;

fail:
   ralloc_free(scratch_ctx);
   if (info)
      apple9_ra_liveness_finish(info);
   return false;
}

bool
apple9_ra_liveness(struct agx_apple9_vir_program *p,
                   struct apple9_ra_liveness_info *out)
{
   const struct apple9_ra_liveness_config cfg = {
      .mode = APPLE9_RA_LIVENESS_GPR, .set_kills = true, .gpr_out = out,
   };
   return apple9_ra_liveness_run(p, &cfg);
}

static bool
apple9_ra_def_supports_half(const struct agx_apple9_vir_instr *ins)
{
   if (!a9_dst_is_ssa(ins->dst) || ins->dst.comps != 1)
      return false;

   switch (ins->op) {
   case AGX_APPLE9_VIR_PHI:
   case AGX_APPLE9_VIR_MOV:
   case AGX_APPLE9_VIR_HADD:
   case AGX_APPLE9_VIR_HSUB:
   case AGX_APPLE9_VIR_HMUL:
   case AGX_APPLE9_VIR_HMUL_MIXED:
   case AGX_APPLE9_VIR_HFMA:
   case AGX_APPLE9_VIR_HMIN:
   case AGX_APPLE9_VIR_HMAX:
   case AGX_APPLE9_VIR_HRCP:
   case AGX_APPLE9_VIR_HRSQ:
   case AGX_APPLE9_VIR_HEXP2:
   case AGX_APPLE9_VIR_HLOG2:
   case AGX_APPLE9_VIR_HFLOOR:
   case AGX_APPLE9_VIR_HCEIL:
   case AGX_APPLE9_VIR_HTRUNC:
   case AGX_APPLE9_VIR_HROUND_EVEN:
   case AGX_APPLE9_VIR_U2F16:
   case AGX_APPLE9_VIR_I2F16:
   case AGX_APPLE9_VIR_U16_2F16:
   case AGX_APPLE9_VIR_I16_2F16:
   case AGX_APPLE9_VIR_F2I16:
   case AGX_APPLE9_VIR_F2U16:
      return true;
   case AGX_APPLE9_VIR_FSAT:
      return ins->half_op && ins->nr_srcs >= 1 &&
             !ins->srcs[0].abs && !ins->srcs[0].neg;
   case AGX_APPLE9_VIR_HALF_CONV:
      return !(ins->immediate & (AGX_APPLE9_HALF_CONV_WIDEN |
                                 AGX_APPLE9_HALF_CONV_DST_HI));
   case AGX_APPLE9_VIR_GET_SR:
      return ins->u.sr.is_16bit && ins->immediate <= 0xffu;
   case AGX_APPLE9_VIR_IMM:
      return ins->immediate <= 0xffffu;
   case AGX_APPLE9_VIR_SELECT:
      return ins->dst.half &&
             !(ins->select_float_immediates &&
               (ins->srcs[2].kind == A9_LOC_IMM ||
                ins->srcs[3].kind == A9_LOC_IMM));
   case AGX_APPLE9_VIR_IADD:
   case AGX_APPLE9_VIR_ISUB:
      return ins->dst.half && !ins->saturate && !ins->immediate;
   case AGX_APPLE9_VIR_IAND:
   case AGX_APPLE9_VIR_IANDN:
   case AGX_APPLE9_VIR_IOR:
   case AGX_APPLE9_VIR_IXOR:
      return ins->dst.half && !a9_dst_is_pub(ins->dst) && ins->nr_srcs == 2 &&
             ins->srcs[0].kind != A9_LOC_UNIFORM &&
             ins->srcs[1].kind != A9_LOC_UNIFORM;
   case AGX_APPLE9_VIR_DEVICE_LOAD:
   case AGX_APPLE9_VIR_SHARED_LOAD: {
      const unsigned mem_comps =
         ins->u.mem.components ? ins->u.mem.components : ins->dst.comps;
      return ins->u.mem.bits == 16 && mem_comps == 1;
   }
   default:
      return false;
   }
}

static bool
apple9_ra_src_supports_half(const struct agx_apple9_vir_instr *ins, unsigned s)
{
   struct a9_src src = a9_src_at(ins, s);
   if (src.hi)
      return false;

   switch (ins->op) {
   case AGX_APPLE9_VIR_PACK_2X16:
      return s < 2;
   case AGX_APPLE9_VIR_HADD:
   case AGX_APPLE9_VIR_HSUB:
   case AGX_APPLE9_VIR_HMUL:
   case AGX_APPLE9_VIR_HFMA:
   case AGX_APPLE9_VIR_HMIN:
   case AGX_APPLE9_VIR_HMAX:
      return true;
   case AGX_APPLE9_VIR_HMUL_MIXED:
      return s == 1;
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
      return s == 0;
   case AGX_APPLE9_VIR_FSAT:
      return s == 0 && ins->half_op && !src.abs && !src.neg;
   case AGX_APPLE9_VIR_U16_2F16:
   case AGX_APPLE9_VIR_I16_2F16:
      return s == 0;
   case AGX_APPLE9_VIR_UNPACK_HALF:
      return s == 0 && ins->immediate == 0;
   case AGX_APPLE9_VIR_HALF_CONV:
      return s == 0 && (ins->immediate & AGX_APPLE9_HALF_CONV_WIDEN) &&
             !(ins->immediate & (AGX_APPLE9_HALF_CONV_BFLOAT |
                                 AGX_APPLE9_HALF_CONV_SRC_HI));
   case AGX_APPLE9_VIR_PREDICATE_COMPARE:
      return s < 2 && ins->half_op;
   case AGX_APPLE9_VIR_SELECT:
      if (s < 2)
         return ins->half_op && !src.abs && !src.neg;
      if (s < 4)
         return ins->dst.half;
      return false;
   case AGX_APPLE9_VIR_IAND:
   case AGX_APPLE9_VIR_IANDN:
   case AGX_APPLE9_VIR_IOR:
   case AGX_APPLE9_VIR_IXOR:
      return s < 2 && ins->dst.half && !a9_dst_is_pub(ins->dst) &&
             ins->nr_srcs == 2 && ins->srcs[0].kind != A9_LOC_UNIFORM &&
             ins->srcs[1].kind != A9_LOC_UNIFORM;
   case AGX_APPLE9_VIR_IADD:
   case AGX_APPLE9_VIR_ISUB:
      return s < 2 && !ins->saturate && !ins->immediate &&
             (ins->dst.half || src.half);
   case AGX_APPLE9_VIR_IMAD:
      return s < 3 && !ins->saturate && !ins->immediate && src.half &&
             (s == 0 || !src.sext);
   case AGX_APPLE9_VIR_FMA:
      return s < 3 && src.half && !src.sext;
   case AGX_APPLE9_VIR_FADD:
   case AGX_APPLE9_VIR_FSUB:
   case AGX_APPLE9_VIR_FMUL:
      return s < 2 && !a9_dst_is_pub(ins->dst) && src.half && !src.sext;
   case AGX_APPLE9_VIR_DEVICE_STORE:
   case AGX_APPLE9_VIR_SHARED_STORE:
      return s == 0 && ins->u.mem.bits == 16 && ins->u.mem.components == 1;
   case AGX_APPLE9_VIR_LOCAL_STORE:
      return s == 0 && ins->u.mem.bits == 16;
   default:
      return false;
   }
}

void
apple9_ra_compute_half_values(const struct agx_apple9_vir_program *program,
                              BITSET_WORD *is_half)
{
   unsigned vcount = program ? program->value_count : 0u;
   if (!vcount || !is_half)
      return;
   memset(is_half, 0, BITSET_WORDS(vcount) * sizeof(BITSET_WORD));
   /* Half-register (rNl/rNh) RA is Apple9-only. While agx_apple10_pack.c
    * encodes source .half/.hi bits on a subset of ops (set_a/set_b, pack_logic,
    * pack_float2_native, pack_norm_pack, subgroup shuffle/reduce), Apple10
    * currently has no destination .half/.hi encoding in set_dst(), pack_logic()
    * (required for 16-bit MOV/SWAP via IOR/IXOR), pack_add(), pack_special(),
    * pack_int_to_float(), pack_float_to_int(), or pack_memory_unified()
    * (16-bit scalar loads/stores). Keep Apple10 on full 32-bit GPR allocation
    * until those destination encodings are verified on M5 silicon. */
   if (program->arch != AGX_ARCH_APPLE9)
      return;

   /* Pass 1: seed all single-component defs whose opcode supports 16-bit
    * half-register destinations (plus PHI/MOV, refined below). */
   agx_apple9_foreach_block(program, b) {
      if (!b->cfg_active)
         continue;
      agx_apple9_foreach_instr_in_block(b, ins) {
         if (apple9_ra_def_supports_half(ins) && ins->dst.value < vcount)
            BITSET_SET(is_half, ins->dst.value);
      }
   }

   /* Pass 2: disqualify any value consumed by a non-half-capable use. */
   agx_apple9_foreach_block(program, b) {
      if (!b->cfg_active)
         continue;
      agx_apple9_foreach_instr_in_block(b, ins) {
         if (ins->op == AGX_APPLE9_VIR_PHI)
            continue;
         if (ins->op == AGX_APPLE9_VIR_MOV && ins->dst.comps == 1 &&
             ins->nr_srcs == 1)
            continue;
         unsigned ns = agx_apple9_vir_nr_srcs(ins);
         for (unsigned s = 0; s < ns; ++s) {
            struct a9_src src = a9_src_at(ins, s);
            if (!a9_src_is_ssa(src) || src.value >= vcount)
               continue;
            if (!apple9_ra_src_supports_half(ins, s))
               BITSET_CLEAR(is_half, src.value);
         }
      }
   }

   /* Pass 3: fixed-point width agreement across VIR_PHI and scalar VIR_MOV
    * so every edge/move transfers matching register widths. */
   bool changed = true;
   while (changed) {
      changed = false;
      agx_apple9_foreach_block(program, b) {
         if (!b->cfg_active)
            continue;
         agx_apple9_foreach_instr_in_block(b, ins) {
            bool is_phi = ins->op == AGX_APPLE9_VIR_PHI;
            bool is_mov = ins->op == AGX_APPLE9_VIR_MOV &&
                          ins->dst.comps == 1 && ins->nr_srcs == 1;
            if (!is_phi && !is_mov)
               continue;

            bool dst_half = a9_dst_is_ssa(ins->dst) && ins->dst.comps == 1 &&
                            ins->dst.value < vcount &&
                            BITSET_TEST(is_half, ins->dst.value);
            unsigned ns = agx_apple9_vir_nr_srcs(ins);
            bool all_srcs_half = dst_half;
            for (unsigned s = 0; s < ns && all_srcs_half; ++s) {
               struct a9_src src = a9_src_at(ins, s);
               if (!a9_src_is_ssa(src) || src.value >= vcount || src.hi ||
                   !BITSET_TEST(is_half, src.value))
                  all_srcs_half = false;
            }
            if (all_srcs_half)
               continue;

            if (dst_half) {
               BITSET_CLEAR(is_half, ins->dst.value);
               changed = true;
            }
            for (unsigned s = 0; s < ns; ++s) {
               struct a9_src src = a9_src_at(ins, s);
               if (a9_src_is_ssa(src) && src.value < vcount &&
                   BITSET_TEST(is_half, src.value)) {
                  BITSET_CLEAR(is_half, src.value);
                  changed = true;
               }
            }
         }
      }
   }
}

unsigned
apple9_ra_calc_gpr_demand(const struct agx_apple9_vir_program *program,
                          const struct apple9_ra_liveness_info *liveness,
                          const struct apple9_ra_spill_state *spill,
                          unsigned reserved, unsigned *min_single_insn_out)
{
   unsigned max_hdemand = reserved * 2u;
   unsigned max_fixed = reserved, min_single = reserved;
   unsigned vcount = program->value_count;
   uint8_t *def_w = NULL;
   BITSET_WORD *is_half = NULL;

   if (vcount > 0 && program->arch == AGX_ARCH_APPLE9) {
      is_half = calloc(BITSET_WORDS(vcount), sizeof(BITSET_WORD));
      if (is_half)
         apple9_ra_compute_half_values(program, is_half);
   }

   if (min_single_insn_out && vcount > 0 && (def_w = malloc(vcount))) {
      memset(def_w, 1, vcount);
      agx_apple9_foreach_block(program, b) {
         if (!b->cfg_active)
            continue;
         agx_apple9_foreach_instr_in_block(b, ins) {
            if (a9_dst_is_ssa(ins->dst) && ins->dst.value < vcount &&
                ins->dst.comps > 1)
               def_w[ins->dst.value] = ins->dst.comps;
         }
      }
   }

   const unsigned hres = reserved * 2u;
   agx_apple9_foreach_block(program, b) {
      if (!b->cfg_active)
         continue;

      unsigned hdemand = hres, late_hkill = 0;
      U_SPARSE_BITSET_FOREACH_SET(&liveness->live_in[b->cfg_index], v) {
         if (!apple9_ra_value_is_mem(spill, v))
            hdemand += (is_half && v < vcount && BITSET_TEST(is_half, v)) ? 1u : 2u;
      }
      max_hdemand = MAX2(max_hdemand, hdemand);

      agx_apple9_foreach_instr_in_block(b, ins) {
         if (ins->op == AGX_APPLE9_VIR_PHI)
            continue;

         if (ins->op == AGX_APPLE9_VIR_ENTRY_REG) {
            max_fixed = MAX2(max_fixed, ins->immediate + 1u);
            min_single = MAX2(min_single, ins->immediate + 1u);
         } else if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
            for (unsigned s = 0; s < ins->nr_srcs; ++s) {
               unsigned r = a9_src_at(ins, s).abi_reg;
               max_fixed = MAX2(max_fixed, r);
               min_single = MAX2(min_single, r);
            }
         }

         const bool dst_gpr = a9_dst_is_ssa(ins->dst) &&
                              !apple9_ra_value_is_mem(spill, ins->dst.value);
         const unsigned dst_hw =
            !dst_gpr ? 0u
            : (ins->dst.comps == 1 && is_half && ins->dst.value < vcount &&
               BITSET_TEST(is_half, ins->dst.value))
                 ? 1u
                 : (2u * ins->dst.comps);
         if (!agx_apple9_vir_is_pseudo(ins) && ins->op != AGX_APPLE9_VIR_ENTRY_REG) {
            if (dst_gpr) {
               struct apple9_ra_operand_group dg =
                  apple9_ra_dest_group_arch(program->arch, ins);
               unsigned base_h = 2u * ALIGN_POT(reserved, MAX2((unsigned)dg.align, 1u));
               max_hdemand = MAX2(max_hdemand, base_h + dst_hw);
            }
            for (unsigned s = 0; s < ins->nr_srcs; ) {
               struct apple9_ra_operand_group sg =
                  apple9_ra_source_group_arch(program->arch, ins, s);
               unsigned w = sg.width;
               struct a9_src src = a9_src_at(ins, s);
               if (a9_src_is_ssa(src) && !apple9_ra_value_is_mem(spill, src.value)) {
                  unsigned shw = (w == 1 && is_half && src.value < vcount &&
                                  BITSET_TEST(is_half, src.value))
                                    ? 1u
                                    : (2u * w);
                  unsigned base_h = 2u * ALIGN_POT(reserved, MAX2((unsigned)sg.align, 1u));
                  max_hdemand = MAX2(max_hdemand, base_h + shw);
               }
               s += w;
            }
         }

         hdemand = (hdemand > hres + late_hkill) ? hdemand - late_hkill : hres;
         late_hkill = 0;
         unsigned insn_hneed = hres + dst_hw;

         if (ins->op == AGX_APPLE9_VIR_SPLIT) {
            unsigned comps = ins->dst.comps;
            const bool zero_copy = ins->nr_srcs >= 1 && a9_src_at(ins, 0).kill;
            if (zero_copy) {
               uint32_t s0 = agx_apple9_vir_src(ins, 0);
               for (unsigned c = 0; c < comps; ++c) {
                  if (s0 != AGX_APPLE9_VREG_INVALID &&
                      !apple9_ra_value_is_mem(spill, s0 + c) && hdemand >= hres + 2u)
                     hdemand -= 2u;
               }
            }
            for (unsigned c = 0; c < comps; ++c) {
               if ((c < 8 && (ins->dst.dead_mask & (1u << c))) ||
                   !a9_dst_is_ssa(ins->dst) ||
                   apple9_ra_value_is_mem(spill, ins->dst.value + c))
                  continue;
               hdemand += 2u;
            }
            max_hdemand = MAX2(max_hdemand, hdemand);
            unsigned split_hneed = zero_copy ? insn_hneed : (insn_hneed + 2u * comps);
            min_single = MAX2(min_single, (split_hneed + 1u) / 2u);
            continue;
         }

         unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
         for (unsigned s = 0; s < nr_srcs; ++s) {
            struct a9_src src = a9_src_at(ins, s);
            if (!a9_src_is_ssa(src) || apple9_ra_value_is_mem(spill, src.value))
               continue;
            bool dup = false;
            for (unsigned p = 0; p < s; ++p)
               dup |= (agx_apple9_vir_src(ins, p) == src.value);
            if (dup)
               continue;
            unsigned w = (def_w && src.value < vcount) ? def_w[src.value] : 1u;
            unsigned shw = (w == 1 && is_half && src.value < vcount &&
                            BITSET_TEST(is_half, src.value))
                              ? 1u
                              : (2u * w);
            insn_hneed += shw;
            if (src.kill) {
               if (ins->op == AGX_APPLE9_VIR_MOV &&
                   ins->dst.comps > 1 && nr_srcs == 1)
                  late_hkill += 2u * ins->dst.comps;
               else
                  late_hkill += (is_half && src.value < vcount &&
                                 BITSET_TEST(is_half, src.value))
                                   ? 1u
                                   : 2u;
            }
         }

         if (dst_gpr) {
            for (unsigned c = 0; c < ins->dst.comps; ++c) {
               unsigned chw = (ins->dst.comps == 1) ? dst_hw : 2u;
               hdemand += chw;
               if (c < 8 && (ins->dst.dead_mask & (1u << c)))
                  late_hkill += chw;
            }
         }
         max_hdemand = MAX2(max_hdemand, hdemand);
         min_single = MAX2(min_single, (insn_hneed + 1u) / 2u);
      }
   }

   free(is_half);
   free(def_w);
   if (min_single_insn_out)
      *min_single_insn_out = min_single;
   return MAX2((max_hdemand + 1u) / 2u, max_fixed);
}
