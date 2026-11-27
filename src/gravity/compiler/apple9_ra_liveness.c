/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "apple9_ra_sched.h"
#include "apple9_ra_assign.h"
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
   if (info->mem_ctx)
      ralloc_free(info->mem_ctx);
   memset(info, 0, sizeof(*info));
}

bool
apple9_ra_after_logical_end(const struct agx_apple9_vir_instr *ins)
{
   if (!ins || ins->local_control)
      return false;
   switch (ins->op) {
   case AGX_APPLE9_VIR_EXEC_MASK_PUSH:
   case AGX_APPLE9_VIR_EXEC_MASK_ELSE:
   case AGX_APPLE9_VIR_EXEC_MASK_POP:
   case AGX_APPLE9_VIR_LOOP_MASK_PUSH:
   case AGX_APPLE9_VIR_LOOP_MASK_UPDATE:
   case AGX_APPLE9_VIR_LOOP_MASK_POP:
   case AGX_APPLE9_VIR_JMP_EXEC_ANY:
   case AGX_APPLE9_VIR_JMP_EXEC_NONE:
   case AGX_APPLE9_VIR_BREAK_MASK_UNWIND:
   case AGX_APPLE9_VIR_ABI_RETURN:
   case AGX_APPLE9_VIR_HALT:
      return true;
   default:
      return false;
   }
}

static inline bool
is_valid_gpr(const struct agx_apple9_vir_program *p,
             const BITSET_WORD *pub_defs, uint32_t v)
{
   return v != AGX_APPLE9_VREG_INVALID && v < p->value_count &&
          !(pub_defs && BITSET_TEST(pub_defs, v));
}

static inline bool
is_validate_phys_op(const struct agx_apple9_vir_instr *ins)
{
   return a9_instr_is_phys_op(ins) ||
          ins->op == AGX_APPLE9_VIR_SWAP ||
          ins->op == AGX_APPLE9_VIR_SPILL_LOAD ||
          ins->op == AGX_APPLE9_VIR_SPILL_STORE;
}

static inline void
clear_src_kills(struct agx_apple9_vir_instr *ins)
{
   for (unsigned s = 0; s < ins->nr_srcs; ++s)
      a9_src_ptr(ins, s)->kill = 0;
}

static inline unsigned
split_src_tuple_width(const struct agx_apple9_vir_program *p,
                      struct agx_apple9_vir_instr *const *defs,
                      const struct agx_apple9_vir_instr *ins)
{
   if (ins->op != AGX_APPLE9_VIR_SPLIT || agx_apple9_vir_nr_srcs(ins) == 0)
      return 1;
   uint32_t src0 = agx_apple9_vir_src(ins, 0);
   if (src0 == AGX_APPLE9_VREG_INVALID || src0 >= p->value_count)
      return 0;
   const struct agx_apple9_vir_instr *def =
      defs ? defs[src0] : agx_apple9_definition(p, src0);
   if (def && a9_dst_valid(def->dst) && def->dst.value == src0 &&
       def->dst.comps > 1) {
      unsigned w = MIN2((unsigned)ins->dst.comps, (unsigned)def->dst.comps);
      return MIN2(w, p->value_count - src0);
   }
   return 1;
}

static inline unsigned
split_src_lane_count(const struct agx_apple9_vir_program *p,
                     struct agx_apple9_vir_instr *const *defs,
                     const struct agx_apple9_vir_instr *ins)
{
   if (ins->op != AGX_APPLE9_VIR_SPLIT || agx_apple9_vir_nr_srcs(ins) == 0)
      return 0;
   if (ins->dst.comps > 1 && agx_apple9_vir_nr_srcs(ins) >= ins->dst.comps)
      return ins->dst.comps;
   return split_src_tuple_width(p, defs, ins);
}

static inline uint32_t
split_src_lane_val(const struct agx_apple9_vir_instr *ins, unsigned lane)
{
   if (ins->dst.comps > 1 && agx_apple9_vir_nr_srcs(ins) >= ins->dst.comps)
      return agx_apple9_vir_src(ins, lane);
   return agx_apple9_vir_src(ins, 0) + lane;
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
   if (post_spill_only) {
      const struct agx_apple9_block *blk = agx_apple9_instr_block(ins);
      if (!blk || !blk->cfg_active)
         return false;
      if (!a9_dst_is_ssa(ins->dst) || ins->dst.value >= p->value_count ||
          (pub_defs && BITSET_TEST(pub_defs, ins->dst.value)) ||
          ins->publication_handoff)
         return false;
      if (ins->op == AGX_APPLE9_VIR_MOV || ins->op == AGX_APPLE9_VIR_PHI ||
          ins->op == AGX_APPLE9_VIR_COLLECT || ins->op == AGX_APPLE9_VIR_SPLIT)
         return true;
      return agx_apple9_instr_is_pure_alu(ins);
   }

   if (!a9_dst_is_ssa(ins->dst))
      return false;
   if (ins->publication_handoff || agx_apple9_vir_publishes(ins))
      return false;
   if (ins->dst.value < p->value_count && pub_defs &&
       BITSET_TEST(pub_defs, ins->dst.value))
      return false;
   if (ins->memory_volatile)
      return false;
   if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC ||
       ins->op == AGX_APPLE9_VIR_SHARED_ATOMIC)
      return false;
   if (apple9_ra_after_logical_end(ins))
      return false;
   return true;
}

static void
mark_val_live_dce(const struct agx_apple9_vir_program *p, uint32_t v,
                  const struct agx_apple9_vir_instr *const *def_ins,
                  BITSET_WORD *val_live, bool *ins_live,
                  const struct agx_apple9_vir_instr **work, unsigned *work_top)
{
   if (v == AGX_APPLE9_VREG_INVALID || v >= p->value_count)
      return;
   if (BITSET_TEST(val_live, v))
      return;
   BITSET_SET(val_live, v);

   const struct agx_apple9_vir_instr *d = def_ins[v];
   if (d && !ins_live[d->index]) {
      ins_live[d->index] = true;
      work[(*work_top)++] = d;
   }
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
   const unsigned valloc = MAX2(vcount, 1u);

   const struct agx_apple9_vir_instr **def_ins =
      calloc(valloc, sizeof(*def_ins));
   BITSET_WORD *pub_defs = BITSET_CALLOC(valloc);
   BITSET_WORD *val_live = BITSET_CALLOC(valloc);
   bool *ins_live = calloc(n, sizeof(*ins_live));
   const struct agx_apple9_vir_instr **work = malloc(n * sizeof(*work));
   struct agx_apple9_vir_instr **to_remove = NULL;
   bool ok = def_ins && pub_defs && val_live && ins_live && work;
   if (!ok)
      goto cleanup;

   agx_apple9_vir_number_instructions(p);
   agx_apple9_foreach_block(p, blk) {
      agx_apple9_foreach_instr_in_block(blk, ins) {
         if (a9_dst_is_ssa(ins->dst)) {
            bool pub = agx_apple9_vir_publishes(ins);
            for (unsigned c = 0; c < ins->dst.comps; ++c) {
               if (post_spill_only && ins->op == AGX_APPLE9_VIR_SPLIT &&
                   c < 8 && (ins->dst.dead_mask & (1u << c)))
                  continue;
               uint32_t d = ins->dst.value + c;
               if (d < vcount) {
                  if (!post_spill_only || blk->cfg_active)
                     def_ins[d] = ins;
                  if (pub)
                     BITSET_SET(pub_defs, d);
               }
            }
         }
      }
   }

   unsigned work_top = 0;

   /* Seed ABI and program live-outs. */
   for (unsigned k = 0; k < p->live_out_count; ++k) {
      mark_val_live_dce(p, p->live_out[k], def_ins, val_live, ins_live, work,
                        &work_top);
   }

   /* Seed all non-eliminable instructions. */
   agx_apple9_foreach_block(p, blk) {
      if (post_spill_only && !blk->cfg_active)
         continue;
      agx_apple9_foreach_instr_in_block(blk, ins) {
         if (!can_eliminate_instr(p, pub_defs, ins, post_spill_only)) {
            if (!ins_live[ins->index]) {
               ins_live[ins->index] = true;
               work[work_top++] = ins;
            }
            /* Handoffs and publication producers must retain their destinations. */
            if (!post_spill_only &&
                (ins->publication_handoff || agx_apple9_vir_publishes(ins)) &&
                a9_dst_is_ssa(ins->dst)) {
               for (unsigned c = 0; c < ins->dst.comps; ++c) {
                  if (ins->dst.value + c < vcount)
                     BITSET_SET(val_live, ins->dst.value + c);
               }
            }
         }
      }
   }

   /* Propagate liveness backwards through SSA def-use edges. */
   while (work_top > 0) {
      const struct agx_apple9_vir_instr *ins = work[--work_top];

      if (!post_spill_only && ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
         continue;

      if (!post_spill_only && ins->op == AGX_APPLE9_VIR_SPLIT &&
          agx_apple9_vir_nr_srcs(ins) >= 1) {
         if (ins->dst.comps > 1 &&
             agx_apple9_vir_nr_srcs(ins) >= ins->dst.comps) {
            for (unsigned c = 0; c < ins->dst.comps; ++c) {
               mark_val_live_dce(p, agx_apple9_vir_src(ins, c), def_ins,
                                 val_live, ins_live, work, &work_top);
            }
            continue;
         }
         uint32_t src0 = agx_apple9_vir_src(ins, 0);
         unsigned w = 1;
         if (src0 < vcount && def_ins[src0]) {
            const struct agx_apple9_vir_instr *def = def_ins[src0];
            if (a9_dst_valid(def->dst) && def->dst.value == src0 &&
                def->dst.comps > 1)
               w = MIN2((unsigned)ins->dst.comps, (unsigned)def->dst.comps);
         }
         for (unsigned c = 0; c < w; ++c) {
            mark_val_live_dce(p, src0 + c, def_ins, val_live, ins_live, work,
                              &work_top);
         }
         continue;
      }

      const unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
      for (unsigned s = 0; s < nr_srcs; ++s) {
         uint32_t v = agx_apple9_vir_src(ins, s);
         mark_val_live_dce(p, v, def_ins, val_live, ins_live, work, &work_top);
      }
   }

   /* Sweep dead instructions and (in full mode) mark dead dest lanes. */
   unsigned remove_count = 0;
   agx_apple9_foreach_block(p, blk) {
      if (post_spill_only && !blk->cfg_active)
         continue;
      agx_apple9_foreach_instr_in_block(blk, ins) {
         if (!ins_live[ins->index]) {
            if (!to_remove) {
               to_remove = malloc(n * sizeof(*to_remove));
               if (!to_remove) {
                  ok = false;
                  goto cleanup;
               }
            }
            to_remove[remove_count++] = ins;
            continue;
         }

         if (!post_spill_only && a9_dst_is_ssa(ins->dst)) {
            if (ins->publication_handoff || agx_apple9_vir_publishes(ins) ||
                (ins->dst.value < vcount && pub_defs &&
                 BITSET_TEST(pub_defs, ins->dst.value))) {
               ins->dst.dead_mask = 0;
            } else {
               uint8_t dead_mask = 0;
               for (unsigned c = 0; c < ins->dst.comps && c < 8; ++c) {
                  uint32_t d = ins->dst.value + c;
                  if (d < vcount && !BITSET_TEST(val_live, d))
                     dead_mask |= (uint8_t)(1u << c);
               }
               ins->dst.dead_mask = dead_mask;
            }
         }
      }
   }

   if (remove_count > 0)
      agx_apple9_vir_remove_many(p, to_remove, remove_count);

cleanup:
   free(to_remove);
   free(work);
   free(ins_live);
   free(val_live);
   free(pub_defs);
   free(def_ins);
   return ok;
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

bool
apple9_ra_sparse_bitset_dup_checked(struct u_sparse_bitset *dst,
                                    struct u_sparse_bitset *src, void *mem_ctx)
{
   if (unlikely(!apple9_ra_sparse_bitset_init_checked(dst, src->capacity,
                                                      mem_ctx)))
      return false;

   if (_u_sparse_bitset_is_small(src)) {
      if (unlikely(!src->vals)) {
         u_sparse_bitset_free(dst);
         return false;
      }
      memcpy(dst->vals, src->vals, BITSET_BYTES(src->capacity));
      return true;
   }

   rb_tree_foreach(struct u_sparse_bitset_node, node, &src->tree, node) {
      if (BITSET_IS_EMPTY(node->vals))
         continue;
      struct u_sparse_bitset_node *dst_node =
         (struct u_sparse_bitset_node *)ralloc_memdup(
            mem_ctx, node, sizeof(struct u_sparse_bitset_node));
      if (unlikely(!dst_node)) {
         u_sparse_bitset_free(dst);
         return false;
      }
      rb_tree_insert(&dst->tree, &dst_node->node,
                     _u_sparse_bitset_node_compare);
   }
   return true;
}

static bool
sparse_bitset_merge_checked(struct u_sparse_bitset *dst,
                            struct u_sparse_bitset *src, bool *changed_out)
{
   bool changed = false;
   assert(dst->capacity == src->capacity);

   if (_u_sparse_bitset_is_small(src)) {
      if (unlikely(!dst->vals || !src->vals))
         return false;
      *changed_out =
         _u_bitset_merge(dst->vals, src->vals, BITSET_WORDS(src->capacity));
      return true;
   }

   rb_tree_foreach(struct u_sparse_bitset_node, node, &src->tree, node) {
      if (BITSET_IS_EMPTY(node->vals))
         continue;
      struct u_sparse_bitset_node *dst_node =
         _u_sparse_bitset_get_node(dst, node->offset);
      if (!dst_node) {
         dst_node = rzalloc(dst->mem_ctx, struct u_sparse_bitset_node);
         if (unlikely(!dst_node))
            return false;
         dst_node->offset = node->offset;
         rb_tree_insert(&dst->tree, &dst_node->node,
                        _u_sparse_bitset_node_compare);
      }
      changed |=
         _u_bitset_merge(dst_node->vals, node->vals, ARRAY_SIZE(node->vals));
   }

   *changed_out = changed;
   return true;
}

static bool
flat_bitset_pack_sparse_compact(struct u_sparse_bitset *dst,
                                const BITSET_WORD *src, size_t words,
                                const uint32_t *compact_to_vreg)
{
   for (size_t w = 0; w < words; ++w) {
      uint32_t word = src[w];
      while (word) {
         unsigned bit = u_bit_scan(&word);
         if (unlikely(!apple9_ra_sparse_bitset_set_checked(
                dst, compact_to_vreg[w * BITSET_WORDBITS + bit])))
            return false;
      }
   }
   return true;
}

static inline bool
flat_bitset_merge(BITSET_WORD *dst, const BITSET_WORD *src, size_t words)
{
   bool changed = false;
   for (size_t w = 0; w < words; ++w) {
      BITSET_WORD updated = dst[w] | src[w];
      if (updated != dst[w]) {
         dst[w] = updated;
         changed = true;
      }
   }
   return changed;
}

void
apple9_ra_flat_bitset_clear_instr_vals(const struct agx_apple9_vir_program *p,
                                       struct agx_apple9_vir_instr *const *defs,
                                       BITSET_WORD *bits,
                                       const struct agx_apple9_vir_instr *ins)
{
   if (a9_dst_is_ssa(ins->dst)) {
      for (unsigned c = 0; c < ins->dst.comps; ++c) {
         uint32_t d = ins->dst.value + c;
         if (d < p->value_count)
            BITSET_CLEAR(bits, d);
      }
   }
   if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
      for (unsigned k = 0; k < p->live_out_count; ++k) {
         uint32_t v = p->live_out[k];
         if (v < p->value_count)
            BITSET_CLEAR(bits, v);
      }
      return;
   }
   if (ins->op == AGX_APPLE9_VIR_SPLIT) {
      unsigned w = split_src_lane_count(p, defs, ins);
      for (unsigned c = 0; c < w; ++c) {
         uint32_t v = split_src_lane_val(ins, c);
         if (v < p->value_count)
            BITSET_CLEAR(bits, v);
      }
      return;
   }
   const unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
   for (unsigned s = 0; s < nr_srcs; ++s) {
      uint32_t v = agx_apple9_vir_src(ins, s);
      if (v < p->value_count)
         BITSET_CLEAR(bits, v);
   }
}

bool
apple9_ra_liveness_collect_instr_live(const struct agx_apple9_vir_program *p,
                                      struct agx_apple9_vir_instr *const *defs,
                                      const BITSET_WORD *bits,
                                      const struct agx_apple9_vir_instr *ins,
                                      struct u_sparse_bitset *out)
{
   if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
      for (unsigned k = 0; k < p->live_out_count; ++k) {
         uint32_t v = p->live_out[k];
         if (v < p->value_count && BITSET_TEST(bits, v) &&
             unlikely(!apple9_ra_sparse_bitset_set_checked(out, v)))
            return false;
      }
      return true;
   }
   if (ins->op == AGX_APPLE9_VIR_SPLIT) {
      unsigned w = split_src_lane_count(p, defs, ins);
      for (unsigned c = 0; c < w; ++c) {
         uint32_t v = split_src_lane_val(ins, c);
         if (v < p->value_count && BITSET_TEST(bits, v) &&
             unlikely(!apple9_ra_sparse_bitset_set_checked(out, v)))
            return false;
      }
      return true;
   }
   const unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
   for (unsigned s = 0; s < nr_srcs; ++s) {
      uint32_t v = agx_apple9_vir_src(ins, s);
      if (v < p->value_count && BITSET_TEST(bits, v) &&
          unlikely(!apple9_ra_sparse_bitset_set_checked(out, v)))
         return false;
   }
   return true;
}

void
apple9_ra_flat_bitset_clear_block_vals(const struct agx_apple9_vir_program *p,
                                       struct agx_apple9_vir_instr *const *defs,
                                       BITSET_WORD *bits,
                                       struct u_sparse_bitset *live_out,
                                       struct agx_apple9_block *blk)
{
   U_SPARSE_BITSET_FOREACH_SET(live_out, v) {
      BITSET_CLEAR(bits, v);
   }
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk);
        I; I = agx_apple9_instr_next(I)) {
      apple9_ra_flat_bitset_clear_instr_vals(p, defs, bits, I);
   }
}

unsigned
apple9_ra_liveness_step_instr(const struct agx_apple9_vir_program *p,
                              struct agx_apple9_vir_instr *const *defs,
                              const BITSET_WORD *pub_defs, BITSET_WORD *live,
                              struct agx_apple9_vir_instr *ins,
                              bool update_kill_mask, unsigned *cur_live)
{
   if (ins->op == AGX_APPLE9_VIR_PHI ||
       ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
      if (update_kill_mask)
         clear_src_kills(ins);
      return 0;
   }

   unsigned unlive_defs = 0;
   if (a9_dst_is_ssa(ins->dst)) {
      for (unsigned c = 0; c < ins->dst.comps; ++c) {
         uint32_t d = ins->dst.value + c;
         if (!is_valid_gpr(p, pub_defs, d))
            continue;
         if (BITSET_TEST(live, d)) {
            BITSET_CLEAR(live, d);
            if (cur_live)
               (*cur_live)--;
         } else if (c >= 8 || !(ins->dst.dead_mask & (1u << c))) {
            unlive_defs++;
         }
      }
   }

   if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
      if (update_kill_mask)
         clear_src_kills(ins);
      for (unsigned k = 0; k < p->live_out_count; ++k) {
         if (p->live_out_reg[k] == AGX_APPLE9_PHYS_INVALID)
            continue;
         uint32_t v = p->live_out[k];
         if (is_valid_gpr(p, pub_defs, v) && !BITSET_TEST(live, v)) {
            BITSET_SET(live, v);
            if (cur_live)
               (*cur_live)++;
         }
      }
      return unlive_defs;
   }

   if (ins->op == AGX_APPLE9_VIR_SPLIT) {
      bool kill0 = false;
      unsigned w = split_src_lane_count(p, defs, ins);
      if (w > 0) {
         bool any_valid = false;
         bool any_live = false;
         for (unsigned c = 0; c < w; ++c) {
            uint32_t v = split_src_lane_val(ins, c);
            if (!is_valid_gpr(p, pub_defs, v))
               continue;
            any_valid = true;
            if (BITSET_TEST(live, v))
               any_live = true;
         }
         kill0 = any_valid && !any_live;
         for (unsigned c = 0; c < w; ++c) {
            uint32_t v = split_src_lane_val(ins, c);
            if (is_valid_gpr(p, pub_defs, v) && !BITSET_TEST(live, v)) {
               BITSET_SET(live, v);
               if (cur_live)
                  (*cur_live)++;
            }
         }
      }
      if (update_kill_mask) {
         clear_src_kills(ins);
         if (kill0 && ins->nr_srcs > 0)
            a9_src_ptr(ins, 0)->kill = 1;
      }
      return unlive_defs;
   }

   const unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
   if (update_kill_mask) {
      for (unsigned s = 0; s < nr_srcs; ++s) {
         uint32_t v = agx_apple9_vir_src(ins, s);
         a9_src_ptr(ins, s)->kill =
            (s < AGX_APPLE9_MAX_VIR_SRCS &&
             is_valid_gpr(p, pub_defs, v) && !BITSET_TEST(live, v)) ? 1u : 0u;
      }
   }

   for (unsigned s = 0; s < nr_srcs; ++s) {
      uint32_t v = agx_apple9_vir_src(ins, s);
      if (is_valid_gpr(p, pub_defs, v) && !BITSET_TEST(live, v)) {
         BITSET_SET(live, v);
         if (cur_live)
            (*cur_live)++;
      }
   }

   return unlive_defs;
}

bool
apple9_ra_build_defs_and_pub_mask(const struct agx_apple9_vir_program *p,
                                  void *mem_ctx,
                                  struct agx_apple9_vir_instr ***defs_out,
                                  BITSET_WORD **pub_defs_out)
{
   const unsigned valloc = MAX2(p->value_count, 1u);
   struct agx_apple9_vir_instr **defs =
      rzalloc_array(mem_ctx, struct agx_apple9_vir_instr *, valloc);
   BITSET_WORD *pub_defs = BITSET_RZALLOC(mem_ctx, valloc);
   if (!defs || !pub_defs)
      return false;

   agx_apple9_foreach_instr_global(p, _b, ins) {
      if (!a9_dst_is_ssa(ins->dst))
         continue;
      bool pub = agx_apple9_vir_publishes(ins);
      for (unsigned c = 0; c < ins->dst.comps; ++c) {
         uint32_t d = ins->dst.value + c;
         if (d < p->value_count) {
            defs[d] = ins;
            if (pub)
               BITSET_SET(pub_defs, d);
         }
      }
   }

   *defs_out = defs;
   *pub_defs_out = pub_defs;
   return true;
}

/* -------------------------------------------------------------------------
 * Unified 3-pass compact cross-block CFG liveness engine
 * ------------------------------------------------------------------------- */

static inline bool
a9_dynarray_push_u32(struct util_dynarray *buf, uint32_t v)
{
   uint32_t *slot = util_dynarray_grow(buf, uint32_t, 1);
   if (unlikely(!slot))
      return false;
   *slot = v;
   return true;
}

static inline bool
liveness_val_tracked(const struct agx_apple9_vir_program *p,
                     const struct apple9_ra_liveness_config *cfg,
                     const BITSET_WORD *pub_defs, uint32_t v)
{
   if (cfg->mode == APPLE9_RA_LIVENESS_MEM)
      return v < p->value_count && cfg->mem_nodes[v] != UINT32_MAX;
   if (!is_valid_gpr(p, pub_defs, v))
      return false;
   if (cfg->mode == APPLE9_RA_LIVENESS_SPILL && cfg->skip_mem &&
       apple9_ra_value_is_mem(cfg->spill_state, v))
      return false;
   return true;
}

static unsigned
liveness_instr_defs(const struct agx_apple9_vir_program *p,
                    const struct apple9_ra_liveness_config *cfg,
                    const BITSET_WORD *pub_defs,
                    const struct agx_apple9_vir_instr *ins, uint32_t out[8])
{
   if (!a9_dst_is_ssa(ins->dst))
      return 0;

   if (cfg->mode == APPLE9_RA_LIVENESS_MEM) {
      if (ins->dst.value < p->value_count &&
          cfg->mem_nodes[ins->dst.value] != UINT32_MAX) {
         out[0] = ins->dst.value;
         return 1;
      }
      return 0;
   }

   const unsigned comps =
      (cfg->mode == APPLE9_RA_LIVENESS_VALIDATE && ins->dst.comps == 0)
         ? 1u
         : ins->dst.comps;
   if (comps == 0)
      return 0;
   if (cfg->mode == APPLE9_RA_LIVENESS_SPILL) {
      if (!is_valid_gpr(p, pub_defs, ins->dst.value))
         return 0;
      if (ins->op != AGX_APPLE9_VIR_SPLIT &&
          (comps <= 1 || !BITSET_TEST(cfg->direct_lanes, ins->dst.value))) {
         out[0] = ins->dst.value;
         return 1;
      }
   }

   unsigned count = 0;
   for (unsigned c = 0; c < comps && count < 8; ++c) {
      if (cfg->mode != APPLE9_RA_LIVENESS_GPR &&
          ins->op == AGX_APPLE9_VIR_SPLIT && (ins->dst.dead_mask & (1u << c)))
         continue;
      uint32_t d = ins->dst.value + c;
      if (is_valid_gpr(p, pub_defs, d))
         out[count++] = d;
   }
   return count;
}

static bool
liveness_record_use(BITSET_WORD *work_live, struct util_dynarray *tmp_uses,
                    uint32_t v)
{
   if (!BITSET_TEST(work_live, v)) {
      BITSET_SET(work_live, v);
      if (unlikely(!a9_dynarray_push_u32(tmp_uses, v)))
         return false;
   }
   return true;
}

static void
liveness_apply_compact(BITSET_WORD *dst, const BITSET_WORD *compact,
                       size_t cross_words, const uint32_t *compact_to_vreg,
                       bool set, unsigned *count_out)
{
   unsigned count = 0;
   for (size_t w = 0; w < cross_words; ++w) {
      uint32_t word = compact[w];
      while (word) {
         unsigned bit = u_bit_scan(&word);
         uint32_t v = compact_to_vreg[w * BITSET_WORDBITS + bit];
         if (set)
            BITSET_SET(dst, v);
         else
            BITSET_CLEAR(dst, v);
         count++;
      }
   }
   if (count_out)
      *count_out = count;
}

static inline BITSET_WORD *
liveness_block_row(enum apple9_ra_liveness_mode mode, bool use_compact,
                   BITSET_WORD *compact_flat, size_t cross_words,
                   struct agx_apple9_block *blk, bool is_out,
                   BITSET_WORD *caller_flat, size_t live_words)
{
   if (use_compact)
      return compact_flat + (size_t)blk->cfg_index * cross_words;
   if (mode == APPLE9_RA_LIVENESS_SPILL)
      return is_out ? blk->live_out : blk->live_in;
   return caller_flat + (size_t)blk->cfg_index * live_words;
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

   struct apple9_ra_liveness_info local_info;
   struct apple9_ra_liveness_info *info =
      (mode == APPLE9_RA_LIVENESS_GPR)
         ? (cfg->gpr_out ? cfg->gpr_out : &local_info)
         : NULL;
   if (info)
      apple9_ra_liveness_init(info);

   if (mode == APPLE9_RA_LIVENESS_GPR && p->num_cfg_blocks == 0 &&
       p->blocks != NULL) {
      if (!agx_apple9_vir_build_logical_cfg(p))
         return false;
   }

   const unsigned num_blocks = cfg->num_blocks ? cfg->num_blocks : p->num_cfg_blocks;
   if (num_blocks == 0) {
      if (mode == APPLE9_RA_LIVENESS_GPR)
         p->peak_live_gprs = 0;
      return true;
   }

   const unsigned vcount = p->value_count;
   const size_t live_words =
      (mode != APPLE9_RA_LIVENESS_MEM && cfg->flat_live_words)
         ? (size_t)cfg->flat_live_words
         : BITSET_WORDS(MAX2(vcount, 1u));
   const size_t live_bytes = live_words * sizeof(BITSET_WORD);

   void *mem_ctx = (info && cfg->gpr_out) ? ralloc_context(NULL) : NULL;
   void *scratch_ctx = ralloc_context(NULL);
   if ((info && cfg->gpr_out && !mem_ctx) || !scratch_ctx) {
      ralloc_free(mem_ctx);
      ralloc_free(scratch_ctx);
      return false;
   }

   if (info) {
      info->mem_ctx = mem_ctx;
      info->num_cfg_blocks = num_blocks;
      info->value_count = vcount;
      if (cfg->gpr_out) {
         info->live_in = rzalloc_array(mem_ctx, struct u_sparse_bitset, num_blocks);
         info->live_out = rzalloc_array(mem_ctx, struct u_sparse_bitset, num_blocks);
         info->block_peak_gprs = rzalloc_array(mem_ctx, unsigned, num_blocks);
      } else {
         info->block_peak_gprs = rzalloc_array(scratch_ctx, unsigned, num_blocks);
      }
   }

   struct agx_apple9_block **cfg_blocks = NULL;
   if (cfg->cfg_blocks) {
      cfg_blocks = (struct agx_apple9_block **)cfg->cfg_blocks;
   } else {
      cfg_blocks = rzalloc_array(scratch_ctx, struct agx_apple9_block *, num_blocks);
   }

   struct agx_apple9_vir_instr **defs = NULL;
   BITSET_WORD *owned_pub_defs = NULL;
   const BITSET_WORD *pub_defs = cfg->pub_defs;

   BITSET_WORD *work_live = rzalloc_array(scratch_ctx, BITSET_WORD, live_words);
   BITSET_WORD *cross_mask = rzalloc_array(scratch_ctx, BITSET_WORD, live_words);
   uint32_t *def_stamp = rzalloc_array(scratch_ctx, uint32_t, MAX2(vcount, 1u));
   uint32_t *blk_use_off = rzalloc_array(scratch_ctx, uint32_t, num_blocks);
   uint32_t *blk_use_cnt = rzalloc_array(scratch_ctx, uint32_t, num_blocks);
   uint32_t *blk_def_off = rzalloc_array(scratch_ctx, uint32_t, num_blocks);
   uint32_t *blk_def_cnt = rzalloc_array(scratch_ctx, uint32_t, num_blocks);
   bool *blk_is_exit = rzalloc_array(scratch_ctx, bool, num_blocks);
   bool *blk_has_abi_ret = rzalloc_array(scratch_ctx, bool, num_blocks);

   bool setup_ok =
      (!info || (info->block_peak_gprs && (!cfg->gpr_out || (info->live_in && info->live_out)))) &&
      cfg_blocks && work_live && cross_mask && def_stamp && blk_use_off &&
      blk_use_cnt && blk_def_off && blk_def_cnt && blk_is_exit && blk_has_abi_ret;
   if (setup_ok && mode == APPLE9_RA_LIVENESS_GPR) {
      setup_ok = apple9_ra_build_defs_and_pub_mask(p, scratch_ctx, &defs,
                                                   &owned_pub_defs);
      pub_defs = owned_pub_defs;
   }
   if (!setup_ok)
      goto fail;

   /* Prepare spill per-block dense live_in / live_out buffers. */
   if (mode == APPLE9_RA_LIVENESS_SPILL) {
      for (unsigned bi = 0; bi < num_blocks; ++bi) {
         struct agx_apple9_block *b = cfg_blocks[bi];
         if (b->live_words < live_words || !b->live_in || !b->live_out) {
            BITSET_WORD *new_in = calloc(live_words, sizeof(BITSET_WORD));
            BITSET_WORD *new_out = calloc(live_words, sizeof(BITSET_WORD));
            if (!new_in || !new_out) {
               free(new_in);
               free(new_out);
               goto fail;
            }
            free(b->live_in);
            free(b->live_out);
            b->live_in = new_in;
            b->live_out = new_out;
            b->live_words = live_words;
         } else {
            memset(b->live_in, 0, live_bytes);
            memset(b->live_out, 0, live_bytes);
         }
      }
   }

   if (!cfg->cfg_blocks) {
      for (struct agx_apple9_block *blk = p->blocks; blk; blk = blk->next) {
         if (!blk->cfg_active) {
            if (mode == APPLE9_RA_LIVENESS_GPR) {
               for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk);
                    I; I = agx_apple9_instr_next(I))
                  clear_src_kills(I);
            }
            continue;
         }
         assert(blk->cfg_index < num_blocks);
         cfg_blocks[blk->cfg_index] = blk;
      }
   }

   bool prog_has_abi_ret = false;
   if (mode == APPLE9_RA_LIVENESS_SPILL) {
      for (unsigned bi = 0; bi < num_blocks && !prog_has_abi_ret; ++bi) {
         for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(cfg_blocks[bi]);
              I; I = agx_apple9_instr_next(I)) {
            if (I->op == AGX_APPLE9_VIR_ABI_RETURN) {
               prog_has_abi_ret = true;
               break;
            }
         }
      }
   }

   /* Pass 1: Single backward walk per active block to compute upward-exposed
    * uses, defs, and the compact set of cross-block liveable values. */
   struct util_dynarray all_uses, all_defs, tmp_uses;
   util_dynarray_init(&all_uses, scratch_ctx);
   util_dynarray_init(&all_defs, scratch_ctx);
   util_dynarray_init(&tmp_uses, scratch_ctx);

   for (unsigned b = 0; b < num_blocks; ++b) {
      struct agx_apple9_block *blk = cfg_blocks[b];
      if (!blk)
         continue;

      if (info && cfg->gpr_out) {
         if (unlikely(!apple9_ra_sparse_bitset_init_checked(&info->live_in[b],
                                                            vcount, mem_ctx) ||
                      !apple9_ra_sparse_bitset_init_checked(&info->live_out[b],
                                                            vcount, mem_ctx)))
            goto fail;
      }

      const uint32_t stamp = b + 1u;
      const uint32_t def_start = util_dynarray_num_elements(&all_defs, uint32_t);
      const uint32_t use_start = util_dynarray_num_elements(&all_uses, uint32_t);
      util_dynarray_clear(&tmp_uses);

      bool has_abi_ret = false;
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(blk);
           I; I = agx_apple9_instr_prev(I)) {
         if (I->op == AGX_APPLE9_VIR_PHI)
            continue;
         if (mode == APPLE9_RA_LIVENESS_VALIDATE) {
            if (is_validate_phys_op(I))
               continue;
         } else if (mode != APPLE9_RA_LIVENESS_MEM &&
                    I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
            continue;
         }

         uint32_t dests[8];
         unsigned nd = liveness_instr_defs(p, cfg, pub_defs, I, dests);
         for (unsigned d = 0; d < nd; ++d) {
            uint32_t dv = dests[d];
            BITSET_CLEAR(work_live, dv);
            if (def_stamp[dv] != stamp) {
               def_stamp[dv] = stamp;
               if (unlikely(!a9_dynarray_push_u32(&all_defs, dv)))
                  goto fail;
            }
         }

         if (mode != APPLE9_RA_LIVENESS_MEM &&
             I->op == AGX_APPLE9_VIR_ABI_RETURN) {
            has_abi_ret = true;
            for (unsigned k = 0; k < p->live_out_count; ++k) {
               if (mode == APPLE9_RA_LIVENESS_GPR &&
                   p->live_out_reg[k] == AGX_APPLE9_PHYS_INVALID)
                  continue;
               uint32_t v = p->live_out[k];
               if (liveness_val_tracked(p, cfg, pub_defs, v) &&
                   unlikely(!liveness_record_use(work_live, &tmp_uses, v)))
                  goto fail;
            }
            continue;
         }

         if (I->op == AGX_APPLE9_VIR_SPLIT &&
             mode != APPLE9_RA_LIVENESS_SPILL &&
             mode != APPLE9_RA_LIVENESS_MEM) {
            if (mode == APPLE9_RA_LIVENESS_VALIDATE) {
               unsigned comps = (I->dst.kind == A9_LOC_NONE)
                                   ? 0u
                                   : (I->dst.comps ? I->dst.comps : 1u);
               if (I->nr_srcs >= 1) {
                  for (unsigned c = 0; c < comps; ++c) {
                     if (I->dst.dead_mask & (1u << c))
                        continue;
                     uint32_t v = I->nr_srcs == comps
                                     ? agx_apple9_vir_src(I, c)
                                     : (agx_apple9_vir_src(I, 0) + c);
                     if (liveness_val_tracked(p, cfg, pub_defs, v) &&
                         unlikely(!liveness_record_use(work_live, &tmp_uses, v)))
                        goto fail;
                  }
               }
            } else {
               unsigned w = split_src_lane_count(p, defs, I);
               for (unsigned c = 0; c < w; ++c) {
                  uint32_t v = split_src_lane_val(I, c);
                  if (liveness_val_tracked(p, cfg, pub_defs, v) &&
                      unlikely(!liveness_record_use(work_live, &tmp_uses, v)))
                     goto fail;
               }
            }
            continue;
         }

         const unsigned nr_srcs = agx_apple9_vir_nr_srcs(I);
         for (unsigned s = 0; s < nr_srcs; ++s) {
            uint32_t v = agx_apple9_vir_src(I, s);
            if (liveness_val_tracked(p, cfg, pub_defs, v) &&
                unlikely(!liveness_record_use(work_live, &tmp_uses, v)))
               goto fail;
         }
      }

      util_dynarray_foreach(&tmp_uses, uint32_t, vp) {
         uint32_t v = *vp;
         if (BITSET_TEST(work_live, v)) {
            BITSET_CLEAR(work_live, v);
            BITSET_SET(cross_mask, v);
            if (unlikely(!a9_dynarray_push_u32(&all_uses, v)))
               goto fail;
         }
      }

      blk_use_off[b] = use_start;
      blk_use_cnt[b] = util_dynarray_num_elements(&all_uses, uint32_t) - use_start;
      blk_def_off[b] = def_start;
      blk_def_cnt[b] = util_dynarray_num_elements(&all_defs, uint32_t) - def_start;

      agx_apple9_foreach_phi(blk, phi) {
         const unsigned nr_phi = agx_apple9_vir_nr_srcs(phi);
         for (unsigned p_idx = 0; p_idx < nr_phi; ++p_idx) {
            uint32_t v = agx_apple9_vir_src(phi, p_idx);
            if (liveness_val_tracked(p, cfg, pub_defs, v))
               BITSET_SET(cross_mask, v);
         }
      }

      if (mode != APPLE9_RA_LIVENESS_MEM &&
          !blk->cfg_succs[0] && !blk->cfg_succs[1]) {
         blk_is_exit[b] = true;
         blk_has_abi_ret[b] =
            (mode == APPLE9_RA_LIVENESS_SPILL) ? prog_has_abi_ret : has_abi_ret;
         for (unsigned k = 0; k < p->live_out_count; ++k) {
            if (blk_has_abi_ret[b] &&
                (mode == APPLE9_RA_LIVENESS_SPILL ||
                 p->live_out_reg[k] != AGX_APPLE9_PHYS_INVALID))
               continue;
            uint32_t v = p->live_out[k];
            if (liveness_val_tracked(p, cfg, pub_defs, v))
               BITSET_SET(cross_mask, v);
         }
      }
   }

   unsigned cross_count = 0;
   for (size_t w = 0; w < live_words; ++w)
      cross_count += util_bitcount(cross_mask[w]);

   const size_t cross_words = BITSET_WORDS(MAX2(cross_count, 1u));
   const size_t flat_word_limit = 2u * 1024u * 1024u;
   const bool use_compact =
      mode == APPLE9_RA_LIVENESS_MEM || !num_blocks ||
      cross_words <= flat_word_limit / num_blocks;
   const bool use_sparse_cfg = (!use_compact && mode == APPLE9_RA_LIVENESS_GPR);
   const size_t row_words = use_compact ? cross_words : live_words;
   const size_t row_bytes = row_words * sizeof(BITSET_WORD);

   uint32_t *vreg_to_compact = NULL;
   uint32_t *compact_to_vreg = NULL;
   BITSET_WORD *live_in_flat = NULL;
   BITSET_WORD *live_out_flat = NULL;
   BITSET_WORD *edge_base = NULL;
   struct u_sparse_bitset *sparse_in = NULL;
   struct u_sparse_bitset *sparse_out = NULL;
   void *sparse_ctx = (info && cfg->gpr_out) ? mem_ctx : scratch_ctx;

   uint32_t *use_arr = util_dynarray_begin(&all_uses);
   uint32_t *def_arr = util_dynarray_begin(&all_defs);

   if (use_compact) {
      if (num_blocks &&
          (cross_words > UINT_MAX / num_blocks ||
           cross_words > SIZE_MAX / sizeof(BITSET_WORD) / num_blocks))
         goto fail;
      const unsigned total_words =
         (unsigned)MAX2((size_t)num_blocks * cross_words, (size_t)1);
      vreg_to_compact = ralloc_array(scratch_ctx, uint32_t, MAX2(vcount, 1u));
      compact_to_vreg = ralloc_array(scratch_ctx, uint32_t, MAX2(cross_count, 1u));
      live_in_flat = rzalloc_array(scratch_ctx, BITSET_WORD, total_words);
      live_out_flat = rzalloc_array(scratch_ctx, BITSET_WORD, total_words);
      edge_base = ralloc_array(scratch_ctx, BITSET_WORD, (unsigned)cross_words);
      if (!vreg_to_compact || !compact_to_vreg || !live_in_flat ||
          !live_out_flat || !edge_base)
         goto fail;
      memset(vreg_to_compact, 0xff, MAX2(vcount, 1u) * sizeof(uint32_t));

      unsigned cid_next = 0;
      for (size_t w = 0; w < live_words; ++w) {
         uint32_t word = cross_mask[w];
         while (word) {
            unsigned bit = u_bit_scan(&word);
            uint32_t v = (uint32_t)(w * BITSET_WORDBITS + bit);
            vreg_to_compact[v] = cid_next;
            compact_to_vreg[cid_next] = v;
            cid_next++;
         }
      }
      assert(cid_next == cross_count);

      for (unsigned b = 0; b < num_blocks; ++b) {
         uint32_t u_off = blk_use_off[b], u_cnt = blk_use_cnt[b];
         for (uint32_t k = 0; k < u_cnt; ++k)
            use_arr[u_off + k] = vreg_to_compact[use_arr[u_off + k]];
         uint32_t d_off = blk_def_off[b], d_cnt = blk_def_cnt[b];
         uint32_t kept = 0;
         for (uint32_t k = 0; k < d_cnt; ++k) {
            uint32_t cid = vreg_to_compact[def_arr[d_off + k]];
            if (cid != UINT32_MAX)
               def_arr[d_off + kept++] = cid;
         }
         blk_def_cnt[b] = kept;
      }
   } else if (use_sparse_cfg) {
      for (unsigned b = 0; b < num_blocks; ++b) {
         uint32_t d_off = blk_def_off[b], d_cnt = blk_def_cnt[b];
         uint32_t kept = 0;
         for (uint32_t k = 0; k < d_cnt; ++k) {
            uint32_t d = def_arr[d_off + k];
            if (BITSET_TEST(cross_mask, d))
               def_arr[d_off + kept++] = d;
         }
         blk_def_cnt[b] = kept;
      }
      if (cfg->gpr_out) {
         sparse_in = info->live_in;
         sparse_out = info->live_out;
      } else {
         sparse_in = rzalloc_array(scratch_ctx, struct u_sparse_bitset, num_blocks);
         sparse_out = rzalloc_array(scratch_ctx, struct u_sparse_bitset, num_blocks);
         if (!sparse_in || !sparse_out)
            goto fail;
      }
   } else {
      /* Oversized SPILL / VALIDATE CFG: operate directly on caller's dense arrays. */
      edge_base = ralloc_array(scratch_ctx, BITSET_WORD, (unsigned)live_words);
      if (!edge_base)
         goto fail;
   }

   u_worklist worklist;
   u_worklist_init(&worklist, num_blocks, scratch_ctx);
   if (unlikely(!worklist.present || !worklist.entries)) {
      u_worklist_fini(&worklist);
      goto fail;
   }

   for (unsigned b = 0; b < num_blocks; ++b) {
      struct agx_apple9_block *blk = cfg_blocks[b];
      if (!blk)
         continue;
      if (use_sparse_cfg && !cfg->gpr_out) {
         if (unlikely(!apple9_ra_sparse_bitset_init_checked(&sparse_in[b], vcount,
                                                            scratch_ctx) ||
                      !apple9_ra_sparse_bitset_init_checked(&sparse_out[b], vcount,
                                                            scratch_ctx))) {
            u_worklist_fini(&worklist);
            goto fail;
         }
      }
      if (blk_is_exit[b]) {
         BITSET_WORD *lo = use_sparse_cfg
                              ? NULL
                              : liveness_block_row(mode, use_compact,
                                                   live_out_flat, cross_words,
                                                   blk, true,
                                                   cfg->flat_live_out,
                                                   live_words);

         for (unsigned k = 0; k < p->live_out_count; ++k) {
            if (blk_has_abi_ret[b] &&
                (mode == APPLE9_RA_LIVENESS_SPILL ||
                 p->live_out_reg[k] != AGX_APPLE9_PHYS_INVALID))
               continue;
            uint32_t v = p->live_out[k];
            if (!liveness_val_tracked(p, cfg, pub_defs, v))
               continue;
            if (use_sparse_cfg) {
               if (unlikely(!apple9_ra_sparse_bitset_set_checked(&sparse_out[b], v))) {
                  u_worklist_fini(&worklist);
                  goto fail;
               }
            } else {
               BITSET_SET(lo, use_compact ? vreg_to_compact[v] : v);
            }
         }
      }
      u_worklist_push_head(&worklist, blk, cfg_index);
   }

   /* Pass 2: Backwards-may dataflow fixed point over compact (or fallback) bitsets. */
   while (!u_worklist_is_empty(&worklist)) {
      struct agx_apple9_block *blk =
         u_worklist_pop_head(&worklist, struct agx_apple9_block, cfg_index);
      const unsigned b = blk->cfg_index;
      const uint32_t u_off = blk_use_off[b], u_cnt = blk_use_cnt[b];
      const uint32_t d_off = blk_def_off[b], d_cnt = blk_def_cnt[b];
      const bool has_phis = agx_apple9_block_first_phi(blk) != NULL;

      if (!use_sparse_cfg) {
         BITSET_WORD *b_li = liveness_block_row(
            mode, use_compact, live_in_flat, cross_words, blk, false,
            cfg->flat_live_in, live_words);
         const BITSET_WORD *b_lo = liveness_block_row(
            mode, use_compact, live_out_flat, cross_words, blk, true,
            cfg->flat_live_out, live_words);
         memcpy(b_li, b_lo, row_bytes);
         for (uint32_t k = 0; k < d_cnt; ++k)
            BITSET_CLEAR(b_li, def_arr[d_off + k]);
         for (uint32_t k = 0; k < u_cnt; ++k)
            BITSET_SET(b_li, use_arr[u_off + k]);

         const BITSET_WORD *prop_base = b_li;
         if (has_phis) {
            memcpy(edge_base, b_li, row_bytes);
            agx_apple9_foreach_phi(blk, phi) {
               if (a9_dst_valid(phi->dst) &&
                   liveness_val_tracked(p, cfg, pub_defs, phi->dst.value)) {
                  uint32_t idx =
                     use_compact ? vreg_to_compact[phi->dst.value] : phi->dst.value;
                  if (idx != UINT32_MAX)
                     BITSET_CLEAR(edge_base, idx);
               }
            }
            prop_base = edge_base;
         }

         for (unsigned p_idx = 0; p_idx < blk->num_cfg_preds; ++p_idx) {
            struct agx_apple9_block *pred = blk->cfg_preds[p_idx];
            if (!pred || !pred->cfg_active)
               continue;
            BITSET_WORD *pred_lo = liveness_block_row(
               mode, use_compact, live_out_flat, cross_words, pred, true,
               cfg->flat_live_out, live_words);
            bool changed = flat_bitset_merge(pred_lo, prop_base, row_words);
            if (has_phis) {
               agx_apple9_foreach_phi(blk, phi) {
                  if (p_idx >= agx_apple9_vir_nr_srcs(phi))
                     continue;
                  uint32_t v = agx_apple9_vir_src(phi, p_idx);
                  if (liveness_val_tracked(p, cfg, pub_defs, v)) {
                     uint32_t idx = use_compact ? vreg_to_compact[v] : v;
                     if (!BITSET_TEST(pred_lo, idx)) {
                        BITSET_SET(pred_lo, idx);
                        changed = true;
                     }
                  }
               }
            }
            if (changed)
               u_worklist_push_tail(&worklist, pred, cfg_index);
         }
      } else {
         u_sparse_bitset_free(&sparse_in[b]);
         if (unlikely(!apple9_ra_sparse_bitset_dup_checked(&sparse_in[b],
                                                           &sparse_out[b],
                                                           sparse_ctx))) {
            u_worklist_fini(&worklist);
            goto fail;
         }
         for (uint32_t k = 0; k < d_cnt; ++k)
            u_sparse_bitset_clear(&sparse_in[b], def_arr[d_off + k]);
         for (uint32_t k = 0; k < u_cnt; ++k) {
            if (unlikely(!apple9_ra_sparse_bitset_set_checked(&sparse_in[b],
                                                              use_arr[u_off + k]))) {
               u_worklist_fini(&worklist);
               goto fail;
            }
         }

         struct u_sparse_bitset edge_sparse_base;
         if (has_phis) {
            if (unlikely(!apple9_ra_sparse_bitset_dup_checked(&edge_sparse_base,
                                                              &sparse_in[b],
                                                              scratch_ctx))) {
               u_worklist_fini(&worklist);
               goto fail;
            }
            agx_apple9_foreach_phi(blk, phi) {
               if (a9_dst_valid(phi->dst) &&
                   is_valid_gpr(p, pub_defs, phi->dst.value))
                  u_sparse_bitset_clear(&edge_sparse_base, phi->dst.value);
            }
         }

         struct u_sparse_bitset *prop_sparse =
            has_phis ? &edge_sparse_base : &sparse_in[b];
         for (unsigned p_idx = 0; p_idx < blk->num_cfg_preds; ++p_idx) {
            struct agx_apple9_block *pred = blk->cfg_preds[p_idx];
            assert(pred && pred->cfg_active);
            bool changed = false;
            if (unlikely(!sparse_bitset_merge_checked(&sparse_out[pred->cfg_index],
                                                      prop_sparse, &changed))) {
               if (has_phis)
                  u_sparse_bitset_free(&edge_sparse_base);
               u_worklist_fini(&worklist);
               goto fail;
            }
            if (has_phis) {
               agx_apple9_foreach_phi(blk, phi) {
                  if (p_idx >= agx_apple9_vir_nr_srcs(phi))
                     continue;
                  uint32_t v = agx_apple9_vir_src(phi, p_idx);
                  if (is_valid_gpr(p, pub_defs, v) &&
                      !u_sparse_bitset_test(&sparse_out[pred->cfg_index], v)) {
                     if (unlikely(!apple9_ra_sparse_bitset_set_checked(
                            &sparse_out[pred->cfg_index], v))) {
                        u_sparse_bitset_free(&edge_sparse_base);
                        u_worklist_fini(&worklist);
                        goto fail;
                     }
                     changed = true;
                  }
               }
            }
            if (changed)
               u_worklist_push_tail(&worklist, pred, cfg_index);
         }
         if (has_phis)
            u_sparse_bitset_free(&edge_sparse_base);
      }
   }

   /* Pass 3: Unpack converged live_in / live_out and optionally compute
    * kill_mask and peak 32-bit GPR pressure. */
   unsigned global_peak = 0;
   for (unsigned b = 0; b < num_blocks; ++b) {
      struct agx_apple9_block *blk = cfg_blocks[b];
      if (!blk)
         continue;

      unsigned cur = 0;
      if (mode == APPLE9_RA_LIVENESS_GPR) {
         if (use_compact) {
            const BITSET_WORD *li = live_in_flat + (size_t)b * cross_words;
            const BITSET_WORD *lo = live_out_flat + (size_t)b * cross_words;
            if (cfg->gpr_out) {
               if (unlikely(!flat_bitset_pack_sparse_compact(&info->live_in[b], li,
                                                             cross_words,
                                                             compact_to_vreg) ||
                            !flat_bitset_pack_sparse_compact(&info->live_out[b], lo,
                                                             cross_words,
                                                             compact_to_vreg))) {
                  u_worklist_fini(&worklist);
                  goto fail;
               }
            }
            liveness_apply_compact(work_live, lo, cross_words, compact_to_vreg,
                                   true, &cur);
         } else {
            U_SPARSE_BITSET_FOREACH_SET(&sparse_out[b], v) {
               BITSET_SET(work_live, v);
               cur++;
            }
         }

         unsigned block_peak = cur;
         for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(blk);
              I; I = agx_apple9_instr_prev(I)) {
            if (I->op == AGX_APPLE9_VIR_PHI) {
               clear_src_kills(I);
               continue;
            }
            unsigned cur_after = cur;
            unsigned unlive_defs = apple9_ra_liveness_step_instr(
               p, defs, pub_defs, work_live, I, true, &cur);
            block_peak = MAX2(block_peak, cur_after + unlive_defs);
            block_peak = MAX2(block_peak, cur);
         }

         if (use_compact) {
            liveness_apply_compact(work_live,
                                   live_in_flat + (size_t)b * cross_words,
                                   cross_words, compact_to_vreg, false, NULL);
         } else {
            U_SPARSE_BITSET_FOREACH_SET(&sparse_in[b], v) {
               BITSET_CLEAR(work_live, v);
            }
         }

         info->block_peak_gprs[b] = block_peak;
         global_peak = MAX2(global_peak, block_peak);
         continue;
      }

      if (mode == APPLE9_RA_LIVENESS_MEM) {
         BITSET_WORD *dst_out =
            cfg->flat_live_out + (size_t)b * cfg->flat_live_words;
         memset(dst_out, 0, cfg->flat_live_words * sizeof(BITSET_WORD));
         const BITSET_WORD *lo = live_out_flat + (size_t)b * cross_words;
         for (size_t w = 0; w < cross_words; ++w) {
            uint32_t word = lo[w];
            while (word) {
               unsigned bit = u_bit_scan(&word);
               uint32_t v = compact_to_vreg[w * BITSET_WORDBITS + bit];
               BITSET_SET(dst_out, cfg->mem_nodes[v]);
            }
         }
         continue;
      }

      /* SPILL / VALIDATE unpack */
      BITSET_WORD *dst_in = liveness_block_row(
         mode, false, NULL, 0, blk, false, cfg->flat_live_in, live_words);
      BITSET_WORD *dst_out = liveness_block_row(
         mode, false, NULL, 0, blk, true, cfg->flat_live_out, live_words);

      if (use_compact) {
         const BITSET_WORD *li = live_in_flat + (size_t)b * cross_words;
         const BITSET_WORD *lo = live_out_flat + (size_t)b * cross_words;
         liveness_apply_compact(dst_in, li, cross_words, compact_to_vreg, true,
                                NULL);
         liveness_apply_compact(dst_out, lo, cross_words, compact_to_vreg, true,
                                NULL);
         if (cfg->set_kills)
            liveness_apply_compact(work_live, lo, cross_words, compact_to_vreg,
                                   true, NULL);
      } else if (cfg->set_kills) {
         memcpy(work_live, dst_out, live_bytes);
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

            uint32_t dests[8];
            unsigned nd = liveness_instr_defs(p, cfg, pub_defs, I, dests);
            for (unsigned d = 0; d < nd; ++d)
               BITSET_CLEAR(work_live, dests[d]);

            if (I->op == AGX_APPLE9_VIR_ABI_RETURN) {
               for (unsigned k = 0; k < p->live_out_count; ++k) {
                  uint32_t v = p->live_out[k];
                  if (liveness_val_tracked(p, cfg, pub_defs, v))
                     BITSET_SET(work_live, v);
               }
               continue;
            }

            clear_src_kills(I);
            unsigned nr_srcs = agx_apple9_vir_nr_srcs(I);
            for (unsigned s = 0; s < nr_srcs; ++s) {
               uint32_t v = agx_apple9_vir_src(I, s);
               if (!liveness_val_tracked(p, cfg, pub_defs, v))
                  continue;
               if (s < AGX_APPLE9_MAX_VIR_SRCS)
                  agx_apple9_vir_set_src_killed(I, s, !BITSET_TEST(work_live, v));
               BITSET_SET(work_live, v);
            }
         }

         if (use_compact) {
            liveness_apply_compact(work_live,
                                   live_in_flat + (size_t)b * cross_words,
                                   cross_words, compact_to_vreg, false, NULL);
         } else {
            memset(work_live, 0, live_bytes);
         }
      }
   }

   if (info) {
      info->peak_live_gprs = global_peak;
      p->peak_live_gprs = global_peak;
      if (!cfg->gpr_out)
         memset(&local_info, 0, sizeof(local_info));
   }

   u_worklist_fini(&worklist);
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
      .mode = APPLE9_RA_LIVENESS_GPR,
      .set_kills = true,
      .gpr_out = out,
   };
   return apple9_ra_liveness_run(p, &cfg);
}

unsigned
apple9_ra_calc_gpr_demand(const struct agx_apple9_vir_program *program,
                          const struct apple9_ra_liveness_info *liveness,
                          const struct apple9_ra_spill_state *spill,
                          unsigned reserved, unsigned *min_single_insn_out)
{
   unsigned max_demand = reserved;
   unsigned min_single = reserved;

   unsigned vcount = program->value_count;
   uint8_t *def_w = NULL;
   if (min_single_insn_out && vcount > 0) {
      def_w = malloc(vcount * sizeof(*def_w));
      if (def_w) {
         memset(def_w, 1, vcount * sizeof(*def_w));
         for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
            if (!b->cfg_active)
               continue;
            for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
                 ins; ins = agx_apple9_instr_next(ins)) {
               if (a9_dst_is_ssa(ins->dst) &&
                   ins->dst.value < vcount && ins->dst.comps > 1)
                  def_w[ins->dst.value] = ins->dst.comps;
            }
         }
      }
   }

   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (!b->cfg_active)
         continue;

      unsigned bi = b->cfg_index;
      unsigned demand = reserved;

      U_SPARSE_BITSET_FOREACH_SET(&liveness->live_in[bi], v) {
         if (!apple9_ra_value_is_mem(spill, v))
            demand += 1;
      }
      max_demand = MAX2(max_demand, demand);

      unsigned late_kill = 0;
      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op == AGX_APPLE9_VIR_PHI)
            continue;

         if (ins->op == AGX_APPLE9_VIR_ENTRY_REG) {
            max_demand = MAX2(max_demand, ins->immediate + 1u);
            min_single = MAX2(min_single, ins->immediate + 1u);
         } else if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
            for (unsigned k = 0; k < program->live_out_count; ++k) {
               if (program->live_out_reg[k] != AGX_APPLE9_PHYS_INVALID) {
                  max_demand = MAX2(max_demand, program->live_out_reg[k] + 1u);
                  min_single = MAX2(min_single, program->live_out_reg[k] + 1u);
               }
            }
         }

         if (!agx_apple9_vir_is_pseudo(ins) &&
             ins->op != AGX_APPLE9_VIR_ENTRY_REG) {
            if (a9_dst_is_ssa(ins->dst) &&
                !apple9_ra_value_is_mem(spill, ins->dst.value)) {
               max_demand = MAX2(max_demand, reserved + ins->dst.comps);
            }
            for (unsigned s = 0; s < ins->nr_srcs; ) {
               unsigned w = apple9_ra_source_width(ins, s);
               struct a9_src src = a9_src_at(ins, s);
               if (a9_src_is_ssa(src) &&
                   !apple9_ra_value_is_mem(spill, src.value)) {
                  max_demand = MAX2(max_demand, reserved + w);
               }
               s += w;
            }
         }

         if (demand > reserved + late_kill)
            demand -= late_kill;
         else
            demand = reserved;
         late_kill = 0;

         /* Count single-instruction footprint (for force_spill floor). */
         unsigned insn_need = reserved;
         if (a9_dst_is_ssa(ins->dst) &&
             !apple9_ra_value_is_mem(spill, ins->dst.value)) {
            insn_need += ins->dst.comps;
         }

         if (ins->op == AGX_APPLE9_VIR_SPLIT) {
            unsigned comps = ins->dst.comps;
            const bool zero_copy = ins->nr_srcs >= 1 && a9_src_at(ins, 0).kill;
            if (zero_copy) {
               /* Zero-copy coalesced VIR_SPLIT reuses the killed source tuple
                * GPRs directly without needing simultaneous extra registers. */
               uint32_t s0 = agx_apple9_vir_src(ins, 0);
               for (unsigned c = 0; c < comps; ++c) {
                  if (s0 != AGX_APPLE9_VREG_INVALID &&
                      !apple9_ra_value_is_mem(spill, s0 + c) &&
                      demand > reserved)
                     demand -= 1;
               }
            }
            for (unsigned c = 0; c < comps; ++c) {
               if (ins->dst.dead_mask & (1u << c))
                  continue;
               uint32_t dv = ins->dst.value + c;
               if (a9_dst_is_ssa(ins->dst) &&
                   !apple9_ra_value_is_mem(spill, dv))
                  demand += 1;
            }
            max_demand = MAX2(max_demand, demand);
            min_single = MAX2(min_single, zero_copy ? insn_need : insn_need + comps);
            continue;
         }

         unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
         for (unsigned s = 0; s < nr_srcs; ++s) {
            struct a9_src src = a9_src_at(ins, s);
            if (!a9_src_is_ssa(src) ||
                apple9_ra_value_is_mem(spill, src.value))
               continue;
            uint32_t sv = src.value;
            bool dup = false;
            for (unsigned p = 0; p < s; ++p)
               dup |= (agx_apple9_vir_src(ins, p) == sv);
            if (dup)
               continue;
            unsigned sw = (def_w && sv < vcount) ? def_w[sv] : 1u;
            insn_need += sw;
            if (src.kill) {
               unsigned kw =
                  (ins->op == AGX_APPLE9_VIR_MOV && ins->dst.comps > 1 &&
                   nr_srcs == 1)
                     ? ins->dst.comps
                     : 1u;
               late_kill += kw;
            }
         }
         if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
            for (unsigned k = 0; k < program->live_out_count; ++k) {
               uint32_t sv = program->live_out[k];
               if (apple9_ra_value_is_mem(spill, sv))
                  continue;
               bool dup = false;
               for (unsigned p = 0; p < k; ++p)
                  dup |= (program->live_out[p] == sv);
               if (!dup) {
                  unsigned sw = (def_w && sv < vcount) ? def_w[sv] : 1u;
                  insn_need += sw;
               }
            }
         }

         if (a9_dst_is_ssa(ins->dst) &&
             !apple9_ra_value_is_mem(spill, ins->dst.value)) {
            for (unsigned c = 0; c < ins->dst.comps; ++c) {
               demand += 1;
               if (c < 8 && (ins->dst.dead_mask & (1u << c)))
                  late_kill += 1;
            }
         }

         max_demand = MAX2(max_demand, demand);
         min_single = MAX2(min_single, insn_need);
      }
   }

   free(def_w);
   if (min_single_insn_out)
      *min_single_insn_out = min_single;
   return max_demand;
}
