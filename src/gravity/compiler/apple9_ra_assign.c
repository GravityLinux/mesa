/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 *
 * Native Apple9 SSA Register Allocator (Phase 2):
 * Operates directly on struct agx_apple9_vir_program in 32-bit GPR units
 * (0..95, 2 uint64_t bitset words) + RA_MEM spill words (0..8191 = 32 KiB).
 */

#include "apple9_ra_internal.h"
#include "agx_apple9_ir_priv.h"
#include "apple9_ra_sched.h"
#include "agx_debug.h"

#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/sparse_bitset.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * SSA Helpers & Pre-RA Preparation (Identity Copies, Tuples, Clobbers)
 * ========================================================================= */

static struct agx_apple9_vir_instr *
a9_emit_ssa_before(struct agx_apple9_vir_program *program,
                   struct agx_apple9_block *blk,
                   struct agx_apple9_vir_instr *before,
                   enum agx_apple9_vir_opcode op, uint32_t dst_base,
                   unsigned width, const uint32_t *srcs, unsigned nr_srcs)
{
   struct agx_apple9_block *saved = program->current_block;
   program->current_block = blk;
   bool emitted = agx_apple9_vir_emit_side_effect(program, op, srcs, nr_srcs, 0);
   program->current_block = saved;
   if (!emitted)
      return NULL;
   struct agx_apple9_vir_instr *ins = agx_apple9_block_last_instr(blk);
   ins->dst = a9_dst_ssa(dst_base, (uint8_t)width);
   if (before)
      agx_apple9_vir_move_before(program, ins, before);
   return ins;
}

static void
a9_insert_phi_after_prefix(struct agx_apple9_vir_program *program,
                           struct agx_apple9_block *block,
                           struct agx_apple9_vir_instr *phi)
{
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(block);
        I; I = agx_apple9_instr_next(I)) {
      if (I != phi && !agx_apple9_is_block_entry_prefix(I)) {
         agx_apple9_vir_move_before(program, phi, I);
         return;
      }
   }
   agx_apple9_vir_move_to_block_start(program, phi, block);
}

static inline uint32_t
a9_canon_find(const uint32_t *canon, uint32_t v)
{
   while (canon[v] != v)
      v = canon[v];
   return v;
}

/* Strip DEVICE_ATOMIC_RESULT pseudos and fold non-publication identity copies
 * (`IOR d, s, s`) away before register allocation. */
static bool
a9_strip_and_eliminate_copies(struct agx_apple9_vir_program *program)
{
   unsigned vcount = program->value_count;
   void *tmp = NULL;
   BITSET_WORD *pub_ssa = NULL;
   uint32_t *canon = NULL;
   bool removed = false;

   if (vcount && program->instruction_count) {
      tmp = ralloc_context(NULL);
      pub_ssa = tmp ? BITSET_RZALLOC(tmp, vcount) : NULL;
      if (!pub_ssa) {
         ralloc_free(tmp);
         return false;
      }
      agx_apple9_collect_pub_ssa(program, pub_ssa);
   }

   agx_apple9_foreach_block(program, blk) {
      agx_apple9_foreach_instr_in_block_safe(blk, ins) {
         if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
            agx_apple9_vir_remove(program, ins);
            continue;
         }
         if (!pub_ssa || !agx_apple9_vir_is_identity_ior(ins) ||
             !a9_src_is_ssa(ins->srcs[0]) || !a9_dst_is_ssa(ins->dst) ||
             ins->dst.comps != 1 || ins->memory_volatile ||
             a9_instr_has_src_mods(ins))
            continue;
         uint32_t d = ins->dst.value, s = ins->srcs[0].value;
         if (d >= vcount || s >= vcount || d == s ||
             BITSET_TEST(pub_ssa, d) || BITSET_TEST(pub_ssa, s))
            continue;
         if (!canon) {
            canon = ralloc_array(tmp, uint32_t, vcount);
            if (!canon) {
               ralloc_free(tmp);
               return false;
            }
            for (unsigned v = 0; v < vcount; ++v)
               canon[v] = v;
         }
         uint32_t root = a9_canon_find(canon, s);
         if (root == d)
            continue;
         canon[d] = root;
         agx_apple9_vir_remove(program, ins);
         removed = true;
      }
   }

   if (removed) {
      for (unsigned v = 0; v < vcount; ++v)
         canon[v] = a9_canon_find(canon, v);
      agx_apple9_foreach_instr_global(program, _b, ins) {
         unsigned ns = agx_apple9_vir_nr_srcs(ins);
         for (unsigned s = 0; s < ns; ++s) {
            struct a9_src *sp = a9_src_ptr(ins, s);
            if (a9_src_is_ssa(*sp) && sp->value < vcount)
               sp->value = canon[sp->value];
         }
      }
   }
   ralloc_free(tmp);
   return true;
}

struct a9_tuple_cache_entry {
   uint32_t src[4];
   unsigned width, first, last;
   uint32_t dest_base;
};

static bool
a9_tuple_cache_find(struct a9_tuple_cache_entry *tuples, unsigned nr,
                    const uint32_t *srcs, unsigned width, unsigned pos,
                    uint32_t *base_out)
{
   for (unsigned t = 0; t < nr; ++t) {
      if (tuples[t].width == width && pos - tuples[t].last <= 64 &&
          pos - tuples[t].first <= 128 &&
          memcmp(tuples[t].src, srcs, width * sizeof(uint32_t)) == 0) {
         tuples[t].last = pos;
         *base_out = tuples[t].dest_base;
         return true;
      }
   }
   return false;
}

static void
a9_tuple_cache_insert(struct a9_tuple_cache_entry *tuples, unsigned *nr,
                      unsigned max_nr, const uint32_t *srcs, unsigned width,
                      unsigned pos, uint32_t base)
{
   unsigned slot = (*nr < max_nr) ? (*nr)++ : 0;
   if (slot == 0 && *nr == max_nr) {
      for (unsigned t = 1; t < *nr; ++t) {
         if (tuples[t].last < tuples[slot].last)
            slot = t;
      }
   }
   memcpy(tuples[slot].src, srcs, width * sizeof(uint32_t));
   tuples[slot].width = width;
   tuples[slot].first = tuples[slot].last = pos;
   tuples[slot].dest_base = base;
}

static bool
a9_prepare_tuples_and_clobbers(struct agx_apple9_vir_program *program,
                               struct apple9_ra_spill_state *spill,
                               bool do_clobbers, const char **error)
{
   if (program->instruction_count == 0)
      return true;

   unsigned def_cap = MAX2(program->value_count, 64u);
   struct agx_apple9_vir_instr **defs = calloc(def_cap, sizeof(*defs));
   if (!defs) {
      *error = "out of memory preparing VIR tuples";
      return false;
   }
   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (!a9_dst_is_ssa(ins->dst))
         continue;
      for (unsigned c = 0; c < ins->dst.comps && ins->dst.value + c < def_cap; ++c)
         defs[ins->dst.value + c] = ins;
   }

   bool ok = true;
   agx_apple9_foreach_block(program, blk) {
      if (!ok || !blk->cfg_active)
         continue;

      struct a9_tuple_cache_entry tuples[32];
      unsigned nr_tuples = 0, pos = 0;

      agx_apple9_foreach_instr_in_block_safe(blk, ins) {
         unsigned cur_pos = pos++;
         if (!ok)
            break;
         if (ins->op == AGX_APPLE9_VIR_PHI || agx_apple9_vir_is_pseudo(ins))
            continue;

         for (unsigned s = 0; s < ins->nr_srcs; ) {
            unsigned width = apple9_ra_source_width(ins, s);
            if (s + width > ins->nr_srcs) {
               *error = "source tuple width exceeds nr_srcs";
               ok = false;
               break;
            }

            struct a9_src s0_src = a9_src_at(ins, s);
            uint32_t s0 = s0_src.value;
            const struct agx_apple9_vir_instr *def =
               (a9_src_is_ssa(s0_src) && s0 < def_cap) ? defs[s0] : NULL;
            if (!a9_src_is_ssa(s0_src) || (def && agx_apple9_vir_publishes(def))) {
               s += width;
               continue;
            }

            const bool is_clobber = agx_apple9_instr_clobbers_src(ins, s);
            if (width == 1) {
               if (do_clobbers && is_clobber) {
                  uint32_t copy_v = 0;
                  if (!apple9_ra_vir_grow_values(program, spill, 1, &copy_v) ||
                      !a9_emit_ssa_before(program, blk, ins, AGX_APPLE9_VIR_MOV,
                                          copy_v, 1, &s0, 1)) {
                     *error = "out of memory emitting clobber VIR_MOV";
                     ok = false;
                     break;
                  }
                  a9_src_ptr(ins, s)->value = copy_v;
               }
               s += 1;
               continue;
            }

            const bool is_load = agx_apple9_device_load_is_indirect(ins) ||
                                 agx_apple9_device_load_is_pointer(ins);
            bool is_existing =
               !is_clobber && def && def->op != AGX_APPLE9_VIR_SPLIT &&
               a9_dst_valid(def->dst) && def->dst.value == s0 &&
               (is_load ? def->dst.comps >= width : def->dst.comps == width);
            for (unsigned c = 1; is_existing && c < width; ++c) {
               struct a9_src sc = a9_src_at(ins, s + c);
               is_existing &= (a9_src_is_ssa(sc) && sc.value == s0 + c);
            }

            const bool shared = !is_clobber && width <= 4;
            uint32_t csrcs[4], base = s0;
            bool rewrite_base = false;

            if (is_existing) {
               if (shared && def->op == AGX_APPLE9_VIR_COLLECT &&
                   def->nr_srcs == width && agx_apple9_instr_block(def) == blk) {
                  for (unsigned c = 0; c < width; ++c)
                     csrcs[c] = a9_src_at(def, c).value;
                  if (a9_tuple_cache_find(tuples, nr_tuples, csrcs, width,
                                          cur_pos, &base))
                     rewrite_base = true;
                  else
                     a9_tuple_cache_insert(tuples, &nr_tuples, ARRAY_SIZE(tuples),
                                           csrcs, width, cur_pos, def->dst.value);
               }
            } else {
               for (unsigned c = 0; c < width; ++c)
                  csrcs[c] = a9_src_at(ins, s + c).value;
               if (!shared || !a9_tuple_cache_find(tuples, nr_tuples, csrcs,
                                                   width, cur_pos, &base)) {
                  if (!apple9_ra_vir_grow_values(program, spill, width, &base) ||
                      !a9_emit_ssa_before(program, blk, ins,
                                          AGX_APPLE9_VIR_COLLECT, base, width,
                                          csrcs, width)) {
                     *error = "out of memory emitting VIR_COLLECT";
                     ok = false;
                     break;
                  }
                  if (shared)
                     a9_tuple_cache_insert(tuples, &nr_tuples, ARRAY_SIZE(tuples),
                                           csrcs, width, cur_pos, base);
               }
               rewrite_base = true;
            }

            for (unsigned c = 0; c < width; ++c) {
               struct a9_src *sp = a9_src_ptr(ins, s + c);
               if (rewrite_base)
                  sp->value = base + c;
               if (is_existing && is_load)
                  sp->retain = 1;
            }
            s += width;
         }
      }
   }

   free(defs);
   return ok;
}

/* =========================================================================
 * RPO Ordering & Phi Web Coalescing Interference
 * ========================================================================= */

static bool
a9_compute_rpo(struct agx_apple9_block *const *cfg_blocks, unsigned n,
               unsigned *rpo_out)
{
   void *tmp = ralloc_context(NULL);
   unsigned *po_arr = tmp ? ralloc_array(tmp, unsigned, n) : NULL;
   unsigned *dfs_blk = tmp ? ralloc_array(tmp, unsigned, n) : NULL;
   uint8_t *dfs_edge = tmp ? ralloc_array(tmp, uint8_t, n) : NULL;
   bool *seen = tmp ? rzalloc_array(tmp, bool, n) : NULL;
   if (!po_arr || !dfs_blk || !dfs_edge || !seen) {
      ralloc_free(tmp);
      return false;
   }

   unsigned sp = 1, po = 0;
   seen[0] = true;
   dfs_blk[0] = 0;
   dfs_edge[0] = 0;
   while (sp > 0) {
      unsigned cur = dfs_blk[sp - 1];
      uint8_t edge = dfs_edge[sp - 1];
      if (edge < 2) {
         dfs_edge[sp - 1] = edge + 1;
         struct agx_apple9_block *succ = cfg_blocks[cur]->cfg_succs[edge];
         if (succ && succ->cfg_active && !seen[succ->cfg_index]) {
            seen[succ->cfg_index] = true;
            dfs_blk[sp] = succ->cfg_index;
            dfs_edge[sp++] = 0;
         }
      } else {
         po_arr[po++] = cur;
         --sp;
      }
   }
   for (unsigned i = 0; i < n; ++i) {
      if (!seen[i])
         po_arr[po++] = i;
   }
   for (unsigned i = 0; i < n; ++i)
      rpo_out[i] = po_arr[n - 1 - i];
   ralloc_free(tmp);
   return true;
}

struct a9_phi_web_node { uint32_t parent; uint8_t rank; };
struct a9_phi_preference { struct a9_phi_preference *next; uint32_t other_ssa; uint64_t weight; };
struct a9_phi_web_members { uint32_t head, tail, next; unsigned count; struct a9_phi_preference *constant; };
struct a9_phi_dead_dest { struct a9_phi_dead_dest *next; uint32_t dst_ssa; };
struct a9_phi_dead_group {
   struct a9_phi_dead_group *next;
   struct agx_apple9_block *succ, *pred;
   struct a9_phi_dead_dest *dests;
   uint64_t weight;
};
struct a9_phi_reg_pref { unsigned reg; uint64_t dead, edge, affinity; };
struct a9_placement_cost {
   uint64_t dead, edge, affinity;
   unsigned moves, collect, async_waw, compact_r64, bank_conflict, reg;
};

#define A9_FMA_MAX_PEERS 8u
struct a9_fma_peers { uint32_t peer[A9_FMA_MAX_PEERS]; uint8_t weight[A9_FMA_MAX_PEERS]; uint8_t count; };

static inline bool
a9_is_coalescable_mov(const struct agx_apple9_vir_instr *ins)
{
   return (ins->op == AGX_APPLE9_VIR_MOV ||
           ins->op == AGX_APPLE9_VIR_ZERO_HI16) &&
          ins->dst.comps == 1 && ins->nr_srcs == 1 &&
          a9_src_is_ssa(ins->srcs[0]);
}

static unsigned
phi_web_find(struct a9_phi_web_node *web, unsigned x)
{
   unsigned root = x;
   while (web[root].parent != root)
      root = web[root].parent;
   while (web[x].parent != x) {
      unsigned next = web[x].parent;
      web[x].parent = root;
      x = next;
   }
   return root;
}

static void
phi_web_union_noninterfering(struct a9_phi_web_node *web,
                             struct a9_phi_web_members *members,
                             struct u_sparse_bitset *interference,
                             unsigned nr_ssa, unsigned x, unsigned y)
{
   x = phi_web_find(web, x);
   y = phi_web_find(web, y);
   if (x == y)
      return;
   if (members[x].count > members[y].count)
      SWAP(x, y);

   for (uint32_t v = members[x].head; v != UINT32_MAX; v = members[v].next) {
      if (v >= nr_ssa)
         continue;
      U_SPARSE_BITSET_FOREACH_SET(&interference[v], other) {
         if (phi_web_find(web, other) == y)
            return;
      }
   }

   if (web[x].rank < web[y].rank)
      SWAP(x, y);
   web[y].parent = x;
   if (web[x].rank == web[y].rank)
      web[x].rank++;
   members[members[x].tail].next = members[y].head;
   members[x].tail = members[y].tail;
   members[x].count += members[y].count;
}

static bool
a9_add_interf_edges(struct u_sparse_bitset *graph,
                    struct u_sparse_bitset *live, uint32_t v)
{
   U_SPARSE_BITSET_FOREACH_SET(live, other) {
      if (v != other &&
          unlikely(!apple9_ra_sparse_bitset_set_checked(&graph[v], other) ||
                   !apple9_ra_sparse_bitset_set_checked(&graph[other], v)))
         return false;
   }
   return true;
}

static struct u_sparse_bitset *
build_phi_web_interference(const struct agx_apple9_vir_program *program,
                           struct agx_apple9_block *const *cfg_blocks,
                           const struct apple9_ra_liveness_info *liveness,
                           const struct apple9_ra_spill_state *spill,
                           const BITSET_WORD *constants, void *memctx)
{
   unsigned n = program->value_count, alloc = MAX2(n, 1u);
   BITSET_WORD *part = BITSET_RZALLOC(memctx, alloc);
   struct u_sparse_bitset *graph =
      rzalloc_array(memctx, struct u_sparse_bitset, alloc);
   if (!part || !graph)
      return NULL;
   for (unsigned i = 0; i < alloc; ++i) {
      if (unlikely(!apple9_ra_sparse_bitset_init_checked(&graph[i], alloc, memctx)))
         return NULL;
   }

   for (unsigned bi = 0; bi < program->num_cfg_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *ins =
              agx_apple9_block_first_instr(cfg_blocks[bi]);
           ins; ins = agx_apple9_instr_next(ins)) {
         bool is_phi = (ins->op == AGX_APPLE9_VIR_PHI);
         bool is_mov = (ins->op == AGX_APPLE9_VIR_MOV && ins->dst.comps == 1 &&
                        ins->nr_srcs == 1 && a9_src_is_ssa(ins->srcs[0]));
         if ((!is_phi && !is_mov) || !a9_dst_is_ssa(ins->dst))
            continue;
         uint32_t dv = ins->dst.value;
         if (dv >= n || apple9_ra_value_is_mem(spill, dv))
            continue;
         if (is_mov) {
            uint32_t sv = ins->srcs[0].value;
            if (sv >= n || apple9_ra_value_is_mem(spill, sv))
               continue;
         }
         BITSET_SET(part, dv);
         unsigned ns = agx_apple9_vir_nr_srcs(ins);
         for (unsigned s = 0; s < ns; ++s) {
            uint32_t sv = agx_apple9_vir_src(ins, s);
            if (sv < n && !apple9_ra_value_is_mem(spill, sv) &&
                !BITSET_TEST(constants, sv))
               BITSET_SET(part, sv);
         }
      }
   }

   struct u_sparse_bitset live;
   if (unlikely(!apple9_ra_sparse_bitset_init_checked(&live, alloc, memctx)))
      return NULL;

   for (unsigned bi = 0; bi < program->num_cfg_blocks; ++bi) {
      struct agx_apple9_block *b = cfg_blocks[bi];
      U_SPARSE_BITSET_FOREACH_SET(&liveness->live_out[bi], v) {
         if (v < n && BITSET_TEST(part, v) &&
             unlikely(!apple9_ra_sparse_bitset_set_checked(&live, v)))
            goto fail;
      }

      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_last_instr(b);
           ins; ins = agx_apple9_instr_prev(ins)) {
         if (ins->op == AGX_APPLE9_VIR_PHI)
            continue;
         if (a9_dst_is_ssa(ins->dst)) {
            for (unsigned c = 0; c < ins->dst.comps; ++c) {
               uint32_t dv = ins->dst.value + c;
               if (dv < n && BITSET_TEST(part, dv) &&
                   unlikely(!apple9_ra_sparse_bitset_set_checked(&live, dv)))
                  goto fail;
            }
            for (unsigned c = 0; c < ins->dst.comps; ++c) {
               uint32_t dv = ins->dst.value + c;
               if (dv < n && BITSET_TEST(part, dv) &&
                   !a9_add_interf_edges(graph, &live, dv))
                  goto fail;
            }
            for (unsigned c = 0; c < ins->dst.comps && ins->dst.value + c < n; ++c)
               u_sparse_bitset_clear(&live, ins->dst.value + c);
         }
         unsigned ns = agx_apple9_vir_nr_srcs(ins);
         for (unsigned s = 0; s < ns; ++s) {
            uint32_t sv = agx_apple9_vir_src(ins, s);
            if (sv < n && BITSET_TEST(part, sv) &&
                unlikely(!apple9_ra_sparse_bitset_set_checked(&live, sv)))
               goto fail;
         }
      }

      agx_apple9_foreach_phi(b, phi) {
         uint32_t v = phi->dst.value;
         if (a9_dst_valid(phi->dst) && v < n && BITSET_TEST(part, v) &&
             unlikely(!apple9_ra_sparse_bitset_set_checked(&live, v)))
            goto fail;
      }
      agx_apple9_foreach_phi(b, phi) {
         uint32_t v = phi->dst.value;
         if (a9_dst_valid(phi->dst) && v < n && BITSET_TEST(part, v) &&
             !a9_add_interf_edges(graph, &live, v))
            goto fail;
      }
      u_sparse_bitset_clear_all(&live);
   }

   u_sparse_bitset_free(&live);
   return graph;

fail:
   u_sparse_bitset_free(&live);
   return NULL;
}

/* =========================================================================
 * Dominance-Order SSA Assignment Context & Placement Scoring
 * ========================================================================= */

struct a9_split_entry { uint32_t orig_v, cur_v; };
struct a9_synth_phi { uint32_t orig_v; struct agx_apple9_vir_instr *phi; };
struct a9_collect_ref {
   uint32_t src[AGX_APPLE9_MAX_VIR_SRCS];
   uint8_t nr_srcs, dest_components;
   unsigned weight;
   struct a9_collect_ref *next;
};

struct a9_ra_ctx {
   void *memctx;
   struct agx_apple9_vir_program *program;
   struct apple9_ra_spill_state *spill;
   const struct apple9_ra_liveness_info *liveness;
   struct agx_apple9_block **cfg_blocks;
   unsigned num_cfg_blocks, orig_vcount, bound, reserved, reg_count;
   bool any_split, needs_spill_headroom;
   const char *error;

   unsigned val_cap;
   uint8_t *phys;
   uint32_t *orig_ssa, *last_reg;
   BITSET_WORD *visited;

   uint64_t used_gprs[2], pinned[2];
   uint32_t reg_to_ssa[AGX_APPLE9_GPR_COUNT];

   struct { uint64_t live[2], dead[2]; bool active; } async_pending[6];
   unsigned async_next;
   uint64_t async_dead_gprs[2];

   uint32_t *cur_ssa;
   struct util_dynarray active_splits;
   struct util_dynarray *block_splits_out, *block_synth_phis;
   bool *block_visited;

   struct a9_phi_web_node *phi_web;
   struct a9_phi_web_members *web_members;
   struct a9_phi_preference **phi_prefs;
   struct a9_phi_dead_group **dead_groups;
   uint64_t *phi_weights;
   struct a9_collect_ref **collect_refs;
   uint8_t *precolor_hint;

   uint32_t affinity_ssa;
   unsigned affinity_reg, reg_prefs_count;
   struct a9_phi_reg_pref reg_prefs[AGX_APPLE9_GPR_COUNT];
   int16_t reg_pref_index[AGX_APPLE9_GPR_COUNT];
   uint64_t dead_total, edge_total, affinity_total;
   unsigned bank_conflict[3], bank_conflict_min;

   struct a9_fma_peers *fma_peers;
   unsigned fma_peers_count;
   BITSET_WORD *compact_alu;

   struct agx_apple9_block *cur_block;
   struct agx_apple9_vir_instr *cur_instr;

   /* Reusable per-block VIR_COLLECT bypass use/kill list heads per orig_v. */
   uint32_t *blk_use_head, *blk_use_tail, *blk_kill_head, *blk_kill_tail;
};

static inline bool
a9_ctx_fail(struct a9_ra_ctx *rctx, const char *msg, bool headroom)
{
   rctx->needs_spill_headroom |= headroom;
   rctx->error = msg;
   return false;
}

static bool
a9_ra_ensure_val_cap(struct a9_ra_ctx *rctx, unsigned needed)
{
   if (needed <= rctx->val_cap)
      return true;
   if (needed > UINT32_MAX / 2u ||
       (size_t)needed > SIZE_MAX / (2u * sizeof(uint32_t)))
      return a9_ctx_fail(rctx, "RA value table size overflow", false);
   unsigned old_cap = rctx->val_cap;
   unsigned new_cap = MAX2(old_cap ? old_cap * 2u : 64u, needed);
   unsigned old_words = old_cap ? BITSET_WORDS(old_cap) : 0u;
   unsigned new_words = BITSET_WORDS(new_cap);

   uint8_t *phys = reralloc(rctx->memctx, rctx->phys, uint8_t, new_cap);
   uint32_t *orig = phys ? reralloc(rctx->memctx, rctx->orig_ssa, uint32_t, new_cap) : NULL;
   uint32_t *last = orig ? reralloc(rctx->memctx, rctx->last_reg, uint32_t, new_cap) : NULL;
   BITSET_WORD *vis = last ? reralloc(rctx->memctx, rctx->visited, BITSET_WORD, new_words) : NULL;
   if (phys) rctx->phys = phys;
   if (orig) rctx->orig_ssa = orig;
   if (last) rctx->last_reg = last;
   if (vis) rctx->visited = vis;
   if (!vis)
      return a9_ctx_fail(rctx, "out of memory growing RA value tables", false);

   memset(phys + old_cap, AGX_APPLE9_PHYS_INVALID, new_cap - old_cap);
   for (unsigned v = old_cap; v < new_cap; ++v) {
      orig[v] = v;
      last[v] = UINT32_MAX;
   }
   if (new_words > old_words)
      memset(vis + old_words, 0, (new_words - old_words) * sizeof(*vis));
   rctx->val_cap = new_cap;
   return true;
}

static bool
a9_ra_grow_values(struct a9_ra_ctx *rctx, unsigned extra, uint32_t *base_out)
{
   if (!apple9_ra_vir_grow_values(rctx->program, rctx->spill, extra, base_out))
      return a9_ctx_fail(rctx, "out of memory growing VIR values", false);
   return a9_ra_ensure_val_cap(rctx, rctx->program->value_count);
}

static inline uint32_t
a9_resolve_cur(const struct a9_ra_ctx *rctx, uint32_t v)
{
   return (v < rctx->orig_vcount) ? rctx->cur_ssa[v] : v;
}

static bool
a9_set_cur_ssa(struct a9_ra_ctx *rctx, uint32_t orig_v, uint32_t new_v)
{
   if (orig_v >= rctx->orig_vcount)
      return true;
   if (rctx->cur_ssa[orig_v] == orig_v && new_v != orig_v) {
      uint32_t *slot = util_dynarray_grow(&rctx->active_splits, uint32_t, 1);
      if (unlikely(!slot)) {
         rctx->error = "out of memory tracking active SSA splits";
         return false;
      }
      *slot = orig_v;
   }
   rctx->cur_ssa[orig_v] = new_v;
   return true;
}

static uint32_t
a9_lookup_block_out(const struct a9_ra_ctx *rctx, unsigned pred_idx, uint32_t orig_v)
{
   util_dynarray_foreach(&rctx->block_splits_out[pred_idx], struct a9_split_entry, e) {
      if (e->orig_v == orig_v)
         return e->cur_v;
   }
   return orig_v;
}

static inline void
a9_assign_gpr_val(struct a9_ra_ctx *rctx, uint32_t v, unsigned r)
{
   assert(r < rctx->bound && r < AGX_APPLE9_GPR_COUNT);
   rctx->phys[v] = (uint8_t)r;
   rctx->last_reg[v] = r;
   if (rctx->orig_ssa[v] < rctx->orig_vcount)
      rctx->last_reg[rctx->orig_ssa[v]] = r;
   BITSET_SET(rctx->visited, v);
   rctx->reg_count = MAX2(rctx->reg_count, r + 1u);
   rctx->affinity_ssa = UINT32_MAX;
}

static inline void
a9_occupy_gpr(struct a9_ra_ctx *rctx, uint32_t v, unsigned r)
{
   gpr_set(rctx->used_gprs, r);
   rctx->reg_to_ssa[r] = v;
   a9_assign_gpr_val(rctx, v, r);
}

static inline void
a9_release_gpr(struct a9_ra_ctx *rctx, unsigned r, uint32_t ssa)
{
   if (r < AGX_APPLE9_GPR_COUNT && rctx->reg_to_ssa[r] == ssa) {
      gpr_clear(rctx->used_gprs, r);
      rctx->reg_to_ssa[r] = AGX_APPLE9_VREG_INVALID;
   }
}

static inline unsigned
a9_collect_ref_lane(const struct a9_collect_ref *ref, uint32_t ssa)
{
   for (unsigned s = 0; s < ref->nr_srcs; ++s) {
      if (ref->src[s] == ssa)
         return s;
   }
   return UINT_MAX;
}

static unsigned
a9_collect_affinity(struct a9_ra_ctx *rctx, uint32_t ssa)
{
   if (ssa >= rctx->orig_vcount)
      return UINT_MAX;
   if (rctx->precolor_hint &&
       rctx->precolor_hint[ssa] != AGX_APPLE9_PHYS_INVALID)
      return rctx->precolor_hint[ssa];
   struct a9_collect_ref *refs = rctx->collect_refs[ssa];
   if (!refs)
      return UINT_MAX;

   unsigned best_reg = UINT_MAX, best_weight = 0;
   struct a9_collect_ref *top = NULL;
   for (struct a9_collect_ref *ref = refs; ref; ref = ref->next) {
      if (!top || ref->weight > top->weight)
         top = ref;
      unsigned ours = (ref->weight >= best_weight) ? a9_collect_ref_lane(ref, ssa)
                                                   : UINT_MAX;
      if (ours == UINT_MAX)
         continue;
      unsigned width = ref->dest_components;
      for (unsigned s = 0; s < ref->nr_srcs; ++s) {
         uint32_t other = ref->src[s];
         if (other == ssa || other >= rctx->val_cap ||
             !BITSET_TEST(rctx->visited, other) ||
             rctx->phys[other] == AGX_APPLE9_PHYS_INVALID ||
             rctx->phys[other] < s)
            continue;
         unsigned base = rctx->phys[other] - s;
         if (base >= rctx->reserved && base + width <= rctx->bound &&
             base + ours < rctx->bound &&
             (ref->weight > best_weight || !gpr_test(rctx->used_gprs, base + ours))) {
            best_weight = ref->weight;
            best_reg = base + ours;
         }
      }
   }
   if (best_reg != UINT_MAX)
      return best_reg;

   unsigned ours = top ? a9_collect_ref_lane(top, ssa) : UINT_MAX;
   if (ours != UINT_MAX) {
      for (unsigned base = rctx->reserved; base + top->dest_components <= rctx->bound; ++base) {
         if (!gpr_test_range(rctx->used_gprs, base, top->dest_components))
            return base + ours;
      }
   }
   return UINT_MAX;
}

static void
a9_add_reg_pref(struct a9_ra_ctx *rctx, unsigned reg, uint64_t edge,
                uint64_t affinity, uint64_t dead)
{
   if (reg >= AGX_APPLE9_GPR_COUNT)
      return;
   rctx->dead_total += dead;
   rctx->edge_total += edge;
   rctx->affinity_total += affinity;
   int16_t idx = rctx->reg_pref_index[reg];
   if (idx >= 0) {
      rctx->reg_prefs[idx].dead += dead;
      rctx->reg_prefs[idx].edge += edge;
      rctx->reg_prefs[idx].affinity += affinity;
      return;
   }
   unsigned pos = rctx->reg_prefs_count++;
   rctx->reg_pref_index[reg] = (int16_t)pos;
   rctx->reg_prefs[pos] = (struct a9_phi_reg_pref){reg, dead, edge, affinity};
}

static void
a9_cache_phi_prefs(struct a9_ra_ctx *rctx, uint32_t ssa)
{
   if (rctx->affinity_ssa == ssa)
      return;
   for (unsigned i = 0; i < rctx->reg_prefs_count; ++i)
      rctx->reg_pref_index[rctx->reg_prefs[i].reg] = -1;
   rctx->reg_prefs_count = 0;
   rctx->dead_total = rctx->edge_total = rctx->affinity_total = 0;
   memset(rctx->bank_conflict, 0, sizeof(rctx->bank_conflict));
   rctx->bank_conflict_min = 0;

   uint32_t orig = (ssa < rctx->val_cap) ? rctx->orig_ssa[ssa] : ssa;
   if (orig < rctx->orig_vcount) {
      for (struct a9_phi_preference *p = rctx->phi_prefs[orig]; p; p = p->next) {
         if (p->other_ssa < rctx->val_cap && rctx->last_reg[p->other_ssa] != UINT32_MAX)
            a9_add_reg_pref(rctx, rctx->last_reg[p->other_ssa], p->weight, 0, 0);
      }
      if (rctx->precolor_hint && rctx->precolor_hint[orig] != AGX_APPLE9_PHYS_INVALID)
         a9_add_reg_pref(rctx, rctx->precolor_hint[orig], 1ull << 20, 0, 0);

      unsigned root = phi_web_find(rctx->phi_web, orig);
      for (uint32_t v = rctx->web_members[root].head; v != UINT32_MAX;
           v = rctx->web_members[v].next) {
         if (v >= rctx->orig_vcount) {
            struct a9_phi_preference *p = rctx->web_members[v].constant;
            if (p && p->other_ssa < rctx->val_cap && rctx->last_reg[p->other_ssa] != UINT32_MAX)
               a9_add_reg_pref(rctx, rctx->last_reg[p->other_ssa], 0, p->weight, 0);
         } else if (v != orig) {
            if (rctx->last_reg[v] != UINT32_MAX)
               a9_add_reg_pref(rctx, rctx->last_reg[v], 0, rctx->phi_weights[v], 0);
            if (rctx->precolor_hint && rctx->precolor_hint[v] != AGX_APPLE9_PHYS_INVALID)
               a9_add_reg_pref(rctx, rctx->precolor_hint[v], 0, 1ull << 18, 0);
         }
      }

      for (struct a9_phi_dead_group *g = rctx->dead_groups[orig]; g; g = g->next) {
         uint64_t locs[2] = {0, 0};
         for (struct a9_phi_dead_dest *d = g->dests; d; d = d->next) {
            uint32_t dv = d->dst_ssa;
            if (dv < rctx->val_cap && rctx->last_reg[dv] != UINT32_MAX) {
               gpr_set(locs, rctx->last_reg[dv]);
            } else if (dv < rctx->orig_vcount) {
               unsigned droot = phi_web_find(rctx->phi_web, dv);
               for (uint32_t v = rctx->web_members[droot].head; v != UINT32_MAX;
                    v = rctx->web_members[v].next) {
                  if (v < rctx->orig_vcount && v != orig && rctx->last_reg[v] != UINT32_MAX)
                     gpr_set(locs, rctx->last_reg[v]);
               }
            }
         }
         for (unsigned w = 0; w < 2; ++w) {
            for (uint64_t bits = locs[w]; bits; )
               a9_add_reg_pref(rctx, (w * 64u) + u_bit_scan64(&bits), 0, 0, g->weight);
         }
      }

      if (rctx->fma_peers && root < rctx->fma_peers_count &&
          rctx->fma_peers[root].count > 0) {
         const struct a9_fma_peers *fp = &rctx->fma_peers[root];
         for (unsigned k = 0; k < fp->count; ++k) {
            unsigned pr = UINT_MAX, fallback = UINT_MAX;
            for (uint32_t v = rctx->web_members[fp->peer[k]].head;
                 v != UINT32_MAX; v = rctx->web_members[v].next) {
               if (v >= rctx->orig_vcount)
                  continue;
               uint32_t cur = a9_resolve_cur(rctx, v);
               if (cur < rctx->val_cap && rctx->phys[cur] < AGX_APPLE9_GPR_COUNT) {
                  unsigned cand = rctx->phys[cur];
                  if (gpr_test(rctx->used_gprs, cand) && rctx->reg_to_ssa[cand] == cur) {
                     pr = cand;
                     break;
                  }
                  if (fallback == UINT_MAX)
                     fallback = cand;
               }
               if (fallback == UINT_MAX && v < rctx->val_cap &&
                   rctx->last_reg[v] < AGX_APPLE9_GPR_COUNT)
                  fallback = rctx->last_reg[v];
            }
            if (pr == UINT_MAX)
               pr = fallback;
            if (pr < AGX_APPLE9_GPR_COUNT)
               rctx->bank_conflict[pr % 3u] += fp->weight[k];
         }
         rctx->bank_conflict_min =
            MIN3(rctx->bank_conflict[0], rctx->bank_conflict[1], rctx->bank_conflict[2]);
      }
   }

   rctx->affinity_reg = a9_collect_affinity(rctx, orig);
   rctx->affinity_ssa = ssa;
}

static bool
a9_placement_cheaper(struct a9_placement_cost a, struct a9_placement_cost b)
{
   if (a.moves != b.moves) return a.moves < b.moves;
   if (a.edge != b.edge) return a.edge < b.edge;
   if (a.dead != b.dead) return a.dead < b.dead;
   if (a.affinity != b.affinity) return a.affinity < b.affinity;
   if (a.collect != b.collect) return a.collect < b.collect;
   if (a.async_waw != b.async_waw) return a.async_waw < b.async_waw;
   if (a.compact_r64 != b.compact_r64) return a.compact_r64 < b.compact_r64;
   if (a.bank_conflict != b.bank_conflict) return a.bank_conflict < b.bank_conflict;
   return a.reg < b.reg;
}

/* =========================================================================
 * Acyclic SSA Live-Range Splitting, Window Selection & Victim Eviction
 * ========================================================================= */

static bool
a9_evict_register(struct a9_ra_ctx *rctx, unsigned r_victim,
                  const uint64_t forbid[2], struct agx_apple9_vir_instr *before)
{
   assert(gpr_test(rctx->used_gprs, r_victim) && !gpr_test(rctx->pinned, r_victim));
   uint32_t u = rctx->reg_to_ssa[r_victim];
   assert(u != AGX_APPLE9_VREG_INVALID && u < rctx->val_cap);

   unsigned r_free = UINT_MAX;
   for (unsigned r = rctx->reserved; r < rctx->bound; ++r) {
      if (!gpr_test(rctx->used_gprs, r) && !gpr_test(rctx->pinned, r) &&
          !gpr_test(forbid, r)) {
         r_free = r;
         break;
      }
   }
   if (r_free == UINT_MAX)
      return a9_ctx_fail(rctx, "no free GPR available for live-range eviction", true);

   uint32_t u_new = 0;
   if (!a9_ra_grow_values(rctx, 1, &u_new))
      return false;
   if (!a9_emit_ssa_before(rctx->program, rctx->cur_block, before,
                           AGX_APPLE9_VIR_MOV, u_new, 1, &u, 1))
      return a9_ctx_fail(rctx, "out of memory emitting eviction VIR_MOV", false);

   uint32_t orig_v = rctx->orig_ssa[u];
   rctx->orig_ssa[u_new] = orig_v;
   if (unlikely(!a9_set_cur_ssa(rctx, orig_v, u_new)))
      return false;
   rctx->any_split = true;

   a9_release_gpr(rctx, r_victim, u);
   a9_occupy_gpr(rctx, u_new, r_free);

   if (before) {
      unsigned nr_srcs = agx_apple9_vir_nr_srcs(before);
      for (unsigned s = 0; s < nr_srcs; ++s) {
         struct a9_src *sp = a9_src_ptr(before, s);
         if (a9_src_is_ssa(*sp) && sp->value == u)
            sp->value = u_new;
      }
   }
   return true;
}

static inline void
a9_window_mask_128(const uint64_t avail[2], unsigned width, unsigned first,
                   unsigned last, uint64_t out[2])
{
   uint64_t lo = avail[0], hi = avail[1];
   for (unsigned k = 1; k < width; ++k) {
      lo &= (k < 64u) ? ((avail[0] >> k) | (avail[1] << (64u - k)))
                      : (avail[1] >> (k - 64u));
      hi &= (k < 64u) ? (avail[1] >> k) : 0ull;
   }
   uint64_t r0 = (first < 64u)
                    ? ((~0ull << first) & (~0ull >> (63u - MIN2(last, 63u))))
                    : 0ull;
   uint64_t r1 = (last >= 64u)
                    ? ((~0ull << (first > 64u ? first - 64u : 0u)) &
                       (~0ull >> (63u - (last - 64u))))
                    : 0ull;
   out[0] = lo & r0;
   out[1] = hi & r1;
}

static unsigned
a9_choose_window(struct a9_ra_ctx *rctx, uint32_t ssa, unsigned width,
                 unsigned first, unsigned last, unsigned extra_hint_reg,
                 unsigned *moves_out)
{
   if (first > last || width == 0 || last + width > AGX_APPLE9_GPR_COUNT) {
      if (moves_out)
         *moves_out = UINT_MAX;
      return UINT_MAX;
   }

   a9_cache_phi_prefs(rctx, ssa);
   const unsigned hint = extra_hint_reg != UINT_MAX ? extra_hint_reg : rctx->affinity_reg;
   const uint32_t orig = (ssa < rctx->val_cap) ? rctx->orig_ssa[ssa] : ssa;
   const bool compact_alu = rctx->bound > 64u && rctx->compact_alu &&
                            orig < rctx->orig_vcount && BITSET_TEST(rctx->compact_alu, orig);

   uint64_t max_edge = 0, max_dead = 0, max_aff = 0;
   unsigned last_pref = UINT_MAX;
   for (unsigned i = 0; i < rctx->reg_prefs_count; ++i) {
      const struct a9_phi_reg_pref *p = &rctx->reg_prefs[i];
      max_edge = MAX2(max_edge, p->edge);
      max_dead = MAX2(max_dead, p->dead);
      max_aff = MAX2(max_aff, p->affinity);
      if (last_pref == UINT_MAX || p->reg > last_pref)
         last_pref = p->reg;
   }
   const struct a9_placement_cost base_floor = {
      .edge = rctx->edge_total - max_edge,
      .dead = rctx->dead_total - max_dead,
      .affinity = rctx->affinity_total - max_aff,
      .bank_conflict = (width == 1) ? rctx->bank_conflict_min : 0u,
   };

   const uint64_t free_avail[2] = {
      ~(rctx->used_gprs[0] | rctx->pinned[0]),
      ~(rctx->used_gprs[1] | rctx->pinned[1]),
   };
   uint64_t cand_mask[2];
   a9_window_mask_128(free_avail, width, first, last, cand_mask);
   const bool any_free = (cand_mask[0] | cand_mask[1]) != 0;
   if (!any_free) {
      const uint64_t unpinned[2] = {~rctx->pinned[0], ~rctx->pinned[1]};
      a9_window_mask_128(unpinned, width, first, last, cand_mask);
   }

   unsigned chosen = UINT_MAX;
   struct a9_placement_cost best = { .moves = UINT_MAX };
   for (unsigned w = 0; w < 2u; ++w) {
      for (uint64_t bits = cand_mask[w]; bits; ) {
         unsigned r = (w * 64u) + u_bit_scan64(&bits);
         if (chosen != UINT_MAX) {
            struct a9_placement_cost fl = base_floor;
            fl.reg = r;
            if (last_pref == UINT_MAX || r > last_pref) {
               fl.dead = rctx->dead_total;
               fl.edge = rctx->edge_total;
               fl.affinity = rctx->affinity_total;
            }
            fl.collect = (hint != UINT_MAX && hint < r);
            fl.compact_r64 = (compact_alu && r + width > 64u);
            if (a9_placement_cheaper(best, fl)) {
               w = 2u;
               break;
            }
         }

         struct a9_placement_cost cost = {
            .dead = rctx->dead_total, .edge = rctx->edge_total,
            .affinity = rctx->affinity_total,
            .collect = (hint != UINT_MAX && hint != r),
            .compact_r64 = (compact_alu && r + width > 64u),
            .bank_conflict = (width == 1) ? rctx->bank_conflict[r % 3u] : 0u,
            .reg = r,
         };
         int16_t idx = rctx->reg_pref_index[r];
         if (idx >= 0) {
            cost.dead -= rctx->reg_prefs[idx].dead;
            cost.edge -= rctx->reg_prefs[idx].edge;
            cost.affinity -= rctx->reg_prefs[idx].affinity;
         }
         for (unsigned c = 0; c < width; ++c) {
            cost.async_waw += gpr_test(rctx->async_dead_gprs, r + c);
            if (!any_free)
               cost.moves += gpr_test(rctx->used_gprs, r + c);
         }
         if (chosen == UINT_MAX || a9_placement_cheaper(cost, best)) {
            best = cost;
            chosen = r;
         }
      }
   }

   if (moves_out)
      *moves_out = (chosen != UINT_MAX) ? best.moves : UINT_MAX;
   return chosen;
}

static bool
a9_vacate_window(struct a9_ra_ctx *rctx, unsigned base, unsigned width,
                 struct agx_apple9_vir_instr *before)
{
   uint64_t forbid[2] = {0, 0};
   gpr_set_range(forbid, base, width);
   for (unsigned c = 0; c < width; ++c) {
      if (gpr_test(rctx->used_gprs, base + c) &&
          !a9_evict_register(rctx, base + c, forbid, before))
         return false;
   }
   return true;
}

/* =========================================================================
 * Instruction Operand Assignment (Constrained Sources + Destinations)
 * ========================================================================= */

static bool
a9_assign_constrained_sources(struct a9_ra_ctx *rctx,
                              struct agx_apple9_vir_instr *ins)
{
   const unsigned nr_srcs = MIN2((unsigned)ins->nr_srcs, AGX_APPLE9_MAX_VIR_SRCS);
   for (unsigned s = 0; s < nr_srcs; ) {
      unsigned w = apple9_ra_source_width(ins, s);
      if (w == 0 || w > 4 || s + w > nr_srcs)
         return a9_ctx_fail(rctx, "source tuple width exceeds instruction nr_srcs", false);
      struct a9_src s0_src = a9_src_at(ins, s);
      if (w == 1 || !a9_src_is_ssa(s0_src) ||
          apple9_ra_value_is_mem(rctx->spill, s0_src.value)) {
         s += w;
         continue;
      }

      uint32_t s0 = s0_src.value;
      unsigned base_r = rctx->phys[s0];
      bool ok_tuple = base_r < AGX_APPLE9_GPR_COUNT && base_r + w <= rctx->bound;
      for (unsigned k = 1; ok_tuple && k < w; ++k)
         ok_tuple &= (rctx->phys[a9_src_at(ins, s + k).value] == base_r + k);
      if (ok_tuple) {
         gpr_set_range(rctx->pinned, base_r, w);
         s += w;
         continue;
      }

      if (w > rctx->bound || rctx->reserved > rctx->bound - w)
         return a9_ctx_fail(rctx, "multi-word source tuple has no legal GPR window", false);
      unsigned first = rctx->reserved, last = rctx->bound - w, moves = 0;
      uint64_t saved_pin[2] = {rctx->pinned[0], rctx->pinned[1]};
      for (unsigned k = 0; k < w; ++k)
         gpr_set(rctx->pinned, rctx->phys[a9_src_at(ins, s + k).value]);
      unsigned r_dst = a9_choose_window(rctx, s0, w, first, last, UINT_MAX, &moves);
      rctx->pinned[0] = saved_pin[0];
      rctx->pinned[1] = saved_pin[1];
      if (r_dst == UINT_MAX)
         r_dst = a9_choose_window(rctx, s0, w, first, last, UINT_MAX, &moves);
      if (r_dst == UINT_MAX)
         return a9_ctx_fail(rctx, "multi-word source tuple constraints are unsatisfiable", true);
      if (moves > 0 && !a9_vacate_window(rctx, r_dst, w, ins))
         return false;

      uint32_t tbase = 0, csrcs[4];
      for (unsigned k = 0; k < w; ++k)
         csrcs[k] = a9_src_at(ins, s + k).value;
      if (!a9_ra_grow_values(rctx, w, &tbase))
         return false;
      struct agx_apple9_vir_instr *collect = a9_emit_ssa_before(
         rctx->program, rctx->cur_block, ins, AGX_APPLE9_VIR_COLLECT,
         tbase, w, csrcs, w);
      if (!collect)
         return a9_ctx_fail(rctx, "out of memory emitting tuple relocation VIR_COLLECT", false);

      for (unsigned k = 0; k < w && s + k < AGX_APPLE9_MAX_VIR_SRCS; ++k) {
         unsigned dst_s = s + k;
         if (agx_apple9_vir_src_killed(ins, dst_s)) {
            bool used_elsewhere = false;
            for (unsigned t = 0; t < nr_srcs; ++t) {
               struct a9_src ts = a9_src_at(ins, t);
               used_elsewhere |= ((t < s || t >= s + w) && a9_src_is_ssa(ts) &&
                                  ts.value == csrcs[k]);
            }
            if (!used_elsewhere) {
               agx_apple9_vir_set_src_killed(collect, k, true);
               a9_release_gpr(rctx, rctx->phys[csrcs[k]], csrcs[k]);
            }
         }
         struct a9_src *dsp = a9_src_ptr(ins, dst_s);
         dsp->value = tbase + k;
         dsp->kill = 1;
         dsp->retain = 0;
         gpr_set(rctx->pinned, r_dst + k);
         a9_occupy_gpr(rctx, tbase + k, r_dst + k);
      }
      rctx->any_split = true;
      s += w;
   }
   return true;
}

static bool
a9_assign_dest(struct a9_ra_ctx *rctx, struct agx_apple9_vir_instr *ins,
               uint16_t *reused_sources_out)
{
   *reused_sources_out = 0;
   if (!a9_dst_is_ssa(ins->dst))
      return true;
   if (apple9_ra_value_is_mem(rctx->spill, ins->dst.value)) {
      for (unsigned c = 0; c < ins->dst.comps; ++c)
         BITSET_SET(rctx->visited, ins->dst.value + c);
      return true;
   }

   unsigned w = ins->dst.comps;
   struct apple9_ra_operand_group dc = apple9_ra_dest_group(ins);
   if (w == 0 || w > rctx->bound || rctx->reserved > rctx->bound - w) {
      rctx->error = "destination operand has no aligned allocatable GPR window";
      return false;
   }
   unsigned first = rctx->reserved, last = rctx->bound - w;

   uint64_t reusable[2] = {0, 0};
   unsigned extra_hint = UINT_MAX;

   if ((ins->op == AGX_APPLE9_VIR_MOV || ins->op == AGX_APPLE9_VIR_ZERO_HI16) &&
       ins->nr_srcs >= 1 && w == 1 && a9_src_is_ssa(ins->srcs[0]) &&
       !apple9_ra_value_is_mem(rctx->spill, ins->srcs[0].value)) {
      unsigned sr = rctx->phys[ins->srcs[0].value];
      if (ins->srcs[0].kill && sr >= first && sr <= last) {
         gpr_set(reusable, sr);
         extra_hint = sr;
      }
   } else if (ins->op == AGX_APPLE9_VIR_COLLECT) {
      unsigned best_matches = 0;
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(ins, s);
         unsigned sr = rctx->phys[src.value];
         if (a9_src_is_ssa(src) &&
             !apple9_ra_value_is_mem(rctx->spill, src.value) && src.kill)
            gpr_set(reusable, sr);
         if (sr >= s && sr - s >= first && sr - s <= last) {
            unsigned matches = 0;
            for (unsigned k = 0; k < w; ++k)
               matches += (rctx->phys[a9_src_at(ins, k).value] == sr - s + k);
            if (matches > best_matches) {
               best_matches = matches;
               extra_hint = sr - s;
            }
         }
      }
   } else if (dc.reuse_killed) {
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(ins, s);
         if (!a9_src_is_ssa(src) ||
             apple9_ra_value_is_mem(rctx->spill, src.value) ||
             !src.kill || src.retain || agx_apple9_instr_clobbers_src(ins, s))
            continue;
         unsigned sr = rctx->phys[src.value];
         if ((w == 1) ? (sr >= first && sr <= last) : (sr < AGX_APPLE9_GPR_COUNT))
            gpr_set(reusable, sr);
      }
   }

   uint64_t saved_pin[2] = {rctx->pinned[0], rctx->pinned[1]};
   rctx->used_gprs[0] &= ~reusable[0];
   rctx->used_gprs[1] &= ~reusable[1];
   rctx->pinned[0] &= ~reusable[0];
   rctx->pinned[1] &= ~reusable[1];

   /* 4-byte compact FFMA requires 2-address reuse (<64, distinct from peers). */
   if (dc.reuse_killed && w == 1 && ins->op == AGX_APPLE9_VIR_FMA &&
       ins->nr_srcs == 3 && !ins->saturate &&
       !a9_instr_has_inline_srcs(ins) && !a9_instr_has_src_mods(ins)) {
      rctx->affinity_ssa = UINT32_MAX;
      a9_cache_phi_prefs(rctx, ins->dst.value);
      if (rctx->affinity_reg == UINT_MAX) {
         const unsigned r[3] = {
            rctx->phys[ins->srcs[0].value], rctx->phys[ins->srcs[1].value],
            rctx->phys[ins->srcs[2].value],
         };
         if (r[0] < 64u && r[1] < 64u && r[2] < 64u) {
            unsigned best_sr = UINT_MAX, best_bc = UINT_MAX;
            for (int s = 2; s >= 0; --s) {
               unsigned sr = r[s];
               if (sr == r[(s + 1) % 3] || sr == r[(s + 2) % 3] ||
                   !gpr_test(reusable, sr))
                  continue;
               unsigned bc = rctx->bank_conflict[sr % 3u];
               if (best_sr == UINT_MAX || bc < best_bc) {
                  best_sr = sr;
                  best_bc = bc;
               }
            }
            if (best_sr != UINT_MAX)
               extra_hint = best_sr;
         }
      }
   }

   unsigned moves = 0;
   unsigned chosen = a9_choose_window(rctx, ins->dst.value, w, first, last,
                                      extra_hint, &moves);
   rctx->used_gprs[0] |= reusable[0];
   rctx->used_gprs[1] |= reusable[1];
   rctx->pinned[0] = saved_pin[0];
   rctx->pinned[1] = saved_pin[1];

   if (chosen == UINT_MAX) {
      rctx->needs_spill_headroom = true;
      rctx->error = "could not find legal GPR window for instruction dest";
      return false;
   }
   if (moves > 0) {
      uint64_t forbid[2] = {0, 0};
      gpr_set_range(forbid, chosen, w);
      for (unsigned c = 0; c < w; ++c) {
         unsigned r = chosen + c;
         if (gpr_test(rctx->used_gprs, r) && !gpr_test(reusable, r) &&
             !a9_evict_register(rctx, r, forbid, ins))
            return false;
      }
   }

   uint16_t reused = 0;
   for (unsigned s = 0; s < ins->nr_srcs && s < AGX_APPLE9_MAX_VIR_SRCS; ++s) {
      struct a9_src src = a9_src_at(ins, s);
      if (a9_src_is_ssa(src) && !apple9_ra_value_is_mem(rctx->spill, src.value) &&
          src.kill && gpr_test(reusable, rctx->phys[src.value]) &&
          rctx->phys[src.value] >= chosen && rctx->phys[src.value] < chosen + w)
         reused |= (uint16_t)BITFIELD_BIT(s);
   }
   *reused_sources_out = reused;

   for (unsigned c = 0; c < w; ++c)
      a9_occupy_gpr(rctx, ins->dst.value + c, chosen + c);
   return true;
}

/* =========================================================================
 * Synthetic Split-Join / Loop-Header Phi Repair & Async Dead-Lane Tracking
 * ========================================================================= */

static struct agx_apple9_vir_instr *
a9_emit_synth_phi(struct a9_ra_ctx *rctx, struct agx_apple9_block *block,
                  uint32_t orig_v, unsigned phi_r, bool pick_free_if_used)
{
   struct agx_apple9_vir_instr *phi =
      agx_apple9_vir_emit_phi_instr(rctx->program, block, block->num_cfg_preds);
   if (!phi ||
       !apple9_ra_spill_state_ensure(rctx->spill, rctx->program->value_count) ||
       !a9_ra_ensure_val_cap(rctx, rctx->program->value_count)) {
      if (!rctx->error)
         rctx->error = "out of memory emitting synthetic split VIR_PHI";
      return NULL;
   }
   uint32_t phi_v = phi->dst.value;
   a9_insert_phi_after_prefix(rctx->program, block, phi);

   for (unsigned p = 0; p < block->num_cfg_preds; ++p) {
      unsigned pi = block->cfg_preds[p]->cfg_index;
      *a9_src_ptr(phi, p) = a9_ssa(
         rctx->block_visited[pi] ? a9_lookup_block_out(rctx, pi, orig_v) : orig_v);
   }

   if (pick_free_if_used && gpr_test(rctx->used_gprs, phi_r)) {
      unsigned pmoves = 0;
      phi_r = a9_choose_window(rctx, phi_v, 1, rctx->reserved, rctx->bound - 1u,
                               UINT_MAX, &pmoves);
      if (phi_r == UINT_MAX || pmoves > 0) {
         rctx->error = "no free GPR for synthetic join phi";
         return NULL;
      }
   }

   a9_assign_gpr_val(rctx, phi_v, phi_r);
   rctx->orig_ssa[phi_v] = orig_v;
   struct a9_synth_phi *sp = util_dynarray_grow(
      &rctx->block_synth_phis[block->cfg_index], struct a9_synth_phi, 1);
   if (unlikely(!sp)) {
      rctx->error = "out of memory recording synthetic split phi";
      return NULL;
   }
   *sp = (struct a9_synth_phi){orig_v, phi};
   return phi;
}

static bool
a9_splice_loop_header_phi(struct a9_ra_ctx *rctx,
                          struct agx_apple9_block *header, uint32_t orig_v)
{
   unsigned h_idx = header->cfg_index;
   util_dynarray_foreach(&rctx->block_synth_phis[h_idx], struct a9_synth_phi, sp) {
      if (sp->orig_v == orig_v)
         return true;
   }

   /* If an enclosing loop header was already spliced before this inner loop
    * header, `orig_v` entering `header` has been renamed to `entry_v` across
    * this loop body and carries `rctx->phys[entry_v]`. */
   uint32_t entry_v = orig_v;
   for (unsigned p = 0; p < header->num_cfg_preds; ++p) {
      unsigned pi = header->cfg_preds[p]->cfg_index;
      if (pi < h_idx && rctx->block_visited[pi]) {
         entry_v = a9_lookup_block_out(rctx, pi, orig_v);
         break;
      }
   }

   /* If every predecessor of `header` is already visited and delivers the same
    * SSA value `entry_v`, no loop-header PHI is needed. */
   bool need_phi = false;
   for (unsigned p = 0; p < header->num_cfg_preds; ++p) {
      unsigned pi = header->cfg_preds[p]->cfg_index;
      if (!rctx->block_visited[pi] ||
          a9_lookup_block_out(rctx, pi, orig_v) != entry_v) {
         need_phi = true;
         break;
      }
   }
   if (!need_phi)
      return true;

   struct agx_apple9_vir_instr *phi =
      a9_emit_synth_phi(rctx, header, orig_v, rctx->phys[entry_v], false);
   if (!phi)
      return false;
   uint32_t phi_v = phi->dst.value;

   /* Compute exact dominance set of `header`: every active block unreachable
    * from CFG entry when `header` is removed is dominated by `header`. Using
    * exact dominance (instead of cfg_index <= loop_end) also covers loop-exit
    * blocks dominated by `header` that RPO visited before the backedge. */
   unsigned nb = rctx->num_cfg_blocks;
   BITSET_WORD *reach = BITSET_RZALLOC(rctx->memctx, MAX2(nb, 1u));
   unsigned *stack = ralloc_array(rctx->memctx, unsigned, MAX2(nb, 1u));
   if (!reach || !stack) {
      rctx->error = "out of memory computing loop-header dominance";
      return false;
   }
   if (h_idx != 0 && nb > 0) {
      unsigned sp_top = 0;
      BITSET_SET(reach, 0);
      stack[sp_top++] = 0;
      while (sp_top > 0) {
         struct agx_apple9_block *cur = rctx->cfg_blocks[stack[--sp_top]];
         for (unsigned s = 0; s < 2; ++s) {
            struct agx_apple9_block *succ = cur->cfg_succs[s];
            if (!succ || !succ->cfg_active)
               continue;
            unsigned si = succ->cfg_index;
            if (si == h_idx || BITSET_TEST(reach, si))
               continue;
            BITSET_SET(reach, si);
            stack[sp_top++] = si;
         }
      }
   }

   /* Track any already-visited outer loop headers reached by backedges from
    * visited blocks dominated by `header` whose `block_splits_out` just changed. */
   struct util_dynarray outer_splices;
   util_dynarray_init(&outer_splices, rctx->memctx);

   for (unsigned b = 0; b < nb; ++b) {
      if (!rctx->block_visited[b])
         continue;
      bool dom_blk = !BITSET_TEST(reach, b);
      struct agx_apple9_block *blk = rctx->cfg_blocks[b];
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk);
           I; I = agx_apple9_instr_next(I)) {
         if (I->op == AGX_APPLE9_VIR_PHI) {
            unsigned ns = agx_apple9_vir_nr_srcs(I);
            for (unsigned s = 0; s < ns; ++s) {
               if (BITSET_TEST(reach, blk->cfg_preds[s]->cfg_index))
                  continue;
               struct a9_src *sp = a9_src_ptr(I, s);
               if (a9_src_is_ssa(*sp) && sp->value == entry_v)
                  sp->value = phi_v;
            }
         } else if (dom_blk) {
            unsigned ns = agx_apple9_vir_nr_srcs(I);
            for (unsigned s = 0; s < ns; ++s) {
               struct a9_src *sp = a9_src_ptr(I, s);
               if (a9_src_is_ssa(*sp) && sp->value == entry_v)
                  sp->value = phi_v;
            }
         }
      }
      if (dom_blk &&
          u_sparse_bitset_test(&rctx->liveness->live_out[b], orig_v) &&
          a9_lookup_block_out(rctx, b, orig_v) == entry_v) {
         bool updated = false;
         util_dynarray_foreach(&rctx->block_splits_out[b], struct a9_split_entry, se) {
            if (se->orig_v == orig_v) {
               se->cur_v = phi_v;
               updated = true;
               break;
            }
         }
         if (!updated) {
            struct a9_split_entry *se = util_dynarray_grow(
               &rctx->block_splits_out[b], struct a9_split_entry, 1);
            if (unlikely(!se)) {
               rctx->error = "out of memory recording loop exit split";
               return false;
            }
            *se = (struct a9_split_entry){orig_v, phi_v};
         }
         for (unsigned s = 0; s < 2; ++s) {
            struct agx_apple9_block *succ = blk->cfg_succs[s];
            if (!succ || !succ->cfg_active)
               continue;
            unsigned si = succ->cfg_index;
            if (!rctx->block_visited[si] || !BITSET_TEST(reach, si))
               continue;
            if (!u_sparse_bitset_test(&rctx->liveness->live_in[si], orig_v))
               continue;
            bool is_phi_dest = false;
            agx_apple9_foreach_phi(succ, ophi)
               is_phi_dest |= (a9_dst_valid(ophi->dst) && ophi->dst.value == orig_v);
            if (!is_phi_dest) {
               struct agx_apple9_block **slot =
                  util_dynarray_grow(&outer_splices, struct agx_apple9_block *, 1);
               if (unlikely(!slot)) {
                  rctx->error = "out of memory queuing outer loop header splice";
                  return false;
               }
               *slot = succ;
            }
         }
      }
   }
   ralloc_free(reach);
   ralloc_free(stack);

   util_dynarray_foreach(&outer_splices, struct agx_apple9_block *, sp) {
      if (!a9_splice_loop_header_phi(rctx, *sp, orig_v))
         return false;
   }
   return true;
}

static void
a9_recompute_async_dead(struct a9_ra_ctx *rctx)
{
   rctx->async_dead_gprs[0] = rctx->async_dead_gprs[1] = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(rctx->async_pending); ++i) {
      if (rctx->async_pending[i].active) {
         rctx->async_dead_gprs[0] |= rctx->async_pending[i].dead[0];
         rctx->async_dead_gprs[1] |= rctx->async_pending[i].dead[1];
      }
   }
}

static void
a9_retire_async_reg(struct a9_ra_ctx *rctx, unsigned r, bool match_dead,
                    bool *changed)
{
   if (r >= AGX_APPLE9_GPR_COUNT)
      return;
   for (unsigned i = 0; i < ARRAY_SIZE(rctx->async_pending); ++i) {
      if (!rctx->async_pending[i].active)
         continue;
      const uint64_t *m = match_dead ? rctx->async_pending[i].dead
                                     : rctx->async_pending[i].live;
      if (gpr_test(m, r)) {
         rctx->async_pending[i].active = false;
         *changed = true;
      }
   }
}

static void
a9_retire_async_for_instr(struct a9_ra_ctx *rctx,
                          const struct agx_apple9_vir_instr *ins)
{
   bool changed = false;
   if (ins->op == AGX_APPLE9_VIR_WAIT ||
       ins->op == AGX_APPLE9_VIR_DEVICE_FENCE ||
       ins->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER ||
       agx_apple9_vir_after_logical_end(ins)) {
      for (unsigned i = 0; i < ARRAY_SIZE(rctx->async_pending); ++i) {
         changed |= rctx->async_pending[i].active;
         rctx->async_pending[i].active = false;
      }
   } else {
      unsigned ns = agx_apple9_vir_nr_srcs(ins);
      for (unsigned s = 0; s < ns; ++s) {
         uint32_t sv = agx_apple9_vir_src(ins, s);
         if (sv < rctx->val_cap && !apple9_ra_value_is_mem(rctx->spill, sv))
            a9_retire_async_reg(rctx, rctx->phys[sv], false, &changed);
      }
   }
   if (changed)
      a9_recompute_async_dead(rctx);
}

/* =========================================================================
 * Per-Block VIR_COLLECT Bypass Index & Per-Block Dominance-Order Assignment
 * ========================================================================= */

struct a9_blk_use_node { struct agx_apple9_vir_instr *ins; uint32_t pos, next; };
struct a9_blk_split_rec { uint32_t pos, base; uint8_t comps; };
struct a9_blk_collect_index {
   struct util_dynarray nodes, splits, touched;
   void *ctx;
};

static inline bool
a9_is_bypassable_collect(const struct agx_apple9_vir_instr *ins)
{
   return ins->op == AGX_APPLE9_VIR_COLLECT && a9_dst_is_ssa(ins->dst) &&
          ins->dst.comps >= 2 && ins->dst.comps <= 4 &&
          ins->nr_srcs == ins->dst.comps;
}

static inline struct a9_blk_use_node *
a9_blk_nodes(const struct a9_blk_collect_index *cidx)
{
   return util_dynarray_begin(&cidx->nodes);
}

static bool
a9_blk_list_add(struct a9_ra_ctx *rctx, struct a9_blk_collect_index *cidx,
                uint32_t *head, uint32_t *tail_arr, uint32_t orig_v,
                struct agx_apple9_vir_instr *ins, uint32_t pos)
{
   if (orig_v >= rctx->orig_vcount)
      return true;
   uint32_t tail = tail_arr[orig_v];
   if (tail != UINT32_MAX && a9_blk_nodes(cidx)[tail].ins == ins)
      return true;
   uint32_t id = util_dynarray_num_elements(&cidx->nodes, struct a9_blk_use_node);
   if (id == UINT32_MAX)
      return a9_ctx_fail(rctx, "per-block VIR_COLLECT index overflow", false);
   struct a9_blk_use_node *node =
      util_dynarray_grow(&cidx->nodes, struct a9_blk_use_node, 1);
   if (unlikely(!node))
      return a9_ctx_fail(rctx, "out of memory growing VIR_COLLECT index", false);
   *node = (struct a9_blk_use_node){ins, pos, UINT32_MAX};
   if (tail != UINT32_MAX) {
      a9_blk_nodes(cidx)[tail].next = id;
   } else {
      if (rctx->blk_use_head[orig_v] == UINT32_MAX &&
          rctx->blk_kill_head[orig_v] == UINT32_MAX) {
         uint32_t *tv = util_dynarray_grow(&cidx->touched, uint32_t, 1);
         if (unlikely(!tv))
            return a9_ctx_fail(rctx, "out of memory growing VIR_COLLECT touched list", false);
         *tv = orig_v;
      }
      head[orig_v] = id;
   }
   tail_arr[orig_v] = id;
   return true;
}

static void
a9_blk_collect_index_finish(struct a9_ra_ctx *rctx,
                            struct a9_blk_collect_index *cidx)
{
   if (!cidx->ctx)
      return;
   util_dynarray_foreach(&cidx->touched, uint32_t, vp) {
      rctx->blk_use_head[*vp] = rctx->blk_use_tail[*vp] = UINT32_MAX;
      rctx->blk_kill_head[*vp] = rctx->blk_kill_tail[*vp] = UINT32_MAX;
   }
   ralloc_free(cidx->ctx);
   memset(cidx, 0, sizeof(*cidx));
}

static bool
a9_blk_collect_index_build(struct a9_ra_ctx *rctx,
                           struct agx_apple9_block *block,
                           struct a9_blk_collect_index *cidx)
{
   memset(cidx, 0, sizeof(*cidx));
   bool has_collect = false;
   for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(block);
        ins; ins = agx_apple9_instr_next(ins)) {
      if (a9_is_bypassable_collect(ins)) { has_collect = true; break; }
   }
   if (!has_collect)
      return true;

   const unsigned ov = MAX2(rctx->orig_vcount, 1u);
   if (!rctx->blk_use_head) {
      uint32_t *uh = ralloc_array(rctx->memctx, uint32_t, ov);
      uint32_t *ut = uh ? ralloc_array(rctx->memctx, uint32_t, ov) : NULL;
      uint32_t *kh = ut ? ralloc_array(rctx->memctx, uint32_t, ov) : NULL;
      uint32_t *kt = kh ? ralloc_array(rctx->memctx, uint32_t, ov) : NULL;
      if (!kt)
         return a9_ctx_fail(rctx, "out of memory allocating VIR_COLLECT index", false);
      memset(uh, 0xff, ov * sizeof(uint32_t));
      memset(ut, 0xff, ov * sizeof(uint32_t));
      memset(kh, 0xff, ov * sizeof(uint32_t));
      memset(kt, 0xff, ov * sizeof(uint32_t));
      rctx->blk_use_head = uh; rctx->blk_use_tail = ut;
      rctx->blk_kill_head = kh; rctx->blk_kill_tail = kt;
   }

   cidx->ctx = ralloc_context(rctx->memctx);
   if (!cidx->ctx)
      return a9_ctx_fail(rctx, "out of memory building block collect index", false);
   util_dynarray_init(&cidx->nodes, cidx->ctx);
   util_dynarray_init(&cidx->splits, cidx->ctx);
   util_dynarray_init(&cidx->touched, cidx->ctx);

   uint32_t pos = 0;
   for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(block);
        ins; ins = agx_apple9_instr_next(ins), ++pos) {
      if (ins->op == AGX_APPLE9_VIR_PHI)
         continue;
      unsigned ns = agx_apple9_vir_nr_srcs(ins);
      if (ins->op == AGX_APPLE9_VIR_SPLIT && ns >= 1) {
         struct a9_blk_split_rec *sr =
            util_dynarray_grow(&cidx->splits, struct a9_blk_split_rec, 1);
         if (unlikely(!sr)) {
            a9_blk_collect_index_finish(rctx, cidx);
            return a9_ctx_fail(rctx, "out of memory recording block VIR_SPLIT", false);
         }
         *sr = (struct a9_blk_split_rec){pos, agx_apple9_vir_src(ins, 0), ins->dst.comps};
      }
      for (unsigned s = 0; s < ns; ++s) {
         uint32_t v = agx_apple9_vir_src(ins, s);
         if (!a9_blk_list_add(rctx, cidx, rctx->blk_use_head, rctx->blk_use_tail, v, ins, pos) ||
             (agx_apple9_vir_src_killed(ins, s) &&
              !a9_blk_list_add(rctx, cidx, rctx->blk_kill_head, rctx->blk_kill_tail, v, ins, pos))) {
            a9_blk_collect_index_finish(rctx, cidx);
            return false;
         }
      }
   }
   return true;
}

static bool
a9_vacate_reserved_prefix(struct a9_ra_ctx *rctx,
                          struct agx_apple9_vir_instr *before)
{
   uint64_t empty_forbid[2] = {0, 0};
   for (unsigned r = 0; r < rctx->reserved && r < AGX_APPLE9_GPR_COUNT; ++r) {
      if (gpr_test(rctx->used_gprs, r) &&
          rctx->reg_to_ssa[r] != AGX_APPLE9_VREG_INVALID) {
         if (!a9_evict_register(rctx, r, empty_forbid, before))
            return false;
         gpr_set(rctx->used_gprs, r);
      }
   }
   return true;
}

static bool
a9_block_init_live_in(struct a9_ra_ctx *rctx, struct agx_apple9_block *block)
{
   if (block->num_cfg_preds == 0)
      return true;

   bool any_pred_split = false;
   for (unsigned p = 0; p < block->num_cfg_preds; ++p) {
      unsigned pi = block->cfg_preds[p]->cfg_index;
      if (rctx->block_visited[pi] &&
          util_dynarray_num_elements(&rctx->block_splits_out[pi],
                                     struct a9_split_entry) > 0) {
         any_pred_split = true;
         break;
      }
   }

   struct pending_synth_phi {
      uint32_t orig_v;
      uint32_t first_v;
   };
   struct util_dynarray pending_phis;
   util_dynarray_init(&pending_phis, rctx->memctx);

   /* Pass 1: place all live-ins that keep an existing SSA/GPR so `used_gprs`
    * reflects every fixed live-in register before choosing registers for any
    * synthetic join PHIs. */
   U_SPARSE_BITSET_FOREACH_SET(&rctx->liveness->live_in[block->cfg_index], v) {
      if (v >= rctx->orig_vcount || !BITSET_TEST(rctx->visited, v) ||
          apple9_ra_value_is_mem(rctx->spill, v))
         continue;

      uint32_t use_v = v;
      if (any_pred_split) {
         if (block->num_cfg_preds == 1) {
            use_v = a9_lookup_block_out(rctx, block->cfg_preds[0]->cfg_index, v);
         } else {
            uint32_t first_v = UINT32_MAX;
            bool disagree = false;
            for (unsigned p = 0; p < block->num_cfg_preds; ++p) {
               unsigned pi = block->cfg_preds[p]->cfg_index;
               if (!rctx->block_visited[pi]) {
                  disagree = true;
                  continue;
               }
               uint32_t pv = a9_lookup_block_out(rctx, pi, v);
               if (first_v == UINT32_MAX) first_v = pv;
               else if (pv != first_v) disagree = true;
            }
            if (!disagree && first_v != UINT32_MAX) {
               use_v = first_v;
            } else if (first_v != UINT32_MAX &&
                       (first_v != v || !block->loop_header)) {
               struct pending_synth_phi *pp = util_dynarray_grow(
                  &pending_phis, struct pending_synth_phi, 1);
               if (unlikely(!pp)) {
                  rctx->error = "out of memory queuing synthetic join phi";
                  return false;
               }
               *pp = (struct pending_synth_phi){v, first_v};
               continue;
            }
         }
         if (use_v != v && unlikely(!a9_set_cur_ssa(rctx, v, use_v)))
            return false;
      }

      unsigned r = rctx->phys[use_v];
      assert(r < AGX_APPLE9_GPR_COUNT);
      gpr_set(rctx->used_gprs, r);
      rctx->reg_to_ssa[r] = use_v;
   }

   /* Pass 2: emit synthetic join PHIs with full knowledge of fixed live-ins. */
   util_dynarray_foreach(&pending_phis, struct pending_synth_phi, pp) {
      struct agx_apple9_vir_instr *phi =
         a9_emit_synth_phi(rctx, block, pp->orig_v, rctx->phys[pp->first_v], true);
      if (!phi)
         return false;
      uint32_t use_v = phi->dst.value;
      if (use_v != pp->orig_v && unlikely(!a9_set_cur_ssa(rctx, pp->orig_v, use_v)))
         return false;
      unsigned r = rctx->phys[use_v];
      assert(r < AGX_APPLE9_GPR_COUNT);
      gpr_set(rctx->used_gprs, r);
      rctx->reg_to_ssa[r] = use_v;
   }
   return true;
}

static bool
a9_block_assign_phis(struct a9_ra_ctx *rctx, struct agx_apple9_block *block)
{
   unsigned bi = block->cfg_index;
   struct util_dynarray dead_phis;
   util_dynarray_init(&dead_phis, rctx->memctx);

   agx_apple9_foreach_phi(block, ins) {
      if (!a9_dst_is_ssa(ins->dst))
         continue;
      uint32_t dv = ins->dst.value;
      if (apple9_ra_value_is_mem(rctx->spill, dv)) {
         BITSET_SET(rctx->visited, dv);
         continue;
      }
      if (BITSET_TEST(rctx->visited, dv))
         continue;

      rctx->cur_instr = ins;
      unsigned moves = 0;
      unsigned chosen = a9_choose_window(rctx, dv, 1, rctx->reserved,
                                         rctx->bound - 1u, UINT_MAX, &moves);
      if (chosen == UINT_MAX || moves > 0) {
         rctx->needs_spill_headroom = true;
         rctx->error = "no free GPR available for VIR_PHI destination";
         return false;
      }
      a9_occupy_gpr(rctx, dv, chosen);

      if (!u_sparse_bitset_test(&rctx->liveness->live_in[bi], dv)) {
         uint32_t *dp = util_dynarray_grow(&dead_phis, uint32_t, 1);
         if (unlikely(!dp)) {
            rctx->error = "out of memory recording dead VIR_PHI";
            return false;
         }
         *dp = dv;
      }
   }

   util_dynarray_foreach(&dead_phis, uint32_t, dvp)
      a9_release_gpr(rctx, rctx->phys[*dvp], *dvp);
   return true;
}

static bool
a9_assign_split(struct a9_ra_ctx *rctx, struct agx_apple9_vir_instr *ins)
{
   unsigned comps = ins->dst.comps;
   assert(comps <= 8u && comps <= AGX_APPLE9_MAX_VIR_SRCS);
   uint32_t orig_s0 = agx_apple9_vir_src(ins, 0), lane_ssa[8];
   bool any_evicted = false;
   for (unsigned c = 0; c < comps; ++c) {
      lane_ssa[c] = a9_resolve_cur(rctx, orig_s0 + c);
      any_evicted |= (lane_ssa[c] != orig_s0 + c);
   }

   const bool kill0 = ins->nr_srcs > 0 && a9_src_at(ins, 0).kill;
   const bool retain0 = ins->nr_srcs > 0 && a9_src_at(ins, 0).retain;
   if (any_evicted) {
      if (!agx_apple9_vir_alloc_srcs(ins, comps)) {
         rctx->error = "out of memory expanding VIR_SPLIT sources";
         return false;
      }
      for (unsigned c = 0; c < comps; ++c)
         *a9_src_ptr(ins, c) = a9_ssa(lane_ssa[c]);
      if (comps > 0) {
         a9_src_ptr(ins, 0)->kill = kill0;
         a9_src_ptr(ins, 0)->retain = retain0;
      }
   }

   if (kill0 && !retain0) {
      for (unsigned c = 0; c < comps; ++c) {
         unsigned sr = rctx->phys[lane_ssa[c]];
         a9_release_gpr(rctx, sr, lane_ssa[c]);
         a9_assign_gpr_val(rctx, ins->dst.value + c, sr);
         if (!(ins->dst.dead_mask & (1u << c))) {
            gpr_set(rctx->used_gprs, sr);
            rctx->reg_to_ssa[sr] = ins->dst.value + c;
         }
      }
      return true;
   }

   uint64_t saved_pin[2] = {rctx->pinned[0], rctx->pinned[1]};
   for (unsigned c = 0; c < comps; ++c) {
      if (!(ins->dst.dead_mask & (1u << c)) &&
          rctx->phys[lane_ssa[c]] < AGX_APPLE9_GPR_COUNT)
         gpr_set(rctx->pinned, rctx->phys[lane_ssa[c]]);
   }

   bool ok = true;
   for (unsigned c = 0; c < comps; ++c) {
      if (ins->dst.dead_mask & (1u << c)) {
         a9_assign_gpr_val(rctx, ins->dst.value + c, rctx->phys[lane_ssa[c]]);
         continue;
      }
      unsigned moves = 0;
      unsigned chosen = a9_choose_window(
         rctx, ins->dst.value + c, 1, rctx->reserved, rctx->bound - 1u,
         UINT_MAX, &moves);
      if (chosen == UINT_MAX) {
         rctx->needs_spill_headroom = true;
         rctx->error = "no free GPR for live VIR_SPLIT lane";
         ok = false;
         break;
      }
      if (moves > 0 && !a9_vacate_window(rctx, chosen, 1, ins)) {
         ok = false;
         break;
      }
      gpr_set(rctx->pinned, chosen);
      a9_occupy_gpr(rctx, ins->dst.value + c, chosen);
   }
   rctx->pinned[0] = saved_pin[0];
   rctx->pinned[1] = saved_pin[1];
   return ok;
}

static void
a9_set_matching_src_killed(const struct a9_ra_ctx *rctx,
                           struct agx_apple9_vir_instr *ins, uint32_t sv,
                           bool killed)
{
   unsigned ns = agx_apple9_vir_nr_srcs(ins);
   for (unsigned s = 0; s < ns; ++s) {
      if (a9_resolve_cur(rctx, agx_apple9_vir_src(ins, s)) == sv)
         agx_apple9_vir_set_src_killed(ins, s, killed);
   }
}

static bool
a9_try_bypass_collect(struct a9_ra_ctx *rctx, unsigned bi, uint32_t cur_pos,
                      struct agx_apple9_vir_instr *ins,
                      struct a9_blk_collect_index *cidx, bool *bypassed_out)
{
   *bypassed_out = false;
   const unsigned w = ins->dst.comps;
   unsigned base_r = AGX_APPLE9_PHYS_INVALID;
   for (unsigned k = 0; k < w; ++k) {
      struct a9_src s = a9_src_at(ins, k);
      uint32_t sv = s.value, dv = ins->dst.value + k;
      if (!a9_src_is_ssa(s) || apple9_ra_value_is_mem(rctx->spill, sv) ||
          rctx->phys[sv] >= AGX_APPLE9_GPR_COUNT ||
          rctx->reg_to_ssa[rctx->phys[sv]] != sv ||
          u_sparse_bitset_test(&rctx->liveness->live_out[bi], dv))
         return true;
      if (k == 0) base_r = rctx->phys[sv];
      else if (rctx->phys[sv] != base_r + k) return true;
   }
   if (base_r + w > rctx->bound)
      return true;

   util_dynarray_foreach(&cidx->splits, struct a9_blk_split_rec, sp) {
      if (sp->pos <= cur_pos)
         continue;
      for (unsigned k = 0; k < w; ++k) {
         uint32_t orig_sv = rctx->orig_ssa[a9_src_at(ins, k).value];
         if (orig_sv >= sp->base && orig_sv < sp->base + sp->comps)
            return true;
      }
   }
   for (unsigned k = 0; k < w; ++k) {
      uint32_t dv = ins->dst.value + k;
      if (dv >= rctx->orig_vcount)
         continue;
      for (uint32_t id = rctx->blk_use_head[dv]; id != UINT32_MAX;
           id = a9_blk_nodes(cidx)[id].next) {
         struct a9_blk_use_node node = a9_blk_nodes(cidx)[id];
         if (node.pos <= cur_pos)
            continue;
         struct agx_apple9_vir_instr *u = node.ins;
         if (u->op == AGX_APPLE9_VIR_SPLIT || u->op == AGX_APPLE9_VIR_ABI_RETURN)
            return true;
         unsigned uns = agx_apple9_vir_nr_srcs(u);
         for (unsigned s = 0; s < uns; ) {
            unsigned sw = apple9_ra_source_width(u, s);
            if (agx_apple9_instr_clobbers_src(u, s)) {
               for (unsigned c = 0; c < sw && s + c < uns; ++c) {
                  uint32_t usv = agx_apple9_vir_src(u, s + c);
                  if (usv >= ins->dst.value && usv < ins->dst.value + w)
                     return true;
               }
            }
            s += sw;
         }
      }
   }

   for (unsigned k = 0; k < w; ++k) {
      uint32_t sv = a9_src_at(ins, k).value, orig_sv = rctx->orig_ssa[sv];
      uint32_t repl_sv = (orig_sv < rctx->orig_vcount &&
                          a9_resolve_cur(rctx, orig_sv) == sv) ? orig_sv : sv;
      uint32_t dv = ins->dst.value + k;
      bool src_killed_here = agx_apple9_vir_src_killed(ins, k);

      struct agx_apple9_vir_instr *last_dest_use = NULL, *orig_kill_ins = NULL;
      uint32_t last_dest_pos = 0, orig_kill_pos = 0;
      bool seen_orig_kill_before_last = false;

      for (uint32_t id = (dv < rctx->orig_vcount) ? rctx->blk_use_head[dv] : UINT32_MAX;
           id != UINT32_MAX; id = a9_blk_nodes(cidx)[id].next) {
         struct a9_blk_use_node node = a9_blk_nodes(cidx)[id];
         if (node.pos <= cur_pos)
            continue;
         for (unsigned s = 0, uns = agx_apple9_vir_nr_srcs(node.ins); s < uns; ++s) {
            if (agx_apple9_vir_src(node.ins, s) == dv) {
               last_dest_use = node.ins;
               last_dest_pos = node.pos;
               break;
            }
         }
      }

      for (uint32_t id = (orig_sv < rctx->orig_vcount) ? rctx->blk_kill_head[orig_sv] : UINT32_MAX;
           id != UINT32_MAX; id = a9_blk_nodes(cidx)[id].next) {
         struct a9_blk_use_node node = a9_blk_nodes(cidx)[id];
         if (node.pos <= cur_pos)
            continue;
         for (unsigned s = 0, uns = agx_apple9_vir_nr_srcs(node.ins); s < uns; ++s) {
            if (a9_resolve_cur(rctx, agx_apple9_vir_src(node.ins, s)) == sv &&
                agx_apple9_vir_src_killed(node.ins, s)) {
               if (!orig_kill_ins || node.pos >= orig_kill_pos) {
                  orig_kill_ins = node.ins;
                  orig_kill_pos = node.pos;
               }
               seen_orig_kill_before_last |= (last_dest_use && node.pos <= last_dest_pos);
               break;
            }
         }
      }

      bool transfer_kill = src_killed_here || seen_orig_kill_before_last;
      if (!src_killed_here && seen_orig_kill_before_last && orig_kill_ins)
         a9_set_matching_src_killed(rctx, orig_kill_ins, sv, false);

      for (uint32_t id = (dv < rctx->orig_vcount) ? rctx->blk_use_head[dv] : UINT32_MAX;
           id != UINT32_MAX; ) {
         struct a9_blk_use_node node = a9_blk_nodes(cidx)[id];
         id = node.next;
         if (node.pos <= cur_pos)
            continue;
         struct agx_apple9_vir_instr *u = node.ins;
         bool u_is_load = agx_apple9_device_load_is_indirect(u) ||
                          agx_apple9_device_load_is_pointer(u);
         for (unsigned s = 0, uns = agx_apple9_vir_nr_srcs(u); s < uns; ++s) {
            struct a9_src *usp = a9_src_ptr(u, s);
            if (a9_src_is_ssa(*usp) && usp->value == dv) {
               usp->value = repl_sv;
               if (u_is_load) usp->retain = 1;
               if (!transfer_kill || u != last_dest_use) usp->kill = 0;
            }
         }
         if (transfer_kill && u == last_dest_use) {
            a9_set_matching_src_killed(rctx, u, sv, true);
            if (!a9_blk_list_add(rctx, cidx, rctx->blk_kill_head,
                                 rctx->blk_kill_tail, orig_sv, u, node.pos))
               return false;
         }
      }

      if (src_killed_here && !last_dest_use)
         a9_release_gpr(rctx, rctx->phys[sv], sv);
      a9_assign_gpr_val(rctx, dv, base_r + k);
   }

   agx_apple9_vir_remove(rctx->program, ins);
   *bypassed_out = true;
   return true;
}

static void
a9_release_post_instr(struct a9_ra_ctx *rctx, struct agx_apple9_vir_instr *ins,
                      uint16_t reused_sources)
{
   unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
   for (unsigned s = 0; s < nr_srcs; ++s) {
      struct a9_src src = a9_src_at(ins, s);
      if (src.kill && a9_src_is_ssa(src) &&
          !(s < 16u && ((reused_sources >> s) & 1u)) &&
          !apple9_ra_value_is_mem(rctx->spill, src.value))
         a9_release_gpr(rctx, rctx->phys[src.value], src.value);
   }

   if (!a9_dst_is_ssa(ins->dst) ||
       apple9_ra_value_is_mem(rctx->spill, ins->dst.value))
      return;

   bool dead_cleared = false;
   uint64_t live_mask[2] = {0, 0}, dead_mask[2] = {0, 0};
   bool any_dead = false;
   for (unsigned c = 0; c < ins->dst.comps && c < 8; ++c) {
      unsigned dr = rctx->phys[ins->dst.value + c];
      if (dr < AGX_APPLE9_GPR_COUNT && gpr_test(rctx->async_dead_gprs, dr))
         a9_retire_async_reg(rctx, dr, true, &dead_cleared);
      if (!(ins->dst.dead_mask & (1u << c))) {
         if (dr < AGX_APPLE9_GPR_COUNT)
            gpr_set(live_mask, dr);
      } else if (dr < AGX_APPLE9_GPR_COUNT &&
                 rctx->reg_to_ssa[dr] == ins->dst.value + c) {
         a9_release_gpr(rctx, dr, ins->dst.value + c);
         gpr_set(dead_mask, dr);
         any_dead = true;
      }
   }
   if (any_dead && agx_apple9_instr_is_async_producer(ins)) {
      unsigned slot = rctx->async_next++ % ARRAY_SIZE(rctx->async_pending);
      rctx->async_pending[slot].live[0] = live_mask[0];
      rctx->async_pending[slot].live[1] = live_mask[1];
      rctx->async_pending[slot].dead[0] = dead_mask[0];
      rctx->async_pending[slot].dead[1] = dead_mask[1];
      rctx->async_pending[slot].active = true;
      dead_cleared = true;
   }
   if (dead_cleared)
      a9_recompute_async_dead(rctx);
}

static bool
a9_block_finish_splits(struct a9_ra_ctx *rctx, struct agx_apple9_block *block)
{
   unsigned bi = block->cfg_index;
   util_dynarray_foreach(&rctx->active_splits, uint32_t, orig_vp) {
      uint32_t orig_v = *orig_vp, cur_v = rctx->cur_ssa[orig_v];
      if (cur_v != orig_v &&
          u_sparse_bitset_test(&rctx->liveness->live_out[bi], orig_v)) {
         struct a9_split_entry *se = util_dynarray_grow(
            &rctx->block_splits_out[bi], struct a9_split_entry, 1);
         if (unlikely(!se)) {
            rctx->error = "out of memory recording live-out split";
            return false;
         }
         *se = (struct a9_split_entry){orig_v, cur_v};
      }
   }
   rctx->block_visited[bi] = true;

   for (unsigned s = 0; s < 2; ++s) {
      struct agx_apple9_block *succ = block->cfg_succs[s];
      if (!succ || !succ->cfg_active)
         continue;
      unsigned pred_idx = agx_apple9_block_pred_index(succ, block);
      assert(pred_idx != UINT_MAX);

      agx_apple9_foreach_phi(succ, phi) {
         struct a9_src *sp = a9_src_ptr(phi, pred_idx);
         if (a9_src_is_ssa(*sp))
            sp->value = a9_resolve_cur(rctx, sp->value);
      }
      if (!rctx->block_visited[succ->cfg_index])
         continue;
      util_dynarray_foreach(&rctx->block_splits_out[bi], struct a9_split_entry, se) {
         if (!u_sparse_bitset_test(&rctx->liveness->live_in[succ->cfg_index], se->orig_v))
            continue;
         bool is_phi_dest = false;
         agx_apple9_foreach_phi(succ, phi)
            is_phi_dest |= (a9_dst_valid(phi->dst) && phi->dst.value == se->orig_v);
         if (!is_phi_dest && !a9_splice_loop_header_phi(rctx, succ, se->orig_v))
            return false;
      }
   }
   return true;
}

static bool
a9_assign_block(struct a9_ra_ctx *rctx, struct agx_apple9_block *block)
{
   unsigned bi = block->cfg_index;
   rctx->cur_block = block;
   rctx->used_gprs[0] = rctx->used_gprs[1] = 0;
   rctx->pinned[0] = rctx->pinned[1] = 0;
   memset(rctx->async_pending, 0, sizeof(rctx->async_pending));
   rctx->async_next = 0;
   rctx->async_dead_gprs[0] = rctx->async_dead_gprs[1] = 0;
   for (unsigned r = 0; r < AGX_APPLE9_GPR_COUNT; ++r)
      rctx->reg_to_ssa[r] = AGX_APPLE9_VREG_INVALID;
   gpr_set_range(rctx->used_gprs, 0, rctx->reserved);

   util_dynarray_foreach(&rctx->active_splits, uint32_t, orig_vp)
      rctx->cur_ssa[*orig_vp] = *orig_vp;
   util_dynarray_clear(&rctx->active_splits);

   if (!a9_block_init_live_in(rctx, block) || !a9_block_assign_phis(rctx, block))
      return false;

   struct a9_blk_collect_index cidx;
   if (!a9_blk_collect_index_build(rctx, block, &cidx))
      return false;

   bool ok = true, vacated_reserved = (bi != 0 || rctx->reserved == 0);
   uint32_t pos = 0;
   agx_apple9_foreach_instr_in_block_safe(block, ins) {
      uint32_t cur_pos = pos++;
      if (ins->op == AGX_APPLE9_VIR_PHI)
         continue;
      rctx->cur_instr = ins;
      rctx->pinned[0] = rctx->pinned[1] = 0;

      if (ins->op == AGX_APPLE9_VIR_ENTRY_REG) {
         if (ins->immediate >= AGX_APPLE9_GPR_COUNT) {
            rctx->error = "ENTRY_REG physical GPR out of range";
            ok = false;
            break;
         }
         a9_assign_gpr_val(rctx, ins->dst.value, ins->immediate);
         if (!(ins->dst.dead_mask & 1u)) {
            gpr_set(rctx->used_gprs, ins->immediate);
            rctx->reg_to_ssa[ins->immediate] = ins->dst.value;
         }
         continue;
      }

      if (!vacated_reserved) {
         vacated_reserved = true;
         if (!a9_vacate_reserved_prefix(rctx, ins)) {
            ok = false;
            break;
         }
      }

      if (ins->op != AGX_APPLE9_VIR_SPLIT &&
          util_dynarray_num_elements(&rctx->active_splits, uint32_t) > 0) {
         unsigned ns = agx_apple9_vir_nr_srcs(ins);
         for (unsigned s = 0; s < ns; ++s) {
            struct a9_src *sp = a9_src_ptr(ins, s);
            if (a9_src_is_ssa(*sp))
               sp->value = a9_resolve_cur(rctx, sp->value);
         }
      }

      if (ins->op == AGX_APPLE9_VIR_SPLIT) {
         if (!a9_assign_split(rctx, ins)) {
            ok = false;
            break;
         }
         continue;
      }

      if (a9_is_bypassable_collect(ins)) {
         bool bypassed = false;
         if (!a9_try_bypass_collect(rctx, bi, cur_pos, ins, &cidx, &bypassed)) {
            ok = false;
            break;
         }
         if (bypassed)
            continue;
      }

      a9_retire_async_for_instr(rctx, ins);
      uint16_t reused_sources = 0;
      if ((!agx_apple9_vir_is_pseudo(ins) &&
           ins->op != AGX_APPLE9_VIR_ABI_RETURN &&
           !a9_assign_constrained_sources(rctx, ins)) ||
          !a9_assign_dest(rctx, ins, &reused_sources)) {
         ok = false;
         break;
      }
      a9_release_post_instr(rctx, ins, reused_sources);
   }

   a9_blk_collect_index_finish(rctx, &cidx);
   if (!ok || (!vacated_reserved && !a9_vacate_reserved_prefix(rctx, NULL)))
      return false;
   return a9_block_finish_splits(rctx, block);
}

/* =========================================================================
 * Pre-Assignment Metadata Builders (Collect Hints, Phi Webs, FMA Bank/r64)
 * ========================================================================= */

static void
a9_add_fma_peer_dir(struct a9_fma_peers *peers, uint32_t a, uint32_t b,
                    unsigned weight)
{
   struct a9_fma_peers *fp = &peers[a];
   for (unsigned k = 0; k < fp->count; ++k) {
      if (fp->peer[k] == b) {
         fp->weight[k] = (uint8_t)MIN2((unsigned)fp->weight[k] + weight, 255u);
         return;
      }
   }
   unsigned slot = fp->count;
   if (slot == A9_FMA_MAX_PEERS) {
      slot = 0;
      for (unsigned k = 1; k < A9_FMA_MAX_PEERS; ++k) {
         if (fp->weight[k] < fp->weight[slot])
            slot = k;
      }
      if (weight <= fp->weight[slot])
         return;
   } else {
      fp->count++;
   }
   fp->peer[slot] = b;
   fp->weight[slot] = (uint8_t)MIN2(weight, 255u);
}

static bool
a9_instr_compact_alu_eligible(const struct agx_apple9_vir_instr *ins)
{
   if (ins->saturate)
      return false;
   switch (ins->op) {
   case AGX_APPLE9_VIR_FMA:
   case AGX_APPLE9_VIR_HFMA:
      if (ins->nr_srcs < 3 || !a9_src_is_reg(ins->srcs[0]) ||
          !a9_src_is_reg(ins->srcs[2]) ||
          (ins->srcs[1].kind == A9_LOC_IMM && (ins->srcs[1].value >> 31)))
         return false;
      for (unsigned s = 0; s < 3; ++s) {
         if (ins->srcs[s].abs || ins->srcs[s].neg || ins->srcs[s].half)
            return false;
      }
      return true;
   case AGX_APPLE9_VIR_FADD:
   case AGX_APPLE9_VIR_FMUL:
   case AGX_APPLE9_VIR_IAND:
   case AGX_APPLE9_VIR_IOR:
   case AGX_APPLE9_VIR_IXOR: {
      bool forbid_hi = (ins->op == AGX_APPLE9_VIR_FADD ||
                        ins->op == AGX_APPLE9_VIR_FMUL);
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(ins, s);
         if (!a9_src_is_reg(src) || src.abs || src.neg || (forbid_hi && src.hi))
            return false;
      }
      return true;
   }
   case AGX_APPLE9_VIR_MOV:
   case AGX_APPLE9_VIR_GET_SR:
   case AGX_APPLE9_VIR_ZERO_HI16:
      return true;
   case AGX_APPLE9_VIR_IOR_UNIFORM:
      return ins->nr_srcs == 0;
   case AGX_APPLE9_VIR_IMM:
      return ins->immediate <= 0x7fu;
   default:
      return false;
   }
}

static bool
a9_add_phi_pref_pair(struct a9_ra_ctx *rctx, uint32_t dv, uint32_t sv,
                     uint64_t weight, unsigned cmember)
{
   struct a9_phi_preference *fwd = ralloc(rctx->memctx, struct a9_phi_preference);
   struct a9_phi_preference *rev = ralloc(rctx->memctx, struct a9_phi_preference);
   if (!fwd || !rev)
      return false;
   *fwd = (struct a9_phi_preference){rctx->phi_prefs[dv], sv, weight};
   *rev = (struct a9_phi_preference){rctx->phi_prefs[sv], dv, weight};
   rctx->phi_prefs[dv] = fwd;
   rctx->phi_prefs[sv] = rev;
   rctx->phi_weights[sv] += weight;
   rctx->phi_weights[dv] += weight;
   if (cmember != UINT_MAX)
      rctx->web_members[cmember].constant = fwd;
   return true;
}

static bool
a9_build_collect_hints(struct a9_ra_ctx *rctx, BITSET_WORD *constants,
                       unsigned *nr_web_members_out)
{
   const unsigned orig_vcount = rctx->orig_vcount;
   uint32_t *collect_uses = rzalloc_array(rctx->memctx, uint32_t, MAX2(orig_vcount, 1u));
   if (!collect_uses)
      return false;

   for (unsigned bi = 0; bi < rctx->num_cfg_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(rctx->cfg_blocks[bi]);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op != AGX_APPLE9_VIR_COLLECT && ins->op != AGX_APPLE9_VIR_PHI) {
            for (unsigned s = 0; s < ins->nr_srcs; ++s) {
               struct a9_src src = a9_src_at(ins, s);
               if (a9_src_is_ssa(src) && src.value < orig_vcount)
                  collect_uses[src.value]++;
            }
         }
         if (ins->op == AGX_APPLE9_VIR_IMM && a9_dst_is_ssa(ins->dst) &&
             ins->dst.value < orig_vcount && ins->dst.comps == 1) {
            BITSET_SET(constants, ins->dst.value);
         } else if (ins->op == AGX_APPLE9_VIR_ENTRY_REG && a9_dst_is_ssa(ins->dst) &&
                    ins->dst.value < orig_vcount && ins->immediate < rctx->bound) {
            rctx->precolor_hint[ins->dst.value] = (uint8_t)ins->immediate;
         } else if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
            for (unsigned s = 0; s < ins->nr_srcs; ++s) {
               struct a9_src src = a9_src_at(ins, s);
               if (a9_src_is_ssa(src) && src.value < orig_vcount && src.abi_reg > 0 &&
                   rctx->precolor_hint[src.value] == AGX_APPLE9_PHYS_INVALID)
                  rctx->precolor_hint[src.value] = (uint8_t)(src.abi_reg - 1u);
            }
         }
      }
   }

   unsigned nr_web_members = orig_vcount;
   for (unsigned bi = 0; bi < rctx->num_cfg_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(rctx->cfg_blocks[bi]);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op == AGX_APPLE9_VIR_PHI) {
            for (unsigned s = 0, ns = agx_apple9_vir_nr_srcs(ins); s < ns; ++s) {
               uint32_t sv = agx_apple9_vir_src(ins, s);
               nr_web_members += (sv < orig_vcount && BITSET_TEST(constants, sv));
            }
            continue;
         }
         if (a9_is_coalescable_mov(ins)) {
            uint32_t sv = ins->srcs[0].value;
            nr_web_members += (sv < orig_vcount && BITSET_TEST(constants, sv));
            continue;
         }
         if (ins->op != AGX_APPLE9_VIR_COLLECT || ins->nr_srcs < 2 || ins->nr_srcs > 4)
            continue;
         bool has_dup = false;
         for (unsigned a = 0; a < ins->nr_srcs && !has_dup; ++a)
            for (unsigned b = a + 1; b < ins->nr_srcs; ++b)
               has_dup |= (ins->srcs[a].value == ins->srcs[b].value);
         if (has_dup)
            continue;

         unsigned w = (a9_dst_is_ssa(ins->dst) && ins->dst.value < orig_vcount &&
                       collect_uses[ins->dst.value] > 0) ? collect_uses[ins->dst.value] : 1u;
         for (unsigned s = 0; s < ins->nr_srcs; ++s) {
            uint32_t sv = ins->srcs[s].value;
            if (sv >= orig_vcount)
               continue;
            struct a9_collect_ref *found = NULL;
            unsigned list_len = 0;
            for (struct a9_collect_ref *r = rctx->collect_refs[sv]; r; r = r->next, list_len++) {
               bool match = r->nr_srcs == ins->nr_srcs && r->dest_components == ins->dst.comps;
               for (unsigned k = 0; k < ins->nr_srcs && match; ++k)
                  match = (r->src[k] == ins->srcs[k].value);
               if (match) { found = r; break; }
            }
            if (found) {
               found->weight += w;
            } else if (list_len < 8) {
               struct a9_collect_ref *nr = ralloc(rctx->memctx, struct a9_collect_ref);
               if (nr) {
                  *nr = (struct a9_collect_ref){
                     .nr_srcs = ins->nr_srcs, .dest_components = ins->dst.comps,
                     .weight = w, .next = rctx->collect_refs[sv],
                  };
                  for (unsigned k = 0; k < ins->nr_srcs; ++k)
                     nr->src[k] = ins->srcs[k].value;
                  rctx->collect_refs[sv] = nr;
               }
            }
         }
      }
   }
   *nr_web_members_out = nr_web_members;
   return true;
}

static bool
a9_build_phi_webs_and_hints(struct a9_ra_ctx *rctx, const BITSET_WORD *constants,
                            unsigned nr_web_members, const char **error)
{
   const unsigned num_blocks = rctx->num_cfg_blocks, orig_vcount = rctx->orig_vcount;
   const unsigned valloc = MAX2(orig_vcount, 1u), web_alloc = MAX2(nr_web_members, 1u);

   rctx->phi_web = rzalloc_array(rctx->memctx, struct a9_phi_web_node, web_alloc);
   rctx->web_members = rzalloc_array(rctx->memctx, struct a9_phi_web_members, web_alloc);
   rctx->phi_prefs = rzalloc_array(rctx->memctx, struct a9_phi_preference *, valloc);
   rctx->dead_groups = rzalloc_array(rctx->memctx, struct a9_phi_dead_group *, valloc);
   rctx->phi_weights = rzalloc_array(rctx->memctx, uint64_t, valloc);
   unsigned *depth = rzalloc_array(rctx->memctx, unsigned, num_blocks);
   void *graph_ctx = ralloc_context(rctx->memctx);
   struct u_sparse_bitset *phi_interf =
      graph_ctx ? build_phi_web_interference(rctx->program, rctx->cfg_blocks,
                                             rctx->liveness, rctx->spill,
                                             constants, graph_ctx) : NULL;
   if (!rctx->phi_web || !rctx->web_members || !rctx->phi_prefs ||
       !rctx->dead_groups || !rctx->phi_weights || !depth || !phi_interf) {
      ralloc_free(graph_ctx);
      *error = "out of memory building phi web";
      return false;
   }

   for (unsigned i = 0; i < web_alloc; ++i) {
      rctx->phi_web[i].parent = i;
      rctx->web_members[i] = (struct a9_phi_web_members){i, i, UINT32_MAX, 1, NULL};
   }
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *hdr = rctx->cfg_blocks[bi];
      if (!hdr->loop_header) continue;
      unsigned end = bi;
      for (unsigned p = 0; p < hdr->num_cfg_preds; ++p)
         end = MAX2(end, hdr->cfg_preds[p]->cfg_index);
      for (unsigned b = bi; b <= end; ++b)
         depth[b]++;
   }

   unsigned next_const = orig_vcount;
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *blk = rctx->cfg_blocks[bi];
      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(blk);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op == AGX_APPLE9_VIR_PHI) {
            uint32_t dv = ins->dst.value;
            bool d_mem = apple9_ra_value_is_mem(rctx->spill, dv);
            for (unsigned p = 0; p < blk->num_cfg_preds; ++p) {
               struct agx_apple9_block *pred = blk->cfg_preds[p];
               uint32_t sv = agx_apple9_vir_src(ins, p);
               if (sv >= orig_vcount) continue;
               unsigned cmember = BITSET_TEST(constants, sv) ? next_const++ : UINT_MAX;
               if (d_mem || apple9_ra_value_is_mem(rctx->spill, sv)) continue;

               phi_web_union_noninterfering(rctx->phi_web, rctx->web_members, phi_interf,
                                            orig_vcount, dv, cmember != UINT_MAX ? cmember : sv);
               uint64_t weight = 1ull << (3u * MIN2(depth[pred->cfg_index], 6u));
               bool dead = !u_sparse_bitset_test(&rctx->liveness->live_in[bi], sv);
               if (!dead)
                  agx_apple9_foreach_phi(blk, o) dead |= (o->dst.value == sv);
               if (dead && !u_sparse_bitset_test(&phi_interf[sv], dv)) {
                  struct a9_phi_dead_group *g = rctx->dead_groups[sv];
                  while (g && (g->succ != blk || g->pred != pred)) g = g->next;
                  if (!g) {
                     g = rzalloc(rctx->memctx, struct a9_phi_dead_group);
                     if (!g) goto oom;
                     *g = (struct a9_phi_dead_group){rctx->dead_groups[sv], blk, pred, NULL, weight};
                     rctx->dead_groups[sv] = g;
                  }
                  struct a9_phi_dead_dest *dd = ralloc(rctx->memctx, struct a9_phi_dead_dest);
                  if (!dd) goto oom;
                  *dd = (struct a9_phi_dead_dest){g->dests, dv};
                  g->dests = dd;
               }
               if (!a9_add_phi_pref_pair(rctx, dv, sv, weight, cmember)) goto oom;
            }
         } else if (a9_is_coalescable_mov(ins)) {
            uint32_t dv = ins->dst.value, sv = ins->srcs[0].value;
            if (dv >= orig_vcount || sv >= orig_vcount) continue;
            unsigned cmember = BITSET_TEST(constants, sv) ? next_const++ : UINT_MAX;
            if (!a9_dst_is_ssa(ins->dst) || apple9_ra_value_is_mem(rctx->spill, dv) ||
                apple9_ra_value_is_mem(rctx->spill, sv)) continue;
            phi_web_union_noninterfering(rctx->phi_web, rctx->web_members, phi_interf,
                                         orig_vcount, dv, cmember != UINT_MAX ? cmember : sv);
            if (!a9_add_phi_pref_pair(rctx, dv, sv, 1ull << (3u * MIN2(depth[bi], 6u)), cmember))
               goto oom;
         }
      }
   }
   ralloc_free(graph_ctx);

   rctx->fma_peers = rzalloc_array(rctx->memctx, struct a9_fma_peers, web_alloc);
   rctx->fma_peers_count = rctx->fma_peers ? web_alloc : 0;
   if (rctx->bound > 64u)
      rctx->compact_alu = BITSET_RZALLOC(rctx->memctx, valloc);
   if (!rctx->fma_peers && !rctx->compact_alu)
      return true;

   static const uint8_t fma_pairs[3][3] = {{1, 2, 4}, {0, 1, 1}, {0, 2, 1}};
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      unsigned mult = depth[bi] > 0 ? 2u : 1u;
      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(rctx->cfg_blocks[bi]);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (rctx->fma_peers && ins->nr_srcs >= 2 &&
             (ins->op == AGX_APPLE9_VIR_FMA || ins->op == AGX_APPLE9_VIR_HFMA)) {
            uint32_t g[3] = {AGX_APPLE9_VREG_INVALID, AGX_APPLE9_VREG_INVALID, AGX_APPLE9_VREG_INVALID};
            for (unsigned s = 0; s < 3 && s < ins->nr_srcs; ++s) {
               uint32_t sv = ins->srcs[s].value;
               if (a9_src_is_ssa(ins->srcs[s]) && sv < orig_vcount &&
                   !apple9_ra_value_is_mem(rctx->spill, sv)) {
                  unsigned root = phi_web_find(rctx->phi_web, sv);
                  if (root < rctx->fma_peers_count) g[s] = root;
               }
            }
            for (unsigned p = 0; p < 3; ++p) {
               uint32_t a = g[fma_pairs[p][0]], b = g[fma_pairs[p][1]];
               if (a != AGX_APPLE9_VREG_INVALID && b != AGX_APPLE9_VREG_INVALID && a != b) {
                  a9_add_fma_peer_dir(rctx->fma_peers, a, b, fma_pairs[p][2] * mult);
                  a9_add_fma_peer_dir(rctx->fma_peers, b, a, fma_pairs[p][2] * mult);
               }
            }
         }
         if (rctx->compact_alu && a9_instr_compact_alu_eligible(ins)) {
            if (a9_dst_is_ssa(ins->dst) && ins->dst.comps == 1 &&
                ins->dst.value < orig_vcount && !apple9_ra_value_is_mem(rctx->spill, ins->dst.value))
               BITSET_SET(rctx->compact_alu, ins->dst.value);
            for (unsigned s = 0; s < ins->nr_srcs; ++s) {
               struct a9_src src = a9_src_at(ins, s);
               if (a9_src_is_ssa(src) && src.value < orig_vcount &&
                   !apple9_ra_value_is_mem(rctx->spill, src.value))
                  BITSET_SET(rctx->compact_alu, src.value);
            }
         }
      }
   }
   return true;

oom:
   ralloc_free(graph_ctx);
   *error = "out of memory allocating phi preferences";
   return false;
}

/* =========================================================================
 * Main Entry Points: apple9_ra_allocate_native() & agx_apple9_allocate_shared()
 * ========================================================================= */

static inline bool
a9_res_fail(struct apple9_ra_assign_result *res, const char *msg)
{
   res->error = msg;
   return false;
}

static bool
a9_prepare_scheduled(struct agx_apple9_vir_program *program,
                     const struct apple9_ra_assign_options *opts,
                     struct apple9_ra_liveness_info *liveness_out,
                     struct apple9_ra_assign_result *res)
{
   if (!program->blocks || program->instruction_count == 0)
      return true;
   if (program->num_cfg_blocks == 0 && !agx_apple9_vir_build_logical_cfg(program))
      return a9_res_fail(res, "out of memory building logical CFG");
   if (!a9_strip_and_eliminate_copies(program))
      return a9_res_fail(res, "out of memory eliminating identity copies");
   if (!a9_prepare_tuples_and_clobbers(program, NULL, true, &res->error))
      return false;
   if (!apple9_ra_dce(program))
      return a9_res_fail(res, "out of memory in pre-RA DCE");
   if (opts->validate && !apple9_ra_validate_ssa(program, &res->validate_err))
      return a9_res_fail(res, res->validate_err.message);
   if (!opts->skip_schedule) {
      struct apple9_ra_sched_options sched_opts = {
         .latency = opts->latency_schedule, .liveness_out = liveness_out,
      };
      if (!apple9_ra_pressure_schedule_opts(program, &sched_opts))
         return a9_res_fail(res, "out of memory in pressure/latency scheduler");
   } else if (liveness_out && !apple9_ra_liveness(program, liveness_out)) {
      return a9_res_fail(res, "out of memory in liveness analysis");
   }

   bool has_ssa_pubs = false;
   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (agx_apple9_vir_publishes(ins) && a9_dst_is_ssa(ins->dst)) {
         has_ssa_pubs = true;
         break;
      }
   }
   if (has_ssa_pubs) {
      unsigned prev_ic = program->instruction_count, prev_vc = program->value_count;
      if (!agx_apple9_allocate_publications(program, &res->error))
         return false;
      if (liveness_out &&
          (program->instruction_count != prev_ic || program->value_count != prev_vc)) {
         apple9_ra_liveness_finish(liveness_out);
         if (!apple9_ra_liveness(program, liveness_out))
            return a9_res_fail(res, "out of memory refreshing liveness after publication allocation");
      }
   }
   return true;
}

static bool
a9_run_spiller(struct agx_apple9_vir_program *program,
               const struct apple9_ra_assign_options *opts, unsigned *max_gprs_io,
               unsigned *reserved_io, struct apple9_ra_spill_state *spill_state,
               struct apple9_ra_liveness_info *liveness,
               const struct apple9_ra_liveness_info **cur_liveness_io,
               void *memctx, uint32_t **mem_slot_u32_out,
               unsigned *frame_words_out, struct apple9_ra_assign_result *res)
{
   unsigned max_gprs = *max_gprs_io, reserved = *reserved_io, min_single = 0;
   unsigned effective_demand = apple9_ra_calc_gpr_demand(
      program, *cur_liveness_io, spill_state, reserved, &min_single);

   unsigned spill_target = max_gprs;
   unsigned spill_res = MAX2(reserved, APPLE9_RA_SPILL_RESERVED_GPRS);
   if (opts->force_spill) {
      unsigned floor_gprs = ALIGN_POT(MAX2(min_single + spill_res, 12u), 4u);
      spill_target = MIN2(spill_target, MIN2(floor_gprs + opts->spill_headroom, max_gprs));
      max_gprs = MIN2(max_gprs, floor_gprs + opts->spill_headroom);
   } else if (opts->spill_headroom > 0) {
      unsigned floor = MAX2(min_single + spill_res, 12u);
      if (max_gprs > floor + opts->spill_headroom)
         spill_target = max_gprs - opts->spill_headroom;
      else if (max_gprs > floor)
         spill_target = floor;
   }
   *max_gprs_io = max_gprs;

   if (effective_demand <= spill_target && !opts->force_spill)
      return true;

   struct apple9_ra_spill_options sopts = apple9_ra_spill_default_options();
   sopts.max_gprs = spill_target;
   sopts.reserved_gprs = reserved;
   sopts.spill_reserved_gprs = spill_res;
   sopts.spill_partial_phi_sources = true;
   sopts.hoist_loop_invariant = true;
   sopts.track_spill_homes = true;

   if (!apple9_ra_spill(program, spill_state, &sopts)) {
      if (!spill_state->oom && spill_target < max_gprs)
         res->needs_spill_headroom = true;
      return a9_res_fail(res, spill_state->oom ? "out of memory in Braun-Hack spiller"
                                               : "Braun-Hack spiller failed");
   }
   res->has_spills = spill_state->has_spills;
   if (spill_state->has_spills)
      reserved = spill_res;

   if (!a9_prepare_tuples_and_clobbers(program, spill_state, false, &res->error))
      return false;

   apple9_ra_liveness_finish(liveness);
   if (!apple9_ra_liveness(program, liveness))
      return a9_res_fail(res, "out of memory in post-spill liveness");
   *cur_liveness_io = liveness;
   if (apple9_ra_calc_gpr_demand(program, liveness, spill_state, reserved, NULL) > max_gprs) {
      res->needs_spill_headroom = true;
      return a9_res_fail(res, "post-spill tuple canonicalization exceeded GPR budget");
   }

   if (spill_state->has_spills) {
      uint32_t *slots = ralloc_array(memctx, uint32_t, MAX2(program->value_count, 1u));
      if (!slots)
         return a9_res_fail(res, "out of memory allocating spill slot map");
      bool color_oom = false;
      unsigned fw = 0;
      if (!apple9_ra_spill_coalesce_color_ex(program, spill_state, slots, &fw, &color_oom))
         return a9_res_fail(res, color_oom ? "out of memory coloring spill slots"
                                           : "spill slot coloring exceeded 32 KiB scratch frame");
      if (apple9_ra_spill_scratch_bytes(program, fw) > AGX_APPLE9_MAX_SCRATCH_BYTES)
         return a9_res_fail(res, "Apple9 scratch frame exceeds 32 KiB limit");
      if (fw < AGX_APPLE9_FILL_WORD_COUNT)
         reserved = MIN2(reserved, MAX2(opts->reserved_gprs, 2u));
      *mem_slot_u32_out = slots;
      *frame_words_out = fw;
   }

   *reserved_io = reserved;
   return true;
}

static bool
a9_allocate_prepared(struct agx_apple9_vir_program *program,
                     const struct apple9_ra_assign_options *opts_in,
                     const struct apple9_ra_liveness_info *pre_liveness,
                     struct apple9_ra_assign_result *res)
{
   struct apple9_ra_assign_options opts =
      opts_in ? *opts_in : apple9_ra_assign_default_options();
   unsigned max_gprs = opts.max_gprs ? MIN2(opts.max_gprs, AGX_APPLE9_GPR_COUNT)
                                     : AGX_APPLE9_GPR_COUNT;
   unsigned reserved = opts.reserved_gprs;

   struct apple9_ra_spill_state spill_state;
   apple9_ra_spill_state_init(&spill_state);
   struct apple9_ra_liveness_info liveness;
   apple9_ra_liveness_init(&liveness);
   const struct apple9_ra_liveness_info *cur_liveness = pre_liveness;

   void *memctx = ralloc_context(NULL);
   if (!memctx) {
      res->error = "out of memory allocating RA context";
      return false;
   }

   struct a9_ra_ctx rctx = {0};
   uint32_t *mem_slot_u32 = NULL;
   unsigned frame_words = 0;
   bool success = false;

   if (!cur_liveness) {
      if (!apple9_ra_liveness(program, &liveness)) {
         res->error = "out of memory in liveness analysis";
         goto cleanup;
      }
      cur_liveness = &liveness;
   }
   if (!apple9_ra_spill_state_ensure(&spill_state, program->value_count)) {
      res->error = "out of memory initializing RA spill state";
      goto cleanup;
   }
   if (!a9_run_spiller(program, &opts, &max_gprs, &reserved, &spill_state,
                       &liveness, &cur_liveness, memctx, &mem_slot_u32,
                       &frame_words, res))
      goto cleanup;

   const unsigned num_blocks = program->num_cfg_blocks;
   const unsigned orig_vcount = program->value_count;
   const unsigned valloc = MAX2(orig_vcount, 1u);

   rctx = (struct a9_ra_ctx){
      .memctx = memctx, .program = program, .spill = &spill_state,
      .liveness = cur_liveness, .num_cfg_blocks = num_blocks,
      .orig_vcount = orig_vcount, .bound = max_gprs, .reserved = reserved,
      .affinity_ssa = UINT32_MAX, .affinity_reg = UINT_MAX,
      .cfg_blocks = rzalloc_array(memctx, struct agx_apple9_block *, num_blocks),
      .cur_ssa = ralloc_array(memctx, uint32_t, valloc),
      .block_splits_out = rzalloc_array(memctx, struct util_dynarray, num_blocks),
      .block_synth_phis = rzalloc_array(memctx, struct util_dynarray, num_blocks),
      .block_visited = rzalloc_array(memctx, bool, num_blocks),
      .collect_refs = rzalloc_array(memctx, struct a9_collect_ref *, valloc),
      .precolor_hint = ralloc_array(memctx, uint8_t, valloc),
   };
   memset(rctx.reg_pref_index, 0xff, sizeof(rctx.reg_pref_index));
   util_dynarray_init(&rctx.active_splits, memctx);
   BITSET_WORD *constants = BITSET_RZALLOC(memctx, valloc);
   unsigned *rpo = ralloc_array(memctx, unsigned, num_blocks);
   if (!rctx.cfg_blocks || !rctx.cur_ssa || !rctx.block_splits_out ||
       !rctx.block_synth_phis || !rctx.block_visited || !rctx.collect_refs ||
       !rctx.precolor_hint || !constants || !rpo ||
       !a9_ra_ensure_val_cap(&rctx, valloc)) {
      res->error = rctx.error ? rctx.error : "out of memory in RA setup";
      goto cleanup;
   }

   for (unsigned v = 0; v < valloc; ++v) {
      rctx.cur_ssa[v] = v;
      rctx.precolor_hint[v] = AGX_APPLE9_PHYS_INVALID;
   }
   for (unsigned b = 0; b < num_blocks; ++b) {
      util_dynarray_init(&rctx.block_splits_out[b], memctx);
      util_dynarray_init(&rctx.block_synth_phis[b], memctx);
   }
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (b->cfg_active && b->cfg_index < num_blocks)
         rctx.cfg_blocks[b->cfg_index] = b;
   }

   unsigned nr_web_members = 0;
   if (!a9_build_collect_hints(&rctx, constants, &nr_web_members)) {
      res->error = "out of memory allocating collect use counts";
      goto cleanup;
   }
   if (!a9_build_phi_webs_and_hints(&rctx, constants, nr_web_members, &res->error))
      goto cleanup;
   if (!a9_compute_rpo(rctx.cfg_blocks, num_blocks, rpo)) {
      res->error = "out of memory computing RPO";
      goto cleanup;
   }

   for (unsigned i = 0; i < num_blocks; ++i) {
      if (!a9_assign_block(&rctx, rctx.cfg_blocks[rpo[i]])) {
         res->needs_spill_headroom |= rctx.needs_spill_headroom;
         res->error = rctx.error ? rctx.error : "register assignment failed";
         goto cleanup;
      }
   }

   if (rctx.any_split) {
      apple9_ra_liveness_finish(&liveness);
      if (!apple9_ra_liveness(program, &liveness)) {
         res->error = "out of memory in post-assignment liveness refresh";
         goto cleanup;
      }
      cur_liveness = &liveness;
   }

   memset(program->reserved_gprs, 0, sizeof(program->reserved_gprs));
   for (unsigned r = 0; r < reserved && r < AGX_APPLE9_GPR_COUNT; ++r)
      program->reserved_gprs[r] = true;

   unsigned live_words = BITSET_WORDS(MAX2(program->value_count, 1u));
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *blk = rctx.cfg_blocks[bi];
      BITSET_WORD *new_out = calloc(live_words, sizeof(BITSET_WORD));
      if (!new_out) {
         res->error = "out of memory populating block liveness";
         goto cleanup;
      }
      free(blk->live_in);
      free(blk->live_out);
      blk->live_in = NULL;
      blk->live_out = new_out;
      blk->live_words = live_words;
      U_SPARSE_BITSET_FOREACH_SET(&cur_liveness->live_out[bi], v)
         if (v < program->value_count) BITSET_SET(blk->live_out, v);
   }

   uint16_t *mem_slot_u16 = NULL;
   if (spill_state.has_spills) {
      mem_slot_u16 = rzalloc_array(memctx, uint16_t, MAX2(program->value_count, 1u));
      if (!mem_slot_u16) {
         res->error = "out of memory allocating u16 spill slot map";
         goto cleanup;
      }
      for (unsigned v = 0; v < program->value_count; ++v) {
         if (!apple9_ra_value_is_mem(&spill_state, v) ||
             apple9_ra_value_is_imm(&spill_state, v))
            continue;
         if (v < orig_vcount && mem_slot_u32[v] == UINT32_MAX) {
            BITSET_CLEAR(spill_state.is_mem, v);
            continue;
         }
         assert(v < orig_vcount && mem_slot_u32[v] < APPLE9_RA_MAX_SPILL_SLOTS);
         mem_slot_u16[v] = (uint16_t)mem_slot_u32[v];
      }
   }

   struct apple9_ra_assignment assign = {
      .gpr = rctx.phys,
      .is_mem = spill_state.has_spills ? spill_state.is_mem : NULL,
      .is_imm = spill_state.has_spills ? spill_state.is_imm : NULL,
      .imm_val = spill_state.has_spills ? spill_state.imm_val : NULL,
      .mem_slot = mem_slot_u16,
      .max_mem_slots = spill_state.has_spills ? frame_words : 0u,
   };

   if (!apple9_ra_lower_phi_edges(program, rctx.cfg_blocks, num_blocks,
                                  cur_liveness, &spill_state, rctx.phys,
                                  &assign, reserved, rctx.bound)) {
      res->error = "parallel-copy phi-edge lowering failed";
      goto cleanup;
   }
   assign.phis_lowered = true;

   if (opts.validate &&
       !apple9_ra_validate_post_ra(program, &assign, &res->validate_err)) {
      res->error = res->validate_err.message;
      goto cleanup;
   }

   if (!apple9_ra_lower_to_physical_vir(program, rctx.phys, &spill_state,
                                        mem_slot_u16, frame_words, reserved,
                                        rctx.reg_count, rctx.bound, res,
                                        &res->error))
      goto cleanup;
   success = true;

cleanup:
   ralloc_free(memctx);
   apple9_ra_liveness_finish(&liveness);
   apple9_ra_spill_state_finish(&spill_state);
   return success;
}

static const char *
a9_format_ra_error(const struct apple9_ra_assign_result *res,
                   const char *fallback)
{
   if (res->validate_err.failed) {
      static _Thread_local char validate_msg[256];
      snprintf(validate_msg, sizeof(validate_msg), "%s", res->validate_err.message);
      return validate_msg;
   }
   return res->error ? res->error : fallback;
}

bool
apple9_ra_allocate_native(struct agx_apple9_vir_program *program,
                          const struct apple9_ra_assign_options *opts_in,
                          struct apple9_ra_assign_result *result_out)
{
   struct apple9_ra_assign_result local_res;
   struct apple9_ra_assign_result *res = result_out ? result_out : &local_res;
   memset(res, 0, sizeof(*res));
   if (!program) {
      res->error = "NULL VIR program";
      return false;
   }

   struct apple9_ra_assign_options opts =
      opts_in ? *opts_in : apple9_ra_assign_default_options();
   unsigned max_gprs = opts.max_gprs ? MIN2(opts.max_gprs, AGX_APPLE9_GPR_COUNT)
                                     : AGX_APPLE9_GPR_COUNT;
   if (!agx_apple9_validate_mesh_control(program, &res->error))
      return false;
   bool has_pub = false;
   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (agx_apple9_vir_publishes(ins)) {
         has_pub = true;
         break;
      }
   }
   if (has_pub && !agx_apple9_prepare_publications(program, &res->error))
      return false;

   if (!program->blocks || program->instruction_count == 0) {
      struct apple9_ra_spill_state empty_spill;
      apple9_ra_spill_state_init(&empty_spill);
      bool ok = apple9_ra_lower_to_physical_vir(program, NULL, &empty_spill,
                                                NULL, 0, opts.reserved_gprs, 0,
                                                max_gprs, res, &res->error);
      apple9_ra_spill_state_finish(&empty_spill);
      return ok;
   }

   struct apple9_ra_liveness_info liveness;
   apple9_ra_liveness_init(&liveness);
   bool ok = a9_prepare_scheduled(program, &opts, &liveness, res) &&
             a9_allocate_prepared(program, &opts, &liveness, res);
   apple9_ra_liveness_finish(&liveness);
   return ok;
}

bool
agx_apple9_allocate_shared(struct agx_apple9_vir_program *program,
                           const char **reason)
{
   if (reason)
      *reason = NULL;
   if (!program) {
      if (reason) *reason = "NULL VIR program";
      return false;
   }
   if (!agx_apple9_validate_mesh_control(program, reason) ||
       !agx_apple9_prepare_publications(program, reason))
      return false;
   if (!program->blocks || program->instruction_count == 0) {
      program->dependencies_finalized = true;
      return true;
   }

   const uint64_t dbg = agx_get_compiler_debug();
   bool validate = false;
#ifndef NDEBUG
   validate = !(dbg & AGX_DBG_NOVALIDATE);
#endif
   const bool force_spill = !!(dbg & AGX_DBG_SPILL);

   unsigned long_deps = 0;
   agx_apple9_foreach_instr_global(program, _b, ins)
      long_deps += apple9_ra_dependency_delay(ins) > 2;
   const bool first_latency = long_deps > 1;

   struct apple9_ra_assign_options prep_opts = apple9_ra_assign_default_options();
   prep_opts.latency_schedule = first_latency;
   prep_opts.validate = validate;

   struct apple9_ra_liveness_info prepared_liveness;
   apple9_ra_liveness_init(&prepared_liveness);
   struct apple9_ra_assign_result res = {0};

   if (!a9_prepare_scheduled(program, &prep_opts, &prepared_liveness, &res)) {
      if (reason)
         *reason = a9_format_ra_error(&res, "native Apple9 RA pre-scheduling failed");
      apple9_ra_liveness_finish(&prepared_liveness);
      return false;
   }

   struct apple9_ra_spill_state empty_spill;
   apple9_ra_spill_state_init(&empty_spill);
   unsigned effective_demand =
      apple9_ra_calc_gpr_demand(program, &prepared_liveness, &empty_spill, 0, NULL);
   apple9_ra_spill_state_finish(&empty_spill);

   struct agx_apple9_vir_program backup;
   agx_apple9_vir_init(&backup);
   bool has_backup = force_spill || effective_demand > AGX_APPLE9_GPR_COUNT - 4u;
   if (has_backup && !agx_apple9_vir_clone(&backup, program)) {
      if (reason) *reason = "out of memory cloning Apple9 VIR for native RA";
      apple9_ra_liveness_finish(&prepared_liveness);
      return false;
   }

   bool ok = false;
   const char *err = NULL;
   unsigned headroom = 0;
   for (unsigned attempt = 0; attempt < 5; ++attempt) {
      if (attempt > 0) {
         if (!has_backup)
            break;
         agx_apple9_vir_finish(program);
         agx_apple9_vir_init(program);
         if (!agx_apple9_vir_clone(program, &backup)) {
            err = "out of memory cloning Apple9 VIR for native RA";
            break;
         }
      }

      struct apple9_ra_assign_options opts = apple9_ra_assign_default_options();
      opts.max_gprs = 0;
      opts.latency_schedule = first_latency;
      opts.spill_headroom = headroom;
      opts.force_spill = force_spill;
      opts.validate = validate;

      memset(&res, 0, sizeof(res));
      if (a9_allocate_prepared(program, &opts, &prepared_liveness, &res)) {
         ok = true;
         break;
      }
      if (has_backup && res.needs_spill_headroom && headroom < 16u) {
         headroom += 4u;
         continue;
      }
      err = a9_format_ra_error(&res, "native Apple9 register allocation failed");
      break;
   }

   agx_apple9_vir_finish(&backup);
   apple9_ra_liveness_finish(&prepared_liveness);
   if (!ok && reason)
      *reason = err ? err : "native Apple9 register allocation failed";
   return ok;
}
