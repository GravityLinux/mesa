/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 *
 * Native Apple9/Apple10 SSA Register Allocator:
 * Operates directly on struct agx_apple9_vir_program in 16-bit half-register
 * units on Apple9 (0..191 half-regs / 0..95 GPRs, 4 uint64_t bitset words) and
 * 32-bit GPR units on Apple10 (0..125 GPRs) + RA_MEM spill words (0..8191).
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
   uint32_t src[8];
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
      *error = agx_apple9_oom(program, "out of memory preparing VIR tuples");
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

         struct apple9_ra_operand_group dg =
            apple9_ra_dest_group_arch(program->arch, ins);
         for (unsigned s = 0; s < ins->nr_srcs; ) {
            unsigned width = apple9_ra_source_width(ins, s);
            if (s + width > ins->nr_srcs) {
               *error = "source tuple width exceeds nr_srcs";
               ok = false;
               break;
            }
            if (width > 8u) {
               *error = "source tuple width exceeds 8 registers";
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
            const bool is_tied = (dg.tie_src >= 0 && s == (unsigned)dg.tie_src);
            if (width == 1) {
               if (do_clobbers && is_clobber) {
                  uint32_t copy_v = 0;
                  if (!apple9_ra_vir_grow_values(program, spill, 1, &copy_v) ||
                      !a9_emit_ssa_before(program, blk, ins, AGX_APPLE9_VIR_MOV,
                                          copy_v, 1, &s0, 1)) {
                     *error = agx_apple9_oom(
                        program, "out of memory emitting clobber VIR_MOV");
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

            const bool shared = !is_clobber && !is_tied && width <= 4;
            uint32_t csrcs[8], base = s0;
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
                     *error = agx_apple9_oom(program, "out of memory emitting VIR_COLLECT");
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
   unsigned moves, collect, opens_fresh_gpr, async_waw, compact_r64, bank_conflict, reg;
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
   uint32_t src[8];
   uint8_t nr_srcs, dest_components, align, max_gpr;
   uint64_t weight;
   struct a9_collect_ref *next;
};
struct a9_tuple_hint {
   uint32_t webs[8];
   uint8_t width, align, max_gpr;
   uint64_t weight;
   struct a9_tuple_hint *next;
};

struct a9_ra_ctx {
   void *memctx;
   struct agx_apple9_vir_program *program;
   struct apple9_ra_spill_state *spill;
   const struct apple9_ra_liveness_info *liveness;
   struct agx_apple9_block **cfg_blocks;
   enum agx_arch arch;
   unsigned num_cfg_blocks, orig_vcount, bound, reserved, reserved_low, reg_count;
   bool any_split, needs_spill_headroom;
   const char *error;

   unsigned val_cap;
   uint8_t *phys; /* half-register index 0..251 (even for 32-bit/multi-word) */
   uint32_t *orig_ssa, *last_reg;
   BITSET_WORD *visited;
   BITSET_WORD *is_half;

   uint64_t used_hregs[4], pinned[4];
   uint32_t reg_to_ssa[AGX_MAX_HALF_REGISTER_COUNT];

   struct { uint64_t live[4], dead[4]; bool active; } async_pending[6];
   unsigned async_next;
   uint64_t async_dead_hregs[4];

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
   uint8_t *collect_align;
   uint8_t *collect_max_gpr;
   struct a9_tuple_hint **web_tuple_hints;
   uint32_t *web_last_reg;
   unsigned web_alloc;
   uint8_t *precolor_hint;
   uint32_t *pack_partner;
   uint8_t *pack_side;

   uint32_t affinity_ssa;
   unsigned affinity_reg, reg_prefs_count;
   struct a9_phi_reg_pref reg_prefs[AGX_MAX_HALF_REGISTER_COUNT];
   int16_t reg_pref_index[AGX_MAX_HALF_REGISTER_COUNT];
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

static const char *
a9_register_pressure(struct agx_apple9_vir_program *program, const char *message)
{
   if (program->error != AGX_COMPILE_OOM)
      program->error = AGX_COMPILE_REGISTER_PRESSURE;
   return message;
}

static inline bool
a9_ctx_fail(struct a9_ra_ctx *rctx, const char *msg, bool headroom)
{
   rctx->needs_spill_headroom |= headroom;
   rctx->error = msg;
   return false;
}

static bool
a9_ctx_oom(struct a9_ra_ctx *rctx, const char *msg)
{
   return a9_ctx_fail(rctx, agx_apple9_oom(rctx->program, msg), false);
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
   BITSET_WORD *half = vis ? reralloc(rctx->memctx, rctx->is_half, BITSET_WORD, new_words) : NULL;
   if (phys) rctx->phys = phys;
   if (orig) rctx->orig_ssa = orig;
   if (last) rctx->last_reg = last;
   if (vis) rctx->visited = vis;
   if (half) rctx->is_half = half;
   if (!half)
      return a9_ctx_oom(rctx, "out of memory growing RA value tables");

   memset(phys + old_cap, AGX_APPLE9_PHYS_INVALID, new_cap - old_cap);
   for (unsigned v = old_cap; v < new_cap; ++v) {
      orig[v] = v;
      last[v] = UINT32_MAX;
   }
   if (new_words > old_words) {
      memset(vis + old_words, 0, (new_words - old_words) * sizeof(*vis));
      memset(half + old_words, 0, (new_words - old_words) * sizeof(*half));
   }
   rctx->val_cap = new_cap;
   return true;
}

static bool
a9_ra_grow_values(struct a9_ra_ctx *rctx, unsigned extra, uint32_t *base_out)
{
   if (!apple9_ra_vir_grow_values(rctx->program, rctx->spill, extra, base_out))
      return a9_ctx_oom(rctx, "out of memory growing VIR values");
   return a9_ra_ensure_val_cap(rctx, rctx->program->value_count);
}

static inline unsigned
a9_val_hwidth(const struct a9_ra_ctx *rctx, uint32_t v)
{
   return (v < rctx->val_cap && rctx->is_half && BITSET_TEST(rctx->is_half, v))
             ? 1u
             : 2u;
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
         rctx->error = agx_apple9_oom(
            rctx->program, "out of memory tracking active SSA splits");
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
a9_assign_hreg_val(struct a9_ra_ctx *rctx, uint32_t v, unsigned h)
{
   unsigned hw = a9_val_hwidth(rctx, v);
   assert(h + hw <= rctx->bound * 2u && h + hw <= AGX_MAX_HALF_REGISTER_COUNT);
   assert(hw == 1u || (h & 1u) == 0);
   rctx->phys[v] = (uint8_t)h;
   rctx->last_reg[v] = h;
   if (rctx->orig_ssa[v] < rctx->orig_vcount) {
      uint32_t orig = rctx->orig_ssa[v];
      rctx->last_reg[orig] = h;
      if (rctx->phi_web && rctx->web_last_reg) {
         unsigned root = phi_web_find(rctx->phi_web, orig);
         if (root < rctx->web_alloc)
            rctx->web_last_reg[root] = h;
      }
   }
   BITSET_SET(rctx->visited, v);
   rctx->reg_count = MAX2(rctx->reg_count, ((h + hw - 1u) >> 1) + 1u);
   rctx->affinity_ssa = UINT32_MAX;
}

static inline void
a9_occupy_hreg(struct a9_ra_ctx *rctx, uint32_t v, unsigned h)
{
   unsigned hw = a9_val_hwidth(rctx, v);
   hreg_set_range(rctx->used_hregs, h, hw);
   for (unsigned k = 0; k < hw; ++k)
      rctx->reg_to_ssa[h + k] = v;
   a9_assign_hreg_val(rctx, v, h);
}

static inline void
a9_release_hreg(struct a9_ra_ctx *rctx, unsigned h, uint32_t ssa)
{
   unsigned hw = a9_val_hwidth(rctx, ssa);
   if (h + hw <= AGX_MAX_HALF_REGISTER_COUNT) {
      for (unsigned k = 0; k < hw; ++k) {
         if (rctx->reg_to_ssa[h + k] == ssa) {
            hreg_clear(rctx->used_hregs, h + k);
            rctx->reg_to_ssa[h + k] = AGX_APPLE9_VREG_INVALID;
         }
      }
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
a9_web_tuple_hint_reg(struct a9_ra_ctx *rctx, uint32_t orig,
                      uint64_t *weight_out)
{
   if (weight_out)
      *weight_out = 0;
   if (!rctx->phi_web || !rctx->web_tuple_hints || orig >= rctx->orig_vcount)
      return UINT_MAX;
   unsigned root = phi_web_find(rctx->phi_web, orig);
   if (root >= rctx->web_alloc)
      return UINT_MAX;
   struct a9_tuple_hint *hints = rctx->web_tuple_hints[root];
   if (!hints)
      return UINT_MAX;

   unsigned best_hreg = UINT_MAX;
   uint64_t best_weight = 0;
   struct a9_tuple_hint *top = NULL;
   unsigned top_lane = UINT_MAX;

   for (struct a9_tuple_hint *h = hints; h; h = h->next) {
      unsigned ours = UINT_MAX;
      for (unsigned k = 0; k < h->width; ++k) {
         if (h->webs[k] == root) {
            ours = k;
            break;
         }
      }
      if (ours == UINT_MAX)
         continue;
      if (!top || h->weight > top->weight) {
         top = h;
         top_lane = ours;
      }
      if (h->weight < best_weight)
         continue;

      const unsigned align = MAX2((unsigned)h->align, 1u);
      const unsigned op_bound =
         h->max_gpr ? MIN2(rctx->bound, (unsigned)h->max_gpr + 1u) : rctx->bound;
      const unsigned first = ALIGN_POT(rctx->reserved, align);

      for (unsigned s = 0; s < h->width; ++s) {
         if (s == ours)
            continue;
         unsigned peer_web = h->webs[s];
         if (peer_web >= rctx->web_alloc)
            continue;
         unsigned ph = rctx->web_last_reg[peer_web];
         if (ph == UINT32_MAX || (ph & 1u) != 0)
            continue;
         unsigned pr = a9_hreg_gpr(ph);
         if (pr < s)
            continue;
         unsigned base = pr - s;
         if ((base % align) != 0 || base < first || base + h->width > op_bound)
            continue;
         unsigned target = base + ours;
         if (target < op_bound &&
             (h->weight > best_weight || !hreg_test_gpr_any(rctx->used_hregs, target))) {
            best_weight = h->weight;
            best_hreg = target * 2u;
         }
      }
   }
   if (best_hreg != UINT_MAX) {
      if (weight_out)
         *weight_out = best_weight;
      return best_hreg;
   }

   if (top && top_lane != UINT_MAX) {
      const unsigned align = MAX2((unsigned)top->align, 1u);
      const unsigned op_bound =
         top->max_gpr ? MIN2(rctx->bound, (unsigned)top->max_gpr + 1u)
                      : rctx->bound;
      const unsigned first = ALIGN_POT(rctx->reserved, align);
      for (unsigned base = first; base + top->width <= op_bound; base += align) {
         if (!hreg_test_range(rctx->used_hregs, base * 2u, top->width * 2u)) {
            if (weight_out)
               *weight_out = top->weight;
            return (base + top_lane) * 2u;
         }
      }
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

   /* Coalesce VIR_PACK_2X16 half-register pairs directly into (rNl, rNh). */
   if (rctx->pack_partner && rctx->pack_partner[ssa] != AGX_APPLE9_VREG_INVALID &&
       a9_val_hwidth(rctx, ssa) == 1u) {
      uint32_t partner = rctx->pack_partner[ssa];
      uint8_t side = rctx->pack_side[ssa];
      unsigned hres = rctx->reserved * 2u, hbound = rctx->bound * 2u;
      if (partner < rctx->val_cap && BITSET_TEST(rctx->visited, partner) &&
          rctx->phys[partner] < hbound) {
         unsigned ph = rctx->phys[partner];
         if (side == 0 && (ph & 1u) == 1u && ph - 1u >= hres)
            return ph - 1u;
         if (side == 1 && (ph & 1u) == 0u && ph + 1u < hbound)
            return ph + 1u;
      }
      if (side == 0) {
         for (unsigned h = hres; h + 1u < hbound; h += 2u) {
            if (!hreg_test(rctx->used_hregs, h) &&
                !hreg_test(rctx->used_hregs, h + 1u) &&
                !hreg_test(rctx->pinned, h) && !hreg_test(rctx->pinned, h + 1u))
               return h;
         }
      }
   }

   unsigned web_hint = a9_web_tuple_hint_reg(rctx, ssa, NULL);
   if (web_hint != UINT_MAX)
      return web_hint;
   struct a9_collect_ref *refs = rctx->collect_refs[ssa];
   if (!refs)
      return UINT_MAX;

   unsigned best_hreg = UINT_MAX;
   uint64_t best_weight = 0;
   struct a9_collect_ref *top = NULL;
   for (struct a9_collect_ref *ref = refs; ref; ref = ref->next) {
      if (!top || ref->weight > top->weight)
         top = ref;
      unsigned ours = (ref->weight >= best_weight) ? a9_collect_ref_lane(ref, ssa)
                                                   : UINT_MAX;
      if (ours == UINT_MAX)
         continue;
      unsigned width = ref->dest_components;
      unsigned align = MAX2((unsigned)ref->align, 1u);
      unsigned op_bound =
         ref->max_gpr ? MIN2(rctx->bound, (unsigned)ref->max_gpr + 1u)
                      : rctx->bound;
      unsigned first = ALIGN_POT(rctx->reserved, align);
      for (unsigned s = 0; s < ref->nr_srcs; ++s) {
         uint32_t other = ref->src[s];
         if (other == ssa || other >= rctx->val_cap ||
             !BITSET_TEST(rctx->visited, other) ||
             rctx->phys[other] == AGX_APPLE9_PHYS_INVALID ||
             (rctx->phys[other] & 1u) != 0 ||
             rctx->phys[other] < 2u * s)
            continue;
         unsigned base = a9_hreg_gpr(rctx->phys[other]) - s;
         if ((base % align) == 0 && base >= first && base + width <= op_bound &&
             base + ours < op_bound &&
             (ref->weight > best_weight ||
              !hreg_test_gpr_any(rctx->used_hregs, base + ours))) {
            best_weight = ref->weight;
            best_hreg = (base + ours) * 2u;
         }
      }
   }
   if (best_hreg != UINT_MAX)
      return best_hreg;

   unsigned ours = top ? a9_collect_ref_lane(top, ssa) : UINT_MAX;
   if (ours != UINT_MAX) {
      unsigned align = MAX2((unsigned)top->align, 1u);
      unsigned op_bound =
         top->max_gpr ? MIN2(rctx->bound, (unsigned)top->max_gpr + 1u)
                      : rctx->bound;
      unsigned first = ALIGN_POT(rctx->reserved, align);
      for (unsigned base = first; base + top->dest_components <= op_bound;
           base += align) {
         if (!hreg_test_range(rctx->used_hregs, base * 2u, top->dest_components * 2u))
            return (base + ours) * 2u;
      }
   }
   return UINT_MAX;
}

static void
a9_add_reg_pref(struct a9_ra_ctx *rctx, unsigned reg, uint64_t edge,
                uint64_t affinity, uint64_t dead)
{
   if (reg >= AGX_MAX_HALF_REGISTER_COUNT)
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

      uint64_t th_weight = 0;
      unsigned th_reg = a9_web_tuple_hint_reg(rctx, orig, &th_weight);
      if (th_reg != UINT_MAX && th_weight > 0)
         a9_add_reg_pref(rctx, th_reg, th_weight, 0, 0);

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
         uint64_t locs[4] = {0, 0, 0, 0};
         for (struct a9_phi_dead_dest *d = g->dests; d; d = d->next) {
            uint32_t dv = d->dst_ssa;
            if (dv < rctx->val_cap && rctx->last_reg[dv] < AGX_MAX_HALF_REGISTER_COUNT) {
               hreg_set(locs, rctx->last_reg[dv]);
            } else if (dv < rctx->orig_vcount) {
               unsigned droot = phi_web_find(rctx->phi_web, dv);
               for (uint32_t v = rctx->web_members[droot].head; v != UINT32_MAX;
                    v = rctx->web_members[v].next) {
                  if (v < rctx->orig_vcount && v != orig &&
                      rctx->last_reg[v] < AGX_MAX_HALF_REGISTER_COUNT)
                     hreg_set(locs, rctx->last_reg[v]);
               }
            }
         }
         for (unsigned w = 0; w < 4; ++w) {
            for (uint64_t bits = locs[w]; bits; )
               a9_add_reg_pref(rctx, (w * 64u) + u_bit_scan64(&bits), 0, 0, g->weight);
         }
      }

      if (rctx->fma_peers && root < rctx->fma_peers_count &&
          rctx->fma_peers[root].count > 0) {
         const struct a9_fma_peers *fp = &rctx->fma_peers[root];
         for (unsigned k = 0; k < fp->count; ++k) {
            unsigned ph = UINT_MAX, fallback = UINT_MAX;
            for (uint32_t v = rctx->web_members[fp->peer[k]].head;
                 v != UINT32_MAX; v = rctx->web_members[v].next) {
               if (v >= rctx->orig_vcount)
                  continue;
               uint32_t cur = a9_resolve_cur(rctx, v);
               if (cur < rctx->val_cap && rctx->phys[cur] < AGX_MAX_HALF_REGISTER_COUNT) {
                  unsigned cand = rctx->phys[cur];
                  if (hreg_test(rctx->used_hregs, cand) && rctx->reg_to_ssa[cand] == cur) {
                     ph = cand;
                     break;
                  }
                  if (fallback == UINT_MAX)
                     fallback = cand;
               }
               if (fallback == UINT_MAX && v < rctx->val_cap &&
                   rctx->last_reg[v] < AGX_MAX_HALF_REGISTER_COUNT)
                  fallback = rctx->last_reg[v];
            }
            if (ph == UINT_MAX)
               ph = fallback;
            if (ph < AGX_MAX_HALF_REGISTER_COUNT)
               rctx->bank_conflict[a9_hreg_gpr(ph) % 3u] += fp->weight[k];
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
   if (a.opens_fresh_gpr != b.opens_fresh_gpr) return a.opens_fresh_gpr < b.opens_fresh_gpr;
   if (a.async_waw != b.async_waw) return a.async_waw < b.async_waw;
   if (a.compact_r64 != b.compact_r64) return a.compact_r64 < b.compact_r64;
   if (a.bank_conflict != b.bank_conflict) return a.bank_conflict < b.bank_conflict;
   return a.reg < b.reg;
}

/* =========================================================================
 * Acyclic SSA Live-Range Splitting, Window Selection & Victim Eviction
 * ========================================================================= */

static bool
a9_evict_hreg(struct a9_ra_ctx *rctx, unsigned h_victim,
              const uint64_t forbid[4], struct agx_apple9_vir_instr *before)
{
   assert(hreg_test(rctx->used_hregs, h_victim) && !hreg_test(rctx->pinned, h_victim));
   uint32_t u = rctx->reg_to_ssa[h_victim];
   assert(u != AGX_APPLE9_VREG_INVALID && u < rctx->val_cap);
   unsigned uh = rctx->phys[u];
   unsigned uw = a9_val_hwidth(rctx, u);
   unsigned hres = rctx->reserved * 2u, hbound = rctx->bound * 2u;

   unsigned h_free = UINT_MAX;
   if (uw == 1u) {
      /* Prefer packing the evicted 16-bit value into a GPR whose sibling half
       * is already occupied so we avoid fragmenting a free 32-bit GPR pair. */
      unsigned fallback = UINT_MAX;
      for (unsigned h = hres; h < hbound; ++h) {
         if (hreg_test(rctx->used_hregs, h) || hreg_test(rctx->pinned, h) ||
             hreg_test(forbid, h))
            continue;
         if (hreg_test(rctx->used_hregs, h ^ 1u)) {
            h_free = h;
            break;
         }
         if (fallback == UINT_MAX)
            fallback = h;
      }
      if (h_free == UINT_MAX)
         h_free = fallback;
   } else {
      assert(uw == 2u && (uh & 1u) == 0);
      for (unsigned h = hres; h + 1u < hbound; h += 2u) {
         if (!hreg_test_range(rctx->used_hregs, h, 2u) &&
             !hreg_test_range(rctx->pinned, h, 2u) &&
             !hreg_test_range(forbid, h, 2u)) {
            h_free = h;
            break;
         }
      }
      if (h_free == UINT_MAX) {
         /* 1-step defragmenter: if no full even 32-bit GPR is free, move one
          * unpinned 16-bit occupant out of a half-occupied GPR into another
          * free half-register so its GPR becomes a full even pair. */
         for (unsigned h = hres; h + 1u < hbound; h += 2u) {
            if (hreg_test_range(rctx->pinned, h, 2u) ||
                hreg_test_range(forbid, h, 2u))
               continue;
            bool u0 = hreg_test(rctx->used_hregs, h);
            bool u1 = hreg_test(rctx->used_hregs, h + 1u);
            if (u0 == u1)
               continue;
            unsigned h_occ = u0 ? h : (h + 1u);
            uint32_t occ = rctx->reg_to_ssa[h_occ];
            if (occ == AGX_APPLE9_VREG_INVALID || a9_val_hwidth(rctx, occ) != 1u)
               continue;
            uint64_t defrag_forbid[4] = {forbid[0], forbid[1], forbid[2], forbid[3]};
            hreg_set_range(defrag_forbid, h, 2u);
            hreg_set_range(defrag_forbid, uh, 2u);
            bool has_other_free = false;
            for (unsigned t = hres; t < hbound; ++t) {
               if (!hreg_test(rctx->used_hregs, t) &&
                   !hreg_test(rctx->pinned, t) &&
                   !hreg_test(defrag_forbid, t)) {
                  has_other_free = true;
                  break;
               }
            }
            if (!has_other_free)
               continue;
            if (!a9_evict_hreg(rctx, h_occ, defrag_forbid, before))
               return false;
            h_free = h;
            break;
         }
      }
   }

   if (h_free == UINT_MAX)
      return a9_ctx_fail(rctx, a9_register_pressure(
         rctx->program, "no free GPR available for live-range eviction"), true);

   uint32_t u_new = 0;
   if (!a9_ra_grow_values(rctx, 1, &u_new))
      return false;
   if (uw == 1u)
      BITSET_SET(rctx->is_half, u_new);
   if (!a9_emit_ssa_before(rctx->program, rctx->cur_block, before,
                           AGX_APPLE9_VIR_MOV, u_new, 1, &u, 1))
      return a9_ctx_oom(rctx, "out of memory emitting eviction VIR_MOV");

   uint32_t orig_v = rctx->orig_ssa[u];
   rctx->orig_ssa[u_new] = orig_v;
   if (unlikely(!a9_set_cur_ssa(rctx, orig_v, u_new)))
      return false;
   rctx->any_split = true;

   a9_release_hreg(rctx, uh, u);
   a9_occupy_hreg(rctx, u_new, h_free);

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
a9_window_mask_256(const uint64_t avail[4], unsigned hwidth, unsigned halign,
                   unsigned hfirst, unsigned hlast, uint64_t out[4])
{
   uint64_t w[4] = {avail[0], avail[1], avail[2], avail[3]};
   for (unsigned k = 1; k < hwidth; ++k) {
      unsigned word_sh = k >> 6;
      unsigned bit_sh = k & 63u;
      for (unsigned i = 0; i < 4u; ++i) {
         uint64_t s = 0ull;
         if (i + word_sh < 4u) {
            s = avail[i + word_sh] >> bit_sh;
            if (bit_sh && i + word_sh + 1u < 4u)
               s |= avail[i + word_sh + 1u] << (64u - bit_sh);
         }
         w[i] &= s;
      }
   }
   static const uint64_t align_mask[17] = {
      [1]  = ~0ull,
      [2]  = 0x5555555555555555ull,
      [4]  = 0x1111111111111111ull,
      [8]  = 0x0101010101010101ull,
      [16] = 0x0001000100010001ull,
   };
   unsigned a = halign ? halign : 1u;
   assert(a == 1 || a == 2 || a == 4 || a == 8 || a == 16);
   uint64_t am = align_mask[a];
   for (unsigned i = 0; i < 4u; ++i) {
      unsigned base = i * 64u;
      uint64_t rmask = 0ull;
      if (hlast >= base && hfirst < base + 64u) {
         unsigned lo = hfirst > base ? (hfirst - base) : 0u;
         unsigned hi = MIN2(hlast - base, 63u);
         rmask = (~0ull << lo) & (~0ull >> (63u - hi));
      }
      out[i] = w[i] & rmask & am;
   }
}

static unsigned
a9_choose_window(struct a9_ra_ctx *rctx, uint32_t ssa, unsigned hwidth,
                 unsigned halign, unsigned hfirst, unsigned hlast,
                 unsigned extra_hint_hreg, unsigned *moves_out)
{
   if (hfirst > hlast || hwidth == 0 ||
       hlast + hwidth > AGX_MAX_HALF_REGISTER_COUNT) {
      if (moves_out)
         *moves_out = UINT_MAX;
      return UINT_MAX;
   }

   a9_cache_phi_prefs(rctx, ssa);
   const unsigned hint = extra_hint_hreg != UINT_MAX ? extra_hint_hreg : rctx->affinity_reg;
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
      .bank_conflict = (hwidth <= 2u) ? rctx->bank_conflict_min : 0u,
   };

   const uint64_t free_avail[4] = {
      ~(rctx->used_hregs[0] | rctx->pinned[0]),
      ~(rctx->used_hregs[1] | rctx->pinned[1]),
      ~(rctx->used_hregs[2] | rctx->pinned[2]),
      ~(rctx->used_hregs[3] | rctx->pinned[3]),
   };
   uint64_t cand_mask[4];
   a9_window_mask_256(free_avail, hwidth, halign, hfirst, hlast, cand_mask);
   const bool any_free = (cand_mask[0] | cand_mask[1] | cand_mask[2] | cand_mask[3]) != 0;
   if (!any_free) {
      const uint64_t unpinned[4] = {
         ~rctx->pinned[0], ~rctx->pinned[1], ~rctx->pinned[2], ~rctx->pinned[3],
      };
      a9_window_mask_256(unpinned, hwidth, halign, hfirst, hlast, cand_mask);
   }

   unsigned chosen = UINT_MAX;
   struct a9_placement_cost best = { .moves = UINT_MAX };
   for (unsigned w = 0; w < 4u; ++w) {
      for (uint64_t bits = cand_mask[w]; bits; ) {
         unsigned h = (w * 64u) + u_bit_scan64(&bits);
         if (chosen != UINT_MAX) {
            struct a9_placement_cost fl = base_floor;
            fl.reg = h;
            if (last_pref == UINT_MAX || h > last_pref) {
               fl.dead = rctx->dead_total;
               fl.edge = rctx->edge_total;
               fl.affinity = rctx->affinity_total;
            }
            fl.collect = (hint != UINT_MAX && hint < h);
            fl.opens_fresh_gpr = 0u;
            fl.compact_r64 = (compact_alu && h + hwidth > 128u);
            if (a9_placement_cheaper(best, fl)) {
               w = 4u;
               break;
            }
         }

         struct a9_placement_cost cost = {
            .dead = rctx->dead_total, .edge = rctx->edge_total,
            .affinity = rctx->affinity_total,
            .collect = (hint != UINT_MAX && hint != h),
            .opens_fresh_gpr =
               (hwidth == 1u && !hreg_test(rctx->used_hregs, h ^ 1u)) ? 1u : 0u,
            .compact_r64 = (compact_alu && h + hwidth > 128u),
            .bank_conflict =
               (hwidth <= 2u) ? rctx->bank_conflict[a9_hreg_gpr(h) % 3u] : 0u,
            .reg = h,
         };
         int16_t idx = rctx->reg_pref_index[h];
         if (idx >= 0) {
            cost.dead -= rctx->reg_prefs[idx].dead;
            cost.edge -= rctx->reg_prefs[idx].edge;
            cost.affinity -= rctx->reg_prefs[idx].affinity;
         }
         uint32_t last_victim = AGX_APPLE9_VREG_INVALID;
         for (unsigned c = 0; c < hwidth; ++c) {
            cost.async_waw += hreg_test(rctx->async_dead_hregs, h + c);
            if (!any_free && hreg_test(rctx->used_hregs, h + c)) {
               uint32_t v = rctx->reg_to_ssa[h + c];
               if (v != last_victim) {
                  cost.moves++;
                  last_victim = v;
               }
            }
         }
         if (chosen == UINT_MAX || a9_placement_cheaper(cost, best)) {
            best = cost;
            chosen = h;
         }
      }
   }

   if (moves_out)
      *moves_out = (chosen != UINT_MAX) ? best.moves : UINT_MAX;
   return chosen;
}

static bool
a9_vacate_window(struct a9_ra_ctx *rctx, unsigned hbase, unsigned hwidth,
                 struct agx_apple9_vir_instr *before)
{
   uint64_t forbid[4] = {0, 0, 0, 0};
   hreg_set_range(forbid, hbase, hwidth);
   for (unsigned c = 0; c < hwidth; ++c) {
      if (hreg_test(rctx->used_hregs, hbase + c) &&
          !a9_evict_hreg(rctx, hbase + c, forbid, before))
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
   const struct apple9_ra_operand_group dg =
      apple9_ra_dest_group_arch(rctx->arch, ins);

   for (unsigned s = 0; s < nr_srcs; ) {
      struct apple9_ra_operand_group sg =
         apple9_ra_source_group_arch(rctx->arch, ins, s);
      unsigned w = sg.width;
      unsigned align = MAX2((unsigned)sg.align, 1u);
      if (w == 0 || w > 8 || s + w > nr_srcs)
         return a9_ctx_fail(rctx, "source tuple width exceeds instruction nr_srcs", false);

      struct a9_src s0_src = a9_src_at(ins, s);
      const bool is_tied = (dg.tie_src >= 0 && s == (unsigned)dg.tie_src);
      const unsigned op_bound =
         sg.max_gpr ? MIN2(rctx->bound, (unsigned)sg.max_gpr + 1u) : rctx->bound;
      const bool constrained =
         (w > 1 || align > 1 || is_tied || op_bound < rctx->bound);
      if (!constrained || !a9_src_is_ssa(s0_src) ||
          apple9_ra_value_is_mem(rctx->spill, s0_src.value)) {
         s += w;
         continue;
      }

      uint32_t s0 = s0_src.value;
      unsigned hw = 2u * w;
      unsigned base_h = rctx->phys[s0];
      unsigned base_r = a9_hreg_gpr(base_h);
      bool ok_tuple = base_h < AGX_MAX_HALF_REGISTER_COUNT &&
                      (base_h & 1u) == 0 && base_r >= rctx->reserved &&
                      base_r < op_bound && base_r + w <= op_bound &&
                      (base_r % align) == 0;
      for (unsigned k = 1; ok_tuple && k < w; ++k)
         ok_tuple &= (rctx->phys[a9_src_at(ins, s + k).value] == base_h + 2u * k);

      /* A tied source (e.g. MMA16 C == D) is overwritten in-place by the dest:
       * it can only stay in-place if every lane dies here, is not retained,
       * does not overlap any earlier pinned operand (A/B), and is not also
       * read by another source of this instruction. */
      if (ok_tuple && is_tied) {
         for (unsigned k = 0; ok_tuple && k < w; ++k) {
            struct a9_src sk = a9_src_at(ins, s + k);
            if (!sk.kill || sk.retain ||
                hreg_test_range(rctx->pinned, base_h + 2u * k, 2u)) {
               ok_tuple = false;
               break;
            }
            for (unsigned t = 0; t < nr_srcs; ++t) {
               if (t >= s && t < s + w)
                  continue;
               struct a9_src ts = a9_src_at(ins, t);
               if (a9_src_is_ssa(ts) && ts.value == sk.value) {
                  ok_tuple = false;
                  break;
               }
            }
         }
      }

      if (ok_tuple) {
         hreg_set_range(rctx->pinned, base_h, hw);
         s += w;
         continue;
      }

      unsigned first = ALIGN_POT(rctx->reserved, align);
      if (w > op_bound || first > op_bound - w)
         return a9_ctx_fail(rctx, a9_register_pressure(
            rctx->program, "constrained source has no legal GPR window"), false);
      unsigned hfirst = first * 2u, hlast = (op_bound - w) * 2u, moves = 0;
      uint64_t saved_pin[4] = {
         rctx->pinned[0], rctx->pinned[1], rctx->pinned[2], rctx->pinned[3],
      };
      for (unsigned k = 0; k < w; ++k) {
         uint32_t sv = a9_src_at(ins, s + k).value;
         unsigned sh = rctx->phys[sv];
         unsigned shw = a9_val_hwidth(rctx, sv);
         if (sh + shw <= AGX_MAX_HALF_REGISTER_COUNT)
            hreg_set_range(rctx->pinned, sh, shw);
      }
      unsigned h_dst = a9_choose_window(rctx, s0, hw, align * 2u, hfirst, hlast,
                                        UINT_MAX, &moves);
      memcpy(rctx->pinned, saved_pin, sizeof(saved_pin));
      if (h_dst == UINT_MAX)
         h_dst = a9_choose_window(rctx, s0, hw, align * 2u, hfirst, hlast,
                                  UINT_MAX, &moves);
      if (h_dst == UINT_MAX)
         return a9_ctx_fail(rctx, "constrained source constraints are unsatisfiable", true);
      if (moves > 0 && !a9_vacate_window(rctx, h_dst, hw, ins))
         return false;

      uint32_t tbase = 0, csrcs[8];
      for (unsigned k = 0; k < w; ++k)
         csrcs[k] = a9_src_at(ins, s + k).value;
      if (!a9_ra_grow_values(rctx, w, &tbase))
         return false;
      enum agx_apple9_vir_opcode copy_op =
         (w == 1) ? AGX_APPLE9_VIR_MOV : AGX_APPLE9_VIR_COLLECT;
      struct agx_apple9_vir_instr *reloc = a9_emit_ssa_before(
         rctx->program, rctx->cur_block, ins, copy_op, tbase, w, csrcs, w);
      if (!reloc)
         return a9_ctx_oom(rctx, "out of memory emitting source relocation copy");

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
               agx_apple9_vir_set_src_killed(reloc, k, true);
               a9_release_hreg(rctx, rctx->phys[csrcs[k]], csrcs[k]);
            }
         }
         struct a9_src *dsp = a9_src_ptr(ins, dst_s);
         dsp->value = tbase + k;
         dsp->kill = 1;
         dsp->retain = 0;
         hreg_set_range(rctx->pinned, h_dst + 2u * k, 2u);
         a9_occupy_hreg(rctx, tbase + k, h_dst + 2u * k);
      }
      rctx->any_split = true;
      s += w;
   }
   return true;
}

static bool
a9_assign_dest(struct a9_ra_ctx *rctx, struct agx_apple9_vir_instr *ins)
{
   if (!a9_dst_is_ssa(ins->dst))
      return true;
   if (apple9_ra_value_is_mem(rctx->spill, ins->dst.value)) {
      for (unsigned c = 0; c < ins->dst.comps; ++c)
         BITSET_SET(rctx->visited, ins->dst.value + c);
      return true;
   }

   unsigned w = ins->dst.comps;
   struct apple9_ra_operand_group dc =
      apple9_ra_dest_group_arch(rctx->arch, ins);

   /* Tied destination (e.g. accumulating VIR_MMA16 D == C): a9_assign_constrained_sources
    * has already ensured the tied source sits in a killed, aligned, non-aliased
    * window; assign D to that exact window in-place. */
   if (dc.tie_src >= 0) {
      unsigned ts = (unsigned)dc.tie_src;
      if (w == 0 || ts + w > ins->nr_srcs) {
         rctx->error = "tied destination operand exceeds instruction sources";
         return false;
      }
      unsigned chosen_h = rctx->phys[a9_src_at(ins, ts).value];
      unsigned chosen_r = a9_hreg_gpr(chosen_h);
      unsigned align = MAX2((unsigned)dc.align, 1u);
      unsigned op_bound =
         dc.max_gpr ? MIN2(rctx->bound, (unsigned)dc.max_gpr + 1u) : rctx->bound;
      if ((chosen_h & 1u) != 0 || chosen_r < rctx->reserved ||
          chosen_r + w > op_bound || (chosen_r % align) != 0) {
         rctx->error = "tied destination window violates alignment or bounds";
         return false;
      }
      for (unsigned c = 0; c < w; ++c) {
         uint32_t sv = a9_src_at(ins, ts + c).value;
         assert(rctx->phys[sv] == chosen_h + 2u * c);
         a9_release_hreg(rctx, chosen_h + 2u * c, sv);
         a9_occupy_hreg(rctx, ins->dst.value + c, chosen_h + 2u * c);
      }
      return true;
   }

   unsigned dst_hw = (w == 1u) ? a9_val_hwidth(rctx, ins->dst.value) : (2u * w);
   unsigned align = MAX2((unsigned)dc.align, 1u);
   unsigned max_gpr = dc.max_gpr;
   bool hinted_constraint = false;
   if ((ins->op == AGX_APPLE9_VIR_COLLECT || w > 1u) &&
       ins->dst.value < rctx->orig_vcount) {
      if (rctx->collect_align && rctx->collect_align[ins->dst.value] > align) {
         align = rctx->collect_align[ins->dst.value];
         hinted_constraint |= (ins->op != AGX_APPLE9_VIR_COLLECT);
      }
      if (rctx->collect_max_gpr && rctx->collect_max_gpr[ins->dst.value] > 0) {
         unsigned hinted_max = max_gpr
            ? MIN2(max_gpr, (unsigned)rctx->collect_max_gpr[ins->dst.value])
            : (unsigned)rctx->collect_max_gpr[ins->dst.value];
         if (hinted_max != max_gpr) {
            max_gpr = hinted_max;
            hinted_constraint |= (ins->op != AGX_APPLE9_VIR_COLLECT);
         }
      }
   }
   unsigned op_bound =
      max_gpr ? MIN2(rctx->bound, max_gpr + 1u) : rctx->bound;
   unsigned first = ALIGN_POT(rctx->reserved, align);
   if (hinted_constraint && (w == 0 || w > op_bound || first > op_bound - w)) {
      align = MAX2((unsigned)dc.align, 1u);
      max_gpr = dc.max_gpr;
      op_bound = max_gpr ? MIN2(rctx->bound, max_gpr + 1u) : rctx->bound;
      first = ALIGN_POT(rctx->reserved, align);
      hinted_constraint = false;
   }
   if (w == 0 || w > op_bound || first > op_bound - w) {
      rctx->error = a9_register_pressure(
         rctx->program, "destination operand has no aligned allocatable GPR window");
      return false;
   }
   unsigned halign = (dst_hw == 1u) ? 1u : (align * 2u);
   unsigned hfirst = first * 2u;
   unsigned hop_bound = op_bound * 2u;
   unsigned hlast = hop_bound - dst_hw;

   uint64_t reusable[4] = {0, 0, 0, 0};
   unsigned extra_hint = UINT_MAX;

   if ((ins->op == AGX_APPLE9_VIR_MOV || ins->op == AGX_APPLE9_VIR_ZERO_HI16) &&
       ins->nr_srcs >= 1 && w == 1 && a9_src_is_ssa(ins->srcs[0]) &&
       !apple9_ra_value_is_mem(rctx->spill, ins->srcs[0].value)) {
      uint32_t sv = ins->srcs[0].value;
      unsigned sh = rctx->phys[sv];
      unsigned shw = a9_val_hwidth(rctx, sv);
      if (ins->srcs[0].kill && sh >= hfirst && sh + shw <= hop_bound) {
         hreg_set_range(reusable, sh, shw);
         if ((sh % halign) == 0 && sh <= hlast)
            extra_hint = sh;
      }
   } else if (ins->op == AGX_APPLE9_VIR_PACK_2X16 && ins->nr_srcs == 2) {
      unsigned hl = UINT_MAX, hh = UINT_MAX;
      bool lo_kill = false, hi_kill = false;
      for (unsigned k = 0; k < 2; ++k) {
         struct a9_src src = a9_src_at(ins, k);
         if (!a9_src_is_ssa(src) || apple9_ra_value_is_mem(rctx->spill, src.value))
            continue;
         unsigned sh = rctx->phys[src.value];
         unsigned shw = a9_val_hwidth(rctx, src.value);
         if (src.kill && sh + shw <= hop_bound)
            hreg_set_range(reusable, sh, shw);
         if (k == 0) {
            hl = sh;
            lo_kill = src.kill;
         } else {
            hh = sh;
            hi_kill = src.kill;
         }
      }
      if (hl != UINT_MAX && (hl % halign) == 0 && hl >= hfirst && hl <= hlast) {
         if (hh == hl + 1u)
            extra_hint = hl;
         else if (lo_kill && (!hreg_test(rctx->used_hregs, hl + 1u) ||
                              hreg_test(reusable, hl + 1u)))
            extra_hint = hl;
      }
      if (extra_hint == UINT_MAX && hh != UINT_MAX && (hh & 1u) == 1u &&
          ((hh - 1u) % halign) == 0 &&
          hh - 1u >= hfirst && hh - 1u <= hlast && hi_kill &&
          (!hreg_test(rctx->used_hregs, hh - 1u) || hreg_test(reusable, hh - 1u)))
         extra_hint = hh - 1u;
   } else if (ins->op == AGX_APPLE9_VIR_COLLECT) {
      unsigned best_matches = 0;
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(ins, s);
         unsigned sh = rctx->phys[src.value];
         if (a9_src_is_ssa(src) &&
             !apple9_ra_value_is_mem(rctx->spill, src.value) && src.kill)
            hreg_set_range(reusable, sh, a9_val_hwidth(rctx, src.value));
         if ((sh & 1u) == 0 && sh >= 2u * s && sh - 2u * s >= hfirst &&
             sh - 2u * s <= hlast && ((sh - 2u * s) % halign) == 0) {
            unsigned cand = sh - 2u * s;
            unsigned matches = 0;
            for (unsigned k = 0; k < w; ++k)
               matches += (rctx->phys[a9_src_at(ins, k).value] == cand + 2u * k);
            if (matches > best_matches) {
               best_matches = matches;
               extra_hint = cand;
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
         unsigned sh = rctx->phys[src.value];
         unsigned shw = a9_val_hwidth(rctx, src.value);
         if (sh + shw <= hop_bound)
            hreg_set_range(reusable, sh, shw);
      }
      if (ins->op == AGX_APPLE9_VIR_MMA && agx_apple9_mma_has_c(ins->immediate)) {
         unsigned off[3], sw[3];
         agx_apple9_mma_src_layout(ins->immediate, off, sw);
         if (sw[2] == w) {
            struct a9_src c0 = a9_src_at(ins, off[2]);
            if (a9_src_is_ssa(c0) && !apple9_ra_value_is_mem(rctx->spill, c0.value)) {
               unsigned ch = rctx->phys[c0.value];
               bool all_reusable = (ch % halign) == 0 && ch >= hfirst && ch <= hlast;
               for (unsigned k = 0; k < sw[2] && all_reusable; ++k) {
                  struct a9_src ck = a9_src_at(ins, off[2] + k);
                  all_reusable = a9_src_is_ssa(ck) &&
                                 !apple9_ra_value_is_mem(rctx->spill, ck.value) &&
                                 rctx->phys[ck.value] == ch + 2u * k &&
                                 hreg_test_range(reusable, ch + 2u * k, 2u);
               }
               if (all_reusable)
                  extra_hint = ch;
            }
         }
      }
   }

   uint64_t saved_pin[4] = {
      rctx->pinned[0], rctx->pinned[1], rctx->pinned[2], rctx->pinned[3],
   };
   for (unsigned i = 0; i < 4u; ++i) {
      rctx->used_hregs[i] &= ~reusable[i];
      rctx->pinned[i] &= ~reusable[i];
   }

   /* 4-byte compact FFMA / HFMA requires 2-address reuse (<r64, distinct from peers). */
   if (dc.reuse_killed && w == 1 &&
       (ins->op == AGX_APPLE9_VIR_FMA || ins->op == AGX_APPLE9_VIR_HFMA) &&
       ins->nr_srcs == 3 && !ins->saturate &&
       !a9_instr_has_inline_srcs(ins) && !a9_instr_has_src_mods(ins)) {
      rctx->affinity_ssa = UINT32_MAX;
      a9_cache_phi_prefs(rctx, ins->dst.value);
      if (rctx->affinity_reg == UINT_MAX) {
         const unsigned h[3] = {
            rctx->phys[ins->srcs[0].value], rctx->phys[ins->srcs[1].value],
            rctx->phys[ins->srcs[2].value],
         };
         if (h[0] < 128u && h[1] < 128u && h[2] < 128u) {
            unsigned best_sh = UINT_MAX, best_bc = UINT_MAX;
            for (int s = 2; s >= 0; --s) {
               unsigned sh = h[s];
               if (sh == h[(s + 1) % 3] || sh == h[(s + 2) % 3] ||
                   (sh % halign) != 0 ||
                   sh < hfirst || sh > hlast ||
                   !hreg_test_range(reusable, sh, dst_hw))
                  continue;
               unsigned bc = rctx->bank_conflict[a9_hreg_gpr(sh) % 3u];
               if (best_sh == UINT_MAX || bc < best_bc) {
                  best_sh = sh;
                  best_bc = bc;
               }
            }
            if (best_sh != UINT_MAX)
               extra_hint = best_sh;
         }
      }
   }

   unsigned moves = 0;
   unsigned chosen = a9_choose_window(rctx, ins->dst.value, dst_hw, halign,
                                      hfirst, hlast, extra_hint, &moves);
   if (chosen == UINT_MAX && hinted_constraint) {
      unsigned base_align = MAX2((unsigned)dc.align, 1u);
      unsigned base_bound =
         dc.max_gpr ? MIN2(rctx->bound, (unsigned)dc.max_gpr + 1u) : rctx->bound;
      unsigned base_first = ALIGN_POT(rctx->reserved, base_align);
      if (w <= base_bound && base_first <= base_bound - w)
         chosen = a9_choose_window(rctx, ins->dst.value, dst_hw,
                                   dst_hw == 1u ? 1u : (base_align * 2u),
                                   base_first * 2u, base_bound * 2u - dst_hw,
                                   extra_hint, &moves);
   }
   for (unsigned i = 0; i < 4u; ++i) {
      rctx->used_hregs[i] |= reusable[i];
      rctx->pinned[i] = saved_pin[i];
   }

   if (chosen == UINT_MAX) {
      rctx->needs_spill_headroom = true;
      rctx->error = a9_register_pressure(
         rctx->program, "could not find legal GPR window for instruction dest");
      return false;
   }
   if (moves > 0) {
      uint64_t forbid[4] = {0, 0, 0, 0};
      hreg_set_range(forbid, chosen, dst_hw);
      for (unsigned c = 0; c < dst_hw; ++c) {
         unsigned h = chosen + c;
         if (hreg_test(rctx->used_hregs, h) && !hreg_test(reusable, h) &&
             !a9_evict_hreg(rctx, h, forbid, ins))
            return false;
      }
   }

   for (unsigned c = 0; c < w; ++c)
      a9_occupy_hreg(rctx, ins->dst.value + c, chosen + 2u * c);
   return true;
}

/* =========================================================================
 * Synthetic Split-Join / Loop-Header Phi Repair & Async Dead-Lane Tracking
 * ========================================================================= */

static struct agx_apple9_vir_instr *
a9_emit_synth_phi(struct a9_ra_ctx *rctx, struct agx_apple9_block *block,
                  uint32_t orig_v, unsigned phi_h, bool pick_free_if_used)
{
   struct agx_apple9_vir_instr *phi =
      agx_apple9_vir_emit_phi_instr(rctx->program, block, block->num_cfg_preds);
   if (!phi ||
       !apple9_ra_spill_state_ensure(rctx->spill, rctx->program->value_count) ||
       !a9_ra_ensure_val_cap(rctx, rctx->program->value_count)) {
      if (!rctx->error)
         rctx->error = agx_apple9_oom(
            rctx->program, "out of memory emitting synthetic split VIR_PHI");
      return NULL;
   }
   uint32_t phi_v = phi->dst.value;
   if (orig_v < rctx->val_cap && BITSET_TEST(rctx->is_half, orig_v))
      BITSET_SET(rctx->is_half, phi_v);
   unsigned hw = a9_val_hwidth(rctx, phi_v);
   a9_insert_phi_after_prefix(rctx->program, block, phi);

   for (unsigned p = 0; p < block->num_cfg_preds; ++p) {
      unsigned pi = block->cfg_preds[p]->cfg_index;
      *a9_src_ptr(phi, p) = a9_ssa(
         rctx->block_visited[pi] ? a9_lookup_block_out(rctx, pi, orig_v) : orig_v);
   }

   if (pick_free_if_used && hreg_test_range(rctx->used_hregs, phi_h, hw)) {
      unsigned pmoves = 0;
      phi_h = a9_choose_window(rctx, phi_v, hw, hw, rctx->reserved * 2u,
                               rctx->bound * 2u - hw, UINT_MAX, &pmoves);
      if (phi_h == UINT_MAX || pmoves > 0) {
         rctx->error = a9_register_pressure(
            rctx->program, "no free GPR for synthetic join phi");
         return NULL;
      }
   }

   a9_assign_hreg_val(rctx, phi_v, phi_h);
   rctx->orig_ssa[phi_v] = orig_v;
   struct a9_synth_phi *sp = util_dynarray_grow(
      &rctx->block_synth_phis[block->cfg_index], struct a9_synth_phi, 1);
   if (unlikely(!sp)) {
      rctx->error = agx_apple9_oom(
         rctx->program, "out of memory recording synthetic split phi");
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
      rctx->error = agx_apple9_oom(
         rctx->program, "out of memory computing loop-header dominance");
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
               rctx->error = agx_apple9_oom(
                  rctx->program, "out of memory recording loop exit split");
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
                  rctx->error = agx_apple9_oom(
                     rctx->program, "out of memory queuing outer loop header splice");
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
   memset(rctx->async_dead_hregs, 0, sizeof(rctx->async_dead_hregs));
   for (unsigned i = 0; i < ARRAY_SIZE(rctx->async_pending); ++i) {
      if (rctx->async_pending[i].active) {
         for (unsigned w = 0; w < 4u; ++w)
            rctx->async_dead_hregs[w] |= rctx->async_pending[i].dead[w];
      }
   }
}

static void
a9_retire_async_reg(struct a9_ra_ctx *rctx, unsigned h, bool match_dead,
                    bool *changed)
{
   if (h >= AGX_MAX_HALF_REGISTER_COUNT)
      return;
   unsigned r = a9_hreg_gpr(h);
   for (unsigned i = 0; i < ARRAY_SIZE(rctx->async_pending); ++i) {
      if (!rctx->async_pending[i].active)
         continue;
      const uint64_t *m = match_dead ? rctx->async_pending[i].dead
                                     : rctx->async_pending[i].live;
      if (hreg_test_gpr_any(m, r)) {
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
          ins->dst.comps >= 2 && ins->dst.comps <= 8 &&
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
      return a9_ctx_oom(rctx, "out of memory growing VIR_COLLECT index");
   *node = (struct a9_blk_use_node){ins, pos, UINT32_MAX};
   if (tail != UINT32_MAX) {
      a9_blk_nodes(cidx)[tail].next = id;
   } else {
      if (rctx->blk_use_head[orig_v] == UINT32_MAX &&
          rctx->blk_kill_head[orig_v] == UINT32_MAX) {
         uint32_t *tv = util_dynarray_grow(&cidx->touched, uint32_t, 1);
         if (unlikely(!tv))
            return a9_ctx_oom(rctx, "out of memory growing VIR_COLLECT touched list");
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
         return a9_ctx_oom(rctx, "out of memory allocating VIR_COLLECT index");
      memset(uh, 0xff, ov * sizeof(uint32_t));
      memset(ut, 0xff, ov * sizeof(uint32_t));
      memset(kh, 0xff, ov * sizeof(uint32_t));
      memset(kt, 0xff, ov * sizeof(uint32_t));
      rctx->blk_use_head = uh; rctx->blk_use_tail = ut;
      rctx->blk_kill_head = kh; rctx->blk_kill_tail = kt;
   }

   cidx->ctx = ralloc_context(rctx->memctx);
   if (!cidx->ctx)
      return a9_ctx_oom(rctx, "out of memory building block collect index");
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
            return a9_ctx_oom(rctx, "out of memory recording block VIR_SPLIT");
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
   uint64_t empty_forbid[4] = {0, 0, 0, 0};
   unsigned hlo = MIN2(rctx->reserved_low, (unsigned)AGX_MAX_GPR_COUNT) * 2u;
   unsigned hres = MIN2(rctx->reserved, (unsigned)AGX_MAX_GPR_COUNT) * 2u;
   for (unsigned h = hlo; h < hres; ++h) {
      if (hreg_test(rctx->used_hregs, h) &&
          rctx->reg_to_ssa[h] != AGX_APPLE9_VREG_INVALID) {
         if (!a9_evict_hreg(rctx, h, empty_forbid, before))
            return false;
         hreg_set(rctx->used_hregs, h);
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

   /* Pass 1: place all live-ins that keep an existing SSA/half-reg so
    * `used_hregs` reflects every fixed live-in register before choosing
    * registers for any synthetic join PHIs. */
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
                  rctx->error = agx_apple9_oom(
                     rctx->program, "out of memory queuing synthetic join phi");
                  return false;
               }
               *pp = (struct pending_synth_phi){v, first_v};
               continue;
            }
         }
         if (use_v != v && unlikely(!a9_set_cur_ssa(rctx, v, use_v)))
            return false;
      }

      unsigned h = rctx->phys[use_v];
      unsigned hw = a9_val_hwidth(rctx, use_v);
      assert(h + hw <= AGX_MAX_HALF_REGISTER_COUNT);
      hreg_set_range(rctx->used_hregs, h, hw);
      for (unsigned k = 0; k < hw; ++k)
         rctx->reg_to_ssa[h + k] = use_v;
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
      unsigned h = rctx->phys[use_v];
      unsigned hw = a9_val_hwidth(rctx, use_v);
      assert(h + hw <= AGX_MAX_HALF_REGISTER_COUNT);
      hreg_set_range(rctx->used_hregs, h, hw);
      for (unsigned k = 0; k < hw; ++k)
         rctx->reg_to_ssa[h + k] = use_v;
   }
   return true;
}

static bool
a9_block_assign_phis(struct a9_ra_ctx *rctx, struct agx_apple9_block *block)
{
   unsigned bi = block->cfg_index;
   struct util_dynarray dead_phis;
   util_dynarray_init(&dead_phis, rctx->memctx);

   /* Assign 32-bit PHIs before 16-bit PHIs so half-registers pack cleanly
    * without fragmenting even 32-bit GPR pairs. */
   for (unsigned pass = 0; pass < 2u; ++pass) {
      unsigned target_hw = pass == 0u ? 2u : 1u;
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
         unsigned hw = a9_val_hwidth(rctx, dv);
         if (hw != target_hw)
            continue;

         rctx->cur_instr = ins;
         unsigned moves = 0;
         unsigned chosen = a9_choose_window(rctx, dv, hw, hw,
                                            rctx->reserved * 2u,
                                            rctx->bound * 2u - hw,
                                            UINT_MAX, &moves);
         if (chosen == UINT_MAX || moves > 0) {
            rctx->needs_spill_headroom = true;
            rctx->error = a9_register_pressure(
               rctx->program, "no free GPR available for VIR_PHI destination");
            return false;
         }
         a9_occupy_hreg(rctx, dv, chosen);

         if (!u_sparse_bitset_test(&rctx->liveness->live_in[bi], dv)) {
            uint32_t *dp = util_dynarray_grow(&dead_phis, uint32_t, 1);
            if (unlikely(!dp)) {
               rctx->error = agx_apple9_oom(
                  rctx->program, "out of memory recording dead VIR_PHI");
               return false;
            }
            *dp = dv;
         }
      }
   }

   util_dynarray_foreach(&dead_phis, uint32_t, dvp)
      a9_release_hreg(rctx, rctx->phys[*dvp], *dvp);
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
         rctx->error = agx_apple9_oom(
            rctx->program, "out of memory expanding VIR_SPLIT sources");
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
         unsigned sh = rctx->phys[lane_ssa[c]];
         a9_release_hreg(rctx, sh, lane_ssa[c]);
         a9_assign_hreg_val(rctx, ins->dst.value + c, sh);
         if (!(ins->dst.dead_mask & (1u << c))) {
            hreg_set_range(rctx->used_hregs, sh, 2u);
            rctx->reg_to_ssa[sh] = ins->dst.value + c;
            rctx->reg_to_ssa[sh + 1u] = ins->dst.value + c;
         }
      }
      return true;
   }

   uint64_t saved_pin[4] = {
      rctx->pinned[0], rctx->pinned[1], rctx->pinned[2], rctx->pinned[3],
   };
   for (unsigned c = 0; c < comps; ++c) {
      if (!(ins->dst.dead_mask & (1u << c)) &&
          rctx->phys[lane_ssa[c]] + 1u < AGX_MAX_HALF_REGISTER_COUNT)
         hreg_set_range(rctx->pinned, rctx->phys[lane_ssa[c]], 2u);
   }

   bool ok = true;
   for (unsigned c = 0; c < comps; ++c) {
      if (ins->dst.dead_mask & (1u << c)) {
         a9_assign_hreg_val(rctx, ins->dst.value + c, rctx->phys[lane_ssa[c]]);
         continue;
      }
      unsigned moves = 0;
      unsigned chosen = a9_choose_window(
         rctx, ins->dst.value + c, 2u, 2u, rctx->reserved * 2u,
         rctx->bound * 2u - 2u, UINT_MAX, &moves);
      if (chosen == UINT_MAX) {
         rctx->needs_spill_headroom = true;
         rctx->error = a9_register_pressure(
            rctx->program, "no free GPR for live VIR_SPLIT lane");
         ok = false;
         break;
      }
      if (moves > 0 && !a9_vacate_window(rctx, chosen, 2u, ins)) {
         ok = false;
         break;
      }
      hreg_set_range(rctx->pinned, chosen, 2u);
      a9_occupy_hreg(rctx, ins->dst.value + c, chosen);
   }
   memcpy(rctx->pinned, saved_pin, sizeof(saved_pin));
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
   unsigned base_h = AGX_APPLE9_PHYS_INVALID;
   for (unsigned k = 0; k < w; ++k) {
      struct a9_src s = a9_src_at(ins, k);
      uint32_t sv = s.value, dv = ins->dst.value + k;
      if (!a9_src_is_ssa(s) || apple9_ra_value_is_mem(rctx->spill, sv) ||
          a9_val_hwidth(rctx, sv) != 2u ||
          rctx->phys[sv] >= AGX_MAX_HALF_REGISTER_COUNT ||
          (rctx->phys[sv] & 1u) != 0 ||
          rctx->reg_to_ssa[rctx->phys[sv]] != sv ||
          u_sparse_bitset_test(&rctx->liveness->live_out[bi], dv))
         return true;
      if (k == 0) base_h = rctx->phys[sv];
      else if (rctx->phys[sv] != base_h + 2u * k) return true;
   }
   unsigned base_r = a9_hreg_gpr(base_h);
   unsigned req_align =
      (rctx->collect_align && ins->dst.value < rctx->orig_vcount &&
       rctx->collect_align[ins->dst.value] > 1)
         ? rctx->collect_align[ins->dst.value]
         : 1u;
   unsigned req_bound =
      (rctx->collect_max_gpr && ins->dst.value < rctx->orig_vcount &&
       rctx->collect_max_gpr[ins->dst.value] > 0)
         ? MIN2(rctx->bound, (unsigned)rctx->collect_max_gpr[ins->dst.value] + 1u)
         : rctx->bound;
   if (base_r < rctx->reserved || base_r + w > req_bound ||
       (base_r % req_align) != 0)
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
         a9_release_hreg(rctx, rctx->phys[sv], sv);
      a9_assign_hreg_val(rctx, dv, base_h + 2u * k);
   }

   agx_apple9_vir_remove(rctx->program, ins);
   *bypassed_out = true;
   return true;
}

static void
a9_release_post_instr(struct a9_ra_ctx *rctx, struct agx_apple9_vir_instr *ins)
{
   /* Per-half ownership check inside a9_release_hreg preserves any half
    * overwritten by a reused destination while freeing non-overlapping halves
    * (e.g., when a 16-bit dest reuses one half of a killed 32-bit source). */
   unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
   for (unsigned s = 0; s < nr_srcs; ++s) {
      struct a9_src src = a9_src_at(ins, s);
      if (src.kill && a9_src_is_ssa(src) &&
          !apple9_ra_value_is_mem(rctx->spill, src.value))
         a9_release_hreg(rctx, rctx->phys[src.value], src.value);
   }

   if (!a9_dst_is_ssa(ins->dst) ||
       apple9_ra_value_is_mem(rctx->spill, ins->dst.value))
      return;

   bool dead_cleared = false;
   uint64_t live_mask[4] = {0, 0, 0, 0}, dead_mask[4] = {0, 0, 0, 0};
   bool any_dead = false;
   for (unsigned c = 0; c < ins->dst.comps && c < 8; ++c) {
      uint32_t dv = ins->dst.value + c;
      unsigned dh = rctx->phys[dv];
      unsigned dhw = a9_val_hwidth(rctx, dv);
      if (dh + dhw <= AGX_MAX_HALF_REGISTER_COUNT &&
          hreg_test_gpr_any(rctx->async_dead_hregs, a9_hreg_gpr(dh)))
         a9_retire_async_reg(rctx, dh, true, &dead_cleared);
      if (!(ins->dst.dead_mask & (1u << c))) {
         if (dh + dhw <= AGX_MAX_HALF_REGISTER_COUNT)
            hreg_set_range(live_mask, dh, dhw);
      } else if (dh + dhw <= AGX_MAX_HALF_REGISTER_COUNT &&
                 rctx->reg_to_ssa[dh] == dv) {
         a9_release_hreg(rctx, dh, dv);
         hreg_set_range(dead_mask, dh, dhw);
         any_dead = true;
      }
   }
   if (any_dead && agx_apple9_instr_is_async_producer(ins)) {
      unsigned slot = rctx->async_next++ % ARRAY_SIZE(rctx->async_pending);
      memcpy(rctx->async_pending[slot].live, live_mask, sizeof(live_mask));
      memcpy(rctx->async_pending[slot].dead, dead_mask, sizeof(dead_mask));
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
            rctx->error = agx_apple9_oom(
               rctx->program, "out of memory recording live-out split");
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
   memset(rctx->used_hregs, 0, sizeof(rctx->used_hregs));
   memset(rctx->pinned, 0, sizeof(rctx->pinned));
   memset(rctx->async_pending, 0, sizeof(rctx->async_pending));
   rctx->async_next = 0;
   memset(rctx->async_dead_hregs, 0, sizeof(rctx->async_dead_hregs));
   for (unsigned h = 0; h < AGX_MAX_HALF_REGISTER_COUNT; ++h)
      rctx->reg_to_ssa[h] = AGX_APPLE9_VREG_INVALID;
   hreg_set_range(rctx->used_hregs, 0, MIN2(rctx->reserved, (unsigned)AGX_MAX_GPR_COUNT) * 2u);

   util_dynarray_foreach(&rctx->active_splits, uint32_t, orig_vp)
      rctx->cur_ssa[*orig_vp] = *orig_vp;
   util_dynarray_clear(&rctx->active_splits);

   if (!a9_block_init_live_in(rctx, block) || !a9_block_assign_phis(rctx, block))
      return false;

   struct a9_blk_collect_index cidx;
   if (!a9_blk_collect_index_build(rctx, block, &cidx))
      return false;

   bool ok = true, vacated_reserved = (bi != 0 || rctx->reserved <= rctx->reserved_low);
   uint32_t pos = 0;
   agx_apple9_foreach_instr_in_block_safe(block, ins) {
      uint32_t cur_pos = pos++;
      if (ins->op == AGX_APPLE9_VIR_PHI)
         continue;
      rctx->cur_instr = ins;
      memset(rctx->pinned, 0, sizeof(rctx->pinned));

      if (ins->op == AGX_APPLE9_VIR_ENTRY_REG) {
         if (ins->immediate >= rctx->bound || ins->immediate < rctx->reserved_low) {
            rctx->error = "ENTRY_REG physical GPR out of range";
            ok = false;
            break;
         }
         unsigned eh = ins->immediate * 2u;
         a9_assign_hreg_val(rctx, ins->dst.value, eh);
         if (!(ins->dst.dead_mask & 1u)) {
            hreg_set_range(rctx->used_hregs, eh, 2u);
            rctx->reg_to_ssa[eh] = ins->dst.value;
            rctx->reg_to_ssa[eh + 1u] = ins->dst.value;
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
      if ((!agx_apple9_vir_is_pseudo(ins) &&
           ins->op != AGX_APPLE9_VIR_ABI_RETURN &&
           !a9_assign_constrained_sources(rctx, ins)) ||
          !a9_assign_dest(rctx, ins)) {
         ok = false;
         break;
      }
      a9_release_post_instr(rctx, ins);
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
   const unsigned valloc = MAX2(orig_vcount, 1u);
   uint32_t *collect_uses = rzalloc_array(rctx->memctx, uint32_t, valloc);
   rctx->collect_align = rzalloc_array(rctx->memctx, uint8_t, valloc);
   rctx->collect_max_gpr = rzalloc_array(rctx->memctx, uint8_t, valloc);
   if (!collect_uses || !rctx->collect_align || !rctx->collect_max_gpr)
      return false;

   for (unsigned bi = 0; bi < rctx->num_cfg_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(rctx->cfg_blocks[bi]);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op != AGX_APPLE9_VIR_COLLECT && ins->op != AGX_APPLE9_VIR_PHI) {
            for (unsigned s = 0; s < ins->nr_srcs; ) {
               struct apple9_ra_operand_group sg =
                  apple9_ra_source_group_arch(rctx->arch, ins, s);
               unsigned w = MAX2((unsigned)sg.width, 1u);
               if (s + w > ins->nr_srcs)
                  w = 1u;
               struct a9_src s0 = a9_src_at(ins, s);
               if (a9_src_is_ssa(s0) && s0.value < orig_vcount) {
                  if (sg.align > rctx->collect_align[s0.value])
                     rctx->collect_align[s0.value] = sg.align;
                  if (sg.max_gpr > 0 &&
                      (!rctx->collect_max_gpr[s0.value] ||
                       sg.max_gpr < rctx->collect_max_gpr[s0.value]))
                     rctx->collect_max_gpr[s0.value] = sg.max_gpr;
               }
               for (unsigned c = 0; c < w; ++c) {
                  struct a9_src src = a9_src_at(ins, s + c);
                  if (a9_src_is_ssa(src) && src.value < orig_vcount)
                     collect_uses[src.value]++;
               }
               s += w;
            }
         }
         if (ins->op == AGX_APPLE9_VIR_IMM && a9_dst_is_ssa(ins->dst) &&
             ins->dst.value < orig_vcount && ins->dst.comps == 1) {
            BITSET_SET(constants, ins->dst.value);
         } else if (ins->op == AGX_APPLE9_VIR_ENTRY_REG && a9_dst_is_ssa(ins->dst) &&
                    ins->dst.value < orig_vcount && ins->immediate < rctx->bound) {
            rctx->precolor_hint[ins->dst.value] = (uint8_t)(ins->immediate * 2u);
         } else if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
            for (unsigned s = 0; s < ins->nr_srcs; ++s) {
               struct a9_src src = a9_src_at(ins, s);
               if (a9_src_is_ssa(src) && src.value < orig_vcount && src.abi_reg > 0 &&
                   rctx->precolor_hint[src.value] == AGX_APPLE9_PHYS_INVALID)
                  rctx->precolor_hint[src.value] = (uint8_t)((src.abi_reg - 1u) * 2u);
            }
         } else if (ins->op == AGX_APPLE9_VIR_PACK_2X16 && ins->nr_srcs == 2 &&
                    rctx->pack_partner && rctx->pack_side &&
                    a9_src_is_ssa(ins->srcs[0]) && a9_src_is_ssa(ins->srcs[1])) {
            uint32_t lo = ins->srcs[0].value, hi = ins->srcs[1].value;
            if (lo < orig_vcount && hi < orig_vcount && lo != hi &&
                a9_val_hwidth(rctx, lo) == 1u && a9_val_hwidth(rctx, hi) == 1u &&
                rctx->pack_partner[lo] == AGX_APPLE9_VREG_INVALID &&
                rctx->pack_partner[hi] == AGX_APPLE9_VREG_INVALID) {
               rctx->pack_partner[lo] = hi;
               rctx->pack_side[lo] = 0u;
               rctx->pack_partner[hi] = lo;
               rctx->pack_side[hi] = 1u;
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
         if (ins->op != AGX_APPLE9_VIR_COLLECT || ins->nr_srcs < 2 || ins->nr_srcs > 8)
            continue;
         bool has_dup = false;
         for (unsigned a = 0; a < ins->nr_srcs && !has_dup; ++a)
            for (unsigned b = a + 1; b < ins->nr_srcs; ++b)
               has_dup |= (a9_src_at(ins, a).value == a9_src_at(ins, b).value);
         if (has_dup)
            continue;

         uint8_t req_align = 1, req_max = 0;
         if (a9_dst_is_ssa(ins->dst) && ins->dst.value < orig_vcount) {
            if (rctx->collect_align[ins->dst.value] > 1)
               req_align = rctx->collect_align[ins->dst.value];
            req_max = rctx->collect_max_gpr[ins->dst.value];
         }
         uint64_t w = (a9_dst_is_ssa(ins->dst) && ins->dst.value < orig_vcount &&
                       collect_uses[ins->dst.value] > 0) ? collect_uses[ins->dst.value] : 1u;
         for (unsigned s = 0; s < ins->nr_srcs; ++s) {
            uint32_t sv = a9_src_at(ins, s).value;
            if (sv >= orig_vcount)
               continue;
            struct a9_collect_ref *found = NULL;
            unsigned list_len = 0;
            for (struct a9_collect_ref *r = rctx->collect_refs[sv]; r; r = r->next, list_len++) {
               bool match = r->nr_srcs == ins->nr_srcs &&
                            r->dest_components == ins->dst.comps &&
                            r->align == req_align && r->max_gpr == req_max;
               for (unsigned k = 0; k < ins->nr_srcs && match; ++k)
                  match = (r->src[k] == a9_src_at(ins, k).value);
               if (match) { found = r; break; }
            }
            if (found) {
               found->weight += w;
            } else if (list_len < 8) {
               struct a9_collect_ref *nr = ralloc(rctx->memctx, struct a9_collect_ref);
               if (nr) {
                  *nr = (struct a9_collect_ref){
                     .nr_srcs = (uint8_t)ins->nr_srcs,
                     .dest_components = ins->dst.comps,
                     .align = req_align,
                     .max_gpr = req_max,
                     .weight = w,
                     .next = rctx->collect_refs[sv],
                  };
                  for (unsigned k = 0; k < ins->nr_srcs; ++k)
                     nr->src[k] = a9_src_at(ins, k).value;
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
      *error = agx_apple9_oom(rctx->program, "out of memory building phi web");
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

   /* Build loop-carried aligned tuple_hints across phi webs (e.g. 8-word
    * accumulating VIR_MMA16 phis stay in one 8-aligned window across backedges
    * with zero copies per iteration). */
   rctx->web_alloc = web_alloc;
   rctx->web_tuple_hints = rzalloc_array(rctx->memctx, struct a9_tuple_hint *, web_alloc);
   rctx->web_last_reg = ralloc_array(rctx->memctx, uint32_t, web_alloc);
   if (rctx->web_last_reg)
      memset(rctx->web_last_reg, 0xff, web_alloc * sizeof(uint32_t));
   if (rctx->web_tuple_hints && rctx->web_last_reg) {
      for (unsigned bi = 0; bi < num_blocks; ++bi) {
         uint64_t depth_w = 2ull << (3u * MIN2(depth[bi], 6u));
         for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(rctx->cfg_blocks[bi]);
              ins; ins = agx_apple9_instr_next(ins)) {
            if (ins->op != AGX_APPLE9_VIR_COLLECT || ins->nr_srcs < 2 || ins->nr_srcs > 8)
               continue;
            uint8_t req_align =
               (a9_dst_is_ssa(ins->dst) && ins->dst.value < orig_vcount &&
                rctx->collect_align[ins->dst.value] > 1)
                  ? rctx->collect_align[ins->dst.value]
                  : 1u;
            if (req_align <= 1u)
               continue;
            uint8_t req_max =
               (a9_dst_is_ssa(ins->dst) && ins->dst.value < orig_vcount)
                  ? rctx->collect_max_gpr[ins->dst.value]
                  : 0u;
            uint32_t webs[8];
            bool ok_webs = true;
            for (unsigned k = 0; k < ins->nr_srcs; ++k) {
               struct a9_src s = a9_src_at(ins, k);
               if (!a9_src_is_ssa(s) || s.value >= orig_vcount ||
                   apple9_ra_value_is_mem(rctx->spill, s.value) ||
                   BITSET_TEST(constants, s.value)) {
                  ok_webs = false;
                  break;
               }
               webs[k] = phi_web_find(rctx->phi_web, s.value);
               for (unsigned prev = 0; prev < k; ++prev) {
                  if (webs[prev] == webs[k]) {
                     ok_webs = false;
                     break;
                  }
               }
               if (!ok_webs)
                  break;
            }
            if (!ok_webs)
               continue;
            for (unsigned k = 0; k < ins->nr_srcs; ++k) {
               struct a9_tuple_hint *th = ralloc(rctx->memctx, struct a9_tuple_hint);
               if (!th)
                  continue;
               *th = (struct a9_tuple_hint){
                  .width = (uint8_t)ins->nr_srcs,
                  .align = req_align,
                  .max_gpr = req_max,
                  .weight = depth_w,
                  .next = rctx->web_tuple_hints[webs[k]],
               };
               memcpy(th->webs, webs, ins->nr_srcs * sizeof(uint32_t));
               rctx->web_tuple_hints[webs[k]] = th;
            }
         }
      }
   }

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
         if (rctx->compact_alu) {
            if (a9_instr_compact_alu_eligible(ins)) {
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
            /* On Apple10, bias <= 63-capped operands toward r0..r63 at def time. */
            if (rctx->arch == AGX_ARCH_APPLE10) {
               for (unsigned s = 0; s < ins->nr_srcs; ) {
                  struct apple9_ra_operand_group sg =
                     apple9_ra_source_group_arch(rctx->arch, ins, s);
                  unsigned w = MAX2((unsigned)sg.width, 1u);
                  if (s + w > ins->nr_srcs)
                     w = 1u;
                  if (sg.max_gpr > 0 && sg.max_gpr < 64u) {
                     for (unsigned c = 0; c < w; ++c) {
                        struct a9_src src = a9_src_at(ins, s + c);
                        if (a9_src_is_ssa(src) && src.value < orig_vcount &&
                            !apple9_ra_value_is_mem(rctx->spill, src.value))
                           BITSET_SET(rctx->compact_alu, src.value);
                     }
                  }
                  s += w;
               }
            }
         }
      }
   }
   return true;

oom:
   ralloc_free(graph_ctx);
   *error = agx_apple9_oom(rctx->program, "out of memory allocating phi preferences");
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
      return a9_res_fail(res, agx_apple9_oom(program, "out of memory building logical CFG"));
   if (!a9_strip_and_eliminate_copies(program))
      return a9_res_fail(res, agx_apple9_oom(
         program, "out of memory eliminating identity copies"));
   if (!a9_prepare_tuples_and_clobbers(program, NULL, true, &res->error))
      return false;
   if (!apple9_ra_dce(program))
      return a9_res_fail(res, agx_apple9_oom(program, "out of memory in pre-RA DCE"));
   if (opts->validate && !apple9_ra_validate_ssa(program, &res->validate_err)) {
      if (res->validate_err.oom)
         program->error = AGX_COMPILE_OOM;
      return a9_res_fail(res, res->validate_err.message);
   }
   if (!opts->skip_schedule) {
      unsigned arch_gprs = agx_arch_gpr_count(program->arch);
      struct apple9_ra_sched_options sched_opts = {
         .latency = opts->latency_schedule,
         .max_gprs = opts->max_gprs ? MIN2(opts->max_gprs, arch_gprs) : arch_gprs,
         .liveness_out = liveness_out,
      };
      if (!apple9_ra_pressure_schedule_opts(program, &sched_opts))
         return a9_res_fail(res, agx_apple9_oom(
            program, "out of memory in pressure/latency scheduler"));
   } else if (liveness_out && !apple9_ra_liveness(program, liveness_out)) {
      return a9_res_fail(res, agx_apple9_oom(program, "out of memory in liveness analysis"));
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
            return a9_res_fail(res, agx_apple9_oom(
               program, "out of memory refreshing liveness after publication allocation"));
      }
   }
   return true;
}

/* Clear `src.kill` on any 16-bit half-register source when its sibling half
 * (`h ^ 1`) remains live after the instruction, because Apple9 hardware
 * `.discard=1` invalidates the full 32-bit GPR pair. */
static void
a9_clear_sibling_live_kills(struct agx_apple9_vir_program *program,
                            struct agx_apple9_block *const *cfg_blocks,
                            unsigned num_blocks, const uint8_t *phys_hreg,
                            const BITSET_WORD *is_half,
                            const struct apple9_ra_spill_state *spill,
                            void *memctx)
{
   unsigned vcount = program->value_count;
   if (!vcount || !is_half || __bitset_is_empty(is_half, BITSET_WORDS(vcount)))
      return;
   unsigned live_words = BITSET_WORDS(vcount);
   BITSET_WORD *live = BITSET_RZALLOC(memctx, vcount);
   BITSET_WORD *pub_ssa = BITSET_RZALLOC(memctx, vcount);
   if (!live || !pub_ssa)
      return;
   agx_apple9_collect_pub_ssa(program, pub_ssa);

   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *b = cfg_blocks[bi];
      if (!b || !b->live_out)
         continue;
      memset(live, 0, live_words * sizeof(*live));
      uint16_t hcnt[AGX_MAX_HALF_REGISTER_COUNT] = {0};
      unsigned v;
      BITSET_FOREACH_SET(v, b->live_out, vcount) {
         BITSET_SET(live, v);
         if (!BITSET_TEST(pub_ssa, v) && !apple9_ra_value_is_mem(spill, v) &&
             phys_hreg[v] < AGX_MAX_HALF_REGISTER_COUNT) {
            unsigned hw = BITSET_TEST(is_half, v) ? 1u : 2u;
            for (unsigned k = 0; k < hw; ++k)
               hcnt[phys_hreg[v] + k]++;
         }
      }

      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_last_instr(b);
           ins; ins = agx_apple9_instr_prev(ins)) {
         if (ins->op == AGX_APPLE9_VIR_PHI || a9_instr_is_phys_op(ins))
            continue;

         unsigned nr_inline = MIN2((unsigned)ins->nr_srcs, AGX_APPLE9_MAX_VIR_SRCS);
         for (unsigned s = 0; s < nr_inline; ++s) {
            struct a9_src *sp = a9_src_ptr(ins, s);
            if (!sp->kill || !a9_src_is_ssa(*sp) || sp->value >= vcount ||
                BITSET_TEST(pub_ssa, sp->value) ||
                apple9_ra_value_is_mem(spill, sp->value))
               continue;
            if (BITSET_TEST(is_half, sp->value) &&
                phys_hreg[sp->value] < AGX_MAX_HALF_REGISTER_COUNT &&
                hcnt[phys_hreg[sp->value] ^ 1u] > 0)
               sp->kill = 0;
         }

         if (a9_dst_is_ssa(ins->dst)) {
            unsigned comps = MAX2((unsigned)ins->dst.comps, 1u);
            for (unsigned c = 0; c < comps; ++c) {
               uint32_t dv = ins->dst.value + c;
               if (ins->op == AGX_APPLE9_VIR_SPLIT && c < 8 &&
                   (ins->dst.dead_mask & (1u << c)))
                  continue;
               if (dv < vcount && BITSET_TEST(live, dv)) {
                  BITSET_CLEAR(live, dv);
                  if (!BITSET_TEST(pub_ssa, dv) &&
                      !apple9_ra_value_is_mem(spill, dv) &&
                      phys_hreg[dv] < AGX_MAX_HALF_REGISTER_COUNT) {
                     unsigned hw = BITSET_TEST(is_half, dv) ? 1u : 2u;
                     for (unsigned k = 0; k < hw; ++k)
                        hcnt[phys_hreg[dv] + k]--;
                  }
               }
            }
         }

         if (ins->op == AGX_APPLE9_VIR_SPLIT) {
            unsigned comps = MAX2((unsigned)ins->dst.comps, 1u);
            uint32_t s0 = ins->nr_srcs > 0 ? a9_src_at(ins, 0).value : AGX_APPLE9_VREG_INVALID;
            for (unsigned c = 0; c < comps; ++c) {
               if (c < 8 && (ins->dst.dead_mask & (1u << c)))
                  continue;
               uint32_t sv = (ins->nr_srcs == comps) ? a9_src_at(ins, c).value
                                                     : (s0 + c);
               if (sv < vcount && !BITSET_TEST(live, sv)) {
                  BITSET_SET(live, sv);
                  if (!BITSET_TEST(pub_ssa, sv) &&
                      !apple9_ra_value_is_mem(spill, sv) &&
                      phys_hreg[sv] < AGX_MAX_HALF_REGISTER_COUNT) {
                     unsigned hw = BITSET_TEST(is_half, sv) ? 1u : 2u;
                     for (unsigned k = 0; k < hw; ++k)
                        hcnt[phys_hreg[sv] + k]++;
                  }
               }
            }
         } else {
            unsigned ns = agx_apple9_vir_nr_srcs(ins);
            for (unsigned s = 0; s < ns; ++s) {
               uint32_t sv = agx_apple9_vir_src(ins, s);
               if (sv < vcount && !BITSET_TEST(live, sv)) {
                  BITSET_SET(live, sv);
                  if (!BITSET_TEST(pub_ssa, sv) &&
                      !apple9_ra_value_is_mem(spill, sv) &&
                      phys_hreg[sv] < AGX_MAX_HALF_REGISTER_COUNT) {
                     unsigned hw = BITSET_TEST(is_half, sv) ? 1u : 2u;
                     for (unsigned k = 0; k < hw; ++k)
                        hcnt[phys_hreg[sv] + k]++;
                  }
               }
            }
         }
      }
   }
}

static bool
a9_program_has_align8(struct agx_apple9_vir_program *program)
{
   agx_apple9_foreach_instr_global(program, blk, ins) {
      if (ins->op == AGX_APPLE9_VIR_MMA16)
         return true;
   }
   return false;
}

static bool
a9_run_spiller(struct agx_apple9_vir_program *program,
               const struct apple9_ra_assign_options *opts, unsigned *max_gprs_io,
               unsigned *reserved_io, struct apple9_ra_spill_state *spill_state,
               struct apple9_ra_liveness_info *liveness,
               const struct apple9_ra_liveness_info **cur_liveness_io,
               void *memctx, uint32_t **mem_slot_u32_out,
               unsigned *frame_words_out, bool *has_half_mem_out,
               struct apple9_ra_assign_result *res)
{
   *has_half_mem_out = false;
   unsigned max_gprs = *max_gprs_io, reserved = *reserved_io, min_single = 0;
   unsigned effective_demand = apple9_ra_calc_gpr_demand(
      program, *cur_liveness_io, spill_state, reserved, &min_single);

   const bool has_align8 = a9_program_has_align8(program);
   unsigned base_target = max_gprs;
   if (has_align8 && !opts->no_spill && (base_target & ~7u) >= 16u)
      base_target &= ~7u;
   unsigned spill_target = base_target;
   unsigned spill_res =
      opts->reserved_low_gprs +
      MAX2(opts->reserved_gprs, APPLE9_RA_SPILL_RESERVED_GPRS);
   if (opts->no_spill) {
      if (opts->force_spill)
         return a9_res_fail(res, a9_register_pressure(
            program, "spilling disabled (no_spill)"));
      spill_res = reserved;
   }
   if (opts->force_spill) {
      unsigned floor_gprs = ALIGN_POT(MAX2(min_single + spill_res, 12u), 4u);
      spill_target = MIN2(spill_target, MIN2(floor_gprs + opts->spill_headroom, max_gprs));
      max_gprs = MIN2(max_gprs, floor_gprs + opts->spill_headroom);
   } else {
      unsigned floor = MAX2(min_single + spill_res, 12u);
      if (opts->spill_headroom > 0) {
         if (base_target > floor + opts->spill_headroom)
            spill_target = base_target - opts->spill_headroom;
         else if (base_target > floor)
            spill_target = floor;
      } else if (spill_target < floor) {
         spill_target = MIN2(max_gprs, floor);
      }
   }
   *max_gprs_io = max_gprs;

   if (effective_demand <= spill_target && !opts->force_spill)
      return true;

   struct apple9_ra_spill_options sopts = apple9_ra_spill_default_options();
   sopts.max_gprs = spill_target;
   sopts.reserved_gprs = reserved;
   sopts.spill_reserved_gprs = spill_res;
   sopts.remat_only = opts->no_spill;
   sopts.spill_partial_phi_sources = true;
   sopts.hoist_loop_invariant = true;
   sopts.track_spill_homes = true;

   if (!apple9_ra_spill(program, spill_state, &sopts)) {
      if (!spill_state->oom && !opts->no_spill && spill_target < max_gprs)
         res->needs_spill_headroom = true;
      if (spill_state->oom)
         return a9_res_fail(res, agx_apple9_oom(
            program, "out of memory in Braun-Hack spiller"));
      return a9_res_fail(res, a9_register_pressure(
         program, opts->no_spill ? "spilling disabled (no_spill)" : "Braun-Hack spiller failed"));
   }
   if (opts->no_spill && spill_state->has_spills)
      return a9_res_fail(res, a9_register_pressure(program, "spilling disabled (no_spill)"));
   res->has_spills = spill_state->has_spills;
   if (spill_state->has_spills)
      reserved = spill_res;

   if (!a9_prepare_tuples_and_clobbers(program, spill_state, false, &res->error))
      return false;

   apple9_ra_liveness_finish(liveness);
   if (!apple9_ra_liveness(program, liveness))
      return a9_res_fail(res, agx_apple9_oom(
         program, "out of memory in post-spill liveness"));
   *cur_liveness_io = liveness;
   if (apple9_ra_calc_gpr_demand(program, liveness, spill_state, reserved, NULL) > max_gprs) {
      res->needs_spill_headroom = !opts->no_spill;
      return a9_res_fail(res, a9_register_pressure(
         program, opts->no_spill ? "spilling disabled (no_spill)"
                                 : "post-spill tuple canonicalization exceeded GPR budget"));
   }

   if (spill_state->has_spills) {
      uint32_t *slots = ralloc_array(memctx, uint32_t, MAX2(program->value_count, 1u));
      if (!slots)
         return a9_res_fail(res, agx_apple9_oom(
            program, "out of memory allocating spill slot map"));
      bool color_oom = false;
      unsigned fw = 0;
      if (!apple9_ra_spill_coalesce_color_ex(program, spill_state, slots, &fw, &color_oom))
         return a9_res_fail(res, color_oom ? agx_apple9_oom(
            program, "out of memory coloring spill slots")
                                           : "spill slot coloring exceeded 32 KiB scratch frame");
      if (apple9_ra_spill_scratch_bytes(program, fw) > AGX_APPLE9_MAX_SCRATCH_BYTES)
         return a9_res_fail(res, "Apple9 scratch frame exceeds 32 KiB limit");
      bool any_half_mem = false;
      if (program->arch == AGX_ARCH_APPLE9 && program->value_count > 0) {
         BITSET_WORD *tmp_half = BITSET_RZALLOC(memctx, program->value_count);
         if (!tmp_half)
            return a9_res_fail(res, agx_apple9_oom(
               program, "out of memory classifying spilled half-register values"));
         apple9_ra_compute_half_values(program, tmp_half);
         for (unsigned v = 0; v < program->value_count; ++v) {
            if (apple9_ra_value_is_mem(spill_state, v) &&
                BITSET_TEST(tmp_half, v)) {
               any_half_mem = true;
               break;
            }
         }
         ralloc_free(tmp_half);
      }
      *has_half_mem_out = any_half_mem;
      if (fw < agx_arch_fill_word_count(program->arch)) {
         unsigned min_res = any_half_mem ? 3u : 2u;
         reserved = MIN2(reserved, opts->reserved_low_gprs +
                                      MAX2(opts->reserved_gprs, min_res));
      }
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
   enum agx_arch arch = (opts_in && opts_in->arch) ? opts_in->arch : program->arch;
   program->arch = arch;
   program->reserved_low_gprs =
      (uint8_t)MIN2(opts.reserved_low_gprs, (unsigned)AGX_MAX_GPR_COUNT);
   unsigned arch_gprs = agx_arch_gpr_count(arch);
   unsigned max_gprs = opts.max_gprs ? MIN2(opts.max_gprs, arch_gprs) : arch_gprs;
   unsigned reserved = opts.reserved_low_gprs + opts.reserved_gprs;
   if (reserved >= max_gprs) {
      res->error = a9_register_pressure(program, "reserved GPRs exceed available GPR budget");
      return false;
   }

   struct apple9_ra_spill_state spill_state;
   apple9_ra_spill_state_init(&spill_state);
   struct apple9_ra_liveness_info liveness;
   apple9_ra_liveness_init(&liveness);
   const struct apple9_ra_liveness_info *cur_liveness = pre_liveness;

   void *memctx = ralloc_context(NULL);
   if (!memctx) {
      res->error = agx_apple9_oom(program, "out of memory allocating RA context");
      return false;
   }

   struct a9_ra_ctx rctx = {0};
   uint32_t *mem_slot_u32 = NULL;
   unsigned frame_words = 0;
   bool has_half_mem = false;
   bool success = false;

   if (!cur_liveness) {
      if (!apple9_ra_liveness(program, &liveness)) {
         res->error = agx_apple9_oom(program, "out of memory in liveness analysis");
         goto cleanup;
      }
      cur_liveness = &liveness;
   }
   if (!apple9_ra_spill_state_ensure(&spill_state, program->value_count)) {
      res->error = agx_apple9_oom(program, "out of memory initializing RA spill state");
      goto cleanup;
   }
   if (!a9_run_spiller(program, &opts, &max_gprs, &reserved, &spill_state,
                       &liveness, &cur_liveness, memctx, &mem_slot_u32,
                       &frame_words, &has_half_mem, res))
      goto cleanup;

   const unsigned num_blocks = program->num_cfg_blocks;
   const unsigned orig_vcount = program->value_count;
   const unsigned valloc = MAX2(orig_vcount, 1u);

   rctx = (struct a9_ra_ctx){
      .memctx = memctx, .program = program, .spill = &spill_state,
      .liveness = cur_liveness, .arch = arch, .num_cfg_blocks = num_blocks,
      .orig_vcount = orig_vcount, .bound = max_gprs, .reserved = reserved,
      .reserved_low = opts.reserved_low_gprs,
      .affinity_ssa = UINT32_MAX, .affinity_reg = UINT_MAX,
      .cfg_blocks = rzalloc_array(memctx, struct agx_apple9_block *, num_blocks),
      .cur_ssa = ralloc_array(memctx, uint32_t, valloc),
      .block_splits_out = rzalloc_array(memctx, struct util_dynarray, num_blocks),
      .block_synth_phis = rzalloc_array(memctx, struct util_dynarray, num_blocks),
      .block_visited = rzalloc_array(memctx, bool, num_blocks),
      .collect_refs = rzalloc_array(memctx, struct a9_collect_ref *, valloc),
      .precolor_hint = ralloc_array(memctx, uint8_t, valloc),
      .pack_partner = ralloc_array(memctx, uint32_t, valloc),
      .pack_side = rzalloc_array(memctx, uint8_t, valloc),
   };
   memset(rctx.reg_pref_index, 0xff, sizeof(rctx.reg_pref_index));
   util_dynarray_init(&rctx.active_splits, memctx);
   BITSET_WORD *constants = BITSET_RZALLOC(memctx, valloc);
   unsigned *rpo = ralloc_array(memctx, unsigned, num_blocks);
   if (!rctx.cfg_blocks || !rctx.cur_ssa || !rctx.block_splits_out ||
       !rctx.block_synth_phis || !rctx.block_visited || !rctx.collect_refs ||
       !rctx.precolor_hint || !rctx.pack_partner || !rctx.pack_side ||
       !constants || !rpo ||
       !a9_ra_ensure_val_cap(&rctx, valloc)) {
      res->error = rctx.error ? rctx.error : agx_apple9_oom(
         program, "out of memory in RA setup");
      goto cleanup;
   }

   for (unsigned v = 0; v < valloc; ++v) {
      rctx.cur_ssa[v] = v;
      rctx.precolor_hint[v] = AGX_APPLE9_PHYS_INVALID;
      rctx.pack_partner[v] = AGX_APPLE9_VREG_INVALID;
   }
   for (unsigned b = 0; b < num_blocks; ++b) {
      util_dynarray_init(&rctx.block_splits_out[b], memctx);
      util_dynarray_init(&rctx.block_synth_phis[b], memctx);
   }
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (b->cfg_active && b->cfg_index < num_blocks)
         rctx.cfg_blocks[b->cfg_index] = b;
   }
   apple9_ra_compute_half_values(program, rctx.is_half);

   unsigned nr_web_members = 0;
   if (!a9_build_collect_hints(&rctx, constants, &nr_web_members)) {
      res->error = agx_apple9_oom(program, "out of memory allocating collect use counts");
      goto cleanup;
   }
   if (!a9_build_phi_webs_and_hints(&rctx, constants, nr_web_members, &res->error))
      goto cleanup;
   if (!a9_compute_rpo(rctx.cfg_blocks, num_blocks, rpo)) {
      res->error = agx_apple9_oom(program, "out of memory computing RPO");
      goto cleanup;
   }

   for (unsigned i = 0; i < num_blocks; ++i) {
      if (!a9_assign_block(&rctx, rctx.cfg_blocks[rpo[i]])) {
         res->needs_spill_headroom |= rctx.needs_spill_headroom;
         res->error = rctx.error ? rctx.error : a9_register_pressure(
            program, "register assignment failed");
         goto cleanup;
      }
   }

   if (rctx.any_split) {
      apple9_ra_liveness_finish(&liveness);
      if (!apple9_ra_liveness(program, &liveness)) {
         res->error = agx_apple9_oom(
            program, "out of memory in post-assignment liveness refresh");
         goto cleanup;
      }
      cur_liveness = &liveness;
   }

   memset(program->reserved_gprs, 0, sizeof(program->reserved_gprs));
   for (unsigned r = 0; r < reserved && r < AGX_MAX_GPR_COUNT; ++r)
      program->reserved_gprs[r] = true;

   unsigned live_words = BITSET_WORDS(MAX2(program->value_count, 1u));
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *blk = rctx.cfg_blocks[bi];
      BITSET_WORD *new_out = calloc(live_words, sizeof(BITSET_WORD));
      if (!new_out) {
         res->error = agx_apple9_oom(program, "out of memory populating block liveness");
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
         res->error = agx_apple9_oom(program, "out of memory allocating u16 spill slot map");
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

   a9_clear_sibling_live_kills(program, rctx.cfg_blocks, num_blocks, rctx.phys,
                               rctx.is_half, &spill_state, memctx);

   struct apple9_ra_assignment assign = {
      .gpr = NULL,
      .half_reg = rctx.phys,
      .is_half = rctx.is_half,
      .is_mem = spill_state.has_spills ? spill_state.is_mem : NULL,
      .is_imm = spill_state.has_spills ? spill_state.is_imm : NULL,
      .imm_val = spill_state.has_spills ? spill_state.imm_val : NULL,
      .mem_slot = mem_slot_u16,
      .max_mem_slots = spill_state.has_spills ? frame_words : 0u,
      .max_gprs = rctx.bound,
      .reserved_low_gprs = opts.reserved_low_gprs,
   };

   if (!apple9_ra_lower_phi_edges(program, rctx.cfg_blocks, num_blocks,
                                  cur_liveness, &spill_state, rctx.phys,
                                  rctx.is_half, &assign, reserved, rctx.bound,
                                  has_half_mem)) {
      res->error = "parallel-copy phi-edge lowering failed";
      goto cleanup;
   }
   assign.phis_lowered = true;

   if (opts.validate &&
       !apple9_ra_validate_post_ra(program, &assign, &res->validate_err)) {
      if (res->validate_err.oom)
         program->error = AGX_COMPILE_OOM;
      res->error = res->validate_err.message;
      goto cleanup;
   }

   if (!apple9_ra_lower_to_physical_vir(program, rctx.phys, rctx.is_half,
                                        &spill_state, mem_slot_u16, frame_words,
                                        reserved, rctx.reg_count, rctx.bound,
                                        has_half_mem, res, &res->error))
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
   enum agx_arch arch = (opts_in && opts_in->arch) ? opts_in->arch : program->arch;
   program->arch = arch;
   program->reserved_low_gprs =
      (uint8_t)MIN2(opts.reserved_low_gprs, (unsigned)AGX_MAX_GPR_COUNT);
   unsigned arch_gprs = agx_arch_gpr_count(arch);
   unsigned max_gprs = opts.max_gprs ? MIN2(opts.max_gprs, arch_gprs) : arch_gprs;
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
      bool ok = apple9_ra_lower_to_physical_vir(
         program, NULL, NULL, &empty_spill, NULL, 0,
         opts.reserved_low_gprs + opts.reserved_gprs, 0, max_gprs, false,
         res, &res->error);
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
   const bool first_latency = long_deps > 0;

   struct apple9_ra_assign_options prep_opts = apple9_ra_assign_default_options();
   prep_opts.arch = program->arch;
   prep_opts.max_gprs = program->max_gprs;
   prep_opts.reserved_low_gprs = program->reserved_low_gprs;
   prep_opts.no_spill = program->no_spill;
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
   unsigned arch_gprs = program->max_gprs
      ? MIN2((unsigned)program->max_gprs, agx_arch_gpr_count(program->arch))
      : agx_arch_gpr_count(program->arch);
   const bool has_align8 = a9_program_has_align8(program);
   const unsigned align8_slack =
      has_align8 ? (arch_gprs - (arch_gprs & ~7u)) + 8u : 0u;
   bool has_backup =
      !program->no_spill &&
      (force_spill ||
       effective_demand + program->reserved_low_gprs + 8u + align8_slack >
          arch_gprs);
   if (has_backup && !agx_apple9_vir_clone(&backup, program)) {
      program->error = AGX_COMPILE_OOM;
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
            err = agx_apple9_oom(program, "out of memory cloning Apple9 VIR for native RA");
            break;
         }
      }

      struct apple9_ra_assign_options opts = apple9_ra_assign_default_options();
      opts.arch = program->arch;
      opts.max_gprs = program->max_gprs;
      opts.reserved_low_gprs = program->reserved_low_gprs;
      opts.no_spill = program->no_spill;
      opts.latency_schedule = first_latency;
      opts.spill_headroom = headroom;
      opts.force_spill = force_spill && !program->no_spill;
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
   if (!ok && program->error == AGX_COMPILE_OK && res.needs_spill_headroom)
      program->error = AGX_COMPILE_REGISTER_PRESSURE;
   if (!ok && reason)
      *reason = err ? err : "native Apple9 register allocation failed";
   return ok;
}
