/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 *
 * Native Apple9 SSA Register Allocator (Phase 2):
 * Operates directly on struct agx_apple9_vir_program in 32-bit GPR units
 * (0..95, 2 uint64_t bitset words) + RA_MEM spill words (0..8191 = 32 KiB).
 *
 * Pipeline:
 *   1. Logical CFG + canonical variable-arity VIR_PHI
 *   2. Multi-word tuple canonicalization (16-entry intra-block reuse cache +
 *      retain_mask) + AGX_APPLE9_OPERAND_CLOBBER copy insertion
 *   3. Pre-RA DCE + optional SSA validation + pressure/latency DAG scheduling
 *   4. Demand check -> Braun-Hack spilling + SSA repair + DSATUR spill coloring
 *   5. Sparse-bitset CFG liveness (live_in / live_out / kill_mask)
 *   6. Dominance-order 32-bit GPR SSA assignment (phi_web, scarcity_floor,
 *      on-demand encoding constraints, reuse_killed, aligned tuples, acyclic
 *      SSA live-range splitting & constrained relocation)
 *   7. Parallel-copy phi-edge lowering + optional post-RA register-file check
 *   8. Physical VIR lowering (IOR copies, 3-IXOR swaps, SPILL_LOAD/SPILL_STORE
 *      & high-offset PRIVATE_LOAD/PRIVATE_STORE via COPY_REG=1 /
 *      SPILL_INDEX_REG=2, skipping COPY_REG on killed SAVE, ABI_RETURN exports,
 *      empty-else cleanup, and physical scoreboard finalization)
 */

#include "apple9_ra_assign.h"
#include "agx_apple9_ir_priv.h"
#include "apple9_ra_pcopy.h"
#include "apple9_ra_sched.h"
#include "apple9_ra_spill.h"
#include "agx_apple9_profile.h"
#include "agx_compile.h"
#include "agx_debug.h"
#include "gravity/debug.h"

#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/hash_table.h"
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

/* Canonical physical VIR constants. */
#define A9_COPY_REG        APPLE9_RA_DEFAULT_COPY_REG
#define A9_SPILL_INDEX_REG APPLE9_RA_DEFAULT_SPILL_INDEX_REG
#define A9_SPILL_TAG       6u

/* Window widths 1..4 supported by precomputed scarcity_floor[w][r]. */
#define A9_SCARCITY_MAX_WIDTH 4u

/* =========================================================================
 * 96-bit GPR bitset helpers (2 uint64_t words, zero heap allocations)
 * ========================================================================= */

static inline bool
gpr_test(const uint64_t m[2], unsigned r)
{
   assert(r < AGX_APPLE9_GPR_COUNT);
   return ((m[r >> 6] >> (r & 63u)) & 1ull) != 0;
}

static inline void
gpr_set(uint64_t m[2], unsigned r)
{
   assert(r < AGX_APPLE9_GPR_COUNT);
   m[r >> 6] |= 1ull << (r & 63u);
}

static inline void
gpr_clear(uint64_t m[2], unsigned r)
{
   assert(r < AGX_APPLE9_GPR_COUNT);
   m[r >> 6] &= ~(1ull << (r & 63u));
}

static inline void
gpr_set_range(uint64_t m[2], unsigned r, unsigned count)
{
   for (unsigned i = 0; i < count; ++i)
      gpr_set(m, r + i);
}

static inline bool
gpr_test_range(const uint64_t m[2], unsigned r, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      if (gpr_test(m, r + i))
         return true;
   }
   return false;
}

/* =========================================================================
 * Apple9 VIR classification & on-demand encoding constraints (32-bit GPRs)
 * ========================================================================= */

struct a9_gpr_constraint {
   uint8_t max;
   bool clobber;
   bool reuse_killed;
};

static inline bool
a9_is_block_entry_prefix(const struct agx_apple9_vir_instr *ins)
{
   return ins->op == AGX_APPLE9_VIR_ENTRY_REG ||
          (ins->op == AGX_APPLE9_VIR_EXEC_MASK_ELSE && !ins->local_control);
}

static struct a9_gpr_constraint
a9_dest_constraint(const struct agx_apple9_vir_program *program,
                   const struct agx_apple9_vir_instr *ins)
{
   (void)program;
   struct apple9_ra_operand_group g = apple9_ra_dest_group(ins);
   return (struct a9_gpr_constraint){
      .max = g.max_gpr,
      .clobber = false,
      .reuse_killed = g.reuse_killed,
   };
}

static struct a9_gpr_constraint
a9_src_constraint(const struct agx_apple9_vir_program *program,
                  const struct agx_apple9_vir_instr *ins, unsigned source)
{
   (void)program;
   struct apple9_ra_operand_group g = apple9_ra_source_group(ins, source);
   return (struct a9_gpr_constraint){
      .max = g.max_gpr,
      .clobber = g.clobber,
      .reuse_killed = false,
   };
}

static bool
a9_constraint_window(struct a9_gpr_constraint c, unsigned width,
                     unsigned reserved, unsigned bound,
                     unsigned *first, unsigned *last)
{
   if (width == 0 || width > bound)
      return false;

   unsigned f = reserved;
   unsigned l = MIN2((unsigned)c.max, bound - width);
   *first = f;
   *last = l;
   return f <= l;
}

static bool
a9_validate_constraint_windows(const struct agx_apple9_vir_program *program,
                               const struct apple9_ra_spill_state *spill,
                               unsigned reserved, unsigned bound,
                               const char **error)
{
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (!b->cfg_active)
         continue;
      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (agx_apple9_vir_is_pseudo(ins) ||
             ins->op == AGX_APPLE9_VIR_ENTRY_REG)
            continue;

         if (a9_dst_is_ssa(ins->dst) &&
             !apple9_ra_value_is_mem(spill, ins->dst.value)) {
            struct a9_gpr_constraint dc = a9_dest_constraint(program, ins);
            unsigned first, last;
            if (!a9_constraint_window(dc, ins->dst.comps, reserved,
                                      bound, &first, &last)) {
               *error = "Destination operand has no aligned allocatable GPR window";
               return false;
            }
         }

         for (unsigned s = 0; s < ins->nr_srcs; ) {
            unsigned w = apple9_ra_source_width(ins, s);
            if (s + w > ins->nr_srcs) {
               *error = "Source tuple width exceeds instruction nr_srcs";
               return false;
            }
            struct a9_src src = a9_src_at(ins, s);
            if (a9_src_is_ssa(src) &&
                !apple9_ra_value_is_mem(spill, src.value)) {
               struct a9_gpr_constraint sc =
                  a9_src_constraint(program, ins, s);
               unsigned first, last;
               if (!a9_constraint_window(sc, w, reserved, bound, &first,
                                         &last)) {
                  *error = "Source operand has no aligned allocatable GPR window";
                  return false;
               }
            }
            s += w;
         }
      }
   }
   return true;
}

/* =========================================================================
 * Pre-RA preparation: tuple canonicalization + 16-entry cache + clobbers
 * ========================================================================= */

static bool
a9_strip_atomic_results(struct agx_apple9_vir_program *program)
{
   struct util_dynarray to_remove;
   util_dynarray_init(&to_remove, NULL);

   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
         struct agx_apple9_vir_instr **slot =
            util_dynarray_grow(&to_remove, struct agx_apple9_vir_instr *, 1);
         if (unlikely(!slot)) {
            util_dynarray_fini(&to_remove);
            return false;
         }
         *slot = ins;
      }
   }

   unsigned count = util_dynarray_num_elements(
      &to_remove, struct agx_apple9_vir_instr *);
   if (count > 0)
      agx_apple9_vir_remove_many(program, util_dynarray_begin(&to_remove), count);
   util_dynarray_fini(&to_remove);
   return true;
}

static bool
a9_is_identity_ior(const struct agx_apple9_vir_program *program,
                   const BITSET_WORD *pub_ssa,
                   const struct agx_apple9_vir_instr *ins)
{
   if (ins->op != AGX_APPLE9_VIR_IOR ||
       a9_dst_is_pub(ins->dst) ||
       ins->nr_srcs != 2 ||
       !a9_src_is_ssa(ins->srcs[0]) || !a9_src_is_ssa(ins->srcs[1]) ||
       ins->srcs[0].value != ins->srcs[1].value ||
       !a9_dst_is_ssa(ins->dst) || ins->dst.comps != 1 ||
       ins->publication_handoff || a9_instr_has_src_mods(ins))
      return false;
   uint32_t d = ins->dst.value;
   uint32_t s = ins->srcs[0].value;
   if (d >= program->value_count || s >= program->value_count || d == s)
      return false;
   if (pub_ssa && (BITSET_TEST(pub_ssa, d) || BITSET_TEST(pub_ssa, s)))
      return false;
   return true;
}

/* Fold pre-RA non-publication-handoff identity copies (`IOR d, s, s`) away
 * before register allocation, matching agx_apple9_ra.c's value aliasing. */
static bool
a9_eliminate_identity_copies(struct agx_apple9_vir_program *program)
{
   unsigned vcount = program->value_count;
   if (!vcount || !program->instruction_count)
      return true;

   BITSET_WORD *pub_ssa = calloc(BITSET_WORDS(vcount), sizeof(BITSET_WORD));
   if (!pub_ssa)
      return false;
   agx_apple9_collect_pub_ssa(program, pub_ssa);

   uint32_t *canon = NULL;
   struct util_dynarray to_remove;
   util_dynarray_init(&to_remove, NULL);

   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (!a9_is_identity_ior(program, pub_ssa, ins))
         continue;
      if (!canon) {
         canon = malloc(vcount * sizeof(*canon));
         if (!canon) {
            free(pub_ssa);
            util_dynarray_fini(&to_remove);
            return false;
         }
         for (unsigned v = 0; v < vcount; ++v)
            canon[v] = v;
      }
      uint32_t root = ins->srcs[0].value;
      while (canon[root] != root)
         root = canon[root];
      if (root == ins->dst.value)
         continue;
      canon[ins->dst.value] = root;
      struct agx_apple9_vir_instr **slot =
         util_dynarray_grow(&to_remove, struct agx_apple9_vir_instr *, 1);
      if (unlikely(!slot)) {
         free(pub_ssa);
         free(canon);
         util_dynarray_fini(&to_remove);
         return false;
      }
      *slot = ins;
   }
   free(pub_ssa);

   unsigned count = util_dynarray_num_elements(
      &to_remove, struct agx_apple9_vir_instr *);
   if (count > 0) {
      for (unsigned v = 0; v < vcount; ++v) {
         uint32_t r = v;
         while (canon[r] != r)
            r = canon[r];
         canon[v] = r;
      }
      agx_apple9_foreach_instr_global(program, _b, ins) {
         unsigned ns = agx_apple9_vir_nr_srcs(ins);
         for (unsigned s = 0; s < ns; ++s) {
            struct a9_src *sp = a9_src_ptr(ins, s);
            if (a9_src_is_ssa(*sp) && sp->value < vcount &&
                canon[sp->value] != sp->value)
               sp->value = canon[sp->value];
         }
      }
      for (unsigned k = 0; k < program->live_out_count; ++k) {
         if (program->live_out[k] < vcount)
            program->live_out[k] = canon[program->live_out[k]];
      }
      agx_apple9_vir_remove_many(program, util_dynarray_begin(&to_remove),
                                 count);
   }

   free(canon);
   util_dynarray_fini(&to_remove);
   return true;
}

/*
 * Canonicalize multi-word source operands into contiguous tuples:
 *  - Reuse existing contiguous multi-component definitions when non-clobber
 *    (setting retain_mask for indirect/pointer loads reading leading lanes).
 *  - Maintain a 16-entry intra-block read-only tuple reuse cache (window <=
 *    128 instructions) to avoid duplicate VIR_COLLECTs for repeated address
 *    pairs or vectors.
 *  - Emit private VIR_COLLECT pseudos for clobbered or uncached tuples.
 *  - Insert SSA VIR_MOV before scalar AGX_APPLE9_OPERAND_CLOBBER sources
 *    (coalesced away automatically when the source dies at the instruction).
 */
static bool
a9_prepare_tuples_and_clobbers(struct agx_apple9_vir_program *program,
                               struct apple9_ra_spill_state *spill,
                               bool do_clobbers, const char **error)
{
   unsigned n_orig = program->instruction_count;
   if (n_orig == 0)
      return true;

   /* Snapshot instruction order so newly inserted COLLECT/MOV instructions
    * do not shift our scan. */
   struct agx_apple9_vir_instr **snap =
      malloc(n_orig * sizeof(*snap));
   unsigned def_cap = MAX2(program->value_count, 64u);
   struct agx_apple9_vir_instr **defs = calloc(def_cap, sizeof(*defs));
   if (!snap || !defs) {
      free(snap);
      free(defs);
      *error = "out of memory preparing VIR tuples";
      return false;
   }
   unsigned snap_idx = 0;
   agx_apple9_foreach_instr_global(program, _b, ins)
      snap[snap_idx++] = ins;
   assert(snap_idx == n_orig);

   for (unsigned i = 0; i < n_orig; ++i) {
      struct agx_apple9_vir_instr *ins = snap[i];
      if (!a9_dst_is_ssa(ins->dst))
         continue;
      for (unsigned c = 0; c < ins->dst.comps; ++c) {
         if (ins->dst.value + c < def_cap)
            defs[ins->dst.value + c] = ins;
      }
   }

   struct {
      uint32_t src[4];
      unsigned width;
      unsigned first;
      unsigned last;
      uint32_t dest_base;
   } tuples[32];
   unsigned nr_tuples = 0;
   struct agx_apple9_block *tuple_block = NULL;

   bool ok = true;
   for (unsigned i = 0; i < n_orig && ok; ++i) {
      struct agx_apple9_vir_instr *ins = snap[i];
      struct agx_apple9_block *blk = agx_apple9_instr_block(ins);
      if (!blk || !blk->cfg_active)
         continue;
      if (ins->op == AGX_APPLE9_VIR_PHI ||
          agx_apple9_vir_is_pseudo(ins))
         continue;

      if (blk != tuple_block) {
         tuple_block = blk;
         nr_tuples = 0;
      }

      for (unsigned s = 0; s < ins->nr_srcs; ) {
         unsigned width = apple9_ra_source_width(ins, s);
         if (s + width > ins->nr_srcs) {
            *error = "source tuple width exceeds nr_srcs";
            ok = false;
            break;
         }

         struct a9_src s0_src = a9_src_at(ins, s);
         if (!a9_src_is_ssa(s0_src) ||
             (s0_src.value < def_cap && defs[s0_src.value] &&
              agx_apple9_vir_publishes(defs[s0_src.value]))) {
            s += width;
            continue;
         }
         uint32_t s0 = s0_src.value;

         const bool is_clobber = agx_apple9_instr_clobbers_src(ins, s);

         if (width == 1) {
            if (do_clobbers && is_clobber) {
               uint32_t copy_v = 0;
               if (!apple9_ra_vir_grow_values(program, spill, 1, &copy_v)) {
                  *error = "out of memory allocating clobber copy value";
                  ok = false;
                  break;
               }
               struct agx_apple9_block *saved = program->current_block;
               program->current_block = blk;
               uint32_t mov_src[1] = {s0};
               bool emitted = agx_apple9_vir_emit_side_effect(
                  program, AGX_APPLE9_VIR_MOV, mov_src, 1, 0);
               program->current_block = saved;
               if (!emitted) {
                  *error = "out of memory emitting clobber VIR_MOV";
                  ok = false;
                  break;
               }
               struct agx_apple9_vir_instr *mov = agx_apple9_block_last_instr(blk);
               mov->dst = a9_dst_ssa(copy_v, 1);
               agx_apple9_vir_move_before(program, mov, ins);
               a9_src_ptr(ins, s)->value = copy_v;
            }
            s += 1;
            continue;
         }

         /* Multi-word source tuple (width 2..4). */
         const bool is_load =
            agx_apple9_device_load_is_indirect(ins) ||
            agx_apple9_device_load_is_pointer(ins);

         const struct agx_apple9_vir_instr *def =
            (s0 < def_cap) ? defs[s0] : NULL;
         bool is_existing_tuple =
            !is_clobber && def && def->op != AGX_APPLE9_VIR_SPLIT &&
            a9_dst_valid(def->dst) && def->dst.value == s0 &&
            (is_load ? def->dst.comps >= width
                     : def->dst.comps == width);
         for (unsigned c = 1; is_existing_tuple && c < width; ++c) {
            struct a9_src sc = a9_src_at(ins, s + c);
            is_existing_tuple &= (a9_src_is_ssa(sc) && sc.value == s0 + c);
         }

         if (is_existing_tuple) {
            const bool shared_existing = !is_clobber && width <= 4 &&
                                         def->op == AGX_APPLE9_VIR_COLLECT &&
                                         def->nr_srcs == width &&
                                         agx_apple9_instr_block(def) == blk;
            if (shared_existing) {
               bool reused_existing = false;
               for (unsigned t = 0; t < nr_tuples; ++t) {
                  if (tuples[t].width != width || i - tuples[t].last > 64 ||
                      i - tuples[t].first > 128)
                     continue;
                  bool same = true;
                  for (unsigned c = 0; c < width; ++c)
                     same &= (tuples[t].src[c] == a9_src_at(def, c).value);
                  if (same) {
                     for (unsigned c = 0; c < width; ++c)
                        a9_src_ptr(ins, s + c)->value = tuples[t].dest_base + c;
                     tuples[t].last = i;
                     reused_existing = true;
                     break;
                  }
               }
               if (!reused_existing) {
                  unsigned slot;
                  if (nr_tuples < ARRAY_SIZE(tuples)) {
                     slot = nr_tuples++;
                  } else {
                     slot = 0;
                     for (unsigned t = 1; t < nr_tuples; ++t) {
                        if (tuples[t].last < tuples[slot].last)
                           slot = t;
                     }
                  }
                  tuples[slot].width = width;
                  for (unsigned c = 0; c < width; ++c)
                     tuples[slot].src[c] = a9_src_at(def, c).value;
                  tuples[slot].first = i;
                  tuples[slot].last = i;
                  tuples[slot].dest_base = def->dst.value;
               }
            }
            if (is_load) {
               for (unsigned c = 0; c < width; ++c)
                  a9_src_ptr(ins, s + c)->retain = 1;
            }
            s += width;
            continue;
         }

         const bool shared = !is_clobber && width <= 4;
         bool reused = false;
         if (shared) {
            for (unsigned t = 0; t < nr_tuples; ++t) {
               if (tuples[t].width != width || i - tuples[t].last > 64 ||
                   i - tuples[t].first > 128)
                  continue;
               bool same = true;
               for (unsigned c = 0; c < width; ++c)
                  same &= (tuples[t].src[c] == a9_src_at(ins, s + c).value);
               if (same) {
                  for (unsigned c = 0; c < width; ++c)
                     a9_src_ptr(ins, s + c)->value = tuples[t].dest_base + c;
                  tuples[t].last = i;
                  reused = true;
                  break;
               }
            }
         }

         if (!reused) {
            uint32_t base = 0;
            if (!apple9_ra_vir_grow_values(program, spill, width, &base)) {
               *error = "out of memory allocating VIR_COLLECT tuple";
               ok = false;
               break;
            }
            uint32_t csrcs[4];
            for (unsigned c = 0; c < width; ++c)
               csrcs[c] = a9_src_at(ins, s + c).value;

            struct agx_apple9_block *saved = program->current_block;
            program->current_block = blk;
            bool emitted = agx_apple9_vir_emit_side_effect(
               program, AGX_APPLE9_VIR_COLLECT, csrcs, width, 0);
            program->current_block = saved;
            if (!emitted) {
               *error = "out of memory emitting VIR_COLLECT";
               ok = false;
               break;
            }
            struct agx_apple9_vir_instr *collect = agx_apple9_block_last_instr(blk);
            collect->dst = a9_dst_ssa(base, (uint8_t)width);
            agx_apple9_vir_move_before(program, collect, ins);

            for (unsigned c = 0; c < width; ++c)
               a9_src_ptr(ins, s + c)->value = base + c;

            if (shared) {
               unsigned slot;
               if (nr_tuples < ARRAY_SIZE(tuples)) {
                  slot = nr_tuples++;
               } else {
                  /* Evict expired entries first, otherwise least-recently-used. */
                  slot = 0;
                  for (unsigned t = 1; t < nr_tuples; ++t) {
                     if (tuples[t].last < tuples[slot].last)
                        slot = t;
                  }
               }
               tuples[slot].width = width;
               for (unsigned c = 0; c < width; ++c)
                  tuples[slot].src[c] = csrcs[c];
               tuples[slot].first = i;
               tuples[slot].last = i;
               tuples[slot].dest_base = base;
            }
         }

         s += width;
      }
   }

   free(snap);
   free(defs);
   return ok;
}

/* =========================================================================
 * Exact 32-bit GPR demand calculation (for spilling & budget decisions)
 * ========================================================================= */

static unsigned
a9_calc_gpr_demand(const struct agx_apple9_vir_program *program,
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

         demand -= late_kill;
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
            if (src.kill)
               late_kill += 1;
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
      demand -= late_kill;
   }

   free(def_w);
   if (min_single_insn_out)
      *min_single_insn_out = min_single;
   return max_demand;
}

/* =========================================================================
 * RPO (dominance) block ordering
 * ========================================================================= */

static bool
a9_compute_rpo(struct agx_apple9_block *const *cfg_blocks, unsigned n,
               unsigned *rpo_out)
{
   unsigned *postorder = malloc(n * sizeof(unsigned));
   unsigned *dfs_blk = malloc(n * sizeof(unsigned));
   uint8_t *dfs_edge = malloc(n * sizeof(uint8_t));
   bool *seen = calloc(n, sizeof(bool));
   if (!postorder || !dfs_blk || !dfs_edge || !seen) {
      free(postorder);
      free(dfs_blk);
      free(dfs_edge);
      free(seen);
      return false;
   }

   unsigned sp = 0, po = 0;
   seen[0] = true;
   dfs_blk[sp] = 0;
   dfs_edge[sp] = 0;
   ++sp;

   while (sp > 0) {
      unsigned cur = dfs_blk[sp - 1];
      uint8_t edge = dfs_edge[sp - 1];
      if (edge < 2) {
         dfs_edge[sp - 1] = edge + 1;
         struct agx_apple9_block *succ = cfg_blocks[cur]->cfg_succs[edge];
         if (succ && succ->cfg_active && !seen[succ->cfg_index]) {
            seen[succ->cfg_index] = true;
            dfs_blk[sp] = succ->cfg_index;
            dfs_edge[sp] = 0;
            ++sp;
         }
      } else {
         postorder[po++] = cur;
         --sp;
      }
   }

   /* Append any disconnected active blocks defensively (should not happen). */
   for (unsigned i = 0; i < n; ++i) {
      if (!seen[i])
         postorder[po++] = i;
   }

   for (unsigned i = 0; i < n; ++i)
      rpo_out[i] = postorder[n - 1 - i];

   free(postorder);
   free(dfs_blk);
   free(dfs_edge);
   free(seen);
   return true;
}

/* =========================================================================
 * Phi Web Coalescing, Preferences, Scarcity & Placement Costing
 * ========================================================================= */

struct a9_phi_web_node {
   uint32_t parent;
   uint8_t rank;
};

struct a9_phi_preference {
   struct a9_phi_preference *next;
   uint32_t other_ssa;
   uint64_t weight;
};

struct a9_phi_web_members {
   uint32_t head, tail, next;
   unsigned count;
   struct a9_phi_preference *constant;
};

struct a9_phi_dead_dest {
   struct a9_phi_dead_dest *next;
   uint32_t dst_ssa;
};

struct a9_phi_dead_group {
   struct a9_phi_dead_group *next;
   struct agx_apple9_block *succ;
   struct agx_apple9_block *pred;
   struct a9_phi_dead_dest *dests;
   uint64_t weight;
};

struct a9_phi_reg_pref {
   unsigned reg;
   uint64_t dead, edge, affinity;
};

struct a9_placement_cost {
   uint64_t dead, edge, affinity;
   unsigned moves, collect, preference, materialization, async_waw,
      compact_r64, growth, scarcity, bank_conflict, reg;
};

#define A9_FMA_MAX_PEERS 8u

struct a9_fma_peers {
   uint32_t peer[A9_FMA_MAX_PEERS];
   uint8_t weight[A9_FMA_MAX_PEERS];
   uint8_t count;
};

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
phi_web_union(struct a9_phi_web_node *web, unsigned x, unsigned y)
{
   x = phi_web_find(web, x);
   y = phi_web_find(web, y);
   if (x == y)
      return;
   if (web[x].rank < web[y].rank)
      SWAP(x, y);
   web[y].parent = x;
   if (web[x].rank == web[y].rank)
      web[x].rank++;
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

   phi_web_union(web, x, y);
   unsigned root = phi_web_find(web, x);
   unsigned other = (root == x) ? y : x;
   members[members[root].tail].next = members[other].head;
   members[root].tail = members[other].tail;
   members[root].count += members[other].count;
}

static inline bool
a9_assign_sparse_init_checked(struct u_sparse_bitset *s, unsigned num_bits,
                              void *mem_ctx)
{
   u_sparse_bitset_init(s, num_bits, mem_ctx);
   return !(_u_sparse_bitset_is_small(s) && !s->vals);
}

static inline bool
a9_assign_sparse_set_checked(struct u_sparse_bitset *s, unsigned bit)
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

static struct u_sparse_bitset *
build_phi_web_interference(const struct agx_apple9_vir_program *program,
                           struct agx_apple9_block *const *cfg_blocks,
                           const struct apple9_ra_liveness_info *liveness,
                           const struct apple9_ra_spill_state *spill,
                           const BITSET_WORD *constants, void *memctx)
{
   unsigned n = program->value_count;
   unsigned alloc = MAX2(n, 1u);
   BITSET_WORD *participates = BITSET_RZALLOC(memctx, alloc);
   struct u_sparse_bitset *graph =
      rzalloc_array(memctx, struct u_sparse_bitset, alloc);
   if (!participates || !graph)
      return NULL;

   for (unsigned i = 0; i < alloc; ++i) {
      if (unlikely(!a9_assign_sparse_init_checked(&graph[i], alloc, memctx)))
         return NULL;
   }

   for (unsigned bi = 0; bi < program->num_cfg_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *ins =
              agx_apple9_block_first_instr(cfg_blocks[bi]);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op == AGX_APPLE9_VIR_PHI) {
            if (!a9_dst_is_ssa(ins->dst) || ins->dst.value >= n ||
                apple9_ra_value_is_mem(spill, ins->dst.value))
               continue;
            BITSET_SET(participates, ins->dst.value);
            unsigned ns = agx_apple9_vir_nr_srcs(ins);
            for (unsigned s = 0; s < ns; ++s) {
               uint32_t sv = agx_apple9_vir_src(ins, s);
               if (sv < n &&
                   !apple9_ra_value_is_mem(spill, sv) &&
                   !BITSET_TEST(constants, sv))
                  BITSET_SET(participates, sv);
            }
         } else if (ins->op == AGX_APPLE9_VIR_MOV && a9_dst_is_ssa(ins->dst) &&
                    ins->dst.comps == 1 && ins->nr_srcs == 1 &&
                    a9_src_is_ssa(ins->srcs[0])) {
            uint32_t dv = ins->dst.value;
            uint32_t sv = ins->srcs[0].value;
            if (dv < n && sv < n &&
                !apple9_ra_value_is_mem(spill, dv) &&
                !apple9_ra_value_is_mem(spill, sv)) {
               BITSET_SET(participates, dv);
               if (!BITSET_TEST(constants, sv))
                  BITSET_SET(participates, sv);
            }
         }
      }
   }

   struct u_sparse_bitset live;
   if (unlikely(!a9_assign_sparse_init_checked(&live, alloc, memctx)))
      return NULL;

   for (unsigned bi = 0; bi < program->num_cfg_blocks; ++bi) {
      struct agx_apple9_block *b = cfg_blocks[bi];
      U_SPARSE_BITSET_FOREACH_SET(&liveness->live_out[bi], v) {
         if (v < n && BITSET_TEST(participates, v)) {
            if (unlikely(!a9_assign_sparse_set_checked(&live, v))) {
               u_sparse_bitset_free(&live);
               return NULL;
            }
         }
      }

      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_last_instr(b);
           ins; ins = agx_apple9_instr_prev(ins)) {
         if (ins->op == AGX_APPLE9_VIR_PHI)
            continue;

         if (a9_dst_is_ssa(ins->dst)) {
            for (unsigned c = 0; c < ins->dst.comps; ++c) {
               uint32_t dv = ins->dst.value + c;
               if (dv < n && BITSET_TEST(participates, dv)) {
                  if (unlikely(!a9_assign_sparse_set_checked(&live, dv))) {
                     u_sparse_bitset_free(&live);
                     return NULL;
                  }
               }
            }
            for (unsigned c = 0; c < ins->dst.comps; ++c) {
               uint32_t dv = ins->dst.value + c;
               if (dv < n && BITSET_TEST(participates, dv)) {
                  U_SPARSE_BITSET_FOREACH_SET(&live, other) {
                     if (dv != other) {
                        if (unlikely(!a9_assign_sparse_set_checked(&graph[dv], other) ||
                                     !a9_assign_sparse_set_checked(&graph[other], dv))) {
                           u_sparse_bitset_free(&live);
                           return NULL;
                        }
                     }
                  }
               }
            }
            for (unsigned c = 0; c < ins->dst.comps; ++c) {
               uint32_t dv = ins->dst.value + c;
               if (dv < n)
                  u_sparse_bitset_clear(&live, dv);
            }
         }

         unsigned ns = agx_apple9_vir_nr_srcs(ins);
         for (unsigned s = 0; s < ns; ++s) {
            uint32_t sv = agx_apple9_vir_src(ins, s);
            if (sv < n && BITSET_TEST(participates, sv)) {
               if (unlikely(!a9_assign_sparse_set_checked(&live, sv))) {
                  u_sparse_bitset_free(&live);
                  return NULL;
               }
            }
         }
      }

      /* Parallel phi definitions at block entry interfere with each other and
       * with all live-in phi participants. */
      for (struct agx_apple9_vir_instr *phi = agx_apple9_block_first_instr(b);
           phi; phi = agx_apple9_instr_next(phi)) {
         if (a9_is_block_entry_prefix(phi))
            continue;
         if (phi->op != AGX_APPLE9_VIR_PHI)
            break;
         if (a9_dst_valid(phi->dst) && phi->dst.value < n &&
             BITSET_TEST(participates, phi->dst.value)) {
            if (unlikely(!a9_assign_sparse_set_checked(&live, phi->dst.value))) {
               u_sparse_bitset_free(&live);
               return NULL;
            }
         }
      }
      for (struct agx_apple9_vir_instr *phi = agx_apple9_block_first_instr(b);
           phi; phi = agx_apple9_instr_next(phi)) {
         if (a9_is_block_entry_prefix(phi))
            continue;
         if (phi->op != AGX_APPLE9_VIR_PHI)
            break;
         if (a9_dst_valid(phi->dst) && phi->dst.value < n &&
             BITSET_TEST(participates, phi->dst.value)) {
            uint32_t v = phi->dst.value;
            U_SPARSE_BITSET_FOREACH_SET(&live, other) {
               if (v != other) {
                  if (unlikely(!a9_assign_sparse_set_checked(&graph[v], other) ||
                               !a9_assign_sparse_set_checked(&graph[other], v))) {
                     u_sparse_bitset_free(&live);
                     return NULL;
                  }
               }
            }
         }
      }
      u_sparse_bitset_clear_all(&live);
   }

   u_sparse_bitset_free(&live);
   return graph;
}

/* =========================================================================
 * Dominance-Order SSA Register Assignment Context
 * ========================================================================= */

struct a9_split_entry {
   uint32_t orig_v;
   uint32_t cur_v;
};

struct a9_synth_phi {
   uint32_t orig_v;
   struct agx_apple9_vir_instr *phi;
};

struct a9_ra_ctx {
   void *memctx;
   struct agx_apple9_vir_program *program;
   struct apple9_ra_spill_state *spill;
   const struct apple9_ra_liveness_info *liveness;
   struct agx_apple9_block **cfg_blocks;
   unsigned num_cfg_blocks;
   unsigned orig_vcount;

   unsigned bound;          /* Max 32-bit GPR count (<= 96) */
   unsigned reserved;       /* Reserved GPR prefix (0, 2, or 5) */
   unsigned demand;         /* Estimated 32-bit GPR demand */
   unsigned reg_count;      /* High-water mark: max assigned GPR + 1 */
   bool cost_constraints;
   bool any_split;          /* True if any SSA relocation/split occurred */
   bool needs_spill_headroom;
   const char *error;

   /* Per-value dynamic arrays (capacity = val_cap >= program->value_count). */
   unsigned val_cap;
   uint8_t *phys;           /* Physical GPR 0..95 or AGX_APPLE9_PHYS_INVALID */
   uint32_t *orig_ssa;      /* Maps split SSA value -> original SSA ID */
   uint32_t *last_reg;      /* Most recent GPR for phi_web history */
   BITSET_WORD *visited;    /* Bit v set once value v has been assigned */

   /* Current block register file (96-bit compact masks!). */
   uint64_t used_gprs[2];
   uint64_t pinned[2];
   uint32_t reg_to_ssa[AGX_APPLE9_GPR_COUNT];

   /* Soft tracking of dead destination lanes written by still-in-flight async
    * producers so RA avoids overwriting them and forcing a WAW WAIT stall. */
   struct {
      uint64_t live[2];
      uint64_t dead[2];
      bool active;
   } async_pending[6];
   unsigned async_next;
   uint64_t async_dead_gprs[2];

   /* Active SSA version mapping for the current block (orig_v -> cur_v). */
   uint32_t *cur_ssa;
   struct util_dynarray active_splits; /* orig_v entries currently != orig_v */

   /* Per-block exit split records and synthetic split-join phis. */
   struct util_dynarray *block_splits_out; /* array[num_cfg_blocks] of a9_split_entry */
   struct util_dynarray *block_synth_phis; /* array[num_cfg_blocks] of a9_synth_phi */
   bool *block_visited;

   /* Phi web & affinity metadata (indexed by orig_v < orig_vcount). */
   struct a9_phi_web_node *phi_web;
   struct a9_phi_web_members *web_members;
   struct a9_phi_preference **phi_prefs;
   struct a9_phi_dead_group **dead_groups;
   uint64_t *phi_weights;
   struct a9_collect_ref {
      uint32_t src[AGX_APPLE9_MAX_VIR_SRCS];
      uint8_t nr_srcs;
      uint8_t dest_components;
      unsigned weight;
      struct a9_collect_ref *next;
   } **collect_refs;
   uint8_t *precolor_hint;

   /* Cached per-value phi preferences for current placement query. */
   uint32_t affinity_ssa;
   unsigned affinity_reg;
   struct a9_phi_reg_pref reg_prefs[AGX_APPLE9_GPR_COUNT];
   unsigned reg_prefs_count;
   int16_t reg_pref_index[AGX_APPLE9_GPR_COUNT];
   uint64_t dead_total, edge_total, affinity_total;
   unsigned bank_conflict[3];
   unsigned bank_conflict_min;

   /* Soft placement constraints, bank coloring, compact r0..r63 preference,
    * and bank scarcity. */
   struct a9_gpr_constraint *preferred;
   struct a9_fma_peers *fma_peers;
   unsigned fma_peers_count;
   BITSET_WORD *compact_alu;
   unsigned scarcity[AGX_APPLE9_GPR_COUNT];
   unsigned scarcity_floor[A9_SCARCITY_MAX_WIDTH + 1][AGX_APPLE9_GPR_COUNT + 1];

   /* Current block and instruction during local assignment. */
   struct agx_apple9_block *cur_block;
   struct agx_apple9_vir_instr *cur_instr;

   /* Reusable per-block VIR_COLLECT bypass use/kill index (indexed by orig_v
    * < orig_vcount, lazily allocated on memctx, reset in O(|B|) per block). */
   uint32_t *blk_use_head;
   uint32_t *blk_use_tail;
   uint32_t *blk_kill_head;
   uint32_t *blk_kill_tail;
};

static bool
a9_ra_ensure_val_cap(struct a9_ra_ctx *rctx, unsigned needed)
{
   if (needed <= rctx->val_cap)
      return true;

   unsigned old_cap = rctx->val_cap;
   unsigned new_cap = MAX2(old_cap ? old_cap * 2u : 64u, needed);
   unsigned old_words = old_cap ? BITSET_WORDS(old_cap) : 0u;
   unsigned new_words = BITSET_WORDS(new_cap);

   uint8_t *phys = realloc(rctx->phys, new_cap * sizeof(*phys));
   if (!phys) {
      rctx->error = "out of memory growing RA value tables";
      return false;
   }
   rctx->phys = phys;
   memset(phys + old_cap, AGX_APPLE9_PHYS_INVALID, new_cap - old_cap);

   uint32_t *orig = realloc(rctx->orig_ssa, new_cap * sizeof(*orig));
   if (!orig) {
      rctx->error = "out of memory growing RA value tables";
      return false;
   }
   rctx->orig_ssa = orig;
   for (unsigned v = old_cap; v < new_cap; ++v)
      orig[v] = v;

   uint32_t *last = realloc(rctx->last_reg, new_cap * sizeof(*last));
   if (!last) {
      rctx->error = "out of memory growing RA value tables";
      return false;
   }
   rctx->last_reg = last;
   for (unsigned v = old_cap; v < new_cap; ++v)
      last[v] = UINT32_MAX;

   BITSET_WORD *vis = realloc(rctx->visited, new_words * sizeof(*vis));
   if (!vis) {
      rctx->error = "out of memory growing RA value tables";
      return false;
   }
   rctx->visited = vis;
   if (new_words > old_words)
      memset(vis + old_words, 0, (new_words - old_words) * sizeof(*vis));

   rctx->val_cap = new_cap;
   return true;
}

static bool
a9_ra_grow_values(struct a9_ra_ctx *rctx, unsigned extra, uint32_t *base_out)
{
   if (!apple9_ra_vir_grow_values(rctx->program, rctx->spill, extra, base_out)) {
      rctx->error = "out of memory growing VIR values";
      return false;
   }
   return a9_ra_ensure_val_cap(rctx, rctx->program->value_count);
}

static inline uint32_t
a9_resolve_cur(const struct a9_ra_ctx *rctx, uint32_t v)
{
   if (v >= rctx->orig_vcount)
      return v;
   return rctx->cur_ssa[v];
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
a9_lookup_block_out(const struct a9_ra_ctx *rctx, unsigned pred_cfg_idx,
                    uint32_t orig_v)
{
   const struct util_dynarray *arr = &rctx->block_splits_out[pred_cfg_idx];
   util_dynarray_foreach(arr, struct a9_split_entry, e) {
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

   /* Pass 1: Highest-weight collect that already has a placed sibling so we
    * co-locate recurring address/operand pairs in consecutive GPRs. */
   unsigned best_reg = UINT_MAX;
   unsigned best_weight = 0;
   for (struct a9_collect_ref *ref = refs; ref; ref = ref->next) {
      if (ref->weight < best_weight)
         continue;

      unsigned ours = UINT_MAX;
      for (unsigned s = 0; s < ref->nr_srcs; ++s) {
         if (ref->src[s] == ssa) {
            ours = s;
            break;
         }
      }
      if (ours == UINT_MAX)
         continue;

      unsigned width = ref->dest_components;
      for (unsigned s = 0; s < ref->nr_srcs; ++s) {
         uint32_t other = ref->src[s];
         if (other == ssa || other >= rctx->val_cap ||
             !BITSET_TEST(rctx->visited, other) ||
             rctx->phys[other] == AGX_APPLE9_PHYS_INVALID)
            continue;
         if (rctx->phys[other] >= s) {
            unsigned base = rctx->phys[other] - s;
            if (base >= rctx->reserved && base + width <= rctx->bound &&
                base + ours < rctx->bound) {
               if (ref->weight > best_weight ||
                   (ref->weight == best_weight &&
                    !gpr_test(rctx->used_gprs, base + ours))) {
                  best_weight = ref->weight;
                  best_reg = base + ours;
               }
            }
         }
      }
   }
   if (best_reg != UINT_MAX)
      return best_reg;

   /* Pass 2: No sibling placed yet — reserve a free consecutive window for
    * the highest-weight collect referencing `ssa`. */
   struct a9_collect_ref *top = NULL;
   for (struct a9_collect_ref *ref = refs; ref; ref = ref->next) {
      if (!top || ref->weight > top->weight)
         top = ref;
   }
   if (top) {
      unsigned ours = UINT_MAX;
      for (unsigned s = 0; s < top->nr_srcs; ++s) {
         if (top->src[s] == ssa) {
            ours = s;
            break;
         }
      }
      unsigned width = top->dest_components;
      if (ours != UINT_MAX) {
         for (unsigned base = rctx->reserved; base + width <= rctx->bound; ++base) {
            if (!gpr_test_range(rctx->used_gprs, base, width))
               return base + ours;
         }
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
      struct a9_phi_reg_pref *p = &rctx->reg_prefs[idx];
      p->dead += dead;
      p->edge += edge;
      p->affinity += affinity;
      return;
   }
   assert(rctx->reg_prefs_count < AGX_APPLE9_GPR_COUNT);
   unsigned pos = rctx->reg_prefs_count++;
   rctx->reg_pref_index[reg] = (int16_t)pos;
   rctx->reg_prefs[pos] = (struct a9_phi_reg_pref){reg, dead, edge, affinity};
}

static void
a9_cache_phi_prefs(struct a9_ra_ctx *rctx, uint32_t ssa)
{
   if (rctx->affinity_ssa == ssa)
      return;

   for (unsigned i = 0; i < rctx->reg_prefs_count; ++i) {
      unsigned reg = rctx->reg_prefs[i].reg;
      if (reg < AGX_APPLE9_GPR_COUNT)
         rctx->reg_pref_index[reg] = -1;
   }
   rctx->reg_prefs_count = 0;
   rctx->dead_total = rctx->edge_total = rctx->affinity_total = 0;

   uint32_t orig = (ssa < rctx->val_cap) ? rctx->orig_ssa[ssa] : ssa;
   if (orig < rctx->orig_vcount) {
      for (struct a9_phi_preference *p = rctx->phi_prefs[orig]; p; p = p->next) {
         uint32_t other = p->other_ssa;
         if (other < rctx->val_cap && rctx->last_reg[other] != UINT32_MAX)
            a9_add_reg_pref(rctx, rctx->last_reg[other], p->weight, 0, 0);
      }

      if (rctx->precolor_hint &&
          rctx->precolor_hint[orig] != AGX_APPLE9_PHYS_INVALID)
         a9_add_reg_pref(rctx, rctx->precolor_hint[orig], 1ull << 20, 0, 0);

      unsigned root = phi_web_find(rctx->phi_web, orig);
      for (uint32_t v = rctx->web_members[root].head; v != UINT32_MAX;
           v = rctx->web_members[v].next) {
         if (v >= rctx->orig_vcount) {
            struct a9_phi_preference *p = rctx->web_members[v].constant;
            if (p && p->other_ssa < rctx->val_cap &&
                rctx->last_reg[p->other_ssa] != UINT32_MAX)
               a9_add_reg_pref(rctx, rctx->last_reg[p->other_ssa], 0,
                               p->weight, 0);
         } else {
            if (v != orig && rctx->last_reg[v] != UINT32_MAX)
               a9_add_reg_pref(rctx, rctx->last_reg[v], 0, rctx->phi_weights[v],
                               0);
            if (v != orig && rctx->precolor_hint &&
                rctx->precolor_hint[v] != AGX_APPLE9_PHYS_INVALID)
               a9_add_reg_pref(rctx, rctx->precolor_hint[v], 0, 1ull << 18, 0);
         }
      }

      for (struct a9_phi_dead_group *g = rctx->dead_groups[orig]; g;
           g = g->next) {
         uint64_t locs[2] = {0, 0};
         for (struct a9_phi_dead_dest *d = g->dests; d; d = d->next) {
            uint32_t dv = d->dst_ssa;
            if (dv < rctx->val_cap && rctx->last_reg[dv] != UINT32_MAX) {
               gpr_set(locs, rctx->last_reg[dv]);
               continue;
            }
            if (dv < rctx->orig_vcount) {
               unsigned droot = phi_web_find(rctx->phi_web, dv);
               for (uint32_t v = rctx->web_members[droot].head;
                    v != UINT32_MAX; v = rctx->web_members[v].next) {
                  if (v < rctx->orig_vcount && v != orig &&
                      rctx->last_reg[v] != UINT32_MAX)
                     gpr_set(locs, rctx->last_reg[v]);
               }
            }
         }
         for (unsigned w = 0; w < 2; ++w) {
            uint64_t bits = locs[w];
            while (bits) {
               unsigned r = (w * 64u) + u_bit_scan64(&bits);
               if (r < AGX_APPLE9_GPR_COUNT)
                  a9_add_reg_pref(rctx, r, 0, 0, g->weight);
            }
         }
      }
   }

   memset(rctx->bank_conflict, 0, sizeof(rctx->bank_conflict));
   rctx->bank_conflict_min = 0;
   if (rctx->fma_peers && orig < rctx->orig_vcount) {
      unsigned root = phi_web_find(rctx->phi_web, orig);
      if (root < rctx->fma_peers_count && rctx->fma_peers[root].count > 0) {
         const struct a9_fma_peers *fp = &rctx->fma_peers[root];
         for (unsigned k = 0; k < fp->count; ++k) {
            uint32_t peer_root = fp->peer[k];
            unsigned pr = UINT_MAX;
            unsigned fallback_pr = UINT_MAX;
            for (uint32_t v = rctx->web_members[peer_root].head;
                 v != UINT32_MAX; v = rctx->web_members[v].next) {
               if (v >= rctx->orig_vcount)
                  continue;
               uint32_t cur_peer = a9_resolve_cur(rctx, v);
               if (cur_peer < rctx->val_cap &&
                   rctx->phys[cur_peer] < AGX_APPLE9_GPR_COUNT) {
                  unsigned cand = rctx->phys[cur_peer];
                  if (gpr_test(rctx->used_gprs, cand) &&
                      rctx->reg_to_ssa[cand] == cur_peer) {
                     pr = cand;
                     break;
                  }
                  if (fallback_pr == UINT_MAX)
                     fallback_pr = cand;
               }
               if (fallback_pr == UINT_MAX && v < rctx->val_cap &&
                   rctx->last_reg[v] < AGX_APPLE9_GPR_COUNT) {
                  fallback_pr = rctx->last_reg[v];
               }
            }
            if (pr == UINT_MAX)
               pr = fallback_pr;
            if (pr < AGX_APPLE9_GPR_COUNT)
               rctx->bank_conflict[pr % 3u] += fp->weight[k];
         }
         unsigned mn = rctx->bank_conflict[0];
         for (unsigned b = 1; b < 3; ++b)
            mn = MIN2(mn, rctx->bank_conflict[b]);
         rctx->bank_conflict_min = mn;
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
   if (a.preference != b.preference) return a.preference < b.preference;
   if (a.materialization != b.materialization)
      return a.materialization < b.materialization;
   if (a.async_waw != b.async_waw) return a.async_waw < b.async_waw;
   if (a.compact_r64 != b.compact_r64) return a.compact_r64 < b.compact_r64;
   if (a.growth != b.growth) return a.growth < b.growth;
   if (a.bank_conflict != b.bank_conflict)
      return a.bank_conflict < b.bank_conflict;
   if (a.scarcity != b.scarcity) return a.scarcity < b.scarcity;
   return a.reg < b.reg;
}

/* =========================================================================
 * Acyclic SSA Live-Range Splitting & Victim Eviction
 * ========================================================================= */

/* Pick a free unpinned GPR outside `forbid` to receive an evicted scalar. */
static unsigned
a9_find_free_eviction_gpr(const struct a9_ra_ctx *rctx, const uint64_t forbid[2])
{
   unsigned best = UINT_MAX;
   unsigned best_scarcity = UINT_MAX;
   for (unsigned r = rctx->reserved; r < rctx->bound; ++r) {
      if (gpr_test(rctx->used_gprs, r) || gpr_test(rctx->pinned, r) ||
          gpr_test(forbid, r))
         continue;
      if (!rctx->cost_constraints)
         return r;
      if (rctx->scarcity[r] < best_scarcity) {
         best_scarcity = rctx->scarcity[r];
         best = r;
         if (best_scarcity == 0)
            return best;
      }
   }
   return best;
}

/* Evict the live scalar SSA value occupying `r_victim` to a free GPR outside
 * `forbid` by emitting an SSA VIR_MOV right before `before`. Rewrites any
 * source of `before` that referenced the evicted value to the new SSA ID. */
static bool
a9_evict_register(struct a9_ra_ctx *rctx, unsigned r_victim,
                  const uint64_t forbid[2], struct agx_apple9_vir_instr *before)
{
   assert(gpr_test(rctx->used_gprs, r_victim));
   assert(!gpr_test(rctx->pinned, r_victim));

   uint32_t u = rctx->reg_to_ssa[r_victim];
   assert(u != AGX_APPLE9_VREG_INVALID && u < rctx->val_cap);

   unsigned r_free = a9_find_free_eviction_gpr(rctx, forbid);
   if (r_free == UINT_MAX) {
      rctx->needs_spill_headroom = true;
      rctx->error = "no free GPR available for live-range eviction";
      return false;
   }

   uint32_t u_new = 0;
   if (!a9_ra_grow_values(rctx, 1, &u_new))
      return false;

   struct agx_apple9_block *saved = rctx->program->current_block;
   rctx->program->current_block = rctx->cur_block;
   uint32_t msrc[1] = {u};
   bool emitted = agx_apple9_vir_emit_side_effect(
      rctx->program, AGX_APPLE9_VIR_MOV, msrc, 1, 0);
   rctx->program->current_block = saved;
   if (!emitted) {
      rctx->error = "out of memory emitting eviction VIR_MOV";
      return false;
   }

   struct agx_apple9_vir_instr *mov = agx_apple9_block_last_instr(rctx->cur_block);
   mov->dst = a9_dst_ssa(u_new, 1);
   if (before)
      agx_apple9_vir_move_before(rctx->program, mov, before);

   /* Update register file and SSA version mapping. */
   uint32_t orig_v = rctx->orig_ssa[u];
   rctx->orig_ssa[u_new] = orig_v;
   if (unlikely(!a9_set_cur_ssa(rctx, orig_v, u_new)))
      return false;
   rctx->any_split = true;

   gpr_clear(rctx->used_gprs, r_victim);
   rctx->reg_to_ssa[r_victim] = AGX_APPLE9_VREG_INVALID;

   gpr_set(rctx->used_gprs, r_free);
   rctx->reg_to_ssa[r_free] = u_new;
   a9_assign_gpr_val(rctx, u_new, r_free);

   /* If the instruction about to execute also reads `u`, point it at `u_new`. */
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

struct a9_placement_inv {
   unsigned hint;
   unsigned limit;
   struct a9_gpr_constraint pref;
   bool compact_alu;
   bool is_imm;
   bool has_pref;
};

static inline struct a9_placement_inv
a9_placement_inv_init(const struct a9_ra_ctx *rctx, uint32_t ssa,
                      unsigned extra_hint_reg)
{
   struct a9_placement_inv inv = {0};
   inv.hint = extra_hint_reg != UINT_MAX ? extra_hint_reg : rctx->affinity_reg;
   uint32_t orig = (ssa < rctx->val_cap) ? rctx->orig_ssa[ssa] : ssa;
   inv.compact_alu = rctx->bound > 64u && rctx->compact_alu &&
                     orig < rctx->orig_vcount &&
                     BITSET_TEST(rctx->compact_alu, orig);
   if (rctx->cost_constraints) {
      if (rctx->preferred && orig < rctx->orig_vcount) {
         inv.has_pref = true;
         inv.pref = rctx->preferred[orig];
      }
      inv.limit = MAX2(rctx->demand, rctx->reg_count);
   }
   return inv;
}

static inline struct a9_placement_cost
a9_placement_cost_fast(const struct a9_ra_ctx *rctx, unsigned reg,
                       unsigned count, const struct a9_placement_inv *inv)
{
   struct a9_placement_cost cost = { .reg = reg };
   cost.dead = rctx->dead_total;
   cost.edge = rctx->edge_total;
   cost.affinity = rctx->affinity_total;

   if (reg < AGX_APPLE9_GPR_COUNT) {
      int16_t idx = rctx->reg_pref_index[reg];
      if (idx >= 0) {
         const struct a9_phi_reg_pref *pref = &rctx->reg_prefs[idx];
         cost.dead -= pref->dead;
         cost.edge -= pref->edge;
         cost.affinity -= pref->affinity;
      }
   }

   cost.collect = (inv->hint != UINT_MAX && inv->hint != reg) ? 1u : 0u;

   if (count == 1) {
      cost.async_waw = gpr_test(rctx->async_dead_gprs, reg) ? 1u : 0u;
   } else {
      for (unsigned r = reg; r < reg + count; ++r)
         cost.async_waw += gpr_test(rctx->async_dead_gprs, r) ? 1u : 0u;
   }

   if (inv->compact_alu)
      cost.compact_r64 = (reg + count > 64u) ? 1u : 0u;

   if (count == 1)
      cost.bank_conflict = rctx->bank_conflict[reg % 3u];

   if (!rctx->cost_constraints)
      return cost;

   if (inv->has_pref) {
      cost.preference = (reg > inv->pref.max) ? 1u : 0u;
   }

   cost.growth = (reg + count > inv->limit) ? (reg + count - inv->limit) : 0u;
   if (count == 1) {
      cost.scarcity = rctx->scarcity[reg];
   } else {
      for (unsigned r = reg; r < reg + count; ++r)
         cost.scarcity += rctx->scarcity[r];
   }
   return cost;
}

static inline struct a9_placement_cost
a9_placement_floor_fast(const struct a9_ra_ctx *rctx, unsigned reg,
                        unsigned count, const struct a9_placement_cost *floors,
                        unsigned last_pref, const struct a9_placement_inv *inv)
{
   struct a9_placement_cost cost = *floors;
   cost.reg = reg;
   if (last_pref == UINT_MAX || reg > last_pref) {
      cost.dead = rctx->dead_total;
      cost.edge = rctx->edge_total;
      cost.affinity = rctx->affinity_total;
   }
   cost.collect = (inv->hint != UINT_MAX && inv->hint < reg) ? 1u : 0u;

   if (inv->compact_alu)
      cost.compact_r64 = (reg + count > 64u) ? 1u : 0u;

   if (count == 1)
      cost.bank_conflict = rctx->bank_conflict_min;

   if (!rctx->cost_constraints)
      return cost;

   if (inv->has_pref)
      cost.preference = (reg > inv->pref.max) ? 1u : 0u;

   cost.growth = (reg + count > inv->limit) ? (reg + count - inv->limit) : 0u;
   if (count >= 1 && count <= A9_SCARCITY_MAX_WIDTH && reg <= AGX_APPLE9_GPR_COUNT)
      cost.scarcity = rctx->scarcity_floor[count][reg];
   return cost;
}

static inline void
a9_window_mask_128(const uint64_t avail[2], unsigned width, unsigned first,
                   unsigned last, unsigned align, uint64_t out[2])
{
   uint64_t lo = avail[0], hi = avail[1];
   if (width >= 2) {
      uint64_t lo1 = (lo >> 1) | (hi << 63);
      uint64_t hi1 = hi >> 1;
      lo &= lo1;
      hi &= hi1;
   }
   if (width == 3) {
      uint64_t lo2 = (avail[0] >> 2) | (avail[1] << 62);
      uint64_t hi2 = avail[1] >> 2;
      lo &= lo2;
      hi &= hi2;
   } else if (width == 4) {
      uint64_t lo2 = (lo >> 2) | (hi << 62);
      uint64_t hi2 = hi >> 2;
      lo &= lo2;
      hi &= hi2;
   }

   uint64_t range0 = 0, range1 = 0;
   if (first < 64u) {
      unsigned e0 = MIN2(last, 63u);
      range0 = (~0ULL << first) & (~0ULL >> (63u - e0));
   }
   if (last >= 64u) {
      unsigned s1 = first > 64u ? first - 64u : 0u;
      unsigned e1 = last - 64u;
      range1 = (~0ULL << s1) & (~0ULL >> (63u - e1));
   }
   lo &= range0;
   hi &= range1;

   if (align == 2u) {
      uint64_t am = (first & 1u) ? 0xaaaaaaaaaaaaaaaaULL : 0x5555555555555555ULL;
      lo &= am;
      hi &= am;
   } else if (align == 4u) {
      uint64_t am = 0x1111111111111111ULL << (first & 3u);
      lo &= am;
      hi &= am;
   }

   out[0] = lo;
   out[1] = hi;
}

/* Search [first..last] (step `align`) for the lowest-cost unpinned `width`-GPR
 * window for `ssa` (using placement_cost + placement_floor). */
static unsigned
a9_choose_window(struct a9_ra_ctx *rctx, uint32_t ssa, unsigned width,
                 unsigned first, unsigned last, unsigned align,
                 unsigned extra_hint_reg, unsigned *moves_out)
{
   if (first > last) {
      if (moves_out)
         *moves_out = UINT_MAX;
      return UINT_MAX;
   }

   a9_cache_phi_prefs(rctx, ssa);
   const struct a9_placement_inv inv =
      a9_placement_inv_init(rctx, ssa, extra_hint_reg);
   uint64_t max_edge = 0, max_dead = 0, max_aff = 0;
   unsigned last_pref = UINT_MAX;
   for (unsigned i = 0; i < rctx->reg_prefs_count; ++i) {
      const struct a9_phi_reg_pref *p = &rctx->reg_prefs[i];
      max_edge = MAX2(max_edge, p->edge);
      max_dead = MAX2(max_dead, p->dead);
      max_aff = MAX2(max_aff, p->affinity);
      if (p->reg < AGX_APPLE9_GPR_COUNT &&
          (last_pref == UINT_MAX || p->reg > last_pref))
         last_pref = p->reg;
   }
   const struct a9_placement_cost floors = {
      .edge = rctx->edge_total - max_edge,
      .dead = rctx->dead_total - max_dead,
      .affinity = rctx->affinity_total - max_aff,
   };

   unsigned chosen = UINT_MAX;
   struct a9_placement_cost best = { .moves = UINT_MAX };

   if (width >= 1u && width <= 4u && last + width <= 128u &&
       (align == 1u || align == 2u || align == 4u)) {
      const uint64_t free_avail[2] = {
         ~(rctx->used_gprs[0] | rctx->pinned[0]),
         ~(rctx->used_gprs[1] | rctx->pinned[1]),
      };
      uint64_t cand_mask[2];
      a9_window_mask_128(free_avail, width, first, last, align, cand_mask);
      const bool any_free = (cand_mask[0] | cand_mask[1]) != 0;
      if (!any_free) {
         const uint64_t unpinned_avail[2] = {
            ~rctx->pinned[0],
            ~rctx->pinned[1],
         };
         a9_window_mask_128(unpinned_avail, width, first, last, align, cand_mask);
      }

      for (unsigned w = 0; w < 2u; ++w) {
         uint64_t bits = cand_mask[w];
         while (bits) {
            unsigned r = (w * 64u) + u_bit_scan64(&bits);
            if (chosen != UINT_MAX &&
                a9_placement_cheaper(
                   best, a9_placement_floor_fast(rctx, r, width, &floors,
                                                 last_pref, &inv))) {
               w = 2u;
               break;
            }

            struct a9_placement_cost cost =
               a9_placement_cost_fast(rctx, r, width, &inv);
            if (!any_free) {
               for (unsigned c = 0; c < width; ++c)
                  cost.moves += gpr_test(rctx->used_gprs, r + c) ? 1u : 0u;
            }

            if (chosen == UINT_MAX || a9_placement_cheaper(cost, best)) {
               best = cost;
               chosen = r;
            }
         }
      }
   } else {
      /* Moves rank first: check if any completely free unpinned window exists. */
      bool any_free = false;
      for (unsigned r = first; r <= last; r += align) {
         if (!gpr_test_range(rctx->pinned, r, width) &&
             !gpr_test_range(rctx->used_gprs, r, width)) {
            any_free = true;
            break;
         }
      }

      for (unsigned r = first; r <= last; r += align) {
         if (chosen != UINT_MAX &&
             a9_placement_cheaper(
                best, a9_placement_floor_fast(rctx, r, width, &floors,
                                              last_pref, &inv)))
            break;

         if (gpr_test_range(rctx->pinned, r, width))
            continue;

         bool occ = gpr_test_range(rctx->used_gprs, r, width);
         if (occ && (any_free || (chosen != UINT_MAX && best.moves == 0)))
            continue;

         struct a9_placement_cost cost =
            a9_placement_cost_fast(rctx, r, width, &inv);
         if (occ) {
            for (unsigned c = 0; c < width; ++c)
               cost.moves += gpr_test(rctx->used_gprs, r + c) ? 1u : 0u;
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

/* Vacate all occupied registers in [base .. base + width - 1] via acyclic SSA
 * VIR_MOVs right before `before`. */
static bool
a9_vacate_window(struct a9_ra_ctx *rctx, unsigned base, unsigned width,
                 struct agx_apple9_vir_instr *before)
{
   uint64_t forbid[2] = {0, 0};
   gpr_set_range(forbid, base, width);
   for (unsigned c = 0; c < width; ++c) {
      if (gpr_test(rctx->used_gprs, base + c)) {
         if (!a9_evict_register(rctx, base + c, forbid, before))
            return false;
      }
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
      if (w == 0 || w > 4 || s + w > nr_srcs) {
         rctx->error = "source tuple width exceeds instruction nr_srcs";
         return false;
      }
      struct a9_src s0_src = a9_src_at(ins, s);
      if (!a9_src_is_ssa(s0_src) ||
          apple9_ra_value_is_mem(rctx->spill, s0_src.value)) {
         s += w;
         continue;
      }
      uint32_t s0 = s0_src.value;

      struct a9_gpr_constraint c = a9_src_constraint(rctx->program, ins, s);

      if (w == 1) {
         /* Merge constraints across duplicate occurrences of the same value. */
         bool seen_earlier = false;
         for (unsigned t = 0; t < ins->nr_srcs; ) {
            unsigned tw = apple9_ra_source_width(ins, t);
            struct a9_src ts = a9_src_at(ins, t);
            if (tw == 1 && a9_src_is_ssa(ts) && ts.value == s0) {
               if (t < s)
                  seen_earlier = true;
               struct a9_gpr_constraint other =
                  a9_src_constraint(rctx->program, ins, t);
               c.max = MIN2(c.max, other.max);
            }
            t += tw;
         }
         if (seen_earlier) {
            s += 1;
            continue;
         }

         unsigned cur_r = rctx->phys[s0];
         assert(cur_r < AGX_APPLE9_GPR_COUNT);

         /* Check if already inside legal window. */
         if (cur_r <= c.max) {
            /* Pin if this operand has a nontrivial constraint so later
             * operands cannot evict it out of its legal bank. */
            if (c.max + 1u < rctx->bound)
               gpr_set(rctx->pinned, cur_r);
            s += 1;
            continue;
         }

         /* Relocate `s0` into a legal register inside [first..last] via a
          * fresh SSA VIR_MOV right before `ins`. */
         unsigned first, last;
         if (!a9_constraint_window(c, 1, rctx->reserved, rctx->bound, &first,
                                   &last)) {
            rctx->error = "source constraint has no aligned allocatable GPR";
            return false;
         }

         /* Pin `s0`'s current register while choosing/evicting so we don't
          * accidentally evict `s0` itself before reading it. */
         bool was_pinned = gpr_test(rctx->pinned, cur_r);
         gpr_set(rctx->pinned, cur_r);

         unsigned moves = 0;
         unsigned r_dst =
            a9_choose_window(rctx, s0, 1, first, last, 1, UINT_MAX, &moves);
         if (r_dst == UINT_MAX) {
            rctx->needs_spill_headroom = true;
            rctx->error = "instruction source constraints are unsatisfiable";
            return false;
         }

         if (moves > 0) {
            /* Check if a free GPR exists; if not and COPY_REG is reserved
             * and `s0` dies here, bridge via COPY_REG to swap cleanly. */
            uint64_t forbid[2] = {0, 0};
            gpr_set(forbid, r_dst);
            if (a9_find_free_eviction_gpr(rctx, forbid) != UINT_MAX) {
               if (!a9_vacate_window(rctx, r_dst, 1, ins))
                  return false;
            } else if (rctx->reserved >= 2 &&
                       agx_apple9_vir_src_killed(ins, s)) {
               /* 3-step SSA swap via COPY_REG (r1) when register file is 100%
                * full and source dies at `ins`:
                *   tmp (r1) <- victim (r_dst)
                *   v_reloc (r_dst) <- s0 (cur_r)
                *   victim_new (cur_r) <- tmp (r1)
                */
               uint32_t victim = rctx->reg_to_ssa[r_dst];
               uint32_t base_v = 0;
               if (!a9_ra_grow_values(rctx, 3, &base_v))
                  return false;
               uint32_t tmp_v = base_v + 0;
               uint32_t reloc_v = base_v + 1;
               uint32_t vic_new = base_v + 2;

               struct agx_apple9_block *saved = rctx->program->current_block;
               rctx->program->current_block = rctx->cur_block;
               uint32_t s1[1] = {victim}, s2[1] = {s0}, s3[1] = {tmp_v};
               bool e1 = agx_apple9_vir_emit_side_effect(
                  rctx->program, AGX_APPLE9_VIR_MOV, s1, 1, 0);
               struct agx_apple9_vir_instr *m1 =
                  e1 ? agx_apple9_block_last_instr(rctx->cur_block) : NULL;
               bool e2 = e1 && agx_apple9_vir_emit_side_effect(
                  rctx->program, AGX_APPLE9_VIR_MOV, s2, 1, 0);
               struct agx_apple9_vir_instr *m2 =
                  e2 ? agx_apple9_block_last_instr(rctx->cur_block) : NULL;
               bool e3 = e2 && agx_apple9_vir_emit_side_effect(
                  rctx->program, AGX_APPLE9_VIR_MOV, s3, 1, 0);
               struct agx_apple9_vir_instr *m3 =
                  e3 ? agx_apple9_block_last_instr(rctx->cur_block) : NULL;
               rctx->program->current_block = saved;
               if (!e3) {
                  rctx->error = "out of memory emitting COPY_REG swap bridge";
                  return false;
               }
               m1->dst = a9_dst_ssa(tmp_v, 1);
               m2->dst = a9_dst_ssa(reloc_v, 1);
               m3->dst = a9_dst_ssa(vic_new, 1);
               agx_apple9_vir_move_before(rctx->program, m1, ins);
               agx_apple9_vir_move_before(rctx->program, m2, ins);
               agx_apple9_vir_move_before(rctx->program, m3, ins);

               a9_assign_gpr_val(rctx, tmp_v, A9_COPY_REG);
               a9_assign_gpr_val(rctx, reloc_v, r_dst);
               a9_assign_gpr_val(rctx, vic_new, cur_r);

               uint32_t vic_orig = rctx->orig_ssa[victim];
               rctx->orig_ssa[vic_new] = vic_orig;
               if (unlikely(!a9_set_cur_ssa(rctx, vic_orig, vic_new)))
                  return false;
               rctx->any_split = true;

               rctx->reg_to_ssa[r_dst] = reloc_v;
               rctx->reg_to_ssa[cur_r] = vic_new;
               if (!was_pinned)
                  gpr_clear(rctx->pinned, cur_r);
               gpr_set(rctx->pinned, r_dst);

               for (unsigned t = 0; t < ins->nr_srcs; ++t) {
                  struct a9_src *tp = a9_src_ptr(ins, t);
                  if (!a9_src_is_ssa(*tp))
                     continue;
                  if (tp->value == s0) {
                     tp->value = reloc_v;
                     tp->kill = 1;
                  } else if (tp->value == victim) {
                     tp->value = vic_new;
                  }
               }
               s += 1;
               continue;
            } else {
               rctx->needs_spill_headroom = true;
               rctx->error = "no free GPR available to relocate constrained source";
               return false;
            }
         }

         if (!was_pinned)
            gpr_clear(rctx->pinned, cur_r);

         uint32_t reloc_v = 0;
         if (!a9_ra_grow_values(rctx, 1, &reloc_v))
            return false;

         struct agx_apple9_block *saved = rctx->program->current_block;
         rctx->program->current_block = rctx->cur_block;
         uint32_t msrc[1] = {s0};
         bool emitted = agx_apple9_vir_emit_side_effect(
            rctx->program, AGX_APPLE9_VIR_MOV, msrc, 1, 0);
         rctx->program->current_block = saved;
         if (!emitted) {
            rctx->error = "out of memory emitting source relocation VIR_MOV";
            return false;
         }
         struct agx_apple9_vir_instr *mov =
            agx_apple9_block_last_instr(rctx->cur_block);
         mov->dst = a9_dst_ssa(reloc_v, 1);
         agx_apple9_vir_move_before(rctx->program, mov, ins);

         bool was_killed = agx_apple9_vir_src_killed(ins, s);
         if (was_killed) {
            mov->srcs[0].kill = 1;
            if (rctx->reg_to_ssa[cur_r] == s0) {
               gpr_clear(rctx->used_gprs, cur_r);
               rctx->reg_to_ssa[cur_r] = AGX_APPLE9_VREG_INVALID;
            }
         }

         gpr_set(rctx->used_gprs, r_dst);
         gpr_set(rctx->pinned, r_dst);
         rctx->reg_to_ssa[r_dst] = reloc_v;
         a9_assign_gpr_val(rctx, reloc_v, r_dst);
         rctx->any_split = true;

         for (unsigned t = 0; t < ins->nr_srcs; ++t) {
            struct a9_src *tp = a9_src_ptr(ins, t);
            if (a9_src_is_ssa(*tp) && tp->value == s0) {
               tp->value = reloc_v;
               tp->kill = 1;
               tp->retain = 0;
            }
         }
         s += 1;
         continue;
      }

      /* Multi-word source tuple (width 2..4): verify contiguous & in-window. */
      unsigned base_r = rctx->phys[s0];
      bool ok_tuple =
         base_r < AGX_APPLE9_GPR_COUNT && base_r <= c.max &&
         base_r + w <= rctx->bound;
      for (unsigned k = 1; ok_tuple && k < w; ++k)
         ok_tuple &= (rctx->phys[a9_src_at(ins, s + k).value] == base_r + k);

      if (ok_tuple) {
         gpr_set_range(rctx->pinned, base_r, w);
         s += w;
         continue;
      }

      /* Re-collect into a legal contiguous window via VIR_COLLECT. */
      unsigned first, last;
      if (!a9_constraint_window(c, w, rctx->reserved, rctx->bound, &first,
                                &last)) {
         rctx->error = "multi-word source tuple has no legal GPR window";
         return false;
      }

      /* Pin all current source lanes while picking/vacating so they stay intact
       * for the VIR_COLLECT read. */
      uint64_t saved_pin[2] = {rctx->pinned[0], rctx->pinned[1]};
      for (unsigned k = 0; k < w; ++k)
         gpr_set(rctx->pinned, rctx->phys[a9_src_at(ins, s + k).value]);

      unsigned moves = 0;
      unsigned r_dst =
         a9_choose_window(rctx, s0, w, first, last, 1, UINT_MAX, &moves);
      if (r_dst == UINT_MAX) {
         /* Allow overlapping killed source lanes if no disjoint window fit. */
         rctx->pinned[0] = saved_pin[0];
         rctx->pinned[1] = saved_pin[1];
         r_dst = a9_choose_window(rctx, s0, w, first, last, 1, UINT_MAX,
                                  &moves);
      }
      if (r_dst == UINT_MAX) {
         rctx->needs_spill_headroom = true;
         rctx->error = "multi-word source tuple constraints are unsatisfiable";
         return false;
      }

      if (moves > 0) {
         /* Restore non-tuple pins so vacate can move non-pinned occupants. */
         rctx->pinned[0] = saved_pin[0];
         rctx->pinned[1] = saved_pin[1];
         if (!a9_vacate_window(rctx, r_dst, w, ins))
            return false;
      } else {
         rctx->pinned[0] = saved_pin[0];
         rctx->pinned[1] = saved_pin[1];
      }

      uint32_t tbase = 0;
      if (!a9_ra_grow_values(rctx, w, &tbase))
         return false;

      uint32_t csrcs[4];
      for (unsigned k = 0; k < w; ++k)
         csrcs[k] = a9_src_at(ins, s + k).value;

      struct agx_apple9_block *saved = rctx->program->current_block;
      rctx->program->current_block = rctx->cur_block;
      bool emitted = agx_apple9_vir_emit_side_effect(
         rctx->program, AGX_APPLE9_VIR_COLLECT, csrcs, w, 0);
      rctx->program->current_block = saved;
      if (!emitted) {
         rctx->error = "out of memory emitting tuple relocation VIR_COLLECT";
         return false;
      }
      struct agx_apple9_vir_instr *collect =
         agx_apple9_block_last_instr(rctx->cur_block);
      collect->dst = a9_dst_ssa(tbase, (uint8_t)w);
      agx_apple9_vir_move_before(rctx->program, collect, ins);

      for (unsigned k = 0; k < w; ++k) {
         unsigned dst_s = s + k;
         if (dst_s >= AGX_APPLE9_MAX_VIR_SRCS)
            break;
         if (agx_apple9_vir_src_killed(ins, dst_s)) {
            bool used_elsewhere = false;
            for (unsigned t = 0; t < nr_srcs; ++t) {
               struct a9_src ts = a9_src_at(ins, t);
               if ((t < s || t >= s + w) && a9_src_is_ssa(ts) &&
                   ts.value == csrcs[k])
                  used_elsewhere = true;
            }
            if (!used_elsewhere) {
               agx_apple9_vir_set_src_killed(collect, k, true);
               unsigned sr = rctx->phys[csrcs[k]];
               if (rctx->reg_to_ssa[sr] == csrcs[k]) {
                  gpr_clear(rctx->used_gprs, sr);
                  rctx->reg_to_ssa[sr] = AGX_APPLE9_VREG_INVALID;
               }
            }
         }
         struct a9_src *dsp = a9_src_ptr(ins, dst_s);
         dsp->value = tbase + k;
         dsp->kill = 1;
         dsp->retain = 0;
         gpr_set(rctx->used_gprs, r_dst + k);
         gpr_set(rctx->pinned, r_dst + k);
         rctx->reg_to_ssa[r_dst + k] = tbase + k;
         a9_assign_gpr_val(rctx, tbase + k, r_dst + k);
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
   struct a9_gpr_constraint dc = a9_dest_constraint(rctx->program, ins);

   unsigned first, last;
   if (!a9_constraint_window(dc, w, rctx->reserved, rctx->bound, &first, &last)) {
      rctx->error = "destination operand has no aligned allocatable GPR window";
      return false;
   }

   /* Build reusable mask for killed sources when allowed by the encoding. */
   uint64_t reusable[2] = {0, 0};
   unsigned extra_hint = UINT_MAX;

   if (ins->op == AGX_APPLE9_VIR_MOV && ins->nr_srcs >= 1 && w == 1 &&
       a9_src_is_ssa(ins->srcs[0]) &&
       !apple9_ra_value_is_mem(rctx->spill, ins->srcs[0].value)) {
      unsigned sr = rctx->phys[ins->srcs[0].value];
      if (ins->srcs[0].kill && sr >= first && sr <= last) {
         gpr_set(reusable, sr);
         extra_hint = sr;
      }
   } else if (ins->op == AGX_APPLE9_VIR_COLLECT) {
      /* VIR_COLLECT lowers via parallel copy: killed sources can be overlapped
       * by the destination tuple, and we prefer a base matching existing lanes! */
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(ins, s);
         if (!a9_src_is_ssa(src) ||
             apple9_ra_value_is_mem(rctx->spill, src.value))
            continue;
         if (src.kill)
            gpr_set(reusable, rctx->phys[src.value]);
      }
      /* Pick the base that maximizes already-in-place lanes. */
      unsigned best_matches = 0;
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         unsigned sr = rctx->phys[a9_src_at(ins, s).value];
         if (sr < s)
            continue;
         unsigned cand_base = sr - s;
         if (cand_base < first || cand_base > last)
            continue;
         unsigned matches = 0;
         for (unsigned k = 0; k < w; ++k)
            matches += (rctx->phys[a9_src_at(ins, k).value] == cand_base + k) ? 1u : 0u;
         if (matches > best_matches) {
            best_matches = matches;
            extra_hint = cand_base;
         }
      }
   } else if (dc.reuse_killed) {
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(ins, s);
         if (!a9_src_is_ssa(src) ||
             apple9_ra_value_is_mem(rctx->spill, src.value))
            continue;
         if (!src.kill || src.retain)
            continue;
         if (agx_apple9_instr_clobbers_src(ins, s))
            continue;
         unsigned sr = rctx->phys[src.value];
         if (w == 1) {
            if (sr >= first && sr <= last)
               gpr_set(reusable, sr);
         } else if (sr < AGX_APPLE9_GPR_COUNT) {
            gpr_set(reusable, sr);
         }
      }
   }

   /* Temporarily clear reusable GPRs from used_gprs & pinned while choosing. */
   uint64_t saved_pin[2] = {rctx->pinned[0], rctx->pinned[1]};
   rctx->used_gprs[0] &= ~reusable[0];
   rctx->used_gprs[1] &= ~reusable[1];
   rctx->pinned[0] &= ~reusable[0];
   rctx->pinned[1] &= ~reusable[1];

   /* 4-byte compact FFMA (pack_fma encode_fma4) requires 2-address reuse
    * (dst == src2/src1/src0, all < 64, distinct from the other two srcs).
    * Query collect affinity AFTER exposing reusable registers so Pass 2
    * sees freed killed registers; when no collect affinity exists, softly
    * hint the lowest-bank-conflict killed source. */
   if (dc.reuse_killed && w == 1 && ins->op == AGX_APPLE9_VIR_FMA &&
       ins->nr_srcs == 3 && !ins->saturate &&
       !a9_instr_has_inline_srcs(ins) && !a9_instr_has_src_mods(ins)) {
      rctx->affinity_ssa = UINT32_MAX;
      a9_cache_phi_prefs(rctx, ins->dst.value);
      if (rctx->affinity_reg == UINT_MAX) {
         unsigned r0 = rctx->phys[ins->srcs[0].value];
         unsigned r1 = rctx->phys[ins->srcs[1].value];
         unsigned r2 = rctx->phys[ins->srcs[2].value];
         if (r0 < 64u && r1 < 64u && r2 < 64u) {
            const unsigned order[3] = {2u, 1u, 0u};
            unsigned best_sr = UINT_MAX;
            unsigned best_bc = UINT_MAX;
            for (unsigned oi = 0; oi < 3; ++oi) {
               unsigned s = order[oi];
               unsigned sr = (s == 0) ? r0 : (s == 1 ? r1 : r2);
               unsigned o1 = (s == 0) ? r1 : r0;
               unsigned o2 = (s == 2) ? r1 : r2;
               if (sr == o1 || sr == o2 || !gpr_test(reusable, sr))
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
   unsigned chosen = a9_choose_window(rctx, ins->dst.value, w, first, last, 1,
                                      extra_hint, &moves);

   /* Restore reusable bits before eviction so non-reused killed sources stay
    * tracked until the post-instruction kill step. */
   rctx->used_gprs[0] |= reusable[0];
   rctx->used_gprs[1] |= reusable[1];
   rctx->pinned[0] = saved_pin[0];
   rctx->pinned[1] = saved_pin[1];

   if (chosen == UINT_MAX) {
      rctx->needs_spill_headroom = true;
      rctx->error = "could not find legal GPR window for instruction dest";
      return false;
   }

   /* Evict any non-reusable occupants in [chosen .. chosen + w - 1]. */
   if (moves > 0) {
      uint64_t forbid[2] = {0, 0};
      gpr_set_range(forbid, chosen, w);
      for (unsigned c = 0; c < w; ++c) {
         unsigned r = chosen + c;
         if (gpr_test(rctx->used_gprs, r) && !gpr_test(reusable, r)) {
            if (!a9_evict_register(rctx, r, forbid, ins))
               return false;
         }
      }
   }

   /* Mark any killed source whose GPR was taken over by the destination. */
   uint16_t reused = 0;
   for (unsigned s = 0; s < ins->nr_srcs && s < AGX_APPLE9_MAX_VIR_SRCS; ++s) {
      struct a9_src src = a9_src_at(ins, s);
      if (!a9_src_is_ssa(src) ||
          apple9_ra_value_is_mem(rctx->spill, src.value))
         continue;
      unsigned sr = rctx->phys[src.value];
      if (src.kill && gpr_test(reusable, sr) &&
          sr >= chosen && sr < chosen + w) {
         reused |= (uint16_t)BITFIELD_BIT(s);
      }
   }
   *reused_sources_out = reused;

   for (unsigned c = 0; c < w; ++c) {
      gpr_set(rctx->used_gprs, chosen + c);
      rctx->reg_to_ssa[chosen + c] = ins->dst.value + c;
      a9_assign_gpr_val(rctx, ins->dst.value + c, chosen + c);
   }
   return true;
}

/* =========================================================================
 * Loop-Header Backedge Split Repair (when a loop-invariant value is evicted)
 * ========================================================================= */

static bool
a9_splice_loop_header_phi(struct a9_ra_ctx *rctx,
                          struct agx_apple9_block *header, uint32_t orig_v)
{
   unsigned h_idx = header->cfg_index;
   /* Check if header already has a synthetic phi for orig_v. */
   util_dynarray_foreach(&rctx->block_synth_phis[h_idx], struct a9_synth_phi, sp) {
      if (sp->orig_v == orig_v)
         return true;
   }

   struct agx_apple9_vir_instr *phi = agx_apple9_vir_emit_phi_instr(
      rctx->program, header, header->num_cfg_preds);
   if (!phi) {
      rctx->error = "out of memory emitting loop-header split VIR_PHI";
      return false;
   }
   uint32_t phi_v = phi->dst.value;
   if (!apple9_ra_spill_state_ensure(rctx->spill, rctx->program->value_count) ||
       !a9_ra_ensure_val_cap(rctx, rctx->program->value_count))
      return false;

   /* Place phi at logical block entry (right after any ENTRY_REG / ELSE). */
   struct agx_apple9_vir_instr *first_non_prefix = NULL;
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(header);
        I; I = agx_apple9_instr_next(I)) {
      if (I == phi)
         continue;
      if (!a9_is_block_entry_prefix(I)) {
         first_non_prefix = I;
         break;
      }
   }
   if (first_non_prefix)
      agx_apple9_vir_move_before(rctx->program, phi, first_non_prefix);
   else
      agx_apple9_vir_move_to_block_start(rctx->program, phi, header);

   for (unsigned p = 0; p < header->num_cfg_preds; ++p) {
      struct agx_apple9_block *pred = header->cfg_preds[p];
      uint32_t pv = rctx->block_visited[pred->cfg_index]
                       ? a9_lookup_block_out(rctx, pred->cfg_index, orig_v)
                       : orig_v;
      *a9_src_ptr(phi, p) = a9_ssa(pv);
   }

   /* Assign the loop-header phi to the exact GPR `orig_v` already occupied. */
   a9_assign_gpr_val(rctx, phi_v, rctx->phys[orig_v]);
   rctx->orig_ssa[phi_v] = orig_v;

   struct a9_synth_phi *sp_slot =
      util_dynarray_grow(&rctx->block_synth_phis[h_idx], struct a9_synth_phi, 1);
   if (unlikely(!sp_slot)) {
      rctx->error = "out of memory recording synthetic loop phi";
      return false;
   }
   *sp_slot = (struct a9_synth_phi){orig_v, phi};

   /* Rewrite uses of `orig_v` inside visited blocks in the loop span
    * [h_idx .. max_backedge_idx] to `phi_v` (stopping after any split def). */
   unsigned loop_end = h_idx;
   for (unsigned p = 0; p < header->num_cfg_preds; ++p)
      loop_end = MAX2(loop_end, header->cfg_preds[p]->cfg_index);

   for (unsigned b = h_idx; b <= loop_end; ++b) {
      if (!rctx->block_visited[b])
         continue;
      struct agx_apple9_block *blk = rctx->cfg_blocks[b];
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk);
           I; I = agx_apple9_instr_next(I)) {
         if (I == phi)
            continue;
         if (I->op == AGX_APPLE9_VIR_PHI) {
            for (unsigned p = 0; p < agx_apple9_vir_nr_srcs(I); ++p) {
               unsigned p_idx = blk->cfg_preds[p]->cfg_index;
               struct a9_src *sp = a9_src_ptr(I, p);
               if (p_idx >= h_idx && p_idx <= loop_end &&
                   a9_src_is_ssa(*sp) && sp->value == orig_v)
                  sp->value = phi_v;
            }
            continue;
         }
         unsigned ns = agx_apple9_vir_nr_srcs(I);
         for (unsigned s = 0; s < ns; ++s) {
            struct a9_src *sp = a9_src_ptr(I, s);
            if (a9_src_is_ssa(*sp) && sp->value == orig_v)
               sp->value = phi_v;
         }
      }
      /* Record the spliced loop-header phi on visited loop blocks exiting with
       * `orig_v` live-out so downstream merge blocks outside the loop see
       * `phi_v` instead of stale `orig_v`. */
      if (u_sparse_bitset_test(&rctx->liveness->live_out[b], orig_v) &&
          a9_lookup_block_out(rctx, b, orig_v) == orig_v) {
         struct a9_split_entry *se_slot = util_dynarray_grow(
            &rctx->block_splits_out[b], struct a9_split_entry, 1);
         if (unlikely(!se_slot)) {
            rctx->error = "out of memory recording loop exit split";
            return false;
         }
         *se_slot = (struct a9_split_entry){orig_v, phi_v};
      }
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
a9_retire_async_for_instr(struct a9_ra_ctx *rctx,
                          const struct agx_apple9_vir_instr *ins)
{
   bool changed = false;
   if (ins->op == AGX_APPLE9_VIR_WAIT ||
       ins->op == AGX_APPLE9_VIR_DEVICE_FENCE ||
       ins->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER ||
       apple9_ra_after_logical_end(ins)) {
      for (unsigned i = 0; i < ARRAY_SIZE(rctx->async_pending); ++i) {
         if (rctx->async_pending[i].active) {
            rctx->async_pending[i].active = false;
            changed = true;
         }
      }
   } else {
      unsigned ns = agx_apple9_vir_nr_srcs(ins);
      for (unsigned s = 0; s < ns; ++s) {
         uint32_t sv = agx_apple9_vir_src(ins, s);
         if (sv >= rctx->val_cap ||
             apple9_ra_value_is_mem(rctx->spill, sv))
            continue;
         unsigned sr = rctx->phys[sv];
         if (sr >= AGX_APPLE9_GPR_COUNT)
            continue;
         for (unsigned i = 0; i < ARRAY_SIZE(rctx->async_pending); ++i) {
            if (rctx->async_pending[i].active &&
                gpr_test(rctx->async_pending[i].live, sr)) {
               rctx->async_pending[i].active = false;
               changed = true;
            }
         }
      }
   }
   if (changed)
      a9_recompute_async_dead(rctx);
}

/* =========================================================================
 * Per-Block Dominance-Order Assignment
 * ========================================================================= */

struct a9_blk_use_node {
   struct agx_apple9_vir_instr *ins;
   uint32_t pos;
   uint32_t next;
};

struct a9_blk_split_rec {
   uint32_t pos;
   uint32_t base;
   uint8_t comps;
};

struct a9_blk_collect_index {
   struct a9_blk_use_node *use_nodes;
   unsigned use_count;
   unsigned use_cap;
   struct a9_blk_use_node *kill_nodes;
   unsigned kill_count;
   unsigned kill_cap;
   struct a9_blk_split_rec *splits;
   unsigned split_count;
   uint32_t *collect_pos;
   unsigned collect_count;
   unsigned collect_cursor;
   uint32_t *touched_use_vars;
   unsigned touched_use_count;
   uint32_t *touched_kill_vars;
   unsigned touched_kill_count;
   void *ctx;
};

static inline bool
a9_is_bypassable_collect(const struct a9_ra_ctx *rctx,
                         const struct agx_apple9_vir_instr *ins)
{
   return ins->op == AGX_APPLE9_VIR_COLLECT &&
          a9_dst_is_ssa(ins->dst) &&
          ins->dst.comps >= 2 && ins->dst.comps <= 4 &&
          ins->nr_srcs == ins->dst.comps;
}

static inline bool
a9_blk_collect_index_add_kill(struct a9_ra_ctx *rctx,
                              struct a9_blk_collect_index *cidx,
                              uint32_t orig_v,
                              struct agx_apple9_vir_instr *ins, uint32_t pos)
{
   if (orig_v >= rctx->orig_vcount)
      return true;
   uint32_t tail = rctx->blk_kill_tail[orig_v];
   if (tail != UINT32_MAX && cidx->kill_nodes[tail].ins == ins)
      return true;
   if (cidx->kill_count >= cidx->kill_cap) {
      rctx->error = "per-block VIR_COLLECT kill index overflow";
      return false;
   }
   uint32_t id = cidx->kill_count++;
   cidx->kill_nodes[id].ins = ins;
   cidx->kill_nodes[id].pos = pos;
   cidx->kill_nodes[id].next = UINT32_MAX;
   if (tail != UINT32_MAX) {
      cidx->kill_nodes[tail].next = id;
   } else {
      rctx->blk_kill_head[orig_v] = id;
      cidx->touched_kill_vars[cidx->touched_kill_count++] = orig_v;
   }
   rctx->blk_kill_tail[orig_v] = id;
   return true;
}

static void
a9_blk_collect_index_finish(struct a9_ra_ctx *rctx,
                            struct a9_blk_collect_index *cidx)
{
   if (!cidx->ctx)
      return;
   for (unsigned i = 0; i < cidx->touched_use_count; ++i) {
      uint32_t v = cidx->touched_use_vars[i];
      rctx->blk_use_head[v] = UINT32_MAX;
      rctx->blk_use_tail[v] = UINT32_MAX;
   }
   for (unsigned i = 0; i < cidx->touched_kill_count; ++i) {
      uint32_t v = cidx->touched_kill_vars[i];
      rctx->blk_kill_head[v] = UINT32_MAX;
      rctx->blk_kill_tail[v] = UINT32_MAX;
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

   uint64_t collect_count = 0;
   uint64_t total_srcs = 0;
   uint64_t total_kills = 0;
   uint64_t split_count = 0;
   uint64_t instr_count = 0;
   for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(block);
        ins; ins = agx_apple9_instr_next(ins)) {
      instr_count++;
      if (ins->op == AGX_APPLE9_VIR_PHI)
         continue;
      if (a9_is_bypassable_collect(rctx, ins))
         collect_count++;
      unsigned ns = agx_apple9_vir_nr_srcs(ins);
      total_srcs += ns;
      for (unsigned s = 0; s < ns && s < AGX_APPLE9_MAX_VIR_SRCS; ++s) {
         if (a9_src_at(ins, s).kill)
            total_kills++;
      }
      if (ins->op == AGX_APPLE9_VIR_SPLIT && ns >= 1)
         split_count++;
   }

   if (collect_count == 0)
      return true;

   uint64_t use_cap64 = MAX2(total_srcs, (uint64_t)1);
   uint64_t kill_cap64 = MAX2(total_kills + collect_count * 4ull, (uint64_t)1);
   if (instr_count >= UINT32_MAX || use_cap64 >= UINT32_MAX ||
       kill_cap64 >= UINT32_MAX || collect_count >= UINT32_MAX ||
       split_count >= UINT32_MAX) {
      rctx->error = "per-block VIR_COLLECT index count overflow";
      return false;
   }

   const unsigned ov = MAX2(rctx->orig_vcount, 1u);
   if (!rctx->blk_use_head) {
      rctx->blk_use_head = ralloc_array(rctx->memctx, uint32_t, ov);
      rctx->blk_use_tail = ralloc_array(rctx->memctx, uint32_t, ov);
      rctx->blk_kill_head = ralloc_array(rctx->memctx, uint32_t, ov);
      rctx->blk_kill_tail = ralloc_array(rctx->memctx, uint32_t, ov);
      if (!rctx->blk_use_head || !rctx->blk_use_tail ||
          !rctx->blk_kill_head || !rctx->blk_kill_tail) {
         rctx->error = "out of memory allocating VIR_COLLECT index";
         return false;
      }
      memset(rctx->blk_use_head, 0xff, ov * sizeof(uint32_t));
      memset(rctx->blk_use_tail, 0xff, ov * sizeof(uint32_t));
      memset(rctx->blk_kill_head, 0xff, ov * sizeof(uint32_t));
      memset(rctx->blk_kill_tail, 0xff, ov * sizeof(uint32_t));
   }

   cidx->ctx = ralloc_context(rctx->memctx);
   if (!cidx->ctx) {
      rctx->error = "out of memory building block collect index";
      return false;
   }
   cidx->use_cap = (unsigned)use_cap64;
   cidx->kill_cap = (unsigned)kill_cap64;
   cidx->collect_count = (unsigned)collect_count;
   cidx->split_count = (unsigned)split_count;
   if (cidx->ctx) {
      cidx->use_nodes =
         ralloc_array(cidx->ctx, struct a9_blk_use_node, cidx->use_cap);
      cidx->kill_nodes =
         ralloc_array(cidx->ctx, struct a9_blk_use_node, cidx->kill_cap);
      cidx->splits =
         ralloc_array(cidx->ctx, struct a9_blk_split_rec,
                      MAX2(cidx->split_count, 1u));
      cidx->collect_pos =
         ralloc_array(cidx->ctx, uint32_t, cidx->collect_count);
      cidx->touched_use_vars =
         ralloc_array(cidx->ctx, uint32_t, cidx->use_cap);
      cidx->touched_kill_vars =
         ralloc_array(cidx->ctx, uint32_t, cidx->kill_cap);
   }
   if (!cidx->ctx || !cidx->use_nodes || !cidx->kill_nodes || !cidx->splits ||
       !cidx->collect_pos || !cidx->touched_use_vars ||
       !cidx->touched_kill_vars) {
      ralloc_free(cidx->ctx);
      memset(cidx, 0, sizeof(*cidx));
      rctx->error = "out of memory allocating per-block VIR_COLLECT index";
      return false;
   }

   unsigned ci = 0;
   unsigned si = 0;
   uint32_t pos = 0;
   for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(block);
        ins; ins = agx_apple9_instr_next(ins), ++pos) {
      if (ins->op == AGX_APPLE9_VIR_PHI)
         continue;
      if (a9_is_bypassable_collect(rctx, ins))
         cidx->collect_pos[ci++] = pos;

      unsigned ns = agx_apple9_vir_nr_srcs(ins);
      if (ins->op == AGX_APPLE9_VIR_SPLIT && ns >= 1) {
         cidx->splits[si].pos = pos;
         cidx->splits[si].base = agx_apple9_vir_src(ins, 0);
         cidx->splits[si].comps = ins->dst.comps;
         si++;
      }

      for (unsigned s = 0; s < ns; ++s) {
         uint32_t v = agx_apple9_vir_src(ins, s);
         if (v >= rctx->orig_vcount)
            continue;
         uint32_t utail = rctx->blk_use_tail[v];
         if (utail == UINT32_MAX || cidx->use_nodes[utail].ins != ins) {
            if (cidx->use_count >= cidx->use_cap) {
               a9_blk_collect_index_finish(rctx, cidx);
               rctx->error = "per-block VIR_COLLECT use index overflow";
               return false;
            }
            uint32_t id = cidx->use_count++;
            cidx->use_nodes[id].ins = ins;
            cidx->use_nodes[id].pos = pos;
            cidx->use_nodes[id].next = UINT32_MAX;
            if (utail != UINT32_MAX) {
               cidx->use_nodes[utail].next = id;
            } else {
               rctx->blk_use_head[v] = id;
               cidx->touched_use_vars[cidx->touched_use_count++] = v;
            }
            rctx->blk_use_tail[v] = id;
         }
         if (s < AGX_APPLE9_MAX_VIR_SRCS && agx_apple9_vir_src_killed(ins, s)) {
            if (!a9_blk_collect_index_add_kill(rctx, cidx, v, ins, pos)) {
               a9_blk_collect_index_finish(rctx, cidx);
               return false;
            }
         }
      }
   }
   assert(ci == cidx->collect_count);
   assert(si == cidx->split_count);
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

   /* Reset sparse active_splits from previous block. */
   util_dynarray_foreach(&rctx->active_splits, uint32_t, orig_vp) {
      rctx->cur_ssa[*orig_vp] = *orig_vp;
   }
   util_dynarray_clear(&rctx->active_splits);
   bool saw_abi_return = false;

   /* Reserve live-in GPRs from predecessors (reconciling any split live ranges
    * with a synthetic canonical VIR_PHI when predecessors disagree). */
   if (block->num_cfg_preds > 0) {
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

      U_SPARSE_BITSET_FOREACH_SET(&rctx->liveness->live_in[bi], v) {
         if (v >= rctx->orig_vcount || !BITSET_TEST(rctx->visited, v) ||
             apple9_ra_value_is_mem(rctx->spill, v))
            continue;

         uint32_t use_v = v;
         if (any_pred_split) {
            if (block->num_cfg_preds == 1) {
               use_v = a9_lookup_block_out(rctx, block->cfg_preds[0]->cfg_index,
                                           v);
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
                  if (first_v == UINT32_MAX)
                     first_v = pv;
                  else if (pv != first_v)
                     disagree = true;
               }
               if (!disagree && first_v != UINT32_MAX) {
                  use_v = first_v;
               } else if (first_v != UINT32_MAX &&
                          (disagree && (first_v != v || !block->loop_header))) {
                  /* Emit a synthetic join phi at block entry to unify split
                   * predecessors cleanly in SSA. */
                  struct agx_apple9_vir_instr *phi =
                     agx_apple9_vir_emit_phi_instr(rctx->program, block,
                                                   block->num_cfg_preds);
                  if (!phi ||
                      !apple9_ra_spill_state_ensure(rctx->spill,
                                                    rctx->program->value_count) ||
                      !a9_ra_ensure_val_cap(rctx, rctx->program->value_count))
                     return false;
                  uint32_t phi_v = phi->dst.value;

                  struct agx_apple9_vir_instr *anchor = NULL;
                  for (struct agx_apple9_vir_instr *I =
                          agx_apple9_block_first_instr(block);
                       I; I = agx_apple9_instr_next(I)) {
                     if (I != phi && !a9_is_block_entry_prefix(I)) {
                        anchor = I;
                        break;
                     }
                  }
                  if (anchor)
                     agx_apple9_vir_move_before(rctx->program, phi, anchor);
                  else
                     agx_apple9_vir_move_to_block_start(rctx->program, phi,
                                                        block);

                  for (unsigned p = 0; p < block->num_cfg_preds; ++p) {
                     unsigned pi = block->cfg_preds[p]->cfg_index;
                     uint32_t pv = rctx->block_visited[pi]
                                      ? a9_lookup_block_out(rctx, pi, v)
                                      : v;
                     *a9_src_ptr(phi, p) = a9_ssa(pv);
                  }
                  unsigned phi_r = rctx->phys[first_v];
                  if (gpr_test(rctx->used_gprs, phi_r)) {
                     unsigned pmoves = 0;
                     unsigned free_r = a9_choose_window(
                        rctx, phi_v, 1, rctx->reserved, rctx->bound - 1u, 1,
                        UINT_MAX, &pmoves);
                     if (free_r == UINT_MAX || pmoves > 0) {
                        rctx->error = "no free GPR for synthetic join phi";
                        return false;
                     }
                     phi_r = free_r;
                  }
                  a9_assign_gpr_val(rctx, phi_v, phi_r);
                  rctx->orig_ssa[phi_v] = v;
                  struct a9_synth_phi *sp_slot = util_dynarray_grow(
                     &rctx->block_synth_phis[bi], struct a9_synth_phi, 1);
                  if (unlikely(!sp_slot)) {
                     rctx->error = "out of memory recording synthetic join phi";
                     return false;
                  }
                  *sp_slot = (struct a9_synth_phi){v, phi};
                  use_v = phi_v;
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
   }

   /* Step 1: Assign all leading VIR_PHI destinations simultaneously. */
   struct util_dynarray dead_phis;
   util_dynarray_init(&dead_phis, rctx->memctx);

   for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(block);
        ins; ins = agx_apple9_instr_next(ins)) {
      if (a9_is_block_entry_prefix(ins))
         continue;
      if (ins->op != AGX_APPLE9_VIR_PHI)
         break;

      if (!a9_dst_is_ssa(ins->dst))
         continue;
      uint32_t dv = ins->dst.value;
      if (apple9_ra_value_is_mem(rctx->spill, dv)) {
         BITSET_SET(rctx->visited, dv);
         continue;
      }
      /* Skip synthetic phis already assigned in reserve_live_in above. */
      if (BITSET_TEST(rctx->visited, dv))
         continue;

      rctx->cur_instr = ins;
      unsigned moves = 0;
      unsigned chosen = a9_choose_window(rctx, dv, 1, rctx->reserved,
                                         rctx->bound - 1u, 1, UINT_MAX, &moves);
      if (chosen == UINT_MAX || moves > 0) {
         rctx->needs_spill_headroom = true;
         rctx->error = "no free GPR available for VIR_PHI destination";
         return false;
      }

      gpr_set(rctx->used_gprs, chosen);
      rctx->reg_to_ssa[chosen] = dv;
      a9_assign_gpr_val(rctx, dv, chosen);

      if (!u_sparse_bitset_test(&rctx->liveness->live_in[bi], dv)) {
         uint32_t *dp_slot = util_dynarray_grow(&dead_phis, uint32_t, 1);
         if (unlikely(!dp_slot)) {
            rctx->error = "out of memory recording dead VIR_PHI";
            return false;
         }
         *dp_slot = dv;
      }
   }

   /* Release GPRs of dead phis immediately after the parallel phi bundle. */
   util_dynarray_foreach(&dead_phis, uint32_t, dvp) {
      unsigned r = rctx->phys[*dvp];
      if (r < AGX_APPLE9_GPR_COUNT && rctx->reg_to_ssa[r] == *dvp) {
         gpr_clear(rctx->used_gprs, r);
         rctx->reg_to_ssa[r] = AGX_APPLE9_VREG_INVALID;
      }
   }

   /* Step 2: Walk all non-PHI instructions in program order. */
   struct a9_blk_collect_index cidx;
   if (!a9_blk_collect_index_build(rctx, block, &cidx))
      return false;

   bool step2_ok = true;
   bool vacated_reserved = (bi != 0 || rctx->reserved == 0);
   for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(block),
        *next_ins = ins ? agx_apple9_instr_next(ins) : NULL;
        ins;
        ins = next_ins, next_ins = ins ? agx_apple9_instr_next(ins) : NULL) {
      if (ins->op == AGX_APPLE9_VIR_PHI)
         continue;

      rctx->cur_instr = ins;
      rctx->pinned[0] = rctx->pinned[1] = 0;

      /* Handle VIR_ENTRY_REG directly (preloaded physical GPR). */
      if (ins->op == AGX_APPLE9_VIR_ENTRY_REG) {
         unsigned r = ins->immediate;
         if (r >= AGX_APPLE9_GPR_COUNT) {
            rctx->error = "ENTRY_REG physical GPR out of range";
            step2_ok = false;
            break;
         }
         a9_assign_gpr_val(rctx, ins->dst.value, r);
         if (!(ins->dst.dead_mask & 1u)) {
            gpr_set(rctx->used_gprs, r);
            rctx->reg_to_ssa[r] = ins->dst.value;
         }
         continue;
      }

      /* Once all ENTRY_REG preloads in the entry block are registered, vacate
       * any live ABI/fixed inputs occupying the reserved scratch prefix
       * [0 .. reserved - 1] so later spill/fill/high-imm/pcopy lowering can
       * never clobber a live input. */
      if (!vacated_reserved) {
         vacated_reserved = true;
         uint64_t empty_forbid[2] = {0, 0};
         for (unsigned r = 0; r < rctx->reserved && r < AGX_APPLE9_GPR_COUNT;
              ++r) {
            if (gpr_test(rctx->used_gprs, r) &&
                rctx->reg_to_ssa[r] != AGX_APPLE9_VREG_INVALID) {
               if (!a9_evict_register(rctx, r, empty_forbid, ins)) {
                  step2_ok = false;
                  break;
               }
               gpr_set(rctx->used_gprs, r);
            }
         }
         if (!step2_ok)
            break;
      }

      /* Rewrite source references through active split mapping.
       * VIR_SPLIT resolves each lane (orig_base + c) explicitly below so an
       * eviction of lane 0 or any non-base lane never aliases a stale GPR. */
      if (ins->op == AGX_APPLE9_VIR_ABI_RETURN)
         saw_abi_return = true;
      if (ins->op != AGX_APPLE9_VIR_SPLIT &&
          util_dynarray_num_elements(&rctx->active_splits, uint32_t) > 0) {
         unsigned ns = agx_apple9_vir_nr_srcs(ins);
         for (unsigned s = 0; s < ns; ++s) {
            struct a9_src *sp = a9_src_ptr(ins, s);
            if (!a9_src_is_ssa(*sp))
               continue;
            uint32_t mapped = a9_resolve_cur(rctx, sp->value);
            if (mapped != sp->value)
               sp->value = mapped;
         }
         if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
            for (unsigned k = 0; k < rctx->program->live_out_count; ++k)
               rctx->program->live_out[k] =
                  a9_resolve_cur(rctx, rctx->program->live_out[k]);
         }
      }

      /* Handle VIR_SPLIT (zero-copy coalescing when source tuple dies). */
      if (ins->op == AGX_APPLE9_VIR_SPLIT) {
         unsigned comps = ins->dst.comps;
         assert(comps <= 8u && comps <= AGX_APPLE9_MAX_VIR_SRCS);
         uint32_t orig_s0 = agx_apple9_vir_src(ins, 0);
         uint32_t lane_ssa[8];
         bool any_evicted = false;
         for (unsigned c = 0; c < comps; ++c) {
            lane_ssa[c] = a9_resolve_cur(rctx, orig_s0 + c);
            if (lane_ssa[c] != orig_s0 + c)
               any_evicted = true;
         }
         const bool split_kill0 = ins->nr_srcs > 0 && a9_src_at(ins, 0).kill;
         const bool split_retain0 = ins->nr_srcs > 0 && a9_src_at(ins, 0).retain;
         if (any_evicted) {
            if (!agx_apple9_vir_alloc_srcs(ins, comps)) {
               rctx->error = "out of memory expanding VIR_SPLIT sources";
               step2_ok = false;
               break;
            }
            for (unsigned c = 0; c < comps; ++c)
               *a9_src_ptr(ins, c) = a9_ssa(lane_ssa[c]);
            if (comps > 0) {
               a9_src_ptr(ins, 0)->kill = split_kill0 ? 1u : 0u;
               a9_src_ptr(ins, 0)->retain = split_retain0 ? 1u : 0u;
            }
         }
         if (split_kill0 && !split_retain0) {
            for (unsigned c = 0; c < comps; ++c) {
               uint32_t sv = lane_ssa[c];
               unsigned sr = rctx->phys[sv];
               if (rctx->reg_to_ssa[sr] == sv) {
                  gpr_clear(rctx->used_gprs, sr);
                  rctx->reg_to_ssa[sr] = AGX_APPLE9_VREG_INVALID;
               }
               a9_assign_gpr_val(rctx, ins->dst.value + c, sr);
               if (!(ins->dst.dead_mask & (1u << c))) {
                  gpr_set(rctx->used_gprs, sr);
                  rctx->reg_to_ssa[sr] = ins->dst.value + c;
               }
            }
         } else {
            uint64_t saved_pinned[2] = {rctx->pinned[0], rctx->pinned[1]};
            for (unsigned c = 0; c < comps; ++c) {
               if (ins->dst.dead_mask & (1u << c))
                  continue;
               unsigned sr = rctx->phys[lane_ssa[c]];
               if (sr < AGX_APPLE9_GPR_COUNT)
                  gpr_set(rctx->pinned, sr);
            }
            for (unsigned c = 0; c < comps; ++c) {
               if (ins->dst.dead_mask & (1u << c)) {
                  a9_assign_gpr_val(rctx, ins->dst.value + c, rctx->phys[lane_ssa[c]]);
                  continue;
               }
               unsigned moves = 0;
               unsigned chosen = a9_choose_window(
                  rctx, ins->dst.value + c, 1, rctx->reserved, rctx->bound - 1u, 1,
                  UINT_MAX, &moves);
               if (chosen == UINT_MAX) {
                  rctx->pinned[0] = saved_pinned[0];
                  rctx->pinned[1] = saved_pinned[1];
                  rctx->needs_spill_headroom = true;
                  rctx->error = "no free GPR for live VIR_SPLIT lane";
                  step2_ok = false;
                  break;
               }
               if (moves > 0 && !a9_vacate_window(rctx, chosen, 1, ins)) {
                  rctx->pinned[0] = saved_pinned[0];
                  rctx->pinned[1] = saved_pinned[1];
                  step2_ok = false;
                  break;
               }
               gpr_set(rctx->used_gprs, chosen);
               gpr_set(rctx->pinned, chosen);
               rctx->reg_to_ssa[chosen] = ins->dst.value + c;
               a9_assign_gpr_val(rctx, ins->dst.value + c, chosen);
            }
            rctx->pinned[0] = saved_pinned[0];
            rctx->pinned[1] = saved_pinned[1];
            if (!step2_ok)
               break;
         }
         continue;
      }

      /* Handle VIR_COLLECT zero-copy bypass when all source lanes already
       * occupy consecutive GPRs in a legal window and the tuple stays local
       * to this block. */
      if (a9_is_bypassable_collect(rctx, ins)) {
         assert(cidx.collect_cursor < cidx.collect_count);
         const uint32_t cur_pos = cidx.collect_pos[cidx.collect_cursor++];
         unsigned w = ins->dst.comps;
         bool can_bypass = true;
         unsigned base_r = AGX_APPLE9_PHYS_INVALID;
         for (unsigned k = 0; k < w && can_bypass; ++k) {
            uint32_t sv = a9_src_at(ins, k).value;
            uint32_t dv = ins->dst.value + k;
            if (!a9_src_is_ssa(a9_src_at(ins, k)) ||
                apple9_ra_value_is_mem(rctx->spill, sv) ||
                rctx->phys[sv] >= AGX_APPLE9_GPR_COUNT ||
                rctx->reg_to_ssa[rctx->phys[sv]] != sv ||
                u_sparse_bitset_test(&rctx->liveness->live_out[bi], dv)) {
               can_bypass = false;
               break;
            }
            if (k == 0)
               base_r = rctx->phys[sv];
            else if (rctx->phys[sv] != base_r + k)
               can_bypass = false;
         }
         for (unsigned lo = 0; lo < rctx->program->live_out_count && can_bypass;
              ++lo) {
            uint32_t lov = rctx->program->live_out[lo];
            if (lov >= ins->dst.value && lov < ins->dst.value + w)
               can_bypass = false;
         }
         if (can_bypass && base_r + w <= rctx->bound) {
            /* Ensure no later VIR_SPLIT reads a source tuple lane of this
             * collect, and no consumer of the collected tuple splits, returns,
             * or clobbers it. */
            for (unsigned si = 0; si < cidx.split_count && can_bypass; ++si) {
               const struct a9_blk_split_rec *sp = &cidx.splits[si];
               if (sp->pos <= cur_pos)
                  continue;
               for (unsigned k = 0; k < w; ++k) {
                  uint32_t orig_sv = rctx->orig_ssa[a9_src_at(ins, k).value];
                  if (orig_sv >= sp->base && orig_sv < sp->base + sp->comps) {
                     can_bypass = false;
                     break;
                  }
               }
            }
            for (unsigned k = 0; k < w && can_bypass; ++k) {
               uint32_t dv = ins->dst.value + k;
               if (dv >= rctx->orig_vcount)
                  continue;
               for (uint32_t id = rctx->blk_use_head[dv];
                    id != UINT32_MAX && can_bypass;
                    id = cidx.use_nodes[id].next) {
                  if (cidx.use_nodes[id].pos <= cur_pos)
                     continue;
                  struct agx_apple9_vir_instr *u = cidx.use_nodes[id].ins;
                  if (u->op == AGX_APPLE9_VIR_SPLIT ||
                      u->op == AGX_APPLE9_VIR_ABI_RETURN) {
                     can_bypass = false;
                     break;
                  }
                  unsigned uns = agx_apple9_vir_nr_srcs(u);
                  for (unsigned s = 0; s < uns && can_bypass; ) {
                     unsigned sw = apple9_ra_source_width(u, s);
                     if (agx_apple9_instr_clobbers_src(u, s)) {
                        for (unsigned c = 0; c < sw && s + c < uns; ++c) {
                           uint32_t usv = agx_apple9_vir_src(u, s + c);
                           if (usv >= ins->dst.value && usv < ins->dst.value + w) {
                              can_bypass = false;
                              break;
                           }
                        }
                     }
                     s += sw;
                  }
               }
            }
         } else {
            can_bypass = false;
         }

         if (can_bypass) {
            for (unsigned k = 0; k < w; ++k) {
               uint32_t sv = a9_src_at(ins, k).value;
               uint32_t orig_sv = rctx->orig_ssa[sv];
               uint32_t repl_sv =
                  (orig_sv < rctx->orig_vcount &&
                   a9_resolve_cur(rctx, orig_sv) == sv) ? orig_sv : sv;
               uint32_t dv = ins->dst.value + k;
               bool src_killed_here = agx_apple9_vir_src_killed(ins, k);
               struct agx_apple9_vir_instr *orig_kill_ins = NULL;
               uint32_t orig_kill_pos = 0;
               struct agx_apple9_vir_instr *last_dest_use = NULL;
               uint32_t last_dest_pos = 0;
               bool seen_orig_kill_before_last_dest = false;

               if (dv < rctx->orig_vcount) {
                  for (uint32_t id = rctx->blk_use_head[dv]; id != UINT32_MAX;
                       id = cidx.use_nodes[id].next) {
                     uint32_t upos = cidx.use_nodes[id].pos;
                     if (upos <= cur_pos)
                        continue;
                     struct agx_apple9_vir_instr *u = cidx.use_nodes[id].ins;
                     unsigned uns = agx_apple9_vir_nr_srcs(u);
                     for (unsigned s = 0; s < uns && s < AGX_APPLE9_MAX_VIR_SRCS;
                          ++s) {
                        if (agx_apple9_vir_src(u, s) == dv) {
                           last_dest_use = u;
                           last_dest_pos = upos;
                           break;
                        }
                     }
                  }
               }

               if (orig_sv < rctx->orig_vcount) {
                  for (uint32_t id = rctx->blk_kill_head[orig_sv];
                       id != UINT32_MAX; id = cidx.kill_nodes[id].next) {
                     uint32_t kpos = cidx.kill_nodes[id].pos;
                     if (kpos <= cur_pos)
                        continue;
                     struct agx_apple9_vir_instr *ku = cidx.kill_nodes[id].ins;
                     unsigned uns = agx_apple9_vir_nr_srcs(ku);
                     bool ku_has_kill = false;
                     for (unsigned s = 0; s < uns && s < AGX_APPLE9_MAX_VIR_SRCS;
                          ++s) {
                        if (a9_resolve_cur(rctx, agx_apple9_vir_src(ku, s)) == sv &&
                            agx_apple9_vir_src_killed(ku, s)) {
                           ku_has_kill = true;
                           break;
                        }
                     }
                     if (ku_has_kill) {
                        if (!orig_kill_ins || kpos >= orig_kill_pos) {
                           orig_kill_ins = ku;
                           orig_kill_pos = kpos;
                        }
                        if (last_dest_use && kpos <= last_dest_pos)
                           seen_orig_kill_before_last_dest = true;
                     }
                  }
               }

               bool transfer_kill_to_last_dest =
                  src_killed_here || seen_orig_kill_before_last_dest;
               if (!src_killed_here && seen_orig_kill_before_last_dest &&
                   orig_kill_ins) {
                  unsigned uns = agx_apple9_vir_nr_srcs(orig_kill_ins);
                  for (unsigned s = 0; s < uns && s < AGX_APPLE9_MAX_VIR_SRCS; ++s) {
                     if (a9_resolve_cur(rctx, agx_apple9_vir_src(orig_kill_ins, s)) == sv)
                        agx_apple9_vir_set_src_killed(orig_kill_ins, s, false);
                  }
               }

               if (dv < rctx->orig_vcount) {
                  for (uint32_t id = rctx->blk_use_head[dv]; id != UINT32_MAX;
                       id = cidx.use_nodes[id].next) {
                     uint32_t upos = cidx.use_nodes[id].pos;
                     if (upos <= cur_pos)
                        continue;
                     struct agx_apple9_vir_instr *u = cidx.use_nodes[id].ins;
                     unsigned uns = agx_apple9_vir_nr_srcs(u);
                     bool u_is_load =
                        agx_apple9_device_load_is_indirect(u) ||
                        agx_apple9_device_load_is_pointer(u);
                     for (unsigned s = 0; s < uns && s < AGX_APPLE9_MAX_VIR_SRCS; ++s) {
                        struct a9_src *usp = a9_src_ptr(u, s);
                        if (a9_src_is_ssa(*usp) && usp->value == dv) {
                           usp->value = repl_sv;
                           if (u_is_load)
                              usp->retain = 1;
                           if (!transfer_kill_to_last_dest || u != last_dest_use)
                              usp->kill = 0;
                        }
                     }
                     if (transfer_kill_to_last_dest && u == last_dest_use) {
                        for (unsigned s = 0; s < uns && s < AGX_APPLE9_MAX_VIR_SRCS; ++s) {
                           if (a9_resolve_cur(rctx, agx_apple9_vir_src(u, s)) == sv)
                              agx_apple9_vir_set_src_killed(u, s, true);
                        }
                        if (!a9_blk_collect_index_add_kill(rctx, &cidx, orig_sv,
                                                           u, upos)) {
                           step2_ok = false;
                           break;
                        }
                     }
                  }
                  if (!step2_ok)
                     break;
               }

               if (src_killed_here && !last_dest_use) {
                  unsigned sr = rctx->phys[sv];
                  if (rctx->reg_to_ssa[sr] == sv) {
                     gpr_clear(rctx->used_gprs, sr);
                     rctx->reg_to_ssa[sr] = AGX_APPLE9_VREG_INVALID;
                  }
               }
               a9_assign_gpr_val(rctx, dv, base_r + k);
            }
            if (!step2_ok)
               break;
            agx_apple9_vir_remove(rctx->program, ins);
            continue;
         }
      }

      /* Retire any tracked async dead-lane groups whose live result is now
       * consumed (or retired by a barrier/wait/CF). */
      a9_retire_async_for_instr(rctx, ins);

      /* Place constrained machine sources first (relocating if needed). */
      if (!agx_apple9_vir_is_pseudo(ins)) {
         if (!a9_assign_constrained_sources(rctx, ins)) {
            step2_ok = false;
            break;
         }
      }

      /* Assign destination(s) (reusing killed source GPR when legal). */
      uint16_t reused_sources = 0;
      if (!a9_assign_dest(rctx, ins, &reused_sources)) {
         step2_ok = false;
         break;
      }

      /* Release killed sources not taken over by the destination. */
      unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
      for (unsigned s = 0; s < nr_srcs && s < AGX_APPLE9_MAX_VIR_SRCS; ++s) {
         struct a9_src src = a9_src_at(ins, s);
         if (!src.kill || !a9_src_is_ssa(src))
            continue;
         if ((reused_sources >> s) & 1u)
            continue;
         uint32_t sv = src.value;
         if (apple9_ra_value_is_mem(rctx->spill, sv))
            continue;
         unsigned sr = rctx->phys[sv];
         if (sr < AGX_APPLE9_GPR_COUNT && rctx->reg_to_ssa[sr] == sv) {
            gpr_clear(rctx->used_gprs, sr);
            rctx->reg_to_ssa[sr] = AGX_APPLE9_VREG_INVALID;
         }
      }

      /* Release dead destination lanes immediately (e.g. unused load channels). */
      if (a9_dst_is_ssa(ins->dst) &&
          !apple9_ra_value_is_mem(rctx->spill, ins->dst.value)) {
         /* Clear any pending async dead-lane entries overwritten by this dest. */
         bool dead_cleared = false;
         for (unsigned c = 0; c < ins->dst.comps && c < 8; ++c) {
            unsigned dr = rctx->phys[ins->dst.value + c];
            if (dr < AGX_APPLE9_GPR_COUNT &&
                gpr_test(rctx->async_dead_gprs, dr)) {
               for (unsigned i = 0; i < ARRAY_SIZE(rctx->async_pending); ++i) {
                  if (rctx->async_pending[i].active &&
                      gpr_test(rctx->async_pending[i].dead, dr)) {
                     rctx->async_pending[i].active = false;
                     dead_cleared = true;
                  }
               }
            }
         }
         if (dead_cleared)
            a9_recompute_async_dead(rctx);

         uint64_t live_mask[2] = {0, 0};
         uint64_t dead_mask[2] = {0, 0};
         bool any_dead = false;
         for (unsigned c = 0; c < ins->dst.comps && c < 8; ++c) {
            unsigned dr = rctx->phys[ins->dst.value + c];
            if (!(ins->dst.dead_mask & (1u << c))) {
               if (dr < AGX_APPLE9_GPR_COUNT)
                  gpr_set(live_mask, dr);
               continue;
            }
            if (dr < AGX_APPLE9_GPR_COUNT &&
                rctx->reg_to_ssa[dr] == ins->dst.value + c) {
               gpr_clear(rctx->used_gprs, dr);
               rctx->reg_to_ssa[dr] = AGX_APPLE9_VREG_INVALID;
               gpr_set(dead_mask, dr);
               any_dead = true;
            }
         }
         if (any_dead && apple9_ra_async(ins)) {
            unsigned slot = rctx->async_next++ % ARRAY_SIZE(rctx->async_pending);
            rctx->async_pending[slot].live[0] = live_mask[0];
            rctx->async_pending[slot].live[1] = live_mask[1];
            rctx->async_pending[slot].dead[0] = dead_mask[0];
            rctx->async_pending[slot].dead[1] = dead_mask[1];
            rctx->async_pending[slot].active = true;
            a9_recompute_async_dead(rctx);
         }
      }
   }

   a9_blk_collect_index_finish(rctx, &cidx);
   if (!step2_ok)
      return false;

   /* If block 0 had only ENTRY_REGs (or pre-defined fixed inputs), still vacate
    * any live values occupying [0 .. reserved - 1] before leaving block 0. */
   if (!vacated_reserved) {
      vacated_reserved = true;
      uint64_t empty_forbid[2] = {0, 0};
      for (unsigned r = 0; r < rctx->reserved && r < AGX_APPLE9_GPR_COUNT;
           ++r) {
         if (gpr_test(rctx->used_gprs, r) &&
             rctx->reg_to_ssa[r] != AGX_APPLE9_VREG_INVALID) {
            if (!a9_evict_register(rctx, r, empty_forbid, NULL))
               return false;
            gpr_set(rctx->used_gprs, r);
         }
      }
   }

   /* Rewrite non-ABI live_out[] if this is an exit block and a live-out value
    * was split. */
   if (!saw_abi_return && !block->cfg_succs[0] && !block->cfg_succs[1]) {
      for (unsigned k = 0; k < rctx->program->live_out_count; ++k) {
         if (rctx->program->live_out_reg[k] == AGX_APPLE9_PHYS_INVALID &&
             rctx->program->live_out[k] < rctx->program->value_count)
            rctx->program->live_out[k] =
               a9_resolve_cur(rctx, rctx->program->live_out[k]);
      }
   }

   /* Save live-out splits for successors. */
   util_dynarray_foreach(&rctx->active_splits, uint32_t, orig_vp) {
      uint32_t orig_v = *orig_vp;
      uint32_t cur_v = rctx->cur_ssa[orig_v];
      if (cur_v != orig_v &&
          u_sparse_bitset_test(&rctx->liveness->live_out[bi], orig_v)) {
         struct a9_split_entry *se_slot = util_dynarray_grow(
            &rctx->block_splits_out[bi], struct a9_split_entry, 1);
         if (unlikely(!se_slot)) {
            rctx->error = "out of memory recording live-out split";
            return false;
         }
         *se_slot = (struct a9_split_entry){orig_v, cur_v};
      }
   }

   rctx->block_visited[bi] = true;

   /* Update successor VIR_PHIs (including loop backedges) with active splits. */
   for (unsigned s = 0; s < 2; ++s) {
      struct agx_apple9_block *succ = block->cfg_succs[s];
      if (!succ || !succ->cfg_active)
         continue;
      unsigned pred_idx = agx_apple9_block_pred_index(succ, block);
      assert(pred_idx != UINT_MAX);

      for (struct agx_apple9_vir_instr *phi = agx_apple9_block_first_instr(succ);
           phi; phi = agx_apple9_instr_next(phi)) {
         if (a9_is_block_entry_prefix(phi))
            continue;
         if (phi->op != AGX_APPLE9_VIR_PHI)
            break;
         struct a9_src *sp = a9_src_ptr(phi, pred_idx);
         if (a9_src_is_ssa(*sp)) {
            uint32_t mapped = a9_resolve_cur(rctx, sp->value);
            if (mapped != sp->value)
               sp->value = mapped;
         }
      }

      /* If `succ` was already visited (backedge to loop header), reconcile any
       * loop-invariant live-in value that got evicted inside the loop body. */
      if (rctx->block_visited[succ->cfg_index]) {
         util_dynarray_foreach(&rctx->block_splits_out[bi],
                               struct a9_split_entry, se) {
            if (!u_sparse_bitset_test(&rctx->liveness->live_in[succ->cfg_index],
                                      se->orig_v))
               continue;
            /* Skip if orig_v is already defined by an explicit phi in succ. */
            bool is_phi_dest = false;
            for (struct agx_apple9_vir_instr *phi =
                    agx_apple9_block_first_instr(succ);
                 phi; phi = agx_apple9_instr_next(phi)) {
               if (a9_is_block_entry_prefix(phi))
                  continue;
               if (phi->op != AGX_APPLE9_VIR_PHI)
                  break;
               if (a9_dst_valid(phi->dst) && phi->dst.value == se->orig_v)
                  is_phi_dest = true;
            }
            if (!is_phi_dest) {
               if (!a9_splice_loop_header_phi(rctx, succ, se->orig_v))
                  return false;
            }
         }
      }
   }

   return true;
}

/* =========================================================================
 * Physical VIR Lowering & Scoreboard Finalization (In-Place)
 * ========================================================================= */

static void
a9_track_max_phys_gpr(struct agx_apple9_vir_program *program,
                      const struct agx_apple9_vir_instr *ins)
{
   if (a9_dst_is_gpr(ins->dst)) {
      for (unsigned c = 0; c < ins->dst.comps; ++c)
         program->max_phys_gpr = MAX2(program->max_phys_gpr, ins->dst.value + c);
   }
   for (unsigned s = 0; s < ins->nr_srcs; ++s) {
      struct a9_src src = a9_src_at(ins, s);
      if (a9_src_is_gpr(src))
         program->max_phys_gpr = MAX2(program->max_phys_gpr, src.value);
   }
}

static bool
a9_insert_phys_before(struct agx_apple9_vir_program *program,
                      struct agx_apple9_vir_instr *before,
                      const struct agx_apple9_vir_instr *ins)
{
   if (!agx_apple9_vir_insert_before(program, before, ins))
      return false;
   a9_track_max_phys_gpr(program, ins);
   return true;
}

static bool
a9_insert_phys_after(struct agx_apple9_vir_program *program,
                     struct agx_apple9_vir_instr *after,
                     const struct agx_apple9_vir_instr *ins)
{
   if (!agx_apple9_vir_insert_after(program, after, ins))
      return false;
   a9_track_max_phys_gpr(program, ins);
   return true;
}

static struct agx_apple9_vir_instr
a9_make_phys_instr(enum agx_apple9_vir_opcode op, uint32_t dest)
{
   return (struct agx_apple9_vir_instr){
      .op = op,
      .dst = (dest != AGX_APPLE9_VREG_INVALID) ? a9_dst_gpr(dest, 1)
                                               : a9_dst_none(),
      .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
   };
}

static bool
a9_emit_phys_copy(struct agx_apple9_vir_program *program,
                  struct agx_apple9_vir_instr *before, unsigned dst,
                  unsigned src, unsigned *copy_counter)
{
   if (dst == src)
      return true;
   struct agx_apple9_vir_instr ins = a9_make_phys_instr(AGX_APPLE9_VIR_IOR, dst);
   ins.srcs[0] = ins.srcs[1] = a9_gpr(src);
   ins.nr_srcs = 2;
   if (copy_counter)
      (*copy_counter)++;
   return a9_insert_phys_before(program, before, &ins);
}

static bool
a9_emit_phys_xor(struct agx_apple9_vir_program *program,
                 struct agx_apple9_vir_instr *before, unsigned dst, unsigned a,
                 unsigned b)
{
   struct agx_apple9_vir_instr ins = a9_make_phys_instr(AGX_APPLE9_VIR_IXOR, dst);
   ins.srcs[0] = a9_gpr(a);
   ins.srcs[1] = a9_gpr(b);
   ins.nr_srcs = 2;
   return a9_insert_phys_before(program, before, &ins);
}

static bool
a9_emit_phys_swap(struct agx_apple9_vir_program *program,
                  struct agx_apple9_vir_instr *before, unsigned a, unsigned b,
                  unsigned *copy_counter)
{
   if (copy_counter)
      (*copy_counter) += 3;
   return a9_emit_phys_xor(program, before, a, a, b) &&
          a9_emit_phys_xor(program, before, b, b, a) &&
          a9_emit_phys_xor(program, before, a, a, b);
}

static bool
a9_emit_phys_imm(struct agx_apple9_vir_program *program,
                 struct agx_apple9_vir_instr *before, unsigned dst,
                 uint32_t value, unsigned *copy_counter,
                 bool *needs_copy_reg_out)
{
   (void)copy_counter;
   (void)needs_copy_reg_out;
   struct agx_apple9_vir_instr ins = a9_make_phys_instr(AGX_APPLE9_VIR_IMM, dst);
   ins.immediate = value;
   return a9_insert_phys_before(program, before, &ins);
}

static bool
a9_emit_phys_spill_load(struct agx_apple9_vir_program *program,
                        struct agx_apple9_vir_instr *before, unsigned dst,
                        unsigned word, unsigned *copy_counter,
                        unsigned *spill_counter)
{
   if (spill_counter)
      (*spill_counter)++;
   if (word >= AGX_APPLE9_FILL_WORD_COUNT) {
      /* Compact FILL aliases above 4 KiB (1024 words). Use indexed
       * PRIVATE_LOAD via reserved zero index A9_SPILL_INDEX_REG directly into
       * dst so A9_COPY_REG remains safe as a pcopy staging register. */
      struct agx_apple9_vir_instr load =
         a9_make_phys_instr(AGX_APPLE9_VIR_PRIVATE_LOAD, dst);
      load.srcs[0] = a9_kill(a9_gpr(A9_SPILL_INDEX_REG));
      load.nr_srcs = 1;
      load.immediate = word;
      load.producer_scoreboard_slot = A9_SPILL_TAG;
      load.spill_access = true;
      return a9_emit_phys_imm(program, before, A9_SPILL_INDEX_REG, 0,
                              copy_counter, NULL) &&
             a9_insert_phys_before(program, before, &load);
   }
   struct agx_apple9_vir_instr load =
      a9_make_phys_instr(AGX_APPLE9_VIR_SPILL_LOAD, dst);
   load.immediate = word;
   load.producer_scoreboard_slot = A9_SPILL_TAG;
   load.spill_access = true;
   return a9_insert_phys_before(program, before, &load);
}

static bool
a9_emit_phys_spill_store(struct agx_apple9_vir_program *program,
                         struct agx_apple9_vir_instr *before, unsigned src,
                         unsigned word, bool killed, unsigned *copy_counter,
                         unsigned *spill_counter)
{
   if (spill_counter)
      (*spill_counter)++;
   if (word >= AGX_APPLE9_SAVE_WORD_COUNT) {
      /* Compact SAVE aliases above 8 KiB (2048 words). Use indexed
       * PRIVATE_STORE directly from src (r0..r95, retains data when !killed). */
      struct agx_apple9_vir_instr store = a9_make_phys_instr(
         AGX_APPLE9_VIR_PRIVATE_STORE, AGX_APPLE9_VREG_INVALID);
      store.srcs[0] = killed ? a9_kill(a9_gpr(src)) : a9_gpr(src);
      store.srcs[1] = a9_gpr(A9_SPILL_INDEX_REG);
      store.nr_srcs = 2;
      store.immediate = word;
      store.spill_access = true;
      return a9_emit_phys_imm(program, before, A9_SPILL_INDEX_REG, 0,
                              copy_counter, NULL) &&
             a9_insert_phys_before(program, before, &store);
   }
   /* 0x0b SAVE natively retains its source via byte 2 bit 3 = 0 when !killed. */
   struct agx_apple9_vir_instr save = a9_make_phys_instr(
      AGX_APPLE9_VIR_SPILL_STORE, AGX_APPLE9_VREG_INVALID);
   save.srcs[0] = killed ? a9_kill(a9_gpr(src)) : a9_gpr(src);
   save.nr_srcs = 1;
   save.immediate = word;
   save.producer_scoreboard_slot = A9_SPILL_TAG;
   save.spill_access = true;
   return a9_insert_phys_before(program, before, &save);
}

struct a9_phys_pcopy_ctx {
   struct agx_apple9_vir_program *program;
   struct agx_apple9_vir_instr *before;
   unsigned *copy_counter;
   unsigned *spill_counter;
   bool *needs_copy_reg;
};

static bool
a9_phys_pcopy_emit(void *vctx, const struct apple9_ra_pcopy_op *op)
{
   struct a9_phys_pcopy_ctx *ctx = vctx;
   switch (op->kind) {
   case APPLE9_RA_PCOPY_MOV:
      if (op->dst.kind == APPLE9_RA_LOC_GPR && op->src.kind == APPLE9_RA_LOC_GPR)
         return a9_emit_phys_copy(ctx->program, ctx->before, op->dst.value,
                                  op->src.value, ctx->copy_counter);
      if (op->dst.kind == APPLE9_RA_LOC_GPR && op->src.kind == APPLE9_RA_LOC_MEM)
         return a9_emit_phys_spill_load(ctx->program, ctx->before,
                                        op->dst.value, op->src.value,
                                        ctx->copy_counter, ctx->spill_counter);
      if (op->dst.kind == APPLE9_RA_LOC_MEM && op->src.kind == APPLE9_RA_LOC_GPR)
         return a9_emit_phys_spill_store(ctx->program, ctx->before,
                                         op->src.value, op->dst.value, false,
                                         ctx->copy_counter, ctx->spill_counter);
      return false;
   case APPLE9_RA_PCOPY_MOV_IMM:
      return a9_emit_phys_imm(ctx->program, ctx->before, op->dst.value,
                              op->src.value, ctx->copy_counter,
                              ctx->needs_copy_reg);
   case APPLE9_RA_PCOPY_SWAP:
      return a9_emit_phys_swap(ctx->program, ctx->before, op->dst.value,
                               op->src.value, ctx->copy_counter);
   }
   return false;
}

static bool
a9_emit_phys_parallel_copies(struct agx_apple9_vir_program *program,
                             struct agx_apple9_vir_instr *before,
                             const struct apple9_ra_copy *copies,
                             unsigned num_copies, const uint64_t live_gprs[2],
                             unsigned max_temp_gpr, unsigned *copy_counter,
                             unsigned *spill_counter, bool *needs_copy_reg)
{
   if (num_copies == 0)
      return true;

   uint8_t s0 = program->reserved_gprs[APPLE9_RA_DEFAULT_SWAP_REG0]
                   ? APPLE9_RA_DEFAULT_SWAP_REG0
                   : (program->reserved_gprs[A9_COPY_REG]
                         ? A9_COPY_REG
                         : AGX_APPLE9_PHYS_INVALID);
   uint8_t s1 = program->reserved_gprs[APPLE9_RA_DEFAULT_SWAP_REG1]
                   ? APPLE9_RA_DEFAULT_SWAP_REG1
                   : ((s0 != A9_COPY_REG && program->reserved_gprs[A9_COPY_REG])
                         ? A9_COPY_REG
                         : AGX_APPLE9_PHYS_INVALID);
   struct apple9_ra_pcopy_opts opts = {
      .live_gprs = {live_gprs[0], live_gprs[1]},
      .scratch_gpr = s0,
      .scratch_gpr2 = s1,
      .max_temp_gpr = (uint8_t)MIN2(max_temp_gpr ? max_temp_gpr : AGX_APPLE9_GPR_COUNT,
                                    AGX_APPLE9_GPR_COUNT),
      .prefer_swap_2cycle = false,
   };
   struct a9_phys_pcopy_ctx ctx = {
      .program = program,
      .before = before,
      .copy_counter = copy_counter,
      .spill_counter = spill_counter,
      .needs_copy_reg = needs_copy_reg,
   };
   return apple9_ra_lower_parallel_copies(copies, num_copies, &opts,
                                          a9_phys_pcopy_emit, &ctx);
}

static bool
a9_remove_empty_else(struct agx_apple9_vir_program *p)
{
   if (p->instruction_count < 2)
      return true;

   const unsigned bcount = p->last_block ? (p->last_block->index + 1u) : 0u;
   bool *branch_targets = bcount ? calloc(bcount, sizeof(*branch_targets)) : NULL;
   if (bcount && !branch_targets)
      return false;
   agx_apple9_foreach_instr_global(p, _b, ins) {
      if (!agx_apple9_vir_has_branch_target(ins->op))
         continue;
      struct agx_apple9_block *target = ins->u.cf.branch_target;
      if (target && target->index < bcount)
         branch_targets[target->index] = true;
   }

   struct agx_apple9_vir_instr **remove = NULL;
   unsigned count = 0;
   for (struct agx_apple9_vir_instr *cur = agx_apple9_first_instr(p);
        cur; cur = agx_apple9_instr_next_global(cur)) {
      struct agx_apple9_vir_instr *next = agx_apple9_instr_next_global(cur);
      if (!next)
         break;

      /* Empty `then` arm: EXEC_MASK_PUSH immediately followed by EXEC_MASK_ELSE
       * with no branch landing between them collapses to an inverted
       * EXEC_MASK_PUSH. */
      if (cur->op == AGX_APPLE9_VIR_EXEC_MASK_PUSH &&
          (cur->immediate & 0xffu) <=
             AGX_APPLE9_EXEC_MASK_PREDICATE(AGX_APPLE9_PREDICATE_BANK_COUNT - 1u) &&
          next->op == AGX_APPLE9_VIR_EXEC_MASK_ELSE &&
          cur->local_control == next->local_control) {
         bool has_branch_target = false;
         struct agx_apple9_block *cur_block = agx_apple9_instr_block(cur);
         struct agx_apple9_block *next_block = agx_apple9_instr_block(next);
         if (cur_block != next_block) {
            for (struct agx_apple9_block *b = cur_block ? cur_block->next : NULL;
                 b && b != (next_block ? next_block->next : NULL); b = b->next) {
               if (b->index < bcount && branch_targets[b->index]) {
                  has_branch_target = true;
                  break;
               }
            }
         }
         if (!has_branch_target) {
            if (!remove &&
                !(remove = malloc(p->instruction_count * sizeof(*remove)))) {
               free(branch_targets);
               return false;
            }
            cur->immediate ^= AGX_APPLE9_EXEC_MASK_INVERT;
            remove[count++] = next;
            /* Skip `next` so PUSH -> ELSE -> POP does not queue ELSE twice. */
            cur = next;
            continue;
         }
      }

      if (cur->op != AGX_APPLE9_VIR_EXEC_MASK_ELSE ||
          next->op != AGX_APPLE9_VIR_EXEC_MASK_POP)
         continue;
      if (!remove && !(remove = malloc(p->instruction_count * sizeof(*remove)))) {
         free(branch_targets);
         return false;
      }
      remove[count++] = cur;
   }
   if (count)
      agx_apple9_vir_remove_many(p, remove, count);
   free(remove);
   free(branch_targets);
   return true;
}

static bool
a9_lower_to_physical_vir(struct agx_apple9_vir_program *program,
                         const uint8_t *ssa_phys,
                         const struct apple9_ra_spill_state *spill,
                         const uint16_t *mem_slot, unsigned frame_words,
                         unsigned reserved, unsigned peak_gprs, unsigned bound,
                         struct apple9_ra_assign_result *result,
                         const char **error)
{
   const unsigned base_words = apple9_ra_spill_base_words(program);
   const unsigned spill_bytes = frame_words ? ALIGN_POT(frame_words * 4u, 16u) : 0u;
   unsigned private_base_words = spill_bytes / 4u;
   if (!spill_bytes && program->private_size && base_words)
      private_base_words = base_words;

   const unsigned scratch_size =
      apple9_ra_spill_scratch_bytes(program, frame_words);
   if (scratch_size > AGX_APPLE9_MAX_SCRATCH_BYTES) {
      *error = "Apple9 private arrays and spills exceed 32 KiB scratch frame";
      return false;
   }

   memset(program->reserved_gprs, 0, sizeof(program->reserved_gprs));
   for (unsigned r = 0; r < reserved && r < AGX_APPLE9_GPR_COUNT; ++r)
      program->reserved_gprs[r] = true;
   program->max_phys_gpr = 0;

   /* Track scalar VIR_IMM definitions so GPR-to-GPR copies of constants
    * (VIR_MOV, VIR_COLLECT, ABI_RETURN) can lower to compact/32-bit MOV_IMM
    * rather than 10-byte IOR copies. */
   const unsigned vcount = program->value_count;
   bool *is_imm = calloc(MAX2(vcount, 1u), sizeof(*is_imm));
   uint32_t *imm_val = calloc(MAX2(vcount, 1u), sizeof(*imm_val));
   if (!is_imm || !imm_val) {
      free(is_imm);
      free(imm_val);
      *error = "out of memory allocating physical immediate map";
      return false;
   }
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (!b->cfg_active)
         continue;
      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op == AGX_APPLE9_VIR_IMM && ins->dst.comps == 1 &&
             a9_dst_is_ssa(ins->dst) && ins->dst.value < vcount) {
            is_imm[ins->dst.value] = true;
            imm_val[ins->dst.value] = ins->immediate;
         }
      }
   }

   unsigned num_copies = 0, num_spills = 0;
   bool needs_copy_reg = false;
   bool ok = true;
   bool lowered_abi_return = false;

   for (struct agx_apple9_block *b = program->blocks; b && ok; b = b->next) {
      if (!b->cfg_active) {
         /* Inactive synthetic control blocks are kept verbatim; pruned
          * unreachable NIR blocks drop any dead SSA instructions. */
         agx_apple9_foreach_instr_in_block_safe(b, ins) {
            if (b->nir && (a9_dst_valid(ins->dst) ||
                           agx_apple9_vir_nr_srcs(ins) > 0)) {
               agx_apple9_vir_remove(program, ins);
               continue;
            }
            a9_track_max_phys_gpr(program, ins);
         }
         continue;
      }

      /* Compute exact live physical GPRs at any COLLECT/SPLIT in this block so
       * parallel copies can pick free temporary GPRs instead of 30B 3-IXOR swaps. */
      unsigned blk_instr_count = 0;
      bool blk_has_pcopy = false;
      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (!a9_instr_is_phys_op(ins) &&
             (ins->op == AGX_APPLE9_VIR_COLLECT ||
              ins->op == AGX_APPLE9_VIR_SPLIT))
            blk_has_pcopy = true;
         blk_instr_count++;
      }

      uint64_t (*pcopy_live)[2] = NULL;
      if (blk_has_pcopy && b->live_out && b->live_words > 0) {
         pcopy_live = calloc(blk_instr_count, sizeof(*pcopy_live));
         BITSET_WORD *live_ssa = calloc(b->live_words, sizeof(*live_ssa));
         struct agx_apple9_vir_instr **blk_ins =
            malloc(blk_instr_count * sizeof(*blk_ins));
         if (!pcopy_live || !live_ssa || !blk_ins) {
            free(pcopy_live);
            free(live_ssa);
            free(blk_ins);
            program->oom = true;
            ok = false;
            break;
         }
         memcpy(live_ssa, b->live_out, b->live_words * sizeof(*live_ssa));
         unsigned idx = 0;
         for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
              ins; ins = agx_apple9_instr_next(ins))
            blk_ins[idx++] = ins;

         uint64_t phys_live[2] = {0, 0};
         for (int k = (int)blk_instr_count - 1; k >= 0; --k) {
            struct agx_apple9_vir_instr *ins = blk_ins[k];
            if (ins->op == AGX_APPLE9_VIR_PHI ||
                ins->op == AGX_APPLE9_VIR_ENTRY_REG)
               continue;
            if (a9_instr_is_phys_op(ins)) {
               if ((ins->op == AGX_APPLE9_VIR_MOV ||
                    ins->op == AGX_APPLE9_VIR_IMM ||
                    ins->op == AGX_APPLE9_VIR_SPILL_LOAD) &&
                   a9_dst_is_gpr(ins->dst) && ins->dst.value < AGX_APPLE9_GPR_COUNT)
                  gpr_clear(phys_live, ins->dst.value);
               if ((ins->op == AGX_APPLE9_VIR_MOV ||
                    ins->op == AGX_APPLE9_VIR_SPILL_STORE) &&
                   ins->nr_srcs > 0 && a9_src_is_gpr(ins->srcs[0]) &&
                   ins->srcs[0].value < AGX_APPLE9_GPR_COUNT)
                  gpr_set(phys_live, ins->srcs[0].value);
               else if (ins->op == AGX_APPLE9_VIR_SWAP) {
                  if (ins->nr_srcs > 0 && a9_src_is_gpr(ins->srcs[0]) &&
                      ins->srcs[0].value < AGX_APPLE9_GPR_COUNT)
                     gpr_set(phys_live, ins->srcs[0].value);
                  if (ins->nr_srcs > 1 && a9_src_is_gpr(ins->srcs[1]) &&
                      ins->srcs[1].value < AGX_APPLE9_GPR_COUNT)
                     gpr_set(phys_live, ins->srcs[1].value);
               }
               continue;
            }
            if (a9_dst_is_ssa(ins->dst)) {
               unsigned comps = MAX2(ins->dst.comps, 1u);
               for (unsigned c = 0; c < comps; ++c) {
                  unsigned v = ins->dst.value + c;
                  if (v < vcount)
                     BITSET_CLEAR(live_ssa, v);
               }
            }
            if (ins->op == AGX_APPLE9_VIR_COLLECT ||
                ins->op == AGX_APPLE9_VIR_SPLIT) {
               uint64_t lg[2] = {phys_live[0], phys_live[1]};
               unsigned max_v = MIN2(vcount, b->live_words * BITSET_WORDBITS);
               unsigned v;
               BITSET_FOREACH_SET(v, live_ssa, max_v) {
                  if (!apple9_ra_value_is_mem(spill, v) &&
                      ssa_phys[v] < AGX_APPLE9_GPR_COUNT)
                     gpr_set(lg, ssa_phys[v]);
               }
               for (unsigned r = 0; r < reserved && r < AGX_APPLE9_GPR_COUNT; ++r)
                  gpr_set(lg, r);
               pcopy_live[k][0] = lg[0];
               pcopy_live[k][1] = lg[1];
            }
            if (ins->op == AGX_APPLE9_VIR_SPLIT && ins->nr_srcs == 1 &&
                ins->dst.comps > 1) {
               uint32_t s0 = a9_src_at(ins, 0).value;
               for (unsigned c = 0; c < ins->dst.comps; ++c) {
                  if (!(ins->dst.dead_mask & (1u << c)) &&
                      s0 + c < vcount)
                     BITSET_SET(live_ssa, s0 + c);
               }
            } else {
               unsigned nr = agx_apple9_vir_nr_srcs(ins);
               for (unsigned s = 0; s < nr; ++s) {
                  uint32_t sv = agx_apple9_vir_src(ins, s);
                  if (sv < vcount)
                     BITSET_SET(live_ssa, sv);
               }
            }
            if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
               for (unsigned m = 0; m < program->live_out_count; ++m) {
                  if (program->live_out[m] < vcount)
                     BITSET_SET(live_ssa, program->live_out[m]);
               }
            }
         }
         free(live_ssa);
         free(blk_ins);
      }

      unsigned ins_idx = 0;
      agx_apple9_foreach_instr_in_block_safe(b, ins) {
         if (!ok)
            break;
         const unsigned cur_idx = ins_idx++;

         /* Drop already-lowered phis and zero-byte entry preloads. */
         if (ins->op == AGX_APPLE9_VIR_PHI ||
             ins->op == AGX_APPLE9_VIR_ENTRY_REG) {
            agx_apple9_vir_remove(program, ins);
            continue;
         }

         /* Physical ops emitted by apple9_ra_pcopy.c. */
         if (a9_instr_is_phys_op(ins)) {
            if (ins->op == AGX_APPLE9_VIR_MOV) {
               ok = a9_emit_phys_copy(program, ins, ins->dst.value,
                                      ins->srcs[0].value, &num_copies);
               agx_apple9_vir_remove(program, ins);
            } else if (ins->op == AGX_APPLE9_VIR_SWAP) {
               ok = a9_emit_phys_swap(program, ins, ins->srcs[0].value,
                                      ins->srcs[1].value, &num_copies);
               agx_apple9_vir_remove(program, ins);
            } else if (ins->op == AGX_APPLE9_VIR_IMM) {
               ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
               ins->scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
               a9_track_max_phys_gpr(program, ins);
            } else if (ins->op == AGX_APPLE9_VIR_SPILL_LOAD) {
               ok = a9_emit_phys_spill_load(program, ins, ins->dst.value,
                                            ins->immediate, &num_copies,
                                            &num_spills);
               agx_apple9_vir_remove(program, ins);
            } else if (ins->op == AGX_APPLE9_VIR_SPILL_STORE) {
               ok = a9_emit_phys_spill_store(program, ins, ins->srcs[0].value,
                                             ins->immediate, false, &num_copies,
                                             &num_spills);
               agx_apple9_vir_remove(program, ins);
            } else {
               agx_apple9_vir_remove(program, ins);
            }
            continue;
         }

         /* SSA VIR_MOV (GPR<->GPR, GPR<->MEM, MEM<->MEM). */
         if (ins->op == AGX_APPLE9_VIR_MOV) {
            uint32_t dv = ins->dst.value;
            uint32_t sv = ins->srcs[0].value;
            unsigned w = MAX2(ins->dst.comps, 1u);
            bool d_mem = apple9_ra_value_is_mem(spill, dv);
            bool s_mem = apple9_ra_value_is_mem(spill, sv);

            if (!d_mem && !s_mem) {
               for (unsigned c = 0; c < w && ok; ++c) {
                  unsigned dst_r = ssa_phys[dv + c];
                  unsigned src_r = ssa_phys[sv + c];
                  if (dst_r != src_r && sv + c < vcount && is_imm[sv + c]) {
                     ok = a9_emit_phys_imm(program, ins, dst_r, imm_val[sv + c],
                                           &num_copies, &needs_copy_reg);
                  } else {
                     ok = a9_emit_phys_copy(program, ins, dst_r, src_r,
                                            &num_copies);
                  }
               }
            } else if (d_mem && !s_mem) {
               bool killed = agx_apple9_vir_src_killed(ins, 0);
               unsigned word = mem_slot[dv];
               for (unsigned c = 0; c < w && ok; ++c)
                  ok = a9_emit_phys_spill_store(program, ins, ssa_phys[sv + c],
                                                word + c, killed, &num_copies,
                                                &num_spills);
            } else if (!d_mem && s_mem) {
               unsigned word = mem_slot[sv];
               for (unsigned c = 0; c < w && ok; ++c)
                  ok = a9_emit_phys_spill_load(program, ins, ssa_phys[dv + c],
                                               word + c, &num_copies,
                                               &num_spills);
            } else {
               unsigned dw = mem_slot[dv], sw = mem_slot[sv];
               for (unsigned c = 0; c < w && ok; ++c) {
                  ok = a9_emit_phys_spill_load(program, ins, A9_COPY_REG,
                                               sw + c, &num_copies,
                                               &num_spills) &&
                       a9_emit_phys_spill_store(program, ins, A9_COPY_REG,
                                                dw + c, true, &num_copies,
                                                &num_spills);
               }
            }
            agx_apple9_vir_remove(program, ins);
            continue;
         }

         /* SSA VIR_COLLECT -> parallel copy into contiguous dest tuple. */
         if (ins->op == AGX_APPLE9_VIR_COLLECT) {
            unsigned w = ins->dst.comps;
            unsigned base = ssa_phys[ins->dst.value];
            struct apple9_ra_copy copies[4];
            for (unsigned c = 0; c < w; ++c) {
               uint32_t sv = a9_src_at(ins, c).value;
               unsigned dr = base + c;
               unsigned sr = ssa_phys[sv];
               struct apple9_ra_loc sloc =
                  (dr != sr && sv < vcount && is_imm[sv])
                     ? apple9_ra_loc_imm(imm_val[sv])
                     : apple9_ra_loc_gpr(sr);
               copies[c] = (struct apple9_ra_copy){
                  .dst = apple9_ra_loc_gpr(dr),
                  .src = sloc,
                  .count = 1,
               };
            }
            const uint64_t all_live[2] = {~0ull, BITFIELD64_MASK(AGX_APPLE9_GPR_COUNT - 64u)};
            ok = a9_emit_phys_parallel_copies(
               program, ins, copies, w,
               pcopy_live ? pcopy_live[cur_idx] : all_live, bound, &num_copies,
               &num_spills, &needs_copy_reg);
            agx_apple9_vir_remove(program, ins);
            continue;
         }

         /* SSA VIR_SPLIT -> parallel copy for any non-coalesced live lanes. */
         if (ins->op == AGX_APPLE9_VIR_SPLIT) {
            unsigned w = ins->dst.comps;
            unsigned sbase = ssa_phys[a9_src_at(ins, 0).value];
            struct apple9_ra_copy copies[8];
            unsigned nc = 0;
            for (unsigned c = 0; c < w; ++c) {
               if (ins->dst.dead_mask & (1u << c))
                  continue;
               unsigned sr = (ins->nr_srcs == w)
                                ? ssa_phys[a9_src_at(ins, c).value]
                                : (sbase + c);
               copies[nc++] = (struct apple9_ra_copy){
                  .dst = apple9_ra_loc_gpr(ssa_phys[ins->dst.value + c]),
                  .src = apple9_ra_loc_gpr(sr),
                  .count = 1,
               };
            }
            const uint64_t all_live[2] = {~0ull, BITFIELD64_MASK(AGX_APPLE9_GPR_COUNT - 64u)};
            ok = a9_emit_phys_parallel_copies(
               program, ins, copies, nc,
               pcopy_live ? pcopy_live[cur_idx] : all_live, bound, &num_copies,
               &num_spills, &needs_copy_reg);
            agx_apple9_vir_remove(program, ins);
            continue;
         }

         /* SSA VIR_IMM -> rewrite in-place to physical GPR immediate. */
         if (ins->op == AGX_APPLE9_VIR_IMM) {
            ins->dst = a9_dst_gpr(ssa_phys[ins->dst.value], 1);
            ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
            ins->scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
            a9_track_max_phys_gpr(program, ins);
            continue;
         }

         /* SSA VIR_ABI_RETURN -> lower live_out exports before returning. */
         if (ins->op == AGX_APPLE9_VIR_ABI_RETURN &&
             program->live_out_count > 0) {
            lowered_abi_return = true;
            struct apple9_ra_copy *copies =
               calloc(program->live_out_count, sizeof(*copies));
            if (!copies) {
               program->oom = true;
               ok = false;
               break;
            }
            unsigned nc = 0;
            uint64_t ret_live[2] = {0, 0};
            for (unsigned r = 0; r < reserved && r < AGX_APPLE9_GPR_COUNT; ++r)
               gpr_set(ret_live, r);
            for (unsigned k = 0; k < program->live_out_count; ++k) {
               if (program->live_out_reg[k] == AGX_APPLE9_PHYS_INVALID)
                  continue;
               uint32_t sv = program->live_out[k];
               unsigned dr = program->live_out_reg[k];
               unsigned sr = ssa_phys[sv];
               struct apple9_ra_loc sloc =
                  (dr != sr && sv < vcount && is_imm[sv])
                     ? apple9_ra_loc_imm(imm_val[sv])
                     : apple9_ra_loc_gpr(sr);
               copies[nc++] = (struct apple9_ra_copy){
                  .dst = apple9_ra_loc_gpr(dr),
                  .src = sloc,
                  .count = 1,
               };
               program->max_phys_gpr = MAX2(program->max_phys_gpr, dr);
            }
            ok = a9_emit_phys_parallel_copies(program, ins, copies, nc,
                                              ret_live, bound, &num_copies,
                                              &num_spills, &needs_copy_reg);
            free(copies);
            if (!ok)
               break;
         }

         /* Ordinary physical machine instruction: rewrite in-place. */
         bool pub_dest = ins->dst.kind == A9_LOC_PUB;
         bool dead_scalar_dest =
            ins->dst.comps == 1 && !pub_dest && !ins->publication_handoff &&
            (ins->dst.dead_mask & 1u) != 0;

         if (a9_dst_valid(ins->dst) && ins->dst.comps > 0) {
            if (dead_scalar_dest && ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) {
               ins->u.mem.atomic_discard = true;
               ins->dst = a9_dst_none();
               ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
            } else if (ins->dst.kind == A9_LOC_SSA) {
               ins->dst.kind = A9_LOC_GPR;
               ins->dst.value = ssa_phys[ins->dst.value];
            }
         } else {
            ins->dst = a9_dst_none();
         }
         ins->dst.dead_mask = 0;

         for (unsigned s = 0; s < ins->nr_srcs; ++s) {
            struct a9_src *ps = a9_src_ptr(ins, s);
            if (a9_src_is_ssa(*ps)) {
               ps->kind = A9_LOC_GPR;
               ps->value = ssa_phys[ps->value];
               ps->kill = (ps->kill && !ps->retain) ? 1u : 0u;
               ps->retain = 0;
            } else {
               ps->kill = 0;
               ps->retain = 0;
            }
         }

         if (dead_scalar_dest && ins->op == AGX_APPLE9_VIR_SHARED_ATOMIC &&
             a9_src_at(ins, 0).kill)
            ins->dst.value = a9_src_at(ins, 0).value;

         /* Shader-local private arrays follow the 16B-aligned spill region. */
         if (ins->op == AGX_APPLE9_VIR_PRIVATE_LOAD ||
             ins->op == AGX_APPLE9_VIR_PRIVATE_STORE)
            ins->immediate += private_base_words;

         ins->scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
         if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
            ins->u.mem.device_load_index_kind =
               agx_apple9_device_load_is_pointer(ins)
                  ? AGX_APPLE9_DEVICE_LOAD_INDEX_NONE
               : a9_src_live(ins, 0)
                  ? AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR
                  : AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR;
         }

         a9_track_max_phys_gpr(program, ins);

         if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC &&
             !ins->u.mem.atomic_discard) {
            struct agx_apple9_vir_instr res = a9_make_phys_instr(
               AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT, AGX_APPLE9_VREG_INVALID);
            res.srcs[0] = a9_gpr(ins->dst.value);
            res.nr_srcs = 1;
            res.producer_scoreboard_slot = ins->producer_scoreboard_slot;
            ok = a9_insert_phys_after(program, ins, &res);
         }
      }

      free(pcopy_live);
      free(b->live_in);
      free(b->live_out);
      b->live_in = NULL;
      b->live_out = NULL;
      b->live_words = 0;
   }

   free(is_imm);
   free(imm_val);
   agx_apple9_invalidate_uses(program);
   if (!ok) {
      const bool oom = program->oom;
      *error = oom ? "out of memory lowering VIR instructions to physical form"
                   : needs_copy_reg
                        ? "high-bank immediate requires COPY_REG reservation"
                        : "failed lowering VIR instructions to physical form";
      if (result)
         result->needs_copy_register = !oom && needs_copy_reg;
      return false;
   }

   if (!a9_remove_empty_else(program)) {
      *error = "out of memory removing empty else arms";
      return false;
   }

   program->spill_slots =
      frame_words > base_words ? (spill_bytes / 4u - base_words) : 0u;
   program->scratch_size = scratch_size;
   program->peak_live_gprs = MAX2(program->max_phys_gpr + 1u, peak_gprs);
   unsigned out_k = 0;
   for (unsigned k = 0; k < program->live_out_count; ++k) {
      uint32_t lv = program->live_out[k];
      if (lv < vcount) {
         uint32_t mapped =
            (lowered_abi_return &&
             program->live_out_reg[k] != AGX_APPLE9_PHYS_INVALID)
               ? (uint32_t)program->live_out_reg[k]
               : (ssa_phys ? ssa_phys[lv] : lv);
         program->live_out[out_k] = mapped;
         program->live_out_reg[out_k] = program->live_out_reg[k];
         out_k++;
      }
   }
   program->live_out_count = out_k;
   program->value_count = 0;
   program->num_cfg_blocks = 0;
   program->dependencies_finalized = false;

   if (!agx_apple9_schedule_physical(program, error))
      return false;

   if (result) {
      result->max_phys_gpr = program->max_phys_gpr;
      result->peak_live_gprs = program->peak_live_gprs;
      result->reserved_gprs = reserved;
      result->spill_slots = program->spill_slots;
      result->scratch_size = program->scratch_size;
      result->num_copies_emitted = num_copies;
      result->num_spills_emitted = num_spills;
      result->needs_copy_register = needs_copy_reg;
   }

   return true;
}

/* Estimate peak simultaneously in-flight dead destination lanes written by
 * multi-component async producers (e.g. vec4 TEXTURE_SAMPLE where only 1-2
 * channels are consumed). Hardware still writes all destination lanes
 * asynchronously, so assign_bound needs room for these dead lanes to avoid
 * forcing WAW WAIT stalls during back-to-back async issue. */
static unsigned
a9_calc_async_dead_gprs(const struct agx_apple9_vir_program *program,
                        const struct apple9_ra_spill_state *spill,
                        void *memctx)
{
   const unsigned vcount = program->value_count;
   if (!vcount)
      return 0;

   BITSET_WORD *used = BITSET_RZALLOC(memctx, vcount);
   if (!used)
      return 0;

   for (unsigned i = 0; i < program->live_out_count; ++i) {
      if (program->live_out[i] < vcount)
         BITSET_SET(used, program->live_out[i]);
   }
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (!b->cfg_active)
         continue;
      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op == AGX_APPLE9_VIR_SPLIT && ins->nr_srcs >= 1) {
            /* VIR_SPLIT reads the full contiguous dst.comps-wide source
             * tuple starting at ins->srcs[0] (matching liveness). */
            unsigned w = ins->dst.comps;
            uint32_t s0 = a9_src_at(ins, 0).value;
            for (unsigned c = 0; c < w; ++c) {
               uint32_t v = s0 + c;
               if (v < vcount)
                  BITSET_SET(used, v);
            }
            continue;
         }
         const unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
         for (unsigned s = 0; s < nr_srcs; ++s) {
            uint32_t sv = agx_apple9_vir_src(ins, s);
            if (sv < vcount)
               BITSET_SET(used, sv);
         }
      }
   }

   unsigned peak_dead = 0;
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (!b->cfg_active)
         continue;
      struct {
         uint32_t dest;
         uint8_t comps;
         uint8_t dead;
         bool active;
      } pending[6] = {0};
      unsigned next_slot = 0;
      unsigned cur_dead = 0;

      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op == AGX_APPLE9_VIR_SPLIT && ins->nr_srcs >= 1) {
            unsigned w = ins->dst.comps;
            uint32_t s0 = a9_src_at(ins, 0).value;
            for (unsigned c = 0; c < w; ++c) {
               uint32_t sv = s0 + c;
               for (unsigned k = 0; k < ARRAY_SIZE(pending); ++k) {
                  if (pending[k].active && sv >= pending[k].dest &&
                      sv < pending[k].dest + pending[k].comps) {
                     cur_dead -= pending[k].dead;
                     pending[k].active = false;
                  }
               }
            }
         } else {
            const unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
            for (unsigned s = 0; s < nr_srcs; ++s) {
               uint32_t sv = agx_apple9_vir_src(ins, s);
               for (unsigned k = 0; k < ARRAY_SIZE(pending); ++k) {
                  if (pending[k].active && sv >= pending[k].dest &&
                      sv < pending[k].dest + pending[k].comps) {
                     cur_dead -= pending[k].dead;
                     pending[k].active = false;
                  }
               }
            }
         }
         if (!a9_dst_is_ssa(ins->dst) || ins->dst.comps <= 1 ||
             apple9_ra_value_is_mem(spill, ins->dst.value) ||
             !apple9_ra_async(ins))
            continue;

         unsigned dead = 0;
         for (unsigned c = 0; c < ins->dst.comps; ++c) {
            if (ins->dst.value + c < vcount &&
                !BITSET_TEST(used, ins->dst.value + c))
               dead++;
         }
         if (!dead)
            continue;

         if (pending[next_slot].active)
            cur_dead -= pending[next_slot].dead;
         pending[next_slot].dest = ins->dst.value;
         pending[next_slot].comps = ins->dst.comps;
         pending[next_slot].dead = (uint8_t)dead;
         pending[next_slot].active = true;
         next_slot = (next_slot + 1u) % ARRAY_SIZE(pending);
         cur_dead += dead;
         peak_dead = MAX2(peak_dead, cur_dead);
      }
   }

   ralloc_free(used);
   return MIN2(peak_dead, 18u);
}

static void
a9_add_fma_peer_dir(struct a9_fma_peers *peers, uint32_t a, uint32_t b,
                    unsigned weight)
{
   struct a9_fma_peers *fp = &peers[a];
   for (unsigned k = 0; k < fp->count; ++k) {
      if (fp->peer[k] == b) {
         unsigned nw = (unsigned)fp->weight[k] + weight;
         fp->weight[k] = (uint8_t)MIN2(nw, 255u);
         return;
      }
   }
   if (fp->count < A9_FMA_MAX_PEERS) {
      fp->peer[fp->count] = b;
      fp->weight[fp->count] = (uint8_t)MIN2(weight, 255u);
      fp->count++;
      return;
   }
   /* Replace lowest-weight peer if the new edge is strictly stronger. */
   unsigned min_idx = 0;
   for (unsigned k = 1; k < A9_FMA_MAX_PEERS; ++k) {
      if (fp->weight[k] < fp->weight[min_idx])
         min_idx = k;
   }
   if (weight > fp->weight[min_idx]) {
      fp->peer[min_idx] = b;
      fp->weight[min_idx] = (uint8_t)MIN2(weight, 255u);
   }
}

static bool
a9_instr_compact_alu_eligible(const struct agx_apple9_vir_instr *ins)
{
   if (ins->saturate)
      return false;
   switch (ins->op) {
   case AGX_APPLE9_VIR_FMA:
   case AGX_APPLE9_VIR_HFMA: {
      if (ins->nr_srcs < 3)
         return false;
      for (unsigned s = 0; s < 3; ++s) {
         struct a9_src src = ins->srcs[s];
         if (src.abs || src.neg || src.half)
            return false;
      }
      if (!a9_src_is_reg(ins->srcs[0]) || !a9_src_is_reg(ins->srcs[2]))
         return false;
      if (ins->srcs[1].kind == A9_LOC_IMM && (ins->srcs[1].value >> 31))
         return false;
      return true;
   }
   case AGX_APPLE9_VIR_FADD:
   case AGX_APPLE9_VIR_FMUL:
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(ins, s);
         if (!a9_src_is_reg(src) || src.abs || src.neg || src.hi)
            return false;
      }
      return true;
   case AGX_APPLE9_VIR_IAND:
   case AGX_APPLE9_VIR_IOR:
   case AGX_APPLE9_VIR_IXOR:
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(ins, s);
         if (!a9_src_is_reg(src) || src.abs || src.neg)
            return false;
      }
      return true;
   case AGX_APPLE9_VIR_MOV:
      return true;
   case AGX_APPLE9_VIR_IOR_UNIFORM:
      return ins->nr_srcs == 0;
   case AGX_APPLE9_VIR_IMM:
      return ins->immediate <= 0x7fu;
   case AGX_APPLE9_VIR_GET_SR:
      return ins->u.sr.kind != AGX_APPLE9_GET_SR_SYNC;
   case AGX_APPLE9_VIR_F2F16:
   case AGX_APPLE9_VIR_F2BF:
      return true;
   default:
      return false;
   }
}

/* =========================================================================
 * Main Entry Points: apple9_ra_allocate_native() & agx_apple9_allocate_shared()
 * ========================================================================= */

static unsigned
a9_compute_assign_bound(const struct agx_apple9_vir_program *program,
                        const struct apple9_ra_spill_state *spill,
                        unsigned effective_demand, unsigned spill_headroom,
                        unsigned max_gprs, void *memctx)
{
   unsigned async_dead_pad = a9_calc_async_dead_gprs(program, spill, memctx);
   unsigned target_demand =
      MIN2(MAX2(effective_demand + async_dead_pad + spill_headroom, 6u),
           max_gprs);
   unsigned tier_gprs =
      agx_occupancy_for_register_count(2u * target_demand).max_registers / 2u;
   if (tier_gprs > 64u && target_demand <= 64u)
      tier_gprs = 64u;
   tier_gprs = MIN2(tier_gprs, max_gprs);
   return MIN2(MAX2(target_demand, tier_gprs), max_gprs);
}

static bool
a9_prepare_scheduled(struct agx_apple9_vir_program *program,
                     const struct apple9_ra_assign_options *opts,
                     struct apple9_ra_liveness_info *liveness_out,
                     struct apple9_ra_assign_result *res)
{
   if (!program->blocks || program->instruction_count == 0)
      return true;

   /* Step 1: Logical CFG (canonical VIR_PHI is emitted directly by lowering). */
   if (program->num_cfg_blocks == 0 && !agx_apple9_vir_build_logical_cfg(program)) {
      res->error = "out of memory building logical CFG";
      return false;
   }

   if (!a9_strip_atomic_results(program)) {
      res->error = "out of memory stripping atomic results";
      return false;
   }
   if (!a9_eliminate_identity_copies(program)) {
      res->error = "out of memory eliminating identity copies";
      return false;
   }

   /* Step 2: Pre-RA tuple canonicalization (with 16-entry reuse cache +
    * retain_mask) and AGX_APPLE9_OPERAND_CLOBBER copy insertion. */
   if (!a9_prepare_tuples_and_clobbers(program, NULL, true, &res->error))
      return false;

   /* Step 3: Pre-RA DCE, optional SSA validation, and pressure/latency DAG
    * scheduling + CFG liveness. */
   if (!opts->skip_dce && !apple9_ra_dce(program)) {
      res->error = "out of memory in pre-RA DCE";
      return false;
   }
   if (opts->validate && !apple9_ra_validate_ssa(program, &res->validate_err)) {
      res->error = res->validate_err.message;
      return false;
   }
   if (!opts->skip_schedule) {
      struct apple9_ra_sched_options sched_opts = {
         .latency = opts->latency_schedule,
         .rejected_pressure_increase = 0,
         .liveness_out = liveness_out,
      };
      if (!apple9_ra_pressure_schedule_opts(program, &sched_opts)) {
         res->error = "out of memory in pressure/latency scheduler";
         return false;
      }
   } else if (liveness_out && !apple9_ra_liveness(program, liveness_out)) {
      res->error = "out of memory in liveness analysis";
      return false;
   }

   /* Step 3b: Allocate physical publication slots (cr0..cr255) in the final
    * scheduled instruction order so independent PUBLICATION_TUPLE /
    * TEXTURE_SAMPLE pairs scheduled as concurrent waves get disjoint cr-regs. */
   bool has_ssa_pubs = false;
   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (agx_apple9_vir_publishes(ins) && a9_dst_is_ssa(ins->dst)) {
         has_ssa_pubs = true;
         break;
      }
   }
   if (has_ssa_pubs) {
      unsigned prev_icount = program->instruction_count;
      unsigned prev_vcount = program->value_count;
      if (!agx_apple9_allocate_publications(program, &res->error))
         return false;
      if (liveness_out &&
          (program->instruction_count != prev_icount ||
           program->value_count != prev_vcount)) {
         apple9_ra_liveness_finish(liveness_out);
         if (!apple9_ra_liveness(program, liveness_out)) {
            res->error = "out of memory refreshing liveness after publication allocation";
            return false;
         }
      }
   }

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

   uint32_t *mem_slot_u32 = NULL;
   uint16_t *mem_slot_u16 = NULL;
   unsigned frame_words = 0;
   void *memctx = ralloc_context(NULL);
   if (!memctx) {
      res->error = "out of memory allocating RA context";
      return false;
   }
   struct a9_ra_ctx rctx = {0};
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

   unsigned min_single = 0;
   unsigned effective_demand =
      a9_calc_gpr_demand(program, cur_liveness, &spill_state, reserved, &min_single);

   unsigned spill_target = max_gprs;
   if (opts.force_spill) {
      unsigned spill_res = MAX2(reserved, APPLE9_RA_SPILL_RESERVED_GPRS);
      unsigned floor_gprs = MAX2(min_single + spill_res, 12u);
      floor_gprs = ALIGN_POT(floor_gprs, 4u);
      unsigned forced_target = MIN2(floor_gprs + opts.spill_headroom, max_gprs);
      if (forced_target < spill_target)
         spill_target = forced_target;
      unsigned min_bound = floor_gprs + opts.spill_headroom;
      if (min_bound < max_gprs)
         max_gprs = min_bound;
   } else if (opts.spill_headroom > 0) {
      unsigned spill_res = MAX2(reserved, APPLE9_RA_SPILL_RESERVED_GPRS);
      unsigned floor = MAX2(min_single + spill_res, 12u);
      if (max_gprs > floor + opts.spill_headroom)
         spill_target = max_gprs - opts.spill_headroom;
      else if (max_gprs > floor)
         spill_target = floor;
   }

   if (!a9_validate_constraint_windows(program, &spill_state, reserved, max_gprs,
                                       &res->error))
      goto cleanup;

   bool need_spill = (effective_demand > spill_target) || opts.force_spill;
   if (need_spill) {
      unsigned spill_reserved = MAX2(reserved, APPLE9_RA_SPILL_RESERVED_GPRS);
      struct apple9_ra_spill_options sopts = apple9_ra_spill_default_options();
      sopts.max_gprs = spill_target;
      sopts.reserved_gprs = reserved;
      sopts.spill_reserved_gprs = spill_reserved;
      sopts.disable_uniform_remat = opts.disable_uniform_remat;
      sopts.spill_partial_phi_sources = true;
      sopts.hoist_loop_invariant = true;
      sopts.track_spill_homes = true;

      if (!apple9_ra_spill(program, &spill_state, &sopts)) {
         if (spill_state.oom) {
            res->error = "out of memory in Braun-Hack spiller";
         } else {
            if (spill_target < max_gprs)
               res->needs_spill_headroom = true;
            res->error = "Braun-Hack spiller failed";
         }
         goto cleanup;
      }
      res->has_spills = spill_state.has_spills;
      if (spill_state.has_spills)
         reserved = spill_reserved;

      /* Re-canonicalize any multi-word source tuple split by reload. */
      if (!a9_prepare_tuples_and_clobbers(program, &spill_state, false,
                                          &res->error))
         goto cleanup;

      if (!a9_validate_constraint_windows(program, &spill_state, reserved,
                                          max_gprs, &res->error))
         goto cleanup;

      apple9_ra_liveness_finish(&liveness);
      if (!apple9_ra_liveness(program, &liveness)) {
         res->error = "out of memory in post-spill liveness";
         goto cleanup;
      }
      cur_liveness = &liveness;
      effective_demand = a9_calc_gpr_demand(program, cur_liveness, &spill_state,
                                            reserved, NULL);
      if (effective_demand > max_gprs) {
         res->needs_spill_headroom = true;
         res->error = "post-spill tuple canonicalization exceeded GPR budget";
         goto cleanup;
      }

      if (spill_state.has_spills) {
         mem_slot_u32 =
            malloc(MAX2(program->value_count, 1u) * sizeof(*mem_slot_u32));
         if (!mem_slot_u32) {
            res->error = "out of memory allocating spill slot map";
            goto cleanup;
         }
         bool color_oom = false;
         if (!apple9_ra_spill_coalesce_color_ex(program, &spill_state,
                                                mem_slot_u32, &frame_words,
                                                &color_oom)) {
            res->error =
               color_oom ? "out of memory coloring spill slots"
                         : "spill slot coloring exceeded 32 KiB scratch frame";
            goto cleanup;
         }
         if (apple9_ra_spill_scratch_bytes(program, frame_words) >
             AGX_APPLE9_MAX_SCRATCH_BYTES) {
            res->error = "Apple9 scratch frame exceeds 32 KiB limit";
            goto cleanup;
         }
         /* High-offset PRIVATE_LOAD (word >= 1024) and PRIVATE_STORE
          * (word >= 2048) spills need r2 (A9_SPILL_INDEX_REG). Reclaim r2
          * whenever the spill frame fits in compact FILL (< 1024 words = 4 KiB). */
         if (frame_words < AGX_APPLE9_FILL_WORD_COUNT) {
            unsigned shrunk = MAX2(opts.reserved_gprs, 2u);
            if (shrunk < reserved) {
               reserved = shrunk;
               effective_demand = a9_calc_gpr_demand(
                  program, cur_liveness, &spill_state, reserved, NULL);
            }
         }
      }
   }

   /* Step 5: Build dominance-order assignment structures (phi_web,
    * preferences, collect/export hints, scarcity & scarcity_floor). */
   const unsigned num_blocks = program->num_cfg_blocks;
   const unsigned orig_vcount = program->value_count;
   const unsigned valloc = MAX2(orig_vcount, 1u);

   /* Round up effective demand to the Apple9 (G16G) occupancy tier ceiling when
    * using the default full register file so coalescing and async-WAW avoidance
    * never cross a real sub-45 occupancy cliff (18/24/28/32/36/40/44 GPRs).
    * Include simultaneously in-flight dead async destination lanes so back-to-back
    * vec4 texture/load issue does not hit WAW WAIT stalls, and cap demand <= 64
    * on the flat 45..96 shelf at 64 GPRs to preserve 4B compact ALU (r0..r63). */
   unsigned assign_bound = max_gprs;
   if (opts.max_gprs == 0 && !opts.force_spill &&
       effective_demand <= max_gprs) {
      assign_bound = a9_compute_assign_bound(program, &spill_state,
                                             effective_demand,
                                             opts.spill_headroom, max_gprs,
                                             memctx);
   }

   rctx.memctx = memctx;
   rctx.program = program;
   rctx.spill = &spill_state;
   rctx.liveness = cur_liveness;
   rctx.num_cfg_blocks = num_blocks;
   rctx.orig_vcount = orig_vcount;
   rctx.bound = assign_bound;
   rctx.reserved = reserved;
   rctx.demand = MIN2(effective_demand, assign_bound);
   rctx.cost_constraints = opts.cost_register_constraints;
   rctx.affinity_ssa = UINT32_MAX;
   rctx.affinity_reg = UINT_MAX;
   memset(rctx.reg_pref_index, 0xff, sizeof(rctx.reg_pref_index));
   rctx.reg_prefs_count = 0;
   util_dynarray_init(&rctx.active_splits, memctx);

   rctx.cfg_blocks =
      rzalloc_array(memctx, struct agx_apple9_block *, num_blocks);
   rctx.cur_ssa = ralloc_array(memctx, uint32_t, valloc);
   rctx.block_splits_out =
      rzalloc_array(memctx, struct util_dynarray, num_blocks);
   rctx.block_synth_phis =
      rzalloc_array(memctx, struct util_dynarray, num_blocks);
   rctx.block_visited = rzalloc_array(memctx, bool, num_blocks);
   rctx.collect_refs =
      rzalloc_array(memctx, struct a9_collect_ref *, valloc);
   rctx.precolor_hint = ralloc_array(memctx, uint8_t, valloc);
   if (!rctx.cfg_blocks || !rctx.cur_ssa || !rctx.block_splits_out ||
       !rctx.block_synth_phis || !rctx.block_visited || !rctx.collect_refs ||
       !rctx.precolor_hint || !a9_ra_ensure_val_cap(&rctx, valloc)) {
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

   /* Track constant IMM values for coalescing web sizing. */
   BITSET_WORD *constants = BITSET_RZALLOC(memctx, valloc);
   if (!constants) {
      res->error = "out of memory allocating RA bitsets";
      goto cleanup;
   }

   uint32_t *collect_uses = rzalloc_array(memctx, uint32_t, valloc);
   if (!collect_uses) {
      res->error = "out of memory allocating collect use counts";
      goto cleanup;
   }
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *ins =
              agx_apple9_block_first_instr(rctx.cfg_blocks[bi]);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op != AGX_APPLE9_VIR_COLLECT && ins->op != AGX_APPLE9_VIR_PHI) {
            for (unsigned s = 0; s < ins->nr_srcs; ++s) {
               struct a9_src src = a9_src_at(ins, s);
               if (a9_src_is_ssa(src) && src.value < orig_vcount)
                  collect_uses[src.value]++;
            }
         }
         if (ins->op == AGX_APPLE9_VIR_IMM && a9_dst_is_ssa(ins->dst) &&
             ins->dst.value < orig_vcount && ins->dst.comps == 1)
            BITSET_SET(constants, ins->dst.value);
      }
   }

   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *ins =
              agx_apple9_block_first_instr(rctx.cfg_blocks[bi]);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op != AGX_APPLE9_VIR_COLLECT || ins->nr_srcs < 2 ||
             ins->nr_srcs > 4)
            continue;
         /* Skip self-duplicate tuples where a single scalar would need two
          * distinct GPR positions simultaneously. */
         bool has_dup = false;
         for (unsigned a = 0; a < ins->nr_srcs && !has_dup; ++a) {
            for (unsigned b = a + 1; b < ins->nr_srcs; ++b) {
               if (ins->srcs[a].value == ins->srcs[b].value) {
                  has_dup = true;
                  break;
               }
            }
         }
         if (has_dup)
            continue;

         unsigned w =
            (a9_dst_is_ssa(ins->dst) && ins->dst.value < orig_vcount &&
             collect_uses[ins->dst.value] > 0)
               ? collect_uses[ins->dst.value]
               : 1u;
         for (unsigned s = 0; s < ins->nr_srcs; ++s) {
            uint32_t sv = ins->srcs[s].value;
            if (sv >= orig_vcount)
               continue;
            struct a9_collect_ref *found = NULL;
            unsigned list_len = 0;
            for (struct a9_collect_ref *r = rctx.collect_refs[sv]; r; r = r->next) {
               list_len++;
               bool match = r->nr_srcs == ins->nr_srcs &&
                            r->dest_components == ins->dst.comps;
               for (unsigned k = 0; k < ins->nr_srcs && match; ++k)
                  match = (r->src[k] == ins->srcs[k].value);
               if (match) {
                  found = r;
                  break;
               }
            }
            if (found) {
               found->weight += w;
            } else if (list_len < 8) {
               struct a9_collect_ref *nr =
                  ralloc(memctx, struct a9_collect_ref);
               if (nr) {
                  nr->nr_srcs = ins->nr_srcs;
                  nr->dest_components = ins->dst.comps;
                  for (unsigned k = 0; k < ins->nr_srcs; ++k)
                     nr->src[k] = ins->srcs[k].value;
                  nr->weight = w;
                  nr->next = rctx.collect_refs[sv];
                  rctx.collect_refs[sv] = nr;
               }
            }
         }
      }
   }

   /* Collect general pre-color affinity hints from ENTRY_REG preloads and
    * fixed-register live_out sinks. */
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *ins =
              agx_apple9_block_first_instr(rctx.cfg_blocks[bi]);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op == AGX_APPLE9_VIR_ENTRY_REG && a9_dst_is_ssa(ins->dst) &&
             ins->dst.value < orig_vcount && ins->immediate < max_gprs)
            rctx.precolor_hint[ins->dst.value] = (uint8_t)ins->immediate;
      }
   }
   for (unsigned k = 0; k < program->live_out_count; ++k) {
      uint32_t v = program->live_out[k];
      if (v < orig_vcount &&
          program->live_out_reg[k] != AGX_APPLE9_PHYS_INVALID &&
          rctx.precolor_hint[v] == AGX_APPLE9_PHYS_INVALID)
         rctx.precolor_hint[v] = program->live_out_reg[k];
   }

   /* Build unified coalescing web (non-interfering union-find + edge/dead-group
    * preferences over both VIR_PHI edges and same-class GPR VIR_MOVs). */
   unsigned nr_web_members = orig_vcount;
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *ins =
              agx_apple9_block_first_instr(rctx.cfg_blocks[bi]);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op == AGX_APPLE9_VIR_PHI) {
            unsigned ns = agx_apple9_vir_nr_srcs(ins);
            for (unsigned s = 0; s < ns; ++s) {
               uint32_t sv = agx_apple9_vir_src(ins, s);
               if (sv < orig_vcount && BITSET_TEST(constants, sv))
                  nr_web_members++;
            }
         } else if (ins->op == AGX_APPLE9_VIR_MOV &&
                    ins->dst.comps == 1 && ins->nr_srcs == 1) {
            uint32_t sv = ins->srcs[0].value;
            if (sv < orig_vcount && BITSET_TEST(constants, sv))
               nr_web_members++;
         }
      }
   }

   unsigned web_alloc = MAX2(nr_web_members, 1u);
   rctx.phi_web = rzalloc_array(memctx, struct a9_phi_web_node, web_alloc);
   rctx.web_members =
      rzalloc_array(memctx, struct a9_phi_web_members, web_alloc);
   rctx.phi_prefs =
      rzalloc_array(memctx, struct a9_phi_preference *, valloc);
   rctx.dead_groups =
      rzalloc_array(memctx, struct a9_phi_dead_group *, valloc);
   rctx.phi_weights = rzalloc_array(memctx, uint64_t, valloc);
   void *graph_ctx = ralloc_context(memctx);
   struct u_sparse_bitset *phi_interf =
      graph_ctx
         ? build_phi_web_interference(program, rctx.cfg_blocks, cur_liveness,
                                      &spill_state, constants, graph_ctx)
         : NULL;
   if (!rctx.phi_web || !rctx.web_members || !rctx.phi_prefs ||
       !rctx.dead_groups || !rctx.phi_weights || !graph_ctx || !phi_interf) {
      res->error = "out of memory building phi web";
      goto cleanup;
   }

   for (unsigned i = 0; i < web_alloc; ++i) {
      rctx.phi_web[i].parent = i;
      rctx.web_members[i] = (struct a9_phi_web_members){i, i, UINT32_MAX, 1, NULL};
   }

   unsigned next_const_member = orig_vcount;
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *ins =
              agx_apple9_block_first_instr(rctx.cfg_blocks[bi]);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op == AGX_APPLE9_VIR_PHI) {
            uint32_t dv = ins->dst.value;
            bool d_mem = apple9_ra_value_is_mem(&spill_state, dv);
            unsigned ns = agx_apple9_vir_nr_srcs(ins);
            for (unsigned s = 0; s < ns; ++s) {
               uint32_t sv = agx_apple9_vir_src(ins, s);
               if (sv >= orig_vcount)
                  continue;
               unsigned member =
                  BITSET_TEST(constants, sv) ? next_const_member++ : sv;
               if (d_mem || apple9_ra_value_is_mem(&spill_state, sv))
                  continue;
               phi_web_union_noninterfering(rctx.phi_web, rctx.web_members,
                                            phi_interf, orig_vcount, dv, member);
            }
         } else if (ins->op == AGX_APPLE9_VIR_MOV &&
                    ins->dst.comps == 1 && ins->nr_srcs == 1) {
            uint32_t dv = ins->dst.value;
            uint32_t sv = ins->srcs[0].value;
            if (dv >= orig_vcount || sv >= orig_vcount)
               continue;
            unsigned member =
               BITSET_TEST(constants, sv) ? next_const_member++ : sv;
            if (!a9_dst_is_ssa(ins->dst) ||
                apple9_ra_value_is_mem(&spill_state, dv) ||
                apple9_ra_value_is_mem(&spill_state, sv))
               continue;
            phi_web_union_noninterfering(rctx.phi_web, rctx.web_members,
                                         phi_interf, orig_vcount, dv, member);
         }
      }
   }

   /* Compute loop nesting depth per CFG block for phi/move edge weighting. */
   unsigned *depth = rzalloc_array(memctx, unsigned, num_blocks);
   if (!depth) {
      res->error = "out of memory computing loop depths";
      goto cleanup;
   }
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *hdr = rctx.cfg_blocks[bi];
      if (!hdr->loop_header)
         continue;
      unsigned end = bi;
      for (unsigned p = 0; p < hdr->num_cfg_preds; ++p)
         end = MAX2(end, hdr->cfg_preds[p]->cfg_index);
      for (unsigned b = bi; b <= end; ++b)
         depth[b]++;
   }

   unsigned next_const_pref = orig_vcount;
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *blk = rctx.cfg_blocks[bi];
      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(blk);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op == AGX_APPLE9_VIR_PHI) {
            uint32_t dv = ins->dst.value;
            bool d_mem = apple9_ra_value_is_mem(&spill_state, dv);
            for (unsigned p = 0; p < blk->num_cfg_preds; ++p) {
               struct agx_apple9_block *pred = blk->cfg_preds[p];
               uint32_t sv = agx_apple9_vir_src(ins, p);
               if (sv >= orig_vcount)
                  continue;
               unsigned cmember =
                  BITSET_TEST(constants, sv) ? next_const_pref++ : UINT_MAX;
               if (d_mem || apple9_ra_value_is_mem(&spill_state, sv))
                  continue;

               uint64_t weight = 1ull << (3u * MIN2(depth[pred->cfg_index], 6u));
               bool redefined = false;
               for (struct agx_apple9_vir_instr *o =
                       agx_apple9_block_first_instr(blk);
                    o; o = agx_apple9_instr_next(o)) {
                  if (a9_is_block_entry_prefix(o))
                     continue;
                  if (o->op != AGX_APPLE9_VIR_PHI)
                     break;
                  redefined |= (o->dst.value == sv);
               }
               bool dead = redefined ||
                           !u_sparse_bitset_test(&cur_liveness->live_in[bi], sv);
               if (dead && !u_sparse_bitset_test(&phi_interf[sv], dv)) {
                  struct a9_phi_dead_group *g = rctx.dead_groups[sv];
                  while (g && (g->succ != blk || g->pred != pred))
                     g = g->next;
                  if (!g) {
                     g = rzalloc(memctx, struct a9_phi_dead_group);
                     if (!g) {
                        ralloc_free(graph_ctx);
                        res->error = "out of memory allocating phi dead group";
                        goto cleanup;
                     }
                     *g = (struct a9_phi_dead_group){
                        rctx.dead_groups[sv], blk, pred, NULL, weight};
                     rctx.dead_groups[sv] = g;
                  }
                  struct a9_phi_dead_dest *dd =
                     ralloc(memctx, struct a9_phi_dead_dest);
                  if (!dd) {
                     ralloc_free(graph_ctx);
                     res->error = "out of memory allocating phi dead dest";
                     goto cleanup;
                  }
                  *dd = (struct a9_phi_dead_dest){g->dests, dv};
                  g->dests = dd;
               }

               struct a9_phi_preference *fwd =
                  ralloc(memctx, struct a9_phi_preference);
               struct a9_phi_preference *rev =
                  ralloc(memctx, struct a9_phi_preference);
               if (!fwd || !rev) {
                  ralloc_free(graph_ctx);
                  res->error = "out of memory allocating phi preferences";
                  goto cleanup;
               }
               *fwd = (struct a9_phi_preference){rctx.phi_prefs[dv], sv, weight};
               *rev = (struct a9_phi_preference){rctx.phi_prefs[sv], dv, weight};
               rctx.phi_prefs[dv] = fwd;
               rctx.phi_prefs[sv] = rev;
               rctx.phi_weights[sv] += weight;
               rctx.phi_weights[dv] += weight;
               if (cmember != UINT_MAX)
                  rctx.web_members[cmember].constant = fwd;
            }
         } else if (ins->op == AGX_APPLE9_VIR_MOV &&
                    ins->dst.comps == 1 && ins->nr_srcs == 1) {
            uint32_t dv = ins->dst.value;
            uint32_t sv = ins->srcs[0].value;
            if (dv >= orig_vcount || sv >= orig_vcount)
               continue;
            unsigned cmember =
               BITSET_TEST(constants, sv) ? next_const_pref++ : UINT_MAX;
            if (!a9_dst_is_ssa(ins->dst) ||
                apple9_ra_value_is_mem(&spill_state, dv) ||
                apple9_ra_value_is_mem(&spill_state, sv))
               continue;
            uint64_t weight = 1ull << (3u * MIN2(depth[bi], 6u));
            struct a9_phi_preference *fwd =
               ralloc(memctx, struct a9_phi_preference);
            struct a9_phi_preference *rev =
               ralloc(memctx, struct a9_phi_preference);
            if (!fwd || !rev) {
               ralloc_free(graph_ctx);
               res->error = "out of memory allocating mov preferences";
               goto cleanup;
            }
            *fwd = (struct a9_phi_preference){rctx.phi_prefs[dv], sv, weight};
            *rev = (struct a9_phi_preference){rctx.phi_prefs[sv], dv, weight};
            rctx.phi_prefs[dv] = fwd;
            rctx.phi_prefs[sv] = rev;
            rctx.phi_weights[sv] += weight;
            rctx.phi_weights[dv] += weight;
            if (cmember != UINT_MAX)
               rctx.web_members[cmember].constant = fwd;
         }
      }
   }
   ralloc_free(graph_ctx);

   /* Build soft 3-bank register-file bank-conflict peers (r % 3) for 3-source
    * FMA/HFMA operands and compact-ALU r0..r63 preferences (protecting 4B
    * compact encodings and the 16 KiB L1I cliff when bound > 64). */
   rctx.fma_peers = rzalloc_array(memctx, struct a9_fma_peers, web_alloc);
   rctx.fma_peers_count = rctx.fma_peers ? web_alloc : 0;
   if (rctx.bound > 64u)
      rctx.compact_alu = BITSET_RZALLOC(memctx, valloc);
   if (rctx.fma_peers || rctx.compact_alu) {
      for (unsigned bi = 0; bi < num_blocks; ++bi) {
         unsigned mult = depth[bi] > 0 ? 2u : 1u;
         for (struct agx_apple9_vir_instr *ins =
                 agx_apple9_block_first_instr(rctx.cfg_blocks[bi]);
              ins; ins = agx_apple9_instr_next(ins)) {
            if (rctx.fma_peers &&
                (ins->op == AGX_APPLE9_VIR_FMA ||
                 ins->op == AGX_APPLE9_VIR_HFMA) &&
                ins->nr_srcs >= 2) {
               uint32_t g[3] = {
                  AGX_APPLE9_VREG_INVALID,
                  AGX_APPLE9_VREG_INVALID,
                  AGX_APPLE9_VREG_INVALID,
               };
               for (unsigned slot = 0; slot < 3 && slot < ins->nr_srcs; ++slot) {
                  struct a9_src src = ins->srcs[slot];
                  if (!a9_src_is_ssa(src))
                     continue;
                  uint32_t sv = src.value;
                  if (sv < orig_vcount &&
                      !apple9_ra_value_is_mem(&spill_state, sv)) {
                     unsigned root = phi_web_find(rctx.phi_web, sv);
                     if (root < rctx.fma_peers_count)
                        g[slot] = root;
                  }
               }
               /* Apple9 G16G has a 3-bank (r % 3) register file where
                * (src1, src2) is the critical read-port bank-conflict pair;
                * weight it highest and insert it first so it dominates peer
                * slots, while still avoiding (src0, src1) and (src0, src2)
                * collisions when a free bank is available. */
               if (g[1] != AGX_APPLE9_VREG_INVALID &&
                   g[2] != AGX_APPLE9_VREG_INVALID && g[1] != g[2]) {
                  a9_add_fma_peer_dir(rctx.fma_peers, g[1], g[2], 4u * mult);
                  a9_add_fma_peer_dir(rctx.fma_peers, g[2], g[1], 4u * mult);
               }
               if (g[0] != AGX_APPLE9_VREG_INVALID &&
                   g[1] != AGX_APPLE9_VREG_INVALID && g[0] != g[1]) {
                  a9_add_fma_peer_dir(rctx.fma_peers, g[0], g[1], 1u * mult);
                  a9_add_fma_peer_dir(rctx.fma_peers, g[1], g[0], 1u * mult);
               }
               if (g[0] != AGX_APPLE9_VREG_INVALID &&
                   g[2] != AGX_APPLE9_VREG_INVALID && g[0] != g[2]) {
                  a9_add_fma_peer_dir(rctx.fma_peers, g[0], g[2], 1u * mult);
                  a9_add_fma_peer_dir(rctx.fma_peers, g[2], g[0], 1u * mult);
               }
            }

            if (rctx.compact_alu && a9_instr_compact_alu_eligible(ins)) {
               if (a9_dst_is_ssa(ins->dst) &&
                   ins->dst.comps == 1 && ins->dst.value < orig_vcount &&
                   !apple9_ra_value_is_mem(&spill_state, ins->dst.value))
                  BITSET_SET(rctx.compact_alu, ins->dst.value);
               for (unsigned s = 0; s < ins->nr_srcs; ++s) {
                  struct a9_src src = a9_src_at(ins, s);
                  if (a9_src_is_ssa(src) && src.value < orig_vcount &&
                      !apple9_ra_value_is_mem(&spill_state, src.value))
                     BITSET_SET(rctx.compact_alu, src.value);
               }
            }
         }
      }
   }

   /* Build soft operand preferences, bank scarcity, and scarcity_floor. */
   if (rctx.cost_constraints) {
      rctx.preferred =
         ralloc_array(memctx, struct a9_gpr_constraint, valloc);
      if (!rctx.preferred) {
         res->error = "out of memory allocating constraint preferences";
         goto cleanup;
      }
      for (unsigned v = 0; v < valloc; ++v) {
         rctx.preferred[v] = (struct a9_gpr_constraint){
            .max = (uint8_t)(max_gprs - 1u)};
      }

      for (unsigned bi = 0; bi < num_blocks; ++bi) {
         for (struct agx_apple9_vir_instr *ins =
                 agx_apple9_block_first_instr(rctx.cfg_blocks[bi]);
              ins; ins = agx_apple9_instr_next(ins)) {
            if (agx_apple9_vir_is_pseudo(ins) ||
                ins->op == AGX_APPLE9_VIR_ENTRY_REG)
               continue;

            if (a9_dst_is_ssa(ins->dst) &&
                ins->dst.comps > 0 &&
                !apple9_ra_value_is_mem(&spill_state, ins->dst.value)) {
               struct a9_gpr_constraint dc = a9_dest_constraint(program, ins);
               unsigned end = MIN2((unsigned)dc.max + ins->dst.comps, max_gprs);
               /* Only protect genuinely tight windows (r0..r15 / r0..r31);
                * inflating scarcity across r0..r63 steers unconstrained defs
                * into r64..r95, breaking 4B MOV (dst < 64) and compact ALU. */
               if (end > 0 && end <= 32u) {
                  unsigned weight = DIV_ROUND_UP(max_gprs, end);
                  for (unsigned r = 0; r < end; ++r)
                     rctx.scarcity[r] += weight;
               }
            }

            for (unsigned s = 0; s < ins->nr_srcs; ) {
               unsigned w = apple9_ra_source_width(ins, s);
               struct a9_src src = a9_src_at(ins, s);
               if (a9_src_is_ssa(src) && src.value < orig_vcount &&
                   !apple9_ra_value_is_mem(&spill_state, src.value)) {
                  uint32_t sv = src.value;
                  struct a9_gpr_constraint sc =
                     a9_src_constraint(program, ins, s);
                  rctx.preferred[sv].max = MIN2(rctx.preferred[sv].max, sc.max);
                  unsigned end = MIN2((unsigned)sc.max + w, max_gprs);
                  if (end > 0 && end <= 32u) {
                     unsigned weight = DIV_ROUND_UP(max_gprs, end);
                     for (unsigned r = 0; r < end; ++r)
                        rctx.scarcity[r] += weight;
                  }
               }
               s += w;
            }
         }
      }

      for (unsigned w = 1; w <= A9_SCARCITY_MAX_WIDTH; ++w) {
         rctx.scarcity_floor[w][AGX_APPLE9_GPR_COUNT] = UINT_MAX;
         for (int r = (int)AGX_APPLE9_GPR_COUNT - 1; r >= 0; --r) {
            unsigned sum = UINT_MAX;
            if ((unsigned)r + w <= AGX_APPLE9_GPR_COUNT) {
               sum = 0;
               for (unsigned k = 0; k < w; ++k)
                  sum += rctx.scarcity[(unsigned)r + k];
            }
            rctx.scarcity_floor[w][r] =
               MIN2(sum, rctx.scarcity_floor[w][r + 1]);
         }
      }
   }

   /* Step 6: Dominance-order (RPO) SSA register assignment! */
   unsigned *rpo = ralloc_array(memctx, unsigned, num_blocks);
   if (!rpo || !a9_compute_rpo(rctx.cfg_blocks, num_blocks, rpo)) {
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

   /* Refresh liveness/kill_mask if any live-range split occurred. */
   if (rctx.any_split) {
      apple9_ra_liveness_finish(&liveness);
      if (!apple9_ra_liveness(program, &liveness)) {
         res->error = "out of memory in post-assignment liveness refresh";
         goto cleanup;
      }
      cur_liveness = &liveness;
   }

   /* Commit program->reserved_gprs[] and block->live_out. */
   memset(program->reserved_gprs, 0, sizeof(program->reserved_gprs));
   for (unsigned r = 0; r < reserved && r < AGX_APPLE9_GPR_COUNT; ++r)
      program->reserved_gprs[r] = true;

   unsigned live_words = BITSET_WORDS(MAX2(program->value_count, 1u));
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *blk = rctx.cfg_blocks[bi];
      BITSET_WORD *new_in = calloc(live_words, sizeof(BITSET_WORD));
      BITSET_WORD *new_out = calloc(live_words, sizeof(BITSET_WORD));
      if (!new_in || !new_out) {
         free(new_in);
         free(new_out);
         res->error = "out of memory populating block liveness";
         goto cleanup;
      }
      free(blk->live_in);
      free(blk->live_out);
      blk->live_in = new_in;
      blk->live_out = new_out;
      blk->live_words = live_words;
      U_SPARSE_BITSET_FOREACH_SET(&cur_liveness->live_in[bi], v) {
         if (v < program->value_count)
            BITSET_SET(blk->live_in, v);
      }
      U_SPARSE_BITSET_FOREACH_SET(&cur_liveness->live_out[bi], v) {
         if (v < program->value_count)
            BITSET_SET(blk->live_out, v);
      }
   }

   /* Narrow 32-bit spill slots to uint16_t for apple9_ra_assignment. */
   if (spill_state.has_spills) {
      mem_slot_u16 =
         calloc(MAX2(program->value_count, 1u), sizeof(*mem_slot_u16));
      if (!mem_slot_u16) {
         res->error = "out of memory allocating u16 spill slot map";
         goto cleanup;
      }
      for (unsigned v = 0; v < program->value_count; ++v) {
         if (apple9_ra_value_is_mem(&spill_state, v)) {
            if (apple9_ra_value_is_imm(&spill_state, v))
               continue;
            if (v < orig_vcount && mem_slot_u32[v] == UINT32_MAX) {
               /* Dead/DCE'd RA_MEM value with no active definition. */
               BITSET_CLEAR(spill_state.is_mem, v);
               continue;
            }
            assert(v < orig_vcount && mem_slot_u32[v] < APPLE9_RA_MAX_SPILL_SLOTS);
            mem_slot_u16[v] = (uint16_t)mem_slot_u32[v];
         }
      }
   }

   struct apple9_ra_assignment assign = {
      .gpr = rctx.phys,
      .is_mem = spill_state.has_spills ? spill_state.is_mem : NULL,
      .is_imm = spill_state.has_spills ? spill_state.is_imm : NULL,
      .imm_val = spill_state.has_spills ? spill_state.imm_val : NULL,
      .mem_slot = mem_slot_u16,
      .max_mem_slots = spill_state.has_spills ? frame_words : 0u,
      .phis_lowered = false,
   };

   /* Step 7: Lower all VIR_PHI edges via Phase 1C parallel-copy lowerer,
    * strictly honoring `max_gprs` as max_temp_gpr (and keeping VIR_PHI nodes
    * temporarily so post-RA validation can verify every lowered edge). */
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *pred = rctx.cfg_blocks[bi];
      uint64_t actual_live[2] = {0, 0};
      U_SPARSE_BITSET_FOREACH_SET(&cur_liveness->live_out[bi], v) {
         if (v < program->value_count &&
             !apple9_ra_value_is_mem(&spill_state, v) &&
             rctx.phys[v] < AGX_APPLE9_GPR_COUNT)
            gpr_set(actual_live, rctx.phys[v]);
      }
      uint8_t s0 = reserved >= 2
                      ? APPLE9_RA_DEFAULT_SWAP_REG0
                      : (reserved >= 1 ? A9_COPY_REG
                                       : AGX_APPLE9_PHYS_INVALID);
      uint8_t s1 = reserved >= 4
                      ? APPLE9_RA_DEFAULT_SWAP_REG1
                      : (reserved >= 2 ? A9_COPY_REG
                                       : AGX_APPLE9_PHYS_INVALID);
      if (s0 != AGX_APPLE9_PHYS_INVALID && gpr_test(actual_live, s0))
         s0 = AGX_APPLE9_PHYS_INVALID;
      if (s1 != AGX_APPLE9_PHYS_INVALID && gpr_test(actual_live, s1))
         s1 = AGX_APPLE9_PHYS_INVALID;
      struct apple9_ra_pcopy_opts edge_opts = {
         .live_gprs = {actual_live[0], actual_live[1]},
         .scratch_gpr = s0,
         .scratch_gpr2 = s1,
         .max_temp_gpr = (uint8_t)rctx.bound,
         .prefer_swap_2cycle = false,
      };
      for (unsigned r = 0; r < reserved && r < AGX_APPLE9_GPR_COUNT; ++r)
         gpr_set(edge_opts.live_gprs, r);
      if (!apple9_ra_lower_phi_edge(program, pred, NULL, &assign,
                                    &edge_opts)) {
         res->error = "parallel-copy phi-edge lowering failed";
         goto cleanup;
      }
   }
   assign.phis_lowered = true;

   /* Optional Post-RA register-file validation (compact GPR[96]+MEM[n]). */
   if (opts.validate &&
       !apple9_ra_validate_post_ra(program, &assign, &res->validate_err)) {
      res->error = res->validate_err.message;
      goto cleanup;
   }

   unsigned peak_gprs = rctx.reg_count;

   if (opts.keep_ssa_ir) {
      if (opts.phys_out && opts.phys_out_capacity > 0) {
         memcpy(opts.phys_out, rctx.phys,
                MIN2(program->value_count, opts.phys_out_capacity));
      }
      unsigned base_words = apple9_ra_spill_base_words(program);
      unsigned spill_bytes = frame_words ? ALIGN_POT(frame_words * 4u, 16u) : 0u;
      program->max_phys_gpr = rctx.reg_count ? (rctx.reg_count - 1u) : 0u;
      program->peak_live_gprs = peak_gprs;
      program->spill_slots =
         frame_words > base_words ? (spill_bytes / 4u - base_words) : 0u;
      program->scratch_size =
         apple9_ra_spill_scratch_bytes(program, frame_words);

      res->max_phys_gpr = program->max_phys_gpr;
      res->peak_live_gprs = program->peak_live_gprs;
      res->reserved_gprs = reserved;
      res->spill_slots = program->spill_slots;
      res->scratch_size = program->scratch_size;
      success = true;
      goto cleanup;
   }

   /* Step 8: Lower SSA + pseudos + spills to canonical physical VIR in-place. */
   if (!a9_lower_to_physical_vir(program, rctx.phys, &spill_state, mem_slot_u16,
                                 frame_words, reserved, peak_gprs, rctx.bound,
                                 res, &res->error))
      goto cleanup;

   success = true;

cleanup:
   free(rctx.phys);
   free(rctx.orig_ssa);
   free(rctx.last_reg);
   free(rctx.visited);
   free(mem_slot_u32);
   free(mem_slot_u16);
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
      snprintf(validate_msg, sizeof(validate_msg), "%s",
               res->validate_err.message);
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
   unsigned reserved = opts.reserved_gprs;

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
      if (!opts.keep_ssa_ir) {
         struct apple9_ra_spill_state empty_spill;
         apple9_ra_spill_state_init(&empty_spill);
         bool ok = a9_lower_to_physical_vir(program, NULL, &empty_spill, NULL,
                                            0, reserved, 0, max_gprs, res,
                                            &res->error);
         apple9_ra_spill_state_finish(&empty_spill);
         return ok;
      }
      return true;
   }

   struct apple9_ra_liveness_info liveness;
   apple9_ra_liveness_init(&liveness);
   bool ok = a9_prepare_scheduled(program, &opts, &liveness, res) &&
             a9_allocate_prepared(program, &opts, &liveness, res);
   apple9_ra_liveness_finish(&liveness);
   return ok;
}

static bool
a9_is_oom_reason(const char *reason)
{
   return reason && (strstr(reason, "out of memory") != NULL ||
                     strstr(reason, "OOM") != NULL);
}

bool
agx_apple9_allocate_shared(struct agx_apple9_vir_program *program,
                           const char **reason)
{
   if (reason)
      *reason = NULL;
   if (!program) {
      if (reason)
         *reason = "NULL VIR program";
      return false;
   }

   /* Reject unsafe U0 repetition before allocation or scheduling can insert
    * waits that would disguise it as an ordered, but still unqualified, form. */
   if (!agx_apple9_validate_mesh_control(program, reason))
      return false;

   if (!agx_apple9_prepare_publications(program, reason))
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

   unsigned long_dependencies = 0;
   agx_apple9_foreach_instr_global(program, _b, ins)
      long_dependencies += apple9_ra_dependency_delay(ins) > 2;
   const bool first_latency = long_dependencies > 1;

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

   /* Compute exact post-schedule GPR demand once to guide remat policy and
    * decide whether a retry backup clone is even needed. */
   struct apple9_ra_spill_state empty_spill;
   apple9_ra_spill_state_init(&empty_spill);
   unsigned effective_demand =
      a9_calc_gpr_demand(program, &prepared_liveness, &empty_spill, 0, NULL);

   bool may_retry = force_spill || effective_demand > AGX_APPLE9_GPR_COUNT - 4u;
   if (!may_retry) {
      void *tmp_ctx = ralloc_context(NULL);
      unsigned bound =
         tmp_ctx ? a9_compute_assign_bound(program, &empty_spill,
                                           effective_demand, 0,
                                           AGX_APPLE9_GPR_COUNT, tmp_ctx)
                 : AGX_APPLE9_GPR_COUNT;
      ralloc_free(tmp_ctx);
      may_retry = effective_demand + 3u >= bound;
   }
   apple9_ra_spill_state_finish(&empty_spill);

   /* On spilling shaders (effective_demand > 96), remat=false avoids reserving
    * extra GPR headroom for uniform remat chains and wins 70-100% of the time;
    * try it first so spilling shaders finish in a single pass. */
   const bool first_remat = effective_demand <= AGX_APPLE9_GPR_COUNT;

   struct agx_apple9_vir_program backup;
   agx_apple9_vir_init(&backup);
   bool has_backup = false;
   if (may_retry) {
      if (!agx_apple9_vir_clone(&backup, program)) {
         if (reason)
            *reason = "out of memory cloning Apple9 VIR for native RA";
         apple9_ra_liveness_finish(&prepared_liveness);
         return false;
      }
      has_backup = true;
   }

   bool ok = false;
   const char *err = NULL;
   for (unsigned pass = 0; pass < 2 && !ok; ++pass) {
      if (pass == 1 && (!has_backup || a9_is_oom_reason(err) || first_remat))
         break;

      const bool use_remat = (pass == 0) ? first_remat : true;
      unsigned headroom = 0;
      for (unsigned attempt = 0; attempt < 6; ++attempt) {
         if (pass > 0 || attempt > 0) {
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
         opts.cost_register_constraints = false;
         opts.latency_schedule = first_latency;
         opts.disable_uniform_remat = !use_remat;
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
   }

   agx_apple9_vir_finish(&backup);
   apple9_ra_liveness_finish(&prepared_liveness);
   if (!ok && reason)
      *reason = err ? err : "native Apple9 register allocation failed";
   return ok;
}
