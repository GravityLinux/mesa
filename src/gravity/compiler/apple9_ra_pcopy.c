/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "apple9_ra_internal.h"
#include "agx_apple9_builder.h"

#include <stdlib.h>
#include <string.h>

#include "util/macros.h"

#define PCOPY_STACK_PENDING 256u
#define PCOPY_STACK_MEM     256u

struct pcopy_entry {
   struct apple9_ra_loc dst, src;
};

struct pcopy_state {
   struct pcopy_entry *pending;
   unsigned nr_pending;
   unsigned pending_cap;

   /* Compact HREG[256] tracking on stack (zero heap allocation in fastpath).
    * A 32-bit GPR r occupies both halves 2*r (lo) and 2*r + 1 (hi). */
   uint16_t hreg_use[AGX_MAX_HALF_REGISTER_COUNT];
   uint64_t hreg_written[4];
   uint64_t hreg_pending_dest[4];
   uint64_t live_hregs[4];

   /* Tightly sized MEM[mem_count] tracking (stack for <=256 slots). */
   uint16_t *mem_use;
   unsigned mem_count;

   uint8_t scratch_gpr, scratch_gpr2, max_temp_gpr;
   bool prefer_swap_2cycle;

   apple9_ra_pcopy_emit_fn emit;
   void *emit_ctx;
};

static inline bool
loc_equal(struct apple9_ra_loc a, struct apple9_ra_loc b)
{
   return a.kind == b.kind && a.value == b.value;
}

static inline unsigned
loc_use_count(const struct pcopy_state *st, struct apple9_ra_loc loc)
{
   if (loc.kind == APPLE9_RA_LOC_GPR)
      return st->hreg_use[loc.value * 2u] + st->hreg_use[loc.value * 2u + 1u];
   if (loc.kind == APPLE9_RA_LOC_HREG)
      return st->hreg_use[loc.value];
   return loc.kind == APPLE9_RA_LOC_MEM ? st->mem_use[loc.value] : 0u;
}

static inline void
loc_use_delta(struct pcopy_state *st, struct apple9_ra_loc loc, int delta)
{
   if (loc.kind == APPLE9_RA_LOC_GPR) {
      unsigned lo = loc.value * 2u;
      assert(delta > 0 || (st->hreg_use[lo] > 0 && st->hreg_use[lo + 1u] > 0));
      st->hreg_use[lo] = (uint16_t)(st->hreg_use[lo] + delta);
      st->hreg_use[lo + 1u] = (uint16_t)(st->hreg_use[lo + 1u] + delta);
   } else if (loc.kind == APPLE9_RA_LOC_HREG) {
      assert(delta > 0 || st->hreg_use[loc.value] > 0);
      st->hreg_use[loc.value] = (uint16_t)(st->hreg_use[loc.value] + delta);
   } else if (loc.kind == APPLE9_RA_LOC_MEM) {
      assert(delta > 0 || st->mem_use[loc.value] > 0);
      st->mem_use[loc.value] = (uint16_t)(st->mem_use[loc.value] + delta);
   }
}

static bool
hreg_usable_as_temp(const struct pcopy_state *st, unsigned h, unsigned max_hreg,
                    bool persistent)
{
   return h < max_hreg && h < AGX_MAX_HALF_REGISTER_COUNT &&
          st->hreg_use[h] == 0 && !hreg_test(st->hreg_written, h) &&
          (!persistent || !hreg_test(st->hreg_pending_dest, h));
}

static bool
gpr_usable_as_temp(const struct pcopy_state *st, unsigned r, unsigned max_gpr,
                   bool persistent)
{
   return r < max_gpr && r < AGX_MAX_GPR_COUNT &&
          hreg_usable_as_temp(st, r * 2u, max_gpr * 2u, persistent) &&
          hreg_usable_as_temp(st, r * 2u + 1u, max_gpr * 2u, persistent);
}

/* Select a safe temporary 32-bit GPR strictly below `max_gpr`.
 * When `persistent` is false, the temp is consumed within a single lowered
 * transfer (MEM<-MEM or MEM<-IMM), so an unblocked pending-dest GPR may be
 * borrowed. */
static unsigned
find_temp_gpr(const struct pcopy_state *st, unsigned max_gpr, bool persistent)
{
   if (st->scratch_gpr != AGX_APPLE9_PHYS_INVALID &&
       gpr_usable_as_temp(st, st->scratch_gpr, max_gpr, persistent))
      return st->scratch_gpr;
   if (st->scratch_gpr2 != AGX_APPLE9_PHYS_INVALID &&
       gpr_usable_as_temp(st, st->scratch_gpr2, max_gpr, persistent))
      return st->scratch_gpr2;

   unsigned free_limit = MIN2(max_gpr, st->max_temp_gpr);
   for (unsigned r = 0; r < free_limit; ++r) {
      if (!hreg_test_gpr_any(st->live_hregs, r) &&
          !hreg_test_gpr_any(st->hreg_pending_dest, r) &&
          gpr_usable_as_temp(st, r, free_limit, persistent))
         return r;
   }
   if (!persistent) {
      unsigned lim = MIN2(max_gpr, (unsigned)AGX_MAX_GPR_COUNT);
      for (unsigned r = 0; r < lim; ++r) {
         if (hreg_test(st->hreg_pending_dest, r * 2u) &&
             hreg_test(st->hreg_pending_dest, r * 2u + 1u) &&
             gpr_usable_as_temp(st, r, max_gpr, false))
            return r;
      }
   }
   return AGX_APPLE9_PHYS_INVALID;
}

/* Select a safe temporary 16-bit half-register strictly below `max_hreg`. */
static unsigned
find_temp_hreg(const struct pcopy_state *st, unsigned max_hreg, bool persistent)
{
   const uint8_t scratches[2] = { st->scratch_gpr, st->scratch_gpr2 };
   for (unsigned s = 0; s < 2; ++s) {
      if (scratches[s] == AGX_APPLE9_PHYS_INVALID)
         continue;
      for (unsigned hi = 0; hi < 2; ++hi) {
         unsigned h = scratches[s] * 2u + hi;
         if (hreg_usable_as_temp(st, h, max_hreg, persistent))
            return h;
      }
   }

   unsigned free_limit = MIN2(max_hreg, (unsigned)st->max_temp_gpr * 2u);
   for (unsigned h = 0; h < free_limit; ++h) {
      if (!hreg_test(st->live_hregs, h) && !hreg_test(st->hreg_pending_dest, h) &&
          hreg_usable_as_temp(st, h, free_limit, persistent))
         return h;
   }
   if (!persistent) {
      unsigned lim = MIN2(max_hreg, (unsigned)AGX_MAX_HALF_REGISTER_COUNT);
      for (unsigned h = 0; h < lim; ++h) {
         if (hreg_test(st->hreg_pending_dest, h) &&
             hreg_usable_as_temp(st, h, max_hreg, false))
            return h;
      }
   }
   return AGX_APPLE9_PHYS_INVALID;
}

static bool
emit_op(struct pcopy_state *st, enum apple9_ra_pcopy_op_kind kind,
        struct apple9_ra_loc dst, struct apple9_ra_loc src)
{
   if (kind == APPLE9_RA_PCOPY_MOV) {
      assert(dst.kind == APPLE9_RA_LOC_GPR || dst.kind == APPLE9_RA_LOC_HREG ||
             dst.kind == APPLE9_RA_LOC_MEM);
      assert(src.kind == APPLE9_RA_LOC_GPR || src.kind == APPLE9_RA_LOC_HREG ||
             src.kind == APPLE9_RA_LOC_MEM);
      assert(!(dst.kind == APPLE9_RA_LOC_MEM && src.kind == APPLE9_RA_LOC_MEM));
      if (loc_equal(dst, src))
         return true;
   }
   struct apple9_ra_pcopy_op op = { .kind = kind, .dst = dst, .src = src };
   return st->emit(st->emit_ctx, &op);
}

static bool
emit_single_copy(struct pcopy_state *st, const struct pcopy_entry *e)
{
   if (e->src.kind == APPLE9_RA_LOC_IMM) {
      if (e->dst.kind == APPLE9_RA_LOC_GPR || e->dst.kind == APPLE9_RA_LOC_HREG)
         return emit_op(st, APPLE9_RA_PCOPY_MOV_IMM, e->dst, e->src);
      unsigned tmp = find_temp_gpr(st, st->max_temp_gpr, false);
      if (tmp == AGX_APPLE9_PHYS_INVALID)
         return false;
      struct apple9_ra_loc tloc = apple9_ra_loc_gpr(tmp);
      return emit_op(st, APPLE9_RA_PCOPY_MOV_IMM, tloc, e->src) &&
             emit_op(st, APPLE9_RA_PCOPY_MOV, e->dst, tloc);
   }
   if (e->dst.kind == APPLE9_RA_LOC_MEM && e->src.kind == APPLE9_RA_LOC_MEM) {
      unsigned tmp = find_temp_gpr(st, st->max_temp_gpr, false);
      if (tmp == AGX_APPLE9_PHYS_INVALID)
         return false;
      struct apple9_ra_loc tloc = apple9_ra_loc_gpr(tmp);
      return emit_op(st, APPLE9_RA_PCOPY_MOV, tloc, e->src) &&
             emit_op(st, APPLE9_RA_PCOPY_MOV, e->dst, tloc);
   }
   return emit_op(st, APPLE9_RA_PCOPY_MOV, e->dst, e->src);
}

static inline bool
needs_bridge_temp(const struct pcopy_entry *e)
{
   return e->dst.kind == APPLE9_RA_LOC_MEM &&
          (e->src.kind == APPLE9_RA_LOC_MEM || e->src.kind == APPLE9_RA_LOC_IMM);
}

static inline void
finish_pending(struct pcopy_state *st, unsigned idx, bool dec_src)
{
   struct pcopy_entry e = st->pending[idx];
   if (dec_src)
      loc_use_delta(st, e.src, -1);
   if (e.dst.kind == APPLE9_RA_LOC_GPR) {
      hreg_clear_gpr(st->hreg_pending_dest, e.dst.value);
      hreg_set_gpr(st->hreg_written, e.dst.value);
   } else if (e.dst.kind == APPLE9_RA_LOC_HREG) {
      hreg_clear(st->hreg_pending_dest, e.dst.value);
      hreg_set(st->hreg_written, e.dst.value);
   }
   st->pending[idx] = st->pending[--st->nr_pending];
}

static bool
drain_entry(struct pcopy_state *st, unsigned idx)
{
   if (!emit_single_copy(st, &st->pending[idx]))
      return false;
   finish_pending(st, idx, true);
   return true;
}

/* Drain all acyclic (unblocked) copies. Prioritize MEM<-GPR (frees source
 * GPRs) and grouped bridge copies (MEM<-MEM, MEM<-IMM) ahead of GPR<-*. */
static bool
drain_acyclic(struct pcopy_state *st)
{
   bool progress = true;
   while (progress) {
      progress = false;

      /* Pass 1: unblocked MEM <- GPR/HREG (frees register pressure). */
      for (unsigned i = 0; i < st->nr_pending; ) {
         const struct pcopy_entry *e = &st->pending[i];
         if (e->dst.kind == APPLE9_RA_LOC_MEM &&
             (e->src.kind == APPLE9_RA_LOC_GPR || e->src.kind == APPLE9_RA_LOC_HREG) &&
             loc_use_count(st, e->dst) == 0) {
            if (!drain_entry(st, i))
               return false;
            progress = true;
         } else {
            ++i;
         }
      }

      /* Pass 2: unblocked bridge copies (MEM<-MEM, MEM<-IMM), grouped by source
       * so we load/materialize into `tmp` once and fan out stores. */
      for (unsigned i = 0; i < st->nr_pending; ) {
         const struct pcopy_entry *e = &st->pending[i];
         if (needs_bridge_temp(e) && loc_use_count(st, e->dst) == 0) {
            struct apple9_ra_loc src = e->src;
            unsigned tmp = find_temp_gpr(st, st->max_temp_gpr, false);
            if (tmp == AGX_APPLE9_PHYS_INVALID)
               return false;
            struct apple9_ra_loc tloc = apple9_ra_loc_gpr(tmp);
            enum apple9_ra_pcopy_op_kind load_op =
               (src.kind == APPLE9_RA_LOC_IMM) ? APPLE9_RA_PCOPY_MOV_IMM
                                               : APPLE9_RA_PCOPY_MOV;
            if (!emit_op(st, load_op, tloc, src))
               return false;

            bool drained_any = false;
            for (unsigned j = 0; j < st->nr_pending; ) {
               const struct pcopy_entry *ej = &st->pending[j];
               if (needs_bridge_temp(ej) && loc_equal(ej->src, src) &&
                   loc_use_count(st, ej->dst) == 0 &&
                   !(ej->dst.kind == APPLE9_RA_LOC_GPR && ej->dst.value == tmp)) {
                  if (!emit_op(st, APPLE9_RA_PCOPY_MOV, ej->dst, tloc))
                     return false;
                  finish_pending(st, j, true);
                  drained_any = true;
               } else {
                  ++j;
               }
            }
            assert(drained_any);
            progress = true;
            i = 0;
         } else {
            ++i;
         }
      }

      /* Pass 3: all remaining unblocked copies. */
      for (unsigned i = 0; i < st->nr_pending; ) {
         if (loc_use_count(st, st->pending[i].dst) == 0) {
            if (!drain_entry(st, i))
               return false;
            progress = true;
         } else {
            ++i;
         }
      }
   }
   return true;
}

static unsigned
find_entry(const struct pcopy_state *st, struct apple9_ra_loc loc, bool by_dst)
{
   for (unsigned i = 0; i < st->nr_pending; ++i) {
      if (loc_equal(by_dst ? st->pending[i].dst : st->pending[i].src, loc))
         return i;
   }
   return UINT_MAX;
}

static bool
break_pure_reg_cycle_with_swaps(struct pcopy_state *st, unsigned start)
{
   unsigned anchor = start;
   for (;;) {
      struct apple9_ra_loc d = st->pending[anchor].dst;
      struct apple9_ra_loc s = st->pending[anchor].src;
      assert(d.kind == s.kind && d.value != s.value);
      if (!emit_op(st, APPLE9_RA_PCOPY_SWAP, d, s))
         return false;

      finish_pending(st, anchor, true);
      unsigned reader = find_entry(st, d, false);
      assert(reader != UINT_MAX);
      loc_use_delta(st, d, -1);

      if (loc_equal(st->pending[reader].dst, s)) {
         finish_pending(st, reader, false);
         return true;
      }
      st->pending[reader].src = s;
      loc_use_delta(st, s, +1);
      anchor = reader;
   }
}

static bool
break_one_cycle(struct pcopy_state *st)
{
   assert(st->nr_pending >= 2);

   /* Check if any remaining blocked entry involves 16-bit half-registers. */
   bool has_hreg = false;
   bool has_any_mem = false;
   for (unsigned i = 0; i < st->nr_pending; ++i) {
      const struct pcopy_entry *e = &st->pending[i];
      if (e->dst.kind == APPLE9_RA_LOC_HREG || e->src.kind == APPLE9_RA_LOC_HREG)
         has_hreg = true;
      if (e->dst.kind == APPLE9_RA_LOC_MEM || e->src.kind == APPLE9_RA_LOC_MEM)
         has_any_mem = true;
   }

   if (has_hreg) {
      /* Decompose any remaining 32-bit GPR<-GPR entries into two 16-bit
       * HREG<-HREG entries. This preserves hreg_use[] and hreg_pending_dest[]
       * identically and immediately unblocks non-cyclic sibling halves. */
      bool split_any = false;
      unsigned orig_nr = st->nr_pending;
      for (unsigned i = 0; i < orig_nr; ++i) {
         if (st->pending[i].dst.kind == APPLE9_RA_LOC_GPR &&
             st->pending[i].src.kind == APPLE9_RA_LOC_GPR) {
            unsigned d = st->pending[i].dst.value;
            unsigned s = st->pending[i].src.value;
            assert(st->nr_pending < st->pending_cap);
            st->pending[i].dst = apple9_ra_loc_hreg(d * 2u);
            st->pending[i].src = apple9_ra_loc_hreg(s * 2u);
            st->pending[st->nr_pending++] = (struct pcopy_entry){
               .dst = apple9_ra_loc_hreg(d * 2u + 1u),
               .src = apple9_ra_loc_hreg(s * 2u + 1u),
            };
            split_any = true;
         }
      }
      if (split_any)
         return true;

      /* If any MEM transfer remains in a mixed 16b/32b cycle, break one MEM
       * edge using a temp GPR (for 32-bit edges) or temp HREG (for 16-bit). */
      if (has_any_mem) {
         unsigned break_idx = UINT_MAX;
         for (unsigned i = 0; i < st->nr_pending; ++i) {
            const struct pcopy_entry *e = &st->pending[i];
            if (e->src.kind == APPLE9_RA_LOC_IMM)
               continue;
            if (e->dst.kind == APPLE9_RA_LOC_MEM && e->src.kind == APPLE9_RA_LOC_MEM) {
               break_idx = i;
               break;
            }
            if (e->dst.kind == APPLE9_RA_LOC_MEM || e->src.kind == APPLE9_RA_LOC_MEM) {
               if (break_idx == UINT_MAX || e->src.kind == APPLE9_RA_LOC_GPR ||
                   e->src.kind == APPLE9_RA_LOC_HREG)
                  break_idx = i;
            }
         }
         if (break_idx == UINT_MAX)
            return false;
         struct pcopy_entry *e = &st->pending[break_idx];
         const bool half_edge =
            e->src.kind == APPLE9_RA_LOC_HREG || e->dst.kind == APPLE9_RA_LOC_HREG;
         struct apple9_ra_loc tloc;
         if (half_edge) {
            unsigned th = find_temp_hreg(st, st->max_temp_gpr * 2u, true);
            if (th == AGX_APPLE9_PHYS_INVALID)
               return false;
            tloc = apple9_ra_loc_hreg(th);
         } else {
            unsigned tg = find_temp_gpr(st, st->max_temp_gpr, true);
            if (tg == AGX_APPLE9_PHYS_INVALID)
               return false;
            tloc = apple9_ra_loc_gpr(tg);
         }
         if (!emit_op(st, APPLE9_RA_PCOPY_MOV, tloc, e->src))
            return false;
         loc_use_delta(st, e->src, -1);
         e->src = tloc;
         loc_use_delta(st, tloc, +1);
         return true;
      }

      /* Pure HREG<-HREG cycle: every entry has exact 1:1 HREG endpoints. */
      unsigned len = 0, cur = 0;
      do {
         const struct pcopy_entry *e = &st->pending[cur];
         assert(e->dst.kind == APPLE9_RA_LOC_HREG && e->src.kind == APPLE9_RA_LOC_HREG);
         ++len;
         cur = find_entry(st, e->src, true);
         assert(cur != UINT_MAX && len <= st->nr_pending);
      } while (cur != 0);
      assert(len >= 2);

      if (!(len == 2 && st->prefer_swap_2cycle)) {
         unsigned th = find_temp_hreg(st, st->max_temp_gpr * 2u, true);
         if (th != AGX_APPLE9_PHYS_INVALID) {
            struct pcopy_entry *e = &st->pending[0];
            struct apple9_ra_loc tloc = apple9_ra_loc_hreg(th);
            if (!emit_op(st, APPLE9_RA_PCOPY_MOV, tloc, e->src))
               return false;
            loc_use_delta(st, e->src, -1);
            e->src = tloc;
            loc_use_delta(st, tloc, +1);
            return true;
         }
      }
      return break_pure_reg_cycle_with_swaps(st, 0);
   }

   unsigned len = 0, mem_mem_edge = UINT_MAX, gpr_src_edge = UINT_MAX, cur = 0;
   bool has_mem = false;
   do {
      const struct pcopy_entry *e = &st->pending[cur];
      assert(e->src.kind == APPLE9_RA_LOC_GPR || e->src.kind == APPLE9_RA_LOC_MEM);
      if (e->dst.kind == APPLE9_RA_LOC_MEM || e->src.kind == APPLE9_RA_LOC_MEM)
         has_mem = true;
      if (mem_mem_edge == UINT_MAX &&
          e->dst.kind == APPLE9_RA_LOC_MEM && e->src.kind == APPLE9_RA_LOC_MEM)
         mem_mem_edge = cur;
      if (gpr_src_edge == UINT_MAX && e->src.kind == APPLE9_RA_LOC_GPR)
         gpr_src_edge = cur;
      ++len;
      cur = find_entry(st, e->src, true);
      assert(cur != UINT_MAX && len <= st->nr_pending);
   } while (cur != 0);
   assert(len >= 2);

   unsigned tmp = AGX_APPLE9_PHYS_INVALID;
   if (has_mem || !(len == 2 && st->prefer_swap_2cycle))
      tmp = find_temp_gpr(st, st->max_temp_gpr, true);

   if (tmp != AGX_APPLE9_PHYS_INVALID) {
      unsigned break_idx = !has_mem                    ? 0
                           : mem_mem_edge != UINT_MAX  ? mem_mem_edge
                           : gpr_src_edge != UINT_MAX  ? gpr_src_edge
                                                       : 0;
      struct pcopy_entry *e = &st->pending[break_idx];
      struct apple9_ra_loc tloc = apple9_ra_loc_gpr(tmp);
      if (!emit_op(st, APPLE9_RA_PCOPY_MOV, tloc, e->src))
         return false;
      loc_use_delta(st, e->src, -1);
      e->src = tloc;
      loc_use_delta(st, tloc, +1);
      return true;
   }

   if (has_mem)
      return false;

   /* Pure GPR cycle with no temp GPR: resolve entire cycle with SWAPs. */
   return break_pure_reg_cycle_with_swaps(st, 0);
}

static bool
validate_copy_loc(struct apple9_ra_loc loc, unsigned count, bool is_dst,
                  bool *has_mem, unsigned *max_mem_slot, bool *has_hreg)
{
   if (loc.kind == APPLE9_RA_LOC_GPR)
      return loc.value < AGX_MAX_GPR_COUNT &&
             loc.value + count <= AGX_MAX_GPR_COUNT;
   if (loc.kind == APPLE9_RA_LOC_HREG) {
      if (count != 1 || loc.value >= AGX_MAX_HALF_REGISTER_COUNT)
         return false;
      *has_hreg = true;
      return true;
   }
   if (loc.kind == APPLE9_RA_LOC_MEM) {
      if (loc.value >= APPLE9_RA_MAX_SPILL_SLOTS ||
          loc.value + count > APPLE9_RA_MAX_SPILL_SLOTS)
         return false;
      *has_mem = true;
      *max_mem_slot = MAX2(*max_mem_slot, loc.value + count - 1);
      return true;
   }
   return !is_dst &&
          (loc.kind == APPLE9_RA_LOC_IMM || loc.kind == APPLE9_RA_LOC_UNDEF);
}

bool
apple9_ra_lower_parallel_copies(const struct apple9_ra_copy *copies,
                                unsigned num_copies,
                                const struct apple9_ra_pcopy_opts *opts,
                                apple9_ra_pcopy_emit_fn emit, void *ctx)
{
   if (!emit)
      return false;
   if (num_copies == 0)
      return true;
   if (!copies)
      return false;

   unsigned total_words = 0, max_mem_slot = 0;
   bool has_mem = false, has_hreg = false;
   for (unsigned i = 0; i < num_copies; ++i) {
      unsigned count = copies[i].count ? copies[i].count : 1;
      if (count > 8 ||
          !validate_copy_loc(copies[i].dst, count, true, &has_mem, &max_mem_slot, &has_hreg) ||
          !validate_copy_loc(copies[i].src, count, false, &has_mem, &max_mem_slot, &has_hreg))
         return false;
      if ((copies[i].dst.kind == APPLE9_RA_LOC_GPR &&
           copies[i].src.kind == APPLE9_RA_LOC_HREG) ||
          (copies[i].dst.kind == APPLE9_RA_LOC_HREG &&
           copies[i].src.kind == APPLE9_RA_LOC_GPR))
         return false;
      if (total_words > UINT_MAX - count)
         return false;
      total_words += count;
   }

   /* Reserve 2x capacity when half-regs are present in case 32-bit GPR<-GPR
    * entries decompose into two 16-bit HREG<-HREG entries during cycle break. */
   unsigned pending_cap = has_hreg ? (total_words > UINT_MAX / 2u ? 0u : total_words * 2u)
                                   : total_words;
   if (pending_cap == 0)
      return false;

   struct pcopy_entry pending_stack[PCOPY_STACK_PENDING], *pending_heap = NULL;
   uint16_t mem_use_stack[PCOPY_STACK_MEM], *mem_use_heap = NULL;
   BITSET_WORD mem_seen_stack[BITSET_WORDS(PCOPY_STACK_MEM)], *mem_seen_heap = NULL;

   struct pcopy_entry *pending = pending_stack;
   uint16_t *mem_use = NULL;
   BITSET_WORD *mem_seen = NULL;
   bool ok = false;

   if (pending_cap > PCOPY_STACK_PENDING) {
      if ((size_t)pending_cap > SIZE_MAX / sizeof(*pending_heap))
         return false;
      pending_heap = malloc((size_t)pending_cap * sizeof(*pending_heap));
      if (!pending_heap)
         return false;
      pending = pending_heap;
   }

   unsigned mem_count = has_mem ? (max_mem_slot + 1) : 0;
   if (mem_count > 0) {
      if (mem_count <= PCOPY_STACK_MEM) {
         memset(mem_use_stack, 0, mem_count * sizeof(*mem_use_stack));
         memset(mem_seen_stack, 0, BITSET_WORDS(mem_count) * sizeof(*mem_seen_stack));
         mem_use = mem_use_stack;
         mem_seen = mem_seen_stack;
      } else {
         mem_use_heap = calloc(mem_count, sizeof(*mem_use_heap));
         mem_seen_heap = calloc(BITSET_WORDS(mem_count), sizeof(*mem_seen_heap));
         if (!mem_use_heap || !mem_seen_heap)
            goto cleanup;
         mem_use = mem_use_heap;
         mem_seen = mem_seen_heap;
      }
   }

   struct pcopy_state st = {
      .pending = pending,
      .pending_cap = pending_cap,
      .mem_use = mem_use,
      .mem_count = mem_count,
      .scratch_gpr = opts ? opts->scratch_gpr : AGX_APPLE9_PHYS_INVALID,
      .scratch_gpr2 = opts ? opts->scratch_gpr2 : AGX_APPLE9_PHYS_INVALID,
      .max_temp_gpr =
         (opts && opts->max_temp_gpr) ? MIN2(opts->max_temp_gpr, (unsigned)AGX_MAX_GPR_COUNT)
                                      : AGX_APPLE9_GPR_COUNT,
      .prefer_swap_2cycle = opts ? opts->prefer_swap_2cycle : false,
      .emit = emit,
      .emit_ctx = ctx,
   };
   if (opts) {
      if (opts->has_live_hregs) {
         st.live_hregs[0] = opts->live_hregs[0];
         st.live_hregs[1] = opts->live_hregs[1];
         st.live_hregs[2] = opts->live_hregs[2];
         st.live_hregs[3] = opts->live_hregs[3];
      } else {
         for (unsigned r = 0; r < AGX_MAX_GPR_COUNT; ++r) {
            if (gpr_test(opts->live_gprs, r))
               hreg_set_gpr(st.live_hregs, r);
         }
      }
   }

   uint64_t hreg_seen[4] = {0, 0, 0, 0};
   ok = true;
   for (unsigned i = 0; i < num_copies && ok; ++i) {
      const struct apple9_ra_copy *c = &copies[i];
      unsigned count = c->count ? c->count : 1;
      for (unsigned w = 0; w < count; ++w) {
         struct apple9_ra_loc dst = { c->dst.kind, c->dst.value + w };
         if (dst.kind == APPLE9_RA_LOC_GPR) {
            if (hreg_test_gpr_any(hreg_seen, dst.value)) {
               ok = false;
               break;
            }
            hreg_set_gpr(hreg_seen, dst.value);
         } else if (dst.kind == APPLE9_RA_LOC_HREG) {
            if (hreg_test(hreg_seen, dst.value)) {
               ok = false;
               break;
            }
            hreg_set(hreg_seen, dst.value);
         } else {
            if (BITSET_TEST(mem_seen, dst.value)) {
               ok = false;
               break;
            }
            BITSET_SET(mem_seen, dst.value);
         }
         if (c->src.kind == APPLE9_RA_LOC_UNDEF)
            continue;

         struct apple9_ra_loc src = c->src;
         if (src.kind == APPLE9_RA_LOC_GPR || src.kind == APPLE9_RA_LOC_MEM)
            src.value += w;
         else if (src.kind == APPLE9_RA_LOC_IMM && w > 0)
            src.value = 0;

         if (loc_equal(dst, src)) {
            if (dst.kind == APPLE9_RA_LOC_GPR)
               hreg_set_gpr(st.hreg_written, dst.value);
            else if (dst.kind == APPLE9_RA_LOC_HREG)
               hreg_set(st.hreg_written, dst.value);
            continue;
         }
         st.pending[st.nr_pending++] = (struct pcopy_entry){ dst, src };
         loc_use_delta(&st, src, +1);
         if (dst.kind == APPLE9_RA_LOC_GPR)
            hreg_set_gpr(st.hreg_pending_dest, dst.value);
         else if (dst.kind == APPLE9_RA_LOC_HREG)
            hreg_set(st.hreg_pending_dest, dst.value);
      }
   }

   while (ok && st.nr_pending > 0) {
      ok = drain_acyclic(&st);
      if (!ok || st.nr_pending == 0)
         break;
      ok = break_one_cycle(&st);
   }

cleanup:
   free(pending_heap);
   free(mem_use_heap);
   free(mem_seen_heap);
   return ok;
}

struct agx_apple9_vir_instr *
apple9_ra_block_logical_end_anchor(const struct agx_apple9_block *block)
{
   if (!block)
      return NULL;

   struct agx_apple9_vir_instr *anchor = NULL;
   for (struct agx_apple9_vir_instr *ins = agx_apple9_block_last_instr(block);
        ins; ins = agx_apple9_instr_prev(ins)) {
      if (ins->op == AGX_APPLE9_VIR_EXEC_MASK_ELSE && !ins->local_control &&
          anchor && anchor->op == AGX_APPLE9_VIR_EXEC_MASK_POP)
         break;
      if (!agx_apple9_vir_after_logical_end(ins))
         break;
      anchor = ins;
   }
   return anchor;
}

struct vir_pcopy_emit_ctx {
   struct agx_apple9_vir_program *program;
   struct agx_apple9_block *block;
   struct agx_apple9_vir_instr *before;
};

static bool
emit_pcopy_op_to_vir(void *vctx, const struct apple9_ra_pcopy_op *op)
{
   struct vir_pcopy_emit_ctx *ctx = vctx;
   struct agx_apple9_vir_program *p = ctx->program;
   struct agx_apple9_block *saved_block = p->current_block;
   p->current_block = ctx->block;

   struct agx_apple9_vir_instr *ins = NULL;
   struct a9_src srcs[2];
   if (op->kind == APPLE9_RA_PCOPY_MOV) {
      const bool dst_reg = op->dst.kind == APPLE9_RA_LOC_GPR ||
                           op->dst.kind == APPLE9_RA_LOC_HREG;
      const bool src_reg = op->src.kind == APPLE9_RA_LOC_GPR ||
                           op->src.kind == APPLE9_RA_LOC_HREG;
      if (dst_reg && src_reg) {
         assert(op->dst.kind == op->src.kind);
         srcs[0] = op->src.kind == APPLE9_RA_LOC_HREG
                      ? a9_gpr_half(a9_hreg_gpr(op->src.value),
                                    a9_hreg_hi(op->src.value))
                      : a9_gpr(op->src.value);
         ins = a9_emit_srcs(p, AGX_APPLE9_VIR_MOV, 0, srcs, 1, 0);
      } else if (dst_reg && op->src.kind == APPLE9_RA_LOC_MEM) {
         ins = a9_emit_srcs(p, AGX_APPLE9_VIR_SPILL_LOAD, 0, NULL, 0, op->src.value);
      } else if (op->dst.kind == APPLE9_RA_LOC_MEM && src_reg) {
         srcs[0] = op->src.kind == APPLE9_RA_LOC_HREG
                      ? a9_gpr_half(a9_hreg_gpr(op->src.value),
                                    a9_hreg_hi(op->src.value))
                      : a9_gpr(op->src.value);
         ins = a9_emit_srcs(p, AGX_APPLE9_VIR_SPILL_STORE, 0, srcs, 1, op->dst.value);
      }
      if (ins && dst_reg) {
         ins->dst = op->dst.kind == APPLE9_RA_LOC_HREG
                       ? a9_dst_gpr_half(a9_hreg_gpr(op->dst.value),
                                         a9_hreg_hi(op->dst.value))
                       : a9_dst_gpr(op->dst.value, 1);
      }
   } else if (op->kind == APPLE9_RA_PCOPY_MOV_IMM) {
      assert((op->dst.kind == APPLE9_RA_LOC_GPR || op->dst.kind == APPLE9_RA_LOC_HREG) &&
             op->src.kind == APPLE9_RA_LOC_IMM);
      uint32_t imm_val = op->dst.kind == APPLE9_RA_LOC_HREG
                            ? (op->src.value & 0xffffu)
                            : op->src.value;
      ins = a9_emit_srcs(p, AGX_APPLE9_VIR_IMM, 0, NULL, 0, imm_val);
      if (ins) {
         ins->dst = op->dst.kind == APPLE9_RA_LOC_HREG
                       ? a9_dst_gpr_half(a9_hreg_gpr(op->dst.value),
                                         a9_hreg_hi(op->dst.value))
                       : a9_dst_gpr(op->dst.value, 1);
      }
   } else if (op->kind == APPLE9_RA_PCOPY_SWAP) {
      assert(op->dst.kind == op->src.kind &&
             (op->dst.kind == APPLE9_RA_LOC_GPR || op->dst.kind == APPLE9_RA_LOC_HREG));
      if (op->dst.kind == APPLE9_RA_LOC_HREG) {
         srcs[0] = a9_gpr_half(a9_hreg_gpr(op->dst.value), a9_hreg_hi(op->dst.value));
         srcs[1] = a9_gpr_half(a9_hreg_gpr(op->src.value), a9_hreg_hi(op->src.value));
      } else {
         srcs[0] = a9_gpr(op->dst.value);
         srcs[1] = a9_gpr(op->src.value);
      }
      ins = a9_emit_srcs(p, AGX_APPLE9_VIR_SWAP, 0, srcs, 2, 0);
   }

   p->current_block = saved_block;
   if (ins && ctx->before)
      agx_apple9_vir_move_before(p, ins, ctx->before);
   return ins != NULL;
}

static bool
value_to_loc(const struct agx_apple9_vir_program *program,
             const struct apple9_ra_assignment *assign, uint32_t val,
             struct apple9_ra_loc *out)
{
   if (val == AGX_APPLE9_VREG_INVALID) {
      *out = apple9_ra_loc_undef();
      return true;
   }
   if (val >= program->value_count || !assign)
      return false;
   if (assign->is_imm && BITSET_TEST(assign->is_imm, val)) {
      *out = apple9_ra_loc_imm(assign->imm_val[val]);
      return true;
   }
   if (assign->is_mem && BITSET_TEST(assign->is_mem, val)) {
      if (!assign->mem_slot)
         return false;
      unsigned slot = assign->mem_slot[val];
      if (slot >= APPLE9_RA_MAX_SPILL_SLOTS ||
          (assign->max_mem_slots && slot >= assign->max_mem_slots))
         return false;
      *out = apple9_ra_loc_mem(slot);
      return true;
   }
   const unsigned max_gprs =
      (assign->max_gprs) ? MIN2(assign->max_gprs, (unsigned)AGX_MAX_GPR_COUNT)
                         : agx_arch_gpr_count(program->arch);
   if (assign->half_reg) {
      uint8_t h = assign->half_reg[val];
      if (h >= max_gprs * 2u)
         return false;
      if (assign->is_half && BITSET_TEST(assign->is_half, val)) {
         *out = apple9_ra_loc_hreg(h);
         return true;
      }
      if (h & 1u)
         return false;
      *out = apple9_ra_loc_gpr(a9_hreg_gpr(h));
      return true;
   }
   if (!assign->gpr || assign->gpr[val] >= max_gprs)
      return false;
   *out = apple9_ra_loc_gpr(assign->gpr[val]);
   return true;
}

static void
add_scratch_candidate(struct apple9_ra_pcopy_opts *opts, uint8_t r)
{
   if (opts->scratch_gpr == AGX_APPLE9_PHYS_INVALID)
      opts->scratch_gpr = r;
   else if (opts->scratch_gpr2 == AGX_APPLE9_PHYS_INVALID && r != opts->scratch_gpr)
      opts->scratch_gpr2 = r;
}

static struct apple9_ra_pcopy_opts
default_phi_opts(const struct agx_apple9_vir_program *program,
                 const struct agx_apple9_block *pred,
                 const struct apple9_ra_assignment *assign)
{
   const unsigned gpr_count =
      (assign && assign->max_gprs)
         ? MIN2(assign->max_gprs, (unsigned)AGX_MAX_GPR_COUNT)
         : agx_arch_gpr_count(program->arch);
   const unsigned low_res =
      MAX2((unsigned)program->reserved_low_gprs,
           assign ? assign->reserved_low_gprs : 0u);
   struct apple9_ra_pcopy_opts opts = {
      .scratch_gpr = AGX_APPLE9_PHYS_INVALID,
      .scratch_gpr2 = AGX_APPLE9_PHYS_INVALID,
      .max_temp_gpr = (uint8_t)gpr_count,
   };
   const unsigned pref[3] = {
      low_res + APPLE9_RA_DEFAULT_SWAP_REG0,
      low_res + APPLE9_RA_DEFAULT_COPY_REG,
      low_res + APPLE9_RA_DEFAULT_SWAP_REG1,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(pref); ++i)
      if (pref[i] < gpr_count && program->reserved_gprs[pref[i]])
         add_scratch_candidate(&opts, (uint8_t)pref[i]);
   for (unsigned r = low_res; r < gpr_count; ++r)
      if (program->reserved_gprs[r] &&
          r != low_res + APPLE9_RA_DEFAULT_SPILL_INDEX_REG)
         add_scratch_candidate(&opts, (uint8_t)r);

   if (pred && pred->live_out && pred->live_words > 0) {
      opts.has_live_hregs = true;
      unsigned max_vals = MIN2(program->value_count, pred->live_words * BITSET_WORDBITS);
      unsigned v;
      BITSET_FOREACH_SET(v, pred->live_out, max_vals) {
         struct apple9_ra_loc loc;
         if (value_to_loc(program, assign, v, &loc)) {
            if (loc.kind == APPLE9_RA_LOC_GPR)
               hreg_set_gpr(opts.live_hregs, loc.value);
            else if (loc.kind == APPLE9_RA_LOC_HREG)
               hreg_set(opts.live_hregs, loc.value);
         }
      }
      gpr_set_range(opts.live_gprs, 0, MIN2(low_res, gpr_count));
      hreg_set_range(opts.live_hregs, 0, 2u * MIN2(low_res, gpr_count));
      if (opts.scratch_gpr != AGX_APPLE9_PHYS_INVALID &&
          hreg_test_gpr_any(opts.live_hregs, opts.scratch_gpr))
         opts.scratch_gpr = AGX_APPLE9_PHYS_INVALID;
      if (opts.scratch_gpr2 != AGX_APPLE9_PHYS_INVALID &&
          hreg_test_gpr_any(opts.live_hregs, opts.scratch_gpr2))
         opts.scratch_gpr2 = AGX_APPLE9_PHYS_INVALID;
   } else {
      opts.live_gprs[0] = agx_gpr_mask_lo(gpr_count);
      opts.live_gprs[1] = agx_gpr_mask_hi(gpr_count);
   }
   return opts;
}

static bool
collect_phi_copies_for_succ(const struct agx_apple9_vir_program *program,
                            const struct agx_apple9_block *pred,
                            const struct agx_apple9_block *succ,
                            const struct apple9_ra_assignment *assign,
                            struct util_dynarray *copies)
{
   unsigned pred_idx = agx_apple9_block_pred_index(succ, pred);
   if (pred_idx == UINT_MAX)
      return false;

   for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(succ);
        ins; ins = agx_apple9_instr_next(ins)) {
      if (ins->op == AGX_APPLE9_VIR_ENTRY_REG ||
          (ins->op == AGX_APPLE9_VIR_EXEC_MASK_ELSE && !ins->local_control))
         continue;
      if (ins->op != AGX_APPLE9_VIR_PHI)
         break;
      if (pred_idx >= agx_apple9_vir_nr_srcs(ins) || !a9_dst_valid(ins->dst))
         return false;

      struct apple9_ra_copy cp = { .count = MAX2((unsigned)ins->dst.comps, 1u) };
      if (!value_to_loc(program, assign, ins->dst.value, &cp.dst) ||
          !value_to_loc(program, assign, agx_apple9_vir_src(ins, pred_idx), &cp.src) ||
          (cp.dst.kind != APPLE9_RA_LOC_GPR && cp.dst.kind != APPLE9_RA_LOC_HREG &&
           cp.dst.kind != APPLE9_RA_LOC_MEM))
         return false;
      struct apple9_ra_copy *slot =
         util_dynarray_grow(copies, struct apple9_ra_copy, 1);
      if (unlikely(!slot))
         return false;
      *slot = cp;
   }
   return true;
}

bool
apple9_ra_lower_phi_edge(struct agx_apple9_vir_program *program,
                         struct agx_apple9_block *pred,
                         struct agx_apple9_block *succ,
                         const struct apple9_ra_assignment *assign,
                         const struct apple9_ra_pcopy_opts *opts)
{
   if (!program || !pred || !pred->cfg_active)
      return false;

   struct util_dynarray copies;
   util_dynarray_init(&copies, NULL);
   bool ok = true;
   if (succ) {
      ok = collect_phi_copies_for_succ(program, pred, succ, assign, &copies);
   } else {
      for (unsigned s = 0; s < 2 && ok; ++s)
         if (pred->cfg_succs[s])
            ok = collect_phi_copies_for_succ(program, pred, pred->cfg_succs[s],
                                             assign, &copies);
   }

   unsigned count = util_dynarray_num_elements(&copies, struct apple9_ra_copy);
   if (ok && count > 0) {
      struct apple9_ra_pcopy_opts fallback;
      if (!opts) {
         fallback = default_phi_opts(program, pred, assign);
         opts = &fallback;
      }
      struct agx_apple9_vir_instr *anchor = apple9_ra_block_logical_end_anchor(pred);
      if (anchor && agx_apple9_instr_block(anchor) != pred) {
         ok = false;
      } else {
         struct vir_pcopy_emit_ctx ctx = { program, pred, anchor };
         ok = apple9_ra_lower_parallel_copies(util_dynarray_begin(&copies),
                                              count, opts, emit_pcopy_op_to_vir,
                                              &ctx);
      }
   }

   util_dynarray_fini(&copies);
   return ok;
}
