/*
 * Copyright 2026 The Asahi Linux Contributors
 * Copyright 2023-2024 Alyssa Rosenzweig
 * Copyright 2023-2024 Valve Corporation
 * Copyright 2022 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 *
 * Native Apple9 VIR implementation of "Register Spilling and Live-Range
 * Splitting for SSA-Form Programs" by Braun and Hack, operating directly on
 * agx_apple9_vir_program in 32-bit GPR units (0..95) + RA_MEM spill class
 * (0..8191 32-bit words = 32 KiB max).
 */

#include "apple9_ra_spill.h"
#include "apple9_ra_sched.h"
#include "gravity/debug.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "util/u_qsort.h"
#include "util/u_worklist.h"

#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIST_INFINITY UINT32_MAX
typedef uint32_t dist_t;

/* Braun and Hack weight next-use distances that are only reached by leaving a
 * loop with a large constant so values used only after a loop look far away
 * inside it. */
#define LOOP_EXIT_DIST 100000u

static inline dist_t
dist_sum(dist_t a, dist_t b)
{
   return (a + b < a) ? DIST_INFINITY : (a + b);
}

/* -------------------------------------------------------------------------
 * Shared state and VIR helpers
 * ------------------------------------------------------------------------- */

void
apple9_ra_spill_state_init(struct apple9_ra_spill_state *state)
{
   memset(state, 0, sizeof(*state));
}

void
apple9_ra_spill_state_finish(struct apple9_ra_spill_state *state)
{
   if (!state)
      return;
   free(state->is_mem);
   free(state->is_imm);
   free(state->imm_val);
   free(state->value_width);
   free(state->spill_home);
   memset(state, 0, sizeof(*state));
}

bool
apple9_ra_spill_state_ensure(struct apple9_ra_spill_state *state,
                             unsigned value_count)
{
   if (!state)
      return true;
   if (value_count <= state->is_mem_capacity)
      return true;

   unsigned new_cap = MAX2(state->is_mem_capacity ? state->is_mem_capacity * 2 : 64u,
                           value_count);
   unsigned old_words = state->is_mem ? BITSET_WORDS(state->is_mem_capacity) : 0;
   unsigned new_words = BITSET_WORDS(new_cap);

   BITSET_WORD *new_mem = realloc(state->is_mem, new_words * sizeof(BITSET_WORD));
   if (!new_mem)
      return false;
   if (new_words > old_words)
      memset(new_mem + old_words, 0, (new_words - old_words) * sizeof(BITSET_WORD));
   state->is_mem = new_mem;

   BITSET_WORD *new_imm = realloc(state->is_imm, new_words * sizeof(BITSET_WORD));
   if (!new_imm)
      return false;
   if (new_words > old_words)
      memset(new_imm + old_words, 0, (new_words - old_words) * sizeof(BITSET_WORD));
   state->is_imm = new_imm;

   uint32_t *new_imm_val = realloc(state->imm_val, new_cap * sizeof(uint32_t));
   if (!new_imm_val)
      return false;
   memset(new_imm_val + state->is_mem_capacity, 0,
          (new_cap - state->is_mem_capacity) * sizeof(uint32_t));
   state->imm_val = new_imm_val;

   uint8_t *new_width = realloc(state->value_width, new_cap * sizeof(uint8_t));
   if (!new_width)
      return false;
   memset(new_width + state->is_mem_capacity, 1,
          (new_cap - state->is_mem_capacity) * sizeof(uint8_t));
   state->value_width = new_width;

   state->is_mem_capacity = new_cap;
   return true;
}

bool
apple9_ra_vir_is_publication_instr(const struct agx_apple9_vir_instr *ins)
{
   return ins->encoding == AGX_APPLE9_ENC_FLOAT2_EXPORT ||
          ins->encoding == AGX_APPLE9_ENC_LOGIC_EXPORT ||
          ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE;
}

bool
apple9_ra_vir_after_logical_end(const struct agx_apple9_vir_instr *ins)
{
   if (ins->local_control)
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
      return true;
   default:
      return false;
   }
}

bool
apple9_ra_vir_grow_values(struct agx_apple9_vir_program *program,
                          struct apple9_ra_spill_state *state,
                          unsigned extra_count, uint32_t *base_out)
{
   if (!program)
      return false;
   if (extra_count == 0) {
      if (base_out)
         *base_out = program->value_count;
      return true;
   }
   if (program->value_count > UINT32_MAX - extra_count)
      return false;

   unsigned old_count = program->value_count;
   unsigned new_count = old_count + extra_count;

   if (!agx_apple9_vir_ensure_value_capacity(program, new_count))
      return false;

   memset(&program->fixed_phys[old_count], AGX_APPLE9_PHYS_INVALID, extra_count);
   memset(&program->max_phys[old_count], AGX_APPLE9_PHYS_INVALID, extra_count);
   program->value_count = new_count;

   if (state && !apple9_ra_spill_state_ensure(state, new_count))
      return false;

   if (base_out)
      *base_out = old_count;
   return true;
}

/* -------------------------------------------------------------------------
 * VIR instruction traversal, placement, and operand classification helpers
 * ------------------------------------------------------------------------- */

static bool
vir_has_abi_return(const struct agx_apple9_vir_program *program)
{
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (!b->cfg_active)
         continue;
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(b); I;
           I = agx_apple9_instr_next(I)) {
         if (I->op == AGX_APPLE9_VIR_ABI_RETURN)
            return true;
      }
   }
   return false;
}

static bool
vir_block_is_exit(const struct agx_apple9_block *b)
{
   return b->cfg_active && !b->cfg_succs[0] && !b->cfg_succs[1];
}

static unsigned
vir_num_succs(const struct agx_apple9_block *b)
{
   return (b->cfg_succs[0] != NULL) + (b->cfg_succs[1] != NULL);
}

static BITSET_WORD *
build_pub_bitset(const struct agx_apple9_vir_program *program, void *memctx,
                 unsigned n)
{
   BITSET_WORD *is_pub = rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(MAX2(n, 1u)));
   if (!is_pub)
      return NULL;

   if (program->publication) {
      unsigned cap = MIN2(program->publication_capacity, n);
      for (unsigned v = 0; v < cap; ++v) {
         if (program->publication[v])
            BITSET_SET(is_pub, v);
      }
   }

   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(b); I;
           I = agx_apple9_instr_next(I)) {
         if (!apple9_ra_vir_is_publication_instr(I) ||
             I->dest == AGX_APPLE9_VREG_INVALID)
            continue;
         for (unsigned c = 0; c < I->dest_components; ++c) {
            if (I->dest + c < n)
               BITSET_SET(is_pub, I->dest + c);
         }
      }
   }
   return is_pub;
}

/* Detect multi-component instructions (other than VIR_SPLIT) whose individual
 * sub-components dest + c (c > 0) are referenced directly without VIR_SPLIT. */
static BITSET_WORD *
build_direct_lanes_bitset(const struct agx_apple9_vir_program *program,
                          const BITSET_WORD *is_pub, void *memctx, unsigned n)
{
   BITSET_WORD *direct = rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(MAX2(n, 1u)));
   uint32_t *base = malloc(MAX2(n, 1u) * sizeof(uint32_t));
   if (!direct || !base) {
      free(base);
      return NULL;
   }
   for (unsigned i = 0; i < MAX2(n, 1u); ++i)
      base[i] = AGX_APPLE9_VREG_INVALID;

   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (!b->cfg_active)
         continue;
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(b); I;
           I = agx_apple9_instr_next(I)) {
         if (I->op == AGX_APPLE9_VIR_SPLIT || I->dest == AGX_APPLE9_VREG_INVALID ||
             I->dest_components <= 1 || I->dest >= n || BITSET_TEST(is_pub, I->dest))
            continue;
         for (unsigned c = 0; c < I->dest_components && I->dest + c < n; ++c)
            base[I->dest + c] = I->dest;
      }
   }

   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (!b->cfg_active)
         continue;
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(b); I;
           I = agx_apple9_instr_next(I)) {
         unsigned nr_srcs = agx_apple9_vir_nr_srcs(I);
         for (unsigned s = 0; s < nr_srcs; ++s) {
            uint32_t v = agx_apple9_vir_src(I, s);
            if (v < n && base[v] != AGX_APPLE9_VREG_INVALID && v != base[v])
               BITSET_SET(direct, base[v]);
         }
      }
   }
   for (unsigned k = 0; k < program->live_out_count; ++k) {
      uint32_t v = program->live_out[k];
      if (v < n && base[v] != AGX_APPLE9_VREG_INVALID && v != base[v])
         BITSET_SET(direct, base[v]);
   }
   if (program->output < n && base[program->output] != AGX_APPLE9_VREG_INVALID &&
       program->output != base[program->output])
      BITSET_SET(direct, base[program->output]);

   free(base);
   return direct;
}

/* Return the list of SSA destination values defined by I (excluding
 * publications and dead VIR_SPLIT lanes). Writes up to 8 values into dests[]. */
static unsigned
vir_instr_dests(const struct agx_apple9_vir_instr *I, const BITSET_WORD *is_pub,
                const BITSET_WORD *direct_lanes, unsigned n, uint32_t dests[8])
{
   if (I->dest == AGX_APPLE9_VREG_INVALID || I->dest_components == 0 ||
       I->dest >= n || BITSET_TEST(is_pub, I->dest))
      return 0;

   if (I->op == AGX_APPLE9_VIR_SPLIT ||
       (I->dest_components > 1 && BITSET_TEST(direct_lanes, I->dest))) {
      unsigned count = 0;
      for (unsigned c = 0; c < I->dest_components && count < 8; ++c) {
         if (I->op == AGX_APPLE9_VIR_SPLIT && (I->dead_dest_mask & (1u << c)))
            continue;
         uint32_t v = I->dest + c;
         if (v < n && !BITSET_TEST(is_pub, v))
            dests[count++] = v;
      }
      return count;
   }

   dests[0] = I->dest;
   return 1;
}

static struct agx_apple9_vir_instr *
vir_block_logical_end_anchor(struct agx_apple9_block *block)
{
   struct agx_apple9_vir_instr *anchor = NULL;
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(block); I;
        I = agx_apple9_instr_prev(I)) {
      if (apple9_ra_vir_after_logical_end(I) || I->op == AGX_APPLE9_VIR_HALT)
         anchor = I;
      else
         break;
   }
   return anchor;
}

static struct agx_apple9_vir_instr *
vir_block_after_phis_anchor(struct agx_apple9_block *block)
{
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(block); I;
        I = agx_apple9_instr_next(I)) {
      if (I->op != AGX_APPLE9_VIR_PHI && !agx_apple9_is_block_entry_prefix(I))
         return I;
   }
   return NULL;
}

static struct agx_apple9_vir_instr *
vir_before_function_anchor(struct agx_apple9_vir_program *program)
{
   struct agx_apple9_block *entry = program->blocks;
   if (!entry)
      return NULL;
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(entry); I;
        I = agx_apple9_instr_next(I)) {
      if (I->op != AGX_APPLE9_VIR_ENTRY_REG)
         return I;
   }
   return NULL;
}

static void
vir_insert_at(struct agx_apple9_vir_program *program,
              struct agx_apple9_block *block,
              struct agx_apple9_vir_instr *before,
              struct agx_apple9_vir_instr *ins)
{
   if (before)
      agx_apple9_vir_move_before(program, ins, before);
   else
      agx_apple9_vir_move_to_block_end(program, ins, block);
}

static struct agx_apple9_vir_instr *
vir_emit_mov_at(struct agx_apple9_vir_program *program,
                struct agx_apple9_block *block,
                struct agx_apple9_vir_instr *before,
                uint32_t dst, uint32_t src, unsigned width)
{
   struct agx_apple9_block *saved = program->current_block;
   program->current_block = block;
   bool ok = agx_apple9_vir_emit_side_effect(program, AGX_APPLE9_VIR_MOV,
                                             AGX_APPLE9_ENC_PSEUDO, &src, 1, 0);
   program->current_block = saved;
   if (!ok)
      return NULL;

   struct agx_apple9_vir_instr *mov = agx_apple9_block_last_instr(block);
   mov->dest = dst;
   mov->dest_components = width;
   vir_insert_at(program, block, before, mov);
   return mov;
}

/* -------------------------------------------------------------------------
 * Logical-CFG liveness (dense BITSET_WORD per active block)
 * ------------------------------------------------------------------------- */

static inline bool
a9_spill_push_u32(struct util_dynarray *buf, uint32_t v)
{
   uint32_t *slot = util_dynarray_grow(buf, uint32_t, 1);
   if (unlikely(!slot))
      return false;
   *slot = v;
   return true;
}

static bool
vir_compute_liveness(struct agx_apple9_vir_program *program,
                     struct agx_apple9_block **cfg_blocks,
                     const BITSET_WORD *is_pub,
                     const BITSET_WORD *direct_lanes,
                     const struct apple9_ra_spill_state *state,
                     bool skip_mem,
                     bool set_kills)
{
   const struct apple9_ra_liveness_config cfg = {
      .mode = APPLE9_RA_LIVENESS_SPILL,
      .cfg_blocks = cfg_blocks,
      .num_blocks = program->num_cfg_blocks,
      .pub_defs = is_pub,
      .direct_lanes = direct_lanes,
      .spill_state = state,
      .skip_mem = skip_mem,
      .set_kills = set_kills,
   };
   return apple9_ra_liveness_run(program, &cfg);
}

#ifdef APPLE9_RA_VALIDATE
unsigned
apple9_ra_spill_calc_gpr_demand(const struct agx_apple9_vir_program *program,
                                const struct apple9_ra_spill_state *state)
{
   if (!program || !program->blocks || program->value_count == 0)
      return 0;

   void *memctx = ralloc_context(NULL);
   if (!memctx)
      return 0;
   unsigned n = program->value_count;

   /* Collect active CFG blocks (fall back to layout blocks if CFG unbuilt). */
   unsigned num_blocks = program->num_cfg_blocks;
   struct agx_apple9_vir_program *mut = (struct agx_apple9_vir_program *)program;
   if (num_blocks == 0) {
      if (!agx_apple9_vir_build_logical_cfg(mut)) {
         ralloc_free(memctx);
         return 0;
      }
      num_blocks = mut->num_cfg_blocks;
   }
   if (!num_blocks) {
      ralloc_free(memctx);
      return 0;
   }

   struct agx_apple9_block **cfg_blocks =
      rzalloc_array(memctx, struct agx_apple9_block *, num_blocks);
   if (!cfg_blocks) {
      ralloc_free(memctx);
      return 0;
   }
   for (struct agx_apple9_block *b = mut->blocks; b; b = b->next) {
      if (b->cfg_active && b->cfg_index < num_blocks)
         cfg_blocks[b->cfg_index] = b;
   }

   BITSET_WORD *is_pub = build_pub_bitset(program, memctx, n);
   if (!is_pub) {
      ralloc_free(memctx);
      return 0;
   }
   BITSET_WORD *direct_lanes = build_direct_lanes_bitset(program, is_pub, memctx, n);
   if (!direct_lanes ||
       !vir_compute_liveness(mut, cfg_blocks, is_pub, direct_lanes, state,
                             true, false)) {
      ralloc_free(memctx);
      return 0;
   }

   uint8_t *widths = rzalloc_array(memctx, uint8_t, n);
   if (!widths) {
      ralloc_free(memctx);
      return 0;
   }
   for (unsigned v = 0; v < n; ++v)
      widths[v] = apple9_ra_value_width(state, v);
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *b = cfg_blocks[bi];
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(b); I;
           I = agx_apple9_instr_next(I)) {
         if (I->dest < n && I->dest_components > 1 &&
             I->op != AGX_APPLE9_VIR_SPLIT && !BITSET_TEST(direct_lanes, I->dest))
            widths[I->dest] = I->dest_components;
      }
   }

   unsigned words = BITSET_WORDS(MAX2(n, 1u));
   BITSET_WORD *live = rzalloc_array(memctx, BITSET_WORD, words);
   unsigned peak = 0;

   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *b = cfg_blocks[bi];
      memcpy(live, b->live_out, words * sizeof(BITSET_WORD));
      unsigned pressure = 0;
      unsigned v;
      BITSET_FOREACH_SET(v, live, n)
         pressure += widths[v];
      peak = MAX2(peak, pressure);

      for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(b); I;
           I = agx_apple9_instr_prev(I)) {
         if (I->op == AGX_APPLE9_VIR_PHI ||
             I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
            continue;

         unsigned defs = 0;
         uint32_t dests[8];
         unsigned nd = vir_instr_dests(I, is_pub, direct_lanes, n, dests);
         for (unsigned d = 0; d < nd; ++d) {
            uint32_t dv = dests[d];
            if (apple9_ra_value_is_mem(state, dv))
               continue;
            unsigned sz = widths[dv];
            defs += sz;
            if (BITSET_TEST(live, dv)) {
               BITSET_CLEAR(live, dv);
               pressure -= sz;
            }
         }

         if (I->op == AGX_APPLE9_VIR_ABI_RETURN) {
            for (unsigned k = 0; k < program->live_out_count; ++k) {
               uint32_t sv = program->live_out[k];
               if (sv < n && !BITSET_TEST(is_pub, sv) &&
                   !apple9_ra_value_is_mem(state, sv) && !BITSET_TEST(live, sv)) {
                  BITSET_SET(live, sv);
                  pressure += widths[sv];
               }
            }
         } else {
            unsigned nr_srcs = agx_apple9_vir_nr_srcs(I);
            for (unsigned s = 0; s < nr_srcs; ++s) {
               uint32_t sv = agx_apple9_vir_src(I, s);
               if (sv < n && !BITSET_TEST(is_pub, sv) &&
                   !apple9_ra_value_is_mem(state, sv) && !BITSET_TEST(live, sv)) {
                  BITSET_SET(live, sv);
                  pressure += widths[sv];
               }
            }
         }

         /* Late-kill: sources and destinations overlap simultaneously. */
         peak = MAX2(peak, pressure + defs);
      }
   }

   ralloc_free(memctx);
   return peak;
}
#endif

/* -------------------------------------------------------------------------
 * Next-use map (compact flat array, O(live variables))
 * ------------------------------------------------------------------------- */

struct next_use_entry {
   uint32_t node;
   dist_t dist;
};

struct next_uses {
   struct next_use_entry *entries;
   uint32_t count;
   uint32_t capacity;
};

static inline void
init_next_uses(struct next_uses *nu)
{
   nu->entries = NULL;
   nu->count = 0;
   nu->capacity = 0;
}

static inline bool
next_uses_push(struct next_uses *nu, void *memctx, uint32_t node, dist_t dist)
{
   if (nu->count == nu->capacity) {
      if (nu->capacity > UINT32_MAX / 2u)
         return false;
      uint32_t new_cap = nu->capacity ? nu->capacity * 2u : 16u;
      struct next_use_entry *grown =
         reralloc_array_size(memctx, nu->entries, sizeof(*grown), new_cap);
      if (!grown)
         return false;
      nu->entries = grown;
      nu->capacity = new_cap;
   }
   nu->entries[nu->count++] = (struct next_use_entry){
      .node = node,
      .dist = dist,
   };
   return true;
}

#define foreach_next_use(nu, node_, dist_)                                     \
   for (uint32_t _nu_i = 0; _nu_i < (nu)->count; ++_nu_i)                      \
      for (uint32_t _terminator = 1, node_ = (nu)->entries[_nu_i].node,        \
                    UNUSED dist_ = (nu)->entries[_nu_i].dist;                  \
           _terminator != 0; _terminator = 0)

/* -------------------------------------------------------------------------
 * Loop nesting analysis on logical CFG
 * ------------------------------------------------------------------------- */

static unsigned *
compute_loop_ends(struct agx_apple9_block **cfg_blocks, unsigned num_blocks,
                  void *memctx)
{
   unsigned *loop_end = ralloc_array(memctx, unsigned, MAX2(num_blocks, 1u));
   if (!loop_end)
      return NULL;
   for (unsigned i = 0; i < MAX2(num_blocks, 1u); ++i)
      loop_end[i] = UINT_MAX;

   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *b = cfg_blocks[bi];
      if (!b->loop_header)
         continue;
      for (unsigned p = 0; p < b->num_cfg_preds; ++p) {
         struct agx_apple9_block *pred = b->cfg_preds[p];
         if (pred && pred->cfg_active && pred->cfg_index >= bi) {
            if (loop_end[bi] == UINT_MAX || pred->cfg_index > loop_end[bi])
               loop_end[bi] = pred->cfg_index;
         }
      }
   }
   return loop_end;
}

static inline bool
loop_contains(const unsigned *loop_end, unsigned header, unsigned blk)
{
   return loop_end[header] != UINT_MAX && header <= blk && blk <= loop_end[header];
}

struct spill_loop_interval {
   unsigned start;
   unsigned end;
};

static inline unsigned
loops_exited(const struct spill_loop_interval *loops, unsigned num_loops,
             const struct agx_apple9_block *pred,
             const struct agx_apple9_block *succ)
{
   unsigned exits = 0;
   const unsigned pi = pred->cfg_index;
   const unsigned si = succ->cfg_index;
   for (unsigned l = 0; l < num_loops && loops[l].start <= pi; ++l) {
      if (pi <= loops[l].end && !(loops[l].start <= si && si <= loops[l].end))
         ++exits;
   }
   return exits;
}

/* -------------------------------------------------------------------------
 * Braun-Hack spill context
 * ------------------------------------------------------------------------- */

struct spill_block {
   uint32_t W_exit[AGX_APPLE9_GPR_COUNT];
   unsigned nW_exit;

   uint32_t W_entry[AGX_APPLE9_GPR_COUNT];
   unsigned nW_entry;

   uint32_t *S_exit;
   unsigned nS_exit;

   uint32_t *S_entry;
   unsigned nS_entry;

   uint32_t cycles;

   struct next_uses next_use_in;
   struct next_uses next_use_out;
};

struct spill_ctx {
   void *memctx;
   struct agx_apple9_vir_program *program;
   struct apple9_ra_spill_state *state;
   const struct apple9_ra_spill_options *opts;
   struct agx_apple9_block **cfg_blocks;
   unsigned num_blocks;
   struct agx_apple9_block *block;

   const BITSET_WORD *is_pub;
   const BITSET_WORD *direct_lanes;
   bool has_abi_ret;

   BITSET_WORD *W;
   unsigned nW;

   dist_t *next_uses;
   uint32_t ip;

   BITSET_WORD *S;

   /* Width in 32-bit GPR units per original SSA value (0..n-1). */
   uint8_t *widths;

   /* Rematerializable defining VIR instruction per original SSA value, or NULL. */
   struct agx_apple9_vir_instr **remat;

   /* Tracks rematerializable values already materialized into RA_MEM at
    * function entry for spilled phi sources. */
   BITSET_WORD *remat_spilled;

   unsigned k;
   unsigned n;
   unsigned spill_base;

   struct spill_block *blocks;
   const unsigned *loop_end;

   unsigned *freq;
   uint32_t *members;
   dist_t *local_nu;
   uint32_t *local_touched;

   bool failed;
};

static inline struct spill_block *
spill_block(struct spill_ctx *ctx, const struct agx_apple9_block *block)
{
   return &ctx->blocks[block->cfg_index];
}

static inline unsigned
node_size(const struct spill_ctx *ctx, unsigned node)
{
   return ctx->widths[node];
}

/* -------------------------------------------------------------------------
 * Direct on-VIR immutable-uniform pure-ALU rematerialization (<= 4 ops)
 * ------------------------------------------------------------------------- */

static bool
can_remat_leaf(const struct agx_apple9_vir_instr *I, const BITSET_WORD *is_pub,
               unsigned n)
{
   return I->op == AGX_APPLE9_VIR_IMM && I->dest_components == 1 &&
          I->dest < n && !BITSET_TEST(is_pub, I->dest);
}

static bool
apple9_vir_remat_alu(const struct agx_apple9_vir_instr *I,
                     const BITSET_WORD *is_pub, unsigned n)
{
   if (I->dest == AGX_APPLE9_VREG_INVALID || I->dest_components != 1 ||
       I->dest >= n || BITSET_TEST(is_pub, I->dest) ||
       !agx_apple9_instr_is_pure_alu(I))
      return false;

   switch (I->op) {
   case AGX_APPLE9_VIR_IOR_UNIFORM:
   case AGX_APPLE9_VIR_IADD:
   case AGX_APPLE9_VIR_ISUB:
   case AGX_APPLE9_VIR_IAND:
   case AGX_APPLE9_VIR_IOR:
   case AGX_APPLE9_VIR_IXOR:
   case AGX_APPLE9_VIR_ISHR:
   case AGX_APPLE9_VIR_USHR:
   case AGX_APPLE9_VIR_ISHL:
   case AGX_APPLE9_VIR_FADD:
   case AGX_APPLE9_VIR_FSUB:
   case AGX_APPLE9_VIR_FMUL:
   case AGX_APPLE9_VIR_FADD_IMM:
   case AGX_APPLE9_VIR_FMUL_IMM:
   case AGX_APPLE9_VIR_SELECT:
   case AGX_APPLE9_VIR_BIT_COUNT:
   case AGX_APPLE9_VIR_BIT_REVERSE:
   case AGX_APPLE9_VIR_UFIND_MSB:
   case AGX_APPLE9_VIR_U2F32:
   case AGX_APPLE9_VIR_I2F32:
   case AGX_APPLE9_VIR_F2I32:
   case AGX_APPLE9_VIR_F2U32:
      return true;
   default:
      return false;
   }
}

static unsigned
find_apple9_remat(struct agx_apple9_vir_program *program,
                  struct apple9_ra_spill_state *state,
                  const struct apple9_ra_spill_options *opts,
                  struct agx_apple9_block **cfg_blocks, unsigned num_blocks,
                  const BITSET_WORD *is_pub, const uint8_t *widths,
                  struct agx_apple9_vir_instr **remat, void *memctx,
                  unsigned n, unsigned max_extra)
{
   /* Preamble writes make uniforms mutable, so forbid uniform-reading recipes
    * while still discovering pure literal-only ALU chains. */
   bool allow_uniform_remat = !opts->disable_uniform_remat;
   for (unsigned bi = 0; bi < num_blocks && allow_uniform_remat; ++bi) {
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(cfg_blocks[bi]);
           I; I = agx_apple9_instr_next(I)) {
         if (I->op == AGX_APPLE9_VIR_STORE_UNIFORM) {
            allow_uniform_remat = false;
            break;
         }
      }
   }

   uint8_t *cost = rzalloc_array(memctx, uint8_t, MAX2(n, 1u));
   unsigned *peak = rzalloc_array(memctx, unsigned, MAX2(n, 1u));
   bool *uses_uniform = rzalloc_array(memctx, bool, MAX2(n, 1u));
   if (!cost || !peak || !uses_uniform)
      return 0;

   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(cfg_blocks[bi]);
           I; I = agx_apple9_instr_next(I)) {
         if (can_remat_leaf(I, is_pub, n)) {
            cost[I->dest] = 1;
            peak[I->dest] = widths[I->dest];
         }
      }
   }

   unsigned extra = 0;
   bool progress;
   do {
      progress = false;
      for (unsigned bi = 0; bi < num_blocks; ++bi) {
         for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(cfg_blocks[bi]);
              I; I = agx_apple9_instr_next(I)) {
            if (!apple9_vir_remat_alu(I, is_pub, n) || cost[I->dest])
               continue;

            bool reads_uniform =
               (I->op == AGX_APPLE9_VIR_IOR_UNIFORM) ||
               (I->alu_src_uniform_mask != 0);
            if (reads_uniform && !allow_uniform_remat)
               continue;

            unsigned total = 1, held = 0, demand = 0;
            bool chain_uniform = reads_uniform;
            unsigned nr_srcs = agx_apple9_vir_nr_srcs(I);
            for (unsigned s = 0; s < nr_srcs; ++s) {
               uint32_t sv = agx_apple9_vir_src(I, s);
               if (sv >= n || BITSET_TEST(is_pub, sv) || !cost[sv]) {
                  total = 5;
                  break;
               }
               chain_uniform |= uses_uniform[sv];
               total += cost[sv];
               demand = MAX2(demand, held + peak[sv]);
               held += widths[sv];
            }

            if (total <= 4 && (!chain_uniform || allow_uniform_remat)) {
               unsigned width = widths[I->dest];
               demand = MAX2(demand, held + width);
               if (demand - width > max_extra)
                  continue;
               peak[I->dest] = demand;
               extra = MAX2(extra, demand - width);
               cost[I->dest] = total;
               uses_uniform[I->dest] = chain_uniform;
               remat[I->dest] = I;
               if (chain_uniform)
                  state->uniform_remat_used = true;
               progress = true;
            }
         }
      }
   } while (progress);

   return extra;
}

static struct agx_apple9_vir_instr *
remat_to_at(struct spill_ctx *ctx, struct agx_apple9_block *block,
            struct agx_apple9_vir_instr *before, uint32_t dst, unsigned node)
{
   struct agx_apple9_vir_instr *orig = ctx->remat[node];
   assert(orig && (can_remat_leaf(orig, ctx->is_pub, ctx->n) ||
                   apple9_vir_remat_alu(orig, ctx->is_pub, ctx->n)));

   uint32_t new_srcs[AGX_APPLE9_MAX_VIR_SRCS];
   unsigned nr_srcs = agx_apple9_vir_nr_srcs(orig);
   assert(nr_srcs <= AGX_APPLE9_MAX_VIR_SRCS);

   for (unsigned s = 0; s < nr_srcs; ++s) {
      uint32_t tmp = AGX_APPLE9_VREG_INVALID;
      if (!apple9_ra_vir_grow_values(ctx->program, ctx->state, 1, &tmp)) {
         ctx->state->oom = true;
         ctx->failed = true;
         return NULL;
      }
      ctx->state->value_width[tmp] = 1;
      if (!remat_to_at(ctx, block, before, tmp, orig->src[s]))
         return NULL;
      new_srcs[s] = tmp;
   }

   struct agx_apple9_block *saved = ctx->program->current_block;
   ctx->program->current_block = block;
   bool ok = agx_apple9_vir_emit_side_effect(ctx->program, orig->op,
                                             orig->encoding, new_srcs, nr_srcs,
                                             orig->immediate);
   ctx->program->current_block = saved;
   if (!ok) {
      ctx->state->oom = true;
      ctx->failed = true;
      return NULL;
   }

   struct agx_apple9_vir_instr *copy = agx_apple9_block_last_instr(block);
   *copy = *orig;
   copy->dest = dst;
   copy->dest_components = 1;
   copy->phi_block = NULL;
   copy->phi_edge = NULL;
   copy->phi_srcs = NULL;
   copy->phi_src_count = 0;
   copy->completion_consumer = NULL;
   copy->kill_mask = 0;
   copy->live_after_mask = 0;
   copy->nr_srcs = nr_srcs;
   for (unsigned s = 0; s < nr_srcs; ++s)
      copy->src[s] = new_srcs[s];

   vir_insert_at(ctx->program, block, before, copy);
   return copy;
}

static inline void
mark_mem_tuple(struct apple9_ra_spill_state *state, uint32_t base,
               unsigned width)
{
   unsigned w = MAX2(width, 1u);
   for (unsigned c = 0; c < w; ++c) {
      if (base + c < state->is_mem_capacity) {
         BITSET_SET(state->is_mem, base + c);
         state->value_width[base + c] = (c == 0) ? (uint8_t)w : 1u;
      }
   }
}

static void
insert_spill_at(struct spill_ctx *ctx, struct agx_apple9_block *block,
                struct agx_apple9_vir_instr *before, unsigned node)
{
   if (ctx->remat[node])
      return;

   if (ctx->opts->remat_only) {
      ctx->failed = true;
      return;
   }

   uint32_t mem_v = ctx->spill_base + node;
   unsigned width = ctx->widths[node];
   mark_mem_tuple(ctx->state, mem_v, width);
   ctx->state->has_spills = true;

   if (!vir_emit_mov_at(ctx->program, block, before, mem_v, node, width)) {
      ctx->state->oom = true;
      ctx->failed = true;
   }
}

static void
insert_reload_at(struct spill_ctx *ctx, struct agx_apple9_block *block,
                 struct agx_apple9_vir_instr *before, unsigned node)
{
   if (ctx->remat[node]) {
      remat_to_at(ctx, block, before, node, node);
   } else {
      uint32_t mem_v = ctx->spill_base + node;
      unsigned width = ctx->widths[node];
      mark_mem_tuple(ctx->state, mem_v, width);
      if (!vir_emit_mov_at(ctx->program, block, before, node, mem_v, width)) {
         ctx->state->oom = true;
         ctx->failed = true;
      }
   }
}

/* Map a non-critical CFG edge (pred -> succ) to its unique insertion point. */
static void
vir_edge_insertion_point(struct agx_apple9_block *pred,
                         struct agx_apple9_block *succ,
                         struct agx_apple9_block **block_out,
                         struct agx_apple9_vir_instr **before_out)
{
   if (vir_num_succs(pred) == 1) {
      *block_out = pred;
      *before_out = vir_block_logical_end_anchor(pred);
   } else {
      assert(succ->num_cfg_preds == 1 && "critical edge detected");
      *block_out = succ;
      *before_out = vir_block_after_phis_anchor(succ);
   }
}

/* -------------------------------------------------------------------------
 * Register-file set W and eviction (Belady MIN)
 * ------------------------------------------------------------------------- */

static inline void
insert_W(struct spill_ctx *ctx, unsigned v)
{
   assert(v < ctx->n);
   assert(!BITSET_TEST(ctx->W, v));
   BITSET_SET(ctx->W, v);
   ctx->nW += node_size(ctx, v);
}

static inline void
remove_W(struct spill_ctx *ctx, unsigned v)
{
   assert(v < ctx->n);
   assert(BITSET_TEST(ctx->W, v));
   BITSET_CLEAR(ctx->W, v);
   ctx->nW -= node_size(ctx, v);
}

static inline void
remove_W_if_present(struct spill_ctx *ctx, unsigned v)
{
   assert(v < ctx->n);
   if (BITSET_TEST(ctx->W, v))
      remove_W(ctx, v);
}

static uint32_t *
bitset_members(struct spill_ctx *ctx, const BITSET_WORD *set, unsigned *count)
{
   unsigned n = 0;
   unsigned i;
   BITSET_FOREACH_SET(i, set, ctx->n)
      ctx->members[n++] = i;

   uint32_t *out = ralloc_array(ctx->memctx, uint32_t, MAX2(n, 1u));
   if (unlikely(!out)) {
      ctx->state->oom = true;
      ctx->failed = true;
      *count = 0;
      return NULL;
   }
   if (n)
      memcpy(out, ctx->members, n * sizeof(*out));
   *count = n;
   return out;
}

struct candidate {
   unsigned node;
   dist_t dist;
};

static int
cmp_dist(const void *left_, const void *right_, void *ctx_)
{
   struct spill_ctx *ctx = ctx_;
   const struct candidate *left = left_;
   const struct candidate *right = right_;

   /* Rematerializing (with distance > 0) is strictly cheaper than spilling.
    * Within each class, sort ascending by next-use distance (nearest kept). */
   bool remat_left = ctx->remat[left->node] != NULL && left->dist > 0;
   bool remat_right = ctx->remat[right->node] != NULL && right->dist > 0;

   if (remat_left != remat_right)
      return remat_left ? 1 : -1;
   if (left->dist != right->dist)
      return (left->dist > right->dist) ? 1 : -1;
   return (left->node > right->node) - (left->node < right->node);
}

static void
limit_W(struct spill_ctx *ctx, struct agx_apple9_vir_instr *I, unsigned m)
{
   if (ctx->nW <= m)
      return;

   struct candidate candidates[AGX_APPLE9_GPR_COUNT * 2];
   unsigned j = 0;

   unsigned v;
   BITSET_FOREACH_SET(v, ctx->W, ctx->n) {
      assert(j < ARRAY_SIZE(candidates));
      dist_t raw = ctx->next_uses[v];
      dist_t rel = (raw == DIST_INFINITY) ? DIST_INFINITY
                   : (raw >= ctx->ip ? raw - ctx->ip : 0);
      candidates[j++] = (struct candidate){
         .node = v,
         .dist = rel,
      };
   }

   util_qsort_r(candidates, j, sizeof(struct candidate), cmp_dist, ctx);

   unsigned new_weight = 0;
   for (unsigned i = 0; i < j; ++i) {
      unsigned node = candidates[i].node;
      unsigned comps = node_size(ctx, node);

      if (new_weight + comps <= m) {
         new_weight += comps;
      } else {
         if (!BITSET_TEST(ctx->S, node) && candidates[i].dist < DIST_INFINITY) {
            insert_spill_at(ctx, ctx->block, I, node);
            BITSET_SET(ctx->S, node);
         }
         remove_W(ctx, node);
      }
   }
}

/* -------------------------------------------------------------------------
 * Local next-use precomputation & Belady MIN per block
 * ------------------------------------------------------------------------- */

static bool
a9_spill_push_dist(struct util_dynarray *buf, dist_t d)
{
   dist_t *slot = util_dynarray_grow(buf, dist_t, 1);
   if (unlikely(!slot))
      return false;
   *slot = d;
   return true;
}

static bool
calculate_local_next_use(struct spill_ctx *ctx, struct util_dynarray *out)
{
   struct spill_block *sb = spill_block(ctx, ctx->block);
   uint32_t ip = sb->cycles;
   bool ok = true;

   *out = UTIL_DYNARRAY_INIT;

   dist_t *nu = ctx->local_nu;
   uint32_t *touched = ctx->local_touched;
   uint32_t ntouched = 0;

#define LOCAL_NU_SET(v_, d_)                                                   \
   do {                                                                        \
      dist_t _d = (d_);                                                        \
      if (_d != DIST_INFINITY) {                                               \
         if (nu[(v_)] == DIST_INFINITY)                                        \
            touched[ntouched++] = (v_);                                        \
         nu[(v_)] = _d;                                                        \
      }                                                                        \
   } while (0)

   foreach_next_use(&sb->next_use_out, i, dist) {
      LOCAL_NU_SET(i, dist_sum(ip, dist));
   }

   for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(ctx->block);
        I && ok; I = agx_apple9_instr_prev(I)) {
      ip -= 1u;

      if (I->op == AGX_APPLE9_VIR_PHI ||
          I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
         continue;

      if (I->op == AGX_APPLE9_VIR_ABI_RETURN) {
         for (unsigned k = 0; k < ctx->program->live_out_count; ++k) {
            uint32_t v = ctx->program->live_out[k];
            if (v < ctx->n && !BITSET_TEST(ctx->is_pub, v)) {
               if (unlikely(!a9_spill_push_dist(out, nu[v]))) {
                  ok = false;
                  break;
               }
               LOCAL_NU_SET(v, ip);
            }
         }
         continue;
      }

      unsigned nr_srcs = agx_apple9_vir_nr_srcs(I);
      for (unsigned s = 0; s < nr_srcs; ++s) {
         uint32_t v = agx_apple9_vir_src(I, s);
         if (v >= ctx->n || BITSET_TEST(ctx->is_pub, v))
            continue;
         if (unlikely(!a9_spill_push_dist(out, nu[v]))) {
            ok = false;
            break;
         }
         LOCAL_NU_SET(v, ip);
      }
      if (!ok)
         break;

      uint32_t dests[8];
      unsigned nd = vir_instr_dests(I, ctx->is_pub, ctx->direct_lanes, ctx->n, dests);
      for (int d = (int)nd - 1; d >= 0; --d) {
         if (unlikely(!a9_spill_push_dist(out, nu[dests[d]]))) {
            ok = false;
            break;
         }
      }
   }

#undef LOCAL_NU_SET
   assert(!ok || ip == 0);
   for (uint32_t i = 0; i < ntouched; ++i)
      nu[touched[i]] = DIST_INFINITY;
   if (!ok) {
      util_dynarray_fini(out);
      ctx->state->oom = true;
      ctx->failed = true;
   }
   return ok;
}

static void
min_algorithm(struct spill_ctx *ctx)
{
   struct spill_block *sblock = spill_block(ctx, ctx->block);
   struct util_dynarray local_next_ip;
   if (!calculate_local_next_use(ctx, &local_next_ip))
      return;

   foreach_next_use(&sblock->next_use_in, key, dist) {
      assert(key < ctx->n);
      ctx->next_uses[key] = dist;
   }

   dist_t *next_ips = util_dynarray_element(&local_next_ip, dist_t, 0);
   unsigned next_use_cursor =
      util_dynarray_num_elements(&local_next_ip, dist_t);

   struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(ctx->block);
   if (ctx->block->num_cfg_preds == 0 && ctx->nW > ctx->k) {
      limit_W(ctx, I, ctx->k);
      if (ctx->failed) {
         util_dynarray_fini(&local_next_ip);
         return;
      }
   }
   while (I) {
      /* Save next pointer before inserting reloads/spills around I. */
      struct agx_apple9_vir_instr *next_I = agx_apple9_instr_next(I);
      assert(ctx->nW <= ctx->k);

      if (I->op == AGX_APPLE9_VIR_PHI) {
         if (I->dest < ctx->n && !BITSET_TEST(ctx->is_pub, I->dest) &&
             !BITSET_TEST(ctx->W, I->dest)) {
            uint32_t mem_v = ctx->spill_base + I->dest;
            unsigned width = ctx->widths[I->dest];
            I->dest = mem_v;
            I->dest_components = width;
            mark_mem_tuple(ctx->state, mem_v, width);
            ctx->state->has_spills = true;
         }
         ctx->ip += 1u;
         I = next_I;
         continue;
      }

      if (I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
         ctx->ip += 1u;
         I = next_I;
         continue;
      }

      if (I->op == AGX_APPLE9_VIR_ABI_RETURN) {
         uint32_t R[AGX_APPLE9_MAX_ABI_REGS];
         unsigned nR = 0;

         for (unsigned k = 0; k < ctx->program->live_out_count; ++k) {
            uint32_t v = ctx->program->live_out[k];
            if (v >= ctx->n || BITSET_TEST(ctx->is_pub, v))
               continue;
            if (BITSET_TEST(ctx->W, v))
               continue;
            assert(BITSET_TEST(ctx->S, v));
            assert(nR < ARRAY_SIZE(R));
            R[nR++] = v;
            insert_W(ctx, v);
         }

         limit_W(ctx, I, ctx->k);

         for (int k = (int)ctx->program->live_out_count - 1; k >= 0; --k) {
            uint32_t v = ctx->program->live_out[k];
            if (v >= ctx->n || BITSET_TEST(ctx->is_pub, v))
               continue;
            assert(next_use_cursor >= 1);
            dist_t next_ip = next_ips[--next_use_cursor];
            if (next_ip == DIST_INFINITY)
               remove_W_if_present(ctx, v);
            else
               ctx->next_uses[v] = next_ip;
         }

         for (unsigned r = 0; r < nR; ++r)
            insert_reload_at(ctx, ctx->block, I, R[r]);

         ctx->ip += 1u;
         I = next_I;
         continue;
      }

      uint32_t R[AGX_APPLE9_MAX_VIR_SRCS];
      unsigned nR = 0;
      unsigned nr_srcs = agx_apple9_vir_nr_srcs(I);

      for (unsigned s = 0; s < nr_srcs; ++s) {
         uint32_t node = agx_apple9_vir_src(I, s);
         if (node >= ctx->n || BITSET_TEST(ctx->is_pub, node))
            continue;
         if (BITSET_TEST(ctx->W, node))
            continue;
         assert(BITSET_TEST(ctx->S, node));
         assert(nR < ARRAY_SIZE(R));
         R[nR++] = node;
         insert_W(ctx, node);
      }

      /* Make room for reloaded sources. */
      limit_W(ctx, I, ctx->k);

      uint32_t dests[8];
      unsigned nd = vir_instr_dests(I, ctx->is_pub, ctx->direct_lanes, ctx->n, dests);
      dist_t dest_next_ip[8];
      unsigned dest_size = 0;
      for (unsigned d = 0; d < nd; ++d) {
         assert(next_use_cursor >= 1);
         dest_next_ip[d] = next_ips[--next_use_cursor];
         if (dest_next_ip[d] != DIST_INFINITY)
            ctx->next_uses[dests[d]] = dest_next_ip[d];
         dest_size += node_size(ctx, dests[d]);
      }

      /* Make room for destinations while keeping current sources live. */
      assert(dest_size <= ctx->k);
      limit_W(ctx, I, ctx->k - dest_size);

      for (unsigned d = 0; d < nd; ++d) {
         if (dest_next_ip[d] != DIST_INFINITY)
            insert_W(ctx, dests[d]);
      }

      /* Late-kill source updates. */
      for (int s = (int)nr_srcs - 1; s >= 0; --s) {
         uint32_t v = agx_apple9_vir_src(I, (unsigned)s);
         if (v >= ctx->n || BITSET_TEST(ctx->is_pub, v))
            continue;
         assert(next_use_cursor >= 1);
         dist_t next_ip = next_ips[--next_use_cursor];
         assert((next_ip == DIST_INFINITY) ==
                agx_apple9_vir_src_killed(I, (unsigned)s));
         if (next_ip == DIST_INFINITY)
            remove_W_if_present(ctx, v);
         else
            ctx->next_uses[v] = next_ip;
      }

      /* Emit reloads before I. */
      for (unsigned r = 0; r < nR; ++r)
         insert_reload_at(ctx, ctx->block, I, R[r]);

      ctx->ip += 1u;
      I = next_I;
   }

   /* If this is an exit block with program->output (or live_out[] without
    * ABI_RETURN), reload any exit value that is currently spilled so it is
    * materialized in a GPR at program exit. */
   if (vir_block_is_exit(ctx->block)) {
      struct agx_apple9_vir_instr *end_anchor =
         vir_block_logical_end_anchor(ctx->block);
      if (ctx->program->output < ctx->n &&
          !BITSET_TEST(ctx->is_pub, ctx->program->output) &&
          !BITSET_TEST(ctx->W, ctx->program->output)) {
         insert_W(ctx, ctx->program->output);
         limit_W(ctx, end_anchor, ctx->k);
         insert_reload_at(ctx, ctx->block, end_anchor, ctx->program->output);
      }
      if (!ctx->has_abi_ret) {
         for (unsigned k = 0; k < ctx->program->live_out_count; ++k) {
            uint32_t v = ctx->program->live_out[k];
            if (v < ctx->n && !BITSET_TEST(ctx->is_pub, v) &&
                !BITSET_TEST(ctx->W, v)) {
               insert_W(ctx, v);
               limit_W(ctx, end_anchor, ctx->k);
               insert_reload_at(ctx, ctx->block, end_anchor, v);
            }
         }
      }
   }

   assert(next_use_cursor == 0);

   unsigned v;
   BITSET_FOREACH_SET(v, ctx->W, ctx->n)
      sblock->W_exit[sblock->nW_exit++] = v;

   sblock->S_exit = bitset_members(ctx, ctx->S, &sblock->nS_exit);
   util_dynarray_fini(&local_next_ip);
}

/* -------------------------------------------------------------------------
 * Block entry sets W_entry / S_entry (Section 4.2 of Braun & Hack)
 * ------------------------------------------------------------------------- */

static unsigned
block_max_pressure(struct spill_ctx *ctx, struct agx_apple9_block *block,
                   BITSET_WORD *live, BITSET_WORD *used)
{
   memset(live, 0, BITSET_BYTES(ctx->n));
   unsigned pressure = 0;
   unsigned i;
   BITSET_FOREACH_SET(i, block->live_out, ctx->n) {
      if (!ctx->remat[i]) {
         BITSET_SET(live, i);
         pressure += node_size(ctx, i);
      }
   }

   unsigned max = pressure;
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(block); I;
        I = agx_apple9_instr_prev(I)) {
      if (I->op == AGX_APPLE9_VIR_PHI)
         break;
      if (I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
         continue;

      unsigned defs = 0;
      uint32_t dests[8];
      unsigned nd = vir_instr_dests(I, ctx->is_pub, ctx->direct_lanes, ctx->n, dests);
      for (unsigned d = 0; d < nd; ++d) {
         unsigned v = dests[d];
         defs += node_size(ctx, v);
         if (BITSET_TEST(live, v)) {
            BITSET_CLEAR(live, v);
            pressure -= node_size(ctx, v);
         }
      }

      unsigned remat_srcs = 0;
      if (I->op == AGX_APPLE9_VIR_ABI_RETURN) {
         for (unsigned k = 0; k < ctx->program->live_out_count; ++k) {
            uint32_t v = ctx->program->live_out[k];
            if (v >= ctx->n || BITSET_TEST(ctx->is_pub, v))
               continue;
            BITSET_SET(used, v);
            if (ctx->remat[v]) {
               remat_srcs += node_size(ctx, v);
            } else if (!BITSET_TEST(live, v)) {
               BITSET_SET(live, v);
               pressure += node_size(ctx, v);
            }
         }
      } else {
         unsigned nr_srcs = agx_apple9_vir_nr_srcs(I);
         for (unsigned s = 0; s < nr_srcs; ++s) {
            uint32_t v = agx_apple9_vir_src(I, s);
            if (v >= ctx->n || BITSET_TEST(ctx->is_pub, v))
               continue;
            BITSET_SET(used, v);
            if (ctx->remat[v]) {
               remat_srcs += node_size(ctx, v);
            } else if (!BITSET_TEST(live, v)) {
               BITSET_SET(live, v);
               pressure += node_size(ctx, v);
            }
         }
      }

      max = MAX2(max, pressure + remat_srcs + defs);
   }
   return max;
}

static bool
in_preheader_w_exit(struct spill_ctx *ctx, struct agx_apple9_block *header,
                    unsigned node)
{
   agx_apple9_foreach_phi(header, phi) {
      if (phi->dest == node)
         return true;
   }

   for (unsigned p = 0; p < header->num_cfg_preds; ++p) {
      struct agx_apple9_block *pred = header->cfg_preds[p];
      if (!pred || !pred->cfg_active || pred->cfg_index >= header->cfg_index)
         continue;
      struct spill_block *sp = spill_block(ctx, pred);
      bool found = false;
      for (unsigned i = 0; i < sp->nW_exit && !found; ++i)
         found = (sp->W_exit[i] == node);
      if (!found)
         return false;
   }
   return true;
}

static void
compute_w_entry_loop_header(struct spill_ctx *ctx)
{
   struct agx_apple9_block *block = ctx->block;
   struct spill_block *sb = spill_block(ctx, block);

   unsigned nP = 0;
   foreach_next_use(&sb->next_use_in, i, dist) {
      (void)i;
      (void)dist;
      ++nP;
   }
   if (!nP)
      return;

   struct candidate *candidates = calloc(nP, sizeof(*candidates));
   if (!candidates) {
      ctx->state->oom = true;
      ctx->failed = true;
      return;
   }
   unsigned j = 0;
   foreach_next_use(&sb->next_use_in, i, dist) {
      candidates[j++] = (struct candidate){.node = i, .dist = dist};
   }
   util_qsort_r(candidates, j, sizeof(*candidates), cmp_dist, ctx);

   unsigned through_budget = ctx->k;
   BITSET_WORD *used = NULL;
   unsigned end = ctx->loop_end[block->cfg_index];
   if (end != UINT_MAX) {
      BITSET_WORD *live = malloc(BITSET_BYTES(ctx->n));
      used = calloc(BITSET_WORDS(ctx->n), sizeof(BITSET_WORD));
      if (!live || !used) {
         free(live);
         free(used);
         free(candidates);
         ctx->state->oom = true;
         ctx->failed = true;
         return;
      }
      unsigned peak = 0;
      for (unsigned bi = block->cfg_index; bi <= end; ++bi) {
         struct agx_apple9_block *b = ctx->cfg_blocks[bi];
         peak = MAX2(peak, block_max_pressure(ctx, b, live, used));
         agx_apple9_foreach_phi(b, phi) {
            unsigned nr_srcs = agx_apple9_vir_nr_srcs(phi);
            for (unsigned s = 0; s < nr_srcs && s < b->num_cfg_preds; ++s) {
               struct agx_apple9_block *pred = b->cfg_preds[s];
               uint32_t sv = agx_apple9_vir_src(phi, s);
               if (pred && pred->cfg_active &&
                   loop_contains(ctx->loop_end, block->cfg_index, pred->cfg_index) &&
                   sv < ctx->n && !BITSET_TEST(ctx->is_pub, sv))
                  BITSET_SET(used, sv);
            }
         }
      }
      free(live);

      unsigned through = 0;
      for (unsigned i = 0; i < j; ++i) {
         unsigned v = candidates[i].node;
         if (!BITSET_TEST(used, v) && !ctx->remat[v])
            through += node_size(ctx, v);
      }
      unsigned own = peak > through ? peak - through : 0;
      through_budget = own < ctx->k ? ctx->k - own : 0;
   }

   unsigned through_taken = 0;
   for (unsigned i = 0; i < j; ++i) {
      unsigned node = candidates[i].node;
      unsigned comps = node_size(ctx, node);
      bool through = used && !BITSET_TEST(used, node);

      bool fits = (ctx->nW + comps) <= ctx->k;
      if (through) {
         fits &= (through_taken + comps <= through_budget) &&
                 in_preheader_w_exit(ctx, block, node);
      }

      if (fits) {
         insert_W(ctx, node);
         sb->W_entry[sb->nW_entry++] = node;
         if (through)
            through_taken += comps;
      }
   }

   assert(ctx->nW <= ctx->k);
   free(candidates);
   free(used);
}

static void
compute_w_entry(struct spill_ctx *ctx)
{
   struct agx_apple9_block *block = ctx->block;
   struct spill_block *sb = spill_block(ctx, block);

   if (block->num_cfg_preds == 0) {
      /* Pre-defined entry inputs (e.g. agx_apple9_vir_input()) are live-in
       * at block 0 without a defining instruction. They start resident in
       * GPRs, not in spill memory; any excess over ctx->k is spilled at the
       * start of min_algorithm() before the first original instruction. */
      foreach_next_use(&sb->next_use_in, i, dist) {
         (void)dist;
         insert_W(ctx, i);
         if (sb->nW_entry < ARRAY_SIZE(sb->W_entry))
            sb->W_entry[sb->nW_entry++] = i;
      }
      return;
   }

   if (block->loop_header) {
      compute_w_entry_loop_header(ctx);
      return;
   }

   unsigned *freq = ctx->freq;
   for (unsigned p = 0; p < block->num_cfg_preds; ++p) {
      struct spill_block *sp = spill_block(ctx, block->cfg_preds[p]);
      for (unsigned i = 0; i < sp->nW_exit; ++i)
         freq[sp->W_exit[i]]++;
   }

   struct util_dynarray candidate_array;
   util_dynarray_init(&candidate_array, NULL);

   foreach_next_use(&sb->next_use_in, i, dist) {
      if (freq[i] == block->num_cfg_preds) {
         insert_W(ctx, i);
      } else if (freq[i]) {
         struct candidate *slot =
            util_dynarray_grow(&candidate_array, struct candidate, 1);
         if (unlikely(!slot)) {
            ctx->state->oom = true;
            ctx->failed = true;
            break;
         }
         *slot = (struct candidate){.node = i, .dist = dist};
      }
   }

   for (unsigned p = 0; p < block->num_cfg_preds; ++p) {
      struct spill_block *sp = spill_block(ctx, block->cfg_preds[p]);
      for (unsigned i = 0; i < sp->nW_exit; ++i)
         freq[sp->W_exit[i]] = 0;
   }

   if (ctx->failed) {
      util_dynarray_fini(&candidate_array);
      return;
   }

   bool loaded_nu = false;
   agx_apple9_foreach_phi(block, phi) {
      if (phi->dest >= ctx->n || BITSET_TEST(ctx->is_pub, phi->dest))
         continue;

      bool all_found = true, any_found = false;
      unsigned nr_srcs = agx_apple9_vir_nr_srcs(phi);
      for (unsigned p = 0; p < block->num_cfg_preds && p < nr_srcs; ++p) {
         uint32_t sv = agx_apple9_vir_src(phi, p);
         if (sv == AGX_APPLE9_VREG_INVALID || sv >= ctx->n ||
             BITSET_TEST(ctx->is_pub, sv))
            continue;

         struct spill_block *sp = spill_block(ctx, block->cfg_preds[p]);
         bool found = false;
         for (unsigned i = 0; i < sp->nW_exit; ++i) {
            if (sp->W_exit[i] == sv) {
               found = true;
               break;
            }
         }
         all_found &= found;
         any_found |= found;
      }

      if (!(ctx->opts->spill_partial_phi_sources ? any_found : all_found))
         continue;

      if (!loaded_nu) {
         foreach_next_use(&sb->next_use_in, k, d)
            ctx->local_nu[k] = d;
         loaded_nu = true;
      }

      struct candidate *slot =
         util_dynarray_grow(&candidate_array, struct candidate, 1);
      if (unlikely(!slot)) {
         ctx->state->oom = true;
         ctx->failed = true;
         break;
      }
      *slot = (struct candidate){
         .node = phi->dest,
         .dist = ctx->local_nu[phi->dest],
      };
   }
   if (loaded_nu) {
      foreach_next_use(&sb->next_use_in, k, d) {
         (void)d;
         ctx->local_nu[k] = DIST_INFINITY;
      }
   }
   if (ctx->failed) {
      util_dynarray_fini(&candidate_array);
      return;
   }

   struct candidate *candidates = candidate_array.data;
   unsigned j = util_dynarray_num_elements(&candidate_array, struct candidate);
   util_qsort_r(candidates, j, sizeof(*candidates), cmp_dist, ctx);

   for (unsigned i = 0; i < j; ++i) {
      unsigned node = candidates[i].node;
      unsigned comps = node_size(ctx, node);
      if (ctx->nW + comps <= ctx->k) {
         insert_W(ctx, node);
         sb->W_entry[sb->nW_entry++] = node;
      }
   }

   assert(ctx->nW <= ctx->k);
   util_dynarray_fini(&candidate_array);
}

static void
compute_s_entry(struct spill_ctx *ctx)
{
   struct agx_apple9_block *block = ctx->block;
   unsigned v;

   for (unsigned p = 0; p < block->num_cfg_preds; ++p) {
      struct spill_block *sp = spill_block(ctx, block->cfg_preds[p]);
      for (unsigned i = 0; i < sp->nS_exit; ++i) {
         v = sp->S_exit[i];
         if (BITSET_TEST(block->live_in, v))
            BITSET_SET(ctx->S, v);
      }
   }

   BITSET_FOREACH_SET(v, block->live_in, ctx->n) {
      if (!BITSET_TEST(ctx->W, v))
         BITSET_SET(ctx->S, v);
   }

   struct spill_block *sb = spill_block(ctx, block);
   sb->S_entry = bitset_members(ctx, ctx->S, &sb->nS_entry);
}

/* -------------------------------------------------------------------------
 * Block-boundary coupling code
 * ------------------------------------------------------------------------- */

static inline unsigned
chase_mem_index(uint32_t v, unsigned spill_base)
{
   return v >= spill_base ? (v - spill_base) : v;
}

static void
insert_coupling_code(struct spill_ctx *ctx, struct agx_apple9_block *pred,
                     struct agx_apple9_block *succ)
{
   struct spill_block *sp = spill_block(ctx, pred);
   struct spill_block *ss = spill_block(ctx, succ);
   unsigned pred_idx = agx_apple9_block_pred_index(succ, pred);
   assert(pred_idx != UINT_MAX);

   for (unsigned i = 0; i < sp->nS_exit; ++i)
      BITSET_SET(ctx->S, sp->S_exit[i]);
   for (unsigned i = 0; i < sp->nW_exit; ++i)
      BITSET_SET(ctx->W, sp->W_exit[i]);

   /* Pass 1: Spilled phis (phi->dest in RA_MEM). */
   agx_apple9_foreach_phi(succ, phi) {
      if (!apple9_ra_value_is_mem(ctx->state, phi->dest))
         continue;
      if (pred_idx >= agx_apple9_vir_nr_srcs(phi))
         continue;

      uint32_t sv = agx_apple9_vir_src(phi, pred_idx);
      if (sv == AGX_APPLE9_VREG_INVALID || sv >= ctx->n ||
          BITSET_TEST(ctx->is_pub, sv))
         continue;

      if (ctx->remat[sv] && ctx->remat[sv]->op == AGX_APPLE9_VIR_IMM &&
          ctx->widths[sv] == 1) {
         /* Carry scalar literal phi sources directly as APPLE9_RA_LOC_IMM into
          * phi-edge lowering instead of spilling constants at shader entry and
          * fanning out MEM<-MEM scratch copies. */
         uint32_t imm_sv = ctx->spill_base + sv;
         mark_mem_tuple(ctx->state, imm_sv, 1);
         BITSET_SET(ctx->state->is_imm, imm_sv);
         ctx->state->imm_val[imm_sv] = ctx->remat[sv]->immediate;
         *agx_apple9_vir_src_ptr(phi, pred_idx) = imm_sv;
         continue;
      }

      if (ctx->remat[sv]) {
         /* Rematerializable phi source entering a spilled phi: materialize
          * into a fresh GPR and spill once at function entry (pressure 0,
          * dominates all predecessors). */
         if (!BITSET_TEST(ctx->remat_spilled, sv)) {
            struct agx_apple9_block *entry = ctx->program->blocks;
            struct agx_apple9_vir_instr *anchor =
               vir_before_function_anchor(ctx->program);
            uint32_t tmp = AGX_APPLE9_VREG_INVALID;
            if (!apple9_ra_vir_grow_values(ctx->program, ctx->state, 1, &tmp)) {
               ctx->state->oom = true;
               ctx->failed = true;
               goto cleanup;
            }
            ctx->state->value_width[tmp] = 1;
            remat_to_at(ctx, entry, anchor, tmp, sv);
            if (ctx->failed)
               goto cleanup;

            uint32_t mem_v = ctx->spill_base + sv;
            if (!vir_emit_mov_at(ctx->program, entry, anchor, mem_v, tmp,
                                 ctx->widths[sv])) {
               ctx->state->oom = true;
               ctx->failed = true;
               goto cleanup;
            }
            mark_mem_tuple(ctx->state, mem_v, ctx->widths[sv]);
            ctx->state->has_spills = true;
            BITSET_SET(ctx->remat_spilled, sv);
         }
      } else if (!BITSET_TEST(ctx->S, sv)) {
         struct agx_apple9_vir_instr *end_anchor =
            vir_block_logical_end_anchor(pred);
         insert_spill_at(ctx, pred, end_anchor, sv);
         if (ctx->failed)
            goto cleanup;
      }

      uint32_t mem_sv = ctx->spill_base + sv;
      mark_mem_tuple(ctx->state, mem_sv, ctx->widths[sv]);
      *agx_apple9_vir_src_ptr(phi, pred_idx) = mem_sv;
   }

   /* Pass 2: Values in S_entry of succ must be spilled along the edge. */
   agx_apple9_foreach_phi(succ, phi) {
      unsigned orig = chase_mem_index(phi->dest, ctx->spill_base);
      if (orig < ctx->n)
         BITSET_SET(ctx->S, orig);
   }

   for (unsigned i = 0; i < ss->nS_entry; ++i) {
      unsigned v = ss->S_entry[i];
      if (BITSET_TEST(ctx->S, v))
         continue;
      struct agx_apple9_block *ins_blk;
      struct agx_apple9_vir_instr *ins_before;
      vir_edge_insertion_point(pred, succ, &ins_blk, &ins_before);
      insert_spill_at(ctx, ins_blk, ins_before, v);
   }

   /* Restore S to empty, then mark GPR phi dests in S to skip them in Pass 3. */
   for (unsigned i = 0; i < sp->nS_exit; ++i)
      BITSET_CLEAR(ctx->S, sp->S_exit[i]);
   agx_apple9_foreach_phi(succ, phi) {
      unsigned orig = chase_mem_index(phi->dest, ctx->spill_base);
      if (orig < ctx->n)
         BITSET_CLEAR(ctx->S, orig);
   }
   agx_apple9_foreach_phi(succ, phi) {
      if (!apple9_ra_value_is_mem(ctx->state, phi->dest) && phi->dest < ctx->n)
         BITSET_SET(ctx->S, phi->dest);
   }

   /* Pass 3: Values in W_entry of succ must be in GPR along the edge. */
   for (unsigned i = 0; i < ss->nW_entry; ++i) {
      unsigned node = ss->W_entry[i];
      if (BITSET_TEST(ctx->W, node) || BITSET_TEST(ctx->S, node))
         continue;
      struct agx_apple9_block *ins_blk;
      struct agx_apple9_vir_instr *ins_before;
      vir_edge_insertion_point(pred, succ, &ins_blk, &ins_before);
      insert_reload_at(ctx, ins_blk, ins_before, node);
   }

   /* Pass 4: GPR phis must have their incoming source in GPR on the edge. */
   agx_apple9_foreach_phi(succ, phi) {
      if (apple9_ra_value_is_mem(ctx->state, phi->dest))
         continue;
      if (pred_idx >= agx_apple9_vir_nr_srcs(phi))
         continue;
      uint32_t sv = agx_apple9_vir_src(phi, pred_idx);
      if (sv == AGX_APPLE9_VREG_INVALID || sv >= ctx->n ||
          BITSET_TEST(ctx->is_pub, sv))
         continue;
      if (!BITSET_TEST(ctx->W, sv)) {
         struct agx_apple9_block *ins_blk;
         struct agx_apple9_vir_instr *ins_before;
         vir_edge_insertion_point(pred, succ, &ins_blk, &ins_before);
         insert_reload_at(ctx, ins_blk, ins_before, sv);
      }
   }

cleanup:
   agx_apple9_foreach_phi(succ, phi) {
      unsigned orig = chase_mem_index(phi->dest, ctx->spill_base);
      if (orig < ctx->n)
         BITSET_CLEAR(ctx->S, orig);
   }
   for (unsigned i = 0; i < sp->nS_exit; ++i)
      BITSET_CLEAR(ctx->S, sp->S_exit[i]);
   for (unsigned i = 0; i < sp->nW_exit; ++i)
      BITSET_CLEAR(ctx->W, sp->W_exit[i]);
}

/* -------------------------------------------------------------------------
 * Global next-use distance dataflow
 * ------------------------------------------------------------------------- */

static bool
global_next_use_distances(struct agx_apple9_vir_program *program,
                          struct agx_apple9_block **cfg_blocks,
                          unsigned num_blocks,
                          const BITSET_WORD *is_pub,
                          const BITSET_WORD *direct_lanes,
                          bool has_abi_ret,
                          void *memctx,
                          struct spill_block *blocks,
                          const unsigned *loop_end)
{
   static_assert(DIST_INFINITY == UINT32_MAX,
                 "memset 0xff requires DIST_INFINITY == UINT32_MAX");

   unsigned n = program->value_count;
   unsigned n_alloc = MAX2(n, 1u);
   unsigned num_loops = 0;
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      if (loop_end[bi] != UINT_MAX)
         ++num_loops;
   }
   struct spill_loop_interval *loops = NULL;
   if (num_loops) {
      loops = ralloc_array(memctx, struct spill_loop_interval, num_loops);
      if (!loops)
         return false;
      unsigned idx = 0;
      for (unsigned bi = 0; bi < num_blocks; ++bi) {
         if (loop_end[bi] != UINT_MAX) {
            loops[idx].start = bi;
            loops[idx].end = loop_end[bi];
            ++idx;
         }
      }
   }

   dist_t *tmp_dist = malloc(n_alloc * sizeof(*tmp_dist));
   uint32_t *tmp_nodes = malloc(n_alloc * sizeof(*tmp_nodes));
   uint32_t *out_idx = malloc(n_alloc * sizeof(*out_idx));
   BITSET_WORD *tmp_seen = calloc(BITSET_WORDS(n_alloc), sizeof(BITSET_WORD));
   if (!tmp_dist || !tmp_nodes || !out_idx || !tmp_seen) {
      free(tmp_dist);
      free(tmp_nodes);
      free(out_idx);
      free(tmp_seen);
      return false;
   }
   memset(tmp_dist, 0xff, n_alloc * sizeof(*tmp_dist));
   memset(out_idx, 0xff, n_alloc * sizeof(*out_idx));

   u_worklist worklist;
   u_worklist_init(&worklist, num_blocks, NULL);
   if (unlikely(!worklist.present || !worklist.entries)) {
      u_worklist_fini(&worklist);
      free(tmp_dist);
      free(tmp_nodes);
      free(out_idx);
      free(tmp_seen);
      return false;
   }

   bool ok = true;
   for (unsigned bi = 0; bi < num_blocks && ok; ++bi) {
      struct agx_apple9_block *b = cfg_blocks[bi];
      struct spill_block *sb = &blocks[bi];
      init_next_uses(&sb->next_use_in);
      init_next_uses(&sb->next_use_out);

      sb->cycles = 0;
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(b); I;
           I = agx_apple9_instr_next(I))
         sb->cycles += 1u;

      /* Seed exit blocks identically to vir_compute_liveness(). */
      if (vir_block_is_exit(b)) {
         if (program->output < n && !BITSET_TEST(is_pub, program->output)) {
            out_idx[program->output] = sb->next_use_out.count;
            ok &= next_uses_push(&sb->next_use_out, memctx, program->output, 0);
         }
         if (!has_abi_ret) {
            for (unsigned k = 0; k < program->live_out_count && ok; ++k) {
               uint32_t v = program->live_out[k];
               if (v < n && !BITSET_TEST(is_pub, v) &&
                   out_idx[v] == UINT32_MAX) {
                  out_idx[v] = sb->next_use_out.count;
                  ok &= next_uses_push(&sb->next_use_out, memctx, v, 0);
               }
            }
         }
         for (uint32_t i = 0; i < sb->next_use_out.count; ++i)
            out_idx[sb->next_use_out.entries[i].node] = UINT32_MAX;
      }

      u_worklist_push_head(&worklist, b, cfg_index);
   }

   if (!ok) {
      u_worklist_fini(&worklist);
      free(tmp_dist);
      free(tmp_nodes);
      free(out_idx);
      free(tmp_seen);
      return false;
   }

   struct block_facts {
      unsigned *gen_node;
      uint32_t *gen_dist;
      unsigned *kill;
      unsigned gen_count, kill_count;
   } *facts = rzalloc_array(memctx, struct block_facts, MAX2(num_blocks, 1u));

   BITSET_WORD *defined = calloc(BITSET_WORDS(n_alloc), sizeof(BITSET_WORD));
   BITSET_WORD *used = calloc(BITSET_WORDS(n_alloc), sizeof(BITSET_WORD));
   if (!facts || !defined || !used) {
      free(defined);
      free(used);
      u_worklist_fini(&worklist);
      free(tmp_dist);
      free(tmp_nodes);
      free(out_idx);
      free(tmp_seen);
      return false;
   }
   struct util_dynarray gen_node = UTIL_DYNARRAY_INIT;
   struct util_dynarray gen_dist = UTIL_DYNARRAY_INIT;
   struct util_dynarray kill = UTIL_DYNARRAY_INIT;

   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *blk = cfg_blocks[bi];
      struct block_facts *f = &facts[bi];
      util_dynarray_clear(&gen_node);
      util_dynarray_clear(&gen_dist);
      util_dynarray_clear(&kill);
      uint32_t cycle = 0;

      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk); I;
           I = agx_apple9_instr_next(I)) {
         if (I->op == AGX_APPLE9_VIR_PHI ||
             I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
            cycle += 1u;
            continue;
         }

         if (I->op == AGX_APPLE9_VIR_ABI_RETURN) {
            for (unsigned k = 0; k < program->live_out_count; ++k) {
               uint32_t v = program->live_out[k];
               if (v >= n || BITSET_TEST(is_pub, v) ||
                   BITSET_TEST(defined, v) || BITSET_TEST(used, v))
                  continue;
               BITSET_SET(used, v);
               if (unlikely(!a9_spill_push_u32(&gen_node, v) ||
                            !a9_spill_push_u32(&gen_dist, cycle))) {
                  ok = false;
                  break;
               }
            }
            if (!ok)
               break;
            cycle += 1u;
            continue;
         }

         unsigned nr_srcs = agx_apple9_vir_nr_srcs(I);
         for (unsigned s = 0; s < nr_srcs; ++s) {
            uint32_t v = agx_apple9_vir_src(I, s);
            if (v >= n || BITSET_TEST(is_pub, v) ||
                BITSET_TEST(defined, v) || BITSET_TEST(used, v))
               continue;
            BITSET_SET(used, v);
            if (unlikely(!a9_spill_push_u32(&gen_node, v) ||
                         !a9_spill_push_u32(&gen_dist, cycle))) {
               ok = false;
               break;
            }
         }
         if (!ok)
            break;

         uint32_t dests[8];
         unsigned nd = vir_instr_dests(I, is_pub, direct_lanes, n, dests);
         for (unsigned d = 0; d < nd; ++d) {
            uint32_t v = dests[d];
            if (!BITSET_TEST(defined, v)) {
               BITSET_SET(defined, v);
               if (unlikely(!a9_spill_push_u32(&kill, v))) {
                  ok = false;
                  break;
               }
            }
         }
         if (!ok)
            break;

         cycle += 1u;
      }
      if (!ok)
         break;

      f->gen_count = util_dynarray_num_elements(&gen_node, unsigned);
      f->kill_count = util_dynarray_num_elements(&kill, unsigned);
      f->gen_node = ralloc_array(memctx, unsigned, MAX2(f->gen_count, 1u));
      f->gen_dist = ralloc_array(memctx, uint32_t, MAX2(f->gen_count, 1u));
      f->kill = ralloc_array(memctx, unsigned, MAX2(f->kill_count, 1u));
      if (!f->gen_node || !f->gen_dist || !f->kill) {
         ok = false;
         break;
      }
      if (f->gen_count) {
         memcpy(f->gen_node, gen_node.data, f->gen_count * sizeof(unsigned));
         memcpy(f->gen_dist, gen_dist.data, f->gen_count * sizeof(uint32_t));
      }
      if (f->kill_count)
         memcpy(f->kill, kill.data, f->kill_count * sizeof(unsigned));

      for (unsigned i = 0; i < f->gen_count; ++i)
         BITSET_CLEAR(used, f->gen_node[i]);
      for (unsigned i = 0; i < f->kill_count; ++i)
         BITSET_CLEAR(defined, f->kill[i]);
   }

   free(defined);
   free(used);
   util_dynarray_fini(&gen_node);
   util_dynarray_fini(&gen_dist);
   util_dynarray_fini(&kill);

   while (ok && !u_worklist_is_empty(&worklist)) {
      struct agx_apple9_block *blk =
         u_worklist_pop_head(&worklist, struct agx_apple9_block, cfg_index);
      struct spill_block *sb = &blocks[blk->cfg_index];
      const struct block_facts *f = &facts[blk->cfg_index];

      /* Compute sb->next_use_in = ((next_use_out + cycles) overridden by gen) \ kill. */
      uint32_t tmp_count = 0;
      for (uint32_t i = 0; i < sb->next_use_out.count; ++i) {
         uint32_t node = sb->next_use_out.entries[i].node;
         dist_t d = dist_sum(sb->next_use_out.entries[i].dist, sb->cycles);
         if (d != DIST_INFINITY) {
            if (!BITSET_TEST(tmp_seen, node)) {
               BITSET_SET(tmp_seen, node);
               tmp_nodes[tmp_count++] = node;
            }
            tmp_dist[node] = d;
         }
      }
      for (unsigned i = 0; i < f->gen_count; ++i) {
         uint32_t node = f->gen_node[i];
         dist_t d = f->gen_dist[i];
         if (d != DIST_INFINITY) {
            if (!BITSET_TEST(tmp_seen, node)) {
               BITSET_SET(tmp_seen, node);
               tmp_nodes[tmp_count++] = node;
            }
            tmp_dist[node] = d;
         }
      }
      for (unsigned i = 0; i < f->kill_count; ++i)
         tmp_dist[f->kill[i]] = DIST_INFINITY;

      sb->next_use_in.count = 0;
      for (uint32_t i = 0; i < tmp_count; ++i) {
         uint32_t node = tmp_nodes[i];
         dist_t d = tmp_dist[node];
         tmp_dist[node] = DIST_INFINITY;
         BITSET_CLEAR(tmp_seen, node);
         if (d != DIST_INFINITY && ok)
            ok = next_uses_push(&sb->next_use_in, memctx, node, d);
      }
      if (!ok)
         break;

      for (unsigned p = 0; p < blk->num_cfg_preds; ++p) {
         struct agx_apple9_block *pred = blk->cfg_preds[p];
         if (!pred || !pred->cfg_active)
            continue;
         struct spill_block *sp = &blocks[pred->cfg_index];

         unsigned exits = loops_exited(loops, num_loops, pred, blk);
         dist_t exit_add =
            exits ? ((exits >= DIST_INFINITY / LOOP_EXIT_DIST)
                        ? DIST_INFINITY
                        : exits * LOOP_EXIT_DIST)
                  : 0u;

         tmp_count = 0;
         for (uint32_t i = 0; i < sb->next_use_in.count; ++i) {
            uint32_t node = sb->next_use_in.entries[i].node;
            dist_t d = exit_add
                          ? dist_sum(sb->next_use_in.entries[i].dist, exit_add)
                          : sb->next_use_in.entries[i].dist;
            if (d != DIST_INFINITY) {
               BITSET_SET(tmp_seen, node);
               tmp_nodes[tmp_count++] = node;
               tmp_dist[node] = d;
            }
         }

         agx_apple9_foreach_phi(blk, phi) {
            if (phi->dest < n)
               tmp_dist[phi->dest] = DIST_INFINITY;
         }

         agx_apple9_foreach_phi(blk, phi) {
            if (p >= agx_apple9_vir_nr_srcs(phi))
               continue;
            uint32_t sv = agx_apple9_vir_src(phi, p);
            if (sv < n && !BITSET_TEST(is_pub, sv)) {
               if (!BITSET_TEST(tmp_seen, sv)) {
                  BITSET_SET(tmp_seen, sv);
                  tmp_nodes[tmp_count++] = sv;
               }
               tmp_dist[sv] = 0;
            }
         }

         for (uint32_t i = 0; i < sp->next_use_out.count; ++i)
            out_idx[sp->next_use_out.entries[i].node] = i;

         bool progress = false;
         for (uint32_t i = 0; i < tmp_count; ++i) {
            uint32_t node = tmp_nodes[i];
            dist_t d = tmp_dist[node];
            tmp_dist[node] = DIST_INFINITY;
            BITSET_CLEAR(tmp_seen, node);
            if (d == DIST_INFINITY || !ok)
               continue;
            uint32_t idx = out_idx[node];
            if (idx == UINT32_MAX) {
               out_idx[node] = sp->next_use_out.count;
               if (!next_uses_push(&sp->next_use_out, memctx, node, d)) {
                  ok = false;
                  continue;
               }
               progress = true;
            } else if (d < sp->next_use_out.entries[idx].dist) {
               sp->next_use_out.entries[idx].dist = d;
               progress = true;
            }
         }

         for (uint32_t i = 0; i < sp->next_use_out.count; ++i)
            out_idx[sp->next_use_out.entries[i].node] = UINT32_MAX;

         if (!ok)
            break;
         if (progress)
            u_worklist_push_tail(&worklist, pred, cfg_index);
      }
   }

   u_worklist_fini(&worklist);
   free(tmp_dist);
   free(tmp_nodes);
   free(out_idx);
   free(tmp_seen);
   return ok;
}

static void
validate_next_use_info(UNUSED struct agx_apple9_block **cfg_blocks,
                       UNUSED unsigned num_blocks, UNUSED unsigned n,
                       UNUSED struct spill_block *blocks,
                       UNUSED BITSET_WORD *seen)
{
#ifndef NDEBUG
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *blk = cfg_blocks[bi];
      struct spill_block *sb = &blocks[bi];
      unsigned i;
      foreach_next_use(&sb->next_use_in, node, dist) {
         assert(node < n && dist < DIST_INFINITY);
         assert(BITSET_TEST(blk->live_in, node));
         assert(!BITSET_TEST(seen, node));
         BITSET_SET(seen, node);
      }
      BITSET_FOREACH_SET(i, blk->live_in, n)
         assert(BITSET_TEST(seen, i));
      foreach_next_use(&sb->next_use_in, node, _)
         BITSET_CLEAR(seen, node);

      foreach_next_use(&sb->next_use_out, node, dist) {
         assert(node < n && dist < DIST_INFINITY);
         assert(BITSET_TEST(blk->live_out, node));
         assert(!BITSET_TEST(seen, node));
         BITSET_SET(seen, node);
      }
      BITSET_FOREACH_SET(i, blk->live_out, n)
         assert(BITSET_TEST(seen, i));
      foreach_next_use(&sb->next_use_out, node, _)
         BITSET_CLEAR(seen, node);
   }
#endif
}

/* -------------------------------------------------------------------------
 * Loop-invariant spill hoisting over logical loop_header CFG
 * ------------------------------------------------------------------------- */

static void
hoist_loop_invariant_spills(struct agx_apple9_vir_program *program,
                            struct apple9_ra_spill_state *state,
                            struct agx_apple9_block **cfg_blocks,
                            unsigned num_blocks, unsigned n,
                            const struct spill_block *blocks,
                            const unsigned *loop_end)
{
   struct util_dynarray to_remove = UTIL_DYNARRAY_INIT;

   /* Process inner loops before outer loops so hoisted spills can cascade
    * out of nested loops when invariant across both. */
   for (int hi = (int)num_blocks - 1; hi >= 0; --hi) {
      unsigned h = (unsigned)hi;
      unsigned end = loop_end[h];
      if (end == UINT_MAX)
         continue;

      struct agx_apple9_block *header = cfg_blocks[h];
      struct agx_apple9_block *preheader = NULL;
      unsigned entries = 0;
      for (unsigned p = 0; p < header->num_cfg_preds; ++p) {
         struct agx_apple9_block *pred = header->cfg_preds[p];
         if (pred && pred->cfg_active &&
             !loop_contains(loop_end, h, pred->cfg_index)) {
            preheader = pred;
            ++entries;
         }
      }
      if (entries != 1 || !preheader || preheader->cfg_succs[1] != NULL ||
          preheader->cfg_succs[0] != header)
         continue;

      BITSET_WORD *available = calloc(BITSET_WORDS(MAX2(n, 1u)), sizeof(BITSET_WORD));
      BITSET_WORD *stored = calloc(BITSET_WORDS(MAX2(n, 1u)), sizeof(BITSET_WORD));
      BITSET_WORD *header_phis = calloc(BITSET_WORDS(MAX2(n, 1u)), sizeof(BITSET_WORD));
      if (!available || !stored || !header_phis) {
         free(available);
         free(stored);
         free(header_phis);
         break;
      }

      const struct spill_block *sb = &blocks[preheader->cfg_index];
      for (unsigned i = 0; i < sb->nW_exit; ++i)
         BITSET_SET(available, sb->W_exit[i]);
      for (unsigned i = 0; i < sb->nS_exit; ++i)
         BITSET_SET(stored, sb->S_exit[i]);
      agx_apple9_foreach_phi(header, phi) {
         unsigned orig = chase_mem_index(phi->dest, n);
         if (orig < n)
            BITSET_SET(header_phis, orig);
      }

      util_dynarray_clear(&to_remove);
      for (unsigned bi = h; bi <= end; ++bi) {
         struct agx_apple9_block *block = cfg_blocks[bi];
         for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(block);
              I; I = agx_apple9_instr_next(I)) {
            if (I->op != AGX_APPLE9_VIR_MOV ||
                !apple9_ra_value_is_mem(state, I->dest) ||
                apple9_ra_value_is_mem(state, I->src[0]))
               continue;

            unsigned v = I->src[0];
            if (v >= n || I->dest != n + v ||
                BITSET_TEST(header_phis, v) ||
                !BITSET_TEST(header->live_in, v) ||
                (!BITSET_TEST(available, v) && !BITSET_TEST(stored, v)))
               continue;

            if (!BITSET_TEST(stored, v)) {
               struct agx_apple9_vir_instr *anchor =
                  vir_block_logical_end_anchor(preheader);
               if (!vir_emit_mov_at(program, preheader, anchor, I->dest, I->src[0],
                                    I->dest_components))
                  continue;
               BITSET_SET(stored, v);
            }
            struct agx_apple9_vir_instr **slot =
               util_dynarray_grow(&to_remove, struct agx_apple9_vir_instr *, 1);
            if (unlikely(!slot))
               break;
            *slot = I;
         }
      }

      unsigned remove_count =
         util_dynarray_num_elements(&to_remove, struct agx_apple9_vir_instr *);
      if (remove_count) {
         agx_apple9_vir_remove_many(program, to_remove.data, remove_count);
      }

      free(available);
      free(stored);
      free(header_phis);
   }

   util_dynarray_fini(&to_remove);
}

/* -------------------------------------------------------------------------
 * Post-spill dead pure-ALU / MOV / PHI cleanup (removes dead remat origins)
 * ------------------------------------------------------------------------- */

static bool
vir_post_spill_dce(struct agx_apple9_vir_program *program,
                   struct apple9_ra_spill_state *state)
{
   if (!apple9_ra_dce_ex(program, true)) {
      if (state)
         state->oom = true;
      return false;
   }

   /* Refresh has_spills in case all RA_MEM defs were dead/removed. */
   if (state && state->is_mem) {
      bool any_mem = false;
      for (struct agx_apple9_block *b = program->blocks; b && !any_mem; b = b->next) {
         if (!b->cfg_active)
            continue;
         for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(b);
              I && !any_mem; I = agx_apple9_instr_next(I)) {
            if (I->dest < program->value_count &&
                apple9_ra_value_is_mem(state, I->dest))
               any_mem = true;
         }
      }
      state->has_spills = any_mem;
   }

   return true;
}

/* -------------------------------------------------------------------------
 * Entry point: apple9_ra_spill()
 * ------------------------------------------------------------------------- */

bool
apple9_ra_spill(struct agx_apple9_vir_program *program,
                struct apple9_ra_spill_state *state,
                const struct apple9_ra_spill_options *opts_in)
{
   if (!program || !state)
      return false;
   state->oom = false;

   struct apple9_ra_spill_options opts =
      opts_in ? *opts_in : apple9_ra_spill_default_options();
   if (opts.max_gprs == 0)
      opts.max_gprs = AGX_APPLE9_GPR_COUNT;
   if (opts.max_gprs > AGX_APPLE9_GPR_COUNT)
      opts.max_gprs = AGX_APPLE9_GPR_COUNT;

   if (!program->blocks || program->value_count == 0)
      return true;

   /* Ensure logical CFG exists and phis are canonicalized. */
   if (program->num_cfg_blocks == 0 && !agx_apple9_vir_build_logical_cfg(program)) {
      state->oom = true;
      return false;
   }

   agx_apple9_vir_ensure_indexed(program);
   bool has_phi_src = false;
   for (unsigned i = 0; i < program->instruction_count; ++i) {
      if (program->instructions[i]->op == AGX_APPLE9_VIR_PHI_SRC) {
         has_phi_src = true;
         break;
      }
   }
   if (has_phi_src && !agx_apple9_vir_canonicalize_phis_ex(program, &state->oom))
      return false;

   unsigned num_blocks = program->num_cfg_blocks;
   if (num_blocks == 0)
      return true;

   unsigned reserved = MAX2(opts.reserved_gprs,
                            opts.remat_only ? 0u : opts.spill_reserved_gprs);
   if (reserved >= opts.max_gprs)
      return false;
   unsigned k = opts.max_gprs - reserved;

   unsigned n = program->value_count;
   state->oom = false;
   if (!apple9_ra_spill_state_ensure(state, n)) {
      state->oom = true;
      return false;
   }

   void *memctx = ralloc_context(NULL);
   if (!memctx) {
      state->oom = true;
      return false;
   }
   struct agx_apple9_block **cfg_blocks =
      rzalloc_array(memctx, struct agx_apple9_block *, num_blocks);
   if (!cfg_blocks) {
      ralloc_free(memctx);
      state->oom = true;
      return false;
   }
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (b->cfg_active && b->cfg_index < num_blocks)
         cfg_blocks[b->cfg_index] = b;
   }

   BITSET_WORD *is_pub = build_pub_bitset(program, memctx, n);
   if (!is_pub) {
      ralloc_free(memctx);
      state->oom = true;
      return false;
   }
   BITSET_WORD *direct_lanes = build_direct_lanes_bitset(program, is_pub, memctx, n);
   uint8_t *widths = rzalloc_array(memctx, uint8_t, MAX2(n, 1u));
   dist_t *next_uses = rzalloc_array(memctx, dist_t, MAX2(n, 1u));
   struct agx_apple9_vir_instr **remat =
      rzalloc_array(memctx, struct agx_apple9_vir_instr *, MAX2(n, 1u));

   if (!direct_lanes || !widths || !next_uses || !remat) {
      ralloc_free(memctx);
      state->oom = true;
      return false;
   }

   for (unsigned v = 0; v < n; ++v)
      widths[v] = apple9_ra_value_width(state, v);

   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(cfg_blocks[bi]);
           I; I = agx_apple9_instr_next(I)) {
         if (can_remat_leaf(I, is_pub, n))
            remat[I->dest] = I;

         if (I->dest < n && I->dest_components > 1 &&
             !BITSET_TEST(is_pub, I->dest) &&
             I->op != AGX_APPLE9_VIR_SPLIT &&
             !BITSET_TEST(direct_lanes, I->dest)) {
            widths[I->dest] = I->dest_components;
         }
      }
   }

   for (unsigned v = 0; v < n; ++v)
      state->value_width[v] = widths[v];

   /* Compute minimum simultaneous GPRs required by any single instruction so
    * rematerialization scratch temporaries never shrink k below legality. */
   unsigned minimum = 0;
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(cfg_blocks[bi]);
           I; I = agx_apple9_instr_next(I)) {
         if (I->op == AGX_APPLE9_VIR_PHI ||
             I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
            continue;

         unsigned needed = 0;
         uint32_t dests[8];
         unsigned nd = vir_instr_dests(I, is_pub, direct_lanes, n, dests);
         for (unsigned d = 0; d < nd; ++d)
            needed += widths[dests[d]];

         if (I->op == AGX_APPLE9_VIR_ABI_RETURN) {
            for (unsigned j = 0; j < program->live_out_count; ++j) {
               uint32_t sv = program->live_out[j];
               if (sv >= n || BITSET_TEST(is_pub, sv))
                  continue;
               bool dup = false;
               for (unsigned prev = 0; prev < j; ++prev)
                  dup |= (program->live_out[prev] == sv);
               if (!dup)
                  needed += widths[sv];
            }
         } else {
            unsigned nr_srcs = agx_apple9_vir_nr_srcs(I);
            for (unsigned s = 0; s < nr_srcs; ++s) {
               uint32_t sv = agx_apple9_vir_src(I, s);
               if (sv >= n || BITSET_TEST(is_pub, sv))
                  continue;
               bool dup = false;
               for (unsigned prev = 0; prev < s; ++prev)
                  dup |= (agx_apple9_vir_src(I, prev) == sv);
               if (!dup)
                  needed += widths[sv];
            }
         }
         minimum = MAX2(minimum, needed);
      }
   }

   if (k < minimum) {
      ralloc_free(memctx);
      return false;
   }

   unsigned extra_remat = find_apple9_remat(program, state, &opts, cfg_blocks,
                                            num_blocks, is_pub, widths, remat,
                                            memctx, n, k - minimum);
   k -= extra_remat;

   /* Step 1: Fresh liveness + global next-use distances. */
   bool has_abi_ret = vir_has_abi_return(program);
   if (!vir_compute_liveness(program, cfg_blocks, is_pub, direct_lanes, state,
                             false, true)) {
      ralloc_free(memctx);
      state->oom = true;
      return false;
   }

   struct spill_block *blocks =
      rzalloc_array(memctx, struct spill_block, num_blocks);
   unsigned *loop_end = compute_loop_ends(cfg_blocks, num_blocks, memctx);
   if (!blocks || !loop_end) {
      ralloc_free(memctx);
      state->oom = true;
      return false;
   }
   if (!global_next_use_distances(program, cfg_blocks, num_blocks, is_pub,
                                  direct_lanes, has_abi_ret, memctx, blocks,
                                  loop_end)) {
      ralloc_free(memctx);
      state->oom = true;
      return false;
   }

   /* Reserve a shadow RA_MEM SSA value (n + v) for every original value v. */
   uint32_t spill_base = 0;
   if (!apple9_ra_vir_grow_values(program, state, n, &spill_base)) {
      ralloc_free(memctx);
      state->oom = true;
      return false;
   }
   assert(spill_base == n);

   BITSET_WORD *W = rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(MAX2(n, 1u)));
   BITSET_WORD *S = rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(MAX2(n, 1u)));
   BITSET_WORD *remat_spilled =
      rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(MAX2(n, 1u)));
   unsigned *freq = rzalloc_array(memctx, unsigned, MAX2(n, 1u));
   uint32_t *members = ralloc_array(memctx, uint32_t, MAX2(n, 1u));
   dist_t *local_nu = ralloc_array(memctx, dist_t, MAX2(n, 1u));
   uint32_t *local_touched = ralloc_array(memctx, uint32_t, MAX2(n, 1u));
   if (!W || !S || !remat_spilled || !freq || !members || !local_nu ||
       !local_touched) {
      ralloc_free(memctx);
      state->oom = true;
      return false;
   }
   memset(local_nu, 0xff, MAX2(n, 1u) * sizeof(*local_nu));
   validate_next_use_info(cfg_blocks, num_blocks, n, blocks, W);

   bool failed = false;

   /* Step 2: Per-block Braun-Hack MIN pass. */
   for (unsigned bi = 0; bi < num_blocks && !failed; ++bi) {
      struct agx_apple9_block *block = cfg_blocks[bi];
      struct spill_ctx sctx = {
         .memctx = memctx,
         .program = program,
         .state = state,
         .opts = &opts,
         .cfg_blocks = cfg_blocks,
         .num_blocks = num_blocks,
         .block = block,
         .is_pub = is_pub,
         .direct_lanes = direct_lanes,
         .has_abi_ret = has_abi_ret,
         .W = W,
         .S = S,
         .next_uses = next_uses,
         .widths = widths,
         .remat = remat,
         .remat_spilled = remat_spilled,
         .k = k,
         .n = n,
         .spill_base = spill_base,
         .blocks = blocks,
         .loop_end = loop_end,
         .freq = freq,
         .members = members,
         .local_nu = local_nu,
         .local_touched = local_touched,
      };

      compute_w_entry(&sctx);
      if (!sctx.failed)
         compute_s_entry(&sctx);
      if (!sctx.failed)
         min_algorithm(&sctx);
      failed |= sctx.failed;

      struct spill_block *sb = &blocks[bi];
      for (unsigned i = 0; i < sb->nW_exit; ++i)
         BITSET_CLEAR(W, sb->W_exit[i]);
      for (unsigned i = 0; i < sb->nS_exit; ++i)
         BITSET_CLEAR(S, sb->S_exit[i]);
   }

   /* Step 3: Block-boundary coupling code. */
   for (unsigned bi = 0; bi < num_blocks && !failed; ++bi) {
      struct agx_apple9_block *block = cfg_blocks[bi];
      struct spill_ctx sctx = {
         .memctx = memctx,
         .program = program,
         .state = state,
         .opts = &opts,
         .cfg_blocks = cfg_blocks,
         .num_blocks = num_blocks,
         .block = block,
         .is_pub = is_pub,
         .direct_lanes = direct_lanes,
         .has_abi_ret = has_abi_ret,
         .W = W,
         .S = S,
         .widths = widths,
         .remat = remat,
         .remat_spilled = remat_spilled,
         .k = k,
         .n = n,
         .spill_base = spill_base,
         .blocks = blocks,
         .loop_end = loop_end,
      };

      for (unsigned p = 0; p < block->num_cfg_preds && !sctx.failed; ++p) {
         struct agx_apple9_block *pred = block->cfg_preds[p];
         if (pred && pred->cfg_active)
            insert_coupling_code(&sctx, pred, block);
      }
      failed |= sctx.failed;
   }

   /* Step 4: Loop-invariant spill hoisting. */
   if (!failed && opts.hoist_loop_invariant && state->has_spills) {
      hoist_loop_invariant_spills(program, state, cfg_blocks, num_blocks, n,
                                  blocks, loop_end);
   }

   ralloc_free(memctx);
   if (failed)
      return false;

   /* Step 5: Reconstruct valid SSA via Braun SSA repair. */
   if (!apple9_ra_repair_ssa(program, state, opts.track_spill_homes)) {
      state->oom = true;
      return false;
   }

   /* Step 6: Prune dead pure ALU / constants left behind by remat. */
   if (!vir_post_spill_dce(program, state))
      return false;
   agx_apple9_vir_ensure_indexed(program);

   return true;
}
