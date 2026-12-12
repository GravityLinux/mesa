/*
 * Copyright 2026 The Asahi Linux Contributors
 * Copyright 2023-2024 Alyssa Rosenzweig
 * Copyright 2023-2024 Valve Corporation
 * Copyright 2022 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 *
 * Native Apple9 VIR implementation of "Register Spilling and Live-Range
 * Splitting for SSA-Form Programs" by Braun and Hack, operating directly on
 * agx_apple9_vir_program in 16-bit half-register units on Apple9 (0..191
 * half-regs / 0..95 GPRs) and 32-bit GPR units on Apple10 (0..125 GPRs) +
 * RA_MEM spill class (0..8191 32-bit words = 32 KiB max).
 */

#include "apple9_ra_spill.h"
#include "apple9_ra_internal.h"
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

/* Braun and Hack weight next-use distances that leave a loop so values only
 * used after a loop appear distant inside it. */
#define LOOP_EXIT_DIST 100000u

static inline dist_t
dist_sum(dist_t a, dist_t b)
{
   return (a + b < a) ? DIST_INFINITY : (a + b);
}

static inline bool
is_tracked_gpr(uint32_t v, unsigned n, const BITSET_WORD *is_pub)
{
   return v < n && !(is_pub && BITSET_TEST(is_pub, v));
}

static inline bool
push_u32(struct util_dynarray *buf, uint32_t v)
{
   uint32_t *slot = util_dynarray_grow(buf, uint32_t, 1);
   if (unlikely(!slot))
      return false;
   *slot = v;
   return true;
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

static bool
grow_buf(void **ptr, size_t old_bytes, size_t new_bytes, int fill)
{
   void *p = realloc(*ptr, new_bytes);
   if (!p)
      return false;
   if (new_bytes > old_bytes)
      memset((uint8_t *)p + old_bytes, fill, new_bytes - old_bytes);
   *ptr = p;
   return true;
}

bool
apple9_ra_spill_state_ensure(struct apple9_ra_spill_state *state,
                             unsigned value_count)
{
   if (!state || value_count <= state->is_mem_capacity)
      return true;

   unsigned old_cap = state->is_mem_capacity;
   unsigned new_cap = MAX2(old_cap ? old_cap * 2 : 64u, value_count);
   size_t old_w = state->is_mem ? BITSET_WORDS(old_cap) * sizeof(BITSET_WORD) : 0;
   size_t new_w = BITSET_WORDS(new_cap) * sizeof(BITSET_WORD);

   if (!grow_buf((void **)&state->is_mem, old_w, new_w, 0) ||
       !grow_buf((void **)&state->is_imm, old_w, new_w, 0) ||
       !grow_buf((void **)&state->imm_val, old_cap * sizeof(uint32_t),
                 new_cap * sizeof(uint32_t), 0) ||
       !grow_buf((void **)&state->value_width, old_cap, new_cap, 1))
      return false;

   state->is_mem_capacity = new_cap;
   return true;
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
   program->value_count = old_count + extra_count;
   if (state && !apple9_ra_spill_state_ensure(state, program->value_count))
      return false;
   if (base_out)
      *base_out = old_count;
   return true;
}

/* Detect multi-component instructions (other than VIR_SPLIT) whose individual
 * sub-components dest + c (c > 0) are referenced directly without VIR_SPLIT. */
BITSET_WORD *
apple9_ra_build_direct_lanes(const struct agx_apple9_vir_program *program,
                             const BITSET_WORD *is_pub, void *memctx, unsigned n)
{
   unsigned n_alloc = MAX2(n, 1u);
   BITSET_WORD *direct = BITSET_RZALLOC(memctx, n_alloc);
   uint32_t *base = malloc(n_alloc * sizeof(uint32_t));
   if (!direct || !base) {
      free(base);
      return NULL;
   }
   memset(base, 0xff, n_alloc * sizeof(uint32_t));

   agx_apple9_foreach_block(program, b) {
      if (!b->cfg_active)
         continue;
      agx_apple9_foreach_instr_in_block(b, I) {
         if (I->op == AGX_APPLE9_VIR_SPLIT || !a9_dst_is_ssa(I->dst) ||
             I->dst.comps <= 1 || !is_tracked_gpr(I->dst.value, n, is_pub))
            continue;
         for (unsigned c = 0; c < I->dst.comps && I->dst.value + c < n; ++c)
            base[I->dst.value + c] = I->dst.value;
      }
   }
   agx_apple9_foreach_block(program, b) {
      if (!b->cfg_active)
         continue;
      agx_apple9_foreach_instr_in_block(b, I) {
         for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
            uint32_t v = agx_apple9_vir_src(I, s);
            if (v < n && base[v] != AGX_APPLE9_VREG_INVALID && v != base[v])
               BITSET_SET(direct, base[v]);
         }
      }
   }
   free(base);
   return direct;
}

static unsigned
vir_instr_dests(const struct agx_apple9_vir_instr *I, const BITSET_WORD *is_pub,
                const BITSET_WORD *direct_lanes, unsigned n, uint32_t dests[8])
{
   if (!a9_dst_is_ssa(I->dst) || !is_tracked_gpr(I->dst.value, n, is_pub))
      return 0;

   if (I->op == AGX_APPLE9_VIR_SPLIT ||
       (I->dst.comps > 1 && BITSET_TEST(direct_lanes, I->dst.value))) {
      unsigned count = 0;
      for (unsigned c = 0; c < I->dst.comps && count < 8; ++c) {
         if (I->op == AGX_APPLE9_VIR_SPLIT && c < 8 &&
             (I->dst.dead_mask & (1u << c)))
            continue;
         if (is_tracked_gpr(I->dst.value + c, n, is_pub))
            dests[count++] = I->dst.value + c;
      }
      return count;
   }
   dests[0] = I->dst.value;
   return 1;
}

static struct agx_apple9_vir_instr *
vir_block_logical_end_anchor(struct agx_apple9_block *block)
{
   struct agx_apple9_vir_instr *anchor = NULL;
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(block);
        I && agx_apple9_vir_after_logical_end(I); I = agx_apple9_instr_prev(I))
      anchor = I;
   return anchor;
}

static struct agx_apple9_vir_instr *
vir_block_after_phis_anchor(struct agx_apple9_block *block)
{
   agx_apple9_foreach_instr_in_block(block, I) {
      if (I->op != AGX_APPLE9_VIR_PHI && !agx_apple9_is_block_entry_prefix(I))
         return I;
   }
   return NULL;
}

static inline void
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
                                             &src, 1, 0);
   program->current_block = saved;
   if (!ok)
      return NULL;

   struct agx_apple9_vir_instr *mov = agx_apple9_block_last_instr(block);
   mov->dst = a9_dst_ssa(dst, width);
   vir_insert_at(program, block, before, mov);
   return mov;
}

/* -------------------------------------------------------------------------
 * Next-use map & loop nesting analysis on logical CFG
 * ------------------------------------------------------------------------- */

struct next_use_entry {
   uint32_t node;
   dist_t dist;
};

static inline bool
nu_push(struct util_dynarray *nu, uint32_t node, dist_t dist)
{
   struct next_use_entry *slot =
      util_dynarray_grow(nu, struct next_use_entry, 1);
   if (unlikely(!slot))
      return false;
   *slot = (struct next_use_entry){ .node = node, .dist = dist };
   return true;
}

static inline unsigned
nu_count(const struct util_dynarray *nu)
{
   return util_dynarray_num_elements(nu, struct next_use_entry);
}

#define foreach_next_use(nu, node_, dist_)                                     \
   util_dynarray_foreach(nu, struct next_use_entry, _nu_e)                     \
      for (uint32_t _t = 1, node_ = _nu_e->node, UNUSED dist_ = _nu_e->dist;   \
           _t; _t = 0)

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
         if (pred && pred->cfg_active && pred->cfg_index >= bi &&
             (loop_end[bi] == UINT_MAX || pred->cfg_index > loop_end[bi]))
            loop_end[bi] = pred->cfg_index;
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
   unsigned start, end;
};

static inline unsigned
loops_exited(const struct spill_loop_interval *loops, unsigned num_loops,
             const struct agx_apple9_block *pred,
             const struct agx_apple9_block *succ)
{
   unsigned exits = 0, pi = pred->cfg_index, si = succ->cfg_index;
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
   uint32_t W_exit[AGX_MAX_HALF_REGISTER_COUNT];
   unsigned nW_exit;
   uint32_t W_entry[AGX_MAX_HALF_REGISTER_COUNT];
   unsigned nW_entry;
   uint32_t *S_exit;
   unsigned nS_exit;
   uint32_t *S_entry;
   unsigned nS_entry;
   uint32_t cycles;
   struct util_dynarray next_use_in;
   struct util_dynarray next_use_out;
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
   BITSET_WORD *W;
   unsigned nW;
   dist_t *next_uses;
   uint32_t ip;
   BITSET_WORD *S;
   uint8_t *widths;
   uint8_t *hwidths;
   struct agx_apple9_vir_instr **remat;

   unsigned k, n, spill_base;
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
   return ctx->hwidths[node];
}

/* -------------------------------------------------------------------------
 * Direct on-VIR cheap 0-GPR-source leaf rematerialization & spill/reload
 * ------------------------------------------------------------------------- */

/* System-register selectors whose value is invariant for a given invocation
 * across control flow (explicitly excluding mutable selectors such as 0xc2
 * fragment coverage mask). */
static inline bool
a9_sr_selector_is_invariant(uint8_t sel)
{
   switch (sel) {
   case 0x82: /* subgroup_invocation */
   case 0x85: /* subgroup_id */
   case 0x98: /* workgroup_size.x */
   case 0x99: /* workgroup_size.y */
   case 0x9a: /* workgroup_size.z */
   case 0x9c: /* workgroup_id.x / tile_id.x */
   case 0x9d: /* workgroup_id.y / tile_id.y */
   case 0x9e: /* workgroup_id.z / tile_id.z */
   case 0xa0: /* global_invocation_id.x / pixel_coord.x */
   case 0xa1: /* global_invocation_id.y / pixel_coord.y */
   case 0xa2: /* global_invocation_id.z */
   case 0xa4: /* local_invocation_id.x */
   case 0xa5: /* local_invocation_id.y */
   case 0xa6: /* local_invocation_id.z */
   case 0xa7: /* local_invocation_index */
   case 0xc3: /* layer_id */
   case 0xc5: /* front_face */
   case 0xd8: /* instance_id */
   case 0xdd: /* vertex_id */
   case 0xe0: /* mesh_payload_base.lo */
   case 0xe1: /* mesh_payload_base.hi */
   case 0xe2: /* mesh_primitive_base.lo */
   case 0xe3: /* mesh_primitive_base.hi */
      return true;
   default:
      return false;
   }
}

static inline bool
can_remat_leaf(const struct agx_apple9_vir_instr *I, const BITSET_WORD *is_pub,
               const BITSET_WORD *direct_lanes, const BITSET_WORD *phi_srcs,
               bool has_uniform_writes, unsigned n)
{
   if (!a9_dst_is_ssa(I->dst) || I->memory_volatile ||
       agx_apple9_vir_nr_srcs(I) != 0 ||
       !is_tracked_gpr(I->dst.value, n, is_pub))
      return false;

   if (I->op == AGX_APPLE9_VIR_IMM)
      return I->dst.comps == 1;

   /* Non-IMM leaves cannot use the RA_MEM is_imm PHI fast path, so keep
    * PHI-source definitions in the normal spill path to never exceed k
    * GPRs at a predecessor exit. */
   if (phi_srcs && BITSET_TEST(phi_srcs, I->dst.value))
      return false;

   switch (I->op) {
   case AGX_APPLE9_VIR_IOR_UNIFORM:
      return !has_uniform_writes && I->dst.comps == 1;
   case AGX_APPLE9_VIR_GET_SR:
      return I->dst.comps == 1 &&
             a9_sr_selector_is_invariant((uint8_t)(I->immediate & 0xffu));
   case AGX_APPLE9_VIR_ITER:
      return I->dst.comps == 1;
   case AGX_APPLE9_VIR_ITER_FLAT:
      return I->dst.comps == 3 &&
             !(direct_lanes && BITSET_TEST(direct_lanes, I->dst.value));
   default:
      return false;
   }
}

static inline void
mark_mem_tuple(struct apple9_ra_spill_state *state, uint32_t base, unsigned width)
{
   unsigned w = MAX2(width, 1u);
   for (unsigned c = 0; c < w && base + c < state->is_mem_capacity; ++c) {
      BITSET_SET(state->is_mem, base + c);
      state->value_width[base + c] = (c == 0) ? (uint8_t)w : 1u;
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
      struct agx_apple9_vir_instr *orig = ctx->remat[node];
      assert(agx_apple9_vir_nr_srcs(orig) == 0 &&
             orig->dst.comps == ctx->widths[node]);
      struct agx_apple9_block *saved = ctx->program->current_block;
      ctx->program->current_block = block;
      bool ok = agx_apple9_vir_emit_side_effect(ctx->program, orig->op, NULL,
                                                0, orig->immediate);
      ctx->program->current_block = saved;
      if (!ok) {
         ctx->state->oom = true;
         ctx->failed = true;
         return;
      }
      struct agx_apple9_vir_instr *copy = agx_apple9_block_last_instr(block);
      if (!agx_apple9_vir_copy_instr(copy, orig)) {
         agx_apple9_vir_remove(ctx->program, copy);
         ctx->state->oom = true;
         ctx->failed = true;
         return;
      }
      copy->dst = a9_dst_ssa(node, ctx->widths[node]);
      copy->dst.half = orig->dst.half;
      copy->dst.dead_mask = orig->dst.dead_mask;
      vir_insert_at(ctx->program, block, before, copy);
      return;
   }

   uint32_t mem_v = ctx->spill_base + node;
   unsigned width = ctx->widths[node];
   mark_mem_tuple(ctx->state, mem_v, width);
   if (!vir_emit_mov_at(ctx->program, block, before, node, mem_v, width)) {
      ctx->state->oom = true;
      ctx->failed = true;
   }
}

/* Map a non-critical CFG edge (pred -> succ) to its unique insertion point. */
static void
vir_edge_insertion_point(struct agx_apple9_block *pred,
                         struct agx_apple9_block *succ,
                         struct agx_apple9_block **block_out,
                         struct agx_apple9_vir_instr **before_out)
{
   if ((pred->cfg_succs[0] != NULL) + (pred->cfg_succs[1] != NULL) == 1) {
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
   assert(v < ctx->n && !BITSET_TEST(ctx->W, v));
   BITSET_SET(ctx->W, v);
   ctx->nW += node_size(ctx, v);
}

static inline void
remove_W(struct spill_ctx *ctx, unsigned v)
{
   assert(v < ctx->n && BITSET_TEST(ctx->W, v));
   BITSET_CLEAR(ctx->W, v);
   ctx->nW -= node_size(ctx, v);
}

static uint32_t *
bitset_members(struct spill_ctx *ctx, const BITSET_WORD *set, unsigned *count)
{
   unsigned n = 0, i;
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
   const struct candidate *left = left_, *right = right_;
   bool rl = ctx->remat[left->node] != NULL && left->dist > 0;
   bool rr = ctx->remat[right->node] != NULL && right->dist > 0;
   if (rl != rr)
      return rl ? 1 : -1;
   if (left->dist != right->dist)
      return (left->dist > right->dist) ? 1 : -1;
   return (left->node > right->node) - (left->node < right->node);
}

static void
limit_W(struct spill_ctx *ctx, struct agx_apple9_vir_instr *I, unsigned m)
{
   if (ctx->nW <= m)
      return;

   struct candidate candidates_inline[AGX_MAX_HALF_REGISTER_COUNT +
                                      MAX2(AGX_APPLE9_MAX_VIR_SRCS,
                                           AGX_APPLE9_MAX_ABI_REGS)];
   struct candidate *candidates = candidates_inline;
   unsigned cap = ARRAY_SIZE(candidates_inline);
   unsigned j = 0, v;
   BITSET_FOREACH_SET(v, ctx->W, ctx->n) {
      if (unlikely(j == cap)) {
         unsigned new_cap = cap * 2u;
         struct candidate *grown = malloc(new_cap * sizeof(*grown));
         if (!grown) {
            if (candidates != candidates_inline)
               free(candidates);
            ctx->state->oom = true;
            ctx->failed = true;
            return;
         }
         memcpy(grown, candidates, j * sizeof(*grown));
         if (candidates != candidates_inline)
            free(candidates);
         candidates = grown;
         cap = new_cap;
      }
      dist_t raw = ctx->next_uses[v];
      dist_t rel = (raw == DIST_INFINITY) ? DIST_INFINITY
                   : (raw >= ctx->ip ? raw - ctx->ip : 0);
      candidates[j++] = (struct candidate){ .node = v, .dist = rel };
   }

   util_qsort_r(candidates, j, sizeof(struct candidate), cmp_dist, ctx);

   unsigned new_weight = 0;
   for (unsigned i = 0; i < j; ++i) {
      unsigned node = candidates[i].node, comps = node_size(ctx, node);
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
   if (candidates != candidates_inline)
      free(candidates);
}

/* -------------------------------------------------------------------------
 * Local next-use precomputation & Belady MIN per block
 * ------------------------------------------------------------------------- */

static bool
calculate_local_next_use(struct spill_ctx *ctx, struct util_dynarray *out)
{
   struct spill_block *sb = spill_block(ctx, ctx->block);
   uint32_t ip = sb->cycles, ntouched = 0;
   dist_t *nu = ctx->local_nu;
   uint32_t *touched = ctx->local_touched;
   bool ok = true;
   *out = UTIL_DYNARRAY_INIT;

   foreach_next_use(&sb->next_use_out, i, dist) {
      dist_t d = dist_sum(ip, dist);
      if (d != DIST_INFINITY) {
         if (nu[i] == DIST_INFINITY)
            touched[ntouched++] = i;
         nu[i] = d;
      }
   }

   for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(ctx->block);
        I && ok; I = agx_apple9_instr_prev(I)) {
      ip -= 1u;
      if (I->op == AGX_APPLE9_VIR_PHI ||
          I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
         continue;

      for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
         uint32_t v = agx_apple9_vir_src(I, s);
         if (!is_tracked_gpr(v, ctx->n, ctx->is_pub))
            continue;
         if (unlikely(!push_u32(out, nu[v]))) {
            ok = false;
            break;
         }
         if (nu[v] == DIST_INFINITY)
            touched[ntouched++] = v;
         nu[v] = ip;
      }
      if (!ok)
         break;

      uint32_t dests[8];
      unsigned nd = vir_instr_dests(I, ctx->is_pub, ctx->direct_lanes, ctx->n, dests);
      for (int d = (int)nd - 1; d >= 0; --d) {
         if (unlikely(!push_u32(out, nu[dests[d]]))) {
            ok = false;
            break;
         }
      }
   }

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

   dist_t *next_ips = util_dynarray_begin(&local_next_ip);
   unsigned next_use_cursor = util_dynarray_num_elements(&local_next_ip, dist_t);

   struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(ctx->block);
   if (ctx->block->num_cfg_preds == 0 && ctx->nW > ctx->k) {
      limit_W(ctx, I, ctx->k);
      if (ctx->failed) {
         util_dynarray_fini(&local_next_ip);
         return;
      }
   }

   while (I) {
      struct agx_apple9_vir_instr *next_I = agx_apple9_instr_next(I);
      assert(ctx->nW <= ctx->k);

      if (I->op == AGX_APPLE9_VIR_PHI) {
         if (a9_dst_is_ssa(I->dst) &&
             is_tracked_gpr(I->dst.value, ctx->n, ctx->is_pub) &&
             !BITSET_TEST(ctx->W, I->dst.value)) {
            uint32_t mem_v = ctx->spill_base + I->dst.value;
            unsigned width = ctx->widths[I->dst.value];
            I->dst = a9_dst_ssa(mem_v, width);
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

      uint32_t R_inline[MAX2(AGX_APPLE9_MAX_VIR_SRCS, AGX_APPLE9_MAX_ABI_REGS)];
      unsigned nr_srcs = agx_apple9_vir_nr_srcs(I), nR = 0;
      uint32_t *R = R_inline;
      if (unlikely(nr_srcs > ARRAY_SIZE(R_inline))) {
         R = malloc(nr_srcs * sizeof(*R));
         if (!R) {
            ctx->failed = true;
            break;
         }
      }

      for (unsigned s = 0; s < nr_srcs; ++s) {
         uint32_t node = agx_apple9_vir_src(I, s);
         if (!is_tracked_gpr(node, ctx->n, ctx->is_pub) || BITSET_TEST(ctx->W, node))
            continue;
         assert(BITSET_TEST(ctx->S, node));
         R[nR++] = node;
         insert_W(ctx, node);
      }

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

      assert(dest_size <= ctx->k);
      limit_W(ctx, I, ctx->k - dest_size);

      for (unsigned d = 0; d < nd; ++d) {
         if (dest_next_ip[d] != DIST_INFINITY)
            insert_W(ctx, dests[d]);
      }

      for (int s = (int)nr_srcs - 1; s >= 0; --s) {
         uint32_t v = agx_apple9_vir_src(I, (unsigned)s);
         if (!is_tracked_gpr(v, ctx->n, ctx->is_pub))
            continue;
         assert(next_use_cursor >= 1);
         dist_t next_ip = next_ips[--next_use_cursor];
         assert((next_ip == DIST_INFINITY) == agx_apple9_vir_src_killed(I, (unsigned)s));
         if (next_ip == DIST_INFINITY) {
            if (BITSET_TEST(ctx->W, v))
               remove_W(ctx, v);
         } else {
            ctx->next_uses[v] = next_ip;
         }
      }

      for (unsigned r = 0; r < nR; ++r)
         insert_reload_at(ctx, ctx->block, I, R[r]);
      if (R != R_inline)
         free(R);

      ctx->ip += 1u;
      I = next_I;
   }

   assert(ctx->failed || next_use_cursor == 0);
   unsigned v;
   BITSET_FOREACH_SET(v, ctx->W, ctx->n) {
      assert(sblock->nW_exit < ARRAY_SIZE(sblock->W_exit));
      sblock->W_exit[sblock->nW_exit++] = v;
   }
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
   unsigned pressure = 0, i;
   BITSET_FOREACH_SET(i, block->live_out, ctx->n) {
      if (!ctx->remat[i]) {
         BITSET_SET(live, i);
         pressure += node_size(ctx, i);
      }
   }

   unsigned max = pressure;
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(block);
        I && I->op != AGX_APPLE9_VIR_PHI; I = agx_apple9_instr_prev(I)) {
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
      for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
         uint32_t v = agx_apple9_vir_src(I, s);
         if (!is_tracked_gpr(v, ctx->n, ctx->is_pub))
            continue;
         BITSET_SET(used, v);
         if (ctx->remat[v]) {
            remat_srcs += node_size(ctx, v);
         } else if (!BITSET_TEST(live, v)) {
            BITSET_SET(live, v);
            pressure += node_size(ctx, v);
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
      if (a9_dst_is_ssa(phi->dst) && phi->dst.value == node)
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
   unsigned nP = nu_count(&sb->next_use_in);
   if (!nP)
      return;

   void *tmp = ralloc_context(NULL);
   struct candidate *candidates = tmp ? ralloc_array(tmp, struct candidate, nP) : NULL;
   if (!candidates) {
      ralloc_free(tmp);
      ctx->state->oom = true;
      ctx->failed = true;
      return;
   }
   unsigned j = 0;
   foreach_next_use(&sb->next_use_in, i, dist)
      candidates[j++] = (struct candidate){ .node = i, .dist = dist };
   util_qsort_r(candidates, j, sizeof(*candidates), cmp_dist, ctx);

   unsigned through_budget = ctx->k;
   BITSET_WORD *used = NULL;
   unsigned end = ctx->loop_end[block->cfg_index];
   if (end != UINT_MAX) {
      BITSET_WORD *live = BITSET_RZALLOC(tmp, MAX2(ctx->n, 1u));
      used = BITSET_RZALLOC(tmp, MAX2(ctx->n, 1u));
      if (!live || !used) {
         ralloc_free(tmp);
         ctx->state->oom = true;
         ctx->failed = true;
         return;
      }
      unsigned peak = 0;
      for (unsigned bi = block->cfg_index; bi <= end; ++bi) {
         struct agx_apple9_block *b = ctx->cfg_blocks[bi];
         peak = MAX2(peak, block_max_pressure(ctx, b, live, used));
         agx_apple9_foreach_phi(b, phi) {
            unsigned nr = MIN2(agx_apple9_vir_nr_srcs(phi), b->num_cfg_preds);
            for (unsigned s = 0; s < nr; ++s) {
               struct agx_apple9_block *pred = b->cfg_preds[s];
               uint32_t sv = agx_apple9_vir_src(phi, s);
               if (pred && pred->cfg_active &&
                   loop_contains(ctx->loop_end, block->cfg_index, pred->cfg_index) &&
                   is_tracked_gpr(sv, ctx->n, ctx->is_pub))
                  BITSET_SET(used, sv);
            }
         }
      }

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
      unsigned node = candidates[i].node, comps = node_size(ctx, node);
      bool through = used && !BITSET_TEST(used, node);
      if (ctx->nW + comps <= ctx->k &&
          (!through || (through_taken + comps <= through_budget &&
                        in_preheader_w_exit(ctx, block, node)))) {
         insert_W(ctx, node);
         assert(sb->nW_entry < ARRAY_SIZE(sb->W_entry));
         sb->W_entry[sb->nW_entry++] = node;
         if (through)
            through_taken += comps;
      }
   }

   assert(ctx->nW <= ctx->k);
   ralloc_free(tmp);
}

static void
compute_w_entry(struct spill_ctx *ctx)
{
   struct agx_apple9_block *block = ctx->block;
   struct spill_block *sb = spill_block(ctx, block);

   if (block->num_cfg_preds == 0) {
      foreach_next_use(&sb->next_use_in, i, dist) {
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

   struct util_dynarray candidate_array = UTIL_DYNARRAY_INIT;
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
         *slot = (struct candidate){ .node = i, .dist = dist };
      }
   }

   for (unsigned p = 0; p < block->num_cfg_preds; ++p) {
      struct spill_block *sp = spill_block(ctx, block->cfg_preds[p]);
      for (unsigned i = 0; i < sp->nW_exit; ++i)
         freq[sp->W_exit[i]] = 0;
   }

   bool loaded_nu = false;
   if (!ctx->failed) {
      agx_apple9_foreach_phi(block, phi) {
         if (!a9_dst_is_ssa(phi->dst) ||
             !is_tracked_gpr(phi->dst.value, ctx->n, ctx->is_pub))
            continue;

         bool all_found = true, any_found = false;
         unsigned nr = MIN2(block->num_cfg_preds, agx_apple9_vir_nr_srcs(phi));
         for (unsigned p = 0; p < nr; ++p) {
            uint32_t sv = agx_apple9_vir_src(phi, p);
            if (!is_tracked_gpr(sv, ctx->n, ctx->is_pub))
               continue;
            struct spill_block *sp = spill_block(ctx, block->cfg_preds[p]);
            bool found = false;
            for (unsigned i = 0; i < sp->nW_exit && !found; ++i)
               found = (sp->W_exit[i] == sv);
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
            .node = phi->dst.value, .dist = ctx->local_nu[phi->dst.value],
         };
      }
   }
   if (loaded_nu) {
      foreach_next_use(&sb->next_use_in, k, d)
         ctx->local_nu[k] = DIST_INFINITY;
   }
   if (!ctx->failed) {
      struct candidate *candidates = candidate_array.data;
      unsigned j = util_dynarray_num_elements(&candidate_array, struct candidate);
      util_qsort_r(candidates, j, sizeof(*candidates), cmp_dist, ctx);
      for (unsigned i = 0; i < j; ++i) {
         unsigned node = candidates[i].node;
         if (ctx->nW + node_size(ctx, node) <= ctx->k) {
            insert_W(ctx, node);
            assert(sb->nW_entry < ARRAY_SIZE(sb->W_entry));
            sb->W_entry[sb->nW_entry++] = node;
         }
      }
      assert(ctx->nW <= ctx->k);
   }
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

   /* Pass 1: Spilled phis (phi->dst in RA_MEM). */
   agx_apple9_foreach_phi(succ, phi) {
      if (!a9_dst_is_ssa(phi->dst) ||
          !apple9_ra_value_is_mem(ctx->state, phi->dst.value) ||
          pred_idx >= agx_apple9_vir_nr_srcs(phi))
         continue;
      uint32_t sv = agx_apple9_vir_src(phi, pred_idx);
      if (!is_tracked_gpr(sv, ctx->n, ctx->is_pub))
         continue;

      uint32_t mem_sv = ctx->spill_base + sv;
      if (ctx->remat[sv]) {
         assert(ctx->remat[sv]->op == AGX_APPLE9_VIR_IMM && ctx->widths[sv] == 1);
         mark_mem_tuple(ctx->state, mem_sv, 1);
         BITSET_SET(ctx->state->is_imm, mem_sv);
         ctx->state->imm_val[mem_sv] = ctx->remat[sv]->immediate;
         *a9_src_ptr(phi, pred_idx) = a9_ssa(mem_sv);
         continue;
      }

      if (!BITSET_TEST(ctx->S, sv)) {
         insert_spill_at(ctx, pred, vir_block_logical_end_anchor(pred), sv);
         if (ctx->failed)
            goto cleanup;
      }
      mark_mem_tuple(ctx->state, mem_sv, ctx->widths[sv]);
      *a9_src_ptr(phi, pred_idx) = a9_ssa(mem_sv);
   }

   /* Pass 2: Values in S_entry of succ must be spilled along the edge. */
   agx_apple9_foreach_phi(succ, phi) {
      if (a9_dst_is_ssa(phi->dst)) {
         unsigned orig = chase_mem_index(phi->dst.value, ctx->spill_base);
         if (orig < ctx->n)
            BITSET_SET(ctx->S, orig);
      }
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

   /* Clear S, then mark GPR phi dests in S to skip them in Pass 3. */
   for (unsigned i = 0; i < sp->nS_exit; ++i)
      BITSET_CLEAR(ctx->S, sp->S_exit[i]);
   agx_apple9_foreach_phi(succ, phi) {
      if (!a9_dst_is_ssa(phi->dst))
         continue;
      unsigned orig = chase_mem_index(phi->dst.value, ctx->spill_base);
      if (orig < ctx->n)
         BITSET_CLEAR(ctx->S, orig);
      if (!apple9_ra_value_is_mem(ctx->state, phi->dst.value) &&
          phi->dst.value < ctx->n)
         BITSET_SET(ctx->S, phi->dst.value);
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
      if (!a9_dst_is_ssa(phi->dst) ||
          apple9_ra_value_is_mem(ctx->state, phi->dst.value) ||
          pred_idx >= agx_apple9_vir_nr_srcs(phi))
         continue;
      uint32_t sv = agx_apple9_vir_src(phi, pred_idx);
      if (is_tracked_gpr(sv, ctx->n, ctx->is_pub) && !BITSET_TEST(ctx->W, sv)) {
         struct agx_apple9_block *ins_blk;
         struct agx_apple9_vir_instr *ins_before;
         vir_edge_insertion_point(pred, succ, &ins_blk, &ins_before);
         insert_reload_at(ctx, ins_blk, ins_before, sv);
      }
   }

cleanup:
   agx_apple9_foreach_phi(succ, phi) {
      if (a9_dst_is_ssa(phi->dst)) {
         unsigned orig = chase_mem_index(phi->dst.value, ctx->spill_base);
         if (orig < ctx->n)
            BITSET_CLEAR(ctx->S, orig);
      }
   }
   for (unsigned i = 0; i < sp->nS_exit; ++i)
      BITSET_CLEAR(ctx->S, sp->S_exit[i]);
   for (unsigned i = 0; i < sp->nW_exit; ++i)
      BITSET_CLEAR(ctx->W, sp->W_exit[i]);
}

/* -------------------------------------------------------------------------
 * Global next-use distance dataflow
 * ------------------------------------------------------------------------- */

static inline void
nu_tmp_set(dist_t *tmp_dist, uint32_t *tmp_nodes, BITSET_WORD *tmp_seen,
           uint32_t *tmp_count, uint32_t node, dist_t d)
{
   if (d == DIST_INFINITY)
      return;
   if (!BITSET_TEST(tmp_seen, node)) {
      BITSET_SET(tmp_seen, node);
      tmp_nodes[(*tmp_count)++] = node;
   }
   tmp_dist[node] = d;
}

static bool
global_next_use_distances(struct agx_apple9_vir_program *program,
                          struct agx_apple9_block **cfg_blocks,
                          unsigned num_blocks, const BITSET_WORD *is_pub,
                          const BITSET_WORD *direct_lanes, void *memctx,
                          struct spill_block *blocks, const unsigned *loop_end)
{
   static_assert(DIST_INFINITY == UINT32_MAX,
                 "memset 0xff requires DIST_INFINITY == UINT32_MAX");

   void *nu_ctx = ralloc_context(memctx);
   if (!nu_ctx)
      return false;

   unsigned n = program->value_count, n_alloc = MAX2(n, 1u), num_loops = 0;
   for (unsigned bi = 0; bi < num_blocks; ++bi)
      num_loops += (loop_end[bi] != UINT_MAX);

   struct spill_loop_interval *loops =
      num_loops ? ralloc_array(nu_ctx, struct spill_loop_interval, num_loops) : NULL;
   if (num_loops && !loops)
      goto fail;
   for (unsigned bi = 0, idx = 0; bi < num_blocks; ++bi) {
      if (loop_end[bi] != UINT_MAX)
         loops[idx++] = (struct spill_loop_interval){ bi, loop_end[bi] };
   }

   dist_t *tmp_dist = ralloc_array(nu_ctx, dist_t, n_alloc);
   uint32_t *tmp_nodes = ralloc_array(nu_ctx, uint32_t, n_alloc);
   uint32_t *out_idx = ralloc_array(nu_ctx, uint32_t, n_alloc);
   BITSET_WORD *tmp_seen = BITSET_RZALLOC(nu_ctx, n_alloc);
   BITSET_WORD *defined = BITSET_RZALLOC(nu_ctx, n_alloc);
   BITSET_WORD *used = BITSET_RZALLOC(nu_ctx, n_alloc);
   struct block_facts {
      struct next_use_entry *gen;
      unsigned *kill;
      unsigned gen_count, kill_count;
   } *facts = rzalloc_array(nu_ctx, struct block_facts, MAX2(num_blocks, 1u));
   if (!tmp_dist || !tmp_nodes || !out_idx || !tmp_seen || !defined || !used ||
       !facts)
      goto fail;

   memset(tmp_dist, 0xff, n_alloc * sizeof(*tmp_dist));
   memset(out_idx, 0xff, n_alloc * sizeof(*out_idx));

   u_worklist worklist;
   u_worklist_init(&worklist, num_blocks, nu_ctx);
   if (unlikely(!worklist.present || !worklist.entries)) {
      u_worklist_fini(&worklist);
      goto fail;
   }

   struct util_dynarray gen_arr, kill_arr;
   util_dynarray_init(&gen_arr, nu_ctx);
   util_dynarray_init(&kill_arr, nu_ctx);

   bool ok = true;
   for (unsigned bi = 0; bi < num_blocks && ok; ++bi) {
      struct agx_apple9_block *blk = cfg_blocks[bi];
      struct spill_block *sb = &blocks[bi];
      struct block_facts *f = &facts[bi];
      util_dynarray_init(&sb->next_use_in, memctx);
      util_dynarray_init(&sb->next_use_out, memctx);
      util_dynarray_clear(&gen_arr);
      util_dynarray_clear(&kill_arr);

      uint32_t cycle = 0;
      agx_apple9_foreach_instr_in_block(blk, I) {
         if (I->op != AGX_APPLE9_VIR_PHI &&
             I->op != AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
            for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
               uint32_t v = agx_apple9_vir_src(I, s);
               if (!is_tracked_gpr(v, n, is_pub) ||
                   BITSET_TEST(defined, v) || BITSET_TEST(used, v))
                  continue;
               BITSET_SET(used, v);
               if (unlikely(!nu_push(&gen_arr, v, cycle))) {
                  ok = false;
                  break;
               }
            }
            if (!ok)
               break;
            uint32_t dests[8];
            unsigned nd = vir_instr_dests(I, is_pub, direct_lanes, n, dests);
            for (unsigned d = 0; d < nd; ++d) {
               if (!BITSET_TEST(defined, dests[d])) {
                  BITSET_SET(defined, dests[d]);
                  if (unlikely(!push_u32(&kill_arr, dests[d]))) {
                     ok = false;
                     break;
                  }
               }
            }
            if (!ok)
               break;
         }
         cycle += 1u;
      }
      if (!ok)
         break;

      sb->cycles = cycle;
      f->gen_count = nu_count(&gen_arr);
      f->kill_count = util_dynarray_num_elements(&kill_arr, unsigned);
      f->gen = f->gen_count ? ralloc_array(nu_ctx, struct next_use_entry, f->gen_count) : NULL;
      f->kill = f->kill_count ? ralloc_array(nu_ctx, unsigned, f->kill_count) : NULL;
      if ((f->gen_count && !f->gen) || (f->kill_count && !f->kill)) {
         ok = false;
         break;
      }
      if (f->gen_count)
         memcpy(f->gen, gen_arr.data, f->gen_count * sizeof(*f->gen));
      if (f->kill_count)
         memcpy(f->kill, kill_arr.data, f->kill_count * sizeof(*f->kill));
      for (unsigned i = 0; i < f->gen_count; ++i)
         BITSET_CLEAR(used, f->gen[i].node);
      for (unsigned i = 0; i < f->kill_count; ++i)
         BITSET_CLEAR(defined, f->kill[i]);
      u_worklist_push_head(&worklist, blk, cfg_index);
   }

   while (ok && !u_worklist_is_empty(&worklist)) {
      struct agx_apple9_block *blk =
         u_worklist_pop_head(&worklist, struct agx_apple9_block, cfg_index);
      struct spill_block *sb = &blocks[blk->cfg_index];
      const struct block_facts *f = &facts[blk->cfg_index];

      uint32_t tmp_count = 0;
      foreach_next_use(&sb->next_use_out, node, dist)
         nu_tmp_set(tmp_dist, tmp_nodes, tmp_seen, &tmp_count, node,
                    dist_sum(dist, sb->cycles));
      for (unsigned i = 0; i < f->gen_count; ++i)
         nu_tmp_set(tmp_dist, tmp_nodes, tmp_seen, &tmp_count,
                    f->gen[i].node, f->gen[i].dist);
      for (unsigned i = 0; i < f->kill_count; ++i)
         tmp_dist[f->kill[i]] = DIST_INFINITY;

      util_dynarray_clear(&sb->next_use_in);
      for (uint32_t i = 0; i < tmp_count; ++i) {
         uint32_t node = tmp_nodes[i];
         dist_t d = tmp_dist[node];
         tmp_dist[node] = DIST_INFINITY;
         BITSET_CLEAR(tmp_seen, node);
         if (d != DIST_INFINITY && ok)
            ok = nu_push(&sb->next_use_in, node, d);
      }
      if (!ok)
         break;

      for (unsigned p = 0; p < blk->num_cfg_preds; ++p) {
         struct agx_apple9_block *pred = blk->cfg_preds[p];
         if (!pred || !pred->cfg_active)
            continue;
         struct spill_block *sp = &blocks[pred->cfg_index];
         unsigned exits = loops_exited(loops, num_loops, pred, blk);
         dist_t exit_add = exits ? ((exits >= DIST_INFINITY / LOOP_EXIT_DIST)
                                       ? DIST_INFINITY : exits * LOOP_EXIT_DIST)
                                 : 0u;

         tmp_count = 0;
         foreach_next_use(&sb->next_use_in, node, dist)
            nu_tmp_set(tmp_dist, tmp_nodes, tmp_seen, &tmp_count, node,
                       exit_add ? dist_sum(dist, exit_add) : dist);
         agx_apple9_foreach_phi(blk, phi) {
            if (a9_dst_is_ssa(phi->dst) && phi->dst.value < n)
               tmp_dist[phi->dst.value] = DIST_INFINITY;
         }
         agx_apple9_foreach_phi(blk, phi) {
            if (p < agx_apple9_vir_nr_srcs(phi)) {
               uint32_t sv = agx_apple9_vir_src(phi, p);
               if (is_tracked_gpr(sv, n, is_pub))
                  nu_tmp_set(tmp_dist, tmp_nodes, tmp_seen, &tmp_count, sv, 0);
            }
         }

         struct next_use_entry *out_e = util_dynarray_begin(&sp->next_use_out);
         unsigned out_n = nu_count(&sp->next_use_out);
         for (uint32_t i = 0; i < out_n; ++i)
            out_idx[out_e[i].node] = i;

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
               out_idx[node] = nu_count(&sp->next_use_out);
               if (!nu_push(&sp->next_use_out, node, d)) {
                  ok = false;
                  continue;
               }
               out_e = util_dynarray_begin(&sp->next_use_out);
               progress = true;
            } else if (d < out_e[idx].dist) {
               out_e[idx].dist = d;
               progress = true;
            }
         }

         out_e = util_dynarray_begin(&sp->next_use_out);
         out_n = nu_count(&sp->next_use_out);
         for (uint32_t i = 0; i < out_n; ++i)
            out_idx[out_e[i].node] = UINT32_MAX;

         if (!ok)
            break;
         if (progress)
            u_worklist_push_tail(&worklist, pred, cfg_index);
      }
   }

   u_worklist_fini(&worklist);
   ralloc_free(nu_ctx);
   return ok;

fail:
   ralloc_free(nu_ctx);
   return false;
}

#ifndef NDEBUG
static void
validate_nu_set(const struct util_dynarray *nu, const BITSET_WORD *live,
                unsigned n, BITSET_WORD *seen)
{
   unsigned i;
   foreach_next_use(nu, node, dist) {
      assert(node < n && dist < DIST_INFINITY && BITSET_TEST(live, node) &&
             !BITSET_TEST(seen, node));
      BITSET_SET(seen, node);
   }
   BITSET_FOREACH_SET(i, live, n)
      assert(BITSET_TEST(seen, i));
   foreach_next_use(nu, node, _)
      BITSET_CLEAR(seen, node);
}
#endif

static void
validate_next_use_info(UNUSED struct agx_apple9_block **cfg_blocks,
                       UNUSED unsigned num_blocks, UNUSED unsigned n,
                       UNUSED struct spill_block *blocks,
                       UNUSED BITSET_WORD *seen)
{
#ifndef NDEBUG
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      validate_nu_set(&blocks[bi].next_use_in, cfg_blocks[bi]->live_in, n, seen);
      validate_nu_set(&blocks[bi].next_use_out, cfg_blocks[bi]->live_out, n, seen);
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
   void *hctx = ralloc_context(NULL);
   if (!hctx)
      return;
   unsigned n_alloc = MAX2(n, 1u);
   size_t bbytes = BITSET_WORDS(n_alloc) * sizeof(BITSET_WORD);
   BITSET_WORD *available = BITSET_RZALLOC(hctx, n_alloc);
   BITSET_WORD *stored = BITSET_RZALLOC(hctx, n_alloc);
   BITSET_WORD *header_phis = BITSET_RZALLOC(hctx, n_alloc);
   struct util_dynarray to_remove;
   util_dynarray_init(&to_remove, hctx);
   if (!available || !stored || !header_phis) {
      ralloc_free(hctx);
      return;
   }

   /* Process inner loops before outer loops so hoisted spills cascade outward. */
   for (int hi = (int)num_blocks - 1; hi >= 0; --hi) {
      unsigned h = (unsigned)hi, end = loop_end[h];
      if (end == UINT_MAX)
         continue;

      struct agx_apple9_block *header = cfg_blocks[h], *preheader = NULL;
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

      memset(available, 0, bbytes);
      memset(stored, 0, bbytes);
      memset(header_phis, 0, bbytes);

      const struct spill_block *sb = &blocks[preheader->cfg_index];
      for (unsigned i = 0; i < sb->nW_exit; ++i)
         BITSET_SET(available, sb->W_exit[i]);
      for (unsigned i = 0; i < sb->nS_exit; ++i)
         BITSET_SET(stored, sb->S_exit[i]);
      agx_apple9_foreach_phi(header, phi) {
         if (a9_dst_is_ssa(phi->dst)) {
            unsigned orig = chase_mem_index(phi->dst.value, n);
            if (orig < n)
               BITSET_SET(header_phis, orig);
         }
      }

      util_dynarray_clear(&to_remove);
      for (unsigned bi = h; bi <= end; ++bi) {
         agx_apple9_foreach_instr_in_block(cfg_blocks[bi], I) {
            if (I->op != AGX_APPLE9_VIR_MOV || !a9_dst_is_ssa(I->dst) ||
                !apple9_ra_value_is_mem(state, I->dst.value) ||
                I->nr_srcs < 1 || !a9_src_is_ssa(I->srcs[0]) ||
                apple9_ra_value_is_mem(state, I->srcs[0].value))
               continue;
            unsigned v = I->srcs[0].value;
            if (v >= n || I->dst.value != n + v ||
                BITSET_TEST(header_phis, v) || !BITSET_TEST(header->live_in, v) ||
                (!BITSET_TEST(available, v) && !BITSET_TEST(stored, v)))
               continue;
            if (!BITSET_TEST(stored, v)) {
               if (!vir_emit_mov_at(program, preheader,
                                    vir_block_logical_end_anchor(preheader),
                                    I->dst.value, v, I->dst.comps))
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
      if (remove_count)
         agx_apple9_vir_remove_many(program, to_remove.data, remove_count);
   }
   ralloc_free(hctx);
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
   const unsigned arch_gprs = agx_arch_gpr_count(program->arch);
   if (opts.max_gprs == 0 || opts.max_gprs > arch_gprs)
      opts.max_gprs = arch_gprs;
   if (!program->blocks || program->value_count == 0)
      return true;

   if (program->num_cfg_blocks == 0 && !agx_apple9_vir_build_logical_cfg(program)) {
      state->oom = true;
      return false;
   }
   unsigned num_blocks = program->num_cfg_blocks;
   if (num_blocks == 0)
      return true;

   unsigned reserved = MAX2(opts.reserved_gprs,
                            opts.remat_only ? 0u : opts.spill_reserved_gprs);
   if (reserved >= opts.max_gprs)
      return false;
   unsigned k = 2u * (opts.max_gprs - reserved);
   unsigned n = program->value_count, n_alloc = MAX2(n, 1u);

   void *memctx = ralloc_context(NULL);
   if (!memctx || !apple9_ra_spill_state_ensure(state, n))
      goto oom;

   struct agx_apple9_block **cfg_blocks =
      rzalloc_array(memctx, struct agx_apple9_block *, num_blocks);
   BITSET_WORD *is_pub = BITSET_RZALLOC(memctx, n_alloc);
   BITSET_WORD *is_half = BITSET_RZALLOC(memctx, n_alloc);
   if (!cfg_blocks || !is_pub || !is_half)
      goto oom;
   agx_apple9_foreach_block(program, b) {
      if (b->cfg_active && b->cfg_index < num_blocks)
         cfg_blocks[b->cfg_index] = b;
   }
   agx_apple9_collect_pub_ssa(program, is_pub);
   apple9_ra_compute_half_values(program, is_half);

   BITSET_WORD *direct_lanes = apple9_ra_build_direct_lanes(program, is_pub, memctx, n);
   BITSET_WORD *phi_srcs = BITSET_RZALLOC(memctx, n_alloc);
   uint8_t *widths = rzalloc_array(memctx, uint8_t, n_alloc);
   uint8_t *hwidths = rzalloc_array(memctx, uint8_t, n_alloc);
   dist_t *next_uses = rzalloc_array(memctx, dist_t, n_alloc);
   struct agx_apple9_vir_instr **remat =
      rzalloc_array(memctx, struct agx_apple9_vir_instr *, n_alloc);
   if (!direct_lanes || !phi_srcs || !widths || !hwidths || !next_uses || !remat)
      goto oom;

   for (unsigned v = 0; v < n; ++v)
      widths[v] = apple9_ra_value_width(state, v);

   bool has_uniform_writes = false;
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      agx_apple9_foreach_instr_in_block(cfg_blocks[bi], I) {
         if (I->op == AGX_APPLE9_VIR_STORE_UNIFORM)
            has_uniform_writes = true;
         if (I->op == AGX_APPLE9_VIR_PHI) {
            for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
               uint32_t sv = agx_apple9_vir_src(I, s);
               if (sv < n)
                  BITSET_SET(phi_srcs, sv);
            }
         }
         if (a9_dst_is_ssa(I->dst) && I->dst.comps > 1 &&
             is_tracked_gpr(I->dst.value, n, is_pub) &&
             I->op != AGX_APPLE9_VIR_SPLIT &&
             !BITSET_TEST(direct_lanes, I->dst.value))
            widths[I->dst.value] = I->dst.comps;
      }
   }
   for (unsigned v = 0; v < n; ++v) {
      hwidths[v] = (widths[v] == 1 && BITSET_TEST(is_half, v))
                      ? 1u
                      : (uint8_t)(2u * widths[v]);
   }
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      agx_apple9_foreach_instr_in_block(cfg_blocks[bi], I) {
         if (can_remat_leaf(I, is_pub, direct_lanes, phi_srcs,
                            has_uniform_writes, n))
            remat[I->dst.value] = I;
      }
   }
   memcpy(state->value_width, widths, n * sizeof(*widths));

   /* Fail cleanly if k cannot satisfy any single instruction's live footprint. */
   unsigned minimum = 0;
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      agx_apple9_foreach_instr_in_block(cfg_blocks[bi], I) {
         if (I->op == AGX_APPLE9_VIR_PHI ||
             I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
            continue;
         unsigned needed = 0;
         uint32_t dests[8];
         unsigned nd = vir_instr_dests(I, is_pub, direct_lanes, n, dests);
         for (unsigned d = 0; d < nd; ++d)
            needed += hwidths[dests[d]];
         for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
            uint32_t sv = agx_apple9_vir_src(I, s);
            if (!is_tracked_gpr(sv, n, is_pub))
               continue;
            bool dup = false;
            for (unsigned prev = 0; prev < s; ++prev)
               dup |= (agx_apple9_vir_src(I, prev) == sv);
            if (!dup)
               needed += hwidths[sv];
         }
         minimum = MAX2(minimum, needed);
      }
   }
   if (k < minimum) {
      ralloc_free(memctx);
      return false;
   }

   /* Step 1: Fresh liveness + global next-use distances. */
   const struct apple9_ra_liveness_config lcfg = {
      .mode = APPLE9_RA_LIVENESS_SPILL,
      .cfg_blocks = cfg_blocks,
      .num_blocks = num_blocks,
      .pub_defs = is_pub,
      .direct_lanes = direct_lanes,
      .spill_state = state,
      .set_kills = true,
   };
   struct spill_block *blocks = rzalloc_array(memctx, struct spill_block, num_blocks);
   unsigned *loop_end = compute_loop_ends(cfg_blocks, num_blocks, memctx);
   uint32_t spill_base = 0;
   BITSET_WORD *W = BITSET_RZALLOC(memctx, n_alloc);
   BITSET_WORD *S = BITSET_RZALLOC(memctx, n_alloc);
   unsigned *freq = rzalloc_array(memctx, unsigned, n_alloc);
   uint32_t *members = ralloc_array(memctx, uint32_t, n_alloc);
   dist_t *local_nu = ralloc_array(memctx, dist_t, n_alloc);
   uint32_t *local_touched = ralloc_array(memctx, uint32_t, n_alloc);
   if (!apple9_ra_liveness_run(program, &lcfg) || !blocks || !loop_end ||
       !global_next_use_distances(program, cfg_blocks, num_blocks, is_pub,
                                  direct_lanes, memctx, blocks, loop_end) ||
       !apple9_ra_vir_grow_values(program, state, n, &spill_base) ||
       !W || !S || !freq || !members || !local_nu || !local_touched)
      goto oom;

   assert(spill_base == n);
   memset(local_nu, 0xff, n_alloc * sizeof(*local_nu));
   validate_next_use_info(cfg_blocks, num_blocks, n, blocks, W);

   struct spill_ctx sctx = {
      .memctx = memctx, .program = program, .state = state, .opts = &opts,
      .cfg_blocks = cfg_blocks, .num_blocks = num_blocks,
      .is_pub = is_pub, .direct_lanes = direct_lanes,
      .W = W, .S = S, .next_uses = next_uses, .widths = widths, .hwidths = hwidths,
      .remat = remat,
      .k = k, .n = n, .spill_base = spill_base, .blocks = blocks,
      .loop_end = loop_end, .freq = freq, .members = members,
      .local_nu = local_nu, .local_touched = local_touched,
   };

   /* Step 2: Per-block Braun-Hack MIN pass. */
   for (unsigned bi = 0; bi < num_blocks && !sctx.failed; ++bi) {
      sctx.block = cfg_blocks[bi];
      sctx.nW = 0;
      sctx.ip = 0;
      compute_w_entry(&sctx);
      if (!sctx.failed)
         compute_s_entry(&sctx);
      if (!sctx.failed)
         min_algorithm(&sctx);
      for (unsigned i = 0; i < blocks[bi].nW_exit; ++i)
         BITSET_CLEAR(W, blocks[bi].W_exit[i]);
      for (unsigned i = 0; i < blocks[bi].nS_exit; ++i)
         BITSET_CLEAR(S, blocks[bi].S_exit[i]);
   }

   /* Step 3: Block-boundary coupling code. */
   for (unsigned bi = 0; bi < num_blocks && !sctx.failed; ++bi) {
      sctx.block = cfg_blocks[bi];
      for (unsigned p = 0; p < sctx.block->num_cfg_preds && !sctx.failed; ++p) {
         struct agx_apple9_block *pred = sctx.block->cfg_preds[p];
         if (pred && pred->cfg_active)
            insert_coupling_code(&sctx, pred, sctx.block);
      }
   }

   /* Step 4: Loop-invariant spill hoisting. */
   if (!sctx.failed && opts.hoist_loop_invariant && state->has_spills)
      hoist_loop_invariant_spills(program, state, cfg_blocks, num_blocks, n,
                                  blocks, loop_end);

   bool failed = sctx.failed;
   ralloc_free(memctx);
   if (failed)
      return false;

   /* Step 5: Reconstruct valid SSA via Braun SSA repair. */
   if (!apple9_ra_repair_ssa(program, state, opts.track_spill_homes)) {
      state->oom = true;
      return false;
   }

   /* Step 6: Prune dead pure ALU / constants left behind by remat. */
   if (!apple9_ra_dce_ex(program, true)) {
      state->oom = true;
      return false;
   }
   if (state->is_mem) {
      bool any_mem = false;
      agx_apple9_foreach_block(program, b) {
         if (!b->cfg_active)
            continue;
         agx_apple9_foreach_instr_in_block(b, I) {
            if (a9_dst_is_ssa(I->dst) && I->dst.value < program->value_count &&
                apple9_ra_value_is_mem(state, I->dst.value)) {
               any_mem = true;
               break;
            }
         }
         if (any_mem)
            break;
      }
      state->has_spills = any_mem;
   }
   return true;

oom:
   ralloc_free(memctx);
   state->oom = true;
   return false;
}
