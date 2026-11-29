/*
 * Copyright 2026 The Asahi Linux Contributors
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * Copyright 2022 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 *
 * Native Apple9 VIR implementation of "Simple and Efficient Construction of
 * Static Single Assignment Form" by Braun et al., operating directly on
 * agx_apple9_block logical CFG with canonical variable-arity VIR_PHI.
 */

#include "apple9_ra_spill.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#include <assert.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

struct incomplete_phi {
   struct agx_apple9_vir_instr *phi;
   uint32_t orig_var;
};

struct repair_block {
   bool sealed;
   struct agx_apple9_vir_instr *first_non_prefix;
   struct hash_table_u64 *defs; /* fallback only when defs_table == NULL */
   struct util_dynarray incomplete_phis;
};

struct repair_ctx {
   struct agx_apple9_vir_program *program;
   struct apple9_ra_spill_state *state;
   struct agx_apple9_block **cfg_blocks;
   unsigned num_blocks, n, num_redef;
   uint32_t *redef_id, *defs_table;
   struct repair_block *blocks;
   uint32_t *homes;
   unsigned homes_cap;
   bool track_homes, failed;
   struct hash_table *created_phis;
};

static inline struct repair_block *
repair_block(struct repair_ctx *ctx, const struct agx_apple9_block *block)
{
   return &ctx->blocks[block->cfg_index];
}

static inline bool
is_multi_lane_dst(const struct agx_apple9_vir_instr *I,
                  const BITSET_WORD *direct_lanes)
{
   return I->op == AGX_APPLE9_VIR_SPLIT ||
          (I->dst.comps > 1 && BITSET_TEST(direct_lanes, I->dst.value));
}

static inline bool
multi_lane_any_redef(const struct agx_apple9_vir_instr *I,
                     const BITSET_WORD *redefined, unsigned n)
{
   for (unsigned c = 0; c < I->dst.comps; ++c) {
      if (I->op == AGX_APPLE9_VIR_SPLIT && c < 8 && (I->dst.dead_mask & (1u << c)))
         continue;
      if (I->dst.value + c < n && BITSET_TEST(redefined, I->dst.value + c))
         return true;
   }
   return false;
}

static inline void
copy_ssa_meta(struct apple9_ra_spill_state *state, uint32_t dst_val,
              uint32_t orig_var, unsigned width)
{
   if (!state)
      return;
   bool is_mem = apple9_ra_value_is_mem(state, orig_var);
   for (unsigned c = 0; c < MAX2(width, 1u) && dst_val + c < state->is_mem_capacity; ++c) {
      if (is_mem)
         BITSET_SET(state->is_mem, dst_val + c);
      state->value_width[dst_val + c] = (c == 0) ? (uint8_t)width : 1u;
   }
}

static void
record_home(struct repair_ctx *ctx, uint32_t val, uint32_t orig_var)
{
   if (!ctx->track_homes)
      return;
   if (val >= ctx->homes_cap) {
      unsigned new_cap = MAX2(val + 1u, MAX2(ctx->homes_cap * 2u, 64u));
      uint32_t *nh = realloc(ctx->homes, new_cap * sizeof(*nh));
      if (!nh) {
         ctx->failed = true;
         return;
      }
      memset(nh + ctx->homes_cap, 0, (new_cap - ctx->homes_cap) * sizeof(*nh));
      ctx->homes = nh;
      ctx->homes_cap = new_cap;
   }
   ctx->homes[val] = orig_var + 1u;
}

static void
record_write(struct repair_ctx *ctx, struct agx_apple9_block *block,
             uint32_t orig_var, uint32_t val)
{
   assert(orig_var < ctx->n);
   if (ctx->track_homes && apple9_ra_value_is_mem(ctx->state, val))
      record_home(ctx, val, orig_var);
   if (ctx->defs_table) {
      assert(ctx->redef_id[orig_var] < ctx->num_redef);
      ctx->defs_table[(size_t)block->cfg_index * ctx->num_redef +
                      ctx->redef_id[orig_var]] = val;
   } else {
      _mesa_hash_table_u64_insert(repair_block(ctx, block)->defs, orig_var,
                                  (void *)(uintptr_t)(val + 1u));
   }
}

static inline uint32_t
lookup_local_def(struct repair_ctx *ctx, struct agx_apple9_block *block,
                 uint32_t orig_var)
{
   if (ctx->defs_table) {
      assert(ctx->redef_id[orig_var] < ctx->num_redef);
      return ctx->defs_table[(size_t)block->cfg_index * ctx->num_redef +
                             ctx->redef_id[orig_var]];
   }
   void *p = _mesa_hash_table_u64_search(repair_block(ctx, block)->defs, orig_var);
   return p ? (uint32_t)((uintptr_t)p - 1u) : AGX_APPLE9_VREG_INVALID;
}

static uint32_t
alloc_ssa_like(struct repair_ctx *ctx, uint32_t orig_var, unsigned width)
{
   uint32_t val = AGX_APPLE9_VREG_INVALID;
   if (!apple9_ra_vir_grow_values(ctx->program, ctx->state, width, &val)) {
      ctx->failed = true;
      return AGX_APPLE9_VREG_INVALID;
   }
   copy_ssa_meta(ctx->state, val, orig_var, width);
   return val;
}

static struct agx_apple9_vir_instr *
emit_repair_phi(struct repair_ctx *ctx, struct agx_apple9_block *block,
                uint32_t orig_var, uint32_t *val_out)
{
   unsigned width = apple9_ra_value_width(ctx->state, orig_var);
   struct agx_apple9_vir_instr *phi =
      agx_apple9_vir_emit_phi_instr(ctx->program, block, block->num_cfg_preds);
   if (!phi) {
      ctx->failed = true;
      return NULL;
   }
   uint32_t val = phi->dst.value;
   if (width > 1) {
      if (!apple9_ra_vir_grow_values(ctx->program, ctx->state, width - 1, NULL)) {
         ctx->failed = true;
         return NULL;
      }
      phi->dst.comps = width;
   } else if (ctx->state &&
              !apple9_ra_spill_state_ensure(ctx->state, ctx->program->value_count)) {
      ctx->failed = true;
      return NULL;
   }

   copy_ssa_meta(ctx->state, val, orig_var, width);
   struct repair_block *rb = repair_block(ctx, block);
   if (rb->first_non_prefix)
      agx_apple9_vir_move_before(ctx->program, phi, rb->first_non_prefix);
   else
      agx_apple9_vir_move_to_block_start(ctx->program, phi, block);
   rb->first_non_prefix = phi;
   _mesa_hash_table_insert(ctx->created_phis, phi, phi);
   *val_out = val;
   return phi;
}

static void add_phi_operands(struct repair_ctx *ctx,
                             struct agx_apple9_block *block,
                             struct agx_apple9_vir_instr *phi,
                             uint32_t orig_var);

static uint32_t
resolve_read(struct repair_ctx *ctx, struct agx_apple9_block *block,
             uint32_t orig_var)
{
   if (ctx->failed)
      return orig_var;

   uint32_t local = lookup_local_def(ctx, block, orig_var);
   if (local != AGX_APPLE9_VREG_INVALID)
      return local;
   if (block->num_cfg_preds == 0)
      return orig_var;

   struct repair_block *rb = repair_block(ctx, block);
   uint32_t val = AGX_APPLE9_VREG_INVALID;
   if (block->loop_header && !rb->sealed) {
      struct agx_apple9_vir_instr *phi =
         emit_repair_phi(ctx, block, orig_var, &val);
      struct incomplete_phi *slot =
         phi ? util_dynarray_grow(&rb->incomplete_phis, struct incomplete_phi, 1) : NULL;
      if (unlikely(!slot)) {
         ctx->failed = true;
         return orig_var;
      }
      *slot = (struct incomplete_phi){ .phi = phi, .orig_var = orig_var };
   } else if (block->num_cfg_preds == 1) {
      val = resolve_read(ctx, block->cfg_preds[0], orig_var);
   } else {
      struct agx_apple9_vir_instr *phi =
         emit_repair_phi(ctx, block, orig_var, &val);
      if (!phi)
         return orig_var;
      record_write(ctx, block, orig_var, val);
      add_phi_operands(ctx, block, phi, orig_var);
   }

   record_write(ctx, block, orig_var, val);
   return val;
}

static void
add_phi_operands(struct repair_ctx *ctx, struct agx_apple9_block *block,
                 struct agx_apple9_vir_instr *phi, uint32_t orig_var)
{
   for (unsigned p = 0; p < block->num_cfg_preds; ++p)
      *a9_src_ptr(phi, p) = a9_ssa(resolve_read(ctx, block->cfg_preds[p], orig_var));
}

static void
seal_block(struct repair_ctx *ctx, struct agx_apple9_block *block)
{
   struct repair_block *rb = repair_block(ctx, block);
   if (rb->sealed)
      return;
   rb->sealed = true;
   util_dynarray_foreach(&rb->incomplete_phis, struct incomplete_phi, inc)
      add_phi_operands(ctx, block, inc->phi, inc->orig_var);
   util_dynarray_clear(&rb->incomplete_phis);
}

static void
seal_loop_headers(struct repair_ctx *ctx, struct agx_apple9_block *exit)
{
   for (unsigned s = 0; s < 2; ++s) {
      struct agx_apple9_block *succ = exit->cfg_succs[s];
      if (!succ || !succ->cfg_active || !succ->loop_header)
         continue;
      bool any_unprocessed = false;
      for (unsigned p = 0; p < succ->num_cfg_preds && !any_unprocessed; ++p) {
         struct agx_apple9_block *pred = succ->cfg_preds[p];
         any_unprocessed = pred && pred->cfg_active && pred->cfg_index > exit->cfg_index;
      }
      if (!any_unprocessed)
         seal_block(ctx, succ);
   }
}

/* -------------------------------------------------------------------------
 * Trivial PHI elimination
 * ------------------------------------------------------------------------- */

struct trivial_phi_use {
   struct agx_apple9_vir_instr *I;
   unsigned s;
   struct trivial_phi_use *next;
};

static bool
apple9_opt_trivial_phi(struct agx_apple9_vir_program *program,
                       struct agx_apple9_block **cfg_blocks, unsigned num_blocks)
{
   unsigned alloc = program->value_count;
   if (!alloc)
      return true;

   unsigned nr_uses = 0;
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      agx_apple9_foreach_instr_in_block(cfg_blocks[bi], I)
         nr_uses += agx_apple9_vir_nr_srcs(I);
   }

   void *ctx = ralloc_context(NULL);
   if (!ctx)
      return false;

   struct trivial_phi_use *pool =
      ralloc_array(ctx, struct trivial_phi_use, MAX2(nr_uses, 1u));
   struct trivial_phi_use **uses =
      rzalloc_array(ctx, struct trivial_phi_use *, alloc);
   BITSET_WORD *candidate = BITSET_RZALLOC(ctx, alloc);
   BITSET_WORD *removed = BITSET_RZALLOC(ctx, alloc);
   struct util_dynarray worklist, to_remove;
   util_dynarray_init(&worklist, ctx);
   util_dynarray_init(&to_remove, ctx);
   if (!pool || !uses || !candidate || !removed) {
      ralloc_free(ctx);
      return false;
   }

   nr_uses = 0;
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      agx_apple9_foreach_instr_in_block(cfg_blocks[bi], I) {
         for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
            uint32_t v = agx_apple9_vir_src(I, s);
            if (v >= alloc)
               continue;
            pool[nr_uses] = (struct trivial_phi_use){ I, s, uses[v] };
            uses[v] = &pool[nr_uses++];
         }
      }
   }

   for (int bi = (int)num_blocks - 1; bi >= 0; --bi) {
      agx_apple9_foreach_phi(cfg_blocks[bi], phi) {
         if (a9_dst_is_ssa(phi->dst) && phi->dst.value < alloc) {
            BITSET_SET(candidate, phi->dst.value);
            struct agx_apple9_vir_instr **slot =
               util_dynarray_grow(&worklist, struct agx_apple9_vir_instr *, 1);
            if (unlikely(!slot)) {
               ralloc_free(ctx);
               return false;
            }
            *slot = phi;
         }
      }
   }

   while (util_dynarray_num_elements(&worklist, struct agx_apple9_vir_instr *)) {
      struct agx_apple9_vir_instr *phi =
         util_dynarray_pop(&worklist, struct agx_apple9_vir_instr *);
      uint32_t dest = phi->dst.value;
      if (BITSET_TEST(removed, dest))
         continue;

      unsigned ns = agx_apple9_vir_nr_srcs(phi);
      if (ns == 0)
         continue;
      uint32_t same = AGX_APPLE9_VREG_INVALID;
      bool all_same = true;
      for (unsigned s = 0; s < ns; ++s) {
         uint32_t sv = agx_apple9_vir_src(phi, s);
         if (sv == AGX_APPLE9_VREG_INVALID || sv >= alloc) {
            all_same = false;
            break;
         }
         if (sv == same || sv == dest)
            continue;
         if (same != AGX_APPLE9_VREG_INVALID) {
            all_same = false;
            break;
         }
         same = sv;
      }
      if (!all_same)
         continue;

      struct agx_apple9_vir_instr **rm_slot =
         util_dynarray_grow(&to_remove, struct agx_apple9_vir_instr *, 1);
      if (unlikely(!rm_slot)) {
         ralloc_free(ctx);
         return false;
      }
      *rm_slot = phi;
      BITSET_SET(removed, dest);
      if (same == AGX_APPLE9_VREG_INVALID)
         continue;

      struct trivial_phi_use *last = NULL;
      for (struct trivial_phi_use *u = uses[dest]; u; u = u->next) {
         last = u;
         bool u_phi = u->I->op == AGX_APPLE9_VIR_PHI && a9_dst_is_ssa(u->I->dst) &&
                      u->I->dst.value < alloc;
         if (u_phi && BITSET_TEST(removed, u->I->dst.value))
            continue;
         struct a9_src *sp = a9_src_ptr(u->I, u->s);
         assert(a9_src_is_ssa(*sp) && sp->value == dest);
         sp->value = same;
         if (u_phi && BITSET_TEST(candidate, u->I->dst.value)) {
            struct agx_apple9_vir_instr **wl_slot =
               util_dynarray_grow(&worklist, struct agx_apple9_vir_instr *, 1);
            if (unlikely(!wl_slot)) {
               ralloc_free(ctx);
               return false;
            }
            *wl_slot = u->I;
         }
      }
      if (last) {
         last->next = uses[same];
         uses[same] = uses[dest];
         uses[dest] = NULL;
      }
   }

   unsigned remove_count =
      util_dynarray_num_elements(&to_remove, struct agx_apple9_vir_instr *);
   if (remove_count)
      agx_apple9_vir_remove_many(program, to_remove.data, remove_count);
   ralloc_free(ctx);
   return true;
}

/* -------------------------------------------------------------------------
 * Compact / reindex SSA values while preserving metadata and contiguous tuples
 * ------------------------------------------------------------------------- */

static bool
apple9_reindex_ssa(struct agx_apple9_vir_program *program,
                   struct apple9_ra_spill_state *state,
                   const uint32_t *homes, unsigned homes_cap)
{
   unsigned old_count = program->value_count;
   if (!old_count)
      return true;

   void *tmp = ralloc_context(NULL);
   if (!tmp)
      return false;
   uint32_t *remap = ralloc_array(tmp, uint32_t, old_count);
   BITSET_WORD *has_def = BITSET_RZALLOC(tmp, old_count);
   BITSET_WORD *referenced = BITSET_RZALLOC(tmp, old_count);
   if (!remap || !has_def || !referenced) {
      ralloc_free(tmp);
      return false;
   }
   memset(remap, 0xff, old_count * sizeof(*remap));

   agx_apple9_foreach_instr_global(program, _b, I) {
      if (a9_dst_is_ssa(I->dst)) {
         for (unsigned c = 0; c < I->dst.comps && I->dst.value + c < old_count; ++c)
            BITSET_SET(has_def, I->dst.value + c);
      }
      for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
         uint32_t v = agx_apple9_vir_src(I, s);
         if (v < old_count)
            BITSET_SET(referenced, v);
      }
   }

   unsigned new_count = 0;
   for (unsigned v = 0; v < old_count; ++v) {
      if (!BITSET_TEST(has_def, v) && BITSET_TEST(referenced, v))
         remap[v] = new_count++;
   }
   agx_apple9_foreach_instr_global(program, _b, I) {
      if (!a9_dst_is_ssa(I->dst) || I->dst.value >= old_count)
         continue;
      uint32_t base = new_count;
      for (unsigned c = 0; c < I->dst.comps && I->dst.value + c < old_count; ++c)
         remap[I->dst.value + c] = base + c;
      new_count += I->dst.comps;
   }

   /* Pre-allocate replacement metadata so OOM leaves IR untouched. */
   unsigned alloc_count = MAX2(new_count, 1u);
   BITSET_WORD *new_mem = NULL, *new_imm = NULL;
   uint32_t *new_imm_val = NULL, *new_homes = NULL;
   uint8_t *new_width = NULL;
   if (state) {
      new_mem = calloc(BITSET_WORDS(alloc_count), sizeof(BITSET_WORD));
      new_imm = calloc(BITSET_WORDS(alloc_count), sizeof(BITSET_WORD));
      new_imm_val = calloc(alloc_count, sizeof(uint32_t));
      new_width = malloc(alloc_count);
      if (homes)
         new_homes = calloc(alloc_count, sizeof(uint32_t));
      if (!new_mem || !new_imm || !new_imm_val || !new_width ||
          (homes && !new_homes)) {
         free(new_mem);
         free(new_imm);
         free(new_imm_val);
         free(new_width);
         free(new_homes);
         ralloc_free(tmp);
         return false;
      }
      memset(new_width, 1, alloc_count);
   }

   agx_apple9_foreach_instr_global(program, _b, I) {
      if (a9_dst_is_ssa(I->dst) && I->dst.value < old_count)
         I->dst.value = remap[I->dst.value];
      for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
         struct a9_src *sp = a9_src_ptr(I, s);
         if (a9_src_is_ssa(*sp) && sp->value < old_count) {
            assert(remap[sp->value] != AGX_APPLE9_VREG_INVALID);
            sp->value = remap[sp->value];
         }
      }
   }

   if (state) {
      for (unsigned v = 0; v < old_count; ++v) {
         uint32_t nv = remap[v];
         if (nv == AGX_APPLE9_VREG_INVALID)
            continue;
         if (apple9_ra_value_is_mem(state, v)) {
            BITSET_SET(new_mem, nv);
            if (apple9_ra_value_is_imm(state, v)) {
               BITSET_SET(new_imm, nv);
               new_imm_val[nv] = state->imm_val[v];
            } else if (new_homes) {
               new_homes[nv] = v < homes_cap ? homes[v] : 0u;
            }
         }
         new_width[nv] = apple9_ra_value_width(state, v);
      }
      free(state->is_mem);
      free(state->is_imm);
      free(state->imm_val);
      free(state->value_width);
      free(state->spill_home);
      state->is_mem = new_mem;
      state->is_imm = new_imm;
      state->imm_val = new_imm_val;
      state->value_width = new_width;
      state->is_mem_capacity = alloc_count;
      state->spill_home = new_homes;
      state->spill_home_count = new_homes ? new_count : 0;
   }

   program->value_count = new_count;
   ralloc_free(tmp);
   agx_apple9_invalidate_uses(program);
   return true;
}

/* -------------------------------------------------------------------------
 * Entry point: apple9_ra_repair_ssa()
 * ------------------------------------------------------------------------- */

bool
apple9_ra_repair_ssa(struct agx_apple9_vir_program *program,
                     struct apple9_ra_spill_state *state,
                     bool track_spill_homes)
{
   if (!program)
      return false;
   if (!program->blocks || program->value_count == 0)
      return true;
   if (program->num_cfg_blocks == 0 && !agx_apple9_vir_build_logical_cfg(program))
      return false;

   unsigned num_blocks = program->num_cfg_blocks;
   if (num_blocks == 0)
      return true;

   unsigned n = program->value_count, n_alloc = MAX2(n, 1u);
   if (state && !apple9_ra_spill_state_ensure(state, n))
      return false;

   void *memctx = ralloc_context(NULL);
   if (!memctx)
      return false;

   struct agx_apple9_block **cfg_blocks =
      rzalloc_array(memctx, struct agx_apple9_block *, num_blocks);
   struct repair_block *blocks =
      rzalloc_array(memctx, struct repair_block, num_blocks);
   struct hash_table *created_phis = _mesa_pointer_hash_table_create(memctx);
   BITSET_WORD *direct_lanes = apple9_ra_build_direct_lanes(program, NULL, memctx, n);
   BITSET_WORD *defined = BITSET_RZALLOC(memctx, n_alloc);
   BITSET_WORD *redefined = BITSET_RZALLOC(memctx, n_alloc);
   if (!cfg_blocks || !blocks || !created_phis || !direct_lanes ||
       !defined || !redefined) {
      ralloc_free(memctx);
      return false;
   }

   agx_apple9_foreach_block(program, b) {
      if (b->cfg_active && b->cfg_index < num_blocks)
         cfg_blocks[b->cfg_index] = b;
   }
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      util_dynarray_init(&blocks[bi].incomplete_phis, memctx);
      agx_apple9_foreach_instr_in_block(cfg_blocks[bi], I) {
         if (!agx_apple9_is_block_entry_prefix(I)) {
            blocks[bi].first_non_prefix = I;
            break;
         }
      }
   }

   /* Identify variables defined more than once, and widen to all live lanes
    * of any multi-lane instruction so it keeps a contiguous dest base. */
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      agx_apple9_foreach_instr_in_block(cfg_blocks[bi], I) {
         if (I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT ||
             !a9_dst_is_ssa(I->dst) || I->dst.value >= n)
            continue;
         unsigned comps = is_multi_lane_dst(I, direct_lanes) ? I->dst.comps : 1u;
         for (unsigned c = 0; c < comps; ++c) {
            if (I->op == AGX_APPLE9_VIR_SPLIT && c < 8 && (I->dst.dead_mask & (1u << c)))
               continue;
            uint32_t v = I->dst.value + c;
            if (v >= n)
               continue;
            if (BITSET_TEST(defined, v))
               BITSET_SET(redefined, v);
            BITSET_SET(defined, v);
         }
      }
   }
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      agx_apple9_foreach_instr_in_block(cfg_blocks[bi], I) {
         if (!a9_dst_is_ssa(I->dst) || I->dst.comps <= 1 || I->dst.value >= n ||
             !is_multi_lane_dst(I, direct_lanes) ||
             !multi_lane_any_redef(I, redefined, n))
            continue;
         for (unsigned c = 0; c < I->dst.comps; ++c) {
            if (I->op == AGX_APPLE9_VIR_SPLIT && c < 8 && (I->dst.dead_mask & (1u << c)))
               continue;
            if (I->dst.value + c < n)
               BITSET_SET(redefined, I->dst.value + c);
         }
      }
   }

   unsigned num_redef = 0, v;
   BITSET_FOREACH_SET(v, redefined, n)
      num_redef++;

   uint32_t *redef_id = NULL, *defs_table = NULL;
   if (num_redef > 0) {
      uint64_t table_elems = (uint64_t)num_blocks * num_redef;
      if (table_elems <= 4ull * 1024ull * 1024ull) {
         redef_id = ralloc_array(memctx, uint32_t, n);
         defs_table = ralloc_array(memctx, uint32_t, (unsigned)table_elems);
         if (redef_id && defs_table) {
            memset(redef_id, 0xff, n * sizeof(*redef_id));
            memset(defs_table, 0xff, (size_t)table_elems * sizeof(*defs_table));
            unsigned id = 0;
            BITSET_FOREACH_SET(v, redefined, n)
               redef_id[v] = id++;
         } else {
            ralloc_free(redef_id);
            ralloc_free(defs_table);
            redef_id = defs_table = NULL;
         }
      }
      if (!defs_table) {
         for (unsigned bi = 0; bi < num_blocks; ++bi) {
            blocks[bi].defs = _mesa_hash_table_u64_create(memctx);
            if (!blocks[bi].defs) {
               ralloc_free(memctx);
               return false;
            }
         }
      }
   }

   const bool want_homes = track_spill_homes && state;
   uint32_t *homes = want_homes ? calloc(n_alloc, sizeof(*homes)) : NULL;
   if (want_homes && !homes) {
      ralloc_free(memctx);
      return false;
   }

   struct repair_ctx rctx = {
      .program = program, .state = state, .cfg_blocks = cfg_blocks,
      .num_blocks = num_blocks, .n = n, .num_redef = num_redef,
      .redef_id = redef_id, .defs_table = defs_table, .blocks = blocks,
      .homes = homes, .homes_cap = want_homes ? n_alloc : 0u,
      .track_homes = want_homes, .created_phis = created_phis,
   };

   /* Forward pass over logical CFG blocks (dominance order). */
   for (unsigned bi = 0; bi < num_blocks && !rctx.failed; ++bi) {
      struct agx_apple9_block *block = cfg_blocks[bi];
      struct agx_apple9_vir_instr *prev_ins = NULL;

      agx_apple9_foreach_instr_in_block(block, I) {
         if (rctx.failed)
            break;
         if (I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
            if (prev_ins && prev_ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC &&
                a9_dst_is_ssa(prev_ins->dst))
               *a9_src_ptr(I, 0) = a9_ssa(prev_ins->dst.value);
            prev_ins = I;
            continue;
         }
         if (I->op != AGX_APPLE9_VIR_PHI) {
            for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
               struct a9_src *sp = a9_src_ptr(I, s);
               if (a9_src_is_ssa(*sp) && sp->value < n &&
                   BITSET_TEST(redefined, sp->value))
                  sp->value = resolve_read(&rctx, block, sp->value);
            }
         }

         if (a9_dst_is_ssa(I->dst) && I->dst.value < n) {
            if (is_multi_lane_dst(I, direct_lanes)) {
               if (multi_lane_any_redef(I, redefined, n)) {
                  uint32_t old_base = I->dst.value;
                  uint32_t new_base = alloc_ssa_like(&rctx, old_base, I->dst.comps);
                  if (rctx.failed)
                     break;
                  I->dst.value = new_base;
                  for (unsigned c = 0; c < I->dst.comps; ++c) {
                     if (I->op == AGX_APPLE9_VIR_SPLIT && c < 8 &&
                         (I->dst.dead_mask & (1u << c)))
                        continue;
                     if (state)
                        state->value_width[new_base + c] = 1;
                     record_write(&rctx, block, old_base + c, new_base + c);
                  }
               }
            } else if (!BITSET_TEST(redefined, I->dst.value)) {
               if (rctx.track_homes && apple9_ra_value_is_mem(state, I->dst.value))
                  record_home(&rctx, I->dst.value, I->dst.value);
            } else {
               uint32_t handle = I->dst.value;
               uint32_t fresh = alloc_ssa_like(&rctx, handle, I->dst.comps);
               if (rctx.failed)
                  break;
               I->dst.value = fresh;
               record_write(&rctx, block, handle, fresh);
            }
         }
         prev_ins = I;
      }
      seal_loop_headers(&rctx, block);
   }

   for (unsigned bi = 0; bi < num_blocks && !rctx.failed; ++bi) {
      if (cfg_blocks[bi]->loop_header && !blocks[bi].sealed)
         seal_block(&rctx, cfg_blocks[bi]);
   }

   /* Update pre-existing VIR_PHI sources in their predecessors. */
   for (unsigned bi = 0; bi < num_blocks && !rctx.failed; ++bi) {
      struct agx_apple9_block *block = cfg_blocks[bi];
      agx_apple9_foreach_phi(block, phi) {
         for (unsigned s = 0; s < phi->nr_srcs; ++s)
            a9_src_ptr(phi, s)->kill = 0;
         if (_mesa_hash_table_search(created_phis, phi))
            continue;
         unsigned ns = MIN2(agx_apple9_vir_nr_srcs(phi), block->num_cfg_preds);
         for (unsigned s = 0; s < ns; ++s) {
            struct a9_src *sp = a9_src_ptr(phi, s);
            if (a9_src_is_ssa(*sp) && sp->value < n &&
                BITSET_TEST(redefined, sp->value))
               sp->value = resolve_read(&rctx, block->cfg_preds[s], sp->value);
         }
      }
   }

   bool ok = !rctx.failed &&
             apple9_opt_trivial_phi(program, cfg_blocks, num_blocks) &&
             apple9_reindex_ssa(program, state, rctx.homes, rctx.homes_cap);
   free(rctx.homes);
   ralloc_free(memctx);
   return ok;
}
