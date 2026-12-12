/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "apple9_ra_pcopy.h"
#include "apple9_ra_sched.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/macros.h"
#include "util/ralloc.h"

static bool PRINTFLIKE(4, 5)
fail_err(struct apple9_ra_validate_error *err, unsigned block_index,
         unsigned instr_index, const char *fmt, ...)
{
   if (err && !err->failed) {
      err->failed = true;
      err->block_index = block_index;
      err->instr_index = instr_index;
      va_list ap;
      va_start(ap, fmt);
      vsnprintf(err->message, sizeof(err->message), fmt, ap);
      va_end(ap);
   }
   return false;
}

static bool
fail_oom(struct apple9_ra_validate_error *err, unsigned block, const char *msg)
{
   if (err && !err->failed)
      err->oom = true;
   return fail_err(err, block, UINT_MAX, "%s", msg);
}

static void
clear_err(struct apple9_ra_validate_error *err)
{
   if (err)
      *err = (struct apple9_ra_validate_error){ .block_index = UINT_MAX,
                                                .instr_index = UINT_MAX };
}

static inline unsigned
vir_dest_comps(const struct agx_apple9_vir_instr *ins)
{
   return a9_dst_is_ssa(ins->dst) ? (ins->dst.comps ? ins->dst.comps : 1u) : 0u;
}

static inline bool
is_pub_ssa(const struct agx_apple9_vir_program *program,
           const BITSET_WORD *pub_ssa, uint32_t val)
{
   return pub_ssa && val < program->value_count && BITSET_TEST(pub_ssa, val);
}

static inline bool
is_phys_op(const struct agx_apple9_vir_instr *ins)
{
   return a9_instr_is_phys_op(ins) || ins->op == AGX_APPLE9_VIR_SWAP ||
          ins->op == AGX_APPLE9_VIR_SPILL_LOAD ||
          ins->op == AGX_APPLE9_VIR_SPILL_STORE;
}

static inline bool
is_split_dead_lane(const struct agx_apple9_vir_instr *ins, unsigned c)
{
   return ins->op == AGX_APPLE9_VIR_SPLIT && (ins->dst.dead_mask & (1u << c));
}

static inline uint32_t
vir_split_src_lane(const struct agx_apple9_vir_instr *ins, unsigned c)
{
   return ins->nr_srcs == vir_dest_comps(ins)
             ? agx_apple9_vir_src(ins, c)
             : (agx_apple9_vir_src(ins, 0) + c);
}

static inline bool
cfg_block_valid(struct agx_apple9_block *const *blocks, unsigned n,
                const struct agx_apple9_block *b)
{
   return b && b->cfg_active && b->cfg_index < n && blocks[b->cfg_index] == b;
}

static inline unsigned
count_block_refs(struct agx_apple9_block *const *arr, unsigned n,
                 const struct agx_apple9_block *target)
{
   unsigned cnt = 0;
   for (unsigned i = 0; i < n; ++i)
      cnt += (arr[i] == target);
   return cnt;
}

/* Validate logical CFG symmetry, numbering, inactive blocks, loop_header flags,
 * and reachability from entry. Allocates cfg_blocks[0..num_out-1] on mem_ctx. */
static bool
validate_logical_cfg(const struct agx_apple9_vir_program *program,
                     void *mem_ctx, struct agx_apple9_block ***blocks_out,
                     unsigned *num_out, struct apple9_ra_validate_error *err)
{
   *blocks_out = NULL;
   *num_out = 0;

   if (!program)
      return fail_err(err, UINT_MAX, UINT_MAX, "NULL VIR program");
   if (!program->blocks) {
      if (program->instruction_count != 0)
         return fail_err(err, UINT_MAX, UINT_MAX,
                         "program has %u instructions but no blocks",
                         program->instruction_count);
      return true;
   }

   unsigned active = 0;
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (b->cfg_active) {
         if (b->cfg_index != active)
            return fail_err(err, b->index, UINT_MAX,
                            "active block %u has cfg_index %u, expected %u",
                            b->index, b->cfg_index, active);
         ++active;
      } else {
         if (b->cfg_succs[0] || b->cfg_succs[1] || b->num_cfg_preds > 0)
            return fail_err(err, b->index, UINT_MAX,
                            "inactive block %u carries logical CFG edges", b->index);
         if (!b->nir) {
            unsigned idx = 0;
            agx_apple9_foreach_instr_in_block(b, ins) {
               if (ins->dst.kind != A9_LOC_NONE || agx_apple9_vir_nr_srcs(ins) > 0)
                  return fail_err(err, b->index, idx,
                                  "inactive synthetic block %u has SSA dataflow",
                                  b->index);
               ++idx;
            }
         }
      }
   }

   if (active == 0 || program->num_cfg_blocks != active)
      return fail_err(err, UINT_MAX, UINT_MAX,
                      "logical CFG active block mismatch (num_cfg_blocks=%u, active=%u)",
                      program->num_cfg_blocks, active);

   if (active > (SIZE_MAX / 2) / sizeof(struct agx_apple9_block *))
      return fail_oom(err, UINT_MAX, "OOM allocating CFG tables");
   struct agx_apple9_block **blocks =
      rzalloc_array(mem_ctx, struct agx_apple9_block *, active);
   bool *visited = rzalloc_array(mem_ctx, bool, active);
   unsigned *stack = ralloc_array(mem_ctx, unsigned, active);
   if (!blocks || !visited || !stack)
      return fail_oom(err, UINT_MAX, "OOM allocating CFG tables");
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (b->cfg_active)
         blocks[b->cfg_index] = b;
   }

   for (unsigned i = 0; i < active; ++i) {
      struct agx_apple9_block *b = blocks[i];
      if (b->num_cfg_preds > 0 && !b->cfg_preds)
         return fail_err(err, b->index, UINT_MAX,
                         "block %u has num_cfg_preds=%u but NULL cfg_preds",
                         b->index, b->num_cfg_preds);
      for (unsigned s = 0; s < 2; ++s) {
         struct agx_apple9_block *succ = b->cfg_succs[s];
         if (!succ)
            continue;
         if (!cfg_block_valid(blocks, active, succ) ||
             (succ->num_cfg_preds > 0 && !succ->cfg_preds))
            return fail_err(err, b->index, UINT_MAX,
                            "block %u cfg_succs[%u] points to invalid/inactive block",
                            b->index, s);
         unsigned sc = count_block_refs(b->cfg_succs, 2, succ);
         unsigned pc = count_block_refs(succ->cfg_preds, succ->num_cfg_preds, b);
         if (pc != sc)
            return fail_err(err, b->index, UINT_MAX,
                            "CFG edge asymmetry: block %u -> block %u (%u vs %u)",
                            b->index, succ->index, sc, pc);
         if (succ->cfg_index <= b->cfg_index && !succ->loop_header)
            return fail_err(err, succ->index, UINT_MAX,
                            "backedge block %u -> block %u missing loop_header flag",
                            b->index, succ->index);
      }
      for (unsigned p = 0; p < b->num_cfg_preds; ++p) {
         struct agx_apple9_block *pred = b->cfg_preds[p];
         if (!cfg_block_valid(blocks, active, pred) ||
             count_block_refs(pred->cfg_succs, 2, b) !=
                count_block_refs(b->cfg_preds, b->num_cfg_preds, pred))
            return fail_err(err, b->index, UINT_MAX,
                            "block %u cfg_preds[%u] invalid or asymmetric", b->index, p);
      }
   }

   unsigned sp = 1;
   visited[0] = true;
   stack[0] = 0;
   while (sp > 0) {
      struct agx_apple9_block *b = blocks[stack[--sp]];
      for (unsigned s = 0; s < 2; ++s) {
         struct agx_apple9_block *succ = b->cfg_succs[s];
         if (succ && !visited[succ->cfg_index]) {
            visited[succ->cfg_index] = true;
            stack[sp++] = succ->cfg_index;
         }
      }
   }
   for (unsigned i = 0; i < active; ++i) {
      if (!visited[i])
         return fail_err(err, blocks[i]->index, UINT_MAX,
                         "active CFG block %u (cfg_index %u) is unreachable from entry",
                         blocks[i]->index, i);
   }

   *blocks_out = blocks;
   *num_out = active;
   return true;
}

/* Cooper-Harvey-Kennedy iterative dominator tree on active CFG blocks. */
static unsigned
dom_intersect(const unsigned *idom, const unsigned *rpo_num,
              unsigned b1, unsigned b2)
{
   while (b1 != b2) {
      while (rpo_num[b1] > rpo_num[b2])
         b1 = idom[b1];
      while (rpo_num[b2] > rpo_num[b1])
         b2 = idom[b2];
   }
   return b1;
}

static bool
compute_dominators(void *mem_ctx, struct agx_apple9_block *const *blocks,
                   unsigned n, unsigned *idom)
{
   unsigned *rpo = ralloc_array(mem_ctx, unsigned, n);
   unsigned *rpo_num = ralloc_array(mem_ctx, unsigned, n);
   unsigned *dfs_blk = ralloc_array(mem_ctx, unsigned, n);
   uint8_t *dfs_edge = ralloc_array(mem_ctx, uint8_t, n);
   bool *seen = rzalloc_array(mem_ctx, bool, n);
   if (!rpo || !rpo_num || !dfs_blk || !dfs_edge || !seen)
      return false;

   unsigned sp = 1, rpo_pos = n;
   seen[0] = true;
   dfs_blk[0] = 0;
   dfs_edge[0] = 0;
   while (sp > 0) {
      unsigned cur = dfs_blk[sp - 1];
      uint8_t edge = dfs_edge[sp - 1];
      if (edge < 2) {
         dfs_edge[sp - 1] = edge + 1;
         struct agx_apple9_block *succ = blocks[cur]->cfg_succs[edge];
         if (succ && !seen[succ->cfg_index]) {
            seen[succ->cfg_index] = true;
            dfs_blk[sp] = succ->cfg_index;
            dfs_edge[sp++] = 0;
         }
      } else {
         rpo[--rpo_pos] = cur;
         --sp;
      }
   }
   assert(rpo_pos == 0);

   for (unsigned i = 0; i < n; ++i) {
      rpo_num[rpo[i]] = i;
      idom[i] = UINT_MAX;
   }
   idom[0] = 0;

   for (bool changed = true; changed; ) {
      changed = false;
      for (unsigned i = 1; i < n; ++i) {
         unsigned b_idx = rpo[i], new_idom = UINT_MAX;
         const struct agx_apple9_block *b = blocks[b_idx];
         for (unsigned p = 0; p < b->num_cfg_preds; ++p) {
            unsigned p_idx = b->cfg_preds[p]->cfg_index;
            if (idom[p_idx] == UINT_MAX)
               continue;
            new_idom = new_idom == UINT_MAX
                          ? p_idx
                          : dom_intersect(idom, rpo_num, p_idx, new_idom);
         }
         assert(new_idom != UINT_MAX);
         if (idom[b_idx] != new_idom) {
            idom[b_idx] = new_idom;
            changed = true;
         }
      }
   }
   return true;
}

static bool
dominates(const unsigned *idom, unsigned dom, unsigned node)
{
   while (node != dom) {
      if (node == 0)
         return false;
      node = idom[node];
   }
   return true;
}

static bool
check_ssa_use(const struct agx_apple9_vir_program *program,
              struct agx_apple9_block *const *blocks, const unsigned *idom,
              const unsigned *def_block, const int *def_pos,
              const uint8_t *def_state, unsigned use_bi, int use_pos,
              unsigned dom_bi, uint32_t v, unsigned src_idx, bool is_phi,
              struct apple9_ra_validate_error *err)
{
   unsigned blk_idx = blocks[use_bi]->index;
   const char *tag = is_phi ? "VIR_PHI src" : "src";
   if (v >= program->value_count)
      return fail_err(err, blk_idx, (unsigned)use_pos,
                      "%s[%u] = v%u out of range (value_count=%u)",
                      tag, src_idx, v, program->value_count);
   if (!def_state[v])
      return fail_err(err, blk_idx, (unsigned)use_pos,
                      "%s[%u] uses undefined value v%u", tag, src_idx, v);
   if (!is_phi && def_block[v] == use_bi) {
      if (def_pos[v] >= use_pos)
         return fail_err(err, blk_idx, (unsigned)use_pos,
                         "dominance violation: src[%u]=v%u used at %d before/at def %d in block %u",
                         src_idx, v, use_pos, def_pos[v], blk_idx);
   } else if (!dominates(idom, def_block[v], dom_bi)) {
      return fail_err(err, blk_idx, (unsigned)use_pos,
                      "dominance violation: %s[%u]=v%u defined in block %u does not dominate block %u",
                      tag, src_idx, v, blocks[def_block[v]]->index,
                      blocks[dom_bi]->index);
   }
   return true;
}

static bool
validate_ssa_inner(void *mem_ctx, const struct agx_apple9_vir_program *program,
                   struct apple9_ra_validate_error *err)
{
   struct agx_apple9_block **blocks = NULL;
   unsigned num_blocks = 0;
   if (!validate_logical_cfg(program, mem_ctx, &blocks, &num_blocks, err))
      return false;
   if (num_blocks == 0)
      return true;

   unsigned vcount = MAX2(program->value_count, 1u);
   if (vcount > (SIZE_MAX / 2) / sizeof(struct agx_apple9_vir_instr *) ||
       num_blocks > (SIZE_MAX / 2) / sizeof(unsigned))
      return fail_oom(err, UINT_MAX, "OOM in SSA validator");
   unsigned *def_block = ralloc_array(mem_ctx, unsigned, vcount);
   int *def_pos = ralloc_array(mem_ctx, int, vcount);
   const struct agx_apple9_vir_instr **def_instr =
      rzalloc_array(mem_ctx, const struct agx_apple9_vir_instr *, vcount);
   uint8_t *def_state = rzalloc_array(mem_ctx, uint8_t, vcount);
   unsigned *idom = ralloc_array(mem_ctx, unsigned, num_blocks);
   if (!def_block || !def_pos || !def_instr || !def_state || !idom)
      return fail_oom(err, UINT_MAX, "OOM in SSA validator");

   /* Pass 1: block form, PHI/COLLECT/SPLIT contracts, and single-def SSA. */
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *b = blocks[bi];
      bool seen_non_phi = false;
      unsigned pos = 0;

      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
           ins; ins = agx_apple9_instr_next(ins), ++pos) {
         unsigned comps = vir_dest_comps(ins);
         if (ins->op == AGX_APPLE9_VIR_PHI) {
            unsigned nr = agx_apple9_vir_nr_srcs(ins);
            if (seen_non_phi || b->num_cfg_preds == 0 ||
                nr != b->num_cfg_preds || comps != 1)
               return fail_err(err, b->index, pos,
                               "invalid VIR_PHI (v%u) in block %u (after_non_phi=%u arity=%u preds=%u comps=%u)",
                               ins->dst.value, b->index, seen_non_phi, nr,
                               b->num_cfg_preds, comps);
         } else if (!agx_apple9_is_block_entry_prefix(ins)) {
            seen_non_phi = true;
         }

         if (ins->op != AGX_APPLE9_VIR_PHI &&
             ins->op != AGX_APPLE9_VIR_ABI_RETURN &&
             ins->nr_srcs > AGX_APPLE9_MAX_VIR_SRCS)
            return fail_err(err, b->index, pos,
                            "instruction has nr_srcs=%u > max %u",
                            ins->nr_srcs, AGX_APPLE9_MAX_VIR_SRCS);
         if (ins->op == AGX_APPLE9_VIR_COLLECT &&
             (comps < 2 || comps > 8 || ins->nr_srcs != comps))
            return fail_err(err, b->index, pos,
                            "VIR_COLLECT arity mismatch: comps=%u nr_srcs=%u",
                            comps, ins->nr_srcs);
         if (ins->op == AGX_APPLE9_VIR_SPLIT &&
             (comps < 1 || comps > 8 || ins->nr_srcs != 1 ||
              !a9_src_is_ssa(a9_src_at(ins, 0))))
            return fail_err(err, b->index, pos,
                            "VIR_SPLIT contract violation: comps=%u nr_srcs=%u",
                            comps, ins->nr_srcs);
         if (is_phys_op(ins) || comps == 0)
            continue;

         if (ins->dst.value >= program->value_count ||
             comps > program->value_count - ins->dst.value)
            return fail_err(err, b->index, pos,
                            "dest v%u..v%u out of range (value_count=%u)",
                            ins->dst.value, ins->dst.value + comps - 1,
                            program->value_count);
         for (unsigned c = 0; c < comps; ++c) {
            if (is_split_dead_lane(ins, c))
               continue;
            uint32_t v = ins->dst.value + c;
            if (def_state[v])
               return fail_err(err, b->index, pos,
                               "SSA violation: value v%u defined more than once", v);
            def_state[v] = 1;
            def_block[v] = bi;
            def_pos[v] = (int)pos;
            def_instr[v] = ins;
         }
      }
   }

   if (!compute_dominators(mem_ctx, blocks, num_blocks, idom))
      return fail_oom(err, UINT_MAX, "OOM computing dominators");

   /* Pass 2: source bounds, strict dominance of defs over uses, SPLIT arity. */
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *b = blocks[bi];
      unsigned pos = 0;

      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
           ins; ins = agx_apple9_instr_next(ins), ++pos) {
         if (is_phys_op(ins))
            continue;
         if (ins->op == AGX_APPLE9_VIR_PHI) {
            for (unsigned p = 0; p < b->num_cfg_preds; ++p) {
               if (!check_ssa_use(program, blocks, idom, def_block, def_pos,
                                  def_state, bi, (int)pos,
                                  b->cfg_preds[p]->cfg_index,
                                  agx_apple9_vir_src(ins, p), p, true, err))
                  return false;
            }
            continue;
         }
         for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(ins); ++s) {
            struct a9_src src = a9_src_at(ins, s);
            if (a9_src_is_ssa(src) &&
                !check_ssa_use(program, blocks, idom, def_block, def_pos,
                               def_state, bi, (int)pos, bi, src.value, s,
                               false, err))
               return false;
         }
         if (ins->op == AGX_APPLE9_VIR_SPLIT) {
            uint32_t s0 = agx_apple9_vir_src(ins, 0);
            unsigned comps = vir_dest_comps(ins);
            const struct agx_apple9_vir_instr *src_def = def_instr[s0];
            if (!src_def || !a9_dst_is_ssa(src_def->dst) ||
                src_def->dst.value != s0 || vir_dest_comps(src_def) != comps)
               return fail_err(err, b->index, pos,
                               "VIR_SPLIT arity mismatch: comps=%u but src v%u defines %u",
                               comps, s0, src_def ? vir_dest_comps(src_def) : 0u);
         }
      }
   }
   return true;
}

bool
apple9_ra_validate_ssa(const struct agx_apple9_vir_program *program,
                       struct apple9_ra_validate_error *err)
{
   clear_err(err);
   void *mem_ctx = ralloc_context(NULL);
   if (!mem_ctx)
      return fail_oom(err, UINT_MAX, "OOM in SSA validator");
   bool ok = validate_ssa_inner(mem_ctx, program, err);
   ralloc_free(mem_ctx);
   return ok;
}

/* Compact 8-byte register/memory slot state: 768 B/block with 0 spills. */
enum slot_state { SLOT_UNDEF = 0, SLOT_SSA = 1, SLOT_CONST = 2 };

struct reg_slot {
   uint32_t value;
   uint8_t state;
   uint8_t pad[3];
};
static_assert(sizeof(struct reg_slot) == 8, "compact 8-byte reg_slot");

static inline bool
slot_equal(struct reg_slot a, struct reg_slot b)
{
   return a.state == b.state && (a.state == SLOT_UNDEF || a.value == b.value);
}

static inline const char *
slot_state_name(uint8_t state)
{
   return state == SLOT_SSA ? "other SSA" : state == SLOT_CONST ? "const" : "undef";
}

static inline struct reg_slot *
mem_slot_ptr(struct reg_slot *base, unsigned m)
{
   return &base[AGX_MAX_HALF_REGISTER_COUNT + m];
}

static inline void
write_loc_slot(struct reg_slot *base, struct apple9_ra_loc loc,
               struct reg_slot val)
{
   if (loc.kind == APPLE9_RA_LOC_GPR) {
      base[loc.value * 2u] = val;
      base[loc.value * 2u + 1u] = val;
   } else if (loc.kind == APPLE9_RA_LOC_HREG) {
      base[loc.value] = val;
   } else if (loc.kind == APPLE9_RA_LOC_MEM) {
      *mem_slot_ptr(base, loc.value) = val;
   }
}

static inline bool
loc_hreg_range(struct apple9_ra_loc loc, unsigned comps,
               unsigned *lo_out, unsigned *hi_out)
{
   if (loc.kind == APPLE9_RA_LOC_GPR) {
      *lo_out = loc.value * 2u;
      *hi_out = (loc.value + comps) * 2u;
      return true;
   }
   if (loc.kind == APPLE9_RA_LOC_HREG) {
      *lo_out = loc.value;
      *hi_out = loc.value + 1u;
      return true;
   }
   return false;
}

struct validate_ctx {
   const struct agx_apple9_vir_program *program;
   const struct apple9_ra_assignment *assign;
   const BITSET_WORD *pub_ssa;
   unsigned max_gprs;
   unsigned reserved_low_gprs;
   unsigned mem_slots;
   struct apple9_ra_validate_error *err;
};

static bool
get_val_loc(const struct validate_ctx *vctx, uint32_t v,
            struct apple9_ra_loc *out)
{
   if (v >= vctx->program->value_count || !vctx->assign)
      return false;
   const struct apple9_ra_assignment *a = vctx->assign;
   if (a->is_mem && BITSET_TEST(a->is_mem, v)) {
      if (!a->mem_slot || a->mem_slot[v] >= vctx->mem_slots ||
          a->mem_slot[v] >= APPLE9_RA_MAX_SPILL_SLOTS)
         return false;
      *out = apple9_ra_loc_mem(a->mem_slot[v]);
      return true;
   }
   if (a->half_reg) {
      uint8_t h = a->half_reg[v];
      unsigned r = a9_hreg_gpr(h);
      if (r >= vctx->max_gprs || r < vctx->reserved_low_gprs)
         return false;
      if (a->is_half && BITSET_TEST(a->is_half, v)) {
         *out = apple9_ra_loc_hreg(h);
         return true;
      }
      if (h & 1u)
         return false;
      *out = apple9_ra_loc_gpr(r);
      return true;
   }
   if (!a->gpr || a->gpr[v] >= vctx->max_gprs ||
       a->gpr[v] < vctx->reserved_low_gprs)
      return false;
   *out = apple9_ra_loc_gpr(a->gpr[v]);
   return true;
}

static bool
validate_operand_loc(const struct validate_ctx *vctx,
                     const struct agx_apple9_vir_instr *ins, bool is_src,
                     unsigned src_base, uint32_t base_val, unsigned width,
                     unsigned align, unsigned max_gpr, bool allow_mem,
                     unsigned block_idx, unsigned pos, const char *label)
{
   struct apple9_ra_loc loc;
   if (!get_val_loc(vctx, base_val, &loc))
      return fail_err(vctx->err, block_idx, pos,
                      "%s v%u has invalid/out-of-range assignment", label, base_val);
   if (loc.kind == APPLE9_RA_LOC_MEM) {
      if (!allow_mem)
         return fail_err(vctx->err, block_idx, pos,
                         "%s v%u cannot access MEM slot m%u directly",
                         label, base_val, loc.value);
      return true;
   }
   const unsigned op_bound =
      max_gpr ? MIN2(vctx->max_gprs, max_gpr + 1u) : vctx->max_gprs;
   if (loc.kind == APPLE9_RA_LOC_HREG) {
      if (width != 1)
         return fail_err(vctx->err, block_idx, pos,
                         "%s multi-word tuple (width %u) cannot use 16-bit half-reg r%u%c",
                         label, width, a9_hreg_gpr(loc.value),
                         a9_hreg_hi(loc.value) ? 'h' : 'l');
      unsigned r = a9_hreg_gpr(loc.value);
      if (r < vctx->reserved_low_gprs || r >= op_bound)
         return fail_err(vctx->err, block_idx, pos,
                         "%s half-reg r%u%c violates GPR range [r%u..r%u]",
                         label, r, a9_hreg_hi(loc.value) ? 'h' : 'l',
                         vctx->reserved_low_gprs, op_bound ? op_bound - 1u : 0u);
      return true;
   }
   if (loc.value < vctx->reserved_low_gprs || loc.value + width > op_bound)
      return fail_err(vctx->err, block_idx, pos,
                      "%s tuple (width %u) at r%u violates GPR range [r%u..r%u]",
                      label, width, loc.value, vctx->reserved_low_gprs,
                      op_bound ? op_bound - 1u : 0u);
   if (align > 1u && (loc.value % align) != 0u)
      return fail_err(vctx->err, block_idx, pos,
                      "%s tuple (width %u, align %u) at r%u is misaligned",
                      label, width, align, loc.value);
   for (unsigned c = 1; c < width; ++c) {
      uint32_t lv = is_src ? agx_apple9_vir_src(ins, src_base + c) : (base_val + c);
      struct apple9_ra_loc lane;
      if (!get_val_loc(vctx, lv, &lane) || lane.kind != APPLE9_RA_LOC_GPR ||
          lane.value != loc.value + c)
         return fail_err(vctx->err, block_idx, pos,
                         "%s lane +%u (v%u) is not contiguous (expected r%u)",
                         label, c, lv, loc.value + c);
   }
   return true;
}

static bool
validate_encoding_constraints(const struct validate_ctx *vctx,
                              const struct agx_apple9_vir_instr *ins,
                              unsigned block_idx, unsigned pos)
{
   if (agx_apple9_vir_is_pseudo(ins)) {
      if (ins->op == AGX_APPLE9_VIR_COLLECT && a9_dst_is_ssa(ins->dst) &&
          !is_pub_ssa(vctx->program, vctx->pub_ssa, ins->dst.value))
         return validate_operand_loc(vctx, ins, false, 0, ins->dst.value,
                                     vir_dest_comps(ins), 1, 0, false,
                                     block_idx, pos, "VIR_COLLECT dest");
      return true;
   }

   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info(ins->op);
   if (!info)
      return fail_err(vctx->err, block_idx, pos, "invalid VIR opcode %u", ins->op);

   const bool allow_mem =
      ins->op == AGX_APPLE9_VIR_MOV || ins->op == AGX_APPLE9_VIR_PHI;
   unsigned comps = vir_dest_comps(ins);
   struct apple9_ra_operand_group dg =
      apple9_ra_dest_group_arch(vctx->program->arch, ins);
   if (comps > 0 && !is_pub_ssa(vctx->program, vctx->pub_ssa, ins->dst.value) &&
       !validate_operand_loc(vctx, ins, false, 0, ins->dst.value, comps,
                             dg.align, dg.max_gpr, allow_mem, block_idx, pos,
                             info->name))
      return false;

   for (unsigned s = 0; s < ins->nr_srcs; ) {
      struct apple9_ra_operand_group sg =
         apple9_ra_source_group_arch(vctx->program->arch, ins, s);
      unsigned width = sg.width;
      if (s + width > ins->nr_srcs)
         return fail_err(vctx->err, block_idx, pos,
                         "encoding %s src[%u] width %u exceeds nr_srcs %u",
                         info->name, s, width, ins->nr_srcs);
      struct a9_src src = a9_src_at(ins, s);
      if (a9_src_is_ssa(src) &&
          !is_pub_ssa(vctx->program, vctx->pub_ssa, src.value) &&
          !validate_operand_loc(vctx, ins, true, s, src.value, width,
                                sg.align, sg.max_gpr, allow_mem, block_idx,
                                pos, info->name))
         return false;
      s += width;
   }

   if (dg.tie_src >= 0 && comps > 0 && a9_dst_is_ssa(ins->dst)) {
      unsigned ts = (unsigned)dg.tie_src;
      if (ts + comps > ins->nr_srcs)
         return fail_err(vctx->err, block_idx, pos,
                         "encoding %s tied src %u + width %u exceeds nr_srcs %u",
                         info->name, ts, comps, ins->nr_srcs);
      struct apple9_ra_loc dloc, sloc;
      if (!get_val_loc(vctx, ins->dst.value, &dloc) ||
          !get_val_loc(vctx, agx_apple9_vir_src(ins, ts), &sloc) ||
          dloc.kind != APPLE9_RA_LOC_GPR || sloc.kind != APPLE9_RA_LOC_GPR ||
          dloc.value != sloc.value)
         return fail_err(vctx->err, block_idx, pos,
                         "encoding %s tied dest r%u does not match src[%u] r%u",
                         info->name, dloc.value, ts, sloc.value);
   }
   return true;
}

static bool
check_ssa_slot(const struct validate_ctx *vctx, struct reg_slot *cur,
               uint32_t sv, unsigned block_idx, unsigned pos, const char *what)
{
   if (is_pub_ssa(vctx->program, vctx->pub_ssa, sv))
      return true;
   struct apple9_ra_loc sloc;
   if (!get_val_loc(vctx, sv, &sloc))
      return fail_err(vctx->err, block_idx, pos,
                      "%s v%u has invalid assignment", what, sv);
   if (sloc.kind == APPLE9_RA_LOC_GPR) {
      struct reg_slot lo = cur[sloc.value * 2u];
      struct reg_slot hi = cur[sloc.value * 2u + 1u];
      if (lo.state != SLOT_SSA || lo.value != sv)
         return fail_err(vctx->err, block_idx, pos,
                         "clobbered value: %s v%u expected in r%ul, found %s (v%u)",
                         what, sv, sloc.value, slot_state_name(lo.state), lo.value);
      if (hi.state != SLOT_SSA || hi.value != sv)
         return fail_err(vctx->err, block_idx, pos,
                         "clobbered value: %s v%u expected in r%uh, found %s (v%u)",
                         what, sv, sloc.value, slot_state_name(hi.state), hi.value);
      return true;
   }
   if (sloc.kind == APPLE9_RA_LOC_HREG) {
      struct reg_slot actual = cur[sloc.value];
      if (actual.state != SLOT_SSA || actual.value != sv)
         return fail_err(vctx->err, block_idx, pos,
                         "clobbered value: %s v%u expected in r%u%c, found %s (v%u)",
                         what, sv, a9_hreg_gpr(sloc.value),
                         a9_hreg_hi(sloc.value) ? 'h' : 'l',
                         slot_state_name(actual.state), actual.value);
      return true;
   }
   struct reg_slot actual = *mem_slot_ptr(cur, sloc.value);
   if (actual.state != SLOT_SSA || actual.value != sv)
      return fail_err(vctx->err, block_idx, pos,
                      "clobbered value: %s v%u expected in m%u, found %s (v%u)",
                      what, sv, sloc.value, slot_state_name(actual.state),
                      actual.value);
   return true;
}

static bool
step_phys_op(const struct validate_ctx *vctx, const struct agx_apple9_vir_instr *ins,
             struct reg_slot *cur, bool check_errors, unsigned block_idx, unsigned pos)
{
   struct apple9_ra_validate_error *err = check_errors ? vctx->err : NULL;
   struct a9_src s0 = ins->nr_srcs ? a9_src_at(ins, 0) : a9_src_none();
   const unsigned lo = vctx->reserved_low_gprs, hi = vctx->max_gprs;
   switch (ins->op) {
   case AGX_APPLE9_VIR_MOV:
      if (ins->dst.value < lo || ins->dst.value >= hi ||
          s0.value < lo || s0.value >= hi)
         return fail_err(err, block_idx, pos,
                         "physical VIR_MOV out of GPR range (r%u <- r%u)",
                         ins->dst.value, s0.value);
      if (ins->dst.half != s0.half)
         return fail_err(err, block_idx, pos,
                         "physical VIR_MOV width mismatch (dst.half=%u src.half=%u)",
                         ins->dst.half, s0.half);
      if (ins->dst.half) {
         cur[a9_hreg(ins->dst.value, ins->dst.hi)] =
            cur[a9_hreg(s0.value, s0.hi)];
      } else {
         cur[ins->dst.value * 2u] = cur[s0.value * 2u];
         cur[ins->dst.value * 2u + 1u] = cur[s0.value * 2u + 1u];
      }
      return true;
   case AGX_APPLE9_VIR_SWAP: {
      struct a9_src s1 = ins->nr_srcs >= 2 ? a9_src_at(ins, 1) : a9_src_none();
      if (s0.value < lo || s0.value >= hi || s1.value < lo || s1.value >= hi)
         return fail_err(err, block_idx, pos, "VIR_SWAP operand out of GPR range");
      if (s0.half != s1.half)
         return fail_err(err, block_idx, pos,
                         "VIR_SWAP width mismatch (src0.half=%u src1.half=%u)",
                         s0.half, s1.half);
      if (s0.half) {
         unsigned h0 = a9_hreg(s0.value, s0.hi);
         unsigned h1 = a9_hreg(s1.value, s1.hi);
         struct reg_slot tmp = cur[h0];
         cur[h0] = cur[h1];
         cur[h1] = tmp;
      } else {
         for (unsigned h_bit = 0; h_bit < 2; ++h_bit) {
            struct reg_slot tmp = cur[s0.value * 2u + h_bit];
            cur[s0.value * 2u + h_bit] = cur[s1.value * 2u + h_bit];
            cur[s1.value * 2u + h_bit] = tmp;
         }
      }
      return true;
   }
   case AGX_APPLE9_VIR_IMM:
      if (ins->dst.value < lo || ins->dst.value >= hi)
         return fail_err(err, block_idx, pos,
                         "physical VIR_IMM dest r%u out of GPR range", ins->dst.value);
      if (ins->dst.half) {
         cur[a9_hreg(ins->dst.value, ins->dst.hi)] =
            (struct reg_slot){ .value = ins->immediate, .state = SLOT_CONST };
      } else {
         struct reg_slot c = { .value = ins->immediate, .state = SLOT_CONST };
         cur[ins->dst.value * 2u] = c;
         cur[ins->dst.value * 2u + 1u] = c;
      }
      return true;
   case AGX_APPLE9_VIR_SPILL_LOAD:
      if (ins->dst.value < lo || ins->dst.value >= hi || ins->immediate >= vctx->mem_slots)
         return fail_err(err, block_idx, pos,
                         "VIR_SPILL_LOAD out of bounds (r%u <- m%u, max_mem=%u)",
                         ins->dst.value, ins->immediate, vctx->mem_slots);
      if (ins->dst.half) {
         cur[a9_hreg(ins->dst.value, ins->dst.hi)] =
            *mem_slot_ptr(cur, ins->immediate);
      } else {
         struct reg_slot v = *mem_slot_ptr(cur, ins->immediate);
         cur[ins->dst.value * 2u] = v;
         cur[ins->dst.value * 2u + 1u] = v;
      }
      return true;
   case AGX_APPLE9_VIR_SPILL_STORE:
      if (s0.value < lo || s0.value >= hi || ins->immediate >= vctx->mem_slots)
         return fail_err(err, block_idx, pos,
                         "VIR_SPILL_STORE out of bounds (m%u <- r%u, max_mem=%u)",
                         ins->immediate, s0.value, vctx->mem_slots);
      if (s0.half) {
         *mem_slot_ptr(cur, ins->immediate) = cur[a9_hreg(s0.value, s0.hi)];
      } else {
         struct reg_slot lo_slot = cur[s0.value * 2u];
         struct reg_slot hi_slot = cur[s0.value * 2u + 1u];
         *mem_slot_ptr(cur, ins->immediate) =
            slot_equal(lo_slot, hi_slot) ? lo_slot : (struct reg_slot){ 0 };
      }
      return true;
   default:
      return true;
   }
}

static inline void
live_hreg_delta(const struct validate_ctx *vctx, BITSET_WORD *live_scratch,
                uint16_t hreg_live_count[AGX_MAX_HALF_REGISTER_COUNT],
                uint32_t v, bool add)
{
   if (v >= vctx->program->value_count)
      return;
   bool was = BITSET_TEST(live_scratch, v);
   if (was == add)
      return;
   if (add)
      BITSET_SET(live_scratch, v);
   else
      BITSET_CLEAR(live_scratch, v);
   if (is_pub_ssa(vctx->program, vctx->pub_ssa, v))
      return;
   struct apple9_ra_loc loc;
   if (!get_val_loc(vctx, v, &loc))
      return;
   int d = add ? 1 : -1;
   if (loc.kind == APPLE9_RA_LOC_GPR) {
      hreg_live_count[loc.value * 2u] =
         (uint16_t)(hreg_live_count[loc.value * 2u] + d);
      hreg_live_count[loc.value * 2u + 1u] =
         (uint16_t)(hreg_live_count[loc.value * 2u + 1u] + d);
   } else if (loc.kind == APPLE9_RA_LOC_HREG) {
      hreg_live_count[loc.value] = (uint16_t)(hreg_live_count[loc.value] + d);
   }
}

static bool
step_block_regfile(const struct validate_ctx *vctx, struct agx_apple9_block *b,
                   struct reg_slot *cur, bool check_errors,
                   const BITSET_WORD *block_live_out, unsigned live_words,
                   BITSET_WORD *live_scratch)
{
   static_assert(AGX_APPLE9_MAX_VIR_SRCS <= 16,
                 "per-instruction source live-after mask fits in uint16_t");

   const struct agx_apple9_vir_program *program = vctx->program;
   const BITSET_WORD *pub_ssa = vctx->pub_ssa;
   unsigned nr_insns = 0;
   if (check_errors) {
      agx_apple9_foreach_instr_in_block(b, ins)
         ++nr_insns;
   }

   uint16_t stack_live[256];
   uint16_t stack_sib_live[256];
   uint16_t *src_live_after = NULL;
   uint16_t *src_sib_live_after = NULL;
   if (check_errors && nr_insns > 0) {
      src_live_after = nr_insns <= ARRAY_SIZE(stack_live)
                          ? stack_live
                          : malloc(nr_insns * sizeof(*src_live_after));
      src_sib_live_after = nr_insns <= ARRAY_SIZE(stack_sib_live)
                              ? stack_sib_live
                              : malloc(nr_insns * sizeof(*src_sib_live_after));
      if (!src_live_after || !src_sib_live_after) {
         if (src_live_after && src_live_after != stack_live)
            free(src_live_after);
         if (src_sib_live_after && src_sib_live_after != stack_sib_live)
            free(src_sib_live_after);
         return fail_oom(vctx->err, b->index, "OOM allocating live_after mask");
      }

      memset(live_scratch, 0, live_words * sizeof(BITSET_WORD));
      uint16_t hreg_live_count[AGX_MAX_HALF_REGISTER_COUNT] = {0};
      unsigned v;
      BITSET_FOREACH_SET(v, block_live_out, program->value_count)
         live_hreg_delta(vctx, live_scratch, hreg_live_count, v, true);

      unsigned idx = nr_insns;
      for (struct agx_apple9_vir_instr *ins = agx_apple9_block_last_instr(b);
           ins; ins = agx_apple9_instr_prev(ins)) {
         --idx;
         src_live_after[idx] = 0;
         src_sib_live_after[idx] = 0;
         if (ins->op == AGX_APPLE9_VIR_PHI || is_phys_op(ins))
            continue;

         uint16_t mask = 0;
         uint16_t sib_mask = 0;
         unsigned nr_inline = MIN2((unsigned)ins->nr_srcs, AGX_APPLE9_MAX_VIR_SRCS);
         for (unsigned s = 0; s < nr_inline; ++s) {
            struct a9_src src = a9_src_at(ins, s);
            if (!a9_src_is_ssa(src) || src.value >= program->value_count)
               continue;
            if (BITSET_TEST(live_scratch, src.value))
               mask |= (uint16_t)(1u << s);
            if (src.kill && !is_pub_ssa(program, pub_ssa, src.value)) {
               struct apple9_ra_loc sloc;
               if (get_val_loc(vctx, src.value, &sloc) &&
                   sloc.kind == APPLE9_RA_LOC_HREG &&
                   hreg_live_count[sloc.value ^ 1u] > 0)
                  sib_mask |= (uint16_t)(1u << s);
            }
         }
         src_live_after[idx] = mask;
         src_sib_live_after[idx] = sib_mask;

         unsigned comps = vir_dest_comps(ins);
         for (unsigned c = 0; c < comps; ++c) {
            if (!is_split_dead_lane(ins, c) && ins->dst.value + c < program->value_count)
               live_hreg_delta(vctx, live_scratch, hreg_live_count,
                               ins->dst.value + c, false);
         }
         if (ins->op == AGX_APPLE9_VIR_SPLIT) {
            for (unsigned c = 0; c < comps; ++c) {
               uint32_t sv = vir_split_src_lane(ins, c);
               if (!is_split_dead_lane(ins, c) && sv < program->value_count &&
                   !is_pub_ssa(program, pub_ssa, sv))
                  live_hreg_delta(vctx, live_scratch, hreg_live_count, sv, true);
            }
         } else {
            for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(ins); ++s) {
               uint32_t sv = agx_apple9_vir_src(ins, s);
               if (sv < program->value_count && !is_pub_ssa(program, pub_ssa, sv))
                  live_hreg_delta(vctx, live_scratch, hreg_live_count, sv, true);
            }
         }
      }
   }

   bool ok = false;
   unsigned pos = 0;
   for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b); ins;
        ins = agx_apple9_instr_next(ins), ++pos) {
      if (is_phys_op(ins)) {
         if (!step_phys_op(vctx, ins, cur, check_errors, b->index, pos))
            goto out;
         continue;
      }

      if (ins->op == AGX_APPLE9_VIR_PHI) {
         if (ins->dst.kind != A9_LOC_NONE &&
             !is_pub_ssa(program, pub_ssa, ins->dst.value)) {
            unsigned comps = MAX2((unsigned)ins->dst.comps, 1u);
            for (unsigned c = 0; c < comps; ++c) {
               struct apple9_ra_loc dloc;
               uint32_t dv = ins->dst.value + c;
               if (!get_val_loc(vctx, dv, &dloc)) {
                  fail_err(check_errors ? vctx->err : NULL, b->index, pos,
                           "VIR_PHI dest v%u has invalid assignment", dv);
                  goto out;
               }
               write_loc_slot(cur, dloc, (struct reg_slot){ .value = dv, .state = SLOT_SSA });
            }
         }
         continue;
      }

      const uint16_t live_after_mask = src_live_after ? src_live_after[pos] : 0;
      const uint16_t sib_live_after_mask =
         src_sib_live_after ? src_sib_live_after[pos] : 0;
      const unsigned comps = vir_dest_comps(ins);

      if (check_errors) {
         if (!validate_encoding_constraints(vctx, ins, b->index, pos))
            goto out;

         unsigned nr_inline = MIN2(agx_apple9_vir_nr_srcs(ins), AGX_APPLE9_MAX_VIR_SRCS);
         for (unsigned s = 0; s < nr_inline; ++s) {
            struct a9_src src = a9_src_at(ins, s);
            if (src.kill && a9_src_is_ssa(src) &&
                !is_pub_ssa(program, pub_ssa, src.value)) {
               if (live_after_mask & (1u << s)) {
                  fail_err(vctx->err, b->index, pos,
                           "bad kill_mask: src[%u] v%u still live after instruction",
                           s, src.value);
                  goto out;
               }
               if (!agx_apple9_vir_is_pseudo(ins) &&
                   (sib_live_after_mask & (1u << s))) {
                  struct apple9_ra_loc sloc;
                  get_val_loc(vctx, src.value, &sloc);
                  fail_err(vctx->err, b->index, pos,
                           "unsafe .discard: src[%u] v%u kills r%u%c while sibling half r%u%c is live",
                           s, src.value, a9_hreg_gpr(sloc.value),
                           a9_hreg_hi(sloc.value) ? 'h' : 'l',
                           a9_hreg_gpr(sloc.value ^ 1u),
                           a9_hreg_hi(sloc.value ^ 1u) ? 'h' : 'l');
                  goto out;
               }
            }
         }

         if (ins->op == AGX_APPLE9_VIR_SPLIT) {
            for (unsigned c = 0; c < comps; ++c) {
               if (!is_split_dead_lane(ins, c) &&
                   !check_ssa_slot(vctx, cur, vir_split_src_lane(ins, c),
                                   b->index, pos, "VIR_SPLIT src"))
                  goto out;
            }
         } else if (ins->op == AGX_APPLE9_VIR_MOV && ins->dst.comps > 1 &&
                    ins->nr_srcs == 1) {
            uint32_t s0 = agx_apple9_vir_src(ins, 0);
            for (unsigned c = 0; c < ins->dst.comps; ++c) {
               if (!check_ssa_slot(vctx, cur, s0 + c, b->index, pos, "VIR_MOV src"))
                  goto out;
            }
         } else {
            for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(ins); ++s) {
               struct a9_src src = a9_src_at(ins, s);
               if (a9_src_is_ssa(src) &&
                   !check_ssa_slot(vctx, cur, src.value, b->index, pos, "src"))
                  goto out;
            }
         }
      }

      /* Check AGX_APPLE9_OPERAND_CLOBBER legality and invalidate clobbered slots. */
      for (unsigned s = 0; s < ins->nr_srcs; ) {
         struct apple9_ra_operand_group sg =
            apple9_ra_source_group_arch(program->arch, ins, s);
         if (sg.clobber) {
            for (unsigned c = 0; c < sg.width && s + c < ins->nr_srcs; ++c) {
               struct a9_src src = a9_src_at(ins, s + c);
               if (!a9_src_is_ssa(src) || is_pub_ssa(program, pub_ssa, src.value))
                  continue;
               if (check_errors && s + c < AGX_APPLE9_MAX_VIR_SRCS &&
                   (live_after_mask & (1u << (s + c)))) {
                  fail_err(vctx->err, b->index, pos,
                           "clobbered operand src[%u] v%u still live after instruction",
                           s + c, src.value);
                  goto out;
               }
               struct apple9_ra_loc sloc;
               if (get_val_loc(vctx, src.value, &sloc))
                  write_loc_slot(cur, sloc, (struct reg_slot){ 0 });
            }
         }
         s += sg.width;
      }

      /* Check reuse_killed & tied-operand legality when destination overlaps a source. */
      if (check_errors && comps > 0 && !agx_apple9_vir_is_pseudo(ins) &&
          !is_pub_ssa(program, pub_ssa, ins->dst.value)) {
         struct apple9_ra_loc dloc;
         unsigned d_lo = 0, d_hi = 0;
         if (get_val_loc(vctx, ins->dst.value, &dloc) &&
             loc_hreg_range(dloc, comps, &d_lo, &d_hi)) {
            struct apple9_ra_operand_group dg =
               apple9_ra_dest_group_arch(program->arch, ins);
            bool reuse_ok = agx_apple9_vir_opcode_info(ins->op) && dg.reuse_killed;
            for (unsigned s = 0; s < ins->nr_srcs; ++s) {
               struct a9_src src = a9_src_at(ins, s);
               struct apple9_ra_loc sloc;
               unsigned s_lo = 0, s_hi = 0;
               if (!a9_src_is_ssa(src) || is_pub_ssa(program, pub_ssa, src.value) ||
                   !get_val_loc(vctx, src.value, &sloc) ||
                   !loc_hreg_range(sloc, 1u, &s_lo, &s_hi) ||
                   s_hi <= d_lo || s_lo >= d_hi)
                  continue;
               bool is_tied_src = dg.tie_src >= 0 && s >= (unsigned)dg.tie_src &&
                                  s < (unsigned)dg.tie_src + comps;
               if ((!reuse_ok && !is_tied_src) || src.retain) {
                  fail_err(vctx->err, b->index, pos,
                           "illegal reuse_killed: dest r%u overlaps %s src[%u] r%u",
                           a9_hreg_gpr(d_lo), src.retain ? "retained" : "forbidden",
                           s, a9_hreg_gpr(s_lo));
                  goto out;
               }
               if (s < AGX_APPLE9_MAX_VIR_SRCS && (live_after_mask & (1u << s))) {
                  fail_err(vctx->err, b->index, pos,
                           "clobbered live GPR: dest v%u (r%u) overwrites live src[%u] v%u",
                           ins->dst.value, a9_hreg_gpr(d_lo), s, src.value);
                  goto out;
               }
            }
         }
      }

      for (unsigned c = 0; c < comps; ++c) {
         uint32_t dv = ins->dst.value + c;
         if (is_split_dead_lane(ins, c) || is_pub_ssa(program, pub_ssa, dv))
            continue;
         struct apple9_ra_loc dloc;
         if (!get_val_loc(vctx, dv, &dloc)) {
            fail_err(check_errors ? vctx->err : NULL, b->index, pos,
                     "dest v%u has invalid assignment", dv);
            goto out;
         }
         write_loc_slot(cur, dloc, (struct reg_slot){ .value = dv, .state = SLOT_SSA });
      }
   }

   ok = true;
out:
   if (src_live_after != stack_live)
      free(src_live_after);
   if (src_sib_live_after != stack_sib_live)
      free(src_sib_live_after);
   return ok;
}

static bool
check_mem_slot_bound(const struct apple9_ra_assignment *assign, unsigned slot,
                     unsigned block_idx, unsigned pos, const char *what,
                     unsigned *mem_slots, struct apple9_ra_validate_error *err)
{
   unsigned limit = assign && assign->max_mem_slots
                       ? MIN2(assign->max_mem_slots, APPLE9_RA_MAX_SPILL_SLOTS)
                       : APPLE9_RA_MAX_SPILL_SLOTS;
   if (slot >= limit)
      return fail_err(err, block_idx, pos, "%s slot m%u >= limit %u", what, slot, limit);
   *mem_slots = MAX2(*mem_slots, slot + 1u);
   return true;
}

static bool
phi_edge_const_matches(const struct validate_ctx *vctx, uint32_t expect_val,
                       uint32_t imm, bool is_half)
{
   if (expect_val >= vctx->program->value_count)
      return false;
   uint32_t mask = is_half ? 0xffffu : UINT32_MAX;
   if (vctx->assign && vctx->assign->is_imm &&
       BITSET_TEST(vctx->assign->is_imm, expect_val) &&
       (imm & mask) == (vctx->assign->imm_val[expect_val] & mask))
      return true;
   agx_apple9_foreach_instr_global(vctx->program, _b, def) {
      if (def->op == AGX_APPLE9_VIR_IMM && a9_dst_is_ssa(def->dst) &&
          def->dst.value == expect_val && def->dst.comps == 1)
         return (def->immediate & mask) == (imm & mask);
   }
   return false;
}

static bool
validate_post_ra_inner(void *mem_ctx,
                       const struct agx_apple9_vir_program *program,
                       const struct apple9_ra_assignment *assign,
                       struct apple9_ra_validate_error *err)
{
   struct agx_apple9_block **blocks = NULL;
   unsigned num_blocks = 0;
   if (!validate_logical_cfg(program, mem_ctx, &blocks, &num_blocks, err))
      return false;
   if (num_blocks == 0)
      return true;
   if ((!assign || (!assign->gpr && !assign->half_reg)) &&
       !(assign && assign->is_mem))
      return fail_err(err, UINT_MAX, UINT_MAX,
                      "no physical GPR assignment table (assign->gpr/half_reg is NULL)");

   if (assign && assign->max_mem_slots > APPLE9_RA_MAX_SPILL_SLOTS)
      return fail_err(err, UINT_MAX, UINT_MAX,
                      "assign->max_mem_slots %u > max %u",
                      assign->max_mem_slots, APPLE9_RA_MAX_SPILL_SLOTS);

   unsigned mem_slots = assign ? assign->max_mem_slots : 0u;
   if (assign && assign->is_mem) {
      if (!assign->mem_slot)
         return fail_err(err, UINT_MAX, UINT_MAX,
                         "assign->is_mem set but assign->mem_slot is NULL");
      for (unsigned v = 0; v < program->value_count; ++v) {
         if (BITSET_TEST(assign->is_mem, v) &&
             !(assign->is_imm && BITSET_TEST(assign->is_imm, v)) &&
             !check_mem_slot_bound(assign, assign->mem_slot[v], UINT_MAX,
                                   UINT_MAX, "value MEM", &mem_slots, err))
            return false;
      }
   }
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      unsigned idx = 0;
      agx_apple9_foreach_instr_in_block(blocks[bi], ins) {
         if ((ins->op == AGX_APPLE9_VIR_SPILL_LOAD ||
              ins->op == AGX_APPLE9_VIR_SPILL_STORE) &&
             !check_mem_slot_bound(assign, ins->immediate, blocks[bi]->index,
                                   idx, "spill instruction", &mem_slots, err))
            return false;
         ++idx;
      }
   }

   if (program->value_count > UINT32_MAX - BITSET_WORDBITS)
      return fail_oom(err, UINT_MAX, "OOM in post-RA validator");
   unsigned vcount = MAX2(program->value_count, 1u);
   unsigned live_words = BITSET_WORDS(vcount);
   unsigned total_slots = AGX_MAX_HALF_REGISTER_COUNT + mem_slots;
   if (live_words > (SIZE_MAX / 2) / sizeof(BITSET_WORD) ||
       num_blocks > (SIZE_MAX / 2) / sizeof(BITSET_WORD) / live_words ||
       num_blocks > (SIZE_MAX / 2) / sizeof(struct reg_slot) / total_slots)
      return fail_oom(err, UINT_MAX, "OOM in post-RA validator");
   const size_t live_table_bytes = (size_t)num_blocks * live_words * sizeof(BITSET_WORD);
   const size_t file_table_bytes = (size_t)num_blocks * total_slots * sizeof(struct reg_slot);

   BITSET_WORD *pub_ssa = rzalloc_array(mem_ctx, BITSET_WORD, live_words);
   BITSET_WORD *live_in = rzalloc_size(mem_ctx, live_table_bytes);
   BITSET_WORD *live_out = rzalloc_size(mem_ctx, live_table_bytes);
   BITSET_WORD *live_scratch = ralloc_array(mem_ctx, BITSET_WORD, live_words);
   struct reg_slot *entry_files = rzalloc_size(mem_ctx, file_table_bytes);
   struct reg_slot *exit_files = rzalloc_size(mem_ctx, file_table_bytes);
   struct reg_slot *cur = rzalloc_array(mem_ctx, struct reg_slot, total_slots);
   bool *visited = rzalloc_array(mem_ctx, bool, num_blocks);
   if (!pub_ssa || !live_in || !live_out || !live_scratch || !entry_files ||
       !exit_files || !cur || !visited)
      return fail_oom(err, UINT_MAX, "OOM in post-RA validator");

   agx_apple9_collect_pub_ssa(program, pub_ssa);
   const struct apple9_ra_liveness_config lcfg = {
      .mode = APPLE9_RA_LIVENESS_VALIDATE,
      .cfg_blocks = blocks,
      .num_blocks = num_blocks,
      .flat_live_in = live_in,
      .flat_live_out = live_out,
      .flat_live_words = live_words,
   };
   if (!apple9_ra_liveness_run((struct agx_apple9_vir_program *)program, &lcfg))
      return fail_oom(err, UINT_MAX, "OOM computing liveness");

   const unsigned arch_gprs = agx_arch_gpr_count(program->arch);
   const unsigned max_gprs =
      (assign && assign->max_gprs) ? MIN2(assign->max_gprs, arch_gprs) : arch_gprs;
   const unsigned reserved_low_gprs =
      MAX2((unsigned)program->reserved_low_gprs,
           assign ? assign->reserved_low_gprs : 0u);
   const struct validate_ctx vctx = {
      .program = program, .assign = assign, .pub_ssa = pub_ssa,
      .max_gprs = max_gprs, .reserved_low_gprs = reserved_low_gprs,
      .mem_slots = mem_slots, .err = err,
   };

   /* Phase 1: Iterative greatest-fixed-point meet of compact GPR[96]+MEM[n]
    * register files across all CFG edges (including loops). */
   const size_t file_bytes = total_slots * sizeof(struct reg_slot);
   unsigned iter_guard = 0, max_iters = num_blocks * 4u + 16u;
   for (bool changed = true; changed; ) {
      changed = false;
      assert(++iter_guard <= max_iters);

      for (unsigned bi = 0; bi < num_blocks; ++bi) {
         struct agx_apple9_block *b = blocks[bi];
         struct reg_slot *entry = &entry_files[(size_t)bi * total_slots];
         struct reg_slot *exit = &exit_files[(size_t)bi * total_slots];

         if (bi > 0) {
            bool have_pred = false;
            for (unsigned p = 0; p < b->num_cfg_preds; ++p) {
               unsigned p_idx = b->cfg_preds[p]->cfg_index;
               if (!visited[p_idx])
                  continue;
               const struct reg_slot *p_exit =
                  &exit_files[(size_t)p_idx * total_slots];
               if (!have_pred) {
                  memcpy(entry, p_exit, file_bytes);
                  have_pred = true;
               } else {
                  for (unsigned r = 0; r < total_slots; ++r) {
                     if (!slot_equal(entry[r], p_exit[r]))
                        entry[r] = (struct reg_slot){ 0 };
                  }
               }
            }
            if (!have_pred)
               continue;
         }

         memcpy(cur, entry, file_bytes);
         if (!step_block_regfile(&vctx, b, cur, false, NULL, 0, NULL)) {
            memcpy(cur, entry, file_bytes);
            step_block_regfile(&vctx, b, cur, true,
                               &live_out[(size_t)bi * live_words], live_words,
                               live_scratch);
            return false;
         }
         if (!visited[bi] || memcmp(exit, cur, file_bytes) != 0) {
            memcpy(exit, cur, file_bytes);
            visited[bi] = true;
            changed = true;
         }
      }
   }

   /* Phase 2: Full verification pass at the converged fixed point. */
   const bool phis_lowered = assign && assign->phis_lowered;
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *b = blocks[bi];
      memcpy(cur, &entry_files[(size_t)bi * total_slots], file_bytes);
      if (!step_block_regfile(&vctx, b, cur, true,
                              &live_out[(size_t)bi * live_words], live_words,
                              live_scratch))
         return false;

      for (unsigned s = 0; s < 2; ++s) {
         struct agx_apple9_block *succ = b->cfg_succs[s];
         if (!succ)
            continue;
         unsigned pred_idx = agx_apple9_block_pred_index(succ, b);
         assert(pred_idx != UINT_MAX);

         unsigned phi_pos = 0;
         for (struct agx_apple9_vir_instr *phi = agx_apple9_block_first_instr(succ);
              phi; phi = agx_apple9_instr_next(phi), ++phi_pos) {
            if (agx_apple9_is_block_entry_prefix(phi))
               continue;
            if (phi->op != AGX_APPLE9_VIR_PHI)
               break;
            if (pred_idx >= agx_apple9_vir_nr_srcs(phi))
               return fail_err(err, succ->index, phi_pos,
                               "VIR_PHI (v%u) arity %u < pred_idx %u for pred block %u",
                               phi->dst.value, agx_apple9_vir_nr_srcs(phi),
                               pred_idx, b->index);

            uint32_t sv = agx_apple9_vir_src(phi, pred_idx);
            if (sv == AGX_APPLE9_VREG_INVALID || is_pub_ssa(program, pub_ssa, sv))
               continue;

            unsigned comps = MAX2((unsigned)phi->dst.comps, 1u);
            for (unsigned c = 0; c < comps; ++c) {
               struct apple9_ra_loc check_loc;
               uint32_t loc_owner = (phis_lowered ? phi->dst.value : sv) + c;
               uint32_t expect_val = sv + c;
               if (!get_val_loc(&vctx, loc_owner, &check_loc))
                  return fail_err(err, b->index, UINT_MAX,
                                  "PHI edge block %u -> block %u value v%u has invalid assignment",
                                  b->index, succ->index, loc_owner);
               struct reg_slot actual = { 0 };
               bool ok_slot = false;
               if (check_loc.kind == APPLE9_RA_LOC_GPR) {
                  struct reg_slot lo = cur[check_loc.value * 2u];
                  struct reg_slot hi = cur[check_loc.value * 2u + 1u];
                  bool lo_ok =
                     (lo.state == SLOT_SSA && lo.value == expect_val) ||
                     (lo.state == SLOT_CONST &&
                      phi_edge_const_matches(&vctx, expect_val, lo.value, false));
                  bool hi_ok =
                     (hi.state == SLOT_SSA && hi.value == expect_val) ||
                     (hi.state == SLOT_CONST &&
                      phi_edge_const_matches(&vctx, expect_val, hi.value, false));
                  ok_slot = lo_ok && hi_ok;
                  actual = lo_ok ? hi : lo;
               } else if (check_loc.kind == APPLE9_RA_LOC_HREG) {
                  actual = cur[check_loc.value];
                  ok_slot =
                     (actual.state == SLOT_SSA && actual.value == expect_val) ||
                     (actual.state == SLOT_CONST &&
                      phi_edge_const_matches(&vctx, expect_val, actual.value, true));
               } else {
                  actual = *mem_slot_ptr(cur, check_loc.value);
                  bool is_half_v = assign && assign->is_half &&
                                   expect_val < program->value_count &&
                                   BITSET_TEST(assign->is_half, expect_val);
                  ok_slot =
                     (actual.state == SLOT_SSA && actual.value == expect_val) ||
                     (actual.state == SLOT_CONST &&
                      phi_edge_const_matches(&vctx, expect_val, actual.value, is_half_v));
               }
               if (!ok_slot)
                  return fail_err(err, b->index, UINT_MAX,
                                  "clobbered PHI edge value on block %u -> block %u: expected v%u in %c%u, found %s (v%u)",
                                  b->index, succ->index, expect_val,
                                  check_loc.kind == APPLE9_RA_LOC_MEM ? 'm' : 'r',
                                  check_loc.kind == APPLE9_RA_LOC_HREG
                                     ? a9_hreg_gpr(check_loc.value)
                                     : check_loc.value,
                                  slot_state_name(actual.state), actual.value);
            }
         }
      }
   }
   return true;
}

bool
apple9_ra_validate_post_ra(const struct agx_apple9_vir_program *program,
                           const struct apple9_ra_assignment *assign,
                           struct apple9_ra_validate_error *err)
{
   clear_err(err);
   void *mem_ctx = ralloc_context(NULL);
   if (!mem_ctx)
      return fail_oom(err, UINT_MAX, "OOM in post-RA validator");
   bool ok = validate_post_ra_inner(mem_ctx, program, assign, err);
   ralloc_free(mem_ctx);
   return ok;
}
