/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 *
 * Physical VIR lowering for the native Apple9 SSA Register Allocator:
 * lowers phi-edge parallel copies, SSA MOV / COLLECT / SPLIT / IMM /
 * ABI_RETURN pseudos, compact and high-offset spill loads/stores, empty-else
 * cleanup, and physical scoreboard finalization in-place.
 */

#include "apple9_ra_internal.h"
#include "agx_apple9_ir_priv.h"
#include "c11/threads.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/os_misc.h"
#include "util/ralloc.h"
#include "util/sparse_bitset.h"
#include "util/u_math.h"

#include <stdlib.h>
#include <string.h>

static uint32_t apple9_rcache_dist_value = 6u;
static once_flag apple9_rcache_dist_once = ONCE_FLAG_INIT;

static bool
a9_insert_phys_before(struct agx_apple9_vir_program *program,
                      struct agx_apple9_vir_instr *before,
                      const struct agx_apple9_vir_instr *ins)
{
   if (!agx_apple9_vir_insert_before(program, before, ins))
      return false;
   agx_apple9_track_max_phys_gpr(program, ins);
   return true;
}

static bool
a9_insert_phys_after(struct agx_apple9_vir_program *program,
                     struct agx_apple9_vir_instr *after,
                     const struct agx_apple9_vir_instr *ins)
{
   if (!agx_apple9_vir_insert_after(program, after, ins))
      return false;
   agx_apple9_track_max_phys_gpr(program, ins);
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
   };
}

static struct agx_apple9_vir_instr
a9_make_phys_instr_half(enum agx_apple9_vir_opcode op, unsigned dst_h)
{
   return (struct agx_apple9_vir_instr){
      .op = op,
      .dst = a9_dst_gpr_half(a9_hreg_gpr(dst_h), a9_hreg_hi(dst_h)),
      .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
   };
}

static bool
a9_emit_phys_alu2(struct agx_apple9_vir_program *program,
                  struct agx_apple9_vir_instr *before,
                  enum agx_apple9_vir_opcode op, unsigned dst, unsigned a,
                  unsigned b)
{
   struct agx_apple9_vir_instr ins = a9_make_phys_instr(op, dst);
   ins.srcs[0] = a9_gpr(a);
   ins.srcs[1] = a9_gpr(b);
   ins.nr_srcs = 2;
   return a9_insert_phys_before(program, before, &ins);
}

static bool
a9_emit_phys_alu2_half(struct agx_apple9_vir_program *program,
                       struct agx_apple9_vir_instr *before,
                       enum agx_apple9_vir_opcode op, unsigned dst_h,
                       unsigned a_h, unsigned b_h, bool kill_src)
{
   struct agx_apple9_vir_instr ins = a9_make_phys_instr_half(op, dst_h);
   ins.srcs[0] = a9_gpr_half(a9_hreg_gpr(a_h), a9_hreg_hi(a_h));
   ins.srcs[1] = a9_gpr_half(a9_hreg_gpr(b_h), a9_hreg_hi(b_h));
   if (kill_src) {
      ins.srcs[0].kill = 1;
      ins.srcs[1].kill = 1;
   }
   ins.nr_srcs = 2;
   return a9_insert_phys_before(program, before, &ins);
}

static bool
a9_emit_phys_copy(struct agx_apple9_vir_program *program,
                  struct agx_apple9_vir_instr *before, unsigned dst,
                  unsigned src, unsigned *copy_counter)
{
   if (dst == src)
      return true;
   if (copy_counter)
      (*copy_counter)++;
   return a9_emit_phys_alu2(program, before, AGX_APPLE9_VIR_IOR, dst, src, src);
}

static bool
a9_emit_phys_copy_half(struct agx_apple9_vir_program *program,
                       struct agx_apple9_vir_instr *before, unsigned dst_h,
                       unsigned src_h, bool kill_src, unsigned *copy_counter)
{
   if (dst_h == src_h)
      return true;
   if (copy_counter)
      (*copy_counter)++;
   return a9_emit_phys_alu2_half(program, before, AGX_APPLE9_VIR_IOR, dst_h,
                                 src_h, src_h, kill_src);
}

static bool
a9_emit_phys_swap(struct agx_apple9_vir_program *program,
                  struct agx_apple9_vir_instr *before, unsigned a, unsigned b,
                  unsigned *copy_counter)
{
   if (copy_counter)
      (*copy_counter) += 3;
   return a9_emit_phys_alu2(program, before, AGX_APPLE9_VIR_IXOR, a, a, b) &&
          a9_emit_phys_alu2(program, before, AGX_APPLE9_VIR_IXOR, b, b, a) &&
          a9_emit_phys_alu2(program, before, AGX_APPLE9_VIR_IXOR, a, a, b);
}

static bool
a9_emit_phys_swap_half(struct agx_apple9_vir_program *program,
                       struct agx_apple9_vir_instr *before, unsigned a_h,
                       unsigned b_h, unsigned *copy_counter)
{
   if (copy_counter)
      (*copy_counter) += 3;
   return a9_emit_phys_alu2_half(program, before, AGX_APPLE9_VIR_IXOR, a_h, a_h, b_h, false) &&
          a9_emit_phys_alu2_half(program, before, AGX_APPLE9_VIR_IXOR, b_h, b_h, a_h, false) &&
          a9_emit_phys_alu2_half(program, before, AGX_APPLE9_VIR_IXOR, a_h, a_h, b_h, false);
}

static bool
a9_emit_phys_imm(struct agx_apple9_vir_program *program,
                 struct agx_apple9_vir_instr *before, unsigned dst,
                 uint32_t value)
{
   struct agx_apple9_vir_instr ins = a9_make_phys_instr(AGX_APPLE9_VIR_IMM, dst);
   ins.immediate = value;
   return a9_insert_phys_before(program, before, &ins);
}

static bool
a9_emit_phys_imm_half(struct agx_apple9_vir_program *program,
                      struct agx_apple9_vir_instr *before, unsigned dst_h,
                      uint32_t value)
{
   struct agx_apple9_vir_instr ins =
      a9_make_phys_instr_half(AGX_APPLE9_VIR_IMM, dst_h);
   ins.immediate = value & 0xffffu;
   return a9_insert_phys_before(program, before, &ins);
}

static bool
a9_emit_phys_spill_load(struct agx_apple9_vir_program *program,
                        struct agx_apple9_vir_instr *before, unsigned dst,
                        unsigned word, unsigned *spill_counter)
{
   if (spill_counter)
      (*spill_counter)++;
   bool high = word >= agx_arch_fill_word_count(program->arch);
   unsigned idx_reg = program->reserved_low_gprs + A9_SPILL_INDEX_REG;
   struct agx_apple9_vir_instr load = a9_make_phys_instr(
      high ? AGX_APPLE9_VIR_PRIVATE_LOAD : AGX_APPLE9_VIR_SPILL_LOAD, dst);
   load.immediate = word;
   load.producer_scoreboard_slot = A9_SPILL_TAG;
   load.spill_access = true;
   if (high) {
      load.srcs[0] = a9_kill(a9_gpr(idx_reg));
      load.nr_srcs = 1;
      if (!a9_emit_phys_imm(program, before, idx_reg, 0))
         return false;
   }
   return a9_insert_phys_before(program, before, &load);
}

static bool
a9_emit_phys_spill_store(struct agx_apple9_vir_program *program,
                         struct agx_apple9_vir_instr *before, unsigned src,
                         unsigned word, bool killed, unsigned *spill_counter)
{
   if (spill_counter)
      (*spill_counter)++;
   bool high = word >= agx_arch_save_word_count(program->arch);
   unsigned idx_reg = program->reserved_low_gprs + A9_SPILL_INDEX_REG;
   struct agx_apple9_vir_instr store = a9_make_phys_instr(
      high ? AGX_APPLE9_VIR_PRIVATE_STORE : AGX_APPLE9_VIR_SPILL_STORE,
      AGX_APPLE9_VREG_INVALID);
   store.srcs[0] = killed ? a9_kill(a9_gpr(src)) : a9_gpr(src);
   store.nr_srcs = 1;
   store.immediate = word;
   store.spill_access = true;
   if (high) {
      store.srcs[1] = a9_gpr(idx_reg);
      store.nr_srcs = 2;
      if (!a9_emit_phys_imm(program, before, idx_reg, 0))
         return false;
   } else {
      store.producer_scoreboard_slot = A9_SPILL_TAG;
   }
   return a9_insert_phys_before(program, before, &store);
}

static bool
a9_emit_phys_spill_load_half(struct agx_apple9_vir_program *program,
                             struct agx_apple9_vir_instr *before,
                             unsigned dst_h, unsigned word,
                             unsigned *spill_counter)
{
   /* Load 32-bit spill slot into reserved bounce GPR copy_reg, then move
    * only the low 16 bits into dst_h so sibling half (dst_h ^ 1) is preserved. */
   unsigned copy_reg = program->reserved_low_gprs + A9_COPY_REG;
   return a9_emit_phys_spill_load(program, before, copy_reg, word,
                                  spill_counter) &&
          a9_emit_phys_copy_half(program, before, dst_h,
                                 a9_hreg(copy_reg, false), true, NULL);
}

static bool
a9_emit_phys_spill_store_half(struct agx_apple9_vir_program *program,
                              struct agx_apple9_vir_instr *before,
                              unsigned src_h, unsigned word,
                              unsigned *spill_counter)
{
   if (!a9_hreg_hi(src_h)) {
      /* .lo half already sits in bits [15:0]; never mark .discard on the
       * 32-bit GPR since the sibling .hi half may remain live. */
      return a9_emit_phys_spill_store(program, before, a9_hreg_gpr(src_h),
                                      word, false, spill_counter);
   }
   unsigned copy_reg = program->reserved_low_gprs + A9_COPY_REG;
   return a9_emit_phys_copy_half(program, before, a9_hreg(copy_reg, false),
                                 src_h, false, NULL) &&
          a9_emit_phys_spill_store(program, before, copy_reg, word, true,
                                   spill_counter);
}

struct a9_phys_pcopy_ctx {
   struct agx_apple9_vir_program *program;
   struct agx_apple9_vir_instr *before;
   unsigned *copy_counter, *spill_counter;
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
      if (op->dst.kind == APPLE9_RA_LOC_HREG && op->src.kind == APPLE9_RA_LOC_HREG)
         return a9_emit_phys_copy_half(ctx->program, ctx->before, op->dst.value,
                                       op->src.value, false, ctx->copy_counter);
      if (op->dst.kind == APPLE9_RA_LOC_GPR && op->src.kind == APPLE9_RA_LOC_MEM)
         return a9_emit_phys_spill_load(ctx->program, ctx->before,
                                        op->dst.value, op->src.value,
                                        ctx->spill_counter);
      if (op->dst.kind == APPLE9_RA_LOC_HREG && op->src.kind == APPLE9_RA_LOC_MEM)
         return a9_emit_phys_spill_load_half(ctx->program, ctx->before,
                                             op->dst.value, op->src.value,
                                             ctx->spill_counter);
      if (op->dst.kind == APPLE9_RA_LOC_MEM && op->src.kind == APPLE9_RA_LOC_GPR)
         return a9_emit_phys_spill_store(ctx->program, ctx->before,
                                         op->src.value, op->dst.value, false,
                                         ctx->spill_counter);
      if (op->dst.kind == APPLE9_RA_LOC_MEM && op->src.kind == APPLE9_RA_LOC_HREG)
         return a9_emit_phys_spill_store_half(ctx->program, ctx->before,
                                              op->src.value, op->dst.value,
                                              ctx->spill_counter);
      return false;
   case APPLE9_RA_PCOPY_MOV_IMM:
      if (op->dst.kind == APPLE9_RA_LOC_HREG)
         return a9_emit_phys_imm_half(ctx->program, ctx->before, op->dst.value,
                                      op->src.value);
      return a9_emit_phys_imm(ctx->program, ctx->before, op->dst.value, op->src.value);
   case APPLE9_RA_PCOPY_SWAP:
      if (op->dst.kind == APPLE9_RA_LOC_HREG)
         return a9_emit_phys_swap_half(ctx->program, ctx->before, op->dst.value,
                                       op->src.value, ctx->copy_counter);
      return a9_emit_phys_swap(ctx->program, ctx->before, op->dst.value,
                               op->src.value, ctx->copy_counter);
   }
   return false;
}

static void
a9_select_pcopy_scratches(const struct agx_apple9_vir_program *program,
                          unsigned reserved, unsigned limit,
                          bool has_half_mem, unsigned frame_words,
                          uint8_t *s0_out, uint8_t *s1_out)
{
   const unsigned low = program->reserved_low_gprs;
   const unsigned scratch_cnt = reserved > low ? reserved - low : 0u;
   const unsigned copy_r = low + A9_COPY_REG;
   const unsigned swap0_r = low + APPLE9_RA_DEFAULT_SWAP_REG0;
   const unsigned swap1_r = low + APPLE9_RA_DEFAULT_SWAP_REG1;
   const unsigned idx_r = low + A9_SPILL_INDEX_REG;
   const unsigned fill_limit = agx_arch_fill_word_count(program->arch);
   uint8_t s0 = AGX_APPLE9_PHYS_INVALID;
   uint8_t s1 = AGX_APPLE9_PHYS_INVALID;
   if (has_half_mem) {
      /* Keep copy_r dedicated to half-register spill bounce. */
      if (scratch_cnt >= 2 && swap0_r < limit && program->reserved_gprs[swap0_r])
         s0 = (uint8_t)swap0_r;
      if (scratch_cnt >= 4 && swap1_r < limit && program->reserved_gprs[swap1_r])
         s1 = (uint8_t)swap1_r;
      else if (scratch_cnt >= 3 && frame_words < fill_limit &&
               idx_r < limit && program->reserved_gprs[idx_r])
         s1 = (uint8_t)idx_r;
   } else {
      s0 = (swap0_r < limit && program->reserved_gprs[swap0_r])
              ? (uint8_t)swap0_r
           : (copy_r < limit && program->reserved_gprs[copy_r])
              ? (uint8_t)copy_r
              : AGX_APPLE9_PHYS_INVALID;
      s1 = (swap1_r < limit && program->reserved_gprs[swap1_r])
              ? (uint8_t)swap1_r
           : (s0 != copy_r && copy_r < limit && program->reserved_gprs[copy_r])
              ? (uint8_t)copy_r
              : AGX_APPLE9_PHYS_INVALID;
   }
   *s0_out = s0;
   *s1_out = s1;
}

static bool
a9_emit_phys_parallel_copies(struct agx_apple9_vir_program *program,
                             struct agx_apple9_vir_instr *before,
                             const struct apple9_ra_copy *copies,
                             unsigned num_copies, const uint64_t live_hregs[4],
                             unsigned reserved, bool has_half_mem,
                             unsigned frame_words, unsigned max_temp_gpr,
                             unsigned *copy_counter, unsigned *spill_counter)
{
   if (num_copies == 0)
      return true;
   const unsigned low = program->reserved_low_gprs;
   const unsigned arch_gprs = agx_arch_gpr_count(program->arch);
   const unsigned limit = MIN2(max_temp_gpr ? max_temp_gpr : arch_gprs,
                               (unsigned)AGX_MAX_GPR_COUNT);
   uint8_t s0, s1;
   a9_select_pcopy_scratches(program, reserved, limit, has_half_mem, frame_words,
                             &s0, &s1);
   struct apple9_ra_pcopy_opts opts = {
      .live_hregs = {live_hregs[0], live_hregs[1], live_hregs[2], live_hregs[3]},
      .has_live_hregs = true,
      .scratch_gpr = s0,
      .scratch_gpr2 = s1,
      .max_temp_gpr = (uint8_t)limit,
   };
   hreg_set_range(opts.live_hregs, 0, 2u * MIN2(low, limit));
   struct a9_phys_pcopy_ctx ctx = {program, before, copy_counter, spill_counter};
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
      if (agx_apple9_vir_has_branch_target(ins->op) && ins->u.cf.branch_target &&
          ins->u.cf.branch_target->index < bcount)
         branch_targets[ins->u.cf.branch_target->index] = true;
   }

   for (struct agx_apple9_vir_instr *cur = agx_apple9_first_instr(p); cur; ) {
      struct agx_apple9_vir_instr *next = agx_apple9_instr_next_global(cur);
      if (!next)
         break;

      /* Empty `then` arm: EXEC_MASK_PUSH immediately followed by EXEC_MASK_ELSE
       * with no branch landing between them collapses to inverted PUSH. */
      if (cur->op == AGX_APPLE9_VIR_EXEC_MASK_PUSH &&
          (cur->immediate & 0xffu) <=
             AGX_APPLE9_EXEC_MASK_PREDICATE(AGX_APPLE9_PREDICATE_BANK_COUNT - 1u) &&
          next->op == AGX_APPLE9_VIR_EXEC_MASK_ELSE &&
          cur->local_control == next->local_control) {
         bool has_target = false;
         struct agx_apple9_block *cb = agx_apple9_instr_block(cur);
         struct agx_apple9_block *nb = agx_apple9_instr_block(next);
         if (cb != nb) {
            for (struct agx_apple9_block *b = cb ? cb->next : NULL;
                 b && b != (nb ? nb->next : NULL); b = b->next) {
               if (b->index < bcount && branch_targets[b->index]) {
                  has_target = true;
                  break;
               }
            }
         }
         if (!has_target) {
            struct agx_apple9_vir_instr *after = agx_apple9_instr_next_global(next);
            cur->immediate ^= AGX_APPLE9_EXEC_MASK_INVERT;
            agx_apple9_vir_remove(p, next);
            cur = after;
            continue;
         }
      }

      if (cur->op == AGX_APPLE9_VIR_EXEC_MASK_ELSE &&
          next->op == AGX_APPLE9_VIR_EXEC_MASK_POP)
         agx_apple9_vir_remove(p, cur);
      cur = next;
   }

   free(branch_targets);
   return true;
}

/* Compute exact live physical half-registers at any COLLECT/SPLIT/PACK_2X16
 * in `b` so parallel copies can pick free temporary half-regs/GPRs instead of
 * 3-IXOR swaps. */
static bool
a9_compute_block_pcopy_live(struct agx_apple9_block *b, unsigned vcount,
                            const uint8_t *ssa_phys_hreg,
                            const BITSET_WORD *is_half,
                            const struct apple9_ra_spill_state *spill,
                            unsigned reserved, uint64_t (**pcopy_live_out)[4])
{
   *pcopy_live_out = NULL;
   unsigned count = 0;
   bool has_pcopy = false;
   for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
        ins; ins = agx_apple9_instr_next(ins), ++count) {
      if (!a9_instr_is_phys_op(ins) &&
          (ins->op == AGX_APPLE9_VIR_COLLECT ||
           ins->op == AGX_APPLE9_VIR_SPLIT ||
           ins->op == AGX_APPLE9_VIR_PACK_2X16))
         has_pcopy = true;
   }
   if (!has_pcopy || !b->live_out || b->live_words == 0)
      return true;

   uint64_t (*pcopy_live)[4] = calloc(count, sizeof(*pcopy_live));
   void *tmp = ralloc_context(NULL);
   BITSET_WORD *live_ssa = tmp ? rzalloc_array(tmp, BITSET_WORD, b->live_words) : NULL;
   struct agx_apple9_vir_instr **blk_ins =
      tmp ? ralloc_array(tmp, struct agx_apple9_vir_instr *, count) : NULL;
   if (!pcopy_live || !live_ssa || !blk_ins) {
      free(pcopy_live);
      ralloc_free(tmp);
      return false;
   }

   memcpy(live_ssa, b->live_out, b->live_words * sizeof(*live_ssa));
   unsigned idx = 0;
   for (struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
        ins; ins = agx_apple9_instr_next(ins))
      blk_ins[idx++] = ins;

   uint64_t phys_live[4] = {0, 0, 0, 0};
   for (unsigned k = count; k-- > 0; ) {
      struct agx_apple9_vir_instr *ins = blk_ins[k];
      if (ins->op == AGX_APPLE9_VIR_PHI || ins->op == AGX_APPLE9_VIR_ENTRY_REG)
         continue;
      if (a9_instr_is_phys_op(ins)) {
         if ((ins->op == AGX_APPLE9_VIR_MOV || ins->op == AGX_APPLE9_VIR_IMM ||
              ins->op == AGX_APPLE9_VIR_SPILL_LOAD) &&
             a9_dst_is_gpr(ins->dst) && ins->dst.value < AGX_MAX_GPR_COUNT) {
            if (ins->dst.half)
               hreg_clear(phys_live, a9_hreg(ins->dst.value, ins->dst.hi));
            else
               hreg_clear_gpr(phys_live, ins->dst.value);
         }
         if (ins->op == AGX_APPLE9_VIR_MOV ||
             ins->op == AGX_APPLE9_VIR_SPILL_STORE ||
             ins->op == AGX_APPLE9_VIR_SWAP) {
            unsigned lim = ins->op == AGX_APPLE9_VIR_SWAP ? 2u : 1u;
            for (unsigned s = 0; s < lim && s < ins->nr_srcs; ++s) {
               struct a9_src src = a9_src_at(ins, s);
               if (a9_src_is_gpr(src) && src.value < AGX_MAX_GPR_COUNT) {
                  if (src.half)
                     hreg_set(phys_live, a9_hreg(src.value, src.hi));
                  else
                     hreg_set_gpr(phys_live, src.value);
               }
            }
         }
         continue;
      }
      if (a9_dst_is_ssa(ins->dst)) {
         unsigned comps = MAX2(ins->dst.comps, 1u);
         for (unsigned c = 0; c < comps && ins->dst.value + c < vcount; ++c)
            BITSET_CLEAR(live_ssa, ins->dst.value + c);
      }
      if (ins->op == AGX_APPLE9_VIR_COLLECT ||
          ins->op == AGX_APPLE9_VIR_SPLIT ||
          ins->op == AGX_APPLE9_VIR_PACK_2X16) {
         uint64_t lh[4] = {phys_live[0], phys_live[1], phys_live[2], phys_live[3]};
         unsigned max_v = MIN2(vcount, b->live_words * BITSET_WORDBITS), v;
         BITSET_FOREACH_SET(v, live_ssa, max_v) {
            if (!apple9_ra_value_is_mem(spill, v) &&
                ssa_phys_hreg[v] < AGX_MAX_HALF_REGISTER_COUNT) {
               unsigned hw = (is_half && BITSET_TEST(is_half, v)) ? 1u : 2u;
               hreg_set_range(lh, ssa_phys_hreg[v], hw);
            }
         }
         hreg_set_range(lh, 0, MIN2(reserved, (unsigned)AGX_MAX_GPR_COUNT) * 2u);
         pcopy_live[k][0] = lh[0];
         pcopy_live[k][1] = lh[1];
         pcopy_live[k][2] = lh[2];
         pcopy_live[k][3] = lh[3];
      }
      if (ins->op == AGX_APPLE9_VIR_SPLIT && ins->nr_srcs == 1 && ins->dst.comps > 1) {
         uint32_t s0 = a9_src_at(ins, 0).value;
         for (unsigned c = 0; c < ins->dst.comps && s0 + c < vcount; ++c) {
            if (!(ins->dst.dead_mask & (1u << c)))
               BITSET_SET(live_ssa, s0 + c);
         }
      } else {
         for (unsigned s = 0, nr = agx_apple9_vir_nr_srcs(ins); s < nr; ++s) {
            uint32_t sv = agx_apple9_vir_src(ins, s);
            if (sv < vcount)
               BITSET_SET(live_ssa, sv);
         }
      }
   }

   ralloc_free(tmp);
   *pcopy_live_out = pcopy_live;
   return true;
}

bool
apple9_ra_lower_phi_edges(struct agx_apple9_vir_program *program,
                          struct agx_apple9_block *const *cfg_blocks,
                          unsigned num_blocks,
                          const struct apple9_ra_liveness_info *liveness,
                          const struct apple9_ra_spill_state *spill,
                          const uint8_t *phys_hreg,
                          const BITSET_WORD *is_half,
                          const struct apple9_ra_assignment *assign,
                          unsigned reserved, unsigned bound,
                          bool has_half_mem)
{
   const unsigned low = program->reserved_low_gprs;
   const unsigned scratch_cnt = reserved > low ? reserved - low : 0u;
   const unsigned fill_limit = agx_arch_fill_word_count(program->arch);
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      uint64_t actual_live[4] = {0, 0, 0, 0};
      U_SPARSE_BITSET_FOREACH_SET(&liveness->live_out[bi], v) {
         if (v < program->value_count && !apple9_ra_value_is_mem(spill, v) &&
             phys_hreg[v] < AGX_MAX_HALF_REGISTER_COUNT) {
            unsigned hw = (is_half && BITSET_TEST(is_half, v)) ? 1u : 2u;
            hreg_set_range(actual_live, phys_hreg[v], hw);
         }
      }
      uint8_t s0 = AGX_APPLE9_PHYS_INVALID, s1 = AGX_APPLE9_PHYS_INVALID;
      if (has_half_mem) {
         if (scratch_cnt >= 2)
            s0 = (uint8_t)(low + APPLE9_RA_DEFAULT_SWAP_REG0);
         if (scratch_cnt >= 4)
            s1 = (uint8_t)(low + APPLE9_RA_DEFAULT_SWAP_REG1);
         else if (scratch_cnt >= 3 && assign->max_mem_slots < fill_limit)
            s1 = (uint8_t)(low + A9_SPILL_INDEX_REG);
      } else {
         s0 = scratch_cnt >= 2 ? (uint8_t)(low + APPLE9_RA_DEFAULT_SWAP_REG0)
              : scratch_cnt >= 1 ? (uint8_t)(low + A9_COPY_REG)
                                 : AGX_APPLE9_PHYS_INVALID;
         s1 = scratch_cnt >= 4 ? (uint8_t)(low + APPLE9_RA_DEFAULT_SWAP_REG1)
              : scratch_cnt >= 2 ? (uint8_t)(low + A9_COPY_REG)
                                 : AGX_APPLE9_PHYS_INVALID;
      }
      if (s0 != AGX_APPLE9_PHYS_INVALID && (s0 >= bound || hreg_test_gpr_any(actual_live, s0)))
         s0 = AGX_APPLE9_PHYS_INVALID;
      if (s1 != AGX_APPLE9_PHYS_INVALID && (s1 >= bound || hreg_test_gpr_any(actual_live, s1)))
         s1 = AGX_APPLE9_PHYS_INVALID;
      struct apple9_ra_pcopy_opts edge_opts = {
         .live_hregs = {actual_live[0], actual_live[1], actual_live[2], actual_live[3]},
         .has_live_hregs = true,
         .scratch_gpr = s0,
         .scratch_gpr2 = s1,
         .max_temp_gpr = (uint8_t)bound,
      };
      hreg_set_range(edge_opts.live_hregs, 0,
                     MIN2(reserved, (unsigned)AGX_MAX_GPR_COUNT) * 2u);
      if (!apple9_ra_lower_phi_edge(program, cfg_blocks[bi], NULL, assign, &edge_opts))
         return false;
   }
   return true;
}

static inline struct apple9_ra_loc
a9_imm_or_gpr_loc(uint32_t sv, unsigned sr, unsigned dr, unsigned vcount,
                  const bool *is_imm, const uint32_t *imm_val)
{
   return (dr != sr && sv < vcount && is_imm[sv])
             ? apple9_ra_loc_imm(imm_val[sv])
             : apple9_ra_loc_gpr(sr);
}

static bool
a9_lower_phys_op(struct agx_apple9_vir_program *program,
                 struct agx_apple9_vir_instr *ins, unsigned *num_copies,
                 unsigned *num_spills)
{
   bool ok = true;
   switch (ins->op) {
   case AGX_APPLE9_VIR_IMM:
      ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
      ins->wait_mask = 0;
      agx_apple9_track_max_phys_gpr(program, ins);
      return true;
   case AGX_APPLE9_VIR_MOV:
      if (ins->dst.half)
         ok = a9_emit_phys_copy_half(program, ins,
                                     a9_hreg(ins->dst.value, ins->dst.hi),
                                     a9_hreg(ins->srcs[0].value, ins->srcs[0].hi),
                                     false, num_copies);
      else
         ok = a9_emit_phys_copy(program, ins, ins->dst.value, ins->srcs[0].value,
                                num_copies);
      break;
   case AGX_APPLE9_VIR_SWAP:
      if (ins->srcs[0].half)
         ok = a9_emit_phys_swap_half(program, ins,
                                     a9_hreg(ins->srcs[0].value, ins->srcs[0].hi),
                                     a9_hreg(ins->srcs[1].value, ins->srcs[1].hi),
                                     num_copies);
      else
         ok = a9_emit_phys_swap(program, ins, ins->srcs[0].value, ins->srcs[1].value,
                                num_copies);
      break;
   case AGX_APPLE9_VIR_SPILL_LOAD:
      if (ins->dst.half)
         ok = a9_emit_phys_spill_load_half(program, ins,
                                           a9_hreg(ins->dst.value, ins->dst.hi),
                                           ins->immediate, num_spills);
      else
         ok = a9_emit_phys_spill_load(program, ins, ins->dst.value, ins->immediate,
                                      num_spills);
      break;
   case AGX_APPLE9_VIR_SPILL_STORE:
      if (ins->srcs[0].half)
         ok = a9_emit_phys_spill_store_half(program, ins,
                                            a9_hreg(ins->srcs[0].value, ins->srcs[0].hi),
                                            ins->immediate, num_spills);
      else
         ok = a9_emit_phys_spill_store(program, ins, ins->srcs[0].value, ins->immediate,
                                       false, num_spills);
      break;
   default:
      break;
   }
   agx_apple9_vir_remove(program, ins);
   return ok;
}

static bool
a9_lower_ssa_mov(struct agx_apple9_vir_program *program,
                 struct agx_apple9_vir_instr *ins,
                 const uint8_t *ssa_phys_hreg, const BITSET_WORD *is_half,
                 const struct apple9_ra_spill_state *spill,
                 const uint16_t *mem_slot, unsigned vcount, const bool *is_imm,
                 const uint32_t *imm_val, unsigned *num_copies,
                 unsigned *num_spills)
{
   uint32_t dv = ins->dst.value, sv = ins->srcs[0].value;
   unsigned w = MAX2(ins->dst.comps, 1u);
   bool d_mem = apple9_ra_value_is_mem(spill, dv);
   bool s_mem = apple9_ra_value_is_mem(spill, sv);
   bool half = w == 1 && is_half &&
               ((!d_mem && dv < vcount && BITSET_TEST(is_half, dv)) ||
                (!s_mem && sv < vcount && BITSET_TEST(is_half, sv)));
   bool ok = true;

   if (half) {
      if (!d_mem && !s_mem) {
         unsigned dh = ssa_phys_hreg[dv], sh = ssa_phys_hreg[sv];
         ok = (dh != sh && sv < vcount && is_imm[sv])
                 ? a9_emit_phys_imm_half(program, ins, dh, imm_val[sv])
                 : a9_emit_phys_copy_half(program, ins, dh, sh, false, num_copies);
      } else if (d_mem && !s_mem) {
         ok = a9_emit_phys_spill_store_half(program, ins, ssa_phys_hreg[sv],
                                            mem_slot[dv], num_spills);
      } else {
         ok = a9_emit_phys_spill_load_half(program, ins, ssa_phys_hreg[dv],
                                           mem_slot[sv], num_spills);
      }
      agx_apple9_vir_remove(program, ins);
      return ok;
   }

   for (unsigned c = 0; c < w && ok; ++c) {
      if (!d_mem && !s_mem) {
         unsigned dr = a9_hreg_gpr(ssa_phys_hreg[dv + c]);
         unsigned sr = a9_hreg_gpr(ssa_phys_hreg[sv + c]);
         ok = (dr != sr && sv + c < vcount && is_imm[sv + c])
                 ? a9_emit_phys_imm(program, ins, dr, imm_val[sv + c])
                 : a9_emit_phys_copy(program, ins, dr, sr, num_copies);
      } else if (d_mem && !s_mem) {
         ok = a9_emit_phys_spill_store(program, ins,
                                       a9_hreg_gpr(ssa_phys_hreg[sv + c]),
                                       mem_slot[dv] + c,
                                       agx_apple9_vir_src_killed(ins, 0),
                                       num_spills);
      } else if (!d_mem && s_mem) {
         ok = a9_emit_phys_spill_load(program, ins,
                                      a9_hreg_gpr(ssa_phys_hreg[dv + c]),
                                      mem_slot[sv] + c, num_spills);
      } else {
         unsigned copy_reg = program->reserved_low_gprs + A9_COPY_REG;
         ok = a9_emit_phys_spill_load(program, ins, copy_reg,
                                      mem_slot[sv] + c, num_spills) &&
              a9_emit_phys_spill_store(program, ins, copy_reg,
                                       mem_slot[dv] + c, true, num_spills);
      }
   }
   agx_apple9_vir_remove(program, ins);
   return ok;
}

bool
apple9_ra_lower_to_physical_vir(struct agx_apple9_vir_program *program,
                                const uint8_t *ssa_phys_hreg,
                                const BITSET_WORD *is_half,
                                const struct apple9_ra_spill_state *spill,
                                const uint16_t *mem_slot, unsigned frame_words,
                                unsigned reserved, unsigned peak_gprs,
                                unsigned bound, bool has_half_mem,
                                struct apple9_ra_assign_result *result,
                                const char **error)
{
   const unsigned base_words = apple9_ra_spill_base_words(program);
   const unsigned spill_bytes = frame_words ? ALIGN_POT(frame_words * 4u, 16u) : 0u;
   unsigned private_base_words =
      (!spill_bytes && program->private_size && base_words) ? base_words
                                                            : (spill_bytes / 4u);
   const unsigned scratch_size = apple9_ra_spill_scratch_bytes(program, frame_words);
   if (scratch_size > AGX_APPLE9_MAX_SCRATCH_BYTES) {
      *error = "Apple9 private arrays and spills exceed 32 KiB scratch frame";
      return false;
   }

   memset(program->reserved_gprs, 0, sizeof(program->reserved_gprs));
   for (unsigned r = 0; r < reserved && r < AGX_MAX_GPR_COUNT; ++r)
      program->reserved_gprs[r] = true;
   program->max_phys_gpr = 0;

   const unsigned vcount = program->value_count, valloc = MAX2(vcount, 1u);
   void *memctx = ralloc_context(NULL);
   bool *is_imm = memctx ? rzalloc_array(memctx, bool, valloc) : NULL;
   uint32_t *imm_val = memctx ? rzalloc_array(memctx, uint32_t, valloc) : NULL;
   if (!is_imm || !imm_val) {
      ralloc_free(memctx);
      *error = agx_apple9_oom(
         program, "out of memory allocating physical immediate map");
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

   const uint64_t all_live_hregs[4] = {~0ull, ~0ull, ~0ull, ~0ull};
   unsigned num_copies = 0, num_spills = 0;
   bool ok = true;

   for (struct agx_apple9_block *b = program->blocks; b && ok; b = b->next) {
      if (!b->cfg_active) {
         agx_apple9_foreach_instr_in_block_safe(b, ins) {
            if (b->nir && (a9_dst_valid(ins->dst) || agx_apple9_vir_nr_srcs(ins) > 0))
               agx_apple9_vir_remove(program, ins);
            else
               agx_apple9_track_max_phys_gpr(program, ins);
         }
         continue;
      }

      uint64_t (*pcopy_live)[4] = NULL;
      if (!a9_compute_block_pcopy_live(b, vcount, ssa_phys_hreg, is_half, spill,
                                       reserved, &pcopy_live)) {
         program->error = AGX_COMPILE_OOM;
         ok = false;
         break;
      }

      unsigned ins_idx = 0;
      agx_apple9_foreach_instr_in_block_safe(b, ins) {
         if (!ok)
            break;
         const unsigned cur_idx = ins_idx++;

         if (ins->op == AGX_APPLE9_VIR_PHI || ins->op == AGX_APPLE9_VIR_ENTRY_REG) {
            agx_apple9_vir_remove(program, ins);
            continue;
         }
         if (a9_instr_is_phys_op(ins)) {
            ok = a9_lower_phys_op(program, ins, &num_copies, &num_spills);
            continue;
         }
         if (ins->op == AGX_APPLE9_VIR_MOV) {
            ok = a9_lower_ssa_mov(program, ins, ssa_phys_hreg, is_half, spill,
                                  mem_slot, vcount, is_imm, imm_val,
                                  &num_copies, &num_spills);
            continue;
         }
         if (ins->op == AGX_APPLE9_VIR_PACK_2X16) {
            unsigned dh = ssa_phys_hreg[ins->dst.value];
            assert((dh & 1u) == 0);
            struct apple9_ra_copy copies[2];
            for (unsigned c = 0; c < 2; ++c) {
               struct a9_src s = a9_src_at(ins, c);
               unsigned dst_h = dh + c;
               struct apple9_ra_loc src_loc;
               if (a9_src_is_ssa(s)) {
                  uint32_t sv = s.value;
                  unsigned sh = (is_half && sv < vcount && BITSET_TEST(is_half, sv))
                                   ? ssa_phys_hreg[sv]
                                   : (ssa_phys_hreg[sv] + (s.hi ? 1u : 0u));
                  if (sh != dst_h && sv < vcount && is_imm[sv]) {
                     uint32_t iv = s.hi ? (imm_val[sv] >> 16) : imm_val[sv];
                     src_loc = apple9_ra_loc_imm(iv & 0xffffu);
                  } else {
                     src_loc = apple9_ra_loc_hreg(sh);
                  }
               } else if (s.kind == A9_LOC_IMM) {
                  src_loc = apple9_ra_loc_imm(s.value & 0xffffu);
               } else {
                  ok = false;
                  break;
               }
               copies[c] = (struct apple9_ra_copy){
                  .dst = apple9_ra_loc_hreg(dst_h),
                  .src = src_loc,
                  .count = 1,
               };
            }
            if (ok) {
               ok = a9_emit_phys_parallel_copies(
                  program, ins, copies, 2,
                  pcopy_live ? pcopy_live[cur_idx] : all_live_hregs,
                  reserved, has_half_mem, frame_words, bound, &num_copies,
                  &num_spills);
               program->max_phys_gpr = MAX2(program->max_phys_gpr, a9_hreg_gpr(dh));
            }
            agx_apple9_vir_remove(program, ins);
            continue;
         }
         if (ins->op == AGX_APPLE9_VIR_COLLECT) {
            unsigned w = ins->dst.comps;
            struct apple9_ra_copy copies[8];
            if (w > ARRAY_SIZE(copies)) {
               ok = false;
               break;
            }
            unsigned base = a9_hreg_gpr(ssa_phys_hreg[ins->dst.value]);
            for (unsigned c = 0; c < w; ++c) {
               uint32_t sv = a9_src_at(ins, c).value;
               unsigned sr = a9_hreg_gpr(ssa_phys_hreg[sv]);
               copies[c] = (struct apple9_ra_copy){
                  .dst = apple9_ra_loc_gpr(base + c),
                  .src = a9_imm_or_gpr_loc(sv, sr, base + c, vcount,
                                           is_imm, imm_val),
                  .count = 1,
               };
            }
            ok = a9_emit_phys_parallel_copies(
               program, ins, copies, w,
               pcopy_live ? pcopy_live[cur_idx] : all_live_hregs,
               reserved, has_half_mem, frame_words, bound, &num_copies,
               &num_spills);
            agx_apple9_vir_remove(program, ins);
            continue;
         }
         if (ins->op == AGX_APPLE9_VIR_SPLIT) {
            unsigned w = ins->dst.comps, nc = 0;
            struct apple9_ra_copy copies[8];
            if (w > ARRAY_SIZE(copies)) {
               ok = false;
               break;
            }
            unsigned sbase = a9_hreg_gpr(ssa_phys_hreg[a9_src_at(ins, 0).value]);
            for (unsigned c = 0; c < w; ++c) {
               if (ins->dst.dead_mask & (1u << c))
                  continue;
               unsigned sr = (ins->nr_srcs == w)
                                ? a9_hreg_gpr(ssa_phys_hreg[a9_src_at(ins, c).value])
                                : (sbase + c);
               copies[nc++] = (struct apple9_ra_copy){
                  .dst = apple9_ra_loc_gpr(a9_hreg_gpr(ssa_phys_hreg[ins->dst.value + c])),
                  .src = apple9_ra_loc_gpr(sr),
                  .count = 1,
               };
            }
            ok = a9_emit_phys_parallel_copies(
               program, ins, copies, nc,
               pcopy_live ? pcopy_live[cur_idx] : all_live_hregs,
               reserved, has_half_mem, frame_words, bound, &num_copies,
               &num_spills);
            agx_apple9_vir_remove(program, ins);
            continue;
         }
         if (ins->op == AGX_APPLE9_VIR_IMM) {
            uint32_t dv = ins->dst.value;
            unsigned dh = ssa_phys_hreg[dv];
            if (is_half && dv < vcount && BITSET_TEST(is_half, dv))
               ins->dst = a9_dst_gpr_half(a9_hreg_gpr(dh), a9_hreg_hi(dh));
            else
               ins->dst = a9_dst_gpr(a9_hreg_gpr(dh), 1);
            ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
            ins->wait_mask = 0;
            agx_apple9_track_max_phys_gpr(program, ins);
            continue;
         }
         if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
            if (ins->immediate == AGX_APPLE9_ABI_RETURN_KEEP_LIVE) {
               agx_apple9_vir_remove(program, ins);
               continue;
            }
            if (ins->nr_srcs > 0) {
               struct apple9_ra_copy *copies = calloc(ins->nr_srcs, sizeof(*copies));
               if (!copies) {
                  program->error = AGX_COMPILE_OOM;
                  ok = false;
                  break;
               }
               unsigned nc = 0;
               uint64_t ret_live[4] = {0, 0, 0, 0};
               hreg_set_range(ret_live, 0, MIN2(reserved, (unsigned)AGX_MAX_GPR_COUNT) * 2u);
               for (unsigned s = 0; s < ins->nr_srcs; ++s) {
                  struct a9_src src = a9_src_at(ins, s);
                  if (!src.abi_reg || !a9_src_is_ssa(src))
                     continue;
                  unsigned dr = src.abi_reg - 1u;
                  unsigned sr = a9_hreg_gpr(ssa_phys_hreg[src.value]);
                  copies[nc++] = (struct apple9_ra_copy){
                     .dst = apple9_ra_loc_gpr(dr),
                     .src = a9_imm_or_gpr_loc(src.value, sr, dr,
                                              vcount, is_imm, imm_val),
                     .count = 1,
                  };
                  program->max_phys_gpr = MAX2(program->max_phys_gpr, dr);
               }
               ok = a9_emit_phys_parallel_copies(program, ins, copies, nc,
                                                 ret_live, reserved, has_half_mem,
                                                 frame_words, bound, &num_copies,
                                                 &num_spills);
               free(copies);
               if (!ok)
                  break;
               agx_apple9_vir_shrink_srcs(ins, 0);
            }
         }

         /* Ordinary physical machine instruction: rewrite in-place. */
         bool dead_scalar = ins->dst.comps == 1 && ins->dst.kind != A9_LOC_PUB &&
                            !ins->memory_volatile && (ins->dst.dead_mask & 1u);
         if (a9_dst_valid(ins->dst) && ins->dst.comps > 0) {
            if (dead_scalar && ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) {
               ins->u.mem.atomic_discard = true;
               ins->dst = a9_dst_none();
               ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
            } else if (ins->dst.kind == A9_LOC_SSA) {
               uint32_t dv = ins->dst.value;
               unsigned dh = ssa_phys_hreg[dv];
               ins->dst.kind = A9_LOC_GPR;
               ins->dst.value = a9_hreg_gpr(dh);
               if (ins->dst.comps == 1 && is_half && dv < vcount &&
                   BITSET_TEST(is_half, dv)) {
                  ins->dst.half = 1;
                  ins->dst.hi = a9_hreg_hi(dh);
               }
            }
         } else {
            ins->dst = a9_dst_none();
         }
         ins->dst.dead_mask = 0;

         for (unsigned s = 0; s < ins->nr_srcs; ++s) {
            struct a9_src *ps = a9_src_ptr(ins, s);
            if (a9_src_is_ssa(*ps)) {
               uint32_t sv = ps->value;
               unsigned sh = ssa_phys_hreg[sv];
               ps->kind = A9_LOC_GPR;
               ps->value = a9_hreg_gpr(sh);
               if (is_half && sv < vcount && BITSET_TEST(is_half, sv)) {
                  ps->half = 1;
                  ps->hi = a9_hreg_hi(sh);
               }
               ps->kill = (ps->kill && !ps->retain);
               ps->cache = !ps->kill;
            } else {
               ps->kill = 0;
               ps->cache = 0;
            }
            ps->retain = 0;
         }

         if (dead_scalar && ins->op == AGX_APPLE9_VIR_SHARED_ATOMIC &&
             a9_src_at(ins, 0).kill)
            ins->dst.value = a9_src_at(ins, 0).value;

         if (ins->op == AGX_APPLE9_VIR_ZERO_HI16 && ins->nr_srcs == 1 &&
             a9_dst_is_gpr(ins->dst) && a9_src_is_gpr(ins->srcs[0]) &&
             ins->dst.value != ins->srcs[0].value) {
            ok = a9_emit_phys_copy(program, ins, ins->dst.value,
                                   ins->srcs[0].value, &num_copies);
            if (!ok)
               break;
            ins->srcs[0] = a9_gpr(ins->dst.value);
         }

         if (ins->op == AGX_APPLE9_VIR_PRIVATE_LOAD ||
             ins->op == AGX_APPLE9_VIR_PRIVATE_STORE)
            ins->immediate += private_base_words;

         ins->wait_mask = 0;
         if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
            ins->u.mem.device_load_index_kind =
               (ins->u.mem.setup_table_load ||
                agx_apple9_device_load_is_pointer(ins))
                  ? AGX_APPLE9_DEVICE_LOAD_INDEX_NONE
               : a9_src_live(ins, 0)
                  ? AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR
                  : AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR;
         }

         agx_apple9_track_max_phys_gpr(program, ins);

         if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC && !ins->u.mem.atomic_discard) {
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
      b->live_in = b->live_out = NULL;
      b->live_words = 0;
   }

   ralloc_free(memctx);
   agx_apple9_invalidate_uses(program);
   if (!ok) {
      *error = program->error == AGX_COMPILE_OOM
                  ? "out of memory lowering VIR instructions to physical form"
                  : "failed lowering VIR instructions to physical form";
      return false;
   }
   if (!a9_remove_empty_else(program)) {
      *error = agx_apple9_oom(
         program, "out of memory removing empty else arms");
      return false;
   }

   program->spill_slots = frame_words > base_words ? (spill_bytes / 4u - base_words) : 0u;
   program->scratch_size = scratch_size;
   program->peak_live_gprs = MAX2(program->max_phys_gpr + 1u, peak_gprs);
   program->value_count = 0;
   program->num_cfg_blocks = 0;
   program->dependencies_finalized = false;

   if (!agx_apple9_expand_pseudos(program, error) ||
       !agx_apple9_schedule_physical(program, error))
      return false;

   apple9_ra_assign_rcache(program);

   /* Mark dst.cache on MMA (b4[0]) and FP16 / linear-int ALU (plus Apple10
    * native float/conv/iter ops with verified bit 35 dst_cache) when D is
    * consumed soon in the same block before being overwritten. Avoid caching
    * address-only outputs consumed by loads/stores so they do not evict hot
    * ALU/MMA operands from the per-thread register cache. */
   const bool apple10 = program->arch == AGX_ARCH_APPLE10;
   const bool apple10_dst_cache_en = apple10 && apple9_rcache_dist_value != 0;
   agx_apple9_foreach_block(program, blk) {
      agx_apple9_foreach_instr_in_block(blk, ins) {
         if (!a9_dst_is_gpr(ins->dst))
            continue;
         bool is_mma = ins->op == AGX_APPLE9_VIR_MMA;
         bool is_fp_half_alu = false;
         bool is_int_alu = false;
         bool is_a10_cached = false;
         switch (ins->op) {
         case AGX_APPLE9_VIR_HFMA:
         case AGX_APPLE9_VIR_HADD:
         case AGX_APPLE9_VIR_HSUB:
         case AGX_APPLE9_VIR_HMUL:
         case AGX_APPLE9_VIR_HMUL_MIXED:
         case AGX_APPLE9_VIR_BF2_PART:
         case AGX_APPLE9_VIR_BFFMA_PART:
            is_fp_half_alu = true;
            break;
         case AGX_APPLE9_VIR_IADD:
         case AGX_APPLE9_VIR_ISUB:
         case AGX_APPLE9_VIR_IMAD:
         case AGX_APPLE9_VIR_IMUL_WIDE:
         case AGX_APPLE9_VIR_ISHL:
         case AGX_APPLE9_VIR_USHR:
         case AGX_APPLE9_VIR_ISHR:
            is_int_alu = true;
            break;
         case AGX_APPLE9_VIR_FADD:
         case AGX_APPLE9_VIR_FSUB:
         case AGX_APPLE9_VIR_FMUL:
         case AGX_APPLE9_VIR_FRCP:
         case AGX_APPLE9_VIR_HRCP:
         case AGX_APPLE9_VIR_HRCP_F32:
         case AGX_APPLE9_VIR_U2F32:
         case AGX_APPLE9_VIR_I2F32:
         case AGX_APPLE9_VIR_U2F16:
         case AGX_APPLE9_VIR_I2F16:
         case AGX_APPLE9_VIR_U16_2F16:
         case AGX_APPLE9_VIR_I16_2F16:
         case AGX_APPLE9_VIR_ITER:
         case AGX_APPLE9_VIR_IOR_UNIFORM:
            is_a10_cached = apple10_dst_cache_en;
            break;
         default:
            break;
         }
         if (!is_mma && !is_fp_half_alu && !is_int_alu && !is_a10_cached)
            continue;
         ins->dst.cache = 0u;
         if (apple10 && !apple10_dst_cache_en)
            continue;
         bool dst_is_half = ins->dst.half && ins->dst.comps == 1;
         unsigned dh0 = dst_is_half ? a9_hreg(ins->dst.value, ins->dst.hi)
                                    : ins->dst.value * 2u;
         unsigned dhw = dst_is_half ? 1u : ins->dst.comps * 2u;
         uint32_t live_hmask = dhw >= 32u ? UINT32_MAX : ((1u << dhw) - 1u);
         unsigned max_steps = is_mma ? 16u : 6u;
         unsigned steps = 0;
         for (struct agx_apple9_vir_instr *next = agx_apple9_instr_next(ins);
              next && steps < max_steps && live_hmask;
              next = agx_apple9_instr_next(next), ++steps) {
            if (agx_apple9_vir_opcode_has_prop(
                   (enum agx_apple9_vir_opcode)next->op,
                   AGX_APPLE9_VIR_PROP_CONTROL_SIDE_EFFECT))
               break;
            bool reads_d = false;
            for (unsigned s = 0; s < next->nr_srcs; ++s) {
               struct a9_src src = a9_src_at(next, s);
               if (!a9_src_is_gpr(src))
                  continue;
               unsigned sh0 = src.half ? a9_hreg(src.value, src.hi) : src.value * 2u;
               unsigned shw = src.half ? 1u : 2u;
               for (unsigned k = 0; k < shw; ++k) {
                  unsigned h = sh0 + k;
                  if (h >= dh0 && h < dh0 + dhw &&
                      (live_hmask & (1u << (h - dh0)))) {
                     reads_d = true;
                     break;
                  }
               }
               if (reads_d)
                  break;
            }
            if (reads_d) {
               if (is_mma) {
                  switch (next->op) {
                  case AGX_APPLE9_VIR_DEVICE_STORE:
                  case AGX_APPLE9_VIR_SHARED_STORE:
                  case AGX_APPLE9_VIR_LOCAL_STORE:
                  case AGX_APPLE9_VIR_PRIVATE_STORE:
                  case AGX_APPLE9_VIR_SPILL_STORE:
                  case AGX_APPLE9_VIR_IMAGE_STORE:
                  case AGX_APPLE9_VIR_BLOCK_IMAGE_STORE:
                  case AGX_APPLE9_VIR_TILE_STORE:
                  case AGX_APPLE9_VIR_VARY_STORE:
                  case AGX_APPLE9_VIR_DEPTH_STORE:
                  case AGX_APPLE9_VIR_DEVICE_ATOMIC:
                  case AGX_APPLE9_VIR_SHARED_ATOMIC:
                     break;
                  default:
                     ins->dst.cache = 1u;
                     break;
                  }
               } else if (is_fp_half_alu) {
                  if (agx_apple9_instr_is_pure_alu(next) ||
                      next->op == AGX_APPLE9_VIR_SUBGROUP_REDUCE ||
                      next->op == AGX_APPLE9_VIR_SUBGROUP_SHUFFLE ||
                      next->op == AGX_APPLE9_VIR_SUBGROUP_ROTATE)
                     ins->dst.cache = 1u;
               } else if (agx_apple9_instr_is_pure_alu(next) ||
                          next->op == AGX_APPLE9_VIR_FMUL_PROJECT ||
                          next->op == AGX_APPLE9_VIR_SUBGROUP_REDUCE ||
                          next->op == AGX_APPLE9_VIR_SUBGROUP_SHUFFLE ||
                          next->op == AGX_APPLE9_VIR_SUBGROUP_ROTATE ||
                          next->op == AGX_APPLE9_VIR_PREDICATE_COMPARE) {
                  ins->dst.cache = 1u;
               }
               break;
            }
            if (a9_dst_is_gpr(next->dst)) {
               bool nd_half = next->dst.half && next->dst.comps == 1;
               unsigned ndh0 = nd_half ? a9_hreg(next->dst.value, next->dst.hi)
                                       : next->dst.value * 2u;
               unsigned ndhw = nd_half ? 1u : next->dst.comps * 2u;
               for (unsigned c = 0; c < dhw; ++c) {
                  if (dh0 + c >= ndh0 && dh0 + c < ndh0 + ndhw)
                     live_hmask &= ~(1u << c);
               }
            }
         }
      }
   }

   if (result) {
      result->max_phys_gpr = program->max_phys_gpr;
      result->peak_live_gprs = program->peak_live_gprs;
      result->reserved_gprs = reserved;
      result->spill_slots = program->spill_slots;
      result->scratch_size = program->scratch_size;
      result->num_copies_emitted = num_copies;
      result->num_spills_emitted = num_spills;
   }
   return true;
}

static void
apple9_rcache_dist_init(void)
{
   const char *env = os_get_option("AGX_APPLE9_RCACHE_DIST");
   if (!env || !env[0])
      return;
   if (strcmp(env, "inf") == 0 || strcmp(env, "INF") == 0) {
      apple9_rcache_dist_value = UINT32_MAX;
      return;
   }
   char *end = NULL;
   unsigned long val = strtoul(env, &end, 0);
   if (end && end != env && *end == '\0')
      apple9_rcache_dist_value = val >= UINT32_MAX ? UINT32_MAX : (uint32_t)val;
}

void
apple9_ra_assign_rcache_with_dist(struct agx_apple9_vir_program *program,
                                  uint32_t max_dist)
{
   agx_apple9_foreach_block(program, b) {
      uint32_t next_use[AGX_MAX_HALF_REGISTER_COUNT];
      for (unsigned h = 0; h < AGX_MAX_HALF_REGISTER_COUNT; ++h)
         next_use[h] = UINT32_MAX;

      uint32_t idx = 0;
      agx_apple9_foreach_instr_in_block_rev(b, ins) {
         if (ins->op == AGX_APPLE9_VIR_ENTRY_REG ||
             (ins->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
              ins->immediate == AGX_APPLE9_FENCE_COMPILER_BARRIER))
            continue;

         if (a9_dst_is_gpr(ins->dst) && ins->dst.comps > 0) {
            if (ins->dst.half && ins->dst.comps == 1 &&
                ins->dst.value < AGX_MAX_GPR_COUNT) {
               next_use[a9_hreg(ins->dst.value, ins->dst.hi)] = UINT32_MAX;
            } else {
               unsigned lo = ins->dst.value;
               unsigned hi = MIN2(lo + ins->dst.comps, AGX_MAX_GPR_COUNT);
               for (unsigned r = lo; r < hi; ++r) {
                  next_use[r * 2u] = UINT32_MAX;
                  next_use[r * 2u + 1u] = UINT32_MAX;
               }
            }
         }

         for (unsigned s = 0; s < ins->nr_srcs; ++s) {
            struct a9_src *ps = a9_src_ptr(ins, s);
            if (!a9_src_is_gpr(*ps) || ps->value >= AGX_MAX_GPR_COUNT)
               continue;
            if (ps->kill) {
               ps->cache = 0u;
            } else if (max_dist == UINT32_MAX) {
               ps->cache = 1u;
            } else {
               uint32_t nu_lo = next_use[ps->value * 2u];
               uint32_t nu_hi = next_use[ps->value * 2u + 1u];
               uint32_t nu = (nu_lo != UINT32_MAX && nu_hi != UINT32_MAX)
                                ? MAX2(nu_lo, nu_hi)
                                : (nu_lo != UINT32_MAX ? nu_lo : nu_hi);
               ps->cache = (nu != UINT32_MAX && (idx - nu) <= max_dist) ? 1u : 0u;
            }
         }

         for (unsigned s = 0; s < ins->nr_srcs; ++s) {
            const struct a9_src src = a9_src_at(ins, s);
            if (!a9_src_is_gpr(src) || src.value >= AGX_MAX_GPR_COUNT)
               continue;
            if (src.half) {
               next_use[a9_hreg(src.value, src.hi)] = idx;
            } else {
               next_use[src.value * 2u] = idx;
               next_use[src.value * 2u + 1u] = idx;
            }
         }
         ++idx;
      }
   }
}

void
apple9_ra_assign_rcache(struct agx_apple9_vir_program *program)
{
   call_once(&apple9_rcache_dist_once, apple9_rcache_dist_init);
   apple9_ra_assign_rcache_with_dist(program, apple9_rcache_dist_value);
}
