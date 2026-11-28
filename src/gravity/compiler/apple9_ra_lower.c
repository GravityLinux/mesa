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
#include "util/bitset.h"
#include "util/macros.h"
#include "util/sparse_bitset.h"
#include "util/u_math.h"

#include <stdlib.h>
#include <string.h>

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
      .wait_mask = 0,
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
                 uint32_t value)
{
   struct agx_apple9_vir_instr ins = a9_make_phys_instr(AGX_APPLE9_VIR_IMM, dst);
   ins.immediate = value;
   return a9_insert_phys_before(program, before, &ins);
}

static bool
a9_emit_phys_spill_load(struct agx_apple9_vir_program *program,
                        struct agx_apple9_vir_instr *before, unsigned dst,
                        unsigned word, unsigned *spill_counter)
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
      return a9_emit_phys_imm(program, before, A9_SPILL_INDEX_REG, 0) &&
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
                         unsigned word, bool killed, unsigned *spill_counter)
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
      return a9_emit_phys_imm(program, before, A9_SPILL_INDEX_REG, 0) &&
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
                                        ctx->spill_counter);
      if (op->dst.kind == APPLE9_RA_LOC_MEM && op->src.kind == APPLE9_RA_LOC_GPR)
         return a9_emit_phys_spill_store(ctx->program, ctx->before,
                                         op->src.value, op->dst.value, false,
                                         ctx->spill_counter);
      return false;
   case APPLE9_RA_PCOPY_MOV_IMM:
      return a9_emit_phys_imm(ctx->program, ctx->before, op->dst.value,
                              op->src.value);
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
                             unsigned *spill_counter)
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

/* Compute exact live physical GPRs at any COLLECT/SPLIT in `b` so parallel
 * copies can pick free temporary GPRs instead of 30B 3-IXOR swaps. */
static bool
a9_compute_block_pcopy_live(struct agx_apple9_block *b, unsigned vcount,
                            const uint8_t *ssa_phys,
                            const struct apple9_ra_spill_state *spill,
                            unsigned reserved, uint64_t (**pcopy_live_out)[2])
{
   *pcopy_live_out = NULL;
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

   if (!blk_has_pcopy || !b->live_out || b->live_words == 0)
      return true;

   uint64_t (*pcopy_live)[2] = calloc(blk_instr_count, sizeof(*pcopy_live));
   BITSET_WORD *live_ssa = calloc(b->live_words, sizeof(*live_ssa));
   struct agx_apple9_vir_instr **blk_ins =
      malloc(blk_instr_count * sizeof(*blk_ins));
   if (!pcopy_live || !live_ssa || !blk_ins) {
      free(pcopy_live);
      free(live_ssa);
      free(blk_ins);
      return false;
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
   }

   free(live_ssa);
   free(blk_ins);
   *pcopy_live_out = pcopy_live;
   return true;
}

bool
apple9_ra_lower_phi_edges(struct agx_apple9_vir_program *program,
                          struct agx_apple9_block *const *cfg_blocks,
                          unsigned num_blocks,
                          const struct apple9_ra_liveness_info *liveness,
                          const struct apple9_ra_spill_state *spill,
                          const uint8_t *phys,
                          const struct apple9_ra_assignment *assign,
                          unsigned reserved, unsigned bound)
{
   for (unsigned bi = 0; bi < num_blocks; ++bi) {
      struct agx_apple9_block *pred = cfg_blocks[bi];
      uint64_t actual_live[2] = {0, 0};
      U_SPARSE_BITSET_FOREACH_SET(&liveness->live_out[bi], v) {
         if (v < program->value_count &&
             !apple9_ra_value_is_mem(spill, v) &&
             phys[v] < AGX_APPLE9_GPR_COUNT)
            gpr_set(actual_live, phys[v]);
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
         .max_temp_gpr = (uint8_t)bound,
         .prefer_swap_2cycle = false,
      };
      for (unsigned r = 0; r < reserved && r < AGX_APPLE9_GPR_COUNT; ++r)
         gpr_set(edge_opts.live_gprs, r);
      if (!apple9_ra_lower_phi_edge(program, pred, NULL, assign, &edge_opts))
         return false;
   }
   return true;
}

bool
apple9_ra_lower_to_physical_vir(struct agx_apple9_vir_program *program,
                                const uint8_t *ssa_phys,
                                const struct apple9_ra_spill_state *spill,
                                const uint16_t *mem_slot, unsigned frame_words,
                                unsigned reserved, unsigned peak_gprs,
                                unsigned bound,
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
   bool ok = true;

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
            agx_apple9_track_max_phys_gpr(program, ins);
         }
         continue;
      }

      uint64_t (*pcopy_live)[2] = NULL;
      if (!a9_compute_block_pcopy_live(b, vcount, ssa_phys, spill, reserved,
                                       &pcopy_live)) {
         program->oom = true;
         ok = false;
         break;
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
               ins->wait_mask = 0;
               agx_apple9_track_max_phys_gpr(program, ins);
            } else if (ins->op == AGX_APPLE9_VIR_SPILL_LOAD) {
               ok = a9_emit_phys_spill_load(program, ins, ins->dst.value,
                                            ins->immediate, &num_spills);
               agx_apple9_vir_remove(program, ins);
            } else if (ins->op == AGX_APPLE9_VIR_SPILL_STORE) {
               ok = a9_emit_phys_spill_store(program, ins, ins->srcs[0].value,
                                             ins->immediate, false,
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
                     ok = a9_emit_phys_imm(program, ins, dst_r, imm_val[sv + c]);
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
                                                word + c, killed, &num_spills);
            } else if (!d_mem && s_mem) {
               unsigned word = mem_slot[sv];
               for (unsigned c = 0; c < w && ok; ++c)
                  ok = a9_emit_phys_spill_load(program, ins, ssa_phys[dv + c],
                                               word + c, &num_spills);
            } else {
               unsigned dw = mem_slot[dv], sw = mem_slot[sv];
               for (unsigned c = 0; c < w && ok; ++c) {
                  ok = a9_emit_phys_spill_load(program, ins, A9_COPY_REG,
                                               sw + c, &num_spills) &&
                       a9_emit_phys_spill_store(program, ins, A9_COPY_REG,
                                                dw + c, true, &num_spills);
               }
            }
            agx_apple9_vir_remove(program, ins);
            continue;
         }

         /* SSA VIR_COLLECT -> parallel copy into contiguous dest tuple. */
         if (ins->op == AGX_APPLE9_VIR_COLLECT) {
            unsigned w = ins->dst.comps;
            struct apple9_ra_copy copies[4];
            if (w > ARRAY_SIZE(copies)) {
               ok = false;
               break;
            }
            unsigned base = ssa_phys[ins->dst.value];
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
               &num_spills);
            agx_apple9_vir_remove(program, ins);
            continue;
         }

         /* SSA VIR_SPLIT -> parallel copy for any non-coalesced live lanes. */
         if (ins->op == AGX_APPLE9_VIR_SPLIT) {
            unsigned w = ins->dst.comps;
            struct apple9_ra_copy copies[8];
            if (w > ARRAY_SIZE(copies)) {
               ok = false;
               break;
            }
            unsigned sbase = ssa_phys[a9_src_at(ins, 0).value];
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
               &num_spills);
            agx_apple9_vir_remove(program, ins);
            continue;
         }

         /* SSA VIR_IMM -> rewrite in-place to physical GPR immediate. */
         if (ins->op == AGX_APPLE9_VIR_IMM) {
            ins->dst = a9_dst_gpr(ssa_phys[ins->dst.value], 1);
            ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
            ins->wait_mask = 0;
            agx_apple9_track_max_phys_gpr(program, ins);
            continue;
         }

         /* SSA VIR_ABI_RETURN -> lower abi_reg exports before returning, or
          * remove synthetic test-only KEEP_LIVE sinks. */
         if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
            if (ins->immediate == AGX_APPLE9_ABI_RETURN_KEEP_LIVE) {
               agx_apple9_vir_remove(program, ins);
               continue;
            }
            if (ins->nr_srcs > 0) {
               struct apple9_ra_copy *copies =
                  calloc(ins->nr_srcs, sizeof(*copies));
               if (!copies) {
                  program->oom = true;
                  ok = false;
                  break;
               }
               unsigned nc = 0;
               uint64_t ret_live[2] = {0, 0};
               for (unsigned r = 0; r < reserved && r < AGX_APPLE9_GPR_COUNT; ++r)
                  gpr_set(ret_live, r);
               for (unsigned s = 0; s < ins->nr_srcs; ++s) {
                  struct a9_src src = a9_src_at(ins, s);
                  if (!src.abi_reg || !a9_src_is_ssa(src))
                     continue;
                  uint32_t sv = src.value;
                  unsigned dr = src.abi_reg - 1u;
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
                                                 &num_spills);
               free(copies);
               if (!ok)
                  break;
               agx_apple9_vir_shrink_srcs(ins, 0);
            }
         }

         /* Ordinary physical machine instruction: rewrite in-place. */
         bool pub_dest = ins->dst.kind == A9_LOC_PUB;
         bool dead_scalar_dest =
            ins->dst.comps == 1 && !pub_dest && !ins->memory_volatile &&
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

         /* ZERO_HI16 clears dst[31:16] in-place. When RA did not coalesce
          * dst == src0 (e.g. src0 remains live), copy src0 into dst first. */
         if (ins->op == AGX_APPLE9_VIR_ZERO_HI16 && ins->nr_srcs == 1 &&
             a9_dst_is_gpr(ins->dst) && a9_src_is_gpr(ins->srcs[0]) &&
             ins->dst.value != ins->srcs[0].value) {
            ok = a9_emit_phys_copy(program, ins, ins->dst.value,
                                   ins->srcs[0].value, &num_copies);
            if (!ok)
               break;
            ins->srcs[0] = a9_gpr(ins->dst.value);
         }

         /* Shader-local private arrays follow the 16B-aligned spill region. */
         if (ins->op == AGX_APPLE9_VIR_PRIVATE_LOAD ||
             ins->op == AGX_APPLE9_VIR_PRIVATE_STORE)
            ins->immediate += private_base_words;

         ins->wait_mask = 0;
         if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
            ins->u.mem.device_load_index_kind =
               agx_apple9_device_load_is_pointer(ins)
                  ? AGX_APPLE9_DEVICE_LOAD_INDEX_NONE
               : a9_src_live(ins, 0)
                  ? AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR
                  : AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR;
         }

         agx_apple9_track_max_phys_gpr(program, ins);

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
      *error = program->oom
                  ? "out of memory lowering VIR instructions to physical form"
                  : "failed lowering VIR instructions to physical form";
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
   program->value_count = 0;
   program->num_cfg_blocks = 0;
   program->dependencies_finalized = false;

   if (!agx_apple9_expand_pseudos(program, error))
      return false;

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
   }

   return true;
}
