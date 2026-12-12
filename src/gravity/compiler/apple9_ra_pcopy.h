/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef APPLE9_RA_PCOPY_H
#define APPLE9_RA_PCOPY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "agx_apple9_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum 32-bit spill word slots per invocation (32 KiB). */
#define APPLE9_RA_MAX_SPILL_SLOTS 8192u

/* Default Apple9 spill/copy reserved scratch GPRs (32-bit GPR indices). */
#define APPLE9_RA_DEFAULT_COPY_REG        0u
#define APPLE9_RA_DEFAULT_SWAP_REG0       1u
#define APPLE9_RA_DEFAULT_SPILL_INDEX_REG 2u
#define APPLE9_RA_DEFAULT_SWAP_REG1       3u

enum apple9_ra_loc_kind {
   APPLE9_RA_LOC_GPR = 0,
   APPLE9_RA_LOC_MEM = 1,
   APPLE9_RA_LOC_IMM = 2,
   APPLE9_RA_LOC_UNDEF = 3,
   APPLE9_RA_LOC_HREG = 4, /* 16-bit half-register 0..191 (gpr = v >> 1, hi = v & 1) */
};

struct apple9_ra_loc {
   enum apple9_ra_loc_kind kind;
   uint32_t value; /* GPR 0..95, HREG 0..191, MEM slot 0..8191, or 32-bit imm */
};

static inline struct apple9_ra_loc
apple9_ra_loc_gpr(unsigned gpr)
{
   return (struct apple9_ra_loc){ .kind = APPLE9_RA_LOC_GPR, .value = gpr };
}

static inline struct apple9_ra_loc
apple9_ra_loc_hreg(unsigned hreg)
{
   return (struct apple9_ra_loc){ .kind = APPLE9_RA_LOC_HREG, .value = hreg };
}

static inline struct apple9_ra_loc
apple9_ra_loc_mem(unsigned slot)
{
   return (struct apple9_ra_loc){ .kind = APPLE9_RA_LOC_MEM, .value = slot };
}

static inline struct apple9_ra_loc
apple9_ra_loc_imm(uint32_t imm)
{
   return (struct apple9_ra_loc){ .kind = APPLE9_RA_LOC_IMM, .value = imm };
}

static inline struct apple9_ra_loc
apple9_ra_loc_undef(void)
{
   return (struct apple9_ra_loc){ .kind = APPLE9_RA_LOC_UNDEF, .value = 0 };
}

struct apple9_ra_copy {
   struct apple9_ra_loc dst; /* Must be GPR or MEM */
   struct apple9_ra_loc src; /* GPR, MEM, IMM, or UNDEF */
   uint8_t count;            /* 0 or 1 = scalar word; 2..8 = adjacent tuple */
};

enum apple9_ra_pcopy_op_kind {
   APPLE9_RA_PCOPY_MOV,     /* GPR<-GPR, GPR<-MEM, or MEM<-GPR (never MEM<-MEM) */
   APPLE9_RA_PCOPY_MOV_IMM, /* GPR (r0..r95) <- 32-bit immediate */
   APPLE9_RA_PCOPY_SWAP,    /* GPR <-> GPR (zero-temp cycle resolution) */
};

struct apple9_ra_pcopy_op {
   enum apple9_ra_pcopy_op_kind kind;
   struct apple9_ra_loc dst; /* For SWAP: first GPR */
   struct apple9_ra_loc src; /* For SWAP: second GPR; for MOV_IMM: IMM */
};

struct apple9_ra_pcopy_opts {
   /* 128-bit mask of GPRs whose values are live across/after the parallel copy
    * and must not be clobbered unless they are destinations of the copy. */
   uint64_t live_gprs[2];
   /* Optional 256-bit half-register live mask (used when has_live_hregs is
    * true; otherwise live_gprs[2] is expanded to both halves per GPR). */
   uint64_t live_hregs[4];
   bool has_live_hregs;
   /* Reserved scratch GPRs (e.g. COPY_REG = r0/r1, swap temp = r3), or
    * AGX_APPLE9_PHYS_INVALID if unavailable. */
   uint8_t scratch_gpr;
   uint8_t scratch_gpr2;
   /* Exclusive upper bound for hunting free temp GPRs (0 defaults to 96;
    * set live_gprs to all-ones to forbid free temp hunting). */
   uint8_t max_temp_gpr;
   /* Prefer VIR_SWAP over temp-assisted MOVs for 2-element GPR cycles even
    * when a free temp GPR is available. */
   bool prefer_swap_2cycle;
};

typedef bool (*apple9_ra_pcopy_emit_fn)(void *ctx,
                                        const struct apple9_ra_pcopy_op *op);

/* Per-SSA-value register/spill assignment view shared by phi-edge lowering
 * and post-RA validation. */
struct apple9_ra_assignment {
   /* Per-value physical GPR [0..max_gprs-1] (or AGX_APPLE9_PHYS_INVALID).
    * Optional when half_reg is provided. */
   const uint8_t *gpr;
   /* Optional per-value physical half-register [0..2*max_gprs-1] (or
    * AGX_APPLE9_PHYS_INVALID). For 32-bit values, must be even (2 * gpr). */
   const uint8_t *half_reg;
   /* Optional bitset [BITSET_WORDS(program->value_count)] marking 16-bit
    * half-register SSA values (occupied single half in half_reg[v]). */
   const BITSET_WORD *is_half;
   /* Optional bitset [BITSET_WORDS(program->value_count)] marking RA_MEM. */
   const BITSET_WORD *is_mem;
   /* Optional bitset + value table marking rematerializable immediate phi
    * sources carried directly into phi-edge lowering (never allocated a slot). */
   const BITSET_WORD *is_imm;
   const uint32_t *imm_val;
   /* Optional 32-bit spill word slot [0..max_mem_slots-1] when is_mem is set. */
   const uint16_t *mem_slot;
   /* Upper bound on spill slots (0 if no spills). */
   unsigned max_mem_slots;
   /* Optional GPR upper bound (0 defaults to agx_arch_gpr_count(program->arch)). */
   unsigned max_gprs;
   /* Optional untouched hardware-reserved low GPR prefix (e.g. 4 for G17G setup). */
   unsigned reserved_low_gprs;
   /* True if VIR_PHI edge copies have already been emitted into predecessor
    * blocks (so predecessor exit holds phi src in phi dest's location). */
   bool phis_lowered;
};

struct apple9_ra_validate_error {
   bool failed;
   bool oom;
   unsigned block_index;
   unsigned instr_index;
   char message[256];
};

/* Logical block-end helper. */
struct agx_apple9_vir_instr *
apple9_ra_block_logical_end_anchor(const struct agx_apple9_block *block);

/* Core sized GPR[96] + MEM[max_slot] parallel-copy lowerer.
 * Emits sequential primitive operations via `emit(ctx, &op)`. */
bool apple9_ra_lower_parallel_copies(const struct apple9_ra_copy *copies,
                                     unsigned num_copies,
                                     const struct apple9_ra_pcopy_opts *opts,
                                     apple9_ra_pcopy_emit_fn emit,
                                     void *ctx);

/* Lower canonical VIR_PHI edge copies for predecessor `pred` -> successor `succ`
 * right before `apple9_ra_block_logical_end_anchor(pred)`.
 * If `succ == NULL`, lowers all outgoing CFG edges of `pred`. */
bool apple9_ra_lower_phi_edge(struct agx_apple9_vir_program *program,
                              struct agx_apple9_block *pred,
                              struct agx_apple9_block *succ,
                              const struct apple9_ra_assignment *assign,
                              const struct apple9_ra_pcopy_opts *opts);

#ifdef APPLE9_RA_VALIDATE
/* Pre-RA SSA validator: checks logical CFG symmetry & reachability, strict
 * dominance of defs over uses, VIR_PHI placement at block entry + arity ==
 * num_cfg_preds, valid SSA value indices & single definition, and
 * VIR_COLLECT / VIR_SPLIT arity. */
bool apple9_ra_validate_ssa(const struct agx_apple9_vir_program *program,
                            struct apple9_ra_validate_error *err);

/* Post-RA register-file validator: compact GPR[96] + MEM[max_slot] tracking
 * across all instructions and CFG edges (including loops), kill_mask /
 * clobber / reuse_killed legality, and encoding register-class limits
 * (r0..r15, r0..r63, r0..r95, aligned contiguous tuples). */
bool apple9_ra_validate_post_ra(const struct agx_apple9_vir_program *program,
                                const struct apple9_ra_assignment *assign,
                                struct apple9_ra_validate_error *err);
#else
static inline bool
apple9_ra_validate_ssa(const struct agx_apple9_vir_program *program,
                       struct apple9_ra_validate_error *err)
{
   (void)program;
   if (err)
      err->failed = false;
   return true;
}

static inline bool
apple9_ra_validate_post_ra(const struct agx_apple9_vir_program *program,
                           const struct apple9_ra_assignment *assign,
                           struct apple9_ra_validate_error *err)
{
   (void)program;
   (void)assign;
   if (err)
      err->failed = false;
   return true;
}
#endif

#ifdef __cplusplus
}
#endif

#endif /* APPLE9_RA_PCOPY_H */
