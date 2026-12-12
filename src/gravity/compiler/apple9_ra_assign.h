/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef APPLE9_RA_ASSIGN_H
#define APPLE9_RA_ASSIGN_H

#include <stdbool.h>
#include <stdint.h>

#include "agx_apple9_ir.h"
#include "apple9_ra_pcopy.h"

struct apple9_ra_liveness_info;

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Configuration options for the native Apple9/Apple10 SSA register allocator
 * operating directly on struct agx_apple9_vir_program in 16-bit half-register
 * units on Apple9 (0..191 half-regs / 0..95 GPRs) and 32-bit GPR units on
 * Apple10 (0..125 GPRs; G17G setup: 0..27) + RA_MEM spill frame words
 * (0..8191 = 32 KiB max).
 */
struct apple9_ra_assign_options {
   /* Target GPU architecture (AGX_ARCH_APPLE9 default). */
   enum agx_arch arch;

   /* Maximum 32-bit GPR budget (0 defaults to agx_arch_gpr_count(arch)). */
   unsigned max_gprs;

   /* Permanently reserved 32-bit RA scratch GPRs (placed immediately above
    * reserved_low_gprs, used as copy bridge / swap / spill index temps).
    * When spilling occurs, up to APPLE9_RA_SPILL_RESERVED_GPRS (3, shrinking
    * to 2 when frame_words < arch compact fill threshold) are reserved. */
   unsigned reserved_gprs;

   /* Hardware-reserved low GPR prefix (e.g. 4 for G17G setup r0..r3) that the
    * allocator and parallel-copy lowerer must leave completely untouched. */
   unsigned reserved_low_gprs;

   /* Reject spilling (e.g. G17G setup programs with no scratch frame). */
   bool no_spill;

   /* Enable tier-aware latency-hiding scheduling in
    * apple9_ra_pressure_schedule_opts(). */
   bool latency_schedule;

   /* Run apple9_ra_validate_ssa() before scheduling/assignment and
    * apple9_ra_validate_post_ra() after phi-edge lowering. */
   bool validate;

   /* Skip intra-block pressure/latency scheduling. */
   bool skip_schedule;

   /* Force the spiller to run even when natural GPR demand fits in max_gprs
    * (clamps the GPR budget to the minimum legal ceiling). */
   bool force_spill;

   /* Extra free GPR headroom reserved in the spiller below max_gprs (0 by
    * default). Used when extreme spilling shaders need temporary registers
    * for post-spill tuple re-collection or constrained eviction. */
   unsigned spill_headroom;
};

struct apple9_ra_assign_result {
   /* Human-readable error message when apple9_ra_allocate_native() fails. */
   const char *error;

   /* Detailed validator diagnostic when opts->validate catches an error. */
   struct apple9_ra_validate_error validate_err;

   /* Allocation summary metrics. */
   unsigned max_phys_gpr;        /* Highest 32-bit GPR assigned */
   unsigned peak_live_gprs;      /* Peak live 32-bit GPR count */
   unsigned reserved_gprs;       /* Reserved GPR count used (incl. low prefix) */
   unsigned spill_slots;         /* 32-bit spill word count (excl. atomic base) */
   unsigned scratch_size;        /* Total per-invocation scratch bytes (16B aligned) */
   unsigned num_copies_emitted;  /* Physical GPR moves + swaps emitted */
   unsigned num_spills_emitted;  /* Physical spill stores + loads emitted */
   bool has_spills;              /* True if any RA_MEM spill occurred */
   bool needs_spill_headroom;    /* True if eviction ran out of free GPRs */
};

static inline struct apple9_ra_assign_options
apple9_ra_assign_default_options(void)
{
   return (struct apple9_ra_assign_options){
      .arch = AGX_ARCH_APPLE9,
      .max_gprs = 0,
   };
}

static inline struct apple9_ra_assign_options
apple9_ra_assign_default_options_for_arch(enum agx_arch arch)
{
   return (struct apple9_ra_assign_options){
      .arch = arch,
      .max_gprs = agx_arch_gpr_count(arch),
   };
}

/*
 * End-to-end native Apple9 SSA register allocator driver:
 *   1. Logical CFG construction + canonical variable-arity VIR_PHI lowering
 *   2. Multi-word tuple canonicalization (16-entry intra-block read-only reuse
 *      cache + retain_mask) and AGX_APPLE9_OPERAND_CLOBBER copy insertion
 *   3. Pre-RA DCE + optional pre-RA SSA validation + pressure/latency schedule
 *   4. Demand check -> Braun-Hack spilling + SSA repair + DSATUR spill-home
 *      coloring (respecting 16 B returning-device-atomic frame reservation)
 *   5. Liveness (live_in / live_out / kill_mask)
 *   6. Dominance-order half-register / GPR SSA register assignment (phi_web
 *      coalescing, on-demand encoding constraints, compact_alu preference,
 *      reuse_killed, aligned tuples, acyclic SSA live-range splitting)
 *   7. Parallel-copy phi-edge lowering + optional post-RA register-file check
 *   8. Physical VIR lowering (IOR copies, 3-IXOR swaps, SPILL_LOAD/SPILL_STORE
 *      and high-offset PRIVATE_LOAD/PRIVATE_STORE using COPY_REG=1 and
 *      SPILL_INDEX_REG=2, skipping COPY_REG on killed SAVE, ABI_RETURN exports,
 *      empty-else cleanup, and physical scoreboard finalization)
 */
bool apple9_ra_allocate_native(struct agx_apple9_vir_program *program,
                               const struct apple9_ra_assign_options *opts,
                               struct apple9_ra_assign_result *result);

/* CFG-aware physical scoreboard & barrier finalizer (defined in
 * apple9_ra_scoreboard.c, shared with apple9_ra_allocate_native). */
bool agx_apple9_schedule_physical(struct agx_apple9_vir_program *program,
                                  const char **reason);

/* Pre-pack wait legalizer (defined in apple9_ra_scoreboard.c): splits any
 * unencodable wait_mask (NONE or multi-slot INDEX) into a preceding 2-byte
 * VIR_WAIT and coalesces adjacent VIR_WAIT instructions. */
bool agx_apple9_legalize_waits(struct agx_apple9_vir_program *program,
                               const char **reason);

/* Post-RA per-block backward next-use pass setting a9_src.cache only on
 * short-reuse live GPR reads (controlled by AGX_APPLE9_RCACHE_DIST, default 6). */
void apple9_ra_assign_rcache_with_dist(struct agx_apple9_vir_program *program,
                                       uint32_t max_dist);
void apple9_ra_assign_rcache(struct agx_apple9_vir_program *program);

/* Post-RA Apple10 MMA16 chain pass (defined in apple9_ra_scoreboard.c): sets
 * u.mma16.chain = true on accumulating VIR_MMA16 instructions followed in the
 * same block by another VIR_MMA16 accumulating into the same D register. */
void apple10_mark_mma16_chains(struct agx_apple9_vir_program *program);

#ifdef __cplusplus
}
#endif

#endif /* APPLE9_RA_ASSIGN_H */
