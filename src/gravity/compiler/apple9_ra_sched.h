/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef APPLE9_RA_SCHED_H
#define APPLE9_RA_SCHED_H

#include <stdbool.h>
#include <stdint.h>
#include "util/bitset.h"
#include "util/macros.h"
#include "util/sparse_bitset.h"
#include "agx_apple9_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

struct apple9_ra_spill_state;

/* Implicit hardware resource classes modeled by the native VIR DAG scheduler. */
enum apple9_ra_sched_resource {
   APPLE9_RA_SCHED_STATE       = BITFIELD_BIT(0),
   APPLE9_RA_SCHED_MEM_DEVICE  = BITFIELD_BIT(1),
   APPLE9_RA_SCHED_MEM_SHARED  = BITFIELD_BIT(2),
   APPLE9_RA_SCHED_MEM_PRIVATE = BITFIELD_BIT(3),
   APPLE9_RA_SCHED_PUBLICATION = BITFIELD_BIT(4),
   APPLE9_RA_SCHED_TILE        = BITFIELD_BIT(5),
   APPLE9_RA_SCHED_MESH        = BITFIELD_BIT(6),
   APPLE9_RA_SCHED_PREDICATE   = BITFIELD_BIT(7),
   APPLE9_RA_SCHED_MEMORY      = APPLE9_RA_SCHED_MEM_DEVICE |
                                 APPLE9_RA_SCHED_MEM_SHARED |
                                 APPLE9_RA_SCHED_MEM_PRIVATE,
   APPLE9_RA_SCHED_ALL         = BITFIELD_MASK(8),
};

/* Native VIR CFG liveness output (32-bit GPR SSA units, indexed by
 * block->cfg_index for active logical CFG blocks). */
struct apple9_ra_liveness_info {
   void *mem_ctx;
   unsigned num_cfg_blocks;
   unsigned value_count;
   struct u_sparse_bitset *live_in;
   struct u_sparse_bitset *live_out;
   unsigned *block_peak_gprs;
   unsigned peak_live_gprs;
};

/* Tuning options for the native VIR pressure / latency / resource scheduler. */
struct apple9_ra_sched_options {
   /* Enable tier-aware latency-hiding scheduling using
    * apple9_ra_dependency_delay(). When false, optimizes strictly for minimum
    * 32-bit GPR register pressure. */
   bool latency;
   /* Output: largest peak 32-bit GPR pressure increase rejected across blocks. */
   unsigned rejected_pressure_increase;
   /* Optional output: when non-NULL, transfers ownership of the post-schedule
    * CFG liveness info to the caller (initialized on success; destroy with
    * apple9_ra_liveness_finish) instead of freeing and recomputing it. */
   struct apple9_ra_liveness_info *liveness_out;
};

void apple9_ra_liveness_init(struct apple9_ra_liveness_info *info);
void apple9_ra_liveness_finish(struct apple9_ra_liveness_info *info);

/* Resolved register-bank and contiguity contract for a VIR operand group
 * (one destination tuple or one contiguous source group starting at
 * `source`). Shared across RA scheduling, assignment, and validation. */
struct apple9_ra_operand_group {
   uint8_t width;      /* Contiguous 32-bit GPR count (1 for scalar). */
   uint8_t min_gpr;    /* Inclusive minimum base 32-bit GPR. */
   uint8_t max_gpr;    /* Inclusive maximum base 32-bit GPR (<= 96 - width). */
   uint8_t align_gprs; /* Power-of-two base GPR alignment (>= 1). */
   bool clobber;       /* Hardware overwrites this source group at issue. */
   bool reuse_killed;  /* Destination may reuse a killed non-clobber source GPR. */
   const struct agx_apple9_operand_constraint *constraint;
};

/* Five independently schedulable Apple9 (G16G) execution pipelines measured on
 * silicon (70%..97% concurrent dual-issue overlap across distinct pipes). */
enum apple9_ra_exec_pipe {
   APPLE9_RA_PIPE_NONE = 0,
   APPLE9_RA_PIPE_MAIN,  /* 128-wide FP32/FP16/INT-add/logic/select/0xCF MMA */
   APPLE9_RA_PIPE_IMUL,  /* 32-wide quarter-rate IMAD / IMUL_WIDE */
   APPLE9_RA_PIPE_SHIFT, /* 32-wide quarter-rate ISHL / USHR / ISHR / EXTR */
   APPLE9_RA_PIPE_SFU,   /* 32-wide quarter-rate SFU */
   APPLE9_RA_PIPE_MEM,   /* Load / store / texture / shared / tile / iter */
};

/* Shared VIR RA classification, operand-group, and latency helpers. */
bool apple9_ra_after_logical_end(const struct agx_apple9_vir_instr *ins);
bool apple9_ra_is_publication_instr(const struct agx_apple9_vir_instr *ins);
bool apple9_ra_is_publication_val(const struct agx_apple9_vir_program *p,
                                  uint32_t value);
bool apple9_ra_async(const struct agx_apple9_vir_instr *ins);
bool apple9_ra_reads_sources_at_issue(const struct agx_apple9_vir_instr *ins);
unsigned apple9_ra_source_width(const struct agx_apple9_vir_instr *ins,
                                unsigned source);
const struct agx_apple9_operand_constraint *
apple9_ra_source_constraint(const struct agx_apple9_vir_instr *ins,
                            unsigned source);
struct apple9_ra_operand_group
apple9_ra_source_group(const struct agx_apple9_vir_instr *ins,
                       unsigned source);
struct apple9_ra_operand_group
apple9_ra_dest_group(const struct agx_apple9_vir_instr *ins);
void apple9_ra_schedule_resources(const struct agx_apple9_vir_instr *ins,
                                  uint32_t *reads, uint32_t *writes);
unsigned apple9_ra_dependency_delay(const struct agx_apple9_vir_instr *ins);
enum apple9_ra_exec_pipe
apple9_ra_exec_pipe(const struct agx_apple9_vir_instr *ins);

/* Native VIR partial dead code elimination (full pre-RA or post-spill). */
bool apple9_ra_dce(struct agx_apple9_vir_program *p);
bool apple9_ra_dce_ex(struct agx_apple9_vir_program *p, bool post_spill_only);

/* Unified CFG liveness engine modes shared by scheduling, spilling, spill
 * coalescing, and post-RA validation. */
enum apple9_ra_liveness_mode {
   APPLE9_RA_LIVENESS_GPR,
   APPLE9_RA_LIVENESS_SPILL,
   APPLE9_RA_LIVENESS_MEM,
   APPLE9_RA_LIVENESS_VALIDATE,
};

struct apple9_ra_liveness_config {
   enum apple9_ra_liveness_mode mode;
   struct agx_apple9_block *const *cfg_blocks;
   unsigned num_blocks;
   const BITSET_WORD *pub_defs;
   const BITSET_WORD *direct_lanes;
   const struct apple9_ra_spill_state *spill_state;
   const uint32_t *mem_nodes;
   bool skip_mem;
   bool set_kills;
   struct apple9_ra_liveness_info *gpr_out;
   BITSET_WORD *flat_live_in;
   BITSET_WORD *flat_live_out;
   unsigned flat_live_words;
};

bool apple9_ra_liveness_run(struct agx_apple9_vir_program *p,
                            const struct apple9_ra_liveness_config *cfg);

/* Native VIR sparse-bitset CFG liveness, kill_mask, and peak 32-bit GPR
 * pressure analysis. `out` is initialized by this call (destroy with
 * apple9_ra_liveness_finish); `out` may be NULL if only kill_mask and
 * p->peak_live_gprs are needed. */
bool apple9_ra_liveness(struct agx_apple9_vir_program *p,
                        struct apple9_ra_liveness_info *out);

/* Shared incremental liveness helpers used by the intra-block DAG scheduler. */
bool apple9_ra_sparse_bitset_init_checked(struct u_sparse_bitset *s,
                                          unsigned num_bits, void *mem_ctx);
bool apple9_ra_sparse_bitset_set_checked(struct u_sparse_bitset *s,
                                         unsigned bit);
bool apple9_ra_sparse_bitset_dup_checked(struct u_sparse_bitset *dst,
                                         struct u_sparse_bitset *src,
                                         void *mem_ctx);
bool apple9_ra_build_defs_and_pub_mask(const struct agx_apple9_vir_program *p,
                                       void *mem_ctx,
                                       struct agx_apple9_vir_instr ***defs_out,
                                       BITSET_WORD **pub_defs_out);
unsigned apple9_ra_liveness_step_instr(const struct agx_apple9_vir_program *p,
                                       struct agx_apple9_vir_instr *const *defs,
                                       const BITSET_WORD *pub_defs,
                                       BITSET_WORD *live,
                                       struct agx_apple9_vir_instr *ins,
                                       bool update_kill_mask,
                                       unsigned *cur_live);
void apple9_ra_flat_bitset_clear_instr_vals(
   const struct agx_apple9_vir_program *p,
   struct agx_apple9_vir_instr *const *defs, BITSET_WORD *bits,
   const struct agx_apple9_vir_instr *ins);
void apple9_ra_flat_bitset_clear_block_vals(
   const struct agx_apple9_vir_program *p,
   struct agx_apple9_vir_instr *const *defs, BITSET_WORD *bits,
   struct u_sparse_bitset *live_out, struct agx_apple9_block *blk);
bool apple9_ra_liveness_collect_instr_live(
   const struct agx_apple9_vir_program *p,
   struct agx_apple9_vir_instr *const *defs, const BITSET_WORD *bits,
   const struct agx_apple9_vir_instr *ins, struct u_sparse_bitset *out);

/* Native VIR intra-block pressure / latency / resource DAG scheduler. */
bool apple9_ra_pressure_schedule_opts(struct agx_apple9_vir_program *p,
                                      struct apple9_ra_sched_options *opts);

#ifdef __cplusplus
}
#endif

#endif /* APPLE9_RA_SCHED_H */
