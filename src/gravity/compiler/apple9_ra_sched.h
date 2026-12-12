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

/* Native VIR CFG liveness output (half-register-aware GPR SSA pressure,
 * indexed by block->cfg_index for active logical CFG blocks). */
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
    * register pressure (in 16-bit half-register units on Apple9, 32-bit GPRs
    * on Apple10). */
   bool latency;
   /* Optional GPR budget override (0 defaults to agx_arch_gpr_count(p->arch)). */
   unsigned max_gprs;
   /* Output: largest peak GPR pressure increase rejected across blocks
    * (rounded up from half-register units to 32-bit GPRs). */
   unsigned rejected_pressure_increase;
   /* Optional output: when non-NULL, transfers ownership of the post-schedule
    * CFG liveness info to the caller (initialized on success; destroy with
    * apple9_ra_liveness_finish) instead of freeing and recomputing it. */
   struct apple9_ra_liveness_info *liveness_out;
};

void apple9_ra_liveness_init(struct apple9_ra_liveness_info *info);
void apple9_ra_liveness_finish(struct apple9_ra_liveness_info *info);

/* Resolved contiguity, alignment, max-GPR, tie, and reuse contract for a VIR
 * operand group (one destination tuple or one contiguous source group starting
 * at `source`). Shared across RA scheduling, assignment, and validation. */
struct apple9_ra_operand_group {
   uint8_t width;      /* Contiguous 32-bit GPR count (1 for scalar). */
   uint8_t align;      /* Power-of-2 GPR alignment (1, 2, 4, or 8). */
   uint8_t max_gpr;    /* Inclusive max GPR for the tuple (0 = uncapped). */
   bool clobber;       /* Hardware overwrites this source group at issue. */
   bool reuse_killed;  /* Destination may reuse a killed non-clobber source GPR. */
   int8_t tie_src;     /* Dest tied in-place to source group at `tie_src` (-1 = none). */
};

/* Shared VIR RA classification, operand-group, and latency helpers. */
unsigned apple9_ra_source_width(const struct agx_apple9_vir_instr *ins,
                                unsigned source);
struct apple9_ra_operand_group
apple9_ra_source_group_arch(enum agx_arch arch,
                            const struct agx_apple9_vir_instr *ins,
                            unsigned source);
struct apple9_ra_operand_group
apple9_ra_dest_group_arch(enum agx_arch arch,
                          const struct agx_apple9_vir_instr *ins);
struct apple9_ra_operand_group
apple9_ra_source_group(const struct agx_apple9_vir_instr *ins,
                       unsigned source);
struct apple9_ra_operand_group
apple9_ra_dest_group(const struct agx_apple9_vir_instr *ins);
unsigned apple9_ra_dependency_delay(const struct agx_apple9_vir_instr *ins);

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
   const BITSET_WORD *is_half;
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

/* Native VIR sparse-bitset CFG liveness, kill_mask, and half-register-aware
 * peak GPR pressure analysis. `out` is initialized by this call (destroy with
 * apple9_ra_liveness_finish); `out` may be NULL if only kill_mask and
 * p->peak_live_gprs are needed. */
bool apple9_ra_liveness(struct agx_apple9_vir_program *p,
                        struct apple9_ra_liveness_info *out);

/* Shared VIR_SPLIT-aware source-lane iteration helpers. */
static inline unsigned
apple9_ra_instr_src_count(const struct agx_apple9_vir_program *p,
                          struct agx_apple9_vir_instr *const *defs,
                          const struct agx_apple9_vir_instr *ins)
{
   if (ins->op != AGX_APPLE9_VIR_SPLIT)
      return agx_apple9_vir_nr_srcs(ins);
   if (agx_apple9_vir_nr_srcs(ins) == 0)
      return 0;
   if (ins->dst.comps > 1 && agx_apple9_vir_nr_srcs(ins) >= ins->dst.comps)
      return ins->dst.comps;
   uint32_t src0 = agx_apple9_vir_src(ins, 0);
   if (src0 == AGX_APPLE9_VREG_INVALID || src0 >= p->value_count)
      return 0;
   const struct agx_apple9_vir_instr *def =
      defs ? defs[src0] : agx_apple9_definition(p, src0);
   if (def && a9_dst_valid(def->dst) && def->dst.value == src0 &&
       def->dst.comps > 1)
      return MIN3((unsigned)ins->dst.comps, (unsigned)def->dst.comps,
                  p->value_count - src0);
   return 1;
}

static inline uint32_t
apple9_ra_instr_src_val(const struct agx_apple9_vir_instr *ins, unsigned idx)
{
   if (ins->op == AGX_APPLE9_VIR_SPLIT &&
       !(ins->dst.comps > 1 && agx_apple9_vir_nr_srcs(ins) >= ins->dst.comps))
      return agx_apple9_vir_src(ins, 0) + idx;
   return agx_apple9_vir_src(ins, idx);
}

/* Shared incremental liveness helpers used by the intra-block DAG scheduler. */
bool apple9_ra_sparse_bitset_init_checked(struct u_sparse_bitset *s,
                                          unsigned num_bits, void *mem_ctx);
bool apple9_ra_sparse_bitset_set_checked(struct u_sparse_bitset *s,
                                         unsigned bit);
bool apple9_ra_build_defs_and_pub_mask(const struct agx_apple9_vir_program *p,
                                       void *mem_ctx,
                                       struct agx_apple9_vir_instr ***defs_out,
                                       BITSET_WORD **pub_defs_out);
unsigned apple9_ra_liveness_step_instr(const struct agx_apple9_vir_program *p,
                                       struct agx_apple9_vir_instr *const *defs,
                                       const BITSET_WORD *pub_defs,
                                       const BITSET_WORD *is_half,
                                       BITSET_WORD *live,
                                       struct agx_apple9_vir_instr *ins,
                                       bool update_kill_mask,
                                       unsigned *cur_live_hregs);
void apple9_ra_flat_bitset_clear_instr_vals(
   const struct agx_apple9_vir_program *p,
   struct agx_apple9_vir_instr *const *defs, BITSET_WORD *bits,
   const struct agx_apple9_vir_instr *ins);
void apple9_ra_flat_bitset_clear_block_vals(
   const struct agx_apple9_vir_program *p,
   struct agx_apple9_vir_instr *const *defs, BITSET_WORD *bits,
   struct u_sparse_bitset *live_out, struct agx_apple9_block *blk);

/* Exact half-register-aware GPR demand calculation (for spilling & budget decisions). */
unsigned apple9_ra_calc_gpr_demand(const struct agx_apple9_vir_program *program,
                                   const struct apple9_ra_liveness_info *liveness,
                                   const struct apple9_ra_spill_state *spill,
                                   unsigned reserved,
                                   unsigned *min_single_insn_out);

/* Native VIR intra-block pressure / latency / resource DAG scheduler. */
bool apple9_ra_pressure_schedule_opts(struct agx_apple9_vir_program *p,
                                      struct apple9_ra_sched_options *opts);

#ifdef __cplusplus
}
#endif

#endif /* APPLE9_RA_SCHED_H */
