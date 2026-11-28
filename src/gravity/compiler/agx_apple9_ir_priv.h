/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AGX_APPLE9_IR_PRIV_H
#define AGX_APPLE9_IR_PRIV_H

#include "agx_apple9_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Internal VIR helpers shared between agx_apple9_ir.c and agx_apple9_pack.c. */

struct agx_apple9_use_analysis {
   bool valid;
   struct agx_apple9_vir_instr **definitions;
   struct agx_apple9_use **first, **last;
   struct agx_apple9_use *uses;
};

static inline bool
agx_apple9_device_load_slot_valid(enum agx_apple9_scoreboard_slot slot)
{
   return slot >= AGX_APPLE9_SCOREBOARD_SLOT_1 &&
          slot <= AGX_APPLE9_SCOREBOARD_SLOT_6;
}

bool agx_apple9_local_type_valid(bool is_private, unsigned components,
                                 unsigned bits, unsigned *gprs_out);

bool agx_apple9_subgroup_reduce_valid(enum agx_apple9_subgroup_reduce_op op,
                                      unsigned bits, bool prefix_exclusive);

bool agx_apple9_mma_flags_valid(uint32_t flags);

bool agx_apple9_atomic_op_valid(enum agx_apple9_atomic_op op);

unsigned agx_apple9_vir_dest_components(
   const struct agx_apple9_vir_instr *instruction);

#ifdef __cplusplus
}
#endif

#endif /* AGX_APPLE9_IR_PRIV_H */
