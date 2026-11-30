/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AGX_APPLE10_PACK_H
#define AGX_APPLE10_PACK_H

#include <stdbool.h>
#include <stdint.h>

#include "agx_apple9_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum 32-bit GPR index on Apple10 (G17G): r0..r125. */
#define AGX_APPLE10_MAX_GPR (AGX_APPLE10_GPR_COUNT - 1u)

#define AGX_APPLE10_MMA16_BYTES 10u

/* Apple10 (G17G) 16x16x16 SIMD-group MMA (neural accelerator).
 * D is 8 registers (8-aligned), A is 4 registers (float, 4-aligned) or
 * 2 registers (8-bit int, 2-aligned), B is 4 or 2 registers (4-aligned). */
struct agx_apple10_mma16 {
   unsigned dst, a, b;
   enum agx_apple10_mma16_type a_type, b_type;
   bool accumulate;
   bool chain;
   bool release_a, release_b;
   uint8_t wait_mask;
};

bool agx_apple10_handles(const struct agx_apple9_vir_instr *I);

enum agx_apple9_dependency_layout
agx_apple10_dependency_layout(const struct agx_apple9_vir_instr *I);

bool agx_apple10_pack(const struct agx_apple9_vir_instr *I,
                      struct agx_apple9_packed_instruction *packed,
                      const char **reason);

bool agx_apple10_encode_branch(uint8_t bytes[10], bool any,
                               int64_t displacement);

bool agx_apple10_encode_mma16(uint8_t bytes[AGX_APPLE10_MMA16_BYTES],
                              const struct agx_apple10_mma16 *m);

/* Deferred image-store join mode:
 * 0 = immediate texture fence after every image store,
 * 1 = defer join until operand reuse or ordering point,
 * 2 = split join (default: register join on reuse, full fence at ordering). */
unsigned agx_apple10_store_join_mode(void);

void agx_apple10_pack_store_join(struct agx_apple9_packed_instruction *packed,
                                 bool full);

#ifdef __cplusplus
}
#endif

#endif
