/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 *
 * Shared internal helpers for Apple9 native SSA register assignment and
 * physical VIR lowering.
 */

#ifndef APPLE9_RA_INTERNAL_H
#define APPLE9_RA_INTERNAL_H

#include "apple9_ra_assign.h"
#include "apple9_ra_pcopy.h"
#include "apple9_ra_sched.h"
#include "apple9_ra_spill.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

/* Canonical physical VIR scratch constants. */
#define A9_COPY_REG        APPLE9_RA_DEFAULT_COPY_REG
#define A9_SPILL_INDEX_REG APPLE9_RA_DEFAULT_SPILL_INDEX_REG
#define A9_SPILL_TAG       6u

/* =========================================================================
 * 96-bit GPR bitset helpers (2 uint64_t words, zero heap allocations)
 * ========================================================================= */

static inline bool
gpr_test(const uint64_t m[2], unsigned r)
{
   assert(r < AGX_APPLE9_GPR_COUNT);
   return ((m[r >> 6] >> (r & 63u)) & 1ull) != 0;
}

static inline void
gpr_set(uint64_t m[2], unsigned r)
{
   assert(r < AGX_APPLE9_GPR_COUNT);
   m[r >> 6] |= 1ull << (r & 63u);
}

static inline void
gpr_clear(uint64_t m[2], unsigned r)
{
   assert(r < AGX_APPLE9_GPR_COUNT);
   m[r >> 6] &= ~(1ull << (r & 63u));
}

static inline void
gpr_set_range(uint64_t m[2], unsigned r, unsigned count)
{
   for (unsigned i = 0; i < count; ++i)
      gpr_set(m, r + i);
}

static inline bool
gpr_test_range(const uint64_t m[2], unsigned r, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      if (gpr_test(m, r + i))
         return true;
   }
   return false;
}

/* =========================================================================
 * 192-bit half-register bitset helpers (3 uint64_t words, zero heap allocs)
 * Half-register index h in 0..191: gpr = h >> 1, hi = h & 1.
 * ========================================================================= */

static inline bool
hreg_test(const uint64_t m[3], unsigned h)
{
   assert(h < AGX_APPLE9_HALF_REGISTER_COUNT);
   return ((m[h >> 6] >> (h & 63u)) & 1ull) != 0;
}

static inline void
hreg_set(uint64_t m[3], unsigned h)
{
   assert(h < AGX_APPLE9_HALF_REGISTER_COUNT);
   m[h >> 6] |= 1ull << (h & 63u);
}

static inline void
hreg_clear(uint64_t m[3], unsigned h)
{
   assert(h < AGX_APPLE9_HALF_REGISTER_COUNT);
   m[h >> 6] &= ~(1ull << (h & 63u));
}

static inline void
hreg_set_range(uint64_t m[3], unsigned h, unsigned count)
{
   for (unsigned i = 0; i < count; ++i)
      hreg_set(m, h + i);
}

static inline void
hreg_clear_range(uint64_t m[3], unsigned h, unsigned count)
{
   for (unsigned i = 0; i < count; ++i)
      hreg_clear(m, h + i);
}

static inline bool
hreg_test_range(const uint64_t m[3], unsigned h, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      if (hreg_test(m, h + i))
         return true;
   }
   return false;
}

static inline void
hreg_set_gpr(uint64_t m[3], unsigned r)
{
   assert(r < AGX_APPLE9_GPR_COUNT);
   hreg_set(m, r * 2u);
   hreg_set(m, r * 2u + 1u);
}

static inline void
hreg_clear_gpr(uint64_t m[3], unsigned r)
{
   assert(r < AGX_APPLE9_GPR_COUNT);
   hreg_clear(m, r * 2u);
   hreg_clear(m, r * 2u + 1u);
}

static inline bool
hreg_test_gpr_any(const uint64_t m[3], unsigned r)
{
   assert(r < AGX_APPLE9_GPR_COUNT);
   return hreg_test(m, r * 2u) || hreg_test(m, r * 2u + 1u);
}

void
apple9_ra_compute_half_values(const struct agx_apple9_vir_program *program,
                              BITSET_WORD *is_half);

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
                          bool has_half_mem);

bool
apple9_ra_lower_to_physical_vir(struct agx_apple9_vir_program *program,
                                const uint8_t *ssa_phys_hreg,
                                const BITSET_WORD *is_half,
                                const struct apple9_ra_spill_state *spill,
                                const uint16_t *mem_slot, unsigned frame_words,
                                unsigned reserved, unsigned peak_gprs,
                                unsigned bound, bool has_half_mem,
                                struct apple9_ra_assign_result *result,
                                const char **error);

#endif /* APPLE9_RA_INTERNAL_H */
