/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AGX_APPLE9_IR_TEST_SUPPORT_H
#define AGX_APPLE9_IR_TEST_SUPPORT_H

#include <limits.h>

#include "agx_apple9_ir.h"
#include "agx_apple9_machine.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Test-only helper: lower one physical VIR instruction (including multi-insn
 * pseudos) through agx_apple9_expand_pseudos() and pack each resulting <=20B
 * hardware instruction sequentially into out_bytes. */
bool a9_test_expand_and_pack(const struct agx_apple9_vir_instr *ins,
                             const uint8_t *phys, unsigned phys_count,
                             uint8_t *out_bytes, unsigned max_bytes,
                             unsigned *out_len, unsigned *out_instrs,
                             const char **reason);

/* Test-only indexed accessors over the canonical block->instructions list. */
static inline struct agx_apple9_vir_instr *
a9_test_instr(const struct agx_apple9_vir_program *program, unsigned idx)
{
   unsigned cur = 0;
   agx_apple9_foreach_instr_global(program, _b, _ins) {
      if (cur++ == idx)
         return _ins;
   }
   return NULL;
}

static inline unsigned
a9_test_instr_pos(const struct agx_apple9_vir_program *program,
                  const struct agx_apple9_vir_instr *target)
{
   unsigned cur = 0;
   agx_apple9_foreach_instr_global(program, _b, _ins) {
      if (_ins == target)
         return cur;
      ++cur;
   }
   return UINT_MAX;
}

static inline unsigned
a9_test_block_start(const struct agx_apple9_vir_program *program,
                    const struct agx_apple9_block *target)
{
   unsigned cur = 0;
   agx_apple9_foreach_block(program, _b) {
      if (_b == target)
         return cur;
      agx_apple9_foreach_instr_in_block(_b, _ins)
         ++cur;
   }
   return UINT_MAX;
}

static inline void
a9_test_set_output(struct agx_apple9_vir_program *program, uint32_t value)
{
   agx_apple9_vir_add_live_out(program, value);
}

static inline uint32_t
a9_test_output(const struct agx_apple9_vir_program *program)
{
   const struct agx_apple9_vir_instr *ret = NULL;
   agx_apple9_foreach_instr_global(program, _b, _ins) {
      if (_ins->op == AGX_APPLE9_VIR_ABI_RETURN && _ins->nr_srcs > 0)
         ret = _ins;
   }
   if (!ret)
      return AGX_APPLE9_VREG_INVALID;
   struct a9_src s = a9_src_at(ret, ret->nr_srcs - 1u);
   return a9_src_is_reg(s) ? s.value : AGX_APPLE9_VREG_INVALID;
}

#ifdef __cplusplus
}
#endif

#endif
