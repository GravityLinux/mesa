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

/* Test-only helper (defined in agx_apple9_ir_test_support.c): validate all
 * GPR operands in descriptor order. */
bool agx_apple9_encoding_accepts_gpr_tuple(enum agx_apple9_encoding encoding,
                                           const unsigned *gprs,
                                           unsigned operand_count,
                                           unsigned bits);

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

#ifdef __cplusplus
}
#endif

#endif
