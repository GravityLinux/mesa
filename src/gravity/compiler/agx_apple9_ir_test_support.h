/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AGX_APPLE9_IR_TEST_SUPPORT_H
#define AGX_APPLE9_IR_TEST_SUPPORT_H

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

#ifdef __cplusplus
}
#endif

#endif
