/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "util/macros.h"

#ifdef __cplusplus
extern "C" {
#endif

/* clang-format off */
enum agx_compiler_dbg {
   AGX_DBG_NOVALIDATE  = BITFIELD_BIT(0),
   AGX_DBG_SPILL       = BITFIELD_BIT(1),
};
/* clang-format on */

uint64_t agx_get_compiler_debug(void);

#ifdef __cplusplus
} /* extern C */
#endif
