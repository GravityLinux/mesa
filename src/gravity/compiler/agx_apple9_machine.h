/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AGX_APPLE9_MACHINE_H
#define AGX_APPLE9_MACHINE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Apple9 uses two independently addressable 16-bit halves per 32-bit GPR.
 * Hardware publication encodings are 8-bit (cr0..cr255). */
#define AGX_APPLE9_PUBLICATION_COUNT             256
#define AGX_APPLE9_ALLOCATABLE_PUBLICATION_COUNT 256
#define AGX_APPLE9_GPR_COUNT                     96
#define AGX_APPLE9_UNIFORM_COUNT                 256
#define AGX_APPLE9_HALF_REGISTER_COUNT           (2 * AGX_APPLE9_GPR_COUNT)

/* Compact scratch encodings have different address ranges. */
#define AGX_APPLE9_FILL_WORD_COUNT 1024
#define AGX_APPLE9_SAVE_WORD_COUNT 2048

enum agx_apple9_register_file {
   AGX_APPLE9_FILE_NONE = 0,
   AGX_APPLE9_FILE_GPR = 1 << 0,
   AGX_APPLE9_FILE_UNIFORM = 1 << 1,
   AGX_APPLE9_FILE_IMMEDIATE = 1 << 2,
};

enum agx_apple9_width {
   AGX_APPLE9_WIDTH_16 = 1 << 0,
   AGX_APPLE9_WIDTH_32 = 1 << 1,
   AGX_APPLE9_WIDTH_64 = 1 << 2,
};

/*
 * Apple9 instructions encode pending-result dependencies in one of nine
 * physical layouts. VIR stores a 6-bit wait_mask (bits 0..5 = slots 1..6);
 * packing translates it into either a binary slot index (popcount <= 1) or a
 * 6-bit bitmask.
 */
enum agx_apple9_dependency_layout {
   AGX_APPLE9_DEPENDENCY_NONE = 0,
   AGX_APPLE9_DEPENDENCY_INDEX_29_31,
   AGX_APPLE9_DEPENDENCY_INDEX_39_41,
   AGX_APPLE9_DEPENDENCY_INDEX_45_47,
   AGX_APPLE9_DEPENDENCY_INDEX_61_63,
   AGX_APPLE9_DEPENDENCY_MASK_12_17,
   AGX_APPLE9_DEPENDENCY_MASK_39_41_148_150,
   AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63,
   AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79,
   AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95,
};

/*
 * Pending producers grouped by what a completion barrier must order against.
 * Memory results are device, private and threadgroup loads and returning
 * atomics. Publications are scalar exports, consumed only through
 * their readers' dependency fields. Everything else (fixed producers such as
 * system values and mesh control, texture reads, scratch traffic, tile
 * loads) is "other".
 */
enum agx_apple9_completion_class {
   AGX_APPLE9_COMPLETION_MEMORY = 1 << 0,
   AGX_APPLE9_COMPLETION_PUBLICATION = 1 << 1,
   AGX_APPLE9_COMPLETION_OTHER = 1 << 2,
   AGX_APPLE9_COMPLETION_TEXTURE = 1 << 3,
   AGX_APPLE9_COMPLETION_IMAGE_STORE = 1 << 4,
};

#ifdef __cplusplus
}
#endif

#endif
