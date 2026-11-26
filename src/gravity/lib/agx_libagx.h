/*
 * Copyright 2022 Alyssa Rosenzweig
 * Copyright 2026 Niklas Sheth
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "compiler/nir/nir.h"

#ifndef AGX_LIBAGX_METADATA_ONLY
#include <stdbool.h>
#include <stdint.h>
#include "gravity/compiler/agx_apple9_profile.h"
#include "util/simple_mtx.h"
#include "agx_bo.h"
#include "libagx_shaders.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Build tools may be 64-bit while the driver is 32-bit. Never embed a raw
 * shader_info here: its pointers and padding have different sizes. The NIR
 * metadata is followed by a NIR function stream, without shader-global state.
 * These kernel properties supplement gathered instruction information.
 */
/* Magic "AGX" plus format version 1. Bump when the metadata or stream changes. */
#define AGX_APPLE9_LIBAGX_FORMAT 0x41475801u

struct agx_apple9_libagx_metadata {
   uint32_t format;
   uint32_t workgroup_size[3];
   uint32_t shared_size;
   uint32_t scratch_size;
   uint32_t float_controls;
   uint32_t api_subgroup_size;
   uint32_t min_subgroup_size;
   uint32_t max_subgroup_size;
   uint32_t variable_local_size;
};

static_assert(sizeof(struct agx_apple9_libagx_metadata) == 44,
              "libagx kernel metadata must be independent of pointer size");

/* Deserialize a libagx program and lower its kernel inputs to UBO 0, ready
 * for agx_compile_apple9_tiny.
 */
nir_shader *agx_apple9_libagx_nir(unsigned program, void *mem_ctx);

/* Read the private build-tool format, rejecting stale or incomplete blobs in
 * release builds too. data excludes the generated array's byte-count word.
 */
nir_shader *agx_apple9_libagx_deserialize(const void *data, size_t size,
                                          void *mem_ctx);

#ifndef AGX_LIBAGX_METADATA_ONLY
struct agx_device;

struct agx_precompiled_shader {
   struct agx_bo *bo;
   struct agx_apple9_compute_profile apple9_profile;
};

struct agx_libagx_cache {
   struct agx_device *dev;
   simple_mtx_t lock;
   void *mem_ctx;

   struct agx_precompiled_shader *precomp[LIBAGX_NUM_PROGRAMS];
};

/*
 * Get a precompiled Apple9 internal compute shader, compiling and uploading on
 * first use. Thread-safe.
 */
struct agx_precompiled_shader *
agx_get_precompiled(struct agx_libagx_cache *cache, unsigned program);

void agx_libagx_init(struct agx_libagx_cache *cache, struct agx_device *dev);
void agx_libagx_cleanup(struct agx_libagx_cache *cache);
#endif

#ifdef __cplusplus
}
#endif
