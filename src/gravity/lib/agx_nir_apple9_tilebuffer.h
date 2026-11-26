/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020-2021 Collabora, Ltd.
 * Copyright 2019 Sonny Jiang <sonnyj608@gmail.com>
 * Copyright 2019 Advanced Micro Devices, Inc.
 * Copyright 2014 Broadcom
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "util/format/u_formats.h"
#include "nir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Background and partial-load shaders fetch the attachment through the
 * texture unit, then pack its tile representation. EOT uses native PBE block
 * stores; both descriptors retain the allocation's full mip tree. */
struct agx_apple9_tilebuffer_key {
   enum pipe_format formats[8];
   unsigned samples, mask, count;
   bool store, layered;
   unsigned array_mask;
   unsigned clear_mask;
   uint8_t resolve_1x_mask;
};

enum agx_apple9_resolve_op {
   AGX_APPLE9_RESOLVE_NONE = 0,
   AGX_APPLE9_RESOLVE_SAMPLE_ZERO,
   AGX_APPLE9_RESOLVE_AVERAGE,
   AGX_APPLE9_RESOLVE_MIN,
   AGX_APPLE9_RESOLVE_MAX,
};

/* In-pass fullscreen MSAA tilebuffer resolve shader key.
 * image_write_mask selects uncompressed 1x resolve targets written directly
 * via native PBE IMAGE_WRITE at texture-table slot `rt`.
 * tile_write_mask selects targets written back into the on-chip tilebuffer
 * for 1x EOT BLOCK_IMAGE_STORE export. */
struct agx_apple9_inline_resolve_key {
   enum pipe_format formats[8];
   uint8_t ops[8];
   uint8_t count;
   uint8_t samples;
   uint8_t image_write_mask;
   uint8_t tile_write_mask;
   uint8_t srgb_skip_transfer_mask;
   bool layered;
};

/* Reload UBO0 contains {mip level, first layer} pairs, eight bytes per target.
 * Clear colors follow at byte 64, sixteen bytes per target. clear_mask selects
 * those values instead of attachment loads.
 * Texture/image indices match render-target indices. Reload sampled views must
 * use the linear format: tile words retain encoded sRGB values.
 */
nir_shader *
agx_nir_apple9_tilebuffer(const nir_shader_compiler_options *options,
                          const struct agx_apple9_tilebuffer_key *key);

nir_shader *
agx_nir_apple9_inline_resolve(const nir_shader_compiler_options *options,
                              const struct agx_apple9_inline_resolve_key *key);

#ifdef __cplusplus
}
#endif
