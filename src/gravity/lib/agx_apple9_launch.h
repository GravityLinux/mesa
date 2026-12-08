/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#ifndef AGX_APPLE9_LAUNCH_H
#define AGX_APPLE9_LAUNCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum agx_apple9_launch_stage {
   AGX_APPLE9_LAUNCH_VERTEX,
   AGX_APPLE9_LAUNCH_FRAGMENT,
   AGX_APPLE9_LAUNCH_COMPUTE,
   /* Native absolute target and local allocation DATA model. Consumer
    * publication/retirement still requires the client's native-contract gate. */
   AGX_APPLE9_LAUNCH_TASK,
   AGX_APPLE9_LAUNCH_MESH,
};

enum {
   AGX_APPLE9_GRAPHICS_LAUNCH_SIZE = 256,
   AGX_APPLE9_COMPUTE_LAUNCH_SIZE = 1024,
};

struct agx_apple9_launch_parameters {
   uint64_t shader_base;
   uint64_t resource_table;
   /* Byte offset of the stage entry within the USC heap. */
   uint32_t entry_offset;
   /* Compiler high-water mark in 32-bit publication slots. */
   uint16_t publication_count;
   uint16_t frame_extent_a;
   uint16_t frame_extent_b;
   uint8_t tile_bytes;
   uint8_t samples;
   uint32_t threadgroup_memory_bytes;
   bool g17g;
   /* G17G absolute graphics targets, native alloc/frame words, and literal
    * stage roots. */
   bool g17g_graphics;
   /* G17G fragment program releases the depth/stencil token itself. */
   bool fragment_releases_zs;
   /* Visible compute buffers, after the group-count pointer. */
   unsigned resource_count;
   /* Optional tail transfer to a compiler-owned setup body ending in STOP.
    * Its BO has the same ownership/lifetime as the main shader. */
   uint64_t preamble_address;
   uint64_t launch_address;
   /* Root words materialized as literals for compute and G17G graphics.
    * The count is determined by the stage. Required for agx_apple9_launch_build. */
   const uint32_t *root_words;
   /* Apple10 (G17G) hardware ray-tracing dispatch uniforms (when rt_te_va != 0). */
   uint64_t rt_tables_va;
   uint64_t rt_te_va;
   uint32_t rt_as_id;
   bool rt_instanced;
};

static inline bool
agx_apple9_compact_compute(const struct agx_apple9_launch_parameters *params)
{
   /* G17G compute always uses the compact form; publications and scratch
    * extents travel in its 0x0d frame word. */
   return params->g17g;
}

/* Current T8132 execution evidence covers these allocation sizes. This does
 * not imply that the compiler implements shared load/store/barrier lowering. */
bool agx_apple9_launch_threadgroup_memory_supported(uint32_t bytes);

/* Offset of the encoded entry field, for diagnostics and frame inspection. */
size_t agx_apple9_launch_call_offset(enum agx_apple9_launch_stage stage,
                                     unsigned resource_count);

/* Build from stage parameters only; no executable input is read.
 * On invalid input leave the destination untouched; on success zero all unused
 * bytes through capacity and optionally return the encoded byte length (ending
 * in the 4-byte STOP). */
bool agx_apple9_launch_build_len(
   uint8_t *out, size_t capacity, enum agx_apple9_launch_stage stage,
   const struct agx_apple9_launch_parameters *params, size_t *length_out);

bool agx_apple9_launch_build(uint8_t *out, size_t capacity,
                             enum agx_apple9_launch_stage stage,
                             const struct agx_apple9_launch_parameters *params);

#ifdef __cplusplus
}
#endif

#endif
