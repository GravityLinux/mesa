/*
 * Copyright 2026 Gravity Linux contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * VK_KHR_ray_tracing_pipeline and VK_KHR_pipeline_library for Apple10 (G17G).
 */

#ifndef HK_RT_PIPELINE_H
#define HK_RT_PIPELINE_H

#include "hk_private.h"
#include "vk_pipeline.h"

struct hk_api_shader;
struct hk_device;
struct nir_shader;

#define HK_RT_HANDLE_SIZE       32
#define HK_RT_MAX_RECURSION     31
#define HK_RT_MAX_HIT_ATTRIBS   32
#define HK_RT_MAX_WORKERS       65536

/* 32-byte shader group handle (also used verbatim as capture/replay handle). */
struct hk_rt_group_handle {
   uint32_t recursive_id; /* 1-based ID for rgen/chit/miss/call, or 0 */
   uint32_t ahit_id;      /* 1-based ID for any-hit, or 0 */
   uint32_t isec_id;      /* 1-based ID for intersection, or 0 */
   uint32_t group_id;     /* unique per-group ID so handles remain distinct */
   uint32_t pad[4];
};
static_assert(sizeof(struct hk_rt_group_handle) == HK_RT_HANDLE_SIZE,
              "RT handle size");

/* Per-TraceRays launch arguments uploaded to GPU memory and pointed to by
 * hk_root_descriptor_table.cs.rt_params_addr.
 */
struct hk_rt_dispatch_params {
   uint64_t raygen_addr;
   uint64_t raygen_size;
   uint64_t miss_addr;
   uint64_t miss_size;
   uint64_t miss_stride;
   uint64_t hit_addr;
   uint64_t hit_size;
   uint64_t hit_stride;
   uint64_t call_addr;
   uint64_t call_size;
   uint64_t call_stride;
   uint64_t stack_base;
   uint64_t indirect_addr;
   uint32_t stack_stride;
   uint32_t launch_size[3];
   uint32_t is_indirect2;
   uint32_t num_workers;
   uint32_t next_tile;
   uint32_t pad;
};

struct hk_rt_stage {
   mesa_shader_stage stage;
   struct nir_shader *nir;
   uint32_t stack_size;
   uint32_t shader_id;
};

struct hk_rt_group {
   VkRayTracingShaderGroupTypeKHR type;
   uint32_t recursive_shader; /* index into pipeline->stages, or VK_SHADER_UNUSED_KHR */
   uint32_t ahit_shader;
   uint32_t isec_shader;
   struct hk_rt_group_handle handle;
};

struct hk_rt_pipeline {
   struct vk_pipeline base;

   bool is_library;
   bool dynamic_stack_size;
   uint32_t max_recursion_depth;
   uint32_t default_stack_size;

   uint32_t stage_count;
   struct hk_rt_stage *stages;

   uint32_t group_count;
   struct hk_rt_group *groups;

   /* Compiled monolithic compute shader (NULL for library pipelines). */
   struct hk_api_shader *shader;
};

#endif /* HK_RT_PIPELINE_H */
