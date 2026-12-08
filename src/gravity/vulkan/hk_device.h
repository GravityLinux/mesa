/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "util/u_debug.h"
#include "gravity/lib/agx_device.h"
#include "util/rwlock.h"
#include "util/simple_mtx.h"
#include "util/u_queue.h"
#include "util/u_dynarray.h"
#include "util/vma.h"
#include "agx_libagx.h"
#include "agx_hw.h"
#include "hk_cmd_pool.h"
#include "vk_cmd_queue.h"
#include "vk_dispatch_table.h"

#include "hk_private.h"

#include "hk_queue.h"
#include "hk_rt_hw.h"
#include "hk_usc_heap.h"
#include "vk_device.h"
#include "vk_meta.h"
#include "vk_queue.h"

struct hash_table_u64;
struct hk_physical_device;
struct nir_builder;
struct vk_pipeline_cache;

typedef void (*hk_internal_builder_t)(struct nir_builder *b, const void *key);

struct hk_apple9_part_cache {
   simple_mtx_t lock;
   struct hash_table *ht;
};

struct hk_apple9_lru_cache {
   simple_mtx_t lock;
   struct hash_table *ht;
   struct list_head lru;
   unsigned count;
};

struct hk_internal_key {
   hk_internal_builder_t builder;
   size_t key_size;
   uint8_t key[];
};

struct hk_internal_shaders {
   simple_mtx_t lock;
   struct hash_table *ht;
};

struct hk_device {
   struct vk_device vk;
   struct agx_device dev;

   simple_mtx_t usc_heap_lock;
   struct hk_usc_heap usc_heap;

   /* G16 private texel-fetch sampler, addressable as a native table entry
    * relative to the USC aperture. */
   struct agx_bo *apple9_fetch_sampler;
   /* Reload sampler shares the immutable sampler BO, at a 64-byte boundary. */
   uint64_t apple9_reload_sampler;
   /* Last G16 graphics program id handed out, see hk_shader::apple9_program_id. */
   uint64_t apple9_last_program_id;
   /* USC space charged to shared index aliases, including allocator guards. */
   uint64_t apple9_index_alias_bytes;
   /* Runtime sysval block of every kernel, see hk_apple9_upload_textures. */
   struct agx_bo *apple9_compute_sysvals;

   struct {
      simple_mtx_t lock;
      struct list_head available;
   } events;

   struct vk_meta_device meta;
   struct agx_libagx_cache precomp;

   struct {
      struct agx_bo *bo;
      uint64_t heap;
      /* struct poly_heap of mesh shader records sized on the GPU */
      uint64_t mesh_heap;
   } rodata;

   struct hk_internal_shaders kernels;
   struct hk_api_shader *null_fs;
   /* Apple9: the null fragment program for a full API sample mask. */
   struct hk_api_shader *null_fs_trivial;

   /* Apple9 shader code slices shared by byte-identical bodies, see
    * hk_upload_shader. */
   struct {
      simple_mtx_t lock;
      struct hash_table *ht;
      struct list_head lru, slabs;
      unsigned count;
      uint64_t bytes, backing_bytes;
   } apple9_bodies;


   /* Apple9 tile load and store programs, keyed by their tile buffer key. */
   struct {
      simple_mtx_t lock;
      struct hash_table *ht;
   } apple9_tile_helpers;

   /* Sparse residency buffers indexed by VA for vkGetDescriptorEXT texel
    * buffer descriptors (count == 0 skips locking on the common path). */
   struct {
      simple_mtx_t lock;
      struct list_head list;
      uint32_t count;
   } sparse_buffers;

   /* Apple9 shader-part caches (prologs, epilogs, VS varying variants). */
   struct hk_apple9_part_cache apple9_vs_prologs;
   struct hk_apple9_part_cache apple9_fs_epilogs;
   struct hk_apple9_part_cache apple9_cull_prologs;
   struct hk_apple9_part_cache apple9_stipple_prologs;
   struct hk_apple9_part_cache apple9_sw_vs_prologs;
   struct hk_apple9_part_cache apple9_vs_vary_variants;

   /* Apple9 bounded LRU caches for linked entry stubs & per-sample trampolines. */
   struct hk_apple9_lru_cache apple9_linked_entries;
   struct hk_apple9_lru_cache apple9_per_sample_trampolines;

   struct {
      simple_mtx_t lock;
      struct hk_apple9_stats_prolog *prolog;
   } apple9_stats_prolog;

   /* Indirected for common secondary emulation */
   struct vk_device_dispatch_table cmd_dispatch;

   /* Heap used for GPU-side memory allocation for geometry/tessellation.
    *
    * Control streams accessing the heap must be serialized. This is not
    * expected to be a legitimate problem. If it is, we can rework later.
    *
    * Recorded draws address the heap by its fixed VA range, backed from its
    * start by the heap BO. Submissions using the heap hold heap_lock, under
    * which hk_heap_prepare_submit grows the backing. heap_overflows counts
    * the new maxima of what the heap needed past its backing (draws were
    * dropped), heap_reported_B is the last such maximum.
    */
   struct agx_va *heap_va;
   struct agx_bo *heap;
   util_once_flag heap_init_once;
   simple_mtx_t heap_lock;
   uint32_t heap_overflows;
   uint64_t heap_reported_B;
   /* What the heap needed in the current decay period, see hk_heap_decay. */
   uint64_t heap_period_need_B, heap_period_start_ns;
   struct agx_bo *mesh_heap;
   util_once_flag mesh_heap_init_once;

   struct hk_cmd_bo_cache cmd_bos;

   /* VK_KHR_ray_tracing_pipeline state */
   uint32_t rt_shader_id;
   simple_mtx_t rt_stack_lock;
   struct agx_bo *rt_stack_bo;
   struct hk_rt_hw rt_hw;

   /* Active multi-VA aliases of physical memory (same physical range mapped at
    * >1 distinct GPU VA, or scratch-page sparse buffers using the RO shadow).
    * Apple9's shader cache is virtually tagged, so cross-VA coherency requires
    * a full flush (with the 0x10 drain) instead of 0x60000160.
    */
   /* G17G image stores index PBEs from u2:u3 with a 2^16-entry window
    * (silicon: index 0x10001 stores, 0x10006 and above are dropped without
    * a fault), unlike textures, which index the whole USC aperture. Storage
    * PBEs live in this heap and descriptors carry their index. */
   struct {
      simple_mtx_t lock;
      struct agx_bo *bo;
      struct util_vma_heap vma;
      /* Deduplicated entries for view-less descriptors (descriptor buffers),
       * keyed by PBE contents, freed with the device. */
      struct hash_table *shared;
      bool warned;
   } g17g_pbe;

   simple_mtx_t va_alias_lock;
   struct hash_table_u64 *va_alias_bos;
   uint64_t next_va_bind_id;
   uint32_t va_alias_count;
   uint32_t perftest;

   /* Active sparse residency / RO-shadow / sparse-rebind aliases requiring a
    * full CDM flush (0x600fffff) rather than G16G's 0x60000170 drain. */
   uint32_t sparse_cdm_full_flush_count;

   /* Monotonic per-device VkImage ID for render-write / pre-raster-read
    * hazard tracking in hk_queue.c (starts at 1; 0 means untracked). */
   uint64_t next_image_sync_id;
};

VK_DEFINE_HANDLE_CASTS(hk_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

static inline bool
hk_device_needs_sparse_cdm_full_flush(const struct hk_device *dev)
{
   return unlikely(p_atomic_read(&dev->sparse_cdm_full_flush_count) > 0);
}

static inline bool
hk_device_has_va_alias(const struct hk_device *dev)
{
   return unlikely(p_atomic_read(&dev->va_alias_count) > 0 ||
                   p_atomic_read(&dev->sparse_cdm_full_flush_count) > 0);
}

/* Sparse resources shadow their pages read-only at sparse_ro_offset in the
 * main heap. VAs in the USC aperture (G16 sparse descriptor buffers) have no
 * such shadow. */
static inline bool
hk_va_has_ro_shadow(const struct hk_device *dev, uint64_t addr)
{
   return addr < dev->dev.shader_base ||
          addr >= dev->dev.shader_base + (1ull << 32);
}

enum hk_perftest {
   HK_PERF_NOBARRIER = BITFIELD_BIT(0),
   HK_PERF_NOROBUST = BITFIELD_BIT(1),
};

#define HK_PERF(dev, flag) unlikely((dev)->perftest &HK_PERF_##flag)

static inline struct hk_physical_device *
hk_device_physical(struct hk_device *dev)
{
   return (struct hk_physical_device *)dev->vk.physical;
}

VkResult hk_device_init_meta(struct hk_device *dev);
void hk_device_finish_meta(struct hk_device *dev);

/* With soft faults, accesses to unmapped GPU pages read zero and drop
 * writes, which is strict sparse residency. Apple9 then leaves unbound
 * sparse ranges unmapped instead of mapping the shared scratch page, whose
 * contents reads would observe.
 */
static inline bool
hk_sparse_unbound_unmapped(const struct agx_device *dev)
{
   return agx_has_soft_fault((struct agx_device *)dev);
}
/* Debug only: HK_CPU_TIMING, see hk_cpu_timing.c */
struct vk_device_dispatch_table;
void hk_cpu_timing_install(struct vk_device_dispatch_table *table);
/* Heap-using renders in one command buffer, or summed over one submit. */
void hk_cpu_timing_note_heap(unsigned renders, bool submit);
/* Debug counts recorded per CB, accumulated per actual submission. */
struct hk_feedback_stats {
   uint64_t calls, bytes, hits, misses;
};
void hk_cpu_timing_note_feedback(const struct hk_feedback_stats *stats);

void hk_cpu_timing_note_gs_slow(unsigned shape, bool indirect, uint64_t prims,
                                unsigned max_indices);
/* Why a passthrough geometry shader was bound (bit mask, counted per bind). */
enum hk_cpu_ptgs {
   HK_CPU_PTGS_XFB = 1 << 0,
   HK_CPU_PTGS_PG_QUERY = 1 << 1,
   HK_CPU_PTGS_STIPPLE = 1 << 2,
   HK_CPU_PTGS_POINTS = 1 << 3,
   HK_CPU_PTGS_CULL_MASK = 1 << 4,
   HK_CPU_PTGS_FS_COPIES = 1 << 5,
   HK_CPU_PTGS_COUNT = 6,
};
void hk_cpu_timing_note_ptgs_slow(unsigned reasons);
struct hk_cpu_compile_scope {
   bool active;
   uint64_t wall, cpu;
};
/* Where a compile ran: at pipeline or shader creation, while recording a
 * draw (stalling the recording thread), or as a variant resolved at
 * creation for a deferred pipeline whose state is known (counted inside the
 * enclosing creation's api time as well). */
enum hk_cpu_compile_kind {
   HK_CPU_COMPILE_API,
   HK_CPU_COMPILE_DRAW,
   HK_CPU_COMPILE_EAGER,
   HK_CPU_COMPILE_KINDS,
};
void hk_cpu_timing_compile_begin(struct hk_cpu_compile_scope *s);
void hk_cpu_timing_compile_end(const struct hk_cpu_compile_scope *s,
                               enum hk_cpu_compile_kind kind);
/* Wall time of draw sub-steps; begin returns 0 when timing is off. */
enum hk_cpu_sub {
   HK_CPU_SUB_RESOLVE,
   HK_CPU_SUB_RESOLVE_SLOW,
   HK_CPU_SUB_TESS,
   HK_CPU_SUB_GS,
   HK_CPU_SUB_ROBUST_INDEX,
   HK_CPU_SUB_A9DRAW,
   HK_CPU_SUB_PUSH_DESC,
   HK_CPU_SUB_ROOT,
   HK_CPU_SUB_TEXTURES,
   HK_CPU_SUB_TABLES,
   HK_CPU_SUB_PREPARE_ALLOC,
   HK_CPU_SUB_CMD_BO,
   HK_CPU_SUB_CMD_BO_DESTROY_RELEASE,
   HK_CPU_SUB_CMD_BO_DESTROY_CAP,
   HK_CPU_SUB_COUNT,
};
/* HK_CPU_TIMING level; the hooks below cost one load and branch when off. */
extern int hk_cpu_level;
uint64_t hk_cpu_sub_begin_slow(void);
void hk_cpu_sub_end_slow(uint64_t start, enum hk_cpu_sub sub);
void hk_cpu_sub_count_slow(enum hk_cpu_sub sub);

/* Draw sub-step timers sit on the per-draw path, so they are only built with
 * -Dhk-cpu-sub-timing=true; otherwise they compile to nothing. */
static inline uint64_t
hk_cpu_sub_begin(void)
{
#ifdef HK_CPU_SUB_TIMING
   return unlikely(hk_cpu_level) ? hk_cpu_sub_begin_slow() : 0;
#else
   return 0;
#endif
}

static inline void
hk_cpu_sub_end(uint64_t start, enum hk_cpu_sub sub)
{
#ifdef HK_CPU_SUB_TIMING
   if (unlikely(start))
      hk_cpu_sub_end_slow(start, sub);
#endif
}

static inline void
hk_cpu_timing_note_gs(unsigned shape, bool indirect, uint64_t prims,
                      unsigned max_indices)
{
   if (unlikely(hk_cpu_level))
      hk_cpu_timing_note_gs_slow(shape, indirect, prims, max_indices);
}

static inline void
hk_cpu_timing_note_ptgs(unsigned reasons)
{
   if (unlikely(hk_cpu_level))
      hk_cpu_timing_note_ptgs_slow(reasons);
}

static inline void
hk_cpu_sub_count(enum hk_cpu_sub sub)
{
   if (unlikely(hk_cpu_level))
      hk_cpu_sub_count_slow(sub);
}

void hk_device_init_usc_heap(struct hk_device *dev);
VkResult hk_g17g_pbe_init(struct hk_device *dev);
void hk_g17g_pbe_finish(struct hk_device *dev);
uint32_t hk_g17g_pbe_alloc(struct hk_device *dev, const uint8_t *pbe);
uint32_t hk_g17g_pbe_alloc_n(struct hk_device *dev, const uint8_t *pbes,
                             unsigned count);
uint32_t hk_g17g_pbe_get_shared(struct hk_device *dev, const uint8_t *pbe);
void hk_g17g_pbe_free(struct hk_device *dev, uint32_t index);
void hk_g17g_pbe_free_n(struct hk_device *dev, uint32_t index, unsigned count);
void hk_device_finish_usc_heap(struct hk_device *dev);
VkResult hk_device_init_rt(struct hk_device *dev);
void hk_device_finish_rt(struct hk_device *dev);
