/*
 * Copyright 2021 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#pragma once
#include "agx_apple9_layout.h"

#include <stdint.h>
#include <xf86drm.h>
#include "drm-uapi/asahi_drm.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"
#include "util/sparse_array.h"
#include "util/timespec.h"
#include "util/u_dynarray.h"
#include "util/u_printf.h"
#include "util/u_thread.h"
#include "util/vma.h"
#include "gravity/compiler/agx_apple9_machine.h"
#include "agx_bo.h"
#include "agx_hw.h"
#include "layout.h"
#include "libagx_dgc.h"

enum agx_dbg {
   AGX_DBG_BODUMP = BITFIELD_BIT(0),
   AGX_DBG_PERF = BITFIELD_BIT(1),
   AGX_DBG_NOCOMPRESS = BITFIELD_BIT(2),
   AGX_DBG_NOCLUSTER = BITFIELD_BIT(3),
   AGX_DBG_SYNC = BITFIELD_BIT(4),
   AGX_DBG_BODUMPVERBOSE = BITFIELD_BIT(5),
   AGX_DBG_NOSOFT = BITFIELD_BIT(6),
   AGX_DBG_1QUEUE = BITFIELD_BIT(7),
   AGX_DBG_NOMERGE = BITFIELD_BIT(8),
};

/* How many power-of-two levels in the BO cache do we want? 2^14 minimum chosen
 * as it is the page size that all allocations are rounded to
 */
#define MIN_BO_CACHE_BUCKET (14) /* 2^14 = 16KB */
#define MAX_BO_CACHE_BUCKET (22) /* 2^22 = 4MB */

/* Fencepost problem, hence the off-by-one */
#define NR_BO_CACHE_BUCKETS (MAX_BO_CACHE_BUCKET - MIN_BO_CACHE_BUCKET + 1)

/* Forward decl only, do not pull in all of NIR */
struct nir_shader;

#define BARRIER_RENDER  (1 << DRM_ASAHI_SUBQUEUE_RENDER)
#define BARRIER_COMPUTE (1 << DRM_ASAHI_SUBQUEUE_COMPUTE)

typedef struct {
   struct agx_bo *(*bo_alloc)(struct agx_device *dev, size_t size, size_t align,
                              enum agx_bo_flags flags,
                              enum agx_va_flags va_flags, uint64_t fixed_va);
   int (*bo_bind)(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
                  uint32_t count);
   /* Map the first size bytes of a BO, at fixed_addr unless NULL. Returns
    * NULL on failure. */
   void *(*bo_mmap)(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
                    size_t size);
   ssize_t (*get_params)(struct agx_device *dev, void *buf, size_t size);
   int (*submit)(struct agx_device *dev, struct drm_asahi_submit *submit);
   int (*syncobj_transfer)(struct agx_device *dev, uint32_t dst_handle,
                           uint64_t dst_point, uint32_t src_handle,
                           uint64_t src_point, uint32_t flags);
   int (*bo_bind_object)(struct agx_device *dev,
                         struct drm_asahi_gem_bind_object *bind);
   int (*bo_unbind_object)(struct agx_device *dev, uint32_t object_handle);
} agx_device_ops_t;

int agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t addr,
                size_t size_B, uint64_t offset_B, uint32_t flags);

int agx_bind_timestamps(struct agx_device *dev, struct agx_bo *bo,
                        uint32_t *handle);


/* Basis for the native Apple9 context-relative PPP and VDM addresses. */
#define AGX_APPLE9_RENDER_CONTEXT_BASE UINT64_C(0x1000000000)

/* Architectural limits for Apple9 native OBJECT -> MESH dispatches, backed by
 * the kernel's per-render 0x1ca48 multi-cluster payload aperture whenever
 * DRM_ASAHI_FEATURE_NATIVE_MESH is advertised. */
#define AGX_NATIVE_OBJECT_MAX_PAYLOAD_BYTES  16384u
#define AGX_NATIVE_OBJECT_MP_PAYLOAD_BYTES   16384u
#define AGX_NATIVE_OBJECT_MAX_THREADS        32u
#define AGX_NATIVE_OBJECT_MAX_SHARED_BYTES   32768u
/* Parent OBJECT VDM grids (0x70000600 / 0x72000600) run up to 2^22 (4,194,304)
 * workgroups in one draw on T8132; only child MESH grids exported via
 * OBJECT_GRID_EXPORT are capped at 2^20 - 1 and 65,535 per axis. */
#define AGX_NATIVE_OBJECT_MAX_GROUPS         (1u << 22)

struct agx_device {
   uint32_t debug;

   char name[64];
   struct drm_asahi_params_global params;
   agx_device_ops_t ops;

   /* Device handle */
   int fd;

   /* Opened only to query the device (a Vulkan physical device): no shader
    * entries are allocated, so their 8 MiB arena is not created. */
   bool probe_only;

   /* VM handle */
   uint32_t vm_id;

   /* Global queue handle */
   uint32_t queue_id;

   /* VMA heaps */
   simple_mtx_t vma_lock;
   uint64_t shader_base;
   /* G17G (Apple10) storage PBE heap base (u2:u3 for USC-aperture
    * descriptors), 0 when unused. See hk_g17g_pbe_alloc. */
   uint64_t g17g_pbe_base;
   /* G17G (Apple10) device-global HW RT tables base VA (TA..TI), 0 when unused. */
   uint64_t g17g_rt_tables_va;
   struct util_vma_heap main_heap;
   struct util_vma_heap usc_heap;
   struct util_vma_heap context_heap;
   /* Capture-replay ranges at the top of the main and USC heaps, reserved
    * (non-empty) only if capture_replay is set before agx_open_device. */
   bool capture_replay;
   struct util_vma_heap replay_heap, replay_usc_heap;
   uint64_t guard_size;

   /* VAs freed after a GEM close, kept out of their heap for a while: FIFO,
    * with a byte cap per heap (main, USC, context, replay, replay USC; the
    * replay caps are 0). Protected by vma_lock. See agx_va_retire.
    */
   struct {
      struct list_head list;
      uint64_t bytes[5], cap[5];
   } va_quarantine;

   /* To emulate sparse-resident buffers, we map buffers in both the bottom half
    * and top half of the address space. sparse_ro_offset controls the
    * partitioning. This is a power-of-two that &'s zero in bottom (read-write)
    * buffers but non-zero in top (read-only) shadow mappings.
    *
    * In other words, given an address X, we can check if it is in the top half
    * if (X & sparse_ro_offset) != 0.
    *
    * Given a bottom half address X, we can get the top half address
    * equivalently as (X + sparse_ro_offset) or (X | sparse_ro_offset).
    */
   uint64_t sparse_ro_offset;

   struct agx_bo *zero_bo, *scratch_bo;

   /* One stable, GPU-read-only entry arena shared by graphics and compute.
    * Suballocations follow the lifetime of immutable shader bodies. The arena
    * is a fixed VA range at shader_base, backed from the start in
    * AGX_APPLE9_ENTRY_CHUNK_SIZE chunks as entries reach them: an application
    * with a few thousand shaders uses one chunk of the 8 MiB. The CPU writes
    * entries through agx_apple9_entry_write, chunk by chunk. */
   struct agx_va *apple9_entry_va;
   struct agx_bo *apple9_entry_chunks[AGX_APPLE9_ENTRY_CHUNKS];
   struct util_vma_heap apple9_entry_heap;
   /* Lock ordering: apple9_entry_back_lock -> bo_map_lock -> apple9_entry_lock.
    * Backing chunk allocation/binding must never run while holding
    * apple9_entry_lock, since agx_bo_unreference takes bo_map_lock before
    * agx_shader_body_finish takes apple9_entry_lock. */
   simple_mtx_t apple9_entry_back_lock;
   simple_mtx_t apple9_entry_lock;
   /* Bodies holding an entry, least recently pinned first. */
   struct list_head apple9_entry_lru;
   /* Optional: pin a shader body for the lifetime of the recording that
    * allocator belongs to, with apple9_entry_lock held. Returns false if the
    * body cannot be pinned. Without it, entries are never evicted.
    */
   bool (*apple9_pin_entry)(void *allocator, struct agx_shader_body *body);

   pthread_mutex_t bo_map_lock;
   pthread_cond_t bo_map_cond;
   /* The reaper has removed this shared handle from bo_map and is closing it.
    * An import that still gets the old handle must retry after the close.
    * Ordinary allocation and imports of other handles do not wait for it.
    * Protected by bo_map_lock. There is only one reaper per device.
    */
   uint32_t bo_closing_handle;
   struct util_sparse_array bo_map;
   uint32_t max_handle;

   struct {
      pthread_mutex_t lock;
      pthread_cond_t cond;
      thrd_t thread;
      bool started, stop, busy, forked;
      /* Protected by the global reaper device-list lock. */
      struct list_head device_link;

      /* Unreferenced BOs that cannot be reused, including explicit trims.
       * Uses bucket_link. Protected by lock, like the reuse cache below.
       */
      struct list_head retired;

      /* List containing all cached BOs sorted in LRU (Least Recently Used)
       * order so we can quickly evict BOs that are more than 1 second old.
       */
      struct list_head lru;

      /* The BO cache is a set of buckets with power-of-two sizes. Each bucket
       * is a linked list of free agx_bo objects.
       */
      struct list_head buckets[NR_BO_CACHE_BUCKETS];

      /* Current size of the BO cache in bytes (sum of sizes of cached BOs) */
      size_t size;

      /* Soft byte cap on cached BOs (oldest LRU evicted on put when exceeded) */
      size_t max_size;

      /* Number of hits/misses for the BO cache */
      uint64_t hits, misses;
   } bo_cache;

   /* Simplified device selection */
   enum agx_chip chip;

   struct {
      uint64_t num;
      uint64_t den;
   } user_timestamp_to_ns;

   struct u_printf_ctx printf;
};

/*
 * Determine if an address is in the read-only section. See the documentation
 * for sparse_ro_offset.
 */
static inline bool
agx_addr_is_ro(struct agx_device *dev, uint64_t addr)
{
   return (addr & dev->sparse_ro_offset);
}

/*
 * Convert a read-write address to its read-only shadow address. See the
 * documentation for sparse_ro_offset.
 */
static inline uint64_t
agx_rw_addr_to_ro(struct agx_device *dev, uint64_t addr)
{
   assert(!agx_addr_is_ro(dev, addr));
   return addr + dev->sparse_ro_offset;
}

/* Back the shader entry arena up to end_B. Must NOT be called with
 * apple9_entry_lock held (takes apple9_entry_back_lock -> bo_map_lock ->
 * apple9_entry_lock). Returns false if a chunk cannot be allocated. */
bool agx_apple9_entry_back(struct agx_device *dev, uint32_t end_B);
/* Write size bytes at offset in the backed shader entry arena. */
void agx_apple9_entry_write(struct agx_device *dev, uint32_t offset,
                            const void *data, uint32_t size);

/* A separate mapping of the first size bytes of a BO, at fixed_addr unless
 * NULL, owned and unmapped by the caller. API memory maps use this so that
 * their size and lifetime are independent of the driver's mapping below, which
 * covers the whole BO, possibly larger than requested when it came from the BO
 * cache, and survives the BO's return to the cache.
 */
/* Exclude a new BO CPU mapping from fork children, see agx_device.c. */
void agx_bo_mapping_dontfork(void *map, size_t size);

static inline void *
agx_bo_map_range(struct agx_bo *bo, void *fixed_addr, size_t size)
{
   return bo->dev->ops.bo_mmap(bo->dev, bo, fixed_addr, size);
}

static inline void *
agx_bo_map(struct agx_bo *bo)
{
   if (!bo->_map)
      bo->_map = bo->dev->ops.bo_mmap(bo->dev, bo, NULL, bo->size);

   return bo->_map;
}

static inline bool
agx_chip_is_apple10(enum agx_chip chip)
{
   return chip == AGX_CHIP_G17G;
}

static inline bool
agx_is_apple10(const struct agx_device *dev)
{
   return dev && agx_chip_is_apple10(dev->chip);
}

static inline enum agx_arch
agx_device_arch(const struct agx_device *dev)
{
   return agx_is_apple10(dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
}

static inline bool
agx_has_soft_fault(struct agx_device *dev)
{
   return (dev->params.features & DRM_ASAHI_FEATURE_SOFT_FAULTS) &&
          !(dev->debug & AGX_DBG_NOSOFT);
}

static inline bool
agx_has_native_mesh(const struct agx_device *dev)
{
   /* Apple10 (G17G/G17S/G17C) native mesh/task launch encoding is not yet
    * implemented in agx_apple9_launch_build_len(); fall back to the emulated
    * compute path instead of emitting Apple9 launch records on Apple10. */
   return dev && !agx_is_apple10(dev) &&
          (dev->params.features & DRM_ASAHI_FEATURE_NATIVE_MESH) != 0;
}

static uint32_t
agx_usc_addr(struct agx_device *dev, uint64_t addr)
{
   assert(addr >= dev->shader_base);
   assert((addr - dev->shader_base) <= UINT32_MAX);

   return addr - dev->shader_base;
}

bool agx_open_device(void *memctx, struct agx_device *dev);

void agx_close_device(struct agx_device *dev);

static inline struct agx_bo *
agx_lookup_bo(struct agx_device *dev, uint32_t handle)
{
   return util_sparse_array_get(&dev->bo_map, handle);
}

int agx_create_command_queue(struct agx_device *dev,
                             enum drm_asahi_priority priority,
                             uint32_t *queue_id_out);
int agx_destroy_command_queue(struct agx_device *dev, uint32_t queue_id);

uint64_t agx_get_gpu_timestamp(struct agx_device *dev);

static inline uint64_t
agx_gpu_timestamp_to_ns(struct agx_device *dev, uint64_t gpu_timestamp)
{
   return (gpu_timestamp * dev->user_timestamp_to_ns.num) /
          dev->user_timestamp_to_ns.den;
}

void agx_get_device_uuid(const struct agx_device *dev, void *uuid);

struct agx_va *agx_va_alloc(struct agx_device *dev, uint64_t size_B,
                            uint64_t align_B, enum agx_va_flags flags,
                            uint64_t fixed_va);
void agx_va_free(struct agx_device *dev, struct agx_va *va, bool unbind);
void agx_va_retire(struct agx_device *dev, struct agx_va *va);
void agx_va_quarantine_init(struct agx_device *dev, uint64_t main_B,
                            uint64_t usc_B, uint64_t context_B);
void agx_va_quarantine_finish(struct agx_device *dev);

static inline struct drm_asahi_cmd_header
agx_cmd_header(bool compute, uint16_t barrier_vdm, uint16_t barrier_cdm)
{
   return (struct drm_asahi_cmd_header){
      .cmd_type = compute ? DRM_ASAHI_CMD_COMPUTE : DRM_ASAHI_CMD_RENDER,
      .size = compute ? sizeof(struct drm_asahi_cmd_compute)
                      : sizeof(struct drm_asahi_cmd_render),
      .vdm_barrier = barrier_vdm,
      .cdm_barrier = barrier_cdm,
   };
}
