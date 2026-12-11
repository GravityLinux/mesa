/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2019 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>
#include "util/list.h"
#include "agx_shader_body.h"

struct agx_device;

enum agx_bo_flags {
   /* BO is shared across processes (imported or exported) and therefore cannot
    * be cached locally
    */
   AGX_BO_SHARED = 1 << 0,

   /* BO must be allocated in the queue's 4-GiB USC region and therefore be
    * addressable as a 32-bit offset from shader_base. */
   AGX_BO_LOW_VA = 1 << 1,

   /* BO is executable */
   AGX_BO_EXEC = 1 << 2,

   /* BO should be mapped write-back on the CPU (else, write combine) */
   AGX_BO_WRITEBACK = 1 << 3,

   /* BO could potentially be shared (imported or exported) and therefore cannot
    * be allocated as private
    */
   AGX_BO_SHAREABLE = 1 << 4,

   /* BO is read-only from the GPU side
    */
   AGX_BO_READONLY = 1 << 5,

   /* Apple9 PPP/VDM records use 32-bit offsets from the render context. */
   AGX_BO_CONTEXT = 1 << 6,
};

enum agx_va_flags {
   /* VA must be inside the USC region, otherwise unrestricted. */
   AGX_VA_USC = (1 << 0),

   /* VA must be fixed, otherwise allocated by the driver. */
   AGX_VA_FIXED = (1 << 1),

   /* Within the Apple9 render-context aperture, outside kernel storage. */
   AGX_VA_CONTEXT = (1 << 2),

   /* Capture-replay range: the top of the main or USC heap, which no other
    * allocation uses, so a captured address is still free at replay whatever
    * the driver allocated first. Combined with AGX_VA_FIXED on replay. */
   AGX_VA_REPLAY = (1 << 3),
};

struct agx_va {
   enum agx_va_flags flags;
   /* Owning VMA heap flags (may differ from flags when AGX_VA_REPLAY falls
    * back to an ordinary heap for legacy captures). */
   enum agx_va_flags heap_flags;
   uint64_t addr;
   uint64_t size_B;

   /* Entry in agx_device::va_quarantine while retired (see agx_va_retire). */
   struct list_head link;
};

struct agx_ptr {
   /* If CPU mapped, CPU address. NULL if not mapped */
   void *cpu;

   /* Mapped GPU address */
   uint64_t gpu;
};

struct agx_bo {
   /* Must be first for casting */
   struct list_head bucket_link;

   /* Used to link the BO to the BO cache LRU list. */
   struct list_head lru_link;

   /* Convenience */
   struct agx_device *dev;

   /* The time this BO was used last, so we can evict stale BOs. */
   time_t last_used;

   /* Creation attributes */
   enum agx_bo_flags flags;
   size_t size;
   size_t align;

   /* Mapping */
   struct agx_va *va;

   /* Suffixed to force agx_bo_map access */
   void *_map;

   /* Cached non-placed Vulkan API mapping for private BOs, kept separate from
    * driver-internal _map so VK_MEMORY_UNMAP_RESERVE_BIT_EXT cannot disturb
    * driver mappings. While unmapped, the BO lives on the bounded process-wide
    * API-map LRU (api_map_link) and may be evicted under pressure, on
    * overlapping VK_MEMORY_MAP_PLACED_BIT_EXT, or in agx_bo_close().
    */
   void *api_map;
   size_t api_map_size;
   struct list_head api_map_link;
   bool api_map_in_lru;

   /* Process-local index */
   uint32_t handle;

   /* Handle to refer to this BO in uAPI calls (GEM handle). */
   uint32_t uapi_handle;

   /* DMA-BUF fd clone for adding fences to imports/exports */
   int prime_fd;

   /* Entry identity for callers that store one Apple9 body in this BO. */
   struct agx_shader_body apple9_body;

   /* Update atomically */
   int32_t refcnt;

   /* Awaiting close on bo_cache.retired. An import can reclaim a shared BO
    * until the reaper removes its handle from bo_map. */
   bool retired;

   /* Counted in process-wide live GEM BO accounting (agx_process_bo_bytes). */
   bool process_accounted;

   /* Read-only shadow VA (agx_rw_addr_to_ro) is bound for this BO's lifetime.
    * Protected by dev->bo_map_lock when AGX_BO_SHARED is set. */
   bool ro_alias_bound;

   /* For debugging */
   const char *label;
};

struct agx_bo *agx_bo_create(struct agx_device *dev, size_t size,
                             unsigned align, enum agx_bo_flags flags,
                             const char *label);

/* As agx_bo_create, with extra VA flags (AGX_VA_REPLAY, AGX_VA_FIXED) and a
 * fixed address. Such BOs bypass the BO cache in both directions. */
struct agx_bo *agx_bo_create_va(struct agx_device *dev, size_t size,
                                unsigned align, enum agx_bo_flags flags,
                                enum agx_va_flags va_flags, uint64_t fixed_va,
                                const char *label);

void agx_bo_reference(struct agx_bo *bo);
void agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
struct agx_bo *agx_bo_import(struct agx_device *dev, int fd);
int agx_bo_export(struct agx_device *dev, struct agx_bo *bo);
bool agx_bo_make_shared(struct agx_device *dev, struct agx_bo *bo);

/* Queue an unreferenced, uncached BO for close; does not wait for the kernel. */
void agx_bo_free(struct agx_device *dev, struct agx_bo *bo);
void agx_bo_cache_init(struct agx_device *dev);
bool agx_bo_cache_start(struct agx_device *dev);
void agx_bo_cache_finish(struct agx_device *dev);
/* Allocation-failure recovery only. Device teardown also drains the reaper. */
void agx_bo_cache_wait(struct agx_device *dev);
void agx_bo_reclaim(struct agx_device *dev, struct agx_bo *bo);
struct agx_bo *agx_bo_cache_fetch(struct agx_device *dev, size_t size,
                                  size_t align, uint32_t flags);
void agx_bo_cache_evict_all(struct agx_device *dev);

void *agx_bo_api_map_acquire(struct agx_bo *bo, size_t map_size);
void agx_bo_api_map_release(struct agx_bo *bo);
void agx_bo_api_map_detach(struct agx_bo *bo);
bool agx_bo_api_map_evict_range(void *addr, size_t size);

void agx_bo_account_alloc(struct agx_bo *bo);
void agx_bo_account_free(struct agx_bo *bo);
uint64_t agx_bo_process_allocated_bytes(void);
uint64_t agx_bo_process_cache_bytes(void);
