/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"
#include "hk_sync.h"
#include "hk_queue_completion.h"
#include "vk_queue.h"

struct drm_asahi_cmd_render;
struct drm_asahi_sync;
struct hk_cs;
struct hk_device;
struct hk_queue_scratch_bo;
struct vk_sync_wait;

#define HK_QUEUE_MAX_PENDING_IMAGES 128

struct hk_pending_image {
   uint64_t sync_id;
   uint64_t timeline;
};

struct hk_queue {
   struct vk_queue vk;
#ifdef HK_GPU_BUSY_COUNTERS
   struct hk_gpu_busy_queue *gpu_busy;
#endif
   struct hk_sync_state sync;
   struct hk_queue_completion completion;
   bool completion_initialized;

   /* A render that writes memory other than its attachments (stores,
    * atomics, transform feedback) was submitted, and no later render's
    * tiling has waited for its completion since (hk_queue.c). */
   bool render_writer_pending;
   /* A render that writes memory or stores an attachment that may be read
    * as an image (sampled, storage, input attachment, aliased, sparse,
    * external, or linear) was submitted, and no later render's tiling has
    * waited for its completion since (hk_queue.c). */
   bool render_image_writer_pending;
   /* Exact set of pending render-written VkImage sync IDs (when
    * !pending_image_overflow and !render_writer_pending), plus whether any
    * pending written image has has_unsafe_alias. */
   bool pending_alias_image_written;
   bool pending_image_overflow;
   uint16_t pending_image_count;
   struct hk_pending_image pending_images[HK_QUEUE_MAX_PENDING_IMAGES];
   /* An earlier VDM-only submit had external wait semaphores imported onto VDM,
    * and no later CDM has joined VDM since. */
   bool vdm_has_unjoined_wait;
   /* An earlier CDM-only submit had external wait semaphores targeting stages
    * that may execute on VDM, and no later VDM has joined CDM since. */
   bool cdm_has_unjoined_wait;
   /* Latest queue->drm.syncobj point containing an external wait imported by
    * an empty submit, and the bitmask of engines (HK_SYNC_RENDER /
    * HK_SYNC_CDM) that have not yet inherited it. While empty_wait_timeline is
    * non-zero, deferred output-signal transfers from queue->drm.syncobj are
    * disabled so unrelated GPU signals cannot inherit it. */
   uint64_t empty_wait_timeline;
   uint8_t empty_wait_engines;

   /* Timeline-retired GPU scratch BOs for submit-time concatenated scissor/
    * depth-bias tables and immutable inter-CB VDM/CDM prefix streams:
    *   [0] = main VA space (tables + CDM prefix streams)
    *   [1] = render-context aperture (VDM prefix streams) */
   struct list_head scratch_bos[2];
   struct hk_queue_scratch_bo *scratch_cur[2];

   struct {
      /* Asahi kernel queue ID (created lazily on first non-empty submit) */
      uint32_t id;
      uint32_t priority;
      bool created;

      /* Timeline syncobj backing the queue */
      uint32_t syncobj;

      /* Current maximum timeline value for the queue's syncobj. If the
       * syncobj's value equals timeline_value, then all work is complete.
       */
      uint64_t timeline_value;

      /* Separate timeline syncobj ordering WSI presents on this queue so
       * present wait semaphores preserve present-fence order and
       * vkQueueWaitIdle coverage without stalling subsequent vkQueueSubmit
       * batches behind the previous frame's completion.
       */
      uint32_t present_syncobj;
      uint64_t present_timeline_value;
      uint64_t present_joined_value;
   } drm;
};

struct hk_queue *hk_queue_wsi_present_begin(struct hk_queue *queue);
void hk_queue_wsi_present_end(struct hk_queue *prev);

VK_DEFINE_HANDLE_CASTS(hk_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

static inline struct hk_device *
hk_queue_device(struct hk_queue *queue)
{
   return (struct hk_device *)queue->vk.base.device;
}

VkResult hk_queue_init(struct hk_device *dev,
                       const VkDeviceQueueCreateInfo *pCreateInfo,
                       uint32_t index_in_family);

VkResult hk_queue_submit(struct vk_queue *vk_queue,
                         struct vk_queue_submit *submit);

unsigned hk_fill_submit_wait_syncs(struct drm_asahi_sync *syncs,
                                   const struct vk_sync_wait *waits,
                                   unsigned wait_count);

void hk_fill_vdm_command(struct hk_device *dev, struct hk_cs *cs,
                         struct drm_asahi_cmd_render *c);

void hk_queue_scratch_finish(struct hk_device *dev, struct hk_queue *queue);

void hk_queue_finish(struct hk_device *dev, struct hk_queue *queue);
