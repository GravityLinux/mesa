/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 * SPDX-License-Identifier: MIT
 */
#include "gravity/debug.h"
#include "hk_gpu_busy.h"
#include "util/u_wait_watchdog.h"
#include "hk_queue.h"
#include <inttypes.h>
#include "agx_timeline_uapi.h"
#include "hk_buffer.h"

#include "agx_libagx.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "agx_hw.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_physical_device.h"

#include <xf86drm.h>
#include "util/list.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include <unistd.h>
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

#include "hk_private.h"
#include "hk_entrypoints.h"
#include "layout.h"
#include "util/os_time.h"
#include "vk_common_entrypoints.h"
#include "vk_drm_syncobj.h"
#include "vk_sync.h"

static _Thread_local struct hk_queue *hk_wsi_present_queue;

struct hk_queue *
hk_queue_wsi_present_begin(struct hk_queue *queue)
{
   struct hk_queue *prev = hk_wsi_present_queue;
   hk_wsi_present_queue = queue;
   return prev;
}

void
hk_queue_wsi_present_end(struct hk_queue *prev)
{
   hk_wsi_present_queue = prev;
}

/*
 * We need to specially handle submits with no control streams. The kernel
 * can't accept empty submits, but we can end up here in Vulkan for
 * synchronization purposes only. Rather than submit a no-op job (slow),
 * we simply tie the fences together.
 */
static inline int
hk_syncobj_transfer(struct hk_device *dev, uint32_t dst_handle,
                    uint64_t dst_point, uint32_t src_handle,
                    uint64_t src_point, uint32_t flags)
{
   if (unlikely(dev->dev.ops.syncobj_transfer)) {
      return dev->dev.ops.syncobj_transfer(&dev->dev, dst_handle, dst_point,
                                           src_handle, src_point, flags);
   }
   return drmSyncobjTransfer(dev->dev.fd, dst_handle, dst_point, src_handle,
                             src_point, flags);
}

static VkResult
queue_submit_empty(struct hk_device *dev, struct hk_queue *queue,
                   struct vk_queue_submit *submit)
{
   UNUSED int fd = dev->dev.fd;
   /* WSI no-blit presents submit with 0 command buffers to tie present
    * fences/semaphores to the client's present wait semaphores. Keep them on
    * queue->drm.present_syncobj (rather than queue->drm.syncobj) so present
    * fences stay strictly ordered and vkQueueWaitIdle still covers them,
    * without setting queue->empty_wait_timeline and stalling the next frame's
    * GPU submission in drm_sched behind the prior frame's completion.
    *
    * If the queue is in threaded-submit mode, this runs on the submit worker
    * thread where hk_wsi_present_queue is NULL and safely falls back to
    * queue->drm.syncobj (joining any earlier immediate-mode presents once).
    */
   const bool is_wsi_present =
      hk_wsi_present_queue == queue && queue->drm.present_syncobj != 0;
   const uint32_t target_syncobj =
      is_wsi_present ? queue->drm.present_syncobj : queue->drm.syncobj;
   uint64_t *target_timeline = is_wsi_present
                                  ? &queue->drm.present_timeline_value
                                  : &queue->drm.timeline_value;
   const bool join_present_for_threaded =
      !is_wsi_present && queue->drm.present_syncobj != 0 &&
      queue->vk.submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED &&
      queue->drm.present_timeline_value > queue->drm.present_joined_value;
   unsigned import_count = 0;
   for (unsigned i = 0; i < submit->wait_count; ++i) {
      if (submit->waits[i].stage_mask != VK_PIPELINE_STAGE_2_NONE)
         import_count++;
   }
#ifdef HK_WAIT_WATCHDOG
   unsigned wd_count = submit->wait_count + submit->signal_count + 1;
   STACK_ARRAY(struct drm_asahi_sync, wd_syncs, wd_count);
   for (unsigned i = 0; i < submit->wait_count; ++i) {
      wd_syncs[i] = (struct drm_asahi_sync){
         .handle = vk_sync_as_drm_syncobj(submit->waits[i].sync)->syncobj,
         .timeline_value = submit->waits[i].wait_value,
      };
   }
   struct drm_asahi_sync *wd_signals = wd_syncs + submit->wait_count;
   for (unsigned i = 0; i < submit->signal_count; ++i) {
      wd_signals[i] = (struct drm_asahi_sync){
         .handle = vk_sync_as_drm_syncobj(submit->signals[i].sync)->syncobj,
         .timeline_value = submit->signals[i].signal_value,
      };
   }
   wd_signals[submit->signal_count] = (struct drm_asahi_sync){
      .handle = target_syncobj,
      .timeline_value =
         *target_timeline + import_count + (join_present_for_threaded ? 1 : 0),
   };
   struct u_watchdog_objects wd_waits = {
      .objects = &wd_syncs[0].handle, .points = &wd_syncs[0].timeline_value,
      .object_stride = sizeof(*wd_syncs), .point_stride = sizeof(*wd_syncs),
      .count = submit->wait_count, .object32 = true,
   };
   struct u_watchdog_objects wd_out = {
      .objects = &wd_signals[0].handle, .points = &wd_signals[0].timeline_value,
      .object_stride = sizeof(*wd_syncs), .point_stride = sizeof(*wd_syncs),
      .count = submit->signal_count + 1, .object32 = true,
   };
   uint64_t wd_id = u_watchdog_submit(fd, queue->drm.id, wd_waits, wd_out);
   U_WATCHDOG_SCOPE(wd, "HK empty submit transfers", fd, queue->drm.id,
                    wd_id, 0, UINT64_MAX, wd_waits);
#endif
   int wd_result = 0, wd_error = 0;

   if (join_present_for_threaded) {
      uint64_t next_point = queue->drm.timeline_value + 1;
      int ret = hk_syncobj_transfer(dev, queue->drm.syncobj,
                                    next_point,
                                    queue->drm.present_syncobj,
                                    queue->drm.present_timeline_value, 0);
      u_watchdog_ioctl("HK empty submit present join", fd, ret, errno);
      if (ret) {
         wd_result = ret;
         wd_error = errno;
      } else {
         queue->drm.timeline_value = next_point;
         queue->drm.present_joined_value = queue->drm.present_timeline_value;
      }
   }

   /* Transfer waits with a non-empty stage scope into the target timeline.
    * VK_PIPELINE_STAGE_2_NONE waits have an empty execution scope and must
    * not block subsequent signal-only submits on queue->drm.syncobj. */
   for (unsigned i = 0; !wd_result && i < submit->wait_count; ++i) {
      struct vk_sync_wait *wait = &submit->waits[i];

      assert(vk_sync_type_is_drm_syncobj(wait->sync->type));
      const struct vk_drm_syncobj *syncobj = vk_sync_as_drm_syncobj(wait->sync);

      if (queue->completion_initialized &&
          hk_queue_completion_begin(&queue->completion) < 0) {
         wd_result = -1;
         wd_error = EIO;
         break;
      }

      int ret = 0;
      if (wait->stage_mask != VK_PIPELINE_STAGE_2_NONE) {
         uint64_t next_point = *target_timeline + 1;
         ret = hk_syncobj_transfer(dev, target_syncobj, next_point,
                                   syncobj->syncobj, wait->wait_value, 0);
         if (!ret)
            *target_timeline = next_point;
      }
      int transfer_error = errno;
      if (queue->completion_initialized) {
         /* Retain each imported fence independently. Appending another point
          * may otherwise garbage-collect a signaled error from the timeline.
          */
         if (!ret) {
            ret = hk_syncobj_transfer(dev, queue->completion.syncobj, 0,
                                      syncobj->syncobj, wait->wait_value, 0);
            transfer_error = errno;
         }
         int status = hk_queue_completion_end(&queue->completion, ret == 0);
         if (!ret && status < 0) {
            ret = -1;
            transfer_error = -status;
         }
      }
      errno = transfer_error;
      u_watchdog_ioctl("HK empty submit wait transfer", fd, ret, errno);
      if (ret) {
         wd_result = ret;
         wd_error = errno;
      }
   }

   /* Transfer the target timeline into each out fence. They will all be
    * signalled when we reach this point.
    */
   for (unsigned i = 0; !wd_result && i < submit->signal_count; ++i) {
      struct vk_sync_signal *signal = &submit->signals[i];

      assert(vk_sync_type_is_drm_syncobj(signal->sync->type));
      const struct vk_drm_syncobj *syncobj =
         vk_sync_as_drm_syncobj(signal->sync);

      int ret = hk_syncobj_transfer(dev, syncobj->syncobj, signal->signal_value,
                                    target_syncobj, *target_timeline, 0);
      u_watchdog_ioctl("HK empty submit signal transfer", fd, ret, errno);
      if (ret) {
         wd_result = ret;
         wd_error = errno;
      }
   }

   u_watchdog_submit_result(wd_id, wd_result, wd_error);
#ifdef HK_WAIT_WATCHDOG
   /* End the borrowed-array scope before releasing a heap-backed STACK_ARRAY. */
   u_watchdog_end(&wd);
   STACK_ARRAY_FINISH(wd_syncs);
#endif
   /* The timeline value was already advanced: a failed transfer would leave
    * waits on it hanging forever.
    */
   if (wd_result) {
      mesa_loge("empty submit syncobj transfer failed: %s", strerror(wd_error));
      return VK_ERROR_DEVICE_LOST;
   }

   if ((import_count > 0 || join_present_for_threaded) && !is_wsi_present) {
      queue->empty_wait_timeline = queue->drm.timeline_value;
      queue->empty_wait_engines =
         BITFIELD_BIT(HK_SYNC_RENDER) | BITFIELD_BIT(HK_SYNC_CDM);
   }

   return VK_SUCCESS;
}

static void
asahi_fill_cdm_command(struct hk_device *dev, struct hk_cs *cs,
                       struct drm_asahi_cmd_compute *cmd)
{
   size_t len = cs->stream_linked ? cs->root_size : (cs->current - cs->start);

   *cmd = (struct drm_asahi_cmd_compute){
      .flags = (cs->uses_neural ? DRM_ASAHI_COMPUTE_NEURAL : 0) |
               (cs->uses_rt ? DRM_ASAHI_COMPUTE_RT : 0),
      .cdm_ctrl_stream_base = cs->addr,
      .cdm_ctrl_stream_end = cs->addr + len,

      .ts.end.handle = cs->timestamp.end.handle,
      .ts.end.offset = cs->timestamp.end.offset_B,
   };
   if (cs->uses_rt) {
      hk_rt_hw_fill_drm_rt(dev, cs->rt_instanced, &cmd->rt);
   }
}

void
hk_fill_vdm_command(struct hk_device *dev, struct hk_cs *cs,
                    struct drm_asahi_cmd_render *c)
{
   memset(c, 0, sizeof(*c));

   c->vdm_ctrl_stream_base = cs->addr;
   if (cs->apple9_native_mesh) {
      assert(dev->dev.params.features & DRM_ASAHI_FEATURE_NATIVE_MESH);
      c->flags |= DRM_ASAHI_RENDER_NATIVE_MESH;
   } else if ((dev->dev.params.features & DRM_ASAHI_FEATURE_FEW_PRIMITIVES) &&
              agx_has_few_primitives(cs->primitive_count)) {
      c->flags |= DRM_ASAHI_RENDER_FEW_PRIMITIVES;
   }

   c->ppp_ctrl = agx_pack_cr_ppp_control(false, true, false, 1);

   c->width_px = cs->cr.width;
   c->height_px = cs->cr.height;

   c->isp_bgobjdepth = cs->cr.isp_bgobjdepth;
   c->isp_bgobjvals = cs->cr.isp_bgobjvals;

   static_assert(sizeof(c->zls_ctrl) == sizeof(cs->cr.zls_control));
   memcpy(&c->zls_ctrl, &cs->cr.zls_control, sizeof(cs->cr.zls_control));

   c->isp_zls_pixels = agx_is_apple10(&dev->dev)
                          ? agx_pack_cr_isp_zls_pixels_g17g(cs->cr.zls_width,
                                                            cs->cr.zls_height)
                          : agx_pack_cr_isp_zls_pixels(cs->cr.zls_width,
                                                       cs->cr.zls_height);

   c->depth.base = cs->cr.depth.buffer;
   c->depth.stride = cs->cr.depth.stride;
   c->depth.comp_base = cs->cr.depth.meta;
   c->depth.comp_stride = cs->cr.depth.meta_stride;
   c->stencil.base = cs->cr.stencil.buffer;
   c->stencil.stride = cs->cr.stencil.stride;
   c->stencil.comp_base = cs->cr.stencil.meta;
   c->stencil.comp_stride = cs->cr.stencil.meta_stride;

   if (cs->cr.dbias_is_int == U_TRISTATE_YES) {
      c->flags |= DRM_ASAHI_RENDER_DBIAS_IS_INT;
   }

   if (dev->dev.debug & AGX_DBG_NOCLUSTER) {
      c->flags |= DRM_ASAHI_RENDER_NO_VERTEX_CLUSTERING;
   }

   agx_tilebuffer_set_drm_cmd(c, &cs->tib);

   /* Can be 0 for attachmentless rendering with no draws */
   c->samples = MAX2(cs->tib.nr_samples, 1);
   c->layers = cs->cr.layers;

   /* Drawing max size will OOM and fail submission. But vkd3d-proton does this
    * for emulating no-attachment rendering. Clamp to something reasonable and
    * hope this is good enough in practice. This only affects a case that would
    * otherwise be guaranteed broken.
    *
    * XXX: Hack for vkd3d-proton.
    */
   if (c->layers == 2048 && c->width_px == 16384 && c->height_px == 16384) {
      mesa_log(MESA_LOG_WARN, MESA_LOG_TAG, "Clamping massive framebuffer");
      c->layers = 32;
   }

   c->ppp_multisamplectl = cs->ppp_multisamplectl;
   c->sample_size_B = cs->tib.sample_size_B;

   float tan_60 = 1.732051f;
   c->isp_merge_upper_x = fui(tan_60 / cs->cr.width);
   c->isp_merge_upper_y = fui(tan_60 / cs->cr.height);

   c->bg.usc = cs->cr.bg.main.usc;
   c->eot.usc = cs->cr.eot.main.usc;
   c->partial_bg.usc = cs->cr.bg.partial.usc;
   c->partial_eot.usc = cs->cr.eot.partial.usc;
   const bool g17g_color = agx_is_apple10(&dev->dev) && c->sample_size_B != 0;
   c->bg.rsrc_spec = c->partial_bg.rsrc_spec = g17g_color ? 0x40 : 0;
   c->eot.rsrc_spec = c->partial_eot.rsrc_spec = 0;

   if (cs->fragment_stores &&
       (dev->dev.params.features & DRM_ASAHI_FEATURE_FRAGMENT_STORES))
      c->flags |= DRM_ASAHI_RENDER_FRAGMENT_STORES;

   c->isp_scissor_base = cs->uploaded_scissor;
   /* An empty upload may point one past the command pool allocation. There is
    * no table for the kernel to validate or the GPU to read in that case.
    */
   c->isp_dbias_base = cs->depth_bias.size ? cs->uploaded_zbias : 0;

   c->isp_oclqry_base = cs->occlusion_base;

   if (cs->cr.process_empty_tiles ||
       (agx_is_apple10(&dev->dev) && c->sample_size_B == 0 &&
        !c->depth.base && !c->stencil.base))
      c->flags |= DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES;

   if (cs->timestamp.end.handle) {
      c->ts_frag.end.handle = cs->timestamp.end.handle;
      c->ts_frag.end.offset = cs->timestamp.end.offset_B;
   }
}

static void
asahi_fill_sync(struct drm_asahi_sync *sync, struct vk_sync *vk_sync,
                uint64_t value)
{
   if (unlikely(!vk_sync_type_is_drm_syncobj(vk_sync->type))) {
      UNREACHABLE("Unsupported sync type");
      return;
   }

   const struct vk_drm_syncobj *syncobj = vk_sync_as_drm_syncobj(vk_sync);
   *sync = (struct drm_asahi_sync){.handle = syncobj->syncobj};

   if (vk_sync->flags & VK_SYNC_IS_TIMELINE) {
      sync->sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ;
      sync->timeline_value = value;
   } else {
      sync->sync_type = DRM_ASAHI_SYNC_SYNCOBJ;
   }
}

/* Batch up to the kernel's per-submission command limit so a submission uses
 * one ioctl, preserves intra-submit barrier indices, and avoids forced
 * cross-engine joins on mixed-engine batches.
 */
static inline unsigned
max_commands_per_submit(struct hk_device *dev)
{
   return MAX2(1, MIN2(dev->dev.params.max_commands_per_submission,
                       DRM_ASAHI_BARRIER_NONE - 1));
}

unsigned
hk_fill_submit_wait_syncs(struct drm_asahi_sync *syncs,
                          const struct vk_sync_wait *waits,
                          unsigned wait_count)
{
   unsigned out_count = 0;

   for (unsigned i = 0; i < wait_count; ++i) {
      /* The kernel rejects the submission if we try to wait on the same
       * timeline semaphore at multiple points.
       *
       * TODO: Can we relax the UAPI?
       *
       * XXX: This is quadratic time.
       */
      bool skip = false;
      if (waits[i].sync->flags & VK_SYNC_IS_TIMELINE) {
         uint64_t v1 = waits[i].wait_value;
         for (unsigned j = 0; j < wait_count; ++j) {
            uint64_t v2 = waits[j].wait_value;
            if (i != j && waits[i].sync == waits[j].sync &&
                (v1 < v2 || (v1 == v2 && i < j))) {
               skip = true;
               break;
            }
         }

         if (skip)
            continue;
      }

      asahi_fill_sync(&syncs[out_count++], waits[i].sync, waits[i].wait_value);
   }

   return out_count;
}

static VkResult
queue_submit_single(struct hk_device *dev, struct drm_asahi_submit *submit,
                    struct hk_queue *queue, const uint16_t *reasons)
{
   /* A binary output keeps the underlying error-bearing fence alive without
    * a transfer from the timeline. Reuse the syncobj; retain only its immutable
    * sync-file snapshots until retirement. Do this for every ioctl slice.
    */
   struct drm_asahi_submit tracked_submit = *submit;
   STACK_ARRAY(struct drm_asahi_sync, tracked_syncs,
               queue->completion_initialized
                  ? submit->in_sync_count + submit->out_sync_count + 1
                  : 0);
   if (queue->completion_initialized) {
      if (!tracked_syncs)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

      unsigned count = submit->in_sync_count + submit->out_sync_count;
      if (count)
         memcpy(tracked_syncs, (const void *)(uintptr_t)submit->syncs,
                count * sizeof(*tracked_syncs));
      tracked_syncs[count] = (struct drm_asahi_sync){
         .sync_type = DRM_ASAHI_SYNC_SYNCOBJ,
         .handle = queue->completion.syncobj,
      };
      tracked_submit.syncs = (uint64_t)(uintptr_t)tracked_syncs;
      tracked_submit.out_sync_count++;
      submit = &tracked_submit;

      if (hk_queue_completion_begin(&queue->completion) < 0) {
         STACK_ARRAY_FINISH(tracked_syncs);
         return VK_ERROR_DEVICE_LOST;
      }
   }

   int ret;
   int submit_errno;
   {
#ifdef HK_WAIT_WATCHDOG
      const struct drm_asahi_sync *wd_syncs =
         (const void *)(uintptr_t)submit->syncs;
      const struct drm_asahi_sync *wd_signals = wd_syncs + submit->in_sync_count;
      struct u_watchdog_objects wd_waits = {
         .objects = submit->in_sync_count ? &wd_syncs[0].handle : NULL,
         .points = submit->in_sync_count ? &wd_syncs[0].timeline_value : NULL,
         .object_stride = sizeof(*wd_syncs), .point_stride = sizeof(*wd_syncs),
         .count = submit->in_sync_count, .object32 = true,
      };
      struct u_watchdog_objects wd_out = {
         .objects = submit->out_sync_count ? &wd_signals[0].handle : NULL,
         .points = submit->out_sync_count ? &wd_signals[0].timeline_value : NULL,
         .object_stride = sizeof(*wd_syncs), .point_stride = sizeof(*wd_syncs),
         .count = submit->out_sync_count, .object32 = true,
      };
      uint64_t wd_id =
         u_watchdog_submit(dev->dev.fd, submit->queue_id, wd_waits, wd_out);
      U_WATCHDOG_SCOPE(wd, "HK submit ioctl", dev->dev.fd, submit->queue_id,
                       wd_id, 0, UINT64_MAX, wd_waits);
#endif
      /* HK_TIMELINE_FILE: ioctl begin/end records around the submit. */
      uint64_t trace_id = agx_timeline_enabled() ? agx_timeline_id() : 0;
      agx_timeline_submit(TL_IOCTL_BEGIN, trace_id, dev->dev.fd, submit, 0,
                          reasons);
      ret = dev->dev.ops.submit(&dev->dev, submit);
      agx_timeline_emit(TL_IOCTL_END, 0, trace_id, (uint64_t)(int64_t)ret,
                        errno, 0, 0, 0, 0, 0);
      submit_errno = errno;
      if (queue->completion_initialized) {
         int status = hk_queue_completion_end(&queue->completion, ret == 0);
         if (!ret && status < 0) {
            ret = -1;
            submit_errno = -status;
         }
      }
      u_watchdog_submit_result(wd_id, ret, errno);
      u_watchdog_ioctl("HK submit", dev->dev.fd, ret, errno);
   }

   /* The kernel rejects submissions once the GPU has failed (EIO) or when
    * a command is invalid. Either way the queue cannot make progress: report
    * device loss rather than silently dropping the work.
    */
   STACK_ARRAY_FINISH(tracked_syncs);
   if (ret) {
      mesa_loge("DRM_IOCTL_ASAHI_SUBMIT failed: %s", strerror(submit_errno));
      return VK_ERROR_DEVICE_LOST;
   }

   return VK_SUCCESS;
}

/*
 * The kernel/firmware jointly impose a limit on commands per submit ioctl, but
 * we can build up arbitrarily large command buffers. We handle this here by
 * looping the ioctl, submitting slices of the command buffers that are within
 * bounds.
 */
static VkResult
queue_submit_looped(struct hk_device *dev, struct drm_asahi_submit *submit,
                    unsigned command_count, struct hk_queue *queue,
                    const uint16_t *reasons)
{
   uint8_t *cmdbuf = (uint8_t *)(uintptr_t)submit->cmdbuf;
   uint32_t offs = 0;
   unsigned commands_remaining = command_count;

   uint64_t out_syncs =
      submit->syncs + sizeof(struct drm_asahi_sync) * submit->in_sync_count;
   bool seen_vdm = false, seen_cdm = false;
   const unsigned slice_limit = max_commands_per_submit(dev);
   unsigned cmd_index = 0;

   while (commands_remaining) {
      unsigned base_offs = offs;
      unsigned count = 0;
      bool slice_has_vdm = false, slice_has_cdm = false;

      /* Headers already contain slice-relative barriers. Keep each slice
       * within slice_limit commands.
       */
      while (count < commands_remaining && count < slice_limit) {
         struct drm_asahi_cmd_header *cmd = (void *)(cmdbuf + offs);
         if (cmd->cmd_type == DRM_ASAHI_CMD_RENDER) {
            slice_has_vdm = true;
         } else if (cmd->cmd_type == DRM_ASAHI_CMD_COMPUTE) {
            slice_has_cdm = true;
         }
         offs += sizeof(*cmd) + cmd->size;
         count++;
      }

      assert(count > 0);
      commands_remaining -= count;
      bool last = commands_remaining == 0;

      /* Attach in_syncs to the first slice that touches each subqueue so an
       * independent command on the other engine in a later slice cannot start
       * before the submission's wait semaphores signal.
       */
      bool has_in_syncs = submit->in_sync_count > 0 &&
                          ((slice_has_vdm && !seen_vdm) ||
                           (slice_has_cdm && !seen_cdm));
      seen_vdm |= slice_has_vdm;
      seen_cdm |= slice_has_cdm;
      bool has_out_syncs = last;

      struct drm_asahi_submit submit_ioctl = {
         .flags = submit->flags,
         .queue_id = submit->queue_id,
         .cmdbuf = submit->cmdbuf + base_offs,
         .cmdbuf_size = offs - base_offs,

         .syncs = has_in_syncs ? submit->syncs : out_syncs,
         .in_sync_count = has_in_syncs ? submit->in_sync_count : 0,
         .out_sync_count = has_out_syncs ? submit->out_sync_count : 0,
      };

      const uint16_t *slice_reasons = reasons ? reasons + cmd_index : NULL;
      cmd_index += count;
      VkResult result =
         queue_submit_single(dev, &submit_ioctl, queue, slice_reasons);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

struct hk_bind_builder {
   /* Initialized */
   struct hk_device *dev;
   struct vk_object_base *obj_base;
   struct agx_va *va;
   struct hk_image *image;
   struct hk_buffer *buffer;

   /* State */
   struct hk_device_memory *mem;
   VkDeviceSize resourceOffset;
   VkDeviceSize size;
   VkDeviceSize memoryOffset;
   VkResult result;

   /* Array of drm_asahi_gem_bind_op's */
   struct util_dynarray binds;
};

static inline struct hk_bind_builder
hk_bind_builder(struct hk_device *dev, struct vk_object_base *obj_base,
                struct agx_va *va, struct hk_image *image)
{
   struct hk_bind_builder b = {
      .dev = dev,
      .obj_base = obj_base,
      .va = va,
      .image = image,
   };

   b.binds = UTIL_DYNARRAY_INIT;
   return b;
}

static VkResult
hk_flush_bind(struct hk_bind_builder *b)
{
   if (b->result != VK_SUCCESS || b->size == 0) {
      return b->result;
   }

   perf_debug(b->dev, "Sparse bind");

   uint64_t va_addr = b->va->addr + b->resourceOffset;

   /* If we have an image with sparse residency, we have a userspace-managed
    * sparse page table map, which we need to keep in sync with the real
    * kernel-managed page table.  This ensures textures get strict residency
    * semantics, using the hardware sparse support.
    */
   /* Apple9 sparse buffers have no hardware page table, so shaders look up
    * buffer residency by page in buffer->apple9_residency.
    */
   if (b->buffer && b->buffer->apple9_residency != NULL) {
      uint8_t *r = agx_bo_map(b->buffer->apple9_residency);
      if (!r) {
         b->result = vk_error(b->dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         return b->result;
      }
      uint64_t first_page = b->resourceOffset / AIL_PAGESIZE;
      uint64_t end_page =
         MIN2(DIV_ROUND_UP(b->resourceOffset + b->size, AIL_PAGESIZE),
              DIV_ROUND_UP(b->buffer->va->size_B, AIL_PAGESIZE));

      for (uint64_t page = first_page; page < end_page; ++page)
         r[page] = b->mem != NULL;
   }

   if (b->image && b->image->planes[0].sparse_map != NULL) {
      assert(b->image->plane_count == 1 && "multiplane sparse not supported");

      uint32_t *map = agx_bo_map(b->image->planes[0].sparse_map);
      if (!map) {
         b->result = vk_error(b->dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         return b->result;
      }
      uint64_t size_page = ail_bytes_to_pages(b->size);

      struct ail_layout *layout = &b->image->planes[0].layout;
      uint64_t layer_stride_page = ail_bytes_to_pages(layout->layer_stride_B);

      for (unsigned offs_page = 0; offs_page < size_page; offs_page++) {
         /* Determine the target page to bind */
         uint64_t target_page =
            ail_bytes_to_pages(b->resourceOffset) + offs_page;

         /* The page table is per-layer. Fortunately, layers are page-aligned,
          * so we can divide to find the layer & the page relative to the start
          * of the layer, which give us the index into the sparse map.
          *
          * Note that we can end up out-of-bounds since the hardware page size
          * (16k) is smaller than the Vulkan standard sparse block size (65k).
          * Just clamp out-of-bounds maps - there is sufficient VA space for
          * them but not sufficient sparse map space for them.
          */
         uint64_t z = target_page / layer_stride_page;
         if (z >= layout->depth_px)
            break;

         uint64_t page_in_layer = target_page % layer_stride_page;
         unsigned idx = ail_page_to_sparse_index_el(layout, z, page_in_layer);

         bool enabled = b->mem != NULL;
         map[idx] = agx_pack_sparse_block(
            enabled ? va_addr + (offs_page * AIL_PAGESIZE) : 0, enabled,
            enabled);
      }
   }

   /* When the app wants to unbind, replace the bound pages with scratch pages
    * so we don't leave a gap. Sparse buffers map zero_bo read-only in both
    * views (strict soft-fault residency); sparse images map scratch_bo
    * read-write in the primary view (for PBE/EOT writes) and zero_bo read-only
    * in the shadow view, while texture reads consult sparse_map.
    */
   struct drm_asahi_gem_bind_op op;
   struct drm_asahi_gem_bind_op *slot;
   if (!b->mem && b->buffer != NULL && hk_sparse_unbound_unmapped(&b->dev->dev)) {
      /* Map the zero page read-only in both views, see hk_bind_scratch
       * and hk_sparse_unbound_unmapped. */
      op = (struct drm_asahi_gem_bind_op){
         .handle = b->dev->dev.zero_bo->uapi_handle,
         .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_SINGLE_PAGE,
         .addr = b->va->addr + b->resourceOffset,
         .range = b->size,
      };
      slot = util_dynarray_grow(&b->binds, struct drm_asahi_gem_bind_op, 1);
      if (!slot) {
         b->result = vk_error(b->dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         return b->result;
      }
      *slot = op;
      if (hk_va_has_ro_shadow(b->dev, op.addr)) {
         op.addr = agx_rw_addr_to_ro(&b->dev->dev, op.addr);
         slot = util_dynarray_grow(&b->binds, struct drm_asahi_gem_bind_op, 1);
         if (!slot) {
            b->result = vk_error(b->dev, VK_ERROR_OUT_OF_HOST_MEMORY);
            return b->result;
         }
         *slot = op;
      }
      return VK_SUCCESS;
   } else if (!b->mem) {
      op = (struct drm_asahi_gem_bind_op){
         .handle = b->dev->dev.scratch_bo->uapi_handle,
         .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE |
                  DRM_ASAHI_BIND_SINGLE_PAGE,
         .addr = b->va->addr + b->resourceOffset,
         .range = b->size,
      };
   } else {
      hk_memory_record_va_bind(b->dev, b->mem, b->memoryOffset, b->size,
                               va_addr, NULL, NULL);
      op = (struct drm_asahi_gem_bind_op){
         .handle = b->mem->bo->uapi_handle,
         .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE,
         .addr = va_addr,
         .offset = b->memoryOffset,
         .range = b->size,
      };
   }

   slot = util_dynarray_grow(&b->binds, struct drm_asahi_gem_bind_op, 1);
   if (!slot) {
      b->result = vk_error(b->dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      return b->result;
   }
   *slot = op;
   if (!hk_va_has_ro_shadow(b->dev, op.addr))
      return VK_SUCCESS;

   /* Shadow a read-only mapping to the upper half */
   op.flags &= ~DRM_ASAHI_BIND_WRITE;
   op.addr = agx_rw_addr_to_ro(&b->dev->dev, op.addr);

   if (!b->mem) {
      op.handle = b->dev->dev.zero_bo->uapi_handle;
   }

   slot = util_dynarray_grow(&b->binds, struct drm_asahi_gem_bind_op, 1);
   if (!slot) {
      b->result = vk_error(b->dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      return b->result;
   }
   *slot = op;

   return VK_SUCCESS;
}

static VkResult
hk_bind_builder_finish(struct hk_bind_builder *b)
{
   hk_flush_bind(b);

   /* Submit everything to the kernel at once */
   if (b->result == VK_SUCCESS && b->binds.size > 0) {
      int ret = b->dev->dev.ops.bo_bind(
         &b->dev->dev, b->binds.data,
         util_dynarray_num_elements(&b->binds, struct drm_asahi_gem_bind_op));
      if (ret) {
         b->result = vk_errorf(b->dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                               "Sparse VM bind failed: %m");
      }
   }

   util_dynarray_fini(&b->binds);
   return b->result;
}

static void
hk_add_bind(struct hk_bind_builder *b, struct hk_device_memory *mem,
            VkDeviceSize resourceOffset, VkDeviceSize size,
            VkDeviceSize memoryOffset)
{
   /* Discard trivial binds to simplify the below logic. */
   if (size == 0)
      return;

   /* Try to merge with the previous bind */
   if (b->size && b->mem == mem &&
       resourceOffset == b->resourceOffset + b->size &&
       (!mem || memoryOffset == b->memoryOffset + b->size)) {

      b->size += size;
      return;
   }

   /* Otherwise, flush the previous bind and replace with the new one */
   hk_flush_bind(b);
   b->mem = mem;
   b->resourceOffset = resourceOffset;
   b->size = size;
   b->memoryOffset = memoryOffset;
}

static VkResult
hk_sparse_buffer_bind_memory(struct hk_device *device,
                             const VkSparseBufferMemoryBindInfo *bind)
{
   VK_FROM_HANDLE(hk_buffer, buffer, bind->buffer);

   struct hk_bind_builder b =
      hk_bind_builder(device, &buffer->vk.base, buffer->va, NULL);
   b.buffer = buffer;

   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      struct hk_device_memory *cur_mem = NULL;

      if (bind->pBinds[i].memory != VK_NULL_HANDLE)
         cur_mem = hk_device_memory_from_handle(bind->pBinds[i].memory);

      hk_add_bind(&b, cur_mem, bind->pBinds[i].resourceOffset,
                  bind->pBinds[i].size, bind->pBinds[i].memoryOffset);
   }

   return hk_bind_builder_finish(&b);
}

static VkResult
hk_sparse_image_opaque_bind_memory(
   struct hk_device *device, const VkSparseImageOpaqueMemoryBindInfo *bind)
{
   VK_FROM_HANDLE(hk_image, image, bind->image);

   struct hk_bind_builder b =
      hk_bind_builder(device, &image->vk.base, image->planes[0].va, image);

   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      struct hk_device_memory *mem = NULL;
      if (bind->pBinds[i].memory != VK_NULL_HANDLE)
         mem = hk_device_memory_from_handle(bind->pBinds[i].memory);

      VkDeviceSize resourceOffset = bind->pBinds[i].resourceOffset;

      const struct ail_layout *layout = &image->planes[0].layout;
      const bool has_miptail_alias =
         (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) &&
         image->plane_count == 1 &&
         hk_layout_has_miptail_alias(layout, image->vk.mip_levels);
      const uint64_t base_size = align64(layout->size_B, HK_SPARSE_ALIGN_B);

      /* Conceptually, the miptail is a single region at the end of the image's
       * VkMemoryRequirements (starting at base_size). Because layer strides may
       * not be 64 KiB aligned, we internally fan out opaque binds spanning
       * [base_size, base_size + tail_size) into each layer's hardware miptail.
       */
      if (has_miptail_alias) {
         uint64_t tail_offset_B =
            layout->level_offsets_B[layout->mip_tail_first_lod];
         uint64_t bind_end = resourceOffset + bind->pBinds[i].size;
         if (resourceOffset < base_size) {
            /* Bind only non-miptail ranges [z * layer_stride_B,
             * z * layer_stride_B + tail_offset_B) within [0, base_size) so
             * hardware miptail pages are owned exclusively by the logical
             * miptail alias at [base_size, base_size + tail_size). */
            uint64_t direct_end = MIN2(bind_end, layout->size_B);
            uint64_t layer_stride = layout->layer_stride_B;
            if (layer_stride > 0 && resourceOffset < direct_end) {
               uint64_t first_z = resourceOffset / layer_stride;
               uint64_t last_z =
                  MIN2((direct_end - 1) / layer_stride, layout->depth_px - 1);
               for (uint64_t z = first_z; z <= last_z; ++z) {
                  uint64_t layer_base = z * layer_stride;
                  uint64_t seg_start = MAX2(resourceOffset, layer_base);
                  uint64_t seg_end =
                     MIN2(direct_end, layer_base + tail_offset_B);
                  if (seg_start < seg_end) {
                     uint64_t mem_offs =
                        bind->pBinds[i].memoryOffset +
                        (seg_start - resourceOffset);
                     hk_add_bind(&b, mem, seg_start, seg_end - seg_start,
                                 mem_offs);
                  }
               }
            }
         }
         if (bind_end > base_size) {
            uint64_t tail_stride = layout->mip_tail_stride;
            uint64_t alias_start = MAX2(resourceOffset, base_size);
            uint64_t req_start = alias_start - base_size;
            uint64_t req_end = bind_end - base_size;
            uint64_t total_tail = tail_stride * layout->depth_px;
            uint64_t clamped_end = MIN2(req_end, total_tail);

            if (req_start < clamped_end && tail_stride > 0) {
               uint64_t pos = req_start;
               while (pos < clamped_end) {
                  uint64_t z = pos / tail_stride;
                  uint64_t in_layer = pos % tail_stride;
                  uint64_t chunk =
                     MIN2(clamped_end - pos, tail_stride - in_layer);
                  uint64_t image_offs =
                     tail_offset_B + (z * layout->layer_stride_B) + in_layer;
                  uint64_t mem_offs =
                     bind->pBinds[i].memoryOffset +
                     (alias_start - resourceOffset) + (pos - req_start);

                  hk_add_bind(&b, mem, image_offs, chunk, mem_offs);
                  pos += chunk;
               }
            }
         }
      } else {
         hk_add_bind(&b, mem, resourceOffset, bind->pBinds[i].size,
                     bind->pBinds[i].memoryOffset);
      }
   }

   return hk_bind_builder_finish(&b);
}

static void
bind_hw_tile(struct hk_bind_builder *b, struct hk_device_memory *mem,
             struct ail_layout *layout, unsigned layer, unsigned level,
             VkOffset3D offset, VkExtent3D extent, struct ail_tile std_size_el,
             uint64_t mem_offset, unsigned x, unsigned y, unsigned z)
{
   /* offset and (x, y) are in compressed-block units, while
    * ail_get_twiddled_block_B() expects pixel coordinates. */
   uint64_t bo_offset_B = ail_get_twiddled_block_B(
      layout, level,
      (offset.x + x) * util_format_get_blockwidth(layout->format),
      (offset.y + y) * util_format_get_blockheight(layout->format),
      layer + offset.z + z);

   /* Consider the standard tiles in the bound memory to be in raster order, and
    * address accordingly in standard tiles.
    */
   unsigned mem_x_stl = x / std_size_el.width_el;
   unsigned mem_y_stl = y / std_size_el.height_el;
   unsigned extent_w_stl = DIV_ROUND_UP(extent.width, std_size_el.width_el);
   unsigned extent_y_stl = DIV_ROUND_UP(extent.height, std_size_el.height_el);
   uint64_t mem_offs_stl = ((uint64_t)extent_y_stl * extent_w_stl * z) +
                           ((uint64_t)extent_w_stl * mem_y_stl) + mem_x_stl;

   /* There are 4 hardware tiles per standard tile, so offset
    * accordingly for each hardware tile.
    */
   uint64_t mem_offset_B = mem_offset + (mem_offs_stl * 4 * AIL_PAGESIZE);

   if (x % std_size_el.width_el)
      mem_offset_B += AIL_PAGESIZE;

   if (y % std_size_el.height_el)
      mem_offset_B += (2 * AIL_PAGESIZE);

   hk_add_bind(b, mem, bo_offset_B, AIL_PAGESIZE, mem_offset_B);
}

static VkResult
hk_sparse_image_bind_memory(struct hk_device *device,
                            const VkSparseImageMemoryBindInfo *bind)
{
   VK_FROM_HANDLE(hk_image, image, bind->image);
   struct ail_layout *layout = &image->planes[0].layout;

   struct hk_bind_builder b =
      hk_bind_builder(device, &image->vk.base, image->planes[0].va, image);

   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      struct hk_device_memory *mem = NULL;
      if (bind->pBinds[i].memory != VK_NULL_HANDLE)
         mem = hk_device_memory_from_handle(bind->pBinds[i].memory);

      uint64_t mem_offset = bind->pBinds[i].memoryOffset;
      const uint32_t layer = bind->pBinds[i].subresource.arrayLayer;
      const uint32_t level = bind->pBinds[i].subresource.mipLevel;

      VkExtent3D bind_extent = bind->pBinds[i].extent;
      bind_extent.width = DIV_ROUND_UP(
         bind_extent.width, vk_format_get_blockwidth(image->vk.format));
      bind_extent.height = DIV_ROUND_UP(
         bind_extent.height, vk_format_get_blockheight(image->vk.format));

      VkOffset3D bind_offset = bind->pBinds[i].offset;
      bind_offset.x /= vk_format_get_blockwidth(image->vk.format);
      bind_offset.y /= vk_format_get_blockheight(image->vk.format);

      /* Hardware tiles are exactly one page (16K) */
      struct ail_tile tilesize_el = layout->tilesize_el[level];
      unsigned size_B = tilesize_el.width_el * tilesize_el.height_el *
                        ail_get_blocksize_B(layout) * layout->sample_count_sa;

      assert(size_B == AIL_PAGESIZE && "fundamental to AGX");

      /* Standard tiles are exactly 4 pages (65K), consisting of a 2x2 grid of
       * hardware tiles.
       */
      struct ail_tile std_size_el = tilesize_el;
      std_size_el.width_el *= 2;
      std_size_el.height_el *= 2;

      for (unsigned z = 0; z < bind_extent.depth; z += 1) {
         for (unsigned y = 0; y < bind_extent.height;
              y += tilesize_el.height_el) {
            for (unsigned x = 0; x < bind_extent.width;
                 x += tilesize_el.width_el) {
               bind_hw_tile(&b, mem, layout, layer, level, bind_offset,
                            bind_extent, std_size_el, mem_offset, x, y, z);
            }
         }
      }
   }

   return hk_bind_builder_finish(&b);
}

static VkResult
hk_queue_submit_bind_sparse_memory(struct hk_device *device,
                                   struct vk_queue_submit *submission)
{
   assert(submission->command_buffer_count == 0);

   for (uint32_t i = 0; i < submission->buffer_bind_count; ++i) {
      VkResult result =
         hk_sparse_buffer_bind_memory(device, submission->buffer_binds + i);
      if (result != VK_SUCCESS)
         return result;
   }

   for (uint32_t i = 0; i < submission->image_opaque_bind_count; ++i) {
      VkResult result = hk_sparse_image_opaque_bind_memory(
         device, submission->image_opaque_binds + i);
      if (result != VK_SUCCESS)
         return result;
   }

   for (uint32_t i = 0; i < submission->image_bind_count; ++i) {
      VkResult result =
         hk_sparse_image_bind_memory(device, submission->image_binds + i);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

/* Resolve recording-time stream identities only in submission-local storage.
 * In particular, secondary replay, repeated submissions, and simultaneous use
 * must never write queue-relative indices into a recorded command buffer.
 */
static struct hk_sync_stream *
hk_resolve_sync(struct hk_cmd_buffer *cmd, struct hk_sync_state *state,
                uint32_t nr_vdm, uint32_t nr_cdm)
{
   unsigned count = util_dynarray_num_elements(&cmd->sync_remap, uint32_t);
   struct hk_sync_stream *streams = calloc(MAX2(count, 1), sizeof(*streams));
   if (!streams)
      return NULL;

   const uint32_t *remap = cmd->sync_remap.data;
   const struct hk_sync_event *events = cmd->sync_events.data;
   unsigned event_count =
      util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event);

   uint32_t next[HK_SYNC_ENGINE_COUNT] = {nr_vdm, nr_cdm};
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      struct hk_sync_stream *s = &streams[cs->sync_id];
      s->wait = hk_sync_empty();
      s->wait_tiling = hk_sync_empty();
      s->wait_non_att_render = HK_SYNC_NONE;
      memcpy(s->before, next, sizeof(next));
      s->engine = cs->type == HK_CS_CDM ? HK_SYNC_CDM : HK_SYNC_RENDER;
      s->index = ++next[s->engine];
   }

   bool precise = hk_sync_resolve(state, events, event_count, remap, streams,
                                  count, cmd->sync_fallback);
   if (!precise)
      perf_debug(cmd, "Conservative synchronization for reordered helpers");

   return streams;
}

/* Defer a render command's render dependency to its fragment stage when its
 * tiling stage needs no earlier render work. Tiling commands on one queue run
 * in order, and fragment work waits for the same render completions as
 * before. Without that flag the firmware holds the render's tiling until the
 * previous render's fragment work completes, so renders never overlap.
 *
 * A barrier into pre-rasterization stages (as applications commonly write
 * for render targets read by "any shader") orders the render's tiling after
 * earlier renders. That order is observable only through memory the tiling
 * work reads; vertex pipelines do not store (vertexPipelineStoresAndAtomics
 * is false). Earlier renders write their attachments, which only image reads
 * can observe, and memory only when they store, run atomics or capture
 * transform feedback. So when the render's pre-rasterization work reads no
 * images, and reads no buffers while such a writer may still be running, the
 * tiling wait for earlier renders is moot. Index fetch and indirect
 * arguments count as buffer reads.
 *
 * A buffer aliasing an attachment's memory observes the render's writes
 * only for linear attachments (an optimally tiled image's contents are
 * undefined through a buffer alias), so renders storing a linear colour
 * attachment count as writers too.
 */

/* HK_TILING_ELISION_STATS=1 (diagnostic): how renders with an earlier
 * render dependency were classified, printed every 4096 such renders. */
enum hk_tiling_class {
   HK_TILING_FRAGMENT_ONLY, /* no tiling dependency on earlier renders */
   HK_TILING_ELIDED,        /* tiling dependency elided */
   HK_TILING_IMAGES,        /* kept: pre-rasterization reads images */
   HK_TILING_UNKNOWN,       /* kept: unclassified pre-rasterization shader */
   HK_TILING_INTERNAL,      /* kept: meta, XFB, tessellation or geometry */
   HK_TILING_WRITER,        /* kept: reads buffers while a writer may run */
   HK_TILING_CLASSES,
};

static void
hk_tiling_stat(enum hk_tiling_class cls, bool meta)
{
   static uint64_t counts[HK_TILING_CLASSES], total, meta_elided, meta_kept;
   if (!agx_apple9_debug_enabled(AGX_A9_DBG_TILING))
      return;
   counts[cls]++;
   if (meta) {
      if (cls == HK_TILING_FRAGMENT_ONLY || cls == HK_TILING_ELIDED)
         meta_elided++;
      else
         meta_kept++;
   }
   if (++total % 4096 == 0)
      fprintf(stderr, "HK_TILING renders=%" PRIu64 " fragment_only=%" PRIu64
              " elided=%" PRIu64 " images=%" PRIu64 " unknown=%" PRIu64
              " internal=%" PRIu64 " writer=%" PRIu64
              " meta_elided=%" PRIu64 " meta_kept=%" PRIu64 "\n", total,
              counts[HK_TILING_FRAGMENT_ONLY], counts[HK_TILING_ELIDED],
              counts[HK_TILING_IMAGES], counts[HK_TILING_UNKNOWN],
              counts[HK_TILING_INTERNAL],
              counts[HK_TILING_WRITER], meta_elided,
              meta_kept);
}

struct hk_queue_rw_state {
   bool render_writer_pending;
   bool render_image_writer_pending;
   bool pending_alias_image_written;
   bool pending_image_overflow;
   uint16_t pending_image_count;
   struct hk_pending_image pending_images[HK_QUEUE_MAX_PENDING_IMAGES];
};

static void
hk_queue_load_rw(const struct hk_queue *queue, struct hk_queue_rw_state *rw)
{
   rw->render_writer_pending = queue->render_writer_pending;
   rw->render_image_writer_pending = queue->render_image_writer_pending;
   if (!rw->render_image_writer_pending) {
      rw->pending_alias_image_written = false;
      rw->pending_image_overflow = false;
      rw->pending_image_count = 0;
      return;
   }
   rw->pending_alias_image_written = queue->pending_alias_image_written;
   rw->pending_image_overflow = queue->pending_image_overflow;
   rw->pending_image_count =
      MIN2(queue->pending_image_count, HK_QUEUE_MAX_PENDING_IMAGES);
   if (rw->pending_image_count) {
      memcpy(rw->pending_images, queue->pending_images,
             rw->pending_image_count * sizeof(*rw->pending_images));
   }
}

static void
hk_queue_store_rw(struct hk_queue *queue, const struct hk_queue_rw_state *rw)
{
   queue->render_writer_pending = rw->render_writer_pending;
   queue->render_image_writer_pending = rw->render_image_writer_pending;
   queue->pending_alias_image_written = rw->pending_alias_image_written;
   queue->pending_image_overflow = rw->pending_image_overflow;
   queue->pending_image_count = rw->pending_image_count;
   if (rw->pending_image_count) {
      memcpy(queue->pending_images, rw->pending_images,
             rw->pending_image_count * sizeof(*rw->pending_images));
   }
}

static void
hk_queue_add_pending_image(struct hk_device *dev, struct hk_queue *queue,
                           struct hk_queue_rw_state *rw, uint64_t sync_id,
                           uint64_t timeline)
{
   if (rw->pending_image_overflow)
      return;
   for (unsigned i = 0; i < rw->pending_image_count; ++i) {
      if (rw->pending_images[i].sync_id == sync_id) {
         rw->pending_images[i].timeline = timeline;
         return;
      }
   }
   if (rw->pending_image_count == HK_QUEUE_MAX_PENDING_IMAGES &&
       dev->dev.fd >= 0) {
      uint64_t completed = 0;
      if (drmSyncobjQuery(dev->dev.fd, &queue->drm.syncobj, &completed, 1) == 0 &&
          completed > 0) {
         uint16_t out = 0;
         for (unsigned i = 0; i < rw->pending_image_count; ++i) {
            if (rw->pending_images[i].timeline > completed)
               rw->pending_images[out++] = rw->pending_images[i];
         }
         rw->pending_image_count = out;
      }
   }
   if (rw->pending_image_count < HK_QUEUE_MAX_PENDING_IMAGES) {
      rw->pending_images[rw->pending_image_count++] = (struct hk_pending_image){
         .sync_id = sync_id,
         .timeline = timeline,
      };
   } else {
      rw->pending_image_overflow = true;
   }
}

static bool
hk_cs_reads_pending_render_image(const struct hk_queue_rw_state *rw,
                                 const struct hk_cs *cs)
{
   if (!rw->render_image_writer_pending)
      return false;
   /* A pending shader memory/storage-image/linear writer can target any
    * image, including non-attachment textures. */
   if (rw->render_writer_pending)
      return true;
   /* Untracked or wildcard pre-raster reads (UAB, descriptor buffers, dynamic
    * descriptor indexing, overflow, or synthetic unit tests) stay conservative. */
   if (!cs->pre_raster_images_tracked || cs->pre_raster_image_wildcard)
      return true;
   /* Overflowed or wildcard pending render-target writers may match any read. */
   if (rw->pending_image_overflow)
      return true;
   /* When both a pending writer and this reader touch alias/external/sparse/
    * linear images, distinct VkImage handles may alias the same memory. */
   if (cs->pre_raster_reads_alias_image && rw->pending_alias_image_written)
      return true;
   for (unsigned i = 0; i < cs->pre_raster_image_count; ++i) {
      uint64_t id = cs->pre_raster_image_ids[i];
      for (unsigned j = 0; j < rw->pending_image_count; ++j) {
         if (rw->pending_images[j].sync_id == id)
            return true;
      }
   }
   return false;
}

static bool
hk_defer_render_wait(struct hk_device *dev, const struct hk_queue_rw_state *rw,
                     const struct hk_cs *cs, const struct hk_sync_stream *s,
                     uint32_t vdm_tiling_waited_vdm)
{
   if (!(dev->dev.params.features & DRM_ASAHI_FEATURE_FRAGMENT_BARRIER) ||
       s->wait.engine[HK_SYNC_RENDER] == HK_SYNC_NONE)
      return false;
   uint32_t wait_tiling = s->wait_tiling.engine[HK_SYNC_RENDER];
   /* VDM tiling runs in FIFO order on a queue, so a tiling dependency already
    * waited on by an earlier non-deferred render in this submit is satisfied. */
   if (wait_tiling != HK_SYNC_NONE &&
       vdm_tiling_waited_vdm != HK_SYNC_NONE &&
       wait_tiling <= vdm_tiling_waited_vdm)
      wait_tiling = HK_SYNC_NONE;
   enum hk_tiling_class cls =
      wait_tiling == HK_SYNC_NONE                          ? HK_TILING_FRAGMENT_ONLY
      : (cs->pre_raster_reads & HK_READS_INTERNAL)         ? HK_TILING_INTERNAL
      : (cs->pre_raster_reads & HK_READS_UNKNOWN)          ? HK_TILING_UNKNOWN
      : cs->pre_raster_writes                              ? HK_TILING_WRITER
      : ((cs->pre_raster_reads & HK_READS_IMAGES) &&
         hk_cs_reads_pending_render_image(rw, cs))         ? HK_TILING_IMAGES
      : ((cs->pre_raster_reads & HK_READS_BUFFERS) &&
         rw->render_writer_pending)                        ? HK_TILING_WRITER
                                                           : HK_TILING_ELIDED;
   hk_tiling_stat(cls, cs->pre_raster_reads & HK_READS_META);
   return cls == HK_TILING_FRAGMENT_ONLY || cls == HK_TILING_ELIDED;
}

/* Track memory-writing renders for hk_defer_render_wait. A render whose
 * tiling waits for the immediately preceding render (deferring nothing)
 * starts after every earlier render completed, since the render lane runs in
 * order. */
static void
hk_track_render_writes(struct hk_device *dev, struct hk_queue *queue,
                       struct hk_queue_rw_state *rw, const struct hk_cs *cs,
                       const struct hk_sync_stream *s, bool deferred,
                       uint64_t submit_timeline)
{
   if (!deferred && s->wait.engine[HK_SYNC_RENDER] != HK_SYNC_NONE &&
       s->wait.engine[HK_SYNC_RENDER] + 1 == s->index) {
      rw->render_writer_pending = false;
      rw->render_image_writer_pending = false;
      rw->pending_alias_image_written = false;
      rw->pending_image_overflow = false;
      rw->pending_image_count = 0;
   }
   if (cs->merge_writes || cs->linear_store) {
      rw->render_writer_pending = true;
      rw->render_image_writer_pending = true;
      rw->pending_image_overflow = true;
   }
   if (cs->image_store) {
      rw->render_image_writer_pending = true;
      rw->pending_alias_image_written |= cs->written_image_alias;
      if (cs->written_image_wildcard || cs->written_image_count == 0) {
         rw->pending_image_overflow = true;
      } else {
         for (unsigned i = 0; i < cs->written_image_count; ++i) {
            hk_queue_add_pending_image(dev, queue, rw, cs->written_image_ids[i],
                                       submit_timeline);
         }
      }
   }
}

static uint16_t
hk_ioctl_barrier(uint32_t index, uint32_t submitted)
{
   uint32_t rebased = hk_sync_rebase(index, submitted);
   assert(rebased == HK_SYNC_NONE || rebased < DRM_ASAHI_BARRIER_NONE);
   return rebased == HK_SYNC_NONE ? DRM_ASAHI_BARRIER_NONE : rebased;
}

#define HK_QUEUE_SCRATCH_BO_SIZE (64 * 1024)
#define HK_QUEUE_SCRATCH_MAX_IDLE_BOS 4

enum hk_queue_scratch_pool {
   HK_QUEUE_SCRATCH_MAIN = 0,
   HK_QUEUE_SCRATCH_CONTEXT = 1,
   HK_QUEUE_SCRATCH_POOLS = 2,
};

struct hk_queue_scratch_bo {
   struct list_head node;
   struct agx_bo *bo;
   void *map;
   size_t size;
   size_t offset;
   uint64_t retire_timeline;
};

void
hk_queue_scratch_finish(struct hk_device *dev, struct hk_queue *queue)
{
   for (unsigned p = 0; p < HK_QUEUE_SCRATCH_POOLS; ++p) {
      if (!queue->scratch_bos[p].next)
         continue;
      list_for_each_entry_safe(struct hk_queue_scratch_bo, sbo,
                               &queue->scratch_bos[p], node) {
         list_del(&sbo->node);
         agx_bo_unreference(&dev->dev, sbo->bo);
         free(sbo);
      }
      queue->scratch_cur[p] = NULL;
   }
}

static uint64_t
hk_queue_scratch_upload(struct hk_device *dev, struct hk_queue *queue,
                        enum hk_queue_scratch_pool pool,
                        const void *data, size_t size, size_t align,
                        size_t tail_pad, uint64_t submit_timeline)
{
   assert(size > 0 && util_is_power_of_two_nonzero(align));
   if (!queue->scratch_bos[pool].next)
      list_inithead(&queue->scratch_bos[pool]);

   const size_t min_size = size + tail_pad;
   const bool need_oversized = min_size > HK_QUEUE_SCRATCH_BO_SIZE;
   struct hk_queue_scratch_bo *cur = queue->scratch_cur[pool];
   if (cur) {
      size_t off = ALIGN_POT(cur->offset, align);
      if (off + min_size <= cur->size) {
         memcpy((uint8_t *)cur->map + off, data, size);
         cur->offset = off + size;
         cur->retire_timeline = MAX2(cur->retire_timeline, submit_timeline);
         return cur->bo->va->addr + off;
      }
   }

   /* Reclaim a completed scratch BO when available; prune excess idle BOs.
    * Prefer standard 64 KiB BOs for normal uploads and only reuse an oversized
    * scratch BO when min_size > HK_QUEUE_SCRATCH_BO_SIZE so peak oversized BOs
    * retire cleanly once idle.
    */
   struct hk_queue_scratch_bo *reused = NULL;
   uint64_t completed = 0;
   if (dev->dev.fd >= 0 &&
       drmSyncobjQuery(dev->dev.fd, &queue->drm.syncobj, &completed, 1) == 0 &&
       completed > 0) {
      unsigned idle_kept = 0;
      list_for_each_entry_safe(struct hk_queue_scratch_bo, sbo,
                               &queue->scratch_bos[pool], node) {
         if (sbo->retire_timeline > completed)
            continue;
         const bool is_std = sbo->size == HK_QUEUE_SCRATCH_BO_SIZE;
         if (!reused && sbo->size >= min_size && (need_oversized || is_std)) {
            reused = sbo;
            continue;
         }
         if (idle_kept < HK_QUEUE_SCRATCH_MAX_IDLE_BOS && is_std) {
            idle_kept++;
            continue;
         }
         if (queue->scratch_cur[pool] == sbo)
            queue->scratch_cur[pool] = NULL;
         list_del(&sbo->node);
         agx_bo_unreference(&dev->dev, sbo->bo);
         free(sbo);
      }
   }

   if (reused) {
      reused->offset = 0;
      cur = reused;
   } else {
      size_t alloc_size =
         align64(MAX2(min_size, (size_t)HK_QUEUE_SCRATCH_BO_SIZE), AIL_PAGESIZE);
      enum agx_bo_flags bo_flags =
         pool == HK_QUEUE_SCRATCH_CONTEXT ? AGX_BO_CONTEXT : 0;
      const char *label = pool == HK_QUEUE_SCRATCH_CONTEXT
                             ? "Queue VDM merge scratch"
                             : "Queue merge scratch";
      struct agx_bo *bo =
         agx_bo_create(&dev->dev, alloc_size, 0, bo_flags, label);
      if (!bo)
         return 0;
      void *map = agx_bo_map(bo);
      if (!map) {
         agx_bo_unreference(&dev->dev, bo);
         return 0;
      }
      struct hk_queue_scratch_bo *sbo = calloc(1, sizeof(*sbo));
      if (!sbo) {
         agx_bo_unreference(&dev->dev, bo);
         return 0;
      }
      sbo->bo = bo;
      sbo->map = map;
      sbo->size = alloc_size;
      list_addtail(&sbo->node, &queue->scratch_bos[pool]);
      cur = sbo;
   }
   if (cur->size == HK_QUEUE_SCRATCH_BO_SIZE)
      queue->scratch_cur[pool] = cur;

   memcpy(cur->map, data, size);
   cur->offset = size;
   cur->retire_timeline = MAX2(cur->retire_timeline, submit_timeline);
   return cur->bo->va->addr;
}

enum hk_table_reloc_mode {
   HK_TABLE_PREFIX,
   HK_TABLE_SUBARRAY,
   HK_TABLE_APPEND,
};

struct hk_inter_vdm_merge_plan {
   uint32_t needed_vdm;
   enum hk_table_reloc_mode scissor_mode;
   enum hk_table_reloc_mode dbias_mode;
   uint32_t scissor_base;
   uint32_t dbias_base;
};

struct hk_inter_vdm_merge_state {
   struct hk_cs *head_cs;
   struct hk_cs *tail_cs;
   const struct hk_cs *scissor_cs;
   const struct hk_cs *dbias_cs;
   struct util_dynarray scissor_buf;
   struct util_dynarray dbias_buf;
   struct util_dynarray vdm_buf;
   bool vdm_merged;
   bool scissor_concat;
   bool scissor_dirty;
   bool dbias_concat;
   bool dbias_dirty;
   size_t hdr_off;
   size_t render_off;
   uint64_t prims;
   uint32_t waited_vdm;
   enum u_tristate dbias_is_int;
   uint64_t att_may_sample;
   uint64_t att_written;
   bool att_sampleable_layout;
   bool area_mixed;
   bool linear_store;
   bool att_aliased;
};

static void
hk_inter_vdm_merge_init(struct hk_inter_vdm_merge_state *m)
{
   memset(m, 0, sizeof(*m));
   m->scissor_buf = UTIL_DYNARRAY_INIT;
   m->dbias_buf = UTIL_DYNARRAY_INIT;
   m->vdm_buf = UTIL_DYNARRAY_INIT;
   m->waited_vdm = HK_SYNC_NONE;
   m->dbias_is_int = U_TRISTATE_UNSET;
}

static void
hk_inter_vdm_merge_reset(struct hk_inter_vdm_merge_state *m)
{
   m->head_cs = NULL;
   m->tail_cs = NULL;
   m->scissor_cs = NULL;
   m->dbias_cs = NULL;
   m->vdm_merged = false;
   m->scissor_concat = false;
   m->scissor_dirty = false;
   m->dbias_concat = false;
   m->dbias_dirty = false;
   util_dynarray_clear(&m->scissor_buf);
   util_dynarray_clear(&m->dbias_buf);
   util_dynarray_clear(&m->vdm_buf);
   m->hdr_off = 0;
   m->render_off = 0;
   m->prims = 0;
   m->waited_vdm = HK_SYNC_NONE;
   m->dbias_is_int = U_TRISTATE_UNSET;
   m->att_may_sample = 0;
   m->att_written = 0;
   m->att_sampleable_layout = false;
   m->area_mixed = false;
   m->linear_store = false;
   m->att_aliased = false;
}

static void
hk_inter_vdm_merge_fini(struct hk_inter_vdm_merge_state *m)
{
   util_dynarray_fini(&m->scissor_buf);
   util_dynarray_fini(&m->dbias_buf);
   util_dynarray_fini(&m->vdm_buf);
}

struct hk_inter_cdm_merge_state {
   struct hk_cs *head_cs;
   struct hk_cs *tail_cs;
   size_t cdm_off;
   struct util_dynarray cdm_buf;
   bool merged;
};

static void
hk_inter_cdm_merge_init(struct hk_inter_cdm_merge_state *m)
{
   memset(m, 0, sizeof(*m));
   m->cdm_buf = UTIL_DYNARRAY_INIT;
}

static void
hk_inter_cdm_merge_reset(struct hk_inter_cdm_merge_state *m)
{
   m->head_cs = NULL;
   m->tail_cs = NULL;
   m->cdm_off = 0;
   m->merged = false;
   util_dynarray_clear(&m->cdm_buf);
}

static void
hk_inter_cdm_merge_fini(struct hk_inter_cdm_merge_state *m)
{
   util_dynarray_fini(&m->cdm_buf);
}

static bool
hk_plan_table_reloc(const void *cur_data, size_t cur_size,
                    const void *cs_data, size_t cs_size, size_t elem_size,
                    bool can_relocate,
                    enum hk_table_reloc_mode *mode_out,
                    uint32_t *base_out)
{
   assert(cur_size % elem_size == 0 && cs_size % elem_size == 0);
   const size_t min_size = MIN2(cur_size, cs_size);
   if (min_size == 0 || memcmp(cur_data, cs_data, min_size) == 0) {
      *mode_out = HK_TABLE_PREFIX;
      *base_out = 0;
      return true;
   }
   if (!can_relocate)
      return false;

   const uint32_t cur_count = cur_size / elem_size;
   const uint32_t cs_count = cs_size / elem_size;

   /* Bounded subarray lookup avoids growing the table or uploading scratch
    * memory when a merged pass reuses an entry already at a non-zero index. */
   if (cs_count <= cur_count && cur_count <= 64) {
      const uint8_t *cur_bytes = cur_data;
      for (uint32_t k = 1; k + cs_count <= cur_count; ++k) {
         if (memcmp(cur_bytes + (size_t)k * elem_size, cs_data, cs_size) == 0) {
            *mode_out = HK_TABLE_SUBARRAY;
            *base_out = k;
            return true;
         }
      }
   }

   /* Hardware PPP scissor/depth-bias indices are 16-bit (< UINT16_MAX). */
   if ((uint64_t)cur_count + cs_count > UINT16_MAX)
      return false;

   *mode_out = HK_TABLE_APPEND;
   *base_out = cur_count;
   return true;
}

static bool
hk_apply_table_reloc(const struct hk_cs **table_cs,
                     struct util_dynarray *concat_buf, bool *is_concat,
                     bool *dirty, __u64 *cmd_base_ptr,
                     const struct hk_cs *cs,
                     const struct util_dynarray *cs_table,
                     uint64_t cs_uploaded_base,
                     enum hk_table_reloc_mode mode)
{
   if (mode == HK_TABLE_SUBARRAY)
      return true;

   if (mode == HK_TABLE_PREFIX) {
      if (!*is_concat) {
         const struct util_dynarray *cur_table =
            (cs_table == &cs->scissor) ? &(*table_cs)->scissor
                                       : &(*table_cs)->depth_bias;
         if (cs_table->size > cur_table->size) {
            *cmd_base_ptr = cs_uploaded_base;
            *table_cs = cs;
         }
         return true;
      }
      const size_t old_size = concat_buf->size;
      if (cs_table->size > old_size) {
         const size_t extra = cs_table->size - old_size;
         void *dst = util_dynarray_grow_bytes(concat_buf, 1, extra);
         if (!dst)
            return false;
         memcpy(dst, (const uint8_t *)cs_table->data + old_size, extra);
         *dirty = true;
      }
      return true;
   }

   assert(mode == HK_TABLE_APPEND);
   if (!*is_concat) {
      const struct util_dynarray *cur_table =
         (cs_table == &cs->scissor) ? &(*table_cs)->scissor
                                    : &(*table_cs)->depth_bias;
      util_dynarray_clear(concat_buf);
      void *dst =
         util_dynarray_grow_bytes(concat_buf, 1, cur_table->size + cs_table->size);
      if (!dst)
         return false;
      memcpy(dst, cur_table->data, cur_table->size);
      memcpy((uint8_t *)dst + cur_table->size, cs_table->data, cs_table->size);
      *is_concat = true;
      *table_cs = NULL;
      *dirty = true;
      return true;
   }

   void *dst = util_dynarray_grow_bytes(concat_buf, 1, cs_table->size);
   if (!dst)
      return false;
   memcpy(dst, cs_table->data, cs_table->size);
   *dirty = true;
   return true;
}

static VkResult
hk_flush_inter_merge_vdm(struct hk_device *dev, struct hk_queue *queue,
                         struct util_dynarray *payload,
                         struct hk_inter_vdm_merge_state *m,
                         uint64_t submit_timeline)
{
   if (!m->head_cs)
      return VK_SUCCESS;
   struct drm_asahi_cmd_render *prev_cmd =
      (struct drm_asahi_cmd_render *)((char *)payload->data + m->render_off);
   if (m->vdm_merged) {
      void *jump_slot =
         util_dynarray_grow_bytes(&m->vdm_buf, 1, AGX_VDM_STREAM_LINK_LENGTH);
      if (!jump_slot)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      agx_vdm_jump(jump_slot,
                   m->tail_cs->addr - AGX_APPLE9_RENDER_CONTEXT_BASE);
      uint64_t gpu = hk_queue_scratch_upload(
         dev, queue, HK_QUEUE_SCRATCH_CONTEXT, m->vdm_buf.data, m->vdm_buf.size,
         256, HK_CS_PREFETCH_TAIL, submit_timeline);
      if (!gpu)
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      prev_cmd->vdm_ctrl_stream_base = gpu;
      m->vdm_merged = false;
   }
   if (m->scissor_dirty) {
      uint64_t gpu = hk_queue_scratch_upload(
         dev, queue, HK_QUEUE_SCRATCH_MAIN, m->scissor_buf.data,
         m->scissor_buf.size, 64, 0, submit_timeline);
      if (!gpu)
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      prev_cmd->isp_scissor_base = gpu;
      m->scissor_dirty = false;
   }
   if (m->dbias_dirty) {
      uint64_t gpu = hk_queue_scratch_upload(
         dev, queue, HK_QUEUE_SCRATCH_MAIN, m->dbias_buf.data,
         m->dbias_buf.size, 64, 0, submit_timeline);
      if (!gpu)
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      prev_cmd->isp_dbias_base = gpu;
      m->dbias_dirty = false;
   }
   return VK_SUCCESS;
}

static VkResult
hk_flush_inter_merge_cdm(struct hk_device *dev, struct hk_queue *queue,
                         struct util_dynarray *payload,
                         struct hk_inter_cdm_merge_state *m,
                         uint64_t submit_timeline)
{
   if (!m->head_cs || !m->merged)
      return VK_SUCCESS;
   void *jump_slot =
      util_dynarray_grow_bytes(&m->cdm_buf, 1, AGX_CDM_STREAM_LINK_LENGTH);
   if (!jump_slot)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   agx_cdm_jump(jump_slot, m->tail_cs->addr);
   uint64_t gpu = hk_queue_scratch_upload(
      dev, queue, HK_QUEUE_SCRATCH_MAIN, m->cdm_buf.data, m->cdm_buf.size, 256,
      HK_CS_PREFETCH_TAIL, submit_timeline);
   if (!gpu)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   struct drm_asahi_cmd_compute *prev_cdm =
      (struct drm_asahi_cmd_compute *)((char *)payload->data + m->cdm_off);
   prev_cdm->cdm_ctrl_stream_base = gpu;
   prev_cdm->cdm_ctrl_stream_end = gpu + m->cdm_buf.size;
   m->merged = false;
   return VK_SUCCESS;
}

static bool
hk_can_inter_merge_vdm(struct hk_device *dev, const struct hk_queue_rw_state *rw,
                       uint32_t vdm_tiling_waited_vdm, uint32_t nr_vdm,
                       bool queue_had_prior_vdm,
                       const struct hk_inter_vdm_merge_state *m,
                       struct hk_cs *cs, const struct hk_sync_stream *ws,
                       uint32_t wait_vdm, uint32_t wait_cdm,
                       const struct hk_cmd_buffer *cmdbuf,
                       struct hk_inter_vdm_merge_plan *plan)
{
   const struct hk_cs *head_cs = m->head_cs;
   struct hk_cs *tail_cs = m->tail_cs;
   if ((dev->dev.debug & AGX_DBG_NOMERGE) || !head_cs || !tail_cs)
      return false;
   /* Prefix streams are copied into queue scratch BOs without mutating any CB
    * BO; require tail_cs to be a single contiguous chunk. */
   if (tail_cs->stream_linked)
      return false;
   if (wait_cdm != HK_SYNC_NONE)
      return false;

   /* Any render wait on head_cs (nr_vdm) also subsumes earlier renders
    * (< nr_vdm) because hk_sync tracks only the latest render producer per
    * stage. Track the exact earlier VDM index that head_cs must wait on.
    */
   assert(wait_vdm == HK_SYNC_NONE || wait_vdm <= nr_vdm);
   uint32_t needed_vdm = HK_SYNC_NONE;
   if (wait_vdm != HK_SYNC_NONE) {
      if (wait_vdm < nr_vdm) {
         needed_vdm = wait_vdm;
      } else {
         needed_vdm = nr_vdm > 1 ? (nr_vdm - 1)
                                 : (queue_had_prior_vdm ? 0 : HK_SYNC_NONE);
      }
   }
   plan->needed_vdm = needed_vdm;

   const uint32_t wait_tiling = ws->wait_tiling.engine[HK_SYNC_RENDER];
   if (wait_tiling != HK_SYNC_NONE &&
       !(vdm_tiling_waited_vdm != HK_SYNC_NONE &&
         wait_tiling <= vdm_tiling_waited_vdm) &&
       !hk_defer_render_wait(dev, rw, cs, ws, vdm_tiling_waited_vdm))
      return false;

   /* Refuse to merge across a barrier ordering head_cs (nr_vdm) before cs when
    * either side could read the other's attachment writes from DRAM in fragment
    * shaders (unwritten/partial-mask/input-attachment/local-read/feedback
    * components in sampleable layouts, linear buffer aliases, or aliased/
    * sparse/external/swapchain VkImages):
    *  - WAR (m reads component via FS -> cs overwrites component via attachment):
    *    under Vulkan sync rules, COLOR_ATTACHMENT_OUTPUT -> COLOR_ATTACHMENT_OUTPUT
    *    (att_only) logically includes FRAGMENT_SHADER in srcStageMask and needs
    *    no access flags for WAR, so reject on ANY render dependency
    *    (wait_vdm == nr_vdm) whenever m may sample any component written by cs
    *    (or m has linear/aliased attachments).
    *  - RAW (m writes component via attachment -> cs reads component via FS):
    *    requires a non-attachment barrier targeting FRAGMENT_SHADER (or broader),
    *    so reject on wait_non_att_render == nr_vdm whenever cs may sample any
    *    component written by m (or cs has linear/aliased attachments).
    *  - Normal write-only VK_IMAGE_LAYOUT_GENERAL passes (e.g. vkd3d-proton
    *    unified image layouts) with no feedback loop and no SubpassData reads
    *    write all components they target, leaving att_may_sample disjoint from
    *    att_written so inter-CB VDM merging succeeds cleanly.
    */
   if ((wait_vdm == nr_vdm &&
        ((m->att_may_sample & cs->inter_att_written) != 0 ||
         m->linear_store || m->att_aliased)) ||
       (ws->wait_non_att_render == nr_vdm &&
        ((m->att_written & cs->inter_att_may_sample) != 0 ||
         cs->linear_store || cs->inter_att_aliased)))
      return false;

   if (!head_cs->inter_merge_end_ok || !cs->inter_merge_end_ok ||
       !cs->inter_merge_no_clear || !head_cs->is_first_cs || !cs->is_first_cs)
      return false;

   if (head_cs->apple9_native_mesh || cs->apple9_native_mesh ||
       tail_cs->timestamp.end.handle || cs->timestamp.end.handle ||
       head_cs->occlusion_base || cs->occlusion_base ||
       head_cs->writes_query_stats || cs->writes_query_stats ||
       head_cs->merge_writes || cs->merge_writes ||
       head_cs->feedback_color || cs->feedback_color ||
       head_cs->feedback_decompression || cs->feedback_decompression ||
       cs->cr.process_empty_tiles || cs->stats.cmds == 0)
      return false;

   if (cs->addr < AGX_APPLE9_RENDER_CONTEXT_BASE ||
       cs->addr - AGX_APPLE9_RENDER_CONTEXT_BASE > UINT32_MAX)
      return false;

   uint32_t *tail_term = (uint32_t *)tail_cs->current - 8;
   uint32_t *cur_term = (uint32_t *)cs->current - 8;
   if ((void *)tail_term < tail_cs->chunk.cpu || tail_term[0] != (6u << 29) ||
       (void *)cur_term < cs->chunk.cpu || cur_term[0] != (6u << 29))
      return false;

   if (memcmp(&head_cs->inter_key, &cs->inter_key, sizeof(cs->inter_key)) != 0)
      return false;

   if (head_cs->inter_store_mask != cs->inter_store_mask ||
       head_cs->inter_ds_store_mask != cs->inter_ds_store_mask ||
       head_cs->inter_raw_color_mask != cs->inter_raw_color_mask ||
       head_cs->inter_raw_ds_mask != cs->inter_raw_ds_mask ||
       head_cs->inter_no_store_color_mask != cs->inter_no_store_color_mask ||
       head_cs->inter_no_store_ds_mask != cs->inter_no_store_ds_mask ||
       ((head_cs->inter_elided_partial_load || cs->inter_elided_partial_load ||
         m->att_sampleable_layout || cs->inter_att_sampleable_layout) &&
        (m->area_mixed || cs->inter_area_mixed ||
         memcmp(&head_cs->inter_area, &cs->inter_area,
                sizeof(cs->inter_area)) != 0)))
      return false;

   if (head_cs->cr.width != cs->cr.width ||
       head_cs->cr.height != cs->cr.height ||
       head_cs->cr.layers != cs->cr.layers ||
       head_cs->ppp_multisamplectl != cs->ppp_multisamplectl ||
       memcmp(&head_cs->tib, &cs->tib, sizeof(cs->tib)) != 0 ||
       memcmp(&head_cs->cr.depth, &cs->cr.depth, sizeof(cs->cr.depth)) != 0 ||
       memcmp(&head_cs->cr.stencil, &cs->cr.stencil, sizeof(cs->cr.stencil)) != 0)
      return false;

   if (cs->cr.dbias_is_int != U_TRISTATE_UNSET &&
       m->dbias_is_int != U_TRISTATE_UNSET &&
       m->dbias_is_int != cs->cr.dbias_is_int)
      return false;

   /* Non-prefix PPP scissor/depth-bias relocation patches PPP records in place
    * on the incoming CB, so gate relocation (not prefix-compatible merges!) on
    * first-submit non-simultaneous CBs. */
   const bool can_relocate =
      !cmdbuf->simultaneous_use && cmdbuf->submit_count == 0 &&
      !cs->ppp_patches_oom && cs->ppp_index_patches.size > 0;
   const void *cur_scissor_data =
      m->scissor_concat ? m->scissor_buf.data : m->scissor_cs->scissor.data;
   const size_t cur_scissor_size =
      m->scissor_concat ? m->scissor_buf.size : m->scissor_cs->scissor.size;
   if (!hk_plan_table_reloc(cur_scissor_data, cur_scissor_size,
                            cs->scissor.data, cs->scissor.size,
                            AGX_SCISSOR_LENGTH, can_relocate,
                            &plan->scissor_mode, &plan->scissor_base))
      return false;

   const void *cur_dbias_data =
      m->dbias_concat ? m->dbias_buf.data : m->dbias_cs->depth_bias.data;
   const size_t cur_dbias_size =
      m->dbias_concat ? m->dbias_buf.size : m->dbias_cs->depth_bias.size;
   if (!hk_plan_table_reloc(cur_dbias_data, cur_dbias_size,
                            cs->depth_bias.data, cs->depth_bias.size,
                            AGX_DEPTH_BIAS_LENGTH, can_relocate,
                            &plan->dbias_mode, &plan->dbias_base))
      return false;

   return true;
}

static bool
hk_can_inter_merge_cdm(struct hk_device *dev, const struct hk_cs *head_cs,
                       struct hk_cs *tail_cs, struct hk_cs *cs,
                       uint32_t wait_vdm, bool injected_vdm_wait)
{
   if ((dev->dev.debug & AGX_DBG_NOMERGE) || !head_cs || !tail_cs)
      return false;
   /* Prefix CDM chunks are copied into queue scratch BOs (never mutating any
    * CB BO), allowing simultaneous-use and resubmitted CBs to merge freely. */
   if (tail_cs->stream_linked || head_cs->uses_rt || tail_cs->uses_rt ||
       cs->uses_rt)
      return false;
   if (injected_vdm_wait || wait_vdm != HK_SYNC_NONE)
      return false;
   if (tail_cs->timestamp.end.handle || cs->timestamp.end.handle ||
       !tail_cs->end_flush || !cs->end_flush ||
       tail_cs->end_reason == HK_CS_END_PASS_SPLIT ||
       (tail_cs->sync_stages == HK_SYNC_QUERY) !=
          (cs->sync_stages == HK_SYNC_QUERY))
      return false;

   uint32_t *tail_term = (uint32_t *)tail_cs->current - 2;
   uint32_t *cur_term = (uint32_t *)cs->current - 2;
   if ((void *)tail_term < tail_cs->chunk.cpu || tail_term[0] != (2u << 29) ||
       (void *)cur_term < cs->chunk.cpu || cur_term[0] != (2u << 29))
      return false;

   return true;
}

static void
hk_rebase_merged_engine_dep(struct hk_sync_dep *dep,
                            enum hk_sync_engine engine, uint32_t nr_engine)
{
   if (dep->engine[engine] != HK_SYNC_NONE && dep->engine[engine] > nr_engine)
      dep->engine[engine]--;
}

static void
hk_rebase_merged_engine_sync(struct hk_sync_state *sync,
                             struct hk_sync_stream *streams, size_t nr_streams,
                             enum hk_sync_engine engine, uint32_t nr_engine)
{
   for (unsigned s = 0; s < HK_SYNC_STAGE_COUNT; ++s) {
      hk_rebase_merged_engine_dep(&sync->frontier[s], engine, nr_engine);
      hk_rebase_merged_engine_dep(&sync->pending[s], engine, nr_engine);
      hk_rebase_merged_engine_dep(&sync->cross_frontier[s], engine, nr_engine);
      hk_rebase_merged_engine_dep(&sync->cross_pending[s], engine, nr_engine);
      if (engine == HK_SYNC_RENDER &&
          sync->non_att_pending[s] != HK_SYNC_NONE &&
          sync->non_att_pending[s] > nr_engine)
         sync->non_att_pending[s]--;
   }
   for (size_t i = 0; i < nr_streams; ++i) {
      if (streams[i].engine == engine && streams[i].index != HK_SYNC_NONE &&
          streams[i].index > nr_engine)
         streams[i].index--;
      if (streams[i].before[engine] > nr_engine)
         streams[i].before[engine]--;
      hk_rebase_merged_engine_dep(&streams[i].wait, engine, nr_engine);
      hk_rebase_merged_engine_dep(&streams[i].wait_tiling, engine, nr_engine);
      if (engine == HK_SYNC_RENDER &&
          streams[i].wait_non_att_render != HK_SYNC_NONE &&
          streams[i].wait_non_att_render > nr_engine)
         streams[i].wait_non_att_render--;
   }
}

DEBUG_GET_ONCE_BOOL_OPTION(hk_abort_before_submit, "HK_ABORT_BEFORE_SUBMIT", false)
DEBUG_GET_ONCE_BOOL_OPTION(hk_null_submit, "HK_NULL_SUBMIT", false)

static VkResult
queue_submit(struct hk_device *dev, struct hk_queue *queue,
             struct vk_queue_submit *submit)
{
   if (debug_get_option_hk_abort_before_submit()) {
      fprintf(stderr, "hk-replay: HK_ABORT_BEFORE_SUBMIT, exiting before the "
                      "first queue submit\n");
      _exit(3);
   }

   /* TODO: Support asynchronous sparse queue? */
   if (submit->buffer_bind_count || submit->image_bind_count ||
       submit->image_opaque_bind_count) {
      while (submit->wait_count > 0) {
         VkResult wait_res = vk_sync_wait_many(
            &dev->vk, submit->wait_count, submit->waits, VK_SYNC_WAIT_COMPLETE,
            os_time_get_absolute_timeout(100000000ULL));
         if (wait_res == VK_SUCCESS)
            break;
         if (wait_res == VK_TIMEOUT) {
            VkResult status = vk_device_check_status(&dev->vk);
            if (status != VK_SUCCESS)
               return status;
            continue;
         }
         return wait_res;
      }

      VkResult result = hk_queue_submit_bind_sparse_memory(dev, submit);
      if (result != VK_SUCCESS)
         return result;
   }

   /* Diagnostic: run an application (a GFXR replay) with no GPU work at
    * all. Command buffers are dropped; fences and semaphores signal as for an
    * empty submit.
    */
   if (debug_get_option_hk_null_submit())
      return queue_submit_empty(dev, queue, submit);

   if (queue->empty_wait_timeline != 0 &&
       !dev->dev.ops.syncobj_transfer && dev->dev.fd >= 0) {
      uint64_t completed = 0;
      if (drmSyncobjQuery(dev->dev.fd, &queue->drm.syncobj, &completed, 1) == 0 &&
          completed >= queue->empty_wait_timeline) {
         queue->empty_wait_timeline = 0;
         queue->empty_wait_engines = 0;
      }
   }

   if (hk_cpu_level) {
      for (unsigned i = 0; i < submit->command_buffer_count; ++i) {
         struct hk_cmd_buffer *cmdbuf =
            (struct hk_cmd_buffer *)submit->command_buffers[i];
         hk_cpu_timing_note_feedback(&cmdbuf->feedback_stats);
      }
   }

   unsigned command_count = 0;

   /* Gather the number of individual commands to submit up front */
   const bool upgrade_narrow_cdm = hk_device_has_va_alias(dev);
   for (unsigned i = 0; i < submit->command_buffer_count; ++i) {
      struct hk_cmd_buffer *cmdbuf =
         (struct hk_cmd_buffer *)submit->command_buffers[i];

      if (unlikely(upgrade_narrow_cdm))
         hk_cmd_upgrade_narrow_cdm_barriers(cmdbuf, dev);

      command_count += list_length(&cmdbuf->control_streams);
   }

   perf_debug_dev(&dev->dev,
                  "Submitting %u control streams (%u command buffers)",
                  command_count, submit->command_buffer_count);

   struct hk_sync_state sync = queue->sync;
   if (command_count == 0) {
      for (unsigned i = 0; i < submit->command_buffer_count; ++i) {
         struct hk_cmd_buffer *cmd = (void *)submit->command_buffers[i];
         struct hk_sync_stream *streams = hk_resolve_sync(cmd, &sync, 0, 0);
         if (!streams)
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         free(streams);
      }
      VkResult result = queue_submit_empty(dev, queue, submit);
      if (result == VK_SUCCESS) {
         hk_sync_next_submit_waited2(&sync, HK_SYNC_NONE, HK_SYNC_NONE, 0, 0);
         queue->sync = sync;
         for (unsigned i = 0; i < submit->command_buffer_count; ++i)
            ((struct hk_cmd_buffer *)submit->command_buffers[i])->submit_count++;
      }
      return result;
   }

   if (!queue->drm.created) {
      int qret = agx_create_command_queue(&dev->dev, queue->drm.priority,
                                          &queue->drm.id);
      if (qret < 0) {
         return vk_device_set_lost(&dev->vk,
                                   "DRM_IOCTL_ASAHI_QUEUE_CREATE failed: %s",
                                   strerror(-qret));
      }
      queue->drm.created = true;
   }

   const uint64_t pending_empty_wait = queue->empty_wait_timeline;
   const bool join_present_for_threaded =
      hk_wsi_present_queue != queue && queue->drm.present_syncobj != 0 &&
      queue->vk.submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED &&
      queue->drm.present_timeline_value > queue->drm.present_joined_value;
   const bool wait_present_for_submit =
      join_present_for_threaded ||
      (hk_wsi_present_queue == queue && queue->drm.present_syncobj != 0 &&
       queue->drm.present_timeline_value > 1);
   STACK_ARRAY(struct drm_asahi_sync, syncs,
               submit->wait_count + (pending_empty_wait ? 1 : 0) +
               (wait_present_for_submit ? 1 : 0) +
               submit->signal_count + 1);
   if (!syncs)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   unsigned wait_count =
      hk_fill_submit_wait_syncs(syncs, submit->waits, submit->wait_count);
   if (pending_empty_wait) {
      /* Preserve pending non-NONE empty-submit wait dependencies across both
       * VDM and CDM engines before advancing queue->drm.timeline_value. */
      syncs[wait_count++] = (struct drm_asahi_sync){
         .sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ,
         .handle = queue->drm.syncobj,
         .timeline_value = pending_empty_wait,
      };
   }
   if (wait_present_for_submit) {
      /* Order a blit present (or the first command-bearing threaded submit
       * after an immediate-mode present) after earlier immediate-mode presents
       * on the same queue. */
      syncs[wait_count++] = (struct drm_asahi_sync){
         .sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ,
         .handle = queue->drm.present_syncobj,
         .timeline_value = queue->drm.present_timeline_value,
      };
   }

   /* Now setup the command structs */
   struct util_dynarray payload = UTIL_DYNARRAY_INIT;

   unsigned nr_vdm = 0, nr_cdm = 0;
   unsigned slice_vdm = 0, slice_cdm = 0;
   unsigned slice_cmds = 0;
   size_t last_cmd_offset = 0;
   bool slice_waits_vdm = false, slice_waits_cdm = false;
   uint32_t vdm_waited_cdm = HK_SYNC_NONE, cdm_waited_vdm = HK_SYNC_NONE;
   uint32_t vdm_tiling_waited_vdm = HK_SYNC_NONE;
   const unsigned slice_limit = max_commands_per_submit(dev);
   const uint64_t submit_timeline = queue->drm.timeline_value + 1;
   bool queue_had_prior_vdm = sync.vdm_unwaited;
   for (unsigned s = 0; !queue_had_prior_vdm && s < HK_SYNC_STAGE_COUNT; ++s) {
      if (sync.frontier[s].engine[HK_SYNC_RENDER] != HK_SYNC_NONE ||
          sync.pending[s].engine[HK_SYNC_RENDER] != HK_SYNC_NONE)
         queue_had_prior_vdm = true;
   }
   struct hk_queue_rw_state rw;
   hk_queue_load_rw(queue, &rw);
   struct hk_inter_vdm_merge_state vmerge;
   hk_inter_vdm_merge_init(&vmerge);
   struct hk_inter_cdm_merge_state cmerge;
   hk_inter_cdm_merge_init(&cmerge);
   uint16_t *reasons =
      agx_timeline_enabled() ? malloc(command_count * sizeof(*reasons)) : NULL;
   unsigned reason_count = 0;
   struct hk_sync_stream *streams = NULL;
   VkResult build_result = VK_SUCCESS;

   for (unsigned i = 0; i < submit->command_buffer_count; ++i) {
      struct hk_cmd_buffer *cmdbuf =
         (struct hk_cmd_buffer *)submit->command_buffers[i];

      streams = hk_resolve_sync(cmdbuf, &sync, nr_vdm, nr_cdm);
      if (!streams) {
         build_result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail_build;
      }
      const size_t nr_cmdbuf_streams =
         util_dynarray_num_elements(&cmdbuf->sync_remap, uint32_t);

      list_for_each_entry(struct hk_cs, cs, &cmdbuf->control_streams, node) {
         if (cs->inter_patched_ppp && !cmdbuf->simultaneous_use) {
            util_dynarray_foreach(&cs->ppp_index_patches,
                                  struct hk_ppp_index_patch, p)
               *p->word = p->orig_val;
            cs->inter_patched_ppp = false;
         }
         if (slice_cmds == 0 || slice_cmds >= slice_limit) {
            build_result = hk_flush_inter_merge_vdm(
               dev, queue, &payload, &vmerge, submit_timeline);
            if (build_result != VK_SUCCESS)
               goto fail_build;
            build_result = hk_flush_inter_merge_cdm(
               dev, queue, &payload, &cmerge, submit_timeline);
            if (build_result != VK_SUCCESS)
               goto fail_build;
            slice_vdm = nr_vdm;
            slice_cdm = nr_cdm;
            slice_cmds = 0;
            slice_waits_vdm = false;
            slice_waits_cdm = false;
            hk_inter_vdm_merge_reset(&vmerge);
            hk_inter_cdm_merge_reset(&cmerge);
         }
         const struct hk_sync_dep *wait = &streams[cs->sync_id].wait;
         uint32_t wait_vdm = wait->engine[HK_SYNC_RENDER];
         uint32_t wait_cdm = wait->engine[HK_SYNC_CDM];
         UNUSED bool injected_cdm_wait = false;
         bool injected_vdm_wait = false;
         if (cs->type == HK_CS_VDM && nr_vdm == 0 &&
             queue->cdm_has_unjoined_wait && wait_cdm == HK_SYNC_NONE) {
            /* An earlier CDM-only submit had wait semaphores targeting stages
             * that VDM can execute; join CDM before the first VDM command. */
            wait_cdm = 0;
            injected_cdm_wait = true;
         } else if (cs->type == HK_CS_CDM && nr_cdm == 0 &&
                    queue->vdm_has_unjoined_wait && wait_vdm == HK_SYNC_NONE) {
            /* An earlier VDM-only submit had wait semaphores imported onto VDM;
             * join VDM once before the first CDM command. */
            wait_vdm = 0;
            injected_vdm_wait = true;
         }
         const uint32_t orig_wait_vdm = wait_vdm;
         const uint32_t orig_wait_cdm = wait_cdm;
         if (cs->type == HK_CS_VDM && wait_cdm != HK_SYNC_NONE) {
            /* VDM subqueue order means a later render does not need to repeat
             * a CDM wait already satisfied by an earlier render's tiling. */
            if (vdm_waited_cdm != HK_SYNC_NONE && wait_cdm <= vdm_waited_cdm)
               wait_cdm = HK_SYNC_NONE;
            else
               vdm_waited_cdm = wait_cdm;
         } else if (cs->type == HK_CS_CDM && wait_vdm != HK_SYNC_NONE) {
            /* CDM subqueue order means a later compute command does not need
             * to repeat a VDM wait already satisfied by an earlier compute
             * command on the same queue. */
            if (cdm_waited_vdm != HK_SYNC_NONE && wait_vdm <= cdm_waited_vdm)
               wait_vdm = HK_SYNC_NONE;
            else
               cdm_waited_vdm = wait_vdm;
         }

         if (cs->type == HK_CS_CDM &&
             hk_can_inter_merge_cdm(dev, cmerge.head_cs, cmerge.tail_cs, cs,
                                    wait_vdm, injected_vdm_wait)) {
            uint32_t *tail_term = (uint32_t *)cmerge.tail_cs->current - 2;
            const size_t prefix_bytes =
               (uint8_t *)tail_term - (uint8_t *)cmerge.tail_cs->start;
            if (prefix_bytes) {
               uint8_t *dst =
                  util_dynarray_grow_bytes(&cmerge.cdm_buf, 1, prefix_bytes);
               if (!dst) {
                  build_result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
                  goto fail_build;
               }
               memcpy(dst, cmerge.tail_cs->start, prefix_bytes);
               if (prefix_bytes >= AGX_CDM_BARRIER_LENGTH &&
                   (uint8_t *)cmerge.tail_cs->end_flush +
                         AGX_CDM_BARRIER_LENGTH ==
                      (uint8_t *)tail_term &&
                   !cs->head_indirect && !cmerge.tail_cs->meta && !cs->meta &&
                   !cmerge.tail_cs->uses_rt && !cs->uses_rt &&
                   dev->dev.chip == AGX_CHIP_G16G) {
                  uint32_t barrier =
                     hk_device_has_va_alias(dev)
                        ? hk_apple9_va_alias_barrier_word(dev)
                        : 0x60000160u;
                  memcpy(dst + prefix_bytes - AGX_CDM_BARRIER_LENGTH, &barrier,
                         sizeof(barrier));
               }
            }
            if (cs->uses_neural) {
               struct drm_asahi_cmd_compute *prev_cdm =
                  (struct drm_asahi_cmd_compute *)((char *)payload.data +
                                                   cmerge.cdm_off);
               prev_cdm->flags |= DRM_ASAHI_COMPUTE_NEURAL;
            }
            cmerge.merged = true;
            hk_rebase_merged_engine_sync(&sync, streams, nr_cmdbuf_streams,
                                         HK_SYNC_CDM, nr_cdm);
            cmerge.tail_cs = cs;
            continue;
         }

         struct hk_inter_vdm_merge_plan plan;
         if (cs->type == HK_CS_VDM && !injected_cdm_wait &&
             hk_can_inter_merge_vdm(dev, &rw, vdm_tiling_waited_vdm, nr_vdm,
                                    queue_had_prior_vdm, &vmerge, cs,
                                    &streams[cs->sync_id], wait_vdm, wait_cdm,
                                    cmdbuf, &plan)) {
            struct drm_asahi_cmd_render *prev_cmd =
               (struct drm_asahi_cmd_render *)((char *)payload.data +
                                               vmerge.render_off);
            if (!hk_apply_table_reloc(&vmerge.scissor_cs, &vmerge.scissor_buf,
                                      &vmerge.scissor_concat,
                                      &vmerge.scissor_dirty,
                                      &prev_cmd->isp_scissor_base, cs,
                                      &cs->scissor, cs->uploaded_scissor,
                                      plan.scissor_mode) ||
                !hk_apply_table_reloc(&vmerge.dbias_cs, &vmerge.dbias_buf,
                                      &vmerge.dbias_concat,
                                      &vmerge.dbias_dirty,
                                      &prev_cmd->isp_dbias_base, cs,
                                      &cs->depth_bias, cs->uploaded_zbias,
                                      plan.dbias_mode)) {
               build_result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail_build;
            }
            uint32_t *tail_term = (uint32_t *)vmerge.tail_cs->current - 8;
            const size_t prefix_bytes =
               (uint8_t *)tail_term - (uint8_t *)vmerge.tail_cs->start;
            if (prefix_bytes) {
               void *dst =
                  util_dynarray_grow_bytes(&vmerge.vdm_buf, 1, prefix_bytes);
               if (!dst) {
                  build_result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
                  goto fail_build;
               }
               memcpy(dst, vmerge.tail_cs->start, prefix_bytes);
            }
            vmerge.vdm_merged = true;
            if (plan.scissor_base || plan.dbias_base) {
               util_dynarray_foreach(&cs->ppp_index_patches,
                                     struct hk_ppp_index_patch, p) {
                  uint32_t s = (p->orig_val & 0xffffu) + plan.scissor_base;
                  uint32_t d = (p->orig_val >> 16) + plan.dbias_base;
                  assert(s <= UINT16_MAX && d <= UINT16_MAX);
                  *p->word = s | (d << 16);
               }
               cs->inter_patched_ppp = true;
            }
            if (plan.needed_vdm != HK_SYNC_NONE &&
                (vmerge.waited_vdm == HK_SYNC_NONE ||
                 vmerge.waited_vdm < plan.needed_vdm)) {
               struct drm_asahi_cmd_header *prev_hdr =
                  (struct drm_asahi_cmd_header *)((char *)payload.data +
                                                  vmerge.hdr_off);
               prev_hdr->vdm_barrier =
                  hk_ioctl_barrier(plan.needed_vdm, slice_vdm);
               slice_waits_vdm |= prev_hdr->vdm_barrier == 0;
               if (vmerge.waited_vdm == HK_SYNC_NONE &&
                   (dev->dev.params.features &
                    DRM_ASAHI_FEATURE_FRAGMENT_BARRIER)) {
                  prev_cmd->flags |= DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT;
               }
               vmerge.waited_vdm = plan.needed_vdm;
               if (!(prev_cmd->flags & DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT) &&
                   (vdm_tiling_waited_vdm == HK_SYNC_NONE ||
                    vdm_tiling_waited_vdm < plan.needed_vdm)) {
                  vdm_tiling_waited_vdm = plan.needed_vdm;
               }
            }
            vmerge.prims += cs->primitive_count;
            if ((prev_cmd->flags & DRM_ASAHI_RENDER_FEW_PRIMITIVES) &&
                !agx_has_few_primitives(vmerge.prims))
               prev_cmd->flags &= ~DRM_ASAHI_RENDER_FEW_PRIMITIVES;
            if (cs->cr.dbias_is_int != U_TRISTATE_UNSET) {
               assert(vmerge.dbias_is_int == U_TRISTATE_UNSET ||
                      vmerge.dbias_is_int == cs->cr.dbias_is_int);
               vmerge.dbias_is_int = cs->cr.dbias_is_int;
               if (vmerge.dbias_is_int == U_TRISTATE_YES)
                  prev_cmd->flags |= DRM_ASAHI_RENDER_DBIAS_IS_INT;
            }
            if (cs->fragment_stores &&
                (dev->dev.params.features & DRM_ASAHI_FEATURE_FRAGMENT_STORES))
               prev_cmd->flags |= DRM_ASAHI_RENDER_FRAGMENT_STORES;
            vmerge.att_may_sample |= cs->inter_att_may_sample;
            vmerge.att_written |= cs->inter_att_written;
            vmerge.att_sampleable_layout |= cs->inter_att_sampleable_layout;
            vmerge.area_mixed |= cs->inter_area_mixed;
            if (memcmp(&vmerge.head_cs->inter_area, &cs->inter_area,
                       sizeof(cs->inter_area)) != 0)
               vmerge.area_mixed = true;
            vmerge.linear_store |= cs->linear_store;
            vmerge.att_aliased |= cs->inter_att_aliased;
            hk_track_render_writes(dev, queue, &rw, cs, &streams[cs->sync_id],
                                   true, submit_timeline);
            hk_rebase_merged_engine_sync(&sync, streams, nr_cmdbuf_streams,
                                         HK_SYNC_RENDER, nr_vdm);
            vmerge.tail_cs = cs;
            continue;
         }

         slice_cmds++;
         if (reasons)
            reasons[reason_count++] = cs->end_reason | (cs->meta << 8);
         struct drm_asahi_cmd_header header =
            agx_cmd_header(cs->type == HK_CS_CDM,
                           hk_ioctl_barrier(wait_vdm, slice_vdm),
                           hk_ioctl_barrier(wait_cdm, slice_cdm));

         last_cmd_offset = payload.size;
         slice_waits_vdm |= header.vdm_barrier == 0;
         slice_waits_cdm |= header.cdm_barrier == 0;
          struct drm_asahi_cmd_header *hdr_slot =
             util_dynarray_grow(&payload, struct drm_asahi_cmd_header, 1);
          if (!hdr_slot) {
             build_result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
             goto fail_build;
          }
          *hdr_slot = header;

         if (cs->type == HK_CS_CDM) {
            perf_debug(
               cmdbuf,
               "%u: Submitting CDM with %u API calls, %u dispatches, %u flushes, %u merged",
               i, cs->stats.calls, cs->stats.cmds, cs->stats.flushes,
               cs->stats.merged);

            assert(cs->stats.cmds > 0 || cs->stats.flushes > 0 ||
                   cs->timestamp.end.handle);

            build_result = hk_flush_inter_merge_cdm(
               dev, queue, &payload, &cmerge, submit_timeline);
            if (build_result != VK_SUCCESS)
               goto fail_build;

            struct drm_asahi_cmd_compute cmd;
            asahi_fill_cdm_command(dev, cs, &cmd);
            hk_gpu_busy_set_pass(queue, cs->pass_code, cs->pass_grid,
                                 cs->pass_count,
                                 cs->meta | (cs->feedback_decompression << 1));
            hk_gpu_busy_compute(queue, &cmd);
            struct drm_asahi_cmd_compute *cmd_slot =
               util_dynarray_grow(&payload, struct drm_asahi_cmd_compute, 1);
            if (!cmd_slot) {
               build_result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail_build;
            }
            *cmd_slot = cmd;
            nr_cdm++;
            /* Keep an open VDM merge chain alive across an independent CDM
             * stream (e.g. vkCmdClearColorImage / async compute with no
             * dependency on the open render). If this CDM waits on the open
             * VDM (orig_wait_vdm >= nr_vdm), close the VDM chain. */
            if (injected_vdm_wait ||
                (orig_wait_vdm != HK_SYNC_NONE && orig_wait_vdm >= nr_vdm)) {
               build_result = hk_flush_inter_merge_vdm(
                  dev, queue, &payload, &vmerge, submit_timeline);
               if (build_result != VK_SUCCESS)
                  goto fail_build;
               hk_inter_vdm_merge_reset(&vmerge);
            }
            hk_inter_cdm_merge_reset(&cmerge);
            cmerge.head_cs = cmerge.tail_cs = cs;
            cmerge.cdm_off = (char *)cmd_slot - (char *)payload.data;
         } else {
            assert(cs->type == HK_CS_VDM);
            perf_debug(cmdbuf, "%u: Submitting VDM with %u API draws, %u draws",
                       i, cs->stats.calls, cs->stats.cmds);
            assert(cs->stats.cmds > 0 || cs->cr.process_empty_tiles ||
                   cs->timestamp.end.handle);

            build_result = hk_flush_inter_merge_vdm(
               dev, queue, &payload, &vmerge, submit_timeline);
            if (build_result != VK_SUCCESS)
               goto fail_build;

            struct drm_asahi_cmd_render cmd;
            hk_fill_vdm_command(dev, cs, &cmd);
            const bool deferred =
               hk_defer_render_wait(dev, &rw, cs, &streams[cs->sync_id],
                                    vdm_tiling_waited_vdm);
            if (deferred) {
               cmd.flags |= DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT;
            } else if (wait_vdm != HK_SYNC_NONE &&
                       (vdm_tiling_waited_vdm == HK_SYNC_NONE ||
                        vdm_tiling_waited_vdm < wait_vdm)) {
               vdm_tiling_waited_vdm = wait_vdm;
            }
            hk_track_render_writes(dev, queue, &rw, cs, &streams[cs->sync_id],
                                   deferred, submit_timeline);
            /* Render keys omit the per-frame draw count, which varies. */
            /* Diagnostic key: meta / decompression blit / feedback render. */
            unsigned pass_flags = cs->meta | (cs->feedback_decompression << 1) |
                                  (cs->feedback_color << 2);
            hk_gpu_busy_set_pass(queue, cs->pass_code, cs->pass_grid, 0, pass_flags);
            hk_gpu_busy_render(queue, &cmd);
            if (agx_timeline_enabled()) {
               /* flags: which earlier work this render waits for, overall
                * and from its tiling (pre-rasterization) stage. */
               const struct hk_sync_stream *ws = &streams[cs->sync_id];
               unsigned waits =
                  (ws->wait.engine[HK_SYNC_RENDER] != HK_SYNC_NONE) |
                  ((wait_cdm != HK_SYNC_NONE) << 1) |
                  ((!deferred && ws->wait_tiling.engine[HK_SYNC_RENDER] != HK_SYNC_NONE) << 2) |
                  ((wait_cdm != HK_SYNC_NONE &&
                    (injected_cdm_wait ||
                     ws->wait_tiling.engine[HK_SYNC_CDM] != HK_SYNC_NONE)) << 3);
               agx_timeline_emit(TL_RENDER_INFO, waits, tl_timestamp_key(cmd.ts_vtx.start),
                  cs->diag.color0, cs->diag.depth,
                  cs->diag.area | ((uint64_t)cs->diag.view << 32),
                  cs->diag.color_count | (cs->diag.samples << 8) |
                     (cs->diag.clears << 16),
                  cs->diag.color0_format | ((uint64_t)cs->diag.depth_format << 32),
                  cs->stats.cmds | ((uint64_t)cs->stats.calls << 32),
                  cs->pass_code);
            }
            struct drm_asahi_cmd_render *cmd_slot =
               util_dynarray_grow(&payload, struct drm_asahi_cmd_render, 1);
            if (!cmd_slot) {
               build_result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail_build;
            }
            *cmd_slot = cmd;
            nr_vdm++;
            hk_inter_vdm_merge_reset(&vmerge);
            vmerge.head_cs = cs;
            vmerge.tail_cs = cs;
            vmerge.scissor_cs = cs;
            vmerge.dbias_cs = cs;
            vmerge.hdr_off = last_cmd_offset;
            vmerge.render_off = (char *)cmd_slot - (char *)payload.data;
            vmerge.prims = cs->primitive_count;
            vmerge.waited_vdm = wait_vdm;
            vmerge.dbias_is_int = cs->cr.dbias_is_int;
            vmerge.att_may_sample = cs->inter_att_may_sample;
            vmerge.att_written = cs->inter_att_written;
            vmerge.att_sampleable_layout = cs->inter_att_sampleable_layout;
            vmerge.area_mixed = cs->inter_area_mixed;
            vmerge.linear_store = cs->linear_store;
            vmerge.att_aliased = cs->inter_att_aliased;
            /* Keep an open CDM merge chain alive across an independent VDM
             * stream that has no dependency on the open CDM. */
            if (injected_cdm_wait ||
                (orig_wait_cdm != HK_SYNC_NONE && orig_wait_cdm >= nr_cdm)) {
               build_result = hk_flush_inter_merge_cdm(
                  dev, queue, &payload, &cmerge, submit_timeline);
               if (build_result != VK_SUCCESS)
                  goto fail_build;
               hk_inter_cdm_merge_reset(&cmerge);
            }
         }
      }
      free(streams);
      streams = NULL;
   }

   build_result = hk_flush_inter_merge_vdm(dev, queue, &payload, &vmerge,
                                           submit_timeline);
   if (build_result != VK_SUCCESS)
      goto fail_build;
   build_result = hk_flush_inter_merge_cdm(dev, queue, &payload, &cmerge,
                                           submit_timeline);
   if (build_result != VK_SUCCESS)
      goto fail_build;
   hk_inter_vdm_merge_fini(&vmerge);
   hk_inter_cdm_merge_fini(&cmerge);

   /* Output semaphores and the queue timeline cover all preceding work. Each
    * engine present in the final ioctl covers its own older work by subqueue
    * order. If an engine is absent from the final ioctl and no command in the
    * final ioctl already waits on it, join it on the final command so earlier
    * commands in the slice are not stalled unnecessarily.
    *
    * When CDM is absent from the whole submission (slice_cdm == 0) and only
    * older submits have unwaited CDMs (with no unjoined CDM-only wait
    * semaphores), queue->drm.syncobj's timeline chain already covers them:
    * avoid stalling VDM tiling with join->cdm_barrier=0 and transfer the
    * timeline point to user out-syncs after submit instead (unless an
    * unsatisfied empty-submit wait is sitting on queue->drm.syncobj).
    */
   bool transfer_out_signals = false;
   struct drm_asahi_cmd_header *join = payload.data + last_cmd_offset;
   if (nr_vdm == slice_vdm && !slice_waits_vdm) {
      if (slice_vdm > 0) {
         if (cdm_waited_vdm == HK_SYNC_NONE || cdm_waited_vdm < slice_vdm) {
            assert(join->vdm_barrier == DRM_ASAHI_BARRIER_NONE);
            join->vdm_barrier = 0;
            cdm_waited_vdm = slice_vdm;
         }
      } else if (sync.vdm_unwaited && cdm_waited_vdm == HK_SYNC_NONE) {
         if (!queue->vdm_has_unjoined_wait &&
             (submit->signal_count == 0 ||
              (queue->empty_wait_timeline == 0 &&
               (dev->dev.ops.syncobj_transfer || dev->dev.fd >= 0)))) {
            transfer_out_signals |= submit->signal_count > 0;
         } else {
            assert(join->vdm_barrier == DRM_ASAHI_BARRIER_NONE);
            join->vdm_barrier = 0;
            cdm_waited_vdm = 0;
         }
      }
   }
   if (nr_cdm == slice_cdm && !slice_waits_cdm) {
      if (slice_cdm > 0) {
         if (vdm_waited_cdm == HK_SYNC_NONE || vdm_waited_cdm < slice_cdm) {
            assert(join->cdm_barrier == DRM_ASAHI_BARRIER_NONE);
            join->cdm_barrier = 0;
            vdm_waited_cdm = slice_cdm;
         }
      } else if (sync.cdm_unwaited && vdm_waited_cdm == HK_SYNC_NONE) {
         if ((dev->dev.params.features & DRM_ASAHI_FEATURE_FRAGMENT_BARRIER) &&
             !queue->cdm_has_unjoined_wait &&
             (submit->signal_count == 0 ||
              (queue->empty_wait_timeline == 0 &&
               (dev->dev.ops.syncobj_transfer || dev->dev.fd >= 0)))) {
            transfer_out_signals |= submit->signal_count > 0;
         } else {
            assert(join->cdm_barrier == DRM_ASAHI_BARRIER_NONE);
            join->cdm_barrier = 0;
            vdm_waited_cdm = 0;
         }
      }
   }

   /* Signal progress on the queue itself (and user out-syncs unless deferred
    * to post-submit drmSyncobjTransfer). */
   const struct drm_asahi_sync queue_signal = {
      .sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ,
      .handle = queue->drm.syncobj,
      .timeline_value = submit_timeline,
   };
   if (transfer_out_signals) {
      syncs[wait_count] = queue_signal;
   } else {
      for (unsigned i = 0; i < submit->signal_count; ++i) {
         asahi_fill_sync(&syncs[wait_count + i], submit->signals[i].sync,
                         submit->signals[i].signal_value);
      }
      syncs[wait_count + submit->signal_count] = queue_signal;
   }

   struct drm_asahi_submit submit_ioctl = {
      .flags = 0,
      .queue_id = queue->drm.id,
      .in_sync_count = wait_count,
      .out_sync_count = transfer_out_signals ? 1 : submit->signal_count + 1,
      .cmdbuf_size = payload.size,
      .syncs = (uint64_t)(uintptr_t)(syncs),
      .cmdbuf = (uint64_t)(uintptr_t)(payload.data),
   };

   command_count = nr_vdm + nr_cdm;

   VkResult result;
   if (command_count <= slice_limit) {
      result = queue_submit_single(dev, &submit_ioctl, queue, reasons);
   } else {
      result = queue_submit_looped(dev, &submit_ioctl, command_count,
                                   queue, reasons);
   }

   /* Only the last slice signals this point. Publish it before mirroring
    * the signal, since a failed transfer cannot undo a successful submit.
    */
   if (result == VK_SUCCESS)
      queue->drm.timeline_value = submit_timeline;

   if (result == VK_SUCCESS && transfer_out_signals) {
      for (unsigned i = 0; i < submit->signal_count; ++i) {
         const struct vk_sync_signal *signal = &submit->signals[i];
         assert(vk_sync_type_is_drm_syncobj(signal->sync->type));
         const struct vk_drm_syncobj *syncobj =
            vk_sync_as_drm_syncobj(signal->sync);
         int ret = hk_syncobj_transfer(dev, syncobj->syncobj,
                                       signal->signal_value,
                                       queue->drm.syncobj,
                                       queue->drm.timeline_value, 0);
         if (ret) {
            result = vk_device_set_lost(&dev->vk,
                                        "syncobj signal transfer failed: %s",
                                        strerror(errno));
            break;
         }
      }
   }

   if (result == VK_SUCCESS && hk_wsi_present_queue == queue &&
       queue->drm.present_syncobj != 0) {
      uint64_t next_present = queue->drm.present_timeline_value + 1;
      int ret = hk_syncobj_transfer(dev, queue->drm.present_syncobj,
                                    next_present,
                                    queue->drm.syncobj,
                                    queue->drm.timeline_value, 0);
      if (ret) {
         result = vk_device_set_lost(&dev->vk,
                                     "present syncobj mirror transfer failed: %s",
                                     strerror(errno));
      } else {
         queue->drm.present_timeline_value = next_present;
      }
   }

   free(reasons);
   util_dynarray_fini(&payload);
   STACK_ARRAY_FINISH(syncs);
   if (result == VK_SUCCESS) {
      if (join_present_for_threaded)
         queue->drm.present_joined_value = queue->drm.present_timeline_value;
      if (pending_empty_wait) {
         if (nr_vdm > 0 || vdm_waited_cdm != HK_SYNC_NONE)
            queue->empty_wait_engines &= ~BITFIELD_BIT(HK_SYNC_RENDER);
         if (nr_cdm > 0 || cdm_waited_vdm != HK_SYNC_NONE)
            queue->empty_wait_engines &= ~BITFIELD_BIT(HK_SYNC_CDM);
         if (queue->empty_wait_engines == 0)
            queue->empty_wait_timeline = 0;
      }
      if (vdm_waited_cdm != HK_SYNC_NONE) {
         queue->cdm_has_unjoined_wait = false;
      } else if (nr_cdm > 0 && nr_vdm == 0) {
         if (pending_empty_wait) {
            /* A pending empty-submit wait was imported onto this CDM-only
             * submit; keep the next VDM-only submit ordered after CDM so the
             * wait is not lost across separate compute and graphics submits. */
            queue->cdm_has_unjoined_wait = true;
         } else {
            for (unsigned w = 0; w < submit->wait_count; ++w) {
               unsigned dst_stages =
                  hk_sync_stage_mask(submit->waits[w].stage_mask, false);
               if (dst_stages & ~(HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT)) {
                  queue->cdm_has_unjoined_wait = true;
                  break;
               }
            }
         }
      }
      if (cdm_waited_vdm != HK_SYNC_NONE) {
         queue->vdm_has_unjoined_wait = false;
      } else if (nr_vdm > 0 && nr_cdm == 0 && wait_count > 0) {
         queue->vdm_has_unjoined_wait = true;
      }
      hk_sync_next_submit_waited2(&sync, vdm_waited_cdm, cdm_waited_vdm,
                                  nr_vdm, nr_cdm);
      queue->sync = sync;
      hk_queue_store_rw(queue, &rw);
      for (unsigned i = 0; i < submit->command_buffer_count; ++i)
         ((struct hk_cmd_buffer *)submit->command_buffers[i])->submit_count++;
   }
   return result;

fail_build:
   free(streams);
   free(reasons);
   hk_inter_vdm_merge_fini(&vmerge);
   hk_inter_cdm_merge_fini(&cmerge);
   util_dynarray_fini(&payload);
   STACK_ARRAY_FINISH(syncs);
   return build_result;
}

VkResult
hk_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct hk_queue *queue = container_of(vk_queue, struct hk_queue, vk);
   struct hk_device *dev = hk_queue_device(queue);

   if (vk_queue_is_lost(&queue->vk) || vk_device_is_lost_no_report(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   if (hk_cpu_level) {
      unsigned total = 0;
      for (unsigned i = 0; i < submit->command_buffer_count; ++i) {
         struct hk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
         hk_cpu_timing_note_heap(cmd->heap_renders, false);
         total += cmd->heap_renders;
      }
      hk_cpu_timing_note_heap(total, true);
   }

   /* Submissions using the geometry heap are serialized, so that one can
    * grow the heap while no other is in flight. */
   uint64_t heap_min_B = 0;
   bool uses_heap = false;
   for (unsigned i = 0; i < submit->command_buffer_count; ++i) {
      struct hk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
      uses_heap |= cmd->heap_renders != 0;
      heap_min_B = MAX2(heap_min_B, cmd->heap_min_B);
   }
   if (uses_heap) {
      simple_mtx_lock(&dev->heap_lock);
      VkResult heap_res = hk_heap_prepare_submit(dev, heap_min_B);
      if (heap_res != VK_SUCCESS) {
         simple_mtx_unlock(&dev->heap_lock);
         return vk_queue_set_lost(&queue->vk, "Geometry heap prepare failed");
      }
   }

   hk_gpu_busy_sample(queue);
   VkResult result = queue_submit(dev, queue, submit);
   if (uses_heap)
      simple_mtx_unlock(&dev->heap_lock);
   if (result != VK_SUCCESS)
      return vk_queue_set_lost(&queue->vk, "Submit failed");

   if (dev->dev.debug & AGX_DBG_SYNC) {
      /* Wait for completion */
      const bool wait_present =
         hk_wsi_present_queue == queue && queue->drm.present_syncobj != 0;
      uint32_t wait_syncobj =
         wait_present ? queue->drm.present_syncobj : queue->drm.syncobj;
      uint64_t wait_value =
         wait_present ? queue->drm.present_timeline_value
                      : queue->drm.timeline_value;
      U_WATCHDOG_SCOPE(wd, "HK debug queue wait", dev->dev.fd,
                       wait_syncobj, wait_value, 0,
                       UINT64_MAX, ((struct u_watchdog_objects){0}));
      int err = drmSyncobjTimelineWait(
         dev->dev.fd, &wait_syncobj, &wait_value, 1,
         INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT, NULL);
      u_watchdog_ioctl("drmSyncobjTimelineWait", dev->dev.fd, err, errno);
      if (!err)
         u_watchdog_complete(dev->dev.fd, wait_syncobj, wait_value);

      if (err) {
         result = vk_queue_set_lost(&queue->vk, "Wait failed");
      } else {
         VkResult res = dev->vk.check_status(&dev->vk);
         if (result == VK_SUCCESS)
            result = res;
      }
   }

   return result;
}

static enum drm_asahi_priority
translate_priority(VkQueueGlobalPriorityKHR prio)
{
   switch (prio) {
   case VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR:
      return DRM_ASAHI_PRIORITY_REALTIME;

   case VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR:
      return DRM_ASAHI_PRIORITY_HIGH;

   case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR:
      return DRM_ASAHI_PRIORITY_MEDIUM;

   case VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR:
      return DRM_ASAHI_PRIORITY_LOW;

   default:
      UNREACHABLE("Invalid VkQueueGlobalPriorityKHR");
   }
}

VkResult
hk_queue_init(struct hk_device *dev, const VkDeviceQueueCreateInfo *pCreateInfo,
              uint32_t index_in_family)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   VkResult result;

   assert(pCreateInfo->queueFamilyIndex < pdev->queue_family_count);

   const VkDeviceQueueGlobalPriorityCreateInfoKHR *priority_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR);
   const VkQueueGlobalPriorityKHR priority =
      priority_info ? priority_info->globalPriority
                    : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;

   /* TODO: Lift when kernel side is ready and we can handle failures in
    * create_command_queue.
    */
   enum drm_asahi_priority drm_priority = translate_priority(priority);
   if (drm_priority >= DRM_ASAHI_PRIORITY_HIGH)
      return VK_ERROR_NOT_PERMITTED_EXT;

   struct hk_queue *queue = vk_zalloc(&dev->vk.alloc, sizeof(struct hk_queue),
                                      8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!queue)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   result = vk_queue_init(&queue->vk, &dev->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS) {
      vk_free(&dev->vk.alloc, queue);
      return result;
   }

   queue->vk.driver_submit = hk_queue_submit;
   hk_sync_init(&queue->sync);
   for (unsigned p = 0; p < HK_QUEUE_SCRATCH_POOLS; ++p)
      list_inithead(&queue->scratch_bos[p]);

   queue->drm.priority = drm_priority;
   queue->drm.created = false;

   if (drmSyncobjCreate(dev->dev.fd, 0, &queue->drm.syncobj)) {
      mesa_loge("drmSyncobjCreate() failed %d\n", errno);
      vk_queue_finish(&queue->vk);
      vk_free(&dev->vk.alloc, queue);

      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "DRM_IOCTL_SYNCOBJ_CREATE failed: %m");
   }

   uint64_t initial_value = 1;
   if (drmSyncobjTimelineSignal(dev->dev.fd, &queue->drm.syncobj,
                                &initial_value, 1)) {
      hk_queue_finish(dev, queue);
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "DRM_IOCTL_TIMELINE_SYNCOBJ_SIGNAL failed: %m");
   }
   queue->drm.timeline_value = initial_value;

   if (drmSyncobjCreate(dev->dev.fd, 0, &queue->drm.present_syncobj)) {
      mesa_loge("drmSyncobjCreate(present) failed %d\n", errno);
      hk_queue_finish(dev, queue);
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "DRM_IOCTL_SYNCOBJ_CREATE failed: %m");
   }
   if (drmSyncobjTimelineSignal(dev->dev.fd, &queue->drm.present_syncobj,
                                &initial_value, 1)) {
      hk_queue_finish(dev, queue);
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "DRM_IOCTL_TIMELINE_SYNCOBJ_SIGNAL failed: %m");
   }
   queue->drm.present_timeline_value = initial_value;
   queue->drm.present_joined_value = initial_value;

   int status = hk_queue_completion_init(&queue->completion, dev->dev.fd);
   if (status < 0) {
      hk_queue_finish(dev, queue);
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "Queue completion initialization failed: %s",
                       strerror(-status));
   }
   queue->completion_initialized = true;

   hk_gpu_busy_init(queue);
   return VK_SUCCESS;
}

void
hk_queue_finish(struct hk_device *dev, struct hk_queue *queue)
{
   vk_queue_stop_submit_thread(&queue->vk);

   hk_gpu_busy_finish(queue);
   hk_queue_scratch_finish(dev, queue);
   if (queue->completion_initialized)
      hk_queue_completion_finish(&queue->completion);
   if (queue->drm.created)
      u_watchdog_forget_queue(dev->dev.fd, queue->drm.id);
   if (queue->drm.present_syncobj)
      drmSyncobjDestroy(dev->dev.fd, queue->drm.present_syncobj);
   drmSyncobjDestroy(dev->dev.fd, queue->drm.syncobj);
   if (queue->drm.created)
      agx_destroy_command_queue(&dev->dev, queue->drm.id);
   vk_queue_finish(&queue->vk);
   vk_free(&dev->vk.alloc, queue);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_QueueWaitIdle(VkQueue _queue)
{
   VK_FROM_HANDLE(hk_queue, queue, _queue);
   struct hk_device *dev = hk_queue_device(queue);

   VkResult result = vk_common_QueueWaitIdle(_queue);
   if (result != VK_SUCCESS)
      goto out;

   if (queue->drm.present_syncobj != 0 &&
       queue->drm.present_timeline_value > 1 &&
       dev->dev.fd >= 0) {
      uint64_t point = queue->drm.present_timeline_value;
      for (;;) {
         int64_t timeout_ns =
            (int64_t)os_time_get_absolute_timeout(100000000ULL);
         int ret = drmSyncobjTimelineWait(dev->dev.fd,
                                          &queue->drm.present_syncobj, &point,
                                          1, timeout_ns,
                                          DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
                                          NULL);
         if (ret == 0)
            break;
         if (errno == EINTR)
            continue;
         if (errno == ETIME) {
            VkResult status = vk_device_check_status(&dev->vk);
            if (status != VK_SUCCESS) {
               result = status;
               goto out;
            }
            continue;
         }
         result = vk_device_set_lost(&dev->vk,
                                     "DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT failed: %m");
         goto out;
      }

      VkResult status = vk_device_check_status(&dev->vk);
      if (status != VK_SUCCESS) {
         result = status;
         goto out;
      }
   }

out:
   if (result == VK_ERROR_DEVICE_LOST)
      vk_queue_stop_submit_thread(&queue->vk);
   return result;
}
