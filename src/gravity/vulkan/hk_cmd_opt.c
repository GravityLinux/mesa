/*
 * Copyright 2026 Gravity Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "hk_cmd_buffer.h"
#include "hk_buffer.h"
#include "hk_device.h"
#include "hk_feedback.h"
#include "hk_image.h"
#include "hk_image_hazard.h"
#include "hk_image_view.h"
#include "util/format/format_utils.h"
#include "vk_format.h"
#include "vk_synchronization.h"

#include <string.h>

static bool
hk_op_append(struct hk_cmd_buffer *cmd, const struct hk_cmd_op *op)
{
   struct hk_cmd_op *slot = util_dynarray_grow(&cmd->ops, struct hk_cmd_op, 1);
   if (!slot) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }
   *slot = *op;
   return true;
}

void
hk_cmd_free_ops(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *open_cdm = NULL;
   if (cmd->current_cdm_op_idx != UINT32_MAX &&
       cmd->current_cdm_op_idx <
          util_dynarray_num_elements(&cmd->ops, struct hk_cmd_op)) {
      struct hk_cmd_op *op = util_dynarray_element(
         &cmd->ops, struct hk_cmd_op, cmd->current_cdm_op_idx);
      if (op->type == HK_OP_CDM_STREAM)
         open_cdm = op->cdm.cs;
   }

   if (cmd->current_cs.gfx) {
      hk_cs_destroy(cmd->current_cs.gfx);
      cmd->current_cs.gfx = NULL;
   }
   if (cmd->current_cs.pre_gfx) {
      hk_cs_destroy(cmd->current_cs.pre_gfx);
      cmd->current_cs.pre_gfx = NULL;
   }
   if (cmd->current_cs.post_gfx) {
      hk_cs_destroy(cmd->current_cs.post_gfx);
      cmd->current_cs.post_gfx = NULL;
   }
   if (cmd->current_cs.cs && cmd->current_cs.cs != open_cdm) {
      hk_cs_destroy(cmd->current_cs.cs);
   }
   cmd->current_cs.cs = NULL;
   cmd->current_cdm_op_idx = UINT32_MAX;

   util_dynarray_foreach(&cmd->ops, struct hk_cmd_op, op) {
      if (op->type == HK_OP_CDM_STREAM && op->cdm.cs) {
         hk_cs_destroy(op->cdm.cs);
         op->cdm.cs = NULL;
      }
   }
   util_dynarray_foreach(&cmd->rp_ops, struct hk_render_pass_op, rp) {
      if (rp->cs) {
         hk_cs_destroy(rp->cs);
         rp->cs = NULL;
      }
      if (rp->pre_gfx) {
         hk_cs_destroy(rp->pre_gfx);
         rp->pre_gfx = NULL;
      }
      if (rp->post_gfx) {
         hk_cs_destroy(rp->post_gfx);
         rp->post_gfx = NULL;
      }
   }
   util_dynarray_fini(&cmd->ops);
   util_dynarray_fini(&cmd->rp_ops);
}

void
hk_cmd_note_use(struct hk_cmd_buffer *cmd, unsigned flags,
                const struct hk_image *img0, const struct hk_image *img1,
                const struct hk_buffer *buf0, const struct hk_buffer *buf1)
{
   if (cmd->emitting || cmd->in_meta)
      return;
   if (cmd->current_cs.cs) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_compute(cmd);
   }
   struct hk_cmd_op op = {
      .type = HK_OP_RESOURCE_USE,
      .use = {
         .flags = flags,
         .images = {img0, img1},
         .buffers = {buf0, buf1},
      },
   };
   (void)hk_op_append(cmd, &op);
}

void
hk_cmd_note_timestamp_use(struct hk_cmd_buffer *cmd, unsigned stages)
{
   if (cmd->emitting || cmd->rendering)
      return;
   if (cmd->current_cs.cs) {
      hk_cs_end_hint(cmd, HK_CS_END_QUERY);
      hk_cmd_buffer_end_compute(cmd);
   }
   struct hk_cmd_op op = {
      .type = HK_OP_RESOURCE_USE,
      .use = {
         .flags = HK_USE_TIMESTAMP | HK_USE_ALL,
         .ts_stages = stages,
      },
   };
   (void)hk_op_append(cmd, &op);
}

static bool
hk_clear_image_eligible_for_fold(const struct hk_image *image,
                                 VkImageAspectFlagBits aspect)
{
   if (!hk_image_is_non_aliasable_optimal(image) ||
       image->vk.image_type == VK_IMAGE_TYPE_3D)
      return false;
   if (aspect == VK_IMAGE_ASPECT_COLOR_BIT && image->plane_count > 1)
      return false;
   unsigned plane = hk_image_aspects_to_plane(image, aspect);
   if (plane >= image->plane_count)
      return false;
   const struct hk_image_plane *pl = &image->planes[plane];
   return pl->addr != 0 && pl->layout.tiling != AIL_TILING_LINEAR;
}

void
hk_cmd_record_clear_image(struct hk_cmd_buffer *cmd, struct hk_image *image,
                          VkImageLayout image_layout,
                          const VkClearValue *clear_value,
                          VkImageAspectFlags allowed_aspects,
                          uint32_t range_count,
                          const VkImageSubresourceRange *ranges)
{
   if (cmd->current_cs.cs) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_compute(cmd);
   }

   for (uint32_t r = 0; r < range_count; ++r) {
      const struct hk_subresource_range sr =
         hk_subresource_range_from_vk(image, &ranges[r]);
      hk_feedback_invalidate_range(cmd, image, sr.aspects, sr.base_level,
                                   sr.level_count, sr.base_layer,
                                   sr.layer_count);
   }

   if (cmd->emitting) {
      unsigned saved_scope = cmd->sync_scope;
      cmd->sync_scope = HK_SYNC_TRANSFER;
      for (uint32_t r = 0; r < range_count; ++r) {
         uint32_t col[4];
         if (allowed_aspects & VK_IMAGE_ASPECT_COLOR_BIT) {
            memcpy(col, clear_value->color.uint32, sizeof(col));
         } else {
            col[0] = fui(clear_value->depthStencil.depth);
            col[1] = clear_value->depthStencil.stencil;
            col[2] = col[3] = 0;
         }
         hk_clear_image(cmd, image, PIPE_FORMAT_NONE, col, &ranges[r], true);
      }
      cmd->sync_scope = saved_scope;
      return;
   }

   bool can_fold = cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
                   !cmd->in_meta && !cmd->sync_fallback && !cmd->rendering &&
                   range_count > 0;
   for (uint32_t r = 0; can_fold && r < range_count; ++r) {
      const VkImageSubresourceRange *rng = &ranges[r];
      const uint32_t lc = vk_image_subresource_level_count(&image->vk, rng);
      const uint32_t ac = vk_image_subresource_layer_count(&image->vk, rng);
      if (!rng->aspectMask || (rng->aspectMask & ~allowed_aspects) ||
          (rng->aspectMask & image->vk.aspects) != rng->aspectMask || lc != 1 ||
          ac == 0) {
         can_fold = false;
         break;
      }
      u_foreach_bit(bit, rng->aspectMask) {
         if (!hk_clear_image_eligible_for_fold(image, BITFIELD_BIT(bit))) {
            can_fold = false;
            break;
         }
      }
      for (uint32_t p = 0; can_fold && p < r; ++p) {
         const VkImageSubresourceRange *prev = &ranges[p];
         if ((prev->aspectMask & rng->aspectMask) &&
             prev->baseMipLevel == rng->baseMipLevel) {
            uint32_t prev_ac =
               vk_image_subresource_layer_count(&image->vk, prev);
            if (prev->baseArrayLayer < rng->baseArrayLayer + ac &&
                rng->baseArrayLayer < prev->baseArrayLayer + prev_ac)
               can_fold = false;
         }
      }
   }

   for (uint32_t r = 0; r < range_count; ++r) {
      const VkImageSubresourceRange *rng = &ranges[r];
      const struct hk_subresource_range sr =
         hk_subresource_range_from_vk(image, rng);
      if (can_fold) {
         u_foreach_bit(bit, rng->aspectMask) {
            struct hk_cmd_op op = {
               .type = HK_OP_CLEAR_IMAGE,
               .clear = {
                  .image = image,
                  .aspects = BITFIELD_BIT(bit),
                  .format = image->vk.format,
                  .base_level = sr.base_level,
                  .level_count = 1,
                  .base_layer = sr.base_layer,
                  .layer_count = sr.layer_count,
                  .clear_value = *clear_value,
                  .image_layout = image_layout,
                  .whole_3d = false,
                  .foldable = true,
               },
            };
            (void)hk_op_append(cmd, &op);
         }
      } else {
         struct hk_cmd_op op = {
            .type = HK_OP_CLEAR_IMAGE,
            .clear = {
               .image = image,
               .aspects = rng->aspectMask,
               .format = image->vk.format,
               .base_level = sr.base_level,
               .level_count = sr.level_count,
               .base_layer = rng->baseArrayLayer,
               .layer_count = vk_image_subresource_layer_count(&image->vk, rng),
               .clear_value = *clear_value,
               .image_layout = image_layout,
               .whole_3d = true,
               .foldable = false,
            },
         };
         (void)hk_op_append(cmd, &op);
      }
   }
}

static bool
hk_barrier_needs_host_flush(VkPipelineStageFlags2 src,
                            VkPipelineStageFlags2 dst,
                            VkAccessFlags2 src_access,
                            VkAccessFlags2 dst_access)
{
   return (dst & VK_PIPELINE_STAGE_2_HOST_BIT) &&
          (vk_filter_dst_access_flags2(dst, dst_access) &
           VK_ACCESS_2_HOST_READ_BIT) &&
          (hk_sync_stage_mask(src, true) &
           (HK_SYNC_GRAPHICS | HK_SYNC_TRANSFER)) &&
          (vk_filter_src_access_flags2(src, src_access) &
           ~VK_ACCESS_2_HOST_WRITE_BIT);
}

static bool
hk_in_pass_barrier_keeps_gfx(const struct hk_cmd_buffer *cmd,
                             VkPipelineStageFlags2 src,
                             VkPipelineStageFlags2 dst,
                             VkAccessFlags2 src_access,
                             VkAccessFlags2 dst_access)
{
   if (cmd->sync_fallback || cmd->in_meta || !cmd->current_cs.gfx)
      return false;
   const unsigned src_stages = hk_sync_stage_mask(src, true);
   const unsigned dst_stages = hk_sync_stage_mask(dst, false);
   const VkAccessFlags2 filt_src = vk_filter_src_access_flags2(src, src_access);
   const VkAccessFlags2 filt_dst = vk_filter_dst_access_flags2(dst, dst_access);
   const unsigned ordered =
      hk_sync_ordered_stages(src_stages, dst_stages, filt_src, filt_dst);
   if (!(cmd->current_cs.gfx->sync_stages & ordered))
      return true;
   const bool in_pass_attachment =
      !hk_reads_input_attachments(dst, dst_access) &&
      hk_barrier_is_attachment_only(src, dst, src_access, dst_access) &&
      (!(dst & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) ||
       (!cmd->state.gfx.render.feedback && dst_access != 0));
   const bool in_pass_prerast_to_frag =
      filt_src == 0 && src_stages != 0 && !(src_stages & ~HK_SYNC_TILING) &&
      dst_stages == HK_SYNC_FRAGMENT;
   return in_pass_attachment || in_pass_prerast_to_frag;
}

static bool
hk_barrier_can_use_in_stream_cdm(struct hk_cmd_buffer *cmd,
                                 VkPipelineStageFlags2 src,
                                 VkPipelineStageFlags2 dst,
                                 VkAccessFlags2 src_access,
                                 VkAccessFlags2 dst_access)
{
   struct hk_cs *cs = cmd->current_cs.cs;
   if (cmd->sync_fallback || cmd->in_meta || !cs ||
       cmd->current_cdm_op_idx == UINT32_MAX ||
       cmd->current_cdm_op_idx + 1 !=
          util_dynarray_num_elements(&cmd->ops, struct hk_cmd_op))
      return false;
   const unsigned src_stages = hk_sync_stage_mask(src, true);
   const unsigned dst_stages = hk_sync_stage_mask(dst, false);
   const unsigned ordered = hk_sync_ordered_stages(
      src_stages, dst_stages, vk_filter_src_access_flags2(src, src_access),
      vk_filter_dst_access_flags2(dst, dst_access));
   const unsigned compute = HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT;
   return ordered && !(ordered & ~compute) && !(cs->sync_stages & ~compute);
}

static void
hk_record_undefined_meta_init_op(struct hk_cmd_buffer *cmd,
                                 const VkImageMemoryBarrier2 *b)
{
   if (cmd->rendering || cmd->in_meta ||
       b->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED ||
       b->newLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
       b->newLayout == VK_IMAGE_LAYOUT_PREINITIALIZED ||
       hk_layout_is_read_only(b->newLayout))
      return;

   VK_FROM_HANDLE(hk_image, image, b->image);
   const struct hk_subresource_range sr =
      hk_barrier_subresource_range_from_vk(image, &b->subresourceRange);
   if (!sr.level_count || !sr.layer_count ||
       !hk_image_range_has_compressed_level(image, sr.aspects, sr.base_level,
                                            sr.level_count))
      return;

   const unsigned src_stages = hk_sync_stage_mask(b->srcStageMask, true);
   const unsigned dst_stages =
      hk_sync_stage_mask(b->dstStageMask, false) ?: HK_SYNC_ALL;
   const bool allow_read =
      !hk_layout_is_write_only(b->newLayout) ||
      (hk_image_is_aliasable(image) &&
       (b->dstAccessMask & (VK_ACCESS_2_SHADER_WRITE_BIT |
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                            VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0);

   struct hk_cmd_op op = {
      .type = HK_OP_META_INIT,
      .meta_init = {
         .image = image,
         .range = sr,
         .src_stages = src_stages,
         .dst_stages = dst_stages,
         .allow_read = allow_read,
      },
   };
   (void)hk_op_append(cmd, &op);
}

void
hk_cmd_record_dependency(struct hk_cmd_buffer *cmd,
                         const VkDependencyInfo *info)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   for (unsigned i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      if (hk_barrier_needs_host_flush(b->srcStageMask, b->dstStageMask,
                                      b->srcAccessMask, b->dstAccessMask))
         cmd->render_host_flush_required = true;
   }
   for (unsigned i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (hk_barrier_needs_host_flush(b->srcStageMask, b->dstStageMask,
                                      b->srcAccessMask, b->dstAccessMask))
         cmd->render_host_flush_required = true;
   }
   for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (hk_barrier_needs_host_flush(b->srcStageMask, b->dstStageMask,
                                      b->srcAccessMask, b->dstAccessMask))
         cmd->render_host_flush_required = true;
      if (b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
         VK_FROM_HANDLE(hk_image, image, b->image);
         const struct hk_subresource_range sr =
            hk_barrier_subresource_range_from_vk(image, &b->subresourceRange);
         hk_feedback_invalidate_range(cmd, image, sr.aspects, sr.base_level,
                                      sr.level_count, sr.base_layer,
                                      sr.layer_count);
      }
   }

   if (HK_PERF(dev, NOBARRIER))
      return;

   const unsigned total = info->memoryBarrierCount +
                          info->bufferMemoryBarrierCount +
                          info->imageMemoryBarrierCount;
   if (!total)
      return;

   uint32_t group = ++cmd->sync_next_group;
   assert(group != 0);

   if (cmd->rendering) {
      struct hk_rendering_state *render = &cmd->state.gfx.render;
      bool keep_all =
         cmd->current_cs.gfx != NULL &&
         (render->in_pass_barrier_count + total <=
          ARRAY_SIZE(render->in_pass_barriers));
      for (unsigned i = 0; keep_all && i < info->memoryBarrierCount; ++i) {
         const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
         keep_all &= hk_in_pass_barrier_keeps_gfx(
            cmd, b->srcStageMask, b->dstStageMask, b->srcAccessMask,
            b->dstAccessMask);
      }
      for (unsigned i = 0; keep_all && i < info->bufferMemoryBarrierCount; ++i) {
         const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
         keep_all &= hk_in_pass_barrier_keeps_gfx(
            cmd, b->srcStageMask, b->dstStageMask, b->srcAccessMask,
            b->dstAccessMask);
      }
      for (unsigned i = 0; keep_all && i < info->imageMemoryBarrierCount; ++i) {
         const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
         keep_all &= hk_in_pass_barrier_keeps_gfx(
            cmd, b->srcStageMask, b->dstStageMask, b->srcAccessMask,
            b->dstAccessMask);
      }
      if (keep_all) {
#define KEEP_IN_PASS(b)                                                        \
         do {                                                                  \
            unsigned s = hk_sync_stage_mask((b).srcStageMask, true);           \
            unsigned d = hk_sync_stage_mask((b).dstStageMask, false);          \
            render->in_pass_barriers[render->in_pass_barrier_count++] =        \
               (struct hk_sync_event){                                         \
                  .stream = HK_SYNC_NONE,                                      \
                  .src = s,                                                    \
                  .dst = d,                                                    \
                  .barrier_group = group,                                      \
                  .att_only = !cmd->in_meta &&                                 \
                              !hk_reads_input_attachments((b).dstStageMask,    \
                                                          (b).dstAccessMask) &&\
                              hk_barrier_is_attachment_only(                   \
                                 (b).srcStageMask, (b).dstStageMask,           \
                                 (b).srcAccessMask, (b).dstAccessMask) &&      \
                              !((b).dstStageMask &                             \
                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT),      \
               };                                                              \
         } while (0)
         for (unsigned i = 0; i < info->memoryBarrierCount; ++i)
            KEEP_IN_PASS(info->pMemoryBarriers[i]);
         for (unsigned i = 0; i < info->bufferMemoryBarrierCount; ++i)
            KEEP_IN_PASS(info->pBufferMemoryBarriers[i]);
         for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i)
            KEEP_IN_PASS(info->pImageMemoryBarriers[i]);
#undef KEEP_IN_PASS
         return;
      }

      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_finish_render_chunk(cmd, false);
   }

   /* Fast path: single compute-only barrier directly inside an open CDM stream
    * avoids splitting the stream into a new 4 KiB chunk. */
   bool in_stream_cdm = false;
   if (total == 1 && cmd->current_cs.cs) {
      VkPipelineStageFlags2 src = 0, dst = 0;
      VkAccessFlags2 sa = 0, da = 0;
      bool has_undef = false;
      if (info->memoryBarrierCount == 1) {
         src = info->pMemoryBarriers[0].srcStageMask;
         dst = info->pMemoryBarriers[0].dstStageMask;
         sa = info->pMemoryBarriers[0].srcAccessMask;
         da = info->pMemoryBarriers[0].dstAccessMask;
      } else if (info->bufferMemoryBarrierCount == 1) {
         src = info->pBufferMemoryBarriers[0].srcStageMask;
         dst = info->pBufferMemoryBarriers[0].dstStageMask;
         sa = info->pBufferMemoryBarriers[0].srcAccessMask;
         da = info->pBufferMemoryBarriers[0].dstAccessMask;
      } else if (info->imageMemoryBarrierCount == 1) {
         src = info->pImageMemoryBarriers[0].srcStageMask;
         dst = info->pImageMemoryBarriers[0].dstStageMask;
         sa = info->pImageMemoryBarriers[0].srcAccessMask;
         da = info->pImageMemoryBarriers[0].dstAccessMask;
         has_undef = info->pImageMemoryBarriers[0].oldLayout ==
                     VK_IMAGE_LAYOUT_UNDEFINED;
      }
      if (!has_undef && hk_barrier_can_use_in_stream_cdm(cmd, src, dst, sa, da)) {
         struct hk_cs *cs = cmd->current_cs.cs;
         if (hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH)) {
            unsigned dst_stages = hk_sync_stage_mask(dst, false);
            if (!cmd->in_meta &&
                !(dst_stages & HK_SYNC_DISPATCH_INDIRECT) &&
                !(dst & VK_PIPELINE_STAGE_2_HOST_BIT))
               hk_cdm_compute_barrier(dev, cs);
            else
               hk_cdm_cache_flush(dev, cs);
            in_stream_cdm = true;
         }
      }
   }

   if (!in_stream_cdm && cmd->current_cs.cs) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_compute(cmd);
   }

   for (unsigned i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      struct hk_cmd_op op = {
         .type = HK_OP_BARRIER,
         .barrier = {
            .kind = HK_BARRIER_MEMORY,
            .src = b->srcStageMask,
            .dst = b->dstStageMask,
            .src_access = b->srcAccessMask,
            .dst_access = b->dstAccessMask,
            .group = group,
            .dep_flags = info->dependencyFlags,
            .in_meta = cmd->in_meta,
            .in_stream_cdm = in_stream_cdm,
         },
      };
      (void)hk_op_append(cmd, &op);
   }
   for (unsigned i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      struct hk_cmd_op op = {
         .type = HK_OP_BARRIER,
         .barrier = {
            .kind = HK_BARRIER_BUFFER,
            .src = b->srcStageMask,
            .dst = b->dstStageMask,
            .src_access = b->srcAccessMask,
            .dst_access = b->dstAccessMask,
            .group = group,
            .dep_flags = info->dependencyFlags,
            .in_meta = cmd->in_meta,
            .qfot = b->srcQueueFamilyIndex != b->dstQueueFamilyIndex,
            .in_stream_cdm = in_stream_cdm,
            .buffer = hk_buffer_from_handle(b->buffer),
         },
      };
      (void)hk_op_append(cmd, &op);
   }
   for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(hk_image, image, b->image);
      const bool qfot = b->srcQueueFamilyIndex != b->dstQueueFamilyIndex;
      struct hk_cmd_op op = {
         .type = HK_OP_BARRIER,
         .barrier = {
            .kind = HK_BARRIER_IMAGE,
            .img_class = hk_classify_image_barrier(
               b->oldLayout, b->newLayout, b->subresourceRange.aspectMask,
               b->srcStageMask, b->dstStageMask, b->srcAccessMask,
               b->dstAccessMask, hk_merge_graphics_stages(), qfot),
            .src = b->srcStageMask,
            .dst = b->dstStageMask,
            .src_access = b->srcAccessMask,
            .dst_access = b->dstAccessMask,
            .group = group,
            .dep_flags = info->dependencyFlags,
            .in_meta = cmd->in_meta,
            .qfot = qfot,
            .in_stream_cdm = in_stream_cdm,
            .image = image,
            .range =
               hk_barrier_subresource_range_from_vk(image, &b->subresourceRange),
            .old_layout = b->oldLayout,
            .new_layout = b->newLayout,
         },
      };
      (void)hk_op_append(cmd, &op);
   }

   for (unsigned i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED)
         hk_record_undefined_meta_init_op(cmd, b);
   }
}

static bool
hk_empty_att_defer_eligible(const struct hk_rendering_state *render,
                            const struct hk_attachment *att,
                            VkImageAspectFlagBits aspect)
{
   if (att->resolve_mode != VK_RESOLVE_MODE_NONE)
      return false;
   if (!att->clear)
      return true;
   if (!att->iview || !(att->iview->vk.aspects & aspect))
      return false;
   if (att->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE)
      return true;
   if (att->store_op != VK_ATTACHMENT_STORE_OP_STORE)
      return false;

   const struct hk_image *image =
      container_of(att->iview->vk.image, struct hk_image, vk);
   if (!hk_clear_image_eligible_for_fold(image, aspect) ||
       render->layer_count == 0)
      return false;

   const uint32_t level = att->iview->vk.base_mip_level;
   const VkExtent3D ext = vk_image_mip_level_extent(&image->vk, level);
   return render->area.offset.x == 0 && render->area.offset.y == 0 &&
          render->area.extent.width >= ext.width &&
          render->area.extent.height >= ext.height;
}

static uint16_t
hk_render_stored_clear_mask(const struct hk_rendering_state *render)
{
   uint16_t mask = 0;
   for (unsigned i = 0; i < MIN2(render->color_att_count, HK_MAX_RTS); ++i) {
      if (render->color_att[i].clear &&
          render->color_att[i].store_op == VK_ATTACHMENT_STORE_OP_STORE &&
          render->color_att[i].iview)
         mask |= BITFIELD_BIT(i);
   }
   if (render->depth_att.clear &&
       render->depth_att.store_op == VK_ATTACHMENT_STORE_OP_STORE &&
       render->depth_att.iview)
      mask |= BITFIELD_BIT(HK_MAX_RTS);
   if (render->stencil_att.clear &&
       render->stencil_att.store_op == VK_ATTACHMENT_STORE_OP_STORE &&
       render->stencil_att.iview)
      mask |= BITFIELD_BIT(HK_MAX_RTS + 1);
   return mask;
}

void
hk_cmd_finish_render_chunk(struct hk_cmd_buffer *cmd, bool end_pass)
{
   struct hk_cs *cs = cmd->current_cs.gfx;
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   hk_tess_batch_flush(cmd);
   struct hk_cs *pre_gfx = cmd->current_cs.pre_gfx;
   struct hk_cs *post_gfx = cmd->current_cs.post_gfx;
   if (pre_gfx)
      hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.pre_gfx);
   if (post_gfx)
      hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
   cmd->current_cs.gfx = NULL;

   if (cmd->current_cs.cs) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_compute(cmd);
   }

   if (!cs) {
      if (pre_gfx) {
         struct hk_cmd_op op = {
            .type = HK_OP_CDM_STREAM,
            .cdm = {
               .cs = pre_gfx,
               .stages = pre_gfx->sync_stages ?: HK_SYNC_ALL,
               .in_meta = cmd->in_meta,
            },
         };
         if (!hk_op_append(cmd, &op))
            hk_cs_destroy(pre_gfx);
      }
      /* Unpaired post_gfx was already appended as an HK_OP_CDM_STREAM in
       * hk_cmd_buffer_get_cs_general() when !cmd->current_cs.gfx. */
      cmd->end_hint = HK_CS_END_UNKNOWN;
      cmd->uses_heap = false;
      cmd->uses_mesh_heap = false;
      return;
   }

   if (!cs->end_reason)
      cs->end_reason = end_pass ? HK_CS_END_RENDER_PASS : cmd->end_hint;

   const bool mid_pass_split = !end_pass && cmd->rendering;
   const bool empty_stream = cs->stats.cmds == 0;

   if (mid_pass_split &&
       (empty_stream ? hk_render_has_raw_clear(render)
                     : hk_render_has_clear(render)))
      cs->cr.process_empty_tiles = true;

   const bool keep_vdm_clear =
      cs->cr.process_empty_tiles &&
      (render->raw_color_mask || render->raw_ds_mask ||
       render->hw_resolve_mask);

   uint32_t rp_idx =
      util_dynarray_num_elements(&cmd->rp_ops, struct hk_render_pass_op);
   struct hk_render_pass_op *rp =
      util_dynarray_grow(&cmd->rp_ops, struct hk_render_pass_op, 1);
   if (!rp) {
      hk_cs_destroy(cs);
      if (pre_gfx)
         hk_cs_destroy(pre_gfx);
      if (post_gfx)
         hk_cs_destroy(post_gfx);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   memset(rp, 0, sizeof(*rp));
   rp->cs = cs;
   rp->pre_gfx = pre_gfx;
   rp->post_gfx = post_gfx;
   rp->render = *render;
   rp->eot_render = *render;
   rp->sync_scope = cs->render_sync_scope;
   rp->sync_stages = cs->sync_stages | render->ts_scope;
   rp->post_gfx_stages = post_gfx ? (post_gfx->sync_stages ?: HK_SYNC_ALL) : 0;
   rp->ts_stages = render->ts_stages;
   rp->split_in = render->split_in;
   rp->split_out = mid_pass_split;
   rp->sync_continuation = cmd->sync_render_continuation;
   rp->sync_continuation_stages = cmd->sync_render_stages;
   rp->has_draws = !empty_stream;
   rp->keep_vdm_clear = keep_vdm_clear;
   rp->has_occlusion = cmd->state.gfx.occlusion.active_count != 0;
   rp->cond_render_active = hk_cond_render_applies(cmd);
   rp->in_meta = cmd->in_meta;
   rp->in_pass_barrier_count = render->in_pass_barrier_count;
   if (render->in_pass_barrier_count) {
      memcpy(rp->in_pass_barriers, render->in_pass_barriers,
             render->in_pass_barrier_count * sizeof(struct hk_sync_event));
   }

   /* Compute empty-clear foldability for drawless passes. */
   if (end_pass && empty_stream && !keep_vdm_clear && !render->split_in &&
       cs->is_first_cs && !cs->timestamp.end.handle &&
       cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && !cmd->in_meta &&
       !cmd->sync_fallback && !pre_gfx && !post_gfx && !rp->has_occlusion &&
       !render->feedback && !render->hw_resolve_mask &&
       !render->raw_color_mask && !render->raw_ds_mask && !render->view_mask &&
       !(render->flags &
         (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) &&
       render->color_att_count <= HK_MAX_RTS && hk_render_has_clear(render)) {
      bool ok = true;
      for (unsigned i = 0; ok && i < render->color_att_count; ++i)
         ok &= hk_empty_att_defer_eligible(render, &render->color_att[i],
                                           VK_IMAGE_ASPECT_COLOR_BIT);
      ok &= hk_empty_att_defer_eligible(render, &render->depth_att,
                                        VK_IMAGE_ASPECT_DEPTH_BIT);
      ok &= hk_empty_att_defer_eligible(render, &render->stencil_att,
                                        VK_IMAGE_ASPECT_STENCIL_BIT);
      rp->can_defer_empty = ok;
   }
   if (empty_stream && !keep_vdm_clear)
      rp->empty_clear_mask = hk_render_stored_clear_mask(render);

   /* Compute render-pass merge eligibility at pass end. */
   if (end_pass && !render->split_in && !cmd->in_meta && !cmd->sync_fallback &&
       cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && !pre_gfx &&
       !post_gfx && !cs->timestamp.end.handle && !render->feedback &&
       !render->hw_resolve_mask && !rp->has_occlusion) {
      if (render->flags & VK_RENDERING_SUSPENDING_BIT) {
         rp->suspend_open = true;
      } else {
         bool has_resolve =
            render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE ||
            render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE;
         struct hk_image_view *views[HK_MAX_RTS] = {NULL};
         for (unsigned i = 0; i < MIN2(render->color_att_count, HK_MAX_RTS);
              ++i) {
            if (render->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE)
               has_resolve = true;
            views[i] = render->color_att[i].iview;
         }
         if (!has_resolve &&
             hk_render_merge_key_init(
                &rp->merge_key,
                render->flags & ~(render->resumed ? VK_RENDERING_RESUMING_BIT : 0),
                render->layer_count, render->view_mask, render->color_att_count,
                views, render->depth_att.iview, render->stencil_att.iview,
                render->ds_read_only, render->area)) {
            rp->can_merge_end = true;
         }
      }
   }

   struct hk_cmd_op op = {
      .type = HK_OP_RENDER_PASS,
      .rp = {.idx = rp_idx},
   };
   if (!hk_op_append(cmd, &op)) {
      /* On OOM, destroy the unreferenced streams in rp. */
      hk_cs_destroy(rp->cs);
      rp->cs = NULL;
      if (rp->pre_gfx) {
         hk_cs_destroy(rp->pre_gfx);
         rp->pre_gfx = NULL;
      }
      if (rp->post_gfx) {
         hk_cs_destroy(rp->post_gfx);
         rp->post_gfx = NULL;
      }
   }

   /* Update live cmd state for either mid-pass continuation or next pass. */
   cmd->sync_render_stages = cs->sync_stages;
   cmd->sync_render_continuation = mid_pass_split;
   if (mid_pass_split) {
      for (unsigned i = 0; i < render->color_att_count; ++i)
         render->color_att[i].clear = false;
      render->depth_att.clear = false;
      render->stencil_att.clear = false;
      render->split_in = true;
      render->ts_stages = 0;
      render->ts_scope = 0;
      render->in_pass_barrier_count = 0;
   }
   cmd->end_hint = HK_CS_END_UNKNOWN;
   cmd->uses_heap = false;
   cmd->uses_mesh_heap = false;
}

/* =========================================================================
 * Phase 1: Clear folding & dead-clear elimination
 * ========================================================================= */

static bool
hk_rp_is_full_screen_foldable(const struct hk_render_pass_op *rp)
{
   const struct hk_rendering_state *r = &rp->render;
   return !rp->in_meta && !rp->split_in && !r->incomplete_render_area &&
          !r->view_mask &&
          !(r->flags &
            (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) &&
          r->color_att_count <= HK_MAX_RTS;
}

static bool
hk_att_allows_clear_fold(const struct hk_render_pass_op *rp,
                         const struct hk_attachment *att,
                         const struct hk_image *image,
                         VkImageAspectFlagBits aspect)
{
   if (att->load_op != VK_ATTACHMENT_LOAD_OP_LOAD)
      return false;
   if (att->store_op != VK_ATTACHMENT_STORE_OP_STORE &&
       att->store_op != VK_ATTACHMENT_STORE_OP_DONT_CARE)
      return false;
   if (att->feedback_loop_enable ||
       att->image_layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT ||
       (att->image_layout == VK_IMAGE_LAYOUT_GENERAL &&
        att->load_op == VK_ATTACHMENT_LOAD_OP_NONE) ||
       rp->render.feedback)
      return false;
   if (hk_layout_is_strict_attachment(att->image_layout, aspect))
      return true;
   return att->image_layout == VK_IMAGE_LAYOUT_GENERAL &&
          !(vk_image_usage(&image->vk, aspect) &
            (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
             VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT));
}

static bool
hk_rp_touches_image_aspect(const struct hk_rendering_state *r,
                           const struct hk_image *image,
                           VkImageAspectFlags aspects)
{
   const uint8_t target_planes = hk_image_aspect_plane_mask(image, aspects);
   for (unsigned i = 0; i < MIN2(r->color_att_count, HK_MAX_RTS); ++i) {
      const struct hk_attachment *att = &r->color_att[i];
      if (att->iview) {
         const struct hk_image *img =
            container_of(att->iview->vk.image, struct hk_image, vk);
         if (hk_feedback_images_alias(img, image) ||
             (img == image &&
              (hk_image_aspect_plane_mask(img, VK_IMAGE_ASPECT_COLOR_BIT) &
               target_planes)))
            return true;
      }
      if (att->resolve_mode != VK_RESOLVE_MODE_NONE && att->resolve_iview) {
         const struct hk_image *rimg =
            container_of(att->resolve_iview->vk.image, struct hk_image, vk);
         if (hk_feedback_images_alias(rimg, image) ||
             (rimg == image &&
              (hk_image_aspect_plane_mask(rimg, VK_IMAGE_ASPECT_COLOR_BIT) &
               target_planes)))
            return true;
      }
   }
   const struct hk_attachment *ds[2] = {&r->depth_att, &r->stencil_att};
   const VkImageAspectFlagBits ds_asp[2] = {VK_IMAGE_ASPECT_DEPTH_BIT,
                                            VK_IMAGE_ASPECT_STENCIL_BIT};
   for (unsigned i = 0; i < 2; ++i) {
      if (ds[i]->iview) {
         const struct hk_image *img =
            container_of(ds[i]->iview->vk.image, struct hk_image, vk);
         if (hk_feedback_images_alias(img, image) ||
             (img == image &&
              (hk_image_aspect_plane_mask(img, ds_asp[i]) & target_planes)))
            return true;
      }
      if (ds[i]->resolve_mode != VK_RESOLVE_MODE_NONE && ds[i]->resolve_iview) {
         const struct hk_image *rimg =
            container_of(ds[i]->resolve_iview->vk.image, struct hk_image, vk);
         if (hk_feedback_images_alias(rimg, image) ||
             (rimg == image &&
              (hk_image_aspect_plane_mask(rimg, ds_asp[i]) & target_planes)))
            return true;
      }
   }
   return false;
}

/* Try to fold or cancel a single clear (from HK_OP_CLEAR_IMAGE or a drawless
 * HK_OP_RENDER_PASS) starting at ops[start_idx]. Returns true if folded or
 * cancelled (dead), false if it must remain live at start_idx.
 */
static bool
hk_opt_resolve_clear(struct hk_cmd_buffer *cmd, struct hk_cmd_op *ops,
                     unsigned n_ops, unsigned start_idx,
                     const struct hk_image *image, VkImageAspectFlagBits aspect,
                     VkFormat format, uint32_t level, uint32_t base_layer,
                     uint32_t layer_count, const VkClearValue *clear_value,
                     VkImageLayout init_layout, unsigned clear_scope)
{
   const struct hk_subresource_range cr = {
      .aspects = aspect,
      .base_level = level,
      .level_count = 1,
      .base_layer = base_layer,
      .layer_count = layer_count,
   };
   bool allow_read =
      !hk_layout_is_strict_attachment_or_transfer_dst(init_layout, aspect);
   unsigned dep_stages = clear_scope;
   bool made_available = false;

   const VkAccessFlags2 non_att_writes =
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT |
      VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
      VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
   const VkPipelineStageFlags2 att_only_dst =
      HK_ATT_BARRIER_STAGES | VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;

   for (unsigned j = start_idx + 1; j < n_ops; ++j) {
      struct hk_cmd_op *op = &ops[j];
      if (op->dead)
         continue;

      switch (op->type) {
      case HK_OP_BARRIER: {
         if (op->barrier.in_meta || op->barrier.kind == HK_BARRIER_INTERNAL)
            return false;
         if ((op->barrier.dst & VK_PIPELINE_STAGE_2_HOST_BIT) ||
             hk_reads_input_attachments(op->barrier.dst,
                                        op->barrier.dst_access) ||
             op->barrier.qfot)
            return false;

         const unsigned b_src = hk_sync_stage_mask(op->barrier.src, true);
         const unsigned b_dst = hk_sync_stage_mask(op->barrier.dst, false);

         if (op->barrier.kind == HK_BARRIER_MEMORY) {
            const bool non_att_dst = (op->barrier.dst & ~att_only_dst) != 0;
            if ((dep_stages & b_src) &&
                ((op->barrier.dst_access & non_att_writes) ||
                 (op->barrier.src_access != 0 && non_att_dst) ||
                 (made_available && non_att_dst)))
               return false;
            if (op->barrier.src_access != 0 && (dep_stages & b_src))
               made_available = true;
         } else if (op->barrier.kind == HK_BARRIER_BUFFER) {
            if (hk_image_overlaps_buffer(image, op->barrier.buffer))
               return false;
         } else if (op->barrier.kind == HK_BARRIER_IMAGE) {
            if (op->barrier.old_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
               if (op->barrier.image == image &&
                   hk_subresource_range_covers(&op->barrier.range, &cr))
                  return true; /* Discarded by UNDEFINED transition */
               if (hk_feedback_images_alias(op->barrier.image, image) ||
                   (op->barrier.image == image &&
                    hk_subresource_ranges_overlap(&op->barrier.range, &cr)))
                  return false;
            } else {
               if (hk_feedback_images_alias(op->barrier.image, image))
                  return false;
               if (op->barrier.image == image &&
                   hk_subresource_ranges_overlap(&op->barrier.range, &cr)) {
                  if (!hk_layout_is_strict_attachment_or_transfer_dst(
                         op->barrier.new_layout, aspect))
                     return false;
                  if (allow_read &&
                      hk_subresource_range_covers(&op->barrier.range, &cr))
                     allow_read = false;
                  if (op->barrier.src_access != 0 && (dep_stages & b_src))
                     made_available = true;
               }
            }
         }
         if (dep_stages & b_src)
            dep_stages |= b_dst;
         break;
      }

      case HK_OP_CLEAR_IMAGE: {
         if (hk_feedback_images_alias(op->clear.image, image))
            return false;
         if (op->clear.image == image) {
            const struct hk_subresource_range sr = {
               .aspects = op->clear.aspects,
               .base_level = op->clear.base_level,
               .level_count = op->clear.level_count,
               .base_layer = op->clear.base_layer,
               .layer_count = op->clear.layer_count,
            };
            if (hk_subresource_range_covers(&sr, &cr))
               return true; /* Overwritten by later clear */
            if (hk_subresource_ranges_overlap(&sr, &cr) ||
                (hk_image_aspect_plane_mask(image, op->clear.aspects) &
                 hk_image_aspect_plane_mask(image, aspect)))
               return false;
         }
         break;
      }

      case HK_OP_META_INIT:
         /* Pending meta init on the same image/alias cannot be crossed. */
         if (hk_images_alias_or_overlap(op->meta_init.image, image))
            return false;
         break;

      case HK_OP_RESOURCE_USE:
         if (op->use.flags & (HK_USE_ALL | HK_USE_TIMESTAMP))
            return false;
         if ((op->use.flags & HK_USE_READABLE) && allow_read)
            return false;
         for (unsigned u = 0; u < 2; ++u) {
            if (op->use.images[u] &&
                hk_images_alias_or_overlap(op->use.images[u], image))
               return false;
            if (op->use.buffers[u] &&
                hk_image_overlaps_buffer(image, op->use.buffers[u]))
               return false;
         }
         break;

      case HK_OP_CDM_STREAM:
         if (op->cdm.is_timestamp)
            return false;
         if (allow_read &&
             (op->cdm.stages & (HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT)))
            return false;
         break;

      case HK_OP_RENDER_PASS: {
         struct hk_render_pass_op *rp = util_dynarray_element(
            &cmd->rp_ops, struct hk_render_pass_op, op->rp.idx);
         struct hk_rendering_state *r = &rp->render;
         if (hk_rp_is_full_screen_foldable(rp)) {
            const uint32_t rp_layers = r->layer_count;
            const VkExtent3D ext = vk_image_mip_level_extent(&image->vk, level);
            const bool full_img = r->area.offset.x == 0 &&
                                  r->area.offset.y == 0 &&
                                  r->area.extent.width >= ext.width &&
                                  r->area.extent.height >= ext.height;
            if (full_img) {
               /* Check attachments & resolve targets. */
               struct hk_attachment *atts[HK_MAX_RTS + 2];
               VkImageAspectFlagBits asps[HK_MAX_RTS + 2];
               unsigned n_att = 0;
               for (unsigned a = 0; a < r->color_att_count; ++a) {
                  atts[n_att] = &r->color_att[a];
                  asps[n_att++] = VK_IMAGE_ASPECT_COLOR_BIT;
               }
               atts[n_att] = &r->depth_att;
               asps[n_att++] = VK_IMAGE_ASPECT_DEPTH_BIT;
               atts[n_att] = &r->stencil_att;
               asps[n_att++] = VK_IMAGE_ASPECT_STENCIL_BIT;

               for (unsigned a = 0; a < n_att; ++a) {
                  struct hk_attachment *att = atts[a];
                  if (asps[a] != aspect)
                     continue;
                  if (!allow_read &&
                      att->resolve_mode != VK_RESOLVE_MODE_NONE &&
                      att->resolve_iview) {
                     const struct hk_image_view *rv = att->resolve_iview;
                     if (container_of(rv->vk.image, struct hk_image, vk) ==
                            image &&
                         rv->vk.base_mip_level == level &&
                         rv->vk.base_array_layer <= base_layer &&
                         rv->vk.base_array_layer + rp_layers >=
                            base_layer + layer_count)
                        return true; /* Overwritten by full-screen resolve */
                  }
                  if (!att->iview)
                     continue;
                  const struct hk_image_view *v = att->iview;
                  if (container_of(v->vk.image, struct hk_image, vk) != image ||
                      v->vk.base_mip_level != level)
                     continue;

                  /* Cancel if overwritten/discarded by CLEAR or DONT_CARE. */
                  if (!allow_read &&
                      (att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR ||
                       att->load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE) &&
                      (att->store_op == VK_ATTACHMENT_STORE_OP_STORE ||
                       att->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE) &&
                      v->vk.base_array_layer <= base_layer &&
                      v->vk.base_array_layer + rp_layers >=
                         base_layer + layer_count)
                     return true;

                  /* Fold into LOAD_OP_CLEAR! */
                  if (hk_att_allows_clear_fold(rp, att, image, aspect) &&
                      v->vk.format == format &&
                      v->vk.base_array_layer == base_layer &&
                      rp_layers == layer_count) {
                     att->load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
                     att->clear = true;
                     if (aspect == VK_IMAGE_ASPECT_COLOR_BIT) {
                        memcpy(att->clear_colour, clear_value->color.uint32,
                               sizeof(att->clear_colour));
                     } else if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
                        att->clear_colour[0] =
                           fui(clear_value->depthStencil.depth);
                        r->cr.isp_bgobjdepth =
                           (image->planes[0].layout.format ==
                            PIPE_FORMAT_Z16_UNORM)
                              ? _mesa_float_to_unorm(
                                   clear_value->depthStencil.depth, 16)
                              : att->clear_colour[0];
                     } else {
                        att->clear_colour[1] =
                           clear_value->depthStencil.stencil;
                        r->cr.isp_bgobjvals =
                           (r->cr.isp_bgobjvals & ~0xffu) |
                           (clear_value->depthStencil.stencil & 0xffu);
                     }
                     r->chain_load[0] =
                        r->depth_att.iview &&
                        (r->depth_att.load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                         r->unaligned_render_area);
                     r->chain_load[1] =
                        r->stencil_att.iview &&
                        (r->stencil_att.load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                         r->unaligned_render_area);
                     if (att->store_op == VK_ATTACHMENT_STORE_OP_STORE ||
                         att->resolve_mode != VK_RESOLVE_MODE_NONE)
                        rp->cs->cr.process_empty_tiles = true;
                     rp->cs->inter_merge_no_clear = false;
                     if (!rp->has_draws && !rp->keep_vdm_clear) {
                        rp->empty_clear_mask = hk_render_stored_clear_mask(r);
                        if (att->store_op == VK_ATTACHMENT_STORE_OP_STORE) {
                           rp->can_defer_empty =
                              rp->can_defer_empty ||
                              (!rp->cs->timestamp.end.handle && !rp->pre_gfx &&
                               !rp->post_gfx && !rp->has_occlusion &&
                               !r->feedback && !r->hw_resolve_mask &&
                               !r->raw_color_mask && !r->raw_ds_mask);
                        }
                     }
                     return true;
                  }
               }
            }
         }
         /* Could not fold/cancel into rp: stop if rp conflicts. */
         if (allow_read || hk_rp_touches_image_aspect(r, image, aspect) ||
             (rp->ts_stages && (dep_stages & rp->ts_stages)))
            return false;
         break;
      }
      }
   }
   return false;
}

static void
hk_opt_pass_fold_clears(struct hk_cmd_buffer *cmd)
{
   struct hk_cmd_op *ops = cmd->ops.data;
   const unsigned n_ops =
      util_dynarray_num_elements(&cmd->ops, struct hk_cmd_op);

   for (unsigned i = 0; i < n_ops; ++i) {
      struct hk_cmd_op *op = &ops[i];
      if (op->dead)
         continue;

      if (op->type == HK_OP_CLEAR_IMAGE && op->clear.foldable) {
         assert(util_bitcount(op->clear.aspects) == 1 &&
                op->clear.level_count == 1);
         if (hk_opt_resolve_clear(
                cmd, ops, n_ops, i, op->clear.image,
                (VkImageAspectFlagBits)op->clear.aspects, op->clear.format,
                op->clear.base_level, op->clear.base_layer,
                op->clear.layer_count, &op->clear.clear_value,
                op->clear.image_layout, HK_SYNC_TRANSFER)) {
            op->dead = true;
         }
      } else if (op->type == HK_OP_RENDER_PASS) {
         struct hk_render_pass_op *rp = util_dynarray_element(
            &cmd->rp_ops, struct hk_render_pass_op, op->rp.idx);
         if (rp->has_draws || rp->keep_vdm_clear || !rp->can_defer_empty)
            continue;

         const struct hk_rendering_state *r = &rp->render;
         const unsigned clear_scope = rp->sync_scope ?: HK_SYNC_FRAGMENT;
         u_foreach_bit(bit, rp->empty_clear_mask) {
            const struct hk_attachment *att =
               bit < HK_MAX_RTS ? &r->color_att[bit]
               : bit == HK_MAX_RTS ? &r->depth_att
                                   : &r->stencil_att;
            const VkImageAspectFlagBits aspect =
               bit < HK_MAX_RTS ? VK_IMAGE_ASPECT_COLOR_BIT
               : bit == HK_MAX_RTS ? VK_IMAGE_ASPECT_DEPTH_BIT
                                   : VK_IMAGE_ASPECT_STENCIL_BIT;
            if (!att->iview)
               continue;
            const struct hk_image *image =
               container_of(att->iview->vk.image, struct hk_image, vk);
            VkClearValue cv = {0};
            if (aspect == VK_IMAGE_ASPECT_COLOR_BIT)
               memcpy(&cv.color, att->clear_colour, sizeof(cv.color));
            else if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
               memcpy(&cv.depthStencil.depth, &att->clear_colour[0],
                      sizeof(float));
            else
               cv.depthStencil.stencil = att->clear_colour[1];

            if (hk_opt_resolve_clear(
                   cmd, ops, n_ops, i, image, aspect, att->vk_format,
                   att->iview->vk.base_mip_level,
                   att->iview->vk.base_array_layer, r->layer_count, &cv,
                   att->image_layout, clear_scope)) {
               rp->empty_clear_mask &= ~BITFIELD_BIT(bit);
            }
         }
         if (!rp->empty_clear_mask && !rp->cs->timestamp.end.handle) {
            hk_cs_destroy(rp->cs);
            rp->cs = NULL;
            op->dead = true;
         }
      }
   }
}

/* =========================================================================
 * Phase 2: Compressed UNDEFINED metadata init elision
 * ========================================================================= */

static bool
hk_view_covers_meta_init(const struct hk_rendering_state *r,
                         const struct hk_image_view *view,
                         const struct hk_image *image,
                         const struct hk_subresource_range *mr,
                         VkImageAspectFlags aspect)
{
   if (!view)
      return false;
   const struct hk_image *vimg =
      container_of(view->vk.image, struct hk_image, vk);
   if (vimg != image || mr->level_count != 1 ||
       mr->base_level != view->vk.base_mip_level)
      return false;
   if (aspect == VK_IMAGE_ASPECT_COLOR_BIT && image->plane_count > 1)
      return false;

   const VkExtent3D ext = vk_image_mip_level_extent(&image->vk, mr->base_level);
   if (r->area.offset.x != 0 || r->area.offset.y != 0 ||
       r->area.extent.width < ext.width || r->area.extent.height < ext.height)
      return false;

   const uint32_t layer_count =
      r->view_mask ? util_last_bit(r->view_mask) : r->layer_count;
   if (image->vk.image_type == VK_IMAGE_TYPE_3D) {
      return !r->view_mask && view->vk.base_array_layer <= mr->base_layer &&
             view->vk.base_array_layer + layer_count >=
                mr->base_layer + mr->layer_count;
   }
   if (r->view_mask) {
      return mr->layer_count <= 32 &&
             view->vk.base_array_layer == mr->base_layer &&
             r->view_mask == BITFIELD_MASK(mr->layer_count);
   }
   return view->vk.base_array_layer <= mr->base_layer &&
          view->vk.base_array_layer + layer_count >=
             mr->base_layer + mr->layer_count;
}

static bool
hk_rp_skips_meta_init_att(const struct hk_rendering_state *r,
                          const struct hk_attachment *att,
                          const struct hk_image *image,
                          const struct hk_subresource_range *mr,
                          VkImageAspectFlags aspect)
{
   if (!att->iview)
      return false;
   const struct hk_image *img =
      container_of(att->iview->vk.image, struct hk_image, vk);
   return img == image && att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
          att->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
          (hk_image_aspect_plane_mask(img, mr->aspects) &
           hk_image_aspect_plane_mask(img, aspect)) != 0;
}

static void
hk_opt_pass_elide_meta_inits(struct hk_cmd_buffer *cmd)
{
   struct hk_cmd_op *ops = cmd->ops.data;
   const unsigned n_ops =
      util_dynarray_num_elements(&cmd->ops, struct hk_cmd_op);

   for (unsigned i = 0; i < n_ops; ++i) {
      struct hk_cmd_op *op = &ops[i];
      if (op->dead || op->type != HK_OP_META_INIT)
         continue;

      const struct hk_image *image = op->meta_init.image;
      struct hk_subresource_range *mr = &op->meta_init.range;
      const bool aliasable = hk_image_is_aliasable(image);

      for (unsigned j = i + 1; j < n_ops && mr->aspects; ++j) {
         struct hk_cmd_op *cur = &ops[j];
         if (cur->dead)
            continue;

         bool stop = false;
         switch (cur->type) {
         case HK_OP_CLEAR_IMAGE: {
            if (cur->clear.image == image) {
               const struct hk_subresource_range cr = {
                  .aspects = cur->clear.aspects,
                  .base_level = cur->clear.base_level,
                  .level_count = cur->clear.level_count,
                  .base_layer = image->vk.image_type == VK_IMAGE_TYPE_3D
                                   ? 0
                                   : cur->clear.base_layer,
                  .layer_count = image->vk.image_type == VK_IMAGE_TYPE_3D
                                    ? image->vk.extent.depth
                                    : cur->clear.layer_count,
               };
               if (cr.base_level <= mr->base_level &&
                   cr.base_level + cr.level_count >=
                      mr->base_level + mr->level_count &&
                   (image->vk.image_type == VK_IMAGE_TYPE_3D ||
                    (cr.base_layer <= mr->base_layer &&
                     cr.base_layer + cr.layer_count >=
                        mr->base_layer + mr->layer_count))) {
                  mr->aspects &= ~cr.aspects;
               } else if (hk_image_aspect_plane_mask(image, cur->clear.aspects) &
                          hk_image_aspect_plane_mask(image, mr->aspects)) {
                  stop = true;
               }
            } else if (hk_feedback_images_alias(cur->clear.image, image)) {
               stop = true;
            }
            break;
         }

         case HK_OP_RENDER_PASS: {
            const struct hk_render_pass_op *rp = util_dynarray_element(
               &cmd->rp_ops, struct hk_render_pass_op, cur->rp.idx);
            const struct hk_rendering_state *r = &rp->render;
            if (rp->in_meta)
               break;
            const bool full_screen =
               !(r->flags &
                 (VK_RENDERING_RESUMING_BIT | VK_RENDERING_SUSPENDING_BIT)) &&
               !r->incomplete_render_area;

            if (full_screen) {
               for (unsigned a = 0; a < MIN2(r->color_att_count, HK_MAX_RTS);
                    ++a) {
                  const struct hk_attachment *att = &r->color_att[a];
                  if (att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
                      att->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
                      hk_view_covers_meta_init(r, att->iview, image, mr,
                                               VK_IMAGE_ASPECT_COLOR_BIT))
                     mr->aspects &= ~VK_IMAGE_ASPECT_COLOR_BIT;
                  if (att->resolve_mode != VK_RESOLVE_MODE_NONE &&
                      hk_view_covers_meta_init(r, att->resolve_iview, image, mr,
                                               VK_IMAGE_ASPECT_COLOR_BIT))
                     mr->aspects &= ~VK_IMAGE_ASPECT_COLOR_BIT;
               }
               const struct hk_attachment *ds[2] = {&r->depth_att,
                                                    &r->stencil_att};
               const VkImageAspectFlagBits ds_asp[2] = {
                  VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT};
               for (unsigned a = 0; a < 2; ++a) {
                  if (ds[a]->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
                      ds[a]->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
                      hk_view_covers_meta_init(r, ds[a]->iview, image, mr,
                                               ds_asp[a]))
                     mr->aspects &= ~ds_asp[a];
                  if (ds[a]->resolve_mode != VK_RESOLVE_MODE_NONE &&
                      hk_view_covers_meta_init(r, ds[a]->resolve_iview, image,
                                               mr, ds_asp[a]))
                     mr->aspects &= ~ds_asp[a];
               }
            }
            if (!mr->aspects)
               break;
            if (op->meta_init.allow_read) {
               stop = true;
               break;
            }
            /* Check if any attachment conflicts (skipping full-screen
             * LOAD_OP_CLEAR + STORE_OP_DONT_CARE). */
            for (unsigned a = 0; !stop && a < MIN2(r->color_att_count, HK_MAX_RTS);
                 ++a) {
               const struct hk_attachment *att = &r->color_att[a];
               if (att->iview) {
                  const struct hk_image *img =
                     container_of(att->iview->vk.image, struct hk_image, vk);
                  bool hit = hk_feedback_images_alias(img, image) ||
                             (img == image &&
                              (hk_image_aspect_plane_mask(img, mr->aspects) &
                               hk_image_aspect_plane_mask(
                                  img, VK_IMAGE_ASPECT_COLOR_BIT)));
                  if (hit && !(full_screen &&
                               hk_rp_skips_meta_init_att(
                                  r, att, image, mr, VK_IMAGE_ASPECT_COLOR_BIT)))
                     stop = true;
               }
               if (att->resolve_mode != VK_RESOLVE_MODE_NONE &&
                   att->resolve_iview) {
                  const struct hk_image *rimg = container_of(
                     att->resolve_iview->vk.image, struct hk_image, vk);
                  if (hk_feedback_images_alias(rimg, image) || rimg == image)
                     stop = true;
               }
            }
            const struct hk_attachment *ds[2] = {&r->depth_att,
                                                 &r->stencil_att};
            const VkImageAspectFlagBits ds_asp[2] = {
               VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT};
            for (unsigned a = 0; !stop && a < 2; ++a) {
               if (ds[a]->iview) {
                  const struct hk_image *img =
                     container_of(ds[a]->iview->vk.image, struct hk_image, vk);
                  bool hit = hk_feedback_images_alias(img, image) ||
                             (img == image &&
                              (hk_image_aspect_plane_mask(img, mr->aspects) &
                               hk_image_aspect_plane_mask(img, ds_asp[a])));
                  if (hit && !(full_screen &&
                               hk_rp_skips_meta_init_att(r, ds[a], image, mr,
                                                         ds_asp[a])))
                     stop = true;
               }
               if (ds[a]->resolve_mode != VK_RESOLVE_MODE_NONE &&
                   ds[a]->resolve_iview) {
                  const struct hk_image *rimg = container_of(
                     ds[a]->resolve_iview->vk.image, struct hk_image, vk);
                  if (hk_feedback_images_alias(rimg, image) ||
                      (rimg == image &&
                       (hk_image_aspect_plane_mask(rimg, mr->aspects) &
                        hk_image_aspect_plane_mask(rimg, ds_asp[a]))))
                     stop = true;
               }
            }
            break;
         }

         case HK_OP_BARRIER: {
            if (cur->barrier.in_meta || cur->barrier.kind == HK_BARRIER_INTERNAL)
               break;
            if ((cur->barrier.kind == HK_BARRIER_MEMORY ||
                 cur->barrier.kind == HK_BARRIER_BUFFER) &&
                aliasable) {
               stop = true;
            } else if (cur->barrier.kind == HK_BARRIER_IMAGE) {
               if (cur->barrier.old_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                  if (hk_feedback_images_alias(cur->barrier.image, image))
                     stop = true;
                  else if (cur->barrier.image == image &&
                           hk_subresource_range_covers(&cur->barrier.range, mr))
                     mr->aspects &= ~cur->barrier.range.aspects;
               } else {
                  if (hk_feedback_images_alias(cur->barrier.image, image)) {
                     stop = true;
                  } else if (cur->barrier.image == image) {
                     if (aliasable ||
                         !hk_layout_is_strict_attachment_or_transfer_dst(
                            cur->barrier.new_layout, mr->aspects))
                        stop = true;
                  }
               }
            }
            break;
         }

         case HK_OP_RESOURCE_USE:
            if (cur->use.flags & HK_USE_ALL) {
               stop = true;
               break;
            }
            if ((cur->use.flags & HK_USE_READABLE) &&
                (op->meta_init.allow_read || aliasable)) {
               stop = true;
               break;
            }
            for (unsigned u = 0; u < 2; ++u) {
               if (cur->use.images[u] &&
                   hk_images_alias_or_overlap(cur->use.images[u], image))
                  stop = true;
               if (cur->use.buffers[u] &&
                   (aliasable ||
                    hk_image_overlaps_buffer(image, cur->use.buffers[u])))
                  stop = true;
            }
            break;

         case HK_OP_CDM_STREAM:
            if ((op->meta_init.allow_read || aliasable) &&
                (cur->cdm.stages &
                 (HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT)))
               stop = true;
            break;

         case HK_OP_META_INIT:
            if (cur->meta_init.image == image &&
                hk_subresource_range_covers(&cur->meta_init.range, mr))
               mr->aspects &= ~cur->meta_init.range.aspects;
            break;
         }

         if (stop)
            break;
      }

      if (!mr->aspects ||
          !hk_image_range_has_compressed_level(image, mr->aspects,
                                               mr->base_level, mr->level_count))
         op->dead = true;
   }
}

/* =========================================================================
 * Phase 3: Intra-CB render-pass merging, ceremonial RT->SRV->RT cancellation,
 *          and independent compute/transfer hoisting
 * ========================================================================= */

static VkPipelineStageFlags2
hk_opt_expand_stages(VkPipelineStageFlags2 stages, bool source)
{
   const VkPipelineStageFlags2 all = ~(VkPipelineStageFlags2)0;
   if (stages & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                 (source ? VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT
                         : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)))
      return all;
   if (stages & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT)
      stages |= hk_merge_graphics_stages();
   if (stages & VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)
      stages |= VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT |
                VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT;
   return stages & ~(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                     VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
}

static VkPipelineStageFlags2
hk_opt_expand_dst_reach(VkPipelineStageFlags2 dst)
{
   VkPipelineStageFlags2 xdst = hk_opt_expand_stages(dst, false);
   if (dst & VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT)
      xdst |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   return xdst;
}

static bool
hk_opt_image_matches_merge_att(const struct hk_render_pass_op *rp,
                               const struct hk_image *image,
                               VkImageAspectFlags aspects)
{
   if (!hk_image_is_non_aliasable_optimal(image))
      return false;
   bool matched = false;
   for (unsigned i = 0; i < HK_MAX_RTS + 2; ++i) {
      const struct vk_image *target = rp->merge_key.image[i];
      if (!target)
         continue;
      const struct hk_image *t = container_of(target, struct hk_image, vk);
      if (t != image) {
         if (t->planes[0].sparse_map || hk_images_overlap_va(t, image))
            return false;
         continue;
      }
      if (i < rp->merge_key.color_count) {
         if (aspects & VK_IMAGE_ASPECT_COLOR_BIT)
            matched = true;
      } else if (i == HK_MAX_RTS) {
         if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
            if (rp->merge_key.ds_read_only & BITFIELD_BIT(0))
               return false;
            matched = true;
         }
      } else if (i == HK_MAX_RTS + 1) {
         if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
            if (rp->merge_key.ds_read_only & BITFIELD_BIT(1))
               return false;
            matched = true;
         }
      }
   }
   return matched;
}

static bool
hk_opt_hoistable_image_barrier(const struct hk_render_pass_op *r1,
                               const struct hk_render_pass_op *r2,
                               const struct hk_cmd_op *op,
                               VkPipelineStageFlags2 reach)
{
   const struct hk_image *image = op->barrier.image;
   if (!image || op->barrier.qfot || op->barrier.in_meta ||
       r1->cs->merge_writes || r2->cs->merge_writes ||
       image->planes[0].sparse_map)
      return false;

   const VkPipelineStageFlags2 src = op->barrier.src;
   const VkPipelineStageFlags2 dst = op->barrier.dst;
   const VkAccessFlags2 dst_access = op->barrier.dst_access;
   const VkPipelineStageFlags2 xsrc = hk_opt_expand_stages(src, true);
   const VkPipelineStageFlags2 xdst = hk_opt_expand_stages(dst, false);

   const VkPipelineStageFlags2 ds_read_stages =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   const VkAccessFlags2 ds_read_access =
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   bool read_only_ds = false;
   for (unsigned i = 0; i < 2; ++i) {
      if (r1->merge_key.image[HK_MAX_RTS + i] == &image->vk) {
         if (!(r1->merge_key.ds_read_only & BITFIELD_BIT(i)))
            return false;
         read_only_ds = true;
      }
   }
   if (read_only_ds && src && !(src & ~ds_read_stages) && xdst &&
       !(xdst & ~ds_read_stages) && dst_access &&
       !(dst_access & ~ds_read_access) &&
       !(r1->render.feedback && (src & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT)))
      return true;

   const VkPipelineStageFlags2 att_out =
      HK_ATT_BARRIER_STAGES | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   if (r1->render.feedback && (src & ~att_out))
      return false;

   const VkPipelineStageFlags2 shaders =
      hk_merge_graphics_stages() &
      ~(att_out | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
        VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
        VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
        VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
        VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT);
   if (xsrc & shaders)
      return false;

   if ((xsrc & reach) &&
       (!xdst || (xdst & ~shaders) || !dst_access ||
        (dst_access & ~HK_SRV_READ_ACCESS)))
      return false;

   for (unsigned i = 0; i < HK_MAX_RTS + 2; ++i) {
      const struct vk_image *target = r1->merge_key.image[i];
      if (!target)
         continue;
      const struct hk_image *t = container_of(target, struct hk_image, vk);
      if (t == image || t->planes[0].sparse_map || hk_images_overlap_va(t, image))
         return false;
   }
   return true;
}

static bool
hk_opt_table_merge_plan(const struct util_dynarray *a,
                        const struct util_dynarray *b, size_t elem_size,
                        bool can_relocate, uint32_t *offset_out,
                        bool *replace_a_out)
{
   *offset_out = 0;
   *replace_a_out = false;
   const size_t min_sz = MIN2(a->size, b->size);
   if (min_sz == 0 || memcmp(a->data, b->data, min_sz) == 0) {
      *replace_a_out = b->size > a->size;
      return true;
   }
   if (!can_relocate)
      return false;
   const uint32_t a_cnt = a->size / elem_size;
   const uint32_t b_cnt = b->size / elem_size;
   if ((uint64_t)a_cnt + b_cnt > UINT16_MAX)
      return false;
   *offset_out = a_cnt;
   return true;
}

static bool
hk_opt_rp_pair_compatible(const struct hk_render_pass_op *r1,
                          const struct hk_render_pass_op *r2,
                          uint32_t *scissor_off_out, bool *scissor_rep_out,
                          uint32_t *dbias_off_out, bool *dbias_rep_out)
{
   if (r1->in_meta || r2->in_meta || r1->split_out ||
       (!r1->suspend_open && r2->split_in) ||
       r1->render.feedback || r2->render.feedback || r1->cond_render_active ||
       r2->cond_render_active || r1->cs->apple9_native_mesh ||
       r2->cs->apple9_native_mesh || r1->cs->occlusion_base ||
       r2->cs->occlusion_base || r1->has_occlusion || r2->has_occlusion ||
       r1->cs->timestamp.end.handle || r2->cs->timestamp.end.handle ||
       r1->pre_gfx || r1->post_gfx || r2->pre_gfx || r2->post_gfx)
      return false;

   if (r1->cs->has_sample_locations && r2->cs->has_sample_locations &&
       r1->cs->ppp_multisamplectl != r2->cs->ppp_multisamplectl)
      return false;

   if (r1->cs->cr.dbias_is_int != U_TRISTATE_UNSET &&
       r2->cs->cr.dbias_is_int != U_TRISTATE_UNSET &&
       r1->cs->cr.dbias_is_int != r2->cs->cr.dbias_is_int)
      return false;

   if (r2->cs->addr < AGX_APPLE9_RENDER_CONTEXT_BASE ||
       r2->cs->addr - AGX_APPLE9_RENDER_CONTEXT_BASE > UINT32_MAX)
      return false;

   if (r1->suspend_open) {
      if (!(r2->render.flags & VK_RENDERING_RESUMING_BIT))
         return false;
      if (r1->eot_render.raw_color_mask != r2->render.raw_color_mask ||
          r1->eot_render.raw_ds_mask != r2->render.raw_ds_mask ||
          r1->eot_render.no_store_color_mask != r2->render.no_store_color_mask ||
          r1->eot_render.store_none_color_mask !=
             r2->render.store_none_color_mask ||
          r1->eot_render.no_store_ds_mask != r2->render.no_store_ds_mask ||
          r1->eot_render.store_none_ds_mask != r2->render.store_none_ds_mask)
         return false;
   } else {
      if (!r1->can_merge_end || !r2->can_merge_end)
         return false;
      if (r2->render.flags & VK_RENDERING_RESUMING_BIT)
         return false;
      if (memcmp(&r1->merge_key, &r2->merge_key, sizeof(r1->merge_key)) != 0)
         return false;
      if ((r1->render.elided_partial_load || r2->render.elided_partial_load) &&
          memcmp(&r1->render.area, &r2->render.area, sizeof(VkRect2D)) != 0)
         return false;
      if (r1->eot_render.raw_color_mask != r2->render.raw_color_mask ||
          r1->eot_render.raw_ds_mask != r2->render.raw_ds_mask)
         return false;
      /* Check load ops (R2 cannot clear or resolve) and store preservation. */
      for (unsigned i = 0; i < MIN2(r2->render.color_att_count, HK_MAX_RTS);
           ++i) {
         const struct hk_attachment *a = &r2->render.color_att[i];
         if (!a->iview)
            continue;
         if (a->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR ||
             a->resolve_mode != VK_RESOLVE_MODE_NONE || a->feedback_loop_enable)
            return false;
         if ((r1->eot_render.store_mask & BITFIELD_BIT(i)) &&
             a->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE)
            return false;
      }
      const struct hk_attachment *ds[2] = {&r2->render.depth_att,
                                           &r2->render.stencil_att};
      for (unsigned i = 0; i < 2; ++i) {
         if (!ds[i]->iview)
            continue;
         if (ds[i]->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR ||
             ds[i]->resolve_mode != VK_RESOLVE_MODE_NONE ||
             ds[i]->feedback_loop_enable)
            return false;
         if ((r1->eot_render.ds_store_mask & BITFIELD_BIT(i)) &&
             ds[i]->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE)
            return false;
      }
      /* Preserve non-deferred no_store mismatches (e.g. read-only vs writable). */
      if ((r1->eot_render.no_store_color_mask &
           ~r1->eot_render.store_none_color_mask) !=
             (r2->render.no_store_color_mask &
              ~r2->render.store_none_color_mask) ||
          (r1->eot_render.no_store_ds_mask &
           ~r1->eot_render.store_none_ds_mask) !=
             (r2->render.no_store_ds_mask & ~r2->render.store_none_ds_mask))
         return false;
   }

   const bool can_relocate =
      !r2->cs->ppp_patches_oom && r2->cs->ppp_index_patches.size > 0;
   if (!hk_opt_table_merge_plan(&r1->cs->scissor, &r2->cs->scissor,
                                AGX_SCISSOR_LENGTH, can_relocate,
                                scissor_off_out, scissor_rep_out))
      return false;
   if (!hk_opt_table_merge_plan(&r1->cs->depth_bias, &r2->cs->depth_bias,
                                AGX_DEPTH_BIAS_LENGTH, can_relocate,
                                dbias_off_out, dbias_rep_out))
      return false;

   return true;
}

static bool
hk_opt_merge_rp_into(struct hk_render_pass_op *r1, struct hk_render_pass_op *r2,
                     uint32_t scissor_off, bool scissor_rep,
                     uint32_t dbias_off, bool dbias_rep)
{
   struct hk_cs *a = r1->cs;
   struct hk_cs *b = r2->cs;

   /* Merge scissor & depth-bias tables and apply PPP index offsets if needed. */
   if (scissor_rep) {
      util_dynarray_clear(&a->scissor);
      void *dst = util_dynarray_grow_bytes(&a->scissor, 1, b->scissor.size);
      if (!dst)
         return false;
      memcpy(dst, b->scissor.data, b->scissor.size);
   } else if (scissor_off) {
      void *dst = util_dynarray_grow_bytes(&a->scissor, 1, b->scissor.size);
      if (!dst)
         return false;
      memcpy(dst, b->scissor.data, b->scissor.size);
   }

   if (dbias_rep) {
      util_dynarray_clear(&a->depth_bias);
      void *dst =
         util_dynarray_grow_bytes(&a->depth_bias, 1, b->depth_bias.size);
      if (!dst)
         return false;
      memcpy(dst, b->depth_bias.data, b->depth_bias.size);
   } else if (dbias_off) {
      void *dst =
         util_dynarray_grow_bytes(&a->depth_bias, 1, b->depth_bias.size);
      if (!dst)
         return false;
      memcpy(dst, b->depth_bias.data, b->depth_bias.size);
   }

   if (scissor_off || dbias_off) {
      util_dynarray_foreach(&b->ppp_index_patches, struct hk_ppp_index_patch, p) {
         uint32_t s = (p->orig_val & 0xffffu) + scissor_off;
         uint32_t d = (p->orig_val >> 16) + dbias_off;
         assert(s <= UINT16_MAX && d <= UINT16_MAX);
         uint32_t nv = s | (d << 16);
         *p->word = nv;
         p->orig_val = nv;
      }
   }
   if (b->ppp_index_patches.size) {
      void *dst = util_dynarray_grow_bytes(&a->ppp_index_patches, 1,
                                           b->ppp_index_patches.size);
      if (!dst)
         a->ppp_patches_oom = true;
      else
         memcpy(dst, b->ppp_index_patches.data, b->ppp_index_patches.size);
   }
   a->ppp_patches_oom |= b->ppp_patches_oom;

   /* Inline-copy b's VDM bytes if b is single-chunk and fits in a's current
    * chunk (keeps a single-chunk for immutable inter-CB merging!), otherwise
    * chain via agx_vdm_jump. */
   const size_t b_bytes = (uint8_t *)b->current - (uint8_t *)b->start;
   if (!b->stream_linked &&
       (size_t)((uint8_t *)a->end - (uint8_t *)a->current) >=
          b_bytes + HK_VDM_TAIL_RESERVE) {
      if (b_bytes)
         memcpy(a->current, b->start, b_bytes);
      a->current = (uint8_t *)a->current + b_bytes;
   } else {
      agx_vdm_jump(a->current, b->addr - AGX_APPLE9_RENDER_CONTEXT_BASE);
      a->chunk = b->chunk;
      a->current = b->current;
      a->end = b->end;
      a->stream_linked = true;
   }

   a->stats.calls += b->stats.calls;
   a->stats.cmds += b->stats.cmds;
   a->stats.merged++;
   agx_add_primitive_count(&a->primitive_count, b->primitive_count);
   if (b->has_sample_locations && !a->has_sample_locations) {
      a->has_sample_locations = true;
      a->ppp_multisamplectl = b->ppp_multisamplectl;
   }
   if (b->cr.dbias_is_int != U_TRISTATE_UNSET)
      a->cr.dbias_is_int = b->cr.dbias_is_int;

   a->linear_store |= b->linear_store;
   a->image_store |= b->image_store;
   a->merge_writes |= b->merge_writes;
   a->writes_query_stats |= b->writes_query_stats;
   a->pre_raster_writes |= b->pre_raster_writes;
   a->pre_raster_writes_query_stats |= b->pre_raster_writes_query_stats;
   a->pre_raster_reads |= b->pre_raster_reads;
   a->inter_att_may_sample |= b->inter_att_may_sample;
   a->inter_att_written |= b->inter_att_written;
   a->inter_att_sampleable_layout |= b->inter_att_sampleable_layout;
   a->inter_att_aliased |= b->inter_att_aliased;
   a->inter_area_mixed |=
      b->inter_area_mixed ||
      memcmp(&r1->render.area, &r2->render.area, sizeof(VkRect2D)) != 0;
   a->inter_elided_partial_load |= r2->render.elided_partial_load;

   a->written_image_alias |= b->written_image_alias;
   if (b->written_image_wildcard) {
      a->written_image_wildcard = true;
   } else {
      for (unsigned i = 0; i < b->written_image_count; ++i) {
         hk_add_image_sync_token(a->written_image_ids, &a->written_image_count,
                                 HK_CS_MAX_WRITTEN_IMAGES,
                                 &a->written_image_alias,
                                 &a->written_image_wildcard,
                                 b->written_image_ids[i]);
      }
   }
   if (b->pre_raster_image_wildcard) {
      a->pre_raster_image_wildcard = true;
   } else if (b->pre_raster_images_tracked) {
      a->pre_raster_images_tracked = true;
      a->pre_raster_reads_alias_image |= b->pre_raster_reads_alias_image;
      for (unsigned i = 0; i < b->pre_raster_image_count; ++i) {
         hk_add_image_sync_token(
            a->pre_raster_image_ids, &a->pre_raster_image_count,
            HK_CS_MAX_PRE_RASTER_IMAGES, &a->pre_raster_reads_alias_image,
            &a->pre_raster_image_wildcard, b->pre_raster_image_ids[i]);
      }
   }

   /* Preserve stores from R1 when R2 deferred an unwritten store_none. */
   const uint32_t prev_store = r1->eot_render.store_mask;
   const uint8_t prev_ds_store = r1->eot_render.ds_store_mask;
   const uint8_t prev_no_c = r1->eot_render.no_store_color_mask;
   const uint8_t prev_no_ds = r1->eot_render.no_store_ds_mask;
   r1->eot_render = r2->eot_render;
   r1->eot_render.no_store_color_mask &= prev_no_c;
   r1->eot_render.no_store_ds_mask &= prev_no_ds;
   r1->eot_render.store_mask |= prev_store;
   r1->eot_render.ds_store_mask |= prev_ds_store;
   memcpy(r1->eot_render.chain_load, r1->render.chain_load,
          sizeof(r1->eot_render.chain_load));
   r1->eot_render.resumed |= (r2->render.flags & VK_RENDERING_RESUMING_BIT) != 0;

   r1->has_draws |= r2->has_draws;
   r1->sync_stages |= r2->sync_stages;
   r1->can_merge_end = r2->can_merge_end;
   r1->suspend_open = r2->suspend_open;
   for (unsigned i = 0;
        i < r2->in_pass_barrier_count &&
        r1->in_pass_barrier_count < ARRAY_SIZE(r1->in_pass_barriers);
        ++i) {
      r1->in_pass_barriers[r1->in_pass_barrier_count++] =
         r2->in_pass_barriers[i];
   }

   hk_cs_destroy(b);
   r2->cs = NULL;
   return true;
}

static bool
hk_opt_general_rt_srv_safe(const struct hk_render_pass_op *r1,
                           const struct hk_render_pass_op *r2)
{
   if (r1->cs->inter_att_aliased || r2->cs->inter_att_aliased ||
       r1->cs->linear_store || r2->cs->linear_store)
      return false;
   if ((r1->cs->inter_att_written & r2->cs->inter_att_may_sample) != 0 ||
       (r2->cs->inter_att_written & r1->cs->inter_att_may_sample) != 0)
      return false;
   if ((r1->cs->inter_att_sampleable_layout ||
        r2->cs->inter_att_sampleable_layout) &&
       (r1->cs->inter_area_mixed || r2->cs->inter_area_mixed ||
        memcmp(&r1->render.area, &r2->render.area, sizeof(VkRect2D)) != 0))
      return false;
   return true;
}

static void
hk_opt_pass_merge_renders(struct hk_cmd_buffer *cmd)
{
   struct hk_cmd_op *ops = cmd->ops.data;
   const unsigned n_ops =
      util_dynarray_num_elements(&cmd->ops, struct hk_cmd_op);
   enum { MAX_OPEN_RT = 32 };

   for (unsigned i = 0; i < n_ops; ++i) {
      if (ops[i].dead || ops[i].type != HK_OP_RENDER_PASS)
         continue;

      unsigned cur_i = i;
      for (;;) {
         struct hk_render_pass_op *r1 = util_dynarray_element(
            &cmd->rp_ops, struct hk_render_pass_op, ops[cur_i].rp.idx);
         if (!r1->cs || (!r1->can_merge_end && !r1->suspend_open))
            break;
         /* Do not merge drawless non-suspended renders here (Pass 1 already
          * folded eligible clears; remaining drawless passes lower to CDM). */
         if (!r1->has_draws && !r1->suspend_open && !r1->keep_vdm_clear)
            break;

         /* Find the next live render pass k > cur_i. */
         unsigned k = cur_i + 1;
         while (k < n_ops &&
                (ops[k].dead || ops[k].type != HK_OP_RENDER_PASS))
            ++k;
         if (k >= n_ops)
            break;

         struct hk_render_pass_op *r2 = util_dynarray_element(
            &cmd->rp_ops, struct hk_render_pass_op, ops[k].rp.idx);
         if (!r2->cs)
            break;

         uint32_t scissor_off = 0, dbias_off = 0;
         bool scissor_rep = false, dbias_rep = false;
         if (!hk_opt_rp_pair_compatible(r1, r2, &scissor_off, &scissor_rep,
                                        &dbias_off, &dbias_rep))
            break;

         /* Validate all intervening live ops in (cur_i, k). */
         VkPipelineStageFlags2 reach =
            hk_merge_graphics_stages() | r1->merge_reach;
         bool ok = true;
         bool any_hoist = false;
         bool att_bar = false;
         bool att_non_att = false;
         unsigned hoisted_dst = 0;

         /* Open ceremonial RT->SRV barriers awaiting matching SRV->RT. */
         unsigned open_idx[MAX_OPEN_RT];
         bool open_matched[MAX_OPEN_RT];
         unsigned open_count = 0;
         unsigned unmatched_count = 0;
         const bool allow_general_rt_srv = hk_opt_general_rt_srv_safe(r1, r2);

         for (unsigned j = cur_i + 1; ok && j < k; ++j) {
            const struct hk_cmd_op *mid = &ops[j];
            if (mid->dead)
               continue;

            if (r1->suspend_open) {
               ok = false;
               break;
            }

            switch (mid->type) {
            case HK_OP_META_INIT:
               ok = false;
               break;

            case HK_OP_RESOURCE_USE:
               if (unmatched_count ||
                   (mid->use.flags &
                    (HK_USE_ALL | HK_USE_DEVICE_EVENT | HK_USE_TIMESTAMP |
                     HK_USE_MERGE_FENCE | HK_USE_READABLE))) {
                  ok = false;
                  break;
               }
               for (unsigned u = 0; u < 2; ++u) {
                  if (mid->use.images[u]) {
                     for (unsigned a = 0; a < HK_MAX_RTS + 2; ++a) {
                        if (!r1->merge_key.image[a])
                           continue;
                        const struct hk_image *t = container_of(
                           r1->merge_key.image[a], struct hk_image, vk);
                        if (hk_images_alias_or_overlap(t, mid->use.images[u]))
                           ok = false;
                     }
                  }
                  if (mid->use.buffers[u]) {
                     for (unsigned a = 0; a < HK_MAX_RTS + 2; ++a) {
                        if (!r1->merge_key.image[a])
                           continue;
                        const struct hk_image *t = container_of(
                           r1->merge_key.image[a], struct hk_image, vk);
                        if (hk_image_overlaps_buffer(t, mid->use.buffers[u]))
                           ok = false;
                     }
                  }
               }
               break;

            case HK_OP_CLEAR_IMAGE:
               if (unmatched_count ||
                   (VK_PIPELINE_STAGE_2_CLEAR_BIT & reach)) {
                  ok = false;
                  break;
               }
               for (unsigned a = 0; a < HK_MAX_RTS + 2; ++a) {
                  if (!r1->merge_key.image[a])
                     continue;
                  const struct hk_image *t =
                     container_of(r1->merge_key.image[a], struct hk_image, vk);
                  if (hk_images_alias_or_overlap(t, mid->clear.image))
                     ok = false;
               }
               break;

            case HK_OP_CDM_STREAM:
               if (unmatched_count || mid->cdm.is_timestamp ||
                   !mid->cdm.vk_move_stage || (mid->cdm.vk_move_stage & reach))
                  ok = false;
               break;

            case HK_OP_BARRIER: {
               if (mid->barrier.in_meta ||
                   mid->barrier.kind == HK_BARRIER_INTERNAL ||
                   hk_reads_input_attachments(mid->barrier.dst,
                                              mid->barrier.dst_access) ||
                   (mid->barrier.dep_flags & ~VK_DEPENDENCY_BY_REGION_BIT)) {
                  ok = false;
                  break;
               }

               const enum hk_image_barrier_class ic = mid->barrier.img_class;
               bool handled_rt = false;

               /* Check if this image barrier cancels an open RT->SRV entry. */
               if (mid->barrier.kind == HK_BARRIER_IMAGE && open_count) {
                  for (unsigned o = 0; o < open_count; ++o) {
                     if (open_matched[o])
                        continue;
                     const struct hk_cmd_op *b1 = &ops[open_idx[o]];
                     if (b1->barrier.image == mid->barrier.image) {
                        const bool strict_pair =
                           b1->barrier.img_class == HK_IMG_BARRIER_RT_TO_SRV &&
                           ic == HK_IMG_BARRIER_SRV_TO_RT &&
                           mid->barrier.old_layout == b1->barrier.new_layout &&
                           mid->barrier.new_layout == b1->barrier.old_layout;
                        const bool gen_pair =
                           allow_general_rt_srv &&
                           b1->barrier.img_class ==
                              HK_IMG_BARRIER_GENERAL_RT_TO_SRV &&
                           ic == HK_IMG_BARRIER_GENERAL_SRV_TO_RT;
                        if ((strict_pair || gen_pair) &&
                            b1->barrier.group != mid->barrier.group &&
                            hk_subresource_ranges_equal(&b1->barrier.range,
                                                        &mid->barrier.range)) {
                           open_matched[o] = true;
                           unmatched_count--;
                           any_hoist = true;
                           hoisted_dst |=
                              hk_sync_stage_mask(b1->barrier.dst, false) |
                              hk_sync_stage_mask(mid->barrier.dst, false);
                           reach |= hk_opt_expand_dst_reach(b1->barrier.dst) |
                                    hk_opt_expand_dst_reach(mid->barrier.dst);
                           handled_rt = true;
                           break;
                        }
                        ok = false;
                        break;
                     } else if (hk_images_overlap_va(b1->barrier.image,
                                                     mid->barrier.image)) {
                        ok = false;
                        break;
                     }
                  }
               }
               if (!ok || handled_rt)
                  break;

               /* Check if this image barrier starts a new RT->SRV deferral. */
               if (mid->barrier.kind == HK_BARRIER_IMAGE &&
                   (ic == HK_IMG_BARRIER_RT_TO_SRV ||
                    (allow_general_rt_srv &&
                     ic == HK_IMG_BARRIER_GENERAL_RT_TO_SRV)) &&
                   !r1->cs->merge_writes && !r2->cs->merge_writes &&
                   !r1->render.feedback && !r2->render.feedback &&
                   hk_opt_image_matches_merge_att(r1, mid->barrier.image,
                                                  mid->barrier.range.aspects)) {
                  if (open_count >= MAX_OPEN_RT) {
                     ok = false;
                     break;
                  }
                  open_idx[open_count] = j;
                  open_matched[open_count] = false;
                  open_count++;
                  unmatched_count++;
                  break;
               }

               /* Keep barrier: forbidden if an earlier barrier group still has
                * an uncancelled RT->SRV entry (protects transitive chains). */
               if (unmatched_count) {
                  bool earlier_unmatched = false;
                  for (unsigned o = 0; o < open_count; ++o) {
                     if (!open_matched[o] &&
                         ops[open_idx[o]].barrier.group != mid->barrier.group) {
                        earlier_unmatched = true;
                        break;
                     }
                  }
                  if (earlier_unmatched) {
                     ok = false;
                     break;
                  }
               }

               const VkPipelineStageFlags2 xsrc =
                  hk_opt_expand_stages(mid->barrier.src, true);
               const VkPipelineStageFlags2 xdst =
                  hk_opt_expand_stages(mid->barrier.dst, false);
               const bool is_att = hk_barrier_is_attachment_only(
                  mid->barrier.src, mid->barrier.dst, mid->barrier.src_access,
                  mid->barrier.dst_access);
               const bool is_img =
                  !is_att && mid->barrier.kind == HK_BARRIER_IMAGE &&
                  hk_opt_hoistable_image_barrier(r1, r2, mid, reach);
               const bool is_unrel = !is_att && !is_img && !(xsrc & reach);
               if (!is_att && !is_img && !is_unrel) {
                  ok = false;
                  break;
               }
               if (is_att) {
                  att_bar = true;
                  att_non_att |=
                     (mid->barrier.dst & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) != 0;
                  reach |= xdst;
               } else if (is_img) {
                  any_hoist = true;
                  if (xsrc & reach) {
                     hoisted_dst |= hk_sync_stage_mask(mid->barrier.dst, false);
                     reach |= xdst;
                  }
               }
               break;
            }

            case HK_OP_RENDER_PASS:
               UNREACHABLE("k is the first render pass after cur_i");
            }
         }

         if (!ok || unmatched_count != 0)
            break;

         /* Commit the merge: hoist ops[cur_i + 1 .. k - 1] ahead of ops[cur_i]. */
         if (k > cur_i + 1) {
            struct hk_cmd_op saved_r1 = ops[cur_i];
            memmove(&ops[cur_i], &ops[cur_i + 1],
                    (k - cur_i - 1) * sizeof(*ops));
            ops[k - 1] = saved_r1;
            cur_i = k - 1;
         }

         r1->merge_hoisted |= any_hoist;
         r1->merge_attachment_barrier |= att_bar;
         r1->merge_attachment_non_att |= att_non_att;
         r1->merge_hoisted_dst |= hoisted_dst;
         r1->merge_reach = reach;

         if (!hk_opt_merge_rp_into(r1, r2, scissor_off, scissor_rep, dbias_off,
                                   dbias_rep))
            break;

         ops[k].dead = true;
         hk_render_merge_trace("merged", cur_i, k);
      }

      i = cur_i;
   }
}

/* =========================================================================
 * Phase 4: Linear materialization into control_streams + sync_events
 * ========================================================================= */

static void
hk_emit_attach_cs(struct hk_cmd_buffer *cmd, struct hk_cs *cs, unsigned stages)
{
   cs->sync_id = util_dynarray_num_elements(&cmd->sync_remap, uint32_t);
   uint32_t *remap_slot = util_dynarray_grow(&cmd->sync_remap, uint32_t, 1);
   if (!remap_slot) {
      hk_cs_destroy(cs);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   *remap_slot = cs->sync_id;
   list_addtail(&cs->node, &cmd->control_streams);
   hk_cmd_sync_work(cmd, cs, stages);
}

static void
hk_emit_empty_vdm_att_clear(struct hk_cmd_buffer *cmd,
                            const struct hk_rendering_state *render,
                            const struct hk_attachment *att, unsigned aspect)
{
   struct hk_image_view *view = att->iview;
   if (!att->clear || !view || !(view->vk.aspects & aspect))
      return;

   VkImageSubresourceRange range = {
      .layerCount = render->layer_count,
      .levelCount = 1,
      .baseArrayLayer = view->vk.base_array_layer,
      .baseMipLevel = view->vk.base_mip_level,
      .aspectMask = view->vk.aspects & aspect,
   };
   VkFormat format = att->vk_format;
   if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
      format = vk_format_depth_only(format);
   else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
      format = vk_format_stencil_only(format);

   struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
   if (render->view_mask) {
      uint32_t rem = render->view_mask;
      while (rem) {
         unsigned start = ffs(rem) - 1;
         unsigned count = 0;
         while (start + count < 32 && (rem & BITFIELD_BIT(start + count))) {
            rem &= ~BITFIELD_BIT(start + count);
            count++;
         }
         range.baseArrayLayer = view->vk.base_array_layer + start;
         range.layerCount = count;
         hk_clear_image(cmd, image, vk_format_to_pipe_format(format),
                        att->clear_colour, &range, false);
      }
      return;
   }
   hk_clear_image(cmd, image, vk_format_to_pipe_format(format),
                  att->clear_colour, &range, false);
}

static void
hk_emit_empty_vdm(struct hk_cmd_buffer *cmd, struct hk_render_pass_op *rp)
{
   if (rp->pre_gfx) {
      hk_emit_attach_cs(cmd, rp->pre_gfx, HK_SYNC_ALL);
      rp->pre_gfx = NULL;
   }

   struct hk_cs *cs = rp->cs;
   const struct hk_rendering_state *r = &rp->render;
   const unsigned clear_scope = rp->sync_scope ?: HK_SYNC_FRAGMENT;
   const uint16_t mask =
      rp->can_defer_empty ? rp->empty_clear_mask : hk_render_stored_clear_mask(r);

   if (mask) {
      if (cmd->current_cs.cs) {
         hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
         hk_cmd_buffer_end_compute(cmd);
      }
      (void)hk_cmd_sync_append_event(
         cmd, (struct hk_sync_event){
                 .stream = HK_SYNC_NONE,
                 .src = clear_scope,
                 .dst = clear_scope,
              });

      unsigned saved_scope = cmd->sync_scope;
      cmd->sync_scope = clear_scope;
      u_foreach_bit(bit, mask) {
         if (bit < HK_MAX_RTS)
            hk_emit_empty_vdm_att_clear(cmd, r, &r->color_att[bit],
                                        VK_IMAGE_ASPECT_COLOR_BIT);
         else if (bit == HK_MAX_RTS)
            hk_emit_empty_vdm_att_clear(cmd, r, &r->depth_att,
                                        VK_IMAGE_ASPECT_DEPTH_BIT);
         else
            hk_emit_empty_vdm_att_clear(cmd, r, &r->stencil_att,
                                        VK_IMAGE_ASPECT_STENCIL_BIT);
      }
      cmd->sync_scope = saved_scope;

      if (cmd->current_cs.cs) {
         hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
         hk_cmd_buffer_end_compute(cmd);
      }
      (void)hk_cmd_sync_append_event(
         cmd, (struct hk_sync_event){
                 .stream = HK_SYNC_NONE,
                 .src = clear_scope,
                 .dst = clear_scope,
              });
   }

   if (cs->timestamp.end.handle) {
      if (cmd->current_cs.cs && cmd->current_cs.cs->timestamp.end.handle) {
         cmd->current_cs.cs->end_reason = HK_CS_END_QUERY;
         hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.cs);
      }
      struct hk_cs *ts_cs = hk_cmd_buffer_get_cs_general(
         cmd, &cmd->current_cs.cs, true, HK_SYNC_ALL);
      if (ts_cs) {
         ts_cs->timestamp.end = cs->timestamp.end;
         if (ts_cs->stats.cmds == 0)
            hk_emit_timestamp_nop(cmd, HK_SYNC_ALL);
         ts_cs->end_reason = HK_CS_END_QUERY;
         hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.cs);
      }
   }

   hk_cs_destroy(cs);
   rp->cs = NULL;

   if (rp->post_gfx) {
      unsigned pstages = rp->post_gfx_stages ?: HK_SYNC_ALL;
      if (pstages != HK_SYNC_ALL) {
         (void)hk_cmd_sync_append_event(
            cmd, (struct hk_sync_event){
                    .stream = HK_SYNC_NONE,
                    .src = HK_SYNC_GRAPHICS,
                    .dst = pstages,
                 });
      }
      hk_emit_attach_cs(cmd, rp->post_gfx, pstages);
      rp->post_gfx = NULL;
   }
}

void
hk_cmd_optimize_and_emit(struct hk_cmd_buffer *cmd)
{
   if (cmd->current_cs.cs) {
      hk_cs_end_hint(cmd, HK_CS_END_CMDBUF);
      hk_cmd_buffer_end_compute(cmd);
   }

   if (!cmd->ops.size) {
      util_dynarray_fini(&cmd->ops);
      util_dynarray_fini(&cmd->rp_ops);
      return;
   }

   /* Run the 3 unified CB-level optimization passes in order:
    *   1. Clear folding & dead-clear elimination
    *   2. Compressed UNDEFINED metadata init elision
    *   3. Intra-CB render-pass merging + ceremonial RT->SRV->RT cancellation
    */
   hk_opt_pass_fold_clears(cmd);
   hk_opt_pass_elide_meta_inits(cmd);
   hk_opt_pass_merge_renders(cmd);

   /* Phase 4: Linear materialization into control_streams + sync_events. */
   cmd->emitting = true;
   struct hk_cmd_op *ops = cmd->ops.data;
   const unsigned n_ops =
      util_dynarray_num_elements(&cmd->ops, struct hk_cmd_op);

   for (unsigned i = 0; i < n_ops; ++i) {
      struct hk_cmd_op *op = &ops[i];
      if (op->dead)
         continue;

      switch (op->type) {
      case HK_OP_RESOURCE_USE:
         break;

      case HK_OP_BARRIER: {
         if (cmd->current_cs.cs) {
            hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
            hk_cmd_buffer_end_compute(cmd);
         }
         if (op->barrier.kind == HK_BARRIER_INTERNAL) {
            (void)hk_cmd_sync_append_event(
               cmd, (struct hk_sync_event){
                       .stream = HK_SYNC_NONE,
                       .src = op->barrier.internal_src,
                       .dst = op->barrier.internal_dst,
                    });
         } else {
            unsigned src_s = hk_sync_stage_mask(op->barrier.src, true);
            unsigned dst_s = hk_sync_stage_mask(op->barrier.dst, false);
            if (op->barrier.in_meta) {
               src_s = src_s ? HK_SYNC_ALL : 0;
               dst_s = dst_s ? HK_SYNC_ALL : 0;
            }
            const bool att_only =
               !op->barrier.in_meta &&
               !hk_reads_input_attachments(op->barrier.dst,
                                           op->barrier.dst_access) &&
               hk_barrier_is_attachment_only(op->barrier.src, op->barrier.dst,
                                             op->barrier.src_access,
                                             op->barrier.dst_access) &&
               !(op->barrier.dst & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
            (void)hk_cmd_sync_append_event(
               cmd, (struct hk_sync_event){
                       .stream = HK_SYNC_NONE,
                       .src = src_s,
                       .dst = dst_s,
                       .barrier_group = op->barrier.group,
                       .att_only = att_only,
                    });
         }
         break;
      }

      case HK_OP_META_INIT: {
         if (cmd->current_cs.cs) {
            hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
            hk_cmd_buffer_end_compute(cmd);
         }
         if (op->meta_init.src_stages) {
            (void)hk_cmd_sync_append_event(
               cmd, (struct hk_sync_event){
                       .stream = HK_SYNC_NONE,
                       .src = op->meta_init.src_stages,
                       .dst = HK_SYNC_TRANSFER,
                    });
         }
         unsigned saved_scope = cmd->sync_scope;
         cmd->sync_scope = HK_SYNC_TRANSFER;
         hk_emit_compressed_meta_init(cmd, op->meta_init.image,
                                      &op->meta_init.range);
         cmd->sync_scope = saved_scope;
         if (cmd->current_cs.cs) {
            hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
            hk_cmd_buffer_end_compute(cmd);
         }
         (void)hk_cmd_sync_append_event(
            cmd, (struct hk_sync_event){
                    .stream = HK_SYNC_NONE,
                    .src = HK_SYNC_TRANSFER,
                    .dst = op->meta_init.dst_stages ?: HK_SYNC_ALL,
                 });
         break;
      }

      case HK_OP_CLEAR_IMAGE: {
         unsigned saved_scope = cmd->sync_scope;
         cmd->sync_scope = HK_SYNC_TRANSFER;
         VkImageSubresourceRange rng = {
            .aspectMask = op->clear.aspects,
            .baseMipLevel = op->clear.base_level,
            .levelCount = op->clear.level_count,
            .baseArrayLayer = op->clear.base_layer,
            .layerCount = op->clear.layer_count,
         };
         uint32_t col[4];
         if (op->clear.aspects & VK_IMAGE_ASPECT_COLOR_BIT) {
            memcpy(col, op->clear.clear_value.color.uint32, sizeof(col));
         } else {
            col[0] = fui(op->clear.clear_value.depthStencil.depth);
            col[1] = op->clear.clear_value.depthStencil.stencil;
            col[2] = col[3] = 0;
         }
         hk_clear_image(cmd, op->clear.image, PIPE_FORMAT_NONE, col, &rng,
                        op->clear.whole_3d);
         cmd->sync_scope = saved_scope;
         break;
      }

      case HK_OP_CDM_STREAM: {
         if (cmd->current_cs.cs) {
            hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
            hk_cmd_buffer_end_compute(cmd);
         }
         if (op->cdm.cs) {
            hk_emit_attach_cs(cmd, op->cdm.cs, op->cdm.stages);
            op->cdm.cs = NULL;
         }
         break;
      }

      case HK_OP_RENDER_PASS: {
         if (cmd->current_cs.cs) {
            hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
            hk_cmd_buffer_end_compute(cmd);
         }
         struct hk_render_pass_op *rp = util_dynarray_element(
            &cmd->rp_ops, struct hk_render_pass_op, op->rp.idx);
         if (!rp->cs)
            break;

         if (!rp->has_draws && !rp->keep_vdm_clear) {
            hk_emit_empty_vdm(cmd, rp);
            break;
         }

         if (rp->pre_gfx) {
            hk_emit_attach_cs(cmd, rp->pre_gfx, HK_SYNC_ALL);
            rp->pre_gfx = NULL;
         }

         if (rp->sync_continuation) {
            unsigned st = rp->sync_stages;
            (void)hk_cmd_sync_append_event(
               cmd, (struct hk_sync_event){
                       .stream = HK_SYNC_NONE,
                       .src = rp->sync_continuation_stages,
                       .dst = (st & HK_SYNC_FRAGMENT) ? HK_SYNC_FRAGMENT : st,
                    });
         }

         /* Materialize BG/EOT/ZLS once after all folding & merging. */
         hk_render_materialize_bg_eot_zls(cmd, rp);

         struct hk_cs *cs = rp->cs;
         if (cs->scissor.size) {
            cs->uploaded_scissor =
               hk_pool_upload(cmd, cs->scissor.data, cs->scissor.size, 64);
         } else {
            static const struct agx_scissor_packed zero_scissor = {0};
            cs->uploaded_scissor =
               hk_pool_upload(cmd, &zero_scissor, sizeof(zero_scissor), 64);
         }
         cs->uploaded_zbias =
            cs->depth_bias.size
               ? hk_pool_upload(cmd, cs->depth_bias.data, cs->depth_bias.size,
                                64)
               : 0;
         cs->current = agx_vdm_terminate(cs->current);

         /* Snapshot inter-CB merge metadata onto cs. */
         cs->feedback_color |= rp->render.feedback | rp->eot_render.feedback;
         cs->inter_merge_end_ok = rp->can_merge_end && !rp->suspend_open;
         if (cs->inter_merge_end_ok) {
            cs->inter_elided_partial_load =
               rp->render.elided_partial_load ||
               rp->eot_render.elided_partial_load;
            cs->inter_store_mask = rp->eot_render.store_mask;
            cs->inter_ds_store_mask = rp->eot_render.ds_store_mask;
            cs->inter_raw_color_mask = rp->eot_render.raw_color_mask;
            cs->inter_raw_ds_mask = rp->eot_render.raw_ds_mask;
            cs->inter_no_store_color_mask = rp->eot_render.no_store_color_mask;
            cs->inter_no_store_ds_mask = rp->eot_render.no_store_ds_mask;
            cs->inter_area = rp->render.area;
            cs->inter_key = rp->merge_key;
         }

         hk_emit_attach_cs(cmd, cs, rp->sync_stages);
         rp->cs = NULL;

         for (unsigned b = 0; b < rp->in_pass_barrier_count; ++b)
            (void)hk_cmd_sync_append_event(cmd, rp->in_pass_barriers[b]);

         const unsigned trailing_dst =
            (rp->merge_attachment_barrier ? HK_SYNC_FRAGMENT : 0) |
            rp->merge_hoisted_dst;
         if (trailing_dst) {
            (void)hk_cmd_sync_append_event(
               cmd,
               (struct hk_sync_event){
                  .stream = HK_SYNC_NONE,
                  .src = hk_sync_stage_mask(
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, true),
                  .dst = trailing_dst,
                  .att_only =
                     (rp->merge_hoisted_dst == 0 && !rp->merge_attachment_non_att),
               });
         }

         if (rp->post_gfx) {
            unsigned pstages = rp->post_gfx_stages ?: HK_SYNC_ALL;
            if (pstages != HK_SYNC_ALL) {
               (void)hk_cmd_sync_append_event(
                  cmd, (struct hk_sync_event){
                          .stream = HK_SYNC_NONE,
                          .src = HK_SYNC_GRAPHICS,
                          .dst = pstages,
                       });
            }
            hk_emit_attach_cs(cmd, rp->post_gfx, pstages);
            rp->post_gfx = NULL;
         }
         break;
      }
      }
   }

   if (cmd->current_cs.cs) {
      hk_cs_end_hint(cmd, HK_CS_END_CMDBUF);
      hk_cmd_buffer_end_compute(cmd);
   }

   util_dynarray_fini(&cmd->ops);
   util_dynarray_fini(&cmd->rp_ops);
}
