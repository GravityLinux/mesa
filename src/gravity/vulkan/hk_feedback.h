/* SPDX-License-Identifier: MIT */
#pragma once
#include "hk_private.h"

struct hk_cmd_buffer;
struct hk_image;
struct hk_image_view;
struct agx_device;

#define HK_FEEDBACK_PREFER_RAW_THRESHOLD 2

VkFormat hk_feedback_raw_format(VkFormat format);
enum pipe_format hk_feedback_plane_raw_format(const struct hk_image *image,
                                              unsigned plane);
bool hk_feedback_is_zs_format(VkFormat format);
bool hk_feedback_can_compress(const struct agx_device *dev, VkImageType type,
                              VkFormat format, unsigned samples);
bool hk_feedback_images_alias(const struct hk_image *a,
                              const struct hk_image *b);
bool hk_feedback_image_prefers_raw(const struct hk_image *image,
                                   unsigned plane);
void hk_feedback_note_decompress(struct hk_image *image, unsigned plane);

bool hk_feedback_is_raw(struct hk_cmd_buffer *cmd, const struct hk_image *image,
                        unsigned plane, unsigned level, unsigned layer);
bool hk_feedback_mark_raw(struct hk_cmd_buffer *cmd,
                          const struct hk_image *image, unsigned plane,
                          unsigned level, unsigned layer);
uint64_t hk_feedback_decompress_bytes(const struct hk_image *image,
                                      unsigned plane, unsigned level,
                                      bool discard_contents);
void hk_feedback_invalidate(struct hk_cmd_buffer *cmd);
void hk_feedback_invalidate_range(struct hk_cmd_buffer *cmd,
                                  const struct hk_image *image,
                                  VkImageAspectFlags aspects,
                                  unsigned first_level, unsigned levels,
                                  unsigned first_layer, unsigned layers);
void hk_feedback_invalidate_view(struct hk_cmd_buffer *cmd,
                                 const struct hk_image_view *view,
                                 VkImageAspectFlags aspects);
enum hk_feedback_decompress_result {
   HK_FEEDBACK_ERR = 0,
   HK_FEEDBACK_HIT = 1,
   HK_FEEDBACK_DECOMPRESSED = 2,
};

enum hk_feedback_decompress_result
hk_meta_decompress_view(struct hk_cmd_buffer *cmd,
                        const struct hk_image_view *view,
                        VkImageAspectFlagBits aspect, unsigned layer,
                        bool discard_contents);
bool hk_feedback_prepare_clear_attachments(struct hk_cmd_buffer *cmd,
                                           uint32_t attachment_count,
                                           const VkClearAttachment *attachments);
