/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"
#include "hk_descriptor_memory.h"

#include "vk_descriptor_set_layout.h"
#include "vk_object.h"

struct hk_device;
struct hk_physical_device;
struct hk_sampler;
struct vk_pipeline_layout;

struct hk_descriptor_set_binding_layout {
   /* The type of the descriptors in this binding */
   VkDescriptorType type;

   /* Flags provided when this binding was created */
   VkDescriptorBindingFlags flags;

   /* Number of array elements in this binding (or size in bytes for inline
    * uniform data)
    */
   uint32_t array_size;

   /* Offset into the descriptor buffer where this descriptor lives */
   uint32_t offset;

   /* Stride between array elements in the descriptor buffer */
   uint16_t stride;

   /* Slot in hk_descriptor_set::image_sync_ids, or UINT16_MAX if not tracked
    * (non-image binding, UAB/UPDATE_UNUSED_WHILE_PENDING, or overflow). */
   uint16_t image_track_idx;

   /* Index into the dynamic buffer binding array */
   uint8_t dynamic_buffer_index;

   /* Immutable samplers (or NULL if no immutable samplers) */
   struct hk_sampler **immutable_samplers;
};

struct hk_descriptor_set_layout {
   struct vk_descriptor_set_layout vk;

   /* Size of the descriptor buffer for this descriptor set */
   /* Does not contain the size needed for variable count descriptors */
   uint32_t non_variable_descriptor_buffer_size;

   /* Created for VK_EXT_descriptor_buffer: advertised descriptor sizes. */
   bool descriptor_buffer;

   /* Embedded immutable samplers sub-allocated from dev->usc_heap, packed at
    * their binding offsets and bound with
    * vkCmdBindDescriptorBufferEmbeddedSamplersEXT; size == 0 when unused. */
   struct hk_descriptor_allocation embedded_samplers;

   /* Number of bindings in this descriptor set */
   uint32_t binding_count;

   /* Number of per-binding tracked image sync slots in hk_descriptor_set */
   uint32_t image_track_count;

   /* Bindings in this descriptor set */
   struct hk_descriptor_set_binding_layout binding[0];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_descriptor_set_layout, vk.base,
                               VkDescriptorSetLayout,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)

void hk_descriptor_stride_align_for_type(
   const struct hk_physical_device *pdev, VkDescriptorType type,
   const VkMutableDescriptorTypeListEXT *type_list, bool descriptor_buffer,
   uint32_t *stride, uint32_t *alignment);

static inline struct hk_descriptor_set_layout *
vk_to_hk_descriptor_set_layout(struct vk_descriptor_set_layout *layout)
{
   return container_of(layout, struct hk_descriptor_set_layout, vk);
}
