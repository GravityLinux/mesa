/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "agx_hw.h"
#include "hk_private.h"
#include "hk_descriptor_set.h"

#include "vk_buffer_view.h"

struct hk_physical_device;

VkFormatFeatureFlags2
hk_get_buffer_format_features(struct hk_physical_device *pdevice,
                              VkFormat format);

struct hk_buffer_view {
   struct vk_buffer_view vk;
   struct hk_apple9_texel_metadata apple9;
   uint8_t apple9_texture[AGX_APPLE9_TEXTURE_TABLE_STRIDE];
   /* Native storage write entry and its hk_apple9_storage_descriptor
    * native_ok word, see hk_pack_texel_buffer. */
   uint8_t apple9_pbe[AGX_APPLE9_TEXTURE_TABLE_STRIDE];
   uint32_t apple9_store;
   /* G17G PBE heap entry for storage stores (0 = none / null PBE). */
   uint32_t apple9_pbe_index;
};

struct hk_device;
void hk_pack_texel_buffer(struct hk_device *dev, enum pipe_format format,
                          uint64_t ro_addr, uint64_t rw_addr,
                          uint32_t elements, uint64_t residency,
                          struct hk_apple9_texel_metadata *m,
                          uint8_t *apple9_texture, uint8_t *apple9_pbe,
                          uint32_t *apple9_store);

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_buffer_view, vk.base, VkBufferView,
                               VK_OBJECT_TYPE_BUFFER_VIEW)
