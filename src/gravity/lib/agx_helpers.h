/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <string.h>
#include "gravity/layout/layout.h"
#include "agx_abi.h"
#include "agx_border.h"
#include "agx_hw.h"
#include "libagx_shaders.h"

/* Channels agree for RGBA but are weird for force 0/1 */

static inline enum agx_channel
agx_channel_from_pipe(enum pipe_swizzle in)
{
   STATIC_ASSERT((enum agx_channel)PIPE_SWIZZLE_X == AGX_CHANNEL_R);
   STATIC_ASSERT((enum agx_channel)PIPE_SWIZZLE_Y == AGX_CHANNEL_G);
   STATIC_ASSERT((enum agx_channel)PIPE_SWIZZLE_Z == AGX_CHANNEL_B);
   STATIC_ASSERT((enum agx_channel)PIPE_SWIZZLE_W == AGX_CHANNEL_A);
   STATIC_ASSERT((enum agx_channel)PIPE_SWIZZLE_0 & 0x4);
   STATIC_ASSERT((enum agx_channel)PIPE_SWIZZLE_1 & 0x4);
   STATIC_ASSERT((enum agx_channel)PIPE_SWIZZLE_NONE & 0x4);

   if ((in & 0x4) == 0)
      return (enum agx_channel)in;
   else if (in == PIPE_SWIZZLE_1)
      return AGX_CHANNEL_1;
   else
      return AGX_CHANNEL_0;
}

static inline enum agx_layout
agx_translate_layout(enum ail_tiling tiling)
{
   switch (tiling) {
   case AIL_TILING_GPU:
      return AGX_LAYOUT_GPU;
   case AIL_TILING_TWIDDLED:
      return AGX_LAYOUT_TWIDDLED;
   case AIL_TILING_LINEAR:
      return AGX_LAYOUT_LINEAR;
   }

   UNREACHABLE("Invalid tiling");
}

static inline enum agx_zls_tiling
agx_translate_zls_tiling(enum ail_tiling tiling)
{
   switch (tiling) {
   case AIL_TILING_GPU:
      return AGX_ZLS_TILING_GPU;
   case AIL_TILING_TWIDDLED:
      return AGX_ZLS_TILING_TWIDDLED;
   default:
      UNREACHABLE("Invalid ZLS tiling");
   }
}

struct agx_zls {
   bool z_load, z_store;
   bool s_load, s_store;
};

static inline void
agx_pack_zls_control(struct agx_zls_control_packed *packed,
                     const struct ail_layout *z, const struct ail_layout *s,
                     struct agx_zls *args)
{
   uint64_t val = 0;

   if (z) {
      uint64_t tiling = agx_translate_zls_tiling(z->tiling);
      uint64_t compress = z->compressed;
      uint64_t fmt = z->format == PIPE_FORMAT_Z16_UNORM ? AGX_ZLS_FORMAT_16
                                                        : AGX_ZLS_FORMAT_32F;
      val |= (tiling << 1) | (compress << 2) | (tiling << 5) |
             (compress << 6) | ((uint64_t)args->z_load << 15) |
             ((uint64_t)args->z_store << 19) | (fmt << 25);
   }

   if (s) {
      uint64_t tiling = agx_translate_zls_tiling(s->tiling);
      uint64_t compress = s->compressed;
      val |= (tiling << 3) | (compress << 4) | (tiling << 7) |
             (compress << 8) | ((uint64_t)args->s_load << 14) |
             ((uint64_t)args->s_store << 18);
   }

   memcpy(packed, &val, sizeof(val));
}

static inline uint32_t
agx_pack_line_width(float line_width)
{
   /* Line width is packed in a 4:4 fixed point format */
   unsigned line_width_fixed = ((unsigned)(line_width * 16.0f)) - 1;

   /* Clamp to maximum line width */
   return MIN2(line_width_fixed, 0xFF);
}
