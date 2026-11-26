/* SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>

#include "agx_border.h"
#include "agx_hw.h"
#include "util/format/u_format.h"

TEST(Border, AstcLdrChannels)
{
   const uint32_t rgba[] = {fui(0.125f), fui(0.25f), fui(0.5f), fui(1.0f)};

   for (unsigned f = PIPE_FORMAT_NONE + 1; f < PIPE_FORMAT_COUNT; ++f) {
      enum pipe_format format = (enum pipe_format)f;
      const struct util_format_description *desc =
         util_format_description(format);
      if (!desc || desc->layout != UTIL_FORMAT_LAYOUT_ASTC ||
          util_format_is_astc_hdr(format))
         continue;

      SCOPED_TRACE(desc->name);
      struct agx_border_packed packed;
      agx_pack_border(&packed, rgba, format);
      EXPECT_EQ(packed.opaque[0], 512u);
      EXPECT_EQ(packed.opaque[1], 1024u);
      EXPECT_EQ(packed.opaque[2], 2048u);
      EXPECT_EQ(packed.opaque[3],
                desc->colorspace == UTIL_FORMAT_COLORSPACE_SRGB ? 255u : 4095u);
   }
}

TEST(Border, FormatChannelOrder)
{
   /* Distinct, exactly representable UNORM4 values distinguish a four-cycle
    * from its inverse. Vulkan B4G4R4A4_PACK16 is pipe A4R4G4B4 (low bits first).
    */
   const uint32_t rgba[] = {
      fui(1.0f / 15.0f), fui(4.0f / 15.0f), fui(9.0f / 15.0f), fui(14.0f / 15.0f),
   };
   const struct {
      enum pipe_format format;
      uint32_t memory_channels[4];
   } cases[] = {
      {PIPE_FORMAT_R4G4B4A4_UNORM, {1, 4, 9, 14}},
      {PIPE_FORMAT_B4G4R4A4_UNORM, {9, 4, 1, 14}},
      {PIPE_FORMAT_A4B4G4R4_UNORM, {14, 9, 4, 1}},
      {PIPE_FORMAT_A4R4G4B4_UNORM, {14, 1, 4, 9}},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.format);
      struct agx_border_packed packed;
      agx_pack_border(&packed, rgba, c.format);
      EXPECT_EQ(packed.opaque[0], c.memory_channels[0]);
      EXPECT_EQ(packed.opaque[1], c.memory_channels[1]);
      EXPECT_EQ(packed.opaque[2], c.memory_channels[2]);
      EXPECT_EQ(packed.opaque[3], c.memory_channels[3]);
   }
}

TEST(Border, StencilReadsRed)
{
   /* Vulkan passes a stencil border value in R; the S8 swizzle is _X__. */
   const uint32_t rgba[] = {173, 34, 0, 1};
   const enum pipe_format formats[] = {PIPE_FORMAT_S8_UINT,
                                       PIPE_FORMAT_X24S8_UINT,
                                       PIPE_FORMAT_X32_S8X24_UINT};
   for (enum pipe_format format : formats) {
      SCOPED_TRACE(format);
      struct agx_border_packed packed;
      agx_pack_border(&packed, rgba, format);
      const struct util_format_description *desc =
         util_format_description(format);
      for (unsigned i = 0; i < 4; ++i) {
         if (desc->swizzle[i] <= PIPE_SWIZZLE_W)
            EXPECT_EQ(packed.opaque[desc->swizzle[i]], 173u);
      }
   }
}

TEST(Border, ReplicatedChannelUsesFirstComponent)
{
   const uint32_t rgba[] = {fui(0.2f), fui(0.4f), fui(0.6f), fui(0.8f)};
   struct agx_border_packed packed;
   agx_pack_border(&packed, rgba, PIPE_FORMAT_L8A8_UNORM);
   EXPECT_EQ(packed.opaque[0], 51u);
   EXPECT_EQ(packed.opaque[1], 204u);
}
