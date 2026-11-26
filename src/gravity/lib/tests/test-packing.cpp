/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_hw.h"
#include "agx_apple9.h"

#include <gtest/gtest.h>

const struct {
   float f;
   uint16_t encoded;
   bool inexact;
} lod_cases[] = {
   /* Lower bound clamp */
   {-INFINITY, 0x00, true},
   {-0.1, 0x00, true},
   {-0.0, 0x00, true},

   /* Exact bounds */
   {0.0, 0x00},
   {14.0, 0x380},

   /* Upper bound clamp */
   {14.1, 0x380, true},
   {18.1, 0x380, true},
   {INFINITY, 0x380, true},
};

TEST(LODClamp, Encode)
{
   for (unsigned i = 0; i < ARRAY_SIZE(lod_cases); ++i)
      ASSERT_EQ(agx_pack_lod(lod_cases[i].f), lod_cases[i].encoded);
}

TEST(LODClamp, Decode)
{
   for (unsigned i = 0; i < ARRAY_SIZE(lod_cases); ++i) {
      if (lod_cases[i].inexact)
         continue;

      ASSERT_EQ(agx_unpack_lod(lod_cases[i].encoded), lod_cases[i].f);
   }
}

/* Apple9 keeps VA[47:4] below the sRGB and stride fields. Exercise each of
 * the eight high address bits.
 */
TEST(Apple9Texture, FullAddressDoesNotOverlapFlagsOrStride)
{
   struct agx_apple9_texture_desc tex = {};
   tex.dimension = AGX_TEXTURE_DIMENSION_2D;
   tex.layout = AGX_LAYOUT_LINEAR;
   tex.width = 1024;
   tex.height = 3;
   tex.depth = 1;
   tex.linear_stride_B = 4096;
   tex.srgb = true;
   tex.srgb_2_channel = true;

   for (unsigned bit = 40; bit < 48; ++bit) {
      tex.address = (UINT64_C(1) << bit) | 0x12345670;
      uint32_t words[AGX_APPLE9_TEXTURE_TABLE_STRIDE / 4] = {};
      ASSERT_TRUE(agx_apple9_pack_texture(words, &tex));
      uint64_t address_word = words[2] | (uint64_t(words[3]) << 32);
      EXPECT_EQ((address_word & ((UINT64_C(1) << 44) - 1)) << 4,
                tex.address);
      EXPECT_EQ((address_word >> 44) & 3, 3u);
      EXPECT_EQ(address_word >> 46, (tex.linear_stride_B - 16) >> 4);
   }
   uint32_t words[AGX_APPLE9_TEXTURE_TABLE_STRIDE / 4];
   tex.address = UINT64_C(1) << 48;
   EXPECT_FALSE(agx_apple9_pack_texture(words, &tex));
   tex.address = (UINT64_C(1) << 40) | 1;
   EXPECT_FALSE(agx_apple9_pack_texture(words, &tex));
}

TEST(Apple9Texture, ThreeDimensionalDepthHasElevenBits)
{
   struct agx_apple9_texture_desc tex = {};
   tex.dimension = AGX_TEXTURE_DIMENSION_3D;
   tex.layout = AGX_LAYOUT_TWIDDLED;
   tex.width = tex.height = 2;
   tex.address = UINT64_C(0x2fff000000);
   uint64_t words[AGX_APPLE9_TEXTURE_TABLE_STRIDE / 8];
   for (unsigned depth : {1u, 192u, 2047u, 2048u}) {
      tex.depth = depth;
      ASSERT_TRUE(agx_apple9_pack_texture(words, &tex));
      EXPECT_EQ((words[1] >> 46) & 0x7ff, depth - 1);
   }
   for (unsigned depth : {2049u, 4095u, 4096u, 8192u, 16384u}) {
      tex.depth = depth;
      EXPECT_FALSE(agx_apple9_pack_texture(words, &tex));
   }
   /* Array counts use a different hardware field; retain their range. */
   tex.dimension = AGX_TEXTURE_DIMENSION_2D_ARRAY;
   tex.depth = 16384;
   EXPECT_TRUE(agx_apple9_pack_texture(words, &tex));
}

TEST(Apple9Texture, LinearR32fWithHighAddress)
{
   struct agx_apple9_texture_desc tex = {};
   tex.dimension = AGX_TEXTURE_DIMENSION_2D;
   tex.layout = AGX_LAYOUT_LINEAR;
   tex.channels = AGX_CHANNELS_R32;
   tex.type = AGX_TEXTURE_TYPE_FLOAT;
   tex.swizzle[0] = AGX_CHANNEL_R;
   tex.swizzle[1] = tex.swizzle[2] = AGX_CHANNEL_0;
   tex.swizzle[3] = AGX_CHANNEL_1;
   tex.width = 17;
   tex.height = 9;
   tex.depth = 1;
   tex.address = UINT64_C(0x10000018000);
   uint32_t words[8];
   ASSERT_TRUE(agx_apple9_pack_texture(words, &tex));
   const uint32_t reference[8] = {
      0x09688842, 0x00002001, 0x00001800, 0x00000010, 0, 0, 0, 0,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(words); ++i)
      EXPECT_EQ(words[i], reference[i]) << "word " << i;
}
