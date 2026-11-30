/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_hw.h"
#include "agx_apple9.h"
#include "gravity/layout/layout.h"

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
      ASSERT_TRUE(agx_apple9_pack_texture(words, AGX_CHIP_G16G, &tex));
      uint64_t address_word = words[2] | (uint64_t(words[3]) << 32);
      EXPECT_EQ((address_word & ((UINT64_C(1) << 44) - 1)) << 4,
                tex.address);
      EXPECT_EQ((address_word >> 44) & 3, 3u);
      EXPECT_EQ(address_word >> 46, (tex.linear_stride_B - 16) >> 4);
   }
   uint32_t words[AGX_APPLE9_TEXTURE_TABLE_STRIDE / 4];
   tex.address = UINT64_C(1) << 48;
   EXPECT_FALSE(agx_apple9_pack_texture(words, AGX_CHIP_G16G, &tex));
   tex.address = (UINT64_C(1) << 40) | 1;
   EXPECT_FALSE(agx_apple9_pack_texture(words, AGX_CHIP_G16G, &tex));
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
      ASSERT_TRUE(agx_apple9_pack_texture(words, AGX_CHIP_G16G, &tex));
      EXPECT_EQ((words[1] >> 46) & 0x7ff, depth - 1);
   }
   for (unsigned depth : {2049u, 4095u, 4096u, 8192u, 16384u}) {
      tex.depth = depth;
      EXPECT_FALSE(agx_apple9_pack_texture(words, AGX_CHIP_G16G, &tex));
   }
   /* Array counts use a different hardware field; retain their range. */
   tex.dimension = AGX_TEXTURE_DIMENSION_2D_ARRAY;
   tex.depth = 16384;
   EXPECT_TRUE(agx_apple9_pack_texture(words, AGX_CHIP_G16G, &tex));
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
   ASSERT_TRUE(agx_apple9_pack_texture(words, AGX_CHIP_G16G, &tex));
   const uint32_t reference[8] = {
      0x09688842, 0x00002001, 0x00001800, 0x00000010, 0, 0, 0, 0,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(words); ++i)
      EXPECT_EQ(words[i], reference[i]) << "word " << i;
}

TEST(Apple10Texture, G17GGoldenVectors)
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
   tex.samples = 1;
   tex.address = UINT64_C(0x10000018000);

   uint32_t words[AGX_APPLE9_TEXTURE_TABLE_STRIDE / sizeof(uint32_t)];
   ASSERT_TRUE(agx_apple9_pack_texture(words, AGX_CHIP_G17G, &tex));
   EXPECT_EQ(words[0], 0x09688842u);
   EXPECT_EQ(words[1], 1u | (8u << 11));

   /* 40x24 linear with 160-byte stride. */
   tex.width = 40;
   tex.height = 24;
   tex.linear_stride_B = 160;
   ASSERT_TRUE(agx_apple9_pack_texture(words, AGX_CHIP_G17G, &tex));
   EXPECT_EQ(words[0] >> 28, 7u);
   EXPECT_EQ(words[1], 0x0000b802u);
   EXPECT_EQ(words[3], 0x00024010u);

   /* 64x64 compressed twiddled, mipmapped, and 4x MSAA flag shifts. */
   tex.layout = AGX_LAYOUT_TWIDDLED;
   tex.width = tex.height = 64;
   tex.linear_stride_B = 0;
   tex.compressed = true;
   tex.acceleration_buffer = UINT64_C(0x10000084000);
   ASSERT_TRUE(agx_apple9_pack_texture(words, AGX_CHIP_G17G, &tex));
   EXPECT_EQ(words[0] >> 28, 0xfu);
   EXPECT_EQ(words[1], 0x2001f803u);

   tex.unk_mipmapped = true;
   ASSERT_TRUE(agx_apple9_pack_texture(words, AGX_CHIP_G17G, &tex));
   EXPECT_EQ(words[1], 0x3001f803u);

   tex.unk_mipmapped = false;
   tex.dimension = AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED;
   tex.samples = 4;
   ASSERT_TRUE(agx_apple9_pack_texture(words, AGX_CHIP_G17G, &tex));
   EXPECT_EQ(words[1], 0x2401f803u);

   /* Apple9 G16G layout stays unchanged. */
   ASSERT_TRUE(agx_apple9_pack_texture(words, AGX_CHIP_G16G, &tex));
   EXPECT_EQ(words[1], (63u >> 4) | (63u << 10) | (1u << 24) | (1u << 27));
}

TEST(Apple10PBE, G17GGoldenVectors)
{
   /* Linear 37x19: height shifts up by 1 bit on G17G; all other words match. */
   struct ail_layout linear = {};
   linear.width_px = 37;
   linear.height_px = 19;
   linear.depth_px = 1;
   linear.levels = 1;
   linear.sample_count_sa = 1;
   linear.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   linear.tiling = AIL_TILING_LINEAR;
   linear.linear_stride_B = 256;

   uint32_t m4[AGX_APPLE9_TEXTURE_TABLE_STRIDE / sizeof(uint32_t)];
   uint32_t m5[AGX_APPLE9_TEXTURE_TABLE_STRIDE / sizeof(uint32_t)];
   ASSERT_TRUE(agx_apple9_pack_pbe(m4, AGX_CHIP_G16G, linear.format, &linear,
                                   0x10000, 0, 0, 1, false,
                                   AGX_TEXTURE_DIMENSION_2D));
   ASSERT_TRUE(agx_apple9_pack_pbe(m5, AGX_CHIP_G17G, linear.format, &linear,
                                   0x10000, 0, 0, 1, false,
                                   AGX_TEXTURE_DIMENSION_2D));
   EXPECT_EQ(m4[1], 18u << 6);
   EXPECT_EQ(m5[1], 18u << 7);
   m5[1] = m4[1];
   EXPECT_EQ(memcmp(m4, m5, sizeof(m4)), 0);

   /* Twiddled uncompressed and compressed render-target PBE dimensions. */
   const struct {
      unsigned w, h;
      uint32_t m5_word1;
   } dims[] = {
      {4096, 16, 0x78fu},
      {16, 4096, 0x7ff80u},
      {64, 64, 0x1f80u},
   };
   for (const auto &d : dims) {
      struct ail_layout tw = {};
      tw.width_px = d.w;
      tw.height_px = d.h;
      tw.depth_px = 1;
      tw.levels = 1;
      tw.sample_count_sa = 1;
      tw.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      tw.tiling = AIL_TILING_GPU;
      ail_make_miptree(&tw);

      ASSERT_TRUE(agx_apple9_pack_pbe(m4, AGX_CHIP_G16G, tw.format, &tw,
                                      0x10000, 0, 0, 1, false,
                                      AGX_TEXTURE_DIMENSION_2D));
      ASSERT_TRUE(agx_apple9_pack_pbe(m5, AGX_CHIP_G17G, tw.format, &tw,
                                      0x10000, 0, 0, 1, false,
                                      AGX_TEXTURE_DIMENSION_2D));
      EXPECT_EQ(m5[1], d.m5_word1);
      EXPECT_EQ(m4[1], ((d.w - 1) >> 8) | ((d.h - 1) << 6));
      EXPECT_EQ(m4[0], m5[0]);

      tw.compressed = true;
      ail_make_miptree(&tw);
      ASSERT_TRUE(agx_apple9_pack_pbe(m5, AGX_CHIP_G17G, tw.format, &tw,
                                      0x10000, 0x80000, 0, 1, false,
                                      AGX_TEXTURE_DIMENSION_2D));
      EXPECT_EQ(m5[1], d.m5_word1 | (1u << 29));
   }
}

TEST(Apple10ZLS, PixelsPacking)
{
   EXPECT_EQ(agx_pack_cr_isp_zls_pixels(37, 19), 0x00090024u);
   EXPECT_EQ(agx_pack_cr_isp_zls_pixels_g17g(37, 19), 0x00120024u);
   EXPECT_EQ(agx_pack_cr_isp_zls_pixels_g17g(1, 1), 0u);
}
