/*
 * Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "compiler/nir/nir.h"
#include "gravity/compiler/agx_compile_apple9.h"
#include "gravity/compiler/agx_nir.h"
#include "gravity/lib/agx_nir_apple9_tilebuffer.h"

static bool
nir_has_intrinsic(nir_shader *nir, nir_intrinsic_op op)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == op)
            return true;
      }
   }
   return false;
}

static unsigned
count_block_store_mode(const struct agx_shader_part *part, uint16_t mode,
                       uint16_t slot_mask)
{
   const auto *code = static_cast<const uint8_t *>(part->binary);
   unsigned found = 0;
   static const uint8_t blk_b7[6] = {0x80, 0x90, 0xa0, 0xb0, 0xd0, 0xe0};
   for (unsigned i = 0; i + 18 <= part->info.binary_size; ++i) {
      if (code[i] == 0x57 && (code[i + 1] & 0x0f) == 0x00 &&
          (code[i + 2] & 0xfc) == 0x54 &&
          code[i + 8] == (mode & 0xff) &&
          (code[i + 9] & 0x0f) == (mode >> 8) &&
          code[i + 12] == 0x07 && (code[i + 13] & 0x0f) == 0x02) {
         unsigned blk_slot = 0;
         for (unsigned s = 0; s < 6; ++s) {
            if (code[i + 7] == blk_b7[s]) {
               blk_slot = s + 1;
               break;
            }
         }
         unsigned fence_mask = ((code[i + 13] >> 4) & 0xfu) |
                               ((code[i + 14] & 0x3u) << 4);
         if (!blk_slot || !(fence_mask & (1u << (blk_slot - 1))))
            continue;
         unsigned slot = code[i + 5] >> 4;
         if (!slot_mask || (slot_mask & (1u << slot)))
            ++found;
      }
   }
   return found;
}

TEST(Apple9HwEotResolve, AverageAndSampleZeroEmit1xBlockStoreModes)
{
   const struct {
      enum pipe_format fmt;
      uint8_t samples;
      bool layered;
      bool sample0;
      uint16_t expected_mode;
   } cases[] = {
      {PIPE_FORMAT_R8G8B8A8_UNORM, 4, false, false, 0x5a8},
      {PIPE_FORMAT_R8G8B8A8_SRGB, 4, true, false, 0x528},
      {PIPE_FORMAT_R16G16B16A16_FLOAT, 2, false, false, 0x5a8},
      {PIPE_FORMAT_R8G8B8A8_UNORM, 4, false, true, 0x5e8},
      {PIPE_FORMAT_R32_FLOAT, 4, true, true, 0x568},
      {PIPE_FORMAT_R32G32B32A32_UINT, 2, false, true, 0x5e8},
   };

   for (const auto &c : cases) {
      struct agx_apple9_tilebuffer_key key;
      memset(&key, 0, sizeof(key));
      key.count = 1;
      key.samples = c.samples;
      key.store = true;
      key.layered = c.layered;
      key.mask = 0;
      key.resolve_1x_mask = 0x1;
      key.resolve_sample0_mask = c.sample0 ? 0x1 : 0x0;
      key.formats[0] = c.fmt;

      nir_shader *eot = agx_nir_apple9_tilebuffer(&apple9_nir_options, &key);
      ASSERT_NE(eot, nullptr);
      nir_validate_shader(eot, "hw eot msaa resolve");
      EXPECT_EQ(eot->info.num_images, 16u);

      struct agx_apple9_blend blend[1] = {{.format = c.fmt, .samples = c.samples}};
      struct agx_shader_part part = {};
      const char *reason = NULL;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(eot, NULL, blend, 1, &part,
                                                  &reason))
         << (reason ?: "failed");
      EXPECT_EQ(part.info.apple9_image_mask, 1u << 8);
      EXPECT_EQ(count_block_store_mode(&part, c.expected_mode, 1u << 0), 1u);
      free(part.binary);
      ralloc_free(eot);
   }
}

TEST(Apple9HwEotResolve, DualExportStoreAndResolveBindsRtAndRtPlus8)
{
   for (bool layered : {false, true}) {
      struct agx_apple9_tilebuffer_key key;
      memset(&key, 0, sizeof(key));
      key.count = 2;
      key.samples = 4;
      key.store = true;
      key.layered = layered;
      key.mask = 0x3;
      key.resolve_1x_mask = 0x3;
      key.resolve_sample0_mask = 0x2;
      key.formats[0] = PIPE_FORMAT_R8G8B8A8_SRGB;
      key.formats[1] = PIPE_FORMAT_R32_UINT;

      nir_shader *eot = agx_nir_apple9_tilebuffer(&apple9_nir_options, &key);
      ASSERT_NE(eot, nullptr);
      nir_validate_shader(eot, "hw eot dual store+resolve");
      EXPECT_EQ(eot->info.num_images, 16u);

      struct agx_apple9_blend blend[2] = {
         {.format = key.formats[0], .samples = 4},
         {.format = key.formats[1], .samples = 4},
      };
      struct agx_shader_part part = {};
      const char *reason = NULL;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(eot, NULL, blend, 2, &part,
                                                  &reason))
         << (reason ?: "failed");
      /* Bindings 0, 1 (MSAA stores) -> slots 0, 1; bindings 8, 9 (1x resolves)
       * -> slots 2, 3. */
      EXPECT_EQ(part.info.apple9_image_mask,
                (1u << 0) | (1u << 1) | (1u << 8) | (1u << 9));
      EXPECT_EQ(count_block_store_mode(&part, layered ? 0x028 : 0x228,
                                       (1u << 0) | (1u << 1)),
                2u);
      EXPECT_EQ(count_block_store_mode(&part, layered ? 0x528 : 0x5a8, 1u << 2),
                1u);
      EXPECT_EQ(count_block_store_mode(&part, layered ? 0x568 : 0x5e8, 1u << 3),
                1u);
      free(part.binary);
      ralloc_free(eot);
   }
}

TEST(Apple9HwEotResolve, EightRtDualExportUsesAllSixteenSlots)
{
   struct agx_apple9_tilebuffer_key key;
   memset(&key, 0, sizeof(key));
   key.count = 8;
   key.samples = 4;
   key.store = true;
   key.mask = 0xff;
   key.resolve_1x_mask = 0xff;
   key.resolve_sample0_mask = 0xaa;
   struct agx_apple9_blend blend[8] = {};
   for (unsigned rt = 0; rt < 8; ++rt) {
      key.formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
      blend[rt] = {.format = key.formats[rt], .samples = 4};
   }

   nir_shader *eot = agx_nir_apple9_tilebuffer(&apple9_nir_options, &key);
   ASSERT_NE(eot, nullptr);
   nir_validate_shader(eot, "hw eot 8-rt 16-slot dual export");
   EXPECT_EQ(eot->info.num_images, 16u);

   struct agx_shader_part part = {};
   const char *reason = NULL;
   ASSERT_TRUE(agx_compile_apple9_fragment_mrt(eot, NULL, blend, 8, &part,
                                               &reason))
      << (reason ?: "failed");
   EXPECT_EQ(part.info.apple9_image_mask, 0xffffu);
   /* Slots 0..7 are MSAA stores (0x228); slots 8..15 alternate AVERAGE (0x5a8)
    * on even slots and SAMPLE_ZERO (0x5e8) on odd slots. */
   EXPECT_EQ(count_block_store_mode(&part, 0x228, 0x00ffu), 8u);
   EXPECT_EQ(count_block_store_mode(&part, 0x5a8, 0x5500u), 4u);
   EXPECT_EQ(count_block_store_mode(&part, 0x5e8, 0xaa00u), 4u);
   free(part.binary);
   ralloc_free(eot);
}

TEST(Apple9Tilebuffer, MsaaBackgroundMasksBySampleMaskIn)
{
   for (unsigned clear_mask : {0u, 1u}) {
      struct agx_apple9_tilebuffer_key bg_key;
      memset(&bg_key, 0, sizeof(bg_key));
      bg_key.count = 1;
      bg_key.samples = 4;
      bg_key.store = false;
      bg_key.mask = 0x1;
      bg_key.clear_mask = clear_mask;
      bg_key.formats[0] = PIPE_FORMAT_R8G8B8A8_UNORM;

      nir_shader *bg = agx_nir_apple9_tilebuffer(&apple9_nir_options, &bg_key);
      ASSERT_NE(bg, nullptr);
      nir_validate_shader(bg, "msaa bg coverage mask");
      EXPECT_TRUE(nir_has_intrinsic(bg, nir_intrinsic_load_sample_mask_in));

      struct agx_apple9_blend blend[1] = {
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .samples = 4},
      };
      struct agx_shader_part part = {};
      const char *reason = NULL;
      EXPECT_TRUE(agx_compile_apple9_fragment_mrt(bg, NULL, blend, 1, &part,
                                                  &reason))
         << (reason ?: "failed");
      EXPECT_GT(part.info.binary_size, 0u);
      free(part.binary);
      ralloc_free(bg);
   }
}

TEST(Apple9Tilebuffer, SrgbClearUsesHardwarePackWithoutLogExp)
{
   for (enum pipe_format fmt :
        {PIPE_FORMAT_R8G8B8A8_SRGB, PIPE_FORMAT_B8G8R8A8_SRGB,
         PIPE_FORMAT_R8G8B8X8_SRGB, PIPE_FORMAT_B8G8R8X8_SRGB,
         PIPE_FORMAT_R8_SRGB, PIPE_FORMAT_R8G8_SRGB}) {
      struct agx_apple9_tilebuffer_key bg_key;
      memset(&bg_key, 0, sizeof(bg_key));
      bg_key.count = 1;
      bg_key.samples = 1;
      bg_key.store = false;
      bg_key.mask = 0x1;
      bg_key.clear_mask = 0x1;
      bg_key.formats[0] = fmt;

      nir_shader *bg = agx_nir_apple9_tilebuffer(&apple9_nir_options, &bg_key);
      ASSERT_NE(bg, nullptr);
      nir_validate_shader(bg, "srgb hw clear");
      EXPECT_TRUE(nir_has_intrinsic(bg, nir_intrinsic_pack_format_agx));

      struct agx_apple9_blend blend[1] = {{.format = fmt, .samples = 1}};
      struct agx_shader_part part = {};
      const char *reason = NULL;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt(bg, NULL, blend, 1, &part,
                                                  &reason))
         << (reason ?: "failed");
      ASSERT_GT(part.info.apple9_preamble_size, 0u);
      const auto *code = static_cast<const uint8_t *>(part.binary);
      const auto *pre = code + part.info.apple9_preamble_offset;
      unsigned main_pack = 0, pre_pack_22 = 0, pre_pack_a2 = 0, log_exp = 0;
      for (unsigned i = 0; i + 10 <= part.info.main_size; i += 2) {
         if (code[i] == 0x97 && (code[i + 1] & 0x0fu) == 0x04u &&
             (code[i + 2] & 0xfcu) == 0x54u)
            ++main_pack;
      }
      for (unsigned i = 0; i + 10 <= part.info.apple9_preamble_size; i += 2) {
         if (pre[i] == 0x97 && (pre[i + 1] & 0x0fu) == 0x04u &&
             (pre[i + 2] & 0xfcu) == 0x54u && pre[i + 8] == 0x44u) {
            pre_pack_22 += (pre[i + 9] == 0x22u);
            pre_pack_a2 += (pre[i + 9] == 0xa2u);
         }
      }
      for (unsigned i = 0; i + 10 <= part.info.binary_size; i += 2) {
         if ((code[i] == 0x2fu || code[i] == 0xafu) &&
             (code[i + 1] & 0x0fu) == 0x02u &&
             (code[i + 2] & 0xfcu) == 0x54u)
            ++log_exp;
      }
      EXPECT_EQ(main_pack, 0u);
      EXPECT_EQ(pre_pack_22, 1u);
      EXPECT_EQ(pre_pack_a2, 1u);
      EXPECT_EQ(log_exp, 0u);
      free(part.binary);
      ralloc_free(bg);
   }
}
