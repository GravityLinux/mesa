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

TEST(Apple9InlineResolve, Path2ACompilesAcrossFormatsAndOps)
{
   const struct {
      enum pipe_format fmt;
      uint8_t op;
      uint8_t samples;
      bool layered;
   } cases[] = {
      {PIPE_FORMAT_R8G8B8A8_UNORM, AGX_APPLE9_RESOLVE_AVERAGE, 4, false},
      {PIPE_FORMAT_R8G8B8A8_SRGB, AGX_APPLE9_RESOLVE_AVERAGE, 4, false},
      {PIPE_FORMAT_B8G8R8A8_SRGB, AGX_APPLE9_RESOLVE_AVERAGE, 2, true},
      {PIPE_FORMAT_R16G16B16A16_FLOAT, AGX_APPLE9_RESOLVE_MIN, 4, false},
      {PIPE_FORMAT_R32_FLOAT, AGX_APPLE9_RESOLVE_MAX, 4, true},
      {PIPE_FORMAT_R16_SINT, AGX_APPLE9_RESOLVE_SAMPLE_ZERO, 4, false},
      {PIPE_FORMAT_R8G8B8A8_UINT, AGX_APPLE9_RESOLVE_SAMPLE_ZERO, 2, false},
   };

   for (const auto &c : cases) {
      struct agx_apple9_inline_resolve_key key;
      memset(&key, 0, sizeof(key));
      key.count = 1;
      key.samples = c.samples;
      key.layered = c.layered;
      key.formats[0] = c.fmt;
      key.ops[0] = c.op;
      key.image_write_mask = 0x1;

      nir_shader *nir = agx_nir_apple9_inline_resolve(&agx_nir_options, &key);
      ASSERT_NE(nir, nullptr);
      nir_validate_shader(nir, "inline resolve 2A");
      EXPECT_TRUE(nir_has_intrinsic(nir, nir_intrinsic_load_local_pixel_agx));
      EXPECT_TRUE(nir_has_intrinsic(nir, nir_intrinsic_image_store_apple9_agx));
      EXPECT_FALSE(nir_has_intrinsic(nir, nir_intrinsic_store_local_pixel_agx));

      struct agx_apple9_blend blend[1] = {{.format = c.fmt, .samples = c.samples}};
      struct agx_shader_part part = {};
      const char *reason = NULL;
      EXPECT_TRUE(agx_compile_apple9_fragment_mrt(nir, NULL, blend, 1, &part,
                                                  &reason))
         << (reason ?: "failed");
      EXPECT_TRUE(part.info.apple9_reads_tile);
      EXPECT_GT(part.info.binary_size, 0u);
      free(part.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9InlineResolve, SrgbSkipTransferFunctionSkipsLinearization)
{
   unsigned instr_count[2] = {0, 0};
   for (unsigned skip = 0; skip < 2; ++skip) {
      struct agx_apple9_inline_resolve_key key;
      memset(&key, 0, sizeof(key));
      key.count = 1;
      key.samples = 4;
      key.formats[0] = PIPE_FORMAT_R8G8B8A8_SRGB;
      key.ops[0] = AGX_APPLE9_RESOLVE_AVERAGE;
      key.image_write_mask = 0x1;
      key.srgb_skip_transfer_mask = skip ? 0x1 : 0x0;

      nir_shader *nir = agx_nir_apple9_inline_resolve(&agx_nir_options, &key);
      ASSERT_NE(nir, nullptr);
      nir_validate_shader(nir, "inline resolve srgb skip transfer");
      nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
         nir_foreach_instr(instr, block)
            instr_count[skip]++;
      }

      struct agx_apple9_blend blend[1] = {
         {.format = PIPE_FORMAT_R8G8B8A8_SRGB, .samples = 4},
      };
      struct agx_shader_part part = {};
      const char *reason = NULL;
      EXPECT_TRUE(agx_compile_apple9_fragment_mrt(nir, NULL, blend, 1, &part,
                                                  &reason))
         << (reason ?: "failed");
      EXPECT_GT(part.info.binary_size, 0u);
      free(part.binary);
      ralloc_free(nir);
   }
   /* Skipping sRGB->linear->sRGB must produce strictly fewer NIR instructions. */
   EXPECT_LT(instr_count[1], instr_count[0]);
}

TEST(Apple9InlineResolve, Path2BAndEot1xExport)
{
   struct agx_apple9_inline_resolve_key key;
   memset(&key, 0, sizeof(key));
   key.count = 2;
   key.samples = 4;
   key.layered = true;
   key.formats[0] = PIPE_FORMAT_R8G8B8A8_SRGB;
   key.formats[1] = PIPE_FORMAT_R16G16B16A16_FLOAT;
   key.ops[0] = AGX_APPLE9_RESOLVE_AVERAGE;
   key.ops[1] = AGX_APPLE9_RESOLVE_MAX;
   key.tile_write_mask = 0x1;
   key.image_write_mask = 0x2;

   nir_shader *nir = agx_nir_apple9_inline_resolve(&agx_nir_options, &key);
   ASSERT_NE(nir, nullptr);
   nir_validate_shader(nir, "inline resolve mixed 2A+2B");
   EXPECT_TRUE(nir_has_intrinsic(nir, nir_intrinsic_store_local_pixel_agx));
   EXPECT_TRUE(nir_has_intrinsic(nir, nir_intrinsic_image_store_apple9_agx));

   struct agx_apple9_blend blend[2] = {
      {.format = key.formats[0], .samples = 4},
      {.format = key.formats[1], .samples = 4},
   };
   struct agx_shader_part part = {};
   const char *reason = NULL;
   EXPECT_TRUE(agx_compile_apple9_fragment_mrt(nir, NULL, blend, 2, &part,
                                               &reason))
      << (reason ?: "failed");
   EXPECT_TRUE(part.info.apple9_reads_tile);
   EXPECT_GT(part.info.binary_size, 0u);
   free(part.binary);
   ralloc_free(nir);

   /* Verify EOT with resolve_1x_mask emits 2D block store for RT0 and MS for RT1. */
   struct agx_apple9_tilebuffer_key eot_key;
   memset(&eot_key, 0, sizeof(eot_key));
   eot_key.count = 2;
   eot_key.samples = 4;
   eot_key.store = true;
   eot_key.layered = true;
   eot_key.mask = 0x3;
   eot_key.resolve_1x_mask = 0x1;
   eot_key.formats[0] = PIPE_FORMAT_R8G8B8A8_SRGB;
   eot_key.formats[1] = PIPE_FORMAT_R16G16B16A16_FLOAT;

   nir_shader *eot = agx_nir_apple9_tilebuffer(&agx_nir_options, &eot_key);
   ASSERT_NE(eot, nullptr);
   nir_validate_shader(eot, "eot resolve_1x_mask");

   unsigned seen_2d = 0, seen_ms = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(eot)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_image_store_block_agx)
            continue;
         if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_2D)
            seen_2d++;
         else if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS)
            seen_ms++;
      }
   }
   EXPECT_EQ(seen_2d, 1u);
   EXPECT_EQ(seen_ms, 1u);

   memset(&part, 0, sizeof(part));
   EXPECT_TRUE(agx_compile_apple9_fragment_mrt(eot, NULL, blend, 2, &part,
                                               &reason))
      << (reason ?: "failed");
   EXPECT_GT(part.info.binary_size, 0u);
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

      nir_shader *bg = agx_nir_apple9_tilebuffer(&agx_nir_options, &bg_key);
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
