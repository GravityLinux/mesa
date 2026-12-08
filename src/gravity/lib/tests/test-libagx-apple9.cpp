/*
 * Copyright 2026 Niklas Sheth
 * SPDX-License-Identifier: MIT
 */

#include "gravity/compiler/agx_compile_apple9.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_serialize.h"
#include "agx_libagx.h"
#include "agx_apple9.h"
#include <array>

#include <gtest/gtest.h>

/* Every libagx program a driver can dispatch on Apple9 must compile with the
 * Apple9 compute compiler, or the driver aborts the first time it is used.
 */
extern "C" {
unsigned test_libagx_num_programs(void);
bool test_libagx_expected_to_fail(unsigned program);
unsigned test_libagx_fast_clear_4x(void);
unsigned test_libagx_decompress(void);
}

class LibagxApple9 : public testing::TestWithParam<unsigned> {
 protected:
   static void SetUpTestSuite() { glsl_type_singleton_init_or_ref(); }
   static void TearDownTestSuite() { glsl_type_singleton_decref(); }
};

TEST_P(LibagxApple9, Compiles)
{
   unsigned program = GetParam();
   nir_shader *nir = agx_apple9_libagx_nir(program, NULL);
   ASSERT_EQ(nir->info.stage, MESA_SHADER_COMPUTE);
   if (program == test_libagx_fast_clear_4x()) {
      EXPECT_EQ(nir->info.workgroup_size[0], 32u);
      EXPECT_EQ(nir->info.workgroup_size[1], 1u);
      EXPECT_EQ(nir->info.workgroup_size[2], 1u);
      EXPECT_EQ(nir->info.shared_size, 0u);
      EXPECT_EQ(nir->scratch_size, 0u);
   }
   struct agx_shader_part part = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = NULL;
   bool ok = agx_compile_apple9_tiny(nir, &part, &profile, &reason);

   if (test_libagx_expected_to_fail(program))
      EXPECT_FALSE(ok) << "now compiles; remove it from expected_to_fail";
   else
      EXPECT_TRUE(ok) << (reason ? reason : "unknown reason");

   free(part.binary);
   ralloc_free(nir);
}

INSTANTIATE_TEST_SUITE_P(All, LibagxApple9,
                         testing::Range(0u, test_libagx_num_programs()));

class LibagxBlob : public testing::Test {
 protected:
   static void SetUpTestSuite() { glsl_type_singleton_init_or_ref(); }
   static void TearDownTestSuite() { glsl_type_singleton_decref(); }
};

TEST_F(LibagxBlob, RejectsOldToolBeforeFunctionDecode)
{
   /* The unversioned tool wrote workgroup_size[0] at the start instead. */
   agx_apple9_libagx_metadata stale = {};
   stale.format = 32;
   EXPECT_DEATH(agx_apple9_libagx_deserialize(&stale, sizeof(stale), NULL),
                "incompatible kernel blob format; rebuild gravity_clc");
}

TEST_F(LibagxBlob, RejectsTruncatedMetadata)
{
   uint32_t format = AGX_APPLE9_LIBAGX_FORMAT;
   EXPECT_DEATH(agx_apple9_libagx_deserialize(&format, sizeof(format), NULL),
                "truncated kernel metadata; rebuild gravity_clc");
}

TEST_F(LibagxBlob, RejectsTrailingFunctionData)
{
   nir_shader *nir = agx_apple9_libagx_nir(test_libagx_fast_clear_4x(), NULL);
   agx_apple9_libagx_metadata metadata = {};
   metadata.format = AGX_APPLE9_LIBAGX_FORMAT;
   struct blob serialized;
   blob_init(&serialized);
   blob_write_bytes(&serialized, &metadata, sizeof(metadata));
   nir_serialize_function(&serialized,
                          nir_shader_get_entrypoint(nir)->function);
   blob_write_uint32(&serialized, 0xbad);
   EXPECT_DEATH(agx_apple9_libagx_deserialize(serialized.data, serialized.size,
                                           NULL),
                "invalid kernel function stream; rebuild gravity_clc");
   blob_finish(&serialized);
   ralloc_free(nir);
}

TEST_F(LibagxBlob, DecompressDrainsImageWritesBeforeMetadataStore)
{
   nir_shader *nir = agx_apple9_libagx_nir(test_libagx_decompress(), NULL);
   ASSERT_NE(nir, nullptr);

   /* Verify NIR ordering: image_store_apple9_agx -> fence_image_write_apple9_agx
    * -> workgroup barrier -> metadata store_global. */
   bool saw_img_store = false;
   bool saw_fence_after_store = false;
   bool saw_barrier_after_fence = false;
   bool saw_meta_store_after_barrier = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_image_store_apple9_agx) {
            saw_img_store = true;
         } else if (intr->intrinsic ==
                    nir_intrinsic_fence_image_write_apple9_agx) {
            if (saw_img_store)
               saw_fence_after_store = true;
         } else if (intr->intrinsic == nir_intrinsic_barrier) {
            if (saw_fence_after_store &&
                nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP)
               saw_barrier_after_fence = true;
         } else if (intr->intrinsic == nir_intrinsic_store_global) {
            if (saw_barrier_after_fence)
               saw_meta_store_after_barrier = true;
         }
      }
   }
   EXPECT_TRUE(saw_img_store);
   EXPECT_TRUE(saw_fence_after_store);
   EXPECT_TRUE(saw_barrier_after_fence);
   EXPECT_TRUE(saw_meta_store_after_barrier);

   /* Verify compiled Apple9 machine code emits FENCE_IMAGE_WRITE (0x50 0x06)
    * with a non-zero scoreboard wait_mask followed by WORKGROUP_BARRIER_NONE
    * (0x41 0x09). */
   struct agx_shader_part part = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = NULL;
   ASSERT_TRUE(agx_compile_apple9_tiny(nir, &part, &profile, &reason))
      << (reason ? reason : "unknown reason");

   const uint8_t *code = static_cast<const uint8_t *>(part.binary);
   int fence_pos = -1;
   uint8_t fence_wait_mask = 0;
   int wgbar_pos = -1;
   for (unsigned off = 0; off + 6 <= part.info.binary_size; off += 2) {
      if (code[off] == 0x07 && (code[off + 1] & 0x0fu) == 0x04 &&
          (code[off + 2] & 0xfcu) == 0x54 && code[off + 5] == 0x00) {
         if (code[off + 3] == 0x50 && code[off + 4] == 0x06) {
            fence_pos = static_cast<int>(off);
            fence_wait_mask = ((code[off + 1] >> 4) & 0x0fu) |
                              ((code[off + 2] & 0x03u) << 4);
         } else if (code[off + 3] == 0x41 && code[off + 4] == 0x09) {
            wgbar_pos = static_cast<int>(off);
         }
      }
   }
   EXPECT_GE(fence_pos, 0);
   EXPECT_NE(fence_wait_mask, 0u);
   EXPECT_GT(wgbar_pos, fence_pos);

   free(part.binary);
   ralloc_free(nir);
}

/* Guard both ends: these sizes are also the command allocator reservation. */
TEST(Apple9Dispatch, PacketFootprints)
{
   agx_apple9_compute_profile profile = {};
   profile.abi = AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS;
   profile.local_size[0] = profile.local_size[1] = profile.local_size[2] = 1;
   profile.resource_binding_count = 1;
   profile.resource_kind[0] = AGX_APPLE9_COMPUTE_RESOURCE_SSBO;
   profile.resource_write_mask = 1;
   const uint32_t global[] = {3, 5, 7};
   const uint32_t local[] = {1, 1, 1};
   const unsigned sizes[] = {AGX_APPLE9_COMPUTE_CDM_RECORD_SIZE,
      AGX_APPLE9_COMPUTE_INDIRECT_CDM_RECORD_SIZE,
      AGX_APPLE9_COMPUTE_INDIRECT_LOCAL_CDM_RECORD_SIZE};
   for (unsigned mode = 0; mode < 3; ++mode) {
      std::array<uint8_t, 76> out;
      out.fill(0xa5);
      bool ok = mode == 0
         ? agx_apple9_emit_direct_dispatch(out.data() + 16, 0x10000010000ull,
                                          global, local, &profile, true)
         : agx_apple9_emit_indirect_dispatch(out.data() + 16, 0x10000010000ull,
                                            0x200000000ull, local, mode == 2,
                                            &profile, true);
      ASSERT_TRUE(ok);
      for (unsigned i = 0; i < 16; ++i)
         EXPECT_EQ(out[i], 0xa5);
      for (unsigned i = 16 + sizes[mode]; i < out.size(); ++i)
         EXPECT_EQ(out[i], 0xa5);
      uint32_t tail;
      memcpy(&tail, out.data() + 16 + sizes[mode] - 4, sizeof(tail));
      EXPECT_EQ(tail, 0x600fffffu);
   }
}

/* Consecutive draws with the same compiled stages reuse launches and the
 * coefficient table; a stage without a program id never does (hk once left
 * every id at zero, which silently disabled the reuse). */
TEST(Apple9DrawReuse, StablePairReusesLaunchesAndCoefficients)
{
   agx_apple9_uniform_draw a = {}, b = {};
   for (unsigned s = 0; s < 2; ++s) {
      a.program_id[s] = b.program_id[s] = 7 + s;
      a.code[s] = b.code[s] = 0x10000100000ull + s * 0x1000;
      a.texture_table[s] = b.texture_table[s] = 0x10000000000ull;
      a.sampler_table[s] = b.sampler_table[s] = 0x10000000000ull;
   }
   a.vertex_table = b.vertex_table = 0x1000;
   a.fragment_table = b.fragment_table = 0x2000;
   a.samples = b.samples = 1;
   a.tile_bytes = b.tile_bytes = 4;
   a.provoking_vertex = b.provoking_vertex = 0;
   EXPECT_TRUE(agx_apple9_draw_reuses_launch(&a, &b, 0));
   EXPECT_TRUE(agx_apple9_draw_reuses_launch(&a, &b, 1));
   EXPECT_TRUE(agx_apple9_draw_reuses_coefficients(&a, &b));

   /* A changed stage table only affects that stage's launch. */
   b.vertex_table = 0x3000;
   EXPECT_FALSE(agx_apple9_draw_reuses_launch(&a, &b, 0));
   EXPECT_TRUE(agx_apple9_draw_reuses_launch(&a, &b, 1));
   EXPECT_TRUE(agx_apple9_draw_reuses_coefficients(&a, &b));
   b.vertex_table = a.vertex_table;

   /* Tile allocation and sample count only matter to the fragment launch. */
   b.tile_bytes = 8;
   EXPECT_TRUE(agx_apple9_draw_reuses_launch(&a, &b, 0));
   EXPECT_FALSE(agx_apple9_draw_reuses_launch(&a, &b, 1));
   b.tile_bytes = a.tile_bytes;

   EXPECT_FALSE(agx_apple9_draw_reuses_launch(nullptr, &b, 0));
   EXPECT_FALSE(agx_apple9_draw_reuses_coefficients(nullptr, &b));
}

TEST(Apple9DrawReuse, ZeroProgramIdNeverReuses)
{
   agx_apple9_uniform_draw a = {}, b = {};
   EXPECT_FALSE(agx_apple9_draw_reuses_launch(&a, &b, 0));
   EXPECT_FALSE(agx_apple9_draw_reuses_launch(&a, &b, 1));
   EXPECT_FALSE(agx_apple9_draw_reuses_coefficients(&a, &b));
   a.program_id[0] = b.program_id[0] = 3;
   EXPECT_TRUE(agx_apple9_draw_reuses_launch(&a, &b, 0));
   EXPECT_FALSE(agx_apple9_draw_reuses_coefficients(&a, &b));
}
