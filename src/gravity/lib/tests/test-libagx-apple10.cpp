/*
 * Copyright 2026 Niklas Sheth
 * SPDX-License-Identifier: MIT
 */

#include "gravity/compiler/agx_compile_apple9.h"
#include "compiler/glsl_types.h"
#include "agx_libagx.h"

#include <gtest/gtest.h>

/* Every libagx precompiled compute kernel must compile cleanly for Apple10
 * (G17G) with zero failures and pass RA validation. */
extern "C" {
unsigned test_libagx_num_programs(void);
bool test_libagx_expected_to_fail(unsigned program);
}

class LibagxApple10 : public testing::TestWithParam<unsigned> {
 protected:
   static void SetUpTestSuite() { glsl_type_singleton_init_or_ref(); }
   static void TearDownTestSuite() { glsl_type_singleton_decref(); }
};

TEST_P(LibagxApple10, Compiles)
{
   unsigned program = GetParam();
   nir_shader *nir = agx_apple9_libagx_nir(program, NULL);
   ASSERT_EQ(nir->info.stage, MESA_SHADER_COMPUTE);

   struct agx_shader_part part = {};
   struct agx_apple9_compute_profile profile = {};
   const char *reason = NULL;
   bool ok = agx_compile_apple9_tiny_arch(nir, AGX_ARCH_APPLE10, &part,
                                          &profile, &reason);

   if (test_libagx_expected_to_fail(program)) {
      EXPECT_FALSE(ok) << "program " << program << " ("
                       << (nir->info.name ? nir->info.name : "unnamed")
                       << ") now compiles; update expected_to_fail";
   } else {
      EXPECT_TRUE(ok) << "program " << program << " ("
                      << (nir->info.name ? nir->info.name : "unnamed")
                      << "): " << (reason ? reason : "unknown reason");
      EXPECT_GT(part.info.binary_size, 0u);
   }

   free(part.binary);
   ralloc_free(nir);
}

INSTANTIATE_TEST_SUITE_P(All, LibagxApple10,
                         testing::Range(0u, test_libagx_num_programs()));
