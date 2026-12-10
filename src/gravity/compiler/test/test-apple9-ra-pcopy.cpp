/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "test-apple9-helpers.h"
#include "apple9_ra_pcopy.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

struct PcopySim {
   std::array<uint32_t, AGX_APPLE9_GPR_COUNT> gpr;
   std::vector<uint32_t> mem;
   std::vector<apple9_ra_pcopy_op> ops;

   explicit PcopySim(unsigned mem_slots = 64) : mem(mem_slots)
   {
      for (unsigned r = 0; r < AGX_APPLE9_GPR_COUNT; ++r)
         gpr[r] = 0xA9000000u | r;
      for (unsigned m = 0; m < mem_slots; ++m)
         mem[m] = 0xBEEF0000u | m;
   }

   static bool emit_cb(void *ctx, const apple9_ra_pcopy_op *op)
   {
      auto *self = static_cast<PcopySim *>(ctx);
      self->ops.push_back(*op);
      switch (op->kind) {
      case APPLE9_RA_PCOPY_MOV: {
         EXPECT_FALSE(op->dst.kind == APPLE9_RA_LOC_MEM &&
                      op->src.kind == APPLE9_RA_LOC_MEM);
         EXPECT_FALSE(op->dst.kind == op->src.kind &&
                      op->dst.value == op->src.value);
         uint32_t v = op->src.kind == APPLE9_RA_LOC_GPR
                         ? self->gpr.at(op->src.value)
                         : self->mem.at(op->src.value);
         if (op->dst.kind == APPLE9_RA_LOC_GPR)
            self->gpr.at(op->dst.value) = v;
         else
            self->mem.at(op->dst.value) = v;
         return true;
      }
      case APPLE9_RA_PCOPY_MOV_IMM:
         EXPECT_EQ(op->dst.kind, APPLE9_RA_LOC_GPR);
         EXPECT_EQ(op->src.kind, APPLE9_RA_LOC_IMM);
         self->gpr.at(op->dst.value) = op->src.value;
         return true;
      case APPLE9_RA_PCOPY_SWAP:
         EXPECT_EQ(op->dst.kind, APPLE9_RA_LOC_GPR);
         EXPECT_EQ(op->src.kind, APPLE9_RA_LOC_GPR);
         EXPECT_NE(op->dst.value, op->src.value);
         std::swap(self->gpr.at(op->dst.value), self->gpr.at(op->src.value));
         return true;
      }
      return false;
   }
};

static apple9_ra_pcopy_opts
make_opts(uint64_t live_lo = 0, uint64_t live_hi = 0,
          uint8_t s0 = AGX_APPLE9_PHYS_INVALID,
          uint8_t s1 = AGX_APPLE9_PHYS_INVALID)
{
   apple9_ra_pcopy_opts opts = {};
   opts.live_gprs[0] = live_lo;
   opts.live_gprs[1] = live_hi;
   opts.scratch_gpr = s0;
   opts.scratch_gpr2 = s1;
   opts.max_temp_gpr = AGX_APPLE9_GPR_COUNT;
   return opts;
}

static apple9_ra_pcopy_opts
make_zero_free(uint8_t s0 = AGX_APPLE9_PHYS_INVALID,
               uint8_t s1 = AGX_APPLE9_PHYS_INVALID)
{
   return make_opts(~0ull, BITFIELD64_MASK(AGX_APPLE9_GPR_COUNT - 64), s0, s1);
}

static void
verify_pcopy(const std::vector<apple9_ra_copy> &copies,
             const apple9_ra_pcopy_opts &opts, unsigned mem_slots = 64,
             std::vector<apple9_ra_pcopy_op> *ops_out = nullptr)
{
   PcopySim sim(mem_slots);
   const auto init_gpr = sim.gpr;
   const auto init_mem = sim.mem;

   ASSERT_TRUE(apple9_ra_lower_parallel_copies(
      copies.data(), static_cast<unsigned>(copies.size()), &opts,
      PcopySim::emit_cb, &sim));

   std::array<bool, AGX_APPLE9_GPR_COUNT> dst_gpr = {};
   std::array<bool, AGX_APPLE9_GPR_COUNT> undef_dst_gpr = {};
   auto exp_gpr = init_gpr;
   auto exp_mem = init_mem;

   for (const auto &c : copies) {
      unsigned count = c.count ? c.count : 1;
      for (unsigned w = 0; w < count; ++w) {
         if (c.src.kind == APPLE9_RA_LOC_UNDEF) {
            if (c.dst.kind == APPLE9_RA_LOC_GPR)
               undef_dst_gpr[c.dst.value + w] = true;
            continue;
         }
         uint32_t v = c.src.kind == APPLE9_RA_LOC_GPR   ? init_gpr[c.src.value + w]
                    : c.src.kind == APPLE9_RA_LOC_MEM   ? init_mem[c.src.value + w]
                                                        : (w == 0 ? c.src.value : 0u);
         if (c.dst.kind == APPLE9_RA_LOC_GPR) {
            dst_gpr[c.dst.value + w] = true;
            exp_gpr[c.dst.value + w] = v;
         } else {
            exp_mem[c.dst.value + w] = v;
         }
      }
   }

   for (unsigned r = 0; r < AGX_APPLE9_GPR_COUNT; ++r) {
      bool live = ((opts.live_gprs[r / 64] >> (r % 64)) & 1ull) != 0;
      bool scratch = (r == opts.scratch_gpr || r == opts.scratch_gpr2);
      if (dst_gpr[r]) {
         EXPECT_EQ(sim.gpr[r], exp_gpr[r]) << "GPR r" << r;
      } else if (live && !scratch && !undef_dst_gpr[r]) {
         EXPECT_EQ(sim.gpr[r], init_gpr[r]) << "Clobbered live GPR r" << r;
      }
   }
   for (unsigned m = 0; m < mem_slots; ++m)
      EXPECT_EQ(sim.mem[m], exp_mem[m]) << "MEM m" << m;

   if (ops_out)
      *ops_out = std::move(sim.ops);
}

class Apple9RaPcopyTest : public ::testing::Test {
 protected:
   agx_apple9_vir_program p;
   void SetUp() override { agx_apple9_vir_init(&p); }
   void TearDown() override { agx_apple9_vir_finish(&p); }

   uint32_t imm(uint32_t v)
   {
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, v);
   }
   uint32_t iadd(uint32_t a, uint32_t b)
   {
      return a9_alu2(&p, AGX_APPLE9_VIR_IADD, a, b, 0);
   }
};

} /* anonymous namespace */

TEST(Apple9RaPcopy, EmptyChainsFanoutAndCycles)
{
   std::vector<apple9_ra_pcopy_op> ops;
   verify_pcopy({}, make_zero_free(), 16, &ops);
   EXPECT_TRUE(ops.empty());

   verify_pcopy({{apple9_ra_loc_gpr(3), apple9_ra_loc_gpr(3), 1},
                 {apple9_ra_loc_mem(4), apple9_ra_loc_mem(4), 1},
                 {apple9_ra_loc_gpr(7), apple9_ra_loc_undef(), 1},
                 {apple9_ra_loc_mem(9), apple9_ra_loc_undef(), 1}},
                make_zero_free(), 16, &ops);
   EXPECT_TRUE(ops.empty());

   /* 16-deep shift chain + fanout overwriting source r20. */
   std::vector<apple9_ra_copy> chain;
   for (unsigned i = 0; i < 16; ++i)
      chain.push_back({apple9_ra_loc_gpr(i), apple9_ra_loc_gpr(i + 1), 1});
   chain.push_back({apple9_ra_loc_gpr(20), apple9_ra_loc_gpr(24), 1});
   for (unsigned d : {21u, 22u, 23u})
      chain.push_back({apple9_ra_loc_gpr(d), apple9_ra_loc_gpr(20), 1});
   verify_pcopy(chain, make_zero_free(), 16, &ops);
   EXPECT_EQ(ops.size(), 20u);
   for (const auto &op : ops)
      EXPECT_EQ(op.kind, APPLE9_RA_PCOPY_MOV);

   /* Pure GPR 2-cycle & 3-cycle with zero free temps -> SWAP; with temp -> 4 MOVs. */
   std::vector<apple9_ra_copy> c2 = {
      {apple9_ra_loc_gpr(5), apple9_ra_loc_gpr(9), 1},
      {apple9_ra_loc_gpr(9), apple9_ra_loc_gpr(5), 1},
   };
   verify_pcopy(c2, make_zero_free(), 16, &ops);
   ASSERT_EQ(ops.size(), 1u);
   EXPECT_EQ(ops[0].kind, APPLE9_RA_PCOPY_SWAP);

   auto pref_swap = make_opts();
   pref_swap.prefer_swap_2cycle = true;
   verify_pcopy(c2, pref_swap, 16, &ops);
   ASSERT_EQ(ops.size(), 1u);
   EXPECT_EQ(ops[0].kind, APPLE9_RA_PCOPY_SWAP);

   std::vector<apple9_ra_copy> c3 = {
      {apple9_ra_loc_gpr(10), apple9_ra_loc_gpr(11), 1},
      {apple9_ra_loc_gpr(11), apple9_ra_loc_gpr(12), 1},
      {apple9_ra_loc_gpr(12), apple9_ra_loc_gpr(10), 1},
   };
   verify_pcopy(c3, make_zero_free(), 16, &ops);
   ASSERT_EQ(ops.size(), 2u);
   EXPECT_EQ(ops[0].kind, APPLE9_RA_PCOPY_SWAP);
   verify_pcopy(c3, make_zero_free(1), 16, &ops);
   ASSERT_EQ(ops.size(), 4u);
   for (const auto &op : ops)
      EXPECT_EQ(op.kind, APPLE9_RA_PCOPY_MOV);

   /* Disjoint multi-cycles + fanout. */
   std::vector<apple9_ra_copy> multi = {
      {apple9_ra_loc_gpr(0), apple9_ra_loc_gpr(1), 1},
      {apple9_ra_loc_gpr(1), apple9_ra_loc_gpr(2), 1},
      {apple9_ra_loc_gpr(2), apple9_ra_loc_gpr(0), 1},
      {apple9_ra_loc_gpr(3), apple9_ra_loc_gpr(0), 1},
      {apple9_ra_loc_gpr(4), apple9_ra_loc_gpr(3), 1},
      {apple9_ra_loc_gpr(7), apple9_ra_loc_gpr(8), 1},
      {apple9_ra_loc_gpr(8), apple9_ra_loc_gpr(7), 1},
   };
   verify_pcopy(multi, make_zero_free());
   verify_pcopy(multi, make_zero_free(15));
}

TEST(Apple9RaPcopy, MixedAndPureMemCyclesTuplesAndImmediates)
{
   std::vector<apple9_ra_pcopy_op> ops;

   /* Mixed GPR<->MEM 2-cycle, 3-cycle, alternating 4-cycle with 1 temp; 2x MEM-MEM with 2 temps. */
   verify_pcopy({{apple9_ra_loc_gpr(5), apple9_ra_loc_mem(0), 1},
                 {apple9_ra_loc_mem(0), apple9_ra_loc_gpr(5), 1}},
                make_zero_free(1), 16, &ops);
   EXPECT_EQ(ops.size(), 3u);

   verify_pcopy({{apple9_ra_loc_gpr(5), apple9_ra_loc_mem(0), 1},
                 {apple9_ra_loc_mem(0), apple9_ra_loc_mem(1), 1},
                 {apple9_ra_loc_mem(1), apple9_ra_loc_gpr(5), 1}},
                make_zero_free(1), 16, &ops);
   EXPECT_EQ(ops.size(), 4u);

   verify_pcopy({{apple9_ra_loc_gpr(5), apple9_ra_loc_mem(0), 1},
                 {apple9_ra_loc_mem(0), apple9_ra_loc_gpr(6), 1},
                 {apple9_ra_loc_gpr(6), apple9_ra_loc_mem(1), 1},
                 {apple9_ra_loc_mem(1), apple9_ra_loc_gpr(5), 1}},
                make_zero_free(1), 16, &ops);
   EXPECT_EQ(ops.size(), 5u);

   verify_pcopy({{apple9_ra_loc_gpr(5), apple9_ra_loc_mem(0), 1},
                 {apple9_ra_loc_mem(0), apple9_ra_loc_mem(1), 1},
                 {apple9_ra_loc_mem(1), apple9_ra_loc_mem(2), 1},
                 {apple9_ra_loc_mem(2), apple9_ra_loc_gpr(5), 1}},
                make_zero_free(1, 3), 16);

   /* Pure MEM 2-cycle, 3-cycle, and large slots exercising heap MEM table. */
   verify_pcopy({{apple9_ra_loc_mem(0), apple9_ra_loc_mem(1), 1},
                 {apple9_ra_loc_mem(1), apple9_ra_loc_mem(0), 1},
                 {apple9_ra_loc_mem(10), apple9_ra_loc_mem(11), 1},
                 {apple9_ra_loc_mem(11), apple9_ra_loc_mem(12), 1},
                 {apple9_ra_loc_mem(12), apple9_ra_loc_mem(10), 1},
                 {apple9_ra_loc_mem(500), apple9_ra_loc_mem(2000), 1},
                 {apple9_ra_loc_mem(2000), apple9_ra_loc_mem(500), 1}},
                make_zero_free(1, 3), 2048);

   /* High-bank constants + MEM immediates + overlapping multi-word tuples. */
   verify_pcopy({{apple9_ra_loc_gpr(5), apple9_ra_loc_imm(42u), 1},
                 {apple9_ra_loc_gpr(70), apple9_ra_loc_imm(0xDEADBEEFu), 1},
                 {apple9_ra_loc_gpr(71), apple9_ra_loc_gpr(70), 1},
                 {apple9_ra_loc_mem(10), apple9_ra_loc_imm(0x12345678u), 1},
                 {apple9_ra_loc_mem(11), apple9_ra_loc_mem(10), 1},
                 {apple9_ra_loc_gpr(10), apple9_ra_loc_gpr(11), 4},
                 {apple9_ra_loc_gpr(21), apple9_ra_loc_gpr(20), 4},
                 {apple9_ra_loc_gpr(30), apple9_ra_loc_gpr(32), 2},
                 {apple9_ra_loc_gpr(32), apple9_ra_loc_gpr(30), 2},
                 {apple9_ra_loc_gpr(40), apple9_ra_loc_mem(4), 4},
                 {apple9_ra_loc_mem(4), apple9_ra_loc_gpr(40), 4},
                 {apple9_ra_loc_gpr(50), apple9_ra_loc_imm(0xCAFEBABEu), 2}},
                make_zero_free(1, 3), 32);
}

TEST(Apple9RaPcopy, IdentityScratchGuardAndMemFanOutReuse)
{
   /* Dead UNDEF dst r0 may be borrowed as scratch for mem <- imm without failing oracle. */
   verify_pcopy({{apple9_ra_loc_gpr(0), apple9_ra_loc_undef(), 1},
                 {apple9_ra_loc_mem(1), apple9_ra_loc_imm(0x13572468u), 1}},
                make_opts(~1ull, BITFIELD64_MASK(AGX_APPLE9_GPR_COUNT - 64)), 8);

   /* Identity destination r0 must not be borrowed as cycle scratch even if unmarked live. */
   auto opts = make_opts((1ull << 1) | (1ull << 2), 0);
   opts.max_temp_gpr = 64;
   verify_pcopy({{apple9_ra_loc_gpr(0), apple9_ra_loc_gpr(0), 1},
                 {apple9_ra_loc_gpr(1), apple9_ra_loc_gpr(2), 1},
                 {apple9_ra_loc_gpr(2), apple9_ra_loc_gpr(1), 1}},
                opts, 0);

   /* 4-way MEM<-MEM and 4-way MEM<-IMM fan-out reuse single fill / MOV_IMM. */
   std::vector<apple9_ra_pcopy_op> ops;
   verify_pcopy({{apple9_ra_loc_mem(1), apple9_ra_loc_mem(0), 1},
                 {apple9_ra_loc_mem(2), apple9_ra_loc_mem(0), 1},
                 {apple9_ra_loc_mem(3), apple9_ra_loc_mem(0), 1},
                 {apple9_ra_loc_mem(4), apple9_ra_loc_mem(0), 1},
                 {apple9_ra_loc_mem(10), apple9_ra_loc_imm(0), 1},
                 {apple9_ra_loc_mem(11), apple9_ra_loc_imm(0), 1},
                 {apple9_ra_loc_mem(12), apple9_ra_loc_imm(0), 1},
                 {apple9_ra_loc_mem(13), apple9_ra_loc_imm(0), 1},
                 {apple9_ra_loc_mem(20), apple9_ra_loc_imm(0x3f800000u), 1}},
                make_opts(~0ull, ~0ull, 3, 4), 64, &ops);

   unsigned fills = 0, stores = 0, imms = 0;
   for (const auto &op : ops) {
      fills += (op.kind == APPLE9_RA_PCOPY_MOV &&
                op.dst.kind == APPLE9_RA_LOC_GPR && op.src.kind == APPLE9_RA_LOC_MEM);
      stores += (op.kind == APPLE9_RA_PCOPY_MOV &&
                 op.dst.kind == APPLE9_RA_LOC_MEM && op.src.kind == APPLE9_RA_LOC_GPR);
      imms += (op.kind == APPLE9_RA_PCOPY_MOV_IMM);
   }
   EXPECT_EQ(fills, 1u);
   EXPECT_EQ(stores, 9u);
   EXPECT_EQ(imms, 2u);
}

TEST(Apple9RaPcopy, ExhaustiveAndFuzzPermutations)
{
   /* All 4! permutations of 4 GPRs and of 2 GPRs + 2 MEMs. */
   std::array<unsigned, 4> perm = {0, 1, 2, 3};
   std::array<apple9_ra_loc, 4> mlocs = {
      apple9_ra_loc_gpr(20), apple9_ra_loc_gpr(21),
      apple9_ra_loc_mem(2), apple9_ra_loc_mem(3)};
   do {
      std::vector<apple9_ra_copy> cg, cm;
      for (unsigned i = 0; i < 4; ++i) {
         cg.push_back({apple9_ra_loc_gpr(10 + i), apple9_ra_loc_gpr(10 + perm[i]), 1});
         cm.push_back({mlocs[i], mlocs[perm[i]], 1});
      }
      verify_pcopy(cg, make_zero_free());
      verify_pcopy(cg, make_zero_free(1));
      verify_pcopy(cm, make_zero_free(1, 3), 16);
   } while (std::next_permutation(perm.begin(), perm.end()));

   /* Randomized fuzz across pure GPR, zero-temp mixed GPR/MEM, and partial live. */
   std::mt19937 rng(0xA9162026u);
   for (unsigned trial = 0; trial < 150; ++trial) {
      unsigned regime = trial % 3;
      if (regime == 0) {
         std::vector<unsigned> regs(AGX_APPLE9_GPR_COUNT);
         std::iota(regs.begin(), regs.end(), 0);
         std::shuffle(regs.begin(), regs.end(), rng);
         unsigned n = 2 + (rng() % 28);
         std::vector<apple9_ra_copy> copies;
         for (unsigned i = 0; i < n; ++i) {
            unsigned sr = (rng() % 5 == 0) ? regs[rng() % n]
                                           : regs[(i + 1 + (rng() % n)) % n];
            copies.push_back({apple9_ra_loc_gpr(regs[i]), apple9_ra_loc_gpr(sr), 1});
         }
         verify_pcopy(copies, make_zero_free(), 16);
      } else {
         unsigned mem_slots = (trial % 10 == 0) ? 320u : 48u;
         std::vector<apple9_ra_loc> pool;
         for (unsigned r = 0; r < AGX_APPLE9_GPR_COUNT; ++r)
            if (r != 1 && r != 3)
               pool.push_back(apple9_ra_loc_gpr(r));
         for (unsigned m = 0; m < std::min(mem_slots, 32u); ++m)
            pool.push_back(apple9_ra_loc_mem(m));
         if (mem_slots > 256)
            pool.push_back(apple9_ra_loc_mem(300));
         std::shuffle(pool.begin(), pool.end(), rng);
         unsigned n = std::min<unsigned>(2 + (rng() % 26), pool.size());
         std::vector<apple9_ra_copy> copies;
         for (unsigned i = 0; i < n; ++i) {
            unsigned roll = rng() % 10;
            apple9_ra_loc src = roll == 0 ? apple9_ra_loc_imm(rng())
                              : roll == 1 ? apple9_ra_loc_undef()
                                          : pool[rng() % n];
            copies.push_back({pool[i], src, 1});
         }
         verify_pcopy(copies,
                      regime == 1 ? make_zero_free(1, 3) : make_opts(0xFFFFull, 0, 1, 3),
                      mem_slots);
      }
   }
}

TEST_F(Apple9RaPcopyTest, ThenArmTrailingExecMaskElsePlacesPhiCopiesBeforeElse)
{
   auto *b0 = agx_apple9_block_create(&p);
   auto *b_then = agx_apple9_block_create(&p);
   auto *b_else = agx_apple9_block_create(&p);
   auto *b_pop = agx_apple9_block_create(&p);
   auto *b_merge = agx_apple9_block_create(&p);

   agx_apple9_block_begin(&p, b0);
   uint32_t v0 = imm(7);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_EXEC_MASK_PUSH, nullptr, 0, AGX_APPLE9_EXEC_MASK_TRUE));

   agx_apple9_block_begin(&p, b_then);
   uint32_t v_then = imm(1042);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_EXEC_MASK_ELSE, nullptr, 0, 0));
   ASSERT_TRUE(a9_branch(&p, AGX_APPLE9_VIR_JMP_EXEC_NONE, b_pop));

   agx_apple9_block_begin(&p, b_else);
   uint32_t v_else = iadd(v0, v0);

   agx_apple9_block_begin(&p, b_pop);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_EXEC_MASK_POP, nullptr, 0, 0));

   agx_apple9_block_begin(&p, b_merge);
   uint32_t phi = agx_apple9_vir_emit_phi_canonical(&p, b_merge, 2);
   uint32_t out = iadd(phi, v0);

   a9_test_cfg_init(&p, {b0, b_then, b_else, b_merge});
   a9_test_cfg_edge(b0, b_then);
   a9_test_cfg_edge(b0, b_else);
   a9_test_cfg_edge(b_then, b_merge);
   a9_test_cfg_edge(b_else, b_merge);

   auto *phi_ins = agx_apple9_block_first_instr(b_merge);
   *a9_src_ptr(phi_ins, 0) = a9_ssa(v_then);
   *a9_src_ptr(phi_ins, 1) = a9_ssa(v_else);

   auto *anchor = apple9_ra_block_logical_end_anchor(b_then);
   ASSERT_NE(anchor, nullptr);
   EXPECT_EQ(anchor->op, AGX_APPLE9_VIR_EXEC_MASK_ELSE);

   std::vector<uint8_t> gpr(p.value_count, 0);
   gpr[v0] = 2; gpr[v_then] = 3; gpr[v_else] = 4; gpr[phi] = 4; gpr[out] = 5;
   apple9_ra_assignment assign = {};
   assign.gpr = gpr.data();
   auto opts = make_zero_free();
   ASSERT_TRUE(apple9_ra_lower_phi_edge(&p, b_then, b_merge, &assign, &opts));
   ASSERT_TRUE(apple9_ra_lower_phi_edge(&p, b_else, b_merge, &assign, &opts));

   auto *i0 = agx_apple9_block_first_instr(b_then);
   ASSERT_NE(i0, nullptr);
   auto *i1 = agx_apple9_instr_next(i0);
   ASSERT_NE(i1, nullptr);
   auto *i2 = agx_apple9_instr_next(i1);
   ASSERT_NE(i2, nullptr);
   auto *i3 = agx_apple9_instr_next(i2);
   ASSERT_NE(i3, nullptr);
   EXPECT_EQ(i0->op, AGX_APPLE9_VIR_IMM);
   EXPECT_EQ(i1->op, AGX_APPLE9_VIR_MOV);
   EXPECT_EQ(i1->dst.value, 4u);
   EXPECT_EQ(i2->op, AGX_APPLE9_VIR_EXEC_MASK_ELSE);
   EXPECT_EQ(i3->op, AGX_APPLE9_VIR_JMP_EXEC_NONE);

   assign.phis_lowered = true;
   apple9_ra_validate_error err = {};
   EXPECT_TRUE(apple9_ra_validate_post_ra(&p, &assign, &err)) << err.message;
}

TEST_F(Apple9RaPcopyTest, ValidatePostRaCatchesClobberedLiveGprLoopAndOutput)
{
   /* 1. Single-block clobber + live-out clobber. */
   {
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t v0 = imm(10), v1 = imm(20), v2 = iadd(v0, v1), v3 = imm(99);
      ASSERT_TRUE(a9_test_set_output(&p, v2));
      a9_test_cfg_init(&p, {b0});

      std::vector<uint8_t> gpr(p.value_count, 0);
      apple9_ra_assignment assign = {.gpr = gpr.data()};
      apple9_ra_validate_error err = {};

      gpr[v0] = 2; gpr[v1] = 2; gpr[v2] = 3; gpr[v3] = 5;
      EXPECT_FALSE(apple9_ra_validate_post_ra(&p, &assign, &err));
      EXPECT_NE(std::string(err.message).find("clobbered"), std::string::npos);

      gpr[v1] = 4; gpr[v3] = 3; /* v3 clobbers live-out v2 */
      EXPECT_FALSE(apple9_ra_validate_post_ra(&p, &assign, &err));

      gpr[v3] = 5;
      EXPECT_TRUE(apple9_ra_validate_post_ra(&p, &assign, &err)) << err.message;
   }

   /* 2. Loop body clobbering loop-invariant GPR live across backedge. */
   agx_apple9_vir_finish(&p);
   agx_apple9_vir_init(&p);
   auto *b0 = agx_apple9_block_create(&p);
   auto *b1 = agx_apple9_block_create(&p);
   auto *b2 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);
   uint32_t v_inv = imm(42), v_init = imm(0);
   agx_apple9_block_begin(&p, b1);
   uint32_t v_phi = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   uint32_t v_next = iadd(v_phi, v_inv);
   uint32_t v_clob = imm(999);
   agx_apple9_block_begin(&p, b2);
   uint32_t v_out = iadd(v_next, v_clob);

   a9_test_cfg_init(&p, {b0, b1, b2});
   a9_test_cfg_edge(b0, b1);
   a9_test_cfg_edge(b1, b1);
   a9_test_cfg_edge(b1, b2);
   auto *phi = agx_apple9_block_first_instr(b1);
   *a9_src_ptr(phi, 0) = a9_ssa(v_init);
   *a9_src_ptr(phi, 1) = a9_ssa(v_next);

   std::vector<uint8_t> gpr(p.value_count, 0);
   gpr[v_inv] = 5; gpr[v_init] = 6; gpr[v_phi] = 6; gpr[v_next] = 6;
   gpr[v_clob] = 5; gpr[v_out] = 7;
   apple9_ra_assignment assign = {.gpr = gpr.data()};
   apple9_ra_validate_error err = {};
   EXPECT_FALSE(apple9_ra_validate_post_ra(&p, &assign, &err));
   EXPECT_NE(std::string(err.message).find("clobbered"), std::string::npos);

   gpr[v_clob] = 8;
   EXPECT_TRUE(apple9_ra_validate_post_ra(&p, &assign, &err)) << err.message;
}

namespace {

struct HalfPcopySim {
   std::array<uint16_t, AGX_APPLE9_HALF_REGISTER_COUNT> hreg;
   std::vector<uint32_t> mem;
   std::vector<apple9_ra_pcopy_op> ops;

   explicit HalfPcopySim(unsigned mem_slots = 64) : mem(mem_slots)
   {
      for (unsigned h = 0; h < AGX_APPLE9_HALF_REGISTER_COUNT; ++h)
         hreg[h] = static_cast<uint16_t>(0x1000u + h * 17u);
      for (unsigned m = 0; m < mem_slots; ++m)
         mem[m] = 0xCAFE0000u | m;
   }

   uint32_t read_gpr(unsigned r) const
   {
      return uint32_t(hreg[2u * r]) | (uint32_t(hreg[2u * r + 1u]) << 16);
   }
   void write_gpr(unsigned r, uint32_t v)
   {
      hreg[2u * r] = uint16_t(v & 0xffffu);
      hreg[2u * r + 1u] = uint16_t(v >> 16);
   }

   static bool emit_cb(void *ctx, const apple9_ra_pcopy_op *op)
   {
      auto *self = static_cast<HalfPcopySim *>(ctx);
      self->ops.push_back(*op);
      switch (op->kind) {
      case APPLE9_RA_PCOPY_MOV: {
         EXPECT_FALSE(op->dst.kind == APPLE9_RA_LOC_MEM &&
                      op->src.kind == APPLE9_RA_LOC_MEM);
         if (op->dst.kind == APPLE9_RA_LOC_HREG && op->src.kind == APPLE9_RA_LOC_HREG) {
            self->hreg.at(op->dst.value) = self->hreg.at(op->src.value);
         } else if (op->dst.kind == APPLE9_RA_LOC_HREG && op->src.kind == APPLE9_RA_LOC_MEM) {
            self->hreg.at(op->dst.value) = uint16_t(self->mem.at(op->src.value) & 0xffffu);
         } else if (op->dst.kind == APPLE9_RA_LOC_MEM && op->src.kind == APPLE9_RA_LOC_HREG) {
            self->mem.at(op->dst.value) = uint32_t(self->hreg.at(op->src.value));
         } else if (op->dst.kind == APPLE9_RA_LOC_GPR && op->src.kind == APPLE9_RA_LOC_GPR) {
            self->write_gpr(op->dst.value, self->read_gpr(op->src.value));
         } else if (op->dst.kind == APPLE9_RA_LOC_GPR && op->src.kind == APPLE9_RA_LOC_MEM) {
            self->write_gpr(op->dst.value, self->mem.at(op->src.value));
         } else if (op->dst.kind == APPLE9_RA_LOC_MEM && op->src.kind == APPLE9_RA_LOC_GPR) {
            self->mem.at(op->dst.value) = self->read_gpr(op->src.value);
         } else {
            return false;
         }
         return true;
      }
      case APPLE9_RA_PCOPY_MOV_IMM:
         if (op->dst.kind == APPLE9_RA_LOC_HREG)
            self->hreg.at(op->dst.value) = uint16_t(op->src.value & 0xffffu);
         else if (op->dst.kind == APPLE9_RA_LOC_GPR)
            self->write_gpr(op->dst.value, op->src.value);
         else
            return false;
         return true;
      case APPLE9_RA_PCOPY_SWAP:
         EXPECT_EQ(op->dst.kind, op->src.kind);
         EXPECT_NE(op->dst.value, op->src.value);
         if (op->dst.kind == APPLE9_RA_LOC_HREG) {
            std::swap(self->hreg.at(op->dst.value), self->hreg.at(op->src.value));
         } else if (op->dst.kind == APPLE9_RA_LOC_GPR) {
            uint32_t a = self->read_gpr(op->dst.value);
            uint32_t b = self->read_gpr(op->src.value);
            self->write_gpr(op->dst.value, b);
            self->write_gpr(op->src.value, a);
         } else {
            return false;
         }
         return true;
      }
      return false;
   }
};

static void
verify_half_pcopy(const std::vector<apple9_ra_copy> &copies,
                  const apple9_ra_pcopy_opts &opts, unsigned mem_slots = 32,
                  std::vector<apple9_ra_pcopy_op> *ops_out = nullptr)
{
   HalfPcopySim sim(mem_slots);
   const auto init_hreg = sim.hreg;
   const auto init_mem = sim.mem;

   ASSERT_TRUE(apple9_ra_lower_parallel_copies(
      copies.data(), static_cast<unsigned>(copies.size()), &opts,
      HalfPcopySim::emit_cb, &sim));

   std::array<bool, AGX_APPLE9_HALF_REGISTER_COUNT> dst_h = {};
   auto exp_hreg = init_hreg;
   auto exp_mem = init_mem;
   auto init_gpr = [&](unsigned r) -> uint32_t {
      return uint32_t(init_hreg[2u * r]) | (uint32_t(init_hreg[2u * r + 1u]) << 16);
   };

   for (const auto &c : copies) {
      unsigned count = c.count ? c.count : 1;
      for (unsigned w = 0; w < count; ++w) {
         if (c.src.kind == APPLE9_RA_LOC_UNDEF)
            continue;
         if (c.dst.kind == APPLE9_RA_LOC_HREG) {
            uint16_t v = c.src.kind == APPLE9_RA_LOC_HREG ? init_hreg[c.src.value]
                       : c.src.kind == APPLE9_RA_LOC_MEM  ? uint16_t(init_mem[c.src.value] & 0xffffu)
                                                          : uint16_t(c.src.value & 0xffffu);
            dst_h[c.dst.value] = true;
            exp_hreg[c.dst.value] = v;
         } else if (c.dst.kind == APPLE9_RA_LOC_GPR) {
            uint32_t v = c.src.kind == APPLE9_RA_LOC_GPR ? init_gpr(c.src.value + w)
                       : c.src.kind == APPLE9_RA_LOC_MEM ? init_mem[c.src.value + w]
                                                         : (w == 0 ? c.src.value : 0u);
            dst_h[2u * (c.dst.value + w)] = true;
            dst_h[2u * (c.dst.value + w) + 1u] = true;
            exp_hreg[2u * (c.dst.value + w)] = uint16_t(v & 0xffffu);
            exp_hreg[2u * (c.dst.value + w) + 1u] = uint16_t(v >> 16);
         } else {
            uint32_t v = c.src.kind == APPLE9_RA_LOC_HREG ? uint32_t(init_hreg[c.src.value])
                       : c.src.kind == APPLE9_RA_LOC_GPR  ? init_gpr(c.src.value + w)
                       : c.src.kind == APPLE9_RA_LOC_MEM  ? init_mem[c.src.value + w]
                                                          : (w == 0 ? c.src.value : 0u);
            exp_mem[c.dst.value + w] = v;
         }
      }
   }

   for (unsigned h = 0; h < AGX_APPLE9_HALF_REGISTER_COUNT; ++h) {
      unsigned r = h >> 1;
      bool live = opts.has_live_hregs
                     ? (((opts.live_hregs[h / 64] >> (h % 64)) & 1ull) != 0)
                     : (((opts.live_gprs[r / 64] >> (r % 64)) & 1ull) != 0);
      bool scratch = (r == opts.scratch_gpr || r == opts.scratch_gpr2);
      if (dst_h[h]) {
         EXPECT_EQ(sim.hreg[h], exp_hreg[h]) << "HREG r" << r << (h & 1 ? "h" : "l");
      } else if (live && !scratch) {
         EXPECT_EQ(sim.hreg[h], init_hreg[h])
            << "Clobbered live sibling HREG r" << r << (h & 1 ? "h" : "l");
      }
   }
   for (unsigned m = 0; m < mem_slots; ++m)
      EXPECT_EQ(sim.mem[m], exp_mem[m]) << "MEM m" << m;

   if (ops_out)
      *ops_out = std::move(sim.ops);
}

} /* anonymous namespace */

TEST(Apple9RaPcopy, HalfRegisterSwapsCyclesAndMixedMoves)
{
   std::vector<apple9_ra_pcopy_op> ops;

   /* 1. Same-GPR swap: r0l <-> r0h, zero free temps -> SWAP16; with temp -> 3 MOV16s. */
   std::vector<apple9_ra_copy> same_gpr = {
      {apple9_ra_loc_hreg(0), apple9_ra_loc_hreg(1), 1},
      {apple9_ra_loc_hreg(1), apple9_ra_loc_hreg(0), 1},
   };
   verify_half_pcopy(same_gpr, make_zero_free(), 8, &ops);
   ASSERT_EQ(ops.size(), 1u);
   EXPECT_EQ(ops[0].kind, APPLE9_RA_PCOPY_SWAP);
   EXPECT_EQ(ops[0].dst.kind, APPLE9_RA_LOC_HREG);

   verify_half_pcopy(same_gpr, make_zero_free(5), 8, &ops);
   ASSERT_EQ(ops.size(), 3u);
   for (const auto &op : ops)
      EXPECT_EQ(op.kind, APPLE9_RA_PCOPY_MOV);

   /* 2. Half-reg 3-cycle: r0l -> r1l -> r0h -> r0l (preserves r1h!). */
   std::vector<apple9_ra_copy> h3 = {
      {apple9_ra_loc_hreg(2), apple9_ra_loc_hreg(0), 1},
      {apple9_ra_loc_hreg(1), apple9_ra_loc_hreg(2), 1},
      {apple9_ra_loc_hreg(0), apple9_ra_loc_hreg(1), 1},
   };
   verify_half_pcopy(h3, make_zero_free(), 8);
   verify_half_pcopy(h3, make_zero_free(5), 8);

   /* 3. Mixed 16b + 32b cycle: r0l <- r1l, r1 <- r0 (r0h live & untouched!). */
   std::vector<apple9_ra_copy> mixed = {
      {apple9_ra_loc_hreg(0), apple9_ra_loc_hreg(2), 1},
      {apple9_ra_loc_gpr(1), apple9_ra_loc_gpr(0), 1},
   };
   verify_half_pcopy(mixed, make_zero_free(), 8);
   verify_half_pcopy(mixed, make_zero_free(5), 8);

   /* 4. Mixed 16b + 32b + MEM + IMM cycle. */
   std::vector<apple9_ra_copy> mixed_mem = {
      {apple9_ra_loc_hreg(0), apple9_ra_loc_mem(0), 1},
      {apple9_ra_loc_mem(0), apple9_ra_loc_hreg(2), 1},
      {apple9_ra_loc_hreg(2), apple9_ra_loc_hreg(0), 1},
      {apple9_ra_loc_gpr(4), apple9_ra_loc_gpr(5), 1},
      {apple9_ra_loc_gpr(5), apple9_ra_loc_gpr(4), 1},
      {apple9_ra_loc_hreg(1), apple9_ra_loc_imm(0x3c00u), 1},
   };
   verify_half_pcopy(mixed_mem, make_zero_free(10, 11), 8);

   /* 5. Overlapping destinations (r0 + r0h) rejected. */
   std::vector<apple9_ra_copy> overlap = {
      {apple9_ra_loc_gpr(0), apple9_ra_loc_gpr(2), 1},
      {apple9_ra_loc_hreg(1), apple9_ra_loc_hreg(6), 1},
   };
   HalfPcopySim dummy(8);
   auto opts = make_zero_free(10);
   EXPECT_FALSE(apple9_ra_lower_parallel_copies(
      overlap.data(), 2, &opts, HalfPcopySim::emit_cb, &dummy));

   /* 6. Randomized mixed 16b/32b/MEM/IMM fuzz (100 trials). */
   std::mt19937 rng(0xA916F00Du);
   for (unsigned trial = 0; trial < 100; ++trial) {
      std::vector<apple9_ra_copy> copies;
      std::array<bool, AGX_APPLE9_HALF_REGISTER_COUNT> used_dst = {};
      unsigned n = 3 + (rng() % 18);
      for (unsigned i = 0; i < n; ++i) {
         bool want_half = (rng() % 2) == 0;
         if (want_half) {
            unsigned dh = 8 + (rng() % 40); /* avoid scratch r0..r3 */
            if (used_dst[dh])
               continue;
            used_dst[dh] = true;
            unsigned roll = rng() % 5;
            apple9_ra_loc src = roll == 0 ? apple9_ra_loc_imm(rng() & 0xffffu)
                              : roll == 1 ? apple9_ra_loc_mem(rng() % 8)
                                          : apple9_ra_loc_hreg(8 + (rng() % 40));
            copies.push_back({apple9_ra_loc_hreg(dh), src, 1});
         } else {
            unsigned dr = 4 + (rng() % 20);
            if (used_dst[2u * dr] || used_dst[2u * dr + 1u])
               continue;
            used_dst[2u * dr] = used_dst[2u * dr + 1u] = true;
            unsigned roll = rng() % 5;
            apple9_ra_loc src = roll == 0 ? apple9_ra_loc_imm(rng())
                              : roll == 1 ? apple9_ra_loc_mem(8 + (rng() % 8))
                                          : apple9_ra_loc_gpr(4 + (rng() % 20));
            copies.push_back({apple9_ra_loc_gpr(dr), src, 1});
         }
      }
      verify_half_pcopy(copies, make_zero_free(1, 3), 24);
   }
}

TEST_F(Apple9RaPcopyTest, ValidatePostRaHalfRegisterInterferenceAlignmentAndDiscard)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);
   uint32_t h0 = imm(0x3c00u);
   uint32_t h1 = imm(0x4000u);
   uint32_t sum = a9_alu2(&p, AGX_APPLE9_VIR_HADD, h0, h1, 0);
   uint32_t sum2 = a9_alu2(&p, AGX_APPLE9_VIR_HADD, sum, h1, 0);
   uint32_t wide = imm(0x12345678u);
   uint32_t wout = iadd(wide, wide);
   ASSERT_TRUE(a9_test_set_output(&p, wout));
   a9_test_cfg_init(&p, {b0});

   /* Mark h0, h1, sum, sum2 as 16-bit half-registers; wide, wout as 32-bit. */
   std::vector<BITSET_WORD> is_half(BITSET_WORDS(p.value_count), 0);
   BITSET_SET(is_half.data(), h0);
   BITSET_SET(is_half.data(), h1);
   BITSET_SET(is_half.data(), sum);
   BITSET_SET(is_half.data(), sum2);

   /* Pack h0 -> r2l (4), h1 -> r2h (5), sum -> r2l (4), sum2 -> r3l (6),
    * wide -> r4 (8), wout -> r4 (8). */
   std::vector<uint8_t> hreg(p.value_count, 0);
   hreg[h0] = 4;    /* r2l */
   hreg[h1] = 5;    /* r2h */
   hreg[sum] = 4;   /* r2l (reuses dead h0 without clobbering sibling h1!) */
   hreg[sum2] = 6;  /* r3l */
   hreg[wide] = 8;  /* r4 */
   hreg[wout] = 8;  /* r4 */

   apple9_ra_assignment assign = {};
   assign.half_reg = hreg.data();
   assign.is_half = is_half.data();
   apple9_ra_validate_error err = {};
   EXPECT_TRUE(apple9_ra_validate_post_ra(&p, &assign, &err)) << err.message;

   /* 1. Unaligned 32-bit value at odd half-reg (r4h = 9) must be rejected. */
   hreg[wide] = 9;
   EXPECT_FALSE(apple9_ra_validate_post_ra(&p, &assign, &err));
   hreg[wide] = 8;

   /* 2. Unsafe .discard: kill h0 (r2l) on `sum = hadd h0, h1` while sibling
    * h1 (r2h) is still live for `sum2` -> MUST FAIL! */
   agx_apple9_vir_instr *sum_ins =
      const_cast<agx_apple9_vir_instr *>(agx_apple9_definition(&p, sum));
   ASSERT_NE(sum_ins, nullptr);
   sum_ins->srcs[0].kill = 1;
   EXPECT_FALSE(apple9_ra_validate_post_ra(&p, &assign, &err));
   EXPECT_NE(std::string(err.message).find("discard"), std::string::npos);

   /* Clearing kill makes it valid again. */
   sum_ins->srcs[0].kill = 0;
   EXPECT_TRUE(apple9_ra_validate_post_ra(&p, &assign, &err)) << err.message;

   /* 3. Mixed 16b/32b clobber: placing sum2 at r4h (9) while wide is in r4 (8..9)
    * wait: wide is defined after sum2; put wide BEFORE sum2? Instead place h1 in
    * r2l (4) clobbering h0 -> rejected! */
   hreg[h1] = 4;
   EXPECT_FALSE(apple9_ra_validate_post_ra(&p, &assign, &err));
   EXPECT_NE(std::string(err.message).find("clobbered"), std::string::npos);
}
