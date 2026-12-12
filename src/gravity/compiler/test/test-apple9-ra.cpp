/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "test-apple9-helpers.h"
#include "apple9_ra_assign.h"
#include "apple9_ra_pcopy.h"
#include "apple9_ra_sched.h"
#include "apple9_ra_spill.h"

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <set>
#include <vector>

namespace {

/* Lightweight physical Apple9/Apple10 VIR interpreter for semantic verification. */
struct PhysVirSim {
   std::array<uint32_t, AGX_MAX_GPR_COUNT> gpr = {};
   std::vector<uint32_t> scratch;

   explicit PhysVirSim(unsigned words = 4096) : scratch(words, 0) {}

   void exec_block(const agx_apple9_block *b)
   {
      for (const agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
           ins; ins = agx_apple9_instr_next(ins)) {
         switch (ins->op) {
         case AGX_APPLE9_VIR_IMM:
            gpr.at(ins->dst.value) = ins->immediate;
            break;
         case AGX_APPLE9_VIR_IADD:
            gpr.at(ins->dst.value) = gpr.at(ins->srcs[0].value) + gpr.at(ins->srcs[1].value);
            break;
         case AGX_APPLE9_VIR_ISUB:
            gpr.at(ins->dst.value) = gpr.at(ins->srcs[0].value) - gpr.at(ins->srcs[1].value);
            break;
         case AGX_APPLE9_VIR_IOR:
            gpr.at(ins->dst.value) = gpr.at(ins->srcs[0].value) | gpr.at(ins->srcs[1].value);
            break;
         case AGX_APPLE9_VIR_IXOR:
            gpr.at(ins->dst.value) = gpr.at(ins->srcs[0].value) ^ gpr.at(ins->srcs[1].value);
            break;
         case AGX_APPLE9_VIR_IAND:
            gpr.at(ins->dst.value) = gpr.at(ins->srcs[0].value) & gpr.at(ins->srcs[1].value);
            break;
         case AGX_APPLE9_VIR_IMUL_WIDE: {
            uint64_t prod = (uint64_t)gpr.at(ins->srcs[0].value) * gpr.at(ins->srcs[1].value);
            gpr.at(ins->dst.value) = (uint32_t)prod;
            gpr.at(ins->dst.value + 1) = (uint32_t)(prod >> 32);
            break;
         }
         case AGX_APPLE9_VIR_SPILL_STORE:
            scratch.at(ins->immediate) = gpr.at(ins->srcs[0].value);
            if (ins->srcs[0].kill)
               gpr.at(ins->srcs[0].value) = 0xDEADBEEFu; /* Discarding HW SAVE destroys input */
            break;
         case AGX_APPLE9_VIR_SPILL_LOAD:
            gpr.at(ins->dst.value) = scratch.at(ins->immediate);
            break;
         case AGX_APPLE9_VIR_PRIVATE_STORE:
            scratch.at(ins->immediate + gpr.at(ins->srcs[1].value)) = gpr.at(ins->srcs[0].value);
            break;
         case AGX_APPLE9_VIR_PRIVATE_LOAD:
            gpr.at(ins->dst.value) = scratch.at(ins->immediate + gpr.at(ins->srcs[0].value));
            break;
         case AGX_APPLE9_VIR_WAIT:
         case AGX_APPLE9_VIR_HALT:
         case AGX_APPLE9_VIR_ABI_RETURN:
         case AGX_APPLE9_VIR_JMP_EXEC_ANY:
         case AGX_APPLE9_VIR_JMP_EXEC_NONE:
            break;
         default:
            FAIL() << "Unhandled VIR opcode in PhysVirSim: " << ins->op;
         }
      }
   }
};

static unsigned
verify_pack_all(const agx_apple9_vir_program *p)
{
   unsigned total = 0;
   agx_apple9_foreach_instr_global(p, _b, ins) {
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(ins, &packed, &reason))
         << "pack failed op=" << ins->op << ": " << (reason ? reason : "");
      total += packed.length;
   }
   return total;
}

class Apple9RaTest : public ::testing::Test {
 protected:
   agx_apple9_vir_program p;
   void SetUp() override { agx_apple9_vir_init(&p); }
   void TearDown() override { agx_apple9_vir_finish(&p); }

   apple9_ra_assign_options validated_opts()
   {
      auto o = apple9_ra_assign_default_options();
      o.validate = true;
      return o;
   }
   uint32_t imm(uint32_t v)
   {
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, v);
   }
   uint32_t iadd(uint32_t a, uint32_t b)
   {
      return a9_alu2(&p, AGX_APPLE9_VIR_IADD, a, b, 0);
   }
   uint32_t isub(uint32_t a, uint32_t b)
   {
      return a9_alu2(&p, AGX_APPLE9_VIR_ISUB, a, b, 0);
   }
   uint32_t ixor(uint32_t a, uint32_t b)
   {
      return a9_alu2(&p, AGX_APPLE9_VIR_IXOR, a, b, 0);
   }
   uint32_t get_sr(unsigned sel)
   {
      return a9_get_sr_async(&p, sel, 0x10);
   }
   uint32_t dev_load(unsigned binding, uint32_t idx)
   {
      agx_apple9_device_load_contract c = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
      };
      return a9_emit_device_load(&p, binding, idx, 1, 32, &c);
   }
};

} /* anonymous namespace */

TEST_F(Apple9RaTest, DiscardLastUseBeforeLoop)
{
   auto *entry = agx_apple9_block_create(&p);
   auto *header = agx_apple9_block_create(&p);
   auto *body = agx_apple9_block_create(&p);
   auto *exit = agx_apple9_block_create(&p);

   agx_apple9_block_begin(&p, entry);
   uint32_t temporary = imm(100), invariant = imm(200);
   uint32_t sum = iadd(temporary, invariant);
   agx_apple9_block_begin(&p, header);
   agx_apple9_block_begin(&p, body);
   agx_apple9_block_begin(&p, exit);
   ASSERT_TRUE(a9_test_add_abi_output(&p, ixor(sum, invariant), 0));
   ASSERT_TRUE(a9_test_emit_abi_return(&p));

   a9_test_cfg_init(&p, {entry, header, body, exit});
   a9_test_cfg_edge(entry, header);
   a9_test_cfg_edge(header, body);
   a9_test_cfg_edge(body, header);
   a9_test_cfg_edge(header, exit);

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << res.error;
   agx_apple9_foreach_instr_in_block(p.blocks, ins) {
      if (ins->op != AGX_APPLE9_VIR_IADD)
         continue;

      ASSERT_TRUE(ins->srcs[0].kill);
      ASSERT_FALSE(ins->srcs[1].kill);
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(ins, &packed, &reason)) << reason;
      /* IADD discard bits 65 and 66 release only the temporary. */
      EXPECT_EQ(packed.bytes[8] & 0x6, 0x2);
      return;
   }
   FAIL() << "missing preheader add";
}

TEST_F(Apple9RaTest, PhiSwapCyclesRotationInLoop)
{
   auto *entry = agx_apple9_block_create(&p);
   auto *hdr = agx_apple9_block_create(&p);
   auto *body = agx_apple9_block_create(&p);
   auto *exit_b = agx_apple9_block_create(&p);

   agx_apple9_block_begin(&p, entry);
   uint32_t ia = imm(10), ib = imm(20), ic = imm(30), ix = imm(100), iy = imm(200);

   agx_apple9_block_begin(&p, hdr);
   uint32_t pa = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);
   uint32_t pb = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);
   uint32_t pc = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);
   uint32_t px = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);
   uint32_t py = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);

   agx_apple9_block_begin(&p, body);
   agx_apple9_block_begin(&p, exit_b);
   ASSERT_TRUE(a9_test_add_abi_output(&p, iadd(iadd(pa, px), isub(pb, pc)), 0));
   ASSERT_TRUE(a9_test_emit_abi_return(&p));

   a9_test_cfg_init(&p, {entry, hdr, body, exit_b});
   a9_test_cfg_edge(entry, hdr);
   a9_test_cfg_edge(hdr, body);
   a9_test_cfg_edge(hdr, exit_b);
   a9_test_cfg_edge(body, hdr);

   auto *ins = agx_apple9_block_first_instr(hdr);
   auto wire = [&](uint32_t s0, uint32_t s1) {
      *a9_src_ptr(ins, 0) = a9_ssa(s0);
      *a9_src_ptr(ins, 1) = a9_ssa(s1);
      ins = agx_apple9_instr_next(ins);
   };
   wire(ia, pb); wire(ib, pc); wire(ic, pa); wire(ix, py); wire(iy, px);

   auto opts = validated_opts();
   opts.max_gprs = 5;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
   EXPECT_FALSE(res.has_spills);
   EXPECT_LT(res.max_phys_gpr, 5u);

   auto *pe = p.blocks, *ph = pe->next, *pbdy = ph->next, *pex = pbdy->next;
   unsigned ixors = 0;
   agx_apple9_foreach_instr_in_block(pbdy, I)
      ixors += (I->op == AGX_APPLE9_VIR_IXOR);
   EXPECT_GE(ixors, 6u);

   PhysVirSim sim;
   sim.exec_block(pe);
   sim.exec_block(ph);
   sim.exec_block(pbdy);
   sim.exec_block(ph);
   sim.exec_block(pex);
   EXPECT_EQ(sim.gpr[0], 240u);
   EXPECT_GT(verify_pack_all(&p), 0u);
}

TEST_F(Apple9RaTest, CrossBlockLoopSpillingAndScratchCycleAtBound)
{
   /* 1. Cross-block loop spilling with full PhysVirSim check. */
   {
      auto *entry = agx_apple9_block_create(&p);
      auto *hdr = agx_apple9_block_create(&p);
      auto *body = agx_apple9_block_create(&p);
      auto *exit_b = agx_apple9_block_create(&p);

      agx_apple9_block_begin(&p, entry);
      uint32_t seed = agx_apple9_vir_emit_entry_reg(&p, 8);
      uint32_t one = imm(1);
      constexpr unsigned kLive = 18;
      uint32_t inv[kLive];
      inv[0] = iadd(seed, one);
      for (unsigned i = 1; i < kLive; ++i)
         inv[i] = iadd(inv[i - 1], one);

      agx_apple9_block_begin(&p, hdr);
      uint32_t acc_phi = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);
      agx_apple9_block_begin(&p, body);
      uint32_t next_acc = iadd(acc_phi, inv[0]);
      agx_apple9_block_begin(&p, exit_b);
      uint32_t sum = acc_phi;
      for (unsigned i = 0; i < kLive; ++i)
         sum = iadd(sum, inv[i]);
      ASSERT_TRUE(a9_test_add_abi_output(&p, sum, 8));
      ASSERT_TRUE(a9_test_emit_abi_return(&p));

      a9_test_cfg_init(&p, {entry, hdr, body, exit_b});
      a9_test_cfg_edge(entry, hdr);
      a9_test_cfg_edge(hdr, body);
      a9_test_cfg_edge(hdr, exit_b);
      a9_test_cfg_edge(body, hdr);
      auto *phi = agx_apple9_block_first_instr(hdr);
      *a9_src_ptr(phi, 0) = a9_ssa(seed);
      *a9_src_ptr(phi, 1) = a9_ssa(next_acc);

      auto opts = validated_opts();
      opts.max_gprs = 16;
      opts.skip_schedule = true;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      EXPECT_TRUE(res.has_spills);
      EXPECT_LT(res.max_phys_gpr, 16u);

      auto *pe = p.blocks, *ph = pe->next, *pb = ph->next, *px = pb->next;
      PhysVirSim sim;
      sim.gpr[8] = 3;
      sim.exec_block(pe);
      for (unsigned it = 0; it < 4; ++it) {
         sim.exec_block(ph);
         sim.exec_block(pb);
      }
      sim.exec_block(ph);
      sim.exec_block(px);
      uint32_t exp = 3u + 16u;
      for (unsigned i = 0; i < kLive; ++i)
         exp += 4u + i;
      EXPECT_EQ(sim.gpr[8], exp);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 2. Tight 6-GPR bound with 3 spilled phi swap cycles on loop backedge. */
   agx_apple9_vir_finish(&p);
   agx_apple9_vir_init(&p);
   auto *b0 = agx_apple9_block_create(&p);
   auto *b1 = agx_apple9_block_create(&p);
   auto *b_body = agx_apple9_block_create(&p);
   auto *b2 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);
   uint32_t k[6];
   for (unsigned i = 0; i < 6; ++i)
      k[i] = imm(1u + i); /* 1..6: each fits in a distinct 4-bit nibble */
   uint32_t cnt0 = imm(4u);

   agx_apple9_block_begin(&p, b1);
   uint32_t p_cnt = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   uint32_t phis[6];
   for (unsigned i = 0; i < 6; ++i)
      phis[i] = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   ASSERT_TRUE(a9_branch(&p, AGX_APPLE9_VIR_JMP_EXEC_NONE, b2));

   agx_apple9_block_begin(&p, b_body);
   uint32_t cnt1 = iadd(p_cnt, imm(1u));
   ASSERT_TRUE(a9_branch(&p, AGX_APPLE9_VIR_JMP_EXEC_ANY, b1));

   agx_apple9_block_begin(&p, b2);
   /* Bijective base-16 packing: bits [27:24]=p_cnt, [23:0]=6 nibbles phis[0..5]. */
   auto shl_n = [&](uint32_t v, unsigned bits) {
      for (unsigned s = 0; s < bits; ++s)
         v = iadd(v, v);
      return v;
   };
   uint32_t acc = p_cnt;
   for (unsigned i = 0; i < 6; ++i)
      acc = iadd(shl_n(acc, 4), phis[i]);
   ASSERT_TRUE(a9_test_add_abi_output(&p, acc, 2));
   ASSERT_TRUE(a9_test_emit_abi_return(&p));
   a9_test_cfg_init(&p, {b0, b1, b_body, b2});
   a9_test_cfg_edge(b0, b1); a9_test_cfg_edge(b1, b_body);
   a9_test_cfg_edge(b1, b2); a9_test_cfg_edge(b_body, b1);

   auto *pi = agx_apple9_block_first_instr(b1);
   auto w = [&](uint32_t a, uint32_t b) {
      *a9_src_ptr(pi, 0) = a9_ssa(a);
      *a9_src_ptr(pi, 1) = a9_ssa(b);
      pi = agx_apple9_instr_next(pi);
   };
   w(cnt0, cnt1);
   for (unsigned i = 0; i < 6; i += 2) {
      w(k[i], phis[i + 1]);
      w(k[i + 1], phis[i]);
   }
   auto opts = validated_opts();
   opts.max_gprs = 6;
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
   EXPECT_TRUE(res.has_spills);
   EXPECT_EQ(res.reserved_gprs, 2u);

   /* Execute 1 iteration (odd: swaps each pair) and 2 iterations (even: restores pairs). */
   auto *pe = p.blocks, *ph = pe->next, *pb = ph->next, *px = pb->next;
   for (unsigned iters : {1u, 2u}) {
      PhysVirSim sim;
      sim.exec_block(pe);
      for (unsigned it = 0; it < iters; ++it) {
         sim.exec_block(ph);
         sim.exec_block(pb);
      }
      sim.exec_block(ph);
      sim.exec_block(px);
      uint32_t vals[6] = {1, 2, 3, 4, 5, 6};
      if (iters & 1u) {
         for (unsigned i = 0; i < 6; i += 2)
            std::swap(vals[i], vals[i + 1]);
      }
      uint32_t exp = 4u + iters;
      for (unsigned i = 0; i < 6; ++i)
         exp = (exp << 4) | vals[i];
      EXPECT_EQ(sim.gpr[2], exp) << "iters=" << iters;
   }
   EXPECT_GT(verify_pack_all(&p), 0u);
}

TEST_F(Apple9RaTest, MultiCompTupleEvictionAndSplitBypassInvariants)
{
   /* 1. Double eviction with zero-copy COLLECT bypass preserves live source. */
   {
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t vp = agx_apple9_vir_emit_entry_reg(&p, 0);
      uint32_t k2 = agx_apple9_vir_emit_entry_reg(&p, 2);
      uint32_t k4 = agx_apple9_vir_emit_entry_reg(&p, 4);
      uint32_t k6 = agx_apple9_vir_emit_entry_reg(&p, 6);
      uint32_t m1s[2] = {k2, k4};
      uint32_t ev1 = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, m1s, 2, 0);
      uint32_t tk2 = iadd(k2, ev1);
      uint32_t sib = iadd(k4, k6);
      uint32_t cs[2] = {sib, vp};
      uint32_t col = agx_apple9_vir_emit_collect(&p, cs, 2);
      uint32_t use_o = iadd(vp, ev1 + 1);
      uint32_t pad = imm(55);
      uint32_t tk4 = iadd(k4, tk2);
      uint32_t m2s[2] = {use_o, k6};
      uint32_t ev2 = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, m2s, 2, 0);
      uint32_t keep = iadd(iadd(iadd(use_o, k6), iadd(tk4, pad)), ev2);
      uint32_t csum = iadd(col, col + 1);
      uint32_t total = iadd(keep, csum);
      ASSERT_TRUE(a9_test_add_abi_output(&p, csum, 0));
      ASSERT_TRUE(a9_test_add_abi_output(&p, total, 1));
      ASSERT_TRUE(a9_test_emit_abi_return(&p));
      a9_test_cfg_init(&p, {b0});

      auto opts = validated_opts();
      opts.skip_schedule = true;
      opts.max_gprs = 8;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      EXPECT_FALSE(res.has_spills);

      PhysVirSim sim;
      sim.gpr[0] = 1000; sim.gpr[2] = 2; sim.gpr[4] = 4; sim.gpr[6] = 6;
      sim.exec_block(p.blocks);
      EXPECT_EQ(sim.gpr[0], 1010u);
      EXPECT_EQ(sim.gpr[1], 8085u);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 2. Collect bypass vetoed when later VIR_SPLIT kills source tuple. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t a = agx_apple9_vir_emit_entry_reg(&p, 0);
      uint32_t b = agx_apple9_vir_emit_entry_reg(&p, 1);
      uint32_t c = agx_apple9_vir_emit_entry_reg(&p, 2);
      uint32_t ts[2] = {a, b};
      uint32_t tup = agx_apple9_vir_emit_collect(&p, ts, 2);
      uint32_t as[2] = {tup + 1, c};
      uint32_t alias = agx_apple9_vir_emit_collect(&p, as, 2);
      uint32_t sp = a9_test_emit_split(&p, tup, 2);
      uint32_t s0 = iadd(sp, c), s1 = iadd(sp + 1, c), clob = imm(777);
      uint32_t asum = iadd(alias, alias + 1);
      uint32_t comb = iadd(iadd(s0, s1), clob);
      ASSERT_TRUE(a9_test_add_abi_output(&p, asum, 8));
      ASSERT_TRUE(a9_test_add_abi_output(&p, comb, 9));
      ASSERT_TRUE(a9_test_emit_abi_return(&p));
      a9_test_cfg_init(&p, {b0});

      auto opts = validated_opts();
      opts.skip_schedule = true;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      PhysVirSim sim;
      sim.gpr[0] = 100; sim.gpr[1] = 200; sim.gpr[2] = 5;
      sim.exec_block(p.blocks);
      EXPECT_EQ(sim.gpr[8], 205u);
      EXPECT_EQ(sim.gpr[9], 1087u);
   }

   /* 3. Pre-split lane eviction (killed & non-killed) + cross-block diamond phi cycle. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      auto *bl = agx_apple9_block_create(&p);
      auto *br = agx_apple9_block_create(&p);
      auto *b1 = agx_apple9_block_create(&p);

      agx_apple9_block_begin(&p, b0);
      uint32_t a = agx_apple9_vir_emit_entry_reg(&p, 0);
      uint32_t b = agx_apple9_vir_emit_entry_reg(&p, 1);
      uint32_t x0 = agx_apple9_vir_emit_entry_reg(&p, 2);
      uint32_t y0 = agx_apple9_vir_emit_entry_reg(&p, 3);
      uint32_t k5 = agx_apple9_vir_emit_entry_reg(&p, 5);
      uint32_t k7 = agx_apple9_vir_emit_entry_reg(&p, 7);
      uint32_t ts[2] = {a, b};
      uint32_t tup = agx_apple9_vir_emit_collect(&p, ts, 2);
      uint32_t ms[2] = {x0, imm(7u)};
      uint32_t xw = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, ms, 2, 0);
      uint32_t ev = imm(555u);
      uint32_t xadj = iadd(xw, iadd(k5, k7));

      agx_apple9_block_begin(&p, bl);
      agx_apple9_block_begin(&p, br);
      agx_apple9_block_begin(&p, b1);
      uint32_t px = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
      uint32_t py = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
      uint32_t sp = a9_test_emit_split(&p, tup, 2);
      uint32_t out0 = iadd(iadd(iadd(sp, sp + 1), iadd(px, py)), ev);
      if (mode == 1)
         out0 = iadd(out0, iadd(tup, tup + 1));
      uint32_t out1 = isub(sp + 1, px);
      ASSERT_TRUE(a9_test_add_abi_output(&p, out0, 0));
      ASSERT_TRUE(a9_test_add_abi_output(&p, out1, 1));
      ASSERT_TRUE(a9_test_emit_abi_return(&p));

      a9_test_cfg_init(&p, {b0, bl, br, b1});
      a9_test_cfg_edge(b0, bl); a9_test_cfg_edge(b0, br);
      a9_test_cfg_edge(bl, b1); a9_test_cfg_edge(br, b1);
      auto *fx = agx_apple9_block_first_instr(b1), *fy = agx_apple9_instr_next(fx);
      fx->srcs[0] = a9_ssa(xadj); fx->srcs[1] = a9_ssa(y0);
      fy->srcs[0] = a9_ssa(y0);   fy->srcs[1] = a9_ssa(xadj);

      auto opts = validated_opts();
      opts.skip_schedule = true;
      opts.max_gprs = 9;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      EXPECT_FALSE(res.has_spills);

      auto *pb0 = p.blocks, *pbl = pb0->next, *pbr = pbl->next, *pb1 = pbr->next;
      for (unsigned arm = 0; arm < 2; ++arm) {
         PhysVirSim sim;
         sim.gpr[0] = 100; sim.gpr[1] = 200; sim.gpr[2] = 10;
         sim.gpr[3] = 30;  sim.gpr[5] = 6;   sim.gpr[7] = 7;
         sim.exec_block(pb0);
         sim.exec_block(arm == 0 ? pbl : pbr);
         sim.exec_block(pb1);
         EXPECT_EQ(sim.gpr[0], mode == 1 ? 1268u : 968u);
         EXPECT_EQ(sim.gpr[1], arm == 0 ? 117u : 170u);
      }
   }
}

TEST_F(Apple9RaTest, DeferredLoopBreakExitEdgeRestoresDivergentLanes)
{
   auto *b_entry = agx_apple9_block_create(&p);
   auto *b_hdr = agx_apple9_block_create(&p);
   auto *b_body = agx_apple9_block_create(&p);
   auto *b_pop = agx_apple9_block_create(&p);
   auto *b_break = agx_apple9_block_create(&p);
   auto *b_after = agx_apple9_block_create(&p);

   agx_apple9_block_begin(&p, b_entry);
   uint32_t limit = agx_apple9_vir_emit_entry_reg(&p, 0);
   uint32_t base = agx_apple9_vir_emit_entry_reg(&p, 1);
   uint32_t zero = imm(0), one = imm(1);

   agx_apple9_block_begin(&p, b_hdr);
   uint32_t idx_phi = agx_apple9_vir_emit_phi_canonical(&p, b_hdr, 2);
   uint32_t acc_phi = agx_apple9_vir_emit_phi_canonical(&p, b_hdr, 2);
   uint32_t rem = isub(limit, idx_phi);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_LOOP_MASK_UPDATE, &rem, 1, 0));
   ASSERT_TRUE(a9_branch(&p, AGX_APPLE9_VIR_JMP_EXEC_NONE, b_pop));

   agx_apple9_block_begin(&p, b_body);
   uint32_t acc_next = iadd(iadd(acc_phi, base), idx_phi);
   uint32_t idx_next = iadd(idx_phi, one);
   ASSERT_TRUE(a9_branch(&p, AGX_APPLE9_VIR_JMP_EXEC_ANY, b_hdr));

   agx_apple9_block_begin(&p, b_pop);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_LOOP_MASK_POP, nullptr, 0, 0));
   agx_apple9_block_begin(&p, b_break);
   agx_apple9_block_begin(&p, b_after);
   uint32_t e_acc = agx_apple9_vir_emit_phi_canonical(&p, b_after, 1);
   uint32_t e_idx = agx_apple9_vir_emit_phi_canonical(&p, b_after, 1);
   uint32_t final_out = iadd(e_acc, base);
   ASSERT_TRUE(a9_test_add_abi_output(&p, e_acc, 6));
   ASSERT_TRUE(a9_test_add_abi_output(&p, e_idx, 7));
   ASSERT_TRUE(a9_test_add_abi_output(&p, final_out, 8));
   ASSERT_TRUE(a9_test_add_abi_output(&p, e_idx, 9));
   ASSERT_TRUE(a9_test_emit_abi_return(&p));

   a9_test_cfg_init(&p, {b_entry, b_hdr, b_body, b_pop, b_break, b_after});
   a9_test_cfg_edge(b_entry, b_hdr); a9_test_cfg_edge(b_hdr, b_body);
   a9_test_cfg_edge(b_hdr, b_pop);   a9_test_cfg_edge(b_body, b_hdr);
   a9_test_cfg_edge(b_pop, b_break); a9_test_cfg_edge(b_break, b_after);

   auto *pi = agx_apple9_block_first_instr(b_hdr), *pa = agx_apple9_instr_next(pi);
   pi->srcs[0] = a9_ssa(zero); pi->srcs[1] = a9_ssa(idx_next);
   pa->srcs[0] = a9_ssa(base); pa->srcs[1] = a9_ssa(acc_next);
   auto *ea = agx_apple9_block_first_instr(b_after), *ei = agx_apple9_instr_next(ea);
   ea->srcs[0] = a9_ssa(acc_phi); ei->srcs[0] = a9_ssa(idx_phi);

   auto opts = validated_opts();
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");

   constexpr unsigned LANES = 8;
   std::array<std::array<uint32_t, AGX_APPLE9_GPR_COUNT>, LANES> gpr = {};
   uint32_t active = (1u << LANES) - 1u, saved = 0;
   for (unsigned l = 0; l < LANES; ++l) {
      gpr[l][0] = l;
      gpr[l][1] = 1000u + l * 10u;
   }
   const agx_apple9_block *cur = p.blocks;
   for (unsigned step = 0; cur && step < 256; ++step) {
      const agx_apple9_block *next = cur->next;
      bool done = false;
      agx_apple9_foreach_instr_in_block(cur, ins) {
         if (ins->op == AGX_APPLE9_VIR_LOOP_MASK_UPDATE) {
            uint32_t keep = 0;
            for (unsigned l = 0; l < LANES; ++l)
               if (((active >> l) & 1u) && gpr[l][ins->srcs[0].value])
                  keep |= (1u << l);
            saved |= active & ~keep;
            active = keep;
         } else if (ins->op == AGX_APPLE9_VIR_JMP_EXEC_NONE) {
            if (!active) { next = ins->u.cf.branch_target; break; }
         } else if (ins->op == AGX_APPLE9_VIR_JMP_EXEC_ANY) {
            if (active) { next = ins->u.cf.branch_target; break; }
         } else if (ins->op == AGX_APPLE9_VIR_LOOP_MASK_POP) {
            active |= saved; saved = 0;
         } else if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
            done = true; break;
         } else {
            for (unsigned l = 0; l < LANES; ++l) {
               if (!((active >> l) & 1u))
                  continue;
               if (ins->op == AGX_APPLE9_VIR_IMM) gpr[l][ins->dst.value] = ins->immediate;
               else if (ins->op == AGX_APPLE9_VIR_IADD) gpr[l][ins->dst.value] = gpr[l][ins->srcs[0].value] + gpr[l][ins->srcs[1].value];
               else if (ins->op == AGX_APPLE9_VIR_ISUB) gpr[l][ins->dst.value] = gpr[l][ins->srcs[0].value] - gpr[l][ins->srcs[1].value];
               else if (ins->op == AGX_APPLE9_VIR_IOR)  gpr[l][ins->dst.value] = gpr[l][ins->srcs[0].value] | gpr[l][ins->srcs[1].value];
               else if (ins->op == AGX_APPLE9_VIR_IXOR) gpr[l][ins->dst.value] = gpr[l][ins->srcs[0].value] ^ gpr[l][ins->srcs[1].value];
               else FAIL() << "unexpected op " << ins->op;
            }
         }
      }
      if (done)
         break;
      cur = next;
   }
   EXPECT_EQ(active, (1u << LANES) - 1u);
   for (unsigned l = 0; l < LANES; ++l) {
      uint32_t bv = 1000u + l * 10u, exp = bv;
      for (unsigned it = 0; it < l; ++it)
         exp += bv + it;
      EXPECT_EQ(gpr[l][8], exp + bv) << "lane " << l;
      EXPECT_EQ(gpr[l][9], l) << "lane " << l;
   }
}

TEST_F(Apple9RaTest, ScratchPrefixEntryRegsAndWide64AbiReturnSpills)
{
   /* 1. Entry regs in r1/r3 vacated safely across rotating phi cycle + spills. */
   {
      auto *be = agx_apple9_block_create(&p);
      auto *bh = agx_apple9_block_create(&p);
      auto *bb = agx_apple9_block_create(&p);
      auto *bx = agx_apple9_block_create(&p);

      agx_apple9_block_begin(&p, be);
      uint32_t in1 = agx_apple9_vir_emit_entry_reg(&p, 1);
      uint32_t in3 = agx_apple9_vir_emit_entry_reg(&p, 3);
      constexpr unsigned N = 20;
      uint32_t init[N], phi[N], nextv[N];
      agx_apple9_vir_instr *pins[N];
      for (unsigned i = 0; i < N; ++i)
         init[i] = imm(1u + i); /* 1..20 -> after 3 iters 4..23, each fits in 5 bits */
      agx_apple9_block_begin(&p, bh);
      for (unsigned i = 0; i < N; ++i) {
         phi[i] = agx_apple9_vir_emit_phi_canonical(&p, bh, 2);
         pins[i] = agx_apple9_last_instr(&p);
      }
      agx_apple9_block_begin(&p, bb);
      uint32_t one = imm(1);
      for (unsigned i = 0; i < N; ++i)
         nextv[i] = iadd(phi[(i + 1) % N], one);
      agx_apple9_block_begin(&p, bx);
      /* Bijective base-32 packing: 6 phis (30 bits) per word across r8..r11 + entry regs in r12. */
      auto pack_range = [&](unsigned lo, unsigned hi) {
         uint32_t acc = phi[lo];
         for (unsigned i = lo + 1; i < hi; ++i) {
            for (unsigned s = 0; s < 5; ++s)
               acc = iadd(acc, acc);
            acc = iadd(acc, phi[i]);
         }
         return acc;
      };
      uint32_t out0 = pack_range(0, 6);
      uint32_t out1 = pack_range(6, 12);
      uint32_t out2 = pack_range(12, 18);
      uint32_t out3 = pack_range(18, 20);
      uint32_t out4 = ixor(in1, iadd(in3, imm(1)));
      ASSERT_TRUE(a9_test_add_abi_output(&p, out0, 8));
      ASSERT_TRUE(a9_test_add_abi_output(&p, out1, 9));
      ASSERT_TRUE(a9_test_add_abi_output(&p, out2, 10));
      ASSERT_TRUE(a9_test_add_abi_output(&p, out3, 11));
      ASSERT_TRUE(a9_test_add_abi_output(&p, out4, 12));
      ASSERT_TRUE(a9_test_emit_abi_return(&p));

      a9_test_cfg_init(&p, {be, bh, bb, bx});
      a9_test_cfg_edge(be, bh); a9_test_cfg_edge(bh, bb);
      a9_test_cfg_edge(bh, bx); a9_test_cfg_edge(bb, bh);
      for (unsigned i = 0; i < N; ++i) {
         pins[i]->srcs[0] = a9_ssa(init[i]);
         pins[i]->srcs[1] = a9_ssa(nextv[i]);
      }
      auto opts = validated_opts();
      opts.max_gprs = 16;
      opts.reserved_gprs = 5;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      EXPECT_TRUE(res.has_spills);

      PhysVirSim sim;
      sim.gpr[1] = 0x11110001u; sim.gpr[3] = 0x22220003u;
      auto *pe = p.blocks, *ph = pe->next, *pbb = ph->next, *px = pbb->next;
      sim.exec_block(pe);
      for (unsigned it = 0; it < 3; ++it) { sim.exec_block(ph); sim.exec_block(pbb); }
      sim.exec_block(ph); sim.exec_block(px);
      auto exp_range = [&](unsigned lo, unsigned hi) {
         uint32_t v = 0;
         for (unsigned i = lo; i < hi; ++i)
            v = (v << 5) | (1u + ((i + 3u) % N) + 3u);
         return v;
      };
      EXPECT_EQ(sim.gpr[8], exp_range(0, 6));
      EXPECT_EQ(sim.gpr[9], exp_range(6, 12));
      EXPECT_EQ(sim.gpr[10], exp_range(12, 18));
      EXPECT_EQ(sim.gpr[11], exp_range(18, 20));
      EXPECT_EQ(sim.gpr[12], 0x11110001u ^ (0x22220003u + 1u));
   }

   /* 2. Wide 64-output VIR_ABI_RETURN with real Braun-Hack spill & reload. */
   agx_apple9_vir_finish(&p);
   agx_apple9_vir_init(&p);
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);
   uint32_t in[32], out[64], ex[20];
   for (unsigned i = 0; i < 32; ++i)
      in[i] = agx_apple9_vir_emit_entry_reg(&p, AGX_APPLE9_ABI_REG_BASE + i);
   for (unsigned i = 0; i < 64; ++i) {
      uint32_t a = in[i & 31u], b = in[(i + (i < 32u ? 7u : 13u)) & 31u];
      out[i] = i < 32u ? iadd(a, b) : ixor(a, b);
   }
   for (unsigned i = 0; i < 20; ++i)
      ex[i] = ixor(out[i], out[63 - i]);
   uint32_t acc = ex[0];
   for (unsigned i = 1; i < 20; ++i)
      acc = ixor(acc, ex[i]);
   out[0] = acc;
   for (unsigned i = 0; i < 64; ++i)
      ASSERT_TRUE(a9_test_add_abi_output(&p, out[i], AGX_APPLE9_ABI_REG_BASE + i));
   ASSERT_TRUE(a9_test_emit_abi_return(&p));
   a9_test_cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.max_gprs = 72;
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
   EXPECT_TRUE(res.has_spills);

   PhysVirSim sim;
   uint32_t ein[32], eout[64];
   for (unsigned i = 0; i < 32; ++i) {
      ein[i] = 0x100000u + i * 0x1021u + i * i * 37u;
      sim.gpr[AGX_APPLE9_ABI_REG_BASE + i] = ein[i];
   }
   sim.exec_block(p.blocks);
   for (unsigned i = 0; i < 64; ++i) {
      uint32_t a = ein[i & 31u], b = ein[(i + (i < 32u ? 7u : 13u)) & 31u];
      eout[i] = i < 32u ? (a + b) : (a ^ b);
   }
   uint32_t eacc = 0;
   for (unsigned i = 0; i < 20; ++i)
      eacc ^= (eout[i] ^ eout[63 - i]);
   eout[0] = eacc;
   for (unsigned i = 0; i < 64; ++i)
      EXPECT_EQ(sim.gpr[AGX_APPLE9_ABI_REG_BASE + i], eout[i]) << "i=" << i;
   EXPECT_GT(verify_pack_all(&p), 0u);
}

TEST_F(Apple9RaTest, SpillTupleRematHoistRepairSsaAndCoalesce)
{
   struct ScopedSpillState {
      apple9_ra_spill_state st;
      ScopedSpillState() { apple9_ra_spill_state_init(&st); }
      ~ScopedSpillState() { apple9_ra_spill_state_finish(&st); }
   };

   /* 1. Multi-word tuple spill + contiguous slot coloring. */
   {
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t s[10];
      for (unsigned i = 0; i < 10; ++i)
         s[i] = get_sr(i);
      uint32_t q0 = agx_apple9_vir_emit_collect(&p, &s[0], 4);
      uint32_t q1 = agx_apple9_vir_emit_collect(&p, &s[4], 4);
      uint32_t pr = agx_apple9_vir_emit_collect(&p, &s[8], 2);
      uint32_t sp_p = a9_test_emit_split(&p, pr, 2);
      uint32_t sp_1 = a9_test_emit_split(&p, q1, 4);
      uint32_t sp_0 = a9_test_emit_split(&p, q0, 4);
      agx_apple9_last_instr(&p)->dst.dead_mask = 1u << 1;
      a9_test_set_output(&p, iadd(iadd(iadd(sp_p, sp_p + 1), iadd(sp_1, sp_1 + 3)),
                                  iadd(sp_0, sp_0 + 2)));
      a9_test_cfg_init(&p, {b0});

      ScopedSpillState scoped;
      auto &st = scoped.st;
      auto opts = apple9_ra_spill_default_options();
      opts.max_gprs = 10u + APPLE9_RA_SPILL_RESERVED_GPRS;
      ASSERT_TRUE(apple9_ra_spill(&p, &st, &opts));
      EXPECT_TRUE(st.has_spills);
      apple9_ra_validate_error err = {};
      EXPECT_TRUE(apple9_ra_validate_ssa(&p, &err)) << err.message;

      std::vector<uint32_t> slot(p.value_count, UINT32_MAX);
      unsigned fw = 0;
      ASSERT_TRUE(apple9_ra_spill_coalesce_color_ex(&p, &st, slot.data(), &fw, nullptr));
      bool saw_tuple = false;
      for (unsigned v = 0; v < p.value_count; ++v) {
         if (!apple9_ra_value_is_mem(&st, v))
            continue;
         unsigned w = apple9_ra_value_width(&st, v);
         for (unsigned c = 1; c < w; ++c)
            EXPECT_EQ(slot[v + c], slot[v] + c);
         saw_tuple |= (w > 1);
      }
      EXPECT_TRUE(saw_tuple);
   }

   /* 2. Immediate leaf remat achieves 0 spills; non-leaf values still spill. */
   for (bool spill_required : {false, true}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t ex[10];
      for (unsigned i = 0; i < 10; ++i)
         ex[i] = spill_required ? get_sr(i) : imm(i + 1);
      uint32_t acc = ex[9];
      for (int i = 8; i >= 0; --i)
         acc = iadd(acc, ex[i]);
      a9_test_set_output(&p, acc);
      a9_test_cfg_init(&p, {b0});

      ScopedSpillState scoped;
      auto &st = scoped.st;
      auto opts = apple9_ra_spill_default_options();
      opts.max_gprs = spill_required ? (5u + APPLE9_RA_SPILL_RESERVED_GPRS) : 6u;
      opts.remat_only = !spill_required;
      opts.reserved_gprs = 0;
      ASSERT_TRUE(apple9_ra_spill(&p, &st, &opts));
      EXPECT_EQ(st.has_spills, spill_required);
   }

   /* 3. Loop-invariant spill hoisting moves stores from loop into preheader. */
   auto run_hoist = [&](bool enable) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *pre = agx_apple9_block_create(&p);
      auto *hdr = agx_apple9_block_create(&p);
      auto *bdy = agx_apple9_block_create(&p);
      auto *ext = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, pre);
      uint32_t inv[4];
      for (unsigned i = 0; i < 4; ++i) inv[i] = get_sr(i);
      uint32_t ia = get_sr(10);
      agx_apple9_block_begin(&p, hdr);
      uint32_t ap = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);
      auto *phi = agx_apple9_last_instr(&p);
      agx_apple9_block_begin(&p, bdy);
      uint32_t loc[5], na = ap;
      for (unsigned i = 0; i < 5; ++i) { loc[i] = get_sr(20 + i); na = iadd(na, loc[i]); }
      for (unsigned i = 0; i < 4; ++i) na = iadd(na, inv[i]);
      agx_apple9_block_begin(&p, ext);
      uint32_t out = ap;
      for (unsigned i = 0; i < 4; ++i) out = iadd(out, inv[i]);
      a9_test_set_output(&p, out);
      a9_test_cfg_init(&p, {pre, hdr, bdy, ext});
      a9_test_cfg_edge(pre, hdr); a9_test_cfg_edge(hdr, bdy);
      a9_test_cfg_edge(hdr, ext); a9_test_cfg_edge(bdy, hdr);
      phi->srcs[0] = a9_ssa(ia); phi->srcs[1] = a9_ssa(na);

      ScopedSpillState scoped;
      auto &st = scoped.st;
      auto opts = apple9_ra_spill_default_options();
      opts.max_gprs = 5u + APPLE9_RA_SPILL_RESERVED_GPRS;
      opts.hoist_loop_invariant = enable;
      EXPECT_TRUE(apple9_ra_spill(&p, &st, &opts));
      auto cnt = [&](agx_apple9_block *blk) {
         unsigned n = 0;
         agx_apple9_foreach_instr_in_block(blk, I)
            n += (I->op == AGX_APPLE9_VIR_MOV && apple9_ra_value_is_mem(&st, I->dst.value) &&
                  !apple9_ra_value_is_mem(&st, I->srcs[0].value));
         return n;
      };
      return std::pair<unsigned, unsigned>{cnt(pre), cnt(hdr) + cnt(bdy)};
   };
   auto no_h = run_hoist(false), yes_h = run_hoist(true);
   EXPECT_LT(yes_h.second, no_h.second);
   EXPECT_GT(yes_h.first, no_h.first);

   /* 4. Braun SSA repair over diamond, loop, and 16-pred sideband PHI. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      agx_apple9_block *tr[31];
      for (unsigned i = 0; i < 31; ++i) tr[i] = agx_apple9_block_create(&p);
      auto *mg = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, tr[0]);
      uint32_t x = imm(0);
      for (unsigned i = 1; i < 15; ++i) agx_apple9_block_begin(&p, tr[i]);
      for (unsigned k = 0; k < 16; ++k) {
         agx_apple9_block_begin(&p, tr[15 + k]);
         if (k == 0 || k == 13) {
            ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, 100 + k));
            agx_apple9_last_instr(&p)->dst = a9_dst_ssa(x, 1);
         }
      }
      agx_apple9_block_begin(&p, mg);
      a9_test_set_output(&p, iadd(x, x));
      std::vector<agx_apple9_block *> all(tr, tr + 31);
      all.push_back(mg);
      for (unsigned i = 0; i < all.size(); ++i) {
         all[i]->cfg_active = true;
         all[i]->cfg_index = i;
      }
      p.num_cfg_blocks = all.size();
      for (unsigned i = 0; i < 15; ++i) {
         a9_test_cfg_edge(tr[i], tr[2 * i + 1]);
         a9_test_cfg_edge(tr[i], tr[2 * i + 2]);
      }
      for (unsigned i = 15; i < 31; ++i)
         a9_test_cfg_edge(tr[i], mg);
      ASSERT_TRUE(apple9_ra_repair_ssa(&p, nullptr, false));
      apple9_ra_validate_error err = {};
      EXPECT_TRUE(apple9_ra_validate_ssa(&p, &err)) << err.message;
      auto *phi = agx_apple9_block_first_instr(mg);
      ASSERT_EQ(phi->op, AGX_APPLE9_VIR_PHI);
      EXPECT_EQ(agx_apple9_vir_nr_srcs(phi), 16u);
      EXPECT_NE(phi->ext_srcs, nullptr);
   }

   /* 5. Disjoint spill slots coalesce to 1 word; returning atomic reserves 16B (4 words). */
   for (bool returning_atomic : {false, true}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t x = imm(7), one = imm(1), res_a = AGX_APPLE9_VREG_INVALID;
      ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
         &p, 0, x, &one, 1, AGX_APPLE9_ATOMIC_ADD, !returning_atomic, &res_a));
      EXPECT_EQ(apple9_ra_spill_base_words(&p), returning_atomic ? 4u : 0u);

      ScopedSpillState scoped;
      auto &st = scoped.st;
      uint32_t acc = x;
      for (unsigned i = 0; i < 4; ++i) {
         uint32_t m = a9_test_emit_mov(&p, acc);
         ASSERT_TRUE(apple9_ra_spill_state_ensure(&st, p.value_count));
         BITSET_SET(st.is_mem, m);
         acc = iadd(a9_test_emit_mov(&p, m), x);
      }
      a9_test_set_output(&p, acc);
      a9_test_cfg_init(&p, {b0});
      std::vector<uint32_t> slot(p.value_count, UINT32_MAX);
      unsigned fw = 0;
      ASSERT_TRUE(apple9_ra_spill_coalesce_color_ex(&p, &st, slot.data(), &fw, nullptr));
      EXPECT_EQ(fw, returning_atomic ? 5u : 1u);
      EXPECT_EQ(apple9_ra_spill_scratch_bytes(&p, fw), returning_atomic ? 32u : 16u);
   }
}

TEST_F(Apple9RaTest, WaveR9ScoreboardSlotScanEvictionAndLegalizer)
{
   const char *reason = nullptr;

   /* 1. Ascending 1..6 for PUB_MOV vs descending 6..1 for non-pub + exact self-slot eviction wait. */
   {
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      auto pub = a9_mk(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(0, 1), {a9_gpr(0)}, 0, 0,
                       AGX_APPLE9_SCOREBOARD_SLOT_AUTO);
      auto *pub_ins = agx_apple9_vir_append_to_block(&p, b0, &pub);
      std::vector<agx_apple9_vir_instr *> atomics;
      for (unsigned k = 0; k < 7; ++k) {
         auto at = a9_mk(AGX_APPLE9_VIR_DEVICE_ATOMIC, a9_dst_gpr(4 + k, 1),
                         {a9_gpr(0), a9_gpr(1)}, k, 0, AGX_APPLE9_SCOREBOARD_SLOT_AUTO);
         at.u.mem.bits = 32; at.u.mem.components = 1;
         at.u.mem.atomic_op = AGX_APPLE9_ATOMIC_ADD;
         atomics.push_back(agx_apple9_vir_append_to_block(&p, b0, &at));
      }
      for (unsigned k = 0; k < 7; ++k) {
         auto u = a9_mk(AGX_APPLE9_VIR_IADD, a9_dst_gpr(20 + k, 1), {a9_gpr(4 + k), a9_gpr(0)});
         agx_apple9_vir_append_to_block(&p, b0, &u);
      }
      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      EXPECT_EQ(pub_ins->producer_scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_1);
      EXPECT_EQ(atomics[0]->producer_scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_6);
      EXPECT_EQ(atomics[1]->producer_scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_5);
      uint8_t pending_slots = agx_apple9_slot_mask(pub_ins->producer_scoreboard_slot);
      unsigned evict_count = 0;
      for (auto *a : atomics) {
         uint8_t bit = agx_apple9_slot_mask(a->producer_scoreboard_slot);
         if (pending_slots & bit) {
            /* Reusing an already-pending slot MUST wait on that exact slot bit alone. */
            EXPECT_EQ(a->wait_mask, bit);
            ++evict_count;
         } else {
            EXPECT_EQ(a->wait_mask, 0u);
         }
         pending_slots |= bit;
      }
      EXPECT_GE(evict_count, 2u);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 2. agx_apple9_legalize_waits(): coalesce WAIT+IMM, keep promoted FADD inline,
    *    split multi-slot INDEX (FMIN, TEX_14B) & NONE (HALT) into 2B WAITs. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      auto add_i = [&](const agx_apple9_vir_instr &ins) {
         ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &ins), nullptr);
      };
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_WAIT, nullptr, 0, 0x01));
      add_i(a9_mk(AGX_APPLE9_VIR_IMM, a9_dst_gpr(2, 1), {}, 0, 0x04));
      add_i(a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(3, 1), {a9_gpr(2), a9_gpr(2)}, 0, 0x09));
      add_i(a9_mk(AGX_APPLE9_VIR_FMIN, a9_dst_gpr(4, 1), {a9_gpr(2), a9_gpr(3)}, 0, 0x06));
      add_i(a9_mk(AGX_APPLE9_VIR_TEXTURE_SAMPLE, a9_dst_gpr(8, 4), {a9_pub(0), a9_pub(1)}, 0, 0x12, 2));
      add_i(a9_mk(AGX_APPLE9_VIR_HALT, a9_dst_none(), {}, 0, 0x20));

      ASSERT_TRUE(agx_apple9_legalize_waits(&p, &reason)) << (reason ?: "");
      const struct {
         enum agx_apple9_vir_opcode op;
         uint8_t wait_mask;
         uint32_t wait_imm;
      } expected[] = {
         {AGX_APPLE9_VIR_WAIT, 0x00, 0x05},
         {AGX_APPLE9_VIR_IMM, 0x00, 0},
         {AGX_APPLE9_VIR_FADD, 0x09, 0},
         {AGX_APPLE9_VIR_WAIT, 0x00, 0x06},
         {AGX_APPLE9_VIR_FMIN, 0x00, 0},
         {AGX_APPLE9_VIR_WAIT, 0x00, 0x12},
         {AGX_APPLE9_VIR_TEXTURE_SAMPLE, 0x00, 0},
         {AGX_APPLE9_VIR_WAIT, 0x00, 0x20},
         {AGX_APPLE9_VIR_HALT, 0x00, 0},
      };
      ASSERT_EQ(p.instruction_count, sizeof(expected) / sizeof(expected[0]));
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         const auto *ins = a9_test_instr(&p, i);
         EXPECT_EQ(ins->op, expected[i].op) << "i=" << i;
         EXPECT_EQ(ins->wait_mask, expected[i].wait_mask) << "i=" << i;
         if (expected[i].op == AGX_APPLE9_VIR_WAIT) {
            EXPECT_EQ(ins->immediate, expected[i].wait_imm) << "i=" << i;
         }
      }
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 3. Unconsumed SPILL_STORE -> 2B WAIT; coalesced self-copy -> 2B WAIT on exact producer slot. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      auto st = a9_mk(AGX_APPLE9_VIR_SPILL_STORE, a9_dst_none(), {a9_gpr(0)}, 0, 0,
                      AGX_APPLE9_SCOREBOARD_SLOT_AUTO);
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &st), nullptr);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_WAIT, nullptr, 0, 0x04));
      p.scratch_size = 16;
      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      unsigned slot = a9_test_instr(&p, 0)->producer_scoreboard_slot;
      EXPECT_EQ(slot, AGX_APPLE9_SCOREBOARD_SLOT_1);
      unsigned wmask = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins)
         if (ins->op == AGX_APPLE9_VIR_WAIT) wmask |= ins->immediate;
      EXPECT_EQ(wmask & (0x04u | agx_apple9_slot_mask(slot)), 0x04u | agx_apple9_slot_mask(slot));

      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      auto sr = a9_mk(AGX_APPLE9_VIR_GET_SR, a9_dst_gpr(8, 1), {}, 0x109c, 0,
                      AGX_APPLE9_SCOREBOARD_SLOT_AUTO);
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &sr), nullptr);
      for (int k = 0; k < 2; ++k) {
         auto sc = a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_gpr(8, 1), {a9_gpr(8), a9_gpr(8)});
         ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &sc), nullptr);
      }
      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      ASSERT_EQ(p.instruction_count, 2u);
      unsigned sr_slot = a9_test_instr(&p, 0)->producer_scoreboard_slot;
      ASSERT_NE(sr_slot, 0u);
      EXPECT_EQ(a9_test_instr(&p, 1)->op, AGX_APPLE9_VIR_WAIT);
      EXPECT_EQ(a9_test_instr(&p, 1)->immediate, agx_apple9_slot_mask(sr_slot));
   }
}

TEST_F(Apple9RaTest, IandnSafetyAtomicInlineWaitCfgFenceAndAcquireBarrier)
{
   const char *reason = nullptr;

   /* 1. IANDN with two simultaneously pending producers on distinct slots:
    *    (a) src[0]=imm, src[1]=ld while unrelated atomic p0 is pending -> never commutes, waits only on ld_slot.
    *    (b) src[0]=p0, src[1]=ld (both pending on distinct slots) -> preserves order and waits on both slots. */
   for (bool both_pending : {false, true}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t a = imm(0x0f0f), idx = imm(0), one = imm(1), p0 = AGX_APPLE9_VREG_INVALID;
      ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
         &p, 1, idx, &one, 1, AGX_APPLE9_ATOMIC_ADD, false, &p0));
      uint32_t ld = dev_load(0, idx);
      uint32_t iandn_v = a9_alu2(&p, AGX_APPLE9_VIR_IANDN, both_pending ? p0 : a, ld, 0);
      uint32_t out = both_pending ? iandn_v : iadd(iandn_v, p0);
      a9_test_set_output(&p, out);
      a9_test_cfg_init(&p, {b0});
      auto opts = validated_opts();
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      unsigned p0_reg = UINT_MAX, p0_slot = 0, ld_reg = UINT_MAX, ld_slot = 0;
      uint8_t pending = 0, imm_prev_wait = 0;
      bool saw_iandn = false;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_IANDN) {
            saw_iandn = true;
            ASSERT_NE(p0_slot, 0u);
            ASSERT_NE(ld_slot, 0u);
            EXPECT_NE(p0_slot, ld_slot);
            uint8_t p0_bit = agx_apple9_slot_mask(p0_slot);
            uint8_t ld_bit = agx_apple9_slot_mask(ld_slot);
            EXPECT_EQ(ins->srcs[1].value, ld_reg);
            if (both_pending) {
               /* Both producers must still be live/pending at IANDN (or retired solely
                * by the immediately preceding standalone WAIT emitted for IANDN). */
               EXPECT_EQ(ins->srcs[0].value, p0_reg);
               uint8_t both = p0_bit | ld_bit;
               EXPECT_EQ((pending | imm_prev_wait) & both, both);
               EXPECT_EQ((imm_prev_wait | ins->wait_mask) & both, both);
            } else {
               /* Both producers are still pending at IANDN; IANDN waits inline strictly
                * on ld_slot (src[1]) while leaving unrelated p0_slot pending for IADD. */
               EXPECT_NE(ins->srcs[0].value, ld_reg);
               EXPECT_EQ(imm_prev_wait, 0u);
               EXPECT_EQ(pending & (p0_bit | ld_bit), p0_bit | ld_bit);
               EXPECT_EQ(ins->wait_mask, ld_bit);
            }
            pending &= ~ins->wait_mask;
            imm_prev_wait = 0;
            continue;
         }
         if (ins->op == AGX_APPLE9_VIR_WAIT) {
            uint8_t w = ins->immediate & 0x3fu;
            /* Only count a WAIT immediately before IANDN (after both producers issued). */
            imm_prev_wait = (!saw_iandn && p0_slot && ld_slot) ? (imm_prev_wait | w) : 0;
            pending &= ~w;
            continue;
         }
         imm_prev_wait = 0;
         pending &= ~ins->wait_mask;
         if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) {
            p0_reg = ins->dst.value;
            p0_slot = ins->producer_scoreboard_slot;
            pending |= agx_apple9_slot_mask(p0_slot);
         } else if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
            ld_reg = ins->dst.value;
            ld_slot = ins->producer_scoreboard_slot;
            pending |= agx_apple9_slot_mask(ld_slot);
         }
      }
      EXPECT_TRUE(saw_iandn);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 2. DEVICE_ATOMIC folds pending load wait inline into DEP_MASK_12_17 (0 WAIT). */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t idx = imm(0), val = dev_load(0, idx), res_v = AGX_APPLE9_VREG_INVALID;
      ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
         &p, 1, idx, &val, 1, AGX_APPLE9_ATOMIC_ADD, false, &res_v));
      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 2, idx, &res_v, 1, 32));
      a9_test_cfg_init(&p, {b0});
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");
      unsigned ld_slot = 0, at_wait = 0, waits = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         waits += (ins->op == AGX_APPLE9_VIR_WAIT);
         if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD) ld_slot = ins->producer_scoreboard_slot;
         if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) at_wait = ins->wait_mask;
      }
      EXPECT_EQ(waits, 0u);
      EXPECT_EQ(at_wait, agx_apple9_slot_mask(ld_slot));
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 3. CFG image fence fixpoint across conditional branch + reused load wait. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p), *b1 = agx_apple9_block_create(&p);
      auto *b2 = agx_apple9_block_create(&p), *b3 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t gid = get_sr(0xa0), zero = imm(0);
      uint32_t xy[2] = {gid, zero}, rgba[4] = {gid, zero, zero, zero};
      ASSERT_TRUE(agx_apple9_vir_emit_image_store_ex(&p, xy, rgba, zero, 0, 32, false));
      ASSERT_TRUE(a9_branch(&p, AGX_APPLE9_VIR_JMP_EXEC_NONE, b2));
      agx_apple9_block_begin(&p, b1);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_DEVICE_FENCE, nullptr, 0, AGX_APPLE9_FENCE_IMAGE_WRITE));
      agx_apple9_block_begin(&p, b2);
      agx_apple9_block_begin(&p, b3);
      uint32_t vals[6];
      for (unsigned k = 0; k < 5; ++k)
         ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
            &p, k + 1, gid, &zero, 1, AGX_APPLE9_ATOMIC_ADD, false, &vals[k]));
      vals[5] = dev_load(6, gid);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_DEVICE_FENCE, nullptr, 0, AGX_APPLE9_FENCE_IMAGE_WRITE));
      uint32_t acc = vals[0];
      for (unsigned k = 1; k < 6; ++k) acc = iadd(acc, vals[k]);
      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &acc, 1, 32));
      a9_test_cfg_init(&p, {b0, b1, b2, b3});
      a9_test_cfg_edge(b0, b1); a9_test_cfg_edge(b0, b2);
      a9_test_cfg_edge(b1, b3); a9_test_cfg_edge(b2, b3);

      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");
      unsigned img_slot = 0, fences = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_IMAGE_STORE)
            img_slot = ins->producer_scoreboard_slot;
         if (ins->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
             ins->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE) {
            ++fences;
            EXPECT_NE(ins->wait_mask & agx_apple9_slot_mask(img_slot), 0u);
         }
      }
      EXPECT_EQ(fences, 2u);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 4. Cross-domain acquire barrier orders DEVICE_LOAD <-> SHARED_LOAD. */
   for (unsigned dir = 0; dir < 2; ++dir) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t gid = get_sr(0xa0);
      uint32_t first = dir == 0 ? dev_load(1, gid)
                                : a9_emit_local_load(&p, false, gid, 0, 1, 32);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_DEVICE_FENCE, nullptr, 0, AGX_APPLE9_FENCE_COMPILER_BARRIER));
      uint32_t second = dir == 0 ? a9_emit_local_load(&p, false, gid, 0, 1, 32)
                                 : dev_load(1, gid);
      uint32_t sum = iadd(first, second);
      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &sum, 1, 32));
      a9_test_cfg_init(&p, {b0});
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");

      auto op1 = dir == 0 ? AGX_APPLE9_VIR_DEVICE_LOAD : AGX_APPLE9_VIR_SHARED_LOAD;
      auto op2 = dir == 0 ? AGX_APPLE9_VIR_SHARED_LOAD : AGX_APPLE9_VIR_DEVICE_LOAD;
      unsigned slot1 = 0;
      bool waited = false, seen2 = false;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == op1 && !slot1)
            slot1 = ins->producer_scoreboard_slot;
         if (slot1 && !seen2) {
            if (ins->op == AGX_APPLE9_VIR_WAIT && (ins->immediate & agx_apple9_slot_mask(slot1)))
               waited = true;
            if (ins->op == op2) {
               if (ins->wait_mask & agx_apple9_slot_mask(slot1))
                  waited = true;
               seen2 = true;
            }
         }
      }
      EXPECT_TRUE(seen2 && waited) << "dir=" << dir;
      EXPECT_GT(verify_pack_all(&p), 0u);
   }
}

TEST_F(Apple9RaTest, ZeroHi16RaCoalesceExpandGuardsAndPreStoreFence)
{
   const char *reason = nullptr;

   /* 1. ZERO_HI16 RA coalesces killed src0 in-place and copies live-through src0 cleanly. */
   for (bool keep_src : {false, true}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t sr = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0xa4);
      auto *sr_ins = agx_apple9_block_last_instr(b0);
      sr_ins->u.sr.is_16bit = true;
      sr_ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
      uint32_t z = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ZERO_HI16, &sr, 1, 0);
      uint32_t out = keep_src ? iadd(z, sr) : a9_alu2(&p, AGX_APPLE9_VIR_IXOR, z, imm(1), 0);
      a9_test_set_output(&p, out);
      a9_test_cfg_init(&p, {b0});
      auto opts = validated_opts();
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      unsigned z_count = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_ZERO_HI16) {
            EXPECT_EQ(ins->dst.value, ins->srcs[0].value);
            ++z_count;
         }
      }
      EXPECT_EQ(z_count, 1u);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 2. Post-expand invariants: schedule_physical rejects unexpanded pseudos,
    *    and expand_pseudos uniformly rejects nonzero wait_mask on PAIR/TEXTURE_COORDS. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      auto ph = a9_mk(AGX_APPLE9_VIR_PACK_HALF_2X16, a9_dst_gpr(4, 1), {a9_gpr(1), a9_gpr(2)});
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &ph), nullptr);
      EXPECT_FALSE(agx_apple9_schedule_physical(&p, &reason));

      for (auto layout : {AGX_APPLE9_PUB_LAYOUT_PAIR, AGX_APPLE9_PUB_LAYOUT_TEXTURE_COORDS}) {
         agx_apple9_vir_finish(&p);
         agx_apple9_vir_init(&p);
         b0 = agx_apple9_block_create(&p);
         agx_apple9_block_begin(&p, b0);
         auto pt = a9_mk(AGX_APPLE9_VIR_PUBLICATION_TUPLE, a9_dst_pub(0, 2),
                         layout == AGX_APPLE9_PUB_LAYOUT_PAIR
                            ? std::initializer_list<a9_src>{a9_gpr(1), a9_gpr(2)}
                            : std::initializer_list<a9_src>{a9_gpr(1), a9_gpr(2), a9_gpr(3)},
                         0, 0x01);
         pt.u.pub.layout = layout;
         ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &pt), nullptr);
         EXPECT_FALSE(agx_apple9_expand_pseudos(&p, &reason));
      }
   }

   /* 3. Pre-store FENCE_IMAGE_WRITE before first IMAGE_STORE stays wait_mask == 0 (07 04). */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t gid = get_sr(0xa0), zero = imm(0);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_DEVICE_FENCE, nullptr, 0, AGX_APPLE9_FENCE_IMAGE_WRITE));
      uint32_t xy[2] = {gid, zero}, rgba[4] = {gid, zero, zero, zero};
      ASSERT_TRUE(agx_apple9_vir_emit_image_store_ex(&p, xy, rgba, zero, 0, 32, false));
      a9_test_cfg_init(&p, {b0});
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");
      bool saw_fence = false;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
             ins->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE) {
            EXPECT_EQ(ins->wait_mask, 0u);
            saw_fence = true;
         }
      }
      EXPECT_TRUE(saw_fence);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 4. LRU cr0..cr255 reuse under >128 simultaneous in-flight textures (no handoff IORs). */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t c = get_sr(0xa0);
      uint32_t coords[2] = {c, c};
      uint32_t acc = imm(0);
      uint32_t texes[140];
      for (unsigned k = 0; k < 140; ++k) {
         texes[k] = a9_tex_2d(&p, coords, true, 0, 0, 0);
         ASSERT_NE(texes[k], AGX_APPLE9_VREG_INVALID);
      }
      for (unsigned k = 0; k < 140; ++k)
         acc = iadd(acc, texes[k]);
      a9_test_set_output(&p, acc);
      a9_test_cfg_init(&p, {b0});
      auto opts = validated_opts();
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      EXPECT_LE(p.publication_count, AGX_APPLE9_PUBLICATION_COUNT);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 5. MESH_SUBMIT_{CHANNEL,SCALAR} fixed slot-1 async tracking & inline fence wait. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      auto emit_phys = [&](agx_apple9_vir_instr ins) {
         ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &ins), nullptr);
      };
      agx_apple9_vir_instr mc = {};
      mc.op = AGX_APPLE9_VIR_MESH_CONTROL;
      mc.dst = a9_dst_none();
      mc.nr_srcs = 2;
      mc.srcs[0] = a9_gpr(4);
      mc.srcs[0].half = 1;
      mc.srcs[0].kill = 1;
      mc.srcs[1] = a9_gpr(5);
      mc.srcs[1].half = 1;
      mc.srcs[1].kill = 1;
      emit_phys(mc);

      agx_apple9_vir_instr mch = {};
      mch.op = AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL;
      mch.dst = a9_dst_none();
      mch.nr_srcs = 2;
      mch.srcs[0] = a9_gpr(6);
      mch.srcs[0].kill = 1;
      mch.srcs[1] = a9_gpr(7);
      mch.srcs[1].kill = 1;
      mch.mesh_release = 1;
      emit_phys(mch);

      agx_apple9_vir_instr fence = {};
      fence.op = AGX_APPLE9_VIR_DEVICE_FENCE;
      fence.dst = a9_dst_none();
      fence.immediate = AGX_APPLE9_FENCE_DEVICE;
      emit_phys(fence);

      agx_apple9_vir_instr msc = {};
      msc.op = AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR;
      msc.dst = a9_dst_none();
      msc.nr_srcs = 2;
      msc.srcs[0] = a9_gpr(8);
      msc.srcs[0].kill = 1;
      msc.srcs[1] = a9_gpr(9);
      msc.srcs[1].kill = 1;
      emit_phys(msc);

      agx_apple9_vir_instr halt = {};
      halt.op = AGX_APPLE9_VIR_HALT;
      halt.dst = a9_dst_none();
      emit_phys(halt);

      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      unsigned standalone_waits = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_MESH_CONTROL)
            EXPECT_EQ(ins->producer_scoreboard_slot, 1u);
         else if (ins->op == AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL) {
            EXPECT_EQ(ins->wait_mask, 0x01u);
            EXPECT_EQ(ins->producer_scoreboard_slot, 1u);
         } else if (ins->op == AGX_APPLE9_VIR_DEVICE_FENCE) {
            EXPECT_EQ(ins->wait_mask, 0x01u);
         } else if (ins->op == AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR) {
            EXPECT_EQ(ins->wait_mask, 0u);
            EXPECT_EQ(ins->producer_scoreboard_slot, 1u);
         } else if (ins->op == AGX_APPLE9_VIR_WAIT) {
            EXPECT_EQ(ins->immediate, 0x01u);
            standalone_waits++;
         }
      }
      /* Only HALT (which has no inline wait field) needs a 2B WAIT(0x01)
       * to drain the trailing unfenced MESH_SUBMIT_SCALAR. */
      EXPECT_EQ(standalone_waits, 1u);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 6. Full 96-GPR allocation and >92-GPR emergency spill_headroom retry. */
   {
      auto build_headroom_shader = [&]() {
         agx_apple9_vir_finish(&p);
         agx_apple9_vir_init(&p);
         auto *b0 = agx_apple9_block_create(&p);
         agx_apple9_block_begin(&p, b0);
         uint32_t idx = get_sr(0xa0);
         /* Produce a contiguous vec4 tuple via DEVICE_LOAD so pre-RA tuple
          * canonicalization needs 0 VIR_COLLECTs. Spilling across 96 live GPRs
          * reloads its lanes separately, forcing post-spill re-collection to
          * exceed 96 GPRs at headroom=0 and triggering the emergency retry. */
         agx_apple9_device_load_contract dlc = {
            .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
            .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
         };
         uint32_t dl = a9_emit_device_load(&p, 0, idx, 4, 32, &dlc);
         constexpr unsigned kLive = 94;
         uint32_t vals[kLive];
         for (unsigned i = 0; i < kLive; ++i)
            vals[i] = iadd(idx, imm(i + 1u));
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
            &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0,
            AGX_APPLE9_WORKGROUP_BARRIER_SHARED));
         /* Touch vals[] twice so Braun-Hack keeps vals[] hot and spills the
          * farther-used dl[0..3] lanes individually, then reloads them right at
          * DEVICE_STORE while 93 GPRs are live (forcing post-spill re-collect
          * to exceed 96 GPRs at headroom=0). */
         uint32_t acc = vals[0];
         for (unsigned i = 1; i < kLive; ++i)
            acc = iadd(acc, vals[i]);
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
            &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0,
            AGX_APPLE9_WORKGROUP_BARRIER_SHARED));
         for (unsigned i = 0; i < kLive; ++i)
            acc = iadd(acc, vals[i]);
         uint32_t st[5] = {dl, dl + 1, dl + 2, dl + 3, idx};
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
            &p, AGX_APPLE9_VIR_DEVICE_STORE, st, 5, 0));
         auto *si = agx_apple9_last_instr(&p);
         si->u.mem.bits = 32;
         si->u.mem.components = 4;
         for (unsigned i = 0; i < kLive; ++i)
            acc = iadd(acc, vals[i]);
         for (unsigned c = 0; c < 4; ++c)
            acc = iadd(acc, dl + c);
         a9_test_set_output(&p, acc);
         a9_test_cfg_init(&p, {b0});
      };

      /* Single-pass headroom=0 hits the post-spill tuple budget and sets
       * needs_spill_headroom; agx_apple9_allocate_shared() must clone, retry
       * with spill_headroom, and pack cleanly. */
      build_headroom_shader();
      auto opts = validated_opts();
      opts.max_gprs = 0;
      opts.spill_headroom = 0;
      apple9_ra_assign_result res = {};
      EXPECT_FALSE(apple9_ra_allocate_native(&p, &opts, &res));
      EXPECT_TRUE(res.needs_spill_headroom);

      build_headroom_shader();
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");
      EXPECT_GT(p.scratch_size, 0u);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }
}

TEST_F(Apple9RaTest, WorkgroupBarrierDrainsSharedAndDeviceOps)
{
   const char *reason = nullptr;

   /* 1. SHARED_LOAD, SHARED_ATOMIC, and DEVICE_LOAD before WORKGROUP_BARRIER
    *    (SHARED 0x0961 and NONE 0x0941) must drain inline into the barrier's
    *    wait_mask even when the loaded value is only consumed after the
    *    barrier (preventing cross-warp WAR/RAW/WAW races with other warps). */
   const unsigned barrier_modes[2] = {
      AGX_APPLE9_WORKGROUP_BARRIER_SHARED,
      AGX_APPLE9_WORKGROUP_BARRIER_NONE,
   };
   for (unsigned bmode : barrier_modes) {
      for (unsigned kind = 0; kind < 3; ++kind) {
         agx_apple9_vir_finish(&p);
         agx_apple9_vir_init(&p);
         auto *b0 = agx_apple9_block_create(&p);
         agx_apple9_block_begin(&p, b0);
         uint32_t gid = get_sr(0xa0);
         uint32_t zero = imm(0);
         uint32_t loaded = AGX_APPLE9_VREG_INVALID;
         agx_apple9_vir_opcode prod_op = AGX_APPLE9_VIR_SHARED_LOAD;
         if (kind == 0) {
            loaded = a9_emit_local_load(&p, false, gid, 0, 1, 32);
            prod_op = AGX_APPLE9_VIR_SHARED_LOAD;
         } else if (kind == 1) {
            uint32_t srcs[2] = {zero, gid};
            loaded = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SHARED_ATOMIC,
                                         srcs, 2, 0);
            ASSERT_NE(loaded, AGX_APPLE9_VREG_INVALID);
            auto *sa = agx_apple9_block_last_instr(b0);
            sa->u.mem.atomic_op = AGX_APPLE9_ATOMIC_ADD;
            sa->u.mem.components = 1;
            sa->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
            prod_op = AGX_APPLE9_VIR_SHARED_ATOMIC;
         } else {
            loaded = dev_load(1, gid);
            prod_op = AGX_APPLE9_VIR_DEVICE_LOAD;
         }
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
            &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0, bmode));
         uint32_t out = iadd(loaded, zero);
         ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &out, 1, 32));
         a9_test_cfg_init(&p, {b0});

         ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");
         unsigned prod_slot = 0;
         unsigned wgbar_wait = 0;
         unsigned standalone_waits = 0;
         bool saw_wgbar = false;
         agx_apple9_foreach_instr_global(&p, _b, ins) {
            if (ins->op == prod_op)
               prod_slot = ins->producer_scoreboard_slot;
            else if (ins->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER) {
               saw_wgbar = true;
               wgbar_wait = ins->wait_mask;
            } else if (ins->op == AGX_APPLE9_VIR_WAIT) {
               standalone_waits++;
            }
         }
         EXPECT_TRUE(saw_wgbar) << "bmode=" << bmode << " kind=" << kind;
         EXPECT_NE(prod_slot, 0u) << "bmode=" << bmode << " kind=" << kind;
         EXPECT_NE(wgbar_wait & agx_apple9_slot_mask(prod_slot), 0u)
            << "bmode=" << bmode << " kind=" << kind;
         EXPECT_EQ(standalone_waits, 0u) << "bmode=" << bmode << " kind=" << kind;
         EXPECT_GT(verify_pack_all(&p), 0u);
      }
   }

   /* 2. Thread-private GET_SR stays exempt across WORKGROUP_BARRIER_SHARED so
    *    only the post-barrier consumer waits on it. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t sr = get_sr(0xa0);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0,
         AGX_APPLE9_WORKGROUP_BARRIER_SHARED));
      a9_test_set_output(&p, iadd(sr, imm(1)));
      a9_test_cfg_init(&p, {b0});

      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");
      unsigned sr_slot = 0;
      unsigned wgbar_wait = 0;
      bool saw_wgbar = false;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_GET_SR)
            sr_slot = ins->producer_scoreboard_slot;
         else if (ins->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER) {
            saw_wgbar = true;
            wgbar_wait = ins->wait_mask;
         }
      }
      EXPECT_TRUE(saw_wgbar);
      EXPECT_NE(sr_slot, 0u);
      EXPECT_EQ(wgbar_wait & agx_apple9_slot_mask(sr_slot), 0u);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }
}

TEST_F(Apple9RaTest, SpillStoreTracksWarHazard)
{
   /* SPILL_STORE (0x0B SAVE) is asynchronous and does not read its source
    * synchronously at issue; overwriting the spilled GPR must emit a
    * scoreboard wait on the SPILL_STORE's producer slot. */
   agx_apple9_vir_instr ss = a9_mk(AGX_APPLE9_VIR_SPILL_STORE, a9_dst_none(),
                                   {a9_gpr(4)}, 0, 0,
                                   AGX_APPLE9_SCOREBOARD_SLOT_AUTO);
   EXPECT_TRUE(agx_apple9_instr_is_async_producer(&ss));
   EXPECT_FALSE(agx_apple9_instr_reads_sources_at_issue(&ss));

   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);
   auto append = [&](agx_apple9_vir_instr ins) {
      return agx_apple9_vir_append_to_block(&p, b0, &ins);
   };
   ASSERT_NE(append(a9_mk(AGX_APPLE9_VIR_GET_SR, a9_dst_gpr(5, 1), {}, 0xa0)), nullptr);
   ASSERT_NE(append(a9_mk(AGX_APPLE9_VIR_IADD, a9_dst_gpr(4, 1), {a9_gpr(5), a9_imm(7)})), nullptr);
   auto *store_ins = append(ss);
   ASSERT_NE(store_ins, nullptr);
   auto *overwrite_ins = append(a9_mk(AGX_APPLE9_VIR_IADD, a9_dst_gpr(4, 1), {a9_gpr(5), a9_imm(1)}));
   ASSERT_NE(overwrite_ins, nullptr);
   ASSERT_NE(append(a9_mk(AGX_APPLE9_VIR_SPILL_LOAD, a9_dst_gpr(6, 1), {}, 0, 0,
                          AGX_APPLE9_SCOREBOARD_SLOT_AUTO)), nullptr);
   ASSERT_NE(append(a9_mk(AGX_APPLE9_VIR_IADD, a9_dst_gpr(7, 1), {a9_gpr(4), a9_gpr(6)})), nullptr);
   p.scratch_size = 16;
   a9_test_cfg_init(&p, {b0});

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
   ASSERT_GT(store_ins->producer_scoreboard_slot, 0u);
   uint8_t store_bit = agx_apple9_slot_mask(store_ins->producer_scoreboard_slot);
   EXPECT_TRUE((overwrite_ins->wait_mask & store_bit) != 0)
      << "Overwriting spilled GPR r4 after async SPILL_STORE must wait on its scoreboard slot";
   EXPECT_GT(verify_pack_all(&p), 0u);
}

TEST_F(Apple9RaTest, ImageStoreWaitsOnTextureSampleWarHazard)
{
   /* An IMAGE_STORE that may alias an in-flight TEXTURE_SAMPLE (e.g. MSAA
    * storage image read-modify-write via image_load + image_store) must wait
    * on the TEXTURE_SAMPLE scoreboard slot even when their registers and
    * publications are disjoint. */
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);
   auto append = [&](agx_apple9_vir_instr ins) {
      return agx_apple9_vir_append_to_block(&p, b0, &ins);
   };
   ASSERT_NE(append(a9_mk(AGX_APPLE9_VIR_IMM, a9_dst_gpr(0, 1), {}, 0)), nullptr);
   ASSERT_NE(append(a9_mk(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(0, 1), {a9_gpr(0)})), nullptr);
   ASSERT_NE(append(a9_mk(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(1, 1), {a9_gpr(0)})), nullptr);
   auto *tex_ins = append(a9_mk(AGX_APPLE9_VIR_TEXTURE_SAMPLE, a9_dst_gpr(8, 4),
                                {a9_pub(0), a9_pub(1)}, 0, 0,
                                AGX_APPLE9_SCOREBOARD_SLOT_AUTO));
   ASSERT_NE(tex_ins, nullptr);
   for (unsigned k = 4; k < 8; ++k)
      ASSERT_NE(append(a9_mk(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(k, 1), {a9_gpr(0)})), nullptr);
   agx_apple9_vir_instr img = a9_mk(AGX_APPLE9_VIR_IMAGE_STORE, a9_dst_none(),
                                    {a9_pub(4), a9_pub(5), a9_pub(6), a9_pub(7)}, 0, 0,
                                    AGX_APPLE9_SCOREBOARD_SLOT_AUTO);
   img.u.tex.texture_uniform_bindless = true;
   img.u.tex.texture_index = 0;
   img.u.tex.dimension = 0;
   img.u.tex.image_bits = 16;
   auto *img_ins = append(img);
   ASSERT_NE(img_ins, nullptr);
   a9_test_cfg_init(&p, {b0});

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
   ASSERT_GT(tex_ins->producer_scoreboard_slot, 0u);
   uint8_t tex_bit = agx_apple9_slot_mask(tex_ins->producer_scoreboard_slot);
   EXPECT_NE(img_ins->wait_mask & tex_bit, 0u)
      << "IMAGE_STORE after in-flight TEXTURE_SAMPLE must wait on its scoreboard slot";
   EXPECT_GT(verify_pack_all(&p), 0u);
}

TEST_F(Apple9RaTest, LargeBlockScheduleSubQuadratic)
{
   /* Build a ~2,000-instruction single basic block with 256 independent ALU
    * chains, interspersed device loads, and a trailing device store so both
    * resource-edge dedup (a9_dag_add_edge) and wide ready-set selection
    * (choose_vir_instr) are exercised heavily. */
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);
   uint32_t gid = get_sr(0xa0);

   constexpr unsigned kChains = 256;
   constexpr unsigned kDepth = 7;
   std::vector<uint32_t> vals(kChains);
   for (unsigned c = 0; c < kChains; ++c) {
      uint32_t idx = iadd(gid, imm(c));
      uint32_t v = (c % 8 == 0) ? dev_load(1, idx) : iadd(idx, imm(c + 1));
      for (unsigned d = 0; d < kDepth; ++d)
         v = iadd(v, imm(d + 3));
      vals[c] = v;
   }
   uint32_t acc = vals[0];
   for (unsigned c = 1; c < kChains; ++c)
      acc = iadd(acc, vals[c]);
   ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &acc, 1, 32));
   a9_test_cfg_init(&p, {b0});
   ASSERT_GT(p.instruction_count, 2000u);

   apple9_ra_sched_options opts = {};
   opts.latency = true;
   auto t0 = std::chrono::steady_clock::now();
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));
   auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
   /* Sub-quadratic scheduler should finish a >2,000-insn wide block in a few
    * milliseconds (vs hundreds of ms under O(N^2) scanning). */
   EXPECT_LT(elapsed_ms, 500) << "Large block schedule took " << elapsed_ms << " ms";

   apple9_ra_validate_error verr = {};
   EXPECT_TRUE(apple9_ra_validate_ssa(&p, &verr)) << verr.message;
}

TEST_F(Apple9RaTest, RegisterCacheNextUseDistance)
{
   /* Build a single-block physical VIR sequence with K = 3:
    *   i0: r10 = fadd(r1[live], r2[live])
    *         - r1 next used at i3 (dist = 3 <= K) -> cache = 1
    *         - r2 next used at i4 (dist = 4 >  K) -> cache = 0
    *   i1: r11 = fadd(r10[kill], r3[live])
    *         - r10 killed -> cache = 0, kill = 1
    *         - r3 next used at i2 (dist = 1 <= K) -> cache = 1
    *   i2: r3  = fadd(r3[live], r11[kill])  (in-place RMW overwrite of r3!)
    *         - r3 is overwritten by i2's dst, so downstream read at i5 is of
    *           the NEW r3, not i2's input r3 -> cache = 0!
    *   i3: r12 = fadd(r1[kill], r3[live])
    *         - r1 killed -> cache = 0, kill = 1
    *         - r3 next used at i5 (dist = 2 <= K) -> cache = 1
    *   i4: r13 = fadd(r2[kill], r12[kill])
    *         - both killed -> cache = 0
    *   i5: r14 = fadd(r3[live], r13[kill])
    *         - r3 live-out (no later use in block) -> cache = 0 under K=3, 1 under inf
    */
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);
   auto add = [&](const agx_apple9_vir_instr &ins) {
      auto *out = agx_apple9_vir_append_to_block(&p, b0, &ins);
      EXPECT_NE(out, nullptr);
      return out;
   };

   auto *i0 = add(a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(10, 1), {a9_gpr(1), a9_gpr(2)}));
   auto *i1 = add(a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(11, 1), {a9_kill(a9_gpr(10)), a9_gpr(3)}));
   auto *i2 = add(a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(3, 1), {a9_gpr(3), a9_kill(a9_gpr(11))}));
   auto *i3 = add(a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(12, 1), {a9_kill(a9_gpr(1)), a9_gpr(3)}));
   auto *i4 = add(a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(13, 1), {a9_kill(a9_gpr(2)), a9_kill(a9_gpr(12))}));
   auto *i5 = add(a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(14, 1), {a9_gpr(3), a9_kill(a9_gpr(13))}));

   apple9_ra_assign_rcache_with_dist(&p, 3u);
   EXPECT_EQ(i0->srcs[0].cache, 1u); EXPECT_EQ(i0->srcs[0].kill, 0u);
   EXPECT_EQ(i0->srcs[1].cache, 0u); EXPECT_EQ(i0->srcs[1].kill, 0u);
   EXPECT_EQ(i1->srcs[0].cache, 0u); EXPECT_EQ(i1->srcs[0].kill, 1u);
   EXPECT_EQ(i1->srcs[1].cache, 1u); EXPECT_EQ(i1->srcs[1].kill, 0u);
   EXPECT_EQ(i2->srcs[0].cache, 0u); EXPECT_EQ(i2->srcs[0].kill, 0u);
   EXPECT_EQ(i3->srcs[0].cache, 0u); EXPECT_EQ(i3->srcs[0].kill, 1u);
   EXPECT_EQ(i3->srcs[1].cache, 1u); EXPECT_EQ(i3->srcs[1].kill, 0u);
   EXPECT_EQ(i4->srcs[0].cache, 0u); EXPECT_EQ(i4->srcs[0].kill, 1u);
   EXPECT_EQ(i5->srcs[0].cache, 0u); EXPECT_EQ(i5->srcs[0].kill, 0u);

   /* K = 0 disables all .cache bits while preserving .kill. */
   apple9_ra_assign_rcache_with_dist(&p, 0u);
   EXPECT_EQ(i0->srcs[0].cache, 0u); EXPECT_EQ(i0->srcs[0].kill, 0u);
   EXPECT_EQ(i1->srcs[1].cache, 0u); EXPECT_EQ(i1->srcs[1].kill, 0u);
   EXPECT_EQ(i3->srcs[1].cache, 0u); EXPECT_EQ(i3->srcs[1].kill, 0u);

   /* K = UINT32_MAX (inf) sets .cache = !kill on every GPR operand. */
   apple9_ra_assign_rcache_with_dist(&p, UINT32_MAX);
   EXPECT_EQ(i0->srcs[0].cache, 1u);
   EXPECT_EQ(i0->srcs[1].cache, 1u);
   EXPECT_EQ(i1->srcs[0].cache, 0u);
   EXPECT_EQ(i5->srcs[0].cache, 1u);
   EXPECT_GT(verify_pack_all(&p), 0u);
}

TEST_F(Apple9RaTest, RematerializeUniformSrAndIterLeaves)
{
   auto count_op = [&](enum agx_apple9_vir_opcode op) {
      unsigned c = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins)
         c += (ins->op == op);
      return c;
   };

   /* 1. IOR_UNIFORM, invariant GET_SR (0xa0), 0-src ITER, and whole-tuple
    *    ITER_FLAT all rematerialize under tight register pressure (max_gprs=10)
    *    without emitting any scratch spills. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t leaf = AGX_APPLE9_VREG_INVALID;
      enum agx_apple9_vir_opcode leaf_op = AGX_APPLE9_VIR_IOR_UNIFORM;
      if (mode == 0) {
         leaf_op = AGX_APPLE9_VIR_IOR_UNIFORM;
         leaf = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, nullptr, 0, 7);
      } else if (mode == 1) {
         leaf_op = AGX_APPLE9_VIR_GET_SR;
         leaf = get_sr(0xa0);
      } else if (mode == 2) {
         leaf_op = AGX_APPLE9_VIR_ITER;
         leaf = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ITER, nullptr, 0, 1);
      } else {
         leaf_op = AGX_APPLE9_VIR_ITER_FLAT;
         leaf = a9_coefficients(&p, 2);
      }
      ASSERT_NE(leaf, AGX_APPLE9_VREG_INVALID);

      /* Create enough live non-remat values to force eviction of `leaf` across
       * the live span when max_gprs is tight, then consume `leaf` at the end. */
      uint32_t seed = get_sr(0xc2); /* mutable coverage SR: stays non-remat */
      uint32_t acc = iadd(seed, imm(1));
      constexpr unsigned kPressure = 7;
      uint32_t live[kPressure];
      for (unsigned i = 0; i < kPressure; ++i)
         live[i] = iadd(acc, imm(i + 2u));
      for (unsigned i = 0; i < kPressure; ++i)
         acc = iadd(acc, live[i]);

      if (mode == 3) {
         /* Consume whole 3-component ITER_FLAT tuple via VIR_SPLIT. */
         uint32_t sp = a9_test_emit_split(&p, leaf, 3);
         acc = iadd(acc, sp);
         acc = iadd(acc, sp + 1);
         acc = iadd(acc, sp + 2);
      } else {
         acc = iadd(acc, leaf);
      }
      a9_test_set_output(&p, acc);
      a9_test_cfg_init(&p, {b0});

      /* Use remat_only = true on apple9_ra_spill directly to prove zero RA_MEM
       * spills are needed when the leaf is rematerializable. */
      apple9_ra_spill_options sopts = apple9_ra_spill_default_options();
      sopts.max_gprs = (mode == 3) ? 12u : 10u;
      sopts.reserved_gprs = 1u;
      sopts.remat_only = true;
      apple9_ra_spill_state st;
      apple9_ra_spill_state_init(&st);
      ASSERT_TRUE(apple9_ra_spill(&p, &st, &sopts)) << "mode=" << mode;
      EXPECT_FALSE(st.has_spills) << "mode=" << mode;
      EXPECT_GE(count_op(leaf_op), 1u) << "mode=" << mode;
      apple9_ra_spill_state_finish(&st);

      /* Verify full end-to-end allocation + validation + packing succeeds. */
      auto opts = validated_opts();
      opts.max_gprs = (mode == 3) ? 14u : 12u;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << "mode=" << mode;
      EXPECT_EQ(p.scratch_size, 0u) << "mode=" << mode;
      EXPECT_EQ(count_op(AGX_APPLE9_VIR_SPILL_STORE), 0u) << "mode=" << mode;
      EXPECT_EQ(count_op(AGX_APPLE9_VIR_SPILL_LOAD), 0u) << "mode=" << mode;
      EXPECT_GT(verify_pack_all(&p), 0u) << "mode=" << mode;
   }

   /* 2. Safety: mutable GET_SR (0xc2 coverage mask) and IOR_UNIFORM in a
    *    program with STORE_UNIFORM must NOT be rematerialized (remat_only fails). */
   for (bool test_uni_write : {false, true}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t seed = get_sr(0xc2);
      uint32_t target = test_uni_write
                           ? agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, nullptr, 0, 7)
                           : seed;
      if (test_uni_write) {
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
            &p, AGX_APPLE9_VIR_STORE_UNIFORM, &seed, 1, 7));
      }
      uint32_t acc = iadd(seed, imm(1));
      constexpr unsigned kPressure = 7;
      uint32_t live[kPressure];
      for (unsigned i = 0; i < kPressure; ++i)
         live[i] = iadd(acc, imm(i + 2u));
      for (unsigned i = 0; i < kPressure; ++i)
         acc = iadd(acc, live[i]);
      acc = iadd(acc, target);
      a9_test_set_output(&p, acc);
      a9_test_cfg_init(&p, {b0});

      apple9_ra_spill_options sopts = apple9_ra_spill_default_options();
      sopts.max_gprs = 9u;
      sopts.reserved_gprs = 1u;
      sopts.remat_only = true;
      apple9_ra_spill_state st;
      apple9_ra_spill_state_init(&st);
      EXPECT_FALSE(apple9_ra_spill(&p, &st, &sopts)) << "test_uni_write=" << test_uni_write;
      apple9_ra_spill_state_finish(&st);
   }
}

TEST_F(Apple9RaTest, HalfRegisterPackingCutsGprFootprintAndPressure)
{
   /* 1. 16 simultaneously live FP16 scalars pack 2-per-GPR (both .lo and .hi)
    *    into <= 10 32-bit GPRs instead of 17+. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t gid = get_sr(0xa0);
      agx_apple9_device_load_contract dlc = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
      };
      uint32_t seed = a9_emit_device_load(&p, 0, gid, 1, 16, &dlc);
      ASSERT_NE(seed, AGX_APPLE9_VREG_INVALID);

      constexpr unsigned kLive = 16;
      uint32_t vals[kLive];
      uint32_t prev = seed;
      for (unsigned i = 0; i < kLive; ++i) {
         uint32_t k = imm(0x3c00u + i); /* FP16 constants */
         uint32_t s[2] = {prev, k};
         vals[i] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
         ASSERT_NE(vals[i], AGX_APPLE9_VREG_INVALID);
         prev = vals[i];
      }
      /* Force all 16 FP16 values simultaneously live across a barrier. */
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0,
         AGX_APPLE9_WORKGROUP_BARRIER_SHARED));
      uint32_t acc = vals[0];
      for (unsigned i = 1; i < kLive; ++i) {
         uint32_t s[2] = {acc, vals[i]};
         acc = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
      }
      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &acc, 1, 16));
      a9_test_cfg_init(&p, {b0});

      auto opts = validated_opts();
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      EXPECT_EQ(p.scratch_size, 0u);
      EXPECT_LE(res.peak_live_gprs, 11u);
      unsigned lo_defs = 0, hi_defs = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_HADD && a9_dst_is_gpr(ins->dst)) {
            EXPECT_TRUE(ins->dst.half);
            if (ins->dst.hi) hi_defs++;
            else lo_defs++;
         }
      }
      EXPECT_GT(lo_defs, 0u);
      EXPECT_GT(hi_defs, 0u);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 2. 120 simultaneously live FP16 values (> 96 GPRs!) must allocate cleanly
    *    with ZERO spills inside the 96-GPR (192 half-register) file. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t gid = get_sr(0xa0);
      agx_apple9_device_load_contract dlc = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
      };
      uint32_t seed = a9_emit_device_load(&p, 0, gid, 1, 16, &dlc);
      ASSERT_NE(seed, AGX_APPLE9_VREG_INVALID);

      constexpr unsigned kLive = 120;
      uint32_t vals[kLive];
      uint32_t prev = seed;
      for (unsigned i = 0; i < kLive; ++i) {
         uint32_t k = imm(0x3c00u + (i & 31u));
         uint32_t s[2] = {prev, k};
         vals[i] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
         ASSERT_NE(vals[i], AGX_APPLE9_VREG_INVALID);
         prev = vals[i];
      }
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0,
         AGX_APPLE9_WORKGROUP_BARRIER_SHARED));
      uint32_t acc = vals[0];
      for (unsigned i = 1; i < kLive; ++i) {
         uint32_t s[2] = {acc, vals[i]};
         acc = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
      }
      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &acc, 1, 16));
      a9_test_cfg_init(&p, {b0});

      auto opts = validated_opts();
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      EXPECT_EQ(p.scratch_size, 0u);
      EXPECT_EQ(res.num_spills_emitted, 0u);
      EXPECT_LE(res.peak_live_gprs, 66u);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 3. Tight GPR cap forcing 16-bit half-register spills/reloads must
    *    validate cleanly and pack with sibling-safe bounce reloads/stores. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t gid = get_sr(0xa0);
      agx_apple9_device_load_contract dlc = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
      };
      uint32_t seed = a9_emit_device_load(&p, 0, gid, 1, 16, &dlc);
      ASSERT_NE(seed, AGX_APPLE9_VREG_INVALID);

      constexpr unsigned kLive = 28;
      uint32_t vals[kLive];
      uint32_t prev = seed;
      for (unsigned i = 0; i < kLive; ++i) {
         uint32_t s[2] = {prev, seed};
         vals[i] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
         ASSERT_NE(vals[i], AGX_APPLE9_VREG_INVALID);
         prev = vals[i];
      }
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0,
         AGX_APPLE9_WORKGROUP_BARRIER_SHARED));
      uint32_t acc = vals[0];
      for (unsigned i = 1; i < kLive; ++i) {
         uint32_t s[2] = {acc, vals[i]};
         acc = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
      }
      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &acc, 1, 16));
      a9_test_cfg_init(&p, {b0});

      auto opts = validated_opts();
      opts.max_gprs = 12u;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      EXPECT_GT(p.scratch_size, 0u);
      EXPECT_GT(res.num_spills_emitted, 0u);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }
}

TEST_F(Apple9RaTest, HalfRegisterDiscardSiblingSafetyAndPackCoalescing)
{
   /* 1. Two 16-bit values packed into (rNl, rNh) where lo dies before hi:
    *    lo's last use MUST NOT set src.kill (hardware .discard=1 invalidates
    *    the whole 32-bit GPR), while hi's final use may safely kill rN. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t gid = get_sr(0xa0);
      agx_apple9_device_load_contract dlc = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
      };
      uint32_t a = a9_emit_device_load(&p, 0, gid, 1, 16, &dlc);
      uint32_t b = a9_emit_device_load(&p, 1, gid, 1, 16, &dlc);
      ASSERT_NE(a, AGX_APPLE9_VREG_INVALID);
      ASSERT_NE(b, AGX_APPLE9_VREG_INVALID);
      uint32_t s1[2] = {a, a};
      uint32_t c = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s1, 2, 0);
      /* `a` dies here while `b` (packed in sibling half) is still live! */
      uint32_t s2[2] = {c, b};
      uint32_t d = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HMUL, s2, 2, 0);
      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &d, 1, 16));
      a9_test_cfg_init(&p, {b0});

      auto opts = validated_opts();
      opts.skip_schedule = true;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");

      /* Find the two 16-bit loads and verify they packed into one GPR and that
       * the HADD consuming `a` did NOT set kill while `b` remained live. */
      unsigned gpr_a = UINT_MAX, gpr_b = UINT_MAX;
      bool hi_a = false, hi_b = false;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD && a9_dst_is_gpr(ins->dst)) {
            if (gpr_a == UINT_MAX) { gpr_a = ins->dst.value; hi_a = ins->dst.hi; }
            else { gpr_b = ins->dst.value; hi_b = ins->dst.hi; }
         } else if (ins->op == AGX_APPLE9_VIR_HADD && gpr_a == gpr_b) {
            EXPECT_FALSE(ins->srcs[0].kill);
            EXPECT_FALSE(ins->srcs[1].kill);
         }
      }
      EXPECT_EQ(gpr_a, gpr_b);
      EXPECT_NE(hi_a, hi_b);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 2. VIR_PACK_2X16 coalescing: lo -> rNl, hi -> rNh, packed -> rN with
    *    zero copy instructions emitted! */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t gid = get_sr(0xa0);
      agx_apple9_device_load_contract dlc = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
      };
      uint32_t lo = a9_emit_device_load(&p, 0, gid, 1, 16, &dlc);
      uint32_t hi = a9_emit_device_load(&p, 1, gid, 1, 16, &dlc);
      ASSERT_NE(lo, AGX_APPLE9_VREG_INVALID);
      ASSERT_NE(hi, AGX_APPLE9_VREG_INVALID);
      uint32_t pair[2] = {lo, hi};
      uint32_t packed = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_PACK_2X16, pair, 2, 0);
      ASSERT_NE(packed, AGX_APPLE9_VREG_INVALID);
      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &packed, 1, 32));
      a9_test_cfg_init(&p, {b0});

      auto opts = validated_opts();
      opts.skip_schedule = true;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      EXPECT_EQ(res.num_copies_emitted, 0u);

      unsigned gpr_lo = UINT_MAX, gpr_hi = UINT_MAX, gpr_st = UINT_MAX;
      bool hi_lo = true, hi_hi = false;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD && a9_dst_is_gpr(ins->dst)) {
            if (gpr_lo == UINT_MAX) { gpr_lo = ins->dst.value; hi_lo = ins->dst.hi; }
            else { gpr_hi = ins->dst.value; hi_hi = ins->dst.hi; }
         } else if (ins->op == AGX_APPLE9_VIR_DEVICE_STORE) {
            gpr_st = a9_src_at(ins, 0).value;
         }
      }
      EXPECT_EQ(gpr_lo, gpr_st);
      EXPECT_EQ(gpr_hi, gpr_st);
      EXPECT_FALSE(hi_lo);
      EXPECT_TRUE(hi_hi);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }
}

TEST_F(Apple9RaTest, MmaReusesKilledAccumulatorInPlace)
{
   const char *reason = nullptr;

   /* 1. Chain of CF 02 (2-GPR FP32 D and C) with killed accumulators must
    *    coalesce D onto C in-place with zero extra MOVs. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t gid = get_sr(0xa0);
      uint32_t c_init = dev_load(2, gid);
      uint32_t acc[2] = {c_init, c_init + 1};
      uint32_t flags = agx_apple9_mma_flags(AGX_APPLE9_MMA_F16,
                                            AGX_APPLE9_MMA_F16,
                                            AGX_APPLE9_MMA_F32,
                                            AGX_APPLE9_MMA_F32, true);
      for (unsigned k = 0; k < 4; ++k) {
         uint32_t a = a9_emit_local_load(&p, false, gid, 0, 1, 32);
         agx_apple9_block_last_instr(b0)->u.mem.offset = k * 4;
         uint32_t b = a9_emit_local_load(&p, false, gid, 0, 1, 32);
         agx_apple9_block_last_instr(b0)->u.mem.offset = 64 + k * 4;
         uint32_t d = agx_apple9_vir_emit_mma(&p, &a, &b, acc, flags);
         ASSERT_NE(d, AGX_APPLE9_VREG_INVALID);
         acc[0] = d;
         acc[1] = d + 1;
      }
      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, acc, 2, 32));
      a9_test_cfg_init(&p, {b0});

      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");
      unsigned mma_count = 0, mov_count = 0;
      unsigned expected_reg = UINT_MAX;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_MOV)
            mov_count++;
         if (ins->op == AGX_APPLE9_VIR_MMA) {
            mma_count++;
            unsigned c_lo = a9_src_at(ins, 2).value;
            unsigned c_hi = a9_src_at(ins, 3).value;
            EXPECT_EQ(c_hi, c_lo + 1u);
            EXPECT_EQ(ins->dst.value, c_lo) << "CF 02 must reuse killed C in-place";
            if (expected_reg == UINT_MAX)
               expected_reg = ins->dst.value;
            else
               EXPECT_EQ(ins->dst.value, expected_reg);
            EXPECT_EQ(ins->dst.cache, mma_count < 4u ? 1u : 0u);
         }
      }
      EXPECT_EQ(mma_count, 4u);
      EXPECT_EQ(mov_count, 0u);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }

   /* 2. Live C must NOT be clobbered by D when C is still needed afterwards. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t gid = get_sr(0xa0);
      uint32_t c_init = dev_load(2, gid);
      uint32_t a = a9_emit_local_load(&p, false, gid, 0, 1, 32);
      uint32_t b = a9_emit_local_load(&p, false, gid, 0, 1, 32);
      agx_apple9_block_last_instr(b0)->u.mem.offset = 64;
      uint32_t c_arr[2] = {c_init, c_init + 1};
      uint32_t flags = agx_apple9_mma_flags(AGX_APPLE9_MMA_F16,
                                            AGX_APPLE9_MMA_F16,
                                            AGX_APPLE9_MMA_F32,
                                            AGX_APPLE9_MMA_F32, true);
      uint32_t d = agx_apple9_vir_emit_mma(&p, &a, &b, c_arr, flags);
      ASSERT_NE(d, AGX_APPLE9_VREG_INVALID);
      uint32_t sum[2] = {iadd(d, c_init), iadd(d + 1, c_init + 1)};
      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, sum, 2, 32));
      a9_test_cfg_init(&p, {b0});

      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_MMA) {
            unsigned d_lo = ins->dst.value;
            unsigned c_lo = a9_src_at(ins, 2).value;
            EXPECT_TRUE(d_lo + 1u < c_lo || c_lo + 1u < d_lo)
               << "CF 02 must not overlap live C";
         }
      }
      EXPECT_GT(verify_pack_all(&p), 0u);
   }
}

TEST_F(Apple9RaTest, Apple10Full126GprAllocAndSpill)
{
   /* 1. 116 simultaneously live values fit without spilling on Apple10 (126 GPRs)
    *    and allocate registers in r96..r125, while spilling on Apple9 (96 GPRs). */
   auto build_wide_live = [&](unsigned nlive, enum agx_arch arch) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      p.arch = arch;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t seed = agx_apple9_vir_emit_entry_reg(&p, 8);
      uint32_t one = imm(1);
      std::vector<uint32_t> vals(nlive);
      vals[0] = iadd(seed, one);
      for (unsigned i = 1; i < nlive; ++i)
         vals[i] = iadd(vals[i - 1], one);
      uint32_t acc = vals[0];
      for (unsigned i = 1; i < nlive; ++i)
         acc = iadd(acc, vals[i]);
      ASSERT_TRUE(a9_test_add_abi_output(&p, acc, 8));
      ASSERT_TRUE(a9_test_emit_abi_return(&p));
      a9_test_cfg_init(&p, {b0});
   };

   constexpr unsigned kNoSpillLive = 116;
   build_wide_live(kNoSpillLive, AGX_ARCH_APPLE10);
   auto opts = apple9_ra_assign_default_options_for_arch(AGX_ARCH_APPLE10);
   opts.validate = true;
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
   EXPECT_FALSE(res.has_spills);
   EXPECT_GE(res.max_phys_gpr, 96u);
   EXPECT_LT(res.max_phys_gpr, AGX_APPLE10_GPR_COUNT);

   uint32_t expected_116 = 0;
   for (unsigned i = 0; i < kNoSpillLive; ++i)
      expected_116 += 5u + (i + 1u);
   {
      PhysVirSim sim;
      sim.gpr[8] = 5u;
      sim.exec_block(p.blocks);
      EXPECT_EQ(sim.gpr[8], expected_116);
   }

   /* Same 116 live values on Apple9 must spill and stay < 96. */
   build_wide_live(kNoSpillLive, AGX_ARCH_APPLE9);
   auto a9_opts = validated_opts();
   a9_opts.skip_schedule = true;
   res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &a9_opts, &res)) << (res.error ?: "");
   EXPECT_TRUE(res.has_spills);
   EXPECT_LT(res.max_phys_gpr, AGX_APPLE9_GPR_COUNT);
   {
      PhysVirSim sim;
      sim.gpr[8] = 5u;
      sim.exec_block(p.blocks);
      EXPECT_EQ(sim.gpr[8], expected_116);
   }

   /* 2. 140 simultaneously live values on Apple10 spill cleanly across r0..r125. */
   constexpr unsigned kSpillLive = 140;
   build_wide_live(kSpillLive, AGX_ARCH_APPLE10);
   opts = apple9_ra_assign_default_options_for_arch(AGX_ARCH_APPLE10);
   opts.validate = true;
   opts.skip_schedule = true;
   res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
   EXPECT_TRUE(res.has_spills);
   EXPECT_GE(res.max_phys_gpr, 96u);
   EXPECT_LT(res.max_phys_gpr, AGX_APPLE10_GPR_COUNT);
   uint32_t expected_140 = 0;
   for (unsigned i = 0; i < kSpillLive; ++i)
      expected_140 += 7u + (i + 1u);
   {
      PhysVirSim sim;
      sim.gpr[8] = 7u;
      sim.exec_block(p.blocks);
      EXPECT_EQ(sim.gpr[8], expected_140);
   }
}

TEST_F(Apple9RaTest, Apple10Setup28GprReservedLowAndNoSpill)
{
   /* 1. G17G setup mode: max_gprs=28, reserved_low_gprs=4 (r0..r3 untouched),
    *    no_spill=true, with loop phi swap cycle exercising max_gprs <= 64. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *entry = agx_apple9_block_create(&p);
      auto *hdr = agx_apple9_block_create(&p);
      auto *body = agx_apple9_block_create(&p);
      auto *exit_b = agx_apple9_block_create(&p);

      agx_apple9_block_begin(&p, entry);
      uint32_t seed = agx_apple9_vir_emit_entry_reg(&p, 8);
      uint32_t one = imm(1);
      constexpr unsigned kLive = 18;
      uint32_t inv[kLive];
      inv[0] = iadd(seed, one);
      for (unsigned i = 1; i < kLive; ++i)
         inv[i] = iadd(inv[i - 1], one);
      uint32_t init_a = iadd(seed, imm(10)), init_b = iadd(seed, imm(20));

      agx_apple9_block_begin(&p, hdr);
      uint32_t pa = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);
      uint32_t pb = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);

      agx_apple9_block_begin(&p, body);
      uint32_t na = iadd(pb, inv[0]);
      uint32_t nb = iadd(pa, inv[1]);

      agx_apple9_block_begin(&p, exit_b);
      uint32_t sum = iadd(pa, pb);
      for (unsigned i = 0; i < kLive; ++i)
         sum = iadd(sum, inv[i]);
      ASSERT_TRUE(a9_test_add_abi_output(&p, sum, 8));
      ASSERT_TRUE(a9_test_emit_abi_return(&p));

      a9_test_cfg_init(&p, {entry, hdr, body, exit_b});
      a9_test_cfg_edge(entry, hdr);
      a9_test_cfg_edge(hdr, body);
      a9_test_cfg_edge(hdr, exit_b);
      a9_test_cfg_edge(body, hdr);

      auto *phi0 = agx_apple9_block_first_instr(hdr);
      auto *phi1 = agx_apple9_instr_next(phi0);
      *a9_src_ptr(phi0, 0) = a9_ssa(init_a);
      *a9_src_ptr(phi0, 1) = a9_ssa(na);
      *a9_src_ptr(phi1, 0) = a9_ssa(init_b);
      *a9_src_ptr(phi1, 1) = a9_ssa(nb);

      auto opts = apple9_ra_assign_default_options_for_arch(AGX_ARCH_APPLE10);
      opts.max_gprs = AGX_APPLE10_SETUP_GPR_COUNT; /* 28 */
      opts.reserved_low_gprs = 4;                  /* r0..r3 untouched */
      opts.no_spill = true;
      opts.validate = true;
      opts.skip_schedule = true;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      EXPECT_FALSE(res.has_spills);
      EXPECT_LT(res.max_phys_gpr, AGX_APPLE10_SETUP_GPR_COUNT);

      /* Every physical GPR operand must stay strictly within [r4..r27]. */
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (a9_dst_is_gpr(ins->dst)) {
            for (unsigned c = 0; c < ins->dst.comps; ++c) {
               EXPECT_GE(ins->dst.value + c, 4u);
               EXPECT_LT(ins->dst.value + c, AGX_APPLE10_SETUP_GPR_COUNT);
            }
         }
         for (unsigned s = 0; s < ins->nr_srcs; ++s) {
            a9_src src = a9_src_at(ins, s);
            if (a9_src_is_gpr(src)) {
               EXPECT_GE(src.value, 4u);
               EXPECT_LT(src.value, AGX_APPLE10_SETUP_GPR_COUNT);
            }
         }
      }

      /* Simulate 3 loop iterations and verify r0..r3 sentinels stay untouched. */
      PhysVirSim sim;
      sim.gpr[0] = 0x11111111u;
      sim.gpr[1] = 0x22222222u;
      sim.gpr[2] = 0x33333333u;
      sim.gpr[3] = 0x44444444u;
      sim.gpr[8] = 3u;
      auto *pe = p.blocks, *ph = pe->next, *pbdy = ph->next, *px = pbdy->next;
      sim.exec_block(pe);
      for (unsigned it = 0; it < 3; ++it) {
         sim.exec_block(ph);
         sim.exec_block(pbdy);
      }
      sim.exec_block(ph);
      sim.exec_block(px);
      EXPECT_EQ(sim.gpr[0], 0x11111111u);
      EXPECT_EQ(sim.gpr[1], 0x22222222u);
      EXPECT_EQ(sim.gpr[2], 0x33333333u);
      EXPECT_EQ(sim.gpr[3], 0x44444444u);
      uint32_t a = 13u, b = 23u;
      for (unsigned it = 0; it < 3; ++it) {
         uint32_t next_a = b + 4u;
         uint32_t next_b = a + 5u;
         a = next_a;
         b = next_b;
      }
      uint32_t exp_sum = a + b;
      for (unsigned i = 0; i < kLive; ++i)
         exp_sum += 3u + (i + 1u);
      EXPECT_EQ(sim.gpr[8], exp_sum);
   }

   /* 2. Exceeding 24 allocatable GPRs (28 - 4) with no_spill=true must reject. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      constexpr unsigned kTooMany = 28;
      uint32_t gid = get_sr(0xa0);
      uint32_t vals[kTooMany];
      for (unsigned i = 0; i < kTooMany; ++i)
         vals[i] = dev_load(1, gid);
      uint32_t acc = vals[0];
      for (unsigned i = 1; i < kTooMany; ++i)
         acc = iadd(acc, vals[i]);
      a9_test_set_output(&p, acc);
      a9_test_cfg_init(&p, {b0});

      auto opts = apple9_ra_assign_default_options_for_arch(AGX_ARCH_APPLE10);
      opts.max_gprs = AGX_APPLE10_SETUP_GPR_COUNT;
      opts.reserved_low_gprs = 4;
      opts.no_spill = true;
      opts.validate = true;
      opts.skip_schedule = true;
      apple9_ra_assign_result res = {};
      EXPECT_FALSE(apple9_ra_allocate_native(&p, &opts, &res));
      EXPECT_EQ(p.error, AGX_COMPILE_REGISTER_PRESSURE);
      EXPECT_NE(res.error, nullptr);
   }
}

TEST_F(Apple9RaTest, Apple10PerOperandR63CapsUnderHighPressure)
{
   p.arch = AGX_ARCH_APPLE10;
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   /* Fill >85 live GPRs so values are guaranteed to occupy r64..r125. */
   constexpr unsigned kLive = 88;
   uint32_t vals[kLive];
   for (unsigned i = 0; i < kLive; ++i)
      vals[i] = get_sr(0xa0 + (i & 3u));

   /* 1. TEXTURE_SAMPLE dest (4 comps) must land entirely in r0..r63. */
   uint32_t coords[2] = {vals[70], vals[71]};
   uint32_t tex = a9_tex_2d(&p, coords, true, 0, 0, 0);
   ASSERT_NE(tex, AGX_APPLE9_VREG_INVALID);

   /* 2. PACK_UNORM_4X8 srcs (including values live in r64+) must all be <= 63. */
   uint32_t pack_srcs[4] = {vals[72], vals[73], vals[74], vals[75]};
   uint32_t packed = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_PACK_UNORM_4X8,
                                         pack_srcs, 4, 0);
   ASSERT_NE(packed, AGX_APPLE9_VREG_INVALID);

   /* 3. Dynamic TILE_LOAD (nr_srcs == 1, tile_sample_mask == 0): mask src[0] <= 63. */
   uint32_t tmask_load = vals[76];
   uint32_t tload = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_TILE_LOAD,
                                        &tmask_load, 1, 0);
   ASSERT_NE(tload, AGX_APPLE9_VREG_INVALID);

   /* 4. Dynamic TILE_STORE (nr_srcs == 2): mask src[1] <= 63. */
   uint32_t tstore_srcs[2] = {vals[77], vals[78]};
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_TILE_STORE,
                                               tstore_srcs, 2, 0));

   /* Keep all 88 values + results live past all constrained ops. */
   uint32_t acc = iadd(iadd(tex, packed), tload);
   for (unsigned i = 0; i < kLive; ++i)
      acc = iadd(acc, vals[i]);
   a9_test_set_output(&p, acc);
   a9_test_cfg_init(&p, {b0});

   auto opts = apple9_ra_assign_default_options_for_arch(AGX_ARCH_APPLE10);
   opts.validate = true;
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
   EXPECT_FALSE(res.has_spills);
   EXPECT_GT(res.max_phys_gpr, 75u);
   EXPECT_LT(res.max_phys_gpr, AGX_APPLE10_GPR_COUNT);

   unsigned saw_tex = 0, saw_pack = 0, saw_tload = 0, saw_tstore = 0;
   agx_apple9_foreach_instr_global(&p, _b, ins) {
      if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
         EXPECT_LE(ins->dst.value + ins->dst.comps, 64u);
         saw_tex++;
      } else if (ins->op == AGX_APPLE9_VIR_PACK_NORM_PART) {
         /* Apple10 a9 02 pack uses full 7-bit register fields (r0..r125). */
         for (unsigned s = 0; s < ins->nr_srcs; ++s)
            EXPECT_LT(a9_src_at(ins, s).value, AGX_APPLE10_GPR_COUNT);
         saw_pack++;
      } else if (ins->op == AGX_APPLE9_VIR_TILE_LOAD && ins->nr_srcs == 1 &&
                 ins->u.mem.tile_sample_mask == 0) {
         EXPECT_LE(a9_src_at(ins, 0).value, 63u);
         saw_tload++;
      } else if (ins->op == AGX_APPLE9_VIR_TILE_STORE && ins->nr_srcs == 2) {
         EXPECT_LE(a9_src_at(ins, 1).value, 63u);
         saw_tstore++;
      }
   }
   EXPECT_EQ(saw_tex, 1u);
   EXPECT_EQ(saw_pack, 2u);
   EXPECT_EQ(saw_tload, 1u);
   EXPECT_EQ(saw_tstore, 1u);
}

TEST_F(Apple9RaTest, Apple10CompactSpill512ThresholdFallback)
{
   /* Build a shader with 660 simultaneously live values across a barrier so
    * spill slots exceed Apple10's 512-word compact limit while staying below
    * Apple9's 1024-word FILL / 2048-word SAVE compact limits. */
   auto build_heavy_spill = [&](enum agx_arch arch) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      p.arch = arch;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      uint32_t seed = agx_apple9_vir_emit_entry_reg(&p, 8);
      uint32_t one = imm(1);
      constexpr unsigned kLive = 660;
      std::vector<uint32_t> vals(kLive);
      vals[0] = iadd(seed, one);
      for (unsigned i = 1; i < kLive; ++i)
         vals[i] = iadd(vals[i - 1], one);
      uint32_t acc = vals[0];
      for (unsigned i = 1; i < kLive; ++i)
         acc = iadd(acc, vals[i]);
      ASSERT_TRUE(a9_test_add_abi_output(&p, acc, 8));
      ASSERT_TRUE(a9_test_emit_abi_return(&p));
      a9_test_cfg_init(&p, {b0});
   };

   uint32_t exp = 0;
   for (unsigned i = 0; i < 660; ++i)
      exp += 11u + (i + 1u);

   /* Apple10: compact SPILL_LOAD/STORE < 512, indexed PRIVATE_LOAD/STORE >= 512. */
   build_heavy_spill(AGX_ARCH_APPLE10);
   auto opts10 = apple9_ra_assign_default_options_for_arch(AGX_ARCH_APPLE10);
   opts10.validate = true;
   opts10.skip_schedule = true;
   apple9_ra_assign_result res10 = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts10, &res10)) << (res10.error ?: "");
   EXPECT_TRUE(res10.has_spills);
   EXPECT_GT(res10.spill_slots, AGX_APPLE10_COMPACT_SPILL_SLOTS);
   unsigned compact_ld = 0, compact_st = 0, priv_ld = 0, priv_st = 0;
   agx_apple9_foreach_instr_global(&p, _b, ins) {
      if (ins->op == AGX_APPLE9_VIR_SPILL_LOAD) {
         EXPECT_LT(ins->immediate, AGX_APPLE10_COMPACT_SPILL_SLOTS);
         compact_ld++;
      } else if (ins->op == AGX_APPLE9_VIR_SPILL_STORE) {
         EXPECT_LT(ins->immediate, AGX_APPLE10_COMPACT_SPILL_SLOTS);
         compact_st++;
      } else if (ins->op == AGX_APPLE9_VIR_PRIVATE_LOAD && ins->spill_access) {
         EXPECT_GE(ins->immediate, AGX_APPLE10_COMPACT_SPILL_SLOTS);
         priv_ld++;
      } else if (ins->op == AGX_APPLE9_VIR_PRIVATE_STORE && ins->spill_access) {
         EXPECT_GE(ins->immediate, AGX_APPLE10_COMPACT_SPILL_SLOTS);
         priv_st++;
      }
   }
   EXPECT_GT(compact_ld, 0u);
   EXPECT_GT(compact_st, 0u);
   EXPECT_GT(priv_ld, 0u);
   EXPECT_GT(priv_st, 0u);
   {
      PhysVirSim sim(2048);
      sim.gpr[8] = 11u;
      sim.exec_block(p.blocks);
      EXPECT_EQ(sim.gpr[8], exp);
   }

   /* Apple9: slots in [512, 1023] still use compact SPILL_LOAD/STORE. */
   build_heavy_spill(AGX_ARCH_APPLE9);
   auto opts9 = validated_opts();
   opts9.skip_schedule = true;
   apple9_ra_assign_result res9 = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts9, &res9)) << (res9.error ?: "");
   EXPECT_TRUE(res9.has_spills);
   EXPECT_GT(res9.spill_slots, AGX_APPLE10_COMPACT_SPILL_SLOTS);
   unsigned a9_priv = 0, a9_high_compact = 0;
   agx_apple9_foreach_instr_global(&p, _b, ins) {
      if ((ins->op == AGX_APPLE9_VIR_PRIVATE_LOAD ||
           ins->op == AGX_APPLE9_VIR_PRIVATE_STORE) &&
          ins->spill_access)
         a9_priv++;
      if ((ins->op == AGX_APPLE9_VIR_SPILL_LOAD ||
           ins->op == AGX_APPLE9_VIR_SPILL_STORE) &&
          ins->immediate >= AGX_APPLE10_COMPACT_SPILL_SLOTS)
         a9_high_compact++;
   }
   EXPECT_EQ(a9_priv, 0u);
   EXPECT_GT(a9_high_compact, 0u);
}

TEST_F(Apple9RaTest, Apple10Mma16AlignmentTiedLiveAfterAndLoopCoalescing)
{
   /* 1. Alignment & tied D==C for both 16-bit (f16) and 8-bit (u8) MMA16,
    *    plus live-after-C copy insertion when C has a later use. */
   for (bool use_u8 : {false, true}) {
      for (bool c_live_after : {false, true}) {
         agx_apple9_vir_finish(&p);
         agx_apple9_vir_init(&p);
         p.arch = AGX_ARCH_APPLE10;
         auto *b0 = agx_apple9_block_create(&p);
         agx_apple9_block_begin(&p, b0);

         /* Occupy r0..r2 so alignment of A, B, and C/D is non-trivial. */
         uint32_t pad[3];
         for (unsigned i = 0; i < 3; ++i)
            pad[i] = get_sr(0xa0 + i);

         enum agx_apple10_mma16_type ty =
            use_u8 ? AGX_APPLE10_MMA16_U8 : AGX_APPLE10_MMA16_F16;
         unsigned ab_w = agx_apple10_mma16_type_gprs(ty);
         uint32_t a[4], b[4], c[8];
         for (unsigned i = 0; i < ab_w; ++i)
            a[i] = get_sr(0xa0);
         for (unsigned i = 0; i < ab_w; ++i)
            b[i] = get_sr(0xa1);
         for (unsigned i = 0; i < 8; ++i)
            c[i] = get_sr(0xa2);

         uint32_t d = agx_apple9_vir_emit_mma16(&p, a, b, c, ty, ty);
         ASSERT_NE(d, AGX_APPLE9_VREG_INVALID);

         uint32_t out = iadd(pad[0], iadd(pad[1], pad[2]));
         for (unsigned i = 0; i < 8; ++i)
            out = iadd(out, d + i);
         if (c_live_after) {
            for (unsigned i = 0; i < 8; ++i)
               out = iadd(out, c[i]);
         }
         a9_test_set_output(&p, out);
         a9_test_cfg_init(&p, {b0});

         auto opts = apple9_ra_assign_default_options_for_arch(AGX_ARCH_APPLE10);
         opts.validate = true;
         opts.skip_schedule = true;
         apple9_ra_assign_result res = {};
         ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
            << "u8=" << use_u8 << " live_c=" << c_live_after << ": "
            << (res.error ?: "");

         unsigned saw_mma = 0;
         agx_apple9_foreach_instr_global(&p, _b, ins) {
            if (ins->op != AGX_APPLE9_VIR_MMA16)
               continue;
            saw_mma++;
            unsigned dr = ins->dst.value;
            unsigned ar = a9_src_at(ins, 0).value;
            unsigned br = a9_src_at(ins, ab_w).value;
            unsigned cr = a9_src_at(ins, 2 * ab_w).value;
            EXPECT_EQ(dr % 8u, 0u);
            EXPECT_LE(dr + 8u, 120u); /* 126 rounded down to multiple of 8 */
            EXPECT_EQ(ar % ab_w, 0u);
            EXPECT_EQ(br % 4u, 0u);
            EXPECT_EQ(cr, dr); /* Tied D == C */
            for (unsigned k = 0; k < ab_w; ++k) {
               EXPECT_EQ(a9_src_at(ins, k).value, ar + k);
               EXPECT_EQ(a9_src_at(ins, ab_w + k).value, br + k);
            }
            for (unsigned k = 0; k < 8u; ++k)
               EXPECT_EQ(a9_src_at(ins, 2 * ab_w + k).value, cr + k);
         }
         EXPECT_EQ(saw_mma, 1u);
         if (c_live_after) {
            EXPECT_GE(res.num_copies_emitted, 8u);
         }
      }
   }

   /* 2. Near-full 126-GPR file with MMA16: D/C must stay <= r112 (112+8 = 120 <= 126),
    *    never overflowing into r120..r125. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      constexpr unsigned kFill = 104;
      uint32_t live[kFill];
      for (unsigned i = 0; i < kFill; ++i)
         live[i] = get_sr(0xa0 + (i & 3u));
      uint32_t a[4], b[4];
      for (unsigned i = 0; i < 4; ++i) {
         a[i] = live[i];
         b[i] = live[4 + i];
      }
      uint32_t d = agx_apple9_vir_emit_mma16(&p, a, b, nullptr,
                                             AGX_APPLE10_MMA16_BF16,
                                             AGX_APPLE10_MMA16_BF16);
      ASSERT_NE(d, AGX_APPLE9_VREG_INVALID);
      uint32_t acc = d;
      for (unsigned i = 1; i < 8; ++i)
         acc = iadd(acc, d + i);
      for (unsigned i = 0; i < kFill; ++i)
         acc = iadd(acc, live[i]);
      a9_test_set_output(&p, acc);
      a9_test_cfg_init(&p, {b0});

      auto opts = apple9_ra_assign_default_options_for_arch(AGX_ARCH_APPLE10);
      opts.validate = true;
      opts.skip_schedule = true;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_MMA16) {
            EXPECT_EQ(ins->dst.value % 8u, 0u);
            EXPECT_LE(ins->dst.value + 8u, 120u);
         }
      }
   }

   /* 3. Loop with phi-carried 8-register MMA16 accumulator coalesced with 0 copies
    *    inside the loop + chain bit set on first of two same-D MMA16s! */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *entry = agx_apple9_block_create(&p);
      auto *hdr = agx_apple9_block_create(&p);
      auto *body = agx_apple9_block_create(&p);
      auto *exit_b = agx_apple9_block_create(&p);

      agx_apple9_block_begin(&p, entry);
      /* Occupy r0 with loop counter / base index so r0..r7 is NOT free for an
       * 8-aligned accumulator; the allocator must coalesce the phi web into r8..r15. */
      uint32_t idx_init = get_sr(0xa0);
      uint32_t c_init[8];
      for (unsigned i = 0; i < 8; ++i)
         c_init[i] = imm(0);

      agx_apple9_block_begin(&p, hdr);
      uint32_t idx_phi = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);
      uint32_t acc_phi[8];
      for (unsigned i = 0; i < 8; ++i)
         acc_phi[i] = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);

      agx_apple9_block_begin(&p, body);
      /* Two back-to-back accumulating MMA16s fed by device loads so we verify:
       *  - 0 copies for the 8-word accumulator AND loads across the loop
       *  - chain == true on MMA16 #1, chain == false on MMA16 #2
       *  - load wait_mask folded inline on MMA16 (0 standalone WAITs) */
      agx_apple9_device_load_contract dlc = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
      };
      uint32_t a1 = a9_emit_device_load(&p, 0, idx_phi, 4, 32, &dlc);
      uint32_t b1 = a9_emit_device_load(&p, 1, idx_phi, 4, 32, &dlc);
      uint32_t a1v[4] = {a1, a1 + 1, a1 + 2, a1 + 3};
      uint32_t b1v[4] = {b1, b1 + 1, b1 + 2, b1 + 3};
      uint32_t d1 = agx_apple9_vir_emit_mma16(&p, a1v, b1v, acc_phi,
                                              AGX_APPLE10_MMA16_F16,
                                              AGX_APPLE10_MMA16_F16);
      ASSERT_NE(d1, AGX_APPLE9_VREG_INVALID);

      uint32_t one = imm(1);
      uint32_t idx_next = iadd(idx_phi, one);
      uint32_t a2 = a9_emit_device_load(&p, 0, idx_next, 4, 32, &dlc);
      uint32_t b2 = a9_emit_device_load(&p, 1, idx_next, 4, 32, &dlc);
      uint32_t a2v[4] = {a2, a2 + 1, a2 + 2, a2 + 3};
      uint32_t b2v[4] = {b2, b2 + 1, b2 + 2, b2 + 3};
      uint32_t d1v[8];
      for (unsigned i = 0; i < 8; ++i)
         d1v[i] = d1 + i;
      uint32_t d2 = agx_apple9_vir_emit_mma16(&p, a2v, b2v, d1v,
                                              AGX_APPLE10_MMA16_F16,
                                              AGX_APPLE10_MMA16_F16);
      ASSERT_NE(d2, AGX_APPLE9_VREG_INVALID);

      agx_apple9_block_begin(&p, exit_b);
      uint32_t out = idx_phi;
      for (unsigned i = 0; i < 8; ++i)
         out = iadd(out, acc_phi[i]);
      a9_test_set_output(&p, out);

      a9_test_cfg_init(&p, {entry, hdr, body, exit_b});
      a9_test_cfg_edge(entry, hdr);
      a9_test_cfg_edge(hdr, body);
      a9_test_cfg_edge(hdr, exit_b);
      a9_test_cfg_edge(body, hdr);

      auto *phi = agx_apple9_block_first_instr(hdr);
      *a9_src_ptr(phi, 0) = a9_ssa(idx_init);
      *a9_src_ptr(phi, 1) = a9_ssa(idx_next);
      phi = agx_apple9_instr_next(phi);
      for (unsigned i = 0; i < 8; ++i) {
         *a9_src_ptr(phi, 0) = a9_ssa(c_init[i]);
         *a9_src_ptr(phi, 1) = a9_ssa(d2 + i);
         phi = agx_apple9_instr_next(phi);
      }

      auto opts = apple9_ra_assign_default_options_for_arch(AGX_ARCH_APPLE10);
      opts.validate = true;
      opts.skip_schedule = true;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      EXPECT_FALSE(res.has_spills);

      /* Check 0 copies (IOR/IXOR) inside the loop header and body for the
       * 8-register accumulator! */
      auto *pe = p.blocks, *ph = pe->next, *pb = ph->next;
      unsigned loop_copies = 0;
      agx_apple9_foreach_instr_in_block(ph, ins)
         loop_copies += (ins->op == AGX_APPLE9_VIR_IOR || ins->op == AGX_APPLE9_VIR_IXOR);
      agx_apple9_foreach_instr_in_block(pb, ins)
         loop_copies += (ins->op == AGX_APPLE9_VIR_IOR || ins->op == AGX_APPLE9_VIR_IXOR);
      EXPECT_EQ(loop_copies, 0u);

      /* Check MMA16 alignment, tied D1 == D2, chain bit, and inline wait_mask. */
      std::vector<const agx_apple9_vir_instr *> mmas;
      agx_apple9_foreach_instr_in_block(pb, ins) {
         if (ins->op == AGX_APPLE9_VIR_MMA16)
            mmas.push_back(ins);
      }
      ASSERT_EQ(mmas.size(), 2u);
      EXPECT_EQ(mmas[0]->dst.value % 8u, 0u);
      EXPECT_EQ(mmas[0]->dst.value, mmas[1]->dst.value);
      EXPECT_EQ(a9_src_at(mmas[0], 8).value, mmas[0]->dst.value);
      EXPECT_EQ(a9_src_at(mmas[1], 8).value, mmas[1]->dst.value);
      EXPECT_TRUE(mmas[0]->u.mma16.chain);
      EXPECT_FALSE(mmas[1]->u.mma16.chain);
      EXPECT_NE(mmas[0]->wait_mask, 0u);
      EXPECT_NE(mmas[1]->wait_mask, 0u);
   }
}

TEST_F(Apple9RaTest, Apple10ScoreboardRegisterOnlyWaitAndDeviceFenceDrain)
{
   const char *reason = nullptr;

   /* 1. Apple10 standalone WAIT for pure device/shared/private loads marks
    *    wait_register_only = true; mixing a texture/atomic/spill clears it. */
   for (int kind = 0; kind < 4; ++kind) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      /* Load 1 (device load -> slot 6) */
      auto ld1 = a9_mk(AGX_APPLE9_VIR_DEVICE_LOAD, a9_dst_gpr(4, 1), {a9_gpr(2)}, 0);
      ld1.u.mem.bits = 32;
      ld1.u.mem.components = 1;
      ld1.u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &ld1), nullptr);

      /* Producer 2:
       * kind 0: SHARED_LOAD (register load -> wait_register_only = true)
       * kind 1: PRIVATE_LOAD with spill_access=true (spill -> wait_register_only = false)
       * kind 2: TEXTURE_SAMPLE (texture -> wait_register_only = false)
       * kind 3: SPILL_LOAD (spill -> wait_register_only = false) */
      if (kind == 0) {
         auto ld2 = a9_mk(AGX_APPLE9_VIR_SHARED_LOAD, a9_dst_gpr(5, 1), {a9_gpr(2)}, 0);
         ld2.u.mem.bits = 32;
         ld2.u.mem.components = 1;
         ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &ld2), nullptr);
      } else if (kind == 1) {
         auto ld2 = a9_mk(AGX_APPLE9_VIR_PRIVATE_LOAD, a9_dst_gpr(5, 1), {a9_gpr(2)}, 600);
         ld2.u.mem.bits = 32;
         ld2.u.mem.components = 1;
         ld2.spill_access = 1;
         ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &ld2), nullptr);
      } else if (kind == 2) {
         auto tex = a9_mk(AGX_APPLE9_VIR_TEXTURE_SAMPLE, a9_dst_gpr(5, 1), {a9_pub(0)}, 0);
         tex.u.tex.dimension = 0;
         ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &tex), nullptr);
      } else {
         auto sl = a9_mk(AGX_APPLE9_VIR_SPILL_LOAD, a9_dst_gpr(5, 1), {}, 10);
         sl.spill_access = 1;
         ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &sl), nullptr);
      }

      /* Self-copy IOR on r4 and r5 forces a standalone WAIT if both slots are
       * needed, or use a compact 4B IADD (wait_kind = INDEX -> 2 slots splits
       * into standalone VIR_WAIT!). Use two separate consumers or an op with
       * INDEX wait_kind: compact IADD r6, r4, r5 (no mods, regs < 64) has
       * wait_kind INDEX when wait_mask has 2 bits? Check: use a coalesced
       * identity IOR r4, r4, r4 plus wait on both via block-end drain! */
      auto add = a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(6, 1), {a9_gpr(4), a9_gpr(5)}, 0);
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &add), nullptr);

      /* Force a standalone wait by ending the block (drain) after both loads
       * on a second pair, OR check the wait emitted before FADD if FADD had
       * INDEX wait, OR let's use a 1-slot INDEX op: IOR r4, r4, r4 after ld1
       * and IOR r5, r5, r5 after ld2! Better: test BOTH:
       *  - identity IOR r4, r4, r4 + identity IOR r5, r5, r5 produces standalone
       *    VIR_WAIT for ld1 and ld2 individually! */
      agx_apple9_vir_remove(&p, agx_apple9_block_last_instr(b0));
      auto id1 = a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_gpr(4, 1), {a9_gpr(4), a9_gpr(4)}, 0);
      auto id2 = a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_gpr(5, 1), {a9_gpr(5), a9_gpr(5)}, 0);
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &id1), nullptr);
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &id2), nullptr);

      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      unsigned waits = 0;
      bool saw_reg_only = false, saw_drain = false;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_WAIT) {
            waits++;
            if (ins->wait_register_only)
               saw_reg_only = true;
            else
               saw_drain = true;
         }
      }
      ASSERT_EQ(waits, 1u) << "adjacent WAITs should coalesce, kind=" << kind;
      if (kind == 0) {
         EXPECT_TRUE(saw_reg_only);
         EXPECT_FALSE(saw_drain);
      } else {
         EXPECT_FALSE(saw_reg_only);
         EXPECT_TRUE(saw_drain);
      }
   }

   /* 2. Apple10 DEVICE_FENCE drains ALL pending producers (including plain
    *    loads & textures) with a draining standalone WAIT (wait_register_only=false),
    *    while Apple9 DEVICE_FENCE still exempts plain loads. */
   for (enum agx_arch arch : {AGX_ARCH_APPLE9, AGX_ARCH_APPLE10}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      p.arch = arch;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      auto ld = a9_mk(AGX_APPLE9_VIR_DEVICE_LOAD, a9_dst_gpr(4, 1), {a9_gpr(2)}, 0);
      ld.u.mem.bits = 32;
      ld.u.mem.components = 1;
      ld.u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &ld), nullptr);

      auto fence = a9_mk(AGX_APPLE9_VIR_DEVICE_FENCE, a9_dst_none(), {},
                         AGX_APPLE9_FENCE_DEVICE);
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &fence), nullptr);

      auto use = a9_mk(AGX_APPLE9_VIR_IADD, a9_dst_gpr(6, 1), {a9_gpr(4), a9_gpr(4)}, 0);
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &use), nullptr);
      auto halt = a9_mk(AGX_APPLE9_VIR_HALT, a9_dst_none());
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &halt), nullptr);

      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      const agx_apple9_vir_instr *fence_ins = nullptr, *use_ins = nullptr;
      const agx_apple9_vir_instr *pre_fence_wait = nullptr;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_DEVICE_FENCE) {
            fence_ins = ins;
            auto *prev = agx_apple9_instr_prev(ins);
            if (prev && prev->op == AGX_APPLE9_VIR_WAIT)
               pre_fence_wait = prev;
         } else if (ins->op == AGX_APPLE9_VIR_IADD) {
            use_ins = ins;
         }
      }
      ASSERT_NE(fence_ins, nullptr);
      ASSERT_NE(use_ins, nullptr);
      if (arch == AGX_ARCH_APPLE10) {
         ASSERT_NE(pre_fence_wait, nullptr);
         EXPECT_NE(pre_fence_wait->immediate, 0u);
         EXPECT_FALSE(pre_fence_wait->wait_register_only);
         EXPECT_EQ(fence_ins->wait_mask, 0u);
         /* Already drained before the fence, so IADD needs no wait. */
         EXPECT_EQ(use_ins->wait_mask, 0u);
      } else {
         /* Apple9 plain DEVICE_FENCE leaves DEVICE_LOAD pending until IADD. */
         EXPECT_EQ(pre_fence_wait, nullptr);
         EXPECT_EQ(fence_ins->wait_mask, 0u);
         EXPECT_NE(use_ins->wait_mask, 0u);
      }
   }

   /* 3. VIR_MMA16 folds multi-slot wait_mask inline with 0 standalone WAITs. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      /* Issue 8 scalar DEVICE_LOADs into r8..r15: APPLE9_SLOT_SHARE_LIMIT (7)
       * forces the 8th load onto a second scoreboard slot, so VIR_MMA16 must
       * wait on 2 slots and fold both inline (0 standalone WAITs). */
      for (unsigned i = 0; i < 8; ++i) {
         auto ld = a9_mk(AGX_APPLE9_VIR_DEVICE_LOAD, a9_dst_gpr(8 + i, 1),
                         {a9_gpr(2)}, i);
         ld.u.mem.bits = 32;
         ld.u.mem.components = 1;
         ld.u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
         ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &ld), nullptr);
      }

      agx_apple9_vir_instr mma = {};
      mma.op = AGX_APPLE9_VIR_MMA16;
      mma.dst = a9_dst_gpr(16, 8);
      mma.u.mma16.a_type = AGX_APPLE10_MMA16_F16;
      mma.u.mma16.b_type = AGX_APPLE10_MMA16_F16;
      mma.u.mma16.accumulate = false;
      ASSERT_TRUE(agx_apple9_vir_alloc_srcs(&mma, 8));
      for (unsigned i = 0; i < 4; ++i) {
         *a9_src_ptr(&mma, i) = a9_gpr(8 + i);
         *a9_src_ptr(&mma, 4 + i) = a9_gpr(12 + i);
      }
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &mma), nullptr);
      free(mma.ext_srcs);

      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      unsigned waits = 0, mma_wait = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_WAIT)
            waits++;
         else if (ins->op == AGX_APPLE9_VIR_MMA16)
            mma_wait = ins->wait_mask;
      }
      EXPECT_EQ(waits, 0u);
      EXPECT_GE(util_bitcount(mma_wait), 2);
   }
}

/* [P1-2] Apple10 VIR_MMA16 shader with high demand (~118..121) and no_spill=false
 * must cleanly spill (using 126->120 alignment rounding and widened has_backup)
 * instead of aborting RA, passing APPLE9_RA_VALIDATE=1. */
TEST_F(Apple9RaTest, Apple10Mma16HighDemandAlignmentSpill)
{
   for (unsigned live_scalars : {98u, 101u}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      p.no_spill = false;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t seed = agx_apple9_vir_emit_entry_reg(&p, 8);
      uint32_t one = imm(1);

      /* Build A (4 regs), B (4 regs), C (8 regs) = 16 regs + live_scalars
       * simultaneously live across an accumulating VIR_MMA16 (demand ~118..121
       * with live C retained past MMA16 to force an 8-reg tied relocation copy!). */
      uint32_t a[4], b[4], c[8];
      uint32_t cur = iadd(seed, one);
      for (unsigned i = 0; i < 4; ++i)
         a[i] = cur = iadd(cur, one);
      for (unsigned i = 0; i < 4; ++i)
         b[i] = cur = iadd(cur, one);
      for (unsigned i = 0; i < 8; ++i)
         c[i] = cur = iadd(cur, one);

      std::vector<uint32_t> scalars(live_scalars);
      for (unsigned i = 0; i < live_scalars; ++i)
         scalars[i] = cur = iadd(cur, one);

      uint32_t d = agx_apple9_vir_emit_mma16(
         &p, a, b, c, AGX_APPLE10_MMA16_F16, AGX_APPLE10_MMA16_F16);
      ASSERT_NE(d, AGX_APPLE9_VREG_INVALID);

      /* Keep C, scalars, and D all live past MMA16. */
      uint32_t acc = d;
      for (unsigned i = 1; i < 8; ++i)
         acc = iadd(acc, d + i);
      for (unsigned i = 0; i < 8; ++i)
         acc = iadd(acc, c[i]);
      for (unsigned i = 0; i < live_scalars; ++i)
         acc = iadd(acc, scalars[i]);

      a9_test_set_output(&p, acc);
      a9_test_cfg_init(&p, {b0});

      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason))
         << "live_scalars=" << live_scalars << " err=" << (reason ?: "");

      unsigned saw_mma = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_MMA16) {
            EXPECT_EQ(ins->dst.value % 8u, 0u);
            EXPECT_LE(ins->dst.value + 8u, AGX_APPLE10_GPR_COUNT);
            EXPECT_EQ(a9_src_at(ins, 0).value % 4u, 0u);
            EXPECT_EQ(a9_src_at(ins, 4).value % 4u, 0u);
            EXPECT_EQ(a9_src_at(ins, 8).value, ins->dst.value);
            saw_mma++;
         }
      }
      EXPECT_EQ(saw_mma, 1u);
   }
}

/* [P1-3] Apple10 VIR_ZERO_HI16 with immediate == 1 (ZERO_LO16) caps both dst
 * and src to r0..r63 even under high register pressure (>80 live values) and
 * packs cleanly as 4B 03 00 00 00. */
TEST_F(Apple9RaTest, Apple10ZeroLo16MaxGpr63UnderPressure)
{
   p.arch = AGX_ARCH_APPLE10;
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t seed = agx_apple9_vir_emit_entry_reg(&p, 8);
   uint32_t one = imm(1);
   constexpr unsigned kLive = 88;
   std::vector<uint32_t> vals(kLive);
   vals[0] = iadd(seed, one);
   for (unsigned i = 1; i < kLive; ++i)
      vals[i] = iadd(vals[i - 1], one);

   /* 1. Live-through source (vals[80] also consumed after ZERO_LO16). */
   uint32_t z_live =
      agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ZERO_HI16, &vals[80], 1, 1);
   ASSERT_NE(z_live, AGX_APPLE9_VREG_INVALID);

   /* 2. Killed source (temp dies at ZERO_LO16). */
   uint32_t dead_src = iadd(vals[81], vals[82]);
   uint32_t z_kill =
      agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ZERO_HI16, &dead_src, 1, 1);
   ASSERT_NE(z_kill, AGX_APPLE9_VREG_INVALID);

   uint32_t acc = iadd(z_live, z_kill);
   for (unsigned i = 0; i < kLive; ++i)
      acc = iadd(acc, vals[i]);
   a9_test_set_output(&p, acc);
   a9_test_cfg_init(&p, {b0});

   auto opts = apple9_ra_assign_default_options_for_arch(AGX_ARCH_APPLE10);
   opts.validate = true;
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
   EXPECT_FALSE(res.has_spills);
   EXPECT_GT(res.max_phys_gpr, 75u);

   unsigned saw_zlo = 0;
   agx_apple9_foreach_instr_global(&p, _b, ins) {
      if (ins->op == AGX_APPLE9_VIR_ZERO_HI16 && ins->immediate == 1) {
         ASSERT_TRUE(a9_dst_is_gpr(ins->dst));
         ASSERT_TRUE(a9_src_is_gpr(a9_src_at(ins, 0)));
         EXPECT_LE(ins->dst.value, 63u);
         EXPECT_LE(a9_src_at(ins, 0).value, 63u);
         EXPECT_EQ(ins->dst.value, a9_src_at(ins, 0).value);
         struct agx_apple9_packed_instruction packed = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(
            ins, AGX_ARCH_APPLE10, &packed, &reason))
            << (reason ?: "");
         EXPECT_EQ(packed.length, 4u);
         saw_zlo++;
      }
   }
   EXPECT_EQ(saw_zlo, 2u);
}

/* Regression test for spill_block::{W_entry,W_exit} sizing under 16-bit
 * half-register RA: >128 simultaneously live half-register values across a
 * block boundary during spilling must fit in AGX_MAX_HALF_REGISTER_COUNT
 * without overflowing into adjacent spill_block fields. */
TEST_F(Apple9RaTest, HalfRegisterSpillLiveOutExceeds128)
{
   auto *b0 = agx_apple9_block_create(&p);
   auto *b1 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t gid = get_sr(0xa0);
   agx_apple9_device_load_contract dlc = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
   };
   uint32_t seed = a9_emit_device_load(&p, 0, gid, 1, 16, &dlc);
   ASSERT_NE(seed, AGX_APPLE9_VREG_INVALID);

   constexpr unsigned kLive = 220;
   std::vector<uint32_t> vals(kLive);
   uint32_t prev = seed;
   for (unsigned i = 0; i < kLive; ++i) {
      uint32_t k = imm(0x3c00u + (i & 0x3ffu));
      uint32_t s[2] = {prev, k};
      vals[i] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
      ASSERT_NE(vals[i], AGX_APPLE9_VREG_INVALID);
      prev = vals[i];
   }

   agx_apple9_block_begin(&p, b1);
   uint32_t acc = vals[0];
   for (unsigned i = 1; i < kLive; ++i) {
      uint32_t s[2] = {acc, vals[i]};
      acc = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
   }
   ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &acc, 1, 16));
   a9_test_cfg_init(&p, {b0, b1});
   a9_test_cfg_edge(b0, b1);

   auto opts = validated_opts();
   opts.max_gprs = 96; /* 192 half-registers < 220 live halves -> spills with >128 W_exit entries */
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
   EXPECT_TRUE(res.has_spills);
}

/* High-pressure block (> near_spill before a WORKGROUP_BARRIER) whose
 * post-barrier shared-load/MMA segment fits comfortably below arch_gprs must
 * still latency-schedule the post-barrier segment without introducing spills. */
TEST_F(Apple9RaTest, HighPressureBarrierSegmentLatencySched)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t gid = get_sr(0xa0);
   agx_apple9_device_load_contract dlc = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
   };

   /* 80 live values carried across the entire block so min_all > near_spill (80). */
   constexpr unsigned kKeep = 80;
   std::vector<uint32_t> keep(kKeep);
   for (unsigned i = 0; i < kKeep; ++i)
      keep[i] = iadd(gid, imm(i + 1u));

   /* Pre-barrier high-pressure device loads pushing block min_all to ~88. */
   uint32_t dl0 = a9_emit_device_load(&p, 0, gid, 4, 32, &dlc);
   uint32_t dl1 = a9_emit_device_load(&p, 0, iadd(gid, imm(16u)), 4, 32, &dlc);
   ASSERT_NE(dl0, AGX_APPLE9_VREG_INVALID);
   ASSERT_NE(dl1, AGX_APPLE9_VREG_INVALID);
   uint32_t sh_addr = imm(0);
   uint32_t st0[5] = {dl0, dl0 + 1, dl0 + 2, dl0 + 3, sh_addr};
   uint32_t st1[5] = {dl1, dl1 + 1, dl1 + 2, dl1 + 3, iadd(sh_addr, imm(16u))};
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_SHARED_STORE, st0, 5, 0));
   agx_apple9_last_instr(&p)->u.mem.bits = 32;
   agx_apple9_last_instr(&p)->u.mem.components = 4;
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_SHARED_STORE, st1, 5, 0));
   agx_apple9_last_instr(&p)->u.mem.bits = 32;
   agx_apple9_last_instr(&p)->u.mem.components = 4;

   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0,
      AGX_APPLE9_WORKGROUP_BARRIER_SHARED));

   /* Post-barrier segment: 4 independent SHARED_LOAD -> MMA pairs serialized
    * in input order. Segment pressure is ~83 <= 92, so the scheduler should
    * hoist multiple SHARED_LOADs before the first MMA without spilling. */
   uint32_t a_val = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SHARED_LOAD, &sh_addr, 1, 0);
   agx_apple9_last_instr(&p)->u.mem.bits = 32;
   agx_apple9_last_instr(&p)->u.mem.components = 1;
   uint32_t mma_flags = agx_apple9_mma_flags(AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
                                             AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, true);
   for (unsigned n = 0; n < 4; ++n) {
      uint32_t b_val = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_SHARED_LOAD, &sh_addr, 1, 0);
      auto *ld = agx_apple9_last_instr(&p);
      ld->u.mem.bits = 32;
      ld->u.mem.components = 1;
      ld->u.mem.offset = (n + 1u) * 4u;
      uint32_t msrcs[3] = {a_val, b_val, keep[n]};
      keep[n] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_MMA, msrcs, 3, mma_flags);
   }

   uint32_t acc = keep[0];
   for (unsigned i = 1; i < kKeep; ++i)
      acc = iadd(acc, keep[i]);
   ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &acc, 1, 32));
   a9_test_cfg_init(&p, {b0});

   apple9_ra_sched_options sopts = {};
   sopts.latency = true;
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &sopts));

   /* Count SHARED_LOADs issued after WORKGROUP_BARRIER before the first MMA. */
   bool past_barrier = false;
   unsigned loads_before_first_mma = 0;
   agx_apple9_foreach_instr_in_block(b0, ins) {
      if (ins->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER) {
         past_barrier = true;
         continue;
      }
      if (!past_barrier)
         continue;
      if (ins->op == AGX_APPLE9_VIR_SHARED_LOAD)
         loads_before_first_mma++;
      else if (ins->op == AGX_APPLE9_VIR_MMA)
         break;
   }
   /* Original order had only 2 loads (a_val + b_val[0]) before first MMA;
    * latency scheduling must hoist additional B loads ahead of the first MMA. */
   EXPECT_GE(loads_before_first_mma, 3u);

   auto opts = validated_opts();
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
   EXPECT_FALSE(res.has_spills);
}

TEST_F(Apple9RaTest, HalfRegisterSchedulerPressureAndLatencyHiding)
{
   /* 1. 32 simultaneously live 16-bit FP16 values count as 1 half-reg each
    *    (~17 GPRs) in liveness & scheduling on Apple9, vs ~33 GPRs for 32-bit
    *    FADD or Apple10 (where half-reg RA stays opted out). */
   auto measure_peak = [&](enum agx_arch arch, bool use_fp16) -> unsigned {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      p.arch = arch;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t gid = get_sr(0xa0);
      agx_apple9_device_load_contract dlc = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
      };
      uint32_t seed = a9_emit_device_load(&p, 0, gid, 1, use_fp16 ? 16 : 32, &dlc);
      EXPECT_NE(seed, AGX_APPLE9_VREG_INVALID);

      constexpr unsigned kLive = 32;
      uint32_t vals[kLive];
      uint32_t prev = seed;
      const enum agx_apple9_vir_opcode op =
         use_fp16 ? AGX_APPLE9_VIR_HADD : AGX_APPLE9_VIR_FADD;
      for (unsigned i = 0; i < kLive; ++i) {
         uint32_t s[2] = {prev, seed};
         vals[i] = agx_apple9_vir_emit(&p, op, s, 2, 0);
         EXPECT_NE(vals[i], AGX_APPLE9_VREG_INVALID);
         prev = vals[i];
      }
      EXPECT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0,
         AGX_APPLE9_WORKGROUP_BARRIER_SHARED));
      uint32_t acc = vals[0];
      for (unsigned i = 1; i < kLive; ++i) {
         uint32_t s[2] = {acc, vals[i]};
         acc = agx_apple9_vir_emit(&p, op, s, 2, 0);
      }
      EXPECT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &acc, 1,
                                                   use_fp16 ? 16 : 32));
      a9_test_cfg_init(&p, {b0});

      apple9_ra_liveness_info live = {};
      EXPECT_TRUE(apple9_ra_liveness(&p, &live));
      unsigned peak = live.peak_live_gprs;
      apple9_ra_liveness_finish(&live);
      return peak;
   };

   const unsigned a9_f16_peak = measure_peak(AGX_ARCH_APPLE9, true);
   const unsigned a9_f32_peak = measure_peak(AGX_ARCH_APPLE9, false);
   const unsigned a10_f16_peak = measure_peak(AGX_ARCH_APPLE10, true);
   EXPECT_LE(a9_f16_peak, 19u);
   EXPECT_GE(a9_f32_peak, 32u);
   EXPECT_GE(a10_f16_peak, 32u);

   /* 2. 84 simultaneously live 16-bit FP16 values occupy 84 half-regs (42 GPRs),
    *    well below near_spill (160 half-regs / 80 GPRs). A coarse 32-bit
    *    scheduler would treat 84 > 80 as near-spill and disable latency hiding,
    *    leaving independent 16-bit DEVICE_LOADs serialized with their HADDs. */
   {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t gid = get_sr(0xa0);
      agx_apple9_device_load_contract dlc = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
      };
      uint32_t seed = a9_emit_device_load(&p, 0, gid, 1, 16, &dlc);
      ASSERT_NE(seed, AGX_APPLE9_VREG_INVALID);

      constexpr unsigned kLive = 84;
      uint32_t live_h[kLive];
      uint32_t prev = seed;
      for (unsigned i = 0; i < kLive; ++i) {
         uint32_t s[2] = {prev, seed};
         live_h[i] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
         ASSERT_NE(live_h[i], AGX_APPLE9_VREG_INVALID);
         prev = live_h[i];
      }

      /* 4 independent 16-bit DEVICE_LOAD -> HADD pairs serialized in input order. */
      uint32_t pair_out[4];
      for (unsigned k = 0; k < 4; ++k) {
         uint32_t idx = iadd(gid, imm(k + 1u));
         uint32_t ld = a9_emit_device_load(&p, 0, idx, 1, 16, &dlc);
         ASSERT_NE(ld, AGX_APPLE9_VREG_INVALID);
         uint32_t s[2] = {ld, live_h[k]};
         pair_out[k] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
         ASSERT_NE(pair_out[k], AGX_APPLE9_VREG_INVALID);
      }

      uint32_t acc = pair_out[0];
      for (unsigned k = 1; k < 4; ++k) {
         uint32_t s[2] = {acc, pair_out[k]};
         acc = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
      }
      for (unsigned i = 4; i < kLive; ++i) {
         uint32_t s[2] = {acc, live_h[i]};
         acc = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
      }
      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &acc, 1, 16));
      a9_test_cfg_init(&p, {b0});

      apple9_ra_liveness_info liveness = {};
      apple9_ra_sched_options sopts = {};
      sopts.latency = true;
      sopts.liveness_out = &liveness;
      ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &sopts));
      EXPECT_LE(liveness.peak_live_gprs, 54u);

      /* Count how many of the 4 independent DEVICE_LOADs issue before the
       * first of the 4 consuming HADDs (after skipping the initial seed load
       * and the 84 setup HADDs). */
      unsigned loads_before_first_pair_hadd = 0;
      unsigned total_loads_seen = 0;
      agx_apple9_foreach_instr_in_block(b0, ins) {
         if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
            total_loads_seen++;
            if (total_loads_seen > 1u)
               loads_before_first_pair_hadd++;
         } else if (ins->op == AGX_APPLE9_VIR_HADD && a9_dst_is_ssa(ins->dst)) {
            bool is_pair = false;
            for (unsigned k = 0; k < 4; ++k)
               is_pair |= (ins->dst.value == pair_out[k]);
            if (is_pair)
               break;
         }
      }
      EXPECT_GE(loads_before_first_pair_hadd, 3u);
      apple9_ra_liveness_finish(&liveness);

      auto opts = validated_opts();
      opts.skip_schedule = true;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
      EXPECT_FALSE(res.has_spills);
      EXPECT_GT(verify_pack_all(&p), 0u);
   }
}

/* Half-register spill/reload lowering must bounce through
 * reserved_low_gprs + A9_COPY_REG and never clobber reserved low ABI GPRs. */
TEST_F(Apple9RaTest, HalfRegisterSpillRespectsReservedLowGprs)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t gid = get_sr(0xa0);
   agx_apple9_device_load_contract dlc = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO,
   };
   uint32_t seed = a9_emit_device_load(&p, 0, gid, 1, 16, &dlc);
   ASSERT_NE(seed, AGX_APPLE9_VREG_INVALID);

   constexpr unsigned kLive = 28;
   uint32_t vals[kLive];
   uint32_t prev = seed;
   for (unsigned i = 0; i < kLive; ++i) {
      uint32_t s[2] = {prev, seed};
      vals[i] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
      ASSERT_NE(vals[i], AGX_APPLE9_VREG_INVALID);
      prev = vals[i];
   }
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0,
      AGX_APPLE9_WORKGROUP_BARRIER_SHARED));
   uint32_t acc = vals[0];
   for (unsigned i = 1; i < kLive; ++i) {
      uint32_t s[2] = {acc, vals[i]};
      acc = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_HADD, s, 2, 0);
   }
   ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, gid, &acc, 1, 16));
   a9_test_cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.reserved_low_gprs = 2u;
   opts.max_gprs = 14u;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res)) << (res.error ?: "");
   EXPECT_GT(p.scratch_size, 0u);
   EXPECT_GT(res.num_spills_emitted, 0u);

   unsigned bounce_loads = 0;
   agx_apple9_foreach_instr_global(&p, _b, ins) {
      if (a9_dst_is_gpr(ins->dst)) {
         EXPECT_GE(ins->dst.value, 2u) << "clobbered reserved low GPR in op=" << ins->op;
      }
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(ins, s);
         if (a9_src_is_gpr(src)) {
            EXPECT_GE(src.value, 2u) << "read reserved low GPR in op=" << ins->op;
         }
      }
      if (ins->op == AGX_APPLE9_VIR_SPILL_LOAD && a9_dst_is_gpr(ins->dst) &&
          ins->dst.value == 2u)
         bounce_loads++;
   }
   EXPECT_GT(bounce_loads, 0u);
   EXPECT_GT(verify_pack_all(&p), 0u);
}
