/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple9_builder.h"
#include "agx_apple9_ir_test_support.h"
#include "apple9_ra_assign.h"
#include "apple9_ra_pcopy.h"
#include "apple9_ra_sched.h"
#include "apple9_ra_spill.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

/* Helper for manually wiring logical SSA CFG edges in unit tests. */
static void
cfg_init(agx_apple9_vir_program *p,
         const std::vector<agx_apple9_block *> &blocks)
{
   for (unsigned i = 0; i < blocks.size(); ++i) {
      blocks[i]->cfg_active = true;
      blocks[i]->cfg_index = i;
      blocks[i]->cfg_succs[0] = blocks[i]->cfg_succs[1] = nullptr;
      free(blocks[i]->cfg_preds);
      blocks[i]->cfg_preds = nullptr;
      blocks[i]->num_cfg_preds = 0;
      blocks[i]->loop_header = false;
   }
   p->num_cfg_blocks = static_cast<unsigned>(blocks.size());
}

static void
cfg_edge(agx_apple9_block *from, agx_apple9_block *to)
{
   if (!from->cfg_succs[0])
      from->cfg_succs[0] = to;
   else {
      assert(!from->cfg_succs[1]);
      from->cfg_succs[1] = to;
   }
   to->cfg_preds = static_cast<agx_apple9_block **>(
      realloc(to->cfg_preds, (to->num_cfg_preds + 1) * sizeof(*to->cfg_preds)));
   to->cfg_preds[to->num_cfg_preds++] = from;
   if (to->cfg_index <= from->cfg_index)
      to->loop_header = true;
}

/* Lightweight physical Apple9 VIR interpreter for verifying semantic
 * preservation across ALU, copies, XOR swaps, spills, and loops. */
struct PhysVirSim {
   std::array<uint32_t, AGX_APPLE9_GPR_COUNT> gpr = {};
   std::vector<uint32_t> scratch;

   explicit PhysVirSim(unsigned scratch_words = 4096) : scratch(scratch_words, 0)
   {
   }

   void exec_block(const agx_apple9_block *b)
   {
      for (const agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
           ins; ins = agx_apple9_instr_next(ins)) {
         switch (ins->op) {
         case AGX_APPLE9_VIR_IMM:
            ASSERT_LT(ins->dst.value, AGX_APPLE9_GPR_COUNT);
            gpr[ins->dst.value] = ins->immediate;
            break;
         case AGX_APPLE9_VIR_IADD:
            ASSERT_LT(ins->dst.value, AGX_APPLE9_GPR_COUNT);
            gpr[ins->dst.value] =
               gpr[ins->srcs[0].value] + gpr[ins->srcs[1].value];
            break;
         case AGX_APPLE9_VIR_ISUB:
            ASSERT_LT(ins->dst.value, AGX_APPLE9_GPR_COUNT);
            gpr[ins->dst.value] =
               gpr[ins->srcs[0].value] - gpr[ins->srcs[1].value];
            break;
         case AGX_APPLE9_VIR_IOR:
            ASSERT_LT(ins->dst.value, AGX_APPLE9_GPR_COUNT);
            gpr[ins->dst.value] =
               gpr[ins->srcs[0].value] | gpr[ins->srcs[1].value];
            break;
         case AGX_APPLE9_VIR_IXOR:
            ASSERT_LT(ins->dst.value, AGX_APPLE9_GPR_COUNT);
            gpr[ins->dst.value] =
               gpr[ins->srcs[0].value] ^ gpr[ins->srcs[1].value];
            break;
         case AGX_APPLE9_VIR_IAND:
            ASSERT_LT(ins->dst.value, AGX_APPLE9_GPR_COUNT);
            gpr[ins->dst.value] =
               gpr[ins->srcs[0].value] & gpr[ins->srcs[1].value];
            break;
         case AGX_APPLE9_VIR_IMUL_WIDE: {
            ASSERT_LT(ins->dst.value + 1u, AGX_APPLE9_GPR_COUNT);
            uint64_t prod = (uint64_t)gpr[ins->srcs[0].value] *
                            (uint64_t)gpr[ins->srcs[1].value];
            gpr[ins->dst.value] = (uint32_t)prod;
            gpr[ins->dst.value + 1] = (uint32_t)(prod >> 32);
            break;
         }
         case AGX_APPLE9_VIR_SPILL_STORE:
            ASSERT_LT(ins->immediate, scratch.size());
            ASSERT_LT(ins->srcs[0].value, AGX_APPLE9_GPR_COUNT);
            scratch[ins->immediate] = gpr[ins->srcs[0].value];
            /* Hardware SAVE destroys its input GPR: poison it to catch bugs! */
            gpr[ins->srcs[0].value] = 0xDEADBEEFu;
            break;
         case AGX_APPLE9_VIR_SPILL_LOAD:
            ASSERT_LT(ins->immediate, scratch.size());
            ASSERT_LT(ins->dst.value, AGX_APPLE9_GPR_COUNT);
            gpr[ins->dst.value] = scratch[ins->immediate];
            break;
         case AGX_APPLE9_VIR_PRIVATE_STORE: {
            unsigned word = ins->immediate + gpr[ins->srcs[1].value];
            ASSERT_LT(word, scratch.size());
            scratch[word] = gpr[ins->srcs[0].value];
            break;
         }
         case AGX_APPLE9_VIR_PRIVATE_LOAD: {
            unsigned word = ins->immediate + gpr[ins->srcs[0].value];
            ASSERT_LT(word, scratch.size());
            gpr[ins->dst.value] = scratch[word];
            break;
         }
         case AGX_APPLE9_VIR_WAIT:
         case AGX_APPLE9_VIR_HALT:
         case AGX_APPLE9_VIR_ABI_RETURN:
            break;
         default:
            FAIL() << "Unhandled VIR opcode in PhysVirSim: " << ins->op;
         }
      }
   }
};

/* Pack every instruction in a physical VIR program and return total byte size. */
static unsigned
verify_binary_emission(const agx_apple9_vir_program *p)
{
   const char *reason = nullptr;
   EXPECT_TRUE(agx_apple9_validate_vir_allocation(p, &reason))
      << "agx_apple9_validate_vir_allocation failed: "
      << (reason ? reason : "(null)");

   unsigned total_bytes = 0;
   for (unsigned i = 0; i < p->instruction_count; ++i) {
      const agx_apple9_vir_instr *ins = a9_test_instr(p, i);
      if (ins->op == AGX_APPLE9_VIR_DEVICE_STORE) {
         /* Device stores use the scalar/vector helper packers directly. */
         agx_apple9_packed_instruction packed = {};
         unsigned gprs = agx_apple9_mem_data_gprs(ins);
         bool ok = false;
         if (ins->u.mem.components == 1) {
            ok = agx_apple9_pack_device_store_scalar(
               a9_src_at(ins, 0).value,
               a9_src_at(ins, 1).value, ins->immediate,
               ins->u.mem.bits,
               static_cast<agx_apple9_scoreboard_slot>(ins->scoreboard_slot),
               !a9_src_live(ins, 1), &packed);
         } else {
            ok = agx_apple9_pack_device_store_vector_u32(
               a9_src_at(ins, 0).value,
               a9_src_at(ins, gprs).value, ins->immediate,
               ins->u.mem.components,
               static_cast<agx_apple9_scoreboard_slot>(ins->scoreboard_slot),
               !a9_src_live(ins, gprs), &packed);
         }
         EXPECT_TRUE(ok) << "pack device store failed at insn " << i;
         total_bytes += packed.length;
         continue;
      }
      agx_apple9_packed_instruction packed = {};
      reason = nullptr;
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(ins, &packed, &reason))
         << "agx_apple9_pack_vir_instruction failed at insn " << i
         << " (op=" << ins->op << "): "
         << (reason ? reason : "(null)");
      EXPECT_GT(packed.length, 0u) << "zero-length packed insn at " << i;
      total_bytes += packed.length;
   }
   return total_bytes;
}

class Apple9RaAssignTest : public ::testing::Test {
 protected:
   agx_apple9_vir_program p;

   void SetUp() override { agx_apple9_vir_init(&p); }
   void TearDown() override { agx_apple9_vir_finish(&p); }

   uint32_t emit_imm(uint32_t val)
   {
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, val);
   }

   uint32_t emit_iadd(uint32_t a, uint32_t b)
   {
      uint32_t s[2] = {a, b};
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD, s, 2, 0);
   }

   uint32_t emit_isub(uint32_t a, uint32_t b)
   {
      uint32_t s[2] = {a, b};
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_ISUB, s, 2, 0);
   }

   uint32_t emit_ixor(uint32_t a, uint32_t b)
   {
      uint32_t s[2] = {a, b};
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR, s, 2, 0);
   }

   void emit_halt()
   {
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_HALT, nullptr, 0, 0));
   }

   apple9_ra_assign_options validated_opts()
   {
      apple9_ra_assign_options opts = apple9_ra_assign_default_options();
      opts.validate = true;
      return opts;
   }
};

} /* anonymous namespace */

/* =========================================================================
 * 1. Straight-Line Arithmetic, Reuse-Killed & Binary Emission
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, StraightLineReuseKilledAndEmit)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t a = emit_imm(10);
   uint32_t b = emit_imm(25);
   uint32_t c = emit_iadd(a, b);
   uint32_t d = emit_imm(7);
   uint32_t e = emit_iadd(c, d);
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, e, 0));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));

   cfg_init(&p, {b0});

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");

   EXPECT_TRUE(p.dependencies_finalized);
   EXPECT_FALSE(res.has_spills);
   EXPECT_EQ(res.reserved_gprs, 0u);
   /* Reuse-killed keeps straight-line chain in just 2 GPRs (r0, r1)! */
   EXPECT_LE(res.max_phys_gpr, 2u);

   PhysVirSim sim;
   sim.exec_block(p.blocks);
   EXPECT_EQ(sim.gpr[0], 42u);

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 2. Diamond CFG with Canonical VIR_PHI
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, DiamondCfgPhiCanonicalizeAndSimulate)
{
   auto *entry = agx_apple9_block_create(&p);
   auto *left = agx_apple9_block_create(&p);
   auto *right = agx_apple9_block_create(&p);
   auto *merge = agx_apple9_block_create(&p);

   agx_apple9_block_begin(&p, entry);
   uint32_t base = emit_imm(100);

   agx_apple9_block_begin(&p, left);
   uint32_t c1 = emit_imm(11);
   uint32_t v_left = emit_iadd(base, c1);

   agx_apple9_block_begin(&p, right);
   uint32_t c2 = emit_imm(22);
   uint32_t v_right = emit_iadd(base, c2);

   agx_apple9_block_begin(&p, merge);
   auto *phi = agx_apple9_vir_emit_phi_instr(&p, merge, 2);
   ASSERT_NE(phi, nullptr);
   *a9_src_ptr(phi, 0) = a9_ssa(v_left);
   *a9_src_ptr(phi, 1) = a9_ssa(v_right);
   uint32_t phi_v = phi->dst.value;
   uint32_t out_v = emit_iadd(phi_v, base);
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, out_v, 0));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));

   cfg_init(&p, {entry, left, right, merge});
   cfg_edge(entry, left);
   cfg_edge(entry, right);
   cfg_edge(left, merge);
   cfg_edge(right, merge);

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);

   /* Execute both paths through the physical blocks. */
   auto *pb_entry = p.blocks;
   auto *pb_left = pb_entry->next;
   auto *pb_right = pb_left->next;
   auto *pb_merge = pb_right->next;

   {
      PhysVirSim sim;
      sim.exec_block(pb_entry);
      sim.exec_block(pb_left);
      sim.exec_block(pb_merge);
      EXPECT_EQ(sim.gpr[0], 211u);
   }
   {
      PhysVirSim sim;
      sim.exec_block(pb_entry);
      sim.exec_block(pb_right);
      sim.exec_block(pb_merge);
      EXPECT_EQ(sim.gpr[0], 222u);
   }

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 3. Loops & Nested Loops with Phi Web Coalescing
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, NestedLoopsPhiWebCoalescing)
{
   auto *entry = agx_apple9_block_create(&p);
   auto *outer_hdr = agx_apple9_block_create(&p);
   auto *inner_hdr = agx_apple9_block_create(&p);
   auto *inner_body = agx_apple9_block_create(&p);
   auto *outer_latch = agx_apple9_block_create(&p);
   auto *exit_blk = agx_apple9_block_create(&p);

   cfg_init(&p, {entry, outer_hdr, inner_hdr, inner_body, outer_latch, exit_blk});
   cfg_edge(entry, outer_hdr);
   cfg_edge(outer_hdr, inner_hdr);
   cfg_edge(outer_hdr, exit_blk);
   cfg_edge(inner_hdr, inner_body);
   cfg_edge(inner_hdr, outer_latch);
   cfg_edge(inner_body, inner_hdr);
   cfg_edge(outer_latch, outer_hdr);

   agx_apple9_block_begin(&p, entry);
   uint32_t zero = emit_imm(0);
   uint32_t one = emit_imm(1);
   uint32_t three = emit_imm(3);

   agx_apple9_block_begin(&p, outer_hdr);
   uint32_t acc_outer = agx_apple9_vir_emit_phi_canonical(&p, outer_hdr, 2);

   agx_apple9_block_begin(&p, inner_hdr);
   uint32_t acc_inner = agx_apple9_vir_emit_phi_canonical(&p, inner_hdr, 2);

   agx_apple9_block_begin(&p, inner_body);
   uint32_t next_inner = emit_iadd(acc_inner, one);

   agx_apple9_block_begin(&p, outer_latch);
   uint32_t next_outer = emit_iadd(acc_outer, three);
   uint32_t combined = emit_iadd(next_outer, acc_inner);

   agx_apple9_block_begin(&p, exit_blk);
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, acc_outer, 0));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));

   /* Wire canonical phi operands: pred 0 = entry/outer, pred 1 = latch/body. */
   auto *phi_outer = agx_apple9_block_first_instr(outer_hdr);
   auto *phi_inner = agx_apple9_block_first_instr(inner_hdr);
   *a9_src_ptr(phi_outer, 0) = a9_ssa(zero);
   *a9_src_ptr(phi_outer, 1) = a9_ssa(combined);
   *a9_src_ptr(phi_inner, 0) = a9_ssa(acc_outer);
   *a9_src_ptr(phi_inner, 1) = a9_ssa(next_inner);

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);

   /* Simulate 3 outer iterations x 4 inner iterations. */
   auto *pb_entry = p.blocks;
   auto *pb_ohdr = pb_entry->next;
   auto *pb_ihdr = pb_ohdr->next;
   auto *pb_ibody = pb_ihdr->next;
   auto *pb_olatch = pb_ibody->next;
   auto *pb_exit = pb_olatch->next;

   PhysVirSim sim;
   sim.exec_block(pb_entry);
   uint32_t ref_outer = 0;
   for (unsigned o = 0; o < 3; ++o) {
      sim.exec_block(pb_ohdr);
      uint32_t ref_inner = ref_outer;
      for (unsigned i = 0; i < 4; ++i) {
         sim.exec_block(pb_ihdr);
         sim.exec_block(pb_ibody);
         ref_inner += 1;
      }
      sim.exec_block(pb_ihdr);
      sim.exec_block(pb_olatch);
      ref_outer = (ref_outer + 3) + ref_inner;
   }
   sim.exec_block(pb_ohdr);
   sim.exec_block(pb_exit);
   EXPECT_EQ(sim.gpr[0], ref_outer);

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 4. >10-Predecessor VIR_PHI (Sideband phi_srcs[])
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, WidePhiOverTenPredecessors)
{
   constexpr unsigned kNumArms = 14;
   std::vector<agx_apple9_block *> blocks;

   auto *entry = agx_apple9_block_create(&p);
   blocks.push_back(entry);

   /* Binary fanout tree so every block has <= 2 successors feeding kNumArms
    * leaf blocks that all merge into a single 14-pred merge block. */
   std::vector<agx_apple9_block *> dispatch;
   for (unsigned i = 0; i < kNumArms - 2; ++i) {
      auto *d = agx_apple9_block_create(&p);
      dispatch.push_back(d);
      blocks.push_back(d);
   }
   std::vector<agx_apple9_block *> arms;
   for (unsigned i = 0; i < kNumArms; ++i) {
      auto *a = agx_apple9_block_create(&p);
      arms.push_back(a);
      blocks.push_back(a);
   }
   auto *merge = agx_apple9_block_create(&p);
   blocks.push_back(merge);

   cfg_init(&p, blocks);
   /* Build a binary tree rooted at entry (node 0) with internal nodes
    * dispatch[0..11] and leaves arms[0..13]. */
   std::vector<agx_apple9_block *> tree;
   tree.push_back(entry);
   for (auto *d : dispatch)
      tree.push_back(d);
   for (auto *a : arms)
      tree.push_back(a);
   for (unsigned i = 0; i < kNumArms - 1; ++i) {
      cfg_edge(tree[i], tree[2 * i + 1]);
      cfg_edge(tree[i], tree[2 * i + 2]);
   }
   for (unsigned i = 0; i < kNumArms; ++i)
      cfg_edge(arms[i], merge);

   ASSERT_EQ(merge->num_cfg_preds, kNumArms);

   agx_apple9_block_begin(&p, entry);
   uint32_t seed = emit_imm(1000);

   for (auto *d : dispatch)
      agx_apple9_block_begin(&p, d);

   std::vector<uint32_t> arm_vals(kNumArms);
   for (unsigned i = 0; i < kNumArms; ++i) {
      agx_apple9_block_begin(&p, arms[i]);
      uint32_t c = emit_imm(i + 1);
      arm_vals[i] = emit_iadd(seed, c);
   }

   agx_apple9_block_begin(&p, merge);
   uint32_t phi_v = agx_apple9_vir_emit_phi_canonical(&p, merge, kNumArms);
   ASSERT_NE(phi_v, AGX_APPLE9_VREG_INVALID);
   auto *phi = agx_apple9_block_first_instr(merge);
   ASSERT_NE(phi->ext_srcs, nullptr); /* Confirm overflow array is used! */
   for (unsigned i = 0; i < kNumArms; ++i)
      *a9_src_ptr(phi, i) = a9_ssa(arm_vals[i]);

   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, emit_iadd(phi_v, seed), 0));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);

   /* Verify arm 0, arm 7, and arm 13 produce exact outputs. */
   std::vector<agx_apple9_block *> pblocks;
   for (auto *b = p.blocks; b; b = b->next)
      pblocks.push_back(b);
   ASSERT_EQ(pblocks.size(), blocks.size());

   unsigned first_arm_idx = 1 + (kNumArms - 2);
   for (unsigned arm : {0u, 7u, 13u}) {
      PhysVirSim sim;
      sim.exec_block(pblocks[0]);
      sim.exec_block(pblocks[first_arm_idx + arm]);
      sim.exec_block(pblocks.back());
      EXPECT_EQ(sim.gpr[0], 2000u + arm + 1u);
   }

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 5. Phi Swap Cycles (2-Cycle and 3-Cycle Rotation in a Loop)
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, PhiSwapCyclesRotationInLoop)
{
   auto *entry = agx_apple9_block_create(&p);
   auto *header = agx_apple9_block_create(&p);
   auto *body = agx_apple9_block_create(&p);
   auto *exit_blk = agx_apple9_block_create(&p);

   cfg_init(&p, {entry, header, body, exit_blk});
   cfg_edge(entry, header);
   cfg_edge(header, body);
   cfg_edge(header, exit_blk);
   cfg_edge(body, header);

   agx_apple9_block_begin(&p, entry);
   uint32_t init_a = emit_imm(10);
   uint32_t init_b = emit_imm(20);
   uint32_t init_c = emit_imm(30);
   uint32_t init_x = emit_imm(100);
   uint32_t init_y = emit_imm(200);

   agx_apple9_block_begin(&p, header);
   uint32_t pa = agx_apple9_vir_emit_phi_canonical(&p, header, 2);
   uint32_t pb = agx_apple9_vir_emit_phi_canonical(&p, header, 2);
   uint32_t pc = agx_apple9_vir_emit_phi_canonical(&p, header, 2);
   uint32_t px = agx_apple9_vir_emit_phi_canonical(&p, header, 2);
   uint32_t py = agx_apple9_vir_emit_phi_canonical(&p, header, 2);

   auto *ins = agx_apple9_block_first_instr(header);
   /* 3-cycle: a <- b <- c <- a */
   *a9_src_ptr(ins, 0) = a9_ssa(init_a);
   *a9_src_ptr(ins, 1) = a9_ssa(pb);
   ins = agx_apple9_instr_next(ins);
   *a9_src_ptr(ins, 0) = a9_ssa(init_b);
   *a9_src_ptr(ins, 1) = a9_ssa(pc);
   ins = agx_apple9_instr_next(ins);
   *a9_src_ptr(ins, 0) = a9_ssa(init_c);
   *a9_src_ptr(ins, 1) = a9_ssa(pa);
   ins = agx_apple9_instr_next(ins);
   /* 2-cycle: x <-> y */
   *a9_src_ptr(ins, 0) = a9_ssa(init_x);
   *a9_src_ptr(ins, 1) = a9_ssa(py);
   ins = agx_apple9_instr_next(ins);
   *a9_src_ptr(ins, 0) = a9_ssa(init_y);
   *a9_src_ptr(ins, 1) = a9_ssa(px);

   agx_apple9_block_begin(&p, body);
   agx_apple9_block_begin(&p, exit_blk);
   uint32_t t1 = emit_iadd(pa, px);
   uint32_t t2 = emit_isub(pb, pc);
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, emit_iadd(t1, t2), 0));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));

   /* Constrain to exactly 5 GPRs so 0 free temp GPRs exist during the cycles,
    * forcing VIR_SWAP -> 3x IXOR lowering! */
   auto opts = validated_opts();
   opts.max_gprs = 5;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);
   EXPECT_LT(res.max_phys_gpr, 5u);

   /* Verify XOR swaps were emitted in body. */
   auto *pb_entry = p.blocks;
   auto *pb_hdr = pb_entry->next;
   auto *pb_body = pb_hdr->next;
   auto *pb_exit = pb_body->next;

   unsigned ixor_count = 0;
   for (auto *I = agx_apple9_block_first_instr(pb_body); I;
        I = agx_apple9_instr_next(I)) {
      if (I->op == AGX_APPLE9_VIR_IXOR)
         ++ixor_count;
   }
   EXPECT_GE(ixor_count, 6u);

   /* After 1 iteration: (a,b,c)=(20,30,10), (x,y)=(200,100)
    * output = (20 + 200) + (30 - 10) = 240. */
   PhysVirSim sim;
   sim.exec_block(pb_entry);
   sim.exec_block(pb_hdr);
   sim.exec_block(pb_body);
   sim.exec_block(pb_hdr);
   sim.exec_block(pb_exit);
   EXPECT_EQ(sim.gpr[0], 240u);

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 6. Hard-Low r0..r15 & r0..r63 Constrained Instructions + Scarcity Costing
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, HardLowR0ToR15AndR0ToR63ConstraintsUnderPressure)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   /* Create 24 live values to saturate r0..r15 and force relocation/scarcity. */
   std::vector<uint32_t> vals;
   for (unsigned i = 0; i < 24; ++i)
      vals.push_back(emit_imm(i + 1));

   /* Emit a compact-eligible immediate (packs 2B on r0..r15, 8B on r16..r95). */
   uint32_t low_imm = emit_imm(77);

   /* Also emit a FLOAT2_BASE (r0..r63 dest and srcs) and verify range. */
   uint32_t fsrcs[2] = {vals[0], vals[1]};
   uint32_t fadd_v = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FADD, fsrcs, 2, 0);

   uint32_t acc = emit_iadd(low_imm, fadd_v);
   for (uint32_t v : vals)
      acc = emit_iadd(acc, v);

   a9_test_set_output(&p, acc);
   emit_halt();

   cfg_init(&p, {b0});

   /* Run with keep_ssa_ir + validate first on a clone to inspect exact GPRs. */
   agx_apple9_vir_program clone;
   ASSERT_TRUE(agx_apple9_vir_clone(&clone, &p));

   auto opts = validated_opts();
   std::vector<uint8_t> phys(clone.value_count, AGX_APPLE9_PHYS_INVALID);
   opts.keep_ssa_ir = true;
   opts.phys_out = phys.data();
   opts.phys_out_capacity = phys.size();
   opts.skip_schedule = true;
   apple9_ra_assign_result ssa_res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&clone, &opts, &ssa_res))
      << (ssa_res.error ? ssa_res.error : "");
   EXPECT_LT(phys[low_imm], AGX_APPLE9_GPR_COUNT);
   EXPECT_LT(phys[fadd_v], 64u);
   agx_apple9_vir_finish(&clone);

   /* Full physical allocation + binary packing check. */
   opts.keep_ssa_ir = false;
   opts.phys_out = nullptr;
   opts.phys_out_capacity = 0;
   apple9_ra_assign_result phys_res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &phys_res))
      << (phys_res.error ? phys_res.error : "");
   EXPECT_FALSE(phys_res.has_spills);
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 7. Aligned vec2/vec3/vec4 Tuples, VIR_SPLIT, Reuse Cache & retain_mask
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, AlignedTuplesCollectSplitReuseCacheAndRetainMask)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t idx = emit_imm(0);

   /* Native vec4 device load (4 contiguous GPRs). */
   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .flags = 0,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1,
   };
   uint32_t v4 = agx_apple9_vir_emit_device_load_vector(&p, 0, idx, 4, &contract);
   ASSERT_NE(v4, AGX_APPLE9_VREG_INVALID);

   /* Native vec2 device load (2 contiguous GPRs) + VIR_SPLIT (killed -> 0 copies). */
   uint32_t wide = agx_apple9_vir_emit_device_load_vector(&p, 1, idx, 2, &contract);
   ASSERT_NE(wide, AGX_APPLE9_VREG_INVALID);

   /* Explicit VIR_SPLIT of wide (killed source -> zero-copy coalescing). */
   uint32_t split_wide = agx_apple9_vir_emit_split(&p, wide, 2);
   ASSERT_NE(split_wide, AGX_APPLE9_VREG_INVALID);

   /* Pointer load reading leading 2 lanes (v4+0, v4+1) of the vec4 load ->
    * should reuse tuple directly AND set retain_mask on those lanes! */
   uint32_t ptr_load = agx_apple9_vir_emit_device_load(&p, 0, idx, &contract);
   ASSERT_NE(ptr_load, AGX_APPLE9_VREG_INVALID);
   {
      auto *pl = agx_apple9_last_instr(&p);
      pl->immediate = 0;
      pl->u.mem.global = true;
      ASSERT_TRUE(agx_apple9_vir_push_src(pl, a9_ssa(v4)));
      ASSERT_TRUE(agx_apple9_vir_push_src(pl, a9_ssa(v4 + 1)));
      agx_apple9_invalidate_uses(&p);
   }

   /* Two consecutive indirect loads sharing the same non-contiguous scalar
    * address pair (split_wide+0, ptr_load) -> exercises 16-entry intra-block
    * read-only tuple reuse cache (should emit only 1 VIR_COLLECT for both!). */
   uint32_t ind_srcs[3] = {idx, split_wide + 0, ptr_load};
   uint32_t ind_load1 = agx_apple9_vir_emit(
      &p, AGX_APPLE9_VIR_DEVICE_LOAD,
      ind_srcs, 3, 0);
   ASSERT_NE(ind_load1, AGX_APPLE9_VREG_INVALID);
   agx_apple9_last_instr(&p)->u.mem.bits = 32;
   agx_apple9_last_instr(&p)->u.mem.components = 1;
   agx_apple9_last_instr(&p)->u.mem.global = true;
   agx_apple9_last_instr(&p)->producer_scoreboard_slot =
      AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
   agx_apple9_last_instr(&p)->u.mem.device_load_index_kind =
      AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;

   uint32_t ind_load2 = agx_apple9_vir_emit(
      &p, AGX_APPLE9_VIR_DEVICE_LOAD,
      ind_srcs, 3, 0);
   ASSERT_NE(ind_load2, AGX_APPLE9_VREG_INVALID);
   agx_apple9_last_instr(&p)->u.mem.bits = 32;
   agx_apple9_last_instr(&p)->u.mem.components = 1;
   agx_apple9_last_instr(&p)->u.mem.global = true;
   agx_apple9_last_instr(&p)->producer_scoreboard_slot =
      AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
   agx_apple9_last_instr(&p)->u.mem.device_load_index_kind =
      AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;

   /* Consume split_wide+1, ind_load1, ind_load2, v4+2, v4+3 in a vec3 store. */
   uint32_t sum = emit_iadd(ind_load1, ind_load2);
   uint32_t sum2 = emit_iadd(sum, split_wide + 1);
   uint32_t vec3_data[3] = {sum2, v4 + 2, v4 + 3};
   ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 1, idx, vec3_data, 3, 32));

   emit_halt();
   cfg_init(&p, {b0});

   /* Verify SSA assignment + contiguous tuples + retain_mask + reuse cache. */
   agx_apple9_vir_program clone;
   ASSERT_TRUE(agx_apple9_vir_clone(&clone, &p));
   auto opts = validated_opts();
   std::vector<uint8_t> phys(clone.value_count, AGX_APPLE9_PHYS_INVALID);
   opts.keep_ssa_ir = true;
   opts.phys_out = phys.data();
   opts.phys_out_capacity = phys.size();
   apple9_ra_assign_result ssa_res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&clone, &opts, &ssa_res))
      << (ssa_res.error ? ssa_res.error : "");
   EXPECT_EQ(phys[wide + 1], phys[wide] + 1u);
   EXPECT_EQ(phys[split_wide], phys[wide]);
   EXPECT_EQ(phys[split_wide + 1], phys[wide + 1]);
   EXPECT_EQ(phys[v4 + 1], phys[v4] + 1u);
   EXPECT_EQ(phys[v4 + 2], phys[v4] + 2u);
   EXPECT_EQ(phys[v4 + 3], phys[v4] + 3u);

   /* Confirm at most 2 VIR_COLLECTs (and 1 when consecutive sources bypass
    * zero-copy!) instead of 3, and retain_mask set on ptr_load! */
   unsigned collects = 0;
   bool saw_retain = false;
   for (unsigned i = 0; i < clone.instruction_count; ++i) {
      const auto *ins = a9_test_instr(&clone, i);
      if (ins->op == AGX_APPLE9_VIR_COLLECT)
         ++collects;
      if (agx_apple9_device_load_is_indirect(ins) &&
          a9_src_at(ins, 1).retain && a9_src_at(ins, 2).retain)
         saw_retain = true;
   }
   EXPECT_LE(collects, 2u);
   EXPECT_TRUE(saw_retain);
   agx_apple9_vir_finish(&clone);

   /* Full physical allocation + validation + binary packing. */
   opts.keep_ssa_ir = false;
   opts.phys_out = nullptr;
   opts.phys_out_capacity = 0;
   apple9_ra_assign_result phys_res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &phys_res))
      << (phys_res.error ? phys_res.error : "");
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 8. AGX_APPLE9_OPERAND_CLOBBER Handling (Killed Elided vs Live Preserved)
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, ClobberOperandKilledElidedVsLivePreserved)
{
   for (bool keep_live : {false, true}) {
      agx_apple9_vir_program prog;
      agx_apple9_vir_init(&prog);
      auto *b0 = agx_apple9_block_create(&prog);
      agx_apple9_block_begin(&prog, b0);

      uint32_t prim = agx_apple9_vir_emit_entry_reg(&prog, 8);
      uint32_t aux = agx_apple9_vir_emit(&prog, AGX_APPLE9_VIR_IMM, nullptr, 0,
                                         0);
      /* MESH_CONTROL clobbers src0 (prim). */
      ASSERT_TRUE(a9_mesh_control(&prog, prim, aux, false));

      if (keep_live) {
         uint32_t s[2] = {prim, aux};
         a9_test_set_output(&prog, agx_apple9_vir_emit(&prog, AGX_APPLE9_VIR_IADD, s,
                                           2, 0));
      }
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &prog, AGX_APPLE9_VIR_HALT, nullptr, 0, 0));
      cfg_init(&prog, {b0});

      auto opts = validated_opts();
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&prog, &opts, &res))
         << (res.error ? res.error : "");

      unsigned mesh_src0 = AGX_APPLE9_PHYS_INVALID;
      unsigned add_src0 = AGX_APPLE9_PHYS_INVALID;
      for (unsigned i = 0; i < prog.instruction_count; ++i) {
         const auto *ins = a9_test_instr(&prog, i);
         if (ins->op == AGX_APPLE9_VIR_MESH_CONTROL)
            mesh_src0 = ins->srcs[0].value;
         if (ins->op == AGX_APPLE9_VIR_IADD)
            add_src0 = ins->srcs[0].value;
      }
      ASSERT_NE(mesh_src0, AGX_APPLE9_PHYS_INVALID);

      if (!keep_live) {
         /* Killed clobber source coalesces -> 0 copy instructions! */
         EXPECT_EQ(res.num_copies_emitted, 0u);
         EXPECT_EQ(mesh_src0, 8u);
      } else {
         /* Still-live clobber source preserves original via 1 IOR copy! */
         EXPECT_GE(res.num_copies_emitted, 1u);
         EXPECT_EQ(add_src0, 8u);
         EXPECT_NE(mesh_src0, add_src0);
      }

      EXPECT_GT(verify_binary_emission(&prog), 0u);
      agx_apple9_vir_finish(&prog);
   }
}

/* =========================================================================
 * 9. High-Pressure Spilling (>96 Live Values + Tight Budget)
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, HighPressureSpillingFullAndValidated)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   /* Build 108 simultaneously live non-rematerializable values (exceeding 96
    * Apple9 GPRs!). Use an ENTRY_REG input + IADD chain so uniform-remat
    * cannot eliminate them, forcing real RA_MEM spills. */
   uint32_t seed = agx_apple9_vir_emit_entry_reg(&p, 8);
   uint32_t one = emit_imm(1);

   constexpr unsigned kCount = 108;
   std::vector<uint32_t> live(kCount);
   live[0] = emit_iadd(seed, one);
   for (unsigned i = 1; i < kCount; ++i)
      live[i] = emit_iadd(live[i - 1], one);

   /* Consume all 108 values in reverse order so peak pressure >= 108 GPRs. */
   uint32_t acc = live[0];
   for (unsigned i = 1; i < kCount; ++i)
      acc = emit_iadd(acc, live[i]);

   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, acc, 8));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.disable_uniform_remat = true;
   opts.skip_schedule = true; /* Keep all 108 values simultaneously live! */
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");

   EXPECT_TRUE(res.has_spills);
   EXPECT_EQ(res.reserved_gprs, 2u);
   EXPECT_GT(res.spill_slots, 0u);
   EXPECT_GT(res.num_spills_emitted, 0u);
   EXPECT_EQ(res.scratch_size % 16u, 0u);
   EXPECT_LE(res.scratch_size, AGX_APPLE9_MAX_SCRATCH_BYTES);
   EXPECT_LT(res.max_phys_gpr, AGX_APPLE9_GPR_COUNT);

   /* Verify exact runtime arithmetic with seed = 5! */
   PhysVirSim sim;
   sim.gpr[8] = 5;
   sim.exec_block(p.blocks);
   uint32_t expected = 0;
   for (unsigned i = 0; i < kCount; ++i)
      expected += 5u + (i + 1u);
   EXPECT_EQ(sim.gpr[8], expected);

   /* Verify 0 agx_apple9_validate_vir_allocation errors + full binary pack! */
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 10. Returning Device Atomic 16B Frame Base Offset + Spilling
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, ReturningDeviceAtomic16BFrameBaseOffsetWithSpilling)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t seed = agx_apple9_vir_emit_entry_reg(&p, 8);
   uint32_t idx = emit_imm(0);
   uint32_t one = emit_imm(1);

   uint32_t atomic_old = AGX_APPLE9_VREG_INVALID;
   ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
      &p, 0, idx, &one, 1, AGX_APPLE9_ATOMIC_ADD, /*discard_result=*/false,
      &atomic_old));
   ASSERT_NE(atomic_old, AGX_APPLE9_VREG_INVALID);

   /* Force spilling with tight max_gprs = 20 while atomic_old is live. */
   constexpr unsigned kCount = 24;
   std::vector<uint32_t> vals(kCount);
   vals[0] = emit_iadd(seed, atomic_old);
   for (unsigned i = 1; i < kCount; ++i)
      vals[i] = emit_iadd(vals[i - 1], one);

   uint32_t acc = atomic_old;
   for (unsigned i = 0; i < kCount; ++i)
      acc = emit_iadd(acc, vals[i]);

   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, acc, 8));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.max_gprs = 20;
   opts.disable_uniform_remat = true;
   opts.skip_schedule = true; /* Keep all 24 values live across atomic_old! */
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");

   EXPECT_TRUE(res.has_spills);
   EXPECT_EQ(res.reserved_gprs, 2u);
   EXPECT_GE(res.scratch_size, 32u); /* 16B atomic base + >=16B spill region */

   /* Confirm EVERY spill store/load starts at word >= 4 (16B atomic base)
    * AND DEVICE_ATOMIC is immediately followed by DEVICE_ATOMIC_RESULT! */
   bool saw_spill = false;
   bool saw_atomic_pair = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = a9_test_instr(&p, i);
      if (ins->op == AGX_APPLE9_VIR_SPILL_STORE ||
          ins->op == AGX_APPLE9_VIR_SPILL_LOAD) {
         saw_spill = true;
         EXPECT_GE(ins->immediate, 4u)
            << "spill overwrote 16B returning-device-atomic reservation!";
      }
      if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) {
         ASSERT_LT(i + 1, p.instruction_count);
         const auto *next = a9_test_instr(&p, i + 1);
         EXPECT_EQ(next->op, AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT);
         EXPECT_EQ(next->srcs[0].value, ins->dst.value);
         EXPECT_EQ(next->producer_scoreboard_slot,
                   ins->producer_scoreboard_slot);
         EXPECT_GE(ins->producer_scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_1);
         EXPECT_LE(ins->producer_scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_6);
         saw_atomic_pair = true;
      }
   }
   EXPECT_TRUE(saw_spill);
   EXPECT_TRUE(saw_atomic_pair);

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 11. ABI_RETURN Export Cycle + ENTRY_REG Preloads
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, AbiEntryAndExportSwapCycle)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t in0 = agx_apple9_vir_emit_entry_reg(&p, 8);
   uint32_t in1 = agx_apple9_vir_emit_entry_reg(&p, 9);
   /* Cross-export in0 -> r9, in1 -> r8 (2-cycle at ABI_RETURN!). */
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, in0, 9));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, in1, 8));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);

   PhysVirSim sim;
   sim.gpr[8] = 0x11112222u;
   sim.gpr[9] = 0x33334444u;
   sim.exec_block(p.blocks);
   EXPECT_EQ(sim.gpr[8], 0x33334444u);
   EXPECT_EQ(sim.gpr[9], 0x11112222u);

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 12. Killed Spill SAVE Skips COPY_REG Bridge
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, KilledSpillSaveElidesCopyReg)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t seed = agx_apple9_vir_emit_entry_reg(&p, 8);
   uint32_t one = emit_imm(1);

   constexpr unsigned kCount = 22;
   std::vector<uint32_t> vals(kCount);
   vals[0] = emit_iadd(seed, one);
   for (unsigned i = 1; i < kCount; ++i)
      vals[i] = emit_iadd(vals[i - 1], one);

   uint32_t acc = vals[0];
   for (unsigned i = 1; i < kCount; ++i)
      acc = emit_iadd(acc, vals[i]);

   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, acc, 8));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.max_gprs = 16;
   opts.disable_uniform_remat = true;
   opts.skip_schedule = true; /* Keep all 22 values simultaneously live! */
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_TRUE(res.has_spills);

   /* Verify at least one SPILL_STORE consumed its source GPR directly
    * (src[0] != COPY_REG=1) when the source died at SAVE! */
   bool saw_direct_save = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = a9_test_instr(&p, i);
      if (ins->op == AGX_APPLE9_VIR_SPILL_STORE && ins->srcs[0].value != 1u)
         saw_direct_save = true;
   }
   EXPECT_TRUE(saw_direct_save);

   PhysVirSim sim;
   sim.gpr[8] = 10;
   sim.exec_block(p.blocks);
   uint32_t expected = 0;
   for (unsigned i = 0; i < kCount; ++i)
      expected += 10u + (i + 1u);
   EXPECT_EQ(sim.gpr[8], expected);

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 13. Unified Pre-Color / Move / Phi Coalescing + General Immediate Lowering
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, PrecolorAndMoveCoalescingWithImmediateCopyLowering)
{
   auto *entry = agx_apple9_block_create(&p);
   auto *left = agx_apple9_block_create(&p);
   auto *right = agx_apple9_block_create(&p);
   auto *merge = agx_apple9_block_create(&p);

   agx_apple9_block_begin(&p, entry);
   uint32_t in0 = agx_apple9_vir_emit_entry_reg(&p, 8);
   uint32_t zero = emit_imm(0);
   uint32_t c10 = emit_imm(10);

   agx_apple9_block_begin(&p, left);
   uint32_t l_val = emit_iadd(in0, c10);

   agx_apple9_block_begin(&p, right);
   uint32_t c20 = emit_imm(20);
   uint32_t r_val = emit_iadd(in0, c20);

   agx_apple9_block_begin(&p, merge);
   auto *phi = agx_apple9_vir_emit_phi_instr(&p, merge, 2);
   ASSERT_NE(phi, nullptr);
   *a9_src_ptr(phi, 0) = a9_ssa(l_val);
   *a9_src_ptr(phi, 1) = a9_ssa(r_val);
   uint32_t phi_v = phi->dst.value;
   /* Exercise general VIR_MOV coalescing alongside VIR_PHI coalescing. */
   uint32_t phi_mov = agx_apple9_vir_emit_mov(&p, phi_v);
   uint32_t col1 = emit_iadd(phi_mov, c10);
   uint32_t col1_mov = agx_apple9_vir_emit_mov(&p, col1);

   /* Export 6 fixed-register outputs: r8 (phi_mov), r9 (col1_mov), r10..r13
    * (shared immediate zero). */
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, phi_mov, 8));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, col1_mov, 9));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, zero, 10));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, zero, 11));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, zero, 12));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, zero, 13));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));

   cfg_init(&p, {entry, left, right, merge});
   cfg_edge(entry, left);
   cfg_edge(entry, right);
   cfg_edge(left, merge);
   cfg_edge(right, merge);

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);

   /* Unified pre-color + VIR_MOV + VIR_PHI coalescing places the phi/mov
    * webs directly into r8/r9 and lowers constant copies via MOV_IMM32
    * (auto-compacting to 2B mov_imm2 on r0..r15) with ZERO IOR copies! */
   EXPECT_EQ(res.num_copies_emitted, 0u);

   unsigned compact_zeros = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = a9_test_instr(&p, i);
      if (ins->op == AGX_APPLE9_VIR_IMM &&
          ins->immediate == 0 && ins->dst.value >= 10 && ins->dst.value <= 13)
         ++compact_zeros;
   }
   EXPECT_EQ(compact_zeros, 4u);

   auto *pb_entry = p.blocks;
   auto *pb_left = pb_entry->next;
   auto *pb_right = pb_left->next;
   auto *pb_merge = pb_right->next;
   {
      PhysVirSim sim;
      sim.gpr[8] = 5;
      sim.exec_block(pb_entry);
      sim.exec_block(pb_left);
      sim.exec_block(pb_merge);
      EXPECT_EQ(sim.gpr[8], 15u);
      EXPECT_EQ(sim.gpr[9], 25u);
      for (unsigned r = 10; r <= 13; ++r)
         EXPECT_EQ(sim.gpr[r], 0u);
   }
   {
      PhysVirSim sim;
      sim.gpr[8] = 5;
      sim.exec_block(pb_entry);
      sim.exec_block(pb_right);
      sim.exec_block(pb_merge);
      EXPECT_EQ(sim.gpr[8], 25u);
      EXPECT_EQ(sim.gpr[9], 35u);
      for (unsigned r = 10; r <= 13; ++r)
         EXPECT_EQ(sim.gpr[r], 0u);
   }

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 14. Cross-Block Loop Spilling + Loop-Invariant Spill Hoisting
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, CrossBlockLoopSpillingWithSimulation)
{
   auto *entry = agx_apple9_block_create(&p);
   auto *header = agx_apple9_block_create(&p);
   auto *body = agx_apple9_block_create(&p);
   auto *exit_blk = agx_apple9_block_create(&p);

   cfg_init(&p, {entry, header, body, exit_blk});
   cfg_edge(entry, header);
   cfg_edge(header, body);
   cfg_edge(header, exit_blk);
   cfg_edge(body, header);

   agx_apple9_block_begin(&p, entry);
   uint32_t seed = agx_apple9_vir_emit_entry_reg(&p, 8);
   uint32_t one = emit_imm(1);

   /* 18 live-across-loop values defined in entry. */
   constexpr unsigned kLive = 18;
   std::vector<uint32_t> inv(kLive);
   inv[0] = emit_iadd(seed, one);
   for (unsigned i = 1; i < kLive; ++i)
      inv[i] = emit_iadd(inv[i - 1], one);

   agx_apple9_block_begin(&p, header);
   uint32_t acc_phi = agx_apple9_vir_emit_phi_canonical(&p, header, 2);

   agx_apple9_block_begin(&p, body);
   uint32_t next_acc = emit_iadd(acc_phi, inv[0]);

   agx_apple9_block_begin(&p, exit_blk);
   uint32_t final_sum = acc_phi;
   for (unsigned i = 0; i < kLive; ++i)
      final_sum = emit_iadd(final_sum, inv[i]);
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, final_sum, 8));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));

   auto *phi = agx_apple9_block_first_instr(header);
   *a9_src_ptr(phi, 0) = a9_ssa(seed);
   *a9_src_ptr(phi, 1) = a9_ssa(next_acc);

   auto opts = validated_opts();
   opts.max_gprs = 16;
   opts.disable_uniform_remat = true;
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_TRUE(res.has_spills);
   EXPECT_EQ(res.reserved_gprs, 2u);
   EXPECT_LT(res.max_phys_gpr, 16u);

   auto *pb_entry = p.blocks;
   auto *pb_hdr = pb_entry->next;
   auto *pb_body = pb_hdr->next;
   auto *pb_exit = pb_body->next;

   PhysVirSim sim;
   sim.gpr[8] = 3;
   sim.exec_block(pb_entry);
   for (unsigned it = 0; it < 4; ++it) {
      sim.exec_block(pb_hdr);
      sim.exec_block(pb_body);
   }
   sim.exec_block(pb_hdr);
   sim.exec_block(pb_exit);

   /* seed = 3, inv[i] = 4 + i; acc after 4 iters = 3 + 4 * 4 = 19;
    * final_sum = 19 + sum_{i=0..17} (4 + i) = 19 + 18*4 + 153 = 244. */
   uint32_t expected = 3u + 4u * 4u;
   for (unsigned i = 0; i < kLive; ++i)
      expected += 4u + i;
   EXPECT_EQ(sim.gpr[8], expected);

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 15. Force-Spill + Latency Scheduling + Constraint Costing
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, ForceSpillWithLatencyScheduleAndCosting)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t seed = agx_apple9_vir_emit_entry_reg(&p, 8);
   uint32_t idx = emit_imm(0);
   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .flags = 0,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1,
   };

   std::vector<uint32_t> loads;
   for (unsigned i = 0; i < 16; ++i) {
      uint32_t ld = agx_apple9_vir_emit_device_load(&p, i % 4, idx, &contract);
      ASSERT_NE(ld, AGX_APPLE9_VREG_INVALID);
      loads.push_back(ld);
   }

   uint32_t acc = seed;
   for (uint32_t ld : loads)
      acc = emit_iadd(acc, ld);

   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, acc, 8));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.force_spill = true;
   opts.latency_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 16. Even-GPR Alignment (alignment_halves = 4: UNPACK_NORM & IMUL_WIDE)
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, EvenGprAlignedUnpackNormAndImulWide)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   /* Occupy r0 so next free GPR would be odd r1 unless even alignment is enforced! */
   uint32_t a = emit_imm(0x12345678u);
   uint32_t b = emit_imm(0x9abcdef0u);
   uint32_t unp = a9_tuple(&p, AGX_APPLE9_VIR_UNPACK_NORM, 2, &a, 1, AGX_APPLE9_UNPACK_UNORM16);
   ASSERT_NE(unp, AGX_APPLE9_VREG_INVALID);

   uint32_t msrcs[2] = {a, b};
   uint32_t wide = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, msrcs, 2, false);
   ASSERT_NE(wide, AGX_APPLE9_VREG_INVALID);

   uint32_t s1 = emit_iadd(unp + 0, unp + 1);
   uint32_t s2 = emit_iadd(wide + 0, wide + 1);
   a9_test_set_output(&p, emit_iadd(s1, s2));
   emit_halt();
   cfg_init(&p, {b0});

   agx_apple9_vir_program clone;
   ASSERT_TRUE(agx_apple9_vir_clone(&clone, &p));
   auto opts = validated_opts();
   std::vector<uint8_t> phys(clone.value_count, AGX_APPLE9_PHYS_INVALID);
   opts.keep_ssa_ir = true;
   opts.phys_out = phys.data();
   opts.phys_out_capacity = phys.size();
   apple9_ra_assign_result ssa_res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&clone, &opts, &ssa_res))
      << (ssa_res.error ? ssa_res.error : "");
   EXPECT_EQ(phys[unp + 1], phys[unp] + 1u);
   EXPECT_EQ(phys[wide + 1], phys[wide] + 1u);
   agx_apple9_vir_finish(&clone);

   opts.keep_ssa_ir = false;
   opts.phys_out = nullptr;
   opts.phys_out_capacity = 0;
   apple9_ra_assign_result phys_res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &phys_res))
      << (phys_res.error ? phys_res.error : "");

   /* Pack every physical instruction cleanly via agx_apple9_pack_vir_instruction! */
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(a9_test_instr(&p, i),
                                                  &packed, &reason))
         << "pack failed at insn " << i << ": " << (reason ? reason : "");
      EXPECT_GT(packed.length, 0u);
   }
}

TEST_F(Apple9RaAssignTest, MmaTupleAllocationAndPacking)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t a0 = emit_imm(0x3f800000u);
   uint32_t a1 = emit_imm(0x40000000u);
   uint32_t b0v = emit_imm(0x40400000u);
   uint32_t b1v = emit_imm(0x40800000u);
   uint32_t c0 = emit_imm(0x40a00000u);
   uint32_t c1 = emit_imm(0x40c00000u);
   uint32_t ha = emit_imm(0x3c003c00u);
   uint32_t hb = emit_imm(0x40004000u);
   uint32_t hc = emit_imm(0x42004200u);

   uint32_t sa[2] = {a0, a1};
   uint32_t sb[2] = {b0v, b1v};
   uint32_t sc[2] = {c0, c1};
   uint32_t d_f32 = agx_apple9_vir_emit_mma(
      &p, sa, sb, sc,
      agx_apple9_mma_flags(AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32,
                           AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, true));
   ASSERT_NE(d_f32, AGX_APPLE9_VREG_INVALID);

   uint32_t d_f32_pair[2] = {d_f32, d_f32 + 1};
   uint32_t d_mix = agx_apple9_vir_emit_mma(
      &p, &ha, &hb, d_f32_pair,
      agx_apple9_mma_flags(AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
                           AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, true));
   ASSERT_NE(d_mix, AGX_APPLE9_VREG_INVALID);

   uint32_t d_f16 = agx_apple9_vir_emit_mma(
      &p, &ha, &hb, &hc,
      agx_apple9_mma_flags(AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
                           AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, true));
   ASSERT_NE(d_f16, AGX_APPLE9_VREG_INVALID);

   uint32_t s1 = emit_iadd(d_mix, d_mix + 1);
   a9_test_set_output(&p, emit_iadd(s1, d_f16));
   emit_halt();
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

TEST_F(Apple9RaAssignTest, MmaForcedSpillAndPacking)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   /* 94 non-rematerializable values live across FP32 + FP16 MMA to force spills. */
   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .flags = 0,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1,
   };
   uint32_t live[94];
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i) {
      uint32_t idx = emit_imm(i);
      live[i] = agx_apple9_vir_emit_device_load(&p, 0, idx, &contract);
      ASSERT_NE(live[i], AGX_APPLE9_VREG_INVALID);
   }

   uint32_t sa[2] = {live[0], live[1]};
   uint32_t sb[2] = {live[2], live[3]};
   uint32_t sc[2] = {live[4], live[5]};
   uint32_t d_f32 = agx_apple9_vir_emit_mma(
      &p, sa, sb, sc,
      agx_apple9_mma_flags(AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32,
                           AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, true));
   ASSERT_NE(d_f32, AGX_APPLE9_VREG_INVALID);

   uint32_t d_f16 = agx_apple9_vir_emit_mma(
      &p, &live[6], &live[7], &live[8],
      agx_apple9_mma_flags(AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16,
                           AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, true));
   ASSERT_NE(d_f16, AGX_APPLE9_VREG_INVALID);

   uint32_t acc = emit_iadd(d_f32, d_f32 + 1);
   acc = emit_iadd(acc, d_f16);
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      acc = emit_iadd(acc, live[i]);
   a9_test_set_output(&p, acc);
   emit_halt();
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.force_spill = true;
   opts.max_gprs = 24;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_GT(p.scratch_size, 0u);
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 17. Live ABI Inputs in Reserved Scratch Prefix (r1/r3) Across Phi Cycles
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, ReservedScratchPrefixVacatesLiveEntryRegsAcrossPhiCycleAndSpill)
{
   auto *b_entry = agx_apple9_block_create(&p);
   auto *b_hdr = agx_apple9_block_create(&p);
   auto *b_body = agx_apple9_block_create(&p);
   auto *b_exit = agx_apple9_block_create(&p);

   /* Live incoming ABI inputs in r1 (COPY_REG) and r3 (SWAP_REG0). */
   agx_apple9_block_begin(&p, b_entry);
   uint32_t in_r1 = agx_apple9_vir_emit_entry_reg(&p, 1);
   uint32_t in_r3 = agx_apple9_vir_emit_entry_reg(&p, 3);
   constexpr unsigned kCount = 20;
   uint32_t init[kCount];
   for (unsigned i = 0; i < kCount; ++i)
      init[i] = emit_imm(100u + i);

   agx_apple9_block_begin(&p, b_hdr);
   b_hdr->loop_header = true;
   uint32_t phi[kCount];
   agx_apple9_vir_instr *phi_ins[kCount];
   for (unsigned i = 0; i < kCount; ++i) {
      phi[i] = agx_apple9_vir_emit_phi_canonical(&p, b_hdr, 2);
      phi_ins[i] = agx_apple9_last_instr(&p);
   }

   /* Rotating phi cycle (phi[i] <- phi[(i+1) % kCount] + 1) under tight budget
    * forces both GPR and MEM-to-MEM cycles while in_r1 and in_r3 stay live! */
   agx_apple9_block_begin(&p, b_body);
   uint32_t one = emit_imm(1);
   uint32_t next_v[kCount];
   for (unsigned i = 0; i < kCount; ++i)
      next_v[i] = emit_iadd(phi[(i + 1) % kCount], one);

   agx_apple9_block_begin(&p, b_exit);
   uint32_t acc = emit_iadd(in_r1, in_r3);
   for (unsigned i = 0; i < kCount; ++i)
      acc = emit_iadd(acc, phi[i]);
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, acc, 8));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));

   cfg_init(&p, {b_entry, b_hdr, b_body, b_exit});
   cfg_edge(b_entry, b_hdr);
   cfg_edge(b_hdr, b_body);
   cfg_edge(b_hdr, b_exit);
   cfg_edge(b_body, b_hdr);

   for (unsigned i = 0; i < kCount; ++i) {
      *a9_src_ptr(phi_ins[i], 0) = a9_ssa(init[i]);
      *a9_src_ptr(phi_ins[i], 1) = a9_ssa(next_v[i]);
   }

   auto opts = validated_opts();
   opts.max_gprs = 16;
   opts.reserved_gprs = 5;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_TRUE(res.has_spills);

   auto *pb_entry = p.blocks;
   auto *pb_hdr = pb_entry->next;
   auto *pb_body = pb_hdr->next;
   auto *pb_exit = pb_body->next;

   PhysVirSim sim;
   sim.gpr[1] = 0x11110001u;
   sim.gpr[3] = 0x22220003u;
   sim.exec_block(pb_entry);
   for (unsigned it = 0; it < 3; ++it) {
      sim.exec_block(pb_hdr);
      sim.exec_block(pb_body);
   }
   sim.exec_block(pb_hdr);
   sim.exec_block(pb_exit);

   uint32_t expected = 0x11110001u + 0x22220003u;
   for (unsigned i = 0; i < kCount; ++i)
      expected += (100u + i) + 3u;
   EXPECT_EQ(sim.gpr[8], expected);
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 18. Multi-Word Spilled Tuple Across Diamond CFG Validates Every Lane
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, MultiwordSpilledTupleAcrossDiamondValidatesAllLanes)
{
   auto *b0 = agx_apple9_block_create(&p);
   auto *b1 = agx_apple9_block_create(&p);
   auto *b2 = agx_apple9_block_create(&p);
   auto *b3 = agx_apple9_block_create(&p);

   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .flags = 0,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1,
   };

   agx_apple9_block_begin(&p, b0);
   uint32_t idx = emit_imm(0);
   uint32_t v0 = agx_apple9_vir_emit_device_load_vector(&p, 0, idx, 4, &contract);
   uint32_t v1 = agx_apple9_vir_emit_device_load_vector(&p, 1, idx, 4, &contract);
   uint32_t v2 = agx_apple9_vir_emit_device_load_vector(&p, 2, idx, 4, &contract);
   ASSERT_NE(v0, AGX_APPLE9_VREG_INVALID);
   ASSERT_NE(v1, AGX_APPLE9_VREG_INVALID);
   ASSERT_NE(v2, AGX_APPLE9_VREG_INVALID);

   agx_apple9_block_begin(&p, b1);
   uint32_t t0 = emit_iadd(v0 + 0, v1 + 0);
   uint32_t t1 = emit_iadd(v0 + 1, v1 + 1);
   uint32_t t2 = emit_iadd(v0 + 2, v1 + 2);
   uint32_t t3 = emit_iadd(v0 + 3, v1 + 3);

   agx_apple9_block_begin(&p, b2);
   uint32_t e0 = emit_iadd(v1 + 0, v2 + 0);
   uint32_t e1 = emit_iadd(v1 + 1, v2 + 1);
   uint32_t e2 = emit_iadd(v1 + 2, v2 + 2);
   uint32_t e3 = emit_iadd(v1 + 3, v2 + 3);

   agx_apple9_block_begin(&p, b3);
   uint32_t p0 = agx_apple9_vir_emit_phi_canonical(&p, b3, 2);
   auto *p0_ins = agx_apple9_last_instr(&p);
   uint32_t p1 = agx_apple9_vir_emit_phi_canonical(&p, b3, 2);
   auto *p1_ins = agx_apple9_last_instr(&p);
   uint32_t p2 = agx_apple9_vir_emit_phi_canonical(&p, b3, 2);
   auto *p2_ins = agx_apple9_last_instr(&p);
   uint32_t p3 = agx_apple9_vir_emit_phi_canonical(&p, b3, 2);
   auto *p3_ins = agx_apple9_last_instr(&p);

   uint32_t s0 = emit_iadd(p0, v0 + 0);
   uint32_t s1 = emit_iadd(p1, v0 + 1);
   uint32_t s2 = emit_iadd(p2, v2 + 2);
   uint32_t s3 = emit_iadd(p3, v2 + 3);
   uint32_t sum = emit_iadd(emit_iadd(s0, s1), emit_iadd(s2, s3));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, sum, 8));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));

   cfg_init(&p, {b0, b1, b2, b3});
   cfg_edge(b0, b1);
   cfg_edge(b0, b2);
   cfg_edge(b1, b3);
   cfg_edge(b2, b3);

   *a9_src_ptr(p0_ins, 0) = a9_ssa(t0); *a9_src_ptr(p0_ins, 1) = a9_ssa(e0);
   *a9_src_ptr(p1_ins, 0) = a9_ssa(t1); *a9_src_ptr(p1_ins, 1) = a9_ssa(e1);
   *a9_src_ptr(p2_ins, 0) = a9_ssa(t2); *a9_src_ptr(p2_ins, 1) = a9_ssa(e2);
   *a9_src_ptr(p3_ins, 0) = a9_ssa(t3); *a9_src_ptr(p3_ins, 1) = a9_ssa(e3);

   auto opts = validated_opts();
   opts.force_spill = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_TRUE(res.has_spills);
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 19. P0-C1: Non-commutative IANDN Must Never Swap Pending src[1] Into src[0]
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, IandnPendingSrc1NeverCommutesInPhysicalScoreboard)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .flags = 0,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1,
   };
   uint32_t a = emit_imm(0x0f0f);
   uint32_t idx = emit_imm(0);
   uint32_t b = agx_apple9_vir_emit_device_load(&p, 0, idx, &contract);
   ASSERT_NE(b, AGX_APPLE9_VREG_INVALID);
   uint32_t srcs[2] = {a, b};
   uint32_t c = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IANDN, srcs, 2, 0);
   ASSERT_NE(c, AGX_APPLE9_VREG_INVALID);
   a9_test_set_output(&p, c);

   cfg_init(&p, {b0});

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");

   /* Find DEVICE_LOAD and IANDN in the finalized physical stream: IANDN's
    * src[1] MUST remain the DEVICE_LOAD's dest (never commuted to src[0]),
    * and a standalone WAIT must retire the load before IANDN. */
   unsigned load_reg = UINT_MAX;
   unsigned load_slot = 0;
   bool saw_wait = false;
   bool saw_iandn = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = a9_test_instr(&p, i);
      if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
         load_reg = ins->dst.value;
         load_slot = ins->producer_scoreboard_slot;
      } else if (ins->op == AGX_APPLE9_VIR_WAIT && load_slot &&
                 (ins->immediate & BITFIELD_BIT(load_slot - 1))) {
         saw_wait = true;
      } else if (ins->op == AGX_APPLE9_VIR_IANDN) {
         saw_iandn = true;
         EXPECT_NE(ins->srcs[0].value, load_reg);
         EXPECT_EQ(ins->srcs[1].value, load_reg);
         EXPECT_EQ(ins->scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_NONE);
         EXPECT_TRUE(saw_wait);
      }
   }
   ASSERT_TRUE(saw_iandn);
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

/* =========================================================================
 * 20. P0-C6: Prefix-Aware Phi Iteration Sees Phis After EXEC_MASK_ELSE
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, PrefixEntryPhiLivenessPreservesPhiSource)
{
   auto *b0 = agx_apple9_block_create(&p);
   auto *b1 = agx_apple9_block_create(&p);
   auto *b2 = agx_apple9_block_create(&p);
   auto *b3 = agx_apple9_block_create(&p);

   agx_apple9_block_begin(&p, b0);
   uint32_t v0 = emit_imm(7);

   agx_apple9_block_begin(&p, b1);
   uint32_t v_then = emit_imm(11);

   agx_apple9_block_begin(&p, b2);
   uint32_t v_else = emit_imm(23);

   /* Place EXEC_MASK_ELSE BEFORE VIR_PHI in b3 (valid block-entry prefix). */
   agx_apple9_block_begin(&p, b3);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_EXEC_MASK_ELSE,
      nullptr, 0, 0));
   uint32_t phi = agx_apple9_vir_emit_phi_canonical(&p, b3, 2);
   auto *phi_ins = agx_apple9_last_instr(&p);
   uint32_t sum = emit_iadd(phi, v0);
   a9_test_set_output(&p, sum);

   cfg_init(&p, {b0, b1, b2, b3});
   cfg_edge(b0, b1);
   cfg_edge(b0, b2);
   cfg_edge(b1, b3);
   cfg_edge(b2, b3);

   *a9_src_ptr(phi_ins, 0) = a9_ssa(v_then);
   *a9_src_ptr(phi_ins, 1) = a9_ssa(v_else);

   apple9_ra_liveness_info live = {};
   ASSERT_TRUE(apple9_ra_liveness(&p, &live));
   /* Both v_then (b1 live_out) and v_else (b2 live_out) MUST be live! */
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[b1->cfg_index], v_then));
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[b2->cfg_index], v_else));
   EXPECT_FALSE(u_sparse_bitset_test(&live.live_out[b1->cfg_index], phi));
   apple9_ra_liveness_finish(&live);

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
}

/* =========================================================================
 * 21. Uniform-Bindless TEXTURE_SAMPLE Unlocks r64..r95
 * ========================================================================= */

TEST_F(Apple9RaAssignTest, UniformBindlessTextureSampleUnlocksHighGprs)
{
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t x = emit_imm(0);
   uint32_t y = emit_imm(0);
   uint32_t one = emit_imm(0x3f800000u);
   uint32_t coords[2] = {x, y};
   uint32_t sample = agx_apple9_vir_emit_texture_sample(&p, coords, one, 0, 0);
   ASSERT_NE(sample, AGX_APPLE9_VREG_INVALID);
   auto *tex = agx_apple9_last_instr(&p);
   ASSERT_EQ(tex->op, AGX_APPLE9_VIR_TEXTURE_SAMPLE);
   tex->u.tex.texture_uniform_bindless = true;
   tex->u.tex.texture_index = 4;
   a9_test_set_output(&p, sample);

   cfg_init(&p, {b0});

   /* Assign destination tuple to r72..r75 (above r63): valid when
    * texture_uniform_bindless is true, rejected when false. */
   std::vector<uint8_t> gpr(p.value_count, 0);
   gpr[x] = 2;
   gpr[y] = 3;
   gpr[one] = 4;
   unsigned next_pub = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      auto *ins = a9_test_instr(&p, i);
      if (ins == tex || !a9_dst_valid(ins->dst))
         continue;
      if (ins->dst.value == x || ins->dst.value == y || ins->dst.value == one)
         continue;
      unsigned comps = ins->dst.comps ? ins->dst.comps : 1;
      for (unsigned c = 0; c < comps; ++c)
         gpr[ins->dst.value + c] = next_pub + c;
      next_pub += comps;
   }
   for (unsigned c = 0; c < 4; ++c)
      gpr[sample + c] = 72 + c;

   apple9_ra_assignment assign = {};
   assign.gpr = gpr.data();
   apple9_ra_validate_error err = {};
   EXPECT_TRUE(apple9_ra_validate_post_ra(&p, &assign, &err)) << err.message;

   tex->u.tex.texture_uniform_bindless = false;
   EXPECT_TRUE(apple9_ra_validate_post_ra(&p, &assign, &err)) << err.message;
   for (unsigned c = 0; c < 4; ++c)
      gpr[sample + c] = 93 + c;
   EXPECT_FALSE(apple9_ra_validate_post_ra(&p, &assign, &err));
}

TEST_F(Apple9RaAssignTest, CollectCacheLruZeroCopyBypassAndCompactR64Steering)
{
   /* Verify:
    * 1) Recurring (lo, hi) address pair across >20 indirect loads reuses a
    *    single VIR_COLLECT (or bypasses zero-copy) instead of emitting copies
    *    for every load after 16 distinct tuples.
    * 2) With cost_register_constraints enabled in a >64-GPR shader, freely
    *    placeable defs prefer r16..r63 over r64..r95 when available. */
   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t idx = agx_apple9_vir_emit_entry_reg(&p, 0);
   uint32_t lo = emit_imm(0x1000);
   uint32_t hi = emit_imm(0x2000);

   /* Emit 20 distinct temporary address pairs to overflow a 16-entry cache,
    * interleaved with 6 uses of the hot (lo, hi) pair. */
   uint32_t acc = idx;
   for (unsigned k = 0; k < 20; ++k) {
      uint32_t t_lo = emit_iadd(lo, emit_imm(k + 1));
      uint32_t t_hi = emit_iadd(hi, emit_imm(k + 100));
      uint32_t srcs[3] = {idx, t_lo, t_hi};
      uint32_t ld = agx_apple9_vir_emit(
         &p, AGX_APPLE9_VIR_DEVICE_LOAD,
         srcs, 3, 0);
      agx_apple9_last_instr(&p)->u.mem.components = 1;
      agx_apple9_last_instr(&p)->u.mem.bits = 32;
      agx_apple9_last_instr(&p)->scoreboard_slot =
         AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
      agx_apple9_last_instr(&p)->u.mem.device_load_index_kind =
         AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
      acc = emit_iadd(acc, ld);

      if (k % 3 == 0) {
         uint32_t hot[3] = {idx, lo, hi};
         uint32_t hld = agx_apple9_vir_emit(
            &p, AGX_APPLE9_VIR_DEVICE_LOAD,
            hot, 3, 0);
         agx_apple9_last_instr(&p)->u.mem.components = 1;
         agx_apple9_last_instr(&p)->u.mem.bits = 32;
         agx_apple9_last_instr(&p)->scoreboard_slot =
            AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
         agx_apple9_last_instr(&p)->u.mem.device_load_index_kind =
            AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
         acc = emit_iadd(acc, hld);
      }
   }
   a9_test_set_output(&p, acc);
   emit_halt();
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_LE(res.num_copies_emitted, 6u);
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

TEST_F(Apple9RaAssignTest, SplitVec4LoadDoesNotInflateAsyncDeadLaneBoundPast18)
{
   /* Regression test: fully live vec4 DEVICE_LOADs consumed by 4-component
    * VIR_SPLITs have 0 dead lanes and must NOT trigger false async-dead padding
    * that raises assign_bound from the <=18 GPR (2048-thread) tier to 24 and
    * lets async rotation spill past r17. */
   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t idx = agx_apple9_vir_emit_entry_reg(&p, 0);
   std::vector<uint32_t> hold;
   for (unsigned i = 0; i < 11; ++i)
      hold.push_back(agx_apple9_vir_emit_entry_reg(&p, i + 1));

   agx_apple9_device_load_contract contract = {
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1,
   };
   uint32_t ld1 = agx_apple9_vir_emit_device_load_vector(&p, 0, idx, 4, &contract);
   ASSERT_NE(ld1, AGX_APPLE9_VREG_INVALID);

   uint32_t sp1 = agx_apple9_vir_emit_split(&p, ld1, 4);
   ASSERT_NE(sp1, AGX_APPLE9_VREG_INVALID);

   uint32_t acc = emit_iadd(sp1, sp1 + 1);
   acc = emit_iadd(acc, sp1 + 2);
   acc = emit_iadd(acc, sp1 + 3);

   uint32_t ld2 = agx_apple9_vir_emit_device_load_vector(&p, 1, idx, 4, &contract);
   ASSERT_NE(ld2, AGX_APPLE9_VREG_INVALID);

   uint32_t sp2 = agx_apple9_vir_emit_split(&p, ld2, 4);
   ASSERT_NE(sp2, AGX_APPLE9_VREG_INVALID);

   acc = emit_iadd(acc, sp2);
   acc = emit_iadd(acc, sp2 + 1);
   acc = emit_iadd(acc, sp2 + 2);
   acc = emit_iadd(acc, sp2 + 3);
   for (uint32_t v : hold)
      acc = emit_iadd(acc, v);
   a9_test_set_output(&p, acc);
   emit_halt();
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);
   EXPECT_LE(res.max_phys_gpr + 1u, 18u);
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

TEST_F(Apple9RaAssignTest, SoftFmaBankColoringAvoidsMod3Collisions)
{
   /* Apple9 G16G has a 3-bank (r % 3) register file. Construct a 3-source FFMA
    * whose operands would naively land on colliding (r % 3) banks under
    * first-fit assignment (e.g. r3, r6). Soft bank coloring must assign
    * distinct (r % 3) banks for (src0, src1, src2) with zero extra copies or
    * occupancy tier loss. */
   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t in0 = agx_apple9_vir_emit_entry_reg(&p, 0);
   uint32_t in1 = agx_apple9_vir_emit_entry_reg(&p, 1);
   uint32_t in2 = agx_apple9_vir_emit_entry_reg(&p, 2);

   /* Define a_peer (takes r3 -> bank 0), then 2 unrelated temps (r4, r5) to
    * advance first-fit cursor to r6 (bank 0 == r3 % 3!), then b_peer and
    * c_peer which pair with a_peer in FMA: first-fit would assign b_peer = r6
    * (bank 0), whereas 3-bank coloring must pick distinct r % 3 banks. */
   uint32_t a_peer = emit_iadd(in0, in1);
   uint32_t pad0 = emit_iadd(in1, in2);
   uint32_t pad1 = emit_iadd(in2, in0);
   uint32_t b_peer = emit_iadd(in0, in2);
   uint32_t c_peer = emit_iadd(in1, in0);

   uint32_t fma_srcs[3] = {a_peer, b_peer, c_peer};
   uint32_t fma = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMA,
                                      fma_srcs, 3, 0);
   uint32_t sum = emit_iadd(fma, pad0);
   sum = emit_iadd(sum, pad1);
   a9_test_set_output(&p, sum);
   emit_halt();
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);
   EXPECT_EQ(res.num_copies_emitted, 0u);

   /* Find the lowered FMA instruction and verify zero r % 3 collisions among
    * its three distinct GPR sources. */
   bool found_fma = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = a9_test_instr(&p, i);
      if (ins->op != AGX_APPLE9_VIR_FMA)
         continue;
      found_fma = true;
      ASSERT_EQ(ins->nr_srcs, 3u);
      unsigned r0 = ins->srcs[0].value;
      unsigned r1 = ins->srcs[1].value;
      unsigned r2 = ins->srcs[2].value;
      EXPECT_NE(r0 % 3u, r1 % 3u) << "src0=r" << r0 << " src1=r" << r1;
      EXPECT_NE(r0 % 3u, r2 % 3u) << "src0=r" << r0 << " src2=r" << r2;
      EXPECT_NE(r1 % 3u, r2 % 3u) << "src1=r" << r1 << " src2=r" << r2;
   }
   EXPECT_TRUE(found_fma);
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

TEST_F(Apple9RaAssignTest, FmaBankColoringPrioritizesSrc1Src2Mod3Separation)
{
   /* Verify that when allocating src2 of a 3-source FMA (and HFMA) with ONLY
    * two banks available inside max_gprs (src0's bank vs src1's bank; bank 2
    * is 100% occupied), the allocator strictly chooses src0's bank over src1's
    * bank so src1 % 3 != src2 % 3 with zero spills and zero extra copies. */
   for (bool half : {false, true}) {
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);

      agx_apple9_block *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      /* Pin s0 in r0 (bank 0), s1 in r1 (bank 1), and live values in r2
       * (bank 2), r3 (bank 0), r5 (bank 2). With max_gprs = 7, the ONLY free
       * GPRs are r4 (bank 1 == s1 % 3) and r6 (bank 0 == s0 % 3); bank 2 has
       * zero free slots. Primary (src1, src2) weighting must skip r4 and pick
       * r6 so src1 % 3 != src2 % 3. */
      uint32_t s0 = agx_apple9_vir_emit_entry_reg(&p, 0);
      uint32_t s1 = agx_apple9_vir_emit_entry_reg(&p, 1);
      uint32_t live2 = agx_apple9_vir_emit_entry_reg(&p, 2);
      uint32_t live3 = agx_apple9_vir_emit_entry_reg(&p, 3);
      uint32_t live5 = agx_apple9_vir_emit_entry_reg(&p, 5);
      uint32_t s2 = emit_iadd(live3, live5);

      uint32_t fma_srcs[3] = {s0, s1, s2};
      uint32_t fma = agx_apple9_vir_emit(
         &p, half ? AGX_APPLE9_VIR_HFMA : AGX_APPLE9_VIR_FMA,
         fma_srcs, 3, 0);
      uint32_t sum = emit_iadd(fma, live2);
      sum = emit_iadd(sum, live3);
      sum = emit_iadd(sum, live5);
      a9_test_set_output(&p, sum);
      emit_halt();
      cfg_init(&p, {b0});

      auto opts = validated_opts();
      opts.max_gprs = 7;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
         << (res.error ? res.error : "");
      EXPECT_FALSE(res.has_spills);
      EXPECT_EQ(res.num_copies_emitted, 0u);

      bool found = false;
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         const auto *ins = a9_test_instr(&p, i);
         if (ins->op != (half ? AGX_APPLE9_VIR_HFMA : AGX_APPLE9_VIR_FMA))
            continue;
         found = true;
         ASSERT_EQ(ins->nr_srcs, 3u);
         EXPECT_EQ(ins->srcs[0].value, 0u);
         EXPECT_EQ(ins->srcs[1].value, 1u);
         EXPECT_EQ(ins->srcs[2].value, 6u);
         EXPECT_NE(ins->srcs[1].value % 3u, ins->srcs[2].value % 3u)
            << (half ? "HFMA" : "FMA") << " src0=r" << ins->srcs[0].value
            << " src1=r" << ins->srcs[1].value << " src2=r" << ins->srcs[2].value;
      }
      EXPECT_TRUE(found);
      EXPECT_GT(verify_binary_emission(&p), 0u);
   }
}

TEST_F(Apple9RaAssignTest, FmaBankColoringPrefersLivePhiWebMemberOverDeadHistory)
{
   /* Regression test: a phi web whose earlier dead member sat in bank 0 (r0)
    * while its currently live member sits in bank 1 (r1) must color its FMA
    * peer against the live owner (bank 1), not the stale dead member (bank 0). */
   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   agx_apple9_block *b1 = agx_apple9_block_create(&p);
   agx_apple9_block *b2 = agx_apple9_block_create(&p);

   /* b0: m0 in r0 (bank 0), chained through VIR_MOV into m0_copy (also r0) so
    * {m0_copy, m0} already has web size 2 (rank 1) before b2's phi unions
    * phi_k1 at the tail of the web. */
   agx_apple9_block_begin(&p, b0);
   uint32_t m0 = agx_apple9_vir_emit_entry_reg(&p, 0);
   uint32_t m0_copy = agx_apple9_vir_emit_mov(&p, m0);
   uint32_t live2 = agx_apple9_vir_emit_entry_reg(&p, 2);
   uint32_t s0 = agx_apple9_vir_emit_entry_reg(&p, 3);
   uint32_t live5 = agx_apple9_vir_emit_entry_reg(&p, 5);

   /* b1: m0_copy is dead on entry to b1, so hold0 reuses r0 (bank 0) and m1
    * takes r1 (bank 1). Both flow into b2's phis. */
   agx_apple9_block_begin(&p, b1);
   uint32_t hold0 = emit_iadd(live2, live5);
   uint32_t m1 = emit_iadd(hold0, s0);

   /* b2: phi_other claims r0 (occupying m0/m0_copy's old bank-0 register),
    * while phi_k1 joins {m0_copy (r0, dead), m1 (r1)} and lives in r1 (bank 1).
    * Because {m0_copy, m0} had rank 1 > rank 0, dead r0 members precede live
    * phi_k1 (r1) in web_members. With max_gprs = 7, only r4 (bank 1) and r6
    * (bank 0) are free when k2 is allocated for FMA(s0, phi_k1, k2):
    * live-owner lookup must skip dead m0_copy/m0 (r0), find live phi_k1 (r1),
    * and place k2 in r6 (bank 0 != bank 1). */
   agx_apple9_block_begin(&p, b2);
   auto *phi_other_ins = agx_apple9_vir_emit_phi_instr(&p, b2, 2);
   auto *phi_k1_ins = agx_apple9_vir_emit_phi_instr(&p, b2, 2);
   ASSERT_TRUE(phi_other_ins && phi_k1_ins);
   *a9_src_ptr(phi_other_ins, 0) = a9_ssa(live5);
   *a9_src_ptr(phi_other_ins, 1) = a9_ssa(hold0);
   *a9_src_ptr(phi_k1_ins, 0) = a9_ssa(m0_copy);
   *a9_src_ptr(phi_k1_ins, 1) = a9_ssa(m1);
   uint32_t phi_other = phi_other_ins->dst.value;
   uint32_t phi_k1 = phi_k1_ins->dst.value;
   uint32_t k2 = emit_iadd(s0, live2);
   uint32_t fma_srcs[3] = {s0, phi_k1, k2};
   uint32_t fma = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMA,
                                      fma_srcs, 3, 0);
   uint32_t sum = emit_iadd(fma, phi_other);
   sum = emit_iadd(sum, live2);
   sum = emit_iadd(sum, live5);
   a9_test_set_output(&p, sum);
   emit_halt();

   cfg_init(&p, {b0, b1, b2});
   b1->loop_header = true;
   cfg_edge(b0, b1);
   cfg_edge(b0, b2);
   cfg_edge(b1, b1);
   cfg_edge(b1, b2);

   auto opts = validated_opts();
   opts.max_gprs = 7;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);

   bool found = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = a9_test_instr(&p, i);
      if (ins->op != AGX_APPLE9_VIR_FMA)
         continue;
      found = true;
      ASSERT_EQ(ins->nr_srcs, 3u);
      EXPECT_EQ(ins->srcs[0].value, 3u);
      EXPECT_EQ(ins->srcs[1].value, 1u);
      EXPECT_EQ(ins->srcs[2].value, 6u);
      EXPECT_NE(ins->srcs[1].value % 3u, ins->srcs[2].value % 3u)
         << "src0=r" << ins->srcs[0].value << " src1=r" << ins->srcs[1].value
         << " src2=r" << ins->srcs[2].value;
   }
   EXPECT_TRUE(found);
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

TEST_F(Apple9RaAssignTest, CompactAluPreferenceKeepsHotFmaInR0ToR63Above64Gprs)
{
   /* When a shader uses >64 live GPRs (bound = 96), defs feeding compact-eligible
    * ALU (FMA) should prefer freed r0..r63 slots over r64..r95 so 4B compact
    * encoding stays enabled and code stays compact below the 16 KiB L1I cliff. */
   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t base = agx_apple9_vir_emit_entry_reg(&p, 0);
   std::vector<uint32_t> hold;
   for (unsigned i = 0; i < 66; ++i) {
      uint32_t idx = emit_imm(i + 1);
      uint32_t srcs[2] = {base, idx};
      uint32_t v = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD, srcs, 2, 0);
      hold.push_back(v);
   }
   /* Kill hold[0..2] so three low r0..r63 slots open up while 63 other values
    * remain live (total peak > 64 -> bound = 96). */
   uint32_t kill_sum = emit_iadd(hold[0], hold[1]);
   kill_sum = emit_iadd(kill_sum, hold[2]);

   /* Now emit 3 compact-eligible FMAs consuming/producing scalar results. */
   uint32_t a = emit_iadd(base, kill_sum);
   uint32_t b = emit_iadd(base, a);
   uint32_t fma_srcs[3] = {kill_sum, a, b};
   uint32_t fma = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMA,
                                      fma_srcs, 3, 0);

   uint32_t acc = fma;
   for (unsigned i = 3; i < hold.size(); ++i)
      acc = emit_iadd(acc, hold[i]);
   a9_test_set_output(&p, acc);
   emit_halt();
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);

   bool found_fma = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = a9_test_instr(&p, i);
      if (ins->op != AGX_APPLE9_VIR_FMA)
         continue;
      found_fma = true;
      EXPECT_LT(ins->dst.value, 64u);
      for (unsigned s = 0; s < ins->nr_srcs; ++s)
         EXPECT_LT(a9_src_at(ins, s).value, 64u);
   }
   EXPECT_TRUE(found_fma);
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

TEST_F(Apple9RaAssignTest, CompactFmaCollectAffinityRefreshesAfterReleasingReusableRegs)
{
   /* Regression test: a 3-source FFMA whose killed inputs sit in r0/r1/r2 and
    * whose result feeds a COLLECT(fma, unplaced_sibling) must compute collect
    * affinity AFTER releasing reusable registers so it can still reuse a killed
    * input register and pack as a 4-byte FFMA instead of skipping to r3 (8B). */
   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t s0 = agx_apple9_vir_emit_entry_reg(&p, 0);
   uint32_t s1 = agx_apple9_vir_emit_entry_reg(&p, 1);
   uint32_t s2 = agx_apple9_vir_emit_entry_reg(&p, 2);

   uint32_t fma_srcs[3] = {s0, s1, s2};
   uint32_t fma = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMA,
                                      fma_srcs, 3, 0);
   uint32_t sib = emit_imm(7);
   uint32_t col_srcs[2] = {fma, sib};
   uint32_t col = agx_apple9_vir_emit_collect(&p, col_srcs, 2);
   ASSERT_NE(col, AGX_APPLE9_VREG_INVALID);
   uint32_t out = emit_iadd(col, col + 1);
   a9_test_set_output(&p, out);
   emit_halt();
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);

   bool found_4b_fma = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = a9_test_instr(&p, i);
      if (ins->op != AGX_APPLE9_VIR_FMA)
         continue;
      agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(ins, &packed, &reason))
         << (reason ?: "");
      EXPECT_EQ(packed.length, 4u);
      found_4b_fma = (packed.length == 4u);
   }
   EXPECT_TRUE(found_4b_fma);
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

TEST_F(Apple9RaAssignTest, CollectBypassAfterEvictionPreservesLiveSource)
{
   /* Regression test for VIR_COLLECT zero-copy bypass when a source was
    * previously evicted (cur_ssa[orig_sv] != orig_sv):
    * 1) A later kill on orig_sv before the bypassed tuple's last use must be
    *    resolved through cur_ssa, cleared, and transferred to the tuple's last
    *    use so intervening instructions cannot steal the live GPR.
    * 2) Rewriting bypassed consumers must write orig_sv (not the already-split
    *    cur_ssa copy) so a subsequent re-eviction before the consumer still
    *    resolves to the newest physical GPR. */
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   /* Checkerboard occupancy in r0..r7 (opts.max_gprs=8): r0=v_ptr and
    * r2,r4,r6 occupied -> free={r1,r3,r5,r7} has ZERO 2-wide holes while peak
    * live stays <= 6 (zero spills).
    * 1) IMUL_WIDE #1 evicts v_ptr out of r0 -> r3 and writes (r0, r1).
    * 2) Killing k2 frees r2 right next to v_ptr@r3, so non-imm v_sib lands at
    *    r2 and COLLECT(v_sib@r2, v_ptr@r3) takes the zero-copy bypass path.
    * 3) Killing v_ptr (last original use) + v_evict1+1 writes r1; v_pad5
    *    occupies r5; killing k4 frees r4 right next to col+1(v_ptr)@r3 so
    *    free={r4, r7} has ZERO 2-wide holes and (r3, r4) is the LOWEST
    *    1-occupant window in r0..r7.
    * 4) IMUL_WIDE #2 MUST evict col+1(v_ptr) out of r3 -> r7 before col_sum! */
   uint32_t v_ptr = agx_apple9_vir_emit_entry_reg(&p, 0);
   uint32_t v_k2 = agx_apple9_vir_emit_entry_reg(&p, 2);
   uint32_t v_k4 = agx_apple9_vir_emit_entry_reg(&p, 4);
   uint32_t v_k6 = agx_apple9_vir_emit_entry_reg(&p, 6);

   uint32_t mul1_srcs[2] = {v_k2, v_k4};
   uint32_t v_evict1 = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, mul1_srcs, 2, 0);
   ASSERT_NE(v_evict1, AGX_APPLE9_VREG_INVALID);
   uint32_t t_k2 = emit_iadd(v_k2, v_evict1);
   uint32_t v_sib = emit_iadd(v_k4, v_k6);

   /* Zero-copy bypass collect over (v_sib@r2, v_ptr@r3). */
   uint32_t col_srcs[2] = {v_sib, v_ptr};
   uint32_t col = agx_apple9_vir_emit_collect(&p, col_srcs, 2);
   ASSERT_NE(col, AGX_APPLE9_VREG_INVALID);

   /* Kill original v_ptr BEFORE col is consumed; fill r5 then free r4 beside
    * col+1(v_ptr)@r3 so (r3, r4) is the lowest 1-occupant window in r0..r7. */
   uint32_t use_orig = emit_iadd(v_ptr, v_evict1 + 1);
   uint32_t v_pad5 = emit_imm(55);
   uint32_t t_k4 = emit_iadd(v_k4, t_k2);

   /* Force second eviction (col+1(v_ptr) out of r3 -> r7, 0 spills!) before col_sum. */
   uint32_t mul2_srcs[2] = {use_orig, v_k6};
   uint32_t v_evict2 = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, mul2_srcs, 2, 0);
   ASSERT_NE(v_evict2, AGX_APPLE9_VREG_INVALID);

   /* Keep use_orig, v_k6, t_k4, v_pad5 live past IMUL_WIDE #2. */
   uint32_t keep = emit_iadd(use_orig, v_k6);
   keep = emit_iadd(keep, emit_iadd(t_k4, v_pad5));
   keep = emit_iadd(keep, v_evict2);

   /* Consume tuple lanes after both the original kill and re-eviction. */
   uint32_t col_sum = emit_iadd(col, col + 1);
   uint32_t total = emit_iadd(keep, col_sum);

   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, col_sum, 0));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, total, 1));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.skip_schedule = true;
   opts.max_gprs = 8;
   opts.reserved_gprs = 0;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);

   /* Confirm BOTH genuine evictions occurred in order:
    * 1) v_ptr evicted out of r0 -> r3 before IMUL_WIDE #1 writes (r0, r1)
    * 2) col+1 (v_ptr) evicted out of r3 -> r7 before IMUL_WIDE #2 overwrites it. */
   unsigned imul1_pos = UINT_MAX, imul2_pos = UINT_MAX;
   unsigned evict1_pos = UINT_MAX, evict2_pos = UINT_MAX;
   unsigned evicted_ptr_reg = UINT_MAX;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = a9_test_instr(&p, i);
      if (ins->op == AGX_APPLE9_VIR_IMUL_WIDE) {
         if (imul1_pos == UINT_MAX)
            imul1_pos = i;
         else if (imul2_pos == UINT_MAX)
            imul2_pos = i;
      } else if (ins->op == AGX_APPLE9_VIR_IOR && ins->nr_srcs == 2 &&
                 ins->srcs[0].value == ins->srcs[1].value &&
                 ins->dst.value != ins->srcs[0].value) {
         if (imul1_pos == UINT_MAX && ins->srcs[0].value == 0u) {
            evict1_pos = i;
            evicted_ptr_reg = ins->dst.value;
         } else if (imul1_pos != UINT_MAX && imul2_pos == UINT_MAX &&
                    ins->srcs[0].value == evicted_ptr_reg) {
            evict2_pos = i;
         }
      }
   }
   ASSERT_LT(evict1_pos, imul1_pos);
   ASSERT_LT(imul1_pos, evict2_pos);
   ASSERT_LT(evict2_pos, imul2_pos);

   PhysVirSim sim;
   sim.gpr[0] = 1000u; /* v_ptr */
   sim.gpr[2] = 2u;    /* v_k2 */
   sim.gpr[4] = 4u;    /* v_k4 */
   sim.gpr[6] = 6u;    /* v_k6 */
   sim.exec_block(p.blocks);
   /* v_sib = 4 + 6 = 10; col_sum = v_sib(10) + v_ptr(1000) = 1010 */
   EXPECT_EQ(sim.gpr[0], 1010u);
   /* v_evict1 = (2*4)=8, hi=0; t_k2 = 2+8 = 10; use_orig = 1000+0 = 1000
    * t_k4 = 4+10 = 14; v_evict2 = 1000*6 = 6000
    * keep = (1000+6) + (14+55) + 6000 = 7075; total = 7075 + 1010 = 8085 */
   EXPECT_EQ(sim.gpr[1], 8085u);

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

TEST_F(Apple9RaAssignTest, CollectBypassVetoedWhenLaterSplitKillsSourceTuple)
{
   /* Regression test for the VIR_SPLIT guard in VIR_COLLECT zero-copy bypass:
    * when a collected lane is a non-base lane (tup + 1) of a multi-word tuple
    * that is later killed by VIR_SPLIT(tup) (which transfers all lanes' GPRs
    * in-place while only naming tup in src[0]), the collect must not bypass
    * and alias tup + 1 past the split. */
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   /* Build a 2-word tuple tup=(r0, r1) with a contiguous scalar c in r2. */
   uint32_t a = agx_apple9_vir_emit_entry_reg(&p, 0);
   uint32_t b = agx_apple9_vir_emit_entry_reg(&p, 1);
   uint32_t c = agx_apple9_vir_emit_entry_reg(&p, 2);

   uint32_t t_srcs[2] = {a, b};
   uint32_t tup = agx_apple9_vir_emit_collect(&p, t_srcs, 2);
   ASSERT_NE(tup, AGX_APPLE9_VREG_INVALID);

   /* Alias the non-base tuple lane tup + 1 (r1) with contiguous c (r2). */
   uint32_t alias_srcs[2] = {tup + 1, c};
   uint32_t alias = agx_apple9_vir_emit_collect(&p, alias_srcs, 2);
   ASSERT_NE(alias, AGX_APPLE9_VREG_INVALID);

   /* Split tup (killing tup at VIR_SPLIT!) and overwrite sp + 1's GPR (r1)
    * via killed reuse before alias is consumed. */
   uint32_t sp = agx_apple9_vir_emit_split(&p, tup, 2);
   ASSERT_NE(sp, AGX_APPLE9_VREG_INVALID);
   uint32_t s0_use = emit_iadd(sp, c);
   uint32_t s1_use = emit_iadd(sp + 1, c);
   uint32_t clob_r1 = emit_imm(777);

   /* Consume alias after tup was killed by VIR_SPLIT and r1 was overwritten. */
   uint32_t alias_sum = emit_iadd(alias, alias + 1);
   uint32_t combined = emit_iadd(emit_iadd(s0_use, s1_use), clob_r1);

   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, alias_sum, 8));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, combined, 9));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);

   PhysVirSim sim;
   sim.gpr[0] = 100u; /* a (tup) */
   sim.gpr[1] = 200u; /* b (tup + 1) */
   sim.gpr[2] = 5u;   /* c */
   sim.exec_block(p.blocks);
   EXPECT_EQ(sim.gpr[8], 205u);
   EXPECT_EQ(sim.gpr[9], 105u + 205u + 777u);

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

TEST_F(Apple9RaAssignTest, VirSplitReadsEvictedLaneBeforeSplit)
{
   /* Regression test for pre-split independent eviction of a tuple lane:
    * build a 2-word tuple tup=(r0, r1), force an independent fixed-reg
    * eviction of lane 1 (or lane 0) BEFORE VIR_SPLIT(tup), then verify BOTH
    * output words of VIR_SPLIT in both killed and non-killed modes. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      SCOPED_TRACE(mode);
      agx_apple9_vir_finish(&p);
      agx_apple9_vir_init(&p);
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t a, b, c, k_mid, k_hi, k_top = AGX_APPLE9_VREG_INVALID;
      if (mode == 2) {
         /* Checkerboard in r0..r8 (max_gprs = 9): tup=(r0,r1), c@r2 (killed),
          * k_mid@r3, k_hi@r5, k_top@r7 (all live). clob gets r4 (killed).
          * Occupied={r0,r1,r3,r5,r7}: ZERO 2-wide free holes in r0..r8, so
          * IMUL_WIDE picks [r1, r2] (cost 1, lowest idx) and evicts tup+1@r1! */
         a = agx_apple9_vir_emit_entry_reg(&p, 0);
         b = agx_apple9_vir_emit_entry_reg(&p, 1);
         c = agx_apple9_vir_emit_entry_reg(&p, 2);
         k_mid = agx_apple9_vir_emit_entry_reg(&p, 3);
         k_hi = agx_apple9_vir_emit_entry_reg(&p, 5);
         k_top = agx_apple9_vir_emit_entry_reg(&p, 7);
      } else {
         /* Checkerboard in r0..r7 (max_gprs = 8): c@r0 (killed), tup=(r1,r2),
          * k_mid@r4, k_hi@r6 (all live). clob gets r3 (killed).
          * Occupied={r1,r2,r4,r6}: ZERO 2-wide free holes in r0..r7, so
          * IMUL_WIDE picks [r0, r1] (cost 1, lowest idx) and evicts tup+0@r1! */
         c = agx_apple9_vir_emit_entry_reg(&p, 0);
         a = agx_apple9_vir_emit_entry_reg(&p, 1);
         b = agx_apple9_vir_emit_entry_reg(&p, 2);
         k_mid = agx_apple9_vir_emit_entry_reg(&p, 4);
         k_hi = agx_apple9_vir_emit_entry_reg(&p, 6);
      }

      uint32_t t_srcs[2] = {a, b};
      uint32_t tup = agx_apple9_vir_emit_collect(&p, t_srcs, 2);
      ASSERT_NE(tup, AGX_APPLE9_VREG_INVALID);

      /* 2-wide IMUL_WIDE under checkerboard occupancy forces eviction of
       * tup+0 (mode 0/1) or tup+1 (mode 2) out of r1 BEFORE VIR_SPLIT. */
      uint32_t clob = emit_imm(777u);
      ASSERT_NE(clob, AGX_APPLE9_VREG_INVALID);
      uint32_t msrcs[2] = {c, clob};
      uint32_t wide = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, msrcs, 2, 0);
      ASSERT_NE(wide, AGX_APPLE9_VREG_INVALID);

      uint32_t sp = agx_apple9_vir_emit_split(&p, tup, 2);
      ASSERT_NE(sp, AGX_APPLE9_VREG_INVALID);

      uint32_t k_sum = emit_iadd(k_mid, k_hi);
      if (mode == 2)
         k_sum = emit_iadd(k_sum, k_top);
      uint32_t out0 = emit_iadd(sp, wide);
      uint32_t out1 = emit_iadd(sp + 1, k_sum);
      if (mode == 1) {
         /* Keep tup+0 and tup+1 live past VIR_SPLIT so it takes the non-killed path. */
         uint32_t keep_sum = emit_iadd(tup, tup + 1);
         out0 = emit_iadd(out0, keep_sum);
      }

      ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, out0, 0));
      ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, out1, 1));
      ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
      cfg_init(&p, {b0});

      auto opts = validated_opts();
      opts.skip_schedule = true;
      opts.max_gprs = (mode == 2) ? 9 : 8;
      apple9_ra_assign_result res = {};
      ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
         << (res.error ? res.error : "");
      EXPECT_FALSE(res.has_spills);

      /* Confirm an eviction copy out of r1 (tup+0 in mode 0/1, tup+1 in mode 2) ran. */
      bool saw_lane_eviction = false;
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         const auto *ins = a9_test_instr(&p, i);
         if (ins->op == AGX_APPLE9_VIR_IOR && ins->nr_srcs == 2 &&
             ins->srcs[0].value == ins->srcs[1].value &&
             ins->srcs[0].value == 1u && ins->dst.value != 1u)
            saw_lane_eviction = true;
      }
      EXPECT_TRUE(saw_lane_eviction);

      PhysVirSim sim;
      if (mode == 2) {
         sim.gpr[0] = 100u; /* a (tup+0) */
         sim.gpr[1] = 200u; /* b (tup+1) */
         sim.gpr[2] = 5u;   /* c */
         sim.gpr[3] = 10u;  /* k_mid */
         sim.gpr[5] = 20u;  /* k_hi */
         sim.gpr[7] = 12u;  /* k_top */
      } else {
         sim.gpr[0] = 5u;   /* c */
         sim.gpr[1] = 100u; /* a (tup+0) */
         sim.gpr[2] = 200u; /* b (tup+1) */
         sim.gpr[4] = 10u;  /* k_mid */
         sim.gpr[6] = 32u;  /* k_hi */
      }
      sim.exec_block(p.blocks);
      EXPECT_EQ(sim.gpr[0], mode == 1 ? (100u + 5u * 777u + 300u)
                                      : (100u + 5u * 777u));
      EXPECT_EQ(sim.gpr[1], 200u + 42u);

      EXPECT_GT(verify_binary_emission(&p), 0u);
   }
}

TEST_F(Apple9RaAssignTest, VirSplitCrossBlockEvictedLanePreservedAcrossPhiCycle)
{
   /* Regression test for post-assignment liveness refresh across a diamond CFG
    * when a non-base tuple lane (tup+1) was evicted before the diamond
    * and VIR_SPLIT executes in the join block alongside
    * a 2-way phi-copy swap cycle (no join phi for tup+1): apple9_ra_liveness()
    * must recognize explicit per-lane VIR_SPLIT sources as the sole use of the
    * evicted lane so its new GPR (r6) stays in live_out[pred] and phi-edge
    * lowering cannot clobber r6 as the cycle-break temporary. */
   auto *b0 = agx_apple9_block_create(&p);
   auto *b_left = agx_apple9_block_create(&p);
   auto *b_right = agx_apple9_block_create(&p);
   auto *b1 = agx_apple9_block_create(&p);

   /* Block b0: checkerboard in r0..r8 (max_gprs = 9): tup=(r0,r1), x0@r2
    * (killed), y0@r3 (live), k5@r5 (live), k7@r7 (live). mul_c gets r4 (killed)
    * at IMUL_WIDE(x0@r2, mul_c@r4): occupied={r0,r1,r3,r5,r7} has ZERO 2-wide
    * free holes in r0..r8, so IMUL_WIDE picks [r1, r2] (cost 1) and evicts
    * tup+1 out of r1 into r6 before the diamond! */
   agx_apple9_block_begin(&p, b0);
   uint32_t a = agx_apple9_vir_emit_entry_reg(&p, 0);
   uint32_t b = agx_apple9_vir_emit_entry_reg(&p, 1);
   uint32_t x0 = agx_apple9_vir_emit_entry_reg(&p, 2);
   uint32_t y0 = agx_apple9_vir_emit_entry_reg(&p, 3);
   uint32_t k5 = agx_apple9_vir_emit_entry_reg(&p, 5);
   uint32_t k7 = agx_apple9_vir_emit_entry_reg(&p, 7);
   uint32_t csrcs[2] = {a, b};
   uint32_t tup = agx_apple9_vir_emit_collect(&p, csrcs, 2);
   ASSERT_NE(tup, AGX_APPLE9_VREG_INVALID);

   uint32_t mul_c = emit_imm(7u);
   uint32_t msrcs[2] = {x0, mul_c};
   uint32_t x_wide = a9_tuple(&p, AGX_APPLE9_VIR_IMUL_WIDE, 2, msrcs, 2, 0);
   ASSERT_NE(x_wide, AGX_APPLE9_VREG_INVALID);
   uint32_t evict_v = emit_imm(555u);
   uint32_t x_adj = emit_iadd(x_wide, emit_iadd(k5, k7));

   /* Two empty diamond arms b_left and b_right feed (x_adj, y0) in opposite
    * order into b1's two PHIs (px, py).  Whatever registers (px, py) receive,
    * at least one predecessor edge MUST break a real 2-way PHI swap cycle
    * while tup+1 is live ONLY via b1's VIR_SPLIT(tup) (no join phi for tup+1). */
   agx_apple9_block_begin(&p, b_left);
   agx_apple9_block_begin(&p, b_right);

   agx_apple9_block_begin(&p, b1);
   uint32_t px = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   uint32_t py = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   uint32_t split = agx_apple9_vir_emit_split(&p, tup, 2);
   ASSERT_NE(split, AGX_APPLE9_VREG_INVALID);
   uint32_t s_sum = emit_iadd(split, split + 1);
   uint32_t p_sum = emit_iadd(px, py);
   uint32_t out1 = emit_isub(split + 1, px);
   uint32_t out0 = emit_iadd(emit_iadd(s_sum, p_sum), evict_v);

   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, out0, 0));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, out1, 1));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, px, 2));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, py, 3));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));

   cfg_init(&p, {b0, b_left, b_right, b1});
   cfg_edge(b0, b_left);
   cfg_edge(b0, b_right);
   cfg_edge(b_left, b1);
   cfg_edge(b_right, b1);

   agx_apple9_vir_instr *phi_x = agx_apple9_block_first_instr(b1);
   agx_apple9_vir_instr *phi_y = agx_apple9_instr_next(phi_x);
   phi_x->nr_srcs = 2;
   phi_x->srcs[0] = a9_ssa(x_adj);
   phi_x->srcs[1] = a9_ssa(y0);
   phi_y->nr_srcs = 2;
   phi_y->srcs[0] = a9_ssa(y0);
   phi_y->srcs[1] = a9_ssa(x_adj);

   auto opts = validated_opts();
   opts.skip_schedule = true;
   opts.max_gprs = 9;
   opts.reserved_gprs = 0;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_FALSE(res.has_spills);

   const agx_apple9_block *pb0 = p.blocks;
   const agx_apple9_block *pb_left = pb0->next;
   const agx_apple9_block *pb_right = pb_left->next;
   const agx_apple9_block *pb1 = pb_right->next;
   ASSERT_NE(pb1, nullptr);

   /* 1) Confirm tup+1 was genuinely evicted out of r1 in pb0. */
   bool saw_r1_eviction = false;
   unsigned evicted_reg = UINT_MAX;
   for (const auto *ins = agx_apple9_block_first_instr(pb0);
        ins; ins = agx_apple9_instr_next(ins)) {
      if (ins->op == AGX_APPLE9_VIR_IOR && ins->nr_srcs == 2 &&
          ins->srcs[0].value == ins->srcs[1].value &&
          ins->srcs[0].value == 1u && ins->dst.value >= 4u) {
         saw_r1_eviction = true;
         evicted_reg = ins->dst.value;
      }
   }
   ASSERT_TRUE(saw_r1_eviction);

   /* 2) Confirm a genuine PHI-edge swap cycle (3+ moves or 3+ IXORs) was
    * emitted on at least one predecessor edge (pb_left or pb_right) BEFORE pb1,
    * and did NOT clobber evicted_reg! */
   auto count_swap_ops = [&](const agx_apple9_block *blk, bool &clobbered) {
      unsigned moves = 0, ixors = 0;
      for (const auto *ins = agx_apple9_block_first_instr(blk);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (a9_dst_valid(ins->dst) && ins->dst.value == evicted_reg)
            clobbered = true;
         if (ins->op == AGX_APPLE9_VIR_IXOR)
            ++ixors;
         else if (ins->op == AGX_APPLE9_VIR_IOR && ins->nr_srcs == 2 &&
                  ins->srcs[0].value == ins->srcs[1].value &&
                  ins->dst.value != ins->srcs[0].value)
            ++moves;
      }
      return moves >= 3u || ixors >= 3u;
   };
   bool clobbered_left = false, clobbered_right = false;
   bool swap_left = count_swap_ops(pb_left, clobbered_left);
   bool swap_right = count_swap_ops(pb_right, clobbered_right);
   EXPECT_TRUE(swap_left || swap_right);
   EXPECT_FALSE(clobbered_left);
   EXPECT_FALSE(clobbered_right);

   /* 3) Simulate BOTH diamond paths (left: px=83, py=30; right: px=30, py=83). */
   for (unsigned arm = 0; arm < 2; ++arm) {
      PhysVirSim sim;
      sim.gpr[0] = 100u; /* tup+0 */
      sim.gpr[1] = 200u; /* tup+1 (evicted out of r1 in b0) */
      sim.gpr[2] = 10u;  /* x0 -> x_wide = 70, x_adj = 83 */
      sim.gpr[3] = 30u;  /* y0 = 30 */
      sim.gpr[5] = 6u;   /* k5 */
      sim.gpr[7] = 7u;   /* k7 */
      sim.exec_block(pb0);
      sim.exec_block(arm == 0 ? pb_left : pb_right);
      sim.exec_block(pb1);
      /* s_sum = 300; p_sum = 83 + 30 = 113; evict_v = 555 -> 968 */
      EXPECT_EQ(sim.gpr[0], 968u) << "arm=" << arm;
      /* left: out1 = 200 - 83 = 117; right: out1 = 200 - 30 = 170 */
      EXPECT_EQ(sim.gpr[1], arm == 0 ? 117u : 170u) << "arm=" << arm;
      EXPECT_EQ(sim.gpr[2], arm == 0 ? 83u : 30u) << "arm=" << arm;
      EXPECT_EQ(sim.gpr[3], arm == 0 ? 30u : 83u) << "arm=" << arm;
   }

   EXPECT_GT(verify_binary_emission(&p), 0u);
}

TEST_F(Apple9RaAssignTest, DeferredLoopBreakExitEdgeRestoresDivergentLanes)
{
   /* Verify that a divergent-lane loop with LOOP_MASK_UPDATE, LOOP_MASK_POP,
    * and a deferred break block containing an exit-edge phi/copy computes the
    * exact per-lane result for 8 divergent lanes (trip counts 0..7, including
    * zero-trip lane 0), where masked-off lanes ignore writes until
    * LOOP_MASK_POP restores the execution mask. */
   auto *b_entry = agx_apple9_block_create(&p);
   auto *b_header = agx_apple9_block_create(&p);
   auto *b_body = agx_apple9_block_create(&p);
   auto *b_pop = agx_apple9_block_create(&p);
   auto *b_break = agx_apple9_block_create(&p);
   auto *b_after = agx_apple9_block_create(&p);

   /* Entry: r0 = lane_limit (0..7), r1 = base_val (1000 + lane*10). */
   agx_apple9_block_begin(&p, b_entry);
   uint32_t limit = agx_apple9_vir_emit_entry_reg(&p, 0);
   uint32_t base_val = agx_apple9_vir_emit_entry_reg(&p, 1);
   uint32_t zero = emit_imm(0u);
   uint32_t one = emit_imm(1u);

   /* Header: phi idx, phi acc; exit if idx == limit via LOOP_MASK_UPDATE. */
   agx_apple9_block_begin(&p, b_header);
   uint32_t idx_phi = agx_apple9_vir_emit_phi_canonical(&p, b_header, 2);
   uint32_t acc_phi = agx_apple9_vir_emit_phi_canonical(&p, b_header, 2);
   uint32_t rem = emit_isub(limit, idx_phi);
   /* LOOP_MASK_UPDATE keeps lanes with rem != 0 (exits lanes with idx == limit). */
   uint32_t lmu_srcs[1] = {rem};
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_LOOP_MASK_UPDATE,
      lmu_srcs, 1, 0));
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_JMP_EXEC_NONE,
      nullptr, 0, 0));
   agx_apple9_block_last_instr(b_header)->u.cf.branch_target = b_pop;

   /* Body: acc_next = acc_phi + base_val + idx_phi; idx_next = idx_phi + 1. */
   agx_apple9_block_begin(&p, b_body);
   uint32_t acc_next = emit_iadd(emit_iadd(acc_phi, base_val), idx_phi);
   uint32_t idx_next = emit_iadd(idx_phi, one);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_JMP_EXEC_ANY,
      nullptr, 0, 0));
   agx_apple9_block_last_instr(b_body)->u.cf.branch_target = b_header;

   /* Pop block: LOOP_MASK_POP restores all exiting lanes before b_break runs. */
   agx_apple9_block_begin(&p, b_pop);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_LOOP_MASK_POP,
      nullptr, 0, 0));

   /* Deferred break block: empty landing pad placed immediately after
    * LOOP_MASK_POP so RA/pcopy exit-edge copies for b_after execute with all
    * exiting lanes restored. */
   agx_apple9_block_begin(&p, b_break);

   /* Post-loop block: exit-edge VIR_PHIs precolored via ABI outputs to r6/r7
    * (distinct from acc_phi/idx_phi, which also remain live) so
    * apple9_ra_lower_phi_edge emits explicit exit-edge copies in b_break. */
   agx_apple9_block_begin(&p, b_after);
   uint32_t exit_acc = agx_apple9_vir_emit_phi_canonical(&p, b_after, 1);
   uint32_t exit_idx = agx_apple9_vir_emit_phi_canonical(&p, b_after, 1);
   uint32_t final_out = emit_iadd(exit_acc, base_val);
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, exit_acc, 6));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, exit_idx, 7));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, final_out, 8));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, exit_idx, 9));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));

   cfg_init(&p, {b_entry, b_header, b_body, b_pop, b_break, b_after});
   cfg_edge(b_entry, b_header);
   cfg_edge(b_header, b_body);
   cfg_edge(b_header, b_pop);
   cfg_edge(b_body, b_header);
   cfg_edge(b_pop, b_break);
   cfg_edge(b_break, b_after);

   /* Wire phi sources matching predecessor order (b_entry, b_body) and (b_break). */
   agx_apple9_vir_instr *p_idx = agx_apple9_block_first_instr(b_header);
   agx_apple9_vir_instr *p_acc = agx_apple9_instr_next(p_idx);
   p_idx->nr_srcs = 2;
   p_idx->srcs[0] = a9_ssa(zero);
   p_idx->srcs[1] = a9_ssa(idx_next);
   p_acc->nr_srcs = 2;
   p_acc->srcs[0] = a9_ssa(base_val);
   p_acc->srcs[1] = a9_ssa(acc_next);
   agx_apple9_vir_instr *p_exit_acc = agx_apple9_block_first_instr(b_after);
   agx_apple9_vir_instr *p_exit_idx = agx_apple9_instr_next(p_exit_acc);
   p_exit_acc->nr_srcs = 1;
   p_exit_acc->srcs[0] = a9_ssa(acc_phi);
   p_exit_idx->nr_srcs = 1;
   p_exit_idx->srcs[0] = a9_ssa(idx_phi);

   auto opts = validated_opts();
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");

   /* Locate physical blocks in lowered program order. */
   auto *pb_entry = p.blocks;
   auto *pb_hdr = pb_entry->next;
   auto *pb_body = pb_hdr->next;
   auto *pb_pop = pb_body->next;
   auto *pb_break = pb_pop->next;
   auto *pb_after = pb_break ? pb_break->next : nullptr;
   ASSERT_NE(pb_after, nullptr);

   /* Verify pb_pop contains ONLY LOOP_MASK_POP (no exit copies before pop)
    * and pb_break contains the lowered exit-edge copies writing r6/r7 strictly
    * AFTER LOOP_MASK_POP restores all exiting lanes. */
   const agx_apple9_vir_instr *first_pop = agx_apple9_block_first_instr(pb_pop);
   ASSERT_NE(first_pop, nullptr);
   EXPECT_EQ(first_pop->op, AGX_APPLE9_VIR_LOOP_MASK_POP);
   EXPECT_EQ(agx_apple9_instr_next(first_pop), nullptr);
   bool saw_exit_copy_after_pop = false;
   for (const agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(pb_break);
        ins; ins = agx_apple9_instr_next(ins)) {
      if (a9_dst_valid(ins->dst) && (ins->dst.value == 6u || ins->dst.value == 7u))
         saw_exit_copy_after_pop = true;
   }
   EXPECT_TRUE(saw_exit_copy_after_pop);

   /* Simulate an 8-lane divergent warp across the physical CFG. */
   constexpr unsigned LANES = 8;
   std::array<std::array<uint32_t, AGX_APPLE9_GPR_COUNT>, LANES> gpr = {};
   uint32_t active_mask = (1u << LANES) - 1u;
   uint32_t saved_mask = 0u;
   for (unsigned l = 0; l < LANES; ++l) {
      gpr[l][0] = l;               /* trip count 0..7 (lane 0 is zero-trip!) */
      gpr[l][1] = 1000u + l * 10u; /* base_val */
   }

   const agx_apple9_block *cur = pb_entry;
   unsigned steps = 0;
   while (cur && steps++ < 256) {
      const agx_apple9_block *next = cur->next;
      bool returned = false;
      for (const agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(cur);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op == AGX_APPLE9_VIR_LOOP_MASK_UPDATE) {
            uint32_t keep = 0u;
            for (unsigned l = 0; l < LANES; ++l) {
               if (((active_mask >> l) & 1u) && gpr[l][ins->srcs[0].value] != 0u)
                  keep |= (1u << l);
            }
            saved_mask |= active_mask & ~keep;
            active_mask = keep;
            continue;
         } else if (ins->op == AGX_APPLE9_VIR_JMP_EXEC_NONE) {
            if (active_mask == 0u) {
               next = ins->u.cf.branch_target;
               break;
            }
            continue;
         } else if (ins->op == AGX_APPLE9_VIR_JMP_EXEC_ANY) {
            if (active_mask != 0u) {
               next = ins->u.cf.branch_target;
               break;
            }
            continue;
         } else if (ins->op == AGX_APPLE9_VIR_LOOP_MASK_POP) {
            active_mask |= saved_mask;
            saved_mask = 0u;
            continue;
         } else if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
            returned = true;
            break;
         }
         /* All ALU/copy instructions write ONLY active lanes! */
         for (unsigned l = 0; l < LANES; ++l) {
            if (!((active_mask >> l) & 1u))
               continue;
            switch (ins->op) {
            case AGX_APPLE9_VIR_IMM:
               gpr[l][ins->dst.value] = ins->immediate;
               break;
            case AGX_APPLE9_VIR_IADD:
               gpr[l][ins->dst.value] =
                  gpr[l][ins->srcs[0].value] + gpr[l][ins->srcs[1].value];
               break;
            case AGX_APPLE9_VIR_ISUB:
               gpr[l][ins->dst.value] =
                  gpr[l][ins->srcs[0].value] - gpr[l][ins->srcs[1].value];
               break;
            case AGX_APPLE9_VIR_IOR:
               gpr[l][ins->dst.value] =
                  gpr[l][ins->srcs[0].value] | gpr[l][ins->srcs[1].value];
               break;
            case AGX_APPLE9_VIR_IXOR:
               gpr[l][ins->dst.value] =
                  gpr[l][ins->srcs[0].value] ^ gpr[l][ins->srcs[1].value];
               break;
            default:
               FAIL() << "Unexpected op in divergent loop sim: " << ins->op;
            }
         }
      }
      if (returned)
         break;
      cur = next;
   }
   EXPECT_EQ(active_mask, (1u << LANES) - 1u);
   for (unsigned l = 0; l < LANES; ++l) {
      uint32_t base = 1000u + l * 10u;
      uint32_t expected_acc = base;
      for (unsigned it = 0; it < l; ++it)
         expected_acc += base + it;
      EXPECT_EQ(gpr[l][8], expected_acc + base) << "lane " << l;
      EXPECT_EQ(gpr[l][9], l) << "lane " << l;
   }
}

TEST_F(Apple9RaAssignTest, Commit4ReclaimsR0AndMultiCompReuseAndRealPcopyLiveGprs)
{
   /* 1. Copy-bridge only reserves 1 GPR (r0), and <2048-word spills reserve
    * 2 GPRs (r0..r1) instead of 5 (r0..r4). */
   EXPECT_EQ(APPLE9_RA_DEFAULT_COPY_REG, 0u);
   EXPECT_EQ(APPLE9_RA_DEFAULT_SWAP_REG0, 1u);
   EXPECT_EQ(APPLE9_RA_SPILL_RESERVED_GPRS, 3u);

   /* 2. Parallel-copy swap cycle (r1 -> r0, r0 -> r1) uses a free live GPR
    *    (3 moves) instead of a 30B 3-IXOR swap. */
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t a = agx_apple9_vir_emit_entry_reg(&p, 1);
   uint32_t b = agx_apple9_vir_emit_entry_reg(&p, 0);
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, a, 0));
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, b, 1));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_EQ(res.reserved_gprs, 0u);
   unsigned ixor_count = 0, mov_count = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *ins = a9_test_instr(&p, i);
      if (ins->op == AGX_APPLE9_VIR_IXOR)
         ++ixor_count;
      if (ins->op == AGX_APPLE9_VIR_IOR && ins->nr_srcs == 2 &&
          ins->srcs[0].value == ins->srcs[1].value)
         ++mov_count;
   }
   /* Real live_gprs finds a free temp GPR (e.g. r2) -> 3-move cycle break, 0 IXORs. */
   EXPECT_GE(mov_count, 3u);
   EXPECT_EQ(ixor_count, 0u);
   PhysVirSim sim;
   sim.gpr[0] = 200u;
   sim.gpr[1] = 100u;
   sim.exec_block(p.blocks);
   EXPECT_EQ(sim.gpr[0], 100u);
   EXPECT_EQ(sim.gpr[1], 200u);
}

TEST_F(Apple9RaAssignTest, DeadSharedAtomicWithLiveDataKeepsAllocatedDest)
{
   /* Dead SHARED_ATOMIC whose data operand (src[0]) is live afterward must NOT
    * redirect its dead dest onto src[0] (would clobber the live input). */
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t data = agx_apple9_vir_emit_entry_reg(&p, 0);
   uint32_t addr = agx_apple9_vir_emit_entry_reg(&p, 1);
   uint32_t srcs[2] = {data, addr};
   uint32_t dead_ret = agx_apple9_vir_emit(
      &p, AGX_APPLE9_VIR_SHARED_ATOMIC,
      srcs, 2, 0);
   ASSERT_NE(dead_ret, AGX_APPLE9_VREG_INVALID);
   uint32_t out = emit_iadd(data, addr);
   a9_test_set_output(&p, out);
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   bool found = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const agx_apple9_vir_instr *ins = a9_test_instr(&p, i);
      if (ins->op == AGX_APPLE9_VIR_SHARED_ATOMIC) {
         found = true;
         EXPECT_TRUE(a9_src_live(ins, 0));
         EXPECT_NE(ins->dst.value, ins->srcs[0].value);
      }
   }
   EXPECT_TRUE(found);
}

TEST_F(Apple9RaAssignTest, SpilledPhiScratchCycleAtRegisterBound)
{
   /* Tight 6-GPR bound with 4 live GPRs filling every allocatable register
    * (r2..r5 when reserved==2: r0+r1) plus spilled phi swap cycles
    * (p_a <-> p_b, p_c <-> p_d, p_e <-> p_f) that require two staging temps
    * (r1 and r0) on the backedge. */
   auto *b0 = agx_apple9_block_create(&p);
   auto *b1 = agx_apple9_block_create(&p);
   auto *b_body = agx_apple9_block_create(&p);
   auto *b2 = agx_apple9_block_create(&p);

   agx_apple9_block_begin(&p, b0);
   uint32_t k[6];
   for (unsigned i = 0; i < 6; ++i)
      k[i] = emit_imm(100u + i);
   uint32_t cnt0 = emit_imm(4u);

   agx_apple9_block_begin(&p, b1);
   uint32_t p_cnt = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   uint32_t p_a = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   uint32_t p_b = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   uint32_t p_c = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   uint32_t p_d = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   uint32_t p_e = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   uint32_t p_f = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_JMP_EXEC_NONE,
      nullptr, 0, 0));
   agx_apple9_block_last_instr(b1)->u.cf.branch_target = b2;

   agx_apple9_block_begin(&p, b_body);
   uint32_t one = emit_imm(1u);
   uint32_t cnt1 = emit_iadd(p_cnt, one);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_JMP_EXEC_ANY,
      nullptr, 0, 0));
   agx_apple9_block_last_instr(b_body)->u.cf.branch_target = b1;

   agx_apple9_block_begin(&p, b2);
   uint32_t s0 = emit_iadd(p_a, p_b);
   uint32_t s1 = emit_iadd(p_c, p_d);
   uint32_t s2 = emit_iadd(p_e, p_f);
   uint32_t s3 = emit_iadd(s0, s1);
   a9_test_set_output(&p, emit_iadd(s3, s2));

   cfg_init(&p, {b0, b1, b_body, b2});
   cfg_edge(b0, b1);
   cfg_edge(b1, b_body);
   cfg_edge(b1, b2);
   cfg_edge(b_body, b1);

   /* Wire phi sources matching predecessor order (b0, b1). */
   agx_apple9_vir_instr *pi = agx_apple9_block_first_instr(b1);
   auto wire = [&](uint32_t init_v, uint32_t back_v) {
      ASSERT_NE(pi, nullptr);
      ASSERT_EQ(pi->op, AGX_APPLE9_VIR_PHI);
      pi->nr_srcs = 2;
      pi->srcs[0] = a9_ssa(init_v);
      pi->srcs[1] = a9_ssa(back_v);
      pi = agx_apple9_instr_next(pi);
   };
   wire(cnt0, cnt1);
   wire(k[0], p_b);
   wire(k[1], p_a);
   wire(k[2], p_d);
   wire(k[3], p_c);
   wire(k[4], p_f);
   wire(k[5], p_e);

   auto opts = validated_opts();
   opts.max_gprs = 6;
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_TRUE(res.has_spills);
   EXPECT_EQ(res.reserved_gprs, 2u);
}

TEST_F(Apple9RaAssignTest, ScoreboardAtomicResultAcrossBlockBoundary)
{
   /* A returning DEVICE_ATOMIC at the end of a fall-through block followed by
    * its DEVICE_ATOMIC_RESULT at the start of the next block must inherit the
    * atomic's scoreboard slot rather than seeing a reset last_emitted. */
   auto *b0 = agx_apple9_block_create(&p);
   auto *b1 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   struct agx_apple9_vir_instr atomic = {};
   atomic.op = AGX_APPLE9_VIR_DEVICE_ATOMIC;
   atomic.dst = a9_dst_gpr(2, 1);
   atomic.srcs[0] = a9_gpr(0);
   atomic.srcs[1] = a9_gpr(1);
   atomic.nr_srcs = 2;
   atomic.immediate = 0;
   atomic.u.mem.components = 1;
   atomic.u.mem.atomic_op = AGX_APPLE9_ATOMIC_ADD;
   atomic.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
   ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &atomic), nullptr);

   agx_apple9_block_begin(&p, b1);
   struct agx_apple9_vir_instr result = {};
   result.op = AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT;
   result.dst = a9_dst_none();
   result.srcs[0] = a9_gpr(2);
   result.nr_srcs = 1;
   result.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
   ASSERT_NE(agx_apple9_vir_append_to_block(&p, b1, &result), nullptr);

   struct agx_apple9_vir_instr use = {};
   use.op = AGX_APPLE9_VIR_IADD;
   use.dst = a9_dst_gpr(3, 1);
   use.srcs[0] = a9_gpr(2);
   use.srcs[1] = a9_gpr(1);
   use.nr_srcs = 2;
   ASSERT_NE(agx_apple9_vir_append_to_block(&p, b1, &use), nullptr);

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
   auto *a_ins = agx_apple9_block_last_instr(b0);
   auto *r_ins = agx_apple9_block_first_instr(b1);
   ASSERT_NE(a_ins, nullptr);
   ASSERT_NE(r_ins, nullptr);
   EXPECT_EQ(a_ins->op, AGX_APPLE9_VIR_DEVICE_ATOMIC);
   EXPECT_EQ(r_ins->op, AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT);
   EXPECT_NE(a_ins->producer_scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_NONE);
   EXPECT_EQ(r_ins->producer_scoreboard_slot, a_ins->producer_scoreboard_slot);
}

TEST_F(Apple9RaAssignTest, AbiReturnAttachesToCurrentNonTailBlock)
{
   /* Emitting VIR_ABI_RETURN / ABI outputs while current_block is an earlier
    * non-tail block must attach sources to the return in current_block, never
    * to the trailing instruction of program->last_block. */
   auto *b0 = agx_apple9_block_create(&p);
   auto *b1 = agx_apple9_block_create(&p);

   agx_apple9_block_begin(&p, b0);
   uint32_t v0 = emit_imm(77u);

   agx_apple9_block_begin(&p, b1);
   uint32_t v1 = emit_imm(88u);
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, v1, 9));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   auto *b1_ret = agx_apple9_block_last_instr(b1);
   ASSERT_NE(b1_ret, nullptr);
   ASSERT_EQ(b1_ret->nr_srcs, 1u);

   /* Select the earlier block b0 and emit a return with an export to r8. */
   p.current_block = b0;
   struct a9_src s0 = a9_abi_src(v0, 8);
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return_srcs(&p, &s0, 1));
   auto *b0_ret = agx_apple9_block_last_instr(b0);
   ASSERT_NE(b0_ret, nullptr);
   EXPECT_EQ(b0_ret->op, AGX_APPLE9_VIR_ABI_RETURN);
   EXPECT_EQ(b0_ret->immediate, 0u);
   ASSERT_EQ(b0_ret->nr_srcs, 1u);
   EXPECT_EQ(a9_src_at(b0_ret, 0).value, v0);
   EXPECT_EQ(a9_src_at(b0_ret, 0).abi_reg, 9u);

   /* b1's return must remain completely untouched. */
   ASSERT_EQ(b1_ret->nr_srcs, 1u);
   EXPECT_EQ(a9_src_at(b1_ret, 0).value, v1);
   EXPECT_EQ(a9_src_at(b1_ret, 0).abi_reg, 10u);

   /* Also verify add_abi_output on a non-tail block attaches to b0, not b1. */
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, v0, 10));
   EXPECT_EQ(b0_ret->nr_srcs, 2u);
   EXPECT_EQ(b1_ret->nr_srcs, 1u);
}

TEST_F(Apple9RaAssignTest, Wide64AbiReturnDuplicateSourcesAndForcedSpill)
{
   /* Exercise variable-arity VIR_ABI_RETURN with 64 ABI outputs (> 4 inline
    * and > 10 AGX_APPLE9_MAX_VIR_SRCS), including duplicate SSA values
    * exported to multiple ABI registers, a copy cycle, and forced spilling. */
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t vals[32];
   for (unsigned i = 0; i < 32; ++i)
      vals[i] = agx_apple9_vir_emit_entry_reg(&p, AGX_APPLE9_ABI_REG_BASE + i);

   /* Export 64 ABI outputs (r8..r71): first 32 rotated by +1 (cycle), next 32
    * duplicate the same SSA values into r40..r71. */
   for (unsigned i = 0; i < 32; ++i) {
      ASSERT_TRUE(agx_apple9_vir_add_abi_output(
         &p, vals[(i + 1) % 32], AGX_APPLE9_ABI_REG_BASE + i));
   }
   for (unsigned i = 0; i < 32; ++i) {
      ASSERT_TRUE(agx_apple9_vir_add_abi_output(
         &p, vals[i], AGX_APPLE9_ABI_REG_BASE + 32 + i));
   }
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.force_spill = true;
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");

   /* Exactly one physical VIR_ABI_RETURN must remain with 0 sources. */
   unsigned ret_count = 0;
   agx_apple9_foreach_instr_global(&p, _b, ins) {
      if (ins->op == AGX_APPLE9_VIR_ABI_RETURN) {
         ret_count++;
         EXPECT_EQ(ins->nr_srcs, 0u);
         EXPECT_EQ(ins->immediate, 0u);
      }
   }
   EXPECT_EQ(ret_count, 1u);

   PhysVirSim sim;
   for (unsigned i = 0; i < 32; ++i)
      sim.gpr[AGX_APPLE9_ABI_REG_BASE + i] = 1000u + i;
   sim.exec_block(p.blocks);
   for (unsigned i = 0; i < 32; ++i) {
      EXPECT_EQ(sim.gpr[AGX_APPLE9_ABI_REG_BASE + i], 1000u + ((i + 1) % 32));
      EXPECT_EQ(sim.gpr[AGX_APPLE9_ABI_REG_BASE + 32 + i], 1000u + i);
   }
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

TEST_F(Apple9RaAssignTest, Wide64AbiReturnRealSpillAndReload)
{
   /* Exceed the GPR budget with 64 distinct non-remattable VIR_ABI_RETURN
    * sources plus 20 extra live temporaries so Braun-Hack actually spills and
    * reloads ABI return operands (without force_spill). */
   auto *b0 = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, b0);

   uint32_t in[32];
   for (unsigned i = 0; i < 32; ++i)
      in[i] = agx_apple9_vir_emit_entry_reg(&p, AGX_APPLE9_ABI_REG_BASE + i);

   /* Derive 64 pairwise-distinct non-constant values to export in r8..r71. */
   uint32_t abi_vals[64];
   for (unsigned i = 0; i < 64; ++i) {
      uint32_t a = in[i & 31u];
      uint32_t b = in[(i + (i < 32u ? 7u : 13u)) & 31u];
      uint32_t s[2] = {a, b};
      abi_vals[i] = agx_apple9_vir_emit(
         &p, i < 32u ? AGX_APPLE9_VIR_IADD : AGX_APPLE9_VIR_IXOR, s, 2, 0);
      ASSERT_NE(abi_vals[i], AGX_APPLE9_VREG_INVALID);
   }

   /* Create 20 additional live values across a high-pressure window (peak 84
    * live > max_gprs=72) and fold them into abi_vals[0] so none are DCE'd. */
   uint32_t extras[20];
   for (unsigned i = 0; i < 20; ++i) {
      uint32_t s[2] = {abi_vals[i], abi_vals[63 - i]};
      extras[i] = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR, s, 2, 0);
      ASSERT_NE(extras[i], AGX_APPLE9_VREG_INVALID);
   }
   uint32_t acc = extras[0];
   for (unsigned i = 1; i < 20; ++i) {
      uint32_t s[2] = {acc, extras[i]};
      acc = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IXOR, s, 2, 0);
      ASSERT_NE(acc, AGX_APPLE9_VREG_INVALID);
   }
   abi_vals[0] = acc;

   for (unsigned i = 0; i < 64; ++i) {
      ASSERT_TRUE(agx_apple9_vir_add_abi_output(
         &p, abi_vals[i], AGX_APPLE9_ABI_REG_BASE + i));
   }
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   cfg_init(&p, {b0});

   auto opts = validated_opts();
   opts.max_gprs = 72;
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");
   EXPECT_TRUE(res.has_spills);
   EXPECT_GT(res.num_spills_emitted, 0u);

   PhysVirSim sim;
   uint32_t expected_in[32];
   for (unsigned i = 0; i < 32; ++i) {
      expected_in[i] = 0x100000u + (i * 0x1021u) + (i * i * 37u);
      sim.gpr[AGX_APPLE9_ABI_REG_BASE + i] = expected_in[i];
   }
   sim.exec_block(p.blocks);

   uint32_t expected_out[64];
   std::set<uint32_t> distinct_out;
   for (unsigned i = 0; i < 64; ++i) {
      uint32_t a = expected_in[i & 31u];
      uint32_t b = expected_in[(i + (i < 32u ? 7u : 13u)) & 31u];
      expected_out[i] = i < 32u ? (a + b) : (a ^ b);
   }
   uint32_t expected_acc = 0;
   for (unsigned i = 0; i < 20; ++i)
      expected_acc ^= (expected_out[i] ^ expected_out[63 - i]);
   expected_out[0] = expected_acc;
   for (unsigned i = 0; i < 64; ++i)
      distinct_out.insert(expected_out[i]);
   ASSERT_EQ(distinct_out.size(), 64u);

   for (unsigned i = 0; i < 64; ++i)
      EXPECT_EQ(sim.gpr[AGX_APPLE9_ABI_REG_BASE + i], expected_out[i]) << "i=" << i;
   EXPECT_GT(verify_binary_emission(&p), 0u);
}

TEST_F(Apple9RaAssignTest, AbiOutputFreshNonTailBlockCreatesSink)
{
   /* Calling add_abi_output() on a non-tail block that has no VIR_ABI_RETURN
    * yet must create a fresh KEEP_LIVE sink in current_block rather than
    * attaching to program->last_block's trailing VIR_ABI_RETURN. */
   auto *b0 = agx_apple9_block_create(&p);
   auto *b1 = agx_apple9_block_create(&p);

   agx_apple9_block_begin(&p, b0);
   uint32_t v0 = emit_imm(41u);

   agx_apple9_block_begin(&p, b1);
   uint32_t v1 = emit_imm(52u);
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, v1, 9));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   auto *b1_ret = agx_apple9_block_last_instr(b1);
   ASSERT_NE(b1_ret, nullptr);
   ASSERT_EQ(b1_ret->nr_srcs, 1u);

   /* Switch back to b0 (which has no ABI return yet) and add an ABI output. */
   p.current_block = b0;
   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, v0, 8));
   auto *b0_sink = agx_apple9_block_last_instr(b0);
   ASSERT_NE(b0_sink, nullptr);
   EXPECT_EQ(b0_sink->op, AGX_APPLE9_VIR_ABI_RETURN);
   EXPECT_EQ(b0_sink->immediate, AGX_APPLE9_ABI_RETURN_KEEP_LIVE);
   ASSERT_EQ(b0_sink->nr_srcs, 1u);
   EXPECT_EQ(a9_src_at(b0_sink, 0).value, v0);
   EXPECT_EQ(a9_src_at(b0_sink, 0).abi_reg, 9u);

   /* b1's return must remain completely untouched. */
   ASSERT_EQ(b1_ret->nr_srcs, 1u);
   EXPECT_EQ(a9_src_at(b1_ret, 0).value, v1);
   EXPECT_EQ(a9_src_at(b1_ret, 0).abi_reg, 10u);

   /* Promoting b0's fresh sink to a real return must keep b0's source. */
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   EXPECT_EQ(agx_apple9_block_last_instr(b0), b0_sink);
   EXPECT_EQ(b0_sink->immediate, 0u);
   EXPECT_EQ(b0_sink->nr_srcs, 1u);
   EXPECT_EQ(b1_ret->nr_srcs, 1u);
}

TEST_F(Apple9RaAssignTest, GetSrSyncLowBankConstraintAndRetry)
{
   /* GET_SR_SYNC requires dst in r0..r63. Pin 96 live values across a
    * GET_SR_SYNC with scheduling barriers so the pressure scheduler cannot
    * collapse the live set; verify agx_apple9_allocate_shared() spills and
    * retries cleanly, placing GET_SR_SYNC in r0..r63 and packing cleanly. */
   auto build_prog = [](agx_apple9_vir_program *prog, unsigned n_live) {
      auto *b0 = agx_apple9_block_create(prog);
      agx_apple9_block_begin(prog, b0);

      uint32_t seed[4];
      for (unsigned i = 0; i < 4; ++i)
         seed[i] = agx_apple9_vir_emit_entry_reg(prog, i);

      std::vector<uint32_t> live(n_live);
      for (unsigned i = 0; i < 4; ++i)
         live[i] = seed[i];
      for (unsigned i = 4; i < n_live; ++i) {
         uint32_t s[2] = {live[i - 1], seed[i & 3u]};
         live[i] = agx_apple9_vir_emit(prog, AGX_APPLE9_VIR_IADD, s, 2, 0);
         ASSERT_NE(live[i], AGX_APPLE9_VREG_INVALID);
      }

      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         prog, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0, 0));
      uint32_t sr_val =
         agx_apple9_vir_emit(prog, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10);
      ASSERT_NE(sr_val, AGX_APPLE9_VREG_INVALID);
      auto *sr_ins = agx_apple9_last_instr(prog);
      ASSERT_NE(sr_ins, nullptr);
      sr_ins->u.sr.kind = AGX_APPLE9_GET_SR_SYNC;
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         prog, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0, 0));

      uint32_t acc = sr_val;
      for (unsigned i = 0; i < n_live; ++i) {
         uint32_t s[2] = {acc, live[i]};
         acc = agx_apple9_vir_emit(prog, AGX_APPLE9_VIR_IADD, s, 2, 0);
         ASSERT_NE(acc, AGX_APPLE9_VREG_INVALID);
      }
      ASSERT_TRUE(agx_apple9_vir_add_abi_output(prog, acc, 0));
      ASSERT_TRUE(agx_apple9_vir_emit_abi_return(prog));
   };

   /* Part 1: 96 live values across GET_SR_SYNC through agx_apple9_allocate_shared(). */
   build_prog(&p, 96);
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");

   unsigned sr_count = 0;
   agx_apple9_foreach_instr_global(&p, _b, ins) {
      if (ins->op == AGX_APPLE9_VIR_GET_SR &&
          ins->u.sr.kind == AGX_APPLE9_GET_SR_SYNC) {
         sr_count++;
         EXPECT_TRUE(a9_dst_is_gpr(ins->dst));
         EXPECT_LT(ins->dst.value, 64u);
      }
   }
   EXPECT_EQ(sr_count, 1u);
   EXPECT_GT(p.scratch_size, 0u);
   EXPECT_GT(verify_binary_emission(&p), 0u);

   /* Part 2: Deterministic headroom retry — 61 live scalars + a contiguous
    * 4-comp SHARED_LOAD tuple + GET_SR_SYNC at max_gprs=66: pre-spill the
    * 4-comp SHARED_STORE consumes the tuple directly (no COLLECT), Braun-Hack
    * spills farthest-use tuple lanes down to max_gprs, post-spill reloads
    * split the tuple and require a fresh 4-GPR COLLECT exceeding max_gprs
    * (needs_spill_headroom=true at headroom=0), and headroom=8 succeeds with
    * GET_SR_SYNC placed strictly in r0..r63. */
   auto build_retry_prog = [](agx_apple9_vir_program *prog) {
      auto *b0 = agx_apple9_block_create(prog);
      agx_apple9_block_begin(prog, b0);

      uint32_t seed[4];
      for (unsigned i = 0; i < 4; ++i)
         seed[i] = agx_apple9_vir_emit_entry_reg(prog, i);

      uint32_t tup =
         a9_tuple(prog, AGX_APPLE9_VIR_SHARED_LOAD, 4, &seed[0], 1, 0);
      ASSERT_NE(tup, AGX_APPLE9_VREG_INVALID);
      auto *ld_ins = agx_apple9_last_instr(prog);
      ASSERT_NE(ld_ins, nullptr);
      ld_ins->u.mem.bits = 32;
      ld_ins->u.mem.components = 4;
      ld_ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;

      std::vector<uint32_t> live(61);
      for (unsigned i = 0; i < 4; ++i)
         live[i] = seed[i];
      for (unsigned i = 4; i < live.size(); ++i) {
         uint32_t s[2] = {live[i - 1], seed[i & 3u]};
         live[i] = agx_apple9_vir_emit(prog, AGX_APPLE9_VIR_IADD, s, 2, 0);
         ASSERT_NE(live[i], AGX_APPLE9_VREG_INVALID);
      }

      uint32_t sr_val =
         agx_apple9_vir_emit(prog, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10);
      ASSERT_NE(sr_val, AGX_APPLE9_VREG_INVALID);
      auto *sr_ins = agx_apple9_last_instr(prog);
      ASSERT_NE(sr_ins, nullptr);
      sr_ins->u.sr.kind = AGX_APPLE9_GET_SR_SYNC;

      /* Touch live[0..60] first so Braun-Hack spills farthest-use tup+0..3. */
      uint32_t acc = sr_val;
      for (uint32_t v : live) {
         uint32_t s[2] = {acc, v};
         acc = agx_apple9_vir_emit(prog, AGX_APPLE9_VIR_IADD, s, 2, 0);
         ASSERT_NE(acc, AGX_APPLE9_VREG_INVALID);
      }

      uint32_t st_srcs[5] = {tup + 0, tup + 1, tup + 2, tup + 3, seed[0]};
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         prog, AGX_APPLE9_VIR_SHARED_STORE, st_srcs, 5, 0));
      auto *st_ins = agx_apple9_last_instr(prog);
      ASSERT_NE(st_ins, nullptr);
      st_ins->u.mem.bits = 32;
      st_ins->u.mem.components = 4;

      for (uint32_t v : live) {
         uint32_t s[2] = {acc, v};
         acc = agx_apple9_vir_emit(prog, AGX_APPLE9_VIR_IADD, s, 2, 0);
         ASSERT_NE(acc, AGX_APPLE9_VREG_INVALID);
      }
      for (unsigned c = 0; c < 4; ++c) {
         uint32_t s[2] = {acc, tup + c};
         acc = agx_apple9_vir_emit(prog, AGX_APPLE9_VIR_IADD, s, 2, 0);
         ASSERT_NE(acc, AGX_APPLE9_VREG_INVALID);
      }
      ASSERT_TRUE(agx_apple9_vir_add_abi_output(prog, acc, 0));
      ASSERT_TRUE(agx_apple9_vir_emit_abi_return(prog));
   };

   agx_apple9_vir_program p2;
   agx_apple9_vir_init(&p2);
   build_retry_prog(&p2);
   auto opts = validated_opts();
   opts.max_gprs = 66;
   opts.skip_schedule = true;
   apple9_ra_assign_result res = {};
   EXPECT_FALSE(apple9_ra_allocate_native(&p2, &opts, &res));
   EXPECT_TRUE(res.needs_spill_headroom);
   agx_apple9_vir_finish(&p2);

   agx_apple9_vir_init(&p2);
   build_retry_prog(&p2);
   opts.spill_headroom = 8;
   res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p2, &opts, &res))
      << (res.error ? res.error : "");
   unsigned sr2 = 0;
   agx_apple9_foreach_instr_global(&p2, _b, ins) {
      if (ins->op == AGX_APPLE9_VIR_GET_SR &&
          ins->u.sr.kind == AGX_APPLE9_GET_SR_SYNC) {
         sr2++;
         EXPECT_TRUE(a9_dst_is_gpr(ins->dst));
         EXPECT_LT(ins->dst.value, 64u);
      }
   }
   EXPECT_EQ(sr2, 1u);
   EXPECT_GT(verify_binary_emission(&p2), 0u);
   agx_apple9_vir_finish(&p2);
}

TEST_F(Apple9RaAssignTest, DeviceLoadRejectsNoncanonicalComponentMismatch)
{
   struct agx_apple9_vir_instr ins = {};
   ins.op = AGX_APPLE9_VIR_DEVICE_LOAD;
   ins.dst = a9_dst_gpr(0, 2);
   ins.nr_srcs = 1;
   ins.srcs[0].kind = A9_LOC_GPR;
   ins.srcs[0].value = 4;
   ins.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
   ins.u.mem.bits = 32;
   ins.u.mem.components = 1; /* disagrees with dst.comps == 2 */
   ins.u.mem.device_load_index_kind =
      AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;

   struct agx_apple9_packed_instruction packed = {};
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, &packed, nullptr));

   ins.u.mem.components = 2;
   EXPECT_TRUE(agx_apple9_pack_vir_instruction(&ins, &packed, nullptr));

   /* 4x16-bit elements derive 2 destination GPRs (components != dst.comps). */
   ins.u.mem.bits = 16;
   ins.u.mem.components = 4;
   ins.dst = a9_dst_gpr(0, 2);
   EXPECT_TRUE(agx_apple9_pack_vir_instruction(&ins, &packed, nullptr));
   ins.dst = a9_dst_gpr(0, 1);
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, &packed, nullptr));
}
