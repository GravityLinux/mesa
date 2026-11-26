/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <vector>

#include "compiler/nir/nir.h"
extern "C" {
#include "agx_apple9_ir_priv.h"
}
#include "apple9_ra_assign.h"
#include "apple9_ra_pcopy.h"
#include "apple9_ra_sched.h"

namespace {

static uint32_t
emit_imm(agx_apple9_vir_program *p, uint32_t val,
         enum agx_apple9_encoding enc = AGX_APPLE9_ENC_MOV_IMM32)
{
   return agx_apple9_vir_emit(p, AGX_APPLE9_VIR_IMM, enc, nullptr, 0, val);
}

static uint32_t
emit_iadd(agx_apple9_vir_program *p, uint32_t a, uint32_t b)
{
   const uint32_t srcs[2] = {a, b};
   return agx_apple9_vir_emit(p, AGX_APPLE9_VIR_IADD,
                              AGX_APPLE9_ENC_INT_ADD_EXTENDED, srcs, 2, 0);
}

static uint32_t
emit_dev_load(agx_apple9_vir_program *p, unsigned binding, uint32_t idx,
              unsigned components = 1)
{
   const agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .flags = 0,
      .raw_token = AGX_APPLE9_DEVICE_LOAD_TOKEN_1100,
   };
   if (components == 1)
      return agx_apple9_vir_emit_device_load(p, binding, idx, &contract);
   return agx_apple9_vir_emit_device_load_vector(p, binding, idx, components,
                                                 &contract);
}

static bool
emit_dev_store(agx_apple9_vir_program *p, unsigned binding, uint32_t idx,
               uint32_t val)
{
   return agx_apple9_vir_emit_device_store(p, binding, idx, &val, 1, 32);
}

static unsigned
instr_pos_in_block(const agx_apple9_block *blk,
                   const agx_apple9_vir_instr *needle)
{
   unsigned pos = 0;
   for (agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk); I;
        I = agx_apple9_instr_next(I), ++pos) {
      if (I == needle)
         return pos;
   }
   return UINT_MAX;
}

static bool
block_contains(const agx_apple9_block *blk, const agx_apple9_vir_instr *needle)
{
   return instr_pos_in_block(blk, needle) != UINT_MAX;
}

static void
verify_ssa_def_before_use_in_block(const agx_apple9_vir_program *p,
                                   const agx_apple9_block *blk)
{
   std::vector<unsigned> def_pos(p->value_count, UINT_MAX);
   unsigned pos = 0;
   for (agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk); I;
        I = agx_apple9_instr_next(I), ++pos) {
      if (I->dest != AGX_APPLE9_VREG_INVALID) {
         for (unsigned c = 0; c < I->dest_components; ++c) {
            if (I->dest + c < p->value_count)
               def_pos[I->dest + c] = pos;
         }
      }
   }

   pos = 0;
   for (agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk); I;
        I = agx_apple9_instr_next(I), ++pos) {
      if (I->op == AGX_APPLE9_VIR_PHI)
         continue;
      const unsigned nr_srcs = agx_apple9_vir_nr_srcs(I);
      for (unsigned s = 0; s < nr_srcs; ++s) {
         uint32_t v = agx_apple9_vir_src(I, s);
         if (v < p->value_count && def_pos[v] != UINT_MAX) {
            EXPECT_LT(def_pos[v], pos);
         }
      }
   }
}

} /* namespace */

/* =========================================================================
 * 1. Native VIR Partial DCE Tests
 * ========================================================================= */

TEST(Apple9RaDce, EliminatesDeadPureAluChain)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   uint32_t idx = agx_apple9_vir_input(&p, 0);
   uint32_t live_a = emit_imm(&p, 10);
   uint32_t live_b = emit_imm(&p, 20);
   uint32_t live_sum = emit_iadd(&p, live_a, live_b);

   /* Dead pure chain that feeds nothing. */
   uint32_t dead_a = emit_imm(&p, 100);
   uint32_t dead_b = emit_imm(&p, 200);
   uint32_t dead_sum = emit_iadd(&p, dead_a, dead_b);
   uint32_t dead_sum2 = emit_iadd(&p, dead_sum, live_a);
   (void)dead_sum2;

   ASSERT_TRUE(emit_dev_store(&p, 0, idx, live_sum));
   ASSERT_EQ(p.instruction_count, 8u);

   ASSERT_TRUE(apple9_ra_dce(&p));
   /* Only live_a, live_b, live_sum, and store remain. */
   EXPECT_EQ(p.instruction_count, 4u);
   EXPECT_EQ(p.instructions[0]->dest, live_a);
   EXPECT_EQ(p.instructions[1]->dest, live_b);
   EXPECT_EQ(p.instructions[2]->dest, live_sum);
   EXPECT_EQ(p.instructions[3]->op, AGX_APPLE9_VIR_DEVICE_STORE);

   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaDce, PreservesPublicationHandoffAndDest)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   uint32_t src = emit_imm(&p, 42);
   uint32_t handoff_val = emit_iadd(&p, src, src);
   agx_apple9_vir_instr *handoff = p.instructions[p.instruction_count - 1];
   handoff->publication_handoff = true;

   /* Dead ordinary ALU beside it must still be removed. */
   uint32_t dead_val = emit_imm(&p, 99);
   (void)dead_val;

   ASSERT_EQ(p.instruction_count, 3u);
   ASSERT_TRUE(apple9_ra_dce(&p));

   EXPECT_EQ(p.instruction_count, 2u);
   EXPECT_TRUE(block_contains(b0, handoff));
   EXPECT_EQ(handoff->dead_dest_mask, 0u);
   EXPECT_EQ(p.instructions[0]->dest, src);
   EXPECT_EQ(p.instructions[1]->dest, handoff_val);

   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaDce, MarksPartialMultiDestDeadDestMask)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   uint32_t idx = agx_apple9_vir_input(&p, 0);

   /* Case A: COLLECT + SPLIT where only lanes 0 and 2 of SPLIT are live. */
   uint32_t c0 = emit_imm(&p, 1);
   uint32_t c1 = emit_imm(&p, 2);
   uint32_t c2 = emit_imm(&p, 3);
   uint32_t c3 = emit_imm(&p, 4);
   const uint32_t elems[4] = {c0, c1, c2, c3};
   uint32_t tup = agx_apple9_vir_emit_collect(&p, elems, 4);
   agx_apple9_vir_instr *collect_ins = p.instructions[p.instruction_count - 1];
   uint32_t split = agx_apple9_vir_emit_split(&p, tup, 4);
   agx_apple9_vir_instr *split_ins = p.instructions[p.instruction_count - 1];

   uint32_t sum_split = emit_iadd(&p, split + 0, split + 2);
   ASSERT_TRUE(emit_dev_store(&p, 0, idx, sum_split));

   /* Case B: Vector DEVICE_LOAD where only lane 1 is read directly. */
   uint32_t vload = emit_dev_load(&p, 1, idx, 4);
   agx_apple9_vir_instr *vload_ins = p.instructions[p.instruction_count - 1];
   ASSERT_TRUE(emit_dev_store(&p, 2, idx, vload + 1));

   /* Case C: Completely dead COLLECT + SPLIT (must both be eliminated). */
   uint32_t d0 = emit_imm(&p, 7);
   uint32_t d1 = emit_imm(&p, 8);
   const uint32_t delems[2] = {d0, d1};
   uint32_t dtup = agx_apple9_vir_emit_collect(&p, delems, 2);
   agx_apple9_vir_instr *dcollect_ins = p.instructions[p.instruction_count - 1];
   uint32_t dsplit = agx_apple9_vir_emit_split(&p, dtup, 2);
   agx_apple9_vir_instr *dsplit_ins = p.instructions[p.instruction_count - 1];
   (void)dsplit;

   ASSERT_TRUE(apple9_ra_dce(&p));

   EXPECT_TRUE(block_contains(b0, collect_ins));
   EXPECT_EQ(collect_ins->dead_dest_mask, 0u);
   EXPECT_TRUE(block_contains(b0, split_ins));
   EXPECT_EQ(split_ins->dead_dest_mask, (uint8_t)((1u << 1) | (1u << 3)));

   EXPECT_TRUE(block_contains(b0, vload_ins));
   EXPECT_EQ(vload_ins->dead_dest_mask,
             (uint8_t)((1u << 0) | (1u << 2) | (1u << 3)));

   EXPECT_FALSE(block_contains(b0, dcollect_ins));
   EXPECT_FALSE(block_contains(b0, dsplit_ins));

   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaDce, PreservesSideEffectsAtomicsVolatileAndControlFlow)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   uint32_t idx = agx_apple9_vir_input(&p, 0);
   uint32_t data = emit_imm(&p, 5);

   /* Volatile load with unused result must stay live and mark dest dead. */
   uint32_t vload = emit_dev_load(&p, 0, idx, 1);
   agx_apple9_vir_instr *vload_ins = p.instructions[p.instruction_count - 1];
   vload_ins->memory_volatile = true;
   (void)vload;

   /* Returning DEVICE_ATOMIC whose result is never consumed by shader code. */
   uint32_t atom_res = AGX_APPLE9_VREG_INVALID;
   ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
      &p, 0, idx, &data, 1, AGX_APPLE9_ATOMIC_ADD, false, &atom_res));
   agx_apple9_vir_instr *atom_ins = p.instructions[p.instruction_count - 2];
   agx_apple9_vir_instr *atom_rec = p.instructions[p.instruction_count - 1];
   ASSERT_EQ(atom_ins->op, AGX_APPLE9_VIR_DEVICE_ATOMIC);
   ASSERT_EQ(atom_rec->op, AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT);

   /* Barrier + HALT. */
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, AGX_APPLE9_ENC_WORKGROUP_BARRIER,
      nullptr, 0, 0));
   agx_apple9_vir_instr *barrier = p.instructions[p.instruction_count - 1];

   /* Live-out value must survive DCE. */
   uint32_t out_val = emit_imm(&p, 123);
   ASSERT_TRUE(agx_apple9_vir_add_live_out(&p, out_val));

   /* Dead pure op must disappear. */
   uint32_t dead = emit_imm(&p, 999);
   (void)dead;

   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_HALT, AGX_APPLE9_ENC_HALT, nullptr, 0, 0));
   agx_apple9_vir_instr *halt = p.instructions[p.instruction_count - 1];

   ASSERT_TRUE(apple9_ra_dce(&p));

   EXPECT_TRUE(block_contains(b0, vload_ins));
   EXPECT_EQ(vload_ins->dead_dest_mask, 1u);
   EXPECT_TRUE(block_contains(b0, atom_ins));
   EXPECT_EQ(atom_ins->dead_dest_mask, 1u);
   EXPECT_TRUE(block_contains(b0, atom_rec));
   EXPECT_TRUE(block_contains(b0, barrier));
   EXPECT_TRUE(block_contains(b0, halt));
   EXPECT_EQ(p.instruction_count, 7u); /* data, vload, atom, atom_rec, barrier, out_val, halt */

   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaDce, EliminatesDeadLoopPhiCycleAndKeepsLivePhi)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   nir_block n0 = {}, n1 = {}, n2 = {};
   n0.successors[0] = &n1;
   n1.successors[0] = &n1;
   n1.successors[1] = &n2;

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   agx_apple9_block *b1 = agx_apple9_block_create(&p);
   agx_apple9_block *b2 = agx_apple9_block_create(&p);
   ASSERT_TRUE(b0 && b1 && b2);
   b0->nir = &n0;
   b1->nir = &n1;
   b2->nir = &n2;

   agx_apple9_block_begin(&p, b0);
   uint32_t idx = agx_apple9_vir_input(&p, 0);
   uint32_t live_init = emit_imm(&p, 1);
   uint32_t dead_init = emit_imm(&p, 2);

   agx_apple9_block_begin(&p, b1);
   uint32_t live_phi = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   agx_apple9_vir_instr *live_phi_ins = p.instructions[p.instruction_count - 1];
   uint32_t dead_phi = agx_apple9_vir_emit_phi_canonical(&p, b1, 2);
   agx_apple9_vir_instr *dead_phi_ins = p.instructions[p.instruction_count - 1];
   uint32_t live_next = emit_iadd(&p, live_phi, live_init);
   uint32_t dead_next = emit_iadd(&p, dead_phi, dead_init);
   agx_apple9_vir_instr *dead_next_ins = p.instructions[p.instruction_count - 1];

   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));
   unsigned p0 = agx_apple9_block_pred_index(b1, b0);
   unsigned p1 = agx_apple9_block_pred_index(b1, b1);
   ASSERT_NE(p0, UINT_MAX);
   ASSERT_NE(p1, UINT_MAX);
   *agx_apple9_vir_src_ptr(live_phi_ins, p0) = live_init;
   *agx_apple9_vir_src_ptr(live_phi_ins, p1) = live_next;
   *agx_apple9_vir_src_ptr(dead_phi_ins, p0) = dead_init;
   *agx_apple9_vir_src_ptr(dead_phi_ins, p1) = dead_next;

   agx_apple9_block_begin(&p, b2);
   ASSERT_TRUE(emit_dev_store(&p, 0, idx, live_next));

   ASSERT_TRUE(apple9_ra_dce(&p));

   EXPECT_TRUE(block_contains(b1, live_phi_ins));
   EXPECT_FALSE(block_contains(b1, dead_phi_ins));
   EXPECT_FALSE(block_contains(b1, dead_next_ins));

   agx_apple9_vir_finish(&p);
}

/* =========================================================================
 * 2. Native VIR Sparse-Bitset CFG Liveness Tests
 * ========================================================================= */

TEST(Apple9RaLiveness, DiamondCfgCanonicalPhiKillMaskAnd32BitUnits)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   nir_block n0 = {}, n1 = {}, n2 = {}, n3 = {};
   n0.successors[0] = &n1;
   n0.successors[1] = &n2;
   n1.successors[0] = &n3;
   n2.successors[0] = &n3;

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   agx_apple9_block *b1 = agx_apple9_block_create(&p);
   agx_apple9_block *b2 = agx_apple9_block_create(&p);
   agx_apple9_block *b3 = agx_apple9_block_create(&p);
   ASSERT_TRUE(b0 && b1 && b2 && b3);
   b0->nir = &n0;
   b1->nir = &n1;
   b2->nir = &n2;
   b3->nir = &n3;

   agx_apple9_block_begin(&p, b0);
   uint32_t idx = agx_apple9_vir_input(&p, 0);
   uint32_t v0 = emit_imm(&p, 11);
   uint32_t v1 = emit_imm(&p, 22);

   agx_apple9_block_begin(&p, b1);
   /* Duplicate operand IADD(v0, v0): both src bits must be killed. */
   uint32_t left_val = emit_iadd(&p, v0, v0);
   agx_apple9_vir_instr *left_add = p.instructions[p.instruction_count - 1];

   agx_apple9_block_begin(&p, b2);
   uint32_t right_val = emit_iadd(&p, v1, v1);
   agx_apple9_vir_instr *right_add = p.instructions[p.instruction_count - 1];

   agx_apple9_block_begin(&p, b3);
   uint32_t merged = agx_apple9_vir_emit_phi_canonical(&p, b3, 2);
   agx_apple9_vir_instr *phi = p.instructions[p.instruction_count - 1];
   ASSERT_TRUE(emit_dev_store(&p, 0, idx, merged));
   agx_apple9_vir_instr *store = p.instructions[p.instruction_count - 1];

   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));
   unsigned p_left = agx_apple9_block_pred_index(b3, b1);
   unsigned p_right = agx_apple9_block_pred_index(b3, b2);
   ASSERT_NE(p_left, UINT_MAX);
   ASSERT_NE(p_right, UINT_MAX);
   *agx_apple9_vir_src_ptr(phi, p_left) = left_val;
   *agx_apple9_vir_src_ptr(phi, p_right) = right_val;

   apple9_ra_liveness_info live;
   ASSERT_TRUE(apple9_ra_liveness(&p, &live));
   EXPECT_EQ(live.num_cfg_blocks, 4u);

   /* Entry block: idx, v0, v1 live out (3 32-bit GPRs, NOT 6 half-regs). */
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[b0->cfg_index], idx));
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[b0->cfg_index], v0));
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[b0->cfg_index], v1));
   EXPECT_EQ(u_sparse_bitset_count(&live.live_out[b0->cfg_index]), 3u);

   /* Left block: needs v0 + idx in, left_val + idx out; v1 NOT live here. */
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_in[b1->cfg_index], v0));
   EXPECT_FALSE(u_sparse_bitset_test(&live.live_in[b1->cfg_index], v1));
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[b1->cfg_index], left_val));
   EXPECT_FALSE(u_sparse_bitset_test(&live.live_out[b1->cfg_index], right_val));

   /* Right block: needs v1 + idx in, right_val + idx out; v0 NOT live here. */
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_in[b2->cfg_index], v1));
   EXPECT_FALSE(u_sparse_bitset_test(&live.live_in[b2->cfg_index], v0));
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[b2->cfg_index], right_val));
   EXPECT_FALSE(u_sparse_bitset_test(&live.live_out[b2->cfg_index], left_val));

   /* Merge block: merged + idx live in; empty live out. */
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_in[b3->cfg_index], merged));
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_in[b3->cfg_index], idx));
   EXPECT_EQ(u_sparse_bitset_count(&live.live_out[b3->cfg_index]), 0u);

   /* Kill masks: duplicate operand v0 kills both bits (0x3). */
   EXPECT_EQ(left_add->kill_mask, 0x3u);
   EXPECT_EQ(right_add->kill_mask, 0x3u);
   EXPECT_EQ(phi->kill_mask, 0u);
   EXPECT_EQ(store->kill_mask, 0x3u);

   /* Global peak GPRs = 3 (idx, v0, v1 at b0 exit). */
   EXPECT_EQ(live.block_peak_gprs[b0->cfg_index], 3u);
   EXPECT_EQ(live.peak_live_gprs, 3u);
   EXPECT_EQ(p.peak_live_gprs, 3u);

   apple9_ra_liveness_finish(&live);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaLiveness, LoopBackedgeKillMaskAndParallelPhiSwap)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   nir_block n_entry = {}, n_hdr = {}, n_latch = {}, n_exit = {};
   n_entry.successors[0] = &n_hdr;
   n_hdr.successors[0] = &n_latch;
   n_hdr.successors[1] = &n_exit;
   n_latch.successors[0] = &n_hdr;

   agx_apple9_block *entry = agx_apple9_block_create(&p);
   agx_apple9_block *hdr = agx_apple9_block_create(&p);
   agx_apple9_block *latch = agx_apple9_block_create(&p);
   agx_apple9_block *exit_b = agx_apple9_block_create(&p);
   ASSERT_TRUE(entry && hdr && latch && exit_b);
   entry->nir = &n_entry;
   hdr->nir = &n_hdr;
   latch->nir = &n_latch;
   exit_b->nir = &n_exit;

   agx_apple9_block_begin(&p, entry);
   uint32_t idx = agx_apple9_vir_input(&p, 0);
   uint32_t inv = emit_imm(&p, 7);
   uint32_t a0 = emit_imm(&p, 1);
   uint32_t b0 = emit_imm(&p, 2);

   agx_apple9_block_begin(&p, hdr);
   uint32_t phi_a = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);
   agx_apple9_vir_instr *phi_a_ins = p.instructions[p.instruction_count - 1];
   uint32_t phi_b = agx_apple9_vir_emit_phi_canonical(&p, hdr, 2);
   agx_apple9_vir_instr *phi_b_ins = p.instructions[p.instruction_count - 1];
   /* Uses phi_a (dies if not swapped) and inv (loop-invariant -> NOT killed!). */
   uint32_t step = emit_iadd(&p, phi_a, inv);
   agx_apple9_vir_instr *step_ins = p.instructions[p.instruction_count - 1];

   agx_apple9_block_begin(&p, latch);
   /* Parallel swap across backedge: phi_a <= phi_b, phi_b <= step. */

   agx_apple9_block_begin(&p, exit_b);
   uint32_t res = emit_iadd(&p, step, phi_b);
   ASSERT_TRUE(emit_dev_store(&p, 0, idx, res));

   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));
   ASSERT_TRUE(hdr->loop_header);
   unsigned pe = agx_apple9_block_pred_index(hdr, entry);
   unsigned pl = agx_apple9_block_pred_index(hdr, latch);
   ASSERT_NE(pe, UINT_MAX);
   ASSERT_NE(pl, UINT_MAX);
   *agx_apple9_vir_src_ptr(phi_a_ins, pe) = a0;
   *agx_apple9_vir_src_ptr(phi_a_ins, pl) = phi_b;
   *agx_apple9_vir_src_ptr(phi_b_ins, pe) = b0;
   *agx_apple9_vir_src_ptr(phi_b_ins, pl) = step;

   apple9_ra_liveness_info live;
   ASSERT_TRUE(apple9_ra_liveness(&p, &live));

   /* inv is loop-invariant: must stay live out of hdr & latch, NOT killed in step_ins. */
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[hdr->cfg_index], inv));
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[latch->cfg_index], inv));
   EXPECT_TRUE(agx_apple9_vir_src_killed(step_ins, 0));  /* phi_a is killed */
   EXPECT_FALSE(agx_apple9_vir_src_killed(step_ins, 1)); /* inv stays live */

   /* Both phi_b and step must be live out of latch for the parallel phi swap. */
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[latch->cfg_index], phi_b));
   EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[latch->cfg_index], step));

   apple9_ra_liveness_finish(&live);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaLiveness, SidebandCanonicalPhiMoreThanTenPreds)
{
   constexpr unsigned kPreds = 12; /* > AGX_APPLE9_MAX_VIR_SRCS (10) */
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   /* Build a binary dispatch tree of 11 internal nodes feeding 12 leaf arms
    * that all converge into one merge block with a 12-pred sideband VIR_PHI. */
   std::vector<nir_block> n_dispatch(kPreds - 1);
   std::vector<nir_block> n_arms(kPreds);
   nir_block n_merge = {};
   for (unsigned i = 0; i < kPreds - 1; ++i) {
      n_dispatch[i] = {};
      n_dispatch[i].successors[0] = &n_arms[i];
      n_dispatch[i].successors[1] =
         (i + 1 < kPreds - 1) ? &n_dispatch[i + 1] : &n_arms[kPreds - 1];
   }
   for (unsigned i = 0; i < kPreds; ++i) {
      n_arms[i] = {};
      n_arms[i].successors[0] = &n_merge;
   }

   std::vector<agx_apple9_block *> dispatch(kPreds - 1);
   std::vector<agx_apple9_block *> arms(kPreds);
   for (unsigned i = 0; i < kPreds - 1; ++i) {
      dispatch[i] = agx_apple9_block_create(&p);
      ASSERT_NE(dispatch[i], nullptr);
      dispatch[i]->nir = &n_dispatch[i];
      agx_apple9_block_begin(&p, dispatch[i]);
   }
   uint32_t idx = agx_apple9_vir_input(&p, 0);

   std::vector<uint32_t> arm_vals(kPreds);
   for (unsigned i = 0; i < kPreds; ++i) {
      arms[i] = agx_apple9_block_create(&p);
      ASSERT_NE(arms[i], nullptr);
      arms[i]->nir = &n_arms[i];
      agx_apple9_block_begin(&p, arms[i]);
      arm_vals[i] = emit_imm(&p, 100 + i);
   }

   agx_apple9_block *merge = agx_apple9_block_create(&p);
   ASSERT_NE(merge, nullptr);
   merge->nir = &n_merge;
   agx_apple9_block_begin(&p, merge);

   uint32_t merged = agx_apple9_vir_emit_phi_canonical(&p, merge, kPreds);
   agx_apple9_vir_instr *phi = p.instructions[p.instruction_count - 1];
   ASSERT_NE(phi->phi_srcs, nullptr);
   ASSERT_EQ(agx_apple9_vir_nr_srcs(phi), kPreds);
   ASSERT_TRUE(emit_dev_store(&p, 0, idx, merged));

   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));
   ASSERT_EQ(merge->num_cfg_preds, kPreds);
   for (unsigned i = 0; i < kPreds; ++i) {
      unsigned pidx = agx_apple9_block_pred_index(merge, arms[i]);
      ASSERT_NE(pidx, UINT_MAX);
      *agx_apple9_vir_src_ptr(phi, pidx) = arm_vals[i];
   }

   apple9_ra_liveness_info live;
   ASSERT_TRUE(apple9_ra_liveness(&p, &live));

   EXPECT_TRUE(u_sparse_bitset_test(&live.live_in[merge->cfg_index], merged));
   for (unsigned i = 0; i < kPreds; ++i) {
      const unsigned b = arms[i]->cfg_index;
      EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[b], arm_vals[i]));
      EXPECT_TRUE(u_sparse_bitset_test(&live.live_out[b], idx));
      EXPECT_EQ(u_sparse_bitset_count(&live.live_out[b]), 2u);
      for (unsigned j = 0; j < kPreds; ++j) {
         if (j != i) {
            EXPECT_FALSE(u_sparse_bitset_test(&live.live_out[b], arm_vals[j]));
         }
      }
   }

   apple9_ra_liveness_finish(&live);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaLiveness, SkipsPublicationsInlineUniformsAndUnreachableBlocks)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   nir_block n_entry = {}, n_inf = {}, n_dead = {};
   n_entry.successors[0] = &n_inf;
   n_inf.successors[0] = &n_inf;
   /* Unreachable block after infinite loop, plus a synthetic !nir block. */
   n_dead.successors[0] = &n_inf;

   agx_apple9_block *entry = agx_apple9_block_create(&p);
   agx_apple9_block *inf = agx_apple9_block_create(&p);
   agx_apple9_block *synth = agx_apple9_block_create(&p);
   agx_apple9_block *dead = agx_apple9_block_create(&p);
   ASSERT_TRUE(entry && inf && synth && dead);
   entry->nir = &n_entry;
   inf->nir = &n_inf;
   synth->nir = nullptr;
   dead->nir = &n_dead;

   agx_apple9_block_begin(&p, entry);
   uint32_t gpr_x = emit_imm(&p, 1);
   /* Publication value marked via program.publication[]. */
   uint32_t pub_val = emit_imm(&p, 2);
   /* ALU instruction with inline uniform in slot 1 (only gpr_x in src[0]). */
   uint32_t add_u = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD,
                                        AGX_APPLE9_ENC_INT_ADD_EXTENDED,
                                        &gpr_x, 1, 0);
   agx_apple9_vir_instr *add_u_ins = p.instructions[p.instruction_count - 1];
   add_u_ins->alu_src_uniform_mask = 1u << 1;
   add_u_ins->alu_src_value[1] = 4;

   /* Side-effect consuming both add_u (GPR) and pub_val (publication). */
   const uint32_t pair_srcs[2] = {add_u, pub_val};
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_DEVICE_STORE, AGX_APPLE9_ENC_DEVICE_STORE,
      pair_srcs, 2, 0));
   agx_apple9_vir_instr *use_ins = p.instructions[p.instruction_count - 1];

   agx_apple9_block_begin(&p, inf);
   ASSERT_TRUE(agx_apple9_vir_emit_branch(&p, AGX_APPLE9_VIR_JMP_EXEC_ANY,
                                          AGX_APPLE9_ENC_JMP_EXEC_ANY, inf));

   agx_apple9_block_begin(&p, synth);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_LOOP_MASK_POP, AGX_APPLE9_ENC_LOOP_MASK_POP,
      nullptr, 0, 0));

   agx_apple9_block_begin(&p, dead);
   /* Uses gpr_x in an unreachable block; must NOT keep gpr_x live past entry. */
   uint32_t dead_use = emit_iadd(&p, gpr_x, gpr_x);
   agx_apple9_vir_instr *dead_ins = p.instructions[p.instruction_count - 1];
   dead_ins->kill_mask = 0x3u; /* Stale kill_mask must be cleared. */
   (void)dead_use;

   p.publication = (bool *)calloc(p.value_count, sizeof(bool));
   ASSERT_NE(p.publication, nullptr);
   p.publication_capacity = p.value_count;
   p.publication[pub_val] = true;

   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));
   EXPECT_TRUE(entry->cfg_active);
   EXPECT_TRUE(inf->cfg_active);
   EXPECT_FALSE(synth->cfg_active);
   EXPECT_FALSE(dead->cfg_active);

   apple9_ra_liveness_info live;
   ASSERT_TRUE(apple9_ra_liveness(&p, &live));

   /* pub_val is skipped everywhere: kill bit 1 is 0, peak GPRs is 1 (not 2!). */
   EXPECT_TRUE(agx_apple9_vir_src_killed(add_u_ins, 0));
   EXPECT_TRUE(agx_apple9_vir_src_killed(use_ins, 0));
   EXPECT_FALSE(agx_apple9_vir_src_killed(use_ins, 1));
   EXPECT_FALSE(u_sparse_bitset_test(&live.live_out[entry->cfg_index], gpr_x));
   EXPECT_FALSE(u_sparse_bitset_test(&live.live_in[entry->cfg_index], pub_val));
   EXPECT_EQ(live.peak_live_gprs, 1u);
   EXPECT_EQ(dead_ins->kill_mask, 0u);

   apple9_ra_liveness_finish(&live);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaLiveness, SplitTupleAccountsFullWidthAndKillMask)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   uint32_t idx = agx_apple9_vir_input(&p, 0);
   uint32_t a = emit_imm(&p, 1);
   uint32_t b = emit_imm(&p, 2);
   uint32_t c = emit_imm(&p, 3);
   const uint32_t elems[3] = {a, b, c};
   uint32_t tup = agx_apple9_vir_emit_collect(&p, elems, 3);
   uint32_t sp = agx_apple9_vir_emit_split(&p, tup, 3);
   agx_apple9_vir_instr *split_ins = p.instructions[p.instruction_count - 1];
   uint32_t sum = emit_iadd(&p, sp + 0, sp + 2);
   ASSERT_TRUE(emit_dev_store(&p, 0, idx, sum));

   apple9_ra_liveness_info live;
   ASSERT_TRUE(apple9_ra_liveness(&p, &live));

   EXPECT_TRUE(agx_apple9_vir_src_killed(split_ins, 0));
   /* idx + 3 tuple elements (a,b,c / tup[0..2]) = 4 live 32-bit GPRs. */
   EXPECT_EQ(live.peak_live_gprs, 4u);

   apple9_ra_liveness_finish(&live);
   agx_apple9_vir_finish(&p);
}

/* =========================================================================
 * 3. Native VIR Pressure / Latency / Resource DAG Scheduler Tests
 * ========================================================================= */

TEST(Apple9RaPressureSchedule, ReducesPeakGprsOnHighPressureBinaryTree)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   uint32_t idx = agx_apple9_vir_input(&p, 0);

   /* Emit all 32 leaves first (breadth-first), creating peak pressure >= 32. */
   std::vector<uint32_t> level;
   for (unsigned i = 0; i < 32; ++i)
      level.push_back(emit_imm(&p, i + 1));

   while (level.size() > 1) {
      std::vector<uint32_t> next;
      for (size_t i = 0; i < level.size(); i += 2)
         next.push_back(emit_iadd(&p, level[i], level[i + 1]));
      level = std::move(next);
   }
   ASSERT_TRUE(emit_dev_store(&p, 0, idx, level[0]));

   apple9_ra_liveness_info before;
   ASSERT_TRUE(apple9_ra_liveness(&p, &before));
   EXPECT_GE(before.peak_live_gprs, 32u);
   apple9_ra_liveness_finish(&before);

   ASSERT_TRUE(apple9_ra_pressure_schedule(&p));

   apple9_ra_liveness_info after;
   ASSERT_TRUE(apple9_ra_liveness(&p, &after));
   /* Depth-first schedule needs at most log2(32) + 1 + idx = 7 GPRs. */
   EXPECT_LE(after.peak_live_gprs, 7u);
   apple9_ra_liveness_finish(&after);

   verify_ssa_def_before_use_in_block(&p, b0);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, ReducesPeakGprsOnBatchedLoadsAndConsumers)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   uint32_t idx = agx_apple9_vir_input(&p, 0);
   uint32_t k = emit_imm(&p, 3);
   std::vector<uint32_t> loads;
   for (unsigned i = 0; i < 16; ++i)
      loads.push_back(emit_dev_load(&p, i, idx, 1));

   uint32_t acc = emit_iadd(&p, loads[0], k);
   for (unsigned i = 1; i < 16; ++i) {
      uint32_t t = emit_iadd(&p, loads[i], k);
      acc = emit_iadd(&p, acc, t);
   }
   ASSERT_TRUE(emit_dev_store(&p, 0, idx, acc));

   apple9_ra_liveness_info before;
   ASSERT_TRUE(apple9_ra_liveness(&p, &before));
   EXPECT_GE(before.peak_live_gprs, 17u);
   apple9_ra_liveness_finish(&before);

   ASSERT_TRUE(apple9_ra_pressure_schedule(&p));

   apple9_ra_liveness_info after;
   ASSERT_TRUE(apple9_ra_liveness(&p, &after));
   EXPECT_LE(after.peak_live_gprs, 5u);
   apple9_ra_liveness_finish(&after);

   verify_ssa_def_before_use_in_block(&p, b0);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, PreservesMemoryBarrierTileAtomicAndCfOrder)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   nir_block n0 = {}, n1 = {};
   n0.successors[0] = &n1;

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   agx_apple9_block *b1 = agx_apple9_block_create(&p);
   ASSERT_TRUE(b0 && b1);
   b0->nir = &n0;
   b1->nir = &n1;

   agx_apple9_block_begin(&p, b0);
   /* Pinned entry register must remain at position 0. */
   uint32_t entry_v = agx_apple9_vir_emit_entry_reg(&p, 8);
   agx_apple9_vir_instr *entry_ins = p.instructions[p.instruction_count - 1];

   uint32_t ld1 = emit_dev_load(&p, 0, entry_v, 1);
   agx_apple9_vir_instr *ld1_ins = p.instructions[p.instruction_count - 1];
   uint32_t u1 = emit_iadd(&p, ld1, entry_v);

   ASSERT_TRUE(emit_dev_store(&p, 0, entry_v, u1));
   agx_apple9_vir_instr *st1_ins = p.instructions[p.instruction_count - 1];

   uint32_t ld2 = emit_dev_load(&p, 0, entry_v, 1);
   agx_apple9_vir_instr *ld2_ins = p.instructions[p.instruction_count - 1];

   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, AGX_APPLE9_ENC_WORKGROUP_BARRIER,
      nullptr, 0, 0));
   agx_apple9_vir_instr *barrier = p.instructions[p.instruction_count - 1];

   uint32_t ld3 = emit_dev_load(&p, 0, entry_v, 1);
   agx_apple9_vir_instr *ld3_ins = p.instructions[p.instruction_count - 1];

   /* Tile access -> tile load -> tile store must remain strictly ordered. */
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_TILE_ACCESS, AGX_APPLE9_ENC_TILE_ACCESS, nullptr, 0,
      0));
   agx_apple9_vir_instr *tile_acc = p.instructions[p.instruction_count - 1];
   uint32_t tld = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_TILE_LOAD,
                                      AGX_APPLE9_ENC_TILE_LOAD, nullptr, 0, 0);
   agx_apple9_vir_instr *tile_ld = p.instructions[p.instruction_count - 1];
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_TILE_STORE, AGX_APPLE9_ENC_TILE_STORE, &tld, 1, 0));
   agx_apple9_vir_instr *tile_st = p.instructions[p.instruction_count - 1];

   /* Returning DEVICE_ATOMIC + DEVICE_ATOMIC_RESULT must remain adjacent. */
   uint32_t atom_res = AGX_APPLE9_VREG_INVALID;
   ASSERT_TRUE(agx_apple9_vir_emit_device_atomic(
      &p, 1, entry_v, &ld2, 1, AGX_APPLE9_ATOMIC_ADD, false, &atom_res));
   agx_apple9_vir_instr *atom_ins = p.instructions[p.instruction_count - 2];
   agx_apple9_vir_instr *atom_rec = p.instructions[p.instruction_count - 1];

   uint32_t final_sum = emit_iadd(&p, ld3, atom_res);
   ASSERT_TRUE(emit_dev_store(&p, 2, entry_v, final_sum));
   agx_apple9_vir_instr *final_st = p.instructions[p.instruction_count - 1];

   /* Pinned CF instruction at tail must stay last. */
   ASSERT_TRUE(agx_apple9_vir_emit_branch(&p, AGX_APPLE9_VIR_JMP_EXEC_NONE,
                                          AGX_APPLE9_ENC_JMP_EXEC_NONE, b1));
   agx_apple9_vir_instr *jmp = p.instructions[p.instruction_count - 1];

   agx_apple9_block_begin(&p, b1);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_HALT, AGX_APPLE9_ENC_HALT, nullptr, 0, 0));

   /* Schedule with generous latency slack to aggressively test all hazards. */
   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 8,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   EXPECT_EQ(instr_pos_in_block(b0, entry_ins), 0u);
   EXPECT_LT(instr_pos_in_block(b0, ld1_ins), instr_pos_in_block(b0, st1_ins));
   EXPECT_LT(instr_pos_in_block(b0, st1_ins), instr_pos_in_block(b0, ld2_ins));
   EXPECT_LT(instr_pos_in_block(b0, ld2_ins), instr_pos_in_block(b0, barrier));
   EXPECT_LT(instr_pos_in_block(b0, barrier), instr_pos_in_block(b0, ld3_ins));
   EXPECT_LT(instr_pos_in_block(b0, tile_acc), instr_pos_in_block(b0, tile_ld));
   EXPECT_LT(instr_pos_in_block(b0, tile_ld), instr_pos_in_block(b0, tile_st));
   EXPECT_EQ(instr_pos_in_block(b0, atom_ins) + 1,
             instr_pos_in_block(b0, atom_rec));
   EXPECT_LT(instr_pos_in_block(b0, final_st), instr_pos_in_block(b0, jmp));
   EXPECT_EQ(agx_apple9_block_last_instr(b0), jmp);

   verify_ssa_def_before_use_in_block(&p, b0);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, LatencyHidingRespectsPressureSlack)
{
   /* Part A: Separates a long-latency load from its consumer using independent
    * pure ALU work at zero pressure increase. */
   {
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      agx_apple9_block *b0 = agx_apple9_block_create(&p);
      ASSERT_NE(b0, nullptr);
      agx_apple9_block_begin(&p, b0);

      uint32_t idx = agx_apple9_vir_input(&p, 0);
      uint32_t ld = emit_dev_load(&p, 0, idx, 1);
      agx_apple9_vir_instr *ld_ins = p.instructions[p.instruction_count - 1];
      uint32_t use = emit_iadd(&p, ld, idx);
      agx_apple9_vir_instr *use_ins = p.instructions[p.instruction_count - 1];

      /* Independent pure chain that can fill the load latency window. */
      uint32_t x = idx;
      for (unsigned i = 0; i < 5; ++i)
         x = emit_iadd(&p, x, idx);

      uint32_t out = emit_iadd(&p, use, x);
      ASSERT_TRUE(emit_dev_store(&p, 1, idx, out));

      ASSERT_TRUE(apple9_ra_pressure_schedule(&p));
      unsigned p_ld = instr_pos_in_block(b0, ld_ins);
      unsigned p_use = instr_pos_in_block(b0, use_ins);
      EXPECT_LT(p_ld + 1, p_use);
      verify_ssa_def_before_use_in_block(&p, b0);
      agx_apple9_vir_finish(&p);
   }

   /* Part B: Two sequential load+tile_store pairs overlap iff pressure_slack > 0
    * (overlapping keeps both loads live simultaneously: +1 32-bit GPR). */
   for (unsigned slack : {0u, 2u}) {
      SCOPED_TRACE(slack);
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      agx_apple9_block *b0 = agx_apple9_block_create(&p);
      ASSERT_NE(b0, nullptr);
      agx_apple9_block_begin(&p, b0);

      uint32_t idx = agx_apple9_vir_input(&p, 0);
      ASSERT_TRUE(agx_apple9_vir_add_live_out(&p, idx));
      uint32_t l0 = emit_dev_load(&p, 0, idx, 1);
      agx_apple9_vir_instr *l0_ins = p.instructions[p.instruction_count - 1];
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_TILE_STORE, AGX_APPLE9_ENC_TILE_STORE, &l0, 1, 0));
      agx_apple9_vir_instr *u0_ins = p.instructions[p.instruction_count - 1];

      uint32_t l1 = emit_dev_load(&p, 1, idx, 1);
      agx_apple9_vir_instr *l1_ins = p.instructions[p.instruction_count - 1];
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_TILE_STORE, AGX_APPLE9_ENC_TILE_STORE, &l1, 1, 0));
      agx_apple9_vir_instr *u1_ins = p.instructions[p.instruction_count - 1];

      apple9_ra_sched_options opts = {
         .latency = true,
         .pressure_slack = slack,
         .rejected_pressure_increase = 0,
      };
      ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

      unsigned p_l0 = instr_pos_in_block(b0, l0_ins);
      unsigned p_u0 = instr_pos_in_block(b0, u0_ins);
      unsigned p_l1 = instr_pos_in_block(b0, l1_ins);
      unsigned p_u1 = instr_pos_in_block(b0, u1_ins);
      EXPECT_LT(p_l0, p_u0);
      EXPECT_LT(p_l1, p_u1);

      bool overlapped = std::max(p_l0, p_l1) < std::min(p_u0, p_u1);
      EXPECT_EQ(overlapped, slack != 0);
      if (slack == 0) {
         EXPECT_GT(opts.rejected_pressure_increase, 0u);
      }

      verify_ssa_def_before_use_in_block(&p, b0);
      agx_apple9_vir_finish(&p);
   }
}

TEST(Apple9RaPressureSchedule, RespectsLowBankR0R15ConstrainedLifetimes)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   uint32_t idx = agx_apple9_vir_input(&p, 0);

   /* Emit 18 r0..r15-constrained MOV_IMM_COMPACT values up front, exceeding the
    * 16-register low bank if all kept live simultaneously! */
   std::vector<uint32_t> low_vals;
   for (unsigned i = 0; i < 18; ++i) {
      uint32_t v = emit_imm(&p, i + 1, AGX_APPLE9_ENC_MOV_IMM_COMPACT);
      low_vals.push_back(v);
   }

   uint32_t acc = emit_iadd(&p, low_vals[0], idx);
   for (unsigned i = 1; i < 18; ++i)
      acc = emit_iadd(&p, acc, low_vals[i]);
   ASSERT_TRUE(emit_dev_store(&p, 0, idx, acc));

   apple9_ra_liveness_info before;
   ASSERT_TRUE(apple9_ra_liveness(&p, &before));
   EXPECT_GE(before.peak_live_gprs, 18u);
   apple9_ra_liveness_finish(&before);

   ASSERT_TRUE(apple9_ra_pressure_schedule(&p));

   /* Recompute peak live r0..r15 values after scheduling: must fit easily
    * inside the 16-register low bank (<= 2 live at once!). */
   std::vector<bool> is_low(p.value_count, false);
   for (uint32_t v : low_vals)
      is_low[v] = true;

   std::vector<bool> live(p.value_count, false);
   unsigned cur_low = 0, peak_low = 0;
   for (agx_apple9_vir_instr *I = agx_apple9_block_last_instr(b0); I;
        I = agx_apple9_instr_prev(I)) {
      if (I->dest != AGX_APPLE9_VREG_INVALID) {
         for (unsigned c = 0; c < I->dest_components; ++c) {
            uint32_t d = I->dest + c;
            if (d < p.value_count && live[d]) {
               live[d] = false;
               if (is_low[d])
                  --cur_low;
            }
         }
      }
      const unsigned nr_srcs = agx_apple9_vir_nr_srcs(I);
      for (unsigned s = 0; s < nr_srcs; ++s) {
         uint32_t v = agx_apple9_vir_src(I, s);
         if (v < p.value_count && !live[v]) {
            live[v] = true;
            if (is_low[v])
               ++cur_low;
         }
      }
      peak_low = std::max(peak_low, cur_low);
   }

   EXPECT_LE(peak_low, 2u);
   verify_ssa_def_before_use_in_block(&p, b0);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, LatencySlackDoesNotExceedR0R15BankCeiling)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   /* 15 live-out r0..r15 values (max_phys = 15) stay live across two
    * sequential r0..r15-constrained load+tile_store pairs. Sequential order
    * peaks at 16 r0..r15 values (legal); overlapping both loads would require
    * 17 r0..r15 values (overflowing r0..r15!). Even with pressure_slack = 4,
    * the scheduler must NOT overlap them past the 16-register r0..r15 ceiling. */
   uint32_t idx = agx_apple9_vir_input(&p, 0);
   ASSERT_TRUE(agx_apple9_vir_add_live_out(&p, idx));
   p.max_phys[idx] = 15;
   for (unsigned i = 0; i < 14; ++i) {
      uint32_t v = agx_apple9_vir_input(&p, i + 1);
      p.max_phys[v] = 15;
      ASSERT_TRUE(agx_apple9_vir_add_live_out(&p, v));
   }

   uint32_t l0 = emit_dev_load(&p, 0, idx, 1);
   p.max_phys[l0] = 15;
   agx_apple9_vir_instr *l0_ins = p.instructions[p.instruction_count - 1];
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_TILE_STORE, AGX_APPLE9_ENC_TILE_STORE, &l0, 1, 0));
   agx_apple9_vir_instr *u0_ins = p.instructions[p.instruction_count - 1];

   uint32_t l1 = emit_dev_load(&p, 1, idx, 1);
   p.max_phys[l1] = 15;
   agx_apple9_vir_instr *l1_ins = p.instructions[p.instruction_count - 1];
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_TILE_STORE, AGX_APPLE9_ENC_TILE_STORE, &l1, 1, 0));
   agx_apple9_vir_instr *u1_ins = p.instructions[p.instruction_count - 1];

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 4,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   unsigned p_l0 = instr_pos_in_block(b0, l0_ins);
   unsigned p_u0 = instr_pos_in_block(b0, u0_ins);
   unsigned p_l1 = instr_pos_in_block(b0, l1_ins);
   unsigned p_u1 = instr_pos_in_block(b0, u1_ins);
   bool overlapped = std::max(p_l0, p_l1) < std::min(p_u0, p_u1);
   EXPECT_FALSE(overlapped);

   verify_ssa_def_before_use_in_block(&p, b0);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, AutoTierSlackOverlapsLoadsWithoutDroppingTier)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   /* With auto_tier_slack = true, two independent DEVICE_LOAD + consumer pairs
    * inside a low-pressure block (well below the 52-GPR 1024-thread tier) must
    * overlap their loads instead of snapping each consumer to dist=1 behind
    * its load for a 1-GPR intra-tier pressure savings. */
   uint32_t idx = agx_apple9_vir_input(&p, 0);
   uint32_t c0 = agx_apple9_vir_input(&p, 1);

   uint32_t l0 = emit_dev_load(&p, 0, idx, 1);
   agx_apple9_vir_instr *l0_ins = p.instructions[p.instruction_count - 1];
   uint32_t u0 = emit_iadd(&p, l0, c0);
   agx_apple9_vir_instr *u0_ins = p.instructions[p.instruction_count - 1];

   uint32_t l1 = emit_dev_load(&p, 1, idx, 1);
   agx_apple9_vir_instr *l1_ins = p.instructions[p.instruction_count - 1];
   uint32_t u1 = emit_iadd(&p, l1, c0);
   agx_apple9_vir_instr *u1_ins = p.instructions[p.instruction_count - 1];

   uint32_t sum = emit_iadd(&p, u0, u1);
   ASSERT_TRUE(emit_dev_store(&p, 2, idx, sum));

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   unsigned p_l0 = instr_pos_in_block(b0, l0_ins);
   unsigned p_u0 = instr_pos_in_block(b0, u0_ins);
   unsigned p_l1 = instr_pos_in_block(b0, l1_ins);
   unsigned p_u1 = instr_pos_in_block(b0, u1_ins);
   bool overlapped = std::max(p_l0, p_l1) < std::min(p_u0, p_u1);
   EXPECT_TRUE(overlapped);

   verify_ssa_def_before_use_in_block(&p, b0);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, RematLongSpanDerivedAluDropsHighBlockPressure)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   /* Create 20 single-source integer ALU offsets derived from one base GPR,
    * use them once early, separate the second use by a 60-instruction chain of
    * unrelated live values (driving peak live GPRs well past 52), and add one
    * uniform-reading derivation that crosses a STORE_UNIFORM barrier (must NOT
    * be rematerialized past STORE_UNIFORM). */
   uint32_t base = agx_apple9_vir_input(&p, 0);
   uint32_t acc = emit_imm(&p, 1);

   std::vector<uint32_t> derived;
   for (unsigned k = 0; k < 20; ++k) {
      uint32_t v = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD,
                                       AGX_APPLE9_ENC_INT_ADD_EXTENDED, &base,
                                       1, k + 1);
      p.instructions[p.instruction_count - 1]->alu_src_immediate_mask = 1u << 1;
      p.instructions[p.instruction_count - 1]->alu_src_value[1] = k + 1;
      derived.push_back(v);
      uint32_t ld = emit_dev_load(&p, 0, v, 1);
      acc = emit_iadd(&p, acc, ld);
   }

   uint32_t unif_derived = agx_apple9_vir_emit(
      &p, AGX_APPLE9_VIR_IADD, AGX_APPLE9_ENC_INT_ADD_EXTENDED, &base, 1, 0);
   p.instructions[p.instruction_count - 1]->alu_src_uniform_mask = 1u << 1;
   p.instructions[p.instruction_count - 1]->alu_src_value[1] = 4;
   acc = emit_iadd(&p, acc, unif_derived);

   /* 40 simultaneously live values across a middle region plus a STORE_UNIFORM
    * barrier. */
   std::vector<uint32_t> mid;
   for (unsigned k = 0; k < 40; ++k) {
      uint32_t x = emit_dev_load(&p, 1, acc, 1);
      mid.push_back(x);
      acc = emit_iadd(&p, acc, x);
   }
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_STORE_UNIFORM, AGX_APPLE9_ENC_STORE_UNIFORM, &acc, 1,
      4));
   for (uint32_t x : mid)
      acc = emit_iadd(&p, acc, x);

   /* Distant reuse of all 20 derived values + the uniform-reading derivation. */
   agx_apple9_vir_instr *unif_late_use = nullptr;
   for (uint32_t v : derived) {
      uint32_t ld = emit_dev_load(&p, 2, v, 1);
      acc = emit_iadd(&p, acc, ld);
   }
   acc = emit_iadd(&p, acc, unif_derived);
   unif_late_use = p.instructions[p.instruction_count - 1];
   ASSERT_TRUE(emit_dev_store(&p, 3, base, acc));

   apple9_ra_liveness_info before_live;
   ASSERT_TRUE(apple9_ra_liveness(&p, &before_live));
   unsigned peak_before = p.peak_live_gprs;
   apple9_ra_liveness_finish(&before_live);
   ASSERT_GT(peak_before, 60u);

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   /* Peak pressure must drop substantially once the 20 long-span derivations
    * are rematerialized at the distant cluster, while the uniform-reading
    * derivation must remain the original SSA value across STORE_UNIFORM. */
   EXPECT_LE(p.peak_live_gprs + 15u, peak_before);
   EXPECT_EQ(agx_apple9_vir_src(unif_late_use, 1), unif_derived);

   verify_ssa_def_before_use_in_block(&p, b0);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, AutoTierSlackCompressesSub45TierEvenWithCallerSlack)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   /* Build a block with 37 live values plus 12 independent early DEVICE_LOADs
    * whose original order peaks at >44 GPRs (832-thread floor tier), even
    * though sinking/serializing the loads keeps the entire block at <= 40 GPRs
    * (960-thread G16G tier). Even if the caller passes a nonzero pressure_slack,
    * auto_tier_slack must compress the block into the higher real G16G tier. */
   uint32_t base = agx_apple9_vir_input(&p, 0);
   std::vector<uint32_t> keep;
   for (unsigned i = 0; i < 36; ++i) {
      uint32_t v = agx_apple9_vir_input(&p, i + 1);
      keep.push_back(v);
      ASSERT_TRUE(agx_apple9_vir_add_live_out(&p, v));
   }

   std::vector<uint32_t> loads;
   for (unsigned i = 0; i < 12; ++i)
      loads.push_back(emit_dev_load(&p, i % 4, base, 1));

   uint32_t acc = emit_iadd(&p, keep[0], loads[0]);
   for (unsigned i = 1; i < 12; ++i)
      acc = emit_iadd(&p, acc, loads[i]);
   ASSERT_TRUE(emit_dev_store(&p, 0, base, acc));

   apple9_ra_liveness_info before;
   ASSERT_TRUE(apple9_ra_liveness(&p, &before));
   ASSERT_GT(p.peak_live_gprs, 44u);
   apple9_ra_liveness_finish(&before);

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 10,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));
   EXPECT_LE(p.peak_live_gprs, 40u);

   verify_ssa_def_before_use_in_block(&p, b0);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, AutoTierSlackPreservesOverlapInFlat45To96Band)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   /* 50 live values + 4 independent DEVICE_LOADs: both 52 and 56 GPRs sit on
    * G16G's flat 45..96 GPR shelf (832 thr/core), so auto_tier_slack must NOT
    * sink loads to chase the obsolete G13 52-GPR cliff. */
   uint32_t base = agx_apple9_vir_input(&p, 0);
   std::vector<uint32_t> keep;
   for (unsigned i = 0; i < 49; ++i) {
      uint32_t v = agx_apple9_vir_input(&p, i + 1);
      keep.push_back(v);
      ASSERT_TRUE(agx_apple9_vir_add_live_out(&p, v));
   }

   agx_apple9_vir_instr *ld_ins[4];
   agx_apple9_vir_instr *use_ins[4];
   uint32_t acc = keep[0];
   for (unsigned i = 0; i < 4; ++i) {
      uint32_t ld = emit_dev_load(&p, i, base, 1);
      ld_ins[i] = p.instructions[p.instruction_count - 1];
      acc = emit_iadd(&p, acc, ld);
      use_ins[i] = p.instructions[p.instruction_count - 1];
   }
   ASSERT_TRUE(emit_dev_store(&p, 0, base, acc));

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   unsigned max_ld = 0, min_use = UINT_MAX;
   for (unsigned i = 0; i < 4; ++i) {
      max_ld = std::max(max_ld, instr_pos_in_block(b0, ld_ins[i]));
      min_use = std::min(min_use, instr_pos_in_block(b0, use_ins[i]));
   }
   EXPECT_LT(max_ld, min_use);
   EXPECT_LE(p.peak_live_gprs, 60u);

   verify_ssa_def_before_use_in_block(&p, b0);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, FivePipeDualIssueInterleavesAluImadSfu)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   uint32_t a = agx_apple9_vir_input(&p, 0);
   uint32_t b = agx_apple9_vir_input(&p, 1);
   uint32_t c = agx_apple9_vir_input(&p, 2);

   /* Emit clustered independent MAIN (FMA), IMUL (IMAD), and SFU (FRSQ) ops
    * that all feed independent live outputs. 5-pipe dual-issue scheduling must
    * interleave distinct pipes instead of keeping all ops of each pipe bunched. */
   std::vector<uint32_t> outs;
   for (unsigned i = 0; i < 4; ++i) {
      uint32_t srcs[3] = {a, b, c};
      uint32_t v = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMA,
                                       AGX_APPLE9_ENC_FLOAT3_EXTENDED, srcs, 3, 0);
      outs.push_back(v);
   }
   for (unsigned i = 0; i < 4; ++i) {
      uint32_t srcs[3] = {a, b, c};
      uint32_t v = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMAD,
                                       AGX_APPLE9_ENC_INT_MAD_EXTENDED, srcs, 3, 0);
      outs.push_back(v);
   }
   for (unsigned i = 0; i < 4; ++i) {
      uint32_t v = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FRSQ,
                                       AGX_APPLE9_ENC_FLOAT_SPECIAL, &a, 1, 0);
      outs.push_back(v);
   }
   for (uint32_t v : outs)
      ASSERT_TRUE(agx_apple9_vir_add_live_out(&p, v));

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   unsigned transitions = 0;
   enum apple9_ra_exec_pipe prev = APPLE9_RA_PIPE_NONE;
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(b0); I;
        I = agx_apple9_instr_next(I)) {
      enum apple9_ra_exec_pipe pipe = apple9_ra_exec_pipe(I);
      if (pipe == APPLE9_RA_PIPE_NONE)
         continue;
      if (prev != APPLE9_RA_PIPE_NONE && pipe != prev)
         transitions++;
      prev = pipe;
   }
   /* Original clustered order had only 2 pipe transitions (MAIN->IMUL->SFU);
    * interleaved order should switch pipes on nearly every instruction. */
   EXPECT_GE(transitions, 8u);

   verify_ssa_def_before_use_in_block(&p, b0);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, CapsInFlightDeviceLoadsAtFourWave)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   uint32_t base = agx_apple9_vir_input(&p, 0);
   uint32_t acc = agx_apple9_vir_input(&p, 1);

   /* 8 independent DEVICE_LOAD + consumer pairs in a low-pressure block:
    * scheduler should overlap loads into N=4 waves rather than bursting all 8
    * in flight simultaneously (avoiding L2 MSHR thrashing and slot sharing). */
   std::vector<uint32_t> load_vals;
   for (unsigned i = 0; i < 8; ++i) {
      uint32_t ld = emit_dev_load(&p, i % 4, base, 1);
      load_vals.push_back(ld);
      acc = emit_iadd(&p, acc, ld);
   }
   ASSERT_TRUE(emit_dev_store(&p, 0, base, acc));

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   unsigned inflight = 0, max_inflight = 0;
   std::vector<bool> pending(8, false);
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(b0); I;
        I = agx_apple9_instr_next(I)) {
      for (unsigned i = 0; i < 8; ++i) {
         if (I->dest == load_vals[i]) {
            pending[i] = true;
            inflight++;
            max_inflight = std::max(max_inflight, inflight);
         }
      }
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         for (unsigned i = 0; i < 8; ++i) {
            if (pending[i] && I->src[s] == load_vals[i]) {
               pending[i] = false;
               inflight--;
            }
         }
      }
   }
   EXPECT_GE(max_inflight, 2u);
   EXPECT_LE(max_inflight, 4u);

   verify_ssa_def_before_use_in_block(&p, b0);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, CapsMultiLoadConsumerAtFourInFlightLoads)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   ASSERT_NE(b0, nullptr);
   agx_apple9_block_begin(&p, b0);

   uint32_t base = agx_apple9_vir_input(&p, 0);
   uint32_t seed = agx_apple9_vir_input(&p, 1);

   /* Two independent 3-load FMA groups (6 DEVICE_LOADs total) emitted
    * back-to-back with their consumers, followed by independent ALU work so
    * latency scheduling is accepted. When 3 loads are already in flight,
    * opening the second 3-load FMA would jump to 6 > 4; projected load count
    * must enforce max_inflight <= 4. */
   uint32_t v[6];
   v[0] = emit_dev_load(&p, 0, base, 1);
   v[1] = emit_dev_load(&p, 1, base, 1);
   v[2] = emit_dev_load(&p, 2, base, 1);
   uint32_t s0[3] = {v[0], v[1], v[2]};
   uint32_t f0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMA,
                                     AGX_APPLE9_ENC_FLOAT3_EXTENDED, s0, 3, 0);

   v[3] = emit_dev_load(&p, 0, base, 1);
   v[4] = emit_dev_load(&p, 1, base, 1);
   v[5] = emit_dev_load(&p, 2, base, 1);
   uint32_t s1[3] = {v[3], v[4], v[5]};
   uint32_t f1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMA,
                                     AGX_APPLE9_ENC_FLOAT3_EXTENDED, s1, 3, 0);

   uint32_t alu = seed;
   for (unsigned i = 0; i < 6; ++i)
      alu = emit_iadd(&p, alu, base);

   uint32_t acc = emit_iadd(&p, f0, f1);
   acc = emit_iadd(&p, acc, alu);
   ASSERT_TRUE(emit_dev_store(&p, 0, base, acc));

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   unsigned inflight = 0, max_inflight = 0;
   bool pending[6] = {};
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(b0); I;
        I = agx_apple9_instr_next(I)) {
      for (unsigned i = 0; i < 6; ++i) {
         if (I->dest == v[i]) {
            pending[i] = true;
            inflight++;
            max_inflight = std::max(max_inflight, inflight);
         }
      }
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         for (unsigned i = 0; i < 6; ++i) {
            if (pending[i] && I->src[s] == v[i]) {
               pending[i] = false;
               inflight--;
            }
         }
      }
   }
   EXPECT_GE(max_inflight, 3u);
   EXPECT_LE(max_inflight, 4u);

   verify_ssa_def_before_use_in_block(&p, b0);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, CrossBlockRematPreservesPhiOperands)
{
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   /* Build diamond CFG: b0 -> {b1, b2} -> b3. */
   nir_block n0 = {}, n1 = {}, n2 = {}, n3 = {};
   n0.successors[0] = &n1;
   n0.successors[1] = &n2;
   n1.successors[0] = &n3;
   n2.successors[0] = &n3;

   agx_apple9_block *b0 = agx_apple9_block_create(&p);
   agx_apple9_block *b1 = agx_apple9_block_create(&p);
   agx_apple9_block *b2 = agx_apple9_block_create(&p);
   agx_apple9_block *b3 = agx_apple9_block_create(&p);
   ASSERT_TRUE(b0 && b1 && b2 && b3);
   b0->nir = &n0;
   b1->nir = &n1;
   b2->nir = &n2;
   b3->nir = &n3;

   agx_apple9_block_begin(&p, b0);
   uint32_t base = agx_apple9_vir_input(&p, 0);
   std::vector<uint32_t> carry;
   for (unsigned i = 0; i < 42; ++i)
      carry.push_back(agx_apple9_vir_input(&p, i + 1));

   /* Emit 10 derived 1-source integer offsets in b0 used only in b1, plus a
    * small compact immediate used as a VIR_PHI operand in b3 (which MUST NOT
    * be deleted or invalidated by cross-block remat). */
   std::vector<uint32_t> derived;
   for (unsigned k = 0; k < 10; ++k) {
      uint32_t v = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD,
                                       AGX_APPLE9_ENC_INT_ADD_EXTENDED, &base,
                                       1, k + 1);
      p.instructions[p.instruction_count - 1]->alu_src_immediate_mask = 1u << 1;
      p.instructions[p.instruction_count - 1]->alu_src_value[1] = k + 1;
      derived.push_back(v);
   }
   uint32_t phi_zero = emit_imm(&p, 0, AGX_APPLE9_ENC_MOV_IMM_COMPACT);

   agx_apple9_block_begin(&p, b1);
   uint32_t left = base;
   for (uint32_t v : derived)
      left = emit_iadd(&p, left, v);

   agx_apple9_block_begin(&p, b2);
   uint32_t right = emit_imm(&p, 7, AGX_APPLE9_ENC_MOV_IMM_COMPACT);

   agx_apple9_block_begin(&p, b3);
   uint32_t merged = agx_apple9_vir_emit_phi_canonical(&p, b3, 2);
   agx_apple9_vir_instr *phi = p.instructions[p.instruction_count - 1];
   uint32_t sum = emit_iadd(&p, merged, right);
   for (uint32_t v : carry)
      sum = emit_iadd(&p, sum, v);
   ASSERT_TRUE(emit_dev_store(&p, 0, base, sum));

   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));
   unsigned p1 = agx_apple9_block_pred_index(b3, b1);
   unsigned p2 = agx_apple9_block_pred_index(b3, b2);
   ASSERT_NE(p1, UINT_MAX);
   ASSERT_NE(p2, UINT_MAX);
   *agx_apple9_vir_src_ptr(phi, p1) = left;
   *agx_apple9_vir_src_ptr(phi, p2) = phi_zero;

   apple9_ra_liveness_info before;
   ASSERT_TRUE(apple9_ra_liveness(&p, &before));
   unsigned peak_before = p.peak_live_gprs;
   apple9_ra_liveness_finish(&before);
   ASSERT_GT(peak_before, 52u);

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   /* Cross-block remat must compress peak live GPRs across b0 while keeping
    * phi_zero alive and valid for the VIR_PHI in b3. */
   EXPECT_LT(p.peak_live_gprs, peak_before);
   EXPECT_EQ(agx_apple9_vir_src(phi, p2), phi_zero);
   apple9_ra_validate_error verr = {};
   EXPECT_TRUE(apple9_ra_validate_ssa(&p, &verr)) << verr.message;

   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaSched, UnifiedOperandGroupsAndLatencyTable)
{
   /* Exact G16G (T8132 @ 1470 MHz) calibrated latencies. */
   struct agx_apple9_vir_instr ins = {};
   ins.encoding = AGX_APPLE9_ENC_TEXTURE_SAMPLE;
   ins.op = AGX_APPLE9_VIR_TEXTURE_SAMPLE;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 128u);
   EXPECT_EQ(apple9_ra_exec_pipe(&ins), APPLE9_RA_PIPE_MEM);

   ins.encoding = AGX_APPLE9_ENC_DEVICE_LOAD;
   ins.op = AGX_APPLE9_VIR_DEVICE_LOAD;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 36u);
   EXPECT_EQ(apple9_ra_exec_pipe(&ins), APPLE9_RA_PIPE_MEM);

   ins.encoding = AGX_APPLE9_ENC_SHARED_ATOMIC;
   ins.op = AGX_APPLE9_VIR_SHARED_ATOMIC;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 24u);
   EXPECT_EQ(apple9_ra_exec_pipe(&ins), APPLE9_RA_PIPE_MEM);

   ins.encoding = AGX_APPLE9_ENC_TILE_LOAD;
   ins.op = AGX_APPLE9_VIR_TILE_LOAD;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 24u);

   ins.encoding = AGX_APPLE9_ENC_MMA_F32;
   ins.op = AGX_APPLE9_VIR_MMA;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 18u);
   EXPECT_EQ(apple9_ra_exec_pipe(&ins), APPLE9_RA_PIPE_MAIN);

   ins.encoding = AGX_APPLE9_ENC_INT_MUL_WIDE;
   ins.op = AGX_APPLE9_VIR_IMUL_WIDE;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 7u);
   EXPECT_EQ(apple9_ra_exec_pipe(&ins), APPLE9_RA_PIPE_IMUL);

   ins.encoding = AGX_APPLE9_ENC_FLOAT_SPECIAL;
   ins.op = AGX_APPLE9_VIR_HRCP;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 6u);
   EXPECT_EQ(apple9_ra_exec_pipe(&ins), APPLE9_RA_PIPE_SFU);

   ins.op = AGX_APPLE9_VIR_HLOG2;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 5u);
   EXPECT_EQ(apple9_ra_exec_pipe(&ins), APPLE9_RA_PIPE_SFU);

   ins.encoding = AGX_APPLE9_ENC_INT_MAD_EXTENDED;
   ins.op = AGX_APPLE9_VIR_IMAD;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 5u);
   EXPECT_EQ(apple9_ra_exec_pipe(&ins), APPLE9_RA_PIPE_IMUL);

   ins.encoding = AGX_APPLE9_ENC_SHIFT_EXTENDED;
   ins.op = AGX_APPLE9_VIR_ISHL;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 5u);
   EXPECT_EQ(apple9_ra_exec_pipe(&ins), APPLE9_RA_PIPE_SHIFT);

   ins.encoding = AGX_APPLE9_ENC_GET_SR_EXTENDED;
   ins.op = AGX_APPLE9_VIR_GET_SR;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 5u);
   ins.encoding = AGX_APPLE9_ENC_GET_SR_ZEXT16;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 2u);

   ins.encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT;
   ins.op = AGX_APPLE9_VIR_PREDICATE_COMPARE;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 5u);

   ins.encoding = AGX_APPLE9_ENC_SELECT_GPR_WIDE;
   ins.op = AGX_APPLE9_VIR_SELECT;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 3u);
   EXPECT_EQ(apple9_ra_exec_pipe(&ins), APPLE9_RA_PIPE_MAIN);

   ins.encoding = AGX_APPLE9_ENC_FLOAT2_BASE;
   ins.op = AGX_APPLE9_VIR_FADD;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 2u);
   EXPECT_EQ(apple9_ra_exec_pipe(&ins), APPLE9_RA_PIPE_MAIN);

   ins.encoding = AGX_APPLE9_ENC_PSEUDO;
   ins.op = AGX_APPLE9_VIR_SPLIT;
   EXPECT_EQ(apple9_ra_dependency_delay(&ins), 1u);
   EXPECT_EQ(apple9_ra_exec_pipe(&ins), APPLE9_RA_PIPE_NONE);

   /* Async & reads-sources-at-issue classification. */
   ins = {};
   ins.op = AGX_APPLE9_VIR_DEVICE_LOAD;
   ins.encoding = AGX_APPLE9_ENC_DEVICE_LOAD;
   ins.dest_components = 1;
   EXPECT_TRUE(apple9_ra_async(&ins));
   EXPECT_TRUE(apple9_ra_reads_sources_at_issue(&ins));
   EXPECT_TRUE(apple9_ra_dest_group(&ins).reuse_killed);

   ins = {};
   ins.op = AGX_APPLE9_VIR_TEXTURE_SAMPLE;
   ins.encoding = AGX_APPLE9_ENC_TEXTURE_SAMPLE;
   ins.dest_components = 4;
   ins.nr_srcs = 3;
   ins.texture_bindless = false;
   ins.sampler_bindless = false;
   struct apple9_ra_operand_group tex_dst = apple9_ra_dest_group(&ins);
   EXPECT_EQ(tex_dst.width, 4u);
   EXPECT_EQ(tex_dst.max_gpr, AGX_APPLE9_GPR_COUNT - 4u);
   EXPECT_FALSE(tex_dst.reuse_killed);

   ins.texture_bindless = true;
   ins.sampler_bindless = true;
   ins.nr_srcs = 4;
   tex_dst = apple9_ra_dest_group(&ins);
   EXPECT_EQ(tex_dst.max_gpr, AGX_APPLE9_GPR_COUNT - 4u);
   struct apple9_ra_operand_group bindless_tex = apple9_ra_source_group(&ins, 2);
   struct apple9_ra_operand_group bindless_smp = apple9_ra_source_group(&ins, 3);
   ASSERT_NE(bindless_tex.constraint, nullptr);
   ASSERT_NE(bindless_smp.constraint, nullptr);
   EXPECT_EQ(bindless_tex.constraint->role, AGX_APPLE9_OPERAND_SRC4);
   EXPECT_EQ(bindless_smp.constraint->role, AGX_APPLE9_OPERAND_SRC5);
   EXPECT_EQ(bindless_tex.max_gpr, AGX_APPLE9_GPR_COUNT - 1u);

   /* Indirect device store: data tuple (w=2), index (w=1), pointer pair (w=2). */
   ins = {};
   ins.op = AGX_APPLE9_VIR_DEVICE_STORE;
   ins.encoding = AGX_APPLE9_ENC_DEVICE_STORE_INDIRECT;
   ins.memory_components = 2;
   ins.memory_bits = 32;
   ins.nr_srcs = 5;
   struct apple9_ra_operand_group data_g = apple9_ra_source_group(&ins, 0);
   struct apple9_ra_operand_group idx_g = apple9_ra_source_group(&ins, 2);
   struct apple9_ra_operand_group ptr_g = apple9_ra_source_group(&ins, 3);
   EXPECT_EQ(data_g.width, 2u);
   EXPECT_EQ(data_g.max_gpr, AGX_APPLE9_GPR_COUNT - 2u);
   ASSERT_NE(data_g.constraint, nullptr);
   EXPECT_EQ(data_g.constraint->role, AGX_APPLE9_OPERAND_STORE_DATA);
   EXPECT_EQ(idx_g.width, 1u);
   ASSERT_NE(idx_g.constraint, nullptr);
   EXPECT_EQ(idx_g.constraint->role, AGX_APPLE9_OPERAND_INDEX);
   EXPECT_EQ(ptr_g.width, 2u);
   ASSERT_NE(ptr_g.constraint, nullptr);
   EXPECT_EQ(ptr_g.constraint->role, AGX_APPLE9_OPERAND_SRC1);
   EXPECT_EQ(ptr_g.max_gpr, 94u);
   /* Interior lane of indirect pointer pair resolves to SRC1 as well. */
   ASSERT_NE(apple9_ra_source_constraint(&ins, 4), nullptr);
   EXPECT_EQ(apple9_ra_source_constraint(&ins, 4)->role, AGX_APPLE9_OPERAND_SRC1);

   /* Private store multi-word data tuple reaches the full 96-GPR bank and retains data. */
   ins = {};
   ins.op = AGX_APPLE9_VIR_PRIVATE_STORE;
   ins.encoding = AGX_APPLE9_ENC_PRIVATE_STORE;
   ins.memory_components = 4;
   ins.memory_bits = 32;
   ins.nr_srcs = 5;
   struct apple9_ra_operand_group priv_data = apple9_ra_source_group(&ins, 0);
   struct apple9_ra_operand_group priv_idx = apple9_ra_source_group(&ins, 4);
   EXPECT_EQ(priv_data.width, 4u);
   EXPECT_EQ(priv_data.max_gpr, AGX_APPLE9_GPR_COUNT - 4u);
   EXPECT_FALSE(priv_data.clobber);
   EXPECT_EQ(priv_idx.width, 1u);
   EXPECT_EQ(priv_idx.max_gpr, AGX_APPLE9_GPR_COUNT - 1u);
   EXPECT_FALSE(priv_idx.clobber);
}

TEST(Apple9RaSched, PredicateCompareHoistsAboveIndependentAluBeforeLoopUpdate)
{
   struct agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   struct agx_apple9_block *blk = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, blk);

   uint32_t lim = agx_apple9_vir_input(&p, 0);
   uint32_t i0 = agx_apple9_vir_input(&p, 1);
   uint32_t a0 = agx_apple9_vir_input(&p, 2);
   uint32_t b0 = agx_apple9_vir_input(&p, 3);
   uint32_t c0 = agx_apple9_vir_input(&p, 4);
   uint32_t k1 = agx_apple9_vir_input(&p, 5);

   uint32_t next_i = emit_iadd(&p, i0, k1);
   uint32_t next_a = emit_iadd(&p, a0, k1);
   uint32_t next_b = emit_iadd(&p, b0, k1);
   uint32_t next_c = emit_iadd(&p, c0, k1);

   uint32_t pred_srcs[2] = {next_i, lim};
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_PREDICATE_COMPARE,
      AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT, pred_srcs, 2,
      AGX_APPLE9_PREDICATE_ULT));

   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_LOOP_MASK_UPDATE, AGX_APPLE9_ENC_LOOP_MASK_UPDATE,
      NULL, 0, 0x02));

   agx_apple9_vir_add_live_out(&p, next_i);
   agx_apple9_vir_add_live_out(&p, next_a);
   agx_apple9_vir_add_live_out(&p, next_b);
   agx_apple9_vir_add_live_out(&p, next_c);
   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   unsigned pred_idx = UINT_MAX, upd_idx = UINT_MAX, alu_after_pred = 0;
   unsigned pos = 0;
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk); I;
        I = agx_apple9_instr_next(I), ++pos) {
      if (I->op == AGX_APPLE9_VIR_PREDICATE_COMPARE)
         pred_idx = pos;
      else if (I->op == AGX_APPLE9_VIR_LOOP_MASK_UPDATE)
         upd_idx = pos;
      else if (I->op == AGX_APPLE9_VIR_IADD && pred_idx != UINT_MAX &&
               upd_idx == UINT_MAX)
         alu_after_pred++;
   }
   ASSERT_NE(pred_idx, UINT_MAX);
   ASSERT_NE(upd_idx, UINT_MAX);
   EXPECT_LT(pred_idx, upd_idx);
   /* All 3 independent IADDs move between PREDICATE_COMPARE and
    * LOOP_MASK_UPDATE to hide predicate latency. */
   EXPECT_EQ(alu_after_pred, 3u);

   apple9_ra_validate_error verr = {};
   EXPECT_TRUE(apple9_ra_validate_ssa(&p, &verr)) << verr.message;
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaSched, IndependentTextureSamplesBatchWithPostSchedulePublications)
{
   struct agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   struct agx_apple9_block *blk = agx_apple9_block_create(&p);
   ASSERT_NE(blk, nullptr);
   agx_apple9_block_begin(&p, blk);

   uint32_t u = agx_apple9_vir_input(&p, 0);
   uint32_t v = agx_apple9_vir_input(&p, 1);
   uint32_t du = agx_apple9_vir_input(&p, 2);
   uint32_t one = agx_apple9_vir_input(&p, 3);
   uint32_t acc = agx_apple9_vir_input(&p, 4);

   /* Emit 6 independent texture taps in serial NIR order (PUB -> TEX -> ALU). */
   uint32_t cur_u = u;
   for (unsigned k = 0; k < 6; ++k) {
      cur_u = emit_iadd(&p, cur_u, du);
      uint32_t coords[2] = {cur_u, v};
      uint32_t tex =
         agx_apple9_vir_emit_texture_sample(&p, coords, one, 0, 0);
      ASSERT_NE(tex, AGX_APPLE9_VREG_INVALID);
      acc = emit_iadd(&p, acc, tex);
   }

   ASSERT_TRUE(agx_apple9_vir_add_abi_output(&p, acc, 0));
   ASSERT_TRUE(agx_apple9_vir_emit_abi_return(&p));
   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_prepare_publications(&p, &reason))
      << (reason ? reason : "");

   struct apple9_ra_assign_options opts = apple9_ra_assign_default_options();
   opts.latency_schedule = true;
   opts.auto_tier_slack = true;
   opts.validate = true;
   struct apple9_ra_assign_result res = {};
   ASSERT_TRUE(apple9_ra_allocate_native(&p, &opts, &res))
      << (res.error ? res.error : "");

   /* Count how many TEXTURE_SAMPLEs are issued before the first texture wait.
    * Before unserializing PUBLICATION_TUPLE/TEXTURE_SAMPLE, this was 1. */
   unsigned tex_before_first_wait = 0;
   unsigned pending_slots = 0;
   unsigned max_inflight = 0;
   bool saw_tex_wait = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const struct agx_apple9_vir_instr *ins = p.instructions[i];
      if (ins->op == AGX_APPLE9_VIR_WAIT) {
         if (pending_slots & ins->immediate)
            saw_tex_wait = true;
         pending_slots &= ~ins->immediate;
      } else if (ins->scoreboard_slot >= 1 && ins->scoreboard_slot <= 6) {
         unsigned bit = 1u << (ins->scoreboard_slot - 1);
         if (pending_slots & bit)
            saw_tex_wait = true;
         pending_slots &= ~bit;
      }
      if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
         if (!saw_tex_wait)
            tex_before_first_wait++;
         if (ins->producer_scoreboard_slot >= 1 &&
             ins->producer_scoreboard_slot <= 6)
            pending_slots |= 1u << (ins->producer_scoreboard_slot - 1);
         max_inflight = MAX2(max_inflight, (unsigned)util_bitcount(pending_slots));
      }
   }
   EXPECT_GE(tex_before_first_wait, 2u);
   EXPECT_GE(max_inflight, 2u);

   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaSched, TextureSamplePreservesImageStoreAndHandoffOrdering)
{
   struct agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   struct agx_apple9_block *blk = agx_apple9_block_create(&p);
   ASSERT_NE(blk, nullptr);
   agx_apple9_block_begin(&p, blk);

   uint32_t u0 = agx_apple9_vir_input(&p, 0);
   uint32_t v0 = agx_apple9_vir_input(&p, 1);
   uint32_t one = agx_apple9_vir_input(&p, 2);
   uint32_t coords0[2] = {u0, v0};

   uint32_t t0 = agx_apple9_vir_emit_texture_sample(&p, coords0, one, 0, 0);
   ASSERT_NE(t0, AGX_APPLE9_VREG_INVALID);
   agx_apple9_vir_instr *tex0 = agx_apple9_block_last_instr(blk);

   uint32_t rgba[4] = {t0, t0 + 1, t0 + 2, t0 + 3};
   ASSERT_TRUE(agx_apple9_vir_emit_image_store(&p, coords0, rgba, 0, 0, false));
   agx_apple9_vir_instr *img_store = agx_apple9_block_last_instr(blk);

   uint32_t t1 = agx_apple9_vir_emit_texture_sample(&p, coords0, one, 0, 0);
   ASSERT_NE(t1, AGX_APPLE9_VREG_INVALID);
   agx_apple9_vir_instr *tex1 = agx_apple9_block_last_instr(blk);

   uint32_t handoff_v = emit_iadd(&p, t1, t1);
   agx_apple9_vir_instr *handoff = agx_apple9_block_last_instr(blk);
   handoff->publication_handoff = true;

   uint32_t t2 = agx_apple9_vir_emit_texture_sample(&p, coords0, one, 0, 0);
   ASSERT_NE(t2, AGX_APPLE9_VREG_INVALID);
   agx_apple9_vir_instr *tex2 = agx_apple9_block_last_instr(blk);

   uint32_t sum = emit_iadd(&p, handoff_v, t2);
   agx_apple9_vir_add_live_out(&p, sum);
   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_prepare_publications(&p, &reason))
      << (reason ? reason : "");

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   /* Strict memory/publication barriers must remain respected:
    * tex0 < img_store < tex1 < handoff < tex2. */
   EXPECT_LT(instr_pos_in_block(blk, tex0), instr_pos_in_block(blk, img_store));
   EXPECT_LT(instr_pos_in_block(blk, img_store), instr_pos_in_block(blk, tex1));
   EXPECT_LT(instr_pos_in_block(blk, tex1), instr_pos_in_block(blk, handoff));
   EXPECT_LT(instr_pos_in_block(blk, handoff), instr_pos_in_block(blk, tex2));

   apple9_ra_validate_error verr = {};
   EXPECT_TRUE(apple9_ra_validate_ssa(&p, &verr)) << verr.message;
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaSched, TextureSampleMlpRespectsGprTierAndWaveCap)
{
   struct agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   struct agx_apple9_block *blk = agx_apple9_block_create(&p);
   ASSERT_NE(blk, nullptr);
   agx_apple9_block_begin(&p, blk);

   uint32_t u = agx_apple9_vir_input(&p, 0);
   uint32_t v = agx_apple9_vir_input(&p, 1);
   uint32_t du = agx_apple9_vir_input(&p, 2);
   uint32_t one = agx_apple9_vir_input(&p, 3);
   uint32_t acc = agx_apple9_vir_input(&p, 4);

   /* Emit 10 independent 4-component textures (40 total result GPRs if all
    * were opened simultaneously). With wave capping and occupancy-tier
    * budgeting, peak live GPRs must stay strictly bounded inside the 18-GPR
    * top occupancy tier (or 24-GPR tier) rather than opening all 10 at once. */
   uint32_t cur_u = u;
   for (unsigned k = 0; k < 10; ++k) {
      cur_u = emit_iadd(&p, cur_u, du);
      uint32_t coords[2] = {cur_u, v};
      uint32_t tex = agx_apple9_vir_emit_texture_sample(&p, coords, one, 0, 0);
      ASSERT_NE(tex, AGX_APPLE9_VREG_INVALID);
      uint32_t s01 = emit_iadd(&p, tex, tex + 1);
      uint32_t s23 = emit_iadd(&p, tex + 2, tex + 3);
      uint32_t s = emit_iadd(&p, s01, s23);
      acc = emit_iadd(&p, acc, s);
   }

   agx_apple9_vir_add_live_out(&p, acc);
   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_prepare_publications(&p, &reason))
      << (reason ? reason : "");

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   /* Peak GPRs must remain bounded to the 18-GPR tier (safe_tier <= 16), never
    * exploding to 40+ GPRs, while still batching >= 2 textures before the
    * first consumer IADD of a texture result and respecting the wave cap. */
   EXPECT_LE(p.peak_live_gprs, 18u);

   unsigned tex_seen = 0;
   unsigned tex_before_first_result_use = 0;
   unsigned active_tex_wave = 0;
   unsigned max_active_tex_wave = 0;
   bool saw_result_use = false;
   std::vector<int> tex_owner(p.value_count, -1);
   std::vector<bool> tex_retired(10, false);
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk); I;
        I = agx_apple9_instr_next(I)) {
      if (I->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
         unsigned tid = tex_seen++;
         active_tex_wave++;
         max_active_tex_wave = MAX2(max_active_tex_wave, active_tex_wave);
         if (!saw_result_use)
            tex_before_first_result_use++;
         for (unsigned c = 0; c < I->dest_components; ++c)
            tex_owner[I->dest + c] = (int)tid;
      } else {
         unsigned ns = agx_apple9_vir_nr_srcs(I);
         for (unsigned s = 0; s < ns; ++s) {
            uint32_t sv = agx_apple9_vir_src(I, s);
            if (sv < p.value_count && tex_owner[sv] >= 0) {
               saw_result_use = true;
               unsigned tid = (unsigned)tex_owner[sv];
               if (!tex_retired[tid]) {
                  tex_retired[tid] = true;
                  active_tex_wave--;
               }
            }
         }
      }
   }
   EXPECT_EQ(tex_seen, 10u);
   EXPECT_GE(tex_before_first_result_use, 2u);
   EXPECT_LE(max_active_tex_wave, 6u);

   /* Post-schedule publication allocation and full shared RA must succeed
    * with zero slot exhaustion, zero spills, and physical GPRs <= 18. */
   ASSERT_TRUE(agx_apple9_allocate_publications(&p, &reason))
      << (reason ? reason : "");
   EXPECT_LE(p.publication_count, 32u);

   apple9_ra_validate_error verr = {};
   EXPECT_TRUE(apple9_ra_validate_ssa(&p, &verr)) << verr.message;

   ASSERT_TRUE(agx_apple9_allocate_shared(&p, nullptr, &reason))
      << (reason ? reason : "");
   EXPECT_EQ(p.spill_slots, 0u);
   EXPECT_LE(p.max_phys_gpr, 18u);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaSched, CollectDoesNotRetireTexturePublicationOnUnrelatedLane)
{
   struct agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   struct agx_apple9_block *blk = agx_apple9_block_create(&p);
   ASSERT_NE(blk, nullptr);
   agx_apple9_block_begin(&p, blk);

   uint32_t u = agx_apple9_vir_input(&p, 0);
   uint32_t v = agx_apple9_vir_input(&p, 1);
   uint32_t du = agx_apple9_vir_input(&p, 2);
   uint32_t dv = agx_apple9_vir_input(&p, 3);
   uint32_t unrelated = agx_apple9_vir_input(&p, 4);

   /* Emit a gradient sample (base-only 8-word publication tuple) followed by
    * COLLECT(unrelated, tex.x), then consume lane 0 (unrelated) BEFORE lane 1
    * (tex.x). The publication must remain live through instruction 4 (lane 1
    * consumer), NOT retire early at instruction 3 (lane 0 consumer). */
   uint32_t gsrc[6] = {u, v, du, dv, du, dv};
   uint32_t tex = agx_apple9_vir_emit_texture_grad(&p, gsrc, 0, 0, 0, false, false);
   ASSERT_NE(tex, AGX_APPLE9_VREG_INVALID);

   uint32_t csrc[2] = {unrelated, tex};
   uint32_t col = agx_apple9_vir_emit_collect(&p, csrc, 2);
   ASSERT_NE(col, AGX_APPLE9_VREG_INVALID);

   uint32_t use_unrelated = emit_iadd(&p, col, u);
   uint32_t use_tex = emit_iadd(&p, col + 1, v);
   uint32_t sum = emit_iadd(&p, use_unrelated, use_tex);
   agx_apple9_vir_add_live_out(&p, sum);
   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_prepare_publications(&p, &reason))
      << (reason ? reason : "");

   /* Instruction indices: 0=PUB_TUPLE, 1=TEXTURE_SAMPLE, 2=COLLECT,
    * 3=IADD(col[0]), 4=IADD(col[1]), 5=IADD(sum). */
   EXPECT_EQ(agx_apple9_publication_end(&p, 0), 4u);

   ASSERT_TRUE(agx_apple9_allocate_shared(&p, nullptr, &reason))
      << (reason ? reason : "");
   EXPECT_EQ(p.spill_slots, 0u);
   agx_apple9_vir_finish(&p);

   /* Also verify COLLECT(tex.x, unrelated) -> SPLIT preserves lane identity:
    * reading split[1] (unrelated) at instr 4 before split[0] (tex.x) at instr 5
    * must yield publication end 5, NOT 4. */
   agx_apple9_vir_init(&p);
   blk = agx_apple9_block_create(&p);
   ASSERT_NE(blk, nullptr);
   agx_apple9_block_begin(&p, blk);

   u = agx_apple9_vir_input(&p, 0);
   v = agx_apple9_vir_input(&p, 1);
   du = agx_apple9_vir_input(&p, 2);
   dv = agx_apple9_vir_input(&p, 3);
   unrelated = agx_apple9_vir_input(&p, 4);

   uint32_t gsrc2[6] = {u, v, du, dv, du, dv};
   tex = agx_apple9_vir_emit_texture_grad(&p, gsrc2, 0, 0, 0, false, false);
   ASSERT_NE(tex, AGX_APPLE9_VREG_INVALID);

   uint32_t csrc2[2] = {tex, unrelated};
   col = agx_apple9_vir_emit_collect(&p, csrc2, 2);
   ASSERT_NE(col, AGX_APPLE9_VREG_INVALID);

   uint32_t spl = agx_apple9_vir_emit_split(&p, col, 2);
   ASSERT_NE(spl, AGX_APPLE9_VREG_INVALID);

   use_unrelated = emit_iadd(&p, spl + 1, u);
   use_tex = emit_iadd(&p, spl, v);
   sum = emit_iadd(&p, use_unrelated, use_tex);
   agx_apple9_vir_add_live_out(&p, sum);
   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));

   ASSERT_TRUE(agx_apple9_prepare_publications(&p, &reason))
      << (reason ? reason : "");
   /* 0=PUB_TUPLE, 1=TEXTURE_SAMPLE, 2=COLLECT, 3=SPLIT, 4=IADD(spl[1]), 5=IADD(spl[0]). */
   EXPECT_EQ(agx_apple9_publication_end(&p, 0), 5u);
   agx_apple9_vir_finish(&p);

   /* Also verify COLLECT(unrelated, tex.x) -> SPLIT (lane 1!) preserves exact
    * lane identity and succeeds across 5 gradient samples in shared RA. */
   agx_apple9_vir_init(&p);
   blk = agx_apple9_block_create(&p);
   ASSERT_NE(blk, nullptr);
   agx_apple9_block_begin(&p, blk);

   u = agx_apple9_vir_input(&p, 0);
   v = agx_apple9_vir_input(&p, 1);
   du = agx_apple9_vir_input(&p, 2);
   dv = agx_apple9_vir_input(&p, 3);
   unrelated = agx_apple9_vir_input(&p, 4);

   uint32_t gsrc3[6] = {u, v, du, dv, du, dv};
   tex = agx_apple9_vir_emit_texture_grad(&p, gsrc3, 0, 0, 0, false, false);
   ASSERT_NE(tex, AGX_APPLE9_VREG_INVALID);

   uint32_t csrc3[2] = {unrelated, tex};
   col = agx_apple9_vir_emit_collect(&p, csrc3, 2);
   ASSERT_NE(col, AGX_APPLE9_VREG_INVALID);

   spl = agx_apple9_vir_emit_split(&p, col, 2);
   ASSERT_NE(spl, AGX_APPLE9_VREG_INVALID);

   use_unrelated = emit_iadd(&p, spl, u);
   use_tex = emit_iadd(&p, spl + 1, v);
   sum = emit_iadd(&p, use_unrelated, use_tex);
   for (unsigned k = 0; k < 4; ++k) {
      uint32_t gk[6] = {u, v, du, dv, du, dv};
      uint32_t tk = agx_apple9_vir_emit_texture_grad(&p, gk, 0, 0, 0, false, false);
      ASSERT_NE(tk, AGX_APPLE9_VREG_INVALID);
      uint32_t ck[2] = {unrelated, tk};
      uint32_t colk = agx_apple9_vir_emit_collect(&p, ck, 2);
      ASSERT_NE(colk, AGX_APPLE9_VREG_INVALID);
      uint32_t splk = agx_apple9_vir_emit_split(&p, colk, 2);
      ASSERT_NE(splk, AGX_APPLE9_VREG_INVALID);
      uint32_t u0 = emit_iadd(&p, splk, u);
      uint32_t u1 = emit_iadd(&p, splk + 1, v);
      sum = emit_iadd(&p, sum, emit_iadd(&p, u0, u1));
   }
   agx_apple9_vir_add_live_out(&p, sum);
   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));

   ASSERT_TRUE(agx_apple9_prepare_publications(&p, &reason))
      << (reason ? reason : "");
   /* 0=PUB_TUPLE, 1=TEXTURE_SAMPLE, 2=COLLECT, 3=SPLIT, 4=IADD(spl[0]), 5=IADD(spl[1]). */
   EXPECT_EQ(agx_apple9_publication_end(&p, 0), 5u);

   ASSERT_TRUE(agx_apple9_allocate_shared(&p, nullptr, &reason))
      << (reason ? reason : "");
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, MidTierHeavyTexBlockUnserializesWithSafeMlpHeadroom)
{
   /* Regression test for mid-tier (29..44 GPR) heavily unrolled texture-loop
    * blocks (>= 16 TEX): previously safe_tier = tier_gprs - 4 landed on the
    * previous 4-GPR tier, leaving 0 slack and serializing every TEXTURE_SAMPLE. */
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   agx_apple9_block *blk = agx_apple9_block_create(&p);
   ASSERT_NE(blk, nullptr);
   agx_apple9_block_begin(&p, blk);

   std::vector<uint32_t> live_base;
   for (unsigned i = 0; i < 32; ++i)
      live_base.push_back(agx_apple9_vir_input(&p, i));

   uint32_t acc = live_base[0];
   uint32_t one = emit_imm(&p, 0x3f800000);
   std::vector<uint32_t> tex_vals;
   for (unsigned t = 0; t < 16; ++t) {
      uint32_t u = emit_iadd(&p, live_base[t % 16], live_base[(t + 1) % 16]);
      uint32_t v = emit_iadd(&p, live_base[(t + 2) % 16], live_base[(t + 3) % 16]);
      uint32_t coords[2] = {u, v};
      uint32_t tex = agx_apple9_vir_emit_texture_sample(&p, coords, one, 0, 0);
      ASSERT_NE(tex, AGX_APPLE9_VREG_INVALID);
      tex_vals.push_back(tex);
      uint32_t t0 = emit_iadd(&p, tex, live_base[16 + (t % 16)]);
      acc = emit_iadd(&p, acc, t0);
   }
   for (unsigned i = 0; i < 32; ++i)
      acc = emit_iadd(&p, acc, live_base[i]);
   agx_apple9_vir_add_live_out(&p, acc);
   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   /* Count how many TEXTURE_SAMPLEs issue before the first consumer of any
    * texture result (measuring the initial in-flight texture wave width). */
   std::set<uint32_t> tex_set(tex_vals.begin(), tex_vals.end());
   unsigned tex_before_first_use = 0;
   for (agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk); I;
        I = agx_apple9_instr_next(I)) {
      bool uses_tex = false;
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         if (tex_set.count(agx_apple9_vir_src(I, s)))
            uses_tex = true;
      }
      if (uses_tex)
         break;
      if (I->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE)
         tex_before_first_use++;
   }
   EXPECT_GE(tex_before_first_use, 3u);
   /* 38 min live GPRs + 12 tex-MLP headroom = 50 GPRs (flat 45..64 compact shelf). */
   EXPECT_LE(p.peak_live_gprs, 52u);

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, nullptr, &reason))
      << (reason ? reason : "");
   unsigned spills = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i)
      spills += (p.instructions[i]->op == AGX_APPLE9_VIR_SPILL_STORE);
   EXPECT_EQ(spills, 0u);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, TextureWaveDoesNotPrematurelyRetireAcrossWeightAlu)
{
   /* Verify that TEXTURE_SAMPLE delay=128 prevents an independent second
    * texture from prematurely retiring after an earlier texture's consumer
    * across a ~35-op ALU chain, and that 4..15 texture blocks on 28..44 GPR
    * tiers get wave-batching headroom instead of dead-code safe_tier = tier-4. */
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   agx_apple9_block *blk = agx_apple9_block_create(&p);
   ASSERT_NE(blk, nullptr);
   agx_apple9_block_begin(&p, blk);

   std::vector<uint32_t> live_base;
   for (unsigned i = 0; i < 26; ++i)
      live_base.push_back(agx_apple9_vir_input(&p, i));

   uint32_t acc = live_base[0];
   uint32_t one = emit_imm(&p, 0x3f800000);
   std::vector<uint32_t> tex_vals;
   for (unsigned t = 0; t < 3; ++t) {
      uint32_t u = emit_iadd(&p, live_base[t % 12], live_base[(t + 1) % 12]);
      uint32_t v = emit_iadd(&p, live_base[(t + 2) % 12], live_base[(t + 3) % 12]);
      uint32_t coords[2] = {u, v};
      uint32_t tex_d = agx_apple9_vir_emit_texture_sample(&p, coords, one, 0, 0);
      ASSERT_NE(tex_d, AGX_APPLE9_VREG_INVALID);
      tex_vals.push_back(tex_d);

      /* 35-op ALU chain consuming tex_d (exceeds old delay=48). */
      uint32_t w = tex_d;
      for (unsigned a = 0; a < 35; ++a)
         w = emit_iadd(&p, w, live_base[(a + t) % 26]);

      uint32_t tex_c = agx_apple9_vir_emit_texture_sample(&p, coords, one, 1, 0);
      ASSERT_NE(tex_c, AGX_APPLE9_VREG_INVALID);
      tex_vals.push_back(tex_c);

      uint32_t prod = emit_iadd(&p, tex_c, w);
      acc = emit_iadd(&p, acc, prod);
   }
   for (unsigned i = 0; i < 26; ++i)
      acc = emit_iadd(&p, acc, live_base[i]);
   agx_apple9_vir_add_live_out(&p, acc);
   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   std::set<uint32_t> tex_set(tex_vals.begin(), tex_vals.end());
   unsigned tex_before_first_use = 0;
   for (agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk); I;
        I = agx_apple9_instr_next(I)) {
      bool uses_tex = false;
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         if (tex_set.count(agx_apple9_vir_src(I, s)))
            uses_tex = true;
      }
      if (uses_tex)
         break;
      if (I->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE)
         tex_before_first_use++;
   }
   /* Both tex_d and tex_c (and subsequent taps) must batch before waiting. */
   EXPECT_GE(tex_before_first_use, 4u);

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, nullptr, &reason))
      << (reason ? reason : "");
   agx_apple9_vir_finish(&p);
}

TEST(Apple9RaPressureSchedule, PerBlockSpillingLatencyUnlock)
{
   /* A shader with one >90-GPR spilling block must still latency-schedule
    * independent DEVICE_LOADs in a separate low-pressure block (instead of
    * disabling latency scheduling shader-wide on peak_gprs > 104). */
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   nir_block n_hot = {}, n_low = {};
   n_hot.successors[0] = &n_low;

   agx_apple9_block *hot = agx_apple9_block_create(&p);
   agx_apple9_block *low = agx_apple9_block_create(&p);
   ASSERT_NE(hot, nullptr);
   ASSERT_NE(low, nullptr);
   hot->nir = &n_hot;
   low->nir = &n_low;

   agx_apple9_block_begin(&p, hot);
   uint32_t idx0 = agx_apple9_vir_input(&p, 0);
   uint32_t idx1 = agx_apple9_vir_input(&p, 1);
   /* Create a >96-GPR live spike in the hot block so peak_gprs > 104. */
   std::vector<uint32_t> wide;
   for (unsigned i = 0; i < 108; ++i)
      wide.push_back(emit_iadd(&p, idx0, emit_imm(&p, i + 1)));
   uint32_t hot_sum = wide[0];
   for (unsigned i = 1; i < wide.size(); ++i)
      hot_sum = emit_iadd(&p, hot_sum, wide[i]);

   agx_apple9_block_begin(&p, low);
   /* 4 independent DEVICE_LOADs initially serialized at dist=1 in low block. */
   std::vector<uint32_t> loads;
   uint32_t acc = hot_sum;
   for (unsigned k = 0; k < 4; ++k) {
      uint32_t off = emit_iadd(&p, idx1, emit_imm(&p, k * 4));
      uint32_t ld = emit_dev_load(&p, 0, off, 1);
      ASSERT_NE(ld, AGX_APPLE9_VREG_INVALID);
      loads.push_back(ld);
      acc = emit_iadd(&p, acc, ld);
   }
   agx_apple9_vir_add_live_out(&p, acc);
   ASSERT_TRUE(agx_apple9_vir_build_logical_cfg(&p));

   apple9_ra_sched_options opts = {
      .latency = true,
      .pressure_slack = 0,
      .auto_tier_slack = true,
      .rejected_pressure_increase = 0,
   };
   ASSERT_TRUE(apple9_ra_pressure_schedule_opts(&p, &opts));

   std::set<uint32_t> load_set(loads.begin(), loads.end());
   unsigned loads_before_first_use = 0;
   for (agx_apple9_vir_instr *I = agx_apple9_block_first_instr(low); I;
        I = agx_apple9_instr_next(I)) {
      bool uses_load = false;
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         if (load_set.count(agx_apple9_vir_src(I, s)))
            uses_load = true;
      }
      if (uses_load)
         break;
      if (I->op == AGX_APPLE9_VIR_DEVICE_LOAD)
         loads_before_first_use++;
   }
   EXPECT_GE(loads_before_first_use, 3u);

   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, nullptr, &reason))
      << (reason ? reason : "");
   agx_apple9_vir_finish(&p);
}
