/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include "agx_apple9_ir.h"
#include "agx_apple9_ir_test_support.h"
#include "agx_apple9_builder.h"
#include "agx_apple9_mesh.h"
#include "agx_apple9_mesh_encoding.h"
#include "agx_compile_apple9.h"
extern "C" {
#include "agx_nir.h"
}
#include <array>
#include <set>
#include <vector>
#include "compiler/nir/nir_builder.h"
#include <gtest/gtest.h>

/* The 58 unique singleton encodings in UNITS-DECODE-20261018. Sorted by
 * bytes, not execution order. No ordinary code or helper span is included. */
static const uint8_t census[][6] = {
   {0x57, 0x03, 0x54, 0x01, 0x0c, 0x30}, {0x57, 0x03, 0x54, 0x01, 0x0c, 0x34},
   {0x57, 0x03, 0x54, 0x01, 0x1c, 0x30}, {0x57, 0x03, 0x54, 0x01, 0x1c, 0x34},
   {0x57, 0x03, 0x54, 0x06, 0x02, 0x34}, {0x57, 0x03, 0x54, 0x06, 0x0e, 0x34},
   {0x57, 0x03, 0x54, 0x06, 0x14, 0x30}, {0x57, 0x03, 0x54, 0x06, 0x14, 0x34},
   {0x57, 0x03, 0x54, 0x06, 0x1c, 0x30}, {0x57, 0x03, 0x54, 0x07, 0x0c, 0x30},
   {0x57, 0x03, 0x54, 0x07, 0x0c, 0x34}, {0x57, 0x03, 0x54, 0x0a, 0x0c, 0x30},
   {0x57, 0x03, 0x54, 0x0a, 0x0c, 0x34}, {0x57, 0x03, 0x54, 0x0c, 0x1c, 0x34},
   {0x57, 0x03, 0x54, 0x0d, 0x0c, 0x30}, {0x57, 0x03, 0x54, 0x0d, 0x0c, 0x34},
   {0x57, 0x03, 0x54, 0x0e, 0x02, 0x30}, {0x57, 0x03, 0x54, 0x0e, 0x0c, 0x34},
   {0xd7, 0x06, 0x54, 0x05, 0x06, 0x00}, {0xd7, 0x06, 0x54, 0x05, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x06, 0x06, 0x00}, {0xd7, 0x06, 0x54, 0x07, 0x06, 0x00},
   {0xd7, 0x06, 0x54, 0x85, 0x06, 0x00}, {0xd7, 0x06, 0x54, 0x85, 0x0e, 0x00},
   {0xd7, 0x06, 0x54, 0x85, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0x86, 0x0e, 0x00},
   {0xd7, 0x06, 0x54, 0x87, 0x06, 0x00}, {0xd7, 0x06, 0x54, 0x87, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x88, 0x0e, 0x00}, {0xd7, 0x06, 0x54, 0x88, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x89, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0x8a, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x8b, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0x8c, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x8d, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0x8e, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x8f, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0x90, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x91, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0x92, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x93, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0x94, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x95, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0x96, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x97, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0x98, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x99, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0x9a, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x9b, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0x9c, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0x9e, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0xa0, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0xa2, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0xa4, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0xa6, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0xa8, 0x16, 0x00},
   {0xd7, 0x06, 0x54, 0xaa, 0x16, 0x00}, {0xd7, 0x06, 0x54, 0xac, 0x16, 0x00},
};

TEST(Apple9MeshEncoding, All58CensusSingletonsRoundTrip)
{
   static_assert(ARRAY_SIZE(census) == 58);
   unsigned control = 0, submit = 0;
   for (const auto &bytes : census) {
      agx_apple9_mesh_instruction ins = {};
      ASSERT_TRUE(agx_apple9_decode_mesh(bytes, &ins));
      uint8_t encoded[6] = {};
      ASSERT_TRUE(agx_apple9_encode_mesh(encoded, &ins));
      EXPECT_EQ(memcmp(bytes, encoded, 6), 0);
      /* Independently inspect the named field positions. */
      if (ins.kind == AGX_APPLE9_MESH_CONTROL) {
         ++control;
         EXPECT_EQ(2 * ins.count_gpr + ins.count_high, bytes[3]);
         EXPECT_EQ(2 * ins.auxiliary_gpr + ins.auxiliary_high,
                   (bytes[4] >> 1) | ((bytes[5] & 1) << 7));
         EXPECT_EQ(ins.control42, bool(bytes[5] & 4));
      } else {
         ++submit;
         EXPECT_EQ(ins.source_gpr, bytes[3] & 127);
         EXPECT_EQ(ins.release, bool(bytes[3] & 128));
         EXPECT_EQ(unsigned(ins.mode), (bytes[4] >> 3) & 3);
      }
   }
   EXPECT_EQ(control, 18u);
   EXPECT_EQ(submit, 40u);
}

TEST(Apple9MeshEncoding, RejectsUnknownControlsAndOutOfRangeRegisters)
{
   const uint8_t baseline[6] = {0x57, 3, 0x54, 6, 0x14, 0x34};
   for (unsigned bit : {18u, 23u, 32u, 41u, 43u, 44u, 45u, 46u, 47u}) {
      uint8_t changed[6];
      memcpy(changed, baseline, 6);
      changed[bit / 8] ^= 1u << (bit % 8);
      agx_apple9_mesh_instruction ins = {};
      EXPECT_FALSE(agx_apple9_decode_mesh(changed, &ins)) << bit;
   }
   agx_apple9_mesh_instruction ins = {};
   ins.kind = AGX_APPLE9_MESH_CONTROL;
   uint8_t bytes[6];
   ins.count_gpr = 96;
   EXPECT_FALSE(agx_apple9_encode_mesh(bytes, &ins));
   ins.count_gpr = 0;
   ins.auxiliary_gpr = 96;
   EXPECT_FALSE(agx_apple9_encode_mesh(bytes, &ins));
   ins = {};
   ins.kind = AGX_APPLE9_MESH_SUBMIT;
   for (auto mode : {AGX_APPLE9_MESH_SUBMIT_SCALAR,
                     AGX_APPLE9_MESH_SUBMIT_CHANNEL}) {
      ins.mode = mode;
      ins.source_gpr = 95;
      EXPECT_FALSE(agx_apple9_encode_mesh(bytes, &ins));
      ins.source_gpr = 94;
      EXPECT_TRUE(agx_apple9_encode_mesh(bytes, &ins));
   }
   ins.mode = (agx_apple9_mesh_submit_mode)3;
   EXPECT_FALSE(agx_apple9_encode_mesh(bytes, &ins));
   ins.mode = (agx_apple9_mesh_submit_mode)-1;
   EXPECT_FALSE(agx_apple9_encode_mesh(bytes, &ins));
}

TEST(Apple9MeshEncoding, UInputWaitMaskRoundTripsAllSlots)
{
   for (auto kind : {AGX_APPLE9_MESH_CONTROL, AGX_APPLE9_MESH_SUBMIT}) {
      for (auto mode : {AGX_APPLE9_MESH_SUBMIT_SCALAR,
                        AGX_APPLE9_MESH_SUBMIT_CHANNEL}) {
         agx_apple9_mesh_instruction ins = {};
         ins.kind = kind;
         ins.mode = mode;
         ins.count_gpr = 4;
         ins.auxiliary_gpr = 7;
         ins.source_gpr = 8;
         uint8_t baseline[6];
         ASSERT_TRUE(agx_apple9_encode_mesh(baseline, &ins));
         for (unsigned mask = 0; mask < 64; ++mask) {
            ins.input_wait_mask = mask;
            uint8_t bytes[6];
            ASSERT_TRUE(agx_apple9_encode_mesh(bytes, &ins));
            EXPECT_EQ((bytes[1] >> 4) | ((bytes[2] & 3) << 4), mask);
            agx_apple9_mesh_instruction decoded = {};
            ASSERT_TRUE(agx_apple9_decode_mesh(bytes, &decoded));
            EXPECT_EQ(decoded.input_wait_mask, mask);
            bytes[1] &= 0x0f;
            bytes[2] &= ~3;
            EXPECT_EQ(memcmp(bytes, baseline, 6), 0);
         }
         ins.input_wait_mask = 64;
         uint8_t bytes[6];
         EXPECT_FALSE(agx_apple9_encode_mesh(bytes, &ins));
      }
   }
   /* CULL has no independently qualified input-wait field. */
   agx_apple9_mesh_instruction cull = {};
   cull.kind = AGX_APPLE9_MESH_SUBMIT;
   cull.mode = AGX_APPLE9_MESH_SUBMIT_CULL;
   uint8_t bytes[6];
   ASSERT_TRUE(agx_apple9_encode_mesh(bytes, &cull));
   bytes[1] |= 0x10;
   agx_apple9_mesh_instruction decoded = {};
   EXPECT_FALSE(agx_apple9_decode_mesh(bytes, &decoded));
   cull.input_wait_mask = 1;
   EXPECT_FALSE(agx_apple9_encode_mesh(bytes, &cull));
}

TEST(Apple9MeshEncoding, FixedProducerDescriptorAndInputPacking)
{
   const auto *control = agx_apple9_vir_opcode_info(AGX_APPLE9_VIR_MESH_CONTROL);
   EXPECT_EQ(control->fixed_producer_slot, 1u);
   EXPECT_EQ(control->fixed_producer_alternates, 2u);
   EXPECT_FALSE(control->props & AGX_APPLE9_VIR_PROP_REQUIRES_PRIOR_COMPLETION);
   agx_apple9_vir_instr draw_id = {};
   draw_id.op = AGX_APPLE9_VIR_GET_SR;
   EXPECT_EQ(agx_apple9_instr_fixed_producer_slot(&draw_id), 0u);
   EXPECT_EQ(agx_apple9_vir_opcode_info(AGX_APPLE9_VIR_BLOCK_IMAGE_STORE)->fixed_producer_slot, 0u);
   EXPECT_EQ(agx_apple9_vir_opcode_info(AGX_APPLE9_VIR_SHARED_ATOMIC)->fixed_producer_slot, 0u);
   EXPECT_EQ(agx_apple9_vir_opcode_info(AGX_APPLE9_VIR_SHARED_LOAD)->fixed_producer_slot, 0u);
   EXPECT_EQ(agx_apple9_vir_opcode_info(AGX_APPLE9_VIR_PRIVATE_LOAD)->fixed_producer_slot, 0u);
   for (auto op : {AGX_APPLE9_VIR_MESH_CONTROL,
                  AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR,
                  AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL}) {
      bool u0 = op == AGX_APPLE9_VIR_MESH_CONTROL;
      agx_apple9_vir_instr I = {};
      I.op = op;
      I.dst = a9_dst_none();
      I.nr_srcs = 2;
      I.srcs[0] = a9_kill(a9_gpr(4));
      I.srcs[1] = a9_kill(a9_gpr(5));
      if (u0) {
         I.srcs[0].half = 1;
         I.srcs[1].half = 1;
      }
      I.producer_scoreboard_slot = u0 ? 1 : 0;
      for (unsigned slot = 0; slot <= 6; ++slot) {
         I.wait_mask = agx_apple9_slot_mask(slot);
         agx_apple9_packed_instruction packed = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, nullptr));
         agx_apple9_mesh_instruction decoded = {};
         ASSERT_TRUE(agx_apple9_decode_mesh(packed.bytes, &decoded));
         EXPECT_EQ(decoded.input_wait_mask, slot ? BITFIELD_BIT(slot - 1) : 0);
      }
      I.producer_scoreboard_slot = 2;
      agx_apple9_packed_instruction packed = {};
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, &packed, nullptr));
   }
}

TEST(Apple9MeshEncoding, VirPacksAllocatedHalfwordsAndAdjacentPairs)
{
   for (unsigned a : {0u, 3u, 7u, 31u, 64u, 95u}) {
      for (unsigned halves = 0; halves < 4; ++halves) {
         agx_apple9_vir_instr I = {};
         I.op = AGX_APPLE9_VIR_MESH_CONTROL;
         I.dst = a9_dst_none();
         I.srcs[0] = a9_kill(a9_gpr(a));
         I.srcs[1] = a9_kill(a9_gpr(95 - a));
         I.nr_srcs = 2;
         I.srcs[0].half = 1;
         I.srcs[1].half = 1;
         I.srcs[0].hi = !!(halves & 1);
         I.srcs[1].hi = !!(halves & 2);
         I.mesh_control42 = true;
         agx_apple9_packed_instruction packed = {};
         ASSERT_TRUE(
            agx_apple9_pack_vir_instruction(&I, &packed, nullptr));
         agx_apple9_mesh_instruction decoded = {};
         ASSERT_TRUE(agx_apple9_decode_mesh(packed.bytes, &decoded));
         EXPECT_EQ(decoded.count_gpr, a);
         EXPECT_EQ(decoded.count_high, bool(halves & 1));
         EXPECT_EQ(decoded.auxiliary_gpr, 95 - a);
         EXPECT_EQ(decoded.auxiliary_high, bool(halves & 2));
         for (unsigned live : {1u, 2u, 3u}) {
            I.srcs[0].kill = !(live & 1u);
            I.srcs[1].kill = !(live & 2u);
            EXPECT_EQ(agx_apple9_pack_vir_instruction(&I, &packed, nullptr),
                      live == 2u);
         }
      }
   }
   for (bool channel : {false, true}) {
      agx_apple9_vir_instr I = {};
      I.op = channel ? AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL
                     : AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR;
      I.dst = a9_dst_none();
      I.nr_srcs = 2;
      I.mesh_release = channel;
      for (unsigned base : {0u, 5u, 11u, 44u, 63u, 64u, 94u}) {
         I.nr_srcs = 2;
         I.srcs[0] = a9_kill(a9_gpr(base));
         I.srcs[1] = a9_kill(a9_gpr(base + 1));
         agx_apple9_packed_instruction packed = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, nullptr));
         agx_apple9_mesh_instruction decoded = {};
         ASSERT_TRUE(agx_apple9_decode_mesh(packed.bytes, &decoded));
         EXPECT_EQ(decoded.source_gpr, base);
         EXPECT_EQ(decoded.mode, channel ? AGX_APPLE9_MESH_SUBMIT_CHANNEL
                                         : AGX_APPLE9_MESH_SUBMIT_SCALAR);
         EXPECT_EQ(decoded.release, channel);
         I.nr_srcs = 1;
         EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, &packed, nullptr));
         I.nr_srcs = 2;
         I.srcs[1] = a9_kill(a9_gpr(base));
         EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, &packed, nullptr));
      }
   }
}

TEST(Apple9MeshIR, AllocationPreservesReadClearAndTupleInputsUsedLater)
{
   std::set<unsigned> count_locations, pair_locations;
   for (unsigned pressure : {0u, 12u, 112u}) {
      for (bool high : {false, true}) {
         for (unsigned primitive_count : {0u, 1u, 2u}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_MESH, &apple9_nir_options, "mesh_destructive_operands");
            nir_block logical = {};
            agx_apple9_vir_program p;
            agx_apple9_vir_init(&p);
            auto block = agx_apple9_block_create(&p);
            block->nir = &logical;
            agx_apple9_block_begin(&p, block);
            auto zero = agx_apple9_vir_emit(
               &p, AGX_APPLE9_VIR_IMM, nullptr, 0, 0);
            agx_apple9_device_load_contract load = {
               .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR,
               .flags = 0,
               .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
            };
            std::vector<uint32_t> values;
            for (unsigned i = 0; i < pressure + 4; ++i)
               values.push_back(
                  agx_apple9_vir_emit_device_load(&p, i, zero, &load));
            /* Keep every load before the mesh operations so the large case
             * exceeds the register file instead of scheduling loads later. */
            ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
               &p, AGX_APPLE9_VIR_WORKGROUP_BARRIER, nullptr, 0, 0));
            ASSERT_TRUE(a9_mesh_control(&p, values[0],
                                                         values[1], true));
            agx_apple9_last_instr(&p)->srcs[0].hi = high ? 1 : 0;
            const auto *control = agx_apple9_last_instr(&p);
            EXPECT_FALSE(agx_apple9_instr_is_pure_alu(control));
            EXPECT_TRUE(control->srcs[0].half);
            EXPECT_TRUE(control->srcs[1].half);
            EXPECT_TRUE(agx_apple9_instr_clobbers_src(control, 0));
            EXPECT_FALSE(agx_apple9_instr_clobbers_src(control, 1));
            uint32_t pair[] = {values[2], values[3]};
            ASSERT_TRUE(a9_mesh_submit(&p, pair, true, true));
            uint32_t scalar[] = {values[1], zero};
            ASSERT_TRUE(a9_mesh_submit(&p, scalar, false, false));
            ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
               &p, AGX_APPLE9_VIR_STORE_UNIFORM,
               &zero, 1, values.size()));
            /* Every original SSA value remains live across the destructive ops.
             */
            for (unsigned i = 0; i < values.size(); ++i)
               ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
                  &p, AGX_APPLE9_VIR_STORE_UNIFORM, &values[i], 1, i));
            const char *reason = nullptr;
            ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason))
               << reason;

            auto input = [&](unsigned i) -> uint32_t {
               if (i == 0)
                  return high ? (primitive_count << 16) | 0xcafe
                              : 0xcafe0000 | primitive_count;
               if (i == 1)
                  return 3;
               if (i == 2)
                  return 2;
               if (i == 3)
                  return 64;
               return 0x12340000 + i;
            };
            if (pressure == 112) {
               EXPECT_GT(p.scratch_size, 0u);
            }
            uint32_t regs[AGX_APPLE9_GPR_COUNT] = {}, uniform[256] = {};
            uint32_t scratch[AGX_APPLE9_SAVE_WORD_COUNT] = {};
            unsigned controls = 0, channels = 0, scalars = 0;
            for (unsigned i = 0; i < p.instruction_count; ++i) {
               const auto *I = a9_test_instr(&p, i);
               agx_apple9_packed_instruction packed = {};
               ASSERT_TRUE(
                  agx_apple9_pack_vir_instruction(I, &packed, &reason))
                  << "op=" << I->op << " " << (reason ?: "");
               switch (I->op) {
               case AGX_APPLE9_VIR_IMM:
                  regs[I->dst.value] = I->immediate;
                  break;
               case AGX_APPLE9_VIR_DEVICE_LOAD:
                  regs[I->dst.value] = input(I->immediate);
                  break;
               case AGX_APPLE9_VIR_IOR:
                  regs[I->dst.value] = regs[I->srcs[0].value] | regs[I->srcs[1].value];
                  break;
               case AGX_APPLE9_VIR_SPILL_STORE:
                  scratch[I->immediate] = regs[I->srcs[0].value];
                  break;
               case AGX_APPLE9_VIR_SPILL_LOAD:
                  regs[I->dst.value] = scratch[I->immediate];
                  break;
               case AGX_APPLE9_VIR_WORKGROUP_BARRIER:
               case AGX_APPLE9_VIR_WAIT:
                  break;
               case AGX_APPLE9_VIR_MESH_CONTROL: {
                  agx_apple9_mesh_instruction decoded = {};
                  ASSERT_TRUE(agx_apple9_decode_mesh(packed.bytes, &decoded));
                  count_locations.insert(decoded.count_gpr);
                  unsigned shift = decoded.count_high ? 16 : 0;
                  EXPECT_EQ((regs[decoded.count_gpr] >> shift) & 65535,
                            primitive_count);
                  EXPECT_EQ(regs[decoded.auxiliary_gpr] & 65535, 3u);
                  EXPECT_FALSE(a9_src_live(I, 0));
                  regs[decoded.count_gpr] &= ~(65535u << shift);
                  /* B remains available to its later SSA uses. */
                  ++controls;
                  break;
               }
               case AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR:
               case AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL: {
                  agx_apple9_mesh_instruction decoded = {};
                  ASSERT_TRUE(agx_apple9_decode_mesh(packed.bytes, &decoded));
                  pair_locations.insert(decoded.source_gpr);
                  EXPECT_EQ(I->srcs[1].value, I->srcs[0].value + 1);
                  bool channel = I->op == AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL;
                  EXPECT_EQ(regs[decoded.source_gpr], channel ? 2u : 3u);
                  EXPECT_EQ(regs[decoded.source_gpr + 1], channel ? 64u : 0u);
                  EXPECT_FALSE(a9_src_live(I, 0));
                  EXPECT_FALSE(a9_src_live(I, 1));
                  /* Poison released storage: any use of the old SSA value
                   * must use the allocator's preserved copy. */
                  regs[decoded.source_gpr] = regs[decoded.source_gpr + 1] =
                     0xdeadbeef;
                  channel ? ++channels : ++scalars;
                  break;
               }
               case AGX_APPLE9_VIR_STORE_UNIFORM:
                  uniform[I->immediate] = regs[I->srcs[0].value];
                  break;
               default:
                  FAIL() << "unhandled physical IR " << I->op;
               }
            }
            EXPECT_EQ(controls, 1u);
            EXPECT_EQ(channels, 1u);
            EXPECT_EQ(scalars, 1u);
            EXPECT_EQ(uniform[values.size()], 0u);
            for (unsigned i = 0; i < values.size(); ++i)
               EXPECT_EQ(uniform[i], input(i)) << "live value " << i;
            agx_apple9_vir_finish(&p);
            ralloc_free(b.shader);
         }
      }
   }
   EXPECT_GT(count_locations.size(), 1u);
   EXPECT_GT(pair_locations.size(), 1u);
}

TEST(Apple9MeshIR, CountOnlyProducerSurvivesAndDrainsInputs)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &apple9_nir_options, "mesh_count_only");
   nir_block logical = {};
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   auto block = agx_apple9_block_create(&p);
   block->nir = &logical;
   agx_apple9_block_begin(&p, block);
   auto zero = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, 0);
   agx_apple9_device_load_contract load = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR,
      .flags = 0,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
   };
   auto count = agx_apple9_vir_emit_device_load(&p, 0, zero, &load);
   auto auxiliary = agx_apple9_vir_emit_device_load(&p, 1, zero, &load);
   ASSERT_TRUE(a9_mesh_control(&p, count, auxiliary, true));
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << reason;
   unsigned controls = 0, pending = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *I = a9_test_instr(&p, i);
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(I, &packed, &reason));
      if (I->wait_mask)
         pending &= ~I->wait_mask;
      if (I->op == AGX_APPLE9_VIR_WAIT)
         pending &= ~I->immediate;
      if (I->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
         ASSERT_GT(I->producer_scoreboard_slot, 0u);
         pending |= 1u << (I->producer_scoreboard_slot - 1);
      }
      if (I->op == AGX_APPLE9_VIR_MESH_CONTROL) {
         EXPECT_EQ(pending, 0u);
         ++controls;
      }
   }
   EXPECT_EQ(controls, 1u);
   agx_apple9_vir_finish(&p);
   ralloc_free(b.shader);
}

/* The submit must order independent memory work, even when none of its
 * operands comes from that work. Exercise allocation and the physical
 * dependency pass, with zero, one and several occupied slots. */
TEST(Apple9MeshIR, SubmitsDrainIndependentProducers)
{
   for (bool channel : {false, true}) {
      for (unsigned count : {0u, 1u, 2u, 6u}) {
         SCOPED_TRACE(::testing::Message() << "channel=" << channel
                                          << " producers=" << count);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_MESH, &apple9_nir_options, "mesh_completion_consumer");
         nir_block logical = {};
         agx_apple9_vir_program p;
         agx_apple9_vir_init(&p);
         auto block = agx_apple9_block_create(&p);
         block->nir = &logical;
         agx_apple9_block_begin(&p, block);
         auto zero = agx_apple9_vir_emit(
            &p, AGX_APPLE9_VIR_IMM, nullptr, 0, 0);
         auto one = agx_apple9_vir_emit(
            &p, AGX_APPLE9_VIR_IMM, nullptr, 0, 1);
         agx_apple9_device_load_contract contract = {
            .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
            .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
         };
         std::vector<uint32_t> values;
         for (unsigned i = 0; i < count; ++i)
            values.push_back(agx_apple9_vir_emit_device_load(
               &p, i + 1, zero, &contract));
         uint32_t pair[] = {one, zero};
         ASSERT_TRUE(a9_mesh_submit(&p, pair, channel, false));
         for (unsigned i = 0; i < count; ++i)
            ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
               &p, AGX_APPLE9_VIR_STORE_UNIFORM,
               &values[i], 1, i));
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << reason;
         unsigned pending = 0, issued = 0, waited = 0, submits = 0;
         for (unsigned i = 0; i < p.instruction_count; ++i) {
            const auto *I = a9_test_instr(&p, i);
            agx_apple9_packed_instruction packed = {};
            ASSERT_TRUE(agx_apple9_pack_vir_instruction(I, &packed,
                                                      &reason)) << reason;
            if (I->wait_mask) {
               unsigned mask = I->wait_mask;
               waited |= mask;
               pending &= ~mask;
            }
            if (I->op == AGX_APPLE9_VIR_WAIT) {
               EXPECT_NE(I->immediate, 0u);
               EXPECT_EQ(I->immediate & ~pending, 0u);
               waited |= I->immediate;
               pending &= ~I->immediate;
            }
            if (I->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
               ASSERT_GE(I->producer_scoreboard_slot, 1u);
               ASSERT_LE(I->producer_scoreboard_slot, 6u);
               unsigned bit = BITFIELD_BIT(I->producer_scoreboard_slot - 1);
               pending |= bit;
               issued |= bit;
            }
            /* Every load is first needed by the submit, so they share one
             * counting slot and the submit retires it in its own field. */
            if (I->op == AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL ||
                I->op == AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR) {
               ++submits;
               EXPECT_EQ(pending, 0u);
               EXPECT_EQ(util_bitcount(issued), count ? 1u : 0u);
               EXPECT_EQ(waited, issued);
               EXPECT_EQ(I->wait_mask != 0, count != 0);
               EXPECT_EQ(I->producer_scoreboard_slot, 0u);
               if (i) {
                  EXPECT_NE(a9_test_instr(&p, i - 1)->op, AGX_APPLE9_VIR_WAIT);
               }
            }
         }
         EXPECT_EQ(submits, 1u);
         EXPECT_EQ(pending, 0u);
         agx_apple9_vir_finish(&p);
         ralloc_free(b.shader);
      }
   }
}

/* This documents the current handoff contract without treating a pending
 * mesh attribution experiment as proof that every input handoff is broken.
 * The consumed load remains live as an ordinary GPR across the submit. */
TEST(Apple9MeshIR, ConsumedLoadDoesNotCreateASubmitWait)
{
   for (bool channel : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &apple9_nir_options, "mesh_after_input_handoff");
      nir_block logical = {};
      agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      auto block = agx_apple9_block_create(&p);
      block->nir = &logical;
      agx_apple9_block_begin(&p, block);
      auto zero = agx_apple9_vir_emit(
         &p, AGX_APPLE9_VIR_IMM, nullptr, 0, 0);
      agx_apple9_device_load_contract contract = {
         .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
         .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
      };
      auto loaded = agx_apple9_vir_emit_device_load(&p, 1, zero, &contract);
      uint32_t src[] = {loaded, zero};
      auto value = agx_apple9_vir_emit(
         &p, AGX_APPLE9_VIR_IXOR, src, 2, 0);
      uint32_t pair[] = {value, zero};
      ASSERT_TRUE(a9_mesh_submit(&p, pair, channel, false));
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_STORE_UNIFORM,
         &loaded, 1, 0));
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << reason;
      unsigned slot = 0, handoffs = 0, submits = 0;
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         const auto *I = a9_test_instr(&p, i);
         agx_apple9_packed_instruction packed = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(I, &packed,
                                                   &reason)) << reason;
         EXPECT_NE(I->op, AGX_APPLE9_VIR_WAIT);
         if (I->op == AGX_APPLE9_VIR_DEVICE_LOAD)
            slot = I->producer_scoreboard_slot;
         if (I->op == AGX_APPLE9_VIR_IXOR) {
            ASSERT_NE(slot, 0u);
            EXPECT_EQ(I->wait_mask, agx_apple9_slot_mask(slot));
            ++handoffs;
         }
         if (I->op == AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL ||
             I->op == AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR) {
            EXPECT_EQ(handoffs, 1u);
            EXPECT_EQ(I->wait_mask, 0u);
            ++submits;
         }
      }
      EXPECT_EQ(handoffs, 1u);
      EXPECT_EQ(submits, 1u);
      agx_apple9_vir_finish(&p);
      ralloc_free(b.shader);
   }
}

/* Exhaust the encoding enum (including PSEUDO) with valid operand contracts
 * for the former opcode-based barrier list. An accepted encoding must carry
 * the scheduling flag, so a new alias cannot silently bypass completion. */
TEST(Apple9MeshEncoding, CompletionBarriersHaveOnlyFlaggedEncodings)
{
   const agx_apple9_vir_opcode barriers[] = {
      AGX_APPLE9_VIR_OBJECT_CALL,
      AGX_APPLE9_VIR_OBJECT_RETURN,
      AGX_APPLE9_VIR_OBJECT_RESUME,
      AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR,
      AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL,
      AGX_APPLE9_VIR_WORKGROUP_BARRIER,
      AGX_APPLE9_VIR_DEVICE_FENCE,
      AGX_APPLE9_VIR_HALT,
      AGX_APPLE9_VIR_TILE_ACCESS,
      AGX_APPLE9_VIR_TILE_FENCE,
   };
   for (agx_apple9_vir_opcode op : barriers) {
      SCOPED_TRACE(unsigned(op));
      agx_apple9_vir_instr I = {};
      I.op = op;
      I.dst = a9_dst_none();
      switch (I.op) {
      case AGX_APPLE9_VIR_MESH_CONTROL:
         I.srcs[0] = a9_kill(a9_gpr(0));
         I.srcs[1] = a9_kill(a9_gpr(1));
         I.srcs[0].half = 1;
         I.srcs[1].half = 1;
         I.nr_srcs = 2;
         break;
      case AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR:
      case AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL:
         I.nr_srcs = 2;
         I.srcs[0] = a9_kill(a9_gpr(0));
         I.srcs[1] = a9_kill(a9_gpr(1));
         break;
      case AGX_APPLE9_VIR_COVERAGE:
         I.nr_srcs = 1;
         I.srcs[0] = a9_kill(a9_pub(0));
         break;
      case AGX_APPLE9_VIR_DEPTH_STORE:
         I.nr_srcs = 2;
         I.srcs[0] = a9_kill(a9_pub(0));
         I.srcs[1] = a9_kill(a9_pub(1));
         I.immediate = 7;
         break;
      case AGX_APPLE9_VIR_TILE_ACCESS:
      case AGX_APPLE9_VIR_TILE_FENCE:
         I.immediate = 1;
         break;
      default:
         break;
      }
      agx_apple9_packed_instruction packed = {};
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, nullptr));
      EXPECT_TRUE(agx_apple9_instr_requires_prior_completion(&I));
   }
}

/* Exercise the physical dependency pass through normal shared allocation.
 * U0 produces no GPR and must never acquire a fabricated encoded output tag. */
class Apple9MeshCompletion : public ::testing::Test {
protected:
   nir_builder b;
   nir_block logical[8] = {};
   agx_apple9_vir_program p;
   std::vector<agx_apple9_block *> blocks;

   void SetUp() override
   {
      b = nir_builder_init_simple_shader(MESA_SHADER_MESH, &apple9_nir_options,
                                         "mesh_fixed_producer");
      agx_apple9_vir_init(&p);
      begin(0);
   }

   void TearDown() override
   {
      agx_apple9_vir_finish(&p);
      ralloc_free(b.shader);
   }

   void begin(unsigned index)
   {
      while (blocks.size() <= index) {
         auto block = agx_apple9_block_create(&p);
         block->nir = &logical[blocks.size()];
         blocks.push_back(block);
      }
      agx_apple9_block_begin(&p, blocks[index]);
   }

   uint32_t imm(unsigned x)
   {
      return agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, x);
   }

   void control()
   {
      auto count = imm(1), auxiliary = imm(3);
      ASSERT_TRUE(a9_mesh_control(&p, count, auxiliary, true));
   }

   void fence()
   {
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_DEVICE_FENCE,
         nullptr, 0, 0));
   }

   void wait(unsigned mask)
   {
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_WAIT, nullptr, 0, mask));
   }

   void submit(bool channel)
   {
      uint32_t pair[] = {imm(3), imm(0)};
      ASSERT_TRUE(a9_mesh_submit(&p, pair, channel, false));
   }

   void allocate(unsigned expected_waits)
   {
      allocate(std::vector<unsigned>(expected_waits, 0x01));
   }

   void allocate(std::initializer_list<unsigned> expected_waits)
   {
      allocate(std::vector<unsigned>(expected_waits));
   }

   void allocate(const std::vector<unsigned> &expected_waits)
   {
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << reason;
      unsigned waits = 0;
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         const auto *I = a9_test_instr(&p, i);
         agx_apple9_packed_instruction packed = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(I, &packed,
                                                   &reason)) << reason;
         if (I->op == AGX_APPLE9_VIR_WAIT) {
            ASSERT_LT(waits, expected_waits.size());
            EXPECT_EQ(I->immediate, expected_waits[waits++]);
         }
         if (I->op == AGX_APPLE9_VIR_MESH_CONTROL) {
            EXPECT_FALSE(a9_dst_valid(I->dst));
            EXPECT_EQ(I->dst.comps, 0u);
            EXPECT_EQ(I->producer_scoreboard_slot, 1u);
         }
      }
      EXPECT_EQ(waits, expected_waits.size());
   }

   void folded_into(enum agx_apple9_vir_opcode op, unsigned occurrence = 0,
                    unsigned slot = 1)
   {
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         const auto *I = a9_test_instr(&p, i);
         if (I->op != op || occurrence--)
            continue;
         EXPECT_EQ(I->wait_mask, agx_apple9_slot_mask(slot));
         return;
      }
      FAIL() << "missing consumer " << op;
   }

   void wait_before(enum agx_apple9_vir_opcode op, unsigned occurrence = 0)
   {
      for (unsigned i = 0; i < p.instruction_count; ++i) {
         if (a9_test_instr(&p, i)->op != op || occurrence--)
            continue;
         ASSERT_GT(i, 0u);
         EXPECT_EQ(a9_test_instr(&p, i - 1)->op, AGX_APPLE9_VIR_WAIT);
         EXPECT_EQ(a9_test_instr(&p, i - 1)->immediate, 0x01u);
         return;
      }
      FAIL() << "missing consumer " << op;
   }

   void rejected(const char *expected)
   {
      const char *reason = nullptr;
      EXPECT_FALSE(agx_apple9_validate_vir_allocation(&p, &reason));
      EXPECT_STREQ(reason, expected);
      EXPECT_FALSE(agx_apple9_allocate_shared(&p, &reason));
      EXPECT_STREQ(reason, expected);
      EXPECT_FALSE(p.dependencies_finalized);
   }
};

TEST_F(Apple9MeshCompletion, FenceRetiresResultlessControl)
{
   control();
   fence();
   allocate(0);
   folded_into(AGX_APPLE9_VIR_DEVICE_FENCE);
}

TEST_F(Apple9MeshCompletion, SubmitsRetireControlOnlyOnce)
{
   control();
   submit(true);
   submit(false);
   allocate(0);
   folded_into(AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL);
   folded_into(AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR, 0, 0);
}

TEST_F(Apple9MeshCompletion, ScalarSubmitRetiresControl)
{
   control();
   submit(false);
   allocate(0);
   folded_into(AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR);
}

TEST_F(Apple9MeshCompletion, AlreadyRetiredControlDoesNotWaitAgain)
{
   control();
   fence();
   logical[0].successors[0] = &logical[1];
   begin(1);
   submit(true);
   fence();
   submit(false);
   allocate(0);
   folded_into(AGX_APPLE9_VIR_DEVICE_FENCE, 0, 1);
   folded_into(AGX_APPLE9_VIR_DEVICE_FENCE, 1, 0);
}

TEST_F(Apple9MeshCompletion, RepeatedControlIsACompileError)
{
   control();
   control();
   submit(false);
   rejected("Apple9 multiple MESH_CONTROL instructions are unsafe");
}

TEST_F(Apple9MeshCompletion, FullyWaitedRepeatedControlIsACompileError)
{
   control();
   wait(0x3f);
   control();
   wait(0x3f);
   rejected("Apple9 multiple MESH_CONTROL instructions are unsafe");
}

TEST_F(Apple9MeshCompletion, ControlInBothBranchArmsIsACompileError)
{
   logical[0].successors[0] = &logical[1];
   logical[0].successors[1] = &logical[2];
   logical[1].successors[0] = &logical[3];
   logical[2].successors[0] = &logical[3];
   begin(1);
   control();
   begin(2);
   control();
   begin(3);
   submit(false);
   rejected("Apple9 multiple MESH_CONTROL instructions are unsafe");
}

TEST_F(Apple9MeshCompletion, RetiredControlInBothBranchArmsIsACompileError)
{
   logical[0].successors[0] = &logical[1];
   logical[0].successors[1] = &logical[2];
   logical[1].successors[0] = &logical[3];
   logical[2].successors[0] = &logical[3];
   begin(1);
   control();
   fence();
   begin(2);
   control();
   fence();
   begin(3);
   submit(false);
   rejected("Apple9 multiple MESH_CONTROL instructions are unsafe");
}

TEST_F(Apple9MeshCompletion, SkippedChannelScopeRetiresAtScalarJoin)
{
   control();
   logical[0].successors[0] = &logical[1];
   logical[0].successors[1] = &logical[2];
   logical[1].successors[0] = &logical[2];
   begin(1);
   submit(true);
   begin(2);
   submit(false);
   allocate(0);
   folded_into(AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL);
   folded_into(AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR);
}

TEST_F(Apple9MeshCompletion, JoinRetiresThePathBypassingAnEarlierFence)
{
   control();
   logical[0].successors[0] = &logical[1];
   logical[0].successors[1] = &logical[2];
   logical[1].successors[0] = &logical[3];
   logical[2].successors[0] = &logical[3];
   begin(1);
   fence();
   begin(2);
   begin(3);
   fence();
   submit(false);
   allocate(0);
   folded_into(AGX_APPLE9_VIR_DEVICE_FENCE, 0, 1);
   folded_into(AGX_APPLE9_VIR_DEVICE_FENCE, 1, 1);
}

TEST_F(Apple9MeshCompletion, ControlInBackedgeIsACompileError)
{
   logical[0].successors[0] = &logical[1];
   logical[1].successors[0] = &logical[1];
   logical[1].successors[1] = &logical[2];
   begin(1);
   control();
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_JMP_EXEC_ANY,
      nullptr, 0, 0));
   agx_apple9_last_instr(&p)->u.cf.branch_target = blocks[1];
   begin(2);
   submit(false);
   rejected("Apple9 MESH_CONTROL inside a loop is unsafe");
}

TEST_F(Apple9MeshCompletion, ControlInNestedNirLoopIsACompileError)
{
   nir_loop *loop = nir_push_loop(&b);
   nir_push_if(&b, nir_imm_true(&b));
   blocks[0]->nir = nir_cursor_current_block(b.cursor);
   control();
   nir_pop_if(&b, nullptr);
   nir_pop_loop(&b, loop);
   rejected("Apple9 MESH_CONTROL inside a loop is unsafe");
}

TEST_F(Apple9MeshCompletion, ControlBeforeLoopRemainsValid)
{
   control();
   logical[0].successors[0] = &logical[1];
   logical[1].successors[0] = &logical[1];
   logical[1].successors[1] = &logical[2];
   begin(1);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_JMP_EXEC_ANY,
      nullptr, 0, 0));
   agx_apple9_last_instr(&p)->u.cf.branch_target = blocks[1];
   begin(2);
   submit(true);
   allocate(1);
   folded_into(AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL, 0, 0);
}

TEST_F(Apple9MeshCompletion, FlexibleGetSrAvoidsPendingControlSlots)
{
   control();
   auto value = agx_apple9_vir_emit(
      &p, AGX_APPLE9_VIR_GET_SR, nullptr, 0, 0x10dd);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_STORE_UNIFORM,
      &value, 1, 0));
   submit(false);
   allocate(0);
   agx_apple9_foreach_instr_global(&p, _b, I) {
      if (I->op == AGX_APPLE9_VIR_GET_SR) {
         EXPECT_GE(I->producer_scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_3);
         EXPECT_LE(I->producer_scoreboard_slot, AGX_APPLE9_SCOREBOARD_SLOT_6);
      }
   }
}

TEST_F(Apple9MeshCompletion, PendingControlExcludesSlotsOneAndTwo)
{
   control();
   auto index = imm(0);
   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
   };
   uint32_t values[4];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      values[i] = agx_apple9_vir_emit_device_load(&p, i + 1, index, &contract);
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_STORE_UNIFORM,
         &values[i], 1, i));
   fence();
   allocate(0);
   unsigned slots = 0, loads = 0;
   bool retired = false;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *I = a9_test_instr(&p, i);
      retired |= I->op == AGX_APPLE9_VIR_WAIT ||
                 (I->wait_mask & agx_apple9_slot_mask(1)) != 0;
      if (I->op != AGX_APPLE9_VIR_DEVICE_LOAD)
         continue;
      EXPECT_FALSE(retired);
      ASSERT_GE(I->producer_scoreboard_slot, 3u);
      ASSERT_LE(I->producer_scoreboard_slot, 6u);
      unsigned bit = BITFIELD_BIT(I->producer_scoreboard_slot - 1);
      EXPECT_EQ(slots & bit, 0u);
      slots |= bit;
      ++loads;
   }
   EXPECT_EQ(loads, 4u);
   EXPECT_EQ(slots, 0x3cu);
   folded_into(AGX_APPLE9_VIR_DEVICE_FENCE);
}

/* U0 reserves slots 1 and 2; once 3..6 are taken, a further load joins one
 * of those instead of retiring U0 to reuse its selectors. */
TEST_F(Apple9MeshCompletion, ExhaustionJoinsLoadsWithoutReusingControlSlots)
{
   control();
   auto index = imm(0);
   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
   };
   uint32_t values[5];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      values[i] = agx_apple9_vir_emit_device_load(&p, i + 1, index, &contract);
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_STORE_UNIFORM,
         &values[i], 1, i));
   fence();
   allocate(0);
   unsigned slots = 0, loads = 0, waits = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *I = a9_test_instr(&p, i);
      waits += I->op == AGX_APPLE9_VIR_WAIT;
      if (I->op != AGX_APPLE9_VIR_DEVICE_LOAD)
         continue;
      EXPECT_EQ(waits, 0u);
      ASSERT_GE(I->producer_scoreboard_slot, 3u);
      ASSERT_LE(I->producer_scoreboard_slot, 6u);
      unsigned bit = BITFIELD_BIT(I->producer_scoreboard_slot - 1);
      EXPECT_EQ(slots & bit, loads < 4 ? 0u : bit);
      slots |= bit;
      ++loads;
   }
   EXPECT_EQ(slots, 0x3cu);
   EXPECT_EQ(loads, 5u);
   folded_into(AGX_APPLE9_VIR_DEVICE_FENCE);
}

TEST_F(Apple9MeshCompletion, JoinedSlotOneResultAndControlFoldTogether)
{
   /* The load dominates both arms. One arm bypasses U0 and keeps its result
    * pending; the other retires it at U0 and issues the fixed producer.
    * The join must satisfy both possible obligations before reading it. */
   auto index = imm(0);
   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
   };
   /* Occupy descending slots 6..2 so `joined` lands on slot 1. */
   uint32_t fillers[5];
   for (unsigned k = 0; k < 5; ++k)
      fillers[k] = agx_apple9_vir_emit_device_load(&p, 1 + k, index, &contract);
   auto joined = agx_apple9_vir_emit_device_load(&p, 6, index, &contract);
   for (unsigned k = 0; k < 5; ++k)
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_STORE_UNIFORM,
         &fillers[k], 1, k));
   logical[0].successors[0] = &logical[1];
   logical[0].successors[1] = &logical[2];
   logical[1].successors[0] = &logical[3];
   logical[2].successors[0] = &logical[3];
   begin(1);
   begin(2);
   control();
   begin(3);
   uint32_t src[] = {joined, imm(0x1234)};
   auto result = agx_apple9_vir_emit(
      &p, AGX_APPLE9_VIR_IXOR, src, 2, 0);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_STORE_UNIFORM,
      &result, 1, 5));
   fence();
   allocate(0);
   unsigned loads = 0, consumers = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      const auto *I = a9_test_instr(&p, i);
      if (I->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
         EXPECT_EQ(I->producer_scoreboard_slot, 6u - loads++);
      }
      if (I->op == AGX_APPLE9_VIR_IXOR) {
         EXPECT_EQ(I->wait_mask, agx_apple9_slot_mask(AGX_APPLE9_SCOREBOARD_SLOT_1));
         ++consumers;
      }
   }
   EXPECT_EQ(loads, 6u);
   EXPECT_EQ(consumers, 1u);
   folded_into(AGX_APPLE9_VIR_MESH_CONTROL, 0, 1);
   folded_into(AGX_APPLE9_VIR_IXOR);
}

TEST_F(Apple9MeshCompletion, EndOfProgramDrainsControl)
{
   control();
   allocate(1);
   ASSERT_GT(p.instruction_count, 0u);
   EXPECT_EQ(agx_apple9_last_instr(&p)->op, AGX_APPLE9_VIR_WAIT);
}

TEST_F(Apple9MeshCompletion, StoreAndForwardExecScopeLeaveControlPending)
{
   control();
   auto index = imm(0), value = imm(123);
   ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, index, &value, 1, 32));
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_EXEC_MASK_PUSH,
      nullptr, 0, AGX_APPLE9_EXEC_MASK_PREDICATE(0)));
   logical[0].successors[0] = &logical[1];
   begin(1);
   submit(true);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_EXEC_MASK_POP,
      nullptr, 0, 0));
   allocate(0);
   folded_into(AGX_APPLE9_VIR_DEVICE_STORE, 0, 0);
   folded_into(AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL);
}

TEST_F(Apple9MeshCompletion, HaltBeforeSubmitRetiresControl)
{
   control();
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_HALT, nullptr, 0, 0));
   allocate(1);
   wait_before(AGX_APPLE9_VIR_HALT);
}

TEST_F(Apple9MeshCompletion, ExplicitSlotOneWaitRetiresControl)
{
   control();
   wait(1);
   submit(true);
   allocate({1});
   folded_into(AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL, 0, 0);
}

TEST_F(Apple9MeshCompletion, ExplicitSlotTwoWaitRetiresControl)
{
   control();
   wait(2);
   submit(true);
   allocate({2});
   folded_into(AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL, 0, 0);
}

TEST_F(Apple9MeshCompletion, WrongSlotWaitLeavesControlPending)
{
   control();
   wait(4);
   submit(true);
   allocate({4});
   folded_into(AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL);
}

TEST_F(Apple9MeshCompletion, JoinedSlotOneLoadSurvivesSlotTwoControlWait)
{
   auto index = imm(0);
   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
   };
   uint32_t fillers[5];
   for (unsigned k = 0; k < 5; ++k)
      fillers[k] = agx_apple9_vir_emit_device_load(&p, 1 + k, index, &contract);
   logical[0].successors[0] = &logical[1];
   begin(1);
   auto joined = agx_apple9_vir_emit_device_load(&p, 6, index, &contract);
   for (unsigned k = 0; k < 5; ++k)
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_STORE_UNIFORM,
         &fillers[k], 1, k));
   logical[1].successors[0] = &logical[2];
   logical[1].successors[1] = &logical[3];
   logical[2].successors[0] = &logical[4];
   logical[3].successors[0] = &logical[4];
   begin(2);
   begin(3);
   control();
   begin(4);
   wait(2);
   uint32_t src[] = {joined, imm(0x1234)};
   auto result = agx_apple9_vir_emit(
      &p, AGX_APPLE9_VIR_IXOR, src, 2, 0);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_STORE_UNIFORM,
      &result, 1, 5));
   submit(true);
   allocate({2});
   folded_into(AGX_APPLE9_VIR_MESH_CONTROL, 0, 1);
   folded_into(AGX_APPLE9_VIR_IXOR);
   folded_into(AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL, 0, 0);
}

TEST_F(Apple9MeshCompletion, JoinedSlotTwoLoadSurvivesSlotOneControlWait)
{
   auto index = imm(0);
   agx_apple9_device_load_contract contract = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
   };
   /* Occupy descending slots 6..3 so values[4] lands on slot 2. */
   uint32_t values[5];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      values[i] = agx_apple9_vir_emit_device_load(&p, i + 1, index, &contract);
   for (unsigned i = 0; i < 4; ++i)
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &p, AGX_APPLE9_VIR_STORE_UNIFORM,
         &values[i], 1, i));
   logical[0].successors[0] = &logical[1];
   logical[0].successors[1] = &logical[2];
   logical[1].successors[0] = &logical[3];
   logical[2].successors[0] = &logical[3];
   begin(1);
   begin(2);
   control();
   begin(3);
   wait(1);
   uint32_t src[] = {values[4], imm(0x1234)};
   auto result = agx_apple9_vir_emit(
      &p, AGX_APPLE9_VIR_IXOR, src, 2, 0);
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_STORE_UNIFORM,
      &result, 1, 4));
   submit(true);
   allocate({1});
   folded_into(AGX_APPLE9_VIR_MESH_CONTROL, 0, 2);
   folded_into(AGX_APPLE9_VIR_IXOR, 0, 2);
   folded_into(AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL, 0, 0);
}

TEST(Apple9MeshIR, AuxiliaryClassRetainsLiveValueAndDetectsClobberMutation)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &apple9_nir_options, "mesh_auxiliary_preservation");
   nir_block logical = {};
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   auto block = agx_apple9_block_create(&p);
   block->nir = &logical;
   agx_apple9_block_begin(&p, block);
   auto zero = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, 0);
   agx_apple9_device_load_contract load = {
      .index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR,
      .flags = 0,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6,
   };
   auto a = agx_apple9_vir_emit_device_load(&p, 0, zero, &load);
   auto v = agx_apple9_vir_emit_device_load(&p, 1, zero, &load);
   ASSERT_TRUE(a9_mesh_control(&p, a, v, true));
   ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
      &p, AGX_APPLE9_VIR_STORE_UNIFORM, &v, 1, 0));
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << reason;
   ASSERT_TRUE(agx_apple9_validate_vir_allocation(&p, &reason)) << reason;

   /* Evaluate the actual allocated instructions twice. Only the second run
    * mutates U0's B effect to a destructive one. This must be observable: a
    * hidden allocator clobber copy would incorrectly mask the mutation. */
   uint32_t regs[2][AGX_APPLE9_GPR_COUNT] = {};
   uint32_t outputs[2] = {};
   unsigned controls = 0;
   for (unsigned i = 0; i < p.instruction_count; ++i) {
      auto *I = a9_test_instr(&p, i);
      for (unsigned m = 0; m < 2; ++m) {
         switch (I->op) {
         case AGX_APPLE9_VIR_IMM:
            regs[m][I->dst.value] = I->immediate;
            break;
         case AGX_APPLE9_VIR_DEVICE_LOAD:
            regs[m][I->dst.value] = I->immediate ? 3 : 1;
            break;
         case AGX_APPLE9_VIR_IOR:
            regs[m][I->dst.value] = regs[m][I->srcs[0].value] | regs[m][I->srcs[1].value];
            break;
         case AGX_APPLE9_VIR_IXOR:
            regs[m][I->dst.value] = regs[m][I->srcs[0].value] ^ regs[m][I->srcs[1].value];
            break;
         case AGX_APPLE9_VIR_WAIT:
            break;
         case AGX_APPLE9_VIR_MESH_CONTROL:
            EXPECT_FALSE(a9_src_live(I, 0));
            EXPECT_TRUE(a9_src_live(I, 1));
            EXPECT_EQ(regs[m][I->srcs[1].value], 3u);
            EXPECT_NE(I->srcs[0].value, I->srcs[1].value);
            regs[m][I->srcs[0].value] &= 0xffff0000u;
            if (m)
               regs[m][I->srcs[1].value] = 0xdeadbeef;
            else {
               ++controls;
               /* An out-of-class physical operand must still be rejected. */
               auto saved = I->srcs[1].value;
               I->srcs[1].value = AGX_APPLE9_GPR_COUNT;
               EXPECT_FALSE(agx_apple9_validate_vir_allocation(&p, &reason));
               I->srcs[1].value = saved;
               EXPECT_TRUE(agx_apple9_validate_vir_allocation(&p, &reason));
            }
            break;
         case AGX_APPLE9_VIR_STORE_UNIFORM:
            outputs[m] = regs[m][I->srcs[0].value];
            break;
         default:
            FAIL() << "unhandled allocated opcode " << I->op;
         }
      }
   }
   EXPECT_EQ(controls, 1u);
   EXPECT_EQ(outputs[0], 3u);
   EXPECT_EQ(outputs[1], 0xdeadbeefu);
   agx_apple9_vir_finish(&p);
   ralloc_free(b.shader);
}

TEST(Apple9MemEncoding, MultiSlotSharedPrivateAndSharedAtomicSlots1To6)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* SHARED_LOAD: byte 9 = 0x08 | (slot - 1) for slots 1..6. */
   for (unsigned slot = 1; slot <= 6; ++slot) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_SHARED_LOAD;
      I.dst = a9_dst_gpr(4, 1);
      I.nr_srcs = 1;
      I.srcs[0] = a9_kill(a9_gpr(5));
      I.immediate = 2;
      I.producer_scoreboard_slot = slot;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 14u);
      EXPECT_EQ(packed.bytes[0], 0x67u);
      EXPECT_EQ(packed.bytes[8], 0x44u);
      EXPECT_EQ(packed.bytes[9], 0x08u | (slot - 1));
      EXPECT_EQ(packed.bytes[11], 0xc0u);
      EXPECT_EQ(packed.bytes[12], 0x08u);
   }
   for (unsigned bad : {0u, 7u}) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_SHARED_LOAD;
      I.dst = a9_dst_gpr(4, 1);
      I.nr_srcs = 1;
      I.srcs[0] = a9_kill(a9_gpr(5));
      I.producer_scoreboard_slot = bad;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, &packed, &reason));
   }

   /* PRIVATE_LOAD: byte 6 = 0x09 | ((s & 3) << 6), byte 7 = s >> 2. */
   for (unsigned slot = 1; slot <= 6; ++slot) {
      unsigned s = slot - 1;
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_PRIVATE_LOAD;
      I.dst = a9_dst_gpr(4, 1);
      I.nr_srcs = 1;
      I.srcs[0] = a9_kill(a9_gpr(5));
      I.immediate = 12;
      I.producer_scoreboard_slot = slot;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 12u);
      EXPECT_EQ(packed.bytes[0], 0x6fu);
      EXPECT_EQ(packed.bytes[6], (uint8_t)(0x09u | ((s & 3u) << 6)));
      EXPECT_EQ(packed.bytes[7], (uint8_t)(s >> 2));
   }
   for (unsigned bad : {0u, 7u}) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_PRIVATE_LOAD;
      I.dst = a9_dst_gpr(4, 1);
      I.nr_srcs = 1;
      I.srcs[0] = a9_kill(a9_gpr(5));
      I.producer_scoreboard_slot = bad;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, &packed, &reason));
   }

   /* SHARED_ATOMIC: byte 8 = 0x10 | (slot << 1) for slots 1..6. */
   for (unsigned slot = 1; slot <= 6; ++slot) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_SHARED_ATOMIC;
      I.dst = a9_dst_gpr(4, 1);
      I.u.mem.components = 1;
      I.u.mem.atomic_op = AGX_APPLE9_ATOMIC_ADD;
      I.nr_srcs = 2;
      I.srcs[0] = a9_kill(a9_gpr(5));
      I.srcs[1] = a9_kill(a9_gpr(6));
      I.immediate = 2;
      I.producer_scoreboard_slot = slot;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 12u);
      EXPECT_EQ(packed.bytes[0], 0x67u);
      EXPECT_EQ(packed.bytes[8], (uint8_t)(0x10u | (slot << 1)));
   }
   for (unsigned bad : {0u, 7u}) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_SHARED_ATOMIC;
      I.dst = a9_dst_gpr(4, 1);
      I.u.mem.components = 1;
      I.u.mem.atomic_op = AGX_APPLE9_ATOMIC_ADD;
      I.nr_srcs = 2;
      I.srcs[0] = a9_kill(a9_gpr(5));
      I.srcs[1] = a9_kill(a9_gpr(6));
      I.producer_scoreboard_slot = bad;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&I, &packed, &reason));
   }
}

TEST(Apple9MemEncoding, VectorSharedLoadAndStoreUint2Uint4)
{
   /* Data tuple at r4..r7, index at r8. */
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   for (unsigned comps : {2u, 4u}) {
      const uint8_t exp_b8 = comps == 2 ? 0x64u : 0x5cu;
      const uint8_t exp_ld11 = 0x00u;
      const uint8_t exp_ld12 = comps == 2 ? 0x09u : 0x08u;
      const uint8_t exp_st11 = comps == 2 ? 0x40u : 0x00u;
      const uint8_t exp_st12 = 0x02u;

      for (unsigned slot = 1; slot <= 6; ++slot) {
         agx_apple9_vir_instr ld = {};
         ld.op = AGX_APPLE9_VIR_SHARED_LOAD;
         ld.dst = a9_dst_gpr(4, comps);
         ld.u.mem.components = comps;
         ld.nr_srcs = 1;
         ld.srcs[0] = a9_kill(a9_gpr(8)); /* r8 */
         ld.immediate = 2;
         ld.producer_scoreboard_slot = slot;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ld, &packed, &reason))
            << (reason ?: "");
         ASSERT_EQ(packed.length, 14u);
         EXPECT_EQ(packed.bytes[0], 0x67u);
         EXPECT_EQ(packed.bytes[3], 4u << 1);
         EXPECT_EQ(packed.bytes[4], 2u << 2);
         EXPECT_EQ(packed.bytes[5], 8u << 2);
         EXPECT_EQ(packed.bytes[6], 0x80u); /* index last use */
         EXPECT_EQ(packed.bytes[8], exp_b8);
         EXPECT_EQ(packed.bytes[9], 0x08u | (slot - 1));
         EXPECT_EQ(packed.bytes[11], exp_ld11);
         EXPECT_EQ(packed.bytes[12], exp_ld12);
      }

      agx_apple9_vir_instr st = {};
      a9_src st_ext[5] = {};
      st.op = AGX_APPLE9_VIR_SHARED_STORE;
      st.dst = a9_dst_none();
      st.u.mem.components = comps;
      st.nr_srcs = comps + 1;
      if (st.nr_srcs > A9_INLINE_SRCS)
         st.ext_srcs = st_ext;
      for (unsigned c = 0; c < comps; ++c)
         *a9_src_ptr(&st, c) = a9_kill(a9_gpr(4 + c));
      *a9_src_ptr(&st, comps) = a9_gpr(8); /* r8, index retained */
      st.immediate = 2;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&st, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 14u);
      EXPECT_EQ(packed.bytes[0], 0xe7u);
      EXPECT_EQ(packed.bytes[3], 4u << 1);
      EXPECT_EQ(packed.bytes[4], 2u << 2);
      EXPECT_EQ(packed.bytes[5], 8u << 2);
      EXPECT_EQ(packed.bytes[6], 0x00u); /* index retained */
      EXPECT_EQ(packed.bytes[8], exp_b8);
      EXPECT_EQ(packed.bytes[9], 0x02u);
      EXPECT_EQ(packed.bytes[11], exp_st11);
      EXPECT_EQ(packed.bytes[12], exp_st12);

      /* Reject non-adjacent data tuple on store. */
      *a9_src_ptr(&st, 1) = a9_kill(a9_gpr(6));
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&st, &packed, &reason));
      /* Accept high GPR tuple in r64..r95 with high index register. */
      for (unsigned c = 0; c < comps; ++c)
         *a9_src_ptr(&st, c) = a9_kill(a9_gpr(72 + c));
      *a9_src_ptr(&st, comps) = a9_gpr(75);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&st, &packed, &reason))
         << (reason ?: "");
      EXPECT_EQ(packed.bytes[3], 72u << 1);
      EXPECT_EQ(packed.bytes[5], (75u & 63u) << 2);
      EXPECT_EQ(packed.bytes[6], 0x01u); /* bit 0 = index>>6, retained */

      /* Reject overflowing r95 boundary. */
      for (unsigned c = 0; c < comps; ++c)
         *a9_src_ptr(&st, c) = a9_kill(a9_gpr(95 + c));
      *a9_src_ptr(&st, comps) = a9_gpr(8);
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&st, &packed, &reason));
   }
}

TEST(Apple9MemEncoding, NativeImageWrite3DCube16BitFragmentAndFences)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* Test 2D, 3D, Cube, 16-bit, Fragment, and publication base p40. */
   struct {
      unsigned dim;
      unsigned bits;
      unsigned integer;
      bool fragment;
      unsigned base;
      uint8_t exp_b5;
      uint8_t exp_b9;
      uint8_t exp_b13;
      uint8_t exp_b14;
   } cases[] = {
      {0, 32, 0, false, 40, 0x40, 0x04, 0x3a, 0x89},
      {0, 16, 0, false, 32, 0x40, 0x04, 0x2a, 0x89},
      {0, 16, 1, false, 24, 0x40, 0x04, 0x0a, 0x89},
      {3, 32, 0, false, 16, 0x40, 0x08, 0x3a, 0x89},
      {1, 32, 0, false, 8,  0x40, 0x0c, 0x3a, 0x89},
      {0, 32, 0, true,  0,  0x40, 0x04, 0x3a, 0x89},
      {3, 32, 0, true,  40, 0x40, 0x08, 0x3a, 0x89},
      {0, 16, 0, true,  0,  0x40, 0x04, 0x2a, 0x89},
      {0, 16, 1, true,  0,  0x40, 0x04, 0x0a, 0x89},
      {2, 32, 1, true,  16, 0x00, 0x04, 0x1a, 0x89},
   };
   for (const auto &c : cases) {
      agx_apple9_vir_instr I = {};
      a9_src ext[10] = {};
      I.op = AGX_APPLE9_VIR_IMAGE_STORE;
      I.dst = a9_dst_none();
      const unsigned pub_count =
         (c.dim == 0 && c.bits == 16) ? 4u : 8u;
      I.nr_srcs = pub_count + 2u;
      I.ext_srcs = ext;
      I.u.tex.dimension = c.dim;
      I.u.tex.image_bits = c.bits;
      I.immediate = c.integer;
      I.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_2;
      for (unsigned i = 0; i < pub_count; ++i)
         ext[i] = a9_kill(a9_pub(c.base + i));
      ext[pub_count] = a9_kill(a9_gpr(10));
      ext[pub_count + 1] = a9_kill(a9_gpr(11));
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 16u);
      EXPECT_EQ(packed.bytes[0], 0xd7u);
      EXPECT_EQ(packed.bytes[3], (uint8_t)(c.base << 1));
      EXPECT_EQ(packed.bytes[5], c.exp_b5);
      EXPECT_EQ(packed.bytes[9], c.exp_b9);
      EXPECT_EQ(packed.bytes[12], 0x89u);
      EXPECT_EQ(packed.bytes[13], c.exp_b13);
      EXPECT_EQ(packed.bytes[14], c.exp_b14);
   }

   /* 16-bit 2D parameter tuple expands to 4 VIR_PUB_MOVs (4-aligned) across cr0..cr252. */
   {
      agx_apple9_vir_instr p16 = {};
      p16.op = AGX_APPLE9_VIR_PUBLICATION_TUPLE;
      p16.u.pub.layout = AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE_16;
      p16.dst = a9_dst_pub(4, 4);
      p16.nr_srcs = 4;
      for (unsigned i = 0; i < 4; ++i)
         p16.srcs[i] = a9_kill(a9_gpr(2 + i));
      uint8_t bytes[64];
      unsigned len = 0, ninstrs = 0;
      ASSERT_TRUE(a9_test_expand_and_pack(&p16, bytes, sizeof(bytes), &len, &ninstrs, &reason))
         << (reason ?: "");
      EXPECT_EQ(ninstrs, 4u);
      EXPECT_EQ(len, 16u);
      p16.dst.value = 68;
      ASSERT_TRUE(a9_test_expand_and_pack(&p16, bytes, sizeof(bytes), &len, &ninstrs, &reason))
         << (reason ?: "");
      EXPECT_EQ(ninstrs, 4u);
      EXPECT_EQ(len, 40u);
      p16.dst.value = 252;
      ASSERT_TRUE(a9_test_expand_and_pack(&p16, bytes, sizeof(bytes), &len, &ninstrs, &reason))
         << (reason ?: "");
      EXPECT_EQ(ninstrs, 4u);
      EXPECT_EQ(len, 40u);
      p16.dst.value = 6; /* Misaligned (must be 4-aligned). */
      EXPECT_FALSE(a9_test_expand_and_pack(&p16, bytes, sizeof(bytes), &len, &ninstrs, &reason));
   }

   /* Fragment, workgroup, and multi-slot texture fences (bits 12..17). */
   const struct {
      enum agx_apple9_fence_mode mode;
      uint8_t wait_mask;
      uint8_t expected[6];
   } fences[] = {
      {AGX_APPLE9_FENCE_IMAGE_WRITE, 0x00, {0x07, 0x04, 0x54, 0x50, 0x06, 0x00}},
      {AGX_APPLE9_FENCE_IMAGE_WRITE, 0x03, {0x07, 0x34, 0x54, 0x50, 0x06, 0x00}},
      {AGX_APPLE9_FENCE_IMAGE_WRITE, 0x1e, {0x07, 0xe4, 0x55, 0x50, 0x06, 0x00}},
      {AGX_APPLE9_FENCE_IMAGE_WRITE, 0x3f, {0x07, 0xf4, 0x57, 0x50, 0x06, 0x00}},
      {AGX_APPLE9_FENCE_IMAGE_WRITE_FS, 0x00, {0x07, 0x04, 0x64, 0x50, 0x06, 0x00}},
      {AGX_APPLE9_FENCE_IMAGE_WRITE_FS, 0x02, {0x07, 0x24, 0x64, 0x50, 0x06, 0x00}},
      {AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP, 0x00, {0x07, 0x04, 0x54, 0x51, 0x0e, 0x00}},
      {AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP, 0x06, {0x07, 0x64, 0x54, 0x51, 0x0e, 0x00}},
      {AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP, 0x00, {0x07, 0x04, 0x54, 0xd1, 0x0e, 0x00}},
      {AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP, 0x15, {0x07, 0x54, 0x55, 0xd1, 0x0e, 0x00}},
      {AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP_MEM, 0x06, {0x07, 0x64, 0x54, 0x50, 0x0e, 0x00}},
      {AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP_MEM, 0x00, {0x07, 0x04, 0x54, 0xd0, 0x0e, 0x00}},
   };
   for (const auto &f : fences) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_DEVICE_FENCE;
      I.dst = a9_dst_none();
      I.immediate = f.mode;
      I.wait_mask = f.wait_mask;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 6u);
      EXPECT_EQ(memcmp(packed.bytes, f.expected, 6), 0);
   }

   /* Scope-matched workgroup barriers (0x0961, 0x0941, 0x0885) and zero-byte
    * compiler barrier. */
   const struct {
      enum agx_apple9_workgroup_barrier_mode mode;
      uint8_t expected[6];
   } wg_bars[] = {
      {AGX_APPLE9_WORKGROUP_BARRIER_SHARED, {0x07, 0x04, 0x54, 0x61, 0x09, 0x00}},
      {AGX_APPLE9_WORKGROUP_BARRIER_NONE,   {0x07, 0x04, 0x54, 0x41, 0x09, 0x00}},
      {AGX_APPLE9_WORKGROUP_BARRIER_DEVICE, {0x07, 0x04, 0x54, 0x85, 0x08, 0x00}},
   };
   for (const auto &wb : wg_bars) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_WORKGROUP_BARRIER;
      I.dst = a9_dst_none();
      I.immediate = wb.mode;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 6u);
      EXPECT_EQ(memcmp(packed.bytes, wb.expected, 6), 0);
   }
   {
      agx_apple9_vir_instr cb = {};
      cb.op = AGX_APPLE9_VIR_DEVICE_FENCE;
      cb.dst = a9_dst_none();
      cb.immediate = AGX_APPLE9_FENCE_COMPILER_BARRIER;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&cb, &packed, &reason))
         << (reason ?: "");
      EXPECT_EQ(packed.length, 0u);
   }
   /* EXEC_MASK_PUSH wait folding (Metal: 0f 15 54 21 / 0f 05 56 21). */
   {
      agx_apple9_vir_instr push = {};
      push.op = AGX_APPLE9_VIR_EXEC_MASK_PUSH;
      push.dst = a9_dst_none();
      push.immediate = AGX_APPLE9_EXEC_MASK_SOURCE(0) | AGX_APPLE9_EXEC_MASK_INVERT;
      push.wait_mask = agx_apple9_slot_mask(AGX_APPLE9_SCOREBOARD_SLOT_1);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&push, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_slot1[] = {0x0f, 0x15, 0x54, 0x21};
      ASSERT_EQ(packed.length, 4u);
      EXPECT_EQ(memcmp(packed.bytes, exp_slot1, 4), 0);
      push.wait_mask = agx_apple9_slot_mask(AGX_APPLE9_SCOREBOARD_SLOT_6);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&push, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_slot6[] = {0x0f, 0x05, 0x56, 0x21};
      ASSERT_EQ(packed.length, 4u);
      EXPECT_EQ(memcmp(packed.bytes, exp_slot6, 4), 0);
   }

   /* Verify agx_apple9_validate_vir_allocation() accepts all new barrier/fence
    * forms (0x0941, 0x0885, 0x0e50, 0x0ed0, 0-byte COMPILER_BARRIER) and folded
    * scoreboard waits on EXEC_MASK_PUSH. */
   {
      agx_apple9_vir_program vp;
      agx_apple9_vir_init(&vp);
      auto *blk = agx_apple9_block_create(&vp);
      ASSERT_NE(blk, nullptr);
      agx_apple9_block_begin(&vp, blk);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &vp, AGX_APPLE9_VIR_WORKGROUP_BARRIER,
         nullptr, 0, AGX_APPLE9_WORKGROUP_BARRIER_NONE));
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &vp, AGX_APPLE9_VIR_WORKGROUP_BARRIER,
         nullptr, 0, AGX_APPLE9_WORKGROUP_BARRIER_DEVICE));
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &vp, AGX_APPLE9_VIR_DEVICE_FENCE,
         nullptr, 0, AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP_MEM));
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &vp, AGX_APPLE9_VIR_DEVICE_FENCE,
         nullptr, 0, AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP_MEM));
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &vp, AGX_APPLE9_VIR_DEVICE_FENCE,
         nullptr, 0, AGX_APPLE9_FENCE_COMPILER_BARRIER));
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &vp, AGX_APPLE9_VIR_EXEC_MASK_PUSH,
         nullptr, 0, AGX_APPLE9_EXEC_MASK_SOURCE(0)));
      agx_apple9_last_instr(&vp)->wait_mask =
         agx_apple9_slot_mask(AGX_APPLE9_SCOREBOARD_SLOT_1);
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &vp, AGX_APPLE9_VIR_EXEC_MASK_POP,
         nullptr, 0, 0));
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(
         &vp, AGX_APPLE9_VIR_HALT, nullptr, 0, 0));
      vp.dependencies_finalized = true;
      reason = nullptr;
      EXPECT_TRUE(agx_apple9_validate_vir_allocation(&vp, &reason))
         << (reason ?: "");

      /* Negative contract checks: out-of-range wait_mask and non-zero
       * wait_mask on zero-byte COMPILER_BARRIER must fail cleanly. */
      a9_test_instr(&vp, 2)->wait_mask = 0x40;
      EXPECT_FALSE(agx_apple9_validate_vir_allocation(&vp, &reason));
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(a9_test_instr(&vp, 2),
                                                   &packed, &reason));
      a9_test_instr(&vp, 2)->wait_mask = 0;

      a9_test_instr(&vp, 3)->wait_mask = 0x01;
      EXPECT_TRUE(agx_apple9_validate_vir_allocation(&vp, &reason))
         << (reason ?: "");
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(a9_test_instr(&vp, 3),
                                                  &packed, &reason))
         << (reason ?: "");
      a9_test_instr(&vp, 3)->wait_mask = 0;

      a9_test_instr(&vp, 4)->wait_mask = 0x01;
      EXPECT_FALSE(agx_apple9_validate_vir_allocation(&vp, &reason));
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(a9_test_instr(&vp, 4),
                                                   &packed, &reason));
      a9_test_instr(&vp, 4)->wait_mask = 0;

      a9_test_instr(&vp, 2)->immediate = 99;
      EXPECT_FALSE(agx_apple9_validate_vir_allocation(&vp, &reason));
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(a9_test_instr(&vp, 2),
                                                   &packed, &reason));
      agx_apple9_vir_finish(&vp);
   }
}

TEST(Apple9MemEncoding, FullDimensionMinLodClampModes)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* Offset int2(1, -2): x=1, y=0xe (-2 in 4-bit signed) -> byte 9=0x08, byte 13=0x0e. */
   const uint16_t ofs_1_m2 = (1u & 0xfu) | ((0xeu & 0xfu) << 4);

   const struct {
      bool gradient;
      unsigned dim;
      bool bias;
      bool shadow;
      bool has_offset;
      uint16_t expected_mode;
   } cases[] = {
      {false, 3, false, false, false, 0x2180}, /* 3D min_lod */
      {false, 3, true,  false, false, 0x2190}, /* 3D bias+min_lod */
      {true,  3, false, false, false, 0x219c}, /* 3D grad+min_lod */
      {false, 1, false, false, false, 0x0810}, /* Cube min_lod */
      {false, 1, true,  false, false, 0x0814}, /* Cube bias+min_lod */
      {false, 4, false, false, false, 0x0c10}, /* Cube-array min_lod */
      {false, 0, false, true,  false, 0x0820}, /* Depth2D compare min_lod */
      {false, 0, true,  true,  false, 0x0824}, /* Depth2D compare bias+min_lod */
      {false, 2, false, true,  false, 0x0c20}, /* Depth2D-array compare min_lod */
      {false, 0, true,  false, true,  0x02c1}, /* 2D bias+min_lod+offset */
      {false, 2, true,  false, true,  0x03c1}, /* 2D-array bias+min_lod+offset */
   };

   for (const auto &c : cases) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_TEXTURE_SAMPLE;
      I.u.tex.form = c.gradient ? AGX_APPLE9_TEX_FORM_GRAD
                                  : AGX_APPLE9_TEX_FORM_LOD;
      I.dst = a9_dst_gpr(4, 4);
      I.nr_srcs = c.gradient ? 1 : 4;
      for (unsigned s = 0; s < I.nr_srcs; ++s)
         I.srcs[s] = a9_kill(a9_pub(s));
      I.u.tex.dimension = c.dim;
      I.immediate = c.bias ? 1 : 0;
      I.u.tex.shadow = c.shadow;
      I.u.tex.min_lod = true;
      I.u.tex.has_offset = c.has_offset;
      I.u.tex.offset = c.has_offset ? ofs_1_m2 : 0;
      I.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;

      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << "mode 0x" << std::hex << c.expected_mode << ": " << (reason ?: "");
      ASSERT_EQ(packed.length, 14u);
      uint16_t got_mode = packed.bytes[6] | (uint16_t(packed.bytes[7]) << 8);
      EXPECT_EQ(got_mode, c.expected_mode);
      EXPECT_EQ(packed.bytes[10], c.shadow ? 0x00u : 0x10u);
      if (c.has_offset) {
         EXPECT_EQ(packed.bytes[9], 0x08u);
         EXPECT_EQ(packed.bytes[13], 0x0eu);
      } else {
         EXPECT_EQ(agx_apple9_texture_mode(!c.gradient, c.gradient, c.bias,
                                           c.dim, c.shadow, true),
                   c.expected_mode);
      }
   }

   /* Verify agx_apple9_texture_offset_mode(0x0804) -> 0x02c1. */
   uint16_t ofs_mode = 0;
   EXPECT_TRUE(agx_apple9_texture_offset_mode(0x0804, &ofs_mode));
   EXPECT_EQ(ofs_mode, 0x02c1u);

   /* Verify 3D grad + min_lod parameter tuple packs 10 words (100 bytes). */
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   uint32_t zero = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, 0);
   uint32_t grad_srcs[10];
   for (unsigned i = 0; i < 10; ++i)
      grad_srcs[i] = zero;
   uint32_t res = a9_emit_tex_grad(&p, grad_srcs, 0, 0, 3,
                                                   false, true);
   ASSERT_NE(res, AGX_APPLE9_VREG_INVALID);
   agx_apple9_vir_instr *params = a9_test_instr(&p, p.instruction_count - 2);
   EXPECT_EQ(params->u.pub.layout, AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD_VOLUME_MIN_LOD);
   EXPECT_EQ(params->nr_srcs, 10u);
   EXPECT_EQ(params->dst.comps, 16u);
   params->dst = a9_dst_pub(0, 16);
   for (unsigned i = 0; i < 10; ++i)
      *a9_src_ptr(params, i) = a9_gpr(2);
   uint8_t pbytes[128];
   unsigned plen = 0, pninstrs = 0;
   ASSERT_TRUE(a9_test_expand_and_pack(params, pbytes, sizeof(pbytes),
                                       &plen, &pninstrs, &reason))
      << (reason ?: "");
   EXPECT_EQ(pninstrs, 10u);
   EXPECT_EQ(plen, 40u);
   agx_apple9_vir_finish(&p);
}

TEST(Apple9MemEncoding, NarrowAndVectorSharedMemoryAndHighGprs)
{
   struct {
      unsigned comps;
      unsigned bits;
      unsigned gprs;
      uint8_t b8;
      uint8_t ld11;
      uint8_t ld12;
      uint8_t st11;
      uint8_t st12;
   } cases[] = {
      {1, 8,  1, 0x84, 0x40, 0x08, 0x10, 0x02},
      {1, 16, 1, 0x04, 0x80, 0x08, 0x20, 0x02},
      {2, 16, 1, 0x24, 0xc0, 0x08, 0x30, 0x02},
      {4, 16, 2, 0x1c, 0x00, 0x09, 0x40, 0x02},
      {1, 32, 1, 0x44, 0xc0, 0x08, 0x30, 0x02},
      {2, 32, 2, 0x64, 0x00, 0x09, 0x40, 0x02},
      {3, 32, 3, 0x74, 0x00, 0x08, 0x00, 0x02},
      {4, 32, 4, 0x5c, 0x00, 0x08, 0x00, 0x02},
   };
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   for (const auto &c : cases) {
      agx_apple9_vir_instr ld = {};
      ld.op = AGX_APPLE9_VIR_SHARED_LOAD;
      ld.dst = a9_dst_gpr(72, c.gprs);
      ld.u.mem.bits = c.bits == 32 ? 0 : c.bits;
      ld.u.mem.components = c.comps;
      ld.nr_srcs = 1;
      ld.srcs[0] = a9_kill(a9_gpr(75)); /* r75 */
      ld.immediate = 2;
      ld.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ld, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 14u);
      EXPECT_EQ(packed.bytes[0], 0x67u);
      EXPECT_EQ(packed.bytes[1], 0x02u);
      EXPECT_EQ(packed.bytes[2], 0x54u);
      EXPECT_EQ(packed.bytes[3], 0x90u); /* r72 << 1 */
      EXPECT_EQ(packed.bytes[4], 0x08u); /* root 2 << 2 */
      EXPECT_EQ(packed.bytes[5], 0x2cu); /* (75 & 63) << 2 */
      EXPECT_EQ(packed.bytes[6], 0x81u); /* discard | (75 >> 6) */
      EXPECT_EQ(packed.bytes[8], c.b8);
      EXPECT_EQ(packed.bytes[9], 0x0du); /* slot 6 */
      EXPECT_EQ(packed.bytes[11], c.ld11);
      EXPECT_EQ(packed.bytes[12], c.ld12);

      agx_apple9_vir_instr st = {};
      a9_src st_ext[5] = {};
      st.op = AGX_APPLE9_VIR_SHARED_STORE;
      st.dst = a9_dst_none();
      st.u.mem.bits = c.bits == 32 ? 0 : c.bits;
      st.u.mem.components = c.comps;
      st.nr_srcs = c.gprs + 1;
      if (st.nr_srcs > A9_INLINE_SRCS)
         st.ext_srcs = st_ext;
      for (unsigned k = 0; k < c.gprs; ++k)
         *a9_src_ptr(&st, k) = a9_kill(a9_gpr(72 + k));
      *a9_src_ptr(&st, c.gprs) = a9_gpr(75); /* r75, index retained */
      st.immediate = 2;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&st, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 14u);
      EXPECT_EQ(packed.bytes[0], 0xe7u);
      EXPECT_EQ(packed.bytes[1], 0x02u);
      EXPECT_EQ(packed.bytes[2], 0x54u);
      EXPECT_EQ(packed.bytes[3], 0x90u);
      EXPECT_EQ(packed.bytes[4], 0x08u);
      EXPECT_EQ(packed.bytes[5], 0x2cu);
      EXPECT_EQ(packed.bytes[6], 0x01u); /* retained | (75 >> 6) */
      EXPECT_EQ(packed.bytes[8], c.b8);
      EXPECT_EQ(packed.bytes[9], 0x02u);
      EXPECT_EQ(packed.bytes[11], c.st11);
      EXPECT_EQ(packed.bytes[12], c.st12);
   }

   /* Shared atomic with high GPRs r76 = atomic_add(root=2, idx=r75, data=r73). */
   agx_apple9_vir_instr at = {};
   at.op = AGX_APPLE9_VIR_SHARED_ATOMIC;
   at.dst = a9_dst_gpr(76, 1);
   at.u.mem.components = 1;
   at.u.mem.atomic_op = AGX_APPLE9_ATOMIC_ADD;
   at.nr_srcs = 2;
   at.srcs[0] = a9_kill(a9_gpr(73));
   at.srcs[1] = a9_kill(a9_gpr(75));
   at.immediate = 2;
   at.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_5;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&at, &packed, &reason))
      << (reason ?: "");
   ASSERT_EQ(packed.length, 12u);
   EXPECT_EQ(packed.bytes[3], 76u);
   EXPECT_EQ(packed.bytes[4], 4u);
   EXPECT_EQ(packed.bytes[5], 73u);
   EXPECT_EQ(packed.bytes[6], 75u);
   EXPECT_EQ(packed.bytes[8], 0x1au);
}

TEST(Apple9MemEncoding, PrivateLoadStoreNarrowAndWideWithWait)
{
   struct {
      unsigned comps;
      unsigned bits;
      unsigned offset;
      uint8_t fmt;
      uint8_t ld_b9;
      uint8_t ld_b10;
      uint8_t st_b7;
      uint8_t st_b8;
      uint8_t st_b9;
   } cases[] = {
      {1, 8,  1,    0x21, 0x00, 0x02, 0x40, 0x00, 0x40},
      {1, 16, 0x11, 0x01, 0x80, 0x02, 0x40, 0x04, 0x50},
      {1, 32, 1,    0x09, 0x00, 0x03, 0x43, 0x00, 0x60},
      {2, 32, 2,    0x19, 0x80, 0x03, 0x80, 0x00, 0x70},
      {4, 32, 4,    0x17, 0x00, 0x02, 0x00, 0x01, 0x40},
   };
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   for (const auto &c : cases) {
      agx_apple9_vir_instr ld = {};
      ld.op = AGX_APPLE9_VIR_PRIVATE_LOAD;
      ld.dst = a9_dst_gpr(4, c.comps);
      ld.u.mem.bits = c.bits == 32 ? 0 : c.bits;
      ld.u.mem.components = c.comps;
      ld.nr_srcs = 1;
      ld.srcs[0] = a9_kill(a9_gpr(1)); /* r1 */
      ld.immediate = c.offset;
      ld.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
      ld.wait_mask = agx_apple9_slot_mask(AGX_APPLE9_SCOREBOARD_SLOT_1);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ld, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 12u);
      EXPECT_EQ(packed.bytes[0], 0x6fu);
      EXPECT_EQ(packed.bytes[1], 0x10u); /* wait slot 1 */
      EXPECT_EQ(packed.bytes[2], 0x54u);
      EXPECT_EQ(packed.bytes[3], 8u);
      EXPECT_EQ(packed.bytes[4], 2u);
      EXPECT_EQ(packed.bytes[6], uint8_t(c.fmt | 0x40u)); /* slot 6: s=5 */
      EXPECT_EQ(packed.bytes[7], 0x01u);
      EXPECT_EQ(packed.bytes[8], c.offset & 0xffu);
      EXPECT_EQ(packed.bytes[9], c.ld_b9);
      EXPECT_EQ(packed.bytes[10], c.ld_b10);

      agx_apple9_vir_instr st = {};
      a9_src st_ext[5] = {};
      st.op = AGX_APPLE9_VIR_PRIVATE_STORE;
      st.dst = a9_dst_none();
      st.u.mem.bits = c.bits == 32 ? 0 : c.bits;
      st.u.mem.components = c.comps;
      st.nr_srcs = c.comps + 1;
      if (st.nr_srcs > A9_INLINE_SRCS)
         st.ext_srcs = st_ext;
      for (unsigned k = 0; k < c.comps; ++k)
         *a9_src_ptr(&st, k) = a9_kill(a9_gpr(4 + k));
      *a9_src_ptr(&st, c.comps) = a9_kill(a9_gpr(1)); /* r1 */
      st.immediate = c.offset;
      st.wait_mask = agx_apple9_slot_mask(AGX_APPLE9_SCOREBOARD_SLOT_2);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&st, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 10u);
      EXPECT_EQ(packed.bytes[0], 0xefu);
      EXPECT_EQ(packed.bytes[1], 0x20u); /* wait slot 2 */
      EXPECT_EQ(packed.bytes[2], 0x54u);
      EXPECT_EQ(packed.bytes[6], c.fmt);
      EXPECT_EQ(packed.bytes[7], c.st_b7);
      EXPECT_EQ(packed.bytes[8], c.st_b8);
      EXPECT_EQ(packed.bytes[9], c.st_b9);
   }
}

TEST(Apple9MemEncoding, DeviceLoadStoreVectorU16)
{
   agx_apple9_packed_instruction packed = {};

   /* probe1_mem p_dev_u8x4 (i16x2 load & store) */
   ASSERT_TRUE(agx_apple9_pack_device_load_vector_u16(
      1, 0, 1, 2, AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR, 0,
      AGX_APPLE9_SCOREBOARD_SLOT_1, AGX_APPLE9_SCOREBOARD_SLOT_6,
      &packed));
   const uint8_t exp_ld2[14] = {0x67, 0x10, 0x44, 0x02, 0x01, 0x00, 0x20,
                                0x00, 0x49, 0x01, 0x00, 0x40, 0x46, 0x00};
   ASSERT_EQ(packed.length, 14u);
   EXPECT_EQ(memcmp(packed.bytes, exp_ld2, 14), 0);

   ASSERT_TRUE(agx_apple9_pack_device_store_vector_u16(
      1, 0, 0, 2, AGX_APPLE9_SCOREBOARD_SLOT_NONE, true, &packed));
   const uint8_t exp_st2[14] = {0xe7, 0x00, 0x54, 0x02, 0x00, 0x00, 0x21,
                                0x00, 0x09, 0x00, 0x00, 0x90, 0x11, 0x00};
   ASSERT_EQ(packed.length, 14u);
   EXPECT_EQ(memcmp(packed.bytes, exp_st2, 14), 0);

   /* probe1_mem p_dev_u16x4 (i16x4 load & store) */
   ASSERT_TRUE(agx_apple9_pack_device_load_vector_u16(
      0, 2, 1, 4, AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR, 0,
      AGX_APPLE9_SCOREBOARD_SLOT_1, AGX_APPLE9_SCOREBOARD_SLOT_6,
      &packed));
   const uint8_t exp_ld4[14] = {0x67, 0x10, 0x44, 0x00, 0x01, 0x02, 0x20,
                                0x00, 0x47, 0x01, 0x00, 0x40, 0x48, 0x00};
   ASSERT_EQ(packed.length, 14u);
   EXPECT_EQ(memcmp(packed.bytes, exp_ld4, 14), 0);

   ASSERT_TRUE(agx_apple9_pack_device_store_vector_u16(
      0, 2, 0, 4, AGX_APPLE9_SCOREBOARD_SLOT_NONE, true, &packed));
   const uint8_t exp_st4[14] = {0xe7, 0x00, 0x54, 0x00, 0x00, 0x02, 0x21,
                                0x00, 0x07, 0x00, 0x00, 0x10, 0x12, 0x00};
   ASSERT_EQ(packed.length, 14u);
   EXPECT_EQ(memcmp(packed.bytes, exp_st4, 14), 0);
}

TEST(Apple9MemEncoding, MultiSlotGetSrAndExtendedHighGpr)
{
   agx_apple9_packed_instruction packed = {};

   /* 4-byte form slots 1..6 */
   for (unsigned s = 1; s <= 6; ++s) {
      ASSERT_TRUE(agx_apple9_pack_get_sr_ex(
         5, 0xa0, 0x10, (enum agx_apple9_scoreboard_slot)s, false, &packed));
      ASSERT_EQ(packed.length, 4u);
      EXPECT_EQ(packed.bytes[0], 0x5cu);
      EXPECT_EQ(packed.bytes[1], 0xa0u);
      EXPECT_EQ(packed.bytes[2], 0x10u);
      EXPECT_EQ(packed.bytes[3], uint8_t(0x06u | ((s - 1) << 5)));
   }
   EXPECT_FALSE(agx_apple9_pack_get_sr_ex(
      64, 0xa0, 0x10, AGX_APPLE9_SCOREBOARD_SLOT_1, false, &packed));

   /* 8-byte extended form verified against probe r70 & r80 */
   ASSERT_TRUE(agx_apple9_pack_get_sr_ex(
      70, 0xa0, 0x10, AGX_APPLE9_SCOREBOARD_SLOT_1, true, &packed));
   const uint8_t exp_r70[8] = {0x6c, 0xa0, 0x11, 0x06, 0x00, 0x00, 0x00, 0x10};
   ASSERT_EQ(packed.length, 8u);
   EXPECT_EQ(memcmp(packed.bytes, exp_r70, 8), 0);

   ASSERT_TRUE(agx_apple9_pack_get_sr_ex(
      80, 0xa0, 0x10, AGX_APPLE9_SCOREBOARD_SLOT_6, true, &packed));
   const uint8_t exp_r80[8] = {0x0c, 0xa0, 0x51, 0xa6, 0x00, 0x00, 0x00, 0x10};
   ASSERT_EQ(packed.length, 8u);
   EXPECT_EQ(memcmp(packed.bytes, exp_r80, 8), 0);

   EXPECT_FALSE(agx_apple9_pack_get_sr_ex(
      96, 0xa0, 0x10, AGX_APPLE9_SCOREBOARD_SLOT_1, true, &packed));
}

TEST(Apple9SubgroupEncoding, ReduceScanShuffleAndRotateByteExact)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* Verify 1-insn SIMD/Quad reductions & exclusive prefix scans against probes. */
   struct {
      enum agx_apple9_subgroup_reduce_op op;
      unsigned bits;
      bool quad;
      bool prefix;
      unsigned dst;
      unsigned src;
      bool retain;
      enum agx_apple9_scoreboard_slot wait;
      uint8_t exp[8];
   } red_cases[] = {
      /* sg_f32_ret: fmin r5, r0.cache, wait 5 */
      {AGX_APPLE9_SUBGROUP_REDUCE_FMIN, 32, false, false, 5, 0, true,
       AGX_APPLE9_SCOREBOARD_SLOT_6, {0xbf, 0x05, 0x56, 0x0a, 0x02, 0x00, 0x0a, 0x02}},
      /* sg_f32_ret: fmax r1, r0.cache */
      {AGX_APPLE9_SUBGROUP_REDUCE_FMAX, 32, false, false, 1, 0, true,
       AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0xbf, 0x07, 0x54, 0x02, 0x02, 0x00, 0x0a, 0x02}},
      /* sg_f32_ret: fadd r2, r0.cache */
      {AGX_APPLE9_SUBGROUP_REDUCE_FADD, 32, false, false, 2, 0, true,
       AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0x3f, 0x06, 0x54, 0x04, 0x02, 0x00, 0x16, 0x02}},
      /* sg_f32_ret: fmul r3, r0.cache */
      {AGX_APPLE9_SUBGROUP_REDUCE_FMUL, 32, false, false, 3, 0, true,
       AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0xbf, 0x06, 0x54, 0x06, 0x02, 0x00, 0x16, 0x02}},
      /* sg_f16_ret: hadd r3, r0.cache, wait 5 */
      {AGX_APPLE9_SUBGROUP_REDUCE_HADD, 16, false, false, 3, 0, true,
       AGX_APPLE9_SCOREBOARD_SLOT_6, {0x3f, 0x04, 0x56, 0x06, 0x02, 0x00, 0x8a, 0x00}},
      /* sg_f16_ret: hadd prefix r1, r0.cache */
      {AGX_APPLE9_SUBGROUP_REDUCE_HADD, 16, false, true, 1, 0, true,
       AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0x3f, 0x04, 0x54, 0x02, 0x02, 0x00, 0x8a, 0x10}},
      /* sg_f16_ret: hmin/hmax r1, r0.cache */
      {AGX_APPLE9_SUBGROUP_REDUCE_HMIN, 16, false, false, 1, 0, true,
       AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0xbf, 0x05, 0x54, 0x02, 0x02, 0x00, 0x0a, 0x03}},
      {AGX_APPLE9_SUBGROUP_REDUCE_HMAX, 16, false, false, 1, 0, true,
       AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0xbf, 0x07, 0x54, 0x02, 0x02, 0x00, 0x0a, 0x03}},
      /* sg_quad_extra: quad or/xor/umax/umin/fadd_prefix */
      {AGX_APPLE9_SUBGROUP_REDUCE_OR, 32, true, false, 0, 3, true,
       AGX_APPLE9_SCOREBOARD_SLOT_6, {0xb7, 0x00, 0x56, 0x00, 0x02, 0x0c, 0x16, 0x01}},
      {AGX_APPLE9_SUBGROUP_REDUCE_XOR, 32, true, false, 1, 3, true,
       AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0x37, 0x01, 0x54, 0x02, 0x02, 0x0c, 0x16, 0x01}},
      {AGX_APPLE9_SUBGROUP_REDUCE_UMAX, 32, true, false, 2, 3, true,
       AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0xb7, 0x03, 0x54, 0x04, 0x02, 0x0c, 0x16, 0x01}},
      {AGX_APPLE9_SUBGROUP_REDUCE_UMIN, 32, true, false, 3, 3, false,
       AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0x37, 0x03, 0x54, 0x06, 0x02, 0x0c, 0x14, 0x03}},
      {AGX_APPLE9_SUBGROUP_REDUCE_FADD, 32, true, true, 3, 3, false,
       AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0x37, 0x06, 0x54, 0x06, 0x02, 0x0c, 0x14, 0x32}},
      /* High GPR src r72 (src_hi bit in b6) and dst r80, 32-bit iadd prefix */
      {AGX_APPLE9_SUBGROUP_REDUCE_IADD, 32, false, true, 80, 72, true,
       AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0xbf, 0x01, 0x54, 0xa0, 0x02, 0x20, 0x17, 0x09}},
      /* 16-bit signed imin sets bit 2 (0x04) in b7 */
      {AGX_APPLE9_SUBGROUP_REDUCE_IMIN, 16, false, false, 4, 5, true,
       AGX_APPLE9_SCOREBOARD_SLOT_NONE, {0x3f, 0x02, 0x54, 0x08, 0x02, 0x14, 0x12, 0x05}},
   };
   for (const auto &c : red_cases) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_SUBGROUP_REDUCE;
      I.dst = a9_dst_gpr(c.dst, 1);
      I.nr_srcs = 1;
      I.srcs[0] = c.retain ? a9_gpr(c.src) : a9_kill(a9_gpr(c.src));
      I.immediate = (uint32_t)c.op |
                    (c.quad ? AGX_APPLE9_SUBGROUP_REDUCE_QUAD : 0) |
                    (c.prefix ? AGX_APPLE9_SUBGROUP_REDUCE_PREFIX : 0) |
                    (c.bits == 16 ? AGX_APPLE9_SUBGROUP_REDUCE_16BIT : 0);
      I.wait_mask = agx_apple9_slot_mask(c.wait);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 8u);
      EXPECT_EQ(memcmp(packed.bytes, c.exp, 8), 0);
   }

   /* 10-byte SIMD & Quad shuffles (reg & imm, high dst/src0). */
   {
      agx_apple9_vir_instr sh = {};
      sh.op = AGX_APPLE9_VIR_SUBGROUP_SHUFFLE;
      sh.dst = a9_dst_gpr(72, 1);
      sh.nr_srcs = 2;
      sh.srcs[0] = a9_gpr(75);
      sh.srcs[1] = a9_gpr(4);
      sh.immediate = AGX_APPLE9_SUBGROUP_SHUFFLE_XOR;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&sh, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_reg[10] = {0xc7, 0x04, 0x54, 0x90, 0x02,
                                   0x2c, 0x11, 0x2c, 0x10, 0x00};
      ASSERT_EQ(packed.length, 10u);
      EXPECT_EQ(memcmp(packed.bytes, exp_reg, 10), 0);

      sh.nr_srcs = 2;
      sh.immediate = AGX_APPLE9_QUAD_SHUFFLE_XOR;
      sh.srcs[0] = a9_kill(a9_gpr(75));
      sh.srcs[1] = a9_imm(3);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&sh, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_imm[10] = {0xc7, 0x00, 0x54, 0x90, 0x02,
                                   0x2c, 0x07, 0x2c, 0x04, 0x00};
      ASSERT_EQ(packed.length, 10u);
      EXPECT_EQ(memcmp(packed.bytes, exp_imm, 10), 0);
   }

   /* 12-byte simd_shuffle_and_fill_down (C7 06): byte-exact vs probes. */
   {
      /* sg_rot_disc: r0 = rotate(r0.discard, r2.discard, r4.discard), wait 5 */
      agx_apple9_vir_instr r = {};
      r.op = AGX_APPLE9_VIR_SUBGROUP_ROTATE;
      r.dst = a9_dst_gpr(0, 1);
      r.nr_srcs = 3;
      r.srcs[0] = a9_kill(a9_gpr(0));
      r.srcs[1] = a9_kill(a9_gpr(2));
      r.srcs[2] = a9_kill(a9_gpr(4));
      r.wait_mask = agx_apple9_slot_mask(AGX_APPLE9_SCOREBOARD_SLOT_6);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&r, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_disc[12] = {0xc7, 0x06, 0x56, 0x00, 0x02, 0x00,
                                    0x10, 0x10, 0x14, 0xa6, 0x06, 0x00};
      ASSERT_EQ(packed.length, 12u);
      EXPECT_EQ(memcmp(packed.bytes, exp_disc, 12), 0);

      /* sg_rot_ret: r0 = rotate(r1, r2, r3), wait 5 */
      r.srcs[0] = a9_gpr(1);
      r.srcs[1] = a9_gpr(2);
      r.srcs[2] = a9_gpr(3);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&r, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_ret[12] = {0xc7, 0x06, 0x56, 0x00, 0x02, 0x04,
                                   0x0c, 0x10, 0x14, 0x80, 0x06, 0x00};
      ASSERT_EQ(packed.length, 12u);
      EXPECT_EQ(memcmp(packed.bytes, exp_ret, 12), 0);

      /* sg_rot_imm: r0 = rotate(r0.discard, r2.discard, imm 5), wait 5 */
      r.nr_srcs = 3;
      r.srcs[0] = a9_kill(a9_gpr(0));
      r.srcs[1] = a9_kill(a9_gpr(2));
      r.srcs[2] = a9_imm(5);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&r, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_imm[12] = {0xc7, 0x06, 0x56, 0x00, 0x02, 0x00,
                                   0x0a, 0x10, 0x14, 0xa2, 0x02, 0x00};
      ASSERT_EQ(packed.length, 12u);
      EXPECT_EQ(memcmp(packed.bytes, exp_imm, 12), 0);
   }
}

TEST(Apple9AluUnlockEncoding, SatAddAndnExtrBfiPackSnormAndNarrowConvs)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* iadd.sat / isub.sat / uadd.sat / usub.sat vs probe3_alu.out */
   {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_IADD;
      I.dst = a9_dst_gpr(1, 1);
      I.nr_srcs = 2;
      I.srcs[0] = a9_gpr(2);
      I.srcs[1] = a9_gpr(3);
      I.srcs[0].sext = 1;
      I.srcs[1].sext = 1;
      I.saturate = true;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_sadd[10] = {0x9f, 0x01, 0x54, 0x02, 0x02,
                                    0x08, 0x1a, 0xec, 0x11, 0x0f};
      ASSERT_EQ(packed.length, 10u);
      EXPECT_EQ(memcmp(packed.bytes, exp_sadd, 10), 0);

      I.op = AGX_APPLE9_VIR_ISUB;
      I.srcs[0].kill = 1;
      I.srcs[1].kill = 1;
      I.dst = a9_dst_gpr(2, 1);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_ssub[10] = {0x1f, 0x01, 0x54, 0x04, 0x02,
                                    0x08, 0x18, 0xe8, 0x17, 0x0f};
      EXPECT_EQ(memcmp(packed.bytes, exp_ssub, 10), 0);

      I.op = AGX_APPLE9_VIR_IADD;
      I.srcs[0] = a9_gpr(2);
      I.srcs[1] = a9_gpr(3);
      I.dst = a9_dst_gpr(0, 1);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_uadd[10] = {0x9f, 0x01, 0x54, 0x00, 0x02,
                                    0x08, 0x1a, 0xec, 0x11, 0x05};
      EXPECT_EQ(memcmp(packed.bytes, exp_uadd, 10), 0);
   }

   /* IANDN (andn2) vs verify_bits.out:840 */
   {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_IANDN;
      I.dst = a9_dst_gpr(3, 1);
      I.nr_srcs = 2;
      I.srcs[0] = a9_kill(a9_gpr(3));
      I.srcs[1] = a9_kill(a9_gpr(5));
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_andn[10] = {0x3b, 0x07, 0x1e, 0x0b, 0x02,
                                    0x00, 0x00, 0x00, 0x00, 0x00};
      ASSERT_EQ(packed.length, 10u);
      EXPECT_EQ(memcmp(packed.bytes, exp_andn, 10), 0);
   }

   /* EXTR (27 01) imm & reg vs verify_bits2.out:4,5,7 */
   {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_EXTR;
      I.dst = a9_dst_gpr(1, 1);
      I.nr_srcs = 3;
      I.srcs[0] = a9_gpr(4); /* hi = r4 */
      I.srcs[1] = a9_gpr(3); /* lo = r3 */
      I.srcs[2] = a9_imm(19);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_imm[12] = {0x27, 0x01, 0x54, 0x02, 0x02, 0x10,
                                   0x4e, 0x30, 0xf8, 0x10, 0x09, 0x00};
      ASSERT_EQ(packed.length, 12u);
      EXPECT_EQ(memcmp(packed.bytes, exp_imm, 12), 0);

      I.dst = a9_dst_gpr(2, 1);
      I.srcs[2] = a9_kill(a9_gpr(2)); /* shift = r2.discard */
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_reg[12] = {0x27, 0x01, 0x54, 0x04, 0x02, 0x10,
                                   0x12, 0x30, 0xf8, 0x12, 0x0d, 0x00};
      ASSERT_EQ(packed.length, 12u);
      EXPECT_EQ(memcmp(packed.bytes, exp_reg, 12), 0);
   }

   /* Masked ISHL (bfi base=0) vs verify_bits.out:834 */
   {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_ISHL;
      I.dst = a9_dst_gpr(7, 1);
      I.nr_srcs = 1;
      I.srcs[0] = a9_kill(a9_gpr(4));
      I.immediate = 5u | (7u << AGX_APPLE9_SHIFT_WIDTH_SHIFT);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_bfi[12] = {0x27, 0x00, 0x54, 0x0e, 0x02, 0x10,
                                   0x14, 0x00, 0xf0, 0x11, 0x71, 0x00};
      ASSERT_EQ(packed.length, 12u);
      EXPECT_EQ(memcmp(packed.bytes, exp_bfi, 12), 0);
   }

   /* PACK_SNORM_2X16 (10B) & PACK_SNORM_4X8 (20B) vs probe3_alu.out */
   {
      agx_apple9_vir_instr p2 = {};
      p2.op = AGX_APPLE9_VIR_PACK_SNORM_2X16;
      p2.dst = a9_dst_gpr(4, 1);
      p2.nr_srcs = 2;
      p2.srcs[0] = a9_kill(a9_gpr(0));
      p2.srcs[1] = a9_kill(a9_gpr(1));
      p2.wait_mask = agx_apple9_slot_mask(AGX_APPLE9_SCOREBOARD_SLOT_6);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&p2, &packed, &reason))
         << (reason ?: "");
      ASSERT_EQ(packed.length, 10u);
      EXPECT_EQ(packed.bytes[2], 0x56u);
      EXPECT_EQ(packed.bytes[9], 0x42u);

      agx_apple9_vir_instr p4 = {};
      p4.op = AGX_APPLE9_VIR_PACK_SNORM_4X8;
      p4.dst = a9_dst_gpr(4, 1);
      p4.nr_srcs = 4;
      for (unsigned i = 0; i < 4; ++i)
         p4.srcs[i] = a9_kill(a9_gpr(i));
      uint8_t p4_bytes[32];
      unsigned p4_len = 0, p4_ninstrs = 0;
      ASSERT_TRUE(a9_test_expand_and_pack(&p4, p4_bytes, sizeof(p4_bytes),
                                          &p4_len, &p4_ninstrs, &reason))
         << (reason ?: "");
      ASSERT_EQ(p4_ninstrs, 2u);
      ASSERT_EQ(p4_len, 20u);
      EXPECT_EQ(p4_bytes[3], 8u);
      EXPECT_EQ(p4_bytes[9], 0x62u);
      EXPECT_EQ(p4_bytes[13], 9u);
      EXPECT_EQ(p4_bytes[19], 0x62u);
   }

   /* Narrow integer/float conversions vs verify_bits.out:849-856 */
   {
      agx_apple9_vir_instr u2h = {};
      u2h.op = AGX_APPLE9_VIR_U2F16;
      u2h.dst = a9_dst_gpr(0, 1);
      u2h.nr_srcs = 1;
      u2h.srcs[0] = a9_kill(a9_gpr(0));
      u2h.wait_mask = agx_apple9_slot_mask(AGX_APPLE9_SCOREBOARD_SLOT_6);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&u2h, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_u2h[8] = {0xa7, 0x07, 0x56, 0x00, 0x03, 0x00, 0xa8, 0x20};
      ASSERT_EQ(packed.length, 8u);
      EXPECT_EQ(memcmp(packed.bytes, exp_u2h, 8), 0);

      u2h.op = AGX_APPLE9_VIR_I16_2F16;
      u2h.srcs[0] = a9_kill(a9_gpr(2));
      u2h.wait_mask = agx_apple9_slot_mask(AGX_APPLE9_SCOREBOARD_SLOT_2);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&u2h, &packed, &reason))
         << (reason ?: "");
      const uint8_t exp_s16h[8] = {0xa7, 0x27, 0x54, 0x00, 0x03, 0x08, 0xa0, 0x60};
      EXPECT_EQ(memcmp(packed.bytes, exp_s16h, 8), 0);

      struct {
         enum agx_apple9_vir_opcode op;
         uint8_t b7;
         uint8_t b8;
      } f2n[] = {
         {AGX_APPLE9_VIR_F2I16, 0xc8, 0x02},
         {AGX_APPLE9_VIR_F2U16, 0x08, 0x03},
         {AGX_APPLE9_VIR_F2I8,  0x48, 0x02},
         {AGX_APPLE9_VIR_F2U8,  0x88, 0x02},
      };
      for (const auto &c : f2n) {
         agx_apple9_vir_instr cvt = {};
         cvt.op = c.op;
         cvt.dst = a9_dst_gpr(1, 1);
         cvt.nr_srcs = 1;
         cvt.srcs[0] = a9_gpr(3);
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&cvt, &packed, &reason))
            << (reason ?: "");
         const uint8_t exp_f2n[10] = {0x27, 0x07, 0x54, 0x02, 0x03,
                                      0x0c, 0x92, c.b7, c.b8, 0x00};
         ASSERT_EQ(packed.length, 10u);
         EXPECT_EQ(memcmp(packed.bytes, exp_f2n, 10), 0);
      }
   }
}

TEST(Apple9MemEncoding, Tier2TextureModesAndCompact2DImageWrite)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   const uint16_t ofs_1_m2 = 1u | (0xeu << 4);

   struct {
      enum agx_apple9_texture_form form;
      unsigned dim;
      unsigned imm;
      bool fetch;
      bool shadow;
      bool min_lod;
      bool has_offset;
      uint16_t expected_mode;
   } cases[] = {
      {AGX_APPLE9_TEX_FORM_SAMPLE, 5, 0, false, false, false, false, 0x0080},
      {AGX_APPLE9_TEX_FORM_SAMPLE, 6, 0, false, false, false, false, 0x00a0},
      {AGX_APPLE9_TEX_FORM_LOD,    5, 0, true,  false, false, false, 0x0c80},
      {AGX_APPLE9_TEX_FORM_LOD,    6, 0, true,  false, false, false, 0x0ca0},
      {AGX_APPLE9_TEX_FORM_LOD,    2, 2, false, false, false, false, 0x0408},
      {AGX_APPLE9_TEX_FORM_LOD,    2, 2, false, false, false, true,  0x0301},
      {AGX_APPLE9_TEX_FORM_LOD,    2, 2, false, true,  false, false, 0x0420},
      {AGX_APPLE9_TEX_FORM_LOD,    2, 2, false, true,  false, true,  0x0321},
      {AGX_APPLE9_TEX_FORM_LOD,    2, 1, false, true,  false, true,  0x03a1},
      {AGX_APPLE9_TEX_FORM_LOD,    2, 0, false, true,  true,  true,  0x0361},
      {AGX_APPLE9_TEX_FORM_GRAD,   1, 0, false, false, false, false, 0x0304},
      {AGX_APPLE9_TEX_FORM_GRAD,   4, 0, false, false, false, false, 0x030c},
      {AGX_APPLE9_TEX_FORM_LOD,    4, 2, false, true,  false, false, 0x0430},
      {AGX_APPLE9_TEX_FORM_LOD,    4, 1, false, true,  false, false, 0x0038},
   };
   for (const auto &c : cases) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_TEXTURE_SAMPLE;
      I.u.tex.form = c.form;
      I.dst = a9_dst_gpr(4, 4);
      I.nr_srcs = c.form == AGX_APPLE9_TEX_FORM_GRAD ? 1
                : c.form == AGX_APPLE9_TEX_FORM_LOD  ? 4
                                                     : 2;
      for (unsigned s = 0; s < I.nr_srcs; ++s)
         I.srcs[s] = a9_kill(a9_pub(s));
      I.u.tex.dimension = c.dim;
      I.immediate = c.imm;
      I.u.tex.fetch = c.fetch;
      I.u.tex.shadow = c.shadow;
      I.u.tex.min_lod = c.min_lod;
      I.u.tex.has_offset = c.has_offset;
      I.u.tex.offset = c.has_offset ? ofs_1_m2 : 0;
      I.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&I, &packed, &reason))
         << "expected 0x" << std::hex << c.expected_mode << ": " << (reason ?: "");
      uint16_t got = packed.bytes[6] | (uint16_t(packed.bytes[7]) << 8);
      EXPECT_EQ(got, c.expected_mode);
   }

   /* Compact 2D 32-bit IMAGE_WRITE_PARAMS_2D expands to 6 VIR_PUB_MOVs (24B compact). */
   agx_apple9_vir_instr p2d = {};
   a9_src p2d_ext[6] = {};
   p2d.op = AGX_APPLE9_VIR_PUBLICATION_TUPLE;
   p2d.u.pub.layout = AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE_2D;
   p2d.dst = a9_dst_pub(8, 8); /* p8 */
   p2d.nr_srcs = 6;
   p2d.ext_srcs = p2d_ext;
   for (unsigned i = 0; i < 6; ++i)
      p2d_ext[i] = a9_kill(a9_gpr(10 + i));
   uint8_t p2d_bytes[64];
   unsigned p2d_len = 0, p2d_ninstrs = 0;
   ASSERT_TRUE(a9_test_expand_and_pack(&p2d, p2d_bytes, sizeof(p2d_bytes),
                                       &p2d_len, &p2d_ninstrs, &reason))
      << (reason ?: "");
   ASSERT_EQ(p2d_ninstrs, 6u);
   ASSERT_EQ(p2d_len, 24u);
   /* Verify destinations are cr8, cr9, cr10, cr11, cr14, cr15 (skipping cr12/13). */
   const unsigned exp_pub[6] = {8, 9, 10, 11, 14, 15};
   for (unsigned c = 0; c < 6; ++c) {
      unsigned dst_pub = ((p2d_bytes[4 * c + 0] >> 4) & 0xf) |
                         (((p2d_bytes[4 * c + 2] >> 6) & 0x3) << 4);
      EXPECT_EQ(dst_pub, exp_pub[c]);
   }
}

namespace {

struct NativeMeshSpec {
   enum mesa_prim prim = MESA_PRIM_TRIANGLES;
   unsigned max_v = 3;
   unsigned max_p = 1;
   uint16_t wg[3] = {16, 1, 1};
   bool dynamic_counts = false;
   bool write_var0 = false;
   bool write_psiz = false;
   bool read_psiz = false;
   bool write_layer = false;
   bool write_viewport = false;
   bool write_prim_id = false;
   bool write_cull_prim = false;
   unsigned clip_distances = 0;
   unsigned cull_distances = 0;
   bool gather_info = true;
};

static nir_shader *
build_native_mesh_shader(const NativeMeshSpec &spec)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &apple9_nir_options, "native_mesh_expand_test");
   nir_shader *nir = b.shader;
   nir->info.io_lowered = true;
   for (unsigned d = 0; d < 3; ++d)
      nir->info.workgroup_size[d] = spec.wg[d];
   nir->info.mesh.max_vertices_out = spec.max_v;
   nir->info.mesh.max_primitives_out = spec.max_p;
   nir->info.mesh.primitive_type = spec.prim;

   unsigned k = agx_apple9_mesh_indices_per_primitive(spec.prim);
   unsigned logical = spec.wg[0] * spec.wg[1] * spec.wg[2];

   nir_def *verts = spec.dynamic_counts
      ? nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x10000), .align_mul = 4)
      : nir_imm_int(&b, spec.max_v);
   nir_def *prims = spec.dynamic_counts
      ? nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x10004), .align_mul = 4)
      : nir_imm_int(&b, spec.max_p);
   nir_set_vertex_and_primitive_count(&b, verts, prims, nir_imm_int(&b, 0));

   nir_def *lane = nir_load_local_invocation_index(&b);
   for (unsigned first = 0; first < spec.max_v; first += logical) {
      nir_def *v = nir_iadd_imm(&b, lane, first);
      nir_push_if(&b, nir_ult(&b, v, verts));
      nir_store_per_vertex_output(
         &b, nir_imm_vec4(&b, 0.25f, -0.25f, 0.5f, 1.0f), v, nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      if (spec.write_var0) {
         nir_store_per_vertex_output(
            &b, nir_u2f32(&b, v), v, nir_imm_int(&b, 0),
            .write_mask = 1, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      }
      if (spec.write_psiz) {
         nir_store_per_vertex_output(
            &b, nir_imm_float(&b, 4.0f), v, nir_imm_int(&b, 0),
            .write_mask = 1, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_PSIZ, .num_slots = 1});
      }
      if (spec.read_psiz) {
         nir_def *ps = nir_load_per_vertex_output(
            &b, 1, 32, v, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_PSIZ, .num_slots = 1});
         nir_store_global(&b, ps, nir_imm_int64(&b, 0x20000), .align_mul = 4);
      }
      unsigned total_cc = spec.clip_distances + spec.cull_distances;
      if (total_cc) {
         nir_store_per_vertex_output(
            &b, nir_imm_vec4(&b, 1.0f, 0.5f, -0.5f, 2.0f), v, nir_imm_int(&b, 0),
            .write_mask = BITFIELD_MASK(MIN2(total_cc, 4u)),
            .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_CLIP_DIST0, .num_slots = 1});
         if (total_cc > 4) {
            nir_store_per_vertex_output(
               &b, nir_imm_vec4(&b, 1.0f, 1.0f, 1.0f, 1.0f), v, nir_imm_int(&b, 0),
               .write_mask = BITFIELD_MASK(total_cc - 4),
               .src_type = nir_type_float32,
               .io_semantics = {.location = VARYING_SLOT_CLIP_DIST1, .num_slots = 1});
         }
      }
      nir_pop_if(&b, NULL);
   }

   for (unsigned first = 0; first < spec.max_p; first += logical) {
      nir_def *p = nir_iadd_imm(&b, lane, first);
      nir_push_if(&b, nir_ult(&b, p, prims));
      nir_def *idx[3];
      for (unsigned c = 0; c < k; ++c)
         idx[c] = nir_umod(&b, nir_iadd_imm(&b, nir_imul_imm(&b, p, k), c), verts);
      nir_store_per_primitive_output(
         &b, nir_vec(&b, idx, k), p, nir_imm_int(&b, 0),
         .write_mask = BITFIELD_MASK(k), .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES, .num_slots = 1});
      if (spec.write_layer) {
         nir_store_per_primitive_output(
            &b, nir_iadd_imm(&b, p, 1), p, nir_imm_int(&b, 0),
            .write_mask = 1, .src_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_LAYER, .num_slots = 1});
      }
      if (spec.write_viewport) {
         nir_store_per_primitive_output(
            &b, nir_iadd_imm(&b, p, 2), p, nir_imm_int(&b, 0),
            .write_mask = 1, .src_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_VIEWPORT, .num_slots = 1});
      }
      if (spec.write_prim_id) {
         nir_store_per_primitive_output(
            &b, nir_iadd_imm(&b, p, 100), p, nir_imm_int(&b, 0),
            .write_mask = 1, .src_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID, .num_slots = 1});
      }
      if (spec.write_cull_prim) {
         nir_store_per_primitive_output(
            &b, nir_ieq_imm(&b, nir_iand_imm(&b, p, 1), 1), p, nir_imm_int(&b, 0),
            .write_mask = 1, .src_type = nir_type_bool1,
            .io_semantics = {.location = VARYING_SLOT_CULL_PRIMITIVE, .num_slots = 1});
      }
      nir_pop_if(&b, NULL);
   }

   if (spec.gather_info)
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.clip_distance_array_size = spec.clip_distances;
   nir->info.cull_distance_array_size = spec.cull_distances;
   return nir;
}

struct PublicationAudit {
   unsigned controls = 0;
   std::set<std::pair<unsigned, unsigned>> channels; /* (channel, offset) */
   std::set<unsigned> scalar_offsets;
};

static PublicationAudit
audit_publication(nir_shader *nir)
{
   PublicationAudit out;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_mesh_control_apple9_agx) {
            ++out.controls;
         } else if (intr->intrinsic == nir_intrinsic_mesh_submit_channel_apple9_agx) {
            out.channels.insert({nir_src_as_uint(intr->src[0]),
                                 nir_src_as_uint(intr->src[1])});
         } else if (intr->intrinsic == nir_intrinsic_mesh_submit_scalar_apple9_agx) {
            out.scalar_offsets.insert(nir_src_as_uint(intr->src[1]));
         }
      }
   }
   return out;
}

} /* namespace */

TEST(Apple9MeshNativeExpand, MultiVertexMultiPrimitiveTrianglesAndWorkgroups)
{
   struct {
      unsigned max_v, max_p;
      uint16_t wg[3];
      unsigned physical;
      bool dynamic_counts;
      bool write_var0;
   } cases[] = {
      {6, 2, {6, 1, 1}, 32, false, false},
      {6, 2, {16, 1, 1}, 32, true, true},
      {64, 64, {32, 1, 1}, 32, true, true},
      {64, 64, {4, 4, 4}, 32, true, true},
      {96, 32, {2, 4, 16}, 32, false, true},
      {256, 256, {32, 1, 1}, 32, true, false},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(::testing::Message()
                   << "V" << c.max_v << "P" << c.max_p << " T" << c.physical);
      NativeMeshSpec spec;
      spec.max_v = c.max_v;
      spec.max_p = c.max_p;
      memcpy(spec.wg, c.wg, sizeof(spec.wg));
      spec.dynamic_counts = c.dynamic_counts;
      spec.write_var0 = c.write_var0;

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = c.physical;
      opts.attributes = c.write_var0;

      nir_shader *lowered = build_native_mesh_shader(spec);
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_nir_lower_apple9_native_mesh(lowered, true, &opts, &info,
                                                   &reason))
         << (reason ?: "");
      EXPECT_FALSE(info.requires_mesh_completion);
      EXPECT_EQ(info.layout.max_vertices, c.max_v);
      EXPECT_EQ(info.layout.max_primitives, c.max_p);
      EXPECT_EQ(info.layout.indices_per_primitive, 3u);
      EXPECT_EQ(info.layout.primitive_count_B, ALIGN_POT(c.max_p * 3, 16));
      EXPECT_EQ(info.layout.vertex_count_B, info.layout.primitive_count_B + 4);
      EXPECT_EQ(info.layout.vertex_pitch_B, ALIGN_POT(c.max_v, 4) * 4);
      unsigned raw_vc = c.write_var0 ? 5u : 4u;
      bool expect_pad = info.layout.variable_idx_rows && c.write_var0 &&
                        agx_apple9_mesh_ring_plan_solve(&info.layout, nullptr);
      unsigned exp_vc = expect_pad ? 9u : raw_vc;
      EXPECT_EQ(info.layout.vertex_components, exp_vc);

      auto audit = audit_publication(lowered);
      EXPECT_EQ(audit.controls, 1u);
      unsigned round = MIN2(c.physical, AGX_APPLE9_PUBLICATION_ROUND);
      unsigned expected_v_rounds = DIV_ROUND_UP(c.max_v, round);
      unsigned expected_p_rounds =
         DIV_ROUND_UP(DIV_ROUND_UP(c.max_p * 3, 4), round);
      EXPECT_EQ(audit.channels.size(),
                expected_v_rounds * info.layout.vertex_components);
      EXPECT_EQ(audit.scalar_offsets.size(), expected_p_rounds);
      for (unsigned r = 0; r < expected_v_rounds; ++r) {
         unsigned first = r * round;
         for (unsigned comp = 0; comp < 4; ++comp) {
            unsigned plane =
               agx_apple9_mesh_plane_offset(&info.layout, VARYING_SLOT_POS, comp);
            EXPECT_TRUE(audit.channels.count({comp | (first << 16),
                                              plane + 4 * first}));
         }
         if (c.write_var0) {
            unsigned plane =
               agx_apple9_mesh_plane_offset(&info.layout, VARYING_SLOT_VAR0, 0);
            EXPECT_TRUE(audit.channels.count({4u | (first << 16),
                                              plane + 4 * first}));
         }
      }
      for (unsigned r = 0; r < expected_p_rounds; ++r)
         EXPECT_TRUE(audit.scalar_offsets.count(4 * r * round));
      ralloc_free(lowered);

      nir_shader *nir = build_native_mesh_shader(spec);
      agx_shader_part code = {};
      ASSERT_TRUE(agx_compile_apple9_native_mesh(nir, true, &opts, &code, &info,
                                                 &reason))
         << (reason ?: "");
      EXPECT_TRUE(code.binary && code.info.binary_size > 0);
      EXPECT_TRUE(code.info.apple9_body_only);
      EXPECT_EQ(code.info.workgroup_size[0], c.physical);
      EXPECT_EQ(code.info.workgroup_size[1], 1u);
      EXPECT_EQ(code.info.workgroup_size[2], 1u);
      EXPECT_EQ(code.info.apple9_varyings.count, exp_vc - 4u);
      free(code.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9MeshNativeExpand, UnusedPointSizeDroppedOnTrianglesAndLines)
{
   for (enum mesa_prim prim : {MESA_PRIM_TRIANGLES, MESA_PRIM_LINES}) {
      NativeMeshSpec spec;
      spec.prim = prim;
      spec.max_v = prim == MESA_PRIM_TRIANGLES ? 6 : 4;
      spec.max_p = 2;
      spec.wg[0] = 32;
      spec.write_psiz = true;

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;

      nir_shader *nir = build_native_mesh_shader(spec);
      agx_shader_part code = {};
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_native_mesh(nir, true, &opts, &code, &info,
                                                 &reason))
         << (reason ?: "");
      EXPECT_FALSE(info.writes_point_size);
      EXPECT_FALSE(code.info.apple9_writes_point_size);
      EXPECT_EQ(info.layout.vertex_components, 4u);
      EXPECT_EQ(code.info.apple9_varyings.count, 0u);
      free(code.binary);
      ralloc_free(nir);
   }

   /* Reading gl_PointSize back on triangles must still be rejected cleanly. */
   NativeMeshSpec bad;
   bad.max_v = 3;
   bad.max_p = 1;
   bad.wg[0] = 16;
   bad.read_psiz = true;
   nir_shader *nir = build_native_mesh_shader(bad);
   agx_apple9_mesh_body_info info = {};
   const char *reason = nullptr;
   EXPECT_FALSE(agx_nir_lower_apple9_native_mesh(nir, true, nullptr, &info, &reason));
   EXPECT_NE(reason, nullptr);
   ralloc_free(nir);
}

TEST(Apple9MeshNativeExpand, PointsTopologyAndPointSizeBuiltin)
{
   for (bool with_psiz : {false, true}) {
      for (unsigned max_v : {12u, 64u}) {
         SCOPED_TRACE(::testing::Message()
                      << "V" << max_v << " psiz=" << with_psiz);
         NativeMeshSpec spec;
         spec.prim = MESA_PRIM_POINTS;
         spec.max_v = max_v;
         spec.max_p = max_v;
         spec.wg[0] = 32;
         spec.dynamic_counts = true;
         spec.write_var0 = true;
         spec.write_psiz = with_psiz;
         spec.clip_distances = 2;

         agx_apple9_native_mesh_options opts = {};
         opts.physical_threads = 32;
         opts.attributes = true;

         nir_shader *lowered = build_native_mesh_shader(spec);
         agx_apple9_mesh_body_info info = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_nir_lower_apple9_native_mesh(lowered, true, &opts,
                                                      &info, &reason))
            << (reason ?: "");
         EXPECT_EQ(info.layout.indices_per_primitive, 1u);
         EXPECT_EQ(info.layout.primitive_count_B, ALIGN_POT(max_v, 16));
         /* Apple9 requires PointSize in the UVS for points topology even when
          * the shader omits gl_PointSize (default 1.0f initialized at entry). */
         EXPECT_TRUE(info.writes_point_size);
         EXPECT_EQ(info.clip_distances, 2u);
         EXPECT_EQ(info.layout.vertex_components, 4u + 1u + 1u + 2u);

         bool saw_default_psiz = false, saw_fmax_1 = false, saw_fmin_max = false;
         nir_foreach_block(block, nir_shader_get_entrypoint(lowered)) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_store_local_apple9_agx &&
                      nir_src_is_const(intr->src[0]) &&
                      nir_src_as_float(intr->src[0]) == 1.0f)
                     saw_default_psiz = true;
               } else if (instr->type == nir_instr_type_alu) {
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  if (alu->op == nir_op_fmax && nir_src_is_const(alu->src[1].src) &&
                      nir_src_as_float(alu->src[1].src) == 1.0f)
                     saw_fmax_1 = true;
                  if (alu->op == nir_op_fmin && nir_src_is_const(alu->src[1].src) &&
                      nir_src_as_float(alu->src[1].src) == 511.9375f)
                     saw_fmin_max = true;
               }
            }
         }
         EXPECT_TRUE(saw_default_psiz);
         EXPECT_EQ(saw_fmax_1, with_psiz);
         EXPECT_EQ(saw_fmin_max, with_psiz);

         auto audit = audit_publication(lowered);
         unsigned v_rounds = DIV_ROUND_UP(max_v, 32u);
         unsigned p_rounds = DIV_ROUND_UP(DIV_ROUND_UP(max_v, 4u), 32u);
         EXPECT_EQ(audit.controls, 1u);
         EXPECT_EQ(audit.scalar_offsets.size(), p_rounds);
         EXPECT_EQ(audit.channels.size(), v_rounds * info.layout.vertex_components);
         /* Verify exact UVS order: 0..3 POS, 4 VAR0, 5 PSIZ, 6..7 CLIP0..1. */
         unsigned psiz_ch = 5;
         unsigned clip_ch = 6;
         unsigned psiz_plane =
            agx_apple9_mesh_plane_offset(&info.layout, VARYING_SLOT_PSIZ, 0);
         EXPECT_TRUE(audit.channels.count({psiz_ch, psiz_plane}));
         for (unsigned d = 0; d < 2; ++d) {
            unsigned plane = agx_apple9_mesh_plane_offset(
               &info.layout, VARYING_SLOT_CLIP_DIST0, d);
            EXPECT_TRUE(audit.channels.count({clip_ch + d, plane}));
         }
         ralloc_free(lowered);

         nir_shader *nir = build_native_mesh_shader(spec);
         agx_shader_part code = {};
         ASSERT_TRUE(agx_compile_apple9_native_mesh(nir, true, &opts, &code,
                                                    &info, &reason))
            << (reason ?: "");
         EXPECT_TRUE(code.info.apple9_writes_point_size);
         EXPECT_EQ(code.info.apple9_clip_distance_count, 2u);
         EXPECT_EQ(code.info.apple9_varyings.count, 1u);
         free(code.binary);
         ralloc_free(nir);
      }
   }

   /* G12: Points support CullPrimitive & CullDistance via compact-surviving-
    * indices at unified T32. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      NativeMeshSpec spec;
      spec.prim = MESA_PRIM_POINTS;
      spec.max_v = 8;
      spec.max_p = 8;
      spec.wg[0] = 32;
      if (mode == 0)
         spec.write_cull_prim = true;
      else
         spec.cull_distances = 1;

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;

      nir_shader *nir = build_native_mesh_shader(spec);
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      bool ok = agx_nir_lower_apple9_native_mesh(nir, true, &opts, &info,
                                                 &reason);
      EXPECT_TRUE(ok) << (reason ?: "");
      EXPECT_EQ(info.cull_primitive, mode == 0);
      EXPECT_EQ(info.cull_distances, mode == 1 ? 1u : 0u);
      ralloc_free(nir);
   }
}

TEST(Apple9MeshNativeExpand, LayerViewportAndPrimitiveIdBuiltins)
{
   struct {
      unsigned max_v, max_p;
      bool layer, viewport, prim_id, var0;
      unsigned clips;
      bool gather_info;
   } cases[] = {
      /* V3/P1: Layer only, Viewport only, and both + PrimitiveID. */
      {3, 1, true, false, false, false, 0, true},
      {3, 1, false, true, false, false, 0, true},
      {3, 1, true, true, true, true, 2, true},
      /* Multi-primitive (V6/P2 and V64/P64) via provoking-vertex copies. */
      {6, 2, true, false, false, false, 0, true},
      {6, 2, false, true, false, false, 0, true},
      {64, 64, true, true, true, true, 2, true},
      /* Works even if caller did not pre-populate nir->info.per_primitive_outputs. */
      {6, 2, true, true, true, false, 0, false},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(::testing::Message()
                   << "V" << c.max_v << "P" << c.max_p << " L=" << c.layer
                   << " VP=" << c.viewport << " PID=" << c.prim_id);
      NativeMeshSpec spec;
      spec.max_v = c.max_v;
      spec.max_p = c.max_p;
      spec.wg[0] = 32;
      spec.write_var0 = c.var0;
      spec.write_layer = c.layer;
      spec.write_viewport = c.viewport;
      spec.write_prim_id = c.prim_id;
      spec.clip_distances = c.clips;
      spec.gather_info = c.gather_info;

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      opts.attributes = true;
      opts.primitive_vertices = true;
      opts.layer_viewport = true;

      nir_shader *lowered = build_native_mesh_shader(spec);
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_nir_lower_apple9_native_mesh(lowered, true, &opts, &info,
                                                   &reason))
         << (reason ?: "");
      EXPECT_TRUE(info.writes_layer_viewport);
      EXPECT_FALSE(info.writes_point_size);
      EXPECT_EQ(info.clip_distances, c.clips);
      EXPECT_EQ(info.layout.max_vertices, c.max_v + c.max_p);

      unsigned expected_varyings =
         unsigned(c.var0) + unsigned(c.viewport) + unsigned(c.prim_id);
      EXPECT_EQ(info.layout.vertex_components,
                4u + expected_varyings + 1u + c.clips);

      /* Verify packed Layer/Viewport bit packing (layer & 0xffff | vp << 16)
       * and that the channel sits right after varyings and before ClipDist. */
      bool saw_layer_mask = false, saw_vp_shift = false, saw_pack_or = false;
      nir_foreach_block(block, nir_shader_get_entrypoint(lowered)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_iand && nir_src_is_const(alu->src[1].src) &&
                nir_src_as_uint(alu->src[1].src) == 0xffffu)
               saw_layer_mask = true;
            if (alu->op == nir_op_ishl && nir_src_is_const(alu->src[1].src) &&
                nir_src_as_uint(alu->src[1].src) == 16u)
               saw_vp_shift = true;
            if (alu->op == nir_op_ior)
               saw_pack_or = true;
         }
      }
      if (c.layer) {
         EXPECT_TRUE(saw_layer_mask);
      }
      if (c.viewport) {
         EXPECT_TRUE(saw_vp_shift);
      }
      if (c.layer && c.viewport) {
         EXPECT_TRUE(saw_pack_or);
      }

      /* Verify packed Layer/Viewport channel sits right after user varyings
       * and immediately before ClipDistances in every vertex round. */
      auto audit = audit_publication(lowered);
      unsigned layer_ch = 4 + expected_varyings;
      unsigned layer_plane =
         agx_apple9_mesh_plane_offset(&info.layout, VARYING_SLOT_LAYER, 0);
      EXPECT_TRUE(audit.channels.count({layer_ch, layer_plane}));
      for (unsigned d = 0; d < c.clips; ++d) {
         unsigned clip_plane = agx_apple9_mesh_plane_offset(
            &info.layout, VARYING_SLOT_CLIP_DIST0, d);
         EXPECT_TRUE(audit.channels.count({layer_ch + 1 + d, clip_plane}));
      }
      ralloc_free(lowered);

      /* Full compilation (for primitive_vertices, replace load_provoking_last
       * like hk_apple9_lower_prerast_sysvals does). */
      nir_shader *nir = build_native_mesh_shader(spec);
      ASSERT_TRUE(agx_nir_lower_apple9_native_mesh(nir, true, &opts, &info,
                                                   &reason))
         << (reason ?: "");
      if (info.primitive_vertices) {
         nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_provoking_last) {
                  nir_builder nb = nir_builder_at(nir_before_instr(instr));
                  nir_def_replace(&intr->def, nir_imm_int(&nb, 0));
               }
            }
         }
      }
      agx_shader_part code = {};
      ASSERT_TRUE(agx_compile_apple9_native_mesh_lowered(nir, &opts, &code,
                                                         &info, &reason))
         << (reason ?: "");
      EXPECT_TRUE(code.binary && code.info.binary_size > 0);
      EXPECT_TRUE(code.info.writes_layer_viewport);
      EXPECT_EQ(code.info.apple9_clip_distance_count, c.clips);
      EXPECT_EQ(code.info.apple9_varyings.count, expected_varyings);
      EXPECT_EQ(code.info.apple9_varyings.mask[VARYING_SLOT_LAYER], 0u);
      EXPECT_EQ(code.info.apple9_varyings.mask[VARYING_SLOT_VIEWPORT],
                c.viewport ? 1u : 0u);
      if (c.viewport) {
         EXPECT_EQ(code.info.apple9_varyings.group[VARYING_SLOT_VIEWPORT], 1u);
      }
      if (c.prim_id) {
         EXPECT_EQ(code.info.apple9_varyings.group[VARYING_SLOT_PRIMITIVE_ID], 1u);
      }
      free(code.binary);
      ralloc_free(nir);

      /* Without opts.layer_viewport, Layer/ViewportIndex remain rejected. */
      opts.layer_viewport = false;
      nir = build_native_mesh_shader(spec);
      EXPECT_FALSE(agx_nir_lower_apple9_native_mesh(nir, true, &opts, &info,
                                                    &reason));
      EXPECT_NE(reason, nullptr);
      ralloc_free(nir);
   }
}

TEST(Apple9MeshNativeExpand, ClipDistancePreservedAcrossCullPrimitiveAndSerialization)
{
   struct {
      uint16_t wg[3];
      unsigned clips, culls;
      bool cull_prim, link_clips;
   } cases[] = {
      {{32, 1, 1}, 3, 0, true, false},
      {{64, 1, 1}, 4, 0, false, false},
      {{4, 4, 4}, 2, 2, true, false},
      {{128, 1, 1}, 2, 2, true, true},
      {{32, 1, 1}, 0, 2, false, true},
      {{32, 1, 1}, 3, 3, false, true},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(::testing::Message()
                   << "wg=" << c.wg[0] << "x" << c.wg[1] << "x" << c.wg[2]
                   << " clips=" << c.clips << " culls=" << c.culls
                   << " cull_prim=" << c.cull_prim << " link=" << c.link_clips);
      NativeMeshSpec spec;
      spec.max_v = 64;
      spec.max_p = 64;
      memcpy(spec.wg, c.wg, sizeof(spec.wg));
      spec.clip_distances = c.clips;
      spec.cull_distances = c.culls;
      spec.write_cull_prim = c.cull_prim;

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      opts.attributes = true;
      opts.link_clip_distances = c.link_clips;

      nir_shader *nir = build_native_mesh_shader(spec);
      agx_shader_part code = {};
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_native_mesh(nir, true, &opts, &code, &info,
                                                 &reason))
         << (reason ?: "");
      EXPECT_EQ(info.clip_distances, c.clips);
      EXPECT_EQ(info.cull_distances, c.culls);
      EXPECT_EQ(info.cull_primitive, c.cull_prim);
      EXPECT_EQ(info.clip_linked, c.link_clips);
      EXPECT_EQ(code.info.apple9_clip_distance_count, c.clips);
      unsigned expected_varyings = c.link_clips ? (c.clips + c.culls) : 0u;
      unsigned raw_vc = 4u + c.clips + expected_varyings;
      unsigned padded_vc =
         (info.layout.variable_idx_rows && (ALIGN_POT(raw_vc, 4u) & 7u) == 0u)
            ? ALIGN_POT(raw_vc, 4u) + 1u
            : raw_vc;
      unsigned pad_extra = info.layout.vertex_components - raw_vc;
      EXPECT_TRUE(info.layout.vertex_components == raw_vc ||
                  info.layout.vertex_components == padded_vc);
      EXPECT_EQ(code.info.apple9_varyings.count,
                expected_varyings + pad_extra);
      if (c.link_clips) {
         unsigned total = c.clips + c.culls;
         EXPECT_EQ(code.info.apple9_varyings.mask[VARYING_SLOT_CLIP_DIST0],
                   BITFIELD_MASK(MIN2(total, 4u)));
         EXPECT_EQ(code.info.apple9_varyings.mask[VARYING_SLOT_CLIP_DIST1],
                   total > 4 ? BITFIELD_MASK(total - 4u) : 0u);
      }
      free(code.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9MeshNativeExpand, GlobalInvocationIdLogicalStride)
{
   struct {
      uint16_t wg[3];
      unsigned physical;
      unsigned max_v, max_p;
   } cases[] = {
      {{8, 1, 1}, 32, 24, 8},
      {{4, 2, 1}, 32, 3, 1},
      {{8, 4, 1}, 32, 24, 8},
      {{64, 1, 1}, 32, 24, 8},
      {{8, 8, 1}, 32, 24, 8},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(::testing::Message()
                   << "wg=" << c.wg[0] << "x" << c.wg[1] << "x" << c.wg[2]
                   << " T=" << c.physical);
      auto build = [&]() {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_MESH, &apple9_nir_options, "global_id_mesh");
         nir_shader *nir = b.shader;
         nir->info.io_lowered = true;
         memcpy(nir->info.workgroup_size, c.wg, sizeof(c.wg));
         nir->info.mesh.max_vertices_out = c.max_v;
         nir->info.mesh.max_primitives_out = c.max_p;
         nir->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

         nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3),
                                            nir_imm_int(&b, 1),
                                            nir_imm_int(&b, 0));
         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *lane = nir_load_local_invocation_index(&b);
         nir_push_if(&b, nir_ult_imm(&b, lane, 3));
         nir_def *pos = nir_vec4(&b, nir_u2f32(&b, nir_channel(&b, gid, 0)),
                                 nir_u2f32(&b, nir_channel(&b, gid, 1)),
                                 nir_u2f32(&b, nir_channel(&b, gid, 2)),
                                 nir_imm_float(&b, 1.0f));
         nir_store_per_vertex_output(&b, pos, lane, nir_imm_int(&b, 0),
                                     .write_mask = 0xf,
                                     .src_type = nir_type_float32,
                                     .io_semantics = {
                                        .location = VARYING_SLOT_POS,
                                        .num_slots = 1,
                                     });
         nir_pop_if(&b, NULL);
         nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
         nir_store_per_primitive_output(
            &b, nir_imm_ivec3(&b, 0, 1, 2), nir_imm_int(&b, 0),
            nir_imm_int(&b, 0), .write_mask = 0x7, .src_type = nir_type_uint32,
            .io_semantics = {
               .location = VARYING_SLOT_PRIMITIVE_INDICES,
               .num_slots = 1,
            });
         nir_pop_if(&b, NULL);
         nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
         return nir;
      };

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = c.physical;
      opts.attributes = true;

      nir_shader *lowered = build();
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_nir_lower_apple9_native_mesh(lowered, true, &opts, &info,
                                                   &reason))
         << (reason ?: "");
      bool saw_global_id = false, saw_wg_id = false;
      nir_foreach_block(block, nir_shader_get_entrypoint(lowered)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_load_global_invocation_id)
               saw_global_id = true;
            if (op == nir_intrinsic_load_workgroup_id)
               saw_wg_id = true;
         }
      }
      EXPECT_FALSE(saw_global_id);
      EXPECT_TRUE(saw_wg_id);
      ralloc_free(lowered);

      nir_shader *nir = build();
      agx_shader_part code = {};
      ASSERT_TRUE(agx_compile_apple9_native_mesh(nir, true, &opts, &code, &info,
                                                 &reason))
         << (reason ?: "");
      EXPECT_TRUE(code.binary && code.info.binary_size > 0);
      free(code.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9MeshNativeExpand, CullPrimitiveUsesSharedCompaction)
{
   for (unsigned max_p : {1u, 2u, 3u, 4u, 5u, 8u, 17u}) {
      NativeMeshSpec spec;
      spec.max_v = 6;
      spec.max_p = max_p;
      spec.wg[0] = 16;
      spec.write_cull_prim = true;

      nir_shader *nir = build_native_mesh_shader(spec);
      agx_apple9_mesh_key key = AGX_APPLE9_MESH_KEY;
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      EXPECT_FALSE(agx_nir_lower_apple9_mesh(nir, &key, &info, &reason));
      ralloc_free(nir);

      nir = build_native_mesh_shader(spec);
      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      ASSERT_TRUE(agx_nir_lower_apple9_native_mesh(nir, true, &opts, &info,
                                                   &reason))
         << (reason ?: "");
      EXPECT_TRUE(info.cull_primitive);
      EXPECT_EQ(info.cull_primitive_B % 4, 0u);
      ralloc_free(nir);
   }
}

TEST(Apple9MeshNativeExpand, SixteenBitOutputsRejectedAndWidenedAccepted)
{
   auto build_i16_mesh = [](bool per_primitive, bool widen_to_32bit) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &apple9_nir_options, "mesh_i16_io");
      nir_shader *nir = b.shader;
      nir->info.workgroup_size[0] = 32;
      nir->info.workgroup_size[1] = 1;
      nir->info.workgroup_size[2] = 1;
      nir->info.mesh.max_vertices_out = 4;
      nir->info.mesh.max_primitives_out = 2;
      nir->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

      nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 4),
                                         nir_imm_int(&b, 2),
                                         nir_imm_int(&b, 0));
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *val16 = nir_vec2(&b, nir_imm_intN_t(&b, -7, 16),
                                nir_imm_intN_t(&b, 13, 16));
      nir_def *val = widen_to_32bit ? nir_i2i32(&b, val16) : val16;
      nir_push_if(&b, nir_ult_imm(&b, lane, 4));
      nir_store_per_vertex_output(
         &b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), lane,
         nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      if (!per_primitive) {
         nir_store_per_vertex_output(
            &b, val, lane, nir_imm_int(&b, 0), .write_mask = 0x3,
            .src_type = widen_to_32bit ? nir_type_int32 : nir_type_int16,
            .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      }
      nir_pop_if(&b, NULL);

      nir_push_if(&b, nir_ult_imm(&b, lane, 2));
      nir_store_per_primitive_output(
         &b, nir_imm_ivec3(&b, 0, 1, 2), lane, nir_imm_int(&b, 0),
         .write_mask = 0x7, .src_type = nir_type_uint32,
         .io_semantics = {
            .location = VARYING_SLOT_PRIMITIVE_INDICES,
            .num_slots = 1,
         });
      if (per_primitive) {
         nir_store_per_primitive_output(
            &b, val, lane, nir_imm_int(&b, 0), .write_mask = 0x3,
            .src_type = widen_to_32bit ? nir_type_int32 : nir_type_int16,
            .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      }
      nir_pop_if(&b, NULL);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      return nir;
   };

   agx_apple9_native_mesh_options opts = {};
   opts.physical_threads = 32;
   opts.attributes = true;
   opts.primitive_vertices = true;
   opts.outputs_flat = VARYING_BIT_VAR(0);

   /* Raw 16-bit per-vertex and per-primitive outputs are rejected cleanly. */
   for (bool per_prim : {false, true}) {
      nir_shader *nir = build_i16_mesh(per_prim, false);
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      EXPECT_FALSE(agx_nir_lower_apple9_native_mesh(nir, true, &opts, &info,
                                                    &reason));
      EXPECT_NE(reason, nullptr);
      ralloc_free(nir);
   }

   /* Widened 32-bit outputs (as produced by hk_lower_io_16bit_to_32bit for
    * flat i16vec* mesh outputs) lower and compile cleanly with flat linking. */
   for (bool per_prim : {false, true}) {
      nir_shader *nir = build_i16_mesh(per_prim, true);
      agx_shader_part code = {};
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_nir_lower_apple9_native_mesh(nir, true, &opts, &info,
                                                   &reason))
         << (reason ?: "");
      if (info.primitive_vertices) {
         nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_provoking_last) {
                  nir_builder nb = nir_builder_at(nir_before_instr(instr));
                  nir_def_replace(&intr->def, nir_imm_int(&nb, 0));
               }
            }
         }
      }
      ASSERT_TRUE(agx_compile_apple9_native_mesh_lowered(nir, &opts, &code,
                                                         &info, &reason))
         << (reason ?: "");
      EXPECT_TRUE(code.binary && code.info.binary_size > 0);
      EXPECT_EQ(code.info.apple9_varyings.count, 2u);
      EXPECT_EQ(code.info.apple9_varyings.mask[VARYING_SLOT_VAR0], 0x3u);
      EXPECT_EQ(code.info.apple9_varyings.group[VARYING_SLOT_VAR0], 1u);
      EXPECT_EQ(info.layout.max_vertices, per_prim ? 6u : 4u);
      free(code.binary);
      ralloc_free(nir);
   }
}

TEST(Apple9MeshNativeExpand, GuardEmptyGridObjectAndMeshCompile)
{
   struct agx_apple9_mesh_key key = AGX_APPLE9_MESH_KEY;
   nir_shader *obj = agx_nir_apple9_taskless_object_guarded(&key);
   ASSERT_NE(obj, nullptr);
   agx_shader_part obj_code = {};
   agx_apple9_mesh_body_info obj_info = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_native_object(obj, true, &key, nullptr,
                                                &obj_code, &obj_info, &reason))
      << (reason ?: "");
   EXPECT_TRUE(obj_code.binary && obj_code.info.binary_size > 0);
   free(obj_code.binary);
   ralloc_free(obj);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_MESH, &apple9_nir_options,
                                                  "guard_empty_grid_mesh");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 3;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3), nir_imm_int(&b, 1),
                                      nir_imm_int(&b, 0));
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_push_if(&b, nir_ult_imm(&b, lane, 3));
   nir_store_per_vertex_output(
      &b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), lane, nir_imm_int(&b, 0),
      .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_pop_if(&b, nullptr);
   nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
   nir_store_per_primitive_output(
      &b, nir_imm_ivec3(&b, 0, 1, 2), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .write_mask = 0x7, .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES, .num_slots = 1});
   nir_pop_if(&b, nullptr);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   agx_apple9_native_mesh_options opts = {};
   opts.attributes = true;
   opts.guard_empty_grid = true;
   agx_shader_part mesh_code = {};
   agx_apple9_mesh_body_info mesh_info = {};
   ASSERT_TRUE(agx_compile_apple9_native_mesh(b.shader, true, &opts, &mesh_code,
                                              &mesh_info, &reason))
      << (reason ?: "");
   EXPECT_TRUE(mesh_info.guard_empty_grid);
   EXPECT_TRUE(mesh_code.binary && mesh_code.info.binary_size > 0);
   free(mesh_code.binary);
   ralloc_free(b.shader);
}

TEST(Apple9MeshNativeExpand, PerVertexLayerAndViewportPreserveLayerBits)
{
   for (bool with_vp : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &apple9_nir_options, "per_vertex_layer_vp_mesh");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.mesh.max_vertices_out = 4;
      b.shader->info.mesh.max_primitives_out = 2;
      b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3),
                                         nir_imm_int(&b, 1), nir_imm_int(&b, 0));
      for (unsigned v = 0; v < 3; ++v) {
         nir_store_per_vertex_output(
            &b, nir_imm_vec4(&b, float(v), 0.0f, 0.5f, 1.0f), nir_imm_int(&b, v),
            nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         nir_store_per_vertex_output(
            &b, nir_imm_int(&b, 5), nir_imm_int(&b, v), nir_imm_int(&b, 0),
            .write_mask = 0x1, .src_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_LAYER, .num_slots = 1});
         if (with_vp) {
            nir_store_per_vertex_output(
               &b, nir_imm_int(&b, 2), nir_imm_int(&b, v), nir_imm_int(&b, 0),
               .write_mask = 0x1, .src_type = nir_type_uint32,
               .io_semantics = {.location = VARYING_SLOT_VIEWPORT,
                                .num_slots = 1});
         }
      }
      nir_store_per_primitive_output(
         &b, nir_imm_ivec3(&b, 0, 1, 2), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
         .write_mask = 0x7, .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                          .num_slots = 1});
      nir_pop_if(&b, nullptr);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      opts.attributes = true;
      opts.layer_viewport = true;

      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_nir_lower_apple9_native_mesh(b.shader, true, &opts, &info,
                                                   &reason))
         << (reason ?: "");
      EXPECT_TRUE(info.writes_layer_viewport);

      /* Verify pack_layer_viewport preserved the per-vertex layer plane via an
       * iand(..., 0xffff) mask instead of zeroing layer bits. */
      bool found_layer_mask = false;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_iand &&
                ((nir_src_is_const(alu->src[1].src) &&
                  nir_src_as_uint(alu->src[1].src) == 0xffffu) ||
                 (nir_src_is_const(alu->src[0].src) &&
                  nir_src_as_uint(alu->src[0].src) == 0xffffu)))
               found_layer_mask = true;
         }
      }
      EXPECT_TRUE(found_layer_mask);

      agx_shader_part code = {};
      ASSERT_TRUE(agx_compile_apple9_native_mesh_lowered(b.shader, &opts, &code,
                                                         &info, &reason))
         << (reason ?: "");
      EXPECT_TRUE(code.binary && code.info.binary_size > 0);
      EXPECT_TRUE(code.info.writes_layer_viewport);
      EXPECT_EQ(code.info.apple9_varyings.count, with_vp ? 1u : 0u);
      free(code.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9MeshNativeExpand, SafeU0BUnlocksWgRows32AndGt40)
{
   /* Verify V=4 across 4..40 components (covering wg_rows == 32 at planes == 24
    * and wg_rows > 40 at planes >= 36) keeps exact unpadded vertex_components
    * and resolves a wrap-safe U0_B stride, keeping the ring unbounded. */
   for (unsigned user_comps = 0; user_comps <= 36; ++user_comps) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &apple9_nir_options, "safe_u0b_v4");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.mesh.max_vertices_out = 4;
      b.shader->info.mesh.max_primitives_out = 2;
      b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 4),
                                         nir_imm_int(&b, 2),
                                         nir_imm_int(&b, 0));
      for (unsigned v = 0; v < 4; ++v) {
         nir_store_per_vertex_output(
            &b, nir_imm_vec4(&b, float(v), 0.0f, 0.5f, 1.0f), nir_imm_int(&b, v),
            nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         for (unsigned u = 0; u < user_comps; ++u) {
            unsigned slot = VARYING_SLOT_VAR0 + u / 4;
            unsigned comp = u % 4;
            nir_store_per_vertex_output(
               &b, nir_imm_float(&b, float(u + 1)), nir_imm_int(&b, v),
               nir_imm_int(&b, 0), .write_mask = 0x1, .component = comp,
               .src_type = nir_type_float32,
               .io_semantics = {.location = slot, .num_slots = 1});
         }
      }
      nir_store_per_primitive_output(
         &b, nir_imm_ivec3(&b, 0, 1, 2), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
         .write_mask = 0x7, .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                          .num_slots = 1});
      nir_store_per_primitive_output(
         &b, nir_imm_ivec3(&b, 1, 2, 3), nir_imm_int(&b, 1), nir_imm_int(&b, 0),
         .write_mask = 0x7, .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                          .num_slots = 1});
      nir_pop_if(&b, nullptr);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      opts.attributes = true;

      agx_shader_part code = {};
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_native_mesh(b.shader, true, &opts, &code,
                                                 &info, &reason))
         << "user_comps=" << user_comps << ": " << (reason ?: "");
      unsigned raw_vc = 4u + user_comps;
      EXPECT_EQ(info.layout.vertex_components, raw_vc);
      EXPECT_EQ(code.info.apple9_varyings.count, user_comps);
      uint32_t safe_u0_b = 0, stride = 0;
      ASSERT_TRUE(agx_apple9_mesh_safe_u0_b(&info.layout, &safe_u0_b, &stride));
      unsigned planes = ALIGN_POT(raw_vc, 4u);
      unsigned rem = AGX_APPLE9_MESH_RING_ROWS % stride;
      EXPECT_TRUE(rem == 0u || rem >= planes + 4u);
      if (raw_vc >= 21u && raw_vc <= 24u) {
         /* v4_p24: planes=24, idx=4 -> U0_B=8, stride=52, rem=40 >= 24. */
         EXPECT_EQ(safe_u0_b, 8u);
         EXPECT_EQ(stride, 52u);
      }
      EXPECT_EQ(info.layout.local_size_B,
                info.layout.position_B +
                   info.layout.vertex_components * info.layout.vertex_pitch_B);
      free(code.binary);
      ralloc_free(b.shader);
   }

   /* Verify widened V=16/P=18 with 32 components (v16_p32: planes=32, idx=4 ->
    * U0_B=20, stride=164, rem=160 >= 128) compiles cleanly with exact unpadded
    * vertex_components and safe U0_B == 20. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &apple9_nir_options, "safe_u0b_v16_p32");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.mesh.max_vertices_out = 16;
      b.shader->info.mesh.max_primitives_out = 18;
      b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 16),
                                         nir_imm_int(&b, 18),
                                         nir_imm_int(&b, 0));
      for (unsigned v = 0; v < 16; ++v) {
         nir_store_per_vertex_output(
            &b, nir_imm_vec4(&b, float(v), 0.0f, 0.5f, 1.0f), nir_imm_int(&b, v),
            nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         for (unsigned u = 0; u < 28; ++u) {
            nir_store_per_vertex_output(
               &b, nir_imm_float(&b, float(u + 1)), nir_imm_int(&b, v),
               nir_imm_int(&b, 0), .write_mask = 0x1, .component = u % 4,
               .src_type = nir_type_float32,
               .io_semantics = {.location = VARYING_SLOT_VAR0 + u / 4,
                                .num_slots = 1});
         }
      }
      for (unsigned p = 0; p < 18; ++p) {
         nir_store_per_primitive_output(
            &b, nir_imm_ivec3(&b, 0, 1, 2), nir_imm_int(&b, p),
            nir_imm_int(&b, 0), .write_mask = 0x7, .src_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                             .num_slots = 1});
      }
      nir_pop_if(&b, nullptr);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      opts.attributes = true;

      agx_shader_part code = {};
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_native_mesh(b.shader, true, &opts, &code,
                                                 &info, &reason))
         << (reason ?: "");
      EXPECT_EQ(info.layout.vertex_components, 32u);
      EXPECT_EQ(code.info.apple9_varyings.count, 28u);
      uint32_t safe_u0_b = 0, stride = 0;
      ASSERT_TRUE(agx_apple9_mesh_safe_u0_b(&info.layout, &safe_u0_b, &stride));
      EXPECT_EQ(safe_u0_b, 20u);
      EXPECT_EQ(stride, 164u);
      EXPECT_FALSE(info.layout.variable_idx_rows);
      EXPECT_EQ(info.layout.fixed_idx_rows, 4u);
      free(code.binary);
      ralloc_free(b.shader);
   }

   /* Dynamic P under max_primitives=42 (>64 index bytes -> multiple index-row
    * buckets) must set variable_idx_rows=true so ring wrap is disabled, while
    * constant P=42 keeps fixed_idx_rows=8 and dynamic P under max_primitives=18
    * keeps fixed_idx_rows=4. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      unsigned max_v = mode == 2 ? 16u : 32u;
      unsigned max_p = mode == 2 ? 18u : 42u;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &apple9_nir_options, "idx_bucket_guard");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.mesh.max_vertices_out = max_v;
      b.shader->info.mesh.max_primitives_out = max_p;
      b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *gid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *prim_cnt =
         mode == 1
            ? nir_imm_int(&b, 42)
            : nir_bcsel(&b, nir_ieq_imm(&b, nir_iand_imm(&b, gid, 1), 0),
                        nir_imm_int(&b, mode == 2 ? 6 : 18),
                        nir_imm_int(&b, max_p));
      nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, max_v), prim_cnt,
                                         nir_imm_int(&b, 0));
      nir_store_per_vertex_output(
         &b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.5f, 1.0f), nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      nir_store_per_vertex_output(
         &b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f), nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      nir_store_per_primitive_output(
         &b, nir_imm_ivec3(&b, 0, 1, 2), nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .write_mask = 0x7, .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                          .num_slots = 1});
      nir_pop_if(&b, nullptr);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      opts.attributes = true;

      agx_shader_part code = {};
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_native_mesh(b.shader, true, &opts, &code,
                                                 &info, &reason))
         << "mode=" << mode << ": " << (reason ?: "");
      uint32_t safe_u0_b = 0, stride = 0;
      if (mode == 0) {
         /* Dynamic P across 4-row / 8-row index buckets: raw planes=8 (% 8 == 0)
          * is padded to 9 components (planes=12, % 8 == 4), unlocking GCD
          * multi-bucket U0_B(b=4)=84 (stride=256), U0_B(b=8)=40 (stride=128). */
         EXPECT_TRUE(info.layout.variable_idx_rows);
         EXPECT_EQ(info.layout.fixed_idx_rows, 0u);
         EXPECT_EQ(info.layout.vertex_components, 9u);
         struct agx_apple9_mesh_ring_plan plan = {};
         ASSERT_TRUE(agx_apple9_mesh_ring_plan_solve(&info.layout, &plan));
         EXPECT_EQ(plan.stride_gcd, 128u);
         EXPECT_EQ(plan.max_stride, 256u);
         EXPECT_EQ(agx_apple9_mesh_ring_plan_u0_b_for_bucket(&plan, 1), 84u);
         EXPECT_EQ(agx_apple9_mesh_ring_plan_u0_b_for_bucket(&plan, 2), 40u);
      } else if (mode == 1) {
         /* Constant P=42 -> single 8-row bucket, rem == 0 exact divisor 128. */
         EXPECT_FALSE(info.layout.variable_idx_rows);
         EXPECT_EQ(info.layout.fixed_idx_rows, 8u);
         EXPECT_EQ(info.layout.vertex_components, 8u);
         ASSERT_TRUE(agx_apple9_mesh_safe_u0_b(&info.layout, &safe_u0_b, &stride));
         EXPECT_EQ(safe_u0_b, 60u);
         EXPECT_EQ(stride, 128u);
      } else {
         /* Dynamic P under max_primitives=18 -> single 4-row bucket. */
         EXPECT_FALSE(info.layout.variable_idx_rows);
         EXPECT_EQ(info.layout.fixed_idx_rows, 4u);
         EXPECT_EQ(info.layout.vertex_components, 8u);
         ASSERT_TRUE(agx_apple9_mesh_safe_u0_b(&info.layout, &safe_u0_b, &stride));
      }
      free(code.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9MeshNativeExpand, GcdMultiBucketSafeU0BAndHighU0B)
{
   /* 1. Q6_DYNP (V=16, P=42, comps=36 -> planes=36 % 8 == 4): zero extra
    *    padding, G=256, U0_B(b=4)=28 (stride=256), U0_B(b=8)=56 (stride=512).
    * 2. Multi-bucket >2 (V=48, P=60, comps=12 -> 3 buckets b=4,8,12): closed-
    *    form modular formula, G=256, U0_B=[84,168,252], strides=[256,512,768].
    * 3. Unsolvable even padded (V=32, P=42, comps=48 -> trial planes=52 fails
    *    <= 2048): must NOT waste dummy padding planes (keeps exact 48 comps). */
   const struct {
      unsigned max_v, max_p, var_vec4s;
      unsigned exp_vc;
      bool exp_safe;
      unsigned exp_gcd, exp_max_s;
      unsigned exp_u0[3];
   } cases[] = {
      {16, 42, 8, 36, true, 256, 512, {28, 56, 0}},
      {48, 60, 2, 12, true, 256, 768, {84, 168, 252}},
      {32, 42, 11, 48, false, 0, 0, {0, 0, 0}},
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(cases); ++ci) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &apple9_nir_options, "gcd_multi_bucket");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.mesh.max_vertices_out = cases[ci].max_v;
      b.shader->info.mesh.max_primitives_out = cases[ci].max_p;
      b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *gid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *prim_cnt = nir_bcsel(
         &b, nir_ieq_imm(&b, nir_iand_imm(&b, gid, 1), 0),
         nir_imm_int(&b, 18), nir_imm_int(&b, cases[ci].max_p));
      nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, cases[ci].max_v),
                                         prim_cnt, nir_imm_int(&b, 0));
      nir_store_per_vertex_output(
         &b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.5f, 1.0f), nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      for (unsigned v = 0; v < cases[ci].var_vec4s; ++v) {
         nir_store_per_vertex_output(
            &b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f), nir_imm_int(&b, 0),
            nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_VAR0 + v, .num_slots = 1});
      }
      nir_store_per_primitive_output(
         &b, nir_imm_ivec3(&b, 0, 1, 2), nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .write_mask = 0x7, .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                          .num_slots = 1});
      nir_pop_if(&b, nullptr);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      opts.attributes = true;

      agx_shader_part code = {};
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_native_mesh(b.shader, true, &opts, &code,
                                                 &info, &reason))
         << "ci=" << ci << ": " << (reason ?: "");
      EXPECT_TRUE(info.layout.variable_idx_rows);
      EXPECT_EQ(info.layout.vertex_components, cases[ci].exp_vc);
      struct agx_apple9_mesh_ring_plan plan = {};
      EXPECT_EQ(agx_apple9_mesh_ring_plan_solve(&info.layout, &plan),
                cases[ci].exp_safe);
      if (cases[ci].exp_safe) {
         EXPECT_EQ(plan.stride_gcd, cases[ci].exp_gcd);
         EXPECT_EQ(plan.max_stride, cases[ci].exp_max_s);
         for (unsigned k = 0; k < 3 && cases[ci].exp_u0[k]; ++k) {
            EXPECT_EQ(agx_apple9_mesh_ring_plan_u0_b_for_bucket(&plan, k + 1),
                      cases[ci].exp_u0[k]);
         }
      }
      free(code.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9MeshNativeExpand, HardwarePrimitivePlane0xd0AndGetSr0xe2)
{
   /* Verify G5 hardware 0xd0 per-primitive output plane:
    * 1. Mesh shader writing V=8/P=4 with smooth VAR0 (4 comps), linear VAR1
    *    (1 comp), and per-primitive VAR2 (4 comps) routes per-primitive output
    *    to 0xd0 via GET_SR 0xe2/0xe3 (never stale 0x62/0x63) and sets
    *    apple9_primitive_components == 4.
    * 2. Fragment shader reading load_mesh_primitive_word_offset_apple9_agx and
    *    load_mesh_primitive_handle_apple9_agx compiles cleanly, sets
    *    apple9_reads_mesh_primitive_outputs == true, and reserves +2 CF slots. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &apple9_nir_options, "hw_prim_0xd0_mesh");
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 8;
   b.shader->info.mesh.max_primitives_out = 4;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 8),
                                      nir_imm_int(&b, 4), nir_imm_int(&b, 0));
   nir_pop_if(&b, nullptr);
   nir_push_if(&b, nir_ult_imm(&b, lane, 8));
   nir_store_per_vertex_output(
      &b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.5f, 1.0f), lane, nir_imm_int(&b, 0),
      .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_store_per_vertex_output(
      &b, nir_imm_vec4(&b, 1.0f, 2.0f, 3.0f, 4.0f), lane, nir_imm_int(&b, 0),
      .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_store_per_vertex_output(
      &b, nir_imm_float(&b, 5.0f), lane, nir_imm_int(&b, 0),
      .write_mask = 0x1, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR1, .num_slots = 1});
   nir_pop_if(&b, nullptr);
   nir_push_if(&b, nir_ult_imm(&b, lane, 4));
   nir_store_per_primitive_output(
      &b, nir_imm_ivec3(&b, 0, 1, 2), lane, nir_imm_int(&b, 0),
      .write_mask = 0x7, .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                       .num_slots = 1});
   nir_store_per_primitive_output(
      &b, nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f), lane, nir_imm_int(&b, 0),
      .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR2, .num_slots = 1});
   nir_pop_if(&b, nullptr);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   agx_apple9_native_mesh_options opts = {};
   opts.physical_threads = 32;
   opts.attributes = true;
   opts.hw_primitive_outputs = true;
   opts.outputs_linear = VARYING_BIT_VAR(1);

   agx_shader_part code = {};
   agx_apple9_mesh_body_info info = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_native_mesh(b.shader, true, &opts, &code,
                                              &info, &reason))
      << (reason ?: "");
   EXPECT_EQ(info.layout.primitive_components, 4u);
   EXPECT_EQ(info.layout.primitive_stride_B, 16u);
   EXPECT_EQ(code.info.apple9_primitive_components, 4u);
   EXPECT_EQ(code.info.apple9_varyings.count, 5u);
   EXPECT_EQ(code.info.apple9_varyings.group[VARYING_SLOT_VAR0], 0u);
   EXPECT_EQ(code.info.apple9_varyings.group[VARYING_SLOT_VAR1], 2u);

   /* Scan emitted binary for GET_SR 0xe2 (32-bit, low nibble 0x0c) and 0xe3
    * (zext16, low nibble 0x04), and verify stale 0x62/0x63 are absent. */
   bool found_e2 = false, found_e3 = false, found_62_63 = false;
   const uint8_t *bytes = static_cast<const uint8_t *>(code.binary);
   for (unsigned off = 0; off + 4 <= code.info.binary_size; off += 2) {
      const uint8_t *ins = bytes + off;
      if (((ins[0] & 0x0f) == 0x0c || (ins[0] & 0x0f) == 0x04) &&
          (ins[3] & 0x1f) == 0x06) {
         if (ins[1] == 0xe2 && (ins[0] & 0x0f) == 0x0c)
            found_e2 = true;
         else if (ins[1] == 0xe3 && (ins[0] & 0x0f) == 0x04)
            found_e3 = true;
         else if (ins[1] == 0x62 || ins[1] == 0x63)
            found_62_63 = true;
      }
   }
   EXPECT_TRUE(found_e2);
   EXPECT_TRUE(found_e3);
   EXPECT_FALSE(found_62_63);
   free(code.binary);
   ralloc_free(b.shader);

   /* Fragment side: reading 0xd0 word_offset + handle via DEVICE_LOAD. */
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &apple9_nir_options, "hw_prim_0xd0_fs");
   fb.shader->info.io_lowered = true;
   nir_def *word_off = nir_load_mesh_primitive_word_offset_apple9_agx(&fb);
   nir_def *handle = nir_load_mesh_primitive_handle_apple9_agx(&fb);
   nir_def *base = nir_ishl_imm(&fb, nir_u2u64(&fb, handle), 16);
   nir_def *addr =
      nir_iadd(&fb, base, nir_ishl_imm(&fb, nir_u2u64(&fb, word_off), 2));
   nir_def *val = nir_load_global(&fb, 4, 32, addr, .align_mul = 4);
   nir_store_output(&fb, val, nir_imm_int(&fb, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0,
                                     .num_slots = 1});
   nir_shader_gather_info(fb.shader, nir_shader_get_entrypoint(fb.shader));

   agx_shader_part fs_code = {};
   ASSERT_TRUE(agx_compile_apple9_fragment_mrt(fb.shader, NULL, NULL, 1,
                                               &fs_code, &reason))
      << (reason ?: "");
   EXPECT_TRUE(fs_code.info.apple9_reads_mesh_primitive_outputs);
   EXPECT_GE(fs_code.info.varyings.fs.nr_cf, 3u); /* 1/W + word_off + handle */
   free(fs_code.binary);
   ralloc_free(fb.shader);
}

TEST(Apple9MeshNativeExpand, CondRenderQueriesDecoupledPayloadAndReadbacks)
{
   /* 1. G9 + G10 + G7 on native OBJECT: cond_render_guard, query_instrumentation
    *    (sets apple9_atomic_frame_size > 0), and decoupled payload_data_offset_B=16
    *    (child grid at 0xe0/0xe1 + 0, user payload at +16 B). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_TASK, &apple9_nir_options, "decoupled_cond_query_task");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.task_payload_size = 64;

      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      nir_store_task_payload(&b, nir_imm_int(&b, 0x12345678),
                             nir_imm_int(&b, 0), .base = 0, .write_mask = 1,
                             .align_mul = 4);
      nir_launch_mesh_workgroups(&b, nir_imm_ivec3(&b, 4, 2, 1));
      nir_pop_if(&b, nullptr);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      struct agx_apple9_mesh_key key = AGX_APPLE9_MESH_KEY;
      key.physical_threads = 32;
      struct agx_apple9_native_object_options opts = {};
      opts.payload_stride_B = 64;
      opts.write_child_grid = true;
      opts.hw_payload = true;
      opts.payload_data_offset_B = 16;
      opts.cond_render_guard = true;
      opts.cond_render_ubo = 0;
      opts.cond_render_pred_offset_B = 64;
      opts.cond_render_inv_offset_B = 72;
      opts.query_instrumentation = true;
      opts.query_ubo = 0;
      opts.query_offset_B = 56;

      struct agx_shader_part part = {};
      struct agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_native_object(
         b.shader, true, &key, &opts, &part, &info, &reason))
         << (reason ?: "");
      EXPECT_TRUE(info.cond_render_guard);
      EXPECT_TRUE(info.query_instrumented);
      EXPECT_EQ(info.key.payload_data_offset_B, 16u);
      EXPECT_EQ(agx_apple9_task_payload_alloc_bytes(&info), 80u);
      EXPECT_GT(part.info.apple9_atomic_frame_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. G10 + G7 + G12 + G19 on native MESH: query_instrumentation, decoupled
    *    payload_data_offset_B=16, lines topology with CullPrimitive +
    *    CullDistance + readbacks (gl_CullPrimitiveEXT, gl_CullDistance,
    *    gl_PrimitiveLineIndicesEXT). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &apple9_nir_options, "decoupled_query_cull_readback_mesh");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.mesh.max_vertices_out = 16;
      b.shader->info.mesh.max_primitives_out = 8;
      b.shader->info.mesh.primitive_type = MESA_PRIM_LINES;
      b.shader->info.task_payload_size = 32;

      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *nwg = nir_load_num_workgroups(&b);
      nir_def *pl = nir_load_task_payload(&b, 1, 32, nir_imm_int(&b, 0),
                                          .base = 0, .align_mul = 4);
      nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 16),
                                         nir_imm_int(&b, 8), nir_imm_int(&b, 0));
      nir_pop_if(&b, nullptr);
      nir_push_if(&b, nir_ult_imm(&b, lane, 16));
      nir_store_per_vertex_output(
         &b, nir_vec4(&b, nir_u2f32(&b, pl), nir_u2f32(&b, nir_channel(&b, nwg, 0)),
                      nir_imm_float(&b, 0.5f), nir_imm_float(&b, 1.0f)),
         lane, nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      nir_store_per_vertex_output(
         &b, nir_imm_float(&b, -1.0f), lane, nir_imm_int(&b, 0),
         .write_mask = 1, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_CLIP_DIST0, .num_slots = 1});
      nir_def *cd_rb = nir_load_per_vertex_output(
         &b, 1, 32, lane, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_CLIP_DIST0, .num_slots = 1});
      nir_store_per_vertex_output(
         &b, cd_rb, lane, nir_imm_int(&b, 0), .write_mask = 1,
         .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      nir_pop_if(&b, nullptr);
      nir_push_if(&b, nir_ult_imm(&b, lane, 8));
      nir_store_per_primitive_output(
         &b, nir_vec2(&b, nir_imul_imm(&b, lane, 2),
                      nir_iadd_imm(&b, nir_imul_imm(&b, lane, 2), 1)),
         lane, nir_imm_int(&b, 0), .write_mask = 0x3, .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                          .num_slots = 1});
      nir_def *idx_rb = nir_load_per_primitive_output(
         &b, 2, 32, lane, nir_imm_int(&b, 0), .dest_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                          .num_slots = 1});
      nir_store_per_primitive_output(
         &b, nir_ieq_imm(&b, nir_channel(&b, idx_rb, 0), 0), lane,
         nir_imm_int(&b, 0), .write_mask = 1, .src_type = nir_type_bool1,
         .io_semantics = {.location = VARYING_SLOT_CULL_PRIMITIVE,
                          .num_slots = 1});
      nir_def *cp_rb = nir_load_per_primitive_output(
         &b, 1, 1, lane, nir_imm_int(&b, 0), .dest_type = nir_type_bool1,
         .io_semantics = {.location = VARYING_SLOT_CULL_PRIMITIVE,
                          .num_slots = 1});
      nir_store_per_primitive_output(
         &b, nir_inot(&b, cp_rb), lane, nir_imm_int(&b, 0), .write_mask = 1,
         .src_type = nir_type_bool1,
         .io_semantics = {.location = VARYING_SLOT_CULL_PRIMITIVE,
                          .num_slots = 1});
      nir_pop_if(&b, nullptr);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
      b.shader->info.cull_distance_array_size = 1;

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      opts.attributes = true;
      opts.native_object_payload = true;
      opts.native_object_hw_payload = true;
      opts.native_object_payload_stride_B = 32;
      opts.native_object_payload_data_offset_B = 16;
      opts.query_instrumentation = true;
      opts.query_ubo = 0;
      opts.query_offset_B = 56;

      agx_shader_part code = {};
      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_native_mesh(b.shader, true, &opts, &code,
                                                 &info, &reason))
         << (reason ?: "");
      EXPECT_TRUE(info.query_instrumented);
      EXPECT_TRUE(info.reads_child_grid);
      EXPECT_EQ(info.key.payload_data_offset_B, 16u);
      EXPECT_EQ(agx_apple9_task_payload_alloc_bytes(&info), 48u);
      EXPECT_TRUE(info.cull_primitive);
      EXPECT_EQ(info.cull_distances, 1u);
      EXPECT_GT(code.info.apple9_atomic_frame_size, 0u);
      free(code.binary);
      ralloc_free(b.shader);
   }
}

TEST(Apple9Mesh, TightEmittedVertexBoundAndV128P128Hw0xd0)
{
   /* Over-declared V=256/P=256 shaders emitting constant (32/64/96, 32)
    * (matching dEQP-VK.mesh_shader.ext.query.*) must record a tight
    * max_emitted_vertices bound so ring_plan_solve finds a wrap-safe U0_B <= 256. */
   const struct {
      enum mesa_prim prim;
      unsigned v, p;
   } query_cases[] = {
      {MESA_PRIM_POINTS, 32, 32},
      {MESA_PRIM_LINES, 64, 32},
      {MESA_PRIM_TRIANGLES, 96, 32},
   };
   for (const auto &c : query_cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &apple9_nir_options, "query_v256_const_emit");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.mesh.primitive_type = c.prim;
      b.shader->info.mesh.max_vertices_out = 256;
      b.shader->info.mesh.max_primitives_out = 256;
      nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, c.v),
                                         nir_imm_int(&b, c.p),
                                         nir_imm_int(&b, 0));
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_store_per_vertex_output(
         &b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), lane,
         nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      unsigned k = agx_apple9_mesh_indices_per_primitive(c.prim);
      nir_store_per_primitive_output(
         &b, nir_imm_zero(&b, k, 32), lane, nir_imm_int(&b, 0),
         .write_mask = BITFIELD_MASK(k), .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                          .num_slots = 1});
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      opts.attributes = true;
      opts.primitive_vertices = true;

      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_nir_lower_apple9_native_mesh(b.shader, true, &opts, &info,
                                                   &reason))
         << (reason ?: "");
      EXPECT_EQ(info.layout.max_vertices, 256u);
      EXPECT_EQ(info.layout.max_emitted_vertices, c.v);
      EXPECT_FALSE(info.layout.variable_idx_rows);
      agx_apple9_mesh_ring_plan plan = {};
      EXPECT_TRUE(agx_apple9_mesh_ring_plan_solve(&info.layout, &plan));
      EXPECT_LE(plan.const_u0_b, AGX_APPLE9_MESH_SAFE_U0_B_MAX);
      EXPECT_GE(plan.const_u0_b, c.v);
      ralloc_free(b.shader);
   }

   /* V=128/P=128 points with perprimitiveEXT and bcsel(cond, 0, 128) counts
    * (matching misc.many_task_mesh_work_groups_*) must route to 0xd0 (avoiding
    * V=256 duplication) and keep a single wrap-safe bucket U0_B=252 <= 256. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &apple9_nir_options, "v128_p128_bcsel");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.mesh.primitive_type = MESA_PRIM_POINTS;
      b.shader->info.mesh.max_vertices_out = 128;
      b.shader->info.mesh.max_primitives_out = 128;
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, nir_load_workgroup_id(&b), 0), 999);
      nir_def *cnt = nir_bcsel(&b, cond, nir_imm_int(&b, 128), nir_imm_int(&b, 0));
      nir_set_vertex_and_primitive_count(&b, cnt, cnt, nir_imm_int(&b, 0));
      nir_store_per_vertex_output(
         &b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), lane,
         nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      nir_store_per_primitive_output(
         &b, lane, lane, nir_imm_int(&b, 0), .write_mask = 0x1,
         .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                          .num_slots = 1});
      nir_store_per_primitive_output(
         &b, nir_imm_vec4(&b, 0.0f, 0.0f, 1.0f, 1.0f), lane,
         nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      opts.attributes = true;
      opts.primitive_vertices = true;

      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_nir_lower_apple9_native_mesh(b.shader, true, &opts, &info,
                                                   &reason))
         << (reason ?: "");
      EXPECT_EQ(info.layout.max_vertices, 128u);
      EXPECT_EQ(info.layout.primitive_components, 4u);
      EXPECT_FALSE(info.layout.variable_idx_rows);
      EXPECT_EQ(info.layout.fixed_idx_rows, 8u);
      agx_apple9_mesh_ring_plan plan = {};
      EXPECT_TRUE(agx_apple9_mesh_ring_plan_solve(&info.layout, &plan));
      EXPECT_LE(plan.const_u0_b, AGX_APPLE9_MESH_SAFE_U0_B_MAX);
      EXPECT_GE(plan.const_u0_b, 128u);
      EXPECT_EQ(plan.const_u0_b, 168u);
      EXPECT_EQ(plan.max_stride, 344u);
      EXPECT_GE(AGX_APPLE9_MESH_RING_ROWS % plan.max_stride, plan.max_live_rows);
      ralloc_free(b.shader);
   }

   /* Provoking-vertex duplication inserts umin(v, vbase) before validate():
    * V=128/P=127 triangles emitting (16, 8) with one per-primitive vec4 must
    * tighten max_emitted_vertices to 16 + 8 = 24 and solve wrap-safe stride 76
    * (whereas un-tightened V=255 has no wrap-safe stride <= 256). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &apple9_nir_options, "v128_p127_dup_umin");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
      b.shader->info.mesh.max_vertices_out = 128;
      b.shader->info.mesh.max_primitives_out = 127;
      nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 16),
                                         nir_imm_int(&b, 8),
                                         nir_imm_int(&b, 0));
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_store_per_vertex_output(
         &b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), lane,
         nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      nir_store_per_primitive_output(
         &b, nir_imm_ivec3(&b, 0, 1, 2), lane, nir_imm_int(&b, 0),
         .write_mask = 0x7, .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                          .num_slots = 1});
      nir_store_per_primitive_output(
         &b, nir_imm_vec4(&b, 0.0f, 1.0f, 0.0f, 1.0f), lane,
         nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      opts.attributes = true;
      opts.primitive_vertices = true;

      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_nir_lower_apple9_native_mesh(b.shader, true, &opts, &info,
                                                   &reason))
         << (reason ?: "");
      EXPECT_EQ(info.layout.max_vertices, 255u);
      EXPECT_EQ(info.layout.max_emitted_vertices, 24u);
      EXPECT_EQ(info.layout.primitive_components, 0u);
      EXPECT_EQ(info.layout.vertex_components, 8u);
      EXPECT_FALSE(info.layout.variable_idx_rows);
      EXPECT_EQ(info.layout.fixed_idx_rows, 4u);
      agx_apple9_mesh_ring_plan plan = {};
      EXPECT_TRUE(agx_apple9_mesh_ring_plan_solve(&info.layout, &plan));
      EXPECT_LE(plan.const_u0_b, AGX_APPLE9_MESH_SAFE_U0_B_MAX);
      EXPECT_EQ(plan.max_stride, 76u);
      EXPECT_GE(AGX_APPLE9_MESH_RING_ROWS % plan.max_stride, plan.max_live_rows);
      ralloc_free(b.shader);
   }
}

TEST(Apple9NativeMesh, HardwarePrimitivePlaneReservesTwoFragmentCoefficients)
{
   /* Hardware 0xd0 per-primitive outputs consume two flat fragment coefficients
    * (word offset + handle) on top of 1/W (cf=0) and ordinary varyings.
    * 122 varying scalars (cf 1..122, link cf 123..124) must lower and pack;
    * 123 varying scalars (handle cf=125 > VIR_ITER_FLAT imm_max=124) must be
    * rejected cleanly at mesh lowering rather than failing later in FS pack. */
   for (unsigned scalar_varyings : {122u, 123u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &apple9_nir_options, "mesh_prim_cf_bound");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.mesh.max_vertices_out = 3;
      b.shader->info.mesh.max_primitives_out = 1;
      b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
      nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3),
                                         nir_imm_int(&b, 1), nir_imm_int(&b, 0));
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_store_per_vertex_output(
         &b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), lane,
         nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      unsigned rem = scalar_varyings;
      for (unsigned slot = 0; rem > 0; ++slot) {
         unsigned comps = MIN2(rem, 4u);
         nir_def *vals[4] = {nir_imm_float(&b, 1.0f), nir_imm_float(&b, 2.0f),
                             nir_imm_float(&b, 3.0f), nir_imm_float(&b, 4.0f)};
         nir_store_per_vertex_output(
            &b, nir_vec(&b, vals, comps), lane, nir_imm_int(&b, 0),
            .write_mask = BITFIELD_MASK(comps), .src_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_VAR0 + slot,
                             .num_slots = 1});
         rem -= comps;
      }
      nir_store_per_primitive_output(
         &b, nir_imm_ivec3(&b, 0, 1, 2), lane, nir_imm_int(&b, 0),
         .write_mask = 0x7, .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                          .num_slots = 1});
      nir_store_per_primitive_output(
         &b, nir_imm_int(&b, 42), lane, nir_imm_int(&b, 0),
         .write_mask = 0x1, .src_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_VAR31, .num_slots = 1});
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      agx_apple9_native_mesh_options opts = {};
      opts.physical_threads = 32;
      opts.attributes = true;
      opts.primitive_vertices = true;
      opts.hw_primitive_outputs = true;

      agx_apple9_mesh_body_info info = {};
      const char *reason = nullptr;
      bool ok = agx_nir_lower_apple9_native_mesh(b.shader, true, &opts, &info,
                                                 &reason);
      if (scalar_varyings == 122u) {
         ASSERT_TRUE(ok) << (reason ?: "");
         EXPECT_GT(info.layout.primitive_components, 0u);
         agx_shader_part mesh_part = {};
         ASSERT_TRUE(agx_compile_apple9_native_mesh_lowered(
            b.shader, &opts, &mesh_part, &info, &reason))
            << (reason ?: "");
         EXPECT_EQ(mesh_part.info.apple9_varyings.count, 122u);

         /* Matching FS reading both word_offset (cf=123) and handle (cf=124)
          * must compile and pack cleanly. */
         nir_builder fb = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &apple9_nir_options, "fs_prim_cf_124");
         fb.shader->info.io_lowered = true;
         nir_def *off = nir_load_mesh_primitive_word_offset_apple9_agx(&fb);
         nir_def *hdl = nir_load_mesh_primitive_handle_apple9_agx(&fb);
         nir_def *color = nir_vec4(&fb, nir_u2f32(&fb, off),
                                   nir_u2f32(&fb, hdl), nir_imm_float(&fb, 0.0f),
                                   nir_imm_float(&fb, 1.0f));
         nir_store_output(&fb, color, nir_imm_int(&fb, 0), .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics = {.location = FRAG_RESULT_DATA0,
                                           .num_slots = 1});
         nir_shader_gather_info(fb.shader, nir_shader_get_entrypoint(fb.shader));
         agx_shader_part fs_part = {};
         const char *fs_reason = nullptr;
         EXPECT_TRUE(agx_compile_apple9_fragment_mrt(
            fb.shader, &mesh_part.info.apple9_varyings, nullptr, 1, &fs_part,
            &fs_reason))
            << (fs_reason ?: "");
         EXPECT_EQ(fs_part.info.varyings.fs.nr_cf, 125u);
         free(fs_part.binary);
         free(mesh_part.binary);
         ralloc_free(fb.shader);
      } else {
         EXPECT_FALSE(ok);
         EXPECT_NE(reason, nullptr);
      }
      ralloc_free(b.shader);
   }
}
