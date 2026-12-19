/*
 * Copyright 2026 Niklas Sheth
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple10_isa.h"
#include "agx_apple10_pack.h"
#include "agx_apple9_encoding.h"
#include "agx_apple9_ir.h"
#include "agx_apple9_ir_priv.h"
#include "agx_compile_apple9.h"
#include "apple9_ra_assign.h"
#include "agx_nir.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static std::string
hex_of(const uint8_t *bytes, unsigned len)
{
   std::string out;
   out.reserve(len * 2);
   for (unsigned i = 0; i < len; ++i) {
      char buf[3];
      snprintf(buf, sizeof(buf), "%02x", bytes[i]);
      out += buf;
   }
   return out;
}

static unsigned
get_bit(const uint8_t *bytes, unsigned bit)
{
   return (bytes[bit / 8] >> (bit % 8)) & 1u;
}

static unsigned
get_field(const uint8_t *bytes, const uint8_t *bits, unsigned n)
{
   unsigned v = 0;
   for (unsigned i = 0; i < n; ++i)
      v |= get_bit(bytes, bits[i]) << i;
   return v;
}

static std::string
pack_a10(const struct agx_apple9_vir_instr &I)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   if (!agx_apple9_pack_vir_instruction_arch(&I, AGX_ARCH_APPLE10, &packed,
                                             &reason))
      return "FAILED:" + std::string(reason ? reason : "unknown");
   return hex_of(packed.bytes, packed.length);
}

static agx_apple9_vir_instr
mk_a10(agx_apple9_vir_opcode op, a9_dst dst,
       std::initializer_list<a9_src> srcs, uint32_t imm = 0)
{
   agx_apple9_vir_instr I = {};
   I.op = op;
   I.dst = dst;
   I.immediate = imm;
   I.nr_srcs = srcs.size();
   assert(srcs.size() <= A9_INLINE_SRCS);
   unsigned idx = 0;
   for (a9_src s : srcs)
      I.srcs[idx++] = s;
   return I;
}

static a9_src
gpr(uint32_t r, bool kill = false, bool cache = false)
{
   a9_src s = a9_gpr(r);
   s.kill = kill ? 1u : 0u;
   s.cache = cache ? 1u : 0u;
   return s;
}

struct scoped_env {
   std::string name, saved;
   bool had;
   scoped_env(const char *n, const char *v) : name(n)
   {
      const char *s = getenv(n);
      had = s != nullptr;
      if (s)
         saved = s;
      if (v)
         setenv(n, v, 1);
      else
         unsetenv(n);
   }
   ~scoped_env()
   {
      if (had)
         setenv(name.c_str(), saved.c_str(), 1);
      else
         unsetenv(name.c_str());
   }
};

static nir_builder
apple10_compute_builder(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &apple9_nir_options, "%s",
                                                  name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

/* --- Apple10 Packer Hardware Vectors --- */

TEST(Apple10Packer, IntegerMatchesHardwareVectors)
{
   /* Hardware vectors (bit 3 = slot-7 wait bit cleared when wait_mask == 0;
    * slot 7 is always set by put_alu_wait_mask(..., true) matching Metal's
    * scoreboard contract on Apple10). */
   struct vec {
      agx_apple9_vir_instr I;
      const char *hex;
   } vectors[] = {
      /* r2 = r1 + r3 (both released / both kept) */
      {mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(2, 1), {gpr(1, true), gpr(3, true)}),
       "2f02043a2100a30aa8802100"},
      {mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(2, 1), {gpr(1, false), gpr(3, false)}),
       "2f02043a2100a30a88800100"},
      /* r2 = r1 - r3 (both released / both kept) */
      {mk_a10(AGX_APPLE9_VIR_ISUB, a9_dst_gpr(2, 1), {gpr(1, true), gpr(3, true)}),
       "2f02041a2500a20a88812100"},
      {mk_a10(AGX_APPLE9_VIR_ISUB, a9_dst_gpr(2, 1), {gpr(1, false), gpr(3, false)}),
       "2f02041a2100a20a88810100"},
      /* r2 = r1 * r3 + r4 (released / kept) */
      {mk_a10(AGX_APPLE9_VIR_IMAD, a9_dst_gpr(2, 1),
              {gpr(1, true), gpr(3, true), gpr(4, true)}),
       "2f02043a2100a10aa880e0000800"},
      {mk_a10(AGX_APPLE9_VIR_IMAD, a9_dst_gpr(2, 1),
              {gpr(1, false), gpr(3, false), gpr(4, false)}),
       "2f02043a2100a10a888040000800"},
      /* Variable shifts */
      {mk_a10(AGX_APPLE9_VIR_ISHL, a9_dst_gpr(2, 1), {gpr(1, true), gpr(3, true)}),
       "2f02001a2600a00a888120340000"},
      {mk_a10(AGX_APPLE9_VIR_USHR, a9_dst_gpr(2, 1), {gpr(1, false), gpr(3, false)}),
       "2f02001a2200a10a888100340000"},
      {mk_a10(AGX_APPLE9_VIR_ISHR, a9_dst_gpr(2, 1), {gpr(1, true), gpr(3, true)}),
       "2f02001a2600a30a88816000"},
      {mk_a10(AGX_APPLE9_VIR_ISHR, a9_dst_gpr(2, 1), {gpr(1, false), gpr(3, false)}),
       "2f02001a2200a30a88814000"},
      /* Immediates */
      {mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(2, 1), {gpr(1, false), a9_imm(200)}),
       "2f00045a2500a30aab800100"},
      {mk_a10(AGX_APPLE9_VIR_USHR, a9_dst_gpr(2, 1), {gpr(1, true)}, 3),
       "2f02001a2600a10af88000340000"},
      {mk_a10(AGX_APPLE9_VIR_IMAD, a9_dst_gpr(2, 1),
              {gpr(1, true), a9_imm(7), a9_imm(0)}),
       "2f03043a2500a10aa88020000102"},
      /* 32x32 -> 64 multiply */
      {mk_a10(AGX_APPLE9_VIR_IMUL_WIDE, a9_dst_gpr(2, 2),
              {gpr(1, true), gpr(3, true)}),
       "2f0204122100a90aa8802030"},
   };
   for (const vec &v : vectors)
      EXPECT_EQ(pack_a10(v.I), v.hex);
}

TEST(Apple10Packer, SaturatingAddMatchesHardwareVectors)
{
   auto mk_sat = [](agx_apple9_vir_opcode op, bool is_signed) {
      agx_apple9_vir_instr I =
         mk_a10(op, a9_dst_gpr(0, 1), {gpr(5, false), gpr(6, false)});
      I.saturate = 1;
      if (is_signed) {
         I.srcs[0].sext = 1;
         I.srcs[1].sext = 1;
      }
      return I;
   };
   /* Note bit 3 (wait slot 7) is set in packed ALU instructions. */
   EXPECT_EQ(pack_a10(mk_sat(AGX_APPLE9_VIR_IADD, false)), "2f00047a2100a30298820100");
   EXPECT_EQ(pack_a10(mk_sat(AGX_APPLE9_VIR_IADD, true)),  "2f00047a2100a3029882c100");
   EXPECT_EQ(pack_a10(mk_sat(AGX_APPLE9_VIR_ISUB, false)), "2f02045a2100a20218830100");
   EXPECT_EQ(pack_a10(mk_sat(AGX_APPLE9_VIR_ISUB, true)),  "2f02045a2108a20218834100");

   /* Reject half/immediate operands with saturate. */
   agx_apple9_vir_instr bad = mk_sat(AGX_APPLE9_VIR_IADD, false);
   bad.srcs[0].half = 1;
   agx_apple9_packed_instruction packed = {};
   EXPECT_FALSE(agx_apple9_pack_vir_instruction_arch(&bad, AGX_ARCH_APPLE10,
                                                     &packed, nullptr));
   bad = mk_sat(AGX_APPLE9_VIR_IADD, false);
   bad.srcs[1] = a9_imm(1);
   EXPECT_FALSE(agx_apple9_pack_vir_instruction_arch(&bad, AGX_ARCH_APPLE10,
                                                     &packed, nullptr));
}

TEST(Apple10Packer, UnaryAndSpecialMatchesHardwareVectors)
{
   auto mk_sp = [](agx_apple9_vir_opcode op, bool keep, bool neg = false,
                   bool abs = false, bool sat = false, uint32_t imm = 0) {
      agx_apple9_vir_instr I =
         mk_a10(op, a9_dst_gpr(2, 1), {gpr(1, !keep)}, imm);
      I.srcs[0].neg = neg;
      I.srcs[0].abs = abs;
      I.saturate = sat;
      return I;
   };
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_FRCP, false)), "2f0204182220a10a3000");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_FRCP, false, false, false, false, 3)),
             "2f0204182220a10a3000");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_FRCP, true, true, true, true)),
             "2f0204182228a10a10a0");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_FRSQ, true)), "2f0204182220a30a1000");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_FEXP2, false)), "2f02040a2220a50a3000");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_FLOG2, true, true)), "2f02040a2220a40a5000");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_FFLOOR, true)), "2f0204182220a00a5000");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_FTRUNC, false)), "2f0204182220a00af000");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_FSIN_FACTOR, true)), "2f0204182220a60a1000");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_FSQRT_FACTOR, true)), "2f0204182220a20a1000");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_HRCP, true)), "2f0204122220a10a0800");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_HRCP_F32, true)), "2f0204182220a10a0800");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_HEXP2, true)), "2f0204082230a50a0800");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_BIT_REVERSE, false)), "2f02001a2600a90a0800");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_UFIND_MSB, true)), "2f82001a2a00ab0a0800");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_BIT_COUNT, false)), "2f0200803230aa0a0400");
   EXPECT_EQ(pack_a10(mk_sp(AGX_APPLE9_VIR_USHR, false, false, false, false,
                            3u | (5u << AGX_APPLE9_SHIFT_WIDTH_SHIFT))),
             "2f02001a2600a10af88000340050");

   /* High-register popcount (r120 <- r100). */
   agx_apple9_vir_instr pop_hi =
      mk_a10(AGX_APPLE9_VIR_BIT_COUNT, a9_dst_gpr(120, 1), {gpr(100, true)});
   EXPECT_EQ(pack_a10(pop_hi).size(), 20u);
}

TEST(Apple10Packer, ControlFlowAndBranchBounds)
{
   auto mk_cf = [](agx_apple9_vir_opcode op, uint32_t imm = 0) {
      return mk_a10(op, a9_dst_none(), {}, imm);
   };
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_EXEC_MASK_PUSH,
                            AGX_APPLE9_EXEC_MASK_PREDICATE(0))), "1e00000e");
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_EXEC_MASK_PUSH,
                            AGX_APPLE9_EXEC_MASK_PREDICATE(2) |
                               AGX_APPLE9_EXEC_MASK_INVERT)), "1e20020e");
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_EXEC_MASK_PUSH,
                            AGX_APPLE9_EXEC_MASK_TRUE)), "1e60000e");
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_EXEC_MASK_ELSE)), "5e63400e");
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_EXEC_MASK_POP)), "3e03400e");
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_LOOP_MASK_PUSH)), "9e60000e");
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_LOOP_MASK_UPDATE,
                            AGX_APPLE9_LOOP_MASK_PREDICATE(1) |
                               AGX_APPLE9_LOOP_MASK_INVERT)), "fe10020e");
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_LOOP_MASK_POP)), "be03400e");
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_BREAK_MASK_UNWIND,
                            AGX_APPLE9_BREAK_IMMEDIATE(2, 1))), "9e10100e");
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_BREAK_MASK_UNWIND,
                            AGX_APPLE9_BREAK_IMMEDIATE(5, 1))),
             "1e10110e01000000");
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_JMP_EXEC_ANY, 146160)),
             "5e4ebb0e040000000000");
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_JMP_EXEC_NONE, 24)),
             "3e60110e000000000000");
   EXPECT_EQ(pack_a10(mk_cf(AGX_APPLE9_VIR_JMP_EXEC_ANY, (uint32_t)-40)),
             "5e6ff91e1f00ffc7ff7f");

   uint8_t far[10];
   ASSERT_TRUE(agx_apple10_encode_branch(far, true, -100000));
   static const uint8_t disp_bits[19] = {7, 12, 13, 14, 17, 19, 21, 22, 23, 8,
                                         9, 10, 11, 28, 32, 33, 34, 35, 36};
   int64_t decoded = (int64_t)get_field(far, disp_bits, 19) << 1;
   decoded |= ~(int64_t)0 << 20;
   EXPECT_EQ(decoded, -100000);
   EXPECT_FALSE(agx_apple10_encode_branch(far, true, INT64_C(1) << 47));
   EXPECT_FALSE(agx_apple10_encode_branch(far, true, -(INT64_C(1) << 47) - 2));
   EXPECT_FALSE(agx_apple10_encode_branch(far, true, 3));
}

TEST(Apple10Packer, LogicIandnAndStandaloneWait)
{
   /* IAND, IOR, IXOR, and IANDN (a & ~b, truth table 0x4: bit16=0, bit33=1, bit43=0, bit32=0). */
   EXPECT_EQ(pack_a10(mk_a10(AGX_APPLE9_VIR_IAND, a9_dst_gpr(2, 1),
                             {gpr(1, false), gpr(3, false)})),
             "2b0207803030a00a8081");
   EXPECT_EQ(pack_a10(mk_a10(AGX_APPLE9_VIR_IOR, a9_dst_gpr(2, 1),
                             {gpr(1, true), gpr(3, true)})),
             "2b0207803238a40a8481");
   agx_apple9_vir_instr ixor_w =
      mk_a10(AGX_APPLE9_VIR_IXOR, a9_dst_gpr(2, 1), {gpr(1, false), a9_imm(200)});
   ixor_w.wait_mask = BITFIELD_BIT(0);
   EXPECT_EQ(pack_a10(ixor_w), "2b0606803238a30a00b2");

   agx_apple9_vir_instr iandn =
      mk_a10(AGX_APPLE9_VIR_IANDN, a9_dst_gpr(70, 1), {gpr(90, false), gpr(110, true)});
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&iandn, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   ASSERT_EQ(packed.length, 10u);
   EXPECT_EQ(get_bit(packed.bytes, 16), 0u);
   EXPECT_EQ(get_bit(packed.bytes, 33), 1u);
   EXPECT_EQ(get_bit(packed.bytes, 43), 0u);
   EXPECT_EQ(get_bit(packed.bytes, 32), 0u);

   /* Standalone wait: normal and register-only (bit 30 clear on M5 silicon). */
   agx_apple9_vir_instr w = mk_a10(AGX_APPLE9_VIR_WAIT, a9_dst_none(), {}, 0x21);
   EXPECT_EQ(pack_a10(w), "0f0000060084");
   w.wait_register_only = true;
   w.immediate = 0x20;
   EXPECT_EQ(pack_a10(w), "070000060080");
}

/* Metal 26 verified 16-bit and 8-bit native conversions (af 02 / ae 02). */
TEST(Apple10Packer, Native16And8BitConversions)
{
   /* Hardware-verified 32-bit baseline vectors. */
   EXPECT_EQ(pack_a10(mk_a10(AGX_APPLE9_VIR_U2F32, a9_dst_gpr(2, 1), {gpr(1, false)})),
             "2f0200022280af0a0800");
   agx_apple9_vir_instr i2f =
      mk_a10(AGX_APPLE9_VIR_I2F32, a9_dst_gpr(2, 1), {gpr(1, true)});
   i2f.wait_mask = BITFIELD_BIT(0);
   EXPECT_EQ(pack_a10(i2f), "2f0600022280af0a6800");
   EXPECT_EQ(pack_a10(mk_a10(AGX_APPLE9_VIR_F2I32, a9_dst_gpr(2, 1), {gpr(1, false)})),
             "2f02001a2200ae0a5001");
   agx_apple9_vir_instr f2u_neg =
      mk_a10(AGX_APPLE9_VIR_F2U32, a9_dst_gpr(2, 1), {gpr(1, true)});
   f2u_neg.srcs[0].neg = 1;
   EXPECT_EQ(pack_a10(f2u_neg), "2f02001a2208ae0ab003");

   /* New Metal 26 16-bit & 8-bit conversions with high registers (r70..r125). */
   const agx_apple9_vir_opcode int2flt[] = {
      AGX_APPLE9_VIR_U2F16, AGX_APPLE9_VIR_I2F16,
      AGX_APPLE9_VIR_U16_2F16, AGX_APPLE9_VIR_I16_2F16,
   };
   for (auto op : int2flt) {
      agx_apple9_vir_instr I = mk_a10(op, a9_dst_gpr(99, 1), {gpr(112, true)});
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&I, AGX_ARCH_APPLE10,
                                                       &packed, nullptr));
      ASSERT_EQ(packed.length, 10u);
      EXPECT_EQ(packed.bytes[6], 0xaf);
      /* 16-bit float dst clears bit 25 (dst_f32=0); bit 67 = src_32, bit 68 = 0. */
      EXPECT_EQ(get_bit(packed.bytes, 25), 0u);
      const bool src16 = op == AGX_APPLE9_VIR_U16_2F16 ||
                         op == AGX_APPLE9_VIR_I16_2F16;
      EXPECT_EQ(get_bit(packed.bytes, 67), src16 ? 0u : 1u);
      EXPECT_EQ(get_bit(packed.bytes, 68), 0u);
   }

   const agx_apple9_vir_opcode flt2int[] = {
      AGX_APPLE9_VIR_F2I16, AGX_APPLE9_VIR_F2U16,
      AGX_APPLE9_VIR_F2I8,  AGX_APPLE9_VIR_F2U8,
   };
   for (auto op : flt2int) {
      for (bool half_src : {false, true}) {
         agx_apple9_vir_instr I = mk_a10(op, a9_dst_gpr(88, 1), {gpr(105, false)});
         I.srcs[0].half = half_src;
         agx_apple9_packed_instruction packed = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&I, AGX_ARCH_APPLE10,
                                                          &packed, nullptr));
         ASSERT_EQ(packed.length, 10u);
         EXPECT_EQ(packed.bytes[6], 0xae);
         const bool dst8 = op == AGX_APPLE9_VIR_F2I8 || op == AGX_APPLE9_VIR_F2U8;
         EXPECT_EQ(get_bit(packed.bytes, 27), 1u);
         EXPECT_EQ(get_bit(packed.bytes, 25), 0u);
         EXPECT_EQ(get_bit(packed.bytes, 35), dst8 ? 1u : 0u);
         EXPECT_EQ(get_bit(packed.bytes, 67), half_src ? 1u : 0u);
         EXPECT_EQ(get_bit(packed.bytes, 68), half_src ? 0u : 1u);
      }
   }
}

/* Unified 14-byte Apple10 memory across device/shared/private, 8/16/32b x 1..4,
 * plus 1-word and 2-word G17G setup table loads and 8-byte spill forms. */
TEST(Apple10Packer, UnifiedMemorySetupTableAndSpill)
{
   scoped_env full_forms("AGX_APPLE10_COMPACT_MEM", "off");

   /* Hardware-verified device load: r5 = u2:u3[r3 * 4], index kept, slot 3. */
   agx_apple9_vir_instr dl =
      mk_a10(AGX_APPLE9_VIR_DEVICE_LOAD, a9_dst_gpr(5, 1), {gpr(3, false)}, 1);
   dl.u.mem.bits = 32;
   dl.u.mem.components = 1;
   dl.u.mem.index_shift = 2;
   dl.u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
   dl.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_3;
   EXPECT_EQ(pack_a10(dl), "5f040306100200c0410080000000");

   /* High register device load (r100). */
   dl.dst = a9_dst_gpr(100, 1);
   EXPECT_EQ(pack_a10(dl), "4f048306101200c0410080000000");

   /* Pointer load: r1..r2 = r20:r21[+20], slot 6. */
   agx_apple9_vir_instr ptr =
      mk_a10(AGX_APPLE9_VIR_DEVICE_LOAD, a9_dst_gpr(1, 2),
             {gpr(20, false), gpr(21, false)}, 0);
   ptr.u.mem.bits = 32;
   ptr.u.mem.components = 2;
   ptr.u.mem.index_shift = 0;
   ptr.u.mem.offset = 20;
   ptr.u.mem.global = true;
   ptr.u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_NONE;
   ptr.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
   EXPECT_EQ(pack_a10(ptr), "1f280300a80c90a2410080000000");

   /* G17G setup table loads (1-word and 2-word from [r2:r3 + 4*word]). */
   for (unsigned comps : {1u, 2u}) {
      agx_apple9_vir_instr tbl =
         mk_a10(AGX_APPLE9_VIR_DEVICE_LOAD, a9_dst_gpr(6, comps), {}, 0);
      tbl.u.mem.bits = 32;
      tbl.u.mem.components = comps;
      tbl.u.mem.index_shift = 2;
      tbl.u.mem.offset = 16;
      tbl.u.mem.global = true;
      tbl.u.mem.setup_table_load = true;
      tbl.u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_NONE;
      tbl.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&tbl, AGX_ARCH_APPLE10,
                                                       &packed, nullptr));
      ASSERT_EQ(packed.length, 14u);
      /* Base field (HEAD bits 9..15) must encode r2. */
      static const uint8_t head_base[7] = {9, 10, 11, 12, 13, 14, 15};
      EXPECT_EQ(get_field(packed.bytes, head_base, 7), 2u);
      EXPECT_EQ(get_bit(packed.bytes + 4, 7), 1u); /* gpr_base */
      EXPECT_EQ(get_bit(packed.bytes + 4, 9), 0u); /* no index */
   }

   /* Vector & narrow shared/private loads and stores (Metal 26 unified forms). */
   struct mem_case {
      agx_apple9_vir_opcode op;
      unsigned bits, comps;
   } cases[] = {
      {AGX_APPLE9_VIR_SHARED_LOAD,   8,  1},
      {AGX_APPLE9_VIR_SHARED_LOAD,   16, 1},
      {AGX_APPLE9_VIR_SHARED_LOAD,   16, 2},
      {AGX_APPLE9_VIR_SHARED_LOAD,   16, 4},
      {AGX_APPLE9_VIR_SHARED_LOAD,   32, 2},
      {AGX_APPLE9_VIR_SHARED_LOAD,   32, 3},
      {AGX_APPLE9_VIR_SHARED_LOAD,   32, 4},
      {AGX_APPLE9_VIR_SHARED_STORE,  8,  1},
      {AGX_APPLE9_VIR_SHARED_STORE,  16, 2},
      {AGX_APPLE9_VIR_SHARED_STORE,  16, 4},
      {AGX_APPLE9_VIR_SHARED_STORE,  32, 4},
      {AGX_APPLE9_VIR_PRIVATE_LOAD,  8,  1},
      {AGX_APPLE9_VIR_PRIVATE_LOAD,  16, 1},
      {AGX_APPLE9_VIR_PRIVATE_LOAD,  32, 2},
      {AGX_APPLE9_VIR_PRIVATE_LOAD,  32, 3},
      {AGX_APPLE9_VIR_PRIVATE_LOAD,  32, 4},
      {AGX_APPLE9_VIR_PRIVATE_STORE, 8,  1},
      {AGX_APPLE9_VIR_PRIVATE_STORE, 16, 1},
      {AGX_APPLE9_VIR_PRIVATE_STORE, 32, 4},
   };
   for (const auto &mc : cases) {
      const bool load = mc.op == AGX_APPLE9_VIR_SHARED_LOAD ||
                        mc.op == AGX_APPLE9_VIR_PRIVATE_LOAD;
      const bool shared = mc.op == AGX_APPLE9_VIR_SHARED_LOAD ||
                          mc.op == AGX_APPLE9_VIR_SHARED_STORE;
      const unsigned gprs = (mc.bits == 16 && mc.comps > 1) ? mc.comps / 2 : mc.comps;
      agx_apple9_vir_instr I = {};
      I.op = mc.op;
      I.u.mem.bits = mc.bits;
      I.u.mem.components = mc.comps;
      a9_src extra[8] = {};
      if (load) {
         I.dst = a9_dst_gpr(72, gprs);
         I.srcs[0] = gpr(80, false);
         I.nr_srcs = 1;
         I.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_2;
      } else {
         I.dst = a9_dst_none();
         const unsigned total = gprs + 1;
         I.nr_srcs = total;
         if (total > A9_INLINE_SRCS) {
            for (unsigned c = 0; c < gprs; ++c)
               extra[c] = gpr(72 + c, false);
            extra[gprs] = gpr(80, false);
            I.ext_srcs = extra;
         } else {
            for (unsigned c = 0; c < gprs; ++c)
               I.srcs[c] = gpr(72 + c, false);
            I.srcs[gprs] = gpr(80, false);
         }
      }
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&I, AGX_ARCH_APPLE10,
                                                       &packed, nullptr))
         << "op=" << mc.op << " bits=" << mc.bits << " comps=" << mc.comps;
      ASSERT_EQ(packed.length, 14u);
      EXPECT_EQ(get_bit(packed.bytes + 4, 1), shared ? 1u : 0u);
      EXPECT_EQ(get_bit(packed.bytes + 4, 17), shared ? 0u : 1u);
   }

   /* Hardware-verified spill store and fill (8 bytes, word slots 0..511). */
   agx_apple9_vir_instr ss =
      mk_a10(AGX_APPLE9_VIR_SPILL_STORE, a9_dst_none(), {gpr(5, true)}, 3);
   ss.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_6;
   EXPECT_EQ(pack_a10(ss), "3302071026d0a40a");

   agx_apple9_vir_instr sl =
      mk_a10(AGX_APPLE9_VIR_SPILL_LOAD, a9_dst_gpr(120, 1), {}, 511);
   sl.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_3;
   sl.wait_mask = BITFIELD_BIT(4);
   EXPECT_EQ(pack_a10(sl), "a4c2a9fa2202af62");
}

/* Metal 26 verified 12B pack_* (7-bit regs x[6]=65, y[6]=42), 10B unpack_*,
 * 14B a2 02 EXTR, 4B compact PUB_MOV, and Cube hardware vectors. */
TEST(Apple10Packer, PackUnpackExtrCubeAndPubMov)
{
   /* 12B a9 02 pack_* with high registers r70..r125 (x[6]=65, y[6]=42). */
   struct pack_case {
      agx_apple9_vir_opcode op;
      uint32_t imm;
   } pack_cases[] = {
      {AGX_APPLE9_VIR_PACK_UNORM_2X16, 0},
      {AGX_APPLE9_VIR_PACK_SNORM_2X16, 0},
      {AGX_APPLE9_VIR_PACK_NORM_PART, 0xc2u},          /* unorm4x8 lo */
      {AGX_APPLE9_VIR_PACK_NORM_PART, 0xc2u | 0x100u}, /* unorm4x8 hi */
      {AGX_APPLE9_VIR_PACK_NORM_PART, 0x62u},          /* snorm4x8 lo */
      {AGX_APPLE9_VIR_PACK_NORM_PART, 0x22u},          /* srgb4x8 lo */
      {AGX_APPLE9_VIR_PACK_NORM_PART, 0xa2u | 0x100u}, /* srgb4x8 hi */
   };
   for (const auto &pc : pack_cases) {
      for (bool half_src : {false, true}) {
         agx_apple9_vir_instr I =
            mk_a10(pc.op, a9_dst_gpr(101, 1), {gpr(70, false), gpr(95, true)},
                   pc.imm);
         I.srcs[0].half = half_src;
         I.srcs[1].half = half_src;
         agx_apple9_packed_instruction packed = {};
         ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&I, AGX_ARCH_APPLE10,
                                                          &packed, nullptr));
         ASSERT_EQ(packed.length, 12u);
         EXPECT_EQ(packed.bytes[6], 0xa9);
         EXPECT_EQ(get_bit(packed.bytes, 65), (70u >> 6) & 1u);
         EXPECT_EQ(get_bit(packed.bytes, 42), (95u >> 6) & 1u);
      }
   }

   /* 10B a8 02 unpack_* across all 6 modes + high half + f16 dst. */
   const unsigned unpack_modes[] = {
      AGX_APPLE9_UNPACK_SRGB8,
      AGX_APPLE9_UNPACK_SRGB8_LINEAR,
      AGX_APPLE9_UNPACK_UNORM8,
      AGX_APPLE9_UNPACK_SNORM8,
      AGX_APPLE9_UNPACK_UNORM16,
      AGX_APPLE9_UNPACK_SNORM16,
      AGX_APPLE9_UNPACK_UNORM8 | AGX_APPLE9_UNPACK_HIGH_HALF,
      AGX_APPLE9_UNPACK_UNORM8 | AGX_APPLE9_UNPACK_F16,
   };
   for (unsigned m : unpack_modes) {
      const unsigned comps = (m & AGX_APPLE9_UNPACK_F16) ? 1u : 2u;
      agx_apple9_vir_instr I =
         mk_a10(AGX_APPLE9_VIR_UNPACK_NORM, a9_dst_gpr(80, comps),
                {gpr(110, false)}, m);
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&I, AGX_ARCH_APPLE10,
                                                       &packed, nullptr));
      ASSERT_EQ(packed.length, 10u);
      EXPECT_EQ(packed.bytes[6], 0xa8);
   }

   /* 14B a2 02 EXTR: immediate shift and register shift with high regs. */
   agx_apple9_vir_instr extr_imm =
      mk_a10(AGX_APPLE9_VIR_EXTR, a9_dst_gpr(90, 1),
             {gpr(70, false), gpr(80, true), a9_imm(13)});
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&extr_imm, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   ASSERT_EQ(packed.length, 14u);
   EXPECT_EQ(packed.bytes[6], 0xa2);
   EXPECT_EQ(get_bit(packed.bytes, 83), 1u);
   EXPECT_EQ(get_bit(packed.bytes, 84), 1u);

   agx_apple9_vir_instr extr_reg =
      mk_a10(AGX_APPLE9_VIR_EXTR, a9_dst_gpr(90, 1),
             {gpr(70, false), gpr(80, false), gpr(100, true)});
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&extr_reg, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   ASSERT_EQ(packed.length, 14u);
   EXPECT_EQ(packed.bytes[6], 0xa2);
   EXPECT_EQ(get_bit(packed.bytes, 83), 0u);
   EXPECT_EQ(get_bit(packed.bytes, 84), 0u);
   EXPECT_EQ(get_bit(packed.bytes, 85), 1u); /* shift reg released */

   /* 10B logic-export PUB_MOV for both low and high GPRs on M5 silicon. */
   agx_apple9_vir_instr pm4 =
      mk_a10(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(4, 1), {gpr(12, true)});
   pm4.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&pm4, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   EXPECT_EQ(packed.length, 10u);

   agx_apple9_vir_instr pm10 =
      mk_a10(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(4, 1), {gpr(100, true)});
   pm10.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_2;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&pm10, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   EXPECT_EQ(packed.length, 10u);

   /* Cube hardware vectors (low + high registers). */
   agx_apple9_vir_instr cube =
      mk_a10(AGX_APPLE9_VIR_CUBE, a9_dst_gpr(5, 2),
             {gpr(1, false), gpr(2, false), gpr(3, false)}, 0);
   EXPECT_EQ(pack_a10(cube), "3f0200002990a21206801f0000c0");
   agx_apple9_vir_instr cube_hi =
      mk_a10(AGX_APPLE9_VIR_CUBE, a9_dst_gpr(124, 2),
             {gpr(70, false), gpr(101, false), gpr(125, false)}, 0);
   EXPECT_EQ(pack_a10(cube_hi), "af0288ba2910a232c0cc1f000cc0");
}

/* Generalized Apple10 subgroup ops: 10B shuffles (16b/32b, SIMD/Quad, imm/reg),
 * 12B ad 02 shuffle_and_fill (7-bit), 10B reductions & exclusive prefix scans. */
TEST(Apple10Packer, GeneralizedSubgroupOps)
{
   /* 10B SUBGROUP_SHUFFLE across SIMD/Quad, imm/reg, 16b/32b. */
   const unsigned shuf_modes[] = {
      AGX_APPLE9_SUBGROUP_SHUFFLE_IDX,
      AGX_APPLE9_SUBGROUP_SHUFFLE_XOR,
      AGX_APPLE9_SUBGROUP_SHUFFLE_UP,
      AGX_APPLE9_SUBGROUP_SHUFFLE_DOWN,
      AGX_APPLE9_QUAD_SHUFFLE_IDX,
      AGX_APPLE9_QUAD_SHUFFLE_XOR,
   };
   for (unsigned mode : shuf_modes) {
      for (bool half : {false, true}) {
         for (bool imm : {false, true}) {
            agx_apple9_vir_instr I =
               mk_a10(AGX_APPLE9_VIR_SUBGROUP_SHUFFLE, a9_dst_gpr(77, 1),
                      {gpr(88, false), imm ? a9_imm(3) : gpr(99, true)}, mode);
            I.half_op = half;
            agx_apple9_packed_instruction packed = {};
            ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&I, AGX_ARCH_APPLE10,
                                                             &packed, nullptr))
               << "mode=" << mode << " half=" << half << " imm=" << imm;
            ASSERT_EQ(packed.length, 10u);
         }
      }
   }

   /* 12B ad 02 SUBGROUP_ROTATE (shuffle_and_fill) with 7-bit fill register. */
   agx_apple9_vir_instr rot =
      mk_a10(AGX_APPLE9_VIR_SUBGROUP_ROTATE, a9_dst_gpr(68, 1),
             {gpr(72, false), gpr(84, false), gpr(115, true)}, 0);
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&rot, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   ASSERT_EQ(packed.length, 12u);
   EXPECT_EQ(packed.bytes[6], 0xad);

   /* 10B SUBGROUP_REDUCE across all 15 ops, SIMD/Quad, Reduce/Prefix, 16b/32b. */
   const enum agx_apple9_subgroup_reduce_op red_ops[] = {
      AGX_APPLE9_SUBGROUP_REDUCE_AND,  AGX_APPLE9_SUBGROUP_REDUCE_OR,
      AGX_APPLE9_SUBGROUP_REDUCE_XOR,  AGX_APPLE9_SUBGROUP_REDUCE_IADD,
      AGX_APPLE9_SUBGROUP_REDUCE_IMIN, AGX_APPLE9_SUBGROUP_REDUCE_IMAX,
      AGX_APPLE9_SUBGROUP_REDUCE_UMIN, AGX_APPLE9_SUBGROUP_REDUCE_UMAX,
      AGX_APPLE9_SUBGROUP_REDUCE_FADD, AGX_APPLE9_SUBGROUP_REDUCE_FMUL,
      AGX_APPLE9_SUBGROUP_REDUCE_FMIN, AGX_APPLE9_SUBGROUP_REDUCE_FMAX,
      AGX_APPLE9_SUBGROUP_REDUCE_HADD, AGX_APPLE9_SUBGROUP_REDUCE_HMIN,
      AGX_APPLE9_SUBGROUP_REDUCE_HMAX,
   };
   for (auto op : red_ops) {
      for (unsigned flags : {0u, (unsigned)AGX_APPLE9_SUBGROUP_REDUCE_QUAD,
                             (unsigned)AGX_APPLE9_SUBGROUP_REDUCE_PREFIX,
                             (unsigned)AGX_APPLE9_SUBGROUP_REDUCE_16BIT}) {
         const bool prefix = !!(flags & AGX_APPLE9_SUBGROUP_REDUCE_PREFIX);
         const unsigned bits =
            (flags & AGX_APPLE9_SUBGROUP_REDUCE_16BIT) ? 16u : 32u;
         if (!agx_apple9_subgroup_reduce_valid(op, bits, prefix))
            continue;
         agx_apple9_vir_instr I =
            mk_a10(AGX_APPLE9_VIR_SUBGROUP_REDUCE, a9_dst_gpr(91, 1),
                   {gpr(103, true)}, (unsigned)op | flags);
         ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&I, AGX_ARCH_APPLE10,
                                                          &packed, nullptr))
            << "op=" << op << " flags=" << flags;
         ASSERT_EQ(packed.length, 10u);
      }
   }
}

/* Fixed 18-byte Apple10 IMAGE_STORE: verify 2D vs 2DA bit 27 / bit 91 fix,
 * 3D, Cube, CubeArray, 16-bit & 32-bit, float & integer! */
TEST(Apple10Packer, ImageStoreDimensionsAndBits)
{
   struct img_case {
      unsigned dim, bits, pub_count;
      bool integer;
      unsigned expect_b27, expect_b44, expect_b70, expect_b71, expect_b91,
         expect_b128;
   } cases[] = {
      /* M5 silicon-verified unified IMAGE_STORE encoding:
       * bit27=1, bit44=0, bit70=0, bit71=0, bit91=1, bit128=1 across all dims. */
      {0, 32, 8, false, 1, 0, 0, 0, 1, 1},
      {0, 16, 4, true,  1, 0, 0, 0, 1, 1},
      {2, 32, 8, false, 1, 0, 0, 0, 1, 1},
      {2, 16, 8, false, 1, 0, 0, 0, 1, 1},
      {3, 32, 8, true,  1, 0, 0, 0, 1, 1},
      {1, 32, 8, false, 1, 0, 0, 0, 1, 1},
      {4, 32, 8, false, 1, 0, 0, 0, 1, 1},
   };
   for (const auto &c : cases) {
      agx_apple9_vir_instr I = {};
      I.op = AGX_APPLE9_VIR_IMAGE_STORE;
      I.dst = a9_dst_none();
      I.immediate = c.integer ? 1u : 0u;
      I.u.tex.dimension = c.dim;
      I.u.tex.image_bits = c.bits;
      a9_src ext[10];
      for (unsigned p = 0; p < c.pub_count; ++p)
         ext[p] = a9_pub(2 + p);
      ext[c.pub_count] = gpr(75, false);
      ext[c.pub_count + 1] = gpr(76, false);
      I.nr_srcs = c.pub_count + 2;
      I.ext_srcs = ext;
      agx_apple9_packed_instruction packed = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&I, AGX_ARCH_APPLE10,
                                                       &packed, nullptr))
         << "dim=" << c.dim << " bits=" << c.bits;
      ASSERT_EQ(packed.length, 18u);
      EXPECT_EQ(get_bit(packed.bytes, 27), c.expect_b27);
      EXPECT_EQ(get_bit(packed.bytes, 44), c.expect_b44);
      EXPECT_EQ(get_bit(packed.bytes, 70), c.expect_b70);
      EXPECT_EQ(get_bit(packed.bytes, 71), c.expect_b71);
      EXPECT_EQ(get_bit(packed.bytes, 91), c.expect_b91);
      EXPECT_EQ(get_bit(packed.bytes, 128), c.expect_b128);
      EXPECT_EQ(get_bit(packed.bytes, 26), c.bits == 32 ? 1u : 0u);
      EXPECT_EQ(get_bit(packed.bytes, 4), c.integer ? 0u : 1u);
      I.ext_srcs = nullptr;
   }
}

/* Native BF16 (HALF_CONV, BF2_PART, BFFMA_PART, ZERO_LO16) + r96..r125 Apple9
 * passthrough verification on Apple10. */
TEST(Apple10Packer, NativeBfloat16AndHighRegPassthrough)
{
   /* ZERO_LO16 (bf16 -> f32) on register r42 (4-byte Apple9 compact form). */
   agx_apple9_vir_instr zlo =
      mk_a10(AGX_APPLE9_VIR_ZERO_HI16, a9_dst_gpr(42, 1), {gpr(42, false)}, 1);
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&zlo, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   ASSERT_EQ(packed.length, 4u);
   EXPECT_EQ(packed.bytes[0] & 0x0fu, 0x03u);

   /* HALF_CONV (bfloat), BF2_PART, BFFMA_PART, FMA, FMIN on r96..r125. */
   agx_apple9_vir_instr hconv =
      mk_a10(AGX_APPLE9_VIR_HALF_CONV, a9_dst_gpr(110, 1), {gpr(120, true)},
             AGX_APPLE9_HALF_CONV_BFLOAT);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&hconv, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   EXPECT_GT(packed.length, 0u);

   agx_apple9_vir_instr bf2 =
      mk_a10(AGX_APPLE9_VIR_BF2_PART, a9_dst_gpr(112, 1),
             {gpr(100, false), gpr(118, true)}, AGX_APPLE9_BF2_MUL);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&bf2, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   EXPECT_GT(packed.length, 0u);

   agx_apple9_vir_instr bffma =
      mk_a10(AGX_APPLE9_VIR_BFFMA_PART, a9_dst_gpr(114, 1),
             {gpr(96, false), gpr(104, false), gpr(125, true)});
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&bffma, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   EXPECT_GT(packed.length, 0u);

   agx_apple9_vir_instr fma_hi =
      mk_a10(AGX_APPLE9_VIR_FMA, a9_dst_gpr(125, 1),
             {gpr(98, false), gpr(105, false), gpr(120, true)});
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&fma_hi, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   EXPECT_GT(packed.length, 0u);

   /* Same r125 FMA must still be rejected on Apple9 (96-GPR limit). */
   EXPECT_FALSE(agx_apple9_pack_vir_instruction_arch(&fma_hi, AGX_ARCH_APPLE9,
                                                     &packed, nullptr));
}

/* --- MMA16 Packer & End-to-End Compiler Tests --- */

static agx_apple10_mma16
make_mma16(unsigned d, unsigned a, unsigned b, agx_apple10_mma16_type ta,
           agx_apple10_mma16_type tb, bool accumulate)
{
   agx_apple10_mma16 m = {};
   m.dst = d;
   m.a = a;
   m.b = b;
   m.a_type = ta;
   m.b_type = tb;
   m.accumulate = accumulate;
   return m;
}

static std::string
mma16_hex(const agx_apple10_mma16 &m)
{
   uint8_t x[AGX_APPLE10_MMA16_BYTES];
   if (!agx_apple10_encode_mma16(x, &m))
      return "rejected";
   return hex_of(x, sizeof(x));
}

TEST(Apple10Pack, Mma16GoldenEncodings)
{
   const auto F16 = AGX_APPLE10_MMA16_F16, BF16 = AGX_APPLE10_MMA16_BF16;
   const auto U8 = AGX_APPLE10_MMA16_U8, S8 = AGX_APPLE10_MMA16_S8;
   EXPECT_EQ(mma16_hex(make_mma16(0, 8, 12, F16, F16, true)), "270005022200a4420006");
   EXPECT_EQ(mma16_hex(make_mma16(16, 0, 4, F16, F16, false)), "270005002200a4620202");
   agx_apple10_mma16 m = make_mma16(8, 0, 4, BF16, BF16, true);
   m.chain = true;
   EXPECT_EQ(mma16_hex(m), "a70005002a00a0020002");
   EXPECT_EQ(mma16_hex(make_mma16(0, 8, 12, F16, BF16, true)), "270005022200a4020006");
   m = make_mma16(0, 8, 12, S8, S8, true);
   m.release_a = m.release_b = true;
   EXPECT_EQ(mma16_hex(m), "27002502220aa1024006");
   EXPECT_EQ(mma16_hex(make_mma16(0, 10, 12, U8, S8, false)), "2700050a2208a1020206");
   m = make_mma16(112, 120, 116, F16, F16, true);
   m.wait_mask = 0x81;
   EXPECT_EQ(mma16_hex(m), "2f048da32204a462001a");
}

TEST(Apple10Pack, Mma16RegisterFieldsAndValidation)
{
   static const uint8_t d_bits[7] = {4, 59, 60, 7, 61, 23, 19};
   static const uint8_t a_bits[7] = {26, 27, 28, 25, 24, 31, 29};
   static const uint8_t b_bits[7] = {71, 72, 73, 74, 75, 76, 42};
   uint8_t base[AGX_APPLE10_MMA16_BYTES];
   agx_apple10_mma16 zero = make_mma16(0, 0, 0, AGX_APPLE10_MMA16_S8,
                                       AGX_APPLE10_MMA16_S8, true);
   ASSERT_TRUE(agx_apple10_encode_mma16(base, &zero));
   for (unsigned field = 0; field < 3; ++field) {
      const unsigned step = field == 0 ? 8 : field == 1 ? 2 : 4;
      for (unsigned r = 0; r <= 118; r += step) {
         agx_apple10_mma16 m = zero;
         (field == 0 ? m.dst : field == 1 ? m.a : m.b) = r;
         uint8_t x[AGX_APPLE10_MMA16_BYTES];
         ASSERT_TRUE(agx_apple10_encode_mma16(x, &m));
         const uint8_t *bits = field == 0 ? d_bits : field == 1 ? a_bits : b_bits;
         EXPECT_EQ(get_field(x, bits, 7), r);
      }
   }

   const auto F16 = AGX_APPLE10_MMA16_F16, S8 = AGX_APPLE10_MMA16_S8;
   EXPECT_EQ(mma16_hex(make_mma16(0, 8, 12, F16, S8, true)), "rejected");
   EXPECT_EQ(mma16_hex(make_mma16(4, 8, 12, F16, F16, true)), "rejected");
   EXPECT_EQ(mma16_hex(make_mma16(0, 10, 12, F16, F16, true)), "rejected");
   EXPECT_EQ(mma16_hex(make_mma16(0, 9, 12, S8, S8, true)), "rejected");
   EXPECT_EQ(mma16_hex(make_mma16(0, 8, 14, S8, S8, true)), "rejected");
   EXPECT_EQ(mma16_hex(make_mma16(120, 0, 4, F16, F16, true)), "rejected");
   agx_apple10_mma16 overlap = make_mma16(0, 4, 8, F16, F16, true);
   overlap.release_a = true;
   EXPECT_EQ(mma16_hex(overlap), "rejected");
}

struct mma16_found {
   unsigned offset, d, a, b, wait;
   bool release_a, release_b, chain, accumulate, integer, a_flag, b_flag;
};

static std::vector<mma16_found>
find_mma16(const agx_shader_part &compiled)
{
   static const uint8_t d_bits[7] = {4, 59, 60, 7, 61, 23, 19};
   static const uint8_t a_bits[7] = {26, 27, 28, 25, 24, 31, 29};
   static const uint8_t b_bits[7] = {71, 72, 73, 74, 75, 76, 42};
   static const uint8_t w_bits[8] = {10, 11, 12, 13, 14, 63, 22, 3};
   static const uint8_t ones[] = {0, 1, 2, 5, 16, 18, 33, 37, 53, 55, 57};
   static const uint8_t flags[] = {21, 41, 35, 65, 48, 50, 62, 70, 43};
   bool variable[80] = {};
   for (const uint8_t *list : {d_bits, a_bits, b_bits})
      for (unsigned k = 0; k < 7; ++k)
         variable[list[k]] = true;
   for (unsigned k = 0; k < 8; ++k)
      variable[w_bits[k]] = true;
   for (uint8_t n : flags)
      variable[n] = true;
   for (uint8_t n : ones)
      variable[n] = true;

   const auto *code = static_cast<const uint8_t *>(compiled.binary);
   std::vector<mma16_found> out;
   for (unsigned i = 0; i + 10 <= compiled.info.main_size; i += 2) {
      const uint8_t *x = code + i;
      bool match = true;
      for (uint8_t n : ones)
         match &= get_bit(x, n) == 1;
      for (unsigned n = 0; n < 80 && match; ++n)
         match &= variable[n] || !get_bit(x, n);
      if (!match)
         continue;
      out.push_back({i, get_field(x, d_bits, 7), get_field(x, a_bits, 7),
                     get_field(x, b_bits, 7), get_field(x, w_bits, 8),
                     !!get_bit(x, 21), !!get_bit(x, 41), !!get_bit(x, 35),
                     !get_bit(x, 65), !!get_bit(x, 48),
                     get_bit(x, 48) ? !!get_bit(x, 70) : !!get_bit(x, 50),
                     get_bit(x, 48) ? !!get_bit(x, 43) : !!get_bit(x, 62)});
   }
   return out;
}

static nir_shader *
mma16_test_shader(unsigned count, bool accumulate, unsigned flags,
                  unsigned accumulators = 1)
{
   nir_builder b = apple10_compute_builder("mma16");
   b.shader->info.num_ssbos = 2;
   const unsigned words = (flags & 3) >= 2 ? 2 : 4;
   nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *off_ab = nir_imul_imm(&b, lane, 4 * words);
   nir_def *off32 = nir_imul_imm(&b, lane, 32);
   nir_def *a = nir_load_ssbo(&b, words, 32, nir_imm_int(&b, 0), off_ab,
                              .align_mul = 4 * words);
   nir_def *bm = nir_load_ssbo(&b, words, 32, nir_imm_int(&b, 0),
                               nir_iadd_imm(&b, off_ab, 1024),
                               .align_mul = 4 * words);
   nir_def *acc[4];
   for (unsigned k = 0; k < accumulators; ++k) {
      if (accumulate) {
         nir_def *base = nir_iadd_imm(&b, off32, 2048 + 1024 * k);
         nir_def *c0 = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0), base,
                                     .align_mul = 16);
         nir_def *c1 = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                     nir_iadd_imm(&b, base, 16), .align_mul = 16);
         nir_def *c[8];
         for (unsigned i = 0; i < 4; ++i) {
            c[i] = nir_channel(&b, c0, i);
            c[4 + i] = nir_channel(&b, c1, i);
         }
         acc[k] = nir_vec(&b, c, 8);
      } else {
         nir_def *zero[8];
         for (unsigned i = 0; i < 8; ++i)
            zero[i] = nir_imm_int(&b, 0);
         acc[k] = nir_vec(&b, zero, 8);
      }
   }
   for (unsigned i = 0; i < count; ++i) {
      for (unsigned k = 0; k < accumulators; ++k)
         acc[k] = nir_mma16_agx(&b, a, bm, acc[k], .flags = flags);
   }
   for (unsigned k = 0; k < accumulators; ++k) {
      nir_def *base = nir_iadd_imm(&b, off32, 1024 * k);
      nir_store_ssbo(&b, nir_channels(&b, acc[k], 0x0f), nir_imm_int(&b, 1),
                     base, .align_mul = 16);
      nir_store_ssbo(&b, nir_channels(&b, acc[k], 0xf0), nir_imm_int(&b, 1),
                     nir_iadd_imm(&b, base, 16), .align_mul = 16);
   }
   nir_validate_shader(b.shader, "MMA16 test");
   return b.shader;
}

TEST(Apple10Compiler, Mma16SingleChainedAndInt8)
{
   /* Single F16xF16 accumulate & non-accumulate. */
   for (bool accumulate : {false, true}) {
      nir_shader *shader = mma16_test_shader(1, accumulate, 1 | (1 << 2));
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny_arch(shader, AGX_ARCH_APPLE10,
                                               &compiled, &profile, &reason))
         << (reason ?: "");
      EXPECT_TRUE(profile.uses_neural);
      EXPECT_TRUE(compiled.info.uses_neural);
      auto found = find_mma16(compiled);
      ASSERT_EQ(found.size(), 1u);
      EXPECT_EQ(found[0].d % 8u, 0u);
      EXPECT_EQ(found[0].a % 4u, 0u);
      EXPECT_EQ(found[0].b % 4u, 0u);
      EXPECT_EQ(found[0].accumulate, accumulate);
      EXPECT_FALSE(found[0].chain);
      free(compiled.binary);
      ralloc_free(shader);
   }

   /* Chained 3x BF16 MMA16 sets chain bit on first two and reuses same D. */
   {
      nir_shader *shader = mma16_test_shader(3, true, 0);
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny_arch(shader, AGX_ARCH_APPLE10,
                                               &compiled, &profile, &reason))
         << (reason ?: "");
      auto found = find_mma16(compiled);
      ASSERT_EQ(found.size(), 3u);
      EXPECT_EQ(found[0].d, found[1].d);
      EXPECT_EQ(found[1].d, found[2].d);
      EXPECT_TRUE(found[0].chain);
      EXPECT_TRUE(found[1].chain);
      EXPECT_FALSE(found[2].chain);
      free(compiled.binary);
      ralloc_free(shader);
   }

   /* Mixed U8 x S8 integer MMA16. */
   {
      nir_shader *shader = mma16_test_shader(1, true, 2 | (3 << 2));
      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny_arch(shader, AGX_ARCH_APPLE10,
                                               &compiled, &profile, &reason))
         << (reason ?: "");
      auto found = find_mma16(compiled);
      ASSERT_EQ(found.size(), 1u);
      EXPECT_TRUE(found[0].integer);
      EXPECT_FALSE(found[0].a_flag);
      EXPECT_TRUE(found[0].b_flag);
      EXPECT_EQ(found[0].d % 8u, 0u);
      EXPECT_EQ(found[0].a % 2u, 0u);
      EXPECT_EQ(found[0].b % 4u, 0u);
      free(compiled.binary);
      ralloc_free(shader);
   }
}

TEST(Apple10Compiler, CooperativeMatrixLowersToMma16)
{
   glsl_type_singleton_init_or_ref();
   struct {
      glsl_base_type ab, c;
      unsigned sign;
      bool integer, a_flag, b_flag;
   } cases[] = {
      {GLSL_TYPE_FLOAT16,  GLSL_TYPE_FLOAT,    0, false, true,  true},
      {GLSL_TYPE_FLOAT16,  GLSL_TYPE_FLOAT16,  0, false, true,  true},
      {GLSL_TYPE_BFLOAT16, GLSL_TYPE_FLOAT,    0, false, false, false},
      {GLSL_TYPE_BFLOAT16, GLSL_TYPE_BFLOAT16, 0, false, false, false},
      {GLSL_TYPE_INT8,     GLSL_TYPE_INT,
       NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED | NIR_CMAT_C_SIGNED |
          NIR_CMAT_RESULT_SIGNED, true, true, true},
      {GLSL_TYPE_UINT8,    GLSL_TYPE_UINT,     0, true,  false, false},
      {GLSL_TYPE_UINT8,    GLSL_TYPE_INT,
       NIR_CMAT_B_SIGNED | NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED,
       true, false, true},
   };
   for (auto layout : {GLSL_MATRIX_LAYOUT_ROW_MAJOR, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR}) {
      for (const auto &c : cases) {
         SCOPED_TRACE(::testing::Message() << c.ab << " " << c.c << " " << layout);
         nir_builder b = apple10_compute_builder("cmat");
         b.shader->info.cs.has_cooperative_matrix = true;
         b.shader->info.shared_size = 8192;
         b.shader->info.num_ssbos = 1;
         struct glsl_cmat_description da = {}, db = {}, dc = {};
         da.rows = db.rows = dc.rows = 16;
         da.cols = db.cols = dc.cols = 16;
         da.scope = db.scope = dc.scope = SCOPE_SUBGROUP;
         da.element_type = db.element_type = c.ab;
         dc.element_type = c.c;
         da.use = GLSL_CMAT_USE_A;
         db.use = GLSL_CMAT_USE_B;
         dc.use = GLSL_CMAT_USE_ACCUMULATOR;
         nir_variable *va = nir_local_variable_create(b.impl, glsl_cmat_type(&da), "a");
         nir_variable *vb = nir_local_variable_create(b.impl, glsl_cmat_type(&db), "b");
         nir_variable *vc = nir_local_variable_create(b.impl, glsl_cmat_type(&dc), "c");
         nir_variable *vr = nir_local_variable_create(b.impl, glsl_cmat_type(&dc), "r");
         auto ptr = [&](unsigned off) {
            return &nir_build_deref_cast(&b, nir_imm_int(&b, off), nir_var_mem_shared,
                                         glsl_uint_type(), 4)->def;
         };
         const unsigned ab_bits = glsl_base_type_bit_size(c.ab);
         const unsigned c_bits = glsl_base_type_bit_size(c.c);
         nir_cmat_load(&b, &nir_build_deref_var(&b, va)->def, ptr(0),
                       nir_imm_int(&b, 16 * ab_bits / 32), .matrix_layout = layout);
         nir_cmat_load(&b, &nir_build_deref_var(&b, vb)->def, ptr(1024),
                       nir_imm_int(&b, 16 * ab_bits / 32), .matrix_layout = layout);
         nir_cmat_load(&b, &nir_build_deref_var(&b, vc)->def, ptr(2048),
                       nir_imm_int(&b, 16 * c_bits / 32), .matrix_layout = layout);
         nir_cmat_muladd(&b, &nir_build_deref_var(&b, vr)->def,
                         &nir_build_deref_var(&b, va)->def,
                         &nir_build_deref_var(&b, vb)->def,
                         &nir_build_deref_var(&b, vc)->def,
                         .saturate = false,
                         .cmat_signed_mask = (nir_cmat_signed)c.sign);
         nir_def *ssbo = &nir_build_deref_cast(&b, nir_imm_ivec2(&b, 0, 0),
                                               nir_var_mem_ssbo, glsl_uint_type(),
                                               4)->def;
         nir_cmat_store(&b, ssbo, &nir_build_deref_var(&b, vr)->def,
                        nir_imm_int(&b, 16 * c_bits / 32), .matrix_layout = layout);

         /* Use native Apple10 BF16 path. */
         NIR_PASS(_, b.shader, agx_nir_lower_cooperative_matrix);
         NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
         NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_shared,
                  nir_address_format_32bit_offset);
         NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_ssbo,
                  nir_address_format_32bit_index_offset);
         NIR_PASS(_, b.shader, nir_opt_constant_folding);
         NIR_PASS(_, b.shader, nir_opt_copy_prop);
         NIR_PASS(_, b.shader, nir_opt_dce);
         nir_validate_shader(b.shader, "cmat lowered");

         agx_shader_part compiled = {};
         agx_apple9_compute_profile profile = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_compile_apple9_tiny_arch(b.shader, AGX_ARCH_APPLE10,
                                                  &compiled, &profile, &reason))
            << (reason ?: "");
         auto found = find_mma16(compiled);
         ASSERT_EQ(found.size(), 1u);
         EXPECT_TRUE(found[0].accumulate);
         EXPECT_EQ(found[0].integer, c.integer);
         EXPECT_EQ(found[0].a_flag, c.a_flag);
         EXPECT_EQ(found[0].b_flag, c.b_flag);
         EXPECT_TRUE(profile.uses_neural);
         free(compiled.binary);
         ralloc_free(b.shader);
      }
   }
   glsl_type_singleton_decref();
}

/* End-to-end Apple10 compute features: linear compute derivatives stay native,
 * 32-bit saturating add/sub stay native, barriers emit G17G fences, and
 * preamble setup rewrites root reads to [r2:r3]. */
TEST(Apple10Compiler, ComputeDerivativesSatAddFencesAndPreamble)
{
   /* 1. Linear compute derivatives keep 32-bit ddx/ddy native on Apple10. */
   {
      nir_builder b = apple10_compute_builder("deriv_linear");
      b.shader->info.derivative_group = DERIVATIVE_GROUP_LINEAR;
      b.shader->info.num_ssbos = 2;
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_imul_imm(&b, gid, 4);
      nir_def *v = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), off, .align_mul = 4);
      nir_def *dx = nir_ddx(&b, v);
      nir_def *dy = nir_ddy(&b, v);
      nir_store_ssbo(&b, nir_fadd(&b, dx, dy), nir_imm_int(&b, 1), off, .align_mul = 4);

      /* Verify agx_nir_lower_apple9_compute_derivatives_arch preserves 32-bit ddx/ddy. */
      EXPECT_FALSE(agx_nir_lower_apple9_compute_derivatives_arch(b.shader, AGX_ARCH_APPLE10));

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny_arch(b.shader, AGX_ARCH_APPLE10,
                                               &compiled, &profile, &reason))
         << (reason ?: "");
      EXPECT_GT(compiled.info.main_size, 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* 2. Saturating 32-bit add/sub + device/image barrier + preamble setup. */
   {
      nir_builder b = apple10_compute_builder("sat_fence_preamble");
      b.shader->info.num_ssbos = 2;
      b.shader->info.num_ubos = 1;
      nir_def *k0 = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                 .align_mul = 4, .range = 4);
      nir_def *k1 = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 4),
                                 .align_mul = 4, .range = 4);
      nir_def *bias = nir_iadd(&b, nir_imul(&b, k0, k1), nir_imm_int(&b, 12345));
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_imul_imm(&b, gid, 4);
      nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), off, .align_mul = 4);
      nir_def *y = nir_iadd_sat(&b, x, bias);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_DEVICE,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_ssbo | nir_var_image);
      nir_store_ssbo(&b, nir_usub_sat(&b, y, k0), nir_imm_int(&b, 1), off, .align_mul = 4);

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny_arch(b.shader, AGX_ARCH_APPLE10,
                                               &compiled, &profile, &reason))
         << (reason ?: "");
      EXPECT_GT(compiled.info.main_size, 0u);
      EXPECT_GT(compiled.info.apple9_preamble_size, 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

/* End-to-end Apple10 vertex shader + VARY_STORE relocation patching +
 * fragment shader with discard (releases_zs + G17G coverage control word). */
TEST(Apple10Compiler, GraphicsVertexPatchAndFragmentDiscard)
{
   /* 1. Vertex shader outputs Apple10 VARY_STORE (0x35 .. 0x33 .. 0xa0) and
    *    agx_apple9_patch_vs_varyings remaps slots cleanly in place. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                     &apple9_nir_options, "a10_vs");
      nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
      nir_def *pos = nir_vec4(&b, vid, nir_imm_float(&b, 0.0f),
                              nir_imm_float(&b, 0.5f), nir_imm_float(&b, 1.0f));
      nir_variable *vpos = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "pos");
      vpos->data.location = VARYING_SLOT_POS;
      nir_store_var(&b, vpos, pos, 0xf);

      nir_variable *v0 = nir_variable_create(b.shader, nir_var_shader_out,
                                             glsl_vec4_type(), "v0");
      v0->data.location = VARYING_SLOT_VAR0;
      nir_store_var(&b, v0, nir_vec4(&b, vid, vid, vid, vid), 0xf);

      nir_variable *v1 = nir_variable_create(b.shader, nir_var_shader_out,
                                             glsl_vec4_type(), "v1");
      v1->data.location = VARYING_SLOT_VAR1;
      nir_store_var(&b, v1, pos, 0xf);

      struct agx_apple9_vertex_layout layout = {};
      layout.arch = AGX_ARCH_APPLE10;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_vertex_inputs(b.shader, &layout,
                                                   &compiled, &reason))
         << (reason ?: "");
      ASSERT_TRUE(compiled.info.apple9_vary_relocs_valid);
      ASSERT_GT(compiled.info.apple9_vary_reloc_count, 0u);

      /* Verify the emitted instructions at reloc offsets are Apple10 VARY_STORE. */
      const auto *bin = static_cast<const uint8_t *>(compiled.binary);
      for (unsigned r = 0; r < compiled.info.apple9_vary_reloc_count; ++r) {
         size_t off = (size_t)compiled.info.apple9_vary_relocs[r] * 2;
         ASSERT_LE(off + 8, compiled.info.main_size);
         EXPECT_EQ(bin[off], 0x35u);
         EXPECT_EQ(bin[off + 2], 0x33u);
         EXPECT_EQ(bin[off + 6], 0xa0u);
      }

      /* Patch VAR1 to flat and VAR0 to linear (reordering the slots!). */
      std::vector<uint8_t> patched(bin, bin + compiled.info.binary_size);
      struct agx_apple9_varying_layout new_layout = {};
      ASSERT_TRUE(agx_apple9_patch_vs_varyings(
         bin, compiled.info.binary_size, &compiled.info,
         BITFIELD64_BIT(VARYING_SLOT_VAR1), BITFIELD64_BIT(VARYING_SLOT_VAR0),
         patched.data(), &new_layout));
      EXPECT_EQ(new_layout.group[VARYING_SLOT_VAR1], 1u);
      EXPECT_EQ(new_layout.group[VARYING_SLOT_VAR0], 2u);
      EXPECT_NE(memcmp(bin, patched.data(), compiled.info.main_size), 0);

      free(compiled.binary);
      ralloc_free(b.shader);
   }

   /* 2. Fragment shader with discard sets apple9_releases_zs = true on Apple10. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &apple9_nir_options, "a10_fs");
      nir_def *xy = nir_load_frag_coord(&b);
      nir_demote_if(&b, nir_flt_imm(&b, nir_channel(&b, xy, 0), 1.0f));
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out, nir_imm_vec4(&b, 1.0f, 0.5f, 0.25f, 1.0f), 0xf);

      struct agx_apple9_blend blend = {};
      blend.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      blend.colormask = 0xf;
      blend.samples = 1;
      blend.rgb_func = PIPE_BLEND_ADD;
      blend.alpha_func = PIPE_BLEND_ADD;
      blend.rgb_src = PIPE_BLENDFACTOR_ONE;
      blend.rgb_dst = PIPE_BLENDFACTOR_ZERO;
      blend.alpha_src = PIPE_BLENDFACTOR_ONE;
      blend.alpha_dst = PIPE_BLENDFACTOR_ZERO;
      agx_shader_part compiled = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_mrt_arch(
         b.shader, AGX_ARCH_APPLE10, nullptr, &blend, 1, &compiled, &reason))
         << (reason ?: "");
      EXPECT_TRUE(compiled.info.apple9_uses_discard);
      EXPECT_TRUE(compiled.info.apple9_releases_zs);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

/* [P0-2] SSA-safe agx_apple10_handles() prevents uniform folding into 32-bit
 * VIR_SELECT during pre-RA optimization, and Apple10 fails loud instead of
 * falling through to Apple9's incompatible 32-bit SELECT encoding. */
TEST(Apple10Compiler, SelectSsaNoUniformFoldAndFailLoud)
{
   /* 1. Uniform-fed 32-bit VIR_SELECT through opt + RA + pack on Apple10. */
   {
      struct agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      struct agx_apple9_block *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t tid = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR,
                                         nullptr, 0, 0x50);
      uint32_t u0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
                                        nullptr, 0, 8);
      uint32_t u1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
                                        nullptr, 0, 9);
      uint32_t u2 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM,
                                        nullptr, 0, 10);
      uint32_t sel_srcs[4] = {tid, u0, u1, u2};
      uint32_t sel = agx_apple9_vir_emit(
         &p, AGX_APPLE9_VIR_SELECT, sel_srcs, 4,
         AGX_APPLE9_SELECT_ILT | AGX_APPLE9_SELECT_EQUALITY);
      ASSERT_NE(sel, AGX_APPLE9_VREG_INVALID);

      /* Verify pre-RA SSA VIR_SELECT is claimed by agx_apple10_handles(). */
      bool checked_ssa = false;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_SELECT) {
            ASSERT_TRUE(a9_dst_is_ssa(ins->dst));
            EXPECT_TRUE(agx_apple10_handles(ins));
            checked_ssa = true;
         }
      }
      ASSERT_TRUE(checked_ssa);

      ASSERT_TRUE(agx_apple9_vir_emit_device_store(&p, 0, tid, &sel, 1, 32));
      ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_HALT,
                                                  nullptr, 0, 0));

      struct agx_apple9_uniform_constants constants = {};
      ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, &constants));

      /* Verify optimization did NOT fold any uniform into 32-bit VIR_SELECT. */
      unsigned sel_count = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_SELECT) {
            sel_count++;
            EXPECT_FALSE(ins->half_op);
            for (unsigned s = 0; s < ins->nr_srcs; ++s)
               EXPECT_NE(a9_src_at(ins, s).kind, A9_LOC_UNIFORM);
         }
      }
      ASSERT_EQ(sel_count, 1u);

      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");

      unsigned packed_sel = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (ins->op == AGX_APPLE9_VIR_SELECT) {
            EXPECT_TRUE(agx_apple10_handles(ins));
            struct agx_apple9_packed_instruction packed = {};
            ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(
               ins, AGX_ARCH_APPLE10, &packed, &reason))
               << (reason ?: "");
            EXPECT_EQ(packed.length, 14u);
            packed_sel++;
         }
      }
      EXPECT_EQ(packed_sel, 1u);
      agx_apple9_vir_finish(&p);
   }

   /* 2. Fail loud: 32-bit VIR_SELECT with uniform source must NOT fall through
    *    to Apple9's incompatible encoding on AGX_ARCH_APPLE10. */
   {
      struct agx_apple9_vir_instr bad = mk_a10(
         AGX_APPLE9_VIR_SELECT, a9_dst_gpr(5, 1),
         {gpr(1, false), a9_uni(8), gpr(2, false), gpr(3, false)},
         AGX_APPLE9_SELECT_ILT | AGX_APPLE9_SELECT_EQUALITY);
      struct agx_apple9_packed_instruction packed = {};
      const char *reason = nullptr;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction_arch(
         &bad, AGX_ARCH_APPLE10, &packed, &reason));
      EXPECT_NE(reason, nullptr);
   }
}

/* [P0-3] Apple10 16-bit UNORM EOT block image store allows format 0x10..0x17
 * and sets bit 59 in the packed 12B BLOCK_IMAGE_STORE instruction. */
TEST(Apple10Compiler, EotBlockImageStoreUnorm16)
{
   /* 1. VIR emitter accepts format | 0x10 on Apple10 and rejects it on Apple9. */
   for (enum agx_arch arch : {AGX_ARCH_APPLE9, AGX_ARCH_APPLE10}) {
      struct agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      p.arch = arch;
      struct agx_apple9_block *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t c0 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, 0);
      uint32_t c1 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, 0);
      uint32_t c2 = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, 0);
      uint32_t srcs[4] = {c0, c1, c2, AGX_APPLE9_VREG_INVALID};
      unsigned fmt = agx_apple9_block_export_format(PIPE_FORMAT_R16G16B16A16_UNORM);
      ASSERT_LE(fmt, 7u);
      bool ok = agx_apple9_vir_emit_block_image_store(&p, srcs, 0, fmt | 0x10u,
                                                      false, false, false);
      if (arch == AGX_ARCH_APPLE10) {
         ASSERT_TRUE(ok);
         ASSERT_TRUE(agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_HALT,
                                                     nullptr, 0, 0));
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_allocate_shared(&p, &reason)) << (reason ?: "");
         unsigned saw_bis = 0;
         agx_apple9_foreach_instr_global(&p, _b, ins) {
            if (ins->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE) {
               struct agx_apple9_packed_instruction packed = {};
               ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(
                  ins, AGX_ARCH_APPLE10, &packed, &reason))
                  << (reason ?: "");
               ASSERT_EQ(packed.length, 12u);
               EXPECT_EQ(get_bit(packed.bytes, 59), 1u);
               saw_bis++;
            }
         }
         EXPECT_EQ(saw_bis, 1u);
      } else {
         EXPECT_FALSE(ok);
      }
      agx_apple9_vir_finish(&p);
   }
}

/* [P1-1] 10B PUB_MOV with kill=true on pub >= 64 must never set both release
 * bits (bit 66 and bit 50) on duplicate GPR operands of IOR(r, r). */
TEST(Apple10Packer, PubMov10BNoDoubleRelease)
{
   const unsigned pubs[] = {64u, 80u, 128u};
   const unsigned srcs[] = {5u, 64u, 100u, 125u};
   for (unsigned pub : pubs) {
      for (unsigned src : srcs) {
         agx_apple9_vir_instr pm =
            mk_a10(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(pub, 1), {gpr(src, true)});
         pm.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
         struct agx_apple9_packed_instruction packed = {};
         const char *reason = nullptr;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(
            &pm, AGX_ARCH_APPLE10, &packed, &reason))
            << (reason ?: "");
         ASSERT_EQ(packed.length, 10u);
         EXPECT_FALSE(get_bit(packed.bytes, 66) && get_bit(packed.bytes, 50));
         EXPECT_EQ(get_bit(packed.bytes, 66), 0u);
         EXPECT_EQ(get_bit(packed.bytes, 50), 0u);
      }
   }
}

/* [P1-4] Subgroup-scoped image memory barriers on Apple10 emit the 18B
 * texture fence (image write flush + texture invalidate + device fence). */
TEST(Apple10Compiler, SubgroupImageBarrierEmitsTextureFence)
{
   static const uint8_t tex_fence[18] = {
      0x87, 0x26, 0x00, 0x06, 0x00, 0x04,
      0x87, 0x1e, 0x00, 0x06, 0x00, 0x00,
      0x0f, 0x2b, 0x00, 0x06, 0x00, 0x00,
   };
   for (mesa_scope exec_scope : {SCOPE_NONE, SCOPE_WORKGROUP}) {
      nir_builder b = apple10_compute_builder("subgroup_img_barrier");
      b.shader->info.num_ssbos = 2;
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_imul_imm(&b, gid, 4);
      nir_def *val = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), off,
                                   .align_mul = 4);
      nir_barrier(&b,
                  .execution_scope = exec_scope,
                  .memory_scope = SCOPE_SUBGROUP,
                  .memory_semantics =
                     (nir_memory_semantics)(NIR_MEMORY_ACQ_REL |
                                            NIR_MEMORY_MAKE_AVAILABLE |
                                            NIR_MEMORY_MAKE_VISIBLE),
                  .memory_modes = nir_var_image);
      nir_store_ssbo(&b, val, nir_imm_int(&b, 1), off,
                     .write_mask = 1, .align_mul = 4);

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny_arch(b.shader, AGX_ARCH_APPLE10,
                                               &compiled, &profile, &reason))
         << (reason ?: "");
      const auto *bin = static_cast<const uint8_t *>(compiled.binary);
      bool found = false;
      for (size_t off = 0; off + sizeof(tex_fence) <= compiled.info.main_size;
           ++off) {
         if (memcmp(bin + off, tex_fence, sizeof(tex_fence)) == 0) {
            found = true;
            break;
         }
      }
      EXPECT_TRUE(found) << "missing Apple10 texture fence for exec_scope="
                         << exec_scope;
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

/* [P2-3] pack_memory_unified rejects indirect GPR base pair r125:r126 (OOB for
 * AGX_APPLE10_GPR_COUNT == 126) while accepting r124:r125. */
TEST(Apple10Packer, IndirectMemoryBasePairUpperBound)
{
   auto make_indirect_ld = [](unsigned base) {
      agx_apple9_vir_instr I = mk_a10(
         AGX_APPLE9_VIR_DEVICE_LOAD, a9_dst_gpr(4, 1),
         {gpr(2, false), gpr(base, false), gpr(base + 1, false)}, 0);
      I.u.mem.bits = 32;
      I.u.mem.components = 1;
      I.u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
      I.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
      return I;
   };
   struct agx_apple9_packed_instruction packed = {};
   agx_apple9_vir_instr ok = make_indirect_ld(124);
   EXPECT_TRUE(agx_apple9_pack_vir_instruction_arch(&ok, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   agx_apple9_vir_instr oob = make_indirect_ld(125);
   EXPECT_FALSE(agx_apple9_pack_vir_instruction_arch(&oob, AGX_ARCH_APPLE10,
                                                     &packed, nullptr));
}

TEST(Apple10Packer, AbiReturnAndWideRelTargets)
{
   /* 1. ABI_RETURN encoding (8 bytes) with wait masks across slots 0..5. */
   struct agx_apple9_packed_instruction packed = {};
   agx_apple9_vir_instr ret =
      mk_a10(AGX_APPLE9_VIR_ABI_RETURN, a9_dst_none(), {}, 0);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&ret, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   EXPECT_EQ(packed.length, 8u);
   EXPECT_EQ(hex_of(packed.bytes, packed.length), "270004002000a502");

   ret.wait_mask = BITFIELD_BIT(0);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&ret, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   EXPECT_EQ(hex_of(packed.bytes, packed.length), "270404002000a502");

   ret.wait_mask = BITFIELD_BIT(1) | BITFIELD_BIT(2) | BITFIELD_BIT(3) |
                   BITFIELD_BIT(4) | BITFIELD_BIT(5);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&ret, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   EXPECT_EQ(hex_of(packed.bytes, packed.length), "277804002000a582");

   /* 2. Golden Apple10 CALL & wide branch displacements beyond +/-512 KB. */
   uint8_t call_bytes[10];
   ASSERT_TRUE(agx_apple10_encode_call(call_bytes, -0x84));
   EXPECT_EQ(hex_of(call_bytes, 10), "7e7fdb1e1f00ffc7ff7f");

   ASSERT_TRUE(agx_apple10_encode_call(call_bytes, -0x151dbc));
   EXPECT_EQ(hex_of(call_bytes, 10), "7e18991e1500fec7ff7f");

   ASSERT_TRUE(agx_apple10_encode_call(call_bytes, -0x26075a));
   EXPECT_EQ(hex_of(call_bytes, 10), "fe1e331e1300fdc7ff7f");

   /* Wide positive & +/-2 GiB branch displacements across USC arena. */
   uint8_t br_bytes[10];
   ASSERT_TRUE(agx_apple10_encode_branch(br_bytes, true, 0x26075a));
   EXPECT_EQ(br_bytes[0] & 0x7fu, 0x5eu);
   EXPECT_EQ(br_bytes[6], 0x02u);
   EXPECT_EQ(br_bytes[7], 0x00u);
   EXPECT_EQ(br_bytes[8], 0x00u);
   EXPECT_EQ(br_bytes[9], 0x00u);

   ASSERT_TRUE(agx_apple10_encode_branch(br_bytes, true, INT64_C(0x7ffffffe)));
   ASSERT_TRUE(agx_apple10_encode_branch(br_bytes, true, -INT64_C(0x80000000)));
   EXPECT_FALSE(agx_apple10_encode_call(call_bytes, 3));
}

TEST(Apple10Packer, LinkedPrologAndEpilogPartsCompile)
{
   /* 1. Apple10 VS prolog compiles cleanly and ends with Apple10 ABI_RETURN. */
   struct agx_apple9_vertex_prolog_key vkey = {};
   vkey.arch = AGX_ARCH_APPLE10;
   vkey.iface.attribs_read = BITFIELD_BIT(0);
   vkey.iface.attrib_mask[0] = 0xf;
   vkey.iface.uses_prolog = true;
   vkey.format[0] = PIPE_FORMAT_R32G32B32A32_FLOAT;
   vkey.stride[0] = 16;
   vkey.buffer[0] = 0;
   vkey.draw_params_ubo = 1;
   vkey.buffer_descriptor_ubo = 2;

   struct agx_shader_part vpart = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_vertex_prolog_key(&vkey, &vpart, &reason))
      << (reason ?: "");
   ASSERT_GE(vpart.info.main_size, 8u);
   const auto *vbin = static_cast<const uint8_t *>(vpart.binary);
   /* Ends with Apple10 8-byte ABI_RETURN (opcode a5 02/82), never Apple9 8f 02 54 00. */
   EXPECT_EQ(vbin[vpart.info.main_size - 2], 0xa5u);
   EXPECT_EQ(vbin[vpart.info.main_size - 1] & 0x7fu, 0x02u);
   free(vpart.binary);

   /* 2. Apple10 FS epilog compiles cleanly (both normal tail and per-sample ABI_RETURN). */
   for (bool per_sample : {false, true}) {
      struct agx_apple9_fs_epilog_key ekey = {};
      ekey.arch = AGX_ARCH_APPLE10;
      ekey.iface.outputs_written = BITFIELD_BIT(0);
      ekey.iface.uses_epilog = true;
      ekey.nr_targets = 1;
      ekey.blend[0].rgb_func = PIPE_BLEND_ADD;
      ekey.blend[0].alpha_func = PIPE_BLEND_ADD;
      ekey.blend[0].rgb_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].rgb_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].alpha_src = PIPE_BLENDFACTOR_ONE;
      ekey.blend[0].alpha_dst = PIPE_BLENDFACTOR_ZERO;
      ekey.blend[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      ekey.blend[0].colormask = 0xf;
      ekey.blend[0].samples = per_sample ? 4 : 1;
      ekey.per_sample = per_sample;
      struct agx_shader_part epart = {};
      reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_fragment_epilog_key(&ekey, &epart, &reason))
         << (reason ?: "");
      ASSERT_GE(epart.info.main_size, 8u);
      const auto *ebin = static_cast<const uint8_t *>(epart.binary);
      if (per_sample) {
         EXPECT_EQ(ebin[epart.info.main_size - 2], 0xa5u);
         EXPECT_EQ(ebin[epart.info.main_size - 1] & 0x7fu, 0x02u);
      }
      free(epart.binary);
   }

   /* 3. Apple10 cull and line-stipple prologs compile cleanly and return via ABI_RETURN. */
   {
      struct agx_apple9_cull_prolog_key ckey = {};
      ckey.arch = AGX_ARCH_APPLE10;
      ckey.count = 2;
      ckey.cf_base = 4;
      ckey.standalone = false;
      struct agx_shader_part cpart = {};
      reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_cull_prolog(&ckey, &cpart, &reason))
         << (reason ?: "");
      ASSERT_GE(cpart.info.main_size, 8u);
      const auto *cbin = static_cast<const uint8_t *>(cpart.binary);
      EXPECT_EQ(cbin[cpart.info.main_size - 2], 0xa5u);
      EXPECT_EQ(cbin[cpart.info.main_size - 1] & 0x7fu, 0x02u);
      free(cpart.binary);

      struct agx_apple9_stipple_prolog_key skey = {};
      skey.arch = AGX_ARCH_APPLE10;
      skey.cf_base = 4;
      skey.standalone = false;
      struct agx_shader_part spart = {};
      reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_stipple_prolog(&skey, &spart, &reason))
         << (reason ?: "");
      ASSERT_GE(spart.info.main_size, 8u);
      const auto *sbin = static_cast<const uint8_t *>(spart.binary);
      EXPECT_EQ(sbin[spart.info.main_size - 2], 0xa5u);
      EXPECT_EQ(sbin[spart.info.main_size - 1] & 0x7fu, 0x02u);
      free(spart.binary);
   }

   /* 4. Apple10 epilog-mode FS main compiles cleanly and returns via Apple10 ABI_RETURN. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &apple9_nir_options,
                                                  "a10_fs_epilog_main");
   nir_def *c = nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f);
   nir_store_output(&b, c, nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   struct agx_apple9_blend blend = {};
   blend.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   blend.colormask = 0xf;
   blend.samples = 1;
   blend.use_epilog = true;
   struct agx_shader_part fpart = {};
   reason = nullptr;
   ASSERT_TRUE(agx_compile_apple9_fragment_mrt_arch(
                  b.shader, AGX_ARCH_APPLE10, nullptr, &blend, 1, &fpart, &reason))
      << (reason ?: "");
   ASSERT_TRUE(fpart.info.apple9_fs_epilog.uses_epilog);
   ASSERT_GE(fpart.info.main_size, 8u);
   const auto *fbin = static_cast<const uint8_t *>(fpart.binary);
   EXPECT_EQ(fbin[fpart.info.main_size - 2], 0xa5u);
   EXPECT_EQ(fbin[fpart.info.main_size - 1] & 0x7fu, 0x02u);
   free(fpart.binary);
   ralloc_free(b.shader);
}

TEST(Apple10Packer, ImageStoreJoinPlacementVir)
{
   auto make_store = [](unsigned pub_base, unsigned idx_gpr, unsigned desc_gpr,
                        bool write_only, a9_src ext[10]) {
      for (unsigned i = 0; i < 8; ++i)
         ext[i] = a9_pub(pub_base + i);
      ext[8] = gpr(idx_gpr, false);
      ext[9] = gpr(desc_gpr, false);
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_IMAGE_STORE;
      ins.dst = a9_dst_none();
      ins.nr_srcs = 10;
      ins.ext_srcs = ext;
      ins.u.tex.dimension = 0;
      ins.u.tex.image_bits = 32;
      ins.u.tex.image_write_only = write_only;
      return ins;
   };
   auto verify_all_pack = [](struct agx_apple9_vir_program *p) {
      agx_apple9_foreach_instr_global(p, _b, ins) {
         struct agx_apple9_packed_instruction packed = {};
         const char *reason = nullptr;
         EXPECT_TRUE(agx_apple9_pack_vir_instruction_arch(
            ins, AGX_ARCH_APPLE10, &packed, &reason))
            << "op=" << ins->op << " reason=" << (reason ?: "");
      }
   };
   auto is_flush = [](const agx_apple9_vir_instr *ins) {
      return ins && ins->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
             ins->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE;
   };
   auto is_inv = [](const agx_apple9_vir_instr *ins) {
      return ins && ins->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
             ins->immediate == AGX_APPLE9_FENCE_TEX_INVALIDATE;
   };
   auto is_all_slot_wait = [](const agx_apple9_vir_instr *ins) {
      return ins && ins->op == AGX_APPLE9_VIR_WAIT &&
             !ins->wait_register_only && ins->immediate == BITFIELD_MASK(6);
   };

   /* 1. Immediate (read/write) store flushes immediately after the store. */
   {
      struct agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      a9_src ext[10];
      auto st = make_store(0, 2, 3, false, ext);
      auto *st_ins = agx_apple9_vir_append_to_block(&p, b0, &st);
      auto add = mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(10, 1),
                        {gpr(10, false), a9_imm(1)});
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &add), nullptr);
      auto h = mk_a10(AGX_APPLE9_VIR_HALT, a9_dst_none(), {});
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &h), nullptr);

      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      auto *f1 = agx_apple9_instr_next(st_ins);
      auto *f2 = f1 ? agx_apple9_instr_next(f1) : nullptr;
      EXPECT_TRUE(is_flush(f1));
      EXPECT_TRUE(is_inv(f2));
      verify_all_pack(&p);
      agx_apple9_vir_finish(&p);
   }

   /* 2. Deferred write-only store skips immediate flush and flushes before HALT. */
   {
      struct agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      a9_src ext[10];
      auto st = make_store(0, 2, 3, true, ext);
      auto *st_ins = agx_apple9_vir_append_to_block(&p, b0, &st);
      auto add = mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(10, 1),
                        {gpr(10, false), a9_imm(1)});
      auto *add_ins = agx_apple9_vir_append_to_block(&p, b0, &add);
      auto h = mk_a10(AGX_APPLE9_VIR_HALT, a9_dst_none(), {});
      auto *halt_ins = agx_apple9_vir_append_to_block(&p, b0, &h);

      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      EXPECT_EQ(agx_apple9_instr_next(st_ins), add_ins);
      auto *after_add = agx_apple9_instr_next(add_ins);
      while (after_add && after_add->op == AGX_APPLE9_VIR_WAIT)
         after_add = agx_apple9_instr_next(after_add);
      auto *f2 = after_add ? agx_apple9_instr_next(after_add) : nullptr;
      EXPECT_TRUE(is_flush(after_add));
      EXPECT_TRUE(is_inv(f2));
      EXPECT_EQ(f2 ? agx_apple9_instr_next(f2) : nullptr, halt_ins);
      verify_all_pack(&p);
      agx_apple9_vir_finish(&p);
   }

   /* 3. Overwriting a borrowed PUB or GPR emits WAIT(0x3f) before overwrite,
    *    keeps the texture fence deferred until HALT. */
   for (bool reuse_pub : {true, false}) {
      SCOPED_TRACE(reuse_pub ? "pub" : "gpr");
      struct agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      a9_src ext0[10], ext1[10];
      auto st0 = make_store(0, 2, 3, true, ext0);
      auto *st0_ins = agx_apple9_vir_append_to_block(&p, b0, &st0);
      agx_apple9_vir_instr clobber =
         reuse_pub ? mk_a10(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(0, 1),
                            {gpr(4, false)})
                   : mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(2, 1),
                            {gpr(2, false), a9_imm(1)});
      if (reuse_pub)
         clobber.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
      auto *clobber_ins = agx_apple9_vir_append_to_block(&p, b0, &clobber);
      auto st1 = make_store(0, 2, 3, true, ext1);
      auto *st1_ins = agx_apple9_vir_append_to_block(&p, b0, &st1);
      auto h = mk_a10(AGX_APPLE9_VIR_HALT, a9_dst_none(), {});
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &h), nullptr);

      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      EXPECT_TRUE(is_all_slot_wait(agx_apple9_instr_prev(clobber_ins)));
      EXPECT_EQ(agx_apple9_instr_next(st0_ins),
                agx_apple9_instr_prev(clobber_ins));
      unsigned flushes = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins) {
         if (is_flush(ins))
            flushes++;
      }
      EXPECT_EQ(flushes, 1u);
      auto *after_st1 = agx_apple9_instr_next(st1_ins);
      /* Tail may have a scoreboard WAIT before the deferred flush+inv before HALT. */
      while (after_st1 && after_st1->op == AGX_APPLE9_VIR_WAIT)
         after_st1 = agx_apple9_instr_next(after_st1);
      EXPECT_TRUE(is_flush(after_st1));
      EXPECT_TRUE(is_inv(after_st1 ? agx_apple9_instr_next(after_st1) : nullptr));
      verify_all_pack(&p);
      agx_apple9_vir_finish(&p);
   }

   /* 4. Borrowed GPR propagates across conditional branch into merge block. */
   {
      struct agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *b0 = agx_apple9_block_create(&p);
      auto *b_then = agx_apple9_block_create(&p);
      auto *b_merge = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      auto push = mk_a10(AGX_APPLE9_VIR_EXEC_MASK_PUSH, a9_dst_none(), {},
                         AGX_APPLE9_EXEC_MASK_PREDICATE(0));
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &push), nullptr);
      auto jmp = mk_a10(AGX_APPLE9_VIR_JMP_EXEC_NONE, a9_dst_none(), {});
      jmp.u.cf.branch_target = b_merge;
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &jmp), nullptr);

      agx_apple9_block_begin(&p, b_then);
      a9_src ext0[10];
      auto st0 = make_store(0, 2, 3, true, ext0);
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b_then, &st0), nullptr);

      agx_apple9_block_begin(&p, b_merge);
      auto pop = mk_a10(AGX_APPLE9_VIR_EXEC_MASK_POP, a9_dst_none(), {});
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b_merge, &pop), nullptr);
      auto clobber = mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(2, 1),
                            {gpr(2, false), a9_imm(1)});
      auto *clobber_ins = agx_apple9_vir_append_to_block(&p, b_merge, &clobber);
      auto h = mk_a10(AGX_APPLE9_VIR_HALT, a9_dst_none(), {});
      auto *halt_ins = agx_apple9_vir_append_to_block(&p, b_merge, &h);

      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      EXPECT_TRUE(is_all_slot_wait(agx_apple9_instr_prev(clobber_ins)));
      auto *before_halt = agx_apple9_instr_prev(halt_ins);
      EXPECT_TRUE(is_inv(before_halt));
      EXPECT_TRUE(is_flush(before_halt ? agx_apple9_instr_prev(before_halt)
                                       : nullptr));
      verify_all_pack(&p);
      agx_apple9_vir_finish(&p);
   }

   /* 5. Barrier forces a full flush+inv before WORKGROUP_BARRIER, and second
    *    store flushes before HALT. */
   {
      struct agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      a9_src ext0[10], ext1[10];
      auto st0 = make_store(0, 2, 3, true, ext0);
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &st0), nullptr);
      auto bar = mk_a10(AGX_APPLE9_VIR_WORKGROUP_BARRIER, a9_dst_none(), {});
      auto *bar_ins = agx_apple9_vir_append_to_block(&p, b0, &bar);
      auto st1 = make_store(0, 2, 3, true, ext1);
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b0, &st1), nullptr);
      auto h = mk_a10(AGX_APPLE9_VIR_HALT, a9_dst_none(), {});
      auto *halt_ins = agx_apple9_vir_append_to_block(&p, b0, &h);

      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      auto *pre_bar = agx_apple9_instr_prev(bar_ins);
      EXPECT_TRUE(is_inv(pre_bar));
      EXPECT_TRUE(is_flush(pre_bar ? agx_apple9_instr_prev(pre_bar) : nullptr));
      auto *pre_halt = agx_apple9_instr_prev(halt_ins);
      EXPECT_TRUE(is_inv(pre_halt));
      EXPECT_TRUE(is_flush(pre_halt ? agx_apple9_instr_prev(pre_halt)
                                    : nullptr));
      verify_all_pack(&p);
      agx_apple9_vir_finish(&p);
   }
}

TEST(Apple10Packer, ImageStoreJoinBlockEndsAndBackEdges)
{
   auto make_store = [](bool write_only, a9_src ext[10]) {
      for (unsigned i = 0; i < 8; ++i)
         ext[i] = a9_pub(i);
      ext[8] = gpr(2, false);
      ext[9] = gpr(3, false);
      agx_apple9_vir_instr ins = {};
      ins.op = AGX_APPLE9_VIR_IMAGE_STORE;
      ins.dst = a9_dst_none();
      ins.nr_srcs = 10;
      ins.ext_srcs = ext;
      ins.u.tex.image_bits = 32;
      ins.u.tex.image_write_only = write_only;
      return ins;
   };
   auto is_fence = [](const agx_apple9_vir_instr *ins, uint32_t kind) {
      return ins && ins->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
             ins->immediate == kind;
   };

   for (bool write_only : {false, true}) {
      SCOPED_TRACE(write_only);
      struct agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);
      a9_src ext[10];
      auto st = make_store(write_only, ext);
      auto *st_ins = agx_apple9_vir_append_to_block(&p, b0, &st);
      ASSERT_NE(st_ins, nullptr);

      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      auto *last = agx_apple9_block_last_instr(b0);
      auto *flush = write_only ? agx_apple9_instr_prev(last)
                               : agx_apple9_instr_next(st_ins);
      EXPECT_TRUE(is_fence(flush, AGX_APPLE9_FENCE_IMAGE_WRITE));
      EXPECT_TRUE(is_fence(flush ? agx_apple9_instr_next(flush) : nullptr,
                           AGX_APPLE9_FENCE_TEX_INVALIDATE));
      EXPECT_EQ(is_fence(last, AGX_APPLE9_FENCE_TEX_INVALIDATE), write_only);
      unsigned fences = 0;
      agx_apple9_foreach_instr_global(&p, _b, ins)
         fences += ins->op == AGX_APPLE9_VIR_DEVICE_FENCE;
      EXPECT_EQ(fences, 2u);
      agx_apple9_vir_finish(&p);
   }

   {
      struct agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      auto *b_loop = agx_apple9_block_create(&p);
      auto *b_exit = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b_loop);
      auto clobber = mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(2, 1),
                            {gpr(2, false), a9_imm(1)});
      auto *clobber_ins = agx_apple9_vir_append_to_block(&p, b_loop, &clobber);
      a9_src ext[10];
      auto st = make_store(true, ext);
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b_loop, &st), nullptr);
      auto jmp = mk_a10(AGX_APPLE9_VIR_JMP_EXEC_ANY, a9_dst_none(), {});
      jmp.u.cf.branch_target = b_loop;
      ASSERT_NE(agx_apple9_vir_append_to_block(&p, b_loop, &jmp), nullptr);

      agx_apple9_block_begin(&p, b_exit);
      auto h = mk_a10(AGX_APPLE9_VIR_HALT, a9_dst_none(), {});
      auto *halt_ins = agx_apple9_vir_append_to_block(&p, b_exit, &h);

      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_schedule_physical(&p, &reason)) << (reason ?: "");
      auto *wait = agx_apple9_instr_prev(clobber_ins);
      ASSERT_NE(wait, nullptr);
      EXPECT_EQ(wait->op, AGX_APPLE9_VIR_WAIT);
      EXPECT_EQ(wait->immediate, BITFIELD_MASK(6));
      auto *inv = agx_apple9_instr_prev(halt_ins);
      EXPECT_TRUE(is_fence(inv, AGX_APPLE9_FENCE_TEX_INVALIDATE));
      EXPECT_TRUE(is_fence(inv ? agx_apple9_instr_prev(inv) : nullptr,
                           AGX_APPLE9_FENCE_IMAGE_WRITE));
      agx_apple9_vir_finish(&p);
   }
}

static void
decode_hex(const std::string &hex, std::vector<uint8_t> &out)
{
   out.clear();
   for (size_t i = 0; i + 1 < hex.size(); i += 2)
      out.push_back((uint8_t)strtoul(hex.substr(i, 2).c_str(), nullptr, 16));
}

static int
form_id(const char *name)
{
   for (int i = 0; i < AGX_APPLE10_FORM_COUNT; ++i) {
      if (!strcmp(agx_apple10_forms[i].name, name))
         return i;
   }
   return -1;
}

static uint32_t
decoded_field(const agx_apple10_decoded &d, const char *name)
{
   int idx = agx_apple10_field_index(d.form, name);
   EXPECT_GE(idx, 0) << agx_apple10_forms[d.form].name << "." << name;
   return idx >= 0 ? d.values[idx] : ~0u;
}

TEST(Apple10Isa, EveryFormInitDecodesToItself)
{
   for (int f = 0; f < AGX_APPLE10_FORM_COUNT; ++f) {
      const agx_apple10_form &form = agx_apple10_forms[f];
      agx_apple10_decoded d = {};
      ASSERT_TRUE(agx_apple10_decode(form.base, form.length, form.length, &d))
         << form.name;
      EXPECT_EQ(d.form, f) << form.name << " decoded as "
                           << agx_apple10_forms[d.form].name;
      EXPECT_EQ(d.length, form.length) << form.name;
      EXPECT_EQ(d.nr_unknown, 0u) << form.name;

      uint8_t bytes[32] = {};
      ASSERT_EQ(agx_apple10_encode(f, d.values, bytes), form.length);
      EXPECT_EQ(hex_of(bytes, form.length), hex_of(form.base, form.length))
         << form.name;
   }
}

TEST(Apple10Isa, FieldsAreDisjointAndOutsideFixedBits)
{
   for (int f = 0; f < AGX_APPLE10_FORM_COUNT; ++f) {
      const agx_apple10_form &form = agx_apple10_forms[f];
      std::vector<bool> used(form.length * 8, false);
      for (unsigned i = 0; i < form.nr_fields; ++i) {
         const agx_apple10_field &field = form.fields[i];
         for (unsigned b = 0; b < field.count; ++b) {
            unsigned bit = field.bits[b];
            ASSERT_LT(bit, form.length * 8u) << form.name << "." << field.name;
            EXPECT_FALSE(used[bit]) << form.name << "." << field.name;
            EXPECT_FALSE(get_bit(form.fixed_mask, bit))
               << form.name << "." << field.name << " bit " << bit;
            used[bit] = true;
         }
      }
   }
}

static const char *const apple10_known_overlaps[][2] = {
   {"logic", "spill_store"},
};

static bool
known_overlap(const char *a, const char *b)
{
   for (const auto &pair : apple10_known_overlaps) {
      if ((!strcmp(pair[0], a) && !strcmp(pair[1], b)) ||
          (!strcmp(pair[0], b) && !strcmp(pair[1], a)))
         return true;
   }
   return false;
}

TEST(Apple10Isa, FormOverlapsAreKnown)
{
   for (int i = 0; i < AGX_APPLE10_FORM_COUNT; ++i) {
      for (int j = i + 1; j < AGX_APPLE10_FORM_COUNT; ++j) {
         const agx_apple10_form &a = agx_apple10_forms[i];
         const agx_apple10_form &b = agx_apple10_forms[j];
         unsigned len = std::min(a.length, b.length);
         bool overlap = true;
         for (unsigned k = 0; k < len && overlap; ++k) {
            if ((a.base[k] ^ b.base[k]) & a.fixed_mask[k] & b.fixed_mask[k])
               overlap = false;
         }
         if (!overlap)
            continue;
         EXPECT_TRUE(known_overlap(a.name, b.name))
            << a.name << " overlaps " << b.name;
      }
   }
}

TEST(Apple10Isa, RandomFieldValuesRoundTrip)
{
   uint32_t state = 0x9e3779b9u;
   auto next = [&state]() {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      return state;
   };

   for (int f = 0; f < AGX_APPLE10_FORM_COUNT; ++f) {
      const agx_apple10_form &form = agx_apple10_forms[f];
      for (unsigned iter = 0; iter < 64; ++iter) {
         uint32_t values[32] = {};
         for (unsigned i = 0; i < form.nr_fields; ++i) {
            unsigned n = form.fields[i].count;
            values[i] = next() & (n >= 32 ? ~0u : ((1u << n) - 1));
         }
         uint8_t bytes[32] = {};
         ASSERT_EQ(agx_apple10_encode(f, values, bytes), form.length);

         for (unsigned i = 0; i < form.nr_fields; ++i) {
            EXPECT_EQ(get_field(bytes, form.fields[i].bits,
                                form.fields[i].count),
                      values[i])
               << form.name << "." << form.fields[i].name;
         }
         for (unsigned bit = 0; bit < form.length * 8u; ++bit) {
            if (get_bit(form.fixed_mask, bit)) {
               EXPECT_EQ(get_bit(bytes, bit), get_bit(form.base, bit))
                  << form.name << " bit " << bit;
            }
         }

         agx_apple10_decoded d = {};
         ASSERT_TRUE(agx_apple10_decode(bytes, form.length, -1, &d))
            << form.name << " " << hex_of(bytes, form.length);
         if (d.form != f) {
            EXPECT_TRUE(known_overlap(form.name, agx_apple10_forms[d.form].name))
               << form.name << " decoded as " << agx_apple10_forms[d.form].name;
            continue;
         }
         EXPECT_EQ(d.nr_unknown, 0u) << form.name;
         uint8_t again[32] = {};
         ASSERT_EQ(agx_apple10_encode(d.form, d.values, again), form.length);
         EXPECT_EQ(hex_of(again, form.length), hex_of(bytes, form.length))
            << form.name;
      }
   }
}

TEST(Apple10Isa, PackedHardwareVectorsDecodeAndReencode)
{
   struct vec {
      agx_apple9_vir_instr I;
      const char *form;
      std::vector<std::pair<const char *, uint32_t>> fields;
   } vectors[] = {
      {mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(2, 1), {gpr(1, true), gpr(3, true)}),
       "iadd", {{"dst", 2}, {"a", 2}, {"a_rel", 1}, {"b", 6}, {"b_rel", 1}, {"wait", 0x80}}},
      {mk_a10(AGX_APPLE9_VIR_ISUB, a9_dst_gpr(2, 1), {gpr(1, false), gpr(3, false)}),
       "isub", {{"dst", 2}, {"a", 6}, {"a_rel", 0}, {"b", 2}, {"b_rel", 0}}},
      {mk_a10(AGX_APPLE9_VIR_IMAD, a9_dst_gpr(2, 1),
              {gpr(1, true), gpr(3, true), gpr(4, true)}),
       "imad", {{"dst", 2}, {"a", 2}, {"b", 6}, {"c", 8}, {"c_rel", 1}}},
      {mk_a10(AGX_APPLE9_VIR_ISHL, a9_dst_gpr(2, 1), {gpr(1, true), gpr(3, true)}),
       "ishl", {{"dst", 2}, {"a", 6}, {"b", 2}}},
      {mk_a10(AGX_APPLE9_VIR_USHR, a9_dst_gpr(2, 1), {gpr(1, true)}, 3),
       "ushr", {{"dst", 2}, {"a", 3}, {"a_lit", 3}, {"b", 2}}},
      {mk_a10(AGX_APPLE9_VIR_ISHR, a9_dst_gpr(2, 1), {gpr(1, false), gpr(3, false)}),
       "ishr", {{"dst", 2}, {"a", 6}, {"b", 2}, {"b_rel", 0}}},
      {mk_a10(AGX_APPLE9_VIR_IMUL_WIDE, a9_dst_gpr(2, 2),
              {gpr(1, true), gpr(3, true)}),
       "imul_wide", {{"dst", 2}, {"a", 2}, {"b", 6}}},
   };

   for (const vec &v : vectors) {
      std::string hex = pack_a10(v.I);
      ASSERT_EQ(hex.rfind("FAILED", 0), std::string::npos) << hex;
      std::vector<uint8_t> bytes;
      decode_hex(hex, bytes);

      agx_apple10_decoded d = {};
      ASSERT_TRUE(agx_apple10_decode(bytes.data(), bytes.size(), bytes.size(),
                                     &d))
         << hex;
      EXPECT_EQ(d.form, form_id(v.form)) << hex << " decoded as "
                                         << agx_apple10_forms[d.form].name;
      EXPECT_EQ(d.length, bytes.size());
      EXPECT_EQ(d.nr_unknown, 0u) << hex;
      for (const auto &fv : v.fields)
         EXPECT_EQ(decoded_field(d, fv.first), fv.second) << v.form << " " << hex;

      uint8_t again[32] = {};
      ASSERT_EQ(agx_apple10_encode(d.form, d.values, again), bytes.size());
      EXPECT_EQ(hex_of(again, bytes.size()), hex);
   }
}

TEST(Apple10Isa, DecodeRejectsUnknownAndTruncated)
{
   const uint8_t junk[16] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                             0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
   agx_apple10_decoded d = {};
   EXPECT_FALSE(agx_apple10_decode(junk, sizeof(junk), -1, &d));
   EXPECT_GT(d.nr_unknown, 0u);

   int f = form_id("iadd");
   ASSERT_GE(f, 0);
   const agx_apple10_form &form = agx_apple10_forms[f];
   EXPECT_FALSE(agx_apple10_decode(form.base, form.length - 1, form.length, &d));
}

TEST(Apple10Packer, SyncTokensFromForms)
{
   struct vec {
      agx_apple9_vir_instr I;
      const char *hex;
   };
   agx_apple9_vir_instr block_wait =
      mk_a10(AGX_APPLE9_VIR_TILE_FENCE, a9_dst_none(), {}, 0x300);
   block_wait.u.fence.block_store = true;
   const vec vectors[] = {
      {mk_a10(AGX_APPLE9_VIR_DEVICE_FENCE, a9_dst_none(), {},
              AGX_APPLE9_FENCE_DEVICE_ACQUIRE), "0f1a00060000"},
      {mk_a10(AGX_APPLE9_VIR_DEVICE_FENCE, a9_dst_none(), {},
              AGX_APPLE9_FENCE_DEVICE), "0f2b00060000"},
      {mk_a10(AGX_APPLE9_VIR_DEVICE_FENCE, a9_dst_none(), {},
              AGX_APPLE9_FENCE_TEXTURE),
       "872600060004871e000600000f2b00060000"},
      {mk_a10(AGX_APPLE9_VIR_DEVICE_FENCE, a9_dst_none(), {},
              AGX_APPLE9_FENCE_TEX_INVALIDATE), "871e00060000"},
      {mk_a10(AGX_APPLE9_VIR_WORKGROUP_BARRIER, a9_dst_none(), {}),
       "0f6900060000275100060000"},
      {mk_a10(AGX_APPLE9_VIR_TILE_ACCESS, a9_dst_none(), {}, 0x600), "073000050000"},
      {mk_a10(AGX_APPLE9_VIR_TILE_ACCESS, a9_dst_none(), {}, 0x800), "e74700050000"},
      {mk_a10(AGX_APPLE9_VIR_TILE_ACCESS, a9_dst_none(), {}, 1), "0f0000050000"},
      {mk_a10(AGX_APPLE9_VIR_TILE_FENCE, a9_dst_none(), {}, 0x200), "e71700040000"},
      {mk_a10(AGX_APPLE9_VIR_TILE_FENCE, a9_dst_none(), {}, 1), "0f0000040000"},
      {block_wait, "0f0000260000"},
   };
   for (const vec &v : vectors)
      EXPECT_EQ(pack_a10(v.I), v.hex);
}

TEST(Apple10Packer, RtAndUniformWritesFromForms)
{
   agx_apple9_vir_instr step =
      mk_a10(AGX_APPLE9_VIR_RT_STEP_READ, a9_dst_gpr(2, 1), {gpr(5)});
   step.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_2;

   agx_apple9_vir_instr rt_rd_unif =
      mk_a10(AGX_APPLE9_VIR_RT_READ, a9_dst_gpr(5, 1), {gpr(12)});
   rt_rd_unif.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_2;
   rt_rd_unif.u.rt.gb = 0x02;
   rt_rd_unif.u.rt.sp = 2;
   rt_rd_unif.u.rt.off = 0x33;
   rt_rd_unif.u.rt.count = 1;
   rt_rd_unif.u.rt.s_unif = 19;
   rt_rd_unif.u.rt.b4_flags = 0x22;
   rt_rd_unif.u.rt.flags = AGX_APPLE10_RT_FLAG_S_UNIF | AGX_APPLE10_RT_FLAG_X_EN |
                           AGX_APPLE10_RT_FLAG_WAIT_SLOT7;

   agx_apple9_vir_instr rt_rd_gpr =
      mk_a10(AGX_APPLE9_VIR_RT_READ, a9_dst_gpr(8, 2), {gpr(3), gpr(14)});
   rt_rd_gpr.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_4;
   rt_rd_gpr.u.rt.gb = 0x02;
   rt_rd_gpr.u.rt.sp = 3;
   rt_rd_gpr.u.rt.off = 0x04;
   rt_rd_gpr.u.rt.count = 2;
   rt_rd_gpr.u.rt.b4_flags = 0x22;
   rt_rd_gpr.u.rt.flags = AGX_APPLE10_RT_FLAG_X_EN | AGX_APPLE10_RT_FLAG_SP3_HDR64 |
                          AGX_APPLE10_RT_FLAG_WAIT_SLOT7;
   rt_rd_gpr.u.rt.ext_le = 0x1234;

   a9_src wr_unif_srcs[5] = {gpr(4), gpr(5), gpr(6), gpr(7), gpr(11)};
   agx_apple9_vir_instr rt_wr_unif = mk_a10(AGX_APPLE9_VIR_RT_WRITE, a9_dst_none(), {});
   rt_wr_unif.nr_srcs = 5;
   rt_wr_unif.ext_srcs = wr_unif_srcs;
   rt_wr_unif.u.rt.gb = 0x02;
   rt_wr_unif.u.rt.sp = 2;
   rt_wr_unif.u.rt.off = 0x24;
   rt_wr_unif.u.rt.count = 4;
   rt_wr_unif.u.rt.s_unif = 19;
   rt_wr_unif.u.rt.b4_flags = 0x22;
   rt_wr_unif.u.rt.flags = AGX_APPLE10_RT_FLAG_S_UNIF | AGX_APPLE10_RT_FLAG_X_EN;

   a9_src wr_cfg_srcs[5] = {gpr(6), gpr(7), gpr(8), gpr(9), gpr(0)};
   agx_apple9_vir_instr rt_wr_cfg = mk_a10(AGX_APPLE9_VIR_RT_WRITE, a9_dst_none(), {});
   rt_wr_cfg.nr_srcs = 5;
   rt_wr_cfg.ext_srcs = wr_cfg_srcs;
   rt_wr_cfg.u.rt.gb = 0x22;
   rt_wr_cfg.u.rt.sp = 0;
   rt_wr_cfg.u.rt.off = 48;
   rt_wr_cfg.u.rt.count = 4;
   rt_wr_cfg.u.rt.s_unif = 46;
   rt_wr_cfg.u.rt.b4_flags = 0x22;
   rt_wr_cfg.u.rt.b5_flags = 0x04;
   rt_wr_cfg.u.rt.flags = AGX_APPLE10_RT_FLAG_S_UNIF | AGX_APPLE10_RT_FLAG_B12_02;

   a9_src wr_gpr3_srcs[5] = {gpr(9), gpr(10), gpr(11), gpr(15), gpr(22)};
   agx_apple9_vir_instr rt_wr_gpr3 = mk_a10(AGX_APPLE9_VIR_RT_WRITE, a9_dst_none(), {});
   rt_wr_gpr3.nr_srcs = 5;
   rt_wr_gpr3.ext_srcs = wr_gpr3_srcs;
   rt_wr_gpr3.u.rt.gb = 0x02;
   rt_wr_gpr3.u.rt.sp = 2;
   rt_wr_gpr3.u.rt.off = 0x40;
   rt_wr_gpr3.u.rt.count = 3;
   rt_wr_gpr3.u.rt.b4_flags = 0xa6;
   rt_wr_gpr3.u.rt.b5_flags = 0x08;
   rt_wr_gpr3.u.rt.flags = AGX_APPLE10_RT_FLAG_B10_6 | AGX_APPLE10_RT_FLAG_B13_04;

   agx_apple9_vir_instr vote_ae =
      mk_a10(AGX_APPLE9_VIR_RT_VOTE_AE, a9_dst_none(), {gpr(18), gpr(19)},
             (0xa0u << 8) | 46u);

   struct vec {
      agx_apple9_vir_instr I;
      const char *hex;
      const char *form;
   };
   const vec vectors[] = {
      {mk_a10(AGX_APPLE9_VIR_RT_SYNC, a9_dst_none(), {}, 0x5a), "175a00060000", "sync06"},
      {mk_a10(AGX_APPLE9_VIR_RT_VOTE_AF, a9_dst_none(), {}), "2704090032c0af02", "rt_vote_af"},
      {vote_ae, "27042901a2c1ae020196220000a0", "rt_vote_ae"},
      {rt_rd_unif, "3f0001063261a8123238000301840000", "rt_read"},
      {rt_rd_gpr, "af00010222c3a842024ca81001843412", "rt_read"},
      {rt_wr_unif, "270001063260a9122248a2420184", "rt_write"},
      {rt_wr_cfg, "270001a232c4a95a300002400284", "rt_write"},
      {rt_wr_gpr3, "b7000106a6c8a9024008e8430104", "rt_write"},
      {mk_a10(AGX_APPLE9_VIR_RT_PUB, a9_dst_none(), {gpr(5)}, 0x200),
       "2700211282a0a8020000030001840100", "rt_pub_wide"},
      {mk_a10(AGX_APPLE9_VIR_RT_PUB, a9_dst_none(), {gpr(5)}, 0x103), "3b8a2104", "a9_mov4"},
      {mk_a10(AGX_APPLE9_VIR_RT_PUB, a9_dst_none(), {gpr(5)}, 0x003), "3b0a2904", "a9_mov4"},
      {step, "0700010802a1880a0070000001040000", "rt_step_read"},
      {mk_a10(AGX_APPLE9_VIR_STORE_UNIFORM, a9_dst_none(), {gpr(5, true)}, 0x13),
       "3b0a4904", "a9_mov4"},
      {mk_a10(AGX_APPLE9_VIR_STORE_UNIFORM, a9_dst_none(), {gpr(5)}, 0x02),
       "2b0a0104", "a9_mov4"},
   };
   for (const vec &v : vectors) {
      std::string hex = pack_a10(v.I);
      EXPECT_EQ(hex, v.hex);
      std::vector<uint8_t> bytes;
      decode_hex(hex, bytes);
      agx_apple10_decoded d = {};
      ASSERT_TRUE(agx_apple10_decode(bytes.data(), bytes.size(), bytes.size(), &d))
         << hex;
      EXPECT_STREQ(agx_apple10_forms[d.form].name, v.form);
      uint8_t again[32] = {};
      ASSERT_EQ(agx_apple10_encode(d.form, d.values, again), bytes.size());
      EXPECT_EQ(hex_of(again, bytes.size()), hex);
   }
}

TEST(Apple10Packer, UniformSourcesAndImadHalfC)
{
   auto check_ok = [](const agx_apple9_vir_instr &I, const char *want_form) {
      agx_apple9_packed_instruction p = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&I, AGX_ARCH_APPLE10, &p, &reason))
         << (reason ?: "");
      agx_apple10_decoded d = {};
      ASSERT_TRUE(agx_apple10_decode(p.bytes, p.length, p.length, &d));
      EXPECT_STREQ(agx_apple10_forms[d.form].name, want_form);
   };
   auto check_reject = [](const agx_apple9_vir_instr &I) {
      agx_apple9_packed_instruction p = {};
      const char *reason = nullptr;
      EXPECT_FALSE(agx_apple10_pack(&I, &p, &reason));
   };

   check_ok(mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(0, 1), {a9_uni(6), gpr(2)}), "iadd");
   check_ok(mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(0, 1), {gpr(2), a9_uni(6)}), "iadd");
   check_ok(mk_a10(AGX_APPLE9_VIR_ISUB, a9_dst_gpr(0, 1), {a9_uni(6), gpr(2)}), "isub");
   check_ok(mk_a10(AGX_APPLE9_VIR_ISUB, a9_dst_gpr(0, 1), {gpr(2), a9_uni(6)}), "isub");
   check_ok(mk_a10(AGX_APPLE9_VIR_IMAD, a9_dst_gpr(0, 1), {a9_uni(6), gpr(2), gpr(3)}), "imad");
   check_ok(mk_a10(AGX_APPLE9_VIR_IMAD, a9_dst_gpr(0, 1), {gpr(2), a9_uni(6), gpr(3)}), "imad");
   check_ok(mk_a10(AGX_APPLE9_VIR_IMAD, a9_dst_gpr(0, 1), {gpr(2), gpr(3), a9_uni(6)}), "imad");
   check_ok(mk_a10(AGX_APPLE9_VIR_IMUL_WIDE, a9_dst_gpr(0, 2), {gpr(2), a9_uni(6)}, 1), "imul_wide");
   check_ok(mk_a10(AGX_APPLE9_VIR_ISHL, a9_dst_gpr(0, 1), {a9_uni(6), gpr(2)}), "ishl");
   check_ok(mk_a10(AGX_APPLE9_VIR_ISHL, a9_dst_gpr(0, 1), {gpr(2), a9_uni(6)}), "ishl");
   check_ok(mk_a10(AGX_APPLE9_VIR_USHR, a9_dst_gpr(0, 1), {a9_uni(6), gpr(2)}), "ushr");
   check_ok(mk_a10(AGX_APPLE9_VIR_USHR, a9_dst_gpr(0, 1), {gpr(2), a9_uni(6)}), "ushr");
   check_ok(mk_a10(AGX_APPLE9_VIR_ISHR, a9_dst_gpr(0, 1), {a9_uni(6), gpr(2)}), "ishr");
   check_ok(mk_a10(AGX_APPLE9_VIR_ISHR, a9_dst_gpr(0, 1), {gpr(2), a9_uni(6)}), "ishr");
   check_ok(mk_a10(AGX_APPLE9_VIR_IAND, a9_dst_gpr(0, 1), {a9_uni(6), gpr(2)}), "logic");
   check_ok(mk_a10(AGX_APPLE9_VIR_IXOR, a9_dst_gpr(0, 1), {gpr(2), a9_uni(6)}), "logic");

   /* fadd_native / fmul_native with abs + verified uniform slot. */
   struct a9_src g2_abs = gpr(2);
   g2_abs.abs = true;
   check_ok(mk_a10(AGX_APPLE9_VIR_FADD, a9_dst_gpr(0, 1), {a9_uni(6), g2_abs}), "fadd_native");
   check_ok(mk_a10(AGX_APPLE9_VIR_FADD, a9_dst_gpr(0, 1), {g2_abs, a9_uni(6)}), "fadd_native");
   check_ok(mk_a10(AGX_APPLE9_VIR_FMUL, a9_dst_gpr(0, 1), {g2_abs, a9_uni(6)}), "fmul_native");

   /* IMAD 16-bit half c (GPR high half + uniform high half). */
   struct a9_src g3_hi = gpr(3);
   g3_hi.half = true;
   g3_hi.hi = true;
   check_ok(mk_a10(AGX_APPLE9_VIR_IMAD, a9_dst_gpr(0, 1), {gpr(1), gpr(2), g3_hi}), "imad");
   struct a9_src u6_hi = a9_uni(6);
   u6_hi.half = true;
   u6_hi.hi = true;
   check_ok(mk_a10(AGX_APPLE9_VIR_IMAD, a9_dst_gpr(0, 1), {gpr(1), gpr(2), u6_hi}), "imad");

   /* FMUL_PROJECT and HADD/HMUL decode cleanly with validation enabled. */
   check_ok(mk_a10(AGX_APPLE9_VIR_FMUL_PROJECT, a9_dst_gpr(0, 1), {gpr(2), gpr(0)}, 1),
            "a9_fmul_project8");
   check_ok(mk_a10(AGX_APPLE9_VIR_HADD, a9_dst_gpr(0, 1), {gpr(1), gpr(2)}), "a9_hadd6");
   check_ok(mk_a10(AGX_APPLE9_VIR_HMUL, a9_dst_gpr(0, 1), {gpr(1), gpr(2)}), "a9_hmul6");

   /* Reject unverified/illegal uniform combinations. */
   check_reject(mk_a10(AGX_APPLE9_VIR_IMUL_WIDE, a9_dst_gpr(0, 2), {a9_uni(6), gpr(2)}, 0));
   check_reject(mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(0, 1), {a9_uni(6), a9_uni(7)}));
   check_reject(mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(0, 1), {a9_uni(128), gpr(2)}));
   check_reject(mk_a10(AGX_APPLE9_VIR_FMUL, a9_dst_gpr(0, 1), {a9_uni(6), g2_abs}));
}

TEST(Apple10Packer, CompactMemoryVaryStoreWait5AndShortUniform)
{
   /* VARY_STORE wait slot 5 must encode in bit 63 (WAIT8), not bit 15. */
   agx_apple9_vir_instr vs =
      mk_a10(AGX_APPLE9_VIR_VARY_STORE, a9_dst_none(), {a9_pub(5)}, 7);
   vs.wait_mask = BITFIELD_BIT(5);
   agx_apple9_packed_instruction packed = {};
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&vs, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   ASSERT_EQ(packed.length, 8u);
   EXPECT_EQ(get_bit(packed.bytes, 15), 0u);
   EXPECT_EQ(get_bit(packed.bytes, 63), 1u);
   agx_apple10_decoded d = {};
   ASSERT_TRUE(agx_apple10_decode(packed.bytes, packed.length, packed.length, &d));
   EXPECT_STREQ(agx_apple10_forms[d.form].name, "vary_store");
   EXPECT_EQ(decoded_field(d, "wait"), BITFIELD_BIT(5));
   EXPECT_EQ(decoded_field(d, "slot"), 7u);
   EXPECT_EQ(decoded_field(d, "pub"), 5u);

   /* IOR_UNIFORM uses 4B a9_mov4_uniform for u64..u127 into r0..r63, and
    * 8B mov_uniform for dst >= 64 or multi-slot wait masks. */
   agx_apple9_vir_instr uhi =
      mk_a10(AGX_APPLE9_VIR_IOR_UNIFORM, a9_dst_gpr(10, 1), {}, 96);
   uhi.wait_mask = BITFIELD_BIT(2);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&uhi, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   ASSERT_EQ(packed.length, 4u);
   ASSERT_TRUE(agx_apple10_decode(packed.bytes, packed.length, packed.length, &d));
   EXPECT_STREQ(agx_apple10_forms[d.form].name, "a9_mov4_uniform");
   EXPECT_EQ(decoded_field(d, "dst"), 10u);
   EXPECT_EQ(decoded_field(d, "src"), 96u);
   EXPECT_EQ(decoded_field(d, "wait"), 3u);

   uhi.dst = a9_dst_gpr(70, 1);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&uhi, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   ASSERT_EQ(packed.length, 8u);
   ASSERT_TRUE(agx_apple10_decode(packed.bytes, packed.length, packed.length, &d));
   EXPECT_STREQ(agx_apple10_forms[d.form].name, "mov_uniform");

   /* Compact 8B / 10B zero-offset memory forms gated by AGX_APPLE10_COMPACT_MEM. */
   const char *saved = getenv("AGX_APPLE10_COMPACT_MEM");
   std::string saved_str = saved ? saved : "";
   auto restore_env = [&]() {
      if (saved)
         setenv("AGX_APPLE10_COMPACT_MEM", saved_str.c_str(), 1);
      else
         unsetenv("AGX_APPLE10_COMPACT_MEM");
   };

   /* 32-bit zero-offset device store -> 8B mem_store8 matching Metal alu1/add_rr. */
   agx_apple9_vir_instr st32 =
      mk_a10(AGX_APPLE9_VIR_DEVICE_STORE, a9_dst_none(),
             {gpr(0, true), gpr(1, true)}, 0);
   st32.u.mem.bits = 32;
   st32.u.mem.components = 1;
   st32.u.mem.index_shift = 2;

   /* 16-bit zero-offset device store (scale=4 needs bit 71) -> 10B mem_store10
    * matching Metal alu1/add16. */
   agx_apple9_vir_instr st16 =
      mk_a10(AGX_APPLE9_VIR_DEVICE_STORE, a9_dst_none(),
             {gpr(1, true), gpr(0, true)}, 0);
   st16.u.mem.bits = 16;
   st16.u.mem.components = 1;
   st16.u.mem.index_shift = 1;

   /* 32-bit zero-offset device load -> 8B mem_load8 (with mode=all). */
   agx_apple9_vir_instr ld32 =
      mk_a10(AGX_APPLE9_VIR_DEVICE_LOAD, a9_dst_gpr(0, 1), {gpr(1, false)}, 2);
   ld32.u.mem.bits = 32;
   ld32.u.mem.components = 1;
   ld32.u.mem.index_shift = 2;
   ld32.u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
   ld32.producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_2;

   unsetenv("AGX_APPLE10_COMPACT_MEM");
   EXPECT_EQ(pack_a10(st32), "0f00030201061040");
   EXPECT_EQ(pack_a10(ld32).size(), 16u); /* compact forms by default */

   setenv("AGX_APPLE10_COMPACT_MEM", "store", 1);
   EXPECT_EQ(pack_a10(st32), "0f00030201061040");
   EXPECT_EQ(pack_a10(st16), "17000300010610808000");
   EXPECT_EQ(pack_a10(ld32).size(), 28u); /* 14B load under mode=store */

   setenv("AGX_APPLE10_COMPACT_MEM", "all", 1);
   EXPECT_EQ(pack_a10(ld32).size(), 16u); /* 8B mem_load8 under mode=all */
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&ld32, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   ASSERT_TRUE(agx_apple10_decode(packed.bytes, packed.length, packed.length, &d));
   EXPECT_STREQ(agx_apple10_forms[d.form].name, "mem_load8");
   EXPECT_EQ(decoded_field(d, "slot"), 1u);

   /* Nonzero offset always uses 14B form. */
   st32.u.mem.offset = 4;
   EXPECT_EQ(pack_a10(st32).size(), 28u);

   restore_env();
}

TEST(Apple10Packer, RegisterCacheHints)
{
   auto check_fields = [](const agx_apple9_vir_instr &I, const char *want_form,
                          std::initializer_list<std::pair<const char *, uint32_t>> expected) {
      agx_apple9_packed_instruction p = {};
      ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&I, AGX_ARCH_APPLE10,
                                                       &p, nullptr));
      agx_apple10_decoded d = {};
      ASSERT_TRUE(agx_apple10_decode(p.bytes, p.length, p.length, &d));
      EXPECT_STREQ(agx_apple10_forms[d.form].name, want_form);
      for (const auto &kv : expected)
         EXPECT_EQ(decoded_field(d, kv.first), kv.second) << want_form << "." << kv.first;
   };

   /* IADD: dst_cache (35), a_cache (84), b_cache (15), mutually exclusive with *_rel. */
   agx_apple9_vir_instr add =
      mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(2, 1),
             {gpr(1, false, true), gpr(3, false, true)});
   add.dst.cache = 1u;
   check_fields(add, "iadd", {{"dst_cache", 1}, {"a_cache", 1}, {"b_cache", 1},
                              {"a_rel", 0}, {"b_rel", 0}});

   /* Kill overrides cache on each source independently. */
   add.srcs[0] = gpr(1, true, true);
   check_fields(add, "iadd", {{"dst_cache", 1}, {"a_cache", 0}, {"b_cache", 1},
                              {"a_rel", 1}, {"b_rel", 0}});

   /* FRCP & I2F: dst_cache (35) + src_cache (15). */
   agx_apple9_vir_instr rcp =
      mk_a10(AGX_APPLE9_VIR_FRCP, a9_dst_gpr(4, 1), {gpr(2, false, true)});
   rcp.dst.cache = 1u;
   check_fields(rcp, "frcp", {{"dst_cache", 1}, {"src_cache", 1}, {"src_rel", 0}});

   agx_apple9_vir_instr i2f =
      mk_a10(AGX_APPLE9_VIR_I2F32, a9_dst_gpr(4, 1), {gpr(2, false, true)});
   i2f.dst.cache = 1u;
   check_fields(i2f, "i2f", {{"dst_cache", 1}, {"src_cache", 1}, {"src_rel", 0}});

   /* ITER, FADD_NATIVE, FMUL_NATIVE: dst_cache (35). */
   agx_apple9_vir_instr it =
      mk_a10(AGX_APPLE9_VIR_ITER, a9_dst_gpr(1, 1), {}, 2);
   it.dst.cache = 1u;
   check_fields(it, "iter", {{"dst_cache", 1}});

   a9_src g2_abs = gpr(2);
   g2_abs.abs = true;
   agx_apple9_vir_instr fadd =
      mk_a10(AGX_APPLE9_VIR_FADD, a9_dst_gpr(1, 1), {g2_abs, gpr(3)});
   fadd.dst.cache = 1u;
   check_fields(fadd, "fadd_native", {{"dst_cache", 1}});

   agx_apple9_vir_instr fmul =
      mk_a10(AGX_APPLE9_VIR_FMUL, a9_dst_gpr(1, 1), {g2_abs, gpr(3)});
   fmul.dst.cache = 1u;
   check_fields(fmul, "fmul_native", {{"dst_cache", 1}});

   /* AGX_APPLE10_RCACHE=0 suppresses all Apple10 cache hint bits for A/B testing. */
   const char *saved = getenv("AGX_APPLE10_RCACHE");
   std::string saved_str = saved ? saved : "";
   setenv("AGX_APPLE10_RCACHE", "0", 1);
   check_fields(add, "iadd", {{"dst_cache", 0}, {"a_cache", 0}, {"b_cache", 0}});
   check_fields(rcp, "frcp", {{"dst_cache", 0}, {"src_cache", 0}});
   check_fields(i2f, "i2f", {{"dst_cache", 0}, {"src_cache", 0}});
   check_fields(it, "iter", {{"dst_cache", 0}});
   if (saved)
      setenv("AGX_APPLE10_RCACHE", saved_str.c_str(), 1);
   else
      unsetenv("AGX_APPLE10_RCACHE");
}

TEST(Apple10Compiler, UniformCommuteModifiersAndIntPreambleConstants)
{
   /* 1. VIR optimizer commutes FMUL / IMUL_WIDE to place uniform in slot 1 and
    * preserves half/sext/abs/neg modifiers on Apple10 uniform sources. */
   {
      struct agx_apple9_vir_program p;
      agx_apple9_vir_init(&p);
      p.arch = AGX_ARCH_APPLE10;
      struct agx_apple9_block *b0 = agx_apple9_block_create(&p);
      agx_apple9_block_begin(&p, b0);

      uint32_t u = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IOR_UNIFORM, NULL, 0, 10);
      uint32_t g = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_GET_SR, NULL, 0, 0x50);

      /* uniform * abs(g) -> commuted to abs(g) * uniform */
      uint32_t fm_srcs[2] = {u, g};
      uint32_t fm_v = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_FMUL, fm_srcs, 2, 0);
      struct agx_apple9_vir_instr *fm = agx_apple9_block_last_instr(p.current_block);
      fm->srcs[1].abs = true;

      /* iadd with half+hi+sext uniform source */
      uint32_t add_srcs[2] = {u, g};
      uint32_t add_v = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IADD, add_srcs, 2, 0);
      struct agx_apple9_vir_instr *add = agx_apple9_block_last_instr(p.current_block);
      add->srcs[0].half = true;
      add->srcs[0].hi = true;
      add->srcs[0].sext = true;

      /* Keep both live via ABI_RETURN. */
      uint32_t ret_srcs[2] = {fm_v, add_v};
      agx_apple9_vir_emit_side_effect(&p, AGX_APPLE9_VIR_ABI_RETURN, ret_srcs, 2, 0);

      ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, NULL));
      EXPECT_EQ(fm->srcs[0].kind, A9_LOC_SSA);
      EXPECT_TRUE(fm->srcs[0].abs);
      EXPECT_EQ(fm->srcs[1].kind, A9_LOC_UNIFORM);
      EXPECT_EQ(fm->srcs[1].value, 10u);

      EXPECT_EQ(add->srcs[0].kind, A9_LOC_UNIFORM);
      EXPECT_EQ(add->srcs[0].value, 10u);
      EXPECT_TRUE(add->srcs[0].half);
      EXPECT_TRUE(add->srcs[0].hi);
      EXPECT_TRUE(add->srcs[0].sext);
      agx_apple9_vir_finish(&p);
   }

   /* 2. Large 32-bit integer constants in a loop promote into the Apple10
    * preamble and inline directly as uniform operands of iadd/logic. */
   {
      nir_builder b = apple10_compute_builder("a10_int_const_preamble");
      b.shader->info.num_ssbos = 2;
      b.shader->info.num_ubos = 1;
      nir_def *u0 = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                 .align_mul = 4, .range = 4);
      nir_def *u1 = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 4),
                                 .align_mul = 4, .range = 4);
      nir_def *ubo_bias = nir_iadd(&b, nir_imul(&b, u0, u1), nir_imm_int(&b, 7));
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_imul_imm(&b, gid, 4);
      nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), off, .align_mul = 4);
      nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, acc, nir_iadd(&b, x, ubo_bias), 1);
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iv);
         nir_push_if(&b, nir_uge(&b, i, x));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_def *a = nir_load_var(&b, acc);
         nir_def *c0 = nir_imm_int(&b, 0x12345678u);
         nir_def *c1 = nir_imm_int(&b, 0x9e3779b9u);
         nir_def *c2 = nir_imm_int(&b, 0x85ebca6bu);
         nir_def *c3 = nir_imm_int(&b, 0xc2b2ae35u);
         a = nir_iadd(&b, a, c0);
         a = nir_ixor(&b, a, c1);
         a = nir_iand(&b, a, c2);
         a = nir_ior(&b, a, c3);
         a = nir_ishl(&b, c1, nir_iand_imm(&b, a, 31));
         nir_store_var(&b, acc, a, 1);
         nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, NULL);
      nir_store_ssbo(&b, nir_load_var(&b, acc), nir_imm_int(&b, 1), off, .align_mul = 4);

      agx_shader_part compiled = {};
      agx_apple9_compute_profile profile = {};
      const char *reason = nullptr;
      ASSERT_TRUE(agx_compile_apple9_tiny_arch(b.shader, AGX_ARCH_APPLE10,
                                               &compiled, &profile, &reason))
         << (reason ?: "");
      EXPECT_GT(compiled.info.main_size, 0u);
      EXPECT_GT(compiled.info.apple9_preamble_size, 0u);

      /* Walk the main shader stream and confirm promoted constants inlined as
       * uniform operands on iadd/logic rather than materializing a9_imm8. */
      const uint8_t *code = static_cast<const uint8_t *>(compiled.binary);
      unsigned uni_alu_ops = 0, imm8_ops = 0;
      unsigned pos = 0;
      while (pos < compiled.info.main_size) {
         agx_apple10_decoded d = {};
         ASSERT_TRUE(agx_apple10_decode(code + pos,
                                        compiled.info.main_size - pos, -1, &d));
         const char *nm = agx_apple10_forms[d.form].name;
         if (!strcmp(nm, "a9_imm8"))
            imm8_ops++;
         else if (!strcmp(nm, "iadd") &&
                  (decoded_field(d, "a_lit") == 1u ||
                   (decoded_field(d, "b_lit") == 1u && decoded_field(d, "b_rel") == 0u)))
            uni_alu_ops++;
         else if (!strcmp(nm, "logic") &&
                  (decoded_field(d, "a_uniform") == 1u ||
                   decoded_field(d, "b_lit") == 1u))
            uni_alu_ops++;
         pos += d.length;
         if (!strcmp(nm, "stop"))
            break;
      }
      EXPECT_GE(uni_alu_ops, 4u);
      EXPECT_EQ(imm8_ops, 0u);
      free(compiled.binary);
      ralloc_free(b.shader);
   }
}

/* Apple10 hardware slot 6 as the seventh scoreboard slot: memory producers
 * encode it in their 3-bit slot field, memory consumers as wait code 7 and
 * WAIT8 ALU consumers as mask bit 6 (instruction bit 22). Apple9 layouts and
 * the 4-byte forms do not name it. */
TEST(Apple10Packer, SeventhScoreboardSlot)
{
   agx_apple9_packed_instruction packed = {};
   struct agx_apple10_decoded d = {};
   auto decoded_value = [&](const char *name) {
      int idx = agx_apple10_field_index(d.form, name);
      EXPECT_GE(idx, 0) << name;
      return idx >= 0 ? d.values[idx] : ~0u;
   };

   for (const char *mode : {"off", "all"}) {
      scoped_env mem("AGX_APPLE10_COMPACT_MEM", mode);
      agx_apple9_vir_instr ld =
         mk_a10(AGX_APPLE9_VIR_DEVICE_LOAD, a9_dst_gpr(5, 1), {gpr(3, false)}, 1);
      ld.u.mem.bits = 32;
      ld.u.mem.components = 1;
      ld.u.mem.index_shift = 2;
      ld.u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
      ld.producer_scoreboard_slot = AGX_APPLE10_SCOREBOARD_SLOT_7;
      ld.wait_mask = 0x40;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&ld, AGX_ARCH_APPLE10,
                                                       &packed, nullptr))
         << mode;
      ASSERT_TRUE(agx_apple10_decode(packed.bytes, packed.length, packed.length, &d));
      EXPECT_EQ(decoded_value("slot"), 6u) << mode;
      EXPECT_EQ(decoded_value("wait"), 7u) << mode;

      ld.wait_mask = 0x80;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction_arch(&ld, AGX_ARCH_APPLE10,
                                                        &packed, nullptr));
   }

   agx_apple9_vir_instr add =
      mk_a10(AGX_APPLE9_VIR_IADD, a9_dst_gpr(1, 1), {gpr(2), gpr(3)});
   add.wait_mask = 0x41;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction_arch(&add, AGX_ARCH_APPLE10,
                                                    &packed, nullptr));
   EXPECT_EQ(get_bit(packed.bytes, 10), 1u);
   EXPECT_EQ(get_bit(packed.bytes, 22), 1u);
   EXPECT_EQ(get_bit(packed.bytes, 3), 1u);
   add.wait_mask = 0x80;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction_arch(&add, AGX_ARCH_APPLE10,
                                                     &packed, nullptr));
   add.wait_mask = 0x40;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction_arch(&add, AGX_ARCH_APPLE9,
                                                     &packed, nullptr));

   /* Uniform moves (4-byte wait code, 8-byte WAIT6 form) cannot name it. */
   agx_apple9_vir_instr uni = mk_a10(AGX_APPLE9_VIR_IOR_UNIFORM,
                                     a9_dst_gpr(4, 1), {}, 7);
   uni.wait_mask = 0x40;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction_arch(&uni, AGX_ARCH_APPLE10,
                                                     &packed, nullptr));
}
