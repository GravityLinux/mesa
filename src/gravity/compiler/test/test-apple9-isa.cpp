/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "test-apple9-helpers.h"
#include "agx_apple9_encoding.h"
#include "agx_compile_apple9.h"

#include <gtest/gtest.h>

#include <cstring>
#include <initializer_list>

static_assert(sizeof(struct a9_src) == 8, "a9_src must stay 8 bytes");
static_assert(sizeof(struct a9_dst) == 8, "a9_dst must stay 8 bytes");
#if UINTPTR_MAX == UINT64_MAX
static_assert(sizeof(union agx_apple9_vir_extra) == 16,
              "agx_apple9_vir_extra must stay 16 bytes");
static_assert(sizeof(struct agx_apple9_vir_instr) == 80,
              "agx_apple9_vir_instr must stay 80 bytes");
#else
static_assert(sizeof(union agx_apple9_vir_extra) <= 16,
              "agx_apple9_vir_extra must stay at most 16 bytes");
static_assert(sizeof(struct agx_apple9_vir_instr) <= 80,
              "agx_apple9_vir_instr must stay at most 80 bytes");
#endif

namespace {

static uint32_t fbits(float f)
{
   uint32_t u;
   memcpy(&u, &f, sizeof(u));
   return u;
}

static uint32_t get_bits(const uint8_t *b, unsigned start, unsigned width)
{
   uint32_t v = 0;
   for (unsigned i = 0; i < width; ++i)
      v |= (uint32_t)((b[(start + i) / 8] >> ((start + i) % 8)) & 1u) << i;
   return v;
}

static int64_t call_disp(const uint8_t bytes[10])
{
   uint64_t raw = 0;
   for (unsigned j = 0; j < 6; ++j)
      raw |= uint64_t(bytes[3 + j]) << (8 * j);
   return int64_t(raw << 16) >> 16;
}

static uint8_t sm(unsigned slot) { return agx_apple9_slot_mask(slot); }

static a9_src half_src(a9_src s, bool hi = false)
{
   s.half = 1;
   s.hi = hi;
   return s;
}

static a9_src sext_src(a9_src s) { s.sext = 1; return s; }

} /* anonymous namespace */

TEST(Apple9Isa, TaggedUnionAndOpcodeTableContract)
{
   const unsigned count = agx_apple9_vir_opcode_count();
   ASSERT_EQ(count, (unsigned)AGX_APPLE9_VIR_PUB_MOV + 1u);
   EXPECT_EQ(agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)count), nullptr);

   for (unsigned i = 0; i < count; ++i) {
      const auto op = (enum agx_apple9_vir_opcode)i;
      const auto *info = agx_apple9_vir_opcode_info(op);
      ASSERT_NE(info, nullptr) << "opcode " << i;
      EXPECT_NE(info->name, nullptr);
      EXPECT_EQ(info->half_src_hi_mask & ~info->half_src_mask, 0u) << info->name;
      EXPECT_EQ(info->half_src_sext_mask & ~info->half_src_mask, 0u) << info->name;
      if (info->inline_uniform_mask || info->inline_immediate_mask || info->half_src_mask) {
         const enum agx_apple9_vir_extra_kind expected =
            op == AGX_APPLE9_VIR_PREDICATE_COMPARE ? AGX_APPLE9_VIR_EXTRA_PRED
            : (op == AGX_APPLE9_VIR_DEVICE_STORE ||
               op == AGX_APPLE9_VIR_SHARED_STORE ||
               op == AGX_APPLE9_VIR_LOCAL_STORE) ? AGX_APPLE9_VIR_EXTRA_MEM
            : AGX_APPLE9_VIR_EXTRA_NONE;
         EXPECT_EQ(agx_apple9_vir_extra_kind(op), expected) << info->name;
      }
   }

   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_TEXTURE_SAMPLE), AGX_APPLE9_VIR_EXTRA_TEX);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_DEVICE_LOAD), AGX_APPLE9_VIR_EXTRA_MEM);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_JMP_EXEC_NONE), AGX_APPLE9_VIR_EXTRA_CF);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_STORE_UNIFORM), AGX_APPLE9_VIR_EXTRA_UNI);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_PUBLICATION_TUPLE), AGX_APPLE9_VIR_EXTRA_PUB);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_GET_SR), AGX_APPLE9_VIR_EXTRA_SR);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_TILE_FENCE), AGX_APPLE9_VIR_EXTRA_FENCE);
   EXPECT_EQ(agx_apple9_vir_extra_kind(AGX_APPLE9_VIR_IMM), AGX_APPLE9_VIR_EXTRA_NONE);

   EXPECT_TRUE(agx_apple9_vir_is_commutative(AGX_APPLE9_VIR_IAND));
   EXPECT_TRUE(agx_apple9_vir_is_commutative(AGX_APPLE9_VIR_IOR));
   EXPECT_TRUE(agx_apple9_vir_is_commutative(AGX_APPLE9_VIR_IXOR));
   EXPECT_FALSE(agx_apple9_vir_is_commutative(AGX_APPLE9_VIR_IANDN));

   /* Form-specific dependency/immediate helper parity. */
   auto pshort = a9_mk(AGX_APPLE9_VIR_PREDICATE_COMPARE, a9_dst_none());
   pshort.u.pred.form = AGX_APPLE9_PREDICATE_FORM_SHORT;
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&pshort), AGX_APPLE9_DEPENDENCY_INDEX_45_47);
   pshort.u.pred.form = AGX_APPLE9_PREDICATE_FORM_EXTENDED;
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&pshort), AGX_APPLE9_DEPENDENCY_INDEX_61_63);
   pshort.u.pred.form = AGX_APPLE9_PREDICATE_FORM_LOOP;
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&pshort), AGX_APPLE9_DEPENDENCY_INDEX_61_63);

   auto umov = a9_mk(AGX_APPLE9_VIR_IOR_UNIFORM, a9_dst_gpr(0, 1));
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&umov), AGX_APPLE9_DEPENDENCY_INDEX_29_31);
   EXPECT_FALSE(agx_apple9_instr_integer_immediates(&umov));
   umov.nr_srcs = 1;
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&umov), AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63);

   auto fma = a9_mk(AGX_APPLE9_VIR_FMA, a9_dst_ssa(0, 1),
                    {a9_neg(a9_ssa(0)), a9_ssa(1), a9_ssa(2)});
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&fma), AGX_APPLE9_DEPENDENCY_INDEX_61_63);
   fma.srcs[0].abs = 1;
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&fma), AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79);
   EXPECT_TRUE(agx_apple9_instr_wide_float_imm_slot(&fma, 2));
   EXPECT_FALSE(agx_apple9_instr_wide_float_imm_slot(&fma, 1));

   auto pub_ior = a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_ssa(0, 1));
   pub_ior.dst.is_pub = 1;
   EXPECT_FALSE(agx_apple9_instr_integer_immediates(&pub_ior));
   pub_ior.dst.is_pub = 0;
   EXPECT_TRUE(agx_apple9_instr_integer_immediates(&pub_ior));

   /* Folding ALU in-place to VIR_IMM must zero union u. */
   struct ScopedVir {
      agx_apple9_vir_program p;
      ScopedVir() { agx_apple9_vir_init(&p); }
      ~ScopedVir() { agx_apple9_vir_finish(&p); }
   } scoped;
   auto &p = scoped.p;
   uint32_t a = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, 7u);
   uint32_t b = agx_apple9_vir_emit(&p, AGX_APPLE9_VIR_IMM, nullptr, 0, 9u);
   uint32_t sum = a9_alu2(&p, AGX_APPLE9_VIR_IADD, a, b, 0);
   memset(&agx_apple9_block_last_instr(p.current_block)->u, 0xa5,
          sizeof(union agx_apple9_vir_extra));
   a9_test_set_output(&p, sum);
   ASSERT_TRUE(agx_apple9_optimize_vir_with_constants(&p, nullptr));
   const auto *def = agx_apple9_definition(&p, a9_test_output(&p));
   ASSERT_NE(def, nullptr);
   EXPECT_EQ(def->op, AGX_APPLE9_VIR_IMM);
   EXPECT_EQ(def->immediate, 16u);
   const union agx_apple9_vir_extra zero = {};
   EXPECT_EQ(memcmp(&def->u, &zero, sizeof(zero)), 0);
}

TEST(Apple9Isa, PackerLegalityRegisterFilesAndOrthogonalSelect)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   auto pack_ok = [&](const agx_apple9_vir_instr &ins) {
      return agx_apple9_pack_vir_instruction(&ins, &packed, &reason);
   };

   EXPECT_FALSE(pack_ok(a9_mk((agx_apple9_vir_opcode)agx_apple9_vir_opcode_count(), a9_dst_none())));
   EXPECT_FALSE(pack_ok(a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(0, 1),
                              {half_src(a9_uni(4)), a9_gpr(1)})));
   auto bad_pred = a9_mk(AGX_APPLE9_VIR_PREDICATE_COMPARE, a9_dst_none(), {a9_gpr(0), a9_gpr(1)});
   bad_pred.u.pred.form = 4u;
   EXPECT_FALSE(pack_ok(bad_pred));

   /* Unmeasured texture mode rejected: 2D-array bias + min_lod requires offset. */
   auto tex = a9_mk(AGX_APPLE9_VIR_TEXTURE_SAMPLE, a9_dst_gpr(4, 4),
                    {a9_pub(0), a9_pub(1), a9_pub(2), a9_pub(3)}, 1, 0, 1);
   tex.u.tex.form = AGX_APPLE9_TEX_FORM_LOD;
   tex.u.tex.dimension = 2;
   tex.u.tex.min_lod = true;
   EXPECT_FALSE(pack_ok(tex));
   tex.u.tex.has_offset = true;
   EXPECT_TRUE(pack_ok(tex)) << (reason ?: "");

   /* Register-file, multi-comp scalar, prod-slot, UINT32_MAX, and atomic guards. */
   EXPECT_FALSE(pack_ok(a9_mk(AGX_APPLE9_VIR_GET_SR, a9_dst_pub(0, 1), {}, 0x10, 0, 1)));
   EXPECT_TRUE(pack_ok(a9_mk(AGX_APPLE9_VIR_GET_SR, a9_dst_gpr(0, 1), {}, 0x10, 0, 1)));
   EXPECT_FALSE(pack_ok(a9_mk(AGX_APPLE9_VIR_PUB_MOV, a9_dst_gpr(0, 1), {a9_gpr(1)})));
   EXPECT_TRUE(pack_ok(a9_mk(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(0, 1), {a9_gpr(1)})));
   EXPECT_FALSE(pack_ok(a9_mk(AGX_APPLE9_VIR_VARY_STORE, a9_dst_none(), {a9_gpr(0)})));
   EXPECT_TRUE(pack_ok(a9_mk(AGX_APPLE9_VIR_VARY_STORE, a9_dst_none(), {a9_pub(0)})));
   EXPECT_FALSE(pack_ok(a9_mk(AGX_APPLE9_VIR_VARY_STORE, a9_dst_gpr(0, 1), {a9_pub(0)})));
   EXPECT_FALSE(pack_ok(a9_mk(AGX_APPLE9_VIR_FADD_IMM, a9_dst_gpr(95, 2), {a9_gpr(1)}, 0x3f800000u)));
   EXPECT_FALSE(pack_ok(a9_mk(AGX_APPLE9_VIR_HALT, a9_dst_none(), {}, 0, 0, 1)));
   EXPECT_FALSE(pack_ok(a9_mk(AGX_APPLE9_VIR_ENTRY_REG, a9_dst_gpr(UINT32_MAX, 1))));

   auto at = a9_mk(AGX_APPLE9_VIR_DEVICE_ATOMIC, a9_dst_gpr(2, 1), {a9_gpr(0), a9_gpr(1)});
   at.u.mem.bits = 32; at.u.mem.components = 1; at.u.mem.atomic_op = AGX_APPLE9_ATOMIC_ADD;
   EXPECT_FALSE(pack_ok(at));
   at.producer_scoreboard_slot = 6;
   EXPECT_TRUE(pack_ok(at));

   /* Orthogonal half_op vs dst.half on SELECT. */
   auto sel = a9_mk(AGX_APPLE9_VIR_SELECT, a9_dst_gpr(4, 1),
                    {a9_kill(a9_gpr(1)), a9_kill(a9_gpr(2)),
                     a9_kill(a9_gpr(3)), a9_kill(a9_gpr(5))}, AGX_APPLE9_SELECT_FLT);
   sel.half_op = true;
   ASSERT_TRUE(pack_ok(sel));
   EXPECT_EQ(packed.bytes[1] & 1u, 0u);
   EXPECT_EQ(packed.bytes[3] & 1u, 0u);
   EXPECT_EQ(packed.bytes[2] & 2u, 2u);
   sel.dst.half = 1;
   ASSERT_TRUE(pack_ok(sel));
   EXPECT_EQ(packed.bytes[2] & 2u, 0u);
   /* 32-bit compare with 16-bit select arms/dst is valid orthogonally. */
   sel.half_op = false;
   ASSERT_TRUE(pack_ok(sel)) << (reason ?: "");
   EXPECT_EQ(packed.bytes[1] & 1u, 1u);
   EXPECT_EQ(packed.bytes[3] & 1u, 1u);
   EXPECT_EQ(packed.bytes[2] & 2u, 0u);
   /* High-half destination without dst.half is always illegal. */
   sel.dst.half = 0;
   sel.dst.hi = 1;
   EXPECT_FALSE(pack_ok(sel));
}

TEST(Apple9Isa, FloatImmediateO1MatchesExactReference)
{
   auto ref_narrow = [](uint32_t bits, uint8_t *enc) -> bool {
      const uint32_t mag = bits & 0x7fffffffu;
      *enc = 0;
      for (unsigned e = 8; e < 16; ++e) {
         for (unsigned m = 0; m < 8; ++m) {
            float v = e == 8 ? (m / 8.0f) * 0.25f
                             : (1.0f + m / 8.0f) * (1u << (e - 8)) * 0.125f;
            if (fbits(v) == mag) {
               *enc = (uint8_t)((e << 4) | (m << 1) | 1u);
               return true;
            }
         }
      }
      return false;
   };
   auto ref_wide = [&](uint32_t bits, uint8_t *enc, bool *low) -> bool {
      *low = false;
      if (ref_narrow(bits, enc))
         return true;
      const uint32_t mag = bits & 0x7fffffffu;
      for (unsigned e = 9; e < 16; ++e) {
         for (unsigned m = 0; m < 16; m += 2) {
            float v = (1.0f + (m + 1) / 16.0f) * (1u << (e - 8)) * 0.125f;
            if (fbits(v) == mag) {
               *enc = (uint8_t)((e << 4) | m | 1u);
               *low = true;
               return true;
            }
         }
      }
      return false;
   };
   auto check = [&](uint32_t bits) {
      uint8_t gn = 0, en = 0, gw = 0, ew = 0;
      bool gl = false, el = false;
      EXPECT_EQ(agx_apple9_encode_float_immediate(bits, &gn), ref_narrow(bits, &en));
      EXPECT_EQ(gn, en);
      EXPECT_EQ(agx_apple9_encode_float_immediate_wide(bits, &gw, &gl),
                ref_wide(bits, &ew, &el));
      EXPECT_EQ(gw, ew);
      EXPECT_EQ(gl, el);
   };
   for (unsigned sgn : {0u, 0x80000000u}) {
      for (unsigned e = 121; e <= 133; ++e) {
         for (unsigned m = 0; m < 32; ++m) {
            uint32_t base = sgn | (e << 23) | (m << 18);
            check(base);
            if (base > sgn)
               check(base - 1);
            check(base + 1);
         }
      }
      for (uint32_t edge : {0x00000000u, 0x00000001u, 0x007fffffu, 0x00800000u,
                            0x3f800000u, 0x41f80000u, 0x42000000u, 0x7f7fffffu,
                            0x7f800000u, 0x7fc00000u, 0x7fffffffu})
         check(sgn | edge);
   }
}

TEST(Apple9Isa, GoldenAluMovesModifiersAndWideMul)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* Compact 4B MOV r->r, u->r, r->u, r->cr, 2B/4B/8B IMM, 10B high-bank, mov_imm16. */
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_gpr(1, 1), {a9_gpr(0), a9_gpr(0)}, 0, sm(6)),
                    {0x1b, 0x80, 0x01, 0xc0}, "mov4 r1,r0");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_IOR_UNIFORM, a9_dst_gpr(21, 1), {}, 17),
                    {0x5b, 0x22, 0x41, 0x08}, "mov4 r21,u17");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_IOR_UNIFORM, a9_dst_gpr(95, 1), {}, 240),
                    {0xfb, 0x61, 0x4f, 0x00, 0x82, 0x11, 0, 0, 0, 0}, "mov10 r95,u240");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_STORE_UNIFORM, a9_dst_none(), {a9_kill(a9_gpr(88))}, 16, sm(5)),
                    {0x0b, 0x30, 0x49, 0xb4}, "mov4 u16,r88");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_pub(16, 1), {a9_gpr(6), a9_gpr(6)}, 0, 0, 1),
                    {0x0b, 0x8c, 0x61, 0x04}, "mov4 cr16,r6");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_IMM, a9_dst_gpr(63, 1), {}, 0),
                    {0xfb, 0x00, 0xc0, 0x00}, "zero r63");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_IMM, a9_dst_gpr(95, 1), {}, 0xCAFE00FFu),
                    {0xfc, 0xff, 0x4a, 0xca, 0x02, 0x00, 0xf0, 0x07}, "imm32 r95");
   {
      auto imm2 = a9_mk(AGX_APPLE9_VIR_IMM, a9_dst_gpr(15, 1), {}, 0x7fu);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&imm2, &packed, &reason));
      EXPECT_EQ(packed.length, 2u);
   }

   /* 4B bitwise, 4B in-place FMA/HFMA, 6B FMA u255. */
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_IAND, a9_dst_gpr(2, 1), {a9_gpr(10), a9_gpr(8)}),
                    {0x2b, 0x95, 0x22, 0x91}, "iand4");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_gpr(9, 1), {a9_gpr(10), a9_gpr(8)}),
                    {0x9b, 0x95, 0x24, 0x91}, "ior4");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_IXOR, a9_dst_gpr(62, 1), {a9_kill(a9_gpr(63)), a9_kill(a9_gpr(62))}),
                    {0xeb, 0x7f, 0xfb, 0x7d}, "ixor4");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_FMA, a9_dst_gpr(5, 1), {a9_gpr(3), a9_gpr(4), a9_gpr(5)}),
                    {0x59, 0x87, 0x22, 0x89}, "fma4 acc");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_FMA, a9_dst_gpr(19, 1), {a9_gpr(2), a9_gpr(19), a9_gpr(18)}),
                    {0x39, 0x85, 0x63, 0xa4}, "fma4 mul");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_HFMA, a9_dst_gpr(2, 1), {a9_gpr(1), a9_gpr(3), a9_gpr(2)}),
                    {0x20, 0x82, 0x22, 0x86}, "hfma4");
   {
      auto f6 = a9_mk(AGX_APPLE9_VIR_FMA, a9_dst_gpr(10, 1),
                      {a9_kill(a9_gpr(20)), a9_uni(255), a9_kill(a9_gpr(30))});
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&f6, &packed, &reason));
      EXPECT_EQ(packed.length, 6u);
      EXPECT_EQ((packed.bytes[2] >> 4) & 1u, 1u);
      EXPECT_EQ((packed.bytes[4] >> 6) & 1u, 1u);
   }

   /* IADD lsl/sat, IANDN, EXTR, BFI, IMAX imm8, SELECT 4-uni/14B, IMUL_WIDE, PROJ, INTERP, PRED, SHIFT. */
   auto lsl = a9_mk(AGX_APPLE9_VIR_IADD, a9_dst_gpr(6, 1), {a9_gpr(0), a9_gpr(4)}, 1);
   a9_test_pack_one(lsl, {0x9f, 0x01, 0x54, 0x0c, 0x02, 0x00, 0x22, 0xec, 0x10, 0x05}, "iadd lsl1");
   lsl.immediate = 5;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&lsl, &packed, &reason));

   auto sat = a9_mk(AGX_APPLE9_VIR_IADD, a9_dst_gpr(1, 1), {sext_src(a9_gpr(2)), sext_src(a9_gpr(3))});
   sat.saturate = true;
   a9_test_pack_one(sat, {0x9f, 0x01, 0x54, 0x02, 0x02, 0x08, 0x1a, 0xec, 0x11, 0x0f}, "iadd.sat");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_IANDN, a9_dst_gpr(3, 1), {a9_kill(a9_gpr(3)), a9_kill(a9_gpr(5))}),
                    {0x3b, 0x07, 0x1e, 0x0b, 0x02, 0, 0, 0, 0, 0}, "iandn");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_EXTR, a9_dst_gpr(1, 1), {a9_gpr(4), a9_gpr(3), a9_imm(19)}),
                    {0x27, 0x01, 0x54, 0x02, 0x02, 0x10, 0x4e, 0x30, 0xf8, 0x10, 0x09, 0x00}, "extr");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_ISHL, a9_dst_gpr(7, 1), {a9_kill(a9_gpr(4))},
                          5u | (7u << AGX_APPLE9_SHIFT_WIDTH_SHIFT)),
                    {0x27, 0x00, 0x54, 0x0e, 0x02, 0x10, 0x14, 0x00, 0xf0, 0x11, 0x71, 0x00}, "bfi");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_IMAX, a9_dst_gpr(4, 1), {a9_gpr(0), a9_imm(0)}, 0, sm(6)),
                    {0x42, 0x81, 0x26, 0x80, 0x06, 0xc2}, "imax imm8");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_SELECT, a9_dst_gpr(40, 1),
                          {a9_uni(240), a9_uni(241), a9_uni(242), a9_uni(243)}, AGX_APPLE9_SELECT_ULT),
                    {0x82, 0x61, 0x9f, 0x63, 0xe2, 0x64, 0x85, 0x07, 0xe0, 0x66}, "sel 4-uni");
   auto sel14 = a9_mk(AGX_APPLE9_VIR_SELECT, a9_dst_gpr(0, 1),
                      {a9_abs(a9_kill(a9_gpr(0))), a9_imm(fbits(0.5f)),
                       a9_imm(fbits(1.0f)), a9_imm(fbits(0.0f))}, AGX_APPLE9_SELECT_FGT);
   sel14.select_float_immediates = true;
   a9_test_pack_one(sel14, {0x02, 0x01, 0x0b, 0xa1, 0x23, 0xb0, 0x02,
                            0x02, 0x20, 0x80, 0x00, 0x00, 0x01, 0x00}, "sel 14B");

   auto mul = a9_mk(AGX_APPLE9_VIR_IMUL_WIDE, a9_dst_gpr(2, 2), {a9_gpr(6), a9_imm(7)}, 0, sm(6));
   a9_test_pack_one(mul, {0x9f, 0x00, 0x56, 0x04, 0x02, 0x18, 0x1e, 0x00, 0x60, 0x20, 0x02, 0x00}, "imul imm7");
   auto mul_odd = a9_mk(AGX_APPLE9_VIR_IMUL_WIDE, a9_dst_gpr(93, 2),
                        {a9_kill(a9_gpr(64)), a9_kill(a9_gpr(80))}, 1);
   EXPECT_TRUE(agx_apple9_pack_vir_instruction(&mul_odd, &packed, &reason));
   mul_odd.dst = a9_dst_gpr(95, 2);
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&mul_odd, &packed, &reason));

   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_FMUL_PROJECT, a9_dst_gpr(92, 1), {a9_gpr(80), a9_gpr(85)}, 1),
                    {0xc9, 0xa1, 0x67, 0xab, 0x00, 0x01, 0x00, 0x15}, "fmul_project");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_INTERPOLATION_POSITION, a9_dst_gpr(82, 1),
                          {half_src(a9_kill(a9_gpr(65)), true)}, 1),
                    {0xaf, 0x04, 0x54, 0xa4, 0x03, 0x06, 0x0b, 0x03}, "interp_pos hi");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_PREDICATE_COMPARE, a9_dst_none(),
                          {a9_kill(a9_gpr(45)), a9_uni(240)}, AGX_APPLE9_PREDICATE_ULT),
                    {0x0a, 0x5b, 0x3a, 0x61, 0x05, 0x06}, "pred uni");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_ISHR, a9_dst_gpr(40, 1),
                          {a9_kill(a9_gpr(45)), a9_uni(240)}),
                    {0xa7, 0x01, 0x54, 0x50, 0x02, 0xb4, 0x80, 0xdf, 0x62, 0x00}, "ishr uni");

   /* dst.cache encodes bit 32 (b4[0]) on linear int ALU and bit 21 (b2[5]) on FP16/BF16 ALU. */
   auto iadd_c = a9_mk(AGX_APPLE9_VIR_IADD, a9_dst_gpr(6, 1), {a9_gpr(0), a9_gpr(4)}, 1);
   iadd_c.dst.cache = 1u;
   a9_test_pack_one(iadd_c, {0x9f, 0x01, 0x54, 0x0c, 0x03, 0x00, 0x22, 0xec, 0x10, 0x05},
                    "iadd dst.cache");
   auto ishr_c = a9_mk(AGX_APPLE9_VIR_ISHR, a9_dst_gpr(40, 1), {a9_kill(a9_gpr(45)), a9_uni(240)});
   ishr_c.dst.cache = 1u;
   a9_test_pack_one(ishr_c, {0xa7, 0x01, 0x54, 0x50, 0x03, 0xb4, 0x80, 0xdf, 0x62, 0x00},
                    "ishr dst.cache");
   auto hadd_c = a9_mk(AGX_APPLE9_VIR_HADD, a9_dst_gpr(4, 1), {a9_gpr(1), a9_gpr(2)});
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&hadd_c, &packed, &reason));
   uint8_t hadd_b2 = packed.bytes[2];
   hadd_c.dst.cache = 1u;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&hadd_c, &packed, &reason));
   EXPECT_EQ(packed.bytes[2], (uint8_t)(hadd_b2 | 0x20u));
}

TEST(Apple9Isa, GoldenFp16Bf16SrgbAndNormPack)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   uint8_t bytes[32] = {};
   unsigned len = 0, ninstrs = 0;

   /* Mixed FMA half=0x7 hi=0x7, native BF16 ALU/pair, sRGB pack/unpack, UNORM/U2F16. */
   auto fma = a9_mk(AGX_APPLE9_VIR_FMA, a9_dst_gpr(5, 1),
                    {half_src(a9_kill(a9_gpr(0)), true), half_src(a9_gpr(1), true),
                     half_src(a9_gpr(2), true)});
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&fma, &packed, &reason));
   ASSERT_EQ(packed.length, 8u);
   EXPECT_EQ(packed.bytes[0], 0x59u);
   EXPECT_EQ(packed.bytes[5] & 1u, 1u);
   EXPECT_EQ(packed.bytes[6] & 0x1au, 0x18u);

   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_BF2_PART, a9_dst_gpr(0, 1), {a9_gpr(3), a9_gpr(4)},
                          AGX_APPLE9_BF2_ADD, sm(6)),
                    {0x01, 0x86, 0x04, 0x88, 0x01, 0x00, 0xc0, 0x81}, "bf2 add");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_BF2_PART, a9_dst_gpr(80, 1),
                          {a9_kill(a9_gpr(75)), a9_kill(a9_gpr(74))}, AGX_APPLE9_BF2_MUL),
                    {0x01, 0x16, 0x5d, 0x14, 0x01, 0x15, 0xc0, 0x01}, "bf2 mul hi");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_BFFMA_PART, a9_dst_gpr(1, 1),
                          {a9_kill(a9_gpr(2)), a9_kill(a9_gpr(1)), a9_kill(a9_gpr(1))}),
                    {0x11, 0x04, 0x1e, 0x02, 0x86, 0x02, 0x00, 0x00, 0xc0, 0x01}, "bffma");

   auto pbf = a9_mk(AGX_APPLE9_VIR_PACK_BFLOAT_2X16, a9_dst_gpr(2, 1),
                    {a9_kill(a9_gpr(0)), a9_kill(a9_gpr(1))});
   ASSERT_TRUE(a9_test_expand_and_pack(&pbf, bytes, sizeof(bytes), &len, &ninstrs, &reason));
   const uint8_t e_pbf[16] = {0x21, 0x01, 0x1c, 0x81, 0x01, 0x02, 0x40, 0x00,
                              0x21, 0x03, 0x1c, 0x81, 0x05, 0x02, 0x40, 0x00};
   ASSERT_EQ(len, 16u);
   EXPECT_EQ(memcmp(bytes, e_pbf, 16), 0);

   auto srgb = a9_mk(AGX_APPLE9_VIR_PACK_SRGB_4X8, a9_dst_gpr(4, 1),
                     {a9_kill(a9_gpr(1)), a9_kill(a9_gpr(2)),
                      a9_kill(a9_gpr(3)), a9_kill(a9_gpr(5))});
   ASSERT_TRUE(a9_test_expand_and_pack(&srgb, bytes, sizeof(bytes), &len, &ninstrs, &reason));
   const uint8_t e_srgb[20] = {0x97, 0x04, 0x54, 0x08, 0x02, 0x04, 0x10, 0x50, 0x44, 0x22,
                               0x97, 0x04, 0x54, 0x09, 0x02, 0x0c, 0x28, 0x50, 0x44, 0xa2};
   ASSERT_EQ(len, 20u);
   EXPECT_EQ(memcmp(bytes, e_srgb, 20), 0);

   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_UNPACK_NORM, a9_dst_gpr(2, 2),
                          {a9_kill(a9_gpr(5))}, AGX_APPLE9_UNPACK_SRGB8),
                    {0x17, 0x04, 0x54, 0x04, 0x00, 0x14, 0x14, 0x9a}, "unpack srgb f32");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_UNPACK_NORM, a9_dst_gpr(3, 1),
                          {a9_kill(a9_gpr(5))}, AGX_APPLE9_UNPACK_SRGB8 | AGX_APPLE9_UNPACK_F16),
                    {0x17, 0x04, 0x54, 0x06, 0x00, 0x14, 0x10, 0x9a}, "unpack srgb f16");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_U2F16, a9_dst_gpr(0, 1), {a9_kill(a9_gpr(0))}, 0, sm(6)),
                    {0xa7, 0x07, 0x56, 0x00, 0x03, 0x00, 0xa8, 0x20}, "u2f16");
   auto pu = a9_mk(AGX_APPLE9_VIR_PACK_UNORM_2X16, a9_dst_gpr(10, 1),
                   {a9_kill(a9_gpr(11)), a9_kill(a9_gpr(12))}, 0, sm(3));
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&pu, &packed, &reason));
   EXPECT_EQ(packed.bytes[1], 0x44u);
   EXPECT_EQ(packed.bytes[2], 0x54u);
}

TEST(Apple9Isa, GoldenMemoryAtomicsAndSpill)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   for (unsigned slot = 1; slot <= 6; ++slot) {
      auto sl = a9_mk(AGX_APPLE9_VIR_SHARED_LOAD, a9_dst_gpr(4, 1), {a9_kill(a9_gpr(5))}, 2, sm(slot), slot);
      sl.u.mem.offset = 4096;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&sl, &packed, &reason));
      EXPECT_EQ(packed.bytes[9], 0x08u | (slot - 1));
      EXPECT_EQ(get_bits(packed.bytes, 12, 6), 1u << (slot - 1));
      EXPECT_EQ(get_bits(packed.bytes, 77, 13), 4096u);

      auto pl = a9_mk(AGX_APPLE9_VIR_PRIVATE_LOAD, a9_dst_gpr(4, 1), {a9_kill(a9_gpr(5))}, 12, 0, slot);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&pl, &packed, &reason));
      EXPECT_EQ(packed.bytes[6], (uint8_t)(0x09u | (((slot - 1) & 3u) << 6)));
      EXPECT_EQ(packed.bytes[7], (uint8_t)((slot - 1) >> 2));

      auto sa = a9_mk(AGX_APPLE9_VIR_SHARED_ATOMIC, a9_dst_gpr(4, 1),
                      {a9_kill(a9_gpr(5)), a9_kill(a9_gpr(6))}, 2, 0, slot);
      sa.u.mem.components = 1; sa.u.mem.atomic_op = AGX_APPLE9_ATOMIC_ADD;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&sa, &packed, &reason));
      EXPECT_EQ(packed.bytes[8], (uint8_t)(0x10u | (slot << 1)));
   }

   /* Vector SHARED_STORE uint4 high-bank, PRIVATE_STORE retain, DEVICE u16/u32, pointer_load. */
   a9_src ext[5] = {a9_kill(a9_gpr(72)), a9_kill(a9_gpr(73)),
                    a9_kill(a9_gpr(74)), a9_kill(a9_gpr(75)), a9_gpr(75)};
   auto st = a9_mk(AGX_APPLE9_VIR_SHARED_STORE, a9_dst_none(), {}, 2);
   st.u.mem.components = 4; st.nr_srcs = 5; st.ext_srcs = ext;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&st, &packed, &reason));
   EXPECT_EQ(packed.bytes[3], 72u << 1);
   EXPECT_EQ(packed.bytes[6], 0x01u);
   ext[1] = a9_kill(a9_gpr(80));
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&st, &packed, &reason));

   auto ps = a9_mk(AGX_APPLE9_VIR_PRIVATE_STORE, a9_dst_none(), {a9_gpr(68), a9_gpr(71)}, 0, sm(2));
   ps.u.mem.bits = 32; ps.u.mem.components = 1;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ps, &packed, &reason));
   EXPECT_EQ(packed.bytes[5], 0x02u);
   ps.srcs[0].kill = ps.srcs[1].kill = 1;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ps, &packed, &reason));
   EXPECT_EQ(packed.bytes[5], 0x0au);
   EXPECT_EQ(packed.bytes[7] & 3u, 3u);

   auto dl = a9_mk(AGX_APPLE9_VIR_DEVICE_LOAD, a9_dst_gpr(68, 2), {a9_kill(a9_gpr(70))}, 0, 0, 3);
   dl.u.mem.bits = 16; dl.u.mem.components = 4;
   dl.u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&dl, &packed, &reason));
   EXPECT_EQ(packed.length, 14u);

   uint8_t ptr[14] = {};
   EXPECT_TRUE(agx_apple9_encode_pointer_load(ptr, 65, 93, 4, 2));
   EXPECT_EQ(ptr[3], (uint8_t)(65u << 1));
   EXPECT_FALSE(agx_apple9_encode_pointer_load(ptr, 93, 94, 4, 2));
}

TEST(Apple9Isa, GoldenTextureImageBlockTileAndFences)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* TEX_14B inline UQ4.2 LOD & DEP_INDEX_39_41 vs TEX_20B DEP_MASK + dst>=64/cr>=32 + fetch0. */
   auto t14 = a9_mk(AGX_APPLE9_VIR_TEXTURE_SAMPLE, a9_dst_gpr(4, 4), {a9_pub(0), a9_pub(1)}, 0, 0, 4);
   t14.u.tex.imm_lod = true; t14.u.tex.imm_lod_uq4_2 = 0x3cu;
   EXPECT_EQ(agx_apple9_encodable_wait_kind(&t14), AGX_APPLE9_WAIT_INDEX);
   for (unsigned slot = 0; slot <= 6; ++slot) {
      t14.wait_mask = sm(slot);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&t14, &packed, &reason));
      ASSERT_EQ(packed.length, 14u);
      EXPECT_EQ((packed.bytes[4] >> 7) | ((packed.bytes[5] & 3) << 1), slot);
   }
   t14.wait_mask = 0x05;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&t14, &packed, &reason));

   auto t20 = t14;
   t20.u.tex.imm_lod = false; t20.dst = a9_dst_gpr(68, 4);
   t20.srcs[0] = a9_pub(130); t20.srcs[1] = a9_pub(131);
   t20.u.tex.texture_uniform_bindless = t20.u.tex.sampler_uniform_bindless = true;
   t20.u.tex.texture_index = 254; t20.u.tex.sampler_index = 252;
   t20.wait_mask = 0x2d;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&t20, &packed, &reason));
   ASSERT_EQ(packed.length, 20u);
   EXPECT_EQ((packed.bytes[4] >> 7) | ((packed.bytes[5] & 3) << 1), 5u);
   EXPECT_EQ((packed.bytes[18] >> 4) & 7u, 5u);
   EXPECT_EQ(packed.bytes[16] & 7u, 130u >> 5);
   EXPECT_EQ(packed.bytes[19] & 2u, 2u);

   auto f0 = a9_mk(AGX_APPLE9_VIR_TEXTURE_SAMPLE, a9_dst_gpr(0, 4), {a9_pub(58), a9_pub(59)}, 0, 0, 1);
   f0.u.tex.fetch = true;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&f0, &packed, &reason));
   EXPECT_EQ(packed.bytes[6], 0x17u);
   f0.srcs[0] = a9_pub(59); f0.srcs[1] = a9_pub(60);
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&f0, &packed, &reason));

   /* IMAGE_STORE uniform bindless, BLOCK_IMAGE_STORE {0x80..0xb0,0xd0,0xe0}, 10B PUB_MOV. */
   a9_src iext[8];
   for (unsigned i = 0; i < 8; ++i) iext[i] = a9_pub(16 + i);
   auto iw = a9_mk(AGX_APPLE9_VIR_IMAGE_STORE, a9_dst_none(), {}, 0, 0, 1);
   iw.nr_srcs = 8; iw.ext_srcs = iext;
   iw.u.tex.texture_index = 8; iw.u.tex.texture_uniform_bindless = true;
   a9_test_pack_one(iw, {0xd7, 0x00, 0x54, 0x20, 0x00, 0x40, 0x00, 0x10,
                         0x20, 0x04, 0x00, 0x00, 0x88, 0x3a, 0x09, 0x01}, "image_store uni8");
   iw.u.tex.texture_index = 9;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&iw, &packed, &reason));

   const uint8_t exp_b7[6] = {0x80, 0x90, 0xa0, 0xb0, 0xd0, 0xe0};
   auto bis = a9_mk(AGX_APPLE9_VIR_BLOCK_IMAGE_STORE, a9_dst_none(),
                    {a9_pub(252), a9_pub(253), a9_pub(254)}, 7, 0x2a);
   bis.u.tex.texture_index = 20;
   for (unsigned slot = 1; slot <= 6; ++slot) {
      bis.producer_scoreboard_slot = slot;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&bis, &packed, &reason));
      EXPECT_EQ(packed.bytes[7], exp_b7[slot - 1]);
      EXPECT_EQ(get_bits(packed.bytes, 12, 6), 0x2au);
   }
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(252, 1), {a9_gpr(1)}, 0, 0, 1),
                    {0xcb, 0x83, 0xe7, 0x00, 0x42, 0x10, 0x04, 0, 0, 0}, "pub_mov10 cr252");

   /* COVERAGE, DEPTH_STORE, TILE_LOAD (depth), TILE_STORE, VARY_STORE reloc, DEVICE_FENCE/BARRIER/TILE_FENCE. */
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_COVERAGE, a9_dst_none(), {a9_pub(146)}, 0, sm(1)),
                    {0x57, 0x14, 0x54, 0x24, 0x01, 0x01}, "coverage");
   auto ds = a9_mk(AGX_APPLE9_VIR_DEPTH_STORE, a9_dst_none(), {a9_pub(144), a9_pub(145)}, 3);
   a9_test_pack_one(ds, {0xd7, 0x04, 0x54, 0x20, 0x01, 0x03}, "depth_store");

   /* Dynamic DEP_MASK_12_17 across linear-header ops: IMAGE_STORE, DEPTH_STORE, TILE_LOAD (depth). */
   auto check_mask12 = [&](agx_apple9_vir_instr ins, const char *label) {
      for (uint8_t m : {uint8_t{0x00}, uint8_t{0x25}, uint8_t{0x3f}}) {
         ins.wait_mask = m;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, &packed, &reason))
            << label << ": " << (reason ?: "");
         EXPECT_EQ(get_bits(packed.bytes, 12, 6), m) << label;
      }
      ins.wait_mask = 0x40;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, &packed, &reason)) << label;
   };
   iw.u.tex.texture_index = 8;
   check_mask12(iw, "IMAGE_STORE");
   check_mask12(ds, "DEPTH_STORE");
   auto tld = a9_mk(AGX_APPLE9_VIR_TILE_LOAD, a9_dst_gpr(4, 1), {a9_gpr(2)}, 0, 0, 3);
   tld.u.mem.tile_sample_mask = 0;
   check_mask12(tld, "TILE_LOAD_DEPTH");

   auto ts = a9_mk(AGX_APPLE9_VIR_TILE_STORE, a9_dst_none(), {a9_gpr(10)}, 63);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ts, &packed, &reason));
   ts.immediate = 64;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ts, &packed, &reason));

   auto vs = a9_mk(AGX_APPLE9_VIR_VARY_STORE, a9_dst_none(), {a9_pub(128)}, 4);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&vs, &packed, &reason));
   agx_shader_info info = {};
   info.main_size = 8; info.apple9_vary_relocs_valid = true; info.apple9_vary_reloc_count = 1;
   info.apple9_varyings.count = 2;
   info.apple9_varyings.mask[VARYING_SLOT_VAR0] = info.apple9_varyings.mask[VARYING_SLOT_VAR1] = 1;
   uint8_t patched[8] = {};
   agx_apple9_varying_layout nl = {};
   ASSERT_TRUE(agx_apple9_patch_vs_varyings(
      packed.bytes, 8, &info, BITFIELD64_BIT(VARYING_SLOT_VAR0), 0, patched, &nl));
   EXPECT_EQ(patched[4] & 1u, 1u);
   EXPECT_EQ(((patched[4] >> 5) & 7u) | ((patched[5] & 0x3fu) << 3), 5u);

   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_DEVICE_FENCE, a9_dst_none(), {}, AGX_APPLE9_FENCE_IMAGE_WRITE, 0x00),
                    {0x07, 0x04, 0x54, 0x50, 0x06, 0x00}, "fence img 0");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_DEVICE_FENCE, a9_dst_none(), {}, AGX_APPLE9_FENCE_IMAGE_WRITE, 0x3f),
                    {0x07, 0xf4, 0x57, 0x50, 0x06, 0x00}, "fence img 3f");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_DEVICE_FENCE, a9_dst_none(), {}, AGX_APPLE9_FENCE_IMAGE_WRITE_FS, 0x02),
                    {0x07, 0x24, 0x64, 0x50, 0x06, 0x00}, "fence img fs");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_WORKGROUP_BARRIER, a9_dst_none(), {}, AGX_APPLE9_WORKGROUP_BARRIER_SHARED),
                    {0x07, 0x04, 0x54, 0x61, 0x09, 0x00}, "wgbar shared");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_WORKGROUP_BARRIER, a9_dst_none(), {}, AGX_APPLE9_WORKGROUP_BARRIER_DEVICE),
                    {0x07, 0x04, 0x54, 0x85, 0x08, 0x00}, "wgbar dev");
   auto tf = a9_mk(AGX_APPLE9_VIR_TILE_FENCE, a9_dst_none(), {}, 0x300, 0x25);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&tf, &packed, &reason));
   EXPECT_EQ(packed.bytes[1], 0x52u);
   EXPECT_EQ(packed.bytes[2], 0x56u);
   tf.wait_mask = 0x40;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&tf, &packed, &reason));
}

TEST(Apple9Isa, GoldenSubgroupMmaCfMeshObjectAndWaitPromotion)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* 1. Subgroup reduce/shuffle/rotate + MMA golden vectors. */
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_SUBGROUP_REDUCE, a9_dst_gpr(5, 1), {a9_gpr(0)},
                          AGX_APPLE9_SUBGROUP_REDUCE_FMIN, sm(6)),
                    {0xbf, 0x05, 0x56, 0x0a, 0x02, 0x00, 0x0a, 0x02}, "sg fmin");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_SUBGROUP_REDUCE, a9_dst_gpr(80, 1), {a9_gpr(72)},
                          AGX_APPLE9_SUBGROUP_REDUCE_IADD | AGX_APPLE9_SUBGROUP_REDUCE_PREFIX),
                    {0xbf, 0x01, 0x54, 0xa0, 0x02, 0x20, 0x17, 0x09}, "sg iadd hi");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_SUBGROUP_SHUFFLE, a9_dst_gpr(72, 1), {a9_gpr(75), a9_gpr(4)},
                          AGX_APPLE9_SUBGROUP_SHUFFLE_XOR),
                    {0xc7, 0x04, 0x54, 0x90, 0x02, 0x2c, 0x11, 0x2c, 0x10, 0x00}, "sg shuf");
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_SUBGROUP_ROTATE, a9_dst_gpr(0, 1),
                          {a9_kill(a9_gpr(0)), a9_kill(a9_gpr(2)), a9_imm(5)}, 0, sm(6)),
                    {0xc7, 0x06, 0x56, 0x00, 0x02, 0x00, 0x0a, 0x10, 0x14, 0xa2, 0x02, 0x00}, "sg rot");

   const struct {
      agx_apple9_mma_type ta, tb, tc, td;
      bool has_c;
      bool dst_cache;
      uint8_t d, a, b, c, wait;
      uint8_t kill_mask; /* bits 0/1/2 = A/B/C all-killed */
      std::initializer_list<uint8_t> exp;
   } mmas[] = {
      /* mma_f32_inplace: all killed (D=r0, A=r0.d, B=r2.d, C=r4.d) */
      {AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, true,
       false, 0, 0, 2, 4, 6, 0x7, {0xCF, 0x02, 0x56, 0x00, 0x00, 0x00, 0x04, 0x08, 0xD4, 0x43, 0x24, 0x01}},
      /* mul_f32: has_c=0, A/B killed -> C.cache=0, C.discard=0 */
      {AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, false,
       false, 0, 0, 2, 0, 6, 0x3, {0xCF, 0x02, 0x56, 0x00, 0x00, 0x00, 0x04, 0x00, 0xD4, 0x41, 0x24, 0x00}},
      /* mma_f16_inplace: CF 00 all killed (D=r1, A=r1.d, B=r2.d, C=r3.d) */
      {AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, true,
       false, 1, 1, 2, 3, 6, 0x7, {0xCF, 0x00, 0x56, 0x02, 0x02, 0x02, 0x04, 0x06, 0x10, 0x62, 0x8C, 0x00}},
      /* mul_f16: CF 00 has_c=0, A/B killed -> C.cache=0, C.discard=0 */
      {AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, false,
       false, 1, 1, 2, 0, 6, 0x3, {0xCF, 0x00, 0x56, 0x02, 0x02, 0x02, 0x04, 0x00, 0x10, 0x62, 0x04, 0x00}},
      /* bf16_bf16_f32: mixed BF16xBF16+F32->F32, all killed */
      {AGX_APPLE9_MMA_BF16, AGX_APPLE9_MMA_BF16, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, true,
       false, 0, 5, 3, 0, 6, 0x7, {0xCF, 0x02, 0x56, 0x00, 0x00, 0x0A, 0x06, 0x00, 0xC0, 0x43, 0x24, 0x01}},
      /* bf16_bf16_bf16: D.cache=1, A/B/C killed */
      {AGX_APPLE9_MMA_BF16, AGX_APPLE9_MMA_BF16, AGX_APPLE9_MMA_BF16, AGX_APPLE9_MMA_F32, true,
       true, 0, 0, 1, 5, 6, 0x7, {0xCF, 0x02, 0x56, 0x00, 0x01, 0x00, 0x02, 0x0A, 0x80, 0x43, 0x24, 0x01}},
      /* mid_reg_f32: odd regs r36..r45, D.cache=1, A/B/C live -> .cache */
      {AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, true,
       true, 45, 38, 36, 41, 6, 0x0, {0xCF, 0x02, 0x56, 0x2D, 0x01, 0xCC, 0x49, 0x56, 0x54, 0x40, 0x24, 0x01}},
      /* high_reg_all_f32: r68..r74, D.cache=1, A/B/C live -> .cache */
      {AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, true,
       true, 68, 72, 70, 74, 1, 0x0, {0xCF, 0x12, 0x54, 0x44, 0x01, 0x91, 0x8D, 0xC5, 0x54, 0x40, 0x24, 0x01}},
      /* f16_c_cache: CF 00 D.cache=1, A.cache, B.discard, C.cache */
      {AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, AGX_APPLE9_MMA_F16, true,
       true, 3, 1, 3, 2, 6, 0x2, {0xCF, 0x00, 0x56, 0x06, 0x03, 0x02, 0x06, 0x04, 0x15, 0x42, 0x0C, 0x00}},
   };
   for (const auto &tc : mmas) {
      uint32_t flags = agx_apple9_mma_flags(tc.ta, tc.tb, tc.tc, tc.td, tc.has_c);
      unsigned off[3], w[3], n = agx_apple9_mma_src_layout(flags, off, w);
      agx_apple9_vir_instr ins = a9_mk(AGX_APPLE9_VIR_MMA, a9_dst_gpr(tc.d, agx_apple9_mma_type_gprs(tc.td)),
                                       {}, flags, sm(tc.wait));
      ins.dst.cache = tc.dst_cache ? 1u : 0u;
      a9_src ext[6] = {};
      ins.nr_srcs = n;
      if (n > A9_INLINE_SRCS) ins.ext_srcs = ext;
      const uint8_t regs[3] = {tc.a, tc.b, tc.c};
      for (unsigned k = 0; k < 3; ++k) {
         for (unsigned c = 0; c < w[k]; ++c) {
            a9_src s = a9_gpr(regs[k] + c);
            if (tc.kill_mask & (1u << k))
               s.kill = 1u;
            *a9_src_ptr(&ins, off[k] + c) = s;
         }
      }
      a9_test_pack_one(ins, tc.exp, "mma");
   }

   /* Partial kill on 2-GPR FP32 operand (only lo killed, hi still live) must
    * keep cache=1 and discard=0; duplicate overlapping operands (A==B, one
    * killed and one live) must both keep cache=1 and discard=0. */
   {
      uint32_t flags = agx_apple9_mma_flags(AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32,
                                            AGX_APPLE9_MMA_F32, AGX_APPLE9_MMA_F32, true);
      agx_apple9_vir_instr ins = a9_mk(AGX_APPLE9_VIR_MMA, a9_dst_gpr(0, 2), {}, flags, sm(6));
      a9_src ext[6] = {a9_kill(a9_gpr(2)), a9_gpr(3),          /* A: partial kill -> live */
                       a9_kill(a9_gpr(4)), a9_kill(a9_gpr(5)), /* B: killed */
                       a9_kill(a9_gpr(6)), a9_kill(a9_gpr(7))};/* C: killed */
      ins.nr_srcs = 6;
      ins.ext_srcs = ext;
      /* A.cache=1 (b5[7]), A.discard=0 (b8[7]), B.discard=1 (b9[0]), C.discard=1 (b9[1]),
       * swap_pairs(6) = 0x09. */
      a9_test_pack_one(ins, {0xCF, 0x02, 0x56, 0x00, 0x00, 0x84, 0x08, 0x09, 0x54, 0x43, 0x24, 0x01},
                       "mma partial kill");

      /* Duplicate A == B (r2_r3): A killed, B live -> both must set cache=1, discard=0. */
      ext[0] = a9_kill(a9_gpr(2)); ext[1] = a9_kill(a9_gpr(3));
      ext[2] = a9_gpr(2);          ext[3] = a9_gpr(3);
      a9_test_pack_one(ins, {0xCF, 0x02, 0x56, 0x00, 0x00, 0x84, 0x05, 0x09, 0x54, 0x42, 0x24, 0x01},
                       "mma overlap live");
   }

   /* 2. GET_SR 4B/8B slots 1..6, OBJECT_CALL/GRID_EXPORT, MESH_*. */
   for (unsigned reg : {0u, 63u, 64u, 95u}) {
      for (unsigned slot = 1; slot <= 6; ++slot) {
         auto sr = a9_mk(AGX_APPLE9_VIR_GET_SR, a9_dst_gpr(reg, 1), {}, 0x50, 0, slot);
         sr.dst.half = 1; sr.u.sr.is_16bit = true;
         ASSERT_TRUE(agx_apple9_pack_vir_instruction(&sr, &packed, &reason));
         EXPECT_EQ(packed.length, reg < 64u ? 4u : 8u);
      }
   }
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_GET_SR, a9_dst_gpr(95, 1), {}, 0x10dd, 0, 1),
                    {0xfc, 0xdd, 0x51, 0x06, 0x00, 0x00, 0x00, 0x10}, "get_sr8");
   uint8_t cb[10] = {};
   for (int64_t d : std::initializer_list<int64_t>{-(INT64_C(1) << 47), -24, 26, (INT64_C(1) << 47) - 2}) {
      ASSERT_TRUE(agx_apple9_encode_call(cb, 1, d));
      EXPECT_EQ(call_disp(cb), d);
   }
   EXPECT_FALSE(agx_apple9_encode_call(cb, 1, 1));
   a9_test_pack_one(a9_mk(AGX_APPLE9_VIR_OBJECT_GRID_EXPORT, a9_dst_none(), {a9_pub(7)}, 0, sm(1)),
                    {0x57, 0x16, 0x54, 0x0e, 0x00, 0x00, 0x48, 0x00}, "grid_export");

   auto mc = a9_mk(AGX_APPLE9_VIR_MESH_CONTROL, a9_dst_none(),
                   {half_src(a9_kill(a9_gpr(4))), half_src(a9_kill(a9_gpr(5)))}, 0, sm(3), 1);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&mc, &packed, &reason));
   EXPECT_EQ(get_bits(packed.bytes, 12, 6), 1u << 2);
   mc.producer_scoreboard_slot = 2;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&mc, &packed, &reason));

   auto ms = a9_mk(AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL, a9_dst_none(),
                   {a9_kill(a9_gpr(64)), a9_kill(a9_gpr(65))});
   ms.mesh_release = true;
   EXPECT_TRUE(agx_apple9_pack_vir_instruction(&ms, &packed, &reason));
   EXPECT_TRUE(agx_apple9_instr_requires_prior_completion(&ms));
   EXPECT_TRUE(agx_apple9_instr_is_async_producer(&ms));
   EXPECT_EQ(agx_apple9_instr_fixed_producer_slot(&ms), 1u);
   ms.producer_scoreboard_slot = 1;
   EXPECT_TRUE(agx_apple9_pack_vir_instruction(&ms, &packed, &reason));
   ms.producer_scoreboard_slot = 2;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ms, &packed, &reason));
   ms.producer_scoreboard_slot = 1;
   ms.srcs[1] = a9_kill(a9_gpr(64));
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ms, &packed, &reason));

   auto mss = a9_mk(AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR, a9_dst_none(),
                    {a9_kill(a9_gpr(4)), a9_kill(a9_gpr(5))}, 0, 0, 1);
   EXPECT_TRUE(agx_apple9_instr_is_async_producer(&mss));
   EXPECT_EQ(agx_apple9_instr_fixed_producer_slot(&mss), 1u);
   EXPECT_TRUE(agx_apple9_pack_vir_instruction(&mss, &packed, &reason));
   mss.producer_scoreboard_slot = 2;
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&mss, &packed, &reason));

   /* 3. Dynamic DEP_MASK_12_17 across CF/barrier/return ops, NONE wait rejection, wide promotion. */
   for (auto op : {AGX_APPLE9_VIR_ABI_RETURN, AGX_APPLE9_VIR_DEVICE_FENCE,
                   AGX_APPLE9_VIR_WORKGROUP_BARRIER, AGX_APPLE9_VIR_OBJECT_CALL,
                   AGX_APPLE9_VIR_OBJECT_RETURN, AGX_APPLE9_VIR_OBJECT_RESUME,
                   AGX_APPLE9_VIR_LOOP_MASK_PUSH, AGX_APPLE9_VIR_LOOP_MASK_UPDATE,
                   AGX_APPLE9_VIR_LOOP_MASK_POP, AGX_APPLE9_VIR_EXEC_MASK_ELSE,
                   AGX_APPLE9_VIR_EXEC_MASK_POP, AGX_APPLE9_VIR_BREAK_MASK_UNWIND,
                   AGX_APPLE9_VIR_JMP_EXEC_ANY, AGX_APPLE9_VIR_JMP_EXEC_NONE}) {
      uint32_t imm = op == AGX_APPLE9_VIR_DEVICE_FENCE ? AGX_APPLE9_FENCE_IMAGE_WRITE
                   : op == AGX_APPLE9_VIR_LOOP_MASK_UPDATE ? AGX_APPLE9_LOOP_MASK_PREDICATE(0)
                   : op == AGX_APPLE9_VIR_BREAK_MASK_UNWIND ? AGX_APPLE9_BREAK_IMMEDIATE(2, 1)
                   : (op == AGX_APPLE9_VIR_JMP_EXEC_ANY || op == AGX_APPLE9_VIR_JMP_EXEC_NONE ||
                      op == AGX_APPLE9_VIR_OBJECT_CALL) ? 16 : 0;
      auto ins = a9_mk(op, a9_dst_none(), {}, imm, 0x25);
      EXPECT_EQ(agx_apple9_encodable_wait_kind(&ins), AGX_APPLE9_WAIT_MASK);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, &packed, &reason));
      EXPECT_EQ(get_bits(packed.bytes, 12, 6), 0x25u);
      ins.wait_mask = 0x40;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, &packed, &reason));
   }
   for (auto op : {AGX_APPLE9_VIR_IMM, AGX_APPLE9_VIR_GET_SR, AGX_APPLE9_VIR_HALT}) {
      auto ins = a9_mk(op, op == AGX_APPLE9_VIR_HALT ? a9_dst_none() : a9_dst_gpr(2, 1),
                       {}, 0, 0x01, op == AGX_APPLE9_VIR_GET_SR ? 3 : 0);
      EXPECT_EQ(agx_apple9_encodable_wait_kind(&ins), AGX_APPLE9_WAIT_NONE);
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, &packed, &reason));
   }

   auto decode_dep = [](const uint8_t *b, enum agx_apple9_dependency_layout lay) -> uint32_t {
      switch (lay) {
      case AGX_APPLE9_DEPENDENCY_INDEX_29_31: return get_bits(b, 29, 3);
      case AGX_APPLE9_DEPENDENCY_INDEX_39_41: return get_bits(b, 39, 3);
      case AGX_APPLE9_DEPENDENCY_INDEX_45_47: return get_bits(b, 45, 3);
      case AGX_APPLE9_DEPENDENCY_INDEX_61_63: return get_bits(b, 61, 3);
      case AGX_APPLE9_DEPENDENCY_MASK_12_17: return get_bits(b, 12, 6);
      case AGX_APPLE9_DEPENDENCY_MASK_39_41_148_150:
         return get_bits(b, 39, 3) | (get_bits(b, 148, 3) << 3);
      case AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63:
         return get_bits(b, 45, 3) | (get_bits(b, 61, 3) << 3);
      case AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79:
         return get_bits(b, 61, 3) | (get_bits(b, 77, 3) << 3);
      case AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95:
         return get_bits(b, 61, 3) | (get_bits(b, 93, 3) << 3);
      default: return UINT32_MAX;
      }
   };
   auto expect_promote = [&](agx_apple9_vir_instr ins, unsigned narrow, unsigned wide,
                             enum agx_apple9_dependency_layout narrow_lay,
                             enum agx_apple9_dependency_layout wide_lay) {
      EXPECT_EQ(agx_apple9_encodable_wait_kind(&ins), AGX_APPLE9_WAIT_MASK);
      ins.wait_mask = sm(3);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, &packed, &reason)) << (reason ?: "");
      EXPECT_EQ(packed.length, narrow);
      EXPECT_EQ(decode_dep(packed.bytes, narrow_lay), 3u);
      ins.wait_mask = 0x25;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, &packed, &reason)) << (reason ?: "");
      EXPECT_EQ(packed.length, wide);
      EXPECT_EQ(decode_dep(packed.bytes, wide_lay), 0x25u);
      ins.wait_mask = 0x3f;
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, &packed, &reason)) << (reason ?: "");
      EXPECT_EQ(packed.length, wide);
      EXPECT_EQ(decode_dep(packed.bytes, wide_lay), 0x3fu);
   };
   expect_promote(a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(4, 1), {a9_gpr(1), a9_gpr(2)}), 6, 8,
                  AGX_APPLE9_DEPENDENCY_INDEX_45_47, AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63);
   expect_promote(a9_mk(AGX_APPLE9_VIR_HADD, a9_dst_gpr(4, 1), {a9_gpr(1), a9_gpr(2)}), 6, 8,
                  AGX_APPLE9_DEPENDENCY_INDEX_45_47, AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63);
   expect_promote(a9_mk(AGX_APPLE9_VIR_FADD_IMM, a9_dst_gpr(4, 1), {a9_gpr(1)}, 0x3f800000u), 6, 8,
                  AGX_APPLE9_DEPENDENCY_INDEX_45_47, AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63);
   expect_promote(a9_mk(AGX_APPLE9_VIR_FMA, a9_dst_gpr(4, 1), {a9_gpr(1), a9_gpr(2), a9_gpr(3)}), 8, 10,
                  AGX_APPLE9_DEPENDENCY_INDEX_61_63, AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79);
   expect_promote(a9_mk(AGX_APPLE9_VIR_SELECT, a9_dst_gpr(4, 1),
                        {a9_gpr(1), a9_gpr(2), a9_gpr(3), a9_gpr(5)}, AGX_APPLE9_SELECT_FLT), 10, 14,
                  AGX_APPLE9_DEPENDENCY_INDEX_61_63, AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95);
   expect_promote(a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_gpr(4, 1), {a9_gpr(1), a9_gpr(1)}), 4, 10,
                  AGX_APPLE9_DEPENDENCY_INDEX_29_31, AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63);
   expect_promote(a9_mk(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(2, 1), {a9_gpr(1)}, 0, 0, 1), 4, 10,
                  AGX_APPLE9_DEPENDENCY_INDEX_29_31, AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63);
   expect_promote(a9_mk(AGX_APPLE9_VIR_SPILL_STORE, a9_dst_none(), {a9_gpr(1)}, 0, 0, 1), 4, 10,
                  AGX_APPLE9_DEPENDENCY_INDEX_29_31, AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63);
   auto sl = a9_mk(AGX_APPLE9_VIR_SPILL_LOAD, a9_dst_gpr(4, 1), {}, 0, 0, 6);
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&sl), AGX_APPLE9_DEPENDENCY_NONE);
   EXPECT_EQ(agx_apple9_encodable_wait_kind(&sl), AGX_APPLE9_WAIT_MASK);
   a9_test_pack_one(sl, {0x4c, 0x80, 0x00, 0xa7}, "spill_load4");
   for (uint8_t wm : {sm(3), uint8_t{0x25}, uint8_t{0x3f}}) {
      sl.wait_mask = wm;
      EXPECT_EQ(agx_apple9_instr_dependency_layout(&sl),
                AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63);
      ASSERT_TRUE(agx_apple9_pack_vir_instruction(&sl, &packed, &reason)) << (reason ?: "");
      EXPECT_EQ(packed.length, 8u);
      EXPECT_EQ(decode_dep(packed.bytes, AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63), wm);
   }

   /* Unified form-ladder dependency-layout parity (compact 4B vs wide forms). */
   auto ior_cp = a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_gpr(4, 1), {a9_gpr(1), a9_gpr(1)});
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&ior_cp), AGX_APPLE9_DEPENDENCY_INDEX_29_31);
   auto ior_bit = a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_gpr(4, 1), {a9_gpr(1), a9_gpr(2)});
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&ior_bit), AGX_APPLE9_DEPENDENCY_NONE);
   ior_bit.wait_mask = 0x05;
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&ior_bit), AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63);
   auto su_cp = a9_mk(AGX_APPLE9_VIR_STORE_UNIFORM, a9_dst_none(), {a9_gpr(1)}, 8);
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&su_cp), AGX_APPLE9_DEPENDENCY_INDEX_29_31);
   EXPECT_EQ(agx_apple9_encodable_wait_kind(&su_cp), AGX_APPLE9_WAIT_MASK);
   su_cp.wait_mask = 0x05;
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&su_cp), AGX_APPLE9_DEPENDENCY_MASK_12_17);
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&su_cp, &packed, &reason)) << (reason ?: "");
   auto ss4 = a9_mk(AGX_APPLE9_VIR_SPILL_STORE, a9_dst_none(), {a9_gpr(1)}, 0, 0, 1);
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&ss4), AGX_APPLE9_DEPENDENCY_INDEX_29_31);
   ss4.producer_scoreboard_slot = 2;
   EXPECT_EQ(agx_apple9_instr_dependency_layout(&ss4), AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63);
}

TEST(Apple9Isa, ZeroHi16AndOpcodeTraits)
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;

   /* ZERO_HI16 is a 1-src in-place op: 4B for r0..r63, 8B for r64..r95, rejects s0 != dst. */
   auto z4 = a9_mk(AGX_APPLE9_VIR_ZERO_HI16, a9_dst_gpr(5, 1), {a9_gpr(5)});
   a9_test_pack_one(z4, {0x53, 0x00, 0x00, 0x01}, "zero_hi16_4b");
   auto z8 = a9_mk(AGX_APPLE9_VIR_ZERO_HI16, a9_dst_gpr(70, 1), {a9_gpr(70)});
   a9_test_pack_one(z8, {0x64, 0x80, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x00}, "zero_hi16_8b");
   auto zbad = a9_mk(AGX_APPLE9_VIR_ZERO_HI16, a9_dst_gpr(5, 1), {a9_gpr(6)});
   EXPECT_FALSE(agx_apple9_pack_vir_instruction(&zbad, &packed, &reason));

   /* Generated opcode trait consistency across ISA table. */
   auto dl = a9_mk(AGX_APPLE9_VIR_DEVICE_LOAD, a9_dst_gpr(0, 4), {a9_gpr(0)});
   EXPECT_TRUE(agx_apple9_instr_is_async_producer(&dl));
   EXPECT_TRUE(agx_apple9_instr_reads_sources_at_issue(&dl));
   EXPECT_TRUE(agx_apple9_vir_opcode_has_prop(AGX_APPLE9_VIR_DEVICE_LOAD,
                                              AGX_APPLE9_VIR_PROP_MULTI_COMP_DEST));
   EXPECT_TRUE(agx_apple9_vir_opcode_has_prop(AGX_APPLE9_VIR_DEVICE_LOAD,
                                              AGX_APPLE9_VIR_PROP_REUSE_KILLED_MULTI));
   EXPECT_TRUE(agx_apple9_vir_opcode_has_prop(AGX_APPLE9_VIR_DEVICE_LOAD,
                                              AGX_APPLE9_VIR_PROP_MASKED_WRITEBACK));
   EXPECT_TRUE(agx_apple9_vir_opcode_has_prop(AGX_APPLE9_VIR_DEVICE_LOAD,
                                              AGX_APPLE9_VIR_PROP_SHARES_SLOT));
   auto da = a9_mk(AGX_APPLE9_VIR_DEVICE_ATOMIC, a9_dst_gpr(0, 1), {a9_gpr(0), a9_gpr(1)});
   EXPECT_TRUE(agx_apple9_instr_is_async_producer(&da));
   da.u.mem.atomic_discard = true;
   EXPECT_FALSE(agx_apple9_instr_is_async_producer(&da));
   auto mc = a9_mk(AGX_APPLE9_VIR_MESH_CONTROL, a9_dst_none(), {a9_gpr(0), a9_gpr(1)});
   EXPECT_TRUE(agx_apple9_instr_is_async_producer(&mc));
   EXPECT_TRUE(agx_apple9_instr_reads_sources_at_issue(&mc));
   EXPECT_EQ(agx_apple9_instr_fixed_producer_slot(&mc), 1u);
   auto lp = a9_mk(AGX_APPLE9_VIR_LOOP_MASK_PUSH, a9_dst_none());
   EXPECT_TRUE(agx_apple9_vir_after_logical_end(&lp));
   EXPECT_TRUE(agx_apple9_vir_opcode_has_prop(AGX_APPLE9_VIR_LOOP_MASK_PUSH,
                                              AGX_APPLE9_VIR_PROP_LOOP_CONTROL));
   lp.local_control = 1;
   EXPECT_FALSE(agx_apple9_vir_after_logical_end(&lp));
}

TEST(Apple9Isa, RegisterCacheBitEncoding)
{
   auto get_bit = [](const agx_apple9_packed_instruction &pk, unsigned bit) -> unsigned {
      return (pk.bytes[bit / 8] >> (bit % 8)) & 1u;
   };
   auto pack_ok = [](const agx_apple9_vir_instr &ins) {
      agx_apple9_packed_instruction pk = {};
      const char *reason = nullptr;
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&ins, &pk, &reason)) << (reason ?: "");
      return pk;
   };

   /* 1. Scattered 2-src ALU (FADD 6B): src0 cache@15 disc@19, src1 cache@31 disc@20. */
   {
      auto live = a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(6, 1),
                        {a9_gpr(1), a9_gpr(2)}, 0, 0x01);
      auto nocache = a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(6, 1),
                           {a9_nocache(a9_gpr(1)), a9_gpr(2)}, 0, 0x01);
      auto killed = a9_mk(AGX_APPLE9_VIR_FADD, a9_dst_gpr(6, 1),
                          {a9_kill(a9_gpr(1)), a9_nocache(a9_gpr(2))}, 0, 0x01);
      auto malformed = live;
      malformed.srcs[0].kill = 1;
      malformed.srcs[0].cache = 1;

      auto p_live = pack_ok(live);
      auto p_nc = pack_ok(nocache);
      auto p_kill = pack_ok(killed);
      auto p_mal = pack_ok(malformed);

      EXPECT_EQ(get_bit(p_live, 15), 1u);
      EXPECT_EQ(get_bit(p_live, 19), 0u);
      EXPECT_EQ(get_bit(p_live, 31), 1u);
      EXPECT_EQ(get_bit(p_live, 20), 0u);

      EXPECT_EQ(get_bit(p_nc, 15), 0u);
      EXPECT_EQ(get_bit(p_nc, 19), 0u);
      EXPECT_EQ(get_bit(p_nc, 31), 1u);
      EXPECT_EQ(get_bit(p_nc, 20), 0u);

      EXPECT_EQ(get_bit(p_kill, 15), 0u);
      EXPECT_EQ(get_bit(p_kill, 19), 1u);
      EXPECT_EQ(get_bit(p_kill, 31), 0u);
      EXPECT_EQ(get_bit(p_kill, 20), 0u);

      /* Never set both cache and discard even if kill+cache are both 1. */
      EXPECT_EQ(get_bit(p_mal, 15), 0u);
      EXPECT_EQ(get_bit(p_mal, 19), 1u);
   }

   /* 2. Compact 4B FMA (dst == s2): src_a cache@15 disc@19, src_b cache@31 disc@20. */
   {
      auto fma_live = a9_mk(AGX_APPLE9_VIR_FMA, a9_dst_gpr(4, 1),
                            {a9_gpr(1), a9_gpr(2), a9_kill(a9_gpr(4))});
      auto fma_nc = a9_mk(AGX_APPLE9_VIR_FMA, a9_dst_gpr(4, 1),
                          {a9_nocache(a9_gpr(1)), a9_kill(a9_gpr(2)), a9_kill(a9_gpr(4))});
      auto p_l = pack_ok(fma_live);
      auto p_n = pack_ok(fma_nc);
      ASSERT_EQ(p_l.length, 4u);
      ASSERT_EQ(p_n.length, 4u);
      EXPECT_EQ(get_bit(p_l, 15), 1u);
      EXPECT_EQ(get_bit(p_l, 19), 0u);
      EXPECT_EQ(get_bit(p_n, 15), 0u);
      EXPECT_EQ(get_bit(p_n, 19), 0u);
      EXPECT_EQ(get_bit(p_n, 31), 0u);
      EXPECT_EQ(get_bit(p_n, 20), 1u);
   }

   /* 3. Linear integer ALU (IADD): src0 cache@49 disc@65, src1 cache@58 disc@66. */
   {
      auto iadd_nc = a9_mk(AGX_APPLE9_VIR_IADD, a9_dst_gpr(6, 1),
                           {a9_nocache(a9_gpr(1)), a9_kill(a9_gpr(2))});
      auto iadd_c = a9_mk(AGX_APPLE9_VIR_IADD, a9_dst_gpr(6, 1),
                          {a9_gpr(1), a9_gpr(2)});
      auto p_nc = pack_ok(iadd_nc);
      auto p_c = pack_ok(iadd_c);
      EXPECT_EQ(get_bit(p_c, 49), 1u);
      EXPECT_EQ(get_bit(p_c, 65), 0u);
      EXPECT_EQ(get_bit(p_c, 58), 1u);
      EXPECT_EQ(get_bit(p_c, 66), 0u);
      EXPECT_EQ(get_bit(p_nc, 49), 0u);
      EXPECT_EQ(get_bit(p_nc, 65), 0u);
      EXPECT_EQ(get_bit(p_nc, 58), 0u);
      EXPECT_EQ(get_bit(p_nc, 66), 1u);
   }

   /* 4. STORE_UNIFORM (both 4B MOV4 and 10B extended): cache vs discard. */
   {
      auto su4_c = a9_mk(AGX_APPLE9_VIR_STORE_UNIFORM, a9_dst_none(), {a9_gpr(3)}, 8);
      auto su4_nc = a9_mk(AGX_APPLE9_VIR_STORE_UNIFORM, a9_dst_none(), {a9_nocache(a9_gpr(3))}, 8);
      auto su4_k = a9_mk(AGX_APPLE9_VIR_STORE_UNIFORM, a9_dst_none(), {a9_kill(a9_gpr(3))}, 8);
      auto p4_c = pack_ok(su4_c), p4_nc = pack_ok(su4_nc), p4_k = pack_ok(su4_k);
      ASSERT_EQ(p4_c.length, 4u);
      EXPECT_EQ(get_bit(p4_c, 15), 1u);  EXPECT_EQ(get_bit(p4_c, 19), 0u);
      EXPECT_EQ(get_bit(p4_nc, 15), 0u); EXPECT_EQ(get_bit(p4_nc, 19), 0u);
      EXPECT_EQ(get_bit(p4_k, 15), 0u);  EXPECT_EQ(get_bit(p4_k, 19), 1u);

      auto su10_nc = a9_mk(AGX_APPLE9_VIR_STORE_UNIFORM, a9_dst_none(),
                           {a9_nocache(a9_gpr(70))}, 16, 0x05);
      auto su10_c = a9_mk(AGX_APPLE9_VIR_STORE_UNIFORM, a9_dst_none(),
                          {a9_gpr(70)}, 16, 0x05);
      auto p10_c = pack_ok(su10_c), p10_nc = pack_ok(su10_nc);
      ASSERT_EQ(p10_c.length, 10u);
      EXPECT_EQ(get_bit(p10_c, 49), 1u);  EXPECT_EQ(get_bit(p10_c, 65), 0u);
      EXPECT_EQ(get_bit(p10_nc, 49), 0u); EXPECT_EQ(get_bit(p10_nc, 65), 0u);
   }

   /* 5. Generated VIR_PACK_RULE (PUB_MOV 4B): cache@15, discard@19. */
   {
      auto pm_c = a9_mk(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(0, 1), {a9_gpr(5)});
      auto pm_nc = a9_mk(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(0, 1), {a9_nocache(a9_gpr(5))});
      auto pm_k = a9_mk(AGX_APPLE9_VIR_PUB_MOV, a9_dst_pub(0, 1), {a9_kill(a9_gpr(5))});
      auto p_c = pack_ok(pm_c), p_nc = pack_ok(pm_nc), p_k = pack_ok(pm_k);
      ASSERT_EQ(p_c.length, 4u);
      EXPECT_EQ(get_bit(p_c, 15), 1u);  EXPECT_EQ(get_bit(p_c, 19), 0u);
      EXPECT_EQ(get_bit(p_nc, 15), 0u); EXPECT_EQ(get_bit(p_nc, 19), 0u);
      EXPECT_EQ(get_bit(p_k, 15), 0u);  EXPECT_EQ(get_bit(p_k, 19), 1u);
   }
}

TEST(Apple9Isa, HalfRegisterEncodings)
{
   auto pack_ok = [](const agx_apple9_vir_instr &ins) {
      agx_apple9_packed_instruction p = {};
      const char *reason = nullptr;
      EXPECT_TRUE(agx_apple9_pack_vir_instruction(&ins, &p, &reason))
         << (reason ?: "");
      return p;
   };
   auto pack_fail = [](const agx_apple9_vir_instr &ins) {
      agx_apple9_packed_instruction p = {};
      const char *reason = nullptr;
      EXPECT_FALSE(agx_apple9_pack_vir_instruction(&ins, &p, &reason));
   };

   /* 1. 4B 16-bit MOV (IOR dst, s, s) & ZERO (IMM 0): exact G16G bytes. */
   {
      auto mov_l_h = a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_gpr_half(2, false),
                           {a9_gpr_half(0, true), a9_gpr_half(0, true)},
                           0, sm(6));
      auto p = pack_ok(mov_l_h);
      ASSERT_EQ(p.length, 4u);
      const uint8_t exp[4] = {0x23, 0x81, 0x01, 0xc0};
      EXPECT_EQ(memcmp(p.bytes, exp, 4), 0);

      auto mov_h_h = a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_gpr_half(2, true),
                           {a9_nocache(a9_gpr_half(3, true)),
                            a9_nocache(a9_gpr_half(3, true))},
                           0, sm(1));
      p = pack_ok(mov_h_h);
      ASSERT_EQ(p.length, 4u);
      const uint8_t exp2[4] = {0x23, 0x07, 0x01, 0x21};
      EXPECT_EQ(memcmp(p.bytes, exp2, 4), 0);

      auto z16 = a9_mk(AGX_APPLE9_VIR_IMM, a9_dst_gpr_half(18, true), {}, 0);
      p = pack_ok(z16);
      ASSERT_EQ(p.length, 4u);
      const uint8_t exp_z[4] = {0x23, 0x00, 0x40, 0x01};
      EXPECT_EQ(memcmp(p.bytes, exp_z, 4), 0);

      auto imm16 = a9_mk(AGX_APPLE9_VIR_IMM, a9_dst_gpr_half(11, true), {}, 3072);
      p = pack_ok(imm16);
      ASSERT_EQ(p.length, 8u);
      EXPECT_EQ(p.bytes[0], 0xb4);
      EXPECT_EQ(get_bits(p.bytes, 18, 1), 1u); /* dst_hi */
      EXPECT_EQ(p.bytes[4], 0x10);
      EXPECT_EQ(p.bytes[5], 0x04);

      /* Out-of-range 16-bit immediate rejected. */
      pack_fail(a9_mk(AGX_APPLE9_VIR_IMM, a9_dst_gpr_half(1, true), {}, 0x10000u));
   }

   /* 2. 10B 16-bit bitwise ops (IAND/IXOR/IOR) including same-GPR halves. */
   {
      auto and16 = a9_mk(AGX_APPLE9_VIR_IAND, a9_dst_gpr_half(1, true),
                         {a9_gpr_half(2, true), a9_gpr_half(3, false)},
                         0, sm(6));
      auto p = pack_ok(and16);
      ASSERT_EQ(p.length, 10u);
      const uint8_t exp[10] = {0x13, 0x84, 0x27, 0x86, 0x0c, 0x00, 0x00, 0x80, 0x00, 0x00};
      EXPECT_EQ(memcmp(p.bytes, exp, 10), 0);

      /* IOR r2l, r1l, r1h must NOT take MOV4 (different half bits!). */
      auto or_diff_hi = a9_mk(AGX_APPLE9_VIR_IOR, a9_dst_gpr_half(2, false),
                              {a9_gpr_half(1, false), a9_gpr_half(1, true)});
      p = pack_ok(or_diff_hi);
      ASSERT_EQ(p.length, 10u);
      EXPECT_EQ(get_bits(p.bytes, 34, 1), 0u);
      EXPECT_EQ(get_bits(p.bytes, 35, 1), 0u);
      EXPECT_EQ(get_bits(p.bytes, 36, 1), 1u);

      /* 32-bit IAND must reject half sources. */
      pack_fail(a9_mk(AGX_APPLE9_VIR_IAND, a9_dst_gpr(1, 1),
                      {a9_gpr_half(2, true), a9_gpr(3)}));
   }

   /* 3. FP16 ALU (HADD, HMUL, HFMA 8B & 4B compact, HMUL_MIXED, HMIN, FSPECIAL, FSAT). */
   {
      auto hadd = a9_mk(AGX_APPLE9_VIR_HADD, a9_dst_gpr_half(6, true),
                        {a9_gpr_half(11, false), a9_neg(a9_gpr_half(11, true))});
      auto p = pack_ok(hadd);
      ASSERT_EQ(p.length, 6u);
      EXPECT_EQ(get_bits(p.bytes, 3, 1), 1u);  /* dst_hi */
      EXPECT_EQ(get_bits(p.bytes, 8, 1), 0u);  /* src0_hi */
      EXPECT_EQ(get_bits(p.bytes, 24, 1), 1u); /* src1_hi */

      /* HMUL_MIXED uses mixed float2 encoding (b0[0]=1): b0[3]=0 (16b dst),
       * b1[0]=1 (32b src0), b3[0]=0 (16b src1), dst.hi at bit 34, src1.hi at bit 36. */
      auto hmul_m = a9_mk(AGX_APPLE9_VIR_HMUL_MIXED, a9_dst_gpr_half(3, true),
                          {a9_gpr(1), a9_gpr_half(2, true)});
      p = pack_ok(hmul_m);
      ASSERT_EQ(p.length, 6u);
      EXPECT_EQ(get_bits(p.bytes, 0, 1), 1u);  /* mixed float2 mode */
      EXPECT_EQ(get_bits(p.bytes, 3, 1), 0u);  /* 16-bit dst (must not set f32 width bit) */
      EXPECT_EQ(get_bits(p.bytes, 8, 1), 1u);  /* 32-bit src0 */
      EXPECT_EQ(get_bits(p.bytes, 24, 1), 0u); /* 16-bit src1 (must not set f32 width bit) */
      EXPECT_EQ(get_bits(p.bytes, 34, 1), 1u); /* dst_hi */
      EXPECT_EQ(get_bits(p.bytes, 36, 1), 1u); /* src1_hi */

      /* HMUL_MIXED src0 is 32-bit FP32 -> reject half/hi on src0. */
      pack_fail(a9_mk(AGX_APPLE9_VIR_HMUL_MIXED, a9_dst_gpr_half(3, false),
                      {a9_gpr_half(1, true), a9_gpr_half(2, false)}));

      auto hfma8 = a9_mk(AGX_APPLE9_VIR_HFMA, a9_dst_gpr_half(6, true),
                         {a9_gpr_half(11, true), a9_gpr_half(11, false),
                          a9_gpr_half(16, true)});
      p = pack_ok(hfma8);
      ASSERT_EQ(p.length, 8u);
      EXPECT_EQ(get_bits(p.bytes, 3, 1), 1u);
      EXPECT_EQ(get_bits(p.bytes, 8, 1), 1u);
      EXPECT_EQ(get_bits(p.bytes, 24, 1), 0u);
      EXPECT_EQ(get_bits(p.bytes, 40, 1), 1u);

      /* 4B compact HFMA matches full half-reg (r5h = r1h * r2l + r5h). */
      auto hfma4 = a9_mk(AGX_APPLE9_VIR_HFMA, a9_dst_gpr_half(5, true),
                         {a9_gpr_half(1, true), a9_gpr_half(2, false),
                          a9_gpr_half(5, true)});
      p = pack_ok(hfma4);
      ASSERT_EQ(p.length, 4u);
      EXPECT_EQ(get_bits(p.bytes, 3, 1), 1u);
      EXPECT_EQ(get_bits(p.bytes, 8, 1), 1u);
      EXPECT_EQ(get_bits(p.bytes, 24, 1), 0u);

      /* r5h = r1h * r2l + r5l does NOT match (different half!) -> 8B. */
      auto hfma_nomatch = a9_mk(AGX_APPLE9_VIR_HFMA, a9_dst_gpr_half(5, true),
                                {a9_gpr_half(1, true), a9_gpr_half(2, false),
                                 a9_gpr_half(5, false)});
      p = pack_ok(hfma_nomatch);
      ASSERT_EQ(p.length, 8u);

      auto hmin = a9_mk(AGX_APPLE9_VIR_HMIN, a9_dst_gpr_half(16, true),
                        {a9_gpr_half(20, true), a9_gpr_half(7, true)});
      p = pack_ok(hmin);
      ASSERT_EQ(p.length, 6u);
      EXPECT_EQ(get_bits(p.bytes, 3, 1), 1u);
      EXPECT_EQ(get_bits(p.bytes, 35, 1), 1u);
      EXPECT_EQ(get_bits(p.bytes, 36, 1), 1u);

      auto hrcp = a9_mk(AGX_APPLE9_VIR_HRCP, a9_dst_gpr_half(4, true),
                        {a9_gpr_half(3, true)}, 0x02);
      p = pack_ok(hrcp);
      ASSERT_EQ(p.length, 10u);
      EXPECT_EQ(get_bits(p.bytes, 24, 1), 1u);
      EXPECT_EQ(get_bits(p.bytes, 41, 1), 1u);

      /* HRCP_F32 writes FP32 dst -> reject dst.hi. */
      pack_fail(a9_mk(AGX_APPLE9_VIR_HRCP_F32, a9_dst_gpr_half(4, true),
                      {a9_gpr_half(3, true)}, 0x02));

      auto hsat = a9_mk(AGX_APPLE9_VIR_FSAT, a9_dst_gpr_half(4, true),
                        {a9_gpr_half(3, true)});
      hsat.half_op = true;
      p = pack_ok(hsat);
      ASSERT_EQ(p.length, 8u);
      EXPECT_EQ(get_bits(p.bytes, 3, 1), 1u);
      EXPECT_EQ(get_bits(p.bytes, 8, 1), 1u);
   }

   /* 4. Conversions (U16_2F16, F2I16, HALF_CONV, UNPACK_HALF) & GET_SR 16b. */
   {
      auto u16f = a9_mk(AGX_APPLE9_VIR_U16_2F16, a9_dst_gpr_half(22, true),
                        {a9_gpr_half(3, true)});
      auto p = pack_ok(u16f);
      ASSERT_EQ(p.length, 8u);
      EXPECT_EQ(get_bits(p.bytes, 24, 1), 1u);
      EXPECT_EQ(get_bits(p.bytes, 41, 1), 1u);

      auto f2i16 = a9_mk(AGX_APPLE9_VIR_F2I16, a9_dst_gpr_half(6, true),
                         {a9_gpr(4)});
      p = pack_ok(f2i16);
      ASSERT_EQ(p.length, 10u);
      EXPECT_EQ(get_bits(p.bytes, 24, 1), 1u);

      auto uph = a9_mk(AGX_APPLE9_VIR_UNPACK_HALF, a9_dst_gpr(2, 1),
                       {a9_gpr_half(5, true)}, 0);
      p = pack_ok(uph);
      ASSERT_EQ(p.length, 6u);
      EXPECT_EQ(get_bits(p.bytes, 35, 1), 1u);

      auto sr = a9_mk(AGX_APPLE9_VIR_GET_SR, a9_dst_gpr_half(0, true), {}, 0x95, 0, 6);
      sr.u.sr.is_16bit = true;
      p = pack_ok(sr);
      ASSERT_EQ(p.length, 4u);
      const uint8_t exp_sr[4] = {0x04, 0x95, 0x14, 0xa6};
      EXPECT_EQ(memcmp(p.bytes, exp_sr, 4), 0);
   }

   /* 5. IADD 16-bit, SELECT (all 5 hi bits), PREDICATE_COMPARE (6B & 10B). */
   {
      auto iadd16 = a9_mk(AGX_APPLE9_VIR_IADD, a9_dst_gpr_half(1, true),
                          {a9_kill(a9_gpr_half(1, true)),
                           a9_kill(a9_gpr_half(2, false))});
      auto p = pack_ok(iadd16);
      ASSERT_EQ(p.length, 10u);
      EXPECT_EQ(p.bytes[3], 0x03); /* r1h */
      EXPECT_EQ(get_bits(p.bytes, 59, 2), 0u); /* Ds=0 (16-bit) */
      EXPECT_EQ(get_bits(p.bytes, 41, 1), 1u); /* src0_hi */
      EXPECT_EQ(get_bits(p.bytes, 50, 1), 0u); /* src1_hi */

      auto sel16 = a9_mk(AGX_APPLE9_VIR_SELECT, a9_dst_gpr_half(4, true),
                         {a9_gpr_half(1, true), a9_gpr_half(2, true),
                          a9_gpr_half(3, true), a9_gpr_half(5, true)},
                         AGX_APPLE9_SELECT_FLT);
      sel16.half_op = true;
      p = pack_ok(sel16);
      ASSERT_EQ(p.length, 10u);
      EXPECT_EQ(get_bits(p.bytes, 3, 1), 1u);  /* dst_hi */
      EXPECT_EQ(get_bits(p.bytes, 17, 1), 0u); /* Ds=0 */
      EXPECT_EQ(get_bits(p.bytes, 51, 1), 1u); /* src0_hi */
      EXPECT_EQ(get_bits(p.bytes, 52, 1), 1u); /* src1_hi */
      EXPECT_EQ(get_bits(p.bytes, 40, 1), 1u); /* src2_hi */
      EXPECT_EQ(get_bits(p.bytes, 72, 1), 1u); /* src3_hi */

      auto pshort = a9_mk(AGX_APPLE9_VIR_PREDICATE_COMPARE, a9_dst_none(),
                          {a9_gpr_half(1, true), a9_gpr_half(2, true)},
                          AGX_APPLE9_PREDICATE_FLT);
      pshort.half_op = true;
      pshort.u.pred.form = AGX_APPLE9_PREDICATE_FORM_SHORT;
      p = pack_ok(pshort);
      ASSERT_EQ(p.length, 6u);
      EXPECT_EQ(get_bits(p.bytes, 35, 1), 1u);
      EXPECT_EQ(get_bits(p.bytes, 36, 1), 1u);

      auto pext = a9_mk(AGX_APPLE9_VIR_PREDICATE_COMPARE, a9_dst_none(),
                        {a9_gpr_half(1, true), a9_gpr_half(2, false)},
                        AGX_APPLE9_PREDICATE_EXT_FEQ);
      pext.half_op = true;
      pext.u.pred.form = AGX_APPLE9_PREDICATE_FORM_EXTENDED;
      p = pack_ok(pext);
      ASSERT_EQ(p.length, 10u);
      EXPECT_EQ(get_bits(p.bytes, 51, 1), 1u);
      EXPECT_EQ(get_bits(p.bytes, 52, 1), 0u);
   }

   /* 6. Scalar 16-bit DEVICE_LOAD / DEVICE_STORE / SHARED_LOAD / SHARED_STORE. */
   {
      auto dld = a9_mk(AGX_APPLE9_VIR_DEVICE_LOAD, a9_dst_gpr_half(11, true),
                       {a9_gpr(4)}, 1, 0, 6);
      dld.u.mem.bits = 16;
      dld.u.mem.components = 1;
      dld.u.mem.device_load_index_kind = AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
      auto p = pack_ok(dld);
      ASSERT_EQ(p.length, 14u);
      EXPECT_EQ(p.bytes[3], 0x17); /* (11 << 1) | 1 */

      /* 32-bit DEVICE_LOAD must reject dst.hi. */
      dld.u.mem.bits = 32;
      pack_fail(dld);

      auto dst = a9_mk(AGX_APPLE9_VIR_DEVICE_STORE, a9_dst_none(),
                       {a9_gpr_half(6, true), a9_kill(a9_gpr(4))}, 0);
      dst.u.mem.bits = 16;
      dst.u.mem.components = 1;
      p = pack_ok(dst);
      ASSERT_EQ(p.length, 14u);
      EXPECT_EQ(p.bytes[3], 0x0d); /* (6 << 1) | 1 */

      auto sld = a9_mk(AGX_APPLE9_VIR_SHARED_LOAD, a9_dst_gpr_half(5, true),
                       {a9_gpr(1)}, 0, 0, 1);
      sld.u.mem.bits = 16;
      sld.u.mem.components = 1;
      p = pack_ok(sld);
      ASSERT_EQ(p.length, 14u);
      EXPECT_EQ(p.bytes[3], 0x0b);

      auto sst = a9_mk(AGX_APPLE9_VIR_SHARED_STORE, a9_dst_none(),
                       {a9_gpr_half(5, true), a9_gpr(1)}, 0);
      sst.u.mem.bits = 16;
      sst.u.mem.components = 1;
      p = pack_ok(sst);
      ASSERT_EQ(p.length, 14u);
      EXPECT_EQ(p.bytes[3], 0x0b);
   }
}
