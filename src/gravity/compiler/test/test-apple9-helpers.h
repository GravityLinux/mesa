/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef TEST_APPLE9_HELPERS_H
#define TEST_APPLE9_HELPERS_H

#include "agx_apple9_builder.h"
#include "agx_apple9_ir.h"
#include "agx_apple9_machine.h"

#include <gtest/gtest.h>

#include <cassert>
#include <cstring>
#include <initializer_list>
#include <vector>

static inline agx_apple9_vir_instr *
a9_test_instr(const agx_apple9_vir_program *p, unsigned idx)
{
   unsigned cur = 0;
   agx_apple9_foreach_instr_global(p, _b, ins) {
      if (cur++ == idx)
         return ins;
   }
   return nullptr;
}

static inline void
a9_test_cfg_init(agx_apple9_vir_program *p,
                 std::initializer_list<agx_apple9_block *> blocks)
{
   unsigned i = 0;
   for (agx_apple9_block *b : blocks) {
      b->cfg_active = true;
      b->cfg_index = i++;
      b->cfg_succs[0] = b->cfg_succs[1] = nullptr;
      free(b->cfg_preds);
      b->cfg_preds = nullptr;
      b->num_cfg_preds = 0;
      b->loop_header = false;
   }
   p->num_cfg_blocks = i;
}

static inline void
a9_test_cfg_edge(agx_apple9_block *from, agx_apple9_block *to)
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

static inline bool
a9_test_push_abi_src(agx_apple9_vir_program *p, a9_src src)
{
   agx_apple9_block *blk = p->current_block ? p->current_block : p->last_block;
   agx_apple9_vir_instr *ret = blk ? agx_apple9_block_last_instr(blk) : nullptr;
   if (!ret || ret->op != AGX_APPLE9_VIR_ABI_RETURN)
      ret = a9_emit_raw(p, AGX_APPLE9_VIR_ABI_RETURN, 0, nullptr, 0,
                        AGX_APPLE9_ABI_RETURN_KEEP_LIVE);
   if (!ret || !agx_apple9_vir_push_src(ret, src))
      return false;
   agx_apple9_invalidate_uses(p);
   return true;
}

static inline bool
a9_test_set_output(agx_apple9_vir_program *p, uint32_t value)
{
   return a9_test_push_abi_src(p, a9_ssa(value));
}

static inline bool
a9_test_add_abi_output(agx_apple9_vir_program *p, uint32_t value, unsigned gpr)
{
   return a9_test_push_abi_src(p, a9_abi_src(value, gpr));
}

static inline bool
a9_test_emit_abi_return(agx_apple9_vir_program *p)
{
   return agx_apple9_vir_emit_abi_return_srcs(p, nullptr, 0);
}

static inline uint32_t
a9_test_output(const agx_apple9_vir_program *p)
{
   const agx_apple9_vir_instr *ret = nullptr;
   agx_apple9_foreach_instr_global(p, _b, ins) {
      if (ins->op == AGX_APPLE9_VIR_ABI_RETURN && ins->nr_srcs > 0)
         ret = ins;
   }
   if (!ret)
      return AGX_APPLE9_VREG_INVALID;
   a9_src s = a9_src_at(ret, ret->nr_srcs - 1u);
   return a9_src_is_reg(s) ? s.value : AGX_APPLE9_VREG_INVALID;
}

static inline uint32_t
a9_test_emit_split(agx_apple9_vir_program *p, uint32_t src, unsigned comps)
{
   return a9_tuple(p, AGX_APPLE9_VIR_SPLIT, comps, &src, 1, 0);
}

static inline uint32_t
a9_test_emit_mov(agx_apple9_vir_program *p, uint32_t src)
{
   return a9_alu1(p, AGX_APPLE9_VIR_MOV, src, 0);
}

static inline agx_apple9_vir_instr
a9_mk(agx_apple9_vir_opcode op, a9_dst dst,
      std::initializer_list<a9_src> srcs = {}, uint32_t imm = 0,
      uint8_t wait_mask = 0, uint8_t prod_slot = 0)
{
   agx_apple9_vir_instr ins = {};
   ins.op = op;
   ins.dst = dst;
   ins.immediate = imm;
   ins.wait_mask = wait_mask;
   ins.producer_scoreboard_slot = prod_slot;
   for (a9_src s : srcs)
      ins.srcs[ins.nr_srcs++] = s;
   return ins;
}

static inline void
a9_test_pack_one(const agx_apple9_vir_instr &ins,
                 std::initializer_list<uint8_t> expected, const char *label = "")
{
   agx_apple9_packed_instruction packed = {};
   const char *reason = nullptr;
   ASSERT_TRUE(agx_apple9_pack_vir_instruction(&ins, &packed, &reason))
      << label << ": " << (reason ? reason : "");
   ASSERT_EQ(packed.length, expected.size()) << label;
   EXPECT_EQ(memcmp(packed.bytes, expected.begin(), expected.size()), 0) << label;
}

static inline bool
a9_test_expand_and_pack(const agx_apple9_vir_instr *ins, uint8_t *out_bytes,
                        unsigned max_bytes, unsigned *out_len,
                        unsigned *out_instrs, const char **reason)
{
   if (reason)
      *reason = nullptr;
   agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   agx_apple9_block *blk = agx_apple9_block_create(&p);
   agx_apple9_block_begin(&p, blk);
   bool ok = agx_apple9_vir_append_to_block(&p, blk, ins) != nullptr &&
             agx_apple9_expand_pseudos(&p, reason);
   unsigned off = 0, count = 0;
   if (ok) {
      agx_apple9_foreach_instr_global(&p, _b, sub) {
         agx_apple9_packed_instruction packed = {};
         if (!agx_apple9_pack_vir_instruction(sub, &packed, reason) ||
             off + packed.length > max_bytes) {
            ok = false;
            break;
         }
         memcpy(out_bytes + off, packed.bytes, packed.length);
         off += packed.length;
         ++count;
      }
   }
   agx_apple9_vir_finish(&p);
   if (ok) {
      *out_len = off;
      if (out_instrs)
         *out_instrs = count;
   }
   return ok;
}

#endif /* TEST_APPLE9_HELPERS_H */
