/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple9_ir.h"
#include "agx_apple9_ir_priv.h"
#include "apple9_ra_assign.h"
#include "apple9_ra_sched.h"
#include "compiler/nir/nir.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include "util/u_worklist.h"

static struct agx_apple9_vir_instr
apple9_make_wait(unsigned active, bool register_only)
{
   return (struct agx_apple9_vir_instr){
      .op = AGX_APPLE9_VIR_WAIT,
      .dst = a9_dst_none(),
      .immediate = active,
      .wait_register_only = register_only ? 1u : 0u,
      .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
      .wait_mask = 0,
   };
}

/* A slot may be pending on more than one producer when control-flow paths
 * merge. Each path contributes its own producer; waiting covers all of them.
 * A merge beyond the tracked capacity forgets the producers and waits on
 * entry to the block. */
#define APPLE9_PENDING_MERGE 8

/* A slot counts its outstanding operations: native Metal issues up to seven
 * loads and texture reads on one slot and waits for all of them with a
 * single consumer dependency (G13 allows eight). Never exceed seven. */
#define APPLE9_SLOT_SHARE_LIMIT 7

struct apple9_pending {
   /* First instruction in this block that needs any of the producers,
    * or NULL when unknown or outside the block. */
   const struct agx_apple9_vir_instr *first_need;
   /* Stable in-place pointers to issued producers. */
   const struct agx_apple9_vir_instr *producer[APPLE9_PENDING_MERGE];
   /* Unique input instruction index identifying each issued producer. */
   unsigned issue_id[APPLE9_PENDING_MERGE];
   /* The if/else arm (apple9_arms node) that issued each producer. */
   unsigned arm[APPLE9_PENDING_MERGE];
   unsigned latest_issue;
   uint8_t count;
   /* Bit i set when a device fence has issued since producer[i] did. */
   uint8_t fenced_mask;
   bool unknown;
};

/* Pending instructions include fixed producers with no GPR result. Each is
 * stored once, under the slot selected by its machine descriptor. */
struct apple9_completion {
   struct apple9_pending pending[8];
};

/* Apple10 hardware slot 6 is reachable from WAIT8 ALU masks and memory wait
 * codes but not from any standalone wait. It is used as an overflow slot for
 * a load whose first consumer, later in the same block, waits for it in-line,
 * so no drain, merge or legalized wait ever has to name it. */
#define APPLE10_SLOT7 AGX_APPLE10_SCOREBOARD_SLOT_7
#define APPLE10_SLOT7_BIT BITFIELD_BIT(APPLE10_SLOT7 - 1)
#define APPLE9_ALL_SLOTS BITFIELD_MASK(APPLE10_SLOT7)

DEBUG_GET_ONCE_BOOL_OPTION(apple10_slot7, "AGX_APPLE10_SCOREBOARD_SLOT7", false)

/* MESH_CONTROL is hardwired to both slots {1, 2} (mask 0x03);
 * MESH_SUBMIT_{SCALAR,CHANNEL} are hardwired to slot 1 only (mask 0x01). */
static unsigned
apple9_fixed_slot_mask(const struct agx_apple9_vir_instr *ins)
{
   if (ins->op == AGX_APPLE9_VIR_MESH_CONTROL)
      return 0x03u;
   unsigned slot = agx_apple9_instr_fixed_producer_slot(ins);
   assert(slot <= AGX_APPLE9_SCOREBOARD_SLOT_6);
   return slot ? BITFIELD_BIT(slot - 1) : 0u;
}

static bool
apple9_pending_active(const struct apple9_pending *p)
{
   return p->count || p->unknown;
}

static unsigned
apple9_producer_slots(const struct agx_apple9_vir_instr *producer)
{
   assert(producer->producer_scoreboard_slot >= 1 &&
          producer->producer_scoreboard_slot <= APPLE10_SLOT7);
   unsigned fixed = apple9_fixed_slot_mask(producer);
   return fixed ? fixed : BITFIELD_BIT(producer->producer_scoreboard_slot - 1);
}

/* Return the canonical pending slots that conflict with a new reservation.
 * U0 reserves both selectors until either completes it; this never aliases
 * unrelated ordinary slot-1 and slot-2 producers. Unknown joins are drained
 * before issuing any instruction in the block. */
static unsigned
apple9_conflicting_slots(const struct apple9_completion *state, unsigned slots)
{
   unsigned conflicts = 0;
   for (unsigned slot = 1; slot <= APPLE10_SLOT7; ++slot) {
      const struct apple9_pending *p = &state->pending[slot];
      bool conflict = p->unknown && (slots & BITFIELD_BIT(slot - 1));
      for (unsigned i = 0; i < p->count; ++i)
         conflict |= (slots & apple9_producer_slots(p->producer[i])) != 0;
      if (conflict)
         conflicts |= BITFIELD_BIT(slot - 1);
   }
   return conflicts;
}

/* Apply an actual input wait, folded or standalone, to each producer. At a
 * join, slot 1 may contain MESH_CONTROL on one path and an ordinary load on
 * another: waiting on slot 2 clears only MESH_CONTROL from slot 1. */
static void
apple9_complete(struct apple9_completion *state, unsigned mask)
{
   u_foreach_bit(bit, mask & APPLE9_ALL_SLOTS)
      state->pending[bit + 1] = (struct apple9_pending){0};
   if ((mask & 0x03u) == 0x02u) {
      struct apple9_pending *p = &state->pending[1];
      uint8_t count = 0;
      uint8_t new_fenced = 0;
      for (unsigned i = 0; i < p->count; ++i) {
         if (p->producer[i]->op == AGX_APPLE9_VIR_MESH_CONTROL)
            continue;
         p->issue_id[count] = p->issue_id[i];
         if (p->fenced_mask & BITFIELD_BIT(i))
            new_fenced |= (uint8_t)BITFIELD_BIT(count);
         p->arm[count] = p->arm[i];
         p->producer[count++] = p->producer[i];
      }
      p->count = count;
      p->fenced_mask = new_fenced;
   }
}

static inline bool
a9_range_overlaps(enum a9_loc_kind k1, unsigned lo1, unsigned n1,
                  enum a9_loc_kind k2, unsigned lo2, unsigned n2)
{
   return n1 && n2 && k1 == k2 && lo1 < lo2 + n2 && lo2 < lo1 + n1;
}

static inline bool
a9_instr_write_range(const struct agx_apple9_vir_instr *ins,
                     enum a9_loc_kind *kind, unsigned *lo, unsigned *n)
{
   /* A discarding SAVE destroys its source just as a destination write would.
    * A retaining SAVE leaves its source intact. */
   if (ins->op == AGX_APPLE9_VIR_SPILL_STORE && ins->nr_srcs >= 1 &&
       a9_src_at(ins, 0).kill) {
      struct a9_src s0 = a9_src_at(ins, 0);
      *kind = (enum a9_loc_kind)s0.kind;
      *lo = s0.value;
      *n = 1;
      return true;
   }
   if (!a9_dst_valid(ins->dst))
      return false;
   *kind = ins->dst.kind;
   *lo = ins->dst.value;
   *n = ins->dst.comps;
   return true;
}

static inline bool
a9_producer_matches_src(const struct agx_apple9_vir_instr *prod,
                        const struct agx_apple9_vir_instr *ins, unsigned s)
{
   struct a9_src src = a9_src_at(ins, s);
   return a9_src_is_reg(src) && a9_dst_valid(prod->dst) &&
          a9_range_overlaps(prod->dst.kind, prod->dst.value, prod->dst.comps,
                            (enum a9_loc_kind)src.kind, src.value,
                            agx_apple9_src_pub_width(ins, s));
}

/* Whether every pending producer in `p` is a plain device/shared/private load
 * (never a texture, atomic, store, spill fill, publication, or unknown join).
 * On Apple10 (G17G), standalone waits covering only such loads use the fast
 * register-only form (0x07) unless guarding a barrier/fence. */
static bool
apple9_pending_register_loads(const struct apple9_pending *p)
{
   if (p->unknown || p->count == 0)
      return false;
   for (unsigned i = 0; i < p->count; ++i) {
      const struct agx_apple9_vir_instr *prod = p->producer[i];
      if (prod->spill_access)
         return false;
      if (prod->op != AGX_APPLE9_VIR_DEVICE_LOAD &&
          prod->op != AGX_APPLE9_VIR_SHARED_LOAD &&
          prod->op != AGX_APPLE9_VIR_PRIVATE_LOAD)
         return false;
   }
   return true;
}

static bool
apple9_mask_register_only(enum agx_arch arch,
                          const struct apple9_completion *state,
                          unsigned mask, bool before_barrier)
{
   if (arch != AGX_ARCH_APPLE10 || before_barrier)
      return false;
   bool any = false, reg_only = true;
   u_foreach_bit(bit, mask & APPLE9_ALL_SLOTS) {
      if (apple9_pending_active(&state->pending[bit + 1])) {
         any = true;
         reg_only &= apple9_pending_register_loads(&state->pending[bit + 1]);
      }
   }
   return any && reg_only;
}

/* Wait for every slot in the mask with one standalone WAIT. Its operand is
 * the slot mask itself; it reads and writes no register. */
static bool
apple9_retire(struct agx_apple9_vir_program *program,
              struct agx_apple9_block *block,
              struct agx_apple9_vir_instr *before,
              struct apple9_completion *state, unsigned mask,
              bool before_barrier, unsigned *emitted_count,
              struct agx_apple9_vir_instr **last_emitted)
{
   struct apple9_pending *pending = state->pending;
   unsigned active = 0;
   u_foreach_bit(bit, mask) {
      if (apple9_pending_active(&pending[bit + 1]))
         active |= BITFIELD_BIT(bit);
   }
   if (!active)
      return true;
   bool reg_only =
      apple9_mask_register_only(program->arch, state, active, before_barrier);
   struct agx_apple9_vir_instr wait = apple9_make_wait(active, reg_only);
   struct agx_apple9_vir_instr *inserted =
      before ? agx_apple9_vir_insert_before(program, before, &wait)
             : agx_apple9_vir_append_to_block(program, block, &wait);
   if (!inserted)
      return false;
   (*emitted_count)++;
   if (last_emitted)
      *last_emitted = inserted;
   apple9_complete(state, active);
   return true;
}

static bool
apple9_completion_barrier(const struct agx_apple9_vir_instr *ins, bool drain)
{
   if (ins->op == AGX_APPLE9_VIR_ABI_RETURN || ins->op == AGX_APPLE9_VIR_HALT)
      return true;
   if (ins->op == AGX_APPLE9_VIR_TILE_FENCE && ins->u.fence.block_store &&
       ins->immediate == 0x300)
      return false;
   if (agx_apple9_vir_after_logical_end(ins)) {
      return drain ||
             agx_apple9_vir_opcode_has_prop((enum agx_apple9_vir_opcode)ins->op,
                                            AGX_APPLE9_VIR_PROP_LOOP_CONTROL);
   }
   return agx_apple9_instr_requires_prior_completion(ins);
}

/* Hazards on shared execution resources rather than on a lane's registers or
 * memory: they hold however the producer's and consumer's lanes relate. */
static bool
apple9_resource_hazard(const struct agx_apple9_vir_instr *ins,
                       const struct agx_apple9_vir_instr *producer)
{
   /* T8132 r6 isolates the first channel submit as U0's publication consumer.
    * The post-U0 store is not a consumer. A/B are read at issue, so ordinary
    * register reuse must not manufacture an earlier publication deadline. */
   if (producer->op == AGX_APPLE9_VIR_MESH_CONTROL &&
       ins->op == AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL)
      return true;
   if (ins->op == AGX_APPLE9_VIR_TILE_FENCE && ins->u.fence.block_store &&
       ins->immediate == 0x300)
      return producer->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE;
   return false;
}

static inline bool
a9_is_spill_mem(const struct agx_apple9_vir_instr *ins, bool *is_store)
{
   if (ins->op == AGX_APPLE9_VIR_SPILL_STORE ||
       (ins->spill_access && ins->op == AGX_APPLE9_VIR_PRIVATE_STORE)) {
      *is_store = true;
      return true;
   }
   if (ins->op == AGX_APPLE9_VIR_SPILL_LOAD ||
       (ins->spill_access && ins->op == AGX_APPLE9_VIR_PRIVATE_LOAD)) {
      *is_store = false;
      return true;
   }
   return false;
}

/* Hazards on a lane's own registers and memory. */
static bool
apple9_lane_hazard(const struct agx_apple9_vir_instr *ins,
                   const struct agx_apple9_vir_instr *producer)
{
   enum a9_loc_kind wkind;
   unsigned wlo, wn;
   if (a9_instr_write_range(ins, &wkind, &wlo, &wn)) {
      if (a9_dst_valid(producer->dst) &&
          a9_range_overlaps(wkind, wlo, wn, producer->dst.kind,
                            producer->dst.value, producer->dst.comps))
         return true;
      /* Includes texture and image-store parameter publications, which remain
       * borrowed until completion, and scratch SAVE's destructive input.
       * Bindless index GPRs (A9_LOC_GPR) for image stores and texture samples
       * are read at issue, like device-load address/index GPRs. */
      if (!agx_apple9_instr_reads_sources_at_issue(producer)) {
         for (unsigned s = 0; s < producer->nr_srcs; ++s) {
            struct a9_src psrc = a9_src_at(producer, s);
            if (!a9_src_is_reg(psrc))
               continue;
            if ((producer->op == AGX_APPLE9_VIR_IMAGE_STORE ||
                 producer->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) &&
                psrc.kind == A9_LOC_GPR)
               continue;
            if (a9_range_overlaps(wkind, wlo, wn, (enum a9_loc_kind)psrc.kind,
                                  psrc.value,
                                  agx_apple9_src_pub_width(producer, s)))
               return true;
         }
      }
   }
   bool ins_store, prod_store;
   if (a9_is_spill_mem(ins, &ins_store) &&
       a9_is_spill_mem(producer, &prod_store) &&
       ins->immediate == producer->immediate && (ins_store || prod_store))
      return true;
   /* Bindings name distinct buffers; global addresses may alias each other. */
   if ((ins->op == AGX_APPLE9_VIR_DEVICE_STORE ||
        ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) &&
       (producer->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
        producer->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) &&
       ins->u.mem.global == producer->u.mem.global &&
       (ins->u.mem.global || ins->immediate == producer->immediate))
      return true;
   if (ins->op == AGX_APPLE9_VIR_IMAGE_STORE &&
       producer->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE)
      return true;
   if (ins->op == AGX_APPLE9_VIR_PRIVATE_STORE &&
       producer->op == AGX_APPLE9_VIR_PRIVATE_LOAD)
      return true;
   if ((ins->op == AGX_APPLE9_VIR_SHARED_STORE ||
        ins->op == AGX_APPLE9_VIR_LOCAL_STORE ||
        ins->op == AGX_APPLE9_VIR_SHARED_ATOMIC) &&
       (producer->op == AGX_APPLE9_VIR_SHARED_LOAD ||
        producer->op == AGX_APPLE9_VIR_SHARED_ATOMIC))
      return true;
   return ins->op == AGX_APPLE9_VIR_SHARED_LOAD &&
          producer->op == AGX_APPLE9_VIR_SHARED_ATOMIC;
}

static bool
apple9_is_image_write_fence(const struct agx_apple9_vir_instr *ins)
{
   return ins->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
          (ins->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE ||
           ins->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE_FS ||
           ins->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP ||
           ins->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP_MEM);
}

/* Producer classes a completion barrier leaves pending. Loop control and
 * drained block ends wait for everything, as do unspecialized fences. On
 * Apple10 (G17G), DEVICE_FENCE drains all pending producers unconditionally. */
static unsigned
apple9_completion_exempt(enum agx_arch arch,
                         const struct agx_apple9_vir_instr *ins)
{
   if (agx_apple9_vir_after_logical_end(ins) || agx_apple9_vir_is_pseudo(ins))
      return 0;
   if (ins->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER &&
       ins->immediate == AGX_APPLE9_WORKGROUP_BARRIER_DEVICE) {
      /* Drain prior device reads/atomics before the workgroup device barrier
       * so release/acquire message passing never lets an in-flight read cross
       * the rendezvous. */
      return 0;
   }
   if (ins->op == AGX_APPLE9_VIR_DEVICE_FENCE) {
      if (arch == AGX_ARCH_APPLE10)
         return 0;
      if (apple9_is_image_write_fence(ins)) {
         /* FENCE_IMAGE_WRITE waits on IMAGE_STORE slots via its own 6-bit
          * wait_mask without a standalone WAIT; unrelated memory and
          * publications stay pending while texture reads drain. */
         return AGX_APPLE9_COMPLETION_MEMORY |
                AGX_APPLE9_COMPLETION_PUBLICATION |
                AGX_APPLE9_COMPLETION_IMAGE_STORE;
      }
      switch (ins->immediate) {
      case AGX_APPLE9_FENCE_DEVICE:
         return AGX_APPLE9_COMPLETION_MEMORY;
      case AGX_APPLE9_FENCE_TEX_INVALIDATE:
      case AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP:
      case AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP_MEM:
         return AGX_APPLE9_COMPLETION_MEMORY | AGX_APPLE9_COMPLETION_PUBLICATION;
      default:
         return 0;
      }
   }
   return agx_apple9_vir_opcode_info(ins->op)->prior_completion_exempt;
}

/* Acquire ordering: a device read (plain load or returning atomic) still
 * pending when a device fence issued must complete before a later device read
 * is performed, or that read may observe memory older than the earlier one
 * did (message passing through the fence). */
static bool
apple9_acquire_hazard(const struct agx_apple9_vir_instr *ins,
                      const struct agx_apple9_vir_instr *producer)
{
   const bool is_acquire_read =
      producer->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
      (producer->op == AGX_APPLE9_VIR_DEVICE_ATOMIC &&
       !producer->u.mem.atomic_discard) ||
      producer->op == AGX_APPLE9_VIR_SHARED_LOAD ||
      producer->op == AGX_APPLE9_VIR_SHARED_ATOMIC;
   if (!is_acquire_read)
      return false;
   return ins->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
          ins->op == AGX_APPLE9_VIR_DEVICE_STORE ||
          ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC ||
          ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE ||
          ins->op == AGX_APPLE9_VIR_IMAGE_STORE ||
          ins->op == AGX_APPLE9_VIR_SHARED_LOAD ||
          ins->op == AGX_APPLE9_VIR_SHARED_STORE ||
          ins->op == AGX_APPLE9_VIR_LOCAL_STORE ||
          ins->op == AGX_APPLE9_VIR_SHARED_ATOMIC;
}

/* The if/else arms of the linear program. Node 0 is outside every region;
 * each other node is one arm (0 = then, 1 = else) of a push/else/pop region,
 * nested in its parent node. An asynchronous result writes only the lanes
 * active when it issued, so a producer in one arm of a region and an
 * instruction in the other arm act on disjoint lanes: native Metal issues a
 * sample into the same register in both arms with the first still pending. */
struct apple9_arm {
   unsigned parent, region;
   uint8_t arm;
};

struct apple9_arms {
   struct apple9_arm *node;
   unsigned *of; /* node of each input instruction */
};

static bool
apple9_build_arms(const struct agx_apple9_vir_program *program,
                  struct apple9_arms *arms)
{
   arms->node = calloc(program->instruction_count + 1, sizeof(*arms->node));
   arms->of = calloc(MAX2(program->instruction_count, 1), sizeof(*arms->of));
   if (!arms->node || !arms->of)
      return false;
   unsigned nodes = 1, regions = 0, current = 0;
   agx_apple9_foreach_instr_global(program, _b, ins) {
      arms->of[ins->index] = current;
      switch (ins->op) {
      case AGX_APPLE9_VIR_EXEC_MASK_PUSH:
         arms->node[nodes] = (struct apple9_arm){current, ++regions, 0};
         current = nodes++;
         break;
      case AGX_APPLE9_VIR_EXEC_MASK_ELSE:
         /* Without a then arm to pair with, give up on disjointness. */
         if (!current || arms->node[current].arm)
            goto unstructured;
         arms->node[nodes] = (struct apple9_arm){
            arms->node[current].parent, arms->node[current].region, 1};
         current = nodes++;
         break;
      case AGX_APPLE9_VIR_EXEC_MASK_POP:
         if (!current)
            goto unstructured;
         current = arms->node[current].parent;
         break;
      default:
         break;
      }
   }
   return true;
unstructured:
   memset(arms->of, 0, program->instruction_count * sizeof(*arms->of));
   return true;
}

static inline bool
apple9_masked_writeback(const struct agx_apple9_vir_instr *ins)
{
   return !agx_apple9_instr_fixed_producer_slot(ins) &&
          agx_apple9_vir_opcode_has_prop((enum agx_apple9_vir_opcode)ins->op,
                                         AGX_APPLE9_VIR_PROP_MASKED_WRITEBACK);
}

static bool
apple9_arms_disjoint(const struct apple9_arms *arms, unsigned a, unsigned b)
{
   for (unsigned x = a; x; x = arms->node[x].parent) {
      for (unsigned y = b; y; y = arms->node[y].parent) {
         if (arms->node[x].region == arms->node[y].region)
            return arms->node[x].arm != arms->node[y].arm;
      }
   }
   return false;
}

static bool
apple9_producer_needs_wait(const struct agx_apple9_vir_instr *ins,
                           const struct agx_apple9_vir_instr *prod,
                           bool barrier, unsigned exempt, bool fenced,
                           const struct apple9_arms *arms,
                           unsigned prod_arm, unsigned ins_arm)
{
   if (barrier) {
      if (!(exempt & agx_apple9_instr_completion_class(prod)))
         return true;
      /* TILE_ACCESS exempts plain async loads, never returning atomics. */
      if (ins->op == AGX_APPLE9_VIR_TILE_ACCESS &&
          (prod->op == AGX_APPLE9_VIR_DEVICE_ATOMIC ||
           prod->op == AGX_APPLE9_VIR_SHARED_ATOMIC))
         return true;
      /* Workgroup execution barriers (0x0961 SHARED and 0x0941 NONE; 0x0885
       * DEVICE already sets exempt = 0) synchronize warps in the same
       * workgroup. Any pending shared or device load/atomic must complete
       * before entering the rendezvous so another warp exiting the barrier
       * cannot overwrite memory while the read or atomic is still in flight
       * (cross-warp WAR/RAW/WAW). Thread-private GET_SR, PRIVATE_LOAD, and
       * SPILL_{LOAD,STORE} remain exempt. */
      if (ins->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER &&
          (prod->op == AGX_APPLE9_VIR_SHARED_LOAD ||
           prod->op == AGX_APPLE9_VIR_SHARED_ATOMIC ||
           prod->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
           prod->op == AGX_APPLE9_VIR_DEVICE_ATOMIC))
         return true;
   }
   if (apple9_resource_hazard(ins, prod))
      return true;
   /* Two masked writebacks from opposite arms of a region may target the same
    * register while the first is pending (k19, k20). Nothing else crosses arms:
    * an ALU write over another arm's pending load has no such evidence and
    * failed memory_model.message_passing intermittently on T8132. */
   if (!(apple9_masked_writeback(prod) && apple9_masked_writeback(ins) &&
         apple9_arms_disjoint(arms, prod_arm, ins_arm)) &&
       apple9_lane_hazard(ins, prod))
      return true;
   if (fenced && apple9_acquire_hazard(ins, prod))
      return true;
   for (unsigned s = 0; s < ins->nr_srcs; ++s) {
      if (a9_producer_matches_src(prod, ins, s))
         return true;
   }
   return false;
}

static bool
apple9_pending_needs_wait(const struct agx_apple9_vir_instr *ins,
                          const struct apple9_pending *p, bool barrier,
                          unsigned exempt, const struct apple9_arms *arms,
                          unsigned arm)
{
   if (!apple9_pending_active(p))
      return false;
   if (p->unknown)
      return true;
   for (unsigned i = 0; i < p->count; ++i) {
      if (apple9_producer_needs_wait(ins, p->producer[i], barrier, exempt,
                                     (p->fenced_mask & BITFIELD_BIT(i)) != 0,
                                     arms, p->arm[i], arm))
         return true;
   }
   return false;
}

/* Add one path's pending producers to a successor's entry state. */
static void
apple9_merge_pending(struct apple9_completion *to_state,
                     const struct apple9_completion *from_state)
{
   struct apple9_pending *to = to_state->pending;
   const struct apple9_pending *from = from_state->pending;
   for (unsigned slot = 1; slot <= APPLE10_SLOT7; ++slot) {
      struct apple9_pending *t = &to[slot];
      const struct apple9_pending *f = &from[slot];
      t->unknown |= f->unknown;
      t->latest_issue = MAX2(t->latest_issue, f->latest_issue);
      t->first_need = NULL;
      for (unsigned i = 0; i < f->count; ++i) {
         bool f_fenced = (f->fenced_mask & BITFIELD_BIT(i)) != 0;
         bool present = false;
         for (unsigned j = 0; j < t->count; ++j) {
            if (t->issue_id[j] == f->issue_id[i]) {
               if (f_fenced)
                  t->fenced_mask |= (uint8_t)BITFIELD_BIT(j);
               present = true;
               break;
            }
         }
         if (present)
            continue;
         if (t->count == APPLE9_PENDING_MERGE) {
            t->unknown = true;
         } else {
            unsigned idx = t->count++;
            t->issue_id[idx] = f->issue_id[i];
            if (f_fenced)
               t->fenced_mask |= (uint8_t)BITFIELD_BIT(idx);
            else
               t->fenced_mask &= (uint8_t)~BITFIELD_BIT(idx);
            t->arm[idx] = f->arm[i];
            t->producer[idx] = f->producer[i];
         }
      }
      if (t->unknown) {
         t->count = 0;
         t->fenced_mask = 0;
      }
   }
}

/* Producers that may share a counting slot with each other. Publications
 * share only with other publications (never mixing with memory/texture slots).
 * Fixed producers keep their hardware slots to themselves. */
static inline bool
apple9_shares_slot(const struct agx_apple9_vir_instr *ins)
{
   return !agx_apple9_instr_fixed_producer_slot(ins) &&
          (a9_dst_is_pub(ins->dst) ||
           agx_apple9_vir_opcode_has_prop((enum agx_apple9_vir_opcode)ins->op,
                                          AGX_APPLE9_VIR_PROP_SHARES_SLOT));
}

static inline bool
apple9_is_acquire_fence(const struct agx_apple9_vir_instr *ins)
{
   return ins->op == AGX_APPLE9_VIR_DEVICE_FENCE ||
          (ins->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER &&
           ins->immediate == AGX_APPLE9_WORKGROUP_BARRIER_DEVICE);
}

/* The first instruction after `after` in the same block that needs the
 * producer's completion, by the same tests the scheduler applies, or NULL. */
static const struct agx_apple9_vir_instr *
apple9_first_need(enum agx_arch arch, const struct agx_apple9_vir_instr *after,
                  const struct agx_apple9_vir_instr *producer, bool drain,
                  const struct apple9_arms *arms, unsigned prod_arm)
{
   bool fenced = false;
   unsigned step = 0;
   for (const struct agx_apple9_vir_instr *ins = agx_apple9_instr_next(after);
        ins && step < 512; ins = agx_apple9_instr_next(ins), ++step) {
      if (ins->op == AGX_APPLE9_VIR_WAIT ||
          ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
         continue;
      const bool barrier = apple9_completion_barrier(ins, drain);
      const unsigned exempt = barrier ? apple9_completion_exempt(arch, ins) : 0;
      if (apple9_producer_needs_wait(ins, producer, barrier, exempt, fenced,
                                     arms, prod_arm, arms->of[ins->index]))
         return ins;
      fenced |= apple9_is_acquire_fence(ins);
   }
   return NULL;
}

/* Slots that fixed-slot producers issued after `after` before `stop` (or block
 * end) will claim. A free slot chosen for an ordinary producer should not be
 * one of them, or the fixed producer must retire it first. */
static unsigned
apple9_fixed_slots_ahead(const struct agx_apple9_vir_instr *after,
                         const struct agx_apple9_vir_instr *stop)
{
   unsigned slots = 0;
   unsigned step = 0;
   for (const struct agx_apple9_vir_instr *ins = agx_apple9_instr_next(after);
        ins && ins != stop && step < 512;
        ins = agx_apple9_instr_next(ins), ++step) {
      slots |= apple9_fixed_slot_mask(ins);
   }
   return slots;
}

/* Whether a sharing producer can be added to the slot without retiring it. */
static bool
apple9_slot_joinable(const struct apple9_completion *state, unsigned slot,
                     bool for_pub)
{
   const struct apple9_pending *p = &state->pending[slot];
   if (!p->count || p->unknown || p->count >= APPLE9_SLOT_SHARE_LIMIT)
      return false;
   for (unsigned i = 0; i < p->count; ++i) {
      if (!apple9_shares_slot(p->producer[i]) ||
          a9_dst_is_pub(p->producer[i]->dst) != for_pub)
         return false;
   }
   return apple9_conflicting_slots(state, BITFIELD_BIT(slot - 1)) ==
          BITFIELD_BIT(slot - 1);
}

static bool
apple9_contiguous_vary_stores(const struct agx_apple9_vir_instr *a,
                              const struct agx_apple9_vir_instr *b)
{
   if (!a || !b)
      return false;
   if (a->op != AGX_APPLE9_VIR_VARY_STORE ||
       b->op != AGX_APPLE9_VIR_VARY_STORE)
      return false;
   if (a == b)
      return true;
   const struct agx_apple9_vir_instr *lo = a->index < b->index ? a : b;
   const struct agx_apple9_vir_instr *hi = a->index < b->index ? b : a;
   for (const struct agx_apple9_vir_instr *k = agx_apple9_instr_next_global(lo);
        k && k != hi; k = agx_apple9_instr_next_global(k)) {
      if (k->op != AGX_APPLE9_VIR_VARY_STORE)
         return false;
   }
   return true;
}

/* Choose a slot to join for a sharing producer first needed at need. With
 * free slots, only a slot whose first need is the same instruction, a scalar
 * publication batch consumed by a contiguous VARY_STORE burst, or whose
 * producers all issued in the other arm of an enclosing if/else: those are
 * alternatives on disjoint lanes that merge after it, so the consumer of the
 * merged value waits once for both (native Metal tags both arms' samples
 * alike).
 * When every slot is occupied, joining still beats retiring a slot now:
 * prefer the slot needed soonest at or after need (older producers are
 * waited for slightly early), else the one needed latest. */
static unsigned
apple9_join_slot(const struct apple9_completion *state,
                 const struct agx_apple9_vir_instr *need,
                 bool exhausted, const struct apple9_arms *arms, unsigned arm,
                 bool for_pub)
{
   unsigned best = 0;
   const unsigned need_idx = need ? need->index : UINT_MAX;
   for (unsigned slot = 1; slot <= 6; ++slot) {
      if (!apple9_slot_joinable(state, slot, for_pub))
         continue;
      const struct apple9_pending *p = &state->pending[slot];
      const struct agx_apple9_vir_instr *other = p->first_need;
      if (!exhausted) {
         if (need && other == need)
            return slot;
         if (for_pub && apple9_contiguous_vary_stores(other, need))
            return slot;
         bool alternatives = true;
         for (unsigned i = 0; i < p->count; ++i)
            alternatives &= apple9_arms_disjoint(arms, p->arm[i], arm);
         if (alternatives)
            return slot;
         continue;
      }
      if (!best) {
         best = slot;
         continue;
      }
      const unsigned other_idx = other ? other->index : UINT_MAX;
      const struct agx_apple9_vir_instr *cur = state->pending[best].first_need;
      const unsigned cur_idx = cur ? cur->index : UINT_MAX;
      bool after = other_idx >= need_idx, best_after = cur_idx >= need_idx;
      if (after != best_after ? after
                              : after ? other_idx < cur_idx : other_idx > cur_idx)
         best = slot;
   }
   return best;
}

/* Whether a producer may take Apple10 slot 7 instead of joining a full slot
 * or evicting one. Its first consumer must be in this block and wait for it
 * in-line; both must encode the slot, checked by packing them. */
static bool
apple10_slot7_eligible(enum agx_arch arch,
                       const struct apple9_completion *state,
                       const struct agx_apple9_vir_instr *ins,
                       const struct agx_apple9_vir_instr *need)
{
   if (!need || apple9_pending_active(&state->pending[APPLE10_SLOT7]))
      return false;
   switch (ins->op) {
   case AGX_APPLE9_VIR_DEVICE_LOAD:
   case AGX_APPLE9_VIR_SHARED_LOAD:
   case AGX_APPLE9_VIR_PRIVATE_LOAD:
   case AGX_APPLE9_VIR_TEXTURE_SAMPLE:
      break;
   default:
      return false;
   }
   if (ins->spill_access || !a9_dst_is_gpr(ins->dst) ||
       agx_apple9_instr_fixed_producer_slot(ins))
      return false;
   if (need->op == AGX_APPLE9_VIR_DEVICE_FENCE ||
       agx_apple9_vir_is_identity_ior(need) ||
       agx_apple9_encodable_wait_kind_arch(need, arch) == AGX_APPLE9_WAIT_NONE)
      return false;

   struct agx_apple9_packed_instruction packed;
   struct agx_apple9_vir_instr probe = *ins;
   probe.producer_scoreboard_slot = APPLE10_SLOT7;
   if (!agx_apple9_pack_vir_instruction_arch(&probe, arch, &packed, NULL))
      return false;
   probe = *need;
   probe.wait_mask = APPLE10_SLOT7_BIT;
   probe.wait_register_only = 0;
   return agx_apple9_pack_vir_instruction_arch(&probe, arch, &packed, NULL);
}

static bool
apple10_instr_touches_gpr_range(const struct agx_apple9_vir_instr *ins,
                                unsigned base, unsigned count)
{
   if (a9_dst_is_gpr(ins->dst) &&
       a9_range_overlaps(A9_LOC_GPR, ins->dst.value, ins->dst.comps,
                         A9_LOC_GPR, base, count))
      return true;
   for (unsigned s = 0; s < ins->nr_srcs; ++s) {
      struct a9_src src = a9_src_at(ins, s);
      if (a9_src_is_gpr(src) && src.value >= base && src.value < base + count)
         return true;
   }
   return false;
}

void
apple10_mark_mma16_chains(struct agx_apple9_vir_program *program)
{
   if (!program)
      return;
   agx_apple9_foreach_block(program, block) {
      agx_apple9_foreach_instr_in_block(block, ins) {
         if (ins->op != AGX_APPLE9_VIR_MMA16)
            continue;
         ins->u.mma16.chain = false;
         if (!ins->u.mma16.accumulate || !a9_dst_is_gpr(ins->dst))
            continue;
         const unsigned d = ins->dst.value;
         for (struct agx_apple9_vir_instr *next = agx_apple9_instr_next(ins);
              next; next = agx_apple9_instr_next(next)) {
            if (!apple10_instr_touches_gpr_range(next, d, 8u))
               continue;
            if (next->op == AGX_APPLE9_VIR_MMA16 && next->u.mma16.accumulate &&
                a9_dst_is_gpr(next->dst) && next->dst.value == d) {
               const unsigned ab_srcs = agx_apple10_mma16_a_words(next) +
                                        agx_apple10_mma16_b_words(next);
               bool ab_overlap = false;
               for (unsigned s = 0; s < ab_srcs && s < next->nr_srcs; ++s) {
                  struct a9_src src = a9_src_at(next, s);
                  if (a9_src_is_gpr(src) && src.value >= d && src.value < d + 8u)
                     ab_overlap = true;
               }
               if (!ab_overlap)
                  ins->u.mma16.chain = true;
            }
            break;
         }
      }
   }
}

bool
agx_apple9_legalize_waits(struct agx_apple9_vir_program *program,
                          const char **reason)
{
   if (reason)
      *reason = NULL;
   if (!program)
      return true;

   agx_apple9_foreach_block(program, block) {
      agx_apple9_foreach_instr_in_block_safe(block, ins) {
         if (ins->op == AGX_APPLE9_VIR_WAIT) {
            struct agx_apple9_vir_instr *prev = agx_apple9_instr_prev(ins);
            if (prev && prev->op == AGX_APPLE9_VIR_WAIT) {
               prev->immediate |= ins->immediate;
               prev->wait_register_only &= ins->wait_register_only;
               agx_apple9_vir_remove(program, ins);
            }
            continue;
         }

         const uint8_t mask = ins->wait_mask;
         const bool reg_only =
            (program->arch == AGX_ARCH_APPLE10) && ins->wait_register_only;
         ins->wait_register_only = 0;
         if (!mask)
            continue;
         const uint8_t slots =
            program->arch == AGX_ARCH_APPLE10 ? APPLE9_ALL_SLOTS : BITFIELD_MASK(6);
         if (mask & ~slots) {
            if (reason)
               *reason = "Apple9 instruction wait_mask exceeds the scoreboard slots";
            return false;
         }

         const enum agx_apple9_wait_kind kind =
            agx_apple9_encodable_wait_kind_arch(ins, program->arch);
         const bool fits =
            kind == AGX_APPLE9_WAIT_MASK ||
            (kind == AGX_APPLE9_WAIT_INDEX && util_bitcount(mask) <= 1);
         if (fits)
            continue;

         /* No standalone wait names Apple10 slot 7: keep it in-line. */
         const uint8_t keep = mask & APPLE10_SLOT7_BIT;
         if (keep && kind != AGX_APPLE9_WAIT_INDEX) {
            if (reason)
               *reason = "Apple10 slot 7 wait must stay on its consumer";
            return false;
         }

         struct agx_apple9_vir_instr *prev = agx_apple9_instr_prev(ins);
         if (prev && prev->op == AGX_APPLE9_VIR_WAIT) {
            prev->immediate |= mask & ~keep;
            prev->wait_register_only &= reg_only ? 1u : 0u;
         } else {
            struct agx_apple9_vir_instr wait =
               apple9_make_wait(mask & ~keep, reg_only);
            if (!agx_apple9_vir_insert_before(program, ins, &wait)) {
               program->error = AGX_COMPILE_OOM;
               if (reason)
                  *reason = "out of memory legalizing Apple9 instruction wait_mask";
               return false;
            }
         }
         ins->wait_mask = keep;
      }
   }
   return true;
}

/* Deferred Apple10 storage image-store join tracking. */
struct apple10_join_state {
   uint32_t pub;    /* publications 0..31 still borrowed by a store */
   uint64_t gpr[2]; /* GPR sources still borrowed by a store */
   bool unfenced;   /* writeonly store's texture fence is still owed */
};

enum apple10_join_kind {
   APPLE10_JOIN_NONE,
   APPLE10_JOIN_REGISTERS,
   APPLE10_JOIN_FULL,
   APPLE10_JOIN_AFTER_STORE,
};

static void
apple10_join_add_store(struct apple10_join_state *st,
                       const struct agx_apple9_vir_instr *ins)
{
   const unsigned pub_count = agx_apple9_image_store_pub_count(ins);
   st->unfenced = true;
   if (ins->nr_srcs > 0 && a9_src_is_pub(a9_src_at(ins, 0))) {
      const unsigned base = a9_src_at(ins, 0).value;
      if (base < 32)
         st->pub |= (uint32_t)(BITFIELD64_MASK(pub_count) << base);
   }
   for (unsigned s = pub_count; s < ins->nr_srcs; ++s) {
      const struct a9_src src = a9_src_at(ins, s);
      if (a9_src_is_gpr(src) && src.value < 128)
         st->gpr[src.value / 64] |= BITFIELD64_BIT(src.value % 64);
   }
}

static enum apple10_join_kind
apple10_join_needed(const struct apple10_join_state *st,
                    const struct agx_apple9_vir_instr *ins)
{
   if (!st->pub && !st->gpr[0] && !st->gpr[1] && !st->unfenced)
      return APPLE10_JOIN_NONE;
   switch (ins->op) {
   case AGX_APPLE9_VIR_WORKGROUP_BARRIER:
   case AGX_APPLE9_VIR_DEVICE_FENCE:
   case AGX_APPLE9_VIR_DEVICE_ATOMIC:
   case AGX_APPLE9_VIR_SHARED_ATOMIC:
   case AGX_APPLE9_VIR_TILE_FENCE:
   case AGX_APPLE9_VIR_TILE_STORE:
   case AGX_APPLE9_VIR_BLOCK_IMAGE_STORE:
   case AGX_APPLE9_VIR_HALT:
   case AGX_APPLE9_VIR_ABI_RETURN:
   case AGX_APPLE9_VIR_OBJECT_CALL:
      return APPLE10_JOIN_FULL;
   default:
      break;
   }
   if (!a9_dst_valid(ins->dst))
      return APPLE10_JOIN_NONE;
   const unsigned n = MAX2((unsigned)ins->dst.comps, 1u);
   for (unsigned c = 0; c < n; ++c) {
      const unsigned r = ins->dst.value + c;
      if (a9_dst_is_pub(ins->dst)) {
         if (r < 32 && (st->pub & BITFIELD_BIT(r)))
            return APPLE10_JOIN_REGISTERS;
      } else if (a9_dst_is_gpr(ins->dst)) {
         if (r < 128 && (st->gpr[r / 64] & BITFIELD64_BIT(r % 64)))
            return APPLE10_JOIN_REGISTERS;
      }
   }
   return APPLE10_JOIN_NONE;
}

static bool
apple10_join_merge(struct apple10_join_state *dst,
                   const struct apple10_join_state *src)
{
   const bool changed = (src->pub & ~dst->pub) ||
                        (src->gpr[0] & ~dst->gpr[0]) ||
                        (src->gpr[1] & ~dst->gpr[1]) ||
                        (src->unfenced && !dst->unfenced);
   dst->pub |= src->pub;
   dst->gpr[0] |= src->gpr[0];
   dst->gpr[1] |= src->gpr[1];
   dst->unfenced |= src->unfenced;
   return changed;
}

/* A read/write store immediately closes all outstanding stores. A write-only
 * store can defer its fence, but its physical operands remain borrowed until
 * a wait. Use the same transfer function for the fixed point and insertion.
 */
static enum apple10_join_kind
apple10_join_step(struct apple10_join_state *st,
                  const struct agx_apple9_vir_instr *ins)
{
   if (ins->op == AGX_APPLE9_VIR_JMP_EXEC_ANY ||
       ins->op == AGX_APPLE9_VIR_JMP_EXEC_NONE)
      return APPLE10_JOIN_NONE;

   if (ins->op == AGX_APPLE9_VIR_IMAGE_STORE) {
      if (ins->u.tex.image_write_only) {
         apple10_join_add_store(st, ins);
         return APPLE10_JOIN_NONE;
      }
      *st = (struct apple10_join_state){0};
      return APPLE10_JOIN_AFTER_STORE;
   }

   enum apple10_join_kind need = apple10_join_needed(st, ins);
   if (need != APPLE10_JOIN_NONE) {
      bool unfenced = st->unfenced && need != APPLE10_JOIN_FULL;
      *st = (struct apple10_join_state){.unfenced = unfenced};
   }
   return need;
}

static bool
apple10_insert_join(struct agx_apple9_vir_program *program,
                    struct agx_apple9_block *block,
                    struct agx_apple9_vir_instr *before,
                    enum apple10_join_kind kind)
{
   if (kind == APPLE10_JOIN_REGISTERS) {
      struct agx_apple9_vir_instr wait = apple9_make_wait(BITFIELD_MASK(6), false);
      return agx_apple9_vir_insert_before(program, before, &wait) != NULL;
   }

   struct agx_apple9_vir_instr fence = {
      .op = AGX_APPLE9_VIR_DEVICE_FENCE,
      .dst = a9_dst_none(),
      .immediate = AGX_APPLE9_FENCE_IMAGE_WRITE,
   };
   struct agx_apple9_vir_instr *flush =
      before ? agx_apple9_vir_insert_before(program, before, &fence)
             : agx_apple9_vir_append_to_block(program, block, &fence);
   if (!flush)
      return false;

   fence.immediate = AGX_APPLE9_FENCE_TEX_INVALIDATE;
   return agx_apple9_vir_insert_after(program, flush, &fence) != NULL;
}

static bool
apple10_join_stores(struct agx_apple9_vir_program *program, unsigned count)
{
   struct apple10_join_state *in = calloc(count, sizeof(*in));
   if (!in)
      return false;

   /* Propagate along machine edges at the branch itself. Fallthrough may
    * still execute more instructions in the same physical block.
    */
   bool changed;
   do {
      changed = false;
      agx_apple9_foreach_block(program, block) {
         struct apple10_join_state st = in[block->index];
         agx_apple9_foreach_instr_in_block(block, ins) {
            apple10_join_step(&st, ins);
            if ((ins->op == AGX_APPLE9_VIR_JMP_EXEC_ANY ||
                 ins->op == AGX_APPLE9_VIR_JMP_EXEC_NONE) &&
                ins->u.cf.branch_target && ins->u.cf.branch_target->placed)
               changed |= apple10_join_merge(&in[ins->u.cf.branch_target->index],
                                             &st);
         }
         if (block->next)
            changed |= apple10_join_merge(&in[block->next->index], &st);
      }
   } while (changed);

   bool success = false;
   agx_apple9_foreach_block(program, block) {
      struct apple10_join_state st = in[block->index];
      agx_apple9_foreach_instr_in_block_safe(block, ins) {
         enum apple10_join_kind need = apple10_join_step(&st, ins);
         if (need == APPLE10_JOIN_NONE)
            continue;
         struct agx_apple9_vir_instr *before =
            need == APPLE10_JOIN_AFTER_STORE ? agx_apple9_instr_next(ins) : ins;
         if (!apple10_insert_join(program, block, before, need))
            goto out;
      }
      if (!block->next && st.unfenced &&
          !apple10_insert_join(program, block, NULL, APPLE10_JOIN_FULL))
         goto out;
   }
   success = true;
out:
   free(in);
   return success;
}

/* Schedule the final physical stream in-place: allocation can introduce earlier
 * uses, register reuse and scratch traffic that do not exist in the original
 * SSA. Pending producers flow forward across execution-mask changes and forward
 * jumps, as native Metal code keeps them; each successor starts from the union
 * of its predecessors' pending producers. Loop control, back edges and entry to
 * a loop header wait for everything outstanding. */
bool
agx_apple9_schedule_physical(struct agx_apple9_vir_program *program,
                             const char **reason)
{
   if (reason)
      *reason = NULL;
   if (!program->blocks || !program->last_block ||
       program->instruction_count == 0) {
      program->dependencies_finalized = true;
      return true;
   }
   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (agx_apple9_vir_is_expand_pseudo(ins)) {
         if (reason)
            *reason = "Apple9 multi-instruction pseudo must be expanded before physical scheduling";
         return false;
      }
   }
   agx_apple9_vir_number_instructions(program);
   unsigned count = program->last_block->index + 1;
   /* Machine successors (fall-through and jump target), then logical CFG
    * successors, which also name loop back edges. */
   struct agx_apple9_block **successors = calloc(4 * count, sizeof(*successors));
   unsigned *position = calloc(count, sizeof(*position));
   bool *header = calloc(count, sizeof(*header));
   struct apple9_completion *entry = calloc(count, sizeof(*entry));
   uint8_t *unfenced_in = calloc(count, sizeof(*unfenced_in));
   uint8_t *unfenced_out = calloc(count, sizeof(*unfenced_out));
   struct hash_table *nir_blocks = _mesa_pointer_hash_table_create(NULL);
   struct apple9_arms arms = {0};
   bool success = false;
   if (!successors || !position || !header || !entry ||
       !unfenced_in || !unfenced_out ||
       !nir_blocks || !apple9_build_arms(program, &arms))
      goto cleanup;

   /* Several physical blocks may come from one NIR block. As with the old
    * layout scan, logical successors name its last physical block. Build the
    * mapping once instead of searching the whole shader for every CFG edge. */
   for (struct agx_apple9_block *block = program->blocks; block; block = block->next) {
      if (block->nir && !_mesa_hash_table_insert(nir_blocks, block->nir, block))
         goto cleanup;
   }
   unsigned layout = 0;
   for (struct agx_apple9_block *block = program->blocks; block; block = block->next) {
      position[block->index] = layout++;
      struct agx_apple9_block **succ = &successors[4 * block->index];
      succ[0] = block->next;
      const struct agx_apple9_vir_instr *last = agx_apple9_block_last_instr(block);
      if (last && (last->op == AGX_APPLE9_VIR_JMP_EXEC_ANY ||
                   last->op == AGX_APPLE9_VIR_JMP_EXEC_NONE))
         succ[1] = last->u.cf.branch_target;
      nir_block *exit = block->nir_exit ?: block->nir;
      for (unsigned s = 0; exit && s < 2; ++s) {
         if (!exit->successors[s])
            continue;
         struct hash_entry *he =
            _mesa_hash_table_search(nir_blocks, exit->successors[s]);
         if (he)
            succ[2 + s] = he->data;
      }
   }
   for (struct agx_apple9_block *block = program->blocks; block; block = block->next) {
      for (unsigned i = 0; i < 4; ++i) {
         struct agx_apple9_block *succ = successors[4 * block->index + i];
         if (succ && position[succ->index] <= position[block->index])
            header[succ->index] = true;
      }
   }

   const bool slot7 =
      program->arch == AGX_ARCH_APPLE10 && debug_get_option_apple10_slot7();
   unsigned emitted_count = 0;
   bool has_img_store = false;
   struct agx_apple9_vir_instr *last_emitted = NULL;
   for (struct agx_apple9_block *block = program->blocks; block; block = block->next) {
      struct apple9_completion state = {0};
      if (!header[block->index])
         state = entry[block->index];
      struct apple9_pending *pending = state.pending;
      struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(block);

      unsigned unknown = 0;
      for (unsigned slot = 1; slot <= 6; ++slot) {
         if (pending[slot].unknown)
            unknown |= BITFIELD_BIT(slot - 1);
      }
      if (!apple9_retire(program, block, ins, &state, unknown, true,
                         &emitted_count, &last_emitted))
         goto cleanup;

      struct agx_apple9_block *const *succ = &successors[4 * block->index];
      bool drain = !succ[0] && !succ[1] && !succ[2] && !succ[3];
      for (unsigned i = 0; i < 4; ++i) {
         drain |= succ[i] && (header[succ[i]->index] ||
                              position[succ[i]->index] <= position[block->index]);
      }

      for (struct agx_apple9_vir_instr *next; ins; ins = next) {
         next = agx_apple9_instr_next(ins);
         const unsigned i = ins->index;

         if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
            if (!last_emitted ||
                last_emitted->op != AGX_APPLE9_VIR_DEVICE_ATOMIC) {
               if (reason)
                  *reason = "Apple9 atomic result must follow its device atomic";
               goto cleanup;
            }
            ins->producer_scoreboard_slot =
               last_emitted->producer_scoreboard_slot;
            agx_apple9_track_max_phys_gpr(program, ins);
            emitted_count++;
            last_emitted = ins;
            continue;
         }

         if (ins->op == AGX_APPLE9_VIR_WAIT) {
            apple9_complete(&state, ins->immediate);
            emitted_count++;
            last_emitted = ins;
            continue;
         }

         ins->wait_mask = 0;
         ins->wait_register_only = 0;
         const bool is_img_fence =
            program->arch != AGX_ARCH_APPLE10 && apple9_is_image_write_fence(ins);
         const bool barrier = apple9_completion_barrier(ins, drain);
         const unsigned exempt =
            barrier ? apple9_completion_exempt(program->arch, ins) : 0;
         uint8_t needed_mask = 0;
         for (unsigned slot = 1; slot <= APPLE10_SLOT7; ++slot) {
            if (apple9_pending_needs_wait(ins, &pending[slot], barrier, exempt,
                                          &arms, arms.of[i]))
               needed_mask |= (uint8_t)BITFIELD_BIT(slot - 1);
         }

         /* Lower coalesced no-op self-copies (e.g. IOR rX, rX, rX) to a
          * 2-byte WAIT (or nothing if already complete) instead of emitting a
          * 4-byte ALU self-copy. */
         if (!(needed_mask & APPLE10_SLOT7_BIT) &&
             agx_apple9_vir_is_identity_ior(ins) && a9_dst_is_gpr(ins->dst) &&
             ins->srcs[0].kind == A9_LOC_GPR &&
             ins->dst.value == ins->srcs[0].value &&
             !a9_instr_has_inline_srcs(ins) &&
             !ins->saturate && !a9_instr_has_src_mods(ins)) {
            if (needed_mask) {
               bool reg_only = apple9_mask_register_only(
                  program->arch, &state, needed_mask, false);
               struct agx_apple9_vir_instr wait =
                  apple9_make_wait(needed_mask, reg_only);
               if (!agx_apple9_vir_copy_instr(ins, &wait))
                  goto cleanup;
               agx_apple9_invalidate_uses(program);
               apple9_complete(&state, needed_mask);
               emitted_count++;
               last_emitted = ins;
            } else {
               agx_apple9_vir_remove(program, ins);
            }
            continue;
         }

         const bool before_barrier =
            barrier || ins->op == AGX_APPLE9_VIR_DEVICE_FENCE ||
            ins->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER ||
            ins->op == AGX_APPLE9_VIR_TILE_FENCE ||
            ins->op == AGX_APPLE9_VIR_TILE_ACCESS ||
            ins->op == AGX_APPLE9_VIR_HALT ||
            ins->op == AGX_APPLE9_VIR_ABI_RETURN;

         if (needed_mask) {
            if (program->arch == AGX_ARCH_APPLE10 &&
                ins->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
                !agx_apple9_vir_is_pseudo(ins)) {
               if (!apple9_retire(program, block, ins, &state, needed_mask,
                                  true, &emitted_count, &last_emitted))
                  goto cleanup;
            } else {
               ins->wait_register_only = apple9_mask_register_only(
                  program->arch, &state, needed_mask, before_barrier) ? 1u : 0u;
               ins->wait_mask = needed_mask;
               apple9_complete(&state, needed_mask);
            }
         }

         /* FENCE_IMAGE_WRITE itself waits on its 6-bit wait_mask in hardware,
          * retiring only scoreboard slots whose currently pending producers
          * are IMAGE_STOREs (never retiring reused non-IMAGE_STORE slots). */
         if (is_img_fence) {
            uint8_t active_img_slots = 0;
            for (unsigned slot = 1; slot <= 6; ++slot) {
               const struct apple9_pending *p = &pending[slot];
               if (p->unknown || !p->count)
                  continue;
               bool all_img_store = true;
               for (unsigned k = 0; k < p->count; ++k) {
                  if (p->producer[k]->op != AGX_APPLE9_VIR_IMAGE_STORE) {
                     all_img_store = false;
                     break;
                  }
               }
               if (all_img_store)
                  active_img_slots |= (uint8_t)BITFIELD_BIT(slot - 1);
            }
            if (active_img_slots) {
               ins->wait_mask |= active_img_slots;
               apple9_complete(&state, active_img_slots);
            }
         }

         if (ins->op == AGX_APPLE9_VIR_IMAGE_STORE)
            has_img_store = true;

         if (agx_apple9_instr_is_async_producer(ins)) {
            unsigned slot = agx_apple9_instr_fixed_producer_slot(ins);
            const bool share = apple9_shares_slot(ins);
            const bool for_pub = a9_dst_is_pub(ins->dst);
            const struct agx_apple9_vir_instr *need =
               share ? apple9_first_need(program->arch, ins, ins, drain, &arms,
                                         arms.of[i])
                     : NULL;
            bool joined = false;
            if (share) {
               slot = apple9_join_slot(&state, need, false, &arms,
                                       arms.of[i], for_pub);
               joined = slot != 0;
            }
            if (!slot) {
               /* Prefer slot 1 ascending for publications and spill stores
                * (their compact 4B forms encode producer slot 1) and slot 6
                * descending for all other async producers so slot 1 stays
                * free as long as possible. */
               const bool ascending =
                  for_pub || ins->op == AGX_APPLE9_VIR_SPILL_STORE;
               const unsigned first = ascending ? 1 : 6;
               const unsigned avoid = apple9_fixed_slots_ahead(ins, need);
               for (unsigned pass = 0; !slot && pass < 2; ++pass) {
                  for (unsigned p = 0; p < 6; ++p) {
                     unsigned candidate = ascending ? (1 + p) : (6 - p);
                     if ((!pass && (avoid & BITFIELD_BIT(candidate - 1))) ||
                         apple9_conflicting_slots(
                            &state, BITFIELD_BIT(candidate - 1)))
                        continue;
                     slot = candidate;
                     break;
                  }
               }
               if (!slot && slot7 &&
                   apple10_slot7_eligible(program->arch, &state, ins,
                                          need ?: apple9_first_need(
                                                     program->arch, ins, ins,
                                                     drain, &arms, arms.of[i]))) {
                  slot = APPLE10_SLOT7;
                  if (!need)
                     need = apple9_first_need(program->arch, ins, ins, drain,
                                              &arms, arms.of[i]);
               }
               if (!slot && share) {
                  slot = apple9_join_slot(&state, need, true, &arms,
                                          arms.of[i], for_pub);
                  joined = slot != 0;
               }
               if (!slot) {
                  /* All tags are occupied. Retire the oldest pending group,
                   * allowing recent loads to overlap instead of repeatedly
                   * draining the newest producer in the preferred slot.
                   * At a CFG merge use the latest issue on either path. */
                  slot = first;
                  for (unsigned candidate = 1; candidate <= 6; ++candidate) {
                     if (pending[candidate].latest_issue < pending[slot].latest_issue)
                        slot = candidate;
                  }
               }
            }
            unsigned reservations =
               apple9_fixed_slot_mask(ins) ?: BITFIELD_BIT(slot - 1);
            /* In particular, never issue another U0 while one is pending.
             * The fully waited double-U0 r6 control timed out, so this is a
             * compiler scheduling invariant, not a claim that replay is safe.
             * Hardware checks wait_mask at issue before allocating the
             * producer slot, so self-slot waits (prod_slot in wait_mask) are
             * legal and legalized to standalone WAIT only for NONE/INDEX ops. */
            if (!joined) {
               unsigned conflicts =
                  apple9_conflicting_slots(&state, reservations);
               if (conflicts) {
                  bool c_reg_only = apple9_mask_register_only(
                     program->arch, &state, conflicts, before_barrier);
                  ins->wait_register_only =
                     ins->wait_mask ? (ins->wait_register_only & (c_reg_only ? 1u : 0u))
                                    : (c_reg_only ? 1u : 0u);
                  ins->wait_mask |= (uint8_t)conflicts;
                  apple9_complete(&state, conflicts);
               }
            }
            ins->producer_scoreboard_slot = slot;
            if (joined) {
               struct apple9_pending *p = &pending[slot];
               unsigned idx = p->count++;
               p->issue_id[idx] = i;
               p->fenced_mask &= (uint8_t)~BITFIELD_BIT(idx);
               p->arm[idx] = arms.of[i];
               p->producer[idx] = ins;
               p->latest_issue = emitted_count;
               if (need && (!p->first_need || need->index < p->first_need->index))
                  p->first_need = need;
            } else {
               pending[slot] = (struct apple9_pending){
                  .first_need = need,
                  .producer = {ins},
                  .issue_id = {i},
                  .arm = {arms.of[i]},
                  .latest_issue = emitted_count,
                  .count = 1,
               };
            }
         }

         agx_apple9_track_max_phys_gpr(program, ins);
         emitted_count++;
         last_emitted = ins;

         if (apple9_is_acquire_fence(ins)) {
            for (unsigned slot = 1; slot <= APPLE10_SLOT7; ++slot) {
               if (pending[slot].count)
                  pending[slot].fenced_mask |=
                     (uint8_t)BITFIELD_MASK(pending[slot].count);
            }
         }
      }

      if (apple9_pending_active(&pending[APPLE10_SLOT7])) {
         if (reason)
            *reason = "Apple10 slot 7 producer outlived its block";
         goto cleanup;
      }

      if (drain) {
         if (!apple9_retire(program, block, NULL, &state, BITFIELD_MASK(6),
                            false, &emitted_count, &last_emitted))
            goto cleanup;
      } else {
         for (unsigned i = 0; i < 4; ++i) {
            bool repeated = false;
            for (unsigned j = 0; j < i; ++j)
               repeated |= succ[j] == succ[i];
            if (succ[i] && !repeated)
               apple9_merge_pending(&entry[succ[i]->index], &state);
         }
      }
   }

   /* Propagate unfenced IMAGE_STORE scoreboard slots across the complete CFG
    * (including loop headers, backedges, and drained blocks). Never clear bits
    * already credited to active_img_slots above; only OR in additional
    * reaching store slots. */
   if (has_img_store) {
      u_worklist wl;
      u_worklist_init(&wl, count, NULL);
      if (!wl.present || !wl.entries) {
         u_worklist_fini(&wl);
         goto cleanup;
      }
      for (struct agx_apple9_block *b = program->blocks; b; b = b->next)
         u_worklist_push_tail(&wl, b, index);
      while (!u_worklist_is_empty(&wl)) {
         struct agx_apple9_block *b =
            u_worklist_pop_head(&wl, struct agx_apple9_block, index);
         uint8_t m = unfenced_in[b->index];
         agx_apple9_foreach_instr_in_block(b, ins) {
            if (ins->op == AGX_APPLE9_VIR_IMAGE_STORE &&
                ins->producer_scoreboard_slot >= 1 &&
                ins->producer_scoreboard_slot <= 6) {
               m |= (uint8_t)BITFIELD_BIT(ins->producer_scoreboard_slot - 1);
            } else if (apple9_is_image_write_fence(ins)) {
               ins->wait_mask |= m;
               m = 0;
            }
         }
         if (m != unfenced_out[b->index]) {
            unfenced_out[b->index] = m;
            struct agx_apple9_block *const *bsucc = &successors[4 * b->index];
            for (unsigned s = 0; s < 4; ++s) {
               if (bsucc[s] && (unfenced_in[bsucc[s]->index] | m) !=
                                  unfenced_in[bsucc[s]->index]) {
                  unfenced_in[bsucc[s]->index] |= m;
                  u_worklist_push_tail(&wl, bsucc[s], index);
               }
            }
         }
      }
      u_worklist_fini(&wl);
   }

   if (!agx_apple9_legalize_waits(program, reason))
      goto cleanup;
   apple10_mark_mma16_chains(program);

   /* Insert the standalone all-slot wait after wait folding, so it cannot
    * merge with a neighbouring register-only wait or move across a fence.
    */
   if (has_img_store && program->arch == AGX_ARCH_APPLE10 &&
       !apple10_join_stores(program, count))
      goto cleanup;

   program->dependencies_finalized = true;
   success = true;
cleanup:
   /* Every failure path above is a host allocation failure unless expansion set a reason. */
   if (!success && reason && !*reason)
      *reason = agx_apple9_oom(
         program, "out of memory scheduling Apple9 physical completions");
   free(successors);
   free(position);
   free(header);
   free(entry);
   free(unfenced_in);
   free(unfenced_out);
   free(arms.node);
   free(arms.of);
   _mesa_hash_table_destroy(nir_blocks, NULL);
   return success;
}
