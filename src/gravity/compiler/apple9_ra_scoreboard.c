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

static bool
apple9_identity(const struct agx_apple9_vir_instr *ins)
{
   return ins->op == AGX_APPLE9_VIR_IOR &&
          !a9_dst_is_pub(ins->dst) &&
          ins->nr_srcs == 2 &&
          a9_src_is_reg(ins->srcs[0]) && a9_src_is_reg(ins->srcs[1]) &&
          ins->srcs[0].kind == ins->srcs[1].kind &&
          ins->srcs[0].value == ins->srcs[1].value;
}

static bool
apple9_after_logical_end(const struct agx_apple9_vir_instr *ins)
{
   if (ins->local_control)
      return false;
   switch (ins->op) {
   case AGX_APPLE9_VIR_EXEC_MASK_PUSH:
   case AGX_APPLE9_VIR_EXEC_MASK_ELSE:
   case AGX_APPLE9_VIR_EXEC_MASK_POP:
   case AGX_APPLE9_VIR_LOOP_MASK_PUSH:
   case AGX_APPLE9_VIR_LOOP_MASK_UPDATE:
   case AGX_APPLE9_VIR_LOOP_MASK_POP:
   case AGX_APPLE9_VIR_JMP_EXEC_ANY:
   case AGX_APPLE9_VIR_JMP_EXEC_NONE:
   case AGX_APPLE9_VIR_BREAK_MASK_UNWIND:
   case AGX_APPLE9_VIR_ABI_RETURN:
      return true;
   default:
      return false;
   }
}

static void
apple9_track_max_phys_gpr(struct agx_apple9_vir_program *program,
                          const struct agx_apple9_vir_instr *ins)
{
   if (a9_dst_is_gpr(ins->dst)) {
      for (unsigned c = 0; c < ins->dst.comps; ++c)
         program->max_phys_gpr = MAX2(program->max_phys_gpr, ins->dst.value + c);
   }
   for (unsigned s = 0; s < ins->nr_srcs; ++s) {
      struct a9_src src = a9_src_at(ins, s);
      if (a9_src_is_gpr(src))
         program->max_phys_gpr = MAX2(program->max_phys_gpr, src.value);
   }
}

static struct agx_apple9_vir_instr
apple9_make_wait(unsigned active, bool publication_handoff)
{
   return (struct agx_apple9_vir_instr){
      .op = AGX_APPLE9_VIR_WAIT,
      .dst = a9_dst_none(),
      .immediate = active,
      .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
      .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
      .publication_handoff = publication_handoff,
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
   struct apple9_pending pending[7];
};

/* Scalar export producers complete asynchronously in the publication namespace.
 * Their completion tag is independent of the publication's storage index. */
static bool
apple9_scalar_publication(const struct agx_apple9_vir_instr *ins)
{
   return agx_apple9_vir_is_scalar_pub(ins) && !ins->param_export;
}

static unsigned
apple9_fixed_producer_slot(const struct agx_apple9_vir_instr *ins)
{
   unsigned slot = agx_apple9_instr_fixed_producer_slot(ins);
   assert(slot <= AGX_APPLE9_SCOREBOARD_SLOT_6);
   return slot;
}

static bool
apple9_async(const struct agx_apple9_vir_instr *ins)
{
   if (apple9_scalar_publication(ins) || apple9_fixed_producer_slot(ins))
      return true;
   switch (ins->op) {
   case AGX_APPLE9_VIR_DEVICE_LOAD:
   case AGX_APPLE9_VIR_PRIVATE_LOAD:
   case AGX_APPLE9_VIR_SHARED_LOAD:
   case AGX_APPLE9_VIR_SHARED_ATOMIC:
   case AGX_APPLE9_VIR_TEXTURE_SAMPLE:
   case AGX_APPLE9_VIR_TILE_LOAD:
   case AGX_APPLE9_VIR_ITER_FLAT:
   case AGX_APPLE9_VIR_SPILL_LOAD:
   case AGX_APPLE9_VIR_SPILL_STORE:
   case AGX_APPLE9_VIR_IMAGE_STORE:
      return true;
   case AGX_APPLE9_VIR_GET_SR:
      return ins->u.sr.kind == AGX_APPLE9_GET_SR_ASYNC ||
             ins->producer_scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE;
   case AGX_APPLE9_VIR_DEVICE_ATOMIC:
      return !ins->u.mem.atomic_discard;
   default:
      return false;
   }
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
          producer->producer_scoreboard_slot <= 6);
   unsigned slots = BITFIELD_BIT(producer->producer_scoreboard_slot - 1);
   if (apple9_fixed_producer_slot(producer))
      slots |=
         agx_apple9_vir_opcode_info(producer->op)->fixed_producer_alternates;
   return slots;
}

/* Return the canonical pending slots that conflict with a new reservation.
 * U0 reserves both selectors until either completes it; this never aliases
 * unrelated ordinary slot-1 and slot-2 producers. Unknown joins are drained
 * before issuing any instruction in the block. */
static unsigned
apple9_conflicting_slots(const struct apple9_completion *state, unsigned slots)
{
   unsigned conflicts = 0;
   for (unsigned slot = 1; slot <= 6; ++slot) {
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
 * join, slot 1 may contain U0 on one path and an ordinary load on another:
 * waiting on slot 2 completes only the U0 alternative in that list. */
static void
apple9_complete(struct apple9_completion *state, unsigned mask)
{
   for (unsigned slot = 1; slot <= 6; ++slot) {
      struct apple9_pending *p = &state->pending[slot];
      if (mask & BITFIELD_BIT(slot - 1)) {
         *p = (struct apple9_pending){0};
         continue;
      }
      uint8_t count = 0;
      uint8_t new_fenced = 0;
      for (unsigned i = 0; i < p->count; ++i) {
         if (!(apple9_producer_slots(p->producer[i]) & mask)) {
            p->issue_id[count] = p->issue_id[i];
            if (p->fenced_mask & BITFIELD_BIT(i))
               new_fenced |= (uint8_t)BITFIELD_BIT(count);
            p->arm[count] = p->arm[i];
            p->producer[count++] = p->producer[i];
         }
      }
      p->count = count;
      p->fenced_mask = new_fenced;
   }
}

static bool
apple9_producer_result(const struct agx_apple9_vir_instr *producer,
                       enum a9_loc_kind kind, unsigned reg)
{
   return a9_dst_valid(producer->dst) &&
          producer->dst.kind == kind &&
          reg >= producer->dst.value &&
          reg - producer->dst.value < producer->dst.comps;
}

static bool
apple9_producer_matches_src(const struct agx_apple9_vir_instr *producer,
                            struct a9_src src)
{
   return a9_src_is_reg(src) &&
          apple9_producer_result(producer, (enum a9_loc_kind)src.kind, src.value);
}

static bool
apple9_pending_result(const struct apple9_pending *p, enum a9_loc_kind kind,
                      unsigned reg)
{
   for (unsigned i = 0; i < p->count; ++i) {
      if (apple9_producer_result(p->producer[i], kind, reg))
         return true;
   }
   return false;
}

static bool
apple9_pending_matches_src(const struct apple9_pending *p, struct a9_src src)
{
   return a9_src_is_reg(src) &&
          apple9_pending_result(p, (enum a9_loc_kind)src.kind, src.value);
}

/* Wait for every slot in the mask with one standalone WAIT. Its operand is
 * the slot mask itself; it reads and writes no register. */
static bool
apple9_retire(struct agx_apple9_vir_program *program,
              struct agx_apple9_block *block,
              struct agx_apple9_vir_instr *before,
              struct apple9_completion *state, unsigned mask,
              unsigned *emitted_count,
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
   struct agx_apple9_vir_instr wait = apple9_make_wait(active, false);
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
apple9_can_fold_wait(const struct agx_apple9_vir_instr *ins,
                     const struct agx_apple9_vir_instr *producer)
{
   if (agx_apple9_vir_is_pseudo(ins))
      return false;
   if (ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE ||
       ins->param_export ||
       agx_apple9_instr_dependency_layout(ins) == AGX_APPLE9_DEPENDENCY_NONE)
      return false;
   if (ins->op == AGX_APPLE9_VIR_TILE_FENCE)
      return ins->u.fence.block_store && ins->immediate == 0x300 &&
             producer->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE;
   if (producer->op == AGX_APPLE9_VIR_SPILL_STORE)
      return true;
   bool reads = false;
   for (unsigned s = 0; s < ins->nr_srcs; ++s)
      reads |= apple9_producer_matches_src(producer, a9_src_at(ins, s));
   /* An instruction that only orders against the producer (it overwrites
    * the result or a borrowed source, or accesses the same memory) waits in
    * its own dependency field before it executes, as a standalone WAIT
    * would. Atomics' dependency field gates their inputs. */
   if (!reads)
      return ins->op != AGX_APPLE9_VIR_DEVICE_ATOMIC;
   /* Publication readers wait through their input mask;
    * native coverage instructions wait for their publication the same way. */
   if (apple9_scalar_publication(producer))
      return (ins->op == AGX_APPLE9_VIR_VARY_STORE ||
              ins->op == AGX_APPLE9_VIR_OBJECT_GRID_EXPORT ||
              ins->op == AGX_APPLE9_VIR_COVERAGE) &&
             ins->nr_srcs >= 1 &&
             apple9_producer_matches_src(producer, a9_src_at(ins, 0));
   /* An identity copy explicitly requests materialization, independently of
    * which tuple components or later uses need the completed value. */
   if (apple9_identity(ins) &&
       apple9_producer_matches_src(producer, a9_src_at(ins, 0)))
      return true;
   /* Completion makes the whole producer tuple available. Keeping operands
    * live is independent of releasing its slot, but needs a source release
    * flag the consumer can clear. */
   bool can_retain = agx_apple9_instr_dependency_retains_sources(ins);
   unsigned consumed = 0;
   for (unsigned s = 0; s < ins->nr_srcs; ++s) {
      struct a9_src src = a9_src_at(ins, s);
      if (!apple9_producer_matches_src(producer, src))
         continue;
      if (!src.kill && !can_retain)
         return false;
      consumed |= BITFIELD_BIT(src.value - producer->dst.value);
   }
   return consumed != 0;
}

/* Producers merged from several paths share the slot, so one folded wait
 * retires whichever of them is outstanding. It must be valid for each. */
static bool
apple9_can_fold_pending(const struct agx_apple9_vir_instr *ins,
                        const struct apple9_pending *p)
{
   if (p->unknown || !p->count)
      return false;
   /* Hardware ilogic folded waits bind to source A only. Across all merged
    * producers on this slot, non-commutative IANDN cannot swap src[1] into A,
    * commutative ops cannot satisfy both an A-only producer and a B-only
    * producer in the same slot, and an inline-uniform A cannot swap. */
   if (agx_apple9_vir_opcode_info(ins->op)->family == AGX_APPLE9_VIR_FAMILY_LOGIC &&
       ins->nr_srcs == 2) {
      const bool commutative = agx_apple9_vir_is_commutative(ins->op) &&
                               a9_src_is_reg(ins->srcs[0]) &&
                               a9_src_is_reg(ins->srcs[1]);
      bool any_only_a = false, any_only_b = false;
      for (unsigned i = 0; i < p->count; ++i) {
         bool def_a = apple9_producer_matches_src(p->producer[i], ins->srcs[0]);
         bool def_b = apple9_producer_matches_src(p->producer[i], ins->srcs[1]);
         if (def_a && !def_b)
            any_only_a = true;
         else if (def_b && !def_a)
            any_only_b = true;
      }
      if (any_only_b && (!commutative || any_only_a))
         return false;
   }
   for (unsigned i = 0; i < p->count; ++i) {
      if (!apple9_can_fold_wait(ins, p->producer[i]))
         return false;
   }
   return true;
}

/* Loop control repeats or leaves the body; results stay pending only across
 * forward execution-mask changes and jumps. */
static bool
apple9_loop_control(const struct agx_apple9_vir_instr *ins)
{
   switch (ins->op) {
   case AGX_APPLE9_VIR_LOOP_MASK_PUSH:
   case AGX_APPLE9_VIR_LOOP_MASK_UPDATE:
   case AGX_APPLE9_VIR_LOOP_MASK_POP:
   case AGX_APPLE9_VIR_JMP_EXEC_ANY:
   case AGX_APPLE9_VIR_BREAK_MASK_UNWIND:
      return true;
   default:
      return false;
   }
}

static bool
apple9_completion_barrier(const struct agx_apple9_vir_instr *ins, bool drain)
{
   if (ins->op == AGX_APPLE9_VIR_ABI_RETURN)
      return true;
   if (ins->op == AGX_APPLE9_VIR_TILE_FENCE && ins->u.fence.block_store &&
       ins->immediate == 0x300)
      return false;
   if (apple9_after_logical_end(ins))
      return drain || apple9_loop_control(ins);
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
   /* Block-image stores and image-write parameter tuples publish on slot 1,
    * and image writes wait on slot 1 for their parameters. */
   const struct agx_apple9_pub_layout_info *linfo =
      ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE
         ? agx_apple9_pub_layout_info(ins->u.pub.layout)
         : NULL;
   return (ins->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE ||
           (linfo && linfo->slot1_hazard) ||
           (ins->op == AGX_APPLE9_VIR_PUB_MOV &&
            (ins->immediate & AGX_APPLE9_PUB_MOV_SLOT1_HAZARD)) ||
           ins->op == AGX_APPLE9_VIR_IMAGE_STORE) &&
          producer->producer_scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_1;
}

/* Hazards on a lane's own registers and memory. */
static bool
apple9_lane_hazard(const struct agx_apple9_vir_instr *ins,
                   const struct agx_apple9_vir_instr *producer)
{
   /* A discarding SAVE destroys its source just as a destination write would.
    * A retaining SAVE leaves its source intact. */
   bool save = ins->op == AGX_APPLE9_VIR_SPILL_STORE &&
               ins->nr_srcs >= 1 && a9_src_at(ins, 0).kill;
   for (unsigned c = 0; c < ins->dst.comps + save; ++c) {
      enum a9_loc_kind wkind =
         (enum a9_loc_kind)(save ? a9_src_at(ins, 0).kind : ins->dst.kind);
      unsigned reg = save ? a9_src_at(ins, 0).value : ins->dst.value + c;
      if (apple9_producer_result(producer, wkind, reg))
         return true;
      /* Includes texture and image-store parameter publications, which remain
       * borrowed until completion, and scratch SAVE's destructive input.
       * Bindless index GPRs (A9_LOC_GPR) for image stores and texture samples
       * are read at issue, like device-load address/index GPRs. */
      for (unsigned s = 0;
           !apple9_ra_reads_sources_at_issue(producer) && s < producer->nr_srcs;
           ++s) {
         struct a9_src psrc = a9_src_at(producer, s);
         if (!a9_src_is_reg(psrc))
            continue;
         if ((producer->op == AGX_APPLE9_VIR_IMAGE_STORE ||
              producer->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) &&
             psrc.kind == A9_LOC_GPR)
            continue;
         unsigned width = 1;
         if (s == 0 && psrc.kind == A9_LOC_PUB) {
            if (producer->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE &&
                producer->u.tex.form == AGX_APPLE9_TEX_FORM_GRAD) {
               unsigned dim = producer->u.tex.dimension;
               width = (dim == 3 || dim == 1 || dim == 4) ? 16 : 8;
            } else if (producer->op == AGX_APPLE9_VIR_IMAGE_STORE) {
               width = agx_apple9_image_store_pub_count(producer);
            } else if (producer->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE) {
               width = 4;
            }
         }
         if (wkind == (enum a9_loc_kind)psrc.kind &&
             reg >= psrc.value && reg < psrc.value + width)
            return true;
      }
   }
   bool is_spill_load =
      ins->op == AGX_APPLE9_VIR_SPILL_LOAD ||
      (ins->spill_access && ins->op == AGX_APPLE9_VIR_PRIVATE_LOAD);
   bool is_spill_store =
      ins->op == AGX_APPLE9_VIR_SPILL_STORE ||
      (ins->spill_access && ins->op == AGX_APPLE9_VIR_PRIVATE_STORE);
   bool prev_spill_load =
      producer->op == AGX_APPLE9_VIR_SPILL_LOAD ||
      (producer->spill_access && producer->op == AGX_APPLE9_VIR_PRIVATE_LOAD);
   bool prev_spill_store =
      producer->op == AGX_APPLE9_VIR_SPILL_STORE ||
      (producer->spill_access && producer->op == AGX_APPLE9_VIR_PRIVATE_STORE);
   if ((is_spill_load || is_spill_store) &&
       (prev_spill_load || prev_spill_store) &&
       ins->immediate == producer->immediate &&
       (is_spill_store || prev_spill_store))
      return true;
   /* Bindings name distinct buffers; global addresses may alias each other. */
   if ((ins->op == AGX_APPLE9_VIR_DEVICE_STORE ||
        ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) &&
       (producer->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
        producer->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) &&
       ins->u.mem.global == producer->u.mem.global &&
       (ins->u.mem.global || ins->immediate == producer->immediate))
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
apple9_producer_hazard(const struct agx_apple9_vir_instr *ins,
                       const struct agx_apple9_vir_instr *producer)
{
   return apple9_resource_hazard(ins, producer) ||
          apple9_lane_hazard(ins, producer);
}

static enum agx_apple9_completion_class
apple9_completion_class(const struct agx_apple9_vir_instr *producer)
{
   if (apple9_scalar_publication(producer))
      return AGX_APPLE9_COMPLETION_PUBLICATION;
   /* Native T8132 Metal leaves device and threadgroup loads and returning
    * atomics pending across fences and barriers. Threadgroup and private
    * loads have fixed slots but are memory results too. Texture reads are
    * not: before a texture barrier Metal waits for a pending read_write
    * texture read, and our storage-image barriers have no such form. */
   switch (producer->op) {
   case AGX_APPLE9_VIR_DEVICE_LOAD:
   case AGX_APPLE9_VIR_DEVICE_ATOMIC:
   case AGX_APPLE9_VIR_PRIVATE_LOAD:
   case AGX_APPLE9_VIR_SHARED_LOAD:
   case AGX_APPLE9_VIR_SHARED_ATOMIC:
   case AGX_APPLE9_VIR_SPILL_LOAD:
   case AGX_APPLE9_VIR_SPILL_STORE:
      return AGX_APPLE9_COMPLETION_MEMORY;
   case AGX_APPLE9_VIR_GET_SR:
      return apple9_fixed_producer_slot(producer)
                ? AGX_APPLE9_COMPLETION_OTHER
                : AGX_APPLE9_COMPLETION_MEMORY;
   case AGX_APPLE9_VIR_TEXTURE_SAMPLE:
      return AGX_APPLE9_COMPLETION_TEXTURE;
   case AGX_APPLE9_VIR_IMAGE_STORE:
      return AGX_APPLE9_COMPLETION_IMAGE_STORE;
   default:
      return AGX_APPLE9_COMPLETION_OTHER;
   }
}

/* Producer classes a completion barrier leaves pending. Loop control and
 * drained block ends wait for everything, as do unspecialized fences. */
static unsigned
apple9_completion_exempt(const struct agx_apple9_vir_instr *ins)
{
   if (apple9_after_logical_end(ins) || agx_apple9_vir_is_pseudo(ins))
      return 0;
   if (ins->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER &&
       ins->immediate == AGX_APPLE9_WORKGROUP_BARRIER_DEVICE) {
      /* Drain prior device reads/atomics before the workgroup device barrier
       * so release/acquire message passing never lets an in-flight read cross
       * the rendezvous. */
      return 0;
   }
   if (ins->op == AGX_APPLE9_VIR_DEVICE_FENCE) {
      switch (ins->immediate) {
      case AGX_APPLE9_FENCE_DEVICE:
         return AGX_APPLE9_COMPLETION_MEMORY;
      case AGX_APPLE9_FENCE_IMAGE_WRITE:
      case AGX_APPLE9_FENCE_IMAGE_WRITE_FS:
      case AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP:
      case AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP_MEM:
         /* FENCE_IMAGE_WRITE waits on IMAGE_STORE slots via its own 6-bit
          * fence_slot_mask without a standalone WAIT; unrelated memory and
          * publications stay pending while texture reads drain. */
         return AGX_APPLE9_COMPLETION_MEMORY | AGX_APPLE9_COMPLETION_PUBLICATION |
                AGX_APPLE9_COMPLETION_IMAGE_STORE;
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

/* Results shown to be written only to the lanes active at issue: native Metal
 * issues a texture sample (k19) or device load (k20) into the same register
 * in both arms with the first still pending. Other asynchronous results have
 * no such evidence yet and keep their cross-arm hazards. */
static bool
apple9_masked_writeback(const struct agx_apple9_vir_instr *producer)
{
   return !apple9_fixed_producer_slot(producer) &&
          (producer->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE ||
           producer->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
           producer->op == AGX_APPLE9_VIR_SHARED_LOAD ||
           producer->op == AGX_APPLE9_VIR_SPILL_LOAD);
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
apple9_pending_hazard(const struct agx_apple9_vir_instr *ins,
                      const struct apple9_pending *p, bool barrier,
                      const struct apple9_arms *arms, unsigned arm)
{
   if (!apple9_pending_active(p))
      return false;
   if (p->unknown)
      return true;
   const unsigned exempt = barrier ? apple9_completion_exempt(ins) : 0;
   for (unsigned i = 0; i < p->count; ++i) {
      const struct agx_apple9_vir_instr *prod = p->producer[i];
      if (barrier && !(exempt & apple9_completion_class(prod)))
         return true;
      /* TILE_ACCESS exempts plain async loads, never returning atomics. */
      if (barrier && ins->op == AGX_APPLE9_VIR_TILE_ACCESS &&
          (prod->op == AGX_APPLE9_VIR_DEVICE_ATOMIC ||
           prod->op == AGX_APPLE9_VIR_SHARED_ATOMIC))
         return true;
      if (apple9_resource_hazard(ins, prod))
         return true;
      /* Two masked writebacks from opposite arms of a region may target
       * the same register while the first is pending (k19, k20). Nothing
       * else crosses arms: an ALU write over another arm's pending load
       * has no such evidence (native Metal orders the arms so it never
       * happens) and failed memory_model.message_passing intermittently on
       * T8132 when allowed. */
      if (!(apple9_masked_writeback(prod) &&
            apple9_masked_writeback(ins) &&
            apple9_arms_disjoint(arms, p->arm[i], arm)) &&
          apple9_lane_hazard(ins, prod))
         return true;
      if ((p->fenced_mask & BITFIELD_BIT(i)) &&
          apple9_acquire_hazard(ins, prod))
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
   for (unsigned slot = 1; slot <= 6; ++slot) {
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

/* Producers that may share a counting slot with each other. Scalar
 * publications share only with other scalar publications (never mixing with
 * memory/texture slots). Fixed producers, atomics and scratch traffic keep a
 * slot to themselves. */
static bool
apple9_shares_slot(const struct agx_apple9_vir_instr *ins)
{
   return !apple9_fixed_producer_slot(ins) &&
          (apple9_scalar_publication(ins) ||
           ins->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
           ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE ||
           ins->op == AGX_APPLE9_VIR_SHARED_LOAD ||
           ins->op == AGX_APPLE9_VIR_PRIVATE_LOAD ||
           ins->op == AGX_APPLE9_VIR_SHARED_ATOMIC ||
           ins->op == AGX_APPLE9_VIR_SPILL_LOAD ||
           ins->op == AGX_APPLE9_VIR_SPILL_STORE ||
           ins->op == AGX_APPLE9_VIR_GET_SR);
}

/* The first instruction after `after` in the same block that needs the
 * producer's completion, by the same tests the scheduler applies, or NULL. */
static const struct agx_apple9_vir_instr *
apple9_first_need(const struct agx_apple9_vir_instr *after,
                  const struct agx_apple9_vir_instr *producer, bool drain)
{
   bool fenced = false;
   unsigned step = 0;
   for (const struct agx_apple9_vir_instr *ins = agx_apple9_instr_next(after);
        ins && step < 512; ins = agx_apple9_instr_next(ins), ++step) {
      if (ins->op == AGX_APPLE9_VIR_WAIT ||
          ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
         continue;
      if (fenced && apple9_acquire_hazard(ins, producer))
         return ins;
      fenced |= ins->op == AGX_APPLE9_VIR_DEVICE_FENCE;
      if (apple9_completion_barrier(ins, drain) &&
          !(apple9_completion_exempt(ins) & apple9_completion_class(producer)))
         return ins;
      if (apple9_producer_hazard(ins, producer))
         return ins;
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         if (apple9_producer_matches_src(producer, a9_src_at(ins, s)))
            return ins;
      }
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
      unsigned slot = apple9_fixed_producer_slot(ins);
      if (slot) {
         slots |= BITFIELD_BIT(slot - 1) |
                  agx_apple9_vir_opcode_info(ins->op)->fixed_producer_alternates;
      }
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
          apple9_scalar_publication(p->producer[i]) != for_pub)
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

static bool
apple9_is_image_write_fence(const struct agx_apple9_vir_instr *ins)
{
   return ins->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
          (ins->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE ||
           ins->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE_FS ||
           ins->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP ||
           ins->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP_MEM);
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

   unsigned emitted_count = 0;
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
      if (!apple9_retire(program, block, ins, &state, unknown, &emitted_count,
                         &last_emitted))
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
            apple9_track_max_phys_gpr(program, ins);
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

         ins->scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
         const bool is_img_fence = apple9_is_image_write_fence(ins);
         const bool barrier = apple9_completion_barrier(ins, drain);
         unsigned fold = 0, retire = 0;
         for (unsigned slot = 1; slot <= 6; ++slot) {
            const struct apple9_pending *p = &pending[slot];
            if (!apple9_pending_active(p))
               continue;
            bool needed =
               apple9_pending_hazard(ins, p, barrier, &arms, arms.of[i]);
            for (unsigned s = 0; s < ins->nr_srcs; ++s)
               needed |= apple9_pending_matches_src(p, a9_src_at(ins, s));
            if (!needed)
               continue;
            if (!fold && apple9_can_fold_pending(ins, p))
               fold = slot;
            else
               retire |= BITFIELD_BIT(slot - 1);
         }

         /* Lower coalesced no-op self-copies (e.g. publication_handoff or
          * materialized-wait IOR rX, rX, rX) to a 2-byte WAIT (or nothing
          * if already complete) instead of emitting a 4-byte ALU self-copy. */
         if (apple9_identity(ins) && a9_dst_is_gpr(ins->dst) &&
             ins->srcs[0].kind == A9_LOC_GPR &&
             ins->dst.value == ins->srcs[0].value &&
             !a9_instr_has_inline_srcs(ins) &&
             !ins->saturate && !a9_instr_has_src_mods(ins)) {
            if (fold) {
               retire |= BITFIELD_BIT(fold - 1);
               fold = 0;
            }
            unsigned active = 0;
            u_foreach_bit(bit, retire) {
               if (apple9_pending_active(&pending[bit + 1]))
                  active |= BITFIELD_BIT(bit);
            }
            if (active) {
               struct agx_apple9_vir_instr wait =
                  apple9_make_wait(active, ins->publication_handoff);
               if (!agx_apple9_vir_copy_instr(ins, &wait))
                  goto cleanup;
               agx_apple9_invalidate_uses(program);
               apple9_complete(&state, active);
               emitted_count++;
               last_emitted = ins;
            } else {
               agx_apple9_vir_remove(program, ins);
            }
            continue;
         }

         if (!apple9_retire(program, block, ins, &state, retire, &emitted_count,
                            &last_emitted))
            goto cleanup;

         /* FENCE_IMAGE_WRITE itself waits on fence_slot_mask in hardware,
          * retiring only scoreboard slots whose currently pending producer is
          * an IMAGE_STORE (never retiring reused non-IMAGE_STORE slots). */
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
            ins->u.fence.slot_mask = active_img_slots;
            if (active_img_slots)
               apple9_complete(&state, active_img_slots);
         }

         /* An alternate selector in the standalone wait may already have
          * completed the producer chosen for folding. */
         if (fold && !apple9_pending_active(&pending[fold]))
            fold = 0;
         if (fold) {
            /* Logic's pending-result source is A. Commutative ops may swap
             * when a producer on the folded slot targets src[1] alone
             * (apple9_can_fold_pending already ensured no producer targets
             * src[0] alone in that case). */
            if (agx_apple9_vir_opcode_info(ins->op)->family ==
                   AGX_APPLE9_VIR_FAMILY_LOGIC &&
                ins->nr_srcs == 2 &&
                a9_src_is_reg(ins->srcs[0]) && a9_src_is_reg(ins->srcs[1]) &&
                (ins->op == AGX_APPLE9_VIR_IAND ||
                 ins->op == AGX_APPLE9_VIR_IOR ||
                 ins->op == AGX_APPLE9_VIR_IXOR)) {
               bool swap = false;
               for (unsigned k = 0; k < pending[fold].count; ++k) {
                  if (!apple9_producer_matches_src(pending[fold].producer[k],
                                                   ins->srcs[0]) &&
                      apple9_producer_matches_src(pending[fold].producer[k],
                                                  ins->srcs[1])) {
                     swap = true;
                     break;
                  }
               }
               if (swap) {
                  struct a9_src src = ins->srcs[0];
                  ins->srcs[0] = ins->srcs[1];
                  ins->srcs[1] = src;
               }
            }
            ins->scoreboard_slot = fold;
            apple9_complete(&state, BITFIELD_BIT(fold - 1));
         }

         if (apple9_async(ins)) {
            unsigned slot = apple9_fixed_producer_slot(ins);
            const bool share = apple9_shares_slot(ins);
            const bool for_pub = apple9_scalar_publication(ins);
            const struct agx_apple9_vir_instr *need =
               share ? apple9_first_need(ins, ins, drain) : NULL;
            bool joined = false;
            if (share) {
               slot = apple9_join_slot(&state, need, false, &arms,
                                       arms.of[i], for_pub);
               joined = slot != 0;
            }
            if (!slot) {
               /* Samples and memory traffic share six completion tags.
                * Prefer slot 1 for scalar publications so raw IOR(v, v)
                * exports pack to 4B MOV4. Keep independent operations pending
                * until a real hazard, consumer, or tag exhaustion requires
                * their result handoff. */
               unsigned first =
                  (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE || for_pub) ? 1
                  : ins->op == AGX_APPLE9_VIR_IMAGE_STORE ? 2 : 6;
               const unsigned avoid = apple9_fixed_slots_ahead(ins, need);
               for (unsigned pass = 0; !slot && pass < 2; ++pass) {
                  for (unsigned p = 0; p < 6; ++p) {
                     unsigned candidate = (first - 1 + p) % 6 + 1;
                     if ((!pass && (avoid & BITFIELD_BIT(candidate - 1))) ||
                         apple9_conflicting_slots(
                            &state, BITFIELD_BIT(candidate - 1)))
                        continue;
                     slot = candidate;
                     break;
                  }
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
            unsigned reservations = BITFIELD_BIT(slot - 1);
            if (apple9_fixed_producer_slot(ins))
               reservations |=
                  agx_apple9_vir_opcode_info(ins->op)->fixed_producer_alternates;
            /* In particular, never issue another U0 while one is pending.
             * The fully waited double-U0 r6 control timed out, so this is a
             * compiler scheduling invariant, not a claim that replay is safe. */
            if (!joined &&
                !apple9_retire(program, block, ins, &state,
                               apple9_conflicting_slots(&state, reservations),
                               &emitted_count, &last_emitted))
               goto cleanup;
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

         apple9_track_max_phys_gpr(program, ins);
         emitted_count++;
         last_emitted = ins;

         if (ins->op == AGX_APPLE9_VIR_DEVICE_FENCE ||
             (ins->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER &&
              ins->immediate == AGX_APPLE9_WORKGROUP_BARRIER_DEVICE)) {
            for (unsigned slot = 1; slot <= 6; ++slot) {
               if (pending[slot].count)
                  pending[slot].fenced_mask |=
                     (uint8_t)BITFIELD_MASK(pending[slot].count);
            }
         }
      }

      if (drain) {
         if (!apple9_retire(program, block, NULL, &state, BITFIELD_MASK(6),
                            &emitted_count, &last_emitted))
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
   bool unfenced_changed = true;
   while (unfenced_changed) {
      unfenced_changed = false;
      for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
         uint8_t m = unfenced_in[b->index];
         agx_apple9_foreach_instr_in_block(b, ins) {
            if (ins->op == AGX_APPLE9_VIR_IMAGE_STORE &&
                ins->producer_scoreboard_slot >= 1 &&
                ins->producer_scoreboard_slot <= 6) {
               m |= (uint8_t)BITFIELD_BIT(ins->producer_scoreboard_slot - 1);
            } else if (apple9_is_image_write_fence(ins)) {
               ins->u.fence.slot_mask |= m;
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
                  unfenced_changed = true;
               }
            }
         }
      }
   }

   /* If a FENCE_IMAGE_WRITE still has no reaching IMAGE_STORE (e.g. a barrier
    * on a path where stores only occur in another branch), fall back to the
    * union of all IMAGE_STORE scoreboard slots in the program. */
   unsigned all_img_store_slots = 0;
   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (ins->op == AGX_APPLE9_VIR_IMAGE_STORE &&
          ins->producer_scoreboard_slot >= 1 &&
          ins->producer_scoreboard_slot <= 6)
         all_img_store_slots |= BITFIELD_BIT(ins->producer_scoreboard_slot - 1);
   }
   if (all_img_store_slots) {
      agx_apple9_foreach_instr_global(program, _b, ins) {
         if (apple9_is_image_write_fence(ins) && !ins->u.fence.slot_mask)
            ins->u.fence.slot_mask = (uint8_t)all_img_store_slots;
      }
   }

   if (!agx_apple9_expand_pseudos(program, reason))
      goto cleanup;
   program->dependencies_finalized = true;
   success = true;
cleanup:
   /* Every failure path above is a host allocation failure unless expansion set a reason. */
   if (!success && reason && !*reason)
      *reason = "out of memory scheduling Apple9 physical completions";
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
