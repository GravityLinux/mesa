/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple9_ir_priv.h"
#include "agx_apple9_builder.h"
#include "agx_apple9_vir_table.h"
#include "agx_apple9_mesh_encoding.h"
#include "agx_compile_apple9.h"
#include "agx_compile.h"
#include "agx_apple9_encoding.h"
#include "agx_apple9_profile.h"
#include "util/hash_table.h"

#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const struct agx_apple9_vir_opcode_info *
agx_apple9_vir_opcode_info(enum agx_apple9_vir_opcode op)
{
   if ((unsigned)op >= AGX_APPLE9_VIR_OPCODE_COUNT)
      return NULL;
   return &agx_apple9_vir_opcodes[op];
}


static void
set_bits(uint8_t *encoded, unsigned start, unsigned width, uint64_t value)
{
   assert(width <= 64);
   assert(width == 64 || value < (1ull << width));

   uint64_t mask = width == 64 ? UINT64_MAX : ((1ull << width) - 1);
   for (unsigned bit = 0; bit < width; ++bit) {
      unsigned byte = (start + bit) / 8;
      unsigned shift = (start + bit) % 8;
      encoded[byte] &= ~(1u << shift);
      encoded[byte] |= ((value & mask) >> bit & 1u) << shift;
   }
}

bool
agx_apple9_dependency_slot_valid(enum agx_apple9_dependency_layout layout,
                             uint8_t slot)
{
   if (slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
      return false;

   switch (layout) {
   case AGX_APPLE9_DEPENDENCY_NONE:
      return slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE;
   case AGX_APPLE9_DEPENDENCY_INDEX_29_31:
   case AGX_APPLE9_DEPENDENCY_INDEX_45_47:
   case AGX_APPLE9_DEPENDENCY_INDEX_61_63:
   case AGX_APPLE9_DEPENDENCY_MASK_12_17:
   case AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63:
   case AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79:
   case AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95:
      return true;
   }

   return false;
}

static bool
apple9_pack_dependency(uint8_t *bytes, unsigned length,
                       enum agx_apple9_dependency_layout layout, uint8_t slot)
{
   if (!agx_apple9_dependency_slot_valid(layout, slot))
      return false;

   switch (layout) {
   case AGX_APPLE9_DEPENDENCY_NONE:
      return true;
   case AGX_APPLE9_DEPENDENCY_INDEX_29_31:
      if (length * 8 < 32)
         return false;
      set_bits(bytes, 29, 3, slot);
      return true;
   case AGX_APPLE9_DEPENDENCY_INDEX_45_47:
      if (length * 8 < 48)
         return false;
      set_bits(bytes, 45, 3, slot);
      return true;
   case AGX_APPLE9_DEPENDENCY_INDEX_61_63:
      if (length * 8 < 64)
         return false;
      set_bits(bytes, 61, 3, slot);
      return true;
   case AGX_APPLE9_DEPENDENCY_MASK_12_17:
      if (length * 8 < 18)
         return false;
      set_bits(bytes, 12, 6,
               slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE ? 0 : 1u << (slot - 1));
      return true;
   case AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63:
   case AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79:
   case AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95: {
      unsigned offset = layout == AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63 ? 45 : 61;
      unsigned second = offset +
         (layout == AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95 ? 32 : 16);
      if (length * 8 < second + 3)
         return false;
      set_bits(bytes, offset, 3,
               slot >= AGX_APPLE9_SCOREBOARD_SLOT_1 &&
                     slot <= AGX_APPLE9_SCOREBOARD_SLOT_3
                  ? 1u << (slot - 1)
                  : 0);
      set_bits(bytes, second, 3,
               slot >= AGX_APPLE9_SCOREBOARD_SLOT_4
                  ? 1u << (slot - AGX_APPLE9_SCOREBOARD_SLOT_4)
                  : 0);
      return true;
   }
   }

   return false;
}

void
agx_apple9_invalidate_uses(struct agx_apple9_vir_program *program)
{
   program->dependencies_finalized = false;
   if (program->use_analysis)
      program->use_analysis->valid = false;
}

static void
apple9_free_use_analysis(struct agx_apple9_use_analysis *analysis)
{
   if (!analysis)
      return;
   free(analysis->definitions);
   free(analysis->first);
   free(analysis->last);
   free(analysis->uses);
   free(analysis);
}

struct apple9_instruction_node {
   struct list_head link;
   struct agx_apple9_block *block;
   struct agx_apple9_vir_instr instruction;
};

static struct apple9_instruction_node *
apple9_node(const struct agx_apple9_vir_instr *instr)
{
   return container_of(instr, struct apple9_instruction_node, instruction);
}

struct agx_apple9_block *
agx_apple9_instr_block(const struct agx_apple9_vir_instr *instr)
{
   return apple9_node(instr)->block;
}

struct agx_apple9_block *
agx_apple9_block_create(struct agx_apple9_vir_program *program)
{
   struct agx_apple9_block *block = calloc(1, sizeof(*block));
   if (!block) {
      if (program)
         program->oom = true;
      return NULL;
   }
   block->program = program;
   block->cfg_index = UINT_MAX;
   list_inithead(&block->instructions);
   block->allocated_next = program->allocated_blocks;
   program->allocated_blocks = block;
   return block;
}

#define AGX_APPLE9_MAX_INSTRUCTIONS (UINT32_MAX / 2)

void
agx_apple9_block_begin(struct agx_apple9_vir_program *program,
                      struct agx_apple9_block *block)
{
   assert(block && block->program == program && !block->placed);
   unsigned pre_count = 0;
   list_for_each_entry(struct apple9_instruction_node, node,
                       &block->instructions, link) {
      if (program->instruction_count >= AGX_APPLE9_MAX_INSTRUCTIONS ||
          pre_count >= AGX_APPLE9_MAX_INSTRUCTIONS - program->instruction_count) {
         program->oom = true;
         return;
      }
      ++pre_count;
   }
   block->placed = true;
   block->prev = program->last_block;
   if (pre_count) {
      program->instruction_count += pre_count;
      assert(program->unplaced_instructions >= pre_count);
      program->unplaced_instructions -= pre_count;
      agx_apple9_invalidate_uses(program);
   }
   block->index = program->last_block ? program->last_block->index + 1 : 0;
   if (program->last_block)
      program->last_block->next = block;
   else
      program->blocks = block;
   program->last_block = program->current_block = block;
}

static bool
apple9_cfg_add_edge(struct agx_apple9_block *from, struct agx_apple9_block *to)
{
   assert(from && to);
   for (unsigned s = 0; s < 2; ++s) {
      if (from->cfg_succs[s] == to)
         return true;
      if (!from->cfg_succs[s]) {
         struct agx_apple9_block **preds = realloc(
            to->cfg_preds, (to->num_cfg_preds + 1) * sizeof(*to->cfg_preds));
         if (!preds) {
            if (from->program)
               from->program->oom = true;
            return false;
         }
         to->cfg_preds = preds;
         to->cfg_preds[to->num_cfg_preds++] = from;
         from->cfg_succs[s] = to;
         return true;
      }
   }
   assert(!"Apple9 logical CFG block has more than 2 successors");
   return false;
}

bool
agx_apple9_vir_build_logical_cfg(struct agx_apple9_vir_program *program)
{
   if (!program)
      return false;

   for (struct agx_apple9_block *b = program->allocated_blocks; b;
        b = b->allocated_next) {
      free(b->cfg_preds);
      b->cfg_preds = NULL;
      b->num_cfg_preds = 0;
      b->cfg_succs[0] = b->cfg_succs[1] = NULL;
      b->cfg_index = UINT_MAX;
      b->cfg_active = false;
      b->loop_header = false;
   }
   program->num_cfg_blocks = 0;

   if (!program->blocks)
      return true;

   struct hash_table *nir_blocks = _mesa_pointer_hash_table_create(NULL);
   if (!nir_blocks) {
      program->oom = true;
      return false;
   }

   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      /* Synthetic loop-mask restoration blocks carry no SSA dataflow. */
      if (!b->nir && b != program->blocks)
         continue;
      b->cfg_active = true;
      b->cfg_index = program->num_cfg_blocks++;
      if (b->nir && !_mesa_hash_table_search(nir_blocks, b->nir)) {
         if (!_mesa_hash_table_insert(nir_blocks, b->nir, b)) {
            _mesa_hash_table_destroy(nir_blocks, NULL);
            program->oom = true;
            return false;
         }
      }
   }

   bool ok = true;
   for (struct agx_apple9_block *b = program->blocks; b && ok; b = b->next) {
      if (!b->cfg_active)
         continue;
      if (b->nir) {
         const struct nir_block *exit = b->nir_exit ? b->nir_exit : b->nir;
         for (unsigned s = 0; s < 2 && ok; ++s) {
            const struct nir_block *succ = exit->successors[s];
            struct hash_entry *entry =
               succ ? _mesa_hash_table_search(nir_blocks, succ) : NULL;
            struct agx_apple9_block *next = entry ? entry->data : NULL;
            if (next && next->cfg_active)
               ok &= apple9_cfg_add_edge(b, next);
         }
      } else {
         struct agx_apple9_block *next = b->next;
         while (next && !next->nir)
            next = next->next;
         if (next && next->cfg_active)
            ok &= apple9_cfg_add_edge(b, next);
      }
   }
   _mesa_hash_table_destroy(nir_blocks, NULL);
   if (!ok)
      return false;

   /* Prune edges originating from blocks unreachable from the entry block
    * (e.g. blocks or dead loops following an infinite loop). Physical
    * next/prev links remain untouched. */
   bool *reachable = calloc(program->num_cfg_blocks, sizeof(*reachable));
   struct agx_apple9_block **stack =
      malloc(program->num_cfg_blocks * sizeof(*stack));
   if (!reachable || !stack) {
      free(reachable);
      free(stack);
      program->oom = true;
      return false;
   }
   unsigned sp = 0;
   reachable[program->blocks->cfg_index] = true;
   stack[sp++] = program->blocks;
   while (sp) {
      struct agx_apple9_block *b = stack[--sp];
      for (unsigned s = 0; s < 2; ++s) {
         struct agx_apple9_block *succ = b->cfg_succs[s];
         if (succ && !reachable[succ->cfg_index]) {
            reachable[succ->cfg_index] = true;
            stack[sp++] = succ;
         }
      }
   }
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (!b->cfg_active || reachable[b->cfg_index])
         continue;
      for (unsigned s = 0; s < 2; ++s) {
         struct agx_apple9_block *succ = b->cfg_succs[s];
         if (!succ)
            continue;
         unsigned idx = agx_apple9_block_pred_index(succ, b);
         if (idx != UINT_MAX) {
            unsigned remaining = succ->num_cfg_preds - (idx + 1);
            if (remaining) {
               memmove(&succ->cfg_preds[idx], &succ->cfg_preds[idx + 1],
                       remaining * sizeof(*succ->cfg_preds));
            }
            succ->num_cfg_preds--;
         }
         b->cfg_succs[s] = NULL;
      }
      free(b->cfg_preds);
      b->cfg_preds = NULL;
      b->num_cfg_preds = 0;
      b->cfg_active = false;
      b->cfg_index = UINT_MAX;
   }
   free(reachable);
   free(stack);

   program->num_cfg_blocks = 0;
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (b->cfg_active)
         b->cfg_index = program->num_cfg_blocks++;
   }

   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (!b->cfg_active)
         continue;
      for (unsigned s = 0; s < 2; ++s) {
         struct agx_apple9_block *succ = b->cfg_succs[s];
         if (succ && succ->cfg_index <= b->cfg_index)
            succ->loop_header = true;
      }
   }
   return true;
}

struct agx_apple9_vir_instr *
agx_apple9_block_first_instr(const struct agx_apple9_block *block)
{
   if (!block || list_is_empty(&block->instructions))
      return NULL;
   struct apple9_instruction_node *node =
      list_first_entry(&block->instructions, struct apple9_instruction_node, link);
   return &node->instruction;
}

struct agx_apple9_vir_instr *
agx_apple9_block_last_instr(const struct agx_apple9_block *block)
{
   if (!block || list_is_empty(&block->instructions))
      return NULL;
   struct apple9_instruction_node *node =
      list_last_entry(&block->instructions, struct apple9_instruction_node, link);
   return &node->instruction;
}

struct agx_apple9_vir_instr *
agx_apple9_instr_next(const struct agx_apple9_vir_instr *instr)
{
   struct apple9_instruction_node *node = apple9_node(instr);
   if (node->link.next == &node->block->instructions)
      return NULL;
   struct apple9_instruction_node *next =
      list_entry(node->link.next, struct apple9_instruction_node, link);
   return &next->instruction;
}

struct agx_apple9_vir_instr *
agx_apple9_instr_prev(const struct agx_apple9_vir_instr *instr)
{
   struct apple9_instruction_node *node = apple9_node(instr);
   if (node->link.prev == &node->block->instructions)
      return NULL;
   struct apple9_instruction_node *prev =
      list_entry(node->link.prev, struct apple9_instruction_node, link);
   return &prev->instruction;
}

static bool
apple9_vir_rebind_block(struct agx_apple9_vir_program *program,
                        struct apple9_instruction_node *node,
                        struct agx_apple9_block *dest)
{
   assert(dest && dest->program == program && node->block &&
          node->block->program == program);
   if (node->block->placed != dest->placed) {
      if (dest->placed) {
         if (program->instruction_count >= AGX_APPLE9_MAX_INSTRUCTIONS) {
            program->oom = true;
            return false;
         }
         ++program->instruction_count;
         assert(program->unplaced_instructions > 0);
         --program->unplaced_instructions;
      } else {
         assert(program->instruction_count > 0);
         --program->instruction_count;
         ++program->unplaced_instructions;
      }
   }
   node->block = dest;
   return true;
}

struct agx_apple9_vir_instr *
agx_apple9_vir_insert_before(struct agx_apple9_vir_program *program,
                             struct agx_apple9_vir_instr *before,
                             const struct agx_apple9_vir_instr *ins)
{
   assert(program && before && ins);
   agx_apple9_invalidate_uses(program);
   if (program->instruction_count >= AGX_APPLE9_MAX_INSTRUCTIONS ||
       program->unplaced_instructions >=
          AGX_APPLE9_MAX_INSTRUCTIONS - program->instruction_count) {
      program->oom = true;
      return NULL;
   }
   struct apple9_instruction_node *next = apple9_node(before);
   struct apple9_instruction_node *node = calloc(1, sizeof(*node));
   if (!node) {
      program->oom = true;
      return NULL;
   }
   node->block = next->block;
   node->instruction = *ins;
   list_addtail(&node->link, &next->link);
   if (node->block->placed)
      ++program->instruction_count;
   else
      ++program->unplaced_instructions;
   return &node->instruction;
}

void
agx_apple9_vir_move_before(struct agx_apple9_vir_program *program,
                   struct agx_apple9_vir_instr *instr,
                   struct agx_apple9_vir_instr *before)
{
   if (instr == before)
      return;
   struct apple9_instruction_node *node = apple9_node(instr);
   struct apple9_instruction_node *next = apple9_node(before);
   if (!apple9_vir_rebind_block(program, node, next->block))
      return;
   list_del(&node->link);
   list_addtail(&node->link, &next->link);
   agx_apple9_invalidate_uses(program);
}

void
agx_apple9_vir_move_after(struct agx_apple9_vir_program *program,
                          struct agx_apple9_vir_instr *instr,
                          struct agx_apple9_vir_instr *after)
{
   if (instr == after)
      return;
   struct apple9_instruction_node *node = apple9_node(instr);
   struct apple9_instruction_node *previous = apple9_node(after);
   if (!apple9_vir_rebind_block(program, node, previous->block))
      return;
   list_del(&node->link);
   list_add(&node->link, &previous->link);
   agx_apple9_invalidate_uses(program);
}

void
agx_apple9_vir_move_to_block_start(struct agx_apple9_vir_program *program,
                                   struct agx_apple9_vir_instr *instr,
                                   struct agx_apple9_block *block)
{
   struct apple9_instruction_node *node = apple9_node(instr);
   if (!apple9_vir_rebind_block(program, node, block))
      return;
   list_del(&node->link);
   list_add(&node->link, &block->instructions);
   agx_apple9_invalidate_uses(program);
}

void
agx_apple9_vir_move_to_block_end(struct agx_apple9_vir_program *program,
                                 struct agx_apple9_vir_instr *instr,
                                 struct agx_apple9_block *block)
{
   struct apple9_instruction_node *node = apple9_node(instr);
   if (!apple9_vir_rebind_block(program, node, block))
      return;
   list_del(&node->link);
   list_addtail(&node->link, &block->instructions);
   agx_apple9_invalidate_uses(program);
}

void
agx_apple9_vir_remove(struct agx_apple9_vir_program *program,
                          struct agx_apple9_vir_instr *instr)
{
   agx_apple9_vir_remove_many(program, &instr, 1);
}

/* Remove several instructions in O(count). */
void
agx_apple9_vir_remove_many(struct agx_apple9_vir_program *program,
                           struct agx_apple9_vir_instr *const *instrs,
                           unsigned count)
{
   if (!count)
      return;
   unsigned placed_removed = 0;
   unsigned unplaced_removed = 0;
   for (unsigned i = 0; i < count; ++i) {
      struct apple9_instruction_node *node = apple9_node(instrs[i]);
      if (node->block && node->block->placed)
         ++placed_removed;
      else
         ++unplaced_removed;
      list_del(&node->link);
      free(node->instruction.phi_srcs);
      free(node);
   }
   assert(program->instruction_count >= placed_removed);
   program->instruction_count -= placed_removed;
   assert(program->unplaced_instructions >= unplaced_removed);
   program->unplaced_instructions -= unplaced_removed;
   if (placed_removed)
      agx_apple9_invalidate_uses(program);
}

void
agx_apple9_vir_init(struct agx_apple9_vir_program *program)
{
   memset(program, 0, sizeof(*program));
   program->output = AGX_APPLE9_VREG_INVALID;
}

void
agx_apple9_vir_finish(struct agx_apple9_vir_program *program)
{
   for (struct agx_apple9_block *b = program->allocated_blocks, *next; b; b = next) {
      next = b->allocated_next;
      list_for_each_entry_safe(struct apple9_instruction_node, node, &b->instructions, link) {
         list_del(&node->link);
         free(node->instruction.phi_srcs);
         free(node);
      }
      free(b->cfg_preds);
      free(b->live_in);
      free(b->live_out);
      free(b);
   }
   apple9_free_use_analysis(program->use_analysis);
   free(program->publication);
   free(program->phys);
   free(program->fixed_phys);
   free(program->max_phys);
   free(program->live_out);
   free(program->live_out_reg);
   agx_apple9_vir_init(program);
}

static void *
apple9_dup(const void *data, size_t size)
{
   if (!data || !size)
      return NULL;
   void *copy = malloc(size);
   if (copy)
      memcpy(copy, data, size);
   return copy;
}

/* A pointer into the source program, as the matching clone pointer. A pointer
 * outside the source program fails the clone. */
static void *
apple9_clone_map(struct hash_table *map, const void *ptr, bool *ok)
{
   if (!ptr)
      return NULL;
   struct hash_entry *entry = _mesa_hash_table_search(map, ptr);
   *ok &= entry != NULL;
   return entry ? entry->data : NULL;
}

bool
agx_apple9_vir_clone(struct agx_apple9_vir_program *dst,
                     const struct agx_apple9_vir_program *src)
{
   *dst = *src;
   dst->blocks = dst->last_block = dst->current_block = NULL;
   dst->allocated_blocks = NULL;
   dst->use_analysis = NULL;
   dst->fixed_phys = apple9_dup(src->fixed_phys, src->value_count);
   dst->max_phys = apple9_dup(src->max_phys, src->value_count);
   dst->value_capacity = (dst->fixed_phys && dst->max_phys) ? src->value_count : 0;
   dst->live_out = apple9_dup(src->live_out, src->live_out_count * sizeof(*src->live_out));
   dst->live_out_reg = apple9_dup(src->live_out_reg, src->live_out_count);
   dst->live_out_capacity = src->live_out ? src->live_out_count : 0;
   dst->phys = apple9_dup(src->phys, src->phys_capacity);
   dst->publication = apple9_dup(src->publication,
                                 src->publication_capacity * sizeof(*src->publication));
   if (!dst->phys)
      dst->phys_capacity = 0;
   if (!dst->publication)
      dst->publication_capacity = 0;

   struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
   unsigned nr_blocks = 0;
   for (struct agx_apple9_block *b = src->allocated_blocks; b; b = b->allocated_next)
      ++nr_blocks;
   struct agx_apple9_block **order = malloc(MAX2(nr_blocks, 1) * sizeof(*order));
   bool ok = map && order &&
             (!src->value_count || (dst->fixed_phys && dst->max_phys)) &&
             (!src->live_out || (dst->live_out && dst->live_out_reg)) &&
             (!src->phys || dst->phys) && (!src->publication || dst->publication);
   if (!ok)
      goto done;

   /* Recreate in reverse, as creation prepends to the allocation list. */
   nr_blocks = 0;
   for (struct agx_apple9_block *b = src->allocated_blocks; b; b = b->allocated_next)
      order[nr_blocks++] = b;
   for (unsigned i = nr_blocks; i-- > 0;) {
      struct agx_apple9_block *block = agx_apple9_block_create(dst);
      if (!block || !_mesa_hash_table_insert(map, order[i], block)) {
         ok = false;
         goto done;
      }
   }

#define MAP(ptr) apple9_clone_map(map, (ptr), &ok)
   for (unsigned i = 0; i < nr_blocks && ok; ++i) {
      const struct agx_apple9_block *from = order[i];
      struct agx_apple9_block *to = MAP(from);
      to->next = MAP(from->next);
      to->prev = MAP(from->prev);
      to->nir = from->nir;
      to->nir_exit = from->nir_exit;
      to->placed = from->placed;
      to->index = from->index;
      to->cfg_succs[0] = MAP(from->cfg_succs[0]);
      to->cfg_succs[1] = MAP(from->cfg_succs[1]);
      to->cfg_index = from->cfg_index;
      to->cfg_active = from->cfg_active;
      to->loop_header = from->loop_header;
      to->num_cfg_preds = from->num_cfg_preds;
      if (from->num_cfg_preds) {
         to->cfg_preds = malloc(from->num_cfg_preds * sizeof(*to->cfg_preds));
         ok &= to->cfg_preds != NULL;
         for (unsigned p = 0; ok && p < from->num_cfg_preds; ++p)
            to->cfg_preds[p] = MAP(from->cfg_preds[p]);
      }
      to->offset = from->offset;
      if (from->live_in && from->live_out) {
         to->live_in = apple9_dup(from->live_in, from->live_words * sizeof(BITSET_WORD));
         to->live_out = apple9_dup(from->live_out, from->live_words * sizeof(BITSET_WORD));
         to->live_words = from->live_words;
         ok &= to->live_in && to->live_out;
      }
      list_for_each_entry(struct apple9_instruction_node, node, &from->instructions, link) {
         struct apple9_instruction_node *copy = malloc(sizeof(*copy));
         if (!copy || !_mesa_hash_table_insert(map, &node->instruction, &copy->instruction)) {
            free(copy);
            ok = false;
            break;
         }
         *copy = *node;
         copy->block = to;
         if (node->instruction.phi_srcs) {
            copy->instruction.phi_srcs = apple9_dup(
               node->instruction.phi_srcs,
               node->instruction.phi_src_count * sizeof(*node->instruction.phi_srcs));
            ok &= copy->instruction.phi_srcs != NULL;
         }
         list_addtail(&copy->link, &to->instructions);
      }
   }
   if (!ok)
      goto done;
   dst->blocks = MAP(src->blocks);
   dst->last_block = MAP(src->last_block);
   dst->current_block = MAP(src->current_block);
   if (!ok)
      goto done;

   for (unsigned i = 0; i < nr_blocks; ++i) {
      list_for_each_entry(struct apple9_instruction_node, node,
                          &((struct agx_apple9_block *)MAP(order[i]))->instructions, link) {
         struct agx_apple9_vir_instr *I = &node->instruction;
         I->branch_target = MAP(I->branch_target);
         I->completion_consumer = MAP(I->completion_consumer);
      }
   }
#undef MAP

done:
   free(order);
   _mesa_hash_table_destroy(map, NULL);
   if (!ok) {
      agx_apple9_vir_finish(dst);
      return false;
   }
   return true;
}

bool
agx_apple9_vir_ensure_value_capacity(struct agx_apple9_vir_program *program,
                                     unsigned needed)
{
   if (needed <= program->value_capacity)
      return true;
   unsigned capacity = program->value_capacity ? program->value_capacity : 64;
   while (capacity < needed) {
      if (capacity > UINT32_MAX / 2) {
         capacity = needed;
         break;
      }
      capacity *= 2;
   }
   uint8_t *fixed = realloc(program->fixed_phys, capacity);
   if (fixed == NULL) {
      program->oom = true;
      return false;
   }
   program->fixed_phys = fixed;
   uint8_t *maximum = realloc(program->max_phys, capacity);
   if (maximum == NULL) {
      program->oom = true;
      return false;
   }
   program->max_phys = maximum;
   program->value_capacity = capacity;
   return true;
}

static uint32_t
apple9_vir_new_value(struct agx_apple9_vir_program *program,
                     unsigned fixed_phys)
{
   agx_apple9_invalidate_uses(program);
   if (program->value_count == UINT32_MAX)
      return AGX_APPLE9_VREG_INVALID;
   const unsigned new_count = program->value_count + 1;
   if (!agx_apple9_vir_ensure_value_capacity(program, new_count))
      return AGX_APPLE9_VREG_INVALID;
   uint32_t value = program->value_count++;
   program->fixed_phys[value] = fixed_phys;
   program->max_phys[value] = AGX_APPLE9_PHYS_INVALID;
   return value;
}

bool
agx_apple9_vir_append_values(struct agx_apple9_vir_program *program, unsigned count)
{
   agx_apple9_invalidate_uses(program);
   if (count == 0)
      return true;

   if (program->value_count > UINT32_MAX - count)
      return false;

   const unsigned old_count = program->value_count;
   const unsigned new_count = program->value_count + count;
   if (!agx_apple9_vir_ensure_value_capacity(program, new_count))
      return false;
   memset(&program->fixed_phys[old_count], AGX_APPLE9_PHYS_INVALID, count);
   memset(&program->max_phys[old_count], AGX_APPLE9_PHYS_INVALID, count);
   program->value_count += count;
   return true;
}

struct agx_apple9_vir_instr *
agx_apple9_vir_append_instruction(struct agx_apple9_vir_program *program)
{
   agx_apple9_invalidate_uses(program);
   if (program->instruction_count >= AGX_APPLE9_MAX_INSTRUCTIONS ||
       program->unplaced_instructions >=
          AGX_APPLE9_MAX_INSTRUCTIONS - program->instruction_count) {
      program->oom = true;
      return NULL;
   }
   if (!program->current_block) {
      struct agx_apple9_block *block = agx_apple9_block_create(program);
      if (!block) {
         program->oom = true;
         return NULL;
      }
      agx_apple9_block_begin(program, block);
   }
   struct apple9_instruction_node *node = calloc(1, sizeof(*node));
   if (!node) {
      program->oom = true;
      return NULL;
   }
   node->block = program->current_block;
   list_addtail(&node->link, &node->block->instructions);
   if (node->block->placed)
      ++program->instruction_count;
   else
      ++program->unplaced_instructions;
   return &node->instruction;
}

struct agx_apple9_vir_instr *
a9_emit_raw(struct agx_apple9_vir_program *program,
            enum agx_apple9_vir_opcode op, enum agx_apple9_encoding encoding,
            unsigned dest_components, const uint32_t *src, unsigned nr_srcs,
            uint32_t immediate)
{
   if (program == NULL || dest_components > UINT8_MAX ||
       nr_srcs > AGX_APPLE9_MAX_VIR_SRCS || (nr_srcs && src == NULL))
      return NULL;

   const uint32_t dest = dest_components ? program->value_count
                                         : AGX_APPLE9_VREG_INVALID;
   if (dest_components &&
       !agx_apple9_vir_append_values(program, dest_components))
      return NULL;

   struct agx_apple9_vir_instr *instruction =
      agx_apple9_vir_append_instruction(program);
   if (instruction == NULL) {
      if (dest_components)
         program->value_count = dest;
      return NULL;
   }

   *instruction = (struct agx_apple9_vir_instr){
      .op = op,
      .encoding = encoding,
      .dest = dest,
      .dest_components = dest_components,
      .immediate = immediate,
      .branch_target = NULL,
      .memory_index_shift =
         (dest_components && op == AGX_APPLE9_VIR_DEVICE_LOAD) ? 2 : 0,
      .nr_srcs = nr_srcs,
   };
   for (unsigned i = 0; i < nr_srcs; ++i)
      instruction->src[i] = src[i];
   return instruction;
}

uint32_t
agx_apple9_vir_emit(struct agx_apple9_vir_program *program,
                    enum agx_apple9_vir_opcode op,
                    enum agx_apple9_encoding encoding, const uint32_t *src,
                    unsigned nr_srcs, uint32_t immediate)
{
   assert(nr_srcs <= AGX_APPLE9_MAX_VIR_SRCS);
   struct agx_apple9_vir_instr *ins =
      a9_emit_raw(program, op, encoding, 1, src, nr_srcs, immediate);
   return ins ? ins->dest : AGX_APPLE9_VREG_INVALID;
}

bool
agx_apple9_vir_emit_side_effect(struct agx_apple9_vir_program *program,
                                enum agx_apple9_vir_opcode op,
                                enum agx_apple9_encoding encoding,
                                const uint32_t *src, unsigned nr_srcs,
                                uint32_t immediate)
{
   return a9_emit_raw(program, op, encoding, 0, src, nr_srcs, immediate) !=
          NULL;
}

bool
agx_apple9_layout_object_calls(struct agx_apple9_vir_program *p,
                              const char **reason)
{
   /* Validate before moving anything. Each closed callee is a single logical
    * block: its mask operations cannot escape the call. Real task functions,
    * nested calls and spill frames require further ABI work. */
   struct agx_apple9_vir_instr *call = NULL;
   bool returned = false, found = false;
   agx_apple9_foreach_instr_global(p, _b, I) {
      if (returned && I->op != AGX_APPLE9_VIR_OBJECT_RESUME)
         goto invalid;
      switch (I->op) {
      case AGX_APPLE9_VIR_OBJECT_CALL:
         if (call || I->branch_target)
            goto invalid;
         call = I;
         found = true;
         break;
      case AGX_APPLE9_VIR_OBJECT_RETURN:
         if (!call)
            goto invalid;
         returned = true;
         break;
      case AGX_APPLE9_VIR_OBJECT_RESUME:
         if (!returned)
            goto invalid;
         call = NULL;
         returned = false;
         break;
      default:
         if (call && (I->branch_target || I->op == AGX_APPLE9_VIR_HALT ||
                      I->op == AGX_APPLE9_VIR_PHI))
            goto invalid;
         break;
      }
      if (call && agx_apple9_instr_block(call) != agx_apple9_instr_block(I))
         goto invalid;
   }
   if (call)
      goto invalid;
   if (!found)
      return true;
   if (!p->physical || !p->dependencies_finalized || p->scratch_size) {
      if (reason)
         *reason = "object calls require scheduled allocation without scratch";
      return false;
   }

   /* STOP separates the main from its leaf functions. Every instruction,
    * including that terminator, has already been allocated and scheduled. */
   struct agx_apple9_vir_instr *last_ins = agx_apple9_last_instr(p);
   if (!last_ins || last_ins->op != AGX_APPLE9_VIR_HALT)
      goto invalid;
   struct agx_apple9_block *last_main = p->last_block;
   for (struct agx_apple9_block *b = p->blocks; b; b = b->next) {
      struct apple9_instruction_node *node =
         list_is_empty(&b->instructions) ? NULL :
            list_first_entry(&b->instructions, struct apple9_instruction_node, link);
      while (node) {
         if (node->instruction.op == AGX_APPLE9_VIR_OBJECT_CALL) {
            struct agx_apple9_block *callee = agx_apple9_block_create(p);
            if (!callee)
               return false;
            agx_apple9_block_begin(p, callee);
            node->instruction.branch_target = callee;
            bool end;
            do {
               struct apple9_instruction_node *move =
                  list_entry(node->link.next, struct apple9_instruction_node, link);
               end = move->instruction.op == AGX_APPLE9_VIR_OBJECT_RETURN;
               list_del(&move->link);
               list_addtail(&move->link, &callee->instructions);
               move->block = callee;
            } while (!end);
         }
         node = node->link.next == &b->instructions ? NULL :
            list_entry(node->link.next, struct apple9_instruction_node, link);
      }
      if (b == last_main)
         break;
   }
   agx_apple9_invalidate_uses(p);
   /* Only layout changed. Control boundaries already drain dependencies. */
   p->dependencies_finalized = true;
   return true;

invalid:
   if (reason)
      *reason = "invalid closed object call region";
   return false;
}

uint32_t
agx_apple9_vir_input(struct agx_apple9_vir_program *program, unsigned phys)
{
   if (phys >= AGX_APPLE9_GPR_COUNT)
      return AGX_APPLE9_VREG_INVALID;

   return apple9_vir_new_value(program, phys);
}

static bool
apple9_device_load_slot_valid(enum agx_apple9_scoreboard_slot slot)
{
   return slot >= AGX_APPLE9_SCOREBOARD_SLOT_1 &&
          slot <= AGX_APPLE9_SCOREBOARD_SLOT_6;
}

uint32_t
a9_emit_device_load(struct agx_apple9_vir_program *program, unsigned binding,
                    uint32_t index, unsigned components, unsigned bits,
                    const struct agx_apple9_device_load_contract *contract)
{
   if (program == NULL || contract == NULL || binding > UINT8_MAX ||
       index >= program->value_count ||
       (contract->flags & ~AGX_APPLE9_DEVICE_LOAD_HAS_NEXT) ||
       (!apple9_device_load_slot_valid(contract->scoreboard_slot) &&
        contract->scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_AUTO))
      return AGX_APPLE9_VREG_INVALID;

   if (contract->index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR &&
       contract->index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR)
      return AGX_APPLE9_VREG_INVALID;

   if (!((bits == 32 && components >= 1 && components <= 4) ||
         (bits == 16 && (components == 2 || components == 4))))
      return AGX_APPLE9_VREG_INVALID;

   const unsigned gprs = bits == 16 ? components / 2 : components;
   struct agx_apple9_vir_instr *ins = a9_emit_raw(
      program, AGX_APPLE9_VIR_DEVICE_LOAD, AGX_APPLE9_ENC_DEVICE_LOAD, gprs,
      &index, 1, binding);
   if (!ins)
      return AGX_APPLE9_VREG_INVALID;

   ins->device_load_flags = contract->flags;
   ins->device_load_index_kind = contract->index_kind;
   ins->producer_scoreboard_slot = contract->scoreboard_slot;
   if (bits == 16) {
      ins->memory_bits = 16;
      ins->memory_components = components;
      ins->memory_index_shift = components == 4 ? 3 : 2;
   } else if (components > 1) {
      ins->memory_index_shift = components == 2 ? 3 : 4;
   }
   return ins->dest;
}

uint32_t
a9_emit_tex(struct agx_apple9_vir_program *program,
            const struct a9_tex_desc *desc)
{
   if (!program || !desc || desc->texture >= AGX_APPLE9_GRAPHICS_MAX_TEXTURES ||
       desc->sampler >= AGX_APPLE9_GRAPHICS_MAX_SAMPLERS ||
       desc->dimension >= AGX_APPLE9_TEXTURE_DIM_COUNT ||
       desc->pub_comps == 0 || desc->nr_pub_srcs > ARRAY_SIZE(desc->pub_srcs) ||
       !a9_srcs_valid(program, desc->pub_srcs, desc->nr_pub_srcs))
      return AGX_APPLE9_VREG_INVALID;

   const unsigned nr_sample_srcs =
      desc->sample_nr_srcs ? desc->sample_nr_srcs : desc->pub_comps;
   if (nr_sample_srcs > AGX_APPLE9_MAX_VIR_SRCS ||
       nr_sample_srcs > desc->pub_comps)
      return AGX_APPLE9_VREG_INVALID;

   struct agx_apple9_vir_instr *pub = a9_emit_raw(
      program, AGX_APPLE9_VIR_PUBLICATION_TUPLE, desc->pub_enc, desc->pub_comps,
      desc->pub_srcs, desc->nr_pub_srcs, 0);
   if (!pub)
      return AGX_APPLE9_VREG_INVALID;

   uint32_t sample_srcs[AGX_APPLE9_MAX_VIR_SRCS];
   for (unsigned i = 0; i < nr_sample_srcs; ++i)
      sample_srcs[i] = pub->dest + i;

   struct agx_apple9_vir_instr *sample = a9_emit_raw(
      program, AGX_APPLE9_VIR_TEXTURE_SAMPLE, desc->sample_enc, 4, sample_srcs,
      nr_sample_srcs, desc->immediate);
   if (!sample) {
      uint32_t pub_dest = pub->dest;
      agx_apple9_vir_remove(program, pub);
      program->value_count = pub_dest;
      return AGX_APPLE9_VREG_INVALID;
   }

   sample->texture_index = desc->texture;
   sample->sampler_index = desc->sampler;
   sample->texture_dimension = desc->dimension;
   sample->texture_shadow = desc->shadow;
   sample->texture_min_lod = desc->min_lod;
   sample->texture_multisampled = desc->multisampled;
   sample->texture_fetch = desc->fetch;
   sample->texture_imm_lod = desc->imm_lod;
   sample->texture_imm_lod_uq4_2 = desc->imm_lod ? desc->imm_lod_uq4_2 : 0;
   sample->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
   return sample->dest;
}

uint32_t
a9_emit_tex_grad(struct agx_apple9_vir_program *program, const uint32_t *src,
                 unsigned texture, unsigned sampler, unsigned dimension,
                 bool shadow, bool min_lod)
{
   bool extended = dimension || shadow || min_lod;
   bool volume_block = dimension == 3 || dimension == 1 || dimension == 4;
   unsigned count = dimension == 3 ? (min_lod ? 10 : 9)
                  : (dimension == 1 || dimension == 4) ? 9
                  : extended ? 8 : 6;
   if (!src || dimension > 4 || (volume_block && shadow) ||
       ((dimension == 1 || dimension == 4) && min_lod))
      return AGX_APPLE9_VREG_INVALID;

   struct a9_tex_desc d = {
      .pub_enc = volume_block
                    ? (min_lod ? AGX_APPLE9_ENC_TEXTURE_GRAD_VOLUME_MIN_LOD_PARAMS
                               : AGX_APPLE9_ENC_TEXTURE_GRAD_VOLUME_PARAMS)
                 : extended ? AGX_APPLE9_ENC_TEXTURE_GRAD_ARRAY_PARAMS
                            : AGX_APPLE9_ENC_TEXTURE_GRAD_PARAMS,
      .sample_enc = AGX_APPLE9_ENC_TEXTURE_GRAD,
      .pub_comps = volume_block ? 16 : 8,
      .nr_pub_srcs = count,
      .sample_nr_srcs = 1,
      .texture = texture,
      .sampler = sampler,
      .dimension = dimension,
      .shadow = shadow,
      .min_lod = min_lod,
   };
   memcpy(d.pub_srcs, src, count * sizeof(src[0]));
   return a9_emit_tex(program, &d);
}

bool
agx_apple9_vir_emit_image_store_ex(struct agx_apple9_vir_program *program,
                                   const uint32_t *coords, const uint32_t *data,
                                   uint32_t index, unsigned dimension,
                                   unsigned bits, bool integer, bool fragment)
{
   unsigned coord_count = dimension == 0 ? 2 : 3;
   unsigned data_count = bits == 16 ? 2 : 4;
   if (!program || index >= program->value_count || dimension > 3 ||
       (bits != 16 && bits != 32) || !a9_srcs_valid(program, coords, coord_count) ||
       !a9_srcs_valid(program, data, data_count))
      return false;

   uint32_t zero = agx_apple9_vir_emit(program, AGX_APPLE9_VIR_IMM,
      AGX_APPLE9_ENC_MOV_IMM32, NULL, 0, 0);
   uint32_t pair_src[] = {index, zero};
   uint32_t pair = agx_apple9_vir_emit_collect(program, pair_src, 2);
   if (pair == AGX_APPLE9_VREG_INVALID)
      return false;

   uint32_t pub_srcs[8];
   unsigned nr_pub = 8;
   enum agx_apple9_encoding pub_enc = AGX_APPLE9_ENC_IMAGE_WRITE_PARAMS;
   if (dimension == 0 && bits == 16) {
      pub_enc = AGX_APPLE9_ENC_IMAGE_WRITE_PARAMS_16;
      nr_pub = 4;
      pub_srcs[0] = coords[0]; pub_srcs[1] = coords[1];
      pub_srcs[2] = data[0];   pub_srcs[3] = data[1];
   } else if (dimension == 3) {
      pub_srcs[0] = coords[0]; pub_srcs[1] = coords[1];
      pub_srcs[2] = coords[2]; pub_srcs[3] = zero;
      pub_srcs[4] = data[0];   pub_srcs[5] = data[1];
      pub_srcs[6] = bits == 16 ? zero : data[2];
      pub_srcs[7] = bits == 16 ? zero : data[3];
   } else if (dimension == 1 || dimension == 2) {
      pub_srcs[0] = coords[0]; pub_srcs[1] = coords[1];
      pub_srcs[2] = data[0];   pub_srcs[3] = coords[2];
      pub_srcs[4] = zero;      pub_srcs[5] = data[1];
      pub_srcs[6] = bits == 16 ? zero : data[2];
      pub_srcs[7] = bits == 16 ? zero : data[3];
   } else {
      pub_enc = AGX_APPLE9_ENC_IMAGE_WRITE_PARAMS_2D;
      nr_pub = 6;
      pub_srcs[0] = coords[0]; pub_srcs[1] = coords[1];
      pub_srcs[2] = data[0];   pub_srcs[3] = data[1];
      pub_srcs[4] = data[2];   pub_srcs[5] = data[3];
   }

   const unsigned pub_comps =
      pub_enc == AGX_APPLE9_ENC_IMAGE_WRITE_PARAMS_16 ? 4u : 8u;
   struct agx_apple9_vir_instr *pub = a9_emit_raw(
      program, AGX_APPLE9_VIR_PUBLICATION_TUPLE, pub_enc, pub_comps, pub_srcs,
      nr_pub, 0);
   if (!pub)
      return false;

   uint32_t sources[10];
   for (unsigned i = 0; i < pub_comps; ++i)
      sources[i] = pub->dest + i;
   sources[pub_comps] = pair;
   sources[pub_comps + 1] = pair + 1;
   struct agx_apple9_vir_instr *store = a9_emit_raw(
      program, AGX_APPLE9_VIR_IMAGE_STORE,
      dimension == 2 ? AGX_APPLE9_ENC_IMAGE_WRITE_LAYERED
                     : AGX_APPLE9_ENC_IMAGE_WRITE,
      0, sources, pub_comps + 2u, integer);
   if (!store)
      return false;
   store->texture_dimension = dimension == 2 ? 0 : dimension;
   store->memory_bits = bits == 16 ? 16 : 0;
   store->image_fragment = fragment;
   return true;
}

static bool
apple9_local_type_valid(bool is_private, unsigned components, unsigned bits,
                        unsigned *gprs_out)
{
   unsigned b = bits ? bits : 32;
   if (b == 8 && components == 1) {
      *gprs_out = 1;
      return true;
   }
   if (b == 16 && (components == 1 || (!is_private && (components == 2 || components == 4)))) {
      *gprs_out = components == 4 ? 2 : 1;
      return true;
   }
   if (b == 32 && components >= 1 && components <= 4) {
      *gprs_out = components;
      return true;
   }
   return false;
}

uint32_t
a9_emit_local_load(struct agx_apple9_vir_program *program, bool is_private,
                   uint32_t index, unsigned imm, unsigned components,
                   unsigned bits)
{
   unsigned gprs = 0;
   if (!program || index >= program->value_count ||
       imm >= (is_private ? 8192u : 64u) ||
       !apple9_local_type_valid(is_private, components, bits, &gprs))
      return AGX_APPLE9_VREG_INVALID;

   struct agx_apple9_vir_instr *ins = a9_emit_raw(
      program,
      is_private ? AGX_APPLE9_VIR_PRIVATE_LOAD : AGX_APPLE9_VIR_SHARED_LOAD,
      is_private ? AGX_APPLE9_ENC_PRIVATE_LOAD : AGX_APPLE9_ENC_SHARED_LOAD,
      gprs, &index, 1, imm);
   if (!ins)
      return AGX_APPLE9_VREG_INVALID;
   ins->memory_bits = bits == 32 ? 0 : bits;
   ins->memory_components = components;
   ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
   ins->scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
   return ins->dest;
}

bool
a9_emit_local_store(struct agx_apple9_vir_program *program, bool is_private,
                    const uint32_t *data, unsigned components, unsigned bits,
                    uint32_t index, unsigned imm)
{
   unsigned gprs = 0;
   if (!program || index >= program->value_count ||
       imm >= (is_private ? 8192u : 64u) ||
       !apple9_local_type_valid(is_private, components, bits, &gprs) ||
       !a9_srcs_valid(program, data, gprs))
      return false;

   uint32_t srcs[5];
   memcpy(srcs, data, gprs * sizeof(data[0]));
   srcs[gprs] = index;
   struct agx_apple9_vir_instr *ins = a9_emit_raw(
      program,
      is_private ? AGX_APPLE9_VIR_PRIVATE_STORE : AGX_APPLE9_VIR_SHARED_STORE,
      is_private ? AGX_APPLE9_ENC_PRIVATE_STORE : AGX_APPLE9_ENC_SHARED_STORE,
      0, srcs, gprs + 1, imm);
   if (!ins)
      return false;
   ins->memory_bits = bits == 32 ? 0 : bits;
   ins->memory_components = components;
   return true;
}

static bool
apple9_subgroup_reduce_valid(enum agx_apple9_subgroup_reduce_op op,
                             unsigned bits, bool prefix_exclusive)
{
   if ((unsigned)op >= AGX_APPLE9_SUBGROUP_REDUCE_COUNT)
      return false;
   const struct agx_apple9_subgroup_reduce_desc *desc =
      &agx_apple9_subgroup_reduce_table[op];
   const uint8_t width = bits == 16 ? AGX_APPLE9_WIDTH_16
                       : bits == 32 ? AGX_APPLE9_WIDTH_32
                                    : 0;
   return (desc->width_mask & width) &&
          (!prefix_exclusive || desc->prefix_supported);
}

uint32_t
a9_subgroup_reduce(struct agx_apple9_vir_program *program,
                   enum agx_apple9_subgroup_reduce_op op, uint32_t src,
                   unsigned bits, bool quad, bool prefix_exclusive)
{
   if (!apple9_subgroup_reduce_valid(op, bits, prefix_exclusive))
      return AGX_APPLE9_VREG_INVALID;
   uint32_t imm = (uint32_t)op |
                  (quad ? AGX_APPLE9_SUBGROUP_REDUCE_QUAD : 0) |
                  (prefix_exclusive ? AGX_APPLE9_SUBGROUP_REDUCE_PREFIX : 0) |
                  (bits == 16 ? AGX_APPLE9_SUBGROUP_REDUCE_16BIT : 0);
   return a9_alu1(program, AGX_APPLE9_VIR_SUBGROUP_REDUCE,
                  AGX_APPLE9_ENC_SUBGROUP_REDUCE, src, imm);
}

bool
agx_apple9_mma_flags_valid(uint32_t flags)
{
   if (flags & ~0x1ffu)
      return false;
   enum agx_apple9_mma_type ty_a = agx_apple9_mma_src_type(flags, 0);
   enum agx_apple9_mma_type ty_b = agx_apple9_mma_src_type(flags, 1);
   enum agx_apple9_mma_type ty_c = agx_apple9_mma_src_type(flags, 2);
   enum agx_apple9_mma_type ty_dst = agx_apple9_mma_dst_type(flags);
   bool has_c = agx_apple9_mma_has_c(flags);
   if (ty_a > AGX_APPLE9_MMA_F32 || ty_b > AGX_APPLE9_MMA_F32 ||
       ty_c > AGX_APPLE9_MMA_F32)
      return false;
   if (ty_dst == AGX_APPLE9_MMA_F32)
      return true;
   if (ty_dst == AGX_APPLE9_MMA_F16)
      return ty_a == AGX_APPLE9_MMA_F16 && ty_b == AGX_APPLE9_MMA_F16 &&
             (!has_c || ty_c == AGX_APPLE9_MMA_F16);
   return false;
}

uint32_t
agx_apple9_vir_emit_mma(struct agx_apple9_vir_program *program,
                        const uint32_t *src_a, const uint32_t *src_b,
                        const uint32_t *src_c, uint32_t flags)
{
   if (!program || !src_a || !src_b || !agx_apple9_mma_flags_valid(flags))
      return AGX_APPLE9_VREG_INVALID;
   if (agx_apple9_mma_has_c(flags) && !src_c)
      return AGX_APPLE9_VREG_INVALID;

   unsigned off[3], w[3];
   unsigned nr_srcs = agx_apple9_mma_src_layout(flags, off, w);
   uint32_t srcs[6];
   const uint32_t *inputs[3] = {src_a, src_b, src_c};
   for (unsigned k = 0; k < 3; ++k) {
      for (unsigned c = 0; c < w[k]; ++c)
         srcs[off[k] + c] = inputs[k][c];
   }

   enum agx_apple9_mma_type ty_dst = agx_apple9_mma_dst_type(flags);
   return a9_tuple(program, AGX_APPLE9_VIR_MMA,
                   ty_dst == AGX_APPLE9_MMA_F32 ? AGX_APPLE9_ENC_MMA_F32
                                                : AGX_APPLE9_ENC_MMA_F16,
                   ty_dst == AGX_APPLE9_MMA_F32 ? 2 : 1, srcs, nr_srcs, flags);
}

/* Publish a coordinate/byte-offset tuple, then export the implicit tile. */
bool
agx_apple9_vir_emit_block_image_store(
   struct agx_apple9_vir_program *program, const uint32_t src[4],
   unsigned image, unsigned format, bool multisampled, bool array,
   bool sample_zero)
{
   if (image >= 256 || format > 15 || (multisampled && sample_zero) ||
       !a9_srcs_valid(program, src, array ? 4 : 3))
      return false;
   uint32_t fields[] = {src[0], src[1], src[2], src[2]};
   bool extended = multisampled || array;
   unsigned count = extended ? 4 : 3;
   if (array) {
      fields[2] = src[3];
   } else if (multisampled) {
      fields[2] = agx_apple9_vir_emit(program, AGX_APPLE9_VIR_IMM,
         AGX_APPLE9_ENC_MOV_IMM32, NULL, 0, 0);
      if (fields[2] == AGX_APPLE9_VREG_INVALID)
         return false;
   }
   struct agx_apple9_vir_instr *pub = a9_emit_raw(
      program, AGX_APPLE9_VIR_PUBLICATION_TUPLE,
      extended ? AGX_APPLE9_ENC_BLOCK_STORE_EXTENDED_PARAMS
               : AGX_APPLE9_ENC_BLOCK_STORE_PARAMS,
      4, fields, count, 0);
   if (!pub)
      return false;
   uint32_t sources[] = {pub->dest, pub->dest + 1, pub->dest + 2, pub->dest + 3};
   struct agx_apple9_vir_instr *store = a9_emit_raw(
      program, AGX_APPLE9_VIR_BLOCK_IMAGE_STORE,
      extended ? AGX_APPLE9_ENC_BLOCK_IMAGE_STORE_EXTENDED
               : AGX_APPLE9_ENC_BLOCK_IMAGE_STORE,
      0, sources, count, format);
   if (!store)
      return false;
   store->texture_index = image;
   store->texture_dimension = array ? 2 : 0;
   store->texture_multisampled = multisampled;
   store->block_store_sample_zero = sample_zero;
   if (!a9_emit_raw(program, AGX_APPLE9_VIR_TILE_FENCE,
                    AGX_APPLE9_ENC_TILE_FENCE, 0, NULL, 0, 0x300))
      return false;
   return true;
}

bool
agx_apple9_vir_set_texture_sparse(struct agx_apple9_vir_program *program,
                                  struct agx_apple9_vir_instr *sample,
                                  unsigned mask)
{
   if (!program || !sample || sample->op != AGX_APPLE9_VIR_TEXTURE_SAMPLE ||
       !mask || mask > 0xf)
      return false;
   unsigned comps = util_bitcount(mask) + 1;
   if (comps > 4) {
      assert(sample->dest + 4 == program->value_count);
      if (!agx_apple9_vir_append_values(program, comps - 4))
         return false;
   }
   sample->texture_sparse = true;
   sample->texture_result_mask = mask;
   sample->dest_components = comps;
   return true;
}

uint32_t
agx_apple9_vir_emit_collect(struct agx_apple9_vir_program *program,
                            const uint32_t *src, unsigned components)
{
   if (components < 2 || components > 4)
      return AGX_APPLE9_VREG_INVALID;
   return a9_tuple(program, AGX_APPLE9_VIR_COLLECT, AGX_APPLE9_ENC_PSEUDO,
                   components, src, components, 0);
}

bool
agx_apple9_vir_phi_alloc_srcs(struct agx_apple9_vir_instr *phi,
                              unsigned num_preds)
{
   if (!phi || phi->op != AGX_APPLE9_VIR_PHI)
      return false;

   free(phi->phi_srcs);
   phi->phi_srcs = NULL;
   phi->phi_src_count = 0;
   phi->nr_srcs = 0;

   if (num_preds <= AGX_APPLE9_MAX_VIR_SRCS) {
      phi->nr_srcs = num_preds;
      for (unsigned i = 0; i < num_preds; ++i)
         phi->src[i] = AGX_APPLE9_VREG_INVALID;
      return true;
   }

   phi->phi_srcs = malloc(num_preds * sizeof(*phi->phi_srcs));
   if (!phi->phi_srcs)
      return false;
   phi->phi_src_count = num_preds;
   for (unsigned i = 0; i < num_preds; ++i)
      phi->phi_srcs[i] = AGX_APPLE9_VREG_INVALID;
   return true;
}

struct agx_apple9_vir_instr *
agx_apple9_vir_emit_phi_instr(struct agx_apple9_vir_program *program,
                              struct agx_apple9_block *block,
                              unsigned num_preds)
{
   if (!program || (block && block->program != program))
      return NULL;

   struct agx_apple9_block *saved = program->current_block;
   if (block)
      program->current_block = block;
   struct agx_apple9_vir_instr *phi = a9_emit_raw(
      program, AGX_APPLE9_VIR_PHI, AGX_APPLE9_ENC_PSEUDO, 1, NULL, 0, 0);
   if (block)
      program->current_block = saved;
   if (!phi)
      return NULL;

   if (!agx_apple9_vir_phi_alloc_srcs(phi, num_preds)) {
      agx_apple9_vir_remove(program, phi);
      program->oom = true;
      return NULL;
   }
   return phi;
}

uint32_t
agx_apple9_vir_emit_phi_canonical(struct agx_apple9_vir_program *program,
                                  struct agx_apple9_block *block,
                                  unsigned num_preds)
{
   struct agx_apple9_vir_instr *phi =
      agx_apple9_vir_emit_phi_instr(program, block, num_preds);
   return phi ? phi->dest : AGX_APPLE9_VREG_INVALID;
}

bool
agx_apple9_vir_values_form_tuple(const struct agx_apple9_vir_program *program,
                             const uint32_t *values, unsigned components)
{
   if (components < 2 || components > 4)
      return false;

   for (const struct agx_apple9_block *blk = program->blocks; blk; blk = blk->next) {
      for (const struct agx_apple9_vir_instr *instruction =
              agx_apple9_block_first_instr(blk);
           instruction; instruction = agx_apple9_instr_next(instruction)) {
         if (instruction->dest != values[0] ||
             instruction->dest_components != components)
            continue;

         bool exact = true;
         for (unsigned c = 0; c < components; ++c)
            exact &= values[c] == instruction->dest + c;
         return exact;
      }
   }

   return false;
}

bool
agx_apple9_vir_emit_device_store(struct agx_apple9_vir_program *program,
                                 unsigned binding, uint32_t index,
                                 const uint32_t *data, unsigned components,
                                 unsigned bits)
{
   const bool u16_vec = bits == 16 && (components == 2 || components == 4);
   const unsigned gprs = u16_vec ? components / 2 : components;
   if (program == NULL || index >= program->value_count || binding > UINT8_MAX ||
       components < 1 || components > 4 ||
       (bits != 8 && bits != 16 && bits != 32) ||
       (components > 1 && bits != 32 && !u16_vec) ||
       !a9_srcs_valid(program, data, gprs))
      return false;

   struct agx_apple9_vir_instr *old_last =
      agx_apple9_block_last_instr(program->current_block);
   const unsigned old_value_count = program->value_count;
   uint32_t tuple = AGX_APPLE9_VREG_INVALID;
   if (gprs > 1 && !agx_apple9_vir_values_form_tuple(program, data, gprs)) {
      tuple = agx_apple9_vir_emit_collect(program, data, gprs);
      if (tuple == AGX_APPLE9_VREG_INVALID)
         return false;
   }

   uint32_t srcs[5];
   for (unsigned c = 0; c < gprs; ++c)
      srcs[c] = tuple == AGX_APPLE9_VREG_INVALID ? data[c] : tuple + c;
   srcs[gprs] = index;

   struct agx_apple9_vir_instr *ins = a9_emit_raw(
      program, AGX_APPLE9_VIR_DEVICE_STORE, AGX_APPLE9_ENC_DEVICE_STORE, 0,
      srcs, gprs + 1, binding);
   if (!ins) {
      if (program->current_block) {
         while (agx_apple9_block_last_instr(program->current_block) != old_last)
            agx_apple9_vir_remove(
               program, agx_apple9_block_last_instr(program->current_block));
      }
      program->value_count = old_value_count;
      return false;
   }

   ins->memory_bits = bits;
   ins->memory_components = components;
   ins->memory_index_shift =
      u16_vec ? (components == 4 ? 3 : 2)
              : util_logbase2(bits / 8) + (components == 1 ? 0 : components == 2 ? 1 : 2);
   return true;
}

bool
agx_apple9_vir_set_device_store_address(struct agx_apple9_vir_program *program,
                                        uint32_t address)
{
   if (!program || !program->instruction_count ||
       address >= program->value_count || address + 1 >= program->value_count)
      return false;
   struct agx_apple9_vir_instr *ins =
      program->current_block ? agx_apple9_block_last_instr(program->current_block)
                             : NULL;
   if (!ins || ins->op != AGX_APPLE9_VIR_DEVICE_STORE ||
       ins->encoding != AGX_APPLE9_ENC_DEVICE_STORE)
      return false;
   ins->encoding = AGX_APPLE9_ENC_DEVICE_STORE_INDIRECT;
   ins->memory_global = true;
   ins->src[ins->nr_srcs++] = address;
   ins->src[ins->nr_srcs++] = address + 1;
   agx_apple9_invalidate_uses(program);
   return true;
}

bool
agx_apple9_atomic_op_valid(enum agx_apple9_atomic_op op)
{
   switch (op) {
   case AGX_APPLE9_ATOMIC_ADD:
   case AGX_APPLE9_ATOMIC_AND:
   case AGX_APPLE9_ATOMIC_CMPXCHG:
   case AGX_APPLE9_ATOMIC_FADD:
   case AGX_APPLE9_ATOMIC_SMAX:
   case AGX_APPLE9_ATOMIC_SMIN:
   case AGX_APPLE9_ATOMIC_OR:
   case AGX_APPLE9_ATOMIC_SUB:
   case AGX_APPLE9_ATOMIC_UMAX:
   case AGX_APPLE9_ATOMIC_UMIN:
   case AGX_APPLE9_ATOMIC_XCHG:
   case AGX_APPLE9_ATOMIC_XOR:
      return true;
   }

   return false;
}

bool
agx_apple9_vir_set_device_atomic_address(struct agx_apple9_vir_program *program,
                                      uint32_t address)
{
   if (!program || !program->instruction_count ||
       address >= program->value_count || address + 1 >= program->value_count)
      return false;

   struct agx_apple9_vir_instr *ins =
      program->current_block ? agx_apple9_block_last_instr(program->current_block)
                             : NULL;
   if (ins && ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
      ins = agx_apple9_instr_prev(ins);
   if (!ins || ins->op != AGX_APPLE9_VIR_DEVICE_ATOMIC ||
       ins->encoding != AGX_APPLE9_ENC_DEVICE_ATOMIC)
      return false;
   ins->encoding = AGX_APPLE9_ENC_DEVICE_ATOMIC_INDIRECT;
   ins->memory_global = true;
   ins->src[ins->nr_srcs++] = address;
   ins->src[ins->nr_srcs++] = address + 1;
   agx_apple9_invalidate_uses(program);
   return true;
}

bool
agx_apple9_vir_emit_device_atomic(
   struct agx_apple9_vir_program *program, unsigned binding, uint32_t index,
   const uint32_t *data, unsigned data_components,
   enum agx_apple9_atomic_op op, bool discard_result, uint32_t *result_out)
{
   if (result_out != NULL)
      *result_out = AGX_APPLE9_VREG_INVALID;

   const unsigned expected_components =
      op == AGX_APPLE9_ATOMIC_CMPXCHG ? 2 : 1;
   if (program == NULL || data == NULL || binding > UINT8_MAX ||
       index >= program->value_count || !agx_apple9_atomic_op_valid(op) ||
       data_components != expected_components ||
       (!discard_result && result_out == NULL))
      return false;

   for (unsigned c = 0; c < data_components; ++c) {
      if (data[c] >= program->value_count)
         return false;
   }

   struct agx_apple9_vir_instr *old_last =
      agx_apple9_block_last_instr(program->current_block);
   const unsigned old_value_count = program->value_count;
   uint32_t tuple_values[2] = {data[0], data_components == 2 ? data[1] : 0};
   uint32_t tuple = AGX_APPLE9_VREG_INVALID;
   if (data_components > 1 &&
       !agx_apple9_vir_values_form_tuple(program, tuple_values, data_components)) {
      tuple = agx_apple9_vir_emit_collect(program, tuple_values,
                                          data_components);
      if (tuple == AGX_APPLE9_VREG_INVALID)
         return false;
   }

   uint32_t sources[3];
   if (tuple != AGX_APPLE9_VREG_INVALID) {
      for (unsigned c = 0; c < data_components; ++c)
         sources[c] = tuple + c;
   } else {
      memcpy(sources, tuple_values, data_components * sizeof(sources[0]));
   }
   sources[data_components] = index;

   struct agx_apple9_vir_instr *instruction = a9_emit_raw(
      program, AGX_APPLE9_VIR_DEVICE_ATOMIC, AGX_APPLE9_ENC_DEVICE_ATOMIC,
      discard_result ? 0 : 1, sources, data_components + 1, binding);
   if (!instruction) {
      if (program->current_block) {
         while (agx_apple9_block_last_instr(program->current_block) != old_last)
            agx_apple9_vir_remove(
               program, agx_apple9_block_last_instr(program->current_block));
      }
      program->value_count = old_value_count;
      return false;
   }
   uint32_t result = instruction->dest;

   instruction->memory_bits = 32;
   instruction->memory_components = data_components;
   instruction->atomic_op = op;
   instruction->atomic_discard = discard_result;
   /* Bits 12..17 are solely the input dependency mask. Ordinary GPR inputs
    * use mask zero. A direct pending-load input receives its actual producer
    * slot from the common scoreboard pass. This is independent of
    * returned-result publication below. */
   instruction->scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
   /* Returning atomics join the common six-slot allocator. The adjacent
    * DEVICE_ATOMIC_RESULT record names both the selected slot and landing GPR;
    * discarded atomics publish no result. */
   instruction->producer_scoreboard_slot =
      discard_result ? AGX_APPLE9_SCOREBOARD_SLOT_NONE
                     : AGX_APPLE9_SCOREBOARD_SLOT_AUTO;

   if (!discard_result) {
      struct agx_apple9_vir_instr *publication = a9_emit_raw(
         program, AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT,
         AGX_APPLE9_ENC_DEVICE_ATOMIC_RESULT, 0, &result, 1, 0);
      if (!publication) {
         if (program->current_block) {
            while (agx_apple9_block_last_instr(program->current_block) != old_last)
               agx_apple9_vir_remove(
                  program, agx_apple9_block_last_instr(program->current_block));
         }
         program->value_count = old_value_count;
         return false;
      }
      publication->producer_scoreboard_slot =
         instruction->producer_scoreboard_slot;
      *result_out = result;
   }
   return true;
}

/* Find a value's single definition, normally the instruction just selected,
 * by searching backwards across blocks. */
bool
agx_apple9_vir_set_load_address(struct agx_apple9_vir_program *program,
                                uint32_t value, uint32_t address)
{
   if (address >= program->value_count || address + 1 >= program->value_count)
      return false;
   for (struct agx_apple9_block *blk = program->last_block; blk; blk = blk->prev) {
      for (struct agx_apple9_vir_instr *load = agx_apple9_block_last_instr(blk);
           load; load = agx_apple9_instr_prev(load)) {
         if (load->dest != value || load->op != AGX_APPLE9_VIR_DEVICE_LOAD)
            continue;
         if (load->encoding != AGX_APPLE9_ENC_DEVICE_LOAD || load->nr_srcs != 1)
            return false;
         agx_apple9_invalidate_uses(program);
         load->encoding = AGX_APPLE9_ENC_DEVICE_LOAD_INDIRECT;
         load->nr_srcs = 3;
         load->src[1] = address;
         load->src[2] = address + 1;
         load->immediate = 0;
         load->memory_global = true;
         return true;
      }
   }
   return false;
}

bool
agx_apple9_vir_append_live_out(struct agx_apple9_vir_program *program,
                           uint32_t value, uint8_t reg, bool dedup)
{
   if (value >= program->value_count)
      return false;

   if (dedup) {
      for (unsigned i = 0; i < program->live_out_count; ++i) {
         if (program->live_out[i] == value && program->live_out_reg[i] == reg)
            return true;
      }
   }

   if (program->live_out_count == program->live_out_capacity) {
      if (program->live_out_capacity > UINT32_MAX / 2) {
         program->oom = true;
         return false;
      }
      unsigned capacity = MAX2(program->live_out_capacity * 2, 8);
      uint32_t *resized =
         realloc(program->live_out, capacity * sizeof(*program->live_out));
      if (resized == NULL) {
         program->oom = true;
         return false;
      }
      program->live_out = resized;
      uint8_t *resized_reg = realloc(program->live_out_reg, capacity);
      if (resized_reg == NULL) {
         program->oom = true;
         return false;
      }
      program->live_out_reg = resized_reg;
      program->live_out_capacity = capacity;
   }

   program->live_out[program->live_out_count] = value;
   program->live_out_reg[program->live_out_count] = reg;
   program->live_out_count++;
   return true;
}

bool
agx_apple9_vir_add_abi_output(struct agx_apple9_vir_program *program,
                              uint32_t value, unsigned phys_gpr)
{
   if (phys_gpr >= AGX_APPLE9_GPR_COUNT)
      return false;
   return agx_apple9_vir_append_live_out(program, value, phys_gpr, false);
}

uint32_t
agx_apple9_vir_emit_entry_reg(struct agx_apple9_vir_program *program,
                              unsigned phys_gpr)
{
   if (phys_gpr >= AGX_APPLE9_GPR_COUNT)
      return AGX_APPLE9_VREG_INVALID;
   return agx_apple9_vir_emit(program, AGX_APPLE9_VIR_ENTRY_REG,
                              AGX_APPLE9_ENC_PSEUDO, NULL, 0, phys_gpr);
}

bool
agx_apple9_vir_emit_abi_return(struct agx_apple9_vir_program *program)
{
   return agx_apple9_vir_emit_side_effect(program, AGX_APPLE9_VIR_ABI_RETURN,
                                          AGX_APPLE9_ENC_ABI_RETURN, NULL, 0, 0);
}

unsigned
agx_apple9_vir_dest_components(const struct agx_apple9_vir_instr *instruction)
{
   if (instruction->dest == AGX_APPLE9_VREG_INVALID)
      return 0;
   return instruction->dest_components ? instruction->dest_components : 1;
}

bool
agx_apple9_analyze_uses(struct agx_apple9_vir_program *program)
{
   if (program->use_analysis && program->use_analysis->valid)
      return true;
   struct agx_apple9_use_analysis *a = calloc(1, sizeof(*a));
   if (!a) {
      program->oom = true;
      return false;
   }
   unsigned values = MAX2(program->value_count, 1), uses = 0;
   unsigned pos = 0;
   agx_apple9_foreach_instr_global(program, _b, ins) {
      ins->index = pos++;
      uses += agx_apple9_vir_nr_srcs(ins);
   }
   a->definitions = calloc(values, sizeof(*a->definitions));
   a->first = calloc(values, sizeof(*a->first));
   a->last = calloc(values, sizeof(*a->last));
   a->uses = calloc(MAX2(uses, 1), sizeof(*a->uses));
   if (!a->definitions || !a->first || !a->last || !a->uses) {
      program->oom = true;
      goto fail;
   }
   unsigned cursor = 0;
   agx_apple9_foreach_instr_global(program, _b, ins) {
      for (unsigned c = 0; c < agx_apple9_vir_dest_components(ins); ++c) {
         if (ins->op == AGX_APPLE9_VIR_SPLIT &&
             (ins->dead_dest_mask & (1u << c)))
            continue;
         /* Values have a single definition; the device-load setters rely on
          * it when they search from the end of the program. */
         assert(ins->dest + c >= program->value_count ||
                !a->definitions[ins->dest + c]);
         if (ins->dest + c >= program->value_count || a->definitions[ins->dest + c])
            goto fail;
         a->definitions[ins->dest + c] = ins;
      }
      const unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
      for (unsigned src = 0; src < nr_srcs; ++src) {
         uint32_t value = agx_apple9_vir_src(ins, src);
         if (value == AGX_APPLE9_VREG_INVALID && ins->op == AGX_APPLE9_VIR_PHI)
            continue;
         if (value >= program->value_count)
            goto fail;
         struct agx_apple9_use *use = &a->uses[cursor++];
         *use = (struct agx_apple9_use){.instruction = ins, .source = src};
         if (a->last[value])
            a->last[value]->next = use;
         else
            a->first[value] = use;
         a->last[value] = use;
      }
   }
   a->valid = true;
   apple9_free_use_analysis(program->use_analysis);
   program->use_analysis = a;
   return true;
fail:
   apple9_free_use_analysis(a);
   return false;
}

const struct agx_apple9_vir_instr *
agx_apple9_definition(const struct agx_apple9_vir_program *program, uint32_t value)
{
   if (value >= program->value_count ||
       !agx_apple9_analyze_uses((struct agx_apple9_vir_program *)program))
      return NULL;
   return program->use_analysis->definitions[value];
}

const struct agx_apple9_use *
agx_apple9_uses(const struct agx_apple9_vir_program *program, uint32_t value)
{
   if (value >= program->value_count ||
       !agx_apple9_analyze_uses((struct agx_apple9_vir_program *)program))
      return NULL;
   return program->use_analysis->first[value];
}

/* Rewrite one register source. A valid use analysis stays valid: the use moves
 * to the new value's chain at its layout position, so passes that edit
 * operands between queries do not rebuild the whole analysis per edit. */

bool
agx_apple9_vir_is_control_side_effect(enum agx_apple9_vir_opcode op)
{
   return agx_apple9_vir_opcode_has_prop(op,
                                         AGX_APPLE9_VIR_PROP_CONTROL_SIDE_EFFECT);
}

/* The publication selector changes the destination namespace, not its
 * numeric encoding. Varying exports and texture parameters share this file. */
bool
agx_apple9_vir_publishes(const struct agx_apple9_vir_instr *instruction)
{
   return instruction->encoding == AGX_APPLE9_ENC_FLOAT2_EXPORT ||
          instruction->encoding == AGX_APPLE9_ENC_LOGIC_EXPORT ||
          instruction->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE ||
          instruction->op == AGX_APPLE9_VIR_PUB_MOV;
}

unsigned
agx_apple9_publication_bound(const struct agx_apple9_vir_instr *instruction)
{
   const struct agx_apple9_operand_constraint *dest =
      agx_apple9_find_operand(instruction->encoding, AGX_APPLE9_OPERAND_DEST);
   assert(dest);
   /* Every word of a publication tuple must fit the producer's encoding,
    * even when only its base is constrained by the consumer. */
   static_assert(AGX_APPLE9_ALLOCATABLE_PUBLICATION_COUNT <= AGX_APPLE9_PHYS_INVALID,
                 "allocated publication indices must not alias AGX_APPLE9_PHYS_INVALID");
   return MIN2(AGX_APPLE9_ALLOCATABLE_PUBLICATION_COUNT, dest->max_index + 1);
}

/* Follow coalescing pseudo instructions (VIR_PHI, VIR_SPLIT, VIR_COLLECT,
 * pseudo VIR_MOV) to the earliest real hardware consumer after `sample`,
 * which performs the scoreboard handoff. Loop backedges and chains deeper
 * than 4 return NULL (conservatively keeping the borrow alive).
 * Requires ins->index to be freshly numbered in layout order. */
static struct agx_apple9_vir_instr *
apple9_first_real_consumer(const struct agx_apple9_vir_program *program,
                           unsigned sample_pos, uint32_t base,
                           unsigned components, uint32_t dead_mask,
                           unsigned depth)
{
   if (depth > 4 || base == AGX_APPLE9_VREG_INVALID ||
       base >= program->value_count)
      return NULL;
   struct agx_apple9_vir_instr *best = NULL;
   const unsigned limit = MIN2(components, program->value_count - base);
   for (unsigned c = 0; c < limit; ++c) {
      if (c < 32 && (dead_mask & (1u << c)))
         continue;
      const uint32_t val = base + c;
      /* VIR_SPLIT registers its use only on the tuple base (def->dest). When
       * tracking a non-zero lane inside a multi-component def (e.g. COLLECT or
       * SPLIT -> SPLIT), follow matching SPLIT outputs explicitly. */
      const struct agx_apple9_vir_instr *vdef = agx_apple9_definition(program, val);
      if (vdef && vdef->dest < val) {
         unsigned lane = val - vdef->dest;
         for (const struct agx_apple9_use *bu = agx_apple9_uses(program, vdef->dest);
              bu; bu = bu->next) {
            const struct agx_apple9_vir_instr *bins = bu->instruction;
            if (bins->op != AGX_APPLE9_VIR_SPLIT ||
                bins->index <= sample_pos)
               continue;
            if (lane < agx_apple9_vir_dest_components(bins) &&
                !(lane < 32 && (bins->dead_dest_mask & (1u << lane)))) {
               struct agx_apple9_vir_instr *sh = apple9_first_real_consumer(
                  program, sample_pos, bins->dest + lane, 1, 0, depth + 1);
               if (sh && (!best || sh->index < best->index))
                  best = sh;
            }
         }
      }
      for (const struct agx_apple9_use *use = agx_apple9_uses(program, val);
           use; use = use->next) {
         struct agx_apple9_vir_instr *ins = use->instruction;
         if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
            continue;
         if (ins->index <= sample_pos)
            continue;
         if (ins->op == AGX_APPLE9_VIR_COLLECT) {
            /* Follow only the collect destination lane fed by (base + c), never
             * unrelated lanes whose earlier consumers do not retire this sample. */
            if (use->source < agx_apple9_vir_dest_components(ins)) {
               struct agx_apple9_vir_instr *h = apple9_first_real_consumer(
                  program, sample_pos, ins->dest + use->source, 1, 0,
                  depth + 1);
               if (h && (!best || h->index < best->index))
                  best = h;
            }
         } else if (ins->op == AGX_APPLE9_VIR_PHI ||
                    (ins->op == AGX_APPLE9_VIR_MOV &&
                     ins->encoding == AGX_APPLE9_ENC_PSEUDO)) {
            struct agx_apple9_vir_instr *h = apple9_first_real_consumer(
               program, sample_pos, ins->dest,
               MIN2(agx_apple9_vir_dest_components(ins), limit - c),
               0, depth + 1);
            if (h && (!best || h->index < best->index))
               best = h;
         } else if (ins->op == AGX_APPLE9_VIR_SPLIT) {
            /* Only follow destination lanes backed by [base+c, base+limit), so
             * COLLECT(tex.x, unrelated) -> SPLIT does not follow unrelated lanes. */
            struct agx_apple9_vir_instr *h = apple9_first_real_consumer(
               program, sample_pos, ins->dest,
               MIN2(agx_apple9_vir_dest_components(ins), limit - c),
               ins->dead_dest_mask, depth + 1);
            if (h && (!best || h->index < best->index))
               best = h;
         } else {
            if (!best || ins->index < best->index)
               best = ins;
            break;
         }
      }
   }
   return best;
}

/* The first instruction that completes a texture result. A phi edge copy or
 * tuple pseudo usually coalesces away in allocation, leaving the result pending
 * until the first real hardware consumer. */
static struct agx_apple9_vir_instr *
apple9_texture_handoff(const struct agx_apple9_vir_program *program,
                       const struct agx_apple9_vir_instr *producer)
{
   return apple9_first_real_consumer(program, producer->index, producer->dest,
                                     agx_apple9_vir_dest_components(producer),
                                     0, 0);
}

/* A texture bundle describes a pending operation. Its parameters remain live
 * through the first result consumer, which performs the scoreboard handoff.
 * Rewriting them between the bundle and that consumer changes the sample.
 * Varying exports remain published until shader completion. */
unsigned
agx_apple9_publication_end_instr(const struct agx_apple9_vir_program *program,
                                 const struct agx_apple9_vir_instr *pub)
{
   if (!pub)
      return program->instruction_count;
   unsigned end = pub->index;
   if (pub->op != AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
       pub->op != AGX_APPLE9_VIR_PUB_MOV &&
       pub->encoding != AGX_APPLE9_ENC_LOGIC_EXPORT)
      return program->instruction_count;

   if (program->physical) {
      unsigned base = program->phys[pub->dest];
      unsigned width = agx_apple9_vir_dest_components(pub);
      for (const struct agx_apple9_vir_instr *ins =
              agx_apple9_instr_next_global(pub);
           ins; ins = agx_apple9_instr_next_global(ins)) {
         bool reads_pub = false;
         for (unsigned s = 0; s < ins->nr_srcs; ++s) {
            uint32_t v = ins->src[s];
            if (v < program->value_count && program->publication[v] &&
                program->phys[v] >= base && program->phys[v] < base + width) {
               reads_pub = true;
               break;
            }
         }
         if (reads_pub) {
            if (ins->op == AGX_APPLE9_VIR_COVERAGE ||
                ins->op == AGX_APPLE9_VIR_DEPTH_STORE ||
                ins->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE ||
                ins->op == AGX_APPLE9_VIR_IMAGE_STORE) {
               end = MAX2(end, ins->index);
            } else if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
               unsigned slot = ins->producer_scoreboard_slot;
               unsigned handoff = program->instruction_count;
               for (const struct agx_apple9_vir_instr *c =
                       agx_apple9_instr_next_global(ins);
                    c; c = agx_apple9_instr_next_global(c)) {
                  if (c->scoreboard_slot == slot ||
                      (c->op == AGX_APPLE9_VIR_WAIT &&
                       (c->immediate & BITFIELD_BIT(slot - 1)))) {
                     handoff = c->index;
                     break;
                  }
               }
               end = MAX2(end, handoff);
            } else {
               return program->instruction_count;
            }
         }
         if (agx_apple9_vir_publishes(ins)) {
            unsigned ibase = program->phys[ins->dest];
            unsigned iw = agx_apple9_vir_dest_components(ins);
            if (ibase < base + width && base < ibase + iw)
               break;
         }
      }
      return end;
   }

   for (unsigned c = 0; c < pub->dest_components; ++c) {
      for (const struct agx_apple9_use *use = agx_apple9_uses(program, pub->dest + c);
           use; use = use->next) {
         const struct agx_apple9_vir_instr *sample = use->instruction;
         if (sample->op == AGX_APPLE9_VIR_COVERAGE || sample->op == AGX_APPLE9_VIR_DEPTH_STORE ||
             sample->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE ||
             sample->op == AGX_APPLE9_VIR_IMAGE_STORE) {
            end = MAX2(end, sample->index);
            continue;
         }
         if (sample->op != AGX_APPLE9_VIR_TEXTURE_SAMPLE)
            return program->instruction_count;
         const struct agx_apple9_vir_instr *handoff =
            apple9_texture_handoff(program, sample);
         end = MAX2(end, handoff ? handoff->index : program->instruction_count);
      }
   }

   /* Publication storage is a separate register file, but its cross-block
    * lifetime follows the same CFG as ordinary values. */
   for (struct agx_apple9_block *block = program->blocks; block; block = block->next) {
      const struct agx_apple9_vir_instr *last_ins =
         agx_apple9_block_last_instr(block);
      if (last_ins && block->live_out && BITSET_TEST(block->live_out, pub->dest))
         end = MAX2(end, last_ins->index);
   }
   return end;
}

unsigned
agx_apple9_publication_end(const struct agx_apple9_vir_program *program,
                           unsigned producer)
{
   agx_apple9_vir_number_instructions(program);
   for (const struct agx_apple9_vir_instr *ins = agx_apple9_first_instr(program);
        ins; ins = agx_apple9_instr_next_global(ins)) {
      if (ins->index == producer)
         return agx_apple9_publication_end_instr(program, ins);
   }
   return program->instruction_count;
}

bool
agx_apple9_validate_value_files(const struct agx_apple9_vir_program *program,
                           const char **reason)
{
   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (ins->dest < program->value_count &&
          program->publication[ins->dest] != agx_apple9_vir_publishes(ins))
         goto invalid;
      if (agx_apple9_vir_publishes(ins) &&
          ((agx_apple9_vir_dest_components(ins) != 1 &&
             ins->op != AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
             ins->op != AGX_APPLE9_VIR_PUB_MOV) ||
           ins->dest >= program->value_count ||
           program->fixed_phys[ins->dest] != AGX_APPLE9_PHYS_INVALID))
         goto invalid;
      const unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
      for (unsigned j = 0; j < nr_srcs; ++j) {
         uint32_t sv = agx_apple9_vir_src(ins, j);
         if (sv == AGX_APPLE9_VREG_INVALID && ins->op == AGX_APPLE9_VIR_PHI)
            continue;
         /* Table indices are ordinary GPRs. */
         bool table_index = ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE &&
                            j + ins->texture_bindless + ins->sampler_bindless >=
                               nr_srcs;
         table_index |= ins->op == AGX_APPLE9_VIR_IMAGE_STORE &&
                        j >= agx_apple9_image_store_pub_count(ins);
         if (sv >= program->value_count ||
             program->publication[sv] !=
                (!table_index &&
                 (ins->op == AGX_APPLE9_VIR_COVERAGE || ins->op == AGX_APPLE9_VIR_DEPTH_STORE ||
                  ins->op == AGX_APPLE9_VIR_VARY_STORE ||
                  ins->op == AGX_APPLE9_VIR_OBJECT_GRID_EXPORT ||
                  ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE ||
                  ins->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE ||
                  ins->op == AGX_APPLE9_VIR_IMAGE_STORE)))
            goto invalid;
      }
      if (ins->op == AGX_APPLE9_VIR_PHI &&
          ins->dest < program->value_count &&
          program->publication[ins->dest])
         goto invalid;
   }
   if (program->output < program->value_count &&
       program->publication[program->output])
      goto invalid;
   return true;
invalid:
   if (reason)
      *reason = "Apple9 value uses the wrong GPR/publication namespace";
   return false;
}

/* Even fully waited repeated U0 timed out G16 in r6. Only one invocation,
 * outside loops, is qualified. This is independent of scoreboard retirement:
 * inserting a WAIT cannot make repeated allocation safe. */
bool
agx_apple9_validate_mesh_control(const struct agx_apple9_vir_program *program,
                                const char **reason)
{
   const struct agx_apple9_vir_instr *control_ins = NULL;
   const struct agx_apple9_block *control_blk = NULL;
   const char *error = NULL;
   for (const struct agx_apple9_block *blk = program->blocks; blk; blk = blk->next) {
      for (const struct agx_apple9_vir_instr *ins =
              agx_apple9_block_first_instr(blk);
           ins; ins = agx_apple9_instr_next(ins)) {
         if (ins->op != AGX_APPLE9_VIR_MESH_CONTROL)
            continue;
         if (control_ins != NULL) {
            error = "Apple9 multiple MESH_CONTROL instructions are unsafe";
            goto fail;
         }
         control_ins = ins;
         control_blk = blk;
         const nir_block *nir = blk->nir;
         for (const nir_cf_node *parent = nir ? nir->cf_node.parent : NULL;
              parent; parent = parent->parent) {
            if (parent->type == nir_cf_node_loop) {
               error = "Apple9 MESH_CONTROL inside a loop is unsafe";
               goto fail;
            }
         }
      }
   }

   if (control_ins == NULL)
      return true;

   /* Also cover directly authored VIR and physical blocks without NIR
    * ancestry. A backward branch may repeat every instruction in its span. */
   struct set *prefix_blocks = _mesa_pointer_set_create(NULL);
   if (!prefix_blocks) {
      error = "out of memory validating Apple9 MESH_CONTROL";
      goto fail;
   }
   for (const struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (!_mesa_set_add(prefix_blocks, b)) {
         _mesa_set_destroy(prefix_blocks, NULL);
         error = "out of memory validating Apple9 MESH_CONTROL";
         goto fail;
      }
      if (b == control_blk)
         break;
   }
   for (const struct agx_apple9_block *blk = control_blk; blk; blk = blk->next) {
      const struct agx_apple9_vir_instr *start =
         blk == control_blk ? control_ins : agx_apple9_block_first_instr(blk);
      for (const struct agx_apple9_vir_instr *ins = start; ins;
           ins = agx_apple9_instr_next(ins)) {
         if ((ins->op == AGX_APPLE9_VIR_JMP_EXEC_ANY ||
              ins->op == AGX_APPLE9_VIR_JMP_EXEC_NONE) &&
             ins->branch_target &&
             _mesa_set_search(prefix_blocks, ins->branch_target)) {
            _mesa_set_destroy(prefix_blocks, NULL);
            error = "Apple9 MESH_CONTROL inside a loop is unsafe";
            goto fail;
         }
      }
   }
   _mesa_set_destroy(prefix_blocks, NULL);
   return true;

fail:
   if (reason)
      *reason = error;
   return false;
}

static bool
apple9_propagate_source_register_classes(struct agx_apple9_vir_program *program,
                                         const char **reason)
{
   agx_apple9_foreach_instr_global(program, _b, instruction) {
      if (instruction->encoding == AGX_APPLE9_ENC_PSEUDO)
         continue;

      if (instruction->op == AGX_APPLE9_VIR_MMA) {
         if (!agx_apple9_mma_flags_valid(instruction->immediate) ||
             instruction->dest == AGX_APPLE9_VREG_INVALID)
            goto invalid;
         enum agx_apple9_mma_type ty_dst =
            agx_apple9_mma_dst_type(instruction->immediate);
         unsigned dst_comps = agx_apple9_mma_type_gprs(ty_dst);
         unsigned off[3], w[3];
         unsigned expected_srcs =
            agx_apple9_mma_src_layout(instruction->immediate, off, w);
         if (instruction->nr_srcs != expected_srcs ||
             instruction->dest + dst_comps > program->value_count)
            goto invalid;
         for (unsigned c = 0; c < dst_comps; ++c) {
            uint8_t maximum = (uint8_t)(AGX_APPLE9_GPR_COUNT - dst_comps + c);
            uint32_t value = instruction->dest + c;
            if (program->max_phys[value] == AGX_APPLE9_PHYS_INVALID ||
                maximum < program->max_phys[value])
               program->max_phys[value] = maximum;
         }
         for (unsigned k = 0; k < 3; ++k) {
            for (unsigned c = 0; c < w[k]; ++c) {
               uint32_t value = instruction->src[off[k] + c];
               if (value >= program->value_count)
                  goto invalid;
               uint8_t maximum = (uint8_t)(AGX_APPLE9_GPR_COUNT - w[k] + c);
               if (program->max_phys[value] == AGX_APPLE9_PHYS_INVALID ||
                   maximum < program->max_phys[value])
                  program->max_phys[value] = maximum;
            }
         }
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_DEVICE_STORE) {
         const unsigned gprs = agx_apple9_mem_data_gprs(instruction);
         const bool indirect =
            instruction->encoding == AGX_APPLE9_ENC_DEVICE_STORE_INDIRECT;
         if (gprs < 1 || gprs > 4 ||
             instruction->nr_srcs != gprs + (indirect ? 3 : 1))
            goto invalid;

         const struct agx_apple9_operand_constraint *data =
            agx_apple9_find_operand(instruction->encoding,
                                    AGX_APPLE9_OPERAND_STORE_DATA);
         const struct agx_apple9_operand_constraint *index =
            agx_apple9_find_operand(instruction->encoding,
                                    AGX_APPLE9_OPERAND_INDEX);
         if (data == NULL || index == NULL)
            goto invalid;

         for (unsigned c = 0; c < gprs; ++c) {
            const uint32_t value = instruction->src[c];
            if (value >= program->value_count || data->max_index < gprs - 1)
               goto invalid;
            const uint8_t maximum = data->max_index - (gprs - 1) + c;
            if (program->max_phys[value] == AGX_APPLE9_PHYS_INVALID ||
                maximum < program->max_phys[value])
               program->max_phys[value] = maximum;
         }

         const uint32_t value = instruction->src[gprs];
         if (value >= program->value_count)
            goto invalid;
         if (program->max_phys[value] == AGX_APPLE9_PHYS_INVALID ||
             index->max_index < program->max_phys[value])
            program->max_phys[value] = index->max_index;
         if (indirect) {
            for (unsigned c = 0; c < 2; ++c) {
               uint32_t address = instruction->src[gprs + 1 + c];
               if (address >= program->value_count)
                  goto invalid;
            }
         }
         continue;
      }

      if (instruction->encoding == AGX_APPLE9_ENC_SHARED_STORE) {
         const unsigned gprs = agx_apple9_mem_data_gprs(instruction);
         if (gprs < 1 || gprs > 4 ||
             instruction->nr_srcs != gprs + 1 ||
             instruction->dest != AGX_APPLE9_VREG_INVALID)
            goto invalid;
         for (unsigned c = 0; c < gprs; ++c) {
            const uint32_t value = instruction->src[c];
            if (value >= program->value_count)
               goto invalid;
            const uint8_t maximum = AGX_APPLE9_GPR_COUNT - gprs + c;
            if (program->max_phys[value] == AGX_APPLE9_PHYS_INVALID ||
                maximum < program->max_phys[value])
               program->max_phys[value] = maximum;
         }
         const uint32_t address = instruction->src[gprs];
         if (address >= program->value_count)
            goto invalid;
         if (program->max_phys[address] == AGX_APPLE9_PHYS_INVALID ||
             AGX_APPLE9_GPR_COUNT - 1 < program->max_phys[address])
            program->max_phys[address] = AGX_APPLE9_GPR_COUNT - 1;
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_PRIVATE_STORE) {
         const unsigned gprs = agx_apple9_mem_data_gprs(instruction);
         if (gprs < 1 || gprs > 4 ||
             instruction->nr_srcs != gprs + 1 ||
             instruction->dest != AGX_APPLE9_VREG_INVALID)
            goto invalid;
         for (unsigned c = 0; c < gprs; ++c) {
            const uint32_t value = instruction->src[c];
            if (value >= program->value_count)
               goto invalid;
            const uint8_t maximum = AGX_APPLE9_GPR_COUNT - gprs + c;
            if (program->max_phys[value] == AGX_APPLE9_PHYS_INVALID ||
                maximum < program->max_phys[value])
               program->max_phys[value] = maximum;
         }
         const uint32_t address = instruction->src[gprs];
         if (address >= program->value_count)
            goto invalid;
         if (program->max_phys[address] == AGX_APPLE9_PHYS_INVALID ||
             AGX_APPLE9_GPR_COUNT - 1 < program->max_phys[address])
            program->max_phys[address] = AGX_APPLE9_GPR_COUNT - 1;
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_DEVICE_ATOMIC ||
          instruction->op == AGX_APPLE9_VIR_SHARED_ATOMIC) {
         const unsigned components = instruction->memory_components;
         if (components < 1 || components > 2 ||
             instruction->nr_srcs != components +
                (instruction->encoding == AGX_APPLE9_ENC_DEVICE_ATOMIC_INDIRECT ? 3 : 1) ||
             (instruction->atomic_discard
                 ? instruction->dest != AGX_APPLE9_VREG_INVALID
                 : instruction->dest >= program->value_count))
            goto invalid;

         const struct agx_apple9_operand_constraint *data =
            agx_apple9_find_operand(instruction->encoding,
                                    AGX_APPLE9_OPERAND_ATOMIC_DATA);
         const struct agx_apple9_operand_constraint *index =
            agx_apple9_find_operand(instruction->encoding,
                                    AGX_APPLE9_OPERAND_INDEX);
         if (data == NULL || index == NULL)
            goto invalid;

         for (unsigned c = 0; c < components; ++c) {
            const uint32_t value = instruction->src[c];
            if (value >= program->value_count ||
                data->max_index < components - 1)
               goto invalid;
            const uint8_t maximum = data->max_index - (components - 1) + c;
            if (program->max_phys[value] == AGX_APPLE9_PHYS_INVALID ||
                maximum < program->max_phys[value])
               program->max_phys[value] = maximum;
         }

         const uint32_t address = instruction->src[components];
         if (address >= program->value_count)
            goto invalid;
         if (program->max_phys[address] == AGX_APPLE9_PHYS_INVALID ||
             index->max_index < program->max_phys[address])
            program->max_phys[address] = index->max_index;
         if (instruction->encoding == AGX_APPLE9_ENC_DEVICE_ATOMIC_INDIRECT) {
            for (unsigned c = 0; c < 2; ++c) {
               uint32_t pointer = instruction->src[components + 1 + c];
               if (pointer >= program->value_count)
                  goto invalid;
               if (program->max_phys[pointer] == AGX_APPLE9_PHYS_INVALID ||
                   program->max_phys[pointer] > 94 + c)
                  program->max_phys[pointer] = 94 + c;
            }
         }
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_IMAGE_STORE) {
         const unsigned pub_count = agx_apple9_image_store_pub_count(instruction);
         const unsigned expected =
            pub_count + (instruction->texture_uniform_bindless ? 0u : 2u);
         if (instruction->nr_srcs != expected)
            goto invalid;
         for (unsigned s = 0; s < pub_count; ++s) {
            if (instruction->src[s] >= program->value_count)
               goto invalid;
         }
         if (!instruction->texture_uniform_bindless) {
            for (unsigned c = 0; c < 2; ++c) {
               const uint32_t value = instruction->src[pub_count + c];
               if (value >= program->value_count)
                  goto invalid;
               const uint8_t maximum = 94u + c;
               if (program->max_phys[value] == AGX_APPLE9_PHYS_INVALID ||
                   maximum < program->max_phys[value])
                  program->max_phys[value] = maximum;
            }
         }
         continue;
      }

      const struct agx_apple9_encoding_info *info =
         agx_apple9_encoding_info(instruction->encoding);
      unsigned source = 0;
      for (unsigned operand = 0; operand < info->operand_count; ++operand) {
         const struct agx_apple9_operand_constraint *constraint =
            &info->operands[operand];
         if (!(constraint->files & AGX_APPLE9_FILE_GPR) ||
             agx_apple9_inline_source_file(instruction, constraint->role) ||
             constraint->role == AGX_APPLE9_OPERAND_DEST)
            continue;
         /* 1D non-array samples and their single-word publication carry one
          * source instead of the encoding's optional second source. */
         if (instruction->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
             instruction->encoding == AGX_APPLE9_ENC_LOGIC_EXPORT &&
             constraint->role == AGX_APPLE9_OPERAND_SRC1 &&
             instruction->nr_srcs == 1u)
            continue;
         if (instruction->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE &&
             instruction->encoding == AGX_APPLE9_ENC_TEXTURE_SAMPLE &&
             instruction->texture_dimension == 5 &&
             constraint->role == AGX_APPLE9_OPERAND_SRC1 &&
             instruction->nr_srcs ==
                1u + instruction->texture_bindless + instruction->sampler_bindless)
            continue;
         if (source >= instruction->nr_srcs ||
             instruction->src[source] >= program->value_count)
            goto invalid;

         const uint32_t value = instruction->src[source++];
         if (program->max_phys[value] == AGX_APPLE9_PHYS_INVALID ||
             constraint->max_index < program->max_phys[value])
            program->max_phys[value] = constraint->max_index;
      }
      /* Register table indices follow the encoding's operands and reach
       * the complete GPR file, independently of the coordinate tuple. */
      if (instruction->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
         const unsigned table_sources =
            instruction->texture_bindless + instruction->sampler_bindless;
         for (unsigned t = 0; t < table_sources; ++t) {
            if (source >= instruction->nr_srcs ||
                instruction->src[source] >= program->value_count)
               goto invalid;
            ++source;
         }
      }
      if (source != instruction->nr_srcs)
         goto invalid;
   }

   return true;

invalid:
   if (reason != NULL)
      *reason = "Apple9 VIR has an invalid source register-class contract";
   return false;
}

bool
agx_apple9_prepare_publications(struct agx_apple9_vir_program *program,
                                const char **reason)
{
   free(program->publication);
   free(program->phys);
   program->phys = NULL;
   program->phys_capacity = 0;
   program->publication_count = 0;
   unsigned vcap = MAX2(program->value_count, 1u);
   program->publication = calloc(vcap, sizeof(bool));
   program->publication_capacity = vcap;
   if (!program->publication) {
      program->publication_capacity = 0;
      program->oom = true;
      if (reason)
         *reason = "out of memory allocating Apple9 publications";
      return false;
   }
   if (!agx_apple9_analyze_uses(program)) {
      if (program->oom && reason)
         *reason = "out of memory analyzing Apple9 VIR uses";
      return false;
   }

   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (agx_apple9_vir_publishes(ins) && ins->dest < program->value_count) {
         unsigned limit = MIN2(ins->dest_components, program->value_count - ins->dest);
         for (unsigned c = 0; c < limit; ++c)
            program->publication[ins->dest + c] = true;
      }
   }
   return agx_apple9_validate_value_files(program, reason) &&
          apple9_propagate_source_register_classes(program, reason);
}

bool
agx_apple9_allocate_publications(struct agx_apple9_vir_program *program,
                                 const char **reason)
{
   /* Do not deduplicate texture PUBLICATION_TUPLEs across samples: Apple9
    * TEXTURE_SAMPLE consumes its p0..pN coordinate publication on read, so a
    * second sample reading the same published tuple observes zeroed coords. */
   if (!agx_apple9_prepare_publications(program, reason))
      return false;

   unsigned vcap = MAX2(program->value_count, 1u);
   program->phys = malloc(vcap);
   program->phys_capacity = vcap;
   if (!program->phys) {
      program->phys_capacity = 0;
      program->oom = true;
      if (reason)
         *reason = "out of memory allocating Apple9 publications";
      return false;
   }

   unsigned nr_pubs = 0;
   unsigned nr_tex = 0;
   unsigned instr_pos = 0;
   agx_apple9_foreach_instr_global(program, _b, ins) {
      ins->index = instr_pos++;
      if (agx_apple9_vir_publishes(ins))
         ++nr_pubs;
      else if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE)
         ++nr_tex;
   }

   if (nr_pubs == 0) {
      memset(program->phys, AGX_APPLE9_PHYS_INVALID, program->value_count);
      program->publication_count = 0;
      return true;
   }

   struct apple9_pub_tex {
      struct agx_apple9_vir_instr *ins;
      struct agx_apple9_vir_instr *handoff_ins;
      bool borrows_pub;
   };
   struct apple9_pub_rec {
      struct agx_apple9_vir_instr *ins;
      struct agx_apple9_vir_instr *last_direct_consumer;
      struct agx_apple9_block *last_live_out_block;
      unsigned tex_start;
      unsigned tex_end;
      bool escapes;
   };

   struct apple9_pub_rec *pubs = calloc(nr_pubs, sizeof(*pubs));
   struct apple9_pub_tex *tex = nr_tex ? calloc(nr_tex, sizeof(*tex)) : NULL;
   unsigned *pos_to_tex =
      nr_tex ? malloc(MAX2(program->instruction_count, 1u) * sizeof(*pos_to_tex))
             : NULL;
   struct util_dynarray tex_consumers = UTIL_DYNARRAY_INIT;
   bool ok = pubs && (!nr_tex || (tex && pos_to_tex));
   if (!ok) {
      free(pubs);
      free(tex);
      free(pos_to_tex);
      program->oom = true;
      if (reason)
         *reason = "out of memory allocating Apple9 publications";
      return false;
   }

   if (nr_tex) {
      memset(pos_to_tex, 0xff,
             MAX2(program->instruction_count, 1u) * sizeof(*pos_to_tex));
      unsigned ti = 0;
      agx_apple9_foreach_instr_global(program, _b, ins) {
         if (ins->op != AGX_APPLE9_VIR_TEXTURE_SAMPLE)
            continue;
         pos_to_tex[ins->index] = ti;
         tex[ti].ins = ins;
         tex[ti].handoff_ins = apple9_texture_handoff(program, ins);
         bool borrows = false;
         for (unsigned s = 0; s < ins->nr_srcs; ++s)
            borrows |= program->publication[ins->src[s]];
         tex[ti].borrows_pub = borrows;
         ++ti;
      }
   }

   /* Precompute cross-block live_out end blocks for all publications in one
    * linear pass over blocks instead of scanning all blocks per publication. */
   bool any_live_out = false;
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      if (b->live_out) {
         any_live_out = true;
         break;
      }
   }
   struct agx_apple9_block **pub_live_out_blk = NULL;
   if (any_live_out && program->value_count > 0) {
      unsigned vwords = BITSET_WORDS(program->value_count);
      BITSET_WORD *pub_mask = calloc(vwords, sizeof(BITSET_WORD));
      unsigned *nz_words = malloc(MIN2(nr_pubs, vwords) * sizeof(*nz_words));
      pub_live_out_blk =
         calloc(program->value_count, sizeof(*pub_live_out_blk));
      if (!pub_mask || !nz_words || !pub_live_out_blk) {
         free(pub_mask);
         free(nz_words);
         free(pub_live_out_blk);
         free(pubs);
         free(tex);
         free(pos_to_tex);
         util_dynarray_fini(&tex_consumers);
         program->oom = true;
         if (reason)
            *reason = "out of memory allocating Apple9 publications";
         return false;
      }
      unsigned nr_nz = 0;
      agx_apple9_foreach_instr_global(program, _b, ins) {
         if ((ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE ||
              ins->encoding == AGX_APPLE9_ENC_LOGIC_EXPORT) &&
             ins->dest < program->value_count) {
            unsigned w = BITSET_BITWORD(ins->dest);
            if (!pub_mask[w])
               nz_words[nr_nz++] = w;
            BITSET_SET(pub_mask, ins->dest);
         }
      }
      for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
         if (list_is_empty(&b->instructions) || !b->live_out)
            continue;
         for (unsigned wi = 0; wi < nr_nz; ++wi) {
            unsigned w = nz_words[wi];
            if (w >= b->live_words)
               continue;
            BITSET_WORD bits = b->live_out[w] & pub_mask[w];
            while (bits) {
               unsigned bit = u_bit_scan(&bits);
               unsigned v = w * BITSET_WORDBITS + bit;
               if (v < program->value_count)
                  pub_live_out_blk[v] = b;
            }
         }
      }
      free(pub_mask);
      free(nz_words);
   }

   unsigned pi = 0;
   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (!agx_apple9_vir_publishes(ins))
         continue;
      struct apple9_pub_rec *rec = &pubs[pi++];
      rec->ins = ins;
      rec->tex_start = util_dynarray_num_elements(&tex_consumers, unsigned);
      if (ins->op != AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
          ins->encoding != AGX_APPLE9_ENC_LOGIC_EXPORT) {
         rec->escapes = true;
         rec->tex_end = rec->tex_start;
         continue;
      }
      unsigned last_direct_pos = 0;
      for (unsigned c = 0; c < ins->dest_components && !rec->escapes; ++c) {
         for (const struct agx_apple9_use *use =
                 agx_apple9_uses(program, ins->dest + c);
              use; use = use->next) {
            struct agx_apple9_vir_instr *sample = use->instruction;
            unsigned position = sample->index;
            if (sample->op == AGX_APPLE9_VIR_COVERAGE ||
                sample->op == AGX_APPLE9_VIR_DEPTH_STORE ||
                sample->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE ||
                sample->op == AGX_APPLE9_VIR_IMAGE_STORE) {
               if (!rec->last_direct_consumer || position > last_direct_pos) {
                  rec->last_direct_consumer = sample;
                  last_direct_pos = position;
               }
               continue;
            }
            if (sample->op != AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
               rec->escapes = true;
               break;
            }
            unsigned ti = pos_to_tex[position];
            assert(ti < nr_tex);
            unsigned *slot = util_dynarray_grow(&tex_consumers, unsigned, 1);
            if (!slot) {
               free(pos_to_tex);
               free(pub_live_out_blk);
               free(pubs);
               free(tex);
               util_dynarray_fini(&tex_consumers);
               program->oom = true;
               if (reason)
                  *reason = "out of memory allocating Apple9 publications";
               return false;
            }
            *slot = ti;
         }
      }
      rec->tex_end = util_dynarray_num_elements(&tex_consumers, unsigned);
      if (!rec->escapes && pub_live_out_blk && ins->dest < program->value_count)
         rec->last_live_out_block = pub_live_out_blk[ins->dest];
   }
   free(pos_to_tex);
   free(pub_live_out_blk);

   const unsigned *tex_cons_arr = util_dynarray_begin(&tex_consumers);
   bool did_retry = false;

retry:
   agx_apple9_vir_number_instructions(program);
   if (program->value_count > program->publication_capacity) {
      unsigned new_cap = MAX2(program->value_count,
                              program->publication_capacity * 2u);
      bool *new_pub = realloc(program->publication, new_cap * sizeof(bool));
      uint8_t *new_phys = realloc(program->phys, new_cap);
      if (!new_pub || !new_phys) {
         if (new_pub)
            program->publication = new_pub;
         if (new_phys)
            program->phys = new_phys;
         free(pubs);
         free(tex);
         util_dynarray_fini(&tex_consumers);
         program->oom = true;
         if (reason)
            *reason = "out of memory allocating Apple9 publications";
         return false;
      }
      memset(new_pub + program->publication_capacity, 0,
             (new_cap - program->publication_capacity) * sizeof(bool));
      program->publication = new_pub;
      program->phys = new_phys;
      program->publication_capacity = program->phys_capacity = new_cap;
   }
   memset(program->phys, AGX_APPLE9_PHYS_INVALID, program->value_count);
   program->publication_count = 0;

   unsigned end[AGX_APPLE9_PUBLICATION_COUNT] = {0};
   bool used[AGX_APPLE9_PUBLICATION_COUNT] = {false};
   for (unsigned p = 0; p < nr_pubs; ++p) {
      const struct apple9_pub_rec *rec = &pubs[p];
      struct agx_apple9_vir_instr *ins = rec->ins;
      unsigned i = ins->index;
      unsigned width = ins->dest_components;
      unsigned bound = agx_apple9_publication_bound(ins);
      unsigned align = MAX2(agx_apple9_encoding_info(ins->encoding)
                              ->operands[0].alignment_halves / 2, 1);
      /* Rotate texture and image-write publication tuples LRU across the
       * compact tier first (cr0..cr31 for texture coords so non-bindless
       * samples stay 14B; cr0..cr63 for mov4 tuples) before spilling into
       * cr32..cr63 (20B tex) or cr64..cr255 (10B LOGIC_EXPORT). */
      bool rotate = ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
                    ins->encoding != AGX_APPLE9_ENC_PUBLICATION_PAIR;
      unsigned compact_bound = bound;
      if (rotate) {
         switch (ins->encoding) {
         case AGX_APPLE9_ENC_LOGIC_EXPORT:
         case AGX_APPLE9_ENC_TEXTURE_COORDS:
         case AGX_APPLE9_ENC_TEXTURE_COORDS_MOV:
         case AGX_APPLE9_ENC_TEXTURE_LOD_PARAMS:
         case AGX_APPLE9_ENC_TEXTURE_VOLUME_PARAMS:
         case AGX_APPLE9_ENC_TEXTURE_GRAD_PARAMS:
         case AGX_APPLE9_ENC_TEXTURE_GRAD_ARRAY_PARAMS:
         case AGX_APPLE9_ENC_TEXTURE_GRAD_VOLUME_PARAMS:
         case AGX_APPLE9_ENC_TEXTURE_GRAD_VOLUME_MIN_LOD_PARAMS:
            compact_bound = MIN2(bound, 32u);
            break;
         default:
            compact_bound = MIN2(bound, 64u);
            break;
         }
      }
      const unsigned tiers[3] = { compact_bound, MIN2(bound, 64u), bound };
      unsigned slot = bound;
      for (unsigned t = 0; t < 3 && slot + width > bound; ++t) {
         unsigned tbound = tiers[t];
         if (t > 0 && tbound <= tiers[t - 1])
            continue;
         unsigned best_end = UINT_MAX;
         for (unsigned cand = 0; cand + width <= tbound; cand += align) {
            bool available = true;
            bool cand_used = false;
            unsigned cand_end = 0;
            for (unsigned c = 0; c < width; ++c) {
               unsigned max = program->max_phys[ins->dest + c];
               available &= (!used[cand + c] || end[cand + c] < i) &&
                  (max == AGX_APPLE9_PHYS_INVALID || cand + c <= max);
               if (used[cand + c]) {
                  cand_used = true;
                  cand_end = MAX2(cand_end, end[cand + c]);
               }
            }
            if (!available)
               continue;
            if (!rotate || !cand_used) {
               slot = cand;
               break;
            }
            if (cand_end < best_end) {
               slot = cand;
               best_end = cand_end;
            }
         }
      }
      if (slot + width > bound) {
         /* A texture borrows its parameter publication until its result
          * handoff. Under pressure, materialize the oldest outstanding result
          * right before the conflicting publication (or at the logical end of
          * the producer's block across blocks) so all preceding textures
          * overlap in flight before waiting, then retry with the shortened
          * lifetime. Each repair completes one previously pending result, so
          * retries terminate even when the pressure cannot be relieved. */
         unsigned victim_ti = UINT_MAX;
         for (unsigned ti = 0; ti < nr_tex; ++ti) {
            if (!tex[ti].borrows_pub)
               continue;
            unsigned t = tex[ti].ins->index;
            if (t >= i)
               break;
            unsigned h = tex[ti].handoff_ins ? tex[ti].handoff_ins->index : UINT_MAX;
            if (h < i)
               continue;
            victim_ti = ti;
            break;
         }
         if (victim_ti != UINT_MAX) {
            struct agx_apple9_vir_instr *victim = tex[victim_ti].ins;
            struct agx_apple9_block *victim_blk = agx_apple9_instr_block(victim);
            struct agx_apple9_vir_instr *insert_before =
               agx_apple9_instr_next_global(victim);
            while (insert_before && insert_before != ins &&
                   agx_apple9_instr_block(insert_before) == victim_blk &&
                   insert_before->op != AGX_APPLE9_VIR_COVERAGE &&
                   !agx_apple9_vir_is_control_side_effect(insert_before->op))
               insert_before = agx_apple9_instr_next_global(insert_before);
            struct agx_apple9_vir_instr *handoff =
               agx_apple9_materialize_pending_result_before(
                  program, victim, insert_before, reason);
            if (!handoff) {
               free(pubs);
               free(tex);
               util_dynarray_fini(&tex_consumers);
               return false;
            }
            /* One result read completes the entire tuple. Keep that handoff
             * even if its scalar result is dead; ordinary identity copies
             * for the other components can coalesce through shared SSA. */
            handoff->publication_handoff = true;
            tex[victim_ti].handoff_ins = handoff;
            did_retry = true;
            goto retry;
         }
         *reason = "Apple9 allocator exhausted export publication slots";
         free(pubs);
         free(tex);
         util_dynarray_fini(&tex_consumers);
         return false;
      }

      unsigned last;
      if (rec->escapes) {
         last = program->instruction_count;
      } else {
         last = i;
         if (rec->last_direct_consumer)
            last = MAX2(last, rec->last_direct_consumer->index);
         for (unsigned tc = rec->tex_start; tc < rec->tex_end; ++tc) {
            unsigned ti = tex_cons_arr[tc];
            unsigned h = tex[ti].handoff_ins ? tex[ti].handoff_ins->index
                                             : program->instruction_count;
            last = MAX2(last, h);
         }
         if (rec->last_live_out_block) {
            const struct agx_apple9_vir_instr *last_ins =
               agx_apple9_block_last_instr(rec->last_live_out_block);
            if (last_ins)
               last = MAX2(last, last_ins->index);
         }
      }

      for (unsigned c = 0; c < width; ++c) {
         program->phys[ins->dest + c] = slot + c;
         used[slot + c] = true;
         end[slot + c] = last;
      }
      program->publication_count = MAX2(program->publication_count, slot + width);
   }

   free(pubs);
   free(tex);
   util_dynarray_fini(&tex_consumers);

   if (did_retry && !apple9_propagate_source_register_classes(program, reason))
      return false;

   return true;
}

bool
agx_apple9_vir_is_pending_load(const struct agx_apple9_vir_instr *ins)
{
   if (ins->op == AGX_APPLE9_VIR_GET_SR)
      return ins->encoding == AGX_APPLE9_ENC_GET_SR_EXTENDED ||
             (ins->encoding == AGX_APPLE9_ENC_GET_SR &&
              ins->producer_scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE);
   return ins->op == AGX_APPLE9_VIR_PRIVATE_LOAD ||
          ins->op == AGX_APPLE9_VIR_SPILL_LOAD ||
          ins->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
          ins->op == AGX_APPLE9_VIR_SHARED_LOAD ||
          ins->op == AGX_APPLE9_VIR_SHARED_ATOMIC ||
          ins->op == AGX_APPLE9_VIR_TILE_LOAD ||
          ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE ||
          ins->op == AGX_APPLE9_VIR_ITER_FLAT;
}

/* A SAVE has no register result. Prefer folding its completion into the next
 * instruction that can wait, but do not carry scratch writes across a mask or
 * block boundary. A boundary with no such instruction gets a 2-byte standalone
 * WAIT (avoiding allocating a dummy GPR and emitting IMM+IOR). */
bool
agx_apple9_materialize_spill_completion(struct agx_apple9_vir_program *program,
                                   struct agx_apple9_vir_instr *store)
{
   uint32_t mask = 0;
   if (store->producer_scoreboard_slot >= AGX_APPLE9_SCOREBOARD_SLOT_1 &&
       store->producer_scoreboard_slot <= AGX_APPLE9_SCOREBOARD_SLOT_6)
      mask = BITFIELD_BIT(store->producer_scoreboard_slot - 1);
   struct agx_apple9_vir_instr *wait =
      a9_emit_raw(program, AGX_APPLE9_VIR_WAIT, AGX_APPLE9_ENC_WAIT, 0, NULL, 0,
                  mask);
   if (!wait)
      return false;
   agx_apple9_vir_move_after(program, wait, store);
   store->completion_consumer = wait;
   return true;
}

struct agx_apple9_vir_instr *
agx_apple9_materialize_pending_result_before(
   struct agx_apple9_vir_program *program,
   struct agx_apple9_vir_instr *producer,
   struct agx_apple9_vir_instr *insert_before, const char **reason)
{
   if (producer->op == AGX_APPLE9_VIR_SPILL_STORE) {
      if (!agx_apple9_materialize_spill_completion(program, producer))
         return NULL;
      return producer->completion_consumer;
   }
   const bool atomic = producer->op == AGX_APPLE9_VIR_DEVICE_ATOMIC;
   if (!agx_apple9_vir_is_pending_load(producer) &&
       !(atomic && !producer->atomic_discard)) {
      if (reason != NULL)
         *reason =
            "Apple9 scoreboard materialization requires a pending producer";
      return NULL;
   }

   const uint32_t pending = producer->dest;
   const unsigned components = agx_apple9_vir_dest_components(producer);
   struct agx_apple9_vir_instr *prev_earliest = producer;
   if (atomic) {
      struct agx_apple9_vir_instr *pub = agx_apple9_instr_next_global(producer);
      if (!pub || pub->op != AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
         if (reason != NULL)
            *reason = "Apple9 atomic publication record is not adjacent";
         return NULL;
      }
      prev_earliest = pub;
   }
   struct agx_apple9_vir_instr *earliest =
      agx_apple9_instr_next_global(prev_earliest);
   if (insert_before != NULL && insert_before != earliest) {
      struct agx_apple9_block *pblk = agx_apple9_instr_block(prev_earliest);
      struct agx_apple9_block *iblk = agx_apple9_instr_block(insert_before);
      bool invalid_order = iblk->index < pblk->index;
      if (!invalid_order && iblk == pblk) {
         for (struct agx_apple9_vir_instr *k = prev_earliest; k;
              k = agx_apple9_instr_prev(k)) {
            if (k == insert_before) {
               invalid_order = true;
               break;
            }
         }
      }
      if (invalid_order) {
         if (reason != NULL)
            *reason = "Apple9 pending-result materialization is out of order";
         return NULL;
      }
   }

   if (components == 0 || components > 5) {
      if (reason != NULL)
         *reason =
            "Apple9 pending-result materialization has invalid component count";
      return NULL;
   }
   /* Resolve the insertion anchor before emitting the copies: if
    * program->current_block is still the producer's block, emitting first
    * would make the new copy the immediate predecessor of insert_before. */
   struct agx_apple9_vir_instr *attach_after = NULL;
   if (insert_before == earliest) {
      attach_after = prev_earliest;
   } else if (insert_before != NULL) {
      struct agx_apple9_vir_instr *prev =
         agx_apple9_instr_prev_global(insert_before);
      if (prev &&
          agx_apple9_instr_block(insert_before) != agx_apple9_instr_block(prev) &&
          agx_apple9_instr_block(prev) == agx_apple9_instr_block(producer) &&
          !agx_apple9_vir_is_control_side_effect(prev->op))
         attach_after = prev;
   }

   uint32_t materialized[5];
   struct agx_apple9_vir_instr *materialize_instructions[5] = {NULL};
   /* Consume the pending result through the general integer-logic form.
    *
    * The old umin(x, x) bridge was functionally correct, but its compact
    * destination is limited to r0-r15.  Under genuine scoreboard pressure
    * those registers can all remain live while r16-r95 are available, which
    * made materialization itself an artificial allocator bottleneck.  The
    * hardware-validated extended IOR form consumes the same pending slot,
    * implements the identical x | x bit-copy, and has a general destination.
    */
   for (unsigned c = 0; c < components; ++c) {
      uint32_t sources[] = {pending + c, pending + c};
      materialize_instructions[c] =
         a9_emit_raw(program, AGX_APPLE9_VIR_IOR, AGX_APPLE9_ENC_LOGIC_EXTENDED,
                     1, sources, 2, 0);
      if (!materialize_instructions[c]) {
         if (reason != NULL)
            *reason = "out of memory materializing an Apple9 pending result";
         return NULL;
      }
      materialized[c] = materialize_instructions[c]->dest;
      /* Reload handoffs are part of the reload itself. Spilling them would
       * recreate the same pending reload and handoff indefinitely. */
   }

   materialize_instructions[0]->scoreboard_materialize = true;

   if (attach_after) {
      /* A return handoff belongs to its producer's block, even when the next
       * instruction starts a successor or loop header. Backedges and other
       * predecessors must not execute it. */
      for (unsigned c = 0; c < components; ++c) {
         agx_apple9_vir_move_after(program, materialize_instructions[c],
                                   attach_after);
         attach_after = materialize_instructions[c];
      }
   } else if (insert_before != NULL) {
      for (unsigned c = 0; c < components; ++c)
         agx_apple9_vir_move_before(program, materialize_instructions[c],
                                    insert_before);
   } else if (program->last_block) {
      for (unsigned c = 0; c < components; ++c)
         agx_apple9_vir_move_to_block_end(program, materialize_instructions[c],
                                          program->last_block);
   }

   agx_apple9_invalidate_uses(program);
   for (struct agx_apple9_vir_instr *instruction =
           agx_apple9_instr_next_global(materialize_instructions[components - 1]);
        instruction; instruction = agx_apple9_instr_next_global(instruction)) {
      if (instruction->op == AGX_APPLE9_VIR_SPLIT &&
          instruction->nr_srcs == 1 && instruction->src[0] == pending &&
          components > 1)
         continue;
      const unsigned nr_srcs = agx_apple9_vir_nr_srcs(instruction);
      for (unsigned s = 0; s < nr_srcs; ++s) {
         uint32_t *slot = agx_apple9_vir_src_ptr(instruction, s);
         if (*slot == AGX_APPLE9_VREG_INVALID)
            continue;
         uint32_t off = *slot - pending;
         if (off < components)
            *slot = materialized[off];
      }
   }
   for (unsigned c = 0; c < components; ++c) {
      if (program->output == pending + c)
         program->output = materialized[c];
   }
   for (unsigned i = 0; i < program->live_out_count; ++i) {
      for (unsigned c = 0; c < components; ++c) {
         if (program->live_out[i] == pending + c)
            program->live_out[i] = materialized[c];
      }
   }

   return materialize_instructions[0];
}

static void
packed_init(struct agx_apple9_packed_instruction *packed, const uint8_t *bytes,
            unsigned length)
{
   assert(length <= sizeof(packed->bytes));
   memset(packed, 0, sizeof(*packed));
   memcpy(packed->bytes, bytes, length);
   packed->length = length;
}

static void
pack_scattered_dst(uint8_t *bytes, unsigned dst, unsigned hi_bit)
{
   set_bits(bytes, 4, 4, dst & 0xf);
   set_bits(bytes, 22, 2, (dst >> 4) & 3);
   set_bits(bytes, hi_bit, 1, (dst >> 6) & 1);
}

#include "agx_apple9_pack.h"

bool
agx_apple9_pack_local_store(unsigned data, unsigned root, unsigned index,
                            unsigned bits,
                            enum agx_apple9_local_index_kind index_kind,
                            unsigned offset_B, bool retain_data,
                            bool release_index,
                            struct agx_apple9_packed_instruction *packed)
{
   if (!packed || data >= AGX_APPLE9_GPR_COUNT || root >= 64 ||
       index >= AGX_APPLE9_GPR_COUNT ||
       (bits != 8 && bits != 16 && bits != 32) ||
       (index_kind != AGX_APPLE9_LOCAL_INDEX_NONE &&
        index_kind != AGX_APPLE9_LOCAL_INDEX_GPR) ||
       (index_kind == AGX_APPLE9_LOCAL_INDEX_NONE &&
        (index || release_index)) ||
       offset_B >= 8192)
      return false;

   /* Byte 9 bit 1 (0x02) matches SHARED_STORE and already retains the data
    * register; setting bit 0 (0x01) corrupts native mesh local_store on T8132. */
   (void)retain_data;
   a9_pack_local_store(packed, data, root, index, release_index,
                       bits == 8 ? 0x84 : bits == 16 ? 0x04 : 0x44,
                       offset_B, bits == 32 ? 0x30 : bits == 16 ? 0x20 : 0x10,
                       index_kind == AGX_APPLE9_LOCAL_INDEX_GPR ? 0x02 : 0);
   return true;
}

bool
agx_apple9_pack_get_sr_ex(unsigned dst, uint8_t selector, uint8_t datapath,
                          enum agx_apple9_scoreboard_slot slot, bool extended,
                          struct agx_apple9_packed_instruction *packed)
{
   unsigned s = slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE
                   ? AGX_APPLE9_SCOREBOARD_SLOT_1
                   : slot;
   if (s < AGX_APPLE9_SCOREBOARD_SLOT_1 || s > AGX_APPLE9_SCOREBOARD_SLOT_6)
      return false;
   if (!extended) {
      if (dst >= 64 || (datapath & 0xc0))
         return false;
      a9_pack_get_sr4(packed, dst, selector, datapath, s - 1);
      return true;
   }
   if (dst >= AGX_APPLE9_GPR_COUNT || (datapath & 0xc1))
      return false;
   a9_pack_get_sr8(packed, dst, selector, datapath >> 1, s - 1);
   return true;
}

static bool
apple9_alu_sources(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                  unsigned arity, uint32_t *values, uint8_t *live);

static void
pack_integer_source(uint8_t *bytes, unsigned source, bool uniform, bool live,
                    unsigned value_bit, unsigned discard_bit, unsigned file_bit);

static bool
pack_unary_linear_alu(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                      struct agx_apple9_packed_instruction *packed)
{
   const struct agx_apple9_vir_opcode_info *info = &agx_apple9_vir_opcodes[I->op];
   const unsigned dst = phys[I->dest];
   uint32_t source[1];
   uint8_t live;
   if (I->alu_src_immediate_mask || !apple9_alu_sources(I, phys, 1, source, &live) ||
       dst >= AGX_APPLE9_GPR_COUNT || I->encoding != info->fixed_encoding)
      return false;
   uint8_t bytes[10];
   unsigned len = 8, disc_bit = 53, file_bit = 61;
   if (info->family == AGX_APPLE9_VIR_FAMILY_I2F) {
      const struct agx_apple9_i2f_desc *d = &agx_apple9_i2f_table[info->family_index];
      a9_encode_i2f(bytes, dst, source[0], d->b6_type_bits >> 2, !(live & 1u), d->b7);
   } else if (info->family == AGX_APPLE9_VIR_FAMILY_F2I) {
      const struct agx_apple9_f2i_desc *d = &agx_apple9_f2i_table[info->family_index];
      a9_encode_f2i(bytes, dst, source[0], live & 1u, d->wide, !(live & 1u), d->b7, d->b8);
      len = 10; file_bit = 59;
   } else {
      if (I->immediate)
         return false;
      const struct agx_apple9_bit_unary_desc *d = &agx_apple9_bit_unary_table[info->family_index];
      a9_encode_bit_unary(bytes, d->b0, d->b1, dst, source[0], live & 1u, !(live & 1u));
      if (I->alu_src_uniform_mask && d->uniform_alt_fmt) {
         bytes[4] = 0x03;
         bytes[6] = 0xcc;
      }
      disc_bit = 52; file_bit = 58;
   }
   if (I->alu_src_uniform_mask)
      pack_integer_source(bytes, source[0], true, false, 42, disc_bit, file_bit);
   packed_init(packed, bytes, len);
   return true;
}

static bool
pack_fspecial(const struct agx_apple9_vir_instr *instruction, const uint8_t *phys,
              struct agx_apple9_packed_instruction *packed)
{
   const struct agx_apple9_vir_opcode_info *info =
      &agx_apple9_vir_opcodes[instruction->op];
   const struct agx_apple9_fspecial_desc *desc =
      &agx_apple9_fspecial_table[info->family_index];
   const unsigned dst = phys[instruction->dest];
   bool uniform_form = instruction->encoding == AGX_APPLE9_ENC_FLOAT_SPECIAL_UNIFORM;
   bool half = instruction->encoding == AGX_APPLE9_ENC_HALF_SPECIAL;
   uint32_t source[1];
   uint8_t live;
   if ((uniform_form && !agx_apple9_supports_special_uniform(instruction->op)) ||
       instruction->alu_src_immediate_mask ||
       !apple9_alu_sources(instruction, phys, 1, source, &live) ||
       half != desc->is_half_op ||
       (!half && !uniform_form && instruction->encoding != AGX_APPLE9_ENC_FLOAT_SPECIAL) ||
       dst >= AGX_APPLE9_GPR_COUNT ||
       ((instruction->src_abs_mask | instruction->src_neg_mask) & ~1u) ||
       (instruction->immediate != 0x02 && instruction->immediate != 0x03))
      return false;

   bool reciprocal = desc->reciprocal, wide_factor = desc->wide_factor;
   unsigned precision = half
      ? (reciprocal ? (wide_factor ? 0x44 : 0x46) : (wide_factor ? 0x40 : 0x60))
      : desc->precision;
   unsigned rounding = desc->rounding | (half && reciprocal && !wide_factor ? 0x10 : 0);
   unsigned b6 = reciprocal ? ((live & 1u) ? 0x00 : 0x10)
                            : ((live & 1u)
                                  ? (half ? (wide_factor ? 0x8a : 0x8c) : 0x90)
                                  : (half ? (wide_factor ? 0xaa : 0xac) : 0xb0));
   uint8_t bytes[10];
   a9_encode_fspecial(bytes, desc->family, desc->function, dst,
                      instruction->immediate, source[0], b6 >> 1,
                      precision, rounding);
   if (instruction->alu_src_uniform_mask)
      pack_integer_source(bytes, source[0], true, false, 42, 53, 62);
   if (instruction->saturate)
      set_bits(bytes, reciprocal ? 65 : 58, 1, 1);
   set_bits(bytes, reciprocal ? 70 : 63, 1, instruction->src_abs_mask);
   set_bits(bytes, reciprocal ? 71 : 64, 1, instruction->src_neg_mask);
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_shift(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
           struct agx_apple9_packed_instruction *packed)
{
   bool arithmetic = I->op == AGX_APPLE9_VIR_ISHR;
   bool variable = I->encoding == AGX_APPLE9_ENC_SHIFT_ARITH_REGISTER ||
                   I->encoding == AGX_APPLE9_ENC_SHIFT_LOGICAL_REGISTER;
   uint32_t source[2];
   uint8_t live;
   if (I->alu_src_immediate_mask ||
       !apple9_alu_sources(I, phys, variable ? 2 : 1, source, &live))
      return false;
   enum agx_apple9_encoding encoding = arithmetic
      ? (variable ? AGX_APPLE9_ENC_SHIFT_ARITH_REGISTER : AGX_APPLE9_ENC_SHIFT_EXTENDED)
      : (variable ? AGX_APPLE9_ENC_SHIFT_LOGICAL_REGISTER : AGX_APPLE9_ENC_SHIFT_LOGICAL_IMMEDIATE);
   unsigned dst = phys[I->dest];
   if (I->encoding != encoding || dst >= AGX_APPLE9_GPR_COUNT ||
       (!arithmetic && I->op != AGX_APPLE9_VIR_USHR && I->op != AGX_APPLE9_VIR_ISHL) ||
       (variable ? I->immediate
                 : (I->immediate & ~(31u | (63u << AGX_APPLE9_SHIFT_WIDTH_SHIFT))) ||
                   ((I->immediate >> AGX_APPLE9_SHIFT_WIDTH_SHIFT) && arithmetic)))
      return false;

   uint8_t bytes[12];
   if (arithmetic)
      a9_encode_shift_arith(bytes, dst, source[0], !variable,
                            !(live & 1u), variable && !(live & 2u), variable);
   else
      a9_encode_shift_log(bytes, I->op != AGX_APPLE9_VIR_ISHL, dst, source[0],
                          !(live & 1u), variable && !(live & 2u), variable,
                          variable ? 0 : (I->immediate >> AGX_APPLE9_SHIFT_WIDTH_SHIFT));
   if (variable)
      set_bits(bytes, 51, 7, source[1] & 127);
   else
      set_bits(bytes, 50, 5, I->immediate & 31);
   for (unsigned s = 0; s < (variable ? 2 : 1); ++s) {
      if (I->alu_src_uniform_mask & BITFIELD_BIT(s))
         pack_integer_source(bytes, source[s], true, false, s ? 51 : 42,
                             (arithmetic ? 62 : 72) + s,
                             (arithmetic ? 69 : 80) + 2 * s);
   }
   packed_init(packed, bytes, arithmetic ? 10 : 12);
   return true;
}

bool
agx_apple9_pack_mov_imm(unsigned dst, unsigned value,
                        struct agx_apple9_packed_instruction *packed)
{
   if (dst >= 16 || value > 0x7f)
      return false;
   a9_pack_mov_imm2(packed, dst, value);
   return true;
}

bool
agx_apple9_pack_mov_imm32(unsigned dst, uint32_t value,
                          struct agx_apple9_packed_instruction *packed)
{
   uint8_t bytes[8];
   if (!agx_apple9_encode_literal32(bytes, dst, value))
      return false;
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
apple9_pack_device_load_encoded(
   unsigned dst, unsigned index, unsigned binding, unsigned gprs,
   enum agx_apple9_device_load_index_kind index_kind, uint8_t flags,
   enum agx_apple9_scoreboard_slot incoming_slot,
   enum agx_apple9_scoreboard_slot producer_slot, uint8_t fmt, uint8_t tail,
   struct agx_apple9_packed_instruction *packed)
{
   if (gprs < 1 || gprs > 4 ||
       dst >= AGX_APPLE9_GPR_COUNT || dst > AGX_APPLE9_GPR_COUNT - gprs ||
       binding > UINT8_MAX ||
       (flags & ~AGX_APPLE9_DEVICE_LOAD_HAS_NEXT) ||
       !apple9_device_load_slot_valid(producer_slot))
      return false;

   uint8_t encoded_index;
   switch (index_kind) {
   case AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR:
      if (index >= AGX_APPLE9_GPR_COUNT)
         return false;
      encoded_index = index;
      break;
   case AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR:
      if (index >= AGX_APPLE9_GPR_COUNT)
         return false;
      encoded_index = 0x80 | index;
      break;
   case AGX_APPLE9_DEVICE_LOAD_INDEX_NONE:
      encoded_index = 0;
      break;
   default:
      return false;
   }

   uint8_t bytes[14];
   a9_encode_device_load(
      bytes, !!(flags & AGX_APPLE9_DEVICE_LOAD_HAS_NEXT), dst, binding,
      encoded_index, index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_NONE,
      fmt, producer_slot - AGX_APPLE9_SCOREBOARD_SLOT_1, tail);
   if (!apple9_pack_dependency(bytes, sizeof(bytes),
                               AGX_APPLE9_DEPENDENCY_MASK_12_17, incoming_slot))
      return false;
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

bool
agx_apple9_pack_device_load_scalar(
   unsigned dst, unsigned index, unsigned binding, unsigned bits,
   enum agx_apple9_device_load_index_kind index_kind, uint8_t flags,
   enum agx_apple9_scoreboard_slot incoming_slot,
   enum agx_apple9_scoreboard_slot producer_slot,
   struct agx_apple9_packed_instruction *packed)
{
   if (bits != 8 && bits != 16 && bits != 32)
      return false;

   static const uint8_t format[] = {0x21, 0x01, 0x11};
   static const uint8_t tail[] = {0x42, 0x44, 0x46};
   const unsigned size = bits == 8 ? 0 : bits == 16 ? 1 : 2;
   return apple9_pack_device_load_encoded(
      dst, index, binding, 1, index_kind, flags, incoming_slot, producer_slot,
      format[size], tail[size], packed);
}

bool
agx_apple9_pack_device_load_vector_u32(
   unsigned dst, unsigned index, unsigned binding, unsigned components,
   enum agx_apple9_device_load_index_kind index_kind, uint8_t flags,
   enum agx_apple9_scoreboard_slot incoming_slot,
   enum agx_apple9_scoreboard_slot producer_slot,
   struct agx_apple9_packed_instruction *packed)
{
   if (components < 1 || components > 4)
      return false;

   static const uint8_t width_fmt[] = {0x11, 0x19, 0x1d, 0x17};
   static const uint8_t width_tail[] = {0x46, 0x48, 0x40, 0x40};
   return apple9_pack_device_load_encoded(
      dst, index, binding, components, index_kind, flags, incoming_slot,
      producer_slot, width_fmt[components - 1], width_tail[components - 1],
      packed);
}

bool
agx_apple9_pack_device_load_vector_u16(
   unsigned dst, unsigned index, unsigned binding, unsigned components,
   enum agx_apple9_device_load_index_kind index_kind, uint8_t flags,
   enum agx_apple9_scoreboard_slot incoming_slot,
   enum agx_apple9_scoreboard_slot producer_slot,
   struct agx_apple9_packed_instruction *packed)
{
   if (components != 2 && components != 4)
      return false;

   return apple9_pack_device_load_encoded(
      dst, index, binding, components / 2, index_kind, flags, incoming_slot,
      producer_slot, components == 4 ? 0x07 : 0x09,
      components == 4 ? 0x48 : 0x46, packed);
}

bool
agx_apple9_pack_device_store_scalar(
   unsigned data, unsigned index, unsigned binding, unsigned bits,
   enum agx_apple9_scoreboard_slot scoreboard_slot, bool release_index,
   struct agx_apple9_packed_instruction *packed)
{
   if ((bits != 8 && bits != 16 && bits != 32) ||
       !agx_apple9_pack_device_store_vector_u32(
          data, index, binding, 1, scoreboard_slot, release_index, packed))
      return false;
   static const uint8_t cfg[3][3] = {
      {0x21, 0x90, 0x10}, /* 8-bit */
      {0x01, 0x10, 0x11}, /* 16-bit */
      {0x11, 0x90, 0x11}, /* 32-bit */
   };
   const unsigned sz = bits == 8 ? 0 : bits == 16 ? 1 : 2;
   packed->bytes[8] = cfg[sz][0];
   packed->bytes[11] = cfg[sz][1];
   packed->bytes[12] = cfg[sz][2];
   return true;
}

bool
agx_apple9_pack_device_store_vector_u32(
   unsigned data, unsigned index, unsigned binding, unsigned components,
   enum agx_apple9_scoreboard_slot scoreboard_slot, bool release_index,
   struct agx_apple9_packed_instruction *packed)
{
   if (components < 1 || components > 4 ||
       data >= AGX_APPLE9_GPR_COUNT ||
       data > AGX_APPLE9_GPR_COUNT - components ||
       index >= AGX_APPLE9_GPR_COUNT || binding > UINT8_MAX)
      return false;

   static const uint8_t width_token_bits[] = {0x00, 0x08, 0x0c, 0x06};
   static const uint8_t width_tail[] = {0x11, 0x12, 0x10, 0x10};
   uint8_t bytes[14];
   a9_encode_device_store_raw(bytes, data, binding, index, release_index,
                              0x11 | width_token_bits[components - 1],
                              width_tail[components - 1]);
   if (!apple9_pack_dependency(bytes, sizeof(bytes),
                               AGX_APPLE9_DEPENDENCY_MASK_12_17,
                               scoreboard_slot))
      return false;
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

bool
agx_apple9_pack_device_store_vector_u16(
   unsigned data, unsigned index, unsigned binding, unsigned components,
   enum agx_apple9_scoreboard_slot scoreboard_slot, bool release_index,
   struct agx_apple9_packed_instruction *packed)
{
   if (components != 2 && components != 4)
      return false;
   if (!agx_apple9_pack_device_store_vector_u32(
          data, index, binding, components / 2, scoreboard_slot, release_index,
          packed))
      return false;
   packed->bytes[8] = components == 4 ? 0x07 : 0x09;
   packed->bytes[11] = components == 4 ? 0x10 : 0x90;
   packed->bytes[12] = components == 4 ? 0x12 : 0x11;
   return true;
}

bool
agx_apple9_pack_device_atomic(
   unsigned index, unsigned data, unsigned binding, enum agx_apple9_atomic_op op,
   bool discard_result,
   enum agx_apple9_scoreboard_slot input_dependency,
   struct agx_apple9_packed_instruction *packed)
{
   const bool dependency_valid =
      input_dependency == AGX_APPLE9_SCOREBOARD_SLOT_NONE ||
      (input_dependency >= AGX_APPLE9_SCOREBOARD_SLOT_1 &&
       input_dependency <= AGX_APPLE9_SCOREBOARD_SLOT_6);
   if (index >= AGX_APPLE9_GPR_COUNT || data >= AGX_APPLE9_GPR_COUNT ||
       binding >= 128 || !agx_apple9_atomic_op_valid(op) || !dependency_valid)
      return false;

   const unsigned data_components =
      op == AGX_APPLE9_ATOMIC_CMPXCHG ? 2 : 1;
   if (data + data_components > AGX_APPLE9_GPR_COUNT)
      return false;

   uint8_t bytes[14];
   a9_encode_device_atomic_raw(bytes, binding, data, index, !discard_result, op);
   if (!apple9_pack_dependency(bytes, sizeof(bytes),
                               AGX_APPLE9_DEPENDENCY_MASK_12_17,
                               input_dependency))
      return false;
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
apple9_alu_sources(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                  unsigned arity, uint32_t *values, uint8_t *live);

/* Fixed integer sources use the GPR cache bit as uniform bit 7. The
 * descriptor's discard bit distinguishes a uniform from an immediate when
 * the register-file bit is clear; GPR lifetime remains independent. */
static void
pack_integer_source(uint8_t *bytes, unsigned source, bool uniform, bool live,
                    unsigned value_bit, unsigned discard_bit, unsigned file_bit)
{
   set_bits(bytes, value_bit, 7, source & 0x7f);
   set_bits(bytes, value_bit + 7, 1, uniform ? source >> 7 : live);
   set_bits(bytes, discard_bit, 1, uniform || !live);
   set_bits(bytes, file_bit, 1, !uniform);
}

/* An 8-bit literal starts one bit below the register field and covers its
 * bank bit. The register-file and discard bits are clear, as is a per-source
 * descriptor bit beside the lifetime fields. Only zero extension is defined:
 * Metal selects another operand form from 256 up and subtracts negative
 * addends. */
static void
pack_integer_immediate(uint8_t *bytes, uint32_t value, unsigned value_bit,
                       unsigned discard_bit, unsigned file_bit,
                       unsigned descriptor_bit)
{
   assert(value <= UINT8_MAX);
   set_bits(bytes, value_bit - 1, 8, value);
   set_bits(bytes, value_bit + 7, 1, 0);
   set_bits(bytes, discard_bit, 1, 0);
   set_bits(bytes, file_bit, 1, 0);
   set_bits(bytes, descriptor_bit, 1, 0);
}

/* Compare operand B literal (Metal's encodings of our own compares): the
 * uniform-index byte holds a minifloat, or 0x80 | integer bits 1..6. Bit 20
 * holds the float sign or integer bit 7; bit 4 of the condition byte holds
 * the fourth mantissa bit or integer bit 0. */
static bool
pack_compare_literal(uint8_t *bytes, const struct agx_apple9_vir_instr *I,
                     uint32_t value, unsigned condition_bit, unsigned file_bit)
{
   if (agx_apple9_compare_is_float(I)) {
      uint8_t encoded;
      bool low;
      if (!agx_apple9_encode_float_immediate_wide(value, &encoded, &low))
         return false;
      bytes[3] = encoded;
      set_bits(bytes, 20, 1, value >> 31);
      set_bits(bytes, condition_bit, 1, low);
   } else {
      if (value > UINT8_MAX)
         return false;
      bytes[3] = 0x80 | (((value >> 1) & 0x3f) << 1);
      set_bits(bytes, 20, 1, value >> 7);
      set_bits(bytes, condition_bit, 1, value & 1);
   }
   set_bits(bytes, file_bit, 1, 1);
   set_bits(bytes, file_bit + 1, 1, 0);
   return true;
}

/* A register operand read as a 16-bit half (Metal's encodings of our own
 * kernels): the register field holds a half-register index, so the bit
 * below the register number selects the high half; the per-source width bit
 * clears, and an integer sign-extension bit may be set. */
static bool
pack_half_source(uint8_t *bytes, const struct agx_apple9_vir_instr *I,
                 unsigned slot, unsigned hi_bit, unsigned width_bit,
                 unsigned sext_bit)
{
   const unsigned bit = BITFIELD_BIT(slot);
   if (!(I->src_half_mask & bit))
      return !((I->src_hi_mask | I->src_sext_mask) & bit);
   if ((I->alu_src_uniform_mask | I->alu_src_immediate_mask) & bit)
      return false;
   set_bits(bytes, hi_bit, 1, !!(I->src_hi_mask & bit));
   set_bits(bytes, width_bit, 1, 0);
   if (sext_bit != ~0u)
      set_bits(bytes, sext_bit, 1, !!(I->src_sext_mask & bit));
   return true;
}

/* Load and store share byte addressing but place the fields two bits apart. */
static bool
pack_memory_address(const struct agx_apple9_vir_instr *I,
                    struct agx_apple9_packed_instruction *packed)
{
   /* T8132 validates shifts through four. The larger-field probe failed,
    * so larger scales remain explicit ALU expressions. */
   if (I->memory_index_shift > 4)
      return false;
   unsigned base = I->op == AGX_APPLE9_VIR_DEVICE_LOAD ? 75 : 73;
   set_bits(packed->bytes, base + 2, 16, (uint16_t)I->memory_offset);
   set_bits(packed->bytes, base + 22, 3,
            I->memory_index_shift == 4 ? 0 : I->memory_index_shift + 1);
   return true;
}

static bool
pack_linear_int_srcs(uint8_t *bytes, const struct agx_apple9_vir_instr *I,
                     const uint32_t *source, uint8_t live, unsigned arity,
                     unsigned disc_base, unsigned file_base,
                     unsigned width_base, unsigned width_stride,
                     unsigned sext_base, unsigned sext_stride,
                     bool sext_only_s0, bool allow_half)
{
   for (unsigned s = 0; s < arity; ++s) {
      unsigned bit = BITFIELD_BIT(s);
      if (I->alu_src_immediate_mask & bit) {
         pack_integer_immediate(bytes, source[s], 42 + 9 * s, disc_base + s,
                                file_base + 2 * s, width_base + width_stride * s);
      } else {
         pack_integer_source(bytes, source[s], I->alu_src_uniform_mask & bit,
                             live & bit, 42 + 9 * s, disc_base + s,
                             file_base + 2 * s);
         if (!allow_half)
            continue;
         unsigned sext_bit = (sext_only_s0 && s > 0) ? ~0u : (sext_base + sext_stride * s);
         if (I->saturate && !(I->src_half_mask & bit)) {
            if (I->src_hi_mask & bit)
               return false;
            if ((I->src_sext_mask & bit) && sext_bit != ~0u)
               set_bits(bytes, sext_bit, 1, 1);
         } else if (!pack_half_source(bytes, I, s, 41 + 9 * s,
                                      width_base + width_stride * s, sext_bit)) {
            return false;
         }
      }
   }
   return true;
}

static bool
pack_iadd(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
          struct agx_apple9_packed_instruction *packed)
{
   uint32_t source[3];
   uint8_t live;
   if (I->encoding != AGX_APPLE9_ENC_INT_ADD_EXTENDED ||
       phys[I->dest] >= AGX_APPLE9_GPR_COUNT || I->immediate > 4 ||
       (I->src_half_mask & ~3u) ||
       (I->immediate && (I->saturate || (I->alu_src_immediate_mask & 2) || I->src_half_mask)) ||
       !apple9_alu_sources(I, phys, 2, source, &live))
      return false;
   uint8_t bytes[10] = {I->op == AGX_APPLE9_VIR_ISUB ? 0x1f : 0x9f, 0x01, 0x54,
                        0, 0x02, 0, 0, I->saturate ? 0xe8 : 0xa8, 0x17, 0x05};
   set_bits(bytes, 25, 7, phys[I->dest]);
   if (!pack_linear_int_srcs(bytes, I, source, live, 2, 65, 72, 61, 2, 73, 2, false, true))
      return false;
   if (I->immediate) {
      set_bits(bytes, 64, 1, 0);
      set_bits(bytes, 62, 1, I->immediate & 1);
      set_bits(bytes, 76, 1, (I->immediate >> 1) & 1);
   }
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_imad(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
          struct agx_apple9_packed_instruction *packed)
{
   uint32_t source[3];
   uint8_t live;
   if (I->encoding != AGX_APPLE9_ENC_INT_MAD_EXTENDED || I->immediate ||
       (I->alu_src_immediate_mask & 1) || (I->src_half_mask & ~7u) ||
       (I->src_sext_mask & ~1u) ||
       !apple9_alu_sources(I, phys, 3, source, &live))
      return false;
   uint8_t bytes[12] = {0x9f, 0, 0x54, 0, 0x02, 0, 0, 0, 0xd0, 0x2f, 0x2a, 0};
   set_bits(bytes, 25, 7, phys[I->dest]);
   if (!pack_linear_int_srcs(bytes, I, source, live, 3, 73, 81, 70, 1, 82, 0, true, true))
      return false;
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_mul_wide(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
              struct agx_apple9_packed_instruction *packed)
{
   uint32_t source[3];
   uint8_t live;
   unsigned dst = phys[I->dest];
   if (I->encoding != AGX_APPLE9_ENC_INT_MUL_WIDE || I->dest_components != 2 ||
       I->immediate > 1 || dst + 1 >= AGX_APPLE9_GPR_COUNT ||
       phys[I->dest + 1] != dst + 1 || (I->alu_src_immediate_mask & 1) ||
       (I->immediate && I->alu_src_immediate_mask) ||
       !apple9_alu_sources(I, phys, 2, source, &live))
      return false;
   uint8_t bytes[12] = {0x9f, 0, 0x54, 0, 0x02, 0, 0, 0,
                        0xe0, 0x26, I->immediate ? 0x1e : 0x0a, 0};
   set_bits(bytes, 25, 7, dst);
   pack_linear_int_srcs(bytes, I, source, live, 2, 73, 81, 70, 1, 0, 0, false, false);
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

/* Uniform index bits overlap GPR lifetime fields. Pack the selected file last. */
static void
pack_binary_uniforms(uint8_t *bytes, const struct agx_apple9_vir_instr *I,
                     const uint32_t source[3], bool half)
{
   for (unsigned s = 0; s < 2; ++s) {
      if (!(I->alu_src_uniform_mask & BITFIELD_BIT(s)))
         continue;
      set_bits(bytes, 8 + 16 * s, 1, !half);
      a9_scat2_uniform(bytes, s, source[s]);
   }
}

/* Compact 4-byte in-place FMA/HFMA (dst == one source, all GPRs < 64). */
static bool
try_pack_fma4(unsigned dst, unsigned s0, unsigned s1, unsigned s2,
              uint8_t live, bool is_half,
              struct agx_apple9_packed_instruction *packed,
              enum agx_apple9_dependency_layout *packed_layout)
{
   if (dst >= 64 || s0 >= 64 || s1 >= 64 || s2 >= 64)
      return false;
   unsigned fma_op = 0, src_a = 0, src_b = 0;
   bool live_a = false, live_b = false;
   if (dst == s2 && s0 != dst && s1 != dst) {
      fma_op = 2; src_a = s0; src_b = s1;
      live_a = !!(live & 1u); live_b = !!(live & 2u);
   } else if (dst == s1 && s0 != dst && s2 != dst) {
      fma_op = 3; src_a = s0; src_b = s2;
      live_a = !!(live & 1u); live_b = !!(live & 4u);
   } else if (dst == s0 && s1 != dst && s2 != dst) {
      fma_op = 3; src_a = s1; src_b = s2;
      live_a = !!(live & 2u); live_b = !!(live & 4u);
   } else {
      return false;
   }
   if (src_a == src_b)
      live_a = live_b = live_a || live_b;
   uint8_t compact_bytes[4];
   if (!agx_apple9_encode_fma4(compact_bytes, dst, src_a, src_b, fma_op,
                               is_half, false, false, false, true, live_a,
                               !live_a, live_b, !live_b))
      return false;
   packed_init(packed, compact_bytes, sizeof(compact_bytes));
   *packed_layout = AGX_APPLE9_DEPENDENCY_NONE;
   return true;
}

static bool
apple9_alu_sources(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                      unsigned arity, uint32_t *values, uint8_t *live)
{
   unsigned inline_mask = I->alu_src_uniform_mask | I->alu_src_immediate_mask;
   if ((inline_mask & ~BITFIELD_MASK(arity)) ||
       (I->alu_src_uniform_mask & I->alu_src_immediate_mask))
      return false;
   unsigned source = 0;
   *live = 0;
   for (unsigned s = 0; s < arity; ++s) {
      enum agx_apple9_operand_role role = AGX_APPLE9_OPERAND_SRC0 + s;
      const struct agx_apple9_operand_constraint *constraint =
         agx_apple9_find_operand(I->encoding, role);
      unsigned file = agx_apple9_inline_source_file(I, role);
      if (!constraint || (file && !(constraint->files & file)))
         return false;
      if (file == AGX_APPLE9_FILE_UNIFORM) {
         if (I->alu_src_value[s] > constraint->uniform_max_index)
            return false;
         values[s] = I->alu_src_value[s];
      } else if (file == AGX_APPLE9_FILE_IMMEDIATE) {
         if (!agx_apple9_instr_immediate_encodable(I, s, I->alu_src_value[s]))
            return false;
         values[s] = I->alu_src_value[s];
      } else {
         if (source >= I->nr_srcs ||
             !agx_apple9_encoding_accepts_gpr(I->encoding, role,
                                              phys[I->src[source]], 32))
            return false;
         values[s] = phys[I->src[source]];
         *live |= ((I->live_after_mask >> source) & 1) << s;
         ++source;
      }
   }
   return source == I->nr_srcs;
}

static bool
pack_fma_common(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                bool is_half, struct agx_apple9_packed_instruction *packed,
                enum agx_apple9_dependency_layout *packed_layout)
{
   uint32_t source[3];
   uint8_t live;
   bool compact = !is_half && I->encoding == AGX_APPLE9_ENC_FLOAT3_COMPACT;
   bool extended = is_half ? !!(I->src_abs_mask & 3)
                           : I->encoding == AGX_APPLE9_ENC_FLOAT3_MODIFIER_EXTENDED;
   bool sat = is_half ? (!extended && I->saturate)
                      : I->encoding == AGX_APPLE9_ENC_FLOAT3_SATURATE_EXTENDED;
   if (is_half ? (I->encoding != AGX_APPLE9_ENC_HALF3 || I->immediate)
               : (I->encoding != AGX_APPLE9_ENC_FLOAT3_EXTENDED && !compact &&
                  !extended && !sat) ||
                 (I->saturate && !extended && !sat) ||
                 ((I->src_abs_mask & 3) && !extended))
      return false;
   if (!apple9_alu_sources(I, phys, 3, source, &live) ||
       (I->alu_src_immediate_mask & 1) ||
       ((I->src_abs_mask | I->src_neg_mask) & ~7u))
      return false;
   if (compact && ((I->alu_src_uniform_mask & 1) ||
                   I->saturate || I->src_abs_mask || I->src_neg_mask ||
                   ((I->alu_src_immediate_mask & 2) && (source[1] >> 31))))
      return false;

   unsigned dst = phys[I->dest];
   if (is_half ? dst >= AGX_APPLE9_GPR_COUNT
               : !agx_apple9_encoding_accepts_gpr(I->encoding,
                                                  AGX_APPLE9_OPERAND_DEST, dst, 32))
      return false;
   unsigned inline_mask = I->alu_src_uniform_mask | I->alu_src_immediate_mask;
   unsigned g[3] = {
      (inline_mask & 1) ? 0 : source[0],
      (inline_mask & 2) ? 0 : source[1],
      (inline_mask & 4) ? 0 : source[2],
   };
   if ((is_half || I->encoding == AGX_APPLE9_ENC_FLOAT3_EXTENDED || compact) &&
       I->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE &&
       !inline_mask && !I->src_abs_mask && !I->src_neg_mask &&
       !I->src_half_mask && !I->src_hi_mask && !I->src_sext_mask && !I->saturate &&
       try_pack_fma4(dst, g[0], g[1], g[2], live, is_half, packed, packed_layout))
      return true;

   uint8_t bytes[12] = {is_half ? 0x00 : 0x09, is_half ? 0x00 : 0x01, 0x1e,
                        is_half ? 0x00 : 0x05, 0x81, is_half ? 0x00 : 0x08,
                        is_half ? 0x00 : 0x02, 0};
   if (!is_half)
      set_bits(bytes, 21, 1, 1);
   a9_scat4_dst(bytes, dst);
   for (unsigned s = 0; s < 3; ++s) {
      if (!(inline_mask & BITFIELD_BIT(s)))
         a9_scat4_gpr(bytes, s, g[s], live & BITFIELD_BIT(s));
   }
   unsigned neg_mask = I->src_neg_mask;
   for (unsigned s = 0; s < 3; ++s) {
      if (I->alu_src_uniform_mask & BITFIELD_BIT(s)) {
         a9_scat4_uniform(bytes, s, source[s]);
      } else if (s >= 1 && (I->alu_src_immediate_mask & BITFIELD_BIT(s))) {
         uint8_t encoded;
         bool low = false;
         bool wide_imm = is_half || s == 2;
         if (wide_imm ? !agx_apple9_encode_float_immediate_wide(source[s], &encoded, &low)
                      : !agx_apple9_encode_float_immediate(source[s], &encoded))
            return false;
         unsigned disc_val = 0;
         if (is_half) {
            if (!(I->src_abs_mask & BITFIELD_BIT(s)))
               disc_val = (source[s] >> 31) ^ ((neg_mask >> s) & 1);
            neg_mask &= ~BITFIELD_BIT(s);
         } else if (!(I->src_abs_mask & BITFIELD_BIT(s))) {
            neg_mask ^= (source[s] >> 31) << s;
         }
         a9_scat4_imm_byte(bytes, s,
                           wide_imm ? (uint8_t)((encoded & ~1u) | low) : encoded,
                           disc_val);
      }
   }
   set_bits(bytes, 35, 1, !!(I->src_abs_mask & 4));
   set_bits(bytes, 36, 1, !!(neg_mask & 4));
   set_bits(bytes, 59, 1, !!(neg_mask & 1) ^ !!(neg_mask & 2));
   if (!is_half && I->src_half_mask) {
      if ((I->src_half_mask & 1) || I->src_sext_mask || (I->src_hi_mask & 2) ||
          (I->src_half_mask & inline_mask) || compact)
         return false;
      if (I->src_half_mask & 2)
         set_bits(bytes, 24, 1, 0);
      if (I->src_half_mask & 4) {
         set_bits(bytes, 49, 1, 0);
         set_bits(bytes, 40, 1, !!(I->src_hi_mask & 4));
      }
   }
   if (compact) {
      set_bits(bytes, 32, 2, 0);
      set_bits(bytes, 37, 1, !!(inline_mask & 2));
      if (I->alu_src_uniform_mask & 2)
         set_bits(bytes, 38, 1, (source[1] >> 7) & 1);
   } else if (extended) {
      set_bits(bytes, 32, 2, 3);
      set_bits(bytes, 80, 2, I->src_abs_mask & 3);
      if (is_half)
         *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79;
   } else if (sat) {
      set_bits(bytes, 32, 2, 2);
      if (is_half)
         *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79;
   }
   if (I->saturate)
      set_bits(bytes, 73, 1, 1);
   packed_init(packed, bytes, compact ? 6 : extended ? 12 : sat ? 10 : 8);
   return true;
}

static bool
pack_half_alu(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
              struct agx_apple9_packed_instruction *packed,
              enum agx_apple9_dependency_layout *packed_layout)
{
   if (I->op == AGX_APPLE9_VIR_HFMA)
      return pack_fma_common(I, phys, true, packed, packed_layout);
   bool mixed = I->op == AGX_APPLE9_VIR_HMUL_MIXED;
   uint32_t source[3];
   uint8_t live;
   if (I->encoding != AGX_APPLE9_ENC_HALF2 || I->immediate ||
       phys[I->dest] >= AGX_APPLE9_GPR_COUNT ||
       !apple9_alu_sources(I, phys, 2, source, &live) ||
       (mixed && (I->alu_src_uniform_mask || I->alu_src_immediate_mask ||
                  I->src_abs_mask || I->src_neg_mask)) ||
       I->alu_src_immediate_mask ||
       ((I->src_abs_mask | I->src_neg_mask) & ~3u))
      return false;

   uint8_t bytes[12] = {0, 0, (I->op == AGX_APPLE9_VIR_HMUL || mixed) ? 0x1d : 0x1c, 0};
   if (mixed) {
      set_bits(bytes, 0, 1, 1);
      set_bits(bytes, 8, 1, 1);
   }
   a9_scat2_dst(bytes, phys[I->dest]);
   for (unsigned s = 0; s < 2; ++s) {
      if (!(I->alu_src_uniform_mask & BITFIELD_BIT(s)))
         a9_scat2_gpr(bytes, s, source[s], live & BITFIELD_BIT(s));
   }
   pack_binary_uniforms(bytes, I, source, true);
   if ((I->op == AGX_APPLE9_VIR_HSUB) ^ !!(I->src_neg_mask & 2))
      set_bits(bytes, 43, 1, 1);
   unsigned length = 6;
   if (I->src_abs_mask || I->saturate || (I->src_neg_mask & 1)) {
      set_bits(bytes, 32, 2, I->src_abs_mask ? 2 : 1);
      set_bits(bytes, 49, 1, I->src_neg_mask & 1);
      set_bits(bytes, 57, 1, I->saturate);
      if (I->src_abs_mask)
         set_bits(bytes, 64, 2, I->src_abs_mask);
      *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63;
      length = I->src_abs_mask ? 10 : 8;
   }
   packed_init(packed, bytes, length);
   return true;
}

static bool
pack_float2(const struct agx_apple9_vir_instr *instruction, const uint8_t *phys,
            struct agx_apple9_packed_instruction *packed)
{
   if ((instruction->op == AGX_APPLE9_VIR_FMUL_PROJECT) !=
       (instruction->encoding == AGX_APPLE9_ENC_FLOAT2_PROJECT))
      return false;
   uint32_t src[3];
   uint8_t live;
   if (!apple9_alu_sources(instruction, phys, 2, src, &live) ||
       instruction->alu_src_immediate_mask ||
       ((instruction->src_abs_mask | instruction->src_neg_mask) & ~3))
      return false;
   if ((instruction->encoding == AGX_APPLE9_ENC_FLOAT2_PROJECT ||
        instruction->encoding == AGX_APPLE9_ENC_FLOAT2_EXPORT) &&
       (instruction->src_abs_mask || instruction->src_neg_mask))
      return false;
   uint8_t bytes[12] = {0x09, 0x05, 0x1c, 0x01, 0x00, 0x00};
   if (instruction->op == AGX_APPLE9_VIR_FMUL ||
       instruction->op == AGX_APPLE9_VIR_FMUL_PROJECT)
      set_bits(bytes, 16, 3,
               instruction->op == AGX_APPLE9_VIR_FMUL_PROJECT ? 7 : 5);
   else
      set_bits(bytes, 16, 3, 4);
   if ((instruction->op == AGX_APPLE9_VIR_FSUB) ^
       !!(instruction->src_neg_mask & 2))
      set_bits(bytes, 43, 1, 1);

   set_bits(bytes, 21, 1, 1);
   if (!a9_scat2_regs(bytes, phys[instruction->dest],
                      instruction->alu_src_uniform_mask & 1 ? 0 : src[0],
                      instruction->alu_src_uniform_mask & 2 ? 0 : src[1], live,
                      instruction->encoding == AGX_APPLE9_ENC_FLOAT2_EXPORT
                         ? AGX_APPLE9_PUBLICATION_COUNT : AGX_APPLE9_GPR_COUNT))
      return false;
   pack_binary_uniforms(bytes, instruction, src, false);
   /* An FP16 source converted on read (Metal's encodings of our own
    * kernels): the width bit (8 for A, 24 for B) clears and bit 35 or 36
    * selects the high half, which the four-byte form cannot name. */
   if (instruction->src_half_mask) {
      if ((instruction->src_half_mask & instruction->alu_src_uniform_mask) ||
          (instruction->src_half_mask & ~3u) || instruction->src_sext_mask ||
          instruction->encoding == AGX_APPLE9_ENC_FLOAT2_PROJECT ||
          instruction->encoding == AGX_APPLE9_ENC_FLOAT2_EXPORT ||
          (instruction->encoding == AGX_APPLE9_ENC_FLOAT2_BASE &&
           instruction->src_hi_mask))
         return false;
      for (unsigned s = 0; s < 2; ++s) {
         if (!(instruction->src_half_mask & BITFIELD_BIT(s)))
            continue;
         set_bits(bytes, s ? 24 : 8, 1, 0);
         set_bits(bytes, 35 + s, 1, !!(instruction->src_hi_mask & BITFIELD_BIT(s)));
      }
   }
   if (instruction->encoding == AGX_APPLE9_ENC_FLOAT2_PROJECT) {
      if (instruction->immediate > AGX_APPLE9_MAX_VARYING_COMPONENTS)
         return false;
      /* Source-authored Metal probes use opcode 7 and name the CF slot
       * alongside the two GPR operands. Perspective coefficients can be
       * primitive-constant; this form preserves their constant fast path
       * instead of unconditionally multiplying them by reciprocal 1/W.
       * Byte 5 contains the coefficient index; high operand bits live in
       * byte 7 (s0[6]=bit 56, s1[6]=bit 58, dst[6]=bit 60). */
      bytes[5] = instruction->immediate;
      bytes[7] = (uint8_t)(((src[0] >> 6) & 1u) |
                           (((src[1] >> 6) & 1u) << 2) |
                           (((phys[instruction->dest] >> 6) & 1u) << 4));
      packed_init(packed, bytes, 8);
   } else if (instruction->encoding == AGX_APPLE9_ENC_FLOAT2_EXPORT) {
      /* Authored large-interface probes use the scattered register
       * map with the extended export destination publication. */
      if (phys[instruction->dest] >= AGX_APPLE9_PUBLICATION_COUNT ||
          phys[instruction->src[0]] >= AGX_APPLE9_GPR_COUNT ||
          phys[instruction->src[1]] >= AGX_APPLE9_GPR_COUNT)
         return false;
      bytes[4] |= 0x41;
      if (phys[instruction->dest] >= 128)
         set_bits(bytes, 50, 1, (phys[instruction->dest] >> 7) & 1);
      if (instruction->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      if (instruction->producer_scoreboard_slot)
         set_bits(bytes, 58, 3, instruction->producer_scoreboard_slot - 1);
      packed_init(packed, bytes, 8);
   } else {
      bool base = instruction->encoding == AGX_APPLE9_ENC_FLOAT2_BASE;
      bool negate = instruction->encoding == AGX_APPLE9_ENC_FLOAT2_MODIFIER_EXTENDED;
      bool abs_add = instruction->encoding == AGX_APPLE9_ENC_FLOAT2_ABS_EXTENDED;
      bool abs_mul = instruction->encoding == AGX_APPLE9_ENC_FLOAT2_MUL_ABS_EXTENDED;
      if (instruction->encoding != AGX_APPLE9_ENC_FLOAT2_COMPACT &&
          !base && !negate && !abs_add && !abs_mul)
         return false;
      if ((instruction->src_abs_mask && !abs_add && !abs_mul) ||
          (instruction->saturate && !negate && !abs_add && !abs_mul) ||
          ((instruction->src_neg_mask & 1) && !negate && !abs_add && !abs_mul) ||
          (abs_add && instruction->op == AGX_APPLE9_VIR_FMUL) ||
          (abs_mul && instruction->op != AGX_APPLE9_VIR_FMUL))
         return false;
      if (base && (phys[instruction->dest] >= 64 ||
                   instruction->op == AGX_APPLE9_VIR_FSUB ||
                   instruction->src_abs_mask || instruction->src_neg_mask))
         return false;
      unsigned length = base ? 4 : 6;
      if (base)
         set_bits(bytes, 18, 1, 0);
      if (negate || abs_add || abs_mul) {
         set_bits(bytes, 32, 2, negate ? 1 : 2);
         set_bits(bytes, 49, 1, instruction->src_neg_mask & 1);
         if (abs_add || abs_mul)
            set_bits(bytes, 64, 2, instruction->src_abs_mask);
         length = negate ? 8 : abs_add ? 10 : 12;
      }
      if (instruction->saturate)
         set_bits(bytes, 57, 1, 1);
      packed_init(packed, bytes, length);
   }
   return true;
}

uint16_t
agx_apple9_texture_mode(bool explicit_lod, bool gradient, bool bias,
                        unsigned dimension, bool shadow, bool min_lod)
{
   if (dimension >= AGX_APPLE9_TEXTURE_DIM_COUNT)
      return AGX_APPLE9_TEXTURE_MODE_INVALID;
   enum agx_apple9_texture_mode_kind kind =
      gradient       ? AGX_APPLE9_TEX_MODE_GRAD
      : !explicit_lod ? AGX_APPLE9_TEX_MODE_IMPLICIT
      : bias          ? AGX_APPLE9_TEX_MODE_BIAS
                      : AGX_APPLE9_TEX_MODE_EXPLICIT_LOD;
   return agx_apple9_texture_modes[kind][dimension][shadow][min_lod][0];
}

/* A texel offset selects the offset form of the sample mode word. The
 * pairs are generated from agx_apple9_isa.py (measured from our own MSL
 * compiled for G16, form by form, and array-offset-probe). */
bool
agx_apple9_texture_offset_mode(uint16_t mode, uint16_t *offset_mode)
{
   for (unsigned m = 0; m < AGX_APPLE9_TEXTURE_OFFSET_PAIR_COUNT; ++m) {
      if (agx_apple9_texture_offset_pairs[m].mode == mode) {
         if (offset_mode)
            *offset_mode = agx_apple9_texture_offset_pairs[m].offset_mode;
         return true;
      }
   }
   return false;
}

bool
agx_apple9_encode_float_immediate(uint32_t bits, uint8_t *encoded)
{
   const uint32_t magnitude = bits & 0x7fffffffu;
   *encoded = 0;
   bool found = false;

   for (unsigned exponent = 8; exponent < 16 && !found; ++exponent) {
      for (unsigned mantissa = 0; mantissa < 8; ++mantissa) {
         float value = exponent == 8 ? (mantissa / 8.0f) * 0.25f
                                     : (1.0f + mantissa / 8.0f) *
                                          (1u << (exponent - 8)) * 0.125f;
         uint32_t candidate;
         memcpy(&candidate, &value, sizeof(candidate));
         if (candidate == magnitude) {
            *encoded = (exponent << 4) | (mantissa << 1) | 1;
            found = true;
            break;
         }
      }
   }
   return found;
}

/* Some operand descriptors carry a fourth mantissa bit beside the byte
 * (Metal's encodings of our own kernels: x * 17, x * 2.125, max(x, 31),
 * fma(x, y, 31)). Only normal exponents are used with it. */
bool
agx_apple9_encode_float_immediate_wide(uint32_t bits, uint8_t *encoded,
                                       bool *low)
{
   *low = false;
   if (agx_apple9_encode_float_immediate(bits, encoded))
      return true;
   const uint32_t magnitude = bits & 0x7fffffffu;
   for (unsigned exponent = 9; exponent < 16; ++exponent) {
      for (unsigned mantissa = 0; mantissa < 16; mantissa += 2) {
         float value = (1.0f + (mantissa + 1) / 16.0f) *
                       (1u << (exponent - 8)) * 0.125f;
         uint32_t candidate;
         memcpy(&candidate, &value, sizeof(candidate));
         if (candidate == magnitude) {
            *encoded = (exponent << 4) | mantissa | 1;
            *low = true;
            return true;
         }
      }
   }
   return false;
}

static bool
pack_float2_immediate(const struct agx_apple9_vir_instr *instruction,
                      const uint8_t *phys,
                      struct agx_apple9_packed_instruction *packed)
{
   const uint32_t bits = instruction->immediate;
   bool extended = instruction->encoding == AGX_APPLE9_ENC_FLOAT2_IMMEDIATE_EXTENDED;
   uint8_t encoded;
   bool low;
   if (instruction->nr_srcs != 1 ||
       (!extended && instruction->encoding != AGX_APPLE9_ENC_FLOAT2_IMMEDIATE_COMPACT) ||
       (instruction->saturate && !extended) ||
       !agx_apple9_encode_float_immediate_wide(bits, &encoded, &low) ||
       instruction->src_abs_mask || (instruction->src_neg_mask & ~1))
      return false;

   uint8_t bytes[8];
   bool live0 = !!(instruction->live_after_mask & 1u);
   a9_encode_float2_imm(bytes, phys[instruction->dest], encoded,
                        instruction->op == AGX_APPLE9_VIR_FMUL_IMM, bits >> 31,
                        extended, low, phys[instruction->src[0]],
                        instruction->src_neg_mask & 1u, live0, !live0,
                        extended && instruction->saturate);
   packed_init(packed, bytes, extended ? 8 : 6);
   return true;
}

static bool
pack_fma(const struct agx_apple9_vir_instr *instruction, const uint8_t *phys,
         struct agx_apple9_packed_instruction *packed,
         enum agx_apple9_dependency_layout *packed_layout)
{
   return pack_fma_common(instruction, phys, false, packed, packed_layout);
}

static bool
pack_logic_extended(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                    struct agx_apple9_packed_instruction *packed)
{
   uint32_t source[3];
   uint8_t live;
   unsigned inline_mask = I->alu_src_uniform_mask | I->alu_src_immediate_mask;
   bool is_export = I->encoding == AGX_APPLE9_ENC_LOGIC_EXPORT;
   if (!apple9_alu_sources(I, phys, 2, source, &live) ||
       (I->alu_src_immediate_mask & 1) || inline_mask == 3 ||
       (I->encoding != AGX_APPLE9_ENC_LOGIC_EXTENDED && !is_export) ||
       I->nr_srcs + util_bitcount(inline_mask) != 2)
      return false;
   if (is_export &&
       (phys[I->dest] >= AGX_APPLE9_PUBLICATION_COUNT ||
        phys[I->src[0]] >= AGX_APPLE9_GPR_COUNT ||
        phys[I->src[1]] >= AGX_APPLE9_GPR_COUNT))
      return false;

   static const uint8_t op_cfg[4][3] = {
      {0x1f, 0x00, 0x00}, /* IAND */
      {0x1e, 0x02, 0x00}, /* IANDN */
      {0x1f, 0x02, 0x08}, /* IOR */
      {0x1e, 0x02, 0x08}, /* IXOR */
   };
   unsigned idx = I->op == AGX_APPLE9_VIR_IAND ? 0
                : I->op == AGX_APPLE9_VIR_IANDN ? 1
                : I->op == AGX_APPLE9_VIR_IOR ? 2 : 3;
   uint8_t bytes[10] = {0x0b, 0x05, op_cfg[idx][0], 0x01, op_cfg[idx][1],
                        op_cfg[idx][2], 0, 0, 0, 0};

   if (!inline_mask && source[0] == source[1] && (live & 3u))
      live |= 3u;
   if (live & 2u)
      set_bits(bytes, 21, 1, 1);
   if (!a9_scat2_regs(bytes, phys[I->dest],
                      I->alu_src_uniform_mask & 1 ? 0 : source[0],
                      inline_mask & 2 ? 0 : source[1], live,
                      is_export ? AGX_APPLE9_PUBLICATION_COUNT : AGX_APPLE9_GPR_COUNT))
      return false;
   if (is_export) {
      bytes[4] |= 0x40;
      if (phys[I->dest] >= 128)
         set_bits(bytes, 50, 1, (phys[I->dest] >> 7) & 1);
      set_bits(bytes, 21, 1, 1);
      if (I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      if (I->producer_scoreboard_slot)
         set_bits(bytes, 58, 3, I->producer_scoreboard_slot - 1);
   }
   pack_binary_uniforms(bytes, I, source, false);
   if (I->alu_src_immediate_mask & 2) {
      assert(source[1] <= UINT8_MAX);
      set_bits(bytes, 21, 1, 0);
      a9_scat2_imm_u8(bytes, source[1], true);
   }
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_logic(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
           struct agx_apple9_packed_instruction *packed,
           enum agx_apple9_dependency_layout *packed_layout)
{
   uint32_t source[3];
   uint8_t live;
   bool is_export = I->encoding == AGX_APPLE9_ENC_LOGIC_EXPORT;
   if ((I->encoding == AGX_APPLE9_ENC_LOGIC_EXTENDED || is_export) &&
       !I->alu_src_uniform_mask && !I->alu_src_immediate_mask &&
       I->nr_srcs == 2 && apple9_alu_sources(I, phys, 2, source, &live)) {
      const unsigned dst = phys[I->dest];
      if (I->op == AGX_APPLE9_VIR_IOR && source[0] == source[1] &&
          dst < 64 && source[0] < AGX_APPLE9_GPR_COUNT &&
          (!is_export || I->producer_scoreboard_slot <= AGX_APPLE9_SCOREBOARD_SLOT_1)) {
         const bool src_live = !!(live & 3u);
         uint8_t compact_bytes[4];
         if (agx_apple9_encode_mov4(compact_bytes, dst, source[0], false,
                                    is_export, false, is_export, src_live,
                                    !src_live, 0)) {
            packed_init(packed, compact_bytes, sizeof(compact_bytes));
            *packed_layout = AGX_APPLE9_DEPENDENCY_INDEX_29_31;
            return true;
         }
      }
      if (!is_export && I->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE &&
          dst < 64 && source[0] < 64 && source[1] < 64 &&
          I->op != AGX_APPLE9_VIR_IANDN) {
         const unsigned bitop = I->op == AGX_APPLE9_VIR_IAND ? 2u
                              : I->op == AGX_APPLE9_VIR_IXOR ? 3u : 4u;
         bool live0 = !!(live & 1u), live1 = !!(live & 2u);
         if (source[0] == source[1])
            live0 = live1 = live0 || live1;
         uint8_t compact_bytes[4];
         if (agx_apple9_encode_bitop4(compact_bytes, dst, source[0], source[1],
                                      bitop, true, live0, !live0, live1, !live1)) {
            packed_init(packed, compact_bytes, sizeof(compact_bytes));
            *packed_layout = AGX_APPLE9_DEPENDENCY_NONE;
            return true;
         }
      }
   }
   return pack_logic_extended(I, phys, packed);
}

static bool
pack_uniform_store(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                   struct agx_apple9_packed_instruction *packed,
                   enum agx_apple9_dependency_layout *packed_layout)
{
   bool copy = I->encoding == AGX_APPLE9_ENC_STORE_UNIFORM;
   bool add = I->encoding == AGX_APPLE9_ENC_STORE_UNIFORM_ADD;
   bool mad = I->encoding == AGX_APPLE9_ENC_STORE_UNIFORM_MAD;
   bool wide = I->encoding == AGX_APPLE9_ENC_STORE_UNIFORM_MUL_WIDE;
   if ((!copy && !add && !mad && !wide) ||
       I->immediate >= AGX_APPLE9_UNIFORM_COUNT ||
       I->nr_srcs != (copy ? 1 : mad ? 3 : 2) ||
       (add && I->uniform_op != AGX_APPLE9_VIR_IADD && I->uniform_op != AGX_APPLE9_VIR_ISUB) ||
       (mad && I->uniform_op != AGX_APPLE9_VIR_IMAD) ||
       (wide && (I->uniform_op != AGX_APPLE9_VIR_IMUL_WIDE ||
                 (I->immediate & 1) || I->immediate + 1 >= AGX_APPLE9_UNIFORM_COUNT)))
      return false;
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (phys[I->src[s]] >= AGX_APPLE9_GPR_COUNT)
         return false;
   }
   if (copy && I->immediate < 64) {
      const bool src_live = !!(I->live_after_mask & 1u);
      uint8_t compact_bytes[4];
      if (agx_apple9_encode_mov4(compact_bytes, I->immediate, phys[I->src[0]],
                                 false, true, false, false, src_live,
                                 !src_live, 0)) {
         packed_init(packed, compact_bytes, sizeof(compact_bytes));
         *packed_layout = AGX_APPLE9_DEPENDENCY_INDEX_29_31;
         return true;
      }
   }
   uint8_t bytes[12] = {0x9f, 0x01, 0x54, 0, 0, 0, 0, 0xa8, 0x17, 0x05};
   if (mad || wide) {
      const uint8_t multiply[] = {0x9f, 0, 0x54, 0, 0, 0, 0, 0, 0xd0, 0x2f, 0x2a, 0};
      memcpy(bytes, multiply, sizeof(bytes));
      if (wide) {
         bytes[8] = 0xe0; bytes[9] = 0x26;
         bytes[10] = I->uniform_signed ? 0x1e : 0x0a;
      }
   } else if (add && I->uniform_op == AGX_APPLE9_VIR_ISUB) {
      bytes[0] = 0x1f;
   }
   /* COPY is IADD with an inline integer zero, not a read of GPR r0. */
   if (copy) {
      bytes[9] = 1;          /* Source B uses the alternative operand file. */
      set_bits(bytes, 66, 1, 0); /* Select an integer immediate, not a uniform. */
   }
   set_bits(bytes, 25, 8, I->immediate);
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      set_bits(bytes, 42 + 9 * s, 7, phys[I->src[s]]);
      if (I->live_after_mask & (1u << s)) {
         set_bits(bytes, 49 + 9 * s, 1, 1);
         set_bits(bytes, (mad || wide ? 73 : 65) + s, 1, 0);
      }
   }
   packed_init(packed, bytes, mad || wide ? 12 : 10);
   return true;
}

static bool
pack_uniform(const struct agx_apple9_vir_instr *ins, const uint8_t *phys,
             struct agx_apple9_packed_instruction *packed,
             enum agx_apple9_dependency_layout *packed_layout)
{
   if (ins->op == AGX_APPLE9_VIR_STORE_UNIFORM)
      return pack_uniform_store(ins, phys, packed, packed_layout);
   if (ins->encoding == AGX_APPLE9_ENC_UNIFORM_MOVE) {
      const unsigned dst = phys[ins->dest];
      if (ins->nr_srcs != 0 || ins->immediate >= AGX_APPLE9_UNIFORM_COUNT ||
          dst >= AGX_APPLE9_GPR_COUNT)
         return false;
      if (dst < 64) {
         uint8_t bytes[4];
         if (!agx_apple9_encode_mov4(bytes, dst, ins->immediate, false, false,
                                     true, false, false, false, 0))
            return false;
         packed_init(packed, bytes, sizeof(bytes));
         return true;
      }
      a9_pack_uniform_move10(packed, dst, ins->immediate);
      *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63;
      return true;
   }
   if (ins->nr_srcs != 1 || ins->immediate >= AGX_APPLE9_UNIFORM_COUNT)
      return false;
   unsigned src = phys[ins->src[0]];
   unsigned dst = phys[ins->dest];
   if (ins->encoding != AGX_APPLE9_ENC_LOGIC_UNIFORM ||
       dst >= AGX_APPLE9_GPR_COUNT || src >= AGX_APPLE9_GPR_COUNT)
      return false;
   bool live0 = !!(ins->live_after_mask & 1u);
   a9_pack_ior_uniform(packed, dst, ins->immediate, src, live0, !live0);
   return true;
}

static bool
pack_minmax(const struct agx_apple9_vir_instr *instruction, const uint8_t *phys,
            struct agx_apple9_packed_instruction *packed)
{
   uint32_t source[3];
   uint8_t live;
   if (!apple9_alu_sources(instruction, phys, 2, source, &live) ||
       (instruction->alu_src_immediate_mask & 1) ||
       (instruction->alu_src_uniform_mask | instruction->alu_src_immediate_mask) == 3)
      return false;
   const struct agx_apple9_vir_opcode_info *info =
      &agx_apple9_vir_opcodes[instruction->op];
   const struct agx_apple9_minmax_desc *desc =
      &agx_apple9_minmax_table[info->family_index];
   bool half = instruction->encoding == AGX_APPLE9_ENC_HALF_MINMAX;
   bool floating = desc->floating;
   /* FP32 min/max takes a wide minifloat operand B; integer min/max takes
    * an 8-bit unsigned immediate (0..255). */
   if (instruction->alu_src_immediate_mask && (instruction->src_neg_mask & 2))
      return false;
   if (instruction->encoding != info->fixed_encoding ||
       instruction->nr_srcs + util_bitcount(instruction->alu_src_uniform_mask |
                                            instruction->alu_src_immediate_mask) != 2 ||
       instruction->src_abs_mask ||
       (instruction->src_neg_mask & ~(floating ? 2u : 0u)))
      return false;
   uint8_t select = desc->select;

   uint8_t bytes[6] = {0x02, 0x01, 0x1e, 0x05, select, 0x00};

   set_bits(bytes, 21, 1, 1);
   if (!a9_scat2_regs(bytes, phys[instruction->dest],
                      instruction->alu_src_uniform_mask & 1 ? 0 : source[0],
                      (instruction->alu_src_uniform_mask |
                       instruction->alu_src_immediate_mask) & 2 ? 0 : source[1],
                      live, AGX_APPLE9_GPR_COUNT))
      return false;
   if (instruction->src_neg_mask & 2) {
      set_bits(bytes, 18, 1, 0);
      set_bits(bytes, 43, 1, 1);
   }
   if (half) {
      set_bits(bytes, 8, 1, 0);
      set_bits(bytes, 17, 1, 0);
      set_bits(bytes, 24, 1, 0);
   }
   pack_binary_uniforms(bytes, instruction, source, half);
   if (instruction->alu_src_immediate_mask & 2) {
      if (floating) {
         /* The minifloat takes the uniform index byte; its exponent >= 8 sets
          * the top bit that distinguishes it. Bit 20 holds the sign and bit
          * 36 the fourth mantissa bit; bit 18 is clear as for a negated
          * register. */
         uint8_t encoded;
         bool low;
         if (!agx_apple9_encode_float_immediate_wide(source[1], &encoded, &low))
            return false;
         bytes[3] = encoded;
         set_bits(bytes, 18, 1, 0);
         set_bits(bytes, 20, 1, source[1] >> 31);
         set_bits(bytes, 36, 1, low);
         set_bits(bytes, 41, 1, 1);
         set_bits(bytes, 42, 1, 0);
      } else {
         if (source[1] > UINT8_MAX)
            return false;
         set_bits(bytes, 18, 1, 1);
         a9_scat2_imm_u8(bytes, source[1], false);
      }
   }
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_select(const struct agx_apple9_vir_instr *instruction, const uint8_t *phys,
            struct agx_apple9_packed_instruction *packed)
{
   bool half = instruction->encoding == AGX_APPLE9_ENC_HALF_COMPARE_SELECT;
   bool extended = instruction->encoding == AGX_APPLE9_ENC_SELECT_MODIFIER_EXTENDED;
   if ((instruction->encoding != AGX_APPLE9_ENC_SELECT_GPR_WIDE && !extended && !half) ||
       (instruction->alu_src_immediate_mask & 1) ||
       ((instruction->alu_src_immediate_mask & 14) && half) ||
       ((instruction->src_abs_mask | instruction->src_neg_mask) &
        instruction->alu_src_immediate_mask) ||
       ((instruction->src_abs_mask | instruction->src_neg_mask) & ~15u) ||
       ((instruction->src_abs_mask & 3) && !extended) ||
       ((instruction->alu_src_immediate_mask & 12) &&
        !instruction->select_float_immediates &&
        ((instruction->src_abs_mask | instruction->src_neg_mask) & 12)))
      return false;
   unsigned dst = phys[instruction->dest];
   uint32_t source[4];
   uint8_t live;
   if (dst >= AGX_APPLE9_GPR_COUNT ||
       !apple9_alu_sources(instruction, phys, 4, source, &live))
      return false;

   /* All register banks share the same source lifetime fields. Start with
    * last-use operands, then retain the sources whose SSA values survive. */
   uint8_t bytes[14] = {0x02, 0x01, 0x1f, 0x01, 0x82,
                        0x00, 0x05, 0x00, 0x80, 0x00};

   const unsigned condition = instruction->immediate & 0xff;
   if ((instruction->src_abs_mask || instruction->src_neg_mask) &&
       condition != AGX_APPLE9_SELECT_FEQ && condition != AGX_APPLE9_SELECT_FGT &&
       condition != AGX_APPLE9_SELECT_FLT)
      return false;
   if (condition != AGX_APPLE9_SELECT_FEQ &&
       condition != AGX_APPLE9_SELECT_FGT &&
       condition != AGX_APPLE9_SELECT_FLT &&
       condition != AGX_APPLE9_SELECT_UGT &&
       condition != AGX_APPLE9_SELECT_ULT &&
       condition != AGX_APPLE9_SELECT_IGT && condition != AGX_APPLE9_SELECT_ILT)
      return false;

   /*
    * RT-1a independently swept all seven compare condition codes.  Bit 2 of
    * the mode selects the equality-family form in the capture-derived float
    * path.  Integer equality and complementary relations are synthesized from
    * executed mode-2 less-than selects; byte 5/9 are operand descriptors.
    */
   bytes[6] = condition;
   if (instruction->immediate & AGX_APPLE9_SELECT_EQUALITY)
      bytes[4] |= 0x04;

   /* Preserve source lifetime state pairs without setting bit 21 from
    * another ALU family (setting bit 21 breaks signed selects on hardware). */
   a9_scat4_dst(bytes, dst);
   for (unsigned s = 0; s < 4; ++s)
      a9_scat4_gpr(bytes, s, source[s], live & BITFIELD_BIT(s));
   for (unsigned s = 0; s < 4; ++s) {
      if (instruction->alu_src_uniform_mask & BITFIELD_BIT(s)) {
         a9_scat4_uniform(bytes, s, source[s]);
      } else if (s == 1 && (instruction->alu_src_immediate_mask & 2)) {
         set_bits(bytes, 31, 1, 1);
         if (!pack_compare_literal(bytes, instruction, source[1], 52, 57))
            return false;
      } else if (instruction->alu_src_immediate_mask & BITFIELD_BIT(s)) {
         if (instruction->select_float_immediates) {
            uint8_t encoded;
            bool low;
            if (!agx_apple9_encode_float_immediate_wide(source[s], &encoded, &low))
               return false;
            a9_scat4_imm_byte(bytes, s, (encoded & ~1u) | (uint8_t)low,
                              source[s] >> 31);
         } else {
            assert(source[s] <= UINT8_MAX);
            a9_scat4_imm_byte(bytes, s,
                              0x80u | (((source[s] >> 1) & 0x3fu) << 1) |
                              (source[s] & 1u), source[s] >> 7);
         }
      }
   }
   if (extended) {
      set_bits(bytes, 32, 2, 3);
      set_bits(bytes, 96, 2, instruction->src_abs_mask & 3);
   }
   if (((instruction->src_abs_mask | instruction->src_neg_mask) & 12) ||
       (instruction->select_float_immediates &&
        (instruction->alu_src_immediate_mask & 12)))
      set_bits(bytes, 18, 1, 0);
   set_bits(bytes, 35, 1, !!(instruction->src_abs_mask & 4));
   set_bits(bytes, 36, 1, !!(instruction->src_neg_mask & 4));
   set_bits(bytes, 67, 1, !!(instruction->src_abs_mask & 8));
   set_bits(bytes, 68, 1, !!(instruction->src_neg_mask & 8));
   set_bits(bytes, 59, 1, !!(instruction->src_neg_mask & 2));
   set_bits(bytes, 65, 1, !!(instruction->src_neg_mask & 1));
   if (half) {
      if (instruction->src_abs_mask || instruction->src_neg_mask)
         return false;
      set_bits(bytes, 8, 1, 0);
      set_bits(bytes, 24, 1, 0);
   }
   packed_init(packed, bytes, extended ? 14 : 10);
   return true;
}

static bool
pack_predicate_compare(const struct agx_apple9_vir_instr *instruction,
                       const uint8_t *phys,
                       struct agx_apple9_packed_instruction *packed)
{
   const bool half = instruction->encoding == AGX_APPLE9_ENC_HALF_PREDICATE_SHORT ||
                     instruction->encoding == AGX_APPLE9_ENC_HALF_PREDICATE_EXTENDED;
   const bool short_form =
      instruction->encoding == AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT ||
      instruction->encoding == AGX_APPLE9_ENC_HALF_PREDICATE_SHORT;
   const bool extended_form =
      instruction->encoding == AGX_APPLE9_ENC_PREDICATE_COMPARE_EXTENDED ||
      instruction->encoding == AGX_APPLE9_ENC_HALF_PREDICATE_EXTENDED;
   const bool loop_form =
      instruction->encoding == AGX_APPLE9_ENC_PREDICATE_COMPARE_LOOP;
   if ((!short_form && !extended_form && !loop_form) ||
       (instruction->alu_src_immediate_mask & ~2u) ||
       (instruction->alu_src_immediate_mask && (half || loop_form)) ||
       (instruction->immediate & ~(0xffu | AGX_APPLE9_PREDICATE_INVERT |
                                   AGX_APPLE9_PREDICATE_BANK_MASK)) != 0)
      return false;

   const unsigned condition = instruction->immediate & 0xff;
   if (short_form) {
      if (condition != AGX_APPLE9_PREDICATE_FGT &&
          condition != AGX_APPLE9_PREDICATE_FLT &&
          condition != AGX_APPLE9_PREDICATE_UGT &&
          condition != AGX_APPLE9_PREDICATE_ULT &&
          condition != AGX_APPLE9_PREDICATE_IGT &&
          condition != AGX_APPLE9_PREDICATE_ILT)
         return false;
   } else if (condition != AGX_APPLE9_PREDICATE_EXT_FEQ &&
              condition != AGX_APPLE9_PREDICATE_EXT_FGE_SEQUENCE &&
              condition != AGX_APPLE9_PREDICATE_EXT_FLE_SEQUENCE &&
              condition != AGX_APPLE9_PREDICATE_EXT_IEQ) {
      return false;
   }

   uint32_t source[3];
   uint8_t live;
   if (!apple9_alu_sources(instruction, phys, 2, source, &live))
      return false;
   unsigned src0 = source[0], src1 = source[1];

   const unsigned predicate_bank =
      (instruction->immediate & AGX_APPLE9_PREDICATE_BANK_MASK) >>
      AGX_APPLE9_PREDICATE_BANK_SHIFT;
   if (predicate_bank >= AGX_APPLE9_PREDICATE_BANK_COUNT)
      return false;

   uint8_t bytes[10];
   a9_encode_pred_cmp(bytes, !!(instruction->immediate & AGX_APPLE9_PREDICATE_INVERT),
                      predicate_bank, !half, src0 & 63, extended_form || loop_form,
                      !loop_form && !(live & 1u), !loop_form && !(live & 2u),
                      !half, src1 & 63, short_form ? condition : 0x06,
                      short_form ? 0x00 : condition);
   set_bits(bytes, short_form ? 40 : 56, 1, (src0 >> 6) & 1);
   set_bits(bytes, short_form ? 42 : 58, 1, (src1 >> 6) & 1);
   if (short_form) {
      pack_binary_uniforms(bytes, instruction, source, false);
   } else {
      for (unsigned s = 0; s < 2; ++s) {
         if (instruction->alu_src_uniform_mask & BITFIELD_BIT(s))
            a9_scat4_uniform(bytes, s, source[s]);
      }
   }
   if ((instruction->alu_src_immediate_mask & 2) &&
       !pack_compare_literal(bytes, instruction, source[1],
                             short_form ? 36 : 52, short_form ? 41 : 57))
      return false;
   packed_init(packed, bytes, short_form ? 6 : 10);
   return true;
}

static bool
pack_mesh(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
          struct agx_apple9_packed_instruction *packed)
{
   if (!phys || I->dest != AGX_APPLE9_VREG_INVALID || I->dest_components ||
       I->immediate || I->memory_bits || I->memory_components ||
       I->src_sext_mask ||
       I->src_abs_mask || I->src_neg_mask)
      return false;

   struct agx_apple9_mesh_instruction mesh = {0};
   if (I->op == AGX_APPLE9_VIR_MESH_CONTROL) {
      if (I->encoding != AGX_APPLE9_ENC_MESH_CONTROL || I->nr_srcs != 2 ||
          (I->producer_scoreboard_slot &&
           I->producer_scoreboard_slot !=
              agx_apple9_encoding_info(I->encoding)->fixed_producer_slot) ||
          I->src_half_mask != 3 || (I->src_hi_mask & ~3u) ||
          (I->live_after_mask & ~2u) || I->mesh_release)
         return false;
      mesh.kind = AGX_APPLE9_MESH_CONTROL;
      mesh.count_gpr = phys[I->src[0]];
      mesh.count_high = I->src_hi_mask & 1;
      mesh.auxiliary_gpr = phys[I->src[1]];
      mesh.auxiliary_high = I->src_hi_mask & 2;
      mesh.control42 = I->mesh_control42;
   } else {
      bool channel = I->op == AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL;
      if (I->encoding != (channel ? AGX_APPLE9_ENC_MESH_SUBMIT_CHANNEL
                                  : AGX_APPLE9_ENC_MESH_SUBMIT_SCALAR) ||
          I->producer_scoreboard_slot ||
          I->nr_srcs != 2 || I->src_half_mask ||
          I->src_hi_mask || I->mesh_control42 ||
          I->live_after_mask)
         return false;
      mesh.kind = AGX_APPLE9_MESH_SUBMIT;
      mesh.source_gpr = phys[I->src[0]];
      mesh.mode = channel ? AGX_APPLE9_MESH_SUBMIT_CHANNEL
                          : AGX_APPLE9_MESH_SUBMIT_SCALAR;
      mesh.release = I->mesh_release;
      if (phys[I->src[1]] != mesh.source_gpr + 1)
         return false;
   }

   uint8_t bytes[6];
   if (!agx_apple9_encode_mesh(bytes, &mesh))
      return false;
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static void
apple9_mem_live_flags(uint32_t live_mask, unsigned data, unsigned data_gprs,
                      unsigned index, bool indirect, unsigned ptr,
                      bool *release_data, bool *release_index, bool *release_ptr)
{
   bool data_live = !!(live_mask & BITFIELD_MASK(data_gprs));
   bool index_live = !!(live_mask & BITFIELD_BIT(data_gprs));
   bool ptr_live = indirect && !!(live_mask & (3u << (data_gprs + 1)));
   bool idx_in_data = index >= data && index < data + data_gprs;
   bool idx_in_ptr = indirect && (index == ptr || index == ptr + 1);
   bool data_ov_ptr = indirect && ptr < data + data_gprs && data < ptr + 2;
   *release_index = !index_live && !(data_live && idx_in_data) && !(ptr_live && idx_in_ptr);
   *release_data = !data_live && !(index_live && idx_in_data) && !(ptr_live && data_ov_ptr);
   *release_ptr = indirect && !ptr_live && !(index_live && idx_in_ptr) && !(data_live && data_ov_ptr);
}

static bool
apple9_unpack_local_mem_op(const struct agx_apple9_vir_instr *I,
                           const uint8_t *phys, bool is_private, bool load,
                           unsigned *bits_out, unsigned *comps_out,
                           unsigned *gprs_out, unsigned *data_out,
                           unsigned *index_out)
{
   unsigned bits = I->memory_bits ? I->memory_bits : 32;
   unsigned comps = I->memory_components ? I->memory_components
                    : load ? I->dest_components : 1;
   unsigned gprs = 0;
   enum agx_apple9_encoding want_enc =
      is_private ? (load ? AGX_APPLE9_ENC_PRIVATE_LOAD : AGX_APPLE9_ENC_PRIVATE_STORE)
                 : (load ? AGX_APPLE9_ENC_SHARED_LOAD : AGX_APPLE9_ENC_SHARED_STORE);
   if (I->encoding != want_enc || !apple9_local_type_valid(is_private, comps, bits, &gprs) ||
       I->nr_srcs != (load ? 1u : gprs + 1u) ||
       I->immediate >= (is_private ? 8192u : 64u) ||
       (!is_private && (I->memory_offset < 0 || I->memory_offset >= 8192)) ||
       I->dest_components != (load ? gprs : 0u) ||
       (load ? I->dest == AGX_APPLE9_VREG_INVALID : I->dest != AGX_APPLE9_VREG_INVALID) ||
       (load && (I->producer_scoreboard_slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
                 I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)))
      return false;
   unsigned data = phys[load ? I->dest : I->src[0]];
   unsigned index = phys[I->src[load ? 0 : gprs]];
   if (data + gprs > AGX_APPLE9_GPR_COUNT || index >= AGX_APPLE9_GPR_COUNT)
      return false;
   for (unsigned c = 1; c < gprs; ++c) {
      if (is_private && load)
         break;
      if (phys[load ? I->dest + c : I->src[c]] != data + c)
         return false;
   }
   *bits_out = bits;
   *comps_out = comps;
   *gprs_out = gprs;
   *data_out = data;
   *index_out = index;
   return true;
}

static bool
pack_vir_instruction_body(const struct agx_apple9_vir_instr *instruction,
                          const uint8_t *phys,
                          struct agx_apple9_packed_instruction *packed,
                          enum agx_apple9_dependency_layout *packed_layout,
                          const char **reason)
{
   if (reason != NULL)
      *reason = NULL;

   const struct agx_apple9_vir_opcode_info *info =
      &agx_apple9_vir_opcodes[instruction->op];

   switch (info->family) {
   case AGX_APPLE9_VIR_FAMILY_FIXED_BYTES: {
      const struct agx_apple9_fixed_bytes_desc *desc =
         &agx_apple9_fixed_bytes_table[info->family_index];
      if (instruction->encoding != info->fixed_encoding ||
          instruction->nr_srcs != 0 || instruction->immediate != 0 ||
          instruction->dest != AGX_APPLE9_VREG_INVALID)
         goto fail;
      packed_init(packed, desc->bytes, desc->length);
      return true;
   }
   case AGX_APPLE9_VIR_FAMILY_I2F:
   case AGX_APPLE9_VIR_FAMILY_F2I:
   case AGX_APPLE9_VIR_FAMILY_BIT_UNARY:
      return pack_unary_linear_alu(instruction, phys, packed);
   case AGX_APPLE9_VIR_FAMILY_FSPECIAL:
      return pack_fspecial(instruction, phys, packed);
   case AGX_APPLE9_VIR_FAMILY_MINMAX:
      return pack_minmax(instruction, phys, packed);
   case AGX_APPLE9_VIR_FAMILY_HALF_ALU:
      return pack_half_alu(instruction, phys, packed, packed_layout);
   case AGX_APPLE9_VIR_FAMILY_FLOAT2:
      return pack_float2(instruction, phys, packed);
   case AGX_APPLE9_VIR_FAMILY_FLOAT2_IMM:
      return pack_float2_immediate(instruction, phys, packed);
   case AGX_APPLE9_VIR_FAMILY_IADD:
      return pack_iadd(instruction, phys, packed);
   case AGX_APPLE9_VIR_FAMILY_LOGIC:
      return pack_logic(instruction, phys, packed, packed_layout);
   case AGX_APPLE9_VIR_FAMILY_SHIFT:
      return pack_shift(instruction, phys, packed);
   case AGX_APPLE9_VIR_FAMILY_UNIFORM:
      return pack_uniform(instruction, phys, packed, packed_layout);
   case AGX_APPLE9_VIR_FAMILY_MESH:
      return pack_mesh(instruction, phys, packed);
   case AGX_APPLE9_VIR_FAMILY_NONE:
      break;
   }

   if (info->kind == AGX_APPLE9_VIR_KIND_PSEUDO &&
       instruction->op != AGX_APPLE9_VIR_ENTRY_REG)
      goto fail;

   bool gen_handled = false;
   bool gen_ok = agx_apple9_pack_generated_vir(instruction, phys, packed,
                                               packed_layout, &gen_handled);
   if (gen_handled) {
      if (!gen_ok)
         goto fail;
      return true;
   }

   switch (instruction->op) {
   case AGX_APPLE9_VIR_PACK_UNORM_2X16:
   case AGX_APPLE9_VIR_PACK_SNORM_2X16: {
      bool snorm = instruction->op == AGX_APPLE9_VIR_PACK_SNORM_2X16;
      enum agx_apple9_encoding encoding =
         snorm ? AGX_APPLE9_ENC_PACK_SNORM_2X16
               : AGX_APPLE9_ENC_PACK_UNORM_2X16;
      if (instruction->encoding != encoding || instruction->immediate ||
          instruction->dest == AGX_APPLE9_VREG_INVALID ||
          agx_apple9_vir_dest_components(instruction) != 1 ||
          instruction->nr_srcs != 2 ||
          (instruction->src_hi_mask & ~instruction->src_half_mask) ||
          instruction->src[0] == AGX_APPLE9_VREG_INVALID ||
          instruction->src[1] == AGX_APPLE9_VREG_INVALID)
         return false;
      unsigned dst = phys[instruction->dest];
      unsigned a = phys[instruction->src[0]];
      unsigned b = phys[instruction->src[1]];
      if (dst >= AGX_APPLE9_GPR_COUNT || a >= AGX_APPLE9_GPR_COUNT ||
          b >= AGX_APPLE9_GPR_COUNT)
         return false;
      bool a_half = !!(instruction->src_half_mask & 1u);
      bool b_half = !!(instruction->src_half_mask & 2u);
      bool a_hi = !!(instruction->src_hi_mask & 1u);
      bool b_hi = !!(instruction->src_hi_mask & 2u);
      a9_pack_pack_norm_part(packed, 0, dst, a_hi, a, b_hi, b,
                             a_half ? 1u : 2u, b_half ? 1u : 2u,
                             snorm ? 0x42 : 0x82);
      return true;
   }
   case AGX_APPLE9_VIR_PACK_FORMAT: {
      bool rgba = instruction->immediate == AGX_APPLE9_PACK_R10G10B10A2_UNORM;
      unsigned dst = phys[instruction->dest];
      uint32_t source[4];
      uint8_t live;
      if (instruction->encoding != (rgba ? AGX_APPLE9_ENC_PACK_FORMAT
                                          : AGX_APPLE9_ENC_PACK_FORMAT_RGB) ||
          instruction->immediate > AGX_APPLE9_PACK_R10G10B10A2_UNORM ||
          instruction->nr_srcs != (rgba ? 4 : 3) || dst >= AGX_APPLE9_GPR_COUNT ||
          instruction->alu_src_uniform_mask || instruction->alu_src_immediate_mask ||
          !apple9_alu_sources(instruction, phys, instruction->nr_srcs, source, &live))
         return false;
      uint8_t bytes[14];
      a9_encode_pack_format(bytes, dst, !rgba, rgba, rgba ? 0x11 : 0x08);
      for (unsigned s = 0; s < instruction->nr_srcs; ++s) {
         if (source[s] >= AGX_APPLE9_GPR_COUNT)
            return false;
         set_bits(bytes, 42 + 9 * s, 7, source[s]);
         set_bits(bytes, 49 + 9 * s, 1, !!(live & BITFIELD_BIT(s)));
         set_bits(bytes, 86 + s, 1, !(live & BITFIELD_BIT(s)));
      }
      packed_init(packed, bytes, sizeof(bytes));
      return true;
   }
   case AGX_APPLE9_VIR_UNPACK_HALF: {
      unsigned dst = phys[instruction->dest];
      if (instruction->encoding != AGX_APPLE9_ENC_HALF_TO_FLOAT ||
          instruction->nr_srcs != 1 || dst >= AGX_APPLE9_GPR_COUNT ||
          instruction->immediate > 1)
         return false;
      unsigned src = phys[instruction->src[0]];
      if (src >= AGX_APPLE9_GPR_COUNT)
         return false;
      bool keep = !!(instruction->live_after_mask & 1u);
      uint8_t part[8];
      a9_encode_half_conv_part(part, 1, 0, dst, src, keep, !keep,
                               0, 0, instruction->immediate, 0);
      packed_init(packed, part, 6);
      return true;
   }
   case AGX_APPLE9_VIR_IMUL_WIDE:
      return pack_mul_wide(instruction, phys, packed);
   case AGX_APPLE9_VIR_IMM:
      if (instruction->encoding == AGX_APPLE9_ENC_MOV_IMM32) {
         const unsigned dst = phys[instruction->dest];
         if (dst < 16 && instruction->immediate <= 0x7f)
            return agx_apple9_pack_mov_imm(dst, instruction->immediate, packed);
         if (instruction->immediate == 0 && dst < 64) {
            uint8_t bytes[4];
            if (!agx_apple9_encode_mov4(bytes, dst, 0, true, false, false,
                                        false, false, false, 0))
               return false;
            packed_init(packed, bytes, sizeof(bytes));
            return true;
         }
         return agx_apple9_pack_mov_imm32(dst, instruction->immediate, packed);
      }
      break;
   case AGX_APPLE9_VIR_GET_SR:
      if (instruction->encoding == AGX_APPLE9_ENC_GET_DRAW_ID ||
          instruction->encoding == AGX_APPLE9_ENC_GET_COVERAGE) {
         bool coverage = instruction->encoding == AGX_APPLE9_ENC_GET_COVERAGE;
         const unsigned dst = phys[instruction->dest];
         bool valid_selector = coverage ? instruction->immediate == 0x10c2
            : (instruction->immediate == 0x10dd || instruction->immediate == 0x10d8);
         if (dst >= AGX_APPLE9_GPR_COUNT || !valid_selector || instruction->nr_srcs ||
             instruction->producer_scoreboard_slot !=
                AGX_APPLE9_SCOREBOARD_SLOT_1)
            return false;
         if (dst < 64)
            a9_pack_get_sr_async4(packed, dst, instruction->immediate & 0xff);
         else
            a9_pack_get_sr8(packed, dst, instruction->immediate & 0xff, 0x08, 0);
         return true;
      }
      if (instruction->encoding == AGX_APPLE9_ENC_GET_SR16) {
         const unsigned dst = phys[instruction->dest];
         if (dst >= AGX_APPLE9_GPR_COUNT || instruction->nr_srcs ||
             instruction->producer_scoreboard_slot !=
                AGX_APPLE9_SCOREBOARD_SLOT_NONE)
            return false;
         if (dst < 64)
            a9_pack_get_sr16_4(packed, dst, instruction->immediate & 0xff);
         else
            a9_pack_get_sr16_8(packed, dst, instruction->immediate & 0xff);
         return true;
      }
      if (instruction->encoding == AGX_APPLE9_ENC_GET_SR_EXTENDED ||
          instruction->encoding == AGX_APPLE9_ENC_GET_SR)
         return !instruction->nr_srcs &&
                agx_apple9_pack_get_sr_ex(
                   phys[instruction->dest], instruction->immediate & 0xff,
                   (instruction->immediate >> 8) & 0xff,
                   instruction->producer_scoreboard_slot,
                   instruction->encoding == AGX_APPLE9_ENC_GET_SR_EXTENDED,
                   packed);
      break;
   case AGX_APPLE9_VIR_DEVICE_LOAD: {
      const unsigned components =
         instruction->dest_components ? instruction->dest_components : 1;
      if (instruction->immediate > UINT8_MAX ||
          !apple9_device_load_slot_valid(instruction->producer_scoreboard_slot))
         break;

      const bool pointer =
         instruction->encoding == AGX_APPLE9_ENC_DEVICE_LOAD_POINTER;
      if (pointer
             ? (instruction->device_load_index_kind !=
                   AGX_APPLE9_DEVICE_LOAD_INDEX_NONE ||
                instruction->nr_srcs != 2 || instruction->memory_index_shift)
             : ((instruction->device_load_index_kind !=
                    AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR &&
                 instruction->device_load_index_kind !=
                    AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR) ||
                (instruction->encoding != AGX_APPLE9_ENC_DEVICE_LOAD &&
                 instruction->encoding != AGX_APPLE9_ENC_DEVICE_LOAD_INDIRECT) ||
                instruction->nr_srcs !=
                   (instruction->encoding == AGX_APPLE9_ENC_DEVICE_LOAD_INDIRECT
                       ? 3u
                       : 1u)))
         break;
      unsigned index = pointer ? 0 : phys[instruction->src[0]];

      /* The direct packer takes an explicit lifetime assertion for byte-oracle
       * tests. VIR code derives it from SSA liveness. */
      enum agx_apple9_device_load_index_kind index_lifetime =
         pointer ? AGX_APPLE9_DEVICE_LOAD_INDEX_NONE
         : (instruction->live_after_mask & 1u)
            ? AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR
            : AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR;

      const unsigned memory_bits =
         instruction->memory_bits ? instruction->memory_bits : 32;
      const unsigned mem_components =
         instruction->memory_components ? instruction->memory_components
                                        : components;
      bool ok;
      if (memory_bits == 16 && (mem_components == 2 || mem_components == 4))
         ok = components == mem_components / 2 &&
              agx_apple9_pack_device_load_vector_u16(
                 phys[instruction->dest], index, instruction->immediate,
                 mem_components, index_lifetime, instruction->device_load_flags,
                 AGX_APPLE9_SCOREBOARD_SLOT_NONE,
                 instruction->producer_scoreboard_slot, packed);
      else if (components == 1)
         ok = agx_apple9_pack_device_load_scalar(
            phys[instruction->dest], index, instruction->immediate, memory_bits,
            index_lifetime, instruction->device_load_flags,
            AGX_APPLE9_SCOREBOARD_SLOT_NONE,
            instruction->producer_scoreboard_slot, packed);
      else
         ok = memory_bits == 32 &&
              agx_apple9_pack_device_load_vector_u32(
                 phys[instruction->dest], index, instruction->immediate,
                 components, index_lifetime, instruction->device_load_flags,
                 AGX_APPLE9_SCOREBOARD_SLOT_NONE,
                 instruction->producer_scoreboard_slot, packed);
      if (!ok)
         return false;
      if (pointer) {
         /* Metal's index-free pointer loads (p[k], struct members): the pair
          * in byte 4, no index (bits 53 and 102 clear, unlike every indexed
          * form), byte scale; bit 74 releases the pair. */
         const unsigned address = phys[instruction->src[0]];
         if (address >= AGX_APPLE9_GPR_COUNT - 1 ||
             phys[instruction->src[1]] != address + 1)
            return false;
         packed->bytes[4] = address;
         packed->bytes[12] = (packed->bytes[12] & ~0x40) | 0x20;
         if (!(instruction->live_after_mask & 3))
            packed->bytes[9] |= 4;
      } else if (instruction->encoding == AGX_APPLE9_ENC_DEVICE_LOAD_INDIRECT) {
         const unsigned address = phys[instruction->src[1]];
         if (address >= AGX_APPLE9_GPR_COUNT - 1 ||
             phys[instruction->src[2]] != address + 1)
            return false;
         /* Authored T8132 pointer-chasing mains: select a GPR address pair,
          * independently of the element index and the return scoreboard. */
         packed->bytes[4] = address;
         packed->bytes[12] |= 0x20;
         if (!(instruction->live_after_mask & 6))
            packed->bytes[9] |= 4;
      }
      if (instruction->memory_coherent)
         packed->bytes[11] &= ~0x40;
      return pack_memory_address(instruction, packed);
   }
   case AGX_APPLE9_VIR_DEVICE_STORE: {
      const unsigned components = instruction->memory_components;
      const unsigned gprs = agx_apple9_mem_data_gprs(instruction);
      const bool indirect =
         instruction->encoding == AGX_APPLE9_ENC_DEVICE_STORE_INDIRECT;
      if (components < 1 || components > 4 ||
          instruction->nr_srcs != gprs + (indirect ? 3 : 1) ||
          instruction->immediate > UINT8_MAX ||
          (instruction->encoding != AGX_APPLE9_ENC_DEVICE_STORE && !indirect))
         break;

      const unsigned data = phys[instruction->src[0]];
      const unsigned index = phys[instruction->src[gprs]];
      unsigned address = 0;
      if (indirect) {
         address = phys[instruction->src[gprs + 1]];
         if (address >= AGX_APPLE9_GPR_COUNT - 1 ||
             phys[instruction->src[gprs + 2]] != address + 1)
            return false;
      }
      for (unsigned c = 1; c < gprs; ++c) {
         if (phys[instruction->src[c]] != data + c)
            return false;
      }
      bool release_data, release_index, release_ptr;
      apple9_mem_live_flags(instruction->live_after_mask, data, gprs, index,
                            indirect, address, &release_data, &release_index,
                            &release_ptr);

      bool ok;
      if (instruction->memory_bits == 16 &&
          (components == 2 || components == 4))
         ok = agx_apple9_pack_device_store_vector_u16(
            data, index, instruction->immediate, components,
            instruction->scoreboard_slot, release_index, packed);
      else if (components == 1)
         ok = agx_apple9_pack_device_store_scalar(
            data, index, instruction->immediate, instruction->memory_bits,
            instruction->scoreboard_slot, release_index, packed);
      else
         ok = instruction->memory_bits == 32 &&
              agx_apple9_pack_device_store_vector_u32(
                 data, index, instruction->immediate, components,
                 instruction->scoreboard_slot, release_index, packed);
      if (!ok)
         return false;
      if (indirect) {
         packed->bytes[4] = address;
         packed->bytes[12] |= 0x08;
         if (release_ptr)
            packed->bytes[9] |= 0x01;
      }
      if (instruction->memory_coherent)
         packed->bytes[11] &= ~0x10;
      return pack_memory_address(instruction, packed);
   }
   case AGX_APPLE9_VIR_DEVICE_ATOMIC: {
      const bool indirect =
         instruction->encoding == AGX_APPLE9_ENC_DEVICE_ATOMIC_INDIRECT;
      const unsigned components = instruction->memory_components;
      if ((instruction->encoding != AGX_APPLE9_ENC_DEVICE_ATOMIC && !indirect) ||
          instruction->memory_bits != 32 ||
          instruction->nr_srcs != components + (indirect ? 3 : 1) ||
          components < 1 || components > 2)
         break;
      const unsigned data = phys[instruction->src[0]];
      const unsigned index = phys[instruction->src[components]];
      for (unsigned c = 1; c < components; ++c) {
         if (phys[instruction->src[c]] != data + c)
            return false;
      }
      unsigned base = instruction->immediate;
      if (indirect) {
         base = phys[instruction->src[components + 1]];
         if (base >= AGX_APPLE9_GPR_COUNT - 1 ||
             phys[instruction->src[components + 2]] != base + 1)
            return false;
      }
      if (!agx_apple9_pack_device_atomic(
         index, data, base,
         instruction->atomic_op, instruction->atomic_discard,
         instruction->scoreboard_slot, packed))
         return false;
      bool release_data, release_index, release_ptr;
      apple9_mem_live_flags(instruction->live_after_mask, data, components,
                            index, indirect, base, &release_data,
                            &release_index, &release_ptr);
      if (release_index)
         packed->bytes[8] |= 0x01;
      if (release_data)
         packed->bytes[9] |= 0x40;
      if (indirect) {
         if (release_ptr)
            packed->bytes[9] |= 0x20;
         packed->bytes[13] |= 0x01;
      }
      return true;
   }
   case AGX_APPLE9_VIR_OBJECT_CALL: {
      if (instruction->encoding != AGX_APPLE9_ENC_OBJECT_CALL ||
          instruction->nr_srcs || instruction->dest != AGX_APPLE9_VREG_INVALID)
         return false;
      uint8_t bytes[10];
      if (!agx_apple9_encode_call(bytes, 1, (int32_t)instruction->immediate))
         return false;
      packed_init(packed, bytes, sizeof(bytes));
      return true;
   }
   case AGX_APPLE9_VIR_PRIVATE_LOAD:
   case AGX_APPLE9_VIR_PRIVATE_STORE: {
      bool load = instruction->op == AGX_APPLE9_VIR_PRIVATE_LOAD;
      unsigned bits, components, gprs, data, index;
      if (!apple9_unpack_local_mem_op(instruction, phys, true, load,
                                      &bits, &components, &gprs, &data, &index))
         return false;
      unsigned fi = bits == 8 ? 0 : bits == 16 ? 1 : 1 + components;
      const struct agx_apple9_private_mem_fmt *pf = &agx_apple9_private_mem_formats[fi];
      if (load) {
         a9_pack_private_load(packed, data, index, pf->fmt,
                              instruction->producer_scoreboard_slot - 1,
                              instruction->immediate, pf->shift);
      } else {
         bool retain_data = !!(instruction->live_after_mask & BITFIELD_MASK(components));
         bool retain_index = !!(instruction->live_after_mask & BITFIELD_BIT(components));
         a9_pack_private_store(packed, data, index, !retain_index, pf->fmt,
                               (bits == 32 && components == 1 && !retain_data) ? 3u : 0u,
                               instruction->immediate, pf->shift);
      }
      return true;
   }
   case AGX_APPLE9_VIR_SHARED_LOAD:
   case AGX_APPLE9_VIR_SHARED_STORE: {
      bool load = instruction->op == AGX_APPLE9_VIR_SHARED_LOAD;
      if (instruction->encoding == AGX_APPLE9_ENC_LOCAL_STORE ||
          instruction->encoding == AGX_APPLE9_ENC_LOCAL_STORE_INDEXED) {
         bool indexed = instruction->local_index_kind == AGX_APPLE9_LOCAL_INDEX_GPR;
         if (load || instruction->nr_srcs != (unsigned)(1 + indexed) ||
             instruction->immediate >= 64 || instruction->dest_components != 0 ||
             instruction->dest != AGX_APPLE9_VREG_INVALID ||
             instruction->memory_offset < 0)
            return false;
         unsigned data = phys[instruction->src[0]];
         unsigned index = indexed ? phys[instruction->src[1]] : 0;
         return agx_apple9_pack_local_store(
            data, instruction->immediate, index, instruction->memory_bits,
            instruction->local_index_kind, instruction->memory_offset,
            instruction->live_after_mask & 1,
            indexed && !(instruction->live_after_mask & 2), packed);
      }
      unsigned bits, components, gprs, data, index;
      if (!apple9_unpack_local_mem_op(instruction, phys, false, load,
                                      &bits, &components, &gprs, &data, &index))
         return false;
      unsigned fi = bits == 8 ? 0
                  : bits == 16 ? (components == 1 ? 1 : components == 2 ? 2 : 3)
                               : (3 + components);
      const struct agx_apple9_shared_mem_fmt *sf = &agx_apple9_shared_mem_formats[fi];
      bool retain_index = instruction->live_after_mask & BITFIELD_BIT(load ? 0 : gprs);
      if (load) {
         a9_pack_shared_load(packed, data, instruction->immediate, index,
                             !retain_index, sf->width_tag,
                             instruction->producer_scoreboard_slot - 1,
                             (uint32_t)instruction->memory_offset,
                             sf->load_lo >> 6, sf->load_hi);
      } else {
         a9_pack_shared_store(packed, data, instruction->immediate, index,
                              !retain_index, sf->width_tag,
                              (uint32_t)instruction->memory_offset, sf->store_lo);
      }
      return true;
   }
   case AGX_APPLE9_VIR_MMA: {
      if (!agx_apple9_mma_flags_valid(instruction->immediate) ||
          instruction->alu_src_uniform_mask ||
          instruction->alu_src_immediate_mask ||
          instruction->dest == AGX_APPLE9_VREG_INVALID)
         return false;
      enum agx_apple9_mma_type ty_a = agx_apple9_mma_src_type(instruction->immediate, 0);
      enum agx_apple9_mma_type ty_b = agx_apple9_mma_src_type(instruction->immediate, 1);
      enum agx_apple9_mma_type ty_c = agx_apple9_mma_src_type(instruction->immediate, 2);
      enum agx_apple9_mma_type ty_dst = agx_apple9_mma_dst_type(instruction->immediate);
      bool has_c = agx_apple9_mma_has_c(instruction->immediate);
      unsigned dst_comps = agx_apple9_mma_type_gprs(ty_dst);
      unsigned off[3], w[3];
      if (instruction->nr_srcs != agx_apple9_mma_src_layout(instruction->immediate, off, w) ||
          agx_apple9_vir_dest_components(instruction) != dst_comps)
         return false;
      unsigned dst = phys[instruction->dest];
      unsigned src_a = phys[instruction->src[off[0]]];
      unsigned src_b = phys[instruction->src[off[1]]];
      unsigned src_c = has_c ? phys[instruction->src[off[2]]] : 0u;
      if (dst + dst_comps > AGX_APPLE9_GPR_COUNT ||
          src_a + w[0] > AGX_APPLE9_GPR_COUNT ||
          src_b + w[1] > AGX_APPLE9_GPR_COUNT ||
          (has_c && src_c + w[2] > AGX_APPLE9_GPR_COUNT) ||
          (dst_comps == 2 && phys[instruction->dest + 1] != dst + 1) ||
          (w[0] == 2 && phys[instruction->src[off[0] + 1]] != src_a + 1) ||
          (w[1] == 2 && phys[instruction->src[off[1] + 1]] != src_b + 1) ||
          (w[2] == 2 && phys[instruction->src[off[2] + 1]] != src_c + 1))
         return false;

      if (ty_dst == AGX_APPLE9_MMA_F32) {
         if (instruction->encoding != AGX_APPLE9_ENC_MMA_F32)
            return false;
         uint8_t c_enc =
            has_c ? (uint8_t)(((src_c & 0x55u) << 1) | ((src_c & 0xAAu) >> 1)) : 0u;
         a9_pack_mma_f32(packed, dst, src_a, src_b, c_enc, ty_a, ty_b,
                         has_c ? ty_c : AGX_APPLE9_MMA_F32, has_c);
      } else {
         if (instruction->encoding != AGX_APPLE9_ENC_MMA_F16)
            return false;
         a9_pack_mma_f16(packed, dst, src_a, src_b, has_c ? src_c : 0u, has_c);
      }
      return true;
   }
   case AGX_APPLE9_VIR_TEXTURE_SAMPLE: {
      const bool has_tex_bindless =
         instruction->texture_bindless || instruction->texture_uniform_bindless;
      const bool has_samp_bindless =
         instruction->sampler_bindless || instruction->sampler_uniform_bindless;
      const unsigned table_sources =
         instruction->texture_bindless + instruction->sampler_bindless;
      bool lod = instruction->encoding == AGX_APPLE9_ENC_TEXTURE_LOD;
      bool multisampled = instruction->texture_multisampled;
      bool gradient = instruction->encoding == AGX_APPLE9_ENC_TEXTURE_GRAD;
      bool extended = lod || gradient;
      const bool is_1d_single =
         !extended && instruction->texture_dimension == 5 &&
         !instruction->texture_shadow;
      const unsigned coord_srcs =
         instruction->nr_srcs >= table_sources
            ? instruction->nr_srcs - table_sources
            : 0u;
      const bool nr_srcs_ok =
         instruction->nr_srcs >= table_sources &&
         (gradient ? coord_srcs == 1u
          : extended ? coord_srcs == 4u
          : is_1d_single ? (coord_srcs == 1u || coord_srcs == 2u)
                         : coord_srcs == 2u);
      unsigned mask = instruction->texture_result_mask ?
         instruction->texture_result_mask : 0xf;
      if ((!extended && instruction->encoding != AGX_APPLE9_ENC_TEXTURE_SAMPLE) ||
          (instruction->texture_bindless && instruction->texture_uniform_bindless) ||
          (instruction->sampler_bindless && instruction->sampler_uniform_bindless) ||
          (has_samp_bindless && !has_tex_bindless) ||
          !nr_srcs_ok ||
          mask > 0xf ||
          instruction->dest_components != util_bitcount(mask) + instruction->texture_sparse ||
          (!instruction->texture_uniform_bindless &&
           instruction->texture_index >= AGX_APPLE9_GRAPHICS_MAX_TEXTURES) ||
          (!instruction->sampler_uniform_bindless &&
           instruction->sampler_index >= AGX_APPLE9_GRAPHICS_MAX_SAMPLERS) ||
          instruction->immediate > (lod ? 2u : 0u) ||
          (instruction->texture_imm_lod &&
           (extended || multisampled || instruction->texture_shadow ||
            instruction->texture_fetch || instruction->texture_lod_query ||
            instruction->texture_gather || instruction->texture_min_lod ||
            instruction->texture_has_offset ||
            instruction->texture_dimension != 0 ||
            instruction->texture_imm_lod_uq4_2 > 63 ||
            (has_tex_bindless && instruction->texture_imm_lod_uq4_2 != 0))) ||
          (instruction->immediate == 2u &&
           (instruction->texture_fetch || multisampled ||
            instruction->texture_min_lod ||
            (instruction->texture_dimension != 2 &&
             !(instruction->texture_dimension == 4 &&
               instruction->texture_shadow)))) ||
          instruction->texture_dimension >= AGX_APPLE9_TEXTURE_DIM_COUNT ||
          instruction->producer_scoreboard_slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
          instruction->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      unsigned dst = phys[instruction->dest], coord = phys[instruction->src[0]];
      bool grad_volume_block =
         instruction->texture_dimension == 3 ||
         instruction->texture_dimension == 1 ||
         instruction->texture_dimension == 4;
      const unsigned coord_align_mask =
         gradient ? (grad_volume_block ? 15u : 3u)
         : extended ? 3u
         : is_1d_single ? 0u
                        : 1u;
      const unsigned coord_max =
         gradient ? (grad_volume_block ? 240u : 248u)
         : extended ? 252u
                    : (coord_srcs == 1u ? 255u : 254u);
      if (dst + instruction->dest_components > AGX_APPLE9_GPR_COUNT ||
          coord > coord_max ||
          (coord & coord_align_mask) ||
          (!gradient && coord_srcs >= 2u && phys[instruction->src[1]] != coord + 1) ||
          (!gradient && extended &&
           (phys[instruction->src[2]] != coord + 2 ||
            phys[instruction->src[3]] != coord + 3)))
         return false;

      uint16_t mode = AGX_APPLE9_TEXTURE_MODE_INVALID;
      uint8_t b10 = 0x10, b11 = 0;
      if (instruction->texture_imm_lod) {
         mode = 0x0009;
         b11 = instruction->texture_imm_lod_uq4_2;
      } else if (instruction->texture_fetch || multisampled) {
         if (instruction->immediate || instruction->texture_shadow ||
             instruction->texture_min_lod || instruction->texture_lod_query ||
             instruction->texture_gather || instruction->texture_has_offset ||
             (instruction->texture_fetch && multisampled))
            return false;
         if (!lod) {
            if (!instruction->texture_fetch || instruction->texture_dimension != 0)
               return false;
            mode = 0x0117;
         } else {
            mode = instruction->texture_fetch
                      ? agx_apple9_texture_fetch_modes[instruction->texture_dimension]
                      : agx_apple9_texture_ms_modes[instruction->texture_dimension];
         }
         b10 = 0;
      } else {
         if (instruction->texture_min_lod &&
             (instruction->texture_lod_query || instruction->texture_gather))
            return false;
         if (!extended && instruction->texture_dimension != 0 &&
             instruction->texture_dimension != 5 &&
             instruction->texture_dimension != 6)
            return false;
         enum agx_apple9_texture_mode_kind kind =
            gradient ? AGX_APPLE9_TEX_MODE_GRAD
            : (!lod || instruction->immediate == 2) ? AGX_APPLE9_TEX_MODE_IMPLICIT
            : instruction->immediate ? AGX_APPLE9_TEX_MODE_BIAS
                                     : AGX_APPLE9_TEX_MODE_EXPLICIT_LOD;
         mode = agx_apple9_texture_modes[kind][instruction->texture_dimension]
                                        [instruction->texture_shadow]
                                        [instruction->texture_min_lod]
                                        [instruction->texture_has_offset];
      }
      if (mode == AGX_APPLE9_TEXTURE_MODE_INVALID)
         return false;
      if (instruction->texture_shadow)
         b10 = 0;
      if (instruction->texture_lod_query) {
         if (gradient || multisampled || instruction->texture_shadow ||
             instruction->texture_fetch || instruction->texture_has_offset ||
             (mask & ~3u))
            return false;
         b10 = 0x20;
      }
      if (instruction->texture_gather) {
         if (gradient || multisampled || instruction->texture_fetch ||
             instruction->texture_lod_query || mask != 0xf ||
             instruction->texture_gather_component > 3)
            return false;
         mask = 1u << instruction->texture_gather_component;
         b10 = 0;
      }
      if (instruction->texture_sparse) {
         if (instruction->texture_lod_query)
            return false;
         b10 |= 0x02;
      }

      static const uint8_t selectors[16] = {
         0, 0, 1, 5, 2, 8, 9, 6, 3, 4, 10, 13, 11, 12, 14, 7,
      };
      unsigned tag = instruction->producer_scoreboard_slot - 1;
      uint8_t bytes[14];
      a9_encode_tex_base(bytes, dst, coord,
                         has_tex_bindless ? 0 : instruction->texture_index,
                         has_samp_bindless ? 0 : instruction->sampler_index,
                         instruction->memory_coherent, instruction->texture_gather,
                         selectors[mask], tag, tag, mode, b10, b11);
      if (instruction->texture_has_offset) {
         a9_patch_tex_offset(bytes, instruction->texture_offset & 15,
                             (instruction->texture_offset >> 4) & 15,
                             (instruction->texture_offset >> 8) & 15);
      }
      if (has_tex_bindless || dst + instruction->dest_components > 64 ||
          coord >= 32) {
         uint8_t wide[20] = {0};
         memcpy(wide, bytes, 14);
         wide[9] |= 0x02;
         set_bits(wide, 128, 3, coord >> 5);
         set_bits(wide, 153, 1, dst >> 6);
         if (has_tex_bindless) {
            const unsigned texture_src = instruction->nr_srcs - table_sources;
            wide[10] |= 0x80;
            wide[15] = 0x20;
            wide[18] = 0x40;
            unsigned texture_reg = instruction->texture_uniform_bindless
                                      ? instruction->texture_index
                                      : phys[instruction->src[texture_src]];
            if (!instruction->texture_uniform_bindless &&
                texture_reg >= AGX_APPLE9_GPR_COUNT)
               return false;
            a9_patch_tex_bindless_tex(
               wide, dst >> 6, texture_reg * 2, instruction->texture_uniform_bindless,
               instruction->texture_uniform_bindless
                  ? (texture_reg >> 7)
                  : !(instruction->live_after_mask & BITFIELD_BIT(texture_src)));
            if (has_samp_bindless) {
               unsigned sampler_reg = instruction->sampler_uniform_bindless
                                         ? instruction->sampler_index
                                         : phys[instruction->src[instruction->nr_srcs - 1]];
               if (!instruction->sampler_uniform_bindless &&
                   sampler_reg >= AGX_APPLE9_GPR_COUNT)
                  return false;
               wide[11] |= 0x01;
               wide[14] = 0x80;
               a9_patch_tex_bindless_samp(
                  wide, sampler_reg * 2, instruction->sampler_uniform_bindless,
                  instruction->sampler_uniform_bindless
                     ? (sampler_reg >> 7)
                     : !(instruction->live_after_mask & BITFIELD_BIT(instruction->nr_srcs - 1)));
            }
         }
         packed_init(packed, wide, sizeof(wide));
         return true;
      }
      packed_init(packed, bytes, sizeof(bytes));
      return true;
   }
   case AGX_APPLE9_VIR_IMAD:
      return pack_imad(instruction, phys, packed);
   case AGX_APPLE9_VIR_FSAT: {
      if (instruction->encoding == AGX_APPLE9_ENC_HALF_SAT) {
         if (instruction->nr_srcs != 1 || instruction->immediate ||
             instruction->alu_src_uniform_mask ||
             instruction->alu_src_immediate_mask ||
             instruction->src_abs_mask || instruction->src_neg_mask ||
             phys[instruction->dest] >= AGX_APPLE9_GPR_COUNT ||
             phys[instruction->src[0]] >= AGX_APPLE9_GPR_COUNT)
            return false;
         bool retain = !!(instruction->live_after_mask & 1u);
         a9_pack_half_sat(packed, phys[instruction->dest],
                          phys[instruction->src[0]], retain, !retain);
         return true;
      }
      struct agx_apple9_vir_instr clamp = *instruction;
      clamp.op = AGX_APPLE9_VIR_FADD_IMM;
      clamp.immediate = 0;
      clamp.saturate = true;
      return pack_float2_immediate(&clamp, phys, packed);
   }
   case AGX_APPLE9_VIR_FMA:
      return pack_fma(instruction, phys, packed, packed_layout);
   case AGX_APPLE9_VIR_SELECT:
      return pack_select(instruction, phys, packed);
   case AGX_APPLE9_VIR_PREDICATE_COMPARE:
      return pack_predicate_compare(instruction, phys, packed);
   case AGX_APPLE9_VIR_JMP_EXEC_ANY:
   case AGX_APPLE9_VIR_JMP_EXEC_NONE: {
      const bool any = instruction->op == AGX_APPLE9_VIR_JMP_EXEC_ANY;
      const enum agx_apple9_encoding expected =
         any ? AGX_APPLE9_ENC_JMP_EXEC_ANY : AGX_APPLE9_ENC_JMP_EXEC_NONE;
      if (instruction->encoding != expected || instruction->nr_srcs != 0)
         break;

      /* Compiler-authored branches fit in signed 32 bits. Sign-extension to
       * the architectural 48-bit start-relative displacement is explicit. */
      const int64_t displacement = (int32_t)instruction->immediate;
      return agx_apple9_pack_branch(any, displacement, packed);
   }
   default:
      break;
   }

fail:
   if (reason != NULL)
      *reason = "Apple9 packer cannot encode this virtual instruction";
   return false;
}

bool
agx_apple9_pack_branch(bool any, int64_t displacement,
                       struct agx_apple9_packed_instruction *packed)
{
   uint8_t bytes[10];
   if (!packed || !agx_apple9_encode_branch(bytes, any, displacement))
      return false;
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

/* Expand every remaining multi-instruction pseudo into 1-instruction hardware
 * VIR ops so every physical VIR instruction packs into at most 20 bytes. */
bool
agx_apple9_expand_pseudos(struct agx_apple9_vir_program *program,
                          const char **reason)
{
   if (reason)
      *reason = NULL;
   if (!program || !program->phys)
      return true;

   const uint8_t *phys = program->phys;
   agx_apple9_foreach_block(program, block) {
      agx_apple9_foreach_instr_in_block_safe(block, ins) {
         switch (ins->op) {
         case AGX_APPLE9_VIR_PACK_UNORM_4X8:
         case AGX_APPLE9_VIR_PACK_SNORM_4X8:
         case AGX_APPLE9_VIR_PACK_SRGB_4X8: {
            const bool srgb = ins->op == AGX_APPLE9_VIR_PACK_SRGB_4X8;
            const bool snorm = ins->op == AGX_APPLE9_VIR_PACK_SNORM_4X8;
            const enum agx_apple9_encoding expected =
               srgb ? AGX_APPLE9_ENC_PACK_SRGB_4X8
                    : snorm ? AGX_APPLE9_ENC_PACK_SNORM_4X8
                            : AGX_APPLE9_ENC_PACK_UNORM_4X8;
            if (ins->encoding != expected || ins->immediate ||
                ins->dest == AGX_APPLE9_VREG_INVALID ||
                ins->dest >= program->value_count ||
                agx_apple9_vir_dest_components(ins) != 1 ||
                ins->nr_srcs != 4 ||
                (ins->src_hi_mask & ~ins->src_half_mask)) {
               if (reason)
                  *reason = "Apple9 4x8 pack pseudo has an invalid contract";
               return false;
            }
            const unsigned dst = phys[ins->dest];
            if (dst >= AGX_APPLE9_GPR_COUNT) {
               if (reason)
                  *reason = "Apple9 4x8 pack destination exceeds GPR range";
               return false;
            }
            for (unsigned s = 0; s < 4; ++s) {
               if (ins->src[s] == AGX_APPLE9_VREG_INVALID ||
                   ins->src[s] >= program->value_count ||
                   phys[ins->src[s]] >= AGX_APPLE9_GPR_COUNT ||
                   phys[ins->src[s]] == dst) {
                  if (reason)
                     *reason = "Apple9 4x8 pack source is invalid or aliases destination";
                  return false;
               }
            }
            for (unsigned pair = 0; pair < 2; ++pair) {
               const uint8_t b9 = srgb ? (pair ? 0xa2u : 0x22u)
                                       : (snorm ? 0x62u : 0xc2u);
               uint16_t live_mask = 0;
               for (unsigned k = 0; k < 2; ++k) {
                  const unsigned s = 2 * pair + k;
                  bool keep = (ins->live_after_mask & BITFIELD_BIT(s)) != 0;
                  if (pair == 0 &&
                      (ins->src[s] == ins->src[2] || ins->src[s] == ins->src[3]))
                     keep = true;
                  if (keep)
                     live_mask |= BITFIELD_BIT(k);
               }
               struct agx_apple9_vir_instr part = {
                  .op = AGX_APPLE9_VIR_PACK_NORM_PART,
                  .encoding = AGX_APPLE9_ENC_PACK_NORM_PART,
                  .dest = ins->dest,
                  .dest_components = 1,
                  .nr_srcs = 2,
                  .src = {ins->src[2 * pair], ins->src[2 * pair + 1]},
                  .src_half_mask = (uint8_t)((ins->src_half_mask >> (2 * pair)) & 3u),
                  .src_hi_mask = (uint8_t)((ins->src_hi_mask >> (2 * pair)) & 3u),
                  .immediate = (pair << 8) | b9,
                  .live_after_mask = live_mask,
                  .scoreboard_slot = pair == 0 ? ins->scoreboard_slot
                                               : AGX_APPLE9_SCOREBOARD_SLOT_NONE,
                  .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
               };
               if (!agx_apple9_vir_insert_before(program, ins, &part)) {
                  if (reason)
                     *reason = "out of memory expanding Apple9 4x8 pack pseudo";
                  return false;
               }
            }
            agx_apple9_vir_remove(program, ins);
            break;
         }
         case AGX_APPLE9_VIR_PACK_HALF_2X16:
         case AGX_APPLE9_VIR_PACK_BFLOAT_2X16: {
            const bool bfloat = ins->op == AGX_APPLE9_VIR_PACK_BFLOAT_2X16;
            const enum agx_apple9_encoding expected =
               bfloat ? AGX_APPLE9_ENC_PACK_BFLOAT_2X16
                      : AGX_APPLE9_ENC_PACK_HALF_2X16;
            if (ins->encoding != expected || ins->immediate ||
                ins->dest == AGX_APPLE9_VREG_INVALID ||
                ins->dest >= program->value_count ||
                ins->nr_srcs != 2 ||
                ins->src[0] == AGX_APPLE9_VREG_INVALID ||
                ins->src[0] >= program->value_count ||
                ins->src[1] == AGX_APPLE9_VREG_INVALID ||
                ins->src[1] >= program->value_count) {
               if (reason)
                  *reason = "Apple9 2x16 pack pseudo has an invalid contract";
               return false;
            }
            const unsigned dst = phys[ins->dest];
            if (dst >= AGX_APPLE9_GPR_COUNT ||
                phys[ins->src[0]] >= AGX_APPLE9_GPR_COUNT ||
                phys[ins->src[1]] >= AGX_APPLE9_GPR_COUNT ||
                phys[ins->src[0]] == dst || phys[ins->src[1]] == dst) {
               if (reason)
                  *reason = "Apple9 2x16 pack operand is invalid or aliases destination";
               return false;
            }
            for (unsigned s = 0; s < 2; ++s) {
               const bool keep =
                  (ins->live_after_mask & BITFIELD_BIT(s)) ||
                  (s == 0 && ins->src[0] == ins->src[1]);
               struct agx_apple9_vir_instr part = {
                  .op = AGX_APPLE9_VIR_HALF_CONV,
                  .encoding = bfloat ? AGX_APPLE9_ENC_BFLOAT_CONV
                                     : AGX_APPLE9_ENC_HALF_CONV,
                  .dest = ins->dest,
                  .dest_components = 1,
                  .nr_srcs = 1,
                  .src = {ins->src[s]},
                  .immediate = (bfloat ? AGX_APPLE9_HALF_CONV_BFLOAT : 0u) |
                               (s ? AGX_APPLE9_HALF_CONV_DST_HI : 0u),
                  .live_after_mask = keep ? 1u : 0u,
                  .scoreboard_slot = s == 0 ? ins->scoreboard_slot
                                            : AGX_APPLE9_SCOREBOARD_SLOT_NONE,
                  .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
               };
               if (!agx_apple9_vir_insert_before(program, ins, &part)) {
                  if (reason)
                     *reason = "out of memory expanding Apple9 2x16 pack pseudo";
                  return false;
               }
            }
            agx_apple9_vir_remove(program, ins);
            break;
         }
         case AGX_APPLE9_VIR_F2F16:
         case AGX_APPLE9_VIR_F2BF: {
            const bool bfloat = ins->op == AGX_APPLE9_VIR_F2BF;
            const enum agx_apple9_encoding expected =
               bfloat ? AGX_APPLE9_ENC_FLOAT_TO_BFLOAT_ZEXT
                      : AGX_APPLE9_ENC_FLOAT_TO_HALF_ZEXT;
            if (ins->encoding != expected || ins->immediate ||
                ins->dest == AGX_APPLE9_VREG_INVALID ||
                ins->dest >= program->value_count ||
                ins->nr_srcs != 1 ||
                ins->src[0] == AGX_APPLE9_VREG_INVALID ||
                ins->src[0] >= program->value_count ||
                phys[ins->dest] >= AGX_APPLE9_GPR_COUNT ||
                phys[ins->src[0]] >= AGX_APPLE9_GPR_COUNT) {
               if (reason)
                  *reason = "Apple9 narrow float conversion has an invalid contract";
               return false;
            }
            struct agx_apple9_vir_instr conv = {
               .op = AGX_APPLE9_VIR_HALF_CONV,
               .encoding = bfloat ? AGX_APPLE9_ENC_BFLOAT_CONV
                                  : AGX_APPLE9_ENC_HALF_CONV,
               .dest = ins->dest,
               .dest_components = 1,
               .nr_srcs = 1,
               .src = {ins->src[0]},
               .immediate = bfloat ? AGX_APPLE9_HALF_CONV_BFLOAT : 0u,
               .live_after_mask = ins->live_after_mask & 1u,
               .scoreboard_slot = ins->scoreboard_slot,
               .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
            };
            struct agx_apple9_vir_instr zero_hi = {
               .op = AGX_APPLE9_VIR_ZERO_HI16,
               .encoding = AGX_APPLE9_ENC_ZERO_HI16,
               .dest = ins->dest,
               .dest_components = 1,
               .nr_srcs = 0,
               .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
               .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
            };
            if (!agx_apple9_vir_insert_before(program, ins, &conv) ||
                !agx_apple9_vir_insert_before(program, ins, &zero_hi)) {
               if (reason)
                  *reason = "out of memory expanding Apple9 narrow float conversion";
               return false;
            }
            agx_apple9_vir_remove(program, ins);
            break;
         }
         case AGX_APPLE9_VIR_GET_SR: {
            if (ins->encoding != AGX_APPLE9_ENC_GET_SR_ZEXT16)
               break;
            if (ins->nr_srcs || ins->dest == AGX_APPLE9_VREG_INVALID ||
                ins->dest >= program->value_count ||
                phys[ins->dest] >= AGX_APPLE9_GPR_COUNT) {
               if (reason)
                  *reason = "Apple9 16-bit GET_SR pseudo has an invalid contract";
               return false;
            }
            struct agx_apple9_vir_instr sr16 = {
               .op = AGX_APPLE9_VIR_GET_SR,
               .encoding = AGX_APPLE9_ENC_GET_SR16,
               .dest = ins->dest,
               .dest_components = 1,
               .nr_srcs = 0,
               .immediate = ins->immediate & 0xffu,
               .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
               .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
            };
            struct agx_apple9_vir_instr zero_hi = {
               .op = AGX_APPLE9_VIR_ZERO_HI16,
               .encoding = AGX_APPLE9_ENC_ZERO_HI16,
               .dest = ins->dest,
               .dest_components = 1,
               .nr_srcs = 0,
               .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
               .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
            };
            if (!agx_apple9_vir_insert_before(program, ins, &sr16) ||
                !agx_apple9_vir_insert_before(program, ins, &zero_hi)) {
               if (reason)
                  *reason = "out of memory expanding Apple9 16-bit GET_SR pseudo";
               return false;
            }
            agx_apple9_vir_remove(program, ins);
            break;
         }
         case AGX_APPLE9_VIR_PUBLICATION_TUPLE: {
            if (ins->dest == AGX_APPLE9_VREG_INVALID ||
                ins->dest >= program->value_count) {
               if (reason)
                  *reason = "Apple9 publication tuple has an invalid destination";
               return false;
            }
            const unsigned base = phys[ins->dest];
            if (ins->encoding == AGX_APPLE9_ENC_PUBLICATION_PAIR) {
               const bool split = ins->immediate != 0;
               const unsigned moves = split ? 1 : 2;
               if (ins->nr_srcs != 2 || ins->dest_components != 2 ||
                   base > AGX_APPLE9_PUBLICATION_COUNT - 2 || (base & 1u) ||
                   ins->dest + 1 >= program->value_count ||
                   phys[ins->dest + 1] != base + 1 ||
                   (split && ins->src[0] != ins->src[1])) {
                  if (reason)
                     *reason = "Apple9 publication pair has an invalid contract";
                  return false;
               }
               for (unsigned c = 0; c < moves; ++c) {
                  const unsigned source = ins->src[c];
                  if (source == AGX_APPLE9_VREG_INVALID ||
                      source >= program->value_count ||
                      phys[source] >= AGX_APPLE9_GPR_COUNT) {
                     if (reason)
                        *reason = "Apple9 publication pair source is invalid";
                     return false;
                  }
                  const bool keep =
                     (ins->live_after_mask & (1u << c)) ||
                     (c == 0 && ins->src[1] == source &&
                      (!split || (ins->live_after_mask & 2u)));
                  struct agx_apple9_vir_instr mov = {
                     .op = AGX_APPLE9_VIR_PUB_MOV,
                     .encoding = AGX_APPLE9_ENC_PUB_MOV,
                     .dest = ins->dest + c,
                     .dest_components = split ? 2 : 1,
                     .nr_srcs = 1,
                     .src = {source},
                     .immediate = split ? AGX_APPLE9_PUB_MOV_PAIR_SPLIT
                                        : AGX_APPLE9_PUB_MOV_PAIR_LANE_MAJOR,
                     .live_after_mask = keep ? 1u : 0u,
                     .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
                     .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
                  };
                  if (!agx_apple9_vir_insert_before(program, ins, &mov)) {
                     if (reason)
                        *reason = "out of memory expanding Apple9 publication pair";
                     return false;
                  }
               }
               agx_apple9_vir_remove(program, ins);
               break;
            }
            if (ins->encoding == AGX_APPLE9_ENC_TEXTURE_COORDS) {
               if (ins->nr_srcs != 3 || ins->dest_components != 2 ||
                   base > AGX_APPLE9_PUBLICATION_COUNT - 2 || (base & 1u) ||
                   ins->dest + 1 >= program->value_count ||
                   phys[ins->dest + 1] != base + 1) {
                  if (reason)
                     *reason = "Apple9 texture coords tuple has an invalid contract";
                  return false;
               }
               for (unsigned c = 0; c < 2; ++c) {
                  struct agx_apple9_vir_instr mul = {
                     .op = AGX_APPLE9_VIR_FMUL,
                     .encoding = AGX_APPLE9_ENC_FLOAT2_EXPORT,
                     .dest = ins->dest + c,
                     .dest_components = 1,
                     .nr_srcs = 2,
                     .src = {ins->src[c], ins->src[2]},
                     .live_after_mask =
                        ((ins->live_after_mask >> c) & 1u) |
                        ((c == 0 || (ins->live_after_mask & 4u)) ? 2u : 0u),
                     .param_export = true,
                     .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
                     .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
                  };
                  if (!agx_apple9_vir_insert_before(program, ins, &mul)) {
                     if (reason)
                        *reason = "out of memory expanding Apple9 texture coords";
                     return false;
                  }
               }
               agx_apple9_vir_remove(program, ins);
               break;
            }
            static const struct {
               enum agx_apple9_encoding enc;
               uint8_t count, comps, max_base, align_mask, skip_at, skip_len;
               bool slot1_hazard;
            } pub_layouts[] = {
               {AGX_APPLE9_ENC_BLOCK_STORE_PARAMS,                  3,  4, 252,  3, 255, 0, false},
               {AGX_APPLE9_ENC_BLOCK_STORE_EXTENDED_PARAMS,         4,  4, 252,  3, 255, 0, false},
               {AGX_APPLE9_ENC_TEXTURE_LOD_PARAMS,                  3,  4, 252,  3,   2, 1, false},
               {AGX_APPLE9_ENC_TEXTURE_VOLUME_PARAMS,               4,  4, 252,  3, 255, 0, false},
               {AGX_APPLE9_ENC_TEXTURE_GRAD_PARAMS,                 6,  8, 248,  3,   2, 2, false},
               {AGX_APPLE9_ENC_TEXTURE_GRAD_ARRAY_PARAMS,           8,  8, 248,  3, 255, 0, false},
               {AGX_APPLE9_ENC_TEXTURE_GRAD_VOLUME_PARAMS,          9, 16, 240, 15,   3, 1, false},
               {AGX_APPLE9_ENC_TEXTURE_GRAD_VOLUME_MIN_LOD_PARAMS, 10, 16, 240, 15, 255, 0, false},
               {AGX_APPLE9_ENC_IMAGE_WRITE_PARAMS,                  8,  8, 248,  7, 255, 0, true},
               {AGX_APPLE9_ENC_IMAGE_WRITE_PARAMS_16,               4,  4, 252,  3, 255, 0, true},
               {AGX_APPLE9_ENC_IMAGE_WRITE_PARAMS_2D,               6,  8, 248,  7,   4, 2, true},
               {AGX_APPLE9_ENC_TEXTURE_COORDS_MOV,                  2,  2, 254,  1, 255, 0, false},
               {AGX_APPLE9_ENC_LOGIC_EXPORT,                        1,  1, 255,  0, 255, 0, false},
            };
            bool matched = false;
            for (unsigned li = 0; li < ARRAY_SIZE(pub_layouts); ++li) {
               if (pub_layouts[li].enc != ins->encoding)
                  continue;
               matched = true;
               if (ins->nr_srcs != pub_layouts[li].count ||
                   ins->dest_components != pub_layouts[li].comps ||
                   ins->producer_scoreboard_slot !=
                      AGX_APPLE9_SCOREBOARD_SLOT_NONE ||
                   ins->scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE ||
                   base > pub_layouts[li].max_base ||
                   (base & pub_layouts[li].align_mask)) {
                  if (reason)
                     *reason = "Apple9 publication tuple violates its layout contract";
                  return false;
               }
               for (unsigned c = 0; c < pub_layouts[li].count; ++c) {
                  const unsigned source = ins->src[c];
                  const unsigned component =
                     c >= pub_layouts[li].skip_at ? c + pub_layouts[li].skip_len : c;
                  if (source == AGX_APPLE9_VREG_INVALID ||
                      source >= program->value_count ||
                      phys[source] >= AGX_APPLE9_GPR_COUNT ||
                      ins->dest + component >= program->value_count ||
                      phys[ins->dest + component] != base + component ||
                      base + component >= AGX_APPLE9_PUBLICATION_COUNT) {
                     if (reason)
                        *reason = "Apple9 publication tuple operand is out of range";
                     return false;
                  }
                  bool keep = (ins->live_after_mask & (1u << c)) != 0;
                  for (unsigned j = c + 1; j < ins->nr_srcs; ++j)
                     keep |= (ins->src[j] == source);
                  struct agx_apple9_vir_instr mov = {
                     .op = AGX_APPLE9_VIR_PUB_MOV,
                     .encoding = AGX_APPLE9_ENC_PUB_MOV,
                     .dest = ins->dest + component,
                     .dest_components = 1,
                     .nr_srcs = 1,
                     .src = {source},
                     .immediate = AGX_APPLE9_PUB_MOV_NORMAL |
                                  (pub_layouts[li].slot1_hazard
                                      ? AGX_APPLE9_PUB_MOV_SLOT1_HAZARD
                                      : 0u),
                     .live_after_mask = keep ? 1u : 0u,
                     .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
                     .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
                  };
                  if (!agx_apple9_vir_insert_before(program, ins, &mov)) {
                     if (reason)
                        *reason = "out of memory expanding Apple9 publication tuple";
                     return false;
                  }
               }
               agx_apple9_vir_remove(program, ins);
               break;
            }
            if (!matched) {
               if (reason)
                  *reason = "Apple9 publication tuple has an unsupported encoding";
               return false;
            }
            break;
         }
         default:
            break;
         }
      }
   }
   return true;
}

bool
agx_apple9_pack_vir_instruction(const struct agx_apple9_vir_instr *instruction,
                                const uint8_t *phys,
                                struct agx_apple9_packed_instruction *packed,
                                const char **reason)
{
   if (reason != NULL)
      *reason = NULL;

   if (!instruction || !packed)
      return false;

   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info(instruction->op);
   if (!info) {
      if (reason)
         *reason = "Apple9 instruction has an out-of-range opcode";
      return false;
   }

   if (instruction->encoding != AGX_APPLE9_ENC_PSEUDO &&
       instruction->encoding >= AGX_APPLE9_ENC_COUNT) {
      if (reason != NULL)
         *reason = "Apple9 instruction has an out-of-range encoding";
      return false;
   }

   if ((instruction->alu_src_uniform_mask & ~info->inline_uniform_mask) ||
       (instruction->alu_src_immediate_mask & ~info->inline_immediate_mask) ||
       (instruction->alu_src_uniform_mask & instruction->alu_src_immediate_mask)) {
      if (reason)
         *reason = "Apple9 operation does not admit inline ALU operands";
      return false;
   }

   /* Integer add/subtract and multiply-add, floating add/multiply and FMA,
    * and mesh control encode half sources; a slot cannot be both half-selected
    * and inline uniform/immediate. */
   if ((instruction->src_half_mask & ~info->half_src_mask) ||
       (instruction->src_hi_mask & ~info->half_src_hi_mask) ||
       (instruction->src_sext_mask & ~info->half_src_sext_mask) ||
       (instruction->src_half_mask &
        (instruction->alu_src_uniform_mask | instruction->alu_src_immediate_mask))) {
      if (reason)
         *reason = "Apple9 operation does not take half-register sources";
      return false;
   }

   const bool int_add_sat =
      (info->props & AGX_APPLE9_VIR_PROP_INT_ADD_SAT) &&
      instruction->encoding == AGX_APPLE9_ENC_INT_ADD_EXTENDED;
   if (instruction->saturate && !agx_apple9_supports_saturate(instruction) &&
       !int_add_sat) {
      if (reason)
         *reason = "Apple9 operation has no supported saturation modifier";
      return false;
   }

   if (info->fixed_encoding != AGX_APPLE9_ENC_PSEUDO &&
       instruction->encoding != info->fixed_encoding) {
      if (reason != NULL)
         *reason = "Apple9 packer cannot encode this virtual instruction";
      return false;
   }

   if (instruction->encoding != AGX_APPLE9_ENC_PSEUDO) {
      const struct agx_apple9_encoding_info *enc_info =
         agx_apple9_encoding_info(instruction->encoding);
      if ((instruction->alu_src_uniform_mask & ~enc_info->uniform_src_mask) ||
          (instruction->alu_src_immediate_mask & ~enc_info->immediate_src_mask)) {
         if (reason)
            *reason = "Apple9 operation does not admit inline ALU operands";
         return false;
      }
      if ((instruction->src_half_mask & ~enc_info->half_src_mask) ||
          (instruction->src_hi_mask & ~enc_info->half_src_hi_mask) ||
          (instruction->src_sext_mask & ~enc_info->half_src_sext_mask)) {
         if (reason)
            *reason = "Apple9 operation does not take half-register sources";
         return false;
      }
   }

   const enum agx_apple9_dependency_layout layout =
      instruction->encoding == AGX_APPLE9_ENC_PSEUDO
         ? AGX_APPLE9_DEPENDENCY_NONE
         : agx_apple9_encoding_info(instruction->encoding)->dependency_layout;
   if (!agx_apple9_dependency_slot_valid(layout, instruction->scoreboard_slot)) {
      if (reason != NULL)
         *reason =
            "Apple9 instruction dependency does not fit its encoding layout";
      return false;
   }

   enum agx_apple9_dependency_layout packed_layout = layout;
   if (!pack_vir_instruction_body(instruction, phys, packed, &packed_layout,
                                  reason))
      return false;

   if (!apple9_pack_dependency(packed->bytes, packed->length, packed_layout,
                               instruction->scoreboard_slot)) {
      if (reason != NULL)
         *reason = "Apple9 could not encode the instruction dependency";
      return false;
   }

   return true;
}
