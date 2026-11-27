/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple9_ir_priv.h"
#include "agx_apple9_builder.h"
#include "agx_apple9_vir_table.h"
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

unsigned
agx_apple9_vir_opcode_count(void)
{
   return AGX_APPLE9_VIR_OPCODE_COUNT;
}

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

bool
agx_apple9_vir_alloc_srcs(struct agx_apple9_vir_instr *I, unsigned nr_srcs)
{
   if (!I || nr_srcs > UINT16_MAX)
      return false;

   free(I->ext_srcs);
   I->ext_srcs = NULL;
   memset(I->srcs, 0, sizeof(I->srcs));
   I->nr_srcs = 0;

   if (nr_srcs <= A9_INLINE_SRCS) {
      I->nr_srcs = (uint16_t)nr_srcs;
      return true;
   }

   I->ext_srcs = calloc(nr_srcs, sizeof(*I->ext_srcs));
   if (!I->ext_srcs)
      return false;
   I->nr_srcs = (uint16_t)nr_srcs;
   return true;
}

bool
agx_apple9_vir_push_src(struct agx_apple9_vir_instr *I, struct a9_src src)
{
   if (!I || I->nr_srcs == UINT16_MAX)
      return false;
   unsigned next = I->nr_srcs + 1u;
   if (!I->ext_srcs && next <= A9_INLINE_SRCS) {
      I->srcs[I->nr_srcs++] = src;
      return true;
   }
   bool was_inline = !I->ext_srcs;
   struct a9_src *arr = realloc(I->ext_srcs, next * sizeof(*arr));
   if (!arr)
      return false;
   if (was_inline) {
      memcpy(arr, I->srcs, I->nr_srcs * sizeof(*arr));
      memset(I->srcs, 0, sizeof(I->srcs));
   }
   arr[I->nr_srcs++] = src;
   I->ext_srcs = arr;
   return true;
}

bool
agx_apple9_vir_copy_instr(struct agx_apple9_vir_instr *dst,
                          const struct agx_apple9_vir_instr *src)
{
   struct a9_src *ext = NULL;
   const struct a9_src *s_arr = src->ext_srcs ? src->ext_srcs : src->srcs;
   if (src->nr_srcs > A9_INLINE_SRCS) {
      ext = malloc(src->nr_srcs * sizeof(*ext));
      if (!ext)
         return false;
      memcpy(ext, s_arr, src->nr_srcs * sizeof(*ext));
   }
   free(dst->ext_srcs);
   *dst = *src;
   if (ext) {
      dst->ext_srcs = ext;
      memset(dst->srcs, 0, sizeof(dst->srcs));
   } else {
      dst->ext_srcs = NULL;
      if (src->ext_srcs) {
         memset(dst->srcs, 0, sizeof(dst->srcs));
         if (src->nr_srcs)
            memcpy(dst->srcs, s_arr, src->nr_srcs * sizeof(*dst->srcs));
      }
   }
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
   if (!agx_apple9_vir_copy_instr(&node->instruction, ins)) {
      free(node);
      program->oom = true;
      return NULL;
   }
   node->block = next->block;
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
      free(node->instruction.ext_srcs);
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
}

void
agx_apple9_vir_finish(struct agx_apple9_vir_program *program)
{
   for (struct agx_apple9_block *b = program->allocated_blocks, *next; b; b = next) {
      next = b->allocated_next;
      list_for_each_entry_safe(struct apple9_instruction_node, node, &b->instructions, link) {
         list_del(&node->link);
         free(node->instruction.ext_srcs);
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
   dst->max_phys = apple9_dup(src->max_phys, src->value_count);
   dst->value_capacity = dst->max_phys ? src->value_count : 0;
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
             (!src->value_count || dst->max_phys) &&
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
         if (node->instruction.ext_srcs) {
            copy->instruction.ext_srcs = apple9_dup(
               node->instruction.ext_srcs,
               node->instruction.nr_srcs * sizeof(*node->instruction.ext_srcs));
            ok &= copy->instruction.ext_srcs != NULL;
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
         if (agx_apple9_vir_has_branch_target(I->op))
            I->u.cf.branch_target = MAP(I->u.cf.branch_target);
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
   uint8_t *maximum = realloc(program->max_phys, capacity);
   if (maximum == NULL) {
      program->oom = true;
      return false;
   }
   program->max_phys = maximum;
   program->value_capacity = capacity;
   return true;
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
a9_emit_srcs(struct agx_apple9_vir_program *program,
             enum agx_apple9_vir_opcode op, unsigned dest_components,
             const struct a9_src *src, unsigned nr_srcs, uint32_t immediate)
{
   if (program == NULL || dest_components > UINT8_MAX ||
       nr_srcs > AGX_APPLE9_MAX_VIR_SRCS || (nr_srcs && src == NULL))
      return NULL;

   const uint32_t dest = dest_components ? program->value_count : 0u;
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
      .op = (uint16_t)op,
      .dst = dest_components ? a9_dst_ssa(dest, (uint8_t)dest_components)
                             : a9_dst_none(),
      .immediate = immediate,
   };
   if (nr_srcs && !agx_apple9_vir_alloc_srcs(instruction, nr_srcs)) {
      agx_apple9_vir_remove(program, instruction);
      if (dest_components)
         program->value_count = dest;
      program->oom = true;
      return NULL;
   }
   if (dest_components && op == AGX_APPLE9_VIR_DEVICE_LOAD)
      instruction->u.mem.index_shift = 2;
   for (unsigned i = 0; i < nr_srcs; ++i)
      *a9_src_ptr(instruction, i) = src[i];
   return instruction;
}

struct agx_apple9_vir_instr *
a9_emit_raw(struct agx_apple9_vir_program *program,
            enum agx_apple9_vir_opcode op, unsigned dest_components,
            const uint32_t *src, unsigned nr_srcs, uint32_t immediate)
{
   if (nr_srcs > AGX_APPLE9_MAX_VIR_SRCS || (nr_srcs && src == NULL))
      return NULL;
   struct a9_src tagged[AGX_APPLE9_MAX_VIR_SRCS];
   for (unsigned i = 0; i < nr_srcs; ++i)
      tagged[i] = src[i] == AGX_APPLE9_VREG_INVALID ? a9_src_none()
                                                    : a9_ssa(src[i]);
   return a9_emit_srcs(program, op, dest_components, nr_srcs ? tagged : NULL,
                       nr_srcs, immediate);
}

uint32_t
agx_apple9_vir_emit(struct agx_apple9_vir_program *program,
                    enum agx_apple9_vir_opcode op, const uint32_t *src,
                    unsigned nr_srcs, uint32_t immediate)
{
   assert(nr_srcs <= AGX_APPLE9_MAX_VIR_SRCS);
   struct agx_apple9_vir_instr *ins =
      a9_emit_raw(program, op, 1, src, nr_srcs, immediate);
   return ins ? ins->dst.value : AGX_APPLE9_VREG_INVALID;
}

bool
agx_apple9_vir_emit_side_effect(struct agx_apple9_vir_program *program,
                                enum agx_apple9_vir_opcode op,
                                const uint32_t *src, unsigned nr_srcs,
                                uint32_t immediate)
{
   return a9_emit_raw(program, op, 0, src, nr_srcs, immediate) != NULL;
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
         if (call || I->u.cf.branch_target)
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
         if (call && ((agx_apple9_vir_has_branch_target(I->op) &&
                       I->u.cf.branch_target) ||
                      I->op == AGX_APPLE9_VIR_HALT ||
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
            node->instruction.u.cf.branch_target = callee;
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
   struct agx_apple9_vir_instr *ins =
      a9_emit_raw(program, AGX_APPLE9_VIR_DEVICE_LOAD, gprs, &index, 1, binding);
   if (!ins)
      return AGX_APPLE9_VREG_INVALID;

   ins->u.mem.device_load_flags = contract->flags;
   ins->u.mem.device_load_index_kind = contract->index_kind;
   ins->producer_scoreboard_slot = contract->scoreboard_slot;
   if (bits == 16) {
      ins->u.mem.bits = 16;
      ins->u.mem.components = components;
      ins->u.mem.index_shift = components == 4 ? 3 : 2;
   } else if (components > 1) {
      ins->u.mem.index_shift = components == 2 ? 3 : 4;
   }
   return ins->dst.value;
}

const struct agx_apple9_pub_layout_info *
agx_apple9_pub_layout_info(enum agx_apple9_pub_layout layout)
{
   static const struct agx_apple9_pub_layout_info table[AGX_APPLE9_PUB_LAYOUT_COUNT] = {
      [AGX_APPLE9_PUB_LAYOUT_SINGLE] = {
         .count = 1, .comps = 1, .max_base = 255, .align = 1,
         .skip_at = 255, .skip_len = 0, .compact_bound = 32,
         .is_tex = true, .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_PAIR] = {
         .count = 2, .comps = 2, .max_base = 254, .align = 2,
         .skip_at = 255, .skip_len = 0, .compact_bound = 255,
      },
      [AGX_APPLE9_PUB_LAYOUT_BLOCK_STORE] = {
         .count = 3, .comps = 4, .max_base = 252, .align = 4,
         .skip_at = 255, .skip_len = 0, .compact_bound = 64,
         .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_BLOCK_STORE_EXTENDED] = {
         .count = 4, .comps = 4, .max_base = 252, .align = 4,
         .skip_at = 255, .skip_len = 0, .compact_bound = 64,
         .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE] = {
         .count = 8, .comps = 8, .max_base = 248, .align = 8,
         .skip_at = 255, .skip_len = 0, .compact_bound = 64,
         .slot1_hazard = true, .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE_16] = {
         .count = 4, .comps = 4, .max_base = 252, .align = 4,
         .skip_at = 255, .skip_len = 0, .compact_bound = 64,
         .slot1_hazard = true, .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE_2D] = {
         .count = 6, .comps = 8, .max_base = 248, .align = 8,
         .skip_at = 4, .skip_len = 2, .compact_bound = 64,
         .slot1_hazard = true, .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_TEXTURE_COORDS] = {
         .count = 3, .comps = 2, .max_base = 254, .align = 2,
         .skip_at = 255, .skip_len = 0, .compact_bound = 32,
         .is_tex = true, .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_TEXTURE_COORDS_MOV] = {
         .count = 2, .comps = 2, .max_base = 254, .align = 2,
         .skip_at = 255, .skip_len = 0, .compact_bound = 32,
         .is_tex = true, .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_TEXTURE_LOD] = {
         .count = 3, .comps = 4, .max_base = 252, .align = 4,
         .skip_at = 2, .skip_len = 1, .compact_bound = 32,
         .is_tex = true, .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_TEXTURE_VOLUME] = {
         .count = 4, .comps = 4, .max_base = 252, .align = 4,
         .skip_at = 255, .skip_len = 0, .compact_bound = 32,
         .is_tex = true, .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD] = {
         .count = 6, .comps = 8, .max_base = 248, .align = 4,
         .skip_at = 2, .skip_len = 2, .compact_bound = 32,
         .is_tex = true, .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD_ARRAY] = {
         .count = 8, .comps = 8, .max_base = 248, .align = 4,
         .skip_at = 255, .skip_len = 0, .compact_bound = 32,
         .is_tex = true, .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD_VOLUME] = {
         .count = 9, .comps = 16, .max_base = 240, .align = 16,
         .skip_at = 3, .skip_len = 1, .compact_bound = 32,
         .is_tex = true, .rotate = true,
      },
      [AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD_VOLUME_MIN_LOD] = {
         .count = 10, .comps = 16, .max_base = 240, .align = 16,
         .skip_at = 255, .skip_len = 0, .compact_bound = 32,
         .is_tex = true, .rotate = true,
      },
   };
   if (layout <= AGX_APPLE9_PUB_LAYOUT_NONE ||
       layout >= AGX_APPLE9_PUB_LAYOUT_COUNT)
      return NULL;
   return &table[layout];
}

uint32_t
a9_emit_tex(struct agx_apple9_vir_program *program,
            const struct a9_tex_desc *desc)
{
   if (!program || !desc || desc->texture >= AGX_APPLE9_GRAPHICS_MAX_TEXTURES ||
       desc->sampler >= AGX_APPLE9_GRAPHICS_MAX_SAMPLERS ||
       desc->dimension >= AGX_APPLE9_TEXTURE_DIM_COUNT ||
       !agx_apple9_pub_layout_info(desc->pub_layout) ||
       desc->pub_comps == 0 || desc->nr_pub_srcs > ARRAY_SIZE(desc->pub_srcs) ||
       !a9_srcs_valid(program, desc->pub_srcs, desc->nr_pub_srcs))
      return AGX_APPLE9_VREG_INVALID;

   const unsigned nr_sample_srcs =
      desc->sample_nr_srcs ? desc->sample_nr_srcs : desc->pub_comps;
   if (nr_sample_srcs > AGX_APPLE9_MAX_VIR_SRCS ||
       nr_sample_srcs > desc->pub_comps)
      return AGX_APPLE9_VREG_INVALID;

   struct agx_apple9_vir_instr *pub =
      a9_emit_raw(program, AGX_APPLE9_VIR_PUBLICATION_TUPLE, desc->pub_comps,
                  desc->pub_srcs, desc->nr_pub_srcs, 0);
   if (!pub)
      return AGX_APPLE9_VREG_INVALID;
   pub->u.pub.layout = desc->pub_layout;

   uint32_t sample_srcs[AGX_APPLE9_MAX_VIR_SRCS];
   for (unsigned i = 0; i < nr_sample_srcs; ++i)
      sample_srcs[i] = pub->dst.value + i;

   struct agx_apple9_vir_instr *sample =
      a9_emit_raw(program, AGX_APPLE9_VIR_TEXTURE_SAMPLE, 4, sample_srcs,
                  nr_sample_srcs, desc->immediate);
   if (!sample) {
      uint32_t pub_dest = pub->dst.value;
      agx_apple9_vir_remove(program, pub);
      program->value_count = pub_dest;
      return AGX_APPLE9_VREG_INVALID;
   }

   sample->u.tex.form = desc->texture_form;
   sample->u.tex.texture_index = desc->texture;
   sample->u.tex.sampler_index = desc->sampler;
   sample->u.tex.dimension = desc->dimension;
   sample->u.tex.shadow = desc->shadow;
   sample->u.tex.min_lod = desc->min_lod;
   sample->u.tex.multisampled = desc->multisampled;
   sample->u.tex.fetch = desc->fetch;
   sample->u.tex.imm_lod = desc->imm_lod;
   sample->u.tex.imm_lod_uq4_2 = desc->imm_lod ? desc->imm_lod_uq4_2 : 0;
   sample->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_1;
   return sample->dst.value;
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
      .pub_layout = volume_block
                       ? (min_lod ? AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD_VOLUME_MIN_LOD
                                  : AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD_VOLUME)
                    : extended ? AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD_ARRAY
                               : AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD,
      .texture_form = AGX_APPLE9_TEX_FORM_GRAD,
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
                                   unsigned bits, bool integer)
{
   unsigned coord_count = dimension == 0 ? 2 : 3;
   unsigned data_count = bits == 16 ? 2 : 4;
   if (!program || index >= program->value_count || dimension > 3 ||
       (bits != 16 && bits != 32) || !a9_srcs_valid(program, coords, coord_count) ||
       !a9_srcs_valid(program, data, data_count))
      return false;

   uint32_t zero = agx_apple9_vir_emit(program, AGX_APPLE9_VIR_IMM, NULL, 0, 0);
   uint32_t pair_src[] = {index, zero};
   uint32_t pair = agx_apple9_vir_emit_collect(program, pair_src, 2);
   if (pair == AGX_APPLE9_VREG_INVALID)
      return false;

   uint32_t pub_srcs[8];
   unsigned nr_pub = 8;
   enum agx_apple9_pub_layout pub_layout = AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE;
   if (dimension == 0 && bits == 16) {
      pub_layout = AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE_16;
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
      pub_layout = AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE_2D;
      nr_pub = 6;
      pub_srcs[0] = coords[0]; pub_srcs[1] = coords[1];
      pub_srcs[2] = data[0];   pub_srcs[3] = data[1];
      pub_srcs[4] = data[2];   pub_srcs[5] = data[3];
   }

   const unsigned pub_comps =
      pub_layout == AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE_16 ? 4u : 8u;
   struct agx_apple9_vir_instr *pub =
      a9_emit_raw(program, AGX_APPLE9_VIR_PUBLICATION_TUPLE, pub_comps,
                  pub_srcs, nr_pub, 0);
   if (!pub)
      return false;
   pub->u.pub.layout = pub_layout;

   uint32_t sources[10];
   for (unsigned i = 0; i < pub_comps; ++i)
      sources[i] = pub->dst.value + i;
   sources[pub_comps] = pair;
   sources[pub_comps + 1] = pair + 1;
   struct agx_apple9_vir_instr *store =
      a9_emit_raw(program, AGX_APPLE9_VIR_IMAGE_STORE, 0, sources,
                  pub_comps + 2u, integer);
   if (!store)
      return false;
   store->u.tex.dimension = dimension;
   store->u.tex.image_bits = bits == 16 ? 16 : 0;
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
      gprs, &index, 1, imm);
   if (!ins)
      return AGX_APPLE9_VREG_INVALID;
   ins->u.mem.bits = bits == 32 ? 0 : bits;
   ins->u.mem.components = components;
   ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
   ins->scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
   return ins->dst.value;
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
      0, srcs, gprs + 1, imm);
   if (!ins)
      return false;
   ins->u.mem.bits = bits == 32 ? 0 : bits;
   ins->u.mem.components = components;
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
   return a9_alu1(program, AGX_APPLE9_VIR_SUBGROUP_REDUCE, src, imm);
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
      fields[2] = agx_apple9_vir_emit(program, AGX_APPLE9_VIR_IMM, NULL, 0, 0);
      if (fields[2] == AGX_APPLE9_VREG_INVALID)
         return false;
   }
   struct agx_apple9_vir_instr *pub = a9_emit_raw(
      program, AGX_APPLE9_VIR_PUBLICATION_TUPLE, 4, fields, count, 0);
   if (!pub)
      return false;
   pub->u.pub.layout = extended ? AGX_APPLE9_PUB_LAYOUT_BLOCK_STORE_EXTENDED
                              : AGX_APPLE9_PUB_LAYOUT_BLOCK_STORE;
   uint32_t sources[] = {pub->dst.value, pub->dst.value + 1,
                         pub->dst.value + 2, pub->dst.value + 3};
   struct agx_apple9_vir_instr *store = a9_emit_raw(
      program, AGX_APPLE9_VIR_BLOCK_IMAGE_STORE, 0, sources, count, format);
   if (!store)
      return false;
   store->u.tex.texture_index = image;
   store->u.tex.dimension = array ? 2 : 0;
   store->u.tex.multisampled = multisampled;
   store->u.tex.sample_zero = sample_zero;
   struct agx_apple9_vir_instr *fence =
      a9_emit_raw(program, AGX_APPLE9_VIR_TILE_FENCE, 0, NULL, 0, 0x300);
   if (!fence)
      return false;
   fence->u.fence.block_store = true;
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
      assert(sample->dst.value + 4 == program->value_count);
      if (!agx_apple9_vir_append_values(program, comps - 4))
         return false;
   }
   sample->u.tex.sparse = true;
   sample->u.tex.result_mask = mask;
   sample->dst.comps = comps;
   return true;
}

uint32_t
agx_apple9_vir_emit_collect(struct agx_apple9_vir_program *program,
                            const uint32_t *src, unsigned components)
{
   if (components < 2 || components > 4)
      return AGX_APPLE9_VREG_INVALID;
   return a9_tuple(program, AGX_APPLE9_VIR_COLLECT, components, src, components,
                   0);
}

bool
agx_apple9_vir_phi_alloc_srcs(struct agx_apple9_vir_instr *phi,
                              unsigned num_preds)
{
   if (!phi || phi->op != AGX_APPLE9_VIR_PHI)
      return false;
   return agx_apple9_vir_alloc_srcs(phi, num_preds);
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
   struct agx_apple9_vir_instr *phi =
      a9_emit_raw(program, AGX_APPLE9_VIR_PHI, 1, NULL, 0, 0);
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
   return phi ? phi->dst.value : AGX_APPLE9_VREG_INVALID;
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
         if (!a9_dst_valid(instruction->dst) ||
             instruction->dst.value != values[0] ||
             instruction->dst.comps != components)
            continue;

         bool exact = true;
         for (unsigned c = 0; c < components; ++c)
            exact &= values[c] == instruction->dst.value + c;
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
      program, AGX_APPLE9_VIR_DEVICE_STORE, 0, srcs, gprs + 1, binding);
   if (!ins) {
      if (program->current_block) {
         while (agx_apple9_block_last_instr(program->current_block) != old_last)
            agx_apple9_vir_remove(
               program, agx_apple9_block_last_instr(program->current_block));
      }
      program->value_count = old_value_count;
      return false;
   }

   ins->u.mem.bits = bits;
   ins->u.mem.components = components;
   ins->u.mem.index_shift =
      u16_vec ? (components == 4 ? 3 : 2)
              : util_logbase2(bits / 8) + (components == 1 ? 0 : components == 2 ? 1 : 2);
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

   struct agx_apple9_vir_instr *instruction =
      a9_emit_raw(program, AGX_APPLE9_VIR_DEVICE_ATOMIC,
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
   uint32_t result = instruction->dst.value;

   instruction->u.mem.bits = 32;
   instruction->u.mem.components = data_components;
   instruction->u.mem.atomic_op = op;
   instruction->u.mem.atomic_discard = discard_result;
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
         program, AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT, 0, &result, 1, 0);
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
   return agx_apple9_vir_emit(program, AGX_APPLE9_VIR_ENTRY_REG, NULL, 0,
                              phys_gpr);
}

bool
agx_apple9_vir_emit_abi_return(struct agx_apple9_vir_program *program)
{
   return agx_apple9_vir_emit_side_effect(program, AGX_APPLE9_VIR_ABI_RETURN,
                                          NULL, 0, 0);
}

unsigned
agx_apple9_vir_dest_components(const struct agx_apple9_vir_instr *instruction)
{
   if (!a9_dst_valid(instruction->dst))
      return 0;
   return instruction->dst.comps ? instruction->dst.comps : 1;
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
      if (ins->dst.kind == A9_LOC_SSA) {
         for (unsigned c = 0; c < agx_apple9_vir_dest_components(ins); ++c) {
            if (ins->op == AGX_APPLE9_VIR_SPLIT &&
                (ins->dst.dead_mask & (1u << c)))
               continue;
            /* Values have a single definition; the device-load setters rely on
             * it when they search from the end of the program. */
            assert(ins->dst.value + c >= program->value_count ||
                   !a->definitions[ins->dst.value + c]);
            if (ins->dst.value + c >= program->value_count ||
                a->definitions[ins->dst.value + c])
               goto fail;
            a->definitions[ins->dst.value + c] = ins;
         }
      }
      const unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
      for (unsigned src = 0; src < nr_srcs; ++src) {
         const struct a9_src s = a9_src_at(ins, src);
         if (s.kind == A9_LOC_NONE && ins->op == AGX_APPLE9_VIR_PHI)
            continue;
         if (s.kind != A9_LOC_SSA)
            continue;
         uint32_t value = s.value;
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
   return a9_dst_is_pub(instruction->dst) ||
          instruction->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE ||
          instruction->op == AGX_APPLE9_VIR_PUB_MOV;
}

unsigned
agx_apple9_publication_bound(const struct agx_apple9_vir_instr *instruction)
{
   (void)instruction;
   static_assert(AGX_APPLE9_ALLOCATABLE_PUBLICATION_COUNT <= AGX_APPLE9_PHYS_INVALID,
                 "allocated publication indices must not alias AGX_APPLE9_PHYS_INVALID");
   return AGX_APPLE9_ALLOCATABLE_PUBLICATION_COUNT;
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
      /* VIR_SPLIT registers its use only on the tuple base (def->dst.value). When
       * tracking a non-zero lane inside a multi-component def (e.g. COLLECT or
       * SPLIT -> SPLIT), follow matching SPLIT outputs explicitly. */
      const struct agx_apple9_vir_instr *vdef = agx_apple9_definition(program, val);
      if (vdef && a9_dst_valid(vdef->dst) && vdef->dst.value < val) {
         unsigned lane = val - vdef->dst.value;
         for (const struct agx_apple9_use *bu = agx_apple9_uses(program, vdef->dst.value);
              bu; bu = bu->next) {
            const struct agx_apple9_vir_instr *bins = bu->instruction;
            if (bins->op != AGX_APPLE9_VIR_SPLIT ||
                bins->index <= sample_pos)
               continue;
            if (lane < agx_apple9_vir_dest_components(bins) &&
                !(lane < 32 && (bins->dst.dead_mask & (1u << lane)))) {
               struct agx_apple9_vir_instr *sh = apple9_first_real_consumer(
                  program, sample_pos, bins->dst.value + lane, 1, 0, depth + 1);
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
                  program, sample_pos, ins->dst.value + use->source, 1, 0,
                  depth + 1);
               if (h && (!best || h->index < best->index))
                  best = h;
            }
         } else if (ins->op == AGX_APPLE9_VIR_PHI ||
                    ins->op == AGX_APPLE9_VIR_MOV) {
            struct agx_apple9_vir_instr *h = apple9_first_real_consumer(
               program, sample_pos, ins->dst.value,
               MIN2(agx_apple9_vir_dest_components(ins), limit - c),
               0, depth + 1);
            if (h && (!best || h->index < best->index))
               best = h;
         } else if (ins->op == AGX_APPLE9_VIR_SPLIT) {
            /* Only follow destination lanes backed by [base+c, base+limit), so
             * COLLECT(tex.x, unrelated) -> SPLIT does not follow unrelated lanes. */
            struct agx_apple9_vir_instr *h = apple9_first_real_consumer(
               program, sample_pos, ins->dst.value,
               MIN2(agx_apple9_vir_dest_components(ins), limit - c),
               ins->dst.dead_mask, depth + 1);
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
struct agx_apple9_vir_instr *
agx_apple9_texture_handoff(const struct agx_apple9_vir_program *program,
                           const struct agx_apple9_vir_instr *producer)
{
   return apple9_first_real_consumer(program, producer->index,
                                     a9_dst_valid(producer->dst)
                                        ? producer->dst.value
                                        : AGX_APPLE9_VREG_INVALID,
                                     agx_apple9_vir_dest_components(producer),
                                     0, 0);
}

bool
agx_apple9_validate_value_files(const struct agx_apple9_vir_program *program,
                           const char **reason)
{
   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (a9_dst_valid(ins->dst) && ins->dst.value < program->value_count &&
          program->publication[ins->dst.value] != agx_apple9_vir_publishes(ins))
         goto invalid;
      if (agx_apple9_vir_publishes(ins) &&
          ((agx_apple9_vir_dest_components(ins) != 1 &&
             ins->op != AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
             ins->op != AGX_APPLE9_VIR_PUB_MOV) ||
           !a9_dst_valid(ins->dst) ||
           ins->dst.value >= program->value_count))
         goto invalid;
      const unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
      for (unsigned j = 0; j < nr_srcs; ++j) {
         const struct a9_src s = a9_src_at(ins, j);
         if (s.kind == A9_LOC_NONE && ins->op == AGX_APPLE9_VIR_PHI)
            continue;
         if (!a9_src_is_ssa(s))
            continue;
         uint32_t sv = s.value;
         /* Table indices are ordinary GPRs. */
         bool table_index = ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE &&
                            j + ins->u.tex.texture_bindless + ins->u.tex.sampler_bindless >=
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
          a9_dst_valid(ins->dst) && ins->dst.value < program->value_count &&
          program->publication[ins->dst.value])
         goto invalid;
   }
   for (unsigned k = 0; k < program->live_out_count; ++k) {
      if (program->live_out[k] < program->value_count &&
          program->publication[program->live_out[k]])
         goto invalid;
   }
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
             ins->u.cf.branch_target &&
             _mesa_set_search(prefix_blocks, ins->u.cf.branch_target)) {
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

static inline void
apple9_tighten_max_phys(struct agx_apple9_vir_program *program, uint32_t value,
                        uint8_t maximum)
{
   if (program->max_phys[value] == AGX_APPLE9_PHYS_INVALID ||
       maximum < program->max_phys[value])
      program->max_phys[value] = maximum;
}

static bool
apple9_propagate_source_register_classes(struct agx_apple9_vir_program *program,
                                         const char **reason)
{
   agx_apple9_foreach_instr_global(program, _b, instruction) {
      if (agx_apple9_vir_is_pseudo(instruction))
         continue;

      for (unsigned s = 0; s < instruction->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(instruction, s);
         if (a9_src_is_ssa(src) && src.value >= program->value_count)
            goto invalid;
      }

      if (instruction->op == AGX_APPLE9_VIR_MMA) {
         if (!agx_apple9_mma_flags_valid(instruction->immediate) ||
             !a9_dst_valid(instruction->dst))
            goto invalid;
         enum agx_apple9_mma_type ty_dst =
            agx_apple9_mma_dst_type(instruction->immediate);
         unsigned dst_comps = agx_apple9_mma_type_gprs(ty_dst);
         unsigned off[3], w[3];
         unsigned expected_srcs =
            agx_apple9_mma_src_layout(instruction->immediate, off, w);
         if (instruction->nr_srcs != expected_srcs ||
             instruction->dst.value + dst_comps > program->value_count)
            goto invalid;
         for (unsigned c = 0; c < dst_comps; ++c)
            apple9_tighten_max_phys(program, instruction->dst.value + c,
                                    (uint8_t)(AGX_APPLE9_GPR_COUNT - dst_comps + c));
         for (unsigned k = 0; k < 3; ++k) {
            for (unsigned c = 0; c < w[k]; ++c)
               apple9_tighten_max_phys(program, a9_src_at(instruction, off[k] + c).value,
                                       (uint8_t)(AGX_APPLE9_GPR_COUNT - w[k] + c));
         }
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_DEVICE_STORE) {
         const unsigned gprs = agx_apple9_mem_data_gprs(instruction);
         const bool indirect = agx_apple9_device_store_is_indirect(instruction);
         if (gprs < 1 || gprs > 4 ||
             instruction->nr_srcs != gprs + (indirect ? 3 : 1))
            goto invalid;
         for (unsigned c = 0; c < gprs; ++c)
            apple9_tighten_max_phys(program, a9_src_at(instruction, c).value,
                                    (uint8_t)(AGX_APPLE9_GPR_COUNT - gprs + c));
         apple9_tighten_max_phys(program, a9_src_at(instruction, gprs).value,
                                 AGX_APPLE9_GPR_COUNT - 1);
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_STORE_UNIFORM) {
         unsigned expected = instruction->u.uni.op == 0 ? 1u
                           : instruction->u.uni.op == AGX_APPLE9_VIR_IMAD ? 3u
                           : 2u;
         if (instruction->nr_srcs != expected || a9_dst_valid(instruction->dst))
            goto invalid;
         for (unsigned s = 0; s < expected; ++s)
            apple9_tighten_max_phys(program, a9_src_at(instruction, s).value,
                                    AGX_APPLE9_GPR_COUNT - 1);
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_LOCAL_STORE) {
         if ((instruction->nr_srcs != 1 && instruction->nr_srcs != 2) ||
             a9_dst_valid(instruction->dst))
            goto invalid;
         for (unsigned s = 0; s < instruction->nr_srcs; ++s)
            apple9_tighten_max_phys(program, a9_src_at(instruction, s).value,
                                    AGX_APPLE9_GPR_COUNT - 1);
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_SHARED_STORE ||
          instruction->op == AGX_APPLE9_VIR_PRIVATE_STORE) {
         const unsigned gprs = agx_apple9_mem_data_gprs(instruction);
         if (gprs < 1 || gprs > 4 ||
             instruction->nr_srcs != gprs + 1 ||
             a9_dst_valid(instruction->dst))
            goto invalid;
         for (unsigned c = 0; c < gprs; ++c)
            apple9_tighten_max_phys(program, a9_src_at(instruction, c).value,
                                    (uint8_t)(AGX_APPLE9_GPR_COUNT - gprs + c));
         apple9_tighten_max_phys(program, a9_src_at(instruction, gprs).value,
                                 AGX_APPLE9_GPR_COUNT - 1);
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_DEVICE_ATOMIC ||
          instruction->op == AGX_APPLE9_VIR_SHARED_ATOMIC) {
         const unsigned components = instruction->u.mem.components;
         const bool indirect = agx_apple9_device_atomic_is_indirect(instruction);
         if (components < 1 || components > 2 ||
             instruction->nr_srcs != components + (indirect ? 3 : 1) ||
             (instruction->u.mem.atomic_discard
                 ? a9_dst_valid(instruction->dst)
                 : (!a9_dst_valid(instruction->dst) ||
                    instruction->dst.value >= program->value_count)))
            goto invalid;
         for (unsigned c = 0; c < components; ++c)
            apple9_tighten_max_phys(program, a9_src_at(instruction, c).value,
                                    (uint8_t)(AGX_APPLE9_GPR_COUNT - components + c));
         apple9_tighten_max_phys(program, a9_src_at(instruction, components).value,
                                 AGX_APPLE9_GPR_COUNT - 1);
         if (indirect) {
            for (unsigned c = 0; c < 2; ++c)
               apple9_tighten_max_phys(program,
                                       a9_src_at(instruction, components + 1 + c).value,
                                       (uint8_t)(94 + c));
         }
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_IMAGE_STORE) {
         const unsigned pub_count = agx_apple9_image_store_pub_count(instruction);
         const unsigned expected =
            pub_count + (instruction->u.tex.texture_uniform_bindless ? 0u : 2u);
         if (instruction->nr_srcs != expected)
            goto invalid;
         if (!instruction->u.tex.texture_uniform_bindless) {
            for (unsigned c = 0; c < 2; ++c)
               apple9_tighten_max_phys(program, a9_src_at(instruction, pub_count + c).value,
                                       (uint8_t)(94u + c));
         }
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_DEVICE_LOAD &&
          agx_apple9_device_load_is_indirect(instruction)) {
         const unsigned ptr_base = instruction->nr_srcs == 2 ? 0u : 1u;
         if (instruction->nr_srcs != 2 && instruction->nr_srcs != 3)
            goto invalid;
         if (ptr_base == 1u)
            apple9_tighten_max_phys(program, a9_src_at(instruction, 0).value,
                                    AGX_APPLE9_GPR_COUNT - 1);
         apple9_tighten_max_phys(program, a9_src_at(instruction, ptr_base).value, 94u);
         apple9_tighten_max_phys(program, a9_src_at(instruction, ptr_base + 1).value,
                                 AGX_APPLE9_GPR_COUNT - 1);
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR ||
          instruction->op == AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL) {
         if (instruction->nr_srcs != 2)
            goto invalid;
         apple9_tighten_max_phys(program, a9_src_at(instruction, 0).value, 94u);
         apple9_tighten_max_phys(program, a9_src_at(instruction, 1).value,
                                 AGX_APPLE9_GPR_COUNT - 1);
         continue;
      }

      for (unsigned s = 0; s < instruction->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(instruction, s);
         if (a9_src_is_ssa(src) && !program->publication[src.value])
            apple9_tighten_max_phys(program, src.value, AGX_APPLE9_GPR_COUNT - 1);
      }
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
      if (agx_apple9_vir_publishes(ins) && a9_dst_valid(ins->dst) &&
          ins->dst.value < program->value_count) {
         unsigned limit = MIN2(ins->dst.comps, program->value_count - ins->dst.value);
         for (unsigned c = 0; c < limit; ++c)
            program->publication[ins->dst.value + c] = true;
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
         tex[ti].handoff_ins = agx_apple9_texture_handoff(program, ins);
         bool borrows = false;
         for (unsigned s = 0; s < ins->nr_srcs; ++s) {
            struct a9_src src = a9_src_at(ins, s);
            if (a9_src_is_ssa(src))
               borrows |= program->publication[src.value];
         }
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
         const bool is_logic_export =
            a9_dst_is_pub(ins->dst) &&
            agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)ins->op)->family ==
               AGX_APPLE9_VIR_FAMILY_LOGIC;
         if ((ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE || is_logic_export) &&
             a9_dst_valid(ins->dst) && ins->dst.value < program->value_count) {
            unsigned w = BITSET_BITWORD(ins->dst.value);
            if (!pub_mask[w])
               nz_words[nr_nz++] = w;
            BITSET_SET(pub_mask, ins->dst.value);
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
      const bool is_logic_export =
         a9_dst_is_pub(ins->dst) &&
         agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)ins->op)->family ==
            AGX_APPLE9_VIR_FAMILY_LOGIC;
      if (ins->op != AGX_APPLE9_VIR_PUBLICATION_TUPLE && !is_logic_export) {
         rec->escapes = true;
         rec->tex_end = rec->tex_start;
         continue;
      }
      unsigned last_direct_pos = 0;
      for (unsigned c = 0; c < ins->dst.comps && !rec->escapes; ++c) {
         for (const struct agx_apple9_use *use =
                 agx_apple9_uses(program, ins->dst.value + c);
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
      if (!rec->escapes && pub_live_out_blk && a9_dst_valid(ins->dst) &&
          ins->dst.value < program->value_count)
         rec->last_live_out_block = pub_live_out_blk[ins->dst.value];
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
      unsigned width = ins->dst.comps;
      unsigned bound = agx_apple9_publication_bound(ins);
      const struct agx_apple9_pub_layout_info *linfo =
         ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE
            ? agx_apple9_pub_layout_info(ins->u.pub.layout)
            : NULL;
      unsigned align = linfo ? linfo->align : 1u;
      /* Rotate texture and image-write publication tuples LRU across the
       * compact tier first (cr0..cr31 for texture coords so non-bindless
       * samples stay 14B; cr0..cr63 for mov4 tuples) before spilling into
       * cr32..cr63 (20B tex) or cr64..cr255 (10B LOGIC_EXPORT). */
      bool rotate = linfo && linfo->rotate;
      unsigned compact_bound = rotate ? MIN2(bound, (unsigned)linfo->compact_bound) : bound;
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
               unsigned max = program->max_phys[ins->dst.value + c];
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
         program->phys[ins->dst.value + c] = slot + c;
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
      return ins->u.sr.kind == AGX_APPLE9_GET_SR_ASYNC ||
             (ins->u.sr.kind == AGX_APPLE9_GET_SR_SYNC &&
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
struct agx_apple9_vir_instr *
agx_apple9_materialize_spill_completion(struct agx_apple9_vir_program *program,
                                        struct agx_apple9_vir_instr *store)
{
   uint32_t mask = 0;
   if (store->producer_scoreboard_slot >= AGX_APPLE9_SCOREBOARD_SLOT_1 &&
       store->producer_scoreboard_slot <= AGX_APPLE9_SCOREBOARD_SLOT_6)
      mask = BITFIELD_BIT(store->producer_scoreboard_slot - 1);
   struct agx_apple9_vir_instr *wait =
      a9_emit_raw(program, AGX_APPLE9_VIR_WAIT, 0, NULL, 0, mask);
   if (!wait)
      return NULL;
   agx_apple9_vir_move_after(program, wait, store);
   return wait;
}

struct agx_apple9_vir_instr *
agx_apple9_materialize_pending_result_before(
   struct agx_apple9_vir_program *program,
   struct agx_apple9_vir_instr *producer,
   struct agx_apple9_vir_instr *insert_before, const char **reason)
{
   if (producer->op == AGX_APPLE9_VIR_SPILL_STORE)
      return agx_apple9_materialize_spill_completion(program, producer);
   const bool atomic = producer->op == AGX_APPLE9_VIR_DEVICE_ATOMIC;
   if (!agx_apple9_vir_is_pending_load(producer) &&
       !(atomic && !producer->u.mem.atomic_discard)) {
      if (reason != NULL)
         *reason =
            "Apple9 scoreboard materialization requires a pending producer";
      return NULL;
   }

   const uint32_t pending = producer->dst.value;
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
         a9_emit_raw(program, AGX_APPLE9_VIR_IOR, 1, sources, 2, 0);
      if (!materialize_instructions[c]) {
         if (reason != NULL)
            *reason = "out of memory materializing an Apple9 pending result";
         return NULL;
      }
      materialized[c] = materialize_instructions[c]->dst.value;
      /* Reload handoffs are part of the reload itself. Spilling them would
       * recreate the same pending reload and handoff indefinitely. */
   }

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
          instruction->nr_srcs == 1 &&
          a9_src_is_ssa(a9_src_at(instruction, 0)) &&
          a9_src_at(instruction, 0).value == pending &&
          components > 1)
         continue;
      const unsigned nr_srcs = agx_apple9_vir_nr_srcs(instruction);
      for (unsigned s = 0; s < nr_srcs; ++s) {
         struct a9_src *slot = a9_src_ptr(instruction, s);
         if (!a9_src_is_ssa(*slot))
            continue;
         uint32_t off = slot->value - pending;
         if (off < components)
            slot->value = materialized[off];
      }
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

static inline unsigned
a9_phys_dst(const struct agx_apple9_vir_instr *I, const uint8_t *phys)
{
   return I->dst.kind == A9_LOC_SSA ? phys[I->dst.value] : I->dst.value;
}

static inline unsigned
a9_phys_dst_comp(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                 unsigned c)
{
   return I->dst.kind == A9_LOC_SSA ? phys[I->dst.value + c]
                                    : (I->dst.value + c);
}

static inline unsigned
a9_phys_src(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
            unsigned s)
{
   struct a9_src src = a9_src_at(I, s);
   return src.kind == A9_LOC_SSA ? phys[src.value] : src.value;
}

static bool
apple9_local_mem_valid(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                       bool is_private, bool load)
{
   unsigned bits = I->u.mem.bits ? I->u.mem.bits : 32;
   unsigned comps = I->u.mem.components ? I->u.mem.components
                    : load ? I->dst.comps : 1;
   unsigned gprs = 0;
   if (!apple9_local_type_valid(is_private, comps, bits, &gprs) ||
       I->nr_srcs != (load ? 1u : gprs + 1u) ||
       I->immediate >= (is_private ? 8192u : 64u) ||
       (!is_private && (I->u.mem.offset < 0 || I->u.mem.offset >= 8192)) ||
       I->dst.comps != (load ? gprs : 0u) ||
       (load ? !a9_dst_valid(I->dst) : a9_dst_valid(I->dst)) ||
       (load && (I->producer_scoreboard_slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
                 I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)))
      return false;
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (!a9_src_is_reg(a9_src_at(I, s)))
         return false;
   }
   unsigned data = load ? a9_phys_dst(I, phys) : a9_phys_src(I, phys, 0);
   unsigned index = a9_phys_src(I, phys, load ? 0 : gprs);
   if (data + gprs > AGX_APPLE9_GPR_COUNT || index >= AGX_APPLE9_GPR_COUNT)
      return false;
   for (unsigned c = 1; c < gprs; ++c) {
      if (is_private && load)
         break;
      unsigned reg = load ? a9_phys_dst_comp(I, phys, c)
                          : a9_phys_src(I, phys, c);
      if (reg != data + c)
         return false;
   }
   return true;
}

static inline const struct agx_apple9_private_mem_fmt *
apple9_private_fmt(const struct agx_apple9_vir_instr *I)
{
   unsigned bits = I->u.mem.bits ? I->u.mem.bits : 32;
   unsigned comps = I->u.mem.components ? I->u.mem.components
                    : (I->op == AGX_APPLE9_VIR_PRIVATE_LOAD ? I->dst.comps : 1);
   unsigned fi = bits == 8 ? 0 : bits == 16 ? 1 : 1 + comps;
   return &agx_apple9_private_mem_formats[fi];
}

static inline const struct agx_apple9_shared_mem_fmt *
apple9_shared_fmt(const struct agx_apple9_vir_instr *I)
{
   unsigned bits = I->u.mem.bits ? I->u.mem.bits : 32;
   unsigned comps = I->u.mem.components ? I->u.mem.components
                    : (I->op == AGX_APPLE9_VIR_SHARED_LOAD ? I->dst.comps : 1);
   unsigned fi = bits == 8 ? 0
               : bits == 16 ? (comps == 1 ? 1 : comps == 2 ? 2 : 3)
                            : (3 + comps);
   return &agx_apple9_shared_mem_formats[fi];
}

static bool
apple9_mma_valid(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                 enum agx_apple9_mma_type want_dst)
{
   if (!agx_apple9_mma_flags_valid(I->immediate) ||
       !a9_dst_valid(I->dst) ||
       agx_apple9_mma_dst_type(I->immediate) != want_dst)
      return false;
   unsigned dst_comps = agx_apple9_mma_type_gprs(want_dst);
   unsigned off[3], w[3];
   if (I->nr_srcs != agx_apple9_mma_src_layout(I->immediate, off, w) ||
       agx_apple9_vir_dest_components(I) != dst_comps)
      return false;
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (!a9_src_is_reg(a9_src_at(I, s)))
         return false;
   }
   bool has_c = agx_apple9_mma_has_c(I->immediate);
   unsigned dst = a9_phys_dst(I, phys);
   unsigned src_a = a9_phys_src(I, phys, off[0]);
   unsigned src_b = a9_phys_src(I, phys, off[1]);
   unsigned src_c = has_c ? a9_phys_src(I, phys, off[2]) : 0u;
   return dst + dst_comps <= AGX_APPLE9_GPR_COUNT &&
          src_a + w[0] <= AGX_APPLE9_GPR_COUNT &&
          src_b + w[1] <= AGX_APPLE9_GPR_COUNT &&
          (!has_c || src_c + w[2] <= AGX_APPLE9_GPR_COUNT) &&
          (dst_comps != 2 || a9_phys_dst_comp(I, phys, 1) == dst + 1) &&
          (w[0] != 2 || a9_phys_src(I, phys, off[0] + 1) == src_a + 1) &&
          (w[1] != 2 || a9_phys_src(I, phys, off[1] + 1) == src_b + 1) &&
          (w[2] != 2 || a9_phys_src(I, phys, off[2] + 1) == src_c + 1);
}

static inline unsigned
apple9_mma_src_reg(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                   unsigned which)
{
   if (which == 2 && !agx_apple9_mma_has_c(I->immediate))
      return 0u;
   unsigned off[3], w[3];
   agx_apple9_mma_src_layout(I->immediate, off, w);
   return a9_phys_src(I, phys, off[which]);
}

static inline uint8_t
apple9_mma_c_enc(const struct agx_apple9_vir_instr *I, const uint8_t *phys)
{
   if (!agx_apple9_mma_has_c(I->immediate))
      return 0u;
   unsigned src_c = apple9_mma_src_reg(I, phys, 2);
   return (uint8_t)(((src_c & 0x55u) << 1) | ((src_c & 0xAAu) >> 1));
}

#include "agx_apple9_pack.h"

static bool
apple9_pack_alu_srcs(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                     unsigned arity, uint32_t *values, uint8_t *live);

static void
pack_integer_source(uint8_t *bytes, unsigned source, bool uniform, bool live,
                    unsigned value_bit, unsigned discard_bit, unsigned file_bit);

static bool
pack_unary_linear_alu(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                      struct agx_apple9_packed_instruction *packed)
{
   const struct agx_apple9_vir_opcode_info *info = &agx_apple9_vir_opcodes[I->op];
   if (!a9_dst_valid(I->dst))
      return false;
   const unsigned dst = a9_phys_dst(I, phys);
   uint32_t source[1];
   uint8_t live;
   if (!apple9_pack_alu_srcs(I, phys, 1, source, &live) ||
       I->srcs[0].kind == A9_LOC_IMM || dst >= AGX_APPLE9_GPR_COUNT)
      return false;
   const bool s0_uni = I->srcs[0].kind == A9_LOC_UNIFORM;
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
      if (s0_uni && d->uniform_alt_fmt) {
         bytes[4] = 0x03;
         bytes[6] = 0xcc;
      }
      disc_bit = 52; file_bit = 58;
   }
   if (s0_uni)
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
   if (!a9_dst_valid(instruction->dst))
      return false;
   const unsigned dst = a9_phys_dst(instruction, phys);
   bool half = desc->is_half_op;
   uint32_t source[1];
   uint8_t live;
   if (!apple9_pack_alu_srcs(instruction, phys, 1, source, &live))
      return false;
   const struct a9_src s0 = instruction->srcs[0];
   if ((s0.kind == A9_LOC_UNIFORM &&
        (half || !agx_apple9_supports_special_uniform((enum agx_apple9_vir_opcode)instruction->op))) ||
       s0.kind == A9_LOC_IMM ||
       dst >= AGX_APPLE9_GPR_COUNT ||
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
   if (s0.kind == A9_LOC_UNIFORM)
      pack_integer_source(bytes, source[0], true, false, 42, 53, 62);
   if (instruction->saturate)
      set_bits(bytes, reciprocal ? 65 : 58, 1, 1);
   set_bits(bytes, reciprocal ? 70 : 63, 1, s0.abs);
   set_bits(bytes, reciprocal ? 71 : 64, 1, s0.neg);
   packed_init(packed, bytes, sizeof(bytes));
   return true;
}

static bool
pack_shift(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
           struct agx_apple9_packed_instruction *packed)
{
   bool arithmetic = I->op == AGX_APPLE9_VIR_ISHR;
   if ((I->nr_srcs != 1 && I->nr_srcs != 2) || !a9_dst_valid(I->dst))
      return false;
   bool variable = I->nr_srcs == 2;
   uint32_t source[2];
   uint8_t live;
   if (!apple9_pack_alu_srcs(I, phys, variable ? 2 : 1, source, &live))
      return false;
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (I->srcs[s].kind == A9_LOC_IMM)
         return false;
   }
   unsigned dst = a9_phys_dst(I, phys);
   if (dst >= AGX_APPLE9_GPR_COUNT ||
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
   for (unsigned s = 0; s < (variable ? 2u : 1u); ++s) {
      if (I->srcs[s].kind == A9_LOC_UNIFORM)
         pack_integer_source(bytes, source[s], true, false, s ? 51 : 42,
                             (arithmetic ? 62 : 72) + s,
                             (arithmetic ? 69 : 80) + 2 * s);
   }
   packed_init(packed, bytes, arithmetic ? 10 : 12);
   return true;
}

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
pack_half_source(uint8_t *bytes, struct a9_src src, unsigned hi_bit,
                 unsigned width_bit, unsigned sext_bit)
{
   if (!src.half)
      return !src.hi && !src.sext;
   if (a9_src_is_inline(src))
      return false;
   set_bits(bytes, hi_bit, 1, src.hi);
   set_bits(bytes, width_bit, 1, 0);
   if (sext_bit != ~0u)
      set_bits(bytes, sext_bit, 1, src.sext);
   return true;
}

/* Load and store share byte addressing but place the fields two bits apart. */
static bool
pack_memory_address(const struct agx_apple9_vir_instr *I,
                    struct agx_apple9_packed_instruction *packed)
{
   /* T8132 validates shifts through four. The larger-field probe failed,
    * so larger scales remain explicit ALU expressions. */
   if (I->u.mem.index_shift > 4)
      return false;
   unsigned base = I->op == AGX_APPLE9_VIR_DEVICE_LOAD ? 75 : 73;
   set_bits(packed->bytes, base + 2, 16, (uint16_t)I->u.mem.offset);
   set_bits(packed->bytes, base + 22, 3,
            I->u.mem.index_shift == 4 ? 0 : I->u.mem.index_shift + 1);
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
      const struct a9_src src = I->srcs[s];
      unsigned bit = BITFIELD_BIT(s);
      if (src.kind == A9_LOC_IMM) {
         pack_integer_immediate(bytes, source[s], 42 + 9 * s, disc_base + s,
                                file_base + 2 * s, width_base + width_stride * s);
      } else {
         pack_integer_source(bytes, source[s], src.kind == A9_LOC_UNIFORM,
                             live & bit, 42 + 9 * s, disc_base + s,
                             file_base + 2 * s);
         if (!allow_half)
            continue;
         unsigned sext_bit = (sext_only_s0 && s > 0) ? ~0u : (sext_base + sext_stride * s);
         if (I->saturate && !src.half) {
            if (src.hi)
               return false;
            if (src.sext && sext_bit != ~0u)
               set_bits(bytes, sext_bit, 1, 1);
         } else if (!pack_half_source(bytes, src, 41 + 9 * s,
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
   if (!a9_dst_valid(I->dst) || a9_phys_dst(I, phys) >= AGX_APPLE9_GPR_COUNT ||
       I->immediate > 4 || !apple9_pack_alu_srcs(I, phys, 2, source, &live))
      return false;
   if (I->immediate &&
       (I->saturate || I->srcs[1].kind == A9_LOC_IMM ||
        I->srcs[0].half || I->srcs[1].half))
      return false;
   uint8_t bytes[10] = {I->op == AGX_APPLE9_VIR_ISUB ? 0x1f : 0x9f, 0x01, 0x54,
                        0, 0x02, 0, 0, I->saturate ? 0xe8 : 0xa8, 0x17, 0x05};
   set_bits(bytes, 25, 7, a9_phys_dst(I, phys));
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
   if (!a9_dst_valid(I->dst) || a9_phys_dst(I, phys) >= AGX_APPLE9_GPR_COUNT ||
       I->immediate || !apple9_pack_alu_srcs(I, phys, 3, source, &live) ||
       I->srcs[0].kind == A9_LOC_IMM || I->srcs[1].sext || I->srcs[2].sext)
      return false;
   uint8_t bytes[12] = {0x9f, 0, 0x54, 0, 0x02, 0, 0, 0, 0xd0, 0x2f, 0x2a, 0};
   set_bits(bytes, 25, 7, a9_phys_dst(I, phys));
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
   if (!a9_dst_valid(I->dst) || I->dst.comps != 2 || I->immediate > 1 ||
       !apple9_pack_alu_srcs(I, phys, 2, source, &live))
      return false;
   unsigned dst = a9_phys_dst(I, phys);
   if (dst + 1 >= AGX_APPLE9_GPR_COUNT ||
       a9_phys_dst_comp(I, phys, 1) != dst + 1 ||
       I->srcs[0].kind == A9_LOC_IMM ||
       (I->immediate && I->srcs[1].kind == A9_LOC_IMM))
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
      if (I->srcs[s].kind != A9_LOC_UNIFORM)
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
apple9_pack_alu_srcs(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                     unsigned arity, uint32_t *values, uint8_t *live)
{
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)I->op);
   if (!info || I->nr_srcs != arity)
      return false;
   *live = 0;
   for (unsigned s = 0; s < arity; ++s) {
      const unsigned bit = BITFIELD_BIT(s);
      const struct a9_src src = a9_src_at(I, s);
      if (src.kind == A9_LOC_UNIFORM) {
         if (!agx_apple9_instr_admits_inline_alu(I) ||
             !(info->inline_uniform_mask & bit) ||
             src.value >= AGX_APPLE9_UNIFORM_COUNT)
            return false;
         values[s] = src.value;
      } else if (src.kind == A9_LOC_IMM) {
         if (!agx_apple9_instr_admits_inline_alu(I) ||
             !(info->inline_immediate_mask & bit) ||
             !agx_apple9_instr_immediate_encodable(I, s, src.value))
            return false;
         values[s] = src.value;
      } else if (src.kind == A9_LOC_SSA || src.kind == A9_LOC_GPR) {
         const unsigned r = src.kind == A9_LOC_SSA ? phys[src.value] : src.value;
         if (r >= AGX_APPLE9_GPR_COUNT)
            return false;
         values[s] = r;
         if (!src.kill)
            *live |= bit;
      } else {
         return false;
      }
   }
   return true;
}

static bool
pack_fma_common(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                bool is_half, struct agx_apple9_packed_instruction *packed,
                enum agx_apple9_dependency_layout *packed_layout)
{
   uint32_t source[3];
   uint8_t live;
   if (I->immediate || !a9_dst_valid(I->dst) ||
       !apple9_pack_alu_srcs(I, phys, 3, source, &live) ||
       I->srcs[0].kind == A9_LOC_IMM)
      return false;

   unsigned dst = a9_phys_dst(I, phys);
   if (dst >= AGX_APPLE9_GPR_COUNT)
      return false;
   unsigned inline_mask = 0, abs_mask = 0, neg_mask = 0;
   unsigned half_mask = 0, hi_mask = 0, sext_mask = 0;
   for (unsigned s = 0; s < 3; ++s) {
      unsigned bit = BITFIELD_BIT(s);
      if (a9_src_is_inline(I->srcs[s])) inline_mask |= bit;
      if (I->srcs[s].abs) abs_mask |= bit;
      if (I->srcs[s].neg) neg_mask |= bit;
      if (I->srcs[s].half) half_mask |= bit;
      if (I->srcs[s].hi) hi_mask |= bit;
      if (I->srcs[s].sext) sext_mask |= bit;
   }
   unsigned g[3] = {
      (inline_mask & 1) ? 0 : source[0],
      (inline_mask & 2) ? 0 : source[1],
      (inline_mask & 4) ? 0 : source[2],
   };
   bool extended = !!(abs_mask & 3);
   bool sat = !extended && I->saturate;
   if (!extended && !sat &&
       I->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE &&
       !inline_mask && !abs_mask && !neg_mask &&
       !half_mask && !hi_mask && !sext_mask &&
       try_pack_fma4(dst, g[0], g[1], g[2], live, is_half, packed, packed_layout))
      return true;

   bool compact =
      !is_half && !extended && !sat &&
      I->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE &&
      !abs_mask && !neg_mask && !half_mask &&
      !(inline_mask & ~2u) &&
      !(I->srcs[1].kind == A9_LOC_IMM && (source[1] >> 31)) &&
      dst < 64 &&
      ((inline_mask & 1u) || g[0] < 64) &&
      ((inline_mask & 2u) || g[1] < 64) &&
      ((inline_mask & 4u) || g[2] < 64);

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
   for (unsigned s = 0; s < 3; ++s) {
      if (I->srcs[s].kind == A9_LOC_UNIFORM) {
         a9_scat4_uniform(bytes, s, source[s]);
      } else if (s >= 1 && I->srcs[s].kind == A9_LOC_IMM) {
         uint8_t encoded;
         bool low = false;
         bool wide_imm = is_half || s == 2;
         if (wide_imm ? !agx_apple9_encode_float_immediate_wide(source[s], &encoded, &low)
                      : !agx_apple9_encode_float_immediate(source[s], &encoded))
            return false;
         unsigned disc_val = 0;
         if (is_half) {
            if (!I->srcs[s].abs)
               disc_val = (source[s] >> 31) ^ ((neg_mask >> s) & 1);
            neg_mask &= ~BITFIELD_BIT(s);
         } else if (!I->srcs[s].abs) {
            neg_mask ^= (source[s] >> 31) << s;
         }
         a9_scat4_imm_byte(bytes, s,
                           wide_imm ? (uint8_t)((encoded & ~1u) | low) : encoded,
                           disc_val);
      }
   }
   set_bits(bytes, 35, 1, !!(abs_mask & 4));
   set_bits(bytes, 36, 1, !!(neg_mask & 4));
   set_bits(bytes, 59, 1, !!(neg_mask & 1) ^ !!(neg_mask & 2));
   if (!is_half && half_mask) {
      if ((half_mask & 1) || sext_mask || (hi_mask & 2) ||
          (half_mask & inline_mask) || compact)
         return false;
      if (half_mask & 2)
         set_bits(bytes, 24, 1, 0);
      if (half_mask & 4) {
         set_bits(bytes, 49, 1, 0);
         set_bits(bytes, 40, 1, !!(hi_mask & 4));
      }
   }
   if (compact) {
      set_bits(bytes, 32, 2, 0);
      set_bits(bytes, 37, 1, !!(inline_mask & 2));
      if (I->srcs[1].kind == A9_LOC_UNIFORM)
         set_bits(bytes, 38, 1, (source[1] >> 7) & 1);
      *packed_layout = AGX_APPLE9_DEPENDENCY_NONE;
   } else if (extended) {
      set_bits(bytes, 32, 2, 3);
      set_bits(bytes, 80, 2, abs_mask & 3);
      *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79;
   } else if (sat) {
      set_bits(bytes, 32, 2, 2);
      *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79;
   } else {
      *packed_layout = AGX_APPLE9_DEPENDENCY_INDEX_61_63;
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
   if (I->immediate || !a9_dst_valid(I->dst) ||
       a9_phys_dst(I, phys) >= AGX_APPLE9_GPR_COUNT ||
       !apple9_pack_alu_srcs(I, phys, 2, source, &live) ||
       I->srcs[0].kind == A9_LOC_IMM || I->srcs[1].kind == A9_LOC_IMM)
      return false;
   unsigned abs_mask = (I->srcs[0].abs ? 1u : 0u) | (I->srcs[1].abs ? 2u : 0u);
   unsigned neg_mask = (I->srcs[0].neg ? 1u : 0u) | (I->srcs[1].neg ? 2u : 0u);
   if (mixed && (a9_src_is_inline(I->srcs[0]) || a9_src_is_inline(I->srcs[1]) ||
                 abs_mask || neg_mask))
      return false;

   uint8_t bytes[12] = {0, 0, (I->op == AGX_APPLE9_VIR_HMUL || mixed) ? 0x1d : 0x1c, 0};
   if (mixed) {
      set_bits(bytes, 0, 1, 1);
      set_bits(bytes, 8, 1, 1);
   }
   a9_scat2_dst(bytes, a9_phys_dst(I, phys));
   for (unsigned s = 0; s < 2; ++s) {
      if (I->srcs[s].kind != A9_LOC_UNIFORM)
         a9_scat2_gpr(bytes, s, source[s], live & BITFIELD_BIT(s));
   }
   pack_binary_uniforms(bytes, I, source, true);
   if ((I->op == AGX_APPLE9_VIR_HSUB) ^ !!(neg_mask & 2))
      set_bits(bytes, 43, 1, 1);
   unsigned length = 6;
   if (abs_mask || I->saturate || (neg_mask & 1)) {
      set_bits(bytes, 32, 2, abs_mask ? 2 : 1);
      set_bits(bytes, 49, 1, neg_mask & 1);
      set_bits(bytes, 57, 1, I->saturate);
      if (abs_mask)
         set_bits(bytes, 64, 2, abs_mask);
      *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63;
      length = abs_mask ? 10 : 8;
   }
   packed_init(packed, bytes, length);
   return true;
}

static bool
pack_float2(const struct agx_apple9_vir_instr *instruction, const uint8_t *phys,
            struct agx_apple9_packed_instruction *packed,
            enum agx_apple9_dependency_layout *packed_layout)
{
   const bool is_project = instruction->op == AGX_APPLE9_VIR_FMUL_PROJECT;
   const bool is_export = a9_dst_is_pub(instruction->dst);
   if ((is_project && is_export) || !a9_dst_valid(instruction->dst))
      return false;
   uint32_t src[3];
   uint8_t live;
   if (!apple9_pack_alu_srcs(instruction, phys, 2, src, &live) ||
       instruction->srcs[0].kind == A9_LOC_IMM ||
       instruction->srcs[1].kind == A9_LOC_IMM)
      return false;
   const unsigned abs_mask =
      (instruction->srcs[0].abs ? 1u : 0u) | (instruction->srcs[1].abs ? 2u : 0u);
   const unsigned neg_mask =
      (instruction->srcs[0].neg ? 1u : 0u) | (instruction->srcs[1].neg ? 2u : 0u);
   if ((is_project || is_export) && (abs_mask || neg_mask))
      return false;
   uint8_t bytes[12] = {0x09, 0x05, 0x1c, 0x01, 0x00, 0x00};
   if (instruction->op == AGX_APPLE9_VIR_FMUL || is_project)
      set_bits(bytes, 16, 3, is_project ? 7 : 5);
   else
      set_bits(bytes, 16, 3, 4);
   if ((instruction->op == AGX_APPLE9_VIR_FSUB) ^ !!(neg_mask & 2))
      set_bits(bytes, 43, 1, 1);

   const unsigned dst = a9_phys_dst(instruction, phys);
   const unsigned s0 = instruction->srcs[0].kind == A9_LOC_UNIFORM ? 0u : src[0];
   const unsigned s1 = instruction->srcs[1].kind == A9_LOC_UNIFORM ? 0u : src[1];
   set_bits(bytes, 21, 1, 1);
   if (!a9_scat2_regs(bytes, dst, s0, s1, live,
                      is_export ? AGX_APPLE9_PUBLICATION_COUNT : AGX_APPLE9_GPR_COUNT))
      return false;
   pack_binary_uniforms(bytes, instruction, src, false);
   /* An FP16 source converted on read (Metal's encodings of our own
    * kernels): the width bit (8 for A, 24 for B) clears and bit 35 or 36
    * selects the high half, which the four-byte form cannot name. */
   if (instruction->srcs[0].half || instruction->srcs[1].half) {
      if (is_project || is_export ||
          instruction->srcs[0].sext || instruction->srcs[1].sext)
         return false;
      for (unsigned s = 0; s < 2; ++s) {
         if (!instruction->srcs[s].half)
            continue;
         if (instruction->srcs[s].kind == A9_LOC_UNIFORM)
            return false;
         set_bits(bytes, s ? 24 : 8, 1, 0);
         set_bits(bytes, 35 + s, 1, instruction->srcs[s].hi);
      }
   }
   if (is_project) {
      if (instruction->immediate > AGX_APPLE9_MAX_VARYING_COMPONENTS)
         return false;
      bytes[5] = instruction->immediate;
      bytes[7] = (uint8_t)(((src[0] >> 6) & 1u) |
                           (((src[1] >> 6) & 1u) << 2) |
                           (((dst >> 6) & 1u) << 4));
      *packed_layout = AGX_APPLE9_DEPENDENCY_NONE;
      packed_init(packed, bytes, 8);
   } else if (is_export) {
      if (dst >= AGX_APPLE9_PUBLICATION_COUNT ||
          src[0] >= AGX_APPLE9_GPR_COUNT || src[1] >= AGX_APPLE9_GPR_COUNT)
         return false;
      bytes[4] |= 0x41;
      if (dst >= 128)
         set_bits(bytes, 50, 1, (dst >> 7) & 1);
      if (instruction->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      if (instruction->producer_scoreboard_slot)
         set_bits(bytes, 58, 3, instruction->producer_scoreboard_slot - 1);
      *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63;
      packed_init(packed, bytes, 8);
   } else {
      const bool has_abs = abs_mask != 0;
      const bool needs_ext = has_abs || instruction->saturate || !!(neg_mask & 1u);
      const bool is_base =
         !needs_ext &&
         instruction->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE &&
         instruction->srcs[0].kind != A9_LOC_UNIFORM &&
         instruction->srcs[1].kind != A9_LOC_UNIFORM &&
         !instruction->srcs[0].hi && !instruction->srcs[1].hi &&
         instruction->op != AGX_APPLE9_VIR_FSUB && !neg_mask &&
         dst < 64 && s0 < 64 && s1 < 64;
      unsigned length;
      if (is_base) {
         set_bits(bytes, 18, 1, 0);
         length = 4;
         *packed_layout = AGX_APPLE9_DEPENDENCY_NONE;
      } else if (needs_ext) {
         set_bits(bytes, 32, 2, has_abs ? 2 : 1);
         set_bits(bytes, 49, 1, neg_mask & 1);
         if (has_abs)
            set_bits(bytes, 64, 2, abs_mask);
         if (instruction->saturate)
            set_bits(bytes, 57, 1, 1);
         length = has_abs ? (instruction->op == AGX_APPLE9_VIR_FMUL ? 12 : 10) : 8;
         *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63;
      } else {
         length = 6;
         *packed_layout = AGX_APPLE9_DEPENDENCY_INDEX_45_47;
      }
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

/* Exact O(1) IEEE-754 bit extraction for Apple9 FP32 minifloat immediates:
 * - Narrow (3-bit mantissa): 0.0, subnormals m * 2^-5 (m=1..7, exp_code=8),
 *   and normals (1 + m/8) * 2^(e-11) for e=9..15 (IEEE exp 125..131).
 * - Wide (4-bit mantissa): adds odd 4-bit mantissas for normals e=9..15 with
 *   *low = true. */
bool
agx_apple9_encode_float_immediate_wide(uint32_t bits, uint8_t *encoded,
                                       bool *low)
{
   const uint32_t mag = bits & 0x7fffffffu;
   *encoded = 0;
   *low = false;
   if (mag == 0) {
      *encoded = 0x81;
      return true;
   }
   const unsigned exp = (mag >> 23) & 0xffu;
   const unsigned frac = mag & 0x7fffffu;
   if (exp >= 125 && exp <= 131) {
      if (frac & 0x7ffffu)
         return false;
      const unsigned m4 = frac >> 19;
      *encoded = (uint8_t)(((exp - 116) << 4) | (m4 & ~1u) | 1u);
      *low = (m4 & 1u) != 0;
      return true;
   }
   if (exp >= 122 && exp <= 124) {
      const unsigned shift = 20u + (125u - exp);
      if (frac & ((1u << shift) - 1u))
         return false;
      const unsigned m = (0x800000u | frac) >> shift;
      *encoded = (uint8_t)(0x80u | (m << 1) | 1u);
      return true;
   }
   return false;
}

bool
agx_apple9_encode_float_immediate(uint32_t bits, uint8_t *encoded)
{
   bool low = false;
   if (!agx_apple9_encode_float_immediate_wide(bits, encoded, &low) || low) {
      *encoded = 0;
      return false;
   }
   return true;
}

static bool
pack_float2_immediate(const struct agx_apple9_vir_instr *instruction,
                      const uint8_t *phys,
                      struct agx_apple9_packed_instruction *packed,
                      enum agx_apple9_dependency_layout *packed_layout)
{
   const uint32_t bits = instruction->immediate;
   bool extended = instruction->saturate;
   uint8_t encoded;
   bool low;
   if (instruction->nr_srcs != 1 || !a9_dst_valid(instruction->dst) ||
       !a9_src_is_reg(instruction->srcs[0]))
      return false;
   const unsigned dst = a9_phys_dst(instruction, phys);
   const unsigned s0 = a9_phys_src(instruction, phys, 0);
   if (dst >= AGX_APPLE9_GPR_COUNT || s0 >= AGX_APPLE9_GPR_COUNT ||
       !agx_apple9_encode_float_immediate_wide(bits, &encoded, &low) ||
       instruction->srcs[0].abs)
      return false;

   uint8_t bytes[8];
   bool live0 = !instruction->srcs[0].kill;
   a9_encode_float2_imm(bytes, dst, encoded,
                        instruction->op == AGX_APPLE9_VIR_FMUL_IMM, bits >> 31,
                        extended, low, s0, instruction->srcs[0].neg, live0,
                        !live0, extended && instruction->saturate);
   *packed_layout = extended ? AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63
                             : AGX_APPLE9_DEPENDENCY_INDEX_45_47;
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
                    struct agx_apple9_packed_instruction *packed,
                    enum agx_apple9_dependency_layout *packed_layout)
{
   uint32_t source[3];
   uint8_t live;
   bool is_export = a9_dst_is_pub(I->dst);
   if (!a9_dst_valid(I->dst) ||
       !apple9_pack_alu_srcs(I, phys, 2, source, &live) ||
       I->srcs[0].kind == A9_LOC_IMM ||
       (a9_src_is_inline(I->srcs[0]) && a9_src_is_inline(I->srcs[1])))
      return false;
   const unsigned dst = a9_phys_dst(I, phys);
   if (is_export &&
       (dst >= AGX_APPLE9_PUBLICATION_COUNT ||
        source[0] >= AGX_APPLE9_GPR_COUNT || source[1] >= AGX_APPLE9_GPR_COUNT))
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

   const bool s0_inline = a9_src_is_inline(I->srcs[0]);
   const bool s1_inline = a9_src_is_inline(I->srcs[1]);
   if (!s0_inline && !s1_inline && source[0] == source[1] && (live & 3u))
      live |= 3u;
   if (live & 2u)
      set_bits(bytes, 21, 1, 1);
   if (!a9_scat2_regs(bytes, dst, s0_inline ? 0 : source[0],
                      s1_inline ? 0 : source[1], live,
                      is_export ? AGX_APPLE9_PUBLICATION_COUNT : AGX_APPLE9_GPR_COUNT))
      return false;
   if (is_export) {
      bytes[4] |= 0x40;
      if (dst >= 128)
         set_bits(bytes, 50, 1, (dst >> 7) & 1);
      set_bits(bytes, 21, 1, 1);
      if (I->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      if (I->producer_scoreboard_slot)
         set_bits(bytes, 58, 3, I->producer_scoreboard_slot - 1);
   }
   pack_binary_uniforms(bytes, I, source, false);
   if (I->srcs[1].kind == A9_LOC_IMM) {
      assert(source[1] <= UINT8_MAX);
      set_bits(bytes, 21, 1, 0);
      a9_scat2_imm_u8(bytes, source[1], true);
   }
   *packed_layout = AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63;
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
   bool is_export = a9_dst_is_pub(I->dst);
   if (a9_dst_valid(I->dst) && I->nr_srcs == 2 &&
       !a9_src_is_inline(I->srcs[0]) && !a9_src_is_inline(I->srcs[1]) &&
       apple9_pack_alu_srcs(I, phys, 2, source, &live)) {
      const unsigned dst = a9_phys_dst(I, phys);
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
   return pack_logic_extended(I, phys, packed, packed_layout);
}

static bool
pack_uniform_store(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                   struct agx_apple9_packed_instruction *packed,
                   enum agx_apple9_dependency_layout *packed_layout)
{
   bool copy = I->u.uni.op == 0;
   bool add = I->u.uni.op == AGX_APPLE9_VIR_IADD ||
              I->u.uni.op == AGX_APPLE9_VIR_ISUB;
   bool mad = I->u.uni.op == AGX_APPLE9_VIR_IMAD;
   bool wide = I->u.uni.op == AGX_APPLE9_VIR_IMUL_WIDE;
   if ((!copy && !add && !mad && !wide) ||
       I->immediate >= AGX_APPLE9_UNIFORM_COUNT ||
       I->nr_srcs != (copy ? 1 : mad ? 3 : 2) ||
       (wide && ((I->immediate & 1) || I->immediate + 1 >= AGX_APPLE9_UNIFORM_COUNT)))
      return false;
   unsigned regs[3];
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (!a9_src_is_reg(I->srcs[s]))
         return false;
      regs[s] = a9_phys_src(I, phys, s);
      if (regs[s] >= AGX_APPLE9_GPR_COUNT)
         return false;
   }
   if (copy && I->immediate < 64) {
      const bool src_live = !I->srcs[0].kill;
      uint8_t compact_bytes[4];
      if (agx_apple9_encode_mov4(compact_bytes, I->immediate, regs[0],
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
         bytes[10] = I->u.uni.is_signed ? 0x1e : 0x0a;
      }
   } else if (add && I->u.uni.op == AGX_APPLE9_VIR_ISUB) {
      bytes[0] = 0x1f;
   }
   /* COPY is IADD with an inline integer zero, not a read of GPR r0. */
   if (copy) {
      bytes[9] = 1;          /* Source B uses the alternative operand file. */
      set_bits(bytes, 66, 1, 0); /* Select an integer immediate, not a uniform. */
   }
   set_bits(bytes, 25, 8, I->immediate);
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      set_bits(bytes, 42 + 9 * s, 7, regs[s]);
      if (!I->srcs[s].kill) {
         set_bits(bytes, 49 + 9 * s, 1, 1);
         set_bits(bytes, (mad || wide ? 73 : 65) + s, 1, 0);
      }
   }
   packed_init(packed, bytes, mad || wide ? 12 : 10);
   return true;
}

static bool
pack_minmax(const struct agx_apple9_vir_instr *instruction, const uint8_t *phys,
            struct agx_apple9_packed_instruction *packed)
{
   uint32_t source[3];
   uint8_t live;
   if (!a9_dst_valid(instruction->dst) ||
       !apple9_pack_alu_srcs(instruction, phys, 2, source, &live) ||
       instruction->srcs[0].kind == A9_LOC_IMM ||
       (a9_src_is_inline(instruction->srcs[0]) &&
        a9_src_is_inline(instruction->srcs[1])))
      return false;
   const struct agx_apple9_vir_opcode_info *info =
      &agx_apple9_vir_opcodes[instruction->op];
   const struct agx_apple9_minmax_desc *desc =
      &agx_apple9_minmax_table[info->family_index];
   bool half = !!(info->props & AGX_APPLE9_VIR_PROP_HALF_OP);
   bool floating = desc->floating;
   /* FP32 min/max takes a wide minifloat operand B; integer min/max takes
    * an 8-bit unsigned immediate (0..255). */
   if (instruction->srcs[1].kind == A9_LOC_IMM && instruction->srcs[1].neg)
      return false;
   if (instruction->srcs[0].abs || instruction->srcs[1].abs ||
       instruction->srcs[0].neg || (!floating && instruction->srcs[1].neg))
      return false;
   uint8_t select = desc->select;

   uint8_t bytes[6] = {0x02, 0x01, 0x1e, 0x05, select, 0x00};

   set_bits(bytes, 21, 1, 1);
   if (!a9_scat2_regs(bytes, a9_phys_dst(instruction, phys),
                      a9_src_is_inline(instruction->srcs[0]) ? 0 : source[0],
                      a9_src_is_inline(instruction->srcs[1]) ? 0 : source[1],
                      live, AGX_APPLE9_GPR_COUNT))
      return false;
   if (instruction->srcs[1].neg) {
      set_bits(bytes, 18, 1, 0);
      set_bits(bytes, 43, 1, 1);
   }
   if (half) {
      set_bits(bytes, 8, 1, 0);
      set_bits(bytes, 17, 1, 0);
      set_bits(bytes, 24, 1, 0);
   }
   pack_binary_uniforms(bytes, instruction, source, half);
   if (instruction->srcs[1].kind == A9_LOC_IMM) {
      if (floating) {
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
            struct agx_apple9_packed_instruction *packed,
            enum agx_apple9_dependency_layout *packed_layout)
{
   bool half = instruction->half_op;
   uint32_t source[4];
   uint8_t live;
   if (!a9_dst_valid(instruction->dst) ||
       !apple9_pack_alu_srcs(instruction, phys, 4, source, &live))
      return false;
   unsigned dst = a9_phys_dst(instruction, phys);
   if (dst >= AGX_APPLE9_GPR_COUNT)
      return false;
   unsigned abs_mask = 0, neg_mask = 0, imm_mask = 0;
   for (unsigned s = 0; s < 4; ++s) {
      unsigned bit = BITFIELD_BIT(s);
      if (instruction->srcs[s].abs) abs_mask |= bit;
      if (instruction->srcs[s].neg) neg_mask |= bit;
      if (instruction->srcs[s].kind == A9_LOC_IMM) imm_mask |= bit;
   }
   bool extended = !half && !!(abs_mask & 3u);
   if ((imm_mask & 1) ||
       ((imm_mask & 14) && half) ||
       ((abs_mask | neg_mask) & imm_mask) ||
       ((imm_mask & 12) && !instruction->select_float_immediates &&
        ((abs_mask | neg_mask) & 12)))
      return false;

   uint8_t bytes[14] = {0x02, 0x01, 0x1f, 0x01, 0x82,
                        0x00, 0x05, 0x00, 0x80, 0x00};

   const unsigned condition = instruction->immediate & 0xff;
   if ((abs_mask || neg_mask) &&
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

   bytes[6] = condition;
   if (instruction->immediate & AGX_APPLE9_SELECT_EQUALITY)
      bytes[4] |= 0x04;

   a9_scat4_dst(bytes, dst);
   for (unsigned s = 0; s < 4; ++s)
      a9_scat4_gpr(bytes, s, source[s], live & BITFIELD_BIT(s));
   for (unsigned s = 0; s < 4; ++s) {
      if (instruction->srcs[s].kind == A9_LOC_UNIFORM) {
         a9_scat4_uniform(bytes, s, source[s]);
      } else if (s == 1 && instruction->srcs[1].kind == A9_LOC_IMM) {
         set_bits(bytes, 31, 1, 1);
         if (!pack_compare_literal(bytes, instruction, source[1], 52, 57))
            return false;
      } else if (instruction->srcs[s].kind == A9_LOC_IMM) {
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
      set_bits(bytes, 96, 2, abs_mask & 3);
   }
   if (((abs_mask | neg_mask) & 12) ||
       (instruction->select_float_immediates && (imm_mask & 12)))
      set_bits(bytes, 18, 1, 0);
   set_bits(bytes, 35, 1, !!(abs_mask & 4));
   set_bits(bytes, 36, 1, !!(neg_mask & 4));
   set_bits(bytes, 67, 1, !!(abs_mask & 8));
   set_bits(bytes, 68, 1, !!(neg_mask & 8));
   set_bits(bytes, 59, 1, !!(neg_mask & 2));
   set_bits(bytes, 65, 1, !!(neg_mask & 1));
   if (half) {
      if (abs_mask || neg_mask)
         return false;
      /* HALF_COMPARE_SELECT narrows only the FP16 compare inputs (bits 8 & 24);
       * bit 17 stays 1 when dst.half is false (32-bit bcsel arms and 0/1
       * Boolean materializations from FP16 comparisons), while future 16-bit
       * dst selects can set dst.half = true orthogonally. */
      set_bits(bytes, 8, 1, 0);
      set_bits(bytes, 24, 1, 0);
      if (instruction->dst.half)
         set_bits(bytes, 17, 1, 0);
   } else if (instruction->dst.half) {
      return false;
   }
   *packed_layout = extended ? AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95
                             : AGX_APPLE9_DEPENDENCY_INDEX_61_63;
   packed_init(packed, bytes, extended ? 14 : 10);
   return true;
}

static bool
pack_predicate_compare(const struct agx_apple9_vir_instr *instruction,
                       const uint8_t *phys,
                       struct agx_apple9_packed_instruction *packed,
                       enum agx_apple9_dependency_layout *packed_layout)
{
   const bool half = instruction->half_op;
   const bool extended_form =
      instruction->u.pred.form == AGX_APPLE9_PREDICATE_FORM_EXTENDED;
   const bool loop_form =
      instruction->u.pred.form == AGX_APPLE9_PREDICATE_FORM_LOOP;
   const bool short_form =
      instruction->u.pred.form == AGX_APPLE9_PREDICATE_FORM_SHORT;
   if ((!short_form && !extended_form && !loop_form) || (half && loop_form) ||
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
   if (!apple9_pack_alu_srcs(instruction, phys, 2, source, &live) ||
       instruction->srcs[0].kind == A9_LOC_IMM ||
       (instruction->srcs[1].kind == A9_LOC_IMM && (half || loop_form)))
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
         if (instruction->srcs[s].kind == A9_LOC_UNIFORM)
            a9_scat4_uniform(bytes, s, source[s]);
      }
   }
   if (instruction->srcs[1].kind == A9_LOC_IMM &&
       !pack_compare_literal(bytes, instruction, source[1],
                             short_form ? 36 : 52, short_form ? 41 : 57))
      return false;
   *packed_layout = short_form ? AGX_APPLE9_DEPENDENCY_INDEX_45_47
                               : AGX_APPLE9_DEPENDENCY_INDEX_61_63;
   packed_init(packed, bytes, short_form ? 6 : 10);
   return true;
}

static void
apple9_mem_live_flags(const struct agx_apple9_vir_instr *I, unsigned data,
                      unsigned data_gprs, unsigned index, bool indirect,
                      unsigned ptr, bool *release_data, bool *release_index,
                      bool *release_ptr)
{
   bool data_live = false;
   for (unsigned c = 0; c < data_gprs; ++c)
      data_live |= a9_src_live(I, c);
   bool index_live = a9_src_live(I, data_gprs);
   bool ptr_live =
      indirect && (a9_src_live(I, data_gprs + 1) || a9_src_live(I, data_gprs + 2));
   bool idx_in_data = index >= data && index < data + data_gprs;
   bool idx_in_ptr = indirect && (index == ptr || index == ptr + 1);
   bool data_ov_ptr = indirect && ptr < data + data_gprs && data < ptr + 2;
   *release_index = !index_live && !(data_live && idx_in_data) && !(ptr_live && idx_in_ptr);
   if (release_data)
      *release_data = !data_live && !(index_live && idx_in_data) && !(ptr_live && data_ov_ptr);
   *release_ptr = indirect && !ptr_live && !(index_live && idx_in_ptr) && !(data_live && data_ov_ptr);
}

static bool
pack_device_load(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                 struct agx_apple9_packed_instruction *packed)
{
   const unsigned comps = I->dst.comps ? I->dst.comps : 1;
   const bool pointer =
      I->u.mem.device_load_index_kind == AGX_APPLE9_DEVICE_LOAD_INDEX_NONE;
   const bool indirect = !pointer && I->nr_srcs == 3u;
   if (!a9_dst_valid(I->dst) || I->immediate > UINT8_MAX ||
       (I->u.mem.device_load_flags & ~AGX_APPLE9_DEVICE_LOAD_HAS_NEXT) ||
       !apple9_device_load_slot_valid(I->producer_scoreboard_slot) ||
       (pointer
           ? (I->nr_srcs != 2 || I->u.mem.index_shift)
           : ((I->u.mem.device_load_index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR &&
               I->u.mem.device_load_index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR) ||
              (I->nr_srcs != 1u && I->nr_srcs != 3u))))
      return false;

   const unsigned bits = I->u.mem.bits ? I->u.mem.bits : 32;
   const unsigned mem_comps = I->u.mem.components ? I->u.mem.components : comps;
   uint8_t fmt;
   unsigned gprs;
   if (bits == 16 && (mem_comps == 2 || mem_comps == 4)) {
      gprs = mem_comps / 2;
      if (comps != gprs)
         return false;
      fmt = mem_comps == 4 ? 0x07 : 0x09;
   } else if (comps == 1 && (bits == 8 || bits == 16 || bits == 32)) {
      static const uint8_t s_fmt[] = {0x21, 0x01, 0x11};
      const unsigned sz = bits == 8 ? 0 : bits == 16 ? 1 : 2;
      gprs = 1;
      fmt = s_fmt[sz];
   } else if (bits == 32 && comps >= 2 && comps <= 4) {
      static const uint8_t v_fmt[] = {0x11, 0x19, 0x1d, 0x17};
      gprs = comps;
      fmt = v_fmt[comps - 1];
   } else {
      return false;
   }

   const unsigned dst = a9_phys_dst(I, phys);
   if (dst >= AGX_APPLE9_GPR_COUNT || dst > AGX_APPLE9_GPR_COUNT - gprs)
      return false;
   uint8_t encoded_index = 0;
   if (!pointer) {
      if (!a9_src_is_reg(a9_src_at(I, 0)))
         return false;
      const unsigned index = a9_phys_src(I, phys, 0);
      if (index >= AGX_APPLE9_GPR_COUNT)
         return false;
      encoded_index = a9_src_live(I, 0) ? index : (0x80u | index);
   }

   uint8_t bytes[14];
   /* pack_memory_address() writes shift bits 1..3 of bytes[12]; base tail is 0x40. */
   a9_encode_device_load(
      bytes, !!(I->u.mem.device_load_flags & AGX_APPLE9_DEVICE_LOAD_HAS_NEXT), dst,
      I->immediate, encoded_index, !pointer, fmt,
      I->producer_scoreboard_slot - AGX_APPLE9_SCOREBOARD_SLOT_1, 0x40u);
   if (pointer || indirect) {
      const unsigned base_src = pointer ? 0 : 1;
      if (!a9_src_is_reg(a9_src_at(I, base_src)) ||
          !a9_src_is_reg(a9_src_at(I, base_src + 1)))
         return false;
      const unsigned address = a9_phys_src(I, phys, base_src);
      if (address >= AGX_APPLE9_GPR_COUNT - 1 ||
          a9_phys_src(I, phys, base_src + 1) != address + 1)
         return false;
      bytes[4] = address;
      bytes[12] = pointer ? ((bytes[12] & ~0x40u) | 0x20u) : (bytes[12] | 0x20u);
      if (!a9_src_live(I, base_src) && !a9_src_live(I, base_src + 1))
         bytes[9] |= 0x04;
   }
   if (I->memory_coherent)
      bytes[11] &= ~0x40;
   packed_init(packed, bytes, sizeof(bytes));
   return pack_memory_address(I, packed);
}

static bool
pack_device_store(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                  struct agx_apple9_packed_instruction *packed)
{
   const unsigned comps = I->u.mem.components;
   const unsigned gprs = agx_apple9_mem_data_gprs(I);
   const bool indirect = I->nr_srcs == gprs + 3u;
   if (comps < 1 || comps > 4 ||
       (!indirect && I->nr_srcs != gprs + 1u) ||
       I->immediate > UINT8_MAX)
      return false;

   uint8_t b8;
   if (I->u.mem.bits == 16 && (comps == 2 || comps == 4)) {
      b8 = comps == 4 ? 0x07 : 0x09;
   } else if (comps == 1 &&
              (I->u.mem.bits == 8 || I->u.mem.bits == 16 || I->u.mem.bits == 32)) {
      static const uint8_t s_b8[] = {0x21, 0x01, 0x11};
      b8 = s_b8[I->u.mem.bits == 8 ? 0 : I->u.mem.bits == 16 ? 1 : 2];
   } else if (I->u.mem.bits == 32 && comps >= 2 && comps <= 4) {
      static const uint8_t v_b8[] = {0x11, 0x19, 0x1d, 0x17};
      b8 = v_b8[comps - 1];
   } else {
      return false;
   }

   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (!a9_src_is_reg(a9_src_at(I, s)))
         return false;
   }
   const unsigned data = a9_phys_src(I, phys, 0);
   const unsigned index = a9_phys_src(I, phys, gprs);
   if (data >= AGX_APPLE9_GPR_COUNT || data > AGX_APPLE9_GPR_COUNT - gprs ||
       index >= AGX_APPLE9_GPR_COUNT)
      return false;
   for (unsigned c = 1; c < gprs; ++c) {
      if (a9_phys_src(I, phys, c) != data + c)
         return false;
   }
   unsigned address = 0;
   if (indirect) {
      address = a9_phys_src(I, phys, gprs + 1);
      if (address >= AGX_APPLE9_GPR_COUNT - 1 ||
          a9_phys_src(I, phys, gprs + 2) != address + 1)
         return false;
   }
   bool release_index, release_ptr;
   apple9_mem_live_flags(I, data, gprs, index, indirect,
                         address, NULL, &release_index, &release_ptr);

   uint8_t bytes[14];
   /* pack_memory_address() writes shift bits across bytes[11] bit 7 and
    * bytes[12] bits 0..1; base b11 and tail are both 0x10. */
   a9_encode_device_store_raw(bytes, data, I->immediate, index, release_index,
                              b8, 0x10u, 0x10u);
   if (indirect) {
      bytes[4] = address;
      bytes[12] |= 0x08;
      if (release_ptr)
         bytes[9] |= 0x01;
   }
   if (I->memory_coherent)
      bytes[11] &= ~0x10;
   packed_init(packed, bytes, sizeof(bytes));
   return pack_memory_address(I, packed);
}

static bool
pack_device_atomic(const struct agx_apple9_vir_instr *I, const uint8_t *phys,
                   struct agx_apple9_packed_instruction *packed)
{
   const unsigned comps = I->u.mem.components;
   const unsigned expected_comps =
      I->u.mem.atomic_op == AGX_APPLE9_ATOMIC_CMPXCHG ? 2 : 1;
   const bool indirect = I->nr_srcs == comps + 3u;
   if (I->u.mem.bits != 32 ||
       (!indirect && I->nr_srcs != comps + 1u) ||
       comps != expected_comps || !agx_apple9_atomic_op_valid(I->u.mem.atomic_op))
      return false;

   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (!a9_src_is_reg(a9_src_at(I, s)))
         return false;
   }
   const unsigned data = a9_phys_src(I, phys, 0);
   const unsigned index = a9_phys_src(I, phys, comps);
   if (index >= AGX_APPLE9_GPR_COUNT || data + comps > AGX_APPLE9_GPR_COUNT)
      return false;
   for (unsigned c = 1; c < comps; ++c) {
      if (a9_phys_src(I, phys, c) != data + c)
         return false;
   }
   unsigned base = I->immediate;
   if (indirect) {
      base = a9_phys_src(I, phys, comps + 1);
      if (base >= AGX_APPLE9_GPR_COUNT - 1 ||
          a9_phys_src(I, phys, comps + 2) != base + 1)
         return false;
   } else if (base >= 128) {
      return false;
   }

   uint8_t bytes[14];
   a9_encode_device_atomic_raw(bytes, base, data, index, !I->u.mem.atomic_discard,
                               I->u.mem.atomic_op);
   bool release_data, release_index, release_ptr;
   apple9_mem_live_flags(I, data, comps, index, indirect, base,
                         &release_data, &release_index, &release_ptr);
   if (release_index)
      bytes[8] |= 0x01;
   if (release_data)
      bytes[9] |= 0x40;
   if (indirect) {
      if (release_ptr)
         bytes[9] |= 0x20;
      bytes[13] |= 0x01;
   }
   packed_init(packed, bytes, sizeof(bytes));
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
      if (instruction->nr_srcs != 0 || instruction->immediate != 0 ||
          a9_dst_valid(instruction->dst))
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
      return pack_float2(instruction, phys, packed, packed_layout);
   case AGX_APPLE9_VIR_FAMILY_FLOAT2_IMM:
      return pack_float2_immediate(instruction, phys, packed, packed_layout);
   case AGX_APPLE9_VIR_FAMILY_IADD:
      return pack_iadd(instruction, phys, packed);
   case AGX_APPLE9_VIR_FAMILY_LOGIC:
      return pack_logic(instruction, phys, packed, packed_layout);
   case AGX_APPLE9_VIR_FAMILY_SHIFT:
      return pack_shift(instruction, phys, packed);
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
   case AGX_APPLE9_VIR_STORE_UNIFORM:
      return pack_uniform_store(instruction, phys, packed, packed_layout);
   case AGX_APPLE9_VIR_IMUL_WIDE:
      return pack_mul_wide(instruction, phys, packed);
   case AGX_APPLE9_VIR_DEVICE_LOAD:
      return pack_device_load(instruction, phys, packed);
   case AGX_APPLE9_VIR_DEVICE_STORE:
      return pack_device_store(instruction, phys, packed);
   case AGX_APPLE9_VIR_DEVICE_ATOMIC:
      return pack_device_atomic(instruction, phys, packed);
   case AGX_APPLE9_VIR_TEXTURE_SAMPLE: {
      const bool has_tex_bindless =
         instruction->u.tex.texture_bindless || instruction->u.tex.texture_uniform_bindless;
      const bool has_samp_bindless =
         instruction->u.tex.sampler_bindless || instruction->u.tex.sampler_uniform_bindless;
      const unsigned table_sources =
         instruction->u.tex.texture_bindless + instruction->u.tex.sampler_bindless;
      const bool lod = instruction->u.tex.form == AGX_APPLE9_TEX_FORM_LOD;
      const bool multisampled = instruction->u.tex.multisampled;
      const bool gradient = instruction->u.tex.form == AGX_APPLE9_TEX_FORM_GRAD;
      const bool extended = lod || gradient;
      const bool is_1d_single =
         !extended && instruction->u.tex.dimension == 5 &&
         !instruction->u.tex.shadow;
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
      unsigned mask = instruction->u.tex.result_mask ?
         instruction->u.tex.result_mask : 0xf;
      if (!a9_dst_valid(instruction->dst) ||
          (instruction->u.tex.form > AGX_APPLE9_TEX_FORM_GRAD) ||
          (instruction->u.tex.texture_bindless && instruction->u.tex.texture_uniform_bindless) ||
          (instruction->u.tex.sampler_bindless && instruction->u.tex.sampler_uniform_bindless) ||
          (has_samp_bindless && !has_tex_bindless) ||
          !nr_srcs_ok ||
          mask > 0xf ||
          instruction->dst.comps != util_bitcount(mask) + instruction->u.tex.sparse ||
          (!instruction->u.tex.texture_uniform_bindless &&
           instruction->u.tex.texture_index >= AGX_APPLE9_GRAPHICS_MAX_TEXTURES) ||
          (!instruction->u.tex.sampler_uniform_bindless &&
           instruction->u.tex.sampler_index >= AGX_APPLE9_GRAPHICS_MAX_SAMPLERS) ||
          instruction->immediate > (lod ? 2u : 0u) ||
          (instruction->u.tex.imm_lod &&
           (extended || multisampled || instruction->u.tex.shadow ||
            instruction->u.tex.fetch || instruction->u.tex.lod_query ||
            instruction->u.tex.gather || instruction->u.tex.min_lod ||
            instruction->u.tex.has_offset ||
            instruction->u.tex.dimension != 0 ||
            instruction->u.tex.imm_lod_uq4_2 > 63 ||
            (has_tex_bindless && instruction->u.tex.imm_lod_uq4_2 != 0))) ||
          (instruction->immediate == 2u &&
           (instruction->u.tex.fetch || multisampled ||
            instruction->u.tex.min_lod ||
            (instruction->u.tex.dimension != 2 &&
             !(instruction->u.tex.dimension == 4 &&
               instruction->u.tex.shadow)))) ||
          instruction->u.tex.dimension >= AGX_APPLE9_TEXTURE_DIM_COUNT ||
          instruction->producer_scoreboard_slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
          instruction->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)
         return false;
      for (unsigned s = 0; s < instruction->nr_srcs; ++s) {
         if (!a9_src_is_reg(a9_src_at(instruction, s)))
            return false;
      }
      unsigned dst = a9_phys_dst(instruction, phys);
      unsigned coord = a9_phys_src(instruction, phys, 0);
      bool grad_volume_block =
         instruction->u.tex.dimension == 3 ||
         instruction->u.tex.dimension == 1 ||
         instruction->u.tex.dimension == 4;
      const unsigned coord_align_mask =
         gradient ? (grad_volume_block ? 15u : 3u)
         : extended ? 3u
         : is_1d_single ? 0u
                        : 1u;
      const unsigned coord_max =
         gradient ? (grad_volume_block ? 240u : 248u)
         : extended ? 252u
                    : (coord_srcs == 1u ? 255u : 254u);
      if (dst + instruction->dst.comps > AGX_APPLE9_GPR_COUNT ||
          coord > coord_max ||
          (coord & coord_align_mask) ||
          (!gradient && coord_srcs >= 2u && a9_phys_src(instruction, phys, 1) != coord + 1) ||
          (!gradient && extended &&
           (a9_phys_src(instruction, phys, 2) != coord + 2 ||
            a9_phys_src(instruction, phys, 3) != coord + 3)))
         return false;

      uint16_t mode = AGX_APPLE9_TEXTURE_MODE_INVALID;
      uint8_t b10 = 0x10, b11 = 0;
      if (instruction->u.tex.imm_lod) {
         mode = 0x0009;
         b11 = instruction->u.tex.imm_lod_uq4_2;
      } else if (instruction->u.tex.fetch || multisampled) {
         if (instruction->immediate || instruction->u.tex.shadow ||
             instruction->u.tex.min_lod || instruction->u.tex.lod_query ||
             instruction->u.tex.gather || instruction->u.tex.has_offset ||
             (instruction->u.tex.fetch && multisampled))
            return false;
         if (!lod) {
            if (!instruction->u.tex.fetch || instruction->u.tex.dimension != 0)
               return false;
            mode = 0x0117;
         } else {
            mode = instruction->u.tex.fetch
                      ? agx_apple9_texture_fetch_modes[instruction->u.tex.dimension]
                      : agx_apple9_texture_ms_modes[instruction->u.tex.dimension];
         }
         b10 = 0;
      } else {
         if (instruction->u.tex.min_lod &&
             (instruction->u.tex.lod_query || instruction->u.tex.gather))
            return false;
         if (!extended && instruction->u.tex.dimension != 0 &&
             instruction->u.tex.dimension != 5 &&
             instruction->u.tex.dimension != 6)
            return false;
         enum agx_apple9_texture_mode_kind kind =
            gradient ? AGX_APPLE9_TEX_MODE_GRAD
            : (!lod || instruction->immediate == 2) ? AGX_APPLE9_TEX_MODE_IMPLICIT
            : instruction->immediate ? AGX_APPLE9_TEX_MODE_BIAS
                                     : AGX_APPLE9_TEX_MODE_EXPLICIT_LOD;
         mode = agx_apple9_texture_modes[kind][instruction->u.tex.dimension]
                                        [instruction->u.tex.shadow]
                                        [instruction->u.tex.min_lod]
                                        [instruction->u.tex.has_offset];
      }
      if (mode == AGX_APPLE9_TEXTURE_MODE_INVALID)
         return false;
      if (instruction->u.tex.shadow)
         b10 = 0;
      if (instruction->u.tex.lod_query) {
         if (gradient || multisampled || instruction->u.tex.shadow ||
             instruction->u.tex.fetch || instruction->u.tex.has_offset ||
             (mask & ~3u))
            return false;
         b10 = 0x20;
      }
      if (instruction->u.tex.gather) {
         if (gradient || multisampled || instruction->u.tex.fetch ||
             instruction->u.tex.lod_query || mask != 0xf ||
             instruction->u.tex.gather_component > 3)
            return false;
         mask = 1u << instruction->u.tex.gather_component;
         b10 = 0;
      }
      if (instruction->u.tex.sparse) {
         if (instruction->u.tex.lod_query)
            return false;
         b10 |= 0x02;
      }

      static const uint8_t selectors[16] = {
         0, 0, 1, 5, 2, 8, 9, 6, 3, 4, 10, 13, 11, 12, 14, 7,
      };
      unsigned tag = instruction->producer_scoreboard_slot - 1;
      uint8_t bytes[14];
      a9_encode_tex_base(bytes, dst, coord,
                         has_tex_bindless ? 0 : instruction->u.tex.texture_index,
                         has_samp_bindless ? 0 : instruction->u.tex.sampler_index,
                         instruction->memory_coherent, instruction->u.tex.gather,
                         selectors[mask], tag, tag, mode, b10, b11);
      if (instruction->u.tex.has_offset) {
         a9_patch_tex_offset(bytes, instruction->u.tex.offset & 15,
                             (instruction->u.tex.offset >> 4) & 15,
                             (instruction->u.tex.offset >> 8) & 15);
      }
      if (has_tex_bindless || dst + instruction->dst.comps > 64 ||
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
            unsigned texture_reg = instruction->u.tex.texture_uniform_bindless
                                      ? instruction->u.tex.texture_index
                                      : a9_phys_src(instruction, phys, texture_src);
            if (!instruction->u.tex.texture_uniform_bindless &&
                texture_reg >= AGX_APPLE9_GPR_COUNT)
               return false;
            a9_patch_tex_bindless_tex(
               wide, dst >> 6, texture_reg * 2, instruction->u.tex.texture_uniform_bindless,
               instruction->u.tex.texture_uniform_bindless
                  ? (texture_reg >> 7)
                  : !a9_src_live(instruction, texture_src));
            if (has_samp_bindless) {
               unsigned sampler_reg = instruction->u.tex.sampler_uniform_bindless
                                         ? instruction->u.tex.sampler_index
                                         : a9_phys_src(instruction, phys, instruction->nr_srcs - 1);
               if (!instruction->u.tex.sampler_uniform_bindless &&
                   sampler_reg >= AGX_APPLE9_GPR_COUNT)
                  return false;
               wide[11] |= 0x01;
               wide[14] = 0x80;
               a9_patch_tex_bindless_samp(
                  wide, sampler_reg * 2, instruction->u.tex.sampler_uniform_bindless,
                  instruction->u.tex.sampler_uniform_bindless
                     ? (sampler_reg >> 7)
                     : !a9_src_live(instruction, instruction->nr_srcs - 1));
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
   case AGX_APPLE9_VIR_FMA:
      return pack_fma(instruction, phys, packed, packed_layout);
   case AGX_APPLE9_VIR_SELECT:
      return pack_select(instruction, phys, packed, packed_layout);
   case AGX_APPLE9_VIR_PREDICATE_COMPARE:
      return pack_predicate_compare(instruction, phys, packed, packed_layout);
   default:
      break;
   }

fail:
   if (reason != NULL)
      *reason = "Apple9 packer cannot encode this virtual instruction";
   return false;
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
            if (ins->immediate || !a9_dst_valid(ins->dst) ||
                ins->dst.value >= program->value_count ||
                agx_apple9_vir_dest_components(ins) != 1 ||
                ins->nr_srcs != 4) {
               if (reason)
                  *reason = "Apple9 4x8 pack pseudo has an invalid contract";
               return false;
            }
            const unsigned dst = a9_phys_dst(ins, phys);
            if (dst >= AGX_APPLE9_GPR_COUNT) {
               if (reason)
                  *reason = "Apple9 4x8 pack destination exceeds GPR range";
               return false;
            }
            for (unsigned s = 0; s < 4; ++s) {
               const struct a9_src src = a9_src_at(ins, s);
               if ((src.hi && !src.half) ||
                   !a9_src_is_reg(src) ||
                   (src.kind == A9_LOC_SSA && src.value >= program->value_count)) {
                  if (reason)
                     *reason = "Apple9 4x8 pack pseudo has an invalid contract";
                  return false;
               }
               const unsigned reg = a9_phys_src(ins, phys, s);
               if (reg >= AGX_APPLE9_GPR_COUNT || reg == dst) {
                  if (reason)
                     *reason = "Apple9 4x8 pack source is invalid or aliases destination";
                  return false;
               }
            }
            for (unsigned pair = 0; pair < 2; ++pair) {
               const uint8_t b9 = srgb ? (pair ? 0xa2u : 0x22u)
                                       : (snorm ? 0x62u : 0xc2u);
               struct agx_apple9_vir_instr part = {
                  .op = AGX_APPLE9_VIR_PACK_NORM_PART,
                  .dst = ins->dst,
                  .immediate = (pair << 8) | b9,
                  .nr_srcs = 2,
                  .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
                  .scoreboard_slot = pair == 0 ? ins->scoreboard_slot
                                               : AGX_APPLE9_SCOREBOARD_SLOT_NONE,
               };
               for (unsigned k = 0; k < 2; ++k) {
                  const unsigned s = 2 * pair + k;
                  struct a9_src ps = a9_src_at(ins, s);
                  bool keep = !ps.kill;
                  if (pair == 0 &&
                      (ps.value == a9_src_at(ins, 2).value ||
                       ps.value == a9_src_at(ins, 3).value))
                     keep = true;
                  ps.kill = !keep;
                  part.srcs[k] = ps;
               }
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
            if (ins->immediate || !a9_dst_valid(ins->dst) ||
                ins->dst.value >= program->value_count ||
                ins->nr_srcs != 2 ||
                !a9_src_is_reg(a9_src_at(ins, 0)) ||
                !a9_src_is_reg(a9_src_at(ins, 1)) ||
                (a9_src_at(ins, 0).kind == A9_LOC_SSA &&
                 a9_src_at(ins, 0).value >= program->value_count) ||
                (a9_src_at(ins, 1).kind == A9_LOC_SSA &&
                 a9_src_at(ins, 1).value >= program->value_count)) {
               if (reason)
                  *reason = "Apple9 2x16 pack pseudo has an invalid contract";
               return false;
            }
            const unsigned dst = a9_phys_dst(ins, phys);
            const unsigned r0 = a9_phys_src(ins, phys, 0);
            const unsigned r1 = a9_phys_src(ins, phys, 1);
            if (dst >= AGX_APPLE9_GPR_COUNT ||
                r0 >= AGX_APPLE9_GPR_COUNT || r1 >= AGX_APPLE9_GPR_COUNT ||
                r0 == dst || r1 == dst) {
               if (reason)
                  *reason = "Apple9 2x16 pack operand is invalid or aliases destination";
               return false;
            }
            for (unsigned s = 0; s < 2; ++s) {
               struct a9_src ps = a9_src_at(ins, s);
               const bool keep =
                  !ps.kill || (s == 0 && a9_src_at(ins, 0).value == a9_src_at(ins, 1).value);
               ps.kill = !keep;
               struct agx_apple9_vir_instr part = {
                  .op = AGX_APPLE9_VIR_HALF_CONV,
                  .dst = ins->dst,
                  .nr_srcs = 1,
                  .srcs = {ps},
                  .immediate = (bfloat ? AGX_APPLE9_HALF_CONV_BFLOAT : 0u) |
                               (s ? AGX_APPLE9_HALF_CONV_DST_HI : 0u),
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
            if (ins->immediate || !a9_dst_valid(ins->dst) ||
                ins->dst.value >= program->value_count ||
                ins->nr_srcs != 1 ||
                !a9_src_is_reg(a9_src_at(ins, 0)) ||
                (a9_src_at(ins, 0).kind == A9_LOC_SSA &&
                 a9_src_at(ins, 0).value >= program->value_count) ||
                a9_phys_dst(ins, phys) >= AGX_APPLE9_GPR_COUNT ||
                a9_phys_src(ins, phys, 0) >= AGX_APPLE9_GPR_COUNT) {
               if (reason)
                  *reason = "Apple9 narrow float conversion has an invalid contract";
               return false;
            }
            struct agx_apple9_vir_instr conv = {
               .op = AGX_APPLE9_VIR_HALF_CONV,
               .dst = ins->dst,
               .nr_srcs = 1,
               .srcs = {a9_src_at(ins, 0)},
               .immediate = bfloat ? AGX_APPLE9_HALF_CONV_BFLOAT : 0u,
               .scoreboard_slot = ins->scoreboard_slot,
               .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
            };
            struct agx_apple9_vir_instr zero_hi = {
               .op = AGX_APPLE9_VIR_ZERO_HI16,
               .dst = ins->dst,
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
            if (ins->u.sr.kind != AGX_APPLE9_GET_SR_ZEXT16)
               break;
            if (ins->nr_srcs || !a9_dst_valid(ins->dst) ||
                ins->dst.value >= program->value_count ||
                a9_phys_dst(ins, phys) >= AGX_APPLE9_GPR_COUNT) {
               if (reason)
                  *reason = "Apple9 16-bit GET_SR pseudo has an invalid contract";
               return false;
            }
            struct agx_apple9_vir_instr sr16 = {
               .op = AGX_APPLE9_VIR_GET_SR,
               .dst = ins->dst,
               .immediate = ins->immediate & 0xffu,
               .u = { .sr = { .kind = AGX_APPLE9_GET_SR_16 } },
               .nr_srcs = 0,
               .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
               .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
            };
            struct agx_apple9_vir_instr zero_hi = {
               .op = AGX_APPLE9_VIR_ZERO_HI16,
               .dst = ins->dst,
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
            if (!a9_dst_valid(ins->dst) ||
                ins->dst.value >= program->value_count) {
               if (reason)
                  *reason = "Apple9 publication tuple has an invalid destination";
               return false;
            }
            const unsigned base = a9_phys_dst(ins, phys);
            if (ins->u.pub.layout == AGX_APPLE9_PUB_LAYOUT_PAIR) {
               const bool split = ins->immediate != 0;
               const unsigned moves = split ? 1 : 2;
               if (ins->nr_srcs != 2 || ins->dst.comps != 2 ||
                   base > AGX_APPLE9_PUBLICATION_COUNT - 2 || (base & 1u) ||
                   ins->dst.value + 1 >= program->value_count ||
                   a9_phys_dst_comp(ins, phys, 1) != base + 1 ||
                   (split && a9_src_at(ins, 0).value != a9_src_at(ins, 1).value)) {
                  if (reason)
                     *reason = "Apple9 publication pair has an invalid contract";
                  return false;
               }
               for (unsigned c = 0; c < moves; ++c) {
                  struct a9_src ps = a9_src_at(ins, c);
                  if (!a9_src_is_reg(ps) ||
                      (ps.kind == A9_LOC_SSA && ps.value >= program->value_count) ||
                      a9_phys_src(ins, phys, c) >= AGX_APPLE9_GPR_COUNT) {
                     if (reason)
                        *reason = "Apple9 publication pair source is invalid";
                     return false;
                  }
                  const bool keep =
                     !ps.kill ||
                     (c == 0 && a9_src_at(ins, 1).value == ps.value &&
                      (!split || a9_src_live(ins, 1)));
                  ps.kill = !keep;
                  struct a9_dst mdst = ins->dst;
                  mdst.value += c;
                  mdst.comps = split ? 2 : 1;
                  struct agx_apple9_vir_instr mov = {
                     .op = AGX_APPLE9_VIR_PUB_MOV,
                     .dst = mdst,
                     .nr_srcs = 1,
                     .srcs = {ps},
                     .immediate = split ? AGX_APPLE9_PUB_MOV_PAIR_SPLIT
                                        : AGX_APPLE9_PUB_MOV_PAIR_LANE_MAJOR,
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
            if (ins->u.pub.layout == AGX_APPLE9_PUB_LAYOUT_TEXTURE_COORDS) {
               if (ins->nr_srcs != 3 || ins->dst.comps != 2 ||
                   base > AGX_APPLE9_PUBLICATION_COUNT - 2 || (base & 1u) ||
                   ins->dst.value + 1 >= program->value_count ||
                   a9_phys_dst_comp(ins, phys, 1) != base + 1) {
                  if (reason)
                     *reason = "Apple9 texture coords tuple has an invalid contract";
                  return false;
               }
               for (unsigned s = 0; s < 3; ++s) {
                  struct a9_src ps = a9_src_at(ins, s);
                  if (!a9_src_is_reg(ps) ||
                      (ps.kind == A9_LOC_SSA && ps.value >= program->value_count) ||
                      a9_phys_src(ins, phys, s) >= AGX_APPLE9_GPR_COUNT) {
                     if (reason)
                        *reason = "Apple9 texture coords source is invalid";
                     return false;
                  }
               }
               for (unsigned c = 0; c < 2; ++c) {
                  struct a9_src sc = a9_src_at(ins, c);
                  struct a9_src s2 = a9_src_at(ins, 2);
                  bool dup_coord = c == 0 &&
                     (a9_src_at(ins, 0).value == a9_src_at(ins, 1).value ||
                      a9_phys_src(ins, phys, 0) == a9_phys_src(ins, phys, 1));
                  bool dup_scale = sc.value == s2.value ||
                     a9_phys_src(ins, phys, c) == a9_phys_src(ins, phys, 2);
                  bool keep_c = !sc.kill || dup_coord || (c == 0 && dup_scale) ||
                     (c == 1 && dup_scale && !s2.kill);
                  bool keep_scale = (c == 0) || !s2.kill ||
                     (dup_scale && !sc.kill);
                  sc.kill = !keep_c;
                  s2.kill = !keep_scale;
                  struct a9_dst mdst = ins->dst;
                  mdst.value += c;
                  mdst.comps = 1;
                  mdst.is_pub = 1;
                  struct agx_apple9_vir_instr mul = {
                     .op = AGX_APPLE9_VIR_FMUL,
                     .dst = mdst,
                     .nr_srcs = 2,
                     .srcs = {sc, s2},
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
            const struct agx_apple9_pub_layout_info *linfo =
               agx_apple9_pub_layout_info(ins->u.pub.layout);
            if (!linfo) {
               if (reason)
                  *reason = "Apple9 publication tuple has an unsupported layout";
               return false;
            }
            if (ins->nr_srcs != linfo->count ||
                ins->dst.comps != linfo->comps ||
                ins->producer_scoreboard_slot !=
                   AGX_APPLE9_SCOREBOARD_SLOT_NONE ||
                ins->scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE ||
                base > linfo->max_base ||
                (base & (linfo->align - 1u))) {
               if (reason)
                  *reason = "Apple9 publication tuple violates its layout contract";
               return false;
            }
            for (unsigned c = 0; c < linfo->count; ++c) {
               struct a9_src ps = a9_src_at(ins, c);
               const unsigned component =
                  c >= linfo->skip_at ? c + linfo->skip_len : c;
               if (!a9_src_is_reg(ps) ||
                   (ps.kind == A9_LOC_SSA && ps.value >= program->value_count) ||
                   a9_phys_src(ins, phys, c) >= AGX_APPLE9_GPR_COUNT ||
                   ins->dst.value + component >= program->value_count ||
                   a9_phys_dst_comp(ins, phys, component) != base + component ||
                   base + component >= AGX_APPLE9_PUBLICATION_COUNT) {
                  if (reason)
                     *reason = "Apple9 publication tuple operand is out of range";
                  return false;
               }
               bool keep = !ps.kill;
               for (unsigned j = c + 1; j < ins->nr_srcs; ++j)
                  keep |= (a9_src_at(ins, j).value == ps.value);
               ps.kill = !keep;
               struct a9_dst mdst = ins->dst;
               mdst.value += component;
               mdst.comps = 1;
               struct agx_apple9_vir_instr mov = {
                  .op = AGX_APPLE9_VIR_PUB_MOV,
                  .dst = mdst,
                  .nr_srcs = 1,
                  .srcs = {ps},
                  .immediate = AGX_APPLE9_PUB_MOV_NORMAL |
                               (linfo->slot1_hazard
                                   ? AGX_APPLE9_PUB_MOV_SLOT1_HAZARD
                                   : 0u),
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
   if (!phys) {
      if (instruction->dst.kind == A9_LOC_SSA)
         return false;
      for (unsigned s = 0; s < instruction->nr_srcs; ++s) {
         if (a9_src_at(instruction, s).kind == A9_LOC_SSA)
            return false;
      }
   }

   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)instruction->op);
   if (!info) {
      if (reason)
         *reason = "Apple9 instruction has an out-of-range opcode";
      return false;
   }

   for (unsigned s = 0; s < instruction->nr_srcs; ++s) {
      const struct a9_src src = a9_src_at(instruction, s);
      const unsigned bit = s < 8 ? BITFIELD_BIT(s) : 0u;
      if (src.kind == A9_LOC_UNIFORM) {
         if (!agx_apple9_instr_admits_inline_alu(instruction) ||
             !(info->inline_uniform_mask & bit)) {
            if (reason)
               *reason = "Apple9 operation does not admit inline ALU operands";
            return false;
         }
      } else if (src.kind == A9_LOC_IMM) {
         if (!agx_apple9_instr_admits_inline_alu(instruction) ||
             !(info->inline_immediate_mask & bit)) {
            if (reason)
               *reason = "Apple9 operation does not admit inline ALU operands";
            return false;
         }
      }
      if ((src.half && !(info->half_src_mask & bit)) ||
          (src.hi && !(info->half_src_hi_mask & bit)) ||
          (src.sext && !(info->half_src_sext_mask & bit)) ||
          (src.half && a9_src_is_inline(src))) {
         if (reason)
            *reason = "Apple9 operation does not take half-register sources";
         return false;
      }
   }

   const bool int_add_sat = !!(info->props & AGX_APPLE9_VIR_PROP_INT_ADD_SAT);
   if (instruction->saturate && !agx_apple9_supports_saturate(instruction) &&
       !int_add_sat) {
      if (reason)
         *reason = "Apple9 operation has no supported saturation modifier";
      return false;
   }

   enum agx_apple9_dependency_layout packed_layout =
      agx_apple9_instr_dependency_layout(instruction);
   if (!pack_vir_instruction_body(instruction, phys, packed, &packed_layout,
                                  reason))
      return false;

   if (!agx_apple9_dependency_slot_valid(packed_layout, instruction->scoreboard_slot)) {
      if (reason != NULL)
         *reason =
            "Apple9 instruction dependency does not fit its encoding layout";
      return false;
   }

   if (!apple9_pack_dependency(packed->bytes, packed->length, packed_layout,
                               instruction->scoreboard_slot)) {
      if (reason != NULL)
         *reason = "Apple9 could not encode the instruction dependency";
      return false;
   }

   return true;
}
