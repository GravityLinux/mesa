/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple9_ir_priv.h"
#include "agx_apple9_builder.h"
#include "agx_apple9_vir_table.h"
#include "agx_compile_apple9.h"
#include "agx_compile.h"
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

static struct agx_apple9_vir_instr *
apple9_vir_alloc_node(struct agx_apple9_vir_program *program,
                      struct agx_apple9_block *block,
                      const struct agx_apple9_vir_instr *ins,
                      struct apple9_instruction_node **node_out)
{
   assert(program && block && ins);
   agx_apple9_invalidate_uses(program);
   if (program->instruction_count >= AGX_APPLE9_MAX_INSTRUCTIONS ||
       program->unplaced_instructions >=
          AGX_APPLE9_MAX_INSTRUCTIONS - program->instruction_count) {
      program->oom = true;
      return NULL;
   }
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
   node->block = block;
   if (block->placed)
      ++program->instruction_count;
   else
      ++program->unplaced_instructions;
   *node_out = node;
   return &node->instruction;
}

struct agx_apple9_vir_instr *
agx_apple9_vir_insert_before(struct agx_apple9_vir_program *program,
                             struct agx_apple9_vir_instr *before,
                             const struct agx_apple9_vir_instr *ins)
{
   assert(before);
   struct apple9_instruction_node *next = apple9_node(before);
   struct apple9_instruction_node *node = NULL;
   struct agx_apple9_vir_instr *ret =
      apple9_vir_alloc_node(program, next->block, ins, &node);
   if (!ret)
      return NULL;
   list_addtail(&node->link, &next->link);
   return ret;
}

struct agx_apple9_vir_instr *
agx_apple9_vir_insert_after(struct agx_apple9_vir_program *program,
                            struct agx_apple9_vir_instr *after,
                            const struct agx_apple9_vir_instr *ins)
{
   assert(after);
   struct apple9_instruction_node *prev = apple9_node(after);
   struct apple9_instruction_node *node = NULL;
   struct agx_apple9_vir_instr *ret =
      apple9_vir_alloc_node(program, prev->block, ins, &node);
   if (!ret)
      return NULL;
   list_add(&node->link, &prev->link);
   return ret;
}

struct agx_apple9_vir_instr *
agx_apple9_vir_append_to_block(struct agx_apple9_vir_program *program,
                               struct agx_apple9_block *block,
                               const struct agx_apple9_vir_instr *ins)
{
   struct apple9_instruction_node *node = NULL;
   struct agx_apple9_vir_instr *ret =
      apple9_vir_alloc_node(program, block, ins, &node);
   if (!ret)
      return NULL;
   list_addtail(&node->link, &block->instructions);
   return ret;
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

   struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
   unsigned nr_blocks = 0;
   for (struct agx_apple9_block *b = src->allocated_blocks; b; b = b->allocated_next)
      ++nr_blocks;
   struct agx_apple9_block **order = malloc(MAX2(nr_blocks, 1) * sizeof(*order));
   bool ok = map && order;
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
agx_apple9_vir_append_values(struct agx_apple9_vir_program *program, unsigned count)
{
   agx_apple9_invalidate_uses(program);
   if (count == 0)
      return true;

   if (program->value_count > UINT32_MAX - count)
      return false;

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
   bool has_ssa = false;
   agx_apple9_foreach_instr_global(p, _b, I) {
      if (a9_dst_is_ssa(I->dst))
         has_ssa = true;
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         if (a9_src_is_ssa(a9_src_at(I, s)))
            has_ssa = true;
      }
   }
   if (has_ssa || !p->dependencies_finalized || p->scratch_size) {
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

uint32_t
a9_emit_device_load(struct agx_apple9_vir_program *program, unsigned binding,
                    uint32_t index, unsigned components, unsigned bits,
                    const struct agx_apple9_device_load_contract *contract)
{
   if (program == NULL || contract == NULL || binding > UINT8_MAX ||
       index >= program->value_count ||
       (contract->flags & ~AGX_APPLE9_DEVICE_LOAD_HAS_NEXT) ||
       (!agx_apple9_device_load_slot_valid(contract->scoreboard_slot) &&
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

bool
agx_apple9_local_type_valid(bool is_private, unsigned components, unsigned bits,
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
       !agx_apple9_local_type_valid(is_private, components, bits, &gprs))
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
       !agx_apple9_local_type_valid(is_private, components, bits, &gprs) ||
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

bool
agx_apple9_subgroup_reduce_valid(enum agx_apple9_subgroup_reduce_op op,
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
   if (!agx_apple9_subgroup_reduce_valid(op, bits, prefix_exclusive))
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

static bool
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

struct agx_apple9_vir_instr *
agx_apple9_vir_find_or_emit_abi_sink(struct agx_apple9_vir_program *program)
{
   struct agx_apple9_block *blk =
      program->current_block ? program->current_block : program->last_block;
   if (blk) {
      struct agx_apple9_vir_instr *last = agx_apple9_block_last_instr(blk);
      if (last && last->op == AGX_APPLE9_VIR_ABI_RETURN)
         return last;
   }
   return a9_emit_raw(program, AGX_APPLE9_VIR_ABI_RETURN, 0, NULL, 0,
                      AGX_APPLE9_ABI_RETURN_KEEP_LIVE);
}

bool
agx_apple9_vir_add_abi_output(struct agx_apple9_vir_program *program,
                              uint32_t value, unsigned phys_gpr)
{
   if (!program || value >= program->value_count ||
       phys_gpr >= AGX_APPLE9_GPR_COUNT)
      return false;
   struct agx_apple9_vir_instr *ret =
      agx_apple9_vir_find_or_emit_abi_sink(program);
   if (!ret)
      return false;
   if (!agx_apple9_vir_push_src(ret, a9_abi_src(value, phys_gpr))) {
      program->oom = true;
      return false;
   }
   agx_apple9_invalidate_uses(program);
   return true;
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
agx_apple9_vir_emit_abi_return_srcs(struct agx_apple9_vir_program *program,
                                    const struct a9_src *srcs, unsigned count)
{
   if (!program || count > UINT16_MAX || (count && !srcs))
      return false;
   struct agx_apple9_block *blk =
      program->current_block ? program->current_block : program->last_block;
   struct agx_apple9_vir_instr *ret =
      blk ? agx_apple9_block_last_instr(blk) : NULL;
   if (ret && ret->op == AGX_APPLE9_VIR_ABI_RETURN &&
       ret->immediate == AGX_APPLE9_ABI_RETURN_KEEP_LIVE) {
      ret->immediate = 0;
   } else {
      ret = a9_emit_raw(program, AGX_APPLE9_VIR_ABI_RETURN, 0, NULL, 0, 0);
      if (!ret)
         return false;
   }
   if (count > 0) {
      if (ret->nr_srcs == 0) {
         if (!agx_apple9_vir_alloc_srcs(ret, count)) {
            program->oom = true;
            return false;
         }
         for (unsigned i = 0; i < count; ++i)
            *a9_src_ptr(ret, i) = srcs[i];
      } else {
         for (unsigned i = 0; i < count; ++i) {
            if (!agx_apple9_vir_push_src(ret, srcs[i])) {
               program->oom = true;
               return false;
            }
         }
      }
      agx_apple9_invalidate_uses(program);
   }
   return true;
}

bool
agx_apple9_vir_emit_abi_return(struct agx_apple9_vir_program *program)
{
   return agx_apple9_vir_emit_abi_return_srcs(program, NULL, 0);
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

static bool
agx_apple9_vir_is_control_side_effect(enum agx_apple9_vir_opcode op)
{
   return agx_apple9_vir_opcode_has_prop(op,
                                         AGX_APPLE9_VIR_PROP_CONTROL_SIDE_EFFECT);
}

unsigned
agx_apple9_publication_bound(const struct agx_apple9_vir_instr *instruction)
{
   (void)instruction;
   static_assert(AGX_APPLE9_ALLOCATABLE_PUBLICATION_COUNT <= AGX_APPLE9_PUBLICATION_COUNT,
                 "allocated publication indices must fit within hardware publication range");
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
   unsigned vwords = program->value_count ? BITSET_WORDS(program->value_count) : 0u;
   BITSET_WORD *pub_ssa = vwords ? calloc(vwords, sizeof(BITSET_WORD)) : NULL;
   if (vwords && !pub_ssa) {
      if (reason)
         *reason = "out of memory validating Apple9 value files";
      return false;
   }
   agx_apple9_collect_pub_ssa(program, pub_ssa);

   agx_apple9_foreach_instr_global(program, _b, ins) {
      if (a9_dst_is_ssa(ins->dst) && ins->dst.value < program->value_count &&
          BITSET_TEST(pub_ssa, ins->dst.value) != agx_apple9_vir_publishes(ins))
         goto invalid;
      if (agx_apple9_vir_publishes(ins)) {
         if ((agx_apple9_vir_dest_components(ins) != 1 &&
              ins->op != AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
              ins->op != AGX_APPLE9_VIR_PUB_MOV) ||
             (ins->dst.kind != A9_LOC_SSA && ins->dst.kind != A9_LOC_PUB))
            goto invalid;
         if (ins->dst.kind == A9_LOC_SSA && ins->dst.value >= program->value_count)
            goto invalid;
         if (ins->dst.kind == A9_LOC_PUB &&
             ins->dst.value + ins->dst.comps > AGX_APPLE9_PUBLICATION_COUNT)
            goto invalid;
      }
      const unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
      for (unsigned j = 0; j < nr_srcs; ++j) {
         const struct a9_src s = a9_src_at(ins, j);
         if (s.kind == A9_LOC_NONE && ins->op == AGX_APPLE9_VIR_PHI)
            continue;
         if (!a9_src_is_reg(s))
            continue;
         /* Table indices are ordinary GPRs. */
         bool table_index = ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE &&
                            j + ins->u.tex.texture_bindless + ins->u.tex.sampler_bindless >=
                               nr_srcs;
         table_index |= ins->op == AGX_APPLE9_VIR_IMAGE_STORE &&
                        j >= agx_apple9_image_store_pub_count(ins);
         bool expect_pub =
            !table_index &&
            (ins->op == AGX_APPLE9_VIR_COVERAGE || ins->op == AGX_APPLE9_VIR_DEPTH_STORE ||
             ins->op == AGX_APPLE9_VIR_VARY_STORE ||
             ins->op == AGX_APPLE9_VIR_OBJECT_GRID_EXPORT ||
             ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE ||
             ins->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE ||
             ins->op == AGX_APPLE9_VIR_IMAGE_STORE);
         if (s.kind == A9_LOC_PUB) {
            if (!expect_pub || s.value >= AGX_APPLE9_PUBLICATION_COUNT)
               goto invalid;
         } else if (s.kind == A9_LOC_GPR) {
            if (expect_pub)
               goto invalid;
         } else {
            if (s.value >= program->value_count ||
                BITSET_TEST(pub_ssa, s.value) != expect_pub)
               goto invalid;
         }
      }
      if (ins->op == AGX_APPLE9_VIR_PHI && a9_dst_valid(ins->dst) &&
          (ins->dst.kind == A9_LOC_PUB ||
           (ins->dst.kind == A9_LOC_SSA && ins->dst.value < program->value_count &&
            BITSET_TEST(pub_ssa, ins->dst.value))))
         goto invalid;
   }
   free(pub_ssa);
   return true;
invalid:
   free(pub_ssa);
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

static bool
apple9_validate_source_contracts(const struct agx_apple9_vir_program *program,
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
             (a9_dst_is_ssa(instruction->dst) &&
              instruction->dst.value + dst_comps > program->value_count))
            goto invalid;
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_DEVICE_STORE) {
         const unsigned gprs = agx_apple9_mem_data_gprs(instruction);
         const bool indirect = agx_apple9_device_store_is_indirect(instruction);
         if (gprs < 1 || gprs > 4 ||
             instruction->nr_srcs != gprs + (indirect ? 3 : 1))
            goto invalid;
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_STORE_UNIFORM) {
         unsigned expected = instruction->u.uni.op == 0 ? 1u
                           : instruction->u.uni.op == AGX_APPLE9_VIR_IMAD ? 3u
                           : 2u;
         if (instruction->nr_srcs != expected || a9_dst_valid(instruction->dst))
            goto invalid;
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_LOCAL_STORE) {
         if ((instruction->nr_srcs != 1 && instruction->nr_srcs != 2) ||
             a9_dst_valid(instruction->dst))
            goto invalid;
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_SHARED_STORE ||
          instruction->op == AGX_APPLE9_VIR_PRIVATE_STORE) {
         const unsigned gprs = agx_apple9_mem_data_gprs(instruction);
         if (gprs < 1 || gprs > 4 ||
             instruction->nr_srcs != gprs + 1 ||
             a9_dst_valid(instruction->dst))
            goto invalid;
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
                    (a9_dst_is_ssa(instruction->dst) &&
                     instruction->dst.value >= program->value_count))))
            goto invalid;
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_IMAGE_STORE) {
         const unsigned pub_count = agx_apple9_image_store_pub_count(instruction);
         const unsigned expected =
            pub_count + (instruction->u.tex.texture_uniform_bindless ? 0u : 2u);
         if (instruction->nr_srcs != expected)
            goto invalid;
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_DEVICE_LOAD &&
          agx_apple9_device_load_is_indirect(instruction)) {
         if (instruction->nr_srcs != 2 && instruction->nr_srcs != 3)
            goto invalid;
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR ||
          instruction->op == AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL) {
         if (instruction->nr_srcs != 2)
            goto invalid;
         continue;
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
   if (!agx_apple9_analyze_uses(program)) {
      if (program->oom && reason)
         *reason = "out of memory analyzing Apple9 VIR uses";
      return false;
   }
   return agx_apple9_validate_value_files(program, reason) &&
          apple9_validate_source_contracts(program, reason);
}

static struct agx_apple9_vir_instr *
agx_apple9_materialize_pending_result_before(
   struct agx_apple9_vir_program *program,
   struct agx_apple9_vir_instr *producer,
   struct agx_apple9_vir_instr *insert_before, const char **reason);

bool
agx_apple9_allocate_publications(struct agx_apple9_vir_program *program,
                                 const char **reason)
{
   /* Do not deduplicate texture PUBLICATION_TUPLEs across samples: Apple9
    * TEXTURE_SAMPLE consumes its p0..pN coordinate publication on read, so a
    * second sample reading the same published tuple observes zeroed coords. */
   if (!agx_apple9_prepare_publications(program, reason))
      return false;

   unsigned nr_pubs = 0;
   unsigned nr_already_pub = 0;
   unsigned nr_tex = 0;
   unsigned max_already_pub = 0;
   unsigned instr_pos = 0;
   agx_apple9_foreach_instr_global(program, _b, ins) {
      ins->index = instr_pos++;
      if (agx_apple9_vir_publishes(ins)) {
         if (ins->dst.kind == A9_LOC_PUB) {
            ++nr_already_pub;
            max_already_pub = MAX2(max_already_pub, ins->dst.value + ins->dst.comps);
         } else {
            ++nr_pubs;
         }
      } else if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
         ++nr_tex;
      }
   }

   if (nr_pubs == 0) {
      program->publication_count = nr_already_pub ? max_already_pub : 0u;
      return true;
   }
   if (nr_already_pub > 0) {
      if (reason)
         *reason = "Apple9 cannot mix already-bound and SSA publications";
      return false;
   }

   const unsigned pub_slot_count = MAX2(program->value_count, 1u);
   uint32_t *pub_slot = malloc(pub_slot_count * sizeof(*pub_slot));
   unsigned pub_words = BITSET_WORDS(pub_slot_count);
   BITSET_WORD *pub_ssa = calloc(pub_words, sizeof(BITSET_WORD));
   if (!pub_slot || !pub_ssa) {
      free(pub_slot);
      free(pub_ssa);
      program->oom = true;
      if (reason)
         *reason = "out of memory allocating Apple9 publications";
      return false;
   }
   agx_apple9_collect_pub_ssa(program, pub_ssa);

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
      free(pub_slot);
      free(pub_ssa);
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
            if (a9_src_is_pub(src) ||
                (a9_src_is_ssa(src) && src.value < pub_slot_count &&
                 BITSET_TEST(pub_ssa, src.value)))
               borrows = true;
         }
         tex[ti].borrows_pub = borrows;
         ++ti;
      }
   }
   free(pub_ssa);
   pub_ssa = NULL;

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
         free(pub_slot);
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
            agx_apple9_vir_is_scalar_pub(ins) &&
            agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)ins->op)->family ==
               AGX_APPLE9_VIR_FAMILY_LOGIC;
         if ((ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE || is_logic_export) &&
             a9_dst_is_ssa(ins->dst) && ins->dst.value < program->value_count) {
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
      if (!agx_apple9_vir_publishes(ins) || !a9_dst_is_ssa(ins->dst))
         continue;
      struct apple9_pub_rec *rec = &pubs[pi++];
      rec->ins = ins;
      rec->tex_start = util_dynarray_num_elements(&tex_consumers, unsigned);
      const bool is_logic_export =
         agx_apple9_vir_is_scalar_pub(ins) &&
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
               free(pub_slot);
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
      if (!rec->escapes && pub_live_out_blk && a9_dst_is_ssa(ins->dst) &&
          ins->dst.value < program->value_count)
         rec->last_live_out_block = pub_live_out_blk[ins->dst.value];
   }
   free(pos_to_tex);
   free(pub_live_out_blk);

   const unsigned *tex_cons_arr = util_dynarray_begin(&tex_consumers);
   bool did_retry = false;

retry:
   agx_apple9_vir_number_instructions(program);
   memset(pub_slot, 0xff, pub_slot_count * sizeof(*pub_slot));
   program->publication_count = max_already_pub;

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
               available &= (!used[cand + c] || end[cand + c] < i);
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
               free(pub_slot);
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
         free(pub_slot);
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
         pub_slot[ins->dst.value + c] = slot + c;
         used[slot + c] = true;
         end[slot + c] = last;
      }
      program->publication_count = MAX2(program->publication_count, slot + width);
   }

   /* Rewrite every allocated publication producer and consumer directly to
    * tagged A9_LOC_PUB operands so publications need no external sideband. */
   for (unsigned p = 0; p < nr_pubs; ++p) {
      struct agx_apple9_vir_instr *ins = pubs[p].ins;
      uint32_t slot = pub_slot[ins->dst.value];
      assert(slot != UINT32_MAX);
      ins->dst.kind = A9_LOC_PUB;
      ins->dst.is_pub = 1u;
      ins->dst.value = slot;
   }
   agx_apple9_foreach_instr_global(program, _b, ins) {
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         struct a9_src *sp = a9_src_ptr(ins, s);
         if (a9_src_is_ssa(*sp) && sp->value < pub_slot_count &&
             pub_slot[sp->value] != UINT32_MAX) {
            sp->kind = A9_LOC_PUB;
            sp->value = pub_slot[sp->value];
         }
      }
   }
   agx_apple9_invalidate_uses(program);

   free(pub_slot);
   free(pubs);
   free(tex);
   util_dynarray_fini(&tex_consumers);

   if (did_retry && !apple9_validate_source_contracts(program, reason))
      return false;

   return true;
}

static bool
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
static struct agx_apple9_vir_instr *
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

static struct agx_apple9_vir_instr *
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

   return materialize_instructions[0];
}


/* Expand every remaining multi-instruction pseudo into 1-instruction hardware
 * VIR ops so every physical VIR instruction packs into at most 20 bytes. */
bool
agx_apple9_expand_pseudos(struct agx_apple9_vir_program *program,
                          const char **reason)
{
   if (reason)
      *reason = NULL;
   if (!program)
      return true;

   agx_apple9_foreach_block(program, block) {
      agx_apple9_foreach_instr_in_block_safe(block, ins) {
         switch (ins->op) {
         case AGX_APPLE9_VIR_PACK_UNORM_4X8:
         case AGX_APPLE9_VIR_PACK_SNORM_4X8:
         case AGX_APPLE9_VIR_PACK_SRGB_4X8: {
            const bool srgb = ins->op == AGX_APPLE9_VIR_PACK_SRGB_4X8;
            const bool snorm = ins->op == AGX_APPLE9_VIR_PACK_SNORM_4X8;
            if (ins->immediate || !a9_dst_is_gpr(ins->dst) ||
                agx_apple9_vir_dest_components(ins) != 1 ||
                ins->nr_srcs != 4) {
               if (reason)
                  *reason = "Apple9 4x8 pack pseudo has an invalid contract";
               return false;
            }
            const unsigned dst = ins->dst.value;
            if (dst >= AGX_APPLE9_GPR_COUNT) {
               if (reason)
                  *reason = "Apple9 4x8 pack destination exceeds GPR range";
               return false;
            }
            for (unsigned s = 0; s < 4; ++s) {
               const struct a9_src src = a9_src_at(ins, s);
               if ((src.hi && !src.half) || !a9_src_is_gpr(src)) {
                  if (reason)
                     *reason = "Apple9 4x8 pack pseudo has an invalid contract";
                  return false;
               }
               if (src.value >= AGX_APPLE9_GPR_COUNT || src.value == dst) {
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
            if (ins->immediate || !a9_dst_is_gpr(ins->dst) ||
                ins->nr_srcs != 2 ||
                !a9_src_is_gpr(a9_src_at(ins, 0)) ||
                !a9_src_is_gpr(a9_src_at(ins, 1))) {
               if (reason)
                  *reason = "Apple9 2x16 pack pseudo has an invalid contract";
               return false;
            }
            const unsigned dst = ins->dst.value;
            const unsigned r0 = a9_src_at(ins, 0).value;
            const unsigned r1 = a9_src_at(ins, 1).value;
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
                  !ps.kill || (s == 0 && r0 == r1);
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
            if (ins->immediate || !a9_dst_is_gpr(ins->dst) ||
                ins->nr_srcs != 1 ||
                !a9_src_is_gpr(a9_src_at(ins, 0)) ||
                ins->dst.value >= AGX_APPLE9_GPR_COUNT ||
                a9_src_at(ins, 0).value >= AGX_APPLE9_GPR_COUNT) {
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
         case AGX_APPLE9_VIR_BFADD:
         case AGX_APPLE9_VIR_BFSUB:
         case AGX_APPLE9_VIR_BFMUL:
         case AGX_APPLE9_VIR_BFFMA: {
            const bool is_fma = ins->op == AGX_APPLE9_VIR_BFFMA;
            const unsigned arity = is_fma ? 3u : 2u;
            if (ins->immediate || !a9_dst_is_gpr(ins->dst) ||
                ins->nr_srcs != arity ||
                ins->dst.value >= AGX_APPLE9_GPR_COUNT) {
               if (reason)
                  *reason = "Apple9 bfloat16 ALU pseudo has an invalid contract";
               return false;
            }
            struct agx_apple9_vir_instr part = {
               .op = is_fma ? AGX_APPLE9_VIR_BFFMA_PART
                            : AGX_APPLE9_VIR_BF2_PART,
               .dst = ins->dst,
               .nr_srcs = arity,
               .immediate = ins->op == AGX_APPLE9_VIR_BFSUB ? AGX_APPLE9_BF2_SUB
                          : ins->op == AGX_APPLE9_VIR_BFMUL ? AGX_APPLE9_BF2_MUL
                                                            : AGX_APPLE9_BF2_ADD,
               .scoreboard_slot = ins->scoreboard_slot,
               .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
            };
            for (unsigned s = 0; s < arity; ++s) {
               struct a9_src src = a9_src_at(ins, s);
               if (!a9_src_is_gpr(src) || src.value >= AGX_APPLE9_GPR_COUNT) {
                  if (reason)
                     *reason = "Apple9 bfloat16 ALU source must be a GPR";
                  return false;
               }
               part.srcs[s] = src;
            }
            struct agx_apple9_vir_instr zero_hi = {
               .op = AGX_APPLE9_VIR_ZERO_HI16,
               .dst = ins->dst,
               .nr_srcs = 0,
               .scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
               .producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE,
            };
            if (!agx_apple9_vir_insert_before(program, ins, &part) ||
                !agx_apple9_vir_insert_before(program, ins, &zero_hi)) {
               if (reason)
                  *reason = "out of memory expanding Apple9 bfloat16 ALU pseudo";
               return false;
            }
            agx_apple9_vir_remove(program, ins);
            break;
         }
         case AGX_APPLE9_VIR_GET_SR: {
            if (ins->u.sr.kind != AGX_APPLE9_GET_SR_ZEXT16)
               break;
            if (ins->nr_srcs || !a9_dst_is_gpr(ins->dst) ||
                ins->dst.value >= AGX_APPLE9_GPR_COUNT) {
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
            if (ins->dst.kind != A9_LOC_PUB) {
               if (reason)
                  *reason = "Apple9 publication tuple has an invalid destination";
               return false;
            }
            const unsigned base = ins->dst.value;
            if (ins->u.pub.layout == AGX_APPLE9_PUB_LAYOUT_PAIR) {
               const bool split = ins->immediate != 0;
               const unsigned moves = split ? 1 : 2;
               if (ins->nr_srcs != 2 || ins->dst.comps != 2 ||
                   base > AGX_APPLE9_PUBLICATION_COUNT - 2 || (base & 1u) ||
                   (split && a9_src_at(ins, 0).value != a9_src_at(ins, 1).value)) {
                  if (reason)
                     *reason = "Apple9 publication pair has an invalid contract";
                  return false;
               }
               for (unsigned c = 0; c < moves; ++c) {
                  struct a9_src ps = a9_src_at(ins, c);
                  if (!a9_src_is_gpr(ps) || ps.value >= AGX_APPLE9_GPR_COUNT) {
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
                   base > AGX_APPLE9_PUBLICATION_COUNT - 2 || (base & 1u)) {
                  if (reason)
                     *reason = "Apple9 texture coords tuple has an invalid contract";
                  return false;
               }
               for (unsigned s = 0; s < 3; ++s) {
                  struct a9_src ps = a9_src_at(ins, s);
                  if (!a9_src_is_gpr(ps) || ps.value >= AGX_APPLE9_GPR_COUNT) {
                     if (reason)
                        *reason = "Apple9 texture coords source is invalid";
                     return false;
                  }
               }
               for (unsigned c = 0; c < 2; ++c) {
                  struct a9_src sc = a9_src_at(ins, c);
                  struct a9_src s2 = a9_src_at(ins, 2);
                  bool dup_coord = c == 0 &&
                     a9_src_at(ins, 0).value == a9_src_at(ins, 1).value;
                  bool dup_scale = sc.value == s2.value;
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
               if (!a9_src_is_gpr(ps) || ps.value >= AGX_APPLE9_GPR_COUNT ||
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
