/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * Test-only Apple9 VIR support routines (key serializer, allocation validator,
 * and legacy VIR scoreboard assigner). Linked only into compiler test targets,
 * never into libgravity_compiler.
 */

#include "agx_apple9_ir_priv.h"
#include "agx_apple9_ir_test_support.h"
#include "agx_apple9_builder.h"
#include "agx_apple9_vir_table.h"
#include "agx_apple9_encoding.h"
#include "agx_apple9_mesh_encoding.h"
#include "agx_compile.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define APPLE9_LAST_ALLOCATABLE_GPR  (AGX_APPLE9_GPR_COUNT - 1)

static uint32_t
apple9_block_ref_map(const struct agx_apple9_block *block,
                     struct hash_table *block_ids)
{
   if (!block)
      return UINT32_MAX;
   if (!block_ids)
      return block->index;
   struct hash_entry *e = _mesa_hash_table_search(block_ids, block);
   return e ? (uint32_t)((uintptr_t)e->data - 1u) : UINT32_MAX;
}

static uint32_t
apple9_instr_ref_map(const struct agx_apple9_vir_instr *instr,
                     struct hash_table *instr_pos)
{
   if (!instr)
      return UINT32_MAX;
   struct hash_entry *e = _mesa_hash_table_search(instr_pos, instr);
   return e ? (uint32_t)((uintptr_t)e->data - 1u) : UINT32_MAX;
}

struct apple9_key_nir {
   uint32_t first, last, first_exit;
};

/* The first and last placed block selected from a NIR block, and the first
 * block with it as NIR exit, as layout indices: the relations allocation
 * derives from the logical CFG. */
static void
apple9_key_nir_block(struct hash_table *nir_blocks, const struct nir_block *nir,
                     struct util_dynarray *key)
{
   struct hash_entry *entry = nir ? _mesa_hash_table_search(nir_blocks, nir) : NULL;
   const struct apple9_key_nir none = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
   const struct apple9_key_nir *k = entry ? entry->data : &none;
   util_dynarray_append(key, k->first);
   util_dynarray_append(key, k->last);
   util_dynarray_append(key, k->first_exit);
}

static struct apple9_key_nir *
apple9_key_nir_entry(struct hash_table *nir_blocks, const struct nir_block *nir)
{
   struct hash_entry *entry = _mesa_hash_table_search(nir_blocks, nir);
   if (entry)
      return entry->data;
   struct apple9_key_nir *k = ralloc(nir_blocks, struct apple9_key_nir);
   if (!k)
      return NULL;
   *k = (struct apple9_key_nir){UINT32_MAX, UINT32_MAX, UINT32_MAX};
   _mesa_hash_table_insert(nir_blocks, nir, k);
   return k;
}

bool
agx_apple9_vir_key(const struct agx_apple9_vir_program *program,
                   struct util_dynarray *key)
{
   const uint32_t header[] = {
      program->instruction_count, program->num_cfg_blocks, program->value_count,
      program->output, program->fragment_shader, program->physical,
      program->dependencies_finalized, program->live_out_count,
      program->publication_count, program->peak_live_gprs,
      program->max_phys_gpr, program->private_size, program->scratch_size,
      program->spill_slots, program->phys ? program->phys_capacity : 0,
      program->publication ? program->publication_capacity : 0,
   };
   util_dynarray_append_array(key, uint8_t, header, sizeof(header));
   util_dynarray_append_array(key, uint8_t, program->reserved_gprs,
                              sizeof(program->reserved_gprs));
   if (program->value_count) {
      util_dynarray_append_array(key, uint8_t, program->fixed_phys, program->value_count);
      util_dynarray_append_array(key, uint8_t, program->max_phys, program->value_count);
   }
   if (program->live_out_count) {
      util_dynarray_append_array(key, uint8_t, program->live_out,
                                 program->live_out_count * sizeof(*program->live_out));
      util_dynarray_append_array(key, uint8_t, program->live_out_reg,
                                 program->live_out_count);
   }
   if (program->phys)
      util_dynarray_append_array(key, uint8_t, program->phys, program->phys_capacity);
   if (program->publication)
      util_dynarray_append_array(key, uint8_t, program->publication,
                                 program->publication_capacity * sizeof(bool));

   struct hash_table *block_ids = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *instr_pos = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *block_starts = _mesa_pointer_hash_table_create(NULL);
   if (!block_ids || !instr_pos || !block_starts) {
      _mesa_hash_table_destroy(block_ids, NULL);
      _mesa_hash_table_destroy(instr_pos, NULL);
      _mesa_hash_table_destroy(block_starts, NULL);
      return false;
   }
   uint32_t bi = 0;
   uint32_t pos = 0;
   for (const struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      _mesa_hash_table_insert(block_ids, b, (void *)(uintptr_t)(bi + 1u));
      _mesa_hash_table_insert(block_starts, b, (void *)(uintptr_t)(pos + 1u));
      for (const struct agx_apple9_vir_instr *I =
              agx_apple9_block_first_instr(b);
           I; I = agx_apple9_instr_next(I)) {
         _mesa_hash_table_insert(instr_pos, I, (void *)(uintptr_t)(pos + 1u));
         pos++;
      }
      bi++;
   }

   struct hash_table *nir_blocks = _mesa_pointer_hash_table_create(NULL);
   if (!nir_blocks) {
      _mesa_hash_table_destroy(block_ids, NULL);
      _mesa_hash_table_destroy(instr_pos, NULL);
      _mesa_hash_table_destroy(block_starts, NULL);
      return false;
   }
   for (const struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      struct apple9_key_nir *k = b->nir ? apple9_key_nir_entry(nir_blocks, b->nir) : NULL;
      struct apple9_key_nir *e = b->nir_exit ? apple9_key_nir_entry(nir_blocks, b->nir_exit) : NULL;
      if ((b->nir && !k) || (b->nir_exit && !e)) {
         _mesa_hash_table_destroy(nir_blocks, NULL);
         _mesa_hash_table_destroy(block_ids, NULL);
         _mesa_hash_table_destroy(instr_pos, NULL);
         _mesa_hash_table_destroy(block_starts, NULL);
         return false;
      }
      uint32_t b_idx = apple9_block_ref_map(b, block_ids);
      if (k) {
         if (k->first == UINT32_MAX)
            k->first = b_idx;
         k->last = b_idx;
      }
      if (e && e->first_exit == UINT32_MAX)
         e->first_exit = b_idx;
   }

   for (const struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      uint32_t b_idx = apple9_block_ref_map(b, block_ids);
      struct hash_entry *se = _mesa_hash_table_search(block_starts, b);
      uint32_t b_start = se ? (uint32_t)((uintptr_t)se->data - 1u) : 0u;
      const uint32_t fields[] = {
         b_idx, b->placed, b_start, b->cfg_active, b->loop_header,
         b->cfg_index, b->num_cfg_preds,
         apple9_block_ref_map(b->cfg_succs[0], block_ids),
         apple9_block_ref_map(b->cfg_succs[1], block_ids),
         b->nir != NULL, b->nir_exit != NULL,
      };
      util_dynarray_append_array(key, uint8_t, fields, sizeof(fields));
      for (unsigned p = 0; p < b->num_cfg_preds; ++p)
         util_dynarray_append(key, apple9_block_ref_map(b->cfg_preds[p], block_ids));
      /* Earlier liveness, which publication lifetimes still consult. */
      const uint32_t live_words = b->live_in && b->live_out ? b->live_words : UINT32_MAX;
      util_dynarray_append(key, live_words);
      if (live_words != UINT32_MAX) {
         util_dynarray_append_array(key, uint8_t, b->live_in, live_words * sizeof(BITSET_WORD));
         util_dynarray_append_array(key, uint8_t, b->live_out, live_words * sizeof(BITSET_WORD));
      }
      apple9_key_nir_block(nir_blocks, b->nir, key);
      apple9_key_nir_block(nir_blocks, b->nir_exit, key);
      const struct nir_block *exit = b->nir_exit ? b->nir_exit : b->nir;
      for (unsigned s = 0; exit && s < 2; ++s) {
         util_dynarray_append(key, (uint32_t)(exit->successors[s] != NULL));
         apple9_key_nir_block(nir_blocks, exit->successors[s], key);
      }
   }
   _mesa_hash_table_destroy(nir_blocks, NULL);

   for (const struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      for (const struct agx_apple9_vir_instr *I =
              agx_apple9_block_first_instr(b);
           I; I = agx_apple9_instr_next(I)) {
         struct agx_apple9_vir_instr copy = *I;
         copy.index = 0;
         copy.branch_target =
            (void *)(uintptr_t)apple9_block_ref_map(I->branch_target, block_ids);
         copy.phi_srcs = NULL;
         copy.completion_consumer =
            (void *)(uintptr_t)apple9_instr_ref_map(I->completion_consumer, instr_pos);
         util_dynarray_append(key, apple9_block_ref_map(b, block_ids));
         util_dynarray_append_array(key, uint8_t, &copy, sizeof(copy));
         if (I->phi_srcs) {
            util_dynarray_append_array(key, uint8_t, I->phi_srcs,
                                       I->phi_src_count * sizeof(*I->phi_srcs));
         }
      }
   }
   _mesa_hash_table_destroy(block_ids, NULL);
   _mesa_hash_table_destroy(instr_pos, NULL);
   _mesa_hash_table_destroy(block_starts, NULL);
   return true;
}

static bool
encoding_tuple(const struct agx_apple9_vir_instr *instruction,
               const uint8_t *phys, unsigned *gprs, unsigned *count)
{
   const struct agx_apple9_encoding_info *info =
      agx_apple9_encoding_info(instruction->encoding);

   if (instruction->op == AGX_APPLE9_VIR_SHARED_ATOMIC) {
      unsigned components = instruction->memory_components;
      if (components < 1 || components > 2 ||
          instruction->nr_srcs != components + 1)
         return false;
      gprs[0] = phys[instruction->dest];
      gprs[1] = phys[instruction->src[0]];
      gprs[2] = phys[instruction->src[components]];
      *count = 3;
      return true;
   }

   if (instruction->encoding == AGX_APPLE9_ENC_SHARED_STORE) {
      unsigned gprs_n = agx_apple9_mem_data_gprs(instruction);
      if (gprs_n < 1 || gprs_n > 4 ||
          instruction->nr_srcs != gprs_n + 1)
         return false;
      gprs[0] = phys[instruction->src[0]];
      gprs[1] = phys[instruction->src[gprs_n]];
      *count = 2;
      return true;
   }

   if (instruction->op == AGX_APPLE9_VIR_PRIVATE_STORE) {
      unsigned gprs_n = agx_apple9_mem_data_gprs(instruction);
      if ((gprs_n != 1 && gprs_n != 2 && gprs_n != 4) ||
          instruction->nr_srcs != gprs_n + 1)
         return false;
      gprs[0] = phys[instruction->src[0]];
      gprs[1] = phys[instruction->src[gprs_n]];
      *count = 2;
      return true;
   }

   if (instruction->op == AGX_APPLE9_VIR_DEVICE_STORE) {
      const unsigned gprs_n = agx_apple9_mem_data_gprs(instruction);
      const bool indirect =
         instruction->encoding == AGX_APPLE9_ENC_DEVICE_STORE_INDIRECT;
      if (gprs_n < 1 || gprs_n > 4 ||
          instruction->nr_srcs != gprs_n + (indirect ? 3 : 1))
         return false;

      /* Machine-table order is address then data base.  COLLECT has already
       * made the remaining vector lanes adjacent before allocation. */
      gprs[0] = phys[instruction->src[gprs_n]];
      gprs[1] = phys[instruction->src[0]];
      *count = indirect ? 4 : 2;
      if (indirect) {
         gprs[2] = phys[instruction->src[gprs_n + 1]];
         gprs[3] = phys[instruction->src[gprs_n + 2]];
      }
      return true;
   }

   if (instruction->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) {
      const unsigned components = instruction->memory_components;
      const bool indirect =
         instruction->encoding == AGX_APPLE9_ENC_DEVICE_ATOMIC_INDIRECT;
      if (components < 1 || components > 2 ||
          instruction->nr_srcs != components + (indirect ? 3 : 1))
         return false;

      /* The packet names only the address index and RMW data tuple. A
       * returning atomic's adjacent publication record names its result;
       * a discarded atomic has no destination at all. */
      gprs[0] = phys[instruction->src[components]];
      gprs[1] = phys[instruction->src[0]];
      *count = indirect ? 4 : 2;
      if (indirect) {
         gprs[2] = phys[instruction->src[components + 1]];
         gprs[3] = phys[instruction->src[components + 2]];
      }
      return true;
   }

   if (instruction->op == AGX_APPLE9_VIR_IMAGE_STORE) {
      const unsigned pub_count = agx_apple9_image_store_pub_count(instruction);
      const unsigned expected =
         pub_count + (instruction->texture_uniform_bindless ? 0u : 2u);
      if (instruction->nr_srcs != expected)
         return false;
      for (unsigned i = 0; i < pub_count; ++i)
         gprs[i] = phys[instruction->src[i]];
      for (unsigned i = pub_count; i < 8; ++i)
         gprs[i] = 0;
      gprs[8] = instruction->texture_uniform_bindless
                   ? 0 : phys[instruction->src[pub_count]];
      gprs[9] = instruction->texture_uniform_bindless
                   ? 1 : phys[instruction->src[pub_count + 1]];
      *count = 10;
      return true;
   }

   if (instruction->op == AGX_APPLE9_VIR_MMA) {
      if (!agx_apple9_mma_flags_valid(instruction->immediate) ||
          instruction->dest == AGX_APPLE9_VREG_INVALID)
         return false;
      unsigned off[3], w[3];
      unsigned expected = agx_apple9_mma_src_layout(instruction->immediate, off, w);
      if (instruction->nr_srcs != expected)
         return false;
      gprs[0] = phys[instruction->dest];
      gprs[1] = phys[instruction->src[off[0]]];
      gprs[2] = phys[instruction->src[off[1]]];
      gprs[3] = w[2] ? phys[instruction->src[off[2]]] : 0;
      *count = 4;
      return true;
   }

   if (instruction->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
       instruction->encoding == AGX_APPLE9_ENC_LOGIC_EXPORT &&
       instruction->nr_srcs == 1u &&
       instruction->dest != AGX_APPLE9_VREG_INVALID) {
      gprs[0] = phys[instruction->dest];
      gprs[1] = phys[instruction->src[0]];
      gprs[2] = phys[instruction->src[0]];
      *count = 3;
      return true;
   }

   unsigned gpr_operand_count = 0;
   for (unsigned i = 0; i < info->operand_count; ++i)
      gpr_operand_count += !!(info->operands[i].files & AGX_APPLE9_FILE_GPR);

   const bool has_destination = instruction->dest != AGX_APPLE9_VREG_INVALID;
   if (gpr_operand_count != instruction->nr_srcs + has_destination)
      return false;

   unsigned base = 0;
   if (has_destination)
      gprs[base++] = phys[instruction->dest];
   for (unsigned i = 0; i < instruction->nr_srcs; ++i)
      gprs[base + i] = phys[instruction->src[i]];
   *count = gpr_operand_count;
   return true;
}

static uint32_t
apple9_publication_write_mask(const struct agx_apple9_vir_instr *ins)
{
   if (ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE) {
      switch (ins->encoding) {
      case AGX_APPLE9_ENC_TEXTURE_LOD_PARAMS:
         /* Writes offsets 0, 1, 3 (offset 2 is reserved). */
         return 0x0bu;
      case AGX_APPLE9_ENC_TEXTURE_GRAD_PARAMS:
         /* Writes offsets 0, 1, 4..7 (offsets 2, 3 are reserved). */
         return 0xf3u;
      case AGX_APPLE9_ENC_TEXTURE_GRAD_VOLUME_PARAMS:
         /* Writes offsets 0..2, 4..9 (offset 3 and 10..15 are reserved). */
         return 0x3f7u;
      case AGX_APPLE9_ENC_TEXTURE_GRAD_VOLUME_MIN_LOD_PARAMS:
         /* Writes offsets 0..9 (offsets 10..15 are reserved). */
         return 0x3ffu;
      case AGX_APPLE9_ENC_IMAGE_WRITE_PARAMS_2D:
         /* Writes offsets 0..3, 6, 7 (offsets 4, 5 are reserved). */
         return 0xcfu;
      case AGX_APPLE9_ENC_IMAGE_WRITE_PARAMS_16:
         /* Writes offsets 0..3 (offsets 4..7 are reserved). */
         return 0x0fu;
      case AGX_APPLE9_ENC_BLOCK_STORE_PARAMS:
         /* Writes offsets 0..2 (offset 3 is reserved). */
         return 0x07u;
      default:
         break;
      }
   }
   unsigned width = agx_apple9_vir_dest_components(ins);
   return (width >= 32) ? UINT32_MAX : (width ? ((1u << width) - 1u) : 0u);
}

static uint32_t
apple9_texture_sample_read_mask(const struct agx_apple9_vir_instr *sample)
{
   if (sample->encoding == AGX_APPLE9_ENC_TEXTURE_GRAD) {
      const bool volume_block = sample->texture_dimension == 3 ||
                                sample->texture_dimension == 1 ||
                                sample->texture_dimension == 4;
      const bool extended = sample->texture_dimension ||
                            sample->texture_shadow ||
                            sample->texture_min_lod;
      if (volume_block)
         return sample->texture_min_lod ? 0x3ffu : 0x3f7u;
      return extended ? 0x0ffu : 0x0f3u;
   }
   if (sample->encoding == AGX_APPLE9_ENC_TEXTURE_LOD) {
      if (sample->texture_multisampled || sample->texture_dimension ||
          sample->texture_shadow || sample->texture_min_lod)
         return 0x0fu;
      return 0x0bu;
   }
   const unsigned table_srcs =
      sample->texture_bindless + sample->sampler_bindless;
   if (sample->encoding == AGX_APPLE9_ENC_TEXTURE_SAMPLE &&
       sample->texture_dimension == 5 && !sample->texture_shadow &&
       sample->nr_srcs == 1u + table_srcs)
      return 0x01u;
   return 0x03u;
}

bool
agx_apple9_validate_vir_allocation(const struct agx_apple9_vir_program *program,
                                   const char **reason)
{
   if (reason != NULL)
      *reason = NULL;
   if (!agx_apple9_validate_mesh_control(program, reason))
      return false;
   if (program->phys == NULL || program->publication == NULL) {
      if (reason != NULL)
         *reason = "Apple9 virtual IR has not been allocated";
      return false;
   }

   if (!program->dependencies_finalized) {
      if (reason)
         *reason = "Apple9 dependency metadata is stale after an IR edit";
      return false;
   }

   if (!agx_apple9_validate_value_files(program, reason))
      return false;

   agx_apple9_vir_number_instructions(program);

   unsigned *phys_pub_ends = NULL;
   if (program->physical && program->instruction_count > 0) {
      phys_pub_ends = malloc(program->instruction_count * sizeof(*phys_pub_ends));
      if (!phys_pub_ends ||
          !agx_apple9_compute_physical_publication_ends(program, phys_pub_ends)) {
         free(phys_pub_ends);
         if (reason)
            *reason = "out of memory validating Apple9 publications";
         return false;
      }
   }

   unsigned publication_end[AGX_APPLE9_PUBLICATION_COUNT] = {0};
   bool publication_used[AGX_APPLE9_PUBLICATION_COUNT] = {false};
   agx_apple9_foreach_instr_global(program, _pb, ins) {
      const unsigned i = ins->index;
      if (!agx_apple9_vir_publishes(ins))
         continue;
      if ((ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
           ins->encoding != AGX_APPLE9_ENC_PUBLICATION_PAIR) ||
          ins->param_export ||
          (ins->op == AGX_APPLE9_VIR_PUB_MOV &&
           (ins->immediate & AGX_APPLE9_PUB_MOV_MODE_MASK) ==
              AGX_APPLE9_PUB_MOV_NORMAL)) {
         /* Apple9 TEXTURE_SAMPLE consumes its parameter publication tuple on
          * read; sharing one published tuple across multiple samples or across
          * loop iterations leaves zeroed coordinates for subsequent reads on
          * T8132 silicon. Enforce the strict single-block, single-consumer IR
          * invariant (tracking exact written/read physical slot footprints per
          * word so partial overwrites and reserved tuple holes cannot mask
          * stale reads of surviving words). */
         unsigned base = program->phys[ins->dest];
         unsigned width = agx_apple9_vir_dest_components(ins);
         uint32_t live_mask = apple9_publication_write_mask(ins);
         struct agx_apple9_block *pub_blk = agx_apple9_instr_block(ins);
         unsigned loop_depth = 0;
         unsigned tex_consumers = 0;
         for (const struct agx_apple9_vir_instr *u = agx_apple9_instr_next_global(ins);
              u && live_mask; u = agx_apple9_instr_next_global(u)) {
            if (u->op == AGX_APPLE9_VIR_LOOP_MASK_PUSH)
               loop_depth++;
            else if (u->op == AGX_APPLE9_VIR_LOOP_MASK_POP && loop_depth > 0)
               loop_depth--;

            if (u->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
               bool reads = false;
               uint32_t rmask = apple9_texture_sample_read_mask(u);
               if (program->physical) {
                  if (u->nr_srcs > 0 && u->src[0] < program->value_count &&
                      program->publication[u->src[0]]) {
                     unsigned u_base = program->phys[u->src[0]];
                     uint32_t m = rmask;
                     while (m) {
                        unsigned bit = u_bit_scan(&m);
                        unsigned slot = u_base + bit;
                        if (slot >= base && slot < base + width &&
                            slot - base < 32 &&
                            (live_mask & (1u << (slot - base)))) {
                           reads = true;
                           break;
                        }
                     }
                  }
                  for (unsigned s = 1; !reads && s < u->nr_srcs; ++s) {
                     uint32_t v = u->src[s];
                     if (v >= program->value_count || !program->publication[v])
                        continue;
                     if (s < 32 && !(rmask & (1u << s)))
                        continue;
                     unsigned slot = program->phys[v];
                     if (slot >= base && slot < base + width &&
                         slot - base < 32 &&
                         (live_mask & (1u << (slot - base)))) {
                        reads = true;
                        break;
                     }
                  }
               } else {
                  for (unsigned s = 0; s < u->nr_srcs; ++s) {
                     uint32_t v = u->src[s];
                     if (v >= program->value_count || !program->publication[v])
                        continue;
                     if (s < 32 && !(rmask & (1u << s)))
                        continue;
                     if (v >= ins->dest && v < ins->dest + width &&
                         v - ins->dest < 32 &&
                         (live_mask & (1u << (v - ins->dest)))) {
                        reads = true;
                        break;
                     }
                  }
               }
               if (reads) {
                  if (agx_apple9_instr_block(u) != pub_blk || loop_depth > 0) {
                     free(phys_pub_ends);
                     if (reason)
                        *reason = "Apple9 texture parameter publication must stay in its consumer's block and loop";
                     return false;
                  }
                  if (++tex_consumers > 1) {
                     free(phys_pub_ends);
                     if (reason)
                        *reason = "Apple9 texture parameter publication cannot be shared across samples";
                     return false;
                  }
               }
            }
            if (program->physical && agx_apple9_vir_publishes(u)) {
               unsigned uw = agx_apple9_vir_dest_components(u);
               uint32_t wmask = apple9_publication_write_mask(u);
               while (wmask) {
                  unsigned uc = u_bit_scan(&wmask);
                  if (uc >= uw)
                     break;
                  unsigned slot = program->phys[u->dest + uc];
                  if (slot >= base && slot < base + width && slot - base < 32)
                     live_mask &= ~(1u << (slot - base));
               }
            }
         }
      }
      unsigned end = phys_pub_ends ? phys_pub_ends[i]
                                   : agx_apple9_publication_end_instr(program, ins);
      for (unsigned c = 0; c < agx_apple9_vir_dest_components(ins); ++c) {
         unsigned index = program->phys[ins->dest + c];
         if (index >= agx_apple9_publication_bound(ins) ||
             (publication_used[index] && publication_end[index] >= i)) {
            free(phys_pub_ends);
            if (reason)
               *reason = "Apple9 publication slots overlap or exceed the encoding";
            return false;
         }
         publication_used[index] = true;
         publication_end[index] = end;
      }
   }
   free(phys_pub_ends);

   unsigned execution_mask_depth = 0;
   unsigned instr_idx = 0;
   agx_apple9_foreach_instr_global(program, _vb, instruction) {
      const unsigned i = instr_idx++;
      if (instruction->encoding != AGX_APPLE9_ENC_PSEUDO &&
          instruction->encoding >= AGX_APPLE9_ENC_COUNT) {
         if (reason != NULL)
            *reason = "Apple9 instruction has an out-of-range encoding";
         return false;
      }
      const enum agx_apple9_dependency_layout dependency_layout =
         instruction->encoding == AGX_APPLE9_ENC_PSEUDO
            ? AGX_APPLE9_DEPENDENCY_NONE
            : agx_apple9_encoding_info(instruction->encoding)->dependency_layout;
      if (!agx_apple9_dependency_slot_valid(dependency_layout,
                                        instruction->scoreboard_slot)) {
         if (reason != NULL)
            *reason = "Apple9 instruction has an invalid scoreboard dependency";
         return false;
      }

      if (instruction->op == AGX_APPLE9_VIR_SHARED_STORE ||
          instruction->op == AGX_APPLE9_VIR_SHARED_ATOMIC ||
          instruction->op == AGX_APPLE9_VIR_SHARED_LOAD ||
          instruction->op == AGX_APPLE9_VIR_PRIVATE_LOAD ||
          instruction->op == AGX_APPLE9_VIR_PRIVATE_STORE) {
         struct agx_apple9_packed_instruction packed;
         if (!agx_apple9_pack_vir_instruction(instruction, program->phys, &packed, reason))
            return false;
         continue;
      }
      if (instruction->op == AGX_APPLE9_VIR_STORE_UNIFORM) {
         struct agx_apple9_packed_instruction packed;
         if (instruction->dest != AGX_APPLE9_VREG_INVALID ||
             !agx_apple9_pack_vir_instruction(instruction, program->phys, &packed, reason))
            return false;
         continue;
      }
      if (instruction->op == AGX_APPLE9_VIR_SPILL_STORE ||
          instruction->op == AGX_APPLE9_VIR_SPILL_LOAD) {
         struct agx_apple9_packed_instruction packed;
         if (instruction->immediate >= program->scratch_size / 4 ||
             !agx_apple9_pack_vir_instruction(instruction, program->phys, &packed, reason)) {
            if (reason) *reason = "Apple9 spill exceeds its frame or has an invalid dependency";
            return false;
         }
         continue;
      }
      if (instruction->op == AGX_APPLE9_VIR_DEVICE_STORE) {
         const unsigned components = instruction->memory_components;
         const unsigned gprs = agx_apple9_mem_data_gprs(instruction);
         const bool indirect =
            instruction->encoding == AGX_APPLE9_ENC_DEVICE_STORE_INDIRECT;
         const unsigned bits = instruction->memory_bits;
         const bool valid_type =
            (bits == 8 && components == 1) ||
            (bits == 16 && (components == 1 || components == 2 || components == 4)) ||
            (bits == 32 && components >= 1 && components <= 4);
         if (instruction->dest != AGX_APPLE9_VREG_INVALID || !valid_type ||
             instruction->nr_srcs != gprs + (indirect ? 3 : 1) ||
             instruction->immediate > UINT8_MAX) {
            if (reason != NULL)
               *reason = "Apple9 device store has an invalid VIR contract";
            return false;
         }

         if ((instruction->encoding != AGX_APPLE9_ENC_DEVICE_STORE &&
              !indirect)) {
            if (reason != NULL)
               *reason =
                  "Apple9 device store form disagrees with its machine encoding";
            return false;
         }

         const unsigned allocation_bits =
            bits == 8 ? 16 : (bits == 16 && components > 1) ? 32 : bits;
         const unsigned data = program->phys[instruction->src[0]];
         const unsigned index = program->phys[instruction->src[gprs]];
         bool adjacent = data + gprs <= AGX_APPLE9_GPR_COUNT;
         for (unsigned c = 1; c < gprs; ++c)
            adjacent &= program->phys[instruction->src[c]] == data + c;
         if (!agx_apple9_encoding_accepts_gpr(
                instruction->encoding, AGX_APPLE9_OPERAND_INDEX, index, 32) ||
             !agx_apple9_encoding_accepts_gpr(instruction->encoding,
                                              AGX_APPLE9_OPERAND_STORE_DATA,
                                              data, allocation_bits) ||
             !adjacent) {
            if (reason != NULL)
               *reason =
                  adjacent
                     ? "Apple9 device store violates an encoding constraint"
                     : "Apple9 vector store source is not an adjacent GPR tuple";
            return false;
         }

         if (indirect) {
            unsigned address = program->phys[instruction->src[gprs + 1]];
            unsigned high = program->phys[instruction->src[gprs + 2]];
            if (!agx_apple9_encoding_accepts_gpr(instruction->encoding,
                                                 AGX_APPLE9_OPERAND_SRC1,
                                                 address, 32) ||
                !agx_apple9_encoding_accepts_gpr(
                   instruction->encoding, AGX_APPLE9_OPERAND_SRC2, high, 32) ||
                high != address + 1) {
               if (reason)
                  *reason =
                     "Apple9 indirect store requires an adjacent address pair";
               return false;
            }
         }

         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_DEVICE_ATOMIC) {
         const unsigned components = instruction->memory_components;
         const bool indirect =
            instruction->encoding == AGX_APPLE9_ENC_DEVICE_ATOMIC_INDIRECT;
         const bool compare_exchange =
            instruction->atomic_op == AGX_APPLE9_ATOMIC_CMPXCHG;
         if ((instruction->encoding != AGX_APPLE9_ENC_DEVICE_ATOMIC && !indirect) ||
             components != (compare_exchange ? 2u : 1u) ||
             instruction->nr_srcs != components + (indirect ? 3u : 1u)) {
            if (reason != NULL)
               *reason = "Apple9 device atomic has an invalid VIR contract";
            return false;
         }
         const unsigned data = program->phys[instruction->src[0]];
         bool adjacent = true;
         for (unsigned c = 1; c < components; ++c)
            adjacent &= program->phys[instruction->src[c]] == data + c;
         const unsigned index = program->phys[instruction->src[components]];
         const bool scoreboard_valid =
            instruction->atomic_discard
               ? instruction->producer_scoreboard_slot ==
                    AGX_APPLE9_SCOREBOARD_SLOT_NONE
               : instruction->producer_scoreboard_slot >=
                       AGX_APPLE9_SCOREBOARD_SLOT_1 &&
                    instruction->producer_scoreboard_slot <=
                       AGX_APPLE9_SCOREBOARD_SLOT_6;
         const bool valid =
            instruction->memory_bits == 32 &&
            (instruction->atomic_discard
                ? instruction->dest == AGX_APPLE9_VREG_INVALID
                : instruction->dest < program->value_count) &&
            instruction->immediate <= UINT8_MAX &&
            agx_apple9_atomic_op_valid(instruction->atomic_op) && adjacent &&
            agx_apple9_encoding_accepts_gpr(
               instruction->encoding, AGX_APPLE9_OPERAND_INDEX, index, 32) &&
            agx_apple9_encoding_accepts_gpr(
               instruction->encoding, AGX_APPLE9_OPERAND_ATOMIC_DATA, data,
               32) && scoreboard_valid;
         if (!valid) {
            if (reason != NULL)
               *reason = "Apple9 device atomic has an invalid VIR contract";
            return false;
         }
         if (indirect) {
            unsigned address = program->phys[instruction->src[components + 1]];
            unsigned high = program->phys[instruction->src[components + 2]];
            if (!agx_apple9_encoding_accepts_gpr(instruction->encoding,
                                                AGX_APPLE9_OPERAND_SRC1,
                                                address, 32) ||
                !agx_apple9_encoding_accepts_gpr(instruction->encoding,
                                                AGX_APPLE9_OPERAND_SRC2,
                                                high, 32) ||
                high != address + 1) {
               if (reason)
                  *reason = "Apple9 indirect atomic requires an adjacent address pair";
               return false;
            }
         }
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
         const struct agx_apple9_vir_instr *prev =
            agx_apple9_instr_prev_global(instruction);
         const bool valid =
            instruction->encoding == AGX_APPLE9_ENC_DEVICE_ATOMIC_RESULT &&
            instruction->dest == AGX_APPLE9_VREG_INVALID &&
            instruction->nr_srcs == 1 && instruction->immediate == 0 &&
            instruction->src[0] < program->value_count && prev &&
            prev->op == AGX_APPLE9_VIR_DEVICE_ATOMIC &&
            !prev->atomic_discard &&
            prev->producer_scoreboard_slot >= AGX_APPLE9_SCOREBOARD_SLOT_1 &&
            prev->producer_scoreboard_slot <= AGX_APPLE9_SCOREBOARD_SLOT_6 &&
            instruction->producer_scoreboard_slot ==
               prev->producer_scoreboard_slot &&
            prev->dest == instruction->src[0] &&
            program->phys[instruction->src[0]] < 64;
         if (!valid) {
            if (reason != NULL)
               *reason =
                  "Apple9 atomic result materializer has an invalid VIR contract";
            return false;
         }
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_PHI) {
         const bool valid =
            instruction->encoding == AGX_APPLE9_ENC_PSEUDO &&
            instruction->dest != AGX_APPLE9_VREG_INVALID &&
            instruction->dest_components == 1 &&
            !instruction->phys_op &&
            instruction->immediate == 0 && instruction->memory_bits == 0 &&
            instruction->memory_components == 0 &&
            instruction->producer_scoreboard_slot ==
               AGX_APPLE9_SCOREBOARD_SLOT_NONE &&
            instruction->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE &&
            instruction->dest < program->value_count &&
            program->phys[instruction->dest] <= APPLE9_LAST_ALLOCATABLE_GPR;
         if (!valid) {
            if (reason != NULL)
               *reason = "Apple9 PHI has an invalid VIR contract";
            return false;
         }
         continue;
      }

      if (agx_apple9_vir_is_control_side_effect(instruction->op)) {
         if (instruction->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
             instruction->immediate == AGX_APPLE9_FENCE_COMPILER_BARRIER) {
            if (instruction->encoding != AGX_APPLE9_ENC_PSEUDO ||
                instruction->nr_srcs != 0 ||
                instruction->dest != AGX_APPLE9_VREG_INVALID ||
                instruction->memory_bits != 0 ||
                instruction->memory_components != 0 ||
                instruction->fence_slot_mask != 0 ||
                instruction->producer_scoreboard_slot !=
                   AGX_APPLE9_SCOREBOARD_SLOT_NONE ||
                instruction->scoreboard_slot !=
                   AGX_APPLE9_SCOREBOARD_SLOT_NONE) {
               if (reason != NULL)
                  *reason = "Apple9 compiler barrier has an invalid VIR contract";
               return false;
            }
            continue;
         }
         bool mesh = instruction->op == AGX_APPLE9_VIR_MESH_CONTROL ||
                     instruction->op == AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR ||
                     instruction->op == AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL;
         bool valid =
            instruction->dest == AGX_APPLE9_VREG_INVALID &&
            instruction->memory_bits == 0 &&
            instruction->memory_components == 0 &&
            (instruction->producer_scoreboard_slot ==
                AGX_APPLE9_SCOREBOARD_SLOT_NONE ||
             instruction->op == AGX_APPLE9_VIR_MESH_CONTROL) &&
            /* Compares, EXEC_MASK_PUSH, and U instructions may consume a
             * pending source or folded wait; the layout check above validated
             * their dependency field. */
            (instruction->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE ||
             instruction->op == AGX_APPLE9_VIR_PREDICATE_COMPARE ||
             instruction->op == AGX_APPLE9_VIR_EXEC_MASK_PUSH || mesh);

         switch (instruction->op) {
         case AGX_APPLE9_VIR_MESH_CONTROL:
         case AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR:
         case AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL: {
            for (unsigned s = 0; s < instruction->nr_srcs; ++s)
               valid &= instruction->src[s] < program->value_count;
            struct agx_apple9_packed_instruction packed;
            valid = valid && agx_apple9_pack_vir_instruction(
               instruction, program->phys, &packed, NULL);
            break;
         }
         case AGX_APPLE9_VIR_PREDICATE_COMPARE: {
            const unsigned condition = instruction->immediate & 0xff;
            const unsigned predicate_bank =
               (instruction->immediate & AGX_APPLE9_PREDICATE_BANK_MASK) >>
               AGX_APPLE9_PREDICATE_BANK_SHIFT;
            const bool short_form =
               instruction->encoding == AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT;
            const bool extended_form =
               instruction->encoding ==
               AGX_APPLE9_ENC_PREDICATE_COMPARE_EXTENDED;
            const bool loop_form =
               instruction->encoding == AGX_APPLE9_ENC_PREDICATE_COMPARE_LOOP;
            const bool valid_condition =
               short_form
                  ? (condition == AGX_APPLE9_PREDICATE_FGT ||
                     condition == AGX_APPLE9_PREDICATE_FLT ||
                     condition == AGX_APPLE9_PREDICATE_UGT ||
                     condition == AGX_APPLE9_PREDICATE_ULT ||
                     condition == AGX_APPLE9_PREDICATE_IGT ||
                     condition == AGX_APPLE9_PREDICATE_ILT)
                  : (extended_form || loop_form) &&
                       (condition == AGX_APPLE9_PREDICATE_EXT_FEQ ||
                        condition == AGX_APPLE9_PREDICATE_EXT_FGE_SEQUENCE ||
                        condition == AGX_APPLE9_PREDICATE_EXT_FLE_SEQUENCE ||
                        condition == AGX_APPLE9_PREDICATE_EXT_IEQ);
            valid &= (short_form || extended_form || loop_form) &&
                     instruction->nr_srcs + util_bitcount(instruction->alu_src_uniform_mask) == 2 &&
                     (instruction->immediate &
                      ~(0xffu | AGX_APPLE9_PREDICATE_INVERT |
                        AGX_APPLE9_PREDICATE_BANK_MASK)) == 0 &&
                     predicate_bank < AGX_APPLE9_PREDICATE_BANK_COUNT &&
                     valid_condition;
            break;
         }
         case AGX_APPLE9_VIR_EXEC_MASK_PUSH: {
            const unsigned selector = instruction->immediate & 0xffu;
            valid &= instruction->encoding == AGX_APPLE9_ENC_EXEC_MASK_PUSH &&
                     instruction->nr_srcs == 0 &&
                     (instruction->immediate &
                      ~(0xffu | AGX_APPLE9_EXEC_MASK_INVERT)) == 0 &&
                     selector >= AGX_APPLE9_EXEC_MASK_SOURCE(0) &&
                     selector <= AGX_APPLE9_EXEC_MASK_SOURCE(7) &&
                     ((selector - AGX_APPLE9_EXEC_MASK_SOURCE(0)) % 4) == 0;
            if (valid)
               ++execution_mask_depth;
            break;
         }
         case AGX_APPLE9_VIR_EXEC_MASK_ELSE:
            valid &= instruction->encoding == AGX_APPLE9_ENC_EXEC_MASK_ELSE &&
                     instruction->nr_srcs == 0 && instruction->immediate == 0 &&
                     execution_mask_depth > 0;
            break;
         case AGX_APPLE9_VIR_EXEC_MASK_POP:
            valid &= instruction->encoding == AGX_APPLE9_ENC_EXEC_MASK_POP &&
                     instruction->nr_srcs == 0 && instruction->immediate == 0 &&
                     execution_mask_depth > 0;
            if (valid)
               --execution_mask_depth;
            break;
         case AGX_APPLE9_VIR_LOOP_MASK_PUSH:
            valid &= instruction->encoding == AGX_APPLE9_ENC_LOOP_MASK_PUSH &&
                     instruction->nr_srcs == 0 && instruction->immediate == 0;
            break;
         case AGX_APPLE9_VIR_LOOP_MASK_UPDATE: {
            const unsigned selector = instruction->immediate;
            const unsigned bank_selector =
               selector & ~AGX_APPLE9_LOOP_MASK_INVERT;
            valid &=
               instruction->encoding == AGX_APPLE9_ENC_LOOP_MASK_UPDATE &&
               instruction->nr_srcs == 0 &&
               (selector & ~(0x1fu | AGX_APPLE9_LOOP_MASK_INVERT)) == 0 &&
               bank_selector >= AGX_APPLE9_LOOP_MASK_PREDICATE(0) &&
               bank_selector <= AGX_APPLE9_LOOP_MASK_PREDICATE(
                                   AGX_APPLE9_PREDICATE_BANK_COUNT - 1) &&
               ((bank_selector - AGX_APPLE9_LOOP_MASK_PREDICATE(0)) % 4) == 0;
            break;
         }
         case AGX_APPLE9_VIR_WORKGROUP_BARRIER:
            valid &= instruction->encoding == AGX_APPLE9_ENC_WORKGROUP_BARRIER &&
                     instruction->nr_srcs == 0 &&
                     instruction->immediate <= AGX_APPLE9_WORKGROUP_BARRIER_DEVICE;
            break;
         case AGX_APPLE9_VIR_DEVICE_FENCE: {
            const bool uses_slot_mask =
               instruction->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE ||
               instruction->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE_FS ||
               instruction->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP ||
               instruction->immediate == AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP_MEM;
            valid &= instruction->encoding == AGX_APPLE9_ENC_DEVICE_FENCE &&
                     instruction->nr_srcs == 0 &&
                     instruction->immediate <=
                        AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP_MEM &&
                     (uses_slot_mask
                         ? (instruction->fence_slot_mask & ~BITFIELD_MASK(6)) == 0
                         : instruction->fence_slot_mask == 0);
            break;
         }
         case AGX_APPLE9_VIR_WAIT:
            valid &= instruction->encoding == AGX_APPLE9_ENC_WAIT &&
                     instruction->nr_srcs == 0 && instruction->immediate != 0 &&
                     instruction->immediate <= BITFIELD_MASK(6);
            break;
         case AGX_APPLE9_VIR_HALT:
            valid &= instruction->encoding == AGX_APPLE9_ENC_HALT &&
                     instruction->nr_srcs == 0 && instruction->immediate == 0;
            break;
         case AGX_APPLE9_VIR_ABI_RETURN:
            valid &= instruction->encoding == AGX_APPLE9_ENC_ABI_RETURN &&
                     instruction->nr_srcs == 0 && instruction->immediate == 0;
            break;
         case AGX_APPLE9_VIR_OBJECT_CALL:
         case AGX_APPLE9_VIR_OBJECT_RETURN:
         case AGX_APPLE9_VIR_OBJECT_RESUME:
            valid &= instruction->encoding ==
               (instruction->op == AGX_APPLE9_VIR_OBJECT_CALL
                  ? AGX_APPLE9_ENC_OBJECT_CALL
                : instruction->op == AGX_APPLE9_VIR_OBJECT_RETURN
                  ? AGX_APPLE9_ENC_OBJECT_RETURN : AGX_APPLE9_ENC_OBJECT_RESUME) &&
               instruction->nr_srcs == 0 && instruction->immediate == 0;
            break;
         case AGX_APPLE9_VIR_LOOP_MASK_POP:
            valid &= instruction->encoding == AGX_APPLE9_ENC_LOOP_MASK_POP &&
                     instruction->nr_srcs == 0 && instruction->immediate == 0;
            break;
         case AGX_APPLE9_VIR_JMP_EXEC_ANY:
         case AGX_APPLE9_VIR_JMP_EXEC_NONE:
            valid &= instruction->encoding ==
                        (instruction->op == AGX_APPLE9_VIR_JMP_EXEC_ANY
                            ? AGX_APPLE9_ENC_JMP_EXEC_ANY
                            : AGX_APPLE9_ENC_JMP_EXEC_NONE) &&
                     instruction->nr_srcs == 0 && instruction->immediate == 0 &&
                     instruction->branch_target && instruction->branch_target->placed;
            break;
         case AGX_APPLE9_VIR_BREAK_MASK_UNWIND: {
            const unsigned scope_tag =
               AGX_APPLE9_BREAK_SCOPE_TAG(instruction->immediate);
            const unsigned predicate_bank =
               AGX_APPLE9_BREAK_PREDICATE_BANK(instruction->immediate);
            valid &=
               instruction->encoding == AGX_APPLE9_ENC_BREAK_MASK_UNWIND &&
               instruction->nr_srcs == 0 && scope_tag >= 2 && predicate_bank >= 1 &&
               predicate_bank < AGX_APPLE9_PREDICATE_BANK_COUNT;
            break;
         }
         default:
            valid = false;
            break;
         }

         if (valid) {
            unsigned tuple[AGX_APPLE9_MAX_ENCODING_OPERANDS] = {0};
            unsigned tuple_count = 0;
            const unsigned bits =
               instruction->op == AGX_APPLE9_VIR_MESH_CONTROL ? 16 : 32;
            valid &=
               encoding_tuple(instruction, program->phys, tuple, &tuple_count) &&
               agx_apple9_encoding_accepts_gpr_tuple(instruction->encoding, tuple,
                                                     tuple_count, bits);
         }
         if (!valid) {
            if (reason != NULL)
               *reason =
                  "Apple9 control-flow instruction has an invalid VIR contract";
            return false;
         }
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_ENTRY_REG) {
         if (instruction->encoding != AGX_APPLE9_ENC_PSEUDO ||
             instruction->nr_srcs != 0 ||
             instruction->dest == AGX_APPLE9_VREG_INVALID ||
             instruction->dest_components != 1 ||
             instruction->immediate >= AGX_APPLE9_GPR_COUNT) {
            if (reason != NULL)
               *reason = "Apple9 ENTRY_REG has an invalid VIR contract";
            return false;
         }
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_COVERAGE || instruction->op == AGX_APPLE9_VIR_DEPTH_STORE ||
          instruction->op == AGX_APPLE9_VIR_VARY_STORE ||
          instruction->op == AGX_APPLE9_VIR_OBJECT_GRID_EXPORT ||
          instruction->op == AGX_APPLE9_VIR_TILE_ACCESS ||
          instruction->op == AGX_APPLE9_VIR_TILE_STORE ||
          instruction->op == AGX_APPLE9_VIR_TILE_FENCE ||
          instruction->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE ||
          instruction->op == AGX_APPLE9_VIR_IMAGE_STORE) {
         unsigned gprs[AGX_APPLE9_MAX_ENCODING_OPERANDS], count;
         struct agx_apple9_packed_instruction packed;
         if (instruction->dest != AGX_APPLE9_VREG_INVALID ||
             !encoding_tuple(instruction, program->phys, gprs, &count) ||
             !agx_apple9_encoding_accepts_gpr_tuple(instruction->encoding, gprs,
                                                    count, 32) ||
             !agx_apple9_pack_vir_instruction(instruction, program->phys,
                                              &packed, reason)) {
            if (reason)
               *reason = "Apple9 graphics output has an invalid contract";
            return false;
         }
         if (instruction->op == AGX_APPLE9_VIR_TILE_FENCE &&
             instruction->scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE) {
            bool valid_producer = false;
            if (instruction->block_store_fence && instruction->immediate == 0x300 &&
                instruction->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_1) {
               for (const struct agx_apple9_vir_instr *prev =
                       agx_apple9_instr_prev(instruction);
                    prev; prev = agx_apple9_instr_prev(prev)) {
                  if (prev->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE) {
                     valid_producer = prev->producer_scoreboard_slot ==
                                      AGX_APPLE9_SCOREBOARD_SLOT_1;
                     break;
                  }
                  if (prev->producer_scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_1 ||
                      prev->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_1 ||
                      (prev->op == AGX_APPLE9_VIR_WAIT && (prev->immediate & 1u)))
                     break;
               }
            }
            if (!valid_producer) {
               if (reason)
                  *reason = "Apple9 tile fence wait requires a preceding block image store on slot 1";
               return false;
            }
         }
         continue;
      }

      if (instruction->op == AGX_APPLE9_VIR_MMA) {
         if (!agx_apple9_mma_flags_valid(instruction->immediate) ||
             instruction->dest == AGX_APPLE9_VREG_INVALID) {
            if (reason != NULL)
               *reason = "Apple9 MMA has invalid flags or destination";
            return false;
         }
         enum agx_apple9_mma_type ty_dst =
            agx_apple9_mma_dst_type(instruction->immediate);
         unsigned dst_comps = agx_apple9_mma_type_gprs(ty_dst);
         enum agx_apple9_encoding expected_enc =
            ty_dst == AGX_APPLE9_MMA_F32 ? AGX_APPLE9_ENC_MMA_F32
                                         : AGX_APPLE9_ENC_MMA_F16;
         unsigned off[3], w[3];
         unsigned expected_srcs =
            agx_apple9_mma_src_layout(instruction->immediate, off, w);
         if (instruction->encoding != expected_enc ||
             agx_apple9_vir_dest_components(instruction) != dst_comps ||
             instruction->nr_srcs != expected_srcs ||
             dst_comps > program->value_count ||
             instruction->dest > program->value_count - dst_comps) {
            if (reason != NULL)
               *reason = "Apple9 MMA violates its VIR contract";
            return false;
         }
         unsigned dst_reg = program->phys[instruction->dest];
         if (dst_reg + dst_comps > AGX_APPLE9_GPR_COUNT ||
             (dst_comps == 2 &&
              program->phys[instruction->dest + 1] != dst_reg + 1)) {
            if (reason != NULL)
               *reason = "Apple9 MMA destination is not a valid contiguous GPR tuple";
            return false;
         }
         for (unsigned c = 0; c < dst_comps; ++c) {
            unsigned maximum = program->max_phys[instruction->dest + c];
            if (maximum != AGX_APPLE9_PHYS_INVALID &&
                program->phys[instruction->dest + c] > maximum) {
               if (reason != NULL)
                  *reason = "Apple9 MMA destination violates register-class constraint";
               return false;
            }
         }
         for (unsigned k = 0; k < 3; ++k) {
            if (!w[k])
               continue;
            unsigned base = program->phys[instruction->src[off[k]]];
            if (base + w[k] > AGX_APPLE9_GPR_COUNT ||
                (w[k] == 2 &&
                 program->phys[instruction->src[off[k] + 1]] != base + 1)) {
               if (reason != NULL)
                  *reason = "Apple9 MMA source is not a valid contiguous GPR tuple";
               return false;
            }
         }
         unsigned tuple[AGX_APPLE9_MAX_ENCODING_OPERANDS] = {0};
         unsigned tuple_count = 0;
         struct agx_apple9_packed_instruction packed;
         if (!encoding_tuple(instruction, program->phys, tuple, &tuple_count) ||
             !agx_apple9_encoding_accepts_gpr_tuple(instruction->encoding, tuple,
                                                    tuple_count, 32) ||
             !agx_apple9_pack_vir_instruction(instruction, program->phys,
                                              &packed, reason)) {
            if (reason != NULL && *reason == NULL)
               *reason = "Apple9 MMA violates an encoding constraint";
            return false;
         }
         continue;
      }

      const unsigned components = agx_apple9_vir_dest_components(instruction);
      const unsigned max_components =
         instruction->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE ? 16 :
         instruction->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE ? 5 : 4;
      if (components > max_components ||
          components > program->value_count ||
          instruction->dest > program->value_count - components ||
          (components > 1 && instruction->op != AGX_APPLE9_VIR_DEVICE_LOAD &&
           instruction->op != AGX_APPLE9_VIR_SHARED_LOAD &&
           instruction->op != AGX_APPLE9_VIR_PRIVATE_LOAD &&
           instruction->op != AGX_APPLE9_VIR_IMUL_WIDE &&
           instruction->op != AGX_APPLE9_VIR_CUBE &&
           instruction->op != AGX_APPLE9_VIR_UNPACK_NORM &&
           instruction->op != AGX_APPLE9_VIR_ITER_FLAT &&
           instruction->op != AGX_APPLE9_VIR_COLLECT &&
           instruction->op != AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
           instruction->op != AGX_APPLE9_VIR_PUB_MOV &&
           instruction->op != AGX_APPLE9_VIR_TEXTURE_SAMPLE)) {
         if (reason != NULL)
            *reason = "Apple9 instruction has an invalid destination tuple";
         return false;
      }
      for (unsigned c = 1; c < components; ++c) {
         if (program->phys[instruction->dest + c] !=
             program->phys[instruction->dest] + c) {
            if (reason != NULL)
               *reason =
                  "Apple9 vector destination is not an adjacent GPR tuple";
            return false;
         }
      }
      for (unsigned c = 0; c < components; ++c) {
         const unsigned maximum = program->max_phys[instruction->dest + c];
         if (maximum != AGX_APPLE9_PHYS_INVALID &&
             program->phys[instruction->dest + c] > maximum) {
            if (reason != NULL)
               *reason =
                  "Apple9 allocation violates a value register-class constraint";
            return false;
         }
      }

      if (instruction->op == AGX_APPLE9_VIR_COLLECT) {
         if (components < 2 || instruction->nr_srcs != components ||
             instruction->encoding != AGX_APPLE9_ENC_PSEUDO ||
             instruction->memory_bits != 0 ||
             instruction->memory_components != 0 ||
             instruction->producer_scoreboard_slot !=
                AGX_APPLE9_SCOREBOARD_SLOT_NONE ||
             instruction->scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE) {
            if (reason != NULL)
               *reason = "Apple9 COLLECT has an invalid VIR contract";
            return false;
         }

         bool identity = true;
         bool disjoint = true;
         for (unsigned d = 0; d < components; ++d) {
            identity &= program->phys[instruction->dest + d] ==
                        program->phys[instruction->src[d]];
            for (unsigned s = 0; s < components; ++s) {
               disjoint &= program->phys[instruction->dest + d] !=
                           program->phys[instruction->src[s]];
            }
         }
         if (!identity && !disjoint) {
            if (reason != NULL)
               *reason =
                  "Apple9 COLLECT allocation requires an unsupported overlapping shuffle";
            return false;
         }
         continue;
      }

      /* Inline uniform/immediate operands and texture samples have their own
       * file/range rules; validate them directly through the packer. */
      if (instruction->alu_src_uniform_mask || instruction->alu_src_immediate_mask ||
          instruction->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
         struct agx_apple9_packed_instruction packed;
         if (!agx_apple9_pack_vir_instruction(instruction, program->phys,
                                             &packed, reason))
            return false;
         continue;
      }
      unsigned tuple[AGX_APPLE9_MAX_ENCODING_OPERANDS] = {0};
      unsigned tuple_count = 0;
      if (!encoding_tuple(instruction, program->phys, tuple, &tuple_count) ||
          !agx_apple9_encoding_accepts_gpr_tuple(instruction->encoding, tuple,
                                                 tuple_count, 32)) {
         if (agx_apple9_trace_enabled()) {
            fprintf(stderr,
                    "APPLE9_VALIDATE_FAIL i=%u op=%u enc=%u dst=r%u src=", i,
                    instruction->op, instruction->encoding,
                    program->phys[instruction->dest]);
            for (unsigned s = 0; s < instruction->nr_srcs; ++s)
               fprintf(stderr, "%sr%u", s ? "," : "",
                       program->phys[instruction->src[s]]);
            fputc('\n', stderr);
         }
         if (reason != NULL)
            *reason = "Apple9 allocation violates an encoding constraint";
         return false;
      }

      if (instruction->op == AGX_APPLE9_VIR_DEVICE_LOAD &&
          instruction->encoding == AGX_APPLE9_ENC_DEVICE_LOAD_POINTER) {
         if (instruction->nr_srcs != 2 ||
             program->phys[instruction->src[1]] != program->phys[instruction->src[0]] + 1 ||
             instruction->device_load_index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_NONE) {
            if (reason)
               *reason = "Apple9 pointer load must name an adjacent pair";
            return false;
         }
      } else if (instruction->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
         const bool indirect =
            instruction->encoding == AGX_APPLE9_ENC_DEVICE_LOAD_INDIRECT;
         if (instruction->nr_srcs != (indirect ? 3 : 1) ||
             (indirect && program->phys[instruction->src[2]] !=
                             program->phys[instruction->src[1]] + 1)) {
            if (reason)
               *reason = "Apple9 device-load address must be an adjacent pair";
            return false;
         }
         if ((instruction->nr_srcs != 1 && instruction->nr_srcs != 3) ||
             (instruction->device_load_index_kind !=
                 AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR &&
              instruction->device_load_index_kind !=
                 AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR)) {
            if (reason != NULL)
               *reason = "Apple9 device load has an invalid index contract";
            return false;
         }

         const bool last_use = !(instruction->live_after_mask & 1u);
         const bool expected_last_use =
            instruction->device_load_index_kind ==
            AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR;
         if (last_use != expected_last_use) {
            if (reason != NULL)
               *reason =
                  "Apple9 device-load index lifetime disagrees with VIR liveness";
            return false;
         }
      }
   }

   if (execution_mask_depth != 0) {
      if (reason != NULL)
         *reason = "Apple9 execution-mask stack is unbalanced";
      return false;
   }

   return true;
}

static bool
apple9_vir_is_async(const struct agx_apple9_vir_instr *ins)
{
   return agx_apple9_vir_is_pending_load(ins) ||
          ins->op == AGX_APPLE9_VIR_SPILL_STORE ||
          (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC && !ins->atomic_discard);
}

static enum agx_apple9_dependency_layout
apple9_instruction_dependency_layout(
   const struct agx_apple9_vir_instr *instruction)
{
   if (instruction->encoding == AGX_APPLE9_ENC_PSEUDO)
      return AGX_APPLE9_DEPENDENCY_NONE;

   return agx_apple9_encoding_info(instruction->encoding)->dependency_layout;
}

static bool
apple9_instruction_accepts_scoreboard_slot(
   const struct agx_apple9_vir_instr *instruction)
{
   if (instruction->op == AGX_APPLE9_VIR_WAIT)
      return true;
   if (instruction->op == AGX_APPLE9_VIR_TILE_FENCE)
      return false;
   return apple9_instruction_dependency_layout(instruction) !=
          AGX_APPLE9_DEPENDENCY_NONE;
}

static bool
apple9_instruction_accepts_specific_scoreboard_slot(
   const struct agx_apple9_vir_instr *instruction, uint8_t slot)
{
   return apple9_instruction_accepts_scoreboard_slot(instruction) &&
          slot >= AGX_APPLE9_SCOREBOARD_SLOT_1 &&
          slot <= AGX_APPLE9_SCOREBOARD_SLOT_6;
}

static bool
apple9_schedule_spill_completions(struct agx_apple9_vir_program *program)
{
   agx_apple9_foreach_block(program, blk) {
      agx_apple9_foreach_instr_in_block(blk, store) {
         if (store->op != AGX_APPLE9_VIR_SPILL_STORE)
            continue;
         store->completion_consumer = NULL;
         for (struct agx_apple9_vir_instr *next = agx_apple9_instr_next(store);
              next; next = agx_apple9_instr_next(next)) {
            if (agx_apple9_vir_is_control_side_effect(next->op) &&
                !(next->op == AGX_APPLE9_VIR_WAIT && next->immediate == 0))
               break;
            if (apple9_instruction_accepts_scoreboard_slot(next)) {
               store->completion_consumer = next;
               break;
            }
         }
         if (!store->completion_consumer &&
             !agx_apple9_materialize_spill_completion(program, store))
            return false;
      }
   }
   return true;
}

static bool
apple9_materialize_load(struct agx_apple9_vir_program *program,
                        struct agx_apple9_vir_instr *producer,
                        const char **reason)
{
   return agx_apple9_materialize_pending_result_before(
             program, producer, agx_apple9_instr_next_global(producer),
             reason) != NULL;
}

static bool
apple9_materialize_unsupported_loads(struct agx_apple9_vir_program *program,
                                     const char **reason)
{
   for (struct agx_apple9_block *blk = program->blocks; blk; blk = blk->next) {
      for (struct agx_apple9_vir_instr *producer =
              agx_apple9_block_first_instr(blk), *next_ins;
           producer; producer = next_ins) {
         next_ins = agx_apple9_instr_next(producer);
         const bool is_tex = producer->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE;
         if (!is_tex &&
             (!agx_apple9_vir_is_pending_load(producer) ||
              producer->producer_scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_AUTO))
            continue;
         struct agx_apple9_vir_instr *handoff =
            agx_apple9_vir_first_consumer(program, producer);
         if (handoff && handoff->scoreboard_materialize)
            continue;
         if (is_tex) {
            /* Separate the sample's fixed first-result handoff from subsequent
             * arithmetic and memory traffic, using ordinary SSA bit copies. */
            if (!apple9_materialize_load(program, producer, reason))
               return false;
            continue;
         }

         const unsigned components = agx_apple9_vir_dest_components(producer);
         bool live_out = program->output != AGX_APPLE9_VREG_INVALID &&
                         program->output >= producer->dest &&
                         program->output - producer->dest < components;
         for (unsigned l = 0; l < program->live_out_count; ++l)
            live_out |= program->live_out[l] >= producer->dest &&
                        program->live_out[l] - producer->dest < components;

         if (!handoff && !live_out) {
            for (unsigned c = 0; c < components; ++c)
               program->fixed_phys[producer->dest + c] = AGX_APPLE9_PHYS_INVALID;
            agx_apple9_vir_remove(program, producer);
            continue;
         }

         if (handoff && apple9_instruction_accepts_scoreboard_slot(handoff))
            continue;

         if (!apple9_materialize_load(program, producer, reason))
            return false;
      }
   }

   return true;
}

/* Scoreboard legalization may split a returned tuple into scalar copies.
 * Reassemble adjacent tuples for store data and indirect load addresses. */
static bool
apple9_collect_memory_source_tuples(struct agx_apple9_vir_program *program,
                                    const char **reason)
{
   agx_apple9_foreach_block(program, blk) {
      agx_apple9_foreach_instr_in_block(blk, store) {
         if (store->op == AGX_APPLE9_VIR_MMA) {
            unsigned off[3], w[3];
            agx_apple9_mma_src_layout(store->immediate, off, w);
            for (unsigned k = 0; k < 3; ++k) {
               if (w[k] < 2 ||
                   agx_apple9_vir_values_form_tuple(program, store->src + off[k], w[k]))
                  continue;
               uint32_t sources[2] = {store->src[off[k]], store->src[off[k] + 1]};
               const uint32_t tuple =
                  agx_apple9_vir_emit_collect(program, sources, 2);
               if (tuple == AGX_APPLE9_VREG_INVALID) {
                  if (reason != NULL)
                     *reason = "out of memory collecting Apple9 MMA source tuples";
                  return false;
               }
               struct agx_apple9_vir_instr *collect =
                  agx_apple9_block_last_instr(program->current_block);
               agx_apple9_vir_move_before(program, collect, store);
               store->src[off[k]] = tuple;
               store->src[off[k] + 1] = tuple + 1;
            }
            continue;
         }
         const bool load_pointer =
            store->encoding == AGX_APPLE9_ENC_DEVICE_LOAD_POINTER;
         const bool load_indirect =
            store->encoding == AGX_APPLE9_ENC_DEVICE_LOAD_INDIRECT || load_pointer;
         const bool store_indirect =
            store->encoding == AGX_APPLE9_ENC_DEVICE_STORE_INDIRECT;
         for (unsigned tuple_index = 0; tuple_index < (store_indirect ? 2 : 1);
              ++tuple_index) {
            const bool image = store->op == AGX_APPLE9_VIR_IMAGE_STORE &&
                               !store->texture_uniform_bindless;
            const bool indirect = load_indirect || tuple_index == 1 || image;
            const unsigned data_gprs = agx_apple9_mem_data_gprs(store);
            const unsigned first =
               image ? agx_apple9_image_store_pub_count(store)
               : load_pointer ? 0
               : load_indirect ? 1
               : tuple_index == 1 ? data_gprs + 1
                                  : 0;
            const unsigned components = indirect ? 2 : data_gprs;
            if ((!indirect && store->op != AGX_APPLE9_VIR_DEVICE_STORE &&
                 store->encoding != AGX_APPLE9_ENC_SHARED_STORE &&
                 store->op != AGX_APPLE9_VIR_PRIVATE_STORE) ||
                components < 2 ||
                agx_apple9_vir_values_form_tuple(program, store->src + first,
                                             components))
               continue;

            uint32_t sources[4];
            for (unsigned c = 0; c < components; ++c)
               sources[c] = store->src[first + c];

            const uint32_t tuple =
               agx_apple9_vir_emit_collect(program, sources, components);
            if (tuple == AGX_APPLE9_VREG_INVALID) {
               if (reason != NULL)
                  *reason = "out of memory collecting Apple9 memory source tuples";
               return false;
            }

            struct agx_apple9_vir_instr *collect =
               agx_apple9_block_last_instr(program->current_block);
            agx_apple9_vir_move_before(program, collect, store);
            for (unsigned c = 0; c < components; ++c)
               store->src[first + c] = tuple + c;
         }
      }
   }

   return true;
}

static const uint8_t scalar_load_preference[] = {6, 1, 2, 3, 4, 5};

static bool
apple9_materialize_scoreboard_pressure(struct agx_apple9_vir_program *program,
                                       const char **reason)
{
   for (;;) {
      bool changed = false;
      agx_apple9_vir_number_instructions(program);
      struct agx_apple9_vir_instr *handoffs[AGX_APPLE9_SCOREBOARD_SLOT_6 + 1] = {NULL};
      unsigned owners[AGX_APPLE9_SCOREBOARD_SLOT_6 + 1];
      for (unsigned slot = 0; slot < ARRAY_SIZE(owners); ++slot)
         owners[slot] = UINT_MAX;

      agx_apple9_foreach_instr_global(program, _pb, current) {
         const unsigned i = current->index;
         for (unsigned slot = 1; slot < ARRAY_SIZE(handoffs); ++slot) {
            if (handoffs[slot] == current) {
               handoffs[slot] = NULL;
               owners[slot] = UINT_MAX;
            }
         }
         if (!apple9_vir_is_async(current))
            continue;
         struct agx_apple9_vir_instr *handoff =
            agx_apple9_vir_first_consumer(program, current);
         if (!handoff)
            continue;
         bool automatic = current->producer_scoreboard_slot ==
                             AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
         unsigned slot = current->producer_scoreboard_slot;
         unsigned shared = 0;
         for (unsigned candidate = 1; candidate < ARRAY_SIZE(handoffs); ++candidate) {
            if (handoffs[candidate] == handoff)
               shared = candidate;
         }
         /* The assignment pass diagnoses explicitly incompatible slots in
          * a shared handoff; that is not a pressure problem. */
         if (shared)
            continue;
         if (automatic) {
            slot = 0;
            for (unsigned p = 0; p < ARRAY_SIZE(scalar_load_preference); ++p) {
               unsigned candidate = scalar_load_preference[p];
               if (!handoffs[candidate]) {
                  slot = candidate;
                  break;
               }
            }
         }
         if (!shared && slot >= 1 && slot < ARRAY_SIZE(handoffs) &&
             !handoffs[slot]) {
            handoffs[slot] = handoff;
            owners[slot] = i;
            continue;
         }

         /* Simulate the allocator, including fixed texture-result slots.
          * A fixed producer can conflict before all six slots are occupied.
          * Retire the conflicting group (or the oldest group under full
          * pressure) through ordinary SSA copies before this producer. */
         unsigned victim = shared;
         if (!victim && slot >= 1 && slot < ARRAY_SIZE(handoffs))
            victim = slot;
         if (!victim) {
            for (unsigned candidate = 1; candidate < ARRAY_SIZE(handoffs); ++candidate) {
               if (owners[candidate] != UINT_MAX &&
                   (!victim || owners[candidate] < owners[victim]))
                  victim = candidate;
            }
         }
         if (!victim || !handoffs[victim]) {
            if (reason)
               *reason = "Apple9 pending producer has no legal scoreboard slot";
            return false;
         }
         struct agx_apple9_vir_instr *target_handoff = handoffs[victim];
         struct agx_apple9_vir_instr *pressure_instruction = current;
         struct util_dynarray values = UTIL_DYNARRAY_INIT;
         for (struct agx_apple9_vir_instr *producer = agx_apple9_first_instr(program);
              producer && producer != current;
              producer = agx_apple9_instr_next_global(producer)) {
            if (apple9_vir_is_async(producer) &&
                agx_apple9_vir_first_consumer(program, producer) == target_handoff)
               util_dynarray_append(&values, producer);
         }

         util_dynarray_foreach(&values, struct agx_apple9_vir_instr *, value) {
            if (!agx_apple9_materialize_pending_result_before(
                   program, *value, pressure_instruction, reason)) {
               util_dynarray_fini(&values);
               if (reason != NULL && *reason == NULL)
                  *reason = "could not materialize Apple9 scoreboard pressure";
               return false;
            }
         }
         util_dynarray_fini(&values);
         changed = true;
         goto next_iter;
      }

   next_iter:
      if (!changed)
         return true;
   }
}

static bool
apple9_is_logic_handoff_source(const struct agx_apple9_vir_program *program,
                               const struct agx_apple9_vir_instr *consumer,
                               uint32_t source)
{
   const struct agx_apple9_vir_instr *producer =
      agx_apple9_definition(program, source);
   return producer != NULL &&
          (agx_apple9_vir_is_pending_load(producer) ||
           (producer->op == AGX_APPLE9_VIR_DEVICE_ATOMIC &&
            !producer->atomic_discard)) &&
          agx_apple9_vir_first_consumer(program, producer) == consumer;
}

static void
apple9_normalize_logic_handoff_source(struct agx_apple9_vir_program *program,
                                      struct agx_apple9_vir_instr *consumer)
{
   if ((consumer->encoding != AGX_APPLE9_ENC_LOGIC_EXTENDED &&
        consumer->encoding != AGX_APPLE9_ENC_LOGIC_EXPORT) ||
       consumer->nr_srcs != 2 ||
       (consumer->op != AGX_APPLE9_VIR_IAND &&
        consumer->op != AGX_APPLE9_VIR_IOR &&
        consumer->op != AGX_APPLE9_VIR_IXOR))
      return;

   const bool source_a_pending =
      apple9_is_logic_handoff_source(program, consumer, consumer->src[0]);
   const bool source_b_pending =
      apple9_is_logic_handoff_source(program, consumer, consumer->src[1]);

   /* Native Apple9 ilogic uses its one-hot pending-result mask for source A.
    * Source B is an ordinary GPR unless both operands belong to the same
    * pending group.  AND/OR/XOR are commutative, so normalize a lone pending
    * source into the architectural role before allocation derives source
    * liveness.  This is required when a pending load reuses a register whose
    * old durable value is still present: leaving it in source B silently reads
    * that stale GPR value instead of the pending result. */
   if (!source_a_pending && source_b_pending) {
      const uint32_t temporary = consumer->src[0];
      consumer->src[0] = consumer->src[1];
      consumer->src[1] = temporary;
      agx_apple9_invalidate_uses(program);
   }
}


bool
agx_apple9_assign_vir_scoreboard_slots(struct agx_apple9_vir_program *program,
                                       const char **reason)
{
   if (reason != NULL)
      *reason = NULL;
   if (program == NULL)
      return false;
   agx_apple9_invalidate_uses(program);

   agx_apple9_foreach_instr_global(program, _rb, ins) {
      if (ins->scoreboard_assigned) {
         if (ins->op == AGX_APPLE9_VIR_WAIT)
            ins->immediate = 0;
         else
            ins->scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_NONE;
         ins->scoreboard_assigned = false;
      }
      if (ins->producer_scoreboard_assigned) {
         ins->producer_scoreboard_slot = AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
         ins->producer_scoreboard_assigned = false;
      }
   }
   if (!apple9_schedule_spill_completions(program)) {
      if (reason) *reason = "out of memory scheduling Apple9 spill completion";
      return false;
   }

   if (!apple9_materialize_unsupported_loads(program, reason))
      return false;

   if (!apple9_materialize_scoreboard_pressure(program, reason))
      return false;

   agx_apple9_vir_number_instructions(program);
   uint8_t *handoff_slot =
      calloc(program->instruction_count, sizeof(*handoff_slot));
   bool occupied[AGX_APPLE9_SCOREBOARD_SLOT_6 + 1] = {false};
   if (handoff_slot == NULL && program->instruction_count != 0) {
      if (reason != NULL)
         *reason = "out of memory allocating Apple9 scoreboard slots";
      return false;
   }

   agx_apple9_foreach_instr_global(program, _ab, producer) {
      const unsigned i = producer->index;

      /* Consume an input handoff before allocating a result produced by the
       * same instruction; a returning atomic may reuse its pending input's
       * scoreboard slot, including under full six-slot pressure. */
      if (handoff_slot[i] != AGX_APPLE9_SCOREBOARD_SLOT_NONE) {
         struct agx_apple9_vir_instr *consumer = producer;
         const uint8_t slot = handoff_slot[i];
         if (consumer->op == AGX_APPLE9_VIR_WAIT) {
            consumer->immediate |= BITFIELD_BIT(slot - 1);
            consumer->scoreboard_assigned = true;
         } else {
            if (consumer->scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE &&
                consumer->scoreboard_slot != slot) {
               if (reason != NULL)
                  *reason =
                     "Apple9 consumer conflicts with allocated scoreboard slot";
               goto fail;
            }
            consumer->scoreboard_slot = slot;
            consumer->scoreboard_assigned = true;
            apple9_normalize_logic_handoff_source(program, consumer);
         }
         occupied[slot] = false;
      }

      const bool is_load = agx_apple9_vir_is_pending_load(producer);
      const bool is_returning_atomic =
         producer->op == AGX_APPLE9_VIR_DEVICE_ATOMIC &&
         !producer->atomic_discard;
      if (is_load || is_returning_atomic || producer->op == AGX_APPLE9_VIR_SPILL_STORE) {
         const bool automatic =
            producer->producer_scoreboard_slot ==
            AGX_APPLE9_SCOREBOARD_SLOT_AUTO;
         struct agx_apple9_vir_instr *handoff =
            agx_apple9_vir_first_consumer(program, producer);

         if (!handoff) {
            if (automatic || is_returning_atomic) {
               if (reason != NULL)
                  *reason =
                     "Apple9 pending result has no scoreboard-capable handoff";
               goto fail;
            }
         } else if (!apple9_instruction_accepts_scoreboard_slot(handoff)) {
            if (automatic || is_returning_atomic) {
               if (reason != NULL)
                  *reason =
                     "Apple9 pending result requires an unsupported consumer form";
               goto fail;
            }
         } else {
            uint8_t slot = handoff_slot[handoff->index];
            if (slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE) {
               if (automatic) {
                  for (unsigned p = 0; p < sizeof(scalar_load_preference) /
                                              sizeof(scalar_load_preference[0]);
                       ++p) {
                     const uint8_t candidate = scalar_load_preference[p];
                     if (!occupied[candidate] &&
                         apple9_instruction_accepts_specific_scoreboard_slot(
                            handoff, candidate)) {
                        slot = candidate;
                        break;
                     }
                  }
               } else {
                  slot = producer->producer_scoreboard_slot;
               }

               if (!apple9_instruction_accepts_specific_scoreboard_slot(
                      handoff, slot) ||
                   occupied[slot]) {
                  if (reason != NULL)
                     *reason = "Apple9 scoreboard has no compatible free slot";
                  goto fail;
               }
               occupied[slot] = true;
               handoff_slot[handoff->index] = slot;
            } else if (!automatic &&
                       producer->producer_scoreboard_slot != slot) {
               if (reason != NULL)
                  *reason =
                     "Apple9 multi-source scoreboard group uses different slots";
               goto fail;
            }

            producer->producer_scoreboard_assigned = automatic;
            if (automatic && (is_load ||
                              producer->op == AGX_APPLE9_VIR_TILE_LOAD ||
                              producer->op == AGX_APPLE9_VIR_ITER_FLAT ||
                              producer->op == AGX_APPLE9_VIR_SPILL_LOAD ||
                              producer->op == AGX_APPLE9_VIR_SPILL_STORE ||
                              producer->op == AGX_APPLE9_VIR_PRIVATE_LOAD ||
                              producer->op == AGX_APPLE9_VIR_SHARED_LOAD ||
                              producer->op == AGX_APPLE9_VIR_SHARED_ATOMIC ||
                              producer->op == AGX_APPLE9_VIR_GET_SR)) {
               producer->producer_scoreboard_slot = slot;
            } else if (automatic) {
               producer->producer_scoreboard_slot = slot;
               struct agx_apple9_vir_instr *publication =
                  agx_apple9_instr_next_global(producer);
               assert(publication &&
                      publication->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT);
               publication->producer_scoreboard_slot = slot;
            }
         }
      }

   }

   free(handoff_slot);
   return apple9_collect_memory_source_tuples(program, reason);

fail:
   free(handoff_slot);
   return false;
}

bool
agx_apple9_decode_mesh(const uint8_t in[6],
                       struct agx_apple9_mesh_instruction *ins)
{
   if (!in || !ins)
      return false;
   uint64_t word = 0;
   for (unsigned i = 0; i < 6; ++i)
      word |= (uint64_t)in[i] << (8 * i);

   struct agx_apple9_mesh_instruction decoded = {0};
   decoded.input_wait_mask = (word >> 12) & 0x3f;
   word &= ~(UINT64_C(0x3f) << 12);
   const uint64_t count_mask =
      (UINT64_C(255) << 24) | (UINT64_C(255) << 33) | (UINT64_C(1) << 42);
   const uint64_t submit_mask = (UINT64_C(255) << 24) | (UINT64_C(3) << 35);
   if ((word & ~count_mask) == UINT64_C(0x300000540357)) {
      unsigned a = (word >> 24) & 255, b = (word >> 33) & 255;
      decoded.kind = AGX_APPLE9_MESH_CONTROL;
      decoded.count_gpr = a / 2;
      decoded.count_high = a & 1;
      decoded.auxiliary_gpr = b / 2;
      decoded.auxiliary_high = b & 1;
      decoded.control42 = (word >> 42) & 1;
      if (decoded.count_gpr >= AGX_APPLE9_GPR_COUNT ||
          decoded.auxiliary_gpr >= AGX_APPLE9_GPR_COUNT)
         return false;
   } else if ((word & ~submit_mask) == UINT64_C(0x0006005406d7)) {
      decoded.kind = AGX_APPLE9_MESH_SUBMIT;
      decoded.source_gpr = (word >> 24) & 127;
      decoded.release = (word >> 31) & 1;
      decoded.mode = (word >> 35) & 3;
      if (decoded.mode > AGX_APPLE9_MESH_SUBMIT_CHANNEL ||
          (decoded.mode == AGX_APPLE9_MESH_SUBMIT_CULL && decoded.input_wait_mask) ||
          decoded.source_gpr >= AGX_APPLE9_GPR_COUNT ||
          (decoded.mode != AGX_APPLE9_MESH_SUBMIT_CULL &&
           decoded.source_gpr + 1 >= AGX_APPLE9_GPR_COUNT))
         return false;
   } else {
      return false;
   }

   *ins = decoded;
   return true;
}

bool
agx_apple9_optimize_vir(struct agx_apple9_vir_program *p)
{
   return agx_apple9_optimize_vir_with_constants(p, NULL);
}

bool
agx_apple9_encoding_accepts_gpr_tuple(enum agx_apple9_encoding encoding,
                                      const unsigned *gprs,
                                      unsigned operand_count, unsigned bits)
{
   const struct agx_apple9_encoding_info *info =
      agx_apple9_encoding_info(encoding);

   unsigned gpr_operand_count = 0;
   for (unsigned i = 0; i < info->operand_count; ++i)
      gpr_operand_count += !!(info->operands[i].files & AGX_APPLE9_FILE_GPR);

   if (operand_count != gpr_operand_count)
      return false;

   unsigned gpr_index = 0;
   for (unsigned i = 0; i < info->operand_count; ++i) {
      const struct agx_apple9_operand_constraint *operand = &info->operands[i];
      if (!(operand->files & AGX_APPLE9_FILE_GPR))
         continue;
      if (!agx_apple9_encoding_accepts_gpr(encoding, operand->role,
                                           gprs[gpr_index], bits))
         return false;
      ++gpr_index;
   }

   return true;
}

/* Test-only VIR builders, queries, and packers moved from agx_apple9_ir.c. */

unsigned
agx_apple9_vir_opcode_count(void)
{
   return AGX_APPLE9_VIR_OPCODE_COUNT;
}

bool
agx_apple9_vir_emit_image_store(struct agx_apple9_vir_program *program,
                                const uint32_t xy[2], const uint32_t rgba[4],
                                uint32_t index, uint32_t layer, bool integer)
{
   bool layered = layer != AGX_APPLE9_VREG_INVALID;
   if (!xy)
      return false;
   uint32_t coords[3] = {xy[0], xy[1], layered ? layer : 0};
   return agx_apple9_vir_emit_image_store_ex(program, coords, rgba, index,
                                             layered ? 2 : 0, 32, integer,
                                             false);
}

uint32_t
agx_apple9_vir_emit_shared_load(struct agx_apple9_vir_program *program,
                                uint32_t index, unsigned root,
                                unsigned components)
{
   return a9_emit_local_load(program, false, index, root, components, 32);
}

bool
agx_apple9_vir_emit_shared_store(struct agx_apple9_vir_program *program,
                                 const uint32_t *data, unsigned components,
                                 uint32_t index, unsigned root)
{
   return a9_emit_local_store(program, false, data, components, 32, index, root);
}

uint32_t
agx_apple9_vir_emit_device_load(
   struct agx_apple9_vir_program *program, unsigned binding, uint32_t index,
   const struct agx_apple9_device_load_contract *contract)
{
   return a9_emit_device_load(program, binding, index, 1, 32, contract);
}

uint32_t
agx_apple9_vir_emit_device_load_vector(
   struct agx_apple9_vir_program *program, unsigned binding, uint32_t index,
   unsigned components, const struct agx_apple9_device_load_contract *contract)
{
   if (components < 2)
      return AGX_APPLE9_VREG_INVALID;
   return a9_emit_device_load(program, binding, index, components, 32, contract);
}

uint32_t
agx_apple9_vir_emit_texture_sample(struct agx_apple9_vir_program *program,
                                   const uint32_t coords[2], uint32_t one,
                                   unsigned texture, unsigned sampler)
{
   if (!coords)
      return AGX_APPLE9_VREG_INVALID;
   const struct a9_tex_desc d = {
      .pub_enc = AGX_APPLE9_ENC_TEXTURE_COORDS,
      .sample_enc = AGX_APPLE9_ENC_TEXTURE_SAMPLE,
      .pub_comps = 2,
      .nr_pub_srcs = 3,
      .texture = texture,
      .sampler = sampler,
      .pub_srcs = {coords[0], coords[1], one},
   };
   return a9_emit_tex(program, &d);
}

uint32_t
agx_apple9_vir_emit_texture_lod(struct agx_apple9_vir_program *program,
                                const uint32_t coords[2], uint32_t packed_lod,
                                unsigned texture, unsigned sampler, bool bias)
{
   return a9_tex_lod(program, coords, packed_lod, texture, sampler, bias);
}

uint32_t
agx_apple9_vir_emit_split(struct agx_apple9_vir_program *program,
                          uint32_t src, unsigned components)
{
   if (program == NULL || src >= program->value_count ||
       components < 1 || components > 5)
      return AGX_APPLE9_VREG_INVALID;

   const uint32_t dest = program->value_count;
   if (!agx_apple9_vir_append_values(program, components))
      return AGX_APPLE9_VREG_INVALID;

   struct agx_apple9_vir_instr *instruction =
      agx_apple9_vir_append_instruction(program);
   if (instruction == NULL) {
      program->value_count = dest;
      return AGX_APPLE9_VREG_INVALID;
   }

   *instruction = (struct agx_apple9_vir_instr){
      .op = AGX_APPLE9_VIR_SPLIT,
      .encoding = AGX_APPLE9_ENC_PSEUDO,
      .dest = dest,
      .dest_components = components,
      .nr_srcs = 1,
      .src = {src},
   };
   return dest;
}

uint32_t
agx_apple9_vir_emit_mov(struct agx_apple9_vir_program *program, uint32_t src)
{
   if (program == NULL || src >= program->value_count)
      return AGX_APPLE9_VREG_INVALID;
   return agx_apple9_vir_emit(program, AGX_APPLE9_VIR_MOV,
                              AGX_APPLE9_ENC_PSEUDO, &src, 1, 0);
}

bool
agx_apple9_vir_emit_swap(struct agx_apple9_vir_program *program,
                         uint32_t a, uint32_t b)
{
   if (program == NULL || a == AGX_APPLE9_VREG_INVALID ||
       b == AGX_APPLE9_VREG_INVALID)
      return false;
   const uint32_t srcs[2] = {a, b};
   return agx_apple9_vir_emit_side_effect(program, AGX_APPLE9_VIR_SWAP,
                                          AGX_APPLE9_ENC_PSEUDO, srcs, 2, 0);
}

bool
agx_apple9_vir_set_device_load_index_kind(
   struct agx_apple9_vir_program *program, uint32_t value,
   enum agx_apple9_device_load_index_kind index_kind)
{
   if (index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR &&
       index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR)
      return false;

   for (struct agx_apple9_block *blk = program->last_block; blk; blk = blk->prev) {
      for (struct agx_apple9_vir_instr *instruction =
              agx_apple9_block_last_instr(blk);
           instruction; instruction = agx_apple9_instr_prev(instruction)) {
         if (instruction->dest != value)
            continue;
         if (instruction->op != AGX_APPLE9_VIR_DEVICE_LOAD)
            return false;
         if ((instruction->encoding != AGX_APPLE9_ENC_DEVICE_LOAD &&
              instruction->encoding != AGX_APPLE9_ENC_DEVICE_LOAD_INDIRECT) ||
             (instruction->nr_srcs != 1 && instruction->nr_srcs != 3)) {
            return false;
         }
         instruction->device_load_index_kind = index_kind;
         return true;
      }
   }

   return false;
}

bool
agx_apple9_vir_add_live_out(struct agx_apple9_vir_program *program,
                            uint32_t value)
{
   return agx_apple9_vir_append_live_out(program, value, AGX_APPLE9_PHYS_INVALID, true);
}

void
agx_apple9_vir_set_source(struct agx_apple9_vir_program *program,
                          struct agx_apple9_vir_instr *instr, unsigned source,
                          uint32_t value)
{
   struct agx_apple9_use_analysis *a = program->use_analysis;
   uint32_t *slot = agx_apple9_vir_src_ptr(instr, source);
   const uint32_t old = *slot;
   program->dependencies_finalized = false;
   *slot = value;
   if (!a || !a->valid || old == value)
      return;
   if (old >= program->value_count || value >= program->value_count) {
      a->valid = false;
      return;
   }

   struct agx_apple9_use **link = &a->first[old], *previous = NULL;
   while (*link && ((*link)->instruction != instr || (*link)->source != source)) {
      previous = *link;
      link = &(*link)->next;
   }
   struct agx_apple9_use *use = *link;
   if (!use) {
      a->valid = false;
      return;
   }
   *link = use->next;
   if (a->last[old] == use)
      a->last[old] = previous;

   /* Chains are ordered by (position, source), as the rebuild appends them. */
   const unsigned position = instr->index;
   previous = NULL;
   link = &a->first[value];
   while (*link) {
      const unsigned p = (*link)->instruction->index;
      if (p > position || (p == position && (*link)->source > source))
         break;
      previous = *link;
      link = &(*link)->next;
   }
   use->next = *link;
   *link = use;
   if (!use->next)
      a->last[value] = use;
}

bool
agx_apple9_compute_physical_publication_ends(
   const struct agx_apple9_vir_program *program, unsigned *ends_out)
{
   if (!program || !program->physical || !ends_out)
      return false;

   const unsigned n = agx_apple9_vir_number_instructions(program);
   unsigned next_wait[7];
   for (unsigned s = 0; s < 7; ++s)
      next_wait[s] = n;

   unsigned slot_end[AGX_APPLE9_PUBLICATION_COUNT] = {0};
   unsigned next_pub[AGX_APPLE9_PUBLICATION_COUNT];
   for (unsigned p = 0; p < AGX_APPLE9_PUBLICATION_COUNT; ++p)
      next_pub[p] = n;

   for (const struct agx_apple9_vir_instr *ins = agx_apple9_last_instr(program);
        ins; ins = agx_apple9_instr_prev_global(ins)) {
      const unsigned pos = ins->index;
      if (agx_apple9_vir_publishes(ins)) {
         unsigned base = program->phys[ins->dest];
         unsigned width = agx_apple9_vir_dest_components(ins);
         if (ins->op != AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
             ins->op != AGX_APPLE9_VIR_PUB_MOV &&
             !ins->param_export &&
             ins->encoding != AGX_APPLE9_ENC_LOGIC_EXPORT) {
            ends_out[pos] = n;
         } else {
            bool uniform_next_pub = true;
            unsigned end = pos;
            unsigned ref_pub = base < AGX_APPLE9_PUBLICATION_COUNT
                                  ? next_pub[base] : n;
            for (unsigned c = 0; c < width; ++c) {
               unsigned p = base + c;
               if (p >= AGX_APPLE9_PUBLICATION_COUNT)
                  continue;
               if (next_pub[p] != ref_pub)
                  uniform_next_pub = false;
               end = MAX2(end, slot_end[p]);
            }
            ends_out[pos] = uniform_next_pub
                               ? end
                               : agx_apple9_publication_end_instr(program, ins);
         }
         for (unsigned c = 0; c < width; ++c) {
            unsigned p = base + c;
            if (p < AGX_APPLE9_PUBLICATION_COUNT) {
               slot_end[p] = 0;
               next_pub[p] = pos;
            }
         }
      }

      unsigned read_end = n;
      bool computed_read_end = false;
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         uint32_t v = ins->src[s];
         if (v >= program->value_count || !program->publication[v])
            continue;
         unsigned p = program->phys[v];
         if (p >= AGX_APPLE9_PUBLICATION_COUNT)
            continue;
         if (!computed_read_end) {
            if (ins->op == AGX_APPLE9_VIR_COVERAGE ||
                ins->op == AGX_APPLE9_VIR_DEPTH_STORE ||
                ins->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE ||
                ins->op == AGX_APPLE9_VIR_IMAGE_STORE) {
               read_end = pos;
            } else if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
               unsigned slot = ins->producer_scoreboard_slot;
               read_end = (slot >= 1 && slot <= 6) ? next_wait[slot] : n;
            } else {
               read_end = n;
            }
            computed_read_end = true;
         }
         slot_end[p] = MAX2(slot_end[p], read_end);
         if (s == 0 && ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
            uint32_t rmask = apple9_texture_sample_read_mask(ins);
            while (rmask) {
               unsigned bit = u_bit_scan(&rmask);
               if (p + bit < AGX_APPLE9_PUBLICATION_COUNT)
                  slot_end[p + bit] = MAX2(slot_end[p + bit], read_end);
            }
         }
      }

      if (ins->scoreboard_slot >= 1 && ins->scoreboard_slot <= 6)
         next_wait[ins->scoreboard_slot] = pos;
      if (ins->op == AGX_APPLE9_VIR_WAIT) {
         for (unsigned s = 1; s <= 6; ++s) {
            if (ins->immediate & BITFIELD_BIT(s - 1))
               next_wait[s] = pos;
         }
      }
   }

   return true;
}

struct agx_apple9_vir_instr *
agx_apple9_vir_first_consumer(const struct agx_apple9_vir_program *program,
                              const struct agx_apple9_vir_instr *producer)
{
   if (producer->op == AGX_APPLE9_VIR_SPILL_STORE)
      return producer->completion_consumer;
   if (!agx_apple9_analyze_uses((struct agx_apple9_vir_program *)program))
      return NULL;
   const unsigned producer_pos = producer->index;
   const uint32_t first = producer->dest;
   const unsigned components = agx_apple9_vir_dest_components(producer);
   struct agx_apple9_vir_instr *first_use = NULL;
   for (unsigned c = 0; c < components; ++c) {
      for (const struct agx_apple9_use *use = agx_apple9_uses(program, first + c);
           use; use = use->next) {
         if (use->instruction->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
            continue;
         if (use->instruction->index > producer_pos &&
             (!first_use || use->instruction->index < first_use->index))
            first_use = use->instruction;
         break;
      }
   }
   return first_use;
}

bool
agx_apple9_encode_mesh(uint8_t out[6],
                       const struct agx_apple9_mesh_instruction *ins)
{
   if (!out || !ins || ins->input_wait_mask > 0x3f)
      return false;

   uint64_t word;
   switch (ins->kind) {
   case AGX_APPLE9_MESH_CONTROL:
      if (ins->count_gpr >= AGX_APPLE9_GPR_COUNT ||
          ins->auxiliary_gpr >= AGX_APPLE9_GPR_COUNT)
         return false;
      word = UINT64_C(0x300000540357) |
             ((uint64_t)(2 * ins->count_gpr + ins->count_high) << 24) |
             ((uint64_t)(2 * ins->auxiliary_gpr + ins->auxiliary_high) << 33) |
             ((uint64_t)ins->control42 << 42);
      break;
   case AGX_APPLE9_MESH_SUBMIT:
      if ((unsigned)ins->mode > AGX_APPLE9_MESH_SUBMIT_CHANNEL ||
          (ins->mode == AGX_APPLE9_MESH_SUBMIT_CULL && ins->input_wait_mask) ||
          ins->source_gpr >= AGX_APPLE9_GPR_COUNT ||
          (ins->mode != AGX_APPLE9_MESH_SUBMIT_CULL &&
           ins->source_gpr + 1 >= AGX_APPLE9_GPR_COUNT))
         return false;
      word = UINT64_C(0x0006005406d7) | ((uint64_t)ins->source_gpr << 24) |
             ((uint64_t)ins->release << 31) | ((uint64_t)ins->mode << 35);
      break;
   default:
      return false;
   }

   word |= (uint64_t)ins->input_wait_mask << 12;
   for (unsigned i = 0; i < 6; ++i)
      out[i] = word >> (8 * i);
   return true;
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
       !pub->param_export &&
       pub->encoding != AGX_APPLE9_ENC_LOGIC_EXPORT)
      return program->instruction_count;

   if (program->physical) {
      unsigned base = program->phys[pub->dest];
      unsigned width = agx_apple9_vir_dest_components(pub);
      for (const struct agx_apple9_vir_instr *ins =
              agx_apple9_instr_next_global(pub);
           ins; ins = agx_apple9_instr_next_global(ins)) {
         bool reads_pub = false;
         if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE && ins->nr_srcs > 0 &&
             ins->src[0] < program->value_count &&
             program->publication[ins->src[0]]) {
            unsigned u_base = program->phys[ins->src[0]];
            uint32_t rmask = apple9_texture_sample_read_mask(ins);
            while (rmask) {
               unsigned bit = u_bit_scan(&rmask);
               unsigned slot = u_base + bit;
               if (slot >= base && slot < base + width) {
                  reads_pub = true;
                  break;
               }
            }
         }
         for (unsigned s = 0; !reads_pub && s < ins->nr_srcs; ++s) {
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
            agx_apple9_texture_handoff(program, sample);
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
agx_apple9_pack_branch(bool any, int64_t displacement,
                       struct agx_apple9_packed_instruction *packed)
{
   uint8_t bytes[10];
   if (!packed || !agx_apple9_encode_branch(bytes, any, displacement))
      return false;
   memset(packed, 0, sizeof(*packed));
   memcpy(packed->bytes, bytes, sizeof(bytes));
   packed->length = sizeof(bytes);
   return true;
}

bool
agx_apple9_pack_get_sr_ex(unsigned dst, uint8_t selector, uint8_t datapath,
                          enum agx_apple9_scoreboard_slot slot, bool extended,
                          struct agx_apple9_packed_instruction *packed)
{
   if (dst >= AGX_APPLE9_GPR_COUNT)
      return false;
   struct agx_apple9_vir_instr ins = {
      .op = AGX_APPLE9_VIR_GET_SR,
      .encoding = extended ? AGX_APPLE9_ENC_GET_SR_EXTENDED
                           : AGX_APPLE9_ENC_GET_SR,
      .dest = 0,
      .dest_components = 1,
      .immediate = selector | ((uint32_t)datapath << 8),
      .producer_scoreboard_slot = slot,
   };
   uint8_t phys[1] = {(uint8_t)dst};
   return agx_apple9_pack_vir_instruction(&ins, phys, packed, NULL);
}

bool
agx_apple9_pack_local_store(unsigned data, unsigned root, unsigned index,
                            unsigned bits,
                            enum agx_apple9_local_index_kind index_kind,
                            unsigned offset_B, bool retain_data,
                            bool release_index,
                            struct agx_apple9_packed_instruction *packed)
{
   if (!packed || data >= AGX_APPLE9_GPR_COUNT || index >= AGX_APPLE9_GPR_COUNT ||
       offset_B >= 8192 ||
       (index_kind != AGX_APPLE9_LOCAL_INDEX_NONE &&
        index_kind != AGX_APPLE9_LOCAL_INDEX_GPR) ||
       (index_kind == AGX_APPLE9_LOCAL_INDEX_NONE && (index || release_index)))
      return false;
   const bool indexed = index_kind == AGX_APPLE9_LOCAL_INDEX_GPR;
   struct agx_apple9_vir_instr ins = {
      .op = AGX_APPLE9_VIR_SHARED_STORE,
      .encoding = indexed ? AGX_APPLE9_ENC_LOCAL_STORE_INDEXED
                          : AGX_APPLE9_ENC_LOCAL_STORE,
      .dest = AGX_APPLE9_VREG_INVALID,
      .nr_srcs = indexed ? 2u : 1u,
      .src = {0, 1},
      .immediate = root,
      .memory_bits = bits,
      .memory_offset = (int32_t)offset_B,
      .local_index_kind = index_kind,
      .live_after_mask = (uint16_t)((retain_data ? 1u : 0u) |
                                    ((indexed && !release_index) ? 2u : 0u)),
   };
   uint8_t phys[2] = {(uint8_t)data, (uint8_t)index};
   return agx_apple9_pack_vir_instruction(&ins, phys, packed, NULL);
}

bool
agx_apple9_pack_mov_imm(unsigned dst, unsigned value,
                        struct agx_apple9_packed_instruction *packed)
{
   if (dst >= 16 || value > 0x7f)
      return false;
   struct agx_apple9_vir_instr ins = {
      .op = AGX_APPLE9_VIR_IMM,
      .encoding = AGX_APPLE9_ENC_MOV_IMM32,
      .dest = 0,
      .dest_components = 1,
      .immediate = value,
   };
   uint8_t phys[1] = {(uint8_t)dst};
   return agx_apple9_pack_vir_instruction(&ins, phys, packed, NULL);
}

bool
agx_apple9_pack_mov_imm32(unsigned dst, uint32_t value,
                          struct agx_apple9_packed_instruction *packed)
{
   uint8_t bytes[8];
   if (!packed || !agx_apple9_encode_literal32(bytes, dst, value))
      return false;
   memset(packed, 0, sizeof(*packed));
   memcpy(packed->bytes, bytes, sizeof(bytes));
   packed->length = sizeof(bytes);
   return true;
}

bool
agx_apple9_pack_get_sr(unsigned dst, uint8_t selector, uint8_t datapath,
                       struct agx_apple9_packed_instruction *packed)
{
   return agx_apple9_pack_get_sr_ex(dst, selector, datapath,
                                    AGX_APPLE9_SCOREBOARD_SLOT_1, false,
                                    packed);
}

bool
agx_apple9_pack_mov(unsigned dst, unsigned src,
                    struct agx_apple9_packed_instruction *packed)
{
   if (src >= AGX_APPLE9_GPR_COUNT)
      return false;
   uint8_t bytes[4];
   if (!agx_apple9_encode_mov4(bytes, dst, src, false, false, false, false,
                               true, false, 0))
      return false;
   memset(packed, 0, sizeof(*packed));
   memcpy(packed->bytes, bytes, sizeof(bytes));
   packed->length = sizeof(bytes);
   return true;
}

static bool
a9_test_pack_device_load(unsigned dst, unsigned index, unsigned binding,
                         unsigned comps, unsigned bits,
                         enum agx_apple9_device_load_index_kind index_kind,
                         uint8_t flags,
                         enum agx_apple9_scoreboard_slot incoming_slot,
                         enum agx_apple9_scoreboard_slot producer_slot,
                         struct agx_apple9_packed_instruction *packed)
{
   const bool u16_vec = bits == 16 && (comps == 2 || comps == 4);
   const unsigned gprs = u16_vec ? comps / 2 : comps;
   const bool no_index = index_kind == AGX_APPLE9_DEVICE_LOAD_INDEX_NONE;
   if (dst >= AGX_APPLE9_GPR_COUNT || dst + gprs > AGX_APPLE9_GPR_COUNT ||
       (!no_index && index >= AGX_APPLE9_GPR_COUNT) ||
       (!no_index &&
        index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR &&
        index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR))
      return false;
   struct agx_apple9_vir_instr ins = {
      .op = AGX_APPLE9_VIR_DEVICE_LOAD,
      .encoding = AGX_APPLE9_ENC_DEVICE_LOAD,
      .dest = 0,
      .dest_components = gprs,
      .nr_srcs = 1,
      .src = {gprs},
      .immediate = binding,
      .memory_bits = bits,
      .memory_components = comps,
      .memory_index_shift =
         u16_vec ? (comps == 4 ? 3u : 2u)
                 : util_logbase2(bits / 8) + (comps == 1 ? 0u : comps == 2 ? 1u : 2u),
      .device_load_index_kind = no_index
                                   ? AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR
                                   : index_kind,
      .device_load_flags = flags,
      .live_after_mask =
         (no_index || index_kind == AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR)
            ? 1u
            : 0u,
      .scoreboard_slot = incoming_slot,
      .producer_scoreboard_slot = producer_slot,
   };
   uint8_t phys[5] = {0};
   for (unsigned c = 0; c < gprs; ++c)
      phys[c] = (uint8_t)(dst + c);
   phys[gprs] = no_index ? 0 : (uint8_t)index;
   if (!agx_apple9_pack_vir_instruction(&ins, phys, packed, NULL))
      return false;
   if (no_index) {
      packed->bytes[5] = 0;
      packed->bytes[6] &= ~0x20u; /* Clear has_idx (bit 53). */
   }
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
   return a9_test_pack_device_load(dst, index, binding, 1, bits, index_kind,
                                   flags, incoming_slot, producer_slot, packed);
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
   return a9_test_pack_device_load(dst, index, binding, components, 32,
                                   index_kind, flags, incoming_slot,
                                   producer_slot, packed);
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
   return a9_test_pack_device_load(dst, index, binding, components, 16,
                                   index_kind, flags, incoming_slot,
                                   producer_slot, packed);
}

bool
agx_apple9_pack_device_load_u32(
   unsigned dst, unsigned index, unsigned binding,
   enum agx_apple9_device_load_index_kind index_kind, uint8_t flags,
   enum agx_apple9_scoreboard_slot incoming_slot,
   enum agx_apple9_scoreboard_slot producer_slot,
   struct agx_apple9_packed_instruction *packed)
{
   return agx_apple9_pack_device_load_scalar(
      dst, index, binding, 32, index_kind, flags, incoming_slot,
      producer_slot, packed);
}

static bool
a9_test_pack_device_store(unsigned data, unsigned index, unsigned binding,
                          unsigned comps, unsigned bits,
                          enum agx_apple9_scoreboard_slot scoreboard_slot,
                          bool release_index,
                          struct agx_apple9_packed_instruction *packed)
{
   const bool u16_vec = bits == 16 && (comps == 2 || comps == 4);
   const unsigned gprs = u16_vec ? comps / 2 : comps;
   if (data >= AGX_APPLE9_GPR_COUNT || data + gprs > AGX_APPLE9_GPR_COUNT ||
       index >= AGX_APPLE9_GPR_COUNT)
      return false;
   struct agx_apple9_vir_instr ins = {
      .op = AGX_APPLE9_VIR_DEVICE_STORE,
      .encoding = AGX_APPLE9_ENC_DEVICE_STORE,
      .dest = AGX_APPLE9_VREG_INVALID,
      .nr_srcs = gprs + 1,
      .immediate = binding,
      .memory_bits = bits,
      .memory_components = comps,
      .memory_index_shift =
         u16_vec ? (comps == 4 ? 3u : 2u)
                 : util_logbase2(bits / 8) + (comps == 1 ? 0u : comps == 2 ? 1u : 2u),
      .live_after_mask = release_index ? 0u : (uint16_t)BITFIELD_BIT(gprs),
      .scoreboard_slot = scoreboard_slot,
   };
   uint8_t phys[5] = {0};
   for (unsigned c = 0; c < gprs; ++c) {
      ins.src[c] = c;
      phys[c] = (uint8_t)(data + c);
   }
   ins.src[gprs] = gprs;
   phys[gprs] = (uint8_t)index;
   return agx_apple9_pack_vir_instruction(&ins, phys, packed, NULL);
}

bool
agx_apple9_pack_device_store_scalar(
   unsigned data, unsigned index, unsigned binding, unsigned bits,
   enum agx_apple9_scoreboard_slot scoreboard_slot, bool release_index,
   struct agx_apple9_packed_instruction *packed)
{
   if (bits != 8 && bits != 16 && bits != 32)
      return false;
   return a9_test_pack_device_store(data, index, binding, 1, bits,
                                    scoreboard_slot, release_index, packed);
}

bool
agx_apple9_pack_device_store_vector_u32(
   unsigned data, unsigned index, unsigned binding, unsigned components,
   enum agx_apple9_scoreboard_slot scoreboard_slot, bool release_index,
   struct agx_apple9_packed_instruction *packed)
{
   if (components < 1 || components > 4)
      return false;
   if (!a9_test_pack_device_store(data, index, binding, components, 32,
                                  scoreboard_slot, release_index, packed))
      return false;
   if (components == 1)
      packed->bytes[11] = 0x10;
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
   return a9_test_pack_device_store(data, index, binding, components, 16,
                                    scoreboard_slot, release_index, packed);
}

bool
agx_apple9_pack_device_atomic(
   unsigned index, unsigned data, unsigned binding, enum agx_apple9_atomic_op op,
   bool discard_result,
   enum agx_apple9_scoreboard_slot input_dependency,
   struct agx_apple9_packed_instruction *packed)
{
   const unsigned comps = op == AGX_APPLE9_ATOMIC_CMPXCHG ? 2u : 1u;
   if (index >= AGX_APPLE9_GPR_COUNT || data >= AGX_APPLE9_GPR_COUNT ||
       data + comps > AGX_APPLE9_GPR_COUNT || binding >= 128)
      return false;
   struct agx_apple9_vir_instr ins = {
      .op = AGX_APPLE9_VIR_DEVICE_ATOMIC,
      .encoding = AGX_APPLE9_ENC_DEVICE_ATOMIC,
      .dest = discard_result ? AGX_APPLE9_VREG_INVALID : 3u,
      .dest_components = discard_result ? 0u : 1u,
      .nr_srcs = comps + 1,
      .immediate = binding,
      .memory_bits = 32,
      .memory_components = comps,
      .atomic_op = op,
      .atomic_discard = discard_result,
      .live_after_mask = (uint16_t)BITFIELD_MASK(comps + 1),
      .scoreboard_slot = input_dependency,
   };
   uint8_t phys[4] = {0};
   for (unsigned c = 0; c < comps; ++c) {
      ins.src[c] = c;
      phys[c] = (uint8_t)(data + c);
   }
   ins.src[comps] = comps;
   phys[comps] = (uint8_t)index;
   return agx_apple9_pack_vir_instruction(&ins, phys, packed, NULL);
}

bool
a9_test_expand_and_pack(const struct agx_apple9_vir_instr *ins,
                        const uint8_t *phys, unsigned phys_count,
                        uint8_t *out_bytes, unsigned max_bytes,
                        unsigned *out_len, unsigned *out_instrs,
                        const char **reason)
{
   if (reason)
      *reason = NULL;
   if (!ins || !phys || !out_bytes || !out_len)
      return false;

   struct agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);
   const unsigned base_count = AGX_APPLE9_GPR_COUNT + AGX_APPLE9_PUBLICATION_COUNT;
   const unsigned extra_max = 1 + AGX_APPLE9_MAX_VIR_SRCS;
   if (!agx_apple9_vir_append_values(&p, base_count + extra_max)) {
      agx_apple9_vir_finish(&p);
      return false;
   }
   p.phys = calloc(p.value_count, 1);
   p.publication = calloc(p.value_count, sizeof(bool));
   p.phys_capacity = p.publication_capacity = p.value_count;
   if (!p.phys || !p.publication) {
      agx_apple9_vir_finish(&p);
      return false;
   }
   for (unsigned r = 0; r < AGX_APPLE9_GPR_COUNT; ++r) {
      p.phys[r] = r;
      p.publication[r] = false;
   }
   for (unsigned c = 0; c < AGX_APPLE9_PUBLICATION_COUNT; ++c) {
      p.phys[AGX_APPLE9_GPR_COUNT + c] = c;
      p.publication[AGX_APPLE9_GPR_COUNT + c] = true;
   }

   unsigned next_extra = base_count;
   struct agx_apple9_vir_instr copy = *ins;
   bool pub_dest = agx_apple9_vir_publishes(ins);
   if (copy.dest != AGX_APPLE9_VREG_INVALID) {
      if (copy.dest >= phys_count) {
         agx_apple9_vir_finish(&p);
         return false;
      }
      unsigned reg = phys[copy.dest];
      if (pub_dest) {
         copy.dest = AGX_APPLE9_GPR_COUNT + reg;
      } else if (reg < AGX_APPLE9_GPR_COUNT) {
         copy.dest = reg;
      } else {
         p.phys[next_extra] = reg;
         copy.dest = next_extra++;
      }
   }
   for (unsigned s = 0; s < copy.nr_srcs; ++s) {
      if (copy.src[s] == AGX_APPLE9_VREG_INVALID)
         continue;
      if (copy.src[s] >= phys_count) {
         agx_apple9_vir_finish(&p);
         return false;
      }
      unsigned reg = phys[copy.src[s]];
      if (reg < AGX_APPLE9_GPR_COUNT) {
         copy.src[s] = reg;
      } else {
         p.phys[next_extra] = reg;
         copy.src[s] = next_extra++;
      }
   }

   struct agx_apple9_vir_instr *slot = agx_apple9_vir_append_instruction(&p);
   if (!slot) {
      agx_apple9_vir_finish(&p);
      return false;
   }
   *slot = copy;
   p.physical = true;

   bool ok = agx_apple9_expand_pseudos(&p, reason);
   unsigned total = 0, count = 0;
   if (ok) {
      agx_apple9_foreach_instr_global(&p, _b, emitted) {
         struct agx_apple9_packed_instruction packed = {0};
         if (!agx_apple9_pack_vir_instruction(emitted, p.phys, &packed, reason)) {
            ok = false;
            break;
         }
         if (packed.length > sizeof(packed.bytes) || total + packed.length > max_bytes) {
            ok = false;
            break;
         }
         memcpy(out_bytes + total, packed.bytes, packed.length);
         total += packed.length;
         ++count;
      }
   }
   if (ok) {
      *out_len = total;
      if (out_instrs)
         *out_instrs = count;
   }
   agx_apple9_vir_finish(&p);
   return ok;
}
