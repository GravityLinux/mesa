/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * Test-only Apple9 VIR support routines (key serializer, post-RA allocation
 * validator, and test builder/packer wrappers). Linked only into compiler test
 * targets, never into libgravity_compiler.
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
      program->fragment_shader,
      program->dependencies_finalized,
      program->publication_count, program->peak_live_gprs,
      program->max_phys_gpr, program->private_size, program->scratch_size,
      program->spill_slots,
   };
   util_dynarray_append_array(key, uint8_t, header, sizeof(header));
   util_dynarray_append_array(key, uint8_t, program->reserved_gprs,
                              sizeof(program->reserved_gprs));

   struct hash_table *block_ids = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *block_starts = _mesa_pointer_hash_table_create(NULL);
   if (!block_ids || !block_starts) {
      _mesa_hash_table_destroy(block_ids, NULL);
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
           I; I = agx_apple9_instr_next(I))
         pos++;
      bi++;
   }

   struct hash_table *nir_blocks = _mesa_pointer_hash_table_create(NULL);
   if (!nir_blocks) {
      _mesa_hash_table_destroy(block_ids, NULL);
      _mesa_hash_table_destroy(block_starts, NULL);
      return false;
   }
   for (const struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      struct apple9_key_nir *k = b->nir ? apple9_key_nir_entry(nir_blocks, b->nir) : NULL;
      struct apple9_key_nir *e = b->nir_exit ? apple9_key_nir_entry(nir_blocks, b->nir_exit) : NULL;
      if ((b->nir && !k) || (b->nir_exit && !e)) {
         _mesa_hash_table_destroy(nir_blocks, NULL);
         _mesa_hash_table_destroy(block_ids, NULL);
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
         struct agx_apple9_vir_instr copy = {0};
         copy.op = I->op;
         copy.dst = I->dst;
         copy.immediate = I->immediate;
         if (I->nr_srcs <= A9_INLINE_SRCS) {
            for (unsigned s = 0; s < I->nr_srcs; ++s)
               copy.srcs[s] = a9_src_at(I, s);
         }
         copy.saturate = I->saturate;
         copy.local_control = I->local_control;
         copy.spill_access = I->spill_access;
         copy.publication_handoff = I->publication_handoff;
         copy.param_export = I->param_export;
         copy.memory_volatile = I->memory_volatile;
         copy.memory_coherent = I->memory_coherent;
         copy.mesh_control42 = I->mesh_control42;
         copy.mesh_release = I->mesh_release;
         copy.select_float_immediates = I->select_float_immediates;
         copy.half_op = I->half_op;
         copy.nr_srcs = I->nr_srcs;
         copy.producer_scoreboard_slot = I->producer_scoreboard_slot;
         copy.scoreboard_slot = I->scoreboard_slot;
         switch (agx_apple9_vir_extra_kind(I->op)) {
         case AGX_APPLE9_VIR_EXTRA_NONE:
            break;
         case AGX_APPLE9_VIR_EXTRA_PRED:
            copy.u.pred.form = I->u.pred.form;
            break;
         case AGX_APPLE9_VIR_EXTRA_MEM:
            copy.u.mem.offset = I->u.mem.offset;
            copy.u.mem.bits = I->u.mem.bits;
            copy.u.mem.components = I->u.mem.components;
            copy.u.mem.index_shift = I->u.mem.index_shift;
            copy.u.mem.atomic_op = I->u.mem.atomic_op;
            copy.u.mem.tile_sample_mask = I->u.mem.tile_sample_mask;
            copy.u.mem.device_load_flags = I->u.mem.device_load_flags;
            copy.u.mem.device_load_index_kind = I->u.mem.device_load_index_kind;
            copy.u.mem.local_index_kind = I->u.mem.local_index_kind;
            copy.u.mem.global = I->u.mem.global;
            copy.u.mem.atomic_discard = I->u.mem.atomic_discard;
            break;
         case AGX_APPLE9_VIR_EXTRA_TEX:
            copy.u.tex.offset = I->u.tex.offset;
            copy.u.tex.texture_index = I->u.tex.texture_index;
            copy.u.tex.sampler_index = I->u.tex.sampler_index;
            copy.u.tex.dimension = I->u.tex.dimension;
            copy.u.tex.form = I->u.tex.form;
            copy.u.tex.result_mask = I->u.tex.result_mask;
            copy.u.tex.image_bits = I->u.tex.image_bits;
            copy.u.tex.imm_lod_uq4_2 = I->u.tex.imm_lod_uq4_2;
            copy.u.tex.gather_component = I->u.tex.gather_component;
            copy.u.tex.shadow = I->u.tex.shadow;
            copy.u.tex.min_lod = I->u.tex.min_lod;
            copy.u.tex.fetch = I->u.tex.fetch;
            copy.u.tex.lod_query = I->u.tex.lod_query;
            copy.u.tex.multisampled = I->u.tex.multisampled;
            copy.u.tex.sample_zero = I->u.tex.sample_zero;
            copy.u.tex.gather = I->u.tex.gather;
            copy.u.tex.sparse = I->u.tex.sparse;
            copy.u.tex.has_offset = I->u.tex.has_offset;
            copy.u.tex.texture_bindless = I->u.tex.texture_bindless;
            copy.u.tex.sampler_bindless = I->u.tex.sampler_bindless;
            copy.u.tex.texture_uniform_bindless = I->u.tex.texture_uniform_bindless;
            copy.u.tex.sampler_uniform_bindless = I->u.tex.sampler_uniform_bindless;
            copy.u.tex.imm_lod = I->u.tex.imm_lod;
            break;
         case AGX_APPLE9_VIR_EXTRA_CF:
            copy.u.cf.branch_target =
               (void *)(uintptr_t)apple9_block_ref_map(I->u.cf.branch_target, block_ids);
            break;
         case AGX_APPLE9_VIR_EXTRA_UNI:
            copy.u.uni.op = I->u.uni.op;
            copy.u.uni.is_signed = I->u.uni.is_signed;
            break;
         case AGX_APPLE9_VIR_EXTRA_PUB:
            copy.u.pub.layout = I->u.pub.layout;
            break;
         case AGX_APPLE9_VIR_EXTRA_SR:
            copy.u.sr = I->u.sr;
            break;
         case AGX_APPLE9_VIR_EXTRA_FENCE:
            copy.u.fence.slot_mask = I->u.fence.slot_mask;
            copy.u.fence.block_store = I->u.fence.block_store;
            break;
         }
         util_dynarray_append(key, apple9_block_ref_map(b, block_ids));
         util_dynarray_append_array(key, uint8_t, &copy, sizeof(copy));
         if (I->nr_srcs > A9_INLINE_SRCS && I->ext_srcs) {
            util_dynarray_append_array(key, uint8_t, I->ext_srcs,
                                       I->nr_srcs * sizeof(*I->ext_srcs));
         }
      }
   }
   _mesa_hash_table_destroy(block_ids, NULL);
   _mesa_hash_table_destroy(block_starts, NULL);
   return true;
}

static uint32_t
apple9_publication_write_mask(const struct agx_apple9_vir_instr *ins)
{
   if (ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE) {
      switch (ins->u.pub.layout) {
      case AGX_APPLE9_PUB_LAYOUT_TEXTURE_LOD:
         /* Writes offsets 0, 1, 3 (offset 2 is reserved). */
         return 0x0bu;
      case AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD:
         /* Writes offsets 0, 1, 4..7 (offsets 2, 3 are reserved). */
         return 0xf3u;
      case AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD_VOLUME:
         /* Writes offsets 0..2, 4..9 (offset 3 and 10..15 are reserved). */
         return 0x3f7u;
      case AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD_VOLUME_MIN_LOD:
         /* Writes offsets 0..9 (offsets 10..15 are reserved). */
         return 0x3ffu;
      case AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE_2D:
         /* Writes offsets 0..3, 6, 7 (offsets 4, 5 are reserved). */
         return 0xcfu;
      case AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE_16:
         /* Writes offsets 0..3 (offsets 4..7 are reserved). */
         return 0x0fu;
      case AGX_APPLE9_PUB_LAYOUT_BLOCK_STORE:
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
   if (sample->u.tex.form == AGX_APPLE9_TEX_FORM_GRAD) {
      const bool volume_block = sample->u.tex.dimension == 3 ||
                                sample->u.tex.dimension == 1 ||
                                sample->u.tex.dimension == 4;
      const bool extended = sample->u.tex.dimension ||
                            sample->u.tex.shadow ||
                            sample->u.tex.min_lod;
      if (volume_block)
         return sample->u.tex.min_lod ? 0x3ffu : 0x3f7u;
      return extended ? 0x0ffu : 0x0f3u;
   }
   if (sample->u.tex.form == AGX_APPLE9_TEX_FORM_LOD) {
      if (sample->u.tex.multisampled || sample->u.tex.dimension ||
          sample->u.tex.shadow || sample->u.tex.min_lod)
         return 0x0fu;
      return 0x0bu;
   }
   const unsigned table_srcs =
      sample->u.tex.texture_bindless + sample->u.tex.sampler_bindless;
   if (sample->u.tex.form == AGX_APPLE9_TEX_FORM_SAMPLE &&
       sample->u.tex.dimension == 5 && !sample->u.tex.shadow &&
       sample->nr_srcs == 1u + table_srcs)
      return 0x01u;
   return 0x03u;
}

static inline bool
apple9_publication_is_transient(const struct agx_apple9_vir_instr *pub)
{
   return pub->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE ||
          pub->op == AGX_APPLE9_VIR_PUB_MOV ||
          pub->param_export ||
          (a9_dst_is_pub(pub->dst) &&
           agx_apple9_vir_opcodes[pub->op].family == AGX_APPLE9_VIR_FAMILY_LOGIC);
}

static inline bool
apple9_pub_consumer_retires_at_issue(enum agx_apple9_vir_opcode op)
{
   return op == AGX_APPLE9_VIR_COVERAGE ||
          op == AGX_APPLE9_VIR_DEPTH_STORE ||
          op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE ||
          op == AGX_APPLE9_VIR_IMAGE_STORE;
}

static inline bool
apple9_instr_waits_slot(const struct agx_apple9_vir_instr *ins, unsigned slot)
{
   return slot >= 1 && slot <= 6 &&
          (ins->scoreboard_slot == slot ||
           (ins->op == AGX_APPLE9_VIR_WAIT &&
            (ins->immediate & BITFIELD_BIT(slot - 1))));
}

static void
apple9_compute_physical_publication_ends(
   const struct agx_apple9_vir_program *program, unsigned *ends_out)
{
   const unsigned n = agx_apple9_vir_number_instructions(program);
   unsigned next_wait[7];
   for (unsigned s = 0; s < 7; ++s)
      next_wait[s] = n;

   unsigned slot_end[AGX_APPLE9_PUBLICATION_COUNT] = {0};

   for (const struct agx_apple9_vir_instr *ins = agx_apple9_last_instr(program);
        ins; ins = agx_apple9_instr_prev_global(ins)) {
      const unsigned pos = ins->index;
      if (agx_apple9_vir_publishes(ins) && a9_dst_is_pub(ins->dst)) {
         unsigned base = ins->dst.value;
         unsigned width = agx_apple9_vir_dest_components(ins);
         if (!apple9_publication_is_transient(ins)) {
            ends_out[pos] = n;
         } else {
            unsigned end = pos;
            for (unsigned c = 0; c < width; ++c) {
               unsigned p = base + c;
               if (p < AGX_APPLE9_PUBLICATION_COUNT)
                  end = MAX2(end, slot_end[p]);
            }
            ends_out[pos] = end;
         }
         for (unsigned c = 0; c < width; ++c) {
            unsigned p = base + c;
            if (p < AGX_APPLE9_PUBLICATION_COUNT)
               slot_end[p] = 0;
         }
      }

      unsigned read_end = n;
      bool computed_read_end = false;
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         struct a9_src src = a9_src_at(ins, s);
         if (!a9_src_is_pub(src) || src.value >= AGX_APPLE9_PUBLICATION_COUNT)
            continue;
         if (!computed_read_end) {
            if (apple9_pub_consumer_retires_at_issue(ins->op)) {
               read_end = pos;
            } else if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
               unsigned slot = ins->producer_scoreboard_slot;
               read_end = (slot >= 1 && slot <= 6) ? next_wait[slot] : n;
            } else {
               read_end = n;
            }
            computed_read_end = true;
         }
         slot_end[src.value] = MAX2(slot_end[src.value], read_end);
         if (s == 0 && ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
            uint32_t rmask = apple9_texture_sample_read_mask(ins);
            while (rmask) {
               unsigned bit = u_bit_scan(&rmask);
               if (src.value + bit < AGX_APPLE9_PUBLICATION_COUNT)
                  slot_end[src.value + bit] = MAX2(slot_end[src.value + bit], read_end);
            }
         }
      }

      for (unsigned s = 1; s <= 6; ++s) {
         if (apple9_instr_waits_slot(ins, s))
            next_wait[s] = pos;
      }
   }
}

static bool
apple9_is_expandable_pseudo(const struct agx_apple9_vir_instr *ins)
{
   switch (ins->op) {
   case AGX_APPLE9_VIR_PUBLICATION_TUPLE:
   case AGX_APPLE9_VIR_PACK_UNORM_4X8:
   case AGX_APPLE9_VIR_PACK_SNORM_4X8:
   case AGX_APPLE9_VIR_PACK_SRGB_4X8:
   case AGX_APPLE9_VIR_PACK_HALF_2X16:
   case AGX_APPLE9_VIR_PACK_BFLOAT_2X16:
   case AGX_APPLE9_VIR_F2F16:
   case AGX_APPLE9_VIR_F2BF:
   case AGX_APPLE9_VIR_BFADD:
   case AGX_APPLE9_VIR_BFSUB:
   case AGX_APPLE9_VIR_BFMUL:
   case AGX_APPLE9_VIR_BFFMA:
      return true;
   case AGX_APPLE9_VIR_GET_SR:
      return ins->u.sr.zext16;
   default:
      return false;
   }
}

bool
agx_apple9_validate_vir_allocation(const struct agx_apple9_vir_program *program,
                                   const char **reason)
{
   if (reason != NULL)
      *reason = NULL;
   if (!agx_apple9_validate_mesh_control(program, reason))
      return false;

   agx_apple9_foreach_instr_global(program, _sb, ins) {
      if (a9_dst_is_ssa(ins->dst)) {
         if (reason != NULL)
            *reason = "Apple9 virtual IR has not been allocated";
         return false;
      }
      for (unsigned s = 0; s < ins->nr_srcs; ++s) {
         if (a9_src_is_ssa(a9_src_at(ins, s))) {
            if (reason != NULL)
               *reason = "Apple9 virtual IR has not been allocated";
            return false;
         }
      }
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
   if (program->instruction_count > 0) {
      phys_pub_ends = malloc(program->instruction_count * sizeof(*phys_pub_ends));
      if (!phys_pub_ends) {
         if (reason)
            *reason = "out of memory validating Apple9 publications";
         return false;
      }
      apple9_compute_physical_publication_ends(program, phys_pub_ends);
   }

   unsigned publication_end[AGX_APPLE9_PUBLICATION_COUNT] = {0};
   bool publication_used[AGX_APPLE9_PUBLICATION_COUNT] = {false};
   agx_apple9_foreach_instr_global(program, _pb, ins) {
      const unsigned i = ins->index;
      if (!agx_apple9_vir_publishes(ins))
         continue;
      if (!a9_dst_is_pub(ins->dst)) {
         free(phys_pub_ends);
         if (reason)
            *reason = "Apple9 publishing instruction must target a publication slot";
         return false;
      }
      if ((ins->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
           ins->u.pub.layout != AGX_APPLE9_PUB_LAYOUT_PAIR) ||
          ins->param_export ||
          (ins->op == AGX_APPLE9_VIR_PUB_MOV &&
           (ins->immediate & AGX_APPLE9_PUB_MOV_MODE_MASK) ==
              AGX_APPLE9_PUB_MOV_NORMAL)) {
         unsigned base = ins->dst.value;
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
               if (u->nr_srcs > 0 && a9_src_is_pub(a9_src_at(u, 0))) {
                  unsigned u_base = a9_src_at(u, 0).value;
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
                  struct a9_src src = a9_src_at(u, s);
                  if (!a9_src_is_pub(src) || (s < 32 && !(rmask & (1u << s))))
                     continue;
                  unsigned slot = src.value;
                  if (slot >= base && slot < base + width &&
                      slot - base < 32 &&
                      (live_mask & (1u << (slot - base)))) {
                     reads = true;
                     break;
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
            if (agx_apple9_vir_publishes(u) && a9_dst_is_pub(u->dst)) {
               unsigned uw = agx_apple9_vir_dest_components(u);
               uint32_t wmask = apple9_publication_write_mask(u);
               while (wmask) {
                  unsigned uc = u_bit_scan(&wmask);
                  if (uc >= uw)
                     break;
                  unsigned slot = u->dst.value + uc;
                  if (slot >= base && slot < base + width && slot - base < 32)
                     live_mask &= ~(1u << (slot - base));
               }
            }
         }
      }
      unsigned end = phys_pub_ends ? phys_pub_ends[i] : program->instruction_count;
      for (unsigned c = 0; c < agx_apple9_vir_dest_components(ins); ++c) {
         unsigned index = ins->dst.value + c;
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
   agx_apple9_foreach_instr_global(program, _vb, instruction) {
      if (!agx_apple9_vir_opcode_info(instruction->op)) {
         if (reason != NULL)
            *reason = "Apple9 instruction has an out-of-range opcode";
         return false;
      }

      /* Non-packed structural pseudos. */
      if (instruction->op == AGX_APPLE9_VIR_PHI) {
         if (!a9_dst_is_gpr(instruction->dst) || instruction->dst.comps != 1 ||
             instruction->immediate != 0 ||
             instruction->producer_scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE ||
             instruction->scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE ||
             instruction->dst.value > APPLE9_LAST_ALLOCATABLE_GPR) {
            if (reason) *reason = "Apple9 PHI has an invalid VIR contract";
            return false;
         }
         continue;
      }
      if (instruction->op == AGX_APPLE9_VIR_ABI_RETURN) {
         bool ok = !a9_dst_valid(instruction->dst) &&
                   (instruction->immediate == 0 ||
                    instruction->immediate == AGX_APPLE9_ABI_RETURN_KEEP_LIVE) &&
                   instruction->producer_scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE &&
                   instruction->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE;
         for (unsigned s = 0; ok && s < instruction->nr_srcs; ++s) {
            struct a9_src src = a9_src_at(instruction, s);
            if (a9_src_is_gpr(src))
               ok &= src.value < AGX_APPLE9_GPR_COUNT;
         }
         if (!ok) {
            if (reason) *reason = "Apple9 ABI_RETURN has an invalid VIR contract";
            return false;
         }
         continue;
      }
      if (instruction->op == AGX_APPLE9_VIR_COLLECT) {
         unsigned comps = agx_apple9_vir_dest_components(instruction);
         bool ok = a9_dst_is_gpr(instruction->dst) && comps >= 2 && comps <= 4 &&
                   instruction->dst.value <= AGX_APPLE9_GPR_COUNT - comps &&
                   instruction->nr_srcs == comps &&
                   instruction->producer_scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE &&
                   instruction->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE;
         bool identity = true, disjoint = true;
         for (unsigned d = 0; ok && d < comps; ++d) {
            struct a9_src sd = a9_src_at(instruction, d);
            ok &= a9_src_is_gpr(sd) && sd.value < AGX_APPLE9_GPR_COUNT;
            identity &= (instruction->dst.value + d) == sd.value;
            for (unsigned s = 0; s < comps; ++s)
               disjoint &= (instruction->dst.value + d) != a9_src_at(instruction, s).value;
         }
         if (!ok || (!identity && !disjoint)) {
            if (reason) *reason = "Apple9 COLLECT has an invalid VIR contract";
            return false;
         }
         continue;
      }

      /* Multi-instruction expandable pseudos: validate via production expand+pack. */
      if (apple9_is_expandable_pseudo(instruction)) {
         uint8_t scratch_bytes[256];
         unsigned scratch_len = 0;
         if (!a9_test_expand_and_pack(instruction, scratch_bytes,
                                      sizeof(scratch_bytes), &scratch_len,
                                      NULL, reason))
            return false;
         continue;
      }

      /* Program-level stateful invariants that single-instruction packing cannot see. */
      switch (instruction->op) {
      case AGX_APPLE9_VIR_ENTRY_REG:
         if (instruction->dst.comps != 1) {
            if (reason) *reason = "Apple9 ENTRY_REG has an invalid VIR contract";
            return false;
         }
         break;
      case AGX_APPLE9_VIR_EXEC_MASK_PUSH:
         ++execution_mask_depth;
         break;
      case AGX_APPLE9_VIR_EXEC_MASK_ELSE:
         if (execution_mask_depth == 0) {
            if (reason) *reason = "Apple9 EXEC_MASK_ELSE outside execution mask";
            return false;
         }
         break;
      case AGX_APPLE9_VIR_EXEC_MASK_POP:
         if (execution_mask_depth == 0) {
            if (reason) *reason = "Apple9 EXEC_MASK_POP outside execution mask";
            return false;
         }
         --execution_mask_depth;
         break;
      case AGX_APPLE9_VIR_LOOP_MASK_UPDATE: {
         unsigned sel = instruction->immediate;
         unsigned bank_sel = sel & ~AGX_APPLE9_LOOP_MASK_INVERT;
         if ((sel & ~(0x1fu | AGX_APPLE9_LOOP_MASK_INVERT)) ||
             bank_sel < AGX_APPLE9_LOOP_MASK_PREDICATE(0) ||
             bank_sel > AGX_APPLE9_LOOP_MASK_PREDICATE(AGX_APPLE9_PREDICATE_BANK_COUNT - 1) ||
             ((bank_sel - AGX_APPLE9_LOOP_MASK_PREDICATE(0)) % 4) != 0) {
            if (reason) *reason = "Apple9 LOOP_MASK_UPDATE has an invalid predicate bank";
            return false;
         }
         break;
      }
      case AGX_APPLE9_VIR_JMP_EXEC_ANY:
      case AGX_APPLE9_VIR_JMP_EXEC_NONE:
      case AGX_APPLE9_VIR_OBJECT_CALL:
         if (instruction->immediate != 0 || !instruction->u.cf.branch_target ||
             !instruction->u.cf.branch_target->placed) {
            if (reason) *reason = "Apple9 branch targets an unplaced block";
            return false;
         }
         break;
      case AGX_APPLE9_VIR_DEVICE_FENCE:
         if (instruction->immediate == AGX_APPLE9_FENCE_COMPILER_BARRIER &&
             instruction->producer_scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE) {
            if (reason) *reason = "Apple9 compiler barrier has an invalid VIR contract";
            return false;
         }
         break;
      case AGX_APPLE9_VIR_SPILL_STORE:
      case AGX_APPLE9_VIR_SPILL_LOAD:
         if (instruction->immediate >= program->scratch_size / 4) {
            if (reason) *reason = "Apple9 spill exceeds its frame or has an invalid dependency";
            return false;
         }
         break;
      case AGX_APPLE9_VIR_DEVICE_ATOMIC:
         if (instruction->u.mem.atomic_discard
                ? (instruction->dst.comps != 0 ||
                   instruction->producer_scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE)
                : (instruction->dst.comps != 1 ||
                   instruction->producer_scoreboard_slot < AGX_APPLE9_SCOREBOARD_SLOT_1 ||
                   instruction->producer_scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6)) {
            if (reason) *reason = "Apple9 device atomic has an invalid VIR contract";
            return false;
         }
         break;
      case AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT: {
         const struct agx_apple9_vir_instr *prev =
            agx_apple9_instr_prev_global(instruction);
         if (!prev || prev->op != AGX_APPLE9_VIR_DEVICE_ATOMIC ||
             prev->u.mem.atomic_discard ||
             prev->producer_scoreboard_slot != instruction->producer_scoreboard_slot ||
             !a9_dst_is_gpr(prev->dst) || instruction->nr_srcs != 1 ||
             !a9_src_is_gpr(instruction->srcs[0]) ||
             prev->dst.value != instruction->srcs[0].value) {
            if (reason) *reason = "Apple9 atomic result materializer has an invalid VIR contract";
            return false;
         }
         break;
      }
      case AGX_APPLE9_VIR_TILE_FENCE:
         if (instruction->scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE) {
            bool valid_producer = false;
            unsigned slot = instruction->scoreboard_slot;
            if (instruction->u.fence.block_store && instruction->immediate == 0x300 &&
                slot >= AGX_APPLE9_SCOREBOARD_SLOT_1 &&
                slot <= AGX_APPLE9_SCOREBOARD_SLOT_6) {
               for (const struct agx_apple9_vir_instr *prev =
                       agx_apple9_instr_prev(instruction);
                    prev; prev = agx_apple9_instr_prev(prev)) {
                  if (prev->op == AGX_APPLE9_VIR_BLOCK_IMAGE_STORE &&
                      prev->producer_scoreboard_slot == slot) {
                     valid_producer = true;
                     break;
                  }
                  if (prev->producer_scoreboard_slot == slot ||
                      prev->scoreboard_slot == slot ||
                      (prev->op == AGX_APPLE9_VIR_WAIT &&
                       (prev->immediate & BITFIELD_BIT(slot - 1))))
                     break;
               }
            }
            if (!valid_producer) {
               if (reason)
                  *reason = "Apple9 tile fence wait requires a preceding block image store on the waited slot";
               return false;
            }
         }
         break;
      case AGX_APPLE9_VIR_DEVICE_LOAD:
         if (instruction->nr_srcs >= 1 &&
             !agx_apple9_device_load_is_pointer(instruction)) {
            bool last_use = !a9_src_live(instruction, 0);
            bool expected_last_use =
               instruction->u.mem.device_load_index_kind ==
               AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR;
            if (last_use != expected_last_use) {
               if (reason)
                  *reason = "Apple9 device-load index lifetime disagrees with VIR liveness";
               return false;
            }
         }
         break;
      default:
         break;
      }

      /* Validate all instruction-level register files, bounds, arity, alignment,
       * inline operands, immediates, and dependency layout via the real packer. */
      struct agx_apple9_packed_instruction packed;
      if (!agx_apple9_pack_vir_instruction(instruction, &packed, reason))
         return false;
   }

   if (execution_mask_depth != 0) {
      if (reason != NULL)
         *reason = "Apple9 execution-mask stack is unbalanced";
      return false;
   }

   return true;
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

/* Test-only VIR builders, queries, and packers moved from agx_apple9_ir.c. */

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
                                             layered ? 2 : 0, 32, integer);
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
      .pub_layout = AGX_APPLE9_PUB_LAYOUT_TEXTURE_COORDS,
      .texture_form = AGX_APPLE9_TEX_FORM_SAMPLE,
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
      .dst = a9_dst_ssa(dest, components),
      .nr_srcs = 1,
      .srcs = {a9_ssa(src)},
   };
   return dest;
}

uint32_t
agx_apple9_vir_emit_mov(struct agx_apple9_vir_program *program, uint32_t src)
{
   if (program == NULL || src >= program->value_count)
      return AGX_APPLE9_VREG_INVALID;
   return agx_apple9_vir_emit(program, AGX_APPLE9_VIR_MOV, &src, 1, 0);
}

bool
agx_apple9_vir_emit_swap(struct agx_apple9_vir_program *program,
                         uint32_t a, uint32_t b)
{
   if (program == NULL || a == AGX_APPLE9_VREG_INVALID ||
       b == AGX_APPLE9_VREG_INVALID)
      return false;
   const uint32_t srcs[2] = {a, b};
   return agx_apple9_vir_emit_side_effect(program, AGX_APPLE9_VIR_SWAP, srcs, 2,
                                          0);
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
         if (!a9_dst_valid(instruction->dst) || instruction->dst.value != value)
            continue;
         if (instruction->op != AGX_APPLE9_VIR_DEVICE_LOAD)
            return false;
         if (agx_apple9_device_load_is_pointer(instruction) ||
             (instruction->nr_srcs != 1 && instruction->nr_srcs != 3)) {
            return false;
         }
         instruction->u.mem.device_load_index_kind = index_kind;
         return true;
      }
   }

   return false;
}

bool
agx_apple9_vir_add_live_out(struct agx_apple9_vir_program *program,
                            uint32_t value)
{
   if (!program || value >= program->value_count)
      return false;
   struct agx_apple9_vir_instr *ret =
      agx_apple9_vir_find_or_emit_abi_sink(program);
   if (!ret)
      return false;
   for (unsigned s = 0; s < ret->nr_srcs; ++s) {
      struct a9_src src = a9_src_at(ret, s);
      if (a9_src_is_ssa(src) && src.value == value && src.abi_reg == 0)
         return true;
   }
   if (!agx_apple9_vir_push_src(ret, a9_ssa(value))) {
      program->oom = true;
      return false;
   }
   agx_apple9_invalidate_uses(program);
   return true;
}

void
agx_apple9_vir_set_source(struct agx_apple9_vir_program *program,
                          struct agx_apple9_vir_instr *instr, unsigned source,
                          uint32_t value)
{
   struct agx_apple9_use_analysis *a = program->use_analysis;
   struct a9_src *slot = a9_src_ptr(instr, source);
   const uint32_t old = a9_src_is_reg(*slot) ? slot->value : AGX_APPLE9_VREG_INVALID;
   program->dependencies_finalized = false;
   slot->kind = A9_LOC_SSA;
   slot->value = value;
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
   if (dst >= AGX_APPLE9_GPR_COUNT || (!extended && dst >= 64))
      return false;
   struct agx_apple9_vir_instr ins = {
      .op = AGX_APPLE9_VIR_GET_SR,
      .dst = a9_dst_gpr(dst, 1),
      .immediate = selector | ((uint32_t)datapath << 8),
      .producer_scoreboard_slot = slot,
   };
   return agx_apple9_pack_vir_instruction(&ins, packed, NULL);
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
      .op = AGX_APPLE9_VIR_LOCAL_STORE,
      .dst = a9_dst_none(),
      .immediate = root,
      .srcs = {
         retain_data ? a9_gpr(data) : a9_kill(a9_gpr(data)),
         (indexed && !release_index) ? a9_gpr(index) : a9_kill(a9_gpr(index)),
      },
      .u = {
         .mem = {
            .offset = (int16_t)offset_B,
            .bits = bits,
            .local_index_kind = index_kind,
         },
      },
      .nr_srcs = indexed ? 2u : 1u,
   };
   return agx_apple9_pack_vir_instruction(&ins, packed, NULL);
}

bool
agx_apple9_pack_mov_imm(unsigned dst, unsigned value,
                        struct agx_apple9_packed_instruction *packed)
{
   if (dst >= 16 || value > 0x7f)
      return false;
   struct agx_apple9_vir_instr ins = {
      .op = AGX_APPLE9_VIR_IMM,
      .dst = a9_dst_gpr(dst, 1),
      .immediate = value,
   };
   return agx_apple9_pack_vir_instruction(&ins, packed, NULL);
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
   const bool keep_index =
      no_index || index_kind == AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR;
   const unsigned idx_reg = no_index ? 0 : index;
   struct agx_apple9_vir_instr ins = {
      .op = AGX_APPLE9_VIR_DEVICE_LOAD,
      .dst = a9_dst_gpr(dst, gprs),
      .immediate = binding,
      .srcs = {keep_index ? a9_gpr(idx_reg) : a9_kill(a9_gpr(idx_reg))},
      .u = {
         .mem = {
            .bits = bits,
            .components = comps,
            .index_shift =
               u16_vec ? (comps == 4 ? 3u : 2u)
                       : util_logbase2(bits / 8) +
                            (comps == 1 ? 0u : comps == 2 ? 1u : 2u),
            .device_load_flags = flags,
            .device_load_index_kind =
               no_index ? AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR : index_kind,
         },
      },
      .nr_srcs = 1,
      .producer_scoreboard_slot = producer_slot,
      .scoreboard_slot = incoming_slot,
   };
   if (!agx_apple9_pack_vir_instruction(&ins, packed, NULL))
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
   struct a9_src ext_srcs[5] = {0};
   struct agx_apple9_vir_instr ins = {
      .op = AGX_APPLE9_VIR_DEVICE_STORE,
      .dst = a9_dst_none(),
      .immediate = binding,
      .u = {
         .mem = {
            .bits = bits,
            .components = comps,
            .index_shift =
               u16_vec ? (comps == 4 ? 3u : 2u)
                       : util_logbase2(bits / 8) +
                            (comps == 1 ? 0u : comps == 2 ? 1u : 2u),
         },
      },
      .nr_srcs = gprs + 1,
      .ext_srcs = (gprs + 1 > A9_INLINE_SRCS) ? ext_srcs : NULL,
      .scoreboard_slot = scoreboard_slot,
   };
   for (unsigned c = 0; c < gprs; ++c)
      *a9_src_ptr(&ins, c) = a9_kill(a9_gpr(data + c));
   *a9_src_ptr(&ins, gprs) =
      release_index ? a9_kill(a9_gpr(index)) : a9_gpr(index);
   return agx_apple9_pack_vir_instruction(&ins, packed, NULL);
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
      .dst = discard_result ? a9_dst_none() : a9_dst_gpr(0, 1),
      .immediate = binding,
      .u = {
         .mem = {
            .bits = 32,
            .components = comps,
            .atomic_op = op,
            .atomic_discard = discard_result,
         },
      },
      .nr_srcs = comps + 1,
      .producer_scoreboard_slot =
         discard_result ? AGX_APPLE9_SCOREBOARD_SLOT_NONE
                        : AGX_APPLE9_SCOREBOARD_SLOT_6,
      .scoreboard_slot = input_dependency,
   };
   for (unsigned c = 0; c < comps; ++c)
      ins.srcs[c] = a9_gpr(data + c);
   ins.srcs[comps] = a9_gpr(index);
   return agx_apple9_pack_vir_instruction(&ins, packed, NULL);
}

bool
a9_test_expand_and_pack(const struct agx_apple9_vir_instr *ins,
                        uint8_t *out_bytes, unsigned max_bytes,
                        unsigned *out_len, unsigned *out_instrs,
                        const char **reason)
{
   if (reason)
      *reason = NULL;
   if (!ins || !out_bytes || !out_len)
      return false;

   /* Validate the original pseudo's dependency contract before expansion can
    * clear scoreboard fields on emitted sub-instructions (e.g. GET_SR_ZEXT16). */
   const enum agx_apple9_dependency_layout layout =
      agx_apple9_instr_dependency_layout(ins);
   if (ins->scoreboard_slot > AGX_APPLE9_SCOREBOARD_SLOT_6 ||
       (layout == AGX_APPLE9_DEPENDENCY_NONE &&
        ins->scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE)) {
      if (reason)
         *reason =
            "Apple9 instruction dependency does not fit its encoding layout";
      return false;
   }
   if (ins->producer_scoreboard_slot != AGX_APPLE9_SCOREBOARD_SLOT_NONE &&
       !(ins->op == AGX_APPLE9_VIR_GET_SR && ins->u.sr.zext16 &&
         ins->producer_scoreboard_slot <= AGX_APPLE9_SCOREBOARD_SLOT_6)) {
      if (reason)
         *reason =
            "Apple9 expandable pseudo does not accept a producer scoreboard slot";
      return false;
   }

   struct agx_apple9_vir_program p;
   agx_apple9_vir_init(&p);

   struct agx_apple9_vir_instr *slot = agx_apple9_vir_append_instruction(&p);
   if (!slot || !agx_apple9_vir_copy_instr(slot, ins)) {
      agx_apple9_vir_finish(&p);
      return false;
   }

   bool ok = agx_apple9_expand_pseudos(&p, reason);
   unsigned total = 0, count = 0;
   if (ok) {
      agx_apple9_foreach_instr_global(&p, _b, emitted) {
         struct agx_apple9_packed_instruction packed = {0};
         if (!agx_apple9_pack_vir_instruction(emitted, &packed, reason)) {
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
