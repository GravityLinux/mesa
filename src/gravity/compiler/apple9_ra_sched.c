/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "apple9_ra_sched.h"
#include "apple9_ra_spill.h"
#include "agx_compile.h"

#include <assert.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include "util/bitset.h"
#include "util/dag.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

static inline bool
is_valid_gpr(const struct agx_apple9_vir_program *p,
             const BITSET_WORD *pub_defs, uint32_t v)
{
   return v != AGX_APPLE9_VREG_INVALID && v < p->value_count &&
          !(pub_defs && BITSET_TEST(pub_defs, v));
}

#define instr_src_count apple9_ra_instr_src_count
#define instr_src_val   apple9_ra_instr_src_val

static inline bool
push_u32(struct util_dynarray *buf, uint32_t v)
{
   uint32_t *slot = util_dynarray_grow(buf, uint32_t, 1);
   if (unlikely(!slot))
      return false;
   *slot = v;
   return true;
}

static inline bool
is_tex_publication_tuple(const struct agx_apple9_vir_instr *ins)
{
   if (ins->op != AGX_APPLE9_VIR_PUBLICATION_TUPLE)
      return false;
   const struct agx_apple9_pub_layout_info *linfo =
      agx_apple9_pub_layout_info(ins->u.pub.layout);
   return linfo && linfo->is_tex;
}

static inline unsigned
pub_tuple_words(const struct agx_apple9_vir_instr *pub)
{
   const struct agx_apple9_pub_layout_info *linfo =
      agx_apple9_pub_layout_info(pub->u.pub.layout);
   return ALIGN_NPOT(MAX2((unsigned)pub->dst.comps, 1u),
                     linfo ? linfo->align : 1u);
}

static void
apple9_ra_schedule_resources(const struct agx_apple9_vir_instr *ins,
                             uint32_t *reads, uint32_t *writes)
{
   /* Every lane operation observes active execution/coverage state. */
   *reads = APPLE9_RA_SCHED_STATE;
   *writes = 0;

   if (ins->op == AGX_APPLE9_VIR_SWAP ||
       ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT ||
       agx_apple9_instr_requires_prior_completion(ins)) {
      *reads = *writes = APPLE9_RA_SCHED_ALL;
      return;
   }
   if (agx_apple9_instr_is_pure_alu(ins) ||
       ins->op == AGX_APPLE9_VIR_MOV || ins->op == AGX_APPLE9_VIR_COLLECT ||
       ins->op == AGX_APPLE9_VIR_SPLIT || ins->op == AGX_APPLE9_VIR_PHI ||
       ins->op == AGX_APPLE9_VIR_ENTRY_REG)
      return;
   if (a9_dst_is_pub(ins->dst)) {
      *reads |= APPLE9_RA_SCHED_PUBLICATION;
      *writes |= APPLE9_RA_SCHED_PUBLICATION;
      return;
   }

   uint32_t mem = 0;
   bool write_mem = true;
   switch (ins->op) {
   case AGX_APPLE9_VIR_GET_SR:
   case AGX_APPLE9_VIR_DERIVATIVE:
   case AGX_APPLE9_VIR_MMA:
   case AGX_APPLE9_VIR_SUBGROUP_REDUCE:
   case AGX_APPLE9_VIR_SUBGROUP_BALLOT:
   case AGX_APPLE9_VIR_SUBGROUP_SHUFFLE:
   case AGX_APPLE9_VIR_SUBGROUP_ROTATE:
   case AGX_APPLE9_VIR_INTERPOLATION_POSITION:
   case AGX_APPLE9_VIR_ITER:
   case AGX_APPLE9_VIR_ITER_FLAT:
   case AGX_APPLE9_VIR_FMUL_PROJECT:
   case AGX_APPLE9_VIR_CUBE:
      return;
   case AGX_APPLE9_VIR_MESH_CONTROL:
   case AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR:
   case AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL:
      mem = APPLE9_RA_SCHED_MEMORY | APPLE9_RA_SCHED_MESH;
      break;
   case AGX_APPLE9_VIR_VARY_STORE:
   case AGX_APPLE9_VIR_OBJECT_GRID_EXPORT:
      mem = APPLE9_RA_SCHED_PUBLICATION;
      break;
   case AGX_APPLE9_VIR_DEVICE_LOAD:
      mem = APPLE9_RA_SCHED_MEM_DEVICE;
      write_mem = ins->memory_volatile;
      break;
   case AGX_APPLE9_VIR_SHARED_LOAD:
      mem = APPLE9_RA_SCHED_MEM_SHARED;
      write_mem = ins->memory_volatile;
      break;
   case AGX_APPLE9_VIR_PRIVATE_LOAD:
   case AGX_APPLE9_VIR_SPILL_LOAD:
      mem = APPLE9_RA_SCHED_MEM_PRIVATE;
      write_mem = ins->memory_volatile;
      break;
   case AGX_APPLE9_VIR_DEVICE_STORE:
      mem = APPLE9_RA_SCHED_MEM_DEVICE;
      break;
   case AGX_APPLE9_VIR_SHARED_STORE:
   case AGX_APPLE9_VIR_LOCAL_STORE:
   case AGX_APPLE9_VIR_SHARED_ATOMIC:
      mem = APPLE9_RA_SCHED_MEM_SHARED;
      break;
   case AGX_APPLE9_VIR_PRIVATE_STORE:
   case AGX_APPLE9_VIR_SPILL_STORE:
      mem = APPLE9_RA_SCHED_MEM_PRIVATE;
      break;
   case AGX_APPLE9_VIR_DEVICE_ATOMIC: {
      struct agx_apple9_vir_instr *next = agx_apple9_instr_next(ins);
      if (next && next->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
         *reads = *writes = APPLE9_RA_SCHED_ALL;
         return;
      }
      mem = APPLE9_RA_SCHED_MEM_DEVICE;
      break;
   }
   case AGX_APPLE9_VIR_IMAGE_STORE:
   case AGX_APPLE9_VIR_BLOCK_IMAGE_STORE:
      mem = APPLE9_RA_SCHED_MEM_DEVICE | APPLE9_RA_SCHED_PUBLICATION;
      break;
   case AGX_APPLE9_VIR_TEXTURE_SAMPLE:
      /* Independent textures are unordered (pubs allocated post-schedule)
       * while observing device writes; slot-bound or volatile ops serialize. */
      *reads |= APPLE9_RA_SCHED_MEM_DEVICE | APPLE9_RA_SCHED_PUBLICATION;
      if (ins->nr_srcs > 0 && a9_src_is_pub(a9_src_at(ins, 0)))
         *writes |= APPLE9_RA_SCHED_PUBLICATION;
      if (ins->memory_volatile)
         *writes |= APPLE9_RA_SCHED_MEM_DEVICE | APPLE9_RA_SCHED_PUBLICATION;
      return;
   case AGX_APPLE9_VIR_TILE_LOAD:
      mem = APPLE9_RA_SCHED_TILE;
      write_mem = ins->memory_volatile;
      break;
   case AGX_APPLE9_VIR_TILE_STORE:
      mem = APPLE9_RA_SCHED_TILE;
      break;
   case AGX_APPLE9_VIR_PREDICATE_COMPARE:
      mem = APPLE9_RA_SCHED_PREDICATE;
      break;
   case AGX_APPLE9_VIR_PUBLICATION_TUPLE:
      mem = APPLE9_RA_SCHED_PUBLICATION;
      write_mem = !is_tex_publication_tuple(ins);
      break;
   default:
      *reads = *writes = APPLE9_RA_SCHED_ALL;
      return;
   }
   *reads |= mem;
   if (write_mem)
      *writes |= mem;
}

/* Hardware-calibrated Apple9 (G16G / T8132) dependency latencies shared across
 * scheduling and RA policy: main ALU=2, SELECT=3, shift/IMAD/SFU=5, HRCP=6,
 * IMUL_WIDE=7, MMA=18, shared/private/tile=24, device=36, texture=128. */
unsigned
apple9_ra_dependency_delay(const struct agx_apple9_vir_instr *ins)
{
   if (agx_apple9_vir_is_pseudo(ins) && ins->op != AGX_APPLE9_VIR_MOV)
      return 1;

   switch (ins->op) {
   case AGX_APPLE9_VIR_TEXTURE_SAMPLE:
      return 128;
   case AGX_APPLE9_VIR_DEVICE_LOAD:
   case AGX_APPLE9_VIR_DEVICE_ATOMIC:
      return 36;
   case AGX_APPLE9_VIR_PRIVATE_LOAD:
   case AGX_APPLE9_VIR_SHARED_LOAD:
   case AGX_APPLE9_VIR_SHARED_ATOMIC:
   case AGX_APPLE9_VIR_SPILL_LOAD:
   case AGX_APPLE9_VIR_TILE_LOAD:
      return 24;
   case AGX_APPLE9_VIR_MMA:
      return 18;
   case AGX_APPLE9_VIR_IMUL_WIDE:
      return 7;
   case AGX_APPLE9_VIR_HRCP:
   case AGX_APPLE9_VIR_HRCP_F32:
      return 6;
   case AGX_APPLE9_VIR_IMAD:
   case AGX_APPLE9_VIR_ISHL:
   case AGX_APPLE9_VIR_USHR:
   case AGX_APPLE9_VIR_ISHR:
   case AGX_APPLE9_VIR_EXTR:
   case AGX_APPLE9_VIR_FRCP:
   case AGX_APPLE9_VIR_FRSQ:
   case AGX_APPLE9_VIR_FSQRT_FACTOR:
   case AGX_APPLE9_VIR_FSIN_FACTOR:
   case AGX_APPLE9_VIR_FEXP2:
   case AGX_APPLE9_VIR_FLOG2:
   case AGX_APPLE9_VIR_HRSQ:
   case AGX_APPLE9_VIR_HSQRT_FACTOR:
   case AGX_APPLE9_VIR_HEXP2:
   case AGX_APPLE9_VIR_HLOG2:
   case AGX_APPLE9_VIR_CUBE:
   case AGX_APPLE9_VIR_SUBGROUP_REDUCE:
   case AGX_APPLE9_VIR_SUBGROUP_SHUFFLE:
   case AGX_APPLE9_VIR_SUBGROUP_ROTATE:
   case AGX_APPLE9_VIR_SUBGROUP_BALLOT:
   case AGX_APPLE9_VIR_DERIVATIVE:
   case AGX_APPLE9_VIR_PREDICATE_COMPARE:
   case AGX_APPLE9_VIR_GET_SR:
      return 5;
   case AGX_APPLE9_VIR_SELECT:
      return 3;
   default:
      return 2;
   }
}

unsigned
apple9_ra_source_width(const struct agx_apple9_vir_instr *ins, unsigned source)
{
   if ((ins->op == AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL ||
        ins->op == AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR) &&
       source == 0)
      return 2;
   if ((ins->op == AGX_APPLE9_VIR_DEVICE_STORE ||
        ins->op == AGX_APPLE9_VIR_SHARED_STORE ||
        ins->op == AGX_APPLE9_VIR_PRIVATE_STORE) &&
       source == 0)
      return agx_apple9_mem_data_gprs(ins);
   if ((ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC ||
        ins->op == AGX_APPLE9_VIR_SHARED_ATOMIC) &&
       source == 0)
      return MAX2((unsigned)ins->u.mem.components, 1u);
   if (agx_apple9_device_store_is_indirect(ins) &&
       source == agx_apple9_mem_data_gprs(ins) + 1)
      return 2;
   if (agx_apple9_device_atomic_is_indirect(ins) &&
       source == MAX2((unsigned)ins->u.mem.components, 1u) + 1)
      return 2;
   if ((agx_apple9_device_load_is_indirect(ins) && source == 1) ||
       (agx_apple9_device_load_is_pointer(ins) && source == 0))
      return 2;
   if (ins->op == AGX_APPLE9_VIR_MMA)
      return agx_apple9_mma_source_width(ins, source);
   if (ins->op == AGX_APPLE9_VIR_IMAGE_STORE &&
       source == agx_apple9_image_store_pub_count(ins))
      return 2;
   return 1;
}

struct apple9_ra_operand_group
apple9_ra_source_group(const struct agx_apple9_vir_instr *ins, unsigned source)
{
   return (struct apple9_ra_operand_group){
      .width = (uint8_t)apple9_ra_source_width(ins, source),
      .clobber = agx_apple9_instr_clobbers_src(ins, source),
      .reuse_killed = false,
   };
}

struct apple9_ra_operand_group
apple9_ra_dest_group(const struct agx_apple9_vir_instr *ins)
{
   unsigned comps = ins->dst.comps ? ins->dst.comps : 1u;
   struct apple9_ra_operand_group g = { .width = (uint8_t)comps };
   if (agx_apple9_vir_is_pseudo(ins)) {
      g.reuse_killed = (comps == 1);
      return g;
   }

   bool multi_comp_reuse =
      comps == 1 ||
      agx_apple9_vir_opcode_has_prop((enum agx_apple9_vir_opcode)ins->op,
                                     AGX_APPLE9_VIR_PROP_REUSE_KILLED_MULTI);
   g.reuse_killed =
      multi_comp_reuse &&
      (!agx_apple9_instr_is_async_producer(ins) ||
       (agx_apple9_instr_reads_sources_at_issue(ins) &&
        ins->op != AGX_APPLE9_VIR_DEVICE_ATOMIC)) &&
      !agx_apple9_vir_after_logical_end(ins) &&
      ins->op != AGX_APPLE9_VIR_DEVICE_ATOMIC &&
      !agx_apple9_vir_opcode_has_prop(ins->op, AGX_APPLE9_VIR_PROP_SPLIT_RESULT);
   return g;
}

/* -------------------------------------------------------------------------
 * Native VIR intra-block bottom-up MLP / latency / pressure DAG scheduler
 * ------------------------------------------------------------------------- */

struct vir_sched_node {
   struct dag_node dag;
   struct agx_apple9_vir_instr *instr;
   unsigned ready;
   unsigned orig_idx;
};

struct vir_resource_reader {
   struct vir_sched_node *node;
   struct vir_resource_reader *next;
};

struct vir_pressure_delta {
   int32_t all;
   int32_t peak_all;
};

/* Measured G16G in-flight MLP caps: 4 device loads (L2 MSHR sweet spot),
 * 6 textures / 28 publication words (6 scoreboard slots, p0..p31 bank). */
#define APPLE9_DEVICE_LOAD_MLP_CAP 4u
#define APPLE9_TEX_SAMPLE_MLP_CAP  6u
#define APPLE9_TEX_PUB_WORDS_CAP   28u

struct vir_sched_state {
   const struct agx_apple9_vir_program *p;
   struct agx_apple9_vir_instr *const *defs;
   const BITSET_WORD *pub_defs;
   struct dag *dag;
   BITSET_WORD *live;
   bool latency;
   unsigned position;
   int32_t max_all_budget;
   int32_t cur_all;
   unsigned inflight_dev_loads;
   unsigned tex_mlp_cap;
   unsigned inflight_tex_samples;
   unsigned inflight_tex_pub_words;
};

static inline void
a9_dag_add_edge(struct vir_sched_node *a, struct vir_sched_node *b,
                uintptr_t data, bool *ok)
{
   if (unlikely(!*ok) || !a || !b)
      return;
   assert(a != b && "no self-dependencies");
   util_dynarray_foreach(&a->dag.edges, struct dag_edge, edge) {
      if (edge->child == &b->dag) {
         edge->data = MAX2(edge->data, data);
         return;
      }
   }
   struct dag_edge *slot = util_dynarray_grow(&a->dag.edges, struct dag_edge, 1);
   if (unlikely(!slot)) {
      *ok = false;
      return;
   }
   list_delinit(&b->dag.link);
   slot->child = &b->dag;
   slot->data = data;
   b->dag.parent_count++;
}

static inline bool
is_pinned_entry(const struct agx_apple9_vir_instr *ins)
{
   switch (ins->op) {
   case AGX_APPLE9_VIR_PHI:
   case AGX_APPLE9_VIR_ENTRY_REG:
   case AGX_APPLE9_VIR_EXEC_MASK_ELSE:
   case AGX_APPLE9_VIR_EXEC_MASK_POP:
   case AGX_APPLE9_VIR_LOOP_MASK_PUSH:
   case AGX_APPLE9_VIR_LOOP_MASK_POP:
      return !ins->local_control;
   default:
      return false;
   }
}

static struct vir_pressure_delta
calc_pressure_delta(const struct agx_apple9_vir_program *p,
                    struct agx_apple9_vir_instr *const *defs,
                    const BITSET_WORD *pub_defs,
                    const struct agx_apple9_vir_instr *ins,
                    const BITSET_WORD *live)
{
   struct vir_pressure_delta d = {0, 0};
   if (ins->op == AGX_APPLE9_VIR_PHI ||
       ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
      return d;

   int32_t dest_dead = 0;
   if (a9_dst_is_ssa(ins->dst)) {
      for (unsigned c = 0; c < ins->dst.comps; ++c) {
         uint32_t v = ins->dst.value + c;
         if (!is_valid_gpr(p, pub_defs, v))
            continue;
         if (BITSET_TEST(live, v))
            d.all--;
         else
            dest_dead++;
      }
   }

   int32_t src_new = 0;
   const bool is_split = (ins->op == AGX_APPLE9_VIR_SPLIT);
   const unsigned cnt = instr_src_count(p, defs, ins);
   for (unsigned s = 0; s < cnt; ++s) {
      uint32_t v = instr_src_val(ins, s);
      if (!is_valid_gpr(p, pub_defs, v) || BITSET_TEST(live, v))
         continue;
      if (!is_split) {
         bool dupe = false;
         for (unsigned prev = 0; prev < s; ++prev)
            dupe |= (agx_apple9_vir_src(ins, prev) == v);
         if (dupe)
            continue;
      }
      d.all++;
      src_new++;
   }

   /* Simultaneous interference at issue: live_after + dest_dead + src_new
    * (matches apple9_ra_calc_gpr_demand()). */
   d.peak_all = is_split ? MAX2(0, d.all) : (dest_dead + src_new);
   return d;
}

static struct dag *
create_vir_dag(const struct agx_apple9_vir_program *p,
               struct agx_apple9_vir_instr *const *defs,
               struct agx_apple9_vir_instr *first_body,
               struct agx_apple9_vir_instr *first_tail, void *memctx,
               struct vir_sched_node **last_write,
               struct util_dynarray *orig_order, bool serialize_tex_pubs)
{
   struct dag *dag = rzalloc(memctx, struct dag);
   if (!dag)
      return NULL;
   list_inithead(&dag->heads);

   struct vir_sched_node *preload = NULL;
   struct vir_sched_node *resource_writer[32] = {0};
   struct vir_resource_reader *resource_readers[32] = {0};
   bool ok = true;

   for (struct agx_apple9_vir_instr *I = first_body; I && I != first_tail;
        I = agx_apple9_instr_next(I)) {
      struct vir_sched_node *node = rzalloc(memctx, struct vir_sched_node);
      struct vir_sched_node **slot =
         node ? util_dynarray_grow(orig_order, struct vir_sched_node *, 1) : NULL;
      if (unlikely(!slot)) {
         ok = false;
         break;
      }
      node->instr = I;
      dag_init_node(dag, &node->dag);
      *slot = node;

      /* True SSA RAW dependencies (data = 1). */
      const unsigned cnt = instr_src_count(p, defs, I);
      for (unsigned s = 0; s < cnt; ++s) {
         uint32_t v = instr_src_val(I, s);
         if (v < p->value_count)
            a9_dag_add_edge(node, last_write[v], 1, &ok);
      }

      if (a9_dst_is_ssa(I->dst)) {
         for (unsigned c = 0; c < I->dst.comps && I->dst.value + c < p->value_count; ++c)
            last_write[I->dst.value + c] = node;
      }

      a9_dag_add_edge(node, preload, 0, &ok);
      if (is_pinned_entry(I))
         preload = node;

      /* Implicit hardware resource order edges (data = 0). */
      uint32_t reads = 0, writes = 0;
      apple9_ra_schedule_resources(I, &reads, &writes);
      if (serialize_tex_pubs &&
          (I->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE || is_tex_publication_tuple(I)))
         writes |= APPLE9_RA_SCHED_PUBLICATION;
      u_foreach_bit(r, reads | writes) {
         a9_dag_add_edge(node, resource_writer[r], 0, &ok);
         if (writes & BITFIELD_BIT(r)) {
            for (struct vir_resource_reader *rr = resource_readers[r]; rr; rr = rr->next)
               a9_dag_add_edge(node, rr->node, 0, &ok);
            resource_readers[r] = NULL;
            resource_writer[r] = node;
         } else {
            struct vir_resource_reader *rr = rzalloc(memctx, struct vir_resource_reader);
            if (unlikely(!rr)) {
               ok = false;
               break;
            }
            rr->node = node;
            rr->next = resource_readers[r];
            resource_readers[r] = rr;
         }
      }
      if (!ok)
         break;
   }

   for (struct agx_apple9_vir_instr *I = first_body; I && I != first_tail;
        I = agx_apple9_instr_next(I)) {
      if (a9_dst_is_ssa(I->dst)) {
         for (unsigned c = 0; c < I->dst.comps && I->dst.value + c < p->value_count; ++c)
            last_write[I->dst.value + c] = NULL;
      }
   }
   return ok ? dag : NULL;
}

static inline bool
instr_dst_is_live(const struct vir_sched_state *s,
                  const struct agx_apple9_vir_instr *ins)
{
   if (!a9_dst_is_ssa(ins->dst))
      return false;
   for (unsigned c = 0; c < ins->dst.comps && ins->dst.value + c < s->p->value_count; ++c) {
      if (BITSET_TEST(s->live, ins->dst.value + c))
         return true;
   }
   return false;
}

static unsigned
tex_sample_pub_words(const struct agx_apple9_vir_program *p,
                     struct agx_apple9_vir_instr *const *defs,
                     const struct agx_apple9_vir_instr *tex)
{
   if (tex->op != AGX_APPLE9_VIR_TEXTURE_SAMPLE || tex->nr_srcs == 0)
      return 4u;
   uint32_t pub_v = agx_apple9_vir_src(tex, 0);
   if (pub_v < p->value_count && defs[pub_v] &&
       defs[pub_v]->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE)
      return pub_tuple_words(defs[pub_v]);
   return 4u;
}

static void
node_opened_mlp(const struct vir_sched_state *s, const struct vir_sched_node *n,
                unsigned *opened_dev, unsigned *opened_tex,
                unsigned *opened_tex_pubs)
{
   unsigned dev = 0, tex = 0, pubs = 0;
   util_dynarray_foreach(&n->dag.edges, struct dag_edge, edge) {
      if (!edge->data)
         continue;
      const struct agx_apple9_vir_instr *prod =
         ((const struct vir_sched_node *)edge->child)->instr;
      if (prod->op == AGX_APPLE9_VIR_DEVICE_LOAD && !instr_dst_is_live(s, prod))
         dev++;
      else if (prod->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE &&
               !instr_dst_is_live(s, prod)) {
         tex++;
         pubs += tex_sample_pub_words(s->p, s->defs, prod);
      }
   }
   *opened_dev = dev;
   *opened_tex = tex;
   *opened_tex_pubs = pubs;
}

static inline bool
delta_over_budget(const struct vir_sched_state *s, struct vir_pressure_delta d)
{
   return s->max_all_budget < INT32_MAX &&
          ((d.all > 0 && s->cur_all + d.all > s->max_all_budget) ||
           (d.peak_all > 0 && s->cur_all + d.peak_all > s->max_all_budget));
}

static struct vir_sched_node *
choose_vir_instr(struct vir_sched_state *s)
{
   struct vir_sched_node *best = NULL;
   bool best_over_budget = true, best_over_dev_mlp = true, best_over_tex_mlp = true;
   bool best_close_pub = false;
   unsigned best_dependency = 0;
   struct vir_pressure_delta best_delta = {INT32_MAX, INT32_MAX};

   if (s->latency) {
      unsigned earliest = UINT_MAX;
      list_for_each_entry(struct vir_sched_node, n, &s->dag->heads, dag.link)
         earliest = MIN2(earliest, n->ready);
      s->position = MAX2(s->position, earliest);
   }

   /* Track open texture PUBLICATION_TUPLEs waiting in dag->heads so p0..p31
    * never overflows and each texture pairs tightly with its publication. */
   unsigned ready_tex_pub_words = 0;
   list_for_each_entry(struct vir_sched_node, n, &s->dag->heads, dag.link) {
      if (is_tex_publication_tuple(n->instr) &&
          (!s->latency || n->ready <= s->position))
         ready_tex_pub_words += pub_tuple_words(n->instr);
   }

   list_for_each_entry(struct vir_sched_node, n, &s->dag->heads, dag.link) {
      if (s->latency && n->ready > s->position)
         continue;

      struct vir_pressure_delta delta =
         calc_pressure_delta(s->p, s->defs, s->pub_defs, n->instr, s->live);
      bool over_budget = s->latency && delta_over_budget(s, delta);

      unsigned opened_loads = 0, opened_tex = 0, opened_tex_pubs = 0;
      bool over_dev_mlp = false, over_tex_mlp = false;
      if (s->latency) {
         node_opened_mlp(s, n, &opened_loads, &opened_tex, &opened_tex_pubs);
         unsigned closed_loads =
            (n->instr->op == AGX_APPLE9_VIR_DEVICE_LOAD &&
             instr_dst_is_live(s, n->instr)) ? 1u : 0u;
         over_dev_mlp = opened_loads > 0 &&
            s->inflight_dev_loads + opened_loads - closed_loads >
               APPLE9_DEVICE_LOAD_MLP_CAP;

         bool closing_tex = n->instr->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE &&
                            instr_dst_is_live(s, n->instr);
         unsigned closed_tex_pubs =
            closing_tex ? tex_sample_pub_words(s->p, s->defs, n->instr) : 0u;
         over_tex_mlp = opened_tex > 0 &&
            (s->inflight_tex_samples + opened_tex - (closing_tex ? 1u : 0u) >
                s->tex_mlp_cap ||
             s->inflight_tex_pub_words + opened_tex_pubs -
                MIN2(s->inflight_tex_pub_words, closed_tex_pubs) >
                APPLE9_TEX_PUB_WORDS_CAP);
      }

      if (ready_tex_pub_words > 0 &&
          n->instr->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE)
         over_tex_mlp = true;
      bool over_mlp = over_dev_mlp || over_tex_mlp;
      bool best_over_mlp = best_over_dev_mlp || best_over_tex_mlp;

      bool must_close_pub =
         is_tex_publication_tuple(n->instr) &&
         (!s->latency || ready_tex_pub_words >= 12u || (!over_budget && !over_mlp));

      unsigned dependency = 0;
      if (s->latency && !over_budget && !over_mlp) {
         util_dynarray_foreach(&n->dag.edges, struct dag_edge, edge) {
            if (!edge->data)
               continue;
            unsigned delay = apple9_ra_dependency_delay(
               ((struct vir_sched_node *)edge->child)->instr);
            if (delay > 2u)
               dependency = MAX2(dependency, delay - 1u);
         }
      }

      bool better = false;
      if (!best)
         better = true;
      else if (must_close_pub != best_close_pub)
         better = must_close_pub;
      else if (over_budget != best_over_budget)
         better = !over_budget;
      else if (over_mlp != best_over_mlp)
         better = !over_mlp;
      else if (!over_budget && !over_mlp && dependency != best_dependency)
         better = dependency > best_dependency;
      else if (delta.all != best_delta.all)
         better = delta.all < best_delta.all;
      else if (delta.all > 0)
         better = true; /* Depth-first on positive-pressure ties. */

      if (better) {
         best = n;
         best_over_budget = over_budget;
         best_over_dev_mlp = over_dev_mlp;
         best_over_tex_mlp = over_tex_mlp;
         best_close_pub = must_close_pub;
         best_dependency = dependency;
         best_delta = delta;
      }
   }

   /* If all ready nodes exceed the tier budget, pull the earliest non-ready
    * head that fits or strictly closes live registers. */
   if (s->latency && s->max_all_budget < INT32_MAX && best && best_over_budget) {
      struct vir_sched_node *fallback = NULL;
      bool fb_fits = false;
      unsigned fb_ready = UINT_MAX;
      int32_t fb_delta_all = INT32_MAX;

      list_for_each_entry(struct vir_sched_node, n, &s->dag->heads, dag.link) {
         if (n->ready <= s->position)
            continue;
         struct vir_pressure_delta delta =
            calc_pressure_delta(s->p, s->defs, s->pub_defs, n->instr, s->live);
         bool fits = !delta_over_budget(s, delta);
         if (!fits && !(delta.all < 0 && delta.all < best_delta.all))
            continue;
         if (!fallback || (fits != fb_fits && fits) ||
             (fits == fb_fits &&
              (n->ready < fb_ready ||
               (n->ready == fb_ready && delta.all < fb_delta_all)))) {
            fallback = n;
            fb_fits = fits;
            fb_ready = n->ready;
            fb_delta_all = delta.all;
         }
      }
      if (fallback)
         return fallback;
   }

   /* If all ready nodes exceed the in-flight load/texture wave cap, retire
    * the earliest-ready open producer to form clean software-pipelined waves. */
   if (s->latency && best && !best_over_budget &&
       (best_over_dev_mlp || best_over_tex_mlp)) {
      struct vir_sched_node *retire = NULL;
      unsigned ret_ready = UINT_MAX;
      list_for_each_entry(struct vir_sched_node, n, &s->dag->heads, dag.link) {
         if (n->ready <= s->position)
            continue;
         bool match =
            (best_over_dev_mlp && n->instr->op == AGX_APPLE9_VIR_DEVICE_LOAD &&
             instr_dst_is_live(s, n->instr)) ||
            (best_over_tex_mlp && n->instr->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE &&
             instr_dst_is_live(s, n->instr));
         if (!match)
            continue;
         if (delta_over_budget(s, calc_pressure_delta(s->p, s->defs, s->pub_defs,
                                                      n->instr, s->live)))
            continue;
         if (!retire || n->ready < ret_ready) {
            retire = n;
            ret_ready = n->ready;
         }
      }
      if (retire)
         return retire;
   }

   return best;
}

static inline bool
tail_consumes_predicate(const struct agx_apple9_vir_instr *first_tail)
{
   return first_tail &&
          (first_tail->op == AGX_APPLE9_VIR_LOOP_MASK_UPDATE ||
           first_tail->op == AGX_APPLE9_VIR_EXEC_MASK_PUSH ||
           first_tail->op == AGX_APPLE9_VIR_BREAK_MASK_UNWIND);
}

static unsigned
compute_schedule_stalls(struct vir_sched_node *const *nodes, unsigned count,
                        bool reverse, struct vir_sched_node *const *dep_pool,
                        const unsigned *dep_start, bool tail_uses_pred)
{
   for (unsigned i = 0; i < count; ++i)
      nodes[i]->ready = 0;

   unsigned issue = 0, stalls = 0, last_pred_ready = 0;
   for (unsigned k = 0; k < count; ++k) {
      struct vir_sched_node *node = nodes[reverse ? (count - 1 - k) : k];
      unsigned earliest = issue;
      for (unsigned e = dep_start[node->orig_idx];
           e < dep_start[node->orig_idx + 1]; ++e)
         earliest = MAX2(earliest, dep_pool[e]->ready);
      stalls += earliest - issue;
      node->ready = earliest + apple9_ra_dependency_delay(node->instr);
      if (node->instr->op == AGX_APPLE9_VIR_PREDICATE_COMPARE)
         last_pred_ready = node->ready;
      issue = earliest + 1;
   }
   if (tail_uses_pred && last_pred_ready > issue)
      stalls += last_pred_ready - issue;

   for (unsigned i = 0; i < count; ++i)
      nodes[i]->ready = 0;
   return stalls;
}

struct vir_sched_result {
   struct agx_apple9_vir_instr **order; /* bottom-up: [0] is last, [count-1] is first */
   unsigned count;
   int32_t max_all;
   unsigned stalls;
   bool valid;
};

static struct vir_sched_result
run_block_schedule_attempt(const struct agx_apple9_vir_program *p,
                           struct agx_apple9_vir_instr *const *defs,
                           const BITSET_WORD *pub_defs,
                           struct agx_apple9_vir_instr *first_body,
                           struct agx_apple9_vir_instr *first_tail,
                           const uint32_t *live_after_vals, unsigned n_live_after,
                           BITSET_WORD *work_live,
                           bool latency, int32_t max_all_budget,
                           unsigned tex_mlp_cap, bool serialize_tex_pubs,
                           struct vir_sched_node **last_write,
                           void *attempt_ctx, unsigned *orig_stalls_out)
{
   struct vir_sched_result res = {0};
   struct util_dynarray orig_order = UTIL_DYNARRAY_INIT;
   util_dynarray_init(&orig_order, attempt_ctx);

   struct dag *dag = create_vir_dag(p, defs, first_body, first_tail,
                                    attempt_ctx, last_write, &orig_order,
                                    serialize_tex_pubs);
   if (!dag)
      return res;

   struct vir_sched_node *const *orig = util_dynarray_begin(&orig_order);
   const unsigned count =
      util_dynarray_num_elements(&orig_order, struct vir_sched_node *);
   if (count <= 1)
      return res;

   const bool tail_uses_pred = tail_consumes_predicate(first_tail);
   struct vir_sched_node **dep_pool = NULL;
   unsigned *dep_start = NULL;
   if (latency) {
      unsigned total_edges = 0;
      for (unsigned i = 0; i < count; ++i) {
         orig[i]->orig_idx = i;
         total_edges +=
            util_dynarray_num_elements(&orig[i]->dag.edges, struct dag_edge);
      }
      dep_start = rzalloc_array(attempt_ctx, unsigned, count + 1);
      dep_pool =
         rzalloc_array(attempt_ctx, struct vir_sched_node *, MAX2(total_edges, 1u));
      if (!dep_start || !dep_pool)
         return res;
      unsigned pos = 0;
      for (unsigned i = 0; i < count; ++i) {
         dep_start[i] = pos;
         util_dynarray_foreach(&orig[i]->dag.edges, struct dag_edge, edge) {
            if (edge->child && edge->data)
               dep_pool[pos++] = (struct vir_sched_node *)edge->child;
         }
      }
      dep_start[count] = pos;
      if (orig_stalls_out)
         *orig_stalls_out = compute_schedule_stalls(orig, count, false, dep_pool,
                                                    dep_start, tail_uses_pred);
   }

   struct vir_sched_node **sched_nodes =
      ralloc_array(attempt_ctx, struct vir_sched_node *, count);
   res.order = ralloc_array(attempt_ctx, struct agx_apple9_vir_instr *, count);
   if (!sched_nodes || !res.order)
      return res;

   struct vir_sched_state s = {
      .p = p, .defs = defs, .pub_defs = pub_defs,
      .dag = dag, .live = work_live, .latency = latency,
      .max_all_budget = max_all_budget, .cur_all = (int32_t)n_live_after,
      .tex_mlp_cap = tex_mlp_cap ? tex_mlp_cap : APPLE9_TEX_SAMPLE_MLP_CAP,
   };
   for (unsigned i = 0; i < n_live_after; ++i)
      BITSET_SET(s.live, live_after_vals[i]);

   if (latency) {
      for (unsigned i = 0; i < count; ++i) {
         struct agx_apple9_vir_instr *ins = orig[i]->instr;
         if (!instr_dst_is_live(&s, ins))
            continue;
         if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD)
            s.inflight_dev_loads++;
         else if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
            s.inflight_tex_samples++;
            s.inflight_tex_pub_words += tex_sample_pub_words(p, defs, ins);
         }
      }
      if (tail_uses_pred) {
         list_for_each_entry(struct vir_sched_node, n, &s.dag->heads, dag.link) {
            if (n->instr->op == AGX_APPLE9_VIR_PREDICATE_COMPARE)
               n->ready = MAX2(n->ready, apple9_ra_dependency_delay(n->instr));
         }
      }
   }

   res.max_all = (int32_t)n_live_after;
   unsigned nr = 0;
   while (!list_is_empty(&s.dag->heads)) {
      struct vir_sched_node *node = choose_vir_instr(&s);
      assert(node != NULL);

      struct vir_pressure_delta delta =
         calc_pressure_delta(p, defs, pub_defs, node->instr, s.live);
      res.max_all = MAX2(res.max_all, s.cur_all + delta.peak_all);
      s.cur_all += delta.all;
      res.max_all = MAX2(res.max_all, s.cur_all);

      bool closed_dev = false, closed_tex = false;
      struct agx_apple9_vir_instr *opened_loads[AGX_APPLE9_MAX_VIR_SRCS];
      struct agx_apple9_vir_instr *opened_tex[AGX_APPLE9_MAX_VIR_SRCS];
      unsigned nr_opened_loads = 0, nr_opened_tex = 0;

      if (latency) {
         closed_dev = node->instr->op == AGX_APPLE9_VIR_DEVICE_LOAD &&
                      instr_dst_is_live(&s, node->instr);
         closed_tex = node->instr->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE &&
                      instr_dst_is_live(&s, node->instr);
         s.position = MAX2(s.position, node->ready);
         util_dynarray_foreach(&node->dag.edges, struct dag_edge, edge) {
            struct vir_sched_node *prod = (struct vir_sched_node *)edge->child;
            unsigned raw = edge->data ? apple9_ra_dependency_delay(prod->instr) : 1u;
            /* Keep 2-cycle main-ALU chains adjacent; separate >2c ops. */
            prod->ready = MAX2(prod->ready, s.position + (raw <= 2u ? 1u : raw));
            if (!edge->data || instr_dst_is_live(&s, prod->instr))
               continue;
            if (prod->instr->op == AGX_APPLE9_VIR_DEVICE_LOAD &&
                nr_opened_loads < ARRAY_SIZE(opened_loads))
               opened_loads[nr_opened_loads++] = prod->instr;
            else if (prod->instr->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE &&
                     nr_opened_tex < ARRAY_SIZE(opened_tex))
               opened_tex[nr_opened_tex++] = prod->instr;
         }
         ++s.position;
      }

      dag_prune_head(s.dag, &node->dag);
      sched_nodes[nr] = node;
      res.order[nr++] = node->instr;
      apple9_ra_liveness_step_instr(p, defs, pub_defs, s.live, node->instr,
                                    false, NULL);

      if (latency) {
         if (closed_dev && s.inflight_dev_loads > 0)
            s.inflight_dev_loads--;
         for (unsigned k = 0; k < nr_opened_loads; ++k)
            s.inflight_dev_loads += instr_dst_is_live(&s, opened_loads[k]);
         if (closed_tex && s.inflight_tex_samples > 0) {
            s.inflight_tex_samples--;
            unsigned pw = tex_sample_pub_words(p, defs, node->instr);
            s.inflight_tex_pub_words -= MIN2(s.inflight_tex_pub_words, pw);
         }
         for (unsigned k = 0; k < nr_opened_tex; ++k) {
            if (instr_dst_is_live(&s, opened_tex[k])) {
               s.inflight_tex_samples++;
               s.inflight_tex_pub_words +=
                  tex_sample_pub_words(p, defs, opened_tex[k]);
            }
         }
      }
   }

   assert(nr == count);
   for (unsigned i = 0; i < n_live_after; ++i)
      BITSET_CLEAR(s.live, live_after_vals[i]);
   for (unsigned i = 0; i < count; ++i)
      apple9_ra_flat_bitset_clear_instr_vals(p, defs, s.live, orig[i]->instr);

   res.count = count;
   if (latency)
      res.stalls = compute_schedule_stalls(sched_nodes, count, true, dep_pool,
                                           dep_start, tail_uses_pred);
   res.valid = true;
   return res;
}

static bool
apply_vir_schedule(struct agx_apple9_vir_program *p,
                   struct agx_apple9_block *blk,
                   struct agx_apple9_vir_instr *last_pinned_entry,
                   struct agx_apple9_vir_instr *const *bottom_up_order,
                   unsigned count, struct agx_apple9_vir_instr *const *defs,
                   const BITSET_WORD *pub_defs,
                   struct apple9_ra_liveness_info *liveness,
                   BITSET_WORD *work_live)
{
   if (count <= 1)
      return false;

   struct agx_apple9_vir_instr *slot =
      last_pinned_entry ? agx_apple9_instr_next(last_pinned_entry)
                        : agx_apple9_block_first_instr(blk);
   bool changed = false;
   for (unsigned i = 0; i < count; ++i, slot = agx_apple9_instr_next(slot)) {
      if (slot != bottom_up_order[count - 1 - i]) {
         changed = true;
         break;
      }
   }
   if (!changed)
      return false;

   struct agx_apple9_vir_instr *anchor = last_pinned_entry;
   for (unsigned k = count; k-- > 0;) {
      struct agx_apple9_vir_instr *ins = bottom_up_order[k];
      if (!anchor) {
         if (agx_apple9_block_first_instr(blk) != ins)
            agx_apple9_vir_move_to_block_start(p, ins, blk);
      } else if (agx_apple9_instr_next(anchor) != ins) {
         agx_apple9_vir_move_after(p, ins, anchor);
      }
      anchor = ins;
   }

   /* Refresh this block's kill flags and peak pressure from unchanged live_out. */
   unsigned b = blk->cfg_index, cur = 0;
   U_SPARSE_BITSET_FOREACH_SET(&liveness->live_out[b], v) {
      BITSET_SET(work_live, v);
      cur++;
   }
   unsigned block_peak = cur;
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(blk);
        I; I = agx_apple9_instr_prev(I)) {
      if (I->op == AGX_APPLE9_VIR_PHI) {
         for (unsigned s = 0; s < I->nr_srcs; ++s)
            a9_src_ptr(I, s)->kill = 0;
         continue;
      }
      unsigned cur_after = cur;
      unsigned unlive = apple9_ra_liveness_step_instr(p, defs, pub_defs,
                                                      work_live, I, true, &cur);
      block_peak = MAX3(block_peak, cur_after + unlive, cur);
   }
   apple9_ra_flat_bitset_clear_block_vals(p, defs, work_live,
                                          &liveness->live_out[b], blk);
   blk->peak_live_gprs = block_peak;
   liveness->block_peak_gprs[b] = block_peak;
   return true;
}

/* On shaders with high-pressure blocks (> 46 live GPRs), rematerialize 0-src
 * VIR_IMM constants into external consumer blocks so they do not occupy
 * live-out GPRs across long spans. */
static bool
apple9_ra_remat_cross_block(struct agx_apple9_vir_program *p,
                            const struct apple9_ra_liveness_info *liveness)
{
   const unsigned vcount = p->value_count, nblks = liveness->num_cfg_blocks;
   if (vcount == 0 || nblks <= 1)
      return false;

   bool any_high = false;
   for (unsigned b = 0; b < nblks && !any_high; ++b)
      any_high = liveness->block_peak_gprs[b] > 46;
   if (!any_high)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   if (!mem_ctx)
      return false;

   unsigned *blk_loop_depth = rzalloc_array(mem_ctx, unsigned, nblks);
   struct agx_apple9_vir_instr **cand =
      rzalloc_array(mem_ctx, struct agx_apple9_vir_instr *, vcount);
   struct agx_apple9_block **def_blk =
      rzalloc_array(mem_ctx, struct agx_apple9_block *, vcount);
   BITSET_WORD *has_in_blk_use = BITSET_RZALLOC(mem_ctx, vcount);
   BITSET_WORD *cloned_any = BITSET_RZALLOC(mem_ctx, vcount);
   uint32_t *clone_stamp = rzalloc_array(mem_ctx, uint32_t, vcount);
   uint32_t *clone_val = rzalloc_array(mem_ctx, uint32_t, vcount);
   if (!blk_loop_depth || !cand || !def_blk || !has_in_blk_use ||
       !cloned_any || !clone_stamp || !clone_val) {
      ralloc_free(mem_ctx);
      return false;
   }

   /* Pass 1: Compute loop depths and find live-out 0-src VIR_IMM candidates. */
   agx_apple9_foreach_block(p, blk) {
      if (!blk->cfg_active)
         continue;
      const unsigned b = blk->cfg_index;
      for (unsigned si = 0; si < 2; ++si) {
         struct agx_apple9_block *succ = blk->cfg_succs[si];
         if (succ && succ->cfg_active && succ->cfg_index <= b) {
            for (unsigned lb = succ->cfg_index; lb <= b; ++lb)
               blk_loop_depth[lb]++;
         }
      }
      const bool high_blk = liveness->block_peak_gprs[b] > 46;
      agx_apple9_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_APPLE9_VIR_IMM && !I->local_control &&
             agx_apple9_vir_nr_srcs(I) == 0 && a9_dst_is_ssa(I->dst) &&
             I->dst.comps == 1 && I->dst.value < vcount &&
             !agx_apple9_vir_publishes(I) &&
             u_sparse_bitset_test(&liveness->live_out[b], I->dst.value) &&
             (high_blk || I->immediate <= 0x7fu)) {
            cand[I->dst.value] = I;
            def_blk[I->dst.value] = blk;
         }
      }
   }

   /* Filter out disqualified users and record same-block uses. */
   agx_apple9_foreach_block(p, blk) {
      const bool active = blk->cfg_active;
      agx_apple9_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
            continue;
         bool bad_user = !active || I->op == AGX_APPLE9_VIR_PHI ||
                         I->op == AGX_APPLE9_VIR_SPLIT ||
                         I->op == AGX_APPLE9_VIR_ABI_RETURN ||
                         is_pinned_entry(I);
         for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
            uint32_t v = agx_apple9_vir_src(I, s);
            if (v >= vcount || !cand[v])
               continue;
            if (bad_user) {
               cand[v] = NULL;
            } else if (def_blk[v] == blk) {
               BITSET_SET(has_in_blk_use, v);
            } else if (cand[v]->immediate > 0x7fu &&
                       blk_loop_depth[blk->cfg_index] >
                          blk_loop_depth[def_blk[v]->cfg_index]) {
               cand[v] = NULL;
            }
         }
      }
   }

   /* Pass 2: Clone each surviving VIR_IMM once per external consumer block
    * immediately before its first use in that block. */
   bool any_changed = false;
   uint32_t stamp = 0;
   agx_apple9_foreach_block(p, ub) {
      if (!ub->cfg_active)
         continue;
      stamp++;
      agx_apple9_foreach_instr_in_block(ub, I) {
         if (I->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT ||
             I->op == AGX_APPLE9_VIR_PHI)
            continue;
         for (unsigned s = 0; s < agx_apple9_vir_nr_srcs(I); ++s) {
            struct a9_src *sp = a9_src_ptr(I, s);
            if (!a9_src_is_ssa(*sp) || sp->value >= vcount)
               continue;
            uint32_t v = sp->value;
            if (!cand[v] || def_blk[v] == ub)
               continue;
            if (clone_stamp[v] != stamp) {
               struct agx_apple9_vir_instr *orig = cand[v];
               uint32_t new_v = AGX_APPLE9_VREG_INVALID;
               struct agx_apple9_block *saved_blk = p->current_block;
               p->current_block = ub;
               bool ok = apple9_ra_vir_grow_values(p, NULL, 1, &new_v) &&
                         agx_apple9_vir_emit_side_effect(p, orig->op, NULL, 0,
                                                         orig->immediate);
               p->current_block = saved_blk;
               if (!ok) {
                  BITSET_SET(has_in_blk_use, v);
                  cand[v] = NULL;
                  continue;
               }
               struct agx_apple9_vir_instr *copy = agx_apple9_block_last_instr(ub);
               if (!agx_apple9_vir_copy_instr(copy, orig)) {
                  agx_apple9_vir_remove(p, copy);
                  BITSET_SET(has_in_blk_use, v);
                  cand[v] = NULL;
                  continue;
               }
               copy->dst = a9_dst_ssa(new_v, 1);
               agx_apple9_vir_move_before(p, copy, I);
               clone_stamp[v] = stamp;
               clone_val[v] = new_v;
               BITSET_SET(cloned_any, v);
               any_changed = true;
            }
            sp->value = clone_val[v];
         }
      }
   }

   struct util_dynarray to_remove;
   util_dynarray_init(&to_remove, mem_ctx);
   for (unsigned v = 0; v < vcount; ++v) {
      if (cand[v] && BITSET_TEST(cloned_any, v) && !BITSET_TEST(has_in_blk_use, v)) {
         struct agx_apple9_vir_instr **slot =
            util_dynarray_grow(&to_remove, struct agx_apple9_vir_instr *, 1);
         if (slot)
            *slot = cand[v];
      }
   }
   unsigned remove_count =
      util_dynarray_num_elements(&to_remove, struct agx_apple9_vir_instr *);
   if (remove_count > 0)
      agx_apple9_vir_remove_many(p, util_dynarray_begin(&to_remove), remove_count);
   ralloc_free(mem_ctx);
   return any_changed;
}

static bool
collect_live_after_body(const struct agx_apple9_vir_program *p,
                        struct agx_apple9_vir_instr *const *defs,
                        const BITSET_WORD *pub_defs,
                        struct u_sparse_bitset *live_out,
                        struct agx_apple9_block *blk,
                        struct agx_apple9_vir_instr *first_tail,
                        BITSET_WORD *work_live,
                        struct util_dynarray *live_after_vals)
{
   U_SPARSE_BITSET_FOREACH_SET(live_out, v)
      BITSET_SET(work_live, v);
   if (first_tail) {
      for (struct agx_apple9_vir_instr *T = agx_apple9_block_last_instr(blk);
           T; T = agx_apple9_instr_prev(T)) {
         apple9_ra_liveness_step_instr(p, defs, pub_defs, work_live, T, false, NULL);
         if (T == first_tail)
            break;
      }
   }

   /* Harvest every surviving bit once while clearing work_live back to 0. */
   U_SPARSE_BITSET_FOREACH_SET(live_out, v) {
      if (BITSET_TEST(work_live, v)) {
         BITSET_CLEAR(work_live, v);
         if (unlikely(!push_u32(live_after_vals, v)))
            return false;
      }
   }
   for (struct agx_apple9_vir_instr *T = first_tail; T; T = agx_apple9_instr_next(T)) {
      const unsigned cnt = instr_src_count(p, defs, T);
      for (unsigned s = 0; s < cnt; ++s) {
         uint32_t v = instr_src_val(T, s);
         if (v < p->value_count && BITSET_TEST(work_live, v)) {
            BITSET_CLEAR(work_live, v);
            if (unlikely(!push_u32(live_after_vals, v)))
               return false;
         }
      }
   }
   return true;
}

static inline unsigned
occ_threads(int32_t gprs)
{
   unsigned g = MIN2(MAX2((unsigned)MAX2(gprs, 1), 1u), (unsigned)AGX_APPLE9_GPR_COUNT);
   return agx_occupancy_for_register_count(2u * g).max_threads;
}

bool
apple9_ra_pressure_schedule_opts(struct agx_apple9_vir_program *p,
                                 struct apple9_ra_sched_options *opts)
{
   if (!p)
      return false;

   struct apple9_ra_sched_options default_opts = { .latency = true };
   struct apple9_ra_sched_options *cfg = opts ? opts : &default_opts;

   struct apple9_ra_liveness_info liveness;
   if (!apple9_ra_liveness(p, &liveness))
      return false;

   if (liveness.num_cfg_blocks == 0) {
      if (cfg->liveness_out)
         *cfg->liveness_out = liveness;
      else
         apple9_ra_liveness_finish(&liveness);
      return true;
   }

   if (apple9_ra_remat_cross_block(p, &liveness)) {
      apple9_ra_liveness_finish(&liveness);
      if (!apple9_ra_liveness(p, &liveness))
         return false;
   }

   void *mem_ctx = ralloc_context(NULL);
   if (!mem_ctx) {
      apple9_ra_liveness_finish(&liveness);
      return false;
   }

   const size_t live_words = BITSET_WORDS(MAX2(p->value_count, 1u));
   struct agx_apple9_vir_instr **defs = NULL;
   BITSET_WORD *pub_defs = NULL;
   struct vir_sched_node **last_write =
      rzalloc_array(mem_ctx, struct vir_sched_node *, MAX2(p->value_count, 1u));
   BITSET_WORD *work_live = rzalloc_array(mem_ctx, BITSET_WORD, live_words);
   if (!apple9_ra_build_defs_and_pub_mask(p, mem_ctx, &defs, &pub_defs) ||
       !last_write || !work_live)
      goto fail;

   bool any_reordered = false;
   const bool shader_spills = liveness.peak_live_gprs > 90u;
   const int32_t spill_cap = shader_spills ? 80 : 84;
   const int32_t flat_cap = shader_spills ? 80 : 88;

   agx_apple9_foreach_block(p, blk) {
      if (!blk->cfg_active)
         continue;

      /* Partition block into [entry | body | tail]. */
      struct agx_apple9_vir_instr *last_entry = NULL;
      struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(blk);
      while (I && is_pinned_entry(I)) {
         last_entry = I;
         I = agx_apple9_instr_next(I);
      }
      struct agx_apple9_vir_instr *first_body = I;
      if (!first_body)
         continue;

      struct agx_apple9_vir_instr *first_tail = NULL;
      for (struct agx_apple9_vir_instr *T = agx_apple9_block_last_instr(blk);
           T && agx_apple9_vir_after_logical_end(T); T = agx_apple9_instr_prev(T)) {
         first_tail = T;
         if (T == first_body)
            break;
      }

      unsigned body_count = 0, blk_tex = 0, blk_dev = 0;
      for (I = first_body; I && I != first_tail; I = agx_apple9_instr_next(I)) {
         body_count++;
         blk_tex += (I->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE);
         blk_dev += (I->op == AGX_APPLE9_VIR_DEVICE_LOAD);
      }
      if (body_count <= 1)
         continue;

      void *blk_ctx = ralloc_context(mem_ctx);
      if (!blk_ctx)
         goto fail;

      struct util_dynarray live_after_arr;
      util_dynarray_init(&live_after_arr, blk_ctx);
      if (!collect_live_after_body(p, defs, pub_defs,
                                   &liveness.live_out[blk->cfg_index], blk,
                                   first_tail, work_live, &live_after_arr))
         goto fail;
      const uint32_t *live_vals = util_dynarray_begin(&live_after_arr);
      const unsigned n_live = util_dynarray_num_elements(&live_after_arr, uint32_t);

      /* Measure original peak pressure across the schedulable body. */
      for (unsigned i = 0; i < n_live; ++i)
         BITSET_SET(work_live, live_vals[i]);
      int32_t cur_all = (int32_t)n_live, orig_all = (int32_t)n_live;
      struct agx_apple9_vir_instr *last_body =
         first_tail ? agx_apple9_instr_prev(first_tail)
                    : agx_apple9_block_last_instr(blk);
      for (struct agx_apple9_vir_instr *B = last_body; B; B = agx_apple9_instr_prev(B)) {
         struct vir_pressure_delta delta =
            calc_pressure_delta(p, defs, pub_defs, B, work_live);
         orig_all = MAX2(orig_all, cur_all + delta.peak_all);
         cur_all += delta.all;
         orig_all = MAX2(orig_all, cur_all);
         apple9_ra_liveness_step_instr(p, defs, pub_defs, work_live, B, false, NULL);
         if (B == first_body)
            break;
      }
      for (unsigned i = 0; i < n_live; ++i)
         BITSET_CLEAR(work_live, live_vals[i]);
      for (struct agx_apple9_vir_instr *B = first_body; B && B != first_tail;
           B = agx_apple9_instr_next(B))
         apple9_ra_flat_bitset_clear_instr_vals(p, defs, work_live, B);

      /* Pressure compression pass (always in pressure-only mode; when
       * orig_all > 18 in latency mode to find best achievable tier). */
      struct vir_sched_result pres = {0};
      bool have_pres = false;
      int32_t min_all = orig_all;
      if (!cfg->latency || orig_all > 18) {
         pres = run_block_schedule_attempt(
            p, defs, pub_defs, first_body, first_tail, live_vals, n_live,
            work_live, false, INT32_MAX, 0, orig_all <= 84, last_write,
            blk_ctx, NULL);
         if (pres.valid && pres.max_all < orig_all &&
             (!cfg->latency || occ_threads(pres.max_all) > occ_threads(orig_all) ||
              orig_all > 84 || (orig_all > 60 && pres.max_all <= 60))) {
            have_pres = true;
            min_all = pres.max_all;
         }
      }

      /* In pressure-only mode or on near-spill blocks (>80 GPRs), commit
       * pressure compression directly without risking latency-hiding spills. */
      if (!cfg->latency || min_all > 80) {
         if (have_pres)
            any_reordered |= apply_vir_schedule(p, blk, last_entry, pres.order,
                                                pres.count, defs, pub_defs,
                                                &liveness, work_live);
         ralloc_free(blk_ctx);
         continue;
      }

      /* Compute tier-aware latency budget with MLP slack for multi-tex /
       * multi-dev-load blocks so independent loads/textures form 4..6-wide waves. */
      unsigned clamped = MIN2(MAX2((unsigned)MAX2(min_all, 6), 6u),
                              (unsigned)AGX_APPLE9_GPR_COUNT);
      unsigned tier_gprs =
         MIN2(agx_occupancy_for_register_count(2u * clamped).max_registers / 2u,
              (unsigned)AGX_APPLE9_GPR_COUNT);
      int32_t safe_tier =
         tier_gprs <= 44u ? (int32_t)(tier_gprs - 2u)
         : (min_all <= 60 && !blk_tex && !blk_dev) ? 60
         : (blk_tex >= 4 ? spill_cap : flat_cap);
      int32_t max_slack = tier_gprs > 44u ? (min_all <= 60 ? 12 : 16) : 8;
      int32_t lat_limit = min_all < safe_tier ? MIN2(safe_tier, min_all + max_slack)
                                              : min_all;
      bool crossed_tier = false;
      if (blk_tex >= 4u && min_all >= 19 && min_all < spill_cap) {
         int32_t tex_lim = MIN2(spill_cap, min_all + (min_all <= 24 ? 8 : 12));
         if (tex_lim > lat_limit) {
            lat_limit = tex_lim;
            crossed_tier = true;
         }
      }
      if (blk_dev >= 4u && min_all >= 25 && min_all <= 44) {
         int32_t dev_lim = MIN2(spill_cap, min_all + 4);
         if (dev_lim > lat_limit) {
            lat_limit = dev_lim;
            crossed_tier = true;
         }
      }

      unsigned orig_stalls = 0;
      void *lat_ctx = ralloc_context(blk_ctx);
      struct vir_sched_result lat = lat_ctx
         ? run_block_schedule_attempt(p, defs, pub_defs, first_body, first_tail,
                                      live_vals, n_live, work_live, true,
                                      lat_limit, APPLE9_TEX_SAMPLE_MLP_CAP, false,
                                      last_write, lat_ctx, &orig_stalls)
         : (struct vir_sched_result){ 0 };

      /* Fallback step-down to 4-wide (-2) then 2-wide (-4) if 6-wide overshot. */
      if (lat.valid && lat.max_all > lat_limit && (blk_tex >= 2 || blk_dev >= 2)) {
         const unsigned caps[2] = { blk_tex >= 4 ? 4u : 2u, 2u };
         const unsigned n_caps = blk_tex >= 4 ? 2u : 1u;
         for (unsigned ci = 0; ci < n_caps; ++ci) {
            void *retry_ctx = ralloc_context(blk_ctx);
            if (!retry_ctx)
               break;
            struct vir_sched_result retry = run_block_schedule_attempt(
               p, defs, pub_defs, first_body, first_tail, live_vals, n_live,
               work_live, true, MAX2(min_all, lat_limit - (int32_t)(2u * (ci + 1u))),
               caps[ci], false, last_write, retry_ctx, NULL);
            if (retry.valid && retry.max_all <= lat_limit) {
               ralloc_free(lat_ctx);
               lat_ctx = retry_ctx;
               lat = retry;
               break;
            }
            ralloc_free(retry_ctx);
         }
      }

      bool accept_lat = false;
      if (lat.valid) {
         if (lat.max_all > lat_limit) {
            cfg->rejected_pressure_increase = MAX2(
               cfg->rejected_pressure_increase,
               (unsigned)MAX2(lat.max_all - min_all, 0));
         } else {
            bool crossed_sub45 = crossed_tier && tier_gprs <= 44u &&
                                 lat.max_all > (int32_t)tier_gprs;
            unsigned min_gain = crossed_sub45 ? (blk_tex >= 4u ? 32u : 24u) : 1u;
            bool enough_gain = lat.stalls + min_gain <= orig_stalls;
            accept_lat = enough_gain ||
                         (!crossed_sub45 &&
                          (have_pres ? lat.max_all <= pres.max_all
                                     : (lat.stalls == orig_stalls &&
                                        lat.max_all < orig_all)));
         }
      }

      if (accept_lat)
         any_reordered |= apply_vir_schedule(p, blk, last_entry, lat.order,
                                             lat.count, defs, pub_defs,
                                             &liveness, work_live);
      else if (have_pres)
         any_reordered |= apply_vir_schedule(p, blk, last_entry, pres.order,
                                             pres.count, defs, pub_defs,
                                             &liveness, work_live);
      ralloc_free(blk_ctx);
   }

   ralloc_free(mem_ctx);
   if (any_reordered) {
      unsigned global_peak = 0;
      for (unsigned b = 0; b < liveness.num_cfg_blocks; ++b)
         global_peak = MAX2(global_peak, liveness.block_peak_gprs[b]);
      liveness.peak_live_gprs = global_peak;
      p->peak_live_gprs = global_peak;
   }
   if (cfg->liveness_out)
      *cfg->liveness_out = liveness;
   else
      apple9_ra_liveness_finish(&liveness);
   return true;

fail:
   ralloc_free(mem_ctx);
   apple9_ra_liveness_finish(&liveness);
   return false;
}
