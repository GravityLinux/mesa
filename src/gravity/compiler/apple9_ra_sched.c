/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "apple9_ra_sched.h"
#include "apple9_ra_internal.h"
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

static inline int32_t
val_hweight(const struct agx_apple9_vir_program *p,
            const BITSET_WORD *is_half, uint32_t v)
{
   return (is_half && v < p->value_count && BITSET_TEST(is_half, v)) ? 1 : 2;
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
       ins->op == AGX_APPLE9_VIR_SPLIT || ins->op == AGX_APPLE9_VIR_PACK_2X16 ||
       ins->op == AGX_APPLE9_VIR_PHI || ins->op == AGX_APPLE9_VIR_ENTRY_REG)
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
   case AGX_APPLE9_VIR_MMA16:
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
   case AGX_APPLE9_VIR_RT_WRITE:
   case AGX_APPLE9_VIR_RT_READ:
   case AGX_APPLE9_VIR_RT_VOTE_AE:
   case AGX_APPLE9_VIR_RT_SYNC:
   case AGX_APPLE9_VIR_RT_PUB:
   case AGX_APPLE9_VIR_RT_STEP_READ:
   case AGX_APPLE9_VIR_RT_VOTE_AF:
      *reads = *writes = APPLE9_RA_SCHED_ALL;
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
   case AGX_APPLE9_VIR_MMA16:
      return 36;
   case AGX_APPLE9_VIR_RT_READ:
   case AGX_APPLE9_VIR_RT_STEP_READ:
      return 24;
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
   if (ins->op == AGX_APPLE9_VIR_MMA16)
      return agx_apple10_mma16_source_width(ins, source);
   if (ins->op == AGX_APPLE9_VIR_RT_WRITE && source == 0)
      return ins->u.rt.count;
   if (ins->op == AGX_APPLE9_VIR_RT_VOTE_AE && source == 0)
      return 2;
   if (ins->op == AGX_APPLE9_VIR_IMAGE_STORE &&
       source == agx_apple9_image_store_pub_count(ins))
      return 2;
   return 1;
}

struct apple9_ra_operand_group
apple9_ra_source_group_arch(enum agx_arch arch,
                            const struct agx_apple9_vir_instr *ins,
                            unsigned source)
{
   struct apple9_ra_operand_group g = {
      .width = (uint8_t)apple9_ra_source_width(ins, source),
      .align = 1,
      .max_gpr = 0,
      .clobber = agx_apple9_instr_clobbers_src(ins, source),
      .reuse_killed = false,
      .tie_src = -1,
   };

   if (ins->op == AGX_APPLE9_VIR_MMA16)
      g.align = (uint8_t)agx_apple10_mma16_source_align(ins, source);

   if (arch == AGX_ARCH_APPLE10) {
      /* Apple10 6-bit GPR operand fields (r0..r63):
       * - dynamic TILE_LOAD mask: src[0] when nr_srcs == 1 && tile_sample_mask == 0
       * - dynamic TILE_STORE mask: src[1] when nr_srcs == 2
       * - ZERO_LO16 (VIR_ZERO_HI16 with immediate == 1): 4B in-place r0..r63
       * (PACK_UNORM_4X8 / PACK_SNORM_4X8 / PACK_SRGB_4X8 use the 12B a9 02
       * encoding with full 7-bit register fields x[6]=65, y[6]=42.) */
      if (ins->op == AGX_APPLE9_VIR_TILE_LOAD && ins->nr_srcs == 1 &&
          ins->u.mem.tile_sample_mask == 0 && source == 0) {
         g.max_gpr = 63;
      } else if (ins->op == AGX_APPLE9_VIR_TILE_STORE && ins->nr_srcs == 2 &&
                 source == 1) {
         g.max_gpr = 63;
      } else if (ins->op == AGX_APPLE9_VIR_ZERO_HI16 && ins->immediate == 1 &&
                 source == 0) {
         g.max_gpr = 63;
      } else if (ins->op == AGX_APPLE9_VIR_RT_WRITE ||
                 ins->op == AGX_APPLE9_VIR_RT_READ ||
                 ins->op == AGX_APPLE9_VIR_RT_STEP_READ ||
                 ins->op == AGX_APPLE9_VIR_RT_PUB) {
         g.max_gpr = 63;
      } else if (ins->op == AGX_APPLE9_VIR_RT_VOTE_AE && source == 0) {
         g.align = 2;
         g.max_gpr = 31;
      }
   }

   return g;
}

struct apple9_ra_operand_group
apple9_ra_source_group(const struct agx_apple9_vir_instr *ins, unsigned source)
{
   return apple9_ra_source_group_arch(AGX_ARCH_APPLE9, ins, source);
}

struct apple9_ra_operand_group
apple9_ra_dest_group_arch(enum agx_arch arch,
                          const struct agx_apple9_vir_instr *ins)
{
   unsigned comps = ins->dst.comps ? ins->dst.comps : 1u;
   struct apple9_ra_operand_group g = {
      .width = (uint8_t)comps,
      .align = 1,
      .max_gpr = 0,
      .tie_src = -1,
   };
   if (agx_apple9_vir_is_pseudo(ins)) {
      g.reuse_killed = (comps == 1);
      return g;
   }

   if (ins->op == AGX_APPLE9_VIR_MMA16) {
      g.align = 8;
      g.reuse_killed = false;
      if (ins->u.mma16.accumulate) {
         g.tie_src = (int8_t)(agx_apple10_mma16_a_words(ins) +
                              agx_apple10_mma16_b_words(ins));
      }
      return g;
   }

   if (arch == AGX_ARCH_APPLE10 &&
       (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE ||
        ins->op == AGX_APPLE9_VIR_RT_READ ||
        ins->op == AGX_APPLE9_VIR_RT_STEP_READ ||
        (ins->op == AGX_APPLE9_VIR_ZERO_HI16 && ins->immediate == 1)))
      g.max_gpr = 63;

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

struct apple9_ra_operand_group
apple9_ra_dest_group(const struct agx_apple9_vir_instr *ins)
{
   return apple9_ra_dest_group_arch(AGX_ARCH_APPLE9, ins);
}

/* -------------------------------------------------------------------------
 * Native VIR intra-block bottom-up MLP / latency / pressure DAG scheduler
 * ------------------------------------------------------------------------- */

enum vir_sched_node_flags {
   VIR_NODE_TEX_PUB  = BITFIELD_BIT(0),
   VIR_NODE_TEX      = BITFIELD_BIT(1),
   VIR_NODE_DEV      = BITFIELD_BIT(2),
   VIR_NODE_DIRTY    = BITFIELD_BIT(3),
};

enum vir_sched_ready_kind {
   VIR_READY_NONE = 0,
   VIR_READY_UNREADY,
   VIR_READY_TEX_PUB,
   VIR_READY_ALU_BKT,
   VIR_READY_DEP_VEC,
};

struct vir_pressure_delta {
   int32_t all;      /* Net delta in 16-bit half-register units */
   int32_t peak_all; /* Simultaneous interference peak above cur_all (half-regs) */
};

#define VIR_DELTA_BIAS    31
#define VIR_DELTA_BUCKETS 63u /* bucket 0: <=-31, 1..61: -30..+30 half-regs, 62: >=+31 */
#define VIR_DEP_CLASSES   10u

struct vir_sched_node {
   struct dag_node dag;
   struct agx_apple9_vir_instr *instr;
   unsigned ready;
   unsigned orig_idx;
   uint32_t head_seq;
   uint32_t edge_stamp;
   uint32_t edge_idx;
   uint32_t ready_pos;
   uint32_t mlp_child_start;
   uint32_t mlp_child_end;
   uint32_t mlp_parent_start;
   uint32_t mlp_parent_end;
   struct vir_pressure_delta delta;
   uint16_t dep_delay;
   uint8_t dep_class;
   uint8_t pub_words;
   uint8_t dst_live_count;
   uint8_t opened_dev;
   uint8_t opened_tex;
   uint8_t opened_tex_pubs;
   uint8_t flags;
   uint8_t ready_kind;
   uint8_t ready_bucket;
};

struct vir_resource_reader {
   struct vir_sched_node *node;
   struct vir_resource_reader *next;
};

/* Measured G16G in-flight MLP caps: 4 device loads (L2 MSHR sweet spot),
 * 6 textures / 28 publication words (6 scoreboard slots, p0..p31 bank). */
#define APPLE9_DEVICE_LOAD_MLP_CAP 4u
#define APPLE9_TEX_SAMPLE_MLP_CAP  6u
#define APPLE9_TEX_PUB_WORDS_CAP   28u

struct vir_sched_vec {
   struct vir_sched_node **data;
   unsigned count;
   unsigned cap;
};

struct vir_sched_state {
   const struct agx_apple9_vir_program *p;
   struct agx_apple9_vir_instr *const *defs;
   const BITSET_WORD *pub_defs;
   const BITSET_WORD *is_half;
   BITSET_WORD *live;
   bool latency;
   unsigned position;
   int32_t max_all_budget; /* Budget in 16-bit half-register units */
   int32_t cur_all;        /* Currently live pressure in 16-bit half-reg units */
   unsigned inflight_dev_loads;
   unsigned tex_mlp_cap;
   unsigned inflight_tex_samples;
   unsigned inflight_tex_pub_words;

   /* Reusable per-shader SSA->local value index map. */
   const uint32_t *val_stamp;
   const uint32_t *val_to_local;
   uint32_t cur_val_stamp;

   /* Per-block CSR adjacency: local value -> nodes touching it, and def node. */
   struct vir_sched_node **val_nodes;
   unsigned *val_off;
   struct vir_sched_node **def_node;

   /* Per-block flat MLP RAW child/parent slices (DEVICE_LOAD / TEXTURE_SAMPLE). */
   struct vir_sched_node **mlp_children;
   struct vir_sched_node **mlp_parents;

   /* Dirty heads needing delta/MLP cache refresh before selection. */
   struct vir_sched_node **dirty_list;
   unsigned dirty_count;

   /* Unready min-heap keyed by node->ready (latency mode). */
   struct vir_sched_node **unready_heap;
   unsigned unready_count;

   /* Ready partitions: tex pubs, pure-ALU delta heaps, and dep-class vectors. */
   struct vir_sched_vec ready_tex_pubs;
   unsigned ready_tex_pub_words;
   struct vir_sched_vec alu_buckets[VIR_DELTA_BUCKETS];
   uint64_t alu_nonempty_mask;
   struct vir_sched_vec dep_vecs[VIR_DEP_CLASSES];
   uint32_t dep_nonempty_mask;
   unsigned ready_count;
   uint32_t next_head_seq;
   void *attempt_ctx;
};

static inline unsigned
dep_delay_class(unsigned dep_delay)
{
   switch (dep_delay) {
   case 0:   return 0;
   case 2:   return 1;
   case 4:   return 2;
   case 5:   return 3;
   case 6:   return 4;
   case 17:  return 5;
   case 23:  return 6;
   case 35:  return 7;
   case 127: return 8;
   default:  return dep_delay > 127 ? 9 : 8;
   }
}

static inline unsigned
delta_to_bucket(int32_t d)
{
   if (d <= -(VIR_DELTA_BIAS))
      return 0;
   if (d >= VIR_DELTA_BIAS)
      return VIR_DELTA_BUCKETS - 1u;
   return (unsigned)(d + VIR_DELTA_BIAS);
}

static inline void
a9_dag_add_edge(struct vir_sched_node *a, struct vir_sched_node *b,
                uintptr_t data, uint32_t stamp, bool *ok)
{
   if (unlikely(!*ok) || !a || !b)
      return;
   assert(a != b && "no self-dependencies");
   if (b->edge_stamp == stamp) {
      struct dag_edge *edge =
         util_dynarray_element(&a->dag.edges, struct dag_edge, b->edge_idx);
      edge->data = MAX2(edge->data, data);
      return;
   }
   uint32_t idx = util_dynarray_num_elements(&a->dag.edges, struct dag_edge);
   struct dag_edge *slot = util_dynarray_grow(&a->dag.edges, struct dag_edge, 1);
   if (unlikely(!slot)) {
      *ok = false;
      return;
   }
   b->edge_stamp = stamp;
   b->edge_idx = idx;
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
                    const BITSET_WORD *is_half,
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
         int32_t hw = val_hweight(p, is_half, v);
         if (BITSET_TEST(live, v))
            d.all -= hw;
         else
            dest_dead += hw;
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
      int32_t hw = val_hweight(p, is_half, v);
      d.all += hw;
      src_new += hw;
   }

   /* Simultaneous interference at issue: live_after + dest_dead + src_new
    * (in half-register units, matching apple9_ra_calc_gpr_demand()). */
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
   uint32_t edge_stamp = 0;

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
      node->orig_idx =
         util_dynarray_num_elements(orig_order, struct vir_sched_node *) - 1u;
      dag_init_node(dag, &node->dag);
      list_delinit(&node->dag.link);
      *slot = node;
      ++edge_stamp;

      /* True SSA RAW dependencies (data = 1). */
      const unsigned cnt = instr_src_count(p, defs, I);
      for (unsigned s = 0; s < cnt; ++s) {
         uint32_t v = instr_src_val(I, s);
         if (v < p->value_count)
            a9_dag_add_edge(node, last_write[v], 1, edge_stamp, &ok);
      }

      if (a9_dst_is_ssa(I->dst)) {
         for (unsigned c = 0; c < I->dst.comps && I->dst.value + c < p->value_count; ++c)
            last_write[I->dst.value + c] = node;
      }

      a9_dag_add_edge(node, preload, 0, edge_stamp, &ok);
      if (is_pinned_entry(I))
         preload = node;

      /* Implicit hardware resource order edges (data = 0). */
      uint32_t reads = 0, writes = 0;
      apple9_ra_schedule_resources(I, &reads, &writes);
      if (serialize_tex_pubs &&
          (I->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE || is_tex_publication_tuple(I)))
         writes |= APPLE9_RA_SCHED_PUBLICATION;
      u_foreach_bit(r, reads | writes) {
         a9_dag_add_edge(node, resource_writer[r], 0, edge_stamp, &ok);
         if (writes & BITFIELD_BIT(r)) {
            for (struct vir_resource_reader *rr = resource_readers[r]; rr; rr = rr->next)
               a9_dag_add_edge(node, rr->node, 0, edge_stamp, &ok);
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

static inline bool
delta_over_budget(const struct vir_sched_state *s, struct vir_pressure_delta d)
{
   return s->max_all_budget < INT32_MAX &&
          ((d.all > 0 && s->cur_all + d.all > s->max_all_budget) ||
           (d.peak_all > 0 && s->cur_all + d.peak_all > s->max_all_budget));
}

static inline bool
sched_vec_push(struct vir_sched_vec *v, struct vir_sched_node *n, void *memctx)
{
   if (unlikely(v->count == v->cap)) {
      unsigned new_cap = v->cap ? v->cap * 2u : 16u;
      struct vir_sched_node **nd =
         reralloc(memctx, v->data, struct vir_sched_node *, new_cap);
      if (unlikely(!nd))
         return false;
      v->data = nd;
      v->cap = new_cap;
   }
   n->ready_pos = v->count;
   v->data[v->count++] = n;
   return true;
}

static inline void
sched_vec_remove(struct vir_sched_vec *v, struct vir_sched_node *n)
{
   unsigned pos = n->ready_pos;
   unsigned last = --v->count;
   if (pos != last) {
      struct vir_sched_node *moved = v->data[last];
      v->data[pos] = moved;
      moved->ready_pos = pos;
   }
}

static inline void
unready_heap_sift_up(struct vir_sched_state *s, unsigned idx)
{
   struct vir_sched_node *n = s->unready_heap[idx];
   while (idx > 0) {
      unsigned parent = (idx - 1u) >> 1;
      if (s->unready_heap[parent]->ready <= n->ready)
         break;
      s->unready_heap[idx] = s->unready_heap[parent];
      s->unready_heap[idx]->ready_pos = idx;
      idx = parent;
   }
   s->unready_heap[idx] = n;
   n->ready_pos = idx;
}

static inline void
unready_heap_sift_down(struct vir_sched_state *s, unsigned idx)
{
   struct vir_sched_node *n = s->unready_heap[idx];
   unsigned cnt = s->unready_count;
   for (;;) {
      unsigned left = idx * 2u + 1u;
      if (left >= cnt)
         break;
      unsigned smallest = left;
      if (left + 1u < cnt &&
          s->unready_heap[left + 1u]->ready < s->unready_heap[left]->ready)
         smallest = left + 1u;
      if (n->ready <= s->unready_heap[smallest]->ready)
         break;
      s->unready_heap[idx] = s->unready_heap[smallest];
      s->unready_heap[idx]->ready_pos = idx;
      idx = smallest;
   }
   s->unready_heap[idx] = n;
   n->ready_pos = idx;
}

static inline void
unready_heap_push(struct vir_sched_state *s, struct vir_sched_node *n)
{
   unsigned idx = s->unready_count++;
   s->unready_heap[idx] = n;
   n->ready_kind = VIR_READY_UNREADY;
   n->ready_pos = idx;
   unready_heap_sift_up(s, idx);
}

static inline struct vir_sched_node *
unready_heap_pop(struct vir_sched_state *s)
{
   struct vir_sched_node *top = s->unready_heap[0];
   top->ready_kind = VIR_READY_NONE;
   unsigned last = --s->unready_count;
   if (last > 0) {
      s->unready_heap[0] = s->unready_heap[last];
      s->unready_heap[0]->ready_pos = 0;
      unready_heap_sift_down(s, 0);
   }
   return top;
}

static inline void
unready_heap_remove(struct vir_sched_state *s, struct vir_sched_node *n)
{
   unsigned pos = n->ready_pos;
   n->ready_kind = VIR_READY_NONE;
   unsigned last = --s->unready_count;
   if (pos != last) {
      struct vir_sched_node *moved = s->unready_heap[last];
      s->unready_heap[pos] = moved;
      moved->ready_pos = pos;
      if (pos > 0 && moved->ready < s->unready_heap[(pos - 1u) >> 1]->ready)
         unready_heap_sift_up(s, pos);
      else
         unready_heap_sift_down(s, pos);
   }
}

static inline void
sched_recompute_node(struct vir_sched_state *s, struct vir_sched_node *n)
{
   n->delta = calc_pressure_delta(s->p, s->defs, s->pub_defs, s->is_half,
                                  n->instr, s->live);
   if (s->latency) {
      unsigned dev = 0, tex = 0, pubs = 0;
      for (unsigned e = n->mlp_child_start; e < n->mlp_child_end; ++e) {
         const struct vir_sched_node *prod = s->mlp_children[e];
         if (prod->dst_live_count > 0)
            continue;
         if (prod->flags & VIR_NODE_DEV)
            dev++;
         else if (prod->flags & VIR_NODE_TEX) {
            tex++;
            pubs += prod->pub_words;
         }
      }
      n->opened_dev = (uint8_t)MIN2(dev, 255u);
      n->opened_tex = (uint8_t)MIN2(tex, 255u);
      n->opened_tex_pubs = (uint8_t)MIN2(pubs, 255u);
   }
}

static inline void
sched_mark_dirty(struct vir_sched_state *s, struct vir_sched_node *n)
{
   if (n->ready_kind != VIR_READY_NONE && !(n->flags & VIR_NODE_DIRTY)) {
      n->flags |= VIR_NODE_DIRTY;
      s->dirty_list[s->dirty_count++] = n;
   }
}

static inline bool
alu_bkt_before(unsigned b, const struct vir_sched_node *a,
               const struct vir_sched_node *c)
{
   /* Positive delta buckets are LIFO (largest head_seq wins);
    * non-positive delta buckets are FIFO (smallest head_seq wins). */
   return b > VIR_DELTA_BIAS ? (a->head_seq > c->head_seq)
                             : (a->head_seq < c->head_seq);
}

static inline void
alu_heap_sift_up(struct vir_sched_vec *v, unsigned b, unsigned idx)
{
   struct vir_sched_node *n = v->data[idx];
   while (idx > 0) {
      unsigned parent = (idx - 1u) >> 1;
      if (!alu_bkt_before(b, n, v->data[parent]))
         break;
      v->data[idx] = v->data[parent];
      v->data[idx]->ready_pos = idx;
      idx = parent;
   }
   v->data[idx] = n;
   n->ready_pos = idx;
}

static inline void
alu_heap_sift_down(struct vir_sched_vec *v, unsigned b, unsigned idx)
{
   struct vir_sched_node *n = v->data[idx];
   unsigned cnt = v->count;
   for (;;) {
      unsigned left = idx * 2u + 1u;
      if (left >= cnt)
         break;
      unsigned best = left;
      if (left + 1u < cnt && alu_bkt_before(b, v->data[left + 1u], v->data[left]))
         best = left + 1u;
      if (!alu_bkt_before(b, v->data[best], n))
         break;
      v->data[idx] = v->data[best];
      v->data[idx]->ready_pos = idx;
      idx = best;
   }
   v->data[idx] = n;
   n->ready_pos = idx;
}

static inline bool
alu_heap_push(struct vir_sched_vec *v, unsigned b, struct vir_sched_node *n,
              void *memctx)
{
   if (unlikely(!sched_vec_push(v, n, memctx)))
      return false;
   alu_heap_sift_up(v, b, n->ready_pos);
   return true;
}

static inline void
alu_heap_remove(struct vir_sched_vec *v, unsigned b, struct vir_sched_node *n)
{
   unsigned pos = n->ready_pos;
   unsigned last = --v->count;
   if (pos != last) {
      struct vir_sched_node *moved = v->data[last];
      v->data[pos] = moved;
      moved->ready_pos = pos;
      if (pos > 0 && alu_bkt_before(b, moved, v->data[(pos - 1u) >> 1]))
         alu_heap_sift_up(v, b, pos);
      else
         alu_heap_sift_down(v, b, pos);
   }
}

static inline void
sched_ready_remove(struct vir_sched_state *s, struct vir_sched_node *n)
{
   switch (n->ready_kind) {
   case VIR_READY_UNREADY:
      unready_heap_remove(s, n);
      return;
   case VIR_READY_TEX_PUB:
      sched_vec_remove(&s->ready_tex_pubs, n);
      s->ready_tex_pub_words -= n->pub_words;
      s->ready_count--;
      break;
   case VIR_READY_ALU_BKT: {
      unsigned b = n->ready_bucket;
      alu_heap_remove(&s->alu_buckets[b], b, n);
      if (s->alu_buckets[b].count == 0)
         s->alu_nonempty_mask &= ~(UINT64_C(1) << b);
      s->ready_count--;
      break;
   }
   case VIR_READY_DEP_VEC: {
      unsigned dc = n->ready_bucket;
      sched_vec_remove(&s->dep_vecs[dc], n);
      if (s->dep_vecs[dc].count == 0)
         s->dep_nonempty_mask &= ~(1u << dc);
      s->ready_count--;
      break;
   }
   default:
      return;
   }
   n->ready_kind = VIR_READY_NONE;
}

static inline bool
sched_ready_insert(struct vir_sched_state *s, struct vir_sched_node *n)
{
   if (n->flags & VIR_NODE_TEX_PUB) {
      if (unlikely(!sched_vec_push(&s->ready_tex_pubs, n, s->attempt_ctx)))
         return false;
      n->ready_kind = VIR_READY_TEX_PUB;
      s->ready_tex_pub_words += n->pub_words;
      s->ready_count++;
      return true;
   }
   if (!s->latency ||
       (n->dep_delay == 0 && !(n->flags & (VIR_NODE_TEX | VIR_NODE_DEV)) &&
        n->opened_dev == 0 && n->opened_tex == 0)) {
      unsigned b = delta_to_bucket(n->delta.all);
      if (unlikely(!alu_heap_push(&s->alu_buckets[b], b, n, s->attempt_ctx)))
         return false;
      n->ready_kind = VIR_READY_ALU_BKT;
      n->ready_bucket = (uint8_t)b;
      s->alu_nonempty_mask |= UINT64_C(1) << b;
      s->ready_count++;
      return true;
   }
   unsigned dc = n->dep_class;
   if (unlikely(!sched_vec_push(&s->dep_vecs[dc], n, s->attempt_ctx)))
      return false;
   n->ready_kind = VIR_READY_DEP_VEC;
   n->ready_bucket = (uint8_t)dc;
   s->dep_nonempty_mask |= 1u << dc;
   s->ready_count++;
   return true;
}

static inline bool
sched_add_head(struct vir_sched_state *s, struct vir_sched_node *n)
{
   n->head_seq = ++s->next_head_seq;
   sched_recompute_node(s, n);
   if (s->latency && n->ready > s->position) {
      unready_heap_push(s, n);
      return true;
   }
   return sched_ready_insert(s, n);
}

static inline bool
sched_flush_dirty(struct vir_sched_state *s)
{
   for (unsigned i = 0; i < s->dirty_count; ++i) {
      struct vir_sched_node *n = s->dirty_list[i];
      n->flags &= ~VIR_NODE_DIRTY;
      if (n->ready_kind == VIR_READY_NONE)
         continue;
      if (n->ready_kind == VIR_READY_UNREADY) {
         sched_recompute_node(s, n);
         continue;
      }
      sched_ready_remove(s, n);
      sched_recompute_node(s, n);
      if (unlikely(!sched_ready_insert(s, n)))
         return false;
   }
   s->dirty_count = 0;
   return true;
}

static inline void
sched_on_val_flipped(struct vir_sched_state *s, uint32_t v, bool now_live)
{
   if (s->val_stamp[v] != s->cur_val_stamp)
      return;
   unsigned lid = s->val_to_local[v];
   for (unsigned k = s->val_off[lid]; k < s->val_off[lid + 1u]; ++k)
      sched_mark_dirty(s, s->val_nodes[k]);
   struct vir_sched_node *def = s->def_node[lid];
   if (def) {
      unsigned prev = def->dst_live_count;
      if (now_live)
         def->dst_live_count++;
      else if (def->dst_live_count > 0)
         def->dst_live_count--;
      if (s->latency && (def->flags & (VIR_NODE_DEV | VIR_NODE_TEX)) &&
          ((prev == 0) != (def->dst_live_count == 0))) {
         sched_mark_dirty(s, def);
         for (unsigned k = def->mlp_parent_start; k < def->mlp_parent_end; ++k)
            sched_mark_dirty(s, s->mlp_parents[k]);
      }
   }
}

static void
sched_step_live(struct vir_sched_state *s, const struct agx_apple9_vir_instr *ins)
{
   if (ins->op == AGX_APPLE9_VIR_PHI ||
       ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
      return;

   if (a9_dst_is_ssa(ins->dst)) {
      for (unsigned c = 0; c < ins->dst.comps; ++c) {
         uint32_t d = ins->dst.value + c;
         if (!is_valid_gpr(s->p, s->pub_defs, d))
            continue;
         if (BITSET_TEST(s->live, d)) {
            BITSET_CLEAR(s->live, d);
            sched_on_val_flipped(s, d, false);
         }
      }
   }

   const unsigned cnt = instr_src_count(s->p, s->defs, ins);
   for (unsigned k = 0; k < cnt; ++k) {
      uint32_t v = instr_src_val(ins, k);
      if (is_valid_gpr(s->p, s->pub_defs, v) && !BITSET_TEST(s->live, v)) {
         BITSET_SET(s->live, v);
         sched_on_val_flipped(s, v, true);
      }
   }
}

struct vir_choose_best {
   struct vir_sched_node *node;
   bool over_budget;
   bool over_dev_mlp;
   bool over_tex_mlp;
   bool close_pub;
   unsigned dependency;
   struct vir_pressure_delta delta;
};

static inline void
consider_ready_node(const struct vir_sched_state *s, struct vir_sched_node *n,
                    struct vir_choose_best *b)
{
   const struct vir_pressure_delta delta = n->delta;
   const bool over_budget = s->latency && delta_over_budget(s, delta);

   bool over_dev_mlp = false, over_tex_mlp = false;
   if (s->latency) {
      if (n->opened_dev > 0) {
         unsigned closed_loads =
            ((n->flags & VIR_NODE_DEV) && n->dst_live_count > 0) ? 1u : 0u;
         over_dev_mlp = s->inflight_dev_loads + n->opened_dev - closed_loads >
                        APPLE9_DEVICE_LOAD_MLP_CAP;
      }
      if (n->opened_tex > 0) {
         bool closing_tex = (n->flags & VIR_NODE_TEX) && n->dst_live_count > 0;
         unsigned closed_tex_pubs = closing_tex ? n->pub_words : 0u;
         over_tex_mlp =
            s->inflight_tex_samples + n->opened_tex - (closing_tex ? 1u : 0u) >
               s->tex_mlp_cap ||
            s->inflight_tex_pub_words + n->opened_tex_pubs -
               MIN2(s->inflight_tex_pub_words, closed_tex_pubs) >
               APPLE9_TEX_PUB_WORDS_CAP;
      }
   }

   if (s->ready_tex_pub_words > 0 && (n->flags & VIR_NODE_TEX))
      over_tex_mlp = true;
   const bool over_mlp = over_dev_mlp || over_tex_mlp;
   const bool best_over_mlp = b->over_dev_mlp || b->over_tex_mlp;

   const bool must_close_pub =
      (n->flags & VIR_NODE_TEX_PUB) &&
      (!s->latency || s->ready_tex_pub_words >= 12u || (!over_budget && !over_mlp));

   const unsigned dependency =
      (s->latency && !over_budget && !over_mlp) ? n->dep_delay : 0u;

   bool better = false;
   if (!b->node)
      better = true;
   else if (must_close_pub != b->close_pub)
      better = must_close_pub;
   else if (over_budget != b->over_budget)
      better = !over_budget;
   else if (over_mlp != best_over_mlp)
      better = !over_mlp;
   else if (!over_budget && !over_mlp && dependency != b->dependency)
      better = dependency > b->dependency;
   else if (delta.all != b->delta.all)
      better = delta.all < b->delta.all;
   else if (delta.all > 0)
      better = n->head_seq > b->node->head_seq;
   else
      better = n->head_seq < b->node->head_seq;

   if (better) {
      b->node = n;
      b->over_budget = over_budget;
      b->over_dev_mlp = over_dev_mlp;
      b->over_tex_mlp = over_tex_mlp;
      b->close_pub = must_close_pub;
      b->dependency = dependency;
      b->delta = delta;
   }
}

static struct vir_sched_node *
choose_vir_instr(struct vir_sched_state *s, bool *ok)
{
   if (unlikely(!sched_flush_dirty(s))) {
      *ok = false;
      return NULL;
   }

   if (s->latency) {
      if (s->ready_count == 0 && s->unready_count > 0)
         s->position = MAX2(s->position, s->unready_heap[0]->ready);
      while (s->unready_count > 0 && s->unready_heap[0]->ready <= s->position) {
         struct vir_sched_node *m = unready_heap_pop(s);
         if (unlikely(!sched_ready_insert(s, m))) {
            *ok = false;
            return NULL;
         }
      }
   }

   struct vir_choose_best best = {
      .over_budget = true,
      .over_dev_mlp = true,
      .over_tex_mlp = true,
      .delta = {INT32_MAX, INT32_MAX},
   };

   /* 1. Ready texture publication tuples take top priority when closing pubs. */
   for (unsigned i = 0; i < s->ready_tex_pubs.count; ++i)
      consider_ready_node(s, s->ready_tex_pubs.data[i], &best);
   if (best.node && best.close_pub)
      return best.node;

   /* 2. Latency mode: scan dep_vecs from highest dep_delay class down to 1.
    *    The first class that yields a !over_budget && !over_mlp candidate is
    *    strictly optimal over all lower classes and ALU buckets. */
   if (s->latency) {
      uint32_t hi_mask = s->dep_nonempty_mask & ~1u;
      while (hi_mask) {
         unsigned dc = util_last_bit(hi_mask) - 1u;
         hi_mask &= ~(1u << dc);
         struct vir_sched_vec *vec = &s->dep_vecs[dc];
         for (unsigned i = 0; i < vec->count; ++i)
            consider_ready_node(s, vec->data[i], &best);
         if (best.node && !best.over_budget &&
             !best.over_dev_mlp && !best.over_tex_mlp)
            return best.node;
      }
      if (s->dep_nonempty_mask & 1u) {
         struct vir_sched_vec *vec = &s->dep_vecs[0];
         for (unsigned i = 0; i < vec->count; ++i)
            consider_ready_node(s, vec->data[i], &best);
      }
   }

   /* 3. Pure-ALU (or all non-tex-pub in pressure mode) delta buckets:
    *    O(1) in the common case because the lowest non-empty bucket holds
    *    the minimum delta.all and fits budget immediately. */
   uint64_t bmask = s->alu_nonempty_mask;
   while (bmask) {
      unsigned b = ffsll(bmask) - 1u;
      bmask &= bmask - 1u;
      const bool exact_bkt = (b > 0 && b < VIR_DELTA_BUCKETS - 1u);
      const int32_t b_delta = (int32_t)b - VIR_DELTA_BIAS;

      if (best.node && !best.over_budget &&
          !best.over_dev_mlp && !best.over_tex_mlp &&
          exact_bkt && b_delta > best.delta.all)
         break;

      const bool all_over_budget =
         s->latency && exact_bkt && s->max_all_budget < INT32_MAX &&
         b_delta > 0 && s->cur_all + b_delta > s->max_all_budget;

      struct vir_sched_vec *bkt = &s->alu_buckets[b];
      if (exact_bkt && (!s->latency || !delta_over_budget(s, bkt->data[0]->delta))) {
         /* Heap root is guaranteed exact head_seq-optimal for this bucket. */
         consider_ready_node(s, bkt->data[0], &best);
         break;
      }
      if (all_over_budget) {
         consider_ready_node(s, bkt->data[0], &best);
         break;
      }
      bool found_fit = false;
      for (unsigned i = 0; i < bkt->count; ++i) {
         struct vir_sched_node *n = bkt->data[i];
         consider_ready_node(s, n, &best);
         if (exact_bkt && (!s->latency || !delta_over_budget(s, n->delta)))
            found_fit = true;
      }
      if (found_fit)
         break;
   }

   /* If all ready nodes exceed the tier budget, pull the earliest non-ready
    * head that fits or strictly closes live registers. */
   if (s->latency && s->max_all_budget < INT32_MAX && best.node && best.over_budget) {
      struct vir_sched_node *fallback = NULL;
      bool fb_fits = false;
      unsigned fb_ready = UINT_MAX;
      int32_t fb_delta_all = INT32_MAX;

      for (unsigned i = 0; i < s->unready_count; ++i) {
         struct vir_sched_node *n = s->unready_heap[i];
         struct vir_pressure_delta delta = n->delta;
         bool fits = !delta_over_budget(s, delta);
         if (!fits && !(delta.all < 0 && delta.all < best.delta.all))
            continue;
         if (!fallback || (fits != fb_fits && fits) ||
             (fits == fb_fits &&
              (n->ready < fb_ready ||
               (n->ready == fb_ready &&
                (delta.all < fb_delta_all ||
                 (delta.all == fb_delta_all && n->head_seq < fallback->head_seq)))))) {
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
   if (s->latency && best.node && !best.over_budget &&
       (best.over_dev_mlp || best.over_tex_mlp)) {
      struct vir_sched_node *retire = NULL;
      unsigned ret_ready = UINT_MAX;
      for (unsigned i = 0; i < s->unready_count; ++i) {
         struct vir_sched_node *n = s->unready_heap[i];
         bool match =
            (best.over_dev_mlp && (n->flags & VIR_NODE_DEV) &&
             n->dst_live_count > 0) ||
            (best.over_tex_mlp && (n->flags & VIR_NODE_TEX) &&
             n->dst_live_count > 0);
         if (!match)
            continue;
         if (delta_over_budget(s, n->delta))
            continue;
         if (!retire || n->ready < ret_ready ||
             (n->ready == ret_ready && n->head_seq < retire->head_seq)) {
            retire = n;
            ret_ready = n->ready;
         }
      }
      if (retire)
         return retire;
   }

   return best.node;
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

struct vir_sched_scratch {
   struct vir_sched_node **last_write;
   uint32_t *val_stamp;
   uint32_t *val_to_local;
   uint32_t cur_stamp;
};

static bool
build_sched_indices(struct vir_sched_state *s,
                    struct vir_sched_node *const *orig, unsigned count,
                    struct vir_sched_scratch *scratch)
{
   void *ctx = s->attempt_ctx;
   const struct agx_apple9_vir_program *p = s->p;
   struct agx_apple9_vir_instr *const *defs = s->defs;
   const BITSET_WORD *pub_defs = s->pub_defs;

   if (++scratch->cur_stamp == 0) {
      memset(scratch->val_stamp, 0, MAX2(p->value_count, 1u) * sizeof(uint32_t));
      scratch->cur_stamp = 1;
   }
   const uint32_t stamp = scratch->cur_stamp;
   s->val_stamp = scratch->val_stamp;
   s->val_to_local = scratch->val_to_local;
   s->cur_val_stamp = stamp;

   /* Pass 1: Assign local IDs to SSA GPRs touched in this block, count degrees
    * and classify static node flags / dep_delay / MLP edge counts. */
   unsigned n_local = 0, total_val_refs = 0, total_mlp_edges = 0;
   for (unsigned i = 0; i < count; ++i) {
      struct vir_sched_node *node = orig[i];
      struct agx_apple9_vir_instr *ins = node->instr;

      if (is_tex_publication_tuple(ins)) {
         node->flags |= VIR_NODE_TEX_PUB;
         node->pub_words = (uint8_t)pub_tuple_words(ins);
      } else if (ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE) {
         node->flags |= VIR_NODE_TEX;
         node->pub_words = (uint8_t)tex_sample_pub_words(p, defs, ins);
      } else if (ins->op == AGX_APPLE9_VIR_DEVICE_LOAD) {
         node->flags |= VIR_NODE_DEV;
      }

      if (ins->op != AGX_APPLE9_VIR_PHI &&
          ins->op != AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT) {
         if (a9_dst_is_ssa(ins->dst)) {
            for (unsigned c = 0; c < ins->dst.comps; ++c) {
               uint32_t v = ins->dst.value + c;
               if (!is_valid_gpr(p, pub_defs, v))
                  continue;
               if (scratch->val_stamp[v] != stamp) {
                  scratch->val_stamp[v] = stamp;
                  scratch->val_to_local[v] = n_local++;
               }
               total_val_refs++;
            }
         }
         const unsigned cnt = instr_src_count(p, defs, ins);
         for (unsigned k = 0; k < cnt; ++k) {
            uint32_t v = instr_src_val(ins, k);
            if (!is_valid_gpr(p, pub_defs, v))
               continue;
            if (scratch->val_stamp[v] != stamp) {
               scratch->val_stamp[v] = stamp;
               scratch->val_to_local[v] = n_local++;
            }
            total_val_refs++;
         }
      }

      if (s->latency) {
         unsigned dep = 0;
         util_dynarray_foreach(&node->dag.edges, struct dag_edge, edge) {
            if (!edge->data)
               continue;
            struct vir_sched_node *child = (struct vir_sched_node *)edge->child;
            unsigned delay = apple9_ra_dependency_delay(child->instr);
            if (delay > 2u)
               dep = MAX2(dep, delay - 1u);
            if (child->instr->op == AGX_APPLE9_VIR_DEVICE_LOAD ||
                child->instr->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE)
               total_mlp_edges++;
         }
         node->dep_delay = (uint16_t)dep;
         node->dep_class = (uint8_t)dep_delay_class(dep);
      }
   }

   /* Pass 2: Build CSR val_off / val_nodes and def_node. */
   s->val_off = rzalloc_array(ctx, unsigned, n_local + 1u);
   s->val_nodes =
      ralloc_array(ctx, struct vir_sched_node *, MAX2(total_val_refs, 1u));
   s->def_node =
      rzalloc_array(ctx, struct vir_sched_node *, MAX2(n_local, 1u));
   unsigned *val_fill = rzalloc_array(ctx, unsigned, MAX2(n_local, 1u));
   if (!s->val_off || !s->val_nodes || !s->def_node || !val_fill)
      return false;

   for (unsigned i = 0; i < count; ++i) {
      struct vir_sched_node *node = orig[i];
      struct agx_apple9_vir_instr *ins = node->instr;
      if (ins->op == AGX_APPLE9_VIR_PHI ||
          ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
         continue;
      if (a9_dst_is_ssa(ins->dst)) {
         for (unsigned c = 0; c < ins->dst.comps; ++c) {
            uint32_t v = ins->dst.value + c;
            if (!is_valid_gpr(p, pub_defs, v))
               continue;
            unsigned lid = scratch->val_to_local[v];
            s->val_off[lid + 1u]++;
            s->def_node[lid] = node;
         }
      }
      const unsigned cnt = instr_src_count(p, defs, ins);
      for (unsigned k = 0; k < cnt; ++k) {
         uint32_t v = instr_src_val(ins, k);
         if (!is_valid_gpr(p, pub_defs, v))
            continue;
         s->val_off[scratch->val_to_local[v] + 1u]++;
      }
   }
   for (unsigned l = 0; l < n_local; ++l)
      s->val_off[l + 1u] += s->val_off[l];
   for (unsigned i = 0; i < count; ++i) {
      struct vir_sched_node *node = orig[i];
      struct agx_apple9_vir_instr *ins = node->instr;
      if (ins->op == AGX_APPLE9_VIR_PHI ||
          ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT)
         continue;
      if (a9_dst_is_ssa(ins->dst)) {
         for (unsigned c = 0; c < ins->dst.comps; ++c) {
            uint32_t v = ins->dst.value + c;
            if (!is_valid_gpr(p, pub_defs, v))
               continue;
            unsigned lid = scratch->val_to_local[v];
            s->val_nodes[s->val_off[lid] + val_fill[lid]++] = node;
         }
      }
      const unsigned cnt = instr_src_count(p, defs, ins);
      for (unsigned k = 0; k < cnt; ++k) {
         uint32_t v = instr_src_val(ins, k);
         if (!is_valid_gpr(p, pub_defs, v))
            continue;
         unsigned lid = scratch->val_to_local[v];
         s->val_nodes[s->val_off[lid] + val_fill[lid]++] = node;
      }
   }

   /* Pass 3: Build flat MLP child & parent slices (latency mode only). */
   if (s->latency && total_mlp_edges > 0) {
      s->mlp_children =
         ralloc_array(ctx, struct vir_sched_node *, total_mlp_edges);
      s->mlp_parents =
         ralloc_array(ctx, struct vir_sched_node *, total_mlp_edges);
      unsigned *parent_deg = rzalloc_array(ctx, unsigned, count);
      unsigned *parent_fill = rzalloc_array(ctx, unsigned, count);
      if (!s->mlp_children || !s->mlp_parents || !parent_deg || !parent_fill)
         return false;

      unsigned cpos = 0;
      for (unsigned i = 0; i < count; ++i) {
         struct vir_sched_node *node = orig[i];
         node->mlp_child_start = cpos;
         util_dynarray_foreach(&node->dag.edges, struct dag_edge, edge) {
            if (!edge->data)
               continue;
            struct vir_sched_node *child = (struct vir_sched_node *)edge->child;
            if (child->flags & (VIR_NODE_DEV | VIR_NODE_TEX)) {
               s->mlp_children[cpos++] = child;
               parent_deg[child->orig_idx]++;
            }
         }
         node->mlp_child_end = cpos;
      }

      unsigned ppos = 0;
      for (unsigned i = 0; i < count; ++i) {
         orig[i]->mlp_parent_start = ppos;
         ppos += parent_deg[i];
         orig[i]->mlp_parent_end = ppos;
      }
      for (unsigned i = 0; i < count; ++i) {
         struct vir_sched_node *node = orig[i];
         for (unsigned e = node->mlp_child_start; e < node->mlp_child_end; ++e) {
            struct vir_sched_node *child = s->mlp_children[e];
            unsigned ci = child->orig_idx;
            s->mlp_parents[child->mlp_parent_start + parent_fill[ci]++] = node;
         }
      }
   }

   return true;
}

static struct vir_sched_result
run_block_schedule_attempt(const struct agx_apple9_vir_program *p,
                           struct agx_apple9_vir_instr *const *defs,
                           const BITSET_WORD *pub_defs,
                           const BITSET_WORD *is_half,
                           struct agx_apple9_vir_instr *first_body,
                           struct agx_apple9_vir_instr *first_tail,
                           const uint32_t *live_after_vals, unsigned n_live_after,
                           BITSET_WORD *work_live,
                           bool latency, int32_t max_all_budget,
                           unsigned tex_mlp_cap, bool serialize_tex_pubs,
                           struct vir_sched_scratch *scratch,
                           void *attempt_ctx, unsigned *orig_stalls_out)
{
   struct vir_sched_result res = {0};
   struct util_dynarray orig_order = UTIL_DYNARRAY_INIT;
   util_dynarray_init(&orig_order, attempt_ctx);

   struct dag *dag = create_vir_dag(p, defs, first_body, first_tail,
                                    attempt_ctx, scratch->last_write,
                                    &orig_order, serialize_tex_pubs);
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
   struct vir_sched_node **dirty_list =
      ralloc_array(attempt_ctx, struct vir_sched_node *, count);
   struct vir_sched_node **unready_heap =
      latency ? ralloc_array(attempt_ctx, struct vir_sched_node *, count) : NULL;
   if (!sched_nodes || !res.order || !dirty_list || (latency && !unready_heap))
      return res;

   int32_t live_after_h = 0;
   for (unsigned i = 0; i < n_live_after; ++i)
      live_after_h += val_hweight(p, is_half, live_after_vals[i]);

   struct vir_sched_state s = {
      .p = p, .defs = defs, .pub_defs = pub_defs, .is_half = is_half,
      .live = work_live, .latency = latency,
      .max_all_budget = max_all_budget, .cur_all = live_after_h,
      .tex_mlp_cap = tex_mlp_cap ? tex_mlp_cap : APPLE9_TEX_SAMPLE_MLP_CAP,
      .dirty_list = dirty_list,
      .unready_heap = unready_heap,
      .attempt_ctx = attempt_ctx,
   };
   if (!build_sched_indices(&s, orig, count, scratch))
      return res;

   for (unsigned i = 0; i < n_live_after; ++i) {
      uint32_t v = live_after_vals[i];
      BITSET_SET(s.live, v);
      if (s.val_stamp[v] == s.cur_val_stamp) {
         struct vir_sched_node *def = s.def_node[s.val_to_local[v]];
         if (def)
            def->dst_live_count++;
      }
   }

   if (latency) {
      for (unsigned i = 0; i < count; ++i) {
         struct vir_sched_node *node = orig[i];
         if (node->dst_live_count == 0)
            continue;
         if (node->flags & VIR_NODE_DEV)
            s.inflight_dev_loads++;
         else if (node->flags & VIR_NODE_TEX) {
            s.inflight_tex_samples++;
            s.inflight_tex_pub_words += node->pub_words;
         }
      }
   }

   bool ok = true;
   for (unsigned i = 0; i < count; ++i) {
      if (orig[i]->dag.parent_count != 0)
         continue;
      if (latency && tail_uses_pred &&
          orig[i]->instr->op == AGX_APPLE9_VIR_PREDICATE_COMPARE)
         orig[i]->ready = MAX2(orig[i]->ready,
                               apple9_ra_dependency_delay(orig[i]->instr));
      if (unlikely(!sched_add_head(&s, orig[i]))) {
         ok = false;
         break;
      }
   }

   res.max_all = live_after_h;
   unsigned nr = 0;
   while (ok && (s.ready_count > 0 || s.unready_count > 0)) {
      struct vir_sched_node *node = choose_vir_instr(&s, &ok);
      if (unlikely(!ok || !node))
         break;

      sched_ready_remove(&s, node);

      struct vir_pressure_delta delta = node->delta;
#ifndef NDEBUG
      {
         struct vir_pressure_delta check =
            calc_pressure_delta(p, defs, pub_defs, is_half, node->instr, s.live);
         assert(delta.all == check.all && delta.peak_all == check.peak_all);
      }
#endif
      res.max_all = MAX2(res.max_all, s.cur_all + delta.peak_all);
      s.cur_all += delta.all;
      res.max_all = MAX2(res.max_all, s.cur_all);

      bool closed_dev = false, closed_tex = false;
      struct vir_sched_node *opened_loads[AGX_APPLE9_MAX_VIR_SRCS];
      struct vir_sched_node *opened_tex[AGX_APPLE9_MAX_VIR_SRCS];
      unsigned nr_opened_loads = 0, nr_opened_tex = 0;

      if (latency) {
         closed_dev = (node->flags & VIR_NODE_DEV) && node->dst_live_count > 0;
         closed_tex = (node->flags & VIR_NODE_TEX) && node->dst_live_count > 0;
         s.position = MAX2(s.position, node->ready);
         util_dynarray_foreach(&node->dag.edges, struct dag_edge, edge) {
            struct vir_sched_node *prod = (struct vir_sched_node *)edge->child;
            unsigned raw = edge->data ? apple9_ra_dependency_delay(prod->instr) : 1u;
            /* Keep 2-cycle main-ALU chains adjacent; separate >2c ops. */
            prod->ready = MAX2(prod->ready, s.position + (raw <= 2u ? 1u : raw));
         }
         for (unsigned e = node->mlp_child_start; e < node->mlp_child_end; ++e) {
            struct vir_sched_node *prod = s.mlp_children[e];
            if (prod->dst_live_count > 0)
               continue;
            if ((prod->flags & VIR_NODE_DEV) &&
                nr_opened_loads < ARRAY_SIZE(opened_loads))
               opened_loads[nr_opened_loads++] = prod;
            else if ((prod->flags & VIR_NODE_TEX) &&
                     nr_opened_tex < ARRAY_SIZE(opened_tex))
               opened_tex[nr_opened_tex++] = prod;
         }
         ++s.position;
      }

      sched_nodes[nr] = node;
      res.order[nr++] = node->instr;
      sched_step_live(&s, node->instr);

      /* Flush dirty heads BEFORE inserting newly released children so newly
       * released children stay at the front of positive-delta buckets (true
       * depth-first pressure compression). */
      if (unlikely(!sched_flush_dirty(&s))) {
         ok = false;
         break;
      }

      if (latency) {
         if (closed_dev && s.inflight_dev_loads > 0)
            s.inflight_dev_loads--;
         for (unsigned k = 0; k < nr_opened_loads; ++k)
            s.inflight_dev_loads += (opened_loads[k]->dst_live_count > 0);
         if (closed_tex && s.inflight_tex_samples > 0) {
            s.inflight_tex_samples--;
            s.inflight_tex_pub_words -=
               MIN2(s.inflight_tex_pub_words, (unsigned)node->pub_words);
         }
         for (unsigned k = 0; k < nr_opened_tex; ++k) {
            if (opened_tex[k]->dst_live_count > 0) {
               s.inflight_tex_samples++;
               s.inflight_tex_pub_words += opened_tex[k]->pub_words;
            }
         }
      }

      util_dynarray_foreach(&node->dag.edges, struct dag_edge, edge) {
         struct vir_sched_node *child = (struct vir_sched_node *)edge->child;
         if (--child->dag.parent_count == 0) {
            if (unlikely(!sched_add_head(&s, child))) {
               ok = false;
               break;
            }
         }
      }
   }

   for (unsigned i = 0; i < n_live_after; ++i)
      BITSET_CLEAR(s.live, live_after_vals[i]);
   for (unsigned i = 0; i < count; ++i)
      apple9_ra_flat_bitset_clear_instr_vals(p, defs, s.live, orig[i]->instr);

   if (!ok)
      return (struct vir_sched_result){0};
   assert(nr == count);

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
                   const BITSET_WORD *pub_defs, const BITSET_WORD *is_half,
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
   unsigned b = blk->cfg_index, cur_h = 0;
   U_SPARSE_BITSET_FOREACH_SET(&liveness->live_out[b], v) {
      BITSET_SET(work_live, v);
      cur_h += (unsigned)val_hweight(p, is_half, v);
   }
   unsigned block_peak_h = cur_h;
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_last_instr(blk);
        I; I = agx_apple9_instr_prev(I)) {
      if (I->op == AGX_APPLE9_VIR_PHI) {
         for (unsigned s = 0; s < I->nr_srcs; ++s)
            a9_src_ptr(I, s)->kill = 0;
         continue;
      }
      unsigned cur_after_h = cur_h;
      unsigned unlive_h = apple9_ra_liveness_step_instr(
         p, defs, pub_defs, is_half, work_live, I, true, &cur_h);
      block_peak_h = MAX3(block_peak_h, cur_after_h + unlive_h, cur_h);
   }
   apple9_ra_flat_bitset_clear_block_vals(p, defs, work_live,
                                          &liveness->live_out[b], blk);
   unsigned block_peak = (block_peak_h + 1u) / 2u;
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
         apple9_ra_liveness_step_instr(p, defs, pub_defs, NULL, work_live, T,
                                       false, NULL);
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
occ_threads(int32_t hregs, unsigned max_hregs)
{
   unsigned h = MIN2(MAX2((unsigned)MAX2(hregs, 1), 1u), max_hregs);
   return agx_occupancy_for_register_count(h).max_threads;
}

bool
apple9_ra_pressure_schedule_opts(struct agx_apple9_vir_program *p,
                                 struct apple9_ra_sched_options *opts)
{
   if (!p)
      return false;

   struct apple9_ra_sched_options default_opts = { .latency = true };
   struct apple9_ra_sched_options *cfg = opts ? opts : &default_opts;

   if (p->num_cfg_blocks == 0 && p->blocks &&
       !agx_apple9_vir_build_logical_cfg(p))
      return false;

   void *mem_ctx = ralloc_context(NULL);
   if (!mem_ctx)
      return false;

   BITSET_WORD *is_half = NULL;
   if (p->value_count > 0 && p->arch == AGX_ARCH_APPLE9) {
      is_half = BITSET_RZALLOC(mem_ctx, p->value_count);
      if (!is_half) {
         ralloc_free(mem_ctx);
         return false;
      }
      apple9_ra_compute_half_values(p, is_half);
   }

   struct apple9_ra_liveness_info liveness;
   const struct apple9_ra_liveness_config lcfg = {
      .mode = APPLE9_RA_LIVENESS_GPR,
      .is_half = is_half,
      .set_kills = true,
      .gpr_out = &liveness,
   };
   if (!apple9_ra_liveness_run(p, &lcfg)) {
      ralloc_free(mem_ctx);
      return false;
   }

   if (liveness.num_cfg_blocks == 0) {
      ralloc_free(mem_ctx);
      if (cfg->liveness_out)
         *cfg->liveness_out = liveness;
      else
         apple9_ra_liveness_finish(&liveness);
      return true;
   }

   if (apple9_ra_remat_cross_block(p, &liveness)) {
      apple9_ra_liveness_finish(&liveness);
      if (p->value_count > 0 && p->arch == AGX_ARCH_APPLE9) {
         ralloc_free(is_half);
         is_half = BITSET_RZALLOC(mem_ctx, p->value_count);
         if (!is_half) {
            ralloc_free(mem_ctx);
            return false;
         }
         apple9_ra_compute_half_values(p, is_half);
      }
      const struct apple9_ra_liveness_config lcfg2 = {
         .mode = APPLE9_RA_LIVENESS_GPR,
         .is_half = is_half,
         .set_kills = true,
         .gpr_out = &liveness,
      };
      if (!apple9_ra_liveness_run(p, &lcfg2)) {
         ralloc_free(mem_ctx);
         return false;
      }
   }

   const size_t live_words = BITSET_WORDS(MAX2(p->value_count, 1u));
   const unsigned valloc = MAX2(p->value_count, 1u);
   struct agx_apple9_vir_instr **defs = NULL;
   BITSET_WORD *pub_defs = NULL;
   struct vir_sched_scratch scratch = {
      .last_write = rzalloc_array(mem_ctx, struct vir_sched_node *, valloc),
      .val_stamp = rzalloc_array(mem_ctx, uint32_t, valloc),
      .val_to_local = ralloc_array(mem_ctx, uint32_t, valloc),
   };
   BITSET_WORD *work_live = rzalloc_array(mem_ctx, BITSET_WORD, live_words);
   if (!apple9_ra_build_defs_and_pub_mask(p, mem_ctx, &defs, &pub_defs) ||
       !scratch.last_write || !scratch.val_stamp || !scratch.val_to_local ||
       !work_live)
      goto fail;

   const unsigned arch_gprs =
      cfg->max_gprs ? MIN2(cfg->max_gprs, (unsigned)AGX_MAX_GPR_COUNT)
                    : agx_arch_gpr_count(p->arch);
   const unsigned arch_hregs = 2u * arch_gprs;
   bool any_reordered = false;
   const bool shader_spills = liveness.peak_live_gprs + 6u > arch_gprs;
   /* All scheduler pressure caps and budgets are tracked in 16-bit half-reg
    * units (1 per Apple9 half-register SSA value, 2 per 32-bit GPR SSA value). */
   const int32_t spill_cap =
      shader_spills ? (int32_t)MAX2(arch_hregs, 32u) - 32
                    : (int32_t)MAX2(arch_hregs, 24u) - 24;
   const int32_t flat_cap =
      shader_spills ? (int32_t)MAX2(arch_hregs, 32u) - 32
                    : (int32_t)MAX2(arch_hregs, 16u) - 16;
   const int32_t near_spill = (int32_t)MAX2(arch_hregs, 32u) - 32;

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

      unsigned body_count = 0, blk_tex = 0, blk_dev = 0, blk_shared = 0;
      for (I = first_body; I && I != first_tail; I = agx_apple9_instr_next(I)) {
         body_count++;
         blk_tex += (I->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE);
         blk_dev += (I->op == AGX_APPLE9_VIR_DEVICE_LOAD);
         blk_shared += (I->op == AGX_APPLE9_VIR_SHARED_LOAD);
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

      /* Measure original peak pressure (in half-register units) across the body. */
      int32_t live_after_h = 0;
      for (unsigned i = 0; i < n_live; ++i) {
         BITSET_SET(work_live, live_vals[i]);
         live_after_h += val_hweight(p, is_half, live_vals[i]);
      }
      int32_t cur_all = live_after_h, orig_all = live_after_h;
      struct agx_apple9_vir_instr *last_body =
         first_tail ? agx_apple9_instr_prev(first_tail)
                    : agx_apple9_block_last_instr(blk);
      for (struct agx_apple9_vir_instr *B = last_body; B; B = agx_apple9_instr_prev(B)) {
         struct vir_pressure_delta delta =
            calc_pressure_delta(p, defs, pub_defs, is_half, B, work_live);
         orig_all = MAX2(orig_all, cur_all + delta.peak_all);
         cur_all += delta.all;
         orig_all = MAX2(orig_all, cur_all);
         apple9_ra_liveness_step_instr(p, defs, pub_defs, is_half, work_live, B,
                                       false, NULL);
         if (B == first_body)
            break;
      }
      for (unsigned i = 0; i < n_live; ++i)
         BITSET_CLEAR(work_live, live_vals[i]);
      for (struct agx_apple9_vir_instr *B = first_body; B && B != first_tail;
           B = agx_apple9_instr_next(B))
         apple9_ra_flat_bitset_clear_instr_vals(p, defs, work_live, B);

      /* Pressure compression pass (always in pressure-only mode; when
       * orig_all > 36 half-regs [18 GPRs] in latency mode to find best tier). */
      struct vir_sched_result pres = {0};
      bool have_pres = false;
      int32_t min_all = orig_all;
      if (!cfg->latency || orig_all > 36) {
         pres = run_block_schedule_attempt(
            p, defs, pub_defs, is_half, first_body, first_tail, live_vals, n_live,
            work_live, false, INT32_MAX, 0, orig_all <= spill_cap, &scratch,
            blk_ctx, NULL);
         if (pres.valid && pres.max_all < orig_all &&
             (!cfg->latency ||
              occ_threads(pres.max_all, arch_hregs) > occ_threads(orig_all, arch_hregs) ||
              orig_all > spill_cap || (orig_all > 120 && pres.max_all <= 120))) {
            have_pres = true;
            min_all = pres.max_all;
         }
      }

      /* In pressure-only mode or on near-spill blocks, commit pressure
       * compression directly without risking latency-hiding spills.
       * When a latency-scheduled block exceeds near_spill (> arch_hregs - 32)
       * only because of a high-pressure phase separated by WORKGROUP_BARRIER
       * (e.g. global-load staging before a shared-load/MMA compute phase in
       * f32-accumulating cooperative-matrix loops), allow per-segment latency
       * hiding on barrier-delimited multi-load segments whose own min pressure
       * leaves RA headroom (<= arch_hregs - 8). */
      if (!cfg->latency || min_all > near_spill) {
         if (have_pres)
            any_reordered |= apply_vir_schedule(p, blk, last_entry, pres.order,
                                                pres.count, defs, pub_defs,
                                                is_half, &liveness, work_live);
         if (cfg->latency && min_all > near_spill &&
             (blk_shared >= 2 || blk_dev >= 2)) {
            const int32_t high_mem_cap = (int32_t)MAX2(arch_hregs, 8u) - 8;
            struct agx_apple9_vir_instr *seg_first =
               last_entry ? agx_apple9_instr_next(last_entry)
                          : agx_apple9_block_first_instr(blk);
            struct agx_apple9_vir_instr *seg_prev = last_entry;
            bool has_barrier = false;
            for (I = seg_first; I && I != first_tail; I = agx_apple9_instr_next(I)) {
               if (I->op == AGX_APPLE9_VIR_WORKGROUP_BARRIER) {
                  has_barrier = true;
                  break;
               }
            }
            while (has_barrier && seg_first && seg_first != first_tail) {
               struct agx_apple9_vir_instr *seg_end = seg_first;
               while (seg_end && seg_end != first_tail &&
                      seg_end->op != AGX_APPLE9_VIR_WORKGROUP_BARRIER)
                  seg_end = agx_apple9_instr_next(seg_end);
               struct agx_apple9_vir_instr *next_prev = seg_end;
               struct agx_apple9_vir_instr *next_first =
                  (seg_end && seg_end != first_tail)
                     ? agx_apple9_instr_next(seg_end) : first_tail;

               unsigned seg_cnt = 0, seg_dev = 0, seg_shared = 0;
               for (I = seg_first; I && I != seg_end; I = agx_apple9_instr_next(I)) {
                  seg_cnt++;
                  seg_dev += (I->op == AGX_APPLE9_VIR_DEVICE_LOAD);
                  seg_shared += (I->op == AGX_APPLE9_VIR_SHARED_LOAD);
               }
               if (seg_cnt > 1 && (seg_shared >= 2 || seg_dev >= 2)) {
                  void *seg_ctx = ralloc_context(blk_ctx);
                  struct util_dynarray seg_live_arr;
                  util_dynarray_init(&seg_live_arr, seg_ctx);
                  if (seg_ctx &&
                      collect_live_after_body(p, defs, pub_defs,
                                              &liveness.live_out[blk->cfg_index],
                                              blk, seg_end, work_live,
                                              &seg_live_arr)) {
                     const uint32_t *slv = util_dynarray_begin(&seg_live_arr);
                     const unsigned snl =
                        util_dynarray_num_elements(&seg_live_arr, uint32_t);
                     int32_t slive_h = 0;
                     for (unsigned i = 0; i < snl; ++i) {
                        BITSET_SET(work_live, slv[i]);
                        slive_h += val_hweight(p, is_half, slv[i]);
                     }
                     int32_t scur = slive_h, sorig = slive_h;
                     struct agx_apple9_vir_instr *slast =
                        seg_end ? agx_apple9_instr_prev(seg_end)
                                : agx_apple9_block_last_instr(blk);
                     for (struct agx_apple9_vir_instr *B = slast; B;
                          B = agx_apple9_instr_prev(B)) {
                        struct vir_pressure_delta d =
                           calc_pressure_delta(p, defs, pub_defs, is_half, B, work_live);
                        sorig = MAX2(sorig, scur + d.peak_all);
                        scur += d.all;
                        sorig = MAX2(sorig, scur);
                        apple9_ra_liveness_step_instr(p, defs, pub_defs, is_half,
                                                      work_live, B, false, NULL);
                        if (B == seg_first)
                           break;
                     }
                     for (unsigned i = 0; i < snl; ++i)
                        BITSET_CLEAR(work_live, slv[i]);
                     for (struct agx_apple9_vir_instr *B = seg_first;
                          B && B != seg_end; B = agx_apple9_instr_next(B))
                        apple9_ra_flat_bitset_clear_instr_vals(p, defs, work_live, B);

                     if (sorig <= high_mem_cap) {
                        int32_t seg_lim = MIN2(high_mem_cap, sorig + 16);
                        unsigned seg_orig_stalls = 0;
                        struct vir_sched_result slat = run_block_schedule_attempt(
                           p, defs, pub_defs, is_half, seg_first, seg_end, slv, snl,
                           work_live, true, seg_lim, APPLE9_TEX_SAMPLE_MLP_CAP,
                           false, &scratch, seg_ctx, &seg_orig_stalls);
                        if (slat.valid && slat.max_all <= seg_lim &&
                            slat.stalls < seg_orig_stalls) {
                           any_reordered |= apply_vir_schedule(
                              p, blk, seg_prev, slat.order, slat.count, defs,
                              pub_defs, is_half, &liveness, work_live);
                        }
                     }
                  }
                  ralloc_free(seg_ctx);
               }
               seg_prev = next_prev;
               seg_first = next_first;
            }
         }
         ralloc_free(blk_ctx);
         continue;
      }

      /* Compute tier-aware latency budget (in half-register units) with MLP
       * slack for multi-tex / multi-dev-load / multi-shared-load blocks. */
      unsigned clamped = MIN2(MAX2((unsigned)MAX2(min_all, 12), 12u), arch_hregs);
      unsigned tier_hregs =
         MIN2(agx_occupancy_for_register_count(clamped).max_registers, arch_hregs);
      int32_t safe_tier =
         tier_hregs <= 88u ? (int32_t)(tier_hregs - 4u)
         : (min_all <= 120 && !blk_tex && !blk_dev && blk_shared < 2) ? 120
         : (blk_tex >= 4 ? spill_cap : flat_cap);
      int32_t max_slack = tier_hregs > 88u ? (min_all <= 120 ? 24 : 32) : 16;
      int32_t lat_limit = min_all < safe_tier ? MIN2(safe_tier, min_all + max_slack)
                                              : min_all;
      bool crossed_tier = false;
      if (blk_tex >= 4u && min_all >= 38 && min_all < spill_cap) {
         int32_t tex_lim = MIN2(spill_cap, min_all + (min_all <= 48 ? 16 : 24));
         if (tex_lim > lat_limit) {
            lat_limit = tex_lim;
            crossed_tier = true;
         }
      }
      if (blk_dev >= 4u && min_all >= 50 && min_all <= 88) {
         int32_t dev_lim = MIN2(spill_cap, min_all + 8);
         if (dev_lim > lat_limit) {
            lat_limit = dev_lim;
            crossed_tier = true;
         }
      }

      unsigned orig_stalls = 0;
      void *lat_ctx = ralloc_context(blk_ctx);
      struct vir_sched_result lat = lat_ctx
         ? run_block_schedule_attempt(p, defs, pub_defs, is_half, first_body,
                                      first_tail, live_vals, n_live, work_live,
                                      true, lat_limit, APPLE9_TEX_SAMPLE_MLP_CAP,
                                      false, &scratch, lat_ctx, &orig_stalls)
         : (struct vir_sched_result){ 0 };

      /* Fallback step-down to 4-wide (-4 half-regs) then 2-wide (-8 half-regs)
       * if 6-wide overshot. */
      if (lat.valid && lat.max_all > lat_limit &&
          (blk_tex >= 2 || blk_dev >= 2 || blk_shared >= 2)) {
         const unsigned caps[2] = { blk_tex >= 4 ? 4u : 2u, 2u };
         const unsigned n_caps = blk_tex >= 4 ? 2u : 1u;
         for (unsigned ci = 0; ci < n_caps; ++ci) {
            void *retry_ctx = ralloc_context(blk_ctx);
            if (!retry_ctx)
               break;
            struct vir_sched_result retry = run_block_schedule_attempt(
               p, defs, pub_defs, is_half, first_body, first_tail, live_vals,
               n_live, work_live, true,
               MAX2(min_all, lat_limit - (int32_t)(4u * (ci + 1u))),
               caps[ci], false, &scratch, retry_ctx, NULL);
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
            unsigned excess_gprs = (unsigned)(MAX2(lat.max_all - min_all, 0) + 1) / 2u;
            cfg->rejected_pressure_increase = MAX2(
               cfg->rejected_pressure_increase, excess_gprs);
         } else {
            bool crossed_sub45 = crossed_tier && tier_hregs <= 88u &&
                                 lat.max_all > safe_tier;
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
                                             is_half, &liveness, work_live);
      else if (have_pres)
         any_reordered |= apply_vir_schedule(p, blk, last_entry, pres.order,
                                             pres.count, defs, pub_defs,
                                             is_half, &liveness, work_live);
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
