/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AGX_COMPILE_APPLE9_INTERNAL_H
#define AGX_COMPILE_APPLE9_INTERNAL_H

#include "agx_compile_apple9_priv.h"
#include "agx_apple9_builder.h"
#include "agx_apple9_dag_cache.h"
#include "util/u_dynarray.h"

struct apple9_system_source {
   uint8_t selector;
   bool zext16;
   bool global_id;
};
struct apple9_scalar_load {
   nir_intrinsic_instr *intr;
   nir_block *block;
   nir_scalar index;
   nir_def *address;
   unsigned argument;
   nir_component_mask_t read_mask;
   uint8_t read_count;
   uint8_t index_shift;
   int16_t byte_offset;
   unsigned bit_size;
};

struct apple9_buffer_store {
   nir_intrinsic_instr *intr;
   nir_block *block;
   nir_scalar index;
   nir_def *address;
   unsigned argument;
   unsigned components;
   uint8_t index_shift;
   int16_t byte_offset;
   unsigned bit_size;
   uint32_t output[4];
   uint32_t lowered_index;
};

struct apple9_buffer_atomic {
   nir_intrinsic_instr *intr;
   nir_block *block;
   nir_scalar index;
   nir_def *address;
   unsigned argument;
   unsigned index_scale;
   unsigned index_add;
   enum agx_apple9_atomic_op op;
};
struct apple9_loop_context {
   struct apple9_loop_context *parent;
   nir_loop *nir;
   nir_block *exit;
   struct agx_apple9_block *exit_block;
   struct agx_apple9_block *deferred_break_block;
   unsigned mask_depth;
};

#define APPLE9_SSA_COMPONENTS 5

enum apple9_tile_lock {
   APPLE9_TILE_LOCK_NONE,
   APPLE9_TILE_LOCK_SHARED,
   APPLE9_TILE_LOCK_EXCLUSIVE,
};

struct apple9_phi_edge {
   uint32_t phi_vreg;
   struct agx_apple9_block *pred;
   uint32_t value;
};

struct apple9_dag_lower {
   struct agx_apple9_vir_program program;
   /* Set when one export per varying store would exceed the bank. */
   bool share_exports;
   struct agx_apple9_dag_cache cache;
   nir_shader *nir;
   uint32_t *ssa_to_vreg;
   struct agx_apple9_block **nir_blocks;
   unsigned ssa_map_count;
   struct util_dynarray phi_edges;
   bool has_phis;
   struct agx_apple9_interp_mask linear_mask, flat_mask;
   bool reads_z;
   bool writes_z;
   bool writes_s;
   /* Depth/stencil tests inside loops defer their release past the loop. */
   unsigned loop_depth;
   bool zs_release_pending;
   bool defer_zs_release;
   uint8_t cf_base;
   uint8_t z_cf_index;
   bool handed_off_tile_lock;
   bool handed_off_tile_preamble;
   bool reads_point_coord;
   bool reads_primitive_id;
   bool reads_mesh_primitive_outputs;
   /* Barycentric weights (bit 0 perspective, bit 1 linear) and the varying
    * scalars read per vertex, which own one raw-vertex coefficient each. */
   uint8_t barycentric_mask;
   uint8_t per_vertex_count;
   uint8_t per_vertex[AGX_APPLE9_MAX_PER_VERTEX];
   const struct agx_apple9_varying_layout *varyings;
   unsigned position_mask;
   bool tile_read;
   bool tile_write;
   bool object_calls;
   bool object_region;
   bool has_abi_return;
   struct util_dynarray abi_outputs;
   uint32_t entry_vreg[AGX_APPLE9_GPR_COUNT];
   /* Top-level perspective 1/w reciprocal, reusable across all dominated blocks. */
   uint32_t perspective_root_reciprocal;
   bool tile_access;
   bool tile_coords;
   bool tile_preamble_needed;
   uint32_t tile_preamble_imm;
   enum apple9_tile_lock tile_lock_mode;
   enum apple9_tile_lock tile_lock_held;
   /* Fragment shader interlock holds the pixel acquired for writing. */
   bool interlock;
   uint32_t coverage_control;
   uint32_t coverage_mask;
   /* Immutable resource ledger; selected values live only in ssa_to_vreg. */
   struct apple9_scalar_load *loads;
   unsigned load_count;
   struct apple9_scalar_load **load_by_def;
   unsigned load_by_def_count;
   unsigned *block_load_count;
   unsigned num_nir_blocks;
   struct apple9_buffer_atomic *atomics;
   unsigned atomic_count;
   unsigned argument_base;
   bool buffer_table;
   unsigned groups_argument;
   unsigned shared_root;
   unsigned preamble_base;
   uint32_t texture_mask, sampler_mask, image_mask;
   unsigned load_instruction_count;
   unsigned emitted_load_count;
   /* Emission cursor and counts, not cached load results. Boundaries can be
    * inside this NIR block, so retain its identity and outstanding count. */
   nir_block *active_nir_block;
   unsigned active_load_instruction_count;
   unsigned active_emitted_load_count;
   /* Small batch buffer of exported varying publications waiting for
    * VARY_STORE (up to 7, matching Apple9's per-slot scoreboard share limit)
    * so back-to-back exports share a single scoreboard slot and wait once per
    * batch without interleaving GPR writes that could clobber borrowed sources. */
   struct {
      uint32_t publication;
      unsigned slot;
   } pending_vary_stores[7];
   unsigned pending_vary_store_count;
   bool structured_cf;
   unsigned mask_depth;
   struct apple9_loop_context *loop;
   const char *reason;
};
enum apple9_compare_domain {
   APPLE9_COMPARE_FLOAT,
   APPLE9_COMPARE_SIGNED,
   APPLE9_COMPARE_UNSIGNED,
   APPLE9_COMPARE_INTEGER,
};

enum apple9_compare_relation {
   APPLE9_COMPARE_EQUAL,
   APPLE9_COMPARE_NOT_EQUAL,
   APPLE9_COMPARE_LESS,
   APPLE9_COMPARE_GREATER_EQUAL,
};

struct apple9_compare {
   enum apple9_compare_domain domain;
   enum apple9_compare_relation relation;
};

/* NIR has one canonical opcode for each ordered comparison.  Source-language
 * > and <= arrive as LESS and GREATER_EQUAL with their operands exchanged.
 * Keep this semantic normalization shared by value-producing SELECT and the
 * transient predicate/mask path so their signedness and IEEE behavior cannot
 * drift apart as either encoding family grows. */

/* NIR address analysis, sinking & loop rotation (agx_compile_apple9_nir.c) */
bool
apple9_element_index(nir_intrinsic_instr *intr, nir_def *offset,
                     unsigned element_size, unsigned components,
                     nir_scalar *index, unsigned *index_scale, unsigned *index_add);
bool
apple9_split_global_address(nir_builder *b, nir_def *address, nir_def **base,
                            nir_def **offset);
bool
apple9_memory_address(nir_shader *nir, nir_intrinsic_instr *intr, nir_def *offset,
                      unsigned element_size, unsigned components, nir_scalar *index,
                      uint8_t *shift, int16_t *displacement);
struct apple9_hoist_undo_block {
   nir_block *block;
   nir_instr **order;
   unsigned count;
   unsigned peak_delta;
   unsigned point_delta;
};

struct apple9_hoist_undo {
   void *mem_ctx;
   struct util_dynarray blocks;
   bool oom;
};

bool
apple9_nir_hoist_samples_with_undo(nir_shader *nir,
                                   struct apple9_hoist_undo *undo,
                                   unsigned *max_pressure_delta);
void
apple9_hoist_undo_restore(nir_shader *nir,
                          const struct apple9_hoist_undo *undo);
void
apple9_hoist_undo_fini(struct apple9_hoist_undo *undo);

bool
apple9_nir_sink_loads(nir_shader *nir);
bool
apple9_nir_rotate_loops(nir_shader *nir);

/* NIR-to-VIR instruction selection (agx_compile_apple9_isel.c) */
bool
apple9_system_source(nir_scalar scalar, struct apple9_system_source *source);
uint32_t
apple9_dag_emit(struct apple9_dag_lower *lower, enum agx_apple9_vir_opcode op,
                const uint32_t *src, unsigned nr_srcs, uint32_t immediate);
uint32_t
apple9_dag_imm(struct apple9_dag_lower *lower, uint32_t value);
uint32_t
apple9_dag_zero(struct apple9_dag_lower *lower);
uint32_t
apple9_dag_system(struct apple9_dag_lower *lower,
                  struct apple9_system_source system);
uint32_t
apple9_lower_dag_source(struct apple9_dag_lower *lower, nir_scalar parent,
                        unsigned source);
bool
apple9_normalize_compare(nir_op op, struct apple9_compare *compare);
uint32_t
apple9_lower_bool_scalar(struct apple9_dag_lower *lower, nir_scalar scalar);
int
apple9_per_vertex_slot(const struct apple9_dag_lower *lower, int index);
bool
apple9_subgroup_reduce_op(nir_op op, unsigned bits, bool scan,
                          uint32_t float_controls,
                          enum agx_apple9_subgroup_reduce_op *out);
uint32_t
apple9_lower_dag_scalar(struct apple9_dag_lower *lower, nir_scalar scalar);
bool
apple9_emit_zs_release(struct apple9_dag_lower *lower);
bool
apple9_emit_block(struct apple9_dag_lower *lower, struct util_dynarray *stores,
                  nir_block *block);

/* Structured control flow lowering (agx_compile_apple9_cf.c) */
bool
apple9_validate_cf_list(struct exec_list *list, const char **reason);
bool
apple9_acquire_tile_preamble(struct apple9_dag_lower *lower);
bool
apple9_acquire_tile_lock(struct apple9_dag_lower *lower);
bool
apple9_sample_mask_tests(const nir_intrinsic_instr *intr);
bool
apple9_emit_jump(struct apple9_dag_lower *lower, nir_block *block,
                 nir_jump_instr *jump);
bool
apple9_is_trivial_loop_break_if(nir_if *nif, bool *then_breaks);
bool
apple9_emit_cf_list(struct apple9_dag_lower *lower,
                    struct util_dynarray *stores, struct exec_list *list);
bool
apple9_finalize_phis(struct apple9_dag_lower *lower);

/* Buffer resource/atomic classification (agx_compile_apple9.c) */
bool
apple9_is_buffer_atomic(nir_intrinsic_op op);
bool
apple9_atomic_op(nir_atomic_op op, enum agx_apple9_atomic_op *out);

#endif /* AGX_COMPILE_APPLE9_INTERNAL_H */
