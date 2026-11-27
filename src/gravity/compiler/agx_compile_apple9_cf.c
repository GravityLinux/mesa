/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_compile_apple9_internal.h"
#include "compiler/nir/nir_control_flow.h"
#include <stdlib.h>
#include <string.h>

bool
apple9_validate_cf_list(struct exec_list *list, const char **reason)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!apple9_validate_cf_list(&nif->then_list, reason) ||
             !apple9_validate_cf_list(&nif->else_list, reason))
            return false;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (nir_loop_has_continue_construct(loop)) {
            *reason = "Apple9 loop continuation constructs were not lowered";
            return false;
         }
         if (!apple9_validate_cf_list(&loop->body, reason))
            return false;
         break;
      }
      default:
         *reason = "Apple9 compiler requires structured NIR control flow";
         return false;
      }
   }

   return true;
}

bool
apple9_cf_list_has_control_flow(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if || node->type == nir_cf_node_loop)
         return true;
      if (node->type != nir_cf_node_block)
         return false;
   }

   return false;
}

static nir_block *
apple9_cf_list_last_block(struct exec_list *list)
{
   nir_block *last = NULL;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block)
         last = nir_cf_node_as_block(node);
   }
   return last;
}

/* Register-indexed textures and samplers carry their native table index as
 * a handle source, see apple9_lower_texture_handles. */

bool
apple9_acquire_tile_preamble(struct apple9_dag_lower *lower)
{
   if (!lower->tile_preamble_needed || lower->tile_access)
      return true;
   lower->tile_access = true;
   return agx_apple9_vir_emit_side_effect(
      &lower->program, AGX_APPLE9_VIR_TILE_ACCESS, AGX_APPLE9_ENC_TILE_ACCESS,
      NULL, 0, lower->tile_preamble_imm);
}

bool
apple9_acquire_tile_lock(struct apple9_dag_lower *lower)
{
   if (!apple9_acquire_tile_preamble(lower))
      return false;
   if (lower->tile_lock_mode == APPLE9_TILE_LOCK_NONE ||
       lower->tile_lock_held != APPLE9_TILE_LOCK_NONE)
      return true;
   /* Any shader that writes tile data (RMW / programmable blend), hands off to
    * a color-writing epilog, or uses fragment shader interlock must acquire an
    * exclusive R/W lock (0x80c) up front so overlapping fragments on the same
    * pixel cannot both read stale tile color before writing. Strictly read-only
    * tile access uses the shared read lock (0x808). */
   lower->tile_lock_held = lower->tile_lock_mode;
   uint32_t imm =
      lower->tile_lock_mode == APPLE9_TILE_LOCK_EXCLUSIVE ? 0x80c : 0x808;
   return agx_apple9_vir_emit_side_effect(
      &lower->program, AGX_APPLE9_VIR_TILE_ACCESS, AGX_APPLE9_ENC_TILE_ACCESS,
      NULL, 0, imm);
}

static bool
apple9_cf_node_needs_tile_lock(nir_cf_node *node)
{
   nir_foreach_block_in_cf_node(block, node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_load_local_pixel_agx ||
             op == nir_intrinsic_store_local_pixel_agx ||
             op == nir_intrinsic_begin_invocation_interlock)
            return true;
      }
   }
   return false;
}

bool
apple9_sample_mask_tests(const nir_intrinsic_instr *intr)
{
   /* sample_mask_agx with live == 0 only records killed samples; any non-zero
    * live mask triggers depth/stencil testing (TILE_ACCESS 0x001 + COVERAGE). */
   return !(nir_src_is_const(intr->src[1]) && !nir_src_as_uint(intr->src[1]));
}

static bool
apple9_cf_node_needs_tile_preamble(nir_cf_node *node)
{
   nir_foreach_block_in_cf_node(block, node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         nir_intrinsic_op op = intr->intrinsic;
         if (op == nir_intrinsic_load_local_pixel_agx ||
             op == nir_intrinsic_store_local_pixel_agx ||
             op == nir_intrinsic_begin_invocation_interlock ||
             op == nir_intrinsic_store_zs_agx ||
             op == nir_intrinsic_image_store_apple9_agx ||
             op == nir_intrinsic_image_store_block_agx ||
             (op == nir_intrinsic_sample_mask_agx &&
              apple9_sample_mask_tests(intr)))
            return true;
      }
   }
   return false;
}

static bool
apple9_hoist_tile_access_for_cf(struct apple9_dag_lower *lower,
                                nir_cf_node *node)
{
   if (lower->mask_depth || lower->loop_depth || lower->object_region)
      return true;
   if (lower->tile_lock_mode != APPLE9_TILE_LOCK_NONE &&
       lower->tile_lock_held == APPLE9_TILE_LOCK_NONE &&
       apple9_cf_node_needs_tile_lock(node) &&
       !apple9_acquire_tile_lock(lower))
      return false;
   if (lower->tile_preamble_needed && !lower->tile_access &&
       apple9_cf_node_needs_tile_preamble(node) &&
       !apple9_acquire_tile_preamble(lower))
      return false;
   return true;
}


static bool
apple9_block_has_phi(nir_block *block)
{
   nir_foreach_phi(phi, block)
      return true;
   return false;
}



static bool
apple9_block_reaches(nir_block *block, nir_block *successor)
{
   return block != NULL && (block->successors[0] == successor ||
                            block->successors[1] == successor);
}

static bool
apple9_emit_phi_copies_for_edge(struct apple9_dag_lower *lower,
                                nir_block *merge, nir_block *predecessor);

bool
apple9_emit_jump(struct apple9_dag_lower *lower, nir_block *block,
                 nir_jump_instr *jump)
{
   if (jump->type == nir_jump_halt)
      return agx_apple9_vir_emit_side_effect(&lower->program,
         AGX_APPLE9_VIR_HALT, AGX_APPLE9_ENC_HALT, NULL, 0, 0);
   if (jump->type == nir_jump_continue) {
      lower->reason =
         "Apple9 encountered a continue after continuation lowering";
      return false;
   }
   if (jump->type != nir_jump_break || lower->loop == NULL) {
      lower->reason = "Apple9 supports only structured loop break jumps";
      return false;
   }

   if (apple9_block_reaches(block, lower->loop->exit) &&
       !apple9_emit_phi_copies_for_edge(lower, lower->loop->exit, block))
      return false;

   if (lower->mask_depth < lower->loop->mask_depth) {
      lower->reason = "Apple9 loop break has an invalid mask-stack depth";
      return false;
   }

   /* The native six-byte break form counts conditional scopes relative to
    * the target loop independently of nested-loop depth.  A direct break is
    * tag 2, one enclosing if is tag 3, and so on. */
   const unsigned scope_tag = 2 + (lower->mask_depth - lower->loop->mask_depth);
   if (scope_tag > UINT8_MAX) {
      lower->reason = "Apple9 loop nesting exceeds the encoded break fields";
      return false;
   }

   /* Unwind consumes a predicate temporary, not a loop nesting level. The
    * predicate dies at this instruction, so every break can reuse bank one.
    * Publish true after the exit copies, since they may compare values. The
    * separate scope tag unwinds the intervening execution-mask scopes. */
   const unsigned break_bank = 1;

   uint32_t zero = apple9_dag_zero(lower);
   uint32_t sources[] = {zero, zero};
   if (zero == AGX_APPLE9_VREG_INVALID ||
       !agx_apple9_vir_emit_side_effect(
          &lower->program, AGX_APPLE9_VIR_PREDICATE_COMPARE,
          AGX_APPLE9_ENC_PREDICATE_COMPARE_LOOP, sources, 2,
          AGX_APPLE9_PREDICATE_EXT_IEQ |
             AGX_APPLE9_PREDICATE_BANK(break_bank))) {
      lower->reason = "out of memory emitting an Apple9 unconditional break predicate";
      return false;
   }
   agx_apple9_block_last_instr(lower->program.current_block)->predicate_form =
      AGX_APPLE9_PREDICATE_FORM_LOOP;

   const bool ok = agx_apple9_vir_emit_side_effect(
      &lower->program, AGX_APPLE9_VIR_BREAK_MASK_UNWIND,
      AGX_APPLE9_ENC_BREAK_MASK_UNWIND, NULL, 0,
      AGX_APPLE9_BREAK_IMMEDIATE(scope_tag, break_bank));
   if (ok)
      lower->cache.zero_vreg = AGX_APPLE9_VREG_INVALID;
   if (!ok)
      lower->reason = "out of memory emitting an Apple9 loop break";
   return ok;
}

/* Coverage is a publication consumed by the raster backend. Demotion changes
 * that state without removing helper lanes from shader execution. Only the
 * final depth/stencil test acquires and releases its synchronization domain;
 * pure sample kills inside loops must leave that domain pending. */

struct apple9_predicate_plan {
   enum agx_apple9_encoding encoding;
   enum agx_apple9_predicate_form form;
   uint32_t immediate;
   bool half_op;
   bool invert_push;
};

static bool
apple9_predicate_condition(const struct apple9_compare *compare,
                           struct apple9_predicate_plan *plan)
{
   memset(plan, 0, sizeof(*plan));
   if (compare->domain == APPLE9_COMPARE_FLOAT &&
       compare->relation == APPLE9_COMPARE_LESS) {
      plan->encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT;
      plan->form = AGX_APPLE9_PREDICATE_FORM_SHORT;
      plan->immediate = AGX_APPLE9_PREDICATE_FLT;
      return true;
   } else if (compare->domain == APPLE9_COMPARE_FLOAT &&
              compare->relation == APPLE9_COMPARE_GREATER_EQUAL) {
      /* Native Metal uses this double-inverted extended sequence.  Unlike
       * !(a < b), it preserves IEEE unordered/NaN behavior. */
      plan->encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_EXTENDED;
      plan->form = AGX_APPLE9_PREDICATE_FORM_EXTENDED;
      plan->immediate = AGX_APPLE9_PREDICATE_EXT_FGE_SEQUENCE |
                        AGX_APPLE9_PREDICATE_INVERT;
      plan->invert_push = true;
      return true;
   } else if (compare->domain == APPLE9_COMPARE_UNSIGNED &&
              compare->relation == APPLE9_COMPARE_LESS) {
      plan->encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT;
      plan->form = AGX_APPLE9_PREDICATE_FORM_SHORT;
      plan->immediate = AGX_APPLE9_PREDICATE_ULT;
      return true;
   } else if (compare->domain == APPLE9_COMPARE_UNSIGNED &&
              compare->relation == APPLE9_COMPARE_GREATER_EQUAL) {
      plan->encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT;
      plan->form = AGX_APPLE9_PREDICATE_FORM_SHORT;
      plan->immediate = AGX_APPLE9_PREDICATE_ULT;
      plan->invert_push = true;
      return true;
   } else if (compare->domain == APPLE9_COMPARE_SIGNED &&
              compare->relation == APPLE9_COMPARE_LESS) {
      plan->encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT;
      plan->form = AGX_APPLE9_PREDICATE_FORM_SHORT;
      plan->immediate = AGX_APPLE9_PREDICATE_ILT;
      return true;
   } else if (compare->domain == APPLE9_COMPARE_SIGNED &&
              compare->relation == APPLE9_COMPARE_GREATER_EQUAL) {
      plan->encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_SHORT;
      plan->form = AGX_APPLE9_PREDICATE_FORM_SHORT;
      plan->immediate = AGX_APPLE9_PREDICATE_ILT;
      plan->invert_push = true;
      return true;
   } else if (compare->domain == APPLE9_COMPARE_FLOAT &&
              compare->relation == APPLE9_COMPARE_EQUAL) {
      plan->encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_EXTENDED;
      plan->form = AGX_APPLE9_PREDICATE_FORM_EXTENDED;
      plan->immediate = AGX_APPLE9_PREDICATE_EXT_FEQ;
      return true;
   } else if (compare->domain == APPLE9_COMPARE_FLOAT &&
              compare->relation == APPLE9_COMPARE_NOT_EQUAL) {
      plan->encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_EXTENDED;
      plan->form = AGX_APPLE9_PREDICATE_FORM_EXTENDED;
      plan->immediate = AGX_APPLE9_PREDICATE_EXT_FEQ;
      plan->invert_push = true;
      return true;
   } else if (compare->domain == APPLE9_COMPARE_INTEGER &&
              compare->relation == APPLE9_COMPARE_EQUAL) {
      plan->encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_EXTENDED;
      plan->form = AGX_APPLE9_PREDICATE_FORM_EXTENDED;
      plan->immediate = AGX_APPLE9_PREDICATE_EXT_IEQ;
      return true;
   } else if (compare->domain == APPLE9_COMPARE_INTEGER &&
              compare->relation == APPLE9_COMPARE_NOT_EQUAL) {
      plan->encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_EXTENDED;
      plan->form = AGX_APPLE9_PREDICATE_FORM_EXTENDED;
      plan->immediate = AGX_APPLE9_PREDICATE_EXT_IEQ;
      plan->invert_push = true;
      return true;
   }

   return false;
}

static bool
apple9_emit_condition_predicate(struct apple9_dag_lower *lower,
                                nir_def *condition, bool *invert_push)
{
   nir_scalar predicate = apple9_chase_trivial(nir_get_scalar(condition, 0));

   struct apple9_predicate_plan plan;
   struct apple9_compare compare;
   uint32_t sources[2];
   if (nir_def_instr_type(predicate.def) == nir_instr_type_alu &&
       apple9_normalize_compare(nir_scalar_alu_op(predicate), &compare) &&
       apple9_predicate_condition(&compare, &plan)) {
      sources[0] = apple9_lower_dag_source(lower, predicate, 0);
      sources[1] = apple9_lower_dag_source(lower, predicate, 1);
      if (compare.domain == APPLE9_COMPARE_FLOAT &&
          nir_scalar_chase_alu_src(predicate, 0).def->bit_size == 16) {
         plan.half_op = true;
         plan.encoding = plan.form == AGX_APPLE9_PREDICATE_FORM_EXTENDED
            ? AGX_APPLE9_ENC_HALF_PREDICATE_EXTENDED
            : AGX_APPLE9_ENC_HALF_PREDICATE_SHORT;
      }
   } else {
      /* Metal materializes arbitrary pure Boolean expressions to a 0/1 GPR,
       * then controls execution with an integer compare against zero. */
      sources[0] = apple9_lower_bool_scalar(lower, predicate);
      sources[1] = apple9_dag_zero(lower);
      plan = (struct apple9_predicate_plan){
         .encoding = AGX_APPLE9_ENC_PREDICATE_COMPARE_EXTENDED,
         .form = AGX_APPLE9_PREDICATE_FORM_EXTENDED,
         .immediate = AGX_APPLE9_PREDICATE_EXT_IEQ,
         .invert_push = true,
      };
   }
   if (sources[0] == AGX_APPLE9_VREG_INVALID ||
       sources[1] == AGX_APPLE9_VREG_INVALID)
      return false;

   /* The push consumes this condition immediately.  Enclosing lane state is
    * already saved by the implicit mask stack, so native Metal reuses
    * predicate bank zero at every ordinary-if nesting depth. */
   plan.immediate |= AGX_APPLE9_PREDICATE_BANK(0);
   if (!agx_apple9_vir_emit_side_effect(
          &lower->program, AGX_APPLE9_VIR_PREDICATE_COMPARE, plan.encoding,
          sources, ARRAY_SIZE(sources), plan.immediate)) {
      lower->reason = "out of memory emitting an Apple9 predicate comparison";
      return false;
   }
   struct agx_apple9_vir_instr *pred_ins =
      agx_apple9_block_last_instr(lower->program.current_block);
   pred_ins->predicate_form = plan.form;
   pred_ins->half_op = plan.half_op;
   *invert_push = plan.invert_push;
   return true;
}

static bool
apple9_emit_if_predicate(struct apple9_dag_lower *lower, nir_if *nif,
                         bool *invert_push)
{
   return apple9_emit_condition_predicate(lower, nif->condition.ssa,
                                          invert_push);
}

static bool
apple9_emit_exec_mask(struct apple9_dag_lower *lower, bool push, bool invert)
{
   assert(push || !invert);
   const unsigned selector = push ? AGX_APPLE9_EXEC_MASK_PREDICATE(0) : 0;
   const bool ok = agx_apple9_vir_emit_side_effect(
      &lower->program,
      push ? AGX_APPLE9_VIR_EXEC_MASK_PUSH : AGX_APPLE9_VIR_EXEC_MASK_POP,
      push ? AGX_APPLE9_ENC_EXEC_MASK_PUSH : AGX_APPLE9_ENC_EXEC_MASK_POP, NULL,
      0, selector | (invert ? AGX_APPLE9_EXEC_MASK_INVERT : 0));
   if (ok)
      lower->cache.zero_vreg = AGX_APPLE9_VREG_INVALID;
   if (ok && lower->object_region)
      agx_apple9_block_last_instr(lower->program.current_block)
         ->local_control = true;
   if (!ok)
      lower->reason = "out of memory emitting an Apple9 execution-mask operation";
   return ok;
}

static bool
apple9_emit_exec_mask_else(struct apple9_dag_lower *lower)
{
   const bool ok = agx_apple9_vir_emit_side_effect(
      &lower->program, AGX_APPLE9_VIR_EXEC_MASK_ELSE,
      AGX_APPLE9_ENC_EXEC_MASK_ELSE, NULL, 0, 0);
   if (ok)
      lower->cache.zero_vreg = AGX_APPLE9_VREG_INVALID;
   if (ok && lower->object_region)
      agx_apple9_block_last_instr(lower->program.current_block)
         ->local_control = true;
   if (!ok)
      lower->reason = "out of memory emitting an Apple9 execution-mask else";
   return ok;
}

/* Declare canonical phi SSA identities directly in their owning merge block
 * before selecting incoming edges. Predecessor operand slots are wired once
 * structured lowering finishes and the logical CFG is built. */
static bool
apple9_prepare_phis(struct apple9_dag_lower *lower, nir_block *merge)
{
   nir_foreach_phi(phi, merge) {
      if (phi->def.num_components < 1 ||
          phi->def.num_components > APPLE9_SSA_COMPONENTS ||
          (phi->def.bit_size != 1 && phi->def.bit_size != 8 &&
           phi->def.bit_size != 16 && phi->def.bit_size != 32)) {
         lower->reason =
            "Apple9 requires one-to-five-component 1/8/16/32-bit phis";
         return false;
      }

      unsigned sources = 0;
      nir_foreach_phi_src(src, phi) {
         if (!apple9_block_reaches(src->pred, merge)) {
            lower->reason = "Apple9 phi source is not a CFG predecessor";
            return false;
         }
         ++sources;
      }
      if (sources == 0) {
         lower->reason = "Apple9 phi has no predecessor values";
         return false;
      }

      for (unsigned c = 0; c < phi->def.num_components; ++c) {
         const unsigned key = phi->def.index * APPLE9_SSA_COMPONENTS + c;
         if (key >= lower->ssa_map_count) {
            lower->reason = "Apple9 phi has an invalid SSA index";
            return false;
         }
         if (lower->ssa_to_vreg[key] != AGX_APPLE9_VREG_INVALID)
            continue;
         uint32_t merge_vreg = agx_apple9_vir_emit_phi_canonical(
            &lower->program, lower->nir_blocks[merge->index], 0);
         if (merge_vreg == AGX_APPLE9_VREG_INVALID) {
            lower->reason = "out of memory allocating an Apple9 phi value";
            return false;
         }
         lower->ssa_to_vreg[key] = merge_vreg;
         lower->has_phis = true;
      }
   }

   return true;
}

/* Resolve each phi source exactly where its NIR predecessor executes, so
 * arbitrary non-speculatable arm expressions run under that predecessor's lane
 * mask, and record the (phi, pred_block, value) edge for direct wiring into
 * the canonical VIR_PHI after logical CFG construction. */
static bool
apple9_emit_phi_copies_for_edge(struct apple9_dag_lower *lower,
                                nir_block *merge, nir_block *predecessor)
{
   struct agx_apple9_block *pred_blk = lower->program.current_block;
   nir_foreach_phi(phi, merge) {
      nir_def *source = NULL;
      nir_foreach_phi_src(src, phi) {
         if (src->pred == predecessor) {
            source = src->src.ssa;
            break;
         }
      }

      if (source == NULL) {
         lower->reason = "Apple9 phi edge is incomplete";
         return false;
      }

      for (unsigned c = 0; c < phi->def.num_components; ++c) {
         const unsigned key = phi->def.index * APPLE9_SSA_COMPONENTS + c;
         if (key >= lower->ssa_map_count ||
             lower->ssa_to_vreg[key] == AGX_APPLE9_VREG_INVALID) {
            lower->reason = "Apple9 phi edge is incomplete";
            return false;
         }

         nir_scalar source_scalar = nir_get_scalar(source, c);
         uint32_t value = phi->def.bit_size == 1
                             ? apple9_lower_bool_scalar(lower, source_scalar)
                             : apple9_lower_dag_scalar(lower, source_scalar);
         if (value == AGX_APPLE9_VREG_INVALID)
            return false;
         struct apple9_phi_edge *edge =
            util_dynarray_grow(&lower->phi_edges, struct apple9_phi_edge, 1);
         if (unlikely(!edge)) {
            lower->reason = "out of memory recording Apple9 phi incoming edge";
            return false;
         }
         *edge = (struct apple9_phi_edge){
            .phi_vreg = lower->ssa_to_vreg[key],
            .pred = pred_blk,
            .value = value,
         };
      }
   }

   return true;
}

/* Build the logical CFG and populate every canonical VIR_PHI's predecessor
 * operand slots directly in block->cfg_preds[] order. */
bool
apple9_finalize_phis(struct apple9_dag_lower *lower)
{
   struct agx_apple9_vir_program *program = &lower->program;
   if (!agx_apple9_vir_build_logical_cfg(program)) {
      lower->reason = "out of memory building Apple9 logical CFG";
      return false;
   }
   if (!lower->has_phis)
      return true;

   struct agx_apple9_vir_instr **phi_by_value =
      calloc(MAX2(program->value_count, 1), sizeof(*phi_by_value));
   if (!phi_by_value) {
      program->oom = true;
      lower->reason = "out of memory wiring Apple9 phi operands";
      return false;
   }

   bool ok = true;
   agx_apple9_foreach_block(program, blk) {
      agx_apple9_foreach_instr_in_block(blk, ins) {
         if (ins->op != AGX_APPLE9_VIR_PHI)
            continue;
         if (ins->dest >= program->value_count) {
            lower->reason = "Apple9 phi has an invalid SSA destination";
            ok = false;
            goto done;
         }
         phi_by_value[ins->dest] = ins;
         unsigned num_preds = blk->cfg_active ? blk->num_cfg_preds : 0;
         if (!agx_apple9_vir_phi_alloc_srcs(ins, num_preds)) {
            program->oom = true;
            lower->reason = "out of memory allocating Apple9 phi operands";
            ok = false;
            goto done;
         }
      }
   }

   util_dynarray_foreach(&lower->phi_edges, struct apple9_phi_edge, edge) {
      if (edge->phi_vreg >= program->value_count) {
         lower->reason = "Apple9 phi edge references an invalid phi";
         ok = false;
         goto done;
      }
      struct agx_apple9_vir_instr *phi = phi_by_value[edge->phi_vreg];
      if (!phi) {
         lower->reason = "Apple9 phi edge references a missing phi";
         ok = false;
         goto done;
      }
      struct agx_apple9_block *phi_blk = agx_apple9_instr_block(phi);
      if (!edge->pred || !phi_blk || !phi_blk->cfg_active ||
          !edge->pred->cfg_active)
         continue;
      unsigned pred_idx = agx_apple9_block_pred_index(phi_blk, edge->pred);
      if (pred_idx == UINT_MAX) {
         lower->reason = "Apple9 phi incoming block is not a CFG predecessor";
         ok = false;
         goto done;
      }
      *agx_apple9_vir_src_ptr(phi, pred_idx) = edge->value;
   }

   agx_apple9_foreach_block(program, blk) {
      if (!blk->cfg_active)
         continue;
      agx_apple9_foreach_instr_in_block(blk, ins) {
         if (ins->op != AGX_APPLE9_VIR_PHI)
            continue;
         const unsigned nr_srcs = agx_apple9_vir_nr_srcs(ins);
         for (unsigned s = 0; s < nr_srcs; ++s) {
            if (agx_apple9_vir_src(ins, s) == AGX_APPLE9_VREG_INVALID) {
               lower->reason = "Apple9 phi is missing an incoming predecessor value";
               ok = false;
               goto done;
            }
         }
      }
   }

   agx_apple9_invalidate_uses(program);

done:
   free(phi_by_value);
   return ok;
}


static bool
apple9_emit_loop_mask_op(struct apple9_dag_lower *lower,
                         enum agx_apple9_vir_opcode op,
                         enum agx_apple9_encoding encoding, uint32_t immediate,
                         const char *failure)
{
   const bool ok = agx_apple9_vir_emit_side_effect(
      &lower->program, op, encoding, NULL, 0, immediate);
   if (ok)
      lower->cache.zero_vreg = AGX_APPLE9_VREG_INVALID;
   if (!ok)
      lower->reason = failure;
   return ok;
}

static bool
apple9_emit_loop_backedge(struct apple9_dag_lower *lower,
                          struct agx_apple9_block *header)
{
   if (!a9_branch(&lower->program, AGX_APPLE9_VIR_JMP_EXEC_ANY,
                  AGX_APPLE9_ENC_JMP_EXEC_ANY, header)) {
      lower->reason = "out of memory emitting an Apple9 loop backedge";
      return false;
   }
   return true;
}

static bool
apple9_emit_loop(struct apple9_dag_lower *lower, struct util_dynarray *stores,
                 nir_loop *loop)
{
   nir_cf_node *previous = nir_cf_node_prev(&loop->cf_node);
   nir_cf_node *next = nir_cf_node_next(&loop->cf_node);
   if (previous == NULL || previous->type != nir_cf_node_block ||
       next == NULL || next->type != nir_cf_node_block) {
      lower->reason = "Apple9 loop lacks structured entry or exit blocks";
      return false;
   }

   nir_block *entry = nir_cf_node_as_block(previous);
   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   nir_block *exit = nir_cf_node_as_block(next);

   if (apple9_block_has_phi(header)) {
      if (!apple9_prepare_phis(lower, header) ||
          !apple9_emit_phi_copies_for_edge(lower, header, entry))
         return false;
   }
   if (apple9_block_has_phi(exit) && !apple9_prepare_phis(lower, exit))
      return false;

   /* Match Apple8's structured-loop architecture: the complete NIR body is
    * one implicit loop. Explicit break edges update or unwind the Apple9 loop
    * mask, and JMP_EXEC_ANY repeats while that mask still contains lanes.
    * There is no backend-recognized source-level top/bottom test.
    *
    * At top level the hardware supplies the initial loop mask implicitly,
    * matching native bottom-tested loops. A nested loop must save the
    * enclosing lane population in an explicit loop scope. */
   if (lower->mask_depth > 0 &&
       !apple9_emit_loop_mask_op(lower, AGX_APPLE9_VIR_LOOP_MASK_PUSH,
                                 AGX_APPLE9_ENC_LOOP_MASK_PUSH, 0,
                                 "out of memory emitting an Apple9 loop-mask push"))
      return false;
   ++lower->mask_depth;

   struct agx_apple9_block *header_block = lower->nir_blocks[header->index];
   struct agx_apple9_block *exit_block = agx_apple9_block_create(&lower->program);
   if (!header_block || !exit_block) {
      lower->reason = "out of memory creating Apple9 loop blocks";
      return false;
   }
   agx_apple9_block_begin(&lower->program, header_block);
   struct apple9_loop_context context = {
      .parent = lower->loop,
      .nir = loop,
      .exit = exit,
      .exit_block = exit_block,
      .mask_depth = lower->mask_depth,
   };
   lower->loop = &context;

   if (!apple9_emit_cf_list(lower, stores, &loop->body))
      return false;

   if (apple9_block_reaches(latch, header)) {
      if (apple9_block_has_phi(header) &&
          !apple9_emit_phi_copies_for_edge(lower, header, latch))
         return false;
      if (!apple9_emit_loop_backedge(lower, header_block))
         return false;
   }

   lower->loop = context.parent;

   agx_apple9_block_begin(&lower->program, exit_block);

   if (!apple9_emit_loop_mask_op(lower, AGX_APPLE9_VIR_LOOP_MASK_POP,
                                 AGX_APPLE9_ENC_LOOP_MASK_POP, 0,
                                 "out of memory emitting an Apple9 loop-mask pop"))
      return false;
   assert(lower->mask_depth > 0);
   --lower->mask_depth;
   /* Place a single-exit direct break block right after LOOP_MASK_POP so any
    * spill/reload edge coupling inserted by RA executes once all exiting lanes
    * have been restored, rather than under the post-update continuing mask. */
   if (context.deferred_break_block)
      agx_apple9_block_begin(&lower->program, context.deferred_break_block);
   return true;
}

/* Estimated issue cost of a structured arm, weighted as for the common
 * backend's forward-branch heuristic: memory, texture, and loop operations
 * stand in for their latency so empty-mask warps skip loops and heavy arms. */
static unsigned
apple9_cf_list_cost(struct exec_list *list);

static unsigned
apple9_cf_node_cost(nir_cf_node *node)
{
   unsigned cost = 0;
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex) {
            cost += 50;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_image_load_apple9_agx)
               cost += 50;
            else if (op == nir_intrinsic_barrier ||
                     op == nir_intrinsic_demote ||
                     op == nir_intrinsic_demote_if ||
                     op == nir_intrinsic_terminate ||
                     op == nir_intrinsic_terminate_if)
               cost += 20;
            else
               cost += 10;
         } else if (instr->type == nir_instr_type_alu) {
            cost += 1;
         }
      }
      break;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      cost += apple9_cf_list_cost(&nif->then_list);
      cost += apple9_cf_list_cost(&nif->else_list);
      break;
   }
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      cost += 20 + apple9_cf_list_cost(&loop->body);
      break;
   }
   default:
      break;
   }
   return cost;
}

static unsigned
apple9_cf_list_cost(struct exec_list *list)
{
   unsigned cost = 0;
   foreach_list_typed(nir_cf_node, node, node, list)
      cost += apple9_cf_node_cost(node);
   return cost;
}

/* Beyond this cost, an arm is skipped when no lane executes it. */
#define APPLE9_SKIP_COST 19

/* Skip an arm with no active lanes by jumping to a block that begins with the
 * following mask operation. An arm executed with an empty mask writes no
 * lane, so the logical CFG remains exact for allocation; the physical
 * scheduler follows the jump edge for pending results. */
static bool
apple9_emit_skip(struct apple9_dag_lower *lower, struct exec_list *arm,
                 struct agx_apple9_block **target)
{
   *target = NULL;
   if (lower->object_region || apple9_cf_list_cost(arm) <= APPLE9_SKIP_COST)
      return true;
   *target = agx_apple9_block_create(&lower->program);
   if (!*target ||
       !a9_branch(&lower->program, AGX_APPLE9_VIR_JMP_EXEC_NONE,
                  AGX_APPLE9_ENC_JMP_EXEC_NONE, *target)) {
      lower->reason = "out of memory emitting an Apple9 forward branch";
      return false;
   }
   return true;
}

/* Check whether an if/else directly inside a loop is a pure conditional break
 * (one arm is a single block containing only nir_jump_break, the other arm is
 * a single empty block). */
bool
apple9_is_trivial_loop_break_if(nir_if *nif, bool *then_breaks)
{
   nir_block *first_then = nir_if_first_then_block(nif);
   nir_block *last_then = nir_if_last_then_block(nif);
   nir_block *first_else = nir_if_first_else_block(nif);
   nir_block *last_else = nir_if_last_else_block(nif);
   if (first_then != last_then || first_else != last_else)
      return false;

   if (exec_list_is_singular(&last_then->instr_list) &&
       nir_block_ends_in_break(last_then) &&
       exec_list_is_empty(&last_else->instr_list)) {
      *then_breaks = true;
      return true;
   }
   if (exec_list_is_singular(&last_else->instr_list) &&
       nir_block_ends_in_break(last_else) &&
       exec_list_is_empty(&last_then->instr_list)) {
      *then_breaks = false;
      return true;
   }
   return false;
}

/* Direct loop-mask update lowering for `if (cond) break;` directly inside a
 * single-exit loop (at the loop's own mask depth) when the loop exit has a
 * single predecessor and the merge block has no phis. Replaces EXEC_MASK_PUSH
 * + MOV 0 + PREDICATE_COMPARE(0==0) + BREAK_MASK_UNWIND + EXEC_MASK_POP with a
 * single 4-byte LOOP_MASK_UPDATE.
 *
 * Requiring a single-exit loop (nir_block_num_preds(exit) == 1) guarantees
 * RA cannot introduce synthetic exit join phis, and deferring `break_block`
 * placement until right after LOOP_MASK_POP guarantees any RA/spill edge
 * coupling placed in `break_block` runs with all exiting lanes restored. */
static bool
apple9_try_emit_direct_loop_break(struct apple9_dag_lower *lower, nir_if *nif,
                                  nir_block *merge, bool *handled)
{
   *handled = false;
   if (lower->object_region || lower->loop == NULL ||
       lower->mask_depth != lower->loop->mask_depth ||
       lower->loop->deferred_break_block != NULL ||
       nir_block_num_preds(lower->loop->exit) != 1 ||
       apple9_block_has_phi(lower->loop->exit) ||
       apple9_block_has_phi(merge))
      return true;

   bool then_breaks = false;
   if (!apple9_is_trivial_loop_break_if(nif, &then_breaks))
      return true;

   nir_block *break_nir =
      then_breaks ? nir_if_last_then_block(nif) : nir_if_last_else_block(nif);
   nir_block *cont_nir =
      then_breaks ? nir_if_last_else_block(nif) : nir_if_last_then_block(nif);
   struct agx_apple9_block *break_block = lower->nir_blocks[break_nir->index];
   struct agx_apple9_block *cont_block = lower->nir_blocks[cont_nir->index];
   if (!break_block || !cont_block || break_block->placed || cont_block->placed)
      return true;

   *handled = true;

   bool invert_push = false;
   if (!apple9_emit_if_predicate(lower, nif, &invert_push))
      return false;

   /* apple9_emit_if_predicate computes p0 such that (invert_push ? !p0 : p0)
    * equals nif->condition. LOOP_MASK_UPDATE keeps lanes where its selected
    * predicate is true (the continuing lanes), so invert when the break arm
    * corresponds to the true condition. */
   const bool update_invert = then_breaks ? !invert_push : invert_push;
   const uint32_t update_imm =
      AGX_APPLE9_LOOP_MASK_PREDICATE(0) |
      (update_invert ? AGX_APPLE9_LOOP_MASK_INVERT : 0);
   if (!apple9_emit_loop_mask_op(lower, AGX_APPLE9_VIR_LOOP_MASK_UPDATE,
                                 AGX_APPLE9_ENC_LOOP_MASK_UPDATE, update_imm,
                                 "out of memory emitting an Apple9 loop-mask update"))
      return false;

   /* For an early break with non-trivial work remaining in the loop body, skip
    * directly to LOOP_MASK_POP when all lanes have exited. For a bottom-tested
    * latch (empty tail before JMP_EXEC_ANY), fall straight through to the
    * backedge. */
   unsigned remaining_cost = 0;
   for (nir_cf_node *n = nir_cf_node_next(&nif->cf_node); n;
        n = nir_cf_node_next(n))
      remaining_cost += apple9_cf_node_cost(n);
   if (remaining_cost > APPLE9_SKIP_COST &&
       !a9_branch(&lower->program, AGX_APPLE9_VIR_JMP_EXEC_NONE,
                  AGX_APPLE9_ENC_JMP_EXEC_NONE, lower->loop->exit_block)) {
      lower->reason = "out of memory emitting an Apple9 loop exit skip";
      return false;
   }

   /* Defer `break_block` until immediately after LOOP_MASK_POP and place
    * `cont_block` immediately in the loop body so logical CFG and active-lane
    * masks both remain exact even under spilling. */
   lower->loop->deferred_break_block = break_block;
   agx_apple9_block_begin(&lower->program, cont_block);
   return true;
}

static bool
apple9_emit_if(struct apple9_dag_lower *lower, struct util_dynarray *stores,
               nir_if *nif)
{
   nir_cf_node *next = nir_cf_node_next(&nif->cf_node);
   if (next == NULL || next->type != nir_cf_node_block) {
      lower->reason = "Apple9 if/else has no structured merge block";
      return false;
   }

   nir_block *merge = nir_cf_node_as_block(next);
   bool direct_break_handled = false;
   if (!apple9_try_emit_direct_loop_break(lower, nif, merge,
                                          &direct_break_handled))
      return false;
   if (direct_break_handled)
      return true;
   const bool has_phis = apple9_block_has_phi(merge);
   /* Preserve both NIR predecessor blocks. The shared allocator can insert
    * edge copies even when an arm has no selected arithmetic. */
   if (has_phis && !apple9_prepare_phis(lower, merge))
      return false;

   bool invert_push = false;
   struct agx_apple9_block *else_target, *pop_target;
   if (!apple9_emit_if_predicate(lower, nif, &invert_push) ||
       !apple9_emit_exec_mask(lower, true, invert_push) ||
       !apple9_emit_skip(lower, &nif->then_list, &else_target))
      return false;
   ++lower->mask_depth;

   nir_block *then_pred = apple9_cf_list_last_block(&nif->then_list);
   nir_block *else_pred = apple9_cf_list_last_block(&nif->else_list);
   if (!apple9_emit_cf_list(lower, stores, &nif->then_list) ||
       (has_phis && apple9_block_reaches(then_pred, merge) &&
        !apple9_emit_phi_copies_for_edge(lower, merge, then_pred)))
      return false;

   if (else_target)
      agx_apple9_block_begin(&lower->program, else_target);
   if (!apple9_emit_exec_mask_else(lower) ||
       !apple9_emit_skip(lower, &nif->else_list, &pop_target) ||
       !apple9_emit_cf_list(lower, stores, &nif->else_list) ||
       (has_phis && apple9_block_reaches(else_pred, merge) &&
        !apple9_emit_phi_copies_for_edge(lower, merge, else_pred)))
      return false;

   if (pop_target)
      agx_apple9_block_begin(&lower->program, pop_target);
   if (!apple9_emit_exec_mask(lower, false, false))
      return false;
   assert(lower->mask_depth > 0);
   --lower->mask_depth;
   return true;
}

/* Apple9's mask operations address a recursive hardware mask structure.
 * Mirror NIR directly: emit each structured block, if, or loop in program
 * order while keeping stable blocks and explicit phi predecessor uses. */
bool
apple9_emit_cf_list(struct apple9_dag_lower *lower,
                    struct util_dynarray *stores, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         struct agx_apple9_block *block =
            lower->nir_blocks[nir_cf_node_as_block(node)->index];
         /* Closed callees cannot have PHIs, jumps or escaping SSA. Select
          * their ordinary structured masks into one conservative RA block;
          * the reconverged last NIR block owns its outgoing caller edges. */
         if (lower->object_region)
            lower->program.current_block->nir_exit = nir_cf_node_as_block(node);
         else if (!block->placed)
            agx_apple9_block_begin(&lower->program, block);
         if (lower->zs_release_pending && !lower->loop_depth) {
            lower->zs_release_pending = false;
            if (!apple9_emit_zs_release(lower))
               return false;
         }
         if (!apple9_emit_block(lower, stores, nir_cf_node_as_block(node)))
            return false;
         break;
      }
      case nir_cf_node_if:
         if (!apple9_hoist_tile_access_for_cf(lower, node))
            return false;
         if (!apple9_emit_if(lower, stores, nir_cf_node_as_if(node)))
            return false;
         break;
      case nir_cf_node_loop:
         if (!apple9_hoist_tile_access_for_cf(lower, node))
            return false;
         lower->loop_depth++;
         if (!apple9_emit_loop(lower, stores, nir_cf_node_as_loop(node)))
            return false;
         lower->loop_depth--;
         break;
      default:
         lower->reason = "Apple9 compiler requires structured control flow";
         return false;
      }
   }

   return true;
}
