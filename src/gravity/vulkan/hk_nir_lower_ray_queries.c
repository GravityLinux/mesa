/*
 * Copyright 2026 Gravity Linux contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Lower VK_KHR_ray_query (including VK_KHR_ray_tracing_position_fetch and
 * VK_KHR_ray_tracing_maintenance1) to traversal of our G17G 8-wide BVH
 * format (agx_rt.h) using libagx OpenCL C helpers (rt_traverse.cl).
 */

#include "hk_shader.h"
#include "hk_rt_hw.h"
#include "hk_rt_pipeline.h"

#include "agx_rt.h"
#include "libagx.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/spirv.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"

#define HK_RT_MAX_STACK      64
#define HK_RT_STACK_BLAS_END 0xfffffffbu

enum hk_rq_intersection_type {
   HK_RQ_ISECT_NONE = 0,
   HK_RQ_ISECT_TRIANGLE = 1,
   HK_RQ_ISECT_AABB = 2,
};

enum hk_rq_isec_field {
   HK_RQ_ISEC_PRIMITIVE_ADDR,
   HK_RQ_ISEC_PRIMITIVE_ID,
   HK_RQ_ISEC_GEOMETRY_ID,
   HK_RQ_ISEC_INSTANCE_ADDR,
   HK_RQ_ISEC_OPTIONS_SBT,
   HK_RQ_ISEC_TYPE,
   HK_RQ_ISEC_OPAQUE,
   HK_RQ_ISEC_FRONTFACE,
   HK_RQ_ISEC_BARYCENTRICS,
   HK_RQ_ISEC_T,
   HK_RQ_ISEC_FIELD_COUNT,
};

enum hk_rq_field {
   HK_RQ_ROOT_BVH_BASE,
   HK_RQ_FLAGS,
   HK_RQ_CULL_MASK,
   HK_RQ_ORIGIN,
   HK_RQ_TMIN,
   HK_RQ_DIRECTION,
   HK_RQ_INCOMPLETE,
   HK_RQ_CANDIDATE,
   HK_RQ_CLOSEST,
   HK_RQ_TRAV_BVH_BASE,
   HK_RQ_TRAV_BVH_KIND,
   HK_RQ_TRAV_ORIGIN,
   HK_RQ_TRAV_DIRECTION,
   HK_RQ_TRAV_INST_ADDR,
   HK_RQ_TRAV_OPTIONS_SBT,
   HK_RQ_STACK_PTR,
   HK_RQ_STACK,
   HK_RQ_FIELD_COUNT,
};

static const struct glsl_type *
hk_get_isec_type(void)
{
   struct glsl_struct_field fields[HK_RQ_ISEC_FIELD_COUNT];
#define F(id, ty, nm)    fields[HK_RQ_ISEC_##id] = (struct glsl_struct_field){ .type = (ty), .name = (nm) }
   F(PRIMITIVE_ADDR, glsl_uint64_t_type(), "primitive_addr");
   F(PRIMITIVE_ID, glsl_uint_type(), "primitive_id");
   F(GEOMETRY_ID, glsl_uint_type(), "geometry_id");
   F(INSTANCE_ADDR, glsl_uint64_t_type(), "instance_addr");
   F(OPTIONS_SBT, glsl_uint_type(), "options_sbt");
   F(TYPE, glsl_uint_type(), "type");
   F(OPAQUE, glsl_bool_type(), "opaque");
   F(FRONTFACE, glsl_bool_type(), "frontface");
   F(BARYCENTRICS, glsl_vec2_type(), "barycentrics");
   F(T, glsl_float_type(), "t");
#undef F
   return glsl_struct_type(fields, HK_RQ_ISEC_FIELD_COUNT, "hk_rq_isec", false);
}

static const struct glsl_type *
hk_get_rq_type(bool with_stack)
{
   struct glsl_struct_field fields[HK_RQ_FIELD_COUNT];
   const struct glsl_type *isec_type = hk_get_isec_type();
#define F(id, ty, nm)    fields[HK_RQ_##id] = (struct glsl_struct_field){ .type = (ty), .name = (nm) }
   F(ROOT_BVH_BASE, glsl_uint64_t_type(), "root_bvh_base");
   F(FLAGS, glsl_uint_type(), "flags");
   F(CULL_MASK, glsl_uint_type(), "cull_mask");
   F(ORIGIN, glsl_vec_type(3), "origin");
   F(TMIN, glsl_float_type(), "tmin");
   F(DIRECTION, glsl_vec_type(3), "direction");
   F(INCOMPLETE, glsl_bool_type(), "incomplete");
   F(CANDIDATE, isec_type, "candidate");
   F(CLOSEST, isec_type, "closest");
   F(TRAV_BVH_BASE, glsl_uint64_t_type(), "trav_bvh_base");
   F(TRAV_BVH_KIND, glsl_uint_type(), "trav_bvh_kind");
   F(TRAV_ORIGIN, glsl_vec_type(3), "trav_origin");
   F(TRAV_DIRECTION, glsl_vec_type(3), "trav_direction");
   F(TRAV_INST_ADDR, glsl_uint64_t_type(), "trav_inst_addr");
   F(TRAV_OPTIONS_SBT, glsl_uint_type(), "trav_options_sbt");
   F(STACK_PTR, glsl_uint_type(), "stack_ptr");
   if (with_stack)
      F(STACK, glsl_array_type(glsl_uint_type(), HK_RT_MAX_STACK, 0), "stack");
#undef F
   return glsl_struct_type(fields, with_stack ? HK_RQ_FIELD_COUNT : HK_RQ_STACK,
                           with_stack ? "hk_ray_query" : "hk_ray_query_slim", false);
}

static const struct glsl_type *
hk_wrap_array_type(const struct glsl_type *src_type, const struct glsl_type *elem_type)
{
   if (glsl_type_is_array(src_type)) {
      return glsl_array_type(
         hk_wrap_array_type(glsl_get_array_element(src_type), elem_type),
         glsl_get_length(src_type), 0);
   }
   return elem_type;
}

static nir_deref_instr *
hk_lower_rq_deref(nir_builder *b, nir_deref_instr *opaque_deref,
                  nir_variable *var)
{
   if (opaque_deref->deref_type != nir_deref_type_array)
      return nir_build_deref_var(b, var);

   nir_deref_instr *outer =
      hk_lower_rq_deref(b, nir_deref_instr_parent(opaque_deref), var);
   return nir_build_deref_array(b, outer, opaque_deref->arr.index.ssa);
}

#define rq_deref(b, rq, field) nir_build_deref_struct(b, rq, HK_RQ_##field)
#define rq_load(b, rq, field)  nir_load_deref(b, rq_deref(b, rq, field))
#define rq_store(b, rq, field, val)                                                nir_store_deref(b, rq_deref(b, rq, field), val,                                                 BITFIELD_MASK((val)->num_components))

#define isec_deref(b, isec, field)                                                 nir_build_deref_struct(b, isec, HK_RQ_ISEC_##field)
#define isec_load(b, isec, field) nir_load_deref(b, isec_deref(b, isec, field))
#define isec_store(b, isec, field, val)                                            nir_store_deref(b, isec_deref(b, isec, field), val,                                             BITFIELD_MASK((val)->num_components))

static void
copy_candidate_to_closest(nir_builder *b, nir_deref_instr *rq)
{
   nir_copy_deref(b, rq_deref(b, rq, CLOSEST), rq_deref(b, rq, CANDIDATE));
}

static void
push_stack(nir_builder *b, nir_deref_instr *rq, nir_def *global_stack_va,
           nir_def *val)
{
   nir_def *sp = rq_load(b, rq, STACK_PTR);
   nir_push_if(b, nir_ult_imm(b, sp, HK_RT_MAX_STACK));
   {
      if (global_stack_va) {
         nir_def *addr = nir_iadd(b, global_stack_va,
                                  nir_u2u64(b, nir_ishl_imm(b, sp, 2)));
         nir_store_global(b, val, addr, .align_mul = 4);
      } else {
         nir_deref_instr *elem =
            nir_build_deref_array(b, rq_deref(b, rq, STACK), sp);
         nir_store_deref(b, elem, val, 0x1);
      }
      rq_store(b, rq, STACK_PTR, nir_iadd_imm(b, sp, 1));
   }
   nir_pop_if(b, NULL);
}

static void
insert_terminate_on_first_hit(nir_builder *b, nir_deref_instr *rq,
                              bool break_loop)
{
   nir_def *terminate =
      nir_test_mask(b, rq_load(b, rq, FLAGS), SpvRayFlagsTerminateOnFirstHitKHRMask);
   nir_push_if(b, terminate);
   {
      rq_store(b, rq, INCOMPLETE, nir_imm_false(b));
      if (break_loop)
         nir_jump(b, nir_jump_break);
   }
   nir_pop_if(b, NULL);
}

struct hk_rq_var_info {
   nir_variable *orig;
   nir_function_impl *impl;
   nir_variable *lowered;
   bool needs_inst;
   bool needs_prim_meta;
   bool needs_t_bary_leaf;
   bool has_cand_ops;
   bool proceed_is_empty;
   bool always_opaque;
   bool fast_inline_sw;
};

static void
emit_rq_sw_traverse_loop(nir_builder *b, nir_deref_instr *rq,
                         nir_def *global_stack_va, bool inline_to_completion);

static bool
rq_block_is_empty(struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *n = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   if (n->type != nir_cf_node_block)
      return false;
   nir_block *blk = nir_cf_node_as_block(n);
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_jump &&
          nir_instr_as_jump(instr)->type == nir_jump_continue)
         continue;
      if (instr->type == nir_instr_type_load_const)
         continue;
      return false;
   }
   return true;
}

static bool
rq_block_is_break(struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *n = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   if (n->type != nir_cf_node_block)
      return false;
   nir_block *blk = nir_cf_node_as_block(n);
   bool saw_break = false;
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_jump &&
          nir_instr_as_jump(instr)->type == nir_jump_break) {
         saw_break = true;
         continue;
      }
      if (instr->type == nir_instr_type_load_const)
         continue;
      return false;
   }
   return saw_break;
}

static bool
rq_proceed_loop_is_empty(nir_intrinsic_instr *proceed_intr)
{
   nir_block *pblk = proceed_intr->instr.block;
   nir_cf_node *parent = pblk->cf_node.parent;
   if (!parent || parent->type != nir_cf_node_loop)
      return false;
   nir_loop *loop = nir_cf_node_as_loop(parent);
   bool saw_break = false;
   foreach_list_typed(nir_cf_node, node, node, &loop->body) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr == &proceed_intr->instr)
               continue;
            if (instr->type == nir_instr_type_deref ||
                instr->type == nir_instr_type_load_const)
               continue;
            if (instr->type == nir_instr_type_jump &&
                nir_instr_as_jump(instr)->type == nir_jump_continue)
               continue;
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_inot || alu->op == nir_op_b2i32 ||
                   alu->op == nir_op_mov)
                  continue;
            }
            return false;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_def *cond = nif->condition.ssa;
         bool inverted = false;
         if (cond != &proceed_intr->def) {
            if (nir_def_instr(cond)->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(cond));
               if (alu->op == nir_op_inot && alu->src[0].src.ssa == &proceed_intr->def)
                  inverted = true;
               else
                  return false;
            } else {
               return false;
            }
         }
         bool ok = inverted
            ? (rq_block_is_break(&nif->then_list) && rq_block_is_empty(&nif->else_list))
            : (rq_block_is_empty(&nif->then_list) && rq_block_is_break(&nif->else_list));
         if (!ok)
            return false;
         saw_break = true;
      } else {
         return false;
      }
   }
   return saw_break;
}

static void
lower_rq_initialize(nir_builder *b, nir_intrinsic_instr *instr,
                    nir_deref_instr *rq, bool use_hw_rt,
                    const struct hk_rq_var_info *info,
                    nir_variable *hw_claimed_as,
                    nir_variable *rt_stack_base,
                    nir_variable *rt_params_addr)
{
   nir_def *accel_struct = instr->src[1].ssa;
   nir_def *flags = instr->src[2].ssa;
   nir_def *cull_mask = nir_iand_imm(b, instr->src[3].ssa, 0xff);
   nir_def *origin = instr->src[4].ssa;
   nir_def *tmin = instr->src[5].ssa;
   nir_def *direction = instr->src[6].ssa;
   nir_def *tmax = instr->src[7].ssa;

   rq_store(b, rq, ROOT_BVH_BASE, accel_struct);
   rq_store(b, rq, FLAGS, flags);
   rq_store(b, rq, CULL_MASK, cull_mask);
   rq_store(b, rq, ORIGIN, origin);
   rq_store(b, rq, TMIN, tmin);
   rq_store(b, rq, DIRECTION, direction);

   nir_deref_instr *closest = rq_deref(b, rq, CLOSEST);
   isec_store(b, closest, T, tmax);
   isec_store(b, closest, TYPE, nir_imm_int(b, HK_RQ_ISECT_NONE));
   isec_store(b, closest, INSTANCE_ADDR, nir_imm_int64(b, 0));
   isec_store(b, closest, PRIMITIVE_ADDR, nir_imm_int64(b, 0));
   isec_store(b, closest, OPTIONS_SBT, nir_imm_int(b, 0));

   nir_deref_instr *cand = rq_deref(b, rq, CANDIDATE);
   isec_store(b, cand, TYPE, nir_imm_int(b, HK_RQ_ISECT_NONE));
   isec_store(b, cand, OPAQUE, nir_imm_false(b));

   nir_def *ray_valid = nir_iand(
      b, nir_iand(b, nir_ine_imm(b, accel_struct, 0), nir_fge(b, tmax, tmin)),
      nir_iand(
         b,
         nir_iand(b, nir_feq(b, nir_channel(b, origin, 0), nir_channel(b, origin, 0)),
                  nir_iand(b, nir_feq(b, nir_channel(b, origin, 1), nir_channel(b, origin, 1)),
                           nir_feq(b, nir_channel(b, origin, 2), nir_channel(b, origin, 2)))),
         nir_iand(b, nir_feq(b, nir_channel(b, direction, 0), nir_channel(b, direction, 0)),
                  nir_iand(b, nir_feq(b, nir_channel(b, direction, 1), nir_channel(b, direction, 1)),
                           nir_feq(b, nir_channel(b, direction, 2), nir_channel(b, direction, 2))))));

   nir_push_if(b, ray_valid);
   {
      nir_variable *v_need_sw =
         nir_local_variable_create(b->impl, glsl_bool_type(), "rq_need_sw");
      nir_store_var(b, v_need_sw, nir_imm_true(b), 0x1);

      if (use_hw_rt) {
         nir_variable *v_hw_ready =
            nir_local_variable_create(b->impl, glsl_bool_type(), "rq_hw_ready");
         if (hw_claimed_as) {
            nir_def *cached = nir_ieq(b, nir_load_var(b, hw_claimed_as), accel_struct);
            nir_store_var(b, v_hw_ready, cached, 0x1);
            nir_push_if(b, nir_inot(b, cached));
            {
               nir_def *tlas_ok = nir_ine_imm(
                  b,
                  libagx_rt_tlas_hw_ok(b, accel_struct,
                                       nir_imm_int(b, info->needs_inst ? 1u : 0u)),
                  0);
               nir_push_if(b, tlas_ok);
               {
                  nir_def *te_ok = hk_nir_rt_hw_claim_te(b, accel_struct, hw_claimed_as);
                  nir_store_var(b, v_hw_ready, te_ok, 0x1);
               }
               nir_pop_if(b, NULL);
            }
            nir_pop_if(b, NULL);
         } else {
            nir_store_var(b, v_hw_ready, nir_imm_false(b), 0x1);
            nir_def *tlas_ok = nir_ine_imm(
               b,
               libagx_rt_tlas_hw_ok(b, accel_struct,
                                    nir_imm_int(b, info->needs_inst ? 1u : 0u)),
               0);
            nir_push_if(b, tlas_ok);
            {
               nir_def *te_ok = hk_nir_rt_hw_claim_te(b, accel_struct, NULL);
               nir_store_var(b, v_hw_ready, te_ok, 0x1);
            }
            nir_pop_if(b, NULL);
         }

         nir_push_if(b, nir_load_var(b, v_hw_ready));
         {
            nir_def *hw_flags = flags;
            const bool empty_opaque = !info->has_cand_ops && info->proceed_is_empty;
            if (empty_opaque) {
               nir_def *is_op = nir_test_mask(b, flags, SpvRayFlagsOpaqueKHRMask);
               hw_flags = nir_bcsel(b, is_op,
                                    nir_ior_imm(b, flags, SpvRayFlagsSkipAABBsKHRMask),
                                    flags);
            }
            const bool guaranteed_no_cands = empty_opaque && info->always_opaque;
            uint32_t read_mask = 0;
            if (info->needs_t_bary_leaf || info->needs_prim_meta || info->needs_inst)
               read_mask |= HK_RT_HW_READ_T_BARY_LEAF;
            if (!guaranteed_no_cands)
               read_mask |= HK_RT_HW_READ_CAND_CNT;
            if (info->needs_inst)
               read_mask |= HK_RT_HW_READ_OBJ_RAY;

            struct hk_rt_hw_trace_result res = hk_nir_emit_rt_hw_trace(
               b, true, hw_flags, cull_mask, origin, tmin, direction, tmax,
               true, read_mask);
            nir_def *no_ovf =
               nir_ieq_imm(b, nir_iand_imm(b, res.status, HK_RT_HW_STATUS_OVERFLOW), 0);
            nir_def *no_cands = guaranteed_no_cands
               ? no_ovf
               : nir_iand(b, nir_ieq_imm(b, res.cand_cnt, 0), no_ovf);
            nir_push_if(b, no_cands);
            {
               nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, res.status, HK_RT_HW_STATUS_HIT_TRI), 0));
               {
                  isec_store(b, closest, TYPE, nir_imm_int(b, HK_RQ_ISECT_TRIANGLE));
                  if (read_mask & HK_RT_HW_READ_T_BARY_LEAF) {
                     nir_def *tri_idx = nir_bcsel(
                        b, nir_ine_imm(b, nir_iand_imm(b, res.status, HK_RT_HW_STATUS_TRI_B), 0),
                        nir_imm_int(b, 1), nir_imm_int(b, 0));
                     nir_def *is_front =
                        nir_ine_imm(b, nir_iand_imm(b, res.status, HK_RT_HW_STATUS_FRONT), 0);
                     nir_def *is_opaque =
                        nir_ine_imm(b, nir_iand_imm(b, res.status, HK_RT_HW_STATUS_OPAQUE), 0);
                     nir_def *prim_addr = nir_ior(b, res.leaf_va, nir_u2u64(b, tri_idx));

                     isec_store(b, closest, T, res.hit_t);
                     isec_store(b, closest, BARYCENTRICS,
                                nir_vec2(b, res.bary_u, res.bary_v));
                     isec_store(b, closest, FRONTFACE, is_front);
                     isec_store(b, closest, OPAQUE, is_opaque);
                     isec_store(b, closest, PRIMITIVE_ADDR, prim_addr);

                     if (info->needs_prim_meta) {
                        nir_def *prim_off = nir_iadd_imm(
                           b, nir_ishl_imm(b, tri_idx, 2),
                           offsetof(struct agx_rt_quad, prim));
                        nir_def *prim_word = nir_load_global(
                           b, 1, 32, nir_iadd(b, res.leaf_va, nir_u2u64(b, prim_off)),
                           .align_mul = 4);
                        nir_def *prim_id = nir_iand_imm(b, prim_word, 0x3fffffffu);
                        nir_def *geom_id = nir_iand_imm(
                           b,
                           nir_load_global(
                              b, 1, 32,
                              nir_iadd_imm(b, res.leaf_va,
                                           offsetof(struct agx_rt_quad, geometry)),
                              .align_mul = 4),
                           0x00ffffffu);
                        isec_store(b, closest, PRIMITIVE_ID, prim_id);
                        isec_store(b, closest, GEOMETRY_ID, geom_id);
                     }

                     if (info->needs_inst) {
                        nir_def *inst_va = libagx_rt_find_instance(
                           b, accel_struct, res.leaf_va, origin, direction,
                           res.obj_orig, res.obj_dir, cull_mask,
                           nir_imm_int(b, 1u));
                        isec_store(b, closest, INSTANCE_ADDR, inst_va);
                        nir_push_if(b, nir_ine_imm(b, inst_va, 0));
                        {
                           nir_def *opts = nir_load_global(
                              b, 1, 32,
                              nir_iadd_imm(b, inst_va,
                                           offsetof(struct agx_rt_instance, options_sbt)),
                              .align_mul = 4);
                           isec_store(b, closest, OPTIONS_SBT, opts);
                        }
                        nir_pop_if(b, NULL);
                     }
                  }
               }
               nir_pop_if(b, NULL);

               rq_store(b, rq, STACK_PTR, nir_imm_int(b, 0));
               rq_store(b, rq, INCOMPLETE, nir_imm_false(b));
               nir_store_var(b, v_need_sw, nir_imm_false(b), 0x1);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }

      nir_push_if(b, nir_load_var(b, v_need_sw));
      {
         nir_def *kind_p1 =
            libagx_rt_check_root(b, accel_struct, origin, direction, tmin, tmax);
         nir_push_if(b, nir_ine_imm(b, kind_p1, 0));
         {
            rq_store(b, rq, TRAV_BVH_BASE, accel_struct);
            rq_store(b, rq, TRAV_BVH_KIND, nir_iadd_imm(b, kind_p1, -1));
            rq_store(b, rq, TRAV_ORIGIN, origin);
            rq_store(b, rq, TRAV_DIRECTION, direction);
            rq_store(b, rq, TRAV_INST_ADDR, nir_imm_int64(b, 0));
            rq_store(b, rq, TRAV_OPTIONS_SBT, nir_imm_int(b, 0));
            rq_store(b, rq, STACK_PTR, nir_imm_int(b, 1));
            rq_store(b, rq, INCOMPLETE, nir_imm_true(b));

            if (info->fast_inline_sw) {
               nir_def *sbase = nir_load_var(b, rt_stack_base);
               nir_def *paddr = nir_load_var(b, rt_params_addr);
               nir_def *sstride = nir_load_global(
                  b, 1, 32,
                  nir_iadd_imm(b, paddr,
                               offsetof(struct hk_rt_dispatch_params, stack_stride)),
                  .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
               nir_def *gstack = nir_iadd(
                  b, sbase,
                  nir_u2u64(b, nir_iadd_imm(b, sstride, -(int32_t)(HK_RT_MAX_STACK * 4u))));
               nir_store_global(b, nir_imm_int(b, 0), gstack, .align_mul = 4);
               emit_rq_sw_traverse_loop(b, rq, gstack, true);
            } else {
               nir_deref_instr *s0 =
                  nir_build_deref_array_imm(b, rq_deref(b, rq, STACK), 0);
               nir_store_deref(b, s0, nir_imm_int(b, 0), 0x1);
            }
         }
         nir_push_else(b, NULL);
         {
            rq_store(b, rq, STACK_PTR, nir_imm_int(b, 0));
            rq_store(b, rq, INCOMPLETE, nir_imm_false(b));
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      rq_store(b, rq, STACK_PTR, nir_imm_int(b, 0));
      rq_store(b, rq, INCOMPLETE, nir_imm_false(b));
   }
   nir_pop_if(b, NULL);
}

static void
lower_rq_terminate(nir_builder *b, nir_deref_instr *rq)
{
   rq_store(b, rq, INCOMPLETE, nir_imm_false(b));
}

static void
lower_rq_confirm_intersection(nir_builder *b, nir_deref_instr *rq)
{
   copy_candidate_to_closest(b, rq);
   insert_terminate_on_first_hit(b, rq, false);
}

static void
lower_rq_generate_intersection(nir_builder *b, nir_intrinsic_instr *instr,
                               nir_deref_instr *rq)
{
   nir_deref_instr *closest = rq_deref(b, rq, CLOSEST);
   nir_def *hit_t = instr->src[1].ssa;
   nir_def *tmin = rq_load(b, rq, TMIN);
   nir_def *tmax = isec_load(b, closest, T);

   nir_push_if(b, nir_iand(b, nir_fge(b, tmax, hit_t), nir_fge(b, hit_t, tmin)));
   {
      copy_candidate_to_closest(b, rq);
      isec_store(b, closest, T, hit_t);
      insert_terminate_on_first_hit(b, rq, false);
   }
   nir_pop_if(b, NULL);
}

static void
emit_rq_sw_traverse_loop(nir_builder *b, nir_deref_instr *rq,
                         nir_def *global_stack_va, bool inline_to_completion)
{
   nir_push_if(b, rq_load(b, rq, INCOMPLETE));
   {
      nir_variable *break_var =
         nir_local_variable_create(b->impl, glsl_bool_type(), "rq_break");
      nir_store_var(b, break_var, nir_imm_false(b), 0x1);

      nir_push_loop(b);
      {
         nir_def *sp = rq_load(b, rq, STACK_PTR);
         nir_push_if(b, nir_ior(b, nir_load_var(b, break_var),
                                nir_ieq_imm(b, sp, 0)));
         {
            nir_push_if(b, nir_inot(b, nir_load_var(b, break_var)));
            {
               rq_store(b, rq, INCOMPLETE, nir_imm_false(b));
            }
            nir_pop_if(b, NULL);
            nir_jump(b, nir_jump_break);
         }
         nir_pop_if(b, NULL);

         nir_def *new_sp = nir_iadd_imm(b, sp, -1);
         rq_store(b, rq, STACK_PTR, new_sp);
         nir_def *entry = global_stack_va
            ? nir_load_global(b, 1, 32,
                              nir_iadd(b, global_stack_va,
                                       nir_u2u64(b, nir_ishl_imm(b, new_sp, 2))),
                              .align_mul = 4)
            : nir_load_deref(
                 b, nir_build_deref_array(b, rq_deref(b, rq, STACK), new_sp));

         /* Popped BLAS exit sentinel: restore TLAS traversal state. */
         nir_push_if(b, nir_ieq_imm(b, entry, HK_RT_STACK_BLAS_END));
         {
            rq_store(b, rq, TRAV_BVH_BASE, rq_load(b, rq, ROOT_BVH_BASE));
            rq_store(b, rq, TRAV_BVH_KIND, nir_imm_int(b, AGX_RT_INSTANCES));
            rq_store(b, rq, TRAV_ORIGIN, rq_load(b, rq, ORIGIN));
            rq_store(b, rq, TRAV_DIRECTION, rq_load(b, rq, DIRECTION));
            rq_store(b, rq, TRAV_INST_ADDR, nir_imm_int64(b, 0));
            rq_store(b, rq, TRAV_OPTIONS_SBT, nir_imm_int(b, 0));
         }
         nir_push_else(b, NULL);
         {
            nir_def *tag = nir_iand_imm(b, entry, 3);
            nir_def *bvh_base = rq_load(b, rq, TRAV_BVH_BASE);
            nir_def *bvh_kind = rq_load(b, rq, TRAV_BVH_KIND);
            nir_def *t_orig = rq_load(b, rq, TRAV_ORIGIN);
            nir_def *t_dir = rq_load(b, rq, TRAV_DIRECTION);
            nir_def *tmin = rq_load(b, rq, TMIN);
            nir_def *tmax = isec_load(b, rq_deref(b, rq, CLOSEST), T);
            nir_def *flags = rq_load(b, rq, FLAGS);

            nir_push_if(b, nir_ieq_imm(b, tag, 0));
            {
               /* Inner 8-wide B-node. */
               nir_def *node_off = nir_ushr_imm(b, entry, 2);
               nir_def *res = libagx_rt_eval_bnode(
                  b, bvh_base, node_off, bvh_kind, t_orig, t_dir, tmin, tmax,
                  flags);
               nir_def *packed = nir_channel(b, res, 0);
               nir_def *meta = nir_channel(b, res, 1);
               nir_def *hit_count = nir_iand_imm(b, meta, 0xff);
               nir_def *ninner = nir_iand_imm(b, nir_ushr_imm(b, meta, 8), 0xff);
               nir_def *block_numa = nir_channel(b, res, 2);
               nir_def *lbase_16 = nir_channel(b, res, 3);

               nir_def *lsz_16 = nir_bcsel(
                  b, nir_ieq_imm(b, bvh_kind, AGX_RT_TRIANGLES), nir_imm_int(b, 4),
                  nir_bcsel(b, nir_ieq_imm(b, bvh_kind, AGX_RT_AABBS),
                            nir_imm_int(b, 3), nir_imm_int(b, 8)));

               nir_variable *idx_var = nir_local_variable_create(
                  b->impl, glsl_uint_type(), "bnode_push_idx");
               nir_store_var(b, idx_var, nir_imm_int(b, 0), 0x1);

               nir_push_loop(b);
               {
                  nir_def *idx = nir_load_var(b, idx_var);
                  nir_push_if(b, nir_uge(b, idx, hit_count));
                  {
                     nir_jump(b, nir_jump_break);
                  }
                  nir_pop_if(b, NULL);
                  nir_store_var(b, idx_var, nir_iadd_imm(b, idx, 1), 0x1);

                  nir_def *slot = nir_iand_imm(
                     b, nir_ushr(b, packed, nir_ishl_imm(b, idx, 2)), 0xf);

                  nir_push_if(b, nir_ult(b, slot, ninner));
                  {
                     nir_def *child_off = nir_iadd(b, block_numa, slot);
                     push_stack(b, rq, global_stack_va, nir_ishl_imm(b, child_off, 2));
                  }
                  nir_push_else(b, NULL);
                  {
                     nir_def *node_va =
                        nir_iadd(b, bvh_base, nir_ishl_imm(b, nir_u2u64(b, node_off), 6));
                     nir_def *slot_va =
                        nir_iadd(b, node_va, nir_u2u64(b, nir_ishl_imm(b, slot, 3)));
                     nir_def *w0 = nir_load_global(b, 1, 32, slot_va, .align_mul = 4);
                     nir_def *ref = nir_iand_imm(b, nir_ushr_imm(b, w0, 16), 0x3f);
                     nir_def *j0 = nir_iand_imm(b, ref, 15);
                     nir_def *cnt = nir_ushr_imm(b, ref, 4);

                     /* Push second leaf first when cnt == 2 so j0 pops first. */
                     nir_push_if(b, nir_ieq_imm(b, cnt, 2));
                     {
                        nir_def *off1 =
                           nir_iadd(b, lbase_16,
                                    nir_imul(b, nir_iadd_imm(b, j0, 1), lsz_16));
                        push_stack(b, rq, global_stack_va, nir_ior_imm(b, nir_ishl_imm(b, off1, 2), 1));
                     }
                     nir_pop_if(b, NULL);

                     nir_def *off0 = nir_iadd(b, lbase_16, nir_imul(b, j0, lsz_16));
                     push_stack(b, rq, global_stack_va, nir_ior_imm(b, nir_ishl_imm(b, off0, 2), 1));
                  }
                  nir_pop_if(b, NULL);
               }
               nir_pop_loop(b, NULL);
            }
            nir_push_else(b, NULL);
            {
               /* Leaf record at 16-byte unit offset (entry >> 2). */
               nir_def *leaf_va = nir_iadd(
                  b, bvh_base, nir_ishl_imm(b, nir_u2u64(b, nir_ushr_imm(b, entry, 2)), 4));

               nir_push_if(b, nir_ieq_imm(b, bvh_kind, AGX_RT_INSTANCES));
               {
                  /* TLAS instance leaf. */
                  nir_def *inst_mask = nir_load_global(
                     b, 1, 32,
                     nir_iadd_imm(b, leaf_va, offsetof(struct agx_rt_instance, mask)),
                     .align_mul = 4);
                  nir_def *mask_ok =
                     nir_ine_imm(b, nir_iand(b, rq_load(b, rq, CULL_MASK), inst_mask), 0);

                  nir_push_if(b, mask_ok);
                  {
                     nir_def *blas_va = nir_load_global(
                        b, 1, 64,
                        nir_iadd_imm(b, leaf_va, offsetof(struct agx_rt_instance, blas_va)),
                        .align_mul = 8);
                     nir_def *options_sbt = nir_load_global(
                        b, 1, 32,
                        nir_iadd_imm(b, leaf_va, offsetof(struct agx_rt_instance, options_sbt)),
                        .align_mul = 4);

                     nir_def *w_orig = rq_load(b, rq, ORIGIN);
                     nir_def *w_dir = rq_load(b, rq, DIRECTION);
                     nir_def *o_orig = nir_trim_vector(
                        b, libagx_rt_xform_ray(b, leaf_va, w_orig, nir_imm_int(b, 1)), 3);
                     nir_def *o_dir = nir_trim_vector(
                        b, libagx_rt_xform_ray(b, leaf_va, w_dir, nir_imm_int(b, 0)), 3);

                     nir_def *bkind_p1 =
                        libagx_rt_check_root(b, blas_va, o_orig, o_dir, tmin, tmax);

                     nir_push_if(b, nir_ine_imm(b, bkind_p1, 0));
                     {
                        push_stack(b, rq, global_stack_va, nir_imm_int(b, HK_RT_STACK_BLAS_END));
                        push_stack(b, rq, global_stack_va, nir_imm_int(b, 0));
                        rq_store(b, rq, TRAV_BVH_BASE, blas_va);
                        rq_store(b, rq, TRAV_BVH_KIND, nir_iadd_imm(b, bkind_p1, -1));
                        rq_store(b, rq, TRAV_ORIGIN, o_orig);
                        rq_store(b, rq, TRAV_DIRECTION, o_dir);
                        rq_store(b, rq, TRAV_INST_ADDR, leaf_va);
                        rq_store(b, rq, TRAV_OPTIONS_SBT, options_sbt);
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_pop_if(b, NULL);
               }
               nir_push_else(b, NULL);
               {
                  nir_push_if(b, nir_ieq_imm(b, bvh_kind, AGX_RT_TRIANGLES));
                  {
                     /* Quad leaf: tag 1 = Triangle A (tri_idx=0), tag 2 = Triangle B (tri_idx=1). */
                     nir_def *tri_idx =
                        nir_bcsel(b, nir_ieq_imm(b, tag, 2), nir_imm_int(b, 1), nir_imm_int(b, 0));
                     nir_def *inst_opts = rq_load(b, rq, TRAV_OPTIONS_SBT);
                     nir_def *hit = libagx_rt_intersect_quad(
                        b, leaf_va, tri_idx, t_orig, t_dir, tmin, tmax, flags, inst_opts);
                     nir_def *hflags = nir_channel(b, hit, 3);

                     /* Queue Triangle B before potentially breaking on non-opaque Triangle A. */
                     nir_def *push_tri_b =
                        nir_iand(b, nir_ieq_imm(b, tri_idx, 0),
                                 nir_ine_imm(b, nir_iand_imm(b, hflags, 8), 0));
                     nir_push_if(b, push_tri_b);
                     {
                        push_stack(b, rq, global_stack_va, nir_ior_imm(b, nir_iand_imm(b, entry, ~3u), 2));
                     }
                     nir_pop_if(b, NULL);

                     nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, hflags, 1), 0));
                     {
                        nir_def *prim_off = nir_iadd_imm(
                           b, nir_ishl_imm(b, tri_idx, 2),
                           offsetof(struct agx_rt_quad, prim));
                        nir_def *prim_word = nir_load_global(
                           b, 1, 32, nir_iadd(b, leaf_va, nir_u2u64(b, prim_off)),
                           .align_mul = 4);
                        nir_def *prim_id = nir_iand_imm(b, prim_word, 0x3fffffffu);
                        nir_def *geom_id = nir_iand_imm(
                           b,
                           nir_load_global(
                              b, 1, 32,
                              nir_iadd_imm(b, leaf_va, offsetof(struct agx_rt_quad, geometry)),
                              .align_mul = 4),
                           0x00ffffffu);

                        nir_def *is_opaque = nir_ine_imm(b, nir_iand_imm(b, hflags, 2), 0);
                        nir_def *is_front = nir_ine_imm(b, nir_iand_imm(b, hflags, 4), 0);
                        nir_def *bary = nir_vec2(b, nir_channel(b, hit, 1), nir_channel(b, hit, 2));
                        nir_def *hit_t = nir_channel(b, hit, 0);
                        nir_def *prim_addr = nir_ior(b, leaf_va, nir_u2u64(b, tri_idx));

                        nir_deref_instr *cand = rq_deref(b, rq, CANDIDATE);
                        isec_store(b, cand, PRIMITIVE_ADDR, prim_addr);
                        isec_store(b, cand, PRIMITIVE_ID, prim_id);
                        isec_store(b, cand, GEOMETRY_ID, geom_id);
                        isec_store(b, cand, INSTANCE_ADDR, rq_load(b, rq, TRAV_INST_ADDR));
                        isec_store(b, cand, OPTIONS_SBT, inst_opts);
                        isec_store(b, cand, TYPE, nir_imm_int(b, HK_RQ_ISECT_TRIANGLE));
                        isec_store(b, cand, OPAQUE, is_opaque);
                        isec_store(b, cand, FRONTFACE, is_front);
                        isec_store(b, cand, BARYCENTRICS, bary);
                        isec_store(b, cand, T, hit_t);

                        nir_push_if(b, is_opaque);
                        {
                           copy_candidate_to_closest(b, rq);
                           nir_def *term = nir_test_mask(
                              b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
                           nir_push_if(b, term);
                           {
                              rq_store(b, rq, INCOMPLETE, nir_imm_false(b));
                              nir_store_var(b, break_var, nir_imm_true(b), 0x1);
                           }
                           nir_pop_if(b, NULL);
                        }
                        if (!inline_to_completion) {
                           nir_push_else(b, NULL);
                           {
                              nir_store_var(b, break_var, nir_imm_true(b), 0x1);
                           }
                           nir_pop_if(b, NULL);
                        } else {
                           nir_pop_if(b, NULL);
                        }
                     }
                     nir_pop_if(b, NULL);
                  }
                  if (!inline_to_completion) {
                  nir_push_else(b, NULL);
                  {
                     /* Procedural AABB box leaf. */
                     nir_def *inst_opts = rq_load(b, rq, TRAV_OPTIONS_SBT);
                     nir_def *hit = libagx_rt_intersect_box(
                        b, leaf_va, t_orig, t_dir, tmin, tmax, flags, inst_opts);

                     nir_push_if(b, nir_ine_imm(b, nir_channel(b, hit, 0), 0));
                     {
                        nir_deref_instr *cand = rq_deref(b, rq, CANDIDATE);
                        isec_store(b, cand, PRIMITIVE_ADDR, leaf_va);
                        isec_store(b, cand, PRIMITIVE_ID, nir_channel(b, hit, 2));
                        isec_store(b, cand, GEOMETRY_ID, nir_channel(b, hit, 3));
                        isec_store(b, cand, INSTANCE_ADDR, rq_load(b, rq, TRAV_INST_ADDR));
                        isec_store(b, cand, OPTIONS_SBT, inst_opts);
                        isec_store(b, cand, TYPE, nir_imm_int(b, HK_RQ_ISECT_AABB));
                        isec_store(b, cand, OPAQUE,
                                   nir_ine_imm(b, nir_channel(b, hit, 1), 0));
                        isec_store(b, cand, FRONTFACE, nir_imm_false(b));
                        isec_store(b, cand, BARYCENTRICS, nir_imm_vec2(b, 0.0f, 0.0f));
                        isec_store(b, cand, T, tmax);
                        nir_store_var(b, break_var, nir_imm_true(b), 0x1);
                     }
                     nir_pop_if(b, NULL);
                  }
                  }
                  nir_pop_if(b, NULL);
               }
               nir_pop_if(b, NULL);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
lower_rq_proceed(nir_builder *b, nir_deref_instr *rq,
                 const struct hk_rq_var_info *info)
{
   if (info->fast_inline_sw)
      return nir_imm_false(b);
   emit_rq_sw_traverse_loop(b, rq, NULL, false);
   return rq_load(b, rq, INCOMPLETE);
}

static nir_def *
lower_rq_load(nir_builder *b, nir_intrinsic_instr *instr, nir_deref_instr *rq)
{
   bool committed = nir_intrinsic_committed(instr);
   nir_deref_instr *isec =
      committed ? rq_deref(b, rq, CLOSEST) : rq_deref(b, rq, CANDIDATE);
   uint32_t column = nir_intrinsic_column(instr);

   switch (nir_intrinsic_ray_query_value(instr)) {
   case nir_ray_query_value_flags:
      return rq_load(b, rq, FLAGS);
   case nir_ray_query_value_tmin:
      return rq_load(b, rq, TMIN);
   case nir_ray_query_value_world_ray_origin:
      return rq_load(b, rq, ORIGIN);
   case nir_ray_query_value_world_ray_direction:
      return rq_load(b, rq, DIRECTION);
   case nir_ray_query_value_intersection_t:
      return isec_load(b, isec, T);
   case nir_ray_query_value_intersection_type: {
      nir_def *ty = isec_load(b, isec, TYPE);
      return committed ? ty : nir_iadd_imm(b, ty, -1);
   }
   case nir_ray_query_value_intersection_barycentrics:
      return isec_load(b, isec, BARYCENTRICS);
   case nir_ray_query_value_intersection_front_face:
      return isec_load(b, isec, FRONTFACE);
   case nir_ray_query_value_intersection_candidate_aabb_opaque:
      return nir_iand(
         b, isec_load(b, rq_deref(b, rq, CANDIDATE), OPAQUE),
         nir_ieq_imm(b, isec_load(b, rq_deref(b, rq, CANDIDATE), TYPE),
                     HK_RQ_ISECT_AABB));
   case nir_ray_query_value_intersection_geometry_index:
      return isec_load(b, isec, GEOMETRY_ID);
   case nir_ray_query_value_intersection_primitive_index:
      return isec_load(b, isec, PRIMITIVE_ID);
   case nir_ray_query_value_intersection_instance_sbt_index:
      return nir_iand_imm(b, nir_ushr_imm(b, isec_load(b, isec, OPTIONS_SBT), 4),
                          0x00ffffffu);
   case nir_ray_query_value_intersection_instance_id: {
      nir_def *inst_va = isec_load(b, isec, INSTANCE_ADDR);
      return nir_load_global(
         b, 1, 32,
         nir_iadd_imm(b, inst_va, offsetof(struct agx_rt_instance, instance_id)),
         .align_mul = 4);
   }
   case nir_ray_query_value_intersection_instance_custom_index: {
      nir_def *inst_va = isec_load(b, isec, INSTANCE_ADDR);
      return nir_iand_imm(
         b,
         nir_load_global(
            b, 1, 32,
            nir_iadd_imm(b, inst_va, offsetof(struct agx_rt_instance, custom_index)),
            .align_mul = 4),
         0x00ffffffu);
   }
   case nir_ray_query_value_intersection_object_ray_origin: {
      nir_def *inst_va = isec_load(b, isec, INSTANCE_ADDR);
      return nir_trim_vector(
         b,
         libagx_rt_xform_ray(b, inst_va, rq_load(b, rq, ORIGIN), nir_imm_int(b, 1)),
         3);
   }
   case nir_ray_query_value_intersection_object_ray_direction: {
      nir_def *inst_va = isec_load(b, isec, INSTANCE_ADDR);
      return nir_trim_vector(
         b,
         libagx_rt_xform_ray(b, inst_va, rq_load(b, rq, DIRECTION), nir_imm_int(b, 0)),
         3);
   }
   case nir_ray_query_value_intersection_object_to_world: {
      nir_def *inst_va = isec_load(b, isec, INSTANCE_ADDR);
      return nir_trim_vector(
         b,
         libagx_rt_load_matrix_col(b, inst_va, nir_imm_int(b, 1),
                                   nir_imm_int(b, column)),
         3);
   }
   case nir_ray_query_value_intersection_world_to_object: {
      nir_def *inst_va = isec_load(b, isec, INSTANCE_ADDR);
      return nir_trim_vector(
         b,
         libagx_rt_load_matrix_col(b, inst_va, nir_imm_int(b, 0),
                                   nir_imm_int(b, column)),
         3);
   }
   case nir_ray_query_value_intersection_triangle_vertex_positions: {
      nir_def *prim_addr = isec_load(b, isec, PRIMITIVE_ADDR);
      nir_def *quad_va = nir_iand_imm(b, prim_addr, ~1ull);
      nir_def *tri_idx = nir_u2u32(b, nir_iand_imm(b, prim_addr, 1ull));
      return nir_trim_vector(
         b, libagx_rt_quad_vertex(b, quad_va, tri_idx, nir_imm_int(b, column)),
         3);
   }
   default:
      UNREACHABLE("Unsupported nir_ray_query_value");
   }
}

static nir_variable *
create_lowered_rq_var(nir_shader *shader, nir_function_impl *impl,
                      nir_variable *orig, const struct glsl_type *rq_type)
{
   const struct glsl_type *var_type = hk_wrap_array_type(orig->type, rq_type);
   const char *name = orig->name ? orig->name : "rq";
   if (impl)
      return nir_local_variable_create(impl, var_type, name);
   return nir_variable_create(shader, nir_var_shader_temp, var_type, name);
}

static struct hk_rq_var_info *
create_rq_info(void *mem_ctx, nir_function_impl *impl, nir_variable *orig)
{
   struct hk_rq_var_info *info = rzalloc(mem_ctx, struct hk_rq_var_info);
   info->orig = orig;
   info->impl = impl;
   info->proceed_is_empty = true;
   info->always_opaque = true;
   return info;
}

bool
hk_nir_lower_ray_queries(nir_shader *shader, bool use_hw_rt, bool emit_config,
                         nir_variable *hw_claimed_as,
                         nir_variable *rt_stack_base,
                         nir_variable *rt_params_addr)
{
   bool progress = false;
   const struct glsl_type *rq_type_full = hk_get_rq_type(true);
   const struct glsl_type *rq_type_slim = hk_get_rq_type(false);
   struct hash_table *ht = _mesa_pointer_hash_table_create(NULL);

   nir_foreach_variable_in_list(var, &shader->variables) {
      if (!var->data.ray_query)
         continue;
      struct hk_rq_var_info *info = create_rq_info(ht, NULL, var);
      _mesa_hash_table_insert(ht, var, info);
      progress = true;
   }

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_variable_in_list(var, &impl->locals) {
         if (!var->data.ray_query)
            continue;
         struct hk_rq_var_info *info = create_rq_info(ht, impl, var);
         _mesa_hash_table_insert(ht, var, info);
         progress = true;
      }

      if (!progress)
         continue;

      struct util_dynarray rq_intrins = UTIL_DYNARRAY_INIT;
      bool has_init = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_is_ray_query(intr->intrinsic))
               continue;
            util_dynarray_append(&rq_intrins, intr);
            nir_deref_instr *opaque_deref = nir_src_as_deref(intr->src[0]);
            nir_variable *orig_var = nir_deref_instr_get_variable(opaque_deref);
            struct hash_entry *ent = _mesa_hash_table_search(ht, orig_var);
            assert(ent != NULL);
            struct hk_rq_var_info *info = ent->data;
            if (intr->intrinsic == nir_intrinsic_rq_initialize) {
               has_init = true;
               if (!nir_src_is_const(intr->src[2]) ||
                   !(nir_src_as_uint(intr->src[2]) & SpvRayFlagsOpaqueKHRMask))
                  info->always_opaque = false;
            } else if (intr->intrinsic == nir_intrinsic_rq_confirm_intersection ||
                       intr->intrinsic == nir_intrinsic_rq_generate_intersection ||
                       intr->intrinsic == nir_intrinsic_rq_terminate) {
               info->has_cand_ops = true;
            } else if (intr->intrinsic == nir_intrinsic_rq_proceed) {
               if (!rq_proceed_loop_is_empty(intr))
                  info->proceed_is_empty = false;
            } else if (intr->intrinsic == nir_intrinsic_rq_load) {
               if (!nir_intrinsic_committed(intr))
                  info->has_cand_ops = true;
               switch (nir_intrinsic_ray_query_value(intr)) {
               case nir_ray_query_value_intersection_type:
                  break;
               case nir_ray_query_value_intersection_instance_id:
               case nir_ray_query_value_intersection_instance_custom_index:
               case nir_ray_query_value_intersection_instance_sbt_index:
               case nir_ray_query_value_intersection_object_ray_origin:
               case nir_ray_query_value_intersection_object_ray_direction:
               case nir_ray_query_value_intersection_object_to_world:
               case nir_ray_query_value_intersection_world_to_object:
                  info->needs_inst = true;
                  info->needs_t_bary_leaf = true;
                  break;
               case nir_ray_query_value_intersection_primitive_index:
               case nir_ray_query_value_intersection_geometry_index:
                  info->needs_prim_meta = true;
                  info->needs_t_bary_leaf = true;
                  break;
               default:
                  info->needs_t_bary_leaf = true;
                  break;
               }
            }
         }
      }

      hash_table_foreach(ht, entry) {
         struct hk_rq_var_info *info = entry->data;
         if (info->lowered)
            continue;
         info->fast_inline_sw =
            use_hw_rt && !info->has_cand_ops && info->proceed_is_empty &&
            rt_stack_base != NULL && rt_params_addr != NULL &&
            !glsl_type_is_array(info->orig->type);
         info->lowered = create_lowered_rq_var(
            shader, info->impl, info->orig,
            info->fast_inline_sw ? rq_type_slim : rq_type_full);
      }

      nir_builder b = nir_builder_create(impl);
      if (use_hw_rt && emit_config && has_init) {
         b.cursor = nir_before_impl(impl);
         hk_nir_emit_rt_hw_config(&b, true);
      }

      util_dynarray_foreach(&rq_intrins, nir_intrinsic_instr *, intr_p) {
         nir_intrinsic_instr *intr = *intr_p;
         nir_deref_instr *opaque_deref = nir_src_as_deref(intr->src[0]);
         nir_variable *orig_var = nir_deref_instr_get_variable(opaque_deref);
         struct hash_entry *ent = _mesa_hash_table_search(ht, orig_var);
         assert(ent != NULL);
         struct hk_rq_var_info *info = ent->data;
         nir_variable *lowered_var = info->lowered;

         b.cursor = nir_before_instr(&intr->instr);
         nir_deref_instr *rq = hk_lower_rq_deref(&b, opaque_deref, lowered_var);

         nir_def *res = NULL;
         switch (intr->intrinsic) {
         case nir_intrinsic_rq_initialize:
            lower_rq_initialize(&b, intr, rq, use_hw_rt, info, hw_claimed_as,
                                rt_stack_base, rt_params_addr);
            break;
         case nir_intrinsic_rq_terminate:
            lower_rq_terminate(&b, rq);
            break;
         case nir_intrinsic_rq_confirm_intersection:
            lower_rq_confirm_intersection(&b, rq);
            break;
         case nir_intrinsic_rq_generate_intersection:
            lower_rq_generate_intersection(&b, intr, rq);
            break;
         case nir_intrinsic_rq_proceed:
            res = lower_rq_proceed(&b, rq, info);
            break;
         case nir_intrinsic_rq_load:
            res = lower_rq_load(&b, intr, rq);
            break;
         default:
            UNREACHABLE("Unsupported ray query intrinsic");
         }

         if (res)
            nir_def_rewrite_uses(&intr->def, res);

         nir_instr_remove(&intr->instr);
         progress = true;
      }
      util_dynarray_fini(&rq_intrins);

      nir_progress(true, impl, nir_metadata_none);
   }

   _mesa_hash_table_destroy(ht, NULL);

   if (progress) {
      NIR_PASS(_, shader, nir_lower_continue_constructs);
      NIR_PASS(_, shader, nir_opt_dce);
   }

   return progress;
}
