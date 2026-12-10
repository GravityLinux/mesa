/*
 * Copyright 2026 Gravity Linux contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * VK_KHR_ray_tracing_pipeline, VK_KHR_pipeline_library, and
 * VK_KHR_ray_tracing_maintenance1 (TraceRaysIndirect2) for Apple10 (G17G).
 *
 * Executable ray tracing pipelines are compiled into a single monolithic
 * compute shader using NIR continuation-passing splitting
 * (nir_lower_shader_calls) with a per-worker global call stack, reusing the
 * G17G 8-wide BVH traversal and intersection helpers in libcl/rt_traverse.cl.
 */

#include "hk_rt_pipeline.h"

#include "agx_bo.h"
#include "agx_rt.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "hk_rt_hw.h"
#include "hk_shader_priv.h"
#include "libagx.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "compiler/spirv/spirv.h"
#include "util/blob.h"
#include "util/hash_table.h"
#include "util/mesa-blake3.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "vk_common_entrypoints.h"
#include "vk_pipeline_layout.h"

#define HK_RT_TRAV_STACK_SIZE 128u
#define HK_RT_STACK_BLAS_END  0xfffffffbu

/* Reserved monolithic dispatcher case IDs (above normal 1..0x3fffffff IDs). */
#define HK_RT_CASE_TRAVERSAL  0x80000001u
#define HK_RT_CASE_RESUME_BIT 0x40000000u

/* Layout of per-worker global stack:
 *   [0..31]    candidate hit attributes (used only inside traversal: isec/ahit)
 *   [32..63]   reserved/padding
 *   [64..]     recursive call frames; each call pushes:
 *                [frame_size bytes of spilled SSA / payload locals]
 *                [64 bytes linkage record]:
 *                  +0:  ret_case_id   (u32)
 *                  +4:  prev_arg_off  (u32)
 *                  +8:  frame_total   (u32)
 *                  +12: pad           (u32)
 *                  +16: committed hit_attribs (32 bytes, dedicated to callee chit)
 *                  +48: pad           (16 bytes)
 */
#define HK_RT_HDR_W               32u
#define HK_RT_HDR_H               36u
#define HK_RT_HDR_D               40u
#define HK_RT_HDR_LOOP_END        44u
#define HK_RT_HDR_RGEN_ID         48u
#define HK_RT_HDR_NUM_WORKERS     52u
#define HK_RT_HDR_RGEN_REC        56u
#define HK_RT_HDR_LAUNCH_ID       64u
#define HK_RT_HDR_RAY_IDX         76u
#define HK_RT_HDR_ORIG_PARAMS     80u
#define HK_RT_STACK_BASE_OFF      96u
#define HK_RT_LINKAGE_SIZE        64u
#define HK_RT_LINKAGE_RET_ID      0u
#define HK_RT_LINKAGE_PREV_ARG    4u
#define HK_RT_LINKAGE_FRAME_TOTAL 8u
#define HK_RT_LINKAGE_HIT_ATTRIBS 16u

#define HK_RT_AHIT_ACCEPT    0u
#define HK_RT_AHIT_IGNORE    1u
#define HK_RT_AHIT_TERMINATE 2u

struct hk_rt_vars {
   nir_variable *params_addr;
   nir_variable *stack_base;
   nir_variable *stack_ptr;
   nir_variable *arg_offset;
   nir_variable *next_shader;
   nir_variable *shader_record_ptr;
   /* Active ray parameters (populated at rt_trace_ray).
    * ray_packed_sbt: [7:0]=cull_mask, [11:8]=sbt_offset, [15:12]=sbt_stride,
    *                 [31:16]=miss_index. */
   nir_variable *ray_accel_struct;
   nir_variable *ray_flags;
   nir_variable *ray_packed_sbt;
   nir_variable *ray_origin;
   nir_variable *ray_tmin;
   nir_variable *ray_direction;
   nir_variable *ray_tmax;

   /* Committed hit state (valid in chit, updated during traversal / isec). */
   nir_variable *hit_found;
   nir_variable *hit_t;
   nir_variable *hit_kind;
   nir_variable *hit_prim_addr;
   nir_variable *hit_prim_id;
   nir_variable *hit_geom_id;
   nir_variable *hit_inst_addr;
   nir_variable *hit_chit_id;
   nir_variable *hit_record_ptr;

   /* Candidate hit state (valid in isec and ahit). */
   nir_variable *cand_t;
   nir_variable *cand_kind;
   nir_variable *cand_prim_addr;
   nir_variable *cand_prim_id;
   nir_variable *cand_geom_id;
   nir_variable *cand_inst_addr;
   nir_variable *cand_obj_orig;
   nir_variable *cand_obj_dir;
   nir_variable *cand_opaque;
   nir_variable *cand_chit_id;
   nir_variable *cand_ahit_id;
   nir_variable *cand_record_ptr;

   /* Inline ahit/isec control state. */
   nir_variable *ahit_status;
   nir_variable *trav_break;
   /* Per-worker cached AS VA already verified & claimed into HW RT TE[0]. */
   nir_variable *hw_claimed_as;
};

static void
hk_rt_vars_init(nir_shader *nir, struct hk_rt_vars *v)
{
   const struct glsl_type *u32 = glsl_uint_type();
   const struct glsl_type *u64 = glsl_uint64_t_type();
   const struct glsl_type *f32 = glsl_float_type();
   const struct glsl_type *v3 = glsl_vec_type(3);
   const struct glsl_type *uv3 = glsl_vector_type(GLSL_TYPE_UINT, 3);
   const struct glsl_type *b1 = glsl_bool_type();

#define V(field, ty, nm)                                                       \
   v->field = nir_variable_create(nir, nir_var_shader_temp, (ty), "rt_" nm)
   V(params_addr, u64, "params_addr");
   V(stack_base, u64, "stack_base");
   V(stack_ptr, u32, "stack_ptr");
   V(arg_offset, u32, "arg_offset");
   V(next_shader, u32, "next_shader");
   V(shader_record_ptr, u64, "shader_record_ptr");
   V(ray_accel_struct, u64, "ray_as");
   V(ray_flags, u32, "ray_flags");
   V(ray_packed_sbt, u32, "ray_packed_sbt");
   V(ray_origin, v3, "ray_orig");
   V(ray_tmin, f32, "ray_tmin");
   V(ray_direction, v3, "ray_dir");
   V(ray_tmax, f32, "ray_tmax");

   V(hit_found, b1, "hit_found");
   V(hit_t, f32, "hit_t");
   V(hit_kind, u32, "hit_kind");
   V(hit_prim_addr, u64, "hit_prim_addr");
   V(hit_prim_id, u32, "hit_prim_id");
   V(hit_geom_id, u32, "hit_geom_id");
   V(hit_inst_addr, u64, "hit_inst_addr");
   V(hit_chit_id, u32, "hit_chit_id");
   V(hit_record_ptr, u64, "hit_rec_ptr");

   V(cand_t, f32, "cand_t");
   V(cand_kind, u32, "cand_kind");
   V(cand_prim_addr, u64, "cand_prim_addr");
   V(cand_prim_id, u32, "cand_prim_id");
   V(cand_geom_id, u32, "cand_geom_id");
   V(cand_inst_addr, u64, "cand_inst_addr");
   V(cand_obj_orig, v3, "cand_obj_orig");
   V(cand_obj_dir, v3, "cand_obj_dir");
   V(cand_opaque, b1, "cand_opaque");
   V(cand_chit_id, u32, "cand_chit_id");
   V(cand_ahit_id, u32, "cand_ahit_id");
   V(cand_record_ptr, u64, "cand_rec_ptr");

   V(ahit_status, u32, "ahit_status");
   V(trav_break, b1, "trav_break");
   V(hw_claimed_as, u64, "hw_claimed_as");
#undef V
}

static void
hk_rt_vars_remap(struct hash_table *remap, const struct hk_rt_vars *src,
                 const struct hk_rt_vars *dst)
{
#define R(field) _mesa_hash_table_insert(remap, src->field, dst->field)
   R(params_addr);
   R(stack_base);
   R(stack_ptr);
   R(arg_offset);
   R(next_shader);
   R(shader_record_ptr);
   R(ray_accel_struct);
   R(ray_flags);
   R(ray_packed_sbt);
   R(ray_origin);
   R(ray_tmin);
   R(ray_direction);
   R(ray_tmax);

   R(hit_found);
   R(hit_t);
   R(hit_kind);
   R(hit_prim_addr);
   R(hit_prim_id);
   R(hit_geom_id);
   R(hit_inst_addr);
   R(hit_chit_id);
   R(hit_record_ptr);

   R(cand_t);
   R(cand_kind);
   R(cand_prim_addr);
   R(cand_prim_id);
   R(cand_geom_id);
   R(cand_inst_addr);
   R(cand_obj_orig);
   R(cand_obj_dir);
   R(cand_opaque);
   R(cand_chit_id);
   R(cand_ahit_id);
   R(cand_record_ptr);

   R(ahit_status);
   R(trav_break);
   R(hw_claimed_as);
#undef R
}

static nir_def *
rt_load_param64(nir_builder *b, nir_def *params_addr, uint32_t off)
{
   return nir_load_global(b, 1, 64, nir_iadd_imm(b, params_addr, off),
                          .align_mul = 8, .access = ACCESS_NON_WRITEABLE);
}

static nir_def *
rt_load_param32(nir_builder *b, nir_def *params_addr, uint32_t off)
{
   return nir_load_global(b, 1, 32, nir_iadd_imm(b, params_addr, off),
                          .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
}

static void
rt_emit_return(nir_builder *b, const struct hk_rt_vars *v, uint32_t base_sp)
{
   nir_def *sp = nir_load_var(b, v->stack_ptr);
   nir_push_if(b, nir_ule_imm(b, sp, base_sp));
   {
      nir_store_var(b, v->next_shader, nir_imm_int(b, 0), 0x1);
   }
   nir_push_else(b, NULL);
   {
      nir_def *link = nir_iadd(
         b, nir_load_var(b, v->stack_base),
         nir_u2u64(b, nir_iadd_imm(b, sp, -(int32_t)HK_RT_LINKAGE_SIZE)));
      nir_def *lnk = nir_load_global(b, 3, 32, link, .align_mul = 16);
      nir_store_var(b, v->next_shader, nir_channel(b, lnk, 0), 0x1);
      nir_store_var(b, v->arg_offset, nir_channel(b, lnk, 1), 0x1);
      nir_store_var(b, v->stack_ptr, nir_isub(b, sp, nir_channel(b, lnk, 2)), 0x1);
   }
   nir_pop_if(b, NULL);
   nir_def *u32_u = nir_undef(b, 1, 32);
   nir_def *u64_u = nir_undef(b, 1, 64);
   nir_def *v3_u = nir_undef(b, 3, 32);
   nir_store_var(b, v->shader_record_ptr, u64_u, 0x1);
   nir_store_var(b, v->ray_accel_struct, u64_u, 0x1);
   nir_store_var(b, v->ray_flags, u32_u, 0x1);
   nir_store_var(b, v->ray_packed_sbt, u32_u, 0x1);
   nir_store_var(b, v->ray_origin, v3_u, 0x7);
   nir_store_var(b, v->ray_tmin, u32_u, 0x1);
   nir_store_var(b, v->ray_direction, v3_u, 0x7);
   nir_store_var(b, v->ray_tmax, u32_u, 0x1);
}

static void
rt_copy_hit_attribs(nir_builder *b, nir_def *dst_va, nir_def *src_va)
{
   nir_def *lo = nir_load_global(b, 4, 32, src_va, .align_mul = 16);
   nir_def *hi =
      nir_load_global(b, 4, 32, nir_iadd_imm(b, src_va, 16), .align_mul = 16);
   nir_store_global(b, lo, dst_va, .align_mul = 16);
   nir_store_global(b, hi, nir_iadd_imm(b, dst_va, 16), .align_mul = 16);
}

static void
rt_inline_constants(nir_shader *dst, nir_shader *src)
{
   if (!src->constant_data_size)
      return;

   uint32_t old_size = dst->constant_data_size;
   uint32_t base_offset = align(old_size, 64);
   dst->constant_data_size = base_offset + src->constant_data_size;
   dst->constant_data =
      rerzalloc_size(dst, dst->constant_data, old_size, dst->constant_data_size);
   memcpy((char *)dst->constant_data + base_offset, src->constant_data,
          src->constant_data_size);

   if (!base_offset)
      return;

   uint32_t base_align = 1u << (ffs(base_offset) - 1);
   nir_foreach_block(block, nir_shader_get_entrypoint(src)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_constant) {
            nir_intrinsic_set_base(intr, base_offset + nir_intrinsic_base(intr));
            uint32_t am = MIN2(nir_intrinsic_align_mul(intr), base_align);
            uint32_t ao = nir_intrinsic_align_offset(intr) % am;
            nir_intrinsic_set_align(intr, am, ao);
         }
      }
   }
}

/* Lower nir_var_shader_call_data and nir_var_ray_hit_attrib derefs to
 * explicit 64-bit global pointers inside the per-worker RT stack.
 */
static void
rt_lower_call_and_attrib_derefs(nir_shader *nir, const struct hk_rt_vars *v,
                                mesa_shader_stage stage)
{
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
            nir_var_shader_call_data | nir_var_ray_hit_attrib,
            glsl_get_natural_size_align_bytes);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   /* Compute stage-local base pointers at the very top of the entrypoint so
    * nir_lower_shader_calls preserves them across recursive calls. */
   nir_def *stack_base = nir_load_var(&b, v->stack_base);
   nir_def *call_data_ptr =
      nir_iadd(&b, stack_base, nir_u2u64(&b, nir_load_var(&b, v->arg_offset)));

   nir_def *attrib_ptr = NULL;
   if (stage == MESA_SHADER_CLOSEST_HIT) {
      nir_def *sp = nir_load_var(&b, v->stack_ptr);
      nir_def *off =
         nir_iadd_imm(&b, sp,
                      -(int32_t)HK_RT_LINKAGE_SIZE +
                         (int32_t)HK_RT_LINKAGE_HIT_ATTRIBS);
      attrib_ptr = nir_iadd(&b, stack_base, nir_u2u64(&b, off));
   } else if (stage == MESA_SHADER_ANY_HIT || stage == MESA_SHADER_INTERSECTION) {
      /* Candidate hit attributes sit at stack_base + 0. */
      attrib_ptr = stack_base;
   }

   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (!nir_deref_mode_is_one_of(deref, nir_var_shader_call_data |
                                                 nir_var_ray_hit_attrib))
            continue;

         bool is_call_data = nir_deref_mode_is(deref, nir_var_shader_call_data);
         deref->modes = nir_var_mem_global;
         deref->def.bit_size = 64;
         progress = true;

         if (deref->deref_type == nir_deref_type_var) {
            b.cursor = nir_before_instr(&deref->instr);
            nir_def *ptr = is_call_data ? call_data_ptr : attrib_ptr;
            assert(ptr != NULL);
            nir_deref_instr *cast = nir_build_deref_cast(
               &b, ptr, nir_var_mem_global, deref->var->type, 0);
            nir_def_replace(&deref->def, &cast->def);
         }
      }
   }

   if (progress) {
      nir_progress(true, impl, nir_metadata_none);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global);
      NIR_PASS(_, nir, nir_remove_dead_variables,
               nir_var_shader_call_data | nir_var_ray_hit_attrib, NULL);
   }
}

/* Move ray/hit system value loads to the top of recursive stages before
 * nir_lower_shader_calls so recursive trace_ray / execute_callable cannot
 * clobber them before later uses.
 */
static bool
rt_hoist_sysvals_cb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shader_record_ptr:
   case nir_intrinsic_load_ray_world_origin:
   case nir_intrinsic_load_ray_world_direction:
   case nir_intrinsic_load_ray_t_min:
   case nir_intrinsic_load_ray_t_max:
   case nir_intrinsic_load_ray_flags:
   case nir_intrinsic_load_cull_mask:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_ray_instance_custom_index:
   case nir_intrinsic_load_ray_geometry_index:
   case nir_intrinsic_load_ray_hit_kind:
   case nir_intrinsic_load_ray_object_origin:
   case nir_intrinsic_load_ray_object_direction:
   case nir_intrinsic_load_ray_object_to_world:
   case nir_intrinsic_load_ray_world_to_object:
   case nir_intrinsic_load_ray_triangle_vertex_positions:
      nir_instr_move(nir_before_impl(b->impl), &intr->instr);
      return true;
   default:
      return false;
   }
}

struct rt_lower_sysvals_ctx {
   const struct hk_rt_vars *v;
   mesa_shader_stage stage;
};

static bool
rt_lower_sysvals_cb(nir_builder *b, nir_intrinsic_instr *intr, void *_ctx)
{
   struct rt_lower_sysvals_ctx *ctx = _ctx;
   const struct hk_rt_vars *v = ctx->v;
   bool use_cand = (ctx->stage == MESA_SHADER_ANY_HIT ||
                    ctx->stage == MESA_SHADER_INTERSECTION);

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *ret = NULL;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_ray_launch_id: {
      nir_def *sbase = nir_load_var(b, v->stack_base);
      ret = nir_load_global(b, 3, 32, nir_iadd_imm(b, sbase, HK_RT_HDR_LAUNCH_ID),
                            .align_mul = 16);
      break;
   }
   case nir_intrinsic_load_ray_launch_size: {
      nir_def *sbase = nir_load_var(b, v->stack_base);
      ret = nir_load_global(b, 3, 32, nir_iadd_imm(b, sbase, HK_RT_HDR_W),
                            .align_mul = 16);
      break;
   }
   case nir_intrinsic_load_shader_record_ptr:
      ret = nir_load_var(b, v->shader_record_ptr);
      break;
   case nir_intrinsic_load_ray_world_origin:
      ret = nir_load_var(b, v->ray_origin);
      break;
   case nir_intrinsic_load_ray_world_direction:
      ret = nir_load_var(b, v->ray_direction);
      break;
   case nir_intrinsic_load_ray_t_min:
      ret = nir_load_var(b, v->ray_tmin);
      break;
   case nir_intrinsic_load_ray_t_max:
      ret = nir_load_var(b, ctx->stage == MESA_SHADER_ANY_HIT ? v->cand_t
                                                              : v->hit_t);
      break;
   case nir_intrinsic_load_ray_flags:
      ret = nir_load_var(b, v->ray_flags);
      break;
   case nir_intrinsic_load_cull_mask:
      ret = nir_iand_imm(b, nir_load_var(b, v->ray_packed_sbt), 0xffu);
      break;
   case nir_intrinsic_load_primitive_id:
      ret = nir_load_var(b, use_cand ? v->cand_prim_id : v->hit_prim_id);
      break;
   case nir_intrinsic_load_ray_geometry_index:
      ret = nir_load_var(b, use_cand ? v->cand_geom_id : v->hit_geom_id);
      break;
   case nir_intrinsic_load_ray_hit_kind:
      ret = nir_load_var(b, ctx->stage == MESA_SHADER_ANY_HIT ? v->cand_kind
                                                              : v->hit_kind);
      break;
   case nir_intrinsic_load_instance_id: {
      nir_def *inst_va =
         nir_load_var(b, use_cand ? v->cand_inst_addr : v->hit_inst_addr);
      ret = nir_load_global(
         b, 1, 32,
         nir_iadd_imm(b, inst_va, offsetof(struct agx_rt_instance, instance_id)),
         .align_mul = 4);
      break;
   }
   case nir_intrinsic_load_ray_instance_custom_index: {
      nir_def *inst_va =
         nir_load_var(b, use_cand ? v->cand_inst_addr : v->hit_inst_addr);
      ret = nir_iand_imm(
         b,
         nir_load_global(
            b, 1, 32,
            nir_iadd_imm(b, inst_va,
                         offsetof(struct agx_rt_instance, custom_index)),
            .align_mul = 4),
         0x00ffffffu);
      break;
   }
   case nir_intrinsic_load_ray_object_origin: {
      if (use_cand) {
         ret = nir_load_var(b, v->cand_obj_orig);
      } else {
         nir_def *inst_va = nir_load_var(b, v->hit_inst_addr);
         ret = nir_trim_vector(
            b,
            libagx_rt_xform_ray(b, inst_va, nir_load_var(b, v->ray_origin),
                                nir_imm_int(b, 1)),
            3);
      }
      break;
   }
   case nir_intrinsic_load_ray_object_direction: {
      if (use_cand) {
         ret = nir_load_var(b, v->cand_obj_dir);
      } else {
         nir_def *inst_va = nir_load_var(b, v->hit_inst_addr);
         ret = nir_trim_vector(
            b,
            libagx_rt_xform_ray(b, inst_va, nir_load_var(b, v->ray_direction),
                                nir_imm_int(b, 0)),
            3);
      }
      break;
   }
   case nir_intrinsic_load_ray_object_to_world: {
      nir_def *inst_va =
         nir_load_var(b, use_cand ? v->cand_inst_addr : v->hit_inst_addr);
      ret = nir_trim_vector(
         b,
         libagx_rt_load_matrix_col(b, inst_va, nir_imm_int(b, 1),
                                   nir_imm_int(b, nir_intrinsic_column(intr))),
         3);
      break;
   }
   case nir_intrinsic_load_ray_world_to_object: {
      nir_def *inst_va =
         nir_load_var(b, use_cand ? v->cand_inst_addr : v->hit_inst_addr);
      ret = nir_trim_vector(
         b,
         libagx_rt_load_matrix_col(b, inst_va, nir_imm_int(b, 0),
                                   nir_imm_int(b, nir_intrinsic_column(intr))),
         3);
      break;
   }
   case nir_intrinsic_load_ray_triangle_vertex_positions: {
      nir_def *prim_addr =
         nir_load_var(b, use_cand ? v->cand_prim_addr : v->hit_prim_addr);
      nir_def *quad_va = nir_iand_imm(b, prim_addr, ~1ull);
      nir_def *tri_idx = nir_u2u32(b, nir_iand_imm(b, prim_addr, 1ull));
      ret = nir_trim_vector(
         b,
         libagx_rt_quad_vertex(b, quad_va, tri_idx,
                               nir_imm_int(b, nir_intrinsic_column(intr))),
         3);
      break;
   }
   case nir_intrinsic_ignore_ray_intersection:
      nir_store_var(b, v->ahit_status, nir_imm_int(b, HK_RT_AHIT_IGNORE), 0x1);
      nir_jump(b, nir_jump_return);
      nir_instr_remove(&intr->instr);
      return true;
   case nir_intrinsic_terminate_ray:
      nir_store_var(b, v->ahit_status, nir_imm_int(b, HK_RT_AHIT_TERMINATE),
                    0x1);
      nir_jump(b, nir_jump_return);
      nir_instr_remove(&intr->instr);
      return true;
   default:
      return false;
   }

   nir_def_replace(&intr->def, ret);
   return true;
}

/* Convert nir_lower_shader_calls' load_scratch / store_scratch into global
 * memory accesses into the per-worker RT call stack (stack_base + stack_ptr).
 */
static bool
rt_lower_call_scratch_cb(nir_builder *b, nir_intrinsic_instr *intr, void *_v)
{
   const struct hk_rt_vars *v = _v;
   if (intr->intrinsic != nir_intrinsic_load_scratch &&
       intr->intrinsic != nir_intrinsic_store_scratch)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = nir_iadd(b, nir_load_var(b, v->stack_base),
                            nir_u2u64(b, nir_load_var(b, v->stack_ptr)));

   if (intr->intrinsic == nir_intrinsic_load_scratch) {
      nir_def *addr = nir_iadd(b, base, nir_u2u64(b, intr->src[0].ssa));
      unsigned align_mul = MAX2(nir_intrinsic_align_mul(intr), 1u);
      unsigned align_off = nir_intrinsic_align_offset(intr);
      unsigned comps = intr->def.num_components;
      unsigned bits = intr->def.bit_size;
      nir_def *val;
      if (bits == 1) {
         val = nir_i2b(b, nir_load_global(b, comps, 32, addr,
                                          .align_mul = MAX2(align_mul, 4u),
                                          .align_offset = align_off));
      } else {
         val = nir_load_global(b, comps, bits, addr, .align_mul = align_mul,
                               .align_offset = align_off);
      }
      nir_def_replace(&intr->def, val);
   } else {
      nir_def *val = intr->src[0].ssa;
      nir_def *addr = nir_iadd(b, base, nir_u2u64(b, intr->src[1].ssa));
      unsigned align_mul = MAX2(nir_intrinsic_align_mul(intr), 1u);
      unsigned align_off = nir_intrinsic_align_offset(intr);
      unsigned wmask = nir_intrinsic_write_mask(intr);
      if (val->bit_size == 1) {
         val = nir_b2i32(b, val);
         align_mul = MAX2(align_mul, 4u);
      }
      nir_store_global(b, val, addr, .write_mask = wmask,
                       .align_mul = align_mul, .align_offset = align_off);
      nir_instr_remove(&intr->instr);
   }
   return true;
}

/* For direct-inlined rgen (outside CPS): lower load_scratch/store_scratch at
 * fixed constant offset stack_base + HK_RT_STACK_BASE_OFF (payload slot). */
static bool
rt_lower_rgen_scratch_cb(nir_builder *b, nir_intrinsic_instr *intr, void *_v)
{
   const struct hk_rt_vars *v = _v;
   if (intr->intrinsic != nir_intrinsic_load_scratch &&
       intr->intrinsic != nir_intrinsic_store_scratch)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = nir_iadd_imm(b, nir_load_var(b, v->stack_base),
                                HK_RT_STACK_BASE_OFF);

   if (intr->intrinsic == nir_intrinsic_load_scratch) {
      nir_def *addr = nir_iadd(b, base, nir_u2u64(b, intr->src[0].ssa));
      unsigned align_mul = MAX2(nir_intrinsic_align_mul(intr), 1u);
      unsigned align_off = nir_intrinsic_align_offset(intr);
      unsigned comps = intr->def.num_components;
      unsigned bits = intr->def.bit_size;
      nir_def *val;
      if (bits == 1) {
         val = nir_i2b(b, nir_load_global(b, comps, 32, addr,
                                          .align_mul = MAX2(align_mul, 4u),
                                          .align_offset = align_off));
      } else {
         val = nir_load_global(b, comps, bits, addr, .align_mul = align_mul,
                               .align_offset = align_off);
      }
      nir_def_replace(&intr->def, val);
   } else {
      nir_def *val = intr->src[0].ssa;
      nir_def *addr = nir_iadd(b, base, nir_u2u64(b, intr->src[1].ssa));
      unsigned align_mul = MAX2(nir_intrinsic_align_mul(intr), 1u);
      unsigned align_off = nir_intrinsic_align_offset(intr);
      unsigned wmask = nir_intrinsic_write_mask(intr);
      if (val->bit_size == 1) {
         val = nir_b2i32(b, val);
         align_mul = MAX2(align_mul, 4u);
      }
      nir_store_global(b, val, addr, .write_mask = wmask,
                       .align_mul = align_mul, .align_offset = align_off);
      nir_instr_remove(&intr->instr);
   }
   return true;
}

/* Lower rt_trace_ray / rt_execute_callable / rt_resume inside a CPS part. */
struct rt_lower_calls_ctx {
   const struct hk_rt_vars *v;
   nir_variable *called_var;
   uint32_t resume_base_id;
};

static bool
rt_lower_cps_calls_cb(nir_builder *b, nir_intrinsic_instr *intr, void *_ctx)
{
   struct rt_lower_calls_ctx *ctx = _ctx;
   const struct hk_rt_vars *v = ctx->v;

   if (intr->intrinsic == nir_intrinsic_rt_resume) {
      nir_instr_remove(&intr->instr);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_rt_trace_ray &&
       intr->intrinsic != nir_intrinsic_rt_execute_callable)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   uint32_t call_idx = nir_intrinsic_call_idx(intr);
   uint32_t frame_size = ALIGN_POT(nir_intrinsic_stack_size(intr), 16u);
   uint32_t frame_total = frame_size + HK_RT_LINKAGE_SIZE;
   uint32_t ret_case_id = ctx->resume_base_id + call_idx;

   nir_def *sp = nir_load_var(b, v->stack_ptr);
   nir_def *sbase = nir_load_var(b, v->stack_base);
   nir_def *link =
      nir_iadd(b, sbase, nir_u2u64(b, nir_iadd_imm(b, sp, frame_size)));

   /* Write 64-byte call linkage record (packed vec3 store). */
   nir_store_global(b,
                    nir_vec3(b, nir_imm_int(b, ret_case_id),
                             nir_load_var(b, v->arg_offset),
                             nir_imm_int(b, frame_total)),
                    link, .align_mul = 16);

   nir_store_var(b, ctx->called_var, nir_imm_true(b), 0x1);

   if (intr->intrinsic == nir_intrinsic_rt_trace_ray) {
      nir_def *payload_off = intr->src[10].ssa;
      nir_store_var(b, v->arg_offset, nir_iadd(b, sp, payload_off), 0x1);
      nir_store_var(b, v->stack_ptr, nir_iadd_imm(b, sp, frame_total), 0x1);

      nir_store_var(b, v->ray_accel_struct, intr->src[0].ssa, 0x1);
      nir_store_var(b, v->ray_flags, intr->src[1].ssa, 0x1);
      nir_def *packed_sbt = nir_ior(
         b,
         nir_ior(b, nir_iand_imm(b, intr->src[2].ssa, 0xffu),
                 nir_ishl_imm(b, nir_iand_imm(b, intr->src[3].ssa, 0xfu), 8)),
         nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, intr->src[4].ssa, 0xfu), 12),
                 nir_ishl_imm(b, nir_iand_imm(b, intr->src[5].ssa, 0xffffu), 16)));
      nir_store_var(b, v->ray_packed_sbt, packed_sbt, 0x1);
      nir_store_var(b, v->ray_origin, intr->src[6].ssa, 0x7);
      nir_store_var(b, v->ray_tmin, intr->src[7].ssa, 0x1);
      nir_store_var(b, v->ray_direction, intr->src[8].ssa, 0x7);
      nir_store_var(b, v->ray_tmax, intr->src[9].ssa, 0x1);
      nir_store_var(b, v->shader_record_ptr, nir_undef(b, 1, 64), 0x1);
      nir_store_var(b, v->next_shader, nir_imm_int(b, HK_RT_CASE_TRAVERSAL),
                    0x1);
   } else {
      /* nir_intrinsic_rt_execute_callable */
      nir_def *sbt_idx = intr->src[0].ssa;
      nir_def *call_data_off = intr->src[1].ssa;
      nir_def *params = nir_load_var(b, v->params_addr);
      nir_def *call_addr =
         rt_load_param64(b, params, offsetof(struct hk_rt_dispatch_params, call_addr));
      nir_def *call_stride =
         rt_load_param64(b, params, offsetof(struct hk_rt_dispatch_params, call_stride));

      nir_push_if(b, nir_ine_imm(b, call_addr, 0));
      {
         nir_def *entry =
            nir_iadd(b, call_addr, nir_imul(b, nir_u2u64(b, sbt_idx), call_stride));
         nir_def *call_id = nir_load_global(
            b, 1, 32,
            nir_iadd_imm(b, entry, offsetof(struct hk_rt_group_handle, recursive_id)),
            .align_mul = 4);
         nir_push_if(b, nir_ine_imm(b, call_id, 0));
         {
            nir_store_var(b, v->arg_offset, nir_iadd(b, sp, call_data_off), 0x1);
            nir_store_var(b, v->stack_ptr, nir_iadd_imm(b, sp, frame_total), 0x1);
            nir_store_var(b, v->shader_record_ptr,
                          nir_iadd_imm(b, entry, HK_RT_HANDLE_SIZE), 0x1);
            nir_store_var(b, v->next_shader, call_id, 0x1);
         }
         nir_push_else(b, NULL);
         {
            /* Null callable group: resume immediately without advancing stack. */
            nir_store_var(b, v->next_shader, nir_imm_int(b, ret_case_id), 0x1);
         }
         nir_pop_if(b, NULL);
      }
      nir_push_else(b, NULL);
      {
         nir_store_var(b, v->next_shader, nir_imm_int(b, ret_case_id), 0x1);
      }
      nir_pop_if(b, NULL);
   }

   nir_instr_remove(&intr->instr);
   return true;
}

/* Convert nir_jump_halt (emitted by nir_lower_shader_calls at continuation
 * exits) to nir_jump_return if requested, strip dead CF after jumps, lower all
 * returns to structured control flow, and drop any trailing top-level return so
 * nir_inline_function_impl never leaks nir_jump_return or nir_jump_halt into
 * the monolithic CPS loop. */
static void
rt_clean_returns(nir_shader *s, bool halt_to_return)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   if (halt_to_return) {
      bool progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_jump) {
               nir_jump_instr *j = nir_instr_as_jump(instr);
               if (j->type == nir_jump_halt) {
                  j->type = nir_jump_return;
                  progress = true;
               }
            }
         }
      }
      if (progress)
         nir_progress(true, impl, nir_metadata_none);
   }
   /* Enforce NIR invariant: nir_jump must be the last instruction of its block
    * (e.g. if user code had dead statements after terminateRayEXT). */
   {
      bool trimmed = false;
      nir_foreach_block(block, impl) {
         nir_instr *jump_instr = NULL;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_jump) {
               jump_instr = instr;
               break;
            }
         }
         if (jump_instr) {
            nir_instr *next = nir_instr_next(jump_instr);
            while (next) {
               nir_instr *after = nir_instr_next(next);
               nir_instr_remove(next);
               trimmed = true;
               next = after;
            }
         }
      }
      if (trimmed)
         nir_progress(true, impl, nir_metadata_none);
   }
   NIR_PASS(_, s, nir_opt_dead_cf);
   NIR_PASS(_, s, nir_lower_returns);
   /* nir_lower_returns leaves a trailing top-level nir_jump_return at the end
    * of the entrypoint if the function ended with an unconditional return
    * (e.g. an any-hit shader whose top-level body ends with terminateRayEXT). */
   bool removed = false;
   nir_foreach_block(block, impl) {
      nir_instr *last = nir_block_last_instr(block);
      if (last && last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_return) {
         nir_instr_remove(last);
         removed = true;
      }
   }
   if (removed)
      nir_progress(true, impl, nir_metadata_none);
}

static void
rt_inline_stage_shader(nir_builder *b, nir_shader *part,
                       const struct hk_rt_vars *src_v,
                       const struct hk_rt_vars *dst_v)
{
   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   hk_rt_vars_remap(remap, src_v, dst_v);

   rt_inline_constants(b->shader, part);
   nir_inline_function_impl(b, nir_shader_get_entrypoint(part), NULL, remap);

   _mesa_hash_table_destroy(remap, NULL);
}

struct rt_stage_hash_key {
   mesa_shader_stage stage;
   blake3_hash hash;
};

static uint32_t
rt_stage_key_hash(const void *k)
{
   return _mesa_hash_data(k, sizeof(struct rt_stage_hash_key));
}

static bool
rt_stage_key_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct rt_stage_hash_key)) == 0;
}

/* Deduplicate identical shader stages (same stage + stripped canonical NIR)
 * and remap group stage indices to their canonical stage. */
static void
rt_dedup_stages(struct hk_rt_pipeline *pipeline, uint32_t stage_limit,
                uint32_t group_limit)
{
   if (stage_limit <= 1)
      return;

   uint32_t *canon = malloc(stage_limit * sizeof(uint32_t));
   struct rt_stage_hash_key *keys =
      calloc(stage_limit, sizeof(struct rt_stage_hash_key));
   if (!canon || !keys) {
      free(canon);
      free(keys);
      return;
   }

   struct hash_table *ht =
      _mesa_hash_table_create(NULL, rt_stage_key_hash, rt_stage_key_equal);
   struct blob blob;
   blob_init(&blob);

   for (uint32_t s = 0; s < stage_limit; s++) {
      canon[s] = s;
      nir_shader *nir = pipeline->stages[s].nir;
      if (!nir)
         continue;

      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dce);

      blob.size = 0;
      nir_serialize(&blob, nir, true);

      keys[s].stage = pipeline->stages[s].stage;
      _mesa_blake3_compute(blob.data, blob.size, keys[s].hash);

      struct hash_entry *entry = _mesa_hash_table_search(ht, &keys[s]);
      if (entry) {
         uint32_t first = (uint32_t)(uintptr_t)entry->data;
         canon[s] = first;
         ralloc_free(nir);
         pipeline->stages[s].nir = NULL;
      } else {
         _mesa_hash_table_insert(ht, &keys[s], (void *)(uintptr_t)s);
      }
   }

   for (uint32_t g = 0; g < group_limit; g++) {
      struct hk_rt_group *grp = &pipeline->groups[g];
      if (grp->recursive_shader < stage_limit)
         grp->recursive_shader = canon[grp->recursive_shader];
      if (grp->ahit_shader < stage_limit)
         grp->ahit_shader = canon[grp->ahit_shader];
      if (grp->isec_shader < stage_limit)
         grp->isec_shader = canon[grp->isec_shader];
   }

   blob_finish(&blob);
   _mesa_hash_table_destroy(ht, NULL);
   free(keys);
   free(canon);
}

static int
rt_cmp_u32(const void *a, const void *b)
{
   uint32_t x = *(const uint32_t *)a;
   uint32_t y = *(const uint32_t *)b;
   return (x > y) - (x < y);
}

/* Collect sorted, deduplicated non-zero shader IDs referencing stage `s`. */
static uint32_t
rt_collect_stage_ids(const struct hk_rt_pipeline *pipeline, uint32_t s,
                     int kind, uint32_t **out_ids)
{
   uint32_t count = 0;
   uint32_t cap = 0;
   uint32_t *ids = NULL;

   for (uint32_t g = 0; g < pipeline->group_count; g++) {
      const struct hk_rt_group *grp = &pipeline->groups[g];
      uint32_t stg = kind == 0 ? grp->recursive_shader
                   : kind == 1 ? grp->ahit_shader
                               : grp->isec_shader;
      uint32_t id = kind == 0 ? grp->handle.recursive_id
                  : kind == 1 ? grp->handle.ahit_id
                              : grp->handle.isec_id;
      if (stg != s || id == 0)
         continue;
      if (count == cap) {
         cap = cap ? cap * 2 : 8;
         ids = realloc(ids, cap * sizeof(uint32_t));
      }
      ids[count++] = id;
   }
   if (count > 1) {
      qsort(ids, count, sizeof(uint32_t), rt_cmp_u32);
      uint32_t w = 1;
      for (uint32_t i = 1; i < count; i++) {
         if (ids[i] != ids[w - 1])
            ids[w++] = ids[i];
      }
      count = w;
   }
   *out_ids = ids;
   return count;
}

static nir_def *
rt_build_or_tree(nir_builder *b, nir_def *val, const uint32_t *ids,
                 uint32_t lo, uint32_t hi)
{
   if (lo == hi)
      return nir_ieq_imm(b, val, ids[lo]);
   uint32_t mid = lo + (hi - lo) / 2;
   nir_def *l = rt_build_or_tree(b, val, ids, lo, mid);
   nir_def *r = rt_build_or_tree(b, val, ids, mid + 1, hi);
   return nir_ior(b, l, r);
}

struct rt_dispatch_case {
   uint32_t id;
   nir_shader *part;
   struct hk_rt_vars pv;
};

static int
rt_cmp_dispatch_case(const void *a, const void *b)
{
   const struct rt_dispatch_case *ca = a;
   const struct rt_dispatch_case *cb = b;
   return (ca->id > cb->id) - (ca->id < cb->id);
}

static void
rt_emit_dispatch_tree(nir_builder *b, const struct rt_dispatch_case *cases,
                      uint32_t lo, uint32_t hi, nir_def *cur_id,
                      const struct hk_rt_vars *dst_v)
{
   if (lo == hi) {
      nir_push_if(b, nir_ieq_imm(b, cur_id, cases[lo].id));
      {
         rt_inline_stage_shader(b, cases[lo].part, &cases[lo].pv, dst_v);
      }
      nir_pop_if(b, NULL);
      return;
   }
   uint32_t mid = lo + (hi - lo) / 2;
   nir_push_if(b, nir_ule_imm(b, cur_id, cases[mid].id));
   {
      rt_emit_dispatch_tree(b, cases, lo, mid, cur_id, dst_v);
   }
   nir_push_else(b, NULL);
   {
      rt_emit_dispatch_tree(b, cases, mid + 1, hi, cur_id, dst_v);
   }
   nir_pop_if(b, NULL);
}

/* Emit an inline switch over all unique ahit stages in `pipeline` keyed by
 * `ahit_id`. Each unique ahit stage is inlined at most once. */
static bool rt_nir_has_ray_queries(nir_shader *nir);

static void
rt_emit_ahit_switch(nir_builder *b, struct hk_rt_pipeline *pipeline,
                    const struct hk_rt_vars *dst_v, nir_def *ahit_id)
{
   for (uint32_t s = 0; s < pipeline->stage_count; s++) {
      if (pipeline->stages[s].stage != MESA_SHADER_ANY_HIT ||
          !pipeline->stages[s].nir)
         continue;

      uint32_t *ids = NULL;
      uint32_t nids = rt_collect_stage_ids(pipeline, s, 1, &ids);
      if (!nids) {
         free(ids);
         continue;
      }
      nir_def *cond = rt_build_or_tree(b, ahit_id, ids, 0, nids - 1);
      free(ids);

      nir_shader *ah = nir_shader_clone(NULL, pipeline->stages[s].nir);
      struct hk_rt_vars sv;
      hk_rt_vars_init(ah, &sv);

      NIR_PASS(_, ah, nir_lower_system_values);
      if (rt_nir_has_ray_queries(ah)) {
         NIR_PASS(_, ah, nir_lower_global_vars_to_local);
         NIR_PASS(_, ah, nir_opt_ray_queries);
         /* Lower ray queries inside ahit with SW traversal because
          * HK_RT_CASE_TRAVERSAL owns the hardware sp=2 candidate bank. */
         NIR_PASS(_, ah, hk_nir_lower_ray_queries, false, false, NULL, NULL, NULL);
         NIR_PASS(_, ah, nir_split_var_copies);
         NIR_PASS(_, ah, nir_split_struct_vars, nir_var_function_temp);
         NIR_PASS(_, ah, nir_lower_var_copies);
      }
      rt_lower_call_and_attrib_derefs(ah, &sv, MESA_SHADER_ANY_HIT);
      struct rt_lower_sysvals_ctx sctx = {.v = &sv, .stage = MESA_SHADER_ANY_HIT};
      nir_shader_intrinsics_pass(ah, rt_lower_sysvals_cb,
                                 nir_metadata_none, &sctx);
      rt_clean_returns(ah, true);

      nir_push_if(b, cond);
      {
         rt_inline_stage_shader(b, ah, &sv, dst_v);
      }
      nir_pop_if(b, NULL);
      ralloc_free(ah);
   }
}

struct rt_lower_isec_ctx {
   struct hk_rt_pipeline *pipeline;
   const struct hk_rt_vars *v;
};

static bool
rt_lower_isec_report_cb(nir_builder *b, nir_intrinsic_instr *intr, void *_ctx)
{
   if (intr->intrinsic != nir_intrinsic_report_ray_intersection)
      return false;

   struct rt_lower_isec_ctx *ctx = _ctx;
   const struct hk_rt_vars *v = ctx->v;

   b->cursor = nir_after_instr(&intr->instr);

   nir_def *t = intr->src[0].ssa;
   nir_def *kind = intr->src[1].ssa;

   nir_variable *commit_var =
      nir_local_variable_create(b->impl, glsl_bool_type(), "isec_commit");
   nir_store_var(b, commit_var, nir_imm_false(b), 0x1);

   nir_def *in_range = nir_iand(
      b, nir_fge(b, t, nir_load_var(b, v->ray_tmin)),
      nir_fge(b, nir_load_var(b, v->hit_t), t));
   nir_def *active = nir_iand(b, in_range, nir_inot(b, nir_load_var(b, v->trav_break)));

   nir_push_if(b, active);
   {
      nir_store_var(b, v->cand_t, t, 0x1);
      nir_store_var(b, v->cand_kind, kind, 0x1);
      nir_store_var(b, v->ahit_status, nir_imm_int(b, HK_RT_AHIT_ACCEPT), 0x1);

      nir_def *ahit_id = nir_load_var(b, v->cand_ahit_id);
      nir_def *run_ahit = nir_iand(b, nir_inot(b, nir_load_var(b, v->cand_opaque)),
                                   nir_ine_imm(b, ahit_id, 0));
      nir_push_if(b, run_ahit);
      {
         rt_emit_ahit_switch(b, ctx->pipeline, v, ahit_id);
      }
      nir_pop_if(b, NULL);

      nir_def *status = nir_load_var(b, v->ahit_status);
      nir_push_if(b, nir_ine_imm(b, status, HK_RT_AHIT_IGNORE));
      {
         nir_store_var(b, commit_var, nir_imm_true(b), 0x1);
         nir_store_var(b, v->hit_found, nir_imm_true(b), 0x1);
         nir_store_var(b, v->hit_t, t, 0x1);
         nir_store_var(b, v->hit_kind, kind, 0x1);
         nir_store_var(b, v->hit_prim_addr, nir_load_var(b, v->cand_prim_addr), 0x1);
         nir_store_var(b, v->hit_prim_id, nir_load_var(b, v->cand_prim_id), 0x1);
         nir_store_var(b, v->hit_geom_id, nir_load_var(b, v->cand_geom_id), 0x1);
         nir_store_var(b, v->hit_inst_addr, nir_load_var(b, v->cand_inst_addr), 0x1);
         nir_store_var(b, v->hit_chit_id, nir_load_var(b, v->cand_chit_id), 0x1);
         nir_store_var(b, v->hit_record_ptr, nir_load_var(b, v->cand_record_ptr), 0x1);

         /* Copy candidate hit attributes (stack_base + 0) -> committed
          * hit attributes (stack_base + stack_ptr - 64 + 16). */
         nir_def *sbase = nir_load_var(b, v->stack_base);
         nir_def *sp = nir_load_var(b, v->stack_ptr);
         nir_def *dst_attr = nir_iadd(
            b, sbase,
            nir_u2u64(b, nir_iadd_imm(b, sp,
                                      -(int32_t)HK_RT_LINKAGE_SIZE +
                                         (int32_t)HK_RT_LINKAGE_HIT_ATTRIBS)));
         rt_copy_hit_attribs(b, dst_attr, sbase);

         nir_def *term = nir_ior(
            b, nir_ieq_imm(b, status, HK_RT_AHIT_TERMINATE),
            nir_test_mask(b, nir_load_var(b, v->ray_flags),
                          SpvRayFlagsTerminateOnFirstHitKHRMask));
         nir_push_if(b, term);
         {
            nir_store_var(b, v->trav_break, nir_imm_true(b), 0x1);
            nir_jump(b, nir_jump_return);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   nir_def_replace(&intr->def, nir_load_var(b, commit_var));
   return true;
}

static void
rt_emit_isec_switch(nir_builder *b, struct hk_rt_pipeline *pipeline,
                    const struct hk_rt_vars *dst_v, nir_def *isec_id)
{
   for (uint32_t s = 0; s < pipeline->stage_count; s++) {
      if (pipeline->stages[s].stage != MESA_SHADER_INTERSECTION ||
          !pipeline->stages[s].nir)
         continue;

      uint32_t *ids = NULL;
      uint32_t nids = rt_collect_stage_ids(pipeline, s, 2, &ids);
      if (!nids) {
         free(ids);
         continue;
      }
      nir_def *cond = rt_build_or_tree(b, isec_id, ids, 0, nids - 1);
      free(ids);

      nir_shader *isec = nir_shader_clone(NULL, pipeline->stages[s].nir);
      struct hk_rt_vars sv;
      hk_rt_vars_init(isec, &sv);

      NIR_PASS(_, isec, nir_lower_system_values);
      if (rt_nir_has_ray_queries(isec)) {
         NIR_PASS(_, isec, nir_lower_global_vars_to_local);
         NIR_PASS(_, isec, nir_opt_ray_queries);
         /* Lower ray queries inside isec with SW traversal because
          * HK_RT_CASE_TRAVERSAL owns the hardware sp=2 candidate bank. */
         NIR_PASS(_, isec, hk_nir_lower_ray_queries, false, false, NULL, NULL, NULL);
         NIR_PASS(_, isec, nir_split_var_copies);
         NIR_PASS(_, isec, nir_split_struct_vars, nir_var_function_temp);
         NIR_PASS(_, isec, nir_lower_var_copies);
      }
      rt_lower_call_and_attrib_derefs(isec, &sv, MESA_SHADER_INTERSECTION);
      struct rt_lower_sysvals_ctx sctx = {.v = &sv,
                                          .stage = MESA_SHADER_INTERSECTION};
      nir_shader_intrinsics_pass(isec, rt_lower_sysvals_cb,
                                 nir_metadata_none, &sctx);
      struct rt_lower_isec_ctx ictx = {.pipeline = pipeline, .v = &sv};
      nir_shader_intrinsics_pass(isec, rt_lower_isec_report_cb,
                                 nir_metadata_none, &ictx);
      rt_clean_returns(isec, true);

      nir_push_if(b, cond);
      {
         rt_inline_stage_shader(b, isec, &sv, dst_v);
      }
      nir_pop_if(b, NULL);
      ralloc_free(isec);
   }
}

/* Helper to push a traversal stack entry with bounds guard. */
static void
rt_trav_push(nir_builder *b, nir_def *trav_stack_va, nir_variable *sp_var,
             nir_def *val)
{
   nir_def *sp = nir_load_var(b, sp_var);
   nir_push_if(b, nir_ult_imm(b, sp, HK_RT_TRAV_STACK_SIZE));
   {
      nir_def *addr = nir_iadd(b, trav_stack_va, nir_u2u64(b, nir_ishl_imm(b, sp, 2)));
      nir_store_global(b, val, addr, .align_mul = 4);
      nir_store_var(b, sp_var, nir_iadd_imm(b, sp, 1), 0x1);
   }
   nir_pop_if(b, NULL);
}

/* Emit the single shared G17G 8-wide BVH traversal case (HK_RT_CASE_TRAVERSAL). */
static bool
rt_pipeline_has_stage(struct hk_rt_pipeline *pipeline, mesa_shader_stage stage,
                      unsigned slot)
{
   for (uint32_t s = 0; s < pipeline->stage_count; s++) {
      if (pipeline->stages[s].stage != stage || !pipeline->stages[s].nir)
         continue;
      uint32_t *ids = NULL;
      uint32_t nids = rt_collect_stage_ids(pipeline, s, slot, &ids);
      free(ids);
      if (nids > 0)
         return true;
   }
   return false;
}

static void
rt_kill_traversal_vars(nir_builder *b, const struct hk_rt_vars *v, bool kill_hit_ctrl)
{
   nir_def *u32_u = nir_undef(b, 1, 32);
   nir_def *u64_u = nir_undef(b, 1, 64);
   nir_def *b1_u = nir_undef(b, 1, 1);
   nir_store_var(b, v->cand_t, u32_u, 0x1);
   nir_store_var(b, v->cand_kind, u32_u, 0x1);
   nir_store_var(b, v->cand_prim_addr, u64_u, 0x1);
   nir_store_var(b, v->cand_prim_id, u32_u, 0x1);
   nir_store_var(b, v->cand_geom_id, u32_u, 0x1);
   nir_store_var(b, v->cand_inst_addr, u64_u, 0x1);
   nir_store_var(b, v->cand_obj_orig, nir_undef(b, 3, 32), 0x7);
   nir_store_var(b, v->cand_obj_dir, nir_undef(b, 3, 32), 0x7);
   nir_store_var(b, v->cand_opaque, b1_u, 0x1);
   nir_store_var(b, v->cand_chit_id, u32_u, 0x1);
   nir_store_var(b, v->cand_ahit_id, u32_u, 0x1);
   nir_store_var(b, v->cand_record_ptr, u64_u, 0x1);
   nir_store_var(b, v->ahit_status, u32_u, 0x1);
   if (kill_hit_ctrl) {
      nir_store_var(b, v->trav_break, b1_u, 0x1);
      nir_store_var(b, v->hit_found, b1_u, 0x1);
      nir_store_var(b, v->hit_chit_id, u32_u, 0x1);
      nir_store_var(b, v->hit_record_ptr, u64_u, 0x1);
      nir_store_var(b, v->ray_accel_struct, u64_u, 0x1);
      nir_store_var(b, v->ray_tmax, u32_u, 0x1);
   }
}

static bool
rt_nir_uses_hit_attrib(nir_shader *nir)
{
   if (!nir)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *d = nir_instr_as_deref(instr);
         if (d->deref_type == nir_deref_type_var && d->var &&
             d->var->data.mode == nir_var_ray_hit_attrib) {
            if (!list_is_empty(&d->def.uses))
               return true;
         }
      }
   }
   return false;
}

static bool
rt_pipeline_ahit_uses_hit_attrib(const struct hk_rt_pipeline *pipeline)
{
   for (uint32_t s = 0; s < pipeline->stage_count; s++) {
      if (pipeline->stages[s].stage == MESA_SHADER_ANY_HIT &&
          rt_nir_uses_hit_attrib(pipeline->stages[s].nir))
         return true;
   }
   return false;
}

static bool
rt_pipeline_tri_chit_uses_hit_attrib(const struct hk_rt_pipeline *pipeline)
{
   for (uint32_t g = 0; g < pipeline->group_count; g++) {
      const struct hk_rt_group *grp = &pipeline->groups[g];
      if (grp->type != VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR)
         continue;
      if (grp->recursive_shader < pipeline->stage_count &&
          rt_nir_uses_hit_attrib(pipeline->stages[grp->recursive_shader].nir))
         return true;
   }
   return false;
}

static void
rt_emit_traversal_case(nir_builder *b, struct hk_rt_pipeline *pipeline,
                       const struct hk_rt_vars *v, bool use_hw_rt,
                       uint32_t return_base_sp)
{
   rt_kill_traversal_vars(b, v, false);
   nir_store_var(b, v->hit_record_ptr, nir_undef(b, 1, 64), 0x1);

   nir_def *flags = nir_load_var(b, v->ray_flags);
   nir_def *packed_sbt = nir_load_var(b, v->ray_packed_sbt);
   if (pipeline->base.flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR)
      flags = nir_ior_imm(b, flags, SpvRayFlagsSkipTrianglesKHRMask);
   if (pipeline->base.flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR)
      flags = nir_ior_imm(b, flags, SpvRayFlagsSkipAABBsKHRMask);

   nir_def *root_as = nir_load_var(b, v->ray_accel_struct);
   nir_def *w_orig = nir_load_var(b, v->ray_origin);
   nir_def *w_dir = nir_load_var(b, v->ray_direction);
   nir_def *tmin = nir_load_var(b, v->ray_tmin);
   nir_def *tmax_init = nir_load_var(b, v->ray_tmax);

   nir_store_var(b, v->hit_found, nir_imm_false(b), 0x1);
   nir_store_var(b, v->hit_t, tmax_init, 0x1);
   nir_store_var(b, v->hit_chit_id, nir_imm_int(b, 0), 0x1);
   nir_store_var(b, v->trav_break, nir_imm_false(b), 0x1);

   nir_variable *trav_sp =
      nir_local_variable_create(b->impl, glsl_uint_type(), "rt_trav_sp");
   nir_variable *trav_bvh_base =
      nir_local_variable_create(b->impl, glsl_uint64_t_type(), "rt_trav_base");
   nir_variable *trav_bvh_kind =
      nir_local_variable_create(b->impl, glsl_uint_type(), "rt_trav_kind");
   nir_variable *trav_orig =
      nir_local_variable_create(b->impl, glsl_vec_type(3), "rt_trav_orig");
   nir_variable *trav_dir =
      nir_local_variable_create(b->impl, glsl_vec_type(3), "rt_trav_dir");
   nir_variable *trav_inst_addr =
      nir_local_variable_create(b->impl, glsl_uint64_t_type(), "rt_trav_inst");
   nir_variable *trav_opts_sbt =
      nir_local_variable_create(b->impl, glsl_uint_type(), "rt_trav_opts");

   /* Fast ALU ray validity check: tmin <= tmax and no NaN in origin/dir. */
   nir_def *ray_valid = nir_iand(
      b, nir_fge(b, tmax_init, tmin),
      nir_iand(
         b,
         nir_iand(b, nir_feq(b, nir_channel(b, w_orig, 0), nir_channel(b, w_orig, 0)),
                  nir_iand(b, nir_feq(b, nir_channel(b, w_orig, 1), nir_channel(b, w_orig, 1)),
                           nir_feq(b, nir_channel(b, w_orig, 2), nir_channel(b, w_orig, 2)))),
         nir_iand(b, nir_feq(b, nir_channel(b, w_dir, 0), nir_channel(b, w_dir, 0)),
                  nir_iand(b, nir_feq(b, nir_channel(b, w_dir, 1), nir_channel(b, w_dir, 1)),
                           nir_feq(b, nir_channel(b, w_dir, 2), nir_channel(b, w_dir, 2))))));
   nir_def *as_nonzero = nir_ine_imm(b, root_as, 0);

   nir_push_if(b, nir_iand(b, as_nonzero, ray_valid));
   {
      nir_variable *v_need_sw =
         nir_local_variable_create(b->impl, glsl_bool_type(), "rt_trav_need_sw");
      nir_store_var(b, v_need_sw, nir_imm_true(b), 0x1);

      if (use_hw_rt) {
         const bool has_ahit = rt_pipeline_has_stage(pipeline, MESA_SHADER_ANY_HIT, 1);
         const bool has_isec = rt_pipeline_has_stage(pipeline, MESA_SHADER_INTERSECTION, 2);
         nir_def *cull_mask = nir_iand_imm(b, packed_sbt, 0xffu);

         /* Fast path: if this worker already verified & claimed root_as, skip
          * AS header loads and coherent TE loads completely! */
         nir_variable *v_hw_ready =
            nir_local_variable_create(b->impl, glsl_bool_type(), "rt_hw_ready");
         nir_def *cached = nir_ieq(b, nir_load_var(b, v->hw_claimed_as), root_as);
         nir_store_var(b, v_hw_ready, cached, 0x1);
         nir_push_if(b, nir_inot(b, cached));
         {
            nir_def *tlas_ok = nir_ine_imm(
               b, libagx_rt_tlas_hw_ok(b, root_as, nir_imm_int(b, 1u)), 0);
            nir_push_if(b, tlas_ok);
            {
               nir_def *te_ok = hk_nir_rt_hw_claim_te(b, root_as, v->hw_claimed_as);
               nir_store_var(b, v_hw_ready, te_ok, 0x1);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);

         nir_push_if(b, nir_load_var(b, v_hw_ready));
         {
            {
               struct hk_rt_hw_trace_result res = hk_nir_emit_rt_hw_trace(
                  b, true, flags, cull_mask, w_orig, tmin, w_dir, tmax_init, true,
                  HK_RT_HW_READ_ALL);
               nir_def *hw_ok = nir_ieq_imm(
                  b, nir_iand_imm(b, res.status, HK_RT_HW_STATUS_OVERFLOW), 0);
               nir_push_if(b, hw_ok);
               {
                  nir_def *params = nir_load_var(b, v->params_addr);
                  nir_def *hit_base = rt_load_param64(
                     b, params, offsetof(struct hk_rt_dispatch_params, hit_addr));
                  nir_def *hit_stride = rt_load_param64(
                     b, params, offsetof(struct hk_rt_dispatch_params, hit_stride));
                  nir_def *sbase = nir_load_var(b, v->stack_base);

                  /* 1. Record HW opaque hit t/termination upfront, defer metadata
                   * (find_instance/prim_id/SBT/bary) until AFTER candidate loop so
                   * closer procedural/any-hit candidates skip wasted opaque work! */
                  nir_def *hw_has_opaque = nir_ine_imm(
                     b, nir_iand_imm(b, res.status, HK_RT_HW_STATUS_HIT_TRI), 0);
                  nir_store_var(b, v->hit_prim_addr, nir_imm_int64(b, 0), 0x1);
                  nir_push_if(b, hw_has_opaque);
                  {
                     nir_store_var(b, v->hit_found, nir_imm_true(b), 0x1);
                     nir_store_var(b, v->hit_t, res.hit_t, 0x1);
                     nir_push_if(b, nir_test_mask(b, flags,
                                                  SpvRayFlagsTerminateOnFirstHitKHRMask));
                     {
                        nir_store_var(b, v->trav_break, nir_imm_true(b), 0x1);
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_pop_if(b, NULL);

                  /* 2. Process on-chip candidates (non-opaque triangles & procedural AABBs). */
                  nir_push_if(b, nir_iand(b, nir_ine_imm(b, res.cand_cnt, 0),
                                          nir_inot(b, nir_load_var(b, v->trav_break))));
                  {
                     nir_variable *ci_var = nir_local_variable_create(
                        b->impl, glsl_uint_type(), "hw_cand_idx");
                     nir_store_var(b, ci_var, nir_imm_int(b, 0), 0x1);
                     nir_push_loop(b);
                     {
                        nir_def *ci = nir_load_var(b, ci_var);
                        nir_push_if(b, nir_ior(b, nir_load_var(b, v->trav_break),
                                               nir_uge(b, ci, res.cand_cnt)));
                        {
                           nir_jump(b, nir_jump_break);
                        }
                        nir_pop_if(b, NULL);
                        nir_store_var(b, ci_var, nir_iadd_imm(b, ci, 1), 0x1);

                        nir_def *c_type, *c_t, *c_u, *c_v, *c_leaf_va, *c_oo, *c_od;
                        hk_nir_read_rt_hw_cand(b, res.ray_slot, ci,
                                               &c_type, &c_t, &c_u, &c_v,
                                               &c_leaf_va, &c_oo, &c_od);
                        nir_def *is_box = nir_ine_imm(b, nir_iand_imm(b, c_type, 1u), 0);

                        nir_push_if(b, nir_fge(b, nir_load_var(b, v->hit_t), c_t));
                        {
                           nir_def *inst_va = libagx_rt_find_instance(
                              b, root_as, c_leaf_va, w_orig, w_dir,
                              c_oo, c_od, cull_mask, nir_imm_int(b, 1u));
                           nir_variable *vc_opts = nir_local_variable_create(
                              b->impl, glsl_uint_type(), "hw_cand_opts");
                           nir_store_var(b, vc_opts, nir_imm_int(b, 0), 0x1);
                           nir_push_if(b, nir_ine_imm(b, inst_va, 0));
                           {
                              nir_def *o = nir_load_global(
                                 b, 1, 32,
                                 nir_iadd_imm(b, inst_va,
                                              offsetof(struct agx_rt_instance, options_sbt)),
                                 .align_mul = 4);
                              nir_store_var(b, vc_opts, o, 0x1);
                           }
                           nir_pop_if(b, NULL);
                           nir_def *inst_sbt = nir_ushr_imm(b, nir_load_var(b, vc_opts), 4);

                           nir_push_if(b, nir_inot(b, is_box));
                           {
                              /* Non-opaque triangle candidate. */
                              nir_def *tri_idx = nir_bcsel(
                                 b, nir_ine_imm(b, nir_iand_imm(b, c_type, HK_RT_HW_STATUS_TRI_B), 0),
                                 nir_imm_int(b, 1), nir_imm_int(b, 0));
                              nir_def *is_front = nir_ine_imm(
                                 b, nir_iand_imm(b, c_type, HK_RT_HW_STATUS_FRONT), 0);
                              nir_def *hit_kind = nir_bcsel(
                                 b, is_front, nir_imm_int(b, 0xFEu), nir_imm_int(b, 0xFFu));
                              nir_def *prim_addr = nir_ior(b, c_leaf_va, nir_u2u64(b, tri_idx));
                              nir_def *prim_off = nir_bcsel(
                                 b, nir_ieq_imm(b, tri_idx, 0),
                                 nir_imm_int(b, offsetof(struct agx_rt_quad, prim[0])),
                                 nir_imm_int(b, offsetof(struct agx_rt_quad, prim[1])));
                              nir_def *prim_id = nir_iand_imm(
                                 b,
                                 nir_load_global(b, 1, 32,
                                                 nir_iadd(b, c_leaf_va, nir_u2u64(b, prim_off)),
                                                 .align_mul = 4),
                                 0x3fffffffu);
                              nir_def *geom_id = nir_iand_imm(
                                 b,
                                 nir_load_global(
                                    b, 1, 32,
                                    nir_iadd_imm(b, c_leaf_va,
                                                 offsetof(struct agx_rt_quad, geometry)),
                                    .align_mul = 4),
                                 0x00ffffffu);
                              nir_def *bary = nir_vec2(b, c_u, c_v);

                              nir_def *sbt_idx = nir_iadd(
                                 b, nir_iadd(b, inst_sbt, nir_iand_imm(b, nir_ushr_imm(b, packed_sbt, 8), 0xfu)),
                                 nir_imul(b, geom_id, nir_iand_imm(b, nir_ushr_imm(b, packed_sbt, 12), 0xfu)));

                              nir_variable *gc_chit = nir_local_variable_create(
                                 b->impl, glsl_uint_type(), "hw_ctri_chit");
                              nir_variable *gc_ahit = nir_local_variable_create(
                                 b->impl, glsl_uint_type(), "hw_ctri_ahit");
                              nir_variable *gc_rec = nir_local_variable_create(
                                 b->impl, glsl_uint64_t_type(), "hw_ctri_rec");
                              nir_store_var(b, gc_chit, nir_imm_int(b, 0), 0x1);
                              nir_store_var(b, gc_ahit, nir_imm_int(b, 0), 0x1);
                              nir_store_var(b, gc_rec, nir_imm_int64(b, 0), 0x1);

                              nir_push_if(b, nir_ine_imm(b, hit_base, 0));
                              {
                                 nir_def *entry_va = nir_iadd(
                                    b, hit_base,
                                    nir_imul(b, nir_u2u64(b, sbt_idx), hit_stride));
                                 nir_def *h01 = nir_load_global(b, 2, 32, entry_va, .align_mul = 4);
                                 nir_store_var(b, gc_chit, nir_channel(b, h01, 0), 0x1);
                                 nir_store_var(b, gc_ahit, nir_channel(b, h01, 1), 0x1);
                                 nir_store_var(b, gc_rec,
                                               nir_iadd_imm(b, entry_va, HK_RT_HANDLE_SIZE), 0x1);
                              }
                              nir_pop_if(b, NULL);

                              nir_def *chit_id = nir_load_var(b, gc_chit);
                              nir_def *ahit_id = nir_load_var(b, gc_ahit);
                              nir_def *rec_ptr = nir_load_var(b, gc_rec);

                              nir_store_var(b, v->ahit_status,
                                            nir_imm_int(b, HK_RT_AHIT_ACCEPT), 0x1);
                              if (has_ahit) {
                                 nir_push_if(b, nir_ine_imm(b, ahit_id, 0));
                                 {
                                    nir_store_var(b, v->cand_t, c_t, 0x1);
                                    nir_store_var(b, v->cand_kind, hit_kind, 0x1);
                                    nir_store_var(b, v->cand_prim_addr, prim_addr, 0x1);
                                    nir_store_var(b, v->cand_prim_id, prim_id, 0x1);
                                    nir_store_var(b, v->cand_geom_id, geom_id, 0x1);
                                    nir_store_var(b, v->cand_inst_addr, inst_va, 0x1);
                                    nir_store_var(b, v->cand_obj_orig, c_oo, 0x7);
                                    nir_store_var(b, v->cand_obj_dir, c_od, 0x7);
                                    nir_store_var(b, v->shader_record_ptr, rec_ptr, 0x1);
                                    if (rt_pipeline_ahit_uses_hit_attrib(pipeline))
                                       nir_store_global(b, bary, sbase, .align_mul = 8);
                                    rt_emit_ahit_switch(b, pipeline, v, ahit_id);
                                 }
                                 nir_pop_if(b, NULL);
                              }

                              nir_def *st = nir_load_var(b, v->ahit_status);
                              nir_push_if(b, nir_ine_imm(b, st, HK_RT_AHIT_IGNORE));
                              {
                                 nir_store_var(b, v->hit_found, nir_imm_true(b), 0x1);
                                 nir_store_var(b, v->hit_t, c_t, 0x1);
                                 nir_store_var(b, v->hit_kind, hit_kind, 0x1);
                                 nir_store_var(b, v->hit_prim_addr, prim_addr, 0x1);
                                 nir_store_var(b, v->hit_prim_id, prim_id, 0x1);
                                 nir_store_var(b, v->hit_geom_id, geom_id, 0x1);
                                 nir_store_var(b, v->hit_inst_addr, inst_va, 0x1);
                                 nir_store_var(b, v->hit_chit_id, chit_id, 0x1);
                                 nir_store_var(b, v->hit_record_ptr, rec_ptr, 0x1);

                                 if (rt_pipeline_tri_chit_uses_hit_attrib(pipeline)) {
                                    nir_def *sp_cur = nir_load_var(b, v->stack_ptr);
                                    nir_def *dst_attr = nir_iadd(
                                       b, sbase,
                                       nir_u2u64(b, nir_iadd_imm(
                                                       b, sp_cur,
                                                       -(int32_t)HK_RT_LINKAGE_SIZE +
                                                          (int32_t)HK_RT_LINKAGE_HIT_ATTRIBS)));
                                    nir_store_global(b, bary, dst_attr, .align_mul = 8);
                                 }

                                 nir_def *term = nir_ior(
                                    b, nir_ieq_imm(b, st, HK_RT_AHIT_TERMINATE),
                                    nir_test_mask(b, flags,
                                                  SpvRayFlagsTerminateOnFirstHitKHRMask));
                                 nir_push_if(b, term);
                                 {
                                    nir_store_var(b, v->trav_break, nir_imm_true(b), 0x1);
                                 }
                                 nir_pop_if(b, NULL);
                              }
                              nir_pop_if(b, NULL);
                           }
                           if (has_isec) {
                              nir_push_else(b, NULL);
                              {
                                 /* Procedural AABB candidate. */
                                 nir_def *is_opaque = nir_ine_imm(
                                    b, nir_iand_imm(b, c_type, HK_RT_HW_STATUS_OPAQUE), 0);
                                 nir_def *geom_word = nir_load_global(
                                    b, 1, 32,
                                    nir_iadd_imm(b, c_leaf_va, offsetof(struct agx_rt_box, geometry)),
                                    .align_mul = 4);
                                 nir_def *prim_id = nir_load_global(
                                    b, 1, 32,
                                    nir_iadd_imm(b, c_leaf_va, offsetof(struct agx_rt_box, prim)),
                                    .align_mul = 4);
                                 nir_def *geom_id = nir_iand_imm(b, geom_word, 0x00ffffffu);

                                 nir_def *sbt_idx = nir_iadd(
                                    b, nir_iadd(b, inst_sbt, nir_iand_imm(b, nir_ushr_imm(b, packed_sbt, 8), 0xfu)),
                                    nir_imul(b, geom_id, nir_iand_imm(b, nir_ushr_imm(b, packed_sbt, 12), 0xfu)));

                                 nir_push_if(b, nir_ine_imm(b, hit_base, 0));
                                 {
                                    nir_def *entry_va = nir_iadd(
                                       b, hit_base,
                                       nir_imul(b, nir_u2u64(b, sbt_idx), hit_stride));
                                    nir_def *h012 =
                                       nir_load_global(b, 3, 32, entry_va, .align_mul = 4);
                                    nir_def *chit_id = nir_channel(b, h012, 0);
                                    nir_def *ahit_id = nir_channel(b, h012, 1);
                                    nir_def *isec_id = nir_channel(b, h012, 2);
                                    nir_def *rec_ptr =
                                       nir_iadd_imm(b, entry_va, HK_RT_HANDLE_SIZE);

                                    nir_push_if(b, nir_ine_imm(b, isec_id, 0));
                                    {
                                       nir_store_var(b, v->cand_prim_addr, c_leaf_va, 0x1);
                                       nir_store_var(b, v->cand_prim_id, prim_id, 0x1);
                                       nir_store_var(b, v->cand_geom_id, geom_id, 0x1);
                                       nir_store_var(b, v->cand_inst_addr, inst_va, 0x1);
                                       nir_store_var(b, v->cand_obj_orig, c_oo, 0x7);
                                       nir_store_var(b, v->cand_obj_dir, c_od, 0x7);
                                       nir_store_var(b, v->cand_opaque, is_opaque, 0x1);
                                       nir_store_var(b, v->cand_chit_id, chit_id, 0x1);
                                       nir_store_var(b, v->cand_ahit_id, ahit_id, 0x1);
                                       nir_store_var(b, v->cand_record_ptr, rec_ptr, 0x1);
                                       nir_store_var(b, v->shader_record_ptr, rec_ptr, 0x1);
                                       rt_emit_isec_switch(b, pipeline, v, isec_id);
                                    }
                                    nir_pop_if(b, NULL);
                                 }
                                 nir_pop_if(b, NULL);
                              }
                           }
                           nir_pop_if(b, NULL);
                        }
                        nir_pop_if(b, NULL);
                     }
                     nir_pop_loop(b, NULL);
                  }
                  nir_pop_if(b, NULL);

                  /* 3. Commit opaque hit metadata ONLY if no candidate replaced it. */
                  nir_push_if(b, nir_iand(b, hw_has_opaque,
                                          nir_ieq_imm(b, nir_load_var(b, v->hit_prim_addr), 0)));
                  {
                     nir_def *tri_idx = nir_bcsel(
                        b, nir_ine_imm(b, nir_iand_imm(b, res.status, HK_RT_HW_STATUS_TRI_B), 0),
                        nir_imm_int(b, 1), nir_imm_int(b, 0));
                     nir_def *is_front =
                        nir_ine_imm(b, nir_iand_imm(b, res.status, HK_RT_HW_STATUS_FRONT), 0);
                     nir_def *hit_kind = nir_bcsel(
                        b, is_front, nir_imm_int(b, 0xFEu), nir_imm_int(b, 0xFFu));
                     nir_def *prim_addr = nir_ior(b, res.leaf_va, nir_u2u64(b, tri_idx));

                     nir_def *prim_off = nir_bcsel(
                        b, nir_ieq_imm(b, tri_idx, 0),
                        nir_imm_int(b, offsetof(struct agx_rt_quad, prim[0])),
                        nir_imm_int(b, offsetof(struct agx_rt_quad, prim[1])));
                     nir_def *prim_id = nir_iand_imm(
                        b,
                        nir_load_global(b, 1, 32,
                                        nir_iadd(b, res.leaf_va, nir_u2u64(b, prim_off)),
                                        .align_mul = 4),
                        0x3fffffffu);
                     nir_def *geom_id = nir_iand_imm(
                        b,
                        nir_load_global(
                           b, 1, 32,
                           nir_iadd_imm(b, res.leaf_va, offsetof(struct agx_rt_quad, geometry)),
                           .align_mul = 4),
                        0x00ffffffu);

                     nir_def *inst_va = libagx_rt_find_instance(
                        b, root_as, res.leaf_va, w_orig, w_dir,
                        res.obj_orig, res.obj_dir, cull_mask, nir_imm_int(b, 1u));
                     nir_variable *v_opts = nir_local_variable_create(
                        b->impl, glsl_uint_type(), "hw_hit_opts");
                     nir_store_var(b, v_opts, nir_imm_int(b, 0), 0x1);
                     nir_push_if(b, nir_ine_imm(b, inst_va, 0));
                     {
                        nir_def *o = nir_load_global(
                           b, 1, 32,
                           nir_iadd_imm(b, inst_va, offsetof(struct agx_rt_instance, options_sbt)),
                           .align_mul = 4);
                        nir_store_var(b, v_opts, o, 0x1);
                     }
                     nir_pop_if(b, NULL);

                     nir_def *inst_sbt = nir_ushr_imm(b, nir_load_var(b, v_opts), 4);
                     nir_def *sbt_idx = nir_iadd(
                        b, nir_iadd(b, inst_sbt, nir_iand_imm(b, nir_ushr_imm(b, packed_sbt, 8), 0xfu)),
                        nir_imul(b, geom_id, nir_iand_imm(b, nir_ushr_imm(b, packed_sbt, 12), 0xfu)));

                     nir_variable *g_chit = nir_local_variable_create(
                        b->impl, glsl_uint_type(), "hw_tri_chit_id");
                     nir_variable *g_rec = nir_local_variable_create(
                        b->impl, glsl_uint64_t_type(), "hw_tri_rec_ptr");
                     nir_store_var(b, g_chit, nir_imm_int(b, 0), 0x1);
                     nir_store_var(b, g_rec, nir_imm_int64(b, 0), 0x1);
                     nir_push_if(b, nir_ine_imm(b, hit_base, 0));
                     {
                        nir_def *entry_va = nir_iadd(
                           b, hit_base,
                           nir_imul(b, nir_u2u64(b, sbt_idx), hit_stride));
                        nir_def *cid = nir_load_global(b, 1, 32, entry_va, .align_mul = 4);
                        nir_store_var(b, g_chit, cid, 0x1);
                        nir_store_var(b, g_rec,
                                      nir_iadd_imm(b, entry_va, HK_RT_HANDLE_SIZE), 0x1);
                     }
                     nir_pop_if(b, NULL);

                     nir_store_var(b, v->hit_kind, hit_kind, 0x1);
                     nir_store_var(b, v->hit_prim_addr, prim_addr, 0x1);
                     nir_store_var(b, v->hit_prim_id, prim_id, 0x1);
                     nir_store_var(b, v->hit_geom_id, geom_id, 0x1);
                     nir_store_var(b, v->hit_inst_addr, inst_va, 0x1);
                     nir_store_var(b, v->hit_chit_id, nir_load_var(b, g_chit), 0x1);
                     nir_store_var(b, v->hit_record_ptr, nir_load_var(b, g_rec), 0x1);

                     if (rt_pipeline_tri_chit_uses_hit_attrib(pipeline)) {
                        nir_def *sp_cur = nir_load_var(b, v->stack_ptr);
                        nir_def *dst_attr = nir_iadd(
                           b, sbase,
                           nir_u2u64(b, nir_iadd_imm(
                                           b, sp_cur,
                                           -(int32_t)HK_RT_LINKAGE_SIZE +
                                              (int32_t)HK_RT_LINKAGE_HIT_ATTRIBS)));
                        nir_store_global(b, nir_vec2(b, res.bary_u, res.bary_v),
                                         dst_attr, .align_mul = 8);
                     }
                  }
                  nir_pop_if(b, NULL);

                  nir_store_var(b, v_need_sw, nir_imm_false(b), 0x1);
               }
               nir_pop_if(b, NULL);
            }
         }
         nir_pop_if(b, NULL);
      }

      nir_push_if(b, nir_load_var(b, v_need_sw));
      {
      nir_def *root_kind_p1 =
         libagx_rt_check_root(b, root_as, w_orig, w_dir, tmin, tmax_init);
      nir_push_if(b, nir_ine_imm(b, root_kind_p1, 0));
      {
      /* Use headroom above active call frame in the per-worker global stack so
       * trav_stack consumes 0 bytes of Apple10 hardware shader scratch! */
      nir_def *trav_stack = nir_iadd(
         b, nir_load_var(b, v->stack_base),
         nir_u2u64(b, nir_load_var(b, v->stack_ptr)));

      nir_store_var(b, trav_bvh_base, root_as, 0x1);
      nir_store_var(b, trav_bvh_kind, nir_iadd_imm(b, root_kind_p1, -1), 0x1);
      nir_store_var(b, trav_orig, w_orig, 0x7);
      nir_store_var(b, trav_dir, w_dir, 0x7);
      nir_store_var(b, trav_inst_addr, nir_imm_int64(b, 0), 0x1);
      nir_store_var(b, trav_opts_sbt, nir_imm_int(b, 0), 0x1);

      nir_store_global(b, nir_imm_int(b, 0), trav_stack, .align_mul = 4);
      nir_store_var(b, trav_sp, nir_imm_int(b, 1), 0x1);

      /* Flattened traversal loop: single break at top keeps Apple10
       * BREAK_MASK_UNWIND scope depth <= 1. */
      nir_push_loop(b);
      {
         nir_def *sp = nir_load_var(b, trav_sp);
         nir_push_if(b, nir_ior(b, nir_load_var(b, v->trav_break),
                                nir_ieq_imm(b, sp, 0)));
         {
            nir_jump(b, nir_jump_break);
         }
         nir_pop_if(b, NULL);

         nir_def *new_sp = nir_iadd_imm(b, sp, -1);
         nir_store_var(b, trav_sp, new_sp, 0x1);
         nir_def *entry = nir_load_global(
            b, 1, 32, nir_iadd(b, trav_stack, nir_u2u64(b, nir_ishl_imm(b, new_sp, 2))),
            .align_mul = 4);

         nir_push_if(b, nir_ieq_imm(b, entry, HK_RT_STACK_BLAS_END));
         {
            nir_store_var(b, trav_bvh_base, root_as, 0x1);
            nir_store_var(b, trav_bvh_kind, nir_imm_int(b, AGX_RT_INSTANCES), 0x1);
            nir_store_var(b, trav_orig, w_orig, 0x7);
            nir_store_var(b, trav_dir, w_dir, 0x7);
            nir_store_var(b, trav_inst_addr, nir_imm_int64(b, 0), 0x1);
            nir_store_var(b, trav_opts_sbt, nir_imm_int(b, 0), 0x1);
         }
         nir_push_else(b, NULL);
         {
            nir_def *tag = nir_iand_imm(b, entry, 3);
            nir_def *bvh_base = nir_load_var(b, trav_bvh_base);
            nir_def *bvh_kind = nir_load_var(b, trav_bvh_kind);
            nir_def *t_orig = nir_load_var(b, trav_orig);
            nir_def *t_dir = nir_load_var(b, trav_dir);
            nir_def *cur_tmax = nir_load_var(b, v->hit_t);

            nir_push_if(b, nir_ieq_imm(b, tag, 0));
            {
               /* 8-wide B-node evaluation. */
               nir_def *node_off = nir_ushr_imm(b, entry, 2);
               nir_def *res = libagx_rt_eval_bnode(
                  b, bvh_base, node_off, bvh_kind, t_orig, t_dir, tmin,
                  cur_tmax, flags);
               nir_def *packed = nir_channel(b, res, 0);
               nir_def *meta = nir_channel(b, res, 1);
               nir_def *hit_count = nir_iand_imm(b, meta, 0xff);
               nir_def *ninner = nir_iand_imm(b, nir_ushr_imm(b, meta, 8), 0xff);
               nir_def *block_numa = nir_channel(b, res, 2);
               nir_def *lbase_16 = nir_channel(b, res, 3);

               nir_def *lsz_16 = nir_bcsel(
                  b, nir_ieq_imm(b, bvh_kind, AGX_RT_TRIANGLES),
                  nir_imm_int(b, 4),
                  nir_bcsel(b, nir_ieq_imm(b, bvh_kind, AGX_RT_AABBS),
                            nir_imm_int(b, 3), nir_imm_int(b, 8)));

               nir_variable *idx_var = nir_local_variable_create(
                  b->impl, glsl_uint_type(), "rt_bnode_idx");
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
                     rt_trav_push(b, trav_stack, trav_sp,
                                  nir_ishl_imm(b, child_off, 2));
                  }
                  nir_push_else(b, NULL);
                  {
                     nir_def *node_va = nir_iadd(
                        b, bvh_base, nir_ishl_imm(b, nir_u2u64(b, node_off), 6));
                     nir_def *slot_va = nir_iadd(
                        b, node_va, nir_u2u64(b, nir_ishl_imm(b, slot, 3)));
                     nir_def *w0 =
                        nir_load_global(b, 1, 32, slot_va, .align_mul = 4);
                     nir_def *ref = nir_iand_imm(b, nir_ushr_imm(b, w0, 16), 0x3f);
                     nir_def *j0 = nir_iand_imm(b, ref, 15);
                     nir_def *cnt = nir_ushr_imm(b, ref, 4);

                     nir_push_if(b, nir_ieq_imm(b, cnt, 2));
                     {
                        nir_def *off1 = nir_iadd(
                           b, lbase_16,
                           nir_imul(b, nir_iadd_imm(b, j0, 1), lsz_16));
                        rt_trav_push(b, trav_stack, trav_sp,
                                     nir_ior_imm(b, nir_ishl_imm(b, off1, 2), 1));
                     }
                     nir_pop_if(b, NULL);

                     nir_def *off0 = nir_iadd(b, lbase_16, nir_imul(b, j0, lsz_16));
                     rt_trav_push(b, trav_stack, trav_sp,
                                  nir_ior_imm(b, nir_ishl_imm(b, off0, 2), 1));
                  }
                  nir_pop_if(b, NULL);
               }
               nir_pop_loop(b, NULL);
            }
            nir_push_else(b, NULL);
            {
               /* Leaf record at 16-byte unit offset (entry >> 2). */
               nir_def *leaf_va = nir_iadd(
                  b, bvh_base,
                  nir_ishl_imm(b, nir_u2u64(b, nir_ushr_imm(b, entry, 2)), 4));

               nir_push_if(b, nir_ieq_imm(b, bvh_kind, AGX_RT_INSTANCES));
               {
                  /* TLAS instance leaf. */
                  nir_def *inst_mask = nir_load_global(
                     b, 1, 32,
                     nir_iadd_imm(b, leaf_va,
                                  offsetof(struct agx_rt_instance, mask)),
                     .align_mul = 4);
                  nir_def *mask_ok = nir_ine_imm(
                     b, nir_iand(b, nir_iand_imm(b, packed_sbt, 0xffu), inst_mask),
                     0);
                  nir_push_if(b, mask_ok);
                  {
                     nir_def *blas_va = nir_load_global(
                        b, 1, 64,
                        nir_iadd_imm(b, leaf_va,
                                     offsetof(struct agx_rt_instance, blas_va)),
                        .align_mul = 8);
                     nir_def *options_sbt = nir_load_global(
                        b, 1, 32,
                        nir_iadd_imm(b, leaf_va,
                                     offsetof(struct agx_rt_instance, options_sbt)),
                        .align_mul = 4);
                     nir_def *o_orig = nir_trim_vector(
                        b, libagx_rt_xform_ray(b, leaf_va, w_orig, nir_imm_int(b, 1)),
                        3);
                     nir_def *o_dir = nir_trim_vector(
                        b, libagx_rt_xform_ray(b, leaf_va, w_dir, nir_imm_int(b, 0)),
                        3);
                     nir_def *bkind_p1 = libagx_rt_check_root(
                        b, blas_va, o_orig, o_dir, tmin, cur_tmax);
                     nir_push_if(b, nir_ine_imm(b, bkind_p1, 0));
                     {
                        rt_trav_push(b, trav_stack, trav_sp,
                                     nir_imm_int(b, HK_RT_STACK_BLAS_END));
                        rt_trav_push(b, trav_stack, trav_sp, nir_imm_int(b, 0));
                        nir_store_var(b, trav_bvh_base, blas_va, 0x1);
                        nir_store_var(b, trav_bvh_kind,
                                      nir_iadd_imm(b, bkind_p1, -1), 0x1);
                        nir_store_var(b, trav_orig, o_orig, 0x7);
                        nir_store_var(b, trav_dir, o_dir, 0x7);
                        nir_store_var(b, trav_inst_addr, leaf_va, 0x1);
                        nir_store_var(b, trav_opts_sbt, options_sbt, 0x1);
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_pop_if(b, NULL);
               }
               nir_push_else(b, NULL);
               {
                  nir_def *inst_opts = nir_load_var(b, trav_opts_sbt);
                  nir_def *params = nir_load_var(b, v->params_addr);
                  nir_def *hit_base = rt_load_param64(
                     b, params, offsetof(struct hk_rt_dispatch_params, hit_addr));
                  nir_def *hit_stride = rt_load_param64(
                     b, params, offsetof(struct hk_rt_dispatch_params, hit_stride));

                  nir_push_if(b, nir_ieq_imm(b, bvh_kind, AGX_RT_TRIANGLES));
                  {
                     nir_def *tri_idx = nir_bcsel(b, nir_ieq_imm(b, tag, 2),
                                                  nir_imm_int(b, 1),
                                                  nir_imm_int(b, 0));
                     nir_def *hit = libagx_rt_intersect_quad(
                        b, leaf_va, tri_idx, t_orig, t_dir, tmin, cur_tmax,
                        flags, inst_opts);
                     nir_def *hflags = nir_channel(b, hit, 3);

                     /* Queue Triangle B if paired before ahit/terminate. */
                     nir_def *push_tri_b =
                        nir_iand(b, nir_ieq_imm(b, tri_idx, 0),
                                 nir_ine_imm(b, nir_iand_imm(b, hflags, 8), 0));
                     nir_push_if(b, push_tri_b);
                     {
                        rt_trav_push(b, trav_stack, trav_sp,
                                     nir_ior_imm(b, nir_iand_imm(b, entry, ~3u), 2));
                     }
                     nir_pop_if(b, NULL);

                     nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, hflags, 1), 0));
                     {
                        nir_def *prim_off = nir_bcsel(
                           b, nir_ieq_imm(b, tri_idx, 0),
                           nir_imm_int(b, offsetof(struct agx_rt_quad, prim[0])),
                           nir_imm_int(b, offsetof(struct agx_rt_quad, prim[1])));
                        nir_def *prim_id = nir_iand_imm(
                           b,
                           nir_load_global(b, 1, 32,
                                           nir_iadd(b, leaf_va, nir_u2u64(b, prim_off)),
                                           .align_mul = 4),
                           0x3fffffffu);
                        nir_def *geom_id = nir_iand_imm(
                           b,
                           nir_load_global(
                              b, 1, 32,
                              nir_iadd_imm(b, leaf_va,
                                           offsetof(struct agx_rt_quad, geometry)),
                              .align_mul = 4),
                           0x00ffffffu);

                        nir_def *is_opaque =
                           nir_ine_imm(b, nir_iand_imm(b, hflags, 2), 0);
                        nir_def *is_front =
                           nir_ine_imm(b, nir_iand_imm(b, hflags, 4), 0);
                        nir_def *hit_t = nir_channel(b, hit, 0);
                        nir_def *bary =
                           nir_vec2(b, nir_channel(b, hit, 1), nir_channel(b, hit, 2));
                        nir_def *hit_kind = nir_bcsel(
                           b, is_front,
                           nir_imm_int(b, 0xFEu), /* HitKindFrontFacingTriangleKHR */
                           nir_imm_int(b, 0xFFu)); /* HitKindBackFacingTriangleKHR */
                        nir_def *prim_addr =
                           nir_ior(b, leaf_va, nir_u2u64(b, tri_idx));

                        /* Load hit group handle from SBT. */
                        nir_def *inst_sbt = nir_ushr_imm(b, inst_opts, 4);
                        nir_def *sbt_idx = nir_iadd(
                           b, nir_iadd(b, inst_sbt, nir_iand_imm(b, nir_ushr_imm(b, packed_sbt, 8), 0xfu)),
                           nir_imul(b, geom_id, nir_iand_imm(b, nir_ushr_imm(b, packed_sbt, 12), 0xfu)));

                        nir_variable *g_chit = nir_local_variable_create(
                           b->impl, glsl_uint_type(), "tri_chit_id");
                        nir_variable *g_ahit = nir_local_variable_create(
                           b->impl, glsl_uint_type(), "tri_ahit_id");
                        nir_variable *g_rec = nir_local_variable_create(
                           b->impl, glsl_uint64_t_type(), "tri_rec_ptr");
                        nir_store_var(b, g_chit, nir_imm_int(b, 0), 0x1);
                        nir_store_var(b, g_ahit, nir_imm_int(b, 0), 0x1);
                        nir_store_var(b, g_rec, nir_imm_int64(b, 0), 0x1);

                        nir_push_if(b, nir_ine_imm(b, hit_base, 0));
                        {
                           nir_def *entry_va = nir_iadd(
                              b, hit_base,
                              nir_imul(b, nir_u2u64(b, sbt_idx), hit_stride));
                           nir_def *h01 =
                              nir_load_global(b, 2, 32, entry_va, .align_mul = 4);
                           nir_store_var(b, g_chit, nir_channel(b, h01, 0), 0x1);
                           nir_store_var(b, g_ahit, nir_channel(b, h01, 1), 0x1);
                           nir_store_var(b, g_rec,
                                         nir_iadd_imm(b, entry_va, HK_RT_HANDLE_SIZE),
                                         0x1);
                        }
                        nir_pop_if(b, NULL);

                        nir_def *chit_id = nir_load_var(b, g_chit);
                        nir_def *ahit_id = nir_load_var(b, g_ahit);
                        nir_def *rec_ptr = nir_load_var(b, g_rec);
                        nir_def *sbase = nir_load_var(b, v->stack_base);

                        nir_store_var(b, v->ahit_status,
                                      nir_imm_int(b, HK_RT_AHIT_ACCEPT), 0x1);

                        nir_def *run_ahit =
                           nir_iand(b, nir_inot(b, is_opaque),
                                    nir_ine_imm(b, ahit_id, 0));
                        nir_push_if(b, run_ahit);
                        {
                           nir_store_var(b, v->cand_t, hit_t, 0x1);
                           nir_store_var(b, v->cand_kind, hit_kind, 0x1);
                           nir_store_var(b, v->cand_prim_addr, prim_addr, 0x1);
                           nir_store_var(b, v->cand_prim_id, prim_id, 0x1);
                           nir_store_var(b, v->cand_geom_id, geom_id, 0x1);
                           nir_store_var(b, v->cand_inst_addr,
                                         nir_load_var(b, trav_inst_addr), 0x1);
                           nir_store_var(b, v->cand_obj_orig,
                                         nir_load_var(b, trav_orig), 0x7);
                           nir_store_var(b, v->cand_obj_dir,
                                         nir_load_var(b, trav_dir), 0x7);
                           nir_store_var(b, v->shader_record_ptr, rec_ptr, 0x1);
                           /* Write barycentrics into candidate hit attribs. */
                           nir_store_global(b, bary, sbase, .align_mul = 8);
                           rt_emit_ahit_switch(b, pipeline, v, ahit_id);
                        }
                        nir_pop_if(b, NULL);

                        nir_def *status = nir_load_var(b, v->ahit_status);
                        nir_push_if(b, nir_ine_imm(b, status, HK_RT_AHIT_IGNORE));
                        {
                           nir_store_var(b, v->hit_found, nir_imm_true(b), 0x1);
                           nir_store_var(b, v->hit_t, hit_t, 0x1);
                           nir_store_var(b, v->hit_kind, hit_kind, 0x1);
                           nir_store_var(b, v->hit_prim_addr, prim_addr, 0x1);
                           nir_store_var(b, v->hit_prim_id, prim_id, 0x1);
                           nir_store_var(b, v->hit_geom_id, geom_id, 0x1);
                           nir_store_var(b, v->hit_inst_addr,
                                         nir_load_var(b, trav_inst_addr), 0x1);
                           nir_store_var(b, v->hit_chit_id, chit_id, 0x1);
                           nir_store_var(b, v->hit_record_ptr, rec_ptr, 0x1);

                           /* Write barycentrics into committed hit attribs. */
                           nir_def *sp_cur = nir_load_var(b, v->stack_ptr);
                           nir_def *dst_attr = nir_iadd(
                              b, sbase,
                              nir_u2u64(b, nir_iadd_imm(
                                              b, sp_cur,
                                              -(int32_t)HK_RT_LINKAGE_SIZE +
                                                 (int32_t)HK_RT_LINKAGE_HIT_ATTRIBS)));
                           nir_store_global(b, bary, dst_attr, .align_mul = 8);

                           nir_def *term = nir_ior(
                              b, nir_ieq_imm(b, status, HK_RT_AHIT_TERMINATE),
                              nir_test_mask(b, flags,
                                            SpvRayFlagsTerminateOnFirstHitKHRMask));
                           nir_push_if(b, term);
                           {
                              nir_store_var(b, v->trav_break, nir_imm_true(b), 0x1);
                           }
                           nir_pop_if(b, NULL);
                        }
                        nir_pop_if(b, NULL);
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_push_else(b, NULL);
                  {
                     /* Procedural AABB leaf. */
                     nir_def *hit = libagx_rt_intersect_box(
                        b, leaf_va, t_orig, t_dir, tmin, cur_tmax, flags,
                        inst_opts);
                     nir_push_if(b, nir_ine_imm(b, nir_channel(b, hit, 0), 0));
                     {
                        nir_def *is_opaque =
                           nir_ine_imm(b, nir_channel(b, hit, 1), 0);
                        nir_def *prim_id = nir_channel(b, hit, 2);
                        nir_def *geom_id = nir_channel(b, hit, 3);

                        nir_def *inst_sbt = nir_ushr_imm(b, inst_opts, 4);
                        nir_def *sbt_idx = nir_iadd(
                           b, nir_iadd(b, inst_sbt, nir_iand_imm(b, nir_ushr_imm(b, packed_sbt, 8), 0xfu)),
                           nir_imul(b, geom_id, nir_iand_imm(b, nir_ushr_imm(b, packed_sbt, 12), 0xfu)));

                        nir_push_if(b, nir_ine_imm(b, hit_base, 0));
                        {
                           nir_def *entry_va = nir_iadd(
                              b, hit_base,
                              nir_imul(b, nir_u2u64(b, sbt_idx), hit_stride));
                           nir_def *h012 =
                              nir_load_global(b, 3, 32, entry_va, .align_mul = 4);
                           nir_def *chit_id = nir_channel(b, h012, 0);
                           nir_def *ahit_id = nir_channel(b, h012, 1);
                           nir_def *isec_id = nir_channel(b, h012, 2);
                           nir_def *rec_ptr =
                              nir_iadd_imm(b, entry_va, HK_RT_HANDLE_SIZE);

                           nir_push_if(b, nir_ine_imm(b, isec_id, 0));
                           {
                              nir_store_var(b, v->cand_prim_addr, leaf_va, 0x1);
                              nir_store_var(b, v->cand_prim_id, prim_id, 0x1);
                              nir_store_var(b, v->cand_geom_id, geom_id, 0x1);
                              nir_store_var(b, v->cand_inst_addr,
                                            nir_load_var(b, trav_inst_addr), 0x1);
                              nir_store_var(b, v->cand_obj_orig,
                                            nir_load_var(b, trav_orig), 0x7);
                              nir_store_var(b, v->cand_obj_dir,
                                            nir_load_var(b, trav_dir), 0x7);
                              nir_store_var(b, v->cand_opaque, is_opaque, 0x1);
                              nir_store_var(b, v->cand_chit_id, chit_id, 0x1);
                              nir_store_var(b, v->cand_ahit_id, ahit_id, 0x1);
                              nir_store_var(b, v->cand_record_ptr, rec_ptr, 0x1);
                              nir_store_var(b, v->shader_record_ptr, rec_ptr, 0x1);
                              rt_emit_isec_switch(b, pipeline, v, isec_id);
                           }
                           nir_pop_if(b, NULL);
                        }
                        nir_pop_if(b, NULL);
                     }
                     nir_pop_if(b, NULL);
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
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   /* Dispatch closest-hit or miss shader (or return directly if skipped/null). */
   nir_push_if(b, nir_load_var(b, v->hit_found));
   {
      nir_def *skip_chit =
         nir_test_mask(b, flags, SpvRayFlagsSkipClosestHitShaderKHRMask);
      nir_def *chit_id = nir_load_var(b, v->hit_chit_id);
      nir_push_if(b, nir_iand(b, nir_inot(b, skip_chit),
                              nir_ine_imm(b, chit_id, 0)));
      {
         nir_store_var(b, v->next_shader, chit_id, 0x1);
         nir_store_var(b, v->shader_record_ptr,
                       nir_load_var(b, v->hit_record_ptr), 0x1);
      }
      nir_push_else(b, NULL);
      {
         rt_emit_return(b, v, return_base_sp);
      }
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      nir_def *params = nir_load_var(b, v->params_addr);
      nir_def *miss_base = rt_load_param64(
         b, params, offsetof(struct hk_rt_dispatch_params, miss_addr));
      nir_def *miss_stride = rt_load_param64(
         b, params, offsetof(struct hk_rt_dispatch_params, miss_stride));

      nir_push_if(b, nir_ine_imm(b, miss_base, 0));
      {
         nir_def *entry_va = nir_iadd(
            b, miss_base,
            nir_imul(b, nir_u2u64(b, nir_ushr_imm(b, packed_sbt, 16)),
                     miss_stride));
         nir_def *miss_id = nir_load_global(
            b, 1, 32,
            nir_iadd_imm(b, entry_va, offsetof(struct hk_rt_group_handle, recursive_id)),
            .align_mul = 4);
         nir_push_if(b, nir_ine_imm(b, miss_id, 0));
         {
            nir_store_var(b, v->next_shader, miss_id, 0x1);
            nir_store_var(b, v->shader_record_ptr,
                          nir_iadd_imm(b, entry_va, HK_RT_HANDLE_SIZE), 0x1);
         }
         nir_push_else(b, NULL);
         {
            rt_emit_return(b, v, return_base_sp);
         }
         nir_pop_if(b, NULL);
      }
      nir_push_else(b, NULL);
      {
         rt_emit_return(b, v, return_base_sp);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   rt_kill_traversal_vars(b, v, true);
}

static bool
rt_nir_has_ray_queries(nir_shader *nir)
{
   nir_foreach_variable_in_list(var, &nir->variables) {
      if (var->data.ray_query)
         return true;
   }
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_function_temp_variable(var, impl) {
         if (var->data.ray_query)
            return true;
      }
   }
   return false;
}


static bool
rt_glsl_types_match(const struct glsl_type *a, const struct glsl_type *b)
{
   if (a == b)
      return true;
   if (!a || !b)
      return false;
   if (glsl_type_is_struct_or_ifc(a) && glsl_type_is_struct_or_ifc(b)) {
      if (glsl_get_length(a) != glsl_get_length(b))
         return false;
      for (unsigned i = 0; i < glsl_get_length(a); i++) {
         if (!rt_glsl_types_match(glsl_get_struct_field(a, i),
                                  glsl_get_struct_field(b, i)))
            return false;
      }
      return true;
   }
   if (glsl_type_is_array(a) && glsl_type_is_array(b)) {
      return glsl_get_length(a) == glsl_get_length(b) &&
             rt_glsl_types_match(glsl_get_array_element(a),
                                 glsl_get_array_element(b));
   }
   return glsl_get_bare_type(a) == glsl_get_bare_type(b);
}

static bool
rt_stage_is_inlineable_callable(const nir_shader *nir,
                                const struct glsl_type **out_call_type)
{
   *out_call_type = NULL;
   unsigned call_var_cnt = 0;
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_call_data) {
      *out_call_type = var->type;
      call_var_cnt++;
   }
   if (call_var_cnt > 1)
      return false;

   unsigned insn_count = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (++insn_count > 512)
            return false;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_trace_ray ||
             intr->intrinsic == nir_intrinsic_execute_callable ||
             nir_intrinsic_is_ray_query(intr->intrinsic))
            return false;
      }
   }
   return true;
}

static bool
rt_pipeline_callables_inlineable(const struct hk_rt_pipeline *pipeline)
{
   unsigned num_call = 0;
   for (uint32_t s = 0; s < pipeline->stage_count; s++) {
      if (pipeline->stages[s].stage != MESA_SHADER_CALLABLE ||
          !pipeline->stages[s].nir)
         continue;
      const struct glsl_type *cty = NULL;
      if (!rt_stage_is_inlineable_callable(pipeline->stages[s].nir, &cty))
         return false;
      num_call++;
   }
   return num_call >= 1 && num_call <= 4;
}

static void
rt_retype_call_deref_chain(nir_deref_instr *deref, const struct glsl_type *new_type)
{
   deref->modes = nir_var_function_temp;
   deref->type = new_type;
   nir_foreach_use(src, &deref->def) {
      if (nir_src_is_if(src)) continue;
      nir_instr *u = nir_src_use_instr(src);
      if (u->type != nir_instr_type_deref)
         continue;
      nir_deref_instr *child = nir_instr_as_deref(u);
      const struct glsl_type *cty = child->type;
      if (child->deref_type == nir_deref_type_struct)
         cty = glsl_get_struct_field(new_type, child->strct.index);
      else if (child->deref_type == nir_deref_type_array ||
               child->deref_type == nir_deref_type_array_wildcard)
         cty = glsl_get_array_element(new_type);
      rt_retype_call_deref_chain(child, cty);
   }
}

/* Inline direct execute_callable calls when all callable stages are small and
 * non-recursive, eliminating CPS stack spills and monolithic dispatch hops. */
static bool
rt_inline_direct_callables(nir_shader *caller, struct hk_rt_pipeline *pipeline,
                           const struct hk_rt_vars *dst_v)
{
   bool any_left = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(caller);
   struct util_dynarray calls = UTIL_DYNARRAY_INIT;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_execute_callable)
            util_dynarray_append(&calls, intr);
      }
   }

   if (calls.size == 0) {
      util_dynarray_fini(&calls);
      return false;
   }

   nir_builder b = nir_builder_create(impl);
   util_dynarray_foreach(&calls, nir_intrinsic_instr *, intr_p) {
      nir_intrinsic_instr *intr = *intr_p;
      nir_deref_instr *call_deref = nir_src_as_deref(intr->src[1]);
      if (!call_deref || call_deref->deref_type != nir_deref_type_var ||
          !nir_deref_mode_is(call_deref, nir_var_function_temp)) {
         any_left = true;
         continue;
      }
      nir_variable *caller_var = call_deref->var;

      bool all_match = true;
      for (uint32_t s = 0; s < pipeline->stage_count; s++) {
         if (pipeline->stages[s].stage != MESA_SHADER_CALLABLE ||
             !pipeline->stages[s].nir)
            continue;
         const struct glsl_type *cty = NULL;
         rt_stage_is_inlineable_callable(pipeline->stages[s].nir, &cty);
         if (cty && !rt_glsl_types_match(caller_var->type, cty)) {
            all_match = false;
            break;
         }
      }
      if (!all_match) {
         any_left = true;
         continue;
      }

      b.cursor = nir_before_instr(&intr->instr);
      nir_def *sbt_idx = intr->src[0].ssa;
      nir_def *params = nir_load_var(&b, dst_v->params_addr);
      nir_def *call_addr =
         rt_load_param64(&b, params, offsetof(struct hk_rt_dispatch_params, call_addr));
      nir_def *call_stride =
         rt_load_param64(&b, params, offsetof(struct hk_rt_dispatch_params, call_stride));

      nir_push_if(&b, nir_ine_imm(&b, call_addr, 0));
      {
         nir_def *entry =
            nir_iadd(&b, call_addr, nir_imul(&b, nir_u2u64(&b, sbt_idx), call_stride));
         nir_def *call_id = nir_load_global(
            &b, 1, 32,
            nir_iadd_imm(&b, entry, offsetof(struct hk_rt_group_handle, recursive_id)),
            .align_mul = 4);
         nir_def *old_rec = nir_load_var(&b, dst_v->shader_record_ptr);
         nir_store_var(&b, dst_v->shader_record_ptr,
                       nir_iadd_imm(&b, entry, HK_RT_HANDLE_SIZE), 0x1);

         for (uint32_t s = 0; s < pipeline->stage_count; s++) {
            if (pipeline->stages[s].stage != MESA_SHADER_CALLABLE ||
                !pipeline->stages[s].nir)
               continue;
            uint32_t *ids = NULL;
            uint32_t nids = rt_collect_stage_ids(pipeline, s, 0, &ids);
            if (!nids) {
               free(ids);
               continue;
            }
            nir_def *cond = rt_build_or_tree(&b, call_id, ids, 0, nids - 1);
            free(ids);

            nir_shader *cal = nir_shader_clone(NULL, pipeline->stages[s].nir);
            NIR_PASS(_, cal, nir_lower_explicit_io, nir_var_mem_constant,
                     nir_address_format_64bit_global);
            NIR_PASS(_, cal, nir_lower_system_values);
            NIR_PASS(_, cal, nir_lower_global_vars_to_local);
            NIR_PASS(_, cal, nir_split_var_copies);
            NIR_PASS(_, cal, nir_lower_var_copies);

            struct hk_rt_vars cv;
            hk_rt_vars_init(cal, &cv);
            struct rt_lower_sysvals_ctx sctx = {.v = &cv, .stage = MESA_SHADER_CALLABLE};
            nir_shader_intrinsics_pass(cal, rt_lower_sysvals_cb,
                                       nir_metadata_none, &sctx);
            rt_clean_returns(cal, true);

            nir_variable *cal_call_var = NULL;
            nir_foreach_variable_with_modes(v_it, cal, nir_var_shader_call_data) {
               cal_call_var = v_it;
               break;
            }
            if (cal_call_var) {
               nir_foreach_block(cblk, nir_shader_get_entrypoint(cal)) {
                  nir_foreach_instr(cinstr, cblk) {
                     if (cinstr->type != nir_instr_type_deref)
                        continue;
                     nir_deref_instr *d = nir_instr_as_deref(cinstr);
                     if (d->deref_type == nir_deref_type_var && d->var == cal_call_var)
                        rt_retype_call_deref_chain(d, caller_var->type);
                  }
               }
            }

            nir_push_if(&b, cond);
            {
               struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
               hk_rt_vars_remap(remap, &cv, dst_v);
               if (cal_call_var)
                  _mesa_hash_table_insert(remap, cal_call_var, caller_var);
               rt_inline_constants(caller, cal);
               nir_inline_function_impl(&b, nir_shader_get_entrypoint(cal), NULL, remap);
               _mesa_hash_table_destroy(remap, NULL);
            }
            nir_pop_if(&b, NULL);
            ralloc_free(cal);
         }

         nir_store_var(&b, dst_v->shader_record_ptr, old_rec, 0x1);
      }
      nir_pop_if(&b, NULL);

      nir_instr_remove(&intr->instr);
   }

   util_dynarray_fini(&calls);
   nir_progress(true, impl, nir_metadata_none);
   return any_left;
}

/* Preprocess a recursive RT stage (rgen/chit/miss/callable) before CPS split
 * (or direct inline for single-traceRayEXT rgen). */
static nir_shader *
rt_prepare_stage_nir(void *mem_ctx, struct hk_device *dev,
                     struct hk_rt_pipeline *pipeline, uint32_t stage_idx,
                     bool inline_callables, bool *any_callable_left,
                     struct hk_rt_vars *sv_out)
{
   mesa_shader_stage stg = pipeline->stages[stage_idx].stage;
   nir_shader *part0 = nir_shader_clone(mem_ctx, pipeline->stages[stage_idx].nir);

   NIR_PASS(_, part0, nir_lower_explicit_io, nir_var_mem_constant,
            nir_address_format_64bit_global);
   NIR_PASS(_, part0, nir_lower_system_values);
   NIR_PASS(_, part0, nir_lower_global_vars_to_local);
   NIR_PASS(_, part0, nir_split_var_copies);
   NIR_PASS(_, part0, nir_lower_var_copies);

   hk_rt_vars_init(part0, sv_out);

   if (inline_callables && stg != MESA_SHADER_CALLABLE) {
      if (rt_inline_direct_callables(part0, pipeline, sv_out))
         *any_callable_left = true;
      NIR_PASS(_, part0, nir_split_var_copies);
      NIR_PASS(_, part0, nir_lower_var_copies);
   }

   if (rt_nir_has_ray_queries(part0)) {
      NIR_PASS(_, part0, nir_lower_vars_to_ssa);
      NIR_PASS(_, part0, nir_opt_copy_prop);
      NIR_PASS(_, part0, nir_opt_constant_folding);
      NIR_PASS(_, part0, nir_opt_dce);
      NIR_PASS(_, part0, nir_opt_ray_queries);
      NIR_PASS(_, part0, hk_nir_lower_ray_queries, hk_rt_hw_available(dev),
               false, sv_out->hw_claimed_as, sv_out->stack_base,
               sv_out->params_addr);
      NIR_PASS(_, part0, nir_split_var_copies);
      NIR_PASS(_, part0, nir_split_struct_vars, nir_var_function_temp);
      NIR_PASS(_, part0, nir_lower_var_copies);
   }

   NIR_PASS(_, part0, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp, 16);
   NIR_PASS(_, part0, nir_lower_vars_to_ssa);
   bool opt_prog;
   do {
      opt_prog = false;
      NIR_PASS(opt_prog, part0, nir_opt_copy_prop);
      NIR_PASS(opt_prog, part0, nir_opt_constant_folding);
      NIR_PASS(opt_prog, part0, nir_opt_algebraic);
      NIR_PASS(opt_prog, part0, nir_opt_cse);
      NIR_PASS(opt_prog, part0, nir_opt_dead_cf);
      NIR_PASS(opt_prog, part0, nir_opt_dce);
      NIR_PASS(opt_prog, part0, nir_opt_remove_phis);
      NIR_PASS(opt_prog, part0, nir_opt_undef);
   } while (opt_prog);

   NIR_PASS(_, part0, nir_remove_dead_variables, nir_var_function_temp, NULL);
   NIR_PASS(_, part0, nir_lower_vars_to_explicit_types, nir_var_function_temp,
            glsl_get_natural_size_align_bytes);
   NIR_PASS(_, part0, nir_lower_explicit_io, nir_var_function_temp,
            nir_address_format_32bit_offset);
   NIR_PASS(_, part0, nir_remove_dead_variables, nir_var_function_temp, NULL);
   rt_lower_call_and_attrib_derefs(part0, sv_out, stg);
   nir_shader_intrinsics_pass(part0, rt_hoist_sysvals_cb, nir_metadata_none,
                              NULL);
   struct rt_lower_sysvals_ctx sctx = {.v = sv_out, .stage = stg};
   nir_shader_intrinsics_pass(part0, rt_lower_sysvals_cb, nir_metadata_none,
                              &sctx);

   NIR_PASS(_, part0, nir_split_var_copies);
   NIR_PASS(_, part0, nir_split_struct_vars, nir_var_function_temp);
   NIR_PASS(_, part0, nir_lower_var_copies);
   NIR_PASS(_, part0, nir_lower_vars_to_ssa);
   NIR_PASS(_, part0, nir_opt_copy_prop);
   NIR_PASS(_, part0, nir_opt_constant_folding);
   NIR_PASS(_, part0, nir_opt_algebraic);
   NIR_PASS(_, part0, nir_opt_dce);
   NIR_PASS(_, part0, nir_remove_dead_variables, nir_var_function_temp, NULL);
   NIR_PASS(_, part0, nir_lower_vars_to_explicit_types, nir_var_function_temp,
            glsl_get_natural_size_align_bytes);
   NIR_PASS(_, part0, nir_lower_explicit_io, nir_var_function_temp,
            nir_address_format_32bit_offset);
   NIR_PASS(_, part0, nir_remove_dead_variables, nir_var_function_temp, NULL);

   NIR_PASS(_, part0, nir_opt_copy_prop);
   NIR_PASS(_, part0, nir_opt_constant_folding);
   NIR_PASS(_, part0, nir_opt_cse);
   NIR_PASS(_, part0, nir_opt_dead_cf);
   NIR_PASS(_, part0, nir_opt_dce);
   NIR_PASS(_, part0, nir_opt_remove_phis);
   return part0;
}

/* Emit the CPS dispatch loop (or straight-line non-recursive fast path when
 * skip_rgen_stage >= 0 and no hit/miss/callable stage makes recursive calls). */
static void
rt_emit_cps_dispatch(nir_builder *b, struct hk_device *dev,
                     struct hk_rt_pipeline *pipeline, const struct hk_rt_vars *v,
                     bool inline_callables, bool any_callable_left_init,
                     int skip_rgen_stage, uint32_t return_base_sp)
{
   void *parts_ctx = ralloc_context(NULL);
   struct util_dynarray tree_cases = UTIL_DYNARRAY_INIT;
   struct util_dynarray resume_cases = UTIL_DYNARRAY_INIT;
   struct rt_multi_case {
      uint32_t *ids;
      uint32_t nids;
      nir_shader *part;
      struct hk_rt_vars pv;
   };
   struct util_dynarray multi_cases = UTIL_DYNARRAY_INIT;
   uint32_t next_resume_id = HK_RT_CASE_RESUME_BIT;
   bool any_callable_left = any_callable_left_init;
   bool any_recursive_call = false;

   for (int pass = 0; pass < 2; pass++)
   for (uint32_t s = 0; s < pipeline->stage_count; s++) {
      if ((int)s == skip_rgen_stage)
         continue;
      mesa_shader_stage stg = pipeline->stages[s].stage;
      if (!pipeline->stages[s].nir)
         continue;
      if (pass == 0) {
         if (stg != MESA_SHADER_RAYGEN &&
             stg != MESA_SHADER_CLOSEST_HIT &&
             stg != MESA_SHADER_MISS)
            continue;
      } else {
         if (stg != MESA_SHADER_CALLABLE || !any_callable_left)
            continue;
      }

      uint32_t *ids = NULL;
      uint32_t nids = rt_collect_stage_ids(pipeline, s, 0, &ids);
      if (!nids) {
         free(ids);
         continue;
      }

      struct hk_rt_vars sv;
      nir_shader *part0 = rt_prepare_stage_nir(
         parts_ctx, dev, pipeline, s, inline_callables, &any_callable_left, &sv);

      nir_shader **resume_shaders = NULL;
      uint32_t num_resumes = 0;
      const nir_lower_shader_calls_options call_opts = {
         .address_format = nir_address_format_32bit_offset,
         .stack_alignment = 16,
         .localized_loads = true,
      };
      nir_lower_shader_calls(part0, &call_opts, &resume_shaders,
                             &num_resumes, parts_ctx);
      if (num_resumes > 0)
         any_recursive_call = true;

      uint32_t stage_stack = ALIGN_POT(part0->scratch_size, 16u);
      for (uint32_t r = 0; r < num_resumes; r++) {
         stage_stack =
            MAX2(stage_stack, ALIGN_POT(resume_shaders[r]->scratch_size, 16u));
      }
      pipeline->stages[s].stack_size = stage_stack + HK_RT_LINKAGE_SIZE;

      uint32_t resume_base = next_resume_id;
      next_resume_id += num_resumes;

      for (uint32_t p = 0; p <= num_resumes; p++) {
         nir_shader *part = (p == 0) ? part0 : resume_shaders[p - 1];
         struct hk_rt_vars pv = sv;
         if (p > 0) {
            memset(&pv, 0, sizeof(pv));
            nir_foreach_variable_in_list(var, &part->variables) {
               if (!var->name)
                  continue;
#define MATCH(field, nm)                                                          if (!strcmp(var->name, "rt_" nm))                                                 pv.field = var;
               MATCH(params_addr, "params_addr")
               else MATCH(stack_base, "stack_base")
               else MATCH(stack_ptr, "stack_ptr")
               else MATCH(arg_offset, "arg_offset")
               else MATCH(next_shader, "next_shader")
               else MATCH(shader_record_ptr, "shader_record_ptr")
               else MATCH(ray_accel_struct, "ray_as")
               else MATCH(ray_flags, "ray_flags")
               else MATCH(ray_packed_sbt, "ray_packed_sbt")
               else MATCH(ray_origin, "ray_orig")
               else MATCH(ray_tmin, "ray_tmin")
               else MATCH(ray_direction, "ray_dir")
               else MATCH(ray_tmax, "ray_tmax")
               else MATCH(hit_found, "hit_found")
               else MATCH(hit_t, "hit_t")
               else MATCH(hit_kind, "hit_kind")
               else MATCH(hit_prim_addr, "hit_prim_addr")
               else MATCH(hit_prim_id, "hit_prim_id")
               else MATCH(hit_geom_id, "hit_geom_id")
               else MATCH(hit_inst_addr, "hit_inst_addr")
               else MATCH(hit_chit_id, "hit_chit_id")
               else MATCH(hit_record_ptr, "hit_rec_ptr")
               else MATCH(cand_t, "cand_t")
               else MATCH(cand_kind, "cand_kind")
               else MATCH(cand_prim_addr, "cand_prim_addr")
               else MATCH(cand_prim_id, "cand_prim_id")
               else MATCH(cand_geom_id, "cand_geom_id")
               else MATCH(cand_inst_addr, "cand_inst_addr")
               else MATCH(cand_obj_orig, "cand_obj_orig")
               else MATCH(cand_obj_dir, "cand_obj_dir")
               else MATCH(cand_opaque, "cand_opaque")
               else MATCH(cand_chit_id, "cand_chit_id")
               else MATCH(cand_ahit_id, "cand_ahit_id")
               else MATCH(cand_record_ptr, "cand_rec_ptr")
               else MATCH(ahit_status, "ahit_status")
               else MATCH(trav_break, "trav_break")
               else MATCH(hw_claimed_as, "hw_claimed_as")
#undef MATCH
            }
#define ENSURE(field, ty, nm)                                                     if (!pv.field)                                                                    pv.field = nir_variable_create(part, nir_var_shader_temp, (ty), "rt_" nm);
            ENSURE(params_addr, glsl_uint64_t_type(), "params_addr")
            ENSURE(stack_base, glsl_uint64_t_type(), "stack_base")
            ENSURE(stack_ptr, glsl_uint_type(), "stack_ptr")
            ENSURE(arg_offset, glsl_uint_type(), "arg_offset")
            ENSURE(next_shader, glsl_uint_type(), "next_shader")
            ENSURE(shader_record_ptr, glsl_uint64_t_type(), "shader_record_ptr")
            ENSURE(ray_accel_struct, glsl_uint64_t_type(), "ray_as")
            ENSURE(ray_flags, glsl_uint_type(), "ray_flags")
            ENSURE(ray_packed_sbt, glsl_uint_type(), "ray_packed_sbt")
            ENSURE(ray_origin, glsl_vec_type(3), "ray_orig")
            ENSURE(ray_tmin, glsl_float_type(), "ray_tmin")
            ENSURE(ray_direction, glsl_vec_type(3), "ray_dir")
            ENSURE(ray_tmax, glsl_float_type(), "ray_tmax")
            ENSURE(hit_found, glsl_bool_type(), "hit_found")
            ENSURE(hit_t, glsl_float_type(), "hit_t")
            ENSURE(hit_kind, glsl_uint_type(), "hit_kind")
            ENSURE(hit_prim_addr, glsl_uint64_t_type(), "hit_prim_addr")
            ENSURE(hit_prim_id, glsl_uint_type(), "hit_prim_id")
            ENSURE(hit_geom_id, glsl_uint_type(), "hit_geom_id")
            ENSURE(hit_inst_addr, glsl_uint64_t_type(), "hit_inst_addr")
            ENSURE(hit_chit_id, glsl_uint_type(), "hit_chit_id")
            ENSURE(hit_record_ptr, glsl_uint64_t_type(), "hit_rec_ptr")
            ENSURE(cand_t, glsl_float_type(), "cand_t")
            ENSURE(cand_kind, glsl_uint_type(), "cand_kind")
            ENSURE(cand_prim_addr, glsl_uint64_t_type(), "cand_prim_addr")
            ENSURE(cand_prim_id, glsl_uint_type(), "cand_prim_id")
            ENSURE(cand_geom_id, glsl_uint_type(), "cand_geom_id")
            ENSURE(cand_inst_addr, glsl_uint64_t_type(), "cand_inst_addr")
            ENSURE(cand_obj_orig, glsl_vec_type(3), "cand_obj_orig")
            ENSURE(cand_obj_dir, glsl_vec_type(3), "cand_obj_dir")
            ENSURE(cand_opaque, glsl_bool_type(), "cand_opaque")
            ENSURE(cand_chit_id, glsl_uint_type(), "cand_chit_id")
            ENSURE(cand_ahit_id, glsl_uint_type(), "cand_ahit_id")
            ENSURE(cand_record_ptr, glsl_uint64_t_type(), "cand_rec_ptr")
            ENSURE(ahit_status, glsl_uint_type(), "ahit_status")
            ENSURE(trav_break, glsl_bool_type(), "trav_break")
            ENSURE(hw_claimed_as, glsl_uint64_t_type(), "hw_claimed_as")
#undef ENSURE
         }

         nir_function_impl *pimpl = nir_shader_get_entrypoint(part);
         nir_variable *called_var = nir_local_variable_create(
            pimpl, glsl_bool_type(), "rt_called");
         nir_builder pb = nir_builder_at(nir_before_impl(pimpl));
         nir_store_var(&pb, called_var, nir_imm_false(&pb), 0x1);

         nir_shader_intrinsics_pass(part, rt_lower_call_scratch_cb,
                                    nir_metadata_none, &pv);
         part->scratch_size = 0;

         struct rt_lower_calls_ctx cctx = {
            .v = &pv,
            .called_var = called_var,
            .resume_base_id = resume_base,
         };
         nir_shader_intrinsics_pass(part, rt_lower_cps_calls_cb,
                                    nir_metadata_none, &cctx);
         rt_clean_returns(part, true);

         pb = nir_builder_at(nir_after_impl(pimpl));
         nir_push_if(&pb, nir_inot(&pb, nir_load_var(&pb, called_var)));
         {
            rt_emit_return(&pb, &pv, return_base_sp);
         }
         nir_pop_if(&pb, NULL);

         if (p == 0 && nids > 1) {
            struct rt_multi_case mc = {
               .ids = ids,
               .nids = nids,
               .part = part,
               .pv = pv,
            };
            util_dynarray_append(&multi_cases, mc);
            ids = NULL;
         } else {
            struct rt_dispatch_case dc = {
               .id = (p == 0) ? ids[0] : (resume_base + (p - 1)),
               .part = part,
               .pv = pv,
            };
            if (p == 0)
               util_dynarray_append(&tree_cases, dc);
            else
               util_dynarray_append(&resume_cases, dc);
         }
      }
      free(ids);
   }

   uint32_t ntree = util_dynarray_num_elements(&tree_cases, struct rt_dispatch_case);
   if (ntree > 0)
      qsort(tree_cases.data, ntree, sizeof(struct rt_dispatch_case), rt_cmp_dispatch_case);
   uint32_t nresume = util_dynarray_num_elements(&resume_cases, struct rt_dispatch_case);
   if (nresume > 0)
      qsort(resume_cases.data, nresume, sizeof(struct rt_dispatch_case), rt_cmp_dispatch_case);

   /* Straight-line fast path: when rgen is inlined outside CPS and NO hit/miss
    * stage calls traceRayEXT/executeCallableEXT, emit ZERO CPS loop! */
   const bool straight_line = (skip_rgen_stage >= 0 && !any_recursive_call);
   if (straight_line) {
      rt_emit_traversal_case(b, pipeline, v, hk_rt_hw_available(dev), return_base_sp);
      nir_def *cur_id = nir_load_var(b, v->next_shader);
      nir_push_if(b, nir_ine_imm(b, cur_id, 0));
      {
         util_dynarray_foreach(&multi_cases, struct rt_multi_case, mc) {
            nir_def *cond = rt_build_or_tree(b, cur_id, mc->ids, 0, mc->nids - 1);
            nir_push_if(b, cond);
            {
               rt_inline_stage_shader(b, mc->part, &mc->pv, v);
            }
            nir_pop_if(b, NULL);
         }
         if (ntree > 0)
            rt_emit_dispatch_tree(b, tree_cases.data, 0, ntree - 1, cur_id, v);
      }
      nir_pop_if(b, NULL);
   } else {
      nir_push_loop(b);
      {
         nir_def *cur_id = nir_load_var(b, v->next_shader);
         nir_push_if(b, nir_ieq_imm(b, cur_id, 0));
         {
            nir_jump(b, nir_jump_break);
         }
         nir_pop_if(b, NULL);

         nir_push_if(b, nir_ieq_imm(b, cur_id, HK_RT_CASE_TRAVERSAL));
         {
            rt_emit_traversal_case(b, pipeline, v, hk_rt_hw_available(dev),
                                   return_base_sp);
         }
         nir_pop_if(b, NULL);
         cur_id = nir_load_var(b, v->next_shader);
         nir_push_if(b, nir_ieq_imm(b, cur_id, 0));
         {
            nir_jump(b, nir_jump_break);
         }
         nir_pop_if(b, NULL);

         /* Primary shader dispatch (rgen/rchit/rmiss/rcall, id < RESUME_BIT). */
         nir_push_if(b, nir_ult_imm(b, cur_id, HK_RT_CASE_RESUME_BIT));
         {
            util_dynarray_foreach(&multi_cases, struct rt_multi_case, mc) {
               nir_def *cond = rt_build_or_tree(b, cur_id, mc->ids, 0, mc->nids - 1);
               nir_push_if(b, cond);
               {
                  rt_inline_stage_shader(b, mc->part, &mc->pv, v);
               }
               nir_pop_if(b, NULL);
            }
            if (ntree > 0)
               rt_emit_dispatch_tree(b, tree_cases.data, 0, ntree - 1, cur_id, v);
         }
         nir_pop_if(b, NULL);

         {
            nir_def *u32_u = nir_undef(b, 1, 32);
            nir_def *u64_u = nir_undef(b, 1, 64);
            nir_store_var(b, v->hit_t, u32_u, 0x1);
            nir_store_var(b, v->hit_kind, u32_u, 0x1);
            nir_store_var(b, v->hit_prim_addr, u64_u, 0x1);
            nir_store_var(b, v->hit_prim_id, u32_u, 0x1);
            nir_store_var(b, v->hit_geom_id, u32_u, 0x1);
            nir_store_var(b, v->hit_inst_addr, u64_u, 0x1);
         }

         /* Single-pass resume dispatch (no inner loop) */
         if (nresume > 0) {
            nir_def *rid = nir_load_var(b, v->next_shader);
            nir_push_if(b, nir_uge_imm(b, rid, HK_RT_CASE_RESUME_BIT));
            {
               rt_emit_dispatch_tree(b, resume_cases.data, 0, nresume - 1, rid, v);
            }
            nir_pop_if(b, NULL);
         }
      }
      nir_pop_loop(b, NULL);
   }

   util_dynarray_foreach(&multi_cases, struct rt_multi_case, mc)
      free(mc->ids);
   util_dynarray_fini(&multi_cases);
   util_dynarray_fini(&tree_cases);
   util_dynarray_fini(&resume_cases);
   ralloc_free(parts_ctx);
}

static VkResult
hk_rt_compile_monolithic(struct hk_device *dev, struct hk_rt_pipeline *pipeline,
                         const struct vk_pipeline_layout *layout,
                         const struct vk_pipeline_robustness_state *rs,
                         const VkAllocationCallbacks *pAllocator)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   const nir_shader_compiler_options *nir_opts =
      hk_get_nir_options(&pdev->vk, MESA_SHADER_COMPUTE, rs);

   nir_builder _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                   nir_opts, "hk_rt_monolithic");
   nir_builder *b = &_b;
   nir_shader *mono = b->shader;
   mono->info.internal = false;
   mono->info.workgroup_size[0] = 32;
   mono->info.workgroup_size[1] = 1;
   mono->info.workgroup_size[2] = 1;

   struct hk_rt_vars v;
   hk_rt_vars_init(mono, &v);

   /* Load hk_rt_dispatch_params pointer from root descriptor table. */
   nir_def *root_addr = nir_load_root_agx(b);
   nir_def *params_addr = nir_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, root_addr, hk_root_descriptor_offset(cs.rt_params_addr)),
      .align_mul = 8, .access = ACCESS_CAN_SPECULATE);
   nir_store_var(b, v.params_addr, params_addr, 0x1);

   /* Resolve launch_size (and SBT fields for Indirect2) from GPU memory if
    * indirect_addr != 0, otherwise from params_addr directly. */
   nir_def *indirect_addr = rt_load_param64(
      b, params_addr, offsetof(struct hk_rt_dispatch_params, indirect_addr));
   nir_def *is_indirect2 = rt_load_param32(
      b, params_addr, offsetof(struct hk_rt_dispatch_params, is_indirect2));

   nir_variable *lsize_var = nir_local_variable_create(
      b->impl, glsl_vector_type(GLSL_TYPE_UINT, 3), "rt_lsize");
   nir_variable *rgen_addr_var =
      nir_local_variable_create(b->impl, glsl_uint64_t_type(), "rt_rgen_addr");

   nir_push_if(b, nir_ine_imm(b, indirect_addr, 0));
   {
      nir_push_if(b, nir_ine_imm(b, is_indirect2, 0));
      {
         /* VkTraceRaysIndirectCommand2KHR:
          *   0:  raygenShaderRecordAddress (u64)
          *   8:  raygenShaderRecordSize (u64)
          *   16: missShaderBindingTableAddress (u64)
          *   24: missShaderBindingTableSize (u64)
          *   32: missShaderBindingTableStride (u64)
          *   40: hitShaderBindingTableAddress (u64)
          *   48: hitShaderBindingTableSize (u64)
          *   56: hitShaderBindingTableStride (u64)
          *   64: callableShaderBindingTableAddress (u64)
          *   72: callableShaderBindingTableSize (u64)
          *   80: callableShaderBindingTableStride (u64)
          *   88: width, height, depth (u32 x 3)
          * Notice: offsets 0..87 match hk_rt_dispatch_params exactly!
          */
         nir_store_var(b, v.params_addr, indirect_addr, 0x1);
         nir_def *rg =
            nir_load_global(b, 1, 64, indirect_addr, .align_mul = 8);
         nir_store_var(b, rgen_addr_var, rg, 0x1);
         nir_def *whd = nir_load_global(
            b, 3, 32,
            nir_iadd_imm(b, indirect_addr,
                         offsetof(VkTraceRaysIndirectCommand2KHR, width)),
            .align_mul = 4);
         nir_store_var(b, lsize_var, whd, 0x7);
      }
      nir_push_else(b, NULL);
      {
         /* VkTraceRaysIndirectCommandKHR: width, height, depth at +0. */
         nir_def *rg = rt_load_param64(
            b, params_addr, offsetof(struct hk_rt_dispatch_params, raygen_addr));
         nir_store_var(b, rgen_addr_var, rg, 0x1);
         nir_def *whd =
            nir_load_global(b, 3, 32, indirect_addr, .align_mul = 4);
         nir_store_var(b, lsize_var, whd, 0x7);
      }
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      nir_def *rg = rt_load_param64(
         b, params_addr, offsetof(struct hk_rt_dispatch_params, raygen_addr));
      nir_store_var(b, rgen_addr_var, rg, 0x1);
      nir_def *whd = nir_load_global(
         b, 3, 32,
         nir_iadd_imm(b, params_addr,
                      offsetof(struct hk_rt_dispatch_params, launch_size)),
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
      nir_store_var(b, lsize_var, whd, 0x7);
   }
   nir_pop_if(b, NULL);

   /* Per-worker exclusive call stack slice. */
   nir_def *slot_id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *num_workers = rt_load_param32(
      b, params_addr, offsetof(struct hk_rt_dispatch_params, num_workers));
   nir_def *sbase_all = rt_load_param64(
      b, params_addr, offsetof(struct hk_rt_dispatch_params, stack_base));
   nir_def *sstride = rt_load_param32(
      b, params_addr, offsetof(struct hk_rt_dispatch_params, stack_stride));
   nir_store_var(
      b, v.stack_base,
      nir_iadd(b, sbase_all, nir_imul(b, nir_u2u64(b, slot_id), nir_u2u64(b, sstride))),
      0x1);

   nir_def *lsize = nir_load_var(b, lsize_var);
   nir_def *W = nir_channel(b, lsize, 0);
   nir_def *H = nir_channel(b, lsize, 1);
   nir_def *D = nir_channel(b, lsize, 2);
   nir_def *WH = nir_imul(b, W, H);
   nir_def *total_rays = nir_imul(b, WH, D);

   nir_def *rgen_addr = nir_load_var(b, rgen_addr_var);

   if (hk_rt_hw_available(dev))
      hk_nir_emit_rt_hw_config(b, true);

   /* Persistent worker loop: stash outer dispatch constants in per-worker
    * L1-hot stack header (+32..+79) so zero outer vars occupy GPRs across CPS. */
   nir_push_if(b, nir_iand(b, nir_ine_imm(b, rgen_addr, 0),
                           nir_ine_imm(b, total_rays, 0)));
   {
      nir_def *rgen_id_init = nir_load_global(
         b, 1, 32,
         nir_iadd_imm(b, rgen_addr,
                      offsetof(struct hk_rt_group_handle, recursive_id)),
         .align_mul = 4);
      nir_def *rgen_rec_init = nir_iadd_imm(b, rgen_addr, HK_RT_HANDLE_SIZE);

      nir_store_var(b, v.hw_claimed_as, nir_imm_int64(b, 0), 0x1);

      nir_def *use_tiles_init = nir_iand(b, nir_uge_imm(b, W, 8u), nir_uge_imm(b, H, 4u));
      nir_def *tiles_x_init = nir_ushr_imm(b, nir_iadd_imm(b, W, 7u), 3);
      nir_def *tiles_y_init = nir_ushr_imm(b, nir_iadd_imm(b, H, 3u), 2);
      nir_def *total_tiled =
         nir_ishl_imm(b, nir_imul(b, nir_imul(b, tiles_x_init, tiles_y_init), D), 5);
      nir_def *loop_end_init = nir_bcsel(b, use_tiles_init, total_tiled, total_rays);

      nir_def *sb_init = nir_load_var(b, v.stack_base);
      nir_store_global(b, nir_vec4(b, W, H, D, loop_end_init),
                       nir_iadd_imm(b, sb_init, HK_RT_HDR_W), .align_mul = 16);
      nir_store_global(b, nir_vec2(b, rgen_id_init, num_workers),
                       nir_iadd_imm(b, sb_init, HK_RT_HDR_RGEN_ID), .align_mul = 8);
      nir_store_global(b, rgen_rec_init,
                       nir_iadd_imm(b, sb_init, HK_RT_HDR_RGEN_REC), .align_mul = 8);
      nir_store_global(b, slot_id, nir_iadd_imm(b, sb_init, HK_RT_HDR_RAY_IDX),
                       .align_mul = 4);
      nir_store_global(b, params_addr, nir_iadd_imm(b, sb_init, HK_RT_HDR_ORIG_PARAMS),
                       .align_mul = 8);

      nir_push_loop(b);
      {
         nir_def *sb_cur = nir_load_var(b, v.stack_base);
         nir_def *hdr0 = nir_load_global(b, 4, 32, nir_iadd_imm(b, sb_cur, HK_RT_HDR_W),
                                         .align_mul = 16);
         nir_def *W_cur = nir_channel(b, hdr0, 0);
         nir_def *H_cur = nir_channel(b, hdr0, 1);
         nir_def *D_cur = nir_channel(b, hdr0, 2);
         nir_def *loop_end = nir_channel(b, hdr0, 3);
         nir_def *use_tiles = nir_iand(b, nir_uge_imm(b, W_cur, 8u), nir_uge_imm(b, H_cur, 4u));

         nir_variable *v_lx = nir_local_variable_create(b->impl, glsl_uint_type(), "rt_lx");
         nir_variable *v_ly = nir_local_variable_create(b->impl, glsl_uint_type(), "rt_ly");
         nir_variable *v_lz = nir_local_variable_create(b->impl, glsl_uint_type(), "rt_lz");
         nir_push_if(b, use_tiles);
         {
            /* Dynamic warp-level work-stealing: 1 atomic per 32-lane 8x4 tile
             * eliminates tail load imbalance with small L2-resident worker count! */
            nir_def *lane = nir_iand_imm(
               b, nir_load_global(b, 1, 32, nir_iadd_imm(b, sb_cur, HK_RT_HDR_RAY_IDX),
                                  .align_mul = 4),
               31u);
            nir_def *orig_params = nir_load_global(
               b, 1, 64, nir_iadd_imm(b, sb_cur, HK_RT_HDR_ORIG_PARAMS), .align_mul = 8);
            nir_variable *v_tidx = nir_local_variable_create(b->impl, glsl_uint_type(), "rt_tidx");
            nir_store_var(b, v_tidx, nir_imm_int(b, 0), 0x1);
            nir_push_if(b, nir_ieq_imm(b, lane, 0));
            {
               nir_def *cnt_addr = nir_iadd_imm(
                  b, orig_params,
                  offsetof(struct hk_rt_dispatch_params, next_tile));
               nir_def *t = nir_global_atomic(
                  b, 32, cnt_addr, nir_imm_int(b, 1),
                  .atomic_op = nir_atomic_op_iadd);
               nir_store_var(b, v_tidx, t, 0x1);
            }
            nir_pop_if(b, NULL);
            nir_def *tidx = nir_read_first_invocation(b, nir_load_var(b, v_tidx));
            nir_push_if(b, nir_uge(b, tidx, nir_ushr_imm(b, loop_end, 5)));
            {
               nir_jump(b, nir_jump_break);
            }
            nir_pop_if(b, NULL);

            nir_def *tiles_x = nir_ushr_imm(b, nir_iadd_imm(b, W_cur, 7u), 3);
            nir_def *tiles_y = nir_ushr_imm(b, nir_iadd_imm(b, H_cur, 3u), 2);
            nir_variable *v_tx = nir_local_variable_create(b->impl, glsl_uint_type(), "rt_tx");
            nir_variable *v_tyz = nir_local_variable_create(b->impl, glsl_uint_type(), "rt_tyz");
            nir_def *tx_is_pow2 = nir_ieq_imm(
               b, nir_iand(b, tiles_x, nir_iadd_imm(b, tiles_x, -1)), 0);
            nir_push_if(b, tx_is_pow2);
            {
               nir_store_var(b, v_tx, nir_iand(b, tidx, nir_iadd_imm(b, tiles_x, -1)), 0x1);
               nir_store_var(b, v_tyz, nir_ushr(b, tidx, nir_find_lsb(b, tiles_x)), 0x1);
            }
            nir_push_else(b, NULL);
            {
               nir_store_var(b, v_tx, nir_umod(b, tidx, tiles_x), 0x1);
               nir_store_var(b, v_tyz, nir_udiv(b, tidx, tiles_x), 0x1);
            }
            nir_pop_if(b, NULL);

            nir_def *tx = nir_load_var(b, v_tx);
            nir_def *tyz = nir_load_var(b, v_tyz);
            nir_variable *v_ty = nir_local_variable_create(b->impl, glsl_uint_type(), "rt_ty");
            nir_variable *v_tz = nir_local_variable_create(b->impl, glsl_uint_type(), "rt_tz");
            nir_push_if(b, nir_ieq_imm(b, D_cur, 1u));
            {
               nir_store_var(b, v_ty, tyz, 0x1);
               nir_store_var(b, v_tz, nir_imm_int(b, 0), 0x1);
            }
            nir_push_else(b, NULL);
            {
               nir_store_var(b, v_ty, nir_umod(b, tyz, tiles_y), 0x1);
               nir_store_var(b, v_tz, nir_udiv(b, tyz, tiles_y), 0x1);
            }
            nir_pop_if(b, NULL);

            nir_store_var(b, v_lx, nir_ior(b, nir_ishl_imm(b, tx, 3), nir_iand_imm(b, lane, 7u)), 0x1);
            nir_store_var(b, v_ly, nir_ior(b, nir_ishl_imm(b, nir_load_var(b, v_ty), 2), nir_ushr_imm(b, lane, 3)), 0x1);
            nir_store_var(b, v_lz, nir_load_var(b, v_tz), 0x1);
         }
         nir_push_else(b, NULL);
         {
            nir_def *ridx_lin = nir_load_global(b, 1, 32, nir_iadd_imm(b, sb_cur, HK_RT_HDR_RAY_IDX),
                                                .align_mul = 4);
            nir_push_if(b, nir_uge(b, ridx_lin, loop_end));
            {
               nir_jump(b, nir_jump_break);
            }
            nir_pop_if(b, NULL);
            nir_def *nworkers_cur = nir_load_global(
               b, 1, 32, nir_iadd_imm(b, sb_cur, HK_RT_HDR_NUM_WORKERS), .align_mul = 4);
            nir_store_global(b, nir_iadd(b, ridx_lin, nworkers_cur),
                             nir_iadd_imm(b, sb_cur, HK_RT_HDR_RAY_IDX), .align_mul = 4);
            nir_def *lin_x = nir_umod(b, ridx_lin, W_cur);
            nir_def *row = nir_udiv(b, ridx_lin, W_cur);
            nir_def *lin_y = nir_umod(b, row, H_cur);
            nir_def *lin_z = nir_udiv(b, row, H_cur);
            nir_store_var(b, v_lx, lin_x, 0x1);
            nir_store_var(b, v_ly, lin_y, 0x1);
            nir_store_var(b, v_lz, lin_z, 0x1);
         }
         nir_pop_if(b, NULL);

         nir_def *rgen_id = nir_load_global(b, 1, 32, nir_iadd_imm(b, sb_cur, HK_RT_HDR_RGEN_ID),
                                            .align_mul = 4);
         nir_def *rgen_rec = nir_load_global(b, 1, 64, nir_iadd_imm(b, sb_cur, HK_RT_HDR_RGEN_REC),
                                             .align_mul = 8);

         nir_def *lx = nir_load_var(b, v_lx);
         nir_def *ly = nir_load_var(b, v_ly);
         nir_def *lz = nir_load_var(b, v_lz);
         nir_push_if(b, nir_iand(b, nir_ult(b, lx, W_cur), nir_ult(b, ly, H_cur)));
         {
         nir_store_global(b, nir_vec3(b, lx, ly, lz),
                          nir_iadd_imm(b, sb_cur, HK_RT_HDR_LAUNCH_ID), .align_mul = 16);
         nir_store_var(b, v.stack_ptr, nir_imm_int(b, HK_RT_STACK_BASE_OFF), 0x1);
         nir_store_var(b, v.arg_offset, nir_imm_int(b, 0), 0x1);
         nir_store_var(b, v.shader_record_ptr, rgen_rec, 0x1);
         nir_store_var(b, v.next_shader, rgen_id, 0x1);

         /* Fast path: when the pipeline has a single raygen stage with <= 1
          * traceRayEXT and 0 remaining executeCallableEXT, inline rgen directly
          * OUTSIDE the CPS loop! Eliminates rgen CPS frame spill/reload,
          * Depth-0 linkage traffic, and keeps all samples warp-converged. */
         const bool inline_callables = rt_pipeline_callables_inlineable(pipeline);
         int single_rgen = -1;
         uint32_t rgen_count = 0;
         for (uint32_t s = 0; s < pipeline->stage_count; s++) {
            if (pipeline->stages[s].stage == MESA_SHADER_RAYGEN &&
                pipeline->stages[s].nir) {
               single_rgen = (int)s;
               rgen_count++;
            }
         }

         bool did_inline_rgen = false;
         if (rgen_count == 1) {
            uint32_t *rgen_ids = NULL;
            uint32_t rgen_nids = rt_collect_stage_ids(pipeline, single_rgen, 0, &rgen_ids);
            if (rgen_nids > 0) {
               void *rgen_ctx = ralloc_context(NULL);
               struct hk_rt_vars rgen_sv;
               bool rgen_call_left = !inline_callables;
               nir_shader *rgen_nir = rt_prepare_stage_nir(
                  rgen_ctx, dev, pipeline, single_rgen, inline_callables,
                  &rgen_call_left, &rgen_sv);
               nir_intrinsic_instr *only_trace = NULL;
               uint32_t n_trace = 0, n_call = 0;
               nir_foreach_block(blk, nir_shader_get_entrypoint(rgen_nir)) {
                  nir_foreach_instr(ins, blk) {
                     if (ins->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *ii = nir_instr_as_intrinsic(ins);
                     if (ii->intrinsic == nir_intrinsic_trace_ray) {
                        only_trace = ii;
                        n_trace++;
                     } else if (ii->intrinsic == nir_intrinsic_execute_callable) {
                        n_call++;
                     }
                  }
               }

               if (n_call == 0 && n_trace <= 1) {
                  did_inline_rgen = true;
                  uint32_t rgen_frame = ALIGN_POT(rgen_nir->scratch_size, 16u);
                  pipeline->stages[single_rgen].stack_size =
                     rgen_frame + HK_RT_LINKAGE_SIZE;
                  uint32_t depth0_base_sp =
                     HK_RT_STACK_BASE_OFF + rgen_frame + HK_RT_LINKAGE_SIZE;

                  nir_shader_intrinsics_pass(rgen_nir, rt_lower_rgen_scratch_cb,
                                             nir_metadata_none, &rgen_sv);
                  rgen_nir->scratch_size = 0;
                  rt_clean_returns(rgen_nir, true);

                  if (only_trace) {
                     nir_builder tb = nir_builder_at(nir_before_instr(&only_trace->instr));
                     nir_def *payload_off = only_trace->src[10].ssa;
                     nir_store_var(&tb, rgen_sv.arg_offset,
                                   nir_iadd_imm(&tb, payload_off, HK_RT_STACK_BASE_OFF), 0x1);
                     nir_store_var(&tb, rgen_sv.stack_ptr,
                                   nir_imm_int(&tb, depth0_base_sp), 0x1);
                     nir_store_var(&tb, rgen_sv.ray_accel_struct, only_trace->src[0].ssa, 0x1);
                     nir_store_var(&tb, rgen_sv.ray_flags, only_trace->src[1].ssa, 0x1);
                     nir_def *packed_sbt = nir_ior(
                        &tb,
                        nir_ior(&tb, nir_iand_imm(&tb, only_trace->src[2].ssa, 0xffu),
                                nir_ishl_imm(&tb, nir_iand_imm(&tb, only_trace->src[3].ssa, 0xfu), 8)),
                        nir_ior(&tb, nir_ishl_imm(&tb, nir_iand_imm(&tb, only_trace->src[4].ssa, 0xfu), 12),
                                nir_ishl_imm(&tb, nir_iand_imm(&tb, only_trace->src[5].ssa, 0xffffu), 16)));
                     nir_store_var(&tb, rgen_sv.ray_packed_sbt, packed_sbt, 0x1);
                     nir_store_var(&tb, rgen_sv.ray_origin, only_trace->src[6].ssa, 0x7);
                     nir_store_var(&tb, rgen_sv.ray_tmin, only_trace->src[7].ssa, 0x1);
                     nir_store_var(&tb, rgen_sv.ray_direction, only_trace->src[8].ssa, 0x7);
                     nir_store_var(&tb, rgen_sv.ray_tmax, only_trace->src[9].ssa, 0x1);
                     nir_store_var(&tb, rgen_sv.shader_record_ptr, nir_undef(&tb, 1, 64), 0x1);
                     nir_store_var(&tb, rgen_sv.next_shader,
                                   nir_imm_int(&tb, HK_RT_CASE_TRAVERSAL), 0x1);

                     rt_emit_cps_dispatch(&tb, dev, pipeline, &rgen_sv,
                                          inline_callables, rgen_call_left,
                                          single_rgen, depth0_base_sp);
                     nir_instr_remove(&only_trace->instr);
                  }

                  nir_def *rgen_cond = rt_build_or_tree(b, rgen_id, rgen_ids, 0, rgen_nids - 1);
                  nir_push_if(b, rgen_cond);
                  {
                     rt_inline_stage_shader(b, rgen_nir, &rgen_sv, &v);
                  }
                  nir_pop_if(b, NULL);
               }
               ralloc_free(rgen_ctx);
            }
            free(rgen_ids);
         }

         if (!did_inline_rgen) {
            rt_emit_cps_dispatch(b, dev, pipeline, &v, inline_callables,
                                 !inline_callables, -1, HK_RT_STACK_BASE_OFF);
         }
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);
   }
   nir_pop_if(b, NULL);

   /* Compute default stack size per Vulkan spec. */
   uint32_t max_rgen = 0, max_chit = 0, max_miss = 0, max_call = 0;
   for (uint32_t s = 0; s < pipeline->stage_count; s++) {
      switch (pipeline->stages[s].stage) {
      case MESA_SHADER_RAYGEN:
         max_rgen = MAX2(max_rgen, pipeline->stages[s].stack_size);
         break;
      case MESA_SHADER_CLOSEST_HIT:
         max_chit = MAX2(max_chit, pipeline->stages[s].stack_size);
         break;
      case MESA_SHADER_MISS:
         max_miss = MAX2(max_miss, pipeline->stages[s].stack_size);
         break;
      case MESA_SHADER_CALLABLE:
         max_call = MAX2(max_call, pipeline->stages[s].stack_size);
         break;
      default:
         break;
      }
   }
   uint32_t max_hit_miss = MAX2(max_chit, max_miss);
   pipeline->default_stack_size =
      HK_RT_STACK_BASE_OFF + max_rgen +
      pipeline->max_recursion_depth * max_hit_miss + 2 * max_call;
   pipeline->default_stack_size = MAX2(pipeline->default_stack_size, 256u);

   /* Run the standard hk compute NIR preprocessing, lowering, and Apple10
    * backend compilation! */
   /* Also lower shaderRecordEXT (nir_var_mem_constant) in inlined ahit/isec. */
   NIR_PASS(_, mono, nir_lower_explicit_io, nir_var_mem_constant,
            nir_address_format_64bit_global);
   /* Keep trav_stack[64] (256 B) and any large RT temporaries in scratch rather
    * than exploding into 64 loop-carried SSA PHIs. */
   NIR_PASS(_, mono, nir_lower_vars_to_scratch, 64,
            glsl_get_natural_size_align_bytes, glsl_get_natural_size_align_bytes);
   hk_preprocess_nir_internal(&pdev->vk, mono);
   /* Let hk_apple9_compile_compute compute push_constant_mask first and then
    * run hk_lower_nir() once. */
   mono->info.io_lowered = false;

   struct vk_shader_compile_info compile_info = {
      .stage = MESA_SHADER_COMPUTE,
      .nir = mono,
      .robustness = rs,
      .set_layout_count = layout->set_count,
      .set_layouts = layout->set_layouts,
   };
   VkResult res = hk_apple9_compile_compute(dev, &compile_info,
                                            &dev->vk.enabled_features, pAllocator,
                                            &pipeline->shader);
   return res;
}

static void
hk_rt_pipeline_destroy(struct vk_device *vk_dev,
                       struct vk_pipeline *vk_pipeline,
                       const VkAllocationCallbacks *pAllocator)
{
   struct hk_rt_pipeline *pipeline =
      container_of(vk_pipeline, struct hk_rt_pipeline, base);

   if (pipeline->shader)
      hk_api_shader_destroy(vk_dev, &pipeline->shader->vk, pAllocator);

   for (uint32_t i = 0; i < pipeline->stage_count; i++)
      ralloc_free(pipeline->stages[i].nir);
   vk_free2(&vk_dev->alloc, pAllocator, pipeline->stages);
   vk_free2(&vk_dev->alloc, pAllocator, pipeline->groups);

   vk_pipeline_free(vk_dev, pAllocator, vk_pipeline);
}

static void
hk_rt_pipeline_cmd_bind(struct vk_command_buffer *vk_cmd,
                        struct vk_pipeline *vk_pipeline)
{
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);
   struct hk_rt_pipeline *pipeline =
      vk_pipeline ? container_of(vk_pipeline, struct hk_rt_pipeline, base)
                  : NULL;

   cmd->state.rt.pipeline = pipeline;
   if (pipeline && !pipeline->dynamic_stack_size)
      cmd->state.rt.stack_size = pipeline->default_stack_size;
}

static VkResult
hk_rt_pipeline_get_executable_properties(
   struct vk_device *device, struct vk_pipeline *vk_pipeline,
   uint32_t *executable_count,
   VkPipelineExecutablePropertiesKHR *properties)
{
   struct hk_rt_pipeline *pipeline =
      container_of(vk_pipeline, struct hk_rt_pipeline, base);
   if (!pipeline->shader) {
      *executable_count = 0;
      return VK_SUCCESS;
   }
   struct vk_shader *shader = &pipeline->shader->vk;
   return shader->ops->get_executable_properties(device, shader,
                                                 executable_count, properties);
}

static VkResult
hk_rt_pipeline_get_executable_statistics(
   struct vk_device *device, struct vk_pipeline *vk_pipeline,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   struct hk_rt_pipeline *pipeline =
      container_of(vk_pipeline, struct hk_rt_pipeline, base);
   if (!pipeline->shader) {
      *statistic_count = 0;
      return VK_SUCCESS;
   }
   struct vk_shader *shader = &pipeline->shader->vk;
   return shader->ops->get_executable_statistics(device, shader,
                                                 executable_index,
                                                 statistic_count, statistics);
}

static VkResult
hk_rt_pipeline_get_internal_representations(
   struct vk_device *device, struct vk_pipeline *vk_pipeline,
   uint32_t executable_index, uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   struct hk_rt_pipeline *pipeline =
      container_of(vk_pipeline, struct hk_rt_pipeline, base);
   if (!pipeline->shader) {
      *internal_representation_count = 0;
      return VK_SUCCESS;
   }
   struct vk_shader *shader = &pipeline->shader->vk;
   return shader->ops->get_executable_internal_representations(
      device, shader, executable_index, internal_representation_count,
      internal_representations);
}

static const struct vk_pipeline_ops hk_rt_pipeline_ops = {
   .destroy = hk_rt_pipeline_destroy,
   .get_executable_properties = hk_rt_pipeline_get_executable_properties,
   .get_executable_statistics = hk_rt_pipeline_get_executable_statistics,
   .get_internal_representations = hk_rt_pipeline_get_internal_representations,
   .cmd_bind = hk_rt_pipeline_cmd_bind,
};

static uint32_t
hk_rt_alloc_shader_id(struct hk_device *dev)
{
   return p_atomic_inc_return(&dev->rt_shader_id);
}

static VkResult
hk_create_rt_pipeline(struct hk_device *dev,
                      const VkRayTracingPipelineCreateInfoKHR *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkPipeline *pPipeline)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   VkPipelineCreateFlags2KHR flags = vk_rt_pipeline_create_flags(pCreateInfo);
   bool is_library = !!(flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR);

   struct hk_rt_pipeline *pipeline = vk_pipeline_zalloc(
      &dev->vk, &hk_rt_pipeline_ops, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
      flags, pAllocator, sizeof(*pipeline));
   if (!pipeline)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   pipeline->is_library = is_library;
   pipeline->max_recursion_depth = pCreateInfo->maxPipelineRayRecursionDepth;

   if (pCreateInfo->pDynamicState) {
      for (uint32_t i = 0; i < pCreateInfo->pDynamicState->dynamicStateCount; i++) {
         if (pCreateInfo->pDynamicState->pDynamicStates[i] ==
             VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR)
            pipeline->dynamic_stack_size = true;
      }
   }

   /* Count total stages and groups including linked libraries. */
   uint32_t total_stages = pCreateInfo->stageCount;
   uint32_t total_groups = pCreateInfo->groupCount;
   if (pCreateInfo->pLibraryInfo) {
      for (uint32_t i = 0; i < pCreateInfo->pLibraryInfo->libraryCount; i++) {
         VK_FROM_HANDLE(vk_pipeline, lib_vk,
                        pCreateInfo->pLibraryInfo->pLibraries[i]);
         struct hk_rt_pipeline *lib =
            container_of(lib_vk, struct hk_rt_pipeline, base);
         total_stages += lib->stage_count;
         total_groups += lib->group_count;
      }
   }

   pipeline->stage_count = total_stages;
   pipeline->group_count = total_groups;
   if (total_stages) {
      pipeline->stages = vk_zalloc2(
         &dev->vk.alloc, pAllocator,
         total_stages * sizeof(*pipeline->stages), 8,
         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pipeline->stages) {
         hk_rt_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }
   if (total_groups) {
      pipeline->groups = vk_zalloc2(
         &dev->vk.alloc, pAllocator,
         total_groups * sizeof(*pipeline->groups), 8,
         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pipeline->groups) {
         hk_rt_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   struct vk_pipeline_robustness_state rs;
   vk_pipeline_robustness_state_fill(&dev->vk.robustness_state, &rs,
                                     pCreateInfo->pNext, NULL);

   /* Parse direct stages from SPIR-V to NIR. */
   for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *sinfo = &pCreateInfo->pStages[i];
      mesa_shader_stage stage = vk_to_mesa_shader_stage(sinfo->stage);
      struct spirv_to_nir_options spirv_opts =
         hk_get_spirv_options(&pdev->vk, stage, &rs);
      const nir_shader_compiler_options *nir_opts =
         hk_get_nir_options(&pdev->vk, stage, &rs);

      nir_shader *nir = NULL;
      VkResult res = vk_pipeline_shader_stage_to_nir(
         &dev->vk, flags, sinfo, &spirv_opts, nir_opts, NULL, &nir);
      if (res != VK_SUCCESS) {
         hk_rt_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
         return res;
      }
      pipeline->stages[i].stage = stage;
      pipeline->stages[i].nir = nir;
      pipeline->stages[i].stack_size = HK_RT_LINKAGE_SIZE;
      pipeline->base.stages |= sinfo->stage;
   }

   /* Populate direct shader groups and assign unique (or replayed) handles. */
   for (uint32_t i = 0; i < pCreateInfo->groupCount; i++) {
      const VkRayTracingShaderGroupCreateInfoKHR *ginfo =
         &pCreateInfo->pGroups[i];
      struct hk_rt_group *g = &pipeline->groups[i];
      g->type = ginfo->type;
      g->recursive_shader = VK_SHADER_UNUSED_KHR;
      g->ahit_shader = VK_SHADER_UNUSED_KHR;
      g->isec_shader = VK_SHADER_UNUSED_KHR;

      switch (ginfo->type) {
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR:
         g->recursive_shader = ginfo->generalShader;
         break;
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR:
         g->recursive_shader = ginfo->closestHitShader;
         g->ahit_shader = ginfo->anyHitShader;
         break;
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR:
         g->recursive_shader = ginfo->closestHitShader;
         g->ahit_shader = ginfo->anyHitShader;
         g->isec_shader = ginfo->intersectionShader;
         break;
      default:
         UNREACHABLE("Invalid VkRayTracingShaderGroupTypeKHR");
      }

      if (ginfo->pShaderGroupCaptureReplayHandle) {
         memcpy(&g->handle, ginfo->pShaderGroupCaptureReplayHandle,
                sizeof(g->handle));
      } else {
         g->handle.group_id = hk_rt_alloc_shader_id(dev);
      }
   }

   /* Canonicalize and deduplicate direct stages so identical shaders share a
    * single stage NIR and dispatch ID (while each group keeps a distinct
    * 32-byte handle via group_id). */
   rt_dedup_stages(pipeline, pCreateInfo->stageCount, pCreateInfo->groupCount);

   for (uint32_t i = 0; i < pCreateInfo->groupCount; i++) {
      const VkRayTracingShaderGroupCreateInfoKHR *ginfo =
         &pCreateInfo->pGroups[i];
      if (ginfo->pShaderGroupCaptureReplayHandle)
         continue;
      struct hk_rt_group *g = &pipeline->groups[i];
      if (g->recursive_shader != VK_SHADER_UNUSED_KHR) {
         struct hk_rt_stage *st = &pipeline->stages[g->recursive_shader];
         if (!st->shader_id)
            st->shader_id = hk_rt_alloc_shader_id(dev);
         g->handle.recursive_id = st->shader_id;
      }
      if (g->ahit_shader != VK_SHADER_UNUSED_KHR) {
         struct hk_rt_stage *st = &pipeline->stages[g->ahit_shader];
         if (!st->shader_id)
            st->shader_id = hk_rt_alloc_shader_id(dev);
         g->handle.ahit_id = st->shader_id;
      }
      if (g->isec_shader != VK_SHADER_UNUSED_KHR) {
         struct hk_rt_stage *st = &pipeline->stages[g->isec_shader];
         if (!st->shader_id)
            st->shader_id = hk_rt_alloc_shader_id(dev);
         g->handle.isec_id = st->shader_id;
      }
   }

   /* Append stages and groups from linked libraries. */
   if (pCreateInfo->pLibraryInfo) {
      uint32_t s_off = pCreateInfo->stageCount;
      uint32_t g_off = pCreateInfo->groupCount;
      for (uint32_t l = 0; l < pCreateInfo->pLibraryInfo->libraryCount; l++) {
         VK_FROM_HANDLE(vk_pipeline, lib_vk,
                        pCreateInfo->pLibraryInfo->pLibraries[l]);
         struct hk_rt_pipeline *lib =
            container_of(lib_vk, struct hk_rt_pipeline, base);
         pipeline->base.stages |= lib->base.stages;

         for (uint32_t s = 0; s < lib->stage_count; s++) {
            pipeline->stages[s_off + s].stage = lib->stages[s].stage;
            pipeline->stages[s_off + s].nir =
               lib->stages[s].nir ? nir_shader_clone(NULL, lib->stages[s].nir)
                                  : NULL;
            pipeline->stages[s_off + s].stack_size = lib->stages[s].stack_size;
            pipeline->stages[s_off + s].shader_id = lib->stages[s].shader_id;
         }
         for (uint32_t g = 0; g < lib->group_count; g++) {
            struct hk_rt_group *dst = &pipeline->groups[g_off + g];
            const struct hk_rt_group *src = &lib->groups[g];
            *dst = *src;
            if (dst->recursive_shader != VK_SHADER_UNUSED_KHR)
               dst->recursive_shader += s_off;
            if (dst->ahit_shader != VK_SHADER_UNUSED_KHR)
               dst->ahit_shader += s_off;
            if (dst->isec_shader != VK_SHADER_UNUSED_KHR)
               dst->isec_shader += s_off;
         }
         s_off += lib->stage_count;
         g_off += lib->group_count;
      }
   }

   if (!is_library) {
      if (pCreateInfo->pLibraryInfo && pCreateInfo->pLibraryInfo->libraryCount)
         rt_dedup_stages(pipeline, pipeline->stage_count, pipeline->group_count);
      VK_FROM_HANDLE(vk_pipeline_layout, layout, pCreateInfo->layout);
      VkResult res =
         hk_rt_compile_monolithic(dev, pipeline, layout, &rs, pAllocator);
      if (res != VK_SUCCESS) {
         hk_rt_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
         return res;
      }

      /* Free stage NIRs once monolithic compute shader is compiled. */
      for (uint32_t i = 0; i < pipeline->stage_count; i++) {
         ralloc_free(pipeline->stages[i].nir);
         pipeline->stages[i].nir = NULL;
      }
   } else {
      /* Estimate per-stage stack sizes for library queries. */
      pipeline->default_stack_size = 256u;
   }

   *pPipeline = vk_pipeline_to_handle(&pipeline->base);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateRayTracingPipelinesKHR(
   VkDevice _device, VkDeferredOperationKHR deferredOperation,
   VkPipelineCache pipelineCache, uint32_t createInfoCount,
   const VkRayTracingPipelineCreateInfoKHR *pCreateInfos,
   const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   VkResult first_error = VK_SUCCESS;

   memset(pPipelines, 0, createInfoCount * sizeof(*pPipelines));

   for (uint32_t i = 0; i < createInfoCount; i++) {
      VkResult res =
         hk_create_rt_pipeline(dev, &pCreateInfos[i], pAllocator, &pPipelines[i]);
      if (res != VK_SUCCESS) {
         if (first_error == VK_SUCCESS)
            first_error = res;
         VkPipelineCreateFlags2KHR flags =
            vk_rt_pipeline_create_flags(&pCreateInfos[i]);
         if (flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR)
            return first_error;
      }
   }

   return first_error;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreatePipelineBinariesKHR(VkDevice _device,
                             const VkPipelineBinaryCreateInfoKHR *pCreateInfo,
                             const VkAllocationCallbacks *pAllocator,
                             VkPipelineBinaryHandlesInfoKHR *pBinaries)
{
   /* hk_rt_pipeline does not embed Mesa's common struct vk_rt_pipeline, so
    * guard against vk_common_CreatePipelineBinariesKHR casting it as one. */
   if (pCreateInfo->pPipelineCreateInfo &&
       pCreateInfo->pPipelineCreateInfo->pNext &&
       ((const VkBaseInStructure *)pCreateInfo->pPipelineCreateInfo->pNext)
             ->sType == VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR) {
      pBinaries->pipelineBinaryCount = 0;
      return VK_PIPELINE_BINARY_MISSING_KHR;
   }
   if (pCreateInfo->pipeline != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_pipeline, pipeline, pCreateInfo->pipeline);
      if (pipeline->bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
         pBinaries->pipelineBinaryCount = 0;
         return VK_ERROR_INITIALIZATION_FAILED;
      }
   }
   return vk_common_CreatePipelineBinariesKHR(_device, pCreateInfo, pAllocator,
                                              pBinaries);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetRayTracingShaderGroupHandlesKHR(VkDevice _device, VkPipeline _pipeline,
                                      uint32_t firstGroup, uint32_t groupCount,
                                      size_t dataSize, void *pData)
{
   VK_FROM_HANDLE(vk_pipeline, vk_pipeline, _pipeline);
   struct hk_rt_pipeline *pipeline =
      container_of(vk_pipeline, struct hk_rt_pipeline, base);

   assert(firstGroup + groupCount <= pipeline->group_count);
   assert(dataSize >= groupCount * HK_RT_HANDLE_SIZE);

   uint8_t *dst = pData;
   for (uint32_t i = 0; i < groupCount; i++) {
      memcpy(dst + i * HK_RT_HANDLE_SIZE, &pipeline->groups[firstGroup + i].handle,
             HK_RT_HANDLE_SIZE);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
   VkDevice _device, VkPipeline _pipeline, uint32_t firstGroup,
   uint32_t groupCount, size_t dataSize, void *pData)
{
   return hk_GetRayTracingShaderGroupHandlesKHR(
      _device, _pipeline, firstGroup, groupCount, dataSize, pData);
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL
hk_GetRayTracingShaderGroupStackSizeKHR(VkDevice _device, VkPipeline _pipeline,
                                        uint32_t group,
                                        VkShaderGroupShaderKHR groupShader)
{
   VK_FROM_HANDLE(vk_pipeline, vk_pipeline, _pipeline);
   struct hk_rt_pipeline *pipeline =
      container_of(vk_pipeline, struct hk_rt_pipeline, base);

   assert(group < pipeline->group_count);
   const struct hk_rt_group *g = &pipeline->groups[group];
   uint32_t stage_idx = VK_SHADER_UNUSED_KHR;

   switch (groupShader) {
   case VK_SHADER_GROUP_SHADER_GENERAL_KHR:
   case VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR:
      stage_idx = g->recursive_shader;
      break;
   case VK_SHADER_GROUP_SHADER_ANY_HIT_KHR:
   case VK_SHADER_GROUP_SHADER_INTERSECTION_KHR:
      return 0;
   default:
      UNREACHABLE("Invalid VkShaderGroupShaderKHR");
   }

   if (stage_idx == VK_SHADER_UNUSED_KHR)
      return 0;
   return pipeline->stages[stage_idx].stack_size;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer commandBuffer,
                                        uint32_t pipelineStackSize)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   cmd->state.rt.stack_size = pipelineStackSize;
}

/* Ensure the device's persistent RT stack BO is large enough for
 * HK_RT_MAX_WORKERS * stack_stride bytes. */
static uint64_t
hk_rt_ensure_stack(struct hk_cmd_buffer *cmd, uint32_t workers,
                   uint32_t stack_stride)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint64_t need = (uint64_t)workers * (uint64_t)stack_stride;
   need = align64(need, 16384);

   simple_mtx_lock(&dev->rt_stack_lock);
   if (!dev->rt_stack_bo || dev->rt_stack_bo->size < need) {
      struct agx_bo *bo =
         agx_bo_create(&dev->dev, need, 0, AGX_BO_WRITEBACK, "RT call stack");
      if (!bo) {
         simple_mtx_unlock(&dev->rt_stack_lock);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return 0;
      }
      if (dev->rt_stack_bo) {
         /* Keep old BO alive until this cmd buffer finishes? It isn't
          * referenced by new work; unref old BO after adding to cmd? Better:
          * keep it in cmd->large_bos so in-flight work completes safely. */
         util_dynarray_append(&cmd->large_bos, dev->rt_stack_bo);
      }
      dev->rt_stack_bo = bo;
   }
   uint64_t va = dev->rt_stack_bo->va->addr;
   simple_mtx_unlock(&dev->rt_stack_lock);
   return va;
}

static void
hk_rt_trace_common(struct hk_cmd_buffer *cmd,
                   const VkStridedDeviceAddressRegionKHR *pRaygen,
                   const VkStridedDeviceAddressRegionKHR *pMiss,
                   const VkStridedDeviceAddressRegionKHR *pHit,
                   const VkStridedDeviceAddressRegionKHR *pCallable,
                   uint32_t width, uint32_t height, uint32_t depth,
                   uint64_t indirect_addr, bool is_indirect2)
{
   struct hk_rt_pipeline *pipeline = cmd->state.rt.pipeline;
   if (!pipeline || !pipeline->shader)
      return;

   if (!indirect_addr && (!width || !height || !depth))
      return;

   uint32_t eff_stack = pipeline->dynamic_stack_size
                           ? cmd->state.rt.stack_size
                           : pipeline->default_stack_size;
   uint32_t stack_stride =
      ALIGN_POT(MAX2(eff_stack, 256u) + HK_RT_STACK_BASE_OFF +
                HK_RT_TRAV_STACK_SIZE * 4u + 256u, 128u);
   /* Avoid power-of-two / 256B-aligned strides so 32 warp lanes do not alias
    * onto the same L1D cache sets. */
   if ((stack_stride & 255u) == 0u)
      stack_stride += 128u;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint32_t total_cores =
      MAX2(dev->dev.params.num_cores_per_cluster *
              MAX2(dev->dev.params.num_clusters_total, 1u),
           8u);
   uint64_t core_workers = (uint64_t)total_cores * 1024ull;
   uint32_t max_workers = (uint32_t)MIN2(
      MIN2((uint64_t)HK_RT_MAX_WORKERS, core_workers),
      (256ull << 20) / stack_stride);
   max_workers = MAX2(max_workers & ~31u, 256u);

   uint32_t workers = max_workers;
   if (!indirect_addr) {
      uint64_t total;
      if (width >= 8u && height >= 4u) {
         uint64_t tx = (width + 7u) >> 3;
         uint64_t ty = (height + 3u) >> 2;
         total = tx * ty * (uint64_t)depth * 32ull;
      } else {
         total = (uint64_t)width * (uint64_t)height * (uint64_t)depth;
      }
      workers = (uint32_t)MIN2(total, (uint64_t)max_workers);
   }

   uint64_t stack_base = hk_rt_ensure_stack(cmd, workers, stack_stride);
   if (!stack_base)
      return;

   struct hk_rt_dispatch_params params = {
      .raygen_addr = pRaygen ? pRaygen->deviceAddress : 0,
      .raygen_size = pRaygen ? pRaygen->size : 0,
      .miss_addr = pMiss ? pMiss->deviceAddress : 0,
      .miss_size = pMiss ? pMiss->size : 0,
      .miss_stride = pMiss ? pMiss->stride : 0,
      .hit_addr = pHit ? pHit->deviceAddress : 0,
      .hit_size = pHit ? pHit->size : 0,
      .hit_stride = pHit ? pHit->stride : 0,
      .call_addr = pCallable ? pCallable->deviceAddress : 0,
      .call_size = pCallable ? pCallable->size : 0,
      .call_stride = pCallable ? pCallable->stride : 0,
      .stack_base = stack_base,
      .indirect_addr = indirect_addr,
      .stack_stride = stack_stride,
      .launch_size = {width, height, depth},
      .is_indirect2 = is_indirect2 ? 1u : 0u,
      .num_workers = workers,
   };

   uint64_t params_addr = hk_pool_upload(cmd, &params, sizeof(params), 16);
   if (!params_addr)
      return;

   hk_cmd_dispatch_rt(cmd, pipeline->shader, params_addr, workers);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdTraceRaysKHR(VkCommandBuffer commandBuffer,
                   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
                   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
                   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
                   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
                   uint32_t width, uint32_t height, uint32_t depth)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_rt_trace_common(cmd, pRaygenShaderBindingTable, pMissShaderBindingTable,
                      pHitShaderBindingTable, pCallableShaderBindingTable,
                      width, height, depth, 0, false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdTraceRaysIndirectKHR(
   VkCommandBuffer commandBuffer,
   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
   VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_rt_trace_common(cmd, pRaygenShaderBindingTable, pMissShaderBindingTable,
                      pHitShaderBindingTable, pCallableShaderBindingTable, 0, 0,
                      0, indirectDeviceAddress, false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdTraceRaysIndirect2KHR(VkCommandBuffer commandBuffer,
                            VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_rt_trace_common(cmd, NULL, NULL, NULL, NULL, 0, 0, 0,
                      indirectDeviceAddress, true);
}
