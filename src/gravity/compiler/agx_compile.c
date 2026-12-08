/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020 Collabora Ltd.
 * Copyright 2016 Broadcom
 * SPDX-License-Identifier: MIT
 */

#include "gravity/debug.h"
#include "agx_compile.h"
#include "agx_compile_apple9_priv.h"
#include "gravity/clc/gravity_clc.h"
#include "gravity/layout/layout.h"
#include "gravity/lib/agx_abi.h"
#include "compiler/nir/nir_builder.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"
#include "agx_debug.h"
#include "agx_nir.h"
#include "glsl_types.h"
#include "nir.h"
#include "nir_builtin_builder.h"
#include "nir_intrinsics.h"
#include "shader_enums.h"

/* clang-format off */
static const struct debug_named_value agx_debug_options[] = {
   {"novalidate", AGX_DBG_NOVALIDATE, "Skip IR validation in debug builds"},
   {"spill",      AGX_DBG_SPILL,      "Spill (almost) everything"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

DEBUG_GET_ONCE_FLAGS_OPTION(agx_compiler_debug, "AGX_MESA_DEBUG",
                            agx_debug_options, 0)

bool
agx_apple9_trace_enabled(void)
{
   /* Any value, including an empty string or "0", enables tracing. */
   return agx_apple9_debug_enabled(AGX_A9_DBG_TRACE);
}

uint64_t
agx_get_compiler_debug(void)
{
   return debug_get_option_agx_compiler_debug();
}

/* Table describing the relationship between register pressure and thread
 * count on Apple9 (G16G B1 / T8132 / M4), empirically measured on silicon.
 * Each entry describes a maximum number of half-registers (2 * 32-bit GPRs)
 * and the associated maximum resident thread count per core.
 *
 * Dual 160 KiB/core register banks scale occupancy up to 2048 threads/core
 * (64 warps) below 48 GPRs and stay flat at 832 threads/core (26 warps)
 * across 45..96 GPRs. Sorted in ascending order of maximum registers.
 */
static const struct agx_occupancy occupancies[] = {
   { 36, 2048 }, /* <= 18 GPRs: 64 warps/core */
   { 48, 1664 }, /* <= 24 GPRs: 52 warps/core */
   { 56, 1536 }, /* <= 28 GPRs: 48 warps/core */
   { 64, 1280 }, /* <= 32 GPRs: 40 warps/core */
   { 72, 1152 }, /* <= 36 GPRs: 36 warps/core */
   { 80,  960 }, /* <= 40 GPRs: 30 warps/core */
   { 88,  896 }, /* <= 44 GPRs: 28 warps/core */
   { 192, 832 }, /* 45..96 GPRs: 26 warps/core */
};

struct agx_occupancy
agx_occupancy_for_register_count(unsigned halfregs)
{
   for (unsigned i = 0; i < ARRAY_SIZE(occupancies); ++i) {
      unsigned max = occupancies[i].max_registers;
      assert((i == 0 || max > occupancies[i - 1].max_registers) && "ascending");

      if (halfregs <= max)
         return occupancies[i];
   }

   /* Clamp pre-spill estimates above Apple9's 96-GPR register file to the
    * floor occupancy tier rather than aborting. */
   return occupancies[ARRAY_SIZE(occupancies) - 1];
}

static bool
agx_lower_sincos_filter(const nir_instr *instr, UNUSED const void *_)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   return alu->op == nir_op_fsin || alu->op == nir_op_fcos;
}

static nir_def *
agx_lower_sincos_impl(struct nir_builder *b, nir_instr *instr, UNUSED void *_)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *x = nir_mov_alu(b, alu->src[0], 1);
   nir_def *turns = nir_fmul_imm(b, x, M_1_PI * 0.5f);

   if (alu->op == nir_op_fcos)
      turns = nir_fadd_imm(b, turns, 0.25f);

   nir_def *quadrants = nir_fmul_imm(b, nir_ffract(b, turns), 4.0);
   return nir_fsin_agx(b, quadrants);
}

static bool
agx_lower_sincos(nir_shader *shader)
{
   return nir_shader_lower_instructions(shader, agx_lower_sincos_filter,
                                        agx_lower_sincos_impl, NULL);
}

static bool
agx_lower_front_face(struct nir_builder *b, nir_intrinsic_instr *intr,
                     UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_front_face)
      return false;

   nir_def *def = &intr->def;
   assert(def->bit_size == 1);

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_rewrite_uses(def, nir_inot(b, nir_load_back_face_agx(b, 1)));
   return true;
}

const nir_shader_compiler_options apple9_nir_options = {
   .lower_fdiv = true,
   .float_mul_add16 = nir_float_muladd_support_has_ffma | nir_float_muladd_support_fuse,
   .float_mul_add32 = nir_float_muladd_support_has_ffma | nir_float_muladd_support_fuse,
   .lower_flrp16 = true,
   .lower_flrp32 = true,
   .lower_flrp64 = true,
   .lower_fpow = true,
   .lower_fmod = true,
   .lower_bitfield_extract = true,
   .lower_bitfield_extract8 = true,
   .lower_bitfield_extract16 = true,
   .has_bfe = false,
   .lower_bitfield_insert = true,
   .lower_ifind_msb = true,
   .lower_find_lsb = true,
   .lower_uadd_carry = true,
   .lower_usub_borrow = true,
   .lower_fisnormal = true,
   .lower_scmp = true,
   .lower_isign = true,
   .lower_fsign = true,
   .lower_iabs = true,
   .lower_fminmax_signed_zero = true,
   .lower_fdph = true,
   .lower_ffract = true,
   .lower_pack_half_2x16 = true,
   .lower_pack_unorm_2x16 = false,
   .lower_pack_snorm_2x16 = false,
   .lower_pack_unorm_4x8 = false,
   .lower_pack_snorm_4x8 = false,
   .lower_pack_64_2x32 = true,
   .has_pack_32_4x8 = false,
   .lower_unpack_half_2x16 = true,
   .lower_unpack_unorm_2x16 = false,
   .lower_unpack_snorm_2x16 = false,
   .lower_unpack_unorm_4x8 = false,
   .lower_unpack_snorm_4x8 = false,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,
   .has_cs_global_id = true,
   .lower_device_index_to_zero = true,
   .lower_hadd = true,
   .has_amul = true,
   .has_isub = true,
   .txl_lod_from_zero_gradients_is_neg_inf = true,
   .ssbo_readonly_as_constant_offset = true,
   .has_load_global_bounded = true,
   .support_16bit_alu = true,
   .max_unroll_iterations = 32,
   .lower_uniforms_to_ubo = true,
   .late_lower_int64 = true,
   .lower_int64_options =
      (nir_lower_int64_options) ~(nir_lower_iadd64 | nir_lower_imul_2x32_64),
   .lower_doubles_options = (nir_lower_doubles_options)(~0),
   .support_indirect_inputs = BITFIELD_BIT(MESA_SHADER_TESS_CTRL) |
                              BITFIELD_BIT(MESA_SHADER_TESS_EVAL) |
                              BITFIELD_BIT(MESA_SHADER_FRAGMENT),
   .support_indirect_outputs = (uint8_t)BITFIELD_MASK(MESA_SHADER_STAGES),
   .max_samples = 4,
   .lower_fquantize2f16 = true,
   .compact_arrays = true,
   .discard_is_demote = true,
   .scalarize_ddx = true,
   .io_options = nir_io_always_interpolate_convergent_fs_inputs,
};

/*
 * Standard NIR optimization loop run in agx_preprocess_nir.
 */
static void
agx_optimize_loop_nir(nir_shader *nir)
{
   bool progress;

   NIR_PASS(_, nir, nir_opt_dce);

   do {
      progress = false;
      bool dce = false;

      NIR_PASS(dce, nir, nir_opt_copy_prop);
      NIR_PASS(dce, nir, nir_opt_remove_phis);
      if (dce) {
         progress = true;
         NIR_PASS(_, nir, nir_opt_dce);
         dce = false;
      }
      NIR_PASS(dce, nir, nir_opt_dead_cf);
      NIR_PASS(dce, nir, nir_opt_cse);

      nir_opt_peephole_select_options peephole_select_options = {
         .limit = 64,
         .expensive_alu_ok = true,
      };
      NIR_PASS(dce, nir, nir_opt_peephole_select,
               &peephole_select_options);
      NIR_PASS(dce, nir, nir_opt_phi_precision);
      if (dce) {
         progress = true;
         NIR_PASS(_, nir, nir_opt_dce);
         dce = false;
      }
      NIR_PASS(dce, nir, nir_opt_algebraic);
      if (nir->options == &apple9_nir_options)
         NIR_PASS(dce, nir, apple9_opt_exact_int_float_roundtrip_nir);
      NIR_PASS(dce, nir, nir_opt_constant_folding);
      NIR_PASS(dce, nir, nir_opt_undef);
      NIR_PASS(dce, nir, nir_opt_loop_unroll);
      if (dce) {
         progress = true;
         NIR_PASS(_, nir, nir_opt_dce);
      }
   } while (progress);
}

bool
agx_mem_vectorize_cb(unsigned align_mul, unsigned align_offset,
                     unsigned bit_size, unsigned num_components,
                     int64_t hole_size, nir_intrinsic_instr *low,
                     nir_intrinsic_instr *high, void *data)
{
   if (hole_size > 0)
      return false;

   /* Must be aligned to the size of the load */
   unsigned align = nir_combined_align(align_mul, align_offset);
   if ((bit_size / 8) > align)
      return false;

   if (num_components > 4)
      return false;

   if (bit_size > 32)
      return false;

   return true;
}

static bool
lower_sink_address(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ro_sink_address_poly:
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
      return true;
   case nir_intrinsic_ro_to_rw_poly: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(
         &intr->def,
         nir_bcsel(b, nir_ieq_imm(b, intr->src[0].ssa, AGX_ZERO_PAGE_ADDRESS),
                   nir_imm_int64(b, AGX_SCRATCH_PAGE_ADDRESS),
                   intr->src[0].ssa));
      return true;
   }
   default:
      break;
   }

   return false;
}

bool
agx_nir_lower_sink_address(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, lower_sink_address,
                                     nir_metadata_control_flow, NULL);
}

/*
 * The hardware frcp instruction is sometimes off by 1 ULP. For correctly
 * rounded frcp, a refinement step is required.
 */
static nir_def *
libagx_frcp(nir_builder *b, nir_def *x)
{
   nir_def *u = nir_frcp(b, x);
   nir_def *one = nir_imm_float(b, 1.0);
   nir_def *u_2 = nir_ffma(b, nir_ffma(b, nir_fneg(b, x), u, one), u, u);
   return nir_bcsel(b, nir_fisnan(b, u_2), u, u_2);
}

static bool
agx_nir_lower_fdiv(nir_builder *b, nir_alu_instr *alu, void *_)
{
   if (alu->op != nir_op_frcp || !nir_alu_instr_is_exact(alu) ||
       alu->def.bit_size != 32)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, libagx_frcp(b, nir_ssa_for_alu_src(b, alu, 0)));
   return true;
}

bool
agx_nir_lower_accurate_frcp(nir_shader *nir)
{
   return nir_shader_alu_pass(nir, agx_nir_lower_fdiv,
                              nir_metadata_control_flow, NULL);
}

static unsigned
agx_type_max_array_elems(const struct glsl_type *type)
{
   if (glsl_type_is_cmat(type))
      return UINT32_MAX;

   if (glsl_type_is_array(type)) {
      unsigned len = glsl_get_length(type);
      unsigned inner = agx_type_max_array_elems(glsl_get_array_element(type));
      if (len == 0 || inner > UINT32_MAX / len)
         return UINT32_MAX;
      return len * inner;
   }

   if (glsl_type_is_matrix(type))
      return glsl_get_matrix_columns(type) * glsl_get_vector_elements(type);

   if (glsl_type_is_vector(type))
      return glsl_get_vector_elements(type);

   if (glsl_type_is_struct_or_ifc(type)) {
      unsigned max_field = 1;
      for (unsigned i = 0; i < glsl_get_length(type); i++) {
         unsigned f = agx_type_max_array_elems(glsl_get_struct_field(type, i));
         if (f == UINT32_MAX)
            return UINT32_MAX;
         max_field = MAX2(max_field, f);
      }
      return max_field;
   }

   return 1;
}

bool
agx_apple9_temp_var_fits_in_regs(const nir_variable *var)
{
   if (!var || var->data.mode != nir_var_function_temp)
      return false;

   if (agx_type_max_array_elems(var->type) > AGX_APPLE9_MAX_IF_ELSE_ARRAY_LEN)
      return false;

   unsigned word_size = 0, word_align = 0;
   glsl_get_word_size_align_bytes(var->type, &word_size, &word_align);
   return word_size <= AGX_APPLE9_MAX_REG_ARRAY_BYTES;
}

#define AGX_APPLE9_MAX_HOT_CONST_DYN_READ_SITES 8u

struct agx_apple9_temp_usage {
   unsigned max_indirect_len;
   unsigned dyn_read_sites;
   bool has_dyn_write;
   bool has_const_loop_write;
   bool has_dyn_in_const_write_loop;
   bool const_write_loops_overflow;
   unsigned num_const_write_loops;
   nir_loop *const_write_loops[8];
};

static struct agx_apple9_temp_usage *
agx_temp_usage_get(struct hash_table *ht, nir_variable *var)
{
   struct hash_entry *e = _mesa_hash_table_search(ht, var);
   if (e)
      return e->data;
   struct agx_apple9_temp_usage *u = rzalloc(ht, struct agx_apple9_temp_usage);
   _mesa_hash_table_insert(ht, var, u);
   return u;
}

static bool
agx_deref_indirect_info(nir_deref_instr *deref, nir_variable **out_var,
                        unsigned *out_indirect_len)
{
   uint64_t indirect_len = 1;
   bool has_indirect = false;
   nir_deref_instr *cur = deref;
   while (cur && cur->deref_type != nir_deref_type_var) {
      nir_deref_instr *parent = nir_deref_instr_parent(cur);
      if (cur->deref_type == nir_deref_type_array) {
         if (!nir_src_is_const(cur->arr.index)) {
            has_indirect = true;
            unsigned len = parent ? glsl_get_length(parent->type) : 0;
            if (len == 0 || indirect_len > UINT32_MAX / len)
               indirect_len = UINT32_MAX;
            else
               indirect_len *= len;
         }
      } else if (cur->deref_type != nir_deref_type_struct) {
         has_indirect = true;
         indirect_len = UINT32_MAX;
      }
      cur = parent;
   }

   if (!cur || cur->deref_type != nir_deref_type_var || !cur->var ||
       cur->var->data.mode != nir_var_function_temp) {
      *out_var = NULL;
      *out_indirect_len = 1;
      return false;
   }

   *out_var = cur->var;
   *out_indirect_len = (unsigned)indirect_len;
   return has_indirect;
}

static void
agx_record_const_write_loops(struct agx_apple9_temp_usage *u,
                             struct util_dynarray *active_loops)
{
   u->has_const_loop_write = true;
   util_dynarray_foreach(active_loops, nir_loop *, lp) {
      bool found = false;
      for (unsigned i = 0; i < u->num_const_write_loops; i++) {
         if (u->const_write_loops[i] == *lp) {
            found = true;
            break;
         }
      }
      if (!found) {
         if (u->num_const_write_loops < ARRAY_SIZE(u->const_write_loops))
            u->const_write_loops[u->num_const_write_loops++] = *lp;
         else
            u->const_write_loops_overflow = true;
      }
   }
}

static bool
agx_active_loop_has_const_write(const struct agx_apple9_temp_usage *u,
                                struct util_dynarray *active_loops)
{
   unsigned n = util_dynarray_num_elements(active_loops, nir_loop *);
   if (n == 0)
      return false;
   if (u->const_write_loops_overflow)
      return true;
   util_dynarray_foreach(active_loops, nir_loop *, lp) {
      for (unsigned i = 0; i < u->num_const_write_loops; i++) {
         if (u->const_write_loops[i] == *lp)
            return true;
      }
   }
   return false;
}

static void
agx_collect_temp_usage_cf(struct exec_list *cf_list,
                          struct util_dynarray *active_loops,
                          struct hash_table *usage_ht, bool pass_dynamic)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!pass_dynamic) {
               if (intr->intrinsic == nir_intrinsic_store_deref &&
                   util_dynarray_num_elements(active_loops, nir_loop *) > 0) {
                  nir_variable *var = NULL;
                  unsigned ind_len = 1;
                  bool is_ind = agx_deref_indirect_info(
                     nir_src_as_deref(intr->src[0]), &var, &ind_len);
                  if (var && !is_ind) {
                     agx_record_const_write_loops(
                        agx_temp_usage_get(usage_ht, var), active_loops);
                  }
               }
               continue;
            }

            if (intr->intrinsic == nir_intrinsic_load_deref) {
               nir_variable *var = NULL;
               unsigned ind_len = 1;
               bool is_ind = agx_deref_indirect_info(
                  nir_src_as_deref(intr->src[0]), &var, &ind_len);
               if (var && is_ind) {
                  struct agx_apple9_temp_usage *u =
                     agx_temp_usage_get(usage_ht, var);
                  u->max_indirect_len = MAX2(u->max_indirect_len, ind_len);
                  u->dyn_read_sites++;
                  if (agx_active_loop_has_const_write(u, active_loops))
                     u->has_dyn_in_const_write_loop = true;
               }
            } else if (intr->intrinsic == nir_intrinsic_store_deref) {
               nir_variable *var = NULL;
               unsigned ind_len = 1;
               bool is_ind = agx_deref_indirect_info(
                  nir_src_as_deref(intr->src[0]), &var, &ind_len);
               if (var && is_ind) {
                  struct agx_apple9_temp_usage *u =
                     agx_temp_usage_get(usage_ht, var);
                  u->max_indirect_len = MAX2(u->max_indirect_len, ind_len);
                  u->has_dyn_write = true;
               }
            } else {
               unsigned num_srcs = nir_intrinsic_infos[intr->intrinsic].num_srcs;
               for (unsigned s = 0; s < num_srcs; s++) {
                  nir_deref_instr *d = nir_src_as_deref(intr->src[s]);
                  if (!d || d->modes != nir_var_function_temp)
                     continue;
                  nir_variable *var = NULL;
                  unsigned ind_len = 1;
                  agx_deref_indirect_info(d, &var, &ind_len);
                  if (var) {
                     struct agx_apple9_temp_usage *u =
                        agx_temp_usage_get(usage_ht, var);
                     u->max_indirect_len = UINT32_MAX;
                     u->has_dyn_write = true;
                  }
               }
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         agx_collect_temp_usage_cf(&nif->then_list, active_loops, usage_ht,
                                   pass_dynamic);
         agx_collect_temp_usage_cf(&nif->else_list, active_loops, usage_ht,
                                   pass_dynamic);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         util_dynarray_append(active_loops, loop);
         agx_collect_temp_usage_cf(&loop->body, active_loops, usage_ht,
                                   pass_dynamic);
         (void)util_dynarray_pop(active_loops, nir_loop *);
         break;
      }
      default:
         break;
      }
   }
}

struct agx_apple9_scratch_cb_ctx {
   struct hash_table *usage_ht;
   unsigned total_reg_bytes;
};

static bool
agx_apple9_var_is_hot_static_cold_ro(const nir_variable *var,
                                     const struct agx_apple9_temp_usage *u,
                                     unsigned word_size)
{
   if (!u || glsl_type_is_cmat(var->type))
      return false;
   if (word_size > AGX_APPLE9_MAX_TOTAL_REG_ARRAY_BYTES)
      return false;
   if (u->max_indirect_len > AGX_APPLE9_MAX_IF_ELSE_ARRAY_LEN)
      return false;
   return u->has_const_loop_write && !u->has_dyn_write &&
          !u->has_dyn_in_const_write_loop &&
          u->dyn_read_sites <= AGX_APPLE9_MAX_HOT_CONST_DYN_READ_SITES;
}

static void
agx_apple9_vars_to_scratch_cb(struct util_dynarray *vars, void *data)
{
   struct agx_apple9_scratch_cb_ctx *ctx = data;

   /* Prioritize variables whose hot-loop accesses are entirely constant-indexed
    * and whose only dynamic derefs are cold read-only selects (e.g. tiled
    * accumulators with a rolled epilogue). Demoting these to scratch would
    * emit device-memory loads/stores on every constant-indexed hot-loop op. */
   for (unsigned pass = 0; pass < 2; pass++) {
      util_dynarray_foreach(vars, nir_variable *, var_ptr) {
         nir_variable *var = *var_ptr;
         if (!var->data.pass_flags || var->data.mode != nir_var_function_temp)
            continue;

         unsigned word_size = 0, word_align = 0;
         glsl_get_word_size_align_bytes(var->type, &word_size, &word_align);

         struct hash_entry *e = _mesa_hash_table_search(ctx->usage_ht, var);
         const struct agx_apple9_temp_usage *u = e ? e->data : NULL;

         bool keep_in_regs = false;
         if (pass == 0) {
            keep_in_regs =
               agx_apple9_var_is_hot_static_cold_ro(var, u, word_size);
         } else {
            unsigned max_ind = u ? u->max_indirect_len
                                 : agx_type_max_array_elems(var->type);
            keep_in_regs =
               !glsl_type_is_cmat(var->type) &&
               max_ind <= AGX_APPLE9_MAX_IF_ELSE_ARRAY_LEN &&
               word_size <= AGX_APPLE9_MAX_REG_ARRAY_BYTES;
         }

         if (!keep_in_regs)
            continue;

         if (ctx->total_reg_bytes + word_size <=
             AGX_APPLE9_MAX_TOTAL_REG_ARRAY_BYTES) {
            var->data.pass_flags = false;
            ctx->total_reg_bytes += word_size;
         }
      }
   }
}

bool
agx_apple9_lower_indirect_temps(nir_shader *nir)
{
   bool progress = false;
   progress |= nir_split_var_copies(nir);
   progress |= nir_lower_var_copies(nir);
   progress |= nir_lower_vars_to_ssa(nir);

   struct hash_table *usage_ht = _mesa_pointer_hash_table_create(NULL);
   struct util_dynarray active_loops;
   util_dynarray_init(&active_loops, NULL);
   nir_foreach_function_impl(impl, nir) {
      agx_collect_temp_usage_cf(&impl->body, &active_loops, usage_ht, false);
      agx_collect_temp_usage_cf(&impl->body, &active_loops, usage_ht, true);
   }
   util_dynarray_fini(&active_loops);

   struct agx_apple9_scratch_cb_ctx cb_ctx = {
      .usage_ht = usage_ht,
      .total_reg_bytes = 0,
   };
   progress |= nir_lower_vars_to_scratch_global(
      nir, glsl_get_word_size_align_bytes,
      agx_apple9_vars_to_scratch_cb, &cb_ctx);
   _mesa_hash_table_destroy(usage_ht, NULL);

   if (nir_lower_indirect_derefs_to_if_else_trees(
          nir, nir_var_function_temp, AGX_APPLE9_MAX_IF_ELSE_ARRAY_LEN)) {
      progress = true;
      nir_lower_vars_to_ssa(nir);
   }

   return progress;
}

/* Preprocess NIR independent of shader state */
void
agx_preprocess_nir(nir_shader *nir)
{
   if (!nir)
      return;

   /* Lower large or wide indirectly-indexed local arrays to scratch and only
    * small bounded arrays to if-else trees / csel. */
   NIR_PASS(_, nir, agx_apple9_lower_indirect_temps);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_var_copies);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, agx_nir_lower_frag_sidefx);
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);
   }

   /* Clean up deref gunk after lowering I/O */
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_alu);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32 | 64, false);
   NIR_PASS(_, nir, agx_lower_sincos);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, agx_lower_front_face,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);

   agx_optimize_loop_nir(nir);

   /* Lower idiv after an optimization loop so we can constant fold more before
    * nir_opt_idiv_const.
    */
   NIR_PASS(_, nir, nir_opt_idiv_const, 16);

   nir_lower_idiv_options idiv_options = {
      .allow_fp16 = true,
   };

   NIR_PASS(_, nir, nir_lower_idiv, &idiv_options);

   /* Has to run after nir_lower_idiv */
   NIR_PASS(_, nir, agx_nir_lower_accurate_frcp);

   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   /* We're lowered away all variables. Remove them all for smaller shaders. */
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_all, NULL);
   nir->info.io_lowered = true;

   /* Move before lowering */
   nir_move_options move_all = nir_move_const_undef | nir_move_load_ubo |
                               nir_move_load_input | nir_move_load_frag_coord |
                               nir_move_comparisons | nir_move_copies |
                               nir_move_load_ssbo | nir_move_alu;

   NIR_PASS(_, nir, nir_opt_sink, move_all);
   NIR_PASS(_, nir, nir_opt_move, move_all);
}

static bool
lower_printf_buffer(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *_)
{
   uint64_t value = 0;
   if (intr->intrinsic == nir_intrinsic_load_printf_buffer_address)
      value = LIBAGX_PRINTF_BUFFER_ADDRESS;
   else if (intr->intrinsic == nir_intrinsic_load_printf_buffer_size)
      value = LIBAGX_PRINTF_BUFFER_SIZE;
   else
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_intN_t(b, value, intr->def.bit_size));
   return true;
}

bool
agx_nir_lower_printf_buffer(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, lower_printf_buffer,
                                     nir_metadata_control_flow, NULL);
}
