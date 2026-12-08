/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "gallium/include/pipe/p_defines.h"
#include "vulkan/vulkan_core.h"
#include "agx_abi.h"
#include "agx_nir_texture.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_buffer.h"
#include "hk_descriptor_set_layout.h"
#include "hk_sampler.h"
#include "hk_shader.h"

#include "nir.h"
#include "util/bitset.h"
#include "nir_builder.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "shader_enums.h"
#include "vk_pipeline.h"

struct lower_descriptors_ctx {
   const struct hk_descriptor_set_layout *set_layouts[HK_MAX_SETS];

   bool root_uniform;
   bool native_workgroup_counts;
   bool clamp_desc_array_bounds;
   nir_address_format ubo_addr_format;
   nir_address_format ssbo_addr_format;
};

static const struct hk_descriptor_set_binding_layout *
get_binding_layout(uint32_t set, uint32_t binding,
                   const struct lower_descriptors_ctx *ctx)
{
   assert(set < HK_MAX_SETS);
   assert(ctx->set_layouts[set] != NULL);

   const struct hk_descriptor_set_layout *set_layout = ctx->set_layouts[set];

   assert(binding < set_layout->binding_count);
   return &set_layout->binding[binding];
}

static nir_def *
load_speculatable(nir_builder *b, unsigned num_components, unsigned bit_size,
                  nir_def *addr, unsigned align)
{
   return nir_load_global_constant(b, num_components, bit_size, addr,
                                   .align_mul = align,
                                   .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
load_root(nir_builder *b, unsigned num_components, unsigned bit_size,
          nir_def *offset, unsigned align)
{
   nir_def *addr = nir_iadd(b, nir_load_root_agx(b), nir_u2u64(b, offset));

   return load_speculatable(b, num_components, bit_size, addr, align);
}

static bool
lower_load_constant(nir_builder *b, nir_intrinsic_instr *load,
                    const struct lower_descriptors_ctx *ctx)
{
   assert(load->intrinsic == nir_intrinsic_load_constant);
   b->cursor = nir_before_instr(&load->instr);

   /* Extraction happens before stage emulation/cloning, so every variant
    * addresses the same immutable data through its API stage's root slot.
    */
   unsigned slot = hk_root_descriptor_offset(constant_data) +
                   b->shader->info.stage * sizeof(uint64_t);
   /* G16 binds the root table as UBO 0, just as for descriptor-set roots.
    * Read the pointer directly from that uniform binding instead of fetching
    * the root address and then loading the pointer from global memory.
    * The driver always uploads this root word, even when the shader does
    * not enter the branch using its table, so fetching it can speculate.
    */
   nir_def *addr = ctx->root_uniform
      ? nir_load_ubo(b, 1, 64, nir_imm_int(b, 0), nir_imm_int(b, slot),
                     .align_mul = 8, .range_base = slot, .range = 8,
                     .access = ACCESS_CAN_SPECULATE)
      : load_root(b, 1, 64, nir_imm_int(b, slot), 8);
   nir_def *offset = nir_iadd_imm(b, load->src[0].ssa,
                                 nir_intrinsic_base(load));

   unsigned bytes = load->def.num_components * load->def.bit_size / 8;
   assert(bytes <= b->shader->constant_data_size);
   unsigned align = nir_intrinsic_align_mul(load);
   unsigned align_offset = (nir_intrinsic_align_offset(load) +
                            nir_intrinsic_base(load)) % align;
   unsigned last = b->shader->constant_data_size - bytes;
   assert(last >= align_offset);
   last = align_offset + ((last - align_offset) & ~(align - 1));

   /* An out-of-range constant array index is undefined, but must not fault
    * or read outside the shader allocation. Preserve the load's alignment.
    */
   offset = nir_umin(b, offset, nir_imm_int(b, last));
   nir_def *data = nir_load_global_constant(
      b, load->def.num_components, load->def.bit_size,
      nir_iadd(b, addr, nir_u2u64(b, offset)), .align_mul = align,
      .align_offset = align_offset,
      .access = ACCESS_CAN_SPECULATE | ACCESS_IN_BOUNDS);

   nir_def_replace(&load->def, data);

   return true;
}

static nir_def *
load_dynamic_buffer_start(nir_builder *b, uint32_t set,
                          const struct lower_descriptors_ctx *ctx)
{
   int dynamic_buffer_start_imm = 0;
   for (uint32_t s = 0; s < set; s++) {
      if (ctx->set_layouts[s] == NULL) {
         dynamic_buffer_start_imm = -1;
         break;
      }

      dynamic_buffer_start_imm += ctx->set_layouts[s]->vk.dynamic_descriptor_count;
   }

   if (dynamic_buffer_start_imm >= 0) {
      return nir_imm_int(b, dynamic_buffer_start_imm);
   } else {
      uint32_t root_offset =
         hk_root_descriptor_offset(set_dynamic_buffer_start) + set;

      return nir_u2u32(b, load_root(b, 1, 8, nir_imm_int(b, root_offset), 1));
   }
}

static nir_def *
load_descriptor(nir_builder *b, unsigned num_components, unsigned bit_size,
                uint32_t set, uint32_t binding, nir_def *index,
                unsigned offset_B, const struct lower_descriptors_ctx *ctx)
{
   const struct hk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   if (ctx->clamp_desc_array_bounds)
      index =
         nir_umin(b, index, nir_imm_int(b, binding_layout->array_size - 1));

   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      /* Get the index in the root descriptor table dynamic_buffers array. */
      nir_def *dynamic_buffer_start = load_dynamic_buffer_start(b, set, ctx);

      index = nir_iadd(b, index,
                       nir_iadd_imm(b, dynamic_buffer_start,
                                    binding_layout->dynamic_buffer_index));

      nir_def *root_desc_offset = nir_iadd_imm(
         b, nir_amul_imm(b, index, sizeof(struct hk_buffer_address)),
         hk_root_descriptor_offset(dynamic_buffers));

      assert(num_components == 4 && bit_size == 32);
      nir_def *desc = load_root(b, 4, 32, root_desc_offset, 16);

      /* We know a priori that the the .w compnent (offset) is zero */
      return nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
   }

   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
      nir_def *base_addr = nir_iadd_imm(b, nir_load_descriptor_set_agx(b, set),
                                        binding_layout->offset);

      assert(binding_layout->stride == 1);
      const uint32_t binding_size = binding_layout->array_size;

      /* Convert it to nir_address_format_64bit_bounded_global */
      assert(num_components == 4 && bit_size == 32);
      return nir_vec4(b, nir_unpack_64_2x32_split_x(b, base_addr),
                      nir_unpack_64_2x32_split_y(b, base_addr),
                      nir_imm_int(b, binding_size), nir_imm_int(b, 0));
   }

   default: {
      assert(binding_layout->stride > 0);
      nir_def *desc_ubo_offset =
         nir_iadd_imm(b, nir_amul_imm(b, index, binding_layout->stride),
                      binding_layout->offset + offset_B);

      unsigned desc_align_mul = (1 << (ffs(binding_layout->stride) - 1));
      desc_align_mul = MIN2(desc_align_mul, 16);
      unsigned desc_align_offset = binding_layout->offset + offset_B;
      desc_align_offset %= desc_align_mul;

      nir_def *desc;
      nir_def *set_addr = nir_load_descriptor_set_agx(b, set);
      desc = nir_load_global_constant_offset(
         b, num_components, bit_size, set_addr, desc_ubo_offset,
         .align_mul = desc_align_mul, .align_offset = desc_align_offset,
         .access = ACCESS_CAN_SPECULATE);

      if (binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
          binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
         /* We know a priori that the the .w compnent (offset) is zero */
         assert(num_components == 4 && bit_size == 32);
         desc = nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
      }
      return desc;
   }
   }
}

static bool
is_idx_intrin(nir_intrinsic_instr *intrin)
{
   while (intrin->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      intrin = nir_src_as_intrinsic(intrin->src[0]);
      if (intrin == NULL)
         return false;
   }

   return intrin->intrinsic == nir_intrinsic_vulkan_resource_index;
}

static nir_def *
load_descriptor_for_idx_intrin(nir_builder *b, nir_intrinsic_instr *intrin,
                               unsigned num_components, unsigned bit_size,
                               const struct lower_descriptors_ctx *ctx)
{
   nir_def *index = nir_imm_int(b, 0);

   while (intrin->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      index = nir_iadd(b, index, intrin->src[1].ssa);
      intrin = nir_src_as_intrinsic(intrin->src[0]);
   }

   assert(intrin->intrinsic == nir_intrinsic_vulkan_resource_index);
   uint32_t set = nir_intrinsic_desc_set(intrin);
   uint32_t binding = nir_intrinsic_binding(intrin);
   index = nir_iadd(b, index, intrin->src[0].ssa);

   return load_descriptor(b, num_components, bit_size, set, binding, index, 0,
                          ctx);
}

static bool
try_lower_load_vulkan_descriptor(nir_builder *b, nir_intrinsic_instr *intrin,
                                 const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   b->cursor = nir_before_instr(&intrin->instr);

   nir_intrinsic_instr *idx_intrin = nir_src_as_intrinsic(intrin->src[0]);
   if (idx_intrin == NULL || !is_idx_intrin(idx_intrin)) {
      assert(desc_type == nir_descriptor_type_storage_buffer ||
             desc_type == nir_descriptor_type_acceleration_structure);
      return false;
   }

   nir_def *desc = load_descriptor_for_idx_intrin(
      b, idx_intrin, intrin->def.num_components, intrin->def.bit_size, ctx);

   if (desc_type == nir_descriptor_type_uniform_buffer ||
       desc_type == nir_descriptor_type_storage_buffer) {
      /* Buffer descriptors always use struct hk_buffer_address whose .w
       * component (initial byte offset) is zero, including in
       * VK_DESCRIPTOR_TYPE_MUTABLE_EXT bindings. */
      assert(desc->num_components == 4 && desc->bit_size == 32);
      desc = nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
   }

   nir_def_rewrite_uses(&intrin->def, desc);

   return true;
}

static bool
_lower_sysval_to_root_table(nir_builder *b, nir_intrinsic_instr *intrin,
                            uint32_t root_table_offset)
{
   b->cursor = nir_instr_remove(&intrin->instr);
   assert((root_table_offset & 3) == 0 && "aligned");

   nir_def *val = load_root(b, intrin->def.num_components, intrin->def.bit_size,
                            nir_imm_int(b, root_table_offset), 4);

   nir_def_rewrite_uses(&intrin->def, val);

   return true;
}

#define lower_sysval_to_root_table(b, intrin, member)                          \
   _lower_sysval_to_root_table(b, intrin, hk_root_descriptor_offset(member))

static bool
lower_dispatch_base(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_base_workgroup_id:
      return lower_sysval_to_root_table(b, intr, cs.base_group);
   case nir_intrinsic_load_base_global_invocation_id:
      return lower_sysval_to_root_table(b, intr, cs.base_invocation);
   default:
      return false;
   }
}

bool
hk_nir_lower_dispatch_base(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, lower_dispatch_base,
                                     nir_metadata_control_flow, NULL);
}

static bool
lower_load_push_constant(nir_builder *b, nir_intrinsic_instr *load,
                         const struct lower_descriptors_ctx *ctx)
{
   const uint32_t push_region_offset = hk_root_descriptor_offset(push);
   const uint32_t base = nir_intrinsic_base(load);

   b->cursor = nir_before_instr(&load->instr);

   nir_def *offset =
      nir_iadd_imm(b, load->src[0].ssa, push_region_offset + base);

   nir_def *val = load_root(b, load->def.num_components, load->def.bit_size,
                            offset, load->def.bit_size / 8);

   nir_def_rewrite_uses(&load->def, val);

   return true;
}

static void
get_resource_deref_binding(nir_builder *b, nir_deref_instr *deref,
                           uint32_t *set, uint32_t *binding, nir_def **index)
{
   if (deref->deref_type == nir_deref_type_array) {
      *index = deref->arr.index.ssa;
      deref = nir_deref_instr_parent(deref);
   } else {
      *index = nir_imm_int(b, 0);
   }

   assert(deref->deref_type == nir_deref_type_var);
   nir_variable *var = deref->var;

   *set = var->data.descriptor_set;
   *binding = var->data.binding;
}

static nir_def *
load_resource_deref_desc(nir_builder *b, unsigned num_components,
                         unsigned bit_size, nir_deref_instr *deref,
                         unsigned offset_B,
                         const struct lower_descriptors_ctx *ctx)
{
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, deref, &set, &binding, &index);
   return load_descriptor(b, num_components, bit_size, set, binding, index,
                          offset_B, ctx);
}

static nir_def *
load_image_handle(nir_builder *b, const struct lower_descriptors_ctx *ctx,
                  nir_src src, unsigned offset_B)

{
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, nir_src_as_deref(src), &set, &binding, &index);

   const struct hk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   if (ctx->clamp_desc_array_bounds)
      index =
         nir_umin(b, index, nir_imm_int(b, binding_layout->array_size - 1));

   assert(binding_layout->stride > 0);
   nir_def *desc_offs_B =
      nir_iadd_imm(b, nir_amul_imm(b, index, binding_layout->stride),
                   binding_layout->offset + offset_B);

   return nir_bindless_image_agx(b, desc_offs_B, .desc_set = set);
}

static bool
lower_image_intrin(nir_builder *b, nir_intrinsic_instr *intr,
                   const struct lower_descriptors_ctx *ctx)
{
   b->cursor = nir_before_instr(&intr->instr);

   /* Apple9 puts the software PBE at offset 0 of hk_apple9_storage_descriptor,
    * so every storage intrinsic addresses the descriptor base directly. */
   nir_rewrite_image_intrinsic(intr,
                               load_image_handle(b, ctx, intr->src[0], 0),
                               nir_image_intrinsic_type_bindless);

   return true;
}

static VkQueryPipelineStatisticFlagBits
translate_pipeline_stat_bit(enum pipe_statistics_query_index pipe)
{
   switch (pipe) {
   case PIPE_STAT_QUERY_IA_VERTICES:
      return VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT;
   case PIPE_STAT_QUERY_IA_PRIMITIVES:
      return VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT;
   case PIPE_STAT_QUERY_VS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_GS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_GS_PRIMITIVES:
      return VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT;
   case PIPE_STAT_QUERY_C_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_C_PRIMITIVES:
      return VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT;
   case PIPE_STAT_QUERY_PS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_HS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT;
   case PIPE_STAT_QUERY_DS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_CS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_TS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT;
   case PIPE_STAT_QUERY_MS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT;
   default:
      UNREACHABLE("invalid statistic");
   }
}

struct lower_uvs_args {
   mesa_shader_stage sw_stage;
   unsigned nr_vbos;
};

static bool
lower_uvs_index(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   const struct lower_uvs_args *args = data;

   switch (intrin->intrinsic) {
   case nir_intrinsic_load_uvs_index_agx: {
      gl_varying_slot slot = nir_intrinsic_io_semantics(intrin).location;
      unsigned offset = hk_root_descriptor_offset(draw.uvs_index[slot]);
      b->cursor = nir_instr_remove(&intrin->instr);

      nir_def *val = load_root(b, 1, 8, nir_imm_int(b, offset), 1);
      nir_def_rewrite_uses(&intrin->def, nir_u2u16(b, val));
      return true;
   }

   case nir_intrinsic_load_shader_part_tests_zs_agx:
      return lower_sysval_to_root_table(b, intrin, draw.no_epilog_discard);

   case nir_intrinsic_load_api_sample_mask_agx:
      return lower_sysval_to_root_table(b, intrin, draw.api_sample_mask);

   case nir_intrinsic_load_sample_positions_agx:
      return lower_sysval_to_root_table(b, intrin, draw.ppp_multisamplectl);

   case nir_intrinsic_load_depth_never_agx:
      return lower_sysval_to_root_table(b, intrin, draw.force_never_in_shader);

   case nir_intrinsic_load_geometry_param_buffer_poly:
      return lower_sysval_to_root_table(b, intrin, draw.geometry_params);

   case nir_intrinsic_load_vs_outputs_poly:
      return lower_sysval_to_root_table(b, intrin, draw.vertex_outputs);

   case nir_intrinsic_load_tess_param_buffer_poly:
      return lower_sysval_to_root_table(b, intrin, draw.tess_params);

   case nir_intrinsic_load_vertex_param_buffer_poly:
      if (args->sw_stage == MESA_SHADER_VERTEX) {
         b->cursor = nir_instr_remove(&intrin->instr);

         unsigned base = AGX_ABI_VUNI_VERTEX_PARAMS(args->nr_vbos);
         nir_def *val = nir_load_preamble(b, 1, 64, .base = base);
         nir_def_rewrite_uses(&intrin->def, val);

         return true;
      } else {
         return lower_sysval_to_root_table(b, intrin, draw.vertex_params);
      }

   case nir_intrinsic_load_rasterization_stream:
      return lower_sysval_to_root_table(b, intrin, draw.rasterization_stream);

   case nir_intrinsic_load_vbo_stride_agx:
      return lower_sysval_to_root_table(
         b, intrin, draw.attrib_strides[nir_src_as_uint(intrin->src[0])]);

   case nir_intrinsic_load_is_first_fan_agx: {
      unsigned offset = hk_root_descriptor_offset(draw.provoking);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 16, nir_imm_int(b, offset), 2);
      nir_def_rewrite_uses(&intrin->def, nir_ieq_imm(b, val, 1));
      return true;
   }

   case nir_intrinsic_load_provoking_last: {
      unsigned offset = hk_root_descriptor_offset(draw.provoking);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 16, nir_imm_int(b, offset), 2);
      nir_def_rewrite_uses(&intrin->def, nir_b2b32(b, nir_ieq_imm(b, val, 2)));
      return true;
   }

   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_draw_id: {
      b->cursor = nir_instr_remove(&intrin->instr);

      unsigned base = AGX_ABI_VUNI_FIRST_VERTEX(args->nr_vbos);
      unsigned size = 32;

      if (intrin->intrinsic == nir_intrinsic_load_base_instance) {
         base = AGX_ABI_VUNI_BASE_INSTANCE(args->nr_vbos);
      } else if (intrin->intrinsic == nir_intrinsic_load_draw_id) {
         base = AGX_ABI_VUNI_DRAW_ID(args->nr_vbos);
         size = 16;
      }

      nir_def *val = nir_load_preamble(b, 1, size, .base = base);
      nir_def_rewrite_uses(&intrin->def,
                           nir_u2uN(b, val, intrin->def.bit_size));
      return true;
   }

   case nir_intrinsic_load_stat_query_address_poly: {
      b->cursor = nir_instr_remove(&intrin->instr);

      unsigned off1 = hk_root_descriptor_offset(draw.pipeline_stats);
      unsigned off2 = hk_root_descriptor_offset(draw.pipeline_stats_flags);

      nir_def *base = load_root(b, 1, 64, nir_imm_int(b, off1), 8);
      nir_def *flags = load_root(b, 1, 16, nir_imm_int(b, off2), 2);

      unsigned query = nir_intrinsic_base(intrin);
      VkQueryPipelineStatisticFlagBits bit = translate_pipeline_stat_bit(query);

      /* Prefix sum to find the compacted offset */
      nir_def *idx = nir_bit_count(b, nir_iand_imm(b, flags, bit - 1));
      nir_def *addr = nir_iadd(
         b, base, nir_amul_imm(b, nir_u2u64(b, idx), sizeof(uint64_t)));

      /* The above returns garbage if the query isn't actually enabled, handle
       * that case.
       *
       * TODO: Optimize case where we *know* the query is present?
       */
      nir_def *present = nir_ine_imm(b, nir_iand_imm(b, flags, bit), 0);

      /* Sometimes we insert a GS internally, it should not contribute to GS
       * statistics. This is not strictly needed for Vulkan but vkd3d-proton
       * tests it and we should avoid the surprising behaviour.
       */
      if (query == PIPE_STAT_QUERY_GS_INVOCATIONS ||
          query == PIPE_STAT_QUERY_GS_PRIMITIVES) {

         unsigned api_gs_offset = hk_root_descriptor_offset(draw.api_gs);
         nir_def *api_gs =
            load_root(b, 1, 16, nir_imm_int(b, api_gs_offset), 4);

         present = nir_iand(b, present, nir_ine_imm(b, api_gs, 0));
      }

      addr = nir_bcsel(b, present, addr,
                       nir_imm_int64(b, AGX_SCRATCH_PAGE_ADDRESS));

      nir_def_rewrite_uses(&intrin->def, addr);
      return true;
   }

   default:
      return false;
   }
}

static bool
hk_is_draw_param_buffer(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_tess_param_buffer_poly:
   case nir_intrinsic_load_geometry_param_buffer_poly:
   case nir_intrinsic_load_vertex_param_buffer_poly:
      return true;
   default:
      return false;
   }
}

/* The software pre-rasterization stages read the per-draw tessellation,
 * geometry and vertex parameter structs, and memory they point to, through
 * constant loads. These structs live in command-buffer pool memory that the
 * CPU rewrites for every draw and that earlier passes of the same stream
 * write (the tessellator's index buffer, the indirect setup kernels). On
 * G17G a read hoisted into the launch setup returned stale contents of such
 * memory (tessellation tess_io max_in_out, the inline tessellator), so make
 * every load whose address derives from these structs an ordinary global
 * load, which the preamble never takes.
 */
static bool
hk_unhoist_draw_param_loads(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   /* Replacement loads get fresh indices: give them room up front. */
   const unsigned nr_defs = impl->ssa_alloc * 2 + 64;
   BITSET_WORD *derived = calloc(BITSET_WORDS(nr_defs), sizeof(BITSET_WORD));
#define HK_DERIVED(d) ((d)->index < nr_defs && BITSET_TEST(derived, (d)->index))
   if (!derived)
      return false;
   bool progress = false;
   /* Two sweeps reach values that flow around loop back edges. */
   for (unsigned sweep = 0; sweep < 2; ++sweep) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def)
               continue;
            bool from_param = hk_is_draw_param_buffer(instr);
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
                  from_param |= HK_DERIVED(alu->src[i].src.ssa);
            } else if (instr->type == nir_instr_type_phi) {
               nir_foreach_phi_src(src, nir_instr_as_phi(instr))
                  from_param |= HK_DERIVED(src->src.ssa);
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_global &&
                   intr->intrinsic != nir_intrinsic_load_global_constant)
                  goto mark;
               if (!HK_DERIVED(intr->src[0].ssa))
                  goto mark;
               from_param = true;
               if (intr->intrinsic == nir_intrinsic_load_global_constant) {
                  nir_builder b = nir_builder_at(nir_before_instr(instr));
                  nir_def *repl = nir_load_global(
                     &b, intr->def.num_components, intr->def.bit_size,
                     intr->src[0].ssa, .align_mul = nir_intrinsic_align_mul(intr),
                     .align_offset = nir_intrinsic_align_offset(intr));
                  nir_def_replace(&intr->def, repl);
                  def = repl;
                  progress = true;
               } else if (nir_intrinsic_access(intr) & ACCESS_CAN_REORDER) {
                  nir_intrinsic_set_access(
                     intr, nir_intrinsic_access(intr) & ~ACCESS_CAN_REORDER);
                  progress = true;
               }
            }
         mark:
            if (from_param && def->index < nr_defs)
               BITSET_SET(derived, def->index);
         }
      }
   }
#undef HK_DERIVED
   free(derived);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
hk_lower_uvs_index(nir_shader *s, mesa_shader_stage sw_stage, unsigned nr_vbos)
{
   struct lower_uvs_args args = {
      .sw_stage = sw_stage,
      .nr_vbos = nr_vbos,
   };
   bool progress = hk_unhoist_draw_param_loads(s);
   return nir_shader_intrinsics_pass(s, lower_uvs_index,
                                     nir_metadata_control_flow, &args) ||
          progress;
}

static bool
try_lower_intrin(nir_builder *b, nir_intrinsic_instr *intrin,
                 const struct lower_descriptors_ctx *ctx)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_constant:
      return lower_load_constant(b, intrin, ctx);

   case nir_intrinsic_load_vulkan_descriptor:
      return try_lower_load_vulkan_descriptor(b, intrin, ctx);

   case nir_intrinsic_load_workgroup_size:
      UNREACHABLE("Should have been lowered by nir_lower_cs_intrinsics()");

   case nir_intrinsic_load_base_workgroup_id:
      return lower_sysval_to_root_table(b, intrin, cs.base_group);

   case nir_intrinsic_load_push_constant:
      return lower_load_push_constant(b, intrin, ctx);

   case nir_intrinsic_load_view_index:
      return lower_sysval_to_root_table(b, intrin, draw.view_index);

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_store_block_agx:
      return lower_image_intrin(b, intrin, ctx);

   case nir_intrinsic_load_num_workgroups: {
      /* Task and mesh workgroup counts are lowered with their stages.
       * On Apple10 (G17G), compute reads num_workgroups natively from SR. */
      if (b->shader->info.stage == MESA_SHADER_TASK ||
          b->shader->info.stage == MESA_SHADER_MESH ||
          (ctx->native_workgroup_counts &&
           b->shader->info.stage == MESA_SHADER_COMPUTE))
         return false;

      b->cursor = nir_instr_remove(&intrin->instr);

      unsigned offset = hk_root_descriptor_offset(cs.group_count_addr);
      nir_def *ptr = load_root(b, 1, 64, nir_imm_int(b, offset), 4);
      nir_def *val = load_speculatable(b, 3, 32, ptr, 4);

      nir_def_rewrite_uses(&intrin->def, val);
      return true;
   }

   default:
      return false;
   }
}

/* Bytes per plane of a G16 sampled descriptor, see hk_apple9_image_part. */
static unsigned
apple9_record_size(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
             ? sizeof(struct hk_apple9_image_part) +
                  sizeof(struct hk_apple9_sampler_part)
          : type == VK_DESCRIPTOR_TYPE_SAMPLER
             ? sizeof(struct hk_apple9_sampler_part)
             : sizeof(struct hk_apple9_image_part);
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex,
          const struct lower_descriptors_ctx *ctx)
{
   b->cursor = nir_before_instr(&tex->instr);

   nir_def *texture = nir_steal_tex_src(tex, nir_tex_src_texture_deref);
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_deref);
   if (!texture) {
      assert(!sampler);
      return false;
   }

   /* Input attachment lowering records the attachment index in texture_index
    * and any dynamic array offset in texture_offset. Our bindless handle
    * already addresses the attachment array deref directly. */
   if (tex->input_attachment_index) {
      nir_steal_tex_src(tex, nir_tex_src_texture_offset);
      tex->texture_index = 0;
      tex->texture_array_size = 0;
      tex->input_attachment_index = false;
   }

   nir_def *plane_ssa = nir_steal_tex_src(tex, nir_tex_src_plane);
   const uint32_t plane =
      plane_ssa ? nir_src_as_uint(nir_src_for_ssa(plane_ssa)) : 0;
   uint32_t tex_set, tex_binding;
   nir_def *tex_index;
   get_resource_deref_binding(b, nir_src_as_deref(nir_src_for_ssa(texture)),
                              &tex_set, &tex_binding, &tex_index);
   /* Planes are consecutive descriptors. Each plane is a whole record: an
    * image part, followed by a sampler part in combined image samplers. A
    * texture and sampler taken from one variable (a combined image sampler,
    * including one stored in a mutable binding) read the plane's sampler part.
    * Separate texture and sampler variables read separate records, even when
    * they alias one mutable binding. */
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_BUF &&
       (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels ||
        tex->op == nir_texop_texture_samples))
      tex->backend_flags |= AGX_TEXTURE_FLAG_METADATA_QUERY;
   bool combined = false;
   uint32_t s_set = 0, s_binding = 0;
   nir_def *s_index = NULL;
   if (sampler) {
      get_resource_deref_binding(b, nir_src_as_deref(nir_src_for_ssa(sampler)),
                                 &s_set, &s_binding, &s_index);
      /* Resource derefs are variable-rooted (get_resource_deref_binding). */
      nir_variable *s_var = nir_deref_instr_get_variable(
         nir_src_as_deref(nir_src_for_ssa(sampler)));
      nir_variable *t_var = nir_deref_instr_get_variable(
         nir_src_as_deref(nir_src_for_ssa(texture)));
      assert(s_var && t_var);
      combined = s_var == t_var;
   }
   uint64_t plane_size_B = apple9_record_size(
      combined ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
               : get_binding_layout(tex_set, tex_binding, ctx)->type);
   const uint64_t plane_offset_B = plane * plane_size_B;
   uint64_t sampler_part_B = plane_offset_B;
   if (sampler) {
      /* A sampler variable on a combined image sampler binding still reads
       * the binding's sampler part, after the image part. */
      const VkDescriptorType s_type = get_binding_layout(s_set, s_binding, ctx)->type;
      sampler_part_B =
         combined ? plane_offset_B + sizeof(struct hk_apple9_image_part)
                  : plane * apple9_record_size(s_type) +
                       (s_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                           ? sizeof(struct hk_apple9_image_part) : 0);
   }

   /* LOD bias is passed in the descriptor set, rather than embedded into
    * the sampler descriptor. For immutable samplers, fold the compile-time
    * constant directly so constant-LOD samples can use inline immediate LOD
    * and zero-bias samples avoid preamble descriptor loads.
    */
   if (tex->op == nir_texop_lod_bias) {
      const bool nudge = tex->backend_flags & HK_TEX_TXL_NUDGE;
      const struct hk_descriptor_set_binding_layout *s_bl =
         sampler ? get_binding_layout(s_set, s_binding, ctx) : NULL;
      if (s_bl && s_bl->immutable_samplers != NULL && s_bl->array_size > 0) {
         bool const_val = false;
         uint16_t val = 0;
         if (s_index && nir_src_is_const(nir_src_for_ssa(s_index))) {
            uint32_t idx =
               MIN2(nir_src_as_uint(nir_src_for_ssa(s_index)),
                    s_bl->array_size - 1);
            const struct hk_sampler *imm_s = s_bl->immutable_samplers[idx];
            if (imm_s) {
               val = nudge ? imm_s->txl_nudge_fp16 : imm_s->lod_bias_fp16;
               const_val = true;
            }
         } else if (s_bl->immutable_samplers[0]) {
            val = nudge ? s_bl->immutable_samplers[0]->txl_nudge_fp16
                        : s_bl->immutable_samplers[0]->lod_bias_fp16;
            const_val = true;
            for (uint32_t i = 1; i < s_bl->array_size; ++i) {
               const struct hk_sampler *imm_s = s_bl->immutable_samplers[i];
               if (!imm_s ||
                   (nudge ? imm_s->txl_nudge_fp16 : imm_s->lod_bias_fp16) !=
                      val) {
                  const_val = false;
                  break;
               }
            }
         }
         if (const_val) {
            nir_def_replace(&tex->def, nir_imm_intN_t(b, val, 16));
            return true;
         }
      }

      unsigned offs =
         sampler_part_B +
         (nudge ? offsetof(struct hk_apple9_sampler_part, txl_nudge_fp16)
                : offsetof(struct hk_apple9_sampler_part, lod_bias_fp16));

      nir_def *bias = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)), offs, ctx);

      nir_def_replace(&tex->def, bias);
      return true;
   }

   if (tex->op == nir_texop_image_min_lod_agx) {
      assert(tex->dest_type == nir_type_float16 ||
             tex->dest_type == nir_type_uint16);

      const bool fp16 = tex->dest_type == nir_type_float16;
      unsigned offs =
         fp16 ? offsetof(struct hk_apple9_image_part, min_lod_fp16)
              : offsetof(struct hk_apple9_image_part, min_lod_uint16);

      nir_def *min = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(texture)),
         plane_offset_B + offs, ctx);

      nir_def_replace(&tex->def, min);
      return true;
   }

   {
      /* The handle is the image part's address. */
      nir_def *handle =
         load_image_handle(b, ctx, nir_src_for_ssa(texture), plane_offset_B);

      nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle);
   }

   if (sampler != NULL) {
      /* The handle is the sampler part's address; Apple9 has no sampler heap
       * index. */
      uint32_t set, binding;
      nir_def *idx;
      get_resource_deref_binding(b, nir_src_as_deref(nir_src_for_ssa(sampler)),
                                 &set, &binding, &idx);
      const struct hk_descriptor_set_binding_layout *binding_layout =
         get_binding_layout(set, binding, ctx);
      if (binding_layout->immutable_samplers != NULL &&
          binding_layout->array_size > 0) {
         bool known = false;
         bool unnorm = false;
         if (nir_src_is_const(nir_src_for_ssa(idx))) {
            uint32_t i = MIN2(nir_src_as_uint(nir_src_for_ssa(idx)),
                              binding_layout->array_size - 1);
            const struct hk_sampler *imm_s =
               binding_layout->immutable_samplers[i];
            if (imm_s) {
               unnorm = imm_s->planes[0].apple9.runtime_sampler[AGX_APPLE9_SAMP_PIXEL_COORDS] != 0;
               known = true;
            }
         } else if (binding_layout->immutable_samplers[0]) {
            unnorm =
               binding_layout->immutable_samplers[0]->planes[0].apple9.runtime_sampler[AGX_APPLE9_SAMP_PIXEL_COORDS] != 0;
            known = true;
            for (uint32_t i = 1; i < binding_layout->array_size; ++i) {
               const struct hk_sampler *imm_s =
                  binding_layout->immutable_samplers[i];
               if (!imm_s ||
                   (imm_s->planes[0].apple9.runtime_sampler[AGX_APPLE9_SAMP_PIXEL_COORDS] != 0) != unnorm) {
                  known = false;
                  break;
               }
            }
         }
         if (known) {
            tex->backend_flags |= unnorm
               ? AGX_APPLE9_TEXTURE_UNNORMALIZED_SAMPLER
               : AGX_APPLE9_TEXTURE_NORMALIZED_SAMPLER;
         }
      }
      if (ctx->clamp_desc_array_bounds)
         idx = nir_umin(b, idx, nir_imm_int(b, binding_layout->array_size - 1));
      nir_def *desc_offs_B = nir_iadd_imm(
         b, nir_amul_imm(b, idx, binding_layout->stride),
         binding_layout->offset + sampler_part_B);
      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle,
         nir_bindless_sampler_agx(b, desc_offs_B, nir_imm_intN_t(b, 0, 16),
                                  .desc_set = set));
   }

   return true;
}

static bool
try_lower_descriptors_instr(nir_builder *b, nir_instr *instr, void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;

   switch (instr->type) {
   case nir_instr_type_tex:
      return lower_tex(b, nir_instr_as_tex(instr), ctx);
   case nir_instr_type_intrinsic:
      return try_lower_intrin(b, nir_instr_as_intrinsic(instr), ctx);
   default:
      return false;
   }
}

static bool
lower_ssbo_resource_index(nir_builder *b, nir_intrinsic_instr *intrin,
                          const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer &&
       desc_type != nir_descriptor_type_acceleration_structure)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   uint32_t set = nir_intrinsic_desc_set(intrin);
   uint32_t binding = nir_intrinsic_binding(intrin);
   nir_def *index = intrin->src[0].ssa;

   const struct hk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   if (desc_type == nir_descriptor_type_acceleration_structure) {
      if (ctx->clamp_desc_array_bounds)
         index =
            nir_umin(b, index, nir_imm_int(b, binding_layout->array_size - 1));
      assert(binding_layout->stride > 0 && (binding_layout->stride % 8) == 0 &&
             (binding_layout->stride >> 3) <= UINT8_MAX);
      nir_def *set_addr = nir_load_descriptor_set_agx(b, set);
      nir_def *off =
         nir_iadd_imm(b, nir_amul_imm(b, index, binding_layout->stride),
                      binding_layout->offset);
      nir_def *addr = nir_iadd(b, set_addr, nir_u2u64(b, off));
      addr = nir_ior_imm(b, addr, (uint64_t)(binding_layout->stride >> 3) << 56);
      nir_def_rewrite_uses(&intrin->def, addr);
      return true;
   }

   nir_def *binding_addr;
   uint32_t binding_stride;
   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      nir_def *set_addr = nir_load_descriptor_set_agx(b, set);
      binding_addr = nir_iadd_imm(b, set_addr, binding_layout->offset);
      binding_stride = binding_layout->stride;
      break;
   }

   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      const uint32_t root_desc_addr_offset =
         hk_root_descriptor_offset(root_desc_addr);

      nir_def *root_desc_addr =
         load_root(b, 1, 64, nir_imm_int(b, root_desc_addr_offset), 8);

      nir_def *dynamic_buffer_start =
         nir_iadd_imm(b, load_dynamic_buffer_start(b, set, ctx),
                      binding_layout->dynamic_buffer_index);

      nir_def *dynamic_binding_offset =
         nir_iadd_imm(b,
                      nir_amul_imm(b, dynamic_buffer_start,
                                   sizeof(struct hk_buffer_address)),
                      hk_root_descriptor_offset(dynamic_buffers));

      binding_addr =
         nir_iadd(b, root_desc_addr, nir_u2u64(b, dynamic_binding_offset));
      binding_stride = sizeof(struct hk_buffer_address);
      break;
   }

   default:
      UNREACHABLE("Not an SSBO descriptor");
   }

   /* Tuck the stride (in 16-byte units, supporting up to 4080B mutable
    * descriptors including 256B combined-image-sampler+SSBO slots) in the top
    * 8 bits of the binding address. */
   assert(binding_stride % 16 == 0 && (binding_stride >> 4) <= UINT8_MAX);
   binding_addr =
      nir_ior_imm(b, binding_addr, (uint64_t)(binding_stride >> 4) << 56);

   const uint32_t binding_size = binding_layout->array_size * binding_stride;
   nir_def *offset_in_binding = nir_amul_imm(b, index, binding_stride);

   nir_def *addr = nir_vec4(b, nir_unpack_64_2x32_split_x(b, binding_addr),
                            nir_unpack_64_2x32_split_y(b, binding_addr),
                            nir_imm_int(b, binding_size), offset_in_binding);

   nir_def_rewrite_uses(&intrin->def, addr);

   return true;
}

static bool
lower_ssbo_resource_reindex(nir_builder *b, nir_intrinsic_instr *intrin,
                            const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer &&
       desc_type != nir_descriptor_type_acceleration_structure)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *addr = intrin->src[0].ssa;
   nir_def *index = intrin->src[1].ssa;

   if (desc_type == nir_descriptor_type_acceleration_structure) {
      nir_def *stride = nir_ishl_imm(b, nir_ushr_imm(b, addr, 56), 3);
      nir_def *tag = nir_iand_imm(b, addr, ~BITFIELD64_MASK(56));
      nir_def *base = nir_iand_imm(b, addr, BITFIELD64_MASK(56));
      nir_def *offset = nir_imul(b, nir_u2u64(b, index), stride);
      addr = nir_ior(b, tag, nir_iadd(b, base, offset));
      nir_def_rewrite_uses(&intrin->def, addr);
      return true;
   }

   nir_def *addr_high32 = nir_channel(b, addr, 1);
   nir_def *stride = nir_ishl_imm(b, nir_ushr_imm(b, addr_high32, 24), 4);
   nir_def *offset = nir_imul(b, index, stride);

   addr = nir_build_addr_iadd(b, addr, ctx->ssbo_addr_format, nir_var_mem_ssbo,
                              offset);
   nir_def_rewrite_uses(&intrin->def, addr);

   return true;
}

static bool
lower_load_ssbo_descriptor(nir_builder *b, nir_intrinsic_instr *intrin,
                           const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer &&
       desc_type != nir_descriptor_type_acceleration_structure)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *addr = intrin->src[0].ssa;

   if (desc_type == nir_descriptor_type_acceleration_structure) {
      nir_def *base = nir_iand_imm(b, addr, BITFIELD64_MASK(56));
      nir_def *desc = nir_load_global_constant(
         b, 1, 64, base, .align_mul = 8, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE);
      nir_def_rewrite_uses(&intrin->def, desc);
      return true;
   }

   nir_def *desc;
   switch (ctx->ssbo_addr_format) {
   case nir_address_format_64bit_global_32bit_offset: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *offset = nir_channel(b, addr, 3);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_offset(b, 4, 32, base, offset,
                                             .align_mul = 16, .align_offset = 0,
                                             .access = ACCESS_CAN_SPECULATE);
      break;
   }

   case nir_address_format_64bit_bounded_global: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *size = nir_channel(b, addr, 2);
      nir_def *offset = nir_channel(b, addr, 3);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_bounded(
         b, 4, 32, base, offset, size, .align_mul = 16, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE);
      break;
   }

   default:
      UNREACHABLE("Unknown address mode");
   }

   /* struct hk_buffer_address::zero is always zero. */
   desc = nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);

   nir_def_rewrite_uses(&intrin->def, desc);

   return true;
}

static bool
lower_ssbo_descriptor(nir_builder *b, nir_intrinsic_instr *intr, void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index:
      return lower_ssbo_resource_index(b, intr, ctx);
   case nir_intrinsic_vulkan_resource_reindex:
      return lower_ssbo_resource_reindex(b, intr, ctx);
   case nir_intrinsic_load_vulkan_descriptor:
      return lower_load_ssbo_descriptor(b, intr, ctx);
   default:
      return false;
   }
}

bool
hk_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool root_uniform, bool native_workgroup_counts)
{
   struct lower_descriptors_ctx ctx = {
      .root_uniform = root_uniform,
      .native_workgroup_counts = native_workgroup_counts,
      .clamp_desc_array_bounds =
         rs->storage_buffers !=
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||

         rs->uniform_buffers !=
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||

         rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,

      .ssbo_addr_format = hk_buffer_addr_format(rs->storage_buffers),
      .ubo_addr_format = hk_buffer_addr_format(rs->uniform_buffers),
   };

   assert(set_layout_count <= HK_MAX_SETS);
   for (uint32_t s = 0; s < set_layout_count; s++) {
      if (set_layouts[s] != NULL)
         ctx.set_layouts[s] = vk_to_hk_descriptor_set_layout(set_layouts[s]);
   }

   /* First lower everything but complex SSBOs, then lower complex SSBOs.
    *
    * TODO: See if we can unify this, not sure if the fast path matters on
    * Apple. This is inherited from NVK.
    */
   bool pass_lower_descriptors = nir_shader_instructions_pass(
      nir, try_lower_descriptors_instr, nir_metadata_control_flow, &ctx);

   bool pass_lower_ssbo = nir_shader_intrinsics_pass(
      nir, lower_ssbo_descriptor, nir_metadata_control_flow, &ctx);

   return pass_lower_descriptors || pass_lower_ssbo;
}
