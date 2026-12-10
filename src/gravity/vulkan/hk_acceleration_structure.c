/*
 * Copyright 2026 Gravity Linux contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * VK_KHR_acceleration_structure for G17 (M5): the common Vulkan BVH
 * framework builds the binary IR (LBVH/PLOC/HPLOC, triangle pairing), and
 * the libagx kernels in rt.cl encode it into the hardware 8-wide format
 * (agx_rt.h).
 */

#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_query_pool.h"

#include "agx_rt.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"

#include "bvh/vk_bvh_defines.h"
#include "vk_acceleration_structure.h"
#include "vk_common_entrypoints.h"

/* The libagx encoder mirrors the common Vulkan BVH IR; keep them in sync. */
static_assert(sizeof(struct agx_ir_box_node) == sizeof(struct vk_ir_box_node), "IR");
static_assert(offsetof(struct agx_ir_box_node, bvh_offset) == offsetof(struct vk_ir_box_node, bvh_offset), "IR");
static_assert(sizeof(struct agx_ir_triangle_node) == sizeof(struct vk_ir_triangle_node), "IR");
static_assert(offsetof(struct agx_ir_triangle_node, triangle_id) == offsetof(struct vk_ir_triangle_node, triangle_id), "IR");
static_assert(offsetof(struct agx_ir_triangle_node, geometry_id_and_flags) == offsetof(struct vk_ir_triangle_node, geometry_id_and_flags), "IR");
static_assert(sizeof(struct agx_ir_triangle_quad) == sizeof(struct vk_ir_triangle_node_quad), "IR");
static_assert(sizeof(struct agx_ir_aabb_node) == sizeof(struct vk_ir_aabb_node), "IR");
static_assert(offsetof(struct agx_ir_aabb_node, primitive_id) == offsetof(struct vk_ir_aabb_node, primitive_id), "IR");
static_assert(sizeof(struct agx_ir_instance_node) == sizeof(struct vk_ir_instance_node), "IR");
static_assert(offsetof(struct agx_ir_instance_node, base_ptr) == offsetof(struct vk_ir_instance_node, base_ptr), "IR");
static_assert(offsetof(struct agx_ir_instance_node, otw) == offsetof(struct vk_ir_instance_node, otw_matrix), "IR");
static_assert(offsetof(struct agx_ir_instance_node, instance_id) == offsetof(struct vk_ir_instance_node, instance_id), "IR");
static_assert(AGX_IR_HEADER_ACTIVE_LEAVES == offsetof(struct vk_ir_header, active_leaf_count), "IR");
static_assert(AGX_IR_HEADER_INTERNAL_COUNT == offsetof(struct vk_ir_header, ir_internal_node_count), "IR");
static_assert(AGX_IR_HEADER_DST_NODE == offsetof(struct vk_ir_header, dst_node_offset), "IR");
static_assert(AGX_IR_UNKNOWN_OFFSET == VK_UNKNOWN_BVH_OFFSET, "IR");
static_assert(AGX_IR_NULL_OFFSET == VK_NULL_BVH_OFFSET, "IR");
static_assert(AGX_RT_SERIAL_HEADER == sizeof(struct vk_accel_struct_serialization_header), "serial");
static_assert(AGX_RT_HEADER_OFFSET + offsetof(struct agx_rt_header, root_min) == 0x50, "bounds");

#define HK_RT_BOUNDS_OFFSET (AGX_RT_HEADER_OFFSET + offsetof(struct agx_rt_header, root_min))

static enum agx_rt_kind
hk_rt_kind(VkGeometryTypeKHR type)
{
   switch (type) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
      return AGX_RT_TRIANGLES;
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      return AGX_RT_AABBS;
   default:
      return AGX_RT_INSTANCES;
   }
}

struct hk_rt_layout {
   uint32_t xform_table, index_table;
   uint32_t first_block; /* 64 B units */
   uint64_t size;
};

/* Worst case: every IR internal node becomes a B node, every leaf is alone
 * in its block (one A node per quad, 64 B padding per box block).
 */
static void
hk_rt_get_layout(VkGeometryTypeKHR type, uint32_t leaves,
                 struct hk_rt_layout *l)
{
   uint64_t n = MAX2(leaves, 1);
   l->xform_table = AGX_RT_TABLES_OFFSET;
   l->index_table = AGX_RT_TABLES_OFFSET;

   switch (hk_rt_kind(type)) {
   case AGX_RT_TRIANGLES:
      l->first_block = AGX_RT_TABLES_OFFSET / 64;
      l->size = AGX_RT_TABLES_OFFSET + n * (64 + 64 + AGX_RT_QUAD_SIZE);
      break;
   case AGX_RT_AABBS:
      l->first_block = AGX_RT_TABLES_OFFSET / 64;
      l->size = AGX_RT_TABLES_OFFSET + n * (64 + 64 + AGX_RT_BOX_SIZE);
      break;
   default:
      l->index_table = l->xform_table + leaves * AGX_RT_XFORM_SIZE;
      l->first_block =
         DIV_ROUND_UP(l->index_table + leaves * AGX_RT_INDEX_SIZE, 64);
      l->size = (uint64_t)l->first_block * 64 + n * (64 + AGX_RT_INST_SIZE);
      break;
   }
   /* Apple10 (G17G) hardware RT traversal requires 1024-byte aligned AS VAs
    * (agx_rt_instance.blas_va low 10 bits must be zero). Aligning reported AS
    * sizes to 1024 bytes ensures packed multi-AS buffers hit the fast HW path. */
   l->size = ALIGN_POT(l->size, 1024);
}

static VkDeviceSize
hk_rt_get_as_size(VkDevice device,
                  const struct vk_acceleration_structure_build_state *state)
{
   struct hk_rt_layout l;
   hk_rt_get_layout(vk_get_as_geometry_type(state->build_info),
                    state->leaf_node_count, &l);
   return l.size;
}

static VkDeviceSize
hk_rt_get_encode_scratch_size(VkDevice device,
                              const struct vk_acceleration_structure_build_state *state)
{
   return (4 + 2 * (uint64_t)MAX2(state->internal_node_count, 1)) *
          sizeof(uint32_t);
}

static void
hk_rt_get_build_config(VkDevice device,
                       struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_device, dev, device);

   /* Pairing triangles into quads improves traversal throughput and density. */
   state->config.late_pair_compression =
      vk_get_as_geometry_type(state->build_info) ==
      VK_GEOMETRY_TYPE_TRIANGLES_KHR;

   /* PLOC dispatches 1024-thread (32-warp) persistent workgroups that spin
    * across workgroups in fetch_task().  On Apple9 (G16G), even a 32 KiB
    * threadgroup memory reservation admits 2 workgroups/core (64 warps),
    * exceeding the core's dynamic register pool at peak GPR usage and
    * deadlocking.  Use the lock-free LBVH builder on Apple9.
    */
   if (dev->dev.params.gpu_generation == 16 &&
       state->config.internal_type == VK_INTERNAL_BUILD_TYPE_PLOC)
      state->config.internal_type = VK_INTERNAL_BUILD_TYPE_LBVH;
}

static void
hk_rt_cdm_barrier(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = cmd->current_cs.cs;
   if (cs && hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH))
      hk_cdm_cache_flush(hk_cmd_buffer_device(cmd), cs);
}

static void
hk_rt_encode(VkCommandBuffer commandBuffer, struct vk_device *vk_device,
             struct vk_meta_device *meta,
             const struct vk_acceleration_structure_build_args *args,
             struct vk_acceleration_structure_build_state *states,
             uint32_t build_count, bool flushed_compute)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   /* Pass 1: Zero TLAS tables and multi-node work queues in one batch. */
   bool need_pre_barrier = false;
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *st = &states[i];
      VkGeometryTypeKHR type = vk_get_as_geometry_type(st->build_info);
      if (hk_rt_kind(type) == AGX_RT_INSTANCES && st->leaf_node_count) {
         VK_FROM_HANDLE(vk_acceleration_structure, dst,
                        st->build_info->dstAccelerationStructure);
         struct hk_rt_layout l;
         hk_rt_get_layout(type, st->leaf_node_count, &l);
         uint32_t bytes = l.first_block * 64 - AGX_RT_TABLES_OFFSET;
         libagx_fill(cmd, agx_1d(bytes / 4), AGX_BARRIER_NONE,
                     vk_acceleration_structure_get_va(dst) + AGX_RT_TABLES_OFFSET,
                     0);
         need_pre_barrier = true;
      }
      if (st->internal_node_count > 1) {
         uint64_t scratch = st->build_info->scratchData.deviceAddress;
         uint64_t work_queue = scratch + st->scratch.sort_buffer_offset[0];
         uint32_t queue_dwords = 4 + 2 * st->internal_node_count;
         libagx_fill(cmd, agx_1d(queue_dwords), AGX_BARRIER_NONE, work_queue, 0);
         need_pre_barrier = true;
      }
   }
   if (need_pre_barrier)
      hk_rt_cdm_barrier(cmd);

   /* Pass 2: Encode all independent BVHs without per-build cache flushes. */
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *st = &states[i];
      VK_FROM_HANDLE(vk_acceleration_structure, dst,
                     st->build_info->dstAccelerationStructure);
      VkGeometryTypeKHR type = vk_get_as_geometry_type(st->build_info);
      uint64_t scratch = st->build_info->scratchData.deviceAddress;
      struct hk_rt_layout l;
      hk_rt_get_layout(type, st->leaf_node_count, &l);

      struct agx_rt_encode_args ea = {
         .ir = scratch + st->scratch.ir_offset,
         .ir_header = scratch + st->scratch.header_offset,
         .out = vk_acceleration_structure_get_va(dst),
         .work_queue = scratch + st->scratch.sort_buffer_offset[0],
         .internal_offset =
            st->scratch.internal_node_offset - st->scratch.ir_offset,
         .leaf_count = st->leaf_node_count,
         .kind = hk_rt_kind(type),
         .ir_leaf_size = vk_ir_node_size(type, st->config.build_flags),
         .has_quads = !!(st->config.build_flags & VK_BUILD_FLAG_HAS_QUADS),
         .first_block = l.first_block,
         .xform_table = l.xform_table,
         .index_table = l.index_table,
      };

      /* Persistent work-queue workers constrained to a single 64-thread
       * workgroup so all workers are co-resident and cannot starve gid 0
       * under multi-process GPU contention.
       */
      uint32_t workers = MIN2(MAX2(st->internal_node_count, 1), 64);
      libagx_rt_encode(cmd, agx_1d(workers), AGX_BARRIER_NONE,
                       hk_pool_upload(cmd, &ea, sizeof(ea), 16));
   }
   if (build_count)
      hk_rt_cdm_barrier(cmd);

   /* Pass 3: Finalize headers for all encoded BVHs in one batch. */
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *st = &states[i];
      VK_FROM_HANDLE(vk_acceleration_structure, dst,
                     st->build_info->dstAccelerationStructure);
      VkGeometryTypeKHR type = vk_get_as_geometry_type(st->build_info);
      uint64_t scratch = st->build_info->scratchData.deviceAddress;
      struct hk_rt_layout l;
      hk_rt_get_layout(type, st->leaf_node_count, &l);

      struct agx_rt_header_args ha = {
         .ir_header = scratch + st->scratch.header_offset,
         .out = vk_acceleration_structure_get_va(dst),
         .self_va = vk_acceleration_structure_get_va(dst),
         .kind = hk_rt_kind(type),
         .first_block = l.first_block,
         .leaf_count = st->leaf_node_count,
         .xform_table = l.xform_table,
         .index_table = l.index_table,
      };
      libagx_rt_header(cmd, agx_1d(1), AGX_BARRIER_NONE,
                       hk_pool_upload(cmd, &ha, sizeof(ha), 16));
   }
   if (build_count)
      hk_rt_cdm_barrier(cmd);
}

static const struct vk_acceleration_structure_build_ops hk_as_build_ops = {
   .get_build_config = hk_rt_get_build_config,
   .get_as_size = hk_rt_get_as_size,
   .get_encode_scratch_size = hk_rt_get_encode_scratch_size,
   .encode = hk_rt_encode,
};

/* ---- vk_device hooks used by the common build ------------------------ */

static void
hk_rt_write_buffer_cp(VkCommandBuffer commandBuffer, VkDeviceAddress addr,
                      void *data, uint32_t size)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   assert(size % 4 == 0);
   if (!size)
      return;
   uint64_t src = hk_pool_upload(cmd, data, size, 16);
   libagx_copy_uint(cmd, agx_1d(size / 4), AGX_BARRIER_NONE, addr, src);
}

static void
hk_rt_flush_buffer_write_cp(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_rt_cdm_barrier(cmd);
}

static void
hk_rt_fill_buffer_addr(VkCommandBuffer commandBuffer, VkDeviceAddress addr,
                       VkDeviceSize size, uint32_t data)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   assert(size % 4 == 0);
   if (size)
      libagx_fill(cmd, agx_1d(size / 4), AGX_BARRIER_NONE, addr, data);
}

VkResult
hk_device_init_rt(struct hk_device *dev)
{
   dev->vk.as_build_ops = &hk_as_build_ops;
   dev->vk.write_buffer_cp = hk_rt_write_buffer_cp;
   dev->vk.flush_buffer_write_cp = hk_rt_flush_buffer_write_cp;
   dev->vk.cmd_dispatch_unaligned = hk_cmd_dispatch_unaligned;
   dev->vk.cmd_fill_buffer_addr = hk_rt_fill_buffer_addr;
   simple_mtx_init(&dev->rt_stack_lock, mtx_plain);
   dev->rt_stack_bo = NULL;
   dev->rt_shader_id = 0;
   return hk_rt_hw_init(dev);
}

void
hk_device_finish_rt(struct hk_device *dev)
{
   hk_rt_hw_finish(dev);
   if (dev->rt_stack_bo) {
      agx_bo_unreference(&dev->dev, dev->rt_stack_bo);
      dev->rt_stack_bo = NULL;
   }
   simple_mtx_destroy(&dev->rt_stack_lock);
}

/* ---- state save around the common build (vk_meta compute pipelines) --- */

struct hk_rt_save {
   struct hk_api_shader *cs;
   uint8_t push[HK_MAX_PUSH_SIZE];
};

static void
hk_rt_begin(struct hk_cmd_buffer *cmd, struct hk_rt_save *save)
{
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   save->cs = cmd->state.cs.shader;
   static_assert(sizeof(save->push) == sizeof(desc->root.push), "push");
   memcpy(save->push, desc->root.push, sizeof(save->push));
   cmd->in_meta = true;
}

static void
hk_rt_end(struct hk_cmd_buffer *cmd, struct hk_rt_save *save)
{
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   hk_cmd_bind_compute_shader(cmd, save->cs);
   memcpy(desc->root.push, save->push, sizeof(save->push));
   desc->root_dirty = true;
   cmd->in_meta = false;
}

static struct vk_acceleration_structure_build_args
hk_rt_build_args(void)
{
   return (struct vk_acceleration_structure_build_args){
      .subgroup_size = 32,
      .bvh_bounds_offset = HK_RT_BOUNDS_OFFSET,
      .root_flags_offset =
         AGX_RT_HEADER_OFFSET + offsetof(struct agx_rt_header, root_flags),
      .morton_sort_workgroup_size = 512,
      .morton_sort_kvs_per_thread = 2,
      .propagate_cull_flags = false,
      .emit_markers = false,
      .has_update = false,
   };
}

/* ---- entry points ------------------------------------------------------ */

VKAPI_ATTR void VKAPI_CALL
hk_GetAccelerationStructureBuildSizesKHR(
   VkDevice _device, VkAccelerationStructureBuildTypeKHR buildType,
   const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
   const uint32_t *pMaxPrimitiveCounts,
   VkAccelerationStructureBuildSizesInfoKHR *pSizeInfo)
{
   struct vk_acceleration_structure_build_args args = hk_rt_build_args();
   vk_get_as_build_sizes(_device, buildType, pBuildInfo, pMaxPrimitiveCounts,
                         pSizeInfo, &args);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBuildAccelerationStructuresKHR(
   VkCommandBuffer commandBuffer, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct vk_acceleration_structure_build_args args = hk_rt_build_args();

   struct hk_rt_save save;
   hk_rt_begin(cmd, &save);
   vk_cmd_build_acceleration_structures(commandBuffer, &dev->vk, &dev->meta,
                                        infoCount, pInfos, ppBuildRangeInfos,
                                        &args);
   hk_rt_end(cmd, &save);
}

static void
hk_rt_copy(struct hk_cmd_buffer *cmd, uint64_t src, uint64_t dst,
           enum agx_rt_copy_mode mode, uint64_t max_bytes,
           uint32_t max_instances)
{
   struct hk_physical_device *pdev =
      hk_device_physical(hk_cmd_buffer_device(cmd));
   struct agx_rt_copy_args a = {.src = src, .dst = dst, .mode = mode};
   memcpy(a.driver_uuid, pdev->vk.properties.driverUUID, VK_UUID_SIZE);
   memcpy(a.compat_uuid, pdev->vk.properties.pipelineCacheUUID, VK_UUID_SIZE);
   uint64_t args = hk_pool_upload(cmd, &a, sizeof(a), 16);

   /* The real size is in the source header; the grid covers the bound. */
   uint32_t qwords = MAX2((uint32_t)DIV_ROUND_UP(max_bytes, 8), 1u);
   libagx_rt_copy(cmd, agx_1d(qwords), AGX_BARRIER_NONE, args);
   hk_rt_cdm_barrier(cmd);
   libagx_rt_copy_fixup(cmd, agx_1d(MAX2(max_instances, 1u)), AGX_BARRIER_NONE,
                        args);
   hk_rt_cdm_barrier(cmd);
}

static uint32_t
hk_rt_max_instances(uint64_t bytes)
{
   return bytes / (AGX_RT_XFORM_SIZE + AGX_RT_INDEX_SIZE);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyAccelerationStructureKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, pInfo->src);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, pInfo->dst);
   uint64_t bytes = MIN2(src->size, dst->size);
   hk_rt_copy(cmd, vk_acceleration_structure_get_va(src),
              vk_acceleration_structure_get_va(dst), AGX_RT_COPY_CLONE, bytes,
              hk_rt_max_instances(bytes));
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyAccelerationStructureToMemoryKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyAccelerationStructureToMemoryInfoKHR *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, pInfo->src);
   hk_rt_copy(cmd, vk_acceleration_structure_get_va(src),
              pInfo->dst.deviceAddress, AGX_RT_COPY_SERIALIZE, src->size,
              hk_rt_max_instances(src->size));
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyMemoryToAccelerationStructureKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyMemoryToAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, pInfo->dst);
   hk_rt_copy(cmd, pInfo->src.deviceAddress,
              vk_acceleration_structure_get_va(dst), AGX_RT_COPY_DESERIALIZE,
              dst->size, hk_rt_max_instances(dst->size));
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdWriteAccelerationStructuresPropertiesKHR(
   VkCommandBuffer commandBuffer, uint32_t accelerationStructureCount,
   const VkAccelerationStructureKHR *pAccelerationStructures,
   VkQueryType queryType, VkQueryPool queryPool, uint32_t firstQuery)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   enum agx_rt_query_kind kind;
   switch (queryType) {
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR:
      kind = AGX_RT_QUERY_COMPACTED_SIZE;
      break;
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR:
      kind = AGX_RT_QUERY_SERIALIZATION_SIZE;
      break;
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR:
      kind = AGX_RT_QUERY_SERIALIZATION_BLAS_PTRS;
      break;
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR:
      kind = AGX_RT_QUERY_SIZE;
      break;
   default:
      UNREACHABLE("Unsupported acceleration structure query type");
   }

   for (uint32_t i = 0; i < accelerationStructureCount; i++) {
      VK_FROM_HANDLE(vk_acceleration_structure, as, pAccelerationStructures[i]);
      uint64_t report, avail;
      hk_query_pool_get_addrs(pool, firstQuery + i, &report, &avail);
      struct agx_rt_query_args qa = {
         .as = vk_acceleration_structure_get_va(as),
         .report = report,
         .avail = avail,
         .kind = kind,
      };
      libagx_rt_query(cmd, agx_1d(1), AGX_BARRIER_ALL,
                      hk_pool_upload(cmd, &qa, sizeof(qa), 16));
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDeviceAccelerationStructureCompatibilityKHR(
   VkDevice _device, const VkAccelerationStructureVersionInfoKHR *pVersionInfo,
   VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   bool compat =
      !memcmp(pVersionInfo->pVersionData, pdev->vk.properties.driverUUID,
              VK_UUID_SIZE) &&
      !memcmp(pVersionInfo->pVersionData + VK_UUID_SIZE,
              pdev->vk.properties.pipelineCacheUUID, VK_UUID_SIZE);
   *pCompatibility = compat
                        ? VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR
                        : VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
}
