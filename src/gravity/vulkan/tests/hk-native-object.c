/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 *
 * Host validation of Phase 2 native hardware OBJECT -> MESH with <= 16 KiB
 * task payload, multi-parent VDM encoding, pipeline compilation + cache
 * serialization roundtrip, draw-time routing/isolation, and clean fallback to
 * Phase 1 Task Bridge / Emulation.
 */
#include "../hk_buffer.h"
#include "../hk_cmd_apple9.c"
#include "../hk_entrypoints.h"
#include "../hk_shader_priv.h"
#include "compiler/nir/nir_builder.h"
#include "libagx_shaders.h"
#include "util/blob.h"

#define CHECK(c)                                                               \
   do {                                                                        \
      if (!(c)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #c);               \
         abort();                                                              \
      }                                                                        \
   } while (0)
#include "hk-test-usc.h"

static bool
build_mesh_command_ex(void *out, size_t capacity,
                      const struct agx_apple9_render_pipeline *p,
                      const uint32_t state[AGX_APPLE9_MESH_STATE_WORDS],
                      const uint32_t groups[3],
                      const uint32_t object_local_size[3], bool enable,
                      bool multi_parent)
{
   size_t bytes = 0;
   return hk_apple9_mesh_command_build_delta_ex(
             out, capacity, p, state, groups, object_local_size, enable,
             multi_parent, NULL, NULL, &bytes) &&
          bytes == HK_APPLE9_MESH_COMMAND_BYTES;
}

static bool
build_mesh_command_indirect(void *out, size_t capacity,
                            const struct agx_apple9_render_pipeline *p,
                            const uint32_t state[AGX_APPLE9_MESH_STATE_WORDS],
                            uint64_t indirect_addr,
                            const uint32_t object_local_size[3], bool enable)
{
   size_t bytes = 0;
   return hk_apple9_mesh_command_build_indirect_delta(
             out, capacity, p, state, indirect_addr, object_local_size, enable,
             NULL, NULL, &bytes) &&
          bytes == HK_APPLE9_MESH_INDIRECT_COMMAND_BYTES;
}

static unsigned allocations, live_bos, vk_allocs, fail_vk_alloc_at;

static void *
test_vk_alloc(void *user, size_t size, size_t align,
              VkSystemAllocationScope scope)
{
   (void)user;
   (void)scope;
   ++vk_allocs;
   if (fail_vk_alloc_at && vk_allocs == fail_vk_alloc_at)
      return NULL;
   void *p = NULL;
   if (align < sizeof(void *))
      align = sizeof(void *);
   return posix_memalign(&p, align, MAX2(size, 1)) == 0 ? p : NULL;
}

static void *
test_vk_realloc(void *user, void *orig, size_t size, size_t align,
                VkSystemAllocationScope scope)
{
   (void)user;
   (void)align;
   (void)scope;
   ++vk_allocs;
   if (fail_vk_alloc_at && vk_allocs == fail_vk_alloc_at)
      return NULL;
   return realloc(orig, MAX2(size, 1));
}

static void
test_vk_free(void *user, void *ptr)
{
   (void)user;
   free(ptr);
}

static const VkAllocationCallbacks test_alloc_cb = {
   .pfnAllocation = test_vk_alloc,
   .pfnReallocation = test_vk_realloc,
   .pfnFree = test_vk_free,
};

struct agx_bo *__wrap_agx_bo_create(struct agx_device *, size_t, unsigned,
                                    enum agx_bo_flags, const char *);
void __wrap_agx_bo_reference(struct agx_bo *);
void __wrap_agx_bo_unreference(struct agx_device *, struct agx_bo *);
VkResult __wrap___vk_errorf(const void *, VkResult, const char *, int,
                            const char *, ...);
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *, struct agx_grid,
                                enum agx_barrier, enum libagx_program, void *,
                                size_t);

static unsigned indirect_helper_calls;
static struct libagx_mesh_indirect_native_args indirect_helper_args[4];

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t size)
{
   if (idx == LIBAGX_MESH_INDIRECT_NATIVE) {
      CHECK(grid.count[0] == 1 && grid.count[1] == 1 && grid.count[2] == 1);
      CHECK(barrier == (AGX_BARRIER_ALL | AGX_PREGFX));
      CHECK(size == sizeof(struct libagx_mesh_indirect_native_args));
      CHECK(indirect_helper_calls < ARRAY_SIZE(indirect_helper_args));
      indirect_helper_args[indirect_helper_calls++] =
         *(const struct libagx_mesh_indirect_native_args *)data;
   }
   struct hk_cs **target =
      (barrier & AGX_PREGFX) ? &cmd->current_cs.pre_gfx : &cmd->current_cs.cs;
   CHECK(hk_cmd_buffer_get_cs_general(cmd, target, true, HK_SYNC_ALL) != NULL);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   ++allocations;
   struct agx_bo *bo = calloc(1, sizeof(*bo));
   CHECK(bo);
   bo->va = calloc(1, sizeof(*bo->va));
   bo->_map = calloc(1, size);
   CHECK(bo->va && bo->_map);
   bo->dev = dev;
   bo->size = size;
   bo->refcnt = 1;
   bo->va->addr = dev->shader_base + allocations * 0x100000ull;
   ++live_bos;
   return bo;
}

void
__wrap_agx_bo_reference(struct agx_bo *bo)
{
   if (bo)
      ++bo->refcnt;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   if (!bo)
      return;
   CHECK(bo->refcnt > 0);
   if (--bo->refcnt)
      return;
   CHECK(live_bos > 0);
   --live_bos;
   free(bo->_map);
   free(bo->va);
   free(bo);
}

VkResult
__wrap___vk_errorf(const void *obj, VkResult error, const char *file, int line,
                   const char *format, ...)
{
   return error;
}

static void
enable_native_mesh_kernel(struct hk_device *dev)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   dev->dev.vm_id = 1;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_NATIVE_MESH;
   if (pdev)
      pdev->dev.params.features |= DRM_ASAHI_FEATURE_NATIVE_MESH;
}

static void
disable_native_mesh_kernel(struct hk_device *dev)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   dev->dev.vm_id = 1;
   dev->dev.params.features &= ~DRM_ASAHI_FEATURE_NATIVE_MESH;
   if (pdev)
      pdev->dev.params.features &= ~DRM_ASAHI_FEATURE_NATIVE_MESH;
}

static nir_shader *
make_task_nir(unsigned wx, unsigned payload_B, unsigned shared_B,
              unsigned child_x, bool dynamic_count)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &apple9_nir_options, "test_native_object_task");
   b.shader->info.workgroup_size[0] = wx;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.task_payload_size = payload_B;
   b.shader->info.shared_size = shared_B;

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *val = nir_iadd(&b, lid, nir_channel(&b, nir_load_workgroup_id(&b), 0));
   if (shared_B >= 4) {
      nir_def *off = nir_imul_imm(&b, nir_iand_imm(&b, lid, (shared_B / 4) - 1), 4);
      nir_store_shared(&b, val, off, .write_mask = 1, .align_mul = 4);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      val = nir_iadd(&b, val, nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                              .align_mul = 4));
   }
   if (payload_B >= 4) {
      nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
      nir_store_task_payload(&b, val, nir_imm_int(&b, 0),
                             .write_mask = 1, .align_mul = 4);
      if (payload_B >= 8) {
         nir_store_task_payload(&b, val, nir_imm_int(&b, payload_B - 4),
                                .write_mask = 1, .align_mul = 4);
      }
      nir_pop_if(&b, NULL);
   }
   nir_def *gx = dynamic_count
                    ? nir_iadd_imm(&b, nir_channel(&b, nir_load_workgroup_id(&b), 0), 1)
                    : nir_imm_int(&b, child_x);
   nir_launch_mesh_workgroups(&b, nir_vec3(&b, gx, nir_imm_int(&b, 1),
                                           nir_imm_int(&b, 1)));
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
make_mesh_nir(unsigned payload_B, bool read_num_workgroups)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &apple9_nir_options, "test_native_object_mesh");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.task_payload_size = payload_B;
   b.shader->info.mesh.max_vertices_out = 3;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

   nir_def *v = nir_imm_int(&b, 1);
   if (payload_B >= 4) {
      v = nir_load_task_payload(&b, 1, 32, nir_imm_int(&b, payload_B - 4),
                                .align_mul = 4);
   }
   if (read_num_workgroups) {
      v = nir_iadd(&b, v, nir_channel(&b, nir_load_num_workgroups(&b), 0));
   }
   nir_def *xf = nir_u2f32(&b, v);
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3),
                                      nir_imm_int(&b, 1), nir_imm_int(&b, 0));
   for (unsigned i = 0; i < 3; ++i) {
      nir_store_per_vertex_output(
         &b,
         nir_vec4(&b, xf, nir_imm_float(&b, i == 2 ? 0.5f : -0.5f),
                  nir_imm_float(&b, 0.5f), nir_imm_float(&b, 1.0f)),
         nir_imm_int(&b, i), nir_imm_int(&b, 0),
         .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   }
   nir_store_per_primitive_output(
      &b, nir_imm_ivec3(&b, 0, 1, 2), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .write_mask = 7, .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                       .num_slots = 1});
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
make_fs_nir(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &apple9_nir_options, "test_native_object_fs");
   nir_store_output(&b, nir_imm_vec4(&b, 0.2f, 0.4f, 0.6f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 15,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0,
                                     .num_slots = 1});
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static struct hk_api_shader *
roundtrip_shader(struct hk_device *dev, struct hk_api_shader *src)
{
   struct blob blob;
   blob_init(&blob);
   CHECK(src->vk.ops->serialize(&dev->vk, &src->vk, &blob));
   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *copy_vk = NULL;
   CHECK(hk_device_shader_ops.deserialize(&dev->vk, &reader, 0, NULL,
                                          &copy_vk) == VK_SUCCESS);
   CHECK(!reader.overrun && reader.current == reader.end);
   blob_finish(&blob);
   return container_of(copy_vk, struct hk_api_shader, vk);
}

static void
check_shader_and_vdm_contract(void)
{
   /* Verify HK_APPLE9_NATIVE_OBJECT launch params and validation for T16, T32,
    * serialized T64/T128, shared memory, and 16 KiB task payload. */
   const struct {
      unsigned wx, phys, payload_B, shared_B;
   } cases[] = {
      {1, 16, 0, 0},
      {16, 16, 256, 256},
      {32, 32, 16384, 1024},
      {64, 32, 256, 4096},
      {128, 32, 0, 16384},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_shader *nir = make_task_nir(cases[i].wx, cases[i].payload_B,
                                      cases[i].shared_B, 2, false);
      struct agx_apple9_mesh_key key = AGX_APPLE9_MESH_KEY;
      key.physical_threads = cases[i].phys;
      struct agx_apple9_native_object_options opts = {
         .payload_stride_B = ALIGN_POT(cases[i].payload_B, 16),
         .write_child_grid = cases[i].payload_B > 0,
      };
      struct agx_shader_part part = {0};
      struct agx_apple9_mesh_body_info info = {0};
      const char *reason = NULL;
      CHECK(agx_compile_apple9_native_object(nir, true, &key, &opts, &part,
                                             &info, &reason));
      CHECK(hk_apple9_native_shader_valid(&part.info, &info,
                                          HK_APPLE9_NATIVE_OBJECT));
      struct agx_apple9_launch_parameters launch = {0};
      const uint64_t base = UINT64_C(0x1200000000), code = base + 0x20000;
      CHECK(hk_apple9_native_launch_parameters(&launch, &part.info, &info,
                                               HK_APPLE9_NATIVE_OBJECT,
                                               base, code));
      CHECK(launch.threadgroup_memory_bytes ==
            util_next_power_of_two(MAX2(128u, HK_APPLE9_NATIVE_GRID_ROOT +
                                                 info.local_allocation_B)));
      CHECK(launch.threadgroup_memory_bytes <= 32768);
      /* G1: spill & returned-atomic frames within uint16_t are admitted and
       * wired into frame_extent_a/b; > uint16_t, payload > 16 KiB, and shared
       * overflow are rejected. */
      struct agx_shader_info framed = part.info;
      framed.scratch_size = 128;
      framed.apple9_atomic_frame_size = 192;
      CHECK(hk_apple9_native_shader_valid(&framed, &info,
                                          HK_APPLE9_NATIVE_OBJECT));
      CHECK(hk_apple9_native_launch_parameters(&launch, &framed, &info,
                                               HK_APPLE9_NATIVE_OBJECT,
                                               base, code));
      CHECK(launch.frame_extent_a == 192 && launch.frame_extent_b == 128);
      struct agx_shader_info bad_code = part.info;
      bad_code.scratch_size = UINT16_MAX + 1u;
      CHECK(!hk_apple9_native_shader_valid(&bad_code, &info,
                                           HK_APPLE9_NATIVE_OBJECT));
      struct agx_apple9_mesh_body_info bad_info = info;
      bad_info.task_payload_size_B = AGX_APPLE9_MAX_TASK_PAYLOAD_BYTES + 4;
      CHECK(!hk_apple9_native_shader_valid(&part.info, &bad_info,
                                           HK_APPLE9_NATIVE_OBJECT));
      bad_info = info;
      bad_info.local_allocation_B = 32768 - HK_APPLE9_NATIVE_GRID_ROOT + 16;
      CHECK(!hk_apple9_native_shader_valid(&part.info, &bad_info,
                                           HK_APPLE9_NATIVE_OBJECT));
      free(part.binary);
      ralloc_free(nir);
   }

   /* Multi-parent VDM launch encoding vs strict Phase 1 single-parent gate. */
   uint32_t state[AGX_APPLE9_MESH_STATE_WORDS] = {0};
   state[0] = 0x40000d2c;
   struct agx_apple9_render_pipeline pipeline = {
      .ppp = 0x4000,
      .primitive = AGX_PRIMITIVE_TRIANGLES,
      .ppp_viewport_offset = 0x100,
      .ppp_viewport_words = 10,
   };
   const uint32_t g_multi[3] = {4, 3, 2};
   const uint32_t g_max[3] = {65535, 16, 1};
   const uint32_t g_obj_2m[3] = {2048, 2048, 1}; /* 2^22 = 4,194,304 parent WGs */
   const uint32_t g_over[3] = {65536, 1, 1};
   const uint32_t g_total_over[3] = {2048, 2049, 1}; /* > 2^22 */
   const uint32_t l16[3] = {16, 1, 1}, l32[3] = {32, 1, 1}, l64[3] = {64, 1, 1};
   uint32_t cmd_words[HK_APPLE9_MESH_COMMAND_BYTES / 4];
   uint32_t saved[HK_APPLE9_MESH_COMMAND_BYTES / 4];

   /* multi_parent=true accepts 3D multi-parent grids up to 2^22 with T16 and T32. */
   CHECK(build_mesh_command_ex(cmd_words, sizeof(cmd_words), &pipeline,
                                         state, g_multi, l16, true, true));
   CHECK(cmd_words[0] == 0x40000d2c && cmd_words[39] == 0xc0000000);
   CHECK(cmd_words[33] == 64 && cmd_words[34] == 3 && cmd_words[35] == 2);
   CHECK(cmd_words[36] == 16 && cmd_words[37] == 1 && cmd_words[38] == 1);

   CHECK(build_mesh_command_ex(cmd_words, sizeof(cmd_words), &pipeline,
                                         state, g_multi, l32, true, true));
   CHECK(cmd_words[33] == 128 && cmd_words[34] == 3 && cmd_words[35] == 2);
   CHECK(cmd_words[36] == 32 && cmd_words[37] == 1 && cmd_words[38] == 1);

   CHECK(build_mesh_command_ex(cmd_words, sizeof(cmd_words), &pipeline,
                                         state, g_max, l32, true, true));
   CHECK(cmd_words[33] == 65535u * 32u && cmd_words[34] == 16 &&
         cmd_words[35] == 1);

   CHECK(build_mesh_command_ex(cmd_words, sizeof(cmd_words), &pipeline,
                                         state, g_obj_2m, l32, true, true));
   CHECK(cmd_words[33] == 2048u * 32u && cmd_words[34] == 2048u &&
         cmd_words[35] == 1);

   /* G8: 6-word VDM indirect OBJECT+MESH packet (0x72000600, addr_hi, addr_lo,
    * tpx, tpy, tpz, 0xc0000000). */
   const uint64_t ind_va = UINT64_C(0x000001000001c5c0);
   uint32_t ind_words[HK_APPLE9_MESH_INDIRECT_COMMAND_BYTES / 4] = {0};
   CHECK(build_mesh_command_indirect(ind_words, sizeof(ind_words),
                                               &pipeline, state, ind_va, l32,
                                               true));
   CHECK(ind_words[0] == 0x40000d2c);
   CHECK(ind_words[32] == (0x72000000u | (AGX_PRIMITIVE_TRIANGLES << 8)));
   CHECK(ind_words[33] == (uint32_t)(ind_va >> 32));
   CHECK(ind_words[34] == (uint32_t)ind_va);
   CHECK(ind_words[35] == 32 && ind_words[36] == 1 && ind_words[37] == 1);
   CHECK(ind_words[38] == 0xc0000000u);
   CHECK(!build_mesh_command_indirect(ind_words, sizeof(ind_words),
                                                &pipeline, state, 0, l32, true));
   CHECK(!build_mesh_command_indirect(ind_words, sizeof(ind_words),
                                                &pipeline, state, ind_va + 2,
                                                l32, true));
   CHECK(!build_mesh_command_indirect(ind_words, sizeof(ind_words),
                                                &pipeline, state, ind_va, l64,
                                                true));
   CHECK(!build_mesh_command_indirect(ind_words, sizeof(ind_words),
                                                &pipeline, state, ind_va, l32,
                                                false));

   /* Delta build also accepts multi-parent + T32. */
   size_t delta_bytes = 0;
   uint8_t prev_ppp[256] = {0}, cur_ppp[256] = {0};
   CHECK(hk_apple9_mesh_command_build_delta_ex(
      cmd_words, sizeof(cmd_words), &pipeline, state, g_multi, l32, true, true,
      prev_ppp, cur_ppp, &delta_bytes));
   CHECK(delta_bytes >= 12 * 4 && delta_bytes <= HK_APPLE9_MESH_COMMAND_BYTES);

   /* Reject out-of-range grids / local sizes without mutating cmd_words. */
   memcpy(saved, cmd_words, sizeof(cmd_words));
   CHECK(!build_mesh_command_ex(cmd_words, sizeof(cmd_words), &pipeline,
                                          state, g_over, l32, true, true));
   CHECK(!memcmp(saved, cmd_words, sizeof(cmd_words)));
   CHECK(!build_mesh_command_ex(cmd_words, sizeof(cmd_words), &pipeline,
                                          state, g_total_over, l32, true, true));
   CHECK(!memcmp(saved, cmd_words, sizeof(cmd_words)));
   CHECK(!build_mesh_command_ex(cmd_words, sizeof(cmd_words), &pipeline,
                                          state, g_multi, l64, true, true));
   CHECK(!memcmp(saved, cmd_words, sizeof(cmd_words)));
   /* Phase 1 multi_parent=false strictly rejects groups > 1 and T32. */
   CHECK(!build_mesh_command_ex(cmd_words, sizeof(cmd_words), &pipeline,
                                          state, g_multi, l16, true, false));
   CHECK(!memcmp(saved, cmd_words, sizeof(cmd_words)));
   const uint32_t g1[3] = {1, 1, 1};
   CHECK(!build_mesh_command_ex(cmd_words, sizeof(cmd_words), &pipeline,
                                          state, g1, l32, true, false));
   CHECK(!memcmp(saved, cmd_words, sizeof(cmd_words)));
}

static void
compile_pair(struct hk_device *dev, unsigned wx, unsigned payload_B,
             unsigned shared_B, unsigned child_x, bool dynamic_count,
             bool mesh_reads_nwg, struct hk_api_shader **out_task,
             struct hk_api_shader **out_mesh, struct hk_api_shader **out_fs)
{
   struct vk_shader_compile_info infos[] = {
      {.stage = MESA_SHADER_TASK,
       .nir = make_task_nir(wx, payload_B, shared_B, child_x, dynamic_count),
       .robustness = &vk_robustness_disabled},
      {.stage = MESA_SHADER_MESH,
       .nir = make_mesh_nir(payload_B, mesh_reads_nwg),
       .robustness = &vk_robustness_disabled},
      {.stage = MESA_SHADER_FRAGMENT,
       .nir = make_fs_nir(),
       .robustness = &vk_robustness_disabled},
   };
   struct vk_shader *out[3] = {0};
   const struct vk_render_pass_state rp = {
      .color_attachment_count = 1,
      .color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM},
   };
   const struct vk_color_blend_state cb = {
      .attachment_count = 1,
      .color_write_enables = 1,
      .attachments = {{.write_mask = 15}},
   };
   const struct vk_graphics_pipeline_state state = {.rp = &rp, .cb = &cb};
   struct hk_apple9_graphics_key key;
   hk_apple9_graphics_key(&key, &state);
   VkResult res =
      hk_apple9_compile_graphics(dev, 3, infos, NULL, &key, NULL, NULL, out);
   CHECK(res == VK_SUCCESS);
   *out_task = container_of(out[0], struct hk_api_shader, vk);
   *out_mesh = container_of(out[1], struct hk_api_shader, vk);
   *out_fs = container_of(out[2], struct hk_api_shader, vk);
}

static void
destroy_pair(struct hk_device *dev, struct hk_api_shader *t,
             struct hk_api_shader *m, struct hk_api_shader *f)
{
   t->vk.ops->destroy(&dev->vk, &t->vk, NULL);
   m->vk.ops->destroy(&dev->vk, &m->vk, NULL);
   f->vk.ops->destroy(&dev->vk, &f->vk, NULL);
}

static void
check_vdm_recording(struct hk_device *dev, struct hk_api_shader *task,
                    struct hk_api_shader *mesh, struct hk_api_shader *fs,
                    const uint32_t groups[3], uint64_t payload_gpu,
                    unsigned expect_local, uint32_t expect_word9)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(cmd);
   cmd->vk.base.device = &dev->vk;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   uint8_t *pool = calloc(3, HK_CMD_BO_SIZE);
   CHECK(pool);
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base =
      dev->dev.shader_base + 0x10000000ull;
   cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].map = pool + HK_CMD_BO_SIZE;
   cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].base =
      AGX_APPLE9_RENDER_CONTEXT_BASE + 0x1000000ull;
   cmd->uploader[HK_CMD_POOL_USC].chunks[0].map = pool + 2 * HK_CMD_BO_SIZE;
   cmd->uploader[HK_CMD_POOL_USC].chunks[0].base =
      dev->dev.shader_base + 0x30000000ull;

   cmd->state.gfx.shaders[MESA_SHADER_TASK] = task;
   cmd->state.gfx.shaders[MESA_SHADER_MESH] = mesh;
   cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs;
   cmd->state.gfx.render.layer_count = 1;
   cmd->vk.dynamic_graphics_state.rs.polygon_mode = VK_POLYGON_MODE_FILL;

   struct hk_api_shader *native_mesh = hk_api_shader_native(mesh);
   struct hk_shader *main = &native_mesh->variants[HK_MESH_VARIANT_MAIN];
   uint32_t command[256] = {0};
   struct hk_cs cs = {
      .cmd = cmd,
      .type = HK_CS_VDM,
      .start = (uint8_t *)command,
      .current = (uint8_t *)command,
   };
   const struct agx_apple9_render_stage stage = {
      .binary = main->b.binary,
      .binary_size = main->b.info.binary_size,
   };
   const struct agx_apple9_render_pipeline pipeline = {
      .vertex = &stage,
      .fragment = &stage,
      .ppp = 0x4000,
      .primitive = AGX_PRIMITIVE_TRIANGLES,
      .ppp_viewport_offset = 0x100,
      .ppp_viewport_words = 10,
   };
   const struct agx_apple9_uniform_draw record = {0};
   const struct agx_draw draw = {.b = agx_3d(3, 1, 1)};
   CHECK(hk_apple9_record_draw_ex(cmd, &cs, &pipeline, draw, 0x8000, groups,
                                  false, payload_gpu, native_mesh, main,
                                  &record, NULL));
   CHECK(cmd->vk.record_result == VK_SUCCESS);
   CHECK(cs.apple9_native_mesh);
   CHECK(!(cs.pre_raster_reads & HK_READS_INTERNAL));
   CHECK(command[0] == 0x40000d2c);
   CHECK(command[9] == expect_word9);
   CHECK(command[33] == groups[0] * expect_local);
   CHECK(command[34] == groups[1]);
   CHECK(command[35] == groups[2]);
   CHECK(command[36] == expect_local);
   CHECK(command[37] == 1 && command[38] == 1);
   CHECK(command[39] == 0xc0000000);

   /* Release pinned shader bodies owned by this synthetic cmd. */
   hk_apple9_unpin_entries(cmd);
   if (cmd->apple9_pinned)
      _mesa_set_destroy(cmd->apple9_pinned, NULL);
   free(pool);
   free(cmd);
}

static void
check_bridge_prepare_and_record(struct hk_device *dev,
                                struct hk_api_shader *task,
                                struct hk_api_shader *mesh,
                                struct hk_api_shader *fs)
{
   struct agx_va fetch_va = {.addr = dev->dev.shader_base + 0x10000};
   struct agx_bo fetch_bo = {.va = &fetch_va};
   dev->apple9_fetch_sampler = &fetch_bo;
   uint8_t *entry_mem = calloc(1, AGX_APPLE9_ENTRY_CHUNK_SIZE);
   CHECK(entry_mem);
   struct agx_va entry_va = {.addr = dev->dev.shader_base + 0x20000};
   struct agx_bo entry_bo = {.va = &entry_va, ._map = entry_mem,
                             .size = AGX_APPLE9_ENTRY_CHUNK_SIZE, .refcnt = 1};
   dev->dev.apple9_entry_va = &entry_va;
   dev->dev.apple9_entry_chunks[0] = &entry_bo;
   list_inithead(&dev->dev.apple9_entry_lru);
   util_vma_heap_init(&dev->dev.apple9_entry_heap, AGX_APPLE9_ENTRY_HEADER_SIZE,
                      AGX_APPLE9_ENTRY_CHUNK_SIZE - AGX_APPLE9_ENTRY_HEADER_SIZE);

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(cmd);
   cmd->vk.base.device = &dev->vk;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   uint8_t *pool = calloc(3, HK_CMD_BO_SIZE);
   CHECK(pool);
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base =
      dev->dev.shader_base + 0x10000000ull;
   cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].map = pool + HK_CMD_BO_SIZE;
   cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].base =
      AGX_APPLE9_RENDER_CONTEXT_BASE + 0x1000000ull;
   cmd->uploader[HK_CMD_POOL_USC].chunks[0].map = pool + 2 * HK_CMD_BO_SIZE;
   cmd->uploader[HK_CMD_POOL_USC].chunks[0].base =
      dev->dev.shader_base + 0x30000000ull;
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   list_inithead(&cmd->control_streams);

   cmd->state.gfx.shaders[MESA_SHADER_TASK] = task;
   cmd->state.gfx.shaders[MESA_SHADER_MESH] = mesh;
   cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs;
   cmd->state.gfx.render.layer_count = 1;
   cmd->state.gfx.render.color_att_count = 1;
   cmd->state.gfx.render.area = (VkRect2D){{0, 0}, {64, 64}};
   cmd->state.gfx.render.tilebuffer.nr_samples = 1;
   cmd->vk.dynamic_graphics_state.ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
   cmd->vk.dynamic_graphics_state.ms.sample_mask = 0x1;
   cmd->vk.dynamic_graphics_state.rs.polygon_mode = VK_POLYGON_MODE_FILL;
   cmd->vk.dynamic_graphics_state.rs.rasterizer_discard_enable = false;
   cmd->vk.dynamic_graphics_state.vp.viewport_count = 1;
   cmd->vk.dynamic_graphics_state.vp.scissor_count = 1;
   cmd->vk.dynamic_graphics_state.vp.viewports[0] =
      (VkViewport){0, 0, 64, 64, 0, 1};
   cmd->vk.dynamic_graphics_state.vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};

   /* Distinguish primary native_object FS vs secondary task_bridge FS so we
    * prove exact per-tier FS leaf provenance (not just linked wrapper match). */
   struct hk_api_shader *nf = hk_api_shader_native(fs);
   struct hk_api_shader *bf = hk_api_shader_task_bridge(fs);
   const bool saved_nf_discard = nf->variants[0].apple9_stage.uses_discard;
   const bool saved_bf_discard = bf->variants[0].apple9_stage.uses_discard;
   nf->variants[0].apple9_stage.uses_discard = false;
   bf->variants[0].apple9_stage.uses_discard = true;

   /* Tier 1 (Native OBJECT): no PREGFX compute -> must NOT set HK_READS_INTERNAL. */
   CHECK(hk_apple9_prepare_draw_ex(cmd, true, true, true));
   struct hk_cs *cs_obj = cmd->current_cs.gfx;
   CHECK(cs_obj && !(cs_obj->pre_raster_reads & HK_READS_INTERNAL));
   const uint32_t g1[3] = {1, 1, 1};
   uint32_t *vdm_obj = (uint32_t *)cs_obj->current;
   hk_apple9_draw_native_object(cmd, 0, g1, 0x1400000000ull, 0x1600000000ull);
   CHECK(cmd->vk.record_result == VK_SUCCESS);
   CHECK(cs_obj->apple9_native_mesh && cs_obj->apple9_native_dispatches == 1);
   CHECK(!(cs_obj->pre_raster_reads & HK_READS_INTERNAL));
   CHECK(vdm_obj[0] == 0x40000d2c && vdm_obj[33] == 32 && vdm_obj[36] == 32);
   struct hk_api_shader *nm = hk_api_shader_native(mesh);
   CHECK(cmd->apple9_linked.vertex == &nm->variants[HK_MESH_VARIANT_MAIN].apple9_stage);
   CHECK(!cmd->apple9_linked.fragment->uses_discard);

   /* Tier 2 (Cascaded Task Bridge): merges into the same render pass under
    * opaque bit 28, promotes HK_READS_INTERNAL for PREGFX task+prefix, and
    * hk_apple9_draw_native_task_bridge(..., true) binds and records the
    * secondary bridge mesh/object/FS leaves (not the primary native_object leaf). */
   CHECK(hk_apple9_prepare_draw_ex(cmd, true, true, false));
   struct hk_cs *cs_br = cmd->current_cs.gfx;
   CHECK(cs_br && cs_br == cs_obj && (cs_br->pre_raster_reads & HK_READS_INTERNAL));
   hk_apple9_draw_native_task_bridge(cmd, 0, 0x1400000000ull, true);
   CHECK(cmd->vk.record_result == VK_SUCCESS);
   CHECK(cs_br->apple9_native_mesh && cs_br->apple9_native_dispatches == 2);
   struct hk_api_shader *bm = hk_api_shader_task_bridge(mesh);
   CHECK(cmd->apple9_linked.vertex == &bm->variants[HK_MESH_VARIANT_MAIN].apple9_stage);
   /* Confirm secondary bridge FS leaf was linked (uses_discard == true). */
   CHECK(cmd->apple9_linked.fragment->uses_discard);

   /* Tier 3 (Emulated/ordinary transition after native): stays in same pass! */
   CHECK(hk_apple9_prepare_draw_ex(cmd, false, false, false));
   CHECK(cmd->current_cs.gfx == cs_br);

   /* Also verify standalone full-PPP VDM layout of secondary Task Bridge (T16 1,1,1). */
   hk_cmd_buffer_end_graphics(cmd);
   CHECK(hk_apple9_prepare_draw_ex(cmd, true, true, false));
   struct hk_cs *cs_br_fresh = cmd->current_cs.gfx;
   CHECK(cs_br_fresh && cs_br_fresh != cs_br &&
         (cs_br_fresh->pre_raster_reads & HK_READS_INTERNAL));
   uint32_t *vdm = (uint32_t *)cs_br_fresh->current;
   hk_apple9_draw_native_task_bridge(cmd, 0, 0x1400000000ull, true);
   CHECK(cmd->vk.record_result == VK_SUCCESS);
   CHECK(cs_br_fresh->apple9_native_mesh && cs_br_fresh->apple9_native_dispatches == 1);
   CHECK(vdm[0] == 0x40000d2c && vdm[39] == 0xc0000000);
   CHECK(vdm[33] == 16 && vdm[34] == 1 && vdm[35] == 1);
   CHECK(vdm[36] == 16 && vdm[37] == 1 && vdm[38] == 1);
   nf->variants[0].apple9_stage.uses_discard = saved_nf_discard;
   bf->variants[0].apple9_stage.uses_discard = saved_bf_discard;

   /* End-to-end multiview ordinary hk_CmdDraw after a 900k capped native draw:
    * 1) 2 views x 40k prims (980k <= 1M): shares the native render pass.
    * 2) 2 views x 60k prims (900k + 120k > 1M): splits cleanly before view 0
    *    and records both views with VK_SUCCESS (never hitting UNSUPPORTED()). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &apple9_nir_options, "test_mv_vs");
      nir_variable *pos =
         nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
      pos->data.location = VARYING_SLOT_POS;
      nir_store_var(&b, pos, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), 0xf);
      struct vk_shader_compile_info mv_infos[2] = {
         {.stage = MESA_SHADER_VERTEX, .nir = b.shader, .robustness = &vk_robustness_disabled},
         {.stage = MESA_SHADER_FRAGMENT, .nir = make_fs_nir(), .robustness = &vk_robustness_disabled},
      };
      struct vk_shader *mv_out[2] = {0};
      const struct vk_render_pass_state rp = {
         .color_attachment_count = 1,
         .color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM},
      };
      const struct vk_color_blend_state cb = {
         .attachment_count = 1,
         .color_write_enables = 1,
         .attachments = {{.write_mask = 15}},
      };
      const struct vk_graphics_pipeline_state st = {.rp = &rp, .cb = &cb};
      struct hk_apple9_graphics_key gkey;
      hk_apple9_graphics_key(&gkey, &st);
      gkey.is_multiview = true;
      CHECK(hk_apple9_compile_graphics(dev, 2, mv_infos, NULL, &gkey, NULL,
                                       NULL, mv_out) == VK_SUCCESS);
      struct hk_api_shader *mv_vs = container_of(mv_out[0], struct hk_api_shader, vk);
      struct hk_api_shader *mv_fs = container_of(mv_out[1], struct hk_api_shader, vk);

      cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      cmd->state.gfx.shaders[MESA_SHADER_TASK] = NULL;
      cmd->state.gfx.shaders[MESA_SHADER_MESH] = NULL;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = mv_vs;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = mv_fs;
      cmd->state.gfx.render.view_mask = 0x3;
      cmd->state.gfx.render.layer_count = 2;
      cmd->vk.dynamic_graphics_state.ia.primitive_topology =
         VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

      cs_br_fresh->apple9_native_primitives = 900000;
      hk_CmdDraw(hk_cmd_buffer_to_handle(cmd), 3 * 40000, 1, 0, 0);
      CHECK(cmd->vk.record_result == VK_SUCCESS);
      CHECK(cmd->current_cs.gfx == cs_br_fresh);
      CHECK(cs_br_fresh->apple9_native_primitives == 980000);

      cs_br_fresh->apple9_native_primitives = 900000;
      hk_CmdDraw(hk_cmd_buffer_to_handle(cmd), 3 * 60000, 1, 0, 0);
      CHECK(cmd->vk.record_result == VK_SUCCESS);
      CHECK(cmd->current_cs.gfx && cmd->current_cs.gfx != cs_br_fresh);
      CHECK(!cmd->current_cs.gfx->apple9_native_mesh);
      CHECK(cmd->current_cs.gfx->stats.cmds == 2);
      CHECK(cmd->current_cs.gfx->apple9_native_primitives == 120000);

      mv_vs->vk.ops->destroy(&dev->vk, &mv_vs->vk, NULL);
      mv_fs->vk.ops->destroy(&dev->vk, &mv_fs->vk, NULL);
   }

   hk_apple9_unpin_entries(cmd);
   if (cmd->apple9_pinned)
      _mesa_set_destroy(cmd->apple9_pinned, NULL);
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   hk_apple9_shader_caches_finish(dev);
   list_for_each_entry_safe(struct agx_shader_body, body,
                            &dev->dev.apple9_entry_lru, entry_link) {
      body->entry_offset = 0;
      list_del(&body->entry_link);
   }
   util_vma_heap_finish(&dev->dev.apple9_entry_heap);
   dev->dev.apple9_entry_chunks[0] = NULL;
   dev->dev.apple9_entry_va = NULL;
   free(entry_mem);
   free(pool);
   free(cmd);
   dev->apple9_fetch_sampler = NULL;
}

static uint64_t
find_indirect_vdm_addr(const uint32_t *start, const uint32_t *end,
                       unsigned occurrence)
{
   unsigned seen = 0;
   for (const uint32_t *w = start; w + 6 <= end; ++w) {
      if (w[0] == (0x72000000u | (AGX_PRIMITIVE_TRIANGLES << 8))) {
         if (seen++ == occurrence)
            return ((uint64_t)w[1] << 32) | w[2];
      }
   }
   return 0;
}

static void
check_indirect_count_recording(struct hk_device *dev,
                               struct hk_api_shader *task,
                               struct hk_api_shader *mesh,
                               struct hk_api_shader *fs)
{
   struct agx_va fetch_va = {.addr = dev->dev.shader_base + 0x10000};
   struct agx_bo fetch_bo = {.va = &fetch_va};
   dev->apple9_fetch_sampler = &fetch_bo;
   uint8_t *entry_mem = calloc(1, AGX_APPLE9_ENTRY_CHUNK_SIZE);
   CHECK(entry_mem);
   struct agx_va entry_va = {.addr = dev->dev.shader_base + 0x20000};
   struct agx_bo entry_bo = {.va = &entry_va, ._map = entry_mem,
                             .size = AGX_APPLE9_ENTRY_CHUNK_SIZE, .refcnt = 1};
   dev->dev.apple9_entry_va = &entry_va;
   dev->dev.apple9_entry_chunks[0] = &entry_bo;
   list_inithead(&dev->dev.apple9_entry_lru);
   util_vma_heap_init(&dev->dev.apple9_entry_heap, AGX_APPLE9_ENTRY_HEADER_SIZE,
                      AGX_APPLE9_ENTRY_CHUNK_SIZE - AGX_APPLE9_ENTRY_HEADER_SIZE);

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(cmd);
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   uint8_t *pool = calloc(3, HK_CMD_BO_SIZE);
   CHECK(pool);
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base =
      dev->dev.shader_base + 0x10000000ull;
   cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].map = pool + HK_CMD_BO_SIZE;
   cmd->uploader[HK_CMD_POOL_CONTEXT].chunks[0].base =
      AGX_APPLE9_RENDER_CONTEXT_BASE + 0x1000000ull;
   cmd->uploader[HK_CMD_POOL_USC].chunks[0].map = pool + 2 * HK_CMD_BO_SIZE;
   cmd->uploader[HK_CMD_POOL_USC].chunks[0].base =
      dev->dev.shader_base + 0x30000000ull;
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   list_inithead(&cmd->control_streams);

   cmd->state.gfx.shaders[MESA_SHADER_TASK] = task;
   cmd->state.gfx.shaders[MESA_SHADER_MESH] = mesh;
   cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs;
   cmd->state.gfx.render.layer_count = 1;
   cmd->state.gfx.render.color_att_count = 1;
   cmd->state.gfx.render.area = (VkRect2D){{0, 0}, {64, 64}};
   cmd->state.gfx.render.tilebuffer.nr_samples = 1;
   cmd->vk.dynamic_graphics_state.ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
   cmd->vk.dynamic_graphics_state.ms.sample_mask = 0x1;
   cmd->vk.dynamic_graphics_state.rs.polygon_mode = VK_POLYGON_MODE_FILL;
   cmd->vk.dynamic_graphics_state.rs.rasterizer_discard_enable = false;
   cmd->vk.dynamic_graphics_state.vp.viewport_count = 1;
   cmd->vk.dynamic_graphics_state.vp.scissor_count = 1;
   cmd->vk.dynamic_graphics_state.vp.viewports[0] =
      (VkViewport){0, 0, 64, 64, 0, 1};
   cmd->vk.dynamic_graphics_state.vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};

   struct hk_buffer grid_buf = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_BUFFER, .device = &dev->vk},
         .size = 256,
         .device_address = dev->dev.shader_base + 0x50000000ull,
      },
   };
   struct hk_buffer count_buf = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_BUFFER, .device = &dev->vk},
         .size = 64,
         .device_address = dev->dev.shader_base + 0x60000000ull,
      },
   };

   /* 1. Plain indirect OBJECT (count_addr == 0): zero precomp helpers, raw
    * grid_buf VA encoded directly in 0x72000600, no HK_READS_INTERNAL, and
    * no mesh_heap allocation. */
   indirect_helper_calls = 0;
   hk_CmdDrawMeshTasksIndirectEXT(hk_cmd_buffer_to_handle(cmd),
                                  hk_buffer_to_handle(&grid_buf), 16, 1, 16);
   CHECK(cmd->vk.record_result == VK_SUCCESS);
   CHECK(indirect_helper_calls == 0);
   struct hk_cs *cs_ind = cmd->current_cs.gfx;
   CHECK(cs_ind && cs_ind->apple9_native_mesh && !cmd->current_cs.pre_gfx);
   CHECK(!(cs_ind->pre_raster_reads & HK_READS_INTERNAL));
   CHECK(find_indirect_vdm_addr((const uint32_t *)cs_ind->start,
                                (const uint32_t *)cs_ind->current, 0) ==
         grid_buf.vk.device_address + 16);
   CHECK(dev->mesh_heap == NULL);

   /* 2. IndirectCountEXT (maxDrawCount = 2): dispatches two pre-gfx
    * libagx_mesh_indirect_native helpers, routes both 0x72000600 VDM packets
    * to each helper's pool-allocated out_grid VA (not raw grid_buf VA), marks
    * HK_READS_INTERNAL, orders pre_gfx before gfx in control_streams &
    * sync_events, and never allocates mesh_heap. */
   hk_cmd_buffer_end_graphics(cmd);
   indirect_helper_calls = 0;
   hk_CmdDrawMeshTasksIndirectCountEXT(hk_cmd_buffer_to_handle(cmd),
                                       hk_buffer_to_handle(&grid_buf), 32,
                                       hk_buffer_to_handle(&count_buf), 8, 2,
                                       16);
   CHECK(cmd->vk.record_result == VK_SUCCESS);
   CHECK(indirect_helper_calls == 2);
   struct hk_cs *cs_cnt = cmd->current_cs.gfx;
   struct hk_cs *cs_pre = cmd->current_cs.pre_gfx;
   CHECK(cs_cnt && cs_pre && cs_cnt != cs_ind);
   CHECK(cs_cnt->apple9_native_mesh && cs_cnt->apple9_native_dispatches == 2);
   CHECK(cs_cnt->pre_raster_reads & HK_READS_INTERNAL);
   CHECK(cs_pre->sync_before_gfx);
   CHECK(cs_pre->node.next == &cs_cnt->node);
   unsigned ev_count =
      util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event);
   CHECK(ev_count >= 2);
   const struct hk_sync_event *evs = cmd->sync_events.data;
   unsigned pre_ev = UINT32_MAX, cnt_ev = UINT32_MAX;
   for (unsigned i = 0; i < ev_count; ++i) {
      if (evs[i].stream == cs_pre->sync_id && evs[i].dst == HK_SYNC_ALL)
         pre_ev = i;
      if (evs[i].stream == cs_cnt->sync_id && cnt_ev == UINT32_MAX)
         cnt_ev = i;
   }
   CHECK(pre_ev < cnt_ev && cnt_ev < ev_count);
   for (unsigned i = 0; i < 2; ++i) {
      const struct libagx_mesh_indirect_native_args *a =
         &indirect_helper_args[i];
      CHECK(a->in_grid == grid_buf.vk.device_address + 32 + i * 16);
      CHECK(a->count == count_buf.vk.device_address + 8);
      CHECK(a->draw == i);
      CHECK(a->max_groups == AGX_NATIVE_OBJECT_MAX_GROUPS);
      CHECK(a->out_grid != 0 && a->out_grid != a->in_grid);
      CHECK(find_indirect_vdm_addr((const uint32_t *)cs_cnt->start,
                                   (const uint32_t *)cs_cnt->current, i) ==
            a->out_grid);
   }
   CHECK(indirect_helper_args[0].out_grid != indirect_helper_args[1].out_grid);
   CHECK(dev->mesh_heap == NULL);

   /* 3. Multiview IndirectCountEXT (2 views, both batched and split-stream):
    * dispatches the view-independent clamp ONCE on view 0, reuses the same
    * out_grid VA in both views' VDM packets, and marks HK_READS_INTERNAL on
    * every consuming graphics stream. */
   {
      struct vk_shader_compile_info mv_infos[] = {
         {.stage = MESA_SHADER_TASK,
          .nir = make_task_nir(32, 64, 0, 2, false),
          .robustness = &vk_robustness_disabled},
         {.stage = MESA_SHADER_MESH,
          .nir = make_mesh_nir(64, false),
          .robustness = &vk_robustness_disabled},
         {.stage = MESA_SHADER_FRAGMENT,
          .nir = make_fs_nir(),
          .robustness = &vk_robustness_disabled},
      };
      struct vk_shader *mv_out[3] = {0};
      const struct vk_render_pass_state mv_rp = {
         .color_attachment_count = 1,
         .color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM},
      };
      const struct vk_color_blend_state mv_cb = {
         .attachment_count = 1,
         .color_write_enables = 1,
         .attachments = {{.write_mask = 15}},
      };
      const struct vk_multiview_state mv_state = {.view_mask = 0x3};
      const struct vk_graphics_pipeline_state mv_gstate = {
         .rp = &mv_rp, .cb = &mv_cb, .mv = &mv_state,
      };
      CHECK(hk_apple9_compile_graphics(dev, 3, mv_infos, &mv_gstate, NULL, NULL,
                                       NULL, mv_out) == VK_SUCCESS);
      struct hk_api_shader *mv_task = container_of(mv_out[0], struct hk_api_shader, vk);
      struct hk_api_shader *mv_mesh = container_of(mv_out[1], struct hk_api_shader, vk);
      struct hk_api_shader *mv_fs = container_of(mv_out[2], struct hk_api_shader, vk);

      cmd->state.gfx.shaders[MESA_SHADER_TASK] = mv_task;
      cmd->state.gfx.shaders[MESA_SHADER_MESH] = mv_mesh;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = mv_fs;
      cmd->state.gfx.render.view_mask = 0x3;
      cmd->state.gfx.render.layer_count = 2;

      hk_cmd_buffer_end_graphics(cmd);
      indirect_helper_calls = 0;
      hk_CmdDrawMeshTasksIndirectCountEXT(hk_cmd_buffer_to_handle(cmd),
                                          hk_buffer_to_handle(&grid_buf), 48,
                                          hk_buffer_to_handle(&count_buf), 8, 1,
                                          16);
      CHECK(cmd->vk.record_result == VK_SUCCESS);
      CHECK(indirect_helper_calls == 1);
      struct hk_cs *cs_mv = cmd->current_cs.gfx;
      CHECK(cs_mv && cs_mv->apple9_native_mesh &&
            cs_mv->apple9_native_dispatches == 2);
      CHECK(cs_mv->pre_raster_reads & HK_READS_INTERNAL);
      uint64_t mv_grid = indirect_helper_args[0].out_grid;
      CHECK(mv_grid != 0 && mv_grid != grid_buf.vk.device_address + 48);
      CHECK(find_indirect_vdm_addr((const uint32_t *)cs_mv->start,
                                   (const uint32_t *)cs_mv->current, 0) == mv_grid);
      CHECK(find_indirect_vdm_addr((const uint32_t *)cs_mv->start,
                                   (const uint32_t *)cs_mv->current, 1) == mv_grid);

      /* Split-stream multiview: disable native block batching so view 0 and
       * view 1 split into two separate graphics streams, while still running
       * only ONE clamp dispatch and marking HK_READS_INTERNAL on both. */
      struct hk_physical_device *pdev = hk_device_physical(dev);
      bool saved_disable = pdev->disable_native_blocks;
      pdev->disable_native_blocks = true;
      hk_cmd_buffer_end_graphics(cmd);
      indirect_helper_calls = 0;
      hk_CmdDrawMeshTasksIndirectCountEXT(hk_cmd_buffer_to_handle(cmd),
                                          hk_buffer_to_handle(&grid_buf), 64,
                                          hk_buffer_to_handle(&count_buf), 8, 1,
                                          16);
      pdev->disable_native_blocks = saved_disable;
      CHECK(cmd->vk.record_result == VK_SUCCESS);
      CHECK(indirect_helper_calls == 1);
      struct hk_cs *cs_v1 = cmd->current_cs.gfx;
      CHECK(cs_v1 && cs_v1->apple9_native_mesh &&
            cs_v1->apple9_native_dispatches == 1);
      CHECK(cs_v1->pre_raster_reads & HK_READS_INTERNAL);
      struct hk_cs *cs_v0 =
         list_entry(cs_v1->node.prev, struct hk_cs, node);
      CHECK(cs_v0 && cs_v0 != cs_v1 && cs_v0->apple9_native_mesh &&
            cs_v0->apple9_native_dispatches == 1);
      CHECK(cs_v0->pre_raster_reads & HK_READS_INTERNAL);
      uint64_t split_grid = indirect_helper_args[0].out_grid;
      CHECK(find_indirect_vdm_addr((const uint32_t *)cs_v0->start,
                                   (const uint32_t *)cs_v0->current, 0) == split_grid);
      CHECK(find_indirect_vdm_addr((const uint32_t *)cs_v1->start,
                                   (const uint32_t *)cs_v1->current, 0) == split_grid);

      cmd->state.gfx.shaders[MESA_SHADER_TASK] = task;
      cmd->state.gfx.shaders[MESA_SHADER_MESH] = mesh;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs;
      cmd->state.gfx.render.view_mask = 0;
      cmd->state.gfx.render.layer_count = 1;
      for (unsigned i = 0; i < 3; ++i)
         hk_api_shader_destroy(&dev->vk, mv_out[i], NULL);
   }
   CHECK(dev->mesh_heap == NULL);

   hk_apple9_unpin_entries(cmd);
   if (cmd->apple9_pinned)
      _mesa_set_destroy(cmd->apple9_pinned, NULL);
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   hk_apple9_shader_caches_finish(dev);
   list_for_each_entry_safe(struct agx_shader_body, body,
                            &dev->dev.apple9_entry_lru, entry_link) {
      body->entry_offset = 0;
      list_del(&body->entry_link);
   }
   util_vma_heap_finish(&dev->dev.apple9_entry_heap);
   dev->dev.apple9_entry_chunks[0] = NULL;
   dev->dev.apple9_entry_va = NULL;
   free(entry_mem);
   free(pool);
   free(cmd);
   dev->apple9_fetch_sampler = NULL;
}

static void
check_dual_leaf_failure_cleanup(struct hk_device *dev)
{
   /* OOM injection across every vk_shader allocation point (emulated 1..3,
    * primary native_object 4..6, and secondary apple9_task_bridge 7..9) must
    * return VK_ERROR_OUT_OF_HOST_MEMORY, leave out[] NULL, and leak 0 BOs. */
   hk_apple9_shader_caches_finish(dev);
   hk_apple9_bodies_finish(dev);
   unsigned before_oom_bos = live_bos;

   const struct vk_render_pass_state rp = {
      .color_attachment_count = 1,
      .color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM},
   };
   const struct vk_color_blend_state cb = {
      .attachment_count = 1,
      .color_write_enables = 1,
      .attachments = {{.write_mask = 15}},
   };
   const struct vk_graphics_pipeline_state state = {.rp = &rp, .cb = &cb};
   struct hk_apple9_graphics_key key;
   hk_apple9_graphics_key(&key, &state);

   unsigned before_vk = vk_allocs;
   {
      struct vk_shader_compile_info infos[] = {
         {.stage = MESA_SHADER_TASK,
          .nir = make_task_nir(32, 2048, 0, 4, false),
          .robustness = &vk_robustness_disabled},
         {.stage = MESA_SHADER_MESH,
          .nir = make_mesh_nir(2048, false),
          .robustness = &vk_robustness_disabled},
         {.stage = MESA_SHADER_FRAGMENT,
          .nir = make_fs_nir(),
          .robustness = &vk_robustness_disabled},
      };
      struct vk_shader *out[3] = {0};
      CHECK(hk_apple9_compile_graphics(dev, 3, infos, NULL, &key, NULL,
                                       &test_alloc_cb, out) == VK_SUCCESS);
      for (unsigned i = 0; i < 3; ++i)
         out[i]->ops->destroy(&dev->vk, out[i], &test_alloc_cb);
   }
   unsigned needed_vk = vk_allocs - before_vk;
   /* 3 stages x 3 realizations (emulated + native_object + task_bridge) = >= 9. */
   CHECK(needed_vk >= 9);
   hk_apple9_bodies_finish(dev);
   CHECK(live_bos == before_oom_bos);

   for (unsigned k = 1; k <= needed_vk; ++k) {
      fail_vk_alloc_at = vk_allocs + k;
      struct vk_shader_compile_info infos[] = {
         {.stage = MESA_SHADER_TASK,
          .nir = make_task_nir(32, 2048, 0, 4, false),
          .robustness = &vk_robustness_disabled},
         {.stage = MESA_SHADER_MESH,
          .nir = make_mesh_nir(2048, false),
          .robustness = &vk_robustness_disabled},
         {.stage = MESA_SHADER_FRAGMENT,
          .nir = make_fs_nir(),
          .robustness = &vk_robustness_disabled},
      };
      struct vk_shader *out[3] = {0};
      VkResult res = hk_apple9_compile_graphics(dev, 3, infos, NULL, &key, NULL,
                                                &test_alloc_cb, out);
      fail_vk_alloc_at = 0;
      CHECK(res == VK_ERROR_OUT_OF_HOST_MEMORY);
      CHECK(!out[0] && !out[1] && !out[2]);
      hk_apple9_bodies_finish(dev);
      CHECK(live_bos == before_oom_bos);
   }
}

int
main(int argc, char **argv)
{
   const char *mode = argc > 1 ? argv[1] : "phase2";
   glsl_type_singleton_init_or_ref();

   check_shader_and_vdm_contract();

   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   CHECK(dev && pdev);
   dev->dev.chip = pdev->dev.chip = AGX_CHIP_G16G;
   dev->dev.shader_base = 0x1200000000ull;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.physical = &pdev->vk;
   hk_device_init_usc_heap(dev);
   simple_mtx_init(&dev->dev.apple9_entry_lock, mtx_plain);
   simple_mtx_init(&dev->dev.apple9_entry_back_lock, mtx_plain);
   simple_mtx_init(&dev->apple9_bodies.lock, mtx_plain);
   list_inithead(&dev->apple9_bodies.slabs);
   hk_apple9_shader_caches_init(dev);
   simple_mtx_init(&pdev->debug_compile_lock, mtx_plain);

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(cmd);
   cmd->vk.base.device = &dev->vk;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   cmd->state.gfx.render.layer_count = 1;
   cmd->vk.dynamic_graphics_state.rs.polygon_mode = VK_POLYGON_MODE_FILL;

   if (!strcmp(mode, "mesh-disabled")) {
      /* HK_APPLE9_NATIVE_MESH=0: completely untouched even with bit 28 set. */
      enable_native_mesh_kernel(dev);
      CHECK(!hk_apple9_native_mesh_enabled());
      CHECK(!hk_apple9_native_object_available_device(dev));
      struct hk_api_shader *t, *m, *f;
      compile_pair(dev, 32, 256, 128, 4, false, true, &t, &m, &f);
      CHECK(!hk_api_shader_native(t) && !hk_api_shader_native(m));
      cmd->state.gfx.shaders[MESA_SHADER_TASK] = t;
      cmd->state.gfx.shaders[MESA_SHADER_MESH] = m;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f;
      const uint32_t g1[3] = {1, 1, 1};
      CHECK(!hk_apple9_use_native_mesh(cmd, g1, 0));
      destroy_pair(dev, t, m, f);
   } else if (!strcmp(mode, "object-disabled")) {
      /* HK_APPLE9_NATIVE_MESH=1 + HK_APPLE9_NATIVE_OBJECT=0: falls back to
       * Task Bridge even when DRM_ASAHI_FEATURE_NATIVE_MESH is advertised. */
      enable_native_mesh_kernel(dev);
      CHECK(!hk_apple9_native_object_enabled());
      CHECK(!hk_apple9_native_object_available_device(dev));
      struct hk_api_shader *t, *m, *f;
      compile_pair(dev, 32, 256, 128, 4, false, true, &t, &m, &f);
      struct hk_api_shader *nm = hk_api_shader_native(m);
      CHECK(nm && !nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_object &&
            nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_task_bridge);
      destroy_pair(dev, t, m, f);
   } else {
      /* Without DRM_ASAHI_FEATURE_NATIVE_MESH: native mesh & object are off. */
      disable_native_mesh_kernel(dev);
      CHECK(!hk_apple9_native_mesh_available_device(dev));
      CHECK(!hk_apple9_native_object_available_device(dev));
      struct hk_api_shader *t, *m, *f;
      compile_pair(dev, 32, 256, 128, 4, false, true, &t, &m, &f);
      CHECK(!hk_api_shader_native(t) && !hk_api_shader_native(m));
      destroy_pair(dev, t, m, f);

      /* With DRM_ASAHI_FEATURE_NATIVE_MESH (mp_payload_bytes=1024): real
       * application OBJECT -> MESH with 256 B payload + child grid (272 B <=
       * 1024 B) uses GET_SR 0xe0/0xe1 AND retains dual-leaf Task Bridge. */
      enable_native_mesh_kernel(dev);
      CHECK(hk_apple9_native_object_available_device(dev));
      compile_pair(dev, 64, 256, 128, 4, false, true, &t, &m, &f);
      struct hk_api_shader *nt = hk_api_shader_native(t);
      struct hk_api_shader *nm = hk_api_shader_native(m);
      struct hk_api_shader *nf = hk_api_shader_native(f);
      struct hk_api_shader *bt = hk_api_shader_task_bridge(t);
      struct hk_api_shader *bm = hk_api_shader_task_bridge(m);
      struct hk_api_shader *bf = hk_api_shader_task_bridge(f);
      CHECK(nt && nm && nf && bt && bm && bf);
      CHECK(nt->apple9_native_leaf && nm->apple9_native_leaf);
      CHECK(bt->apple9_native_leaf && bm->apple9_native_leaf &&
            bf->apple9_native_leaf);
      CHECK(nt->variants[0].info.apple9_native_stage == HK_APPLE9_NATIVE_OBJECT);
      CHECK(nt->variants[0].info.apple9_native.key.hw_payload);
      CHECK(nt->variants[0].info.apple9_native.writes_child_grid);
      CHECK(nt->variants[0].info.apple9_native.task_payload_size_B == 256);
      CHECK(nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_object);
      CHECK(!nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_task_bridge);
      CHECK(nm->variants[HK_MESH_VARIANT_MAIN].info.apple9_native.key.hw_payload);
      CHECK(nm->variants[HK_MESH_VARIANT_MAIN].info.apple9_native.reads_native_payload);
      CHECK(nm->variants[HK_MESH_VARIANT_MAIN].info.apple9_native.reads_child_grid);
      CHECK(nm->variants[HK_MESH_VARIANT_OBJECT].code_size == 0);
      CHECK(bt->variants[0].info.apple9_native_stage == HK_APPLE9_NATIVE_NONE);
      CHECK(bm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_task_bridge);
      CHECK(!bm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_object);
      CHECK(memcmp(bt->apple9_native_pair_id, bm->apple9_native_pair_id,
                   sizeof(bm->apple9_native_pair_id)) == 0);
      CHECK(memcmp(bf->apple9_native_pair_id, bm->apple9_native_pair_id,
                   sizeof(bm->apple9_native_pair_id)) == 0);
      CHECK(memcmp(nt->apple9_native_pair_id, bt->apple9_native_pair_id,
                   sizeof(bt->apple9_native_pair_id)) != 0);

      /* Cache identity must track DRM_ASAHI_FEATURE_NATIVE_MESH. */
      pdev->dev.chip = AGX_CHIP_G16G;
      pdev->dev.params.features = 0;
      uint64_t flags_off = hk_physical_device_compiler_flags(pdev);
      pdev->dev.params.features = DRM_ASAHI_FEATURE_NATIVE_MESH;
      uint64_t flags_on = hk_physical_device_compiler_flags(pdev);
      CHECK(flags_off != flags_on);

      /* Cache roundtrip preserves BOTH native object and dual-leaf Task Bridge,
       * and rejects cached native leaves when bit 28 is absent. */
      struct hk_api_shader *t_rt = roundtrip_shader(dev, t);
      struct hk_api_shader *m_rt = roundtrip_shader(dev, m);
      struct hk_api_shader *f_rt = roundtrip_shader(dev, f);
      CHECK(hk_api_shader_native(t_rt) &&
            hk_api_shader_native(t_rt)->variants[0].info.apple9_native_stage ==
               HK_APPLE9_NATIVE_OBJECT &&
            hk_api_shader_native(t_rt)->variants[0].info.apple9_native.key.hw_payload);
      CHECK(hk_api_shader_native(m_rt)->variants[HK_MESH_VARIANT_MAIN]
               .info.mesh.native_object &&
            hk_api_shader_native(m_rt)->variants[HK_MESH_VARIANT_MAIN]
               .info.apple9_native.key.hw_payload);
      CHECK(hk_api_shader_task_bridge(t_rt) &&
            hk_api_shader_task_bridge(m_rt) &&
            hk_api_shader_task_bridge(f_rt));
      {
         struct blob tb, mb;
         blob_init(&tb);
         blob_init(&mb);
         CHECK(t->vk.ops->serialize(&dev->vk, &t->vk, &tb));
         CHECK(m->vk.ops->serialize(&dev->vk, &m->vk, &mb));

         /* Downgrade to kernel without bit 28: cached native leaves fail closed. */
         disable_native_mesh_kernel(dev);
         struct blob_reader tr, mr;
         struct vk_shader *out_vk = NULL;
         blob_reader_init(&tr, tb.data, tb.size);
         CHECK(hk_device_shader_ops.deserialize(&dev->vk, &tr, 0, NULL,
                                                &out_vk) ==
               VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
         CHECK(!out_vk);
         blob_reader_init(&mr, mb.data, mb.size);
         CHECK(hk_device_shader_ops.deserialize(&dev->vk, &mr, 0, NULL,
                                                &out_vk) ==
               VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
         CHECK(!out_vk);

         enable_native_mesh_kernel(dev);
         blob_finish(&tb);
         blob_finish(&mb);
      }

      /* Routing for hw_payload (256 B + 16 B child grid <= 1024 B):
       * Single-parent, multi-parent up to 2^22, indirect (0x72000600), AND
       * IndirectCountEXT (count_addr != 0 via pre_gfx clamp + 0x72000600)
       * route Native OBJECT with payload_gpu=0! Un-guarded cond_render stays
       * emulated when cond_render_guard is absent. */
      cmd->state.gfx.shaders[MESA_SHADER_TASK] = t_rt;
      cmd->state.gfx.shaders[MESA_SHADER_MESH] = m_rt;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f_rt;
      const uint32_t g1[3] = {1, 1, 1}, g64[3] = {64, 1, 1},
                     g1024[3] = {64, 4, 4}, g4m[3] = {2048, 2048, 1};
      CHECK(hk_apple9_select_native_mesh_route(cmd, g1, 0) ==
            HK_APPLE9_MESH_ROUTE_NATIVE);
      CHECK(hk_apple9_select_native_mesh_route(cmd, g64, 0) ==
            HK_APPLE9_MESH_ROUTE_NATIVE);
      CHECK(hk_apple9_select_native_mesh_route(cmd, g1024, 0) ==
            HK_APPLE9_MESH_ROUTE_NATIVE);
      CHECK(hk_apple9_select_native_mesh_route(cmd, g4m, 0) ==
            HK_APPLE9_MESH_ROUTE_NATIVE);
      CHECK(hk_apple9_select_native_mesh_route(cmd, NULL, 0) ==
            HK_APPLE9_MESH_ROUTE_NATIVE);
      CHECK(hk_apple9_select_native_mesh_route(cmd, NULL, 0x1000) ==
            HK_APPLE9_MESH_ROUTE_NATIVE);
      CHECK(dev->mesh_heap == NULL);
      cmd->state.cond_render.active = true;
      CHECK(hk_apple9_select_native_mesh_route(cmd, g1, 0) ==
            HK_APPLE9_MESH_ROUTE_EMULATED);
      cmd->state.cond_render.active = false;
      check_vdm_recording(dev, t_rt, m_rt, f_rt, g1024, 0, 32, 1);

      destroy_pair(dev, t_rt, m_rt, f_rt);
      destroy_pair(dev, t, m, f);

      /* Hardware 16 KiB payload boundaries (words[9] = ceil(payload / 1024)):
       * 1008 B + 16 B child grid = 1024 B -> hw_payload=true (words[9]=1).
       * 1024 B + 16 B child grid = 1040 B -> hw_payload=true (words[9]=2).
       * 2048 B & 16384 B without child grid -> hw_payload=true (words[9]=2/16,
       *   multi-parent Native OBJECT!).
       * 16368 B + 16 B child grid = 16384 B -> hw_payload=true (words[9]=16).
       * 16384 B + 16 B child grid = 16400 B > 16384 B -> hw_payload=false
       *   (single-parent Native via args.payload, multi-parent cascades cleanly
       *   to Task Bridge!). */
      compile_pair(dev, 32, 1008, 0, 4, false, true, &t, &m, &f);
      CHECK(hk_api_shader_native(t)->variants[0].info.apple9_native.key.hw_payload);
      cmd->state.gfx.shaders[MESA_SHADER_TASK] = t;
      cmd->state.gfx.shaders[MESA_SHADER_MESH] = m;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f;
      CHECK(hk_apple9_select_native_mesh_route(cmd, g64, 0) ==
            HK_APPLE9_MESH_ROUTE_NATIVE);
      destroy_pair(dev, t, m, f);

      for (unsigned pbytes = 1024; pbytes <= 16368; pbytes = pbytes == 1024 ? 16368 : 16369) {
         compile_pair(dev, 32, pbytes, 0, 4, false, true, &t, &m, &f);
         CHECK(hk_api_shader_native(t)->variants[0].info.apple9_native.key.hw_payload);
         struct hk_api_shader *t2 = roundtrip_shader(dev, t);
         struct hk_api_shader *m2 = roundtrip_shader(dev, m);
         struct hk_api_shader *f2 = roundtrip_shader(dev, f);
         cmd->state.gfx.shaders[MESA_SHADER_TASK] = t2;
         cmd->state.gfx.shaders[MESA_SHADER_MESH] = m2;
         cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f2;
         CHECK(hk_apple9_select_native_mesh_route(cmd, g1024, 0) ==
               HK_APPLE9_MESH_ROUTE_NATIVE);
         check_vdm_recording(dev, t2, m2, f2, g1024, 0, 32,
                             pbytes == 1024 ? 2u : 16u);
         destroy_pair(dev, t2, m2, f2);
         destroy_pair(dev, t, m, f);
      }

      for (unsigned pbytes = 2048; pbytes <= 16384; pbytes *= 8) {
         compile_pair(dev, 32, pbytes, 0, 4, false, false, &t, &m, &f);
         CHECK(hk_api_shader_native(t)->variants[0].info.apple9_native.key.hw_payload);
         cmd->state.gfx.shaders[MESA_SHADER_TASK] = t;
         cmd->state.gfx.shaders[MESA_SHADER_MESH] = m;
         cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f;
         CHECK(hk_apple9_select_native_mesh_route(cmd, g1024, 0) ==
               HK_APPLE9_MESH_ROUTE_NATIVE);
         check_vdm_recording(dev, t, m, f, g1024, 0, 32, pbytes / 1024u);
         destroy_pair(dev, t, m, f);
      }

      /* Exact 16 KiB + 16 B child grid = 16400 B > 16384 B:
       * Single-parent runs Zero-CDM Native OBJECT via args.payload;
       * Multi-parent (groups=64) cascades to Task Bridge (NOT Emulated)! */
      {
         compile_pair(dev, 32, 16384, 0, 4, false, true, &t, &m, &f);
         CHECK(!hk_api_shader_native(t)->variants[0].info.apple9_native.key.hw_payload);
         CHECK(hk_api_shader_task_bridge(t) && hk_api_shader_task_bridge(m) &&
               hk_api_shader_task_bridge(f));
         struct hk_api_shader *t2 = roundtrip_shader(dev, t);
         struct hk_api_shader *m2 = roundtrip_shader(dev, m);
         struct hk_api_shader *f2 = roundtrip_shader(dev, f);
         cmd->state.gfx.shaders[MESA_SHADER_TASK] = t2;
         cmd->state.gfx.shaders[MESA_SHADER_MESH] = m2;
         cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f2;
         CHECK(hk_apple9_select_native_mesh_route(cmd, g1, 0) ==
               HK_APPLE9_MESH_ROUTE_NATIVE);
         CHECK(hk_apple9_select_native_mesh_route(cmd, g64, 0) ==
               HK_APPLE9_MESH_ROUTE_TASK_BRIDGE);
         CHECK(hk_apple9_select_native_mesh_route(cmd, NULL, 0) ==
               HK_APPLE9_MESH_ROUTE_EMULATED);
         check_vdm_recording(dev, t2, m2, f2, g1, 0x1600000000ull, 32, 1u);
         check_bridge_prepare_and_record(dev, t2, m2, f2);
         struct blob m2_blob;
         blob_init(&m2_blob);
         CHECK(m2->vk.ops->serialize(&dev->vk, &m2->vk, &m2_blob));
         destroy_pair(dev, t2, m2, f2);
         destroy_pair(dev, t, m, f);
         /* Truncated bridge subtree & OOM cleanup with zero live pairs. */
         unsigned base_bos = live_bos;
         const size_t cuts[] = {m2_blob.size - 1, m2_blob.size - 8,
                                (m2_blob.size * 3) / 4, m2_blob.size / 2};
         for (unsigned ci = 0; ci < ARRAY_SIZE(cuts); ++ci) {
            struct blob_reader r;
            struct vk_shader *out_vk = NULL;
            blob_reader_init(&r, m2_blob.data, cuts[ci]);
            CHECK(hk_device_shader_ops.deserialize(&dev->vk, &r, 0, NULL,
                                                   &out_vk) ==
                  VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
            CHECK(!out_vk);
         }
         CHECK(live_bos == base_bos);
         check_dual_leaf_failure_cleanup(dev);
         blob_finish(&m2_blob);
      }

      /* Payload-free multi-parent native OBJECT -> MESH (T32, groups={4,3,2}). */
      compile_pair(dev, 32, 0, 128, 2, false, false, &t, &m, &f);
      nm = hk_api_shader_native(m);
      CHECK(nm && nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_object);
      CHECK(!nm->variants[HK_MESH_VARIANT_MAIN].info.apple9_native.reads_native_payload);
      CHECK(!nm->variants[HK_MESH_VARIANT_MAIN].info.apple9_native.key.hw_payload);
      cmd->state.gfx.shaders[MESA_SHADER_TASK] = t;
      cmd->state.gfx.shaders[MESA_SHADER_MESH] = m;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f;
      const uint32_t g_multi[3] = {4, 3, 2};
      CHECK(hk_apple9_select_native_mesh_route(cmd, g_multi, 0) ==
            HK_APPLE9_MESH_ROUTE_NATIVE);
      check_vdm_recording(dev, t, m, f, g_multi, 0, 32, 1u);
      destroy_pair(dev, t, m, f);

      /* G13 (256..1024 invocations via T32 serialization) & G14 (unbounded
       * EmitMeshTasksEXT on wrap-safe mesh layout) run Native OBJECT directly;
       * payload > 16 KiB and invocations > 1024 fall back to Task Bridge. */
      compile_pair(dev, 16, 16388, 0, 2, false, false, &t, &m, &f);
      nm = hk_api_shader_native(m);
      CHECK(nm && !nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_object &&
            nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_task_bridge);
      destroy_pair(dev, t, m, f);

      compile_pair(dev, 256, 64, 0, 2, false, false, &t, &m, &f);
      nm = hk_api_shader_native(m);
      CHECK(nm && nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_object &&
            !nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_task_bridge);
      destroy_pair(dev, t, m, f);

      compile_pair(dev, 1024, 64, 0, 2, false, false, &t, &m, &f);
      nm = hk_api_shader_native(m);
      CHECK(nm && nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_object &&
            !nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_task_bridge);
      destroy_pair(dev, t, m, f);

      /* Unbounded EmitMeshTasksEXT can legally emit > 2^20 - 1 child groups
       * (maxMeshWorkGroupTotalCount == 2^22), which hardware OBJECT_GRID_EXPORT
       * drops: route cleanly to Task Bridge (which has GPU overflow fallback). */
      compile_pair(dev, 32, 64, 0, 2, true, false, &t, &m, &f);
      nm = hk_api_shader_native(m);
      CHECK(nm && !nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_object &&
            nm->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_task_bridge);
      destroy_pair(dev, t, m, f);

      /* G11: VK_KHR_fragment_shader_barycentric compiles natively for mesh + FS
       * without falling back to emulated per-vertex copies. */
      {
         nir_builder fb = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &apple9_nir_options, "native_mesh_bary_fs");
         nir_def *bary = nir_load_barycentric_coord_pixel(
            &fb, 32, .interp_mode = INTERP_MODE_SMOOTH);
         nir_def *col = nir_pad_vec4(&fb, bary);
         nir_store_output(
            &fb, col, nir_imm_int(&fb, 0), .write_mask = 15,
            .src_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
         nir_shader_gather_info(fb.shader, nir_shader_get_entrypoint(fb.shader));
         struct vk_shader_compile_info binfos[] = {
            {.stage = MESA_SHADER_TASK,
             .nir = make_task_nir(32, 64, 0, 2, false),
             .robustness = &vk_robustness_disabled},
            {.stage = MESA_SHADER_MESH,
             .nir = make_mesh_nir(64, false),
             .robustness = &vk_robustness_disabled},
            {.stage = MESA_SHADER_FRAGMENT,
             .nir = fb.shader,
             .robustness = &vk_robustness_disabled},
         };
         struct vk_shader *bout[3] = {0};
         const struct vk_render_pass_state rp = {
            .color_attachment_count = 1,
            .color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM},
         };
         const struct vk_color_blend_state cb = {
            .attachment_count = 1,
            .color_write_enables = 1,
            .attachments = {{.write_mask = 15}},
         };
         const struct vk_graphics_pipeline_state st = {.rp = &rp, .cb = &cb};
         struct hk_apple9_graphics_key bkey;
         hk_apple9_graphics_key(&bkey, &st);
         CHECK(hk_apple9_compile_graphics(dev, 3, binfos, NULL, &bkey, NULL,
                                          NULL, bout) == VK_SUCCESS);
         struct hk_api_shader *bt_b = container_of(bout[0], struct hk_api_shader, vk);
         struct hk_api_shader *bm_b = container_of(bout[1], struct hk_api_shader, vk);
         struct hk_api_shader *bf_b = container_of(bout[2], struct hk_api_shader, vk);
         CHECK(hk_api_shader_native(bt_b) && hk_api_shader_native(bm_b) &&
               hk_api_shader_native(bf_b));
         CHECK(hk_api_shader_native(bm_b)->variants[HK_MESH_VARIANT_MAIN]
                  .info.mesh.native_object);
         destroy_pair(dev, bt_b, bm_b, bf_b);
      }

      /* G8: state[4] |= BIT(6) when OBJECT reads gl_NumWorkGroups, and end-to-end
       * 0x72000600 VDM indirect recording with zero HK_READS_INTERNAL. */
      {
         nir_shader *tnir = make_task_nir(32, 64, 0, 2, false);
         nir_builder tb = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(tnir)));
         nir_def *nwg = nir_load_num_workgroups(&tb);
         nir_store_task_payload(&tb, nir_channel(&tb, nwg, 0), nir_imm_int(&tb, 0),
                                .base = 0, .write_mask = 1, .align_mul = 4);
         nir_shader_gather_info(tnir, nir_shader_get_entrypoint(tnir));
         struct vk_shader_compile_info iinfos[] = {
            {.stage = MESA_SHADER_TASK, .nir = tnir,
             .robustness = &vk_robustness_disabled},
            {.stage = MESA_SHADER_MESH, .nir = make_mesh_nir(64, false),
             .robustness = &vk_robustness_disabled},
            {.stage = MESA_SHADER_FRAGMENT, .nir = make_fs_nir(),
             .robustness = &vk_robustness_disabled},
         };
         struct vk_shader *iout[3] = {0};
         const struct vk_render_pass_state rp = {
            .color_attachment_count = 1,
            .color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM},
         };
         const struct vk_color_blend_state cb = {
            .attachment_count = 1,
            .color_write_enables = 1,
            .attachments = {{.write_mask = 15}},
         };
         const struct vk_graphics_pipeline_state st = {.rp = &rp, .cb = &cb};
         struct hk_apple9_graphics_key ikey;
         hk_apple9_graphics_key(&ikey, &st);
         CHECK(hk_apple9_compile_graphics(dev, 3, iinfos, NULL, &ikey, NULL,
                                          NULL, iout) == VK_SUCCESS);
         struct hk_api_shader *it = container_of(iout[0], struct hk_api_shader, vk);
         struct hk_api_shader *im = container_of(iout[1], struct hk_api_shader, vk);
         struct hk_api_shader *if_ = container_of(iout[2], struct hk_api_shader, vk);
         struct hk_api_shader *int_ = hk_api_shader_native(it);
         struct hk_api_shader *inm = hk_api_shader_native(im);
         CHECK(int_ && int_->variants[0].info.apple9_native.reads_num_workgroups);
         struct agx_apple9_mesh_state_parameters sp = {
            .layout = &inm->variants[HK_MESH_VARIANT_MAIN].info.apple9_native.layout,
            .threads = 32,
            .has_object_stage = true,
            .object_reads_num_workgroups = true,
            .task_payload_size_B = 64,
         };
         uint32_t sw[AGX_APPLE9_MESH_STATE_WORDS];
         CHECK(agx_apple9_mesh_state_build(sw, &sp));
         CHECK(sw[5] == 0x01000040u);
         destroy_pair(dev, it, im, if_);
      }

      /* Public VK_EXT_shader_object binary compatibility across logical-off ->
       * logical-on opens sharing the same physical shaderBinaryUUID: serialize
       * an ordinary compute shader with physical-on / logical-off and import
       * it on logical-on. */
      {
         pdev->dev.params.features = DRM_ASAHI_FEATURE_NATIVE_MESH;
         dev->dev.params.features = 0;
         dev->vk.robustness_state = vk_robustness_disabled;
         CHECK(hk_apple9_native_mesh_available(pdev) &&
               !hk_apple9_native_mesh_available_device(dev));
         nir_builder cb = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &apple9_nir_options, "cs_compat");
         cb.shader->info.workgroup_size[0] = 1;
         cb.shader->info.workgroup_size[1] = 1;
         cb.shader->info.workgroup_size[2] = 1;
         struct vk_shader_compile_info cinfo = {
            .stage = MESA_SHADER_COMPUTE,
            .nir = cb.shader,
            .robustness = &vk_robustness_disabled,
         };
         struct vk_shader *cs_vk = NULL;
         CHECK(hk_device_shader_ops.compile(&dev->vk, 1, &cinfo, NULL, NULL,
                                            NULL, &cs_vk) == VK_SUCCESS);
         struct blob cblob;
         blob_init(&cblob);
         CHECK(cs_vk->ops->serialize(&dev->vk, cs_vk, &cblob));
         hk_api_shader_destroy(&dev->vk, cs_vk, NULL);

          dev->dev.params.features = DRM_ASAHI_FEATURE_NATIVE_MESH;
         CHECK(hk_apple9_native_mesh_available_device(dev));
         struct blob_reader cr;
         struct vk_shader *cs_imp = NULL;
         blob_reader_init(&cr, cblob.data, cblob.size);
         CHECK(hk_device_shader_ops.deserialize(&dev->vk, &cr, 0, NULL,
                                                &cs_imp) == VK_SUCCESS);
         CHECK(cs_imp && cs_imp->stage == MESA_SHADER_COMPUTE);
         hk_api_shader_destroy(&dev->vk, cs_imp, NULL);
         blob_finish(&cblob);

         /* Reverse direction (logical-on -> logical-off sharing the same
          * physical shaderBinaryUUID): export a Task + Mesh + FS set carrying
          * optional native + task-bridge leaves on logical-on, then import on
          * logical-off. Import MUST succeed with native leaves stripped and
          * zero BO leaks, while physical-off still fails closed. */
         unsigned base_bos = live_bos;
         compile_pair(dev, 32, 2048, 0, 4, false, false, &t, &m, &f);
         CHECK(hk_api_shader_native(t) && hk_api_shader_task_bridge(t));
         CHECK(hk_api_shader_native(m) && hk_api_shader_task_bridge(m));
         CHECK(hk_api_shader_native(f) && hk_api_shader_task_bridge(f));
         struct blob blobs[3];
         struct hk_api_shader *srcs[3] = {t, m, f};
         for (unsigned si = 0; si < 3; ++si) {
            blob_init(&blobs[si]);
            CHECK(srcs[si]->vk.ops->serialize(&dev->vk, &srcs[si]->vk,
                                              &blobs[si]));
         }
         destroy_pair(dev, t, m, f);

         dev->dev.params.features = 0;
         CHECK(hk_apple9_native_mesh_available(pdev) &&
               !hk_apple9_native_mesh_available_device(dev));
         for (unsigned si = 0; si < 3; ++si) {
            struct blob_reader r;
            struct vk_shader *imp = NULL;
            blob_reader_init(&r, blobs[si].data, blobs[si].size);
            CHECK(hk_device_shader_ops.deserialize(&dev->vk, &r, 0, NULL,
                                                   &imp) == VK_SUCCESS);
            CHECK(imp && r.current == r.end && !r.overrun);
            struct hk_api_shader *api = container_of(imp, struct hk_api_shader, vk);
            CHECK(!hk_api_shader_native(api) && !hk_api_shader_task_bridge(api));
            hk_api_shader_destroy(&dev->vk, imp, NULL);
         }
         CHECK(live_bos == base_bos);

         /* Physical-off (different shaderBinaryUUID) still rejects native leaves. */
         pdev->dev.params.features = 0;
         for (unsigned si = 0; si < 3; ++si) {
            struct blob_reader r;
            struct vk_shader *imp = NULL;
            blob_reader_init(&r, blobs[si].data, blobs[si].size);
            CHECK(hk_device_shader_ops.deserialize(&dev->vk, &r, 0, NULL,
                                                   &imp) ==
                  VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
            CHECK(!imp);
            blob_finish(&blobs[si]);
         }
         pdev->dev.params.features = DRM_ASAHI_FEATURE_NATIVE_MESH;
         dev->dev.params.features = DRM_ASAHI_FEATURE_NATIVE_MESH;

         /* Retained non-native companion (apple9_fs_native_per_vertex) MUST
          * remain uploaded and executable after logical-on -> logical-off
          * binary import, even while optional native leaves are stripped. */
         {
            nir_builder fb = nir_builder_init_simple_shader(
               MESA_SHADER_FRAGMENT, &apple9_nir_options, "fs_pv_compat");
            fb.shader->info.internal = false;
            fb.shader->info.separate_shader = true;
            nir_def *bary = nir_load_barycentric_coord_pixel(
               &fb, 32, .interp_mode = INTERP_MODE_SMOOTH);
            nir_def *col = nir_pad_vec4(&fb, bary);
            nir_store_output(
               &fb, col, nir_imm_int(&fb, 0), .write_mask = 15,
               .src_type = nir_type_float32,
               .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
            nir_shader_gather_info(fb.shader, nir_shader_get_entrypoint(fb.shader));
            struct vk_shader_compile_info finfo = {
               .stage = MESA_SHADER_FRAGMENT,
               .nir = fb.shader,
               .robustness = &vk_robustness_disabled,
            };
            struct vk_shader *fs_vk = NULL;
            CHECK(hk_device_shader_ops.compile(&dev->vk, 1, &finfo, NULL, NULL,
                                               NULL, &fs_vk) == VK_SUCCESS);
            struct hk_api_shader *fs_src =
               container_of(fs_vk, struct hk_api_shader, vk);
            CHECK(fs_src->apple9_fs_native_per_vertex);
            CHECK(fs_src->apple9_fs_native_per_vertex->variants[0].code_size > 0);
            CHECK(fs_src->apple9_fs_native_per_vertex->variants[0].apple9_body);
            struct blob fblob;
            blob_init(&fblob);
            CHECK(fs_vk->ops->serialize(&dev->vk, fs_vk, &fblob));
            hk_api_shader_destroy(&dev->vk, fs_vk, NULL);

            dev->dev.params.features = 0;
            struct blob_reader fr;
            struct vk_shader *fs_imp_vk = NULL;
            blob_reader_init(&fr, fblob.data, fblob.size);
            CHECK(hk_device_shader_ops.deserialize(&dev->vk, &fr, 0, NULL,
                                                   &fs_imp_vk) == VK_SUCCESS);
            CHECK(fs_imp_vk && fr.current == fr.end && !fr.overrun);
            struct hk_api_shader *fs_imp =
               container_of(fs_imp_vk, struct hk_api_shader, vk);
            CHECK(fs_imp->variants[0].code_size > 0);
            CHECK(fs_imp->apple9_fs_native_per_vertex);
            CHECK(fs_imp->apple9_fs_native_per_vertex->variants[0].code_size > 0);
            CHECK(fs_imp->apple9_fs_native_per_vertex->variants[0].apple9_body);
            CHECK(!hk_api_shader_native(fs_imp));
            hk_api_shader_destroy(&dev->vk, fs_imp_vk, NULL);
            blob_finish(&fblob);
            dev->dev.params.features = DRM_ASAHI_FEATURE_NATIVE_MESH;
         }
          CHECK(live_bos == base_bos);
       }

       /* G7 + G9 + G10 end-to-end: compile 3 completely independent ESO shaders
        * (standalone TASK with 64 B payload, standalone MESH with 32 B payload +
        * gl_NumWorkGroups, standalone FS with state==NULL), roundtrip-serialize
        * all 3 independently, and verify decoupled native routing + VDM recording
        * under direct, indirect 0x72000600, conditional rendering, and mesh
        * queries (plus fail-closed on unsupported non-mesh stats). */
       {
          dev->vk.enabled_features.conditionalRendering = true;
          dev->vk.enabled_features.meshShaderQueries = true;
          dev->vk.enabled_features.pipelineStatisticsQuery = true;

          struct vk_shader_compile_info t_info = {
             .stage = MESA_SHADER_TASK,
             .nir = make_task_nir(32, 64, 0, 2, false),
             .robustness = &vk_robustness_disabled,
          };
          struct vk_shader_compile_info m_info = {
             .stage = MESA_SHADER_MESH,
             .nir = make_mesh_nir(32, true),
             .robustness = &vk_robustness_disabled,
          };
          struct vk_shader_compile_info f_info = {
             .stage = MESA_SHADER_FRAGMENT,
             .nir = make_fs_nir(),
             .robustness = &vk_robustness_disabled,
          };
          struct vk_shader *t_vk = NULL, *m_vk = NULL, *f_vk = NULL;
          CHECK(hk_apple9_compile_graphics(dev, 1, &t_info, NULL, NULL, NULL,
                                           NULL, &t_vk) == VK_SUCCESS);
          CHECK(hk_apple9_compile_graphics(dev, 1, &m_info, NULL, NULL, NULL,
                                           NULL, &m_vk) == VK_SUCCESS);
          CHECK(hk_apple9_compile_graphics(dev, 1, &f_info, NULL, NULL, NULL,
                                           NULL, &f_vk) == VK_SUCCESS);
          struct hk_api_shader *t_eso =
             container_of(t_vk, struct hk_api_shader, vk);
          struct hk_api_shader *m_eso =
             container_of(m_vk, struct hk_api_shader, vk);
          struct hk_api_shader *f_eso =
             container_of(f_vk, struct hk_api_shader, vk);

          struct hk_api_shader *t_rt = roundtrip_shader(dev, t_eso);
          struct hk_api_shader *m_rt = roundtrip_shader(dev, m_eso);
          struct hk_api_shader *f_rt = roundtrip_shader(dev, f_eso);

          struct hk_api_shader *nt = hk_api_shader_native(t_rt);
          struct hk_api_shader *nm = hk_api_shader_native(m_rt);
          CHECK(nt && nm);
          CHECK(nt->apple9_native_decoupled && nm->apple9_native_decoupled);
          CHECK(memcmp(nt->apple9_native_pair_id, nm->apple9_native_pair_id,
                       sizeof(nt->apple9_native_pair_id)) != 0);
          CHECK(nt->variants[0].info.apple9_native.key.payload_data_offset_B == 16);
          CHECK(nm->variants[HK_MESH_VARIANT_MAIN].info.apple9_native.key.payload_data_offset_B == 16);
          CHECK(nt->variants[0].info.apple9_native.cond_render_guard);
          CHECK(nt->variants[0].info.apple9_native.query_instrumented);
          CHECK(nm->variants[HK_MESH_VARIANT_MAIN].info.apple9_native.query_instrumented);

          cmd->state.gfx.shaders[MESA_SHADER_TASK] = t_rt;
          cmd->state.gfx.shaders[MESA_SHADER_MESH] = m_rt;
          cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f_rt;
          const uint32_t g8[3] = {8, 1, 1};
          CHECK(hk_apple9_select_native_mesh_route(cmd, g8, 0) ==
                HK_APPLE9_MESH_ROUTE_NATIVE);
          CHECK(hk_apple9_select_native_mesh_route(cmd, NULL, 0) ==
                HK_APPLE9_MESH_ROUTE_NATIVE);
          CHECK(hk_apple9_select_native_mesh_route(cmd, NULL, 0x1000) ==
                HK_APPLE9_MESH_ROUTE_NATIVE);
          /* G9: Conditional rendering now routes natively on guarded OBJECT
           * for direct, indirect, AND IndirectCountEXT. */
          cmd->state.cond_render.active = true;
          cmd->state.cond_render.predicate = 0x90000;
          CHECK(hk_apple9_select_native_mesh_route(cmd, g8, 0) ==
                HK_APPLE9_MESH_ROUTE_NATIVE);
          CHECK(hk_apple9_select_native_mesh_route(cmd, NULL, 0) ==
                HK_APPLE9_MESH_ROUTE_NATIVE);
          CHECK(hk_apple9_select_native_mesh_route(cmd, NULL, 0x1000) ==
                HK_APPLE9_MESH_ROUTE_NATIVE);
          cmd->state.cond_render.active = false;
          /* G10: Mesh primitives generated + task/mesh/clip/fs stats stay native. */
          cmd->state.gfx.mesh_pg_query = 0xa0000;
          cmd->state.gfx.descriptors.root.draw.pipeline_stats_flags =
             VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT |
             VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT |
             VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
             VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
             VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
          CHECK(hk_apple9_select_native_mesh_route(cmd, g8, 0) ==
                HK_APPLE9_MESH_ROUTE_NATIVE);
          CHECK(hk_apple9_select_native_mesh_route(cmd, NULL, 0x1000) ==
                HK_APPLE9_MESH_ROUTE_NATIVE);
          cmd->state.gfx.descriptors.root.draw.pipeline_stats_flags =
             VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT;
          CHECK(hk_apple9_select_native_mesh_route(cmd, g8, 0) ==
                HK_APPLE9_MESH_ROUTE_EMULATED);
          cmd->state.gfx.descriptors.root.draw.pipeline_stats_flags = 0;
          cmd->state.gfx.mesh_pg_query = 0;

          check_vdm_recording(dev, t_rt, m_rt, f_rt, g8, 0, 32, 1);
          check_indirect_count_recording(dev, t_rt, m_rt, f_rt);

          destroy_pair(dev, t_rt, m_rt, f_rt);
          destroy_pair(dev, t_eso, m_eso, f_eso);
          dev->vk.enabled_features.conditionalRendering = false;
          dev->vk.enabled_features.meshShaderQueries = false;
          dev->vk.enabled_features.pipelineStatisticsQuery = false;
       }

       /* GPL fast_lib pre-raster library (vk_pipeline_flags_init strips
        * LIBRARY_BIT from state->pipeline_flags, leaving ds/cal/cb/ms == NULL)
        * + standalone FS library reading perprimitiveEXT (VAR0) via flat
        * companion leaf, plus interpolation-group mismatch fail-closed check. */
       {
          nir_builder mb = nir_builder_init_simple_shader(
             MESA_SHADER_MESH, &apple9_nir_options, "gpl_prim_mesh");
          mb.shader->info.workgroup_size[0] = 4;
          mb.shader->info.workgroup_size[1] = 1;
          mb.shader->info.workgroup_size[2] = 1;
          mb.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
          mb.shader->info.mesh.max_vertices_out = 4;
          mb.shader->info.mesh.max_primitives_out = 2;
          nir_set_vertex_and_primitive_count(&mb, nir_imm_int(&mb, 4),
                                             nir_imm_int(&mb, 2),
                                             nir_imm_int(&mb, 0));
          nir_def *lane = nir_load_local_invocation_index(&mb);
          nir_store_per_vertex_output(
             &mb, nir_imm_vec4(&mb, 0.0f, 0.0f, 0.0f, 1.0f), lane,
             nir_imm_int(&mb, 0), .write_mask = 0xf,
             .src_type = nir_type_float32,
             .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
          nir_store_per_vertex_output(
             &mb, nir_imm_vec4(&mb, 1.0f, 0.0f, 0.0f, 1.0f), lane,
             nir_imm_int(&mb, 0), .write_mask = 0xf,
             .src_type = nir_type_float32,
             .io_semantics = {.location = VARYING_SLOT_VAR1, .num_slots = 1});
          nir_push_if(&mb, nir_ult_imm(&mb, lane, 2));
          nir_store_per_primitive_output(
             &mb, nir_imm_ivec3(&mb, 0, 1, 2), lane, nir_imm_int(&mb, 0),
             .write_mask = 0x7, .src_type = nir_type_uint32,
             .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                              .num_slots = 1});
          nir_store_per_primitive_output(
             &mb, nir_imm_vec4(&mb, 0.0f, 0.0f, 1.0f, 1.0f), lane,
             nir_imm_int(&mb, 0), .write_mask = 0xf,
             .src_type = nir_type_float32,
             .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
          nir_pop_if(&mb, NULL);
          mb.shader->info.outputs_written =
             VARYING_BIT_POS | VARYING_BIT_VAR(0) | VARYING_BIT_VAR(1) |
             VARYING_BIT_PRIMITIVE_INDICES;
          mb.shader->info.per_primitive_outputs =
             VARYING_BIT_VAR(0) | VARYING_BIT_PRIMITIVE_INDICES;
          mb.shader->info.io_lowered = true;

          nir_builder fb = nir_builder_init_simple_shader(
             MESA_SHADER_FRAGMENT, &apple9_nir_options, "gpl_prim_fs");
          nir_def *pcol = nir_load_per_primitive_input(
             &fb, 4, 32, nir_imm_int(&fb, 0), .dest_type = nir_type_float32,
             .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
          nir_store_output(
             &fb, pcol, nir_imm_int(&fb, 0), .write_mask = 0xf,
             .src_type = nir_type_float32,
             .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
          fb.shader->info.inputs_read = VARYING_BIT_VAR(0);
          fb.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
          fb.shader->info.io_lowered = true;
          fb.shader->info.internal = false;

          nir_builder fb_bad = nir_builder_init_simple_shader(
             MESA_SHADER_FRAGMENT, &apple9_nir_options, "gpl_flat_mismatch_fs");
          nir_def *flat_v1 = nir_load_input(
             &fb_bad, 4, 32, nir_imm_int(&fb_bad, 0),
             .dest_type = nir_type_float32,
             .io_semantics = {.location = VARYING_SLOT_VAR1, .num_slots = 1});
          nir_store_output(
             &fb_bad, flat_v1, nir_imm_int(&fb_bad, 0), .write_mask = 0xf,
             .src_type = nir_type_float32,
             .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
          fb_bad.shader->info.inputs_read = VARYING_BIT_VAR(1);
          fb_bad.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
          fb_bad.shader->info.io_lowered = true;
          fb_bad.shader->info.internal = false;

          const struct vk_rasterization_state rs_fill = {
             .polygon_mode = VK_POLYGON_MODE_FILL,
          };
          const struct vk_render_pass_state rp = {
             .color_attachment_count = 1,
             .color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM},
          };
          const struct vk_color_blend_state cb = {
             .attachment_count = 1,
             .color_write_enables = 1,
             .attachments = {{.write_mask = 15}},
          };
          const struct vk_graphics_pipeline_state prerast_state = {
             .rs = &rs_fill,
          };
          /* Combined PRE_RASTER | FOI library (cb/ms/cal all present, no FS)
           * must still compile decoupled and match the pre-raster cache role. */
          const struct vk_multisample_state ms = {
             .rasterization_samples = VK_SAMPLE_COUNT_1_BIT,
             .sample_mask = 0x1,
          };
          const struct vk_render_pass_state cal_rp = rp;
          const struct vk_color_attachment_location_state cal = {
             .color_map = {0},
          };
          const struct vk_graphics_pipeline_state prerast_foi_state = {
             .rs = &rs_fill,
             .rp = &cal_rp,
             .cb = &cb,
             .ms = &ms,
             .cal = &cal,
          };
          const struct vk_graphics_pipeline_state fs_state = {
             .rp = &rp,
             .cb = &cb,
          };
          blake3_hash h_mesh_only, h_mesh_foi, h_mesh_fs;
          hk_device_shader_ops.hash_state(
             &pdev->vk, &prerast_state, &dev->vk.enabled_features,
             VK_SHADER_STAGE_MESH_BIT_EXT, h_mesh_only);
          hk_device_shader_ops.hash_state(
             &pdev->vk, &prerast_foi_state, &dev->vk.enabled_features,
             VK_SHADER_STAGE_MESH_BIT_EXT, h_mesh_foi);
          hk_device_shader_ops.hash_state(
             &pdev->vk, &prerast_foi_state, &dev->vk.enabled_features,
             VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
             h_mesh_fs);
          CHECK(memcmp(h_mesh_foi, h_mesh_fs, sizeof(h_mesh_foi)) != 0);
          (void)h_mesh_only;

          nir_shader *mb_foi_nir = nir_shader_clone(NULL, mb.shader);
          struct vk_shader_compile_info m_info = {
             .stage = MESA_SHADER_MESH,
             .nir = mb.shader,
             .robustness = &vk_robustness_disabled,
          };
          struct vk_shader_compile_info m_foi_info = {
             .stage = MESA_SHADER_MESH,
             .nir = mb_foi_nir,
             .robustness = &vk_robustness_disabled,
          };
          struct vk_shader_compile_info f_info = {
             .stage = MESA_SHADER_FRAGMENT,
             .nir = fb.shader,
             .robustness = &vk_robustness_disabled,
          };
          struct vk_shader_compile_info f_bad_info = {
             .stage = MESA_SHADER_FRAGMENT,
             .nir = fb_bad.shader,
             .robustness = &vk_robustness_disabled,
          };
          struct vk_shader *m_vk = NULL, *m_foi_vk = NULL, *f_vk = NULL,
                           *f_bad_vk = NULL;
          CHECK(hk_apple9_compile_graphics(dev, 1, &m_info, &prerast_state,
                                           NULL, NULL, NULL, &m_vk) == VK_SUCCESS);
          CHECK(hk_apple9_compile_graphics(dev, 1, &m_foi_info,
                                           &prerast_foi_state, NULL, NULL, NULL,
                                           &m_foi_vk) == VK_SUCCESS);
          CHECK(hk_apple9_compile_graphics(dev, 1, &f_info, &fs_state,
                                           NULL, NULL, NULL, &f_vk) == VK_SUCCESS);
          CHECK(hk_apple9_compile_graphics(dev, 1, &f_bad_info, &fs_state,
                                           NULL, NULL, NULL, &f_bad_vk) == VK_SUCCESS);
          struct hk_api_shader *m_gpl = container_of(m_vk, struct hk_api_shader, vk);
          struct hk_api_shader *m_foi = container_of(m_foi_vk, struct hk_api_shader, vk);
          struct hk_api_shader *f_gpl = container_of(f_vk, struct hk_api_shader, vk);
          struct hk_api_shader *f_bad = container_of(f_bad_vk, struct hk_api_shader, vk);
          CHECK(hk_api_shader_native(m_gpl) &&
                hk_api_shader_native(m_gpl)->apple9_native_decoupled);
          CHECK(hk_api_shader_native(m_foi) &&
                hk_api_shader_native(m_foi)->apple9_native_decoupled);
          CHECK(f_gpl->variants[0].info.fs.reads_emulated_primitive_inputs);
          CHECK(f_gpl->apple9_fs_native_per_vertex &&
                !f_gpl->apple9_fs_native_per_vertex->variants[0].info.fs.reads_emulated_primitive_inputs);
          cmd->state.gfx.shaders[MESA_SHADER_TASK] = NULL;
          cmd->state.gfx.shaders[MESA_SHADER_MESH] = m_gpl;
          cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f_gpl;
          const uint32_t g1[3] = {1, 1, 1};
          CHECK(hk_apple9_select_native_mesh_route(cmd, g1, 0) ==
                HK_APPLE9_MESH_ROUTE_NATIVE);
          cmd->state.gfx.shaders[MESA_SHADER_MESH] = m_foi;
          CHECK(hk_apple9_select_native_mesh_route(cmd, g1, 0) ==
                HK_APPLE9_MESH_ROUTE_NATIVE);
          cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f_bad;
          CHECK(hk_apple9_select_native_mesh_route(cmd, g1, 0) ==
                HK_APPLE9_MESH_ROUTE_EMULATED);
          hk_api_shader_destroy(&dev->vk, &f_bad->vk, NULL);
          hk_api_shader_destroy(&dev->vk, &f_gpl->vk, NULL);
          hk_api_shader_destroy(&dev->vk, &m_foi->vk, NULL);
          hk_api_shader_destroy(&dev->vk, &m_gpl->vk, NULL);
       }

       /* Taskless mesh with unreachable load_task_payload
        * (misc.payload_not_accessed):
        * 1) Monolithic pipeline strips payload and compiles taskless native.
        * 2) Standalone ESO with NO_TASK_SHADER_BIT_EXT strips payload and
        *    compiles taskless decoupled native (not OBJECT payload ABI).
        * 3) Standalone ESO without NO_TASK_SHADER_BIT_EXT keeps OBJECT payload
        *    ABI for decoupled task pairing. */
       {
          nir_builder mb = nir_builder_init_simple_shader(
             MESA_SHADER_MESH, &apple9_nir_options, "payload_not_accessed");
          mb.shader->info.workgroup_size[0] = 1;
          mb.shader->info.workgroup_size[1] = 1;
          mb.shader->info.workgroup_size[2] = 1;
          mb.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
          mb.shader->info.mesh.max_vertices_out = 3;
          mb.shader->info.mesh.max_primitives_out = 1;
          mb.shader->info.task_payload_size = 4;
          nir_def *never = nir_ieq_imm(
             &mb, nir_channel(&mb, nir_load_workgroup_id(&mb), 0), 0xffffffffu);
          nir_push_if(&mb, never);
          nir_def *pv_then = nir_load_task_payload(&mb, 1, 32,
                                                   nir_imm_int(&mb, 0),
                                                   .align_mul = 4);
          nir_push_else(&mb, NULL);
          nir_def *pv_else = nir_imm_float(&mb, 0.0f);
          nir_pop_if(&mb, NULL);
          nir_def *pv = nir_if_phi(&mb, pv_then, pv_else);
          nir_set_vertex_and_primitive_count(&mb, nir_imm_int(&mb, 3),
                                             nir_imm_int(&mb, 1),
                                             nir_imm_int(&mb, 0));
          for (unsigned v = 0; v < 3; ++v) {
             nir_store_per_vertex_output(
                &mb, nir_vec4(&mb, pv, nir_imm_float(&mb, 0.0f),
                              nir_imm_float(&mb, 0.0f), nir_imm_float(&mb, 1.0f)),
                nir_imm_int(&mb, v), nir_imm_int(&mb, 0), .write_mask = 0xf,
                .src_type = nir_type_float32,
                .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
          }
          nir_store_per_primitive_output(
             &mb, nir_imm_ivec3(&mb, 0, 1, 2), nir_imm_int(&mb, 0),
             nir_imm_int(&mb, 0), .write_mask = 0x7, .src_type = nir_type_uint32,
             .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                              .num_slots = 1});
          mb.shader->info.outputs_written =
             VARYING_BIT_POS | VARYING_BIT_PRIMITIVE_INDICES;
          mb.shader->info.per_primitive_outputs = VARYING_BIT_PRIMITIVE_INDICES;
          mb.shader->info.io_lowered = true;

          nir_shader *eso_notask_nir = nir_shader_clone(NULL, mb.shader);
          nir_shader *eso_task_nir = nir_shader_clone(NULL, mb.shader);

          const struct vk_render_pass_state rp = {
             .color_attachment_count = 1,
             .color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM},
          };
          const struct vk_color_blend_state cb = {
             .attachment_count = 1,
             .color_write_enables = 1,
             .attachments = {{.write_mask = 15}},
          };
          const struct vk_graphics_pipeline_state st = {.rp = &rp, .cb = &cb};
          struct vk_shader_compile_info infos[2] = {
             {.stage = MESA_SHADER_MESH, .nir = mb.shader,
              .robustness = &vk_robustness_disabled},
             {.stage = MESA_SHADER_FRAGMENT, .nir = make_fs_nir(),
              .robustness = &vk_robustness_disabled},
          };
          struct vk_shader *out[2] = {0};
          CHECK(hk_apple9_compile_graphics(dev, 2, infos, &st, NULL, NULL, NULL,
                                           out) == VK_SUCCESS);
          struct hk_api_shader *m_pna = container_of(out[0], struct hk_api_shader, vk);
          struct hk_api_shader *f_pna = container_of(out[1], struct hk_api_shader, vk);
          CHECK(hk_api_shader_native(m_pna) != NULL);
          CHECK(!hk_api_shader_native(m_pna)->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_object);
          cmd->state.gfx.shaders[MESA_SHADER_TASK] = NULL;
          cmd->state.gfx.shaders[MESA_SHADER_MESH] = m_pna;
          cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f_pna;
          const uint32_t g1[3] = {1, 1, 1};
          CHECK(hk_apple9_select_native_mesh_route(cmd, g1, 0) ==
                HK_APPLE9_MESH_ROUTE_NATIVE);

          /* Standalone ESO with NO_TASK_SHADER_BIT_EXT -> taskless decoupled. */
          struct vk_shader_compile_info eso_notask_info = {
             .stage = MESA_SHADER_MESH,
             .flags = VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT,
             .nir = eso_notask_nir,
             .robustness = &vk_robustness_disabled,
          };
          struct vk_shader *eso_notask_vk = NULL;
          CHECK(hk_apple9_compile_graphics(dev, 1, &eso_notask_info, NULL, NULL,
                                           NULL, NULL, &eso_notask_vk) ==
                VK_SUCCESS);
          struct hk_api_shader *m_notask =
             container_of(eso_notask_vk, struct hk_api_shader, vk);
          struct hk_api_shader *nm_notask = hk_api_shader_native(m_notask);
          CHECK(nm_notask && nm_notask->apple9_native_decoupled);
          CHECK(!nm_notask->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_object);
          cmd->state.gfx.shaders[MESA_SHADER_MESH] = m_notask;
          CHECK(hk_apple9_select_native_mesh_route(cmd, g1, 0) ==
                HK_APPLE9_MESH_ROUTE_NATIVE);

          /* Standalone ESO without NO_TASK_SHADER_BIT_EXT -> OBJECT payload ABI. */
          struct vk_shader_compile_info eso_task_info = {
             .stage = MESA_SHADER_MESH,
             .nir = eso_task_nir,
             .robustness = &vk_robustness_disabled,
          };
          struct vk_shader *eso_task_vk = NULL;
          CHECK(hk_apple9_compile_graphics(dev, 1, &eso_task_info, NULL, NULL,
                                           NULL, NULL, &eso_task_vk) ==
                VK_SUCCESS);
          struct hk_api_shader *m_task =
             container_of(eso_task_vk, struct hk_api_shader, vk);
          struct hk_api_shader *nm_task = hk_api_shader_native(m_task);
          CHECK(nm_task && nm_task->apple9_native_decoupled);
          CHECK(nm_task->variants[HK_MESH_VARIANT_MAIN].info.mesh.native_object);

          hk_api_shader_destroy(&dev->vk, &m_task->vk, NULL);
          hk_api_shader_destroy(&dev->vk, &m_notask->vk, NULL);
          hk_api_shader_destroy(&dev->vk, &f_pna->vk, NULL);
          hk_api_shader_destroy(&dev->vk, &m_pna->vk, NULL);
       }
    }

   free(cmd);
   simple_mtx_destroy(&pdev->debug_compile_lock);
   hk_apple9_shader_caches_finish(dev);
   hk_apple9_shader_caches_destroy_locks(dev);
   hk_apple9_bodies_finish(dev);
   simple_mtx_destroy(&dev->apple9_bodies.lock);
   simple_mtx_destroy(&dev->dev.apple9_entry_back_lock);
   simple_mtx_destroy(&dev->dev.apple9_entry_lock);
   test_reset_usc_heap(dev);
   hk_device_finish_usc_heap(dev);
   CHECK(live_bos == 0);
   free(dev);
   free(pdev);
   glsl_type_singleton_decref();
   printf("PASS (%s)\n", mode);
   return 0;
}
