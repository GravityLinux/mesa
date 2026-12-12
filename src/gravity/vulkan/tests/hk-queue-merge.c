/* SPDX-License-Identifier: MIT
 * Host unit tests for inter-command-buffer VDM/CDM merging and submit sync
 * invariants in hk_queue_submit().
 */
#include "../hk_cmd_buffer.h"
#include "../hk_cmd_draw_priv.h"
#include "../hk_descriptor_set.h"
#include "../hk_descriptor_set_layout.h"
#include "../hk_device.h"
#include "../hk_entrypoints.h"
#include "../hk_image.h"
#include "../hk_image_view.h"
#include "../hk_queue.h"
#include "../hk_shader_priv.h"
#include "libagx_dgc.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_drm_syncobj.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include <errno.h>

#define CHECK(c)                                                               \
   do {                                                                        \
      if (!(c)) {                                                              \
         fprintf(stderr, "%s:%u: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct recorded_cmd {
   struct drm_asahi_cmd_header hdr;
   union {
      struct drm_asahi_cmd_render render;
      struct drm_asahi_cmd_compute compute;
   };
};

static struct recorded_cmd recorded[64];
static unsigned recorded_count;
static unsigned submit_calls;
static unsigned transfer_calls;
static bool fail_submit, fail_transfer;

static int
mock_submit(struct agx_device *dev, struct drm_asahi_submit *submit)
{
   (void)dev;
   submit_calls++;
   if (fail_submit) {
      errno = EIO;
      return -1;
   }
   const uint8_t *p = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   const uint8_t *end = p + submit->cmdbuf_size;
   while (p < end) {
      CHECK(recorded_count < ARRAY_SIZE(recorded));
      struct recorded_cmd *dst = &recorded[recorded_count++];
      memset(dst, 0, sizeof(*dst));
      memcpy(&dst->hdr, p, sizeof(dst->hdr));
      p += sizeof(dst->hdr);
      if (dst->hdr.cmd_type == DRM_ASAHI_CMD_RENDER) {
         CHECK(dst->hdr.size == sizeof(dst->render));
         memcpy(&dst->render, p, sizeof(dst->render));
      } else {
         CHECK(dst->hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE);
         CHECK(dst->hdr.size == sizeof(dst->compute));
         memcpy(&dst->compute, p, sizeof(dst->compute));
      }
      p += dst->hdr.size;
   }
   return 0;
}

static int
mock_syncobj_transfer(struct agx_device *dev, uint32_t dst_handle,
                      uint64_t dst_point, uint32_t src_handle,
                      uint64_t src_point, uint32_t flags)
{
   (void)dev;
   (void)dst_handle;
   (void)dst_point;
   (void)src_handle;
   (void)src_point;
   (void)flags;
   transfer_calls++;
   if (fail_transfer) {
      errno = EIO;
      return -1;
   }
   return 0;
}

struct agx_bo *__wrap_agx_bo_create(struct agx_device *, size_t, unsigned,
                                    enum agx_bo_flags, const char *);
void __wrap_agx_bo_unreference(struct agx_device *, struct agx_bo *);
int __wrap_drmSyncobjQuery(int, uint32_t *, uint64_t *, uint32_t);

static unsigned live_bos, live_main_bos, live_ctx_bos;
static unsigned main_alloc_seq, ctx_alloc_seq;
static struct agx_bo *last_alloc_main_bo, *last_alloc_ctx_bo;
static uint64_t mock_completed_timeline;

int
__wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                       uint32_t handle_count)
{
   (void)fd;
   (void)handles;
   for (uint32_t i = 0; i < handle_count; ++i)
      points[i] = mock_completed_timeline;
   return 0;
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned alignment,
                     enum agx_bo_flags flags, const char *label)
{
   (void)alignment;
   (void)label;
   struct agx_bo *bo = calloc(1, sizeof(*bo));
   CHECK(bo);
   bo->va = calloc(1, sizeof(*bo->va));
   bo->_map = calloc(1, size);
   CHECK(bo->va && bo->_map);
   bo->dev = dev;
   bo->size = size;
   bo->flags = flags;
   bo->refcnt = 1;
   if (flags & AGX_BO_CONTEXT) {
      bo->va->addr = AGX_APPLE9_RENDER_CONTEXT_BASE + 0x10000000ull +
                     (++ctx_alloc_seq) * 0x100000ull;
      live_ctx_bos++;
      last_alloc_ctx_bo = bo;
   } else {
      bo->va->addr = 0x200000000ull + (++main_alloc_seq) * 0x100000ull;
      live_main_bos++;
      last_alloc_main_bo = bo;
   }
   live_bos++;
   return bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   if (!bo)
      return;
   CHECK(bo->refcnt == 1);
   if (bo->flags & AGX_BO_CONTEXT) {
      if (last_alloc_ctx_bo == bo)
         last_alloc_ctx_bo = NULL;
      live_ctx_bos--;
   } else {
      if (last_alloc_main_bo == bo)
         last_alloc_main_bo = NULL;
      live_main_bos--;
   }
   free(bo->_map);
   free(bo->va);
   free(bo);
   live_bos--;
}

struct hk_bg_eot __wrap_hk_apple9_build_bg_eot(
   struct hk_cmd_buffer *cmd, struct hk_rendering_state *render, bool store,
   bool partial, bool incomplete);
struct hk_bg_eot
__wrap_hk_apple9_build_bg_eot(struct hk_cmd_buffer *cmd,
                              struct hk_rendering_state *render, bool store,
                              bool partial, bool incomplete)
{
   (void)cmd;
   (void)render;
   (void)store;
   (void)partial;
   (void)incomplete;
   return (struct hk_bg_eot){0};
}

struct test_env {
   struct hk_device *dev;
   struct hk_queue *queue;
   uint64_t next_vdm_addr;
   uint64_t next_cdm_addr;
};

static void
env_init(struct test_env *e)
{
   memset(e, 0, sizeof(*e));
   e->dev = calloc(1, sizeof(*e->dev));
   e->queue = calloc(1, sizeof(*e->queue));
   CHECK(e->dev && e->queue);
   e->dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   e->dev->vk.alloc = *vk_default_allocator();
   e->dev->dev.fd = -1;
   e->dev->dev.chip = AGX_CHIP_G16G;
   e->dev->dev.params.max_commands_per_submission = 64;
   e->dev->dev.params.features = DRM_ASAHI_FEATURE_FRAGMENT_BARRIER |
                                 DRM_ASAHI_FEATURE_FEW_PRIMITIVES;
   e->dev->dev.ops.submit = mock_submit;
   e->dev->dev.ops.syncobj_transfer = mock_syncobj_transfer;

   e->queue->vk.base.type = VK_OBJECT_TYPE_QUEUE;
   e->queue->vk.base.device = &e->dev->vk;
   e->queue->drm.id = 1;
   e->queue->drm.created = true;
   e->queue->drm.syncobj = 10;
   e->queue->drm.timeline_value = 1;
   hk_sync_init(&e->queue->sync);

   e->next_vdm_addr = AGX_APPLE9_RENDER_CONTEXT_BASE + 0x10000ull;
   e->next_cdm_addr = 0x300000000ull;
   recorded_count = 0;
   submit_calls = 0;
   transfer_calls = 0;
}

static void
env_fini(struct test_env *e)
{
   hk_queue_scratch_finish(e->dev, e->queue);
   free(e->queue);
   free(e->dev);
}

static struct hk_cmd_buffer *
cmd_create(struct hk_device *dev)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(cmd);
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   list_inithead(&cmd->control_streams);
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->ops = UTIL_DYNARRAY_INIT;
   cmd->rp_ops = UTIL_DYNARRAY_INIT;
   cmd->current_cdm_op_idx = UINT32_MAX;
   return cmd;
}

static void
cmd_destroy(struct hk_cmd_buffer *cmd)
{
   hk_cmd_free_ops(cmd);
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      free(cs->start);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->ops);
   util_dynarray_fini(&cmd->rp_ops);
   free(cmd);
}

static void
cmd_add_barrier(struct hk_cmd_buffer *cmd, unsigned src, unsigned dst,
                bool att_only)
{
   struct hk_sync_event ev = {
      .stream = HK_SYNC_NONE,
      .src = src,
      .dst = dst,
      .barrier_group = 0,
      .att_only = att_only,
   };
   util_dynarray_append(&cmd->sync_events, ev);
}

static struct hk_cs *
cmd_add_vdm(struct test_env *e, struct hk_cmd_buffer *cmd,
            const struct vk_image *rt_image, unsigned stages,
            const struct agx_scissor_packed *scissor,
            const struct agx_depth_bias_packed *dbias,
            enum u_tristate dbias_is_int)
{
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   CHECK(cs);
   cs->cmd = cmd;
   cs->type = HK_CS_VDM;
   cs->is_first_cs = true;
   cs->inter_merge_end_ok = true;
   cs->inter_merge_no_clear = true;
   cs->stats.cmds = 1;
   cs->primitive_count = 1;
   cs->cr.width = 1920;
   cs->cr.height = 1080;
   cs->cr.zls_width = 1920;
   cs->cr.zls_height = 1080;
   cs->cr.layers = 1;
   cs->cr.dbias_is_int = dbias_is_int;
   cs->inter_store_mask = 1;
   cs->inter_att_written = HK_ATT_COLOR_MASK(0, 0xfu);
   cs->inter_area = (VkRect2D){{0, 0}, {1920, 1080}};
   cs->inter_key.color_count = 1;
   cs->inter_key.layer_count = 1;
   cs->inter_key.image[0] = rt_image;
   cs->inter_key.format[0] = VK_FORMAT_R8G8B8A8_UNORM;

   cs->scissor = UTIL_DYNARRAY_INIT;
   cs->depth_bias = UTIL_DYNARRAY_INIT;
   cs->ppp_index_patches = UTIL_DYNARRAY_INIT;
   if (scissor) {
      util_dynarray_append(&cs->scissor, *scissor);
      cs->uploaded_scissor = 0x400000000ull + e->next_vdm_addr;
   }
   if (dbias) {
      util_dynarray_append(&cs->depth_bias, *dbias);
      cs->uploaded_zbias = 0x500000000ull + e->next_vdm_addr;
   }

   uint32_t *buf = calloc(64, sizeof(uint32_t));
   CHECK(buf);
   cs->addr = e->next_vdm_addr;
   e->next_vdm_addr += 0x1000;
   cs->start = buf;
   cs->chunk.cpu = buf;
   cs->chunk.gpu = cs->addr;
   cs->root_size = 64 * sizeof(uint32_t);
   cs->end = buf + 64;
   cs->current = agx_vdm_terminate(buf);

   cs->sync_id = util_dynarray_num_elements(&cmd->sync_remap, uint32_t);
   util_dynarray_append(&cmd->sync_remap, cs->sync_id);
   struct hk_sync_event ev = {.stream = cs->sync_id, .src = 0, .dst = stages};
   util_dynarray_append(&cmd->sync_events, ev);
   cs->sync_stages = stages;

   list_addtail(&cs->node, &cmd->control_streams);
   return cs;
}

static struct hk_cs *
cmd_add_cdm(struct test_env *e, struct hk_cmd_buffer *cmd, unsigned stages)
{
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   CHECK(cs);
   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->stats.cmds = 1;
   cs->imm_writes = UTIL_DYNARRAY_INIT;

   uint32_t *buf = calloc(32, sizeof(uint32_t));
   CHECK(buf);
   cs->addr = e->next_cdm_addr;
   e->next_cdm_addr += 0x1000;
   cs->start = buf;
   cs->chunk.cpu = buf;
   cs->chunk.gpu = cs->addr;
   cs->root_size = 32 * sizeof(uint32_t);
   cs->end = buf + 32;
   cs->end_flush = buf;
   uint32_t *p = agx_cdm_barrier(buf, AGX_CHIP_G16G);
   cs->current = agx_cdm_terminate(p);

   cs->sync_id = util_dynarray_num_elements(&cmd->sync_remap, uint32_t);
   util_dynarray_append(&cmd->sync_remap, cs->sync_id);
   struct hk_sync_event ev = {.stream = cs->sync_id, .src = 0, .dst = stages};
   util_dynarray_append(&cmd->sync_events, ev);
   cs->sync_stages = stages;

   list_addtail(&cs->node, &cmd->control_streams);
   return cs;
}

static void
submit_cmds(struct test_env *e, struct hk_cmd_buffer **cmds, unsigned count)
{
   struct vk_command_buffer *vk_cmds[8];
   CHECK(count <= ARRAY_SIZE(vk_cmds));
   for (unsigned i = 0; i < count; ++i)
      vk_cmds[i] = &cmds[i]->vk;
   struct vk_queue_submit submit = {
      .command_buffer_count = count,
      .command_buffers = vk_cmds,
   };
   recorded_count = 0;
   CHECK(hk_queue_submit(&e->queue->vk, &submit) == VK_SUCCESS);
}

/* Bug #1a: Exact uint32_t waited_vdm tracking (Pass 0 -> Pass 1 -> Pass 2
 * waits on Pass 0, Pass 3 merges into Pass 2 and needs Pass 1 -> barrier
 * MUST be lifted from 1 to 2, never dropped). */
static void
test_submit_failure(bool after_submit)
{
   struct test_env e;
   env_init(&e);

   /* vk_device_set_lost reports through the instance debug callbacks. */
   struct vk_instance inst = {0};
   inst.base.type = VK_OBJECT_TYPE_INSTANCE;
   inst.base.client_visible = true;
   list_inithead(&inst.debug_utils.callbacks);
   mtx_init(&inst.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&inst.debug_report.callbacks);
   mtx_init(&inst.debug_report.callbacks_mutex, mtx_plain);
   struct vk_physical_device physical = {.instance = &inst};
   e.dev->vk.physical = &physical;
   e.dev->vk.base.device = &e.dev->vk;
   e.dev->vk.base.client_visible = true;
   e.queue->drm.present_syncobj = 11;
   e.queue->drm.present_timeline_value = 1;
   e.queue->drm.present_joined_value = 1;

   struct hk_cmd_buffer *cmd = cmd_create(e.dev);
   cmd_add_cdm(&e, cmd, HK_SYNC_COMPUTE);
   struct vk_command_buffer *vk_cmd = &cmd->vk;
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = &vk_cmd,
   };
   fail_submit = !after_submit;
   fail_transfer = after_submit;
   struct hk_queue *prev = hk_queue_wsi_present_begin(e.queue);
   VkResult result = hk_queue_submit(&e.queue->vk, &submit);
   hk_queue_wsi_present_end(prev);
   fail_submit = fail_transfer = false;

   CHECK(result == VK_ERROR_DEVICE_LOST);
   CHECK(vk_device_is_lost_no_report(&e.dev->vk));
   CHECK(submit_calls == 1 && transfer_calls == (unsigned)after_submit);
   CHECK(e.queue->drm.timeline_value == (after_submit ? 2 : 1));
   CHECK(e.queue->drm.present_timeline_value == 1);
   if (after_submit)
      CHECK(e.dev->vk._lost.reported);

   cmd_destroy(cmd);
   mtx_destroy(&inst.debug_report.callbacks_mutex);
   mtx_destroy(&inst.debug_utils.callbacks_mutex);
   env_fini(&e);
}

static void
test_bug1_exact_waited_vdm_lift(void)
{
   struct test_env e;
   env_init(&e);
   struct vk_image img_a = {}, img_b = {}, img_c = {};
   struct agx_scissor_packed sc = {.opaque = {1, 2, 3, 4}};

   struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
   /* Pass 0 (VDM 1) in GRAPHICS, Pass 1 (VDM 2) in TRANSFER */
   cmd_add_vdm(&e, cb1, &img_a, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
   cmd_add_vdm(&e, cb1, &img_c, HK_SYNC_TRANSFER, &sc, NULL, U_TRISTATE_UNSET);
   /* Barrier from GRAPHICS (VDM 1) -> FRAGMENT so Pass 2 waits on VDM 1 only */
   cmd_add_barrier(cb1, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, false);
   cmd_add_vdm(&e, cb1, &img_b, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);

   struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
   /* Barrier from TRANSFER (VDM 2) -> FRAGMENT so Pass 3 waits on VDM 2 */
   cmd_add_barrier(cb2, HK_SYNC_TRANSFER, HK_SYNC_FRAGMENT, false);
   cmd_add_vdm(&e, cb2, &img_b, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);

   struct hk_cmd_buffer *cbs[] = {cb1, cb2};
   submit_cmds(&e, cbs, 2);

   /* Pass 3 merged into Pass 2 (3 VDMs total) and lifted Pass 2's vdm_barrier
    * from VDM 1 up to VDM 2 with FRAGMENT_BARRIER preserved. */
   CHECK(recorded_count == 3);
   CHECK(recorded[2].hdr.cmd_type == DRM_ASAHI_CMD_RENDER);
   CHECK(recorded[2].hdr.vdm_barrier == 2);
   CHECK((recorded[2].render.flags & DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT) != 0);

   cmd_destroy(cb1);
   cmd_destroy(cb2);
   env_fini(&e);
}

/* Bug #1b: Pass 0 (RT_A) -> Pass 1 (RT_B, wait=NONE) -> barrier(COLOR_ATT ->
 * FRAGMENT_SHADER) -> Pass 2 (RT_B, COLOR_ATT_OPT non-aliased, samples RT_A).
 * wait_vdm == nr_vdm (2) subsumes Pass 0 (1), so merging Pass 2 into Pass 1
 * MUST lift Pass 1's vdm_barrier from NONE to 1 (with FRAGMENT_BARRIER). */
static void
test_bug1_subsumed_earlier_pass_dep_lifted(void)
{
   struct test_env e;
   env_init(&e);
   struct vk_image img_a = {}, img_b = {};
   struct agx_scissor_packed sc = {.opaque = {5, 6, 7, 8}};

   struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
   cmd_add_vdm(&e, cb1, &img_a, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
   cmd_add_vdm(&e, cb1, &img_b, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);

   struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
   cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, false);
   cmd_add_vdm(&e, cb2, &img_b, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);

   struct hk_cmd_buffer *cbs[] = {cb1, cb2};
   submit_cmds(&e, cbs, 2);

   CHECK(recorded_count == 2);
   CHECK(recorded[0].hdr.vdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(recorded[1].hdr.vdm_barrier == 1);
   CHECK((recorded[1].render.flags & DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT) != 0);

   /* Cross-submit variant: Submit 2 has Pass 1 (wait=NONE) + barrier + Pass 2,
    * while Submit 1 ran Pass 0 -> Pass 1's lifted vdm_barrier must be 0. */
   struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
   cmd_add_vdm(&e, cb3, &img_b, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
   struct hk_cmd_buffer *cb4 = cmd_create(e.dev);
   cmd_add_barrier(cb4, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, false);
   cmd_add_vdm(&e, cb4, &img_b, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
   struct hk_cmd_buffer *cbs2[] = {cb3, cb4};
   submit_cmds(&e, cbs2, 2);

   CHECK(recorded_count == 1);
   CHECK(recorded[0].hdr.vdm_barrier == 0);
   CHECK((recorded[0].render.flags & DRM_ASAHI_RENDER_VDM_BARRIER_FRAGMENT) != 0);

   cmd_destroy(cb1);
   cmd_destroy(cb2);
   cmd_destroy(cb3);
   cmd_destroy(cb4);
   env_fini(&e);
}

/* Bug #1c/d/e + Blocker 1b: Never merge Pass 2 into Pass 1 across:
 *  - ANY render barrier (including att_only WAR COLOR_ATTACHMENT_OUTPUT ->
 *    COLOR_ATTACHMENT_OUTPUT) when Pass 1 (the open chain) can sample/alias
 *    its attachments (GENERAL/local-read, linear_store, or aliased/swapchain);
 *  - a non-attachment barrier when Pass 2 can sample/alias its attachments.
 * Still allow merging normal COLOR_ATTACHMENT_OPTIMAL non-aliased passes across
 * strictly attachment-only barriers (including when only Pass 2 can sample). */
static void
test_bug1_no_merge_on_fs_readback_or_alias(void)
{
   struct agx_scissor_packed sc = {.opaque = {9, 0, 0, 0}};
   struct vk_image img_b = {};

   /* Case 1: Potentially sampled attachment component (inter_att_may_sample) +
    * non-att barrier -> MUST NOT merge. */
   {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      struct hk_cs *cs1 = cmd_add_vdm(&e, cb1, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      cs1->inter_att_may_sample = HK_ATT_COLOR_MASK(0, 0xfu);
      cs1->inter_att_sampleable_layout = true;
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, false);
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      cs2->inter_att_may_sample = HK_ATT_COLOR_MASK(0, 0xfu);
      cs2->inter_att_sampleable_layout = true;
      struct hk_cmd_buffer *cbs[] = {cb1, cb2};
      submit_cmds(&e, cbs, 2);
      CHECK(recorded_count == 2);
      CHECK(recorded[1].hdr.vdm_barrier == 1);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      env_fini(&e);
   }

   /* Case 2: Memory-aliased attachment (inter_att_aliased) + non-att barrier
    * -> MUST NOT merge; also WAR att_only barrier when CB1 can sample a
    * component CB2 writes, alias, or stores linear -> MUST NOT merge
    * (COLOR_ATTACHMENT_OUTPUT srcStage logically includes FRAGMENT_SHADER
    * reads under Vulkan sync rules). */
   {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      struct hk_cs *cs1 = cmd_add_vdm(&e, cb1, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      cs1->inter_att_aliased = true;
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, false);
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      cs2->inter_att_aliased = true;
      struct hk_cmd_buffer *cbs[] = {cb1, cb2};
      submit_cmds(&e, cbs, 2);
      CHECK(recorded_count == 2);
      CHECK(recorded[1].hdr.vdm_barrier == 1);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      env_fini(&e);
   }
   for (unsigned mode = 0; mode < 3; ++mode) {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      struct hk_cs *cs1 = cmd_add_vdm(&e, cb1, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      if (mode == 0) {
         cs1->inter_att_may_sample = HK_ATT_COLOR_MASK(0, 0xfu);
         cs1->inter_att_sampleable_layout = true;
      } else if (mode == 1) {
         cs1->inter_att_aliased = true;
      } else {
         cs1->linear_store = true;
      }
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      /* Valid Vulkan WAR execution barrier: COLOR_ATTACHMENT_OUTPUT ->
       * COLOR_ATTACHMENT_OUTPUT (att_only = true). */
      cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, true);
      cmd_add_vdm(&e, cb2, &img_b, HK_SYNC_GRAPHICS, &sc, NULL,
                  U_TRISTATE_UNSET);
      struct hk_cmd_buffer *cbs[] = {cb1, cb2};
      submit_cmds(&e, cbs, 2);
      CHECK(recorded_count == 2);
      CHECK(recorded[1].hdr.vdm_barrier == 1);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      env_fini(&e);
   }

   /* Case 2b: Normal COLOR_ATTACHMENT_OPTIMAL non-aliased CB1 + att_only
    * barrier still merges freely into CB2 (both normal CB2 and sampleable/
    * aliased CB2, since CB1 cannot sample/alias and att_only cannot authorize
    * CB2 fragment-shader RAW reads). Non-att barrier + sampleable CB2 splits. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb1, &img_b, HK_SYNC_GRAPHICS, &sc, NULL,
                  U_TRISTATE_UNSET);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, true);
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      if (mode == 1) {
         cs2->inter_att_may_sample = HK_ATT_COLOR_MASK(0, 0xfu);
         cs2->inter_att_sampleable_layout = true;
      } else if (mode == 2) {
         cs2->inter_att_aliased = true;
      }
      struct hk_cmd_buffer *cbs[] = {cb1, cb2};
      submit_cmds(&e, cbs, 2);
      CHECK(recorded_count == 1);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      env_fini(&e);
   }
   {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb1, &img_b, HK_SYNC_GRAPHICS, &sc, NULL,
                  U_TRISTATE_UNSET);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, false);
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      cs2->inter_att_may_sample = HK_ATT_COLOR_MASK(0, 0xfu);
      cs2->inter_att_sampleable_layout = true;
      struct hk_cmd_buffer *cbs[] = {cb1, cb2};
      submit_cmds(&e, cbs, 2);
      CHECK(recorded_count == 2);
      CHECK(recorded[1].hdr.vdm_barrier == 1);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      env_fini(&e);
   }

   /* Case 3: 3-CB chain where CB2 (GENERAL read-only, merged without barrier)
    * introduces sampling, then WAR barrier (both non-att and att_only) before
    * CB3 writing the same component -> CB3 MUST NOT merge into CB1+CB2. */
   for (unsigned att_only = 0; att_only < 2; ++att_only) {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb1, &img_b, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      cs2->inter_att_may_sample = HK_ATT_COLOR_MASK(0, 0xfu);
      cs2->inter_att_sampleable_layout = true;
      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      cmd_add_barrier(cb3, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, att_only != 0);
      cmd_add_vdm(&e, cb3, &img_b, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
      struct hk_cmd_buffer *cbs[] = {cb1, cb2, cb3};
      submit_cmds(&e, cbs, 3);
      CHECK(recorded_count == 2);
      CHECK(recorded[1].hdr.vdm_barrier == 1);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      env_fini(&e);
   }
}

/* Blocker 1a: Trailing barrier emitted by hk_cmd_buffer_end_graphics() after a
 * kept merge_attachment_barrier MUST preserve !att_only when any moved barrier
 * targeted VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT (e.g. dstAccess = 0). */
static void
test_bug1_trailing_merge_barrier_preserves_non_att(void)
{
   struct agx_scissor_packed sc = {.opaque = {7, 8, 9, 10}};
   struct vk_image img_b = {};

   for (unsigned mode = 0; mode < 4; ++mode) {
      /* mode 0: COLOR_ATT -> FRAGMENT_SHADER (dstAccess=0) => trailing !att_only
       * mode 1: COLOR_ATT -> COLOR_ATT (att accesses)      => trailing att_only
       * mode 2: COLOR_ATT -> COLOR_ATT then -> FS          => trailing !att_only
       * mode 3: COLOR_ATT -> FS then -> COLOR_ATT          => trailing !att_only
       */
      const bool expect_att_only = (mode == 1);

      struct test_env e;
      env_init(&e);
      e.dev->vk.command_buffer_ops = &hk_cmd_buffer_ops;
      e.dev->vk.dispatch_table.AllocateCommandBuffers =
         vk_common_AllocateCommandBuffers;
      e.dev->vk.dispatch_table.ResetCommandBuffer = hk_ResetCommandBuffer;
      VkDevice vk_dev = hk_device_to_handle(e.dev);
      const VkCommandPoolCreateInfo pci = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      };
      VkCommandPool pool_handle;
      CHECK(hk_CreateCommandPool(vk_dev, &pci, NULL, &pool_handle) ==
            VK_SUCCESS);
      const VkCommandBufferAllocateInfo cbai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool_handle,
         .commandBufferCount = 1,
      };
      VkCommandBuffer vk_cb1;
      CHECK(vk_common_AllocateCommandBuffers(vk_dev, &cbai, &vk_cb1) ==
            VK_SUCCESS);
      struct hk_cmd_buffer *cb1 = hk_cmd_buffer_from_handle(vk_cb1);

      struct hk_image hki = {0};
      hki.vk = img_b;
      hki.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      hki.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      hki.vk.extent = (VkExtent3D){1920, 1080, 1};
      hki.vk.mip_levels = 1;
      hki.vk.array_layers = 1;
      hki.vk.samples = 1;
      hki.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      hki.plane_count = 1;
      hki.planes[0].addr = 0x100000000ull;
      hki.planes[0].layout.tiling = AIL_TILING_TWIDDLED;
      struct hk_image_view iv = {0};
      iv.vk.image = &hki.vk;
      iv.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      iv.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      iv.vk.level_count = 1;
      iv.vk.layer_count = 1;

      uint32_t *cs1_buf = calloc(64, sizeof(uint32_t));
      uint32_t *cs2_buf = calloc(64, sizeof(uint32_t));
      CHECK(cs1_buf && cs2_buf);

      struct hk_cs *cs_pair[2];
      uint32_t *buf_pair[2] = {cs1_buf, cs2_buf};
      for (unsigned p = 0; p < 2; ++p) {
         struct hk_cs *cs = calloc(1, sizeof(*cs));
         CHECK(cs);
         cs->cmd = cb1;
         cs->type = HK_CS_VDM;
         cs->is_first_cs = true;
         cs->stats.cmds = 1;
         cs->primitive_count = 1;
         cs->sync_stages = HK_SYNC_GRAPHICS;
         cs->scissor = UTIL_DYNARRAY_INIT;
         cs->depth_bias = UTIL_DYNARRAY_INIT;
         cs->ppp_index_patches = UTIL_DYNARRAY_INIT;
         util_dynarray_append(&cs->scissor, sc);
         cs->addr = e.next_vdm_addr;
         e.next_vdm_addr += 0x1000;
         cs->start = buf_pair[p];
         cs->chunk.cpu = buf_pair[p];
         cs->chunk.gpu = cs->addr;
         cs->root_size = 64 * sizeof(uint32_t);
         cs->end = buf_pair[p] + 64;
         cs->current = buf_pair[p];
         cs_pair[p] = cs;
      }

      const VkPipelineStageFlags2 att_stage =
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      const VkPipelineStageFlags2 fs_stage =
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
      const VkAccessFlags2 att_acc =
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

      /* Record RP1 -> barrier(s) -> RP2 in cb1; optimizer merges RP1+RP2 and
       * emits a trailing barrier with exact att_only classification. */
      struct hk_rendering_state r = {0};
      r.area = (VkRect2D){{0, 0}, {1920, 1080}};
      r.layer_count = 1;
      r.color_att_count = 1;
      r.store_mask = 1;
      r.color_att[0] = (struct hk_attachment){
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .iview = &iv,
         .image_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };
      r.cr.width = 1920;
      r.cr.height = 1080;
      r.cr.zls_width = 1920;
      r.cr.zls_height = 1080;
      r.cr.layers = 1;
      r.tilebuffer.nr_samples = 1;
      for (unsigned p = 0; p < 2; ++p)
         cs_pair[p]->cr = r.cr;

      cb1->state.gfx.render = r;
      cb1->current_cs.gfx = cs_pair[0];
      hk_cmd_finish_render_chunk(cb1, true);

      if (mode == 0) {
         hk_cmd_sync_barrier_group(cb1, att_stage, fs_stage, 0, 0, 0);
      } else if (mode == 1) {
         hk_cmd_sync_barrier_group(cb1, att_stage, att_stage, att_acc, att_acc,
                                   0);
      } else if (mode == 2) {
         hk_cmd_sync_barrier_group(cb1, att_stage, att_stage, att_acc, att_acc,
                                   0);
         hk_cmd_sync_barrier_group(cb1, att_stage, fs_stage, 0, 0, 0);
      } else {
         hk_cmd_sync_barrier_group(cb1, att_stage, fs_stage, 0, 0, 0);
         hk_cmd_sync_barrier_group(cb1, att_stage, att_stage, att_acc, att_acc,
                                   0);
      }

      cb1->state.gfx.render = r;
      cb1->current_cs.gfx = cs_pair[1];
      hk_cmd_finish_render_chunk(cb1, true);

      hk_cmd_optimize_and_emit(cb1);
      cb1->emitting = false;
      CHECK(list_length(&cb1->control_streams) == 1);
      struct hk_cs *merged_cs =
         list_first_entry(&cb1->control_streams, struct hk_cs, node);
      merged_cs->inter_att_written = HK_ATT_COLOR_MASK(0, 0xfu);
      merged_cs->inter_key.image[0] = &img_b;

      unsigned n_ev =
         util_dynarray_num_elements(&cb1->sync_events, struct hk_sync_event);
      CHECK(n_ev >= 2);
      struct hk_sync_event *tail =
         util_dynarray_element(&cb1->sync_events, struct hk_sync_event,
                               n_ev - 1);
      CHECK(tail->stream == HK_SYNC_NONE);
      CHECK(tail->src == hk_sync_stage_mask(att_stage, true));
      CHECK(tail->dst == HK_SYNC_FRAGMENT);
      CHECK(tail->att_only == expect_att_only);

      /* End-to-end queue submit check: CB2 with sampleable attachment MUST NOT
       * merge when trailing barrier has !att_only, and DOES merge when
       * trailing barrier has att_only (since CB1 is non-sampleable). */
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      cs2->inter_att_may_sample = HK_ATT_COLOR_MASK(0, 0xfu);
      cs2->inter_att_sampleable_layout = true;

      struct hk_cmd_buffer *cbs[] = {cb1, cb2};
      submit_cmds(&e, cbs, 2);
      if (expect_att_only) {
         CHECK(recorded_count == 1);
      } else {
         CHECK(recorded_count == 2);
         CHECK(recorded[1].hdr.vdm_barrier == 1);
      }

      cmd_destroy(cb2);
      free(cs1_buf);
      free(cs2_buf);
      cb1->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
      CHECK(hk_ResetCommandPool(vk_dev, pool_handle,
                                VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) ==
            VK_SUCCESS);
      hk_DestroyCommandPool(vk_dev, pool_handle, NULL);
      env_fini(&e);
   }
}

/* Major 2: hk_render_classify_inter_merge_attachments() MUST detect
 * has_unsafe_alias (swapchain-aliased / WSI images without ALIAS_BIT, or
 * internally AIL_TILING_LINEAR planes under VK_IMAGE_TILING_OPTIMAL) and
 * non-OPTIMAL tiling for both color and depth/stencil writable attachments. */
static void
test_major2_classify_att_alias_and_sampling(void)
{
   struct hk_image img = {0};
   struct hk_image_view view = {0};
   img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT;
   img.vk.stencil_usage = img.vk.usage;
   img.plane_count = 1;
   img.planes[0].layout.tiling = AIL_TILING_GPU;
   view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view.vk.image = &img.vk;
   view.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   view.planes[0].image_plane = 0;

   VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo color_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   struct hk_inter_att_classify c;

   /* Normal optimal GPU-tiled image -> neither sampling nor aliased. */
   hk_render_classify_inter_merge_attachments(&color_info, &c);
   CHECK(!c.has_sampleable_layout && !c.always_sample_mask &&
         !c.general_sample_mask && !c.att_aliased);

   /* Swapchain-aliased image (has_unsafe_alias = true, OPTIMAL, no ALIAS_BIT,
    * external_handle_types = 0) -> MUST set att_aliased on color attachment. */
   img.has_unsafe_alias = true;
   hk_render_classify_inter_merge_attachments(&color_info, &c);
   CHECK(!c.has_sampleable_layout && c.att_aliased);

   /* Same for depth attachment (writable DEPTH_STENCIL_ATTACHMENT_OPTIMAL). */
   att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
   VkRenderingInfo depth_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .pDepthAttachment = &att,
   };
   hk_render_classify_inter_merge_attachments(&depth_info, &c);
   CHECK(!c.has_sampleable_layout && c.att_aliased);

   /* Read-only depth attachment does NOT write, so neither flag is set. */
   att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
   hk_render_classify_inter_merge_attachments(&depth_info, &c);
   CHECK(!c.has_sampleable_layout && !c.att_aliased);

   /* Internally AIL_TILING_LINEAR plane under VK_IMAGE_TILING_OPTIMAL -> aliased. */
   img.has_unsafe_alias = false;
   img.planes[0].layout.tiling = AIL_TILING_LINEAR;
   att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   hk_render_classify_inter_merge_attachments(&color_info, &c);
   CHECK(!c.has_sampleable_layout && c.att_aliased);

   /* Non-OPTIMAL tiling (e.g. DRM format modifier) -> aliased. */
   img.planes[0].layout.tiling = AIL_TILING_GPU;
   img.vk.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   hk_render_classify_inter_merge_attachments(&color_info, &c);
   CHECK(!c.has_sampleable_layout && c.att_aliased);

   /* GENERAL layout on normal OPTIMAL SAMPLED image -> general_sample_mask
    * populated (NOT always_sample_mask!), has_sampleable_layout = true. */
   img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   hk_render_classify_inter_merge_attachments(&color_info, &c);
   CHECK(c.has_sampleable_layout && !c.always_sample_mask &&
         c.general_sample_mask == HK_ATT_COLOR_MASK(0, 0xfu) &&
         !c.general_input_mask && !c.att_aliased);

   /* GENERAL layout on image WITHOUT SAMPLED/STORAGE/INPUT_ATTACHMENT usage ->
    * can NEVER be read by a shader, so no sample masks at all. */
   img.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   hk_render_classify_inter_merge_attachments(&color_info, &c);
   CHECK(!c.has_sampleable_layout && !c.always_sample_mask &&
         !c.general_sample_mask && !c.att_aliased);

   /* GENERAL layout with INPUT_ATTACHMENT_BIT sets general_input_mask too. */
   img.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   hk_render_classify_inter_merge_attachments(&color_info, &c);
   CHECK(c.has_sampleable_layout &&
         c.general_sample_mask == HK_ATT_COLOR_MASK(0, 0xfu) &&
         c.general_input_mask == HK_ATT_COLOR_MASK(0, 0xfu));

   /* RENDERING_LOCAL_READ / ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT / GENERAL +
    * VkAttachmentFeedbackLoopInfoEXT -> always_sample_mask unconditionally. */
   img.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT;
   att.imageLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ;
   hk_render_classify_inter_merge_attachments(&color_info, &c);
   CHECK(c.has_sampleable_layout &&
         c.always_sample_mask == HK_ATT_COLOR_MASK(0, 0xfu) &&
         !c.general_sample_mask);

   att.imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
   hk_render_classify_inter_merge_attachments(&color_info, &c);
   CHECK(c.has_sampleable_layout &&
         c.always_sample_mask == HK_ATT_COLOR_MASK(0, 0xfu));

   VkAttachmentFeedbackLoopInfoEXT fb_info = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_FEEDBACK_LOOP_INFO_EXT,
      .feedbackLoopEnable = VK_TRUE,
   };
   att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   att.pNext = &fb_info;
   hk_render_classify_inter_merge_attachments(&color_info, &c);
   CHECK(c.has_sampleable_layout &&
         c.always_sample_mask == HK_ATT_COLOR_MASK(0, 0xfu));
   att.pNext = NULL;

   /* GENERAL + LOAD_OP_CLEAR populates initial_written_any & initial_written_full. */
   att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   hk_render_classify_inter_merge_attachments(&color_info, &c);
   CHECK(c.initial_written_any == HK_ATT_COLOR_MASK(0, 0xfu) &&
         c.initial_written_full == HK_ATT_COLOR_MASK(0, 0xfu));
}

/* Minor 3a: hk_cs_merge_cdm() MUST update a->chunk = b->chunk so
 * hk_can_inter_merge_cdm() never compares pointers across distinct chunks or
 * falsely rejects merging when the merged tail chunk maps at a lower VA. */
static void
test_minor3a_cdm_merge_updates_chunk(void)
{
   struct test_env e;
   env_init(&e);

   /* Place chunk_b strictly below chunk_a inside one backing allocation so the
    * pointer relation chunk_b < chunk_a is deterministic and UB-free. */
   uint32_t *backing = calloc(128, sizeof(uint32_t));
   CHECK(backing);
   uint32_t *buf_b = backing;
   uint32_t *buf_a = backing + 64;

   struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
   struct hk_cs *cs_a = cmd_add_cdm(&e, cb1, HK_SYNC_COMPUTE);
   free(cs_a->start);
   cs_a->start = buf_a;
   cs_a->chunk.cpu = buf_a;
   cs_a->chunk.gpu = cs_a->addr;
   cs_a->end = buf_a + 64;
   /* Case 1: Inline intra-CB CDM merge when cs_b fits in cs_a's chunk:
    * keeps !stream_linked so immutable inter-CB CDM merge with CB2 succeeds! */
   cs_a->end_flush = buf_a;
   cs_a->current = agx_cdm_barrier(buf_a, AGX_CHIP_G16G);

   struct hk_cs cs_b = {0};
   cs_b.cmd = cb1;
   cs_b.type = HK_CS_CDM;
   cs_b.addr = e.next_cdm_addr;
   e.next_cdm_addr += 0x1000;
   cs_b.start = buf_b;
   cs_b.chunk.cpu = buf_b;
   cs_b.chunk.gpu = cs_b.addr;
   cs_b.end = buf_b + 64;
   cs_b.end_flush = buf_b;
   cs_b.current = agx_cdm_barrier(buf_b, AGX_CHIP_G16G);
   cs_b.stats.cmds = 1;

   hk_cs_merge_cdm(cs_a, &cs_b, e.dev);
   CHECK(!cs_a->stream_linked);
   cs_a->current = agx_cdm_terminate(cs_a->current);

   /* Inter-CB CDM merge with CB2 MUST succeed without mutating CB1 or CB2! */
   struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
   struct hk_cs *cs2 = cmd_add_cdm(&e, cb2, HK_SYNC_COMPUTE);
   struct hk_cmd_buffer *cbs[] = {cb1, cb2};
   submit_cmds(&e, cbs, 2);
   CHECK(recorded_count == 1);
   CHECK(recorded[0].hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE);
   CHECK(((uint32_t *)cs_a->current - 2)[0] == (2u << 29));
   CHECK(((uint32_t *)cs2->current - 2)[0] == (2u << 29));

   /* Case 2: Overflow fallback when cs_a has no tail space: hk_cs_merge_cdm
    * links via agx_cdm_jump, updates chunk = cs_b.chunk (even at a lower
    * address), sets stream_linked = true, and queue submit does not mutate
    * the linked CB chunk. */
   struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
   struct hk_cs *cs3 = cmd_add_cdm(&e, cb3, HK_SYNC_COMPUTE);
   free(cs3->start);
   cs3->start = buf_a;
   cs3->chunk.cpu = buf_a;
   cs3->chunk.gpu = cs3->addr;
   cs3->end_flush = buf_a;
   cs3->current = agx_cdm_barrier(buf_a, AGX_CHIP_G16G);
   cs3->end = cs3->current; /* force link path */
   cs_b.cmd = cb3;
   cs_b.end_flush = buf_b;
   cs_b.current = agx_cdm_terminate(agx_cdm_barrier(buf_b, AGX_CHIP_G16G));
   hk_cs_merge_cdm(cs3, &cs_b, e.dev);
   CHECK(cs3->stream_linked);
   CHECK(cs3->chunk.cpu == cs_b.chunk.cpu);
   CHECK(cs3->chunk.gpu == cs_b.chunk.gpu);
   CHECK(cs3->current == cs_b.current);

   struct hk_cmd_buffer *cbs2[] = {cb3, cb2};
   submit_cmds(&e, cbs2, 2);
   CHECK(recorded_count == 2);
   CHECK(((uint32_t *)cs3->current - 2)[0] == (2u << 29));

   /* Clear start pointers before cmd_destroy() since backing owns buf_b/buf_a. */
   cs_a->start = NULL;
   cs3->start = NULL;
   cmd_destroy(cb1);
   cmd_destroy(cb2);
   cmd_destroy(cb3);
   free(backing);
   env_fini(&e);
}

/* Bug #2: dbias_is_int tristate across 3+ chained CBs.
 * CB1(UNSET) + CB2(YES) + CB3(NO) and CB1(UNSET) + CB2(NO) + CB3(YES) must
 * merge CB1+CB2 and split CB3 with exact DRM_ASAHI_RENDER_DBIAS_IS_INT flags. */
static void
test_bug2_dbias_tristate_3cb(void)
{
   struct agx_scissor_packed sc = {.opaque = {1, 0, 0, 0}};
   struct agx_depth_bias_packed db = {.opaque = {10, 20, 30}};
   struct vk_image img = {};

   /* UNSET -> YES -> NO */
   {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb1, &img, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb2, &img, HK_SYNC_GRAPHICS, &sc, &db, U_TRISTATE_YES);
      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb3, &img, HK_SYNC_GRAPHICS, &sc, &db, U_TRISTATE_NO);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2, cb3};
      submit_cmds(&e, cbs, 3);

      CHECK(recorded_count == 2);
      CHECK((recorded[0].render.flags & DRM_ASAHI_RENDER_DBIAS_IS_INT) != 0);
      CHECK((recorded[1].render.flags & DRM_ASAHI_RENDER_DBIAS_IS_INT) == 0);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      env_fini(&e);
   }

   /* UNSET -> NO -> YES */
   {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb1, &img, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb2, &img, HK_SYNC_GRAPHICS, &sc, &db, U_TRISTATE_NO);
      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb3, &img, HK_SYNC_GRAPHICS, &sc, &db, U_TRISTATE_YES);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2, cb3};
      submit_cmds(&e, cbs, 3);

      CHECK(recorded_count == 2);
      CHECK((recorded[0].render.flags & DRM_ASAHI_RENDER_DBIAS_IS_INT) == 0);
      CHECK((recorded[1].render.flags & DRM_ASAHI_RENDER_DBIAS_IS_INT) != 0);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      env_fini(&e);
   }
}

/* Bug #3: Empty-VDM CDM clears bracketed with HK_SYNC_FRAGMENT ->
 * HK_SYNC_FRAGMENT barriers interact cleanly with vdm_unwaited,
 * VDM->CDM FIFO elision, and inter-CB CDM merging. */
static void
test_bug3_empty_vdm_cdm_clear_fragment_barriers(void)
{
   struct test_env e;
   env_init(&e);
   struct agx_scissor_packed sc = {.opaque = {3, 0, 0, 0}};
   struct vk_image img_a = {}, img_b = {};

   /* Submit 1: VDM1 -> CDM_clear1 -> CDM_clear2 -> VDM2 */
   struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
   cmd_add_vdm(&e, cb1, &img_a, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
   cmd_add_barrier(cb1, HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT, false);
   cmd_add_cdm(&e, cb1, HK_SYNC_FRAGMENT);
   cmd_add_barrier(cb1, HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT, false);

   struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
   cmd_add_barrier(cb2, HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT, false);
   cmd_add_cdm(&e, cb2, HK_SYNC_FRAGMENT);
   cmd_add_barrier(cb2, HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT, false);
   cmd_add_vdm(&e, cb2, &img_b, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);

   struct hk_cmd_buffer *cbs[] = {cb1, cb2};
   submit_cmds(&e, cbs, 2);

   /* CDM_clear2 elides redundant VDM1 wait and merges into CDM_clear1:
    * 3 commands total: VDM1, merged CDM_clear(1+2), VDM2. */
   CHECK(recorded_count == 3);
   CHECK(recorded[0].hdr.cmd_type == DRM_ASAHI_CMD_RENDER);
   CHECK(recorded[1].hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE);
   CHECK(recorded[1].hdr.vdm_barrier == 1);
   CHECK(recorded[2].hdr.cmd_type == DRM_ASAHI_CMD_RENDER);
   CHECK(recorded[2].hdr.vdm_barrier == 1);
   CHECK(recorded[2].hdr.cdm_barrier == 1);
   CHECK(e.queue->sync.vdm_unwaited);
   CHECK(!e.queue->sync.cdm_unwaited);

   /* Submit 2: CDM-only empty-VDM clear must wait on Submit 1's VDM2 (0). */
   struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
   cmd_add_barrier(cb3, HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT, false);
   cmd_add_cdm(&e, cb3, HK_SYNC_FRAGMENT);
   cmd_add_barrier(cb3, HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT, false);
   submit_cmds(&e, &cb3, 1);

   CHECK(recorded_count == 1);
   CHECK(recorded[0].hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE);
   CHECK(recorded[0].hdr.vdm_barrier == 0);
   CHECK(!e.queue->sync.vdm_unwaited);
   CHECK(e.queue->sync.cdm_unwaited);

   /* Submit 3: VDM3 must wait on Submit 2's CDM clear (0). */
   struct hk_cmd_buffer *cb4 = cmd_create(e.dev);
   cmd_add_vdm(&e, cb4, &img_b, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
   submit_cmds(&e, &cb4, 1);

   CHECK(recorded_count == 1);
   CHECK(recorded[0].hdr.cmd_type == DRM_ASAHI_CMD_RENDER);
   CHECK(recorded[0].hdr.cdm_barrier == 0);
   CHECK(e.queue->sync.vdm_unwaited);
   CHECK(!e.queue->sync.cdm_unwaited);

   cmd_destroy(cb1);
   cmd_destroy(cb2);
   cmd_destroy(cb3);
   cmd_destroy(cb4);
   env_fini(&e);
}

/* Q2: Independent opposite-engine streams (e.g. vkCmdClearColorImage / async
 * transfer/compute with no barrier from the open VDM) do not split an open
 * VDM or CDM merge chain, while barrier-dependent streams still split cleanly. */
static void
test_q2_preserve_merge_across_independent_engine(void)
{
   struct agx_scissor_packed sc = {.opaque = {4, 5, 6, 7}};
   struct vk_image img_a = {};

   /* VDM1 -> independent CDM transfer clear -> VDM2: VDM1+VDM2 merge! */
   {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb1, &img_a, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_cdm(&e, cb2, HK_SYNC_TRANSFER);
      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb3, &img_a, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2, cb3};
      submit_cmds(&e, cbs, 3);

      CHECK(recorded_count == 2);
      CHECK(recorded[0].hdr.cmd_type == DRM_ASAHI_CMD_RENDER);
      CHECK(recorded[1].hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE);
      CHECK(recorded[1].hdr.vdm_barrier == DRM_ASAHI_BARRIER_NONE);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      env_fini(&e);
   }

   /* VDM1 -> GRAPHICS->TRANSFER barrier -> CDM clear -> VDM2: dependent CDM
    * MUST close VDM1's merge chain (preserving WAR/WAW barrier order). */
   {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb1, &img_a, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_TRANSFER, false);
      cmd_add_cdm(&e, cb2, HK_SYNC_TRANSFER);
      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb3, &img_a, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2, cb3};
      submit_cmds(&e, cbs, 3);

      CHECK(recorded_count == 3);
      CHECK(recorded[1].hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE);
      CHECK(recorded[1].hdr.vdm_barrier == 1);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      env_fini(&e);
   }

   /* VDM1 -> independent CDM -> TRANSFER->GRAPHICS barrier -> VDM2: VDM2
    * depends on CDM so it MUST NOT merge into VDM1. */
   {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb1, &img_a, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_cdm(&e, cb2, HK_SYNC_TRANSFER);
      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      cmd_add_barrier(cb3, HK_SYNC_TRANSFER, HK_SYNC_GRAPHICS, false);
      cmd_add_vdm(&e, cb3, &img_a, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2, cb3};
      submit_cmds(&e, cbs, 3);

      CHECK(recorded_count == 3);
      CHECK(recorded[2].hdr.cmd_type == DRM_ASAHI_CMD_RENDER);
      CHECK(recorded[2].hdr.cdm_barrier == 1);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      env_fini(&e);
   }

   /* CDM1 -> independent VDM -> CDM2: CDM1+CDM2 merge! */
   {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      cmd_add_cdm(&e, cb1, HK_SYNC_COMPUTE);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb2, &img_a, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      cmd_add_cdm(&e, cb3, HK_SYNC_COMPUTE);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2, cb3};
      submit_cmds(&e, cbs, 3);

      CHECK(recorded_count == 2);
      CHECK(recorded[0].hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE);
      CHECK(recorded[1].hdr.cmd_type == DRM_ASAHI_CMD_RENDER);
      CHECK(recorded[1].hdr.cdm_barrier == DRM_ASAHI_BARRIER_NONE);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      env_fini(&e);
   }
}

static void
cs_add_ppp_patch(struct hk_cs *cs, uint32_t *word, uint16_t scissor_idx,
                 uint16_t dbias_idx)
{
   uint32_t val = scissor_idx | ((uint32_t)dbias_idx << 16);
   *word = val;
   struct hk_ppp_index_patch patch = {.word = word, .orig_val = val};
   util_dynarray_append(&cs->ppp_index_patches, patch);
}

/* Q3: Cross-CB PPP_STATE scissor & depth-bias table relocation (e.g. 4
 * shadow-map cascades with distinct scissors + distinct depth-bias entries),
 * subarray dedup, overflow guard, simultaneous-use exclusion, and full
 * restoration on resubmit. */
static void
test_q3_ppp_table_relocation_and_resubmit(void)
{
   struct vk_image shadow = {};
   struct agx_scissor_packed sc[4] = {
      {.opaque = {0x10, 0x11, 0x12, 0x13}},
      {.opaque = {0x20, 0x21, 0x22, 0x23}},
      {.opaque = {0x30, 0x31, 0x32, 0x33}},
      {.opaque = {0x40, 0x41, 0x42, 0x43}},
   };
   struct agx_depth_bias_packed db[3] = {
      {.opaque = {0x100, 0x101, 0x102}},
      {.opaque = {0x200, 0x201, 0x202}},
      {.opaque = {0x300, 0x301, 0x302}},
   };

   /* Part 1: 4-CB shadow cascade merge with non-prefix scissors + depth-bias,
    * plus a 5th CB hitting subarray deduplication, followed by resubmit
    * verifying original PPP index words & VDM terminate restoration. */
   {
      struct test_env e;
      env_init(&e);
      uint32_t ppp_w[6] = {0};

      /* CB1: sc[0], no depth bias (UNSET). */
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      struct hk_cs *cs1 = cmd_add_vdm(&e, cb1, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[0], NULL, U_TRISTATE_UNSET);
      cs_add_ppp_patch(cs1, &ppp_w[0], 0, 0);

      /* CB2: sc[1], db[0] (YES). */
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[1], &db[0], U_TRISTATE_YES);
      cs_add_ppp_patch(cs2, &ppp_w[1], 0, 0);

      /* CB3: [sc[2], sc[3]], [db[1], db[2]] (YES), 2 draws. */
      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      struct hk_cs *cs3 = cmd_add_vdm(&e, cb3, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[2], &db[1], U_TRISTATE_YES);
      util_dynarray_append(&cs3->scissor, sc[3]);
      util_dynarray_append(&cs3->depth_bias, db[2]);
      cs_add_ppp_patch(cs3, &ppp_w[2], 0, 0);
      cs_add_ppp_patch(cs3, &ppp_w[3], 1, 1);

      /* CB4: repeats [sc[1]] and [db[2]] -> subarray match at (1, 2)! */
      struct hk_cmd_buffer *cb4 = cmd_create(e.dev);
      struct hk_cs *cs4 = cmd_add_vdm(&e, cb4, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[1], &db[2], U_TRISTATE_YES);
      cs_add_ppp_patch(cs4, &ppp_w[4], 0, 0);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2, cb3, cb4};
      submit_cmds(&e, cbs, 4);

      /* All 4 CBs merged into 1 VDM render! */
      CHECK(recorded_count == 1);
      CHECK(recorded[0].hdr.cmd_type == DRM_ASAHI_CMD_RENDER);
      CHECK((recorded[0].render.flags & DRM_ASAHI_RENDER_DBIAS_IS_INT) != 0);

      /* Verify patched PPP index words:
       * CB1: (0, 0) untouched
       * CB2: scissor +1 -> (1, 0), dbias +0
       * CB3 draw 0: scissor +2, dbias +1 -> (2, 1)
       * CB3 draw 1: scissor +2, dbias +1 -> (3, 2)
       * CB4: subarray match scissor=1, dbias=2 -> (1, 2) */
      CHECK(ppp_w[0] == (0u | (0u << 16)));
      CHECK(ppp_w[1] == (1u | (0u << 16)));
      CHECK(ppp_w[2] == (2u | (1u << 16)));
      CHECK(ppp_w[3] == (3u | (2u << 16)));
      CHECK(ppp_w[4] == (1u | (2u << 16)));
      CHECK(!cs1->inter_patched_ppp);
      CHECK(cs2->inter_patched_ppp);
      CHECK(cs3->inter_patched_ppp);
      CHECK(cs4->inter_patched_ppp);
      /* All 4 CB VDM streams MUST remain completely immutable (untouched
       * STREAM_TERMINATE); merged prefix runs from queue context scratch BO
       * and jumps to cs4->addr. */
      CHECK(((uint32_t *)cs1->current - 8)[0] == (6u << 29));
      CHECK(((uint32_t *)cs2->current - 8)[0] == (6u << 29));
      CHECK(((uint32_t *)cs3->current - 8)[0] == (6u << 29));
      CHECK(((uint32_t *)cs4->current - 8)[0] == (6u << 29));
      CHECK(last_alloc_ctx_bo != NULL);
      uint64_t vdm_base = recorded[0].render.vdm_ctrl_stream_base;
      CHECK(vdm_base >= last_alloc_ctx_bo->va->addr &&
            vdm_base + AGX_VDM_STREAM_LINK_LENGTH <=
               last_alloc_ctx_bo->va->addr + last_alloc_ctx_bo->size);
      uint32_t expected_jmp[2];
      agx_vdm_jump(expected_jmp, cs4->addr - AGX_APPLE9_RENDER_CONTEXT_BASE);
      const uint32_t *vdm_mem =
         (const uint32_t *)((const uint8_t *)last_alloc_ctx_bo->_map +
                            (vdm_base - last_alloc_ctx_bo->va->addr));
      CHECK(vdm_mem[0] == expected_jmp[0] && vdm_mem[1] == expected_jmp[1]);

      /* Verify concatenated GPU scratch tables contain exact 4 scissors and 3
       * depth-bias entries (CB4 subarray hit did not grow either table). */
      CHECK(last_alloc_main_bo != NULL);
      uint64_t sc_base = recorded[0].render.isp_scissor_base;
      uint64_t db_base = recorded[0].render.isp_dbias_base;
      CHECK(sc_base >= last_alloc_main_bo->va->addr &&
            sc_base + 4 * AGX_SCISSOR_LENGTH <=
               last_alloc_main_bo->va->addr + last_alloc_main_bo->size);
      CHECK(db_base >= last_alloc_main_bo->va->addr &&
            db_base + 3 * AGX_DEPTH_BIAS_LENGTH <=
               last_alloc_main_bo->va->addr + last_alloc_main_bo->size);
      const uint8_t *sc_mem =
         (const uint8_t *)last_alloc_main_bo->_map +
         (sc_base - last_alloc_main_bo->va->addr);
      const uint8_t *db_mem =
         (const uint8_t *)last_alloc_main_bo->_map +
         (db_base - last_alloc_main_bo->va->addr);
      CHECK(memcmp(sc_mem, sc, 4 * sizeof(sc[0])) == 0);
      CHECK(memcmp(db_mem, db, 3 * sizeof(db[0])) == 0);

      /* Resubmit CB3 standalone: MUST restore original PPP index words and
       * submit using CB3's original VDM and uploaded table bases! */
      submit_cmds(&e, &cb3, 1);
      CHECK(recorded_count == 1);
      CHECK(!cs3->inter_patched_ppp);
      CHECK(ppp_w[2] == (0u | (0u << 16)));
      CHECK(ppp_w[3] == (1u | (1u << 16)));
      CHECK(((uint32_t *)cs3->current - 8)[0] == (6u << 29));
      CHECK(recorded[0].render.vdm_ctrl_stream_base == cs3->addr);
      CHECK(recorded[0].render.isp_scissor_base == cs3->uploaded_scissor);
      CHECK(recorded[0].render.isp_dbias_base == cs3->uploaded_zbias);

      /* Resubmit CB1..CB4 again: submit_count > 0 blocks non-prefix PPP
       * relocation so all 4 restore cleanly and submit as 4 standalone VDMs! */
      submit_cmds(&e, cbs, 4);
      CHECK(recorded_count == 4);
      CHECK(ppp_w[0] == (0u | (0u << 16)));
      CHECK(ppp_w[1] == (0u | (0u << 16)));
      CHECK(ppp_w[2] == (0u | (0u << 16)));
      CHECK(ppp_w[3] == (1u | (1u << 16)));
      CHECK(ppp_w[4] == (0u | (0u << 16)));
      CHECK(!cs1->inter_patched_ppp && !cs2->inter_patched_ppp &&
            !cs3->inter_patched_ppp && !cs4->inter_patched_ppp);

      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      cmd_destroy(cb4);
      env_fini(&e);
   }

   /* Part 2: Simultaneous-use CB MUST NOT be patched or relocated. */
   {
      struct test_env e;
      env_init(&e);
      uint32_t ppp_w[2] = {0};
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      struct hk_cs *cs1 = cmd_add_vdm(&e, cb1, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[0], NULL, U_TRISTATE_UNSET);
      cs_add_ppp_patch(cs1, &ppp_w[0], 0, 0);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cb2->simultaneous_use = true;
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[1], NULL, U_TRISTATE_UNSET);
      cs_add_ppp_patch(cs2, &ppp_w[1], 0, 0);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2};
      submit_cmds(&e, cbs, 2);
      CHECK(recorded_count == 2);
      CHECK(ppp_w[1] == 0);
      CHECK(!cs2->inter_patched_ppp);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      env_fini(&e);
   }

   /* Part 2b: Simultaneous-use and repeated-submit CBs with prefix-compatible
    * tables (VDM) or compute streams (CDM) MUST merge cleanly via immutable
    * queue scratch BOs without mutating any CB BO! */
   {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      cb1->simultaneous_use = true;
      struct hk_cs *cs1 = cmd_add_vdm(&e, cb1, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[0], NULL, U_TRISTATE_UNSET);
      /* Put non-empty VDM prefix words before STREAM_TERMINATE in cs1 so we
       * verify exact payload copy + trailing jump in context scratch BO. */
      uint32_t *cs1_buf = cs1->start;
      cs1_buf[0] = 0x11223344u;
      cs1_buf[1] = 0x55667788u;
      cs1_buf[2] = 0x99aabbcdu;
      cs1_buf[3] = 0xdeadbeefu;
      cs1->current = agx_vdm_terminate(cs1_buf + 4);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cb2->simultaneous_use = true;
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[0], NULL, U_TRISTATE_UNSET);

      struct hk_cmd_buffer *vdms[] = {cb1, cb2};
      for (unsigned rep = 0; rep < 2; ++rep) {
         submit_cmds(&e, vdms, 2);
         CHECK(recorded_count == 1);
         CHECK(recorded[0].hdr.cmd_type == DRM_ASAHI_CMD_RENDER);
         CHECK(recorded[0].render.vdm_ctrl_stream_base != cs1->addr);
         CHECK(((uint32_t *)cs1->current - 8)[0] == (6u << 29));
         CHECK(((uint32_t *)cs2->current - 8)[0] == (6u << 29));
         CHECK(!cs1->inter_patched_ppp && !cs2->inter_patched_ppp);
         CHECK(last_alloc_ctx_bo != NULL);
         uint64_t vdm_base = recorded[0].render.vdm_ctrl_stream_base;
         CHECK(vdm_base >= last_alloc_ctx_bo->va->addr &&
               vdm_base + 24 <=
                  last_alloc_ctx_bo->va->addr + last_alloc_ctx_bo->size);
         const uint32_t *vdm_mem =
            (const uint32_t *)((const uint8_t *)last_alloc_ctx_bo->_map +
                               (vdm_base - last_alloc_ctx_bo->va->addr));
         CHECK(vdm_mem[0] == 0x11223344u && vdm_mem[1] == 0x55667788u &&
               vdm_mem[2] == 0x99aabbcdu && vdm_mem[3] == 0xdeadbeefu);
         uint32_t exp_vdm_jmp[2];
         agx_vdm_jump(exp_vdm_jmp, cs2->addr - AGX_APPLE9_RENDER_CONTEXT_BASE);
         CHECK(vdm_mem[4] == exp_vdm_jmp[0] && vdm_mem[5] == exp_vdm_jmp[1]);
      }

      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      cb3->simultaneous_use = true;
      struct hk_cs *cs3 = cmd_add_cdm(&e, cb3, HK_SYNC_COMPUTE);
      const uint32_t orig_flush3 = *cs3->end_flush;
      struct hk_cmd_buffer *cb4 = cmd_create(e.dev);
      cb4->simultaneous_use = true;
      struct hk_cs *cs4 = cmd_add_cdm(&e, cb4, HK_SYNC_COMPUTE);
      const uint32_t orig_flush4 = *cs4->end_flush;

      struct hk_cmd_buffer *cdms[] = {cb3, cb4};
      for (unsigned rep = 0; rep < 2; ++rep) {
         submit_cmds(&e, cdms, 2);
         CHECK(recorded_count == 1);
         CHECK(recorded[0].hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE);
         CHECK(recorded[0].compute.cdm_ctrl_stream_base != cs3->addr);
         /* Both CB CDM BOs remain 100% immutable (original barrier & term). */
         CHECK(*cs3->end_flush == orig_flush3);
         CHECK(*cs4->end_flush == orig_flush4);
         CHECK(((uint32_t *)cs3->current - 2)[0] == (2u << 29));
         CHECK(((uint32_t *)cs4->current - 2)[0] == (2u << 29));
         /* Scratch CDM buffer has narrowed barrier + jump to cs4->addr. */
         CHECK(last_alloc_main_bo != NULL);
         uint64_t cdm_base = recorded[0].compute.cdm_ctrl_stream_base;
         CHECK(cdm_base >= last_alloc_main_bo->va->addr &&
               cdm_base + 12 <=
                  last_alloc_main_bo->va->addr + last_alloc_main_bo->size);
         const uint32_t *cdm_mem =
            (const uint32_t *)((const uint8_t *)last_alloc_main_bo->_map +
                               (cdm_base - last_alloc_main_bo->va->addr));
         CHECK(cdm_mem[0] == 0x60000160u);
         uint32_t exp_cdm_jmp[2];
         agx_cdm_jump(exp_cdm_jmp, cs4->addr);
         CHECK(cdm_mem[1] == exp_cdm_jmp[0] && cdm_mem[2] == exp_cdm_jmp[1]);
      }

      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      cmd_destroy(cb4);
      env_fini(&e);
   }

   /* Part 3: UINT16_MAX table overflow guard MUST split cleanly instead of
    * overflowing 16-bit PPP indices. */
   {
      struct test_env e;
      env_init(&e);
      uint32_t ppp_w[2] = {0};
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      struct hk_cs *cs1 = cmd_add_vdm(&e, cb1, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[0], NULL, U_TRISTATE_UNSET);
      /* Grow cs1->scissor to UINT16_MAX entries so appending 1 more overflows. */
      CHECK(util_dynarray_resize(&cs1->scissor, struct agx_scissor_packed,
                                 UINT16_MAX));
      memset(cs1->scissor.data, 0, cs1->scissor.size);
      memcpy(cs1->scissor.data, &sc[0], sizeof(sc[0]));
      cs_add_ppp_patch(cs1, &ppp_w[0], 0, 0);

      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[1], NULL, U_TRISTATE_UNSET);
      cs_add_ppp_patch(cs2, &ppp_w[1], 0, 0);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2};
      submit_cmds(&e, cbs, 2);
      CHECK(recorded_count == 2);
      CHECK(ppp_w[1] == 0);
      CHECK(!cs2->inter_patched_ppp);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      env_fini(&e);
   }

   /* Part 4 (Minor 3b): Peak oversized scratch BOs (> 64 KiB) MUST retire once
    * idle when normal (<= 64 KiB) uploads follow, rather than being reused
    * indefinitely by small uploads; oversized uploads still reuse an idle
    * oversized BO. */
   {
      struct test_env e;
      env_init(&e);
      e.dev->dev.fd = 1;
      mock_completed_timeline = 0;

      /* Helper scissor entry count: 4097 * 16 B = 65552 B (> 64 KiB -> 80 KiB BO). */
      const unsigned big_n = 4097;
      uint32_t ppp_w[4] = {0};

      /* Submit 1: oversized concatenated scissor table (> 64 KiB). */
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      struct hk_cs *cs1 = cmd_add_vdm(&e, cb1, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[0], NULL, U_TRISTATE_UNSET);
      CHECK(util_dynarray_resize(&cs1->scissor, struct agx_scissor_packed,
                                 big_n - 1));
      memset(cs1->scissor.data, 0, cs1->scissor.size);
      memcpy(cs1->scissor.data, &sc[0], sizeof(sc[0]));
      cs_add_ppp_patch(cs1, &ppp_w[0], 0, 0);

      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[1], NULL, U_TRISTATE_UNSET);
      cs_add_ppp_patch(cs2, &ppp_w[1], 0, 0);

      struct hk_cmd_buffer *cbs1[] = {cb1, cb2};
      submit_cmds(&e, cbs1, 2);
      CHECK(recorded_count == 1);
      CHECK(live_main_bos == 1);
      CHECK(last_alloc_main_bo != NULL && last_alloc_main_bo->size > 64 * 1024);
      const unsigned alloc_after_big1 = main_alloc_seq;

      /* Complete Submit 1, then run another oversized upload: MUST reuse the
       * idle oversized BO without allocating a second one. */
      mock_completed_timeline = e.queue->drm.timeline_value;

      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      struct hk_cs *cs3 = cmd_add_vdm(&e, cb3, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[0], NULL, U_TRISTATE_UNSET);
      CHECK(util_dynarray_resize(&cs3->scissor, struct agx_scissor_packed,
                                 big_n - 1));
      memset(cs3->scissor.data, 0, cs3->scissor.size);
      memcpy(cs3->scissor.data, &sc[0], sizeof(sc[0]));
      cs_add_ppp_patch(cs3, &ppp_w[2], 0, 0);

      struct hk_cmd_buffer *cb4 = cmd_create(e.dev);
      struct hk_cs *cs4 = cmd_add_vdm(&e, cb4, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[2], NULL, U_TRISTATE_UNSET);
      cs_add_ppp_patch(cs4, &ppp_w[3], 0, 0);

      struct hk_cmd_buffer *cbs2[] = {cb3, cb4};
      submit_cmds(&e, cbs2, 2);
      CHECK(recorded_count == 1);
      CHECK(live_main_bos == 1);
      CHECK(main_alloc_seq == alloc_after_big1);

      /* Complete Submit 2, then run a small (<= 64 KiB) upload: MUST retire
       * the oversized BO and allocate a standard 64 KiB BO instead! */
      mock_completed_timeline = e.queue->drm.timeline_value;

      struct hk_cmd_buffer *cb5 = cmd_create(e.dev);
      struct hk_cs *cs5 = cmd_add_vdm(&e, cb5, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[0], NULL, U_TRISTATE_UNSET);
      cs_add_ppp_patch(cs5, &ppp_w[0], 0, 0);
      struct hk_cmd_buffer *cb6 = cmd_create(e.dev);
      struct hk_cs *cs6 = cmd_add_vdm(&e, cb6, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[3], NULL, U_TRISTATE_UNSET);
      cs_add_ppp_patch(cs6, &ppp_w[1], 0, 0);

      struct hk_cmd_buffer *cbs3[] = {cb5, cb6};
      submit_cmds(&e, cbs3, 2);
      CHECK(recorded_count == 1);
      CHECK(live_main_bos == 1);
      CHECK(last_alloc_main_bo != NULL && last_alloc_main_bo->size == 64 * 1024);

      /* Also verify when an idle oversized BO precedes an idle 64 KiB BO in
       * scratch_bos: start a fresh env, allocate oversized while in-flight,
       * then a 64 KiB BO after it -> list is [oversized, 64 KiB]. Complete
       * both, then submit an exact 64 KiB table forcing reclaim: MUST free
       * the oversized BO and reuse the 64 KiB BO with zero new allocations. */
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      cmd_destroy(cb4);
      cmd_destroy(cb5);
      cmd_destroy(cb6);
      env_fini(&e);
   }
   {
      struct test_env e;
      env_init(&e);
      e.dev->dev.fd = 1;
      mock_completed_timeline = 0;

      const unsigned big_n = 4097;
      uint32_t ppp_w[4] = {0};

      /* Submit 1: oversized BO (in-flight -> first in scratch_bos). */
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      struct hk_cs *cs1 = cmd_add_vdm(&e, cb1, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[0], NULL, U_TRISTATE_UNSET);
      CHECK(util_dynarray_resize(&cs1->scissor, struct agx_scissor_packed,
                                 big_n - 1));
      memset(cs1->scissor.data, 0, cs1->scissor.size);
      memcpy(cs1->scissor.data, &sc[0], sizeof(sc[0]));
      cs_add_ppp_patch(cs1, &ppp_w[0], 0, 0);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[1], NULL, U_TRISTATE_UNSET);
      cs_add_ppp_patch(cs2, &ppp_w[1], 0, 0);
      struct hk_cmd_buffer *cbs1[] = {cb1, cb2};
      submit_cmds(&e, cbs1, 2);
      CHECK(recorded_count == 1);
      CHECK(live_main_bos == 1);

      /* Submit 2 (while Submit 1 still in-flight): small table allocates a
       * standard 64 KiB BO AFTER the oversized BO -> [80 KiB, 64 KiB]. */
      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      struct hk_cs *cs3 = cmd_add_vdm(&e, cb3, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[0], NULL, U_TRISTATE_UNSET);
      cs_add_ppp_patch(cs3, &ppp_w[2], 0, 0);
      struct hk_cmd_buffer *cb4 = cmd_create(e.dev);
      struct hk_cs *cs4 = cmd_add_vdm(&e, cb4, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[2], NULL, U_TRISTATE_UNSET);
      cs_add_ppp_patch(cs4, &ppp_w[3], 0, 0);
      struct hk_cmd_buffer *cbs2[] = {cb3, cb4};
      submit_cmds(&e, cbs2, 2);
      CHECK(recorded_count == 1);
      CHECK(live_main_bos == 2);
      const unsigned alloc_before_reclaim = main_alloc_seq;

      /* Complete both, then submit an exact 64 KiB table (4096 * 16 B) that
       * overflows scratch_cur's remaining tail and forces reclaim. */
      mock_completed_timeline = e.queue->drm.timeline_value;
      struct hk_cmd_buffer *cb5 = cmd_create(e.dev);
      struct hk_cs *cs5 = cmd_add_vdm(&e, cb5, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[0], NULL, U_TRISTATE_UNSET);
      CHECK(util_dynarray_resize(&cs5->scissor, struct agx_scissor_packed,
                                 4095));
      memset(cs5->scissor.data, 0, cs5->scissor.size);
      memcpy(cs5->scissor.data, &sc[0], sizeof(sc[0]));
      cs_add_ppp_patch(cs5, &ppp_w[0], 0, 0);
      struct hk_cmd_buffer *cb6 = cmd_create(e.dev);
      struct hk_cs *cs6 = cmd_add_vdm(&e, cb6, &shadow, HK_SYNC_GRAPHICS,
                                      &sc[3], NULL, U_TRISTATE_UNSET);
      cs_add_ppp_patch(cs6, &ppp_w[1], 0, 0);
      struct hk_cmd_buffer *cbs3[] = {cb5, cb6};
      submit_cmds(&e, cbs3, 2);
      CHECK(recorded_count == 1);
      CHECK(live_main_bos == 1);
      CHECK(main_alloc_seq == alloc_before_reclaim);

      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      cmd_destroy(cb4);
      cmd_destroy(cb5);
      cmd_destroy(cb6);
      env_fini(&e);
   }
}

/* Helper that classifies a dynamic rendering pass and runs
 * hk_render_track_draw_inter_merge() on a real hk_cmd_buffer + hk_cs, then
 * mirrors hk_CmdEndRendering2KHR's feedback_color/inter_merge_end_ok checks so
 * end-to-end queue_submit() tests exercise the exact production logic. */
struct general_pass_cfg {
   VkImageLayout color_layout;
   VkImageLayout depth_layout;
   VkAttachmentLoadOp color_load_op;
   VkAttachmentLoadOp depth_load_op;
   VkImageUsageFlags color_usage;
   VkImageUsageFlags depth_usage;
   uint32_t img_width;
   uint32_t img_height;
   bool color_aliased;
   bool color_feedback_info;
   bool include_depth;
   bool include_stencil;
   uint8_t color_write_mask;
   bool color_write_enable;
   uint8_t color_map0;
   bool depth_test_enable;
   bool depth_write_enable;
   bool depth_bounds_test_enable;
   VkCompareOp depth_compare_op;
   bool stencil_test_enable;
   uint8_t stencil_write_mask;
   VkStencilOp stencil_pass_op;
   bool custom_stencil_faces;
   struct vk_stencil_test_face_state stencil_front;
   struct vk_stencil_test_face_state stencil_back;
   VkCullModeFlags cull_mode;
   VkPrimitiveTopology primitive_topology;
   bool rasterizer_discard;
   uint32_t sample_mask;
   VkImageAspectFlags dyn_feedback_loops;
   VkPipelineCreateFlags2KHR pipeline_flags;
   bool set_rp_attachments;
   enum vk_rp_attachment_flags rp_attachments;
   bool elided_partial_load;
   bool has_fs;
   bool fs_compiled;
   uint8_t fs_reads;
   uint8_t fs_color_outputs;
   uint8_t fs_undefined_colors;
   bool fs_color_self_dep;
   bool fs_zs_self_dep;
   VkRect2D render_area;
};

static struct general_pass_cfg
general_pass_default(void)
{
   return (struct general_pass_cfg){
      .color_layout = VK_IMAGE_LAYOUT_GENERAL,
      .depth_layout = VK_IMAGE_LAYOUT_GENERAL,
      .color_load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
      .depth_load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
      .color_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
      .depth_usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
      .img_width = 1920,
      .img_height = 1080,
      .color_write_mask = 0xfu,
      .color_write_enable = true,
      .color_map0 = 0,
      .depth_test_enable = true,
      .depth_write_enable = true,
      .depth_compare_op = VK_COMPARE_OP_ALWAYS,
      .stencil_pass_op = VK_STENCIL_OP_KEEP,
      .primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      .sample_mask = 0xffffu,
      .has_fs = true,
      .fs_compiled = true,
      .fs_reads = HK_READS_IMAGES,
      .fs_color_outputs = 0x1u,
      .render_area = {{0, 0}, {1920, 1080}},
   };
}

static void
setup_general_pass_cs(struct test_env *e, struct hk_cmd_buffer *cb,
                      struct hk_image *color_img, struct hk_image_view *color_view,
                      struct hk_image *ds_img, struct hk_image_view *ds_view,
                      const struct general_pass_cfg *cfg,
                      const struct agx_scissor_packed *sc)
{
   color_img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   color_img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   color_img->vk.usage = cfg->color_usage;
   color_img->vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   color_img->vk.extent = (VkExtent3D){cfg->img_width, cfg->img_height, 1};
   color_img->vk.samples = 1;
   color_img->has_unsafe_alias = cfg->color_aliased;
   color_img->plane_count = 1;
   color_img->planes[0].layout.tiling = AIL_TILING_GPU;

   color_view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   color_view->vk.image = &color_img->vk;
   color_view->vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   color_view->planes[0].image_plane = 0;

   ds_img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   ds_img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   ds_img->vk.usage = cfg->depth_usage;
   ds_img->vk.stencil_usage = cfg->depth_usage;
   ds_img->vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   ds_img->vk.extent = (VkExtent3D){cfg->img_width, cfg->img_height, 1};
   ds_img->vk.samples = 1;
   ds_img->plane_count = 2;
   ds_img->planes[0].layout.tiling = AIL_TILING_GPU;
   ds_img->planes[1].layout.tiling = AIL_TILING_GPU;

   ds_view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   ds_view->vk.image = &ds_img->vk;
   ds_view->vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   ds_view->planes[0].image_plane = 0;

   VkAttachmentFeedbackLoopInfoEXT fb_info = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_FEEDBACK_LOOP_INFO_EXT,
      .feedbackLoopEnable = cfg->color_feedback_info,
   };
   VkRenderingAttachmentInfo color_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = cfg->color_feedback_info ? &fb_info : NULL,
      .imageView = hk_image_view_to_handle(color_view),
      .imageLayout = cfg->color_layout,
      .loadOp = cfg->color_load_op,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingAttachmentInfo depth_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = cfg->include_depth ? hk_image_view_to_handle(ds_view)
                                      : VK_NULL_HANDLE,
      .imageLayout = cfg->depth_layout,
      .loadOp = cfg->depth_load_op,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingAttachmentInfo stencil_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = cfg->include_stencil ? hk_image_view_to_handle(ds_view)
                                        : VK_NULL_HANDLE,
      .imageLayout = cfg->depth_layout,
      .loadOp = cfg->depth_load_op,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo rinfo = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = cfg->render_area,
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color_att,
      .pDepthAttachment = cfg->include_depth ? &depth_att : NULL,
      .pStencilAttachment = cfg->include_stencil ? &stencil_att : NULL,
   };

   struct hk_inter_att_classify classify;
   hk_render_classify_inter_merge_attachments(&rinfo, &classify);

   struct hk_rendering_state *render = &cb->state.gfx.render;
   memset(render, 0, sizeof(*render));
   render->cr.width = cfg->img_width;
   render->cr.height = cfg->img_height;
   render->color_att_count = 1;
   render->color_att[0].iview = color_view;
   render->color_att[0].vk_format = VK_FORMAT_R8G8B8A8_UNORM;
   if (cfg->include_depth)
      render->depth_att.iview = ds_view;
   if (cfg->include_stencil)
      render->stencil_att.iview = ds_view;
   render->tilebuffer.nr_samples = 1;
   render->area = cfg->render_area;
   render->always_sample_mask = classify.always_sample_mask;
   render->general_sample_mask = classify.general_sample_mask;
   render->general_input_mask = classify.general_input_mask;
   render->att_written_init = classify.initial_written_any;
   render->clear_written_full_mask = classify.initial_written_full;
   render->has_sampleable_layout = classify.has_sampleable_layout;
   render->unaligned_sampleable =
      render->has_sampleable_layout && hk_render_area_unaligned(render);
   render->att_aliased = classify.att_aliased;
   render->feedback =
      cfg->dyn_feedback_loops != 0 || cfg->color_feedback_info ||
      cfg->color_layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT ||
      (cfg->color_layout == VK_IMAGE_LAYOUT_GENERAL &&
       cfg->color_load_op == VK_ATTACHMENT_LOAD_OP_NONE);

   struct hk_cs *cs = cmd_add_vdm(e, cb, &color_img->vk, HK_SYNC_GRAPHICS, sc,
                                  NULL, U_TRISTATE_UNSET);
   cs->inter_att_written = classify.initial_written_any;
   cs->inter_att_may_sample = classify.always_sample_mask;
   cs->inter_att_sampleable_layout = classify.has_sampleable_layout;
   cs->inter_area_mixed = render->unaligned_sampleable;
   cs->inter_att_aliased = classify.att_aliased;
   cs->inter_elided_partial_load = cfg->elided_partial_load;
   cs->inter_area = cfg->render_area;
   if (cfg->include_depth) {
      cs->inter_key.image[HK_MAX_RTS] = &ds_img->vk;
      cs->inter_key.format[HK_MAX_RTS] = VK_FORMAT_D32_SFLOAT_S8_UINT;
      cs->inter_key.ds_area = cfg->render_area;
      cs->inter_ds_store_mask |= BITFIELD_BIT(0);
   }
   if (cfg->include_stencil) {
      cs->inter_key.image[HK_MAX_RTS + 1] = &ds_img->vk;
      cs->inter_key.format[HK_MAX_RTS + 1] = VK_FORMAT_D32_SFLOAT_S8_UINT;
      cs->inter_key.ds_area = cfg->render_area;
      cs->inter_ds_store_mask |= BITFIELD_BIT(1);
   }

   struct vk_dynamic_graphics_state *dyn = &cb->vk.dynamic_graphics_state;
   memset(dyn, 0, sizeof(*dyn));
   if (cfg->pipeline_flags) {
      struct vk_graphics_pipeline_state pstate = {
         .pipeline_flags = cfg->pipeline_flags,
      };
      struct vk_dynamic_graphics_state pdyn;
      memset(&pdyn, 0, sizeof(pdyn));
      vk_dynamic_graphics_state_fill(&pdyn, &pstate);
      vk_cmd_set_dynamic_graphics_state(&cb->vk, &pdyn);
   }
   dyn->feedback_loops = cfg->dyn_feedback_loops;
   if (cfg->set_rp_attachments) {
      dyn->rp.attachments = cfg->rp_attachments;
      BITSET_SET(dyn->set, MESA_VK_DYNAMIC_RP_ATTACHMENTS);
   }
   dyn->ia.primitive_topology = cfg->primitive_topology;
   dyn->rs.cull_mode = cfg->cull_mode;
   dyn->rs.rasterizer_discard_enable = cfg->rasterizer_discard;
   dyn->ms.rasterization_samples = 1;
   dyn->ms.sample_mask = cfg->sample_mask;
   dyn->cb.color_write_enables = cfg->color_write_enable ? 1u : 0u;
   dyn->cb.attachments[0].write_mask = cfg->color_write_mask;
   dyn->cal.color_map[0] = cfg->color_map0;
   dyn->ds.depth.test_enable = cfg->depth_test_enable;
   dyn->ds.depth.write_enable = cfg->depth_write_enable;
   dyn->ds.depth.bounds_test.enable = cfg->depth_bounds_test_enable;
   dyn->ds.depth.compare_op = cfg->depth_compare_op;
   dyn->ds.stencil.test_enable = cfg->stencil_test_enable;
   if (cfg->custom_stencil_faces) {
      dyn->ds.stencil.front = cfg->stencil_front;
      dyn->ds.stencil.back = cfg->stencil_back;
   } else {
      dyn->ds.stencil.front.write_mask = cfg->stencil_write_mask;
      dyn->ds.stencil.back.write_mask = cfg->stencil_write_mask;
      dyn->ds.stencil.front.op.pass = cfg->stencil_pass_op;
      dyn->ds.stencil.front.op.fail = VK_STENCIL_OP_KEEP;
      dyn->ds.stencil.front.op.depth_fail = VK_STENCIL_OP_KEEP;
      dyn->ds.stencil.front.op.compare = VK_COMPARE_OP_ALWAYS;
      dyn->ds.stencil.back.op = dyn->ds.stencil.front.op;
   }

   /* Allocate a minimal hk_api_shader with 1 hk_shader variant on stack. */
   struct {
      struct hk_api_shader api;
      struct hk_shader v0;
   } fs_storage;
   memset(&fs_storage, 0, sizeof(fs_storage));
   fs_storage.api.compiled = cfg->fs_compiled;
   fs_storage.api.pre_raster_reads = cfg->fs_reads;
   fs_storage.api.fs_color_outputs = cfg->fs_color_outputs;
   fs_storage.api.fs_undefined_colors = cfg->fs_undefined_colors;
   fs_storage.api.color_self_dep = cfg->fs_color_self_dep;
   fs_storage.api.zs_self_dep = cfg->fs_zs_self_dep;
   cb->state.gfx.shaders[MESA_SHADER_FRAGMENT] =
      cfg->has_fs ? &fs_storage.api : NULL;

   hk_render_track_draw_inter_merge(cb, cs);

   /* Mirror hk_CmdEndRendering2KHR: render->feedback sets feedback_color and
    * disqualifies inter_merge_end_ok. */
   cs->feedback_color |= render->feedback;
   if (render->feedback)
      cs->inter_merge_end_ok = false;

   cb->state.gfx.shaders[MESA_SHADER_FRAGMENT] = NULL;
}

static void
run_general_pair(const struct general_pass_cfg *p1,
                 const struct general_pass_cfg *p2, bool att_only_barrier,
                 bool expect_merge)
{
   struct test_env e;
   env_init(&e);
   struct agx_scissor_packed sc = {.opaque = {11, 22, 33, 44}};
   struct hk_image color_img = {0}, ds_img = {0};
   struct hk_image_view color_view = {0}, ds_view = {0};

   struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
   setup_general_pass_cs(&e, cb1, &color_img, &color_view, &ds_img, &ds_view,
                         p1, &sc);

   struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
   cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, att_only_barrier);
   setup_general_pass_cs(&e, cb2, &color_img, &color_view, &ds_img, &ds_view,
                         p2, &sc);

   struct hk_cmd_buffer *cbs[] = {cb1, cb2};
   submit_cmds(&e, cbs, 2);
   if (expect_merge) {
      CHECK(recorded_count == 1);
   } else {
      CHECK(recorded_count == 2);
      CHECK(recorded[1].hdr.vdm_barrier == 1);
   }

   cmd_destroy(cb1);
   cmd_destroy(cb2);
   env_fini(&e);
}

/* End-to-end Vulkan 1.3/1.4 unified image layouts (VK_IMAGE_LAYOUT_GENERAL)
 * inter-CB VDM merge tests:
 *  - Normal write-only GENERAL render passes (vkd3d-proton / Elden Ring) MUST
 *    merge across both att_only and non-att barriers.
 *  - Every legal Vulkan WAR and RAW counterexample MUST NOT merge. */
static void
test_general_unified_layout_merge_and_war_raw(void)
{
   /* 1. Valid vkd3d-proton GENERAL write-only color+depth passes (FS samples
    * other textures, writes full RT0 + depth unconditionally, no feedback loop)
    * -> MUST merge across BOTH att_only and non-att barriers! Also verify
    * LOAD_OP_CLEAR in Pass 1 with depthCompareOp=LESS merges across att_only. */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.include_depth = true;
      struct general_pass_cfg p2 = p1;
      run_general_pair(&p1, &p2, true /* att_only */, true /* merge */);
      run_general_pair(&p1, &p2, false /* non-att */, true /* merge */);

      p1.color_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
      p1.depth_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
      p1.depth_compare_op = VK_COMPARE_OP_LESS;
      p2.depth_compare_op = VK_COMPARE_OP_LESS;
      run_general_pair(&p1, &p2, true /* att_only */, true /* merge */);
   }

   /* 2. Valid GENERAL pass with read-only depth + unused stencil in BOTH passes
    * (e.g. Z-prepass finished; neither Pass 1 nor Pass 2 writes depth/stencil,
    * both write RT0) -> MUST merge! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.include_depth = true;
      p1.include_stencil = true;
      p1.depth_write_enable = false;
      p1.stencil_test_enable = false;
      struct general_pass_cfg p2 = p1;
      run_general_pair(&p1, &p2, true, true);
      run_general_pair(&p1, &p2, false, true);
   }

   /* 3. Valid GENERAL pass when image lacks SAMPLED/STORAGE/INPUT_ATTACHMENT
    * usage -> even with colorWriteMask=0 + FS read in Pass 1 and write in
    * Pass 2, attachment can never be read by a shader -> MUST merge! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.color_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      p1.color_write_mask = 0;
      struct general_pass_cfg p2 = general_pass_default();
      p2.color_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      run_general_pair(&p1, &p2, true, true);
      run_general_pair(&p1, &p2, false, true);
   }

   /* 4. Valid GENERAL pass when Pass 1 has NO FS image reads (untextured FS or
    * NULL FS) even with colorWriteMask=0 -> MUST merge across att_only! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.color_write_mask = 0;
      p1.fs_reads = 0;
      struct general_pass_cfg p2 = general_pass_default();
      run_general_pair(&p1, &p2, true, true);

      p1.has_fs = false;
      run_general_pair(&p1, &p2, true, true);
   }

   /* 5. Valid GENERAL pass with identical partial colorWriteMask=RGB (0x7) in
    * BOTH passes (neither writes A, so may_sample=A is disjoint from written=RGB)
    * -> MUST merge! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.color_write_mask = 0x7u;
      struct general_pass_cfg p2 = p1;
      run_general_pair(&p1, &p2, true, true);
      run_general_pair(&p1, &p2, false, true);
   }

   /* 6. Valid GENERAL pass with LOAD_OP_CLEAR in Pass 1 (clears all components
    * across renderArea before draw) -> Pass 1 cannot legally sample RT0 even
    * if Pass 1's draw has colorWriteMask=0 (no feedback loop, same renderArea)
    * -> MUST merge! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.color_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
      p1.color_write_mask = 0;
      struct general_pass_cfg p2 = general_pass_default();
      run_general_pair(&p1, &p2, true, true);
   }

   /* --- LEGAL VULKAN WAR & RAW COUNTEREXAMPLES (EVERY ONE MUST SPLIT!) --- */

   /* 7. WAR: Pass 1 has colorWriteMask=0 (or colorWriteEnable=false) + FS read
    * in GENERAL, att_only barrier, Pass 2 writes RT0 -> MUST NOT merge! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.color_write_mask = 0;
      struct general_pass_cfg p2 = general_pass_default();
      run_general_pair(&p1, &p2, true, false);

      p1 = general_pass_default();
      p1.color_write_enable = false;
      run_general_pair(&p1, &p2, true, false);
   }

   /* 8. WAR: Pass 1 has depthWriteEnable=false (or depthTestEnable=false or
    * depthCompareOp=NEVER or stencilTestEnable=false) + FS read in GENERAL,
    * att_only barrier, Pass 2 writes depth/stencil -> MUST NOT merge! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.include_depth = true;
      p1.depth_write_enable = false;
      struct general_pass_cfg p2 = general_pass_default();
      p2.include_depth = true;
      run_general_pair(&p1, &p2, true, false);

      p1.depth_write_enable = true;
      p1.depth_test_enable = false;
      run_general_pair(&p1, &p2, true, false);

      p1.depth_test_enable = true;
      p1.depth_compare_op = VK_COMPARE_OP_NEVER;
      run_general_pair(&p1, &p2, true, false);

      p1 = general_pass_default();
      p1.include_stencil = true;
      p1.stencil_test_enable = false;
      p2 = general_pass_default();
      p2.include_stencil = true;
      p2.stencil_test_enable = true;
      p2.stencil_write_mask = 0xffu;
      p2.stencil_pass_op = VK_STENCIL_OP_REPLACE;
      run_general_pair(&p1, &p2, true, false);
   }

   /* 9. WAR & RAW: Partial component disjointness — Pass 1 writes R (0x1) and
    * may read GBA (0xe), Pass 2 writes G (0x2) or RGBA (0xf) -> MUST NOT merge!
    * Symmetric RAW: Pass 1 writes RGBA (0xf), non-att barrier, Pass 2 writes
    * RGB (0x7) and may read A (0x8) -> MUST NOT merge! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.color_write_mask = 0x1u;
      struct general_pass_cfg p2 = general_pass_default();
      p2.color_write_mask = 0x2u;
      run_general_pair(&p1, &p2, true, false);
      p2.color_write_mask = 0xfu;
      run_general_pair(&p1, &p2, true, false);

      p1 = general_pass_default();
      p2 = general_pass_default();
      p2.color_write_mask = 0x7u;
      run_general_pair(&p1, &p2, false /* non-att RAW */, false);
   }

   /* 10. WAR: FS does not output to RT0 (fs_color_outputs=0, or
    * cal.color_map[0]=UNUSED, or fs_undefined_colors=1, or sample_mask=0) +
    * FS image read in GENERAL, Pass 2 writes RT0 -> MUST NOT merge! */
   {
      struct general_pass_cfg p2 = general_pass_default();

      struct general_pass_cfg p1 = general_pass_default();
      p1.fs_color_outputs = 0;
      run_general_pair(&p1, &p2, true, false);

      p1 = general_pass_default();
      p1.color_map0 = MESA_VK_ATTACHMENT_UNUSED;
      run_general_pair(&p1, &p2, true, false);

      p1 = general_pass_default();
      p1.fs_undefined_colors = 0x1u;
      run_general_pair(&p1, &p2, true, false);

      p1 = general_pass_default();
      p1.sample_mask = 0;
      run_general_pair(&p1, &p2, true, false);
   }

   /* 11. WAR & RAW: Feedback loops — dynamic feedback_loops,
    * VkAttachmentFeedbackLoopInfoEXT, ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
    * and static pipeline color_self_dep / zs_self_dep -> MUST NOT merge! */
   {
      struct general_pass_cfg p2 = general_pass_default();

      struct general_pass_cfg p1 = general_pass_default();
      p1.dyn_feedback_loops = VK_IMAGE_ASPECT_COLOR_BIT;
      run_general_pair(&p1, &p2, true, false);

      p1 = general_pass_default();
      p1.color_feedback_info = true;
      run_general_pair(&p1, &p2, true, false);

      p1 = general_pass_default();
      p1.color_layout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
      run_general_pair(&p1, &p2, true, false);

      p1 = general_pass_default();
      p1.fs_color_self_dep = true;
      run_general_pair(&p1, &p2, true, false);

      p1 = general_pass_default();
      p1.include_depth = true;
      p1.fs_zs_self_dep = true;
      p2.include_depth = true;
      run_general_pair(&p1, &p2, true, false);
   }

   /* 12. WAR & RAW: VK_KHR_dynamic_rendering_local_read — both
    * RENDERING_LOCAL_READ layout and GENERAL + INPUT_ATTACHMENT_BIT +
    * SubpassData (HK_READS_INPUT_ATTACHMENT) -> MUST NOT merge! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.color_layout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ;
      struct general_pass_cfg p2 = general_pass_default();
      p2.color_layout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ;
      run_general_pair(&p1, &p2, true, false);
      run_general_pair(&p1, &p2, false, false);

      p1 = general_pass_default();
      p1.color_usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
      p1.fs_reads = HK_READS_IMAGES | HK_READS_INPUT_ATTACHMENT;
      p2 = general_pass_default();
      p2.color_usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
      run_general_pair(&p1, &p2, true, false);

      p1 = general_pass_default();
      p1.color_usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
      p2 = general_pass_default();
      p2.color_usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
      p2.fs_reads = HK_READS_IMAGES | HK_READS_INPUT_ATTACHMENT;
      run_general_pair(&p1, &p2, false /* RAW */, false);
   }

   /* 13. RAW: Pass 1 writes RT0 in GENERAL, non-att barrier, Pass 2 has
    * colorWriteMask=0 + FS image read in GENERAL -> MUST NOT merge! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      struct general_pass_cfg p2 = general_pass_default();
      p2.color_write_mask = 0;
      run_general_pair(&p1, &p2, false, false);
   }

   /* 14. Different renderArea in GENERAL (sampling outside renderArea could
    * race with attachment writes inside the other pass's renderArea) -> MUST
    * NOT merge! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.render_area = (VkRect2D){{0, 0}, {960, 1080}};
      struct general_pass_cfg p2 = general_pass_default();
      p2.render_area = (VkRect2D){{960, 0}, {960, 1080}};
      run_general_pair(&p1, &p2, true, false);
      run_general_pair(&p1, &p2, false, false);
   }

   /* 15. Aliased image view in GENERAL even when fully written -> MUST NOT
    * merge! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.color_aliased = true;
      struct general_pass_cfg p2 = general_pass_default();
      p2.color_aliased = true;
      run_general_pair(&p1, &p2, true, false);
      run_general_pair(&p1, &p2, false, false);
   }
}

/* BLOCKER #1: 3-CB A + B + A renderArea mismatch must set vmerge.area_mixed
 * when CB2 chains onto CB1 so CB3 (with GENERAL or inter_elided_partial_load
 * and area=A) cannot merge into CB1+CB2. */
static void
test_blocker1_3cb_area_aba(void)
{
   const VkRect2D area_a = {{0, 0}, {64, 64}};
   const VkRect2D area_b = {{64, 0}, {64, 64}};

   /* 1a. CB1(OPTIMAL, A) + CB2(OPTIMAL, B) + CB3(GENERAL, A, non-att barrier):
    * CB1+CB2 merge into 1 VDM and mark vmerge.area_mixed=true; CB3 MUST split! */
   {
      struct test_env e;
      env_init(&e);
      struct agx_scissor_packed sc = {.opaque = {11, 22, 33, 44}};
      struct hk_image color_img = {0}, ds_img = {0};
      struct hk_image_view color_view = {0}, ds_view = {0};

      struct general_pass_cfg p1 = general_pass_default();
      p1.color_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      p1.img_width = 256;
      p1.img_height = 256;
      p1.render_area = area_a;

      struct general_pass_cfg p2 = p1;
      p2.render_area = area_b;

      struct general_pass_cfg p3 = general_pass_default();
      p3.img_width = 256;
      p3.img_height = 256;
      p3.render_area = area_a;

      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      setup_general_pass_cs(&e, cb1, &color_img, &color_view, &ds_img, &ds_view,
                            &p1, &sc);

      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, true);
      setup_general_pass_cs(&e, cb2, &color_img, &color_view, &ds_img, &ds_view,
                            &p2, &sc);

      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      cmd_add_barrier(cb3, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, false);
      setup_general_pass_cs(&e, cb3, &color_img, &color_view, &ds_img, &ds_view,
                            &p3, &sc);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2, cb3};
      submit_cmds(&e, cbs, 3);
      CHECK(recorded_count == 2);
      CHECK(recorded[1].hdr.vdm_barrier == 1);

      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      env_fini(&e);
   }

   /* 1b. CB1(OPTIMAL, A) + CB2(OPTIMAL, B) + CB3(OPTIMAL, A, elided_partial_load):
    * CB3 MUST NOT merge into CB1+CB2. */
   {
      struct test_env e;
      env_init(&e);
      struct agx_scissor_packed sc = {.opaque = {11, 22, 33, 44}};
      struct hk_image color_img = {0}, ds_img = {0};
      struct hk_image_view color_view = {0}, ds_view = {0};

      struct general_pass_cfg p1 = general_pass_default();
      p1.color_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      p1.img_width = 256;
      p1.img_height = 256;
      p1.render_area = area_a;

      struct general_pass_cfg p2 = p1;
      p2.render_area = area_b;

      struct general_pass_cfg p3 = p1;
      p3.elided_partial_load = true;

      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      setup_general_pass_cs(&e, cb1, &color_img, &color_view, &ds_img, &ds_view,
                            &p1, &sc);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, true);
      setup_general_pass_cs(&e, cb2, &color_img, &color_view, &ds_img, &ds_view,
                            &p2, &sc);
      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      cmd_add_barrier(cb3, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, true);
      setup_general_pass_cs(&e, cb3, &color_img, &color_view, &ds_img, &ds_view,
                            &p3, &sc);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2, cb3};
      submit_cmds(&e, cbs, 3);
      CHECK(recorded_count == 2);
      CHECK(recorded[1].hdr.vdm_barrier == 1);

      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      env_fini(&e);
   }

   /* 1c. Positive control: CB1(OPTIMAL, A) + CB2(OPTIMAL, A) + CB3(GENERAL, A)
    * -> identical aligned areas MUST merge into 1 VDM. */
   {
      struct test_env e;
      env_init(&e);
      struct agx_scissor_packed sc = {.opaque = {11, 22, 33, 44}};
      struct hk_image color_img = {0}, ds_img = {0};
      struct hk_image_view color_view = {0}, ds_view = {0};

      struct general_pass_cfg p1 = general_pass_default();
      p1.color_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      p1.img_width = 256;
      p1.img_height = 256;
      p1.render_area = area_a;

      struct general_pass_cfg p3 = general_pass_default();
      p3.img_width = 256;
      p3.img_height = 256;
      p3.render_area = area_a;

      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      setup_general_pass_cs(&e, cb1, &color_img, &color_view, &ds_img, &ds_view,
                            &p1, &sc);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, true);
      setup_general_pass_cs(&e, cb2, &color_img, &color_view, &ds_img, &ds_view,
                            &p1, &sc);
      struct hk_cmd_buffer *cb3 = cmd_create(e.dev);
      cmd_add_barrier(cb3, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, false);
      setup_general_pass_cs(&e, cb3, &color_img, &color_view, &ds_img, &ds_view,
                            &p3, &sc);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2, cb3};
      submit_cmds(&e, cbs, 3);
      CHECK(recorded_count == 1);

      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      env_fini(&e);
   }
}

/* BLOCKER #2: Unaligned partial renderArea on sampleable (e.g. compressed
 * GENERAL) attachments straddles 32x32 tiles and must reject inter-CB merge
 * even when Pass 1 and Pass 2 have identical renderArea. */
static void
test_blocker2_unaligned_general_render_area(void)
{
   /* 2a. Unaligned {0,0,50,50} on 256x256 GENERAL -> MUST NOT merge (WAR & RAW). */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.img_width = 256;
      p1.img_height = 256;
      p1.render_area = (VkRect2D){{0, 0}, {50, 50}};
      struct general_pass_cfg p2 = p1;
      run_general_pair(&p1, &p2, true /* att_only WAR */, false);
      run_general_pair(&p1, &p2, false /* non-att RAW */, false);
   }

   /* 2b. Unaligned non-zero offset {16,0,48,64} on 256x256 GENERAL -> MUST NOT merge. */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.img_width = 256;
      p1.img_height = 256;
      p1.render_area = (VkRect2D){{16, 0}, {48, 64}};
      struct general_pass_cfg p2 = p1;
      run_general_pair(&p1, &p2, true, false);
      run_general_pair(&p1, &p2, false, false);
   }

   /* 2c. Positive control: 32x32 aligned {0,0,64,64} on 256x256 GENERAL -> MUST merge. */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.img_width = 256;
      p1.img_height = 256;
      p1.render_area = (VkRect2D){{0, 0}, {64, 64}};
      struct general_pass_cfg p2 = p1;
      run_general_pair(&p1, &p2, true, true);
      run_general_pair(&p1, &p2, false, true);
   }

   /* 2d. Positive control: full-image {0,0,50,50} on 50x50 GENERAL -> MUST merge. */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.img_width = 50;
      p1.img_height = 50;
      p1.render_area = (VkRect2D){{0, 0}, {50, 50}};
      struct general_pass_cfg p2 = p1;
      run_general_pair(&p1, &p2, true, true);
      run_general_pair(&p1, &p2, false, true);
   }

   /* 2e. Positive control: unaligned {0,0,50,50} on 256x256 non-sampleable
    * COLOR_ATTACHMENT_OPTIMAL -> MUST still merge. */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.color_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      p1.img_width = 256;
      p1.img_height = 256;
      p1.render_area = (VkRect2D){{0, 0}, {50, 50}};
      struct general_pass_cfg p2 = p1;
      run_general_pair(&p1, &p2, true, true);
   }
}

/* BLOCKER #3: Depth/depth-bounds/stencil tests or cull_mode that can suppress
 * writes must never drop components from may_sample (WAR & RAW). */
static void
test_blocker3_depth_stencil_cull_suppressed_writes(void)
{
   /* 3a. Exact #1054 WAR & RAW counterexample: depthCompareOp=NEVER +
    * stencil.depthFailOp=REPLACE writes stencil while suppressing Color write. */
   {
      struct general_pass_cfg suppressed = general_pass_default();
      suppressed.include_depth = true;
      suppressed.include_stencil = true;
      suppressed.depth_test_enable = true;
      suppressed.depth_write_enable = false;
      suppressed.depth_compare_op = VK_COMPARE_OP_NEVER;
      suppressed.stencil_test_enable = true;
      suppressed.custom_stencil_faces = true;
      suppressed.stencil_front = (struct vk_stencil_test_face_state){
         .op = {
            .fail = VK_STENCIL_OP_KEEP,
            .pass = VK_STENCIL_OP_KEEP,
            .depth_fail = VK_STENCIL_OP_REPLACE,
            .compare = VK_COMPARE_OP_ALWAYS,
         },
         .write_mask = 0xffu,
      };
      suppressed.stencil_back = suppressed.stencil_front;

      struct general_pass_cfg writer = general_pass_default();
      writer.include_depth = true;
      writer.include_stencil = true;
      writer.depth_write_enable = false;

      run_general_pair(&suppressed, &writer, true /* WAR */, false);
      run_general_pair(&writer, &suppressed, false /* RAW */, false);
   }

   /* 3b. Elden Ring / vkd3d-proton GENERAL LOAD_OP_LOAD 3D draws with active
    * depth test (depthCompareOp=LESS / GREATER_OR_EQUAL) and static color
    * writes (colorWriteMask=0xf, no feedback loop) cannot legally sample RT0:
    * - Post-Z-prepass (both depthWriteEnable=false) -> MUST merge!
    * - Normal G-buffer/3D (both depthWriteEnable=true) -> MUST merge!
    * - WAR on Depth (p1 depthWriteEnable=false, p2 depthWriteEnable=true) ->
    *   MUST NOT merge (p1 can still sample read-only depth!).
    * - Active feedback loop on color -> MUST NOT merge! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.include_depth = true;
      p1.depth_test_enable = true;
      p1.depth_write_enable = false;
      p1.depth_compare_op = VK_COMPARE_OP_LESS;

      struct general_pass_cfg p2 = general_pass_default();
      p2.include_depth = true;
      p2.depth_write_enable = false;

      run_general_pair(&p1, &p2, true /* WAR */, true);
      run_general_pair(&p2, &p1, false /* RAW */, true);

      /* Both writing depth + color with reverse-Z GREATER_OR_EQUAL -> merge. */
      p1.depth_write_enable = true;
      p1.depth_compare_op = VK_COMPARE_OP_GREATER_OR_EQUAL;
      p2.depth_write_enable = true;
      p2.depth_compare_op = VK_COMPARE_OP_GREATER_OR_EQUAL;
      run_general_pair(&p1, &p2, true /* WAR */, true);
      run_general_pair(&p1, &p2, false /* RAW */, true);

      /* Depth WAR: p1 depthWriteEnable=false, p2 depthWriteEnable=true -> split. */
      p1.depth_write_enable = false;
      run_general_pair(&p1, &p2, true /* WAR */, false);

      /* Feedback loop active on p1 -> MUST split even with depthCompareOp=LESS. */
      p1.depth_write_enable = true;
      p1.dyn_feedback_loops = VK_IMAGE_ASPECT_COLOR_BIT;
      run_general_pair(&p1, &p2, true /* WAR */, false);
      run_general_pair(&p2, &p1, false /* RAW */, false);
   }

   /* 3c. Depth bounds test (depthBoundsTestEnable=true) with static color +
    * depth writes and no feedback loop -> MUST merge; with colorWriteMask=0 ->
    * MUST still split! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.include_depth = true;
      p1.depth_bounds_test_enable = true;

      struct general_pass_cfg p2 = general_pass_default();
      p2.include_depth = true;

      run_general_pair(&p1, &p2, true /* WAR */, true);
      run_general_pair(&p2, &p1, false /* RAW */, true);

      p1.color_write_mask = 0;
      run_general_pair(&p1, &p2, true /* WAR */, false);
      run_general_pair(&p2, &p1, false /* RAW */, false);
   }

   /* 3d. Non-NEVER stencil test (front.compare=EQUAL) with static color+depth+
    * stencil writes merges cleanly; statically-impossible COMPARE_OP_NEVER on
    * all reachable faces, culled-all (FRONT_AND_BACK), and FRONT-cull on
    * POINT_LIST with front.compare=NEVER MUST split! */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.include_depth = true;
      p1.include_stencil = true;
      p1.stencil_test_enable = true;
      p1.custom_stencil_faces = true;
      p1.stencil_front = (struct vk_stencil_test_face_state){
         .op = {
            .fail = VK_STENCIL_OP_REPLACE,
            .pass = VK_STENCIL_OP_REPLACE,
            .depth_fail = VK_STENCIL_OP_REPLACE,
            .compare = VK_COMPARE_OP_EQUAL,
         },
         .write_mask = 0xffu,
      };
      p1.stencil_back = p1.stencil_front;

      struct general_pass_cfg p2 = general_pass_default();
      p2.include_depth = true;
      p2.include_stencil = true;
      p2.stencil_test_enable = true;
      p2.stencil_write_mask = 0xffu;
      p2.stencil_pass_op = VK_STENCIL_OP_REPLACE;

      run_general_pair(&p1, &p2, true /* WAR */, true);
      run_general_pair(&p2, &p1, false /* RAW */, true);

      /* Statically impossible stencil compare=NEVER on both faces -> MUST split! */
      p1.stencil_front.op.compare = VK_COMPARE_OP_NEVER;
      p1.stencil_back.op.compare = VK_COMPARE_OP_NEVER;
      run_general_pair(&p1, &p2, true /* WAR */, false);
      run_general_pair(&p2, &p1, false /* RAW */, false);

      /* Single-sided positive: cull BACK -> back.compare=NEVER is culled,
       * front passes and writes stencil -> MUST merge. */
      struct general_pass_cfg back_culled = general_pass_default();
      back_culled.include_depth = true;
      back_culled.include_stencil = true;
      back_culled.cull_mode = VK_CULL_MODE_BACK_BIT;
      back_culled.stencil_test_enable = true;
      back_culled.custom_stencil_faces = true;
      back_culled.stencil_front = (struct vk_stencil_test_face_state){
         .op = {
            .fail = VK_STENCIL_OP_KEEP,
            .pass = VK_STENCIL_OP_REPLACE,
            .depth_fail = VK_STENCIL_OP_KEEP,
            .compare = VK_COMPARE_OP_ALWAYS,
         },
         .write_mask = 0xffu,
      };
      back_culled.stencil_back = (struct vk_stencil_test_face_state){
         .op = {
            .fail = VK_STENCIL_OP_KEEP,
            .pass = VK_STENCIL_OP_KEEP,
            .depth_fail = VK_STENCIL_OP_KEEP,
            .compare = VK_COMPARE_OP_NEVER,
         },
         .write_mask = 0,
      };
      run_general_pair(&back_culled, &back_culled, true, true);
      run_general_pair(&back_culled, &back_culled, false, true);

      /* Single-sided positive: cull FRONT (triangles) -> front.compare=NEVER
       * is culled, back passes and writes stencil -> MUST merge. */
      struct general_pass_cfg front_culled = back_culled;
      front_culled.cull_mode = VK_CULL_MODE_FRONT_BIT;
      front_culled.stencil_front = back_culled.stencil_back;
      front_culled.stencil_back = back_culled.stencil_front;
      run_general_pair(&front_culled, &front_culled, true, true);
      run_general_pair(&front_culled, &front_culled, false, true);

      /* Negative: cull FRONT on POINT_LIST -> points are not culled and use
       * front face (compare=NEVER) -> MUST NOT merge! */
      struct general_pass_cfg point_front = front_culled;
      point_front.primitive_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      run_general_pair(&point_front, &back_culled, true /* WAR */, false);

      /* Negative: cull FRONT_AND_BACK on triangles -> all faces culled ->
       * MUST NOT drop may_sample -> MUST NOT merge! */
      struct general_pass_cfg cull_all = back_culled;
      cull_all.cull_mode = VK_CULL_MODE_FRONT_AND_BACK;
      run_general_pair(&cull_all, &back_culled, true /* WAR */, false);
   }

   /* 3e. One-sided stencil write with cullMode=BACK (front.writeMask=0,
    * back.writeMask=0xff + pass=REPLACE) and unreachable stencil op
    * (compare=ALWAYS, pass=KEEP, fail=REPLACE) must keep STENCIL in may_sample
    * -> WAR & RAW MUST NOT merge. */
   {
      struct general_pass_cfg onesided = general_pass_default();
      onesided.include_stencil = true;
      onesided.cull_mode = VK_CULL_MODE_BACK_BIT;
      onesided.stencil_test_enable = true;
      onesided.custom_stencil_faces = true;
      onesided.stencil_front = (struct vk_stencil_test_face_state){
         .op = {
            .fail = VK_STENCIL_OP_KEEP,
            .pass = VK_STENCIL_OP_KEEP,
            .depth_fail = VK_STENCIL_OP_KEEP,
            .compare = VK_COMPARE_OP_ALWAYS,
         },
         .write_mask = 0,
      };
      onesided.stencil_back = (struct vk_stencil_test_face_state){
         .op = {
            .fail = VK_STENCIL_OP_KEEP,
            .pass = VK_STENCIL_OP_REPLACE,
            .depth_fail = VK_STENCIL_OP_KEEP,
            .compare = VK_COMPARE_OP_ALWAYS,
         },
         .write_mask = 0xffu,
      };

      struct general_pass_cfg stencil_writer = general_pass_default();
      stencil_writer.include_stencil = true;
      stencil_writer.stencil_test_enable = true;
      stencil_writer.stencil_write_mask = 0xffu;
      stencil_writer.stencil_pass_op = VK_STENCIL_OP_REPLACE;

      run_general_pair(&onesided, &stencil_writer, true /* WAR */, false);
      run_general_pair(&stencil_writer, &onesided, false /* RAW */, false);

      /* Unreachable fail op: compare=ALWAYS, pass=KEEP, fail=REPLACE -> no
       * reachable stencil op writes stencil -> MUST NOT merge. */
      struct general_pass_cfg noop_st = stencil_writer;
      noop_st.custom_stencil_faces = true;
      noop_st.stencil_front = (struct vk_stencil_test_face_state){
         .op = {
            .fail = VK_STENCIL_OP_REPLACE,
            .pass = VK_STENCIL_OP_KEEP,
            .depth_fail = VK_STENCIL_OP_KEEP,
            .compare = VK_COMPARE_OP_ALWAYS,
         },
         .write_mask = 0xffu,
      };
      noop_st.stencil_back = noop_st.stencil_front;
      run_general_pair(&noop_st, &stencil_writer, true /* WAR */, false);
      run_general_pair(&stencil_writer, &noop_st, false /* RAW */, false);
   }
}

/* BLOCKER #4: Fast-linked GPL pipeline carries static feedback-loop flags on
 * state->pipeline_flags (copied into dyn->pipeline_feedback_loops on bind)
 * even when FS library was compiled with fs->color_self_dep=fs->zs_self_dep=0. */
static void
test_blocker4_static_gpl_feedback_loop_flags(void)
{
   /* 4a. End-to-end WAR & RAW merge rejection for fast-linked GPL static
    * COLOR and DEPTH_STENCIL feedback-loop flags (with fs_*_self_dep == false). */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.pipeline_flags =
         VK_PIPELINE_CREATE_2_COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
      p1.fs_color_self_dep = false;
      p1.fs_zs_self_dep = false;
      struct general_pass_cfg p2 = general_pass_default();

      run_general_pair(&p1, &p2, true /* WAR */, false);
      run_general_pair(&p2, &p1, false /* RAW */, false);
   }
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.include_depth = true;
      p1.include_stencil = true;
      p1.pipeline_flags =
         VK_PIPELINE_CREATE_2_DEPTH_STENCIL_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
      p1.fs_color_self_dep = false;
      p1.fs_zs_self_dep = false;
      struct general_pass_cfg p2 = general_pass_default();
      p2.include_depth = true;
      p2.include_stencil = true;

      run_general_pair(&p1, &p2, true /* WAR */, false);
      run_general_pair(&p2, &p1, false /* RAW */, false);
   }

   /* 4b. Direct verification of vk_dynamic_graphics_state_fill,
    * vk_cmd_set_dynamic_graphics_state, hk_feedback_prepare_draw,
    * hk_apple9_draw_late_zs, and dirty-bit invalidation on pipeline rebind. */
   {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb = cmd_create(e.dev);

      struct hk_image ds_img = {0};
      struct hk_image_view ds_view = {0};
      ds_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      ds_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      ds_img.vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
      ds_img.vk.samples = 1;
      ds_img.plane_count = 2;
      ds_view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
      ds_view.vk.image = &ds_img.vk;
      ds_view.vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;

      struct hk_rendering_state *render = &cb->state.gfx.render;
      memset(render, 0, sizeof(*render));
      render->depth_att.iview = &ds_view;
      cb->rendering = true;

      struct vk_graphics_pipeline_state gpl_fb = {
         .pipeline_flags =
            VK_PIPELINE_CREATE_2_COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT |
            VK_PIPELINE_CREATE_2_DEPTH_STENCIL_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT,
      };
      struct vk_dynamic_graphics_state pdyn_fb;
      memset(&pdyn_fb, 0, sizeof(pdyn_fb));
      vk_dynamic_graphics_state_fill(&pdyn_fb, &gpl_fb);
      CHECK(pdyn_fb.feedback_loops == 0);
      CHECK(pdyn_fb.pipeline_feedback_loops ==
            (VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT |
             VK_IMAGE_ASPECT_STENCIL_BIT));

      vk_dynamic_graphics_state_clear_dirty(&cb->vk.dynamic_graphics_state);
      vk_cmd_set_dynamic_graphics_state(&cb->vk, &pdyn_fb);
      CHECK(BITSET_TEST(cb->vk.dynamic_graphics_state.dirty,
                        MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE));
      CHECK(hk_cmd_feedback_loops(cb) ==
            (VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT |
             VK_IMAGE_ASPECT_STENCIL_BIT));

      cb->vk.dynamic_graphics_state.ds.depth.test_enable = true;
      cb->vk.dynamic_graphics_state.ds.depth.write_enable = true;
      cb->vk.dynamic_graphics_state.ds.depth.compare_op = VK_COMPARE_OP_LESS;

      struct hk_api_shader fs_no_self_dep = {0};
      cb->state.gfx.shaders[MESA_SHADER_FRAGMENT] = &fs_no_self_dep;

      CHECK(hk_apple9_draw_late_zs(&cb->vk.dynamic_graphics_state, render,
                                   &fs_no_self_dep));
      CHECK(hk_feedback_prepare_draw(cb));
      CHECK(render->feedback);
      CHECK((render->feedback_read_aspects &
             (VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT |
              VK_IMAGE_ASPECT_STENCIL_BIT)) ==
            (VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT |
             VK_IMAGE_ASPECT_STENCIL_BIT));

      /* Rebinding a non-feedback pipeline clears pipeline_feedback_loops and
       * dirties ATTACHMENT_FEEDBACK_LOOP_ENABLE. */
      struct vk_graphics_pipeline_state gpl_plain = {0};
      struct vk_dynamic_graphics_state pdyn_plain;
      memset(&pdyn_plain, 0, sizeof(pdyn_plain));
      vk_dynamic_graphics_state_fill(&pdyn_plain, &gpl_plain);
      vk_dynamic_graphics_state_clear_dirty(&cb->vk.dynamic_graphics_state);
      vk_cmd_set_dynamic_graphics_state(&cb->vk, &pdyn_plain);
      CHECK(cb->vk.dynamic_graphics_state.pipeline_feedback_loops == 0);
      CHECK(hk_cmd_feedback_loops(cb) == 0);
      CHECK(BITSET_TEST(cb->vk.dynamic_graphics_state.dirty,
                        MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE));
      CHECK(!hk_apple9_draw_late_zs(&cb->vk.dynamic_graphics_state, render,
                                    &fs_no_self_dep));

      cb->state.gfx.shaders[MESA_SHADER_FRAGMENT] = NULL;
      cb->rendering = false;
      cmd_destroy(cb);
      env_fini(&e);
   }
}

/* MAJOR #5: GPL FRAGMENT_SHADER_BIT_EXT library without FOI passes non-NULL
 * state->rp with MESA_VK_RP_ATTACHMENT_INFO_INVALID; hk_apple9_graphics_key()
 * must leave fs_undefined_colors=0, while draw-time dyn->rp.attachments still
 * catches FOI VK_FORMAT_UNDEFINED slots. */
static void
test_major5_gpl_fs_library_fs_undefined_colors(void)
{
   /* 5a. GPL FS library without FOI -> attachments=INVALID -> fs_undefined_colors==0. */
   struct vk_render_pass_state rp_incomplete = {
      .attachments = MESA_VK_RP_ATTACHMENT_INFO_INVALID,
      .color_attachment_count = 0,
   };
   struct vk_graphics_pipeline_state state_lib = {
      .rp = &rp_incomplete,
   };
   struct hk_apple9_graphics_key key;
   hk_apple9_graphics_key(&key, &state_lib);
   CHECK(key.undefined_colors == 0);
   CHECK(key.fs_undefined_colors == 0);

   /* 5b. Complete FOI rp with RT0 defined and RT1 VK_FORMAT_UNDEFINED ->
    * undefined_colors=0x02, fs_undefined_colors=0xfe. */
   struct vk_render_pass_state rp_complete = {
      .attachments = MESA_VK_RP_ATTACHMENT_COLOR_BIT(0),
      .color_attachment_count = 2,
      .color_attachment_formats = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_UNDEFINED,
      },
   };
   struct vk_graphics_pipeline_state state_full = {
      .rp = &rp_complete,
   };
   hk_apple9_graphics_key(&key, &state_full);
   CHECK(key.undefined_colors == 0x02u);
   CHECK(key.fs_undefined_colors == 0xfeu);

   /* 5c. Fast-linked GPL draw-time dyn->rp.attachments check: FS compiled with
    * fs_undefined_colors=0, linked FOI omits RT0 -> MUST NOT merge; linked FOI
    * includes RT0 -> MUST merge. */
   {
      struct general_pass_cfg p1 = general_pass_default();
      p1.fs_undefined_colors = 0;
      p1.set_rp_attachments = true;
      p1.rp_attachments = 0; /* RT0 VK_FORMAT_UNDEFINED in linked FOI */
      struct general_pass_cfg p2 = general_pass_default();
      p2.set_rp_attachments = true;
      p2.rp_attachments = MESA_VK_RP_ATTACHMENT_COLOR_BIT(0);

      run_general_pair(&p1, &p2, true /* WAR */, false);
      run_general_pair(&p2, &p1, false /* RAW */, false);

      p1.rp_attachments = MESA_VK_RP_ATTACHMENT_COLOR_BIT(0);
      run_general_pair(&p1, &p2, true, true);
      run_general_pair(&p1, &p2, false, true);
   }
}

/* Perf #1: FS descriptor image-token tracking narrows general_sample_mask to
 * active GENERAL attachments whose hk_image sync_id actually appears in bound
 * FS descriptors, while opaque descriptor buffers fall back conservatively. */
static void
test_fs_descriptor_image_token_tracking(void)
{
   struct {
      uint64_t bound_token;
      bool desc_buf;
      bool test_depth;
      bool expect_merge;
   } cases[] = {
      /* Unrelated texture bound (sync_id=99) with colorWriteMask=0 -> merges! */
      {99, false, false, true},
      /* Active color RT bound (sync_id=10) with colorWriteMask=0 -> splits! */
      {10, false, false, false},
      /* Unrelated texture bound (sync_id=99) with depthWriteEnable=false -> merges! */
      {99, false, true, true},
      /* Active depth RT bound (sync_id=20) with depthWriteEnable=false -> splits! */
      {20, false, true, false},
      /* Opaque descriptor buffer with colorWriteMask=0 -> conservative split! */
      {99, true, false, false},
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(cases); ++ci) {
      struct test_env e;
      env_init(&e);
      struct agx_scissor_packed sc = {.opaque = {11, 22, 33, 44}};
      struct hk_image color_img = {0}, ds_img = {0};
      struct hk_image_view color_view = {0}, ds_view = {0};

      struct {
         struct hk_descriptor_set_layout layout;
         struct hk_descriptor_set_binding_layout extra[1];
      } layout_storage;
      memset(&layout_storage, 0, sizeof(layout_storage));
      layout_storage.layout.binding_count = 1;
      layout_storage.layout.binding[0].image_track_idx = 0;

      uint64_t sync_ids[1] = {cases[ci].bound_token};
      struct hk_descriptor_set dset = {
         .layout = &layout_storage.layout,
         .image_sync_ids = sync_ids,
      };

      struct general_pass_cfg p1 = general_pass_default();
      p1.include_depth = cases[ci].test_depth;
      if (cases[ci].test_depth)
         p1.depth_write_enable = false;
      else
         p1.color_write_mask = 0;

      struct general_pass_cfg p2 = general_pass_default();
      p2.include_depth = cases[ci].test_depth;

      /* Build CB1 with explicit FS bindings & bound descriptor set. */
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      color_img.sync_id = 10;
      ds_img.sync_id = 20;
      setup_general_pass_cs(&e, cb1, &color_img, &color_view, &ds_img, &ds_view,
                            &p1, &sc);
      /* Re-run tracking with explicit FS binding & descriptor state on a fresh
       * inter_att_may_sample so setup_general_pass_cs's wildcard pass is
       * replaced cleanly. */
      struct hk_cs *cs1 =
         list_first_entry(&cb1->control_streams, struct hk_cs, node);
      cs1->inter_att_may_sample = 0;
      cs1->inter_att_written = 0;
      struct {
         struct hk_api_shader api;
         struct hk_shader v0;
      } fs_storage;
      memset(&fs_storage, 0, sizeof(fs_storage));
      fs_storage.api.compiled = true;
      fs_storage.api.pre_raster_reads = HK_READS_IMAGES;
      fs_storage.api.pre_raster_images.bindings[0] = BITFIELD64_BIT(0);
      fs_storage.api.fs_color_outputs = 0x1u;
      cb1->state.gfx.shaders[MESA_SHADER_FRAGMENT] = &fs_storage.api;
      cb1->state.gfx.descriptors.sets[0] = &dset;
      cb1->state.gfx.descriptors.descriptor_buffer_sets =
         cases[ci].desc_buf ? BITFIELD_BIT(0) : 0;
      color_img.sync_id = 10;
      ds_img.sync_id = 20;
      hk_render_track_draw_inter_merge(cb1, cs1);
      cb1->state.gfx.shaders[MESA_SHADER_FRAGMENT] = NULL;
      cb1->state.gfx.descriptors.sets[0] = NULL;

      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, true);
      setup_general_pass_cs(&e, cb2, &color_img, &color_view, &ds_img, &ds_view,
                            &p2, &sc);

      struct hk_cmd_buffer *cbs[] = {cb1, cb2};
      submit_cmds(&e, cbs, 2);
      if (cases[ci].expect_merge) {
         CHECK(recorded_count == 1);
      } else {
         CHECK(recorded_count == 2);
         CHECK(recorded[1].hdr.vdm_barrier == 1);
      }

      cmd_destroy(cb1);
      cmd_destroy(cb2);
      env_fini(&e);
   }
}

/* Perf #12: Stage-masked graphics disk-cache keys must prevent vertex-input
 * state from polluting FS/GS keys and FS/RT/MSAA/feedback state from polluting
 * VS/GS/TES keys while keeping stage-relevant fields intact. */
static void
test_stage_masked_graphics_cache_key(void)
{
   struct vk_vertex_input_state vi_a = {
      .bindings_valid = BITFIELD_BIT(0),
      .attributes_valid = BITFIELD_BIT(0),
      .attributes = {
         [0] = {.binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 0},
      },
   };
   struct vk_vertex_input_state vi_b = vi_a;
   vi_b.attributes[0].format = VK_FORMAT_R32G32B32A32_SFLOAT;
   vi_b.attributes[0].offset = 16;

   struct vk_render_pass_state rp_a = {
      .attachments = MESA_VK_RP_ATTACHMENT_COLOR_BIT(0),
      .color_attachment_count = 1,
      .color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM},
   };
   struct vk_render_pass_state rp_b = {
      .attachments = MESA_VK_RP_ATTACHMENT_COLOR_BIT(0) |
                     MESA_VK_RP_ATTACHMENT_COLOR_BIT(1),
      .color_attachment_count = 2,
      .color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM,
                                   VK_FORMAT_R16G16B16A16_SFLOAT},
   };
   struct vk_multisample_state ms_a = {.rasterization_samples = 1,
                                       .sample_shading_enable = false};
   struct vk_multisample_state ms_b = {.rasterization_samples = 4,
                                       .sample_shading_enable = true};
   struct vk_viewport_state vp_a = {.depth_clip_negative_one_to_one = false};
   struct vk_viewport_state vp_b = {.depth_clip_negative_one_to_one = true};
   struct vk_tessellation_state ts_a = {.patch_control_points = 3};
   struct vk_tessellation_state ts_b = {.patch_control_points = 4};

   struct vk_graphics_pipeline_state st_a = {
      .vi = &vi_a,
      .rp = &rp_a,
      .ms = &ms_a,
      .vp = &vp_a,
      .ts = &ts_a,
      .pipeline_flags = 0,
   };
   struct vk_graphics_pipeline_state st_b = {
      .vi = &vi_b,
      .rp = &rp_a,
      .ms = &ms_a,
      .vp = &vp_b,
      .ts = &ts_b,
      .pipeline_flags = 0,
   };
   struct vk_graphics_pipeline_state st_c = {
      .vi = &vi_a,
      .rp = &rp_b,
      .ms = &ms_b,
      .vp = &vp_a,
      .ts = &ts_b,
      .pipeline_flags =
         VK_PIPELINE_CREATE_2_COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT,
   };

   struct hk_apple9_graphics_key ka, kb, kc;

   /* FS-only: VI, clip-Z, and patch_control_points differences MUST match;
    * RP/MSAA/feedback differences MUST differ. */
   hk_apple9_graphics_key(&ka, &st_a);
   hk_apple9_normalize_epilog_key(&ka);
   hk_apple9_mask_graphics_key_for_stages(&ka, VK_SHADER_STAGE_FRAGMENT_BIT);
   hk_apple9_graphics_key(&kb, &st_b);
   hk_apple9_normalize_epilog_key(&kb);
   hk_apple9_mask_graphics_key_for_stages(&kb, VK_SHADER_STAGE_FRAGMENT_BIT);
   hk_apple9_graphics_key(&kc, &st_c);
   hk_apple9_normalize_epilog_key(&kc);
   hk_apple9_mask_graphics_key_for_stages(&kc, VK_SHADER_STAGE_FRAGMENT_BIT);
   CHECK(memcmp(&ka, &kb, sizeof(ka)) == 0);
   CHECK(memcmp(&ka, &kc, sizeof(ka)) != 0);

   /* VS-only: RP/MSAA/feedback/patch_control_points differences MUST match;
    * VI/clip-Z differences MUST differ. */
   hk_apple9_graphics_key(&ka, &st_a);
   hk_apple9_normalize_epilog_key(&ka);
   hk_apple9_mask_graphics_key_for_stages(&ka, VK_SHADER_STAGE_VERTEX_BIT);
   hk_apple9_graphics_key(&kb, &st_b);
   hk_apple9_normalize_epilog_key(&kb);
   hk_apple9_mask_graphics_key_for_stages(&kb, VK_SHADER_STAGE_VERTEX_BIT);
   hk_apple9_graphics_key(&kc, &st_c);
   hk_apple9_normalize_epilog_key(&kc);
   hk_apple9_mask_graphics_key_for_stages(&kc, VK_SHADER_STAGE_VERTEX_BIT);
   CHECK(memcmp(&ka, &kc, sizeof(ka)) == 0);
   CHECK(memcmp(&ka, &kb, sizeof(ka)) != 0);

   /* TCS-only: patch_control_points differences MUST differ. */
   hk_apple9_graphics_key(&ka, &st_a);
   hk_apple9_normalize_epilog_key(&ka);
   hk_apple9_mask_graphics_key_for_stages(
      &ka, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT);
   hk_apple9_graphics_key(&kc, &st_c);
   hk_apple9_normalize_epilog_key(&kc);
   hk_apple9_mask_graphics_key_for_stages(
      &kc, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT);
   CHECK(memcmp(&ka, &kc, sizeof(ka)) != 0);
}

int
main(void)
{
   test_submit_failure(false);
   test_submit_failure(true);
   test_bug1_exact_waited_vdm_lift();
   test_bug1_subsumed_earlier_pass_dep_lifted();
   test_bug1_no_merge_on_fs_readback_or_alias();
   test_bug1_trailing_merge_barrier_preserves_non_att();
   test_major2_classify_att_alias_and_sampling();
   test_general_unified_layout_merge_and_war_raw();
   test_blocker1_3cb_area_aba();
   test_blocker2_unaligned_general_render_area();
   test_blocker3_depth_stencil_cull_suppressed_writes();
   test_fs_descriptor_image_token_tracking();
   test_stage_masked_graphics_cache_key();
   test_blocker4_static_gpl_feedback_loop_flags();
   test_major5_gpl_fs_library_fs_undefined_colors();
   test_minor3a_cdm_merge_updates_chunk();
   test_bug2_dbias_tristate_3cb();
   test_bug3_empty_vdm_cdm_clear_fragment_barriers();
   test_q2_preserve_merge_across_independent_engine();
   test_q3_ppp_table_relocation_and_resubmit();
   CHECK(live_bos == 0);
   puts("PASS hk-queue-merge: Q1/Q2/Q3 inter-CB merge & PPP relocation checks");
   return 0;
}
