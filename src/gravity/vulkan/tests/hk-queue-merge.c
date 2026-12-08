/* SPDX-License-Identifier: MIT
 * Host unit tests for inter-command-buffer VDM/CDM merging and submit sync
 * invariants in hk_queue_submit().
 */
#include "../hk_cmd_buffer.h"
#include "../hk_device.h"
#include "../hk_entrypoints.h"
#include "../hk_image.h"
#include "../hk_image_view.h"
#include "../hk_queue.h"
#include "libagx_dgc.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_drm_syncobj.h"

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

static int
mock_submit(struct agx_device *dev, struct drm_asahi_submit *submit)
{
   (void)dev;
   submit_calls++;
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
   return 0;
}

struct agx_bo *__wrap_agx_bo_create(struct agx_device *, size_t, unsigned,
                                    enum agx_bo_flags, const char *);
void __wrap_agx_bo_unreference(struct agx_device *, struct agx_bo *);
int __wrap_drmSyncobjQuery(int, uint32_t *, uint64_t *, uint32_t);

static unsigned live_bos, alloc_seq;
static struct agx_bo *last_alloc_bo;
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
   (void)flags;
   (void)label;
   struct agx_bo *bo = calloc(1, sizeof(*bo));
   CHECK(bo);
   bo->va = calloc(1, sizeof(*bo->va));
   bo->_map = calloc(1, size);
   CHECK(bo->va && bo->_map);
   bo->dev = dev;
   bo->size = size;
   bo->refcnt = 1;
   bo->va->addr = 0x200000000ull + (++alloc_seq) * 0x100000ull;
   live_bos++;
   last_alloc_bo = bo;
   return bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   if (!bo)
      return;
   CHECK(bo->refcnt == 1);
   if (last_alloc_bo == bo)
      last_alloc_bo = NULL;
   free(bo->_map);
   free(bo->va);
   free(bo);
   live_bos--;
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
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   return cmd;
}

static void
cmd_destroy(struct hk_cmd_buffer *cmd)
{
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      free(cs->start);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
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
   uint32_t ev_idx =
      util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event);
   util_dynarray_append(&cmd->sync_first_event, ev_idx);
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
   uint32_t ev_idx =
      util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event);
   util_dynarray_append(&cmd->sync_first_event, ev_idx);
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

   /* Case 1: GENERAL + LOAD_OP_LOAD (inter_att_allows_sampling) + non-att
    * barrier -> MUST NOT merge. */
   {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      struct hk_cs *cs1 = cmd_add_vdm(&e, cb1, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      cs1->inter_att_allows_sampling = true;
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      cmd_add_barrier(cb2, HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, false);
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      cs2->inter_att_allows_sampling = true;
      struct hk_cmd_buffer *cbs[] = {cb1, cb2};
      submit_cmds(&e, cbs, 2);
      CHECK(recorded_count == 2);
      CHECK(recorded[1].hdr.vdm_barrier == 1);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      env_fini(&e);
   }

   /* Case 2: Memory-aliased attachment (inter_att_aliased) + non-att barrier
    * -> MUST NOT merge; also WAR att_only barrier when CB1 can sample, alias,
    * or stores linear -> MUST NOT merge (COLOR_ATTACHMENT_OUTPUT srcStage
    * logically includes FRAGMENT_SHADER reads under Vulkan sync rules). */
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
      if (mode == 0)
         cs1->inter_att_allows_sampling = true;
      else if (mode == 1)
         cs1->inter_att_aliased = true;
      else
         cs1->linear_store = true;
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
      if (mode == 1)
         cs2->inter_att_allows_sampling = true;
      else if (mode == 2)
         cs2->inter_att_aliased = true;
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
      cs2->inter_att_allows_sampling = true;
      struct hk_cmd_buffer *cbs[] = {cb1, cb2};
      submit_cmds(&e, cbs, 2);
      CHECK(recorded_count == 2);
      CHECK(recorded[1].hdr.vdm_barrier == 1);
      cmd_destroy(cb1);
      cmd_destroy(cb2);
      env_fini(&e);
   }

   /* Case 3: 3-CB chain where CB2 (GENERAL, merged without barrier) introduces
    * sampling, then WAR barrier (both non-att and att_only) before CB3 -> CB3
    * MUST NOT merge into CB1+CB2. */
   for (unsigned att_only = 0; att_only < 2; ++att_only) {
      struct test_env e;
      env_init(&e);
      struct hk_cmd_buffer *cb1 = cmd_create(e.dev);
      cmd_add_vdm(&e, cb1, &img_b, HK_SYNC_GRAPHICS, &sc, NULL, U_TRISTATE_UNSET);
      struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
      struct hk_cs *cs2 = cmd_add_vdm(&e, cb2, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      cs2->inter_att_allows_sampling = true;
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

      struct hk_cs *cs1 = cmd_add_vdm(&e, cb1, &img_b, HK_SYNC_GRAPHICS, &sc,
                                      NULL, U_TRISTATE_UNSET);
      uint32_t *cs1_buf = cs1->start;
      cs1->current = cs1->start;
      cb1->current_cs.gfx = cs1;
      cb1->merge_cs = cs1;
      cb1->merge_empty = false;
      cb1->merge_reach = hk_merge_graphics_stages();
      cb1->merge_event = *util_dynarray_element(&cb1->sync_first_event,
                                                uint32_t, cs1->sync_id);

      const VkPipelineStageFlags2 att_stage =
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      const VkPipelineStageFlags2 fs_stage =
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
      const VkAccessFlags2 att_acc =
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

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

      /* Kept open in merge_cs with exact merge_attachment_non_att tracking. */
      CHECK(cb1->merge_cs == cs1);
      CHECK(cs1->merge_attachment_barrier);
      CHECK(cs1->merge_attachment_non_att == !expect_att_only);

      /* Flush merge_cs -> hk_cmd_buffer_end_graphics emits trailing barrier. */
      hk_cmd_render_merge_flush(cb1);
      CHECK(cb1->merge_cs == NULL);
      CHECK(cb1->current_cs.gfx == NULL);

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
      cs2->inter_att_allows_sampling = true;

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
   img.plane_count = 1;
   img.planes[0].layout.tiling = AIL_TILING_GPU;
   view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view.vk.image = &img.vk;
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
   bool sampling = true, aliased = true;

   /* Normal optimal GPU-tiled image -> neither sampling nor aliased. */
   hk_render_classify_inter_merge_attachments(&color_info, &sampling, &aliased);
   CHECK(!sampling && !aliased);

   /* Swapchain-aliased image (has_unsafe_alias = true, OPTIMAL, no ALIAS_BIT,
    * external_handle_types = 0) -> MUST set att_aliased on color attachment. */
   img.has_unsafe_alias = true;
   hk_render_classify_inter_merge_attachments(&color_info, &sampling, &aliased);
   CHECK(!sampling && aliased);

   /* Same for depth attachment (writable DEPTH_STENCIL_ATTACHMENT_OPTIMAL). */
   att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
   VkRenderingInfo depth_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .pDepthAttachment = &att,
   };
   hk_render_classify_inter_merge_attachments(&depth_info, &sampling, &aliased);
   CHECK(!sampling && aliased);

   /* Read-only depth attachment does NOT write, so neither flag is set. */
   att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
   hk_render_classify_inter_merge_attachments(&depth_info, &sampling, &aliased);
   CHECK(!sampling && !aliased);

   /* Internally AIL_TILING_LINEAR plane under VK_IMAGE_TILING_OPTIMAL -> aliased. */
   img.has_unsafe_alias = false;
   img.planes[0].layout.tiling = AIL_TILING_LINEAR;
   att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   hk_render_classify_inter_merge_attachments(&color_info, &sampling, &aliased);
   CHECK(!sampling && aliased);

   /* Non-OPTIMAL tiling (e.g. DRM format modifier) -> aliased. */
   img.planes[0].layout.tiling = AIL_TILING_GPU;
   img.vk.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   hk_render_classify_inter_merge_attachments(&color_info, &sampling, &aliased);
   CHECK(!sampling && aliased);

   /* GENERAL layout on normal OPTIMAL image -> sampling = true, aliased = false. */
   img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   hk_render_classify_inter_merge_attachments(&color_info, &sampling, &aliased);
   CHECK(sampling && !aliased);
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
   cs_a->end_flush = buf_a;
   cs_a->current = agx_cdm_terminate(agx_cdm_barrier(buf_a, AGX_CHIP_G16G));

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
   cs_b.current = agx_cdm_terminate(agx_cdm_barrier(buf_b, AGX_CHIP_G16G));
   cs_b.stats.cmds = 1;

   /* Intra-CB CDM merge moves tail to cs_b (lower address than cs_a). */
   hk_cs_merge_cdm(cs_a, &cs_b, e.dev);
   CHECK(cs_a->chunk.cpu == cs_b.chunk.cpu);
   CHECK(cs_a->chunk.gpu == cs_b.chunk.gpu);
   CHECK(cs_a->current == cs_b.current);

   /* Inter-CB CDM merge with CB2 MUST succeed! */
   struct hk_cmd_buffer *cb2 = cmd_create(e.dev);
   cmd_add_cdm(&e, cb2, HK_SYNC_COMPUTE);
   struct hk_cmd_buffer *cbs[] = {cb1, cb2};
   submit_cmds(&e, cbs, 2);
   CHECK(recorded_count == 1);
   CHECK(recorded[0].hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE);

   /* Clear cs_a->start before cmd_destroy() since backing owns buf_b/buf_a. */
   cs_a->start = NULL;
   cmd_destroy(cb1);
   cmd_destroy(cb2);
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
      CHECK(cs1->inter_patched_jump);
      CHECK(cs2->inter_patched_jump);
      CHECK(cs3->inter_patched_jump);
      CHECK(!cs4->inter_patched_jump);

      /* Verify concatenated GPU scratch tables contain exact 4 scissors and 3
       * depth-bias entries (CB4 subarray hit did not grow either table). */
      CHECK(last_alloc_bo != NULL);
      uint64_t sc_base = recorded[0].render.isp_scissor_base;
      uint64_t db_base = recorded[0].render.isp_dbias_base;
      CHECK(sc_base >= last_alloc_bo->va->addr &&
            sc_base + 4 * AGX_SCISSOR_LENGTH <=
               last_alloc_bo->va->addr + last_alloc_bo->size);
      CHECK(db_base >= last_alloc_bo->va->addr &&
            db_base + 3 * AGX_DEPTH_BIAS_LENGTH <=
               last_alloc_bo->va->addr + last_alloc_bo->size);
      const uint8_t *sc_mem =
         (const uint8_t *)last_alloc_bo->_map + (sc_base - last_alloc_bo->va->addr);
      const uint8_t *db_mem =
         (const uint8_t *)last_alloc_bo->_map + (db_base - last_alloc_bo->va->addr);
      CHECK(memcmp(sc_mem, sc, 4 * sizeof(sc[0])) == 0);
      CHECK(memcmp(db_mem, db, 3 * sizeof(db[0])) == 0);

      /* Resubmit CB3 standalone: MUST restore original PPP index words and
       * STREAM_TERMINATE, and submit using CB3's original uploaded bases! */
      submit_cmds(&e, &cb3, 1);
      CHECK(recorded_count == 1);
      CHECK(!cs3->inter_patched_ppp);
      CHECK(!cs3->inter_patched_jump);
      CHECK(ppp_w[2] == (0u | (0u << 16)));
      CHECK(ppp_w[3] == (1u | (1u << 16)));
      CHECK(((uint32_t *)cs3->current - 8)[0] == (6u << 29));
      CHECK(recorded[0].render.isp_scissor_base == cs3->uploaded_scissor);
      CHECK(recorded[0].render.isp_dbias_base == cs3->uploaded_zbias);

      /* Resubmit CB1..CB4 again: submit_count > 0 so all restore cleanly and
       * submit as 4 separate standalone VDMs with original PPP words! */
      submit_cmds(&e, cbs, 4);
      CHECK(recorded_count == 4);
      CHECK(ppp_w[0] == (0u | (0u << 16)));
      CHECK(ppp_w[1] == (0u | (0u << 16)));
      CHECK(ppp_w[2] == (0u | (0u << 16)));
      CHECK(ppp_w[3] == (1u | (1u << 16)));
      CHECK(ppp_w[4] == (0u | (0u << 16)));
      CHECK(!cs1->inter_patched_jump && !cs2->inter_patched_jump &&
            !cs3->inter_patched_jump && !cs4->inter_patched_jump);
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
      CHECK(live_bos == 1);
      CHECK(last_alloc_bo != NULL && last_alloc_bo->size > 64 * 1024);
      const unsigned alloc_after_big1 = alloc_seq;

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
      CHECK(live_bos == 1);
      CHECK(alloc_seq == alloc_after_big1);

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
      CHECK(live_bos == 1);
      CHECK(last_alloc_bo != NULL && last_alloc_bo->size == 64 * 1024);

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
      CHECK(live_bos == 1);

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
      CHECK(live_bos == 2);
      const unsigned alloc_before_reclaim = alloc_seq;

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
      CHECK(live_bos == 1);
      CHECK(alloc_seq == alloc_before_reclaim);

      cmd_destroy(cb1);
      cmd_destroy(cb2);
      cmd_destroy(cb3);
      cmd_destroy(cb4);
      cmd_destroy(cb5);
      cmd_destroy(cb6);
      env_fini(&e);
   }
}

int
main(void)
{
   test_bug1_exact_waited_vdm_lift();
   test_bug1_subsumed_earlier_pass_dep_lifted();
   test_bug1_no_merge_on_fs_readback_or_alias();
   test_bug1_trailing_merge_barrier_preserves_non_att();
   test_major2_classify_att_alias_and_sampling();
   test_minor3a_cdm_merge_updates_chunk();
   test_bug2_dbias_tristate_3cb();
   test_bug3_empty_vdm_cdm_clear_fragment_barriers();
   test_q2_preserve_merge_across_independent_engine();
   test_q3_ppp_table_relocation_and_resubmit();
   CHECK(live_bos == 0);
   puts("PASS hk-queue-merge: Q1/Q2/Q3 inter-CB merge & PPP relocation checks");
   return 0;
}
