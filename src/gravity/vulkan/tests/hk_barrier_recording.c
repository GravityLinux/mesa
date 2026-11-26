/* SPDX-License-Identifier: MIT */
#include "../hk_cmd_buffer.h"

/* Exercise real recording and encoders without a DRM device. Streams and pool
 * storage are host-backed; no shaders or submissions are needed for barriers.
 */
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%u: %s\n", \
                          __FILE__, __LINE__, #c); return 1; } } while (0)

int
main(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(dev && cmd);
   dev->dev.chip = AGX_CHIP_G16G;
   cmd->vk.base.device = &dev->vk;
   cmd->sync_events = UTIL_DYNARRAY_INIT;
   cmd->sync_remap = UTIL_DYNARRAY_INIT;
   cmd->sync_first_event = UTIL_DYNARRAY_INIT;
   uint8_t pool[4096] = {0};
   cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;

   uint8_t compute_bytes[4096] = {0}, render_bytes[4096] = {0};
   struct hk_cs compute = {
      .cmd = cmd, .type = HK_CS_CDM,
      .current = compute_bytes, .end = compute_bytes + sizeof(compute_bytes),
      .sync_stages = HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT,
      .cdm_dirty = true,
   };
   struct hk_cs render = {
      .cmd = cmd, .type = HK_CS_VDM,
      .current = render_bytes, .end = render_bytes + sizeof(render_bytes),
      .sync_stages = HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT,
      .stats.cmds = 1,
   };
   cmd->current_cs.cs = &compute;
   cmd->current_cs.gfx = &render;

   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_NONE,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, 0);
   CHECK(cmd->current_cs.cs == &compute && cmd->current_cs.gfx == &render);
   CHECK(compute.current == compute_bytes);

   /* Zero-access WAR still emits an execution barrier, without ending the
    * independent graphics stream or splitting compute into another job.
    */
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, 0);
   CHECK(cmd->current_cs.cs == &compute && cmd->current_cs.gfx == &render);
   CHECK(compute.current == compute_bytes + AGX_CDM_BARRIER_LENGTH);
   /* G16 orders shader-to-shader dependencies with the compute-only mask and
    * leaves the full flush to consumers outside the shader core. */
   CHECK(*(uint32_t *)compute_bytes == 0x60000160);
   CHECK(compute.cdm_dirty && compute.cdm_compute_barrier &&
         compute.stats.flushes == 1);

   /* Indirect grids are fetched by the CDM itself: full flush. */
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
   CHECK(!compute.cdm_dirty && !compute.cdm_compute_barrier);
   CHECK(*(uint32_t *)(compute_bytes + AGX_CDM_BARRIER_LENGTH) != 0x60000160);
   compute.current = compute_bytes + AGX_CDM_BARRIER_LENGTH;
   compute.stats.flushes = 1;
   cmd->current_cs.cs = &compute;

   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
   CHECK(cmd->current_cs.cs == &compute && cmd->current_cs.gfx == NULL);
   CHECK(render.current != render_bytes);

   render.current = render_bytes;
   cmd->current_cs.gfx = &render;
   compute.cdm_dirty = true;
   hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
   CHECK(cmd->current_cs.cs == NULL && cmd->current_cs.gfx == NULL);
   CHECK(!compute.cdm_dirty && compute.stats.flushes == 2);
   const struct hk_sync_event *event =
      util_dynarray_top_ptr(&cmd->sync_events, struct hk_sync_event);
   CHECK(event->src == (HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT));
   CHECK(event->dst == HK_SYNC_FRAGMENT);

   /* A state-induced render split has an implicit store -> load dependency. */
   struct hk_cs resumed = {.cmd = cmd, .type = HK_CS_VDM, .sync_id = 7};
   for (unsigned i = 0; i <= resumed.sync_id; ++i)
      util_dynarray_append(&cmd->sync_first_event, (uint32_t)HK_SYNC_NONE);
   size_t before = util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event);
   hk_cmd_sync_work(cmd, &resumed, HK_SYNC_GRAPHICS);
   CHECK(util_dynarray_num_elements(&cmd->sync_events, struct hk_sync_event) == before + 2);
   event = util_dynarray_element(&cmd->sync_events, struct hk_sync_event, before);
   CHECK(event->stream == HK_SYNC_NONE);
   CHECK(event->src & HK_SYNC_FRAGMENT);
   /* Attachment loads happen in the fragment stage; tiling need not wait. */
   CHECK(event->dst == HK_SYNC_FRAGMENT);
   CHECK(!cmd->sync_render_continuation);

   /* Merging the next compute stream turns the earlier stream's final full
    * flush into a junction inside one firmware command: compute-only on G16,
    * unless the next stream fetches an indirect grid before its own flush,
    * has no final flush of its own, or the device has active VA aliasing.
    */
   for (unsigned c = 0; c < 5; ++c) {
      bool indirect = c == 1, flushless = c == 3, va_alias = c == 4;
      dev->dev.chip = c == 2 ? AGX_CHIP_G17P : AGX_CHIP_G16G;
      dev->va_alias_count = va_alias ? 1 : 0;
      uint8_t a_bytes[256] = {0}, b_bytes[256] = {0};
      struct hk_cs a = {.cmd = cmd, .type = HK_CS_CDM, .current = a_bytes,
                        .end = a_bytes + sizeof(a_bytes), .cdm_dirty = true};
      struct hk_cs b = {.cmd = cmd, .type = HK_CS_CDM, .current = b_bytes,
                        .end = b_bytes + sizeof(b_bytes), .addr = 0x1000};
      if (indirect)
         hk_cs_note_indirect(&b);
      cmd->current_cs.cs = &a;
      hk_cmd_buffer_end_compute(cmd);
      CHECK(a.end_flush == (uint32_t *)a_bytes && !a.cdm_dirty);
      uint32_t full = *a.end_flush;
      CHECK(full != 0x60000160);
      b.current = b_bytes + AGX_CDM_BARRIER_LENGTH;
      b.end_flush = flushless ? NULL : (uint32_t *)b_bytes;
      hk_cs_merge_cdm(&a, &b, dev);
      CHECK(*(uint32_t *)a_bytes ==
            (c == 0 ? 0x60000160 : (va_alias ? 0x60000170 : full)));
      CHECK(a.end_flush == b.end_flush && a.current == b.current);
   }
   dev->dev.chip = AGX_CHIP_G16G;
   dev->va_alias_count = 0;

   /* Inline COMPUTE -> COMPUTE barrier emits 0x60000170 when VA aliasing
    * is active on the device (leaving cdm_dirty set for non-shader consumers).
    */
   {
      uint8_t alias_bytes[4096] = {0};
      struct hk_cs alias_cs = {
         .cmd = cmd, .type = HK_CS_CDM,
         .current = alias_bytes, .end = alias_bytes + sizeof(alias_bytes),
         .sync_stages = HK_SYNC_COMPUTE, .cdm_dirty = true,
      };
      cmd->current_cs.cs = &alias_cs;
      dev->va_alias_count = 1;
      hk_cmd_sync_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                          VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                          VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
      CHECK(cmd->current_cs.cs == &alias_cs);
      CHECK(alias_cs.current == alias_bytes + AGX_CDM_BARRIER_LENGTH);
      CHECK(*(uint32_t *)alias_bytes == 0x60000170);
      CHECK(alias_cs.cdm_dirty && alias_cs.cdm_compute_barrier);
      dev->va_alias_count = 0;
      cmd->current_cs.cs = NULL;
   }

   /* A compute stream that only carries an end timestamp (back-to-back
    * vkCmdWriteTimestamp, or one around a render) has run no dispatch, yet
    * must end in the full flush for the timestamp to land. One without a
    * timestamp and without work still ends bare.
    */
   for (unsigned c = 0; c < 2; ++c) {
      uint8_t t_bytes[256] = {0};
      struct hk_cs t = {.cmd = cmd, .type = HK_CS_CDM, .current = t_bytes,
                        .end = t_bytes + sizeof(t_bytes)};
      if (c)
         t.timestamp.end = (struct agx_timestamp_req){.handle = 0x11, .offset_B = 8};
      cmd->current_cs.cs = &t;
      hk_cmd_buffer_end_compute(cmd);
      CHECK(cmd->current_cs.cs == NULL);
      if (c) {
         CHECK(t.end_flush == (uint32_t *)t_bytes);
         CHECK(t.current == t_bytes + AGX_CDM_BARRIER_LENGTH);
         CHECK(*t.end_flush != 0x60000160 && *t.end_flush != 0);
      } else {
         CHECK(t.end_flush == NULL && t.current == t_bytes);
      }
   }

   util_dynarray_fini(&cmd->sync_events);
   util_dynarray_fini(&cmd->sync_remap);
   util_dynarray_fini(&cmd->sync_first_event);
   util_dynarray_fini(&cmd->cdm_narrow_barriers);
   free(cmd);

   /* Record an actual new stream. Producer ordering alone does not make
    * render writes visible to a subsequent Apple9 texture-reading dispatch.
    * Keep this entry barrier across a second lookup, without duplicating it.
    * Only G17P needs it; G13G and G16 start streams without one.
    */
   const enum agx_chip chips[] = {
      AGX_CHIP_G16G, AGX_CHIP_G16C, AGX_CHIP_G17P,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      cmd = calloc(1, sizeof(*cmd));
      CHECK(cmd);
      dev->dev.chip = chips[i];
      cmd->vk.base.device = &dev->vk;
      cmd->sync_events = UTIL_DYNARRAY_INIT;
      cmd->sync_remap = UTIL_DYNARRAY_INIT;
      list_inithead(&cmd->control_streams);
      cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].map = pool;
      cmd->uploader[HK_CMD_POOL_MAIN].chunks[0].base = 0x2000000000ull;
      struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
      CHECK(cs);
      if (chips[i] != AGX_CHIP_G17P) {
         CHECK(cs->current == cs->start && cs->stats.flushes == 0);
      } else {
         uint32_t expected;
         agx_cdm_barrier(&expected, chips[i]);
         CHECK(cs->current == cs->start + AGX_CDM_BARRIER_LENGTH);
         CHECK(*(uint32_t *)cs->start == expected);
         CHECK((expected & 0x20013) == 0x20013);
         CHECK(cs->stats.flushes == 1 && !cs->cdm_dirty);
      }
      uint8_t *current = cs->current;
      CHECK(hk_cmd_buffer_get_cs(cmd, true) == cs);
      CHECK(cs->current == current);
      list_del(&cs->node);
      free(cs);
      util_dynarray_fini(&cmd->sync_events);
      util_dynarray_fini(&cmd->sync_remap);
      free(cmd);
   }
   free(dev);
   puts("PASS actual CDM recording: G17P entry visibility, G13G/G16 unchanged, no duplicate entry barrier");
   return 0;
}
