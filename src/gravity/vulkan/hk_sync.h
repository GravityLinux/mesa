/* SPDX-License-Identifier: MIT */
#ifndef HK_SYNC_H
#define HK_SYNC_H

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

unsigned hk_sync_stage_mask(VkPipelineStageFlags2 stages, bool source);
unsigned hk_sync_ordered_stages(unsigned src, unsigned dst,
                                VkAccessFlags2 src_access,
                                VkAccessFlags2 dst_access);

/* Logical execution domains, independent of the engine used to execute them.
 * A render command runs its pre-rasterization stages (tiling) and fragment
 * stages as separate firmware stages, so the two are tracked separately.
 * Transfers and indirect reads can run on either engine.
 */
enum hk_sync_stage {
   HK_SYNC_PRE_RASTER = 1 << 0,
   HK_SYNC_COMPUTE = 1 << 1,
   HK_SYNC_TRANSFER = 1 << 2,
   HK_SYNC_DRAW_INDIRECT = 1 << 3,
   HK_SYNC_DISPATCH_INDIRECT = 1 << 4,
   HK_SYNC_FRAGMENT = 1 << 5,
   /* Private driver domain for deferred query-pool updates
    * (hk_flush_query_writes) that write exclusively to private
    * hk_query_pool::bo allocations. Consumers are host waits/queries
    * (covered by queue->drm.syncobj / cdm_unwaited / transfer_out_signals)
    * and CDM query copy/reset commands (strictly FIFO-ordered on CDM).
    * Deliberately excluded from HK_SYNC_ALL so public ALL_COMMANDS /
    * ALL_TRANSFER barriers never stall subsequent VDM renders on an earlier
    * frame's private query-availability CDM.
    */
   HK_SYNC_QUERY = 1 << 6,
   HK_SYNC_GRAPHICS = HK_SYNC_PRE_RASTER | HK_SYNC_FRAGMENT,
   HK_SYNC_INDIRECT = HK_SYNC_DRAW_INDIRECT | HK_SYNC_DISPATCH_INDIRECT,
   /* Domains a render command's tiling stage executes or reads. */
   HK_SYNC_TILING = HK_SYNC_PRE_RASTER | HK_SYNC_DRAW_INDIRECT,
   /* All public Vulkan execution domains (excluding private HK_SYNC_QUERY). */
   HK_SYNC_ALL = (1 << 6) - 1,
   HK_SYNC_STAGE_COUNT = 7,
   HK_SYNC_ALL_DOMAINS = (1 << HK_SYNC_STAGE_COUNT) - 1,
};

enum hk_sync_engine {
   HK_SYNC_RENDER,
   HK_SYNC_CDM,
   HK_SYNC_ENGINE_COUNT,
};

/* Keep indices wide until ioctl slicing. Zero means work from older submits;
 * NONE means no dependency, and must never participate in max().
 */
#define HK_SYNC_NONE UINT32_MAX

struct hk_sync_dep {
   uint32_t engine[HK_SYNC_ENGINE_COUNT];
};

struct hk_sync_state {
   struct hk_sync_dep frontier[HK_SYNC_STAGE_COUNT];
   struct hk_sync_dep pending[HK_SYNC_STAGE_COUNT];
   /* Cross-engine dependencies not yet satisfied on the opposite engine.
    * Mirrors frontier/pending, except that once the opposite engine waits
    * on engine e up to index W, entries <= W are cleared at submit boundary
    * instead of being promoted to 0 (which would falsely wait on later work
    * of engine e).
    */
   struct hk_sync_dep cross_frontier[HK_SYNC_STAGE_COUNT];
   struct hk_sync_dep cross_pending[HK_SYNC_STAGE_COUNT];
   /* Latest render producer ordered into each stage by a barrier that is not
    * strictly attachment-only (e.g. shader read, input attachment, WAR, or
    * general memory/execution barrier).
    */
   uint32_t non_att_pending[HK_SYNC_STAGE_COUNT];
   /* True when a previously submitted VDM has not yet been waited on by any
    * compute command on this queue.
    */
   bool vdm_unwaited;
   /* True when a previously submitted CDM has not yet been waited on by any
    * render command on this queue.
    */
   bool cdm_unwaited;
};

struct hk_sync_event {
   /* HK_SYNC_NONE denotes a barrier; otherwise this is a stable stream ID. */
   uint32_t stream;
   unsigned src, dst;
   uint32_t barrier_group;
   /* For barrier events (stream == HK_SYNC_NONE): true when the barrier only
    * orders render-pass attachment accesses (no shader/input-attachment reads).
    */
   bool att_only;
};

/* Index raw stream IDs while recording. Barriers carry no stream ID. */
static inline void
hk_sync_index_event(uint32_t *first_event, uint32_t stream, uint32_t index)
{
   if (stream != HK_SYNC_NONE && index < first_event[stream])
      first_event[stream] = index;
}

/* Repair the index after inserting/reordering events in [first, end). An
 * earlier event is unaffected. Walking backwards leaves each affected stream
 * pointing at its earliest occurrence, including streams with repeated work.
 * This touches only the range the caller already moved, never older history.
 */
static inline void
hk_sync_reindex_events(uint32_t *first_event, const struct hk_sync_event *events,
                       unsigned first, unsigned end)
{
   while (end > first) {
      uint32_t stream = events[--end].stream;
      if (stream != HK_SYNC_NONE && first_event[stream] != HK_SYNC_NONE &&
          first_event[stream] >= first)
         first_event[stream] = end;
   }
}

/* Removed streams no longer have an indexed event. At final CDM merging,
 * fold their first event into the surviving stream. No reordering follows
 * that merge; the event log retains its stable IDs for sync resolution.
 */
static inline void
hk_sync_remap_first_event(uint32_t *first_event, uint32_t from, uint32_t to)
{
   assert(from != to);
   if (to != HK_SYNC_NONE)
      hk_sync_index_event(first_event, to, first_event[from]);
   first_event[from] = HK_SYNC_NONE;
}

struct hk_sync_stream {
   struct hk_sync_dep wait;
   /* The subset of wait needed before a render command's tiling stage. The
    * rest may be deferred to its fragment stage.
    */
   struct hk_sync_dep wait_tiling;
   /* Latest render producer ordered before this stream by a non-attachment-only
    * barrier (or HK_SYNC_NONE if all render dependencies are attachment-only).
    */
   uint32_t wait_non_att_render;
   uint32_t before[HK_SYNC_ENGINE_COUNT];
   uint32_t index;
   enum hk_sync_engine engine;
};

bool hk_sync_resolve(struct hk_sync_state *state,
                     const struct hk_sync_event *events, unsigned event_count,
                     const uint32_t *remap, struct hk_sync_stream *streams,
                     unsigned stream_count, bool fallback);

static inline struct hk_sync_dep
hk_sync_empty(void)
{
   return (struct hk_sync_dep){{HK_SYNC_NONE, HK_SYNC_NONE}};
}

static inline void
hk_sync_join_u32(uint32_t *dst, uint32_t src)
{
   if (src != HK_SYNC_NONE && (*dst == HK_SYNC_NONE || *dst < src))
      *dst = src;
}

static inline void
hk_sync_join(struct hk_sync_dep *dst, struct hk_sync_dep src)
{
   for (unsigned e = 0; e < HK_SYNC_ENGINE_COUNT; ++e)
      hk_sync_join_u32(&dst->engine[e], src.engine[e]);
}

static inline void
hk_sync_init(struct hk_sync_state *state)
{
   for (unsigned s = 0; s < HK_SYNC_STAGE_COUNT; ++s) {
      state->frontier[s] = hk_sync_empty();
      state->pending[s] = hk_sync_empty();
      state->cross_frontier[s] = hk_sync_empty();
      state->cross_pending[s] = hk_sync_empty();
      state->non_att_pending[s] = HK_SYNC_NONE;
   }
   state->vdm_unwaited = false;
   state->cdm_unwaited = false;
}

/* Each barrier is processed separately: unioning all source and destination
 * masks first invents dependencies between unrelated barrier pairs. Pending
 * scopes participate in the source so chains also work without intervening
 * action commands (including across empty command buffers).
 */
static inline void
hk_sync_barrier_ex(struct hk_sync_state *state, unsigned src, unsigned dst,
                   bool att_only)
{
   struct hk_sync_dep dep = hk_sync_empty();
   struct hk_sync_dep cross_dep = hk_sync_empty();
   uint32_t non_att_dep = HK_SYNC_NONE;
   for (unsigned s = 0; s < HK_SYNC_STAGE_COUNT; ++s) {
      if (src & (1u << s)) {
         hk_sync_join(&dep, state->frontier[s]);
         hk_sync_join(&dep, state->pending[s]);
         hk_sync_join(&cross_dep, state->cross_frontier[s]);
         hk_sync_join(&cross_dep, state->cross_pending[s]);
         hk_sync_join_u32(&non_att_dep, state->non_att_pending[s]);
      }
   }
   if (!att_only)
      hk_sync_join_u32(&non_att_dep, dep.engine[HK_SYNC_RENDER]);

   for (unsigned s = 0; s < HK_SYNC_STAGE_COUNT; ++s) {
      if (dst & (1u << s)) {
         hk_sync_join(&state->pending[s], dep);
         hk_sync_join(&state->cross_pending[s], cross_dep);
         hk_sync_join_u32(&state->non_att_pending[s], non_att_dep);
      }
   }
}

static inline void
hk_sync_barrier(struct hk_sync_state *state, unsigned src, unsigned dst)
{
   hk_sync_barrier_ex(state, src, dst, false);
}

static inline uint32_t
hk_sync_pending_non_att_render(const struct hk_sync_state *state,
                               unsigned stages, enum hk_sync_engine engine,
                               uint32_t index)
{
   uint32_t dep = HK_SYNC_NONE;
   for (unsigned s = 0; s < HK_SYNC_STAGE_COUNT; ++s) {
      if (stages & (1u << s))
         hk_sync_join_u32(&dep, state->non_att_pending[s]);
   }
   if (engine == HK_SYNC_RENDER && dep == index)
      dep = HK_SYNC_NONE;
   return dep;
}

static inline struct hk_sync_dep
hk_sync_stage_pending(const struct hk_sync_state *state, unsigned s,
                      enum hk_sync_engine engine)
{
   enum hk_sync_engine other =
      engine == HK_SYNC_RENDER ? HK_SYNC_CDM : HK_SYNC_RENDER;
   struct hk_sync_dep dep = hk_sync_empty();
   dep.engine[engine] = state->pending[s].engine[engine];
   dep.engine[other] = state->cross_pending[s].engine[other];
   return dep;
}

/* Dependency of work in the given stages, without recording that work. */
static inline struct hk_sync_dep
hk_sync_pending(const struct hk_sync_state *state, unsigned stages,
                enum hk_sync_engine engine, uint32_t index)
{
   struct hk_sync_dep dep = hk_sync_empty();
   for (unsigned s = 0; s < HK_SYNC_STAGE_COUNT; ++s) {
      if (stages & (1u << s))
         hk_sync_join(&dep, hk_sync_stage_pending(state, s, engine));
   }
   if (dep.engine[engine] == index)
      dep.engine[engine] = HK_SYNC_NONE;
   return dep;
}

static inline struct hk_sync_dep
hk_sync_work(struct hk_sync_state *state, unsigned stages,
             enum hk_sync_engine engine, uint32_t index)
{
   assert(index && index != HK_SYNC_NONE);
   struct hk_sync_dep dep = hk_sync_empty();
   for (unsigned s = 0; s < HK_SYNC_STAGE_COUNT; ++s) {
      if (stages & (1u << s)) {
         hk_sync_join(&dep, hk_sync_stage_pending(state, s, engine));
         /* Subqueue order makes the latest producer cover older producers on
          * that engine, but says nothing about the other engine.
          */
         uint32_t *last = &state->frontier[s].engine[engine];
         if (*last == HK_SYNC_NONE || *last < index)
            *last = index;
         uint32_t *cross_last = &state->cross_frontier[s].engine[engine];
         if (*cross_last == HK_SYNC_NONE || *cross_last < index)
            *cross_last = index;
      }
   }

   /* Multiple action commands can share a stream. Barriers requiring a real
    * dependency within that stream must split it or emit a CDM barrier.
    */
   if (dep.engine[engine] == index)
      dep.engine[engine] = HK_SYNC_NONE;
   return dep;
}

static inline uint32_t
hk_sync_rebase(uint32_t index, uint32_t submitted)
{
   if (index == HK_SYNC_NONE)
      return HK_SYNC_NONE;
   return index > submitted ? index - submitted : 0;
}

/* A later ioctl can only name the latest completion of an older subqueue.
 * Cross-engine dependencies already waited on by the opposite engine in this
 * submit are satisfied for every subsequent command on that opposite engine
 * (by subqueue FIFO order) and are pruned rather than promoted to 0.
 */
static inline void
hk_sync_next_submit_waited2(struct hk_sync_state *state,
                            uint32_t vdm_waited_cdm, uint32_t cdm_waited_vdm,
                            uint32_t nr_vdm, uint32_t nr_cdm)
{
   const uint32_t cross_waited[HK_SYNC_ENGINE_COUNT] = {
      [HK_SYNC_RENDER] = cdm_waited_vdm,
      [HK_SYNC_CDM] = vdm_waited_cdm,
   };
   for (unsigned s = 0; s < HK_SYNC_STAGE_COUNT; ++s) {
      for (unsigned e = 0; e < HK_SYNC_ENGINE_COUNT; ++e) {
         if (state->frontier[s].engine[e] != HK_SYNC_NONE)
            state->frontier[s].engine[e] = 0;
         if (state->pending[s].engine[e] != HK_SYNC_NONE)
            state->pending[s].engine[e] = 0;

         uint32_t w = cross_waited[e];
         if (state->cross_frontier[s].engine[e] != HK_SYNC_NONE) {
            state->cross_frontier[s].engine[e] =
               (w != HK_SYNC_NONE && state->cross_frontier[s].engine[e] <= w)
                  ? HK_SYNC_NONE
                  : 0;
         }
         if (state->cross_pending[s].engine[e] != HK_SYNC_NONE) {
            state->cross_pending[s].engine[e] =
               (w != HK_SYNC_NONE && state->cross_pending[s].engine[e] <= w)
                  ? HK_SYNC_NONE
                  : 0;
         }
      }
      if (state->non_att_pending[s] != HK_SYNC_NONE)
         state->non_att_pending[s] = 0;
   }
   if (nr_vdm > 0)
      state->vdm_unwaited = (cdm_waited_vdm == HK_SYNC_NONE || cdm_waited_vdm < nr_vdm);
   else if (cdm_waited_vdm != HK_SYNC_NONE)
      state->vdm_unwaited = false;
   if (nr_cdm > 0)
      state->cdm_unwaited = (vdm_waited_cdm == HK_SYNC_NONE || vdm_waited_cdm < nr_cdm);
   else if (vdm_waited_cdm != HK_SYNC_NONE)
      state->cdm_unwaited = false;
}

static inline void
hk_sync_next_submit_waited(struct hk_sync_state *state,
                           uint32_t vdm_waited_cdm, uint32_t cdm_waited_vdm,
                           uint32_t nr_cdm)
{
   hk_sync_next_submit_waited2(state, vdm_waited_cdm, cdm_waited_vdm, 0, nr_cdm);
}

static inline void
hk_sync_next_submit(struct hk_sync_state *state)
{
   hk_sync_next_submit_waited(state, HK_SYNC_NONE, HK_SYNC_NONE, 0);
}

#ifdef __cplusplus
}
#endif

#endif
