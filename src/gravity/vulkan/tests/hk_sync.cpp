/* SPDX-License-Identifier: MIT */
#include "../hk_sync.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <vector>

class Sync : public testing::Test {
protected:
   hk_sync_state state;
   std::vector<hk_sync_stream> streams;
   std::vector<uint32_t> remap;
   std::vector<hk_sync_event> events;
   uint32_t next[2] = {};

   void SetUp() override { hk_sync_init(&state); }

   unsigned stream(hk_sync_engine engine)
   {
      unsigned id = streams.size();
      hk_sync_stream s = {};
      s.wait = hk_sync_empty();
      s.wait_tiling = hk_sync_empty();
      s.wait_non_att_render = HK_SYNC_NONE;
      s.before[0] = next[0];
      s.before[1] = next[1];
      s.engine = engine;
      s.index = ++next[engine];
      streams.push_back(s);
      remap.push_back(id);
      return id;
   }

   void work(unsigned id, unsigned stages)
   {
      events.push_back({id, 0, stages});
   }

   void barrier(unsigned src, unsigned dst, bool att_only = false)
   {
      events.push_back({HK_SYNC_NONE, src, dst, 0, att_only});
   }

   bool resolve(bool fallback = false)
   {
      return hk_sync_resolve(&state, events.data(), events.size(), remap.data(),
                             streams.data(), streams.size(), fallback);
   }

   void expect(unsigned id, uint32_t render, uint32_t compute)
   {
      EXPECT_EQ(streams[id].wait.engine[HK_SYNC_RENDER], render);
      EXPECT_EQ(streams[id].wait.engine[HK_SYNC_CDM], compute);
   }

   /* Render dependency needed before tiling; the rest of wait can be
    * deferred to the fragment stage.
    */
   void expect_tiling(unsigned id, uint32_t render)
   {
      EXPECT_EQ(streams[id].wait_tiling.engine[HK_SYNC_RENDER], render);
   }

   void vk_barrier(VkPipelineStageFlags2 src, VkPipelineStageFlags2 dst)
   {
      barrier(hk_sync_stage_mask(src, true), hk_sync_stage_mask(dst, false));
   }

   /* Two render passes with a barrier between them. */
   void two_passes(VkPipelineStageFlags2 src, VkPipelineStageFlags2 dst)
   {
      unsigned a = stream(HK_SYNC_RENDER);
      work(a, HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT);
      vk_barrier(src, dst);
      unsigned b = stream(HK_SYNC_RENDER);
      work(b, HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT);
      ASSERT_TRUE(resolve());
   }
};

TEST_F(Sync, FragmentConsumerDefersToFragment)
{
   two_passes(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
   expect(1, 1, HK_SYNC_NONE);
   expect_tiling(1, HK_SYNC_NONE);
}

TEST_F(Sync, AttachmentReuseDefersToFragment)
{
   two_passes(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                 VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                 VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT);
   expect(1, 1, HK_SYNC_NONE);
   expect_tiling(1, HK_SYNC_NONE);
}

TEST_F(Sync, VertexConsumerWaitsBeforeTiling)
{
   two_passes(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
   expect(1, 1, HK_SYNC_NONE);
   expect_tiling(1, 1);
}

TEST_F(Sync, VertexInputAndIndirectConsumersWaitBeforeTiling)
{
   two_passes(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
              VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT);
   expect_tiling(1, 1);
   SetUp();
   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   two_passes(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
              VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT);
   expect_tiling(1, 1);
}

TEST_F(Sync, WriteAfterReadInTilingWaitsBeforeTiling)
{
   /* A later pass's vertex stage overwrites what an earlier fragment stage
    * read: an execution-only dependency, but tiling must still wait.
    */
   two_passes(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
              VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT);
   expect_tiling(1, 1);
}

TEST_F(Sync, AllGraphicsAndAllCommandsWaitBeforeTiling)
{
   two_passes(VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
              VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT);
   expect_tiling(1, 1);
   SetUp();
   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   two_passes(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
              VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
   expect_tiling(1, 1);
}

TEST_F(Sync, ComputeToFragmentKeepsComputeWaitButNoRenderWait)
{
   unsigned c = stream(HK_SYNC_CDM), r = stream(HK_SYNC_RENDER);
   work(c, HK_SYNC_COMPUTE);
   vk_barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
              VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
   work(r, HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT);
   ASSERT_TRUE(resolve());
   expect(r, HK_SYNC_NONE, 1);
   expect_tiling(r, HK_SYNC_NONE);
}

TEST_F(Sync, HelpersBetweenPassesWaitBeforeTiling)
{
   unsigned a = stream(HK_SYNC_RENDER), helper = stream(HK_SYNC_CDM);
   unsigned b = stream(HK_SYNC_RENDER);
   work(a, HK_SYNC_GRAPHICS);
   work(helper, HK_SYNC_ALL);
   work(b, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(b, 1, 1);
   expect_tiling(b, 1);
}

TEST_F(Sync, FallbackWaitsBeforeTiling)
{
   unsigned helper = stream(HK_SYNC_CDM), r = stream(HK_SYNC_RENDER);
   unsigned r2 = stream(HK_SYNC_RENDER);
   work(r, HK_SYNC_GRAPHICS);
   work(helper, HK_SYNC_ALL);
   work(r2, HK_SYNC_GRAPHICS);
   ASSERT_FALSE(resolve());
   expect(r2, 1, 1);
   expect_tiling(r2, 1);
}

TEST_F(Sync, IndependentEngines)
{
   unsigned c = stream(HK_SYNC_CDM), r = stream(HK_SYNC_RENDER);
   work(c, HK_SYNC_COMPUTE);
   work(r, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(c, HK_SYNC_NONE, HK_SYNC_NONE);
   expect(r, HK_SYNC_NONE, HK_SYNC_NONE);
}

TEST_F(Sync, ComputeToRenderAndRenderToCompute)
{
   unsigned a = stream(HK_SYNC_CDM), b = stream(HK_SYNC_RENDER);
   unsigned independent = stream(HK_SYNC_CDM), d = stream(HK_SYNC_CDM);
   work(a, HK_SYNC_COMPUTE);
   barrier(HK_SYNC_COMPUTE, HK_SYNC_GRAPHICS);
   work(b, HK_SYNC_GRAPHICS);
   work(independent, HK_SYNC_COMPUTE);
   barrier(HK_SYNC_GRAPHICS, HK_SYNC_COMPUTE);
   work(d, HK_SYNC_COMPUTE);
   ASSERT_TRUE(resolve());
   expect(b, HK_SYNC_NONE, 1);
   expect(independent, HK_SYNC_NONE, HK_SYNC_NONE);
   /* The compute producer is inherited through the dependency chain. */
   expect(d, 1, 1);
}

TEST_F(Sync, IndependentBarrierPairsDoNotCross)
{
   unsigned c = stream(HK_SYNC_CDM), r = stream(HK_SYNC_RENDER);
   unsigned c2 = stream(HK_SYNC_CDM), r2 = stream(HK_SYNC_RENDER);
   work(c, HK_SYNC_COMPUTE);
   work(r, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
   barrier(HK_SYNC_GRAPHICS, HK_SYNC_GRAPHICS);
   work(c2, HK_SYNC_COMPUTE);
   work(r2, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(c2, HK_SYNC_NONE, 1);
   expect(r2, 1, HK_SYNC_NONE);
}

TEST_F(Sync, TransfersTrackTheirActualEngine)
{
   unsigned c = stream(HK_SYNC_CDM), r = stream(HK_SYNC_RENDER);
   unsigned read = stream(HK_SYNC_CDM);
   work(c, HK_SYNC_TRANSFER);
   work(r, HK_SYNC_TRANSFER);
   barrier(HK_SYNC_TRANSFER, HK_SYNC_COMPUTE);
   work(read, HK_SYNC_COMPUTE);
   ASSERT_TRUE(resolve());
   expect(read, 1, 1);
}

TEST_F(Sync, BarriersInOneDependencyInfoDoNotChain)
{
   unsigned c = stream(HK_SYNC_CDM), r = stream(HK_SYNC_RENDER);
   unsigned transfer = stream(HK_SYNC_CDM);
   work(c, HK_SYNC_COMPUTE);
   work(r, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_COMPUTE, HK_SYNC_GRAPHICS);
   events.back().barrier_group = 1;
   barrier(HK_SYNC_GRAPHICS, HK_SYNC_TRANSFER);
   events.back().barrier_group = 1;
   work(transfer, HK_SYNC_TRANSFER);
   ASSERT_TRUE(resolve());
   expect(transfer, 1, HK_SYNC_NONE);
}

TEST_F(Sync, BarrierOnlyCommandBufferAndChain)
{
   unsigned c = stream(HK_SYNC_CDM);
   work(c, HK_SYNC_COMPUTE);
   ASSERT_TRUE(resolve());
   events.clear();
   barrier(HK_SYNC_COMPUTE, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_GRAPHICS, HK_SYNC_TRANSFER);
   ASSERT_TRUE(resolve());
   events.clear();
   unsigned read = stream(HK_SYNC_RENDER);
   work(read, HK_SYNC_TRANSFER);
   ASSERT_TRUE(resolve());
   expect(read, HK_SYNC_NONE, 1);
}

TEST_F(Sync, BarrierScopeSurvivesNextSubmit)
{
   unsigned c = stream(HK_SYNC_CDM);
   work(c, HK_SYNC_COMPUTE);
   barrier(HK_SYNC_COMPUTE, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   hk_sync_next_submit(&state);
   events.clear();
   unsigned r = stream(HK_SYNC_RENDER);
   work(r, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(r, HK_SYNC_NONE, 0);
}

TEST_F(Sync, MergedStreamsPreserveBarrierAndOutgoingFrontier)
{
   unsigned c = stream(HK_SYNC_CDM), merged = stream(HK_SYNC_CDM);
   unsigned r = stream(HK_SYNC_RENDER);
   streams[merged].index = 0;
   remap[merged] = c;
   streams[r].before[HK_SYNC_CDM] = 1;
   work(c, HK_SYNC_COMPUTE);
   barrier(HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
   work(merged, HK_SYNC_COMPUTE);
   barrier(HK_SYNC_COMPUTE, HK_SYNC_GRAPHICS);
   work(r, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(c, HK_SYNC_NONE, HK_SYNC_NONE);
   expect(r, HK_SYNC_NONE, 1);
}

TEST_F(Sync, RemovedEmptyStream)
{
   unsigned gone = stream(HK_SYNC_RENDER), c = stream(HK_SYNC_CDM);
   streams[gone].index = 0;
   remap[gone] = HK_SYNC_NONE;
   streams[c].before[HK_SYNC_RENDER] = 0;
   work(gone, HK_SYNC_GRAPHICS);
   work(c, HK_SYNC_TRANSFER);
   ASSERT_TRUE(resolve());
   expect(c, HK_SYNC_NONE, HK_SYNC_NONE);
}

TEST_F(Sync, HelpersOrderTheirConsumers)
{
   unsigned r = stream(HK_SYNC_RENDER), helper = stream(HK_SYNC_CDM);
   unsigned read = stream(HK_SYNC_RENDER);
   work(r, HK_SYNC_GRAPHICS);
   work(helper, HK_SYNC_ALL);
   work(read, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(helper, 1, HK_SYNC_NONE);
   expect(read, 1, 1);
}

TEST_F(Sync, ReorderedHelpersFallBackWithoutForwardWaits)
{
   unsigned helper = stream(HK_SYNC_CDM), r = stream(HK_SYNC_RENDER);
   /* Recording order differs from physical order. */
   work(r, HK_SYNC_GRAPHICS);
   work(helper, HK_SYNC_ALL);
   ASSERT_FALSE(resolve());
   expect(helper, 0, 0);
   expect(r, 0, 1);
}

TEST_F(Sync, RepeatedResolutionDoesNotMutateRecording)
{
   unsigned c = stream(HK_SYNC_CDM), r = stream(HK_SYNC_RENDER);
   work(c, HK_SYNC_COMPUTE);
   barrier(HK_SYNC_COMPUTE, HK_SYNC_GRAPHICS);
   work(r, HK_SYNC_GRAPHICS);
   auto original = events;
   ASSERT_TRUE(resolve());
   hk_sync_init(&state);
   for (auto &s : streams)
      s.wait = hk_sync_empty();
   ASSERT_TRUE(resolve());
   expect(r, HK_SYNC_NONE, 1);
   ASSERT_EQ(events.size(), original.size());
   for (unsigned i = 0; i < events.size(); ++i) {
      EXPECT_EQ(events[i].stream, original[i].stream);
      EXPECT_EQ(events[i].src, original[i].src);
      EXPECT_EQ(events[i].dst, original[i].dst);
   }
}

TEST(SyncScopes, NoneTopBottomAndAliases)
{
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_NONE, true), 0u);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, true), 0u);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, false), HK_SYNC_ALL);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, true), HK_SYNC_ALL);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, false), 0u);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, true), HK_SYNC_ALL);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, false), HK_SYNC_TRANSFER);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, true),
             HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, false),
             HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT);
}

TEST(SyncScopes, FragmentAndPreRasterScopes)
{
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, false),
             HK_SYNC_FRAGMENT);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, false),
             HK_SYNC_FRAGMENT);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, false),
             HK_SYNC_GRAPHICS);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, true),
             HK_SYNC_PRE_RASTER | HK_SYNC_DRAW_INDIRECT);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT, false),
             HK_SYNC_GRAPHICS);
}

TEST(SyncScopes, PipelineOrderingAndUnknownStages)
{
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, true),
             HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, true),
             HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, false),
             HK_SYNC_INDIRECT | HK_SYNC_COMPUTE | HK_SYNC_GRAPHICS);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_HOST_BIT, true), 0u);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_HOST_BIT, false), 0u);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_HOST_BIT |
                                   VK_PIPELINE_STAGE_2_TRANSFER_BIT, true),
             HK_SYNC_TRANSFER);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT, true),
             HK_SYNC_INDIRECT);
   EXPECT_EQ(hk_sync_stage_mask(VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT, false),
             HK_SYNC_INDIRECT | HK_SYNC_COMPUTE | HK_SYNC_GRAPHICS);
   EXPECT_EQ(hk_sync_stage_mask(UINT64_C(1) << 63, false), HK_SYNC_ALL);
}

TEST(SyncSlicing, IncomingLocalNoneAndWideIndices)
{
   EXPECT_EQ(hk_sync_rebase(HK_SYNC_NONE, 64), HK_SYNC_NONE);
   EXPECT_EQ(hk_sync_rebase(0, 64), 0u);
   EXPECT_EQ(hk_sync_rebase(2, 64), 0u);
   EXPECT_EQ(hk_sync_rebase(64, 64), 0u);
   EXPECT_EQ(hk_sync_rebase(65, 64), 1u);
   EXPECT_EQ(hk_sync_rebase(100001, 100000), 1u);
}

TEST(SyncScopes, ExecutionOnlyAndOneSidedMemoryScopes)
{
   EXPECT_EQ(hk_sync_ordered_stages(HK_SYNC_COMPUTE, HK_SYNC_GRAPHICS, 0, 0),
             HK_SYNC_COMPUTE | HK_SYNC_GRAPHICS);
   EXPECT_EQ(hk_sync_ordered_stages(0, HK_SYNC_COMPUTE, 0, 0), 0u);
   EXPECT_EQ(hk_sync_ordered_stages(HK_SYNC_COMPUTE, 0, 0, 0), 0u);
   EXPECT_EQ(hk_sync_ordered_stages(HK_SYNC_COMPUTE, 0,
                                   VK_ACCESS_2_SHADER_WRITE_BIT, 0), HK_SYNC_COMPUTE);
   EXPECT_EQ(hk_sync_ordered_stages(0, HK_SYNC_COMPUTE, 0,
                                   VK_ACCESS_2_SHADER_READ_BIT), HK_SYNC_COMPUTE);
}

/* Compare the recording index with an independent linear oracle after every
 * insertion/move, including repeated work declarations and barriers. */
TEST(SyncIndex, ReorderedRecording)
{
   std::vector<hk_sync_event> events;
   std::vector<uint32_t> first(16, HK_SYNC_NONE);
   uint32_t random = 0x8132;
   auto next = [&]() { return random = random * 1664525u + 1013904223u; };

   for (unsigned step = 0; step < 2000; ++step) {
      unsigned old_end = events.size();
      unsigned count = 1 + next() % 4;
      for (unsigned j = 0; j < count; ++j) {
         uint32_t stream = (next() % 5 == 0) ? HK_SYNC_NONE : next() % 16;
         hk_sync_index_event(first.data(), stream, events.size());
         events.push_back({stream, 0, HK_SYNC_COMPUTE});
      }

      /* Hoist the newly recorded tail to an arbitrary earlier boundary,
       * matching both barrier insertion and merge-pre stream placement. */
      unsigned at = next() % (old_end + 1);
      std::rotate(events.begin() + at, events.begin() + old_end, events.end());
      hk_sync_reindex_events(first.data(), events.data(), at, events.size());

      std::vector<uint32_t> expected(first.size(), HK_SYNC_NONE);
      for (unsigned i = 0; i < events.size(); ++i) {
         uint32_t stream = events[i].stream;
         if (stream != HK_SYNC_NONE && expected[stream] == HK_SYNC_NONE)
            expected[stream] = i;
      }
      ASSERT_EQ(first, expected) << "after recording step " << step;
   }
}

TEST(SyncIndex, MergeAndRemove)
{
   uint32_t first[] = {10, 2, 7, HK_SYNC_NONE};
   /* Physical CDM ordering can differ from event order. */
   hk_sync_remap_first_event(first, 1, 0);
   EXPECT_EQ(first[0], 2u);
   EXPECT_EQ(first[1], HK_SYNC_NONE);
   hk_sync_remap_first_event(first, 2, 0);
   EXPECT_EQ(first[0], 2u);
   EXPECT_EQ(first[2], HK_SYNC_NONE);
   hk_sync_remap_first_event(first, 3, 0);
   EXPECT_EQ(first[0], 2u);
   hk_sync_remap_first_event(first, 0, HK_SYNC_NONE);
   EXPECT_EQ(first[0], HK_SYNC_NONE);

   /* Removing an empty render leaves its event in the log; a later move
    * must not make the removed stream live again. */
   struct hk_sync_event events[] = {{HK_SYNC_NONE, 0, 0}, {0, 0, 0}};
   hk_sync_reindex_events(first, events, 0, 2);
   EXPECT_EQ(first[0], HK_SYNC_NONE);
}

TEST_F(Sync, SatisfiedCrossEngineCdmDoesNotFabricateWaitOnLaterQueryCopy)
{
   /* Frame N: CDM #1 (clear) -> GRAPHICS barrier -> RENDER #1 (waits CDM #1)
    * -> RENDER #2 -> TRANSFER CDM #2 (query copy, no barrier to GRAPHICS). */
   unsigned clear = stream(HK_SYNC_CDM);
   unsigned r1 = stream(HK_SYNC_RENDER);
   unsigned r2 = stream(HK_SYNC_RENDER);
   unsigned qcopy = stream(HK_SYNC_CDM);
   work(clear, HK_SYNC_FRAGMENT);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_GRAPHICS);
   work(r1, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_GRAPHICS, HK_SYNC_GRAPHICS);
   work(r2, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_ALL, HK_SYNC_TRANSFER);
   work(qcopy, HK_SYNC_TRANSFER);
   ASSERT_TRUE(resolve());
   expect(r1, HK_SYNC_NONE, 1);
   expect(qcopy, 2, 1);

   /* RENDER #1 waited on CDM #1; qcopy (CDM #2) was not waited on by VDM. */
   hk_sync_next_submit_waited(&state, /*vdm_waited_cdm=*/1,
                              /*cdm_waited_vdm=*/2, /*nr_cdm=*/2);
   EXPECT_TRUE(state.cdm_unwaited);

   /* Frame N+1: RENDER #1 has NO barrier from TRANSFER, so it must NOT wait
    * on CDM #2 (the stale pending CDM #1 was already satisfied). */
   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned next_r1 = stream(HK_SYNC_RENDER);
   unsigned next_r2 = stream(HK_SYNC_RENDER);
   work(next_r1, HK_SYNC_GRAPHICS);
   /* An explicit TRANSFER -> GRAPHICS barrier must still observe CDM #2! */
   barrier(HK_SYNC_TRANSFER, HK_SYNC_GRAPHICS);
   work(next_r2, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(next_r1, 0, HK_SYNC_NONE);
   expect(next_r2, 0, 0);
}

TEST_F(Sync, SatisfiedCrossEngineCdmPreservesSameEngineCdmBarrier)
{
   unsigned c1 = stream(HK_SYNC_CDM);
   unsigned r1 = stream(HK_SYNC_RENDER);
   work(c1, HK_SYNC_COMPUTE);
   barrier(HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
   barrier(HK_SYNC_COMPUTE, HK_SYNC_GRAPHICS);
   work(r1, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(r1, HK_SYNC_NONE, 1);

   /* RENDER #1 waited on CDM #1, but no CDM waited on CDM #1. */
   hk_sync_next_submit_waited(&state, /*vdm_waited_cdm=*/1, HK_SYNC_NONE,
                              /*nr_cdm=*/1);
   EXPECT_FALSE(state.cdm_unwaited);

   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned r2 = stream(HK_SYNC_RENDER);
   unsigned c2 = stream(HK_SYNC_CDM);
   work(r2, HK_SYNC_GRAPHICS);
   work(c2, HK_SYNC_COMPUTE);
   ASSERT_TRUE(resolve());
   /* Future RENDER needs no CDM wait, while future CDM retains its own wait. */
   expect(r2, HK_SYNC_NONE, HK_SYNC_NONE);
   expect(c2, HK_SYNC_NONE, 0);
}

TEST_F(Sync, PrivateQueryFlushDoesNotStallNextFramePublicBarriers)
{
   /* Frame N: RENDER #1 -> private HK_SYNC_QUERY flush CDM #1. */
   unsigned r1 = stream(HK_SYNC_RENDER);
   unsigned qflush = stream(HK_SYNC_CDM);
   work(r1, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_GRAPHICS, HK_SYNC_QUERY);
   work(qflush, HK_SYNC_QUERY);
   ASSERT_TRUE(resolve());
   expect(r1, HK_SYNC_NONE, HK_SYNC_NONE);
   expect(qflush, 1, HK_SYNC_NONE);

   hk_sync_next_submit_waited(&state, /*vdm_waited_cdm=*/HK_SYNC_NONE,
                              /*cdm_waited_vdm=*/1, /*nr_cdm=*/1);
   EXPECT_TRUE(state.cdm_unwaited);

   /* Frame N+1: ALL_COMMANDS -> TRANSFER barrier + VDM clear + ALL_GRAPHICS ->
    * ALL_GRAPHICS + VDM shadow render must NOT wait on Frame N's private
    * HK_SYNC_QUERY CDM, while still keeping RENDER dependencies intact. */
   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned next_clear = stream(HK_SYNC_RENDER);
   unsigned next_shadow = stream(HK_SYNC_RENDER);
   barrier(HK_SYNC_ALL, HK_SYNC_TRANSFER);
   work(next_clear, HK_SYNC_TRANSFER);
   barrier(HK_SYNC_TRANSFER, HK_SYNC_GRAPHICS);
   work(next_shadow, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(next_clear, 0, HK_SYNC_NONE);
   expect(next_shadow, 1, HK_SYNC_NONE);
   expect_tiling(next_clear, HK_SYNC_NONE);
}

TEST_F(Sync, InRenderAllCommandsTimestampWaitsOnPrivateQueryFlush)
{
   /* Same-submit: RENDER #1 -> HK_SYNC_QUERY CDM #1 -> in-render timestamp
    * (HK_SYNC_ALL_DOMAINS) on RENDER #2 MUST wait on CDM #1. */
   unsigned r1 = stream(HK_SYNC_RENDER);
   unsigned qflush = stream(HK_SYNC_CDM);
   unsigned r_ts = stream(HK_SYNC_RENDER);
   work(r1, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_GRAPHICS, HK_SYNC_QUERY);
   work(qflush, HK_SYNC_QUERY);
   work(r_ts, HK_SYNC_ALL_DOMAINS);
   ASSERT_TRUE(resolve());
   expect(qflush, 1, HK_SYNC_NONE);
   expect(r_ts, 1, 1);

   /* Cross-submit: RENDER #1 -> HK_SYNC_QUERY CDM #1 in Submit 1; Submit 2's
    * in-render ALL_COMMANDS timestamp MUST wait on CDM 0. */
   hk_sync_init(&state);
   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned s1_r = stream(HK_SYNC_RENDER);
   unsigned s1_q = stream(HK_SYNC_CDM);
   work(s1_r, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_GRAPHICS, HK_SYNC_QUERY);
   work(s1_q, HK_SYNC_QUERY);
   ASSERT_TRUE(resolve());
   hk_sync_next_submit_waited(&state, /*vdm_waited_cdm=*/HK_SYNC_NONE,
                              /*cdm_waited_vdm=*/1, /*nr_cdm=*/1);

   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned s2_ts = stream(HK_SYNC_RENDER);
   work(s2_ts, HK_SYNC_ALL_DOMAINS);
   ASSERT_TRUE(resolve());
   expect(s2_ts, 0, 0);
}

TEST_F(Sync, CrossCmdBufHostAvailabilityBarrierWaitsOnPriorRender)
{
   /* Same-submit two-CB case: CB1 renders (VDM #1), CB2 records a
    * graphics-write -> HOST_READ barrier with no local VDM stream and emits
    * the synthetic ALL_COMMANDS -> COMPUTE_SHADER barrier + CDM availability
    * write. CB2's CDM stream must wait on CB1's VDM #1. */
   unsigned cb1_vdm = stream(HK_SYNC_RENDER);
   work(cb1_vdm, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());

   streams.clear(), remap.clear(), events.clear(), next[0] = 1, next[1] = 0;
   vk_barrier(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
              VK_PIPELINE_STAGE_2_HOST_BIT);
   vk_barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   unsigned cb2_cdm = stream(HK_SYNC_CDM);
   work(cb2_cdm, HK_SYNC_ALL);
   ASSERT_TRUE(resolve());
   expect(cb2_cdm, 1, HK_SYNC_NONE);

   /* Cross-submit two-CB case: Submit 1 ends with VDM #1; Submit 2 has only
    * the barrier-only CB2 availability CDM stream, which must wait on prior
    * submit's VDM (index 0). */
   hk_sync_init(&state);
   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned s1_vdm = stream(HK_SYNC_RENDER);
   work(s1_vdm, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   hk_sync_next_submit_waited(&state, /*vdm_waited_cdm=*/HK_SYNC_NONE,
                              /*cdm_waited_vdm=*/HK_SYNC_NONE, /*nr_cdm=*/0);

   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   vk_barrier(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
              VK_PIPELINE_STAGE_2_HOST_BIT);
   vk_barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   unsigned s2_cdm = stream(HK_SYNC_CDM);
   work(s2_cdm, HK_SYNC_ALL);
   ASSERT_TRUE(resolve());
   expect(s2_cdm, 0, HK_SYNC_NONE);
}

TEST_F(Sync, EmptyVdmClearCrossEngineOrderingAndMerge)
{
   /* VDM #1 -> lowered empty-VDM CDM clear (no API barrier) -> VDM #2.
    * Bracketing the CDM clear with FRAGMENT -> FRAGMENT events orders both
    * VDM #1 -> CDM clear and CDM clear -> VDM #2 without fallback and keeps
    * VDM #2's tiling stage free to overlap the clear. */
   unsigned r1 = stream(HK_SYNC_RENDER);
   unsigned gone = stream(HK_SYNC_RENDER);
   unsigned clear = stream(HK_SYNC_CDM);
   unsigned r2 = stream(HK_SYNC_RENDER);
   streams[gone].index = 0;
   remap[gone] = HK_SYNC_NONE;
   streams[clear].before[HK_SYNC_RENDER] = 1;
   streams[r2].index = 2;
   streams[r2].before[HK_SYNC_RENDER] = 1;
   work(r1, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   work(clear, HK_SYNC_FRAGMENT);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   work(r2, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(r1, HK_SYNC_NONE, HK_SYNC_NONE);
   expect(clear, 1, HK_SYNC_NONE);
   expect(r2, 1, 1);
   expect_tiling(r2, HK_SYNC_NONE);
   EXPECT_EQ(streams[r2].wait_tiling.engine[HK_SYNC_CDM], HK_SYNC_NONE);

   /* Consecutive empty-VDM clears that merge into one CDM stream must still
    * resolve without fallback, avoid self-waits, and order VDM #1 -> merged
    * clear -> VDM #2 cleanly. */
   hk_sync_init(&state);
   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned m_r1 = stream(HK_SYNC_RENDER);
   unsigned m_clear1 = stream(HK_SYNC_CDM);
   unsigned m_clear2 = stream(HK_SYNC_CDM);
   unsigned m_r2 = stream(HK_SYNC_RENDER);
   streams[m_clear2].index = 0;
   remap[m_clear2] = m_clear1;
   streams[m_r2].before[HK_SYNC_CDM] = 1;
   work(m_r1, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   work(m_clear1, HK_SYNC_FRAGMENT);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   work(m_clear2, HK_SYNC_FRAGMENT);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   work(m_r2, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(m_clear1, 1, HK_SYNC_NONE);
   expect(m_r2, 1, 1);
   expect_tiling(m_r2, HK_SYNC_NONE);
   EXPECT_EQ(streams[m_r2].wait_tiling.engine[HK_SYNC_CDM], HK_SYNC_NONE);

   /* Cross-submit: VDM #1 in Submit 1 -> empty-VDM CDM clear in Submit 2 ->
    * VDM #2 in Submit 3 without API barriers between submits. */
   hk_sync_init(&state);
   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned s1_r = stream(HK_SYNC_RENDER);
   work(s1_r, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   hk_sync_next_submit_waited(&state, HK_SYNC_NONE, HK_SYNC_NONE, 0);

   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned s2_clear = stream(HK_SYNC_CDM);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   work(s2_clear, HK_SYNC_FRAGMENT);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   ASSERT_TRUE(resolve());
   expect(s2_clear, 0, HK_SYNC_NONE);
   hk_sync_next_submit_waited(&state, HK_SYNC_NONE, 0, 1);

   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned s3_r = stream(HK_SYNC_RENDER);
   work(s3_r, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(s3_r, 0, 0);
   expect_tiling(s3_r, HK_SYNC_NONE);
   EXPECT_EQ(streams[s3_r].wait_tiling.engine[HK_SYNC_CDM], HK_SYNC_NONE);
}

TEST_F(Sync, VdmUnwaitedSymmetricTracking)
{
   /* Submit 1: 2 VDM renders, CDM waits only on VDM #1 -> vdm_unwaited = true. */
   unsigned v1 = stream(HK_SYNC_RENDER);
   unsigned v2 = stream(HK_SYNC_RENDER);
   unsigned c1 = stream(HK_SYNC_CDM);
   work(v1, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_GRAPHICS, HK_SYNC_COMPUTE);
   work(c1, HK_SYNC_COMPUTE);
   work(v2, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   hk_sync_next_submit_waited2(&state, /*vdm_waited_cdm=*/HK_SYNC_NONE,
                               /*cdm_waited_vdm=*/1, /*nr_vdm=*/2, /*nr_cdm=*/1);
   EXPECT_TRUE(state.vdm_unwaited);
   EXPECT_TRUE(state.cdm_unwaited);

   /* Empty submit preserves both vdm_unwaited and cdm_unwaited. */
   hk_sync_next_submit_waited2(&state, HK_SYNC_NONE, HK_SYNC_NONE, 0, 0);
   EXPECT_TRUE(state.vdm_unwaited);
   EXPECT_TRUE(state.cdm_unwaited);

   /* Submit 2: CDM-only submit that waits on prior VDM (0) clears vdm_unwaited. */
   hk_sync_next_submit_waited2(&state, /*vdm_waited_cdm=*/HK_SYNC_NONE,
                               /*cdm_waited_vdm=*/0, /*nr_vdm=*/0, /*nr_cdm=*/1);
   EXPECT_FALSE(state.vdm_unwaited);
   EXPECT_TRUE(state.cdm_unwaited);

   /* Submit 3: CDM-only submit without new VDM leaves vdm_unwaited false. */
   hk_sync_next_submit_waited2(&state, /*vdm_waited_cdm=*/HK_SYNC_NONE,
                               /*cdm_waited_vdm=*/HK_SYNC_NONE, /*nr_vdm=*/0,
                               /*nr_cdm=*/2);
   EXPECT_FALSE(state.vdm_unwaited);
}

TEST_F(Sync, AttachmentOnlyVsNonAttachmentRenderBarrierTracking)
{
   /* Attachment-only barrier orders render passes without flagging a
    * fragment-shader/memory-read dependency on the immediately preceding pass. */
   unsigned r1 = stream(HK_SYNC_RENDER);
   unsigned r2 = stream(HK_SYNC_RENDER);
   unsigned r3 = stream(HK_SYNC_RENDER);
   work(r1, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT, HK_SYNC_FRAGMENT,
           /*att_only=*/true);
   work(r2, HK_SYNC_GRAPHICS);
   /* Non-attachment barrier (e.g. COLOR_ATTACHMENT_OUTPUT -> FRAGMENT_SHADER)
    * records wait_non_att_render on r2. */
   barrier(HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT, HK_SYNC_FRAGMENT,
           /*att_only=*/false);
   work(r3, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(r2, 1, HK_SYNC_NONE);
   EXPECT_EQ(streams[r2].wait_non_att_render, HK_SYNC_NONE);
   expect(r3, 2, HK_SYNC_NONE);
   EXPECT_EQ(streams[r3].wait_non_att_render, 2u);
}

TEST_F(Sync, NonAttachmentBarrierPropagatesThroughChainedAttachmentBarrier)
{
   unsigned r1 = stream(HK_SYNC_RENDER);
   unsigned r2 = stream(HK_SYNC_RENDER);
   work(r1, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_GRAPHICS, HK_SYNC_FRAGMENT, /*att_only=*/false);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT, /*att_only=*/true);
   work(r2, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(r2, 1, HK_SYNC_NONE);
   EXPECT_EQ(streams[r2].wait_non_att_render, 1u);

   /* Cross-submit: non_att_pending rebases to 0 for the next submit. */
   hk_sync_next_submit_waited2(&state, HK_SYNC_NONE, HK_SYNC_NONE, 2, 0);
   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned r3 = stream(HK_SYNC_RENDER);
   work(r3, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(r3, 0, HK_SYNC_NONE);
   EXPECT_EQ(streams[r3].wait_non_att_render, 0u);
}

TEST_F(Sync, TrailingMergeBarrierDistinguishesNonAttVsWarAttOnly)
{
   /* Models an open render r1 whose kept attachment barrier also targeted
    * FRAGMENT_SHADER (hoisted copy + trailing copy both have att_only=false):
    * r2 must observe BOTH wait.engine[RENDER]==1 AND wait_non_att_render==1.
    * Then a pure attachment-only WAR barrier between r2 and r3 still records
    * wait.engine[RENDER]==2 (so hk_can_inter_merge_vdm rejects WAR when r2 can
    * sample/alias) while keeping wait_non_att_render==1 (not 2). */
   unsigned r1 = stream(HK_SYNC_RENDER);
   unsigned r2 = stream(HK_SYNC_RENDER);
   unsigned r3 = stream(HK_SYNC_RENDER);
   barrier(HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT, HK_SYNC_FRAGMENT,
           /*att_only=*/false);
   work(r1, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT, HK_SYNC_FRAGMENT,
           /*att_only=*/false);
   work(r2, HK_SYNC_GRAPHICS);
   barrier(HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT, HK_SYNC_FRAGMENT,
           /*att_only=*/true);
   work(r3, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(r2, 1, HK_SYNC_NONE);
   EXPECT_EQ(streams[r2].wait_non_att_render, 1u);
   expect(r3, 2, HK_SYNC_NONE);
   EXPECT_EQ(streams[r3].wait_non_att_render, 1u);
}

TEST_F(Sync, EmptyVdmFragmentBracketedCdmClearSyncAndUnwaitedTracking)
{
   /* Models hk_optimize_empty_vdm() bracketing CDM fast-clears with
    * HK_SYNC_FRAGMENT -> HK_SYNC_FRAGMENT barriers around clear work. */
   unsigned v1 = stream(HK_SYNC_RENDER);
   unsigned c1 = stream(HK_SYNC_CDM);
   unsigned c2 = stream(HK_SYNC_CDM);
   unsigned v2 = stream(HK_SYNC_RENDER);
   work(v1, HK_SYNC_GRAPHICS);
   /* Empty-VDM clear #1 */
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   work(c1, HK_SYNC_FRAGMENT);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   /* Consecutive empty-VDM clear #2 */
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   work(c2, HK_SYNC_FRAGMENT);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   /* Following render pass */
   work(v2, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(v1, HK_SYNC_NONE, HK_SYNC_NONE);
   expect(c1, 1, HK_SYNC_NONE);
   expect(c2, 1, 1);
   expect(v2, 1, 2);
   expect_tiling(v2, HK_SYNC_NONE);

   /* After submit 1, v2 ran after c1/c2 without being waited on by CDM,
    * while v2 waited on c2 -> vdm_unwaited = true, cdm_unwaited = false. */
   hk_sync_next_submit_waited2(&state, /*vdm_waited_cdm=*/2,
                               /*cdm_waited_vdm=*/1, /*nr_vdm=*/2, /*nr_cdm=*/2);
   EXPECT_TRUE(state.vdm_unwaited);
   EXPECT_FALSE(state.cdm_unwaited);

   /* Submit 2: CDM-only empty-VDM clear must wait on Submit 1's v2 (index 0)
    * and clear vdm_unwaited while setting cdm_unwaited = true. */
   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned s2_c = stream(HK_SYNC_CDM);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   work(s2_c, HK_SYNC_FRAGMENT);
   barrier(HK_SYNC_FRAGMENT, HK_SYNC_FRAGMENT);
   ASSERT_TRUE(resolve());
   expect(s2_c, 0, 0);
   hk_sync_next_submit_waited2(&state, /*vdm_waited_cdm=*/HK_SYNC_NONE,
                               /*cdm_waited_vdm=*/0, /*nr_vdm=*/0, /*nr_cdm=*/1);
   EXPECT_FALSE(state.vdm_unwaited);
   EXPECT_TRUE(state.cdm_unwaited);

   /* Submit 3: Render pass must wait on Submit 2's CDM clear (index 0). */
   streams.clear(), remap.clear(), events.clear(), next[0] = next[1] = 0;
   unsigned s3_v = stream(HK_SYNC_RENDER);
   work(s3_v, HK_SYNC_GRAPHICS);
   ASSERT_TRUE(resolve());
   expect(s3_v, 0, 0);
}

TEST_F(Sync, DeferredRtSrvRtCancelPreservesPreAndPostDependencies)
{
   /* CDM #1 (COMPUTE) -> merged VDM #1 (Pass 1 + Pass 2 after ceremonial
    * RT->SRV->RT cancel hoists B1 and B2 ahead of VDM #1 and appends a
    * trailing COLOR_ATT_OUTPUT -> (FRAGMENT|COMPUTE) barrier on VDM #1 close)
    * -> CDM #2 (COMPUTE) with no explicit barrier between Pass 2 and CDM #2.
    * VDM #1 must wait on CDM #1 (via hoisted B2), and CDM #2 must wait on
    * VDM #1 (via trailing hoisted_dst), with zero fallback. */
   unsigned c1 = stream(HK_SYNC_CDM);
   unsigned r1 = stream(HK_SYNC_RENDER);
   unsigned c2 = stream(HK_SYNC_CDM);

   work(c1, HK_SYNC_COMPUTE);
   /* Hoisted B1 (group 1) then B2 (group 2) ahead of r1. */
   events.push_back({HK_SYNC_NONE,
                     HK_SYNC_FRAGMENT | HK_SYNC_PRE_RASTER |
                        HK_SYNC_DRAW_INDIRECT,
                     HK_SYNC_FRAGMENT | HK_SYNC_COMPUTE, 1});
   events.push_back(
      {HK_SYNC_NONE, HK_SYNC_FRAGMENT | HK_SYNC_COMPUTE, HK_SYNC_FRAGMENT, 2});
   work(r1, HK_SYNC_GRAPHICS);
   /* Trailing barrier emitted when merge_cs closes (merge_hoisted_dst). */
   barrier(HK_SYNC_FRAGMENT | HK_SYNC_PRE_RASTER | HK_SYNC_DRAW_INDIRECT,
           HK_SYNC_FRAGMENT | HK_SYNC_COMPUTE);
   work(c2, HK_SYNC_COMPUTE);

   ASSERT_TRUE(resolve());
   expect(c1, HK_SYNC_NONE, HK_SYNC_NONE);
   expect(r1, HK_SYNC_NONE, 1);
   expect(c2, 1, 1);
}

TEST_F(Sync, FoldedClearPreservesPriorProducerBarrierChain)
{
   /* CDM #1 (COMPUTE) -> B1 (COMPUTE -> TRANSFER) -> folded ClearColorImage
    * (zero CDM stream emitted) -> B2 (TRANSFER -> FRAGMENT) -> VDM #1.
    * VDM #1 must still wait on CDM #1 through the empty TRANSFER chain. */
   unsigned c1 = stream(HK_SYNC_CDM);
   unsigned r1 = stream(HK_SYNC_RENDER);

   work(c1, HK_SYNC_COMPUTE);
   vk_barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
              VK_PIPELINE_STAGE_2_CLEAR_BIT);
   vk_barrier(VK_PIPELINE_STAGE_2_CLEAR_BIT,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
   work(r1, HK_SYNC_GRAPHICS);

   ASSERT_TRUE(resolve());
   expect(c1, HK_SYNC_NONE, HK_SYNC_NONE);
   expect(r1, HK_SYNC_NONE, 1);
}

TEST_F(Sync, DeferredRtFlushPreservesTransitiveChainToTransfer)
{
   /* VDM #1 (GRAPHICS) -> replayed B1 (COLOR_ATT -> COMPUTE, group 1) ->
    * B_mid (COMPUTE -> COPY, group 2) -> CDM #1 (TRANSFER).
    * CDM #1 must wait on VDM #1 across the transitive chain with zero fallback. */
   unsigned r1 = stream(HK_SYNC_RENDER);
   unsigned c1 = stream(HK_SYNC_CDM);

   work(r1, HK_SYNC_GRAPHICS);
   events.push_back({HK_SYNC_NONE,
                     hk_sync_stage_mask(
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, true),
                     hk_sync_stage_mask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                        false),
                     1});
   events.push_back(
      {HK_SYNC_NONE,
       hk_sync_stage_mask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, true),
       hk_sync_stage_mask(VK_PIPELINE_STAGE_2_COPY_BIT, false), 2});
   work(c1, HK_SYNC_TRANSFER);

   ASSERT_TRUE(resolve());
   expect(r1, HK_SYNC_NONE, HK_SYNC_NONE);
   expect(c1, 1, HK_SYNC_NONE);
}

TEST_F(Sync, HoistedKeepAndReplayedDeferUseDistinctBarrierGroups)
{
   /* CDM #1 (TRANSFER) -> hoisted KEEP (COPY -> FRAG, group 1) ->
    * VDM #1 (GRAPHICS) -> replayed DEFER (COLOR_ATT -> COMPUTE, group 2) ->
    * CDM #2 (COMPUTE). Distinct groups ensure DEFER snapshots post-VDM state. */
   unsigned c1 = stream(HK_SYNC_CDM);
   unsigned r1 = stream(HK_SYNC_RENDER);
   unsigned c2 = stream(HK_SYNC_CDM);

   work(c1, HK_SYNC_TRANSFER);
   events.push_back({HK_SYNC_NONE, HK_SYNC_TRANSFER, HK_SYNC_FRAGMENT, 1});
   work(r1, HK_SYNC_GRAPHICS);
   events.push_back({HK_SYNC_NONE,
                     hk_sync_stage_mask(
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, true),
                     HK_SYNC_COMPUTE, 2});
   work(c2, HK_SYNC_COMPUTE);

   ASSERT_TRUE(resolve());
   expect(c1, HK_SYNC_NONE, HK_SYNC_NONE);
   expect(r1, HK_SYNC_NONE, 1);
   expect(c2, 1, 1);
}

TEST_F(Sync, InRenderTimestampSplitOrdersAfterRenderAndFlushedClear)
{
   /* VDM #1 (first half of render) -> CDM #1 (flushed TRANSFER clear +
    * HK_SYNC_ALL timestamp) -> VDM #2 (render continuation).
    * CDM #1 waits on VDM #1, and VDM #2 waits on both VDM #1 and CDM #1. */
   unsigned r1 = stream(HK_SYNC_RENDER);
   unsigned c1 = stream(HK_SYNC_CDM);
   unsigned r2 = stream(HK_SYNC_RENDER);

   work(r1, HK_SYNC_GRAPHICS);
   work(c1, HK_SYNC_TRANSFER);
   work(c1, HK_SYNC_ALL);
   work(r2, HK_SYNC_GRAPHICS);

   ASSERT_TRUE(resolve());
   expect(r1, HK_SYNC_NONE, HK_SYNC_NONE);
   expect(c1, 1, HK_SYNC_NONE);
   expect(r2, 1, 1);
}
