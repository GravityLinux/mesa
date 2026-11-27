/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include <atomic>
#include <cstring>
#include <vector>

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/slab.h"
#include "util/box.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_threaded_context.h"
#include "util/u_upload_mgr.h"

namespace {

struct MockResource {
   struct threaded_resource base;
   uint8_t *data;
   bool read_busy;
   bool write_busy;
};

struct MockTransfer {
   struct threaded_transfer base;
   uint8_t *ptr;
};

struct MockContext;

struct MockScreen {
   struct pipe_screen base;
   uint32_t next_buffer_id;
   std::atomic<int> buffers_created;
   std::atomic<int> buffers_destroyed;
};

struct MockContext {
   struct pipe_context base;
   struct slab_child_pool transfer_pool;
   std::atomic<int> open_maps;
   std::atomic<int> once_open_maps;
   std::atomic<int> sync_write_maps;
   std::atomic<int> once_copy_maps;
   std::atomic<int> replace_calls;
};

static MockResource *
mock_res(struct pipe_resource *pres)
{
   return reinterpret_cast<MockResource *>(pres);
}

static MockScreen *
mock_screen(struct pipe_screen *pscreen)
{
   return reinterpret_cast<MockScreen *>(pscreen);
}

static MockContext *
mock_ctx(struct pipe_context *pctx)
{
   return reinterpret_cast<MockContext *>(pctx);
}

static struct pipe_resource *
mock_resource_create(struct pipe_screen *pscreen,
                     const struct pipe_resource *templ)
{
   MockScreen *ms = mock_screen(pscreen);
   MockResource *mr = CALLOC_STRUCT(MockResource);
   if (!mr)
      return NULL;

   mr->base.b = *templ;
   pipe_reference_init(&mr->base.b.reference, 1);
   mr->base.b.screen = pscreen;
   threaded_resource_init(&mr->base.b, false);
   mr->base.buffer_id_unique = ++ms->next_buffer_id;
   mr->base.allow_uma_shadow =
      (templ->target == PIPE_BUFFER) &&
      !(templ->flags & (PIPE_RESOURCE_FLAG_MAP_PERSISTENT |
                        PIPE_RESOURCE_FLAG_MAP_COHERENT |
                        PIPE_RESOURCE_FLAG_FIXED_ADDRESS |
                        PIPE_RESOURCE_FLAG_SPARSE |
                        PIPE_RESOURCE_FLAG_UNMAPPABLE |
                        PIPE_RESOURCE_FLAG_DONT_MAP_DIRECTLY |
                        PIPE_RESOURCE_FLAG_ENCRYPTED)) &&
      !(templ->bind & (PIPE_BIND_SHARED | PIPE_BIND_VERTEX_STATE | PIPE_BIND_GLOBAL));
   mr->data = static_cast<uint8_t *>(calloc(1, MAX2(templ->width0, 1u)));
   ms->buffers_created.fetch_add(1);
   return &mr->base.b;
}

static void
mock_resource_destroy(struct pipe_screen *pscreen, struct pipe_resource *pres)
{
   MockScreen *ms = mock_screen(pscreen);
   MockResource *mr = mock_res(pres);
   threaded_resource_deinit(pres);
   free(mr->data);
   FREE(mr);
   ms->buffers_destroyed.fetch_add(1);
}

static bool
mock_is_resource_busy(struct pipe_screen *pscreen,
                      struct pipe_resource *pres,
                      unsigned usage)
{
   MockResource *mr = mock_res(pres);
   if (usage & PIPE_MAP_WRITE)
      return mr->read_busy || mr->write_busy;
   if (usage & PIPE_MAP_READ)
      return mr->write_busy;
   return false;
}

static void *
mock_buffer_map(struct pipe_context *pctx,
                struct pipe_resource *pres,
                unsigned level,
                unsigned usage,
                const struct pipe_box *box,
                struct pipe_transfer **out_transfer)
{
   MockContext *mc = mock_ctx(pctx);
   MockResource *mr = mock_res(pres);
   MockTransfer *mt = CALLOC_STRUCT(MockTransfer);
   if (!mt)
      return NULL;

   pipe_resource_reference(&mt->base.b.resource, pres);
   mt->base.b.level = level;
   mt->base.b.usage = static_cast<enum pipe_map_flags>(usage);
   mt->base.b.box = *box;
   mt->ptr = mr->data + box->x;

   mc->open_maps.fetch_add(1);
   if ((usage & PIPE_MAP_ONCE) && (usage & PIPE_MAP_THREAD_SAFE)) {
      mc->once_copy_maps.fetch_add(1);
      mc->once_open_maps.fetch_add(1);
   }
   if ((usage & PIPE_MAP_WRITE) && !(usage & PIPE_MAP_UNSYNCHRONIZED))
      mc->sync_write_maps.fetch_add(1);

   *out_transfer = &mt->base.b;
   return mt->ptr;
}

static void
mock_buffer_unmap(struct pipe_context *pctx, struct pipe_transfer *ptrans)
{
   MockContext *mc = mock_ctx(pctx);
   MockTransfer *mt = reinterpret_cast<MockTransfer *>(ptrans);
   if ((mt->base.b.usage & PIPE_MAP_ONCE) && (mt->base.b.usage & PIPE_MAP_THREAD_SAFE))
      mc->once_open_maps.fetch_sub(1);
   pipe_resource_reference(&mt->base.b.resource, NULL);
   FREE(mt);
   mc->open_maps.fetch_sub(1);
}

static void
mock_transfer_flush_region(struct pipe_context *pctx,
                           struct pipe_transfer *ptrans,
                           const struct pipe_box *box)
{
   (void)pctx;
   (void)ptrans;
   (void)box;
}

static void
mock_buffer_subdata(struct pipe_context *pctx,
                    struct pipe_resource *pres,
                    unsigned usage,
                    unsigned offset,
                    unsigned size,
                    const void *data)
{
   MockResource *mr = mock_res(pres);
   memcpy(mr->data + offset, data, size);
}

static void
mock_replace_buffer_storage(struct pipe_context *pctx,
                            struct pipe_resource *dst,
                            struct pipe_resource *src,
                            unsigned num_rebinds,
                            uint64_t rebind_mask,
                            uint32_t delete_buffer_id)
{
   MockContext *mc = mock_ctx(pctx);
   MockResource *d = mock_res(dst);
   MockResource *s = mock_res(src);
   uint8_t *old_data = d->data;
   d->data = static_cast<uint8_t *>(malloc(MAX2(s->base.b.width0, 1u)));
   memcpy(d->data, s->data, s->base.b.width0);
   free(old_data);
   d->read_busy = s->read_busy;
   d->write_busy = s->write_busy;
   mc->replace_calls.fetch_add(1);
}

static void
mock_clear_buffer(struct pipe_context *pctx,
                  struct pipe_resource *pres,
                  unsigned offset,
                  unsigned size,
                  const void *clear_value,
                  int clear_value_size)
{
   (void)pctx;
   (void)pres;
   (void)offset;
   (void)size;
   (void)clear_value;
   (void)clear_value_size;
}

static void
mock_resource_copy_region(struct pipe_context *pctx,
                          struct pipe_resource *dst,
                          unsigned dst_level,
                          unsigned dstx, unsigned dsty, unsigned dstz,
                          struct pipe_resource *src,
                          unsigned src_level,
                          const struct pipe_box *src_box)
{
   (void)pctx;
   (void)dst_level;
   (void)dsty;
   (void)dstz;
   (void)src_level;
   MockResource *d = mock_res(dst);
   MockResource *s = mock_res(src);
   if (src_box->width > 0)
      memcpy(d->data + dstx, s->data + src_box->x, src_box->width);
}

static void
mock_blit(struct pipe_context *pctx, const struct pipe_blit_info *info)
{
   (void)pctx;
   (void)info;
}

static void
mock_set_shader_buffers(struct pipe_context *pctx,
                        mesa_shader_stage shader,
                        unsigned start_slot, unsigned count,
                        const struct pipe_shader_buffer *buffers,
                        unsigned writable_bitmask)
{
   (void)pctx;
   (void)shader;
   (void)start_slot;
   (void)count;
   (void)buffers;
   (void)writable_bitmask;
}

static void
mock_set_shader_images(struct pipe_context *pctx,
                       mesa_shader_stage shader,
                       unsigned start_slot, unsigned count,
                       unsigned unbind_num_trailing_slots,
                       const struct pipe_image_view *images)
{
   (void)pctx;
   (void)shader;
   (void)start_slot;
   (void)count;
   (void)unbind_num_trailing_slots;
   (void)images;
}

static struct pipe_stream_output_target *
mock_create_so_target(struct pipe_context *pctx,
                      struct pipe_resource *res,
                      unsigned buffer_offset,
                      unsigned buffer_size)
{
   struct pipe_stream_output_target *t = CALLOC_STRUCT(pipe_stream_output_target);
   pipe_reference_init(&t->reference, 1);
   t->context = pctx;
   pipe_resource_reference(&t->buffer, res);
   t->buffer_offset = buffer_offset;
   t->buffer_size = buffer_size;
   return t;
}

static void
mock_set_so_targets(struct pipe_context *pctx,
                    unsigned num_targets,
                    struct pipe_stream_output_target **targets,
                    const unsigned *offsets,
                    enum mesa_prim output_prim)
{
   (void)pctx;
   (void)num_targets;
   (void)targets;
   (void)offsets;
   (void)output_prim;
}

static void
mock_destroy_so_target(struct pipe_context *pctx,
                       struct pipe_stream_output_target *target)
{
   (void)pctx;
   pipe_resource_reference(&target->buffer, NULL);
   FREE(target);
}

static uint64_t
mock_create_texture_handle(struct pipe_context *pctx,
                           struct pipe_sampler_view *view,
                           const struct pipe_sampler_state *state)
{
   (void)pctx;
   (void)view;
   (void)state;
   return 1;
}

static void
mock_delete_texture_handle(struct pipe_context *pctx, uint64_t handle)
{
   (void)pctx;
   (void)handle;
}

static uint64_t
mock_create_image_handle(struct pipe_context *pctx,
                         const struct pipe_image_view *image)
{
   (void)pctx;
   (void)image;
   return 1;
}

static void
mock_delete_image_handle(struct pipe_context *pctx, uint64_t handle)
{
   (void)pctx;
   (void)handle;
}

static void
mock_get_query_result_resource(struct pipe_context *pctx,
                               struct pipe_query *q,
                               enum pipe_query_flags flags,
                               enum pipe_query_value_type result_type,
                               int index,
                               struct pipe_resource *resource,
                               unsigned offset)
{
   (void)pctx;
   (void)q;
   (void)flags;
   (void)result_type;
   (void)index;
   (void)resource;
   (void)offset;
}

static void
mock_flush(struct pipe_context *pctx,
           struct pipe_fence_handle **fence,
           unsigned flags)
{
   (void)pctx;
   (void)fence;
   (void)flags;
}

static void
mock_destroy(struct pipe_context *pctx)
{
   MockContext *mc = mock_ctx(pctx);
   if (mc->base.stream_uploader)
      u_upload_destroy(mc->base.stream_uploader);
   EXPECT_EQ(mc->open_maps.load(), 0);
   EXPECT_EQ(mc->once_open_maps.load(), 0);
   slab_destroy_child(&mc->transfer_pool);
   FREE(mc);
}

struct PipeResPtr {
   struct pipe_resource *ptr = nullptr;
   explicit PipeResPtr(struct pipe_resource *p = nullptr) : ptr(p) {}
   ~PipeResPtr() { pipe_resource_reference(&ptr, NULL); }
   PipeResPtr(const PipeResPtr &) = delete;
   PipeResPtr &operator=(const PipeResPtr &) = delete;
   operator struct pipe_resource *() const { return ptr; }
};

class ThreadedUmaShadowTest : public ::testing::Test {
protected:
   MockScreen *ms = nullptr;
   MockContext *mc = nullptr;
   struct slab_parent_pool transfer_pool {};
   struct pipe_context *pctx = nullptr;
   struct threaded_context *tc = nullptr;

   void SetUp() override
   {
      slab_create_parent(&transfer_pool, sizeof(struct threaded_transfer), 16);

      ms = CALLOC_STRUCT(MockScreen);
      ASSERT_NE(ms, nullptr);
      struct pipe_caps *caps = const_cast<struct pipe_caps *>(&ms->base.caps);
      caps->prefer_real_buffer_in_constbuf0 = true;
      caps->min_map_buffer_alignment = 64;
      caps->constant_buffer_offset_alignment = 64;
      ms->base.resource_create = mock_resource_create;
      ms->base.resource_destroy = mock_resource_destroy;

      mc = CALLOC_STRUCT(MockContext);
      ASSERT_NE(mc, nullptr);
      slab_create_child(&mc->transfer_pool, &transfer_pool);
      mc->base.screen = &ms->base;
      mc->base.destroy = mock_destroy;
      mc->base.flush = mock_flush;
      mc->base.buffer_map = mock_buffer_map;
      mc->base.buffer_unmap = mock_buffer_unmap;
      mc->base.transfer_flush_region = mock_transfer_flush_region;
      mc->base.resource_release = u_default_resource_release;
      mc->base.buffer_subdata = mock_buffer_subdata;
      mc->base.clear_buffer = mock_clear_buffer;
      mc->base.resource_copy_region = mock_resource_copy_region;
      mc->base.blit = mock_blit;
      mc->base.set_shader_buffers = mock_set_shader_buffers;
      mc->base.set_shader_images = mock_set_shader_images;
      mc->base.create_stream_output_target = mock_create_so_target;
      mc->base.set_stream_output_targets = mock_set_so_targets;
      mc->base.stream_output_target_destroy = mock_destroy_so_target;
      mc->base.create_texture_handle = mock_create_texture_handle;
      mc->base.delete_texture_handle = mock_delete_texture_handle;
      mc->base.create_image_handle = mock_create_image_handle;
      mc->base.delete_image_handle = mock_delete_image_handle;
      mc->base.get_query_result_resource = mock_get_query_result_resource;
      mc->base.stream_uploader = u_upload_create_default(&mc->base);
      mc->base.const_uploader = mc->base.stream_uploader;

      struct threaded_context_options opts = {};
      opts.is_resource_busy = mock_is_resource_busy;
      opts.uma_shadow_max_size = 4096;
      opts.uma_shadow_discard_range_max_copy = 128;

      struct pipe_context *raw_ctx = &mc->base;
      /* threaded_context_create() takes ownership of raw_ctx and destroys it
       * even on failure.
       */
      pctx = threaded_context_create(raw_ctx, &transfer_pool,
                                     mock_replace_buffer_storage, &opts, &tc);
      if (!pctx) {
         mc = nullptr;
         FAIL() << "threaded_context_create failed";
      }
      if (!tc)
         GTEST_SKIP() << "threaded_context disabled (e.g. GALLIUM_THREAD=0)";
   }

   void TearDown() override
   {
      if (pctx)
         pctx->destroy(pctx);
      else if (mc)
         mock_destroy(&mc->base);
      if (ms) {
         EXPECT_EQ(ms->buffers_created.load(), ms->buffers_destroyed.load());
         FREE(ms);
      }
      slab_destroy_parent(&transfer_pool);
   }

   struct pipe_resource *createBuffer(unsigned size, unsigned bind = PIPE_BIND_VERTEX_BUFFER,
                                      unsigned flags = 0)
   {
      struct pipe_resource templ = {};
      templ.target = PIPE_BUFFER;
      templ.format = PIPE_FORMAT_R8_UNORM;
      templ.width0 = size;
      templ.height0 = 1;
      templ.depth0 = 1;
      templ.array_size = 1;
      templ.usage = PIPE_USAGE_DYNAMIC;
      templ.bind = bind;
      templ.flags = flags;
      return ms->base.resource_create(&ms->base, &templ);
   }

   void initPattern(struct pipe_resource *buf, unsigned size, uint8_t seed = 0x10)
   {
      struct pipe_box box;
      u_box_1d(0, size, &box);
      struct pipe_transfer *trans = nullptr;
      uint8_t *ptr = static_cast<uint8_t *>(
         pctx->buffer_map(pctx, buf, 0, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE,
                          &box, &trans));
      ASSERT_NE(ptr, nullptr);
      for (unsigned i = 0; i < size; ++i)
         ptr[i] = static_cast<uint8_t>((seed + i) & 0xff);
      pctx->buffer_unmap(pctx, trans);
      threaded_context_unwrap_sync(pctx);
   }
};

TEST_F(ThreadedUmaShadowTest, WriteOnlyPreservesUntouchedBytes)
{
   constexpr unsigned kSize = 256;
   PipeResPtr buf(createBuffer(kSize));
   ASSERT_NE(buf.ptr, nullptr);
   initPattern(buf, kSize, 0x20);

   MockResource *orig = mock_res(threaded_resource(buf)->latest);
   orig->read_busy = true;
   mc->sync_write_maps.store(0);
   mc->once_copy_maps.store(0);
   mc->replace_calls.store(0);

   struct pipe_box box;
   u_box_1d(0, kSize, &box);
   struct pipe_transfer *trans = nullptr;
   uint8_t *ptr = static_cast<uint8_t *>(
      pctx->buffer_map(pctx, buf, 0, PIPE_MAP_WRITE, &box, &trans));
   ASSERT_NE(ptr, nullptr);
   /* Overwrite only the first 64 bytes; [64..256) must remain intact. */
   memset(ptr, 0xaa, 64);
   pctx->buffer_unmap(pctx, trans);

   EXPECT_NE(threaded_resource(buf)->latest, &orig->base.b);
   EXPECT_EQ(mc->sync_write_maps.load(), 0);
   EXPECT_EQ(mc->once_copy_maps.load(), 2);
   EXPECT_EQ(mc->once_open_maps.load(), 0);

   /* Old backing buffer was not mutated in-place while GPU-read-busy. */
   for (unsigned i = 0; i < 64; ++i)
      EXPECT_EQ(orig->data[i], static_cast<uint8_t>((0x20 + i) & 0xff));

   threaded_context_unwrap_sync(pctx);
   EXPECT_EQ(mc->open_maps.load(), 0);
   EXPECT_EQ(mc->replace_calls.load(), 1);
   MockResource *dst = mock_res(buf);
   for (unsigned i = 0; i < 64; ++i)
      EXPECT_EQ(dst->data[i], 0xaa);
   for (unsigned i = 64; i < kSize; ++i)
      EXPECT_EQ(dst->data[i], static_cast<uint8_t>((0x20 + i) & 0xff));
}

TEST_F(ThreadedUmaShadowTest, DiscardRangeCopiesPrefixAndSuffixAndHonorsCap)
{
   constexpr unsigned kSize = 256;
   PipeResPtr buf(createBuffer(kSize));
   ASSERT_NE(buf.ptr, nullptr);
   initPattern(buf, kSize, 0x30);

   /* Untouched bytes = 64 (prefix) + 64 (suffix) = 128 == max_copy: must shadow. */
   mock_res(threaded_resource(buf)->latest)->read_busy = true;
   mc->replace_calls.store(0);
   mc->once_copy_maps.store(0);

   struct pipe_box box;
   u_box_1d(64, 128, &box);
   struct pipe_transfer *trans = nullptr;
   uint8_t *ptr = static_cast<uint8_t *>(
      pctx->buffer_map(pctx, buf, 0, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE,
                       &box, &trans));
   ASSERT_NE(ptr, nullptr);
   memset(ptr, 0x55, 128);
   pctx->buffer_unmap(pctx, trans);
   threaded_context_unwrap_sync(pctx);

   EXPECT_EQ(mc->replace_calls.load(), 1);
   EXPECT_EQ(mc->once_copy_maps.load(), 2);
   EXPECT_EQ(mc->open_maps.load(), 0);

   MockResource *dst = mock_res(buf);
   for (unsigned i = 0; i < 64; ++i)
      EXPECT_EQ(dst->data[i], static_cast<uint8_t>((0x30 + i) & 0xff));
   for (unsigned i = 64; i < 192; ++i)
      EXPECT_EQ(dst->data[i], 0x55);
   for (unsigned i = 192; i < kSize; ++i)
      EXPECT_EQ(dst->data[i], static_cast<uint8_t>((0x30 + i) & 0xff));

   /* Untouched bytes = 256 - 64 = 192 > max_copy (128): must decline shadowing. */
   mock_res(threaded_resource(buf)->latest)->read_busy = true;
   mc->replace_calls.store(0);
   u_box_1d(0, 64, &box);
   ptr = static_cast<uint8_t *>(
      pctx->buffer_map(pctx, buf, 0, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE,
                       &box, &trans));
   ASSERT_NE(ptr, nullptr);
   memset(ptr, 0x77, 64);
   pctx->buffer_unmap(pctx, trans);
   threaded_context_unwrap_sync(pctx);

   EXPECT_EQ(mc->replace_calls.load(), 0);
   EXPECT_EQ(mc->once_open_maps.load(), 0);
   for (unsigned i = 0; i < 64; ++i)
      EXPECT_EQ(dst->data[i], 0x77);
   for (unsigned i = 64; i < 192; ++i)
      EXPECT_EQ(dst->data[i], 0x55);
   for (unsigned i = 192; i < kSize; ++i)
      EXPECT_EQ(dst->data[i], static_cast<uint8_t>((0x30 + i) & 0xff));
}

TEST_F(ThreadedUmaShadowTest, IdleBufferMapsDirectlyWithoutShadow)
{
   constexpr unsigned kSize = 256;
   PipeResPtr buf(createBuffer(kSize));
   ASSERT_NE(buf.ptr, nullptr);
   initPattern(buf, kSize, 0x11);

   mc->replace_calls.store(0);
   struct pipe_box box;
   u_box_1d(0, kSize, &box);
   struct pipe_transfer *trans = nullptr;
   uint8_t *ptr = static_cast<uint8_t *>(
      pctx->buffer_map(pctx, buf, 0, PIPE_MAP_WRITE, &box, &trans));
   ASSERT_NE(ptr, nullptr);
   ptr[0] = 0xfe;
   pctx->buffer_unmap(pctx, trans);
   threaded_context_unwrap_sync(pctx);

   EXPECT_EQ(mc->replace_calls.load(), 0);
   EXPECT_EQ(mock_res(buf)->data[0], 0xfe);
}

TEST_F(ThreadedUmaShadowTest, DeclinesWhenGpuWriteBusy)
{
   constexpr unsigned kSize = 256;
   PipeResPtr buf(createBuffer(kSize));
   ASSERT_NE(buf.ptr, nullptr);
   initPattern(buf, kSize, 0x40);

   mock_res(threaded_resource(buf)->latest)->write_busy = true;
   mc->replace_calls.store(0);
   mc->sync_write_maps.store(0);

   struct pipe_box box;
   u_box_1d(0, kSize, &box);
   struct pipe_transfer *trans = nullptr;
   uint8_t *ptr = static_cast<uint8_t *>(
      pctx->buffer_map(pctx, buf, 0, PIPE_MAP_WRITE, &box, &trans));
   ASSERT_NE(ptr, nullptr);
   ptr[0] = 0xcd;
   pctx->buffer_unmap(pctx, trans);
   threaded_context_unwrap_sync(pctx);

   EXPECT_EQ(mc->replace_calls.load(), 0);
   EXPECT_EQ(mc->sync_write_maps.load(), 1);
   EXPECT_EQ(mc->open_maps.load(), 0);
}

TEST_F(ThreadedUmaShadowTest, DeclinesAfterGpuWriteAndBindlessOps)
{
   auto checkDisabled = [&](auto &&triggerOp) {
      PipeResPtr buf(createBuffer(256));
      ASSERT_NE(buf.ptr, nullptr);
      initPattern(buf, 256, 0x50);
      ASSERT_TRUE(threaded_resource(buf)->allow_uma_shadow);

      triggerOp(buf.ptr);
      EXPECT_FALSE(threaded_resource(buf)->allow_uma_shadow);

      mock_res(threaded_resource(buf)->latest)->read_busy = true;
      mc->replace_calls.store(0);
      struct pipe_box box;
      u_box_1d(0, 256, &box);
      struct pipe_transfer *trans = nullptr;
      void *ptr = pctx->buffer_map(pctx, buf, 0, PIPE_MAP_WRITE, &box, &trans);
      ASSERT_NE(ptr, nullptr);
      pctx->buffer_unmap(pctx, trans);
      threaded_context_unwrap_sync(pctx);

      EXPECT_EQ(mc->replace_calls.load(), 0);
      EXPECT_EQ(mc->open_maps.load(), 0);
   };

   /* 1. Writable SSBO */
   checkDisabled([&](struct pipe_resource *buf) {
      struct pipe_shader_buffer sb = {};
      sb.buffer = buf;
      sb.buffer_offset = 0;
      sb.buffer_size = 256;
      pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 1u);
      pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, NULL, 0u);
      threaded_context_unwrap_sync(pctx);
   });

   /* 2. Writable shader image */
   checkDisabled([&](struct pipe_resource *buf) {
      struct pipe_image_view img = {};
      img.resource = buf;
      img.format = PIPE_FORMAT_R32_UINT;
      img.access = PIPE_IMAGE_ACCESS_WRITE;
      img.u.buf.offset = 0;
      img.u.buf.size = 256;
      pctx->set_shader_images(pctx, MESA_SHADER_COMPUTE, 0, 1, 0, &img);
      pctx->set_shader_images(pctx, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);
      threaded_context_unwrap_sync(pctx);
   });

   /* 3. Stream output target */
   checkDisabled([&](struct pipe_resource *buf) {
      struct pipe_stream_output_target *so =
         pctx->create_stream_output_target(pctx, buf, 0, 256);
      ASSERT_NE(so, nullptr);
      unsigned offset = 0;
      pctx->set_stream_output_targets(pctx, 1, &so, &offset, MESA_PRIM_POINTS);
      pctx->set_stream_output_targets(pctx, 0, NULL, NULL, MESA_PRIM_POINTS);
      pipe_so_target_reference(&so, NULL);
      threaded_context_unwrap_sync(pctx);
   });

   /* 4. clear_buffer */
   checkDisabled([&](struct pipe_resource *buf) {
      uint32_t zero = 0;
      pctx->clear_buffer(pctx, buf, 0, 256, &zero, sizeof(zero));
      threaded_context_unwrap_sync(pctx);
   });

   /* 5. resource_copy_region dst */
   checkDisabled([&](struct pipe_resource *buf) {
      PipeResPtr src(createBuffer(256));
      ASSERT_NE(src.ptr, nullptr);
      struct pipe_box src_box;
      u_box_1d(0, 256, &src_box);
      pctx->resource_copy_region(pctx, buf, 0, 0, 0, 0, src, 0, &src_box);
      threaded_context_unwrap_sync(pctx);
   });

   /* 6. blit buffer dst (tc_blit_enqueue) */
   checkDisabled([&](struct pipe_resource *buf) {
      PipeResPtr src(createBuffer(256));
      ASSERT_NE(src.ptr, nullptr);
      struct pipe_blit_info info = {};
      info.src.resource = src;
      info.src.format = PIPE_FORMAT_R8_UNORM;
      u_box_1d(0, 256, &info.src.box);
      info.dst.resource = buf;
      info.dst.format = PIPE_FORMAT_R8_UNORM;
      u_box_1d(0, 256, &info.dst.box);
      info.mask = PIPE_MASK_RGBA;
      pctx->blit(pctx, &info);
      threaded_context_unwrap_sync(pctx);
   });

   /* 7. Bindless texture handle */
   checkDisabled([&](struct pipe_resource *buf) {
      struct pipe_sampler_view view = {};
      view.texture = buf;
      uint64_t h = pctx->create_texture_handle(pctx, &view, NULL);
      pctx->delete_texture_handle(pctx, h);
      threaded_context_unwrap_sync(pctx);
   });

   /* 8. Bindless image handle (even read-only) */
   checkDisabled([&](struct pipe_resource *buf) {
      struct pipe_image_view img = {};
      img.resource = buf;
      img.format = PIPE_FORMAT_R32_UINT;
      img.access = PIPE_IMAGE_ACCESS_READ;
      img.u.buf.offset = 0;
      img.u.buf.size = 256;
      uint64_t h = pctx->create_image_handle(pctx, &img);
      pctx->delete_image_handle(pctx, h);
      threaded_context_unwrap_sync(pctx);
   });

   /* 9. Query buffer object (get_query_result_resource) */
   checkDisabled([&](struct pipe_resource *buf) {
      pctx->get_query_result_resource(pctx, NULL, PIPE_QUERY_WAIT,
                                      PIPE_QUERY_TYPE_U64, 0, buf, 0);
      threaded_context_unwrap_sync(pctx);
   });
}

TEST_F(ThreadedUmaShadowTest, DeclinesIneligibleResourcesAndMapFlags)
{
   /* Persistent, coherent, fixed-address, global, oversized buffers must not shadow. */
   struct Case {
      unsigned size;
      unsigned bind;
      unsigned flags;
      bool shared;
      bool user_ptr;
   };
   const Case cases[] = {
      {256, PIPE_BIND_VERTEX_BUFFER, PIPE_RESOURCE_FLAG_MAP_PERSISTENT, false, false},
      {256, PIPE_BIND_VERTEX_BUFFER, PIPE_RESOURCE_FLAG_MAP_COHERENT, false, false},
      {256, PIPE_BIND_VERTEX_BUFFER, PIPE_RESOURCE_FLAG_FIXED_ADDRESS, false, false},
      {256, PIPE_BIND_GLOBAL, 0, false, false},
      {256, PIPE_BIND_VERTEX_BUFFER, 0, true, false},
      {256, PIPE_BIND_VERTEX_BUFFER, 0, false, true},
      {8192, PIPE_BIND_VERTEX_BUFFER, 0, false, false}, /* > uma_shadow_max_size (4096) */
   };

   for (const Case &c : cases) {
      PipeResPtr buf(createBuffer(c.size, c.bind, c.flags));
      ASSERT_NE(buf.ptr, nullptr);
      threaded_resource(buf)->is_shared = c.shared;
      threaded_resource(buf)->is_user_ptr = c.user_ptr;
      initPattern(buf, c.size, 0x60);

      mock_res(threaded_resource(buf)->latest)->read_busy = true;
      mc->replace_calls.store(0);
      struct pipe_box box;
      u_box_1d(0, c.size, &box);
      struct pipe_transfer *trans = nullptr;
      void *ptr = pctx->buffer_map(pctx, buf, 0, PIPE_MAP_WRITE, &box, &trans);
      ASSERT_NE(ptr, nullptr);
      pctx->buffer_unmap(pctx, trans);
      threaded_context_unwrap_sync(pctx);

      EXPECT_EQ(mc->replace_calls.load(), 0);
      EXPECT_EQ(mc->open_maps.load(), 0);
   }

   /* Map flags that forbid shadowing (READ, PERSISTENT, COHERENT, DONTBLOCK, DIRECTLY, THREAD_SAFE). */
   const unsigned map_flags[] = {
      PIPE_MAP_WRITE | PIPE_MAP_READ,
      PIPE_MAP_WRITE | PIPE_MAP_PERSISTENT,
      PIPE_MAP_WRITE | PIPE_MAP_COHERENT,
      PIPE_MAP_WRITE | PIPE_MAP_DONTBLOCK,
      PIPE_MAP_WRITE | PIPE_MAP_DIRECTLY,
      PIPE_MAP_WRITE | PIPE_MAP_THREAD_SAFE | PIPE_MAP_UNSYNCHRONIZED,
   };

   for (unsigned mf : map_flags) {
      PipeResPtr buf(createBuffer(256));
      ASSERT_NE(buf.ptr, nullptr);
      initPattern(buf, 256, 0x70);

      mock_res(threaded_resource(buf)->latest)->read_busy = true;
      mc->replace_calls.store(0);
      struct pipe_box box;
      u_box_1d(0, 256, &box);
      struct pipe_transfer *trans = nullptr;
      void *ptr = pctx->buffer_map(pctx, buf, 0, mf, &box, &trans);
      ASSERT_NE(ptr, nullptr);
      pctx->buffer_unmap(pctx, trans);
      threaded_context_unwrap_sync(pctx);

      EXPECT_EQ(mc->replace_calls.load(), 0);
      EXPECT_EQ(mc->open_maps.load(), 0);
   }
}

} // namespace
