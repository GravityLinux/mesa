/* SPDX-License-Identifier: MIT
 * Compare binding-only updates with complete preparation at fixed addresses.
 * The reference rebuilds all raster state; both arms emit real launch/VDM bytes.
 */
#include "agx_apple9.h"
#include "agx_device.h"

#define CHECK(c) do { if (!(c)) { \
   fprintf(stderr, "%u: %s\n", __LINE__, #c); abort(); \
} } while (0)

struct arena {
   uint8_t bytes[16384];
   uint64_t gpu;
   unsigned used, calls, fail_at;
};

static struct agx_ptr
allocate(void *data, size_t size, size_t alignment)
{
   struct arena *a = data;
   if (++a->calls == a->fail_at)
      return (struct agx_ptr){0};
   unsigned off = ALIGN_POT(a->used, alignment);
   CHECK(off + size <= sizeof(a->bytes));
   a->used = off + size;
   return (struct agx_ptr){.cpu = a->bytes + off, .gpu = a->gpu + off};
}

static void
compare(const struct agx_apple9_render_pipeline *pipeline,
        const struct agx_apple9_uniform_draw draw[2],
        const struct arena usc[2], const struct arena context[2])
{
   CHECK(!memcmp(&draw[0], &draw[1], sizeof(draw[0])));
   CHECK(usc[0].used == usc[1].used && usc[0].calls == usc[1].calls);
   CHECK(context[0].used == context[1].used &&
         context[0].calls == context[1].calls);
   CHECK(!memcmp(usc[0].bytes, usc[1].bytes, sizeof(usc[0].bytes)));
   CHECK(!memcmp(context[0].bytes, context[1].bytes, sizeof(context[0].bytes)));
   uint8_t commands[2][256] = {0};
   for (unsigned i = 0; i < 2; ++i) {
      struct agx_apple9_render_pipeline p = *pipeline;
      p.ppp = draw[i].ppp;
      p.ppp_viewport_offset = draw[i].ppp_viewport_offset;
      p.ppp_viewport_words = draw[i].ppp_viewport_words;
      p.vertex_launch = draw[i].launch[0] / 64;
      p.pipeline_word = 0x01000000;
      CHECK(agx_apple9_emit_direct_draw(commands[i], &p, 3, 1, 0) -
               commands[i] == agx_apple9_direct_draw_size(&p));
   }
   CHECK(!memcmp(commands[0], commands[1], sizeof(commands[0])));
}

static void
check_draw_opcode(void)
{
   const uint8_t binary[] = {0};
   struct agx_apple9_render_stage stage = {.binary = binary};
   struct agx_apple9_render_pipeline pipeline = {
      .vertex = &stage, .fragment = &stage,
      .ppp = 0x1000, .primitive = AGX_PRIMITIVE_TRIANGLES,
      .pipeline_word = 0x01000000,
      .index_buffer = UINT64_C(0x10000010000), .index_extent = 24,
   };
   const struct {
      unsigned index_size;
      unsigned direct_shift, indirect_shift;
      uint32_t direct, indirect;
   } cases[] = {
      {0, 20, 16, 0x61c40000, 0x64040000},
      {1, 32, 28, 0x61f00000, 0x64300000},
      {2, 32, 28, 0x61f20000, 0x64320000},
      {4, 32, 28, 0x61f40000, 0x64340000},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      pipeline.index_size = cases[i].index_size;
      for (unsigned m5 = 0; m5 < 2; ++m5) {
         pipeline.g17g = m5;
         unsigned extra = m5 && !pipeline.index_size ? sizeof(uint32_t) : 0;
         uint32_t common = (AGX_PRIMITIVE_TRIANGLES << 8) |
                           (extra ? BITFIELD_BIT(27) : 0);
         uint8_t commands[256];
         uint8_t *end = agx_apple9_emit_direct_draw(commands, &pipeline, 3, 1, 0);
         uint32_t opcode, tail;
         memcpy(&opcode, end - cases[i].direct_shift - extra, sizeof(opcode));
         CHECK(opcode == (cases[i].direct | common));
         CHECK(end - commands == agx_apple9_direct_draw_size(&pipeline));
         if (extra || pipeline.index_size) {
            memcpy(&tail, end - 2 * sizeof(tail), sizeof(tail));
            CHECK(tail == !!pipeline.index_size);
         }
         memcpy(&tail, end - sizeof(tail), sizeof(tail));
         CHECK(tail == 0xc0000000);
         uint32_t first_update;
         memcpy(&first_update, commands + 7 * sizeof(uint32_t), sizeof(first_update));
         CHECK(first_update == 0x500);
         uint32_t last_update;
         memcpy(&last_update, commands + (m5 ? 27 : 23) * sizeof(uint32_t),
                sizeof(last_update));
         CHECK(last_update == (m5 ? 0x300 : 0x200));
         if (m5) {
            static const uint32_t chain[][2] = {
               {0x00, 0x700}, {0x40, 0x600}, {0x14, 0x500}, {0x5c, 0x700},
               {0x70, 0x500}, {0x8c, 0xa00}, {0xc0, 0x300}, {0xa0, 0x200},
               {0xac, 0x500}, {0x2c, 0x300},
            };
            for (unsigned c = 0; c < ARRAY_SIZE(chain); ++c) {
               uint32_t entry[2];
               memcpy(entry, commands + (8 + 2 * c) * sizeof(uint32_t), sizeof(entry));
               CHECK(entry[0] == pipeline.ppp + chain[c][0]);
               CHECK(entry[1] == chain[c][1]);
            }
            uint32_t final_block;
            memcpy(&final_block, commands + 28 * sizeof(uint32_t), sizeof(final_block));
            CHECK(final_block == pipeline.ppp + 0xf0);
         }
         end = agx_apple9_emit_indirect_draw(commands, &pipeline, 0x8000);
         memcpy(&opcode, end - cases[i].indirect_shift - extra, sizeof(opcode));
         CHECK(opcode == (cases[i].indirect | common));
         if (extra || pipeline.index_size) {
            memcpy(&tail, end - 2 * sizeof(tail), sizeof(tail));
            CHECK(tail == !!pipeline.index_size);
         }
         memcpy(&tail, end - sizeof(tail), sizeof(tail));
         CHECK(tail == 0xc0000000);
         memcpy(&first_update, commands + 7 * sizeof(uint32_t), sizeof(first_update));
         CHECK(first_update == 0x500);

         uint32_t pipeline_word;
         memcpy(&pipeline_word, commands + 8, sizeof(pipeline_word));
         CHECK(pipeline_word == pipeline.pipeline_word);

         uint8_t ppp[AGX_APPLE9_PPP_STATIC_SIZE];
         uint32_t fragment_header;
         agx_apple9_build_ppp_static(&pipeline, ppp);
         memcpy(&fragment_header, ppp + 0x40, sizeof(fragment_header));
         CHECK(fragment_header == BITFIELD_BIT(m5 ? 24 : 23));
         uint32_t output_header, depth_header, raster_header;
         memcpy(&output_header, ppp + 0x5c, sizeof(output_header));
         memcpy(&depth_header, ppp + 0x70, sizeof(depth_header));
         memcpy(&raster_header, ppp + 0x8c, sizeof(raster_header));
         CHECK(output_header == (m5 ? 0x0c280000 : 0x0c0a0000));
         CHECK(depth_header == (m5 ? 0x020000e0 : 0x010000b4));
         CHECK(raster_header == (m5 ? 0x02000062 : 0x02000048));
         uint32_t counts_header, fixed[6], tile[5];
         memcpy(&counts_header, ppp, sizeof(counts_header));
         CHECK(counts_header == (m5 ? 0x10100000 : 0x10040000));
         memcpy(fixed, ppp + 0x14, sizeof(fixed));
         memcpy(tile, ppp + 0x2c, sizeof(tile));
         if (m5) {
            CHECK(!memcmp(fixed, agx_apple9_g17g_fixed_state, sizeof(fixed)));
            /* Per-draw scissor/dbias GPU pointers at +0x30..+0x3c are zero in
             * the static template and populated in prepare_draw_alloc. */
            CHECK(tile[0] == 0x300 && !tile[1] && !tile[2] && !tile[3] &&
                  !tile[4]);
            CHECK(!ppp[0x10] && !ppp[0x11] && !ppp[0x12] && !ppp[0x13]);
         } else {
            for (unsigned b = 0x14; b < 0x40; ++b)
               CHECK(!ppp[b]);
         }
         uint32_t clamp_header, cull_header;
         memcpy(&clamp_header, ppp + 0xa0, sizeof(clamp_header));
         memcpy(&cull_header, ppp + 0xac, sizeof(cull_header));
         CHECK(clamp_header == (m5 ? 0x00840002 : 0x00410000));
         CHECK(cull_header == (m5 ? BITFIELD_BIT(23) : BITFIELD_BIT(21)));

         uint32_t routing;
         stage.writes_layer_viewport = true;
         agx_apple9_build_ppp_static(&pipeline, ppp);
         memcpy(&routing, ppp + 0x60, sizeof(routing));
         CHECK((routing & (3u << 19)) == ((m5 ? 1u : 3u) << 19));

         stage.writes_layer = true;
         agx_apple9_build_ppp_static(&pipeline, ppp);
         memcpy(&routing, ppp + 0x60, sizeof(routing));
         CHECK((routing & (3u << 19)) == (3u << 19));

         agx_apple9_emit_direct_draw(commands, &pipeline, 3, 1, 0);
         memcpy(&pipeline_word, commands + 8, sizeof(pipeline_word));
         CHECK(pipeline_word == (pipeline.pipeline_word | (m5 << 6)));
         stage.writes_layer = false;
         stage.writes_layer_viewport = false;
      }
   }
}

static void
test_g17g_stream_prefix(void)
{
   uint8_t state[AGX_APPLE9_G17G_PREFIX_STATE_SIZE];
   uint32_t words[8];
   uint8_t *end =
      agx_apple9_emit_g17g_stream_prefix((uint8_t *)words, state, 0x58000);
   CHECK(end - (uint8_t *)words == AGX_APPLE9_G17G_PREFIX_BYTES);
   static const uint32_t expected[] = {
      0x600, 0x58000, 0x2100, 0x58018, 0x2100, 0x5809c,
   };
   CHECK(!memcmp(words, expected, sizeof(expected)));
   uint32_t first[7], header_b;
   memcpy(first, state, sizeof(first));
   CHECK(!memcmp(first, agx_apple9_g17g_fixed_state,
                 sizeof(agx_apple9_g17g_fixed_state)));
   CHECK(first[6] == 0x13d03762);
   memcpy(&header_b, state + 0x9c, sizeof(header_b));
   CHECK(header_b == 0x13d03760);
   for (unsigned b = 0x1c; b < 0x9c; ++b)
      CHECK(!state[b]);
   for (unsigned b = 0xa0; b < sizeof(state); ++b)
      CHECK(!state[b]);
}

int
main(void)
{
   CHECK(agx_apple9_viewport_translate_y(0, 1020, true) == 510 + 1.0f / 256);
   CHECK(agx_apple9_viewport_translate_y(1020, -1020, true) == 510 + 1.0f / 256);
   CHECK(agx_apple9_viewport_translate_y(3.5f, 16, false) == 11.5f);
   check_draw_opcode();
   test_g17g_stream_prefix();
   struct agx_device *dev = calloc(1, sizeof(*dev));
   CHECK(dev);
   dev->shader_base = 1ull << 40;
   simple_mtx_init(&dev->apple9_entry_lock, mtx_plain);
   list_inithead(&dev->apple9_entry_lru);
   struct agx_va va = {.addr = dev->shader_base + 0x10000};
   struct agx_bo bo = {.va = &va};
   agx_shader_body_init_bo(&bo);
   bo.apple9_body.entry_offset = 0x400;
   list_add(&bo.apple9_body.entry_link, &dev->apple9_entry_lru);
   uint8_t code[128] = {0};
   unsigned cases = 0, failures = 0;
   for (unsigned g17g = 0; g17g < 2; ++g17g) {
      dev->chip = g17g ? AGX_CHIP_G17G : AGX_CHIP_G16G;
      for (unsigned owned = 0; owned < 2; ++owned) {
      for (unsigned samples = 1; samples <= 4; samples *= 2) {
         for (unsigned viewports = 1; viewports <= 16; viewports *= 2) {
            for (unsigned state = 0; state < 8; ++state) {
               struct agx_apple9_render_stage vs = {
                  .bo = &bo, .binary = code, .binary_size = sizeof(code),
                  .publication_count_valid = true, .publication_count = 32,
                  .position_components = 4, .varying_components = 4,
                  .program_id = 1, .resource_count = 1,
               };
               struct agx_apple9_render_stage fs = vs;
               fs.program_id = 2;
               fs.position_components = 0;
               fs.render_targets = state & 1 ? 2 : 1;
               if (owned) {
                  fs.coefficients[0] = 0x60000;
                  fs.coefficients[1] = 0x602c0;
                  fs.coefficients[2] = 0x60580;
                  fs.coefficient_count = 4;
               }
               struct agx_apple9_render_pipeline pipeline;
               CHECK(agx_apple9_link_render_pipeline(&pipeline, &vs, &fs));
               pipeline.g17g = g17g;
               pipeline.samples = samples;
               pipeline.primitive = state & 2 ? AGX_PRIMITIVE_TRIANGLE_FAN
                                              : AGX_PRIMITIVE_TRIANGLES;
               pipeline.color_formats[0] = AGX_CHANNELS_R8G8B8A8;
               pipeline.color_formats[1] = AGX_CHANNELS_R16G16B16A16;
               struct arena usc[2] = {{.gpu = dev->shader_base + 0x20000}};
               struct arena context[2] = {
                  {.gpu = AGX_APPLE9_RENDER_CONTEXT_BASE + 0x10000}};
               struct agx_apple9_uniform_draw draw[2] = {0};
               draw[0].vertex_table = 0x40000;
               draw[0].fragment_table = 0x50000;
               draw[0].texture_table[0] = 0x70000;
               draw[0].texture_table[1] = 0x80000;
               draw[0].sampler_table[0] = 0x90000;
               draw[0].sampler_table[1] = 0xa0000;
               draw[0].flatshade_first = state & 4;
               draw[0].object_type = AGX_OBJECT_TYPE_TRIANGLE;
               draw[0].reads_tile = state & 1;
               draw[0].uses_discard = state & 2;
               draw[0].writes_depth = state & 4;
               draw[0].pixel_interlock = state & 1;
               draw[0].disable_tri_merging = state & 4;
               draw[0].depth_control = 0x100 | ((state & 1) ? (1u << 17) : 0);
               draw[0].depth_face[0] = 0x20000;
               draw[0].depth_face[1] = 0x30000;
               draw[0].stencil[0] = 0x100001;
               draw[0].stencil[1] = 0x200002;
               draw[0].raster_control = 0x10000;
               draw[0].occlusion_index = 3;
               draw[0].visibility_mode = 1;
               draw[0].scissor_index = 5;
               draw[0].depth_bias_index = 7;
               draw[0].scissor_min[0] = 17;
               draw[0].scissor_min[1] = 31;
               draw[0].scissor_max[0] = 100;
               draw[0].scissor_max[1] = 200;
               draw[0].viewport_count = viewports;
               for (unsigned v = 0; v < viewports; ++v) {
                  struct agx_scissor_packed sc;
                  agx_pack_scissor(&sc, v, 100 + v, v, 200 + v, 0.0f, 1.0f);
                  memcpy(draw[0].scissors[v], &sc, sizeof(sc));
               }
               struct agx_depth_bias_packed db;
               agx_pack_depth_bias(&db, 1.0f, 2.0f, 0.5f);
               memcpy(draw[0].depth_bias, &db, sizeof(db));
               for (unsigned i = 0; i < 3; ++i) {
                  draw[0].viewport_translate[i] = 0.5f + i;
                  draw[0].viewport_scale[i] = 2.5f + i;
               }
               for (unsigned v = 1; v < viewports; ++v)
                  for (unsigned i = 0; i < 6; ++i)
                     draw[0].viewports[v - 1][i] = v + i * 0.25f;
               CHECK(agx_apple9_prepare_draw_alloc(dev, &usc[0], allocate,
                  &context[0], allocate, &pipeline, &draw[0], NULL));
               if (g17g) {
                  uint32_t db_hi, db_lo, sc_hi, sc_lo;
                  memcpy(&db_hi, draw[0].ppp_record + 0x30, sizeof(db_hi));
                  memcpy(&db_lo, draw[0].ppp_record + 0x34, sizeof(db_lo));
                  memcpy(&sc_hi, draw[0].ppp_record + 0x38, sizeof(sc_hi));
                  memcpy(&sc_lo, draw[0].ppp_record + 0x3c, sizeof(sc_lo));
                  CHECK((((uint64_t)(db_hi >> 16) << 32) | db_lo) ==
                        draw[0].depth_bias_gpu);
                  CHECK((((uint64_t)(sc_hi >> 16) << 32) | sc_lo) ==
                        draw[0].scissor_gpu);
                  CHECK(draw[0].scissor_gpu != 0);
                  CHECK((draw[0].depth_bias_gpu != 0) == !!(state & 1));
               }
               usc[1] = usc[0]; context[1] = context[0]; draw[1] = draw[0];
               /* Repeated VS-only, FS-only, both and no-op updates, followed
                * by a full raster update, exercise predecessor ownership.
                */
               for (unsigned step = 0; step < 8; ++step) {
                  struct agx_apple9_uniform_draw previous = draw[0];
                  unsigned mask = step % 4;
                  uint64_t tables[] = {previous.vertex_table + ((mask & 1) ? 64 : 0),
                     previous.fragment_table + ((mask & 2) ? 64 : 0)};
                  unsigned usc_used = usc[0].used, ctx_used = context[0].used;
                  uint8_t old_usc[16384], old_ctx[16384];
                  memcpy(old_usc, usc[0].bytes, usc_used);
                  memcpy(old_ctx, context[0].bytes, ctx_used);
                  draw[0].vertex_table = tables[0];
                  draw[0].fragment_table = tables[1];
                  CHECK(agx_apple9_prepare_draw_alloc(dev, &usc[0], allocate,
                     &context[0], allocate, &pipeline, &draw[0], &previous));
                  CHECK(agx_apple9_update_draw_tables_alloc(dev, &usc[1], allocate,
                     &context[1], allocate, &pipeline, &draw[1], tables));
                  compare(&pipeline, draw, usc, context);
                  CHECK(!memcmp(old_usc, usc[1].bytes, usc_used));
                  CHECK(!memcmp(old_ctx, context[1].bytes, ctx_used));
                  ++cases;
               }
               for (unsigned arm = 0; arm < 2; ++arm) {
                  struct agx_apple9_uniform_draw previous = draw[arm];
                  draw[arm].viewport_scale[0] += 1.0f;
                  CHECK(agx_apple9_prepare_draw_alloc(dev, &usc[arm], allocate,
                     &context[arm], allocate, &pipeline, &draw[arm], &previous));
               }
               compare(&pipeline, draw, usc, context);
               for (unsigned fail = 0; fail < 5; ++fail) {
                  struct arena u = usc[1], c = context[1];
                  struct agx_apple9_uniform_draw d = draw[1];
                  const uint64_t tables[] = {d.vertex_table + 64, d.fragment_table + 64};
                  if (fail < 2) u.fail_at = u.calls + fail + 1;
                  if (fail == 2) c.fail_at = c.calls + 1;
                  if (fail == 3) c.gpu = AGX_APPLE9_RENDER_CONTEXT_BASE - c.used - 64;
                  if (fail == 4) c.gpu = AGX_APPLE9_RENDER_CONTEXT_BASE + UINT32_MAX - c.used;
                  CHECK(!agx_apple9_update_draw_tables_alloc(dev, &u, allocate,
                     &c, allocate, &pipeline, &d, tables));
                  CHECK(!memcmp(&d, &draw[1], sizeof(d)));
                  CHECK(!memcmp(u.bytes, usc[1].bytes, usc[1].used));
                  CHECK(!memcmp(c.bytes, context[1].bytes, context[1].used));
                  ++failures;
               }
            }
         }
      }
      }
   }
   simple_mtx_destroy(&dev->apple9_entry_lock);
   free(dev);
   printf("PASS %u updates (G16G+G17G): exact launch/PPP/VDM bytes and allocation order; %u failure cases leave prepared state unchanged\n", cases, failures);
}
