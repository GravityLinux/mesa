/* SPDX-License-Identifier: MIT */
#include "agx_apple9.h"
#include "agx_apple9_layout.h"
#include "agx_device.h"
#include "gravity/compiler/agx_apple9_encoding.h"
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%u: %s\n", __LINE__, #c); abort(); } } while (0)
struct allocation { uint8_t data[512]; uint64_t gpu; size_t size; };
static struct agx_ptr
allocate(void *priv, size_t size, size_t alignment)
{
   struct allocation *a = priv;
   CHECK(size <= sizeof(a->data) && alignment == 64);
   a->size = size;
   return (struct agx_ptr){a->data, a->gpu};
}
int main(void)
{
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
   struct agx_apple9_render_stage shader = {
      .bo = &bo, .publication_count_valid = true,
      .publication_count = 32, .binary_size = 128,
   };
   for (unsigned fragment = 0; fragment < 2; ++fragment) {
      for (unsigned samples = 1; samples <= 4; samples *= 2) {
         for (unsigned preamble = 0; preamble < 2; ++preamble) {
            shader.preamble_size = preamble ? 64 : 0;
            shader.preamble_offset = preamble ? 64 : 0;
            struct allocation a;
            memset(&a, 0xa5, sizeof(a));
            a.gpu = dev->shader_base + 0x20000;
            uint32_t launch = 0;
            CHECK(agx_apple9_prepare_graphics_stage(
               dev, &a, allocate, &shader, fragment, 0x30000, 0x40000,
               0x50000, 16, samples, &launch));
            CHECK(a.size == 64 + AGX_APPLE9_GRAPHICS_LAUNCH_SIZE);
            CHECK(launch == a.gpu + 64 - dev->shader_base);
            const uint64_t roots[8] = {0x40000, 0x50000, 0x30000};
            CHECK(!memcmp(a.data, roots, sizeof(roots)));
            struct agx_apple9_launch_parameters p = {
               .shader_base = dev->shader_base,
               .entry_offset = bo.apple9_body.entry_offset,
               .publication_count = shader.publication_count,
               .resource_table = a.gpu, .launch_address = a.gpu + 64,
               .tile_bytes = fragment ? 16 : 0,
               .samples = fragment ? samples : 0,
               .preamble_address = preamble ? va.addr + 64 : 0,
            };
            uint8_t reference[AGX_APPLE9_GRAPHICS_LAUNCH_SIZE];
            CHECK(agx_apple9_launch_build(reference, sizeof(reference),
               fragment ? AGX_APPLE9_LAUNCH_FRAGMENT : AGX_APPLE9_LAUNCH_VERTEX, &p));
            CHECK(!memcmp(reference, a.data + 64, sizeof(reference)));
            for (unsigned i = a.size; i < sizeof(a.data); ++i)
               CHECK(a.data[i] == 0xa5);
         }
      }
   }
   /* Compute launches materialize their root words as literals across every
    * supported resource count and refuse NULL root_words. */
   {
      struct agx_apple9_launch_parameters cp = {
         .shader_base = 1ull << 40,
         .entry_offset = 0x1000,
      };
      for (unsigned resources = 1;
           resources <= AGX_APPLE9_COMPUTE_DIRECT_MAX_RESOURCES; ++resources) {
         cp.resource_count = resources;
         uint32_t roots[2 * (AGX_APPLE9_COMPUTE_VISIBLE_ARGUMENT_BASE +
                             AGX_APPLE9_COMPUTE_DIRECT_MAX_RESOURCES)];
         for (unsigned i = 0; i < ARRAY_SIZE(roots); ++i)
            roots[i] = 0x01020304u * (i + 1);
         uint8_t out[AGX_APPLE9_COMPUTE_LAUNCH_SIZE];
         cp.root_words = NULL;
         CHECK(!agx_apple9_launch_build(out, sizeof(out),
                                        AGX_APPLE9_LAUNCH_COMPUTE, &cp));
         cp.root_words = roots;
         CHECK(agx_apple9_launch_build(out, sizeof(out),
                                       AGX_APPLE9_LAUNCH_COMPUTE, &cp));
         const unsigned words = agx_apple9_compute_root_words(resources);
         for (unsigned i = 0; i < words; ++i) {
            uint8_t literal[8];
            CHECK(agx_apple9_encode_literal32(literal, 18 + i, roots[i]));
            CHECK(!memcmp(out + 16 + 8 * i, literal, 8));
         }
         const unsigned call = agx_apple9_launch_call_offset(
            AGX_APPLE9_LAUNCH_COMPUTE, resources);
         CHECK(call == 16 + 8 * words + 8 + 2);
         CHECK((out[call - 2 + 20 + 3] & 0x40) == 0);
      }

      /* Non-power-of-two threadgroup memory allocation encoding. */
      const uint32_t valid_tgm[] = {0, 128, 192, 384, 12288, 24576, 32768};
      const uint32_t invalid_tgm[] = {64, 144, 196, 32832};
      for (unsigned i = 0; i < ARRAY_SIZE(valid_tgm); ++i)
         CHECK(agx_apple9_launch_threadgroup_memory_supported(valid_tgm[i]));
      for (unsigned i = 0; i < ARRAY_SIZE(invalid_tgm); ++i)
         CHECK(!agx_apple9_launch_threadgroup_memory_supported(invalid_tgm[i]));

      uint32_t zero_roots[2 * (AGX_APPLE9_COMPUTE_VISIBLE_ARGUMENT_BASE + 1)] = {0};
      cp.resource_count = 1;
      cp.root_words = zero_roots;
      const uint32_t check_tgm[] = {192, 384, 12288, 24576};
      for (unsigned i = 0; i < ARRAY_SIZE(check_tgm); ++i) {
         cp.threadgroup_memory_bytes = check_tgm[i];
         uint8_t out[AGX_APPLE9_COMPUTE_LAUNCH_SIZE];
         CHECK(agx_apple9_launch_build(out, sizeof(out),
                                       AGX_APPLE9_LAUNCH_COMPUTE, &cp));
         const unsigned alloc_off = 16 + 8 * agx_apple9_compute_root_words(1);
         CHECK((out[alloc_off + 4] & 0x80u) == 0x80u);
         uint32_t encoded = ((uint32_t)(out[alloc_off + 4] & 0x7fu) |
                             ((uint32_t)out[alloc_off + 5] << 8) |
                             ((uint32_t)out[alloc_off + 6] << 16)) >> 2;
         CHECK(encoded == check_tgm[i]);
      }

      /* G17G compute launch golden vectors: 8B alloc, direct 48-bit 64B-aligned
       * target, shared memory sizes, and 0x0d scratch frame word in 32-bit words. */
      {
         struct agx_apple9_launch_parameters gp = {
            .shader_base = 1ull << 40,
            .entry_offset = 0x1844000,
            .resource_count = 1,
            .root_words = zero_roots,
            .g17g = true,
         };
         uint8_t gout[AGX_APPLE9_COMPUTE_LAUNCH_SIZE];
         CHECK(agx_apple9_launch_build(gout, sizeof(gout),
                                       AGX_APPLE9_LAUNCH_COMPUTE, &gp));
         const unsigned call =
            agx_apple9_launch_call_offset(AGX_APPLE9_LAUNCH_COMPUTE, 1);
         const uint8_t g17g_alloc[8] = {0x07, 0, 0, 0x0c};
         const uint8_t g17g_target[10] = {
            0x07, 0x40, 0x40, 0x0e, 0, 0, 0x84, 0x01, 0, 0x01,
         };
         CHECK(!memcmp(gout + call - 10, g17g_alloc, sizeof(g17g_alloc)));
         CHECK(!memcmp(gout + call - 2, g17g_target, sizeof(g17g_target)));

         /* Unaligned entry fails on G17G. */
         gp.entry_offset = 0x1844002;
         CHECK(!agx_apple9_launch_build(gout, sizeof(gout),
                                        AGX_APPLE9_LAUNCH_COMPUTE, &gp));
         gp.entry_offset = 0x1844000;

         const struct {
            uint32_t bytes;
            uint8_t alloc[4];
         } shared[] = {
            {128, {0x0f, 0x10, 0x00, 0x0c}},
            {256, {0x0f, 0x20, 0x00, 0x0c}},
            {2048, {0x0f, 0x00, 0x08, 0x0c}},
            {32768, {0x0f, 0x00, 0x80, 0x0c}},
         };
         for (unsigned i = 0; i < ARRAY_SIZE(shared); ++i) {
            gp.threadgroup_memory_bytes = shared[i].bytes;
            CHECK(agx_apple9_launch_build(gout, sizeof(gout),
                                          AGX_APPLE9_LAUNCH_COMPUTE, &gp));
            CHECK(!memcmp(gout + call - 10, shared[i].alloc, 4));
         }
         gp.threadgroup_memory_bytes = 0;

         const struct {
            uint32_t bytes;
            uint16_t extent_a;
         } scratch[] = {
            {16, 4}, {240, 60}, {272, 68}, {1040, 260}, {4112, 1028},
         };
         for (unsigned i = 0; i < ARRAY_SIZE(scratch); ++i) {
            gp.frame_extent_a = gp.frame_extent_b = scratch[i].bytes;
            CHECK(agx_apple9_launch_build(gout, sizeof(gout),
                                          AGX_APPLE9_LAUNCH_COMPUTE, &gp));
            const uint8_t *frame = gout + call + 8;
            CHECK((frame[0] & 0x7f) == 0x07);
            CHECK(frame[3] == 0x0d);
            CHECK((uint16_t)(frame[6] | (frame[7] << 8)) == scratch[i].extent_a);
            CHECK((uint16_t)(frame[8] | (frame[9] << 8)) ==
                  (scratch[i].bytes + 15) / 16);
         }
      }

      /* G17G graphics launch: literal roots, 48-bit direct target, 0x0d frame,
       * 6B fragment tile-token release, and inlined preamble. */
      {
         const enum agx_apple9_launch_stage stages[2] = {
            AGX_APPLE9_LAUNCH_VERTEX, AGX_APPLE9_LAUNCH_FRAGMENT,
         };
         uint32_t gfx_roots[12] = {
            0x40000, 0x100, 0x40000, 0x100, 0x50000, 0x100,
            0, 0, 0, 0, 0x30000, 0x100,
         };
         for (unsigned s = 0; s < 2; ++s) {
            bool frag = stages[s] == AGX_APPLE9_LAUNCH_FRAGMENT;
            for (unsigned rel_zs = 0; rel_zs < (frag ? 2u : 1u); ++rel_zs) {
               struct agx_apple9_launch_parameters gp = {
                  .shader_base = 1ull << 40,
                  .entry_offset = 0x1844000,
                  .publication_count = frag ? 0 : 4,
                  .samples = frag ? 1 : 0,
                  .root_words = gfx_roots,
                  .g17g_graphics = true,
                  .fragment_releases_zs = rel_zs != 0,
               };
               uint8_t gout[AGX_APPLE9_GRAPHICS_LAUNCH_SIZE];
               size_t len = 0;
               CHECK(agx_apple9_launch_build_len(gout, sizeof(gout), stages[s],
                                                 &gp, &len));
               CHECK(len > 0 && len <= sizeof(gout));
               /* Trailing 4 bytes are Apple9/10 STOP (0x0e, 0x00, 0x00, 0x00). */
               const uint8_t stop[4] = {0x0e, 0x00, 0x00, 0x00};
               CHECK(len >= sizeof(stop));
               CHECK(!memcmp(gout + len - 4, stop, sizeof(stop)));
               if (frag) {
                  /* 6B tile-token release sits right before 4B STOP. */
                  const uint8_t expected_rel[6] = {
                     (uint8_t)(rel_zs ? 0x17 : 0x1f), 0x10, 0x00, 0x04,
                     0x00, 0x00,
                  };
                  CHECK(!memcmp(gout + len - 10, expected_rel, 6));
               }
            }
         }

         /* End-to-end prepare_graphics_stage on G17G with preamble inlining. */
         dev->chip = AGX_CHIP_G17G;
         uint8_t g17g_code[128] = {0};
         const uint8_t preamble_bytes[8] = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x88, 0x00};
         memcpy(g17g_code + 64, preamble_bytes, sizeof(preamble_bytes));
         struct agx_apple9_render_stage gstage = {
            .bo = &bo, .binary = g17g_code, .binary_size = sizeof(g17g_code),
            .publication_count_valid = true, .publication_count = 4,
            .preamble_offset = 64, .preamble_size = sizeof(preamble_bytes),
         };
         struct allocation ga;
         memset(&ga, 0xa5, sizeof(ga));
         ga.gpu = dev->shader_base + 0x20000;
         uint32_t glaunch = 0;
         CHECK(agx_apple9_prepare_graphics_stage(
            dev, &ga, allocate, &gstage, true, 0x30000, 0x40000, 0x50000, 16,
            1, &glaunch));
         CHECK(glaunch == ga.gpu + 64 - dev->shader_base);
         /* Preamble bytes were copied over the trailing STOP. */
         bool found_preamble = false;
         for (size_t off = 0; off + sizeof(preamble_bytes) <= ga.size; ++off) {
            if (!memcmp(ga.data + off, preamble_bytes, sizeof(preamble_bytes))) {
               found_preamble = true;
               break;
            }
         }
         CHECK(found_preamble);

         /* Apple10 must reject linked multi-stage bodies (mid_addr or tail_addr). */
         struct agx_shader_body linked_mid = bo.apple9_body;
         linked_mid.mid_addr = bo.apple9_body.addr + 0x100;
         struct agx_apple9_render_stage gstage_linked = gstage;
         gstage_linked.body = &linked_mid;
         CHECK(!agx_apple9_prepare_graphics_stage(
            dev, &ga, allocate, &gstage_linked, true, 0x30000, 0x40000,
            0x50000, 16, 1, &glaunch));

         struct agx_shader_body linked_tail = bo.apple9_body;
         linked_tail.tail_addr = bo.apple9_body.addr + 0x200;
         gstage_linked.body = &linked_tail;
         CHECK(!agx_apple9_prepare_graphics_stage(
            dev, &ga, allocate, &gstage_linked, true, 0x30000, 0x40000,
            0x50000, 16, 1, &glaunch));

         dev->chip = AGX_CHIP_G16G;
      }
   }

   simple_mtx_destroy(&dev->apple9_entry_lock);
   free(dev);
   puts("PASS 12 graphics allocations + compute root literals + non-POT TGM + G17G launch vectors");
}
