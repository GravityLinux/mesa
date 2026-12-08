/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include "agx_apple9_launch.h"
#include "gravity/lib/agx_apple9_layout.h"
#include "gravity/compiler/agx_apple9_encoding.h"
#include "gravity/compiler/agx_apple9_profile.h"

#include <string.h>
#include "util/macros.h"
#include "util/u_math.h"

/* First of the registers that receive the root words. */
#define LAUNCH_PENDING_BASE 18

static void
write16(uint8_t *p, uint16_t value)
{
   p[0] = value;
   p[1] = value >> 8;
}

bool
agx_apple9_launch_threadgroup_memory_supported(uint32_t bytes)
{
   /* encode_allocation() stores the 64B-granularity size above bit 7 (0x80). */
   return bytes == 0 ||
          (bytes >= 128 && bytes <= AGX_APPLE9_MAX_SHARED_BYTES &&
           !(bytes & 63));
}

size_t
agx_apple9_launch_call_offset(enum agx_apple9_launch_stage stage,
                              unsigned resource_count)
{
   if (stage == AGX_APPLE9_LAUNCH_VERTEX || stage == AGX_APPLE9_LAUNCH_FRAGMENT)
      return 68;
   if (stage == AGX_APPLE9_LAUNCH_TASK || stage == AGX_APPLE9_LAUNCH_MESH)
      return 16 + 14 * (AGX_APPLE9_MESH_ARGUMENT_WORDS / 4) + 8;
   if (stage != AGX_APPLE9_LAUNCH_COMPUTE || !resource_count ||
       resource_count > AGX_APPLE9_COMPUTE_DIRECT_MAX_RESOURCES)
      return 0;
   /* The table address literals, one literal per root word and the
    * allocation, then the entry field inside the target. */
   return 26 + 8 * agx_apple9_compute_root_words(resource_count);
}

static void
encode_allocation(uint8_t out[8], enum agx_apple9_launch_stage stage,
                  const struct agx_apple9_launch_parameters *params)
{
   memset(out, 0, 8);
   if (stage == AGX_APPLE9_LAUNCH_COMPUTE && agx_apple9_compact_compute(params)) {
      /* G17G compact launch encodes threadgroup storage in 64-byte units,
       * split between bits 11-15 and 19-23 of the allocation word. */
      const uint32_t bytes = params->threadgroup_memory_bytes;
      const uint32_t units = bytes / 64;
      write16(out, (bytes ? 0x0f : 0x07) | ((units & 0x1f) << 11));
      write16(out + 2, 0x0c00 | ((units >> 5) << 3));
      return;
   }
   if (params->g17g_graphics && stage == AGX_APPLE9_LAUNCH_VERTEX) {
      out[0] = 0x07;
      out[3] = 0x0c;
      return;
   }
   if (params->g17g_graphics && stage == AGX_APPLE9_LAUNCH_FRAGMENT) {
      /* G17G native fragment allocation: per-sample colour bytes rounded up
       * to 8 in byte 7 and log2(samples) in byte 6 bits 6-7. */
      out[0] = 0x17;
      out[3] = params->samples == 4 ? 0x1c : 0x2c;
      out[6] = 0x18 | (util_logbase2(MAX2(params->samples, 1)) << 6);
      out[7] = ALIGN_POT(params->tile_bytes, 8);
      return;
   }
   out[0] = 0x77;
   out[2] = 0x2a;
   out[3] = 0x41;
   if ((stage == AGX_APPLE9_LAUNCH_COMPUTE ||
        stage == AGX_APPLE9_LAUNCH_TASK || stage == AGX_APPLE9_LAUNCH_MESH) &&
       params->threadgroup_memory_bytes) {
      write16(out + 4, (params->threadgroup_memory_bytes << 2) | 0x80);
      out[6] = params->threadgroup_memory_bytes >> 14;
   } else if (stage == AGX_APPLE9_LAUNCH_FRAGMENT) {
      unsigned units = (params->tile_bytes + 7) / 8;
      if (params->samples == 4) {
         out[2] = 0xaa;
         out[3] = 2 * units;
         out[4] = 0x43;
      } else {
         out[3] = (params->samples == 1 ? 0x41 : 0x40) + 2 * units;
         out[4] = 0x4b;
      }
   }
}

static bool
encode_target(uint8_t out[10], enum agx_apple9_launch_stage stage,
              uint64_t shader_base, uint32_t entry_offset, bool compact,
              bool rt_compute)
{
   if (compact) {
      /* G17G uses a direct 48-bit 64-byte-aligned USC address split around
       * the control word (no trampoline). */
      const uint64_t limit = (UINT64_C(1) << 48) - 1;
      if (((shader_base | entry_offset) & 63) || shader_base > limit - entry_offset)
         return false;
      uint64_t target = shader_base + entry_offset;
      memset(out, 0, 10);
      write16(out, (uint16_t)target | 7);
      write16(out + 2, (stage == AGX_APPLE9_LAUNCH_FRAGMENT || rt_compute) ? 0x0e58 : 0x0e40);
      for (unsigned i = 0; i < 4; ++i)
         out[6 + i] = target >> (16 + 8 * i);
      return true;
   }
   if (entry_offset & 1)
      return false;
   if (stage == AGX_APPLE9_LAUNCH_TASK || stage == AGX_APPLE9_LAUNCH_MESH) {
      /* Native launch DATA exposes a full absolute target, unlike the
       * compact USC-relative graphics/compute target. No executable source
       * is used to construct this form. */
      const uint64_t limit = ((UINT64_C(1) << 48) - 0x2a) / 2;
      if ((shader_base & 1) || shader_base > limit ||
          entry_offset > limit - shader_base)
         return false;
      uint64_t target = 2 * (shader_base + entry_offset) + 0x2a;
      memset(out, 0, 10);
      write16(out, 0x177);
      for (unsigned i = 0; i < 6; ++i)
         out[2 + i] = target >> (8 * i);
      out[8] = stage == AGX_APPLE9_LAUNCH_MESH ? 6 : 2;
      return true;
   }
   if (entry_offset > AGX_APPLE9_ENTRY_MAX_OFFSET)
      return false;
   /* The header and fixed control fields are validated against hardware
    * tests, including multi-frame returned-atomic checks. Reserved/modifier
    * bits are zero. Both control bits below are required: clearing byte 7 bit
    * 1 hangs execution; clearing byte 8 bit 7 can suppress a later dispatch. */
   uint32_t entry = 2 * entry_offset + 0x2a;
   memset(out, 0, 10);
   write16(out, 0x177);
   out[2] = entry;
   out[3] = entry >> 8;
   out[4] = entry >> 16;
   out[7] = 2;
   out[8] = 0x80;
   return true;
}

static void
encode_frame(uint8_t out[10], const struct agx_apple9_launch_parameters *params)
{
   /* A publication unit holds two 32-bit slots. The independent A/B extents
    * support scratch and returned atomics. No further shared setup is needed. */
   memset(out, 0, 10);
   out[0] = 0xf7;
   out[2] = 0x2a;
   write16(out + 3, ((params->publication_count + 1) / 2) << 7);
   write16(out + 5, params->frame_extent_a);
   write16(out + 7, params->frame_extent_b);
}

static void
rt_put_field(uint8_t *b, const uint8_t *bits, unsigned n, unsigned val)
{
   for (unsigned i = 0; i < n; ++i) {
      if ((val >> i) & 1u)
         b[bits[i] >> 3] |= (uint8_t)(1u << (bits[i] & 7u));
   }
}

/* Emit a 14-byte Apple10 RT.a9 config write (gb=0x22, S=u46=0) into launch. */
static void
encode_rt_cfg_write(uint8_t out[14], unsigned d_reg, unsigned count,
                    uint8_t sp, uint8_t off)
{
   static const uint8_t D_bits[7] = {4, 59, 60, 7, 61, 23, 19};
   static const uint8_t S_bits[7] = {45, 46, 47, 62, 26, 31, 8};
   uint8_t sub = (count == 1) ? 1u : (count == 2) ? 9u : 3u;
   uint8_t b11hi = (count >= 3) ? 4u : 0u;
   memset(out, 0, 14);
   out[0] = 0x27;
   out[2] = 0x01;
   out[3] = 0x22;
   out[4] = 0x32; /* b4_flags=0x22 | S_UNIF=0x10 */
   out[5] = 0x04;
   out[6] = 0xa9;
   out[7] = 0x02;
   out[8] = (uint8_t)((off >> 4) << 4);
   out[9] = (uint8_t)(((off & 0x0fu) << 4) | ((sp & 0x03u) << 2));
   out[10] = sub;
   out[11] = (uint8_t)(b11hi << 4);
   out[12] = 0x02;
   out[13] = 0x84;
   rt_put_field(out, D_bits, 7, d_reg);
   rt_put_field(out, S_bits, 7, 46); /* u[46] = 0 */
}

bool
agx_apple9_launch_build_len(uint8_t *out, size_t capacity,
                            enum agx_apple9_launch_stage stage,
                            const struct agx_apple9_launch_parameters *params,
                            size_t *length_out)
{
   if (!out || !params || (unsigned)stage > AGX_APPLE9_LAUNCH_MESH)
      return false;
   bool compute = stage == AGX_APPLE9_LAUNCH_COMPUTE;
   bool mesh =
      stage == AGX_APPLE9_LAUNCH_TASK || stage == AGX_APPLE9_LAUNCH_MESH;
   bool compact_graphics = !compute && !mesh && params->g17g;
   bool compact = compact_graphics || (compute && agx_apple9_compact_compute(params));
   const bool direct_graphics = !compute && !mesh && params->g17g_graphics;
   const bool absolute_target = compact || direct_graphics;
   const bool literal_roots = compute || direct_graphics;
   size_t size = compute ? AGX_APPLE9_COMPUTE_LAUNCH_SIZE
                         : AGX_APPLE9_GRAPHICS_LAUNCH_SIZE;
   if (capacity < size || params->publication_count > 1022 ||
       (params->threadgroup_memory_bytes &&
        (!(compute || mesh) || !agx_apple9_launch_threadgroup_memory_supported(
                        params->threadgroup_memory_bytes))) ||
       (compute && !agx_apple9_launch_call_offset(stage, params->resource_count)) ||
       (compact_graphics && !direct_graphics &&
        (params->preamble_address || params->frame_extent_a || params->frame_extent_b ||
         params->publication_count > (stage == AGX_APPLE9_LAUNCH_VERTEX ? 4 : 0))) ||
       (stage == AGX_APPLE9_LAUNCH_FRAGMENT &&
        (params->tile_bytes > 128 ||
         (params->samples != 1 && params->samples != 2 &&
          params->samples != 4))))
      return false;

   /* Build privately so even an encoder failure cannot publish partial code. */
   uint8_t program[AGX_APPLE9_COMPUTE_LAUNCH_SIZE] = {0};
   const unsigned root = 2, pending = LAUNCH_PENDING_BASE;
   /* Table loads use a full address in a GPR pair. They have no compact
    * USC-relative pointer field or 512-MiB placement restriction. */
   agx_apple9_encode_literal32(program, root, params->resource_table);
   agx_apple9_encode_literal32(program + 8, root + 1,
                               params->resource_table >> 32);
   unsigned at = 16;
   unsigned words = compute
                       ? agx_apple9_compute_root_words(params->resource_count)
                    : mesh ? AGX_APPLE9_MESH_ARGUMENT_WORDS
                           : AGX_APPLE9_GRAPHICS_ROOT_WORDS;
   unsigned roots = words / 2;
   if (literal_roots) {
      /* The root addresses are known when the launch is emitted: materialize
       * them as literals instead of loading them from memory. */
      if (!params->root_words)
         return false;
      for (unsigned i = 0; i < words; ++i) {
         if (!agx_apple9_encode_literal32(program + at, pending + i,
                                          params->root_words[i]))
            return false;
         at += 8;
      }
   } else {
      for (int i = (roots - 1) & ~1; i >= 0; i -= 2) {
         if (!agx_apple9_encode_pointer_load(program + at, pending + 2 * i,
                                             root, i, i + 2 <= roots ? 2 : 1))
            return false;
         at += 14;
      }
   }
   encode_allocation(program + at, stage, params);
   at += 8;
   if (!encode_target(program + at, stage, params->shader_base,
                      params->entry_offset, absolute_target,
                      compute && params->rt_te_va != 0))
      return false;
   at += 10;
   if (direct_graphics) {
      /* G17G graphics frame (control word 0x0d): bits 5-15 hold the stage's
       * 32-bit publication count, bytes 6-7 hold extent_a in 32-bit words,
       * and bytes 8-9 hold extent_b in 16-byte units. */
      write16(program + at, 0x0007 | (params->publication_count << 5));
      write16(program + at + 2, 0x0d00);
      write16(program + at + 6,
              MIN2(DIV_ROUND_UP(params->frame_extent_a, 4), 0xffff));
      write16(program + at + 8,
              MIN2(DIV_ROUND_UP(params->frame_extent_b, 16), 0xffff));
      at += 10;
   } else if (!compact) {
      encode_frame(program + at, params);
      at += 10;
   } else if (compute && (params->publication_count ||
                          params->frame_extent_a || params->frame_extent_b)) {
      /* G17G compact compute frame (control word 0x0d): bits 7-15 hold
       * publication pairs; extent_a is per-thread scratch in 32-bit words,
       * extent_b in 16-byte units. */
      write16(program + at,
              0x0007 | (((params->publication_count + 1) / 2) << 7));
      write16(program + at + 2, 0x0d00);
      write16(program + at + 6,
              MIN2(DIV_ROUND_UP(params->frame_extent_a, 4), 0xffff));
      write16(program + at + 8,
              MIN2(DIV_ROUND_UP(params->frame_extent_b, 16), 0xffff));
      at += 10;
   } else if (compact_graphics && stage == AGX_APPLE9_LAUNCH_FRAGMENT) {
      /* Empty G17G fragment programs use the native fragment frame. */
      write16(program + at, 0x0147);
      write16(program + at + 2, 0x0d00);
      at += 10;
   }
   /* Only loaded roots are pending on slot 2. */
   for (unsigned i = 0; i < words; ++i) {
      if (!agx_apple9_encode_argument_word(program + at, i, pending + i,
                                           i == 0 && !literal_roots))
         return false;
      at += 4;
   }
   if (compute && params->rt_te_va) {
      /* Put u[46]=0 first so it is settled before RT.a9 config writes below. */
      const struct { unsigned u; uint32_t v; } rt_u[] = {
         { 46, params->rt_as_id },
         { 14, (uint32_t)params->rt_tables_va },
         { 15, (uint32_t)(params->rt_tables_va >> 32) },
         { 16, (uint32_t)params->rt_te_va },
         { 17, (uint32_t)(params->rt_te_va >> 32) },
         { 18, 0x00006000u },
         { 19, 0x00008000u },
      };
      for (unsigned k = 0; k < ARRAY_SIZE(rt_u); ++k) {
         if (!agx_apple9_encode_literal32(program + at, 10, rt_u[k].v))
            return false;
         at += 8;
         if (!agx_apple9_encode_argument_word(program + at, rt_u[k].u, 10, false))
            return false;
         at += 4;
      }

      /* Configure Apple10 RT hardware sp=0 & sp=1 once in the launch program
       * (never inside main shader warps, avoiding concurrent WG config races). */
      const bool inst = params->rt_instanced;
      const uint32_t R = inst ? 0xe8u : 0x70u;
      const uint32_t U = inst ? 72u : 40u;
      const uint32_t E = inst ? 8u : 0u;
      const uint32_t base = inst ? 0x5d8000u : 0x308000u;
      const uint32_t total = 0x708000u;
      const uint32_t hdr2 = (0x60u << 24) | ((inst ? 1u : 0u) << 16) | R;
      const uint64_t tbl = params->rt_tables_va;
      const uint64_t ta = tbl + 0x0000u, tb = tbl + 0x1000u;
      const uint64_t tc = tbl + 0x2000u, td = tbl + 0x3000u;
      const uint64_t te = params->rt_te_va, tf = tbl + 0x5000u;
      const uint64_t tg = tbl + 0x6000u, ti = tbl + 0x9000u;

      const struct { uint8_t sp, off, cnt; uint32_t w[4]; } cfgs[] = {
         { 0,  0, 4, { 0, 0, hdr2, U << 16 } },
         { 0, 16, 4, { (uint32_t)ta, (uint32_t)(ta >> 32), (uint32_t)tb, (uint32_t)(tb >> 32) } },
         { 0, 32, 4, { (uint32_t)tc, (uint32_t)(tc >> 32), (uint32_t)td, (uint32_t)(td >> 32) } },
         { 0, 48, 4, { (uint32_t)te, (uint32_t)(te >> 32), (uint32_t)tf, (uint32_t)(tf >> 32) } },
         { 1,  0, 2, { total, total, 0, 0 } },
         { 1, 16, 1, { base, 0, 0, 0 } },
         { 1, 24, 2, { U * 3072u, E, 0, 0 } },
         { 1, 40, 2, { (uint32_t)tg, (uint32_t)(tg >> 32), 0, 0 } },
         { 1, 56, 2, { (uint32_t)ti, (uint32_t)(ti >> 32), 0, 0 } },
      };
      for (unsigned ci = 0; ci < ARRAY_SIZE(cfgs); ++ci) {
         if (at + cfgs[ci].cnt * 8 + 14 + 32 > size)
            return false;
         for (unsigned w = 0; w < cfgs[ci].cnt; ++w) {
            if (!agx_apple9_encode_literal32(program + at, 12 + w, cfgs[ci].w[w]))
               return false;
            at += 8;
         }
         encode_rt_cfg_write(program + at, 12, cfgs[ci].cnt, cfgs[ci].sp, cfgs[ci].off);
         at += 14;
      }
   }
   if (direct_graphics && stage == AGX_APPLE9_LAUNCH_FRAGMENT) {
      /* Release per-pixel tile tokens the fragment program does not release
       * itself: token 4 always, token 3 (depth/stencil) unless the program
       * releases it after coverage/depth emit. */
      write16(program + at, 0x1017 | (params->fragment_releases_zs ? 0 : 0x8));
      program[at + 3] = 0x04;
      at += 6;
   }
   if (params->preamble_address) {
      /* Keep compiled setup in the persistent shader BO. Recopying a long
       * body into every launch record defeats instruction-cache reuse. */
      if (((params->preamble_address | params->launch_address) & 1) ||
          params->launch_address < params->shader_base ||
          params->preamble_address < params->shader_base ||
          params->launch_address - params->shader_base > UINT32_MAX - at ||
          params->preamble_address - params->shader_base > UINT32_MAX)
         return false;
      int64_t displacement =
         (int64_t)(params->preamble_address - params->shader_base) -
         (int64_t)(params->launch_address - params->shader_base + at);
      if (!agx_apple9_encode_branch(program + at, true, displacement))
         return false;
      at += 10;
   }
   /* The preamble's STOP, or this STOP when no setup remains, completes the
    * argument context and starts the selected main shader. */
   write16(program + at, 0x0e);
   at += 4;
   if (at > size)
      return false;
   if (length_out)
      *length_out = at;
   memcpy(out, program, at);
   memset(out + at, 0, capacity - at);
   return true;
}

bool
agx_apple9_launch_build(uint8_t *out, size_t capacity,
                        enum agx_apple9_launch_stage stage,
                        const struct agx_apple9_launch_parameters *params)
{
   return agx_apple9_launch_build_len(out, capacity, stage, params, NULL);
}
