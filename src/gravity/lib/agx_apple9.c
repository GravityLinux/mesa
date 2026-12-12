/*
 * Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_apple9.h"
#include "gravity/compiler/agx_apple9_encoding.h"
#include "gravity/compiler/agx_apple9_ir.h"
#include "agx_apple9_launch.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gravity/libcl/libagx_dgc.h"
#include "util/compress.h"
#include "util/format/u_format.h"
#include "util/list.h"
#include "util/u_call_once.h"
#include "util/u_debug.h"
#include "util/u_math.h"
#include "agx_device.h"
#include "agx_hw.h"
#include "agx_helpers.h"
#include "gravity/layout/layout.h"

/* G17G sparse page-size codes (texture address bits 4..5 in sparse mode). */
#define AGX_G17G_SPARSE_PAGE_16K 1u

bool
agx_apple9_pack_pbe(void *out, enum agx_chip chip, enum pipe_format format,
                    const struct ail_layout *layout, uint64_t layer_base,
                    uint64_t metadata_base, unsigned level,
                    unsigned layer_count, bool layered,
                    enum agx_texture_dimension dimension)
{
   if ((unsigned)dimension > 15 || !layout->levels || layout->levels > 16 ||
       level >= layout->levels || !layout->width_px || !layout->height_px ||
       layout->width_px > 16384 || layout->height_px > 16384 ||
       !layer_count || layer_count > 65536)
      return false;

   bool linear = layout->tiling == AIL_TILING_LINEAR;
   if (linear && (level || layer_count > 1 || layout->compressed))
      return false;
   unsigned descriptor_level = linear ? level : 0;
   uint64_t base = layer_base + layout->level_offsets_B[descriptor_level] -
                   layout->level_offsets_B[0];
   if ((base & 15) || (base >> 48))
      return false;
   uint64_t address = base >> 4;
   uint32_t stride = linear ? ail_get_linear_stride_B(layout, level) : 0;
   if (linear && (!stride || (stride & 15) ||
                  stride > AGX_APPLE9_MAX_LINEAR_STRIDE))
      return false;

   uint8_t descriptor[AGX_APPLE9_TEXTURE_TABLE_STRIDE] = {0};
   if (layout->compressed) {
      if (!metadata_base || (metadata_base & 15) || (metadata_base >> 48))
         return false;
      uint64_t metadata = metadata_base >> 4;
      memcpy(descriptor + 16, &metadata, sizeof(metadata));
      address |= UINT64_C(1) << 63;
   }

   /* Packed tile words already have memory channel order. */
   uint32_t swizzle = 0;
   if (agx_apple9_color_is_packed(agx_apple9_color_tile_format(format))) {
      swizzle = 0xe4;
   } else {
      const struct util_format_description *desc =
         util_format_description(format);
      assert(desc->nr_channels >= 1 && desc->nr_channels <= 4);
      for (unsigned i = 0; i < desc->nr_channels; ++i) {
         if (desc->swizzle[i] <= PIPE_SWIZZLE_W) {
            unsigned shift = 2 * desc->swizzle[i];
            swizzle = (swizzle & ~(3u << shift)) | (i << shift);
         }
      }
   }

   unsigned width = u_minify(layout->width_px, descriptor_level);
   unsigned height = u_minify(layout->height_px, descriptor_level);
   enum agx_layout pbe_layout = agx_translate_layout(layout->tiling);
   const struct ail_pixel_format_entry *fmt = &ail_pixel_format[format];
   const bool samples4 = layout->sample_count_sa == 4;
   const bool mipmapped = !linear && layout->levels > 1;
   uint32_t header[2];
   header[0] = (uint32_t)dimension | ((uint32_t)pbe_layout << 4) |
               ((uint32_t)fmt->channels << 6) | ((uint32_t)fmt->type << 13) |
               (swizzle << 16) | ((width - 1) << 24);
   if (agx_chip_is_apple10(chip)) {
      /* G17G widens width and height by one bit each and shifts the sample,
       * mipmap, and compression flags up by two bits for every layout. */
      header[1] = ((width - 1) >> 8) | ((height - 1) << 7) |
                  ((uint32_t)samples4 << 26) | ((uint32_t)mipmapped << 28) |
                  ((uint32_t)layout->compressed << 29);
   } else {
      header[1] = ((width - 1) >> 8) | ((height - 1) << 6) |
                  ((uint32_t)samples4 << 24) | ((uint32_t)mipmapped << 26) |
                  ((uint32_t)layout->compressed << 27);
   }
   if (mipmapped) {
      address |= UINT64_C(1) << 63;
      descriptor[21] |= level << 4;
      descriptor[22] = layout->levels - 1;
   }
   if (linear) {
      address |= ((uint64_t)(stride >> 4) - 1) << 44;
   } else if (layered) {
      address |= (uint64_t)(layer_count - 1) << 44;
      if (layout->page_aligned_layers)
         address |= UINT64_C(1) << 60;
   }
   memcpy(descriptor, header, sizeof(header));
   memcpy(descriptor + 8, &address, sizeof(address));
   memcpy(out, descriptor, sizeof(descriptor));
   return true;
}

/* Immutable source-generated compute helpers. */
static uint8_t apple9_compute_constant[0x40];
static void apple9_build_sentinel_constant_program(uint8_t *out, unsigned slots);
static util_once_flag apple9_compute_helpers_once = UTIL_ONCE_FLAG_INIT;

static void
apple9_initialize_compute_helpers(void)
{
   apple9_build_sentinel_constant_program(apple9_compute_constant, 30);
}

#define APPLE9_CDM_CONFIG      0x00880000u
#define APPLE9_CDM_CONSTANT    0x01000040u
#define APPLE9_CDM_CONSTANT_RT 0x01000060u
/* Match the full post-dispatch CDM barrier used by the Apple8 path.
 * GPU cache ordering is independent of asynchronous CPU submission. */
#define APPLE9_CDM_TAIL     0x600fffffu

static bool
apple9_compute_abi_supported(const struct agx_apple9_compute_profile *profile)
{
   if (!profile)
      return false;

   switch (profile->abi) {
   case AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS:
   case AGX_APPLE9_COMPUTE_ABI_DESCRIPTOR_TABLES:
      util_call_once(&apple9_compute_helpers_once,
                     apple9_initialize_compute_helpers);
      return true;
   default:
      return false;
   }
}

static bool
apple9_compute_profile_valid(const struct agx_apple9_compute_profile *profile)
{
   if (!apple9_compute_abi_supported(profile) ||
       profile->resource_binding_count == 0 ||
       profile->resource_binding_count > AGX_APPLE9_COMPUTE_MAX_RESOURCES ||
       (profile->abi == AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS &&
        profile->resource_binding_count > AGX_APPLE9_COMPUTE_DIRECT_MAX_RESOURCES) ||
       !agx_apple9_launch_threadgroup_memory_supported(
          profile->required_threadgroup_memory_bytes) ||
       (profile->atomic_frame_size != 0 && profile->atomic_frame_size != 4) ||
       profile->preamble_size > AGX_APPLE9_MAX_COMPUTE_PREAMBLE_BYTES ||
       profile->scratch_size > AGX_APPLE9_MAX_SCRATCH_BYTES ||
       profile->publication_count > 1022 ||
       (profile->scratch_size & 15))
      return false;

   const unsigned active = profile->resource_binding_count;
   const uint32_t resource_mask = BITFIELD_MASK(active);
   const uint32_t read_mask = profile->resource_read_mask;
   const uint32_t write_mask = profile->resource_write_mask;
   if ((read_mask | write_mask) & ~resource_mask)
      return false;

   uint64_t local_threads = 1;
   for (unsigned d = 0; d < 3; ++d) {
      if (profile->variable_local_size) {
         if (profile->local_size[d] != 0)
            return false;
      } else {
         if (!profile->local_size[d] ||
             profile->local_size[d] > 1024 / local_threads)
            return false;
         local_threads *= profile->local_size[d];
      }
   }

   for (unsigned i = 0; i < active; ++i) {
      if (profile->resource_kind[i] > AGX_APPLE9_COMPUTE_RESOURCE_SHARED ||
          (profile->resource_kind[i] == AGX_APPLE9_COMPUTE_RESOURCE_SHARED &&
           (!profile->required_threadgroup_memory_bytes ||
            ((read_mask | write_mask) & BITFIELD_BIT(i)))) ||
          ((write_mask & BITFIELD_BIT(i)) &&
           profile->resource_kind[i] != AGX_APPLE9_COMPUTE_RESOURCE_SSBO))
         return false;
   }

   return true;
}

static inline void
apple9_put_u16(void *ptr, uint16_t value)
{
   memcpy(ptr, &value, sizeof(value));
}

static inline void
apple9_put_u32(void *ptr, uint32_t value)
{
   memcpy(ptr, &value, sizeof(value));
}

static inline void
apple9_put_u64(void *ptr, uint64_t value)
{
   memcpy(ptr, &value, sizeof(value));
}

static inline uint32_t
apple9_get_u32(const void *ptr)
{
   uint32_t value;
   memcpy(&value, ptr, sizeof(value));
   return value;
}

static inline uint64_t
apple9_get_u64(const void *ptr)
{
   uint64_t value;
   memcpy(&value, ptr, sizeof(value));
   return value;
}

static inline void
apple9_put_f32(void *ptr, float value)
{
   memcpy(ptr, &value, sizeof(value));
}


static void
apple9_fill_helper_table(uint8_t *image, unsigned base, unsigned slots)
{
   assert(slots > 0 && slots <= 10);
   for (unsigned index = 0; index < slots; ++index) {
      uint8_t *record = image + base + (index * 0x10);
      memset(record, 0, 0x10);
      record[0] = 0x0f;
      record[2] = 0x54;
      record[3] = (slots - index) * 0x10;
      record[10] = record[12] = record[14] = 0x06;
   }

   const uint8_t terminal[0x10] = {
      0xf7, 0x03, 0xaa, 0x00, 0x8f, 0x02, 0x54, 0x01,
      0x06, 0x00, 0x06, 0x00, 0x06, 0x00, 0x06, 0x00,
   };
   memcpy(image + base + slots * 0x10, terminal, sizeof(terminal));
   memcpy(image + base + (slots + 1) * 0x10, terminal, sizeof(terminal));
}

static void
apple9_build_sentinel_constant_program(uint8_t *out, unsigned slots)
{
   assert(slots <= 30);
   memset(out, 0, 0x40);
   apple9_put_u32(out, 0x0e);
   for (unsigned index = 0; index < slots; ++index)
      apple9_put_u16(out + 4 + index * 2, 0x0006);
}

/* Launch parameters of a compute profile; the caller sets the per-launch
 * entry, resource table and program address. */
static bool
apple9_compute_launch_params(struct agx_apple9_launch_parameters *out,
                             const struct agx_device *dev,
                             const struct agx_apple9_compute_profile *profile,
                             uint64_t preamble_address)
{
   if (!apple9_compute_profile_valid(profile))
      return false;

   struct agx_apple9_launch_parameters params = {
      .shader_base = dev->shader_base,
      .publication_count = profile->publication_count,
      .preamble_address = preamble_address,
      .g17g = agx_is_apple10(dev),
   };
   params.resource_count =
      profile->abi == AGX_APPLE9_COMPUTE_ABI_DESCRIPTOR_TABLES
         ? AGX_APPLE9_GRAPHICS_ROOT_WORDS / 2 - 1
         : profile->resource_binding_count;
   params.threadgroup_memory_bytes = profile->required_threadgroup_memory_bytes;
   if (profile->scratch_size) {
      params.frame_extent_a = profile->scratch_size;
      params.frame_extent_b = profile->scratch_size;
   }
   params.frame_extent_a = MAX2(params.frame_extent_a, profile->atomic_frame_size);
   *out = params;
   return true;
}

/* G17G u2:u3. Descriptors in the USC aperture (textures == shader_base)
 * store through the device PBE heap; meta helpers with their own small
 * texture table keep their PBEs in it. */
static uint64_t
apple10_pbe_root(const struct agx_device *dev, uint64_t textures)
{
   if (!textures)
      textures = dev->shader_base;
   if (textures == dev->shader_base && dev->g17g_pbe_base)
      return dev->g17g_pbe_base;
   return textures;
}

static bool
apple9_build_compute_launch(uint8_t *out, const struct agx_device *dev,
                            uint64_t launch_address, uint64_t resource_address,
                            const uint32_t *root_words, uint32_t main_offset,
                            const struct agx_apple9_compute_profile *profile,
                            uint64_t preamble_address, uint64_t rt_te_va,
                            size_t *length_out)
{
   struct agx_apple9_launch_parameters params;
   if ((!agx_is_apple10(dev) &&
        main_offset < AGX_APPLE9_ENTRY_HEADER_SIZE + AGX_APPLE9_ENTRY_CODE_OFFSET) ||
       !apple9_compute_launch_params(&params, dev, profile, preamble_address))
      return false;
   params.entry_offset = main_offset;
   params.resource_table = resource_address;
   params.launch_address = launch_address;
   params.root_words = root_words;
   if (profile->uses_rt && rt_te_va) {
      params.rt_tables_va = dev->g17g_rt_tables_va;
      params.rt_te_va = rt_te_va;
      params.rt_as_id = 0;
      params.rt_instanced = profile->rt_instanced;
      params.publication_count = MAX2(params.publication_count, 6u);
   }
   return agx_apple9_launch_build_len(
      out, AGX_APPLE9_COMPUTE_LAUNCH_SIZE, AGX_APPLE9_LAUNCH_COMPUTE, &params,
      length_out);
}

static bool apple9_build_body_entry(uint8_t *out, uint64_t entry,
                                    uint64_t body);

void
agx_apple9_initialize_entries(struct agx_device *dev)
{
   uint8_t header[AGX_APPLE9_ENTRY_HEADER_SIZE];
   memset(header, 0, AGX_APPLE9_ENTRY_HEADER_SIZE);
   apple9_put_u32(header, AGX_APPLE9_ENTRY_HEADER_SIZE);
   for (unsigned offset = 0x40; offset < AGX_APPLE9_ENTRY_HEADER_SIZE; offset += 2)
      apple9_put_u16(header + offset, 0x0006);
   apple9_fill_helper_table(header, 0x100, 10);
   apple9_fill_helper_table(header, 0x200, 10);
   agx_apple9_entry_write(dev, 0, header, AGX_APPLE9_ENTRY_HEADER_SIZE);
}

/* The launch target addresses entries in a few megabytes, room for about
 * 43k shader bodies. Draw-time variants can exceed that over a session, so
 * entries are only fixed while a recording that may encode them is alive:
 * the device's pin hook ties the body to the recording's lifetime. When the
 * arena is full, free the least recently pinned unpinned entries. No live
 * recording, and hence no pending batch, encodes them; their bodies get a new
 * entry on their next use. Launch records cached by content cannot alias a
 * recycled entry, since they also encode the body's preamble address.
 */
static void
apple9_evict_entries(struct agx_device *dev)
{
   const unsigned target =
      AGX_APPLE9_ENTRY_ARENA_SIZE / AGX_APPLE9_ENTRY_BLOCK_SIZE / 4;
   unsigned freed = 0;
   list_for_each_entry_safe(struct agx_shader_body, body,
                            &dev->apple9_entry_lru, entry_link) {
      if (freed == target)
         break;
      if (body->entry_pins || body->entry_fixed)
         continue;
      util_vma_heap_free(&dev->apple9_entry_heap,
                         body->entry_offset - AGX_APPLE9_ENTRY_CODE_OFFSET,
                         AGX_APPLE9_ENTRY_BLOCK_SIZE);
      body->entry_offset = 0;
      list_del(&body->entry_link);
      ++freed;
   }
}

static uint32_t
apple9_shader_entry(struct agx_device *dev, void *allocator,
                    struct agx_shader_body *body, bool compute)
{
   simple_mtx_lock(&dev->apple9_entry_lock);
   if (allocator && dev->apple9_pin_entry) {
      if (!dev->apple9_pin_entry(allocator, body)) {
         simple_mtx_unlock(&dev->apple9_entry_lock);
         return 0;
      }
   } else {
      body->entry_fixed = true;
   }
   uint32_t entry = body->entry_offset;
   if (entry) {
      list_move_to(&body->entry_link, &dev->apple9_entry_lru);
   } else {
      uint32_t block = util_vma_heap_alloc(&dev->apple9_entry_heap,
                                          AGX_APPLE9_ENTRY_BLOCK_SIZE,
                                          AGX_APPLE9_ENTRY_ALIGNMENT);
      if (!block) {
         apple9_evict_entries(dev);
         block = util_vma_heap_alloc(&dev->apple9_entry_heap,
                                     AGX_APPLE9_ENTRY_BLOCK_SIZE,
                                     AGX_APPLE9_ENTRY_ALIGNMENT);
      }
      if (block) {
         uint32_t end_B = block + AGX_APPLE9_ENTRY_BLOCK_SIZE;
         bool need_back = false;
         for (unsigned i = 0; i * AGX_APPLE9_ENTRY_CHUNK_SIZE < end_B; ++i) {
            if (!dev->apple9_entry_chunks[i]) {
               need_back = true;
               break;
            }
         }
         if (need_back) {
            /* Never allocate/bind entry chunks under apple9_entry_lock:
             * agx_bo_unreference nests bo_map_lock -> apple9_entry_lock.
             * body is already pinned/fixed so it stays alive while unlocked. */
            simple_mtx_unlock(&dev->apple9_entry_lock);
            bool backed = agx_apple9_entry_back(dev, end_B);
            simple_mtx_lock(&dev->apple9_entry_lock);
            if (!backed) {
               util_vma_heap_free(&dev->apple9_entry_heap, block,
                                  AGX_APPLE9_ENTRY_BLOCK_SIZE);
               block = 0;
            } else if (body->entry_offset) {
               util_vma_heap_free(&dev->apple9_entry_heap, block,
                                  AGX_APPLE9_ENTRY_BLOCK_SIZE);
               block = 0;
               entry = body->entry_offset;
               list_move_to(&body->entry_link, &dev->apple9_entry_lru);
            }
         }
      }
      if (block) {
         entry = block + AGX_APPLE9_ENTRY_CODE_OFFSET;
         uint8_t bytes[AGX_APPLE9_ENTRY_BLOCK_SIZE];
         memset(bytes, 0, AGX_APPLE9_ENTRY_BLOCK_SIZE);
         apple9_put_u32(bytes, AGX_APPLE9_ENTRY_BLOCK_SIZE);
         if (compute) {
            util_call_once(&apple9_compute_helpers_once,
                           apple9_initialize_compute_helpers);
            memcpy(bytes + 0x40, apple9_compute_constant, 0x40);
         }
         bool built = body->tail_addr
            ? agx_apple9_build_linked_entry(
                 bytes + AGX_APPLE9_ENTRY_CODE_OFFSET,
                 dev->shader_base + entry, body->addr,
                 body->mid_addr ? body->mid_addr : body->tail_addr,
                 body->mid_addr ? body->tail_addr : 0)
            : apple9_build_body_entry(bytes + AGX_APPLE9_ENTRY_CODE_OFFSET,
                                      dev->shader_base + entry, body->addr);
         if (built) {
            agx_apple9_entry_write(dev, block, bytes,
                                   AGX_APPLE9_ENTRY_BLOCK_SIZE);
            body->entry_offset = entry;
            list_addtail(&body->entry_link, &dev->apple9_entry_lru);
         } else {
            util_vma_heap_free(&dev->apple9_entry_heap, block,
                               AGX_APPLE9_ENTRY_BLOCK_SIZE);
            entry = 0;
         }
      }
   }
   simple_mtx_unlock(&dev->apple9_entry_lock);
   return entry;
}

static uint32_t
apple9_direct_shader_entry(struct agx_device *dev, void *allocator,
                           struct agx_shader_body *body)
{
   if (body->mid_addr || body->tail_addr ||
       body->addr < dev->shader_base || (body->addr & 63) ||
       body->addr - dev->shader_base > UINT32_MAX)
      return 0;

   /* A shader body in the shared executable arena must stay pinned through
    * submission even when the launch addresses it directly without a
    * trampoline. */
   if (allocator && dev->apple9_pin_entry) {
      simple_mtx_lock(&dev->apple9_entry_lock);
      bool pinned = dev->apple9_pin_entry(allocator, body);
      simple_mtx_unlock(&dev->apple9_entry_lock);
      if (!pinned)
         return 0;
   }

   return (uint32_t)(body->addr - dev->shader_base);
}

bool
agx_apple9_prepare_compute_dispatch_alloc(
   struct agx_device *dev, void *allocator,
   struct agx_ptr (*alloc)(void *, size_t, size_t),
   struct agx_shader_body *body,
   const struct agx_apple9_compute_profile *profile, const uint64_t *resources,
   unsigned resource_count, uint64_t textures, uint64_t samplers,
   const struct agx_apple9_compute_geometry *geometry,
   uint64_t preamble_address, uint64_t *launch_address)
{
   if (!resources || !geometry || !launch_address ||
       !apple9_compute_profile_valid(profile) ||
       resource_count != profile->resource_binding_count ||
       !!preamble_address != !!profile->preamble_size)
      return false;

   const bool apple10 = agx_is_apple10(dev);
   uint32_t entry = apple10
                       ? apple9_direct_shader_entry(dev, allocator, body)
                       : apple9_shader_entry(dev, allocator, body, true);
   if (!entry)
      return false;

   const size_t record_size = AGX_APPLE9_COMPUTE_SUPERSET_RESOURCE_STRIDE;
   /* The launch materializes its root words from the record's head. */
   struct agx_apple9_launch_parameters lp;
   if (!apple9_compute_launch_params(&lp, dev, profile,
                                     apple10 ? 0 : preamble_address) ||
       4 * agx_apple9_compute_root_words(lp.resource_count) > record_size)
      return false;
   struct agx_ptr record = alloc(allocator, record_size, 64);
   if (!record.cpu)
      return false;
   memset(record.cpu, 0, record_size);
   if (!agx_apple9_build_compute_geometry_fields(record.cpu, record_size,
                                                record.gpu, geometry))
      return false;
   if (profile->abi == AGX_APPLE9_COMPUTE_ABI_DESCRIPTOR_TABLES) {
      struct agx_ptr table = alloc(allocator, resource_count * 8, 64);
      if (!table.cpu)
         return false;
      memcpy(table.cpu, resources, resource_count * 8);
      uint64_t roots[AGX_APPLE9_GRAPHICS_ROOT_WORDS / 2] = {
         textures, samplers,
         table.gpu,
         apple9_get_u64(record.cpu), AGX_APPLE9_COMPUTE_SHARED_ROOT, 0,
      };
      if (apple10) {
         /* G17G fixed table-base uniforms: u0:u1 textures, u2:u3 storage
          * PBEs (the device PBE heap for USC-aperture descriptors, whose
          * index window is only 2^16 entries), u4:u5 samplers, root 5
          * buffer table. */
         roots[1] = apple10_pbe_root(dev, textures);
         roots[2] = samplers;
         roots[AGX_APPLE9_G17G_BUFFER_TABLE_ROOT] = table.gpu;
      }
      memcpy(record.cpu, roots, sizeof(roots));
   } else {
      for (unsigned i = 0; i < resource_count; i++)
         apple9_put_u64((uint8_t *)record.cpu +
                          (AGX_APPLE9_COMPUTE_VISIBLE_ARGUMENT_BASE + i) * 8,
                       resources[i]);
   }

   /* G17G cannot branch from the launch to the preamble: copy the setup over
    * the launch's trailing STOP so it falls through and ends in its own STOP. */
   const bool inline_setup = apple10 && preamble_address;
   const uint8_t *setup = NULL;
   if (inline_setup) {
      struct agx_bo *pbo = body->preamble_bo ? body->preamble_bo : body->bo;
      if (!pbo)
         return false;
      const uint64_t bo_va = pbo->va->addr;
      if (preamble_address < bo_va ||
          preamble_address - bo_va > pbo->size ||
          profile->preamble_size > pbo->size - (preamble_address - bo_va))
         return false;
      const uint8_t *binary = agx_bo_map(pbo);
      if (!binary)
         return false;
      setup = binary + (preamble_address - bo_va);
   }

   const size_t setup_size = inline_setup ? profile->preamble_size : 0;
   const size_t alloc_size =
      ALIGN_POT(AGX_APPLE9_COMPUTE_LAUNCH_SIZE + setup_size, 64);
   struct agx_ptr launch = alloc(allocator, alloc_size, 64);
   if (!launch.cpu)
      return false;
   if (setup_size)
      memset(launch.cpu, 0, alloc_size);
   uint64_t rt_te_va = 0;
   if (apple10 && profile->uses_rt) {
      struct agx_ptr te = alloc(allocator, 64, 64);
      if (!te.cpu)
         return false;
      memset(te.cpu, 0, 64);
      rt_te_va = te.gpu;
   }
   size_t len = 0;
   if (!apple9_build_compute_launch(launch.cpu, dev, launch.gpu, record.gpu,
                                    record.cpu, entry, profile,
                                    inline_setup ? 0 : preamble_address,
                                    rt_te_va, &len))
      return false;
   if (inline_setup)
      memcpy((uint8_t *)launch.cpu + len - 4, setup, setup_size);
   *launch_address = launch.gpu;
   return true;
}

void
agx_apple9_set_compute_barrier(void *record, unsigned record_size)
{
   uint8_t *tail = (uint8_t *)record + record_size - 4;
   apple9_put_u32(tail, agx_apple9_compute_barrier_word(false));
}

const char *
agx_apple9_dispatch_reject_reason(
   uint64_t launch, bool indirect, uint64_t indirect_address,
   const uint32_t global[3], const uint32_t local[3],
   const struct agx_apple9_compute_profile *profile)
{
   if (!apple9_compute_abi_supported(profile))
      return "no compute ABI for the profile";
   if (launch & 0x3f)
      return "launch address not 64-byte aligned";
   if (!apple9_compute_profile_valid(profile))
      return "invalid compute profile";
   if (indirect) {
      if (!indirect_address)
         return "null indirect address";
      if (indirect_address & 3)
         return "indirect address not 4-byte aligned";
   } else if (!global) {
      return "no grid";
   }
   if (!local)
      return "no local size";
   uint64_t threads = 1;
   for (unsigned d = 0; d < 3; ++d) {
      if (!indirect && !global[d])
         return "zero grid axis";
      if (!local[d])
         return "zero local axis";
      if (!profile->variable_local_size && local[d] != profile->local_size[d])
         return "local size differs from the compiled one";
      if (local[d] > 1024 / threads)
         return "more than 1024 threads per workgroup";
      threads *= local[d];
   }
   return NULL;
}

bool
agx_apple9_emit_direct_dispatch(
   void *out, uint64_t launch, const uint32_t global[3],
   const uint32_t local[3], const struct agx_apple9_compute_profile *profile,
   bool barrier)
{
   if (!out ||
       agx_apple9_dispatch_reject_reason(launch, false, 0, global, local, profile))
      return false;

   uint8_t *record = out;
   uint64_t shader = ((launch >> 6) & 0xffffffffull) |
                     ((0x40000000ull | (launch >> 40)) << 32);
   apple9_put_u32(record + 0x00, APPLE9_CDM_CONFIG);
   apple9_put_u32(record + 0x04, profile->uses_rt ? APPLE9_CDM_CONSTANT_RT : APPLE9_CDM_CONSTANT);
   apple9_put_u64(record + 0x08, shader);
   for (unsigned i = 0; i < 3; ++i) {
      apple9_put_u32(record + 0x10 + (i * 4), global[i]);
      apple9_put_u32(record + 0x1c + (i * 4), local[i]);
   }
   if (barrier)
      apple9_put_u32(record + 0x28, APPLE9_CDM_TAIL);
   return true;
}

bool
agx_apple9_emit_indirect_dispatch(
   void *out, uint64_t launch, uint64_t indirect, const uint32_t local[3],
   bool indirect_local, const struct agx_apple9_compute_profile *profile,
   bool barrier)
{
   if (!out ||
       agx_apple9_dispatch_reject_reason(launch, true, indirect, NULL, local,
                                         profile))
      return false;

   uint8_t *record = out;
   uint64_t shader = ((launch >> 6) & 0xffffffffull) |
                     ((0x40000000ull | (launch >> 40)) << 32);
   apple9_put_u32(record + 0x00, APPLE9_CDM_CONFIG |
                  (indirect_local ? 0x10000000 : 0x08000000));
   apple9_put_u32(record + 0x04, profile->uses_rt ? APPLE9_CDM_CONSTANT_RT : APPLE9_CDM_CONSTANT);
   apple9_put_u64(record + 0x08, shader);
   /* Native Apple9 indirect CDM stores the pointer halves high then low. */
   apple9_put_u32(record + 0x10, indirect >> 32);
   apple9_put_u32(record + 0x14, indirect);
   /* Mode 2 reads six words: thread counts followed by local sizes. Mode 1
    * reads three workgroup counts and takes local sizes from this command. */
   if (!indirect_local) {
      for (unsigned d = 0; d < 3; ++d)
         apple9_put_u32(record + 0x18 + d * 4, local[d]);
   }
   if (barrier)
      apple9_put_u32(record + (indirect_local ? 0x18 : 0x24), APPLE9_CDM_TAIL);
   return true;
}

void
agx_apple9_set_null_texture(void *out)
{
   /* 1x1 twiddled R8 1D texture on the zero page with 0000 swizzle. */
   const uint32_t w0 = ((uint32_t)AGX_LAYOUT_TWIDDLED << 4) |
                       ((uint32_t)AGX_CHANNEL_0 << 16) |
                       ((uint32_t)AGX_CHANNEL_0 << 19) |
                       ((uint32_t)AGX_CHANNEL_0 << 22) |
                       ((uint32_t)AGX_CHANNEL_0 << 25);
   uint64_t address = AGX_ZERO_PAGE_ADDRESS >> 4;
   memset(out, 0, AGX_APPLE9_TEXTURE_TABLE_STRIDE);
   memcpy(out, &w0, sizeof(w0));
   memcpy((uint8_t *)out + 8, &address, sizeof(address));
}

void
agx_apple9_set_null_pbe(void *out)
{
   /* 1x1 twiddled R8 2D view of the RW scratch page so an unchecked native
    * IMAGE_WRITE to a nullDescriptor discards safely. */
   const uint32_t w0 = (uint32_t)AGX_TEXTURE_DIMENSION_2D |
                       ((uint32_t)AGX_LAYOUT_TWIDDLED << 4);
   uint64_t address = AGX_SCRATCH_PAGE_ADDRESS >> 4;
   memset(out, 0, AGX_APPLE9_TEXTURE_TABLE_STRIDE);
   memcpy(out, &w0, sizeof(w0));
   memcpy((uint8_t *)out + 8, &address, sizeof(address));
}

bool
agx_apple9_pack_texture(void *out, enum agx_chip chip,
                        const struct agx_apple9_texture_desc *desc)
{
   if ((desc->address & 15) || (desc->address >> 48) ||
       !desc->width || desc->width > 16384 ||
       !desc->height || desc->height > 16384 ||
       desc->first_level > 15 || desc->last_level > 15)
      return false;

   if (desc->dimension == AGX_TEXTURE_DIMENSION_3D &&
       (!desc->depth || desc->depth > AGX_APPLE9_MAX_3D_TEXTURE_DIMENSION))
      return false;

   if (desc->layout != AGX_LAYOUT_LINEAR &&
       desc->layout != AGX_LAYOUT_TWIDDLED &&
       desc->layout != AGX_LAYOUT_GPU)
      return false;

   if (desc->mode != AGX_IMAGE_MODE_NORMAL &&
       desc->mode != AGX_IMAGE_MODE_SPARSE)
      return false;

   if (desc->compressed &&
       (desc->layout == AGX_LAYOUT_LINEAR || !desc->acceleration_buffer ||
        (desc->acceleration_buffer & 15) || (desc->acceleration_buffer >> 48)))
      return false;

   bool array = desc->dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY ||
                desc->dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED ||
                desc->dimension == AGX_TEXTURE_DIMENSION_1D_ARRAY ||
                desc->dimension == AGX_TEXTURE_DIMENSION_CUBE_ARRAY;
   bool ms = desc->dimension == AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED ||
             desc->dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED;

   if (desc->layout == AGX_LAYOUT_LINEAR) {
      if (desc->depth > 1 || (desc->linear_stride_B & 15) ||
          desc->linear_stride_B > AGX_APPLE9_MAX_TEXTURE_LINEAR_STRIDE)
         return false;
   } else if (array && (!desc->depth || desc->depth > 16384)) {
      return false;
   }

   uint8_t *descriptor = out;
   memset(descriptor, 0, AGX_APPLE9_TEXTURE_TABLE_STRIDE);

   uint32_t w = desc->width - 1;
   uint32_t h = desc->height - 1;
   const bool samples4 = ms && desc->samples == 4;
   uint32_t words[2];
   words[0] = ((uint32_t)desc->dimension & 0xfu) |
              (((uint32_t)desc->layout & 0x3u) << 4) |
              (((uint32_t)desc->channels & 0x7fu) << 6) |
              (((uint32_t)desc->type & 0x7u) << 13) |
              (((uint32_t)desc->swizzle[0] & 0x7u) << 16) |
              (((uint32_t)desc->swizzle[1] & 0x7u) << 19) |
              (((uint32_t)desc->swizzle[2] & 0x7u) << 22) |
              (((uint32_t)desc->swizzle[3] & 0x7u) << 25) |
              ((w & 0xfu) << 28);
   if (agx_chip_is_apple10(chip)) {
      /* G17G: width-1 is 15 bits (bits 28..42) and height-1 starts at bit 43.
       * samples4, unk_mipmapped, and compressed shift up by 2 bits (26/28/29).
       * Bit 30 selects sparse page-table mode; see the address below. */
      words[1] = (w >> 4) | (h << 11) | ((uint32_t)samples4 << 26) |
                 ((uint32_t)desc->unk_mipmapped << 28) |
                 ((uint32_t)desc->compressed << 29) |
                 ((uint32_t)(desc->mode == AGX_IMAGE_MODE_SPARSE) << 30);
   } else {
      words[1] = (w >> 4) | (h << 10) | ((uint32_t)samples4 << 24) |
                 ((uint32_t)desc->unk_mipmapped << 26) |
                 ((uint32_t)desc->compressed << 27) |
                 ((uint32_t)desc->mode << 28);
   }
   memcpy(descriptor, words, sizeof(words));

   uint64_t address = desc->address >> 4;
   /* G17G sparse mode: the low two bits of the (folio-aligned) page-table
    * address select the sparse page size as 4 KiB << (2 * code), measured on
    * silicon (0: 4 KiB, 1: 16 KiB, 2: 64 KiB). AIL pages are 16 KiB. */
   if (agx_chip_is_apple10(chip) && desc->mode == AGX_IMAGE_MODE_SPARSE) {
      assert((address & 3) == 0);
      address |= AGX_G17G_SPARSE_PAGE_16K;
   }
   if (desc->layout == AGX_LAYOUT_LINEAR) {
      uint32_t stride_q =
         desc->linear_stride_B >= 16 ? (desc->linear_stride_B - 16) >> 4 : 0;
      address |= (uint64_t)stride_q << 46;
   } else {
      if (array || desc->dimension == AGX_TEXTURE_DIMENSION_3D)
         address |= (uint64_t)(desc->depth - 1) << 46;
      address |= (uint64_t)desc->page_aligned_layers << 62;
   }
   address |= (uint64_t)(desc->unk_mipmapped || desc->compressed) << 63;
   address |= (uint64_t)desc->srgb << 44;
   address |= (uint64_t)desc->srgb_2_channel << 45;
   memcpy(descriptor + 8, &address, sizeof(address));

   if (desc->compressed) {
      uint64_t metadata = desc->acceleration_buffer >> 4;
      memcpy(descriptor + 16, &metadata, sizeof(metadata));
   }
   descriptor[21] |= desc->first_level << 4;
   descriptor[22] = desc->last_level;
   return true;
}

bool
agx_apple9_pack_sampler(void *out, const struct agx_apple9_sampler_desc *desc,
                        const uint32_t *border)
{
   if (desc->magnify > AGX_FILTER_LINEAR || desc->minify > AGX_FILTER_LINEAR ||
       desc->mip_filter > AGX_MIP_FILTER_LINEAR ||
       desc->wrap_s > AGX_WRAP_MIRRORED_CLAMP_TO_EDGE ||
       desc->wrap_t > AGX_WRAP_MIRRORED_CLAMP_TO_EDGE ||
       desc->wrap_r > AGX_WRAP_MIRRORED_CLAMP_TO_EDGE)
      return false;

   unsigned anisotropy = util_logbase2(
      util_next_power_of_two(CLAMP(desc->max_anisotropy, 1u, 16u)));
   uint32_t max_lod = agx_pack_lod(desc->max_lod);
   uint32_t min_lod = MIN2(agx_pack_lod(desc->min_lod), max_lod);

   uint32_t words[2] = {
      min_lod | (max_lod << 10) | (anisotropy << 20) |
         ((uint32_t)(desc->magnify == AGX_FILTER_LINEAR) << 23) |
         ((uint32_t)(desc->minify == AGX_FILTER_LINEAR) << 25) |
         ((uint32_t)desc->mip_filter << 27) | ((uint32_t)desc->wrap_s << 29),
      (uint32_t)desc->wrap_t | ((uint32_t)desc->wrap_r << 3) | (1u << 7) |
         (7u << 8) | ((uint32_t)desc->border_colour << 29) |
         ((uint32_t)desc->seamful_cube_maps << 31),
   };
   if (desc->compare_enable) {
      static const uint16_t comparisons[] = {
         [AGX_COMPARE_FUNC_LEQUAL] = 0x400,
         [AGX_COMPARE_FUNC_GEQUAL] = 0x480,
         [AGX_COMPARE_FUNC_LESS] = 0x500,
         [AGX_COMPARE_FUNC_GREATER] = 0x580,
         [AGX_COMPARE_FUNC_EQUAL] = 0x600,
         [AGX_COMPARE_FUNC_NOT_EQUAL] = 0x680,
         [AGX_COMPARE_FUNC_ALWAYS] = 0x700,
         [AGX_COMPARE_FUNC_NEVER] = 0x780,
      };
      words[1] = (words[1] & ~0x780u) | comparisons[desc->compare_func];
   }

   memset(out, 0, AGX_APPLE9_SAMPLER_TABLE_STRIDE);
   memcpy(out, words, sizeof(words));
   if (desc->border_colour == AGX_BORDER_COLOUR_CUSTOM && border)
      memcpy((uint8_t *)out + 8, border, 4 * sizeof(uint32_t));
   return true;
}

/* Texel fetches return zero outside the image, as image robustness
 * requires: clamp every axis to the transparent black border.
 */
void
agx_apple9_pack_fetch_sampler(void *out)
{
   const struct agx_apple9_sampler_desc desc = {
      .minify = AGX_FILTER_NEAREST,
      .magnify = AGX_FILTER_NEAREST,
      .mip_filter = AGX_MIP_FILTER_NEAREST,
      .wrap_s = AGX_WRAP_CLAMP_TO_BORDER,
      .wrap_t = AGX_WRAP_CLAMP_TO_BORDER,
      .wrap_r = AGX_WRAP_CLAMP_TO_BORDER,
      .min_lod = 0.0f,
      .max_lod = 14.0f,
      .max_anisotropy = 1,
   };
   bool ok = agx_apple9_pack_sampler(out, &desc, NULL);
   assert(ok);
   (void)ok;
}

void
agx_apple9_pack_reload_sampler(void *out)
{
   const struct agx_apple9_sampler_desc desc = {
      .minify = AGX_FILTER_NEAREST,
      .magnify = AGX_FILTER_NEAREST,
      .mip_filter = AGX_MIP_FILTER_NEAREST,
      .wrap_s = AGX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = AGX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = AGX_WRAP_CLAMP_TO_EDGE,
      .min_lod = 0.0f,
      .max_lod = 14.0f,
      .max_anisotropy = 1,
   };
   bool ok = agx_apple9_pack_sampler(out, &desc, NULL);
   assert(ok);
   (void)ok;
}

#define APPLE9_CF_BINDINGS_SIZE AGX_APPLE9_CF_BINDINGS_SIZE
/* One binding per user scalar in the worst case, then 1/W, primitive ID,
 * Z, point coordinates, two barycentric pairs, per-vertex inputs, hardware
 * 0xd0 per-primitive (PrimID + PrimHandle), optional epilog Z, and optional
 * cull (up to 8) + line-stipple (5) prolog scalars. */
static_assert(4 + 4 * (AGX_APPLE9_MAX_VARYING_COMPONENTS + 1 + 1 + 1 + 1 + 2 +
                       AGX_APPLE9_MAX_PER_VERTEX + 2 + 1 + 8 + 5) <= APPLE9_CF_BINDINGS_SIZE,
              "coefficient table must fit its worst-case bindings");

static unsigned
apple9_cf_binding_count(unsigned components)
{
   return 1 + DIV_ROUND_UP(components, 4);
}

static unsigned
apple9_provoking_vertex(unsigned primitive, bool first)
{
   return first ? (primitive == AGX_PRIMITIVE_TRIANGLE_FAN ? 1 : 0) : 2;
}

static unsigned
apple9_build_cf_bindings(uint8_t *table,
                         const struct agx_apple9_varying_layout *vs_varyings,
                         unsigned vertex_primitive_components,
                         unsigned components,
                         struct agx_apple9_interp_mask linear_mask,
                         struct agx_apple9_interp_mask flat_mask,
                         unsigned provoking_vertex, bool reads_z, bool reads_point_coord,
                         bool reads_primitive_id,
                         const struct agx_apple9_render_stage *fragment)
{
   const enum agx_shade_model flat_shade =
      provoking_vertex == 1 ? AGX_SHADE_MODEL_FLAT_VERTEX_1
      : provoking_vertex == 0 ? AGX_SHADE_MODEL_FLAT_VERTEX_0
                              : AGX_SHADE_MODEL_FLAT_VERTEX_2;
   assert(components <= AGX_APPLE9_MAX_VARYING_COMPONENTS);
   memset(table, 0, APPLE9_CF_BINDINGS_SIZE);
   const bool any_reads_z = reads_z || fragment->epilog_z_cf_index > 0;
   const bool has_prim_handle = vertex_primitive_components > 0;
   unsigned prim_handle_vs_idx = 0;
   if (has_prim_handle) {
      const struct agx_apple9_varying_layout *src_layout =
         vs_varyings ? vs_varyings : &fragment->varyings;
      for (unsigned slot = 0; slot < ARRAY_SIZE(src_layout->mask); ++slot) {
         if (src_layout->group[slot] < 2)
            prim_handle_vs_idx += util_bitcount(src_layout->mask[slot]);
      }
   }
   unsigned extra = 2 * util_bitcount(fragment->barycentric_mask) +
                    fragment->per_vertex_count +
                    2 * fragment->reads_mesh_primitive_outputs;
   unsigned cf_slots = components + 1 + reads_z + 2 * reads_point_coord +
                       reads_primitive_id + extra;
   unsigned vs_slots =
      (vs_varyings ? vs_varyings->count : components) + has_prim_handle + 1 +
      any_reads_z;
   /* Coefficient zero is 1/W. Keep stable scalar indices across all modes. */
   apple9_put_u32(table + 4, 0x0c);
   unsigned binding = 1;
   uint8_t fs_locs[AGX_APPLE9_MAX_VARYING_COMPONENTS];
   uint8_t fs_comps[AGX_APPLE9_MAX_VARYING_COMPONENTS];
   unsigned fs_count = 0;
   if (vs_varyings) {
      fs_count = agx_apple9_varying_slots(&fragment->varyings, fs_locs, fs_comps);
      assert(fs_count == components);
   }
   for (unsigned start = 0; start < components; ++binding) {
      unsigned shade = agx_apple9_interp_mask_test(flat_mask, start)
                          ? flat_shade
                       : agx_apple9_interp_mask_test(linear_mask, start) ? 3
                                                                         : 7;
      if (vs_varyings) {
         int vs_idx = agx_apple9_varying_index(vs_varyings, fs_locs[start],
                                               fs_comps[start]);
         if (vs_idx < 0) {
            if (fs_locs[start] == VARYING_SLOT_PRIMITIVE_ID &&
                fs_comps[start] == 0) {
               /* Producer does not export gl_PrimitiveID: bind hardware-generated
                * rasterizer primitive ID (0x60) at this exact CF slot. */
               apple9_put_u32(table + 4 + binding * 4,
                              0x60 | ((start + 1) << 16));
               ++start;
               continue;
            }
            /* Unwritten user varying: undefined in Vulkan. Bind source 0 (1/W)
             * linearly so the coefficient stays valid without reading past the
             * vertex shader's UVS export range. */
            apple9_put_u32(table + 4 + binding * 4, 0x0c | ((start + 1) << 16));
            ++start;
            continue;
         }
         unsigned shift =
            (has_prim_handle && (unsigned)vs_idx >= prim_handle_vs_idx) ? 1u : 0u;
         unsigned count = 1;
         while (count < 4 && start + count < components) {
            unsigned next = start + count;
            unsigned next_shade =
               agx_apple9_interp_mask_test(flat_mask, next)      ? flat_shade
               : agx_apple9_interp_mask_test(linear_mask, next) ? 3
                                                                 : 7;
            int next_vs = agx_apple9_varying_index(vs_varyings, fs_locs[next],
                                                   fs_comps[next]);
            unsigned next_shift =
               (has_prim_handle && next_vs >= 0 &&
                (unsigned)next_vs >= prim_handle_vs_idx)
                  ? 1u : 0u;
            if (next_shade != shade || next_vs != vs_idx + (int)count ||
                next_shift != shift)
               break;
            ++count;
         }
         unsigned src = (unsigned)vs_idx + shift + 1 + any_reads_z;
         unsigned dst = start + 1;
         apple9_put_u32(table + 4 + binding * 4,
                        (count - 1) | (shade << 2) | (src << 8) | (dst << 16));
         start += count;
         continue;
      }
      unsigned shift =
         (has_prim_handle && start >= prim_handle_vs_idx) ? 1u : 0u;
      unsigned count = 1;
      while (count < 4 && start + count < components) {
         unsigned next = start + count;
         unsigned next_shade = agx_apple9_interp_mask_test(flat_mask, next)
                                  ? flat_shade
                               : agx_apple9_interp_mask_test(linear_mask, next) ? 3
                                                                    : 7;
         unsigned next_shift =
            (has_prim_handle && next >= prim_handle_vs_idx) ? 1u : 0u;
         if (next_shade != shade || next_shift != shift)
            break;
         ++count;
      }
      unsigned base = start + 1;
      apple9_put_u32(table + 4 + binding * 4,
                     (count - 1) | (shade << 2) |
                        ((base + shift + any_reads_z) << 8) | (base << 16));
      start += count;
   }
   if (reads_primitive_id) {
      /* Rasterizer-generated scalar; independent of the provoking vertex. */
      apple9_put_u32(table + 4 + binding++ * 4,
                     0x60 | ((components + 1) << 16));
   }
   if (reads_z) {
      /* Public CF source=FRAGCOORD_Z, linear, source slot one. Keep user
       * coefficient indices stable and append the depth coefficient. */
      apple9_put_u32(table + 4 + binding++ * 4,
                     0x12c | ((components + 1 + reads_primitive_id) << 16));
   }
   if (reads_point_coord) {
      /* Two linear coefficients generated by the point rasterizer. */
      apple9_put_u32(table + 4 + binding++ * 4,
                     0x4d | ((components + 1 + reads_primitive_id + reads_z) << 16));
   }
   unsigned coefficient = components + 1 + reads_primitive_id + reads_z +
                          2 * reads_point_coord;
   /* Barycentric weights of vertices 0 and 1: source 5 with the perspective
    * (7) or linear (3) shade model. */
   for (unsigned linear = 0; linear < 2; ++linear) {
      if (!(fragment->barycentric_mask & BITFIELD_BIT(linear)))
         continue;
      apple9_put_u32(table + 4 + binding++ * 4,
                     1 | ((linear ? 3 : 7) << 2) | (5 << 5) | (coefficient << 16));
      coefficient += 2;
   }
   /* Shade model 6 sets a scalar's plane terms to the raw values of vertices
    * 0, 1 and 2. */
   for (unsigned i = 0; i < fragment->per_vertex_count; ++i) {
      unsigned src_idx = fragment->per_vertex[i];
      unsigned source;
      if (vs_varyings) {
         int mapped = src_idx < fs_count
            ? agx_apple9_varying_index(vs_varyings, fs_locs[src_idx],
                                       fs_comps[src_idx])
            : -1;
         unsigned shift =
            (has_prim_handle && mapped >= 0 &&
             (unsigned)mapped >= prim_handle_vs_idx)
               ? 1u : 0u;
         source = mapped >= 0 ? (unsigned)mapped + shift + 1 + any_reads_z : 0;
      } else {
         unsigned shift =
            (has_prim_handle && src_idx >= prim_handle_vs_idx) ? 1u : 0u;
         source = src_idx + shift + 1 + any_reads_z;
      }
      apple9_put_u32(table + 4 + binding++ * 4,
                     (6 << 2) | (source << 8) | (coefficient++ << 16));
   }
   if (fragment->reads_mesh_primitive_outputs) {
      /* Hardware 0xd0 per-primitive record bindings:
       * 1) PrimID word offset: 0x60 | (flat_shade << 2)
       * 2) PrimHandle (prim_base >> 16) from flat VS slot prim_handle_vs_idx. */
      apple9_put_u32(table + 4 + binding++ * 4,
                     0x60 | (flat_shade << 2) | (coefficient++ << 16));
      uint32_t handle_word =
         has_prim_handle
            ? ((prim_handle_vs_idx + 1 + any_reads_z) << 8) |
                 (flat_shade << 2) | (coefficient++ << 16)
            : 0x0cu | (coefficient++ << 16);
      apple9_put_u32(table + 4 + binding++ * 4, handle_word);
   }
   if (fragment->epilog_z_cf_index > 0 && !reads_z) {
      apple9_put_u32(table + 4 + binding++ * 4,
                     0x12c | ((unsigned)fragment->epilog_z_cf_index << 16));
      cf_slots = MAX2(cf_slots, (unsigned)fragment->epilog_z_cf_index + 1);
   }
   if (fragment->prolog_cull_count > 0 && vs_varyings) {
      assert(fragment->prolog_cull_cf_base > 0);
      if (fragment->prolog_cull_mask) {
         int vs_idx =
            agx_apple9_varying_index(vs_varyings, VARYING_SLOT_CULL_PRIMITIVE, 0);
         unsigned shift =
            (has_prim_handle && vs_idx >= 0 &&
             (unsigned)vs_idx >= prim_handle_vs_idx) ? 1u : 0u;
         uint32_t word = vs_idx >= 0
            ? (flat_shade << 2) | (((unsigned)vs_idx + shift + 1 + any_reads_z) << 8) |
                 ((unsigned)fragment->prolog_cull_cf_base << 16)
            : 0x0cu | ((unsigned)fragment->prolog_cull_cf_base << 16);
         apple9_put_u32(table + 4 + binding++ * 4, word);
         cf_slots = MAX2(cf_slots, (unsigned)fragment->prolog_cull_cf_base + 1);
      } else {
         unsigned emitted = 0;
         for (unsigned slot = 0; slot < 2 && emitted < fragment->prolog_cull_count; ++slot) {
            unsigned loc = VARYING_SLOT_CULL_PRIMITIVE + slot;
            u_foreach_bit(c, vs_varyings->mask[loc]) {
               if (emitted >= fragment->prolog_cull_count)
                  break;
               int vs_idx = agx_apple9_varying_index(vs_varyings, loc, c);
               unsigned shift =
                  (has_prim_handle && vs_idx >= 0 &&
                   (unsigned)vs_idx >= prim_handle_vs_idx) ? 1u : 0u;
               unsigned dst = (unsigned)fragment->prolog_cull_cf_base + emitted++;
               uint32_t word = vs_idx >= 0
                  ? (3u << 2) | (((unsigned)vs_idx + shift + 1 + any_reads_z) << 8) |
                       (dst << 16)
                  : 0x0cu | (dst << 16);
               apple9_put_u32(table + 4 + binding++ * 4, word);
            }
         }
         cf_slots = MAX2(cf_slots, (unsigned)fragment->prolog_cull_cf_base +
                                      fragment->prolog_cull_count);
      }
   }
   if (fragment->prolog_line_stipple && vs_varyings) {
      assert(fragment->prolog_stipple_cf_base > 0);
      for (unsigned c = 0; c < 3; ++c) {
         int vs_idx = agx_apple9_varying_index(vs_varyings, VARYING_SLOT_TEX6, c);
         unsigned shift =
            (has_prim_handle && vs_idx >= 0 &&
             (unsigned)vs_idx >= prim_handle_vs_idx) ? 1u : 0u;
         unsigned dst = (unsigned)fragment->prolog_stipple_cf_base + c;
         uint32_t word = vs_idx >= 0
            ? (flat_shade << 2) | (((unsigned)vs_idx + shift + 1 + any_reads_z) << 8) |
                 (dst << 16)
            : 0x0cu | (dst << 16);
         apple9_put_u32(table + 4 + binding++ * 4, word);
      }
      for (unsigned c = 0; c < 2; ++c) {
         int vs_idx = agx_apple9_varying_index(vs_varyings, VARYING_SLOT_TEX7, c);
         unsigned shift =
            (has_prim_handle && vs_idx >= 0 &&
             (unsigned)vs_idx >= prim_handle_vs_idx) ? 1u : 0u;
         unsigned dst = (unsigned)fragment->prolog_stipple_cf_base + 3 + c;
         uint32_t word = vs_idx >= 0
            ? (3u << 2) | (((unsigned)vs_idx + shift + 1 + any_reads_z) << 8) |
                 (dst << 16)
            : 0x0cu | (dst << 16);
         apple9_put_u32(table + 4 + binding++ * 4, word);
      }
      cf_slots = MAX2(cf_slots, (unsigned)fragment->prolog_stipple_cf_base + 5);
   }
   apple9_put_u32(table, vs_slots | (cf_slots << 8));
   assert(4 + 4 * binding <= APPLE9_CF_BINDINGS_SIZE);
   return binding;
}

unsigned
agx_apple9_coefficients_size(const struct agx_apple9_render_stage *fragment)
{
   bool flat = fragment->apple9_flat_mask.lo || fragment->apple9_flat_mask.hi ||
               fragment->reads_mesh_primitive_outputs;
   return (flat ? 3 : 1) * AGX_APPLE9_CF_BINDINGS_STRIDE;
}

void
agx_apple9_init_coefficients(struct agx_device *dev,
                             struct agx_apple9_render_stage *fragment,
                             struct agx_ptr allocation)
{
   unsigned count =
      agx_apple9_coefficients_size(fragment) / AGX_APPLE9_CF_BINDINGS_STRIDE;
   memset(allocation.cpu, 0, count * AGX_APPLE9_CF_BINDINGS_STRIDE);
   for (unsigned pv = 0; pv < count; ++pv) {
      unsigned offset = pv * AGX_APPLE9_CF_BINDINGS_STRIDE;
      fragment->coefficient_count = apple9_build_cf_bindings(
         (uint8_t *)allocation.cpu + offset, NULL, 0,
         fragment->varying_components,
         fragment->apple9_linear_mask, fragment->apple9_flat_mask, pv,
         fragment->apple9_reads_z, fragment->reads_point_coord,
         fragment->reads_primitive_id, fragment);
      fragment->coefficients[pv] = agx_usc_addr(dev, allocation.gpu + offset);
   }
   if (count == 1)
      fragment->coefficients[1] = fragment->coefficients[2] =
         fragment->coefficients[0];
}

static void
apple9_build_direct_bind_group(uint8_t *page, unsigned varying_components)
{
   static const struct {
      uint16_t offset;
      uint32_t value;
   } g16_static[] = {
      {0x00, 0x00800000}, {0x10, 0x01000000}, {0x14, 0x00008c19},
      {0x1c, 0x0c0a0000}, {0x20, 0x00010000}, {0x30, 0x010000b4},
      {0x34, 0x00040200}, {0x38, 0x07200f00}, {0x3c, 0x0e000000},
      {0x40, 0x07200f00}, {0x44, 0x0e000000}, {0x4c, 0x02000048},
      {0x50, 0x00000200}, {0x54, 0x07e00000}, {0x58, 0x07e00000},
      {0x5c, 0x0001ffff}, {0x60, 0x00410000}, {0x68, 0x00000080},
      {0x6c, 0x00200000}, {0x70, 0x00000480},
   };

   memset(page, 0, 0x80);
   for (unsigned i = 0; i < ARRAY_SIZE(g16_static); ++i)
      apple9_put_u32(page + g16_static[i].offset, g16_static[i].value);

   assert(varying_components <= AGX_APPLE9_MAX_VARYING_COMPONENTS);
   /* Draw prep fills +0x08 (draw->coefficients), +0x14 (fragment launch), and
    * agx_apple9_build_ppp_static fills +0x18. */
   apple9_put_u32(page + 0x04,
                  0x100 | (apple9_cf_binding_count(varying_components) << 16));
   apple9_put_u32(page + 0x2c, 4 + varying_components);
}

bool
agx_apple9_build_linked_entry(uint8_t out[64], uint64_t entry, uint64_t first,
                              uint64_t second, uint64_t third)
{
   /* Call `first` (convention 0), restore the converged execution mask, then:
    * - 2-stage (`third == 0`): tail-jump `second` (34 bytes).
    * - 3-stage (`third != 0`): call `second` (conv 0), restore exec mask,
    *   tail-jump `third` (50 bytes).
    * Both fit inside the 64-byte entry code window
    * (AGX_APPLE9_ENTRY_BLOCK_SIZE - AGX_APPLE9_ENTRY_CODE_OFFSET). */
   if (!out || !first || !second || ((entry | first | second | third) & 1))
      return false;
   const uint8_t push[4] = {0x0f, 0x05, 0x54, 0x1a};
   memcpy(out, push, 4);
   unsigned pos = 4;

   int64_t call1_disp = (int64_t)first - (int64_t)(entry + pos);
   if (call1_disp < -(int64_t)UINT32_MAX || call1_disp > UINT32_MAX ||
       !agx_apple9_encode_call(out + pos, 0, call1_disp))
      return false;
   pos += 10;
   if (!agx_apple9_encode_exec_pop(out + pos, 2))
      return false;
   pos += 6;

   uint64_t tail = second;
   if (third) {
      int64_t call2_disp = (int64_t)second - (int64_t)(entry + pos);
      if (call2_disp < -(int64_t)UINT32_MAX || call2_disp > UINT32_MAX ||
          !agx_apple9_encode_call(out + pos, 0, call2_disp))
         return false;
      pos += 10;
      if (!agx_apple9_encode_exec_pop(out + pos, 2))
         return false;
      pos += 6;
      tail = third;
   }

   int64_t jmp_disp = (int64_t)tail - (int64_t)(entry + pos);
   if (jmp_disp < -(int64_t)UINT32_MAX || jmp_disp > UINT32_MAX ||
       !agx_apple9_encode_branch(out + pos, true, jmp_disp))
      return false;
   pos += 10;
   apple9_put_u32(out + pos, 0x0e);
   return true;
}

static bool
apple9_emit_tile_ctrl(uint8_t *out, size_t capacity, size_t *pos, bool access,
                      uint16_t mode)
{
   if (*pos + 6 > capacity)
      return false;
   const uint8_t bytes[6] = {
      access ? 0x87 : 0x07, 2, 0x54,
      (uint8_t)(mode & 0xff), (uint8_t)((mode >> 8) & 0xff), 0,
   };
   memcpy(out + *pos, bytes, 6);
   *pos += 6;
   return true;
}

static bool
apple9_emit_call_pop(uint8_t *out, size_t capacity, size_t *pos,
                     uint64_t code_va, uint64_t target)
{
   if (*pos + 16 > capacity)
      return false;
   int64_t disp = (int64_t)target - (int64_t)(code_va + *pos);
   if (disp < -(int64_t)UINT32_MAX || disp > UINT32_MAX ||
       !agx_apple9_encode_call(out + *pos, 0, disp))
      return false;
   *pos += 10;
   if (!agx_apple9_encode_exec_pop(out + *pos, 2))
      return false;
   *pos += 6;
   return true;
}

size_t
agx_apple9_build_linked_stub_4(uint8_t *out, size_t capacity, uint64_t code_va,
                               uint64_t first, uint64_t second, uint64_t third,
                               uint64_t fourth)
{
   if (!out || !first || !second || !third || !fourth ||
       ((code_va | first | second | third | fourth) & 1) || capacity < 66)
      return 0;

   size_t pos = 0;
   const uint8_t push[4] = {0x0f, 0x05, 0x54, 0x1a};
   memcpy(out + pos, push, 4);
   pos += 4;

   if (!apple9_emit_call_pop(out, capacity, &pos, code_va, first) ||
       !apple9_emit_call_pop(out, capacity, &pos, code_va, second) ||
       !apple9_emit_call_pop(out, capacity, &pos, code_va, third))
      return 0;

   int64_t jmp_disp = (int64_t)fourth - (int64_t)(code_va + pos);
   if (pos + 14 > capacity ||
       jmp_disp < -(int64_t)UINT32_MAX || jmp_disp > UINT32_MAX ||
       !agx_apple9_encode_branch(out + pos, true, jmp_disp))
      return 0;
   pos += 10;
   apple9_put_u32(out + pos, 0x0e);
   pos += 4;
   return pos;
}

size_t
agx_apple9_build_per_sample_trampoline_prologs(
   uint8_t *out, size_t capacity, uint64_t code_va, uint8_t samples,
   uint64_t prolog1_addr, uint64_t prolog2_addr, uint64_t main_addr,
   uint64_t epilog_addr, uint16_t tile_access_mode, bool emit_zs_release,
   bool emit_tile_fence)
{
   if (!out || !main_addr || !epilog_addr ||
       (samples != 1 && samples != 2 && samples != 4) ||
       ((code_va | prolog1_addr | prolog2_addr | main_addr | epilog_addr) & 1) ||
       (tile_access_mode != 0 && tile_access_mode != 0x600 &&
        tile_access_mode != 0x700))
      return 0;

   size_t pos = 0;
   if (pos + 4 > capacity)
      return 0;
   const uint8_t push[4] = {0x0f, 0x05, 0x54, 0x1a};
   memcpy(out + pos, push, 4);
   pos += 4;

   if (prolog1_addr &&
       !apple9_emit_call_pop(out, capacity, &pos, code_va, prolog1_addr))
      return 0;
   if (prolog2_addr &&
       !apple9_emit_call_pop(out, capacity, &pos, code_va, prolog2_addr))
      return 0;

   if (tile_access_mode &&
       !apple9_emit_tile_ctrl(out, capacity, &pos, true, tile_access_mode))
      return 0;
   if (emit_tile_fence &&
       !apple9_emit_tile_ctrl(out, capacity, &pos, true, 0x80c))
      return 0;

   for (unsigned s = 0; s < samples; ++s) {
      if (pos + 8 > capacity ||
          !agx_apple9_encode_literal32(out + pos,
                                       AGX_APPLE9_SAMPLE_MASK_ABI_REG,
                                       1u << s))
         return 0;
      pos += 8;
      if (!apple9_emit_call_pop(out, capacity, &pos, code_va, main_addr))
         return 0;
      if (pos + 8 > capacity ||
          !agx_apple9_encode_literal32(out + pos,
                                       AGX_APPLE9_SAMPLE_MASK_ABI_REG,
                                       1u << s))
         return 0;
      pos += 8;
      if (!apple9_emit_call_pop(out, capacity, &pos, code_va, epilog_addr))
         return 0;
   }

   if (emit_zs_release &&
       !apple9_emit_tile_ctrl(out, capacity, &pos, false, 1))
      return 0;
   if (emit_tile_fence &&
       !apple9_emit_tile_ctrl(out, capacity, &pos, false, 0x020c))
      return 0;

   if (pos + 4 > capacity)
      return 0;
   apple9_put_u32(out + pos, 0x0e);
   pos += 4;
   return pos;
}

size_t
agx_apple9_build_per_sample_trampoline(
   uint8_t *out, size_t capacity, uint64_t code_va, uint8_t samples,
   uint64_t prolog_addr, uint64_t main_addr, uint64_t epilog_addr,
   uint16_t tile_access_mode, bool emit_zs_release, bool emit_tile_fence)
{
   return agx_apple9_build_per_sample_trampoline_prologs(
      out, capacity, code_va, samples, prolog_addr, 0, main_addr, epilog_addr,
      tile_access_mode, emit_zs_release, emit_tile_fence);
}

static bool
apple10_emit_call_pop(uint8_t *out, size_t capacity, size_t *pos,
                      uint64_t code_va, uint64_t target)
{
   if (*pos + 14 > capacity)
      return false;
   int64_t disp = (int64_t)target - (int64_t)(code_va + *pos);
   if (disp < -(int64_t)UINT32_MAX || disp > UINT32_MAX ||
       !agx_apple10_encode_call(out + *pos, disp))
      return false;
   *pos += 10;
   if (!agx_apple10_encode_exec_pop(out + *pos, 2))
      return false;
   *pos += 4;
   return true;
}

static bool
apple10_emit_tile_ctrl(uint8_t *out, size_t capacity, size_t *pos, bool access,
                       uint16_t mode)
{
   static const uint8_t entry[6] = {0x07, 0x30, 0x00, 0x05, 0x00, 0x00};
   static const uint8_t colour_acquire[6] = {0xe7, 0x47, 0x00, 0x05, 0x00, 0x00};
   static const uint8_t colour_release[6] = {0xe7, 0x17, 0x00, 0x04, 0x00, 0x00};
   static const uint8_t zs_release[6] = {0x0f, 0x00, 0x00, 0x04, 0x00, 0x00};
   const uint8_t *bytes = NULL;
   if (access) {
      if (mode == 0x600 || mode == 0x700)
         bytes = entry;
      else if ((mode & ~0xfcu) == 0x800)
         bytes = colour_acquire;
   } else {
      if (mode == 1)
         bytes = zs_release;
      else if ((mode & ~0xfcu) == 0x200)
         bytes = colour_release;
   }
   if (!bytes || *pos + 6 > capacity)
      return false;
   memcpy(out + *pos, bytes, 6);
   *pos += 6;
   return true;
}

size_t
agx_apple10_build_linked_stub(uint8_t *out, size_t capacity, uint64_t code_va,
                              const uint64_t *stages, unsigned nstages)
{
   if (!out || !stages || nstages < 2 || nstages > 5 || (code_va & 1))
      return 0;
   for (unsigned i = 0; i < nstages; ++i) {
      if (!stages[i] || (stages[i] & 1))
         return 0;
   }
   const size_t needed = 4 + (size_t)(nstages - 1) * 14 + 10 + 4;
   if (capacity < needed)
      return 0;

   size_t pos = 0;
   agx_apple10_encode_call_push(out + pos);
   pos += 4;
   for (unsigned i = 0; i + 1 < nstages; ++i) {
      if (!apple10_emit_call_pop(out, capacity, &pos, code_va, stages[i]))
         return 0;
   }
   int64_t jmp_disp = (int64_t)stages[nstages - 1] - (int64_t)(code_va + pos);
   if (jmp_disp < -(int64_t)UINT32_MAX || jmp_disp > UINT32_MAX ||
       !agx_apple10_encode_rel_target(out + pos, 0x5e, jmp_disp))
      return 0;
   pos += 10;
   apple9_put_u32(out + pos, 0x0e);
   pos += 4;
   return pos;
}

size_t
agx_apple10_build_per_sample_trampoline_prologs(
   uint8_t *out, size_t capacity, uint64_t code_va, uint8_t samples,
   uint64_t prolog1_addr, uint64_t prolog2_addr, uint64_t main_addr,
   uint64_t epilog_addr, uint16_t tile_access_mode, bool emit_zs_release,
   bool emit_tile_fence)
{
   if (!out || !main_addr || !epilog_addr ||
       (samples != 1 && samples != 2 && samples != 4) ||
       ((code_va | prolog1_addr | prolog2_addr | main_addr | epilog_addr) & 1) ||
       (tile_access_mode != 0 && tile_access_mode != 0x600 &&
        tile_access_mode != 0x700))
      return 0;

   size_t pos = 0;
   if (pos + 4 > capacity)
      return 0;
   agx_apple10_encode_call_push(out + pos);
   pos += 4;

   if (prolog1_addr &&
       !apple10_emit_call_pop(out, capacity, &pos, code_va, prolog1_addr))
      return 0;
   if (prolog2_addr &&
       !apple10_emit_call_pop(out, capacity, &pos, code_va, prolog2_addr))
      return 0;

   if (tile_access_mode &&
       !apple10_emit_tile_ctrl(out, capacity, &pos, true, tile_access_mode))
      return 0;
   if (emit_tile_fence &&
       !apple10_emit_tile_ctrl(out, capacity, &pos, true, 0x80c))
      return 0;

   for (unsigned s = 0; s < samples; ++s) {
      if (pos + 8 > capacity ||
          !agx_apple9_encode_literal32(out + pos,
                                       AGX_APPLE9_SAMPLE_MASK_ABI_REG,
                                       1u << s))
         return 0;
      pos += 8;
      if (!apple10_emit_call_pop(out, capacity, &pos, code_va, main_addr))
         return 0;
      if (pos + 8 > capacity ||
          !agx_apple9_encode_literal32(out + pos,
                                       AGX_APPLE9_SAMPLE_MASK_ABI_REG,
                                       1u << s))
         return 0;
      pos += 8;
      if (!apple10_emit_call_pop(out, capacity, &pos, code_va, epilog_addr))
         return 0;
   }

   if (emit_zs_release &&
       !apple10_emit_tile_ctrl(out, capacity, &pos, false, 1))
      return 0;
   if (emit_tile_fence &&
       !apple10_emit_tile_ctrl(out, capacity, &pos, false, 0x020c))
      return 0;

   if (pos + 4 > capacity)
      return 0;
   apple9_put_u32(out + pos, 0x0e);
   pos += 4;
   return pos;
}

static bool
apple9_build_body_entry(uint8_t *out, uint64_t entry, uint64_t body)
{
   int64_t displacement = (int64_t)body - (int64_t)entry;
   /* Both allocations live within the same 4-GiB USC heap. Wider virtual
    * placement is outside the current entry ABI's validated domain. */
   if ((entry | body) & 1 || displacement < -(int64_t)UINT32_MAX ||
       displacement > UINT32_MAX)
      return false;
   if (!agx_apple9_encode_branch(out, true, displacement))
      return false;
   apple9_put_u32(out + 10, 0x0e); /* No active lanes: terminate. */
   return true;
}

static struct agx_shader_body *
apple9_stage_body(const struct agx_apple9_render_stage *stage)
{
   return stage->body ? stage->body : &stage->bo->apple9_body;
}

bool
agx_apple9_prepare_graphics_stage(
   struct agx_device *dev, void *allocator,
   struct agx_ptr (*alloc)(void *, size_t, size_t),
   const struct agx_apple9_render_stage *shader, bool fragment, uint64_t table,
   uint64_t textures, uint64_t samplers, unsigned tile_bytes, unsigned samples,
   uint32_t *launch)
{
   if (!shader->bo || !shader->publication_count_valid)
      return false;
   if (shader->preamble_size > AGX_APPLE9_MAX_GRAPHICS_PREAMBLE_BYTES ||
       shader->preamble_offset > shader->binary_size ||
       shader->preamble_size > shader->binary_size - shader->preamble_offset) {
      fprintf(stderr, "Apple9 draw: stage %u invalid preamble offset %u size %u in binary %zu\n",
              fragment, shader->preamble_offset, shader->preamble_size,
              (size_t)shader->binary_size);
      return false;
   }
   const bool apple10 = agx_is_apple10(dev);
   struct agx_shader_body *body = apple9_stage_body(shader);
   if (apple10 && (body->mid_addr || body->tail_addr)) {
      fprintf(stderr, "Apple10 draw: linked multi-stage shader body is not supported\n");
      return false;
   }
   uint32_t entry = apple10
                       ? apple9_direct_shader_entry(dev, allocator, body)
                       : apple9_shader_entry(dev, allocator, body, false);
   if (!entry)
      return false;

   /* The launch loads GRAPHICS_ROOT_WORDS 32-bit words. Align the following
    * launch program to 64 bytes. */
   enum { roots_size = ALIGN_POT(AGX_APPLE9_GRAPHICS_ROOT_WORDS * 4, 64) };
   const unsigned launch_size = AGX_APPLE9_GRAPHICS_LAUNCH_SIZE;
   uint32_t root_words[AGX_APPLE9_GRAPHICS_ROOT_WORDS] = {0};
   apple9_put_u64(root_words, textures);
   if (apple10) {
      /* G17G fixed table bases: u0:u1 textures, u2:u3 PBEs (inline PBEs in
       * the USC aperture use shader_base == textures; BG/EOT tile helpers
       * place PBEs in their own textures.gpu table == textures), u4:u5
       * samplers, root 5 buffer table. */
      apple9_put_u64(root_words + 2, apple10_pbe_root(dev, textures));
      apple9_put_u64(root_words + 4, samplers);
      apple9_put_u64(root_words + 2 * AGX_APPLE9_G17G_BUFFER_TABLE_ROOT, table);
   } else {
      apple9_put_u64(root_words + 2, samplers);
      apple9_put_u64(root_words + 4, table);
   }

   const size_t setup_size = apple10 ? shader->preamble_size : 0;
   const uint8_t *setup = NULL;
   if (setup_size) {
      if (shader->binary) {
         setup = shader->binary + shader->preamble_offset;
      } else {
         struct agx_bo *pbo = body->preamble_bo ? body->preamble_bo : body->bo;
         if (!pbo)
            return false;
         const uint64_t preamble_va =
            (shader->preamble_base ?: body->addr) + shader->preamble_offset;
         if (preamble_va < pbo->va->addr ||
             preamble_va - pbo->va->addr > pbo->size ||
             setup_size > pbo->size - (preamble_va - pbo->va->addr))
            return false;
         const uint8_t *binary = agx_bo_map(pbo);
         if (!binary)
            return false;
         setup = binary + (preamble_va - pbo->va->addr);
      }
   }

   const size_t state_size =
      ALIGN_POT(roots_size + launch_size + setup_size, 64);
   struct agx_ptr state = alloc(allocator, state_size, 64);
   if (!state.cpu)
      return false;
   memset(state.cpu, 0, state_size);
   memcpy(state.cpu, root_words, sizeof(root_words));

   struct agx_apple9_launch_parameters params = {
      .preamble_address = shader->preamble_size && !apple10
         ? (shader->preamble_base ?: body->addr) + shader->preamble_offset
         : 0,
      .shader_base = dev->shader_base,
      .resource_table = state.gpu,
      .entry_offset = entry,
      .publication_count = shader->publication_count,
      .frame_extent_a = MAX2(shader->scratch_size, shader->atomic_frame_size),
      .frame_extent_b = shader->scratch_size,
      .tile_bytes = fragment ? tile_bytes : 0,
      .samples = fragment ? samples : 0,
      .g17g_graphics = apple10,
      .fragment_releases_zs = fragment && shader->releases_zs,
      .launch_address = state.gpu + roots_size,
      .root_words = root_words,
   };
   uint8_t *program = (uint8_t *)state.cpu + roots_size;
   size_t len = 0;
   if (!agx_apple9_launch_build_len(
          program, launch_size,
          fragment ? AGX_APPLE9_LAUNCH_FRAGMENT : AGX_APPLE9_LAUNCH_VERTEX,
          &params, &len)) {
      fprintf(stderr,
              "Apple9 draw: stage %u launch rejected: entry=0x%x "
              "base=0x%llx roots=0x%llx launch=0x%llx preamble=0x%llx "
              "publications=%u scratch=%u tile=%u samples=%u\n",
              fragment, params.entry_offset,
              (unsigned long long)params.shader_base,
              (unsigned long long)params.resource_table,
              (unsigned long long)params.launch_address,
              (unsigned long long)params.preamble_address,
              params.publication_count, params.frame_extent_a,
              params.tile_bytes, params.samples);
      return false;
   }
   /* G17G setup falls through from root publication to its own STOP. */
   if (setup_size)
      memcpy(program + len - 4, setup, setup_size);
   *launch = agx_usc_addr(dev, state.gpu + roots_size);
   return true;
}

/* The PPP record bytes that depend only on the linked stages: header,
 * varying group counts and the direct bind group with its stage-derived bits.
 * Draw-dependent words (coefficients, coefficient count, fragment launch,
 * tile allocation, raster, depth, stencil and viewports) are applied per draw
 * on top. */
void
agx_apple9_build_ppp_static(const struct agx_apple9_render_pipeline *pipeline,
                            uint8_t out[AGX_APPLE9_PPP_STATIC_SIZE])
{
   uint8_t *ppp = out;
   memset(ppp, 0, AGX_APPLE9_PPP_STATIC_SIZE);
   apple9_put_u32(ppp, 0x10040000);
   unsigned counts[3] = {0};
   const struct agx_apple9_varying_layout *varyings = &pipeline->vertex->varyings;
   for (unsigned i = 0; i < ARRAY_SIZE(varyings->mask); ++i) {
      assert(varyings->group[i] < ARRAY_SIZE(counts));
      counts[varyings->group[i]] += util_bitcount(varyings->mask[i]);
   }
   const unsigned p_comps = pipeline->vertex->primitive_components;
   const unsigned prim_link = p_comps != 0;
   counts[1] += prim_link;
   apple9_put_u32(ppp + 4, counts[0] | (counts[1] << 8) | (counts[2] << 16));
   uint8_t *group = ppp + 0x40;
   apple9_build_direct_bind_group(group, pipeline->vertex->varying_components);
   if (pipeline->g17g) {
      /* G17G selects the varying counts with bit 20 and reads a five-word
       * block. Its draw state also binds the fixed six-word block at 0x14
       * and the 0x2c block, which holds the per-draw depth-bias (0x30/0x34)
       * and scissor (0x38/0x3c) pointers, filled per draw. */
      apple9_put_u32(ppp, 0x10100000);
      memcpy(ppp + AGX_APPLE9_G17G_PPP_FIXED,
             agx_apple9_g17g_fixed_state, sizeof(agx_apple9_g17g_fixed_state));
      apple9_put_u32(ppp + AGX_APPLE9_G17G_PPP_TILE, 0x300);
      /* G17G uses different PPP header selectors for the fragment bind,
       * outputs, and the two groups of rasterizer state. */
      apple9_put_u32(group, BITFIELD_BIT(24));
      apple9_put_u32(group + 0x1c, 0x0c280000);
      apple9_put_u32(group + 0x30, 0x020000e0);
      apple9_put_u32(group + 0x4c, 0x02000062);
      apple9_put_u32(group + 0x60, 0x00840002);
      apple9_put_u32(group + 0x6c, BITFIELD_BIT(23));
   }
   if (pipeline->fragment->apple9_reads_z ||
       pipeline->fragment->epilog_z_cf_index)
      apple9_put_u32(group + 0x20, apple9_get_u32(group + 0x20) | (1u << 21));
   if (agx_apple9_pipeline_reads_hw_prim_id(pipeline->vertex,
                                            pipeline->fragment) ||
       prim_link)
      apple9_put_u32(group + 0x68, apple9_get_u32(group + 0x68) | (1u << 12));
   if (prim_link)
      apple9_put_u32(group + 0x68, apple9_get_u32(group + 0x68) | (1u << 13));
   if (pipeline->vertex->writes_point_size) {
      apple9_put_u32(group + 0x20, apple9_get_u32(group + 0x20) | (1u << 18));
   }
   if (pipeline->vertex->writes_layer_viewport) {
      /* G17G viewport output uses bit 19; layer output enables both bits. */
      uint32_t routing = BITFIELD_BIT(19);
      if (!pipeline->g17g || pipeline->vertex->writes_layer)
         routing |= BITFIELD_BIT(20);
      apple9_put_u32(group + 0x20, apple9_get_u32(group + 0x20) | routing);
   }
   apple9_put_u32(group + 0x20, apple9_get_u32(group + 0x20) |
                  BITFIELD_MASK(pipeline->vertex->clip_distance_count));
   apple9_put_u32(group + 0x24, p_comps);
   apple9_put_u32(group + 0x2c, 4 + pipeline->vertex->varying_components +
                  prim_link + pipeline->vertex->writes_point_size +
                  pipeline->vertex->clip_distance_count +
                  pipeline->vertex->writes_layer_viewport);
   /* Match the textured setup's native state, including with two user
    * varyings. This field's full resource-count formula is unresolved;
    * the varying-only estimate is insufficient to describe the captures. */
   unsigned max_varyings = MAX2(pipeline->vertex->varying_components,
                                pipeline->fragment->varying_components) +
                           p_comps;
   apple9_put_u32(group + 0x18, MAX2(max_varyings / 8, 1));
}

/* Launches, roots, coefficients and PPP records are immutable batch storage.
 * The selected entry has the lifetime of its independently owned shader BO. */
bool
agx_apple9_prepare_draw_alloc(
   struct agx_device *dev, void *usc_allocator,
   struct agx_ptr (*usc_alloc)(void *, size_t, size_t), void *context_allocator,
   struct agx_ptr (*context_alloc)(void *, size_t, size_t),
   const struct agx_apple9_render_pipeline *pipeline,
   struct agx_apple9_uniform_draw *draw,
   const struct agx_apple9_uniform_draw *previous)
{
   const struct agx_apple9_render_stage *stages[] = {pipeline->vertex,
                                                     pipeline->fragment};
   unsigned tile_bytes = 0;
   for (unsigned rt = 0; rt < pipeline->fragment->render_targets; rt++)
      tile_bytes += 4 * agx_apple9_color_words(pipeline->color_formats[rt]);
   unsigned samples = MAX2(pipeline->samples, 1);
   /* Each sample holds up to 128 bytes at every sample count; the default
    * micro-tiles fit such allocations in tile memory. */
   if (tile_bytes > 128) {
      fprintf(stderr, "Apple9 draw: unsupported tile allocation %u bytes, %u samples\n",
              tile_bytes, samples);
      return false;
   }
   draw->samples = samples;
   draw->tile_bytes = tile_bytes;
   for (unsigned stage = 0; stage < 2; stage++) {
      const struct agx_apple9_render_stage *shader = stages[stage];
      if (!shader->bo || !shader->publication_count_valid) {
         fprintf(stderr, "Apple9 draw: stage %u missing shader BO or publication count\n",
                 stage);
         return false;
      }
      draw->program_id[stage] = shader->program_id;
      draw->code[stage] = apple9_stage_body(shader)->addr;
   }
   for (unsigned stage = 0; stage < 2; stage++) {
      const struct agx_apple9_render_stage *shader = stages[stage];
      if (stage == 0 && shader->native_mesh) {
         draw->launch[0] = 0;
         continue;
      }
      uint64_t table = stage ? draw->fragment_table : draw->vertex_table;
      if (agx_apple9_draw_reuses_launch(previous, draw, stage)) {
         draw->launch[stage] = previous->launch[stage];
         continue;
      }
      if (!agx_apple9_prepare_graphics_stage(
             dev, usc_allocator, usc_alloc, shader, stage != 0, table,
             draw->texture_table[stage], draw->sampler_table[stage],
             agx_apple9_tile_sample_bytes(tile_bytes, samples), samples,
             &draw->launch[stage]))
         return false;
   }
   draw->provoking_vertex = apple9_provoking_vertex(pipeline->primitive,
                                                   draw->flatshade_first);
   bool varyings_match =
      pipeline->vertex->varying_components ==
         pipeline->fragment->varying_components &&
      !memcmp(&pipeline->vertex->varyings, &pipeline->fragment->varyings,
              sizeof(pipeline->vertex->varyings));
   bool prebaked_cf_valid =
      !pipeline->vertex->primitive_components &&
      !pipeline->fragment->reads_mesh_primitive_outputs &&
      !pipeline->fragment->prolog_cull_count &&
      !pipeline->fragment->prolog_line_stipple &&
      !pipeline->fragment->epilog_z_cf_index &&
      (varyings_match || (pipeline->fragment->varying_components == 0 &&
                          pipeline->fragment->per_vertex_count == 0));
   bool reuse_coefficients = agx_apple9_draw_reuses_coefficients(previous, draw);
   unsigned cf_count;
   if (prebaked_cf_valid &&
       pipeline->fragment->coefficients[draw->provoking_vertex]) {
      draw->coefficients =
         pipeline->fragment->coefficients[draw->provoking_vertex];
      cf_count = pipeline->fragment->coefficient_count;
   } else if (reuse_coefficients) {
      draw->coefficients = previous->coefficients;
      cf_count = previous->cf_count;
   } else {
      uint8_t contents[APPLE9_CF_BINDINGS_SIZE];
      cf_count = apple9_build_cf_bindings(
         contents, prebaked_cf_valid ? NULL : &pipeline->vertex->varyings,
         pipeline->vertex->primitive_components,
         pipeline->fragment->varying_components,
         pipeline->fragment->apple9_linear_mask,
         pipeline->fragment->apple9_flat_mask, draw->provoking_vertex,
         pipeline->fragment->apple9_reads_z,
         pipeline->fragment->reads_point_coord, pipeline->fragment->reads_primitive_id,
         pipeline->fragment);
      struct agx_ptr cf = usc_alloc(usc_allocator, sizeof(contents), 64);
      if (!cf.cpu)
         return false;
      memcpy(cf.cpu, contents, sizeof(contents));
      draw->coefficients = agx_usc_addr(dev, cf.gpu);
   }
   draw->cf_count = cf_count;
   uint8_t *ppp = draw->ppp_record;
   /* Stage-derived bytes come from the link (or are built here); the rest of
    * the record starts zeroed and takes the draw's state. */
   if (pipeline->ppp_static) {
      memcpy(ppp, pipeline->ppp_static, AGX_APPLE9_PPP_STATIC_SIZE);
#ifndef NDEBUG
      uint8_t check[AGX_APPLE9_PPP_STATIC_SIZE];
      agx_apple9_build_ppp_static(pipeline, check);
      assert(!memcmp(check, ppp, sizeof(check)) && "stale linked PPP template");
#endif
   } else {
      agx_apple9_build_ppp_static(pipeline, ppp);
   }
   memset(ppp + AGX_APPLE9_PPP_STATIC_SIZE, 0,
          sizeof(draw->ppp_record) - AGX_APPLE9_PPP_STATIC_SIZE);
   uint8_t *group = ppp + 0x40;
   apple9_put_u32(group + 8, draw->coefficients);
   apple9_put_u32(group + 4,
                  (apple9_get_u32(group + 4) & 0xffff) | (cf_count << 16));
   apple9_put_u32(group + 0x14, draw->launch[1] / 0x40);
   apple9_put_u32(group + 0x5c, tile_bytes ? 0x1ffff : 0);
   /* Blending, partial masks, early-Z A2C, discards, and late-ZS preserve
    * omitted samples and require ordered tile access. Plain opaque MSAA draws
    * run with Pass type = Opaque (full hardware HSR) because both foreground
    * and background tile stores mask by hardware sample coverage (SR 0xc2). */
   if (draw->reads_tile || draw->uses_discard)
      apple9_put_u32(group + 0x50, apple9_get_u32(group + 0x50) | (1u << 29));
   /* Authored Metal discard traces: select punch-through and disable
    * triangle merging so shader coverage controls late tests. */
   if (draw->uses_discard)
      apple9_put_u32(group + 0x50, apple9_get_u32(group + 0x50) | 0x44000000u);
   /* Keep derivative helper quads within one primitive. Merging fragments
    * with different interpolation planes corrupts implicit texture LOD. */
   bool unfilled = draw->object_type == AGX_OBJECT_TYPE_TRIANGLE &&
                   ((draw->depth_face[0] | draw->depth_face[1]) & (3u << 18));
   if (draw->disable_tri_merging || unfilled ||
       draw->object_type != AGX_OBJECT_TYPE_TRIANGLE)
      apple9_put_u32(group + 0x50, apple9_get_u32(group + 0x50) | (1u << 26));
   /* Pixel interlock: the ordered pixel acquire orders fragments per covered
    * sample, so under MSAA two fragments covering disjoint samples of one
    * pixel would race. "Pixel order" (bit 23) orders them per pixel. At 1x
    * the two orderings coincide, and the bit is costly: it orders whole
    * submitted microtiles (32x16 at 4x), so dense small primitives serialise
    * (2-pixel grids ~8x slower); set it only when it matters. */
   if (draw->pixel_interlock && samples > 1)
      apple9_put_u32(group + 0x50, apple9_get_u32(group + 0x50) | (1u << 23));
   /* Native raster packet: cull front/back bits 0/1, provoking vertex
    * bits 7/8, clipping/clamping bits 10/11, primitive MSAA bit 15, front
    * winding bit 16. */
   apple9_put_u32(group + 0x70, (apple9_get_u32(group + 0x70) & ~0x38d83u) |
                                   ((draw->provoking_vertex + 1u) << 7) |
                                   draw->raster_control);
   apple9_put_u32(group + 0x50, apple9_get_u32(group + 0x50) |
                                   (draw->visibility_mode << 14) |
                                   (draw->depth_control & (1u << 21)));
   apple9_put_u32(group + 0x48, (uint32_t)draw->occlusion_index << 17);
   apple9_put_u32(group + 0x34, draw->depth_control |
                                   ((unfilled ||
                                     (pipeline->g17g &&
                                      draw->object_type != AGX_OBJECT_TYPE_TRIANGLE))
                                       ? 1u << 26 : 0));
   apple9_put_u32(group + 0x38, draw->depth_face[0]);
   /* G17G groups both depth words before both stencil words. */
   apple9_put_u32(group + 0x3c, pipeline->g17g ? draw->depth_face[1] : draw->stencil[0]);
   apple9_put_u32(group + 0x40, pipeline->g17g ? draw->stencil[0] : draw->depth_face[1]);
   apple9_put_u32(group + 0x44, draw->stencil[1]);
   for (unsigned face = 0; face < 2; ++face) {
      uint8_t *face2 = group + 0x54 + face * 4;
      unsigned polygon_mode = (draw->depth_face[face] >> 18) & 3;
      unsigned object_type = draw->object_type;
      if (object_type == AGX_OBJECT_TYPE_TRIANGLE) {
         if (polygon_mode == AGX_POLYGON_MODE_LINE)
            object_type = AGX_OBJECT_TYPE_LINE_FILLED_TRIANGLE;
         else if (polygon_mode == AGX_POLYGON_MODE_POINT)
            object_type = AGX_OBJECT_TYPE_POINT_FILLED_TRIANGLE;
      }
      apple9_put_u32(face2, (apple9_get_u32(face2) & 0x0f33ffffu) |
                               (polygon_mode << 18) |
                               ((draw->writes_depth ? 0u : 3u) << 22) |
                               (object_type << 28));
   }
   /* Viewport block: a count word, one region clip pair per viewport, a
    * word set when there are several viewports, then {translate, scale} for
    * each axis per viewport. A single viewport keeps its block at 0xc0;
    * several are appended after the fixed state. The preceding PPP update
    * carries the block length in words.
    */
   unsigned viewports = MAX2(draw->viewport_count, 1);
   assert(viewports <= AGX_APPLE9_MAX_VIEWPORTS);
   uint8_t *vp = ppp + (viewports > 1 ? 0x100 : 0xc0);
   draw->ppp_viewport_offset = vp - ppp;
   draw->ppp_viewport_words = 8 * viewports + 2;
   draw->ppp_size = viewports > 1
      ? ALIGN_POT(0x100 + draw->ppp_viewport_words * 4, 64) : 0x100;
   uint32_t viewport_header = pipeline->g17g ? ((viewports - 1) << 14) | 0x3000
                                             : ((viewports - 1) << 12) | 0xc00;
   apple9_put_u32(vp, viewport_header);
   /* Region clip is tile-granular. The scissor array supplies exact pixel
    * bounds, including empty rectangles and partial edge tiles. */
   for (unsigned v = 0; v < viewports; ++v) {
      for (unsigned axis = 0; axis < 2; ++axis) {
         uint32_t lo = draw->scissor_min[axis] / 32;
         uint32_t hi = DIV_ROUND_UP(MAX2(draw->scissor_max[axis], 1), 32) - 1;
         apple9_put_u32(vp + 4 + v * 8 + axis * 4,
                        (axis ? 0 : 0x80000000u) | (lo << 16) | hi);
      }
   }
   apple9_put_u32(vp + 4 + viewports * 8, viewports > 1);
   uint8_t *transforms = vp + 8 + viewports * 8;
   for (unsigned axis = 0; axis < 3; ++axis) {
      apple9_put_f32(transforms + axis * 8, draw->viewport_translate[axis]);
      apple9_put_f32(transforms + axis * 8 + 4, draw->viewport_scale[axis]);
   }
   for (unsigned v = 1; v < viewports; ++v) {
      for (unsigned i = 0; i < 6; ++i)
         apple9_put_f32(transforms + v * 0x18 + i * 4,
                        draw->viewports[v - 1][i]);
   }
   /* PPP depth-bias/scissor record: header followed by two 16-bit indices. */
   apple9_put_u32(ppp + 0xf0, pipeline->g17g ? 0x400 : 0x100);
   apple9_put_u32(ppp + 0xf4, draw->scissor_index |
                                 ((uint32_t)draw->depth_bias_index << 16));
   if (pipeline->g17g) {
      /* G17G scissor test (PPP+0x74 bit 16) reads the draw's scissor entries
       * through a direct 48-bit GPU pointer: high bits at PPP+0x38 bits 16+,
       * low word at PPP+0x3c. Consecutive entries serve the viewport index. */
      const size_t size = viewports * sizeof(draw->scissors[0]);
      if (previous && previous->scissor_gpu &&
          previous->viewport_count == draw->viewport_count &&
          !memcmp(previous->scissors, draw->scissors, size)) {
         draw->scissor_gpu = previous->scissor_gpu;
      } else {
         struct agx_ptr entries = context_alloc(context_allocator, size, 16);
         if (!entries.cpu || (entries.gpu >> 48))
            return false;
         memcpy(entries.cpu, draw->scissors, size);
         draw->scissor_gpu = entries.gpu;
      }
      apple9_put_u32(ppp + 0x38, (uint32_t)(draw->scissor_gpu >> 32) << 16);
      apple9_put_u32(ppp + 0x3c, (uint32_t)draw->scissor_gpu);

      /* Depth bias (PPP+0x74 bit 17) reads a 12-byte {constant, slope, clamp}
       * entry through a direct 48-bit GPU pointer: high bits at PPP+0x30
       * bits 16+, low word at PPP+0x34. Ignored while bias is disabled. */
      draw->depth_bias_gpu = 0;
      if (draw->depth_control & (1u << 17)) {
         if (previous && previous->depth_bias_gpu &&
             !memcmp(previous->depth_bias, draw->depth_bias,
                     sizeof(draw->depth_bias))) {
            draw->depth_bias_gpu = previous->depth_bias_gpu;
         } else {
            struct agx_ptr entry =
               context_alloc(context_allocator, sizeof(draw->depth_bias), 4);
            if (!entry.cpu || (entry.gpu >> 48))
               return false;
            memcpy(entry.cpu, draw->depth_bias, sizeof(draw->depth_bias));
            draw->depth_bias_gpu = entry.gpu;
         }
      }
      apple9_put_u32(ppp + 0x30, (uint32_t)(draw->depth_bias_gpu >> 32) << 16);
      apple9_put_u32(ppp + 0x34, (uint32_t)draw->depth_bias_gpu);
   }
   /* Compare only this canonical 256-byte record, in CPU storage. This
    * bounded check reuses an immutable allocation; it neither scans an arena
    * nor derives byte-range patches. A new batch has no predecessor. */
   if (previous && previous->ppp_size == draw->ppp_size &&
       !memcmp(previous->ppp_record, ppp, draw->ppp_size)) {
      draw->ppp = previous->ppp;
   } else {
      struct agx_ptr record =
         context_alloc(context_allocator, draw->ppp_size, 64);
      if (!record.cpu || record.gpu < AGX_APPLE9_RENDER_CONTEXT_BASE ||
          record.gpu - AGX_APPLE9_RENDER_CONTEXT_BASE >
             UINT32_MAX - draw->ppp_size + 1)
         return false;
      memcpy(record.cpu, ppp, draw->ppp_size);
      draw->ppp = record.gpu - AGX_APPLE9_RENDER_CONTEXT_BASE;
   }
   return true;
}

bool
agx_apple9_update_draw_tables_alloc(
   struct agx_device *dev, void *usc_allocator,
   struct agx_ptr (*usc_alloc)(void *, size_t, size_t), void *context_allocator,
   struct agx_ptr (*context_alloc)(void *, size_t, size_t),
   const struct agx_apple9_render_pipeline *pipeline,
   struct agx_apple9_uniform_draw *draw, const uint64_t tables[2])
{
   const struct agx_apple9_render_stage *stages[] = {pipeline->vertex,
                                                   pipeline->fragment};
   const uint64_t old_tables[] = {draw->vertex_table, draw->fragment_table};
   uint32_t launch[] = {draw->launch[0], draw->launch[1]};
   for (unsigned stage = 0; stage < 2; ++stage) {
      assert(draw->program_id[stage] == stages[stage]->program_id);
      assert(draw->code[stage] == apple9_stage_body(stages[stage])->addr);
      if (tables[stage] == old_tables[stage] ||
          (stage == 0 && stages[stage]->native_mesh))
         continue;
      if (!agx_apple9_prepare_graphics_stage(
             dev, usc_allocator, usc_alloc, stages[stage], stage != 0,
             tables[stage], draw->texture_table[stage],
             draw->sampler_table[stage],
             agx_apple9_tile_sample_bytes(draw->tile_bytes, draw->samples),
             draw->samples, &launch[stage]))
         return false;
   }

   uint32_t ppp = draw->ppp;
   if (launch[1] != draw->launch[1]) {
      struct agx_ptr record =
         context_alloc(context_allocator, draw->ppp_size, 64);
      if (!record.cpu || record.gpu < AGX_APPLE9_RENDER_CONTEXT_BASE ||
          record.gpu - AGX_APPLE9_RENDER_CONTEXT_BASE >
             UINT32_MAX - draw->ppp_size + 1)
         return false;
      memcpy(record.cpu, draw->ppp_record, draw->ppp_size);
      apple9_put_u32((uint8_t *)record.cpu + 0x54, launch[1] / 0x40);
      ppp = record.gpu - AGX_APPLE9_RENDER_CONTEXT_BASE;
   }

   /* Commit only after all allocations succeeded. Previously emitted draws
    * still refer to their immutable launch and raster allocations.
    */
   draw->vertex_table = tables[0];
   draw->fragment_table = tables[1];
   memcpy(draw->launch, launch, sizeof(launch));
   apple9_put_u32(draw->ppp_record + 0x54, launch[1] / 0x40);
   draw->ppp = ppp;
   return true;
}

struct agx_apple9_ppp_update {
   uint32_t relative;
   uint32_t control;
};

/*
 * These payload objects describe fixed-function state, not shaders or
 * scheduler state.  Their contents live in the client context and are
 * packetized into the command stream here.
 */
static_assert(AGX_APPLE9_PPP_RECORD_MAX >=
                 ALIGN_POT(0x100 + (8 * AGX_APPLE9_MAX_VIEWPORTS + 2) * 4, 64),
              "PPP record holds the largest viewport block");

const uint32_t agx_apple9_g17g_fixed_state[6] = {
   0x00000001, 0x000007aa, 0xe2e00000, 0xf0c00000, 0x00023020, 0x0001ffff,
};

uint8_t *
agx_apple9_emit_g17g_stream_prefix(uint8_t *out, void *state_cpu,
                                   uint32_t state)
{
   /* Three PPP state records open each G17G graphics control stream: the
    * fixed block and two 33-word blocks which reset the remaining PPP
    * state before the first draw. */
   uint8_t *map = state_cpu;
   memset(map, 0, AGX_APPLE9_G17G_PREFIX_STATE_SIZE);
   memcpy(map, agx_apple9_g17g_fixed_state, sizeof(agx_apple9_g17g_fixed_state));
   apple9_put_u32(map + 0x18, 0x13d03762);
   apple9_put_u32(map + 0x9c, 0x13d03760);
   const uint32_t records[] = {
      0x600, state, 0x2100, state + 0x18, 0x2100, state + 0x9c,
   };
   memcpy(out, records, sizeof(records));
   return out + sizeof(records);
}

static const struct agx_apple9_ppp_update direct_ppp[] = {
   {0x00, 0x700}, {0x40, 0x500}, {0x5c, 0x700}, {0x70, 0x500},
   {0x8c, 0xa00}, {0xc0, 0x300}, {0xa0, 0x200}, {0xac, 0x200},
};

bool
agx_apple9_link_render_pipeline(
   struct agx_apple9_render_pipeline *pipeline,
   const struct agx_apple9_render_stage *vertex,
   const struct agx_apple9_render_stage *fragment)
{
   if (!pipeline || !vertex || !fragment || !vertex->binary ||
       !vertex->binary_size || !fragment->binary || !fragment->binary_size ||
       vertex->binary_size > UINT32_MAX || fragment->binary_size > UINT32_MAX)
      return false;

   /*
    * Apple9 compacts the cross-stage interface to scalar UVS slots.  Position
    * occupies slots 0..3; compacted user scalars follow in group/semantic
    * order, and CF bindings map arbitrary producer UVS slots to fragment
    * coefficient registers at draw time.
    */
   if (vertex->position_components != 4 ||
       vertex->varying_components > AGX_APPLE9_MAX_VARYING_COMPONENTS ||
       vertex->clip_distance_count > 8 ||
       fragment->position_components != 0 ||
       fragment->varying_components > AGX_APPLE9_MAX_VARYING_COMPONENTS ||
       fragment->render_targets > 8)
      return false;

   const unsigned scalar_outputs = 4 + vertex->varying_components +
                                   vertex->writes_point_size + vertex->clip_distance_count +
                                   vertex->writes_layer_viewport;
   *pipeline = (struct agx_apple9_render_pipeline){
      .vertex = vertex,
      .fragment = fragment,
      /* Filled from the installed entry BO before VDM emission. */
      .pipeline_word = 0,
      /* Launch and PPP offsets are filled from batch-owned allocations. */
      .vertex_state_class = scalar_outputs | (scalar_outputs << 8),
      .primitive = AGX_PRIMITIVE_TRIANGLES,
   };
   return true;
}

size_t
agx_apple9_direct_draw_size(const struct agx_apple9_render_pipeline *pipeline)
{
   assert(pipeline && pipeline->vertex->binary && pipeline->fragment->binary);
   /* G17G binds two more PPP blocks and adds a tail word to non-indexed draws. */
   if (pipeline->index_size)
      return pipeline->g17g ? 0x9c : 0x8c;
   return pipeline->g17g ? 0x8c : 0x78;
}

static uint8_t *
agx_apple9_emit_draw_state(uint8_t *out,
                           const struct agx_apple9_render_pipeline *pipeline)
{
   assert(pipeline && pipeline->vertex->binary && pipeline->fragment->binary);
   assert(pipeline->ppp && !(pipeline->ppp & 0x3f));

   /* G17G enables layer routing in the VDM vertex pipeline word. */
   uint32_t pipeline_word = pipeline->pipeline_word;
   if (pipeline->g17g && pipeline->vertex->writes_layer)
      pipeline_word |= BITFIELD_BIT(6);

   uint32_t header[] = {
      0x4000002e, /* direct vertex state, Apple9 envelope */
      0x00000000, /* vertex word 0 */
      pipeline_word,
      pipeline->vertex_launch,
      pipeline->vertex_state_class,
      apple9_provoking_vertex(pipeline->primitive, pipeline->flatshade_first) |
         (agx_apple9_pipeline_reads_hw_prim_id(pipeline->vertex,
                                               pipeline->fragment)
             ? (1u << 6)
             : 0),
      0x00000000, /* VDM padding */
      0x00000500, /* first PPP state update header */
   };
   memcpy(out, header, sizeof(header));
   out += sizeof(header);

   if (pipeline->g17g) {
      /* G17G 10-pair PPP update chain: each entry names a block and the
       * length in words of the next one. */
      const uint32_t vp = pipeline->ppp_viewport_offset ?: 0xc0;
      const uint32_t vp_words = pipeline->ppp_viewport_words ?: 10;
      const uint32_t chain[][2] = {
         {0x00, 0x700},
         {0x40, 0x600},
         {AGX_APPLE9_G17G_PPP_FIXED, 0x500},
         {0x5c, 0x700},
         {0x70, 0x500},
         {0x8c, vp_words << 8},
         {vp, 0x300},
         {0xa0, 0x200},
         {0xac, 0x500},
         {AGX_APPLE9_G17G_PPP_TILE, 0x300},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(chain); ++i) {
         apple9_put_u32(out, pipeline->ppp + chain[i][0]);
         apple9_put_u32(out + 4, chain[i][1]);
         out += 8;
      }
      apple9_put_u32(out, pipeline->ppp + 0xf0);
      return out + 4;
   }

   /* Each update names a block and the length in words of the next one;
    * the viewport block follows the entry at 0x8c.
    */
   struct agx_apple9_ppp_update ppp[ARRAY_SIZE(direct_ppp)];
   for (unsigned i = 0; i < ARRAY_SIZE(ppp); i++) {
      ppp[i] = direct_ppp[i];
      if (pipeline->ppp_viewport_words && ppp[i].relative == 0x8c)
         ppp[i].control = pipeline->ppp_viewport_words << 8;
      if (pipeline->ppp_viewport_offset && ppp[i].relative == 0xc0)
         ppp[i].relative = pipeline->ppp_viewport_offset;
      ppp[i].relative += pipeline->ppp;
   }
   memcpy(out, ppp, sizeof(ppp));
   out += sizeof(ppp);

   apple9_put_u32(out, pipeline->ppp + 0xf0);
   return out + 4;
}

uint8_t *
agx_apple9_emit_direct_draw(uint8_t *out,
                            const struct agx_apple9_render_pipeline *pipeline,
                            unsigned vertex_count, unsigned instance_count,
                            unsigned vertex_start)
{
   assert(vertex_count > 0 && instance_count > 0);
   out = agx_apple9_emit_draw_state(out, pipeline);
   uint32_t draw_select = pipeline->g17g ? BITFIELD_BIT(27) : 0;
   if (pipeline->index_size) {
      assert(pipeline->index_size == 1 || pipeline->index_size == 2 ||
             pipeline->index_size == 4);
      assert(pipeline->index_buffer >= (1ull << 40) &&
             pipeline->index_buffer < (1ull << 40) + (1ull << 32));
      assert(pipeline->index_extent);
      /* Indices use a byte address relative to the USC aperture. The range
       * is measured from its containing dword, so include the leading bytes
       * before rounding. This preserves byte/halfword starts without copies.
       * Bit 16 enables restart independently of the primitive topology. */
      uint32_t draw[] = {
         0x40000001, /* publish the draw's restart comparand */
         pipeline->restart_index,
         (0x61f00000 | (util_logbase2(pipeline->index_size) << 17)) |
            (pipeline->primitive << 8) |
            (pipeline->primitive_restart ? (1u << 16) : 0),
         (uint32_t)pipeline->index_buffer,
         vertex_count,
         instance_count,
         vertex_start, /* signed baseVertex, represented in two's complement */
         DIV_ROUND_UP(pipeline->index_extent +
                      (pipeline->index_buffer & 3), 4) - 1,
         1, /* indexed tail word, shared by the measured u8/u16/u32 forms */
         0xc0000000,
      };
      memcpy(out, draw, sizeof(draw));
      out += sizeof(draw);
   } else {
      uint32_t draw[] = {
         0x61c40000 | draw_select | (pipeline->primitive << 8),
         vertex_count,
         instance_count,
         vertex_start,
      };
      memcpy(out, draw, sizeof(draw));
      out += sizeof(draw);
      /* Bit 27 adds a zero tail word to G17G non-indexed draws. */
      if (pipeline->g17g) {
         apple9_put_u32(out, 0);
         out += sizeof(uint32_t);
      }
      apple9_put_u32(out, 0xc0000000);
      out += sizeof(uint32_t);
   }
   return out;
}

uint8_t *
agx_apple9_emit_indirect_draw(uint8_t *out,
                              const struct agx_apple9_render_pipeline *pipeline,
                              uint64_t indirect)
{
   assert(indirect && !(indirect & 3));
   out = agx_apple9_emit_draw_state(out, pipeline);
   uint32_t draw_select = pipeline->g17g ? BITFIELD_BIT(27) : 0;
   if (pipeline->index_size) {
      assert(pipeline->index_size == 1 || pipeline->index_size == 2 ||
             pipeline->index_size == 4);
      assert(pipeline->index_buffer >= (1ull << 40) &&
             pipeline->index_buffer < (1ull << 40) + (1ull << 32));
      assert(pipeline->index_extent);
      uint32_t draw[] = {
         0x40000001,
         pipeline->restart_index,
         0x64300000 | (util_logbase2(pipeline->index_size) << 17) |
            (pipeline->primitive << 8) |
            (pipeline->primitive_restart ? (1u << 16) : 0),
         (uint32_t)pipeline->index_buffer,
         indirect >> 32,
         indirect,
         DIV_ROUND_UP(pipeline->index_extent +
                      (pipeline->index_buffer & 3), 4) - 1,
         1,
         0xc0000000,
      };
      memcpy(out, draw, sizeof(draw));
      out += sizeof(draw);
   } else {
      /* As in CDM, the indirect pointer is high word then low word. The
       * VDM consumes count, instances and first vertex at execution time. */
      uint32_t draw[] = {
         0x64040000 | draw_select | (pipeline->primitive << 8),
         indirect >> 32,
         indirect,
      };
      memcpy(out, draw, sizeof(draw));
      out += sizeof(draw);
      if (pipeline->g17g) {
         apple9_put_u32(out, 0);
         out += sizeof(uint32_t);
      }
      apple9_put_u32(out, 0xc0000000);
      out += sizeof(uint32_t);
   }
   return out;
}
