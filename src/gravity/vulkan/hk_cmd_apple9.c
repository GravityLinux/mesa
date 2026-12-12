/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include "gravity/compiler/agx_apple9_encoding.h"
#include "gravity/compiler/agx_compile_apple9.h"
#include "gravity/compiler/agx_nir.h"
#include "gravity/lib/agx_apple9.h"
#include "gravity/lib/agx_nir_apple9_tilebuffer.h"
#include "util/blend.h"
#include "util/disk_cache.h"
#include "util/u_math.h"
#include "util/u_debug.h"
#include "vk_blend.h"
#include "vk_util.h"
#include "hk_cmd_buffer.h"
#include "hk_apple9_mesh.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_descriptor_set_layout.h"
#include "hk_feedback.h"
#include "hk_physical_device.h"
#include "hk_image.h"
#include "hk_image_view.h"

static struct agx_ptr
hk_apple9_usc_alloc(void *data, size_t size, size_t alignment)
{
   return hk_pool_usc_alloc(data, size, alignment);
}

static void
hk_apple9_copy_vs_prolog_iface(struct agx_apple9_vs_prolog_iface *dst,
                               const struct agx_apple9_vs_prolog_iface *src)
{
   dst->attribs_read = src->attribs_read;
   dst->integer_attribs = src->integer_attribs;
   memcpy(dst->attrib_mask, src->attrib_mask, sizeof(dst->attrib_mask));
   dst->uses_prolog = src->uses_prolog;
}

static void
hk_apple9_copy_fs_epilog_iface(struct agx_apple9_fs_epilog_iface *dst,
                               const struct agx_apple9_fs_epilog_iface *src)
{
   dst->outputs_written = src->outputs_written;
   dst->writes_src1 = src->writes_src1;
   dst->writes_frag_color = src->writes_frag_color;
   dst->writes_depth = src->writes_depth;
   dst->writes_stencil = src->writes_stencil;
   dst->has_tile_lock = src->has_tile_lock;
   dst->has_tile_preamble = src->has_tile_preamble;
   dst->early_fragment_tests = src->early_fragment_tests;
   dst->has_killed_mask = src->has_killed_mask;
   dst->per_sample = src->per_sample;
   dst->main_defers_zs_test = src->main_defers_zs_test;
   dst->uses_epilog = src->uses_epilog;
}

/* A tile helper program depends only on its key. Each render binds its own
 * clear values, reload textures and store images through tables. */
struct hk_apple9_tile_helper {
   struct agx_apple9_tilebuffer_key key;
   struct agx_shader_body *body;
   struct agx_shader_info info;
};

#define HK_TILE_HELPER_DISK_MAGIC 0x484b5431u

struct hk_tile_helper_disk_key {
   uint32_t magic;
   uint32_t chip;
   uint64_t compiler_flags;
   struct agx_apple9_tilebuffer_key key;
};

struct hk_tile_helper_disk_hdr {
   uint32_t magic;
   uint32_t binary_size;
   struct agx_shader_info info;
};

#define HK_DEFINE_KEY_HASH_EQ(prefix, key_type)                                \
   static uint32_t                                                             \
   prefix##_hash(const void *key)                                              \
   {                                                                           \
      return _mesa_hash_data(key, sizeof(key_type));                           \
   }                                                                           \
   static bool                                                                 \
   prefix##_equal(const void *a, const void *b)                                \
   {                                                                           \
      return !memcmp(a, b, sizeof(key_type));                                  \
   }

HK_DEFINE_KEY_HASH_EQ(hk_apple9_tile_helper, struct agx_apple9_tilebuffer_key)

static struct hk_apple9_tile_helper *
hk_apple9_tile_helper(struct hk_device *dev,
                      const struct agx_apple9_tilebuffer_key *key,
                      const struct agx_apple9_blend *blend,
                      VkResult *error_out)
{
   simple_mtx_lock(&dev->apple9_tile_helpers.lock);
   if (!dev->apple9_tile_helpers.ht) {
      dev->apple9_tile_helpers.ht = _mesa_hash_table_create(
         NULL, hk_apple9_tile_helper_hash, hk_apple9_tile_helper_equal);
   }
   struct hash_table *ht = dev->apple9_tile_helpers.ht;
   struct hash_entry *entry = ht ? _mesa_hash_table_search(ht, key) : NULL;
   if (entry) {
      struct hk_apple9_tile_helper *found = entry->data;
      simple_mtx_unlock(&dev->apple9_tile_helpers.lock);
      return found;
   }
   simple_mtx_unlock(&dev->apple9_tile_helpers.lock);
   if (!ht) {
      *error_out = VK_ERROR_OUT_OF_HOST_MEMORY;
      return NULL;
   }

   struct agx_shader_part part = {0};
   nir_shader *nir = NULL;
   const char *reason = NULL;
   bool cache_hit = false;

#ifdef ENABLE_SHADER_CACHE
   struct disk_cache *disk_cache =
      (dev->vk.physical && !dev->vk.disable_internal_cache)
         ? hk_device_physical(dev)->vk.disk_cache
         : NULL;
   cache_key disk_key;
   if (disk_cache) {
      struct hk_tile_helper_disk_key dk;
      memset(&dk, 0, sizeof(dk));
      dk.magic = HK_TILE_HELPER_DISK_MAGIC;
      dk.chip = (uint32_t)dev->dev.chip;
      dk.compiler_flags = hk_physical_device_compiler_flags(hk_device_physical(dev));
      dk.key = *key;
      disk_cache_compute_key(disk_cache, &dk, sizeof(dk), disk_key);

      size_t cached_size = 0;
      void *cached = disk_cache_get(disk_cache, disk_key, &cached_size);
      if (cached) {
         if (cached_size >= sizeof(struct hk_tile_helper_disk_hdr)) {
            struct hk_tile_helper_disk_hdr hdr;
            memcpy(&hdr, cached, sizeof(hdr));
            if (hdr.magic == HK_TILE_HELPER_DISK_MAGIC &&
                hdr.binary_size > 0 &&
                hdr.info.binary_size == hdr.binary_size &&
                cached_size == sizeof(hdr) + hdr.binary_size) {
               part.binary = malloc(hdr.binary_size);
               if (part.binary) {
                  memcpy(part.binary, (uint8_t *)cached + sizeof(hdr),
                         hdr.binary_size);
                  part.info = hdr.info;
                  cache_hit = true;
               }
            }
         }
         free(cached);
      }
   }
#endif

   if (!cache_hit) {
      nir = agx_nir_apple9_tilebuffer(&apple9_nir_options, key);
      const enum agx_arch arch =
         agx_is_apple10(&dev->dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
      if (!agx_compile_apple9_fragment_mrt_arch(nir, arch, NULL, blend,
                                                key->count, &part, &reason)) {
         fprintf(stderr, "Apple9 tile helper: %s\n",
                 reason ?: "unsupported shader");
         *error_out = hk_apple9_compile_failure_code(part.error);
         free(part.binary);
         ralloc_free(nir);
         return NULL;
      }
      ralloc_free(nir);
      nir = NULL;

#ifdef ENABLE_SHADER_CACHE
      if (disk_cache && part.binary && part.info.binary_size > 0) {
         const size_t total =
            sizeof(struct hk_tile_helper_disk_hdr) + part.info.binary_size;
         uint8_t *buf = malloc(total);
         if (buf) {
            struct hk_tile_helper_disk_hdr hdr = {
               .magic = HK_TILE_HELPER_DISK_MAGIC,
               .binary_size = part.info.binary_size,
               .info = part.info,
            };
            memcpy(buf, &hdr, sizeof(hdr));
            memcpy(buf + sizeof(hdr), part.binary, part.info.binary_size);
            disk_cache_put(disk_cache, disk_key, buf, total, NULL);
            free(buf);
         }
      }
#endif
   }

   struct hk_apple9_tile_helper *created = calloc(1, sizeof(*created));
   if (!created) {
      free(part.binary);
      *error_out = VK_ERROR_OUT_OF_HOST_MEMORY;
      return NULL;
   }
   memcpy(&created->key, key, sizeof(*key));
   created->info = part.info;
   struct hk_shader upload = {
      .code_ptr = part.binary,
      .code_size = part.info.binary_size,
   };
   created->body = hk_apple9_body_upload(dev, &upload);
   free(part.binary);
   if (!created->body) {
      free(created);
      *error_out = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      return NULL;
   }

   simple_mtx_lock(&dev->apple9_tile_helpers.lock);
   entry = _mesa_hash_table_search(dev->apple9_tile_helpers.ht, key);
   if (entry) {
      struct hk_apple9_tile_helper *existing = entry->data;
      simple_mtx_unlock(&dev->apple9_tile_helpers.lock);
      agx_shader_body_unreference(&dev->dev, created->body);
      free(created);
      return existing;
   }
   if (!_mesa_hash_table_insert(dev->apple9_tile_helpers.ht, &created->key,
                                created)) {
      simple_mtx_unlock(&dev->apple9_tile_helpers.lock);
      agx_shader_body_unreference(&dev->dev, created->body);
      free(created);
      *error_out = VK_ERROR_OUT_OF_HOST_MEMORY;
      return NULL;
   }
   simple_mtx_unlock(&dev->apple9_tile_helpers.lock);
   return created;
}

void
hk_apple9_tile_helpers_finish(struct hk_device *dev)
{
   if (!dev->apple9_tile_helpers.ht)
      return;
   hash_table_foreach(dev->apple9_tile_helpers.ht, entry) {
      struct hk_apple9_tile_helper *helper = entry->data;
      agx_shader_body_unreference(&dev->dev, helper->body);
      free(helper);
   }
   _mesa_hash_table_destroy(dev->apple9_tile_helpers.ht, NULL);
   dev->apple9_tile_helpers.ht = NULL;
}

struct hk_apple9_part_entry {
   struct agx_shader_body *body;
   const void *key;
};

struct hk_apple9_lru_entry {
   struct agx_shader_body body;
   struct list_head lru_link;
   const void *key;
};

static struct agx_shader_body *
hk_apple9_upload_part(struct hk_device *dev, struct agx_shader_part *part)
{
   struct hk_shader upload = {
      .code_ptr = part->binary,
      .code_size = part->info.binary_size,
   };
   struct agx_shader_body *body = hk_apple9_body_upload(dev, &upload);
   free(part->binary);
   part->binary = NULL;
   return body;
}

static void *
hk_apple9_part_cache_get(
   struct hk_device *dev, struct hk_apple9_part_cache *cache,
   uint32_t (*hash)(const void *), bool (*equal)(const void *, const void *),
   const void *key,
   struct hk_apple9_part_entry *(*build)(struct hk_device *dev, const void *key,
                                         const void *ctx),
   const void *ctx)
{
   simple_mtx_lock(&cache->lock);
   if (!cache->ht)
      cache->ht = _mesa_hash_table_create(NULL, hash, equal);
   struct hash_table *ht = cache->ht;
   struct hash_entry *entry = ht ? _mesa_hash_table_search(ht, key) : NULL;
   if (entry) {
      void *found = entry->data;
      simple_mtx_unlock(&cache->lock);
      return found;
   }
   simple_mtx_unlock(&cache->lock);
   if (!ht)
      return NULL;

   struct hk_apple9_part_entry *created = build(dev, key, ctx);
   if (!created)
      return NULL;

   simple_mtx_lock(&cache->lock);
   entry = _mesa_hash_table_search(cache->ht, key);
   if (entry) {
      void *existing = entry->data;
      simple_mtx_unlock(&cache->lock);
      agx_shader_body_unreference(&dev->dev, created->body);
      free(created);
      return existing;
   }
   if (!_mesa_hash_table_insert(cache->ht, created->key, created)) {
      simple_mtx_unlock(&cache->lock);
      agx_shader_body_unreference(&dev->dev, created->body);
      free(created);
      return NULL;
   }
   simple_mtx_unlock(&cache->lock);
   return created;
}

static void
hk_apple9_part_cache_finish(struct hk_device *dev,
                            struct hk_apple9_part_cache *cache)
{
   if (!cache->ht)
      return;
   hash_table_foreach(cache->ht, entry) {
      struct hk_apple9_part_entry *part = entry->data;
      agx_shader_body_unreference(&dev->dev, part->body);
      free(part);
   }
   _mesa_hash_table_destroy(cache->ht, NULL);
   cache->ht = NULL;
}

static void *
hk_apple9_lru_cache_get(
   struct hk_device *dev, struct hk_apple9_lru_cache *cache,
   uint32_t (*hash)(const void *), bool (*equal)(const void *, const void *),
   const void *key, unsigned max_entries,
   struct hk_apple9_lru_entry *(*build)(struct hk_device *dev, const void *key,
                                        const void *ctx),
   const void *ctx)
{
   simple_mtx_lock(&cache->lock);
   if (!cache->ht) {
      cache->ht = _mesa_hash_table_create(NULL, hash, equal);
      list_inithead(&cache->lru);
   }
   struct hash_table *ht = cache->ht;
   struct hash_entry *he = ht ? _mesa_hash_table_search(ht, key) : NULL;
   if (he) {
      struct hk_apple9_lru_entry *found = he->data;
      list_move_to(&found->lru_link, &cache->lru);
      agx_shader_body_reference(&found->body);
      simple_mtx_unlock(&cache->lock);
      return found;
   }
   simple_mtx_unlock(&cache->lock);
   if (!ht)
      return NULL;

   struct hk_apple9_lru_entry *created = build(dev, key, ctx);
   if (!created)
      return NULL;

   struct hk_apple9_lru_entry *evicted = NULL;
   simple_mtx_lock(&cache->lock);
   he = _mesa_hash_table_search(cache->ht, key);
   if (he) {
      struct hk_apple9_lru_entry *existing = he->data;
      list_move_to(&existing->lru_link, &cache->lru);
      agx_shader_body_reference(&existing->body);
      simple_mtx_unlock(&cache->lock);
      created->body.refcnt = 1;
      agx_shader_body_unreference(&dev->dev, &created->body);
      return existing;
   }
   if (!_mesa_hash_table_insert(cache->ht, created->key, created)) {
      simple_mtx_unlock(&cache->lock);
      created->body.refcnt = 1;
      agx_shader_body_unreference(&dev->dev, &created->body);
      return NULL;
   }
   list_add(&created->lru_link, &cache->lru);
   cache->count++;
   if (cache->count > max_entries) {
      evicted = list_last_entry(&cache->lru, struct hk_apple9_lru_entry, lru_link);
      list_del(&evicted->lru_link);
      _mesa_hash_table_remove_key(cache->ht, evicted->key);
      cache->count--;
   }
   simple_mtx_unlock(&cache->lock);

   if (evicted)
      agx_shader_body_unreference(&dev->dev, &evicted->body);
   return created;
}

static void
hk_apple9_lru_cache_finish(struct hk_device *dev,
                           struct hk_apple9_lru_cache *cache)
{
   if (!cache->ht)
      return;
   list_for_each_entry_safe(struct hk_apple9_lru_entry, entry,
                            &cache->lru, lru_link) {
      list_del(&entry->lru_link);
      agx_shader_body_unreference(&dev->dev, &entry->body);
   }
   _mesa_hash_table_destroy(cache->ht, NULL);
   cache->ht = NULL;
   cache->count = 0;
}

struct hk_apple9_vs_prolog {
   struct hk_apple9_part_entry base;
   struct agx_apple9_vertex_prolog_key key;
   uint16_t publication_count;
   uint32_t scratch_size;
   uint8_t atomic_frame_size;
};

HK_DEFINE_KEY_HASH_EQ(hk_apple9_vs_prolog, struct agx_apple9_vertex_prolog_key)

static struct hk_apple9_part_entry *
hk_apple9_build_vs_prolog(struct hk_device *dev, const void *key_ptr,
                          UNUSED const void *ctx)
{
   const struct agx_apple9_vertex_prolog_key *key = key_ptr;
   struct agx_shader_part part = {0};
   const char *reason = NULL;
   if (!agx_compile_apple9_vertex_prolog_key(key, &part, &reason)) {
      fprintf(stderr, "Apple9 vertex prolog: %s\n",
              reason ?: "unsupported vertex input");
      free(part.binary);
      return NULL;
   }
   struct agx_shader_body *body = hk_apple9_upload_part(dev, &part);
   if (!body)
      return NULL;
   struct hk_apple9_vs_prolog *created = calloc(1, sizeof(*created));
   if (!created) {
      agx_shader_body_unreference(&dev->dev, body);
      return NULL;
   }
   memcpy(&created->key, key, sizeof(*key));
   created->base.body = body;
   created->base.key = &created->key;
   created->publication_count = part.info.apple9_publication_count;
   created->scratch_size = part.info.scratch_size;
   created->atomic_frame_size = part.info.apple9_atomic_frame_size;
   return &created->base;
}

static struct hk_apple9_vs_prolog *
hk_apple9_get_vs_prolog(struct hk_device *dev,
                        const struct agx_apple9_vertex_prolog_key *key)
{
   return hk_apple9_part_cache_get(dev, &dev->apple9_vs_prologs,
                                   hk_apple9_vs_prolog_hash,
                                   hk_apple9_vs_prolog_equal, key,
                                   hk_apple9_build_vs_prolog, NULL);
}

struct hk_apple9_fs_epilog {
   struct hk_apple9_part_entry base;
   struct agx_apple9_fs_epilog_key key;
   uint16_t publication_count;
   uint32_t scratch_size;
   uint8_t atomic_frame_size;
   bool reads_tile;
   bool uses_discard;
   bool releases_zs;
   bool writes_depth;
};

HK_DEFINE_KEY_HASH_EQ(hk_apple9_fs_epilog, struct agx_apple9_fs_epilog_key)

static struct hk_apple9_part_entry *
hk_apple9_build_fs_epilog(struct hk_device *dev, const void *key_ptr,
                          UNUSED const void *ctx)
{
   const struct agx_apple9_fs_epilog_key *key = key_ptr;
   struct agx_shader_part part = {0};
   const char *reason = NULL;
   if (!agx_compile_apple9_fragment_epilog_key(key, &part, &reason)) {
      fprintf(stderr, "Apple9 fragment epilog: %s\n",
              reason ?: "unsupported fragment blend/format");
      free(part.binary);
      return NULL;
   }
   struct agx_shader_body *body = hk_apple9_upload_part(dev, &part);
   if (!body)
      return NULL;
   struct hk_apple9_fs_epilog *created = calloc(1, sizeof(*created));
   if (!created) {
      agx_shader_body_unreference(&dev->dev, body);
      return NULL;
   }
   memcpy(&created->key, key, sizeof(*key));
   created->base.body = body;
   created->base.key = &created->key;
   created->publication_count = part.info.apple9_publication_count;
   created->scratch_size = part.info.scratch_size;
   created->atomic_frame_size = part.info.apple9_atomic_frame_size;
   created->reads_tile = part.info.apple9_reads_tile;
   created->uses_discard = part.info.apple9_uses_discard;
   created->releases_zs = part.info.apple9_releases_zs;
   created->writes_depth =
      part.info.depth_layout != FRAG_DEPTH_LAYOUT_UNCHANGED;
   return &created->base;
}

static struct hk_apple9_fs_epilog *
hk_apple9_get_fs_epilog(struct hk_device *dev,
                        const struct agx_apple9_fs_epilog_key *key)
{
   return hk_apple9_part_cache_get(dev, &dev->apple9_fs_epilogs,
                                   hk_apple9_fs_epilog_hash,
                                   hk_apple9_fs_epilog_equal, key,
                                   hk_apple9_build_fs_epilog, NULL);
}

struct hk_apple9_cull_prolog {
   struct hk_apple9_part_entry base;
   struct agx_apple9_cull_prolog_key key;
   uint64_t program_id;
   uint16_t publication_count;
   uint32_t scratch_size;
   uint8_t atomic_frame_size;
   bool releases_zs;
};

HK_DEFINE_KEY_HASH_EQ(hk_apple9_cull_prolog, struct agx_apple9_cull_prolog_key)

static struct hk_apple9_part_entry *
hk_apple9_build_cull_prolog(struct hk_device *dev, const void *key_ptr,
                            UNUSED const void *ctx)
{
   const struct agx_apple9_cull_prolog_key *key = key_ptr;
   struct agx_shader_part part = {0};
   const char *reason = NULL;
   if (!agx_compile_apple9_cull_prolog(key, &part, &reason)) {
      fprintf(stderr, "Apple9 cull prolog: %s\n",
              reason ?: "unsupported cull distance prolog");
      free(part.binary);
      return NULL;
   }
   struct agx_shader_body *body = hk_apple9_upload_part(dev, &part);
   if (!body)
      return NULL;
   struct hk_apple9_cull_prolog *created = calloc(1, sizeof(*created));
   if (!created) {
      agx_shader_body_unreference(&dev->dev, body);
      return NULL;
   }
   memcpy(&created->key, key, sizeof(*key));
   created->base.body = body;
   created->base.key = &created->key;
   created->program_id = p_atomic_inc_return(&dev->apple9_last_program_id);
   created->publication_count = part.info.apple9_publication_count;
   created->scratch_size = part.info.scratch_size;
   created->atomic_frame_size = part.info.apple9_atomic_frame_size;
   created->releases_zs = part.info.apple9_releases_zs;
   return &created->base;
}

static struct hk_apple9_cull_prolog *
hk_apple9_get_cull_prolog(struct hk_device *dev,
                          const struct agx_apple9_cull_prolog_key *key)
{
   return hk_apple9_part_cache_get(dev, &dev->apple9_cull_prologs,
                                   hk_apple9_cull_prolog_hash,
                                   hk_apple9_cull_prolog_equal, key,
                                   hk_apple9_build_cull_prolog, NULL);
}

struct hk_apple9_stipple_prolog {
   struct hk_apple9_part_entry base;
   struct agx_apple9_stipple_prolog_key key;
   uint64_t program_id;
   uint16_t publication_count;
   uint32_t scratch_size;
   uint8_t atomic_frame_size;
   bool releases_zs;
};

HK_DEFINE_KEY_HASH_EQ(hk_apple9_stipple_prolog, struct agx_apple9_stipple_prolog_key)

static struct hk_apple9_part_entry *
hk_apple9_build_stipple_prolog(struct hk_device *dev, const void *key_ptr,
                               UNUSED const void *ctx)
{
   const struct agx_apple9_stipple_prolog_key *key = key_ptr;
   struct agx_shader_part part = {0};
   const char *reason = NULL;
   if (!agx_compile_apple9_stipple_prolog(key, &part, &reason)) {
      fprintf(stderr, "Apple9 stipple prolog: %s\n",
              reason ?: "unsupported line stipple prolog");
      free(part.binary);
      return NULL;
   }
   struct agx_shader_body *body = hk_apple9_upload_part(dev, &part);
   if (!body)
      return NULL;
   struct hk_apple9_stipple_prolog *created = calloc(1, sizeof(*created));
   if (!created) {
      agx_shader_body_unreference(&dev->dev, body);
      return NULL;
   }
   memcpy(&created->key, key, sizeof(*key));
   created->base.body = body;
   created->base.key = &created->key;
   created->program_id = p_atomic_inc_return(&dev->apple9_last_program_id);
   created->publication_count = part.info.apple9_publication_count;
   created->scratch_size = part.info.scratch_size;
   created->atomic_frame_size = part.info.apple9_atomic_frame_size;
   created->releases_zs = part.info.apple9_releases_zs;
   return &created->base;
}

static struct hk_apple9_stipple_prolog *
hk_apple9_get_stipple_prolog(struct hk_device *dev,
                             const struct agx_apple9_stipple_prolog_key *key)
{
   return hk_apple9_part_cache_get(dev, &dev->apple9_stipple_prologs,
                                   hk_apple9_stipple_prolog_hash,
                                   hk_apple9_stipple_prolog_equal, key,
                                   hk_apple9_build_stipple_prolog, NULL);
}

struct hk_apple9_stats_prolog {
   struct agx_shader_body *body;
   uint16_t publication_count;
   uint32_t scratch_size;
   uint8_t atomic_frame_size;
};

static struct hk_apple9_stats_prolog *
hk_apple9_get_stats_prolog(struct hk_device *dev)
{
   simple_mtx_lock(&dev->apple9_stats_prolog.lock);
   if (dev->apple9_stats_prolog.prolog) {
      struct hk_apple9_stats_prolog *found = dev->apple9_stats_prolog.prolog;
      simple_mtx_unlock(&dev->apple9_stats_prolog.lock);
      return found;
   }
   simple_mtx_unlock(&dev->apple9_stats_prolog.lock);

   nir_shader *nir = hk_apple9_build_fs_stats_prolog_nir();
   struct agx_apple9_blend blend = {
      .use_epilog = true,
      .dynamic_samples = true,
      .writes_memory_stats_only = true,
   };
   struct agx_shader_part part = {0};
   const char *reason = NULL;
   const enum agx_arch arch =
      agx_is_apple10(&dev->dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
   bool ok = agx_compile_apple9_fragment_mrt_arch(nir, arch, NULL, &blend, 0,
                                                  &part, &reason);
   ralloc_free(nir);
   if (!ok) {
      fprintf(stderr, "Apple9 FS stats prolog: %s\n",
              reason ?: "compilation failed");
      free(part.binary);
      return NULL;
   }
   if (part.info.apple9_preamble_size != 0 ||
       part.info.apple9_resource_count != 2 ||
       part.info.apple9_resource_binding[0] !=
          AGX_APPLE9_GRAPHICS_SYSVAL_BINDING ||
       part.info.apple9_resource_binding[1] != 0) {
      fprintf(stderr,
              "Apple9 FS stats prolog ABI mismatch: preamble=%u res=%u (%u, %u)\n",
              part.info.apple9_preamble_size, part.info.apple9_resource_count,
              part.info.apple9_resource_binding[0],
              part.info.apple9_resource_binding[1]);
      free(part.binary);
      return NULL;
   }

   struct agx_shader_body *body = hk_apple9_upload_part(dev, &part);
   if (!body)
      return NULL;

   struct hk_apple9_stats_prolog *created = calloc(1, sizeof(*created));
   if (!created) {
      agx_shader_body_unreference(&dev->dev, body);
      return NULL;
   }
   created->body = body;
   created->publication_count = part.info.apple9_publication_count;
   created->scratch_size = part.info.scratch_size;
   created->atomic_frame_size = part.info.apple9_atomic_frame_size;

   simple_mtx_lock(&dev->apple9_stats_prolog.lock);
   if (dev->apple9_stats_prolog.prolog) {
      struct hk_apple9_stats_prolog *existing = dev->apple9_stats_prolog.prolog;
      simple_mtx_unlock(&dev->apple9_stats_prolog.lock);
      agx_shader_body_unreference(&dev->dev, created->body);
      free(created);
      return existing;
   }
   dev->apple9_stats_prolog.prolog = created;
   simple_mtx_unlock(&dev->apple9_stats_prolog.lock);
   return created;
}

struct hk_apple9_sw_vs_prolog {
   struct hk_apple9_part_entry base;
   struct agx_apple9_sw_vs_prolog_key key;
   struct agx_apple9_compute_profile profile;
};

HK_DEFINE_KEY_HASH_EQ(hk_apple9_sw_vs_prolog, struct agx_apple9_sw_vs_prolog_key)

static struct hk_apple9_part_entry *
hk_apple9_build_sw_vs_prolog(struct hk_device *dev, const void *key_ptr,
                             UNUSED const void *ctx)
{
   const struct agx_apple9_sw_vs_prolog_key *key = key_ptr;
   struct agx_shader_part part = {0};
   struct agx_apple9_compute_profile profile = {0};
   const char *reason = NULL;
   if (!agx_compile_apple9_sw_vs_prolog_key(key, &part, &profile, &reason)) {
      fprintf(stderr, "Apple9 SW-VS prolog: %s\n",
              reason ?: "unsupported SW vertex input");
      free(part.binary);
      return NULL;
   }
   struct agx_shader_body *body = hk_apple9_upload_part(dev, &part);
   if (!body)
      return NULL;
   struct hk_apple9_sw_vs_prolog *created = calloc(1, sizeof(*created));
   if (!created) {
      agx_shader_body_unreference(&dev->dev, body);
      return NULL;
   }
   memcpy(&created->key, key, sizeof(*key));
   created->base.body = body;
   created->base.key = &created->key;
   created->profile = profile;
   return &created->base;
}

static struct hk_apple9_sw_vs_prolog *
hk_apple9_get_sw_vs_prolog(struct hk_device *dev,
                           const struct agx_apple9_sw_vs_prolog_key *key)
{
   return hk_apple9_part_cache_get(dev, &dev->apple9_sw_vs_prologs,
                                   hk_apple9_sw_vs_prolog_hash,
                                   hk_apple9_sw_vs_prolog_equal, key,
                                   hk_apple9_build_sw_vs_prolog, NULL);
}

#define HK_APPLE9_LINKED_ENTRY_CACHE_SIZE 4096
#define HK_APPLE9_LINKED_STUB_5_MAX_BYTES 82

static size_t
hk_apple9_build_linked_stub_5(uint8_t *out, size_t capacity, uint64_t code_va,
                              uint64_t s1, uint64_t s2, uint64_t s3,
                              uint64_t s4, uint64_t s5)
{
   if (!out || !s1 || !s2 || !s3 || !s4 || !s5 ||
       ((code_va | s1 | s2 | s3 | s4 | s5) & 1) ||
       capacity < HK_APPLE9_LINKED_STUB_5_MAX_BYTES)
      return 0;

   size_t pos = 0;
   const uint8_t push[4] = {0x0f, 0x05, 0x54, 0x1a};
   memcpy(out + pos, push, 4);
   pos += 4;

   const uint64_t calls[4] = {s1, s2, s3, s4};
   for (unsigned i = 0; i < 4; ++i) {
      int64_t disp = (int64_t)calls[i] - (int64_t)(code_va + pos);
      if (disp < -(int64_t)UINT32_MAX || disp > UINT32_MAX ||
          !agx_apple9_encode_call(out + pos, 0, disp))
         return 0;
      pos += 10;
      if (!agx_apple9_encode_exec_pop(out + pos, 2))
         return 0;
      pos += 6;
   }

   int64_t jmp_disp = (int64_t)s5 - (int64_t)(code_va + pos);
   if (jmp_disp < -(int64_t)UINT32_MAX || jmp_disp > UINT32_MAX ||
       !agx_apple9_encode_branch(out + pos, true, jmp_disp))
      return 0;
   pos += 10;
   const uint32_t stop = 0x0e;
   memcpy(out + pos, &stop, 4);
   pos += 4;
   return pos;
}

struct hk_apple9_linked_entry_key {
   uint64_t first_addr;
   uint64_t second_addr;
   uint64_t third_addr;
   uint64_t fourth_addr;
   uint64_t fifth_addr;
   uint64_t preamble_addr;
   uint32_t frame_extent;
   uint16_t publication_count;
   uint8_t stage_kind; /* 0 = vertex, 1 = fragment, 2 = compute */
};

struct hk_apple9_linked_entry {
   struct hk_apple9_lru_entry lru;
   struct hk_apple9_linked_entry_key key;
   struct agx_shader_body *fourth_ref;
   struct agx_shader_body *fifth_ref;
   struct agx_shader_body *stub_ref;
   uint64_t program_id;
};

HK_DEFINE_KEY_HASH_EQ(hk_apple9_linked_entry, struct hk_apple9_linked_entry_key)

static void
hk_apple9_linked_entry_destroy(struct agx_device *dev,
                               struct agx_shader_body *body)
{
   struct hk_apple9_linked_entry *entry =
      container_of(body, struct hk_apple9_linked_entry, lru.body);
   agx_shader_body_unreference(dev, entry->lru.body.first_ref);
   agx_shader_body_unreference(dev, entry->lru.body.second_ref);
   agx_shader_body_unreference(dev, entry->lru.body.third_ref);
   agx_shader_body_unreference(dev, entry->fourth_ref);
   agx_shader_body_unreference(dev, entry->fifth_ref);
   agx_shader_body_unreference(dev, entry->stub_ref);
   free(entry);
}

struct hk_apple9_linked_build_ctx {
   struct agx_shader_body *first, *second, *third, *fourth, *fifth;
};

static struct agx_bo *
hk_apple9_find_preamble_bo(const struct hk_apple9_linked_build_ctx *ctx,
                           uint64_t preamble_addr)
{
   if (!preamble_addr)
      return NULL;
   const struct agx_shader_body *bodies[5] = {
      ctx->first, ctx->second, ctx->third, ctx->fourth, ctx->fifth,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bodies); ++i) {
      if (!bodies[i] || !bodies[i]->bo)
         continue;
      struct agx_bo *bo = bodies[i]->bo;
      if (preamble_addr >= bo->va->addr &&
          preamble_addr - bo->va->addr < bo->size)
         return bo;
   }
   return NULL;
}

static struct hk_apple9_lru_entry *
hk_apple9_build_linked_entry(struct hk_device *dev, const void *key_ptr,
                             const void *ctx_ptr)
{
   const struct hk_apple9_linked_entry_key *key = key_ptr;
   const struct hk_apple9_linked_build_ctx *ctx = ctx_ptr;
   struct agx_shader_body *raw_stub = NULL;
   const bool apple10 = agx_is_apple10(&dev->dev);
   if (apple10) {
      uint64_t stages[5];
      unsigned nstages = 0;
      if (ctx->first)
         stages[nstages++] = ctx->first->addr;
      if (ctx->second)
         stages[nstages++] = ctx->second->addr;
      if (ctx->third)
         stages[nstages++] = ctx->third->addr;
      if (ctx->fourth)
         stages[nstages++] = ctx->fourth->addr;
      if (ctx->fifth)
         stages[nstages++] = ctx->fifth->addr;
      void *map = NULL;
      raw_stub = hk_apple9_body_alloc_raw(dev, AGX_APPLE10_LINKED_STUB_MAX_BYTES,
                                          &map);
      if (!raw_stub)
         return NULL;
      if (!agx_apple10_build_linked_stub(map, AGX_APPLE10_LINKED_STUB_MAX_BYTES,
                                         raw_stub->addr, stages, nstages)) {
         agx_shader_body_unreference(&dev->dev, raw_stub);
         return NULL;
      }
   } else if (ctx->fourth) {
      void *map = NULL;
      size_t stub_bytes = ctx->fifth ? HK_APPLE9_LINKED_STUB_5_MAX_BYTES
                                     : AGX_APPLE9_LINKED_STUB_4_MAX_BYTES;
      raw_stub = hk_apple9_body_alloc_raw(dev, stub_bytes, &map);
      if (!raw_stub)
         return NULL;
      size_t built = ctx->fifth
         ? hk_apple9_build_linked_stub_5(map, stub_bytes, raw_stub->addr,
                                         ctx->first->addr, ctx->second->addr,
                                         ctx->third->addr, ctx->fourth->addr,
                                         ctx->fifth->addr)
         : agx_apple9_build_linked_stub_4(map, stub_bytes, raw_stub->addr,
                                          ctx->first->addr, ctx->second->addr,
                                          ctx->third->addr, ctx->fourth->addr);
      if (!built) {
         agx_shader_body_unreference(&dev->dev, raw_stub);
         return NULL;
      }
   }

   struct hk_apple9_linked_entry *result = calloc(1, sizeof(*result));
   if (!result) {
      if (raw_stub)
         agx_shader_body_unreference(&dev->dev, raw_stub);
      return NULL;
   }
   memcpy(&result->key, key, sizeof(*key));
   result->lru.key = &result->key;
   result->program_id = p_atomic_inc_return(&dev->apple9_last_program_id);
   agx_shader_body_reference(ctx->first);
   agx_shader_body_reference(ctx->second);
   if (ctx->third)
      agx_shader_body_reference(ctx->third);
   if (ctx->fourth)
      agx_shader_body_reference(ctx->fourth);
   if (ctx->fifth)
      agx_shader_body_reference(ctx->fifth);
   result->fourth_ref = ctx->fourth;
   result->fifth_ref = ctx->fifth;
   result->stub_ref = raw_stub;
   result->lru.body = (struct agx_shader_body){
      .bo = raw_stub ? raw_stub->bo : ctx->first->bo,
      .preamble_bo = hk_apple9_find_preamble_bo(ctx, key->preamble_addr),
      .addr = raw_stub ? raw_stub->addr : ctx->first->addr,
      .mid_addr = raw_stub ? 0 : (ctx->third ? ctx->second->addr : 0),
      .tail_addr = raw_stub ? 0 : (ctx->third ? ctx->third->addr : ctx->second->addr),
      .first_ref = ctx->first,
      .second_ref = ctx->second,
      .third_ref = ctx->third,
      .refcnt = 2, /* 1 for cache + 1 for caller */
      .destroy = hk_apple9_linked_entry_destroy,
   };
   return &result->lru;
}

/* Returns a referenced linked entry (2-stage when third == NULL, 3-stage when
 * third != NULL and fourth == NULL, or a slab-allocated 4/5-stage stub when
 * fourth != NULL; Apple10 always emits a slab-allocated stub); caller must
 * unreference &entry->lru.body once pinned or unused. */
static struct hk_apple9_linked_entry *
hk_apple9_get_linked_entry(struct hk_device *dev,
                           struct agx_shader_body *first,
                           struct agx_shader_body *second,
                           struct agx_shader_body *third,
                           struct agx_shader_body *fourth,
                           struct agx_shader_body *fifth,
                           uint64_t preamble_addr, uint32_t frame_extent,
                           uint16_t publication_count, uint8_t stage_kind)
{
   struct hk_apple9_linked_entry_key key;
   memset(&key, 0, sizeof(key));
   key.first_addr = first->addr;
   key.second_addr = second->addr;
   key.third_addr = third ? third->addr : 0;
   key.fourth_addr = fourth ? fourth->addr : 0;
   key.fifth_addr = fifth ? fifth->addr : 0;
   key.preamble_addr = preamble_addr;
   key.frame_extent = frame_extent;
   key.publication_count = publication_count;
   key.stage_kind = stage_kind;

   const struct hk_apple9_linked_build_ctx ctx = {
      .first = first, .second = second, .third = third,
      .fourth = fourth, .fifth = fifth,
   };
   return hk_apple9_lru_cache_get(dev, &dev->apple9_linked_entries,
                                  hk_apple9_linked_entry_hash,
                                  hk_apple9_linked_entry_equal, &key,
                                  HK_APPLE9_LINKED_ENTRY_CACHE_SIZE,
                                  hk_apple9_build_linked_entry, &ctx);
}

#define HK_APPLE9_TRAMPOLINE_CACHE_SIZE 4096

struct hk_apple9_per_sample_trampoline_key {
   uint64_t prolog_addr;
   uint64_t prolog2_addr;
   uint64_t main_addr;
   uint64_t epilog_addr;
   uint64_t preamble_addr;
   uint32_t frame_extent;
   uint16_t publication_count;
   uint16_t tile_access_mode;
   uint8_t samples;
   bool emit_zs_release;
   bool emit_tile_fence;
};

struct hk_apple9_per_sample_trampoline {
   struct hk_apple9_lru_entry lru;
   struct hk_apple9_per_sample_trampoline_key key;
   struct agx_shader_body *prolog_ref;
   struct agx_shader_body *prolog2_ref;
   uint64_t program_id;
};

HK_DEFINE_KEY_HASH_EQ(hk_apple9_per_sample_trampoline,
                      struct hk_apple9_per_sample_trampoline_key)

static void
hk_apple9_per_sample_trampoline_destroy(struct agx_device *dev,
                                        struct agx_shader_body *body)
{
   struct hk_apple9_per_sample_trampoline *tramp =
      container_of(body, struct hk_apple9_per_sample_trampoline, lru.body);
   agx_shader_body_unreference(dev, tramp->lru.body.first_ref);
   agx_shader_body_unreference(dev, tramp->lru.body.second_ref);
   agx_shader_body_unreference(dev, tramp->lru.body.third_ref);
   agx_shader_body_unreference(dev, tramp->prolog_ref);
   agx_shader_body_unreference(dev, tramp->prolog2_ref);
   free(tramp);
}

struct hk_apple9_tramp_build_ctx {
   struct agx_shader_body *prolog, *prolog2, *fs_main, *epilog;
};

static struct hk_apple9_lru_entry *
hk_apple9_build_per_sample_trampoline(struct hk_device *dev,
                                      const void *key_ptr, const void *ctx_ptr)
{
   const struct hk_apple9_per_sample_trampoline_key *key = key_ptr;
   const struct hk_apple9_tramp_build_ctx *ctx = ctx_ptr;
   void *map = NULL;
   struct agx_shader_body *raw = hk_apple9_body_alloc_raw(
      dev, AGX_APPLE9_PER_SAMPLE_TRAMPOLINE_MAX_BYTES, &map);
   if (!raw)
      return NULL;
   size_t len = agx_is_apple10(&dev->dev)
      ? agx_apple10_build_per_sample_trampoline_prologs(
           map, AGX_APPLE9_PER_SAMPLE_TRAMPOLINE_MAX_BYTES, raw->addr,
           key->samples, key->prolog_addr, key->prolog2_addr, key->main_addr,
           key->epilog_addr, key->tile_access_mode, key->emit_zs_release,
           key->emit_tile_fence)
      : agx_apple9_build_per_sample_trampoline_prologs(
           map, AGX_APPLE9_PER_SAMPLE_TRAMPOLINE_MAX_BYTES, raw->addr,
           key->samples, key->prolog_addr, key->prolog2_addr, key->main_addr,
           key->epilog_addr, key->tile_access_mode, key->emit_zs_release,
           key->emit_tile_fence);
   if (!len) {
      agx_shader_body_unreference(&dev->dev, raw);
      return NULL;
   }

   struct hk_apple9_per_sample_trampoline *created = calloc(1, sizeof(*created));
   if (!created) {
      agx_shader_body_unreference(&dev->dev, raw);
      return NULL;
   }
   memcpy(&created->key, key, sizeof(*key));
   created->lru.key = &created->key;
   created->program_id = p_atomic_inc_return(&dev->apple9_last_program_id);
   agx_shader_body_reference(ctx->fs_main);
   agx_shader_body_reference(ctx->epilog);
   if (ctx->prolog)
      agx_shader_body_reference(ctx->prolog);
   if (ctx->prolog2)
      agx_shader_body_reference(ctx->prolog2);
   created->prolog_ref = ctx->prolog;
   created->prolog2_ref = ctx->prolog2;
   created->lru.body = (struct agx_shader_body){
      .bo = raw->bo,
      .preamble_bo = key->preamble_addr ? ctx->fs_main->bo : NULL,
      .addr = raw->addr,
      .first_ref = raw,
      .second_ref = ctx->fs_main,
      .third_ref = ctx->epilog,
      .refcnt = 2, /* 1 for cache + 1 for caller */
      .destroy = hk_apple9_per_sample_trampoline_destroy,
   };
   return &created->lru;
}

static struct hk_apple9_per_sample_trampoline *
hk_apple9_get_per_sample_trampoline(
   struct hk_device *dev, struct agx_shader_body *prolog,
   struct agx_shader_body *prolog2, struct agx_shader_body *fs_main,
   struct agx_shader_body *epilog, uint8_t samples, uint16_t tile_access_mode,
   bool emit_zs_release, bool emit_tile_fence, uint64_t preamble_addr,
   uint32_t frame_extent, uint16_t publication_count)
{
   struct hk_apple9_per_sample_trampoline_key key;
   memset(&key, 0, sizeof(key));
   key.prolog_addr = prolog ? prolog->addr : 0;
   key.prolog2_addr = prolog2 ? prolog2->addr : 0;
   key.main_addr = fs_main->addr;
   key.epilog_addr = epilog->addr;
   key.preamble_addr = preamble_addr;
   key.frame_extent = frame_extent;
   key.publication_count = publication_count;
   key.tile_access_mode = tile_access_mode;
   key.samples = samples;
   key.emit_zs_release = emit_zs_release;
   key.emit_tile_fence = emit_tile_fence;

   const struct hk_apple9_tramp_build_ctx ctx = {
      .prolog = prolog, .prolog2 = prolog2,
      .fs_main = fs_main, .epilog = epilog,
   };
   return hk_apple9_lru_cache_get(dev, &dev->apple9_per_sample_trampolines,
                                  hk_apple9_per_sample_trampoline_hash,
                                  hk_apple9_per_sample_trampoline_equal, &key,
                                  HK_APPLE9_TRAMPOLINE_CACHE_SIZE,
                                  hk_apple9_build_per_sample_trampoline, &ctx);
}

struct hk_apple9_vs_vary_key {
   uint64_t vs_program_id;
   uint64_t flat_mask;
   uint64_t linear_mask;
};

struct hk_apple9_vs_vary_variant {
   struct hk_apple9_part_entry base;
   struct hk_apple9_vs_vary_key key;
   uint64_t program_id;
   struct agx_apple9_varying_layout varyings;
};

HK_DEFINE_KEY_HASH_EQ(hk_apple9_vs_vary, struct hk_apple9_vs_vary_key)

static struct hk_apple9_part_entry *
hk_apple9_build_vs_vary_variant(struct hk_device *dev, const void *key_ptr,
                                const void *ctx_ptr)
{
   const struct hk_apple9_vs_vary_key *key = key_ptr;
   const struct hk_shader *vs = ctx_ptr;
   uint8_t *patched = malloc(vs->code_size);
   if (!patched)
      return NULL;
   struct agx_apple9_varying_layout new_layout = {0};
   if (!agx_apple9_patch_vs_varyings(vs->code_ptr, vs->code_size, &vs->b.info,
                                     key->flat_mask, key->linear_mask, patched,
                                     &new_layout)) {
      free(patched);
      return NULL;
   }
   struct hk_shader upload = {
      .code_ptr = patched,
      .code_size = vs->code_size,
      .data_ptr = vs->data_ptr,
      .data_size = vs->data_size,
   };
   struct agx_shader_body *body = hk_apple9_body_upload(dev, &upload);
   free(patched);
   if (!body)
      return NULL;
   struct hk_apple9_vs_vary_variant *created = calloc(1, sizeof(*created));
   if (!created) {
      agx_shader_body_unreference(&dev->dev, body);
      return NULL;
   }
   memcpy(&created->key, key, sizeof(*key));
   created->base.body = body;
   created->base.key = &created->key;
   created->program_id = p_atomic_inc_return(&dev->apple9_last_program_id);
   created->varyings = new_layout;
   return &created->base;
}

static struct hk_apple9_vs_vary_variant *
hk_apple9_get_vs_vary_variant(struct hk_device *dev,
                              const struct hk_shader *vs,
                              uint64_t fs_flat, uint64_t fs_linear)
{
   if (!vs || !vs->code_ptr || !vs->code_size || !vs->apple9_program_id ||
       !vs->b.info.apple9_vary_relocs_valid)
      return NULL;

   uint64_t written = 0;
   for (unsigned s = 0; s < ARRAY_SIZE(vs->b.info.apple9_varyings.mask); ++s) {
      if (vs->b.info.apple9_varyings.mask[s])
         written |= BITFIELD64_BIT(s);
   }
   struct hk_apple9_vs_vary_key key;
   memset(&key, 0, sizeof(key));
   key.vs_program_id = vs->apple9_program_id;
   key.flat_mask = fs_flat & written;
   key.linear_mask = fs_linear & written;

   return hk_apple9_part_cache_get(dev, &dev->apple9_vs_vary_variants,
                                   hk_apple9_vs_vary_hash,
                                   hk_apple9_vs_vary_equal, &key,
                                   hk_apple9_build_vs_vary_variant, vs);
}

void
hk_apple9_shader_caches_init(struct hk_device *dev)
{
   simple_mtx_init(&dev->apple9_vs_prologs.lock, mtx_plain);
   simple_mtx_init(&dev->apple9_fs_epilogs.lock, mtx_plain);
   simple_mtx_init(&dev->apple9_cull_prologs.lock, mtx_plain);
   simple_mtx_init(&dev->apple9_stipple_prologs.lock, mtx_plain);
   simple_mtx_init(&dev->apple9_sw_vs_prologs.lock, mtx_plain);
   simple_mtx_init(&dev->apple9_vs_vary_variants.lock, mtx_plain);
   simple_mtx_init(&dev->apple9_linked_entries.lock, mtx_plain);
   list_inithead(&dev->apple9_linked_entries.lru);
   simple_mtx_init(&dev->apple9_per_sample_trampolines.lock, mtx_plain);
   list_inithead(&dev->apple9_per_sample_trampolines.lru);
   simple_mtx_init(&dev->apple9_stats_prolog.lock, mtx_plain);
}

void
hk_apple9_shader_caches_finish(struct hk_device *dev)
{
   hk_apple9_lru_cache_finish(dev, &dev->apple9_per_sample_trampolines);
   hk_apple9_lru_cache_finish(dev, &dev->apple9_linked_entries);
   hk_apple9_part_cache_finish(dev, &dev->apple9_vs_vary_variants);
   hk_apple9_part_cache_finish(dev, &dev->apple9_cull_prologs);
   hk_apple9_part_cache_finish(dev, &dev->apple9_stipple_prologs);
   if (dev->apple9_stats_prolog.prolog) {
      agx_shader_body_unreference(&dev->dev, dev->apple9_stats_prolog.prolog->body);
      free(dev->apple9_stats_prolog.prolog);
      dev->apple9_stats_prolog.prolog = NULL;
   }
   hk_apple9_part_cache_finish(dev, &dev->apple9_sw_vs_prologs);
   hk_apple9_part_cache_finish(dev, &dev->apple9_vs_prologs);
   hk_apple9_part_cache_finish(dev, &dev->apple9_fs_epilogs);
}

void
hk_apple9_shader_caches_destroy_locks(struct hk_device *dev)
{
   simple_mtx_destroy(&dev->apple9_per_sample_trampolines.lock);
   simple_mtx_destroy(&dev->apple9_sw_vs_prologs.lock);
   simple_mtx_destroy(&dev->apple9_stats_prolog.lock);
   simple_mtx_destroy(&dev->apple9_stipple_prologs.lock);
   simple_mtx_destroy(&dev->apple9_cull_prologs.lock);
   simple_mtx_destroy(&dev->apple9_vs_vary_variants.lock);
   simple_mtx_destroy(&dev->apple9_linked_entries.lock);
   simple_mtx_destroy(&dev->apple9_fs_epilogs.lock);
   simple_mtx_destroy(&dev->apple9_vs_prologs.lock);
}

void
hk_apple9_dispatch_sw_vs_prolog(
   struct hk_cmd_buffer *cmd, struct hk_cs *cs, struct hk_shader *s,
   struct agx_grid grid, const struct hk_apple9_prerast_bindings *bindings)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   if (!s->apple9_body) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   struct agx_apple9_sw_vs_prolog_key pkey;
   memset(&pkey, 0, sizeof(pkey));
   pkey.base.arch =
      agx_is_apple10(&dev->dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
   hk_apple9_copy_vs_prolog_iface(&pkey.base.iface, &s->b.info.apple9_vs_prolog);
   pkey.base.draw_params_ubo = HK_APPLE9_DRAW_PARAMS_BINDING;
   pkey.base.buffer_descriptor_ubo = HK_APPLE9_VERTEX_BUFFERS_BINDING;
   pkey.base.dynamic_stride = true;
   pkey.base.unbounded = s->info.apple9_vertex_unbounded;
   pkey.vertex_params_ubo = 0;
   pkey.vertex_params_offset_B = hk_root_descriptor_offset(draw.vertex_params);
   pkey.descriptor_tables =
      s->info.apple9.abi == AGX_APPLE9_COMPUTE_ABI_DESCRIPTOR_TABLES;
   if (dyn->vi) {
      u_foreach_bit(a, pkey.base.iface.attribs_read) {
         if (!(dyn->vi->attributes_valid & BITFIELD_BIT(a)))
            continue;
         const struct vk_vertex_attribute_state *attr = &dyn->vi->attributes[a];
         const struct vk_vertex_binding_state *binding =
            &dyn->vi->bindings[attr->binding];
         pkey.base.format[a] = vk_format_to_pipe_format(attr->format);
         pkey.base.offset[a] = attr->offset;
         pkey.base.buffer[a] = attr->binding;
         pkey.base.divisor[a] =
            binding->input_rate != VK_VERTEX_INPUT_RATE_INSTANCE ? 0
            : binding->divisor ? binding->divisor
                               : AGX_APPLE9_VERTEX_DIVISOR_ZERO;
      }
   }
   struct hk_apple9_sw_vs_prolog *prolog =
      hk_apple9_get_sw_vs_prolog(dev, &pkey);
   if (!prolog) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   struct agx_apple9_compute_profile merged = s->info.apple9;
   merged.publication_count =
      MAX2(merged.publication_count, prolog->profile.publication_count);
   merged.scratch_size = MAX2(merged.scratch_size, prolog->profile.scratch_size);
   merged.atomic_frame_size =
      MAX2(merged.atomic_frame_size, prolog->profile.atomic_frame_size);
   merged.resource_read_mask |= prolog->profile.resource_read_mask;

   uint64_t preamble_addr =
      merged.preamble_size ? s->apple9_body->addr + merged.preamble_offset : 0;
   struct hk_apple9_linked_entry *linked = hk_apple9_get_linked_entry(
      dev, prolog->base.body, s->apple9_body, NULL, NULL, NULL, preamble_addr,
      MAX2(merged.scratch_size, merged.atomic_frame_size),
      merged.publication_count, 2 /* compute */);
   if (!linked) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   hk_apple9_dispatch(cmd, cs, &linked->lru.body, &merged, grid,
                      cmd->state.gfx.root, s, bindings);
   agx_shader_body_unreference(&dev->dev, &linked->lru.body);
}

struct hk_shader *
hk_apple9_select_mesh_rast(struct hk_cmd_buffer *cmd,
                           struct hk_api_shader *mesh)
{
   struct hk_shader *mesh_main = &mesh->variants[HK_MESH_VARIANT_MAIN];
   struct hk_shader *mesh_rast = &mesh->variants[HK_MESH_VARIANT_RAST];
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct hk_shader *fs =
      gfx->shaders[MESA_SHADER_FRAGMENT]
         ? hk_only_variant(gfx->shaders[MESA_SHADER_FRAGMENT])
         : NULL;

   bool fs_has_pv =
      fs && (fs->info.fs.per_vertex_copies || fs->info.fs.per_vertex_bary[0] ||
             fs->info.fs.per_vertex_bary[1]);
   bool want_pp =
      dyn->rs.polygon_mode == VK_POLYGON_MODE_POINT &&
      mesh_main->info.mesh.prim == MESA_PRIM_TRIANGLES && !fs_has_pv &&
      (!fs || fs == hk_only_variant(dev->null_fs) || fs->info.fs.polygon_points);
   bool want_stipple =
      dyn->rs.line.stipple.enable && mesh_main->info.mesh.prim == MESA_PRIM_LINES;

   bool need_meta = want_pp != mesh_rast->info.mesh.polygon_points;
   if (!need_meta && want_stipple &&
       !(mesh_rast->b.info.apple9_varyings.mask[VARYING_SLOT_TEX6]))
      need_meta = true;
   if (!need_meta && !want_pp && fs_has_pv) {
      for (unsigned m = 0; m < 2; ++m) {
         uint8_t bslot = fs->info.fs.per_vertex_bary[m];
         if (bslot && !mesh_rast->b.info.apple9_varyings.mask[bslot])
            need_meta = true;
      }
      for (unsigned j = 0; j < fs->info.fs.per_vertex_copies; ++j) {
         for (unsigned k = 0; k < 3; ++k) {
            unsigned slot = hk_per_vertex_copy_slot(
               fs->info.fs.per_vertex_copy_base[j], k);
            if (!mesh_rast->b.info.apple9_varyings.mask[slot])
               need_meta = true;
         }
      }
   }
   if (!need_meta)
      return mesh_rast;

   struct hk_api_shader *meta = hk_apple9_mesh_rast_meta(
      dev, mesh_main, fs, want_stipple, want_pp);
   return meta ? &meta->variants[HK_VS_VARIANT_HW] : mesh_rast;
}

/* These inputs depend on attachment dimensions and clear values, not on which
 * helper loads/stores them. Immutable pool storage can also be shared by later
 * renders with identical inputs until the command buffer is reset. */
static bool
hk_apple9_render_inputs(struct hk_cmd_buffer *cmd,
                        struct hk_rendering_state *render)
{
   if (render->apple9_arguments)
      return true;

   uint32_t params[48] = {0};
   uint32_t dimensions[HK_MAX_RTS][5] = {0};
   uint32_t samples = MAX2(render->tilebuffer.nr_samples, 1);
   bool layered = render->cr.layers > 1;
   for (unsigned rt = 0; rt < render->color_att_count; ++rt) {
      const struct hk_image_view *view = render->color_att[rt].iview;
      if (!view)
         continue;
      memcpy(&params[16 + rt * 4], render->color_att[rt].clear_colour, 16);
      memcpy(dimensions[rt], view->apple9_render[layered].dimensions, 16);
      dimensions[rt][4] = samples;
   }
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   uint64_t sysvals = gfx->apple9_render_sysvals;
   if (!sysvals || memcmp(dimensions, gfx->apple9_render_dimensions,
                          sizeof(dimensions))) {
      uint8_t metadata[AGX_APPLE9_RUNTIME_SYSVAL_SIZE] = {0};
      for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt) {
         memcpy(metadata + AGX_APPLE9_TEXTURE_INFO_OFFSET +
                   rt * AGX_APPLE9_TEXTURE_INFO_STRIDE,
                dimensions[rt], sizeof(dimensions[rt]));
      }
      sysvals = hk_pool_upload(cmd, metadata, sizeof(metadata), 64);
      if (!sysvals)
         return false;
      gfx->apple9_render_sysvals = sysvals;
      memcpy(gfx->apple9_render_dimensions, dimensions, sizeof(dimensions));
   }
   uint64_t arguments = hk_pool_upload_last(cmd, HK_UPLOAD_LAST_RENDER_PARAMS,
                                            params, sizeof(params), 16);
   if (!sysvals || !arguments)
      return false;
   render->apple9_sysvals = sysvals;
   render->apple9_arguments = arguments;
   return true;
}

struct hk_bg_eot
hk_apple9_build_bg_eot(struct hk_cmd_buffer *cmd,
                       struct hk_rendering_state *render,
                       bool store, bool partial, bool incomplete)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   /* Keys are hashed as bytes, including padding. */
   struct agx_apple9_tilebuffer_key key;
   memset(&key, 0, sizeof(key));
   key.count = render->color_att_count;
   key.samples = MAX2(render->tilebuffer.nr_samples, 1);
   key.store = store;
   key.layered = render->cr.layers > 1;
   struct agx_apple9_blend blend[8] = {0};
   unsigned tile_bytes = 0;
   VkResult error = VK_ERROR_FEATURE_NOT_PRESENT;
   if (key.count > 8)
      goto fail;

   for (unsigned rt = 0; rt < key.count; ++rt) {
      struct hk_image_view *view = render->color_att[rt].iview;
      key.formats[rt] = view ? hk_format_to_pipe_format(view->vk.format)
                             : PIPE_FORMAT_R8G8B8A8_UNORM;
      blend[rt].format = key.formats[rt];
      blend[rt].samples = key.samples;
      tile_bytes += 4 * agx_apple9_color_words(key.formats[rt]);
      if (!view)
         continue;
      const struct hk_attachment *att = &render->color_att[rt];
      bool load =
         partial || incomplete || att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD;
      bool clear = !load && att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
      bool write =
         !(render->no_store_color_mask & BITFIELD_BIT(rt)) &&
         (partial || att->store_op == VK_ATTACHMENT_STORE_OP_STORE ||
          att->resolve_mode != VK_RESOLVE_MODE_NONE);
      if (store && !partial && (render->hw_resolve_mask & BITFIELD_BIT(rt))) {
         /* Native HW EOT PBE resolve exports binding (8 + rt) directly into
          * the 1x resolve attachment; only keep the MSAA store (binding rt)
          * when the API also requested STORE_OP_STORE. */
         key.resolve_1x_mask |= BITFIELD_BIT(rt);
         if (render->hw_resolve_sample0_mask & BITFIELD_BIT(rt))
            key.resolve_sample0_mask |= BITFIELD_BIT(rt);
         write = !(render->no_store_color_mask & BITFIELD_BIT(rt)) &&
                 att->store_op == VK_ATTACHMENT_STORE_OP_STORE;
      }
      if (store ? write : (load || clear))
         key.mask |= BITFIELD_BIT(rt);
      if (!store && clear)
         key.clear_mask |= BITFIELD_BIT(rt);
      if (!store && view->apple9_render[key.layered].array)
         key.array_mask |= BITFIELD_BIT(rt);
   }
   blend[0].samples = key.samples;
   if (tile_bytes > 128) {
      fprintf(stderr, "Apple9 tile helper: %u tile bytes at %u samples\n",
              tile_bytes, key.samples);
      goto fail;
   }
   struct hk_apple9_tile_helper *helper =
      hk_apple9_tile_helper(dev, &key, blend, &error);
   if (!helper)
      goto fail;
   const struct agx_shader_info *part_info = &helper->info;
   error = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   if (!hk_apple9_render_inputs(cmd, render))
      goto fail;
   const unsigned table_slots = key.resolve_1x_mask ? 16 : 8;
   struct agx_ptr textures =
      hk_pool_alloc(cmd, table_slots * AGX_APPLE9_TEXTURE_TABLE_STRIDE, 64);
   if (!textures.cpu)
      goto fail;
   unsigned slot = 0;
   error = VK_ERROR_FEATURE_NOT_PRESENT;
   u_foreach_bit(rt, part_info->apple9_texture_mask) {
      const struct hk_image_view *view =
         rt < key.count ? render->color_att[rt].iview : NULL;
      if (!view || !view->apple9_render[key.layered].texture_valid)
         goto fail;
      memcpy((uint8_t *)textures.cpu + slot++ * AGX_APPLE9_TEXTURE_TABLE_STRIDE,
             view->apple9_render[key.layered].texture,
             AGX_APPLE9_TEXTURE_TABLE_STRIDE);
   }
   u_foreach_bit(binding, part_info->apple9_image_mask) {
      const bool resolve_1x = binding >= 8;
      const unsigned rt = resolve_1x ? binding - 8 : binding;
      const struct hk_image_view *view =
         rt < key.count
            ? (resolve_1x ? render->color_att[rt].resolve_iview
                          : render->color_att[rt].iview)
            : NULL;
      uint8_t *store_pbe =
         (uint8_t *)textures.cpu + slot++ * AGX_APPLE9_TEXTURE_TABLE_STRIDE;
      /* Feedback-raw attachments store uncompressed; the prepacked store is
       * the compressed one. */
      if (!resolve_1x && view && (render->raw_color_mask & BITFIELD_BIT(rt))) {
         if (!hk_apple9_image_view_eot(view, key.layered, true, store_pbe)) {
            fprintf(stderr, "Apple9 tile helper: unsupported store image %u\n", rt);
            goto fail;
         }
         continue;
      }
      if (!view || !view->apple9_render[key.layered].store_valid)
         goto fail;
      memcpy(store_pbe, view->apple9_render[key.layered].store,
             AGX_APPLE9_TEXTURE_TABLE_STRIDE);
      if (resolve_1x && util_format_is_srgb(key.formats[rt]) &&
          !(key.resolve_sample0_mask & BITFIELD_BIT(rt)) &&
          !(render->color_att[rt].flags &
            VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR)) {
         uint64_t addr;
         memcpy(&addr, store_pbe + 8, sizeof(addr));
         addr |= AGX_APPLE9_PBE_ADDR_SRGB;
         memcpy(store_pbe + 8, &addr, sizeof(addr));
      }
   }
   uint64_t resources[AGX_APPLE9_MAX_GRAPHICS_BUFFERS] = {0};
   for (unsigned i = 0; i < part_info->apple9_resource_count; ++i) {
      unsigned binding = part_info->apple9_resource_binding[i];
      if (binding == 0)
         resources[i] = render->apple9_arguments;
      else if (binding == AGX_APPLE9_GRAPHICS_SYSVAL_BINDING)
         resources[i] = render->apple9_sysvals;
      else
         goto fail;
   }
   error = VK_ERROR_OUT_OF_HOST_MEMORY;
   uint64_t table = hk_pool_upload(
      cmd, resources, part_info->apple9_resource_count * sizeof(uint64_t), 64);
   if (part_info->apple9_resource_count && !table)
      goto fail;
   struct agx_apple9_render_stage shader = {
      .bo = helper->body->bo,
      .body = helper->body,
      .binary_size = part_info->binary_size,
      .preamble_offset = part_info->apple9_preamble_offset,
      .preamble_size = part_info->apple9_preamble_size,
      .publication_count = part_info->apple9_publication_count,
      .publication_count_valid = true,
      .scratch_size = part_info->scratch_size,
   };
   uint32_t launch;
   if (!agx_apple9_prepare_graphics_stage(
          &dev->dev, cmd, hk_apple9_usc_alloc, &shader, true, table,
          textures.gpu, dev->apple9_reload_sampler,
          agx_apple9_tile_sample_bytes(tile_bytes, key.samples), key.samples,
          &launch))
      goto fail;
   return (struct hk_bg_eot){.usc = launch};

fail:
   vk_command_buffer_set_error(&cmd->vk, error);
   return (struct hk_bg_eot){0};
}

static_assert(HK_MAX_VIEWPORTS == AGX_APPLE9_MAX_VIEWPORTS,
              "Vulkan viewport limit matches the PPP viewport block");

struct hk_apple9_ppp_alloc_ctx {
   struct hk_cmd_buffer *cmd;
   void *last_cpu;
};

static struct agx_ptr
hk_apple9_context_alloc(void *data, size_t size, size_t alignment)
{
   struct hk_apple9_ppp_alloc_ctx *ctx = data;
   struct agx_ptr ptr = hk_pool_context_alloc(ctx->cmd, size, alignment);
   if (ptr.cpu) {
      assert(!ctx->last_cpu);
      ctx->last_cpu = ptr.cpu;
   }
   return ptr;
}

static inline void
hk_cs_record_ppp_index_patch(struct hk_cs *cs, void *ppp_cpu,
                             const struct agx_apple9_uniform_draw *record)
{
   if (!ppp_cpu || cs->ppp_patches_oom)
      return;
   const uint32_t orig_val =
      record->scissor_index | ((uint32_t)record->depth_bias_index << 16);
   assert(!memcmp(record->ppp_record + 0xf4, &orig_val, sizeof(orig_val)));
   struct hk_ppp_index_patch *slot =
      util_dynarray_grow(&cs->ppp_index_patches, struct hk_ppp_index_patch, 1);
   if (!slot) {
      cs->ppp_patches_oom = true;
      return;
   }
   *slot = (struct hk_ppp_index_patch){
      .word = (uint32_t *)((uint8_t *)ppp_cpu + 0xf4),
      .orig_val = orig_val,
   };
}

/* Draw parameters (first vertex or index bias, then base instance) and the
 * vertex buffer table, shared by the hardware vertex fetch and by software
 * vertex shaders in front of a geometry shader.
 */
struct hk_apple9_prerast_bindings
hk_apple9_draw_bindings(struct hk_cmd_buffer *cmd, struct agx_draw draw)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   uint32_t params[] = {draw.indexed ? draw.index_bias : draw.start,
                        draw.start_instance};
   uint64_t draw_params =
      agx_is_indirect(draw.b)
         ? draw.b.ptr +
              (draw.indexed
                  ? offsetof(VkDrawIndexedIndirectCommand, vertexOffset)
                  : offsetof(VkDrawIndirectCommand, firstVertex))
         : hk_pool_upload_last(cmd, HK_UPLOAD_LAST_DRAW_PARAMS, params,
                               sizeof(params), 4);
   uint32_t dirty_mask = gfx->vb_dirty_mask;
   bool changed = false;
   if (dirty_mask) {
      u_foreach_bit(i, dirty_mask) {
         const uint64_t addr = gfx->vb[i].addr;
         const uint64_t range = gfx->vb[i].range;
         /* A null or empty binding is the zero page with range 0. Unbounded
          * fetches skip the range check, so give it stride 0: every vertex
          * then reads the zero page at its attribute offset. */
         const uint64_t stride = range ? dyn->vi_binding_strides[i] : 0;
         if (gfx->vb_table[i][0] != addr || gfx->vb_table[i][1] != range ||
             gfx->vb_table[i][2] != stride) {
            gfx->vb_table[i][0] = addr;
            gfx->vb_table[i][1] = range;
            gfx->vb_table[i][2] = stride;
            changed = true;
         }
         if (range)
            gfx->vb_nonzero_mask |= BITFIELD_BIT(i);
         else
            gfx->vb_nonzero_mask &= ~BITFIELD_BIT(i);
      }
      gfx->vb_dirty_mask = 0;
   }
   if (BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI_BINDING_STRIDES)) {
      u_foreach_bit(i, gfx->vb_nonzero_mask) {
         const uint64_t stride = dyn->vi_binding_strides[i];
         if (gfx->vb_table[i][2] != stride) {
            gfx->vb_table[i][2] = stride;
            changed = true;
         }
      }
   }

   uint32_t needed_mask = gfx->vb_nonzero_mask;
   if (dyn->vi)
      needed_mask |= dyn->vi->bindings_valid & BITFIELD_MASK(ARRAY_SIZE(gfx->vb));
   else
      needed_mask = BITFIELD_MASK(ARRAY_SIZE(gfx->vb));
   const unsigned needed_slots = needed_mask ? util_last_bit(needed_mask) : 1;

   uint64_t vertex_buffers = gfx->vb_table_gpu;
   if (changed || !vertex_buffers || gfx->vb_table_slots < needed_slots) {
      const unsigned upload_slots = MAX2(needed_slots, gfx->vb_table_slots);
      vertex_buffers = hk_pool_upload_last(
         cmd, HK_UPLOAD_LAST_VERTEX_BUFFERS, gfx->vb_table,
         upload_slots * sizeof(gfx->vb_table[0]), 16);
      gfx->vb_table_gpu = vertex_buffers;
      gfx->vb_table_slots = upload_slots;
   }
   return (struct hk_apple9_prerast_bindings){
      .draw_params = draw_params,
      .vertex_buffers = vertex_buffers,
   };
}

static enum agx_primitive
hk_apple9_rast_primitive(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return AGX_PRIMITIVE_POINTS;
   case MESA_PRIM_LINES:
      return AGX_PRIMITIVE_LINES;
   case MESA_PRIM_LINE_STRIP:
      return AGX_PRIMITIVE_LINE_STRIP;
   case MESA_PRIM_TRIANGLE_STRIP:
      return AGX_PRIMITIVE_TRIANGLE_STRIP;
   default:
      return AGX_PRIMITIVE_TRIANGLES;
   }
}

/* Split before recording any of a draw's pre-rasterization work. Ending a
 * graphics stream also closes its pre/post compute streams and heap lifetime.
 * Reserve for every emulated multiview draw so these stay together.
 */
/* Sample positions for a draw: the application's when enabled for this
 * sample count, the standard ones otherwise. */
static uint32_t
hk_apple9_draw_sample_positions(const struct vk_dynamic_graphics_state *dyn,
                                unsigned samples)
{
   return dyn->ms.sample_locations_enable && dyn->ms.sample_locations &&
                dyn->ms.sample_locations->per_pixel == samples
             ? hk_pack_ppp_multisamplectrl(dyn->ms.sample_locations)
             : hk_default_sample_positions(samples);
}

DEBUG_GET_ONCE_BOOL_OPTION(native_blocks, "HK_APPLE9_NATIVE_BLOCKS", true)
DEBUG_GET_ONCE_BOOL_OPTION(native_batch_log, "HK_APPLE9_NATIVE_BATCH_LOG", false)
DEBUG_GET_ONCE_NUM_OPTION(native_render_primitives, "HK_APPLE9_NATIVE_RENDER_PRIMITIVES",
                          HK_APPLE9_NATIVE_RENDER_PRIMITIVES)

/* The bound on estimated binned primitives per native render for ring-limited
 * native draws and bounded-stream batching. Wrap-safe (!ring_limited) native
 * OBJECT (direct, indirect, indirect-count, fused tessellation) and direct
 * taskless mesh draws recover across TVB partial renders on
 * DRM_ASAHI_FEATURE_NATIVE_MESH and are exempt (unbounded_prims = true).
 * HK_APPLE9_NATIVE_RENDER_PRIMITIVES overrides the default (research). */
uint64_t
hk_apple9_native_render_primitives(void)
{
   int64_t v = debug_get_option_native_render_primitives();
   return v > 0 ? (uint64_t)v : HK_APPLE9_NATIVE_RENDER_PRIMITIVES;
}

/* The admission profile of this device: enabled whenever the kernel advertises
 * DRM_ASAHI_FEATURE_NATIVE_MESH. drirc hk_disable_native_blocks and
 * HK_APPLE9_NATIVE_BLOCKS=0 keep one isolated native draw per render. */
struct hk_apple9_native_profile
hk_apple9_native_profile(const struct hk_device *dev)
{
   if (!dev || !agx_has_native_mesh(&dev->dev))
      return (struct hk_apple9_native_profile){0};
   const struct hk_physical_device *pdev =
      hk_device_physical((struct hk_device *)dev);
   bool blocks = debug_get_option_native_blocks() &&
                 (!pdev || !pdev->disable_native_blocks);
   return (struct hk_apple9_native_profile){
      .blocks = blocks,
      .max_render_primitives = hk_apple9_native_render_primitives(),
   };
}

bool
hk_apple9_native_blocks_enabled(const struct hk_device *dev)
{
   return hk_apple9_native_profile(dev).blocks;
}

/* Whether a draw may share the open graphics render pass, under the device's
 * hardware-invariant profile (hk_apple9_native_stream_admits). */
static bool
hk_apple9_native_can_append(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            bool native)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   bool has_draws = cs->current != cs->start;
   if (!cs->apple9_native_mesh && !native)
      return true;
   if (!hk_apple9_native_mesh_available_device(dev))
      return false;
   const struct hk_apple9_stream_summary stream = {
      .native = cs->apple9_native_mesh,
      .has_draws = has_draws,
      .bounded_prims = cs->apple9_native_bounded_prims,
      .primitives = cs->apple9_native_primitives,
      .ring_rows = cs->apple9_native_ring_rows,
      .ring_stride_gcd = cs->apple9_native_ring_stride_gcd,
      .ring_max_live_rows = cs->apple9_native_ring_max_live_rows,
      .ring_stride_constant = cs->apple9_native_ring_stride_constant,
      .ring_limited = cs->apple9_native_ring_limited,
   };
   const struct hk_apple9_draw_summary draw = {
      .native = native,
      .unbounded_prims = native && cmd->apple9_draw_unbounded_prims,
      .primitives = cmd->apple9_draw_primitives,
      .ring_rows = native ? cmd->apple9_draw_ring_rows : 0,
      .ring_stride_gcd = native ? cmd->apple9_draw_ring_stride_gcd : 0,
      .ring_live_rows = native ? cmd->apple9_draw_ring_live_rows : 0,
      .ring_stride_constant = native && cmd->apple9_draw_ring_stride_constant,
      .ring_limited = native && cmd->apple9_draw_ring_limited,
   };
   const struct hk_apple9_native_profile profile = hk_apple9_native_profile(dev);
   enum hk_apple9_native_admit_result res =
      hk_apple9_native_stream_classify(&stream, &draw, &profile);
   assert(res != HK_APPLE9_NATIVE_ADMIT_REJECT);
   return res == HK_APPLE9_NATIVE_ADMIT_APPEND;
}

static void
hk_apple9_track_pre_raster_images(const struct hk_cmd_buffer *cmd,
                                  struct hk_cs *cs)
{
   cs->pre_raster_images_tracked = true;
   if (cs->pre_raster_image_wildcard)
      return;

   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_descriptor_state *desc = &gfx->descriptors;

   uint64_t used_bindings[HK_MAX_SETS] = {0};
   bool any_bindings = false;
   for (unsigned st = 0; st < ARRAY_SIZE(gfx->shaders); ++st) {
      if (st == MESA_SHADER_FRAGMENT || st == MESA_SHADER_COMPUTE ||
          !gfx->shaders[st])
         continue;
      const struct hk_api_shader *sh = gfx->shaders[st];
      if (!(sh->pre_raster_reads & HK_READS_IMAGES))
         continue;
      if (sh->pre_raster_images.overflow) {
         cs->pre_raster_image_wildcard = true;
         return;
      }
      for (unsigned s = 0; s < HK_MAX_SETS; ++s) {
         used_bindings[s] |= sh->pre_raster_images.bindings[s];
         if (sh->pre_raster_images.bindings[s])
            any_bindings = true;
      }
   }

   /* If a shader set HK_READS_IMAGES without populating any binding bits (for
    * example a synthetic unit-test shader), fall back to wildcard. */
   if (!any_bindings) {
      cs->pre_raster_image_wildcard = true;
      return;
   }

   for (unsigned s = 0; s < HK_MAX_SETS; ++s) {
      uint64_t mask = used_bindings[s];
      if (!mask)
         continue;

      /* VK_EXT_descriptor_buffer: GPU-memory descriptors are opaque to CPU. */
      if (desc->descriptor_buffer_sets & BITFIELD_BIT(s)) {
         cs->pre_raster_image_wildcard = true;
         return;
      }

      const struct hk_descriptor_set *set = desc->sets[s];
      if (set) {
         const struct hk_descriptor_set_layout *layout = set->layout;
         u_foreach_bit64(b, mask) {
            if (b >= layout->binding_count) {
               cs->pre_raster_image_wildcard = true;
               return;
            }
            const struct hk_descriptor_set_binding_layout *bl =
               &layout->binding[b];
            if (!set->image_sync_ids || bl->image_track_idx == UINT16_MAX) {
               cs->pre_raster_image_wildcard = true;
               return;
            }
            uint64_t token =
               p_atomic_read(&set->image_sync_ids[bl->image_track_idx]);
            hk_add_image_sync_token(cs->pre_raster_image_ids,
                                    &cs->pre_raster_image_count,
                                    HK_CS_MAX_PRE_RASTER_IMAGES,
                                    &cs->pre_raster_reads_alias_image,
                                    &cs->pre_raster_image_wildcard, token);
            if (cs->pre_raster_image_wildcard)
               return;
         }
      } else if ((desc->push_bound_sets & BITFIELD_BIT(s)) && desc->push[s]) {
         const struct hk_push_descriptor_set *push = desc->push[s];
         if (push->image_sync_overflow) {
            cs->pre_raster_image_wildcard = true;
            return;
         }
         u_foreach_bit64(b, mask) {
            hk_add_image_sync_token(cs->pre_raster_image_ids,
                                    &cs->pre_raster_image_count,
                                    HK_CS_MAX_PRE_RASTER_IMAGES,
                                    &cs->pre_raster_reads_alias_image,
                                    &cs->pre_raster_image_wildcard,
                                    push->image_sync_ids[b]);
            if (cs->pre_raster_image_wildcard)
               return;
         }
      } else {
         cs->pre_raster_image_wildcard = true;
         return;
      }
   }
}

bool
hk_apple9_prepare_draw(struct hk_cmd_buffer *cmd, bool reads_buffers,
                       bool native_mesh)
{
   if (vk_command_buffer_has_error(&cmd->vk))
      return false;

   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false);
   if (!cs)
      return false;

   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_rendering_state *render = &gfx->render;

   /* ---- Phase 1: Pure read-only split decisions (zero mutation of `cs`) ----
    * Evaluate every render-split condition against the current stream before
    * committing any per-render state (sample positions, depth-bias
    * representation, write/read classes) so a late split can never leave the
    * freshly created stream missing committed state. */
   const bool split_native =
      (cs->apple9_native_mesh || (native_mesh && cs->current != cs->start)) &&
      !hk_apple9_native_can_append(cmd, cs, native_mesh);

   const bool split_occlusion =
      gfx->occlusion.segment_dirty && gfx->occlusion.active_count &&
      cs->occlusion_segments == HK_OCCLUSION_SEGMENTS;

   uint32_t sample_positions = 0;
   bool split_samples = false;
   if (!cmd->in_meta) {
      unsigned samples = MAX2(render->tilebuffer.nr_samples ?:
                              dyn->ms.rasterization_samples, 1);
      sample_positions = hk_apple9_draw_sample_positions(dyn, samples);
      split_samples =
         cs->has_sample_locations && cs->ppp_multisamplectl != sample_positions;
   }

   unsigned views = util_bitcount(render->view_mask ?: 1);
   unsigned viewports = dyn->rs.rasterizer_discard_enable
                           ? 1 : MAX2(dyn->vp.viewport_count, 1);
   bool bias = dyn->rs.depth_bias.enable;
   bool dbias_is_int = render->depth_att.vk_format == VK_FORMAT_D16_UNORM ||
      dyn->rs.depth_bias.representation ==
         VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT;

   const bool g17g = agx_is_apple10(&hk_cmd_buffer_device(cmd)->dev);
   const bool split_overflow =
      !g17g &&
      (cs->scissor.size / AGX_SCISSOR_LENGTH + viewports * views > UINT16_MAX ||
       (bias && cs->depth_bias.size / AGX_DEPTH_BIAS_LENGTH + views > UINT16_MAX));
   const bool split_bias =
      bias && cs->cr.dbias_is_int != U_TRISTATE_UNSET &&
      cs->cr.dbias_is_int != u_tristate_make(dbias_is_int);

   /* A stream that continued across a hoisted image barrier must not write
    * application memory: tiles of its earlier passes may still read what it
    * writes. Internal driver query-pool atomic counter updates target private
    * query-pool BOs that application graphics shaders never read (only CDM
    * copy/reset/availability dispatches or host reads observe them, all of
    * which flush render merging and synchronize via HK_SYNC_GRAPHICS -> CDM),
    * so track them separately from application writes/pre_raster_writes. */
   bool pre_raster_writes = gfx->xfb_enabled;
   for (unsigned s = 0; s < ARRAY_SIZE(gfx->shaders) && !pre_raster_writes; ++s) {
      if (s != MESA_SHADER_FRAGMENT && s != MESA_SHADER_COMPUTE && gfx->shaders[s])
         pre_raster_writes = gfx->shaders[s]->writes_memory;
   }
   bool fused_native_tess =
      native_mesh && gfx->shaders[MESA_SHADER_TESS_EVAL] &&
      !gfx->shaders[MESA_SHADER_GEOMETRY] &&
      hk_api_shader_native(gfx->shaders[MESA_SHADER_TESS_EVAL]) &&
      hk_native_producer_main(
         hk_api_shader_native(gfx->shaders[MESA_SHADER_TESS_EVAL]))
         ->info.apple9_tess_fused;
   bool pre_raster_writes_query_stats =
      (gfx->shaders[MESA_SHADER_MESH] &&
       (gfx->mesh_pg_query ||
        (gfx->descriptors.root.draw.pipeline_stats_flags &
         (VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT |
          VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT |
          VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
          VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT)))) ||
      (fused_native_tess &&
       (gfx->descriptors.root.draw.pipeline_stats_flags &
        (VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT |
         VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
         VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT)));
   bool writes_query_stats =
      pre_raster_writes_query_stats ||
      !!(gfx->descriptors.root.draw.pipeline_stats_flags &
         VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
   bool writes =
      pre_raster_writes ||
      (gfx->shaders[MESA_SHADER_FRAGMENT] &&
       gfx->shaders[MESA_SHADER_FRAGMENT]->writes_memory);

   if (unlikely(split_native || split_occlusion || split_samples ||
                split_overflow || split_bias)) {
      if (split_occlusion && !split_native) {
         perf_debug(cmd, "Splitting control stream for occlusion segments");
         hk_cs_end_hint(cmd, HK_CS_END_QUERY);
      } else {
         if (split_samples)
            perf_debug(cmd, "Splitting Apple9 render: sample positions changed");
         else if (split_overflow || split_bias)
            perf_debug(cmd, "Splitting Apple9 render: %s",
                       split_overflow ? "scissor/depth bias overflow"
                                      : "depth bias representation");
         /* The existing partial-render background, EOT and ZLS state stores and
          * reloads attachments. Only the final stream uses the API store ops. */
         hk_cs_end_hint(cmd, HK_CS_END_RENDER_SPLIT);
      }
      hk_cmd_buffer_end_graphics(cmd);
      cs = hk_cmd_buffer_get_cs(cmd, false);
      if (!cs)
         return false;
   }

   /* ---- Phase 2: Commit all per-render state to the final stream ---- */
   if (!cmd->in_meta) {
      cs->has_sample_locations = true;
      cs->ppp_multisamplectl = sample_positions;
   }
   if (bias) {
      bool success = u_tristate_set(&cs->cr.dbias_is_int, dbias_is_int);
      assert(success);
      (void)success;
   }
   cs->merge_writes |= writes;
   cs->fragment_stores |= gfx->shaders[MESA_SHADER_FRAGMENT] &&
                          gfx->shaders[MESA_SHADER_FRAGMENT]->writes_memory;
   cs->writes_query_stats |= writes_query_stats;
   if (writes && cmd->feedback_raw.size)
      hk_feedback_invalidate(cmd);

   /* What the draw's pre-rasterization work reads. hk-internal pre-raster
    * work (tessellation, geometry, transform feedback) keeps the tiling wait.
    * Emulated task draws retain their existing read classification. Meta draws
    * compile their pipelines like applications', so their shaders carry a read
    * class (vk_meta vertex shaders read push constants and its own vertex data). */
   uint8_t reads = reads_buffers ? HK_READS_BUFFERS : 0;
   if (cmd->in_meta)
      reads |= HK_READS_META;
   bool fused_native_gs =
      native_mesh && gfx->shaders[MESA_SHADER_GEOMETRY] &&
      hk_api_shader_native(gfx->shaders[MESA_SHADER_GEOMETRY]) &&
      hk_native_producer_main(
         hk_api_shader_native(gfx->shaders[MESA_SHADER_GEOMETRY]))
         ->info.apple9_gs_fused;
   if (gfx->xfb_enabled ||
       ((gfx->shaders[MESA_SHADER_TESS_CTRL] ||
         gfx->shaders[MESA_SHADER_TESS_EVAL]) && !fused_native_tess) ||
       (gfx->shaders[MESA_SHADER_GEOMETRY] && !fused_native_gs))
      reads |= HK_READS_INTERNAL;
   for (unsigned s = 0; s < ARRAY_SIZE(gfx->shaders); ++s) {
      if (s == MESA_SHADER_FRAGMENT || s == MESA_SHADER_COMPUTE || !gfx->shaders[s])
         continue;
      reads |= gfx->shaders[s]->pre_raster_reads;
   }
   cs->pre_raster_reads |= reads;
   if (reads & HK_READS_IMAGES)
      hk_apple9_track_pre_raster_images(cmd, cs);
   cs->pre_raster_writes |= pre_raster_writes;
   cs->pre_raster_writes_query_stats |= pre_raster_writes_query_stats;
   cs->linear_store |= gfx->render.linear_store;
   hk_render_track_draw_inter_merge(cmd, cs);
   hk_cs_merge_written_images(cs, &gfx->render);

   return true;
}

/* The compiler's local roots and ordinary graphics roots share one table.
 * No scene allocation, cursor, resource ID or alias crosses into userspace.
 * Command-pool storage and pinned shader BOs survive command-buffer reuse. */
static bool
hk_apple9_prepare_native_mesh_ex(
   struct hk_cmd_buffer *cmd, const struct hk_shader *mesh,
   const struct hk_shader *object, const struct agx_apple9_uniform_draw *draw,
   const struct hk_apple9_prerast_bindings *bindings, uint64_t grid,
   uint64_t payload, uint32_t state[AGX_APPLE9_MESH_STATE_WORDS])
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_apple9_native_mesh_available_device(dev) ||
       !grid || (grid & 3) || (payload & 15) ||
       mesh->info.apple9_native_stage != HK_APPLE9_NATIVE_MESH ||
       object->info.apple9_native_stage != HK_APPLE9_NATIVE_OBJECT)
      return false;
   struct agx_apple9_launch_parameters p[2];
   const struct hk_shader *shaders[] = {mesh, object};
   for (unsigned i = 0; i < 2; ++i) {
      const struct hk_shader *shader = shaders[i];
      if (!shader->apple9_body ||
          !hk_apple9_native_launch_parameters(
             &p[i], &shader->b.info, &shader->info.apple9_native,
             shader->info.apple9_native_stage, dev->dev.shader_base,
             shader->apple9_body->addr))
         return false;
      simple_mtx_lock(&dev->dev.apple9_entry_lock);
      bool pinned = hk_apple9_pin_entry(cmd, shader->apple9_body);
      simple_mtx_unlock(&dev->dev.apple9_entry_lock);
      if (!pinned) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return false;
      }
   }
   struct agx_apple9_mesh_arguments args = {
      .graphics = {draw->texture_table[0], draw->sampler_table[0],
                   draw->vertex_table},
      .output_root = HK_APPLE9_NATIVE_OUTPUT_ROOT,
      .grid_root = HK_APPLE9_NATIVE_GRID_ROOT,
      .payload = payload,
      .draw = grid,
   };
   uint64_t words[AGX_APPLE9_MESH_ARGUMENT_WORDS / 2];
   if (!agx_apple9_mesh_arguments_build(words, &args))
      return false;
   uint64_t arguments = hk_pool_upload(cmd, words, sizeof(words), 64);
   uint64_t object_arguments = arguments;
   if (object->apple9_stage.resource_count ||
       object->b.info.apple9_texture_mask ||
       object->b.info.apple9_sampler_mask ||
       object->b.info.apple9_image_mask ||
       object->b.info.apple9_uses_texel_fetch) {
      uint64_t obj_tex = 0, obj_smp = 0, obj_sysvals = 0, obj_buf_table = 0;
      bool obj_needs_sysvals = false;
      for (unsigned slot = 0; slot < object->apple9_stage.resource_count; ++slot) {
         if (object->apple9_stage.resource_binding[slot] ==
             AGX_APPLE9_GRAPHICS_SYSVAL_BINDING)
            obj_needs_sysvals = true;
      }
      if (obj_needs_sysvals || object->b.info.apple9_texture_mask ||
          object->b.info.apple9_sampler_mask ||
          object->b.info.apple9_image_mask) {
         if (!hk_apple9_upload_textures(cmd, object, true, false, false,
                                        &obj_tex, &obj_smp, &obj_sysvals))
            return false;
      } else {
         /* Vulkan descriptor-set textures and storage images are bindless and
          * address descriptors relative to dev->dev.shader_base (matching
          * hk_apple9_upload_textures). */
         obj_tex = dev->dev.shader_base;
         obj_smp = (object->b.info.apple9_uses_texel_fetch &&
                    dev->apple9_fetch_sampler)
                      ? dev->apple9_fetch_sampler->va->addr
                      : dev->dev.shader_base;
      }
      if (object->apple9_stage.resource_count) {
         uint64_t obj_buffers[AGX_APPLE9_COMPUTE_MAX_RESOURCES];
         if (object->apple9_stage.resource_count > ARRAY_SIZE(obj_buffers))
            return false;
         for (unsigned slot = 0; slot < object->apple9_stage.resource_count; ++slot) {
            unsigned binding = object->apple9_stage.resource_binding[slot];
            if (binding == 0)
               obj_buffers[slot] = cmd->state.gfx.root;
            else if (binding == AGX_APPLE9_GRAPHICS_SYSVAL_BINDING)
               obj_buffers[slot] = obj_sysvals;
            else if (binding == HK_APPLE9_DRAW_PARAMS_BINDING && bindings)
               obj_buffers[slot] = bindings->draw_params;
            else if (binding == HK_APPLE9_VERTEX_BUFFERS_BINDING && bindings)
               obj_buffers[slot] = bindings->vertex_buffers;
            else if (binding >= 32 &&
                     binding < 32 + ARRAY_SIZE(cmd->state.gfx.vb))
               obj_buffers[slot] = cmd->state.gfx.vb[binding - 32].addr;
            else
               return false;
         }
         obj_buf_table = hk_pool_upload(
            cmd, obj_buffers,
            object->apple9_stage.resource_count * sizeof(uint64_t), 64);
         if (!obj_buf_table)
            return false;
      }
      struct agx_apple9_mesh_arguments obj_args = {
         .graphics = {obj_tex, obj_smp, obj_buf_table},
         .output_root = HK_APPLE9_NATIVE_OUTPUT_ROOT,
         .grid_root = HK_APPLE9_NATIVE_GRID_ROOT,
         .payload = payload,
         .draw = grid,
      };
      uint64_t obj_words[AGX_APPLE9_MESH_ARGUMENT_WORDS / 2];
      if (!agx_apple9_mesh_arguments_build(obj_words, &obj_args))
         return false;
      object_arguments = hk_pool_upload(cmd, obj_words, sizeof(obj_words), 64);
   }
   struct agx_ptr launch = hk_pool_usc_alloc(
      cmd, 2 * AGX_APPLE9_GRAPHICS_LAUNCH_SIZE, 128);
   if (!arguments || !object_arguments || !launch.cpu ||
       launch.gpu < dev->dev.shader_base ||
       launch.gpu - dev->dev.shader_base >
          UINT32_MAX - 2 * AGX_APPLE9_GRAPHICS_LAUNCH_SIZE)
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      p[i].resource_table = i ? object_arguments : arguments;
      p[i].launch_address = launch.gpu + i * AGX_APPLE9_GRAPHICS_LAUNCH_SIZE;
      if (!agx_apple9_launch_build(
             (uint8_t *)launch.cpu + i * AGX_APPLE9_GRAPHICS_LAUNCH_SIZE,
             AGX_APPLE9_GRAPHICS_LAUNCH_SIZE,
             i ? AGX_APPLE9_LAUNCH_TASK : AGX_APPLE9_LAUNCH_MESH, &p[i]))
         return false;
   }
   const uint32_t hw_payload_B =
      (object->info.apple9_native.key.hw_payload ||
       mesh->info.apple9_native.key.hw_payload)
         ? MAX2(agx_apple9_task_payload_alloc_bytes(&object->info.apple9_native),
                agx_apple9_task_payload_alloc_bytes(&mesh->info.apple9_native))
         : 0u;
   struct agx_apple9_mesh_state_parameters params = {
      .layout = &mesh->info.apple9_native.layout,
      .mesh_launch = agx_usc_addr(&dev->dev, launch.gpu) / 64,
      .object_launch = agx_usc_addr(
         &dev->dev, launch.gpu + AGX_APPLE9_GRAPHICS_LAUNCH_SIZE) / 64,
      .threads = mesh->b.info.workgroup_size[0],
      .has_object_stage = true,
      .object_reads_num_workgroups =
         object->info.apple9_native.reads_num_workgroups,
      .task_payload_size_B = hw_payload_B,
   };
   return agx_apple9_mesh_state_build(state, &params);
}

static UNUSED bool
hk_apple9_prepare_native_mesh(struct hk_cmd_buffer *cmd,
                               const struct hk_shader *mesh,
                               const struct hk_shader *object,
                               const struct agx_apple9_uniform_draw *draw,
                               uint64_t grid, uint64_t payload,
                               uint32_t state[AGX_APPLE9_MESH_STATE_WORDS])
{
   return hk_apple9_prepare_native_mesh_ex(cmd, mesh, object, draw, NULL, grid,
                                           payload, state);
}

/* Index fetch is per-command state. It does not feed the prepared raster,
 * shader bindings or launch records. Callers resolve null bindings and check
 * the aperture before using this for either the full or cached draw path. */
static void
hk_apple9_set_index_fetch(struct agx_apple9_render_pipeline *pipeline,
                          struct agx_draw draw, uint64_t buffer,
                          uint64_t range, uint64_t offset)
{
   pipeline->index_size = agx_index_size_to_B(draw.index_size);
   pipeline->index_buffer = buffer + offset;
   pipeline->index_extent =
      agx_is_indirect(draw.b)
         ? range - offset
         : MIN2(range - offset, (uint64_t)draw.b.count[0] * pipeline->index_size);
}

DEBUG_GET_ONCE_BOOL_OPTION(hw_resolve_s0, "HK_G17G_HW_RESOLVE_S0", false)
DEBUG_GET_ONCE_BOOL_OPTION(native_ppp_delta, "HK_APPLE9_NATIVE_PPP_DELTA", true)

static void
hk_apple9_emit_ordinary_draw(struct hk_cs *cs,
                             const struct agx_apple9_render_pipeline *pipeline,
                             struct agx_draw draw)
{
   /* Ordinary draws update the whole PPP state their own way. */
   cs->apple9_ppp_valid = false;
   if (agx_is_indirect(draw.b))
      cs->current =
         agx_apple9_emit_indirect_draw(cs->current, pipeline, draw.b.ptr) - 4;
   else
      cs->current = agx_apple9_emit_direct_draw(
                       cs->current, pipeline, draw.b.count[0], draw.b.count[1],
                       draw.indexed ? draw.index_bias : draw.start) - 4;
}

static_assert(HK_APPLE9_NATIVE_RING_ROWS == AGX_APPLE9_MESH_RING_ROWS,
              "batch ring budget matches hardware 64 KiB mesh ring");

void
hk_apple9_prepare_hw_resolve(struct hk_cmd_buffer *cmd,
                             const VkRenderingInfo *info,
                             bool incomplete_render_area)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   if (cmd->in_meta || incomplete_render_area ||
       (render->flags & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) ||
       (render->tilebuffer.nr_samples != 2 &&
        render->tilebuffer.nr_samples != 4) ||
       render->color_att_count == 0 || render->color_att_count > 8 ||
       render->feedback)
      return;

   const bool layered = render->cr.layers > 1;
   unsigned tile_bytes = 0;
   uint8_t resolve_mask = 0;
   uint8_t sample0_mask = 0;

   for (unsigned rt = 0; rt < render->color_att_count; ++rt) {
      struct hk_image_view *view = render->color_att[rt].iview;
      enum pipe_format fmt = view ? hk_format_to_pipe_format(view->vk.format)
                                  : PIPE_FORMAT_R8G8B8A8_UNORM;
      tile_bytes += 4 * agx_apple9_color_words(fmt);
      if (!view)
         continue;

      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[rt];
      bool sample0 = att->resolveMode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
      bool average = att->resolveMode == VK_RESOLVE_MODE_AVERAGE_BIT;
      struct hk_image_view *rview = render->color_att[rt].resolve_iview;
      /* G17G: the sample-0 block export form drops integer and F32 resolves
       * on silicon (CTS multisample_resolve *_uint/_sint); resolve those
       * through the meta path unless HK_G17G_HW_RESOLVE_S0=1. */
      if (sample0 && agx_is_apple10(&hk_cmd_buffer_device(cmd)->dev) &&
          !debug_get_option_hw_resolve_s0())
         continue;
      if ((!sample0 && !average) || !rview)
         continue;
      if (rview->vk.format != view->vk.format || rview->plane_count != 1 ||
          rview->vk.image->samples != 1 ||
          rview->vk.view_type == VK_IMAGE_VIEW_TYPE_3D ||
          rview->vk.view_type == VK_IMAGE_VIEW_TYPE_1D ||
          rview->vk.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY ||
          !rview->apple9_render[layered].store_valid ||
          (layered && (!rview->apple9_render[layered].array ||
                       rview->vk.layer_count < render->cr.layers)) ||
          rview->apple9_render[layered].dimensions[0] != render->cr.width ||
          rview->apple9_render[layered].dimensions[1] != render->cr.height ||
          att->resolveImageLayout ==
             VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT)
         continue;

      /* Hardware 1x BLOCK_IMAGE_STORE averages filterable normalized, sRGB,
       * FP16, and packed formats natively (0x5a8/0x528), and exports sample 0
       * verbatim (0x5e8/0x568) for all renderable formats incl. integer & F32. */
      enum pipe_format isa_fmt =
         ail_pixel_format[util_format_linear(fmt)].renderable;
      if (isa_fmt == PIPE_FORMAT_NONE)
         continue;
      if (average &&
          (isa_fmt == (enum pipe_format)AIL_ISA_FORMAT_I8 ||
           isa_fmt == (enum pipe_format)AIL_ISA_FORMAT_I16 ||
           isa_fmt == (enum pipe_format)AIL_ISA_FORMAT_I32))
         continue;

      resolve_mask |= BITFIELD_BIT(rt);
      if (sample0)
         sample0_mask |= BITFIELD_BIT(rt);
   }

   if (!resolve_mask || tile_bytes > 128)
      return;

   render->hw_resolve_mask = resolve_mask;
   render->hw_resolve_sample0_mask = sample0_mask;
}

/* Record the final draw packet after its resources and pipeline are prepared.
 * Keep both routes here so admission and actual packet emission use one policy. */
static inline void
hk_apple9_add_native_primitives(struct hk_cs *cs, uint64_t primitives)
{
   cs->apple9_native_primitives =
      primitives > UINT64_MAX - cs->apple9_native_primitives
         ? UINT64_MAX
         : cs->apple9_native_primitives + primitives;
}

static inline void
hk_apple9_add_native_ring_rows(struct hk_cs *cs, uint64_t rows, bool limited,
                               uint32_t stride_gcd, uint32_t live_rows,
                               bool stride_constant)
{
   const bool first_nonempty = cs->apple9_native_ring_rows == 0;
   cs->apple9_native_ring_rows =
      rows > UINT64_MAX - cs->apple9_native_ring_rows
         ? UINT64_MAX
         : cs->apple9_native_ring_rows + rows;
   if (rows > 0) {
      cs->apple9_native_ring_limited |= limited;
      const uint32_t eff = (!limited && stride_gcd) ? stride_gcd : 0;
      if (first_nonempty) {
         cs->apple9_native_ring_stride_gcd = eff;
         cs->apple9_native_ring_max_live_rows = live_rows;
         cs->apple9_native_ring_stride_constant =
            eff != 0 && stride_constant;
      } else {
         cs->apple9_native_ring_stride_constant =
            cs->apple9_native_ring_stride_constant && eff != 0 &&
            stride_constant && cs->apple9_native_ring_stride_gcd == eff;
         cs->apple9_native_ring_stride_gcd =
            (cs->apple9_native_ring_stride_gcd && eff)
               ? hk_apple9_native_gcd_u32(cs->apple9_native_ring_stride_gcd, eff)
               : 0;
         if (live_rows > cs->apple9_native_ring_max_live_rows)
            cs->apple9_native_ring_max_live_rows = live_rows;
      }
   }
}

static bool
hk_apple9_record_draw_ex(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                          const struct agx_apple9_render_pipeline *pipeline,
                          struct agx_draw draw, uint64_t native_grid,
                          const uint32_t *native_object_groups,
                          bool native_object_indirect,
                          uint64_t native_payload,
                          struct hk_api_shader *mesh,
                          const struct hk_shader *vertex,
                          const struct agx_apple9_uniform_draw *record,
                          const struct hk_apple9_prerast_bindings *bindings)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (native_grid) {
      uint32_t state[AGX_APPLE9_MESH_STATE_WORDS];
      const bool is_native_object =
         native_object_groups != NULL || native_object_indirect;
      const uint32_t default_groups[] = {1, 1, 1};
      const uint32_t *object_groups =
         native_object_groups ? native_object_groups : default_groups;
      const struct hk_shader *object = NULL;
      if (is_native_object) {
         if (mesh->vk.stage == MESA_SHADER_TESS_EVAL &&
             vertex->info.apple9_tess_fused) {
            object = hk_native_producer_object(mesh);
         } else {
            const struct hk_api_shader *task_api =
               hk_api_shader_native(cmd->state.gfx.shaders[MESA_SHADER_TASK]);
            if (!task_api)
               return false;
            object = &task_api->variants[0];
         }
      } else {
         object = hk_native_producer_object(mesh);
      }
      const uint32_t object_local_size[] = {
         object->b.info.workgroup_size[0], object->b.info.workgroup_size[1],
         object->b.info.workgroup_size[2],
      };
      /* Each native block is complete: its own state words, launch records
       * and arguments, whether it leads the render or continues it. */
      /* A block continuing a native render may update only the PPP blocks
       * that changed since the previous native block (HK_APPLE9_NATIVE_PPP_DELTA=0
       * restores full updates). */
      const bool delta = debug_get_option_native_ppp_delta() && cs->apple9_native_mesh &&
                         cs->apple9_ppp_valid && cs->apple9_ppp_size == record->ppp_size &&
                         cs->apple9_ppp_viewport_offset == pipeline->ppp_viewport_offset &&
                         cs->apple9_ppp_viewport_words == pipeline->ppp_viewport_words;
      const bool multi_parent =
         is_native_object && hk_apple9_native_object_available_device(dev);
      size_t bytes;
      if (((cs->apple9_native_mesh || cs->current != cs->start) &&
           !hk_apple9_native_can_append(cmd, cs, true)) ||
          !hk_apple9_prepare_native_mesh_ex(
             cmd, vertex, object, record, bindings, native_grid, native_payload,
             state))
         return false;
      bool built;
      if (native_object_indirect) {
         built = hk_apple9_mesh_command_build_indirect_delta(
            cs->current, HK_APPLE9_MESH_INDIRECT_COMMAND_BYTES, pipeline, state,
            native_grid, object_local_size, multi_parent,
            delta ? cs->apple9_ppp_last : NULL,
            delta ? record->ppp_record : NULL, &bytes);
      } else {
         built = hk_apple9_mesh_command_build_delta_ex(
            cs->current, HK_APPLE9_MESH_COMMAND_BYTES, pipeline, state,
            object_groups, object_local_size,
            hk_apple9_native_mesh_available_device(dev), multi_parent,
            delta ? cs->apple9_ppp_last : NULL,
            delta ? record->ppp_record : NULL, &bytes);
      }
      if (!built)
         return false;
      memcpy(cs->apple9_ppp_last, record->ppp_record, record->ppp_size);
      cs->apple9_ppp_size = record->ppp_size;
      cs->apple9_ppp_viewport_offset = pipeline->ppp_viewport_offset;
      cs->apple9_ppp_viewport_words = pipeline->ppp_viewport_words;
      cs->apple9_ppp_valid = true;
      cs->current += bytes - 4;
      cs->apple9_native_mesh = true;
      ++cs->apple9_native_dispatches;
      if (!cmd->apple9_draw_unbounded_prims)
         cs->apple9_native_bounded_prims = true;
      hk_apple9_add_native_primitives(cs, cmd->apple9_draw_primitives);
      hk_apple9_add_native_ring_rows(cs, cmd->apple9_draw_ring_rows,
                                     cmd->apple9_draw_ring_limited,
                                     cmd->apple9_draw_ring_stride_gcd,
                                     cmd->apple9_draw_ring_live_rows,
                                     cmd->apple9_draw_ring_stride_constant);
      if (debug_get_option_native_batch_log())
         fprintf(stderr, "HK_NATIVE_BATCH stream=%" PRIx64 " dispatch=%u\n",
                 cs->addr, cs->apple9_native_dispatches);
   } else {
      hk_apple9_emit_ordinary_draw(cs, pipeline, draw);
      hk_apple9_add_native_primitives(cs, cmd->apple9_draw_primitives);
   }
   return true;
}

static void
hk_apple9_account_draw(struct hk_cs *cs,
                       const struct agx_apple9_render_pipeline *pipeline,
                       struct agx_draw draw, bool emulated,
                       const struct hk_shader *fragment)
{
   if (cs->primitive_count < AGX_PRIMITIVE_COUNT_UNKNOWN) {
      /* Emulated output counts are not the API draw's primitive count. */
      agx_add_primitive_count(
         &cs->primitive_count,
         agx_is_indirect(draw.b) || pipeline->primitive_restart || emulated
            ? AGX_PRIMITIVE_COUNT_UNKNOWN
            : agx_count_primitives(pipeline->primitive, draw.b.count[0],
                                   draw.b.count[1]));
   }
   cs->stats.cmds++;
   cs->fragment_stores |= fragment->info.fs.writes_memory;
   if (!cs->pass_count++)
      cs->pass_code = fragment->apple9_body ? fragment->apple9_body->addr :
                      (fragment->bo ? fragment->bo->va->addr : 0);
}

/* Whether a bound stage reads the draw index from the root table. Other
 * draws leave the root's draw_id unchanged: a multi-draw's identical draws
 * then reuse one root upload instead of uploading it per draw. */
bool
hk_apple9_reads_draw_id(const struct hk_graphics_state *gfx)
{
   for (unsigned s = 0; s < ARRAY_SIZE(gfx->shaders); ++s) {
      if (s != MESA_SHADER_COMPUTE && gfx->shaders[s] && gfx->shaders[s]->reads_draw_id)
         return true;
   }
   return false;
}

/* Reuse preparation, not emission: every draw still records its scope and
 * emits its ordinary VDM command. Root updates preserve the normal upload
 * order and rebuild only the tables/launches that bind the changed root.
 */
static bool
hk_apple9_try_cached_draw(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                          struct agx_draw draw, uint64_t native_grid)
{
   if (!hk_apple9_draw_state_reusable(cmd, draw, native_grid))
      return false;

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct agx_apple9_render_pipeline *pipeline = &cmd->apple9_draw_state.pipeline;
   if (draw.indexed) {
      uint64_t offset = (uint64_t)draw.start * agx_index_size_to_B(draw.index_size);
      uint64_t address = draw.index_buffer + offset;
      if (address < dev->dev.shader_base ||
          address >= dev->dev.shader_base + (1ull << 32))
         return false;
      hk_apple9_set_index_fetch(pipeline, draw, draw.index_buffer,
                                draw.index_buffer_range_B, offset);
      pipeline->primitive_restart =
         cmd->vk.dynamic_graphics_state.ia.primitive_restart_enable;
      pipeline->restart_index = gfx->index.restart;
   } else {
      pipeline->index_size = 0;
      pipeline->primitive_restart = false;
   }
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false);
   assert(cs && cs == cmd->apple9_prev_cs);

   if (hk_apple9_reads_draw_id(gfx) && desc->root.draw.draw_id != draw_id) {
      desc->root.draw.draw_id = draw_id;
      desc->root_dirty = true;
   }
   if (desc->root_dirty || desc->push_dirty) {
      if (desc->push_dirty)
         hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      uint64_t root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      if (!root)
         return true; /* The pool recorded the allocation failure. */
      if (root != gfx->root) {
         gfx->root = root;
         struct agx_apple9_uniform_draw *record =
            &cmd->apple9_draw[!cmd->apple9_draw_current];
         uint64_t tables[2];
         for (unsigned stage = 0; stage < 2; ++stage) {
            const struct agx_apple9_render_stage *shader =
               stage ? pipeline->fragment : pipeline->vertex;
            uint64_t *stage_bufs = cmd->apple9_draw_state.buffers[stage];
            for (unsigned slot = 0; slot < shader->resource_count; ++slot) {
               if (shader->resource_binding[slot] == 0)
                  stage_bufs[slot] = root;
            }
            tables[stage] = hk_pool_upload_last(
               cmd, stage ? HK_UPLOAD_LAST_FRAGMENT_TABLE : HK_UPLOAD_LAST_VERTEX_TABLE,
               stage_bufs, shader->resource_count * sizeof(uint64_t), 64);
         }
         struct hk_apple9_ppp_alloc_ctx ppp_ctx = {.cmd = cmd};
         if (!agx_apple9_update_draw_tables_alloc(
                &dev->dev, cmd, hk_apple9_usc_alloc, &ppp_ctx,
                hk_apple9_context_alloc, pipeline, record, tables)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return true;
         }
         hk_cs_record_ppp_index_patch(cs, ppp_ctx.last_cpu, record);
         pipeline->ppp = record->ppp;
         pipeline->ppp_viewport_offset = record->ppp_viewport_offset;
         pipeline->ppp_viewport_words = record->ppp_viewport_words;
         pipeline->vertex_launch = record->launch[0] / 0x40;
      }
      desc->root_dirty = false;
   }

   if (!hk_ensure_cs_has_space(cmd, cs, 256))
      return true;
   hk_apple9_emit_ordinary_draw(cs, pipeline, draw);
   hk_apple9_add_native_primitives(cs, cmd->apple9_draw_primitives);
   hk_apple9_account_draw(cs, pipeline, draw, false,
                          cmd->apple9_draw_state.fragment);
   return true;
}

static void
hk_apple9_draw_impl(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                    struct agx_draw draw, uint64_t native_grid,
                    const uint32_t *native_object_groups,
                    bool native_object_indirect,
                    uint64_t native_payload)
{
   if (vk_command_buffer_has_error(&cmd->vk))
      return;
   /* Geometry shaders can produce empty rasterization draws. */
   if (!agx_is_indirect(draw.b) && (!draw.b.count[0] || !draw.b.count[1]))
      return;
   if (hk_apple9_try_cached_draw(cmd, draw_id, draw, native_grid))
      return;
   cmd->apple9_draw_state.valid = false;
   unsigned failure_line = 0;
   struct hk_shader *shaders[2] = {NULL, NULL};
   struct hk_apple9_linked_entry *linked_vs_entry = NULL;
   struct hk_apple9_linked_entry *linked_fs_entry = NULL;
   struct hk_apple9_per_sample_trampoline *tramp_fs_entry = NULL;
#define UNSUPPORTED()                                                          \
   do {                                                                        \
      failure_line = __LINE__;                                                 \
      goto unsupported;                                                        \
   } while (0)
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   bool rasterizer_discard = dyn->rs.rasterizer_discard_enable;
   /* A geometry shader has already run as compute; its rasterization
    * variant is the hardware vertex program for its output primitives.
    */
   struct hk_api_shader *gs =
      hk_apple9_select_gs(cmd, gfx->shaders[MESA_SHADER_GEOMETRY]);
   /* A non-zero rasterization stream discards unless a multistream geometry
    * shader selects that stream.
    */
   if (dyn->rs.rasterization_stream != 0) {
      rasterizer_discard |=
         !gs || !gs->variants[HK_GS_VARIANT_COUNT].info.gs.multistream;
   }
   struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];
   /* Mesh shaders have written their records as compute. */
   struct hk_api_shader *mesh = gfx->shaders[MESA_SHADER_MESH];
   if (native_grid) {
      mesh = hk_api_shader_native(mesh ?: gs ?: tes);
      if (!mesh ||
          (gs && (!hk_apple9_native_mesh_available_device(dev) ||
                  !hk_apple9_native_gs_enabled())) ||
          (tes && (!hk_apple9_native_mesh_available_device(dev) ||
                   !hk_apple9_native_tess_enabled())))
         UNSUPPORTED();
   }
   /* Without an API fragment shader (or when rasterizer discard suppresses
    * rasterization), the null program only applies the API sample mask. A full
    * mask or rasterizer discard needs no fragment work at all. */
   const bool null_fs = rasterizer_discard ||
                        !gfx->shaders[MESA_SHADER_FRAGMENT] ||
                        gfx->shaders[MESA_SHADER_FRAGMENT] == dev->null_fs;
   const unsigned null_samples = MAX2(gfx->render.tilebuffer.nr_samples ?:
                                      dyn->ms.rasterization_samples, 1);
   const bool null_trivial =
      null_fs && dev->null_fs_trivial &&
      (rasterizer_discard ||
       (dyn->ms.sample_mask & BITFIELD_MASK(null_samples)) ==
          BITFIELD_MASK(null_samples));
   struct hk_api_shader *fragment_api = gfx->shaders[MESA_SHADER_FRAGMENT];
   if (native_grid && !null_fs) {
      struct hk_api_shader *paired_fs = hk_api_shader_native(fragment_api);
      if (paired_fs &&
          !memcmp(paired_fs->apple9_native_pair_id, mesh->apple9_native_pair_id,
                  sizeof(mesh->apple9_native_pair_id))) {
         fragment_api = paired_fs;
      } else if (fragment_api && fragment_api->apple9_fs_native_per_vertex) {
         fragment_api = fragment_api->apple9_fs_native_per_vertex;
      }
      if (!fragment_api)
         UNSUPPORTED();
   } else if (!null_fs && gs && !gs->is_passthrough &&
              fragment_api && fragment_api->apple9_fs_native_per_vertex) {
      fragment_api = fragment_api->apple9_fs_native_per_vertex;
   }
   shaders[0] =
      native_grid ? hk_native_producer_main(mesh)
      : mesh ? hk_apple9_select_mesh_rast(cmd, mesh)
      : gs  ? &gs->variants[HK_GS_VARIANT_RAST]
      : tes ? &tes->variants[HK_VS_VARIANT_HW]
            : hk_any_variant(gfx->shaders[MESA_SHADER_VERTEX]);
   shaders[1] = hk_any_variant(null_trivial ? dev->null_fs_trivial
                                           : fragment_api ?: dev->null_fs);
   bool allow_line_multiview = hk_apple9_native_mesh_enabled() &&
                               mesh && mesh->vk.stage == MESA_SHADER_MESH;
   const bool mesh_accepts_object =
      shaders[0]->info.mesh.native_object ||
      (mesh && mesh->apple9_native_decoupled);
   if (native_grid &&
       (!mesh ||
        (gfx->shaders[MESA_SHADER_TASK] &&
         (mesh->vk.stage != MESA_SHADER_MESH ||
          !(mesh_accepts_object &&
            (native_object_groups || native_object_indirect) &&
            hk_apple9_native_object_available_device(dev)))) || (tes && gs) ||
         (!gfx->shaders[MESA_SHADER_TASK] &&
          (native_object_groups || native_object_indirect) &&
          !(tes && shaders[0]->info.apple9_tess_fused &&
            !native_object_indirect &&
            hk_apple9_native_object_available_device(dev))) ||
         shaders[0]->info.apple9_native_stage != HK_APPLE9_NATIVE_MESH ||
        (dyn->rs.polygon_mode != VK_POLYGON_MODE_FILL &&
         (!allow_line_multiview || dyn->rs.polygon_mode != VK_POLYGON_MODE_LINE)) ||
        (gfx->render.view_mask &&
         (!allow_line_multiview || !shaders[0]->info.mesh.native_multiview ||
          (!shaders[0]->info.apple9_native.writes_layer_viewport &&
           !shaders[0]->info.apple9_native.empty_output)))))
      UNSUPPORTED();
   /* Geometry and tessellation have already run as compute, and draw their
    * own output topology. Adjacency primitives without a geometry shader
    * draw a generated list without the adjacent vertices.
    */
   enum mesa_prim api_prim = vk_topology_to_mesa(dyn->ia.primitive_topology);
   bool adjacency = !mesh && !gs && !tes && mesa_prim_has_adjacency(api_prim);
   bool emulated = mesh || gs || tes || adjacency;
   /* Unsupported state must fail recording before any job can be submitted. */
   if (!shaders[0] || !shaders[1] ||
       (!rasterizer_discard &&
        (!dyn->vp.viewport_count ||
         dyn->vp.viewport_count > AGX_APPLE9_MAX_VIEWPORTS ||
         dyn->vp.scissor_count != dyn->vp.viewport_count)) ||
       (!emulated && dyn->ia.primitive_topology > VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN &&
        dyn->ia.primitive_topology !=
           VK_PRIMITIVE_TOPOLOGY_META_RECT_LIST_MESA))
      UNSUPPORTED();
   enum mesa_prim gs_prim = mesh  ? (shaders[0]->info.mesh.polygon_points
                                        ? MESA_PRIM_POINTS
                                        : shaders[0]->info.mesh.prim)
                            : gs  ? shaders[0]->info.gs.mode
                            : tes ? (native_grid && shaders[0]->info.apple9_tess_fused
                                        ? MESA_PRIM_TRIANGLES
                                        : gfx->tess.prim)
                            : adjacency ? u_reduced_prim(api_prim)
                                  : MESA_PRIM_COUNT;
   bool points = emulated ? gs_prim == MESA_PRIM_POINTS
                          : dyn->ia.primitive_topology ==
                               VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   bool lines = emulated ? (gs_prim == MESA_PRIM_LINES ||
                            gs_prim == MESA_PRIM_LINE_STRIP)
                   : (dyn->ia.primitive_topology >=
                         VK_PRIMITIVE_TOPOLOGY_LINE_LIST &&
                      dyn->ia.primitive_topology <=
                         VK_PRIMITIVE_TOPOLOGY_LINE_STRIP);
   const struct agx_apple9_render_stage *vertex = &shaders[0]->apple9_stage;
   const struct agx_apple9_render_stage *fragment = &shaders[1]->apple9_stage;
   struct agx_shader_body *vs_main_body = shaders[0]->apple9_body;
   uint64_t vs_vary_id = 0;
   if (!null_fs && !native_grid &&
       shaders[0]->b.info.stage == MESA_SHADER_VERTEX &&
       vertex->varying_components) {
      const uint64_t fs_flat =
         shaders[1]->info.fs.interp.flat | VARYING_BIT_PRIMITIVE_ID |
         VARYING_BIT_VIEWPORT | VARYING_BIT_FOGC | VARYING_BIT_EDGE |
         VARYING_BIT_TEX6;
      const uint64_t fs_linear =
         (shaders[1]->info.fs.interp.linear | VARYING_BIT_TEX7) & ~fs_flat;
      bool group_mismatch = false;
      for (unsigned s = 0; s < ARRAY_SIZE(vertex->varyings.mask); ++s) {
         if (!vertex->varyings.mask[s])
            continue;
         unsigned want = agx_apple9_varying_group(fs_flat, fs_linear, s);
         if (vertex->varyings.cull_distance_mask &&
             s == VARYING_SLOT_CULL_PRIMITIVE)
            want = 1;
         else if (!vertex->varyings.cull_distance_mask &&
                  (s == VARYING_SLOT_CULL_PRIMITIVE ||
                   s == VARYING_SLOT_CULL_PRIMITIVE + 1))
            want = 2;
         if (vertex->varyings.group[s] != want) {
            group_mismatch = true;
            break;
         }
      }
      if (group_mismatch) {
         struct hk_apple9_vs_vary_variant *vv =
            hk_apple9_get_vs_vary_variant(dev, shaders[0], fs_flat, fs_linear);
         if (!vv)
            UNSUPPORTED();
         cmd->apple9_linked_vs = *vertex;
         cmd->apple9_linked_vs.program_id = vv->program_id;
         cmd->apple9_linked_vs.body = vv->base.body;
         cmd->apple9_linked_vs.bo = vv->base.body->bo;
         cmd->apple9_linked_vs.preamble_base = vv->base.body->addr;
         cmd->apple9_linked_vs.varyings = vv->varyings;
         vertex = &cmd->apple9_linked_vs;
         vs_main_body = vv->base.body;
         vs_vary_id = vv->program_id;
      }
   }
   if (!native_grid && !mesh && !gs && !tes &&
       shaders[0]->b.info.apple9_vs_prolog.uses_prolog) {
      if (!vs_main_body)
         UNSUPPORTED();
      struct agx_apple9_vertex_prolog_key pkey;
      memset(&pkey, 0, sizeof(pkey));
      pkey.arch =
         agx_is_apple10(&dev->dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
      hk_apple9_copy_vs_prolog_iface(&pkey.iface,
                                     &shaders[0]->b.info.apple9_vs_prolog);
      pkey.draw_params_ubo = HK_APPLE9_DRAW_PARAMS_BINDING;
      pkey.buffer_descriptor_ubo = HK_APPLE9_VERTEX_BUFFERS_BINDING;
      pkey.dynamic_stride = true;
      pkey.unbounded = shaders[0]->info.apple9_vertex_unbounded;
      if (dyn->vi) {
         u_foreach_bit(a, pkey.iface.attribs_read) {
            if (!(dyn->vi->attributes_valid & BITFIELD_BIT(a)))
               continue;
            const struct vk_vertex_attribute_state *attr =
               &dyn->vi->attributes[a];
            const struct vk_vertex_binding_state *binding =
               &dyn->vi->bindings[attr->binding];
            pkey.format[a] = vk_format_to_pipe_format(attr->format);
            pkey.offset[a] = attr->offset;
            pkey.buffer[a] = attr->binding;
            pkey.divisor[a] =
               binding->input_rate != VK_VERTEX_INPUT_RATE_INSTANCE ? 0
               : binding->divisor ? binding->divisor
                                  : AGX_APPLE9_VERTEX_DIVISOR_ZERO;
         }
      }
      struct hk_apple9_vs_prolog *prolog = hk_apple9_get_vs_prolog(dev, &pkey);
      if (!prolog)
         UNSUPPORTED();
      uint16_t pub_count =
         MAX2(vertex->publication_count, prolog->publication_count);
      uint32_t scratch_size =
         MAX2(vertex->scratch_size, prolog->scratch_size);
      uint8_t atomic_frame =
         MAX2(vertex->atomic_frame_size, prolog->atomic_frame_size);
      uint64_t preamble_addr =
         vertex->preamble_size
            ? vs_main_body->addr + vertex->preamble_offset
            : 0;
      linked_vs_entry = hk_apple9_get_linked_entry(
         dev, prolog->base.body, vs_main_body, NULL, NULL, NULL, preamble_addr,
         MAX2(scratch_size, atomic_frame), pub_count, 0);
      if (!linked_vs_entry)
         UNSUPPORTED();
      if (vertex != &cmd->apple9_linked_vs)
         cmd->apple9_linked_vs = *vertex;
      cmd->apple9_linked_vs.program_id = linked_vs_entry->program_id;
      cmd->apple9_linked_vs.body = &linked_vs_entry->lru.body;
      cmd->apple9_linked_vs.bo = linked_vs_entry->lru.body.bo;
      cmd->apple9_linked_vs.preamble_base = vs_main_body->addr;
      cmd->apple9_linked_vs.publication_count = pub_count;
      cmd->apple9_linked_vs.scratch_size = scratch_size;
      cmd->apple9_linked_vs.atomic_frame_size = atomic_frame;
      vertex = &cmd->apple9_linked_vs;
   }
   /* Determine whether linked cull-distance and/or line-stipple fragment
    * prologs are required for this producer/fragment pair. */
   const bool cull_mask = vertex->varyings.cull_distance_mask;
   const unsigned cull_count = cull_mask
      ? ((vertex->varyings.mask[VARYING_SLOT_CULL_PRIMITIVE] & 1) ? 1 : 0)
      : (util_bitcount(vertex->varyings.mask[VARYING_SLOT_CULL_PRIMITIVE]) +
         util_bitcount(vertex->varyings.mask[VARYING_SLOT_CULL_PRIMITIVE + 1]));
   const bool need_cull_prolog =
      !rasterizer_discard &&
      cull_count > 0 &&
      !shaders[1]->b.info.apple9_varyings.mask[VARYING_SLOT_CULL_PRIMITIVE] &&
      !shaders[1]->b.info.apple9_varyings.mask[VARYING_SLOT_CULL_PRIMITIVE + 1];
   const bool need_stipple_prolog =
      !rasterizer_discard &&
      lines && dyn->rs.line.stipple.enable &&
      (vertex->varyings.mask[VARYING_SLOT_TEX6] & 0x7) == 0x7 &&
      (vertex->varyings.mask[VARYING_SLOT_TEX7] & 0x3) == 0x3 &&
      !shaders[1]->info.fs.line_stipple_start &&
      !shaders[1]->b.info.apple9_varyings.mask[VARYING_SLOT_TEX6];
   const bool need_stats_prolog =
      !null_fs &&
      !shaders[1]->info.fs.inline_statistics &&
      (gfx->descriptors.root.draw.pipeline_stats_flags &
       VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
   unsigned next_cf =
      (null_fs ? 0 : fragment->varying_components) + 1 +
      (null_fs ? 0 : fragment->reads_primitive_id +
                     fragment->apple9_reads_z +
                     2 * fragment->reads_point_coord +
                     2 * util_bitcount(fragment->barycentric_mask) +
                     fragment->per_vertex_count +
                     2 * fragment->reads_mesh_primitive_outputs);
   uint8_t cull_cf_base = 0;
   uint8_t stipple_cf_base = 0;
   if (need_cull_prolog) {
      if (next_cf + (cull_mask ? 1 : cull_count) > 255)
         UNSUPPORTED();
      cull_cf_base = (uint8_t)next_cf;
      next_cf += cull_mask ? 1 : cull_count;
   }
   if (need_stipple_prolog) {
      if (next_cf + 5 > 255)
         UNSUPPORTED();
      stipple_cf_base = (uint8_t)next_cf;
      next_cf += 5;
   }
   /* Without a depth attachment, the depth test is disabled. Early tests keep
    * a hardware NEVER: the shader must not run at all. */
   const bool depth_test =
      dyn->ds.depth.test_enable && gfx->render.depth_att.iview;
   const bool force_never_in_shader =
      depth_test && dyn->ds.depth.compare_op == VK_COMPARE_OP_NEVER &&
      shaders[1]->info.fs.writes_memory &&
      !shaders[1]->info.fs.early_fragment_tests;
   if (null_fs && !need_cull_prolog && !need_stipple_prolog) {
      /* The empty fragment program reads no varyings. Retain the producer's
       * layout for the native interface linker, independent of its contents. */
      if (!vertex->program_id ||
          cmd->apple9_null_fs_vertex_id != vertex->program_id ||
          cmd->apple9_null_fs_trivial != null_trivial) {
         cmd->apple9_null_fs_trivial = null_trivial;
         cmd->apple9_null_fs = *fragment;
         cmd->apple9_null_fs.varyings = vertex->varyings;
         cmd->apple9_null_fs.varying_components = vertex->varying_components;
         /* This derived stage has the producer's interface, so its tables
          * belong to this command buffer rather than the device's null FS. */
         struct agx_ptr cf = hk_pool_usc_alloc(
            cmd, agx_apple9_coefficients_size(&cmd->apple9_null_fs), 64);
         if (!cf.cpu)
            UNSUPPORTED();
         agx_apple9_init_coefficients(&dev->dev, &cmd->apple9_null_fs, cf);
         cmd->apple9_null_fs_vertex_id = vertex->program_id;
      }
      fragment = &cmd->apple9_null_fs;
   } else if (null_fs) {
      struct hk_apple9_cull_prolog *cull_p = NULL;
      struct hk_apple9_stipple_prolog *stipple_p = NULL;
      if (need_cull_prolog) {
         struct agx_apple9_cull_prolog_key ckey;
         memset(&ckey, 0, sizeof(ckey));
         ckey.arch =
            agx_is_apple10(&dev->dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
         ckey.mask = cull_mask;
         ckey.count = (uint8_t)cull_count;
         ckey.cf_base = cull_cf_base;
         ckey.standalone = null_trivial && !need_stipple_prolog;
         cull_p = hk_apple9_get_cull_prolog(dev, &ckey);
         if (!cull_p)
            UNSUPPORTED();
      }
      if (need_stipple_prolog) {
         struct agx_apple9_stipple_prolog_key skey;
         memset(&skey, 0, sizeof(skey));
         skey.arch =
            agx_is_apple10(&dev->dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
         skey.cf_base = stipple_cf_base;
         skey.standalone = null_trivial;
         stipple_p = hk_apple9_get_stipple_prolog(dev, &skey);
         if (!stipple_p)
            UNSUPPORTED();
      }
      cmd->apple9_linked_fs = *fragment;
      cmd->apple9_linked_fs.uses_discard = true;
      cmd->apple9_linked_fs.releases_zs =
         fragment->releases_zs ||
         (cull_p && cull_p->releases_zs) ||
         (stipple_p && stipple_p->releases_zs);
      cmd->apple9_linked_fs.prolog_cull_count =
         need_cull_prolog ? (uint8_t)cull_count : 0;
      cmd->apple9_linked_fs.prolog_cull_mask = need_cull_prolog && cull_mask;
      cmd->apple9_linked_fs.prolog_cull_cf_base = cull_cf_base;
      cmd->apple9_linked_fs.prolog_line_stipple = need_stipple_prolog;
      cmd->apple9_linked_fs.prolog_stipple_cf_base = stipple_cf_base;
      if (need_stipple_prolog) {
         if (cmd->apple9_linked_fs.resource_count == 0) {
            cmd->apple9_linked_fs.resource_count = 1;
            cmd->apple9_linked_fs.resource_binding[0] =
               AGX_APPLE9_GRAPHICS_SYSVAL_BINDING;
         } else if (cmd->apple9_linked_fs.resource_binding[0] !=
                    AGX_APPLE9_GRAPHICS_SYSVAL_BINDING) {
            UNSUPPORTED();
         }
      }
      if (null_trivial && need_cull_prolog && !need_stipple_prolog) {
         cmd->apple9_linked_fs.program_id = cull_p->program_id;
         cmd->apple9_linked_fs.body = cull_p->base.body;
         cmd->apple9_linked_fs.bo = cull_p->base.body->bo;
         cmd->apple9_linked_fs.preamble_base = 0;
         cmd->apple9_linked_fs.preamble_size = 0;
         cmd->apple9_linked_fs.publication_count = cull_p->publication_count;
         cmd->apple9_linked_fs.scratch_size = cull_p->scratch_size;
         cmd->apple9_linked_fs.atomic_frame_size = cull_p->atomic_frame_size;
      } else if (null_trivial && !need_cull_prolog && need_stipple_prolog) {
         cmd->apple9_linked_fs.program_id = stipple_p->program_id;
         cmd->apple9_linked_fs.body = stipple_p->base.body;
         cmd->apple9_linked_fs.bo = stipple_p->base.body->bo;
         cmd->apple9_linked_fs.preamble_base = 0;
         cmd->apple9_linked_fs.preamble_size = 0;
         cmd->apple9_linked_fs.publication_count = stipple_p->publication_count;
         cmd->apple9_linked_fs.scratch_size = stipple_p->scratch_size;
         cmd->apple9_linked_fs.atomic_frame_size = stipple_p->atomic_frame_size;
      } else {
         struct agx_shader_body *s1 = NULL, *s2 = NULL, *s3 = NULL;
         uint16_t pub_count = 0;
         uint32_t scratch_size = 0;
         uint8_t atomic_frame = 0;
         if (null_trivial) {
            s1 = cull_p->base.body;
            s2 = stipple_p->base.body;
            pub_count = MAX2(cull_p->publication_count,
                             stipple_p->publication_count);
            scratch_size = MAX2(cull_p->scratch_size, stipple_p->scratch_size);
            atomic_frame = MAX2(cull_p->atomic_frame_size,
                                stipple_p->atomic_frame_size);
         } else {
            if (!shaders[1]->apple9_body)
               UNSUPPORTED();
            pub_count = fragment->publication_count;
            scratch_size = fragment->scratch_size;
            atomic_frame = fragment->atomic_frame_size;
            if (cull_p && stipple_p) {
               s1 = cull_p->base.body;
               s2 = stipple_p->base.body;
               s3 = shaders[1]->apple9_body;
            } else {
               s1 = cull_p ? cull_p->base.body : stipple_p->base.body;
               s2 = shaders[1]->apple9_body;
            }
            if (cull_p) {
               pub_count = MAX2(pub_count, cull_p->publication_count);
               scratch_size = MAX2(scratch_size, cull_p->scratch_size);
               atomic_frame = MAX2(atomic_frame, cull_p->atomic_frame_size);
            }
            if (stipple_p) {
               pub_count = MAX2(pub_count, stipple_p->publication_count);
               scratch_size = MAX2(scratch_size, stipple_p->scratch_size);
               atomic_frame = MAX2(atomic_frame, stipple_p->atomic_frame_size);
            }
         }
         linked_fs_entry = hk_apple9_get_linked_entry(
            dev, s1, s2, s3, NULL, NULL, 0, MAX2(scratch_size, atomic_frame),
            pub_count, 1);
         if (!linked_fs_entry)
            UNSUPPORTED();
         cmd->apple9_linked_fs.program_id = linked_fs_entry->program_id;
         cmd->apple9_linked_fs.body = &linked_fs_entry->lru.body;
         cmd->apple9_linked_fs.bo = linked_fs_entry->lru.body.bo;
         cmd->apple9_linked_fs.preamble_base = 0;
         cmd->apple9_linked_fs.preamble_size = 0;
         cmd->apple9_linked_fs.publication_count = pub_count;
         cmd->apple9_linked_fs.scratch_size = scratch_size;
         cmd->apple9_linked_fs.atomic_frame_size = atomic_frame;
      }
      cmd->apple9_linked_fs.releases_zs =
         fragment->releases_zs ||
         (cull_p && cull_p->releases_zs) ||
         (stipple_p && stipple_p->releases_zs);
      fragment = &cmd->apple9_linked_fs;
   } else if (shaders[1]->b.info.apple9_fs_epilog.uses_epilog) {
      if (!shaders[1]->apple9_body)
         UNSUPPORTED();
      struct hk_apple9_cull_prolog *cull_p = NULL;
      struct hk_apple9_stipple_prolog *stipple_p = NULL;
      struct hk_apple9_stats_prolog *stats_p = NULL;
      if (need_cull_prolog) {
         struct agx_apple9_cull_prolog_key ckey;
         memset(&ckey, 0, sizeof(ckey));
         ckey.arch =
            agx_is_apple10(&dev->dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
         ckey.mask = cull_mask;
         ckey.count = (uint8_t)cull_count;
         ckey.cf_base = cull_cf_base;
         ckey.standalone = false;
         cull_p = hk_apple9_get_cull_prolog(dev, &ckey);
         if (!cull_p)
            UNSUPPORTED();
      }
      if (need_stipple_prolog) {
         struct agx_apple9_stipple_prolog_key skey;
         memset(&skey, 0, sizeof(skey));
         skey.arch =
            agx_is_apple10(&dev->dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
         skey.cf_base = stipple_cf_base;
         skey.standalone = false;
         stipple_p = hk_apple9_get_stipple_prolog(dev, &skey);
         if (!stipple_p)
            UNSUPPORTED();
      }
      if (need_stats_prolog) {
         if (shaders[1]->b.info.apple9_fs_epilog.per_sample)
            UNSUPPORTED();
         stats_p = hk_apple9_get_stats_prolog(dev);
         if (!stats_p)
            UNSUPPORTED();
      }
      struct agx_shader_body *prolog1 =
         cull_p ? cull_p->base.body : (stipple_p ? stipple_p->base.body : NULL);
      struct agx_shader_body *prolog2 =
         (cull_p && stipple_p) ? stipple_p->base.body : NULL;
      const unsigned nr_targets = MIN2(gfx->render.color_att_count, 8);
      const unsigned samples =
         dyn->ms.rasterization_samples
            ? dyn->ms.rasterization_samples
            : MAX2(gfx->render.tilebuffer.nr_samples, 1);
      const bool late_zs =
         hk_apple9_draw_late_zs(dyn, &gfx->render, fragment_api) ||
         force_never_in_shader;
      struct agx_apple9_fs_epilog_key ekey;
      memset(&ekey, 0, sizeof(ekey));
      ekey.arch =
         agx_is_apple10(&dev->dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
      hk_apple9_copy_fs_epilog_iface(&ekey.iface,
                                     &shaders[1]->b.info.apple9_fs_epilog);
      ekey.nr_targets = nr_targets;
      ekey.late_zs =
         late_zs && !ekey.iface.writes_depth && !ekey.iface.early_fragment_tests;
      uint8_t epilog_z_cf_index = 0;
      if (ekey.late_zs) {
         if (fragment->apple9_reads_z) {
            ekey.z_cf_index = (uint8_t)(fragment->varying_components + 1 +
                                        fragment->reads_primitive_id);
         } else {
            if (next_cf >= 255)
               UNSUPPORTED();
            epilog_z_cf_index = (uint8_t)next_cf++;
            ekey.z_cf_index = epilog_z_cf_index;
         }
      }
      ekey.per_sample = ekey.iface.per_sample;
      ekey.prolog_defers_zs_test = need_cull_prolog || need_stipple_prolog;
      for (unsigned rt = 0; rt < nr_targets; ++rt)
         ekey.color_map[rt] = dyn->cal.color_map[rt];
      for (unsigned rt = 0; rt < MAX2(nr_targets, 1); ++rt) {
         struct agx_apple9_blend *b = &ekey.blend[rt];
         b->format = rt < nr_targets && gfx->render.color_att[rt].iview
            ? hk_format_to_pipe_format(gfx->render.color_att[rt].vk_format)
            : PIPE_FORMAT_NONE;
         b->color_attachment_unused =
            b->format == PIPE_FORMAT_NONE ||
            !!(shaders[1]->info.apple9_undefined_colors & BITFIELD_BIT(rt));
         b->samples = samples;
         b->sample_mask_single_sample = true;
         b->disabled_samples =
            (uint8_t)(~dyn->ms.sample_mask & BITFIELD_MASK(samples));
         b->alpha_to_coverage = dyn->ms.alpha_to_coverage_enable;
         b->alpha_to_one = dyn->ms.alpha_to_one_enable;
         b->rgb_src = b->alpha_src = PIPE_BLENDFACTOR_ONE;
         b->rgb_dst = b->alpha_dst = PIPE_BLENDFACTOR_ZERO;
         b->rgb_func = b->alpha_func = PIPE_BLEND_ADD;
         if (rt < nr_targets) {
            const struct vk_color_blend_attachment_state *cb =
               &dyn->cb.attachments[rt];
            b->colormask =
               (dyn->cb.color_write_enables & BITFIELD_BIT(rt)) ? cb->write_mask : 0;
            b->logicop_enable = dyn->cb.logic_op_enable;
            b->logicop_func = vk_logic_op_to_pipe(dyn->cb.logic_op);
            if (cb->blend_enable && cb->color_blend_op >= VK_BLEND_OP_ZERO_EXT) {
               b->advanced_mode = vk_advanced_blend_op_to_pipe(cb->color_blend_op);
               b->advanced_overlap = vk_blend_overlap_to_pipe(cb->blend_overlap);
               b->src_premultiplied = cb->src_premultiplied;
               b->dst_premultiplied = cb->dst_premultiplied;
            } else if (cb->blend_enable) {
               b->rgb_src = vk_blend_factor_to_pipe(cb->src_color_blend_factor);
               b->rgb_dst = vk_blend_factor_to_pipe(cb->dst_color_blend_factor);
               b->alpha_src = vk_blend_factor_to_pipe(cb->src_alpha_blend_factor);
               b->alpha_dst = vk_blend_factor_to_pipe(cb->dst_alpha_blend_factor);
               b->rgb_func = vk_blend_op_to_pipe(cb->color_blend_op);
               b->alpha_func = vk_blend_op_to_pipe(cb->alpha_blend_op);
            }
         }
      }
      struct hk_apple9_fs_epilog *epilog = hk_apple9_get_fs_epilog(dev, &ekey);
      if (!epilog)
         UNSUPPORTED();
      uint16_t pub_count =
         MAX2(fragment->publication_count, epilog->publication_count);
      uint32_t scratch_size =
         MAX2(fragment->scratch_size, epilog->scratch_size);
      uint8_t atomic_frame =
         MAX2(fragment->atomic_frame_size, epilog->atomic_frame_size);
      if (cull_p) {
         pub_count = MAX2(pub_count, cull_p->publication_count);
         scratch_size = MAX2(scratch_size, cull_p->scratch_size);
         atomic_frame = MAX2(atomic_frame, cull_p->atomic_frame_size);
      }
      if (stipple_p) {
         pub_count = MAX2(pub_count, stipple_p->publication_count);
         scratch_size = MAX2(scratch_size, stipple_p->scratch_size);
         atomic_frame = MAX2(atomic_frame, stipple_p->atomic_frame_size);
      }
      if (stats_p) {
         pub_count = MAX2(pub_count, stats_p->publication_count);
         scratch_size = MAX2(scratch_size, stats_p->scratch_size);
         atomic_frame = MAX2(atomic_frame, stats_p->atomic_frame_size);
      }
      uint64_t preamble_addr =
         fragment->preamble_size
            ? shaders[1]->apple9_body->addr + fragment->preamble_offset
            : 0;
      cmd->apple9_linked_fs = *fragment;
      if (need_stipple_prolog) {
         if (cmd->apple9_linked_fs.resource_count == 0) {
            cmd->apple9_linked_fs.resource_count = 1;
            cmd->apple9_linked_fs.resource_binding[0] =
               AGX_APPLE9_GRAPHICS_SYSVAL_BINDING;
         } else if (cmd->apple9_linked_fs.resource_binding[0] !=
                    AGX_APPLE9_GRAPHICS_SYSVAL_BINDING) {
            UNSUPPORTED();
         }
      }
      if (need_stats_prolog) {
         if (cmd->apple9_linked_fs.resource_count == 0) {
            cmd->apple9_linked_fs.resource_binding[0] =
               AGX_APPLE9_GRAPHICS_SYSVAL_BINDING;
            cmd->apple9_linked_fs.resource_binding[1] = 0;
            cmd->apple9_linked_fs.resource_count = 2;
         } else if (cmd->apple9_linked_fs.resource_binding[0] !=
                    AGX_APPLE9_GRAPHICS_SYSVAL_BINDING) {
            UNSUPPORTED();
         } else if (cmd->apple9_linked_fs.resource_count == 1) {
            cmd->apple9_linked_fs.resource_binding[1] = 0;
            cmd->apple9_linked_fs.resource_count = 2;
         } else if (cmd->apple9_linked_fs.resource_binding[1] != 0) {
            UNSUPPORTED();
         }
      }
      bool tramp_releases_zs = false;
      if (ekey.per_sample) {
         uint16_t tile_access_mode = fragment->image_mask ? 0x700 : 0x600;
         bool emit_tile_fence = nr_targets > 0 || fragment->reads_tile ||
                                epilog->reads_tile || fragment->pixel_interlock;
         bool emit_zs_release = fragment->uses_discard || epilog->uses_discard ||
                                fragment->writes_depth || epilog->writes_depth ||
                                ekey.iface.writes_stencil ||
                                ekey.iface.early_fragment_tests ||
                                ekey.late_zs || ekey.prolog_defers_zs_test;
         tramp_releases_zs = emit_zs_release;
         tramp_fs_entry = hk_apple9_get_per_sample_trampoline(
            dev, prolog1, prolog2, shaders[1]->apple9_body, epilog->base.body,
            (uint8_t)samples, tile_access_mode, emit_zs_release, emit_tile_fence,
            preamble_addr, MAX2(scratch_size, atomic_frame), pub_count);
         if (!tramp_fs_entry)
            UNSUPPORTED();
         cmd->apple9_linked_fs.program_id = tramp_fs_entry->program_id;
         cmd->apple9_linked_fs.body = &tramp_fs_entry->lru.body;
         cmd->apple9_linked_fs.bo = tramp_fs_entry->lru.body.bo;
      } else {
         struct agx_shader_body *stages[5] = {NULL};
         unsigned nstages = 0;
         if (cull_p)
            stages[nstages++] = cull_p->base.body;
         if (stipple_p)
            stages[nstages++] = stipple_p->base.body;
         if (stats_p)
            stages[nstages++] = stats_p->body;
         stages[nstages++] = shaders[1]->apple9_body;
         stages[nstages++] = epilog->base.body;
         linked_fs_entry = hk_apple9_get_linked_entry(
            dev, stages[0], stages[1], stages[2], stages[3], stages[4],
            preamble_addr, MAX2(scratch_size, atomic_frame), pub_count, 1);
         if (!linked_fs_entry)
            UNSUPPORTED();
         cmd->apple9_linked_fs.program_id = linked_fs_entry->program_id;
         cmd->apple9_linked_fs.body = &linked_fs_entry->lru.body;
         cmd->apple9_linked_fs.bo = linked_fs_entry->lru.body.bo;
      }
      cmd->apple9_linked_fs.preamble_base = shaders[1]->apple9_body->addr;
      cmd->apple9_linked_fs.publication_count = pub_count;
      cmd->apple9_linked_fs.scratch_size = scratch_size;
      cmd->apple9_linked_fs.atomic_frame_size = atomic_frame;
      cmd->apple9_linked_fs.render_targets = nr_targets;
      cmd->apple9_linked_fs.reads_tile = fragment->reads_tile || epilog->reads_tile;
      cmd->apple9_linked_fs.uses_discard =
         fragment->uses_discard || epilog->uses_discard ||
         need_cull_prolog || need_stipple_prolog;
      cmd->apple9_linked_fs.releases_zs =
         fragment->releases_zs || epilog->releases_zs ||
         (cull_p && cull_p->releases_zs) ||
         (stipple_p && stipple_p->releases_zs) || tramp_releases_zs;
      cmd->apple9_linked_fs.writes_depth =
         fragment->writes_depth || epilog->writes_depth;
      cmd->apple9_linked_fs.prolog_cull_count =
         need_cull_prolog ? (uint8_t)cull_count : 0;
      cmd->apple9_linked_fs.prolog_cull_mask = need_cull_prolog && cull_mask;
      cmd->apple9_linked_fs.prolog_cull_cf_base = cull_cf_base;
      cmd->apple9_linked_fs.prolog_line_stipple = need_stipple_prolog;
      cmd->apple9_linked_fs.prolog_stipple_cf_base = stipple_cf_base;
      cmd->apple9_linked_fs.epilog_z_cf_index = epilog_z_cf_index;
      fragment = &cmd->apple9_linked_fs;
   } else if (need_cull_prolog || need_stipple_prolog) {
      if (!shaders[1]->apple9_body)
         UNSUPPORTED();
      struct hk_apple9_cull_prolog *cull_p = NULL;
      struct hk_apple9_stipple_prolog *stipple_p = NULL;
      if (need_cull_prolog) {
         struct agx_apple9_cull_prolog_key ckey;
         memset(&ckey, 0, sizeof(ckey));
         ckey.arch =
            agx_is_apple10(&dev->dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
         ckey.mask = cull_mask;
         ckey.count = (uint8_t)cull_count;
         ckey.cf_base = cull_cf_base;
         ckey.standalone = false;
         cull_p = hk_apple9_get_cull_prolog(dev, &ckey);
         if (!cull_p)
            UNSUPPORTED();
      }
      if (need_stipple_prolog) {
         struct agx_apple9_stipple_prolog_key skey;
         memset(&skey, 0, sizeof(skey));
         skey.arch =
            agx_is_apple10(&dev->dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
         skey.cf_base = stipple_cf_base;
         skey.standalone = false;
         stipple_p = hk_apple9_get_stipple_prolog(dev, &skey);
         if (!stipple_p)
            UNSUPPORTED();
      }
      cmd->apple9_linked_fs = *fragment;
      if (need_stipple_prolog) {
         if (cmd->apple9_linked_fs.resource_count == 0) {
            cmd->apple9_linked_fs.resource_count = 1;
            cmd->apple9_linked_fs.resource_binding[0] =
               AGX_APPLE9_GRAPHICS_SYSVAL_BINDING;
         } else if (cmd->apple9_linked_fs.resource_binding[0] !=
                    AGX_APPLE9_GRAPHICS_SYSVAL_BINDING) {
            UNSUPPORTED();
         }
      }
      uint16_t pub_count = fragment->publication_count;
      uint32_t scratch_size = fragment->scratch_size;
      uint8_t atomic_frame = fragment->atomic_frame_size;
      if (cull_p) {
         pub_count = MAX2(pub_count, cull_p->publication_count);
         scratch_size = MAX2(scratch_size, cull_p->scratch_size);
         atomic_frame = MAX2(atomic_frame, cull_p->atomic_frame_size);
      }
      if (stipple_p) {
         pub_count = MAX2(pub_count, stipple_p->publication_count);
         scratch_size = MAX2(scratch_size, stipple_p->scratch_size);
         atomic_frame = MAX2(atomic_frame, stipple_p->atomic_frame_size);
      }
      uint64_t preamble_addr =
         fragment->preamble_size
            ? shaders[1]->apple9_body->addr + fragment->preamble_offset
            : 0;
      linked_fs_entry = hk_apple9_get_linked_entry(
         dev, cull_p ? cull_p->base.body : stipple_p->base.body,
         (cull_p && stipple_p) ? stipple_p->base.body : shaders[1]->apple9_body,
         (cull_p && stipple_p) ? shaders[1]->apple9_body : NULL, NULL, NULL,
         preamble_addr, MAX2(scratch_size, atomic_frame), pub_count, 1);
      if (!linked_fs_entry)
         UNSUPPORTED();
      cmd->apple9_linked_fs.program_id = linked_fs_entry->program_id;
      cmd->apple9_linked_fs.body = &linked_fs_entry->lru.body;
      cmd->apple9_linked_fs.bo = linked_fs_entry->lru.body.bo;
      cmd->apple9_linked_fs.preamble_base = shaders[1]->apple9_body->addr;
      cmd->apple9_linked_fs.publication_count = pub_count;
      cmd->apple9_linked_fs.scratch_size = scratch_size;
      cmd->apple9_linked_fs.atomic_frame_size = atomic_frame;
      cmd->apple9_linked_fs.uses_discard = true;
      cmd->apple9_linked_fs.releases_zs =
         fragment->releases_zs ||
         (cull_p && cull_p->releases_zs) ||
         (stipple_p && stipple_p->releases_zs);
      cmd->apple9_linked_fs.prolog_cull_count =
         need_cull_prolog ? (uint8_t)cull_count : 0;
      cmd->apple9_linked_fs.prolog_cull_mask = need_cull_prolog && cull_mask;
      cmd->apple9_linked_fs.prolog_cull_cf_base = cull_cf_base;
      cmd->apple9_linked_fs.prolog_line_stipple = need_stipple_prolog;
      cmd->apple9_linked_fs.prolog_stipple_cf_base = stipple_cf_base;
      fragment = &cmd->apple9_linked_fs;
   }
   const uint64_t link_vs_id =
      vs_vary_id ? (vertex->program_id ^ (vs_vary_id * 0x9e3779b97f4a7c15ull))
                 : vertex->program_id;
   if (!vertex->program_id || !fragment->program_id ||
       cmd->apple9_linked_id[0] != link_vs_id ||
       cmd->apple9_linked_id[1] != fragment->program_id ||
       cmd->apple9_linked.vertex != vertex ||
       cmd->apple9_linked.fragment != fragment) {
      if (!agx_apple9_link_render_pipeline(&cmd->apple9_linked, vertex,
                                           fragment)) {
         cmd->apple9_linked_id[0] = cmd->apple9_linked_id[1] = 0;
         UNSUPPORTED();
      }
      cmd->apple9_linked_id[0] = link_vs_id;
      cmd->apple9_linked_id[1] = fragment->program_id;
      cmd->apple9_linked.g17g = agx_is_apple10(&dev->dev);
      agx_apple9_build_ppp_static(&cmd->apple9_linked, cmd->apple9_ppp_static);
      cmd->apple9_linked.ppp_static = cmd->apple9_ppp_static;
   }
   struct agx_apple9_render_pipeline pipeline = cmd->apple9_linked;
   /* Attachmentless render passes acquire their sample count from the first
    * drawing pipeline. Keep the native tile layout and submission state in
    * agreement with the fragment launch, including a pre-existing query CS.
    */
   if (!gfx->render.tilebuffer.nr_samples && dyn->ms.rasterization_samples) {
      gfx->render.tilebuffer.nr_samples = dyn->ms.rasterization_samples;
      gfx->render.tilebuffer.sample_size_B = ALIGN_POT(
         agx_apple9_tile_sample_bytes(0, dyn->ms.rasterization_samples), 8);
      gfx->render.tilebuffer.tile_size =
         dyn->ms.rasterization_samples == 4 ? 32 * 16 : 32 * 32;
   }
   pipeline.samples = MAX2(gfx->render.tilebuffer.nr_samples, 1);
   for (unsigned rt = 0; rt < gfx->render.color_att_count; ++rt) {
      struct hk_image_view *view = gfx->render.color_att[rt].iview;
      pipeline.color_formats[rt] =
         view ? hk_format_to_pipe_format(view->vk.format)
              : PIPE_FORMAT_R8G8B8A8_UNORM;
   }
   static const uint8_t primitives[] = {
      AGX_PRIMITIVE_POINTS,         AGX_PRIMITIVE_LINES,
      AGX_PRIMITIVE_LINE_STRIP,     AGX_PRIMITIVE_TRIANGLES,
      AGX_PRIMITIVE_TRIANGLE_STRIP, AGX_PRIMITIVE_TRIANGLE_FAN,
   };
   /* Mesa meta rectangles are already expanded to two ordinary triangles. */
   pipeline.primitive =
      emulated ? hk_apple9_rast_primitive(gs_prim)
      : dyn->ia.primitive_topology == VK_PRIMITIVE_TOPOLOGY_META_RECT_LIST_MESA ||
           gfx->apple9_fan_unrolled
         ? AGX_PRIMITIVE_TRIANGLES
         : primitives[dyn->ia.primitive_topology];
   /* Emulated stages emit their primitives for the same provoking mode.
    * Stippled lines without them take the segment start from the first
    * vertex, see hk_apple9_lower_line_stipple_fs. Nothing else observes the
    * change: such fragment shaders read no flat varyings, layer or viewport
    * index (primitive ID does not depend on the provoking vertex), and the
    * root table keeps the API mode for transform feedback and adjacency.
    * Fans that are not unrolled have no observable provoking vertex either,
    * and native fans flat shade consistently only from their first vertex. */
   const bool native_fan =
      !mesh && !gs && !tes &&
      dyn->ia.primitive_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN &&
      !gfx->apple9_fan_unrolled;
   pipeline.flatshade_first =
      dyn->rs.provoking_vertex != VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT ||
      native_fan ||
      (!mesh && !gs && !adjacency && shaders[1]->info.apple9_line_stipple_first);
   if (draw.indexed) {
      pipeline.index_size = agx_index_size_to_B(draw.index_size);
      uint64_t offset = agx_is_indirect(draw.b)
                           ? 0
                           : (uint64_t)draw.start * pipeline.index_size;
      uint64_t index_buffer = draw.index_buffer;
      uint64_t index_range = draw.index_buffer_range_B;
      /* Null bindings and reads past the binding fetch index zero. The
       * hardware bounds the fetch by the extent, and the source must lie in
       * the USC aperture, so use a small zeroed pool allocation.
       */
      if (offset >= index_range) {
         struct agx_ptr zero = hk_pool_usc_alloc(cmd, 16, 16);
         if (!zero.cpu)
            goto cleanup;
         memset(zero.cpu, 0, 16);
         index_buffer = zero.gpu;
         index_range = 16;
         offset = 0;
      }
      pipeline.index_buffer = index_buffer + offset;
      if (pipeline.index_buffer < dev->dev.shader_base ||
          pipeline.index_buffer >= dev->dev.shader_base + (1ull << 32))
         UNSUPPORTED();
      hk_apple9_set_index_fetch(&pipeline, draw, index_buffer, index_range, offset);
      pipeline.primitive_restart =
         emulated ? draw.restart : dyn->ia.primitive_restart_enable;
      pipeline.restart_index =
         emulated ? BITFIELD_MASK(pipeline.index_size * 8) : gfx->index.restart;
   }
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false);
   if (!cs)
      goto cleanup;
   cs = hk_occlusion_prepare_draw(cmd, cs);
   if (!cs)
      goto cleanup;
   /* Selection and preparation guarantee a leading native state and blocks
    * the profile admits. Keep this backstop before publishing a malformed
    * stream. */
   bool need_check = cs->apple9_native_mesh ||
                     (native_grid && cs->current != cs->start);
   bool append = !need_check || hk_apple9_native_can_append(cmd, cs, !!native_grid);
   bool allow_multilayer_msaa = hk_apple9_native_mesh_enabled();
   uint32_t layers = gfx->render.view_mask
                        ? util_last_bit(gfx->render.view_mask)
                        : gfx->render.layer_count;
   if (!append ||
       (native_grid &&
        ((!allow_multilayer_msaa &&
          (pipeline.samples != 1 || layers != 1)) ||
         (pipeline.samples != 1 && pipeline.samples != 2 &&
          pipeline.samples != 4) ||
         !layers || layers > 2048)))
      UNSUPPORTED();
   cs->tib = gfx->render.tilebuffer;
   const struct vk_dynamic_graphics_state *ms_dyn = &cmd->vk.dynamic_graphics_state;
   gfx->apple9_sample_positions =
      hk_apple9_draw_sample_positions(ms_dyn, pipeline.samples);
   /* hk_apple9_prepare_draw committed the render's positions; meta draws
    * only fill them in for a render that has none yet. */
   if (!cs->has_sample_locations)
      cs->ppp_multisamplectl = gfx->apple9_sample_positions;
   struct agx_apple9_uniform_draw *record =
      &cmd->apple9_draw[cmd->apple9_draw_current];
   agx_apple9_uniform_draw_reset(record);
   /* Rasterizer discard pipelines may omit viewport/scissor state entirely.
    * Supply harmless hardware state without consulting those ignored API
    * values or dropping the draw through the empty-scissor optimization.
    */
   const VkViewport discard_viewport = {.width = 1, .height = 1, .maxDepth = 1};
   const VkRect2D *area = &gfx->render.area;
   unsigned viewports = rasterizer_discard ? 1 : dyn->vp.viewport_count;
   record->viewport_count = viewports;
   /* Viewport scissors are consecutive; the shader's viewport index selects
    * both the transform and the scissor. The tile-granular region clip is
    * their union.
    */
   struct agx_scissor_packed scissors[AGX_APPLE9_MAX_VIEWPORTS];
   int bbox[4] = {INT_MAX, INT_MAX, INT_MIN, INT_MIN};
   /* G17G hardware line rasterizer breaks Y diamond-corner ties toward the
    * previous pixel (bottom-left convention: (k-1, k]) rather than Vulkan top-
    * left [k, k+1). Shifting Y by 1/256 px (one 16.8 subpixel) converts (k-1, k]
    * bijectively into [k, k+1) without perturbing non-integer coordinates. */
   const float line_y_bias =
      (agx_is_apple10(&dev->dev) && lines) ? 0x1p-8f : 0.0f;
   for (unsigned v = 0; v < viewports; ++v) {
      const VkViewport *vp =
         rasterizer_discard ? &discard_viewport : &dyn->vp.viewports[v];
      float transform[6] = {
         vp->x + vp->width * 0.5f,                vp->width * 0.5f,
         vp->y + vp->height * 0.5f + line_y_bias, vp->height * 0.5f,
         vp->minDepth,                            vp->maxDepth - vp->minDepth,
      };
      if (v == 0) {
         for (unsigned axis = 0; axis < 3; ++axis) {
            record->viewport_translate[axis] = transform[axis * 2];
            record->viewport_scale[axis] = transform[axis * 2 + 1];
         }
      } else {
         memcpy(record->viewports[v - 1], transform, sizeof(transform));
      }
      const VkRect2D *sc = rasterizer_discard ? area : &dyn->vp.scissors[v];
      int minx = MAX2(sc->offset.x, area->offset.x);
      int miny = MAX2(sc->offset.y, area->offset.y);
      int maxx = MIN2((int64_t)sc->offset.x + sc->extent.width,
                      (int64_t)area->offset.x + area->extent.width);
      int maxy = MIN2((int64_t)sc->offset.y + sc->extent.height,
                      (int64_t)area->offset.y + area->extent.height);
      /* Clipping has a guard band, so primitives are also scissored to
       * their viewport, which may be inverted.
       */
      if (!rasterizer_discard) {
         minx = MAX2(minx, (int)floorf(MIN2(vp->x, vp->x + vp->width)));
         miny = MAX2(miny, (int)floorf(MIN2(vp->y, vp->y + vp->height)));
         maxx = MIN2(maxx, (int)ceilf(MAX2(vp->x, vp->x + vp->width)));
         maxy = MIN2(maxy, (int)ceilf(MAX2(vp->y, vp->y + vp->height)));
      }
      if (minx >= maxx || miny >= maxy) {
         /* Empty scissor: a zero-area rectangle. */
         maxx = minx = MAX2(minx, 0);
         maxy = miny = MAX2(miny, 0);
      } else {
         bbox[0] = MIN2(bbox[0], minx);
         bbox[1] = MIN2(bbox[1], miny);
         bbox[2] = MAX2(bbox[2], maxx);
         bbox[3] = MAX2(bbox[3], maxy);
      }
      /* Depth clamping bounds depth to the viewport's range, unless a range
       * is requested instead. Unclamped depth is bounded to [0, 1], which
       * is what depthClampZeroOne specifies when clamping is disabled.
       */
      float clamp_min = MIN2(vp->minDepth, vp->maxDepth);
      float clamp_max = MAX2(vp->minDepth, vp->maxDepth);
      if (dyn->vp.depth_clamp_mode ==
          VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT) {
         clamp_min = dyn->vp.depth_clamp_range.minDepthClamp;
         clamp_max = dyn->vp.depth_clamp_range.maxDepthClamp;
      }
      agx_pack_scissor(&scissors[v], minx, maxx, miny, maxy,
                       dyn->rs.depth_clamp_enable ? clamp_min : 0.0f,
                       dyn->rs.depth_clamp_enable ? clamp_max : 1.0f);
      /* The scissor range bounds fixed-function depth only; shaders clamp
       * their own depth exports (hk_apple9_clamp_depth_export). */
      if (v == 0) {
         gfx->descriptors.root.draw.depth_clamp[0] =
            dyn->rs.depth_clamp_enable ? clamp_min : 0;
         gfx->descriptors.root.draw.depth_clamp[1] =
            dyn->rs.depth_clamp_enable ? clamp_max : 1;
      }
   }
   if (bbox[0] >= bbox[2]) {
      /* Every viewport scissor is empty, so nothing rasterizes. The hardware
       * vertex program still owns pre-rasterization side effects: geometry
       * shader stores and atomics run in its rasterization variant (poly
       * emits a culled dummy primitive for them), and so do vertex shader
       * stores and transform feedback. Mesh records were written as compute.
       * Only drop draws without such effects; otherwise run against a
       * zero-area region.
       */
      bool effects = gfx->xfb_enabled;
      for (unsigned s = 0; s < MESA_SHADER_FRAGMENT && !effects; ++s)
         effects = gfx->shaders[s] && gfx->shaders[s]->writes_memory;
      effects |= native_grid && mesh && mesh->writes_memory;
      effects |= (native_object_groups || native_object_indirect) &&
                 gfx->shaders[MESA_SHADER_TASK] &&
                 gfx->shaders[MESA_SHADER_TASK]->writes_memory;
      effects |= (native_grid || native_object_groups || native_object_indirect) &&
                 mesh &&
                 (gfx->mesh_pg_query ||
                  (gfx->descriptors.root.draw.pipeline_stats_flags &
                   (VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT |
                    VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT |
                    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
                    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT)));
      effects |= native_object_groups && gfx->shaders[MESA_SHADER_TESS_EVAL] &&
                 (gfx->descriptors.root.draw.pipeline_stats_flags &
                  (VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT |
                   VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
                   VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT));
      if (!effects)
         goto cleanup;
      bbox[0] = bbox[1] = bbox[2] = bbox[3] = 0;
   }
   const bool g17g = agx_is_apple10(&dev->dev);
   record->scissor_min[0] = bbox[0];
   record->scissor_min[1] = bbox[1];
   record->scissor_max[0] = bbox[2];
   record->scissor_max[1] = bbox[3];
   memcpy(record->scissors, scissors, viewports * sizeof(scissors[0]));
   if (!g17g) {
      unsigned scissor_count = cs->scissor.size / AGX_SCISSOR_LENGTH;
      if (scissor_count >= viewports &&
          !memcmp((uint8_t *)cs->scissor.data +
                     (scissor_count - viewports) * AGX_SCISSOR_LENGTH,
                  scissors, viewports * sizeof(scissors[0]))) {
         record->scissor_index = scissor_count - viewports;
      } else {
         assert(scissor_count + viewports <= UINT16_MAX);
         record->scissor_index = scissor_count;
         util_dynarray_append_array(&cs->scissor, struct agx_scissor_packed,
                                    scissors, viewports);
      }
   }
   bool bias = dyn->rs.depth_bias.enable && !points && !lines;
   if (bias) {
      bool d16 = gfx->render.depth_att.vk_format == VK_FORMAT_D16_UNORM;
      bool force_unorm =
         dyn->rs.depth_bias.representation ==
         VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT;
      bool exact = dyn->rs.depth_bias.exact;
      bool unorm = d16 || force_unorm;
      /* UNORM representations use a fixed depth unit: 2^-16 for D16 and
       * 2^-24 when forced, or twice that unless exact. Floating depth uses
       * the exponent-dependent unit 2^(e - 23) directly. The submission
       * selects the matching mode.
       */
      float scale = d16         ? 1.0f / (exact ? (1 << 16) : (1 << 15))
                    : force_unorm ? 1.0f / (exact ? (1 << 24) : (1 << 23))
                                  : 1.0f;
      assert(cs->cr.dbias_is_int == (unorm ? U_TRISTATE_YES : U_TRISTATE_NO));
      struct agx_depth_bias_packed depth_bias;
      agx_pack_depth_bias(&depth_bias, dyn->rs.depth_bias.constant_factor * scale,
                          dyn->rs.depth_bias.slope_factor,
                          dyn->rs.depth_bias.clamp);
      if (g17g) {
         memcpy(record->depth_bias, &depth_bias, sizeof(depth_bias));
      } else {
         unsigned count = cs->depth_bias.size / AGX_DEPTH_BIAS_LENGTH;
         if (count && !memcmp((uint8_t *)cs->depth_bias.data +
                                 (count - 1) * AGX_DEPTH_BIAS_LENGTH,
                              &depth_bias, sizeof(depth_bias))) {
            record->depth_bias_index = count - 1;
         } else {
            assert(count < UINT16_MAX);
            record->depth_bias_index = count;
            util_dynarray_append(&cs->depth_bias, depth_bias);
         }
      }
   }
   bool stencil = dyn->ds.stencil.test_enable && gfx->render.stencil_att.iview;
   record->depth_control =
      0x200 | (1u << 16) | (bias ? 1u << 17 : 0) |
      (stencil ? 3u << 18 : (g17g && !depth_test ? 1u << 18 : 0)) |
      (rasterizer_discard ? 1u << 21 : 0);
   record->occlusion_index = gfx->occlusion.index;
   record->visibility_mode = rasterizer_discard ? 0 : gfx->occlusion.mode;
   record->depth_control |= record->visibility_mode << 14;
   gfx->descriptors.root.draw.force_never_in_shader = force_never_in_shader;
   /* The shader fails a forced NEVER test itself (hk_apple9_clamp_depth_export). */
   VkCompareOp depth_compare = !depth_test ? VK_COMPARE_OP_ALWAYS
                               : force_never_in_shader ? VK_COMPARE_OP_LESS
                                                       : dyn->ds.depth.compare_op;
   record->depth_face[0] = record->depth_face[1] =
      (agx_pack_line_width(dyn->rs.line.width) << 8) |
      (depth_compare << 24) |
      ((depth_test && dyn->ds.depth.write_enable) ? 0 : (1 << 21)) |
      (dyn->rs.polygon_mode << 18);
   for (unsigned face = 0; face < 2; ++face) {
      const struct vk_stencil_test_face_state *st =
         face ? &dyn->ds.stencil.back : &dyn->ds.stencil.front;
      record->depth_face[face] |= st->reference & 0xff;
      record->stencil[face] = agx_pack_fragment_stencil(
         stencil ? st->write_mask : 0xff, stencil ? st->compare_mask : 0xff,
         stencil ? (enum agx_stencil_op)st->op.pass : AGX_STENCIL_OP_KEEP,
         stencil ? (enum agx_stencil_op)st->op.depth_fail : AGX_STENCIL_OP_KEEP,
         stencil ? (enum agx_stencil_op)st->op.fail : AGX_STENCIL_OP_KEEP,
         stencil ? (enum agx_zs_func)st->op.compare : AGX_ZS_FUNC_ALWAYS);
   }
   bool depth_clip = vk_rasterization_state_depth_clip_enable(&dyn->rs);
   record->raster_control = agx_pack_cull(
      (dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT) != 0,
      (dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT) != 0, 0, depth_clip,
      !depth_clip,
      /* Bresenham lines cover every sample of a covered pixel. */
      lines && dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR,
      false, rasterizer_discard);
   bool front_ccw = dyn->rs.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE;
   /* The hardware-VS TES consumes the tessellator's unswapped indices, so
    * encode its domain winding here. Native TES already applies the existing
    * software-TES index swap, including domain origin: do not flip twice. */
   if (tes && !gs && !native_grid) {
      front_ccw ^= gfx->tess.info.ccw;
      front_ccw ^= dyn->ts.domain_origin ==
                   VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
   }
   record->raster_control |= front_ccw ? 1u << 16 : 0;
   record->object_type = points ? AGX_OBJECT_TYPE_POINT_SPRITE_UV01
                        : lines ? AGX_OBJECT_TYPE_LINE
                                : AGX_OBJECT_TYPE_TRIANGLE;
   record->reads_tile = fragment->reads_tile;
   record->uses_discard = fragment->uses_discard;
   record->writes_depth = fragment->writes_depth;
   record->disable_tri_merging = fragment->disable_tri_merging;
   record->pixel_interlock = fragment->pixel_interlock;
   record->flatshade_first = pipeline.flatshade_first;
   gfx->descriptors.root.draw.provoking =
      dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT ? 2 : 0;
   gfx->descriptors.root.draw.producer_writes_viewport =
      !!(vertex->varyings.mask[VARYING_SLOT_VIEWPORT] & 1);
   gfx->descriptors.root.draw.polygon_point_facing =
      dyn->rs.polygon_mode == VK_POLYGON_MODE_POINT &&
      (vertex->varyings.mask[VARYING_SLOT_FOGC] & 1);
   gfx->descriptors.root.draw.depth_clamp_enable =
      dyn->rs.depth_clamp_enable ? 1 : 0;
   gfx->descriptors.root.draw.api_sample_mask =
      dyn->ms.sample_mask & BITFIELD_MASK(pipeline.samples);
   gfx->descriptors.root.draw.samples_log2 = util_logbase2(pipeline.samples);
   gfx->descriptors.root.draw.clip_z_coeff =
      dyn->vp.depth_clip_negative_one_to_one ? 0.5f : 0.0f;
   gfx->descriptors.root.draw.rasterized_prim =
      (points ? 2 : lines ? 1 : 0) |
      (!emulated &&
       dyn->ia.primitive_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN &&
       dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT
          ? 4 : 0);
   if (hk_apple9_reads_draw_id(gfx))
      gfx->descriptors.root.draw.draw_id = draw_id;
   gfx->descriptors.root_dirty = true;
   uint64_t t_sub = hk_cpu_sub_begin();
   hk_cmd_buffer_flush_push_descriptors(cmd, &gfx->descriptors);
   hk_cpu_sub_end(t_sub, HK_CPU_SUB_PUSH_DESC);
   t_sub = hk_cpu_sub_begin();
   gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   hk_cpu_sub_end(t_sub, HK_CPU_SUB_ROOT);
   struct hk_apple9_prerast_bindings bindings =
      hk_apple9_draw_bindings(cmd, draw);
   uint64_t draw_params = bindings.draw_params;
   uint64_t vertex_table = bindings.vertex_buffers;
   uint64_t stage_buffers[2][AGX_APPLE9_MAX_GRAPHICS_BUFFERS];
   for (unsigned stage = 0; stage < 2; ++stage) {
      const struct agx_apple9_render_stage *s =
         stage ? fragment : vertex;
      uint64_t sysvals = 0;
      t_sub = hk_cpu_sub_begin();
      bool textures_ok = hk_apple9_upload_textures(
         cmd, shaders[stage], true,
         pipeline.primitive == AGX_PRIMITIVE_TRIANGLE_FAN, lines,
         &record->texture_table[stage], &record->sampler_table[stage], &sysvals);
      hk_cpu_sub_end(t_sub, HK_CPU_SUB_TEXTURES);
      if (!textures_ok)
         UNSUPPORTED();
      t_sub = hk_cpu_sub_begin();
      for (unsigned slot = 0; slot < s->resource_count; ++slot) {
         unsigned binding = s->resource_binding[slot];
         uint64_t address;
         if (binding == 0)
            address = gfx->root;
         else if (binding == AGX_APPLE9_GRAPHICS_SYSVAL_BINDING)
            address = sysvals;
         else if (binding == HK_APPLE9_DRAW_PARAMS_BINDING)
            address = draw_params;
         else if (binding == HK_APPLE9_VERTEX_BUFFERS_BINDING)
            address = vertex_table;
         else if (binding >= 32 && binding < 32 + ARRAY_SIZE(gfx->vb))
            address = gfx->vb[binding - 32].addr;
         else
            UNSUPPORTED();
         stage_buffers[stage][slot] = address;
      }
      uint64_t table = hk_pool_upload_last(
         cmd, stage ? HK_UPLOAD_LAST_FRAGMENT_TABLE : HK_UPLOAD_LAST_VERTEX_TABLE,
         stage_buffers[stage], s->resource_count * sizeof(uint64_t), 64);
      if (stage)
         record->fragment_table = table;
      else
         record->vertex_table = table;
      hk_cpu_sub_end(t_sub, HK_CPU_SUB_TABLES);
   }
   const struct agx_apple9_uniform_draw *previous =
      cmd->apple9_prev_cs == cs ? &cmd->apple9_draw[!cmd->apple9_draw_current]
                                : NULL;
   t_sub = hk_cpu_sub_begin();
   struct hk_apple9_ppp_alloc_ctx ppp_ctx = {.cmd = cmd};
   bool prepared = agx_apple9_prepare_draw_alloc(
      &dev->dev, cmd, hk_apple9_usc_alloc, &ppp_ctx, hk_apple9_context_alloc,
      &pipeline, record, previous);
   hk_cpu_sub_end(t_sub, HK_CPU_SUB_PREPARE_ALLOC);
   if (!prepared) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto cleanup;
   }
   hk_cs_record_ppp_index_patch(cs, ppp_ctx.last_cpu, record);
   cmd->apple9_draw_current = !cmd->apple9_draw_current;
   cmd->apple9_prev_cs = cs;
   pipeline.ppp = record->ppp;
   pipeline.ppp_viewport_offset = record->ppp_viewport_offset;
   pipeline.ppp_viewport_words = record->ppp_viewport_words;
   pipeline.vertex_launch = record->launch[0] / 0x40;
   pipeline.pipeline_word = 0x01000000;
   if (!hk_ensure_cs_has_space(cmd, cs, 256))
      goto cleanup;
   if (!hk_apple9_record_draw_ex(cmd, cs, &pipeline, draw, native_grid,
                                 native_object_groups, native_object_indirect,
                                 native_payload, mesh, shaders[0], record,
                                 &bindings)) {
      if (vk_command_buffer_has_error(&cmd->vk))
         goto cleanup;
      UNSUPPORTED();
   }
   hk_apple9_account_draw(cs, &pipeline, draw, gs || tes || mesh, shaders[1]);
   /* Only ordinary single-view draws reuse prepared state. Other paths
    * still consume dynamic state in their software-stage lowering. */
   if (hk_apple9_draw_cache_supported(cmd, draw, native_grid)) {
      cmd->apple9_draw_state.valid = true;
      cmd->apple9_draw_state.render_gen = gfx->render_gen;
      cmd->apple9_draw_state.first_vertex = draw.indexed ? draw.index_bias : draw.start;
      cmd->apple9_draw_state.base_instance = draw.start_instance;
      cmd->apple9_draw_state.pipeline = pipeline;
      cmd->apple9_draw_state.fragment = shaders[1];
      memcpy(cmd->apple9_draw_state.buffers[0], stage_buffers[0],
             vertex->resource_count * sizeof(uint64_t));
      memcpy(cmd->apple9_draw_state.buffers[1], stage_buffers[1],
             fragment->resource_count * sizeof(uint64_t));
      /* Every dynamic, hk and shader dirty bit is consumed here, so the
       * next clean draw can reuse this state. G16 has no other dirty-bit
       * readers after this point (only shader resolution and the sysval
       * upload, both above); a new one must read its bits before this or
       * invalidate apple9_draw_state itself. */
      vk_dynamic_graphics_state_clear_dirty(dyn);
      gfx->shaders_dirty = 0;
      gfx->dirty = 0;
      gfx->descriptors.root_dirty = false;
   }
cleanup:
   if (linked_vs_entry)
      agx_shader_body_unreference(&dev->dev, &linked_vs_entry->lru.body);
   if (linked_fs_entry)
      agx_shader_body_unreference(&dev->dev, &linked_fs_entry->lru.body);
   if (tramp_fs_entry)
      agx_shader_body_unreference(&dev->dev, &tramp_fs_entry->lru.body);
   return;
unsupported:
   fprintf(
      stderr,
      "Apple9 draw unsupported at %u: native=%d shaders=%d/%d indirect=%d vp=%u sc=%u stencil=%d bias=%d topology=%u\n",
      failure_line, !!native_grid, !!shaders[0], !!shaders[1], agx_is_indirect(draw.b),
      dyn->vp.viewport_count, dyn->vp.scissor_count,
      dyn->ds.stencil.test_enable, dyn->rs.depth_bias.enable,
      dyn->ia.primitive_topology);
#undef UNSUPPORTED
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
   goto cleanup;
}

void
hk_apple9_draw(struct hk_cmd_buffer *cmd, uint32_t draw_id, struct agx_draw draw)
{
   hk_apple9_draw_impl(cmd, draw_id, draw, 0, NULL, false, 0);
}

void
hk_apple9_draw_native_mesh(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                           uint64_t grid)
{
   hk_apple9_draw_impl(cmd, draw_id,
                       (struct agx_draw){.b = agx_3d(3, 1, 1)}, grid, NULL,
                       false, 0);
}

void
hk_apple9_draw_native_mesh_draw(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                                struct agx_draw draw, uint64_t grid)
{
   struct agx_draw bind_draw = {
      .b = agx_3d(3, 1, 1),
      .start = draw.indexed ? (uint32_t)draw.index_bias : draw.start,
      .start_instance = draw.start_instance,
   };
   hk_apple9_draw_impl(cmd, draw_id, bind_draw, grid, NULL, false, 0);
}

void
hk_apple9_draw_native_object(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                             const uint32_t object_groups[3], uint64_t grid,
                             uint64_t payload)
{
   hk_apple9_draw_impl(cmd, draw_id,
                       (struct agx_draw){.b = agx_3d(3, 1, 1)}, grid,
                       object_groups, false, payload);
}

void
hk_apple9_draw_native_object_indirect(struct hk_cmd_buffer *cmd,
                                      uint32_t draw_id, uint64_t indirect_addr,
                                      uint64_t payload)
{
   hk_apple9_draw_impl(cmd, draw_id,
                       (struct agx_draw){.b = agx_3d(3, 1, 1)}, indirect_addr,
                       NULL, true, payload);
}

void
hk_apple9_draw_native_tess_object(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                                  struct agx_draw draw,
                                  const uint32_t object_groups[3], uint64_t grid)
{
   struct agx_draw bind_draw = {
      .b = agx_3d(3, 1, 1),
      .start = draw.indexed ? (uint32_t)draw.index_bias : draw.start,
      .start_instance = draw.start_instance,
   };
   hk_apple9_draw_impl(cmd, draw_id, bind_draw, grid, object_groups, false, 0);
}
