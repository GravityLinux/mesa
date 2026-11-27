/* SPDX-License-Identifier: MIT */
#pragma once

#include "gravity/lib/agx_nir_apple9_tilebuffer.h"

/* Matches struct hk_apple9_tile_helper in hk_cmd_apple9.c so unit tests can
 * seed dev->apple9_tile_helpers.ht without compiling real GPU helper shaders.
 */
struct hk_test_tile_helper {
   struct agx_apple9_tilebuffer_key key;
   struct agx_bo *bo;
   struct agx_shader_info info;
};

struct hk_test_tile_helper_spec {
   uint8_t count;
   uint8_t samples;
   bool store;
   uint8_t mask;
   uint8_t clear_mask;
   uint8_t resolve_1x_mask;
   struct agx_bo *bo;
   uint32_t image_mask;
   uint32_t texture_mask;
};

static uint32_t
hk_test_tile_helper_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct agx_apple9_tilebuffer_key));
}

static bool
hk_test_tile_helper_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct agx_apple9_tilebuffer_key)) == 0;
}

static bool
hk_test_tile_helpers_init(struct hk_device *dev)
{
   simple_mtx_init(&dev->dev.apple9_entry_lock, mtx_plain);
   list_inithead(&dev->dev.apple9_entry_lru);
   simple_mtx_init(&dev->apple9_tile_helpers.lock, mtx_plain);
   dev->apple9_tile_helpers.ht = _mesa_hash_table_create(
      NULL, hk_test_tile_helper_hash, hk_test_tile_helper_equal);
   return dev->apple9_tile_helpers.ht != NULL;
}

static bool
hk_test_tile_helpers_seed(struct hk_device *dev,
                          struct hk_test_tile_helper *helpers,
                          const struct hk_test_tile_helper_spec *specs,
                          unsigned count, struct agx_bo *default_bo)
{
   for (unsigned i = 0; i < count; ++i) {
      memset(&helpers[i], 0, sizeof(helpers[i]));
      helpers[i].key.count = specs[i].count;
      helpers[i].key.samples = specs[i].samples ? specs[i].samples : 1;
      helpers[i].key.store = specs[i].store;
      helpers[i].key.mask = specs[i].mask;
      helpers[i].key.clear_mask = specs[i].clear_mask;
      helpers[i].key.resolve_1x_mask = specs[i].resolve_1x_mask;
      for (unsigned rt = 0; rt < specs[i].count; ++rt)
         helpers[i].key.formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
      helpers[i].bo = specs[i].bo ? specs[i].bo : default_bo;
      helpers[i].info.binary_size = 16;
      helpers[i].info.apple9_image_mask = specs[i].image_mask;
      helpers[i].info.apple9_texture_mask = specs[i].texture_mask;
      if (!_mesa_hash_table_insert(dev->apple9_tile_helpers.ht,
                                   &helpers[i].key, &helpers[i]))
         return false;
   }
   return true;
}

static void
hk_test_tile_helpers_finish(struct hk_device *dev)
{
   _mesa_hash_table_destroy(dev->apple9_tile_helpers.ht, NULL);
   dev->apple9_tile_helpers.ht = NULL;
   simple_mtx_destroy(&dev->apple9_tile_helpers.lock);
   simple_mtx_destroy(&dev->dev.apple9_entry_lock);
}
