/*
 * Copyright 2022 Alyssa Rosenzweig
 * Copyright 2026 Niklas Sheth
 * SPDX-License-Identifier: MIT
 */

#include "agx_libagx.h"
#include "gravity/compiler/agx_compile.h"
#include "gravity/compiler/agx_compile_apple9.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"
#include "agx_device.h"

/* Apple9 compute has no preamble uniforms; kernel inputs come from UBO 0. */
static bool
lower_kernel_input(nir_builder *b, nir_intrinsic_instr *intr,
                   UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_preamble)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   unsigned offset = nir_intrinsic_base(intr) * 2;
   nir_def_replace(&intr->def,
      nir_load_ubo(b, intr->def.num_components, intr->def.bit_size,
                   nir_imm_int(b, 0), nir_imm_int(b, offset),
                   .align_mul = 2, .range_base = offset,
                   .range = intr->def.num_components * intr->def.bit_size / 8));
   return true;
}

static void
invalid_blob(const char *reason)
{
   fprintf(stderr,
           "Apple9 libagx: %s; rebuild gravity_clc and regenerate "
           "libagx shaders\n",
           reason);
   abort();
}

nir_shader *
agx_apple9_libagx_nir(unsigned program, void *mem_ctx)
{
   assert(program < LIBAGX_NUM_PROGRAMS);
   const uint32_t *serialized = libagx_nir[program];
   return agx_apple9_libagx_deserialize(serialized + 1, serialized[0], mem_ctx);
}

nir_shader *
agx_apple9_libagx_deserialize(const void *data, size_t size, void *mem_ctx)
{
   if (size < sizeof(struct agx_apple9_libagx_metadata))
      invalid_blob("truncated kernel metadata");

   struct blob_reader reader;
   blob_reader_init(&reader, data, size);
   struct agx_apple9_libagx_metadata metadata;
   blob_copy_bytes(&reader, &metadata, sizeof(metadata));
   /* An old tool emits either shader_info or unversioned metadata here.
    * Reject it before the function reader interprets any of its contents.
    */
   if (metadata.format != AGX_APPLE9_LIBAGX_FORMAT)
      invalid_blob("incompatible kernel blob format");

   nir_function *function =
      nir_deserialize_function(mem_ctx, &apple9_nir_options, &reader);
   if (reader.overrun || reader.current != reader.end || !function)
      invalid_blob("invalid kernel function stream");
   nir_shader *nir = function->shader;
   nir->info.stage = MESA_SHADER_COMPUTE;
   nir->info.internal = true;
   for (unsigned i = 0; i < 3; ++i)
      nir->info.workgroup_size[i] = metadata.workgroup_size[i];
   nir->info.shared_size = metadata.shared_size;
   nir->scratch_size = metadata.scratch_size;
   nir->info.float_controls_execution_mode = metadata.float_controls;
   nir->info.api_subgroup_size = metadata.api_subgroup_size;
   nir->info.min_subgroup_size = metadata.min_subgroup_size;
   nir->info.max_subgroup_size = metadata.max_subgroup_size;
   nir->info.workgroup_size_variable = metadata.variable_local_size;
   nir_shader_intrinsics_pass(nir, lower_kernel_input,
                              nir_metadata_control_flow, NULL);
   nir_shader_gather_info(nir, function->impl);
   return nir;
}

void
agx_libagx_init(struct agx_libagx_cache *cache, struct agx_device *dev)
{
   cache->mem_ctx = ralloc_context(NULL);
   if (!cache->mem_ctx)
      return;
   simple_mtx_init(&cache->lock, mtx_plain);
   cache->dev = dev;
}

void
agx_libagx_cleanup(struct agx_libagx_cache *cache)
{
   for (unsigned i = 0; i < LIBAGX_NUM_PROGRAMS; ++i) {
      if (cache->precomp[i])
         agx_bo_unreference(cache->dev, cache->precomp[i]->bo);
   }
   ralloc_free(cache->mem_ctx);
   simple_mtx_destroy(&cache->lock);
   cache->mem_ctx = NULL;
   cache->dev = NULL;
}

/* Returns false when the program's USC allocation fails (the aperture is
 * full); nothing is cached then, so a later call can retry. */
static bool
agx_compile_apple9_precompiled(struct agx_libagx_cache *cache,
                               struct agx_precompiled_shader *p,
                               unsigned program)
{
   nir_shader *nir = agx_apple9_libagx_nir(program, NULL);

   struct agx_shader_part part = {0};
   const char *reason = NULL;
   const enum agx_arch arch =
      agx_is_apple10(cache->dev) ? AGX_ARCH_APPLE10 : AGX_ARCH_APPLE9;
   if (!agx_compile_apple9_tiny_arch(nir, arch, &part, &p->apple9_profile,
                                     &reason)) {
      fprintf(stderr, "Apple9 internal program %u (%s) compile failed: %s\n",
              program, nir->info.name ?: "unnamed", reason ?: "unknown");
      nir_print_shader(nir, stderr);
      abort();
   }
   ralloc_free(nir);
   /* Reserve a 1 KiB mapped USC instruction prefetch tail past STOP. */
   p->bo = agx_bo_create(cache->dev, part.info.binary_size + 1024, 0,
                         AGX_BO_EXEC | AGX_BO_LOW_VA | AGX_BO_WRITEBACK | AGX_BO_READONLY,
                         "Apple9 internal shader");
   if (!p->bo) {
      free(part.binary);
      return false;
   }
   void *map = agx_bo_map(p->bo);
   if (!map) {
      agx_bo_unreference(cache->dev, p->bo);
      p->bo = NULL;
      free(part.binary);
      return false;
   }
   memcpy(map, part.binary, part.info.binary_size);
   free(part.binary);
   return true;
}

static struct agx_precompiled_shader *
agx_get_precompiled_locked(struct agx_libagx_cache *cache, unsigned program)
{
   simple_mtx_assert_locked(&cache->lock);

   /* It is possible that, while waiting for the lock, another thread uploaded
    * the shader. Check for that so we don't double-upload.
    */
   if (cache->precomp[program])
      return cache->precomp[program];

   struct agx_precompiled_shader *p =
      rzalloc(cache->mem_ctx, struct agx_precompiled_shader);
   if (!p)
      return NULL;

   if (!agx_compile_apple9_precompiled(cache, p, program)) {
      ralloc_free(p);
      return NULL;
   }

   /* We must only write to the cache once we are done compiling, since other
    * threads may be reading the cache concurrently. Do this last.
    */
   p_atomic_set(&cache->precomp[program], p);
   return p;
}

struct agx_precompiled_shader *
agx_get_precompiled(struct agx_libagx_cache *cache, unsigned program)
{
   /* Shaders are immutable once written, so if we atomically read a non-NULL
    * shader, then we have a valid cached shader and are done.
    */
   struct agx_precompiled_shader *ret = p_atomic_read(cache->precomp + program);

   if (ret != NULL)
      return ret;

   /* Otherwise, take the lock and upload. */
   simple_mtx_lock(&cache->lock);
   ret = agx_get_precompiled_locked(cache, program);
   simple_mtx_unlock(&cache->lock);

   return ret;
}
