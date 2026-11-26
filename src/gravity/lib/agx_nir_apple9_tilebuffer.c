/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020-2021 Collabora, Ltd.
 * Copyright 2019 Sonny Jiang <sonnyj608@gmail.com>
 * Copyright 2019 Advanced Micro Devices, Inc.
 * Copyright 2014 Broadcom
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir_apple9_tilebuffer.h"
#include "gravity/compiler/agx_compile_apple9.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_format_convert.h"
#include "util/format/u_format.h"

nir_shader *
agx_nir_apple9_tilebuffer(const nir_shader_compiler_options *options,
                          const struct agx_apple9_tilebuffer_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, options,
      key->store ? "color store" : "color reload");
   if (!key->mask) {
      nir_shader_gather_info(b.shader, b.impl);
      return b.shader;
   }
   if (key->store) {
      b.shader->info.num_images = key->count;
      nir_def *group = nir_load_tile_id_agx(&b);
      nir_def *xy =
         nir_vec2(&b, nir_imul_imm(&b, nir_channel(&b, group, 0), 32),
                  nir_imul_imm(&b, nir_channel(&b, group, 1),
                               key->samples == 4 ? 16 : 32));
      unsigned offset = 0;
      for (unsigned rt = 0; rt < key->count; ++rt) {
         if (key->mask & BITFIELD_BIT(rt)) {
            bool export_1x = (key->resolve_1x_mask & BITFIELD_BIT(rt)) != 0;
            nir_image_store_block_agx(
               &b, nir_imm_int(&b, rt), nir_imm_int(&b, offset),
               key->layered
                  ? nir_vec4(&b, nir_channel(&b, xy, 0), nir_channel(&b, xy, 1),
                             nir_load_layer_id(&b), nir_imm_int(&b, 0))
                  : nir_pad_vec4(&b, xy),
               .image_array = key->layered,
               .format = agx_apple9_color_tile_format(key->formats[rt]),
               .image_dim =
                  (key->samples > 1 && !export_1x) ? GLSL_SAMPLER_DIM_MS
                                                   : GLSL_SAMPLER_DIM_2D);
         }
         offset += 4 * agx_apple9_color_words(key->formats[rt]);
      }
   } else {
      b.shader->info.num_ubos = 1;
      nir_def *xy = nir_u2u32(&b, nir_load_pixel_coord(&b));
      unsigned offset = 0;
      for (unsigned rt = 0; rt < key->count; ++rt) {
         unsigned words = agx_apple9_color_words(key->formats[rt]);
         if (key->mask & BITFIELD_BIT(rt)) {
            bool array = key->array_mask & BITFIELD_BIT(rt);
            nir_def *params = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0),
                                           nir_imm_int(&b, rt * 8),
                                           .align_mul = 4, .range = 64);
            nir_def *coords = xy;
            if (array) {
               nir_def *layer = nir_channel(&b, params, 1);
               if (key->layered)
                  layer = nir_iadd(&b, layer, nir_load_layer_id(&b));
               coords = nir_vec3(&b, nir_channel(&b, xy, 0),
                                 nir_channel(&b, xy, 1), layer);
            }
            enum pipe_format format = key->formats[rt];
            nir_alu_type type =
               util_format_is_pure_uint(format)   ? nir_type_uint32
               : util_format_is_pure_sint(format) ? nir_type_int32
                                                  : nir_type_float32;
            enum pipe_format tile_format =
               util_format_linear(agx_apple9_color_tile_format(format));
            nir_def *coverage =
               key->samples > 1 ? nir_u2u16(&b, nir_load_sample_mask_in(&b))
                                : nir_imm_intN_t(&b, 1, 16);
            if (key->clear_mask & BITFIELD_BIT(rt)) {
               nir_def *color = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                             nir_imm_int(&b, 64 + rt * 16),
                                             .align_mul = 16, .range_base = 64,
                                             .range = 128);
               if (util_format_is_srgb(format)) {
                  nir_def *alpha = nir_channel(&b, color, 3);
                  color = nir_vector_insert_imm(
                     &b, nir_format_linear_to_srgb(&b, color), alpha, 3);
               }
               if (util_format_is_float(tile_format)) {
                  if (util_format_is_unorm(format))
                     color = nir_fsat(&b, color);
                  else if (util_format_is_snorm(format))
                     color = nir_fclamp(&b, color, nir_imm_float(&b, -1),
                                        nir_imm_float(&b, 1));
               }
               nir_def *packed = nir_format_pack_rgba(&b, tile_format, color);
               /* Narrow tile formats occupy a padded 32-bit word. */
               packed = nir_u2u32(&b, packed);
               nir_store_local_pixel_agx(
                  &b, nir_trim_vector(&b, packed, words), coverage,
                  nir_undef(&b, 2, 16), .base = offset,
                  .format = agx_apple9_color_raw_format(words),
                  .write_mask = BITFIELD_MASK(words));
            } else {
               for (unsigned sample = 0; sample < key->samples; ++sample) {
                  nir_def *color;
                  if (key->samples > 1) {
                     color = nir_txf_ms(&b, coords, nir_imm_int(&b, sample),
                                        .texture_index = rt, .sampler_index = rt,
                                        .dim = GLSL_SAMPLER_DIM_MS,
                                        .is_array = array, .dest_type = type);
                  } else {
                     color = nir_txf(&b, coords, .lod = nir_channel(&b, params, 0),
                                     .texture_index = rt, .sampler_index = rt,
                                     .dim = GLSL_SAMPLER_DIM_2D, .is_array = array,
                                     .dest_type = type);
                  }
                  nir_def *packed = nir_format_pack_rgba(&b, tile_format, color);
                  /* Narrow tile formats occupy a padded 32-bit word. */
                  packed = nir_u2u32(&b, packed);
                  nir_def *mask = key->samples > 1
                                     ? nir_iand_imm(&b, coverage, 1u << sample)
                                     : nir_imm_intN_t(&b, 1, 16);
                  nir_store_local_pixel_agx(
                     &b, nir_trim_vector(&b, packed, words), mask,
                     nir_undef(&b, 2, 16), .base = offset,
                     .format = agx_apple9_color_raw_format(words),
                     .write_mask = BITFIELD_MASK(words));
               }
            }
         }
         offset += 4 * words;
      }
   }
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

nir_shader *
agx_nir_apple9_inline_resolve(const nir_shader_compiler_options *options,
                              const struct agx_apple9_inline_resolve_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, options, "apple9 inline msaa resolve");

   nir_def *xy = key->image_write_mask
                    ? nir_u2u32(&b, nir_load_pixel_coord(&b))
                    : NULL;
   nir_def *coords = NULL;
   if (key->image_write_mask) {
      coords = nir_vec3(&b, nir_channel(&b, xy, 0), nir_channel(&b, xy, 1),
                        key->layered ? nir_load_layer_id(&b)
                                     : nir_imm_int(&b, 0));
   }

   unsigned offset = 0;
   for (unsigned rt = 0; rt < key->count; ++rt) {
      enum pipe_format format = key->formats[rt];
      unsigned words = agx_apple9_color_words(format);
      enum agx_apple9_resolve_op op = key->ops[rt];
      if (op == AGX_APPLE9_RESOLVE_NONE) {
         offset += 4 * words;
         continue;
      }

      enum pipe_format tile_format =
         util_format_linear(agx_apple9_color_tile_format(format));
      bool is_sint = util_format_is_pure_sint(format);
      bool is_uint = util_format_is_pure_uint(format);
      bool is_srgb = util_format_is_srgb(format) &&
                     !(key->srgb_skip_transfer_mask & BITFIELD_BIT(rt));
      unsigned nsamples =
         op == AGX_APPLE9_RESOLVE_SAMPLE_ZERO ? 1 : key->samples;

      nir_def *acc = NULL;
      for (unsigned s = 0; s < nsamples; ++s) {
         nir_def *packed = nir_load_local_pixel_agx(
            &b, words, 32, nir_imm_intN_t(&b, 1u << s, 16),
            .base = offset, .format = agx_apple9_color_raw_format(words));
         nir_def *c = nir_format_unpack_rgba(&b, packed, tile_format);
         if (util_format_is_float(tile_format)) {
            if (util_format_is_unorm(format))
               c = nir_fsat(&b, c);
            else if (util_format_is_snorm(format))
               c = nir_fclamp(&b, c, nir_imm_float(&b, -1.0f),
                              nir_imm_float(&b, 1.0f));
         }
         if (is_srgb && op == AGX_APPLE9_RESOLVE_AVERAGE) {
            nir_def *alpha = nir_channel(&b, c, 3);
            c = nir_vector_insert_imm(&b, nir_format_srgb_to_linear(&b, c),
                                      alpha, 3);
         }

         if (s == 0) {
            acc = c;
         } else if (op == AGX_APPLE9_RESOLVE_AVERAGE) {
            acc = nir_fadd(&b, acc, c);
         } else if (op == AGX_APPLE9_RESOLVE_MIN) {
            acc = is_sint ? nir_imin(&b, acc, c)
                  : is_uint ? nir_umin(&b, acc, c)
                            : nir_fmin(&b, acc, c);
         } else if (op == AGX_APPLE9_RESOLVE_MAX) {
            acc = is_sint ? nir_imax(&b, acc, c)
                  : is_uint ? nir_umax(&b, acc, c)
                            : nir_fmax(&b, acc, c);
         }
      }

      if (op == AGX_APPLE9_RESOLVE_AVERAGE) {
         acc = nir_fmul_imm(&b, acc, 1.0f / (float)key->samples);
         if (is_srgb) {
            nir_def *alpha = nir_channel(&b, acc, 3);
            acc = nir_vector_insert_imm(&b, nir_format_linear_to_srgb(&b, acc),
                                        alpha, 3);
         }
      }

      if (key->image_write_mask & BITFIELD_BIT(rt)) {
         nir_alu_type src_type = is_sint ? nir_type_int32
                                 : is_uint ? nir_type_uint32
                                           : nir_type_float32;
         nir_image_store_apple9_agx(&b, nir_imm_int(&b, rt), coords, acc,
                                    .src_type = src_type,
                                    .image_dim = GLSL_SAMPLER_DIM_2D,
                                    .image_array = key->layered);
      }

      if (key->tile_write_mask & BITFIELD_BIT(rt)) {
         nir_def *packed = nir_format_pack_rgba(&b, tile_format, acc);
         packed = nir_u2u32(&b, packed);
         nir_store_local_pixel_agx(
            &b, nir_trim_vector(&b, packed, words),
            nir_imm_intN_t(&b, BITFIELD_MASK(key->samples), 16),
            nir_undef(&b, 2, 16), .base = offset,
            .format = agx_apple9_color_raw_format(words),
            .write_mask = BITFIELD_MASK(words));
      }

      offset += 4 * words;
   }

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}
